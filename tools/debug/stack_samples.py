#!/usr/bin/env python3
"""Reads the runtime's stack samples (PS2X_STACK_SAMPLES, issue 135) and names them from the linker's map file.

    stack_samples.py <samples> <map> [--thread NAME] [--from-tick N] [--to-tick N] [--ticks t1,t2,...]
                     [--top N] [--under FUNCTION] [--callers FUNCTION]

A sample belongs to the second that ends at the next "T <tick>" line. --ticks keeps only the seconds ending at
those ticks. Per thread: samples, the share waiting (innermost frame in a system wait), then the functions by own
samples ("self") and by samples with the function anywhere on the stack ("total"). --under FUNCTION: the same for
the samples that have FUNCTION (substring) on the stack, self counted below it. --callers FUNCTION: who calls it.

The map has only public names: a static function's samples go to the public function before it in the file, and
inlined code to the function it was inlined into. System libraries are named from their export tables.
A debugging tool: the sampler slows the sampled threads, so take shares from it, not times.
"""
import argparse
import bisect
import collections
import os
import re
import struct
import sys


def read_map(path):
    """[(rva, name)] sorted, from an lld/MSVC map file."""
    out = []
    line_re = re.compile(r"^\s*([0-9a-f]{4}):([0-9a-f]{8})\s+(\S+)\s+([0-9a-f]{16})\s")
    base = 0x140000000
    with open(path, "r", errors="replace") as f:
        for line in f:
            if "Preferred load address is" in line:
                base = int(line.split()[-1], 16)
                continue
            m = line_re.match(line)
            if not m or m.group(1) == "0000":
                continue
            out.append((int(m.group(4), 16) - base, m.group(3)))
    out.sort()
    return out


def read_exports(path):
    """[(rva, name)] sorted, from a PE file's export table ([] when unreadable)."""
    try:
        data = open(path, "rb").read()
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        sections = struct.unpack_from("<H", data, pe + 6)[0]
        optional = pe + 24
        if struct.unpack_from("<H", data, optional)[0] != 0x20B:
            return []
        export_rva = struct.unpack_from("<I", data, optional + 112)[0]
        table = optional + struct.unpack_from("<H", data, pe + 20)[0]
        secs = [struct.unpack_from("<IIII", data, table + 40 * i + 8) for i in range(sections)]

        def off(rva):
            for vsize, vaddr, rsize, raw in secs:
                if vaddr <= rva < vaddr + max(vsize, rsize):
                    return rva - vaddr + raw
            raise ValueError
        e = off(export_rva)
        count = struct.unpack_from("<I", data, e + 24)[0]
        funcs, names, ords = struct.unpack_from("<III", data, e + 28)
        out = []
        for i in range(count):
            name_rva = struct.unpack_from("<I", data, off(names) + 4 * i)[0]
            ordinal = struct.unpack_from("<H", data, off(ords) + 2 * i)[0]
            rva = struct.unpack_from("<I", data, off(funcs) + 4 * ordinal)[0]
            at = off(name_rva)
            out.append((rva, data[at:data.index(b"\0", at)].decode("ascii", "replace")))
        out.sort()
        return out
    except (OSError, ValueError, struct.error, IndexError):
        return []


def pretty(name):
    """A readable form of an MSVC-mangled name: ?f@C@ns@@... -> ns::C::f."""
    if not name.startswith("?"):
        return name
    head = name[1:].split("@@", 1)[0]
    parts = [p for p in head.split("@") if p]
    if not parts:
        return name
    if parts[0].startswith("?0"):
        parts[0] = "(constructor)"
    elif parts[0].startswith("?1"):
        parts[0] = "(destructor)"
    elif parts[0].startswith("?R"):
        parts[0] = "operator()"
    return "::".join(reversed(parts))


WAITS = ("NtWait", "ZwWait", "NtDelayExecution", "ZwDelayExecution", "NtRemoveIoCompletion", "NtYieldExecution",
         "ZwYieldExecution", "NtSignalAndWait", "RtlSleepConditionVariable", "RtlWaitOnAddress", "NtUserMsgWait",
         "ZwAlertThreadByThreadId", "NtAlertThreadByThreadId")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("map")
    ap.add_argument("--thread")
    ap.add_argument("--from-tick", type=int, default=0)
    ap.add_argument("--to-tick", type=int, default=1 << 62)
    ap.add_argument("--ticks", help="only the seconds ending at these ticks")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--under")
    ap.add_argument("--callers")
    args = ap.parse_args()
    only = {int(t) for t in args.ticks.split(",")} if args.ticks else None

    threads, modules, seconds, pending = {}, {}, [], []
    with open(args.samples, "r", errors="replace") as f:
        for line in f:
            kind, _, rest = line.rstrip("\n").partition(" ")
            if kind == "S":
                p = rest.split()
                pending.append((int(p[0]), [int(a, 16) for a in p[1:]]))
            elif kind == "T":
                seconds.append((int(rest), pending))
                pending = []
            elif kind == "N":
                i, _, name = rest.partition(" ")
                threads[int(i)] = name
            elif kind == "M":
                base, size, name = rest.split(" ", 2)
                modules[int(base, 16)] = (int(size, 16), name)

    exe_syms = read_map(args.map)
    bases = sorted(modules)
    tables = {}

    def symbols(base):
        if base not in tables:
            name = modules[base][1]
            if name.lower().endswith(".exe"):
                tables[base] = exe_syms
            else:
                table = []
                for folder in (os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32"),
                               os.path.dirname(os.path.abspath(args.samples))):
                    table = read_exports(os.path.join(folder, name))
                    if table:
                        break
                tables[base] = table
            tables[base] = (tables[base], [r for r, _ in tables[base]])
        return tables[base]

    cache = {}

    def name_of(addr):
        if addr in cache:
            return cache[addr]
        i = bisect.bisect_right(bases, addr) - 1
        result = "?"
        if i >= 0 and addr < bases[i] + modules[bases[i]][0]:
            base = bases[i]
            mod = modules[base][1]
            table, rvas = symbols(base)
            k = bisect.bisect_right(rvas, addr - base) - 1
            if mod.lower().endswith(".exe"):
                result = pretty(table[k][1]) if k >= 0 else mod
            else:
                result = mod + "!" + (table[k][1] if k >= 0 else "?")
        cache[addr] = result
        return result

    for index, tname in sorted(threads.items()):
        if args.thread and args.thread != tname:
            continue
        self_count, total_count, callers = collections.Counter(), collections.Counter(), collections.Counter()
        samples = waiting = used_seconds = 0
        for tick, group in seconds:
            if not (args.from_tick <= tick <= args.to_tick) or (only is not None and tick not in only):
                continue
            used_seconds += 1
            for t, stack in group:
                if t != index or not stack:
                    continue
                names = [name_of(a) for a in stack]
                samples += 1
                leaf = names[0]
                if any(w in leaf for w in WAITS) or (len(names) > 1 and any(w in names[1] for w in WAITS)):
                    waiting += 1
                    continue
                if args.under:
                    hit = [i for i, n in enumerate(names) if args.under in n]
                    if not hit:
                        continue
                    names = names[:hit[0] + 1]
                if args.callers:
                    hit = [i for i, n in enumerate(names) if args.callers in n]
                    if hit:
                        callers[names[hit[-1] + 1] if hit[-1] + 1 < len(names) else "(top)"] += 1
                self_count[leaf] += 1
                for n in set(names):
                    total_count[n] += 1
        busy = samples - waiting
        print(f"== {tname}: {samples} samples in {used_seconds} s, {waiting} waiting ({100.0 * waiting / max(1, samples):.0f} %), {busy} busy")
        if args.callers:
            print(f"  callers of {args.callers}:")
            for n, c in callers.most_common(args.top):
                print(f"    {100.0 * c / max(1, busy):5.1f} %  {n}")
            continue
        shown = sum(self_count.values())
        print(f"  self (of {shown} busy samples{' under ' + args.under if args.under else ''}; % of the thread's busy samples):")
        for n, c in self_count.most_common(args.top):
            print(f"    {100.0 * c / max(1, busy):5.1f} %  {n}")
        print("  total:")
        for n, c in total_count.most_common(args.top):
            print(f"    {100.0 * c / max(1, busy):5.1f} %  {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
