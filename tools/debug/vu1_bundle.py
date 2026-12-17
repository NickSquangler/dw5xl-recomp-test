#!/usr/bin/env python3
"""Read an F11 VU1 run capture (<prefix>.bundle, PS2X_VU1_RUN_CAPTURE_FROM=key) for reading a program's input
(issue 129). The capture is game data: keep it and this tool's output local.

Usage:
  vu1_bundle.py list <bundle>                                 runs per (entry, code hash)
  vu1_bundle.py dump <bundle> <entry> <hash prefix> [nth] [qwords]
        the nth run (default 0) of that program: its registers (vf1-vf31 non-zero, vi) and the data from TOP on
        (qwords, default 64) as floats and hex words
The code hash is FNV-1a over 0x300 code bytes from the entry, as `dw5xl_vu1_lift_test programs` prints it.
"""
import struct, sys

STATE_VI, STATE_PC, STATE_TOP, STATE_ITOP = 512, 608, 640, 644   # offsets in VU1State (ps2_vu1.h)


def runs(path):
    code = None
    with open(path, 'rb') as f:
        while True:
            head = f.read(32)
            if len(head) < 32 or head[:4] != b'VUR1':
                return
            index, field = struct.unpack_from('<IQ', head, 4)
            has_code = head[17]
            csize, dsize, ssize = struct.unpack_from('<III', head, 20)
            if has_code:
                code = f.read(csize)
            data = f.read(dsize)
            state = f.read(ssize)
            if len(state) < ssize:
                return
            yield index, field, code, data, state


def fnv(code, pc):
    h = 1469598103934665603
    for i in range(0x300):
        h = ((h ^ code[(pc + i) & 0x3FFF]) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def pc_of(state):
    return struct.unpack_from('<I', state, STATE_PC)[0]


def qword(data, i):
    b = data[(i & 0x3FF) * 16:(i & 0x3FF) * 16 + 16]
    return struct.unpack('<4f', b), struct.unpack('<4I', b)


def fmt_q(f, w):
    fs = ' '.join(f'{x:12.5g}' for x in f)
    ws = ' '.join(f'{x:08x}' for x in w)
    return f'{fs}   | {ws}'


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    cmd, path = sys.argv[1], sys.argv[2]
    if cmd == 'list':
        counts = {}
        for _, _, code, _, state in runs(path):
            pc = pc_of(state)
            k = (pc, fnv(code, pc))
            counts[k] = counts.get(k, 0) + 1
        for (pc, h), n in sorted(counts.items(), key=lambda e: -e[1]):
            print(f'{pc:04x} {h:016x} {n}')
        return 0
    if cmd == 'dump':
        entry, prefix = int(sys.argv[3], 0), sys.argv[4].lower()
        nth = int(sys.argv[5]) if len(sys.argv) > 5 else 0
        count = int(sys.argv[6]) if len(sys.argv) > 6 else 64
        seen = 0
        for index, field, code, data, state in runs(path):
            pc = pc_of(state)
            if pc != entry or not f'{fnv(code, pc):016x}'.startswith(prefix):
                continue
            if seen < nth:
                seen += 1
                continue
            top, itop = struct.unpack_from('<II', state, STATE_TOP)
            vi = struct.unpack_from('<16i', state, STATE_VI)
            print(f'run {index} field {field} pc {pc:04x} top {top} itop {itop}')
            print('vi ' + ' '.join(f'{i}:{v}' for i, v in enumerate(vi)))
            for r in range(1, 32):
                f = struct.unpack_from('<4f', state, r * 16)
                if any(f):
                    print(f'vf{r:<2d} ' + ' '.join(f'{x:12.5g}' for x in f))
            for q in range(count):
                f, w = qword(data, top + q)
                print(f'{q:4d} @{top + q:4d}  {fmt_q(f, w)}')
            return 0
        print('no such run')
        return 1
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main())
