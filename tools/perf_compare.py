#!/usr/bin/env python3
"""Compare two game runs' performance from their logs (issue 103 perf; DW5XL-TEST helper).

    tools/perf_compare.py before.log after.log               # whole runs
    tools/perf_compare.py before.log after.log --battle      # only the stats windows where battle frames were drawn
    tools/perf_compare.py run.log                            # one run's summary
    tools/perf_compare.py A.log B.log --from-tick 1900 --to-tick 2700 --labels old,new

Made for logs of perf-trace.cmd (PS2X_STATS, PS2X_PRESENT_STATS, PS2X_HUD_LOG, PS2X_VU1_ASYNC_TRACE). Lines read:
    [stats] t=<s> tick=<n> vsync/s=<x> flips/s=<y>
    [hud] tick=<n> fps=<x> vsync=<x> frameMs=<x> maxFrameMs=<x>
    [present:stats] tick=<n> frames=<n> newPictures=<n> ... slow=<n> maxMs=<x> [refresh=<hz> vsync=<m> display=<m>]
    [vu1-async:worker] windowMs=<ms> busyNs=<ns> ...            (belongs to the tick of the last line with a tick)
    [native:gpu] tick=<n> ms/s total=<x> ... ms/frame total=<x> draws=<x> ...
    [native:path] ... groups=<n> drawCalls=<n> pictureLoads=<n> pictureStores=<n> gameFrames=<n> ...   (totals)
--battle keeps the windows in which the game's battle frame records (gameFrames) went up. [hud] samples taken while
the game was paused (vsync=0: PC SETTINGS, the states menu) are left out. Values are the mean over
the selected samples unless named otherwise (p95: 95th percentile; worst: the largest). Timings measure the machine
the run was on: compare runs from the same PC, settings and scene only.
"""

import argparse
import re
import statistics
import sys

KV = re.compile(r"([A-Za-z_][A-Za-z0-9_/+.-]*)=(-?[\d.]+(?:e[+-]?\d+)?)")


def kv(line):
    return {k: float(v) for k, v in KV.findall(line)}


def gpu_fields(line):
    # "[native:gpu] tick=.. ms/s total=a load=b ... ms/frame total=c draws=d ..." : the two "total" keys differ
    out = {}
    tick = re.search(r"tick=(\d+)", line)
    if tick:
        out["tick"] = float(tick.group(1))
    persec, _, perframe = line.partition("ms/frame")
    for k, v in KV.findall(persec):
        if k != "tick":
            out["s_" + k] = float(v)
    for k, v in KV.findall(perframe):
        out["f_" + k] = float(v)
    return out


def parse(path):
    run = {"hud": [], "present": [], "vu1": [], "gpu": [], "path": [], "stats": []}
    last_tick = 0
    with open(path, errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if "[native:gpu]" in line:
                g = gpu_fields(line)
                last_tick = int(g.get("tick", last_tick))
                run["gpu"].append(g)
                continue
            m = kv(line)
            if "tick" in m:
                last_tick = int(m["tick"])
            if line.startswith("[hud]") or "] [hud]" in line or "[hud] tick=" in line:
                run["hud"].append(m)
            elif "[present:stats]" in line:
                run["present"].append(m)
            elif "[vu1-async:worker]" in line and "busyNs" in m:
                m["tick"] = last_tick
                run["vu1"].append(m)
            elif "[native:path]" in line:
                m["tick"] = last_tick
                run["path"].append(m)
            elif line.startswith("[stats]"):
                run["stats"].append(m)
    return run


def battle_ranges(run):
    ranges, prev = [], None
    for p in run["path"]:
        if prev is not None and p.get("gameFrames", 0) > prev.get("gameFrames", 0):
            ranges.append((prev["tick"], p["tick"]))
        prev = p
    return ranges


def select(samples, lo, hi, ranges):
    out = []
    for s in samples:
        t = s.get("tick")
        if t is None or not (lo <= t <= hi):
            continue
        if ranges is not None and not any(a < t <= b for a, b in ranges):
            continue
        out.append(s)
    return out


def mean(xs):
    return statistics.fmean(xs) if xs else None


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100.0 * (len(xs) - 1))))]


def rate(path_lines, stats_lines, key):
    # totals on [native:path]: the change over the selection, per second (time from the [stats] lines)
    if len(path_lines) < 2:
        return None
    a, b = path_lines[0], path_lines[-1]
    if key not in a or key not in b:
        return None
    ta = [s["t"] for s in stats_lines if s.get("tick", -1) <= a["tick"]]
    tb = [s["t"] for s in stats_lines if s.get("tick", -1) <= b["tick"]]
    if not ta or not tb or tb[-1] <= ta[-1]:
        return None
    return (b[key] - a[key]) / (tb[-1] - ta[-1])


def summary(run, lo, hi, battle):
    ranges = battle_ranges(run) if battle else None
    # paused (PC SETTINGS, the states menu: no field passes, vsync=0) is not play: left out
    hud = [h for h in select(run["hud"], lo, hi, ranges) if h.get("vsync", 1.0) > 0.0]
    pres = select(run["present"], lo, hi, ranges)
    vu1 = select(run["vu1"], lo, hi, ranges)
    gpu = select(run["gpu"], lo, hi, ranges)
    path = select(run["path"], lo, hi, None)
    if ranges is not None:
        inside = [p for p in path if any(a < p["tick"] <= b for a, b in ranges)]
        firsts = [p for p in path if any(p["tick"] == a for a, _ in ranges)]
        path = sorted({id(p): p for p in firsts + inside}.values(), key=lambda p: p["tick"])
    stats = run["stats"]
    fps = [h["fps"] for h in hud if "fps" in h]
    worst_frame = [h["maxFrameMs"] for h in hud if "maxFrameMs" in h]
    rows = [
        ("samples (hud / present / gpu)", f"{len(hud)} / {len(pres)} / {len(gpu)}"),
        ("game fps (mean)", mean(fps)),
        ("game fps (5th percentile)", pct(fps, 5)),
        ("frame time ms (mean)", mean([h["frameMs"] for h in hud if "frameMs" in h])),
        ("worst frame per sample ms (median)", pct(worst_frame, 50)),
        ("worst frame per sample ms (p95)", pct(worst_frame, 95)),
        ("worst frame ms (worst)", max(worst_frame) if worst_frame else None),
        ("slow window frames per second", mean([p["slow"] for p in pres if "slow" in p])),
        ("window frame max ms (p95)", pct([p["maxMs"] for p in pres if "maxMs" in p], 95)),
        ("pictures shown twice per second", mean([p["frames"] - p["newPictures"] for p in pres
                                                   if "frames" in p and "newPictures" in p])),
        ("VU1 worker busy %", mean([100.0 * v["busyNs"] / 1e6 / v["windowMs"] for v in vu1 if v.get("windowMs")])),
        ("GPU native ms per frame (mean)", mean([g["f_total"] for g in gpu if "f_total" in g])),
        ("GPU native ms per frame (p95)", pct([g["f_total"] for g in gpu if "f_total" in g], 95)),
        ("  draws ms per frame", mean([g["f_draws"] for g in gpu if "f_draws" in g])),
        ("  load ms per second", mean([g["s_load"] for g in gpu if "s_load" in g])),
        ("  shadow map ms per second", mean([g["s_shadowMap"] for g in gpu if "s_shadowMap" in g])),
        ("  effects ms per second", mean([g["s_effects"] for g in gpu if "s_effects" in g])),
        ("  draws ms per second", mean([g["s_draws"] for g in gpu if "s_draws" in g])),
        ("  write-back ms per second", mean([g["s_writeBack"] for g in gpu if "s_writeBack" in g])),
        ("  SMAA ms per frame", mean([g["f_smaa"] for g in gpu if "f_smaa" in g])),   # issue 101 M3
        ("groups per second", rate(path, stats, "groups")),
        ("draw calls per second", rate(path, stats, "drawCalls")),
        ("pictures loaded per second", rate(path, stats, "pictureLoads")),
        ("pictures written back per second", rate(path, stats, "pictureStores")),
        ("battle frames per second", rate(path, stats, "gameFrames")),
    ]
    return rows


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    return f"{v:.2f}" if abs(v) < 1000 else f"{v:.0f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="one or two run logs")
    ap.add_argument("--from-tick", type=int, default=0)
    ap.add_argument("--to-tick", type=int, default=1 << 62)
    ap.add_argument("--battle", action="store_true", help="only windows in which battle frames were drawn")
    ap.add_argument("--labels", default="A,B")
    args = ap.parse_args()
    if len(args.logs) > 2:
        ap.error("one or two logs")
    labels = args.labels.split(",")
    tables = [summary(parse(p), args.from_tick, args.to_tick, args.battle) for p in args.logs]
    width = max(len(r[0]) for r in tables[0])
    head = f"{'':{width}}  " + "  ".join(f"{labels[i] if i < len(labels) else i:>12}" for i in range(len(tables)))
    if len(tables) == 2:
        head += f"  {'change':>9}"
    print(head)
    for i, (name, a) in enumerate(tables[0]):
        line = f"{name:{width}}  {fmt(a):>12}"
        if len(tables) == 2:
            b = tables[1][i][1]
            line += f"  {fmt(b):>12}"
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a:
                line += f"  {100.0 * (b - a) / abs(a):+8.1f}%"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
