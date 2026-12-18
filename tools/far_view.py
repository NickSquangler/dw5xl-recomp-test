#!/usr/bin/env python3
"""Issue 140 M0: a stage's far view (the distant hills drawn before the PS2's depth reset) read from its own LINKDATA
file and written as glTF (game data: write to a local folder, never into Git).

Far-view file (US; entry 448 for stage file 2074 and 451 for 2080: far entry = 445 + stage, stage = (stage file - 2068)
/ 2, found from captures, not yet from the game's code): offsets from +0 (0xFFFFFFFF/0 ends the list):
  +0  texture pack: u32 count, then per item (u32 size?, u32 offset, ...): one TIM2 at 0x50 so far
  +1  a small record (not read)      +2  colour/light constants (not read)
  +3, +4, +5  three parts; each a 16-byte head (not read), then one stage_objects.py group (descriptor: 0xFFFFFFFF,
      texture number, program starts, 0) of prop-program batches; positions in model units (the far camera's
      model-to-view scales them by 100)
  +7  a 24 x 24 grid of floats (not read)
Commands: list <game> [--entry N]; export <game> <stage file entry> --out <dir>.
"""
import argparse
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_ground as sg     # noqa: E402
import stage_objects as so    # noqa: E402

FAR_BASE = 445                # far entry = FAR_BASE + stage
STAGE_FIRST, STAGE_STEP = 2068, 2
PART_SECTIONS = (3, 4, 5)
PART_HEAD = 16


def far_entry(stage_file: int) -> int:
    return FAR_BASE + (stage_file - STAGE_FIRST) // STAGE_STEP


def offsets(d: bytes) -> list:
    """the head's offsets, 0 kept (an empty section), up to the padding or the end"""
    out = []
    for k in range(12):
        v = struct.unpack_from('<I', d, 4 * k)[0] if 4 * k + 4 <= len(d) else 0x28282828
        if v == 0x28282828 or v > len(d):
            break
        out.append(v)
    return out


def part_ranges(d: bytes) -> list:
    """(start, end) of each part's group, absolute"""
    offs = offsets(d)
    ends = sorted(o for o in offs if o) + [len(d)]
    out = []
    for k in PART_SECTIONS:
        if k < len(offs) and offs[k]:
            a = offs[k]
            out.append((a + PART_HEAD, next(e for e in ends if e > a)))
    return out


def parts(d: bytes) -> list:
    """one stage_objects.Mesh per part, with the number of program starts"""
    out = []
    for a, b in part_ranges(d):
        m, runs = so.Mesh(), 0
        for tex, mem in so.chunks(d, a, b):
            runs += 1
            for bt in so.batches(mem):
                m.add(*bt, tex)
        out.append((m, runs))
    return out


class FarTextures:
    """the far file's own pictures for _gltf: texture number n -> the pack's item n"""

    def __init__(self, d: bytes):
        self.d, self.items = d, []
        offs = offsets(d)
        if offs and offs[0] + 4 <= len(d):
            p = offs[0]
            n = struct.unpack_from('<I', d, p)[0]
            for i in range(min(n, 64)):
                off = struct.unpack_from('<I', d, p + 4 + 20 * i + 4)[0]
                self.items.append(p + off)

    def picture(self, number: int):
        if 0 <= number < len(self.items):
            return so.tim2(self.d, self.items[number])
        return None


def cmd_list(args) -> int:
    link = sg.Link(args.game)
    for stage_file, _d, _grid in sg.stage_files(link):
        if args.entry is not None and stage_file != args.entry:
            continue
        e = far_entry(stage_file)
        try:
            d = link.get(e)
        except Exception as ex:   # noqa: BLE001
            print(f'{stage_file}: far entry {e}: unreadable ({ex})')
            continue
        ps = parts(d)
        desc = ', '.join(f'{runs} runs {len(m.tris)} triangles' for m, runs in ps)
        print(f'{stage_file}: far entry {e} ({len(d)} bytes): {desc or "no parts"}')
    return 0


def cmd_export(args) -> int:
    link = sg.Link(args.game)
    e = far_entry(args.entry)
    d = link.get(e)
    try:
        import PIL  # noqa: F401
        tx = FarTextures(d)
    except ImportError:
        tx = None
    ps = [m for m, _runs in parts(d)]
    os.makedirs(args.out, exist_ok=True)
    scale = [[100.0, 0, 0, 0], [0, 100.0, 0, 0], [0, 0, 100.0, 0], [0, 0, 0, 1]]
    flat = [scale[r][c] for c in range(4) for r in range(4)]
    path = os.path.join(args.out, f'{args.entry}-far.gltf')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(so._gltf(ps, [(i, flat) for i in range(len(ps))], f'dw5xl far_view.py, stage {args.entry} far entry {e}', tx), f)
    print(f'{args.entry}: far entry {e}, {len(ps)} parts, {sum(len(m.tris) for m in ps)} triangles -> {path}')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('list')
    a.add_argument('game')
    a.add_argument('--entry', type=int)
    a.set_defaults(fn=cmd_list)
    a = sub.add_parser('export')
    a.add_argument('game')
    a.add_argument('entry', type=int)
    a.add_argument('--out', required=True)
    a.set_defaults(fn=cmd_export)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
