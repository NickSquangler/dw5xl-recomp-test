#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""The stage's ground grid on the disc (issue 133 step 0): list the stage files in LINKDATA, export one.

LINKDATA.IDX: "SM4L", u32 count, 16-byte entries from +0x10 (start sector, sectors, size, flags); entries may be packed
with KOEI's LZP2 (as app/src/dw5xl_menu_assets.h). A stage file (US entries 2066-2212) starts with u32 64, then section
offsets. The ground section at +0x40 (read by the game's FUN_0019D5A0, US; issue 133 work log): u32 cells x, z
(120, 120), u32 x3, u16 texture count, u16 UV count (+0x50), u32; from +0x5C one 24-byte record per point, rows of
(cells x + 1) points, x fastest:
  +0  f32       height (DW5's y: down is positive, so hills are negative)
  +4  u32       textures: bits 0-6 layer 1, bits 16-22 layer 2, bit 31 two layers, 0x800 / 0x8000000 UV start
                at 0 (layer 1 / 2)
  +8  u32       UV corner entries: bits 0-13 layer 1, bits 16-29 layer 2
  +12 u32       unknown
  +16 4 bytes   colour R G B (A 0x81 unused)
  +20 4 bytes   layer-2 alpha of the cell's corners (x, z), (x, z+1), (x+1, z), (x+1, z+1)
then the texture table (0x28 bytes each: i32 image, flags (2: axes swapped), x0, z0, repeat x, z, kx, kz,
f32 UV step u, v) and the UV corner table (0x20 bytes each: 4 corners' (u, v), in the order above).
Point (ix, iz) lies at stage x = 500 ix, z = 500 iz (the coordinates the game's ground patches use).
The image number selects a GS register block the game builds at load time (TEX0 with the VRAM address it gave the
texture): not on the disc.

Commands (Python 3.9+, standard library only):
  stage_ground.py list <game folder>                     every stage file: entry, grid, heights, field values
  stage_ground.py export <game folder> <entry> --out <dir>
      <dir>/<entry>-height.png (grey, low = dark), -colour.png, -fields.txt, -ground.gltf (the grid as a mesh)

Everything this tool writes is read from the game's disc: keep it out of Git.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import struct
import sys
import zlib

SPACING = 500.0
GRID_AT = 0x40
RECORDS_AT = 0x58
RECORD = 24


def read_index(path: str) -> list:
    with open(path, 'rb') as f:
        d = f.read()
    if d[:4] != b'SM4L':
        raise SystemExit(f'{path}: not a LINKDATA index')
    count = struct.unpack_from('<I', d, 4)[0]
    return [struct.unpack_from('<4I', d, 0x10 + i * 16) for i in range(count) if 0x10 + (i + 1) * 16 <= len(d)]


def unpack_lzp2(d: bytes) -> bytes:
    if d[:4] != b'LZP2':
        return d
    size = struct.unpack_from('<I', d, 8)[0]
    out = bytearray()
    i = 16
    while len(out) < size:
        t = d[i]
        i += 1
        if t < 0x40:
            out += d[i:i + t]
            i += t
        elif t < 0x80:
            out += bytes([d[i + 1]]) * ((((t & 0x3F) << 8) | d[i]) + 4)
            i += 2
        else:
            length, dist = ((t >> 3) & 15) + 3, (((t & 7) << 8) | d[i]) + 1
            i += 1
            for _ in range(length):
                out.append(out[-dist])
    return bytes(out)


class Link:
    def __init__(self, folder: str):
        self.entries = read_index(os.path.join(folder, 'LINKDATA.IDX'))
        self.bin = os.path.join(folder, 'LINKDATA.BIN')

    def raw(self, i: int) -> bytes:
        sector, _, size, _ = self.entries[i]
        with open(self.bin, 'rb') as f:
            f.seek(sector * 2048)
            return f.read(size)

    def get(self, i: int) -> bytes:
        return unpack_lzp2(self.raw(i))


Texture = collections.namedtuple('Texture', 'image flags x0 z0 repeat_x repeat_z kx kz step_u step_v')


class Grid:
    def __init__(self, cells_x, cells_z, points, textures=(), uvs=(), alphas=()):
        self.cells_x, self.cells_z = cells_x, cells_z
        # [(4 bytes before the height = the previous point's alphas, height, textures word, UV word, word 12,
        #   (r, g, b, a))], row by row (the order of step 0, kept for its scripts)
        self.points = points
        self.textures = list(textures)  # [Texture]
        self.uvs = list(uvs)            # [((u, v) x 4 corners)]
        self.alphas = list(alphas)      # [4 bytes] per point: its cell's layer-2 corner alphas

    def layers(self, ix: int, iz: int):
        """[(texture number, UV start at 0)] of the run starting at point (ix, iz): one or two layers"""
        w = self.at(ix, iz)[2]
        out = [(w & 0x7F, bool(w & 0x800))]
        if w >> 31:
            out.append((w >> 16 & 0x7F, bool(w & 0x8000000)))
        return out

    def uv_entry(self, ix: int, iz: int, layer: int) -> int:
        return self.at(ix, iz)[3] >> (16 * layer) & 0x3FFF

    def run_start(self, px: int, pz: int, texture: int, at_zero: bool = False):
        """the game's FUN_0019D8B0: (u, v, step u, step v) of a run of cells along x starting at (px, pz)"""
        t = self.textures[texture]
        if at_zero:
            return 0.0, 0.0, 0.0, 0.0

        def trunc_div(a, b):
            q = abs(a) // abs(b)
            return q if (a >= 0) == (b >= 0) else -q

        def wrap(p, r, k):
            p -= r * trunc_div(p, r)
            if p < 0:
                p += r
            half = (k + (1 if k < 0 else 0)) >> 1   # the game's (k < 0 ? k + 1 : k) >> 1
            return p - (r * trunc_div(half, r) if r <= half else r)
        px, pz = px - t.x0, pz - t.z0
        if not t.flags & 2:
            return f32(wrap(px, t.repeat_x, t.kx) * t.step_u), f32(wrap(pz, t.repeat_z, t.kz) * t.step_v), t.step_u, 0.0
        return f32(wrap(pz, t.repeat_x, t.kz) * t.step_u), f32(wrap(px, t.repeat_z, t.kx) * t.step_v), 0.0, t.step_v

    @property
    def width(self):
        return self.cells_x + 1

    @property
    def depth(self):
        return self.cells_z + 1

    def at(self, ix: int, iz: int):
        return self.points[iz * self.width + ix]


def f32(x: float) -> float:
    return struct.unpack('<f', struct.pack('<f', x))[0]


def parse_stage(d: bytes):
    """the ground grid of a stage file, or None when d is not one"""
    if len(d) < RECORDS_AT or struct.unpack_from('<I', d, 0)[0] != 64:
        return None
    cx, cz = struct.unpack_from('<II', d, GRID_AT)
    if not (1 <= cx <= 1024 and 1 <= cz <= 1024):
        return None
    n = (cx + 1) * (cz + 1)
    if RECORDS_AT + n * RECORD > len(d):
        return None
    first_section = struct.unpack_from('<I', d, 4)[0]
    if first_section and RECORDS_AT + n * RECORD > first_section:
        return None
    points = []
    for k in range(n):
        o = RECORDS_AT + k * RECORD
        head = d[o:o + 4]
        h, w8, w12, w16 = struct.unpack_from('<fIII', d, o + 4)
        points.append((head, h, w8, w12, w16, tuple(d[o + 20:o + 24])))
    alphas = [p[0] for p in points[1:]] + [d[RECORDS_AT + n * RECORD:RECORDS_AT + n * RECORD + 4]]
    ntex, nuv = struct.unpack_from('<HH', d, GRID_AT + 0x10)
    t0 = RECORDS_AT + 4 + n * RECORD
    u0 = t0 + ntex * 0x28
    textures, uvs = [], []
    if u0 + nuv * 0x20 <= len(d) and (not first_section or u0 + nuv * 0x20 <= first_section):
        textures = [Texture(*struct.unpack_from('<8i2f', d, t0 + k * 0x28)) for k in range(ntex)]
        uvs = [tuple(struct.unpack_from('<2f', d, u0 + k * 0x20 + c * 8) for c in range(4)) for k in range(nuv)]
    return Grid(cx, cz, points, textures, uvs, alphas)


def sections(d: bytes) -> list:
    out = []
    for k in range(12):
        v = struct.unpack_from('<I', d, 4 + 4 * k)[0]
        if v == 0x34343434 or v > len(d):
            break
        out.append(v)
    return out


def name_of(d: bytes) -> str:
    s = sections(d)
    if s:
        tail = d[s[-1]:s[-1] + 32].split(b'\0')[0]
        if tail and all(32 <= c < 127 for c in tail):
            return tail.decode('ascii')
    return ''


def summary(g: Grid) -> dict:
    hs = [p[1] for p in g.points]
    return {
        'heights': (min(hs), max(hs)),
        'head': collections.Counter(p[0].hex() for p in g.points).most_common(4),
        'w8': collections.Counter(p[2] for p in g.points).most_common(4),
        'w12': collections.Counter(p[3] for p in g.points).most_common(4),
        'w16': collections.Counter(p[4] for p in g.points).most_common(6),
        'alpha': collections.Counter(p[5][3] for p in g.points).most_common(3),
        'textures': len(g.textures), 'uvs': len(g.uvs),
    }


def write_png(path: str, w: int, h: int, rows: bytes, channels: int) -> None:
    ctype = {1: 0, 3: 2, 4: 6}[channels]
    stride = w * channels
    raw = b''.join(b'\x00' + rows[y * stride:(y + 1) * stride] for y in range(h))

    def chunk(kind, body):
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xFFFFFFFF)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, ctype, 0, 0, 0)) +
                chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def gltf(g: Grid) -> dict:
    """the grid as one mesh in glTF's axes (y up: DW5's y negated), colours as vertex colours"""
    pos, col, idx = bytearray(), bytearray(), bytearray()
    lo = [1e30] * 3
    hi = [-1e30] * 3
    for iz in range(g.depth):
        for ix in range(g.width):
            p = g.at(ix, iz)
            v = (ix * SPACING, -p[1], iz * SPACING)
            pos += struct.pack('<3f', *v)
            lo = [min(a, b) for a, b in zip(lo, v)]
            hi = [max(a, b) for a, b in zip(hi, v)]
            r, gg, b, _ = p[5]
            col += struct.pack('<4f', min(r / 128, 1), min(gg / 128, 1), min(b / 128, 1), 1.0)
    for iz in range(g.cells_z):
        for ix in range(g.cells_x):
            a = iz * g.width + ix
            b, c, d = a + 1, a + g.width, a + g.width + 1
            idx += struct.pack('<6I', a, c, b, b, c, d)
    blob = bytes(pos + col + idx)
    n = g.width * g.depth
    return {
        'asset': {'version': '2.0', 'generator': 'dw5xl stage_ground.py'},
        'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'COLOR_0': 1}, 'indices': 2}]}],
        'buffers': [{'byteLength': len(blob), 'uri': 'data:application/octet-stream;base64,' + base64.b64encode(blob).decode()}],
        'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': len(pos)},
                        {'buffer': 0, 'byteOffset': len(pos), 'byteLength': len(col)},
                        {'buffer': 0, 'byteOffset': len(pos) + len(col), 'byteLength': len(idx)}],
        'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': n, 'type': 'VEC3', 'min': lo, 'max': hi},
                      {'bufferView': 1, 'componentType': 5126, 'count': n, 'type': 'VEC4'},
                      {'bufferView': 2, 'componentType': 5125, 'count': len(idx) // 4, 'type': 'SCALAR'}],
    }


def export(g: Grid, d: bytes, out: str, label: str) -> list:
    os.makedirs(out, exist_ok=True)
    lo, hi = summary(g)['heights']
    span = (hi - lo) or 1.0
    # dark = low ground: DW5's y is down, so a larger y is lower
    grey = bytes(round(255 * (hi - p[1]) / span) for p in g.points)
    write_png(os.path.join(out, f'{label}-height.png'), g.width, g.depth, grey, 1)
    write_png(os.path.join(out, f'{label}-colour.png'), g.width, g.depth,
              b''.join(bytes(min(255, c * 2) for c in p[5][:3]) for p in g.points), 3)
    with open(os.path.join(out, f'{label}-ground.gltf'), 'w', encoding='utf-8') as f:
        json.dump(gltf(g), f)
    with open(os.path.join(out, f'{label}-fields.txt'), 'w', encoding='utf-8') as f:
        f.write(f'# {label}: grid {g.cells_x} x {g.cells_z} cells, heights {lo:g} .. {hi:g}, sections {sections(d)}\n')
        for k, t in enumerate(g.textures):
            f.write(f'# texture {k}: {t}\n')
        for k, u in enumerate(g.uvs):
            f.write(f'# uv {k}: {u}\n')
        f.write('# ix iz height textures uv word12 rgb alphas\n')
        for iz in range(g.depth):
            for ix in range(g.width):
                p = g.at(ix, iz)
                f.write(f'{ix} {iz} {p[1]:g} {p[2]:#x} {p[3]:#x} {p[4]:#x} {bytes(p[5][:3]).hex()} '
                        f'{bytes(g.alphas[iz * g.width + ix]).hex()}\n')
    return [f'{label}-height.png', f'{label}-colour.png', f'{label}-ground.gltf', f'{label}-fields.txt']


def stage_files(link: Link) -> list:
    """(entry, data, grid) of every stage file"""
    out = []
    for i, e in enumerate(link.entries):
        if e[2] < RECORDS_AT:
            continue
        raw = link.raw(i)
        head = raw[:4]
        if head == b'LZP2' or struct.unpack_from('<I', raw, 0)[0] == 64:
            d = link.get(i)
            g = parse_stage(d)
            if g:
                out.append((i, d, g))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('list').add_argument('game')
    e = sub.add_parser('export')
    e.add_argument('game')
    e.add_argument('entry', type=int)
    e.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    link = Link(a.game)
    if a.cmd == 'list':
        files = stage_files(link)
        for i, d, g in files:
            s = summary(g)
            print(f'{i} {len(d)} {name_of(d) or "-"} grid {g.cells_x}x{g.cells_z} heights {s["heights"][0]:g}..{s["heights"][1]:g} '
                  f'textures {s["textures"]} uvs {s["uvs"]} w8 {s["w8"]} w12 {s["w12"]} w16 {s["w16"]}')
        print(f'{len(files)} stage files')
    else:
        g = parse_stage(link.get(a.entry))
        if not g:
            raise SystemExit(f'entry {a.entry}: not a stage file')
        for name in export(g, link.get(a.entry), a.out, str(a.entry)):
            print(os.path.join(a.out, name))
    return 0


if __name__ == '__main__':
    sys.exit(main())
