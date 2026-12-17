# SPDX-License-Identifier: GPL-3.0-only
"""Issue 133: tools/stage_ground.py on a synthetic LINKDATA (no game data): index, LZP2, the stage header and grid
records, the texture and UV tables (with the game's run start), the exported pictures and glTF. Standard library only."""

import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location('stage_ground', os.path.join(HERE, '..', 'stage_ground.py'))
sg = importlib.util.module_from_spec(SPEC)
sys.modules['stage_ground'] = sg
SPEC.loader.exec_module(sg)


TEXTURES = [(4, 9, 0, 0, 2, 2, 0, 0, 0.5, -0.5), (7, 11, 1, 0, 2, 1, 4, 0, 1.0, -1.0)]
UVS = [((0.0, 0.0), (0.0, -0.5), (0.5, 0.0), (0.5, -0.5)), ((0.0, 0.0), (0.0, -1.0), (1.0, 0.0), (1.0, -1.0))]


def stage_file(cx=3, cz=2):
    n = (cx + 1) * (cz + 1)
    tables = b''.join(struct.pack('<8i2f', *t) for t in TEXTURES) + b''.join(struct.pack('<8f', *sum(u, ())) for u in UVS)
    first = sg.RECORDS_AT + n * sg.RECORD + 4 + len(tables)
    head = struct.pack('<I', 64) + struct.pack('<2I', first, first + 16) + b'4444' * 3
    head = head.ljust(sg.GRID_AT, b'\0') + struct.pack('<IIIIHHI', cx, cz, 0, 0, len(TEXTURES), len(UVS), 0)
    head = head.ljust(sg.RECORDS_AT, b'\0')
    recs = b''
    for iz in range(cz + 1):
        for ix in range(cx + 1):
            recs += bytes([0x80, 0, 0x80 if ix else 0, 0]) + struct.pack(
                '<fIII', -100.0 * ix - 10.0 * iz, 0x80010000 | (ix & 1), 0x10000 | (ix & 1), 225)
            recs += bytes([ix, iz, 7, 0x81])
    return head + recs + bytes([1, 2, 3, 4]) + tables + b'\0' * 16 + b'SSD__000________\0'


def lzp2_literal(d: bytes) -> bytes:
    """d packed as LZP2 with literal runs only (the format's simplest valid stream)"""
    body = b''.join(bytes([len(d[i:i + 63])]) + d[i:i + 63] for i in range(0, len(d), 63))
    return b'LZP2' + struct.pack('<fII', 1.01, len(d), len(body) + 16) + body


class StageGroundTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        files = [b'not a stage at all ' * 8, lzp2_literal(stage_file()), stage_file(1, 1)]
        idx, blob = b'', b''
        for f in files:
            idx += struct.pack('<4I', len(blob) // 2048, (len(f) + 2047) // 2048, len(f), 0)
            blob += f.ljust((len(f) + 2047) // 2048 * 2048, b'\0')
        with open(os.path.join(self.dir, 'LINKDATA.IDX'), 'wb') as f:
            f.write(b'SM4L' + struct.pack('<I', len(files)) + b'\0' * 8 + idx)
        with open(os.path.join(self.dir, 'LINKDATA.BIN'), 'wb') as f:
            f.write(blob)

    def tearDown(self):
        self.tmp.cleanup()

    def test_lzp2_runs_and_copies(self):
        # 2 literals, a run of 5 x 'z', a copy of 3 from 7 back
        packed = b'LZP2' + struct.pack('<fII', 1.01, 10, 0) + bytes([2]) + b'ab' + bytes([0x40, 1, ord('z')]) + bytes([0x80, 6])
        self.assertEqual(sg.unpack_lzp2(packed), b'abzzzzzabz')

    def test_finds_and_parses_stages(self):
        link = sg.Link(self.dir)
        files = sg.stage_files(link)
        self.assertEqual([i for i, _, _ in files], [1, 2])
        g = files[0][2]
        self.assertEqual((g.cells_x, g.cells_z, g.width, g.depth), (3, 2, 4, 3))
        p = g.at(2, 1)
        self.assertEqual(p[1], -210.0)
        self.assertEqual(p[0], bytes([0x80, 0, 0x80, 0]))
        self.assertEqual((p[2], p[3], p[4]), (0x80010000, 0x10000, 225))
        self.assertEqual(p[5], (2, 1, 7, 0x81))
        self.assertEqual(sg.name_of(files[0][1]), 'SSD__000________')
        # tables after the records; a point's alphas are the 4 bytes after its colour (the next record's first 4)
        self.assertEqual([tuple(t) for t in g.textures], TEXTURES)
        self.assertEqual(g.uvs, [tuple(u) for u in UVS])
        self.assertEqual(g.alphas[0], bytes([0x80, 0, 0x80, 0]))
        self.assertEqual(g.alphas[-1], bytes([1, 2, 3, 4]))
        self.assertEqual(g.layers(1, 0), [(1, False), (1, False)])
        self.assertEqual(g.layers(2, 0), [(0, False), (1, False)])
        self.assertEqual((g.uv_entry(1, 0, 0), g.uv_entry(1, 0, 1)), (1, 1))

    def test_run_start(self):
        g = sg.stage_files(sg.Link(self.dir))[0][2]
        # texture 0: repeat 2 cells, k 0 -> base = repeat: u = ((px mod 2) - 2) * 0.5, step along x only
        self.assertEqual(g.run_start(0, 0, 0), (-1.0, 1.0, 0.5, 0.0))
        self.assertEqual(g.run_start(3, 1, 0), (-0.5, 0.5, 0.5, 0.0))
        # texture 1: axes swapped (flags 2): u from z (repeat 2, kz 0 -> base 2), v from x - x0 (repeat 1, kx 4 ->
        # base 1 * (2 // 1) = 2), stepping v
        self.assertEqual(g.run_start(2, 1, 1), (-1.0, 2.0, 0.0, -1.0))
        self.assertEqual(g.run_start(-3, 0, 1), (-2.0, 2.0, 0.0, -1.0))
        self.assertEqual(g.run_start(2, 1, 1, at_zero=True), (0.0, 0.0, 0.0, 0.0))

    def test_export(self):
        link = sg.Link(self.dir)
        _, d, g = sg.stage_files(link)[0]
        names = sg.export(g, d, os.path.join(self.dir, 'out'), 'x')
        for n in names:
            self.assertTrue(os.path.isfile(os.path.join(self.dir, 'out', n)))
        with open(os.path.join(self.dir, 'out', 'x-ground.gltf'), encoding='utf-8') as f:
            gl = json.load(f)
        self.assertEqual(gl['accessors'][0]['count'], 12)
        self.assertEqual(gl['accessors'][2]['count'], 3 * 2 * 6)
        self.assertEqual(gl['accessors'][0]['max'], [1500.0, 320.0, 1000.0])   # x 500 ix, up = -height, z 500 iz
        with open(os.path.join(self.dir, 'out', 'x-fields.txt'), encoding='utf-8') as f:
            lines = f.read().splitlines()
        self.assertIn('2 1 -210 0x80010000 0x10000 0xe1 020107 80008000', lines)


if __name__ == '__main__':
    unittest.main()
