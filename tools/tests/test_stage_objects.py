# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic tests for tools/stage_objects.py (issue 136): a made-up stage file, no game data."""

import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import stage_objects as so  # noqa: E402

TAG_STRIP = 0x303E4000   # GIF tag high word: PRE, PRIM 0x7C (triangle strip), NREG 3
TAG_LIST = 0x303DC000    # PRIM 0x7B (triangles)


def unpack(cmd: int, addr: int, rows: list, fmt: str) -> bytes:
    data = b''.join(struct.pack('<' + fmt, *r) for r in rows)
    return struct.pack('<I', (cmd << 24) | (len(rows) << 16) | 0x8000 | addr) + data


def batch_unpacks(addr: int, tag_hi: int, pos: list, normals=None) -> (bytes, int):
    """one batch's tag, positions, [normals], colours, uvs from addr; returns bytes and the next address"""
    n = len(pos)
    out = unpack(0x6C, addr, [(n | 0x8000, tag_hi, 0x412, 0)], 'IIII')
    a = addr + 1
    out += unpack(0x68, a, pos, 'fff')
    a += n
    if normals:
        out += unpack(0x68, a, normals, 'fff')
        a += n
    out += unpack(0x6C, a, [(64.0, 128.0, 32.0, 128.0)] * n, 'ffff')
    a += n
    out += unpack(0x64, a, [(i * 0.25, 0.5) for i in range(n)], 'ff')
    return out, a + n


def level(groups: list) -> bytes:
    """groups: list of (texture, [batches]); each group one program start; batch = (tag_hi, positions[, normals])"""
    out = b''
    for texture, bs in groups:
        body = unpack(0x6C, 0, [(len(bs), 0, 0, 0)], 'IIII')   # the batch count at the buffer start
        addr = 1
        for b in bs:
            data, addr = batch_unpacks(addr, b[0], b[1], b[2] if len(b) > 2 else None)
            body += data
        body += struct.pack('<I', 0x14000000)   # MSCAL
        body += b'\0' * (-len(body) % 16)
        out += struct.pack('<4I', 16 + len(body), texture, 1, 0) + body
    return out


def stage_file(models: list, parts: list) -> bytes:
    """models: list of level bytes; parts: list of (model, rotation rows, position) as one object each"""
    table = b''
    data = b''
    n = len(models)
    for lv in models:
        table += struct.pack('<2I8x', n * 0x30 + len(data), 0) + struct.pack('<4f4f', -1, -1, -1, 1, 1, 1, 1, 1)
        data += lv
    sec_models = table + data
    sec_objects = b''
    for model, rot, pos in parts:
        head = struct.pack('<8f', 0, 0, 0, 1, 0, 0, 0, 1) + struct.pack('<4I', 1, 0, 0, 0)
        cols = b''.join(struct.pack('<4f', rot[0][c], rot[1][c], rot[2][c], 0) for c in range(3))
        part = (struct.pack('<8f', 0, 0, 0, 1, 0, 0, 0, 1) + cols + struct.pack('<4f', *pos, 1) * 2 +
                struct.pack('<4f', 0, 0, 0, 0) + struct.pack('<4I', 0, model, 0, 0x80808080))
        assert len(part) == 0x90
        sec_objects += head + part
    sec_objects += b'\0' * 0x30   # n = 0 ends the list
    sections = [b'\0' * 16, b'\0' * 16, sec_models, b'\0' * 16, b'\0' * 16, b'\0' * 16, sec_objects, b'\0' * 16,
                b'\0' * 16, b'\0' * 16, b'\0' * 16, b'\0' * 16]
    head_size = 0x40
    offs, body = [], b''
    for s in sections:
        offs.append(head_size + len(body))
        body += s
    return struct.pack('<I12I', 64, *offs) + b'\0' * (head_size - 52) + body


SQUARE = [(0, 0, 0), (100, 0, 0), (0, -200, 0), (100, -200, 0)]   # a strip: 2 triangles
TRI = [(0, 0, 0), (0, 0, 50), (0, -50, 0), (10, 0, 0), (10, 0, 50), (10, -50, 0)]   # a list: 2 triangles


class StageObjectsTest(unittest.TestCase):
    def make(self):
        m0 = level([(7, [(TAG_STRIP, SQUARE)]), (8, [(TAG_LIST, TRI)])])
        m1 = level([(9, [(TAG_STRIP, SQUARE, [(0, 0, 1)] * 4), (TAG_STRIP, SQUARE)])])   # lit batch, then unlit
        rot90 = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        d = stage_file([m0, m1], [(0, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], (1000, -50, 2000)), (1, rot90, (5, 6, 7))])
        return so.Stage(2074, d)

    def test_parse(self):
        st = self.make()
        self.assertEqual(len(st.models), 2)
        self.assertEqual(len(st.objects), 2)
        self.assertEqual(st.objects[0][2][0][0], 0)
        self.assertEqual(st.objects[0][2][0][2], (1000.0, -50.0, 2000.0))
        self.assertEqual(st.objects[1][2][0][1], [[0, 0, 1], [0, 1, 0], [-1, 0, 0]])

    def test_mesh(self):
        st = self.make()
        m = st.mesh(0)
        self.assertEqual(len(m.pos), 10)
        self.assertEqual(len(m.tris), 4)
        self.assertEqual(m.tex, [7, 7, 8, 8])
        self.assertEqual(m.col[0], (64.0, 128.0, 32.0, 128.0))
        self.assertEqual(m.uv[1], (0.25, 0.5))
        m1 = st.mesh(1)   # the lit batch's normals are skipped, not read as colours
        self.assertEqual(len(m1.pos), 8)
        self.assertEqual(m1.col[0], (64.0, 128.0, 32.0, 128.0))
        self.assertEqual(m1.col[4], (64.0, 128.0, 32.0, 128.0))

    def test_strip_winding(self):
        self.assertEqual(so.triangles(4, 4), [(0, 1, 2), (2, 1, 3)])
        self.assertEqual(so.triangles(3, 6), [(0, 1, 2), (3, 4, 5)])
        self.assertEqual(so.triangles(5, 4), [(0, 1, 2), (0, 2, 3)])

    def test_export_round_trip(self):
        st = self.make()
        with tempfile.TemporaryDirectory() as tmp:
            m = st.mesh(0)
            path = os.path.join(tmp, 'm.gltf')
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(so._gltf([m], [(0, None)], 'test'), f)
            self.assertEqual(so.read_gltf_positions(path), [tuple(float(c) for c in p) for p in m.pos])

    def test_placement_matrix(self):
        rot90 = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        mat = so.placement_matrix(rot90, (5, 6, 7))
        # DW5 point (1, 0, 0) -> (0, 0, -1) + (5, 6, 7); in glTF axes (y negated): (5, -6, 6)
        x = [mat[0] * 1 + mat[12], mat[1] * 1 + mat[13], mat[2] * 1 + mat[14]]
        self.assertEqual(x, [5, -6, 6])
        y = [mat[4] * 2 + mat[12], mat[5] * 2 + mat[13], mat[6] * 2 + mat[14]]   # glTF (0, 2, 0) = DW5 (0, -2, 0)
        self.assertEqual(y, [5, -4, 7])

    def test_geometry_names_shape_only(self):
        st = self.make()
        self.assertEqual(len(st.geometry(0)), 16)   # 64-bit FNV-1a, shared with the C++ reader (M2)
        self.assertNotEqual(st.geometry(0), st.geometry(1))


    def test_tim2_4bit(self):
        # a 2x2 4-bit image with a 16-colour 32-bit palette: pixels 1, 2 / 3, 0
        clut = b''.join(struct.pack('<4B', i * 10, i * 12, i * 15, 0x80 if i else 0x40) for i in range(16))
        image = bytes([0x21, 0x03])
        head = struct.pack('<IIIHHBBBBHH', 0x30 + len(image) + len(clut), len(clut), len(image), 0x30, 16, 0, 1, 3, 4, 2, 2)
        head += b'\0' * (0x30 - len(head))
        d = b'TIM2' + struct.pack('<BBH', 4, 0, 1) + b'\0' * 8 + head + image + clut
        w, h, rgba = so.tim2(d)
        self.assertEqual((w, h), (2, 2))
        self.assertEqual(rgba[0:4], bytes((10, 12, 15, 255)))
        self.assertEqual(rgba[4:8], bytes((20, 24, 30, 255)))
        self.assertEqual(rgba[8:12], bytes((30, 36, 45, 255)))
        self.assertEqual(rgba[12:16], bytes((0, 0, 0, 128)))


if __name__ == '__main__':
    unittest.main()
