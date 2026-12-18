#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""The stage objects on the disc (issue 136): list them, export the models and stages to glTF, write a catalogue.

A stage file (US LINKDATA entries 2066-2212, see stage_ground.py) has 12 section offsets from +4. Read by the game's
loader FUN_0019D5A0 -> FUN_0019D000 (US; notes/issues/136-stage-objects/work.md):
  section 2  the model table: 0x30 bytes per model, count = the first offset / 0x30:
             +0x00 u32 offset of the near level (from the section's start), +0x04 of the far level (0 = none),
             +0x10 box min (x, y, z, 1), +0x20 box max; a level is a VIF packet for the VU1 prop program.
  section 6  the object list: records of 0x30 + n * 0x90 bytes, until n = 0:
             +0x00 box min, +0x10 box max (world), +0x20 u32 n parts, +0x24 u32 kind (bit 31 a flag), +0x28 offset;
             per part (0x90): +0x00/+0x10 world box, +0x20 rotation 3x3 by columns (rows of 4 floats: the placement's
             columns), +0x50 position, +0x60 position again, +0x70 angles (radians), +0x80 u32, +0x84 u32 model
             (0x80000000 = none: a point), +0x88 u32 flags, +0x8C 4 bytes.
A level's VIF packet writes VU1 memory; at each MSCAL/MSCNT the program reads it from the buffer start: x = the
batch count, then per batch a GIF tag (NLOOP = the vertex count n, PRIM: 3 triangles, 4 strip, 5 fan), n positions
(V3-32), n colours (V4-32, 128 = full), n texture coordinates (V2-32, s, t) (issue 101's prop layout,
app/src/dw5xl_native_decoders.cpp decodeWorldBatch with Kind::Prop). The same model may have different numbers in
different stages and its packet carries stage-specific texture addresses; a model's identity across stages is the
64-bit FNV-1a of its near level's positions as written (`geometry`, 16 hex digits).

Axes: DW5's y points down; glTF's y up: exports negate y (and keep x, z), so the handedness flips: triangle order is
reversed to keep the faces' sides.

Commands (Python 3.9+, standard library only):
  stage_objects.py list <game folder> [entry]                 objects, parts, models and kinds per stage file
  stage_objects.py export <game folder> <entry> --out <dir>   <dir>/models/<geometry>.gltf (each model, near level;
                                                              far level as <geometry>-far.gltf) and <entry>-scene.gltf
  stage_objects.py catalogue <game folder> --out <file>       every model over all stages: geometry, instances,
                                                              stages, size, kinds, triangles, class (a guess, to edit)
  stage_objects.py previews <game folder> <catalogue> --out <dir> [--size 192]
      <dir>/previews/<geometry>.png (three-quarter view, vertex colours, no textures; needs Pillow) and
      <dir>/sheets/sheet_NNN.png (30 per sheet in catalogue order: number, geometry, class, placements, size)

Everything this tool writes is read from the game's disc: keep it out of Git.
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_ground as sg  # noqa: E402

MODELS, OBJECTS = 2, 6
NO_MODEL = 0x80000000
MODEL_ENTRY = 0x30
RECORD_HEAD = 0x30
PART = 0x90


# ---------------------------------------------------------------- VIF packet -> batches

def _unpack(d: bytes, k: int, cmd: int, num: int, usn: bool):
    """values of one UNPACK: list of tuples (components), and the byte size of its data"""
    vn, vl = (cmd >> 2) & 3, cmd & 3
    comps = vn + 1
    if vl == 3:   # V4-5 (16-bit RGBA5551)
        size = 2 * num
        vals = []
        for i in range(num):
            h = struct.unpack_from('<H', d, k + 2 * i)[0]
            vals.append(((h & 31) << 3, ((h >> 5) & 31) << 3, ((h >> 10) & 31) << 3, (h >> 15) << 7))
        return vals, (size + 3) // 4 * 4
    width = (4, 2, 1)[vl]
    fmt = {4: 'i', 2: 'H' if usn else 'h', 1: 'B' if usn else 'b'}[width]
    size = width * comps * num
    vals = []
    for i in range(num):
        o = k + i * width * comps
        if width == 4:
            vals.append(struct.unpack_from('<%dI' % comps, d, o))   # raw words: floats or integers as written
        else:
            vals.append(struct.unpack_from('<%d%s' % (comps, fmt), d, o))
    return vals, (size + 3) // 4 * 4


def chunks(d: bytes, start: int, end: int):
    """play the VIF packet into a 1024-qword memory; yield (texture, memory as lists of 4 raw words) at each program
    start. A level is a series of groups, one per texture: a 16-byte descriptor (4 u32: the group's byte size or
    0xFFFFFFFF for the last, the texture number, the number of program starts in the group, 0; read by the game,
    not sent), then VIF codes with that many MSCALs; the next descriptor starts on a 16-byte boundary."""
    mem = [[0, 0, 0, 0] for _ in range(1024)]
    cl = wl = 1
    k = start
    texture, left = -1, 0
    while k + 4 <= end:
        if left == 0:
            k = (k + 15) // 16 * 16
            if k + 16 > end:
                return
            _size, texture, left, zero = struct.unpack_from('<4I', d, k)
            if left == 0 or left > 1024 or zero != 0:
                return
            k += 16
            continue
        w = struct.unpack_from('<I', d, k)[0]
        cmd, num, imm = (w >> 24) & 0x7F, (w >> 16) & 0xFF, w & 0xFFFF
        k += 4
        if cmd & 0x60 == 0x60:
            n = num or 256
            vals, size = _unpack(d, k, cmd & 0x6F | 0x60, n, bool(imm & 0x4000))
            addr = imm & 0x3FF
            for i, v in enumerate(vals):
                q = addr + (i if cl >= wl else (i // wl) * cl + i % wl)
                slot = mem[q & 0x3FF]
                for c, x in enumerate(v):
                    slot[c] = x & 0xFFFFFFFF if isinstance(x, int) else x
            k += size
        elif cmd == 0x01:
            cl, wl = imm & 0xFF, (imm >> 8) & 0xFF
        elif cmd in (0x14, 0x15, 0x17):
            yield texture, [list(q) for q in mem]
            left -= 1
        elif cmd == 0x20:
            k += 4
        elif cmd in (0x30, 0x31):
            k += 16
        elif cmd == 0x4A:
            k += 8 * (num or 256)
        elif cmd in (0x50, 0x51):
            k += 16 * (imm or 65536)
        # others (NOP, OFFSET, BASE, ITOP, STMOD, MSKPATH3, MARK, FLUSH*) carry no data


def f32(word: int) -> float:
    return struct.unpack('<f', struct.pack('<I', word & 0xFFFFFFFF))[0]


def batches(mem) -> list:
    """the prop program's input at the buffer start: list of (prim, positions, colours, uvs)"""
    count = mem[0][0]
    if not 0 < count <= 64:
        return []
    out = []
    p = 1
    for _ in range(count):
        tag = mem[p][0] | (mem[p][1] << 32)
        n = tag & 0x7FFF
        prim = (tag >> 47) & 7 if (tag >> 46) & 1 else 4
        p += 1
        if n == 0 or n > 1024 or p + 3 * n > 1024:
            return out
        pos = [tuple(f32(x) for x in mem[p + i][:3]) for i in range(n)]
        # the lit (building) programs send n normals after the positions (issue 101: Kind::Building): unit vectors
        nrm = [tuple(f32(x) for x in mem[p + n + i][:3]) for i in range(n)]
        lit = all(abs(math.sqrt(sum(c * c for c in v)) - 1.0) < 0.02 for v in nrm)
        k = p + (2 * n if lit else n)
        if k + 2 * n > 1024:
            return out
        col = [tuple(f32(x) for x in mem[k + i]) for i in range(n)]
        uv = [tuple(f32(x) for x in mem[k + n + i][:2]) for i in range(n)]
        out.append((prim, pos, col, uv))
        p = k + 2 * n
    return out


def triangles(prim: int, n: int) -> list:
    if prim == 3:
        return [(i, i + 1, i + 2) for i in range(0, n - 2, 3)]
    if prim == 5:
        return [(0, i, i + 1) for i in range(1, n - 1)]
    return [(i, i + 1, i + 2) if i % 2 == 0 else (i + 1, i, i + 2) for i in range(n - 2)]


class Mesh:
    def __init__(self):
        self.pos, self.col, self.uv, self.tris, self.tex = [], [], [], [], []   # tex: texture number per triangle

    def add(self, prim, pos, col, uv, texture=-1):
        base = len(self.pos)
        self.pos += pos
        self.col += col
        self.uv += uv
        for a, b, c in triangles(prim, len(pos)):
            if len({pos[a], pos[b], pos[c]}) == 3:   # strips repeat points to turn: no zero-area triangles
                self.tris.append((base + a, base + b, base + c))
                self.tex.append(texture)

    def box(self):
        if not self.pos:
            return (0, 0, 0), (0, 0, 0)
        return tuple(min(p[i] for p in self.pos) for i in range(3)), tuple(max(p[i] for p in self.pos) for i in range(3))


def level_mesh(d: bytes, start: int, end: int) -> Mesh:
    m = Mesh()
    for texture, mem in chunks(d, start, end):
        for b in batches(mem):
            m.add(*b, texture)
    return m


# ---------------------------------------------------------------- stage file

class Stage:
    def __init__(self, entry: int, d: bytes):
        self.entry, self.d = entry, d
        offs = sg.sections(d)
        self.offs = offs + [len(d)]
        s2, s3 = offs[MODELS], offs[MODELS + 1]
        first = struct.unpack_from('<I', d, s2)[0] if s3 > s2 else 0
        count = first // MODEL_ENTRY if first and first % MODEL_ENTRY == 0 else 0
        self.models = []   # (near offset, far offset, box min, box max), offsets absolute
        for i in range(count):
            a, b = struct.unpack_from('<2I', d, s2 + i * MODEL_ENTRY)
            lo = struct.unpack_from('<3f', d, s2 + i * MODEL_ENTRY + 0x10)
            hi = struct.unpack_from('<3f', d, s2 + i * MODEL_ENTRY + 0x20)
            self.models.append((s2 + a if a else 0, s2 + b if b else 0, lo, hi))
        starts = sorted({x for m in self.models for x in m[:2] if x} | {s3})
        self._end = {x: next(y for y in starts if y > x) for x in starts if x < s3}
        self.objects = []   # (kind, flag, [(model, rotation rows, position, angles, flags, bytes8c)])
        o, end = offs[OBJECTS], offs[OBJECTS + 1]
        while o + RECORD_HEAD <= end:
            n, kind = struct.unpack_from('<2I', d, o + 0x20)
            if n == 0 or n > 4096 or o + RECORD_HEAD + n * PART > end:
                break
            parts = []
            for k in range(n):
                p = o + RECORD_HEAD + k * PART
                cols = [struct.unpack_from('<3f', d, p + 0x20 + 16 * c) for c in range(3)]
                rot = [[cols[c][r] for c in range(3)] for r in range(3)]
                parts.append((struct.unpack_from('<I', d, p + 0x84)[0], rot, struct.unpack_from('<3f', d, p + 0x50),
                              struct.unpack_from('<3f', d, p + 0x70), struct.unpack_from('<I', d, p + 0x88)[0],
                              d[p + 0x8C:p + 0x90]))
            self.objects.append((kind & 0x7FFFFFFF, kind >> 31, parts))
            o += RECORD_HEAD + n * PART
        self.tail = end - o

    def mesh(self, model: int, far: bool = False) -> Mesh:
        start = self.models[model][1 if far else 0]
        return level_mesh(self.d, start, self._end[start]) if start else Mesh()

    def geometry(self, model: int) -> str:
        m = self.mesh(model)
        if not m.pos:
            return 'empty'
        return '%016x' % fnv1a(b''.join(struct.pack('<3f', *p) for p in m.pos))


def textures_of(folder: str, st: 'Stage'):
    """the stage's pictures (Textures) when Pillow is installed, else None"""
    try:
        import PIL  # noqa: F401
    except ImportError:
        return None
    return Textures(st, sg.Link(folder).get(st.entry - 1))


def fnv1a(data: bytes) -> int:
    """64-bit FNV-1a: the shape's name (app/src/dw5xl_stage_objects.cpp computes the same)"""
    h = 0xcbf29ce484222325
    for b in data:
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def stages(folder: str, only=None):
    link = sg.Link(folder)
    for entry, d, _grid in sg.stage_files(link):
        if only is None or entry == only:
            yield Stage(entry, d)


# ---------------------------------------------------------------- textures

def tim2(d: bytes, o: int = 0):
    """the first picture of a TIM2 image at o: (width, height, RGBA bytes) with alpha 0x80 -> 255, or None"""
    if d[o:o + 4] != b'TIM2':
        return None
    p = o + 16
    total, clut_size, image_size, header = struct.unpack_from('<IIIH', d, p)
    colours, _fmt, _mips, clut_type, image_type, w, h = struct.unpack_from('<HBBBBHH', d, p + 14)
    pix = p + header
    clut = pix + image_size

    def rgba(c):
        return bytes((c[0], c[1], c[2], min(255, c[3] * 2)))

    def colour16(v):
        return bytes((((v & 31) << 3), ((v >> 5) & 31) << 3, ((v >> 10) & 31) << 3, 255 if v >> 15 else 0))
    pal = []
    if image_type in (4, 5):
        kind = clut_type & 0x1F
        for i in range(colours):
            if kind == 3:
                pal.append(rgba(d[clut + 4 * i:clut + 4 * i + 4]))
            elif kind == 2:
                pal.append(rgba(d[clut + 3 * i:clut + 3 * i + 3] + b'\x80'))
            else:
                pal.append(colour16(struct.unpack_from('<H', d, clut + 2 * i)[0]))
        if image_type == 5 and not clut_type & 0x80 and len(pal) == 256:   # CSM1: swap the 8-colour blocks 1 and 2 of every 32
            pal = [pal[(i & ~0x18) | ((i & 8) << 1) | ((i & 16) >> 1)] for i in range(256)]
    out = bytearray()
    if image_type == 4:
        for i in range(w * h):
            b = d[pix + i // 2]
            out += pal[(b >> 4) if i & 1 else (b & 15)] if pal else b'\0\0\0\0'
    elif image_type == 5:
        for i in range(w * h):
            out += pal[d[pix + i]]
    elif image_type == 3:
        for i in range(w * h):
            out += rgba(d[pix + 4 * i:pix + 4 * i + 4])
    elif image_type == 2:
        for i in range(w * h):
            out += rgba(d[pix + 3 * i:pix + 3 * i + 3] + b'\x80')
    elif image_type == 1:
        for i in range(w * h):
            out += colour16(struct.unpack_from('<H', d, pix + 2 * i)[0])
    else:
        return None
    return w, h, bytes(out)


class Textures:
    """a stage's pictures: the LINKDATA entry before the stage file (entry - 1) holds u32 count, then 20 bytes per item (u32 size,
    u32 offset, u32 image index, u32 flags: low byte 1/2 a picture, 3 a mip level of picture `index`, u16 VRAM page,
    u16 palette page); each item is a TIM2 image (loaded by FUN_001A0250). Section 1 of the stage file is the image
    table (0x40 bytes per texture number: 4 (value, register) pairs; on disc TEX0's value is the item index, which
    FUN_0019D300 replaces with the uploaded TEX0)."""

    def __init__(self, stage: 'Stage', partner: bytes):
        self.items = []
        if len(partner) >= 4:
            n = struct.unpack_from('<I', partner, 0)[0]
            for i in range(min(n, 4096)):
                _size, off, _index, flags = struct.unpack_from('<4I', partner, 4 + 20 * i)
                self.items.append((off, flags & 0xFF))
        self.partner = partner
        s1, s2 = stage.offs[1], stage.offs[2]
        self.table = []
        for o in range(s1, s2 - 0x3F, 0x40):
            item = None
            for k in range(4):
                value, reg = struct.unpack_from('<QQ', stage.d, o + 16 * k)
                if reg == 0x06:
                    item = value & 0xFFFFFFFF
            self.table.append(item)
        self._cache = {}

    def picture(self, number: int):
        """(w, h, rgba) for a model's texture number, or None"""
        if number in self._cache:
            return self._cache[number]
        pic = None
        if 0 <= number < len(self.table) and self.table[number] is not None and self.table[number] < len(self.items):
            off, kind = self.items[self.table[number]]
            if kind in (1, 2):
                pic = tim2(self.partner, off)
        self._cache[number] = pic
        return pic


# ---------------------------------------------------------------- glTF

def _png(w: int, h: int, rgba: bytes) -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.frombytes('RGBA', (w, h), rgba).save(buf, 'PNG')
    return buf.getvalue()


def _gltf(meshes: list, nodes: list, generator: str, textures: 'Textures' = None) -> dict:
    """meshes: list of Mesh; nodes: list of (mesh index, 4x4 column-major matrix or None); with `textures` (needs
    Pillow) one primitive and material per texture number, the pictures embedded as PNG, alpha masked at 0.5"""
    blob = bytearray()
    views, accessors, gmeshes = [], [], []
    materials = [{'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1], 'metallicFactor': 0,
                                           'roughnessFactor': 1}, 'doubleSided': True}]
    images, gtextures, material_of = [], [], {}

    def view(data: bytes):
        while len(blob) % 4:
            blob.append(0)
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(data)})
        blob.extend(data)
        return len(views) - 1

    def material(number: int) -> int:
        if textures is None or number < 0:
            return 0
        if number not in material_of:
            pic = textures.picture(number)
            if pic is None:
                material_of[number] = 0
            else:
                images.append({'bufferView': view(_png(*pic)), 'mimeType': 'image/png'})
                gtextures.append({'source': len(images) - 1, 'sampler': 0})
                materials.append({'name': f'texture {number}', 'pbrMetallicRoughness': {
                    'baseColorTexture': {'index': len(gtextures) - 1}, 'metallicFactor': 0, 'roughnessFactor': 1},
                    'alphaMode': 'MASK', 'alphaCutoff': 0.5, 'doubleSided': True})
                material_of[number] = len(materials) - 1
        return material_of[number]
    for m in meshes:
        pos = [(p[0], -p[1], p[2]) for p in m.pos]   # y up
        lo = [min(p[i] for p in pos) for i in range(3)] if pos else [0, 0, 0]
        hi = [max(p[i] for p in pos) for i in range(3)] if pos else [0, 0, 0]
        a_pos = len(accessors)
        accessors.append({'bufferView': view(b''.join(struct.pack('<3f', *p) for p in pos)), 'componentType': 5126,
                          'count': len(pos), 'type': 'VEC3', 'min': lo, 'max': hi})
        accessors.append({'bufferView': view(b''.join(struct.pack('<4f', *(min(max(c / 128.0, 0.0), 1.0) for c in col))
                                                      for col in m.col)),
                          'componentType': 5126, 'count': len(m.col), 'type': 'VEC4'})
        accessors.append({'bufferView': view(b''.join(struct.pack('<2f', *u) for u in m.uv)), 'componentType': 5126,
                          'count': len(m.uv), 'type': 'VEC2'})
        groups = collections.OrderedDict()
        for t, tri in zip(m.tex or [-1] * len(m.tris), m.tris):
            groups.setdefault(t if textures is not None else -1, []).append(tri)
        prims = []
        for t, tris in groups.items():
            accessors.append({'bufferView': view(b''.join(struct.pack('<3I', a, c, b) for a, b, c in tris)),
                              'componentType': 5125, 'count': 3 * len(tris), 'type': 'SCALAR'})
            prims.append({'attributes': {'POSITION': a_pos, 'COLOR_0': a_pos + 1, 'TEXCOORD_0': a_pos + 2},
                          'indices': len(accessors) - 1, 'material': material(t)})
        gmeshes.append({'primitives': prims or [{'attributes': {'POSITION': a_pos}, 'material': 0}]})
    gnodes = []
    for mi, mat in nodes:
        n = {'mesh': mi}
        if mat is not None:
            n['matrix'] = mat
        gnodes.append(n)
    out = {
        'asset': {'version': '2.0', 'generator': generator},
        'scene': 0, 'scenes': [{'nodes': list(range(len(gnodes)))}], 'nodes': gnodes, 'meshes': gmeshes,
        'materials': materials,
        'buffers': [{'byteLength': len(blob), 'uri': 'data:application/octet-stream;base64,' + base64.b64encode(bytes(blob)).decode()}],
        'bufferViews': views, 'accessors': accessors,
    }
    if images:
        out.update({'images': images, 'textures': gtextures, 'samplers': [{'magFilter': 9729, 'minFilter': 9987}]})
    return out


def placement_matrix(rot, pos) -> list:
    """the part's placement in glTF's axes (y negated on both sides: F R F, F = diag(1, -1, 1)), column-major"""
    f = (1.0, -1.0, 1.0)
    r = [[f[i] * rot[i][j] * f[j] for j in range(3)] for i in range(3)]
    t = (pos[0], -pos[1], pos[2])
    return [r[0][0], r[1][0], r[2][0], 0.0, r[0][1], r[1][1], r[2][1], 0.0,
            r[0][2], r[1][2], r[2][2], 0.0, t[0], t[1], t[2], 1.0]


def read_gltf_positions(path: str) -> list:
    """the first mesh's positions as written (y negated back): for the round-trip check"""
    with open(path, encoding='utf-8') as f:
        g = json.load(f)
    blob = base64.b64decode(g['buffers'][0]['uri'].split(',', 1)[1])
    a = g['accessors'][g['meshes'][0]['primitives'][0]['attributes']['POSITION']]
    v = g['bufferViews'][a['bufferView']]
    return [(x, -y, z) for x, y, z in struct.iter_unpack('<3f', blob[v['byteOffset']:v['byteOffset'] + v['byteLength']])]


# ---------------------------------------------------------------- commands

def guess_class(size, kinds, geometry='') -> str:
    sx, sy, sz = size
    if geometry == 'empty':
        return 'empty'
    if kinds == {105}:
        return 'torch?'
    if max(sx, sz) >= 3000:
        return 'building/wall?'
    if sy >= 800:
        return 'tree?'
    if sy < 60:
        return 'flat?'
    return '?'


def cmd_list(args) -> int:
    for st in stages(args.game, args.entry):
        parts = sum(len(p) for _, _, p in st.objects)
        kinds = collections.Counter(k for k, _, _ in st.objects)
        print(f'{st.entry}: objects {len(st.objects)} parts {parts} models {len(st.models)} '
              f'unread after the list {st.tail} kinds {dict(kinds.most_common())}')
    return 0


def cmd_export(args) -> int:
    st = next(stages(args.game, args.entry), None)
    if st is None:
        print(f'entry {args.entry} is not a stage file')
        return 1
    os.makedirs(os.path.join(args.out, 'models'), exist_ok=True)
    tx = textures_of(args.game, st)
    meshes, index, names = [], {}, []
    for i in range(len(st.models)):
        m = st.mesh(i)
        geo = st.geometry(i)
        names.append(geo)
        with open(os.path.join(args.out, 'models', f'{geo}.gltf'), 'w', encoding='utf-8') as f:
            json.dump(_gltf([m], [(0, None)], f'dw5xl stage_objects.py, stage {st.entry} model {i}', tx), f)
        if st.models[i][1]:
            with open(os.path.join(args.out, 'models', f'{geo}-far.gltf'), 'w', encoding='utf-8') as f:
                json.dump(_gltf([st.mesh(i, True)], [(0, None)], f'dw5xl stage_objects.py, stage {st.entry} model {i} far', tx), f)
        index[i] = len(meshes)
        meshes.append(m)
    nodes = []
    for _kind, _flag, parts in st.objects:
        for model, rot, pos, _ang, _fl, _b in parts:
            if model != NO_MODEL and model in index:
                nodes.append((index[model], placement_matrix(rot, pos)))
    with open(os.path.join(args.out, f'{st.entry}-scene.gltf'), 'w', encoding='utf-8') as f:
        json.dump(_gltf(meshes, nodes, f'dw5xl stage_objects.py, stage {st.entry}', tx), f)
    with open(os.path.join(args.out, f'{st.entry}-models.txt'), 'w', encoding='utf-8') as f:
        f.write('# model geometry vertices triangles size_x size_y size_z far\n')
        for i, m in enumerate(meshes):
            lo, hi = m.box()
            f.write(f'{i} {names[i]} {len(m.pos)} {len(m.tris)} {hi[0]-lo[0]:.0f} {hi[1]-lo[1]:.0f} {hi[2]-lo[2]:.0f} '
                    f'{1 if st.models[i][1] else 0}\n')
    print(f'{st.entry}: {len(meshes)} models, {len(nodes)} placed parts -> {args.out}')
    return 0


def cmd_catalogue(args) -> int:
    rows = {}
    for st in stages(args.game):
        geos = {}
        for _kind, _flag, parts in st.objects:
            for model, *_ in parts:
                if model == NO_MODEL or model >= len(st.models):
                    continue
                if model not in geos:
                    m = st.mesh(model)
                    lo, hi = m.box()
                    geos[model] = (st.geometry(model), (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), len(m.tris))
                geo, size, tris = geos[model]
                r = rows.setdefault(geo, {'instances': 0, 'stages': collections.Counter(), 'kinds': collections.Counter(),
                                          'size': size, 'tris': tris})
                r['instances'] += 1
                r['stages'][st.entry] += 1
                r['kinds'][_kind] += 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('# issue 136 catalogue: one line per model shape over all stages, most placed first.\n'
                '# class is a guess from size and kind: edit it (tree, bush, grass, torch, brazier, fence, rock,\n'
                '# building, prop, ...); the geometry names the model in replacement lists. Game-derived: keep local.\n'
                '# geometry\tclass\tinstances\tstages\tsize_x\tsize_y\tsize_z\ttriangles\tkinds\tstage_entries\n')
        for geo, r in sorted(rows.items(), key=lambda x: -x[1]['instances']):
            sx, sy, sz = r['size']
            kinds = set(r['kinds'])
            f.write(f"{geo}\t{guess_class(r['size'], kinds, geo)}\t{r['instances']}\t{len(r['stages'])}\t{sx:.0f}\t{sy:.0f}\t"
                    f"{sz:.0f}\t{r['tris']}\t{','.join(map(str, sorted(kinds)))}\t"
                    f"{','.join(map(str, sorted(r['stages'])))}\n")
    print(f'{len(rows)} models, {sum(r["instances"] for r in rows.values())} placed parts -> {args.out}')
    return 0


def render(m: Mesh, size: int = 192, textures: 'Textures' = None):
    """a three-quarter view of the model: textured (alpha below 0.5 left out) where `textures` has the picture, else
    flat-shaded with its vertex colours; a depth buffer; a Pillow image"""
    from PIL import Image
    bg = (40, 44, 52)
    if not m.tris:
        return Image.new('RGB', (size, size), bg)
    ay, ax = math.radians(35), math.radians(-20)
    cy, sy_, cx, sx_ = math.cos(ay), math.sin(ay), math.cos(ax), math.sin(ax)
    light = (0.4, 0.8, -0.45)

    def view(p):
        x, y, z = p[0], -p[1], p[2]   # y up
        x, z = x * cy - z * sy_, x * sy_ + z * cy
        y, z = y * cx - z * sx_, y * sx_ + z * cx
        return x, y, z
    v = [view(p) for p in m.pos]
    lo = [min(p[i] for p in v) for i in range(2)]
    hi = [max(p[i] for p in v) for i in range(2)]
    span = max(hi[0] - lo[0], hi[1] - lo[1], 1e-6)
    sc = (size - 8) / span
    ox = (size - (hi[0] - lo[0]) * sc) / 2
    oy = (size - (hi[1] - lo[1]) * sc) / 2
    sv = [(ox + (p[0] - lo[0]) * sc, size - (oy + (p[1] - lo[1]) * sc), p[2]) for p in v]
    rgb = bytearray(bytes(bg) * (size * size))
    depth = [1e30] * (size * size)
    tex = m.tex or [-1] * len(m.tris)
    for (a, b, c), t in zip(m.tris, tex):
        pa, pb, pc = v[a], v[b], v[c]
        u = [pb[i] - pa[i] for i in range(3)]
        w = [pc[i] - pa[i] for i in range(3)]
        n = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
        ln = math.sqrt(sum(x * x for x in n)) or 1.0
        shade = 0.5 + 0.5 * abs(sum(n[i] * light[i] for i in range(3)) / ln)
        pic = textures.picture(t) if textures is not None and t >= 0 else None
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = sv[a], sv[b], sv[c]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-9:
            continue
        minx, maxx = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, size - 1)
        miny, maxy = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, size - 1)
        ca, cb, cc = m.col[a], m.col[b], m.col[c]
        ua, ub, uc = m.uv[a], m.uv[b], m.uv[c]
        if pic:
            pw, ph, pix = pic
        else:
            flat = [max(0, min(255, int(min((ca[k] + cb[k] + cc[k]) / 384.0, 1.6) * 160 * shade))) for k in range(3)]
        inv = 1.0 / area
        for py in range(miny, maxy + 1):
            fy = py + 0.5
            for px in range(minx, maxx + 1):
                fx = px + 0.5
                l1 = ((fx - x0) * (y2 - y0) - (x2 - x0) * (fy - y0)) * inv
                l2 = ((x1 - x0) * (fy - y0) - (fx - x0) * (y1 - y0)) * inv
                l0 = 1.0 - l1 - l2
                if l0 < 0 or l1 < 0 or l2 < 0:
                    continue
                z = l0 * z0 + l1 * z1 + l2 * z2
                k = py * size + px
                if z >= depth[k]:
                    continue
                if pic:
                    s_ = l0 * ua[0] + l1 * ub[0] + l2 * uc[0]
                    t_ = l0 * ua[1] + l1 * ub[1] + l2 * uc[1]
                    q = (int(t_ * ph) % ph * pw + int(s_ * pw) % pw) * 4
                    if pix[q + 3] < 128:
                        continue
                    f = shade * (l0 * ca[0] + l1 * cb[0] + l2 * cc[0]) / 128.0
                    col = tuple(max(0, min(255, int(pix[q + j] * f))) for j in range(3))
                else:
                    col = flat
                depth[k] = z
                rgb[3 * k:3 * k + 3] = bytes(col)
    return Image.frombytes('RGB', (size, size), bytes(rgb))


def cmd_previews(args) -> int:
    """one picture per catalogue model (from the first stage that places it) and contact sheets in catalogue order"""
    from PIL import Image, ImageDraw
    rows = [l.rstrip('\n').split('\t') for l in open(args.catalogue, encoding='utf-8') if not l.startswith('#')]
    want = {r[0]: int(r[9].split(',')[0]) for r in rows if r[0] != 'empty' and r[9]}
    by_stage = {}
    for geo, entry in want.items():
        by_stage.setdefault(entry, set()).add(geo)
    pics = os.path.join(args.out, 'previews')
    os.makedirs(pics, exist_ok=True)
    done = 0
    for st in stages(args.game):
        need = by_stage.get(st.entry)
        if not need:
            continue
        tx = textures_of(args.game, st)
        for i in range(len(st.models)):
            geo = st.geometry(i)
            if geo in need:
                need.discard(geo)
                render(st.mesh(i), args.size, tx).save(os.path.join(pics, f'{geo}.png'))
                done += 1
    cols, rws, cell, label = 6, 5, args.size, 34
    order = [r for r in rows if r[0] in want]
    sheets = os.path.join(args.out, 'sheets')
    os.makedirs(sheets, exist_ok=True)
    per = cols * rws
    for s in range(0, len(order), per):
        sheet = Image.new('RGB', (cols * cell, rws * (cell + label)), (20, 22, 26))
        dr = ImageDraw.Draw(sheet)
        for k, r in enumerate(order[s:s + per]):
            x, y = (k % cols) * cell, (k // cols) * (cell + label)
            path = os.path.join(pics, f'{r[0]}.png')
            if os.path.exists(path):
                sheet.paste(Image.open(path), (x, y))
            dr.text((x + 3, y + cell + 2), f'{s + k + 1} {r[0]} {r[1]}', fill=(230, 230, 230))
            dr.text((x + 3, y + cell + 16), f'x{r[2]} {r[4]}x{r[5]}x{r[6]}', fill=(170, 170, 170))
        sheet.save(os.path.join(sheets, f'sheet_{s // per + 1:03d}.png'))
    print(f'{done} pictures, {(len(order) + per - 1) // per} sheets -> {args.out}')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('list')
    a.add_argument('game')
    a.add_argument('entry', nargs='?', type=int)
    a = sub.add_parser('export')
    a.add_argument('game')
    a.add_argument('entry', type=int)
    a.add_argument('--out', required=True)
    a = sub.add_parser('catalogue')
    a.add_argument('game')
    a.add_argument('--out', required=True)
    a = sub.add_parser('previews')
    a.add_argument('game')
    a.add_argument('catalogue')
    a.add_argument('--out', required=True)
    a.add_argument('--size', type=int, default=192)
    args = ap.parse_args(argv)
    return {'list': cmd_list, 'export': cmd_export, 'catalogue': cmd_catalogue, 'previews': cmd_previews}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
