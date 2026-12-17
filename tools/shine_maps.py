#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Starter shine maps for SPECULAR (issue 108): census, proposal, review, map.

A character texture is an atlas: faces, armour, cloth, leather and hair packed on one sheet. This tool cuts a sheet
into islands (pieces of one surface: the atlas's rectangles, split further where the colour changes), proposes a
material per island from its colour, contrast and painted glints, and writes for the owner to review:

  <out>/<image>.review.txt    one line per island: id, material (edit this), confidence, box, colour, measurements
  <out>/<image>.islands.png   which pixel belongs to which island (the id in red + 256 x green); do not edit
  <out>/<image>.preview.png   the texture | islands numbered in their material's colour | the shine map

After the review, `make` writes the shine maps the renderer reads (AGENTS.md, SPECULAR):
  <replacements>/<image>.spec.png   red = how shiny, alpha = how sharp; named without the palette hash, so one map
                                    serves every palette (faction colour) of the image

Commands (Python 3.9+, standard library only; Pillow, if installed, also reads DDS and other formats):
  shine_maps.py census <census folder> [--top N]       the most drawn character textures (PS2X_SHINE_CENSUS)
  shine_maps.py propose <texture.png ...> --out <dir>  proposals for the given textures
  shine_maps.py propose --census <folder> --top 40 --out <dir>   proposals for the census's most drawn textures
  shine_maps.py make <dir> --to <replacements folder>  shine maps from the (edited) review files
  shine_maps.py materials                              the material table (shine, sharpness)

Everything this tool reads and writes is game-derived (textures and maps): keep it out of Git.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import struct
import sys
import zlib
from dataclasses import dataclass, field

TOOL_VERSION = 2   # 2: face block (issue 118)

# ---------------------------------------------------------------------------------------------------------------------
# Materials: (shine, sharpness) from 0 to 1. The map stores round(255 x value): red = shine (0 adds nothing; the
# renderer scales it by PS2X_SPECULAR_MAX, default 0.35), alpha = sharpness (Blinn-Phong exponent 8 x 2^(2 x alpha):
# 8 to 32). The textures have lighting painted in, so even steel stays below 1. Preview colour per material.
MATERIALS = {
    #            shine  sharp  preview colour    what
    'steel':    (0.85, 0.85, (110, 160, 230)),   # iron and steel plates, chain and scale mail, helmets
    'gold':     (0.75, 0.70, (240, 200, 40)),    # gold, brass and bright bronze trim, ornaments
    'bronze':   (0.55, 0.60, (200, 120, 50)),    # darker brown or bronze armour plates with painted glints
    'lacquer':  (0.50, 0.75, (200, 60, 160)),    # lacquered or painted armour (not proposed: set by hand)
    'leather':  (0.22, 0.30, (140, 90, 50)),     # leather straps, boots, belts
    'hair':     (0.15, 0.35, (60, 60, 60)),      # hair, beards (a faint sheen)
    'skin':     (0.08, 0.10, (240, 170, 150)),   # faces, hands, arms (a faint sheen at most)
    'cloth':    (0.00, 0.00, (90, 190, 90)),     # robes, sashes, banners: matte
    'fur':      (0.00, 0.00, (170, 170, 120)),   # fur and feathers: matte (not proposed: set by hand)
    'none':     (0.00, 0.00, (40, 40, 40)),      # no highlight
}
PROPOSED = ('steel', 'gold', 'bronze', 'leather', 'hair', 'skin', 'cloth')
UNSURE = 0.35   # islands below this confidence are marked "?" for review


TRIM = '+gold'   # "<material>+gold": the island's gold-coloured pixels (trim, studs, ornament lines) are gold


def base_material(material: str) -> str:
    return material[:-len(TRIM)] if material.endswith(TRIM) else material


def material_values(material: str) -> tuple[float, float]:
    """(shine, sharpness) of a material name, or of 'shine/sharp' numbers such as 0.6/0.8 (with +gold: of the
    island's other pixels)."""
    material = base_material(material)
    if material in MATERIALS:
        return MATERIALS[material][0], MATERIALS[material][1]
    m = re.fullmatch(r'([0-9]*\.?[0-9]+)/([0-9]*\.?[0-9]+)', material)
    if not m:
        raise ValueError(f'unknown material "{material}" (one of {", ".join(MATERIALS)}, or shine/sharp like 0.6/0.8)')
    shine, sharp = float(m.group(1)), float(m.group(2))
    if not (0.0 <= shine <= 1.0 and 0.0 <= sharp <= 1.0):
        raise ValueError(f'material "{material}": shine and sharpness go from 0 to 1')
    return shine, sharp


def material_colour(material: str) -> tuple[int, int, int]:
    material = base_material(material)
    if material in MATERIALS:
        return MATERIALS[material][2]
    shine, _ = material_values(material)
    g = int(80 + 175 * shine)
    return (g, g, 255)


def to_byte(x: float) -> int:
    return max(0, min(255, int(round(x * 255.0))))


# ---------------------------------------------------------------------------------------------------------------------
# Images: RGBA as a flat list of (r, g, b, a) tuples, row by row.
@dataclass
class Image:
    w: int
    h: int
    px: list  # [(r, g, b, a)] * (w * h)


def _png_chunks(data: bytes):
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not a PNG file')
    pos = 8
    while pos + 8 <= len(data):
        length, kind = struct.unpack('>I4s', data[pos:pos + 8])
        yield kind, data[pos + 8:pos + 8 + length]
        pos += 12 + length


def read_png(path: str) -> Image:
    """8-bit grey, grey+alpha, RGB, RGBA and palette PNGs without interlacing (what the game's dumps are)."""
    with open(path, 'rb') as f:
        data = f.read()
    idat = []
    palette = None
    trns = None
    w = h = depth = ctype = interlace = None
    for kind, body in _png_chunks(data):
        if kind == b'IHDR':
            w, h, depth, ctype, _, _, interlace = struct.unpack('>IIBBBBB', body)
        elif kind == b'PLTE':
            palette = [tuple(body[i:i + 3]) for i in range(0, len(body), 3)]
        elif kind == b'tRNS':
            trns = body
        elif kind == b'IDAT':
            idat.append(body)
        elif kind == b'IEND':
            break
    if w is None or depth != 8 or interlace != 0 or ctype not in (0, 2, 3, 4, 6):
        raise ValueError(f'{path}: unsupported PNG (8-bit, not interlaced only)')
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    raw = zlib.decompress(b''.join(idat))
    stride = w * channels
    rows = []
    prev = bytearray(stride)
    pos = 0
    bpp = channels
    for _ in range(h):
        f = raw[pos]
        line = bytearray(raw[pos + 1:pos + 1 + stride])
        pos += 1 + stride
        if f == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif f == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif f == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif f == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 255
        elif f != 0:
            raise ValueError(f'{path}: bad PNG filter {f}')
        rows.append(bytes(line))
        prev = line
    px = []
    for line in rows:
        if ctype == 6:
            px.extend(zip(line[0::4], line[1::4], line[2::4], line[3::4]))
        elif ctype == 2:
            px.extend((r, g, b, 255) for r, g, b in zip(line[0::3], line[1::3], line[2::3]))
        elif ctype == 0:
            px.extend((v, v, v, 255) for v in line)
        elif ctype == 4:
            px.extend((v, v, v, a) for v, a in zip(line[0::2], line[1::2]))
        else:
            for i in line:
                r, g, b = palette[i]
                a = trns[i] if trns is not None and i < len(trns) else 255
                px.append((r, g, b, a))
    return Image(w, h, px)


def write_png(path: str, w: int, h: int, rows_bytes: bytes, channels: int) -> None:
    """rows_bytes: w * h * channels bytes (channels 3 = RGB, 4 = RGBA)."""
    ctype = {3: 2, 4: 6}[channels]
    stride = w * channels
    raw = b''.join(b'\x00' + rows_bytes[y * stride:(y + 1) * stride] for y in range(h))

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xffffffff)

    out = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, ctype, 0, 0, 0))
    out += chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(out)
    os.replace(tmp, path)


def load_image(path: str, max_size: int) -> Image:
    """A texture as RGBA; PNGs with the built-in reader, others (DDS ...) with Pillow if it is installed. Pictures
    larger than max_size on a side (HD replacements) are scaled down: the map is sampled in the texture's
    normalised coordinates, so its size need not match the texture's."""
    img = None
    if path.lower().endswith('.png'):
        try:
            img = read_png(path)
        except ValueError:
            img = None
    if img is None or max(img.w, img.h) > max_size:
        try:
            from PIL import Image as PILImage  # optional
        except ImportError:
            if img is None:
                raise SystemExit(f'{path}: this file needs Pillow (pip install pillow), or use the game\'s PNG dump')
            return downscale(img, max_size)
        with PILImage.open(path) as q:
            p = q.convert('RGBA')
        if max(p.size) > max_size:
            k = max_size / max(p.size)
            p = p.resize((max(1, round(p.size[0] * k)), max(1, round(p.size[1] * k))), PILImage.BOX)
        return Image(p.size[0], p.size[1], list(p.getdata()))
    return img


def downscale(img: Image, max_size: int) -> Image:
    f = 1
    while max(img.w, img.h) // f > max_size:
        f *= 2
    if f == 1:
        return img
    w, h = img.w // f, img.h // f
    px = []
    for y in range(h):
        for x in range(w):
            acc = [0, 0, 0, 0]
            for yy in range(y * f, y * f + f):
                row = yy * img.w
                for xx in range(x * f, x * f + f):
                    p = img.px[row + xx]
                    for k in range(4):
                        acc[k] += p[k]
            n = f * f
            px.append(tuple(v // n for v in acc))
    return Image(w, h, px)


# ---------------------------------------------------------------------------------------------------------------------
# Texture names (PCSX2's, as gs_texture_replace.h writes them): <tex0>[-<clut>][-r<w>x<h>]-<bits>[anything].<ext>.
NAME_RE = re.compile(r'^([0-9a-fA-F]{1,16})(?:-([0-9a-fA-F]{1,16}))?(?:-(r[0-9a-fA-Fx]+))?-([0-9a-fA-F]{8})')


def image_name(path: str) -> str:
    """The image's name without palette hash and extension: the name its shine map takes (+ .spec.png)."""
    base = os.path.basename(path)
    m = NAME_RE.match(base)
    if not m:
        raise SystemExit(f'{base}: not a texture name (<hash>[-<palette>]-<bits>.png, as the dumps are named)')
    parts = [m.group(1).lower()]
    if m.group(3):
        parts.append(m.group(3).lower())
    parts.append(m.group(4).lower())
    return '-'.join(parts)


# ---------------------------------------------------------------------------------------------------------------------
# Islands.
def opaque_mask(img: Image) -> list:
    amax = max((p[3] for p in img.px), default=0)
    if amax == 0:
        return [False] * len(img.px)
    thr = max(1, (amax + 1) // 2)   # PS2 dumps: 128 = opaque; a cut-out edge counts from half of that
    return [p[3] >= thr for p in img.px]


def blur3(img: Image) -> list:
    """3 x 3 box blur of RGB (edges clamped): less texture noise for the cutting."""
    w, h, src = img.w, img.h, img.px
    out = [None] * (w * h)
    for y in range(h):
        ys = (max(0, y - 1), y, min(h - 1, y + 1))
        for x in range(w):
            xs = (max(0, x - 1), x, min(w - 1, x + 1))
            r = g = b = 0
            for yy in ys:
                row = yy * w
                for xx in xs:
                    p = src[row + xx]
                    r += p[0]
                    g += p[1]
                    b += p[2]
            out[y * w + x] = (r / 9.0, g / 9.0, b / 9.0)
    return out


def perceptual(img: Image) -> Image:
    """Colours on a square-root scale, closer to how different they look: dark armour and hair keep their edges."""
    lut = [255.0 * math.sqrt(v / 255.0) for v in range(256)]
    return Image(img.w, img.h, [(lut[p[0]], lut[p[1]], lut[p[2]], p[3]) for p in img.px])


def _dist(p, q) -> float:
    return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2)


def seam_sums(img: Image, mask: list, step: float = 12.0) -> tuple:
    """Atlas seams as prefix sums: vpre[x][y] counts the colour jumps between columns x-1 and x in rows 0..y-1,
    hpre[y][x] those between rows y-1 and y in columns 0..x-1 (a jump: larger by `step` than the texture's own
    pixel-to-pixel changes beside it, or opaque meeting cut-out)."""
    w, h, px = img.w, img.h, img.px

    def d(i, j) -> float:
        return _dist(px[i], px[j])

    def jump(i0, i1, i2, i3) -> bool:
        """a seam between i1 and i2 (i0, i3: the next pixels outwards, or None at the picture's edge)"""
        if mask[i1] != mask[i2]:
            return True
        if not mask[i1]:
            return False
        sides = [d(i0, i1)] if i0 is not None else []
        if i3 is not None:
            sides.append(d(i2, i3))
        inside = sum(sides) / len(sides) if sides else 0.0
        return d(i1, i2) > inside + step

    # vjump[x][y]: a jump between (x-1, y) and (x, y), as prefix sums down each column; hjump likewise across rows
    vpre = [[0] * (h + 1) for _ in range(w + 1)]
    for x in range(1, w):
        col = vpre[x]
        acc = 0
        for y in range(h):
            r = y * w
            acc += jump(r + x - 2 if x >= 2 else None, r + x - 1, r + x, r + x + 1 if x + 1 < w else None)
            col[y + 1] = acc
    hpre = [[0] * (w + 1) for _ in range(h + 1)]
    for y in range(1, h):
        row = hpre[y]
        acc = 0
        for x in range(w):
            acc += jump((y - 2) * w + x if y >= 2 else None, (y - 1) * w + x, y * w + x,
                        (y + 1) * w + x if y + 1 < h else None)
            row[x + 1] = acc
    return vpre, hpre


def atlas_cells(img: Image, mask: list, step: float = 12.0, share: float = 0.55, min_cell: int = 8,
                min_seam: int = 16, sums=None) -> list:
    """Cuts the sheet as an atlas packer stacks it: a straight line across a rectangle where, on most of its
    length, the colour steps (seam_sums) or opaque meets cut-out, splits it; recursively. Returns a cell number per
    pixel and the shorter seams (barriers, below)."""
    w, h = img.w, img.h
    vpre, hpre = sums if sums is not None else seam_sums(img, mask, step)

    cells = [0] * (w * h)
    count = [0]

    def cut(x0, y0, x1, y1, depth):
        best = None
        if depth < 24:
            for x in (range(x0 + min_cell, x1 - min_cell + 1) if y1 - y0 >= min_seam else ()):
                s = (vpre[x][y1] - vpre[x][y0]) / (y1 - y0)
                if s >= share and (best is None or s > best[0]):
                    best = (s, 'v', x)
            for y in (range(y0 + min_cell, y1 - min_cell + 1) if x1 - x0 >= min_seam else ()):
                s = (hpre[y][x1] - hpre[y][x0]) / (x1 - x0)
                if s >= share and (best is None or s > best[0]):
                    best = (s, 'h', y)
        if best is None:
            n = count[0]
            count[0] += 1
            for y in range(y0, y1):
                row = y * w
                for x in range(x0, x1):
                    cells[row + x] = n
            return
        if best[1] == 'v':
            cut(x0, y0, best[2], y1, depth + 1)
            cut(best[2], y0, x1, y1, depth + 1)
        else:
            cut(x0, y0, x1, best[2], depth + 1)
            cut(x0, best[2], x1, y1, depth + 1)

    sys.setrecursionlimit(max(1000, sys.getrecursionlimit()))
    cut(0, 0, w, h, 0)
    # Seams that do not cross a whole rectangle (atlases are not always stacked in rows and columns): straight runs
    # of at least min_seam steps are barriers the islands do not grow across. vbar: pixel i and its right
    # neighbour; hbar: pixel i and the one below.
    vbar, hbar = set(), set()
    for x in range(1, w):
        col = vpre[x]
        y = 0
        while y < h:
            if col[y + 1] - col[y]:
                end = y
                while end < h and col[end + 1] - col[end]:
                    end += 1
                if end - y >= min_seam:
                    vbar.update(yy * w + x - 1 for yy in range(y, end))
                y = end
            y += 1
    for y in range(1, h):
        row = hpre[y]
        x = 0
        while x < w:
            if row[x + 1] - row[x]:
                end = x
                while end < w and row[end + 1] - row[end]:
                    end += 1
                if end - x >= min_seam:
                    hbar.update((y - 1) * w + xx for xx in range(x, end))
                x = end
            x += 1
    return cells, vbar, hbar


def segment(img: Image, k: float = 600.0, min_size: int = 0):
    """Islands: label per pixel (0 = cut-out, 1.. islands) and the atlas cuts (cells, barriers). Inside each atlas cell, graph-based segmentation
    (Felzenszwalb and Huttenlocher 2004, written here) joins neighbouring pixels of similar colour; islands smaller
    than min_size join their most similar neighbour in the same cell."""
    w, h = img.w, img.h
    n = w * h
    if min_size <= 0:
        min_size = max(32, n // 250)
    mask = opaque_mask(img)
    look = perceptual(img)
    cells, vbar, hbar = atlas_cells(look, mask)
    sm = blur3(Image(w, h, blur3(look)))   # twice: painted grime and speckles do not cut
    ea, eb, ew = [], [], []
    for y in range(h):
        row = y * w
        for x in range(w):
            i = row + x
            if not mask[i]:
                continue
            if x + 1 < w and mask[i + 1] and cells[i + 1] == cells[i] and i not in vbar:
                ea.append(i)
                eb.append(i + 1)
                ew.append(_dist(sm[i], sm[i + 1]))
            if y + 1 < h and mask[i + w] and cells[i + w] == cells[i] and i not in hbar:
                ea.append(i)
                eb.append(i + w)
                ew.append(_dist(sm[i], sm[i + w]))
    order = sorted(range(len(ew)), key=ew.__getitem__)
    parent = list(range(n))
    size = [1] * n
    thresh = [k] * n

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    for e in order:
        a, b = find(ea[e]), find(eb[e])
        if a == b:
            continue
        wt = ew[e]
        if wt <= thresh[a] and wt <= thresh[b]:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
            thresh[a] = wt + k / size[a]
    for e in order:
        a, b = find(ea[e]), find(eb[e])
        if a != b and (size[a] < min_size or size[b] < min_size):
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    # pieces still too small (cut off by seams, cells or cut-outs: hair tips, single pixels) join any neighbour,
    # across seams, the most similar first
    fa, fb, fw = [], [], []
    for y in range(h):
        row = y * w
        for x in range(w):
            i = row + x
            if not mask[i]:
                continue
            for j in ((i + 1) if x + 1 < w else -1, (i + w) if y + 1 < h else -1,
                      (i + w + 1) if x + 1 < w and y + 1 < h else -1, (i + w - 1) if x > 0 and y + 1 < h else -1):
                if j >= 0 and mask[j]:
                    a, b = find(i), find(j)
                    if a != b and (size[a] < min_size or size[b] < min_size):
                        fa.append(i)
                        fb.append(j)
                        fw.append(_dist(sm[i], sm[j]))
    for e in sorted(range(len(fw)), key=fw.__getitem__):
        a, b = find(fa[e]), find(fb[e])
        if a != b and (size[a] < min_size or size[b] < min_size):
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    roots = [find(i) if mask[i] else -1 for i in range(n)]
    # specks with no opaque neighbour at all (fur and hair tips in cut-outs) take the nearest island within 3
    # pixels, or stay without a highlight
    for i in range(n):
        if roots[i] >= 0 and size[roots[i]] < min(16, min_size):
            x, y = i % w, i // w
            best = None
            for r in range(1, 4):
                for yy in range(max(0, y - r), min(h, y + r + 1)):
                    for xx in range(max(0, x - r), min(w, x + r + 1)):
                        j = yy * w + xx
                        if roots[j] >= 0 and size[roots[j]] >= min(16, min_size):
                            best = roots[j]
                            break
                    if best is not None:
                        break
                if best is not None:
                    break
            roots[i] = best if best is not None else -1
    return renumber(roots), (cells, vbar, hbar)


def skin_coloured(p) -> bool:
    """Painted skin, lit or in shade: pink to yellow-brown or nearly grey (pale and grey-lit faces), not black."""
    hue, sat, val = rgb_to_hsv(p[0], p[1], p[2])
    return (hue <= 45.0 or hue >= 340.0 or sat < 0.12) and sat <= 0.8 and val >= 0.2


def face_box(img: Image, mask: list, sums, min_score: float = 0.6, min_skin: float = 0.3, min_warm: float = 0.2):
    """DW5's character atlases start with the face: a block in the top-left corner (with the hair around it),
    the eye cell beside it. Returns (x, y, w, h) of that block, or None: the largest corner rectangle with strong
    atlas seams as its right and bottom edges (each at least min_score of its length; the most of score x square
    root of the area: a hair strip above the face is a cell of its own, the face block is bigger), between a sixth and
    three-fifths of the width wide, holding at least min_skin skin-coloured pixels. Colour rules cannot tell
    painted skin from bronze (the reviewed maps of issue 108 overlap), the layout can."""
    w, h = img.w, img.h
    vpre, hpre = sums
    best = None
    for x1 in range(max(8, w // 6), min(w - 4, w * 3 // 5) + 1):
        for y1 in range(max(8, w // 6), min(h - 4, w * 3 // 5) + 1):
            sv = (vpre[x1][y1] - vpre[x1][0]) / y1
            sh = (hpre[y1][x1] - hpre[y1][0]) / x1
            score = min(sv, sh)
            if score >= min_score:
                value = score * math.sqrt(x1 * y1)
                if best is None or value > best[0] + 1e-9:
                    best = (value, x1, y1)
    if best is None:
        return None
    _, x1, y1 = best
    opaque = skin = warm = 0
    for y in range(y1):
        row = y * w
        for x in range(x1):
            if mask[row + x]:
                p = img.px[row + x]
                opaque += 1
                if skin_coloured(p):
                    skin += 1
                    hue, sat, _ = rgb_to_hsv(p[0], p[1], p[2])
                    warm += (hue <= 45.0 or hue >= 340.0) and sat >= 0.08
    # grey-lit faces count as skin, but a grey corner (a helmet, a steel plate) is no face: some warmth is needed
    if opaque == 0 or skin < min_skin * x1 * y1 or warm < min_warm * x1 * y1:
        return None
    return 0, 0, x1, y1


def renumber(roots: list) -> list:
    """Labels 1.. in reading order of each group's first pixel (0 for -1: cut-out)."""
    ids = {}
    labels = [0] * len(roots)
    for i, r in enumerate(roots):
        if r < 0:
            continue
        if r not in ids:
            ids[r] = len(ids) + 1
        labels[i] = ids[r]
    return labels


def merge_alike(img: Image, labels: list, islands: list, cuts, colour_gap: float = 30.0, small_gap: float = 45.0) -> list:
    """Fewer lines to review (the owner splits with "rect" lines where needed). An island joins a neighbour with
    the same proposed material and a similar colour (also across seams: a plate cut by straight trim lines), and,
    within one atlas cell, a small island (a quarter of its largest neighbour or less: painted grime, scratches,
    shadows) joins that neighbour unless its colour is far off (trim, ornaments). Returns new labels."""
    cells, vbar, hbar = cuts
    w, h = img.w, img.h
    by_id = {it.id: it for it in islands}
    lut = [255.0 * math.sqrt(v / 255.0) for v in range(256)]
    look = {it.id: tuple(lut[c] for c in it.colour) for it in islands}
    border = {}
    for i, lab in enumerate(labels):
        if not lab:
            continue
        x = i % w
        for j, bar in ((i + 1, vbar), (i + w, hbar)):
            if (j == i + 1 and x + 1 >= w) or j >= w * h:
                continue
            other = labels[j]
            if other and other != lab:
                key = (lab, other) if lab < other else (other, lab)
                same_cell = cells[i] == cells[j] and i not in bar
                n, n_cell = border.get(key, (0, 0))
                border[key] = (n + 1, n_cell + same_cell)
    parent = {it.id: it.id for it in islands}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    biggest = {}
    for (a, b), (_, n) in border.items():
        if not n:
            continue
        for me, other in ((a, b), (b, a)):
            if me not in biggest or n > biggest[me][0]:
                biggest[me] = (n, other)
    for (a, b), _ in border.items():
        ia, ib = by_id[a], by_id[b]
        if ia.material == ib.material and _dist(look[a], look[b]) < colour_gap:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    for me, (_, other) in biggest.items():
        im, io = by_id[me], by_id[other]
        if im.pixels * 4 <= io.pixels and _dist(look[me], look[other]) < small_gap:
            ra, rb = find(other), find(me)
            if ra != rb:
                parent[rb] = ra
    return renumber([find(lab) if lab else -1 for lab in labels])


# ---------------------------------------------------------------------------------------------------------------------
# Measurements and the material guess.
def rgb_to_hsv(r, g, b):
    mx, mn = max(r, g, b), min(r, g, b)
    v = mx / 255.0
    s = 0.0 if mx == 0 else (mx - mn) / mx
    if mx == mn:
        hue = 0.0
    elif mx == r:
        hue = (60.0 * (g - b) / (mx - mn)) % 360.0
    elif mx == g:
        hue = 60.0 * (b - r) / (mx - mn) + 120.0
    else:
        hue = 60.0 * (r - g) / (mx - mn) + 240.0
    return hue, s, v


@dataclass
class Island:
    id: int
    pixels: int = 0
    x0: int = 1 << 30
    y0: int = 1 << 30
    x1: int = -1
    y1: int = -1
    colour: tuple = (0, 0, 0)
    hue: float = 0.0       # of the mean colour, degrees
    sat: float = 0.0       # mean saturation of its pixels
    val: float = 0.0       # mean brightness (HSV value) of its pixels
    contrast: float = 0.0  # standard deviation of the brightness
    detail: float = 0.0    # mean brightness step between neighbouring pixels (fine detail: rivets, scales, weave)
    glints: float = 0.0    # share of painted highlights: pixels much brighter and greyer than the island
    trim: float = 0.0      # share of gold-coloured pixels brighter than the island (see gold_pixels)
    material: str = 'none'
    confidence: float = 0.0
    second: str = ''
    label_at: tuple = (0, 0)   # where its number goes in the preview

    @property
    def box(self):
        return self.x0, self.y0, self.x1 - self.x0 + 1, self.y1 - self.y0 + 1


def gold_pixels(img: Image, labels: list, islands: list) -> list:
    """Per pixel: gold-coloured (yellow to orange, saturated) and brighter than its island: trim lines, studs and
    ornaments, too thin to be islands of their own."""
    val = {it.id: it.val for it in islands}
    out = [False] * len(labels)
    for i, lab in enumerate(labels):
        if lab:
            p = img.px[i]
            hue, sat, v = rgb_to_hsv(p[0], p[1], p[2])
            out[i] = 30.0 <= hue <= 62.0 and sat >= 0.4 and v >= 0.35 and v >= val[lab] + 0.1
    return out


def measure(img: Image, labels: list) -> list:
    w, h, px = img.w, img.h, img.px
    count = max(labels, default=0)
    isl = [Island(i) for i in range(count + 1)]
    sums = [[0, 0, 0, 0.0, 0.0, 0.0] for _ in range(count + 1)]   # r, g, b, sat, val, val^2
    hsv = [None] * (w * h)
    for i, lab in enumerate(labels):
        if not lab:
            continue
        p = px[i]
        hh, ss, vv = rgb_to_hsv(p[0], p[1], p[2])
        hsv[i] = (ss, vv)
        s = sums[lab]
        s[0] += p[0]
        s[1] += p[1]
        s[2] += p[2]
        s[3] += ss
        s[4] += vv
        s[5] += vv * vv
        it = isl[lab]
        it.pixels += 1
        x, y = i % w, i // w
        it.x0, it.y0 = min(it.x0, x), min(it.y0, y)
        it.x1, it.y1 = max(it.x1, x), max(it.y1, y)
    for lab in range(1, count + 1):
        it, s = isl[lab], sums[lab]
        n = max(1, it.pixels)
        it.colour = (round(s[0] / n), round(s[1] / n), round(s[2] / n))
        it.hue = rgb_to_hsv(*it.colour)[0]
        it.sat = s[3] / n
        it.val = s[4] / n
        it.contrast = math.sqrt(max(0.0, s[5] / n - it.val * it.val))
    steps = [0.0] * (count + 1)
    stepn = [0] * (count + 1)
    glint = [0] * (count + 1)
    for i, lab in enumerate(labels):
        if not lab:
            continue
        ss, vv = hsv[i]
        it = isl[lab]
        if vv > it.val + max(0.2, 1.5 * it.contrast) and ss < it.sat * 0.85 + 0.02:
            glint[lab] += 1
        x = i % w
        if x + 1 < w and labels[i + 1] == lab:
            steps[lab] += abs(hsv[i + 1][1] - vv)
            stepn[lab] += 1
        if i + w < len(labels) and labels[i + w] == lab:
            steps[lab] += abs(hsv[i + w][1] - vv)
            stepn[lab] += 1
    # the number goes on the island's pixel nearest its box centre
    best = [None] * (count + 1)
    for i, lab in enumerate(labels):
        if not lab:
            continue
        it = isl[lab]
        cx, cy = (it.x0 + it.x1) / 2.0, (it.y0 + it.y1) / 2.0
        d = (i % w - cx) ** 2 + (i // w - cy) ** 2
        if best[lab] is None or d < best[lab][0]:
            best[lab] = (d, i % w, i // w)
    gold = gold_pixels(img, labels, isl[1:])
    trim = [0] * (count + 1)
    for i, lab in enumerate(labels):
        if gold[i]:
            trim[lab] += 1
    for lab in range(1, count + 1):
        it = isl[lab]
        it.trim = trim[lab] / max(1, it.pixels)
        it.detail = steps[lab] / max(1, stepn[lab])
        it.glints = glint[lab] / max(1, it.pixels)
        if best[lab]:
            it.label_at = best[lab][1:]
    return isl[1:]


def ramp(x: float, a: float, b: float) -> float:
    """0 at a, 1 at b, linear between (a > b: falling)."""
    if a == b:
        return 1.0 if x >= a else 0.0
    t = (x - a) / (b - a)
    return max(0.0, min(1.0, t))


def band(x: float, a: float, b: float, c: float, d: float) -> float:
    """0 below a, rising to 1 at b, 1 until c, falling to 0 at d."""
    return min(ramp(x, a, b), ramp(x, d, c))


def hue_band(hue: float, a: float, b: float, c: float, d: float) -> float:
    return max(band(hue, a, b, c, d), band(hue - 360.0, a, b, c, d))


def scores(it: Island) -> dict:
    """How well each proposed material fits the island's measurements (0 to 1). Rules, not learning: painted
    metal has strong contrast and glints, skin is smooth and in a narrow hue band, hair is dark, leather brown and
    calm, cloth everything else (matte is the safe default)."""
    metal = min(1.0, it.contrast / 0.16 * 0.5 + it.glints * 12.0 + it.detail / 0.08 * 0.3)
    smooth = ramp(it.detail, 0.08, 0.035)
    s = {}
    s['skin'] = hue_band(it.hue, 0, 12, 38, 50) * band(it.sat, 0.12, 0.22, 0.62, 0.75) * ramp(it.val, 0.33, 0.45) * smooth
    s['hair'] = ramp(it.val, 0.24, 0.13) * ramp(it.sat, 0.65, 0.45) * (1.0 - 0.8 * metal) * 0.8
    s['steel'] = ramp(it.sat, 0.45, 0.2) * band(it.val, 0.05, 0.12, 0.85, 0.97) * (0.25 + 0.75 * metal)
    s['gold'] = hue_band(it.hue, 28, 36, 58, 70) * ramp(it.sat, 0.32, 0.45) * ramp(it.val, 0.32, 0.45) * (0.4 + 0.6 * metal)
    s['bronze'] = hue_band(it.hue, 8, 18, 40, 52) * ramp(it.sat, 0.22, 0.38) * band(it.val, 0.14, 0.24, 0.6, 0.75) * metal * 0.9
    s['leather'] = hue_band(it.hue, 0, 10, 45, 60) * ramp(it.sat, 0.2, 0.35) * band(it.val, 0.08, 0.15, 0.4, 0.52) * (1.0 - 0.6 * metal) * 0.85
    s['cloth'] = 0.3 + 0.35 * ramp(it.sat, 0.3, 0.5) * (1.0 - hue_band(it.hue, 0, 10, 60, 70)) + 0.15 * smooth * (1.0 - metal)
    return s


def classify(it: Island) -> None:
    s = scores(it)
    ranked = sorted(s.items(), key=lambda kv: (-kv[1], PROPOSED.index(kv[0])))
    (m1, s1), (m2, s2) = ranked[0], ranked[1]
    it.material, it.second = m1, m2
    it.confidence = round(max(0.0, min(1.0, (s1 - s2) / 0.3)) * min(1.0, s1 / 0.5), 2)
    if m1 != 'gold' and 0.02 <= it.trim < 0.5:
        it.material += TRIM


# ---------------------------------------------------------------------------------------------------------------------
# Review files.
def write_review(path: str, image: str, source: str, img: Image, islands: list, rects: list = ()) -> None:
    unsure = [it.id for it in islands if it.confidence < UNSURE]
    lines = [
        f'# shine_maps.py review file (issue 108), tool version {TOOL_VERSION}',
        f'# image {image}  size {img.w}x{img.h}  islands {len(islands)}  source {os.path.basename(source)}',
        '# Edit the material column: ' + ' '.join(MATERIALS) + ',',
        '# or two numbers shine/sharp from 0 to 1 (e.g. 0.6/0.8); add +gold (steel+gold) to make the island\'s',
        '# gold-coloured pixels (trim lines, studs) gold. Lines starting with "rect" paint a rectangle of',
        '# texture pixels over the islands, in order:  rect <x> <y> <w> <h> <material>',
        '# The preview shows the islands numbered; "?" marks an unsure guess (check those first).',
        '# Then: shine_maps.py make <this folder> --to <textures>/<serial>/replacements',
        f'# unsure: {" ".join(map(str, unsure)) if unsure else "none"}',
        '# id  material    conf   x    y    w    h    pixels  colour   hue  sat   val   contr detail glints trim  second',
    ]
    for it in islands:
        x, y, bw, bh = it.box
        flag = '?' if it.confidence < UNSURE else ' '
        lines.append(f'{it.id:<4d} {it.material:<11s} {it.confidence:4.2f}{flag} {x:<4d} {y:<4d} {bw:<4d} {bh:<4d} '
                     f'{it.pixels:<7d} #{it.colour[0]:02x}{it.colour[1]:02x}{it.colour[2]:02x} {it.hue:4.0f} '
                     f'{it.sat:5.2f} {it.val:5.2f} {it.contrast:5.2f} {it.detail:6.3f} {it.glints:6.3f} {it.trim:5.3f} '
                     f'{it.second}')
    for x, y, rw, rh, m in rects:
        lines.append(f'rect {x} {y} {rw} {rh} {m}   # face block (DW5 atlas layout: the face is the top-left cell); '
                     'delete the line if it is not a face')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


@dataclass
class Review:
    image: str
    materials: dict = field(default_factory=dict)   # island id -> material
    rects: list = field(default_factory=list)       # (x, y, w, h, material)


def read_review(path: str) -> Review:
    image = os.path.basename(path)[:-len('.review.txt')]
    rv = Review(image)
    with open(path, encoding='utf-8') as f:
        text = f.read().splitlines()
    for number, line in enumerate(text, 1):
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        tok = line.split()
        try:
            if tok[0].lower() == 'rect':
                if len(tok) < 6:
                    raise ValueError('rect needs x y w h material')
                x, y, w, h = (int(t) for t in tok[1:5])
                material_values(tok[5])
                rv.rects.append((x, y, w, h, tok[5]))
            elif tok[0].isdigit():
                if len(tok) < 2:
                    raise ValueError('island line needs a material')
                material_values(tok[1])
                rv.materials[int(tok[0])] = tok[1]
            else:
                raise ValueError(f'line not understood: {line}')
        except ValueError as e:
            raise SystemExit(f'{path}:{number}: {e}')
    return rv


def write_labels(path: str, w: int, h: int, labels: list, gold: list) -> None:
    """Island id in red + 256 x green; blue 255 marks the gold-coloured pixels (for +gold)."""
    out = bytearray(w * h * 3)
    for i, lab in enumerate(labels):
        out[3 * i] = lab & 255
        out[3 * i + 1] = (lab >> 8) & 255
        out[3 * i + 2] = 255 if gold[i] else 0
    write_png(path, w, h, bytes(out), 3)


def read_labels(path: str) -> tuple:
    img = read_png(path)
    return img.w, img.h, [p[0] | (p[1] << 8) for p in img.px], [p[2] >= 128 for p in img.px]


def paint(w: int, h: int, labels: list, materials: dict, rects: list, gold: list) -> list:
    """Material name per pixel (None: cut-out), islands first, then the review's rectangles in order; with
    "+gold" the gold-coloured pixels are gold."""
    out = []
    for i, lab in enumerate(labels):
        m = materials.get(lab) if lab else None
        out.append(m)
    for x, y, rw, rh, m in rects:
        for yy in range(max(0, y), min(h, y + rh)):
            for xx in range(max(0, x), min(w, x + rw)):
                out[yy * w + xx] = m
    for i, m in enumerate(out):
        if m is not None and m.endswith(TRIM):
            out[i] = 'gold' if gold[i] else base_material(m)
    return out


def shine_map(w: int, h: int, per_pixel: list) -> bytes:
    """RGBA bytes: red = shine, alpha = sharpness (green, blue 0); cut-out pixels 0."""
    out = bytearray(w * h * 4)
    cache = {}
    for i, m in enumerate(per_pixel):
        if m is None:
            continue
        if m not in cache:
            shine, sharp = material_values(m)
            cache[m] = (to_byte(shine), to_byte(sharp))
        out[4 * i], out[4 * i + 3] = cache[m]
    return bytes(out)


# ---------------------------------------------------------------------------------------------------------------------
# Preview pictures: a tiny built-in 3 x 5 font for numbers and names.
FONT = {
    '0': '111101101101111', '1': '010110010010111', '2': '111001111100111', '3': '111001111001111',
    '4': '101101111001001', '5': '111100111001111', '6': '111100111101111', '7': '111001010010010',
    '8': '111101111101111', '9': '111101111001111', 'A': '010101111101101', 'B': '110101110101110',
    'C': '011100100100011', 'D': '110101101101110', 'E': '111100110100111', 'F': '111100110100100',
    'G': '011100101101011', 'H': '101101111101101', 'I': '111010010010111', 'J': '001001001101010',
    'K': '101101110101101', 'L': '100100100100111', 'M': '101111111101101', 'N': '110101101101101',
    'O': '010101101101010', 'P': '110101110100100', 'Q': '010101101110011', 'R': '110101110101101',
    'S': '011100010001110', 'T': '111010010010010', 'U': '101101101101111', 'V': '101101101101010',
    'W': '101101111111101', 'X': '101101010101101', 'Y': '101101010010010', 'Z': '111001010100111',
    '.': '000000000000010', '/': '001001010100100', '-': '000000111000000', '?': '111001011000010',
    ':': '000010000010000', ' ': '000000000000000', '_': '000000000000111', '+': '000010111010000',
}


class Canvas:
    def __init__(self, w: int, h: int, bg=(32, 32, 32)):
        self.w, self.h = w, h
        self.buf = bytearray(bytes(bg) * (w * h))

    def set(self, x: int, y: int, c) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            i = 3 * (y * self.w + x)
            self.buf[i:i + 3] = bytes(c)

    def rect(self, x: int, y: int, w: int, h: int, c) -> None:
        for yy in range(max(0, y), min(self.h, y + h)):
            i = 3 * (yy * self.w + max(0, x))
            n = max(0, min(self.w, x + w) - max(0, x))
            self.buf[i:i + 3 * n] = bytes(c) * n

    def text(self, x: int, y: int, s: str, c=(255, 255, 255), scale: int = 1, shadow=None) -> int:
        for ch in s.upper():
            g = FONT.get(ch, FONT['?'])
            for gy in range(5):
                for gx in range(3):
                    if g[gy * 3 + gx] == '1':
                        if shadow:
                            self.rect(x + gx * scale + 1, y + gy * scale + 1, scale, scale, shadow)
                        self.rect(x + gx * scale, y + gy * scale, scale, scale, c)
            x += 4 * scale
        return x

    def save(self, path: str) -> None:
        write_png(path, self.w, self.h, bytes(self.buf), 3)


def preview(path: str, image: str, img: Image, labels: list, islands: list, per_pixel: list, unsure: set) -> None:
    z = 2 if max(img.w, img.h) <= 512 else 1
    pw, ph = img.w * z, img.h * z
    legend_h = 14 * ((len(MATERIALS) + 3) // 4) + 30
    cv = Canvas(3 * pw + 4 * 8, ph + 8 + legend_h + 8)
    ox = [8, 16 + pw, 24 + 2 * pw]
    oy = 8 + 12
    cv.text(8, 6, f'{image}  {len(islands)} islands  texture / islands and materials / shine map', (220, 220, 220))
    w = img.w
    amax = max((p[3] for p in img.px), default=255) or 255
    for y in range(img.h):
        for x in range(w):
            i = y * w + x
            p = img.px[i]
            a = min(1.0, p[3] / amax)
            chk = 90 if ((x // 8) + (y // 8)) & 1 else 60
            tex = tuple(int(p[k] * a + chk * (1 - a)) for k in range(3))
            lab = labels[i]
            m = per_pixel[i]
            if m is None:
                mat = (chk // 2,) * 3
                spec = (0, 0, 0)
            else:
                base = material_colour(m)
                lum = (p[0] * 0.3 + p[1] * 0.59 + p[2] * 0.11) / 255.0
                mat = tuple(int(c * (0.45 + 0.55 * lum)) for c in base)
                shine, sharp = material_values(m)
                spec = (to_byte(shine), to_byte(shine * (0.5 + 0.5 * sharp)), to_byte(shine * sharp))
            edge = lab and ((x + 1 < w and labels[i + 1] != lab) or (y + 1 < img.h and labels[i + w] != lab))
            if edge:
                mat = (0, 0, 0)
            for k, c in ((0, tex), (1, mat), (2, spec)):
                cv.rect(ox[k] + x * z, oy + y * z, z, z, c)
    for it in islands:
        x, y = it.label_at
        s = str(it.id) + ('?' if it.id in unsure else '')
        colour = (255, 255, 120) if it.id in unsure else (255, 255, 255)
        cv.text(ox[1] + x * z - 2 * len(s), oy + y * z - 2, s, colour, 1, (0, 0, 0))
    ly = oy + ph + 10
    for n, (name, (shine, sharp, colour)) in enumerate(MATERIALS.items()):
        lx = 8 + (n % 4) * 200
        yy = ly + (n // 4) * 14
        cv.rect(lx, yy, 10, 8, colour)
        cv.text(lx + 14, yy + 2, f'{name} {shine:.2f}/{sharp:.2f}', (220, 220, 220))
    cv.text(8, ly + 14 * ((len(MATERIALS) + 3) // 4) + 4, 'material shine/sharp. ? = unsure. map: red = shine',
            (160, 160, 160))
    cv.save(path)


# ---------------------------------------------------------------------------------------------------------------------
# Commands.
def read_census(folder: str) -> list:
    path = os.path.join(folder, 'census.tsv')
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.startswith('#') or line.startswith('draws\t') or not line.strip():
                continue
            t = line.rstrip('\n').split('\t')
            if len(t) < 5:
                continue
            rows.append({'draws': int(t[0]), 'palettes': int(t[1]), 'map': t[2] == 'yes', 'image': t[3],
                         'texels': t[4]})
    rows.sort(key=lambda r: -r['draws'])
    return rows


def cmd_census(args) -> int:
    rows = read_census(args.folder)
    total = sum(r['draws'] for r in rows) or 1
    print(f'{len(rows)} character textures, {total} draws (census {os.path.join(args.folder, "census.tsv")})')
    print(' rank  draws    share  cum.   palettes map  texels  image')
    cum = 0
    for n, r in enumerate(rows[:args.top], 1):
        cum += r['draws']
        have = 'yes' if os.path.exists(os.path.join(args.folder, r['texels'])) else 'MISSING'
        print(f'{n:5d} {r["draws"]:7d} {100.0 * r["draws"] / total:6.2f}% {100.0 * cum / total:5.1f}% '
              f'{r["palettes"]:8d} {"yes" if r["map"] else "no ":3s}  {have:7s} {r["image"]}')
    return 0


METALS = ('steel', 'gold', 'bronze')


def propose_face(img: Image, labels: list, islands: list) -> list:
    """The face block (face_box) as a proposed "rect ... skin" line, and islands elsewhere guessed as metal whose
    colour is close to the face's skin marked unsure with skin second (arms, chests: check them first). Returns
    the review's rects."""
    mask = opaque_mask(img)
    look = perceptual(img)
    box = face_box(img, mask, seam_sums(look, mask))
    if box is None:
        return []
    bx, by, bw, bh = box
    n, acc = 0, [0.0, 0.0, 0.0]
    for y in range(by, by + bh):
        for x in range(bx, bx + bw):
            p = img.px[y * img.w + x]
            if mask[y * img.w + x] and skin_coloured(p):
                n += 1
                for c in range(3):
                    acc[c] += look.px[y * img.w + x][c]
    face = tuple(a / max(1, n) for a in acc)
    lut = [255.0 * math.sqrt(v / 255.0) for v in range(256)]
    for it in islands:
        if base_material(it.material) not in METALS:
            continue
        ox = max(0, min(it.x1 + 1, bx + bw) - max(it.x0, bx))
        oy = max(0, min(it.y1 + 1, by + bh) - max(it.y0, by))
        if ox * oy * 2 > (it.x1 - it.x0 + 1) * (it.y1 - it.y0 + 1):
            continue   # mostly inside the block: the rect paints it
        if _dist(tuple(lut[c] for c in it.colour), face) < SKIN_GAP:
            it.confidence = min(it.confidence, 0.2)
            it.second = 'skin'
    return [(bx, by, bw, bh, 'skin')]


SKIN_GAP = 25.0   # perceptual colour distance of an island to the face's skin that makes a metal guess unsure


def propose_islands(img: Image, k: float = 600.0):
    """Islands with their proposed materials, and the label per pixel."""
    labels, cuts = segment(img, k=k)
    islands = measure(img, labels)
    for it in islands:
        classify(it)
    for _ in range(2):   # merged islands are measured and guessed again; once more merges what now agrees
        merged = merge_alike(img, labels, islands, cuts)
        if max(merged, default=0) == len(islands):
            break
        labels = merged
        islands = measure(img, labels)
        for it in islands:
            classify(it)
    return islands, labels


def propose_one(path: str, out: str, max_size: int, k: float) -> Island:
    image = image_name(path)
    img = load_image(path, max_size)
    islands, labels = propose_islands(img, k)
    rects = propose_face(img, labels, islands)
    os.makedirs(out, exist_ok=True)
    write_review(os.path.join(out, image + '.review.txt'), image, path, img, islands, rects)
    gold = gold_pixels(img, labels, islands)
    write_labels(os.path.join(out, image + '.islands.png'), img.w, img.h, labels, gold)
    per_pixel = paint(img.w, img.h, labels, {it.id: it.material for it in islands}, rects, gold)
    unsure = {it.id for it in islands if it.confidence < UNSURE}
    preview(os.path.join(out, image + '.preview.png'), image, img, labels, islands, per_pixel, unsure)
    with open(os.path.join(out, image + '.source.txt'), 'w', encoding='utf-8') as f:
        f.write(os.path.abspath(path) + '\n')
    counts = {}
    for m in per_pixel:
        if m is not None:
            counts[m] = counts.get(m, 0) + 1
    total = sum(counts.values()) or 1
    mix = ', '.join(f'{m} {100 * c // total}%' for m, c in sorted(counts.items(), key=lambda kv: -kv[1]))
    face = f', face block {rects[0][2]}x{rects[0][3]}' if rects else ', no face block'
    print(f'{image}: {img.w}x{img.h}, {len(islands)} islands ({len(unsure)} unsure){face}: {mix}')
    return islands


def cmd_propose(args) -> int:
    inputs = list(args.textures)
    if args.census:
        rows = read_census(args.census)
        picked = [r for r in rows if args.all or not r['map']][:args.top]
        for r in picked:
            p = os.path.join(args.census, r['texels'])
            if os.path.exists(p):
                inputs.append(p)
            else:
                print(f'{r["image"]}: texels {r["texels"]} missing in the census folder, skipped')
    if not inputs:
        raise SystemExit('nothing to do: give textures or --census <folder>')
    seen = set()
    for p in inputs:
        image = image_name(p)
        if image in seen:   # another palette of an image done already: one map serves them all
            continue
        seen.add(image)
        if not args.force and os.path.exists(os.path.join(args.out, image + '.review.txt')):
            print(f'{image}: review file exists, kept (--force proposes again and overwrites edits)')
            continue
        propose_one(p, args.out, args.max_size, args.k)
    return 0


def cmd_make(args) -> int:
    reviews = sorted(f for f in os.listdir(args.folder) if f.endswith('.review.txt'))
    if args.images:
        reviews = [r for r in reviews if r[:-len('.review.txt')] in args.images]
    if not reviews:
        raise SystemExit(f'no review files in {args.folder}')
    if args.to:
        os.makedirs(args.to, exist_ok=True)
    for name in reviews:
        rv = read_review(os.path.join(args.folder, name))
        w, h, labels, gold = read_labels(os.path.join(args.folder, rv.image + '.islands.png'))
        missing = sorted(set(l for l in labels if l) - set(rv.materials))
        if missing:
            raise SystemExit(f'{name}: islands without a material line: {" ".join(map(str, missing[:20]))}')
        per_pixel = paint(w, h, labels, rv.materials, rv.rects, gold)
        if args.to:
            write_png(os.path.join(args.to, rv.image + '.spec.png'), w, h, shine_map(w, h, per_pixel), 4)
        src = os.path.join(args.folder, rv.image + '.source.txt')
        texture = ''
        if os.path.exists(src):
            with open(src, encoding='utf-8') as f:
                texture = f.read().strip()
        if texture and os.path.exists(texture):
            img = load_image(texture, max(w, h))
            if (img.w, img.h) == (w, h):
                islands = measure(img, labels)
                preview(os.path.join(args.folder, rv.image + '.preview.png'), rv.image, img, labels, islands,
                        per_pixel, set())
        used = {}
        for m in per_pixel:
            if m is not None:
                used[m] = used.get(m, 0) + 1
        total = sum(used.values()) or 1
        mix = ', '.join(f'{m} {100 * c // total}%' for m, c in sorted(used.items(), key=lambda kv: -kv[1]))
        where = os.path.join(args.to, rv.image + '.spec.png') if args.to else '(preview only)'
        print(f'{rv.image}: {mix} -> {where}')
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Issue 118: PBR maps (<name>.pbr.png beside <name>.spec.png): red = roughness, green = metalness, blue and alpha =
# the normal's x and y (128 = flat; z is rebuilt by the renderer). The material per pixel comes from the shine map
# (its red and alpha are the material table's values); the normal from the HD texture's fine detail only: brightness
# minus its blur (so large painted shading does not become shape), its slopes scaled by the material's bump strength.
# Needs Pillow (DDS textures).
PBR = {   # material: (roughness, metalness, bump strength)
    'steel':   (0.35, 1.00, 0.60),
    'gold':    (0.30, 1.00, 0.50),
    'bronze':  (0.45, 0.90, 0.70),
    'lacquer': (0.30, 0.00, 0.30),
    'leather': (0.60, 0.00, 1.00),
    'hair':    (0.55, 0.00, 0.60),
    'skin':    (0.60, 0.00, 0.15),
    'cloth':   (0.85, 0.00, 1.00),
    'fur':     (0.90, 0.00, 0.80),
    'none':    (0.90, 0.00, 0.50),
}


def material_from_spec(shine: int, sharp: int) -> str:
    """The material whose shine-map bytes are nearest to (shine, sharp); 0, 0 (cloth, fur, none) is cloth."""
    if shine == 0 and sharp == 0:
        return 'cloth'
    best, dist = 'none', 1 << 30
    for name, (sh, sp, _) in MATERIALS.items():
        d = (to_byte(sh) - shine) ** 2 + (to_byte(sp) - sharp) ** 2
        if d < dist:
            best, dist = name, d
    return best


def pbr_maps(texture, spec, radius: float = 6.0, gain: float = 3.0):
    """(pbr RGBA image, material per pixel image 'P'-like list of names) from an HD texture and its shine map,
    both Pillow images; the result has the texture's size."""
    from PIL import Image, ImageChops, ImageFilter
    w, h = texture.size
    spec = spec.convert('RGBA').resize((w, h), Image.NEAREST)
    sr, _, _, sa = spec.split()
    # material per pixel, as three greyscale planes (roughness, metalness, bump strength)
    pairs = {}
    rough = Image.new('L', (w, h)); metal = Image.new('L', (w, h)); bump = Image.new('L', (w, h))
    key = Image.merge('RGB', (sr, sa, Image.new('L', (w, h))))
    for count, (r, a, _) in key.getcolors(w * h) or []:
        name = material_from_spec(r, a)
        ro, me, bu = PBR[name]
        mask = ImageChops.logical_and(sr.point(lambda v, r=r: 255 if v == r else 0).convert('1'),
                                      sa.point(lambda v, a=a: 255 if v == a else 0).convert('1'))
        rough.paste(to_byte(ro), mask=mask); metal.paste(to_byte(me), mask=mask); bump.paste(to_byte(bu), mask=mask)
        pairs[name] = pairs.get(name, 0) + count
    lum = texture.convert('RGB').convert('L')
    # fine detail only (brightness minus its blur); height = 128 + (detail - 128) * strength: Pillow has no signed multiply, so split above and below 128
    d = ImageChops.subtract(lum, lum.filter(ImageFilter.GaussianBlur(radius)), 1.0, 128)
    up = ImageChops.multiply(d.point(lambda v: max(0, v - 128) * 2), bump)          # 0..255 * strength
    down = ImageChops.multiply(d.point(lambda v: max(0, 128 - v) * 2), bump)
    height = ImageChops.subtract(ImageChops.add(Image.new('L', (w, h), 128), up.point(lambda v: v // 2)),
                                 down.point(lambda v: v // 2))
    g = gain
    nx = height.filter(ImageFilter.Kernel((3, 3), [g, 0, -g, 2 * g, 0, -2 * g, g, 0, -g], 8, 128))   # -dh/dx
    # -dh/dy (y down); Pillow applies the kernel flipped top to bottom (unlike x, symmetric there), so the rows are
    # written in the order that comes out as -dh/dy: a height rising downwards gives a value below 128
    ny = height.filter(ImageFilter.Kernel((3, 3), [-g, -2 * g, -g, 0, 0, 0, g, 2 * g, g], 8, 128))
    return Image.merge('RGBA', (rough, metal, nx, ny)), pairs


def pbr_preview(path: str, texture, pbr) -> None:
    """colour | roughness | metalness | normal | the texture lit from the top left by the normal map"""
    from PIL import Image, ImageChops
    w, h = texture.size
    s = 256 / max(w, h)
    tw, th = max(1, int(w * s)), max(1, int(h * s))
    col = texture.convert('RGB').resize((tw, th))
    ro, me, nx, ny = [c.resize((tw, th)) for c in pbr.split()]
    normal = Image.merge('RGB', (nx, ny, Image.new('L', (tw, th), 255)))
    # light from the top left: a slope facing it (normal x, y below 128) is brighter; flat = 1
    shade = ImageChops.add(ImageChops.invert(nx), ImageChops.invert(ny), 1.0, -127)
    light = shade.point(lambda v: min(255, v * 2))
    lit = ImageChops.multiply(col, Image.merge('RGB', (light, light, light)))
    sheet = Image.new('RGB', (tw * 5 + 16, th), (32, 32, 32))
    for i, im in enumerate([col, ro.convert('RGB'), me.convert('RGB'), normal, lit]):
        sheet.paste(im, (i * (tw + 4), 0))
    sheet.save(path)


def cmd_pbr(args) -> int:
    from PIL import Image
    folder = args.replacements
    specs = sorted(f for f in os.listdir(folder) if f.endswith('.spec.png'))
    if args.images:
        specs = [f for f in specs if f[:-len('.spec.png')] in args.images]
    if args.preview:
        os.makedirs(args.preview, exist_ok=True)
    files = os.listdir(folder)
    # textures the review turned down (one hash per line, # comments): no .pbr map for them
    skip = set()
    skip_file = os.path.join(folder, 'pbr_skip.txt')
    if os.path.exists(skip_file):
        for line in open(skip_file, encoding='utf-8'):
            line = line.split('#')[0].strip()
            if line:
                skip.add(line)
    for f in specs:
        name = f[:-len('.spec.png')]
        hashpart = name.split('-')[0]
        if hashpart in skip:
            print(f'{name}: in pbr_skip.txt: skipped')
            continue
        textures = sorted(t for t in files if t.startswith(hashpart + '-') and t.count('-') == 2
                          and t.lower().endswith(('.dds', '.png')) and '.spec.' not in t and '.pbr.' not in t)
        if not textures:
            print(f'{name}: no HD texture with hash {hashpart}: skipped')
            continue
        tex = Image.open(os.path.join(folder, textures[0]))
        tex.load()
        size = tex.size
        if max(tex.size) > args.max_size:   # the map need not be as large as the texture (read by coordinates)
            k = args.max_size / max(tex.size)
            tex = tex.convert('RGBA').resize((max(1, round(tex.size[0] * k)), max(1, round(tex.size[1] * k))), Image.LANCZOS)
        radius = args.radius * max(tex.size) / 1024.0
        pbr, pairs = pbr_maps(tex.convert('RGBA'), Image.open(os.path.join(folder, f)), radius, args.gain)
        out = os.path.join(folder, name + '.pbr.png')
        if not args.dry_run:
            pbr.save(out)
        if args.preview:
            pbr_preview(os.path.join(args.preview, name + '.pbr-preview.png'), tex, pbr)
        total = sum(pairs.values()) or 1
        mix = ', '.join(f'{m} {100 * c // total}%' for m, c in sorted(pairs.items(), key=lambda kv: -kv[1]))
        print(f'{name}: from {textures[0]} {size[0]}x{size[1]} (map {tex.size[0]}x{tex.size[1]}): {mix} -> {"(dry run)" if args.dry_run else out}')
    return 0


# Issue 126 step 1: height maps for parallax on the ground. 128 = the surface, darker = deeper. From the texture's
# brightness: high-passed (painted light and shade larger than the radius removed, so a dark patch of dirt is no pit),
# dark narrow lines (cracks, gaps between stones: a black top-hat) pushed further down, then stretched so the deepest
# 2 % reach 16 and the highest 2 % 240 at most (128 kept), and softened a little.
def height_map(texture, radius: float = 8.0, crack: int = 5, crack_gain: float = 1.5, soft: float = 0.7):
    """height map ('L', the texture's size) from a Pillow image; radius and crack in pixels of that image"""
    from PIL import Image, ImageChops, ImageFilter
    lum = texture.convert('RGB').convert('L')
    detail = ImageChops.subtract(lum, lum.filter(ImageFilter.GaussianBlur(radius)), 1.0, 128)   # 128 = flat
    k = max(3, crack | 1)
    closed = lum.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
    cracks = ImageChops.subtract(closed, lum).point(lambda v: min(255, round(v * crack_gain)))
    height = ImageChops.subtract(detail, cracks)
    hist = height.histogram()
    total = sum(hist) or 1

    def quantile(q: float) -> int:
        acc = 0
        for v, c in enumerate(hist):
            acc += c
            if acc >= q * total:
                return v
        return 255
    lo, hi = quantile(0.02), quantile(0.98)
    span = max(128 - lo, hi - 128, 1)
    scale = 112.0 / span
    height = height.point(lambda v: max(0, min(255, round(128 + (v - 128) * scale))))
    if soft > 0:
        height = height.filter(ImageFilter.GaussianBlur(soft))
    return height


def height_preview(path: str, texture, height) -> None:
    """colour | height | the texture lit from the top left by the height's slopes"""
    from PIL import Image, ImageChops, ImageFilter
    w, h = texture.size
    s = 256 / max(w, h)
    tw, th = max(1, int(w * s)), max(1, int(h * s))
    col = texture.convert('RGB').resize((tw, th))
    hm = height.resize((tw, th))
    g = 3
    nx = hm.filter(ImageFilter.Kernel((3, 3), [g, 0, -g, 2 * g, 0, -2 * g, g, 0, -g], 8, 128))
    ny = hm.filter(ImageFilter.Kernel((3, 3), [-g, -2 * g, -g, 0, 0, 0, g, 2 * g, g], 8, 128))
    shade = ImageChops.add(ImageChops.invert(nx), ImageChops.invert(ny), 1.0, -127)
    light = shade.point(lambda v: min(255, v * 2))
    lit = ImageChops.multiply(col, Image.merge('RGB', (light, light, light)))
    sheet = Image.new('RGB', (tw * 3 + 8, th), (32, 32, 32))
    for i, im in enumerate([col, hm.convert('RGB'), lit]):
        sheet.paste(im, (i * (tw + 4), 0))
    sheet.save(path)


def ground_census(folder: str, kinds: str) -> list:
    """image names (hash-tbp, as the census writes them) of ground.tsv rows drawn by one of these kinds, most drawn first"""
    names = []
    for line in open(os.path.join(folder, 'ground.tsv'), encoding='utf-8'):
        if line.startswith('#') or line.startswith('draws'):
            continue
        cols = line.rstrip('\n').split('\t')
        if len(cols) >= 6 and any(k in cols[5] for k in kinds):
            names.append(cols[3])
    return names


def cmd_height(args) -> int:
    from PIL import Image
    folder = args.replacements
    names = list(args.images)
    if args.census:
        names += [n for n in ground_census(args.census, args.kinds) if n not in names]
    if not names:
        print('no textures: give image names or --census')
        return 1
    if args.preview:
        os.makedirs(args.preview, exist_ok=True)
    files = os.listdir(folder)
    skip = set()
    skip_file = os.path.join(folder, 'height_skip.txt')   # textures the review turned down (hash per line, # comments)
    if os.path.exists(skip_file):
        for line in open(skip_file, encoding='utf-8'):
            line = line.split('#')[0].strip()
            if line:
                skip.add(line)
    for name in names:
        hashpart = name.split('-')[0]
        if hashpart in skip:
            print(f'{name}: in height_skip.txt: skipped')
            continue
        textures = sorted(t for t in files if t.startswith(hashpart + '-') and t.count('-') == 2
                          and t.lower().endswith(('.dds', '.png')) and t.count('.') == 1)
        if not textures:
            print(f'{name}: no HD texture with hash {hashpart}: skipped')
            continue
        tex = Image.open(os.path.join(folder, textures[0]))
        tex.load()
        size = tex.size
        if max(tex.size) > args.max_size:
            k = args.max_size / max(tex.size)
            tex = tex.convert('RGBA').resize((max(1, round(tex.size[0] * k)), max(1, round(tex.size[1] * k))), Image.LANCZOS)
        unit = max(tex.size) / 1024.0
        height = height_map(tex, args.radius * unit, max(3, round(args.crack * unit)), args.crack_gain)
        out = os.path.join(folder, name + '.height.png')
        if not args.dry_run:
            height.save(out)
        if args.preview:
            height_preview(os.path.join(args.preview, name + '.height-preview.png'), tex, height)
        print(f'{name}: from {textures[0]} {size[0]}x{size[1]} (map {tex.size[0]}x{tex.size[1]}) -> {"(dry run)" if args.dry_run else out}')
    return 0


def cmd_materials(_args) -> int:
    print('material  shine  sharp  map red  map alpha  exponent')
    for name, (shine, sharp, _) in MATERIALS.items():
        print(f'{name:9s} {shine:5.2f}  {sharp:5.2f}  {to_byte(shine):7d}  {to_byte(sharp):9d}  '
              f'{8 * 2 ** (2 * to_byte(sharp) / 255.0):8.1f}' + ('' if name in PROPOSED else '   (set by hand)'))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('census', help='the most drawn character textures from a PS2X_SHINE_CENSUS folder')
    c.add_argument('folder')
    c.add_argument('--top', type=int, default=40)
    c.set_defaults(fn=cmd_census)
    p = sub.add_parser('propose', help='islands and proposed materials: review file and preview per texture')
    p.add_argument('textures', nargs='*', help='texture dumps (PNG; DDS and others with Pillow)')
    p.add_argument('--census', help='a PS2X_SHINE_CENSUS folder: take its most drawn textures without a map')
    p.add_argument('--top', type=int, default=40, help='how many from the census (default 40)')
    p.add_argument('--all', action='store_true', help='with --census: also textures that have a map')
    p.add_argument('--out', required=True, help='folder for the review files and previews')
    p.add_argument('--force', action='store_true', help='propose again where a review file exists (loses edits)')
    p.add_argument('--max-size', type=int, default=512, help='larger pictures are scaled down first (default 512)')
    p.add_argument('-k', type=float, default=600.0, help='island size scale (larger: fewer, bigger islands)')
    p.set_defaults(fn=cmd_propose)
    m = sub.add_parser('make', help='shine maps (.spec.png) from the review files')
    m.add_argument('folder', help='the folder with the review files')
    m.add_argument('--to', help='where the maps go: <textures>/<serial>/replacements (without it: previews only)')
    m.add_argument('images', nargs='*', help='only these images (names as in the review files)')
    m.set_defaults(fn=cmd_make)
    b = sub.add_parser('pbr', help='issue 118: PBR maps (.pbr.png) from the shine maps and HD textures (Pillow)')
    b.add_argument('replacements', help='<textures>/<serial>/replacements (reads .spec.png and the HD textures)')
    b.add_argument('images', nargs='*', help='only these maps (names as the .spec.png files, without .spec.png)')
    b.add_argument('--preview', help='folder for preview sheets (colour | roughness | metalness | normal | lit)')
    b.add_argument('--radius', type=float, default=6.0, help='detail below this blur radius (in 1024-pixel units) becomes bumps (default 6)')
    b.add_argument('--gain', type=float, default=3.0, help='bump slope gain (default 3)')
    b.add_argument('--max-size', type=int, default=2048, help='largest map side (default 2048)')
    b.add_argument('--dry-run', action='store_true', help='previews only, no .pbr.png written')
    b.set_defaults(fn=cmd_pbr)
    e = sub.add_parser('height', help='issue 126: height maps (.height.png) for parallax on the ground (Pillow)')
    e.add_argument('replacements', help='<textures>/<serial>/replacements (reads the HD textures)')
    e.add_argument('images', nargs='*', help='image names as the census writes them (hash-tbp)')
    e.add_argument('--census', help='a PS2X_SHINE_CENSUS folder: the ground.tsv textures drawn by --kinds')
    e.add_argument('--kinds', default='t', help='census kinds to take (default t: decoded terrain)')
    e.add_argument('--preview', help='folder for preview sheets (colour | height | lit)')
    e.add_argument('--radius', type=float, default=16.0, help='painted shading wider than this (1024-pixel units) is removed (default 16)')
    e.add_argument('--crack', type=float, default=6.0, help='widest crack pushed down (1024-pixel units, default 6)')
    e.add_argument('--crack-gain', type=float, default=1.5, help='how much further cracks sink (default 1.5)')
    e.add_argument('--max-size', type=int, default=1024, help='largest map side (default 1024)')
    e.add_argument('--dry-run', action='store_true', help='previews only, no .height.png written')
    e.set_defaults(fn=cmd_height)
    t = sub.add_parser('materials', help='the material table')
    t.set_defaults(fn=cmd_materials)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
