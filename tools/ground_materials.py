#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Floor materials for GROUND MODERN (issue 131): import downloaded materials, propose a mapping.

A material is a folder textures/materials/<name>/ the renderer reads (gs_texture_replace.cpp, loadGroundMaterials):
  albedo.png    RGB colour, alpha the height (0 deep .. 255 high, stretched to the full range)
  normal.png    R, G the normal's x and y (OpenGL convention, +y up; 128 = flat), B roughness, alpha 255
  material.txt  `size <world units of one repeat>` (default 200, about 2 m) and `depth <relief in world units>` (3)
textures/<serial>/ground_materials.txt maps game textures to materials, one per line:
  <image>.png <material> [scale] [layer]     (# comments; <image> as the ground census names it: every palette)

Commands (Python 3.9+; Pillow for JPG and resizing: pip install pillow):
  ground_materials.py import <downloaded folder> <name> --to <materials folder> [--size 200] [--depth 3] [--max 2048]
      packs an ambientCG or Poly Haven download (colour, displacement, normal GL or DX, roughness) into the folder
  ground_materials.py propose <census folder> --materials <materials folder> [--out <dir>] [--top N]
      reads the census's ground.tsv (PS2X_SHINE_CENSUS), proposes a material per ground texture by its colour, and
      writes <dir>/ground_materials.txt (to review, then copy to textures/<serial>/) and <dir>/proposal.png (each game
      texture beside its material's colour)

Downloaded materials (CC0) may go in Git; everything taken from the game (census pictures, proposals) may not.
"""

from __future__ import annotations

import argparse
import colorsys
import os
import re
import sys

# file name words per map, ambientCG (Ground054_2K-JPG_Color.jpg) and Poly Haven (forest_ground_04_diff_2k.jpg); the
# name is split at _ and -, and a map's words must follow each other
PATTERNS = {
    'color': [['color'], ['basecolor'], ['albedo'], ['diff'], ['diffuse'], ['col']],
    'height': [['displacement'], ['disp'], ['height']],
    'normal_gl': [['normalgl'], ['nor', 'gl'], ['normal', 'gl']],
    'normal_dx': [['normaldx'], ['nor', 'dx'], ['normal', 'dx'], ['normal'], ['nor']],
    'rough': [['roughness'], ['rough']],
}
IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.exr')


def pil():
    try:
        from PIL import Image  # noqa: F401
        import PIL.Image
        return PIL.Image
    except ImportError:
        raise SystemExit('this command needs Pillow: pip install pillow')


def words_in(stem: str, words: list) -> bool:
    t = re.split(r'[_\-. ]+', stem.lower())
    return any(t[i:i + len(words)] == words for i in range(len(t)))


def find_maps(folder: str) -> dict:
    """{map kind: path} for the images in a downloaded material's folder"""
    found = {}
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT))
    gl = {f for f in names if any(words_in(os.path.splitext(f)[0], w) for w in PATTERNS['normal_gl'])}
    for kind, pats in PATTERNS.items():
        for f in names:
            if kind == 'normal_dx' and f in gl:
                continue
            if any(words_in(os.path.splitext(f)[0], w) for w in pats):
                if kind not in found or (f.lower().endswith('.png') and not found[kind].lower().endswith('.png')):
                    found[kind] = os.path.join(folder, f)   # (PNG before JPG when both are there)
    return found


def open_size(Image, path: str, size: tuple, mode: str):
    with Image.open(path) as im:
        if mode == 'L' and im.mode in ('I', 'I;16', 'I;16B', 'F'):
            # 16-bit or float displacement: stretch to 8 bits over its own range
            im = im.convert('F')
            lo, hi = im.getextrema()
            scale = 255.0 / (hi - lo) if hi > lo else 0.0
            im = im.point(lambda v: (v - lo) * scale).convert('L')
        else:
            im = im.convert(mode)
        if im.size != size:
            im = im.resize(size, Image.LANCZOS)
        return im


def stretch(Image, grey):
    lo, hi = grey.getextrema()
    if hi <= lo:
        return grey
    return grey.point(lambda v: round((v - lo) * 255 / (hi - lo)))


def import_material(src: str, name: str, to: str, size: float = 200.0, depth: float = 3.0, max_size: int = 2048) -> str:
    Image = pil()
    maps = find_maps(src)
    if 'color' not in maps:
        raise SystemExit(f'{src}: no colour map (*_Color / *_diff ...)')
    with Image.open(maps['color']) as c:
        w, h = c.size
    k = min(1.0, max_size / max(w, h))
    dim = (max(1, round(w * k)), max(1, round(h * k)))
    colour = open_size(Image, maps['color'], dim, 'RGB')
    height = stretch(Image, open_size(Image, maps['height'], dim, 'L')) if 'height' in maps else Image.new('L', dim, 128)
    if 'normal_gl' in maps:
        nrm = open_size(Image, maps['normal_gl'], dim, 'RGB')
    elif 'normal_dx' in maps:
        nrm = open_size(Image, maps['normal_dx'], dim, 'RGB')
        r, g, b = nrm.split()
        nrm = Image.merge('RGB', (r, g.point(lambda v: 255 - v), b))   # DirectX: y down; the renderer wants y up
    else:
        nrm = Image.new('RGB', dim, (128, 128, 255))
    rough = open_size(Image, maps['rough'], dim, 'L') if 'rough' in maps else Image.new('L', dim, 200)
    out = os.path.join(to, name)
    os.makedirs(out, exist_ok=True)
    r, g, b = colour.split()
    Image.merge('RGBA', (r, g, b, height)).save(os.path.join(out, 'albedo.png'))
    nr, ng, _ = nrm.split()
    Image.merge('RGBA', (nr, ng, rough, Image.new('L', dim, 255))).save(os.path.join(out, 'normal.png'))
    with open(os.path.join(out, 'material.txt'), 'w', encoding='utf-8') as f:
        f.write(f'# issue 131: {os.path.basename(os.path.normpath(src))} ({", ".join(sorted(maps))})\n')
        f.write(f'size {size:g}\ndepth {depth:g}\n')
    return out


# ---------------------------------------------------------------------------------------------------------------------
# proposals

def mean_colour(Image, path: str) -> tuple:
    with Image.open(path) as im:
        im = im.convert('RGBA')
        im.thumbnail((64, 64))
        px = [p for p in im.getdata() if p[3] > 8] or list(im.getdata())
    n = len(px)
    return tuple(sum(p[k] for p in px) / n for k in range(3))


def kind_of(rgb: tuple) -> str:
    """a coarse class from the colour: grass, sand, snow, stone, dirt"""
    r, g, b = (v / 255.0 for v in rgb)
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    hue *= 360.0
    if val > 0.7 and sat < 0.12:
        return 'snow'
    if sat < 0.12:
        return 'stone'
    if 60.0 <= hue <= 170.0:
        return 'grass'
    if 30.0 <= hue < 60.0 and val > 0.55:
        return 'sand'
    return 'dirt'


def read_ground(folder: str) -> list:
    """(draws, image, texels file, kinds) of ground.tsv, most drawn first"""
    rows = []
    with open(os.path.join(folder, 'ground.tsv'), encoding='utf-8') as f:
        text = f.read().splitlines(True)
    for line in text:
        if line.startswith('#') or line.startswith('draws'):
            continue
        cols = line.rstrip('\n').split('\t')
        if len(cols) >= 5:
            rows.append((int(cols[0]), cols[3], cols[4], cols[5] if len(cols) > 5 else ''))
    return rows


def materials_in(root: str, Image) -> dict:
    """{name: mean colour} of the materials with an albedo.png"""
    out = {}
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, 'albedo.png')
        if os.path.isfile(path):
            out[name] = mean_colour(Image, path)
    return out


def pick(rgb: tuple, materials: dict) -> str:
    """the material whose name says the texture's class, nearest in colour; else the nearest of all"""
    if not materials:
        return ''
    kind = kind_of(rgb)
    named = {n: c for n, c in materials.items() if kind in n.lower()}
    pool = named or materials

    def dist(c):
        return sum((a - b) ** 2 for a, b in zip(rgb, c))
    return min(pool, key=lambda n: dist(pool[n]))


def propose(census: str, root: str, out: str, top: int = 0) -> list:
    Image = pil()
    rows = read_ground(census)
    if top:
        rows = rows[:top]
    mats = materials_in(root, Image)
    lines, sheet = [], []
    for draws, image, texels, kinds in rows:
        pic = os.path.join(census, texels)
        if not os.path.isfile(pic):
            lines.append(f'# {image}.png: no picture in the census ({texels})')
            continue
        rgb = mean_colour(Image, pic)
        mat = pick(rgb, mats)
        note = f'{draws} draws, colour {round(rgb[0])} {round(rgb[1])} {round(rgb[2])}, looks like {kind_of(rgb)}'
        lines.append(f'{image}.png {mat or "<material>"}  # {note}' if mat else f'# {image}.png <material>  # {note}')
        sheet.append((pic, mat, f'{image[:16]} -> {mat or "?"}'))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'ground_materials.txt'), 'w', encoding='utf-8') as f:
        f.write('# issue 131 proposal: <image>.png <material> [scale] [layer]; review, then copy to textures/<serial>/\n')
        f.write('\n'.join(lines) + '\n')
    if sheet:
        from PIL import ImageDraw
        cell = 128
        img = Image.new('RGB', (cell * 2 + 8, (cell + 18) * len(sheet)), (24, 24, 24))
        d = ImageDraw.Draw(img)
        for i, (pic, mat, label) in enumerate(sheet):
            y = i * (cell + 18)
            with Image.open(pic) as t:
                img.paste(t.convert('RGB').resize((cell, cell)), (0, y))
            if mat:
                with Image.open(os.path.join(root, mat, 'albedo.png')) as m:
                    img.paste(m.convert('RGB').resize((cell, cell)), (cell + 8, y))
            d.text((2, y + cell + 2), label, fill=(230, 230, 230))
        img.save(os.path.join(out, 'proposal.png'))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('import', help='pack a downloaded material into the renderer\'s folder')
    i.add_argument('folder')
    i.add_argument('name')
    i.add_argument('--to', required=True, help='the materials folder (textures/materials)')
    i.add_argument('--size', type=float, default=200.0, help='world units of one repeat (200: about 2 m)')
    i.add_argument('--depth', type=float, default=3.0, help='relief in world units')
    i.add_argument('--max', type=int, default=2048, help='largest side in pixels')
    p = sub.add_parser('propose', help='a material per ground texture of a census')
    p.add_argument('census')
    p.add_argument('--materials', required=True)
    p.add_argument('--out', default='.')
    p.add_argument('--top', type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == 'import':
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', a.name):
            raise SystemExit('material names: letters, digits, _ . - only (the mapping file splits on spaces)')
        print(import_material(a.folder, a.name, a.to, a.size, a.depth, a.max))
    else:
        for line in propose(a.census, a.materials, a.out, a.top):
            print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
