#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Floor materials for GROUND MODERN (issue 131): import downloaded materials, propose a mapping.

A material is a folder textures/materials/<name>/ the renderer reads (gs_texture_replace.cpp, loadGroundMaterials):
  albedo.png    RGB colour, alpha the height (0 deep .. 255 high, stretched to the full range)
  normal.png    R, G the normal's x and y (OpenGL convention, +y up; 128 = flat), B roughness, alpha 255
  material.txt  `size <world units of one repeat>` (default 200, about 2 m) and `depth <relief in world units>` (3)
                (issue 138: a `relief <units>` line, added by hand, is how far the fine near ground rises and
                falls with the height map; without it the depth is used)
textures/<serial>/ground_materials.txt maps game textures to materials, one per line:
  <image>.png <material> [scale] [layer]     (# comments; <image> as the ground census names it: every palette)

Commands (Python 3.9+; Pillow for JPG and resizing: pip install pillow):
  ground_materials.py import <downloaded folder> <name> --to <materials folder> [--size 200] [--depth 3] [--max 2048]
      packs an ambientCG or Poly Haven download (colour, displacement, normal GL or DX, roughness) into the folder
  ground_materials.py propose <census folder> --materials <materials folder> [--out <dir>] [--top N]
      reads the census's ground.tsv (PS2X_SHINE_CENSUS), proposes a material per ground texture by its colour, and
      writes <dir>/ground_materials.txt (to review, then copy to textures/<serial>/) and <dir>/proposal.png (each game
      texture beside its material's colour)
  ground_materials.py stages <game folder> --out <dir>
      every stage's floor textures read from the disc (the stage file's numbered textures and the pictures of the
      texture pack before it in LINKDATA): <dir>/stages/<entry>.png (a stage's textures: number, share of cells as
      base / as overlay, picture id), <dir>/distinct-N.png and distinct.tsv (each different picture once, most used
      first), stage_floor.tsv (every stage texture), pictures/<id>.png
  ground_materials.py map <dir> <choices file> --out <textures/<serial>/ground_materials.txt>
      the owner's choices (`<picture id> <material> [scale]`; the file is started when missing) -> the renderer's
      lines `stage <entry> <texture number> <material> [scale]`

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


def import_material(src: str, name: str, to: str, size: float = 800.0, depth: float = 3.0, max_size: int = 2048) -> str:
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


# ---- issue 131 (owner 2026-12-17): the stages' floor textures from the disc --------------------------------------
# A stage file (tools/stage_ground.py) names its floor textures by number; each number's table entry gives an image
# number, and image N is picture N of the texture pack in the LINKDATA entry before the stage file:
#   u32 count, then 20-byte records (u32 size, u32 offset, u32 parent, u32 flags, u32 (slot << 16 | VRAM block)),
#   each a TIM2 file; image N is record N; records with flags' low byte 3 are smaller mip levels of record `parent`.
def read_pack(d: bytes) -> dict:
    """{image number: (width, height, RGBA bytes)} of a stage's texture pack (level 0 of each image)"""
    import struct
    out = {}
    if len(d) < 4:
        return out
    count = struct.unpack_from('<I', d, 0)[0]
    if not 0 < count <= 4096 or 4 + 20 * count > len(d):
        return out
    for k in range(count):
        size, off, _parent, flags, _slot = struct.unpack_from('<5I', d, 4 + 20 * k)
        if flags & 0xFF == 3 or off + 64 > len(d) or d[off:off + 4] != b'TIM2':
            continue
        pic = tim2_rgba(d[off:off + size])
        if pic:
            out[k] = pic   # the image number is the record's place in the pack
    return out


def tim2_rgba(t: bytes):
    """(width, height, RGBA) of a TIM2 file's first picture, level 0; None for a format not read here"""
    import struct
    if len(t) < 64 or t[:4] != b'TIM2':
        return None
    p = 16
    _total, clut_size, _image_size, header, colours, _fmt, _mips, ctype, itype, w, h = struct.unpack_from('<IIIHHBBBBHH', t, p)
    data = p + header
    mip_sizes = _image_size
    if _mips > 1:   # the extended header lists each level's size
        mip_sizes = struct.unpack_from('<I', t, p + 48 + 4 * 4 + 16)[0] if header >= 48 + 32 + 4 else _image_size
    px = w * h
    clut_at = data + _image_size

    def alpha(a):
        return min(255, a * 2 - (1 if a >= 128 else 0)) if a < 128 else 255

    def palette(n):
        cols = []
        kind = ctype & 0x3F
        for i in range(n):
            if kind == 3:
                r, g, b, a = t[clut_at + 4 * i:clut_at + 4 * i + 4]
            elif kind == 2:
                r, g, b = t[clut_at + 3 * i:clut_at + 3 * i + 3]
                a = 128
            else:
                v = struct.unpack_from('<H', t, clut_at + 2 * i)[0]
                r, g, b, a = (v & 31) << 3, (v >> 5 & 31) << 3, (v >> 10 & 31) << 3, 128 if v >> 15 else 0
            cols.append((r, g, b, alpha(a)))
        if n == 256 and not ctype & 0x80:   # 256 colours are stored in the GS's order: entries 8-15 and 16-23 swapped
            for base in range(0, 256, 32):
                cols[base + 8:base + 16], cols[base + 16:base + 24] = cols[base + 16:base + 24], cols[base + 8:base + 16]
        return cols
    out = bytearray(px * 4)
    try:
        if itype == 4:
            cols = palette(16)
            for i in range(px):
                b = t[data + i // 2]
                out[4 * i:4 * i + 4] = bytes(cols[(b >> 4) if i & 1 else (b & 15)])
        elif itype == 5:
            cols = palette(256)
            for i in range(px):
                out[4 * i:4 * i + 4] = bytes(cols[t[data + i]])
        elif itype == 3:
            for i in range(px):
                r, g, b, a = t[data + 4 * i:data + 4 * i + 4]
                out[4 * i:4 * i + 4] = bytes((r, g, b, alpha(a)))
        elif itype == 2:
            for i in range(px):
                out[4 * i:4 * i + 3] = t[data + 3 * i:data + 3 * i + 3]
                out[4 * i + 3] = 255
        else:
            return None
    except (IndexError, ValueError):
        return None
    return w, h, bytes(out)


def stage_floor(grid, pack: dict) -> list:
    """per floor texture number of a stage: dict(number, image, picture or None, base cells, overlay cells)"""
    base, over = {}, {}
    for iz in range(grid.cells_z):
        for ix in range(grid.cells_x):
            layers = grid.layers(ix, iz)
            base[layers[0][0]] = base.get(layers[0][0], 0) + 1
            if len(layers) > 1:
                over[layers[1][0]] = over.get(layers[1][0], 0) + 1
    rows = []
    for n, t in enumerate(grid.textures):
        rows.append({'number': n, 'image': t.image, 'picture': pack.get(t.image), 'base': base.get(n, 0),
                     'overlay': over.get(n, 0), 'repeat': (t.repeat_x, t.repeat_z)})
    return rows


def stages(game: str, out: str) -> list:
    """Every stage's floor textures from the disc: a sheet per stage, the distinct pictures over all stages and two
    tables. Everything written is the game's: local only."""
    import hashlib
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import stage_ground as sg
    Image = pil()
    from PIL import ImageDraw
    os.makedirs(os.path.join(out, 'stages'), exist_ok=True)
    os.makedirs(os.path.join(out, 'pictures'), exist_ok=True)
    link = sg.Link(game)
    lines = ['stage\tnumber\timage\tsize\tbase_cells\toverlay_cells\tpicture\tcolour\tlooks_like']
    distinct = {}   # picture id -> dict
    report = []
    for entry, _d, grid in sg.stage_files(link):
        pack = read_pack(link.get(entry - 1)) if entry > 0 else {}
        rows = stage_floor(grid, pack)
        cells = grid.cells_x * grid.cells_z
        tile, pad = 160, 22
        sheet = Image.new('RGB', (max(1, len(rows)) * (tile + 6) + 6, tile + pad * 3 + 12), (24, 24, 28))
        dr = ImageDraw.Draw(sheet)
        for k, r in enumerate(rows):
            x = 6 + k * (tile + 6)
            pid, colour, kind, size = '-', (0, 0, 0), '?', '-'
            if r['picture']:
                w, h, rgba = r['picture']
                pid = hashlib.sha1(rgba).hexdigest()[:8]
                im = Image.frombytes('RGBA', (w, h), rgba)
                size = f'{w}x{h}'
                png = os.path.join(out, 'pictures', pid + '.png')
                if not os.path.exists(png):
                    im.save(png)
                colour = mean_colour(Image, png)
                # an overlay's picture is a mask or a second ground: say which use it has, the class from its colour
                kind = kind_of(colour)
                sheet.paste(im.convert('RGB').resize((tile, tile)), (x, 6))
                e = distinct.setdefault(pid, {'size': size, 'colour': colour, 'kind': kind, 'stages': set(), 'base': 0, 'overlay': 0})
                e['stages'].add(entry)
                e['base'] += r['base']
                e['overlay'] += r['overlay']
            use = ('base ' if r['base'] else '') + ('overlay' if r['overlay'] else '') or 'unused'
            dr.text((x, tile + 10), f'#{r["number"]} image {r["image"]} {size}', fill=(235, 235, 235))
            dr.text((x, tile + 10 + pad), f'{use}: {100.0 * r["base"] / cells:.0f}% / {100.0 * r["overlay"] / cells:.0f}%', fill=(200, 200, 120))
            dr.text((x, tile + 10 + 2 * pad), f'{pid} {kind}', fill=(150, 200, 150))
            lines.append(f'{entry}\t{r["number"]}\t{r["image"]}\t{size}\t{r["base"]}\t{r["overlay"]}\t{pid}\t'
                         f'{colour[0]:.0f} {colour[1]:.0f} {colour[2]:.0f}\t{kind}')
        sheet.save(os.path.join(out, 'stages', f'{entry}.png'))
        report.append(f'stage {entry}: {len(rows)} floor textures, {sum(1 for r in rows if r["picture"])} pictures read')
    with open(os.path.join(out, 'stage_floor.tsv'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    order = sorted(distinct.items(), key=lambda kv: -(kv[1]['base'] + kv[1]['overlay']))
    with open(os.path.join(out, 'distinct.tsv'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('picture\tsize\tstages\tbase_cells\toverlay_cells\tcolour\tlooks_like\tstage_list\n')
        for pid, e in order:
            f.write(f'{pid}\t{e["size"]}\t{len(e["stages"])}\t{e["base"]}\t{e["overlay"]}\t{e["colour"][0]:.0f} {e["colour"][1]:.0f} '
                    f'{e["colour"][2]:.0f}\t{e["kind"]}\t{" ".join(str(s) for s in sorted(e["stages"]))}\n')
    cols, tile, pad = 8, 160, 40
    per = cols * 6
    for page in range(0, len(order), per):
        part = order[page:page + per]
        sheet = Image.new('RGB', (cols * (tile + 6) + 6, ((len(part) + cols - 1) // cols) * (tile + pad + 6) + 6), (24, 24, 28))
        dr = ImageDraw.Draw(sheet)
        for k, (pid, e) in enumerate(part):
            x, y = 6 + (k % cols) * (tile + 6), 6 + (k // cols) * (tile + pad + 6)
            with Image.open(os.path.join(out, 'pictures', pid + '.png')) as im:
                sheet.paste(im.convert('RGB').resize((tile, tile)), (x, y))
            dr.text((x, y + tile + 2), f'{page + k + 1}: {pid} {e["size"]}', fill=(235, 235, 235))
            dr.text((x, y + tile + 18), f'{len(e["stages"])} stages  b {e["base"]} o {e["overlay"]}', fill=(200, 200, 120))
        sheet.save(os.path.join(out, f'distinct-{page // per + 1}.png'))
    report.append(f'{len(order)} distinct floor pictures over {len(report)} stages -> {out}')
    return report


def map_stages(inventory: str, choices: str, out: str) -> list:
    """The renderer's stage lines from the owner's choices. choices: `<picture id> <material> [scale]` per line
    (# comments; a picture without a line keeps the game's texture). Written: `stage <entry> <number> <material>`
    lines for every stage texture whose picture has a choice, each with `tint r g b`, the picture's average colour. A missing choices file is started as a list of every
    picture, most used first, all commented out, for the owner to fill in."""
    rows = []
    with open(os.path.join(inventory, 'stage_floor.tsv'), encoding='utf-8') as f:
        next(f)
        for line in f:
            c = line.rstrip('\n').split('\t')
            if len(c) >= 9:
                rows.append((int(c[0]), int(c[1]), c[6], c[8], c[7]))
    if not os.path.exists(choices):
        with open(os.path.join(inventory, 'distinct.tsv'), encoding='utf-8') as f:
            next(f)
            pics = [l.rstrip('\n').split('\t') for l in f]
        with open(choices, 'w', encoding='utf-8', newline='\n') as f:
            f.write('# issue 131: a material per floor picture (pictures/<id>.png, distinct-N.png). Remove the # and put\n'
                    '# a material folder\'s name: <picture id> <material> [scale]. Lines left commented keep the game\'s texture.\n')
            for c in pics:
                f.write(f'# {c[0]} ?   # {c[1]}, {c[2]} stages, base {c[3]} overlay {c[4]} cells, colour says {c[6]}\n')
        return [f'started {choices}: {len(pics)} pictures, none chosen yet']
    chosen = {}
    for line in open(choices, encoding='utf-8'):
        w = line.split('#')[0].split()
        if len(w) >= 2:
            chosen[w[0]] = ' '.join(w[1:3])
    lines = ['# issue 131: written by tools/ground_materials.py map from the owner\'s choices; do not edit by hand']
    used, stages_done = set(), set()
    for entry, number, pid, _kind, colour in rows:
        if pid in chosen:
            # tint: the game picture's average colour; the renderer draws the material's own colour brought to it
            lines.append(f'stage {entry} {number} {chosen[pid]} tint {colour}')
            used.add(pid)
            stages_done.add(entry)
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    unknown = sorted(set(chosen) - {r[2] for r in rows})
    return [f'{out}: {len(lines) - 1} stage textures on {len(stages_done)} stages from {len(used)} chosen pictures'
            + (f'; not in the inventory: {" ".join(unknown)}' if unknown else '')]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('import', help='pack a downloaded material into the renderer\'s folder')
    i.add_argument('folder')
    i.add_argument('name')
    i.add_argument('--to', required=True, help='the materials folder (textures/materials)')
    i.add_argument('--size', type=float, default=800.0, help='stage units of one repeat (800: a 2 m scan drawn 4 times life size, as the game\'s own art is; 200 is life size and reads as fine grain)')
    i.add_argument('--depth', type=float, default=3.0, help='relief in world units')
    i.add_argument('--max', type=int, default=2048, help='largest side in pixels')
    p = sub.add_parser('propose', help='a material per ground texture of a census')
    p.add_argument('census')
    p.add_argument('--materials', required=True)
    p.add_argument('--out', default='.')
    p.add_argument('--top', type=int, default=0)
    st = sub.add_parser('stages', help='every stage\'s floor textures from the disc: sheets and tables (local only)')
    st.add_argument('game', help='the game folder (LINKDATA)')
    st.add_argument('--out', required=True)
    mp = sub.add_parser('map', help='the renderer\'s stage lines from a choices file (picture id -> material)')
    mp.add_argument('inventory', help='the folder `stages` wrote')
    mp.add_argument('choices', help='<picture id> <material> [scale] per line; started when missing')
    mp.add_argument('--out', required=True, help='textures/<serial>/ground_materials.txt')
    a = ap.parse_args(argv)
    if a.cmd == 'map':
        for line in map_stages(a.inventory, a.choices, a.out):
            print(line)
    elif a.cmd == 'stages':
        for line in stages(a.game, a.out):
            print(line)
    elif a.cmd == 'import':
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', a.name):
            raise SystemExit('material names: letters, digits, _ . - only (the mapping file splits on spaces)')
        print(import_material(a.folder, a.name, a.to, a.size, a.depth, a.max))
    else:
        for line in propose(a.census, a.materials, a.out, a.top):
            print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
