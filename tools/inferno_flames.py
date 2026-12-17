#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# DW5XL fork, issue 122 (2026-12-16): the flames of the Skyrim mod "Inferno - Fire Effects Redux" (Retrospect) on
# DW5's torches and braziers (EFFECT LIGHTS = NEW FIRE). Run once by the player on their own download:
#
#   tools/inferno_flames.py <unpacked mod folder> <game>/textures/<serial>
#       [--resolution 1x|2x|4x] [--size 1x|2x|4x] [--colour freesia|orange|yellow] [--glow normal|more]
#
# It reads two of the mod's particle-system meshes (NIF, Skyrim SE: version 20.2.0.7, BS version 100) and writes
# <serial>/flames/flames.txt (the "recipes": emitter, motion, size and colour over life, texture grid, blending) and
# copies the textures they use beside it. Defaults are the owner's picks of 2026-12-16: Resolution 2x, Flame Size 2x,
# colour Realistic (Freesia), Normal glow.
#   torch   = MPSTorchFire01.nif (particles showing one of the 8 tongues of FXFireAtlas04)
#   brazier = MPSFireSmall01.nif, its flame layers FlamesTall02 (the FXfireAnim04loop flipbook) and FlamesLow02
#             (FireballQuad01 base glow); its sparks layer is left out (texture not in the mod)
# The mod's files and everything written from them stay on the player's PC: never in Git or a release.
#
# The download is untrusted data: this only reads it, checks every size and count against the file, and refuses
# anything outside the layout below (the NIF block layouts follow the public nifxml description).
import argparse, math, os, shutil, struct, sys

VERSION = 1
MAX_FILE = 16 << 20

class NifError(Exception):
    pass

class Reader:
    def __init__(self, b, o=0):
        self.b, self.o = b, o
    def take(self, n):
        if n < 0 or self.o + n > len(self.b):
            raise NifError('truncated')
        v = self.b[self.o:self.o + n]
        self.o += n
        return v
    def u8(self): return self.take(1)[0]
    def u16(self): return struct.unpack('<H', self.take(2))[0]
    def u32(self): return struct.unpack('<I', self.take(4))[0]
    def i32(self): return struct.unpack('<i', self.take(4))[0]
    def f32(self): return struct.unpack('<f', self.take(4))[0]
    def fs(self, n): return list(struct.unpack('<%df' % n, self.take(4 * n)))

def read_nif(path):
    """Header, block types, strings and the raw bytes of every block (by the header's block sizes)."""
    if os.path.getsize(path) > MAX_FILE:
        raise NifError('file too large')
    b = open(path, 'rb').read()
    nl = b.find(b'\n', 0, 64)
    if nl < 0 or not b.startswith(b'Gamebryo File Format, Version 20.2.0.7'):
        raise NifError('not a Skyrim NIF (20.2.0.7)')
    r = Reader(b, nl + 1)
    ver, endian, uv, nblocks, bsver = r.u32(), r.u8(), r.u32(), r.u32(), r.u32()
    if ver != 0x14020007 or endian != 1 or uv != 12 or bsver != 100:
        raise NifError(f'unexpected version {ver:#x}/{uv}/{bsver} (Skyrim SE meshes only)')
    if nblocks > 4096:
        raise NifError('too many blocks')
    for _ in range(3):   # export info: author, process script, export script (BS version 100)
        r.take(r.u8())
    ntypes = r.u16()
    types = [r.take(r.u32()).decode('latin1') for _ in range(ntypes)]
    idx = [r.u16() for _ in range(nblocks)]
    sizes = [r.u32() for _ in range(nblocks)]
    nstr = r.u32(); r.u32()
    if nstr > 65536:
        raise NifError('too many strings')
    strings = [r.take(r.u32()).decode('latin1') for _ in range(nstr)]
    r.take(4 * r.u32())  # groups
    blocks = []
    for i in range(nblocks):
        t = idx[i] & 0x7FFF
        if t >= ntypes:
            raise NifError('bad block type')
        blocks.append((types[t], r.take(sizes[i])))
    return blocks, strings

def name_of(strings, i):
    return strings[i] if 0 <= i < len(strings) else ''

def node_name_scale(d, strings):
    """NiAVObject (BS version 100): name, extra data, controller, flags, translation, rotation, scale."""
    r = Reader(d)
    name = r.i32(); r.take(4 * r.u32()); r.i32(); r.u32(); r.fs(3); r.fs(9)
    return name_of(strings, name), r.f32(), r.o + 4   # (+ collision ref)

def particle_system(blocks, strings, want):
    """The NiParticleSystem named want: its index, scale, shader and alpha property blocks."""
    for i, (t, d) in enumerate(blocks):
        if t != 'NiParticleSystem':
            continue
        name, scale, o = node_name_scale(d, strings)
        if name != want:
            continue
        r = Reader(d, o)
        r.fs(4)                                   # bounding sphere
        skin, shader, alpha = r.i32(), r.i32(), r.i32()
        r.take(8 + 8)                             # vertex description, far/near LOD distances
        data = r.i32()
        for ref in (shader, alpha):
            if not 0 <= ref < len(blocks):
                raise NifError(f'{want}: missing shader or alpha property')
        if blocks[shader][0] != 'BSEffectShaderProperty' or blocks[alpha][0] != 'NiAlphaProperty':
            raise NifError(f'{want}: unexpected property blocks')
        if not 0 <= data < len(blocks) or blocks[data][0] != 'NiPSysData':
            data = -1
        return i, scale, shader, alpha, data
    raise NifError(f'no particle system {want}')

def effect_shader(d):
    r = Reader(d)
    r.i32(); r.take(4 * r.u32()); r.i32()
    f1, f2 = r.u32(), r.u32()
    r.fs(4)                                       # UV offset, scale
    src = r.take(r.u32()).decode('latin1')
    r.take(4)                                     # clamp, lighting influence, env LOD, unused
    r.fs(4)                                       # falloff
    emissive = r.fs(4)
    mult, soft = r.f32(), r.f32()
    grey = r.take(r.u32()).decode('latin1')
    return dict(flags1=f1, flags2=f2, texture=src, gradient=grey, emissive=emissive[:3], emissive_mult=mult, soft=soft)

def alpha_property(d):
    r = Reader(d)
    r.i32(); r.take(4 * r.u32()); r.i32()
    return r.u16()

def modifier_head(d, strings):
    r = Reader(d)
    name, order, target = r.i32(), r.u32(), r.i32()
    r.u8()
    return name_of(strings, name), target, r

def recipe_for(path, system):
    blocks, strings = read_nif(path)
    ps, scale, shader, alpha, data = particle_system(blocks, strings, system)
    rec = dict(system=system, scale=scale)
    rec.update(effect_shader(blocks[shader][1]))
    af = alpha_property(blocks[alpha][1])
    if not (af & 1) or (af >> 1 & 15) != 6 or (af >> 5 & 15) != 0:
        raise NifError(f'{system}: not additive (SrcAlpha + One) blending, flags {af:#x}')
    rec.update(gravity=0.0, drag=0.0, grid=(1, 1), sub=(0, 0, 1, 0), scales=[1.0])
    found = set()
    for t, d in blocks:
        if t in ('NiPSysSphereEmitter', 'NiPSysBoxEmitter', 'NiPSysCylinderEmitter'):
            _, target, r = modifier_head(d, strings)
            if target != ps: continue
            v = r.fs(14); r.i32()
            ext = r.fs({'NiPSysSphereEmitter': 1, 'NiPSysBoxEmitter': 3, 'NiPSysCylinderEmitter': 2}[t])
            kind = {'NiPSysSphereEmitter': 1, 'NiPSysBoxEmitter': 2, 'NiPSysCylinderEmitter': 3}[t]
            rec.update(speed=v[0], speed_var=v[1], decl=v[2], decl_var=v[3], planar=v[4], planar_var=v[5],
                       size=v[10], size_var=v[11], life=v[12], life_var=v[13], emitter=kind, extent=(ext + [0, 0])[:3])
            found.add('emitter')
        elif t == 'BSPSysSimpleColorModifier':
            _, target, r = modifier_head(d, strings)
            if target != ps: continue
            v = r.fs(18)
            rec.update(fade_in=v[0], fade_out=v[1], keys=v[2:6], c1=v[6:10], c2=v[10:14], c3=v[14:18])
            found.add('colour')
        elif t == 'BSPSysScaleModifier':
            _, target, r = modifier_head(d, strings)
            if target != ps: continue
            n = r.u32()
            if not 1 <= n <= 32: raise NifError(f'{system}: {n} scale steps')
            rec['scales'] = r.fs(n)
        elif t == 'NiPSysGravityModifier':
            _, target, r = modifier_head(d, strings)
            if target != ps: continue
            r.i32(); axis = r.fs(3); r.f32(); strength = r.f32()
            rec['gravity'] += strength * axis[2]
        elif t == 'NiPSysDragModifier':
            _, target, r = modifier_head(d, strings)
            if target != ps: continue
            r.i32(); r.fs(3); rec['drag'] = max(rec['drag'], r.f32())
        elif t == 'BSPSysSubTexModifier':
            _, target, r = modifier_head(d, strings)
            if target != ps: continue
            start = r.u32(); fudge, end, ls, le, count, count_fudge = r.fs(6)
            rec['sub'] = (float(start), fudge, max(count, 1.0), count_fudge)
    # the birth rate: the emitter controller aimed at this system (its float interpolator's value)
    for t, d in blocks:
        if t in ('NiPSysEmitterCtlr', 'BSPSysMultiTargetEmitterCtlr'):
            r = Reader(d)
            r.i32(); r.u16(); r.fs(4)
            target, interp = r.i32(), r.i32()
            if target != ps or not 0 <= interp < len(blocks) or blocks[interp][0] != 'NiFloatInterpolator':
                continue
            rate = Reader(blocks[interp][1]).f32()
            if 0.0 < rate < 1000.0:
                rec['rate'] = rate
                found.add('rate')
    # the texture grid: NiPSysData's sub-texture offsets (x, width, y, height per cell; one size for all)
    if data >= 0:
        grid = subtexture_grid(blocks[data][1])
        if grid: rec['grid'] = grid
    missing = {'emitter', 'colour', 'rate'} - found
    if missing:
        raise NifError(f'{system}: no {", ".join(sorted(missing))}')
    return rec

def subtexture_grid(d):
    for shift in range(4):
        k = (len(d) - shift) // 4
        for j in range(k - 1):
            cnt = struct.unpack_from('<I', d, shift + 4 * j)[0]
            if not 2 <= cnt <= 64 or j + 1 + 4 * cnt > k: continue
            q = struct.unpack_from('<%df' % (4 * cnt), d, shift + 4 * (j + 1))
            cells = [q[m:m + 4] for m in range(0, 4 * cnt, 4)]
            w, h = cells[0][1], cells[0][3]
            if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0): continue
            if any(abs(c[1] - w) > 1e-4 or abs(c[3] - h) > 1e-4 or not (0 <= c[0] < 1 and 0 <= c[2] < 1) for c in cells): continue
            cols, rows = round(1.0 / w), round(1.0 / h)
            if cols * rows == cnt and abs(cols * w - 1.0) < 1e-3 and abs(rows * h - 1.0) < 1e-3:
                return (cols, rows)
    return None

def check_dds(path):
    b = open(path, 'rb').read(148)
    if len(b) < 148 or b[:4] != b'DDS ':
        raise NifError(f'{path}: not a DDS file')
    h, w = struct.unpack_from('<II', b, 12)
    if not (1 <= w <= 16384 and 1 <= h <= 16384) or os.path.getsize(path) > 128 << 20:
        raise NifError(f'{path}: unexpected size')
    return w, h

TYPES = [('torch', '03 Flame Size Options/{size}/meshes/mps/mpstorchfire01.nif', ['pFireballCore05']),
         ('brazier', '03 Flame Size Options/{size}/meshes/mps/mpsfiresmall01.nif', ['FlamesTall02', 'FlamesLow02'])]

def find_file(root, rel):
    """rel under root, matched without regard to case (the mod mixes cases)."""
    p = root
    for part in rel.split('/'):
        if not os.path.isdir(p): return None
        hit = [e for e in os.listdir(p) if e.lower() == part.lower()]
        if not hit: return None
        p = os.path.join(p, hit[0])
    return p

def fmt(v):
    if isinstance(v, int): return str(v)
    clean = lambda x: 0.0 if abs(x) < 1e-30 else x   # tiny denormal leftovers in the files (colour alphas)
    return ' '.join(f'{clean(x):.6g}' for x in v) if isinstance(v, (list, tuple)) else f'{clean(v):.6g}'

def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mod')
    ap.add_argument('textures', help='<game>/textures/<serial>')
    ap.add_argument('--resolution', default='2x', choices=['1x', '2x', '4x'])
    ap.add_argument('--size', default='2x', choices=['1x', '2x', '4x'])
    ap.add_argument('--colour', default='freesia', choices=['freesia', 'orange', 'yellow'])
    ap.add_argument('--glow', default='normal', choices=['normal', 'more'])
    a = ap.parse_args(argv)
    out = os.path.join(a.textures, 'flames')
    layers, textures = [], []
    for kind, rel, systems in TYPES:
        nif = find_file(a.mod, rel.format(size=a.size))
        if not nif:
            raise NifError(f'not found in the mod folder: {rel.format(size=a.size)}')
        for s in systems:
            rec = recipe_for(nif, s)
            rec['kind'] = kind
            rec['source'] = os.path.basename(nif)
            tex = os.path.basename(rec['texture'].replace('\\', '/')).lower()
            if tex not in textures: textures.append(tex)
            rec['tex_index'] = textures.index(tex)
            layers.append(rec)
    grads = {os.path.basename(r['gradient'].replace('\\', '/')).lower() for r in layers}
    if grads != {'gradflame01.dds'}:
        raise NifError(f'unexpected gradients {sorted(grads)}')
    files = {}
    for t in textures:
        p = find_file(a.mod, f'01 Resolution Options/{a.resolution}/textures/effects/{t}')
        if not p: raise NifError(f'texture {t} not in the mod ({a.resolution})')
        files[t] = p
    glow = {'normal': 'Normal Glow', 'more': 'More Glow'}[a.glow]
    p = find_file(a.mod, f'02 Flame Color Options/{glow}/{a.colour}/textures/effects/gradients/gradflame01.dds')
    if not p: raise NifError('gradient gradflame01.dds not found for that colour')
    files['gradflame01.dds'] = p
    sizes = {t: check_dds(p) for t, p in files.items()}
    if len(textures) > 3: raise NifError('more than three flame textures')
    os.makedirs(out, exist_ok=True)
    for t, p in files.items():
        shutil.copyfile(p, os.path.join(out, t))
    lines = [f'# DW5XL issue 122: flame recipes made by tools/inferno_flames.py v{VERSION} from the mod "Inferno - Fire',
             f'# Effects Redux" (Retrospect): resolution {a.resolution}, flame size {a.size}, colour {a.colour}, glow {a.glow}.',
             '# Made from the player\'s own download: local only, never in Git or a release.',
             f'flames {VERSION}']
    for i, t in enumerate(textures):
        lines.append(f'texture {i} {t}  # {sizes[t][0]}x{sizes[t][1]}')
    lines.append('gradient gradflame01.dds')
    for r in layers:
        lines.append(f'layer {r["kind"]} {r["system"]}  # {r["source"]}')
        for key in ('tex_index', 'rate', 'life', 'life_var', 'size', 'size_var', 'speed', 'speed_var', 'decl', 'decl_var',
                    'planar', 'planar_var', 'emitter', 'extent', 'drag', 'gravity', 'grid', 'sub', 'fade_in', 'fade_out',
                    'keys', 'c1', 'c2', 'c3', 'emissive', 'emissive_mult', 'soft', 'scale', 'flags1', 'scales'):
            v = r[key]
            lines.append(f'  {key} {fmt(list(v) if isinstance(v, tuple) else v)}')
    with open(os.path.join(out, 'flames.txt'), 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'{len(layers)} layers, {len(files)} textures -> {out}')
    return 0

if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except (NifError, OSError, struct.error) as e:
        print(f'inferno_flames: {e}', file=sys.stderr)
        sys.exit(1)
