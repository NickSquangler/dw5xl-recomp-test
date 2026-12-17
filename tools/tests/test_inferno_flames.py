#!/usr/bin/env python3
# DW5XL issue 122: tools/inferno_flames.py on a synthetic mod folder (no mod files: small NIF and DDS files written
# here in the mod's layout): the recipes read back exactly, the textures copied, and broken files refused.
import os, struct, subprocess, sys, tempfile, unittest

TOOL = os.path.join(os.path.dirname(__file__), '..', 'inferno_flames.py')

def sstr(s): b = s.encode(); return struct.pack('<B', len(b)) + b
def lstr(s): b = s.encode(); return struct.pack('<I', len(b)) + b

def nif(blocks, strings):
    """A Skyrim SE NIF: header (20.2.0.7, user 12, BS 100), then the blocks (type name, bytes)."""
    types = []
    for t, _ in blocks:
        if t not in types: types.append(t)
    h = b'Gamebryo File Format, Version 20.2.0.7\n'
    h += struct.pack('<IBII', 0x14020007, 1, 12, len(blocks)) + struct.pack('<I', 100)
    h += sstr('test') + sstr('') + sstr('')
    h += struct.pack('<H', len(types)) + b''.join(lstr(t) for t in types)
    h += b''.join(struct.pack('<H', types.index(t)) for t, _ in blocks)
    h += b''.join(struct.pack('<I', len(d)) for _, d in blocks)
    h += struct.pack('<II', len(strings), max(len(s) for s in strings)) + b''.join(lstr(s) for s in strings)
    h += struct.pack('<I', 0)
    return h + b''.join(d for _, d in blocks)

def avobject(name, scale):
    return struct.pack('<iIiI', name, 0, -1, 14) + struct.pack('<3f', 0, 0, 0) + struct.pack('<9f', 1, 0, 0, 0, 1, 0, 0, 0, 1) + \
        struct.pack('<f', scale) + struct.pack('<i', -1)

def psys(name, scale, shader, alpha, data):
    return avobject(name, scale) + struct.pack('<4f', 0, 0, 0, 1) + struct.pack('<iii', -1, shader, alpha) + \
        struct.pack('<Q', 0) + struct.pack('<4H', 0, 0, 0, 0) + struct.pack('<i', data) + b'\x00' * 9

def effect(texture, flags1):
    return struct.pack('<iIi', -1, 0, -1) + struct.pack('<II', flags1, 0x20) + struct.pack('<4f', 0, 0, 1, 1) + lstr(texture) + \
        bytes([3, 255, 0, 0]) + struct.pack('<4f', 1, 1, 0, 0) + struct.pack('<4f', 1, 0.75, 0.5, 1) + struct.pack('<2f', 3, 100) + \
        lstr('textures\\effects\\gradients\\GradFlame01.dds')

def alpha(flags=0x100D):
    return struct.pack('<iIi', -1, 0, -1) + struct.pack('<HB', flags, 128)

def mod(target, name=0):
    return struct.pack('<iIiB', name, 0, target, 1)

def sphere(target, rate_life):
    speed, size, life = rate_life
    return mod(target) + struct.pack('<14f', speed, 1, 0, 0.2, 0, 0.4, 1, 1, 1, 1, size, 0.5, life, 0.05) + struct.pack('<i', -1) + \
        struct.pack('<f', 5)

def colour(target):
    return mod(target) + struct.pack('<18f', 0.1, 0.5, 0, 0, 0, 1, 0, 0, 0, 0, 0.4, 0.4, 0.4, 0.8, 0, 0, 0, 0)

def scales(target, values):
    return mod(target) + struct.pack('<I', len(values)) + struct.pack('<%df' % len(values), *values)

def ctlr(target, interp):
    return struct.pack('<iHffff', -1, 0x48, 1, 0, 0, 1) + struct.pack('<ii', target, interp) + struct.pack('<i', 0) + struct.pack('<i', -1)

def data(cols, rows):
    cells = [(c / cols, 1 / cols, r / rows, 1 / rows) for r in range(rows) for c in range(cols)]
    return b'\x00' * 21 + struct.pack('<I', len(cells)) + b''.join(struct.pack('<4f', *c) for c in cells) + b'\x00' * 3

def flame_nif(systems):
    """systems: (name, texture, grid, rate) each with its own shader, alpha, data, emitter, colour, scale, controller."""
    strings = [s[0] for s in systems]
    blocks = []
    for i, (name, tex, grid, rate) in enumerate(systems):
        base = len(blocks)
        ps, sh, al, dt, ip = base, base + 1, base + 2, base + 3, base + 4
        blocks += [('NiParticleSystem', psys(i, 2.0, sh, al, dt)), ('BSEffectShaderProperty', effect(tex, 0x80000030)),
                   ('NiAlphaProperty', alpha()), ('NiPSysData', data(*grid)), ('NiFloatInterpolator', struct.pack('<fi', rate, -1)),
                   ('NiPSysSphereEmitter', sphere(ps, (54, 13, 0.333))), ('BSPSysSimpleColorModifier', colour(ps)),
                   ('BSPSysScaleModifier', scales(ps, [0.1, 1.0, 0.65])), ('NiPSysEmitterCtlr', ctlr(ps, ip))]
    return nif(blocks, strings)

def dds(w, h):
    head = bytearray(148)
    head[0:4] = b'DDS '
    struct.pack_into('<IIIII', head, 4, 124, 0x1007, h, w, 0)
    struct.pack_into('<I', head, 76, 32); struct.pack_into('<I', head, 80, 4); head[84:88] = b'DX10'
    struct.pack_into('<IIIII', head, 128, 98, 3, 0, 1, 0)
    return bytes(head) + b'\x00' * (w * h)

def write(path, b):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f: f.write(b)

def make_mod(root, torch=None):
    write(os.path.join(root, '03 Flame Size Options', '2x', 'meshes', 'mps', 'MPSTorchFire01.nif'),
          torch if torch is not None else flame_nif([('pFireballCore05', 'textures\\effects\\FXFireAtlas04.dds', (1, 8), 13.5)]))
    write(os.path.join(root, '03 Flame Size Options', '2x', 'meshes', 'mps', 'MPSFireSmall01.nif'),
          flame_nif([('pSmallSparks07', 'textures\\effects\\SparksGrayGlow.dds', (1, 1), 15.0),
                     ('FlamesTall02', 'textures\\effects\\FXfireAnim04loop.dds', (8, 4), 15.0),
                     ('FlamesLow02', 'textures\\effects\\FireballQuad01.dds', (2, 2), 12.0)]))
    for t, (w, h) in {'fxfireatlas04.dds': (8, 64), 'FXfireAnim04loop.dds': (32, 16), 'fireballquad01.dds': (16, 16)}.items():
        write(os.path.join(root, '01 Resolution Options', '2x', 'textures', 'effects', t), dds(w, h))
    write(os.path.join(root, '02 Flame Color Options', 'Normal Glow', 'Freesia', 'textures', 'effects', 'gradients', 'gradflame01.dds'), dds(16, 4))

def run(mod_dir, out):
    return subprocess.run([sys.executable, '-I', TOOL, mod_dir, out], capture_output=True, text=True)

class InfernoFlames(unittest.TestCase):
    def test_recipes(self):
        with tempfile.TemporaryDirectory() as d:
            make_mod(os.path.join(d, 'mod'))
            r = run(os.path.join(d, 'mod'), os.path.join(d, 'tex'))
            self.assertEqual(r.returncode, 0, r.stderr)
            out = os.path.join(d, 'tex', 'flames')
            self.assertEqual(sorted(os.listdir(out)), ['fireballquad01.dds', 'flames.txt', 'fxfireanim04loop.dds',
                                                       'fxfireatlas04.dds', 'gradflame01.dds'])
            with open(os.path.join(out, 'flames.txt'), encoding='utf-8') as f: text = f.read()
            layers = [l.split()[1:3] for l in text.splitlines() if l.startswith('layer ')]
            self.assertEqual(layers, [['torch', 'pFireballCore05'], ['brazier', 'FlamesTall02'], ['brazier', 'FlamesLow02']])
            blocks = text.split('layer ')[1:]
            torch = dict(l.strip().split(' ', 1) for l in blocks[0].splitlines()[1:])
            self.assertEqual(torch['rate'], '13.5')
            self.assertEqual(torch['grid'], '1 8')
            self.assertEqual(torch['speed'], '54')
            self.assertEqual(torch['size'], '13')
            self.assertEqual(torch['emitter'], '1')
            self.assertEqual(torch['scale'], '2')
            self.assertEqual(torch['flags1'], str(0x80000030))
            self.assertEqual(torch['scales'], '0.1 1 0.65')
            self.assertEqual(torch['c2'], '0.4 0.4 0.4 0.8')
            tall = dict(l.strip().split(' ', 1) for l in blocks[1].splitlines()[1:])
            self.assertEqual(tall['grid'], '8 4')
            self.assertEqual(tall['tex_index'], '1')
            low = dict(l.strip().split(' ', 1) for l in blocks[2].splitlines()[1:])
            self.assertEqual(low['grid'], '2 2')

    def test_refused(self):
        good = flame_nif([('pFireballCore05', 'textures\\effects\\FXFireAtlas04.dds', (1, 8), 13.5)])
        cases = {'truncated': good[:len(good) // 2],
                 'other version': good.replace(b'20.2.0.7', b'20.0.0.5', 1),
                 'no such system': flame_nif([('pOther', 'textures\\effects\\FXFireAtlas04.dds', (1, 8), 13.5)])}
        for what, b in cases.items():
            with self.subTest(what), tempfile.TemporaryDirectory() as d:
                make_mod(os.path.join(d, 'mod'), torch=b)
                r = run(os.path.join(d, 'mod'), os.path.join(d, 'tex'))
                self.assertNotEqual(r.returncode, 0, what)
                self.assertIn('inferno_flames:', r.stderr)
                self.assertFalse(os.path.exists(os.path.join(d, 'tex', 'flames', 'flames.txt')))

if __name__ == '__main__':
    unittest.main()
