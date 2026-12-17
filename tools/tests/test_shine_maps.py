# SPDX-License-Identifier: GPL-3.0-only
"""Issue 108: tools/shine_maps.py on synthetic atlases (no game data): islands, proposed materials, review file
edits and the shine map's values. Standard library only; runs on Linux and Windows."""

import importlib.util
import os
import random
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location('shine_maps', os.path.join(HERE, '..', 'shine_maps.py'))
sm = importlib.util.module_from_spec(SPEC)
sys.modules['shine_maps'] = sm   # dataclasses look their module up
SPEC.loader.exec_module(sm)

W, H = 120, 136   # 3 x 2 tiles of 40 x 60, then a cut-out strip of 16 rows (alpha 0)
TILES = [
    # (x, y, material, base colour, noise, glint share)
    (0, 0, 'steel', (130, 130, 135), 25, 0.03),
    (40, 0, 'gold', (200, 160, 50), 30, 0.03),
    (80, 0, 'skin', (215, 160, 125), 4, 0.0),
    (0, 60, 'hair', (30, 25, 22), 6, 0.0),
    (40, 60, 'leather', (85, 55, 35), 5, 0.0),
    (80, 60, 'cloth', (50, 140, 60), 8, 0.0),
]


def synthetic_atlas(seed=108):
    """Six touching 40 x 60 tiles of known materials, as a PS2 dump stores them (alpha 128 = opaque)."""
    rnd = random.Random(seed)
    px = [(0, 0, 0, 0)] * (W * H)
    for x0, y0, _, base, noise, glints in TILES:
        for y in range(y0, y0 + 60):
            for x in range(x0, x0 + 40):
                if rnd.random() < glints:
                    c = tuple(min(255, v + 90) for v in (max(base),) * 3)   # a painted glint: bright, greyish
                else:
                    d = rnd.randint(-noise, noise)
                    c = tuple(max(0, min(255, v + d + rnd.randint(-2, 2))) for v in base)
                px[y * W + x] = c + (128,)
    return sm.Image(W, H, px)


def save(img, path):
    data = bytearray()
    for p in img.px:
        data.extend(p)
    sm.write_png(path, img.w, img.h, bytes(data), 4)


class ShineMapsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_names(self):
        # the map is named after the image without the palette hash (one map serves every palette)
        self.assertEqual(sm.image_name('cc369c2926c2ed4d-57673672f27bd3f0-00002213.png'), 'cc369c2926c2ed4d-00002213')
        self.assertEqual(sm.image_name('/x/f9a7286c796ff8b-00001594.png'), 'f9a7286c796ff8b-00001594')
        self.assertEqual(sm.image_name('aa-bb-r16x20-00002214_upscayl.dds'), 'aa-r16x20-00002214')
        with self.assertRaises(SystemExit):
            sm.image_name('face.png')

    def test_png_round_trip(self):
        img = synthetic_atlas()
        path = os.path.join(self.dir, 'a.png')
        save(img, path)
        back = sm.read_png(path)
        self.assertEqual((back.w, back.h), (W, H))
        self.assertEqual(back.px, img.px)

    def test_six_islands_and_materials(self):
        img = synthetic_atlas()
        islands, labels = sm.propose_islands(img)
        self.assertEqual(len(islands), 6, [(it.box, it.material) for it in islands])
        by_box = {it.box: it for it in islands}
        for x0, y0, material, *_ in TILES:
            it = by_box.get((x0, y0, 40, 60))
            self.assertIsNotNone(it, f'no island for the {material} tile at {x0},{y0}: {sorted(by_box)}')
            self.assertEqual(it.pixels, 40 * 60)
            self.assertEqual(it.material, material, f'{material} tile: {it}')
        self.assertTrue(all(labels[y * W + x] == 0 for y in range(120, H) for x in range(W)))   # cut-out: none

    def test_review_and_map(self):
        img = synthetic_atlas()
        src = os.path.join(self.dir, 'dumps', '1234abcd-5678ef-00002213.png')
        os.makedirs(os.path.dirname(src))
        save(img, src)
        out, maps = os.path.join(self.dir, 'review'), os.path.join(self.dir, 'replacements')
        self.assertEqual(sm.main(['propose', src, '--out', out]), 0)
        for suffix in ('.review.txt', '.islands.png', '.preview.png'):
            self.assertTrue(os.path.exists(os.path.join(out, '1234abcd-00002213' + suffix)), suffix)
        self.assertEqual(sm.main(['make', out, '--to', maps]), 0)
        spec = sm.read_png(os.path.join(maps, '1234abcd-00002213.spec.png'))
        self.assertEqual((spec.w, spec.h), (W, H))
        for x0, y0, material, *_ in TILES:
            shine, sharp = sm.MATERIALS[material][:2]
            want = (sm.to_byte(shine), 0, 0, sm.to_byte(sharp))
            got = {spec.px[y * W + x] for y in range(y0, y0 + 60) for x in range(x0, x0 + 40)}
            self.assertEqual(got, {want}, material)   # exactly the table's values on every pixel of the island
        self.assertEqual({spec.px[y * W + x] for y in range(120, H) for x in range(W)}, {(0, 0, 0, 0)})

        # the owner's edits: the cloth island becomes lacquer, a rectangle on the steel tile gets custom values
        review = os.path.join(out, '1234abcd-00002213.review.txt')
        with open(review, encoding='utf-8') as f:
            lines = f.read().splitlines()
        cloth = [l for l in lines if not l.startswith('#') and l.split()[1] == 'cloth']
        self.assertEqual(len(cloth), 1)
        cloth_id = cloth[0].split()[0]
        lines = [l.replace(' cloth ', ' lacquer ', 1) if l.split()[:1] == [cloth_id] else l for l in lines]
        lines.append('rect 0 0 10 10 0.5/1')
        with open(review, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        self.assertEqual(sm.main(['make', out, '--to', maps]), 0)
        spec = sm.read_png(os.path.join(maps, '1234abcd-00002213.spec.png'))
        lacquer = sm.MATERIALS['lacquer']
        self.assertEqual(spec.px[(60 + 30) * W + 100], (sm.to_byte(lacquer[0]), 0, 0, sm.to_byte(lacquer[1])))
        self.assertEqual(spec.px[5 * W + 5], (128, 0, 0, 255))
        self.assertEqual(spec.px[5 * W + 15], (sm.to_byte(0.85), 0, 0, sm.to_byte(0.85)))   # steel outside it

        # a bad material is refused with its line
        with open(review, 'a', encoding='utf-8') as f:
            f.write('rect 0 0 1 1 chrome\n')
        with self.assertRaises(SystemExit):
            sm.main(['make', out, '--to', maps])

    def test_gold_trim(self):
        # a steel plate with thin gold lines: steel+gold, the lines gold in the map
        img = synthetic_atlas()
        px = list(img.px)
        for y in range(0, 60):
            for x in (10, 25):
                px[y * W + x] = (235, 190, 60, 128)
        img = sm.Image(W, H, px)
        islands, labels = sm.propose_islands(img)
        steel = [it for it in islands if it.box == (0, 0, 40, 60)]
        self.assertEqual(len(steel), 1)
        self.assertEqual(steel[0].material, 'steel+gold')
        gold = sm.gold_pixels(img, labels, islands)
        per_pixel = sm.paint(W, H, labels, {it.id: it.material for it in islands}, [], gold)
        self.assertEqual(per_pixel[30 * W + 10], 'gold')
        self.assertEqual(per_pixel[30 * W + 12], 'steel')

    def test_census(self):
        folder = os.path.join(self.dir, 'census')
        os.makedirs(folder)
        img = synthetic_atlas()
        save(img, os.path.join(folder, 'aa-11-00002213.png'))
        save(img, os.path.join(folder, 'bb-22-00002213.png'))
        with open(os.path.join(folder, 'census.tsv'), 'w', encoding='utf-8') as f:
            f.write('# issue 108 shine census\ndraws\tpalettes\tmap\timage\ttexels\n'
                    '500\t3\tno\tbb-00002213\tbb-22-00002213.png\n'
                    '900\t1\tyes\taa-00002213\taa-11-00002213.png\n'
                    '20\t1\tno\tcc-00002213\tcc-33-00002213.png\n')
        rows = sm.read_census(folder)
        self.assertEqual([r['image'] for r in rows], ['aa-00002213', 'bb-00002213', 'cc-00002213'])
        out = os.path.join(self.dir, 'review')
        # the most drawn without a map: bb (aa has one, cc's texels are missing)
        self.assertEqual(sm.main(['propose', '--census', folder, '--top', '3', '--out', out]), 0)
        self.assertEqual(sorted(f for f in os.listdir(out) if f.endswith('.review.txt')), ['bb-00002213.review.txt'])


try:   # issue 118: the PBR maps are made with Pillow (not in the standard library): skipped without it
    from PIL import Image as PilImage
except ImportError:
    PilImage = None


@unittest.skipUnless(PilImage, 'Pillow is not installed')
def face_atlas(face=(200, 150, 120), seed=118):
    """A DW5-style atlas: a 48 x 48 block in the top-left corner (the face) beside bronze-coloured plates of
    nearly the same colour, which the colour rules alone call metal."""
    rnd = random.Random(seed)
    w, h = 128, 160
    px = []
    for y in range(h):
        for x in range(w):
            if x < 48 and y < 48:
                base, noise = face, 3
            else:
                base, noise = (150, 105, 70), 22
            d = rnd.randint(-noise, noise)
            px.append(tuple(max(0, min(255, v + d)) for v in base) + (128,))
    return sm.Image(w, h, px)


class FaceBlockTest(unittest.TestCase):
    """Issue 118: the face block of DW5's atlases is proposed as skin, not as the armour around it."""

    def box(self, img):
        mask = sm.opaque_mask(img)
        return sm.face_box(img, mask, sm.seam_sums(sm.perceptual(img), mask))

    def test_face_block_found(self):
        self.assertEqual(self.box(face_atlas()), (0, 0, 48, 48))

    def test_grey_corner_is_no_face(self):
        self.assertIsNone(self.box(face_atlas(face=(130, 130, 135))))   # a steel plate in the corner
        self.assertIsNone(self.box(synthetic_atlas()))                  # issue 108's atlas: steel top-left

    def test_proposal_paints_the_block_skin(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'aa-bb-00002613.png')
            save(face_atlas(), path)
            sm.propose_one(path, d, 512, 600.0)
            review = sm.read_review(os.path.join(d, 'aa-00002613.review.txt'))
            self.assertEqual(review.rects, [(0, 0, 48, 48, 'skin')])
            w, h, labels, gold = sm.read_labels(os.path.join(d, 'aa-00002613.islands.png'))
            per_pixel = sm.paint(w, h, labels, review.materials, review.rects, gold)
            self.assertTrue(all(per_pixel[y * w + x] == 'skin' for y in range(48) for x in range(48)))


class PbrMapsTest(unittest.TestCase):
    """Issue 118: pbr_maps on synthetic textures (cloth: bump strength 1)."""
    N = 96

    def maps(self, pixel):
        tex = PilImage.new('RGB', (self.N, self.N))
        tex.putdata([pixel(x, y) for y in range(self.N) for x in range(self.N)])
        spec = PilImage.new('RGBA', (self.N, self.N), (0, 0, 0, 0))   # shine 0, sharpness 0: cloth
        pbr, pairs = sm.pbr_maps(tex, spec, radius=3.0, gain=3.0)
        self.assertEqual(set(pairs), {'cloth'})
        return pbr.split()

    def inner(self, channel):   # away from the edges (the blur and the kernels clamp there)
        return [channel.getpixel((x, y)) for y in range(16, self.N - 16) for x in range(16, self.N - 16)]

    def test_material_values(self):
        rough, metal, _, _ = self.maps(lambda x, y: (100, 100, 100))
        self.assertEqual(set(self.inner(rough)), {sm.to_byte(sm.PBR['cloth'][0])})
        self.assertEqual(set(self.inner(metal)), {0})

    def test_flat_colour_gives_flat_normal(self):
        _, _, nx, ny = self.maps(lambda x, y: (90, 120, 60))
        self.assertEqual(set(self.inner(nx)) | set(self.inner(ny)), {128})

    def test_painted_gradient_gives_no_slope(self):
        # large painted shading (a ramp over the whole texture) is not shape: the high-pass removes it
        _, _, nx, ny = self.maps(lambda x, y: (x * 2, x * 2, x * 2))
        self.assertLessEqual(max(abs(v - 128) for v in self.inner(nx) + self.inner(ny)), 2)

    def test_fine_pattern_gives_slope(self):
        _, _, nx, ny = self.maps(lambda x, y: (200, 200, 200) if (x // 2) % 2 else (60, 60, 60))
        self.assertGreater(max(abs(v - 128) for v in self.inner(nx)), 20)
        self.assertLessEqual(max(abs(v - 128) for v in self.inner(ny)), 2)   # vertical stripes: no slope along y

    def test_normal_directions(self):
        # a bright ridge: the side above it faces up (ny < 128), below it down; left of a vertical ridge faces left
        _, _, _, ny = self.maps(lambda x, y: (220, 220, 220) if y == 48 else (60, 60, 60))
        self.assertLess(ny.getpixel((48, 47)), 128)
        self.assertGreater(ny.getpixel((48, 49)), 128)
        _, _, nx, _ = self.maps(lambda x, y: (220, 220, 220) if x == 48 else (60, 60, 60))
        self.assertLess(nx.getpixel((47, 48)), 128)
        self.assertGreater(nx.getpixel((49, 48)), 128)


@unittest.skipUnless(PilImage, 'Pillow is not installed')
class HeightMapTest(unittest.TestCase):
    """Issue 126: height_map on a synthetic ground texture: bright stones with dark gaps on the left, flat ground with
    a large painted dark patch on the right (spec criterion 5: stones above gaps, the patch within 10 % of 128)."""

    def texture(self):
        rnd = random.Random(126)
        w, h = 192, 128
        img = PilImage.new('RGB', (w, h))
        px = img.load()
        for y in range(h):
            for x in range(w):
                n = rnd.randint(-4, 4)
                if x < 96:
                    gap = x % 12 < 2 or y % 12 < 2          # 10 x 10 stones, 2-pixel gaps
                    v = 60 if gap else 170
                else:
                    v = 90 if 120 <= x < 168 and 40 <= y < 88 else 120   # 48 x 48 painted patch
                px[x, y] = (v + n, v + n, v + n)
        return img

    def test_stones_gaps_patch(self):
        h = sm.height_map(self.texture(), radius=6.0, crack=5, crack_gain=1.5)
        stones = [h.getpixel((x, y)) for y in range(12, 84, 12) for x in range(12, 84, 12)
                  for x, y in [(x + 6, y + 6)]]
        gaps = [h.getpixel((x, y)) for y in range(12, 84, 12) for x in range(12, 84, 12) for x, y in [(x, y + 6)]]
        patch = [h.getpixel((x, y)) for y in range(56, 72) for x in range(136, 152)]
        self.assertGreater(sum(stones) / len(stones), sum(gaps) / len(gaps) + 40)
        self.assertLessEqual(abs(sum(patch) / len(patch) - 128), 12.8)


if __name__ == '__main__':
    unittest.main()
