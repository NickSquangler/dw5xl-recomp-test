# SPDX-License-Identifier: GPL-3.0-only
"""Issue 131: tools/ground_materials.py on synthetic downloads and a synthetic ground census (no game data): map
files found by name (ambientCG and Poly Haven), the packed albedo/normal/material.txt, DirectX normals turned to
OpenGL, the height stretched, and colour proposals. Needs Pillow (skipped without it)."""

import importlib.util
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location('ground_materials', os.path.join(HERE, '..', 'ground_materials.py'))
gm = importlib.util.module_from_spec(SPEC)
sys.modules['ground_materials'] = gm
SPEC.loader.exec_module(gm)

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


@unittest.skipUnless(Image, 'Pillow is not installed')
class GroundMaterialsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, folder, name, mode, size, colour):
        os.makedirs(folder, exist_ok=True)
        Image.new(mode, size, colour).save(os.path.join(folder, name))

    def test_find_maps_ambientcg_and_polyhaven(self):
        a = os.path.join(self.dir, 'a')
        for n in ['Ground054_2K-JPG_Color.jpg', 'Ground054_2K-JPG_Displacement.jpg', 'Ground054_2K-JPG_NormalGL.jpg',
                  'Ground054_2K-JPG_NormalDX.jpg', 'Ground054_2K-JPG_Roughness.jpg', 'Ground054_2K-JPG_AmbientOcclusion.jpg']:
            self.make(a, n, 'RGB', (8, 8), (1, 2, 3))
        m = gm.find_maps(a)
        self.assertTrue(m['color'].endswith('_Color.jpg'))
        self.assertTrue(m['height'].endswith('_Displacement.jpg'))
        self.assertTrue(m['normal_gl'].endswith('_NormalGL.jpg'))
        self.assertTrue(m['normal_dx'].endswith('_NormalDX.jpg'))
        self.assertTrue(m['rough'].endswith('_Roughness.jpg'))
        p = os.path.join(self.dir, 'p')
        for n in ['forest_ground_04_diff_2k.jpg', 'forest_ground_04_disp_2k.png', 'forest_ground_04_nor_gl_2k.jpg',
                  'forest_ground_04_rough_2k.jpg', 'forest_ground_04_arm_2k.jpg']:
            self.make(p, n, 'RGB', (8, 8), (1, 2, 3))
        m = gm.find_maps(p)
        self.assertTrue(m['color'].endswith('_diff_2k.jpg'))
        self.assertTrue(m['height'].endswith('_disp_2k.png'))
        self.assertTrue(m['normal_gl'].endswith('_nor_gl_2k.jpg'))
        self.assertNotIn('normal_dx', m)   # the GL normal is not taken for a DirectX one
        self.assertTrue(m['rough'].endswith('_rough_2k.jpg'))

    def test_import_packs_maps(self):
        src = os.path.join(self.dir, 'dl')
        os.makedirs(src)
        Image.new('RGB', (64, 32), (100, 80, 60)).save(os.path.join(src, 'Mud01_Color.png'))
        h = Image.new('L', (64, 32), 0)
        h.paste(100, (0, 0, 32, 32))
        h.paste(60, (32, 0, 64, 32))   # 60 .. 100: stretched to 0 .. 255
        h.save(os.path.join(src, 'Mud01_Displacement.png'))
        Image.new('RGB', (64, 32), (140, 90, 250)).save(os.path.join(src, 'Mud01_NormalDX.png'))
        Image.new('L', (64, 32), 77).save(os.path.join(src, 'Mud01_Roughness.png'))
        out = gm.import_material(src, 'mud', os.path.join(self.dir, 'materials'), size=150, depth=4, max_size=64)
        with Image.open(os.path.join(out, 'albedo.png')) as a:
            self.assertEqual(a.mode, 'RGBA')
            self.assertEqual(a.size, (64, 32))
            self.assertEqual(a.getpixel((2, 8))[:3], (100, 80, 60))
            self.assertEqual(a.getpixel((2, 8))[3], 255)
            self.assertEqual(a.getpixel((60, 8))[3], 0)
        with Image.open(os.path.join(out, 'normal.png')) as n:
            r, g, b, al = n.getpixel((5, 5))
            self.assertEqual((r, g, b, al), (140, 255 - 90, 77, 255))   # y flipped (DirectX to OpenGL), roughness in blue
        with open(os.path.join(out, 'material.txt'), encoding='utf-8') as f:
            text = f.read()
        self.assertIn('size 150', text)
        self.assertIn('depth 4', text)

    def test_import_without_height_or_normal(self):
        src = os.path.join(self.dir, 'dl2')
        self.make(src, 'rock_diff_1k.png', 'RGB', (16, 16), (90, 90, 90))
        out = gm.import_material(src, 'rock', os.path.join(self.dir, 'materials'), max_size=8)
        with Image.open(os.path.join(out, 'albedo.png')) as a:
            self.assertEqual(a.size, (8, 8))   # the largest side limited
            self.assertEqual(a.getpixel((0, 0)), (90, 90, 90, 128))   # flat: the middle height
        with Image.open(os.path.join(out, 'normal.png')) as n:
            self.assertEqual(n.getpixel((0, 0))[:2], (128, 128))

    def test_kinds(self):
        self.assertEqual(gm.kind_of((70, 120, 40)), 'grass')
        self.assertEqual(gm.kind_of((200, 175, 120)), 'sand')
        self.assertEqual(gm.kind_of((235, 238, 240)), 'snow')
        self.assertEqual(gm.kind_of((110, 110, 112)), 'stone')
        self.assertEqual(gm.kind_of((110, 80, 55)), 'dirt')

    def test_propose(self):
        census = os.path.join(self.dir, 'census')
        os.makedirs(census)
        rows = [(900, 'aaaa-00002213', (70, 120, 40)), (500, 'bbbb-00002213', (110, 80, 55)),
                (100, 'cccc-00002213', (120, 120, 122))]
        with open(os.path.join(census, 'ground.tsv'), 'w', encoding='utf-8') as f:
            f.write('# issue 126 ground census\ndraws\tpalettes\thd\timage\ttexels\tkinds\ttbp\n')
            for draws, image, colour in rows:
                texels = image.replace('-', '-1234-') + '.png'
                Image.new('RGB', (16, 16), colour).save(os.path.join(census, texels))
                f.write(f'{draws}\t1\tno\t{image}\t{texels}\tb\t0000 00\n')
        mats = os.path.join(self.dir, 'materials')
        for name, colour in [('grass_meadow', (60, 110, 45)), ('dirt_path', (120, 90, 60)), ('rock_grey', (125, 125, 125))]:
            self.make(os.path.join(mats, name), 'albedo.png', 'RGBA', (8, 8), colour + (128,))
        lines = gm.propose(census, mats, os.path.join(self.dir, 'out'))
        self.assertEqual(lines[0].split()[:2], ['aaaa-00002213.png', 'grass_meadow'])
        self.assertEqual(lines[1].split()[:2], ['bbbb-00002213.png', 'dirt_path'])
        self.assertEqual(lines[2].split()[:2], ['cccc-00002213.png', 'rock_grey'])   # stone: no name says it: nearest colour
        self.assertTrue(os.path.isfile(os.path.join(self.dir, 'out', 'proposal.png')))
        with open(os.path.join(self.dir, 'out', 'ground_materials.txt'), encoding='utf-8') as f:
            text = f.read()
        self.assertIn('aaaa-00002213.png grass_meadow', text)


if __name__ == '__main__':
    unittest.main()
