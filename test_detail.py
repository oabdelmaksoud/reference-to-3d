"""Run outside Blender with python3 -m unittest test_detail."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
import sections
import surfaces


class DetailTests(unittest.TestCase):
    def test_outline(self):
        shape = sections.measured(Path(__file__).with_name("sleeve.csv"))
        self.assertTrue(np.allclose(shape(.75, 0), [0, -.043, 0]))
        self.assertTrue(np.allclose(shape(.5, 1), [-.048, 0, .068]))
        self.assertTrue(np.allclose(shape(0, .2), shape(1, .2)))

    def test_bad_units_or_view_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp)/"bad.csv"
            bad.write_text("z,left,right,front,back\n0,1,-1,1,2\n1,-1,1,1,2\n")
            with self.assertRaises(ValueError):
                sections.measured(bad)

    def test_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind in surfaces.KINDS:
                folder = Path(tmp)/kind
                surfaces.generate(folder, kind, 512, 11)
                with Image.open(folder/"normal.png") as im:
                    self.assertEqual(im.size, (256, 256))
                    n = np.asarray(im)/127.5-1
                    self.assertLess(abs(np.linalg.norm(n, axis=2)-1).max(), .008)
                with Image.open(folder/"orm.png") as im:
                    self.assertTrue((np.asarray(im)[:,:,2] == (255 if kind=="brushed" else 0)).all())
                with Image.open(folder/"color.jpg") as im:
                    self.assertEqual(im.size, (512, 512))
                    self.assertGreater(np.asarray(im).std(), 0)
            other = Path(tmp)/"second"
            surfaces.generate(other, "wool", 512, 11)
            for f in other.iterdir():
                self.assertEqual(f.read_bytes(), (Path(tmp)/"wool"/f.name).read_bytes())


if __name__ == "__main__":
    unittest.main()
