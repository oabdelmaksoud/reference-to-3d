"""Run outside Blender with python3 -m unittest -v test_detail."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import sections
import surfaces
import multiview_qa


def _srgb_to_linear_ref(x):
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


class DetailTests(unittest.TestCase):
    def test_outline(self):
        shape = sections.measured(Path(__file__).with_name("sleeve.csv"))
        self.assertTrue(np.allclose(shape(.75, 0), [0, -.043, 0]))
        self.assertTrue(np.allclose(shape(.5, 1), [-.048, 0, .068]))
        self.assertTrue(np.allclose(shape(0, .2), shape(1, .2)))

    def test_bad_units_or_view_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv"
            bad.write_text("z,left,right,front,back\n0,1,-1,1,2\n1,-1,1,1,2\n")
            with self.assertRaises(ValueError):
                sections.measured(bad)

    def test_maps_all_kinds_and_determinism(self):
        self.assertIn("burlap", surfaces.KINDS)
        self.assertIn("organza", surfaces.KINDS)
        with tempfile.TemporaryDirectory() as tmp:
            for kind in surfaces.KINDS:
                folder = Path(tmp) / kind
                surfaces.generate(folder, kind, 512, 11)
                with Image.open(folder / "normal.png") as im:
                    self.assertEqual(im.size, (256, 256))
                    n = np.asarray(im) / 127.5 - 1
                    self.assertLess(abs(np.linalg.norm(n, axis=2) - 1).max(), .012)
                with Image.open(folder / "orm.png") as im:
                    orm = np.asarray(im)
                    self.assertTrue((orm[:, :, 2] == (255 if kind == "brushed" else 0)).all())
                with Image.open(folder / "color.jpg") as im:
                    self.assertEqual(im.size, (512, 512))
                    self.assertGreater(np.asarray(im).std(), 0)
                if kind == "organza":
                    self.assertTrue((folder / "alpha.png").exists())
                    with Image.open(folder / "alpha.png") as aim:
                        self.assertEqual(aim.mode, "RGBA")
                        a = np.asarray(aim)[:, :, 3]
                        self.assertGreater(a.min(), 120)
                        self.assertLess(a.min(), 180)
                        self.assertGreater(a.max(), 230)
            other = Path(tmp) / "second"
            surfaces.generate(other, "wool", 512, 11)
            for f in other.iterdir():
                self.assertEqual(f.read_bytes(), (Path(tmp) / "wool" / f.name).read_bytes())

    def test_wool_groove_height_and_valley_ao(self):
        """Darkened wool ply grooves must recess inward (h < 0) and darken AO (not peaks!)."""
        u, v = np.meshgrid(np.linspace(0, 1, 256, endpoint=False, dtype=np.float32),
                           np.linspace(0, 1, 256, endpoint=False, dtype=np.float32))
        h, albedo, _, _ = surfaces.field("wool", u, v, seed=1803)
        # Positive correlation between height and albedo: bright crowns are high, dark grooves are low.
        corr = float(np.corrcoef(h.ravel(), albedo.ravel())[0, 1])
        self.assertGreater(corr, 0.70, f"Expected positive height/albedo correlation for wool, got {corr}")

        # Verify generated ORM AO channel darkens recessed crevices (low height) more than peaks.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "wool"
            surfaces.generate(folder, "wool", 512, 1803)
            with Image.open(folder / "orm.png") as im:
                ao = np.asarray(im)[:, :, 0].astype(np.float32) / 255.0
            # Re-evaluate height on the 256x256 ORM grid
            x = np.arange(256, dtype=np.float32)[None, :] / 256.0
            y = np.arange(256, dtype=np.float32)[:, None] / 256.0
            h_grid, _, _, _ = surfaces.field("wool", x, y, seed=1803)
            ao_peaks = float(ao[h_grid > 0.15].mean())
            ao_valleys = float(ao[h_grid < -0.25].mean())
            self.assertGreater(ao_peaks - ao_valleys, 0.12,
                               f"AO should darken valleys ({ao_valleys:.3f}) vs peaks ({ao_peaks:.3f})")

    def test_resolution_invariant_normals(self):
        """Normal tilt magnitude must stay consistent across 512 vs 1024 tile resolutions."""
        with tempfile.TemporaryDirectory() as tmp:
            f512 = Path(tmp) / "b512"
            f1024 = Path(tmp) / "b1024"
            surfaces.generate(f512, "burlap", 512, 77)
            surfaces.generate(f1024, "burlap", 1024, 77)
            with Image.open(f512 / "normal.png") as i1, Image.open(f1024 / "normal.png") as i2:
                n1 = np.asarray(i1, dtype=np.float32) / 127.5 - 1.0
                n2 = np.asarray(i2, dtype=np.float32) / 127.5 - 1.0
            tilt1 = float(np.hypot(n1[:, :, 0], n1[:, :, 1]).mean())
            tilt2 = float(np.hypot(n2[:, :, 0], n2[:, :, 1]).mean())
            ratio = tilt2 / max(tilt1, 1e-6)
            self.assertGreater(ratio, 0.78, f"Normals flattened at higher res: ratio={ratio:.3f}")
            self.assertLess(ratio, 1.30, f"Normals exploded at higher res: ratio={ratio:.3f}")

    def test_multiview_qa_vignette_and_white(self):
        """multiview_qa.py must accurately score identical silhouettes on vignetted vs white backgrounds."""
        # Create a synthetic vignetted parchment reference + matching white-background render.
        h, w = 240, 200
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn, yn = (xx / w) * 2 - 1, (yy / h) * 2 - 1
        vig = np.clip(1.0 - 0.22 * (xn * xn + yn * yn), 0.65, 1.0)
        bg = np.stack([205 * vig, 165 * vig, 120 * vig], axis=-1).astype(np.uint8)
        ref = Image.fromarray(bg, mode="RGB")
        ren = Image.new("RGB", (w, h), (255, 255, 255))
        for im, col in [(ref, (140, 32, 28)), (ren, (142, 34, 30))]:
            d = ImageDraw.Draw(im)
            d.ellipse((65, 30, 135, 100), fill=col)
            d.polygon([(70, 100), (130, 100), (145, 210), (55, 210)], fill=col)
        iou, cdelta, diff = multiview_qa.compare_pair(ref, ren)
        self.assertGreater(iou, 0.96, f"Expected near-perfect IoU, got {iou:.4f}")
        self.assertLess(cdelta, 10.0)
        self.assertEqual(diff.size, (256, 256))

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ref.save(t / "ref0.png")
            ren.save(t / "ren0.png")
            summary = multiview_qa.audit_views([("v0", t / "ref0.png", t / "ren0.png")],
                                               t / "sheet.png", t / "qa.json")
            self.assertGreater(summary["mean_iou"], 0.96)
            self.assertTrue((t / "sheet.png").exists())
            self.assertTrue((t / "qa.json").exists())

    def test_iec_srgb_reference(self):
        """Verify exact IEC 61966-2-1 dark-tone transfer differs from naive **2.2."""
        v = 10 / 255.0
        self.assertAlmostEqual(_srgb_to_linear_ref(v), v / 12.92, places=7)
        self.assertNotAlmostEqual(_srgb_to_linear_ref(v), v ** 2.2, places=4)


if __name__ == "__main__":
    unittest.main()
