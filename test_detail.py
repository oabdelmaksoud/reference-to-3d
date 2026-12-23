"""Run outside Blender with python3 -m unittest -v test_detail."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import detail
import sections
import surfaces
import multiview_qa


class DetailTests(unittest.TestCase):
    def test_outline_multiview_csv(self):
        shape = sections.measured(Path(__file__).with_name("sleeve.csv"))
        self.assertTrue(np.allclose(shape(.75, 0), [0, -.043, 0]))
        self.assertTrue(np.allclose(shape(.5, 1), [-.048, 0, .068]))
        self.assertTrue(np.allclose(shape(0, .2), shape(1, .2)))

    def test_outline_single_view_csv(self):
        """Single-view (z,left,right) CSV infers symmetric depth via depth_ratio."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "front_only.csv"
            csv_p.write_text("z,left,right\n0.0,-0.05,0.05\n0.1,-0.03,0.03\n")
            shape = sections.measured_single_view(csv_p, depth_ratio=0.8, front_offset=0.01)
            # At z=0, width=0.10 -> depth=0.08 -> front=0.01-0.04=-0.03, back=0.01+0.04=0.05
            self.assertTrue(np.allclose(shape(.0, 0), [0.05, 0.01, 0.0]))
            self.assertTrue(np.allclose(shape(.75, 0), [0.0, -0.03, 0.0]))
            self.assertTrue(np.allclose(shape(.25, 0), [0.0, 0.05, 0.0]))
            self.assertTrue(np.allclose(shape(.5, 1), [-0.03, 0.01, 0.1]))

    def test_bad_units_or_view_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv"
            bad.write_text("z,left,right,front,back\n0,1,-1,1,2\n1,-1,1,1,2\n")
            with self.assertRaises(ValueError):
                sections.measured(bad)
            with self.assertRaises(ValueError):
                sections.measured(Path(__file__).with_name("sleeve.csv"), depth_ratio=0.0)

    def test_detail_srgb_and_hex_conversion(self):
        """Test production detail.srgb_to_linear and hex_to_linear_rgba directly."""
        v = 10 / 255.0
        self.assertAlmostEqual(detail.srgb_to_linear(v), v / 12.92, places=9)
        self.assertNotAlmostEqual(detail.srgb_to_linear(v), v ** 2.2, places=4)
        rgba = detail.hex_to_linear_rgba("ff8000", alpha=0.75)
        self.assertAlmostEqual(rgba[0], 1.0, places=6)
        self.assertAlmostEqual(rgba[1], detail.srgb_to_linear(128 / 255.0), places=6)
        self.assertAlmostEqual(rgba[2], 0.0, places=6)
        self.assertAlmostEqual(rgba[3], 0.75, places=6)

    def test_detail_capped_sweep_and_hardware_patches(self):
        """Verify capped sweep normals and watertight procedural gear/chain/lathe/pin geometry."""
        p, f, uv = detail.sweep([[0, 0, 0], [0, 0, 0.1]], 0.01, sides=12, cap=True)
        self.assertEqual(len(p), 2 * 13 + 2)
        self.assertEqual(len(f), 12 * 2 + 24)
        self.assertEqual(len(uv), len(p))
        # Verify start cap normals point along -Z and end cap normals point along +Z.
        start_cap = f[-24:-12]
        end_cap = f[-12:]
        n_start = np.cross(p[start_cap[:, 1]] - p[start_cap[:, 0]],
                           p[start_cap[:, 2]] - p[start_cap[:, 0]])
        n_end = np.cross(p[end_cap[:, 1]] - p[end_cap[:, 0]],
                         p[end_cap[:, 2]] - p[end_cap[:, 0]])
        self.assertTrue((n_start[:, 2] < 0).all(), "Start cap must face -tangent")
        self.assertTrue((n_end[:, 2] > 0).all(), "End cap must face +tangent")

        # Exercise all v2 mechanical patch builders outside Blender.
        gp, gf, guv = detail.merge_patches(detail._gear_patches((0, 0, 0), (0, -1, 0), 0.025, teeth=14, spokes=6))
        self.assertGreater(len(gf), 1000)
        self.assertTrue(np.isfinite(gp).all() and len(guv) == len(gp))

        cp, cf, _ = detail.merge_patches(detail._chain_patches((0, 0, 0.1), (0, 0, 0.0), links=10))
        self.assertGreater(len(cf), 2000)
        self.assertAlmostEqual(float(cp[:, 2].max()), 0.1, delta=0.012)
        self.assertAlmostEqual(float(cp[:, 2].min()), 0.0, delta=0.012)

        lp, lf, _ = detail._lathe_patch((0, 0, 0), (0, 0, 1), [(0.005, 0.0), (0.01, 0.02), (0.002, 0.04)])
        self.assertGreater(len(lf), 100)
        self.assertAlmostEqual(float(lp[:, 2].max()), 0.04, places=5)

        sp_list, hp_list = detail._pin_patches((0, 0, 0), (0, 0, 1), length=0.045)
        sp, sf, _ = detail.merge_patches(sp_list)
        hp, hf, _ = detail.merge_patches(hp_list)
        self.assertGreater(len(sf), 40)
        self.assertGreater(len(hf), 400)
        self.assertAlmostEqual(float(hp[:, 2].mean()), 0.045, places=3)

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
        corr = float(np.corrcoef(h.ravel(), albedo.ravel())[0, 1])
        self.assertGreater(corr, 0.70, f"Expected positive height/albedo correlation for wool, got {corr}")

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "wool"
            surfaces.generate(folder, "wool", 512, 1803)
            with Image.open(folder / "orm.png") as im:
                ao = np.asarray(im)[:, :, 0].astype(np.float32) / 255.0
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

    def _make_sample_pair(self, w=200, h=240):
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
        return ref, ren

    def test_multiview_qa_single_view_and_cli(self):
        """multiview_qa.py must score a single reference image directly via CLI."""
        ref, ren = self._make_sample_pair()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ref_p = t / "photo.jpg"
            out_dir = t / "out"
            out_dir.mkdir()
            ref.save(ref_p, quality=95)
            ren.save(out_dir / "matched.png")
            sheet_p = t / "audit_1view.png"
            rep_p = t / "qa.json"
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("multiview_qa.py")),
                 str(ref_p), str(out_dir), str(sheet_p),
                 "--minimum", "0.90", "--report", str(rep_p)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('"mode": "single_view"', proc.stdout)
            self.assertTrue(sheet_p.exists() and rep_p.exists())

    def test_multiview_qa_sheet_autocrop_cli(self):
        """multiview_qa.py --sheet must auto-crop a 2x2 sheet and score against renders."""
        ref, ren = self._make_sample_pair(200, 240)
        sheet_img = Image.new("RGB", (400, 480))
        for r in range(2):
            for c in range(2):
                sheet_img.paste(ref, (c * 200, r * 240))
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            sheet_in = t / "turnaround.png"
            sheet_img.save(sheet_in)
            ren_dir = t / "renders"
            ren_dir.mkdir()
            for i in range(4):
                ren.save(ren_dir / f"v{i}.png")
            out_png = t / "audit_sheet.png"
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("multiview_qa.py")),
                 "--sheet", str(sheet_in), "--grid", "2x2",
                 str(ren_dir), str(out_png), "--minimum", "0.90"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('"mode": "multi_view"', proc.stdout)
            self.assertIn('"view_count": 4', proc.stdout)
            self.assertTrue(out_png.exists())

    def test_multiview_qa_transparent_rgba_cutout(self):
        """RGBA reference cutouts must extract silhouette from alpha even over noisy RGB background."""
        w, h = 200, 240
        rng = np.random.default_rng(99)
        noisy = rng.integers(0, 255, (h, w, 4), dtype=np.uint8)
        noisy[:, :, 3] = 0
        ref = Image.fromarray(noisy, mode="RGBA")
        ren = Image.new("RGB", (w, h), (255, 255, 255))
        d_ref = ImageDraw.Draw(ref)
        d_ren = ImageDraw.Draw(ren)
        d_ref.ellipse((60, 40, 140, 190), fill=(160, 50, 45, 255))
        d_ren.ellipse((60, 40, 140, 190), fill=(158, 52, 47))
        iou, cdelta, _ = multiview_qa.compare_pair(ref, ren)
        self.assertGreater(iou, 0.98, f"Expected near-perfect RGBA cutout IoU, got {iou:.4f}")
        self.assertLess(cdelta, 8.0)

    def test_multiview_qa_explicit_ref_mask_cli(self):
        """Cluttered single-view photos must score accurately when --ref-mask is supplied."""
        w, h = 200, 240
        rng = np.random.default_rng(123)
        clutter = rng.integers(10, 245, (h, w, 3), dtype=np.uint8)
        ref = Image.fromarray(clutter, mode="RGB")
        mask = Image.new("L", (w, h), 0)
        ren = Image.new("RGB", (w, h), (255, 255, 255))
        ImageDraw.Draw(ref).rectangle((55, 45, 145, 195), fill=(45, 110, 145))
        ImageDraw.Draw(mask).rectangle((55, 45, 145, 195), fill=255)
        ImageDraw.Draw(ren).rectangle((55, 45, 145, 195), fill=(48, 108, 142))
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ref_p, mask_p, ren_p, out_p = t / "desk.jpg", t / "mask.png", t / "matched.png", t / "audit.png"
            ref.save(ref_p, quality=95)
            mask.save(mask_p)
            ren.save(ren_p)
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("multiview_qa.py")),
                 str(ref_p), str(ren_p), str(out_p),
                 "--ref-mask", str(mask_p), "--minimum", "0.95"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('"mode": "single_view"', proc.stdout)
            self.assertTrue(out_p.exists())


if __name__ == "__main__":
    unittest.main()
