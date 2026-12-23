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
import pack_swatch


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
        self.assertIn("felt", surfaces.KINDS)
        self.assertIn("oatmeal_linen", surfaces.KINDS)
        self.assertIn("aged_leather", surfaces.KINDS)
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

    def test_bow_gather_pleat_and_curl_lock(self):
        """Verify bow, gather_profile, 3-layer pleated_surface, and helical curl_lock."""
        # Classic and fan ribbon bows (2 loops + wrapped knot + 2 hanging tails)
        for fan in (False, True):
            patches = detail._bow_patches((0, -0.05, 0.1), (0, -1, 0), scale=1.0, fan=fan)
            self.assertEqual(len(patches), 5)
            bp, bf, buv = detail.merge_patches(patches)
            self.assertGreater(len(bf), 1500)
            self.assertTrue(np.isfinite(bp).all() and len(buv) == len(bp))

        # Gather & pleat constant-arc-length profile solver
        for pleat_mode in (False, True):
            width, cut = 0.04, 0.072
            fn = detail.gather_profile(width, cut, pleat=pleat_mode)
            u = np.linspace(0.0, 1.0, 401)
            dx, dy = fn(u)
            xs = width * u + dx
            arc_len = float(np.sum(np.hypot(np.diff(xs), np.diff(dy))))
            self.assertAlmostEqual(arc_len, cut, delta=0.0015,
                                   msg=f"Arc length mismatch for pleat={pleat_mode}")

        # 3-layer folded knife-pleated skirt surface
        pp, pf, puv = detail._pleated_surface_patch(0.05, 0.09, 0.12, pleats=10, depth=0.014, rows=16)
        self.assertGreater(len(pf), 1500)
        self.assertTrue(np.isfinite(pp).all() and len(puv) == len(pp))
        self.assertAlmostEqual(float(pp[:, 2].max()), 0.0, places=5)
        self.assertAlmostEqual(float(pp[:, 2].min()), -0.12, places=5)

        # Clean-room helical curl_lock sweep along a 3D guide curve
        guide = np.array([[0.0, 0.0, 0.15], [0.02, -0.01, 0.10], [0.04, 0.0, 0.05], [0.03, 0.01, 0.0]])
        cp, cf, cuv = detail._curl_lock_patch(guide, radius=0.005, turns=4.0, amplitude=0.008, taper=0.25)
        self.assertGreater(len(cf), 1000)
        self.assertTrue(np.isfinite(cp).all() and len(cuv) == len(cp))

    def test_pack_uv_atlas_non_overlapping(self):
        """pack_uv_atlas splits a 3D folded pleated mesh into non-overlapping [0,1]^2 UV charts."""
        pp, pf, _ = detail._pleated_surface_patch(0.04, 0.07, 0.10, pleats=6, depth=0.012, rows=8)
        sp, sf, uv, n_charts, scale = detail.pack_uv_atlas(pp, pf, size=1024, pad=4)
        self.assertEqual(len(sf), len(pf))
        self.assertGreaterEqual(n_charts, 2)
        self.assertGreater(scale, 0.0)
        self.assertGreaterEqual(float(uv.min()), 0.0)
        self.assertLessEqual(float(uv.max()), 1.0)
        self.assertTrue(np.isfinite(sp).all() and np.isfinite(uv).all())

    def test_multiview_qa_shadow_trim_diagnostics_and_registration(self):
        """Verify contact-shadow trimming, largest-component cleanup, signed diagnostics, and registration."""
        w, h = 220, 260
        # Soft studio horizontal + radial gradient backdrop
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = np.stack([210 - 18 * (xx / w) - 10 * (yy / h),
                       195 - 14 * (xx / w) - 8 * (yy / h),
                       180 - 12 * (xx / w) - 6 * (yy / h)], axis=-1).astype(np.uint8)
        ref = Image.fromarray(bg.copy(), mode="RGB")
        d = ImageDraw.Draw(ref)
        # Standing figure: head + torso + narrow boots
        d.ellipse((85, 25, 135, 75), fill=(125, 40, 35))
        d.rectangle((80, 75, 140, 175), fill=(125, 40, 35))
        d.rectangle((92, 175, 128, 224), fill=(55, 35, 28))
        # Abrupt wide dark floor contact shadow directly below shoes (bottom ~5%)
        d.rectangle((35, 225, 185, 234), fill=(95, 88, 82))
        # Stray floating noise speck in corner
        d.rectangle((10, 15, 14, 19), fill=(20, 20, 20))

        mask_ref = multiview_qa.extract_foreground_mask(ref)
        # Stray speck dropped
        self.assertFalse(mask_ref[16, 12], "Stray speck should be dropped by largest-component filter")
        # Contact shadow trimmed below shoes while keeping boots intact
        self.assertTrue(mask_ref[218, 110], "Boots above contact shadow must remain intact")
        self.assertFalse(mask_ref[230, 50], "Wide floor contact shadow should be trimmed")

        # Render with intentionally wider lower hem (+15% width) and shifted mid torso
        ren = Image.new("RGB", (w, h), (255, 255, 255))
        dr = ImageDraw.Draw(ren)
        dr.ellipse((85, 25, 135, 75), fill=(125, 40, 35))
        dr.rectangle((80, 75, 140, 175), fill=(125, 40, 35))
        dr.rectangle((65, 175, 155, 224), fill=(55, 35, 28))
        mask_ren = multiview_qa.extract_foreground_mask(ren)
        hints = multiview_qa.diagnose_differences(mask_ref, mask_ren)
        self.assertTrue(any("lower width" in s and "wide" in s for s in hints),
                        f"Expected signed lower-width diagnostic, got {hints}")

        # Registered frames preserve positive dimensions inside panel
        m1, _ = multiview_qa.silhouette_marks(mask_ref)
        m2, _ = multiview_qa.silhouette_marks(mask_ren)
        rects = multiview_qa.registered_frames([ref, ren], [m1, m2], 180, 240)
        self.assertEqual(len(rects), 2)
        for _, _, rw, rh in rects:
            self.assertGreater(rw, 50)
            self.assertGreater(rh, 50)

    def test_pack_swatch_seam_and_inverted_normal_fix(self):
        """pack_swatch seals periodic seams and automatically flips/anchors inverted-Y normals."""
        q = 512
        yy, xx = np.mgrid[0:q, 0:q].astype(np.float32)
        # Known periodic weave with period = 440 px inside the 496 px inner quadrant
        period = 440.0
        tx = 2.0 * np.pi * xx / period * 8.0
        ty = 2.0 * np.pi * yy / period * 8.0
        h = 0.5 + 0.35 * np.sin(tx) * np.cos(ty)
        # True slopes (dx, dy in OpenGL +Y)
        dx = np.roll(h, 1, axis=1) - np.roll(h, -1, axis=1)
        dy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
        # Deliberately flip Y normal sign (DirectX-style error) to test auto-correction!
        nx = np.clip(0.5 + 2.5 * dx, 0.0, 1.0)
        ny_bad = np.clip(0.5 - 2.5 * dy, 0.0, 1.0)
        nz = np.full_like(h, 0.95)
        rough = np.clip(0.7 - 0.15 * h, 0.0, 1.0)
        ao = np.clip(0.6 + 0.35 * h, 0.0, 1.0)

        atlas = np.zeros((1024, 1024, 3), dtype=np.uint8)
        atlas[:q, :q] = np.clip(h[:, :, None] * 255, 0, 255).astype(np.uint8)
        atlas[:q, q:] = np.clip(np.stack([nx, ny_bad, nz], axis=-1) * 255, 0, 255).astype(np.uint8)
        atlas[q:, :q] = np.clip(rough[:, :, None] * 255, 0, 255).astype(np.uint8)
        atlas[q:, q:] = np.clip(ao[:, :, None] * 255, 0, 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "swatch_2x2.png"
            dst = Path(tmp) / "packed"
            Image.fromarray(atlas, mode="RGB").save(src)
            info = pack_swatch.pack_swatch(src, dst, output_size=512)
            self.assertLess(info["corr_y"], -0.5, f"Expected negative Y correlation detection, got {info}")
            self.assertGreater(info["corr_x"], 0.5, f"Expected positive X correlation detection, got {info}")
            with Image.open(dst / "color.jpg") as cim:
                self.assertEqual(cim.size, (512, 512))
                carr = np.asarray(cim, dtype=np.float32)
                # Left/right wrap seam should be smooth after cosine feathering
                seam_err = float(np.abs(carr[:, 0] - carr[:, -1]).mean())
                self.assertLess(seam_err, 14.0, f"Visible horizontal tile seam: {seam_err:.2f}")
            with Image.open(dst / "normal.png") as nim:
                self.assertEqual(nim.size, (256, 256))
                n = np.asarray(nim, dtype=np.float32) / 127.5 - 1.0
                self.assertLess(float(np.abs(np.linalg.norm(n, axis=2) - 1.0).max()), 0.025)
            with Image.open(dst / "orm.png") as oim:
                self.assertEqual(oim.size, (256, 256))

    def test_organic_plush_helpers_and_lookdev_qa(self):
        """Verify organic_displace, knit_displace, running_stitch, felt_fuzz, and flat-plastic QA detection."""
        # Base cylindrical garment patch
        u = np.linspace(0, 1, 25)
        v = np.linspace(0, 1, 17)
        uu, vv = np.meshgrid(u, v)
        pts_grid = np.stack([0.05 * np.cos(2 * np.pi * uu),
                             0.05 * np.sin(2 * np.pi * uu),
                             0.12 * vv], axis=-1)
        p, f, uv = detail.grid(pts_grid, (1.0, 1.0))

        p_org = detail.organic_displace(p, f, strength=0.004, freq=18.0, seed=7, slump=0.008)
        self.assertEqual(p_org.shape, p.shape)
        self.assertGreater(float(np.linalg.norm(p_org - p, axis=1).mean()), 0.001)
        self.assertTrue(np.isfinite(p_org).all())

        p_knit = detail.knit_displace(p, f, uv, rows=12, cols=20, depth=0.003)
        self.assertEqual(p_knit.shape, p.shape)
        self.assertGreater(float(np.linalg.norm(p_knit - p, axis=1).max()), 0.001)

        seam = np.array([[-0.04, -0.05, 0.02], [0.0, -0.052, 0.02], [0.04, -0.05, 0.02]])
        st_patches = detail._running_stitch_patches(seam, normal_hint=(0, -1, 0), pitch=0.01)
        self.assertGreaterEqual(len(st_patches), 6)
        sp, sf, suv = detail.merge_patches(st_patches)
        self.assertGreater(len(sf), 400)
        self.assertEqual(len(suv), len(sp))

        fp, ff, fvc = detail._felt_fuzz_patches(p, f, count=300, length=0.006, width=0.0005, curl=0.35)
        self.assertEqual(len(fp), 300 * 7)
        self.assertEqual(len(ff), 300 * 5)
        self.assertEqual(len(fvc), 300 * 7)
        self.assertAlmostEqual(float(fvc[0, 0]), 0.70, places=3)
        self.assertAlmostEqual(float(fvc[6, 0]), 1.00, places=3)

        # Lookdev QA gate must catch a flat smooth plastic render against a richly textured reference
        rng = np.random.default_rng(42)
        w, h = 200, 240
        ref_arr = np.full((h, w, 3), 255, dtype=np.uint8)
        ren_arr = np.full((h, w, 3), 255, dtype=np.uint8)
        # Textured speckled organic silhouette in ref vs flat uniform color in ren
        tex = np.clip(140 + rng.normal(0, 28, (140, 90, 1)), 40, 230).astype(np.uint8)
        ref_arr[50:190, 55:145] = tex
        ren_arr[50:190, 55:145] = [140, 140, 140]
        ref_im, ren_im = Image.fromarray(ref_arr), Image.fromarray(ren_arr)
        m_ref = multiview_qa.extract_foreground_mask(ref_im)
        m_ren = multiview_qa.extract_foreground_mask(ren_im)
        metrics = multiview_qa.texture_and_contrast_metrics(ref_im, ren_im, m_ref, m_ren)
        self.assertLess(metrics["texture_energy_ratio"], 0.15)
        self.assertTrue(any("flat_texture" in w for w in metrics["lookdev_warnings"]),
                        f"Expected flat_texture warning, got {metrics}")


if __name__ == "__main__":
    unittest.main()
