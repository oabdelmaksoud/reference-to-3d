"""Run outside Blender with python3 -m unittest -v test_detail."""
import json
import subprocess
import sys
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import detail
import sections
import surfaces
import multiview_qa
import pack_swatch
import shader_dsl
import segment_parts
import rig_utils
import auto_rig


TAU_TEST = 2 * np.pi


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
                    self.assertTrue((orm[:, :, 2] == (255 if kind in ("brushed", "hammered", "aged_metal") else 0)).all())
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

    def test_multiview_qa_rejects_one_bad_view_among_good_ones(self):
        ref, ren = self._make_sample_pair()
        sliver = Image.new("RGB", ren.size, (255, 255, 255))
        sliver.paste(ren.crop((ren.width // 2 - 4, 0, ren.width // 2 + 4, ren.height)), (ren.width // 2 - 4, 0))
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            for folder in ("refs", "out"):
                (t / folder).mkdir()
            for i in range(8):
                ref.save(t / "refs" / f"v{i}.png")
                (sliver if i == 5 else ren).save(t / "out" / f"turnaround_{i:02d}.png")
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("multiview_qa.py")), str(t / "refs"), str(t / "out"),
                 str(t / "audit.png"), "--minimum", "0.80", "--max-color-delta", "442"],
                capture_output=True, text=True)
            self.assertGreater(json.loads(proc.stdout)["mean_iou"], 0.80)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("v5_v5", proc.stderr)

    def test_multiview_qa_rejects_wrong_colors_with_a_matching_outline(self):
        ref, ren = self._make_sample_pair()
        pixels = np.asarray(ren).copy()
        pixels[(pixels < 250).any(axis=2)] = (190, 185, 180)  # a washed-out gray subject
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ref.save(t / "ref.png")
            Image.fromarray(pixels).save(t / "gray.png")
            command = [sys.executable, str(Path(__file__).with_name("multiview_qa.py")),
                       str(t / "ref.png"), str(t / "gray.png"), str(t / "audit.png"), "--minimum", "0.90"]
            proc = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Color difference", proc.stderr)
            self.assertIn("color_shift", proc.stdout)
            subprocess.run([*command, "--max-color-delta", "400"], capture_output=True, check=True)

    def test_multiview_qa_rejects_smooth_shapes_against_a_textured_reference(self):
        rng = np.random.default_rng(7)

        def figure(textured_share):
            """A figure on white: cloth-like texture on its top share, plain shapes with seam lines below."""
            arr = np.full((360, 260, 3), 255, dtype=np.uint8)
            body = np.full((300, 160), 120.0)
            rows = int(300 * textured_share)
            body[:rows] += rng.normal(0, 22, (rows, 160))
            body[rows:, ::20] = 60
            arr[30:330, 50:210] = np.clip(body, 20, 235)[..., None]
            return Image.fromarray(arr)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            for name, share in (("ref", 1.0), ("woolly", 1.0), ("plain", 0.3)):
                figure(share).save(t / f"{name}.png")
            dark = np.asarray(Image.open(t / "woolly.png")).astype(np.float32)
            dark[(dark < 250).any(axis=2)] *= 0.3
            Image.fromarray(dark.astype(np.uint8)).save(t / "dark.png")

            def audit(reference, render, *extra):
                return subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("multiview_qa.py")), str(t / reference),
                     str(t / render), str(t / "audit.png"), "--minimum", "0.90", *extra],
                    capture_output=True, text=True)

            rejected = audit("ref.png", "plain.png")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Smooth area", rejected.stderr)
            view = json.loads(rejected.stdout)["views"][0]
            self.assertGreater(view["smooth_area_excess"], 0.3)
            self.assertTrue(any("smooth_surface" in w for w in view["warnings"]), view["warnings"])
            self.assertEqual(audit("ref.png", "woolly.png").returncode, 0)
            # A dark render of the same cloth is still cloth.
            self.assertEqual(audit("ref.png", "dark.png", "--max-color-delta", "442").returncode, 0)
            # A plain reference, such as a product shot, accepts a plain model.
            self.assertEqual(audit("plain.png", "plain.png").returncode, 0)
            self.assertEqual(audit("ref.png", "plain.png", "--max-smooth-excess", "1").returncode, 0)
            # The same cloth at another image size is still the same cloth, whichever is the reference.
            grain = np.clip(120 + rng.normal(0, 22, (200, 110)), 20, 235).astype(np.uint8)
            big = np.full((1100, 660, 3), 255, dtype=np.uint8)
            big[50:1050, 55:605] = np.kron(grain, np.ones((5, 5), dtype=np.uint8))[..., None]
            Image.fromarray(big).save(t / "big.png")
            Image.fromarray(big).resize((330, 550), Image.LANCZOS).save(t / "half.png")
            Image.fromarray(big).resize((132, 220), Image.LANCZOS).save(t / "small.png")
            for reference, render in (("big.png", "half.png"), ("half.png", "big.png")):
                result = audit(reference, render)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIsNotNone(json.loads(result.stdout)["views"][0]["smooth_area_excess"])
            # Too small to judge: reported as not measured, never as a pass or a failure.
            for reference, render in (("big.png", "small.png"), ("small.png", "big.png"), ("small.png", "plain.png")):
                result = audit(reference, render, "--minimum", "0")
                view = json.loads(result.stdout)["views"][0]
                self.assertIsNone(view["smooth_area_excess"])
                self.assertTrue(any("smooth_not_measured" in w for w in view["warnings"]), view["warnings"])
                self.assertNotIn("Smooth area", result.stderr)

    def test_weave_relief_wear_colors_and_yarn_break_up_a_plain_surface(self):
        u, v = np.meshgrid(np.linspace(0, 1, 161), np.linspace(0, 1, 81))
        flat = np.stack((0.2 * u, 0.1 * v, np.zeros_like(u)), -1)
        p, f, uv = detail.grid(flat)

        woven = detail.weave_displace(p, f, uv, cols=20, rows=10, depth=0.002)
        self.assertEqual(woven.shape, p.shape)
        np.testing.assert_allclose(woven[:, :2], p[:, :2], atol=1e-7)  # moves along the normal only
        height = woven[:, 2].reshape(81, 161)
        self.assertGreater(height.max() - height.min(), 0.0015)
        self.assertLessEqual(np.abs(height).max(), 0.002 + 1e-6)
        # Neighbouring cells show the warp and the weft on top in turn: the ridge along v, then along u.
        for cell in range(6):
            x = 4 + 8 * cell
            across_u = height[4, x] - height[4, x + 3]
            across_v = height[4, x] - height[7, x]
            self.assertGreater(across_u if cell % 2 == 0 else across_v, across_v if cell % 2 == 0 else across_u)

        knitted = detail.stitch_displace(p, f, uv, cols=10, rows=10, depth=0.002)
        rows = knitted[:, 2].reshape(81, 161)
        self.assertLessEqual(np.abs(rows).max(), 0.002 + 1e-6)
        np.testing.assert_allclose(rows[:, :80], rows[:, 80:160], atol=1e-6)  # columns repeat
        np.testing.assert_allclose(rows[:, 1:8], rows[:, 15:8:-1], atol=1e-6)  # each V is symmetric
        self.assertGreater(abs(int(rows[:8, 3].argmax()) - int(rows[:8, 6].argmax())), 0)  # its legs slant

        colors = detail.wear_colors(woven, f, seed=3, cavity=0.4, mottle=0.2)
        self.assertEqual(colors.shape, (len(p), 4))
        self.assertTrue(np.isfinite(colors).all())
        self.assertGreaterEqual(colors[:, :3].min(), 0.0)
        self.assertLessEqual(colors[:, :3].max(), 1.0)
        np.testing.assert_allclose(colors[:, 3], 1.0)
        shade = colors[:, 0]
        inner = np.zeros((81, 161), dtype=bool)
        inner[2:-2, 2:-2] = True
        high = (woven[:, 2] > 0.0008) & inner.ravel()
        low = (woven[:, 2] < -0.0008) & inner.ravel()
        self.assertGreater(shade[high].mean(), shade[low].mean() + 0.05)  # valleys are darker than ridges
        np.testing.assert_allclose(detail.wear_colors(woven, f, seed=3), detail.wear_colors(woven, f, seed=3))
        plain = detail.wear_colors(p, f, seed=3, cavity=0.4, mottle=0.0)
        self.assertLess(np.ptp(plain[inner.ravel(), 0]), 1e-6)  # a flat sheet has no valleys

        path = np.stack((np.linspace(0, 0.1, 60), np.zeros(60), np.zeros(60)), -1)
        yp, yf, yuv = detail.yarn(path, 0.003, plies=3, turns=6, sides=18)
        self.assertEqual(len(yuv), len(yp))
        self.assertTrue(yf.min() >= 0 and yf.max() < len(yp))
        radius = np.hypot(yp[:, 1], yp[:, 2])[: 60 * 19].reshape(60, 19)
        self.assertLess(radius.max(), 0.003 * 1.001)
        self.assertGreater(np.ptp(radius[30]), 0.0005)  # plies make grooves around the strand
        lobes = np.argmax(radius[:, :-1], axis=1)
        self.assertGreater(len(set(lobes.tolist())), 4)  # and the grooves wind along it
        with self.assertRaises(ValueError):
            detail.yarn(path, 0.003, plies=1)

    def test_soft_finish_sizes_relief_in_metres_whatever_the_uv_scale(self):
        def sheet(repeat):
            u, v = np.meshgrid(np.linspace(0, 1, 241), np.linspace(0, 1, 121))
            return detail.grid(np.stack((0.12 * u, 0.06 * v, np.zeros_like(u)), -1), repeat)

        for repeat in ((1, 1), (3, 1.6)):
            p, f, uv = sheet(repeat)
            finished, colors, report = detail.finish_points(p, f, uv, "burlap", seed=5)
            self.assertEqual(finished.shape, p.shape)
            self.assertEqual(colors.shape, (len(p), 4))
            pitch = detail.SOFT_FINISHES["burlap"]["pitch"]
            self.assertAlmostEqual(report["thread_pitch_m"], pitch)
            # 0.12 m by 0.06 m of burlap carries the same number of threads whatever the UV repeat.
            for size, cells, times in zip((0.12, 0.06), report["threads_per_uv"], repeat):
                self.assertLess(abs(cells * times - size / pitch), 0.5 * times + 1e-6)

        p, f, uv = sheet((1, 1))
        _, _, doubled = detail.finish_points(p * 2.0, f, uv, "burlap", seed=5, scale=2.0)
        self.assertAlmostEqual(doubled["thread_pitch_m"], 2.0 * detail.SOFT_FINISHES["burlap"]["pitch"])
        for kind in detail.SOFT_FINISHES:
            finished, colors, report = detail.finish_points(p, f, uv, kind, seed=5)
            self.assertTrue(np.isfinite(finished).all() and np.isfinite(colors).all(), kind)
            self.assertGreater(np.abs(finished - p).max(), 1e-5, kind)
            self.assertGreater(np.ptp(colors[:, 0]), 0.05, kind)
        with self.assertRaisesRegex(ValueError, "mm apart"):
            u, v = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 7))
            detail.finish_points(*detail.grid(np.stack((0.12 * u, 0.06 * v, np.zeros_like(u)), -1)), "burlap")
        with self.assertRaisesRegex(ValueError, "Unknown finish"):
            detail.finish_points(p, f, uv, "chainmail")

    def _painted_ball_views(self, turn):
        """Eight orthographic views of a ball: blotchy red all round, with a green patch on its +X side."""
        import reference_paint
        size, r = 200, 80
        y, x = np.mgrid[0:size, 0:size]
        right, up = (x - 100) / r, (100 - y) / r
        inside = right ** 2 + up ** 2 < 1
        toward = np.sqrt(np.clip(1 - right ** 2 - up ** 2, 0, 1))
        views = []
        for k in range(8):
            across, out = reference_paint.view_axes(turn * k * 45.0)
            world = right[..., None] * across + toward[..., None] * out + up[..., None] * np.array([0, 0, 1.0])
            img = np.full((size, size, 3), 0.95)
            red = np.array([0.6, 0.12, 0.10]) * (1 + 0.3 * np.sign(np.sin(9 * world[..., 2])))[..., None]
            img[inside] = red[inside]
            img[inside & (world[..., 0] > 0.9)] = (0.1, 0.5, 0.2)
            views.append(img)
        return views

    def test_reference_paint_puts_the_picture_on_the_right_side_of_the_model(self):
        import reference_paint
        rng = np.random.default_rng(2)
        ball = rng.normal(size=(6000, 3))
        ball /= np.linalg.norm(ball, axis=1, keepdims=True)
        on_patch = ball[:, 0] > 0.9
        red = reference_paint.Part("ball", ball, ball, (0.6, 0.12, 0.10))
        patch = reference_paint.Part("patch", ball[on_patch], ball[on_patch], (0.1, 0.5, 0.2))
        for turn in (1, -1):  # sheets turn either way; the painter has to find out
            views = self._painted_ball_views(turn)
            result = reference_paint.paint_parts([red, patch], views, occluder=ball)
            self.assertEqual(result.turn, turn)
            colors = result.colors["ball"]
            self.assertTrue(np.isfinite(colors).all())
            bright = np.sin(9 * ball[:, 2]) > 0.4
            dull = np.sin(9 * ball[:, 2]) < -0.4
            self.assertGreater(colors[bright, 0].mean(), 1.4 * colors[dull, 0].mean())  # its blotches arrive
            # The green patch is no red cloth: it belongs to the other part, so it is filled in, not copied.
            self.assertLess((colors[:, 1] > colors[:, 0]).mean(), 0.01)
            self.assertGreater(result.coverage["ball"], 0.6)
            self.assertGreater(result.colors["patch"][:, 1].min(), result.colors["patch"][:, 0].max())
            # One color all round looks the same either way, so there is nothing to tell the turn by.
            with self.assertRaisesRegex(ValueError, "which way the views turn"):
                reference_paint.paint_parts([red], views, occluder=ball)
            self.assertEqual(reference_paint.paint_parts([red], views, occluder=ball, turn=turn).turn, turn)

    def test_reference_paint_ignores_what_another_part_hides(self):
        import reference_paint
        u, v = np.meshgrid(np.linspace(-1, 1, 80), np.linspace(-1, 1, 80))
        front = np.stack((u, np.full_like(u, -0.2), v), -1).reshape(-1, 3)
        back = front + [0, 0.4, 0]
        normals = np.tile([0.0, -1.0, 0.0], (len(front), 1))
        image = np.full((120, 120, 3), 0.95)
        image[10:110, 10:110] = (0.5, 0.2, 0.2)
        parts = [reference_paint.Part("front", front, normals, (0.5, 0.2, 0.2)),
                 reference_paint.Part("back", back, normals, (0.5, 0.2, 0.2))]
        result = reference_paint.paint_parts(parts, [image], occluder=np.vstack((front, back)))
        self.assertGreater(result.coverage["front"], 0.9)
        self.assertLess(result.coverage["back"], 0.1)
        np.testing.assert_allclose(result.colors["back"].mean(0), reference_paint.srgb_to_linear((0.5, 0.2, 0.2)), atol=0.02)

    def test_reference_paint_uses_a_part_that_has_the_color_of_the_backdrop(self):
        import reference_paint
        ball = np.random.default_rng(3).normal(size=(9000, 3))
        ball /= np.linalg.norm(ball, axis=1, keepdims=True)
        y, x = np.mgrid[0:240, 0:240]
        across, up = (x - 119.5) / 100, (119.5 - y) / 100
        image = np.full((240, 240, 3), (0.76, 0.62, 0.44))
        inside = across ** 2 + up ** 2 < 1
        image[inside] = (0.45, 0.16, 0.08)
        # The lower part is open to the backdrop and nearly its color: no outline closes around it.
        image[inside & (up < -0.2)] = (0.80, 0.68, 0.52)
        image[inside & (up < -0.9)] = (0.45, 0.16, 0.08)
        low = ball[:, 2] < -0.25
        cream = reference_paint.Part("cream", ball[low], ball[low], (0.80, 0.68, 0.52))
        result = reference_paint.paint_parts([cream], [image], occluder=ball)
        facing = ball[low, 1] < -0.4
        self.assertGreater(facing.mean() * 0.8, 0.1)
        self.assertGreater(result.coverage["cream"], 0.7 * facing.mean())

    def test_metal_hats_and_tails_keep_their_shape_when_rigged(self):
        import stiff_parts
        bones = ("hips", "head", "ear_L", "thigh_L", "tail")
        heads = np.array([[0, 0, .4], [0, 0, .7], [.1, 0, .9], [.1, 0, .4], [0, .1, .4]])
        tails = np.array([[0, 0, .7], [0, 0, 1], [.1, 0, 1], [.1, 0, 0], [0, .15, .2]])
        rng = np.random.default_rng(1)

        def part(name, low, high, weights, **kind):
            points = rng.uniform(low, high, (400, 3))
            return stiff_parts.RigPart(name, points, np.tile(np.asarray(weights, float), (400, 1)), **kind)

        bent = rng.dirichlet(np.ones(5), 400)
        coat = part("Coat", (-.2, -.1, .3), (.2, .1, .6), (.9, 0, 0, .1, 0))
        body = part("Body", (-.1, -.1, 0), (.1, .1, .3), (0, 0, 0, 1, 0))
        tool = part("Punch_Plate", (.1, -.13, .35), (.16, -.105, .45), (.2, 0, 0, .8, 0), is_metal=True)._replace(weights=bent)
        holes = part("Punch_Holes", (.11, -.131, .37), (.15, -.12, .43), (0, 0, 0, 1, 0))
        sword = part("Blade_Arm", (-.3, -.1, .2), (-.25, -.05, .7), (1, 0, 0, 0, 0), is_metal=True)._replace(weights=bent)
        hat = part("Hat_Crown", (-.1, -.1, .85), (.1, .1, 1), (0, .6, .4, 0, 0))
        badge = part("Badge", (-.02, -.12, .9), (.02, -.101, .94), (1, 0, 0, 0, 0), is_metal=True)
        toe = part("Boot_Toe_Cap", (0, -.1, 0), (.1, 0, .05), (0, 0, 0, 1, 0))
        tail = part("Tail_Tip", (-.05, .1, .1), (.05, .2, .4), (.1, 0, 0, .5, .4))
        braid = part("Ponytail", (-.05, .1, .6), (.05, .2, .9), (0, .5, .5, 0, 0))
        got = stiff_parts.settle([coat, body, tool, holes, sword, hat, badge, toe, tail, braid], bones, heads, tails)
        for name in ("Punch_Plate", "Punch_Holes"):  # one stiff piece that hangs on the coat
            np.testing.assert_allclose(got[name], np.tile([.9, 0, 0, .1, 0], (400, 1)), atol=1e-6)
        np.testing.assert_allclose(got["Hat_Crown"], np.tile([0, 1, 0, 0, 0], (400, 1)))
        np.testing.assert_allclose(got["Badge"], np.tile([0, 1, 0, 0, 0], (400, 1)))  # sits on the hat
        np.testing.assert_allclose(got["Tail_Tip"], np.tile([.1, 0, 0, 0, .9], (400, 1)), atol=1e-6)
        for name in ("Coat", "Body", "Blade_Arm", "Boot_Toe_Cap", "Ponytail"):
            self.assertNotIn(name, got)
        self.assertEqual(stiff_parts.settle([], bones, heads, tails), {})

    def test_stiff_parts_leave_limbs_hoods_and_hair_alone(self):
        import stiff_parts
        bones = ("hips", "neck", "head", "shin_L", "foot_L", "ear_L", "tail_01", "tail_02")
        heads = np.array([[0, 0, .4], [0, 0, .7], [0, 0, .75], [.1, 0, .25], [.1, 0, .05], [.1, 0, .9], [0, .1, .4], [0, .2, .3]])
        tails = np.array([[0, 0, .7], [0, 0, .75], [0, 0, 1], [.1, 0, .05], [.1, -.1, .02], [.1, 0, 1], [0, .2, .3], [0, .3, .1]])
        rng = np.random.default_rng(2)

        def part(name, low, high, bone, **kind):
            return stiff_parts.RigPart(name, rng.uniform(low, high, (300, 3)), np.tile(np.eye(8)[bones.index(bone)], (300, 1)), **kind)

        settle = lambda *parts: stiff_parts.settle(parts, bones, heads, tails)  # noqa: E731
        coat = part("Coat", (-.2, -.1, .3), (.2, .1, .7), "hips")
        boot = part("Boot_L", (.05, -.12, 0), (.15, .05, .1), "foot_L", is_metal=True)
        shin = part("Greave_L", (.05, -.05, .1), (.15, .05, .24), "shin_L", is_metal=True)
        plates = [part(f"Plate_{k}", (.3, -.02, .1 * k), (.34, .02, .1 * k + .099), "shin_L", is_metal=True) for k in range(7)]
        self.assertEqual(settle(coat, boot, shin), {})
        self.assertEqual(settle(coat, *plates), {})
        self.assertEqual(settle(coat, part("Hood", (-.2, -.1, .6), (.2, .1, 1), "neck")), {})
        self.assertEqual(settle(coat, part("Pony_Tail", (-.03, .1, .4), (.03, .15, .9), "head")), {})
        self.assertEqual(settle(coat, part("Tail_Of_Hair", (-.03, .02, .8), (.03, .06, .95), "head")), {})
        tip = settle(coat, part("Tail_Tip", (-.02, .28, .08), (.02, .32, .12), "foot_L"))["Tail_Tip"]
        np.testing.assert_allclose(tip, np.tile(np.eye(8)[7], (300, 1)))
        ear = part("Ear_L", (.08, -.02, .9), (.12, .02, 1), "ear_L")
        crown = part("Crown", (-.1, -.1, .9), (.1, .1, .97), "ear_L", is_metal=True)
        np.testing.assert_allclose(settle(coat, ear, crown)["Crown"], np.tile(np.eye(8)[2], (300, 1)))
        buckle = part("Clasp", (-.03, -.13, .4), (.03, -.1, .46), "shin_L", is_metal=True)
        inlay = part("Inlay", (-.02, -.125, .41), (.02, -.11, .45), "shin_L")
        fuzz = part("Inlay.fibers", (-.02, -.13, .41), (.02, -.11, .45), "shin_L", is_fiber=True)
        plate = part("Tool_Plate", (.1, -.13, .35), (.16, -.105, .47), "shin_L", is_metal=True)
        lever = part("Tool_Lever", (.12, -.13, .465), (.14, -.11, .58), "foot_L", is_metal=True)
        whole = settle(coat, part("Head", (-.1, -.1, .7), (.1, .1, 1), "head"), boot, plate, lever)
        np.testing.assert_allclose(whole["Tool_Plate"], whole["Tool_Lever"])
        got = settle(coat, buckle, inlay, fuzz)
        for name in ("Clasp", "Inlay", "Inlay.fibers"):
            np.testing.assert_allclose(got[name], np.tile(np.eye(8)[0], (300, 1)))

    def test_a_thin_leg_in_the_color_of_the_backdrop_still_counts_as_figure(self):
        import reference_paint
        rng = np.random.default_rng(5)
        a, z = rng.uniform(0, 2 * np.pi, 60000), rng.uniform(0, 1, 60000)
        leg = np.stack((.07 * np.cos(a), .07 * np.sin(a), z), -1)
        picture = np.full((440, 300, 3), (.75, .6, .45))
        picture[20:50, 122:178] = picture[390:420, 122:178] = (.1, .1, .3)  # only its two ends stand out
        view = reference_paint._View(picture, 0.0, leg)
        middle = view.solid[200:240, :, 0].sum(axis=1).mean()
        self.assertGreater(middle, 36)  # the leg is 56 pixels wide
        self.assertLess(middle, 56)

    def test_soft_tiles_match_their_finish_and_meet_at_the_edges(self):
        import soft_tiles
        self.assertEqual(set(soft_tiles.TILES), set(detail.SOFT_FINISHES))
        spots = np.linspace(0.003, 0.997, 211)
        for kind, tile in soft_tiles.TILES.items():
            if tile.threads:
                self.assertAlmostEqual(tile.size / tile.threads, detail.SOFT_FINISHES[kind]["pitch"])
            ends = [soft_tiles.field(kind, spots, np.full(211, v)) for v in (1e-7, 1 - 1e-7)]
            here, inside = (np.abs(a[0] - b[0]).mean() for a, b in
                            (ends, [soft_tiles.field(kind, spots, np.full(211, v)) for v in (0.31, 0.37)]))
            self.assertLess(here, 0.5 * inside, kind)  # far closer than two unrelated rows

    def test_soft_tiles_hold_detail_that_a_smaller_picture_cannot(self):
        import soft_tiles
        at = (np.arange(512) + 0.5) / 8192
        u, v = np.meshgrid(at, at)
        for kind in soft_tiles.TILES:
            shade = soft_tiles.field(kind, u, v)[1]
            halved = shade.reshape(256, 2, 256, 2).mean(axis=(1, 3)).repeat(2, 0).repeat(2, 1)
            self.assertGreater(np.abs(shade - halved).mean() * 255, 0.6, kind)  # surfaces.py tiles reach 0.3 to 0.5
            self.assertTrue(np.isfinite(shade).all() and shade.min() > 0 and shade.max() <= 1.05, kind)

    def test_soft_tile_files_are_complete(self):
        import soft_tiles
        with tempfile.TemporaryDirectory() as folder:
            about = soft_tiles.generate(Path(folder) / "knit", "knit", 512)
            sizes = {}
            for name in ("color.jpg", "orm.jpg", "normal.jpg"):
                with Image.open(Path(folder) / "knit" / name) as picture:
                    sizes[name], pixels = picture.size, np.asarray(picture, dtype=float)
            normal = pixels / 127.5 - 1
        self.assertEqual(sizes, {"color.jpg": (512, 512), "normal.jpg": (256, 256), "orm.jpg": (256, 256)})
        self.assertTrue(0.3 < about["level"] < 1)
        self.assertLess(np.abs(normal[..., :2].mean(axis=(0, 1))).max(), 0.05)  # leans no way on average
        self.assertGreater(normal[..., 2].min(), 0)
        with self.assertRaises(ValueError):
            soft_tiles.generate("unused", "granite", 512)

    def test_picture_tiles_cover_every_pixel_once(self):
        import blender_images
        for length in (1, 199, 200, 701):
            spans = blender_images.tile_spans(length, 200, 32)
            self.assertEqual([p for a, b, _, _ in spans for p in range(a, b)], list(range(length)))
            self.assertTrue(all(0 <= c <= a < b <= d <= length for a, b, c, d in spans))
        picture = np.random.default_rng(1).integers(0, 256, (37, 23, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            out = blender_images.PngRows(Path(folder) / "p.png", 23, 37)
            out.add(picture[:20])
            out.add(picture[20:])
            out.close()
            with Image.open(Path(folder) / "p.png") as written:
                np.testing.assert_array_equal(np.asarray(written), picture)

    def test_final_picture_is_framed_around_the_model(self):
        from blender_images import frame_tightly
        view, shift_x, shift_y, ratio = frame_tightly((-0.1, 0.0), (0.3, 0.8), margin=0.0)
        self.assertAlmostEqual(ratio, 2.0)
        # In Blender a shift of 1 moves the view by its longest side.
        self.assertAlmostEqual(shift_y * view - view / 2, 0.0)
        self.assertAlmostEqual(shift_y * view + view / 2, 0.8)
        self.assertAlmostEqual(shift_x * view - view / ratio / 2, -0.1)
        with self.assertRaises(ValueError):
            frame_tightly((0.0, 0.0), (0.0, 1.0))

    def test_colors_above_white_keep_their_shading(self):
        wear = np.linspace(0.3, 1.0, 500)[:, None] * np.array([1.4, 1.1, 0.8])
        fitted = detail.fit_under_white(wear)
        self.assertLessEqual(fitted.max(), 1.0)
        self.assertTrue((np.diff(fitted[:, 0]) > 0).all())        # cut off at 1, the pale end would be flat
        np.testing.assert_allclose(fitted[:100], wear[:100])      # creases stay as dark as they were
        np.testing.assert_allclose(fitted[:, 1] / fitted[:, 0], 1.1 / 1.4)
        np.testing.assert_array_equal(detail.fit_under_white(wear / 2), wear / 2)

    def test_setup_check_reads_versions_and_reports_a_missing_blender(self):
        import contextlib
        import io
        from unittest import mock
        import check_setup
        self.assertEqual(check_setup.parse_version("Blender 5.3.1\n\tbuild date: x"), (5, 3))
        self.assertIsNone(check_setup.parse_version("command not found"))
        for found, version, ready in (([], None, False), (["/x/blender"], (4, 1), False), (["/x/my blender"], (4, 5), True)):
            said = io.StringIO()
            with mock.patch.object(check_setup, "find_blender", return_value=found), \
                    mock.patch.object(check_setup, "blender_version", return_value=version), \
                    contextlib.redirect_stdout(said):
                self.assertEqual(check_setup.main() == 0, ready, said.getvalue())
            self.assertEqual("No Blender 4.2" in said.getvalue(), not ready)
        self.assertIn(check_setup.command("/x/my blender", "-b"), said.getvalue())
        self.assertEqual(check_setup.command("/x/my blender", "-b", windows=False), "'/x/my blender' -b")
        self.assertEqual(check_setup.command(r"C:\Program Files\B's\blender.exe", "-b", "a,b", windows=True),
                         r"& 'C:\Program Files\B''s\blender.exe' -b 'a,b'")
        self.assertEqual(check_setup.command("C:/B\u2019; calc", windows=True), "& 'C:/B\u2019\u2019; calc'")  # also a quote to PowerShell
        with self.assertRaises(ValueError):
            check_setup.command("a\nb")
        with tempfile.TemporaryDirectory() as folder:
            name = "blender.exe" if os.name == "nt" else "blender"
            program = Path(folder) / name
            program.write_text("")
            program.chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": folder}):
                self.assertEqual(Path(check_setup.on_path("blender")).name.lower(), name)
            here = os.getcwd()
            try:
                os.chdir(folder)
                with mock.patch.dict(os.environ, {"PATH": os.pathsep.join([".", ""])}):
                    self.assertIsNone(check_setup.on_path("blender"))
            finally:
                os.chdir(here)

    def test_skill_and_guides_link_to_things_that_exist(self):
        import re
        kit = Path(__file__).resolve().parent
        for page in [kit / "SKILL.md", kit / "README.md", *sorted((kit / "docs").glob("*.md"))]:
            for link, anchor in re.findall(r"\]\((?!https?:|mailto:)([^)#\s]*)(?:#([^)\s]+))?\)", page.read_text(encoding="utf-8")):
                target = (page.parent / link).resolve() if link else page
                self.assertTrue(target.exists(), f"{page.name} links to {link}")
                if anchor and target.suffix == ".md":
                    heads = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                    names = [re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads]
                    self.assertIn(anchor, names, f"{page.name} links to {link}#{anchor}")

    @staticmethod
    def _grid(shape, n=121):
        return shape(*np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n)))

    def test_drape_hangs_between_its_lines_with_deepening_folds_and_faces_out(self):
        import soft_details
        a = np.linspace(-2.6, 2.6, 9)
        top = np.c_[.06 * np.sin(a), .06 * np.cos(a), 0 * a + .30]
        hem = np.c_[.12 * np.sin(a), .12 * np.cos(a), 0 * a + .20]
        for lines in ((top, hem), (top[::-1], hem[::-1])):  # the way round must not turn it inside out
            p = self._grid(soft_details.drape(*lines, folds=8, depth=.010, thickness=.002), 241)
            self.assertFalse(detail._faces_inward(p[:115]))
            outside, inside = p[60], p[180]
            self.assertTrue((np.linalg.norm(outside[:, :2], axis=1) > np.linalg.norm(inside[:, :2], axis=1)).mean() > .95)
            np.testing.assert_allclose(p[0][:, 2], .30, atol=.002)

            def wobble(row):
                r = np.linalg.norm(p[row][:, :2], axis=1)
                return (r - np.convolve(np.pad(r, 20, "edge"), np.ones(41) / 41, "valid")).std()
            self.assertGreater(wobble(110), 4 * wobble(20))
        ring = np.vstack([np.c_[np.cos(b := np.linspace(0, TAU_TEST, 9)), np.sin(b), 0 * b]])
        p = self._grid(soft_details.drape(ring * .05 + [0, 0, .3], ring * .1 + [0, 0, .2], ragged=.006))
        np.testing.assert_allclose(p[:, 0], p[:, -1], atol=1e-9)
        with self.assertRaises(ValueError):
            soft_details.drape(top, np.vstack([hem, hem[:1]]))

    def test_strap_and_snap_lie_on_the_shape_and_on_the_outer_of_two(self):
        import soft_details
        from soft_shapes import limb
        inner, outer = (limb([(0, 0, .10), (0, 0, .30)], [r, r], round_ends=False) for r in (.05, .06))
        t = np.linspace(0, TAU_TEST, 13)[:-1]
        waist = np.c_[.07 * np.cos(t), .07 * np.sin(t), 0 * t + .2]
        for shapes, radius in ((inner, .05), ([inner, outer], .06), ([outer, inner], .06)):
            p = self._grid(soft_details.strap(shapes, waist, .02, .004, closed=True))
            r = np.linalg.norm(p[..., :2], axis=-1)
            self.assertGreater(r.min(), radius - .0015)
            self.assertLess(r.max(), radius + .0045)
            self.assertAlmostEqual(np.ptp(p[..., 2]), .02, delta=.001)
            self.assertFalse(detail._faces_inward(p))
            np.testing.assert_allclose(p[0], p[-1], atol=1e-9)
            spot = soft_details.snap(shapes, (0, -.08, .2))
            np.testing.assert_allclose(spot.point, (0, -radius, .2), atol=5e-4)
            np.testing.assert_allclose(spot.normal, (0, -1, 0), atol=.03)

    def test_boot_points_its_toe_forward_and_its_sole_reaches_the_floor(self):
        import soft_details
        size = dict(length=.12, width=.07)
        p = self._grid(soft_details.boot((.05, 0, .015), height=.09, **size))
        under = self._grid(soft_details.sole((.05, 0, .015), thickness=.015, lugs=18, **size))
        self.assertAlmostEqual(under[..., 2].min(), 0, places=9)
        self.assertAlmostEqual(p[..., 2].min(), .015, places=9)
        self.assertGreater(-p[..., 1].min(), 2 * p[..., 1].max())
        top = p[p[..., 2] > .09]
        self.assertLess(np.ptp(top[:, 1]), .065)
        for shape in (p, under):
            self.assertFalse(detail._faces_inward(shape))
        turned = self._grid(soft_details.boot((.05, 0, .015), height=.09, turn=20, **size))
        self.assertGreater(turned[turned[..., 1].argmin() // 121, turned[..., 1].argmin() % 121, 0], .06)

    def test_locks_and_curls_are_separate_strands_of_the_size_asked_for(self):
        import soft_details
        guide = [(0, -.07, .34), (.03, -.07, .33), (.06, -.05, .35)]
        lock = soft_details.lock(guide, .02, strands=12)
        self.assertEqual(len(lock), 12)
        middle = np.array([p[len(p) // 2 - 5:len(p) // 2 + 5].mean(axis=0) for p, _, _ in lock])
        gaps = np.linalg.norm(middle[:, None] - middle[None], axis=2)[np.triu_indices(12, 1)]
        self.assertGreater(gaps.min(), .001)
        self.assertLess(np.ptp(np.vstack([p for p, _, _ in lock])[:, 2]), .045)
        for patches in (lock, soft_details.curls((0, 0, 0), (.06, .06, .06), 200, .014, lambda d: d[:, 2] > 0)):
            for points, faces, _ in patches:
                self.assertTrue(np.isfinite(points).all())
                self.assertLess(faces.max(), len(points))
        self.assertGreater(np.array([p.mean(axis=0)[2] for p, _, _ in patches]).min(), -.01)
        with self.assertRaises(ValueError):
            soft_details.curls((0, 0, 0), (1, 1, 1), 5, .1, lambda d: d[:, 2] > 2)

    def test_cover_stays_outside_what_it_covers_and_leaves_the_rest_alone(self):
        import soft_details
        from soft_shapes import limb
        body = limb([(0, 0, .1), (0, 0, .3)], [.05, .05], round_ends=False)
        coat = limb([(0, 0, .1), (0, 0, .3)], [.070, .040], round_ends=False)
        before, after = self._grid(coat), self._grid(soft_details.cover(body, coat, .004))
        self.assertGreater(np.linalg.norm(after[..., :2], axis=-1).min(), .0535)
        np.testing.assert_allclose(after[:40], before[:40], atol=1e-9)

    @staticmethod
    def _dressed_glb(names=("Body", "Coat")):
        """A body and a coat that share a material, with buttons, loose fibers and a texture on the coat."""
        import pieces
        data, views, accessors = b"", [], []

        def add(array, kind, code):
            nonlocal data
            raw = array.tobytes()
            views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
            accessors.append({"bufferView": len(views) - 1, "componentType": code, "count": len(array), "type": kind})
            data += raw + b"\0" * (-len(raw) % 4)
            return len(accessors) - 1
        meshes = []
        for k, material in enumerate((0, 0, 1, 2)):
            spots = add(np.full((3 + k, 3), k, "<f4"), "VEC3", 5126)
            meshes.append({"primitives": [{"attributes": {"POSITION": spots}, "material": material,
                                           "indices": add(np.zeros(12 if k == 1 else 3, "<u2"), "SCALAR", 5123)}]})
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": 5})
        data += b"IMAGE\0\0\0"
        doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1, 2]}], "meshes": meshes,
               "nodes": [{"name": "Torso", "mesh": 0, "extras": {"piece": names[0], "piece_over": ""}},
                         {"name": "Shell", "mesh": 1, "children": [3], "translation": [0, 1, 0],
                          "extras": {"piece": names[1], "piece_over": names[0]}},
                         {"name": "Button", "mesh": 2, "extras": {"piece": names[1], "piece_over": names[0]}},
                         {"name": "Shell.fibers", "mesh": 3, "translation": [0, 0, 2],
                          "extras": {"piece": names[1], "piece_over": names[0]}}],
               "materials": [{"name": "Wool"}, {"name": "Brass"},
                             {"name": "Wool_Fuzz", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
               "textures": [{"source": 0}], "images": [{"bufferView": len(views) - 1, "mimeType": "image/png"}],
               "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(data)}]}
        return pieces.Glb(doc, data)

    @staticmethod
    def _spots(model, node):
        """Read the points of a node back through every index, to prove that they still lead to the right data."""
        doc = model.doc
        spots = doc["accessors"][doc["meshes"][doc["nodes"][node]["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
        view = doc["bufferViews"][spots["bufferView"]]
        return np.frombuffer(model.data, "<f4", spots["count"] * 3, view["byteOffset"]).reshape(-1, 3)

    def test_pieces_come_off_with_everything_that_was_theirs(self):
        import pieces
        model = self._dressed_glb()
        self.assertEqual(pieces.list_pieces(model)["Coat"]["over"], ["Body"])
        bare = pieces.remove(model, "Coat")
        self.assertEqual([n["name"] for n in bare.doc["nodes"]], ["Torso"])
        self.assertEqual([m["name"] for m in bare.doc["materials"]], ["Wool"])
        self.assertNotIn("images", bare.doc)
        self.assertNotIn(b"IMAGE", bare.data)
        coat = pieces.remove(model, "Body")
        np.testing.assert_array_equal(self._spots(coat, 1), np.full((5, 3), 2))
        self.assertEqual(coat.doc["nodes"][0]["children"], [2])
        self.assertEqual(len(model.doc["nodes"]), 4)
        for wrong in ("Hat", "coat"):
            with self.assertRaisesRegex(ValueError, "Body, Coat"):
                pieces.remove(model, wrong)
        with tempfile.TemporaryDirectory() as folder:
            pieces.write_glb(coat, Path(folder) / "a.glb")
            self.assertEqual(pieces.read_glb(Path(folder) / "a.glb").doc, coat.doc)

    def test_recolor_changes_one_piece_and_spares_its_buttons_and_the_shared_material(self):
        import pieces
        red = pieces.recolor(self._dressed_glb(), "Coat", "#ff0000")

        def color(node):
            mesh = red.doc["meshes"][red.doc["nodes"][node]["mesh"]]
            look = red.doc["materials"][mesh["primitives"][0]["material"]].get("pbrMetallicRoughness", {})
            return look.get("baseColorFactor")
        self.assertEqual([color(k) for k in range(4)], [None, [1, 0, 0, 1], None, [1, 0, 0, 1]])
        with self.assertRaises(ValueError):
            pieces.recolor(self._dressed_glb(), "Coat", "red")

    def _furnished_glb(self):
        """A table 1 m wide with a book on it, a mug on the book, and a lamp beside it. Y is up, as in any GLB."""
        import pieces
        corners = np.array(list(np.ndindex(2, 2, 2)), "<f4")
        boxes = (("Table", "Top", (0, 0, 0), (1, .5, 1)), ("Table", "Leg", (.1, 0, .1), (.1, .4, .1)), ("Book", "Book", (.2, .5, .2), (.3, .05, .3)),
                 ("Mug", "Mug", (.3, .55, .3), (.1, .1, .1)), ("Lamp", "Lamp", (2, .5, 0), (.2, 1, .2)))
        doc = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [0, 2, 3, 4]}], "nodes": [], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
               "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3"}],
               "bufferViews": [{"buffer": 0, "byteLength": 96}], "buffers": [{"byteLength": 96}]}
        for name, part, at, size in boxes:
            doc["nodes"].append({"name": part, "mesh": 0, "translation": list(at), "scale": list(size), "extras": {"piece": name}})
        doc["nodes"][0]["children"] = [1]
        doc["nodes"][1].update(translation=[.1, 0, .1], scale=[.1, .8, .1])
        return pieces.Glb(doc, corners.tobytes())

    def _shelved(self):
        model = self._furnished_glb()
        model.doc["nodes"][1]["extras"] = {"piece": "Shelf"}
        model.doc["nodes"][2]["translation"] = [.75, .5, .2]  # hangs over the edge, by less than its middle
        model.doc["nodes"][3]["translation"] = [.8, .55, .3]
        return model

    def test_a_piece_moves_with_all_its_parts_and_what_stands_on_it(self):
        import pieces
        model = self._furnished_glb()
        box = lambda m, name: pieces._box(m, pieces.list_pieces(m)[name]["nodes"])
        self.assertEqual(pieces.standing_on(model, "Table"), ["Book", "Mug"])
        self.assertEqual(pieces.standing_on(model, "Lamp"), [])
        self.assertEqual(pieces.standing_on(self._shelved(), "Table"), ["Book", "Mug"])
        self.assertEqual(pieces.standing_on(self._shelved(), "Table", inside=True), ["Book", "Mug", "Shelf"])
        moved = pieces.move(model, ["Table", "Book", "Mug"], (2, .5, .1))
        for name in ("Table", "Book", "Mug"):
            np.testing.assert_allclose(box(moved, name), box(model, name) + (2, .5, .1), atol=1e-6)
        np.testing.assert_allclose(box(moved, "Lamp"), box(model, "Lamp"))
        np.testing.assert_allclose(pieces._box(moved, [1]), pieces._box(model, [1]) + (2, .5, .1), atol=1e-6)  # a part that hangs from another
        self.assertNotIn("matrix", model.doc["nodes"][0])
        turned = pieces.move(model, ["Table", "Mug"], turn=90)
        np.testing.assert_allclose(box(turned, "Table"), box(model, "Table"), atol=1e-6)
        # The mug stood left of the middle and behind it; against the clock from above that is left and in front.
        np.testing.assert_allclose(box(turned, "Mug").mean(axis=0)[:2], (.5 - .15, -.5 - .15), atol=1e-6)
        worn = self._furnished_glb()
        worn.doc["nodes"][4]["extras"] = {"piece": "Lamp", "piece_over": "Mug"}
        self.assertEqual(pieces.standing_on(worn, "Table", inside=True), ["Book", "Lamp", "Mug"])
        shared = self._furnished_glb()
        shared.doc["nodes"][0]["scale"] = [1, 1, 3]
        shared.doc["nodes"][1]["extras"] = {"piece": "Cat"}
        with self.assertRaisesRegex(ValueError, "without --turn"):
            pieces.move(shared, "Cat", turn=30)
        shared = self._furnished_glb()
        shared.doc["nodes"][1]["extras"] = {"piece": "Cat"}  # hangs from the table's node, but is a piece of its own
        np.testing.assert_allclose(box(pieces.move(shared, "Table", (1, 0, 0)), "Cat"), box(shared, "Cat"), atol=1e-6)
        shared.doc["skins"] = [{"joints": [0]}]
        with self.assertRaisesRegex(ValueError, "rigged"):
            pieces.move(shared, "Table", (1, 0, 0))

    def test_replace_puts_in_the_new_piece_where_it_was_made(self):
        import pieces
        new = pieces.replace(self._dressed_glb(), "Coat", self._dressed_glb(("Doll", "Raincoat")), "Raincoat")
        self.assertEqual(sorted(pieces.list_pieces(new)), ["Body", "Raincoat"])
        self.assertEqual(pieces.list_pieces(new)["Raincoat"]["over"], ["Body"])
        names = [n["name"] for n in new.doc["nodes"]]
        for name, value in (("Torso", 0), ("Shell", 1), ("Button", 2), ("Shell.fibers", 3)):
            self.assertTrue((self._spots(new, names.index(name)) == value).all())
        self.assertEqual(new.doc["nodes"][names.index("Shell.fibers")]["matrix"][12:15], [0, 1, 2])
        view = new.doc["bufferViews"][new.doc["images"][0]["bufferView"]]
        self.assertEqual(new.data[view["byteOffset"]:][:5], b"IMAGE")
        worn = self._dressed_glb()
        worn.doc["nodes"][2]["extras"] = {"piece": "Satchel", "piece_over": "Body,Coat"}
        after = pieces.replace(worn, "Coat", self._dressed_glb(("Doll", "Raincoat")), "Raincoat")
        self.assertEqual(sorted(pieces.list_pieces(after)["Satchel"]["over"]), ["Body", "Raincoat"])
        self.assertEqual(pieces.list_pieces(worn)["Satchel"]["over"], ["Body", "Coat"])
        more = pieces.replace(self._dressed_glb(), None, self._dressed_glb(("Body", "Hat")), "Hat")
        self.assertEqual({n: e["over"] for n, e in pieces.list_pieces(more).items()}, {"Body": [], "Coat": ["Body"], "Hat": ["Body"]})
        rigged = self._dressed_glb()
        rigged.doc["skins"] = [{"joints": [0]}]
        with self.assertRaisesRegex(ValueError, "rigged"):
            pieces.replace(rigged, "Coat", self._dressed_glb(), "Coat")

    def test_pieces_keep_joints_and_variants_and_refuse_compressed_files(self):
        import pieces
        model = self._dressed_glb()
        doc = model.doc
        doc["nodes"][0]["skin"] = 0
        doc["skins"] = [{"joints": [2]}]  # the button's node also carries a joint
        doc["animations"] = [{"samplers": [{"input": 0, "output": 0}], "channels": [
            {"sampler": 0, "target": {"node": 1, "path": "weights"}}, {"sampler": 0, "target": {"node": 2, "path": "rotation"}}]}]
        doc["meshes"][0]["primitives"][0]["extensions"] = {
            "KHR_materials_variants": {"mappings": [{"material": 1, "variants": [0]}]}}
        bare = pieces.remove(model, "Coat").doc
        self.assertEqual([n["name"] for n in bare["nodes"]], ["Torso", "Button"])
        self.assertEqual(bare["skins"][0]["joints"], [1])
        self.assertEqual([c["target"]["path"] for c in bare["animations"][0]["channels"]], ["rotation"])
        choice = bare["meshes"][0]["primitives"][0]["extensions"]["KHR_materials_variants"]["mappings"][0]["material"]
        self.assertEqual(bare["materials"][choice]["name"], "Brass")
        doc["extensionsUsed"] = ["KHR_draco_mesh_compression"]
        with tempfile.TemporaryDirectory() as folder:
            pieces.write_glb(model, Path(folder) / "a.glb")
            with self.assertRaisesRegex(ValueError, "compressed"):
                pieces.read_glb(Path(folder) / "a.glb")

    def test_recolor_goes_by_area_and_changes_the_glow_too(self):
        import pieces
        spots = np.zeros((63, 3), "<f4")
        spots[:3] = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]  # one large triangle, then twenty tiny ones
        spots[3:] = np.tile([(0, 0, 0), (.01, 0, 0), (0, .01, 0)], (20, 1))
        views = [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 720}]
        doc = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [0, 1]}], "buffers": [{"byteLength": 756}], "bufferViews": views,
               "nodes": [{"name": n, "mesh": k, "extras": {"piece": "Lamp"}} for k, n in enumerate(("Shade", "Knob"))],
               "accessors": [{"bufferView": k, "componentType": 5126, "type": "VEC3", "count": n} for k, n in enumerate((3, 60))],
               "meshes": [{"primitives": [{"attributes": {"POSITION": k}, "material": k}]} for k in (0, 1)],
               "materials": [{"name": "Material", "emissiveFactor": [1, .5, 0]}, {"name": "Material.001"}]}
        blue = pieces.recolor(pieces.Glb(doc, spots.tobytes()), "Lamp", "0000ff").doc
        by_name = {m["name"]: m for m in blue["materials"]}
        self.assertEqual(by_name["Material"]["emissiveFactor"], [0, 0, 1])
        self.assertNotIn("pbrMetallicRoughness", by_name["Material.001"])
        spots[3:] *= 200  # the knob is drawn large and made small by the node it hangs from
        doc["nodes"][1].pop("extras")
        doc["nodes"][1] = {"name": "Holder", "scale": [.005] * 3, "children": [2]}
        doc["nodes"].append({"name": "Knob", "mesh": 1, "extras": {"piece": "Lamp"}})
        scaled = {m["name"]: m for m in pieces.recolor(pieces.Glb(doc, spots.tobytes()), "Lamp", "0000ff").doc["materials"]}
        self.assertIn("pbrMetallicRoughness", scaled["Material"])
        self.assertNotIn("pbrMetallicRoughness", scaled["Material.001"])

    def test_metal_tiles_are_metal_seamless_and_not_plain(self):
        line = np.linspace(0, 1, 257)[:, None], np.linspace(0, 1, 257)[None, :]
        for kind in ("hammered", "aged_metal"):
            height, color, rough, metal = surfaces.field(kind, line[1], line[0], 5)
            self.assertEqual(metal, 1)
            for part in (height, color, rough):
                np.testing.assert_allclose(part[:, 0], part[:, -1], atol=1e-4)
                np.testing.assert_allclose(part[0], part[-1], atol=1e-4)
            self.assertGreater(np.std(color), .03)
            self.assertTrue(.05 < rough.min() and rough.max() < .8)

    def test_qa_compares_only_as_far_as_a_cut_off_reference_shows(self):
        def lamp(cord, size=(200, 400)):
            im = Image.new("RGB", size, "white")
            d = ImageDraw.Draw(im)
            d.rectangle((60, size[1] - 110, 140, size[1] - 30), fill=(170, 90, 40))
            d.rectangle((95, size[1] - 110 - cord, 105, size[1] - 110), fill=(170, 90, 40))
            return im
        ref, ren = lamp(60).crop((0, 230, 200, 400)), lamp(250)
        plain = multiview_qa.compare_pair(ref, ren)[0]
        cut = multiview_qa.compare_pair(ref, multiview_qa.cut_like_reference(ref, ren, "top"))[0]
        self.assertLess(plain, .8)
        with tempfile.TemporaryDirectory() as folder:
            extra = multiview_qa.audit_views([("lamp", ref, ren)], Path(folder) / "audit.png")["views"][0]["extra"]
        self.assertGreater(extra[0]["share"], multiview_qa.MAX_PATCH)  # the longer cord is named, and fails the check
        self.assertGreater(cut, .95)
        figure = Image.new("RGB", (400, 600), "white")
        d = ImageDraw.Draw(figure)
        d.ellipse((160, 60, 240, 140), fill=(90, 40, 40))
        d.rectangle((140, 140, 260, 340), fill=(90, 40, 40))
        d.polygon([(140, 340), (260, 340), (390, 540), (10, 540)], fill=(90, 40, 40))  # widest where the picture ends
        waist_up = figure.crop((0, 0, 400, 320))
        cut = multiview_qa.cut_like_reference(waist_up, figure, "bottom")
        self.assertGreater(multiview_qa.compare_pair(waist_up, cut)[0], .95)
        turned = multiview_qa.cut_like_reference(ref.transpose(Image.ROTATE_90), ren.transpose(Image.ROTATE_90), "left")
        self.assertGreater(multiview_qa.compare_pair(ref.transpose(Image.ROTATE_90), turned)[0], .95)

    def test_round_parts_join_at_their_seam_and_poles(self):
        points, faces, _ = detail._lathe_patch((1, 2, 3), (0, -1, 0), [(0, 0), (.008, 0), (.006, .003), (0, .005)], nu=24)
        kept, joined = detail._joined(points, faces)
        self.assertEqual(len(kept), 2 + 2 * 24)
        np.testing.assert_allclose(points[kept][joined], points[faces], atol=1e-7)
        cube = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T.astype(float)
        self.assertEqual(len(detail._joined(cube, [[0, 1, 2]])[0]), 8)

    def test_drops_spread_evenly_over_a_ball(self):
        import soft_details
        from soft_shapes import ball
        made = soft_details.drops(ball((0, 0, 0), (1, 1, 1)), 600, .001)
        near_poles = np.mean([abs(p.mean(axis=0)[2]) > np.cos(np.pi / 6) for p, _, _ in made])
        self.assertLess(near_poles, .19)  # 13% of a ball lies that near its poles

    def test_plan_shows_every_piece_and_reports_what_was_not_built(self):
        with tempfile.TemporaryDirectory() as folder:
            plan, out = Path(folder) / "plan.json", Path(folder) / "p.png"
            rows = [{"piece": "Body", "inferred": True}, {"piece": "Hat", "over": ["Body"], "box": [0, 0, 1, .25]}]
            plan.write_text(json.dumps({"pieces": rows}))
            self.assertEqual(len(multiview_qa.read_plan(plan, {"pieces": {"Body": {}, "Hat": {}}})), 2)
            with self.assertRaisesRegex(ValueError, "not built: Hat"):
                multiview_qa.read_plan(plan, {"pieces": {"Body": {}}})
            im = Image.new("RGB", (100, 200), "white")
            ImageDraw.Draw(im).rectangle((30, 20, 70, 180), fill=(40, 60, 160))
            ImageDraw.Draw(im).rectangle((30, 20, 70, 58), fill=(200, 30, 30))
            multiview_qa.piece_board(rows, [("v0", im, im)], out)
            board = np.asarray(Image.open(out).convert("RGB")).astype(int)
            self.assertGreater(board[200, 180, 0], 150)
            np.testing.assert_allclose(board[25:375, :360], board[25:375, 360:720], atol=2)
            for bad in ([{"piece": "Hat"}], [{"piece": "Hat", "box": [1, 0, 0, 1]}],
                        [{"piece": "Hat", "over": ["Head"], "inferred": True}]):
                plan.write_text(json.dumps({"pieces": bad}))
                with self.assertRaises(ValueError):
                    multiview_qa.read_plan(plan)

    def test_qa_finds_which_way_a_sheet_turns_and_saves_closeups(self):
        def view(k):
            """A dark figure whose red nose shows on the side it faces, turned by k eighths."""
            im = Image.new("RGB", (120, 160), "white")
            d = ImageDraw.Draw(im)
            d.rectangle((45, 30, 75, 140), fill=(40, 50, 90))
            way = int(round(30 * np.sin(k * TAU_TEST / 8)))
            d.polygon([(60, 40), (60 + way, 50), (60, 60)], fill=(200, 40, 30))
            d.rectangle((52 + way // 2, 125, 68 + way // 2, 140), fill=(90, 60, 30))
            return im
        renders = [view(k) for k in range(8)]
        self.assertEqual(multiview_qa.sheet_turn([view(k) for k in range(8)], renders), 1)
        self.assertEqual(multiview_qa.sheet_turn([view(-k) for k in range(8)], renders), -1)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "closeups.png"
            shots = multiview_qa.closeups([(f"v{k}", view(k), view(k)) for k in range(8)], out)
            self.assertEqual([p.name for p in shots], [f"closeups_{k}.png" for k in (1, 2, 3, 4)])
            board = np.asarray(Image.open(shots[0]).convert("RGB")).astype(int)
            half = (board.shape[1] - 10) // 2
            np.testing.assert_allclose(board[25:315, :half], board[25:315, half + 10:], atol=2)  # the same view twice
            car = Image.new("RGB", (400, 200), "white")
            ImageDraw.Draw(car).rectangle((20, 60, 380, 160), fill=(60, 80, 90))
            ImageDraw.Draw(car).rectangle((20, 60, 40, 80), fill=(200, 30, 30))  # a lamp a fifth of the height
            board = np.asarray(Image.open(multiview_qa.closeups([("v", car, car)], out)[0]).convert("RGB")).astype(int)
            self.assertGreater(((board[..., 0] > 150) & (board[..., 1] < 90)).sum(), 2 * 70 ** 2)

    def test_qa_picks_the_right_quarter_turns_for_a_four_view_sheet(self):
        with tempfile.TemporaryDirectory() as folder:
            for k in range(8):
                (Path(folder) / f"v{k}.png").touch()
            names = {n: [p.stem for p in multiview_qa._collect_turnaround_renders(Path(folder), n)] for n in (4, 8)}
        self.assertEqual(names[4], ["v0", "v2", "v4", "v6"])
        self.assertEqual(len(names[8]), 8)

    def test_guides_name_the_kit_folder_in_commands(self):
        # An assistant runs these from the user's project, where a bare script name does not exist.
        import re
        kit = Path(__file__).resolve().parent
        for page in [kit / "SKILL.md", *sorted((kit / "docs").glob("*.md"))]:
            text = page.read_text(encoding="utf-8")
            bare = re.findall(r"(?:python3? |-P )(?!KIT/)[a-z_]+\.py.*", text)
            bare += [m for m in re.findall(r"studio\.py -- (\S+\.py)", text) if not m.startswith(("KIT/", "my_"))]
            self.assertEqual(bare, [], page.name)

    def test_plugin_files_agree_with_the_skill(self):
        import re
        kit = Path(__file__).resolve().parent
        plugin = json.loads((kit / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        market = json.loads((kit / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
        skill = re.search(r"^name: (.+)$", (kit / "SKILL.md").read_text(encoding="utf-8"), re.M).group(1)
        self.assertEqual([entry["name"] for entry in market["plugins"]], [skill])
        self.assertEqual(plugin["name"], skill)
        self.assertEqual(market["plugins"][0]["source"], "./")
        self.assertRegex(plugin["version"], r"^\d+\.\d+\.\d+$")
        # Either of these would stop the SKILL.md beside this file from loading as the plugin's skill.
        self.assertNotIn("skills", plugin)
        self.assertFalse((kit / "skills").exists())

    def test_soft_shapes_have_their_size_and_face_outward(self):
        import soft_shapes
        u, v = np.meshgrid(np.linspace(0, 1, 121), np.linspace(0, 1, 121))
        ball = soft_shapes.ball((1, 2, 3), (.3, .2, .1))(u, v)
        np.testing.assert_allclose((ball.reshape(-1, 3).min(0), ball.reshape(-1, 3).max(0)), ((.7, 1.8, 2.9), (1.3, 2.2, 3.1)), atol=.003)
        box = soft_shapes.ball((0, 0, 0), (.3, .2, .1), boxy=1)(u, v).reshape(-1, 3)
        self.assertGreater((np.abs(box) / (.3, .2, .1)).min(axis=1).max(), .85)  # its corners are nearly filled
        turned = soft_shapes.ball((0, 0, 0), (.3, .2, .1), turn=90)(u, v).reshape(-1, 3)
        np.testing.assert_allclose(np.ptp(turned, axis=0), (.4, .6, .2), atol=.004)
        arm = soft_shapes.limb([(0, 0, 0), (.1, 0, .1), (.3, 0, .1)], [.03, .02, .02])
        np.testing.assert_allclose(arm(u, v)[:, 0], arm(u, v)[:, -1], atol=1e-9)
        np.testing.assert_allclose(arm.path[[0, -1]], [(0, 0, 0), (.3, 0, .1)], atol=1e-9)
        cuff = soft_shapes.ring((0, 0, 0), (0, 0, 1), .05, .01)
        for shape in (soft_shapes.ball((0, 0, 0), (.3, .2, .1)), arm, cuff):
            p, f, _ = detail.grid(shape(u, v))
            a, b, c = (p[f[:, k]] for k in range(3))
            self.assertGreater(np.einsum("ij,ij->i", a, np.cross(b, c)).sum(), 0)  # positive volume: right side out
        with self.assertRaises(ValueError):
            soft_shapes.limb([(0, 0, 0)], [.1])

    def test_points_are_spread_evenly_over_a_box(self):
        import soft_shapes
        shape = soft_shapes.ball((0, 0, 0), (.07, .03, .05), boxy=.8)
        u, v = np.meshgrid(np.linspace(0, 1, 97), np.linspace(0, 1, 97))

        def unevenness(fn):
            steps = np.linalg.norm(np.diff(fn(u, v), axis=1), axis=2).mean(axis=0)
            return steps.max() / steps.min()
        self.assertGreater(unevenness(shape), 2.5)
        self.assertLess(unevenness(detail._evenly(shape)), 1.3)

    def test_grain_is_random_and_not_woven(self):
        u, v = np.meshgrid(np.linspace(0, .06, 128), np.linspace(0, .06, 128))
        p, f, _ = detail.grid(np.stack((u, 0 * u, v), -1))

        def strongest_wave(moved):
            height = np.linalg.norm(moved - p, axis=1) * np.sign((moved - p)[:, 1])
            power = np.abs(np.fft.fft2(height.reshape(128, 128) - height.mean())) ** 2
            return np.sort(power.ravel())[-8:].sum() / power.sum()  # crossing waves put their power in a few spots
        self.assertLess(strongest_wave(detail._grain_displace(p, f, .0002, 1400.0, 5)), .15)
        self.assertGreater(strongest_wave(detail.organic_displace(p, f, strength=.0002, freq=1400.0, seed=5)), .15)

    def test_stitch_and_relief_change_only_what_they_name(self):
        plain, wide = detail._spec("knit", 1.0, None, 1.0), detail._spec("knit", 1.0, .012, 1.0)
        self.assertEqual(plain, detail.SOFT_FINISHES["knit"])
        self.assertEqual((wide["pitch"], wide["wrinkle"]), (.012, plain["wrinkle"]))
        self.assertAlmostEqual(detail._spec("leather", 1.0, None, .5)["grain"][0], detail.SOFT_FINISHES["leather"]["grain"][0] / 2)
        for bad in (("leather", 1.0, .01, 1.0), ("knit", 1.0, 0, 1.0), ("knit", 1.0, None, -1), ("granite", 1.0, None, 1.0)):
            with self.assertRaises(ValueError):
                detail._spec(*bad)

    def test_camera_is_found_from_marks(self):
        import reference_view
        marks = np.array([(0, 0, .6), (.12, -.05, .3), (-.12, .02, .3), (.05, -.1, 0), (-.05, .06, 0), (0, .15, .35), (0, -.12, .5)])
        for view in ((0, 0, 50), (35, 20, 70), (-150, 12, 40)):
            pixels = reference_view.project(marks, .7, *view) * 900 + (400, 300)
            found = reference_view.find_camera(marks, pixels, .7)
            self.assertLess(found["miss_px"], 1.0, view)
            self.assertLess(abs((found["azimuth"] - view[0] + 180) % 360 - 180), 2, view)
            self.assertLess(abs(found["elevation"] - view[1]), 2, view)
            self.assertEqual(found["warnings"], [])
            mirrored = reference_view.find_camera(marks * (-1, 1, 1), pixels, .7)
            self.assertIn("swapped", " ".join(mirrored["warnings"]), view)
        with self.assertRaisesRegex(ValueError, "plane"):
            reference_view.find_camera(marks * (1, 0, 1), pixels, .7)

    def test_a_spot_in_the_picture_becomes_a_point(self):
        import reference_view
        marks = np.array([(0, 0, .6), (.05, -.1, 0), (.12, -.05, .3), (-.12, .02, .35)])
        view = (35, 12, 70)
        pixels = reference_view.project(marks, .7, *view) * 900 + (400, 300)
        at = reference_view.placer(view, .7, list(zip(marks, pixels)))
        for point, pixel in zip(marks, pixels):
            np.testing.assert_allclose(at(pixel, y=point[1]), point, atol=1e-6)
            np.testing.assert_allclose(at(pixel, x=point[0]), point, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            at(pixels[0], x=0, y=0)
        with self.assertRaisesRegex(ValueError, "looks along"):
            reference_view.placer((0, 0, 70), .7, list(zip(marks, reference_view.project(marks, .7, 0, 0, 70))))((0, 0), z=.3)

    def test_a_camera_inside_a_room_is_found(self):
        import scene_view
        room = np.array([(-2, 4, 0), (2.5, 4, 0), (2.5, 4, 2.4), (-2, 4, 2.4), (-.7, 1.2, .45), (.8, 1.2, .45), (.8, 2.2, .45), (-1.5, 3.4, 1.1)])
        rng = np.random.default_rng(3)
        for place, azimuth, elevation, roll, lens in (((.2, -.6, 1.2), 4, 18, 1.5, 14), ((-1, -2, 1.7), -20, 5, -2, 28), ((.5, -1, .5), 10, -12, 0, 50)):
            true = dict(location=place, azimuth=azimuth, elevation=elevation, roll=roll, lens=lens, picture=(2000, 1125))
            pixels = scene_view.to_pixels(true, room)
            found = scene_view.find_camera(room, pixels, (2000, 1125))
            np.testing.assert_allclose(found["location"], place, atol=.01)
            self.assertAlmostEqual(found["lens"] / lens, 1, delta=.01)
            self.assertEqual(found["warnings"], [])
            rough = scene_view.find_camera(room, pixels + rng.normal(0, 4, pixels.shape), (2000, 1125))
            self.assertLess(np.linalg.norm(np.subtract(rough["location"], place)), .35)
            wrong = pixels.copy()
            wrong[2] += (260, 190)
            self.assertIn("miss by", " ".join(scene_view.find_camera(room, wrong, (2000, 1125))["warnings"]))
        with self.assertRaisesRegex(ValueError, "plane"):
            scene_view.find_camera(room * (1, 0, 1), pixels, (2000, 1125))
        # Marks that are all far away fit many cameras. Three on near things settle it.
        true = dict(location=(.2, -.6, 1.2), azimuth=4, elevation=18, roll=0, lens=15, picture=(2000, 1125))
        far = np.array([(-2, 4.4, 0), (1.5, 4.4, 0), (-.9, 4, .4), (.9, 4, .4), (-.9, 4, 0), (-.7, 4.2, 1.3), (.8, 4.2, 1.3)])
        pixels = scene_view.to_pixels(true, far) + rng.normal(0, 8, (7, 2))
        self.assertIn("do not settle", " ".join(scene_view.find_camera(far, pixels, (2000, 1125))["warnings"]))
        self.assertEqual(scene_view.find_camera(far, pixels, (2000, 1125), lens=15)["lens"], 15)
        both = np.concatenate([far, [(-.5, .7, .45), (.7, .7, .45), (.1, .5, 0)]])
        settled = scene_view.find_camera(both, scene_view.to_pixels(true, both) + rng.normal(0, 8, (10, 2)), (2000, 1125))
        self.assertLess(np.linalg.norm(np.subtract(settled["location"], true["location"])), .15)
        self.assertEqual(settled["warnings"], [])
        # A mark in the wrong place either does little or is noticed.
        for k in range(8):
            wrong = room.copy()
            wrong[k] += (.4, -.4, .2)
            found = scene_view.find_camera(wrong, scene_view.to_pixels(true, room), (2000, 1125))
            self.assertTrue(found["warnings"] or np.linalg.norm(np.subtract(found["location"], true["location"])) < .3, k)

    def test_a_spot_in_a_room_picture_becomes_a_point(self):
        import scene_view
        camera = dict(location=(.2, -.6, 1.2), azimuth=4, elevation=18, roll=1.5, lens=14, picture=(2000, 1125))
        at = scene_view.placer(camera)
        for point in ((-1, 3, 0), (1.5, 4, 1.8), (.4, 1, .45)):
            pixel = scene_view.to_pixels(camera, [point])[0]
            for axis, name in enumerate("xyz"):
                np.testing.assert_allclose(at(pixel, **{name: point[axis]}), point, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "behind"):
            at(pixel, y=-3)
        self.assertTrue(np.isnan(scene_view.to_pixels(camera, [(0, -5, 1)])).all())

    def test_room_pairs_show_the_same_part_of_both(self):
        import scene_view
        with tempfile.TemporaryDirectory() as folder:
            photo, render, out = (Path(folder) / n for n in ("a.png", "b.png", "c.png"))
            for path, scale in ((photo, 2), (render, 1)):
                im = Image.new("RGB", (600 * scale, 300 * scale), "black")
                im.paste("red", (400 * scale, 150 * scale, 600 * scale, 300 * scale))
                im.save(path)
            scene_view.zoom(photo, (850, 350, 1150, 550), out, [render, render], width=90)
            part = Image.open(out).convert("RGB")
            self.assertEqual(part.size, (3 * 98 - 8, 60))
            self.assertEqual([part.getpixel((x, 30)) for x in (45, 143, 241)], [(255, 0, 0)] * 3)
            with self.assertRaisesRegex(ValueError, "inside"):
                scene_view.zoom(photo, (0, 0, 5000, 10), out, [render])
            scene_view.compare(photo, render, out, width=300)
            sheet = Image.open(out)
            self.assertEqual([sheet.getpixel((x, sheet.height - 20)) for x in (150, 450)], [(255, 0, 0)] * 2)
            Image.new("RGB", (300, 300)).save(render)
            with self.assertRaisesRegex(ValueError, "proportions"):
                scene_view.compare(photo, render, out)

    @staticmethod
    def _loose_edges(shape):
        """Return how many edges do not have a face on both sides, with points at the same place made one."""
        _, same = np.unique(np.round(shape.points, 6), axis=0, return_inverse=True)
        f = same.reshape(-1)[shape.faces]
        f = f[(f != np.roll(f, 1, axis=1)).all(axis=1)]
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        return int((np.unique(edges, axis=0, return_counts=True)[1] % 2).sum())

    @staticmethod
    def _volume(shape):
        a, b, c = (shape.points[shape.faces[:, k]] for k in range(3))
        return float((a * np.cross(b, c)).sum() / 6)

    def test_air_makes_a_strip_round_and_keeps_holes(self):
        import filled_shapes as fs
        tube = fs.inflated([[(0, 0), (1, 0), (1, .2), (0, .2)]], puff=1, creases=0)
        middle = tube.points[np.abs(tube.points[:, 0] - .5) < .02]
        self.assertAlmostEqual(np.ptp(middle[:, 1]), .2, delta=.012)
        self.assertTrue(.75 < self._volume(tube) / (np.pi * .1 ** 2) < 1)  # outward, and a cylinder but for its closed ends
        frame = fs.inflated([[(0, 0), (.6, 0), (.6, .6), (0, .6)], [(.2, .2), (.4, .2), (.4, .4), (.2, .4)]])
        self.assertGreater(np.abs(frame.points[:, [0, 2]] - .3).max(axis=1).min(), .099)
        bent = fs.inflated_line([(0, .5), (.3, .6), (.1, .1), (.4, 0)], .12)
        closed = fs.inflated_line([(0, 0), (.4, 0), (.4, .4), (0, 0)], .1, smooth=False)
        for shape in (tube, frame, bent, closed):
            self.assertEqual(self._loose_edges(shape), 0)
            self.assertGreater(self._volume(shape), 0)
        np.testing.assert_array_equal(bent.points, fs.inflated_line([(0, .5), (.3, .6), (.1, .1), (.4, 0)], .12).points)
        with self.assertRaisesRegex(ValueError, "three"):
            fs.inflated([[(0, 0), (1, 1)]])

    def test_crushed_paper_keeps_its_surface_and_lies_down(self):
        import filled_shapes as fs
        page, tissue = fs.crumpled_sheet(.21, .3, squeeze=.95), fs.crumpled_sheet(.2, .2, squeeze=.5)
        for shape, area in ((page, .063), (tissue, .04)):
            self.assertAlmostEqual(fs._surface_area(shape.points, shape.faces) / area, 1, delta=.15)
            self.assertAlmostEqual(shape.points[:, 2].min(), 0)
        self.assertGreater(np.ptp(tissue.points[:, 2]), 2 * np.ptp(page.points[:, 2]) * .2 / .3)
        self.assertLess(np.ptp(tissue.points[:, 0]), .17)
        self.assertLess(np.ptp(tissue.points[:, 2]), .12)  # no spike
        ball = fs.crumpled_ball((.05, .05, .045))
        self.assertEqual(self._loose_edges(ball), 0)
        self.assertGreater(self._volume(ball), 0)
        bag = fs.crumpled_bag((.2, .15, .2), mouth=.5)
        self.assertGreater(self._loose_edges(bag), 50)  # open at the top
        self.assertAlmostEqual(bag.points[:, 2].min(), 0)
        with self.assertRaises(ValueError):
            fs.crumpled_sheet(.2, .2, squeeze=1)

    def test_a_cushion_is_closed_round_and_dented(self):
        import filled_shapes as fs
        plain = fs.cushion((1, .6, .16), uneven=0)
        self.assertEqual(self._loose_edges(plain), 0)
        self.assertGreater(self._volume(plain), .8 * .096)
        self.assertAlmostEqual(np.ptp(plain.points[:, 0]), 1, delta=.06)
        self.assertGreater(plain.points[:, 2].max(), .08)
        dent = fs.cushion((1, .6, .16), uneven=0, dents=[(.2, 0, .03, .1)])
        fall = plain.points[:, 2] - dent.points[:, 2]
        self.assertAlmostEqual(fall.max(), .03, delta=.002)
        self.assertLess(np.linalg.norm(plain.points[fall.argmax(), :2] - (.2, 0)), .03)

    TOOL = '"""Loops of wire."""\nimport numpy as np\nimport detail\ndef loops(n=3):\n    return np.zeros(n)\ndef demo():\n    loops()\n'
    DOTS = ('"""Dots."""\nimport numpy as np\ndef surface_field(u, v, seed):\n'
            '    return .5 * np.sin(8 * np.pi * u) * np.sin(8 * np.pi * v), .9, .5, 0\n')

    def _table_marks(self):
        """A table and a cupboard seen from a known place. Only the cupboard's size is known."""
        import scene_view
        camera = dict(location=[.2, -.6, 1.3], azimuth=4.0, elevation=21.0, roll=1.0, lens=17.0, picture=[2000, 1125])
        a = np.radians(7.0)
        turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        table = [(0, 0, .46), (1.1, 0, .46), (1.1, .7, .46), (0, .7, .46), (1.1, 0, 0), (0, 0, 0)]
        shelf = [(x, 0, z) for x in (0, 1.8) for z in (0, .4)] + [(.6, 0, 0), (1.2, 0, .4)]
        real = np.concatenate([np.array(table) @ turn.T + (-.4, .9, 0), np.array(shelf) + (-.7, 3.4, 0)])
        px = scene_view.to_pixels(camera, real)
        names = {0: 0, 1.1: "w", .7: "d", .46: "h"}
        marks = [dict(thing="table", xyz=[names[c] for c in p], pixel=list(q)) for p, q in zip(table, px)]
        marks += [dict(thing="shelf", xyz=list(p), pixel=list(q)) for p, q in zip(shelf, px[len(table):])]
        given = dict(guess=dict(w=.8, d=.5, h=.6), things=dict(table=dict(at=[0, 1.2]), shelf=dict(at=[-.7, 3.4], fixed=True)), stand=[0, 0, 1.1], marks=marks)
        return camera, given

    def test_unknown_sizes_are_found_with_the_camera(self):
        import scene_fit
        camera, given = self._table_marks()
        done = scene_fit.fit(given, camera["picture"])
        self.assertLess(done["miss_px"], .5)
        np.testing.assert_allclose(done["location"], camera["location"], atol=.02)
        self.assertAlmostEqual(done["lens"], camera["lens"], delta=.2)
        for name, size in dict(w=1.1, d=.7, h=.46, **{"table.x": -.4, "table.y": .9, "table.turn": 7.0}).items():
            self.assertAlmostEqual(done["found"][name], size, delta=.1 if "turn" in name else .02, msg=name)
        self.assertEqual(done["warnings"], [])

    def test_one_wrong_mark_is_named_and_bends_little(self):
        import scene_fit
        camera, given = self._table_marks()
        given["marks"][8]["pixel"][1] += 90
        self.assertIn("real size", " ".join(scene_fit.fit({**given, "marks": [
            {**m, "xyz": [c if not c or isinstance(c, str) else "all" for c in m["xyz"]]} for m in given["marks"]],
            "guess": {**given["guess"], "all": 1.0}}, camera["picture"])["warnings"]))
        done = scene_fit.fit(given, camera["picture"])
        self.assertIn("Mark 9", " ".join(done["warnings"]))
        self.assertLess(np.linalg.norm(np.array(done["location"]) - camera["location"]), .12)
        for spoil, message in ((dict(marks=given["marks"][:4]), "cannot settle"), (dict(guess={}), "no guess"), (dict(things={}), "not among")):
            with self.assertRaisesRegex(ValueError, message):
                scene_fit.fit({**given, **spoil}, camera["picture"])

    def test_a_round_thing_is_measured_from_its_rim(self):
        import photo_shapes, scene_view
        camera = dict(location=[0, 0, 1.2], azimuth=0.0, elevation=30.0, roll=0.0, lens=20.0, picture=[1600, 900])
        view = photo_shapes.View(camera)
        turn = np.radians(np.arange(0, 360, 40))
        rim = scene_view.to_pixels(camera, np.c_[.1 + .05 * np.cos(turn), 1.2 + .05 * np.sin(turn), np.full(9, .54)])
        near = np.radians([230, 255, 280, 310])
        foot = scene_view.to_pixels(camera, np.c_[.1 + .05 * np.cos(near), 1.2 + .05 * np.sin(near), np.full(4, .45)])
        near_foot = foot
        middle, radius, height = photo_shapes.upright_round(view, photo_shapes.level(.45), rim, foot)
        np.testing.assert_allclose([*middle, radius, height], [.1, 1.2, .45, .05, .09], atol=.002)
        self.assertAlmostEqual(view.rise(scene_view.to_pixels(camera, [[.3, 1, .2]])[0], photo_shapes.level(.2),
                                         scene_view.to_pixels(camera, [[.3, 1, .75]])[0]), .55, delta=.004)
        self.assertAlmostEqual(view.rise(scene_view.to_pixels(camera, [[1, 9, 0]])[0], photo_shapes.level(0),
                                         scene_view.to_pixels(camera, [[1, 9, 4]])[0]), 4, delta=.03)
        foot = scene_view.to_pixels(camera, [[0, 1.5, 0]])[0]
        for wrong in ((0, 40), (70, -60)):
            with self.assertRaisesRegex(ValueError, "not lie above"):
                view.rise(foot, photo_shapes.level(0), foot + wrong)
        with self.assertRaisesRegex(ValueError, "round rim"):
            photo_shapes.upright_round(view, photo_shapes.level(.45), scene_view.to_pixels(camera, [(x, y, .54) for x, y in
                                       ((0, 1.1), (.1, 1.1), (.2, 1.1), (.2, 1.2), (.2, 1.3), (.1, 1.3), (0, 1.3), (0, 1.2))]), near_foot)
        for high in (.72, 1.5):  # nearly at the height of the camera, and above it
            down = dict(camera, elevation=10.0)
            tall = [scene_view.to_pixels(down, np.c_[.1 + .12 * np.cos(t), 2 + .12 * np.sin(t), np.full(len(t), z)]) for t, z in ((turn, .45 + high), (near, .45))]
            np.testing.assert_allclose(photo_shapes.upright_round(photo_shapes.View(down), photo_shapes.level(.45), *tall)[1:], [.12, high], atol=.004)
        with self.assertRaisesRegex(ValueError, "behind the camera"):
            view.at((800, 450), photo_shapes.level(2))

    def test_the_camera_may_look_any_way(self):
        import scene_fit, scene_view
        corners = np.array([(x, y, z) for x in (0, 1.2) for y in (0, .7) for z in (0, .5)])
        for azimuth in (120.0, 180.0, -90.0):
            a = np.radians(azimuth)
            camera = dict(location=[.6 + 2.2 * np.sin(a), .35 - 2.2 * np.cos(a), 1.3], azimuth=azimuth, elevation=20.0, roll=0.0, lens=24.0, picture=[1600, 900])
            px = scene_view.to_pixels(camera, corners)
            names = {0: 0, 1.2: 1.2, .7: "d", .5: "h"}
            done = scene_fit.fit(dict(guess=dict(d=.5, h=.6), marks=[dict(xyz=[names[c] for c in p], pixel=list(q)) for p, q in zip(corners, px)]), camera["picture"])
            self.assertLess(done["miss_px"], .5, azimuth)
            self.assertAlmostEqual(done["found"]["h"], .5, delta=.02)

    def test_marks_that_settle_nothing_are_told(self):
        import scene_fit, scene_view
        camera = dict(location=[0, -2, 1], azimuth=0.0, elevation=0.0, roll=0.0, lens=24.0, picture=[1600, 900])
        wall = [(x, 0, z) for x in (-.8, 0, .8) for z in (.4, 1, 1.6)]
        noise = np.random.default_rng(0).normal(size=(9, 2))
        marks = [dict(xyz=list(p), pixel=list(q)) for p, q in zip(wall, scene_view.to_pixels(camera, wall) + noise)]
        self.assertIn("the lens", " ".join(scene_fit.fit(dict(marks=marks), camera["picture"])["warnings"]))
        # A place that happens to be zero is known as well as any other.
        corners = np.array([(x, y, z) for x in (0, 1.2) for y in (0, .7) for z in (0, .5)])
        view = dict(location=[.3, -2, 1.3], azimuth=0.0, elevation=20.0, roll=0.0, lens=24.0, picture=[1600, 900])
        marks = [dict(xyz=[x, "b" if y == 0 else y, z], pixel=list(q)) for (x, y, z), q in zip(corners.tolist(), scene_view.to_pixels(view, corners))]
        self.assertEqual(scene_fit.fit(dict(marks=marks, guess=dict(b=.1)), view["picture"])["warnings"], [])
        # A table whose feet nobody marked may be small and near, or large and far.
        camera, given = self._table_marks()
        given["marks"] = [m for m in given["marks"] if m["thing"] != "table" or m["xyz"][2] != 0]
        self.assertIn("settle w, d, h.", " ".join(scene_fit.fit(given, camera["picture"])["warnings"]))
        for lens in (-24, 5, 500):
            with self.assertRaisesRegex(ValueError, "lens must be"):
                scene_fit.fit({**given, "lens": lens}, camera["picture"])

    def test_a_silhouette_stops_at_a_gap(self):
        import photo_paint
        mask = np.zeros((20, 40), dtype=bool)
        mask[:, :12] = mask[:, 15:17] = True
        far = photo_paint._to_outline(np.array([[9.5, 10.0], [30.0, 10.0]]), np.array([[1.0, 0.0], [1.0, 0.0]]), mask, 6)
        self.assertTrue(2 <= far[0] <= 3, far)
        self.assertEqual(far[1], 0)

    def test_a_turned_photo_is_read_upright(self):
        import photo_paint
        from PIL import Image as Pictures, ImageOps
        colors = np.random.default_rng(1).integers(0, 255, (6, 9, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            late = Path(folder) / "late.tif"  # its list of tags comes after two million bytes of picture
            late.write_bytes(b"II*\0" + (2_000_008).to_bytes(4, "little") + bytes(2_000_000) + b"\1\0" + b"\x12\1\3\0\1\0\0\0\6\0\0\0" + bytes(4))
            self.assertEqual(photo_paint._orientation(late), 6)
            for kind in ("jpg", "png", "tif", "webp"):
                for turn in range(1, 9):
                    path = Path(folder) / f"{turn}.{kind}"
                    picture = Pictures.fromarray(colors)
                    exif = picture.getexif()
                    exif[0x0112] = turn
                    picture.save(path, exif=exif)
                    with Pictures.open(path) as opened:
                        want, raw = np.asarray(ImageOps.exif_transpose(opened).convert("RGB")), np.asarray(opened.convert("RGB"))
                    raw = raw if kind in ("jpg", "webp") else colors  # Pillow turns a TIFF by itself
                    self.assertEqual(photo_paint._orientation(path), turn, path.name)
                    np.testing.assert_array_equal(photo_paint._upright(raw, turn), want, path.name)

    def test_a_failed_scan_says_why(self):
        import photo_scan
        with self.assertRaisesRegex(RuntimeError, "failed: ERROR not enough overlap"):
            photo_scan._run([sys.executable, "-c", "import sys; print('PROGRESS 10%'); sys.exit('ERROR not enough overlap')"], "The scan")

    def test_a_drawn_mask_moves_to_the_edge_in_the_picture(self):
        import photo_shapes
        picture = np.full((80, 80, 3), .2)
        picture[20:60, 24:64] = (.8, .5, .3)
        real = picture[..., 0] > .5
        drawn = np.zeros((80, 80), dtype=bool)
        drawn[22:63, 21:61] = True
        self.assertLess((photo_shapes.snap(drawn, picture, 6) ^ real).sum(), .3 * (drawn ^ real).sum())
        ring = photo_shapes.inside(np.array([(5.0, 5.0), (2.0, 2.0), (12.0, 5.0)]), [np.array([(0, 0), (10, 0), (10, 10), (0, 10)]), np.array([(4, 4), (6, 4), (6, 6), (4, 6)])])
        self.assertEqual(ring.tolist(), [False, True, False])

    def test_hidden_parts_continue_what_is_around_them(self):
        import photo_paint
        slope = np.linspace(.2, .8, 60)[None, :, None] * np.ones((47, 1, 3))
        known = np.ones((47, 60), dtype=bool)
        known[15:30, 20:40] = False
        full = photo_paint.spread(np.where(known[..., None], slope, 5.0), known)
        np.testing.assert_allclose(full[known], slope[known], atol=1e-9)
        self.assertLess(np.abs(full - slope)[~known].max(), .1)

    def test_a_scan_refuses_what_cannot_work(self):
        import photo_scan
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for k in range(4):
                (folder / f"p{k}.jpg").write_bytes(b"x")
            (folder / ".hidden.jpg").write_bytes(b"x")
            self.assertEqual(len(photo_scan.pictures_in(folder)), 4)
            with self.assertRaisesRegex(ValueError, "too few"):
                photo_scan.scan(folder, folder / "a.glb")
            with self.assertRaisesRegex(ValueError, "neither"):
                photo_scan.scan(folder / "p0.jpg", folder / "a.glb")
            with self.assertRaisesRegex(ValueError, "end in .glb"):
                photo_scan.scan(folder, folder / "a.usdz")
            with unittest.mock.patch("platform.system", lambda: "Linux"), self.assertRaisesRegex(RuntimeError, "COLMAP"):
                photo_scan._capture_tool(folder)

    def test_a_tool_may_only_calculate_and_build(self):
        import toolbox
        with tempfile.TemporaryDirectory() as folder:
            def wrong(text, name="loops"):
                path = Path(folder) / f"{name}.py"
                path.write_text(text)
                return " ".join(toolbox.faults(path))
            self.assertEqual(wrong(self.TOOL), "")
            self.assertEqual(wrong(self.DOTS, "dots"), "")
            for bad in ("import os", "from pathlib import Path", "from numpy import save", "import detail as d; from detail import bpy",
                        "print(open('x'))"):
                text = self.TOOL + "def more():\n    " + bad + "\n"
                self.assertEqual(bool(wrong(text)), "bpy" not in bad, bad)
            for bad in ("np.save('x', 1)", "detail.bpy.ops.wm.quit_blender()", "().__class__", "getattr(np, 'save')", "np.lib.npyio.os", "__import__('os')", "random._os.system('x')",
                        "np.open('x')", "np.zeros(1).dump('x')", "bpy.ops.export_anim.bvh(filepath='x')", "bpy.ops.extensions.repo_sync_all()",
                        "typing.get_type_hints(loops)", "np.types", "b.ops.wm.quit()",
                        "detail.bpy.ops.export_scene.gltf()", "random.sys"):
                self.assertIn("may not use", wrong(self.TOOL + f"def more():\n    return {bad}\n"), bad)
            self.assertIn("may not import", wrong(self.TOOL + "def more():\n    from random import _os\n"))
            self.assertIn("may not import", wrong(self.TOOL + "from pieces import *\n"))
            self.assertIn("may not import", wrong(self.TOOL + "from dataclasses import types\n"))
            self.assertIn("may not use .copy", wrong(self.TOOL + "import dataclasses as d\nX = d.copy\n"))
            self.assertIn("may not use .ops", wrong(self.TOOL + "import bpy\ndef more():\n    way = bpy.ops\n    return way\n"))
            self.assertIn("name a file", wrong(self.TOOL + "import bpy\ndef more():\n    bpy.ops.uv.export_layout(filepath='x')\n"))
            self.assertEqual(wrong(self.TOOL + """import random
from random import random as chance
from collections import abc
from bpy.types import Object
import bmesh
class Bent(dict):
    def __init__(self):
        super().__init__()
def more(s, bm):
    bmesh.ops.triangulate(bm, faces=bm.faces)
    return random.random(), chance(), s._replace(x=1), bmesh.utils.face_flip
"""), "")
            # Ordinary modelling code must pass.
            self.assertEqual(wrong(self.TOOL + """import bpy, bmesh, collections
class Bent:
    def __init__(self):
        self._angle = np.random.default_rng(1).normal()
def more(o: bpy.types.Object):
    parts = bpy.data.collections.new("Parts")
    bpy.ops.mesh.primitive_cube_add(size=1)
    bpy.ops.mesh.bisect(plane_co=(0, 0, 0), plane_no=(0, 0, 1))
    o.modifiers.new("Edge", "BEVEL").profile = .7
    return parts, np.trace(np.eye(3)).copy(), np.array([1]), isinstance(o, bmesh.types.BMVert), collections.Counter("ab"), "x".format(1)
"""), "")
            self.assertIn("may not use", wrong(self.TOOL + "def more(x):\n    match x:\n        case object(__globals__=g):\n            return g\n"))
            self.assertIn("UTF-8", wrong("# -*- coding: utf-7 -*-\n" + self.TOOL))  # it would run as other text than was read
            self.assertIn("outside a function", wrong(self.TOOL + "loops()\n"))
            for name in ("json", "detail", "numpy", "Wicker", "studio"):
                self.assertTrue(wrong(self.TOOL, name), name)
            self.assertIn("demo", wrong(self.TOOL.replace("demo", "show")))

    def test_a_kept_tool_is_found_until_it_is_changed(self):
        import surfaces, toolbox
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.dict("os.environ", REFERENCE_TO_3D_TOOLS=folder + "/mine"), \
                unittest.mock.patch.object(toolbox, "check", lambda path, picture: picture.write_bytes(b"png")), \
                unittest.mock.patch.object(sys, "meta_path", list(sys.meta_path)):
            for name, text in (("kept_loops", self.TOOL), ("kept_dots", self.DOTS)):
                path = Path(folder) / f"{name}.py"
                path.write_text(text)
                toolbox.keep(path)
                with self.assertRaisesRegex(ValueError, "already"):
                    toolbox.keep(path)
            self.assertIn("kept_loops.loops", toolbox.offered(["wire"])[0])
            self.assertTrue(any("inflated" in line for line in toolbox.offered(["balloon"])))
            self.assertEqual(toolbox.offered(["zzz"]), [])
            toolbox.attach()
            import kept_loops
            self.assertEqual(len(kept_loops.loops()), 3)
            try:
                surfaces.generate(Path(folder) / "tile", "kept_dots", 512, 1)
                self.assertGreater(np.ptp(np.asarray(Image.open(Path(folder) / "tile" / "normal.png"))[..., 0]), 4)  # a gentle swell, but not flat
            finally:
                surfaces.EXTRA.clear()
                for name in ("kept_loops", "kept_dots"):
                    sys.modules.pop(name, None)
            (Path(folder) / "mine" / "kept_loops.py").write_text(self.TOOL + "# changed")
            with self.assertRaisesRegex(ImportError, "changed"):
                import kept_loops  # noqa: F811
            with self.assertRaisesRegex(ValueError, "no texture"):
                surfaces.field("nothing_here", np.zeros((1, 2)), np.zeros((2, 1)), 1)

    def test_a_texture_must_meet_itself(self):
        import toolbox
        meets = lambda n: not toolbox._uneven_edges(lambda u, v, seed: (np.sin(2 * np.pi * (n * u + 3 * v)), 1, 1, 0))
        self.assertTrue(meets(5))
        self.assertFalse(meets(5.4))
        self.assertTrue(toolbox._uneven_edges(lambda u, v, seed: (v * 1.0, 1, 1, 0)))

    def test_mask_keeps_holes(self):
        import reference_view
        mask = np.asarray(reference_view.draw_mask((40, 30), [[(5, 5), (30, 5), (30, 25), (5, 25)], [(12, 10), (20, 10), (20, 20), (12, 20)]]))
        self.assertEqual((mask[7, 7], mask[15, 15], mask[2, 2]), (255, 0, 0))
        joined = np.asarray(reference_view.draw_mask((40, 30), [[(5, 5), (20, 5), (20, 25), (5, 25)], [(15, 8), (30, 8), (30, 20), (15, 20)]]))
        self.assertEqual((joined[10, 17], joined[10, 28]), (255, 255))  # overlapping outlines add up

    def test_tight_bends_do_not_fold_through_themselves(self):
        import soft_shapes
        from unittest import mock
        u, v = np.meshgrid(np.linspace(0, 1, 97), np.linspace(0, 1, 193))

        def folded(points, radius):
            p, f, _ = detail.grid(soft_shapes.limb(points, [radius] * len(points))(u, v))
            path = soft_shapes.limb(points, [radius] * len(points)).path
            a, b, c = (p[f[:, k]] for k in range(3))
            normal, middle = np.cross(b - a, c - a), (a + b + c) / 3
            near = path[np.argmin(((middle[:, None] - path[None, ::4]) ** 2).sum(-1), axis=1) * 4]
            return (np.einsum("ij,ij->i", normal, middle - near) < 0).mean()
        for reach in (.10, .04):
            elbow = [(0, 0, 0), (0, 0, reach), (reach, 0, reach)]
            self.assertLess(folded(elbow, .02), .002, reach)
        with mock.patch.object(soft_shapes, "_ease_bends", lambda path, wide: (path, wide)):
            self.assertGreater(folded(elbow, .02), .01)  # the check does see folds
        # A widened limb keeps its thickness at each point, even when the points are unevenly spaced.
        arm = soft_shapes.limb([(0, 0, 0), (0, 0, .30), (.05, 0, .30), (.10, 0, .30)], [.02, .05, .02, .02])(u, v)
        around = arm[np.argmin(abs(arm[:, :, 2].mean(axis=1) - .15))]
        self.assertAlmostEqual(np.ptp(around[:, 1]) / 2, .035, delta=.004)
        with self.assertWarns(UserWarning):
            hairpin = soft_shapes.limb([(0, 0, 0), (0, 0, .2), (.05, 0, 0)], [.02] * 3)
        self.assertLess(np.linalg.norm(hairpin.path - (0, 0, .2), axis=1).min(), .003)  # it still goes where it was told

    def test_too_pale_paint_keeps_its_hue(self):
        import reference_paint
        fitted = reference_paint._within_white(np.array([[1.4, 1.2, .7], [.5, .4, .3], [-.1, .2, .1]]))
        np.testing.assert_allclose(fitted, [[1, 1.2 / 1.4, .5], [.5, .4, .3], [0, .2, .1]])

    def test_only_holes_inside_the_outline_count_as_figure(self):
        import reference_paint
        free = np.ones((40, 60), bool)
        free[5:35, 10:50] = False
        free[12:15, 20:23] = True   # a hole that the samples missed
        free[20:35, 30:33] = True   # the strip between two legs
        reached = reference_paint._reached_from_edge(free)
        self.assertFalse(reached[12:15, 20:23].any())
        self.assertTrue(reached[20:35, 30:33].all() and reached[0].all())

    def test_tufts_lie_along_the_flow_and_stay_outside(self):
        rng = np.random.default_rng(3)
        normal = detail.unit(rng.normal(size=(500, 3)))
        points, shade = detail.tuft_points(normal * .05, normal, .02, .003, flow=(0, 0, -1), lift=.3)
        middle = points.mean(axis=2)
        away = np.abs(normal[:, 2]) < .8  # at the very top and bottom the flow has no direction on the surface
        self.assertGreater((middle[away, -1, 2] < middle[away, 0, 2]).mean(), .97)
        self.assertGreater(np.linalg.norm(middle[:, 1:], axis=-1).min(), .049)
        np.testing.assert_allclose(points[:, -1], middle[:, -1:].repeat(detail.TUFT_SIDES, 1), atol=1e-9)
        self.assertLess(shade[:, 0].mean(), shade[:, -1].mean())
        self.assertTrue((shade <= 1).all() and (shade > .3).all())

    def test_a_finished_tube_stays_closed_where_its_edges_meet(self):
        nu, nv = 240, 60
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        points = np.stack((0.04 * np.cos(2 * np.pi * u), 0.04 * np.sin(2 * np.pi * u), 0.06 * v), -1).reshape(-1, 3)
        i = np.arange((nu + 1) * nv).reshape(nv, nu + 1)[:, :-1].ravel()
        faces = np.vstack((np.stack((i, i + 1, i + nu + 2), 1), np.stack((i, i + nu + 2, i + nu + 1), 1)))
        for kind in ("knit", "burlap", "felt"):
            moved, colors, _ = detail.finish_points(points, faces, np.stack((u, v), -1).reshape(-1, 2), kind, scale=2)
            grid, shade = moved.reshape(nv + 1, nu + 1, 3), colors.reshape(nv + 1, nu + 1, 4)
            self.assertGreater(np.linalg.norm(moved - points, axis=1).max(), 1e-4)
            np.testing.assert_allclose(grid[:, 0], grid[:, -1], atol=1e-6)
            np.testing.assert_allclose(shade[:, 0], shade[:, -1], atol=1e-6)

    def test_soft_surfaces_know_when_a_shape_is_inside_out(self):
        u, v = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 60))
        a, h = 2 * np.pi * u, np.pi * (v - 0.5)
        ball = np.stack((np.cos(h) * np.cos(a), np.cos(h) * np.sin(a), np.sin(h)), -1) + [5, 0, 0]
        panel = np.stack((u, -0.2 * np.sin(np.pi * u), v), -1)
        self.assertFalse(detail._faces_inward(ball))
        self.assertTrue(detail._faces_inward(ball[:, ::-1]))
        self.assertNotEqual(detail._faces_inward(panel), detail._faces_inward(panel[:, ::-1]))
        self.assertFalse(detail._faces_inward(np.stack((u, 0 * u, v), -1)))  # flat: either side will do

    def test_reference_paint_stains_keep_lightness_and_damp_odd_hues(self):
        import reference_paint
        usual = np.array([0.4, 0.2, 0.1])
        np.testing.assert_allclose(reference_paint._stain(np.array([usual, usual / 2, usual * 100]), usual),
                                   [[1] * 3, [0.5] * 3, [reference_paint.MAX_STAIN] * 3], atol=1e-6)
        odd = reference_paint._stain(np.array([[0.4, 0.2, 0.4]]), usual)[0]
        self.assertGreater(odd[2], odd[0])
        self.assertLess(odd[2] / odd[0], 2.0)  # four times bluer in the picture

    def test_reference_paint_finds_the_figure_on_a_shaded_backdrop(self):
        import reference_paint
        y, x = np.mgrid[0:300, 0:200]
        backdrop = np.stack([0.75 - 0.2 * np.abs(x / 200 - 0.5) + 0.05 * y / 300] * 3, -1) * [1.0, 0.8, 0.6]
        backdrop[60:260, 70:140] = (0.3, 0.05, 0.05)
        backdrop[100:140, 90:120] = (0.70, 0.56, 0.42)  # a face in the color of the backdrop
        self.assertEqual(reference_paint.find_figure(backdrop), (70, 60, 140, 260))
        self.assertTrue(reference_paint.figure_mask(backdrop)[60:260, 70:140].all())
        with self.assertRaisesRegex(ValueError, "No figure"):
            reference_paint.find_figure(np.full((50, 50, 3), 0.5))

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

    def test_shader_dsl_parse_validate_roundtrip_and_presets(self):
        """Verify ShaderAgent-compatible DSL parsing, validation, round-trip, and presets."""
        # All built-in presets must parse and validate cleanly without Blender
        for name in sorted(shader_dsl.PRESETS):
            g = shader_dsl.preset(name)
            self.assertGreater(len(g.nodes), 2)
            self.assertGreater(len(g.links), 1)
            # Round-trip DSL -> ShaderGraph -> DSL -> ShaderGraph
            g2 = shader_dsl.ShaderGraph.from_dsl(g.to_dsl())
            self.assertEqual(set(g.nodes.keys()), set(g2.nodes.keys()))
            self.assertEqual(len(g.links), len(g2.links))
            # Subgraph renaming preserves validity
            gr = g.rename("coat_")
            self.assertEqual(gr.validate(), [])
            self.assertTrue(all(nid.startswith("coat_") for nid in gr.nodes))

        # Tunable parameter collection skips linked inputs
        g_jade = shader_dsl.preset("translucent_jade")
        tunable = {(p.node_id, p.name) for p in g_jade.collect_tunable_params()}
        self.assertIn(("bsdf", "Roughness"), tunable)
        self.assertNotIn(("bsdf", "Base Color"), tunable)

        # Unbalanced quote comment stripping stays O(n) (no regex catastrophic backtracking)
        evil = 'in Label="' + ("a" * 5000) + " # not a comment"
        self.assertEqual(shader_dsl._strip_comment(evil), evil)
        self.assertEqual(shader_dsl._strip_comment("in Scale=5.0 # trailing").strip(), "in Scale=5.0")

        # Static validator must catch cycles, dangling nodes, and unknown Blender node types
        bad_cycle = """
node a ShaderNodeMath
node b ShaderNodeMath
node out ShaderNodeOutputMaterial
link a.Value -> b.Value
link b.Value -> a.Value
link b.Value -> out.Surface
"""
        ok, errs = shader_dsl.validate_dsl(bad_cycle)
        self.assertFalse(ok)
        self.assertTrue(any("Cycle" in e for e in errs))

        bad_dangling = """
node n1 ShaderNodeTexNoise
node bsdf ShaderNodeBsdfPrincipled
node out ShaderNodeOutputMaterial
link bsdf.BSDF -> out.Surface
"""
        ok, errs = shader_dsl.validate_dsl(bad_dangling)
        self.assertFalse(ok)
        self.assertTrue(any("Dangling" in e for e in errs))

        bad_type = """
node x ShaderNodeDoesNotExist
node out ShaderNodeOutputMaterial
link x.Color -> out.Surface
"""
        ok, errs = shader_dsl.validate_dsl(bad_type)
        self.assertFalse(ok)
        self.assertTrue(any("Unknown Blender shader node type" in e for e in errs))

    def test_segment_parts_backprojection_and_label_completion(self):
        """Verify multi-view 2D-mask-to-3D-face visibility voting, island pruning, and flood-fill."""
        # Create a 2-part subdivided vertical quad strip (bottom half = part 1, top half = part 2)
        # facing -Y toward a front camera at (0, -2.5, 0.5) looking along +Y.
        xs = np.linspace(-0.3, 0.3, 9)
        zs = np.linspace(0.0, 1.0, 13)
        xx, zz = np.meshgrid(xs, zs)
        yy = np.zeros_like(xx)
        pts_grid = np.stack([xx, yy, zz], axis=-1)
        verts, faces, _ = detail.grid(pts_grid, (1.0, 1.0))
        # Ensure normals point toward -Y (camera side)
        a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        if float(np.cross(b - a, c - a)[:, 1].mean()) > 0:
            faces = faces[:, [0, 2, 1]]

        # OpenGL/Blender camera at (0, -2.5, 0.5) looking toward (0, 0, 0.5):
        # cam +X = world +X, cam +Y = world +Z, cam -Z = world +Y => cam +Z = world -Y
        c2w = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, -2.5],
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)[None, :, :]

        H = W = 256
        fovy = 40.0
        # Synthetic depth map = exact distance 2.5 m across the strip
        depths = np.full((1, H, W), 2.5, dtype=np.float64)
        # Synthetic 2D mask: top image half (row < H/2, z > 0.5) = part 2, bottom half = part 1
        masks = np.ones((1, H, W), dtype=np.int32)
        masks[0, :H // 2, :] = 2

        raw_labels = segment_parts.backproject_2d_masks_to_faces(
            verts, faces, masks, depths, c2w, fovy_deg=fovy, samples_per_face=3, depth_tol=0.05
        )
        face_z = verts[faces].mean(axis=1)[:, 2]
        self.assertTrue((raw_labels[face_z < 0.44] == 1).all())
        self.assertTrue((raw_labels[face_z > 0.56] == 2).all())

        # Inject a tiny 1-face noise island (label 9) and an unlabeled occluded strip (label 0)
        noisy = raw_labels.copy()
        low_idx = np.flatnonzero(face_z < 0.20)
        noisy[low_idx[0]] = 9
        noisy[low_idx[1:5]] = 0
        cleaned = segment_parts.complete_face_labels(
            noisy, verts, faces, min_component_ratio=0.05, adjacent_iters=32
        )
        self.assertNotIn(9, set(cleaned.tolist()), "Tiny 1-face noise island should be pruned")
        self.assertNotIn(0, set(cleaned.tolist()), "Occluded unlabeled faces should be filled")
        self.assertTrue((cleaned[low_idx] == 1).all())

    def test_rig_utils_umeyama_skin_weights_and_worker(self):
        """Verify exact Umeyama alignment, glTF top-4 skin-weight hygiene, and stdlib HTTP worker."""
        rng = np.random.default_rng(7)
        src = rng.normal(size=(64, 3))
        # Known rigid rotation + scale 1.75 + translation
        ang = np.deg2rad(37.0)
        R_true = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang),  np.cos(ang), 0.0],
            [0.0,          0.0,         1.0],
        ])
        t_true = np.array([0.4, -1.2, 0.85])
        s_true = 1.75
        tgt = (s_true * (src @ R_true.T)) + t_true

        T_est = rig_utils.umeyama_similarity(src, tgt)
        aligned = rig_utils.apply_transform(src, T_est)
        self.assertLess(float(np.abs(aligned - tgt).max()), 1e-10)

        # PCA fallback for mismatched point counts returns valid finite 4x4 transform
        T_pca = rig_utils.estimate_similarity_transform(src, tgt[:50])
        self.assertEqual(T_pca.shape, (4, 4))
        self.assertTrue(np.isfinite(T_pca).all())

        # glTF top-4 skin-weight normalization + zero-row root fallback
        raw_w = np.array([
            [0.5, 0.3, 0.15, 0.04, 0.008, 0.0002],
            [0.0, 0.0, 0.0,  0.0,  0.0,   0.0],
        ], dtype=np.float32)
        nw = rig_utils.normalize_skin_weights(raw_w, max_influences=4, min_weight=1e-3)
        self.assertTrue(np.allclose(nw.sum(axis=1), 1.0, atol=1e-6))
        self.assertLessEqual(int((nw[0] > 0).sum()), 4)
        self.assertAlmostEqual(float(nw[1, 0]), 1.0, places=6)
        # Soft top-K must eliminate rank-4 <-> rank-5 step-function cliffs
        swap_w = np.array([
            [0.30, 0.28, 0.25, 0.211, 0.209, 0.01],
            [0.30, 0.28, 0.25, 0.209, 0.211, 0.01],
        ], dtype=np.float32)
        sw = rig_utils.normalize_skin_weights(swap_w, max_influences=4, min_weight=1e-4, soft_top_k=True)
        self.assertTrue(((sw > 0).sum(axis=1) <= 4).all())
        self.assertLess(float(np.abs(sw[0] - sw[1]).max()), 0.02,
                        f"Soft top-K must stay continuous across rank-4/5 swap, got {sw}")

        # Persistent stdlib HTTP worker round-trip (ping -> call -> shutdown)
        import threading
        srv = rig_utils.BlenderWorkerServer(host="127.0.0.1", port=0)
        srv.register("double", lambda payload: {"value": payload["x"] * 2})
        host, port = srv.start_http()
        loop_t = threading.Thread(target=srv.serve_main_loop, daemon=True)
        loop_t.start()
        client = rig_utils.BlenderWorkerClient(host=host, port=port, timeout=10.0)
        pong = client.ping()
        self.assertEqual(pong["status"], "ok")
        self.assertIn("double", pong["ops"])
        res = client.call("double", {"x": 21})
        self.assertEqual(res["result"]["value"], 42)
        sd = client.shutdown()
        self.assertEqual(sd["status"], "shutting_down")
        loop_t.join(timeout=5.0)

    def test_auto_rig_categories_skeletons_skinning_and_clips(self):
        """Verify category auto-detection, all 5 skeletons, bleed-free skinning, and animation clips."""
        # 1. Category detection from geometry & part names
        quad_pts = np.array([[-0.2, -0.8, 0.0], [0.2, 0.8, 0.6]])
        self.assertEqual(auto_rig.detect_category(quad_pts), "quadruped")
        prop_pts = np.array([[-0.2, -0.2, 0.0], [0.2, 0.2, 0.25]])
        self.assertEqual(auto_rig.detect_category(prop_pts), "prop")
        self.assertEqual(auto_rig.detect_category(prop_pts, ["Penguin_Wing_L", "Penguin_Body"]), "avian")
        self.assertEqual(auto_rig.detect_category(prop_pts, ["Basil_HeadAndEars", "Basil_Boots"]), "biped_ears")
        self.assertNotEqual(auto_rig.detect_category(prop_pts, ["Brass_Gear", "Beard"]), "biped_ears")

        # Standing humanoid box-like point cloud with leg split and solid crown
        rng = np.random.default_rng(19)
        legs_l = rng.uniform([0.06, -0.08, 0.0], [0.16, 0.08, 0.45], (200, 3))
        legs_r = rng.uniform([-0.16, -0.08, 0.0], [-0.06, 0.08, 0.45], (200, 3))
        torso = rng.uniform([-0.24, -0.10, 0.45], [0.24, 0.10, 0.82], (300, 3))
        head = rng.uniform([-0.10, -0.10, 0.82], [0.10, 0.10, 1.00], (200, 3))
        hum_pts = np.vstack([legs_l, legs_r, torso, head])
        self.assertEqual(auto_rig.detect_category(hum_pts), "humanoid")

        # 2. All 5 skeleton archetypes fit validly and generate non-empty animation clips
        for cat in auto_rig.CATEGORIES:
            pts = quad_pts if cat == "quadruped" else (prop_pts if cat == "prop" else hum_pts)
            skel = auto_rig.fit_skeleton(pts, category=cat)
            self.assertEqual(skel.category, cat)
            self.assertEqual(len(skel.bone_names), len(skel.parents))
            self.assertEqual(skel.parents[0], -1)
            for i, p in enumerate(skel.parents):
                self.assertLess(p, i, f"Parent index {p} must precede bone {i} in {cat}")
            for clip in auto_rig.ALL_CLIPS[cat]:
                end_f, kfs = auto_rig.generate_clip_keyframes(cat, clip)
                self.assertGreaterEqual(end_f, 12)
                self.assertGreater(len(kfs), 0)
                for bname in kfs:
                    self.assertIn(bname, skel.bone_names)

        # 3. Bleed-free anatomical skinning: left leg (+X) must have 0 weight on right-leg (-X) bones
        skel_h = auto_rig.fit_skeleton(hum_pts, category="humanoid")
        w = auto_rig.compute_capsule_skin_weights(hum_pts, skel_h, max_influences=4)
        self.assertEqual(w.shape, (len(hum_pts), len(skel_h.bone_names)))
        self.assertTrue(np.allclose(w.sum(axis=1), 1.0, atol=1e-5))
        self.assertTrue(((w > 0).sum(axis=1) <= 4).all())
        right_leg_cols = [i for i, r in enumerate(skel_h.regions) if r == "leg_R"]
        self.assertAlmostEqual(float(w[:200, right_leg_cols].max()), 0.0, places=6)

        # 4. Part-bounds exact seam calibration & smooth collar/shoulder pinning
        pbounds = {
            "Mascot_HeadAndEars": ([-0.19, -0.15, 0.593], [0.19, 0.15, 0.980]),
            "Mascot_Overalls":    ([-0.22, -0.15, 0.143], [0.22, 0.15, 0.595]),
            "Mascot_SweaterSleeves": ([-0.20, -0.12, 0.424], [0.20, 0.12, 0.597]),
            "Mascot_OvenMitts":   ([-0.24, -0.10, 0.263], [0.24, 0.10, 0.426]),
            "Mascot_Boots":       ([-0.17, -0.12, 0.000], [0.17, 0.12, 0.147]),
        }
        skel_pb = auto_rig.fit_skeleton(hum_pts, category="biped_ears", part_bounds=pbounds)
        bmap = {b: i for i, b in enumerate(skel_pb.bone_names)}
        self.assertAlmostEqual(float(skel_pb.heads[bmap["neck"], 2]), 0.594, places=3)
        self.assertAlmostEqual(float(skel_pb.tails[bmap["upper_arm_L"], 2]), 0.424, places=3)
        # Chin vertex at z=0.595 on HeadAndEars must receive smooth chest anchor (> 0.25) to prevent throat split
        chin_pt = np.array([[0.0, -0.05, 0.595], [0.08, 0.0, 0.920]])
        w_head = auto_rig.compute_capsule_skin_weights(chin_pt, skel_pb, part_hint="Mascot_HeadAndEars")
        w_torso = auto_rig.compute_capsule_skin_weights(chin_pt, skel_pb, part_hint="Mascot_Overalls")
        # Seam-Continuity Theorem: touching modular parts at identical 3D coordinates MUST receive identical weights!
        self.assertTrue(np.allclose(w_head, w_torso, atol=1e-6))
        self.assertGreater(float(w_head[0, bmap["chest"]]), 0.15)
        # Inner sleeve socket vertex must stay anchored to chest+shoulder with zero discontinuity vs Overalls
        sh_pt = skel_pb.heads[bmap["shoulder_R"]][None, :]
        w_sl = auto_rig.compute_capsule_skin_weights(sh_pt, skel_pb, part_hint="Mascot_SweaterSleeves")
        w_ov = auto_rig.compute_capsule_skin_weights(sh_pt, skel_pb, part_hint="Mascot_Overalls")
        self.assertTrue(np.allclose(w_sl, w_ov, atol=1e-6))
        self.assertGreater(float(w_sl[0, bmap["chest"]] + w_sl[0, bmap["shoulder_R"]]), 0.45)
        # Spatial Lipschitz continuity across arm/torso/hip boundary (no 1mm step-function cliffs!)
        probe_a = np.array([[-0.174, -0.092, 0.291], [0.0005, -0.010, 0.204], [0.135, -0.059, 0.372]])
        probe_b = probe_a + np.array([[0.001, 0.0, 0.0], [-0.001, 0.0, 0.0], [0.001, 0.0, 0.0]])
        wa = auto_rig.compute_capsule_skin_weights(probe_a, skel_pb)
        wb = auto_rig.compute_capsule_skin_weights(probe_b, skel_pb)
        self.assertLess(float(np.abs(wa - wb).max()), 0.05,
                        f"1mm displacement caused skin-weight cliff: max diff={float(np.abs(wa - wb).max()):.4f}")

        # 5. Automatic hanging-accessory weight isolation (satchel/bag -> torso only; braid/bow -> head only)
        arm_cols = [i for i, r in enumerate(skel_pb.regions) if r.startswith("arm_")]
        leg_cols = [i for i, r in enumerate(skel_pb.regions) if r.startswith("leg_")]
        torso_cols = [i for i, r in enumerate(skel_pb.regions) if r == "torso"]
        head_cols = [i for i, r in enumerate(skel_pb.regions) if r == "head"]
        under_arm_pt = np.array([[-0.18, -0.06, 0.36], [-0.15, 0.14, 0.34]])
        w_satchel = auto_rig.compute_capsule_skin_weights(
            under_arm_pt, skel_pb, part_hint="10_Leather_Satchel_And_Strap"
        )
        self.assertAlmostEqual(float(w_satchel[:, arm_cols + leg_cols].max()), 0.0, places=6)
        self.assertTrue(np.allclose(w_satchel[:, torso_cols].sum(axis=1), 1.0, atol=1e-5))
        w_braid = auto_rig.compute_capsule_skin_weights(
            under_arm_pt, skel_pb, part_hint="06_Hair_Back_Braid"
        )
        self.assertAlmostEqual(float(w_braid[:, arm_cols + leg_cols].max()), 0.0, places=6)
        self.assertTrue(np.allclose(w_braid[:, head_cols].sum(axis=1), 1.0, atol=1e-5))
        # Waist-tied apron bow must remain torso-anchored (not misclassified as a hair bow)
        w_apron_bow = auto_rig.compute_capsule_skin_weights(
            under_arm_pt, skel_pb, part_hint="Basil_ApronTieBow"
        )
        self.assertTrue(np.allclose(w_apron_bow[:, torso_cols].sum(axis=1), 1.0, atol=1e-5))

        # 6. Lower-Z arm floor gate: flared coat-skirt hem below resting hand must get 0 arm weight,
        #    while the actual hand vertex at hand Z keeps strong arm weight (seam-continuous!)
        ha_R = bmap["hand_R"]
        z_ha_R = min(float(skel_pb.heads[ha_R, 2]), float(skel_pb.tails[ha_R, 2]))
        x_ha_R = float(skel_pb.tails[ha_R, 0])
        skirt_vs_hand = np.array([
            [x_ha_R, 0.0, z_ha_R - 0.10],  # flared coat hem well below resting hand
            [x_ha_R, 0.0, z_ha_R + 0.01],  # actual right hand vertex
        ])
        w_sh = auto_rig.compute_capsule_skin_weights(skirt_vs_hand, skel_pb, part_hint="08_Teal_Coat")
        self.assertAlmostEqual(float(w_sh[0, arm_cols].sum()), 0.0, places=5)
        self.assertGreater(float(w_sh[1, arm_cols].sum()), 0.85)

    def test_ears_at_the_side_of_the_head_are_human_and_others_are_animal(self):
        cases = (
            # head bottom, head top, ear bottom, ear top, figure top, category
            ("doll", 0.60, 1.00, 0.68, 0.80, 1.00, "humanoid"),
            ("adult", 1.50, 1.86, 1.62, 1.72, 1.86, "humanoid"),
            ("upright", 0.60, 0.85, 0.80, 1.00, 1.00, "biped_ears"),
            ("upright under a tall hat", 0.60, 0.85, 0.80, 1.00, 1.40, "biped_ears"),
            ("floppy", 0.60, 1.00, 0.60, 0.89, 1.00, "biped_ears"),
            ("long, set low", 0.60, 1.00, 0.45, 0.80, 1.00, "biped_ears"),
        )
        for name, head_low, head_top, ear_low, ear_top, top, expected in cases:
            with self.subTest(name):
                bounds = {
                    "Head": ((-0.15, -0.1, head_low), (0.15, 0.1, head_top)),
                    "Ear_L": ((0.1, -0.02, ear_low), (0.18, 0.02, ear_top)),
                }
                points = np.array([[-0.2, -0.1, 0.0], [0.2, 0.1, top]])
                self.assertEqual(auto_rig.detect_category(points, list(bounds), bounds), expected)

    def test_hair_ornaments_are_not_animal_ears(self):
        body = np.array([[x, 0.0, z] for x in np.linspace(-0.2, 0.2, 9) for z in np.linspace(0.0, 0.8, 30)])
        peaks = np.array([[sign * x, 0.0, z] for sign in (-1, 1) for x in (0.1, 0.15) for z in np.linspace(0.85, 1.0, 10)])
        points = np.concatenate([body, peaks])
        self.assertEqual(auto_rig.detect_category(points, ["Head", "Hair", "Body"]), "humanoid")
        self.assertEqual(auto_rig.detect_category(points, ["Head", "Body"]), "biped_ears")
        # A tuft of hair between two ears does not make them hair.
        bounds = {"Hair_Tuft": ((-0.03, 0.0, 0.8), (0.03, 0.0, 0.9)), "Lop_L": ((0.1, 0.0, 0.85), (0.15, 0.0, 1.0))}
        self.assertEqual(auto_rig.detect_category(points, list(bounds), bounds), "biped_ears")

    def test_ears_are_told_apart_without_a_head_part(self):
        for name, low, high, expected in (
            ("human", 0.68, 0.80, "humanoid"), ("upright", 0.80, 1.00, "biped_ears"), ("floppy", 0.60, 0.89, "biped_ears"),
        ):
            with self.subTest(name):
                bounds = {"Body": ((-0.2, -0.1, 0.0), (0.2, 0.1, 1.0)), "Ear_L": ((0.1, -0.02, low), (0.18, 0.02, high))}
                points = np.array([[-0.2, -0.1, 0.0], [0.2, 0.1, 1.0]])
                self.assertEqual(auto_rig.detect_category(points, list(bounds), bounds), expected)

    def test_hip_joint_is_inside_the_top_of_the_legs(self):
        bounds = {
            "Head": ((-0.2, -0.1, 0.6), (0.2, 0.1, 1.0)),
            "Trousers": ((-0.15, -0.1, 0.05), (0.15, 0.1, 0.35)),
            "Boots": ((-0.15, -0.1, 0.0), (0.15, 0.1, 0.1)),
        }
        points = np.array([corner for pair in bounds.values() for corner in pair])

        def joints(part_bounds):
            skel = auto_rig.fit_skeleton(points, category="humanoid", part_bounds=part_bounds)
            return [float(skel.heads[skel.bone_names.index(b), 2]) for b in ("foot_L", "shin_L", "thigh_L", "spine", "chest")]

        found = joints(bounds)
        self.assertEqual(found, sorted(found))
        self.assertTrue(0.25 < found[2] < 0.35, found)
        # "Legend" is not a leg, and boots that cover the legs hide where they start.
        badge = {name: box for name, box in bounds.items() if name != "Trousers"}
        self.assertEqual(joints({**badge, "Legend_Badge": ((-0.1, -0.1, 0.28), (0.1, 0.1, 0.32))}), joints(badge))
        tall = joints({**bounds, "Boots": ((-0.15, -0.1, 0.0), (0.15, 0.1, 0.38))})
        self.assertEqual(tall, sorted(tall))
        # A leg warmer is not where a leg starts.
        warmer = {"Head": bounds["Head"], "Boots": bounds["Boots"]}
        self.assertEqual(joints({**warmer, "LegWarmer": ((-0.15, -0.1, 0.05), (0.15, 0.1, 0.2))}), joints(warmer))

    def test_skeleton_stays_centered_when_one_part_sticks_out_sideways(self):
        bounds = {
            "Head": ((-0.15, -0.1, 0.6), (0.15, 0.1, 1.0)),
            "Hand_L": ((0.17, -0.05, 0.3), (0.22, 0.05, 0.4)),
            "Hand_R": ((-0.22, -0.05, 0.3), (-0.17, 0.05, 0.4)),
            "Boot_L": ((0.02, -0.1, 0.0), (0.12, 0.1, 0.1)),
            "Boot_R": ((-0.12, -0.1, 0.0), (-0.02, 0.1, 0.1)),
            "Scarf": ((-0.40, -0.1, 0.5), (0.12, 0.1, 0.6)),
        }
        points = np.array([corner for pair in bounds.values() for corner in pair])
        skel = auto_rig.fit_skeleton(points, category="humanoid", part_bounds=bounds)
        self.assertAlmostEqual(float(skel.heads[0, 0]), 0.0, places=6)

    def test_skeleton_of_a_one_piece_figure_ignores_a_staff_and_a_raised_arm(self):
        def tube(x, low, high, half_width):
            z = np.linspace(low, high, 60)
            across = np.linspace(-half_width, half_width, 12)
            return np.array([(x + a, 0.05 * i, h) for h in z for a in across for i in (-1, 1)])
        body = [tube(0, 0.8, 1.8, 0.2), tube(0.12, 0, 0.85, 0.08), tube(-0.12, 0, 0.85, 0.08)]
        for extra in (tube(0.6, 0, 2.0, 0.02), tube(0.5, 1.5, 1.9, 0.06)):
            points = np.vstack([*body, extra])
            box = {"Body": (points.min(axis=0), points.max(axis=0))}
            skel = auto_rig.fit_skeleton(points, category="humanoid", part_bounds=box)
            self.assertAlmostEqual(float(skel.heads[0, 0]), 0.0, delta=0.01)

    def test_long_hair_in_the_head_part_keeps_the_shoulders_up(self):
        points = np.random.default_rng(0).uniform((-0.45, -0.1, 0.0), (0.45, 0.1, 1.5), (4000, 3))
        hair = np.random.default_rng(1).uniform((-0.15, -0.1, 0.9), (0.15, 0.1, 1.86), (2000, 3))
        parts = {name: (p.min(axis=0), p.max(axis=0)) for name, p in (("Body", points), ("Head", hair))}
        skel = auto_rig.fit_skeleton(np.vstack([points, hair]), category="humanoid", part_bounds=parts)
        self.assertGreater(float(skel.heads[skel.bone_names.index("upper_arm_L"), 2]), 1.25)

    def test_skeleton_of_a_coarse_figure_is_not_centered_on_a_dense_accessory(self):
        rng = np.random.default_rng(0)
        ball = rng.normal(size=(400, 3))
        ball = 0.12 * ball / np.linalg.norm(ball, axis=1, keepdims=True) + (0.5, 0, 0.8)
        height = np.linspace(0, 1.8, 400)
        staff = np.array([(0.55 + dx, dy, z) for z in height for dx in (-0.02, 0.02) for dy in (-0.02, 0.02)])
        for lean in (0.0, 0.01):  # corners exactly in columns, and corners in narrow groups
            body = np.array([(x + lean * i, y, z) for x in (-0.2, 0.2) for i, y in enumerate((-0.1, 0.1))
                             for z in np.linspace(0, 1.8, 40)])
            for prop in (ball, staff, staff[(staff[:, 2] > 0.6) & (staff[:, 2] < 1.6)]):
                points = np.vstack([body, prop])
                lone_ends = [np.percentile(points[:, 0], q) for q in (3.0, 97.0)]
                skel = auto_rig.fit_skeleton(points, category="humanoid")
                # Never further off than taking the outline of everything together.
                self.assertLess(abs(float(skel.heads[0, 0])), abs(sum(lone_ends)) / 2 + 0.02)

    def test_skeleton_stays_centered_when_limbs_are_modeled_on_one_side_only(self):
        bounds = {
            "Head": ((-0.15, -0.1, 0.6), (0.15, 0.1, 1.0)),
            "Torso": ((-0.15, -0.1, 0.0), (0.15, 0.1, 0.6)),
            "Arm_L": ((0.15, -0.05, 0.3), (0.35, 0.05, 0.5)),
            "Hand_L": ((0.35, -0.05, 0.3), (0.45, 0.05, 0.4)),
        }
        points = np.array([corner for pair in bounds.values() for corner in pair])
        skel = auto_rig.fit_skeleton(points, category="humanoid", part_bounds=bounds)
        self.assertAlmostEqual(float(skel.heads[0, 0]), 0.0, places=6)

    def test_segment_parts_uv_seam_weld_and_spatial_knn_hardening(self):
        """Verify UV-seam-welded adjacency, locked_labels preservation, and 3D k-NN speckle cleanup."""
        # Build a 12x12 triangulated grid split down the middle along a duplicated-vertex UV seam
        nx, ny = 12, 12
        verts = []
        faces = []
        # Left half x in [0, 6] and right half x in [6, 12] with SEPARATE vertex indices at x=6 (UV seam!)
        def _add_half(x0, x1):
            base = len(verts)
            cols = x1 - x0 + 1
            for j in range(ny + 1):
                for i in range(x0, x1 + 1):
                    verts.append([i * 0.01, j * 0.01, 0.0])
            for j in range(ny):
                for i in range(x1 - x0):
                    a = base + j * cols + i
                    b = a + 1
                    c = a + cols
                    d = c + 1
                    faces.append([a, b, d])
                    faces.append([a, d, c])
        _add_half(0, 6)
        _add_half(6, 12)
        v = np.asarray(verts, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int32)
        centroids = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0

        # Raw index adjacency splits along x=0.06 UV seam (2 components); welded adjacency unites into 1!
        all_one = np.ones(len(f), dtype=np.int32)
        adj_raw = segment_parts.build_face_adjacency(f)
        adj_weld = segment_parts.build_face_adjacency(f, vertices=v, weld_eps=1e-4)
        self.assertEqual(len(segment_parts.label_components(all_one, adj_raw)), 2)
        self.assertEqual(len(segment_parts.label_components(all_one, adj_weld)), 1)

        # Construct diagonal hairline (y > 0.08 + 0.25*x -> hair=2, else face=1), plus tiny locked eye=3
        labels = np.where(centroids[:, 1] > 0.08 + 0.25 * centroids[:, 0], 2, 1).astype(np.int32)
        eye_mask = np.linalg.norm(centroids[:, :2] - np.array([0.04, 0.045]), axis=1) < 0.011
        labels[eye_mask] = 3
        eye_count_orig = int((labels == 3).sum())
        self.assertGreater(eye_count_orig, 0)

        # Locked micro-part (eye=3) must survive complete_face_labels even with large min_component_ratio
        comp_out = segment_parts.complete_face_labels(
            labels, v, f, min_component_ratio=0.10, locked_labels=(3,)
        )
        self.assertEqual(int((comp_out == 3).sum()), eye_count_orig)

        # Inject shadowed stitch-valley speckles (hair=2 inside face=1) and stray highlight flecks (face=1 in hair=2)
        noisy = labels.copy()
        freckle_a = np.argmin(np.linalg.norm(centroids[:, :2] - np.array([0.085, 0.045]), axis=1))
        freckle_b = np.argmin(np.linalg.norm(centroids[:, :2] - np.array([0.025, 0.105]), axis=1))
        noisy[freckle_a] = 2  # dark hair speck inside face
        noisy[freckle_b] = 1  # bright skin speck inside hair bangs

        pre_qa = segment_parts.audit_label_cleanliness(noisy, v, f, k=16, speckle_consensus=0.70, locked_labels=(3,))
        self.assertGreaterEqual(pre_qa["speckle_count"], 2)
        self.assertFalse(pre_qa["passed"])

        cleaned = segment_parts.refine_labels_spatial_knn(
            noisy, v, f, k_values=(16,), consensus=0.62, passes=2, locked_labels=(3,)
        )
        # Both speckles removed, locked eye untouched, diagonal hairline preserved!
        self.assertEqual(int(cleaned[freckle_a]), 1)
        self.assertEqual(int(cleaned[freckle_b]), 2)
        self.assertEqual(int((cleaned == 3).sum()), eye_count_orig)
        post_qa = segment_parts.audit_label_cleanliness(cleaned, v, f, k=16, speckle_consensus=0.70, locked_labels=(3,))
        self.assertEqual(post_qa["speckle_count"], 0)
        self.assertTrue(post_qa["passed"])


    def test_phase1_heat_diffusion_skinning_and_numpy_cg_parity(self):
        import builtins
        import auto_rig

        verts = []
        faces = []

        def _add_sheet(x_pos, z0, z1, y0, y1, nx=4, nz=6):
            base = len(verts)
            for iz in range(nz + 1):
                for iy in range(nx + 1):
                    y = y0 + (y1 - y0) * iy / nx
                    z = z0 + (z1 - z0) * iz / nz
                    verts.append([x_pos, y, z])
            cols = nx + 1
            for iz in range(nz):
                for iy in range(nx):
                    a = base + iz * cols + iy
                    b = a + 1
                    c = a + cols
                    d = c + 1
                    faces.append([a, b, d])
                    faces.append([a, d, c])

        _add_sheet(-0.14, 0.2, 0.8, -0.05, 0.05)
        _add_sheet(0.14, 0.2, 0.8, -0.05, 0.05)
        v = np.asarray(verts, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int32)

        bbox_v = np.array([[-0.20, -0.10, 0.0], [0.20, 0.10, 1.0]], dtype=np.float64)
        skel = auto_rig.fit_skeleton(bbox_v, category="humanoid")
        w_scipy = auto_rig.compute_heat_diffusion_skin_weights(v, f, skel, max_influences=4)
        self.assertEqual(w_scipy.shape, (len(v), len(skel.bone_names)))
        np.testing.assert_allclose(w_scipy.sum(axis=1), 1.0, atol=1e-4)
        self.assertTrue(np.all((w_scipy > 1e-6).sum(axis=1) <= 4))

        # Force pure-NumPy CG fallback by blocking scipy import and verify tight numerical parity
        real_import = builtins.__import__

        def _block_scipy(name, *args, **kwargs):
            if name == "scipy" or name.startswith("scipy."):
                raise ImportError("blocked for CG fallback test")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = _block_scipy
        try:
            w_cg = auto_rig.compute_heat_diffusion_skin_weights(v, f, skel, max_influences=4)
        finally:
            builtins.__import__ = real_import

        self.assertEqual(w_cg.shape, w_scipy.shape)
        np.testing.assert_allclose(w_cg.sum(axis=1), 1.0, atol=1e-4)
        self.assertLess(float(np.max(np.abs(w_cg - w_scipy))), 1e-3)

    def test_phase1_two_bone_ik_and_foot_grounding(self):
        import math
        import auto_rig

        L1, L2 = 0.25, 0.24
        hip = np.array([0.0, 0.0, 0.49])
        knee = np.array([0.0, 0.0, 0.24])
        ankle = np.array([0.0, 0.0, 0.0])
        target = np.array([0.0, -0.10, 0.08])
        hip_deg, knee_deg = auto_rig.solve_two_bone_ik(hip, knee, ankle, target)
        self.assertLess(knee_deg, -5.0)  # negative X bends knee backward cleanly
        th = math.radians(hip_deg)
        tk = math.radians(hip_deg + knee_deg)
        knee_p = hip + np.array([0.0, -math.sin(th) * L1, -math.cos(th) * L1])
        ankle_p = knee_p + np.array([0.0, -math.sin(tk) * L2, -math.cos(tk) * L2])
        self.assertLess(float(np.linalg.norm(ankle_p - target)), 1e-5)

        bbox_v = np.array([[-0.25, -0.15, 0.0], [0.25, 0.15, 1.0]], dtype=np.float64)
        skel = auto_rig.fit_skeleton(bbox_v, category="humanoid")
        # Feed a keyframe where hips dip heavily (-0.08m) so feet penetrate the floor;
        # apply_foot_grounding_ik must lift hips / flex knees so Z >= floor_z.
        raw_kf = {
            "hips": [(1, (0.0, 0.0, -0.08), (0.0, 0.0, 0.0))],
            "thigh_L": [(1, (0.0, 0.0, 0.0), (15.0, 0.0, 0.0))],
            "shin_L": [(1, (0.0, 0.0, 0.0), (-5.0, 0.0, 0.0))],
            "thigh_R": [(1, (0.0, 0.0, 0.0), (-10.0, 0.0, 0.0))],
            "shin_R": [(1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))],
        }
        grounded = auto_rig.apply_foot_grounding_ik(skel, raw_kf, frame_end=24, floor_z=0.0)
        self.assertGreater(grounded["hips"][0][1][2], -0.08)

    def test_character_axes_map_to_bone_axes(self):
        import auto_rig

        def rot(axis, deg):
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            i, j = [(1, 2), (2, 0), (0, 1)][axis]
            m = np.eye(3)
            m[i, i] = m[j, j] = c
            m[i, j], m[j, i] = -s, s
            return m

        angles = (20.0, -35.0, 300.0)
        want = rot(2, angles[2]) @ rot(1, angles[1]) @ rot(0, angles[0])
        for tail in ((0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)):
            frame = auto_rig.bone_rest_frame((0, 0, 0), tail)
            self.assertAlmostEqual(float(np.linalg.det(frame)), 1.0, places=9)
            order, axes, signs = auto_rig.character_axis_map(frame)
            local = auto_rig.to_bone_euler(angles, axes, signs)
            basis = np.eye(3)
            for name in order:
                k = "XYZ".index(name)
                basis = rot(k, local[k]) @ basis
            np.testing.assert_allclose(frame @ basis @ frame.T, want, atol=1e-9)
        # Yaw keeps its full turn instead of wrapping at 180 degrees.
        order, axes, signs = auto_rig.character_axis_map(auto_rig.bone_rest_frame((0, 0, 0), (0, 0, 1)))
        self.assertEqual(auto_rig.to_bone_euler((0.0, 0.0, 360.0), axes, signs), (0.0, 360.0, 0.0))

    def test_nearest_within_matches_brute_force(self):
        import auto_rig

        rng = np.random.default_rng(5)
        a, b = rng.uniform(-0.05, 0.05, (700, 3)), rng.uniform(-0.05, 0.05, (900, 3))
        radius = 0.006
        dist, idx = auto_rig.nearest_within(a, b, radius)
        full = np.linalg.norm(a[:, None] - b[None], axis=2)
        hit = full.min(axis=1) <= radius
        self.assertTrue(0 < hit.sum() < len(a))
        np.testing.assert_array_equal(np.isfinite(dist), hit)
        np.testing.assert_allclose(dist[hit], full.min(axis=1)[hit], atol=1e-12)
        np.testing.assert_array_equal(idx[hit], full.argmin(axis=1)[hit])

    def test_phase1_secondary_spring_and_physics_qa(self):
        import auto_rig

        t = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        driver = 0.08 * np.sin(t)
        resp = auto_rig.simulate_damped_spring_chain(
            driver, fps=24.0, natural_freq_hz=2.4, damping_ratio=0.42, coupling=0.45, periodic=True
        )
        self.assertEqual(resp.shape, driver.shape)
        self.assertTrue(np.all(np.isfinite(resp)))
        self.assertGreater(float(np.max(np.abs(resp))), 0.002)
        self.assertLess(float(np.max(np.abs(resp))), 5.0)

        bbox_v = np.array([[-0.22, -0.15, 0.0], [0.22, 0.15, 1.0]], dtype=np.float64)
        skel = auto_rig.fit_skeleton(bbox_v, category="biped_ears")
        _fe0, kf_plain = auto_rig.generate_clip_keyframes(
            "biped_ears", "Jump", skel=skel, ground_feet=True, secondary_physics=False
        )
        _fe1, kf_spring = auto_rig.generate_clip_keyframes(
            "biped_ears", "Jump", skel=skel, ground_feet=True, secondary_physics=True
        )
        self.assertIn("ear_L", kf_spring)
        self.assertIn("ear_R", kf_spring)
        ear_plain = np.array([k[2] for k in kf_plain["ear_L"]])
        ear_spring = np.array([k[2] for k in kf_spring["ear_L"]])
        self.assertGreater(float(np.max(np.abs(ear_spring - ear_plain))), 0.1)

        v_clean_a = np.array([[0.0, 0.0, 0.05], [0.05, 0.0, 0.05], [0.0, 0.05, 0.05]])
        v_clean_b = np.array([[0.20, 0.0, 0.05], [0.25, 0.0, 0.05], [0.20, 0.05, 0.05]])
        rest_parts = {"arm": v_clean_a, "satchel": v_clean_b}
        qa_ok = auto_rig.audit_pose_physics(rest_parts, rest_parts, floor_z=0.0)
        self.assertEqual(qa_ok["max_floor_penetration_mm"], 0.0)
        self.assertEqual(qa_ok["collision_vertex_count"], 0)

        v_bad_a = np.array([[0.0, 0.0, -0.015], [0.20, 0.0, 0.05], [0.201, 0.0, 0.05]])
        qa_bad = auto_rig.audit_pose_physics(rest_parts, {"arm": v_bad_a, "satchel": v_clean_b}, floor_z=0.0)
        self.assertGreater(qa_bad["max_floor_penetration_mm"], 10.0)
        self.assertGreaterEqual(qa_bad["collision_vertex_count"], 2)

    def test_phase2_multimodal_mrf_respects_roughness_boundary_and_locks(self):
        import segment_parts

        nx, ny = 10, 8
        verts = [[i * 0.01, j * 0.01, 0.0] for j in range(ny + 1) for i in range(nx + 1)]
        faces = []
        for j in range(ny):
            for i in range(nx):
                a = j * (nx + 1) + i
                b = a + 1
                c = a + (nx + 1)
                d = c + 1
                faces.append([a, b, d])
                faces.append([a, d, c])
        v = np.asarray(verts, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int32)
        cent = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0

        gt = np.where(cent[:, 0] < 0.05, 1, 2).astype(np.int32)
        stud_idx = int(np.argmin(np.linalg.norm(cent[:, :2] - np.array([0.075, 0.04]), axis=1)))
        gt[stud_idx] = 3

        face_rgb = np.full((len(f), 3), 0.35, dtype=np.float64)
        face_rough = np.where(gt == 1, 0.92, np.where(gt == 2, 0.32, 0.20)).astype(np.float64)
        face_metal = np.where(gt == 3, 1.0, 0.0).astype(np.float64)

        noisy = gt.copy()
        sp1 = int(np.argmin(np.linalg.norm(cent[:, :2] - np.array([0.025, 0.04]), axis=1)))
        sp2 = int(np.argmin(np.linalg.norm(cent[:, :2] - np.array([0.085, 0.06]), axis=1)))
        noisy[sp1] = 2
        noisy[sp2] = 1

        refined = segment_parts.refine_labels_multimodal_mrf(
            noisy,
            v,
            f,
            face_rgb=face_rgb,
            face_roughness=face_rough,
            face_metallic=face_metal,
            locked_labels=(3,),
        )
        self.assertEqual(int(refined[sp1]), 1)
        self.assertEqual(int(refined[sp2]), 2)
        self.assertEqual(int(refined[stud_idx]), 3)
        self.assertTrue(np.array_equal(refined, gt))

    def test_phase2_contact_bridge_severing_and_watertight_capping(self):
        import segment_parts

        def _make_box(cx, cy, cz, sx, sy, sz):
            hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
            bv = np.array([
                [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
            ], dtype=np.float64)
            bf = np.array([
                [0, 2, 1], [0, 3, 2],
                [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4],
                [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3],
                [1, 2, 6], [1, 6, 5],
            ], dtype=np.int32)
            return bv, bf

        va, fa = _make_box(0.0, 0.0, 0.0, 0.10, 0.10, 0.10)
        vb, fb = _make_box(0.10, 0.0, 0.0, 0.10, 0.10, 0.10)
        v = np.vstack([va, vb])
        f = np.vstack([fa, fb + len(va)])
        lbl = np.array([1] * len(fa) + [2] * len(fb), dtype=np.int32)

        det = segment_parts.detect_fused_contact_bridges(v, f, lbl, part_a=1, part_b=2, clearance=0.015)
        self.assertGreater(det["welded_face_count"], 0)
        self.assertEqual(det["min_clearance_mm"], 0.0)

        res = segment_parts.sever_contact_and_recess(
            v, f, lbl, part_a=1, part_b=2, clearance=0.015, recess_dist=0.008, cap_holes=True
        )
        self.assertGreater(res["removed_bridge_faces"], 0)
        self.assertGreaterEqual(res["loops_capped_a"], 1)
        self.assertGreater(res["after_clearance_mm"], res["before_clearance_mm"])

        va_out, fa_out = res["part_a_mesh"]
        edge_set = set()
        for tri in fa_out:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            edge_set.update({(a, b), (b, c), (c, a)})
        open_edges = [(a, b) for (a, b) in edge_set if (b, a) not in edge_set]
        self.assertEqual(len(open_edges), 0)

    def test_phase3_surfaces_16bit_normal_height_and_tangent_flow(self):
        from PIL import Image
        import surfaces

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "wool16"
            surfaces.generate(
                out, "wool", 512, 1803, bit_depth=16, export_height=True, export_tangent=True
            )
            self.assertTrue((out / "normal.png").is_file())
            self.assertTrue((out / "height.png").is_file())
            self.assertTrue((out / "tangent.png").is_file())
            self.assertEqual(surfaces.read_png_header(out / "normal.png"), (256, 256, 16, 2))
            self.assertEqual(surfaces.read_png_header(out / "height.png"), (256, 256, 16, 0))
            with Image.open(out / "tangent.png") as tim:
                self.assertEqual(tim.size, (256, 256))
                self.assertEqual(tim.mode, "RGB")

            u = np.linspace(0.0, 1.0, 32, endpoint=False)[None, :]
            v = np.linspace(0.0, 1.0, 32, endpoint=False)[:, None]
            for kind in ("wool", "brushed", "wood", "burlap", "felt"):
                tx, ty = surfaces.tangent_flow(kind, u, v, 1803)
                mag = np.sqrt(tx * tx + ty * ty)
                np.testing.assert_allclose(mag, 1.0, atol=1e-5)

    def test_phase3_glb_realtime_optimizer_webp_roundtrip(self):
        import io
        from PIL import Image
        import retopo_bake

        rng = np.random.default_rng(42)
        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32).tobytes()
        idx = np.array([0, 1, 2], dtype=np.uint16).tobytes()
        pad_idx = idx + b"\x00\x00"

        def _make_png_bytes(mode, size=512):
            arr = rng.integers(0, 255, size=(size, size, 4 if mode == "RGBA" else 3), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr, mode=mode).save(buf, format="PNG")
            return buf.getvalue()

        col_png = _make_png_bytes("RGBA", 512)
        nrm_png = _make_png_bytes("RGB", 512)

        bin_blob = bytearray()
        bvs = []

        def _append_bv(payload):
            pad = (4 - (len(bin_blob) % 4)) % 4
            bin_blob.extend(b"\x00" * pad)
            off = len(bin_blob)
            bin_blob.extend(payload)
            bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(payload)})
            return len(bvs) - 1

        bv_pos = _append_bv(pos)
        bv_idx = _append_bv(pad_idx)
        bv_col = _append_bv(col_png)
        bv_nrm = _append_bv(nrm_png)

        doc = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(bin_blob)}],
            "bufferViews": bvs,
            "accessors": [
                {"bufferView": bv_pos, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
                {"bufferView": bv_idx, "componentType": 5123, "count": 3, "type": "SCALAR"},
            ],
            "images": [
                {"name": "albedo", "mimeType": "image/png", "bufferView": bv_col},
                {"name": "normal", "mimeType": "image/png", "bufferView": bv_nrm},
            ],
            "textures": [{"source": 0}, {"source": 1}],
            "materials": [{
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                "normalTexture": {"index": 1},
            }],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}],
            "scene": 0,
        }

        with tempfile.TemporaryDirectory() as td:
            in_glb = Path(td) / "hero.glb"
            out_glb = Path(td) / "realtime.glb"
            retopo_bake._write_glb(in_glb, doc, bytes(bin_blob))

            pre = retopo_bake.inspect_glb_stats(in_glb)
            self.assertEqual(pre["triangles"], 1)
            self.assertEqual(pre["images"][0]["size"], [512, 512])

            res = retopo_bake.optimize_glb_realtime(
                in_glb, out_glb, max_dim=128, image_format="webp", quality=82, normal_quality=94
            )
            self.assertTrue(res["used_webp"])
            self.assertGreater(res["reduction_pct"], 80.0)

            post = retopo_bake.inspect_glb_stats(out_glb)
            self.assertEqual(post["triangles"], 1)
            self.assertIn("EXT_texture_webp", post["extensionsUsed"])
            for im in post["images"]:
                self.assertEqual(im["mimeType"], "image/webp")
                self.assertEqual(im["size"], [128, 128])

            # glTF allows only PNG/JPEG in texture.source, so WebP must live in the extension alone.
            out_doc, _ = retopo_bake._read_glb(out_glb)
            self.assertEqual(out_doc["textures"], [
                {"extensions": {"EXT_texture_webp": {"source": 0}}},
                {"extensions": {"EXT_texture_webp": {"source": 1}}},
            ])
            self.assertIn("EXT_texture_webp", out_doc["extensionsRequired"])

            # Converting back must restore plain textures and drop the extension everywhere.
            png_glb = Path(td) / "png.glb"
            back = retopo_bake.optimize_glb_realtime(out_glb, png_glb, max_dim=128, image_format="png")
            self.assertFalse(back["used_webp"])
            png_doc, _ = retopo_bake._read_glb(png_glb)
            self.assertEqual(png_doc["textures"], [{"source": 0}, {"source": 1}])
            self.assertNotIn("extensionsUsed", png_doc)
            self.assertNotIn("extensionsRequired", png_doc)

    def test_webp_texture_keeps_a_valid_png_fallback(self):
        import retopo_bake

        doc = {
            "images": [{"mimeType": "image/png"}, {"mimeType": "image/webp"}],
            "textures": [{"source": 0, "extensions": {"EXT_texture_webp": {"source": 1}}}],
            "extensionsUsed": ["EXT_texture_webp"],
        }
        retopo_bake._sync_webp_textures(doc)
        self.assertEqual(doc["textures"], [{"source": 0, "extensions": {"EXT_texture_webp": {"source": 1}}}])
        self.assertNotIn("extensionsRequired", doc)

    def test_webp_uri_without_mime_type_keeps_extension(self):
        import retopo_bake

        for uri in ("cloth.webp", "data:image/webp;base64,AAAA"):
            with self.subTest(uri=uri):
                texture = {"extensions": {"EXT_texture_webp": {"source": 0}}}
                doc = {"images": [{"uri": uri}], "textures": [texture]}
                retopo_bake._sync_webp_textures(doc)
                self.assertEqual(doc["textures"], [{"extensions": {"EXT_texture_webp": {"source": 0}}}])
                self.assertEqual(doc["extensionsRequired"], ["EXT_texture_webp"])

    def test_webp_optimizer_does_not_convert_png_fallback(self):
        import io
        from PIL import Image
        import retopo_bake

        blob, views, images = bytearray(), [], []
        noise = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        for fmt in ("PNG", "WEBP"):
            buf = io.BytesIO()
            Image.fromarray(noise).save(buf, format=fmt)
            blob.extend(b"\x00" * (-len(blob) % 4))
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(buf.getvalue())})
            images.append({"mimeType": f"image/{fmt.lower()}", "bufferView": len(images)})
            blob.extend(buf.getvalue())
        texture = {"source": 0, "extensions": {"EXT_texture_webp": {"source": 1}}}
        doc = {
            "asset": {"version": "2.0"}, "buffers": [{"byteLength": len(blob)}], "bufferViews": views,
            "images": images, "textures": [texture], "extensionsUsed": ["EXT_texture_webp"],
        }
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td) / "in.glb", Path(td) / "out.glb"
            retopo_bake._write_glb(src, doc, bytes(blob))
            retopo_bake.optimize_glb_realtime(src, dst, max_dim=32, image_format="webp")
            out, _ = retopo_bake._read_glb(dst)
        self.assertEqual([i["mimeType"] for i in out["images"]], ["image/png", "image/webp"])
        self.assertEqual(out["textures"], [{"source": 0, "extensions": {"EXT_texture_webp": {"source": 1}}}])
        self.assertNotIn("extensionsRequired", out)


if __name__ == "__main__":
    unittest.main()
