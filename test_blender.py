"""Integration tests that need real Blender. Run from the repository root:

    blender -b --factory-startup --python-exit-code 1 -P test_blender.py

Pillow and SciPy are hidden on purpose: official Blender builds ship neither.
"""
from pathlib import Path
import sys
import tempfile
import unittest

for _missing in ("PIL", "scipy"):
    sys.modules[_missing] = None
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np

import auto_rig


def add_ellipsoid(name="Body", location=(0.0, 0.0, 1.0), scale=(0.4, 0.3, 1.0)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    bpy.context.view_layer.update()
    return obj


class BlenderCase(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def rig(self, category, clips, objs=None):
        self.meshes = objs or [add_ellipsoid()]
        arm, skel, made = auto_rig.build_rig_and_animations_in_blender(
            self.meshes, category=category, clips=clips
        )
        self.assertEqual(made, list(clips))
        for track in arm.animation_data.nla_tracks:
            track.mute = True
        return arm, skel

    def sample(self, arm, clip, read, frames=None):
        action = bpy.data.actions[clip]
        arm.animation_data.action = action
        auto_rig._reset_pose(arm)  # bones this clip does not key would keep the previous clip's pose
        out = []
        for frame in frames or range(int(action.frame_range[1]) + 1):
            bpy.context.scene.frame_set(frame)
            out.append(read(arm.pose.bones))
        return np.array(out)


class AnimationAxes(BlenderCase):
    def test_every_category_and_clip_builds(self):
        for category in auto_rig.CATEGORIES:
            with self.subTest(category=category):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                self.rig(category, list(auto_rig.ALL_CLIPS[category]))

    def test_jump_moves_hips_up_not_forward(self):
        for category in ("humanoid", "biped_ears", "quadruped"):
            with self.subTest(category=category):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                arm, _ = self.rig(category, ["jump"])
                hips = self.sample(arm, "jump", lambda b: tuple(b["hips"].head))
                travel = np.ptp(hips, axis=0)
                self.assertGreater(travel[2], 0.19)
                self.assertLess(travel[0] + travel[1], 1e-3)

    def test_later_clip_does_not_change_earlier_clip(self):
        for category, first, second in (("humanoid", "walk", "wave"), ("avian", "waddle", "flap")):
            with self.subTest(category=category):
                poses = []
                for clips in ([first], [first, second]):
                    bpy.ops.wm.read_factory_settings(use_empty=True)
                    arm, _ = self.rig(category, clips)
                    poses.append(self.sample(arm, first, lambda b: [tuple(p.tail) for p in b]))
                np.testing.assert_allclose(poses[0], poses[1], atol=1e-6)

    def test_turntable_spins_upright_through_full_circle(self):
        arm, _ = self.rig("prop", ["turntable_360"])
        up = self.sample(arm, "turntable_360", lambda b: tuple((b["body"].tail - b["body"].head).normalized()))
        self.assertGreater(up[:, 2].min(), 0.9999)
        side = self.sample(arm, "turntable_360", lambda b: tuple(b["body"].x_axis))
        heading = np.unwrap(np.arctan2(side[:, 1], side[:, 0]))
        self.assertAlmostEqual(float(heading[-1] - heading[0]), 2 * np.pi, places=3)
        self.assertGreater(float(np.diff(heading).min()), -1e-4)

    def test_flap_raises_both_wings_symmetrically(self):
        arm, skel = self.rig("avian", ["flap"])
        i = skel.bone_names.index("wing_tip_L")
        reach = float(np.linalg.norm(skel.tails[i] - skel.heads[skel.bone_names.index("wing_upper_L")]))
        tips = self.sample(arm, "flap", lambda b: [
            b["wing_tip_L"].tail.z - b["hips"].head.z, b["wing_tip_R"].tail.z - b["hips"].head.z,
            b["wing_tip_L"].tail.x, b["wing_tip_R"].tail.x])
        self.assertGreater(float(np.ptp(tips[:, 0])), 0.4 * reach)
        np.testing.assert_allclose(tips[:, 0], tips[:, 1], atol=1e-4)
        np.testing.assert_allclose(tips[:, 2], -tips[:, 3], atol=1e-4)
        rest_x = float(skel.tails[i][0])
        self.assertGreater(float(tips[:, 2].max()), rest_x + 0.2 * reach)
        self.assertGreater(float(tips[:, 2].min()), rest_x - 0.05 * reach)  # never swings into the body

    def test_grounded_feet_stay_on_floor_at_keyframes(self):
        for clip in ("idle", "walk", "run", "jump"):
            with self.subTest(clip=clip):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                arm, skel = self.rig("humanoid", [clip])
                feet = [skel.bone_names.index(n) for n in ("foot_L", "foot_R")]
                floor = min(float(min(skel.heads[i][2], skel.tails[i][2])) for i in feet)
                _, keys = auto_rig.generate_clip_keyframes("humanoid", clip, skel=skel, ground_feet=True)
                frames = sorted({k[0] for ks in keys.values() for k in ks})
                low = self.sample(arm, clip, lambda b: min(
                    p.z for n in ("foot_L", "foot_R") for p in (b[n].head, b[n].tail)), frames)
                self.assertGreater(float(low.min()), floor - 1e-3)
                _, raw = auto_rig.generate_clip_keyframes("humanoid", clip)
                before = {k[0]: k[1][2] for k in raw["hips"]}
                after = {k[0]: k[1][2] for k in keys["hips"]}
                lifted = [i for i, f in enumerate(frames) if after[f] > before[f] + 1e-4]
                np.testing.assert_allclose(low[lifted], floor, atol=1e-3)  # no higher than needed


class SeamAudit(BlenderCase):
    def test_touching_parts_are_measured_without_scipy(self):
        lower = add_ellipsoid("Body", (0, 0, 0.5), (0.3, 0.3, 0.5))
        upper = lower.copy()
        upper.data = lower.data.copy()
        upper.name = "Head"
        bpy.context.collection.objects.link(upper)
        arm, _ = self.rig("humanoid", ["walk"], [lower, upper])
        qa = auto_rig.audit_rig_deformation(arm, self.meshes, ["walk"])
        self.assertEqual(qa["paired_seam_groups"], 1)
        self.assertIsNotNone(qa["max_p95_seam_crack_mm"])

    def test_no_touching_parts_is_not_reported_as_zero(self):
        arm, _ = self.rig("humanoid", ["walk"])
        qa = auto_rig.audit_rig_deformation(arm, self.meshes, ["walk"])
        self.assertEqual(qa["paired_seam_groups"], 0)
        self.assertIsNone(qa["max_p95_seam_crack_mm"])
        self.assertIsNone(qa["clips"]["walk"]["p95_seam_crack_mm"])

    def test_audit_measures_from_true_rest_not_last_clip_pose(self):
        # A neutral mesh name: "Body" is skinned to the torso only, so it would never stretch.
        arm, _ = self.rig("avian", ["flap"], [add_ellipsoid("Blob")])
        action = bpy.data.actions["flap"]
        for fcu in auto_rig._action_fcurves(action):  # hold one raised pose for the whole clip
            top = fcu.evaluate(6)
            for key in fcu.keyframe_points:
                key.co.y = key.handle_left.y = key.handle_right.y = top
            fcu.update()
        arm.animation_data.action = action
        bpy.context.scene.frame_set(6)
        # If the held pose were taken as rest, the clip would show no stretch at all.
        qa = auto_rig.audit_rig_deformation(arm, self.meshes, ["flap"])
        self.assertGreater(qa["max_p99_edge_stretch"], 1.01)


class Retopology(BlenderCase):
    def test_quadriflow_makes_quads_and_bakes(self):
        import retopo_bake
        high = add_ellipsoid("Blob", (0, 0, 0), (1, 1, 1))
        with tempfile.TemporaryDirectory() as tmp:
            low, maps = retopo_bake.quad_retopo_and_bake(
                high, target_faces=300, tex_size=32, out_dir=tmp, bake_samples=1
            )
            self.assertEqual(set(maps), {"albedo", "normal", "ao"})
            self.assertTrue(all(Path(p).stat().st_size for p in maps.values()))
        self.assertEqual(low["retopo_method"], "quadriflow")
        sides = [len(p.vertices) for p in low.data.polygons]
        self.assertEqual(set(sides), {4})
        self.assertTrue(150 < len(sides) < 600, len(sides))

    def test_unusable_mesh_is_reported_as_decimated(self):
        import retopo_bake
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12)
        sheet = bpy.context.object
        mesh = sheet.data
        verts = [tuple(v.co) for v in mesh.vertices] + [(0.0, 0.0, 1.0)]
        a, b = mesh.polygons[60].edge_keys[0]
        faces = [tuple(p.vertices) for p in mesh.polygons] + [(a, b, len(verts) - 1)]  # three faces on one edge
        mesh.clear_geometry()
        mesh.from_pydata(verts, [], faces)
        low, _ = retopo_bake.quad_retopo_and_bake(sheet, target_faces=60, tex_size=16, bake_samples=1)
        self.assertEqual(low["retopo_method"], "decimate")


    def test_solver_failure_is_reported_as_decimated(self):
        import retopo_bake
        high = add_ellipsoid("Blob", (0, 0, 0), (1, 1, 1))
        low, _ = retopo_bake.quad_retopo_and_bake(high, target_faces=2, tex_size=16, bake_samples=1)
        self.assertEqual(low["retopo_method"], "decimate")


class DepthViews(BlenderCase):
    def test_depth_map_is_not_mirrored_or_upside_down(self):
        import segment_parts
        mesh = bpy.data.meshes.new("Wedge")  # right angle at the lower left as seen from the front
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [], [(0, 1, 2)])
        wedge = bpy.data.objects.new("Wedge", mesh)
        bpy.context.scene.collection.objects.link(wedge)
        bpy.context.view_layer.update()
        with tempfile.TemporaryDirectory() as tmp:
            segment_parts.render_multiview_depth(wedge, tmp, views=1, resolution=64)
            hit = np.load(Path(tmp) / "depth_00.npy") < 100.0
        self.assertGreater(hit[:, :32].sum(), 2 * hit[:, 32:].sum())  # columns run left to right
        self.assertGreater(hit[32:].sum(), 2 * hit[:32].sum())  # rows run top to bottom

    def test_depth_maps_locate_surface_and_label_faces(self):
        import json
        import segment_parts
        body = add_ellipsoid("Blob", (0.2, 0.0, 0.5), (0.3, 0.3, 0.5))  # off-centre and taller than wide
        size = 64
        with tempfile.TemporaryDirectory() as tmp:
            meta = json.loads(segment_parts.render_multiview_depth(body, tmp, views=4, resolution=size).read_text())
            views = meta["views"]
            depth = np.stack([np.load(Path(tmp) / v["depth"]) for v in views])
        self.assertEqual(depth.shape, (4, size, size))
        self.assertGreater(len({d.tobytes() for d in depth}), 1)  # each view has its own map
        verts = np.array([body.matrix_world @ v.co for v in body.data.vertices])
        body.data.calc_loop_triangles()
        faces = np.array([t.vertices for t in body.data.loop_triangles])
        labels = segment_parts.backproject_2d_masks_to_faces(
            verts, faces, np.ones((4, size, size), int), depth,
            np.array([v["c2w"] for v in views]), meta["fovy_deg"], depth_tol=0.05,
        )
        self.assertGreater(float((labels == 1).mean()), 0.8)


class WithoutPillow(BlenderCase):
    def test_deliverables_bundle(self):
        arm, skel = self.rig("prop", ["idle_hover", "turntable_360"])
        with tempfile.TemporaryDirectory() as tmp:
            summary = auto_rig.export_standard_deliverables(
                arm, self.meshes, skel, ["idle_hover", "turntable_360"], tmp,
                stem="t", pose_samples=1, render_reel=False, optimize_realtime=True)
            sheet = bpy.data.images.load(summary["deliverables"]["pose_sheet_hd"])
            self.assertEqual(sheet.size[0], 880)
            self.assertTrue(Path(summary["deliverables"]["deliverables_zip"]).exists())
            self.assertIn("Pillow", summary["realtime_optimization"])
            self.assertEqual([p.name for p in Path(tmp).glob("_pose_*")], [])

    def test_render_label_is_drawn_and_turned_off(self):
        import blender_images
        scene = bpy.context.scene
        bpy.ops.object.camera_add()
        scene.camera = bpy.context.object
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.render.resolution_x = scene.render.resolution_y = 96
        with tempfile.TemporaryDirectory() as tmp:
            spread = []
            for text in ("WALK", None):
                blender_images.set_render_label(scene, text)
                scene.render.filepath = str(Path(tmp) / f"{text}.png")
                bpy.ops.render.render(write_still=True)
                spread.append(float(np.ptp(blender_images._read_pixels(scene.render.filepath)[..., :3])))
        self.assertGreater(spread[0], 0.5)
        self.assertLess(spread[1], 0.05)

    def test_stitched_pixels_match_sources(self):
        import blender_images
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, rgb in enumerate(((0.2, 0.4, 0.6), (0.8, 0.0, 1.0))):
                im = bpy.data.images.new(f"src{i}", 4, 3)
                im.pixels[:] = [*rgb, 1.0] * 12
                im.filepath_raw = str(Path(tmp) / f"{i}.png")
                im.file_format = "PNG"
                im.save()
                paths.append(im.filepath_raw)
            out = blender_images.stitch_horizontal(paths, Path(tmp) / "strip.png")
            strip = bpy.data.images.load(str(out))
            px = np.array(strip.pixels[:]).reshape(3, 8, 4)
            np.testing.assert_allclose(px[:, :4, :3], np.broadcast_to((0.2, 0.4, 0.6), (3, 4, 3)), atol=0.005)
            np.testing.assert_allclose(px[:, 4:, :3], np.broadcast_to((0.8, 0.0, 1.0), (3, 4, 3)), atol=0.005)

    def test_retopo_module_imports(self):
        import retopo_bake
        with self.assertRaisesRegex(RuntimeError, "Pillow"):
            retopo_bake.optimize_glb_realtime("missing.glb", "out.glb")

    def test_shader_swatch_strip(self):
        import shader_dsl
        with tempfile.TemporaryDirectory() as tmp:
            out = shader_dsl.render_swatch(shader_dsl.PRESETS["velvet_plush"], tmp, size=32, samples=1)
            strip = bpy.data.images.load(str(out["strip"]))
            self.assertEqual(tuple(strip.size), (96, 32))


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    sys.exit(0 if result.wasSuccessful() else 1)
