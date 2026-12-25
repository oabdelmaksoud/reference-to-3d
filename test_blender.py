"""Integration tests that need real Blender. Run from the repository root:

    blender -b --factory-startup --python-exit-code 1 -P test_blender.py

or, with the official "bpy" package installed: python test_blender.py

Pillow and SciPy are hidden on purpose: official Blender builds ship neither.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

for _missing in ("PIL", "scipy"):
    sys.modules[_missing] = None
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import bmesh  # the bpy package only provides it once bpy is loaded
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import auto_rig
import detail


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


class MaterialExport(unittest.TestCase):
    def test_sheen_strength_survives_glb_export(self):
        import detail
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_uv_sphere_add()
        bpy.context.object.data.materials.append(detail.material("Wool", "202020", sheen=0.1))

        def strength():
            nodes = bpy.data.materials["Wool"].node_tree.nodes
            inputs = next(n for n in nodes if n.type == "BSDF_PRINCIPLED").inputs
            return inputs["Sheen Weight"].default_value * max(inputs["Sheen Tint"].default_value[:3])

        before = strength()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "wool.glb")
            bpy.ops.export_scene.gltf(filepath=path)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=path)
        self.assertLess(before, 0.1)
        self.assertAlmostEqual(strength(), before, places=3)


class SoftFinish(BlenderCase):
    def test_soft_finish_gives_a_smooth_part_relief_wear_and_fibers(self):
        import detail

        def ball(u, v):
            a, h = 2 * np.pi * u, np.pi * (v - 0.5)
            return np.stack((0.05 * np.cos(h) * np.cos(a), 0.05 * np.cos(h) * np.sin(a), 0.05 * np.sin(h)), -1)

        cloth = detail.material("Burlap", "cfae82", vertex_color=True)
        fuzz = detail.material("Burlap_Fuzz", "cfae82", vertex_color=True)
        head = detail.surface("Head", ball, cloth, 420, 210, (3, 1.6))
        before = np.array([v.co for v in head.data.vertices])
        report = detail.soft_finish(head, "burlap", fiber_mat=fuzz, seed=4)
        after = np.array([v.co for v in head.data.vertices])
        moved = np.linalg.norm(after - before, axis=1)
        self.assertGreater(moved.max(), 0.0003)
        self.assertLess(moved.max(), 0.003)
        shade = np.array([c.color[0] for c in head.data.color_attributes["Color"].data])
        self.assertGreater(np.ptp(shade), 0.2)
        fibers = bpy.data.objects["Head.fibers"]
        self.assertIs(fibers.parent, head)
        self.assertEqual(len(fibers.data.vertices), 7 * report["fibers"])
        self.assertGreater(report["fibers"], 1000)
        self.assertEqual(report["relief"], "weave")

        # Creases darken, so the material is raised to match, once, however many parts share it.
        given = np.array(detail.hex_to_linear_rgba("cfae82")[:3])
        shown = colors_of(head).mean() * np.array(cloth["expected_tint"])
        self.assertTrue((shown > .75 * given).all(), (shown, given))
        self.assertTrue((shown < 1.25 * given).all(), (shown, given))

        # A part that shares the material but has no wear of its own stays its full color, not black.
        untouched = detail.surface("Untouched", ball, cloth, 16, 8)
        self.assertEqual({tuple(c.color) for c in untouched.data.color_attributes["Color"].data}, {(1, 1, 1, 1)})

        plain = detail.material("Plain", "cfae82")
        bare = detail.surface("Bare", ball, plain, 420, 210)
        with self.assertRaisesRegex(ValueError, "vertex_color=True"):
            detail.soft_finish(bare, "burlap")
        ready, done = detail.soft_surface("Ready", ball, cloth, "knit", fiber_mat=fuzz)
        self.assertEqual(done["relief"], "knit")
        self.assertGreater(len(ready.data.vertices), 20000)  # dense enough without being told
        with self.assertRaisesRegex(ValueError, "split it into parts"):
            detail.soft_surface("Huge", lambda u, v: 40 * ball(u, v), cloth, "burlap")
        coarse = detail.surface("Coarse", ball, cloth, 32, 16)
        with self.assertRaisesRegex(ValueError, "more divisions"):
            detail.soft_finish(coarse, "burlap")


class LimbSkinning(BlenderCase):
    def test_thighs_follow_legs_not_nearby_hands(self):
        beside_hip = ((0.34, 0, 0.76), (0.12, 0.12, 0.12))
        on_thigh = ((0.27, 0, 0.72), (0.08, 0.08, 0.09))
        at_arm_tip = ((0.24, 0, 0.80), (0.06, 0.06, 0.066))
        cases = (
            (0.36, None, "humanoid", "capsule"),
            (0.31, None, "humanoid", "capsule"),
            (0.36, None, "humanoid", "heat"),
            (0.36, beside_hip, "humanoid", "capsule"),
            (0.36, beside_hip, "humanoid", "heat"),
            (0.31, on_thigh, "humanoid", "capsule"),
            (0.31, at_arm_tip, "humanoid", "capsule"),
            (0.36, beside_hip, "biped_ears", "capsule"),
        )
        for arm_x, mitt, category, mode in cases:
            with self.subTest(arm_x=arm_x, mitt=mitt, category=category, mode=mode):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                parts = [
                    add_ellipsoid("Torso", (0, 0, 1.15), (0.24, 0.16, 0.36)),
                    add_ellipsoid("Head", (0, 0, 1.68), (0.15, 0.15, 0.18)),
                ]
                for side, sign in (("L", 1), ("R", -1)):
                    parts += [
                        add_ellipsoid(f"Leg_{side}", (0.13 * sign, 0, 0.42), (0.09, 0.1, 0.44)),
                        add_ellipsoid(f"Boot_{side}", (0.13 * sign, -0.06, 0.07), (0.09, 0.17, 0.07)),
                        add_ellipsoid(f"Arm_{side}", (arm_x * sign, 0, 1.12), (0.06, 0.07, 0.33)),
                    ]
                    if mitt:
                        (x, y, z), size = mitt
                        # Neutral names: the rig must recognise arm parts by position, not by name.
                        parts.append(add_ellipsoid(f"Puff_{side}", (x * sign, y, z), size))
                        if mitt is not at_arm_tip:  # there a cuff would sit inside the torso
                            parts.append(add_ellipsoid(f"Cuff_{side}", (x * sign, y, z + 0.08), (0.07, 0.075, 0.04)))
                    if category == "biped_ears":
                        parts.append(add_ellipsoid(f"Ear_{side}", (0.07 * sign, 0, 1.95), (0.04, 0.03, 0.16)))
                clips = ["walk", "run", "jump", "wave"]
                arm, skel, _ = auto_rig.build_rig_and_animations_in_blender(
                    parts, category=category, clips=clips, skinning_mode=mode
                )
                region = dict(zip(skel.bone_names, skel.regions))
                for limb, other in (("Leg", "arm_"), ("Arm", "leg_"), ("Puff", "leg_"), ("Cuff", "leg_")):
                    objs = [p for p in parts if p.name.startswith(limb)]
                    if not objs:
                        continue
                    for obj in objs:
                        groups = {g.index: region[g.name] for g in obj.vertex_groups}
                        leak = max(sum(g.weight for g in v.groups if groups[g.group].startswith(other))
                                   for v in obj.data.vertices)
                        self.assertLess(leak, 0.05, f"{obj.name} follows the wrong limb")
                    qa = auto_rig.audit_rig_deformation(arm, objs, clips)
                    self.assertLess(qa["max_p99_edge_stretch"], 2.0, limb)  # torn parts exceed 5


    def body(self, arm_x=0.36, leg_x=0.13):
        parts = {
            "Torso": add_ellipsoid("Torso", (0, 0, 1.15), (0.24, 0.16, 0.36)),
            "Head": add_ellipsoid("Head", (0, 0, 1.68), (0.15, 0.15, 0.18)),
        }
        for side, sign in (("L", 1), ("R", -1)):
            parts[f"Leg_{side}"] = add_ellipsoid(f"Leg_{side}", (leg_x * sign, 0, 0.42), (0.09, 0.1, 0.44))
            parts[f"Boot_{side}"] = add_ellipsoid(f"Boot_{side}", (leg_x * sign, -0.06, 0.07), (0.09, 0.17, 0.07))
            parts[f"Arm_{side}"] = add_ellipsoid(f"Arm_{side}", (arm_x * sign, 0, 1.12), (0.06, 0.07, 0.33))
        return parts

    def limb_weights(self, obj, skel, limb):
        region = dict(zip(skel.bone_names, skel.regions))
        groups = {g.index: region[g.name] for g in obj.vertex_groups}
        return np.array([sum(g.weight for g in v.groups if groups[g.group].startswith(limb))
                         for v in obj.data.vertices])

    def test_coat_panel_stays_joined_to_the_coat(self):
        # Shared vertices, then a panel that only sits next to the coat.
        for gap, arm_x in ((0.0, 0.31), (0.0001, 0.31), (0.0001, 0.36)):
            with self.subTest(gap=gap, arm_x=arm_x):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                self.check_coat_panel(gap, arm_x)

    def check_coat_panel(self, gap, arm_x):
        import bmesh
        parts = self.body(arm_x=arm_x)
        bpy.ops.mesh.primitive_cone_add(
            vertices=48, radius1=0.3, radius2=0.2, depth=0.45, end_fill_type="NOTHING", location=(0, 0, 0.75))
        coat = bpy.context.object
        coat.scale.y = 0.75
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.subdivide(number_cuts=6)
        bpy.ops.object.mode_set(mode="OBJECT")
        panel = coat.copy()
        panel.data = coat.data.copy()
        bpy.context.collection.objects.link(panel)
        for obj, is_panel in ((coat, False), (panel, True)):
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            drop = [f for f in bm.faces if (f.calc_center_median().x > 0.15) != is_panel]
            bmesh.ops.delete(bm, geom=drop, context="FACES")
            bm.to_mesh(obj.data)
            bm.free()
        panel.location.x += gap
        bpy.context.view_layer.update()
        _, skel, _ = auto_rig.build_rig_and_animations_in_blender(
            [*parts.values(), coat, panel], category="humanoid", clips=["walk"])
        by_place = {}
        for obj in (coat, panel):
            for v, leg, arm in zip(obj.data.vertices, self.limb_weights(obj, skel, "leg_"),
                                   self.limb_weights(obj, skel, "arm_")):
                x = v.co.x - (gap if obj is panel else 0.0)
                by_place.setdefault(tuple(round(c, 4) for c in (x, v.co.y, v.co.z)), []).append((leg, arm))
        seam = [w for w in by_place.values() if len(w) > 1]
        self.assertGreater(len(seam), 5)
        for first, second in seam:
            self.assertLess(np.abs(np.subtract(first, second)).max(), 0.05)

    def test_mesh_holding_arms_and_legs_drives_both(self):
        parts = self.body(arm_x=0.45, leg_x=0.24)
        bpy.ops.object.select_all(action="DESELECT")
        limbs = [parts.pop(n) for n in ("Leg_L", "Leg_R", "Arm_L", "Arm_R")]
        for obj in limbs:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = limbs[0]
        bpy.ops.object.join()
        grouped = limbs[0]
        grouped.name = "Grouped"
        _, skel, _ = auto_rig.build_rig_and_animations_in_blender(
            [*parts.values(), grouped], category="humanoid", clips=["walk"])
        z = np.array([v.co.z for v in grouped.data.vertices])
        x = np.abs([v.co.x for v in grouped.data.vertices])
        self.assertGreater(self.limb_weights(grouped, skel, "leg_")[(x < 0.34) & (z < 0.7)].min(), 0.8)
        self.assertGreater(self.limb_weights(grouped, skel, "arm_")[(x > 0.38) & (z < 1.1)].min(), 0.8)

    def test_jacket_sleeves_beside_the_hips_keep_the_arm(self):
        import bmesh
        for with_gloves in (False, True):
            with self.subTest(with_gloves=with_gloves):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                parts = self.body()
                for name in ("Arm_L", "Arm_R"):
                    bpy.data.objects.remove(parts.pop(name))
                jacket = parts.pop("Torso")
                sleeves, gloves = [], []
                for sign in (1, -1):
                    bpy.ops.mesh.primitive_cylinder_add(radius=0.055, depth=0.6, location=(0.27 * sign, 0, 1.1))
                    sleeves.append(bpy.context.object)
                    if with_gloves:
                        glove = add_ellipsoid("Glove", (0.27 * sign, 0, 0.73), (0.08, 0.08, 0.1))
                        bm = bmesh.new()  # open at the wrist
                        bm.from_mesh(glove.data)
                        top = [f for f in bm.faces if f.calc_center_median().z > 0.7]
                        bmesh.ops.delete(bm, geom=top, context="FACES")
                        bm.to_mesh(glove.data)
                        bm.free()
                        gloves.append(glove)
                jacket = self.one_mesh("Jacket", jacket, *sleeves)
                _, skel, _ = auto_rig.build_rig_and_animations_in_blender(
                    [jacket, *parts.values(), *gloves], category="humanoid", clips=["walk"])
                at = np.array([v.co for v in jacket.data.vertices])
                ends = (np.abs(at[:, 0]) > 0.2) & (at[:, 2] < 0.88)
                self.assertTrue(ends.any())
                self.assertLess(self.limb_weights(jacket, skel, "leg_")[ends].max(), 0.05)
                for glove in gloves:
                    self.assertLess(self.limb_weights(glove, skel, "leg_").max(), 0.05)

    def test_legs_close_together_do_not_tear(self):
        # The inner thighs almost touch, then overlap across the midline.
        for leg_x in (0.095, 0.086):
            with self.subTest(leg_x=leg_x):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                parts = self.body(leg_x=leg_x)
                # A scarf end that sticks out to one side.
                parts["Scarf"] = add_ellipsoid("Scarf", (-0.3, 0.1, 1.4), (0.2, 0.02, 0.03))
                arm, skel, clips = auto_rig.build_rig_and_animations_in_blender(
                    list(parts.values()), category="humanoid", clips=["walk", "run"])
                for side, other in (("L", "R"), ("R", "L")):
                    leg = parts[f"Leg_{side}"]
                    report = auto_rig.audit_rig_deformation(arm, [leg], clips)
                    self.assertLess(report["max_p99_edge_stretch"], 1.6, leg.name)
                    self.assertLess(self.limb_weights(leg, skel, f"leg_{other}").max(), 0.01, leg.name)

    def test_running_does_not_tear_the_torso_between_the_legs(self):
        torso = self.body()["Torso"]
        arm, _, clips = auto_rig.build_rig_and_animations_in_blender(
            [o for o in bpy.data.objects if o.type == "MESH"], category="humanoid", clips=["walk", "run"])
        self.assertLess(auto_rig.audit_rig_deformation(arm, [torso], clips)["max_p99_edge_stretch"], 2.0)

    def test_every_pose_stays_inside_the_preview_picture(self):
        from bpy_extras.object_utils import world_to_camera_view
        parts = list(self.body().values())
        for part in parts:  # a doll jumps high for its size
            part.location, part.scale = part.location * 0.25, part.scale * 0.25
        bpy.context.view_layer.update()
        arm, _, clips = auto_rig.build_rig_and_animations_in_blender(parts, category="humanoid", clips=["idle", "jump"])
        with tempfile.TemporaryDirectory() as tmp:
            auto_rig.render_pose_preview_sheet(arm, parts, clips, Path(tmp) / "poses.png", size=48, samples=1)
        scene = bpy.context.scene
        for track in arm.animation_data.nla_tracks:
            track.mute = True
        arm.animation_data.action = bpy.data.actions["jump"]
        for frame in range(int(bpy.data.actions["jump"].frame_range[1]) + 1):
            scene.frame_set(frame)
            graph = bpy.context.evaluated_depsgraph_get()
            for obj in parts:
                posed = obj.evaluated_get(graph)
                for corner in posed.bound_box:
                    x, y, _ = world_to_camera_view(scene, scene.camera, posed.matrix_world @ Vector(corner))
                    self.assertTrue(0.0 < x < 1.0 and 0.0 < y < 1.0, (frame, obj.name, x, y))

    def test_side_pocket_and_its_flap_stay_on_the_torso(self):
        for mode in ("capsule", "heat"):
            with self.subTest(mode=mode):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                parts = self.body()
                pocket = add_ellipsoid("Side_Pocket", (0.21, -0.1, 0.95), (0.04, 0.04, 0.05))
                flap = add_ellipsoid("Flap", (0.212, -0.125, 1.0), (0.038, 0.025, 0.014))
                arm, _, clips = auto_rig.build_rig_and_animations_in_blender(
                    [*parts.values(), pocket, flap], category="humanoid", clips=["walk", "run", "wave"],
                    skinning_mode=mode)
                self.assertLess(self.largest_gap(arm, clips, pocket, parts["Torso"]), 0.005)
                self.assertLess(self.largest_gap(arm, clips, flap, pocket), 0.005)

    def largest_gap(self, arm, clips, small, large):
        """Return how far the closest points of two meshes move apart in any clip."""
        arm.data.pose_position = "REST"
        points = [self.posed_points(o) for o in (small, large)]
        distance = np.linalg.norm(points[0][:, None] - points[1][None], axis=2)
        i, j = np.unravel_index(distance.argmin(), distance.shape)
        arm.data.pose_position = "POSE"
        for track in arm.animation_data.nla_tracks:
            track.mute = True
        widest = 0.0
        for clip in clips:
            arm.animation_data.action = bpy.data.actions[clip]
            for frame in range(0, int(bpy.data.actions[clip].frame_range[1]) + 1, 3):
                bpy.context.scene.frame_set(frame)
                gap = np.linalg.norm(self.posed_points(small)[i] - self.posed_points(large)[j])
                widest = max(widest, float(gap - distance.min()))
        return widest

    def posed_points(self, obj):
        bpy.context.view_layer.update()
        posed = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return np.array([posed.matrix_world @ v.co for v in posed.data.vertices])

    def test_coat_hem_hangs_between_the_legs_without_tearing(self):
        for hem_radius, length in ((0.30, 0.45), (0.36, 0.75)):
            for mode in ("capsule", "heat"):
                with self.subTest(length=length, mode=mode):
                    bpy.ops.wm.read_factory_settings(use_empty=True)
                    parts = self.body()
                    bpy.ops.mesh.primitive_cone_add(
                        vertices=48, radius1=hem_radius, radius2=0.2, depth=length, end_fill_type="NOTHING",
                        location=(0, 0, 0.975 - length / 2))
                    coat = bpy.context.object
                    coat.name, coat.scale = "Coat", (1, 0.75, 1)
                    bpy.ops.object.mode_set(mode="EDIT")
                    bpy.ops.mesh.subdivide(number_cuts=6)
                    bpy.ops.object.mode_set(mode="OBJECT")
                    clips = ["walk", "run", "jump", "wave"]
                    arm, skel, _ = auto_rig.build_rig_and_animations_in_blender(
                        [*parts.values(), coat], category="humanoid", clips=clips, skinning_mode=mode)
                    qa = auto_rig.audit_rig_deformation(arm, [coat], clips)
                    self.assertLess(qa["max_p99_edge_stretch"], 2.0)
                    self.assertGreater(self.limb_weights(coat, skel, "leg_").max(), 0.8)  # it still swings

    def test_open_coat_slanted_hem_and_tail_do_not_tear(self):
        def cloth(name, gap=0.0, slant=0.0):
            """Build a cone of cloth from the waist down, open at the front by ``gap`` radians."""
            columns, rows = 48, 16
            angles = np.linspace(gap / 2, 2 * np.pi - gap / 2, columns + 1) - np.pi / 2
            points = [((0.32 - 0.09 * t) * np.cos(a), 0.75 * (0.32 - 0.09 * t) * np.sin(a),
                       0.5 + 0.5 * t + slant * np.cos(a) * (1 - t))
                      for t in np.linspace(0, 1, rows + 1) for a in angles]
            wide = columns + 1
            faces = [(i * wide + k, i * wide + k + 1, (i + 1) * wide + k + 1, (i + 1) * wide + k)
                     for i in range(rows) for k in range(columns)]
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(points, [], faces)
            obj = bpy.data.objects.new(name, mesh)
            bpy.context.collection.objects.link(obj)
            return obj

        cases = {
            "open": lambda: cloth("Coat", gap=0.5),
            "slanted": lambda: cloth("Coat", slant=0.18),
            "tail": lambda: add_ellipsoid("Tail", (0, 0.2, 0.65), (0.04, 0.04, 0.3)),
        }
        for name, build in cases.items():
            with self.subTest(name):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                piece = build()
                clips = ["walk", "run", "wave"]
                arm, _, _ = auto_rig.build_rig_and_animations_in_blender(
                    [*self.body().values(), piece], category="humanoid", clips=clips)
                qa = auto_rig.audit_rig_deformation(arm, [piece], clips)
                self.assertLess(qa["max_p99_edge_stretch"], 2.0)

    def test_one_piece_trousers_ignore_the_hands(self):
        parts = self.body()
        waist = add_ellipsoid("Trousers", (0, 0, 0.9), (0.22, 0.14, 0.13))
        legs = [parts.pop("Leg_L"), parts.pop("Leg_R")]
        trousers = self.fuse([waist, *legs])
        clips = ["walk", "run", "wave"]
        arm, skel, _ = auto_rig.build_rig_and_animations_in_blender(
            [*parts.values(), trousers], category="humanoid", clips=clips)
        self.assertLess(self.limb_weights(trousers, skel, "arm_").max(), 0.05)
        self.assertLess(auto_rig.audit_rig_deformation(arm, [trousers], clips)["max_p99_edge_stretch"], 2.0)

    def one_piece(self, arms, leg_x=0.13):
        """Fuse a body and its arms, given as a chain of points per side, into a single mesh."""
        parts = [o for name, o in self.body(leg_x=leg_x).items() if not name.startswith("Arm")]
        for chain in arms:
            for start, end in zip(chain, chain[1:]):
                start, end = Vector(start), Vector(end)
                bone = add_ellipsoid("Arm", (start + end) / 2, (0.06, 0.06, (end - start).length / 2 + 0.03))
                bone.rotation_euler = (end - start).to_track_quat("Z", "Y").to_euler()
                parts.append(bone)
        return self.fuse(parts)

    def fuse(self, parts):
        bpy.ops.object.select_all(action="DESELECT")
        for obj in parts:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        bpy.ops.object.join()
        fuse = parts[0].modifiers.new("Fuse", "REMESH")
        fuse.mode, fuse.voxel_size = "VOXEL", 0.02
        bpy.ops.object.modifier_apply(modifier=fuse.name)
        return parts[0]

    def region_stretch(self, arm, body, clips, inside):
        """Return the worst stretch of the points for which ``inside(x, y, z)`` holds."""
        region = body.copy()
        region.data = body.data.copy()
        bpy.context.collection.objects.link(region)
        mesh = bmesh.new()
        mesh.from_mesh(region.data)
        bmesh.ops.delete(mesh, geom=[v for v in mesh.verts if not inside(*v.co)], context="VERTS")
        mesh.to_mesh(region.data)
        mesh.free()
        self.assertGreater(len(region.data.vertices), 50)
        return auto_rig.audit_rig_deformation(arm, [region], clips)["max_p99_edge_stretch"]

    def dress_body(self, arm_x=0.36):
        """Fuse a body into one mesh that wears a bell skirt, with bare legs coming out below its hem."""
        parts = list(self.body(arm_x=arm_x).values())
        bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=0.36, radius2=0.20, depth=0.50, location=(0, 0, 0.70))
        return self.fuse([*parts, bpy.context.object])

    def bone_weights(self, obj, bones):
        groups = {g.index for g in obj.vertex_groups if g.name.startswith(bones)}
        return np.array([sum(g.weight for g in v.groups if g.group in groups) for v in obj.data.vertices])

    def test_fused_skirt_hangs_while_the_legs_below_its_hem_walk(self):
        body = self.dress_body()
        clips = ["walk", "run", "jump"]
        arm, _, _ = auto_rig.build_rig_and_animations_in_blender([body], category="humanoid", clips=clips)
        co = np.array([v.co for v in body.data.vertices])
        radius = np.hypot(co[:, 0], co[:, 1])
        on_hem = (co[:, 2] > 0.46) & (co[:, 2] < 0.60) & (radius > 0.27)
        on_shins = (co[:, 2] > 0.12) & (co[:, 2] < 0.28)
        self.assertGreater(on_hem.sum(), 50)
        self.assertGreater(on_shins.sum(), 50)
        lower_leg = self.bone_weights(body, ("shin_", "foot_"))
        self.assertLess(lower_leg[on_hem].max(), 0.05, "the hem follows the lower legs")
        self.assertGreater(lower_leg[on_shins].min(), 0.9, "the bare legs follow the skirt")
        stretch = self.region_stretch(
            arm, body, clips, lambda x, y, z: 0.46 < z < 0.9 and x * x + y * y > 0.2 ** 2)
        self.assertLess(stretch, 2.0)

    def test_coarse_fused_skirt_leaves_the_bare_legs_walking(self):
        def add(kind, **settings):
            getattr(bpy.ops.mesh, f"primitive_{kind}_add")(vertices=16, **settings)
            return bpy.context.object

        body = add("cone", radius1=0.34, radius2=0.20, depth=0.45, location=(0, 0, 0.775))
        for other in (
            add("cylinder", radius=0.07, depth=0.8, location=(0.12, 0, 0.4)),
            add("cylinder", radius=0.07, depth=0.8, location=(-0.12, 0, 0.4)),
            add("cylinder", radius=0.17, depth=0.65, location=(0, 0, 1.225)),
            add("cylinder", radius=0.14, depth=0.35, location=(0, 0, 1.675)),
        ):
            union = body.modifiers.new("Union", "BOOLEAN")
            union.operation, union.solver, union.object = "UNION", "EXACT", other
            bpy.context.view_layer.objects.active = body
            bpy.ops.object.modifier_apply(modifier=union.name)
            bpy.data.objects.remove(other)
        auto_rig.build_rig_and_animations_in_blender([body], category="humanoid", clips=["run"])
        on_legs = [v.co.z < 0.3 for v in body.data.vertices]
        self.assertGreater(sum(on_legs), 8)
        self.assertGreater(self.bone_weights(body, ("shin_", "foot_"))[on_legs].min(), 0.9)

    def test_belly_over_thin_legs_is_no_skirt(self):
        parts = {name: o for name, o in self.body(arm_x=0.48, leg_x=0.10).items()}
        for side in "LR":
            parts[f"Leg_{side}"].scale = (0.06, 0.066, 0.44)
        belly = add_ellipsoid("Belly", (0, 0, 0.98), (0.33, 0.3, 0.24))
        body = self.fuse([*parts.values(), belly])
        auto_rig.build_rig_and_animations_in_blender([body], category="humanoid", clips=["run"])
        in_front = [v.co.y < -0.2 and 0.9 < v.co.z < 1.1 for v in body.data.vertices]
        self.assertGreater(sum(in_front), 50)
        self.assertLess(self.bone_weights(body, ("thigh_",))[in_front].max(), 0.5)

    def test_accessory_made_of_two_meshes_stays_off_the_limbs(self):
        def tube(name, z):
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=24, radius=0.08, depth=0.1, end_fill_type="NOTHING", location=(0.3, 0, z))
            bpy.context.object.name = name
            return bpy.context.object

        parts = [*self.body().values(), tube("Satchel", 1.0), tube("Satchel_Flap", 0.9)]
        _, skel, _ = auto_rig.build_rig_and_animations_in_blender(parts, category="humanoid", clips=["run"])
        for satchel in parts[-2:]:
            self.assertLess(self.limb_weights(satchel, skel, "arm_").max(), 0.05, satchel.name)

    def test_layers_cut_from_one_shell_move_as_the_whole_shell_does(self):
        def weights_at(objs):
            found = {}
            for obj in objs:
                names = [g.name for g in obj.vertex_groups]
                for v in obj.data.vertices:
                    key = tuple(np.round(obj.matrix_world @ v.co, 5))
                    found.setdefault(key, []).append({names[g.group]: g.weight for g in v.groups})
            return found

        whole = self.dress_body()
        auto_rig.build_rig_and_animations_in_blender([whole], category="humanoid", clips=["run"])
        expected = weights_at([whole])
        # A layer's name must not tear it off the shell: "hair" and "pouch" name hanging accessories.
        for names in (("Upper", "Lower"), ("Red_Yarn_Hair", "Embroidered_Dress"), ("Upper_Layer", "Belt_And_Pouch")):
            with self.subTest(names=names):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                upper = self.dress_body()
                upper.name = names[0]
                lower = upper.copy()
                lower.data, lower.name = upper.data.copy(), names[1]
                bpy.context.collection.objects.link(lower)
                for obj, keeps in ((upper, lambda z: z >= 0.6), (lower, lambda z: z < 0.6)):
                    mesh = bmesh.new()
                    mesh.from_mesh(obj.data)
                    cut = [f for f in mesh.faces if not keeps(f.calc_center_median().z)]
                    bmesh.ops.delete(mesh, geom=cut, context="FACES")
                    mesh.to_mesh(obj.data)
                    mesh.free()
                auto_rig.build_rig_and_animations_in_blender([upper, lower], category="humanoid", clips=["run"])
                layered = weights_at([upper, lower])
                self.assertEqual(set(layered), set(expected))
                worst = max(
                    abs(got.get(bone, 0.0) - want[0].get(bone, 0.0))
                    for key, want in expected.items() for got in layered[key] for bone in {*got, *want[0]})
                # The skeleton is fitted to part bounds, which the cut changes slightly.
                self.assertLess(worst, 0.02)

    def test_hands_fused_to_the_hips_do_not_tear(self):
        chain = [[(0.20 * s, 0, 1.40), (0.46 * s, 0, 1.10), (0.21 * s, 0, 0.92)] for s in (1, -1)]
        body = self.one_piece(chain)
        clips = ["walk", "run", "jump", "wave"]
        arm, skel, _ = auto_rig.build_rig_and_animations_in_blender([body], category="humanoid", clips=clips)
        stretch = self.region_stretch(arm, body, clips, lambda x, y, z: abs(x) > 0.24 and 0.88 < z < 1.0)
        self.assertLess(stretch, 2.0)
        self.assertGreater(self.limb_weights(body, skel, "arm_").max(), 0.8)  # the upper arms still move

    def test_free_hands_keep_moving_when_the_elbows_touch_the_waist(self):
        for hand in ((0.55, 0, 0.84), (0.42, -0.30, 1.00), (0.33, -0.08, 0.94)):
            with self.subTest(hand=hand):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                body = self.one_piece([
                    [(0.22 * s, 0, 1.40), (0.46 * s, 0, 1.22), (0.27 * s, 0, 1.02), (hand[0] * s, *hand[1:])]
                    for s in (1, -1)])
                _, skel, _ = auto_rig.build_rig_and_animations_in_blender([body], category="humanoid", clips=["wave"])
                near_hand = [(v.co - Vector(hand)).length < 0.08 for v in body.data.vertices]
                self.assertGreater(self.limb_weights(body, skel, "arm_")[near_hand].min(), 0.8)

    def test_hands_resting_on_the_thighs_do_not_tear(self):
        body = self.one_piece([
            [(0.20 * s, 0, 1.40), (0.31 * s, 0, 1.00), (0.19 * s, -0.04, 0.66)] for s in (1, -1)])
        clips = ["walk", "run", "wave"]
        arm, _ = self.rig("humanoid", clips, [body])[:2]
        self.assertLess(auto_rig.audit_rig_deformation(arm, [body], clips)["max_p99_edge_stretch"], 2.2)

    def test_joined_legs_do_not_rip_along_the_join(self):
        body = self.one_piece([[(0.20 * s, 0, 1.40), (0.36 * s, 0, 0.82)] for s in (1, -1)], leg_x=0.09)
        arm = self.rig("humanoid", ["run"], [body])[0]
        ends = np.array([e.vertices[:] for e in body.data.edges])
        rest = np.array([v.co[:] for v in body.data.vertices])
        lengths = np.linalg.norm(rest[ends[:, 0]] - rest[ends[:, 1]], axis=1)
        for track in arm.animation_data.nla_tracks:
            track.mute = True
        arm.animation_data.action = bpy.data.actions["run"]
        for frame in range(0, 25, 4):
            bpy.context.scene.frame_set(frame)
            posed = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            moved = np.array([v.co[:] for v in posed.vertices])
            longest = np.linalg.norm(moved[ends[:, 0]] - moved[ends[:, 1]], axis=1)
            # A hard cut between the legs stretches single edges hundreds of times.
            self.assertLess((longest / np.maximum(lengths, 1e-6)).max(), 20.0)

    def test_sleeveless_top_ignores_the_arms_beside_it(self):
        parts = self.body()
        parts["Sweater"] = sweater = self.cylinder(0.0, 0.78, 1.30, 0.26)
        sweater.name = "Sweater"
        clips = ["walk", "run", "wave"]
        arm, skel, _ = auto_rig.build_rig_and_animations_in_blender(
            list(parts.values()), category="humanoid", clips=clips)
        low = [v.co.z < 1.0 for v in sweater.data.vertices]
        self.assertLess(self.limb_weights(sweater, skel, "arm_")[low].max(), 0.05)
        self.assertLess(auto_rig.audit_rig_deformation(arm, [sweater], clips)["max_p99_edge_stretch"], 2.2)

    def test_big_headed_figure_keeps_its_arms(self):
        # The body, arms and legs are one mesh whose top lies below the shoulders the rig expects.
        for hand in ((0.42, 0, 0.42), (0.52, 0, 0.72)):
            with self.subTest(hand=hand):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                parts = [add_ellipsoid("Torso", (0, 0, 0.60), (0.22, 0.17, 0.28))]
                for sign in (1, -1):
                    parts.append(add_ellipsoid("Leg", (0.11 * sign, 0, 0.22), (0.09, 0.1, 0.24)))
                    start, end = Vector((0.16 * sign, 0, 0.74)), Vector((hand[0] * sign, *hand[1:]))
                    limb = add_ellipsoid("Arm", (start + end) / 2, (0.06, 0.06, (end - start).length / 2 + 0.03))
                    limb.rotation_euler = (end - start).to_track_quat("Z", "Y").to_euler()
                    parts.append(limb)
                body = self.fuse(parts)
                body.name = "Body"
                head = add_ellipsoid("Head", (0, 0, 1.25), (0.42, 0.40, 0.42))
                clips = ["walk", "wave"]
                arm, skel, _ = auto_rig.build_rig_and_animations_in_blender(
                    [body, head], category="humanoid", clips=clips)
                self.assertLess(skel.heads[skel.bone_names.index("upper_arm_L"), 2], 0.88)  # on the body
                self.assertLess(auto_rig.audit_rig_deformation(arm, [body], clips)["max_p99_edge_stretch"], 2.5)
                # The lowest fingertips hang beside the hips and follow the leg, so look at mid-arm.
                middle = (Vector((0.16, 0, 0.74)) + Vector(hand)) / 2
                near_elbow = [(v.co - middle).length < 0.09 for v in body.data.vertices]
                self.assertGreater(self.limb_weights(body, skel, "arm_")[near_elbow].mean(), 0.4)

    def test_touching_legs_still_bend_at_the_knee(self):
        for leg_x in (0.08, 0.09):
            with self.subTest(leg_x=leg_x):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                body = self.one_piece([[(0.20 * s, 0, 1.40), (0.36 * s, 0, 0.82)] for s in (1, -1)], leg_x=leg_x)
                self.rig("humanoid", ["walk"], [body])
                shins = {g.index for g in body.vertex_groups if g.name.startswith(("shin", "foot"))}
                low = [sum(g.weight for g in v.groups if g.group in shins)
                       for v in body.data.vertices if 0.1 < v.co.z < 0.3]
                self.assertGreater(np.mean(low), 0.9)

    def test_one_raised_arm_does_not_tear_the_legs(self):
        body = self.one_piece([[(0.20, 0, 1.38), (0.62, 0, 1.75)], [(-0.20, 0, 1.40), (-0.36, 0, 0.82)]])
        clips = ["walk", "run"]
        arm, skel, _ = auto_rig.build_rig_and_animations_in_blender([body], category="humanoid", clips=clips)
        self.assertAlmostEqual(float(skel.heads[0, 0]), 0.0, delta=0.02)
        self.assertLess(self.region_stretch(arm, body, clips, lambda x, y, z: z < 0.7), 2.0)

    def test_box_torso_follows_both_sides_equally(self):
        # The box has no vertex near the midline, but it still spans both sides.
        parts = self.body()
        bpy.data.objects.remove(parts["Torso"])
        bpy.ops.mesh.primitive_cube_add(location=(0, 0, 1.15))
        parts["Torso"] = torso = bpy.context.object
        torso.name, torso.scale = "Torso", (0.24, 0.16, 0.36)
        bpy.context.view_layer.update()
        _, skel, _ = auto_rig.build_rig_and_animations_in_blender(
            list(parts.values()), category="humanoid", clips=["idle"])
        for limb in ("arm", "leg"):
            left, right = (float(self.limb_weights(torso, skel, f"{limb}_{side}").max()) for side in "LR")
            self.assertAlmostEqual(left, right, places=3, msg=limb)

    def one_mesh(self, name, *parts):
        bpy.ops.object.select_all(action="DESELECT")
        for obj in parts:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        bpy.ops.object.join()
        bpy.ops.object.transform_apply()  # so vertex coordinates below are world coordinates
        parts[0].name = name
        fuse = parts[0].modifiers.new("Fuse", "REMESH")
        fuse.mode, fuse.voxel_size = "VOXEL", 0.015
        bpy.ops.object.modifier_apply(modifier=fuse.name)
        return parts[0]

    def cylinder(self, x, bottom, top, radius):
        bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=top - bottom, location=(x, 0, (top + bottom) / 2))
        return bpy.context.object

    def test_long_coat_sleeves_follow_the_arm_and_its_skirt_the_legs(self):
        parts = self.body()
        for name in ("Arm_L", "Arm_R"):
            bpy.data.objects.remove(parts.pop(name))
        coat = self.one_mesh("Coat", parts.pop("Torso"), self.cylinder(0, 0.3, 1.0, 0.2),
                             *(self.cylinder(0.3 * sign, 0.8, 1.4, 0.055) for sign in (1, -1)))
        _, skel, _ = auto_rig.build_rig_and_animations_in_blender(
            [coat, *parts.values()], category="humanoid", clips=["walk"])
        at = np.array([v.co for v in coat.data.vertices])
        sleeve_ends = (np.abs(at[:, 0]) > 0.23) & (at[:, 2] < 0.92)
        skirt = (np.abs(at[:, 0]) < 0.21) & (at[:, 2] < 0.8)
        self.assertTrue(sleeve_ends.any() and skirt.any())
        self.assertLess(self.limb_weights(coat, skel, "leg_")[sleeve_ends].max(), 0.05)
        self.assertLess(self.limb_weights(coat, skel, "arm_")[skirt].max(), 0.05)

    def test_belt_moves_with_a_one_piece_body(self):
        import bmesh
        parts = self.body()
        body = self.one_mesh("Mascot", *(parts.pop(n) for n in (
            "Torso", "Leg_L", "Leg_R", "Boot_L", "Boot_R", "Arm_L", "Arm_R")),
            *(self.cylinder(0.13 * sign, 0.6, 1.0, 0.08) for sign in (1, -1)))  # joins the legs to the torso
        belt = body.copy()
        belt.data = body.data.copy()
        belt.name = "Belt"
        bpy.context.collection.objects.link(belt)
        bm = bmesh.new()
        bm.from_mesh(belt.data)
        spare = [f for f in bm.faces if not (0.66 < f.calc_center_median().z < 0.82
                                             and abs(f.calc_center_median().x) < 0.24)]
        bmesh.ops.delete(bm, geom=spare, context="FACES")
        bm.normal_update()
        for vert in bm.verts:
            vert.co += vert.normal * 0.0015
        bm.to_mesh(belt.data)
        bm.free()
        arm, _, clips = auto_rig.build_rig_and_animations_in_blender(
            [body, belt, *parts.values()], category="humanoid", clips=["walk", "run"])
        report = auto_rig.audit_rig_deformation(arm, [body, belt], clips)
        self.assertLess(report["max_p95_seam_crack_mm"], 10.0)

    def test_open_sleeve_and_mitt_keep_the_arm(self):
        import bmesh
        parts = self.body()
        for side, sign in (("L", 1), ("R", -1)):
            bpy.data.objects.remove(parts.pop(f"Arm_{side}"))
            for name, top, bottom in (("Sleeve", (0.21, 1.36), (0.33, 0.86)), ("Glove", (0.33, 0.86), (0.31, 0.66))):
                bm = bmesh.new()  # open tube from top to bottom
                rings = []
                for k in range(9):
                    x, z = (np.array(top) * (8 - k) + np.array(bottom) * k) / 8
                    rings.append([bm.verts.new((sign * (x + 0.07 * np.cos(a)), 0.07 * np.sin(a), z))
                                  for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)])
                for up, down in zip(rings, rings[1:]):
                    for i in range(16):
                        bm.faces.new((up[i], up[i - 1], down[i - 1], down[i]))
                mesh = bpy.data.meshes.new(name)
                bm.to_mesh(mesh)
                bm.free()
                parts[f"{name}_{side}"] = bpy.data.objects.new(f"{name}_{side}", mesh)
                bpy.context.collection.objects.link(parts[f"{name}_{side}"])
        _, skel, _ = auto_rig.build_rig_and_animations_in_blender(
            list(parts.values()), category="humanoid", clips=["walk"])
        for name in ("Sleeve_L", "Sleeve_R", "Glove_L", "Glove_R"):
            self.assertLess(self.limb_weights(parts[name], skel, "leg_").max(), 0.05, name)

    def test_sleeves_on_narrow_shoulders_keep_the_arm(self):
        parts = self.body()
        for side, sign in (("L", 1), ("R", -1)):
            bpy.data.objects.remove(parts.pop(f"Arm_{side}"))
            points, faces = [], []
            for k in range(25):  # puffed tube from beside the neck, past the hips
                t = k / 24
                x, z, r = 0.115 + 0.20 * t, 1.38 - 0.48 * t, 0.045 + 0.075 * np.sin(np.pi * t)
                points += [(sign * (x + r * np.cos(a)), r * np.sin(a), z)
                           for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
            faces = [(k * 24 + i, k * 24 + (i + 1) % 24, (k + 1) * 24 + (i + 1) % 24, (k + 1) * 24 + i)
                     for k in range(24) for i in range(24)]
            mesh = bpy.data.meshes.new("Sleeve")
            mesh.from_pydata(points, [], faces)
            parts[f"Sleeve_{side}"] = bpy.data.objects.new(f"Sleeve_{side}", mesh)
            bpy.context.collection.objects.link(parts[f"Sleeve_{side}"])
        auto_rig.build_rig_and_animations_in_blender(list(parts.values()), category="humanoid", clips=["wave"])
        for side in "LR":
            sleeve = parts[f"Sleeve_{side}"]
            hips = {g.index for g in sleeve.vertex_groups if g.name in ("hips", "spine")}
            pulled = [sum(g.weight for g in v.groups if g.group in hips) for v in sleeve.data.vertices]
            self.assertLess(max(pulled), 0.05, side)

    def test_open_waistcoat_stays_on_the_torso(self):
        for gap, arm_x, has_sleeves in ((0.065, 0.31, False), (0.05, 0.27, False), (0.065, 0.31, True)):
            with self.subTest(gap=gap, arm_x=arm_x, has_sleeves=has_sleeves):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                halves = []
                for side, sign in (("L", 1), ("R", -1)):
                    points = []
                    for z in np.linspace(0.85, 1.42, 21):
                        rx = 0.25 * max(1 - ((z - 1.15) / 0.37) ** 2, 0.15) ** 0.5
                        edge = np.arccos(min(gap / rx, 1.0))
                        points += [(sign * rx * np.cos(a), 0.68 * rx * np.sin(a), z) for a in np.linspace(-edge, edge, 33)]
                    faces = [(k * 33 + i, k * 33 + i + 1, (k + 1) * 33 + i + 1, (k + 1) * 33 + i)
                             for k in range(20) for i in range(32)]
                    if has_sleeves:
                        start = len(points)
                        points += [(sign * (arm_x + 0.08 * np.cos(a)), 0.08 * np.sin(a), z)
                                   for z in np.linspace(0.85, 1.36, 21) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
                        faces += [(start + k * 24 + i, start + k * 24 + (i + 1) % 24,
                                   start + (k + 1) * 24 + (i + 1) % 24, start + (k + 1) * 24 + i)
                                  for k in range(20) for i in range(24)]
                        # Sew the sleeve to the side of the jacket along the armhole.
                        faces += [(k * 33 + 16, start + k * 24 + 12, start + (k + 1) * 24 + 12, (k + 1) * 33 + 16)
                                  for k in range(14, 19)]
                    mesh = bpy.data.meshes.new(f"Waistcoat_{side}")
                    mesh.from_pydata(points, [], faces)
                    halves.append(bpy.data.objects.new(f"Waistcoat_{side}", mesh))
                    bpy.context.collection.objects.link(halves[-1])
                clips = ["run", "wave"]
                arm, _, _ = auto_rig.build_rig_and_animations_in_blender(
                    [*self.body(arm_x=arm_x).values(), *halves], category="humanoid", clips=clips)
                qa = auto_rig.audit_rig_deformation(arm, halves, clips)
                self.assertLess(qa["max_p99_edge_stretch"], 4.5 if has_sleeves else 3.5)

    def test_trim_on_a_cuff_or_boot_does_not_follow_the_skirt_beside_it(self):
        def disc(name, center):
            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.012, depth=0.004, location=center, rotation=(0, np.pi / 2, 0))
            bpy.context.object.name = name
            return bpy.context.object

        arm_x, leg_x = 0.34, 0.13
        cuff = arm_x - 0.06 * (1 - ((0.85 - 1.12) / 0.33) ** 2) ** 0.5 - 0.004
        boot = leg_x + 0.09 * (1 - ((0.11 - 0.07) / 0.07) ** 2) ** 0.5 + 0.003
        for name, limb, center, top, hem, bottom in (
            ("Stud", "arm_L", (cuff, 0, 0.85), 0.312, 0.312, 0.45), ("Lace", "leg_L", (boot, -0.06, 0.11), 0.21, 0.226, 0.06),
        ):
            with self.subTest(name):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                points = [((hem + (top - hem) * t) * np.cos(a), 0.9 * (hem + (top - hem) * t) * np.sin(a), bottom + (1 - bottom) * t)
                          for t in np.linspace(0, 1, 25) for a in np.linspace(0, 2 * np.pi, 48, endpoint=False)]
                faces = [(k * 48 + i, k * 48 + (i + 1) % 48, (k + 1) * 48 + (i + 1) % 48, (k + 1) * 48 + i)
                         for k in range(24) for i in range(48)]
                mesh = bpy.data.meshes.new("Skirt")
                mesh.from_pydata(points, [], faces)
                skirt = bpy.data.objects.new("Skirt", mesh)
                bpy.context.collection.objects.link(skirt)
                trim = disc(name, center)
                bpy.context.view_layer.update()
                _, skel, _ = auto_rig.build_rig_and_animations_in_blender(
                    [*self.body(arm_x=arm_x, leg_x=leg_x).values(), skirt, trim], category="humanoid", clips=["walk"])
                names = {g.index: g.name for g in trim.vertex_groups}
                cloth = max(sum(g.weight for g in v.groups if names[g.group] in ("hips", "thigh_L", "thigh_R"))
                            for v in trim.data.vertices)
                self.assertGreater(self.limb_weights(trim, skel, limb).min(), 0.9)
                self.assertLess(cloth, 0.1)

    def test_embroidery_across_the_middle_hangs_with_the_skirt(self):
        def tube(path, radius=0.004, closed=False):
            """Build a thin square tube along ``path``."""
            path = np.array(path)
            points = [tuple(p + radius * np.array(d)) for p in path for d in ((1, 0, 0), (0, -1, 0), (-1, 0, 0), (0, 0, 1))]
            count = len(path) if closed else len(path) - 1
            faces = [(4 * i + k, 4 * i + (k + 1) % 4, 4 * ((i + 1) % len(path)) + (k + 1) % 4, 4 * ((i + 1) % len(path)) + k)
                     for i in range(count) for k in range(4)]
            mesh = bpy.data.meshes.new("Embroidery")
            mesh.from_pydata(points, [], faces)
            obj = bpy.data.objects.new("Embroidery", mesh)
            bpy.context.collection.objects.link(obj)
            return obj

        def on_skirt(angle, z, lift=0.004):
            r = 0.34 - 0.13 * (z - 0.5) / 0.5 + lift
            return (r * np.cos(angle), 0.75 * r * np.sin(angle), z)

        points = [on_skirt(a, z, 0.0) for z in np.linspace(0.5, 1.0, 17)
                  for a in np.linspace(0, 2 * np.pi, 96, endpoint=False)]
        faces = [(i * 96 + k, i * 96 + (k + 1) % 96, (i + 1) * 96 + (k + 1) % 96, (i + 1) * 96 + k)
                 for i in range(16) for k in range(96)]
        mesh = bpy.data.meshes.new("Skirt")
        mesh.from_pydata(points, [], faces)
        skirt = bpy.data.objects.new("Skirt", mesh)
        bpy.context.collection.objects.link(skirt)
        around = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        trims = {
            "hem": tube([on_skirt(a, 0.52 + 0.012 * np.sin(8 * a)) for a in around], closed=True),
            "slanted hem": tube([on_skirt(a, 0.56 + 0.04 * np.sin(a)) for a in around], closed=True),
            "sprig": tube([on_skirt(-np.pi / 2 + a, 0.62 + a / 4) for a in np.linspace(-0.2, 0.2, 9)]),
        }
        arm, skel, _ = auto_rig.build_rig_and_animations_in_blender(
            [*self.body().values(), skirt, *trims.values()], category="humanoid", clips=["run"])
        cloth = np.array([v.co for v in skirt.data.vertices])
        for name, trim in trims.items():
            nearest = [int(np.linalg.norm(cloth - np.array(v.co), axis=1).argmin()) for v in trim.data.vertices]
            for limb in ("leg_L", "leg_R"):
                difference = self.limb_weights(trim, skel, limb) - self.limb_weights(skirt, skel, limb)[nearest]
                self.assertLess(np.abs(difference).max(), 0.15, (name, limb))

    def test_stitches_and_patch_move_with_the_torso_under_them(self):
        parts = self.body(arm_x=0.31)
        torso = parts["Torso"]
        points, faces, under = [], [], []
        for poly in torso.data.polygons:
            c = torso.matrix_world @ poly.center
            if not (c.x > 0.15 and c.z < 1.15):
                continue
            corners = [torso.matrix_world @ torso.data.vertices[i].co for i in poly.vertices]
            for shrink in (1.0, 0.3):  # one unwelded patch per polygon, and a small stitch on it
                faces.append(tuple(range(len(points), len(points) + len(corners))))
                points += [tuple(c + (p - c) * shrink * 0.98 + c.normalized() * 0.0015) for p in corners]
                under += [(list(poly.vertices), i, shrink * 0.98) for i in poly.vertices]
        mesh = bpy.data.meshes.new("Stitches")
        mesh.from_pydata(points, [], faces)
        stitches = bpy.data.objects.new("Stitches", mesh)
        bpy.context.collection.objects.link(stitches)
        _, skel, _ = auto_rig.build_rig_and_animations_in_blender(
            [*parts.values(), stitches], category="humanoid", clips=["walk"])
        for limb in ("leg_", "arm_"):
            on_torso = self.limb_weights(torso, skel, limb)
            surface = np.array([on_torso[face].mean() * (1 - part) + on_torso[corner] * part
                                for face, corner, part in under])
            # The torso is coarse, so the stitch takes the nearest corner's weight: up to 0.15 off here.
            self.assertLess(np.abs(self.limb_weights(stitches, skel, limb) - surface).max(), 0.2)

    def test_fibers_follow_the_mitt_they_grow_from(self):
        parts = self.body()
        mitt = add_ellipsoid("Mitt", (0.34, 0, 0.76), (0.12, 0.12, 0.12))
        roots = [mitt.matrix_world @ v.co for v in mitt.data.vertices]
        points = [p for r in roots for p in (tuple(r), (r.x, r.y - 0.01, r.z))]
        mesh = bpy.data.meshes.new("Mitt.fibers")
        mesh.from_pydata(points, [(i, i + 1) for i in range(0, len(points), 2)], [])
        fibers = bpy.data.objects.new("Mitt.fibers", mesh)
        bpy.context.collection.objects.link(fibers)
        _, skel, _ = auto_rig.build_rig_and_animations_in_blender(
            [*parts.values(), mitt, fibers], category="humanoid", clips=["walk"])
        self.assertLess(self.limb_weights(fibers, skel, "leg_").max(), 0.05)

    def test_low_mitts_crossing_the_knee_follow_one_limb(self):
        skel = auto_rig.fit_skeleton(np.array([[-0.24, -0.15, 0.0], [0.24, 0.15, 0.98]]), category="biped_ears", part_bounds={
            "HeadAndEars": ([-0.19, -0.15, 0.593], [0.19, 0.15, 0.98]),
            "Overalls": ([-0.20, -0.15, 0.143], [0.20, 0.15, 0.595]),
            "Sleeves": ([-0.21, -0.07, 0.423], [0.21, 0.07, 0.597]),
            "OvenMitts": ([-0.24, -0.07, 0.213], [0.24, 0.07, 0.377]),
            "Boots": ([-0.17, -0.12, 0.0], [0.17, 0.12, 0.148]),
        })
        mitt = add_ellipsoid("OvenMitt", (0.19, 0, 0.295), (0.05, 0.07, 0.082))
        points = np.array([mitt.matrix_world @ v.co for v in mitt.data.vertices])
        knee = skel.heads[skel.bone_names.index("shin_L"), 2]
        self.assertLess(points[:, 2].min(), knee)
        hold = auto_rig.choose_piece_limbs(points, np.zeros(len(points), int), skel)
        weights = auto_rig.compute_capsule_skin_weights(points, skel, part_hint=mitt.name, hold=hold)
        is_leg = np.array([region.startswith("leg_") for region in skel.regions])
        self.assertLess(weights[:, is_leg].sum(axis=1).max(), 0.05)

    def test_whole_character_named_after_hands_keeps_its_legs(self):
        parts = [
            add_ellipsoid("Torso", (0, 0, 1.15), (0.24, 0.16, 0.36)),
            add_ellipsoid("Head", (0, 0, 1.68), (0.15, 0.15, 0.18)),
        ]
        for sign in (1, -1):
            parts += [
                add_ellipsoid("Leg", (0.13 * sign, 0, 0.42), (0.09, 0.1, 0.44)),
                add_ellipsoid("Arm", (0.36 * sign, 0, 1.12), (0.06, 0.07, 0.33)),
            ]
        for part in parts:
            part.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        bpy.ops.object.join()
        body = parts[0]
        body.name = "HandCrafted_Mascot"
        _, skel, _ = auto_rig.build_rig_and_animations_in_blender([body], category="humanoid", clips=["walk"])
        region = dict(zip(skel.bone_names, skel.regions))
        groups = {g.index: region[g.name] for g in body.vertex_groups}
        points = [(v, body.matrix_world @ v.co) for v in body.data.vertices]
        legs = [v for v, p in points if p.z < 0.7 and 0.1 < abs(p.x) < 0.2]
        self.assertTrue(legs)
        for v in legs:
            self.assertGreater(sum(g.weight for g in v.groups if groups[g.group].startswith("leg_")), 0.8)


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
        # A real solver failure is not repeatable, so raise the error Blender raises.
        object_ops = mock.Mock(wraps=bpy.ops.object)
        object_ops.quadriflow_remesh.side_effect = RuntimeError("Error: QuadriFlow: Remeshing failed")
        ops = mock.Mock(wraps=bpy.ops, object=object_ops)
        with mock.patch.object(bpy, "ops", ops):
            low, _ = retopo_bake.quad_retopo_and_bake(high, target_faces=60, tex_size=16, bake_samples=1)
        object_ops.quadriflow_remesh.assert_called_once()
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


class ReferencePaint(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_paint_goes_where_the_fit_will_put_the_part(self):
        import detail
        import reference_paint

        def ball(u, v):
            a, h = 2 * np.pi * u, np.pi * (np.clip(v, .02, .98) - .5)
            return np.stack((.05 * np.cos(h) * np.cos(a), .05 * np.cos(h) * np.sin(a), .05 * np.sin(h)), -1)
        obj, _ = detail.soft_surface("Ball", ball, detail.material("Cloth", "a04030", vertex_color=True), "felt")
        y, x = np.mgrid[0:240, 0:240]
        image = np.full((240, 240, 3), .92)
        inside = np.hypot(x - 79.5, y - 119.5) < 60
        image[inside] = np.where((y < 120)[..., None], [.35, .14, .10], [.70, .28, .20])[inside]
        # The fit makes the ball twice as large and moves it a metre up; this camera looks at it from the back.
        fit = dict(motion=None, units={}, frame=dict(middle=[0, 0, 0], size=.1), scale=2.0, shift=[0, 0, 1.0],
                   cameras=[dict(azimuth=180.0, elevation=0.0, roll=0.0, distance=0.0, middle=[0, 0, 1.0],
                                 pixels=dict(per_size=120.0, size=.2, zero=[80.0, 120.0], picture=[240, 240]))])
        with mock.patch.object(reference_paint, "FIT", fit):
            report = reference_paint.paint_from_reference([obj], [image])
        self.assertGreater(report["coverage"]["Ball"], .25)
        at, shade = np.array([v.co for v in obj.data.vertices]), colors_of(obj)
        back = at[:, 1] > .02
        self.assertGreater(shade[back & (at[:, 2] < -.01)].mean(), 1.8 * shade[back & (at[:, 2] > .01)].mean())

    def test_a_pale_part_keeps_its_hue(self):
        import detail
        import reference_paint

        def sheet(u, v):
            return np.stack((.1 * (u - .5), 0 * u, .1 * (v - .5)), -1)
        obj = detail.surface("Cream", sheet, detail.material("Cream", "f0d0a0", vertex_color=True), 40, 40)
        image = np.full((240, 240, 3), .15)
        image[20:220, 20:220] = [.80, .69, .53]
        image[20:80, 20:220] = [.95, .82, .63]
        reference_paint.paint_from_reference([obj], [image])
        tint = np.array(obj.active_material["expected_tint"])
        self.assertAlmostEqual(tint[2] / tint[0], (.3515 / .8714), delta=.03)  # the given color, linear: blue by red

    def test_painting_stains_the_part_and_its_fibers_and_leaves_the_rest_alone(self):
        import detail
        import reference_paint

        def ball(u, v):
            a, h = 2 * np.pi * u, np.pi * (np.clip(v, .02, .98) - .5)
            return np.stack((.05 * np.cos(h) * np.cos(a), .05 * np.cos(h) * np.sin(a), .05 * np.sin(h)), -1)

        cloth = detail.material("Cloth", "a04030", vertex_color=True)
        fuzz = detail.material("Fuzz", "a04030", vertex_color=True)
        obj, _ = detail.soft_surface("Ball", ball, cloth, "felt", fiber_mat=fuzz)
        shared, _ = detail.soft_surface("Other", lambda u, v: ball(u, v) * .98, cloth, "felt", fiber_mat=fuzz)
        shared.children[0].name = "Ball.fibers.001"
        metal = detail.surface("Metal", lambda u, v: ball(u, v) * .5, detail.material("Metal", "808080", metal=1), 16, 8)
        before = colors_of(obj)
        tints = {m.name: list(m["expected_tint"]) for m in bpy.data.materials if "expected_tint" in m}

        # The picture shows the same cloth, dark above and pale below, on a plain backdrop.
        y, x = np.mgrid[0:240, 0:240]
        image = np.full((240, 240, 3), .92)
        inside = np.hypot(x - 119.5, y - 119.5) < 100
        image[inside] = np.where((y < 120)[..., None], [.35, .14, .10], [.70, .28, .20])[inside]
        report = reference_paint.paint_from_reference(bpy.data.objects[:], [image])

        self.assertEqual(set(report["coverage"]), {"Ball", "Other"})  # neither fibers nor metal
        front = np.array([v.co.y < -.02 for v in obj.data.vertices])
        up = np.array([v.co.z > .01 for v in obj.data.vertices])
        down = np.array([v.co.z < -.01 for v in obj.data.vertices])
        after = colors_of(obj)
        self.assertGreater(after[front & down].mean(), 2 * after[front & up].mean())
        # Wear from the soft finish survives inside each half.
        self.assertGreater(np.corrcoef(before[front & down, 0], after[front & down, 0])[0, 1], .5)
        fibers = next(c for c in obj.children)
        roots = np.array([v.co for v in fibers.data.vertices])[::7]
        tips = colors_of(fibers)[::7]
        facing = roots[:, 1] < -.02
        self.assertGreater(tips[facing & (roots[:, 2] < -.01)].mean(), 1.5 * tips[facing & (roots[:, 2] > .01)].mean())
        self.assertEqual(list(metal.active_material["expected_tint"]), tints["Metal"])
        ratio = np.array(fuzz["expected_tint"]) / np.array(cloth["expected_tint"])
        np.testing.assert_allclose(ratio, 1, atol=.02)  # shared by two parts, changed once
        # The usual color of the part is still the one the material was given.
        given = np.array(detail.hex_to_linear_rgba("a04030")[:3])
        shown = after.mean(axis=0) * np.array(cloth["expected_tint"]) / given
        self.assertTrue(((shown > .6) & (shown < 1.7)).all(), shown)

        with self.assertRaisesRegex(ValueError, "Nothing to paint"):
            reference_paint.paint_from_reference([metal], [image])

    @staticmethod
    def ball(size=.05):
        def fn(u, v):
            a, h = 2 * np.pi * u, np.pi * (np.clip(v, .02, .98) - .5)
            return np.stack((np.cos(h) * np.cos(a), np.cos(h) * np.sin(a), np.sin(h)), -1) * size
        return fn

    @staticmethod
    def picture(top, bottom):
        y, x = np.mgrid[0:240, 0:240]
        image = np.full((240, 240, 3), .92)
        inside = np.hypot(x - 119.5, y - 119.5) < 100
        image[inside] = np.where((y < 120)[..., None], top, bottom)[inside]
        return image

    def test_pale_and_shared_materials_keep_the_color_they_were_given(self):
        import detail

        def shown(obj, given):
            tint = np.array(obj.active_material["expected_tint"])
            return (colors_of(obj).mean(axis=0) * tint / np.array(detail.hex_to_linear_rgba(given)[:3]))

        pale = detail.material("Pale", "f4efe6", vertex_color=True)
        a, _ = detail.soft_surface("A", self.ball(), pale, "burlap")
        self.assertGreater(shown(a, "f4efe6").min(), .82)
        inside_out, _ = detail.soft_surface("Turned", lambda u, v: self.ball()(1 - u, v), detail.material(
            "Turned", "8a5a3a", vertex_color=True), "wool", fiber_mat=pale)
        tips = np.array([v.co for v in inside_out.children[0].data.vertices]).reshape(-1, 7, 3)
        grown = np.linalg.norm(tips[:, -1], axis=1) - np.linalg.norm(tips[:, 0], axis=1)
        self.assertGreater((grown > 0).mean(), .95)
        both = detail.material("Both", "8a5a3a", vertex_color=True)
        for name, kind in (("B", "linen"), ("C", "burlap")):
            obj, _ = detail.soft_surface(name, self.ball(), both, kind)
            np.testing.assert_allclose(shown(obj, "8a5a3a"), 1, atol=.15)
        metal = detail.material("Metal", "808080", metal=1)
        given = list(metal["expected_tint"])
        d = detail.surface("D", self.ball(), both, 160, 120)
        d.data.materials.append(metal)
        detail.soft_finish(d, "felt")
        self.assertEqual(list(metal["expected_tint"]), given)

    def test_painting_follows_moved_parts_and_treats_shared_fibers_evenly(self):
        import detail
        import reference_paint
        red, blue = (detail.material(n, c, vertex_color=True) for n, c in (("Red", "a04030"), ("Blue", "a04032")))
        fuzz = detail.material("Fuzz", "a04030", vertex_color=True)
        one, _ = detail.soft_surface("One", self.ball(), red, "felt", fiber_mat=red)
        two, _ = detail.soft_surface("Two", self.ball(.049), blue, "felt", fiber_mat=fuzz)
        for obj in (one, two):
            obj.location = (3, 0, 1)  # not evaluated yet when painting starts
        three = detail.surface("Three", self.ball(.048), blue, 64, 48)
        three.location = (3, 0, 1)
        detail.fibers(three, fuzz, 500, .003, .0002)
        reference_paint.paint_from_reference([one, two, three], [self.picture([.35, .14, .10], [.70, .28, .20])])
        points, shade = np.array([v.co for v in one.data.vertices]), colors_of(one).mean(axis=1)
        front = points[:, 1] < -.02
        self.assertGreater(shade[front & (points[:, 2] < -.01)].mean(), 2 * shade[front & (points[:, 2] > .01)].mean())
        given = np.array(detail.hex_to_linear_rgba("a04030")[:3])
        shown = colors_of(one).mean(axis=0) * np.array(red["expected_tint"]) / given
        self.assertTrue(((shown > .6) & (shown < 1.7)).all(), shown)  # its own fibers did not raise it again
        with self.assertRaisesRegex(ValueError, "already painted"):
            reference_paint.paint_from_reference([one], [self.picture([.3] * 3, [.3] * 3)])

    def test_a_16_bit_sheet_reads_like_an_8_bit_one(self):
        import reference_paint
        scene = bpy.context.scene
        scene.view_settings.view_transform = "Standard"
        image = bpy.data.images.new("Sheet", 4, 4, float_buffer=True)
        image.pixels.foreach_set(np.tile(np.array([.35, .05, .03, 1], dtype=np.float32), 16))
        seen = []
        with tempfile.TemporaryDirectory() as folder:
            for depth in ("8", "16"):
                scene.render.image_settings.file_format = "PNG"
                scene.render.image_settings.color_depth = depth
                path = str(Path(folder) / f"sheet{depth}.png")
                image.save_render(path)
                seen.append(reference_paint.load_views(path)[0][2, 2])
        np.testing.assert_allclose(seen[0], seen[1], atol=.01)
        self.assertGreater(seen[0][0], .55)  # sRGB, not linear

    def test_a_sheet_is_cut_into_views_from_the_top_left(self):
        import reference_paint
        sheet = bpy.data.images.new("Sheet", 8, 4)
        pixels = np.zeros((4, 8, 4), dtype=np.float32)
        pixels[..., 3] = 1
        pixels[2:, :4, 0] = 1  # Blender stores the bottom row first, so this is the top left view
        sheet.pixels.foreach_set(pixels.ravel())
        with tempfile.TemporaryDirectory() as folder:
            sheet.filepath_raw, sheet.file_format = str(Path(folder) / "sheet.png"), "PNG"
            sheet.save()
            views = reference_paint.load_views(sheet.filepath_raw, 2, 2)
        self.assertEqual([v.shape for v in views], [(2, 4, 3)] * 4)
        self.assertEqual([round(float(v[..., 0].mean())) for v in views], [1, 0, 0, 0])


class StudioLight(unittest.TestCase):
    def test_a_material_renders_in_about_the_color_it_was_given(self):
        here = Path(__file__).resolve().parent
        builder = f"import sys; sys.path.insert(0, {str(here)!r})" + """
import numpy as np
import detail
def build(*_):
    def ball(u, v):
        a, h = 2 * np.pi * u, np.pi * (np.clip(v, .01, .99) - .5)
        return np.stack((np.cos(h) * np.cos(a), np.cos(h) * np.sin(a), 1 + np.sin(h)), -1) * .05
    detail.surface("Ball", ball, detail.material("Gray", "777777", rough=.92), 48, 32)
    return dict(focus=(0, 0, .05), width=.05, match_view=dict(azimuth=0, elevation=0, ortho=True))
"""
        start = [bpy.app.binary_path, "-b", "--factory-startup", "-P"] if bpy.app.binary_path else [sys.executable]
        with tempfile.TemporaryDirectory() as folder:
            script, out = Path(folder) / "gray.py", Path(folder) / "out"
            script.write_text(builder)
            done = subprocess.run([*start, str(here / "studio.py"), "--", str(script), str(out), ""],
                                  capture_output=True, text=True)
            self.assertTrue((out / "matched.png").exists(), done.stdout[-800:] + done.stderr[-800:])
            image = bpy.data.images.load(str(out / "matched.png"))
            w, h = image.size
            pixels = np.empty(w * h * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            middle = pixels.reshape(h, w, 4)[h // 2 - 8:h // 2 + 8, w // 2 - 8:w // 2 + 8, :3].mean() * 255
        self.assertAlmostEqual(middle, 0x77, delta=14)


def colors_of(obj):
    data = obj.data.color_attributes["Color"].data
    out = np.empty(4 * len(data), dtype=np.float32)
    data.foreach_get("color", out)
    return out.reshape(-1, 4)[:, :3].astype(float)


class InsideView(unittest.TestCase):
    """A picture taken inside a closed room is matched from the same place, and lit from inside."""

    BUILDER = """
import bpy
def block(name, at, size, color):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    o = bpy.context.object
    o.name, o.scale = name, size
    bpy.ops.object.transform_apply(scale=True)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*color, 1)
    o.data.materials.append(m)
def build():
    gray = (.18, .18, .18)
    for name, at, size in (("Floor", (0, 1, -.05), (4, 5, .1)), ("Ceiling", (0, 1, 2.45), (4, 5, .1)), ("Back", (0, 3.55, 1.2), (4, .1, 2.4)),
                           ("Front", (0, -1.55, 1.2), (4, .1, 2.4)), ("Left", (-2.05, 1, 1.2), (.1, 5, 2.4)), ("Right", (2.05, 1, 1.2), (.1, 5, 2.4))):
        block(name, at, size, gray)
    block("Red", (-1, 2.5, .3), (.2, .2, .2), (.8, 0, 0))
    block("Blue", (1.2, 1.8, 1.5), (.2, .2, .2), (0, 0, .8))
"""

    def test_marks_land_where_the_camera_says(self):
        import json, scene_view
        camera = dict(location=[.3, -1, 1.3], azimuth=6, elevation=9, roll=3, lens=15, picture=[1600, 900])
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "room.py").write_text(self.BUILDER)
            (folder / "camera.json").write_text(json.dumps(camera))
            start = [bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1", "-P"] if bpy.app.binary_path else [sys.executable]
            done = subprocess.run([*start, str(Path(__file__).with_name("studio.py")), "--", str(folder / "room.py"), str(folder / "out"),
                                   "--camera", str(folder / "camera.json"), "--draft"], capture_output=True, text=True)
            picture = folder / "out" / "inside.png"
            self.assertTrue(picture.is_file(), done.stdout[-1500:] + done.stderr[-1500:])
            image = bpy.data.images.load(str(picture))
            wide, high = image.size
            px = np.array(image.pixels[:]).reshape(high, wide, 4)[::-1, :, :3]
            bpy.data.images.remove(image)
        self.assertEqual((wide, high), (1280, 720))
        for channel, at in ((0, (-1, 2.5, .3)), (2, (1.2, 1.8, 1.5))):
            others = px[..., [k for k in range(3) if k != channel]].max(axis=2)
            rows, columns = np.nonzero(px[..., channel] > 2 * others + .05)
            self.assertGreater(len(rows), 50)
            want = scene_view.to_pixels(camera, [at])[0] * 1280 / 1600
            self.assertLess(np.hypot(columns.mean() - want[0], rows.mean() - want[1]), 12, at)
        self.assertTrue(.2 < np.median(px) < .75, np.median(px))  # neither black nor washed out


class PhotoMatch(unittest.TestCase):
    """A made-up room is painted from a picture of it, looks like that picture, and can be taken apart."""

    BUILDER = """
import json, sys
from pathlib import Path
import numpy as np
import bpy
import detail, photo_paint
from photo_shapes import View, carve, cord, band, lay, level, wall
from pieces import piece
HERE = Path(__file__).resolve().parent
CAMERA = dict(location=[0, 0, 1.3], azimuth=0, elevation=24, roll=0, lens=20, picture=[640, 360])
def shapes(shift=0.0):
    view, mat = View(CAMERA), detail.material("Plain", "808080")
    see = lambda *p: [tuple(q) for q in view.see(np.array(p, float))]
    book = see((-.45, 1.5, .1), (-.1, 1.5, .1), (-.1, 1.75, .1), (-.45, 1.75, .1))
    t = np.arange(16) * np.pi / 8
    ball = [tuple(q) for q in np.array(see((.35, 1.7, .2)))[0] + 34 * np.stack([np.cos(t), np.sin(t)], 1)]
    hole = [tuple(q) for q in np.array(see((.35, 1.7, .2)))[0] + 9 * np.stack([np.cos(t), np.sin(t)], 1)]
    path = see((-.6, 1.2, 0), (-.2, 1.1, 0), (.3, 1.2, 0))
    with piece("Floor"):
        lay(view, "Floor", see((-3, .6, 0), (3, .6, 0), (4, 3, 0), (-4, 3, 0)), level(0), .05, mat)
    with piece("Wall"):
        lay(view, "Wall", see((-4, 3, 0), (4, 3, 0), (4, 3, 2.6), (-4, 3, 2.6)), wall((-1, 3), (1, 3)), .05, mat)
    with piece("Book"):
        lay(view, "Book", [(x + shift, y) for x, y in book], level(.1), .1, mat)
    with piece("Ring"):
        carve(view, "Ring", ball, view.upright((.35, 1.7, 0)), .1, mat, holes=[hole])
    with piece("Cord"):
        cord(view, "Cord", path, level(0), .012, mat)
    # The book's outline is what shows of it: its top and the side below the near edge.
    low = see((-.45, 1.5, 0), (-.1, 1.5, 0))
    full = [low[0], low[1], book[1], book[2], book[3], book[0]]
    return view, [["Book", {"outline": full}], ["Ring", {"outline": ball, "holes": [hole]}], ["Cord", {"outline": band(view, path, level(0), .012).tolist()}]]
def photograph(camera, name, without=()):
    # The picture is made by looking at the scene, with a pattern in each surface.
    view = View(camera)
    solids = [photo_paint._solid(o, o.name) for o in bpy.context.scene.objects if o.type == "MESH" and o.name not in without]
    x, y = np.meshgrid(np.arange(640), np.arange(360))
    px = np.stack([x.ravel(), y.ravel()], 1).astype(float)
    hit = photo_paint._look(solids, view, px)
    at = view.eye + view.rays(px + .5) * hit.reach[:, None]
    colors = dict(Floor=(.5, .4, .3), Wall=(.6, .65, .7), Book=(.8, .1, .1), Ring=(.1, .3, .8), Cord=(.05, .05, .05))
    paint = np.array([colors[s.piece] for s in solids] + [(.9, .9, .9)])[hit.owner]
    paint = paint * (1 + .15 * np.sin(at[:, :1] * 60) * np.sin(at[:, 1:2] * 60))
    image = photo_paint._store("photo", paint.reshape(360, 640, 3))
    image.filepath_raw, image.file_format = str(HERE / name), "PNG"
    image.save()
def build():
    view, outlines = shapes()
    photograph(CAMERA, "photo.png")
    photograph(CAMERA, "bare.png", ["Book"])
    photograph(dict(CAMERA, location=[.35, 0, 1.3]), "aside.png")
    photograph(dict(CAMERA, location=[.35, 0, 1.3]), "aside_bare.png", ["Book", "Ring", "Cord"])
    shift = float((HERE / "shift.txt").read_text())
    if shift:
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        view, outlines = shapes(shift)[0], outlines
    photo_paint.paint(view, HERE / "photo.png", {"pieces": outlines})
    return {}
"""

    def _studio(self, folder, source, out, *more):
        start = [bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1", "-P"] if bpy.app.binary_path else [sys.executable]
        done = subprocess.run([*start, str(Path(__file__).with_name("studio.py")), "--", str(folder / source), str(folder / out),
                               "--camera", str(folder / "camera.json"), *more], capture_output=True, text=True)
        self.assertTrue((folder / out / "inside.png").is_file(), done.stdout[-1500:] + done.stderr[-2500:])
        return folder / out

    def _pixels(self, path):
        import photo_paint
        return photo_paint._read(path)

    def test_a_painted_room_matches_and_comes_apart(self):
        import json, pieces
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "room.py").write_text(self.BUILDER)
            (folder / "camera.json").write_text(json.dumps(dict(location=[0, 0, 1.3], azimuth=0, elevation=24, roll=0, lens=20, picture=[640, 360])))
            (folder / "shift.txt").write_text("0")
            out = self._studio(folder, "room.py", "good")
            found = json.loads((out / "report.json").read_text())["photo"]
            self.assertGreater(found["same_color"], .97)
            for name in ("Book", "Ring"):
                self.assertGreater(found["shapes"][name]["shape"], .93, name)
            for name in ("difference.png", "shapes.png", "step_aside.png"):
                self.assertTrue((out / name).is_file(), name)
            photo, ours = self._pixels(folder / "photo.png"), self._pixels(out / "inside.png")
            self.assertEqual(photo.shape, ours.shape)
            doc = pieces.read_glb(out / "model.glb").doc
            self.assertIn("KHR_materials_unlit", doc["extensionsUsed"])
            # Taking the book away uncovers floor, not a hole or a red ghost.
            pieces.write_glb(pieces.remove(pieces.read_glb(out / "model.glb"), "Book"), folder / "less.glb")
            less = self._pixels(self._studio(folder, "less.glb", "less", "--draft") / "inside.png")
            bare = self._pixels(folder / "bare.png")
            place = np.abs(photo - bare).max(axis=2) > .1
            self.assertGreater(place.sum(), 1500)
            near = np.zeros_like(place)
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    near |= np.roll(place, (dy, dx), (0, 1))
            gap = np.abs(less - bare).max(axis=2)[near]  # where it stood, and just around it
            self.assertLess(np.median(gap), .08)
            self.assertGreater((gap < .2).mean(), .97)
            # From a step to the side only true shapes look right, whatever is painted on them.
            empty, true, ours = (self._pixels(p) for p in (folder / "aside_bare.png", folder / "aside.png", out / "step_aside.png"))
            objects = (np.abs(true - empty).max(axis=2) > .2) | (np.abs(ours - empty).max(axis=2) > .2)
            self.assertGreater(objects.sum(), 4000)
            self.assertGreater((np.abs(true - ours).max(axis=2) < .2)[objects].mean(), .85)
            (folder / "shift.txt").write_text("12")
            bad = json.loads((self._studio(folder, "room.py", "bad", "--draft") / "report.json").read_text())["photo"]
            self.assertIn("Book", bad["redo"])
            self.assertLess(bad["shapes"]["Book"]["shape"], .85)

    def test_any_picture_and_any_mesh_can_be_painted(self):
        import struct, zlib
        import photo_paint
        from photo_shapes import View
        with tempfile.TemporaryDirectory() as folder:
            def chunk(kind, data):
                return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
            deep = Path(folder) / "deep.png"  # a real picture of 16 bits, mid grey
            deep.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 36, 16, 2, 0, 0, 0))
                             + chunk(b"IDAT", zlib.compress((b"\0" + struct.pack(">3H", *[32768] * 3) * 64) * 36)) + chunk(b"IEND", b""))
            self.assertLess(np.abs(photo_paint._read(deep) - .5).max(), .02)
            for wide in (320, 6000):  # faces that cross the frame must keep the picture, however large it is
                bpy.ops.wm.read_factory_settings(use_empty=True)
                high = wide * 9 // 16
                stripes = np.zeros((high, wide, 3)) + (np.arange(wide) * 40 // wide % 2)[None, :, None] * .6 + .2
                image = photo_paint._store("wide", stripes)
                image.filepath_raw, image.file_format = str(Path(folder) / f"{wide}.png"), "PNG"
                image.save()
                bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 3, 1.2), rotation=(np.pi / 2, 0, 0))
                wall = bpy.context.object
                wall.name, wall.scale = "Wall", (9, 6, 1)
                for name, points, edges in (("Nothing", [], []), ("Line", [(0, 2, 1), (1, 2, 1)], [(0, 1)])):
                    data = bpy.data.meshes.new(name)
                    data.from_pydata(points, edges, [])
                    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, data))
                view = View(dict(location=[0, 0, 1.2], azimuth=0, elevation=0, roll=0, lens=20, picture=[wide, high]))
                if wide == 6000:
                    with self.assertRaisesRegex(ValueError, "at least three"):
                        photo_paint.paint(view, Path(folder) / f"{wide}.png", {"pieces": [["Wall", {"outline": []}]]})
                    # A coarser picture of the same wall keeps this quick: only the faces near the frame matter.
                    continue
                photo_paint.paint(view, Path(folder) / f"{wide}.png", {"pieces": []})
                data = wall.data
                seen = view.see(np.array([wall.matrix_world @ v.co for v in data.vertices]))
                frame = ((seen >= 0) & (seen <= (wide, high))).all(axis=1)
                flat = {k for k, m in enumerate(data.materials) if "usual" in m.name}
                self.assertFalse([p for p in data.polygons if p.material_index in flat and frame[list(p.vertices)].any()])
        view = View(dict(location=[0, 0, 0], azimuth=0, elevation=0, roll=0, lens=36, picture=[2400, 2400]))
        x, y = np.meshgrid(np.arange(2400) - 1200, np.arange(2400) - 1200)
        sheet = bpy.data.objects.new("Sheet", bpy.data.meshes.new("Sheet"))
        sheet.data.from_pydata([(-.3, 2, -.3), (.3, 2, -.3), (.3, 2, .3), (-.3, 2, .3)], [], [(0, 1, 2, 3)])
        bpy.context.scene.collection.objects.link(sheet)
        photo_paint._cut_fine(sheet, view, (abs(x) < 363) & (abs(y) < 363))  # an open sheet has edges, not a silhouette
        self.assertGreater(np.ptp(view.see(np.array([v.co for v in sheet.data.vertices]))[:, 0]), 723)
        for scale in ((1, 1, 1), (-1, 1, 1), (.5, 2, 1), (1, 1, 0)):  # also mirrored, stretched and flat ones meet their outline
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, radius=.3, location=(0, 2, 0))
            ball = bpy.context.object
            ball.scale = scale
            bpy.context.view_layer.update()
            before = np.ptp(view.see(np.array([ball.matrix_world @ v.co for v in ball.data.vertices]))[:, 0])
            mask = (x / (before / 2 + 2)) ** 2 + (y / 1400) ** 2 < 1
            photo_paint._cut_fine(ball, view, mask)
            after = np.ptp(view.see(np.array([ball.matrix_world @ v.co for v in ball.data.vertices]))[:, 0])
            self.assertGreater(after - before, 2, scale)
        for wide in (640, 2576, 6000, 12000):
            edge = photo_paint._longest_edge((wide, wide * 9 // 16))
            self.assertGreaterEqual(max(photo_paint.MARGIN, np.ceil(2.5 * edge)), 2 * edge)

    def test_shapes_are_closed_and_cover_their_outline(self):
        import detail, photo_shapes as shapes
        bpy.ops.wm.read_factory_settings(use_empty=True)
        view = shapes.View(dict(location=[0, 0, 1.3], azimuth=0, elevation=24, roll=0, lens=20, picture=[640, 360]))
        mat, square, hole = detail.material("M", "808080"), [(250, 200), (390, 190), (400, 300), (240, 310)], [(300, 240), (340, 240), (320, 270)]
        for name, make in dict(
                slab=lambda: shapes.lay(view, "s", square, shapes.level(.2), .03, mat, holes=[hole]),
                blown=lambda: shapes.carve(view, "b", square, view.upright((0, 2, 0)), .2, mat, holes=[hole]),
                lying=lambda: shapes.carve(view, "l", square, shapes.level(0), .1, mat, rest=1, limits=[shapes.level(0)]),
                cord=lambda: shapes.cord(view, "c", [(200, 300), (300, 250), (420, 280)], shapes.level(0), .01, mat)).items():
            with self.subTest(name):
                obj = make()
                uses = {}
                for polygon in obj.data.polygons:
                    ids = list(polygon.vertices)
                    for edge in zip(ids, ids[1:] + ids[:1]):
                        uses[edge] = uses.get(edge, 0) + 1
                self.assertTrue(all(n == 1 and uses.get(edge[::-1]) == 1 for edge, n in uses.items()), "open, or turned inside out in places")
                points = np.array([v.co for v in obj.data.vertices])
                volume = sum(np.dot(points[p.vertices[0]], np.cross(points[p.vertices[1]], points[p.vertices[2]])) for p in obj.data.polygons)
                self.assertGreater(volume, 0)
                self.assertGreater(points[:, 2].min(), -.001 if name in ("lying", "cord") else -9)
        # Straps, frames, sharp corners and few points: closed, as thick as asked, and no wider than drawn.
        big = shapes.View(dict(location=[0, 0, 1.3], azimuth=0, elevation=24, roll=0, lens=20, picture=[1600, 900]))
        box = lambda x, y, w, h: [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        stick = [(790, 400), (790, 300), (720, 220), (800, 150), (880, 220), (810, 300), (810, 700), (790, 700)]
        for name, outline, holes in (("strap", box(500, 400, 600, 12), []), ("frame", box(500, 250, 400, 400), [box(510, 260, 380, 380)]),
                                     ("square", box(500, 250, 400, 400), []), ("stick", stick, []), ("three", [(500, 300), (900, 350), (650, 600)], []),
                                     ("slot", [(500, 300), (700, 300), (700, 600), (720, 600), (720, 300), (920, 300), (920, 700), (500, 700)], [])):
            for smooth in (False, True):
                with self.subTest(name, smooth=smooth):
                    data = shapes.carve(big, name, outline, big.upright((0, 2, 0)), .05, mat, holes=holes, smooth=smooth).data
                    uses = {}
                    for polygon in data.polygons:
                        ids = list(polygon.vertices)
                        for edge in zip(ids, ids[1:] + ids[:1]):
                            uses[edge] = uses.get(edge, 0) + 1
                    self.assertTrue(all(n == 1 and uses.get(edge[::-1]) == 1 for edge, n in uses.items()))
                    points = np.array([v.co for v in data.vertices])
                    self.assertGreater(np.ptp((points - big.eye) @ -big.out / np.linalg.norm(big.out)), .03)
                    drawn, ours = np.array(outline, float), big.see(points)
                    slack = 12 if smooth else .5
                    self.assertTrue((ours.min(axis=0) > drawn.min(axis=0) - slack).all() and (ours.max(axis=0) < drawn.max(axis=0) + slack).all())
        twice = shapes.cord(view, "c", [(200, 300), (300, 250), (300, 250), (420, 280)], shapes.level(0), .01, mat)
        self.assertTrue(all(p.area > 1e-9 for p in twice.data.polygons))
        for message, wrong in (("no area", lambda: shapes.lay(view, "x", [(1, 1), (5, 5), (9, 9)], shapes.level(0), .1, mat)),
                               ("step", lambda: shapes.lay(view, "x", square, shapes.level(0), .1, mat, step=0)),
                               ("radius", lambda: shapes.cord(view, "x", [(200, 300), (300, 250)], shapes.level(0), 0, mat)),
                               ("lifts", lambda: shapes.cord(view, "x", [(200, 300), (300, 250)], shapes.level(0), .1, mat, lifts=[0]))):
            with self.assertRaisesRegex(ValueError, message):
                wrong()
        with self.assertRaisesRegex(ValueError, "two different"):
            shapes.cord(view, "c", [(200, 300), (200, 300)], shapes.level(0), .01, mat)
        # Something tall reaches above the horizon, where no line of sight meets the floor.
        tall = [tuple(p) for p in view.see(np.array([(-.3, 3, 0), (.3, 3, 0), (.3, 3, 1.75), (-.3, 3, 1.75)]))]
        points = np.array([v.co for v in shapes.carve(view, "t", tall, view.upright((0, 3, 0)), .3, mat, limits=[shapes.level(0)]).data.vertices])
        self.assertTrue(-.001 < points[:, 2].min() < .05 and points[:, 2].max() > 1.6, (points.min(axis=0), points.max(axis=0)))
        with self.assertRaisesRegex(ValueError, "crosses"):
            shapes.lay(view, "x", [(250, 200), (400, 300), (390, 190), (240, 310)], shapes.level(.2), .03, mat)


class PhotoLight(unittest.TestCase):
    """The lamps of a made-up room are found from its picture, and their shadows leave it."""

    COLORS = dict(Floor=(.35, .28, .2), Back=(.5, .5, .52), Left=(.5, .5, .52), Right=(.5, .5, .52), Front=(.5, .5, .52),
                  Ceiling=(.8, .8, .8), Box=(.6, .1, .08), Paper=(.8, .8, .78))

    def test_light_and_shadows_are_taken_out(self):
        import photo_light, photo_paint
        from photo_shapes import View, box_blur
        from reference_paint import srgb_to_linear
        bpy.ops.wm.read_factory_settings(use_empty=True)
        for name, at, size in (("Floor", (0, .5, -.05), (4, 4, .1)), ("Ceiling", (0, .5, 2.45), (4, 4, .1)), ("Back", (0, 2.55, 1.2), (4, .1, 2.4)),
                               ("Front", (0, -1.55, 1.2), (4, .1, 2.4)), ("Left", (-2.05, .5, 1.2), (.1, 4, 2.4)), ("Right", (2.05, .5, 1.2), (.1, 4, 2.4)),
                               ("Box", (-.6, 1.2, .3), (.5, .4, .6)), ("Paper", (.5, .7, .01), (.3, .4, .02))):
            bpy.ops.mesh.primitive_cube_add(size=1, location=at)
            bpy.context.object.name, bpy.context.object.scale = name, size
            bpy.ops.object.transform_apply(scale=True)
            bpy.context.object.data.materials.append(bpy.data.materials.new("own " + name))
        view = View(dict(location=[0, -1.2, 1.4], azimuth=0, elevation=18, roll=0, lens=18, picture=[640, 360]))
        plain, true = ["Floor", ["Back", "Left", "Right"]], [(-.9, .4), (1.1, 1.2)]
        with tempfile.TemporaryDirectory() as folder:
            photo, colors = str(Path(folder) / "photo.png"), str(Path(folder) / "colors.png")
            with photo_light._clay(view, (640, 360), 128, {n: np.array(c) for n, c in self.COLORS.items()}) as scene:
                lit = photo_light._render(scene, [dict(xyz=(*true[0], 2.38), watts=60), dict(xyz=(*true[1], 2.38), watts=30)], folder)
            image = photo_paint._store("photo", photo_paint._display(lit / np.percentile(lit, 99.5) * .8))
            image.filepath_raw, image.file_format = photo, "PNG"
            image.save()
            found = photo_light.find_lamps(view, photo, plain, 2.4)
            done = photo_light.without_light(view, photo, found["lights"], colors, plain, white="Paper")
            before, after = (srgb_to_linear(photo_paint._read(p)).mean(axis=2) for p in (photo, colors))
        self.assertEqual(found["warnings"], [])
        given = [0.0, 0.0]  # two lamps close together may stand for one: the light is the same
        for lamp in found["lights"]:
            far = [np.hypot(lamp["xyz"][0] - at[0], lamp["xyz"][1] - at[1]) for at in true]
            if lamp["watts"] > .25 * max(each["watts"] for each in found["lights"]):
                self.assertLess(min(far), .3, found["lights"])
            given[int(np.argmin(far))] += lamp["watts"]
        self.assertTrue(1.5 < given[0] / given[1] < 2.7, found["lights"])
        self.assertLess(found["off"], .06)
        for name in ("Floor", "Back", "Left", "Right", "Box", "Paper"):
            np.testing.assert_allclose(done["colors"][name], self.COLORS[name], rtol=.15, atol=.02, err_msg=f"{name} {found}")
        owner, names = photo_light._seen(view, (640, 360))
        for name in ("Floor", "Back", "Left", "Right"):  # what varied with the light is even now, shadows included
            inner = box_blur((owner == names.index(name)).astype(float), 3) > .999
            low, high = np.percentile(before[inner], [3, 97])
            self.assertGreater(high / low, 1.5)
            low, high = np.percentile(after[inner], [.5, 99.5])
            self.assertLess(high / low, 1.1, name)
        self.assertEqual({o.material_slots[0].material.name for o in bpy.context.scene.objects if o.type == "MESH"}, {"own " + n for n in self.COLORS})
        self.assertEqual([lamp["color"] for lamp in found["lights"]], [[1, 1, 1]] * len(found["lights"]))
        with self.assertRaisesRegex(ValueError, "at least one lamp"):
            photo_light.without_light(view, photo, [], colors)
        self.assertEqual(done["warnings"], [])
        mats = [bpy.data.materials.new(n) for n in ("mesh", "mine")]
        one = bpy.data.objects["Box"]
        two = bpy.data.objects.new("Box_2", one.data)
        two.location.x = 1.2
        bpy.context.scene.collection.objects.link(two)
        one.data.materials[0] = mats[0]
        two.material_slots[0].link, two.material_slots[0].material = "OBJECT", mats[1]
        with photo_light._clay(view, (64, 36), 1, {}):
            self.assertNotEqual(one.material_slots[0].material, two.material_slots[0].material)
        self.assertEqual((one.material_slots[0].material, two.material_slots[0].material, one.data.materials[0]), (mats[0], mats[1], mats[0]))
        bpy.data.objects.remove(two)
        one.data.materials[0] = bpy.data.materials["own Box"]
        self.assertEqual((len(bpy.data.worlds), len(bpy.data.cameras), len(bpy.data.lights)), (0, 0, 0))
        extra = bpy.data.objects["Paper"].modifiers.new("Two", "ARRAY")
        extra.relative_offset_displace = (0, 1.5, 0)
        bpy.context.view_layer.update()
        self.assertGreater((photo_light._seen(view, (640, 360))[0] == names.index("Paper")).sum(), 1.3 * (owner == names.index("Paper")).sum())
        with self.assertRaisesRegex(ValueError, "Not found: Sky"):
            photo_light.find_lamps(view, photo, ["Sky"], 2.4)


def _block(name, at, size, over=(), turn=(0, 0, 0)):
    from pieces import piece
    with piece(name, over=over):
        bpy.ops.mesh.primitive_cube_add(size=1, location=at, rotation=turn)
        obj = bpy.context.object
        obj.name, obj.scale = name, size
        bpy.ops.object.transform_apply(scale=True)
    return obj


class Support(unittest.TestCase):
    """What could not stand is named, and nothing else is."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        _block("Floor", (0, 0, -.05), (6, 6, .1))
        _block("Wall", (0, 2.05, 1.2), (6, .1, 2.4))
        _block("Table", (0, 0, .35), (1, .6, .7))

    def notes(self):
        from scene_physics import check_support
        bpy.context.view_layer.update()
        return check_support([o for o in bpy.context.scene.objects if o.type == "MESH"])

    def test_what_stands_leans_or_is_fixed_passes(self):
        _block("Mug", (.2, .1, .75), (.08, .08, .1))
        _block("Tray", (-.42, 0, .71), (.4, .3, .02))  # reaches over the edge, but its middle is on the table
        _block("Socket", (1.5, 1.995, .4), (.08, .01, .12), over="Wall")
        lean = _block("Board", (2, 1.84, .5), (.2, .02, 1), turn=(-.3, 0, 0))
        bpy.context.view_layer.update()
        spots = np.array([lean.matrix_world @ v.co for v in lean.data.vertices])
        lean.location.z -= spots[:, 2].min()
        lean.location.y += 2 - spots[:, 1].max()
        self.assertEqual(self.notes(), [])

    def test_faults_are_named(self):
        _block("Kite", (1.5, -1, 1.2), (.3, .3, .02))
        _block("Book", (.62, 0, .72), (.3, .2, .04))
        _block("Crate", (-.5, -.3, .2), (.3, .3, .4))
        _block("Clock", (-1, 1.98, 1.5), (.3, .04, .3))
        notes = self.notes()
        self.assertEqual(len(notes), 4, notes)
        for part in ("Kite hangs in the air, 1190 mm", "Book would tip over", "inside each other", "Clock is held only from the side, by Wall"):
            self.assertTrue(any(part in n for n in notes), (part, notes))

    def test_a_piece_is_set_down(self):
        from scene_physics import settle
        kite = _block("Kite", (.1, 0, 1.2), (.3, .3, .02))
        self.assertAlmostEqual(settle("Kite")["Kite"], .49, places=3)
        bpy.context.view_layer.update()
        self.assertAlmostEqual(min((kite.matrix_world @ v.co).z for v in kite.data.vertices), .7, places=3)
        self.assertEqual(self.notes(), [])
        with self.assertRaisesRegex(ValueError, "no piece 'Bird'"):
            settle("Bird")

    def test_open_shapes_have_no_inside(self):
        import detail
        from pieces import piece
        mat = detail.material("Clay", "808080")
        with piece("Cup"):  # one skin, open above
            bpy.ops.mesh.primitive_cylinder_add(radius=.04, depth=.1, location=(.2, 0, .75), end_fill_type="NOTHING")
            bpy.context.object.name = "Cup"
        with piece("Pen"):
            detail.lathe("Pen", (.2, 0, .701), (0, 0, 1), [(0, 0), (.004, 0), (.004, .14), (0, .14)], mat)
        self.assertEqual([n for n in self.notes() if "inside" in n], [])

    def test_a_piece_sunk_a_little_is_not_called_fixed(self):
        from scene_physics import settle
        _block("Mug", (.2, .1, .74), (.08, .08, .1))  # 10 mm into the table
        self.assertEqual(self.notes(), [])
        with self.assertRaisesRegex(ValueError, "Mug is already 10 mm inside Table"):
            settle("Mug")

    def test_joined_pieces_move_together(self):
        from scene_physics import settle
        lamp = _block("Lamp", (.1, 0, .85), (.06, .06, .2))  # 50 mm above the table
        shade = _block("Shade", (.1, 0, .93), (.2, .2, .12), over="Lamp")
        peg = _block("Peg", (0, 1.99, 1.5), (.03, .1, .03), over="Wall")
        self.assertAlmostEqual(settle(["Lamp"])["Lamp"], .05, places=3)
        self.assertEqual(settle("Peg")["Peg"], 0)

        def low(o):
            return min((o.matrix_world @ v.co).z for v in o.data.vertices)
        self.assertAlmostEqual(low(lamp), .7, places=3)
        self.assertAlmostEqual(low(shade), .82, places=3)
        self.assertAlmostEqual(low(peg), 1.485, places=3)

    def test_modifiers_and_parents_count(self):
        from pieces import piece
        from scene_physics import settle
        child = _block("Knob", (1.5, -1, 1.35), (.05, .05, .1))
        pot = _block("Pot", (1.5, -1, 1.2), (.4, .4, .2))
        for o in (child, pot):
            o["piece"] = "Pot"
        bpy.context.view_layer.update()
        child.parent, child.matrix_parent_inverse = pot, pot.matrix_world.inverted()
        pot.modifiers.new("Round", "SUBSURF").levels = 2
        settle("Pot")
        graph = bpy.context.evaluated_depsgraph_get()

        def low(o):
            shown = o.evaluated_get(graph)
            return min((shown.matrix_world @ v.co).z for v in shown.data.vertices)
        self.assertAlmostEqual(low(pot), 0, places=3)
        self.assertAlmostEqual(low(child) - low(pot), 1.3 - 1.2 + .1, delta=.08)
        self.assertGreater(low(child), .1)

    def test_something_soft_rests_on_an_area(self):
        from pieces import piece
        from scene_physics import settle
        with piece("Balloon"):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=.2, location=(-1.5, -1, .6))
            bpy.context.object.name = "Balloon"
        settle("Balloon", sag=.02)
        bpy.context.view_layer.update()
        ball = bpy.data.objects["Balloon"]
        z = np.array([(ball.matrix_world @ v.co).z for v in ball.data.vertices])
        self.assertAlmostEqual(z.min(), 0, places=3)
        self.assertGreater((z < .001).sum(), 40)
        self.assertEqual(self.notes(), [])


class LitStudio(unittest.TestCase):
    """A lit scene renders from its photo's place and from all sides, also from a small photo and past a tall cupboard."""

    BUILDER = """
import bpy, numpy as np
from pathlib import Path
import photo_paint
from photo_shapes import View
from pieces import piece
import json
HERE = Path(__file__).parent
def build():
    for name, at, size in (("Floor", (0, 0, -.05), (4, 4, .1)), ("Ceiling", (0, 0, 2.45), (4, 4, .1)), ("Back", (0, 2.05, 1.2), (4, .1, 2.4)),
                           ("Front", (0, -2.05, 1.2), (4, .1, 2.4)), ("Left", (-2.05, 0, 1.2), (.1, 4, 2.4)), ("Right", (2.05, 0, 1.2), (.1, 4, 2.4)),
                           ("Cupboard", (0, 0, 1), (.6, .6, 2))):
        with piece(name):
            bpy.ops.mesh.primitive_cube_add(size=1, location=at)
            bpy.context.object.name, bpy.context.object.scale = name, size
            bpy.ops.object.transform_apply(scale=True)
    view = View(json.loads((HERE / "camera.json").read_text()))
    image = photo_paint._store("photo", np.full((180, 320, 3), .5))
    image.filepath_raw, image.file_format = str(HERE / "photo.png"), "PNG"
    image.save()
    photo_paint.paint(view, HERE / "photo.png", {"pieces": []}, colors=HERE / "photo.png")
    return dict(lights=[dict(xyz=(1, -1, 2.38), size=.2, watts=60, color=(1, 1, 1))])
"""

    def test_every_side_is_shown(self):
        import photo_paint
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "scene.py").write_text(self.BUILDER)
            (folder / "camera.json").write_text(json.dumps(dict(location=[.8, -1.8, 1.4], azimuth=20, elevation=10, roll=0, lens=18, picture=[320, 180])))
            start = [bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1", "-P"] if bpy.app.binary_path else [sys.executable]
            done = subprocess.run([*start, str(Path(__file__).with_name("studio.py")), "--", str(folder / "scene.py"), str(folder / "out"), "--camera", str(folder / "camera.json")],
                                  capture_output=True, text=True)
            # Judge by the files: Blender 4.2 as a Python module may crash while it closes, after all work is done.
            self.assertTrue((folder / "out" / "around_right.png").is_file(), done.stdout[-1500:] + done.stderr[-1500:])
            for name in ("inside", "around_left", "around_far", "around_right"):
                shown = photo_paint._read(folder / "out" / f"{name}.png")
                self.assertGreater(np.median(shown), .08, name)  # not from inside the cupboard, nor from outside
            self.assertEqual(shown.shape[:2], (720, 1280))
            self.assertTrue(json.loads((folder / "out" / "camera_lit.json").read_text())["relit"])


class FittedShape(unittest.TestCase):
    """What shape_fit.py calculates outside Blender is what studio.py exports and shows."""

    BUILDER = """
import bpy
from pieces import piece
def build():
    for name, at, size in (("Body", (0, 0, .5), (.2, .15, .5)), ("Arm", (.25, -.05, .6), (.16, .05, .05)), ("Tail", (0, .3, .3), (.05, .2, .05))):
        with piece(name):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, location=at, scale=size, rotation=(0, .3, 0))
            bpy.context.object.name = name
            bpy.ops.object.shade_smooth()
"""

    def test_the_studio_shows_the_fitted_shape_from_the_angles_of_the_pictures(self):
        import photo_paint
        import shape_fit
        from glb_shape import parts_of, spread
        from mask_tools import close_gaps, overlap
        from pieces import list_pieces, read_glb
        from shape_solver import FIELD, Solver, View
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "builder.py").write_text(self.BUILDER)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            scope = {}
            exec(compile(self.BUILDER, "builder", "exec"), scope)
            scope["build"]()
            bpy.ops.export_scene.gltf(filepath=str(folder / "made.glb"), export_apply=True, export_format="GLB", export_extras=True)
            model = read_glb(folder / "made.glb")
            yard = np.zeros((200, 200), bool)
            yard[20:180, 60:150] = True  # broader than the model
            with mock.patch.object(shape_fit, "POINTS", 40_000), mock.patch("shape_solver.COUNT", 3000), mock.patch.object(shape_fit, "UNLIKE", 0):
                fitted, fit = shape_fit.fit_model(model, [yard, yard], [0.0, 90.0], turn=1)
            self.assertIsNotNone(fit["motion"])
            fit["cameras"][0].update(azimuth=25.0, elevation=15.0, roll=12.0)
            fit["cameras"].append(None)
            (folder / "fit.json").write_text(json.dumps(fit))
            start = [bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1", "-P"] if bpy.app.binary_path else [sys.executable]
            done = subprocess.run([*start, str(Path(__file__).with_name("studio.py")), "--", str(folder / "builder.py"), str(folder / "out"), "--blend",
                                   "--fit", str(folder / "fit.json")], capture_output=True, text=True)
            out = folder / "out"
            self.assertTrue((out / "v1.png").is_file() and (out / "views.json").is_file(), done.stdout[-1500:] + done.stderr[-1500:])
            self.assertFalse((out / "v2.png").exists())
            shown = read_glb(out / "model.glb")
            self.assertEqual(sorted(list_pieces(shown)), ["Arm", "Body", "Tail"])
            for a, b in zip(parts_of(shown), parts_of(fitted)):
                np.testing.assert_allclose(a.points, b.points, atol=1e-5)
            points = spread(parts_of(shown), 400_000)[0]
            for k in (0, 1):
                cam = fit["cameras"][k]
                size = cam["width"] / FIELD
                box = (points - cam["middle"]) / size
                see = Solver(box[:50], np.zeros(50, int), [View(cam["azimuth"], cam["elevation"], cam["roll"], cam["distance"] / size)], [np.ones((8, 8), bool)], move=False, bend=False)
                at = np.floor((see.project(box.astype(np.float32), 0)[0] / FIELD) * 720 + [400, 360]).astype(int)
                calculated = np.zeros((720, 800), bool)
                calculated[at[:, 1], at[:, 0]] = True
                picture = photo_paint._read(out / f"v{k}.png")[..., :3]
                outline = photo_paint._read(out / "outlines" / f"v{k}.png")[..., 0] > .5
                self.assertGreater(overlap(close_gaps(calculated), outline), .98)
                self.assertGreater(picture[~outline].min(), .4)  # the backdrop is white, but for the soft rim
                self.assertEqual(picture[0, 0].round(3).tolist(), [1, 1, 1])
            bpy.ops.wm.open_mainfile(filepath=str(out / "master.blend"))
            tall = [(o.matrix_world @ v.co).x for o in bpy.data.objects if o.type == "MESH" and o.name in ("Body", "Arm", "Tail") for v in o.data.vertices]
            self.assertAlmostEqual(max(tall), max(p.points[:, 0].max() for p in parts_of(fitted)), places=4)


class LitPaint(unittest.TestCase):
    """A photo without its light is painted on as real materials."""

    def test_pieces_get_what_they_are_made_of(self):
        import photo_paint
        from photo_shapes import View
        from pieces import guessed, piece
        bpy.ops.wm.read_factory_settings(use_empty=True)
        view = View(dict(location=[0, -2, 1], azimuth=0, elevation=10, roll=0, lens=24, picture=[320, 180]))
        _block("Floor", (0, 0, -.05), (4, 4, .1))
        _block("Foil", (-.4, .5, .2), (.4, .4, .4))
        _block("Chair", (.5, .5, .2), (.4, .4, .4))
        own = bpy.data.materials.new("beech")
        own.use_nodes = True
        with piece("Chair"), guessed():
            bpy.ops.mesh.primitive_cube_add(size=.1, location=(.5, .75, .2))
            bpy.context.object.name = "Chair_Back"
            bpy.context.object.data.materials.append(own)
        with tempfile.TemporaryDirectory() as folder:
            for name, shade in (("photo", .5), ("colors", .7)):
                image = photo_paint._store(name, np.full((180, 320, 3), shade))
                image.filepath_raw, image.file_format = str(Path(folder) / f"{name}.png"), "PNG"
                image.save()
            photo, colors = (str(Path(folder) / f"{n}.png") for n in ("photo", "colors"))
            with self.assertRaisesRegex(ValueError, "looks= needs colors="):
                photo_paint.paint(view, photo, {"pieces": []}, looks={"Foil": {}})
            with self.assertRaisesRegex(ValueError, "not built: Sky"):
                photo_paint.paint(view, photo, {"pieces": []}, colors=colors, looks={"Sky": {}})
            for look, says in ((dict(color="#fff"), "six hex digits"), (dict(roughness=.5), "takes"), (dict(rough=3), "from 0 to 1")):
                with self.assertRaisesRegex(ValueError, says):
                    photo_paint.paint(view, photo, {"pieces": []}, colors=colors, looks={"Chair": look})
            photo_paint.paint(view, photo, {"pieces": []}, colors=colors,
                              looks={"Foil": dict(metal=1.0, rough=.2, color="d9a520"), "Floor": dict(rough=.9)})
        self.assertTrue(photo_paint.LAST["lit"])

        def face(name, key):
            return bpy.data.objects[name].data.materials[0].node_tree.nodes["Principled BSDF"].inputs[key]
        self.assertEqual(face("Foil", "Metallic").default_value, 1)
        self.assertFalse(face("Foil", "Base Color").is_linked)
        self.assertAlmostEqual(face("Floor", "Roughness").default_value, .9, places=5)
        self.assertTrue(face("Floor", "Base Color").is_linked)
        self.assertEqual(bpy.data.objects["Chair_Back"].data.materials[0], own)
        self.assertEqual(list(photo_paint.LAST["report"]["unfinished"]), ["Chair"])  # its far sides have one flat color
        shown = face("Floor", "Base Color").links[0].from_node.image
        self.assertAlmostEqual(shown.pixels[0], .7, delta=.01)  # painted from the colors, not from the photo

    def test_known_sides_are_not_smeared(self):
        import photo_paint
        from photo_shapes import View
        from pieces import piece
        view = View(dict(location=[0, -2, .5], azimuth=0, elevation=0, roll=0, lens=24, picture=[320, 180]))
        for look, sides in (({}, False), (dict(behind="ff0000"), True)):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            with piece("Ball"):
                bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=.4, location=(0, 0, .5))
                bpy.context.object.name = "Ball"
            with tempfile.TemporaryDirectory() as folder:
                image = photo_paint._store("photo", np.full((180, 320, 3), .5))
                image.filepath_raw, image.file_format = str(Path(folder) / "photo.png"), "PNG"
                image.save()
                photo_paint.paint(view, image.filepath_raw, {"pieces": []}, colors=image.filepath_raw, looks={"Ball": look})
            ball = bpy.data.objects["Ball"]
            names = [m.name for m in ball.data.materials]
            used = {names[p.material_index].split()[-1] for p in ball.data.polygons if p.center.y > .1}  # the far half
            self.assertEqual(used == {"behind"}, sides, (look, used))
            self.assertEqual(photo_paint.LAST["report"]["unfinished"], {})


class OwnTools(unittest.TestCase):
    """A new tool is built twice in a fresh Blender and must come out the same."""

    TOOL = """'''A bent rod.'''
import numpy as np
import detail
from filled_shapes import add, cushion
def rod(seed=1):
    return np.random.default_rng(seed).normal(size=3)
def demo():
    add("A", cushion((.2, .2, .1)), detail.material("Demo", "884422"), at=(*rod()[:2] * .01, .06))
"""

    def test_a_demo_is_built_and_chance_is_caught(self):
        here = Path(__file__).resolve().parent
        start = [bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1", "-P"] if bpy.app.binary_path else [sys.executable]
        with tempfile.TemporaryDirectory() as folder:
            runs = {}
            for name, text in (("good_rod", self.TOOL), ("loose_rod", self.TOOL.replace("default_rng(seed)", "default_rng()"))):
                path = Path(folder) / f"{name}.py"
                path.write_text(text)
                runs[name] = subprocess.Popen([*start, str(here / "studio.py"), "--", str(here / "toolbox.py"), str(Path(folder) / name),
                                               str(path), "--draft"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            said = {name: run.communicate(timeout=300)[0] for name, run in runs.items()}
            self.assertTrue((Path(folder) / "good_rod" / "hero.png").is_file(), said["good_rod"][-1500:])
            self.assertFalse((Path(folder) / "loose_rod" / "hero.png").exists())
            self.assertIn("another shape each time", said["loose_rod"])


class StiffParts(unittest.TestCase):
    def test_a_metal_tool_on_a_coat_does_not_bend_when_the_character_runs(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

        def ball(name, at, size, mat):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, location=at)
            obj = bpy.context.object
            obj.name, obj.scale = name, size
            obj.data.materials.append(mat)
            return obj

        cloth, steel = detail.material("Cloth", "445566"), detail.material("Steel", "999999", metal=1.0)
        parts = [ball("Torso", (0, 0, 1.15), (.2, .15, .35), cloth), ball("Head", (0, 0, 1.7), (.17, .17, .2), cloth)]
        for name, sx in (("L", 1), ("R", -1)):
            parts.append(ball(f"Leg_{name}", (.1 * sx, 0, .45), (.08, .08, .45), cloth))
            parts.append(ball(f"Arm_{name}", (.36 * sx, 0, 1.1), (.06, .06, .35), cloth))
        tool = ball("Ticket_Punch", (.1, -.17, .92), (.05, .02, .09), steel)
        arm, _, clips = auto_rig.build_rig_and_animations_in_blender(parts + [tool], category="humanoid", clips=["run"])
        self.assertLess(auto_rig.audit_rig_deformation(arm, [tool], clips)["max_p99_edge_stretch"], 1.02)

    def test_a_hood_cut_from_the_body_shell_still_meets_it(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        cloth, a = detail.material("Cloth", "445566"), np.linspace(0, 2 * np.pi, 49)

        def tube(name, low, high):
            z = np.linspace(low, high, 25)[:, None]
            grid = np.stack((.2 * np.cos(a) + 0 * z, .15 * np.sin(a) + 0 * z, 0 * a + z), -1)
            i = np.arange(24 * 49).reshape(24, 49)[:, :-1].ravel()
            return detail.mesh(name, grid.reshape(-1, 3), np.vstack((np.stack((i, i + 1, i + 50), 1), np.stack((i, i + 50, i + 49), 1))), cloth)

        cut = 1.66
        parts = [tube("Body", .7, cut), tube("Hood", cut, 1.9)]
        for name, sx in (("L", 1), ("R", -1)):
            for part, x, z, size in ((f"Leg_{name}", .1, .4, (.08, .08, .4)), (f"Arm_{name}", .36, 1.1, (.06, .06, .35))):
                bpy.ops.mesh.primitive_uv_sphere_add(location=(x * sx, 0, z))
                bpy.context.object.name, bpy.context.object.scale = part, size
                parts.append(bpy.context.object)
        auto_rig.build_rig_and_animations_in_blender(parts, category="humanoid", clips=["idle"])
        seam = [{tuple(np.round(v.co, 4)): {o.vertex_groups[g.group].name: g.weight for g in v.groups}
                 for v in o.data.vertices if abs(v.co.z - cut) < 1e-4} for o in parts[:2]]
        self.assertGreaterEqual(len(seam[0]), 48)
        for spot, weights in seam[0].items():
            for bone in set(weights) | set(seam[1][spot]):
                self.assertAlmostEqual(weights.get(bone, 0), seam[1][spot].get(bone, 0), places=3)


class SoftTiles(unittest.TestCase):
    """Soft parts with fiber-level maps. The maps here are plain stand-ins: making real ones needs Pillow."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)

    def tile(self, kind, size_m, threads, shade=0.7):
        folder = Path(self._folder.name) / kind
        folder.mkdir()
        for name, color in (("color", (shade,) * 3), ("normal", (.5, .5, 1)), ("orm", (1, .9, 0))):
            image = bpy.data.images.new(name, 8, 8)
            image.pixels.foreach_set(np.tile(np.array([*color, 1], dtype=np.float32), 64))
            image.filepath_raw, image.file_format = str(folder / f"{name}.png"), "PNG"
            image.save()
            bpy.data.images.remove(image)
        (folder / "color.png").rename(folder / "color.jpg")
        level = ((shade + 0.055) / 1.055) ** 2.4
        (folder / "tile.json").write_text(json.dumps(dict(kind=kind, size_m=size_m, threads=threads, level=level)))
        return folder

    def test_threads_of_the_tile_follow_the_modeled_threads(self):
        def tube(u, v):
            return np.stack((.04 * np.cos(2 * np.pi * u), .04 * np.sin(2 * np.pi * u), .1 * v), -1)
        for kind, size, threads in (("knit", .08, 16), ("leather", .08, 0)):
            mat = detail.material(kind, "8a5a3a", self.tile(kind, size, threads), vertex_color=True)
            obj, report = detail.soft_surface(kind, tube, mat, kind)
            uv = np.array([d.uv for d in obj.data.uv_layers.active.data])
            wide, high = np.ptp(uv, axis=0)
            if threads:
                np.testing.assert_allclose((wide * threads, high * threads), report["threads_per_uv"], rtol=1e-4)
            else:
                self.assertAlmostEqual(wide, round(wide), places=4)  # meets itself around the tube
                self.assertAlmostEqual(high, .1 / size, delta=.1)
            shown = np.array(mat["expected_tint"]) * mat["map_level"]
            self.assertTrue((shown > np.array(mat["given_tint"])).all())  # makes up for the tile and the wear

    def test_a_pale_part_keeps_its_hue_under_a_dark_tile(self):
        mat = detail.material("Cream", "f0c890", self.tile("wool", .048, 0, shade=.6), vertex_color=True)
        obj, _ = detail.soft_surface("Cream", lambda u, v: np.stack((.1 * u, 0 * u, .1 * v), -1), mat, "wool")
        color = np.empty(4 * len(obj.data.vertices), dtype=np.float32)
        obj.data.color_attributes["Color"].data.foreach_get("color", color)
        shown = color.reshape(-1, 4)[:, :3] * np.array(mat["expected_tint"])
        given = np.array(mat["given_tint"])
        np.testing.assert_allclose(shown[:, 1] / shown[:, 0], given[1] / given[0], rtol=.02)

    def test_grain_is_not_stretched_on_a_boxy_part(self):
        def ball(squash):
            def place(u, v):
                a, b = 2 * np.pi * u, np.pi * (v - .5)
                p = np.stack((np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)), -1)
                return np.sign(p) * np.abs(p) ** squash * np.array([.05, .02, .07])
            return place
        mat = detail.material("Leather", "8a5a3a", self.tile("leather", .08, 0), vertex_color=True)
        obj, report = detail.soft_surface("Satchel", ball(.45), mat, "leather")
        self.assertEqual(report["tile_repeat"], "box")
        data = obj.data
        data.calc_loop_triangles()
        spots = np.array([v.co for v in data.vertices])
        uv = np.array([d.uv for d in data.uv_layers.active.data])
        mirrored, sizes = 0, []
        for tri in data.loop_triangles:
            p, t = spots[list(tri.vertices)], uv[list(tri.loops)] * .08
            solid = np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
            flat = np.linalg.det(np.array([t[1] - t[0], t[2] - t[0]]))
            if solid > 1e-9:
                sizes.append(abs(flat) / solid)
                mirrored += flat < 0
        self.assertLess(mirrored / len(sizes), .02)
        self.assertGreater(np.percentile(sizes, 10), .4)  # no streaks: the tile is close to its real size

    def test_uv_seams_of_an_imported_mesh_survive(self):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.05, segments=256, ring_count=128)  # points shared across the seam
        ball = bpy.context.object
        ball.data.materials.append(detail.material("Shirt", "8a5a3a", self.tile("linen", .064, 0), vertex_color=True))
        report = detail.soft_finish(ball, "linen")
        uv = np.array([d.uv for d in ball.data.uv_layers.active.data])
        widest = max(np.ptp(uv[list(face.loop_indices)], axis=0).max() for face in ball.data.polygons)
        self.assertNotEqual(report["tile_repeat"], "box")
        self.assertLess(widest, .2)  # no face smeared across the tile

    def test_a_pale_part_keeps_its_creases_and_most_of_its_light(self):
        def panel(u, v):
            return np.stack((.1 * u, 0 * u, .1 * v), -1)
        shown = {}
        for name, folder in (("plain", None), ("tiled", self.tile("linen", .064, 0, shade=.9))):
            mat = detail.material(name, "e8dcc0", folder, vertex_color=True)
            obj, _ = detail.soft_surface(name, panel, mat, "linen")
            color = np.empty(4 * len(obj.data.vertices), dtype=np.float32)
            obj.data.color_attributes["Color"].data.foreach_get("color", color)
            shown[name] = color.reshape(-1, 4)[:, 0]
            light = shown[name].mean() * mat["expected_tint"][0] * mat.get("map_level", 1.0) / mat["given_tint"][0]
            self.assertGreater(light, .8, name)
            self.assertGreater(shown[name].std() / shown[name].mean(), .09, name)
            self.assertLess((shown[name] > .999).mean(), .05, name)  # cut off at white, most of it would be flat

    def test_a_tile_of_another_finish_is_refused(self):
        mat = detail.material("Knit", "8a5a3a", self.tile("knit", .08, 16), vertex_color=True)
        with self.assertRaisesRegex(ValueError, "knit tile"):
            detail.soft_surface("Belt", lambda u, v: np.stack((.1 * u, 0 * u, .1 * v), -1), mat, "leather")
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.05)
        with self.assertRaisesRegex(ValueError, "no UVs"):
            detail.tufts("Locks", bpy.context.object, mat, 5, .02, .004)
        with self.assertRaisesRegex(ValueError, "no UVs"):
            detail.fibers(bpy.context.object, mat, 5, .02, .004)

    def test_a_picture_made_in_tiles_matches_one_made_whole(self):
        import blender_images
        bpy.ops.mesh.primitive_monkey_add(size=1)
        bpy.ops.object.light_add(type="SUN")
        bpy.ops.object.camera_add(location=(0, -4, 0), rotation=(np.pi / 2, 0, 0))
        scene = bpy.context.scene
        scene.camera, scene.render.engine, scene.cycles.samples = bpy.context.object, "CYCLES", 16
        scene.render.resolution_x, scene.render.resolution_y = 141, 93
        whole, tiled = (Path(self._folder.name) / n for n in ("whole.png", "tiled.png"))
        scene.render.filepath = str(whole)
        bpy.ops.render.render(write_still=True)
        blender_images.render_in_tiles(scene, tiled, 141, 93, tile=50, margin=16)
        a, b = (blender_images._read_pixels(p)[..., :3] for p in (whole, tiled))
        self.assertLess(np.abs(a - b).mean(), .01)
        self.assertFalse(scene.render.use_border)
        scene.render.image_settings.color_depth, scene.render.use_stamp = "16", True
        blender_images.render_in_tiles(scene, tiled, 141, 93, tile=50, margin=16)
        again = blender_images._read_pixels(tiled)[..., :3]
        self.assertLess(np.abs(a - again).mean(), .01)
        self.assertEqual((scene.render.image_settings.color_depth, scene.render.use_stamp), ("16", True))
        with self.assertRaises(OSError):
            blender_images.render_in_tiles(scene, tiled.parent / "missing" / "x.png", 141, 93)
        self.assertFalse(scene.render.use_border)
        self.assertFalse(list(tiled.parent.glob("*.part")))


class SoftExample(unittest.TestCase):
    def test_the_example_builds_and_stands_on_the_floor(self):
        import examples_soft
        bpy.ops.wm.read_factory_settings(use_empty=True)
        examples_soft.build()
        bpy.context.view_layer.update()
        parts = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        low = min((o.matrix_world @ v.co).z for o in parts for v in o.data.vertices)
        self.assertTrue(-.001 < low < .004, low)
        self.assertLess(sum(len(o.data.polygons) for o in parts), 1_500_000)
        sleeve = bpy.data.objects["Arm_L"]
        self.assertEqual(sleeve.children[0].name, "Arm_L.fibers")


class RoundParts(unittest.TestCase):
    def test_a_button_has_no_hole_in_its_shading(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        button = detail.lathe("Button", (0, 0, 0), (0, 0, 1), [(0, 0), (.008, 0), (.006, .003), (0, .005)],
                              detail.material("Brass", "c08a35", metal=1))
        top = [v for v in button.data.vertices if v.co.z > .0049]
        self.assertEqual(len(top), 1)
        self.assertGreater(top[0].normal.z, .99)
        self.assertGreater(min(p.area for p in button.data.polygons), 0)
        us = [c.uv.x for c in button.data.uv_layers[0].data]
        self.assertAlmostEqual(max(us) - min(us), 2, places=4)  # the texture still runs all the way round


class HardTextures(unittest.TestCase):
    def test_texture_keeps_its_real_size_on_every_side(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        metal = detail.material("Iron", "888888", metal=1)
        pot = detail.lathe("Pot", (0, 0, 0), (0, 0, 1), [(0, 0), (.1, 0), (.1, .08), (0, .08)], metal, nu=48, tile=.05)
        other = pot.copy()
        other.data = pot.data.copy()
        for obj in (pot, detail.lay_texture(other, .05)):
            uv = np.array([c.uv for c in obj.data.uv_layers[0].data]).reshape(-1, 3, 2)
            at = np.array([[obj.data.vertices[k].co for k in p.vertices] for p in obj.data.polygons])
            side = np.array([abs(p.normal.z) < .1 for p in obj.data.polygons])
            for faces in (side, ~side) if obj is not pot else (side,):
                a, b = uv[faces], at[faces]
                area = np.abs(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])).sum()
                real = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1).sum() / .05 ** 2
                self.assertTrue(.75 < area / real < 1.1, area / real)


class Pieces(unittest.TestCase):
    """A piece can be taken off: nothing under it may be missing or left in the air."""

    @staticmethod
    def _ball(name, at, size, half=False):
        bpy.ops.mesh.primitive_uv_sphere_add(location=at, segments=24, ring_count=16)
        obj = bpy.context.object
        obj.name, obj.scale = name, size
        material = bpy.data.materials.new(name)
        material.use_backface_culling = True
        obj.data.materials.append(material)
        if half:  # open at the top, as a body would be that was never closed under its hat
            mesh = obj.data
            keep = [tuple(p.vertices) for p in mesh.polygons if p.center.z < .2]
            points = [tuple(v.co) for v in mesh.vertices]
            mesh.clear_geometry()
            mesh.from_pydata(points, [], keep)
        return obj

    def _check(self, half, hand_at):
        import pieces
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with pieces.piece("Body"):
            self._ball("Torso", (0, 0, 1), (.5, .5, 1), half)
            self._ball("Hand", hand_at, (.15, .15, .15))
        with pieces.piece("Coat", over="Body"):
            self._ball("Shell", (0, 0, 1.2), (.7, .7, 1.1))
            self._ball("Sleeve", (.9, 0, 1), (.45, .2, .2))
        bpy.context.view_layer.update()
        return pieces.check_pieces(list(bpy.context.scene.objects))

    def test_a_complete_body_gives_no_advice(self):
        found, notes = self._check(False, (.6, 0, 1))
        self.assertEqual(notes, [])
        self.assertEqual(found["Coat"]["objects"], ["Shell", "Sleeve"])
        self.assertEqual(found["Coat"]["over"], ["Body"])

    def test_a_hole_and_a_floating_hand_are_reported(self):
        _, notes = self._check(True, (1.3, 0, 1))
        self.assertTrue(any("hole" in n and "Torso" in n for n in notes), notes)
        self.assertTrue(any("Hand hangs in the air" in n for n in notes), notes)

    def test_a_body_without_feet_in_its_boots_is_reported(self):
        import pieces
        for low, wrong in ((.55, True), (.04, False)):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            with pieces.piece("Body"):
                self._ball("Torso", (0, 0, 1 + low / 2), (.4, .4, 1 - low / 2))
            with pieces.piece("Boots", over="Body"):
                self._ball("Boot", (0, 0, .4), (.5, .5, .4))
            bpy.context.view_layer.update()
            _, notes = pieces.check_pieces(list(bpy.context.scene.objects))
            self.assertEqual(any("above the floor" in n for n in notes), wrong, notes)

    def test_a_body_that_shows_through_its_coat_is_reported(self):
        import pieces
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with pieces.piece("Body"):
            self._ball("Torso", (0, 0, 1), (.5, .5, 1))
        with pieces.piece("Coat", over="Body"):
            self._ball("Shell", (.06, 0, 1), (.52, .52, 1.02))
        bpy.context.view_layer.update()
        _, notes = pieces.check_pieces(list(bpy.context.scene.objects))
        self.assertTrue(any("Body shows through the piece Coat" in n for n in notes), notes)

    def test_hard_objects_are_checked_as_well_as_figures(self):
        """A plate with a dense knob just above it, a mirrored part, a copy, and pieces stacked on pieces."""
        import pieces
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with pieces.piece("Pot"):
            bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .5))
            self._ball("Handle", (.6, 0, .5), (-.2, .1, .1))
        for m in [o for o in bpy.data.objects if not o.data.materials]:
            m.data.materials.append(bpy.data.materials["Handle"])
        with pieces.piece("Lid", over="Pot"):
            self._ball("Plate", (0, 0, 1.06), (.6, .6, .1))
        with pieces.piece("Knob", over="Lid"):
            self._ball("Grip", (0, 0, 1.25), (.1, .1, .1))
        with pieces.piece("Cap", over="Knob"):
            copy = bpy.data.objects["Grip"].copy()
            copy.name = "Copy"
            copy.location.z = 1.44
            bpy.context.collection.objects.link(copy)
        bpy.context.view_layer.update()
        found, notes = pieces.check_pieces(list(bpy.context.scene.objects))
        self.assertEqual(notes, [])
        self.assertEqual(found["Cap"]["objects"], ["Copy"])

    def test_a_small_part_just_above_a_plate_is_held_by_it(self):
        import pieces
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .5))
        self._ball("Bulb", (0, 0, 1.105), (.1, .1, .1))
        bpy.context.view_layer.update()
        parts = list(bpy.context.scene.objects)
        spots = [np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in parts]
        trees = [BVHTree.FromPolygons([tuple(p) for p in q], [tuple(f.vertices) for f in o.data.polygons])
                 for q, o in zip(spots, parts)]
        self.assertEqual(pieces._links(spots, trees, .012), [(0, 1)])

    def test_names_survive_export_and_import(self):
        import pieces
        self._check(False, (.6, 0, 1))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "a.glb")
            bpy.ops.export_scene.gltf(filepath=path, export_extras=True)
            self.assertEqual(sorted(pieces.list_pieces(pieces.read_glb(path))), ["Body", "Coat"])
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=path)
            self.assertEqual({o["piece"] for o in bpy.context.scene.objects if o.type == "MESH"}, {"Body", "Coat"})


class Tufts(unittest.TestCase):
    def test_locks_face_outward_and_take_their_vertex_colors(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        fur = detail.material("Fur", "aa5533", vertex_color=True)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.05)
        locks = detail.tufts("Locks", bpy.context.object, fur, 60, .02, .004)
        points = np.array([v.co for v in locks.data.vertices]).reshape(60, detail.TUFT_RINGS, detail.TUFT_SIDES, 3)
        lock = (2 * (detail.TUFT_RINGS - 1) - 1) * detail.TUFT_SIDES
        self.assertEqual(len(locks.data.polygons), 60 * lock)
        middle = points.mean(axis=2)
        outward = [face.normal.dot(face.center - Vector(middle[face.index // lock][np.argmin(
            np.linalg.norm(middle[face.index // lock] - np.array(face.center), axis=1))])) > 0
            for face in locks.data.polygons]
        self.assertGreater(np.mean(outward), .95)
        self.assertIn("Color", locks.data.color_attributes)

    def test_locks_stay_on_a_part_that_was_moved(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.05, location=(0, .4, .6))
        ball = bpy.context.object
        locks = detail.tufts("Locks", ball, detail.material("Fur", "aa5533", vertex_color=True), 60, .02, .004)
        bpy.context.view_layer.update()
        middle = np.mean([locks.matrix_world @ v.co for v in locks.data.vertices], axis=0)
        self.assertLess(np.linalg.norm(middle - [0, .4, .6]), .03)


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    exit_code = 0 if result.wasSuccessful() else 1
    if not bpy.app.binary_path:
        # The bpy 4.2 package crashes while Python shuts down after any glTF export, which would hide the result.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
    sys.exit(exit_code)
