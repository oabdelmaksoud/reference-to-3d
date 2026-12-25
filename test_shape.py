"""Tests of the shape tools: cutting out, comparing outlines, the calculated fit and the 3D score.

    python -m unittest test_shape

Every object here is made up, and its true shape is known.
"""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import cutout
import glb_shape
import mask_tools
import multiview_qa
import shape_error
import shape_fit
from pieces import Glb, list_pieces, read_glb, write_glb
from shape_solver import FIELD, Motion, Solver, View, nearest

MATERIALS = ("Wool", "Leather")


def ball(center, size, rows=14, cols=24):
    """A closed ellipsoid: points, triangles and normals, in the builder's axes."""
    t, a = np.meshgrid(np.linspace(0, np.pi, rows + 1), np.linspace(0, 2 * np.pi, cols + 1), indexing="ij")
    unit = np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    p = (i * (cols + 1) + j).ravel()
    faces = np.concatenate([np.stack([p, p + cols + 1, p + 1], 1), np.stack([p + 1, p + cols + 1, p + cols + 2], 1)])
    size = np.array(size, float)
    normals = unit / size
    return unit * size + center, faces, normals / np.linalg.norm(normals, axis=1, keepdims=True)


def box(center, size, cuts=8):
    points, faces, normals = [], [], []
    g = np.linspace(-1, 1, cuts + 1)
    u, v = np.meshgrid(g, g, indexing="ij")
    i, j = np.meshgrid(np.arange(cuts), np.arange(cuts), indexing="ij")
    p = (i * (cuts + 1) + j).ravel()
    for axis in range(3):
        for side in (-1, 1):
            q = np.empty((u.size, 3))
            q[:, axis], q[:, (axis + 1) % 3], q[:, (axis + 2) % 3] = side, u.ravel(), v.ravel()
            quads = np.concatenate([np.stack([p, p + cuts + 1, p + 1], 1), np.stack([p + 1, p + cuts + 1, p + cuts + 2], 1)])
            faces.append((quads if side > 0 else quads[:, ::-1]) + sum(map(len, points)))
            points.append(q)
            normals.append(np.eye(3)[[axis]].repeat(len(q), 0) * side)
    return np.concatenate(points) * size + center, np.concatenate(faces), np.concatenate(normals)


def glb(parts):
    """Make a GLB from {name: (points, faces, normals)}; the axes become those of glTF."""
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=list(range(len(parts))))], nodes=[], meshes=[], accessors=[],
               bufferViews=[], buffers=[{}], materials=[dict(name=m) for m in MATERIALS])
    data = bytearray()

    def add(values, kind, width):
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=values.nbytes))
        entry = dict(bufferView=len(doc["bufferViews"]) - 1, componentType=kind, count=values.size // (3 if width == "VEC3" else 1), type=width)
        if width == "VEC3":
            entry.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        doc["accessors"].append(entry)
        data.extend(values.tobytes())
        return len(doc["accessors"]) - 1
    for n, (name, (points, faces, normals)) in enumerate(parts.items()):
        p, m = ((x @ glb_shape.UPRIGHT).astype("<f4") for x in (points, normals))
        doc["meshes"].append(dict(primitives=[dict(attributes=dict(POSITION=add(p, 5126, "VEC3"), NORMAL=add(m, 5126, "VEC3")),
                                                   indices=add(faces.astype("<u4").ravel(), 5125, "SCALAR"), material=n % 2)]))
        doc["nodes"].append(dict(name=name, mesh=n, extras=dict(piece=name.split("_")[0], piece_over="")))
    doc["buffers"][0]["byteLength"] = len(data)
    return Glb(doc, bytes(data))


def figure(true):
    """A little figure with an arm raised to the side and a tail. Judged by eye, some sizes and places are wrong."""
    def pick(a, b):
        return a if true else b
    return glb({
        "Head": ball((0, -.02, pick(.82, .84)), pick((.15, .16, .17), (.12, .13, .14))),
        "Nose": ball((0, pick(-.21, -.16), .80), pick((.03, .07, .03), (.03, .04, .03))),
        "Torso": ball((0, 0, .48), pick((.17, .12, .22), (.20, .15, .24))),
        "Leg_L": ball((pick(.09, .07), 0, .16), (.06, .07, .16)), "Leg_R": ball((pick(-.09, -.07), 0, .16), (.06, .07, .16)),
        "Arm_L": ball(pick((.24, 0, .58), (.24, 0, .52)), pick((.13, .045, .045), (.10, .05, .05))),
        "Arm_R": ball((-.20, 0, .48), pick((.045, .045, .16), (.05, .05, .13))),
        "Tail": ball(pick((0, .20, .34), (0, .17, .30)), pick((.05, .14, .06), (.06, .10, .06)))})


def cart(true):
    def pick(a, b):
        return a if true else b
    wheel = pick((.17, .03, .17), (.13, .03, .13))
    return glb({"Bed": box((0, 0, .42), pick((.95, .30, .08), (.80, .34, .08))), "Cab": box((pick(-.55, -.45), 0, .68), pick((.25, .28, .20), (.22, .30, .24))),
                **{f"Wheel_{i}": ball((x, y, wheel[2]), wheel) for i, (x, y) in enumerate(((.55, -.33), (.55, .33), (-.55, -.33), (-.55, .33)))}})


def outlines(model, azimuths, elevation=4.0, far=7.0, seed=0, off=4.0, pixels=240):
    """Draw the outlines of a model from about these directions, as somebody drawing a sheet would."""
    parts = glb_shape.parts_of(model)
    frame, rng = shape_fit.frame_of(parts), np.random.default_rng(seed)
    points = (glb_shape.spread(parts, 120_000)[0] - frame.middle) / frame.size
    out = []
    for azimuth in azimuths:
        cam = Solver(points[:50], np.zeros(50, int), [View(azimuth + rng.normal(0, off), elevation, 0.0, far)], [np.ones((8, 8), bool)], move=False, bend=False)
        at = np.floor((cam.project(points.astype(np.float32), 0)[0] / FIELD + .5) * pixels).astype(int)
        hit = np.zeros((pixels, pixels), bool)
        hit[at[:, 1], at[:, 0]] = True
        out.append(mask_tools.close_gaps(hit) | hit)
    return out


def right(model, truth):
    """The share of the surface that lies where it should."""
    points = [glb_shape.spread(glb_shape.parts_of(m), 60_000, seed)[0] for seed, m in enumerate((model, truth))]
    points = [p[shape_error.seen_from_outside((p - (p.min(0) + p.max(0)) / 2) / np.ptp(p, 0).max())][:15_000 * 4:2] for p in points]
    return shape_error.compare(*points)["within_1_percent"]


def setUpModule():
    """Fewer points than a real run: the same calculation, a few times faster."""
    lighter = mock.patch.multiple(shape_fit, POINTS=60_000), mock.patch("shape_solver.COUNT", 4000)
    for patch in lighter:
        patch.start()
        unittest.addModuleCleanup(patch.stop)


def quiet():
    return contextlib.redirect_stderr(io.StringIO())


class Masks(unittest.TestCase):
    def test_regions_are_numbered_and_the_largest_is_kept(self):
        mask = np.zeros((9, 12), bool)
        mask[1:4, 1:4], mask[2, 2] = True, False
        mask[3:8, 6:11], mask[4:7, 7:10] = True, False
        mask[4, 4] = True  # touches the first by a corner only
        regions, sizes = mask_tools.label_regions(mask)
        self.assertEqual(sorted(sizes[1:].tolist()), [1, 8, 16])
        self.assertEqual(int((mask_tools.largest_region(mask)).sum()), 16)
        self.assertFalse(mask_tools.largest_region(np.zeros((4, 4), bool)).any())
        fork = np.array([[1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [1, 1, 1, 1, 1]], bool)
        self.assertEqual(len(mask_tools.label_regions(fork)[1]), 2)

    def test_distances_are_exact(self):
        rng = np.random.default_rng(0)
        mask = rng.random((31, 23)) > .97
        ys, xs = np.nonzero(mask)
        y, x = np.mgrid[0:31, 0:23]
        np.testing.assert_allclose(mask_tools.distance_to(mask), np.hypot(y[..., None] - ys, x[..., None] - xs).min(-1), atol=1e-4)

    def test_one_stray_hair_does_not_spoil_the_comparison_but_a_wrong_shape_does(self):
        y, x = np.mgrid[0:200, 0:200]
        body = ((x - 100) / 40) ** 2 + ((y - 110) / 70) ** 2 < 1
        hair = body.copy()
        hair[5:45, 100:102] = True
        shifted = np.roll(hair, (7, -12), (0, 1))
        self.assertLess(mask_tools.overlap(multiview_qa.bbox_align_mask(body), multiview_qa.bbox_align_mask(hair)), .85)
        self.assertGreater(mask_tools.overlap(*mask_tools.best_overlap(body, shifted)), .97)
        wide = ((x - 100) / 70) ** 2 + ((y - 110) / 70) ** 2 < 1
        self.assertLess(mask_tools.overlap(*mask_tools.best_overlap(body, wide)), .75)


class CutOut(unittest.TestCase):
    def picture(self):
        """A dark figure with a pale, woolly spot in the backdrop's color, and a true gap that shows the backdrop."""
        rng, (y, x) = np.random.default_rng(0), np.mgrid[0:240, 0:200]
        rgb = np.stack([200 + 20 * np.sin(x / 80), 170 + y / 20, 130 + 0 * x], -1).astype(float) + rng.normal(0, 1, (240, 200, 1))
        truth = np.zeros((240, 200), bool)
        truth[40:210, 50:150] = True
        truth[150:195, 90:110] = False
        spot = np.zeros_like(truth)
        spot[80:110, 80:120] = True
        rgb[truth & ~spot] = (60, 50, 70)
        rgb[spot] += rng.normal(0, 14, (int(spot.sum()), 1))
        return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)), truth, spot

    def test_a_pale_spot_is_filled_and_a_gap_stays_open(self):
        img, truth, spot = self.picture()
        rough = truth & ~spot
        found = cutout.refine_mask(mask_tools.grow(rough, 1), img)
        self.assertTrue(found[spot].all())
        self.assertFalse(found[155:190, 95:105].any())
        self.assertGreater(mask_tools.overlap(found, truth), .985)  # the rim that was added is gone

    def test_color_is_used_where_the_system_cannot_help(self):
        img, truth, _ = self.picture()
        with mock.patch.dict("os.environ", {"KIT_CUTOUT": "color"}):
            self.assertIsNone(cutout._tool())
            found, how = cutout.outline_of(img)
        self.assertEqual(how, "color")
        self.assertGreater(mask_tools.overlap(found, truth), .97)

    def test_a_system_mask_that_lost_half_the_figure_is_not_believed(self):
        img, truth, _ = self.picture()
        half = truth.copy()
        half[:120] = False
        with mock.patch.object(cutout, "_by_system", return_value=half), quiet() as said:
            found, how = cutout.outline_of(img)
        self.assertEqual(how, "color")
        self.assertIn("disagree", said.getvalue())
        self.assertGreater(mask_tools.overlap(found, truth), .97)
        with mock.patch.object(cutout, "_by_system", return_value=truth):
            self.assertEqual(cutout.outline_of(img)[1], "system")

    def test_alpha_is_the_outline(self):
        alpha = np.zeros((60, 60, 4), np.uint8)
        alpha[10:50, 20:40] = 255
        found, how = cutout.outline_of(Image.fromarray(alpha, "RGBA"))
        self.assertEqual((how, int(found.sum())), ("alpha", 800))


class ExactOutline(unittest.TestCase):
    def test_a_pale_model_on_white_keeps_its_outline(self):
        with tempfile.TemporaryDirectory() as folder:
            here = Path(folder)
            (here / "outlines").mkdir()
            mask = np.zeros((120, 100), np.uint8)
            mask[20:100, 30:70] = 255
            Image.new("RGB", (100, 120), "white").save(here / "v0.png")
            self.assertFalse(cutout.extract_foreground_mask(multiview_qa._open_preserve_alpha(here / "v0.png")).any())
            Image.fromarray(mask).save(here / "outlines" / "v0.png")
            found = cutout.extract_foreground_mask(multiview_qa._open_preserve_alpha(here / "v0.png"))
            np.testing.assert_array_equal(found, mask > 0)


class Solving(unittest.TestCase):
    def test_the_slopes_are_right(self):
        rng = np.random.default_rng(2)
        points = rng.normal(0, .18, (300, 3))
        yard = np.zeros((64, 64), bool)
        yard[16:50, 20:40] = True
        solver = Solver(points, np.arange(300) % 3, [View(10, 5, 0, 4), View(80, 0, 2, 0)], [yard, yard.T])
        for name, wide in dict(shift=.03, turn=.4, stretch=.2, angles=4, place=.03, bend0=.02, bend1=.01).items():
            solver.x[name] = rng.normal(0, wide, solver.x[name].shape)
        solver.x["nearness"][0] = .1
        solver.p = solver.p.astype(float)
        solver.loss(2)
        slope = solver.loss(2, renew=False)[1]
        for name, step in dict(shift=1e-4, turn=1e-3, stretch=1e-3, angles=1e-2, place=1e-4, nearness=1e-3, bend0=1e-4, bend1=1e-4).items():
            way = rng.normal(0, 1, solver.x[name].shape)
            here, both = solver.x[name], []
            for sign in (1, -1):
                solver.x[name] = here + sign * step * way
                both.append(solver.loss(2, renew=False)[0])
            solver.x[name] = here
            measured, given = (both[0] - both[1]) / (2 * step), float((slope[name] * way).sum())
            self.assertLess(abs(measured - given), .06 * max(abs(given), 1e-5), name)

    def test_motion_and_its_change_of_space(self):
        rng = np.random.default_rng(3)
        points = rng.uniform(-.4, .4, (400, 3))
        yard = np.ones((32, 32), bool)
        solver = Solver(points, np.arange(400) % 2, [View(0)], [yard])
        for name, wide in dict(shift=.03, turn=.4, stretch=.2, bend0=.02, bend1=.01).items():
            solver.x[name] = rng.normal(0, wide, solver.x[name].shape)
        solver.level = 2
        motion, spots, part = Motion(solver.motion()), points[:50], np.arange(50) % 2
        now, change = motion(spots, part, slopes=True)
        for axis in range(3):
            ahead, behind = (motion(spots + s * 1e-4 * np.eye(3)[axis], part) for s in (1, -1))
            np.testing.assert_allclose((ahead - behind) / 2e-4, change[:, :, axis], atol=2e-3)

    def test_nearest_is_the_same_without_scipy(self):
        a, b = np.random.default_rng(4).random((2, 700, 3))
        with_scipy = nearest(a, b)
        with mock.patch.dict(sys.modules, {"scipy": None, "scipy.spatial": None}):
            np.testing.assert_allclose(nearest(a, b, rows=100)[0], with_scipy[0], atol=1e-5)


class Fitting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth, cls.guess = figure(True), figure(False)
        cls.angles = [45.0 * i for i in range(8)]
        cls.masks = outlines(cls.truth, [-a for a in cls.angles])  # a sheet that turns the other way
        with quiet():
            cls.fitted, cls.fit = shape_fit.fit_model(cls.guess, cls.masks, cls.angles)

    def test_the_true_shape_comes_closer(self):
        before, after = right(self.guess, self.truth), right(self.fitted, self.truth)
        self.assertLess(before, 55)
        self.assertGreater(after, before + 25)
        self.assertGreater(self.fit["report"]["kept_back"]["after"], self.fit["report"]["kept_back"]["before"] + .03)

    def test_the_way_round_and_the_angles_are_found(self):
        self.assertEqual(self.fit["report"]["turn"], -1)
        true = [-a + d for a, d in zip(self.angles, np.random.default_rng(0).normal(0, 4.0, 8))]
        off = [(c["azimuth"] - t + 180) % 360 - 180 for c, t in zip(self.fit["cameras"], true)]
        self.assertLess(np.median(np.abs(np.array(off) - np.median(off))), 4)
        self.assertLess(abs(np.median(off)), 6)

    def test_pieces_names_materials_and_height_stay(self):
        self.assertEqual({n: e["materials"] for n, e in list_pieces(self.fitted).items()}, {n: e["materials"] for n, e in list_pieces(self.guess).items()})
        old, new = (glb_shape.limits(glb_shape.parts_of(m)) for m in (self.guess, self.fitted))
        np.testing.assert_allclose([old[0][2], old[1][2]], [new[0][2], new[1][2]], atol=1e-5)

    def test_normals_still_stand_on_the_surface(self):
        for i, part in enumerate(glb_shape.parts_of(self.fitted)):
            normals = glb_shape._values(self.fitted, self.fitted.doc["meshes"][self.fitted.doc["nodes"][i]["mesh"]]["primitives"][0]["attributes"]["NORMAL"], 3) @ glb_shape.UPRIGHT.T
            a, b, c = (part.points[part.faces[:, k]] for k in range(3))
            flat = np.cross(b - a, c - a)
            size = np.linalg.norm(flat, axis=1)
            good = size > .05 * size.max()
            agree = np.einsum("ij,ij->i", flat[good] / size[good, None], normals[part.faces[good, 0]])
            self.assertGreater(np.percentile(agree, 2), .9, part.name)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-4)

    def test_a_fit_can_be_used_again_but_only_on_the_same_model(self):
        fit = json.loads(json.dumps(self.fit))
        again = shape_fit.apply_fit(self.guess, fit)
        self.assertEqual(again.data, self.fitted.data)
        self.assertIs(shape_fit.apply_fit(again, fit), again)  # it is not bent twice
        with self.assertRaisesRegex(ValueError, "size of the model has changed"):
            shape_fit.apply_fit(self.truth, fit)
        renamed = Glb(json.loads(json.dumps(self.guess.doc).replace('"Tail"', '"Tail_2"')), self.guess.data)
        with self.assertRaisesRegex(ValueError, "Tail"):
            shape_fit.apply_fit(renamed, fit)

    def test_pictures_of_something_else_change_nothing(self):
        y, x = np.mgrid[0:240, 0:240]
        rng = np.random.default_rng(5)
        odd = [(np.abs(x - 120) < rng.integers(15, 100)) & (np.abs(y - 120) < rng.integers(15, 100)) for _ in range(8)]
        with quiet():
            out, fit = shape_fit.fit_model(self.guess, odd, self.angles)
        self.assertTrue(fit["motion"] is None and out is self.guess and "left as it is" in " ".join(fit["report"]["notes"]))

    def test_two_sides_are_enough_and_one_is_not(self):
        with quiet():
            out, fit = shape_fit.fit_model(self.guess, outlines(self.truth, [0, 90]), [0.0, 90.0], one_scale=False)
            self.assertGreater(right(out, self.truth), right(self.guess, self.truth) + 10)
            for angles in ([0.0], [0.0, 180.0]):
                out, fit = shape_fit.fit_model(self.guess, outlines(self.truth, angles), angles)
                self.assertTrue(fit["motion"] is None and fit["cameras"][0] is not None)

    def test_a_missing_part_is_named(self):
        doc = json.loads(json.dumps(self.guess.doc))
        gone = next(i for i, n in enumerate(doc["nodes"]) if n["name"] == "Tail")
        doc["nodes"][gone].pop("mesh")
        with quiet():
            _, fit = shape_fit.fit_model(Glb(doc, self.guess.data), self.masks, self.angles)
        told = fit["report"]
        self.assertTrue(told["missing"] or any(p["rebuild"] for p in told["parts"]))

    def test_a_wide_hard_object_stays_straight(self):
        truth, guess = cart(True), cart(False)
        with quiet():
            out, _ = shape_fit.fit_model(guess, outlines(truth, self.angles), self.angles, turn=1, straight=True)
        self.assertGreater(right(out, truth), right(guess, truth) + 15)
        bed = next(p for p in glb_shape.parts_of(out) if p.name == "Bed")
        top = bed.points[2 * 81 * 2 + 81:]  # the last side of the box
        middle = top - top.mean(axis=0)
        self.assertLess(np.linalg.svd(middle, compute_uv=False)[2] / np.sqrt(len(top)), 1e-5)


class Files(unittest.TestCase):
    def test_parts_at_their_own_place_and_a_mesh_used_twice(self):
        model = glb({"Ball_A": ball((0, 0, 0), (.1, .1, .1)), "Ball_B": ball((0, 0, 0), (.1, .1, .1))})
        half = float(np.sqrt(.5))
        model.doc["nodes"][0].update(translation=[0, .5, 0], rotation=[half, 0, 0, half], scale=[1, 2, 3])
        model.doc["nodes"][1].update(mesh=0, translation=[1, 1.5, 0])
        seen = {}

        def change(points, name):
            seen[name] = points
            return points + [0, 0, .25 if name == "Ball_B" else 0], np.tile(np.eye(3), (len(points), 1, 1))
        out = glb_shape.reshape(model, change, keep_height=False)[0]
        a, b = glb_shape.parts_of(out)
        old_a, old_b = glb_shape.parts_of(model)
        np.testing.assert_allclose(a.points, old_a.points, atol=1e-6)
        np.testing.assert_allclose(b.points, old_b.points + [0, 0, .25], atol=1e-6)
        self.assertNotEqual(out.doc["nodes"][0]["mesh"], out.doc["nodes"][1]["mesh"])
        with tempfile.TemporaryDirectory() as folder:
            write_glb(out, Path(folder) / "a.glb")
            np.testing.assert_allclose(glb_shape.parts_of(read_glb(Path(folder) / "a.glb"))[1].points, b.points)

    def test_what_cannot_be_changed_is_refused(self):
        for key, words in (("skins", "rigged"), ("animations", "animated")):
            model = figure(False)
            model.doc[key] = [{}]
            with self.assertRaisesRegex(ValueError, words):
                glb_shape.parts_of(model)
        model = figure(False)
        model.doc["meshes"][0]["primitives"][0]["targets"] = [dict(POSITION=0)]
        with self.assertRaisesRegex(ValueError, "shape keys"):
            glb_shape.parts_of(model)

    def test_trim_goes_along_with_what_it_sits_on(self):
        model = glb({"Coat": ball((0, 0, .5), (.25, .2, .4), 30, 50), "Coat_Button": ball((0, -.2, .5), (.02, .01, .02)), "Hat": ball((0, 0, .95), (.2, .2, .1)),
                     "Coat.fibers": ball((0, 0, .5), (.255, .205, .405))})
        parts = glb_shape.parts_of(model)
        frame = shape_fit.frame_of(parts)
        lead = shape_fit.cloud(parts, frame)[2]
        self.assertEqual(lead.tolist(), [0, 0, 2, 0])


class Score3D(unittest.TestCase):
    def test_the_same_shape_elsewhere_is_right_and_a_wrong_one_is_not(self):
        points = glb_shape.spread(glb_shape.parts_of(figure(True)), 20_000)[0]
        c, s = np.cos(.2), np.sin(.2)
        moved = 3 * points @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [5, 1, 2]
        same = shape_error.compare(moved, points)
        self.assertGreater(same["within_1_percent"], 99)
        self.assertLess(same["mean_error"], .4)
        turned = points @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]).T
        self.assertGreater(shape_error.compare(turned, points, None)["within_1_percent"], 98)
        self.assertLess(shape_error.compare(points * [1.3, 1, 1], points)["within_1_percent"], 75)

    def test_what_is_inside_does_not_count(self):
        inner, outer = (ball((0, 0, 0), (r, r, r), 250, 500)[0] for r in (.3, .5))
        seen = shape_error.seen_from_outside(np.concatenate([inner, outer]))
        self.assertFalse(seen[:len(inner)].any())
        self.assertGreater(seen[len(inner):].mean(), .95)


class Reviewed(unittest.TestCase):
    """Faults that a review found once."""

    @staticmethod
    def renamed(model, name):
        doc = json.loads(json.dumps(model.doc))
        for node in doc["nodes"]:
            name(node)
        return Glb(doc, model.data)

    def fit(self, guess, truth, angles=(0.0, 90.0, 180.0, 270.0), pixels=240, **more):
        with quiet():
            return shape_fit.fit_model(guess, outlines(truth, angles, off=0, pixels=pixels), list(angles), turn=1, **more)

    def test_parts_without_a_name_or_with_the_same_one_keep_their_own_motion(self):
        def limbs(node):
            node["name"] = "Limb" if node["name"][:3] in ("Leg", "Arm") else node["name"]
        for change in (limbs, lambda node: (node.pop("name"), node.pop("extras"))):
            out, _ = self.fit(self.renamed(figure(False), change), figure(True))
            self.assertGreater(right(out, figure(True)), 80)

    def test_the_picture_size_does_not_matter(self):
        for pixels in (200, 280, 300, 340, 800):
            square = np.ones((pixels, pixels), bool)
            step = pixels / 200
            at = (np.arange(200) + .5) * step
            self.assertGreater(shape_fit._resampled(square, at, at, step).mean(), .99, pixels)
        out, _ = self.fit(figure(False), figure(True), pixels=360)
        self.assertGreater(right(out, figure(True)), 80)

    def test_a_model_beside_the_origin_stays_where_it_is(self):
        aside = self.renamed(figure(False), lambda node: node.update(translation=[10, 0, 0]))
        out, _ = self.fit(aside, figure(True))
        old, new = (glb_shape.limits(glb_shape.parts_of(m)) for m in (aside, out))
        np.testing.assert_allclose((old[0] + old[1])[:2] / 2, (new[0] + new[1])[:2] / 2, atol=1e-4)

    def test_a_flat_model_keeps_its_length(self):
        def rug(deep):
            return glb({"Rug": box((0, 0, .01), (1.0, deep, .01)), "Mat": box((.3, 0, .03), (.3, .3, .01))})
        out, _ = self.fit(rug(.5), rug(.6), (0.0, 90.0), straight=True, one_scale=False)
        low, high = glb_shape.limits(glb_shape.parts_of(out))
        self.assertAlmostEqual(float(high[0] - low[0]), 2.0, places=3)

    def test_an_object_much_longer_than_its_model_is_not_cut_off(self):
        masks = outlines(cart(True), [0, 90], off=0)
        long = np.asarray(Image.fromarray(masks[0]).resize((480, 240), Image.NEAREST))
        points = shape_fit.cloud(glb_shape.parts_of(cart(False)), shape_fit.frame_of(glb_shape.parts_of(cart(False))))[0]
        for target in shape_fit.framed([long, masks[1]], [0.0, 90.0], [0, 1], points, True):
            self.assertFalse(target.outline[:, 0].any() or target.outline[:, -1].any())

    def test_lines_and_empty_triangles_come_along(self):
        for spoil in ("lines", "empty"):
            model = figure(False)
            prim = model.doc["meshes"][-1]["primitives"][0]
            if spoil == "lines":
                prim["mode"] = 1
            else:
                view = model.doc["bufferViews"][model.doc["accessors"][prim["indices"]]["bufferView"]]
                data = bytearray(model.data)
                data[view["byteOffset"]:view["byteOffset"] + view["byteLength"]] = bytes(view["byteLength"])
                model = Glb(model.doc, bytes(data))
            out, fit = self.fit(model, figure(True))
            self.assertIsNotNone(fit["motion"])
            self.assertEqual(len(out.doc["nodes"]), 8)

    def test_fibers_of_a_copy_go_with_the_copy(self):
        names = ["Sleeve", "Sleeve.001", "Sleeve.fibers", "Sleeve.fibers.001"]
        self.assertEqual([glb_shape.host_of(n, names) for n in names[2:]], ["Sleeve", "Sleeve.001"])

    def test_a_rebuilt_part_needs_a_new_fit(self):
        out, fit = self.fit(figure(False), figure(True))
        parts = {p.name: (p.points, p.faces, np.tile([0., 0, 1], (len(p.points), 1))) for p in glb_shape.parts_of(figure(False))}
        points, faces, normals = parts["Torso"]
        parts["Torso"] = (points - points.mean(axis=0)) / 2 + points.mean(axis=0), faces, normals
        with self.assertRaisesRegex(ValueError, "Torso"):
            shape_fit.apply_fit(glb(parts), fit)

    def test_a_model_that_matches_is_left_alone_and_that_is_fine(self):
        _, fit = self.fit(figure(True), figure(True))
        self.assertTrue(fit["report"]["fine"])
        self.assertIsNone(fit["motion"])

    def test_notes_of_another_program_do_no_harm(self):
        model = figure(False)
        model.doc["asset"]["extras"] = "made by hand"
        self.assertIsNotNone(self.fit(model, figure(True))[1]["motion"])

    def test_what_sticks_out_counts_wherever_it_is(self):
        body = np.zeros((800, 800), bool)
        body[250:550, 320:480] = True
        y, x = np.mgrid[:800, :800]
        with_disc = body | ((x - 700) ** 2 + (y - 400) ** 2 < 3600) | ((abs(y - 400) < 4) & (x > 400) & (x < 700))
        self.assertLess(mask_tools.overlap(*mask_tools.best_overlap(body, with_disc)), .85)
        hair = body.copy()
        hair[399:402, 480:] = True
        self.assertGreater(mask_tools.overlap(*mask_tools.best_overlap(body, hair)), .95)

    def test_a_missing_handle_is_named_and_fails(self):
        y, x = np.mgrid[:400, :400]
        cup = (abs(x - 160) < 80) & (abs(y - 200) < 90)
        far = np.hypot(x - 250, y - 200)
        mug = cup | ((far < 55) & (far > 38))
        found = mask_tools.patches(*mask_tools.best_overlap(mug, cup))
        self.assertGreater(found[0]["share"], multiview_qa.MAX_PATCH)
        self.assertGreater(found[0]["box"][0], .5)
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder) / n for n in ("mug.png", "cup.png", "audit.png")]
            for mask, path in zip((mug, cup), files):
                Image.fromarray(np.where(mask, 60, 255).astype(np.uint8)).convert("RGB").save(path)
            done = subprocess.run([sys.executable, multiview_qa.__file__, *map(str, files), "--minimum", "0.5"], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("A part is missing", done.stderr)

    def test_missing_limbs_are_found_even_when_two_are_gone(self):
        def person(arms, legs):
            body = np.zeros((800, 800), bool)
            body[110:520, 320:480] = True
            for k, there in enumerate(arms):
                body[290:335, 170 + 300 * k:330 + 300 * k] |= bool(there)
            for k, there in enumerate(legs):
                body[500:700, 325 + 90 * k:385 + 90 * k] |= bool(there)
            return body
        whole = person((1, 1), (1, 1))
        for arms, legs in (((1, 0), (1, 1)), ((0, 0), (1, 1)), ((1, 1), (0, 1)), ((1, 1), (0, 0))):
            pair = mask_tools.best_overlap(whole, person(arms, legs))
            worst = max(mask_tools.patches(*pair), key=lambda p: p["reach"])
            self.assertGreater(worst["reach"], multiview_qa.MAX_REACH)

    def test_narrow_slits_stay_open_and_a_thin_pale_arm_stays_on(self):
        for wide in (3, 5, 6, 8):
            fence = np.full((800, 800, 3), 255, np.uint8)
            fence[100:700, 100:700] = 30
            for at in range(110, 690 - wide, wide * 2):
                fence[110:690, at:at + wide] = 255
            true = fence[..., 0] < 100
            found = cutout.refine_mask(cutout.extract_foreground_mask(Image.fromarray(fence)), Image.fromarray(fence))
            self.assertGreater(mask_tools.overlap(found, true), .97, wide)
        y, x = np.mgrid[:800, :800]
        robot = np.full((800, 800, 3), 255, np.uint8)
        robot[250:550, 200:400] = 20
        robot[(abs(y - 400) < 2.5) & (x >= 400) & (x < 600)] = 195
        robot[(x - 640) ** 2 + (y - 400) ** 2 < 3600] = 195
        found = cutout.refine_mask(cutout.extract_foreground_mask(Image.fromarray(robot)), Image.fromarray(robot))
        self.assertTrue(found[400, 640])

    def test_renders_go_with_the_picture_of_their_name(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "views.json").write_text(json.dumps(dict(pictures=[True] * 3, names=["front.png", "side.png", "back.png"])))
            self.assertEqual(multiview_qa.fitted_pictures(folder, 3, ["back.png", "front.png", "side.png"]), [(1, 0), (2, 1), (0, 2)])
            with self.assertRaises(SystemExit):
                multiview_qa.fitted_pictures(folder, 3, ["a.png", "b.png", "c.png"])

    def test_glass_and_wires_are_part_of_the_outline(self):
        from blender_images import outline_from_cover
        cover = np.zeros((60, 60))
        cover[10:20, 10:40] = 1
        cover[20, 10:40] = .3          # the soft edge of a solid part is not part of it
        cover[21:40, 25] = .2          # a thin wire
        cover[20, 25] = .4
        cover[40:55, 15:45] = .25      # glass
        rng = np.random.default_rng(0)
        noisy = np.zeros((60, 60))
        noisy[10:50, 10:50] = np.clip(.5 + rng.normal(0, .12, (40, 40)), .2, 1)  # half see-through, with the grain of a render
        self.assertGreater(outline_from_cover(noisy)[12:48, 12:48].mean(), .99)
        found = outline_from_cover(cover)
        self.assertTrue(found[50, 30] and found[20:40, 25].all())
        self.assertFalse(found[20, 12] or found[5, 5])


class Commands(unittest.TestCase):
    def test_a_sheet_is_fitted_and_checked(self):
        truth, guess = figure(True), figure(False)
        masks = outlines(truth, [0, 90, 180, 270])
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", {"KIT_CUTOUT": "color"}):
            here = Path(folder)
            sheet = Image.new("RGB", (480, 480), (225, 210, 190))
            for i, m in enumerate(masks):
                cell = np.where(m[..., None], (70, 60, 90), (225, 210, 190)).astype(np.uint8)
                sheet.paste(Image.fromarray(cell), (i % 2 * 240, i // 2 * 240))
            sheet.save(here / "sheet.png")
            write_glb(guess, here / "model.glb")
            call = [str(here / "model.glb"), str(here / "new.glb"), "--sheet", str(here / "sheet.png"), "--grid", "2x2"]
            with contextlib.redirect_stdout(io.StringIO()) as said, quiet():
                self.assertEqual(shape_fit.main(call + ["--angles", "0,90,-,270"]), 0)
                self.assertEqual(shape_fit.main(call), 1)  # nothing is overwritten
                self.assertEqual(shape_fit.main([str(here / "model.glb"), str(here / "again.glb"), "--reuse", str(here / "new_fit.json")]), 0)
            self.assertIn("Outlines:", said.getvalue())
            self.assertEqual((here / "new.glb").read_bytes(), (here / "again.glb").read_bytes())
            fit = json.loads((here / "new_fit.json").read_text())
            self.assertIsNone(fit["cameras"][2])
            self.assertTrue((here / "new_fit.png").exists())
            (here / "views.json").write_text(json.dumps(dict(pictures=[c is not None for c in fit["cameras"]])))
            self.assertEqual(multiview_qa.fitted_pictures(here, 4), [(0, 0), (1, 1), (3, 3)])
            with self.assertRaises(SystemExit):
                multiview_qa.fitted_pictures(here, 8)


if __name__ == "__main__":
    unittest.main()
