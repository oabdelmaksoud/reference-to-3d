"""Cut a scan into the pieces of a model, so that it is exact and its pieces still come off.

    python3 scan_pieces.py scan.glb model.glb out.glb
    python3 scan_pieces.py scan.glb model.glb out.glb --turn 90

A scan (photo_scan.py) has the true shape, but it is one skin. The model of a builder has pieces, but its shape is judged
by eye. This lays the scan over the model and gives every bit of it to the part of the model that lies there. What can be
seen from outside is then the scan with its own texture; what a piece hides comes from the model, and stays a guess.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from glb_shape import UPRIGHT, Part, _mesh_nodes, _triangles, _values, parts_of, spread
from pieces import Glb, _array, _parents, _world, read_glb, write_glb
from shape_error import laid_over, seen_from_outside
from shape_solver import camera_axes, nearest

POINTS = 400_000     # on the model, to tell which part lies where
CLOSEST = 12         # points of the model that are asked at every bit of the scan
FACING = 0.03        # a surface that faces another way counts as this much farther, in sizes of the object
SMOOTH = 0.004       # what it costs to belong to another part than a neighbour, in the same measure
ROUNDS = 30
FEWEST = 0.1         # a part that gets less of the scan than this share of what shows of it keeps the shape of the model
IN_SIGHT = 0.0005    # what lies deeper than this below the outside of the model is covered
SLIGHTLY = 0.2       # a part of which less than this share is in sight counts as covered
REAL = 0.7           # share of such a part that must lie on the scan or inside it, or it is not there and is left out
PIXELS = 260         # of the pictures that tell whether something shows outside the scan
UNSURE = (0.05, 0.3) # share of a scan's surface: more is never removed. The second counts when the photos tell where the object is
SPECK = 0.01         # and lumps with less than this share are never the object
TOUCHING = 0.03      # lumps of a scan no farther apart than this, in sizes of the object, belong together
CLOSE = 0.03         # a covered part of the model that lies no farther outside the scan is pushed below it
BELOW = 0.004        # how far below the scan a hidden surface has to lie, in sizes of the object


class Skin(NamedTuple):
    """One textured surface of the scan, in the axes of the builder."""
    points: np.ndarray
    normals: np.ndarray
    uv: Optional[np.ndarray]
    faces: np.ndarray
    material: Optional[int]
    color: Optional[np.ndarray] = None


def skins_of(scan: Glb) -> List[Skin]:
    parents, out = _parents(scan.doc), []
    for i in _mesh_nodes(scan):
        world = _world(scan.doc, i, parents)
        for prim in scan.doc["meshes"][scan.doc["nodes"][i]["mesh"]]["primitives"]:
            at = prim["attributes"]
            points = (_values(scan, at["POSITION"], 3) @ world[:3, :3].T + world[:3, 3]) @ UPRIGHT.T
            order = np.arange(len(points)) if "indices" not in prim else np.asarray(_array(scan, prim["indices"])).ravel().astype(int)
            faces = _triangles(order, prim.get("mode", 4))
            if np.linalg.det(world[:3, :3]) < 0:
                faces = faces[:, ::-1]
            if "NORMAL" in at:
                normals = np.linalg.solve(world[:3, :3].T, _values(scan, at["NORMAL"], 3).T).T @ UPRIGHT.T
            else:
                normals = np.zeros_like(points)
                for k in range(3):
                    np.add.at(normals, faces[:, k], _across(points, faces))
            out.append(Skin(points, _unit(normals), _values(scan, at["TEXCOORD_0"], 2) if "TEXCOORD_0" in at else None, faces, prim.get("material"), _colors(scan, at.get("COLOR_0"))))
    return out


def _colors(scan: Glb, index: Optional[int]) -> Optional[np.ndarray]:
    """Return the colors of the points as numbers from 0 to 1, or None if the scan has none."""
    if index is None:
        return None
    accessor = scan.doc["accessors"][index]
    if "sparse" in accessor or "bufferView" not in accessor:
        return None
    view, kind = scan.doc["bufferViews"][accessor["bufferView"]], {5121: "u1", 5123: "<u2", 5126: "<f4"}[accessor["componentType"]]
    wide, each = int(accessor["type"][3:]), np.dtype(kind).itemsize
    raw = np.ndarray((accessor["count"], wide), kind, scan.data, view.get("byteOffset", 0) + accessor.get("byteOffset", 0), (view.get("byteStride", wide * each), each))
    return raw / (1.0 if kind == "<f4" else np.iinfo(kind).max)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _across(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (points[faces[:, k]] for k in range(3))
    return np.cross(b - a, c - a)


def neighbours(points: np.ndarray, faces: np.ndarray, size: float) -> np.ndarray:
    """Return pairs of triangles that share an edge, also across the seams of the texture."""
    _, same = np.unique(np.round(points / size * 2e5).astype(np.int64), axis=0, return_inverse=True)
    corner = same.ravel()[faces]
    edges = np.sort(np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(faces)), 3)
    order = np.lexsort(edges.T)
    edges, owner = edges[order], owner[order]
    twin = (edges[1:] == edges[:-1]).all(axis=1)
    return np.stack([owner[:-1][twin], owner[1:][twin]], axis=1)


def lumps(count: int, pairs: np.ndarray) -> np.ndarray:
    """Return for each of ``count`` triangles the number of the connected surface it belongs to."""
    root = np.arange(count)
    a, b = pairs.T
    while len(a):
        low = np.minimum(root[a], root[b])
        np.minimum.at(root, root[a], low)
        np.minimum.at(root, root[b], low)
        while (root[root] != root).any():
            root = root[root]
        apart = root[a] != root[b]
        a, b = a[apart], b[apart]
    return np.unique(root, return_inverse=True)[1].ravel()


def _touching(first: int, points: np.ndarray, whose: np.ndarray, count: int) -> np.ndarray:
    """Return which of ``count`` lumps hang together with the ``first``, over gaps of up to TOUCHING of their size."""
    group = np.arange(count) == first
    fresh = group.copy()
    while fresh.any():
        rest, near = ~group[whose], fresh[whose]
        if not rest.any():
            break
        reach = TOUCHING * float(np.ptp(points[group[whose]], axis=0).max())
        close = nearest(points[near][::max(1, int(near.sum()) // 200_000)], points[rest])[0] < reach
        fresh = np.bincount(whose[rest][close], minlength=count) > 0
        group |= fresh
    return group


def without_strays(scan: Glb, looked_at: Optional[np.ndarray] = None) -> Tuple[Glb, int, bool]:
    """Remove what a scan picked up around its object. Return how many lumps that were, and whether it could tell.

    ``looked_at`` is the place that the photos look at. If there is much to remove, it may be the other half of the
    object, such as the second shoe of a pair, or the object itself beside a floor. Then nothing is removed.

    Bits of the backdrop come out as loose lumps above, below or beside it. What nearly touches the object belongs to
    it, since scans often tear at thin joints, and so does a loose strand within the space that the object takes up.
    """
    skins = skins_of(scan)
    first = np.cumsum([0] + [len(s.points) for s in skins])
    points, faces = np.concatenate([s.points for s in skins]), np.concatenate([s.faces + n for s, n in zip(skins, first)])
    size = float(np.ptp(points, axis=0).max())
    whose = lumps(len(faces), neighbours(points, faces, size))
    area = np.linalg.norm(_across(points, faces), axis=1)
    weight, count = np.bincount(whose, area), int(whose.max()) + 1
    # corners alone lie too far apart where the triangles are large
    rng = np.random.default_rng(0)
    some = rng.choice(len(faces), 100_000, p=area / area.sum())
    mix = rng.dirichlet((1, 1, 1), len(some))
    corners = np.concatenate([points[faces].reshape(-1, 3), np.einsum("nk,nkj->nj", mix, points[faces[some]])])
    of_corner = np.concatenate([np.repeat(whose, 3), whose[some]])
    # The object is the group of touching lumps that the photos look at, or else the heaviest one.
    is_kept, is_open, best = np.zeros(count, bool), np.ones(count, bool), (np.inf, 0.0)
    while weight[is_open].sum() > (0 if looked_at is not None else -best[1]):
        group = _touching(int(np.where(is_open, weight, -1).argmax()), corners, of_corner, count)
        is_open &= ~group
        box = corners[group[of_corner]]
        beside = 0.0 if looked_at is None else np.linalg.norm(np.maximum(np.maximum(box.min(axis=0) - looked_at, looked_at - box.max(axis=0)), 0))
        if weight[group].sum() > SPECK * weight.sum() and (beside, -weight[group].sum()) < best:
            is_kept, best = group, (beside, -weight[group].sum())
        elif weight[is_open].sum() < SPECK * weight.sum():
            break
    low, high = (f(corners[is_kept[of_corner]], axis=0) for f in (np.min, np.max))
    room = TOUCHING * float((high - low).max())
    middles = points[faces].mean(axis=1)
    center = np.stack([np.bincount(whose, middles[:, k] * area) for k in range(3)], axis=1) / np.maximum(weight, 1e-30)[:, None]
    is_stray = ~is_kept & ((center < low - room) | (center > high + room)).any(axis=1)
    if not is_stray.any():
        return scan, 0, True
    if weight[is_stray].sum() > UNSURE[looked_at is not None] * weight.sum():
        return scan, 0, False
    out = _Writer(scan)
    keep = np.split(~is_stray[whose], np.cumsum([len(s.faces) for s in skins])[:-1])
    prims = [out.surface(s.points, s.normals, s.uv, s.faces[k], s.material, s.color) for s, k in zip(skins, keep) if k.any()]
    out.node("Scan", prims, {})
    return out.done(), int(is_stray.sum()), True


def _has_scipy() -> bool:
    return importlib.util.find_spec("scipy") is not None


def share_out(middles: np.ndarray, ways: np.ndarray, pairs: np.ndarray, points: np.ndarray, facing: np.ndarray, whose: np.ndarray) -> np.ndarray:
    """Return the part of the model that every triangle of the scan belongs to. All lengths are in sizes of the object.

    A triangle goes to the part that lies nearest and faces the same way, unless its neighbours all go elsewhere.
    """
    try:
        from scipy.spatial import cKDTree
        away, at = cKDTree(points).query(middles, k=CLOSEST, workers=-1)
    except ImportError:
        away, at = (x[:, None] for x in nearest(points, middles))
    cost = away + FACING * (1 - np.einsum("nkj,nj->nk", facing[at], ways)) / 2
    asked = whose[at]
    now = asked[np.arange(len(asked)), cost.argmin(axis=1)]
    a, b = np.concatenate([pairs, pairs[:, ::-1]]).T
    for turn in range(ROUNDS):
        total = np.empty_like(cost)
        for k in range(asked.shape[1]):
            total[:, k] = cost[:, k] + SMOOTH * np.bincount(a, now[b] != asked[a, k], len(now))
        best = asked[np.arange(len(asked)), total.argmin(axis=1)]
        # every other triangle at a time, or two neighbours could swap forever
        change = (best != now) & (np.arange(len(now)) % 2 == turn % 2)
        if turn > 3 and not (best != now).any():
            break
        now = np.where(change, best, now)
    return now


class _Writer:
    """Adds surfaces to a copy of the scan's file, which already holds the textures."""

    def __init__(self, scan: Glb) -> None:
        self.doc: Dict[str, Any] = copy.deepcopy(scan.doc)
        self.data = bytearray(scan.data)
        self.doc.update(nodes=[], meshes=[], scenes=[dict(nodes=[])], scene=0)
        for key in ("materials", "accessors", "bufferViews"):
            self.doc.setdefault(key, [])

    def _add(self, values: np.ndarray, kind: int, shape: str, target: int) -> int:
        self.data.extend(b"\0" * (-len(self.data) % 4))
        self.doc["bufferViews"].append(dict(buffer=0, byteOffset=len(self.data), byteLength=values.nbytes, target=target))
        entry: Dict[str, Any] = dict(bufferView=len(self.doc["bufferViews"]) - 1, componentType=kind, count=len(values), type=shape)
        if shape == "VEC3" and kind == 5126:
            entry.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        self.data.extend(values.tobytes())
        self.doc["accessors"].append(entry)
        return len(self.doc["accessors"]) - 1

    def surface(self, points: np.ndarray, normals: np.ndarray, uv: Optional[np.ndarray], faces: np.ndarray, material: Optional[int],
                color: Optional[np.ndarray] = None) -> Dict[str, Any]:
        used, order = np.unique(faces, return_inverse=True)
        at = dict(POSITION=self._add((points[used] @ UPRIGHT).astype("<f4"), 5126, "VEC3", 34962),
                  NORMAL=self._add((_unit(normals[used]) @ UPRIGHT).astype("<f4"), 5126, "VEC3", 34962))
        if uv is not None:
            at["TEXCOORD_0"] = self._add(uv[used].astype("<f4"), 5126, "VEC2", 34962)
        if color is not None:
            at["COLOR_0"] = self._add(color[used].astype("<f4"), 5126, f"VEC{color.shape[1]}", 34962)
        prim: Dict[str, Any] = dict(attributes=at, indices=self._add(order.ravel().astype("<u4"), 5125, "SCALAR", 34963))
        if material is not None:
            prim["material"] = material
        return prim

    def node(self, name: str, prims: List[Dict[str, Any]], extras: Dict[str, Any]) -> None:
        self.doc["meshes"].append(dict(name=name, primitives=prims))
        self.doc["nodes"].append(dict(name=name, mesh=len(self.doc["meshes"]) - 1, extras=extras))
        self.doc["scenes"][0]["nodes"].append(len(self.doc["nodes"]) - 1)

    def done(self) -> Glb:
        from pieces import _compact
        self.doc["buffers"] = [dict(byteLength=len(self.data))]
        return _compact(Glb(self.doc, bytes(self.data)))


def _plain(model: Glb, node: int) -> Dict[str, Any]:
    """Return the material of a part without its textures: enough for what is hidden."""
    prim = model.doc["meshes"][model.doc["nodes"][node]["mesh"]]["primitives"][0]
    made = model.doc.get("materials", [])
    old = made[prim["material"]] if "material" in prim else {}
    look = old.get("pbrMetallicRoughness", {})
    return dict(name=old.get("name", "Hidden") + ".hidden", doubleSided=True, pbrMetallicRoughness={
        k: look[k] for k in ("baseColorFactor", "metallicFactor", "roughnessFactor") if k in look} or dict(metallicFactor=0.0))


def cut(scan: Glb, model: Glb, turn: Optional[float] = None) -> Tuple[Glb, Dict[str, Any]]:
    """Return the scan in the pieces, the size and the place of the model, and what each part got of it."""
    parts = parts_of(model)
    solid = [k for k, p in enumerate(parts) if not p.fibers and np.linalg.norm(_across(p.points, p.faces), axis=1).sum() > 0]
    if not solid:
        raise ValueError("the model holds nothing but loose fibers")
    shown = [parts[k] for k in solid]
    points, facing, whose = spread(shown, POINTS if _has_scipy() else POINTS // 4)
    low, high = points.min(axis=0), points.max(axis=0)
    middle, size = (low + high) / 2, float((high - low).max())
    points = (points - middle) / size
    outside = seen_from_outside(points)
    # A body just below its clothes must not get any of the scan, so this has to be stricter than the check of a shape.
    in_model = _Outside(points)
    in_sight = in_model.shows(points, -IN_SIGHT)
    skins = skins_of(scan)
    skin_points = spread([Part("", "", s.points, s.faces, False) for s in skins], 60_000)[0]
    scale, rotation, shift, turned = laid_over(skin_points, points[outside][::max(1, int(outside.sum()) // 60_000)], turn)
    skins = [s._replace(points=scale * s.points @ rotation.T + shift, normals=s.normals @ rotation.T) for s in skins]

    first = np.cumsum([0] + [len(s.points) for s in skins])
    every = np.concatenate([s.points for s in skins])
    faces = np.concatenate([s.faces + n for s, n in zip(skins, first)])
    across = _across(every, faces)
    area = np.linalg.norm(across, axis=1) / 2
    middles, ways = every[faces].mean(axis=1), across / np.maximum(2 * area[:, None], 1e-15)
    pairs = neighbours(every, faces, 1.0)
    given = share_out(middles, ways, pairs, points[in_sight], facing[in_sight], whose[in_sight])
    # crumbs go to the parts around them
    whole = np.array([np.linalg.norm(_across(p.points, p.faces), axis=1).sum() / 2 for p in shown]) / size ** 2
    showing = whole * np.bincount(whose[in_sight], minlength=len(shown)) / np.maximum(np.bincount(whose, minlength=len(shown)), 1)
    got = np.bincount(given, area, minlength=len(shown))
    has_scan = got > FEWEST * showing
    if not has_scan.any():
        raise ValueError("the scan and the model do not agree anywhere. Give the direction with --turn, or use a better model")
    if (~has_scan & (got > 0)).any():
        fine = in_sight & has_scan[whose]
        given = share_out(middles, ways, pairs, points[fine], facing[fine], whose[fine])
    off = nearest(points[outside], middles[::max(1, len(middles) // 50_000)])[0]

    out, rows, outside_scan = _Writer(scan), [], _Outside(spread([Part("", "", every, faces, False)], 1_500_000, 7)[0])
    nodes = _mesh_nodes(model)
    node_of = {name: i for name, i in zip([p.name for p in parts], [n for n in nodes if _has_points(model, n)])}
    of_skin = np.repeat(np.arange(len(skins)), [len(s.faces) for s in skins])
    skin_at = np.concatenate([np.arange(len(s.faces)) for s in skins])
    for k, part in enumerate(shown):
        extras = dict((model.doc["nodes"][node_of[part.name]].get("extras") or {}), piece=part.piece)
        mine = given == k
        is_scanned = bool(has_scan[k] and mine.any())
        if is_scanned:
            prims = [out.surface(s.points * size + middle, s.normals, s.uv, s.faces[skin_at[mine & (of_skin == n)]], s.material, s.color)
                     for n, s in enumerate(skins) if (mine & (of_skin == n)).any()]
            out.node(part.name, prims, dict(extras, scanned=True))
        hidden = _hidden(part, middle, size, middles, ways, given != k, outside_scan, in_model, is_scanned)
        if hidden is not None:
            out.doc["materials"].append(_plain(model, node_of[part.name]))
            normals = np.zeros_like(hidden[0])
            for c in range(3):
                np.add.at(normals, hidden[1][:, c], _across(*hidden))
            prim = out.surface(hidden[0] * size + middle, normals, None, hidden[1], len(out.doc["materials"]) - 1)
            out.node(part.name + (".hidden" if is_scanned else ""), [prim], dict(extras, scanned=False))
        rows.append(dict(part=part.name, piece=part.piece, scanned_share=round(float(area[mine].sum() / area.sum()), 4), is_scanned=bool(is_scanned), is_left_out=hidden is None and not is_scanned))
    report = dict(turned=float(turned), model_off_percent=dict(median=round(100 * float(np.median(off)), 2), nine_tenths_below=round(100 * float(np.percentile(off, 90)), 2)),
                  parts=sorted(rows, key=lambda r: -r["scanned_share"]), not_scanned=[r["part"] for r in rows if not r["is_scanned"] and not r["is_left_out"]], not_in_scan=[r["part"] for r in rows if r["is_left_out"]],
                  left_out=[p.name for k, p in enumerate(parts) if k not in solid])
    return out.done(), report


class _Outside:
    """Tells what would show in front of a surface from any side."""

    def __init__(self, dense: np.ndarray) -> None:
        self.views = []
        for up in (-90, -50, -20, 10, 40, 65, 90):
            for around in range(0, 360 if abs(up) < 90 else 30, 30):
                way, right, top = camera_axes(*np.radians([around, up, 0.0]))[0]
                front = np.full((PIXELS, PIXELS), -np.inf)
                i, j = self._cells(dense, right, top)
                np.maximum.at(front, (j, i), dense @ way)
                self.views.append((way, right, top, front))

    @staticmethod
    def _cells(points: np.ndarray, right: np.ndarray, top: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        i, j = (np.clip(((points @ a / 1.8 + 0.5) * PIXELS).astype(int), 0, PIXELS - 1) for a in (right, top))
        return i, j

    def shows(self, points: np.ndarray, above: float = BELOW) -> np.ndarray:
        """Return which points lie more than ``above`` in front of it. With a negative one, which are not covered."""
        seen = np.zeros(len(points), bool)
        for way, right, top, front in self.views:
            i, j = self._cells(points, right, top)
            seen |= points @ way > front[j, i] + above
        return seen


def _has_points(model: Glb, node: int) -> bool:
    prims = model.doc["meshes"][model.doc["nodes"][node]["mesh"]]["primitives"]
    return any(model.doc["accessors"][p["attributes"]["POSITION"]]["count"] for p in prims)


def _hidden(part: Part, middle: np.ndarray, size: float, centers: np.ndarray, ways: np.ndarray, covers: np.ndarray, outside: _Outside, in_model: _Outside,
            is_scanned: bool) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return what the scan does not show of a part, kept below the scan. The whole part, if it is too small for the scan.

    That is only where another part covers it (``covers``): below its own skin a part needs no second one.
    """
    points = (part.points - middle) / size
    away, at = nearest(centers, points)
    above = np.einsum("nj,nj->n", points - centers[at], ways[at])
    if not is_scanned:
        # a body under clothes lies inside the scan and stays whole; what sticks out of it is not there in reality
        on_it = (np.abs(above) < 3 * BELOW) & (away < 3 * CLOSE)
        fits = (away < 3 * BELOW) | on_it | ~outside.shows(points)
        if fits.mean() <= REAL:
            return None
        if in_model.shows(points, -IN_SIGHT).mean() < SLIGHTLY:  # covered in the model, so nothing of it may show here
            points = np.where((on_it & (above > -BELOW))[:, None], points - (above + BELOW)[:, None] * ways[at], points)
        return points, part.faces
    covered = ~in_model.shows(points, -IN_SIGHT) & ((above < 0) | (away < CLOSE))
    deep = covers[at] & (covered | ((above < -3 * BELOW) & (away > 3 * BELOW)))
    keep = deep[part.faces].any(axis=1)  # with a rim that reaches up to the scan
    if not keep.any():
        return None
    lift = above > -BELOW
    points = np.where(lift[:, None], centers[at] - BELOW * ways[at], points)
    left = part.faces[keep]
    shows = outside.shows(points)[left].any(axis=1) | outside.shows(points[left].mean(axis=1))
    return (points, left[~shows]) if (~shows).any() else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("scan", type=Path)
    cli.add_argument("model", type=Path, help="a model of the same thing whose pieces have names")
    cli.add_argument("output", type=Path)
    cli.add_argument("--turn", type=float, help="degrees to turn the scan so that it faces as the model does; found if left out")
    args = cli.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError(f"{args.output} exists already")
        made, report = cut(read_glb(args.scan), read_glb(args.model), args.turn)
        write_glb(made, args.output)
    except (OSError, ValueError, KeyError) as problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=1))
    if report["not_in_scan"]:
        print("NOTE: these parts of the model lie nowhere on the scan, so they are left out:", ", ".join(report["not_in_scan"][:20]), file=sys.stderr)
    off = report["model_off_percent"]
    print(f"Saved {args.output}. The model was off by {off['median']}% of its size in the middle, and by more than {off['nine_tenths_below']}% in a tenth of places.", file=sys.stderr)
    if report["not_scanned"]:
        print("NOTE: the scan shows too little of these parts, so they keep the shape of the model:", ", ".join(report["not_scanned"][:20]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
