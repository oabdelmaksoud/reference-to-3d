"""Tell whether the pieces of a scene could stand as they were built, and set down what hangs in the air.

    notes = check_support(objects)       # studio.py does this for a scene with a camera of its own
    settle("Drum")                       # lower a piece until it touches what is below it

Nothing is simulated. Each piece must touch something that is held itself, down to the ground. What only stands on
others must have its center of mass above the place it stands on, and no two pieces may be inside each other. A piece
that leans or is fixed to a wall is held from the side; declare what is fixed with ``piece(..., over="Wall")``.
"""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

TOUCH = 0.008     # metres between two pieces that count as touching
DEEP = 0.012      # metres one piece may be inside another
SPOTS = 1500      # points of a piece that are compared
TIP = 0.004       # metres the center of mass may be outside of what a piece stands on


class Body(NamedTuple):
    points: np.ndarray    # its corners, and spots spread over its faces: a plain box has eight corners only
    facing: np.ndarray    # which way the face at each spot looks; 0 at the corners, which belong to several
    tree: Any
    low: np.ndarray
    high: np.ndarray
    middle: np.ndarray    # center of mass, of an even material
    over: Tuple[str, ...]
    solid: Any            # the closed shapes among its parts, which alone have an inside; None without any


def _bodies(objects: Sequence[Any]) -> Dict[str, Body]:
    import bpy
    from mathutils.bvhtree import BVHTree
    from pieces import FIBERS, OVER, TAG
    parts: Dict[str, List[Any]] = {}
    for o in objects:
        if o.type == "MESH" and len(o.data.polygons) and not FIBERS.search(o.name):
            parts.setdefault(o.get(TAG, o.name), []).append(o)
    graph = bpy.context.evaluated_depsgraph_get()
    out = {}
    for name, members in parts.items():
        points, faces, closed, over = [], [], [], set()
        for o in members:
            start = sum(map(len, points))
            shaped = o.evaluated_get(graph) if o.modifiers else None
            data = shaped.to_mesh() if shaped else o.data
            if not len(data.polygons):
                continue
            xyz = np.empty(len(data.vertices) * 3, dtype=np.float32)
            data.vertices.foreach_get("co", xyz)
            m = np.array(o.matrix_world)
            points.append(xyz.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
            way = -1 if np.linalg.det(m[:3, :3]) < 0 else 1
            mine = [tuple(start + v for v in p.vertices)[::way] for p in data.polygons]
            faces += mine
            if _is_closed(points[-1], [tuple(v - start for v in f) for f in mine]):
                closed += mine
            if shaped:
                shaped.to_mesh_clear()
            over |= {w for w in str(o.get(OVER, "")).split(",") if w}
        if not faces:
            continue
        xyz = np.concatenate(points)
        spots, facing = _spread(xyz, faces)
        out[name] = Body(np.concatenate([xyz, spots]), np.concatenate([np.zeros_like(xyz), facing]), BVHTree.FromPolygons(xyz.tolist(), faces), xyz.min(axis=0), xyz.max(axis=0), _middle(xyz, faces), tuple(over),
                         BVHTree.FromPolygons(xyz.tolist(), closed) if closed else None)
    return out


def _is_closed(points: np.ndarray, faces: Sequence[Tuple[int, ...]]) -> bool:
    """Whether every edge has a face on both sides. Points at one place count as one: a GLB splits them at seams."""
    _, one = np.unique(np.round(points / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    one, count = one.ravel(), {}
    for f in faces:
        ring = [int(one[v]) for v in f]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            if a != b:
                count[(min(a, b), max(a, b))] = count.get((min(a, b), max(a, b)), 0) + 1
    return bool(count) and all(n % 2 == 0 for n in count.values())


def _spread(points: np.ndarray, faces: Sequence[Tuple[int, ...]]) -> Tuple[np.ndarray, np.ndarray]:
    three = points[np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)])]
    normal = np.cross(three[:, 1] - three[:, 0], three[:, 2] - three[:, 0])
    area = np.linalg.norm(normal, axis=1)
    if area.sum() <= 0:
        return points[:0], points[:0]
    pick = np.random.default_rng(0)
    which = pick.choice(len(three), 4 * SPOTS, p=area / area.sum())
    some = three[which]
    a, b = np.sqrt(pick.random((4 * SPOTS, 1))), pick.random((4 * SPOTS, 1))
    return some[:, 0] * (1 - a) + some[:, 1] * a * (1 - b) + some[:, 2] * a * b, normal[which] / area[which, None]


def _middle(points: np.ndarray, faces: Sequence[Tuple[int, ...]]) -> np.ndarray:
    three = np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)])
    a, b, c = (points[three[:, k]] - points.mean(axis=0) for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    box = np.prod(np.maximum(np.ptp(points, axis=0), 1e-6))
    if abs(volume.sum()) > 0.01 * box:
        return points.mean(axis=0) + ((a + b + c) / 4 * volume[:, None]).sum(axis=0) / volume.sum()
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)  # an open sheet
    return points.mean(axis=0) + ((a + b + c) / 3 * area[:, None]).sum(axis=0) / max(area.sum(), 1e-12)


def _near(mine: Body, body: Body, by: float) -> np.ndarray:
    some = np.flatnonzero(((mine.points > body.low - by) & (mine.points < body.high + by)).all(axis=1))
    if len(some) > SPOTS:
        some = some[np.random.default_rng(0).choice(len(some), SPOTS, replace=False)]
    return some


def _inside(tree: Any, point: Any) -> bool:
    """Whether a point is inside a closed shape: most of three rays leave it an odd number of times."""
    from mathutils import Vector
    votes = 0
    for way in (Vector((0.31, 0.17, 0.93)), Vector((-0.71, 0.53, 0.46)), Vector((0.11, -0.86, 0.49))):
        start, hits = Vector(point), 0
        while hits < 60:
            spot = tree.ray_cast(start, way)[0]
            if spot is None:
                break
            hits, start = hits + 1, spot + way * 1e-5
        votes += hits % 2
    return votes >= 2


class Contact(NamedTuple):
    below: np.ndarray    # where the first piece stands on the second
    beside: np.ndarray   # where it leans on it or hangs from it
    deep: float          # metres it is inside it
    sunk: float          # metres it has gone down into what it stands on


def _contact(one: Body, two: Body) -> Optional[Contact]:
    if (one.low > two.high + TOUCH).any() or (two.low > one.high + TOUCH).any():
        return None
    below, beside, deep, sunk = [], [], [], [0.0]
    for mine, body, sign in ((one, two, 1), (two, one, -1)):
        for p, facing in ((mine.points[k], mine.facing[k]) for k in _near(mine, body, TOUCH)):
            spot, normal, _, far = body.tree.find_nearest(p.tolist())
            if spot is None:
                continue
            spot, normal = np.array(spot), np.array(normal)
            behind = far > TOUCH and body.solid is not None and (spot - p) @ normal > 0 and _inside(body.solid, p.tolist())
            if body.solid is None and normal @ (mine.middle - spot) < 0:
                normal = -normal  # a sheet has no outside: it faces whatever touches it
            if behind:
                deep.append(far)
                if normal[2] * sign > 0.5:
                    sunk.append(far)
            if far <= TOUCH or behind:
                # A wall just under a clock is near its lower face, but does not carry it: the two faces do not meet.
                turned = abs(facing @ normal) if mine.solid is None else -(facing @ normal)
                meets = behind or not facing.any() or turned > 0.5
                (below if normal[2] * sign > 0.5 and meets else beside).append(spot)
    if not below and not beside:
        return None
    depth = float(np.percentile(deep, 80)) if len(deep) >= 3 else 0.0
    return Contact(np.array(below).reshape(-1, 3), np.array(beside).reshape(-1, 3), depth, max(sunk))


def _outside(point: np.ndarray, spots: np.ndarray) -> float:
    """Return how far a point is outside the smallest convex area around the spots, in metres; 0 inside."""
    spots = np.unique(spots.round(5), axis=0)
    if len(spots) < 3 or np.linalg.matrix_rank(spots - spots[0], tol=1e-4) < 2:
        a, b = spots[np.lexsort(spots.T)[[0, -1]]]
        along = np.clip((point - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
        return float(np.linalg.norm(a + along * (b - a) - point))

    def half(rows: Any) -> List[np.ndarray]:
        hull: List[np.ndarray] = []
        for p in rows:
            while len(hull) > 1 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) <= 0:
                hull.pop()
            hull.append(p)
        return hull[:-1]
    ring = np.array(half(spots) + half(spots[::-1]))
    after = np.roll(ring, -1, axis=0) - ring
    left = after[:, 0] * (point - ring)[:, 1] - after[:, 1] * (point - ring)[:, 0]
    if (left >= 0).all():
        return 0.0
    along = np.clip(((point - ring) * after).sum(axis=1) / (after ** 2).sum(axis=1), 0, 1)
    return float(np.linalg.norm(ring + along[:, None] * after - point, axis=1).min())


def check_support(objects: Sequence[Any]) -> List[str]:
    """Return what could not stand as it was built."""
    bodies = _bodies(objects)
    if not bodies:
        return []
    ground = min(b.low[2] for b in bodies.values())
    names, notes = list(bodies), []
    touching: Dict[str, Dict[str, Contact]] = {n: {} for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for one, two in ((a, b), (b, a)):
                found = _contact(bodies[one], bodies[two])
                if found is None:
                    break
                touching[one][two] = found
            joined = b in bodies[a].over or a in bodies[b].over
            if b in touching[a] and touching[a][b].deep > DEEP and not joined:
                notes.append(f"{a} and {b} are {1000 * touching[a][b].deep:.0f} mm inside each other. Move or reshape one, or build one with over= if they are joined.")
    held = {n for n in names if bodies[n].low[2] < ground + TOUCH}
    fresh = set(held)
    while fresh:
        fresh = {n for n in names if n not in held and (fresh & (set(touching[n]) | set(bodies[n].over)))}
        held |= fresh
    for name in names:
        body = bodies[name]
        if name not in held:
            gap = _drop(name, bodies)
            notes.append(f"{name} hangs in the air" + (f", {1000 * gap:.0f} mm above what is below it" if gap is not None else "")
                         + ". Set it down with settle() from scene_physics.py, or build what holds it.")
            continue
        if body.over or body.low[2] < ground + TOUCH or not touching[name]:
            continue
        below = [c.below for c in touching[name].values() if len(c.below)]
        beside = [n for n, c in touching[name].items() if len(c.beside) and not len(c.below)
                  and bodies[n].high[2] > body.low[2] + 0.25 * (body.high[2] - body.low[2])]
        if below and not beside:
            off = _outside(body.middle[:2], np.concatenate(below)[:, :2])
            if off > TIP:
                notes.append(f"{name} would tip over: its center of mass is {1000 * off:.0f} mm outside of what it stands on.")
        elif not below:
            notes.append(f"{name} is held only from the side, by {', '.join(sorted(touching[name])[:3])}. If it is fixed there, build it with over=.")
    return notes


def _drop(name: str, bodies: Dict[str, Body], onto: Optional[str] = None) -> Optional[float]:
    """Return how far a piece can fall before it touches another one, or the one named."""
    from mathutils import Vector
    me, down, gaps = bodies[name], Vector((0, 0, -1)), []
    pick = np.random.default_rng(0)
    for other, body in bodies.items():
        if other == name or onto not in (None, other) or (body.low[:2] > me.high[:2]).any() or (body.high[:2] < me.low[:2]).any():
            continue
        for points, tree, way in ((me.points, body.tree, down), (body.points, me.tree, -down)):
            over = points[((points[:, :2] >= np.maximum(me.low, body.low)[:2]) & (points[:, :2] <= np.minimum(me.high, body.high)[:2])).all(axis=1)]
            if len(over) > 4 * SPOTS:
                over = over[pick.choice(len(over), 4 * SPOTS, replace=False)]
            for p in over:
                far = tree.ray_cast(Vector(p), way)[3]
                if far is not None:
                    gaps.append(far)
    return min(gaps) if gaps else None


def _lower(objects: Sequence[Any], by: float) -> None:
    """Move objects down. One that hangs on another of them comes along by itself."""
    import bpy
    from mathutils import Matrix

    def carried(o: Any) -> bool:
        while o.parent:
            o = o.parent
            if o in objects:
                return True
        return False
    for o in [o for o in objects if not carried(o)]:
        o.matrix_world = Matrix.Translation((0, 0, -by)) @ o.matrix_world
    bpy.context.view_layer.update()


def _press(objects: Sequence[Any], others: Sequence[Body], sag: float) -> None:
    import bpy
    from mathutils import Vector
    _lower(objects, sag)
    for o in objects:
        if o.modifiers:  # what is pressed flat is the shape that shows
            graph = bpy.context.evaluated_depsgraph_get()
            shaped = bpy.data.meshes.new_from_object(o.evaluated_get(graph), depsgraph=graph)
            o.modifiers.clear()
            o.data = shaped
        elif o.data.users > 1:
            o.data = o.data.copy()
        back, reach = o.matrix_world.inverted(), 1.5 * sag + 1e-3  # the first contact was found from a sample of spots
        for v in o.data.vertices:
            p = o.matrix_world @ v.co
            tops = [body.tree.ray_cast(p + Vector((0, 0, reach)), Vector((0, 0, -1)), reach)[0] for body in others
                    if (body.low[:2] <= np.array(p)[:2]).all() and (body.high[:2] >= np.array(p)[:2]).all()]
            tops = [t.z for t in tops if t is not None]
            if tops:
                v.co = back @ Vector((p.x, p.y, max(tops)))
        o.data.update()
    bpy.context.view_layer.update()


def settle(names: Union[str, Sequence[str]], sag: float = 0.0, onto: Optional[str] = None) -> Dict[str, float]:
    """Lower pieces, one after another, until each touches what is below it, and return by how many metres.

    Something soft, such as a balloon, a bag or a cushion, does not stand on one point: ``sag`` is how many metres its
    own weight presses it down further, and its underside becomes flat there. ``onto`` names what it shall come
    to rest on, when something at its side, such as a skirting board, is touched first.
    """
    import bpy
    from pieces import TAG
    moved = {}
    for name in [names] if isinstance(names, str) else names:
        bpy.context.view_layer.update()
        objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        bodies = _bodies(objects)
        if name not in bodies:
            raise ValueError(f"There is no piece {name!r}")
        if onto is not None and onto not in bodies:
            raise ValueError(f"There is no piece {onto!r}")
        # What is worn on it or fixed to it comes along. What it is itself fixed to holds it where they touch.
        along = {name}
        while True:
            more = {n for n, b in bodies.items() if n not in along and along & set(b.over)}
            if not more:
                break
            along |= more
        hosts = [h for h in bodies[name].over if h in bodies and h not in along]
        if not sag and any(_contact(bodies[name], bodies[h]) for h in hosts):
            moved[name] = 0.0
            continue
        others = {n: b for n, b in bodies.items() if n not in along}
        for other, body in others.items():
            found = _contact(bodies[name], body) if onto in (None, other) and other not in hosts else None
            if found and found.sunk > TOUCH:
                raise ValueError(f"{name} is already {1000 * found.sunk:.0f} mm inside {other}: move it up first, then set it down")
        gap = _drop(name, {name: bodies[name], **others}, onto)
        if gap is None:
            raise ValueError(f"There is nothing below {name!r} to set it down on")
        parts = [o for o in objects if o.get(TAG, o.name) == name]
        _lower([o for o in objects if o.get(TAG, o.name) in along], gap)
        if sag:
            _press(parts, [b for n, b in others.items() if onto in (None, n)], sag)
        moved[name] = round(gap + sag, 4)
    bpy.context.view_layer.update()
    return moved
