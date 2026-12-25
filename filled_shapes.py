"""Things shaped by air, stuffing or crushing: foil balloons, cushions, crumpled paper, plastic bags. Metres.

    gold = detail.material("Foil", "d8a520", rough=.12, metal=1)
    four = inflated([[(0, .3), (.5, .3), ...], [(...)]], puff=.8)      # an outline, and holes in it
    two = inflated_line([(0, .8), (.3, .9), (.4, .6), (0, 0), (.45, 0)], width=.18)
    add("Balloon", four, gold, at=(1.4, 3.8, .45), turn=(-12, 0, 20))
    add("Seat", cushion((2.0, .9, .16), dents=[(.4, .1, .02, .25)]), fabric, at=(1.4, 1, .42))
    add("Tissue", crumpled_sheet(.20, .20, squeeze=.5, seed=4), paper, at=(.3, 1.5, .45))
    add("Bag", crumpled_bag((.20, .14, .13), mouth=.5), plastic, at=(-1.7, 2, 0), turn=(0, 60, 0))

Each shape is (points, faces, uv) around its own origin, with uv in metres. Flat outlines are drawn as x and z,
as seen from the front (-Y). add() makes the mesh; give paper, foil and bags a material with double_sided=True.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional, Sequence, Tuple

import numpy as np

import detail

TAU = 2.0 * np.pi


class Shape(NamedTuple):
    points: np.ndarray
    faces: np.ndarray
    uv: np.ndarray


def turned(points: np.ndarray, turn: Sequence[float]) -> np.ndarray:
    """Turn points by degrees about x, then y, then z, as Blender does."""
    for axis, angle in enumerate(np.radians(turn)):
        c, s, out = np.cos(angle), np.sin(angle), points.copy()
        j, k = (axis + 1) % 3, (axis + 2) % 3
        out[:, j], out[:, k] = c * points[:, j] - s * points[:, k], s * points[:, j] + c * points[:, k]
        points = out
    return points


def add(name: str, shape: Shape, mat: Any, at: Sequence[float] = (0, 0, 0), turn: Sequence[float] = (0, 0, 0),
        tile: float = 1.0, crisp: bool = False) -> Any:
    """Make a mesh of a shape. ``tile`` is the size in metres that one texture tile covers; ``crisp`` keeps creases sharp."""
    obj = detail.mesh(name, turned(shape.points, turn) + np.asarray(at, float), shape.faces, mat, shape.uv / tile, join=True)
    if crisp:
        obj.data.polygons.foreach_set("use_smooth", np.zeros(len(obj.data.polygons), dtype=bool))
        obj.data.update()
    return obj


def _on_segments(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return for each point the nearest spot on some segments, its distance, and how far along them it lies."""
    along = b - a
    length = np.linalg.norm(along, axis=1)
    begin = np.r_[0, np.cumsum(length)[:-1]]
    near, best, at = np.zeros_like(p), np.full(len(p), np.inf), np.zeros(len(p))
    for k in range(len(a)):
        t = np.clip((p - a[k]) @ along[k] / max(length[k] ** 2, 1e-18), 0, 1)
        spot = a[k] + t[:, None] * along[k]
        gap = np.linalg.norm(p - spot, axis=1)
        closer = gap < best
        near[closer], best[closer], at[closer] = spot[closer], gap[closer], (begin[k] + t * length[k])[closer]
    return near, best, at


def _blown_height(inside: np.ndarray, step: float) -> np.ndarray:
    """Solve for the skin over a mask. The square root of the solution is round across a tube."""
    up = np.zeros(inside.shape)
    rows, columns = np.indices(inside.shape)
    odd = (rows + columns) % 2 == 1
    rate = 2 / (1 + np.sin(np.pi / max(inside.shape)))
    for _ in range(3 * max(inside.shape)):
        for half in (odd, ~odd):
            mean = np.zeros_like(up)
            mean[1:-1, 1:-1] = (up[:-2, 1:-1] + up[2:, 1:-1] + up[1:-1, :-2] + up[1:-1, 2:] + step ** 2) / 4
            use = half & inside
            up[use] += rate * (mean[use] - up[use])
    return np.sqrt(2 * np.maximum(up, 0))


def _uneven_wave(s: np.ndarray, length: float, seed: int) -> np.ndarray:
    """A wave from -1 to 1 whose crests come at uneven distances and heights."""
    rng = np.random.default_rng(seed)
    phase = TAU * s / length
    for k, size in zip((.23, .41, .11), (1.1, .7, 1.6)):
        phase = phase + size * np.sin(k * TAU * s / length + rng.uniform(0, TAU))
    return np.sin(phase) * (.65 + .35 * np.sin(.17 * TAU * s / length + rng.uniform(0, TAU)))


def _blow(low: np.ndarray, high: np.ndarray, edge: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]],
          puff: float, creases: float, cells: int, seed: int) -> Shape:
    """Inflate what lies inside an edge. ``edge`` gives the nearest edge spot, the distance (below 0 inside) and the place along it."""
    step = float((high - low).max()) / cells
    axes = [np.arange(low[k] - 2 * step, high[k] + 2.5 * step, step) for k in (0, 1)]
    x, z = np.meshgrid(*axes)
    flat = np.stack([x.ravel(), z.ravel()], axis=1)
    near, gap, along = edge(flat)
    # A corner of the grid that all but touches the edge goes onto it, so that no sliver is left between them.
    inside = (gap < -.25 * step).reshape(x.shape)
    if inside.sum() < 9:
        raise ValueError("The outline is too thin for so few cells: check that it is in metres, or raise cells")
    height = _blown_height(inside, step).ravel()
    wide = float(height.max())
    # Foil and cloth cannot shrink at the seam, so creases run in from it and fade.
    depth = np.maximum(-gap, 0)
    fold = creases * wide * _uneven_wave(along, .42 * wide + 2.5 * step, seed) * np.exp(-depth / (.45 * wide)) * np.minimum(depth / (.12 * wide), 1)
    height = np.where(inside.ravel(), puff * np.maximum(height + fold, .05 * height), 0)
    index = np.arange(x.size).reshape(x.shape)
    quads = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], axis=-1).reshape(-1, 4)
    quads = quads[inside.ravel()[quads].any(axis=1)]
    flat = np.where(inside.ravel()[:, None], flat, near)  # the outermost corners move onto the edge
    faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    faces = faces[(height[faces] > 0).any(axis=1)]  # where both skins lie in the seam there is nothing between them
    used, small = np.unique(faces, return_inverse=True)
    small = small.reshape(-1, 3)
    front = np.stack([flat[used, 0], -height[used], flat[used, 1]], axis=1)
    back = front * (1, -1, 1)
    uv = flat[used] - low
    return Shape(np.concatenate([front, back]), np.concatenate([small, small[:, ::-1] + len(front)]), np.concatenate([uv, uv]))


def inflated(outlines: Sequence[Sequence[Sequence[float]]], puff: float = .8, creases: float = .10, cells: int = 110, seed: int = 7) -> Shape:
    """A flat outline blown up: foil balloon, pillow, air mattress, stuffed toy.

    ``outlines`` holds one or more closed outlines as (x, z) in metres; one inside another is a hole. ``puff`` 1 is
    round across a narrow part. ``creases`` run in from the seam: 0.03 for a pillow, 0.10 for foil.
    """
    rings = [np.asarray(ring, float) for ring in outlines]
    if any(ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3 for ring in rings):
        raise ValueError("Each outline needs at least three (x, z) points")
    a = np.concatenate(rings)
    b = np.concatenate([np.roll(ring, -1, axis=0) for ring in rings])

    def edge(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        near, gap, along = _on_segments(p, a, b)
        crossed = np.zeros(len(p), bool)
        for (x0, z0), (x1, z1) in zip(a, b):
            if z0 != z1:
                crossed ^= ((z0 > p[:, 1]) != (z1 > p[:, 1])) & (p[:, 0] < (x1 - x0) * (p[:, 1] - z0) / (z1 - z0) + x0)
        return near, np.where(crossed, -gap, gap), along
    return _blow(a.min(axis=0), a.max(axis=0), edge, puff, creases, cells, seed)


def inflated_line(points: Sequence[Sequence[float]], width: float, puff: float = .8, creases: float = .10, cells: int = 110,
                  seed: int = 7, smooth: bool = True) -> Shape:
    """A line of a given width blown up: a digit or letter balloon, a swim ring, a bolster. ``points`` are (x, z).

    ``smooth`` bends it through the points; without it the corners stay. Repeat the first point to close it.
    """
    line = np.asarray(points, float)
    if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2 or width <= 0:
        raise ValueError("The line needs at least two (x, z) points and a width above 0")
    if smooth and len(line) > 2:
        from soft_shapes import _smooth_path
        line = _smooth_path(line, np.linspace(0, 1, 12 * len(line)))

    def edge(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        near, gap, along = _on_segments(p, line[:-1], line[1:])
        side = (p - near) / np.maximum(gap, 1e-12)[:, None]
        left = np.cumsum(np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1)])[-1]
        turn = np.sign(side[:, 0] * .8 + side[:, 1] * .6)
        return near + side * width / 2, gap - width / 2, along + (turn > 0) * (left + width)
    return _blow(line.min(axis=0) - width / 2, line.max(axis=0) + width / 2, edge, puff, creases, cells, seed)


def _box_faces(size: np.ndarray, step: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the surface of a box as grids of about ``step`` metres, with uv in metres on every side."""
    points, faces, uv, count = [], [], [], 0
    cuts = np.maximum(np.ceil(size / step).astype(int), 2)
    for axis in range(3):
        j, k = (axis + 1) % 3, (axis + 2) % 3
        # More cuts near the edges, where the roundness is.
        a, b = (np.sin(np.linspace(-1, 1, cuts[n] + 1) * np.pi / 2) * .35 + np.linspace(-1, 1, cuts[n] + 1) * .65 for n in (j, k))
        g, h = np.meshgrid(a, b)
        for sign in (1, -1):
            p = np.zeros((g.size, 3))
            p[:, axis], p[:, j], p[:, k] = sign, g.ravel(), h.ravel()
            index = np.arange(g.size).reshape(g.shape) + count
            quad = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], axis=-1).reshape(-1, 4)
            triangles = np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
            points.append(p * size / 2)
            faces.append(triangles if sign > 0 else triangles[:, ::-1])
            uv.append(np.stack([g.ravel() * size[j] / 2, h.ravel() * size[k] / 2], axis=1))
            count += g.size
    return np.concatenate(points), np.concatenate(faces), np.concatenate(uv)


def _bumps(p: np.ndarray, length: float, seed: int) -> np.ndarray:
    """Soft unevenness from -1 to 1 with humps of about ``length`` metres."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(p))
    for _ in range(9):
        way = detail.unit(rng.normal(size=3))
        out += np.sin(TAU * (p @ way) / (length * rng.uniform(.7, 1.8)) + rng.uniform(0, TAU))
    return out / 9 ** .5 / 1.6


def cushion(size: Sequence[float], crown: float = .12, edge: float = .28, uneven: float = .02, dents: Sequence[Sequence[float]] = (),
            step: Optional[float] = None, seed: int = 5) -> Shape:
    """A stuffed block: sofa seat, mattress, bench pad, ottoman. ``size`` is width, depth and height in metres.

    ``crown`` is how far the sides swell and ``edge`` how round the edges are, both as a share of the height; an
    upholstered base has .02 and .12. ``dents`` are (x, y, depth, radius) in the top, under what lies on it.
    """
    size = np.asarray(size, float)
    if size.shape != (3,) or size.min() <= 0 or not 0 <= edge <= .5:
        raise ValueError("size needs three values above 0, and edge goes from 0 to 0.5")
    high = float(size.min())
    step = step or max(size.max() / 90, high / 14)
    p, faces, uv = _box_faces(size, step)
    share = p / (size / 2)
    r = max(edge * high, 1e-6)
    core = np.clip(p, -(size / 2 - r), size / 2 - r)
    out = p - core
    length = np.linalg.norm(out, axis=1, keepdims=True)
    # A corner of the box is farther from the core than its middle: bring every point to the same distance.
    p = core + out / np.maximum(length, 1e-12) * r
    swell = crown * high * np.stack([np.sign(share[:, k]) * (np.abs(share[:, k]) > .999)
                                     * ((1 - np.abs(share[:, (k + 1) % 3]) ** 4) * (1 - np.abs(share[:, (k + 2) % 3]) ** 4)) ** .5
                                     for k in range(3)], axis=1)
    p = p + swell
    normal = detail.unit(np.where(length > 1e-9, out, share))
    p = p + normal * (uneven * high * _bumps(p, 1.6 * high, seed))[:, None]
    top = np.clip((share[:, 2] + 1) / 2, 0, 1)
    for x, y, deep, radius in dents:
        p[:, 2] -= deep * top * np.exp(-((p[:, 0] - x) ** 2 + (p[:, 1] - y) ** 2) / radius ** 2)
    return Shape(p, faces, uv)


def _creases(p: np.ndarray, count: int, reach: float, rng: np.random.Generator) -> np.ndarray:
    """A field from sharp straight folds, as in crushed paper. ``p`` has any number of columns."""
    out = np.zeros(len(p))
    for k in range(count):
        way = rng.normal(size=p.shape[1])
        way /= np.linalg.norm(way)
        out += (1 if k % 2 else -1) * rng.uniform(.4, 1) * np.abs(p @ way - rng.uniform(-reach, reach))
    # Many folds add up to one bow that would hide them, so take out whatever is as smooth as that.
    q = p / reach
    pairs = [q[:, i] * q[:, j] for i in range(q.shape[1]) for j in range(i, q.shape[1])]
    smooth = np.stack([np.ones(len(q)), *q.T, *pairs, *(a * b for a in q.T for b in pairs)], axis=1)
    out = out - smooth @ np.linalg.lstsq(smooth, out, rcond=None)[0]
    most = 1.8 * out.std()  # no corner may shoot out as a spike
    return most * np.tanh(out / most)


def _surface_area(p: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = (p[faces[:, k]] for k in range(3))
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


def _sheet(width: float, depth: float, cells: int) -> Tuple[np.ndarray, np.ndarray]:
    nx, ny = (max(int(round(cells * side / max(width, depth))), 4) for side in (width, depth))
    x, y = np.meshgrid(np.linspace(-width / 2, width / 2, nx + 1), np.linspace(-depth / 2, depth / 2, ny + 1))
    index = np.arange(x.size).reshape(x.shape)
    quad = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], axis=-1).reshape(-1, 4)
    return np.stack([x.ravel(), y.ravel()], axis=1), np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])


def crumpled_sheet(width: float, depth: float, squeeze: float = .6, folds: int = 24, cells: int = 90, seed: int = 3) -> Shape:
    """A crushed sheet lying on z = 0: tissue, paper, cloth, wrapper, foil.

    ``squeeze`` is the size it is pushed together to: .95 for a page that was once folded, .5 for a used tissue.
    It keeps its real surface, so the more it is squeezed the higher and sharper it folds.
    """
    if not .3 <= squeeze < 1:
        raise ValueError("squeeze goes from 0.3 to just below 1; use crumpled_ball() for a tight ball")
    flat, faces = _sheet(width, depth, cells)
    rng = np.random.default_rng(seed)
    reach = max(width, depth) / 2
    big, side, small = (_creases(flat, n, reach, rng) for n in (folds, folds, 3 * folds))
    other = _creases(flat, folds, reach, rng)
    fields = np.stack([.5 * side, .5 * other, big + .5 * small], axis=1)

    def crushed(strength: float) -> np.ndarray:
        return np.c_[flat * squeeze, np.zeros(len(flat))] + strength * fields
    low, high = 0.0, 4.0
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if _surface_area(crushed(middle), faces) < width * depth else (low, middle)
    p = crushed(low)
    # It rests on more than one tip: what would lie under the table is pressed flat against it.
    rest = np.quantile(p[:, 2], .18)
    soft = .06 * float(np.ptp(p[:, 2])) + 1e-9
    p[:, 2] = soft * np.logaddexp(0, (p[:, 2] - rest) / soft)
    p[:, 2] -= p[:, 2].min()
    return Shape(p, faces, flat + (width / 2, depth / 2))


def _globe(nu: int, nv: int, lowest: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    tilt = np.pi * (1 - v * (1 - lowest))
    way = np.stack([np.sin(tilt) * np.cos(TAU * u), np.sin(tilt) * np.sin(TAU * u), np.cos(tilt)], axis=-1).reshape(-1, 3)
    index = np.arange(u.size).reshape(u.shape)
    quad = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], axis=-1).reshape(-1, 4)
    way[index[:, -1]] = way[index[:, 0]]  # the seam meets exactly
    return way, np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]), np.stack([u.ravel(), v.ravel()], axis=1)


def crumpled_ball(radii: Sequence[float], sharp: float = .16, folds: int = 60, cells: int = 90, seed: int = 3) -> Shape:
    """A tight ball of paper or foil, resting on z = 0. ``radii`` are half its width, depth and height."""
    way, faces, uv = _globe(cells, cells // 2, 0.0)
    field = _creases(way, folds, .9, np.random.default_rng(seed))
    p = way * np.asarray(radii, float) * (1 + sharp * np.clip(field / field.std(), -2.2, 1.4))[:, None]
    p[:, 2] = np.maximum(p[:, 2], .82 * p[:, 2].min())
    p[:, 2] -= p[:, 2].min()
    return Shape(p, faces, uv * (TAU * max(radii), np.pi * max(radii)))


def crumpled_bag(radii: Sequence[float], mouth: float = .45, folds: int = 22, slack: float = .16, cells: int = 110, seed: int = 3) -> Shape:
    """An open, thin bag with things in it: carrier bag, bin liner, paper bag, sack. The mouth is at the top.

    ``radii`` are half its width, depth and height, ``mouth`` the width of the opening as a share of the bag's.
    ``slack`` is how loosely it hangs: 0.05 when full, 0.25 when nearly empty. Its lowest point is on z = 0.
    """
    if not .1 <= mouth <= .95:
        raise ValueError("mouth goes from 0.1 to 0.95")
    way, faces, uv = _globe(cells, cells // 2, float(np.arcsin(mouth) / np.pi) * .9)
    rng = np.random.default_rng(seed)
    up = uv[:, 1]
    field = _creases(way, folds, .9, rng)
    field = np.clip(field / (2 * field.std()), -1, 1)
    around = TAU * uv[:, 0]
    # Pleats gather toward the mouth, uneven, and close up around the bag.
    pleats = sum(rng.uniform(.5, 1) * np.abs(np.sin(k * around / 2 + rng.uniform(0, TAU))) for k in (6, 10, 14, 22)) / 2.2 - .75
    p = way * np.asarray(radii, float) * (1 + slack * field + slack * 1.1 * pleats * up ** 3)[:, None]
    rim = np.clip((up - .86) / .14, 0, 1)
    p[:, 2] += radii[2] * rim * (.30 + .22 * np.sin(around + rng.uniform(0, TAU)) + .13 * np.sin(3 * around + rng.uniform(0, TAU)))
    p[:, 2] = np.maximum(p[:, 2], .85 * p[:, 2].min())
    p[:, 2] -= p[:, 2].min()
    return Shape(p, faces, uv * (TAU * max(radii), np.pi * max(radii)))
