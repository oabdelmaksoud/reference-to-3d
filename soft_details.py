"""Hanging cloth, boots, straps, hair and water drops for soft characters. Metres; front is -Y, up is +Z.

    cape.part("Cape", drape(shoulder_line, hem_line, folds=9, depth=.012))
    boots.part("Boot_L", boot((.05, 0, 0), length=.12, width=.07, height=.08))
    leather.part("Belt", strap(coat_shape, waist_points, width=.026, thickness=.004, closed=True))
    grey.strands("Moustache_L", lock(guide, width=.02, strands=14))

drape(), boot(), sole(), cover() and strap() return a shape for SoftMaterial.part(). lock() and curls() return
patches of yarn for SoftMaterial.strands(). drops() returns patches for detail.combine().
"""
from __future__ import annotations

from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

import detail
from soft_shapes import TAU, Shape, _smooth_path

Patch = Tuple[np.ndarray, np.ndarray, np.ndarray]
Shapes = Union[Shape, Sequence[Shape]]
SAMPLES = 161  # points each way when a shape is searched for its nearest spot
COVER_GRID = 97  # points each way at which a cover is tested against what lies beneath
GOLDEN_TURN = np.pi * (1 + 5 ** 0.5)


def _curve(points: Any) -> Tuple[Callable[[np.ndarray], np.ndarray], bool]:
    """Return a smooth curve c(t) through ``points`` and whether it is a loop (first point = last point)."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
        raise ValueError("a line needs at least two (x, y, z) points")
    loop = len(p) > 3 and np.allclose(p[0], p[-1])
    if not loop:
        return lambda t: _smooth_path(p, t), False
    n = len(p) - 1
    around = np.vstack([p[-2], p, p[1]])  # one more point at each end keeps the loop smooth where it closes
    return lambda t: _smooth_path(around, (1 + n * (np.asarray(t) % 1.0)) / (n + 2)), True


def _waves(rng: np.random.Generator, count: int, first: int = 1) -> Callable[[np.ndarray], np.ndarray]:
    """Return a random line about -1..1 that repeats after 1, so a loop has no step where it closes."""
    size, phase = rng.normal(0, 1, count) / np.sqrt(np.arange(1, count + 1)), rng.uniform(0, TAU, count)
    size = size / max(np.abs(size).sum() * 0.6, 1e-9)
    turns = np.arange(first, first + count)
    return lambda t: sum(s * np.sin(TAU * k * np.asarray(t) + f) for s, k, f in zip(size, turns, phase))


def drape(top: Any, hem: Any, folds: int = 7, depth: float = 0.01, ragged: float = 0.0, thickness: float = 0.002,
          bulge: float = 0.0, seed: int = 1803) -> Shape:
    """Cloth or leather hanging from the line ``top`` to the line ``hem``: capes, coat tails, skirts, flags, aprons.

    Both lines run the same way round and take any number of points; repeat the first point at the end for
    a closed skirt. The folds start below ``top``, differ from each other and deepen to ``depth`` at the hem,
    round outside and sharp inside. ``ragged`` moves the hem up and down unevenly, ``bulge`` pushes the middle
    outward. The cloth has a real ``thickness`` and an inside, so its material need not be double sided.
    """
    if folds < 1 or min(depth, ragged, thickness) < 0:
        raise ValueError("drape() needs at least one fold, and depth, ragged and thickness of zero or more")
    (line_top, loop_top), (line_hem, loop_hem) = _curve(top), _curve(hem)
    if loop_top != loop_hem:
        raise ValueError("the top and the hem must both be closed loops, or both open lines")
    rng = np.random.default_rng(seed)
    shift, height, start, tatter = _waves(rng, 3), _waves(rng, 5), _waves(rng, 4), _waves(rng, 14, first=2)
    t = np.linspace(0, 1, 96)
    middle = np.concatenate([line_top(t), line_hem(t)]).mean(axis=0)
    across = np.cross(np.gradient((line_top(t) + line_hem(t)) / 2, axis=0), line_hem(t) - line_top(t))
    backward = (across * ((line_top(t) + line_hem(t)) / 2 - middle)).sum() < 0

    def flat(u: np.ndarray, w: np.ndarray) -> np.ndarray:
        a, b = line_top(u), line_hem(u)
        return a + (b - a) * w[..., None]

    def fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        u = 1.0 - u if backward else u
        w = np.clip(np.where(v < 0.5, v / 0.48, (1.0 - v) / 0.48), 0.0, 1.0)  # down the outside, up the inside
        turn = np.pi * np.clip((v - 0.48) / 0.04, 0.0, 1.0)  # around the hem
        step = 1e-3
        along = line_top(u + step) * (1 - w[..., None]) + line_hem(u + step) * w[..., None]
        before = line_top(u - step) * (1 - w[..., None]) + line_hem(u - step) * w[..., None]
        down = detail.unit(line_hem(u) - line_top(u))
        out = detail.unit(np.cross(along - before, down)) * (-1.0 if backward else 1.0)
        crease = np.sqrt(np.sin(np.pi * folds * u + 1.4 * shift(u)) ** 2 + 0.015) - 0.64
        begins = 0.12 + 0.16 * (1 + start(u))
        grows = np.clip((w - begins) / (1 - begins), 0, 1) ** 1.15
        push = (2.0 * depth * crease * (1 + 0.45 * height(u)) * grows + bulge * np.sin(np.pi * w)
                + 0.5 * thickness * np.cos(turn))
        drop = ragged * tatter(u) * w ** 3 + 0.5 * thickness * np.sin(turn)
        return flat(u, w) + out * push[..., None] + down * drop[..., None]
    return fn


def _sole_line(turn: np.ndarray, length: float, width: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return x and y of a foot's outline, ankle at 0, toe toward -Y: round toe and heel, narrower in the middle."""
    y = np.sign(np.sin(turn)) * np.abs(np.sin(turn)) ** 0.85
    waist = 1.0 - 0.13 * np.exp(-((y - 0.25) / 0.35) ** 2) - 0.10 * np.clip(y, 0, 1)
    x = np.sign(np.cos(turn)) * np.abs(np.cos(turn)) ** 0.75 * waist
    return x * width / 2, y * length / 2 - length * 0.17


def boot(ankle: Sequence[float], length: float, width: float, height: float, toe: float = 0.46, shaft: float = 0.72,
         wrinkles: float = 0.02, turn: float = 0.0, seed: int = 1803) -> Shape:
    """A boot or shoe upper with a domed toe, an ankle and a shaft. ``ankle`` is under the leg, on the sole.

    ``height`` runs from the sole to the open top, ``toe`` is the height of the toe cap and ``shaft`` the width
    of the leg opening as shares of ``height`` and ``width``. ``wrinkles`` creases the ankle. ``turn`` points the
    toe outward in degrees, toward +X. Put sole() under it, and strap() with rivets around it.
    """
    if min(length, width, height) <= 0 or not 0.1 <= toe <= 0.9:
        raise ValueError("boot() needs positive sizes, and toe between 0.1 and 0.9")
    rng = np.random.default_rng(seed)
    crumple = _waves(rng, 5)
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    base = np.asarray(ankle, dtype=float)

    def fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        a, h = TAU * u, np.clip(v / 0.94, 0, 1)
        foot = np.sqrt(np.clip(1 - (h / toe) ** 2.4, 0, 1))  # 1 on the sole, 0 where the toe cap ends
        foot = foot * foot * (3 - 2 * foot) * 0.35 + foot * 0.65
        x0, y0 = _sole_line(a, length, width)
        half = width * shaft / 2 * (1 + 0.10 * np.clip((h - 0.8) / 0.2, 0, 1))
        x1, y1 = half * np.cos(a), half * 1.06 * np.sin(a)
        belly = 1 + 0.05 * np.sin(np.pi * np.clip(h / toe, 0, 1))
        fold = 1 + wrinkles * np.exp(-((h - toe - 0.12) / 0.2) ** 2) * (
            2.2 * np.sin(TAU * 4.2 * h + 1.6 * crumple(u)) + crumple(u + 0.3))
        inner = 1 - 0.10 * np.clip((v - 0.94) / 0.06, 0, 1)  # the top edge turns in, so it looks thick
        x = (x1 + (x0 * belly - x1) * foot) * fold * inner
        y = (y1 + (y0 - y1) * foot) * fold * inner
        z = height * h - height * 0.05 * np.clip((v - 0.94) / 0.06, 0, 1)
        return base + np.stack((x * c - y * s, x * s + y * c, z), -1)
    return fn


def sole(ankle: Sequence[float], length: float, width: float, thickness: float, lugs: int = 0, turn: float = 0.0,
         margin: float = 0.06) -> Shape:
    """The sole for a boot() of the same size, reaching ``thickness`` below ``ankle``. ``lugs`` cuts that many treads."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    base = np.asarray(ankle, dtype=float)

    def fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        a = TAU * u
        reach = np.clip(np.minimum(v, 1 - v) / 0.25, 0, 1)  # flat below, a straight side, flat above
        x, y = _sole_line(a, length * (1 + margin), width * (1 + 1.6 * margin))
        side = np.clip((v - 0.25) / 0.5, 0, 1)
        tread = 0.0
        if lugs:
            cut = np.clip(4 * np.sin(lugs * a), -1, 1) * 0.5 + 0.5
            tread = 0.05 * cut * np.clip(1 - side / 0.55, 0, 1) * (reach > 0.6)
        shrink = reach * (1 - tread)
        return base + np.stack((shrink * (x * c - y * s), shrink * (x * s + y * c), (side - 1) * thickness), -1)
    return fn


class Spot(NamedTuple):
    """A place on a shape and the direction pointing out of it there."""
    point: np.ndarray
    normal: np.ndarray


def _samples(shape: Shape) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return points on a shape, their outward directions and how far apart the points are at most."""
    line = np.linspace(0, 1, SAMPLES)
    p = np.asarray(shape(*np.meshgrid(line, line)), dtype=float)
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    if detail._faces_inward(p):
        n = -n
    apart = max(float(np.percentile(np.linalg.norm(np.diff(p, axis=k), axis=2), 99)) for k in (0, 1))
    p, n = p.reshape(-1, 3), n.reshape(-1, 3)
    size = np.linalg.norm(n, axis=1)
    good = size > 1e-6 * size.max()  # leaves out the poles, where the direction is not defined
    return p[good], n[good] / size[good, None], apart


def _nearest(samples: Sequence[Tuple[np.ndarray, np.ndarray, float]], points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return the spot on the outermost of several sampled shapes for each point."""
    best_p, best_n = np.zeros_like(points), np.zeros_like(points)
    height = np.full(len(points), np.inf)
    for p, n, apart in samples:
        ids = np.concatenate([((part[:, None] - p[None]) ** 2).sum(axis=-1).argmin(axis=1)
                              for part in np.array_split(points, max(1, len(points) // 128))])
        above = ((points - p[ids]) * n[ids]).sum(axis=1)
        gap = np.linalg.norm(points - p[ids], axis=1)
        # Beside the open end of a shape the nearest sample is not under the point, so the shape does not count there.
        beside = np.sqrt(np.maximum(gap ** 2 - above ** 2, 0))
        rank = np.where(beside <= apart + 0.3 * np.abs(above), above, 1e3 + gap)
        better = rank < height
        height[better], best_n[better] = rank[better], n[ids][better]
        best_p[better] = np.where(rank < 1e3, (points - above[:, None] * n[ids]).T, p[ids].T).T[better]
    return best_p, best_n


def _as_list(shapes: Shapes) -> List[Shape]:
    return [shapes] if callable(shapes) else list(shapes)


def snap(shapes: Shapes, point: Sequence[float]) -> Spot:
    """Return the spot on a shape nearest to ``point``, to seat a button, rivet, eye or badge on it:

        spot = snap(coat, (.02, -.09, .20)); detail.lathe("Button", spot.point, spot.normal, profile, brass)
    """
    p, n = _nearest([_samples(s) for s in _as_list(shapes)], np.asarray(point, dtype=float)[None])
    return Spot(p[0], n[0])


def cover(shapes: Shapes, shape: Shape, clearance: float = 0.002) -> Shape:
    """Return ``shape`` pushed outward wherever it would come nearer than ``clearance`` to the ``shapes`` beneath.

    For whatever is put over something complete: a coat over a body, a glove over a hand, a lid over a rim. The
    thing beneath keeps its own closed surface, so the cover can be taken off or changed.

        coat.part("Coat", cover([torso, legs], limb(...), clearance=.004))
    """
    if clearance < 0:
        raise ValueError("clearance must be zero or more")
    samples = [_samples(s) for s in _as_list(shapes)]
    line = np.linspace(0, 1, COVER_GRID)
    grid = np.asarray(shape(*np.meshgrid(line, line)), dtype=float)
    spots, normals = _nearest(samples, grid.reshape(-1, 3))
    height = ((grid.reshape(-1, 3) - spots) * normals).sum(axis=1)
    near = np.linalg.norm(grid.reshape(-1, 3) - spots, axis=1) <= np.abs(height) * 1.05 + clearance
    lift = np.where(near, np.maximum(clearance - height, 0), 0)[:, None] * normals
    lift = lift.reshape(COVER_GRID, COVER_GRID, 3)

    def fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        x, y = (np.clip(np.asarray(w, dtype=float), 0, 1) * (COVER_GRID - 1) for w in (u, v))
        i, j = (np.minimum(w.astype(int), COVER_GRID - 2) for w in (x, y))
        a, b = (x - i)[..., None], (y - j)[..., None]
        push = ((1 - b) * ((1 - a) * lift[j, i] + a * lift[j, i + 1])
                + b * ((1 - a) * lift[j + 1, i] + a * lift[j + 1, i + 1]))
        return np.asarray(shape(u, v), dtype=float) + push
    return fn


def strap(shapes: Shapes, points: Any, width: float, thickness: float, closed: bool = False) -> Shape:
    """A flat band that lies on one or more shapes along ``points``: belts, bag straps, boot straps, hat bands.

    The points need only be near the surface, a little outside it. ``shapes`` are what it lies on, such as
    ``[coat, sleeve]``; where they overlap it lies on the outer one. ``closed`` joins the end to the start.
    """
    if min(width, thickness) <= 0:
        raise ValueError("strap() needs a width and a thickness above zero")
    line = np.asarray(points, dtype=float)
    if closed and not np.allclose(line[0], line[-1]):
        line = np.vstack([line, line[:1]])
    curve, loop = _curve(line)
    samples = [_samples(s) for s in _as_list(shapes)]
    t = np.linspace(0, 1, 193)
    path, normal = _nearest(samples, curve(t))

    def ease(values: np.ndarray) -> np.ndarray:
        kernel = np.hanning(9)[1:-1] / np.hanning(9).sum()
        ends = np.vstack([values[-4:-1], values, values[1:4]]) if loop else np.pad(values, ((3, 3), (0, 0)), "edge")
        return np.stack([np.convolve(ends[:, k], kernel, "valid") for k in range(3)], -1)
    path, normal = ease(path), detail.unit(ease(normal))
    ends = np.vstack([path[-2], path, path[1]]) if loop else path
    way = np.gradient(ends, axis=0)[1:-1] if loop else np.gradient(path, axis=0)
    side = detail.unit(np.cross(normal, way))
    lanes = np.linspace(-0.5, 0.5, 7)
    spots, ups = _nearest(samples, (path[:, None] + side[:, None] * (lanes * width)[None, :, None]).reshape(-1, 3))
    spots, ups = spots.reshape(len(t), 7, 3), ups.reshape(len(t), 7, 3)
    spots = np.stack([ease(spots[:, k]) for k in range(7)], 1)
    ups = np.stack([detail.unit(ease(ups[:, k])) for k in range(7)], 1)

    def on(grid: np.ndarray, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        i, j = np.clip(v, 0, 1) * (len(t) - 1), (np.clip(x, -0.5, 0.5) + 0.5) * 6
        i0, j0 = np.minimum(i.astype(int), len(t) - 2), np.minimum(j.astype(int), 5)
        f, g = (i - i0)[..., None], (j - j0)[..., None]
        return ((grid[i0, j0] * (1 - g) + grid[i0, j0 + 1] * g) * (1 - f)
                + (grid[i0 + 1, j0] * (1 - g) + grid[i0 + 1, j0 + 1] * g) * f)

    def fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        a = TAU * u
        x = 0.5 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.35
        h = 0.5 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.6
        close = np.ones_like(v) if loop else np.clip(np.minimum(v, 1 - v) / 0.012, 0, 1) ** 0.5
        return on(spots, x * close, v) + detail.unit(on(ups, x * close, v)) * (thickness * (0.38 + h * close))[..., None]
    fn.path = path  # the middle line, for running_stitch() or rivets along it
    return fn


def lock(guide: Any, width: float, strands: int = 12, depth: float = 0.7, twist: float = 0.6, tips: float = 0.25,
         loose: float = 0.25, plies: int = 2, seed: int = 1803) -> List[Patch]:
    """A lock of separate yarn strands along ``guide``: a moustache half, an eyebrow, a beard, a fringe, a tassel.

    ``width`` is its widest part, ``depth`` its thickness as a share of that. It starts at the first point,
    swells and narrows to ``tips`` of its width at the last. ``twist`` turns the bundle, ``loose`` lets
    single strands wander and end early. For a moustache use one lock for each half, from the nose out.
    """
    if strands < 2 or width <= 0:
        raise ValueError("lock() needs at least two strands and a width above zero")
    rng = np.random.default_rng(seed)
    curve, _ = _curve(guide)
    fine = np.linspace(0, 1, 200)
    along = np.r_[0, np.linalg.norm(np.diff(curve(fine), axis=0), axis=1).cumsum()]
    length = along[-1]
    way = detail.unit(np.gradient(curve(fine), axis=0))
    side = np.zeros_like(way)
    side[0] = detail.unit(np.cross(way[0], np.eye(3)[np.argmin(np.abs(way[0]))]))
    for k in range(1, len(way)):
        side[k] = detail.unit(side[k - 1] - way[k] * (side[k - 1] @ way[k]))
    out = np.cross(way, side)
    k = np.arange(strands) + 0.5
    reach, turn = np.sqrt(k / strands), GOLDEN_TURN * k
    thick = 0.62 * width / np.sqrt(strands)  # strands that touch without melting into one another
    patches = []
    for r, a in zip(reach, turn):
        first, last = rng.uniform(0, 0.04), 1 - rng.uniform(0, 0.22) * loose * 2 * r
        t = np.linspace(first, last, max(24, int(length / max(thick, 1e-6) * 2.5)))
        s = t * length
        at = [np.stack([np.interp(s, along, m[:, j]) for j in range(3)], -1) for m in (curve(fine), side, out)]
        full = np.interp(t, [0, 0.12, 0.45, 1], [0.55, 0.85, 1.0, tips])
        wander = loose * 0.35 * np.sin(TAU * (rng.uniform(1.0, 2.2) * t + rng.random())) * t
        angle = a + TAU * twist * t + wander
        off = 0.5 * width * full * (r * 0.82 + 0.15 * wander)
        path = at[0] + at[1] * (off * np.cos(angle))[:, None] + at[2] * (off * depth * np.sin(angle))[:, None]
        ends = np.clip(np.minimum((t - first) / 0.03, (last - t) / 0.10), 0.12, 1) ** 0.6
        radius = 0.5 * thick * rng.uniform(0.85, 1.15) * (0.45 + 0.55 * full) * ends
        patches.append(detail.yarn(path, radius, plies=plies, turns=max(2.0, length / (6.5 * thick)), sides=10))
    return patches


def curls(center: Sequence[float], radii: Sequence[float], count: int, size: float,
          keep: Optional[Callable[[np.ndarray], np.ndarray]] = None, turns: float = 1.6, seed: int = 1803) -> List[Patch]:
    """Ringlets of plied yarn spread evenly over an egg-shaped head: curly hair, a beard, a sheep.

    ``radii`` are the head's, ``size`` is the width of one curl. ``keep`` gets the direction of every curl from
    the center, one unit vector a row, and returns True where hair grows: ``lambda d: (d[:, 1] > -.3) & (d[:, 2] > -.5)``
    leaves the face and neck free.
    """
    if count < 1 or size <= 0:
        raise ValueError("curls() needs at least one curl and a size above zero")
    rng = np.random.default_rng(seed)
    k = np.arange(count) + 0.5
    height, around = 1 - 2 * k / count, GOLDEN_TURN * k
    ways = np.stack([np.sqrt(1 - height ** 2) * np.cos(around), np.sqrt(1 - height ** 2) * np.sin(around), height], 1)
    if keep is not None:
        ways = ways[np.asarray(keep(ways), dtype=bool)]
    if not len(ways):
        raise ValueError("curls(): keep left no hair")
    c, r = np.asarray(center, dtype=float), np.asarray(radii, dtype=float)
    patches = []
    for way in ways:
        normal = detail.unit(way / r)
        side = detail.unit(np.cross(normal, rng.normal(size=3)))
        other = np.cross(normal, side)
        big = 0.5 * size * rng.uniform(0.75, 1.3)
        lean = rng.uniform(-0.5, 0.5, 2)  # curls that all lie flat read as rings laid on the head
        axis = detail.unit(normal + lean[0] * side + lean[1] * other)
        side = detail.unit(np.cross(other, axis))
        other = np.cross(axis, side)
        t = np.linspace(0, 1, 44)
        a = TAU * turns * rng.uniform(0.8, 1.2) * t * rng.choice([-1, 1])
        spread = big * (1 - 0.7 * t)
        path = (c + way * r + np.outer(spread * np.cos(a), side) + np.outer(spread * np.sin(a) * 0.9, other)
                + np.outer(big * 1.5 * t, axis))
        thick = big * 0.36 * np.clip(np.minimum(t, 1 - t) / 0.1, 0.2, 1) ** 0.5
        patches.append(detail.yarn(path, thick, plies=2, turns=7.0, sides=12))
    return patches


def drops(shape: Shape, count: int, size: float, flow: Sequence[float] = (0, 0, -1), seed: int = 1803) -> List[Patch]:
    """Beads and short runs of water on a shape. Combine them with ``material(..., transmission=1, rough=.02)``."""
    rng = np.random.default_rng(seed)
    line = np.linspace(0, 1, SAMPLES)
    grid = np.asarray(shape(*np.meshgrid(line, line)), dtype=float)
    ways = np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0))
    if detail._faces_inward(grid):
        ways = -ways
    p, share = grid.reshape(-1, 3), np.linalg.norm(ways, axis=2).ravel()  # by area, or they would crowd at the poles
    n = ways.reshape(-1, 3) / np.maximum(share, 1e-12)[:, None]
    down = np.asarray(flow, dtype=float)
    patches = []
    for i in rng.choice(len(p), count, p=share / share.sum()):
        along = down - n[i] * (down @ n[i])
        along = detail.unit(along if np.linalg.norm(along) > 0.05 else np.cross(n[i], [1.0, 0.0, 0.0]))
        big = size * (0.35 + 0.65 * rng.random() ** 2)
        run = 1.0 + (rng.uniform(1.0, 3.0) if rng.random() < 0.3 else rng.uniform(0, 0.4))
        q, f, uv = detail._sphere_patch((0, 0, 0), big / 2, 14, 9)
        frame = np.stack([np.cross(along, n[i]), along * run, n[i] * 0.45])
        q = q @ frame
        # A run is wide at its lower end and thin above it.
        far = (q @ along) / (big * run)
        q = q - np.outer((q @ frame[0]) * np.clip(0.5 - far, 0, 1) * 0.6 * (run > 1.5), frame[0])
        patches.append((p[i] + q, f, uv))
    return patches
