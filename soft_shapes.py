"""Ready shapes for soft characters and bags, to pass to detail.soft_surface(). Metres; front is -Y, up is +Z.

    skin = SoftMaterial("Skin", "c98f63", "knit", tiles="tiles/doll")
    skin.part("Head", ball((0, 0, .40), (.08, .08, .09)))
    skin.part("Arm_L", limb([(.05, 0, .30), (.10, 0, .26), (.13, -.03, .20)], [.025, .024, .020]))

Every shape is a function fn(u, v) with u around it and v along it. See examples_soft.py for a whole figure.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np

import detail

TAU = 2.0 * np.pi
BEND_ROOM = 1.15  # the tightest bend of a limb, as a multiple of its thickness there
EASE_SPAN = np.hanning(63)[1:-1]  # neighbors of a tight bend that move with it
STRAND_FUZZ = 4.0e5  # loose fibers per square metre of yarn
MAX_STRAND_FUZZ = 40000
Shape = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _frame(axis: Sequence[float]) -> np.ndarray:
    """Return right-handed rows (side, out, axis)."""
    axis = detail.unit(np.asarray(axis, dtype=float))
    side = np.cross([0.0, 1.0, 0.0], axis)
    if np.linalg.norm(side) < 1e-6:
        side = np.array([1.0, 0.0, 0.0])
    side = detail.unit(side)
    return np.stack([side, np.cross(axis, side), axis])


def ball(center: Sequence[float], radii: Sequence[float], boxy: float = 0.0, up: Sequence[float] = (0, 0, 1),
         turn: float = 0.0) -> Shape:
    """An egg shape, or with ``boxy`` toward 1 a cushion and then a box with rounded edges.

    ``radii`` are half the width, depth and height. ``up`` tilts it and
    ``turn`` then turns it around ``up``, in degrees: heads, hands, noses, satchels, boots.
    """
    if not 0.0 <= boxy <= 1.0:
        raise ValueError("boxy goes from 0 (round) to 1 (a box)")
    c, r, frame = np.asarray(center, float), np.asarray(radii, float), _frame(up)
    c_turn, s_turn = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    frame = np.array([[c_turn, s_turn, 0], [-s_turn, c_turn, 0], [0, 0, 1]]) @ frame
    power = 2.0 + 10.0 * boxy ** 2

    def fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        a, h = TAU * u, np.pi * (np.clip(v, 0.001, 0.999) - 0.5)
        way = np.stack((np.cos(h) * np.cos(a), np.cos(h) * np.sin(a), np.sin(h)), -1)
        reach = (np.abs(way) ** power).sum(axis=-1) ** (-1.0 / power)
        return c + (way * reach[..., None] * r) @ frame
    return fn


def _smooth_path(points: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Pass a smooth curve through every row of ``points``; t runs 0..1."""
    p = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    n = len(points) - 1
    x = np.clip(t, 0, 1) * n
    i = np.minimum(x.astype(int), n - 1)
    f = (x - i)[..., None]
    a, b, c, d = p[i], p[i + 1], p[i + 2], p[i + 3]
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)


def _bend_radius(path: np.ndarray) -> np.ndarray:
    step = np.maximum(np.linalg.norm(np.gradient(path, axis=0), axis=1), 1e-12)
    return step / np.maximum(np.linalg.norm(np.gradient(detail.unit(np.gradient(path, axis=0)), axis=0), axis=1), 1e-12)


def _ease_bends(path: np.ndarray, wide: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Widen only the bends that are tighter than the limb is thick, where it would pass through itself.

    Returns the middle line and its thickness, spaced evenly if they changed."""
    if (_bend_radius(path) >= wide).all():
        return path, wide
    along = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    even = np.linspace(0, along[-1], len(path))
    given = path = np.stack([np.interp(even, along, path[:, k]) for k in range(3)], -1)
    wide = np.interp(even, along, wide)
    for _ in range(300):
        tight = _bend_radius(path) < BEND_ROOM * wide
        if not tight.any():
            return path, wide
        pull = np.convolve(tight, EASE_SPAN, "same")[1:-1, None].clip(0, 1) * 0.5
        for _ in range(40):
            path = np.vstack([path[:1], path[1:-1] + pull * ((path[:-2] + path[2:]) / 2 - path[1:-1]), path[-1:]])
    if (_bend_radius(path) < wide).any():
        warnings.warn("limb() bends more tightly than it is thick and will pass through itself: "
                      "use a smaller radius there, or two limbs that meet", stacklevel=3)
        if np.linalg.norm(path - given, axis=1).max() > wide.max():
            return given, wide  # easing did not help enough to be worth leaving the points
    return path, wide


def limb(points: Sequence[Sequence[float]], radii: Sequence[float], depth: float = 1.0, round_ends: bool = True) -> Shape:
    """A bent, tapering tube through ``points`` with a radius at each: arms, legs, bodies, sleeves, tails.

    A bend tighter than the limb is thick is widened, so the middle line may then pass a little inside a point.
    ``depth`` below 1 flattens it from front to back. Round ends reach one radius beyond the first and last
    point, so start a leg that far above the floor. ``round_ends=False`` leaves both ends open, as for a sleeve.
    """
    p, r = np.asarray(points, float), np.asarray(radii, float)
    if len(p) < 2 or len(p) != len(r):
        raise ValueError("limb() needs at least two points and one radius for each")
    t = np.linspace(0, 1, 240)
    wide = np.interp(t, np.linspace(0, 1, len(r)), r)
    path, wide = _ease_bends(_smooth_path(p, t), wide)
    along = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    way = detail.unit(np.gradient(path, axis=0))
    side = np.zeros_like(path)
    side[0] = _frame(way[0])[0]
    for k in range(1, len(path)):  # carry the frame along, so the limb does not twist
        s = side[k - 1] - way[k] * (side[k - 1] @ way[k])
        side[k] = detail.unit(s)
    out = np.cross(way, side)
    first, last = (r[0] * np.pi / 2, r[-1] * np.pi / 2) if round_ends else (0.0, 0.0)
    total = first + along[-1] + last

    def fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s = np.clip(v, 0.001, 0.999) * total if round_ends else v * total
        body = np.clip(s - first, 0.0, along[-1])
        before, after = np.maximum(first - s, 0.0), np.maximum(s - first - along[-1], 0.0)
        bend = before / max(r[0], 1e-9) + after / max(r[-1], 1e-9)

        def at(values: np.ndarray) -> np.ndarray:
            return np.stack([np.interp(body, along, values[:, k]) for k in range(3)], -1)
        radius = np.interp(body, along, wide) * np.cos(bend)
        push = np.where(after > 0, r[-1], -r[0]) * np.sin(bend)
        a = TAU * u
        return (at(path) + at(way) * push[..., None] + at(side) * (radius * np.cos(a))[..., None]
                + at(out) * (radius * np.sin(a) * depth)[..., None])
    fn.path = path  # the smooth middle line, for a strap or seam that follows it
    return fn


def ring(center: Sequence[float], axis: Sequence[float], radius: float, thickness: float,
         depth: float = 1.0) -> Shape:
    """A rolled ring: cuffs, collars, hems, hat rims, boot tops. ``thickness`` is the radius of the roll.

    ``depth`` below 1 flattens it from front to back, to fit a limb() of the same depth.
    """
    c, frame = np.asarray(center, float), _frame(axis)

    def fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        a, b = TAU * u, TAU * v
        reach = radius + thickness * np.cos(b)
        return c + np.stack((reach * np.cos(a), depth * reach * np.sin(a), thickness * np.sin(b)), -1) @ frame
    return fn


class SoftMaterial:
    """One soft material for several parts, with loose fibers to match.

    ``tiles`` is the folder made by ``soft_tiles.py tiles KIND``; without it parts have no fiber-level maps.
    ``mat`` is the material of the parts and ``plain`` the same color for locks, yarn and cords.
    """

    def __init__(self, name: str, color: str, kind: str, tiles: Optional[Any] = None, seed: int = 1803, **kwargs: Any) -> None:
        look = {"rough": 0.92, **kwargs}
        self.kind, self._seed = kind, seed
        self.mat = detail.material(name, color, f"{tiles}/{kind}" if tiles else None, vertex_color=True, **look)
        self.plain = detail.material(f"{name}_Plain", color, vertex_color=True, **look)
        self.fuzz = detail.material(f"{name}_Fuzz", color, vertex_color=True, **{**look, "rough": 0.95})

    def part(self, name: str, shape: Shape, **kwargs: Any) -> Any:
        """Build one part and return its object. Takes the options of detail.soft_surface()."""
        self._seed += 1
        return detail.soft_surface(name, shape, self.mat, self.kind, fiber_mat=self.fuzz, seed=self._seed, **kwargs)[0]

    def strands(self, name: str, patches: Sequence[Any], fuzz: float = 1.0, vary: float = 0.22) -> Any:
        """Build hair or yarn from the patches of soft_details.lock(), curls() or detail.yarn(), and return its object.

        Grooves and gaps come out darker, every strand differs a little (``vary``) and loose fibers grow on it.
        Bare tubes of one color read as plastic or clay. ``fuzz`` is more or less loose fiber; 0 leaves it out.
        """
        self._seed += 1
        rng = np.random.default_rng(self._seed)
        points, faces, uv = detail.merge_patches(patches)
        shade = detail.wear_colors(points, faces, seed=self._seed, cavity=0.6, mottle=0.08)
        each = np.repeat(1.0 - vary * rng.random(len(patches)), [len(p[0]) for p in patches])
        shade = np.concatenate([shade[:, :3] * each[:, None], np.ones((len(points), 1))], axis=1)
        obj = detail.mesh(name, points, faces, self.plain, uv, vcol=shade)
        if fuzz > 0:
            corners = points[faces[:, :3]]
            area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum()
            width = np.median([np.ptp(p[0], axis=0).max() for p in patches])
            count = int(min(area * STRAND_FUZZ * fuzz, MAX_STRAND_FUZZ))
            detail.fibers(obj, self.fuzz, count, length=min(0.0035, 0.12 * width), width=0.00012, seed=self._seed)
        return obj
