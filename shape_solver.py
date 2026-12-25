"""Move, turn, stretch and gently bend the parts of a model until its outlines match those in pictures. NumPy only.

Coordinates are a box of size 1 around the middle of the model: x to its left, y to its back, z up. A picture is a
square FIELD wide; right and down count up. shape_fit.py is the tool to use.
"""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from mask_tools import distance_to, shrink

FIELD = 1.3        # width of a picture, in sizes of the model
PIXELS = 256
FORGIVE = 0.04     # beyond this distance a point pulls less and less, so that one wrong part cannot bend the rest
TOUCH = 0.015      # points of two parts nearer than this belong together and stay so
COUNT = 12000      # points of the model that the calculation follows
GRIDS = ((5, 5, 7), (8, 8, 13))  # control points of the bending, coarse and fine
ROUNDS = (100, 130, 130)         # steps with parts only, then with coarse and with fine bending
NEAREST = 0.05     # a point this close to the camera is held there


class View(NamedTuple):
    """A camera around the model: degrees, and its distance in sizes of the model (0: no perspective)."""
    azimuth: float
    elevation: float = 0.0
    roll: float = 0.0
    distance: float = 0.0


def nearest(have: np.ndarray, want: np.ndarray, rows: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Return for every point of ``want`` the distance to the nearest point of ``have`` and its index."""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        cKDTree = None
    if cKDTree is not None:
        return cKDTree(have).query(want)
    a, b = np.asarray(want, np.float32), np.asarray(have, np.float32)
    square, index = (b ** 2).sum(axis=1), np.empty(len(a), int)
    for k in range(0, len(a), rows):
        index[k:k + rows] = (square - 2 * a[k:k + rows] @ b.T).argmin(axis=1)
    return np.linalg.norm(np.asarray(want, float) - np.asarray(have, float)[index], axis=1), index


# --- Pieces of the model of motion ------------------------------------------------------------------------------------

def _spline(x: np.ndarray, count: int, slope: bool = False) -> np.ndarray:
    """Return the weight of each of ``count`` control points at places x from 0 to 1 (cubic B-spline), or its slope."""
    signed = x[:, None] * (count - 3) + 1 - np.arange(count, dtype=x.dtype)
    d = np.abs(signed)
    if slope:
        out = np.where(d < 1, -2 * d + 1.5 * d ** 2, np.where(d < 2, -0.5 * (2 - d) ** 2, 0))
        return (out * np.sign(signed) * (count - 3)).astype(x.dtype)
    return np.where(d < 1, 2 / 3 - d ** 2 + d ** 3 / 2, np.where(d < 2, (2 - d) ** 3 / 6, 0)).astype(x.dtype)


def turn_matrices(w: np.ndarray) -> np.ndarray:
    """Return the rotation for each turn vector (axis times angle in radians)."""
    angle = np.sqrt((w ** 2).sum(axis=1) + 1e-12)
    k = _cross_matrices(w / angle[:, None])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1 - c) * k @ k


def _cross_matrices(v: np.ndarray) -> np.ndarray:
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1], out[:, 0, 2], out[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    return out - out.transpose(0, 2, 1)


def _turn_slopes(w: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Return how each rotation changes with the three numbers of its turn vector: [part, number, 3, 3]."""
    square = (w ** 2).sum(axis=1)
    cross, unit = _cross_matrices(w), np.eye(3)
    out = np.empty((len(w), 3, 3, 3))
    for i in range(3):
        side = _cross_matrices(np.cross(w, (unit - turn)[:, :, i]))
        exact = (w[:, i, None, None] * cross + side) @ turn / np.maximum(square, 1e-12)[:, None, None]
        small = _cross_matrices(np.tile(unit[i], (len(w), 1)))
        out[:, i] = np.where(square[:, None, None] > 1e-10, exact, small)
    return out


def camera_axes(azimuth: float, elevation: float, roll: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return the directions (toward the camera, right, up), and how they change with each angle in radians."""
    (sa, sb, sr), (ca, cb, cr) = (f((azimuth, elevation, roll)) for f in (np.sin, np.cos))
    out, right, up = np.array([sa * cb, -ca * cb, sb]), np.array([ca, sa, 0.0]), np.array([-sb * sa, sb * ca, cb])
    by_a = np.array([ca * cb, sa * cb, 0.0]), np.array([-sa, ca, 0.0]), np.array([-sb * ca, -sb * sa, 0.0])
    by_e = np.array([-sa * sb, ca * sb, cb]), np.zeros(3), np.array([-cb * sa, cb * ca, -sb])

    def rolled(o, r, u):
        return np.array([o, cr * r + sr * u, -sr * r + cr * u])
    now = rolled(out, right, up)
    return now, np.array([rolled(*by_a), rolled(*by_e), [np.zeros(3), now[2], -now[1]]])


def _pull(square: np.ndarray, reach: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return a cost that levels off beyond ``reach``, and its slope by the squared distance."""
    f = 1 / (1 + square / reach ** 2)
    return square * f, f * f


# --- What the pictures ask for ----------------------------------------------------------------------------------------

def signed_distance(mask: np.ndarray) -> np.ndarray:
    """Return the distance to the figure's edge in sizes of the model: above 0 outside, below 0 inside."""
    return ((distance_to(mask) - distance_to(~mask)) * FIELD / len(mask)).astype(np.float32)


def _spots(mask: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    j, i = np.nonzero(mask)
    pick = rng.choice(len(j), min(count, len(j)), replace=False)
    return np.stack([(i[pick] + 0.5) / mask.shape[1] - 0.5, (j[pick] + 0.5) / mask.shape[0] - 0.5], axis=1) * FIELD


class Solver:
    """Fits points of a model, each with the number of its part, to outlines (square masks, one per view)."""

    def __init__(self, points: np.ndarray, part: np.ndarray, views: Sequence[View], outlines: Sequence[np.ndarray],
                 bend: bool = True, move: bool = True, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.names = np.unique(part)
        number = np.searchsorted(self.names, part)
        m, v = len(self.names), len(views)
        # Every part gets enough points to be felt, however small it is.
        pick = rng.choice(len(points), min(COUNT, len(points)), replace=False)
        self.p, self.k = points[pick].astype(np.float32), number[pick]
        total = np.bincount(number, minlength=m)
        self.center = np.stack([np.bincount(number, points[:, a], m) / total for a in range(3)], axis=1).astype(np.float32)
        self.low, self.high = points.min(axis=0) - 0.02, points.max(axis=0) + 0.02
        self.move, self.grids = move, GRIDS if bend else ()
        self.views = np.array([[w.azimuth, w.elevation, w.roll] for w in views], float)
        self.distance = np.array([w.distance for w in views], float)
        self.x: Dict[str, np.ndarray] = dict(shift=np.zeros((m, 3)), turn=np.zeros((m, 3)), stretch=np.zeros((m, 3)),
                                             angles=np.zeros((v, 3)), place=np.zeros((v, 3)), nearness=np.zeros(1))
        for i, g in enumerate(self.grids):
            self.x[f"bend{i}"] = np.zeros((int(np.prod(g)), 3))
        self.weights = [self._lattice(self.p, g) for g in self.grids]
        self.pairs = self._touching(rng) if move and m > 1 else np.zeros((0, 2), int)
        self.field = np.stack([signed_distance(o) for o in outlines])
        wanted = [np.concatenate([_spots(o & ~shrink(o), 400, rng), _spots(o, 250, rng)]) for o in outlines]
        self.want = np.stack([w[np.arange(650) % len(w)] for w in wanted]).astype(np.float32)
        self.level = 0
        self._near: Optional[np.ndarray] = None

    def _lattice(self, p: np.ndarray, grid: Sequence[int]) -> np.ndarray:
        out = None
        for a, count in enumerate(grid):
            w = _spline(((p[:, a] - self.low[a]) / (self.high[a] - self.low[a])).astype(np.float32), count)
            out = w if out is None else (out[:, :, None] * w[:, None, :]).reshape(len(p), -1)
        return out

    def _touching(self, rng: np.random.Generator) -> np.ndarray:
        found = []
        for v in range(len(self.names)):
            own, others = np.nonzero(self.k == v)[0], np.nonzero(self.k != v)[0]
            if len(own) and len(others):
                far, at = nearest(self.p[others], self.p[own])
                found.append(np.stack([own[far < TOUCH], others[at[far < TOUCH]]], axis=1))
        pairs = np.concatenate(found) if found else np.zeros((0, 2), int)
        return pairs if len(pairs) <= 6000 else pairs[rng.choice(len(pairs), 6000, replace=False)]

    # The loss and its slopes, written out by hand; the tests compare them with small steps.

    def loss(self, level: int, renew: bool = True) -> Tuple[float, Dict[str, np.ndarray]]:
        x, p, k = self.x, self.p, self.k
        slope = {name: np.zeros_like(value) for name, value in x.items()}
        n, m = len(p), len(self.names)
        turn = turn_matrices(x["turn"]).astype(np.float32)
        grown = (p - self.center[k]) * np.exp(x["stretch"]).astype(np.float32)[k]
        if self.move:
            now = np.einsum("nij,nj->ni", turn[k], grown) + (self.center + x["shift"]).astype(np.float32)[k]
        else:
            now = p.copy()
        for i in range(level):
            now += self.weights[i] @ x[f"bend{i}"].astype(np.float32)
        pull = np.zeros((n, 3), np.float32)
        total = self._outlines(now, pull, slope, renew)
        if self.move and len(self.pairs):
            i, j = self.pairs.T
            apart = (now[i] - now[j]) - (p[i] - p[j])
            cost, steep = _pull((apart ** 2).sum(axis=1), 0.05)
            total += 0.6 * float(cost.mean())
            push = (0.6 * 2 / len(i)) * steep[:, None] * apart
            for a in range(3):
                pull[:, a] += np.bincount(i, push[:, a], n) - np.bincount(j, push[:, a], n)
        for i in range(level):
            name, grid = f"bend{i}", self.grids[i]
            slope[name] += self.weights[i].T @ pull
            total += self._stiffness(x[name].reshape(*grid, 3), slope[name].reshape(*grid, 3))
        if self.move:
            total += self._parts(pull, grown, turn, slope, m)
        reach = np.array([8.0, 8.0, 3.0])
        total += 1e-5 * float(((x["angles"] / reach) ** 2).mean()) + 1e-5 * float((x["place"] ** 2).mean()) / 0.03 ** 2
        slope["angles"] += 2e-5 * x["angles"] / reach ** 2 / x["angles"].size
        slope["place"] += 2e-5 * x["place"] / 0.03 ** 2 / x["place"].size
        return total, slope

    def _parts(self, pull: np.ndarray, grown: np.ndarray, turn: np.ndarray, slope: Dict[str, np.ndarray], m: int) -> float:
        k, x, total = self.k, self.x, 0.0
        for a in range(3):
            slope["shift"][:, a] += np.bincount(k, pull[:, a], m)
        moment = np.stack([np.bincount(k, pull[:, a] * grown[:, b], m) for a in range(3) for b in range(3)], axis=1).reshape(m, 3, 3)
        slope["turn"] += np.einsum("kiab,kab->ki", _turn_slopes(x["turn"], turn), moment)
        slope["stretch"] += np.einsum("kab,kab->kb", turn, moment)
        for name, usual in (("shift", 0.06), ("turn", 0.25), ("stretch", 0.2)):
            total += 2e-5 * float(((x[name] / usual) ** 2).mean())
            slope[name] += 4e-5 * x[name] / usual ** 2 / x[name].size
        return total

    @staticmethod
    def _stiffness(lattice: np.ndarray, slope: np.ndarray) -> float:
        total = 0.01 * float((lattice ** 2).mean())
        slope += 0.02 * lattice / lattice.size
        for axis in range(3):
            second = np.diff(lattice, n=2, axis=axis)
            total += 0.25 * float((second ** 2).mean())
            back = np.pad(0.5 * second / second.size, [(2, 2) if a == axis else (0, 0) for a in range(4)])
            slope += np.diff(back, n=2, axis=axis)
        return total

    def project(self, now: np.ndarray, view: int) -> Tuple[np.ndarray, np.ndarray, Tuple]:
        """Return where points appear in a view, how near they are, and what the slopes need."""
        x = self.x
        axes, change = camera_axes(*np.radians(self.views[view] + x["angles"][view]))
        near, right, up = (now @ axes.T.astype(np.float32)).T
        far = self.distance[view] * np.exp(x["nearness"][0])
        room = np.maximum(far - near, NEAREST) if far else None
        zoom = (far / room if far else np.ones_like(near)) * np.exp(x["place"][view, 2])
        flat = np.stack([right * zoom, -up * zoom], axis=1)
        return flat + x["place"][view, :2].astype(np.float32), near, (change, right, up, zoom, room, far, near)

    def _outlines(self, now: np.ndarray, pull: np.ndarray, slope: Dict[str, np.ndarray], renew: bool) -> float:
        views, n, total = len(self.views), len(now), 0.0
        fresh = renew or self._near is None
        if fresh:
            self._near = np.empty((views, self.want.shape[1]), int)
        for v in range(views):
            flat, _, state = self.project(now, v)
            push = np.zeros((n, 2), np.float32)
            # points of the model outside the outline
            value, by = _read(self.field[v], flat)
            out = np.maximum(value, 0)
            cost, steep = _pull(out ** 2, FORGIVE)
            share = 1 / (0.03 * n * views)
            total += share * float(cost.sum())
            push += (2 * share * steep * out)[:, None] * by
            # places of the outline that no point of the model reaches
            if fresh:
                self._near[v] = nearest(flat, self.want[v])[1]
            at = self._near[v]
            short = flat[at] - self.want[v]
            cost, steep = _pull((short ** 2).sum(axis=1), FORGIVE)
            share = 1 / self.want[..., 0].size
            total += share * float(cost.sum())
            for a in range(2):
                push[:, a] += np.bincount(at, 2 * share * steep * short[:, a], n).astype(np.float32)
            self._to_space(v, now, push, state, pull, slope)
        return total

    def _to_space(self, v: int, now: np.ndarray, push: np.ndarray, state: Tuple, pull: np.ndarray, slope: Dict[str, np.ndarray]) -> None:
        change, right, up, zoom, room, far, near = state
        axes = camera_axes(*np.radians(self.views[v] + self.x["angles"][v]))[0]
        by_right, by_up = push[:, 0] * zoom, -push[:, 1] * zoom
        by_zoom = push[:, 0] * right - push[:, 1] * up
        free = room > NEAREST if far else np.zeros(len(now), bool)
        by_near = np.where(free, by_zoom * zoom / room, 0) if far else np.zeros(len(now), np.float32)
        weights = np.stack([by_near, by_right, by_up], axis=1).astype(np.float32)
        pull += weights @ axes.astype(np.float32)
        slope["angles"][v] += np.radians(np.einsum("abc,bc->a", change, (weights.T @ now).astype(float)))
        slope["place"][v] += [push[:, 0].sum(), push[:, 1].sum(), float((by_zoom * zoom).sum())]
        if far:
            slope["nearness"][0] += float((by_zoom * zoom * np.where(free, -near / room, 1.0)).sum())

    def run(self, rounds: Sequence[int] = ROUNDS, rate: float = 0.004) -> "Solver":
        """Go downhill (Adam) in stages: parts and cameras first, then the bending."""
        speed = dict(shift=rate, turn=3 * rate, stretch=3 * rate, angles=0.25, place=0.002, nearness=0.02)
        step = 0
        for stage, count in enumerate(rounds):
            level = min(stage, len(self.grids))
            free = [n for n in self.x if (self.move or n not in ("shift", "turn", "stretch"))
                    and (not n.startswith("bend") or int(n[4:]) < level)]
            first, second = ({n: np.zeros_like(self.x[n]) for n in free} for _ in range(2))
            for i in range(count):
                fade = 0.53 + 0.5 * np.cos(np.pi * i / count)
                slope = self.loss(level, renew=step % 3 == 0)[1]
                for n in free:
                    first[n] = 0.9 * first[n] + 0.1 * slope[n]
                    second[n] = 0.999 * second[n] + 0.001 * slope[n] ** 2
                    root = np.sqrt(second[n] / (1 - 0.999 ** (i + 1))) + 1e-8
                    self.x[n] = self.x[n] - speed.get(n, rate) * fade * first[n] / (1 - 0.9 ** (i + 1)) / root
                step += 1
            self.level = max(self.level, level)
        return self

    def found_views(self) -> List[View]:
        far = self.distance * np.exp(self.x["nearness"][0])
        return [View(*map(float, a), float(d)) for a, d in zip(self.views + self.x["angles"], far)]

    def motion(self) -> Dict[str, Any]:
        """Return what moves the model, as plain lists: see Motion."""
        moved = {n: self.x[n].tolist() for n in ("shift", "turn", "stretch")}
        bends = [dict(grid=list(g), points=np.round(self.x[f"bend{i}"], 6).tolist()) for i, g in enumerate(self.grids[:self.level])]
        return dict(center=self.center.tolist(), low=self.low.tolist(), high=self.high.tolist(), bends=bends, **moved)


class Motion:
    """Applies a found motion to any points."""

    def __init__(self, found: Dict[str, Any]) -> None:
        self.center, self.shift, self.w, self.stretch, self.low, self.high = (
            np.array(found[n], float) for n in ("center", "shift", "turn", "stretch", "low", "high"))
        self.linear = turn_matrices(self.w) * np.exp(self.stretch)[:, None, :]
        self.bends = [np.array(b["points"], float).reshape(*b["grid"], 3) for b in found["bends"]]

    def __call__(self, points: np.ndarray, part: np.ndarray, slopes: bool = False, chunk: int = 50000) -> Any:
        """Return the moved points and, with ``slopes``, the 3 x 3 matrix by which space changes at each."""
        spots, turns = [np.zeros((0, 3))], [np.zeros((0, 3, 3))]
        for a in range(0, len(points), chunk):
            p, k = np.asarray(points[a:a + chunk], float), np.asarray(part[a:a + chunk])
            now = np.einsum("nij,nj->ni", self.linear[k], p - self.center[k]) + self.center[k] + self.shift[k]
            change = self.linear[k].copy() if slopes else None
            place, inside = (p - self.low) / (self.high - self.low), None
            inside = (place > 0) & (place < 1)
            place = np.clip(place, 0, 1)
            for lattice in self.bends:
                w = [_spline(place[:, i], lattice.shape[i]) for i in range(3)]
                now += _blend(lattice, w)
                for i in range(3) if slopes else ():
                    steep = [*w]
                    steep[i] = _spline(place[:, i], lattice.shape[i], slope=True) / (self.high[i] - self.low[i]) * inside[:, i, None]
                    change[:, :, i] += _blend(lattice, steep)
            spots.append(now)
            if slopes:
                turns.append(change)
        return (np.concatenate(spots), np.concatenate(turns)) if slopes else np.concatenate(spots)


def _blend(lattice: np.ndarray, w: Sequence[np.ndarray]) -> np.ndarray:
    a, b, c, _ = lattice.shape
    out = (w[2] @ lattice.transpose(2, 0, 1, 3).reshape(c, -1)).reshape(-1, a, b, 3)
    out = np.einsum("nb,nabd->nad", w[1], out)
    return np.einsum("na,nad->nd", w[0], out)


def _read(field: np.ndarray, flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return the values of a picture between its pixels, and their slope."""
    size = len(field)
    x = (flat / FIELD + 0.5) * size - 0.5
    held = np.clip(x, 0, size - 1.001)
    whole = held.astype(int)
    (a, b), (i, j) = (held - whole).T, whole.T
    at = j * size + i
    values = field.ravel()
    p, q, r, s = values[at], values[at + 1], values[at + size], values[at + size + 1]
    by = np.stack([(q - p) * (1 - b) + (s - r) * b, (r - p) * (1 - a) + (s - q) * a], axis=1)
    by *= (x == held) * (size / FIELD)
    return (p * (1 - a) + q * a) * (1 - b) + (r * (1 - a) + s * a) * b, by.astype(np.float32)
