"""Shapes cut along what a picture shows, so that they cover exactly the same pixels from its camera.

    view = View(json.loads(Path("camera.json").read_text()))
    lay(view, "Book", [(1435, 990), (1595, 1045), (1530, 1165), (1360, 1090)], level(.47), .02, mat)
    carve(view, "Guitar", outline, through(foot, left, head), .10, mat, round=.012)
    carve(view, "Tissue", outline, level(.45), .07, mat, rest=1)
    carve(view, "Phone", outline, level(.45), .008, mat, rest=1, round=.002)
    cord(view, "Cable", [(980, 960), (1010, 880), (1100, 790)], level(.455), .003, mat)

Outlines are in pixels of the picture. A picture has no depth, so each shape needs the surface it lies in: level()
for a table or the floor, upright() for something that stands and faces the camera, wall() between two spots on the
floor, through() for three known points. lay() is for flat things with straight sides: sheets, books, boxes, table
tops. Its outline is that of the face alone, without the sides that show under it. carve() is for everything else: its
outline is all that shows of the thing, and it rounds the shape off toward that. Both work with holes.
"""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

import detail
from filled_shapes import _on_segments
from scene_view import _frame, _slopes, to_pixels

Pixels = Sequence[Sequence[float]]


class Plane(NamedTuple):
    point: np.ndarray
    normal: np.ndarray


def level(z: float) -> Plane:
    return Plane(np.array([0.0, 0.0, z]), np.array([0.0, 0.0, 1.0]))


def through(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> Plane:
    a, b, c = (np.asarray(p, float) for p in (a, b, c))
    n = np.cross(b - a, c - a)
    if np.linalg.norm(n) < 1e-9:
        raise ValueError("The three points lie on one line, so they give no surface")
    return Plane(a, n / np.linalg.norm(n))


def wall(a: Sequence[float], b: Sequence[float]) -> Plane:
    """The upright surface over the line from a to b."""
    a, b = np.array([*a[:2], 0.0]), np.array([*b[:2], 0.0])
    return through(a, b, a + (0, 0, 1))


class View:
    """The camera of a picture: turns pixels into places, and places into pixels."""

    def __init__(self, camera: Dict[str, Any]) -> None:
        self.camera = camera
        self.eye = np.asarray(camera["location"], float)
        self.out, self.right, self.up = _frame(camera["azimuth"], camera["elevation"], camera["roll"])
        self.focal = camera["lens"] * camera["picture"][0] / 36.0  # pixels

    def rays(self, pixels: Any) -> np.ndarray:
        """Directions through pixels. Each is as long as one metre of depth, so it is not a unit vector."""
        slopes = _slopes(np.asarray(pixels, float).reshape(-1, 2), self.camera["lens"], self.camera["picture"])
        return slopes[:, :1] * self.right + slopes[:, 1:] * self.up - self.out

    def reach(self, pixels: Any, plane: Plane) -> np.ndarray:
        """Depth in metres at which pixels meet a surface."""
        across = self.rays(pixels) @ plane.normal
        if np.any(np.abs(across) < 0.01):
            raise ValueError("The picture looks along this surface, so spots on it cannot be placed")
        depth = float((plane.point - self.eye) @ plane.normal) / across
        if np.any(depth <= 0.02):
            raise ValueError("Part of the outline misses this surface: it would lie behind the camera")
        return depth

    def at(self, pixels: Any, plane: Plane) -> np.ndarray:
        """Return the place of one pixel (3 numbers) or of many (rows of 3)."""
        found = self.eye + self.rays(pixels) * self.reach(pixels, plane)[:, None]
        return found[0] if np.ndim(pixels) == 1 else found

    def off(self, plane: Plane, gap: float) -> Plane:
        """Return a surface moved toward the camera by ``gap`` metres, for things that lie or hang on it."""
        side = np.sign((self.eye - plane.point) @ plane.normal)
        return Plane(plane.point + side * gap * plane.normal, plane.normal)

    def facing(self, pixel: Sequence[float], depth: float) -> Plane:
        """The surface that faces the camera squarely at a pixel, ``depth`` metres away. For things held in the air."""
        ray = self.rays(pixel)[0]
        ray /= np.linalg.norm(ray)
        return Plane(self.eye + ray * depth, -ray)

    def rise(self, foot: Sequence[float], plane: Plane, top: Sequence[float]) -> float:
        """Height in metres of an upright edge that starts at pixel ``foot`` on ``plane`` and ends at pixel ``top``."""
        low = self.at(foot, plane)
        heights = np.linspace(0, 40, 20001)
        gap = np.linalg.norm(np.nan_to_num(self.see(low + heights[:, None] * (0, 0, 1)) - top, nan=1e9), axis=1)
        if gap.argmin() == 0 and gap[0] > 2 or gap.argmin() == len(heights) - 1 or gap.min() > max(6.0, 0.015 * max(self.camera["picture"])):
            raise ValueError("The top pixel does not lie above the foot, or the edge is over 40 m high")
        return float(heights[gap.argmin()])

    def see(self, points: Any) -> np.ndarray:
        return to_pixels(self.camera, points)

    def upright(self, foot: Sequence[float]) -> Plane:
        """The upright surface through a place on the ground that faces the camera."""
        n = np.array([*self.out[:2], 0.0])
        return Plane(np.asarray(foot, float), n / np.linalg.norm(n))


def upright_round(view: View, plane: Plane, rim: Pixels, foot: Pixels) -> Tuple[np.ndarray, float, float]:
    """Return the foot's middle, the radius and the height of a round thing that stands on a level surface.

    ``rim`` are pixels all around its top edge, ``foot`` some along the front of its bottom edge.
    """
    from scene_fit import _descend
    low, rim = view.at(np.asarray(foot, float), plane), np.asarray(rim, float)
    if len(rim) < 5 or len(foot) < 3:
        raise ValueError("Give at least five pixels around the rim and three along the foot")

    def off(v: np.ndarray) -> np.ndarray:
        across = view.rays(rim)
        depth = (plane.point[2] + v[3] - view.eye[2]) / np.where(np.abs(across[:, 2]) > 1e-9, across[:, 2], 1e-9)
        if np.any(depth <= 0.02):  # this height cannot be: the rim would lie behind the camera
            return np.full(len(rim) + len(low), 1e4)
        top = view.eye + across * depth[:, None]
        return 100 * np.r_[np.linalg.norm(top[:, :2] - v[:2], axis=1) - v[2], np.linalg.norm(low[:, :2] - v[:2], axis=1) - v[2]]
    wide = np.ptp(low[:, :2], axis=0).max() / 2 + 0.01
    away = low[:, :2].mean(axis=0) - view.eye[:2]
    start = low[:, :2].mean(axis=0) + away / np.linalg.norm(away) * wide
    ceiling = max(view.eye[2] - plane.point[2], 0.05)
    tries = [_descend(off, np.array([*start, wide, h]), 200) for h in ceiling * np.array([0.1, 0.25, 0.4, 0.6, 0.85, 1.15, 1.5, 2.0])]
    miss, best = min(tries, key=lambda t: t[0])
    if np.sqrt(miss / (len(rim) + len(low))) / 100 > 0.08 * abs(best[2]):
        raise ValueError("These pixels do not lie on a round rim and foot. Read them again, or build the shape another way")
    return np.array([*best[:2], plane.point[2]]), float(abs(best[2])), float(best[3])


def inside(points: np.ndarray, rings: Sequence[np.ndarray]) -> np.ndarray:
    """Tell which points lie in an outline and outside its holes."""
    odd = np.zeros(len(points), dtype=bool)
    for ring in rings:
        for (x0, y0), (x1, y1) in zip(ring, np.roll(ring, -1, axis=0)):
            if y0 != y1:
                cut = (points[:, 1] >= min(y0, y1)) & (points[:, 1] < max(y0, y1))
                odd[cut] ^= points[cut, 0] < x0 + (points[cut, 1] - y0) * (x1 - x0) / (y1 - y0)
    return odd


CORNER = 0.26  # cosine of the bend, 75 degrees, from which a point of an outline or a cord is a corner


def _ring(outline: Pixels, step: float, smooth: bool, hole: bool = False) -> np.ndarray:
    p = np.asarray(outline, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
        raise ValueError("An outline needs at least three [x, y] pixels")
    p = p[np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1) > 1e-6]
    if len(p) < 3:
        raise ValueError("An outline needs at least three different pixels")
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))
    p = p if (area > 0) != hole else p[::-1]  # so that the sides of holes also face outward
    out = []
    for k in range(len(p)):
        a, b, c, d = p[k - 1], p[k], p[(k + 1) % len(p)], p[(k + 2) % len(p)]
        n = max(1, int(np.ceil(np.linalg.norm(c - b) / step)))
        t = (np.arange(n) / n)[:, None]
        line = b + t * (c - b)
        if smooth:
            line = _curve(a, b, c, d, t)
        out.append(line)
    return np.concatenate(out)


def _curve(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Points from b to c on a smooth line through all four. Sharp corners stay, and unequal gaps make no loops."""
    before, here, after = (np.sqrt(max(np.linalg.norm(q - p), 1e-9)) for p, q in ((a, b), (b, c), (c, d)))
    start = c - b + here * ((b - a) / before - (c - a) / (before + here))
    end = c - b + here * ((d - c) / after - (d - b) / (here + after))
    def corner(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        one, two = q - p, r - q
        return float(one @ two) < CORNER * float(np.linalg.norm(one) * np.linalg.norm(two))
    start, end = (c - b if corner(a, b, c) else start), (c - b if corner(b, c, d) else end)
    return b + start * t + (3 * (c - b) - 2 * start - end) * t ** 2 + (2 * (b - c) + start + end) * t ** 3


class Net(NamedTuple):
    pixels: np.ndarray     # the points of the rings come first
    faces: np.ndarray
    rings: Tuple[int, ...]
    edge: np.ndarray       # distance of every point to the outline, in pixels


def _within(points: np.ndarray, faces: np.ndarray, edges: Sequence[Tuple[int, int]], rings: Sequence[np.ndarray]) -> np.ndarray:
    """Tell which faces lie inside the rings, for each region they enclose as a whole.

    Along a straight side there are slivers without area. Taken one by one, chance would keep or drop them.
    """
    border = {frozenset(e) for e in edges}
    beside: Dict[Any, List[int]] = {}
    for k, (a, b, c) in enumerate(faces.tolist()):
        for edge in (frozenset((a, b)), frozenset((b, c)), frozenset((c, a))):
            if edge not in border:
                beside.setdefault(edge, []).append(k)
    linked: List[List[int]] = [[] for _ in faces]
    for near in beside.values():
        if len(near) == 2:
            linked[near[0]].append(near[1])
            linked[near[1]].append(near[0])
    a, b, c = (points[faces[:, k]] for k in range(3))
    size = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    within = inside(points[faces].mean(axis=1), rings)
    done = np.zeros(len(faces), dtype=bool)
    for start in range(len(faces)):
        if done[start]:
            continue
        done[start], region = True, [start]
        for k in region:  # grows while it is walked
            for other in linked[k]:
                if not done[other]:
                    done[other] = True
                    region.append(other)
        largest = region[int(size[region].argmax())]
        within[region] = within[largest] and size[largest] > 1e-9  # slivers alone lie between the outline and its hull
    return within


def _without_slivers(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Give the middle point of every flat triangle to its neighbor, which leaves no face without area."""
    for _ in range(len(faces)):
        p = points[faces]
        sides = np.linalg.norm(p - np.roll(p, -1, axis=1), axis=2)
        u, w = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        flat = np.flatnonzero(np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / np.maximum(sides.max(axis=1), 1e-12) < 1e-4)
        if not len(flat):
            break
        k = int(flat[0])
        side = int(sides[k].argmax())
        a, b, tip = faces[k][side], faces[k][(side + 1) % 3], faces[k][(side + 2) % 3]
        beside = np.flatnonzero((faces == a).any(axis=1) & (faces == b).any(axis=1))
        beside = beside[beside != k]
        kept = np.delete(faces, [k, *beside[:1]], axis=0)
        if len(beside):
            f = faces[beside[0]]
            at = next(i for i in range(3) if f[i] in (a, b) and f[(i + 1) % 3] in (a, b))
            first, second, far = f[at], f[(at + 1) % 3], f[(at + 2) % 3]
            kept = np.concatenate([kept, [(first, tip, far), (tip, second, far)]])
        faces = kept
    return faces


def _bridges(points: np.ndarray, faces: np.ndarray, edges: Sequence[Tuple[int, int]], rim: int) -> np.ndarray:
    """Return new inner points for edges that cross the shape from outline to outline, and for a lone triangle."""
    border = {frozenset(e) for e in edges}
    pairs = {frozenset(e) for f in faces.tolist() for e in zip(f, (f[1], f[2], f[0])) if max(e) < rim} - border
    if pairs:
        return np.array([points[list(p)].mean(axis=0) for p in sorted(map(sorted, pairs))])
    alone = faces[(faces < rim).all(axis=1)]
    return points[alone].mean(axis=1) if len(alone) else np.zeros((0, 2))


def _net(outline: Pixels, holes: Sequence[Pixels], step: Optional[float], smooth: bool) -> Net:
    from mathutils.geometry import delaunay_2d_cdt
    size = np.ptp(np.asarray(outline, float), axis=0).max()
    if step is not None and not step > 0:
        raise ValueError("The step must be above 0 pixels")
    if step is None:
        loops = [np.asarray(r, float) for r in (outline, *holes)]
        turn = [r[:, 0] * np.roll(r[:, 1], -1) - r[:, 1] * np.roll(r[:, 0], -1) for r in loops]
        area = abs(turn[0].sum()) / 2 - sum(abs(t.sum()) / 2 for t in turn[1:])
        around = sum(np.linalg.norm(r - np.roll(r, 1, axis=0), axis=1).sum() for r in loops)
        # Fine enough for the length, and for the width of a strap or a frame.
        step = float(np.clip(min(size / 40, 2 * area / max(around, 1e-9) / 3), 1.0, 24.0))
    rings = [_ring(r, step, smooth, k > 0) for k, r in enumerate((outline, *holes))]
    border = np.concatenate(rings)
    low, high = border.min(axis=0), border.max(axis=0)
    across, down = np.meshgrid(np.arange(low[0], high[0], step), np.arange(low[1], high[1], step * 0.87))
    across[1::2] += step / 2
    if min(high - low) < 1e-3 or len(rings) and abs(np.sum(rings[0][:, 0] * np.roll(rings[0][:, 1], -1) - rings[0][:, 1] * np.roll(rings[0][:, 0], -1))) < 1e-3:
        raise ValueError("The outline has no area: its points lie on one line")
    grid = np.stack([across.ravel(), down.ravel()], axis=1)
    grid = grid[inside(grid, rings)]
    starts = np.concatenate(rings), np.concatenate([np.roll(r, -1, axis=0) for r in rings])
    far = _on_segments(grid, *starts)[1] if len(grid) else np.zeros(0)
    grid, far = grid[far > 0.55 * step], far[far > 0.55 * step]
    edges, base = [], 0
    for ring in rings:
        edges += [(base + k, base + (k + 1) % len(ring)) for k in range(len(ring))]
        base += len(ring)
    for _ in range(12):
        points = np.concatenate([border, grid])
        made = delaunay_2d_cdt([tuple(p) for p in points], edges, [], 0, 1e-6)
        if len(made[0]) != len(points):
            raise ValueError("The outline crosses or touches itself. Draw it as one loop, and holes apart")
        faces = np.array([f for f in made[2]], dtype=int)
        faces = _without_slivers(points, faces[_within(points, faces, edges, rings)])
        more = _bridges(points, faces, edges, len(border))
        if not len(more):
            break
        grid = np.concatenate([grid, more])  # so that a front and a back skin meet in the outline only
    far = _on_segments(grid, *starts)[1] if len(grid) else np.zeros(0)
    a, b, c = (points[faces[:, k]] for k in range(3))
    turn = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    if turn.sum() > 0:  # All faces come wound alike. One by one, slivers along straight sides would turn at random.
        faces = faces[:, ::-1]  # as the camera sees them, with y running down
    return Net(points, faces, tuple(len(r) for r in rings), np.r_[np.zeros(len(border)), far])


def _closed(front: np.ndarray, back: np.ndarray, net: Net) -> Tuple[np.ndarray, np.ndarray]:
    """Join a front and a back skin with straight sides."""
    n, sides, base = len(front), [], 0
    for length in net.rings:
        k = base + np.arange(length)
        j = base + (np.arange(length) + 1) % length
        sides += [np.stack([k, j, j + n], axis=1), np.stack([k, j + n, k + n], axis=1)]
        base += length
    faces = np.concatenate([net.faces, net.faces[:, ::-1] + n, *sides])
    return np.concatenate([front, back]), faces


def _outward(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (points[faces[:, k]] - points.mean(axis=0) for k in range(3))
    return faces if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0 else faces[:, ::-1]


def _make(name: str, points: np.ndarray, faces: np.ndarray, mat: Any) -> Any:
    faces = _outward(points, faces)
    return detail.mesh(name, points, faces, mat, points[:, :2] * 1.0, join=True)


def lay(view: View, name: str, outline: Pixels, plane: Plane, thick: float, mat: Any, holes: Sequence[Pixels] = (),
        smooth: bool = False, step: Optional[float] = None) -> Any:
    """Make a slab whose face toward the camera has this outline on ``plane``; it is ``thick`` metres deep behind that."""
    net = _net(outline, holes, step, smooth)
    front = view.at(net.pixels, plane)
    normal = plane.normal * np.sign((view.eye - plane.point) @ plane.normal)
    obj = _make(name, *_closed(front, front - normal * thick, net), mat)
    obj.data.polygons.foreach_set("use_smooth", np.zeros(len(obj.data.polygons), dtype=bool))
    return obj


def carve(view: View, name: str, outline: Pixels, plane: Plane, thick: float, mat: Any, holes: Sequence[Pixels] = (),
          round: Optional[float] = None, rest: float = 0.5, limits: Sequence[Plane] = (), relief: Optional[np.ndarray] = None,
          smooth: bool = True, step: Optional[float] = None) -> Any:
    """Make a rounded solid that covers exactly this outline from the camera.

    ``thick`` is its greatest depth in metres and ``round`` how far in from the outline it reaches that; without it
    the shape swells all the way to its middle, like a balloon. ``rest`` says where ``plane`` runs through it: 0.5 is
    the middle, 1 the back, so that the shape lies on it. ``limits`` are surfaces it may not go through, such as the
    floor and the wall behind it. ``relief`` is a picture-sized map in metres that raises the front, from relief_map().
    """
    net = _net(outline, holes, step, smooth)
    depth = view.reach(net.pixels, plane)
    edge = net.edge * depth / view.focal
    full = max(float(edge.max()), 1e-6)
    share = np.clip(edge / min(round or full, full), 0, 1)
    swell = thick * np.sqrt(np.clip(1 - (1 - share) ** 2, 0, 1))
    rays = view.rays(net.pixels)
    length = np.linalg.norm(rays, axis=1)
    lift = 0.0
    if relief is not None:
        x, y = (np.clip(net.pixels[:, k].astype(int), 0, relief.shape[1 - k] - 1) for k in (0, 1))
        lift = relief[y, x] * np.minimum(share * 2, 1)
    near, far = depth - (swell * rest + lift) / length, depth + swell * (1 - rest) / length
    for limit in limits:
        across = rays @ limit.normal
        meets = np.abs(across) > 1e-6
        stop = np.where(meets, ((limit.point - view.eye) @ limit.normal) / np.where(meets, across, 1.0), np.inf)
        stop = np.where(stop > 0.02, stop, np.inf) - 0.0005 / length  # above the horizon nothing meets the floor
        near, far = np.minimum(near, stop - 0.0005 / length), np.minimum(far, stop)
    front, back = view.eye + rays * near[:, None], view.eye + rays * far[:, None]
    rim = sum(net.rings)
    if np.allclose(near[:rim], far[:rim]):
        # Both skins end in the outline itself, so they share its points.
        n = len(front)
        other = np.where(np.arange(n) < rim, np.arange(n), np.arange(n) + n - rim)
        points, faces = np.concatenate([front, back[rim:]]), np.concatenate([net.faces, other[net.faces[:, ::-1]]])
    else:
        points, faces = _closed(front, back, net)
    return _make(name, points, faces, mat)


def cord(view: View, name: str, path: Pixels, plane: Plane, radius: float, mat: Any, lifts: Optional[Sequence[float]] = None,
         sides: int = 8) -> Any:
    """Make a cable that runs through these pixels, lying on ``plane``. ``lifts`` raises each of them, in metres."""
    p = np.asarray(path, float)
    if not radius > 0 or lifts is not None and len(lifts) != len(p):
        raise ValueError("A cord needs a radius above 0, and as many lifts as pixels")
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]
    if keep.sum() < 2:
        raise ValueError("A cord needs at least two different pixels")
    up = plane.normal * np.sign((view.eye - plane.point) @ plane.normal)
    lifts = (np.zeros(len(p)) if lifts is None else np.asarray(lifts, float))[keep]
    p = p[keep]
    knots = np.array([view.at(q, Plane(plane.point + up * (radius + h), plane.normal)) for q, h in zip(p, lifts)])
    padded = np.concatenate([[2 * knots[0] - knots[1]], knots, [2 * knots[-1] - knots[-2]]])
    line = []
    for a, b, c, d in zip(padded, padded[1:], padded[2:], padded[3:]):
        t = np.linspace(0, 1, max(2, int(np.linalg.norm(c - b) / (2.5 * radius))), endpoint=False)[:, None]
        line.append(_curve(a, b, c, d, t))
    line = np.concatenate([*line, knots[-1:]])
    along = np.gradient(line, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-12
    side = np.cross(along, up)
    side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-12
    top = np.cross(side, along)
    turn = np.arange(sides) * 2 * np.pi / sides
    points = (line[:, None] + radius * (np.cos(turn)[None, :, None] * side[:, None] + np.sin(turn)[None, :, None] * top[:, None])).reshape(-1, 3)
    n = len(line)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    a, b = i * sides + j, i * sides + (j + 1) % sides
    faces = np.concatenate([np.stack([a, b, b + sides], -1).reshape(-1, 3), np.stack([a, b + sides, a + sides], -1).reshape(-1, 3)])
    ends = [[len(points) + e, e * (n - 1) * sides + (j + 1 - e) % sides, e * (n - 1) * sides + (j + e) % sides] for e in (0, 1) for j in range(sides)]
    return _make(name, np.concatenate([points, line[[0, -1]]]), np.concatenate([faces, np.array(ends)]), mat)


def band(view: View, path: Pixels, plane: Plane, radius: float) -> np.ndarray:
    """Return the outline that a cord() along these pixels covers, for outlines.json."""
    p = np.asarray(path, float)
    half = np.maximum(radius * view.focal / view.reach(p, plane), 1.0)[:, None]
    along = np.gradient(p, axis=0)
    side = np.stack([-along[:, 1], along[:, 0]], axis=1) / (np.linalg.norm(along, axis=1, keepdims=True) + 1e-9)
    return np.concatenate([p + side * half, (p - side * half)[::-1]])


def relief_map(picture: np.ndarray, height: float, size: int = 9) -> np.ndarray:
    """Turn the light and dark of a picture into raised and sunken spots of about ``height`` metres.

    It guesses that light spots stand out, which holds for crumpled paper, cloth folds and plastic lit from above.
    """
    gray = picture[..., :3].mean(axis=2)
    soft = box_blur(gray, size)
    rough = soft - box_blur(gray, size * 6)
    spread = np.sqrt(box_blur(rough ** 2, size * 12)) + 0.02
    return height * np.tanh(rough / (1.5 * spread))


def box_blur(values: np.ndarray, reach: int) -> np.ndarray:
    """Mean over a square that reaches this many cells to each side."""
    for axis in (0, 1):
        n = values.shape[axis]
        total = np.concatenate([np.zeros_like(np.take(values, [0], axis)), np.cumsum(values, axis=axis, dtype=np.float64)], axis=axis)
        low, high = np.maximum(np.arange(n) - reach, 0), np.minimum(np.arange(n) + reach + 1, n)
        shape = [-1 if k == axis else 1 for k in range(values.ndim)]
        values = (np.take(total, high, axis) - np.take(total, low, axis)) / (high - low).reshape(shape)
    return values


def snap(mask: np.ndarray, picture: np.ndarray, reach: int = 8, strength: float = 1e-4) -> np.ndarray:
    """Move the border of a roughly drawn mask to the edges the picture shows within about ``reach`` pixels."""
    guide, m = picture[..., :3].astype(np.float64), mask.astype(np.float64)
    mean_g, mean_m = box_blur(guide, reach), box_blur(m, reach)
    var = box_blur(guide[..., :, None] * guide[..., None, :], reach) - mean_g[..., :, None] * mean_g[..., None, :]
    cov = box_blur(guide * m[..., None], reach) - mean_g * mean_m[..., None]
    a = np.linalg.solve(var + strength * np.eye(3), cov[..., None])[..., 0]
    b = mean_m - (a * mean_g).sum(axis=2)
    return (box_blur(a, reach) * guide).sum(axis=2) + box_blur(b, reach) > 0.5
