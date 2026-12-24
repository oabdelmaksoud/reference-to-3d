"""Find the connected surface pieces of a character and the larger surface each small piece sits on."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Sequence, Tuple

import numpy as np

SAMPLES_PER_PIECE = 64
LYING_ON_SHARE = 0.5  # a patch or stitch touches its surface nearly everywhere, a resting mitt in one spot
ELSEWHERE_SHARE = 0.1  # trim belongs elsewhere if more of it than this is closer to a sleeve or boot
SEWN_EDGE_SHARE = 0.1  # a panel cut from a coat may meet it along a small part of its open edge


class Surface(NamedTuple):
    """All meshes merged in world space. ``starts[i]`` is the first point of mesh ``i``."""
    points: np.ndarray
    edges: np.ndarray
    edge_uses: np.ndarray  # how many polygon sides use each edge
    polygons: List[Tuple[int, ...]]
    starts: np.ndarray


def world_points(obj: Any) -> np.ndarray:
    co = np.empty((len(obj.data.vertices), 3), dtype=np.float64)
    obj.data.vertices.foreach_get("co", co.ravel())
    mw = np.asarray(obj.matrix_world, dtype=np.float64)
    return (co @ mw[:3, :3].T) + mw[:3, 3]


def merge_surface(objs: Sequence[Any]) -> Surface:
    points = [world_points(o) for o in objs]
    starts = np.cumsum([0] + [len(p) for p in points])
    edges, uses, polygons = [], [], []
    for obj, start in zip(objs, starts.tolist()):
        pairs = np.empty((len(obj.data.edges), 2), dtype=np.int32)
        obj.data.edges.foreach_get("vertices", pairs.ravel())
        sides = np.empty(len(obj.data.loops), dtype=np.int32)
        obj.data.loops.foreach_get("edge_index", sides)
        edges.append(pairs.astype(np.int64) + start)
        uses.append(np.bincount(sides, minlength=len(pairs)))
        polygons += [tuple(v + start for v in p.vertices) for p in obj.data.polygons]
    return Surface(np.concatenate(points), np.concatenate(edges), np.concatenate(uses), polygons, starts)


def weld_by_position(points: np.ndarray, eps: float) -> np.ndarray:
    """Give points that share a position the same index."""
    return np.unique(np.round(points / eps).astype(np.int64), axis=0, return_inverse=True)[1].ravel()


def connected_pieces(welded: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Label each point with its connected piece.

    Joining by position keeps a panel cut from a coat in the coat's piece, even across meshes.
    """
    a, b = welded[edges[:, 0]], welded[edges[:, 1]]
    label = np.arange(int(welded.max()) + 1 if len(welded) else 0)
    while True:
        lowest = np.minimum(label[a], label[b])
        merged = label.copy()
        np.minimum.at(merged, label[a], lowest)
        np.minimum.at(merged, label[b], lowest)
        while not np.array_equal(merged, merged[merged]):
            merged = merged[merged]
        if np.array_equal(merged, label):
            return label[welded]
        label = merged


def members_by_piece(pieces: np.ndarray) -> Dict[int, np.ndarray]:
    order = np.argsort(pieces, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(pieces[order])) + 1) if len(order) else []
    return {int(pieces[g[0]]): g for g in groups}


def _open_edge_points(surface: Surface, welded: np.ndarray) -> np.ndarray:
    """Mark points on edges with a single polygon, ignoring splits that only separate UVs or normals."""
    pairs = np.sort(welded[surface.edges], axis=1)
    _, same = np.unique(pairs, axis=0, return_inverse=True)
    same = same.ravel()
    is_open = np.bincount(same, weights=surface.edge_uses)[same] == 1 if len(same) else np.zeros(0, bool)
    marked = np.zeros(len(surface.points), dtype=bool)
    marked[surface.edges[is_open].ravel()] = True
    return marked


def _sample(idx: np.ndarray) -> np.ndarray:
    return idx[np.linspace(0, len(idx) - 1, min(len(idx), SAMPLES_PER_PIECE)).astype(int)]


class PieceIndex(NamedTuple):
    """Fast lookup of which piece is near a point."""
    members: Dict[int, np.ndarray]
    size: Dict[int, float]
    tree: Any
    polygon_piece: List[int]


def index_pieces(surface: Surface, pieces: np.ndarray) -> PieceIndex:
    from mathutils.bvhtree import BVHTree

    members = members_by_piece(pieces)
    return PieceIndex(
        members,
        {p: float(np.linalg.norm(np.ptp(surface.points[idx], axis=0))) for p, idx in members.items()},
        BVHTree.FromPolygons(surface.points.tolist(), surface.polygons),
        [int(pieces[p[0]]) for p in surface.polygons],
    )


def find_host_pieces(
    surface: Surface, welded: np.ndarray, index: PieceIndex, candidates: Sequence[int],
    would_crack: Callable[[np.ndarray, int], np.ndarray], reach: float,
) -> Iterator[Tuple[int, int]]:
    """Yield ``(piece, host)`` for candidates lying on, or sewn to, a larger piece.

    ``would_crack(points, host)`` marks where the points would move apart from the host. A sewn
    edge counts only there: a sleeve already matches the torso at the shoulder, so it keeps its arm.
    Larger pieces come first, and each result is yielded before the next piece is examined, so the
    caller can settle a host before the pieces that follow it.
    """
    if not candidates or not surface.polygons:
        return
    members, size, tree, polygon_piece = index
    open_edge = _open_edge_points(surface, welded)

    def main_neighbour(piece: int, idx: np.ndarray, needed: float) -> Tuple[int, List[int]]:
        """Return the closest larger piece within reach of enough points, and those points.

        Closeness outweighs count: a panel 0.1 mm from its coat belongs to the coat, not to the
        torso a few millimetres behind it.
        """
        touching: Dict[int, List[int]] = {}
        closeness: Dict[int, float] = {}
        for i, point in zip(idx.tolist(), surface.points[idx].tolist()):
            gaps: Dict[int, float] = {}
            for hit in tree.find_nearest_range(point, reach):
                p = polygon_piece[hit[2]]
                if size[p] > size[piece]:
                    gaps[p] = min(hit[3], gaps.get(p, reach))
            for p, gap in gaps.items():
                touching.setdefault(p, []).append(i)
                closeness[p] = closeness.get(p, 0.0) + 1.0 / (gap + 0.01 * reach)
        enough = [p for p, near in touching.items() if len(near) > needed * len(idx)]
        host = max(enough, key=closeness.get, default=-1)
        return host, touching.get(host, [])

    for piece in sorted(candidates, key=lambda p: -size[p]):
        sample = _sample(members[piece])
        host, touching = main_neighbour(piece, sample, LYING_ON_SHARE)
        if touching:
            yield piece, host
            continue
        rim = members[piece][open_edge[members[piece]]]
        if not len(rim):
            continue
        sample = _sample(rim)
        host, touching = main_neighbour(piece, sample, SEWN_EDGE_SHARE)
        if touching and would_crack(np.array(touching), host).sum() > SEWN_EDGE_SHARE * len(sample):
            yield piece, host


def find_trim(surface: Surface, index: PieceIndex, hosts: Sequence[int], reach: float) -> Iterator[Tuple[int, int]]:
    """Yield ``(piece, host)`` for pieces that lie within ``reach`` of a larger host all over.

    A leg or trousers inside a skirt touch it only on the outside, so they do not count. Neither does a
    stud on a cuff or a lace on a boot, which is closer to that sleeve or boot than to the skirt. Trim
    may lie on larger trim, which is found first.
    """
    members, size, tree, polygon_piece = index
    if not hosts:
        return
    host_of = {host: host for host in hosts}
    on_hosts = surface.points[np.concatenate([members[host] for host in hosts])]
    low, high = on_hosts.min(axis=0) - reach, on_hosts.max(axis=0) + reach
    for piece in sorted(members, key=lambda p: -size[p]):
        points = surface.points[members[piece]]
        if (points < low).any() or (points > high).any():
            continue
        sample = points[_sample(np.arange(len(points)))].tolist()
        closeness: Dict[int, float] = {}
        elsewhere = 0
        for point in sample:
            near = [(hit[3], polygon_piece[hit[2]]) for hit in tree.find_nearest_range(point, reach)]
            near = [(gap, p) for gap, p in near if size[p] > size[piece]]
            gap, host = min(((gap, host_of[p]) for gap, p in near if p in host_of), default=(0.0, -1))
            if host < 0:
                break
            elsewhere += min(near)[1] not in host_of
            closeness[host] = closeness.get(host, 0.0) + 1.0 / (gap + 0.01 * reach)
        else:
            if elsewhere > ELSEWHERE_SHARE * len(sample):
                continue
            host = max(closeness, key=closeness.get)
            host_of.setdefault(piece, host)
            yield piece, host


def surrounds_bone(points: np.ndarray, head: np.ndarray, tail: np.ndarray, opening: float) -> bool:
    """Tell whether ``points`` lie all around a bone, with no gap wider than ``opening`` radians.

    Each third of the bone is checked, because a waistcoat surrounds the shoulder end of an arm bone too.
    """
    along = tail - head
    length = max(float(np.linalg.norm(along)), 1e-9)
    axis = along / length
    first = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    second = np.cross(axis, first)
    from_head = points - head
    third = np.floor(3.0 * (from_head @ axis) / length)
    for part in range(3):
        beside = from_head[third == part]
        if len(beside) < 3:
            return False
        angles = np.sort(np.arctan2(beside @ second, beside @ first))
        if np.diff(angles, append=angles[0] + 2.0 * np.pi).max() > opening:
            return False
    return True


def _distance_to_segments(point: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> float:
    along = tails - heads
    t = np.clip(((point - heads) * along).sum(axis=1) / np.maximum((along ** 2).sum(axis=1), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(point - heads - t[:, None] * along, axis=1).min())


def find_pieces_on_body(
    surface: Surface, index: PieceIndex, separate: Sequence[int],
    heads: np.ndarray, tails: np.ndarray, reach: float,
) -> Iterator[Tuple[int, int]]:
    """Yield ``(piece, host)`` for separate pieces that sit on the body instead of being part of a limb.

    ``separate`` lists the pieces off the midline, and ``heads`` and ``tails`` the limb bones. A sleeve,
    mitt or boot surrounds its bone. A pocket does not, and the body is the nearest larger piece to it.
    A flap or button on a pocket counts too: larger pieces come first, and each one found is then body.
    """
    members, size, tree, polygon_piece = index
    limb_pieces = set(separate)
    for piece in sorted(separate, key=lambda p: -size[p]):
        points = surface.points[members[piece]]
        middle = 0.5 * (points.min(axis=0) + points.max(axis=0))
        if _distance_to_segments(middle, heads, tails) <= 0.5 * size[piece]:
            continue
        sample = points[_sample(np.arange(len(points)))].tolist()
        gaps: Dict[int, float] = {}
        for radius in (reach / 16, reach / 4, reach):  # in dense hair the nearest piece is found at once
            for point in sample:
                for hit in tree.find_nearest_range(point, radius):
                    p = polygon_piece[hit[2]]
                    if size[p] > size[piece]:
                        gaps[p] = min(hit[3], gaps.get(p, radius))
            if gaps:
                break
        host = min(gaps, key=gaps.get, default=None)
        if host is not None and host not in limb_pieces:
            limb_pieces.discard(piece)
            yield piece, host


def point_tree(points: np.ndarray) -> Any:
    from mathutils.kdtree import KDTree

    tree = KDTree(len(points))
    for i, point in enumerate(points.tolist()):
        tree.insert(point, i)
    tree.balance()
    return tree


def nearest_point_on(surface: Surface, points: np.ndarray, only: slice, reach: float) -> np.ndarray:
    """Return, for each point, a surface point of the nearest polygon in ``only``, or -1 beyond ``reach``."""
    from mathutils.bvhtree import BVHTree

    polygons = [p for p in surface.polygons if only.start <= p[0] < only.stop]
    if not polygons:
        return np.full(len(points), -1)
    tree = BVHTree.FromPolygons(surface.points.tolist(), polygons)
    hits = (tree.find_nearest(p, reach)[2] for p in points.tolist())
    return np.array([-1 if h is None else polygons[h][0] for h in hits], dtype=np.int64)
