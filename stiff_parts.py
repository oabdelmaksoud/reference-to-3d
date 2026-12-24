"""Rules for parts of a rigged character that must not bend or be pulled along by the wrong bone.

Skin weights come from distance to the bones, which suits cloth and skin. It crumples a metal tool on
a belt, lets the ears of an animal pull its hat out of shape, and ties a tail to the leg beside it.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, NamedTuple, Sequence

import numpy as np

HEADWEAR = {"hat", "cap", "helmet", "visor", "beret", "bonnet", "crown", "tiara", "hood"}
NOT_AN_ANIMAL_TAIL = {"pony", "pig", "hair", "coat", "shirt", "scarf", "bandana", "ribbon", "bow", "dress", "cape"}
MAX_STIFF_SIZE = 0.20  # a larger metal part, as a share of the figure's height, may have to bend
MAX_ASSEMBLY = 0.25    # the same for several that touch, such as a tool with its lever
TOUCHING = 0.012       # share of the figure's height
METALLIC = 0.5
HOST_POINTS = 20000    # points of a soft part looked at when a stiff part is fastened to it
NEAR_POINTS = 600      # of those, the ones nearest to the stiff part


class RigPart(NamedTuple):
    """One mesh with its points in world space and its skin weights, one row per point."""
    name: str
    points: np.ndarray
    weights: np.ndarray
    is_metal: bool = False
    is_fiber: bool = False


def _words(name: str) -> set:
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    return {w for w in re.split(r"[^a-z]+", spaced.lower()) if w}


def _host_name(name: str) -> str:
    return re.sub(r"[._]?(wool_?)?fibers.*$", "", name, flags=re.IGNORECASE)


def _bone_distances(points: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
    """Return the distance from each point to each bone."""
    out = np.empty((len(points), len(heads)))
    for k, (a, b) in enumerate(zip(np.asarray(heads, float), np.asarray(tails, float))):
        along = b - a
        t = np.clip((points - a) @ along / max(float(along @ along), 1e-12), 0, 1)
        out[:, k] = np.linalg.norm(points - a - t[:, None] * along, axis=1)
    return out


def _only(weights: np.ndarray, allowed: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Keep the weights of the allowed bones and give what the others held to each point's fallback bone."""
    kept = np.where(allowed, weights, 0.0)
    kept[np.arange(len(kept)), fallback] += weights.sum(axis=1) - kept.sum(axis=1)
    return kept.astype(weights.dtype)


def _settle_by_name(part: RigPart, names: List[str], heads: np.ndarray, tails: np.ndarray) -> Any:
    """Return the weights of a hat or an animal's tail, or None for any other part."""
    words = _words(part.name)
    if "head" in names and words & HEADWEAR:
        # A hood with a cowl reaches below the neck, and has to follow the shoulders there.
        neck = names.index("neck" if "neck" in names else "head")
        if part.points[:, 2].min() > heads[neck][2]:
            head = names.index("head")
            return _only(part.weights, np.arange(len(names)) == head, np.full(len(part.points), head))
    bones = [i for i, n in enumerate(names) if n.startswith("tail")]
    if "tail" in words and bones and not words & NOT_AN_ANIMAL_TAIL:
        apart = _bone_distances(part.points, heads, tails)
        if "head" in names and apart[:, names.index("head")].min() < apart[:, bones].min():
            return None  # hangs from the head: a tail of hair
        allowed = np.array([n.startswith(("tail", "hips", "spine")) for n in names])
        return _only(part.weights, allowed, np.array(bones)[apart[:, bones].argmin(axis=1)])
    return None


def _gap(a: np.ndarray, b: np.ndarray) -> float:
    """Return the distance between two boxes, each given as its low and high corner."""
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(a[0] - b[1], b[0] - a[1]))))


def _thin(points: np.ndarray, most: int) -> np.ndarray:
    return np.linspace(0, len(points) - 1, min(len(points), most)).astype(int)


def _holds_a_bone(box: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> bool:
    """Return whether a bone runs through the box: a metal boot or gauntlet moves with its own limb."""
    t = np.linspace(0, 1, 17)[:, None, None]
    along = np.asarray(heads)[None] * (1 - t) + np.asarray(tails)[None] * t
    return bool(((along > box[0]) & (along < box[1])).all(axis=-1).any())


def _join(boxes: Sequence[np.ndarray]) -> np.ndarray:
    return np.stack((np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)))


def _assemblies(parts: Sequence[RigPart], boxes: Sequence[np.ndarray], free: Sequence[int], height: float,
                heads: np.ndarray, tails: np.ndarray) -> List[List[int]]:
    """Group the small metal parts that touch, each group with the parts set into it."""
    def is_small(group: Sequence[int]) -> bool:
        most = MAX_STIFF_SIZE if len(group) == 1 else MAX_ASSEMBLY
        return np.ptp(_join([boxes[j] for j in group]), axis=0).max() <= most * height

    groups: List[List[int]] = []
    for i in free:
        if not parts[i].is_metal or not is_small([i]):
            continue
        near = [g for g in groups if any(_gap(boxes[i], boxes[j]) < TOUCHING * height / 4 for j in g)]
        joined = [i] + [j for g in near for j in g]
        if not is_small(joined):  # a chain of plates along a limb
            near, joined = [], [i]
        groups = [g for g in groups if g not in near] + [joined]
    groups = [g for g in groups if not any(_holds_a_bone(boxes[j], heads, tails) for j in g)]
    slack = TOUCHING * height / 2
    for i in free:
        if parts[i].is_metal:
            continue
        for g in groups:
            if any((boxes[i][0] > boxes[j][0] - slack).all() and (boxes[i][1] < boxes[j][1] + slack).all()
                   for j in g if parts[j].is_metal):
                g.append(i)
                break
    return groups


def _weights_where_fastened(points: np.ndarray, hosts: Sequence[Any], boxes: Sequence[np.ndarray], height: float) -> Any:
    """Return the mean weights of the nearest soft part where the stiff part touches it, or None."""
    points = points[_thin(points, 300)]
    box = np.stack((points.min(axis=0), points.max(axis=0)))
    best, row = np.inf, None
    for (host, weights), host_box in zip(hosts, boxes):
        if _gap(box, host_box) >= best:
            continue
        off = np.linalg.norm(np.maximum(0, np.maximum(box[0] - host, host - box[1])), axis=1)
        near = np.argpartition(off, NEAR_POINTS)[:NEAR_POINTS] if len(off) > NEAR_POINTS else np.arange(len(off))
        apart = np.linalg.norm(points[:, None] - host[near][None], axis=-1)
        hit, least = apart.argmin(axis=1), apart.min(axis=1)
        if least.min() < best:
            best = float(least.min())
            row = weights[near[hit[least <= best + TOUCHING * height / 4]]].mean(axis=0)
    return row if best <= 4 * TOUCHING * height else None


def settle(parts: Sequence[RigPart], bones: Sequence[str], heads: np.ndarray, tails: np.ndarray) -> Dict[str, np.ndarray]:
    """Return corrected weights for the parts that need them, by name."""
    parts = [p for p in parts if len(p.points)]
    if not parts:
        return {}
    boxes = [np.stack((p.points.min(axis=0), p.points.max(axis=0))) for p in parts]
    height = max(float(np.ptp(_join(boxes), axis=0)[2]), 1e-9)
    fixed: Dict[str, np.ndarray] = {}
    for part in parts:
        weights = _settle_by_name(part, list(bones), np.asarray(heads), np.asarray(tails))
        if weights is not None:
            fixed[part.name] = weights

    free = [i for i, p in enumerate(parts) if not p.is_fiber and p.name not in fixed]
    groups = _assemblies(parts, boxes, free, height, heads, tails)
    stiff = {i for g in groups for i in g}
    soft = [i for i, p in enumerate(parts) if i not in stiff and not p.is_fiber]
    if not groups or not soft:
        return fixed
    hosts = []
    for i in soft:
        some = _thin(parts[i].points, HOST_POINTS)
        hosts.append((parts[i].points[some], fixed.get(parts[i].name, parts[i].weights)[some]))
    for g in groups:
        row = _weights_where_fastened(np.concatenate([parts[i].points for i in g]), hosts, [boxes[i] for i in soft], height)
        if row is None:  # fastened to nothing: leave it alone
            continue
        members = {parts[i].name for i in g}
        for part in parts:
            if part.name in members or (part.is_fiber and _host_name(part.name) in members):
                fixed[part.name] = np.tile(row, (len(part.points), 1)).astype(part.weights.dtype)
    return fixed


def is_metal(obj: Any) -> bool:
    """Return whether every material of a Blender mesh is plainly metal, without a map that says where."""
    mats = [s.material for s in obj.material_slots if s.material]
    for mat in mats:
        nodes = mat.node_tree.nodes if mat.use_nodes and mat.node_tree else []
        shader = next((n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if shader is None or shader.inputs["Metallic"].is_linked or shader.inputs["Metallic"].default_value < METALLIC:
            return False
    return bool(mats)
