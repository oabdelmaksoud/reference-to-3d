"""Read the surfaces of a GLB as points, and write it back with its parts in another shape. No Blender needed.

Points are in the builder's axes: metres, x to the model's left, y to its back, z up.
"""
from __future__ import annotations

import copy
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from pieces import FIBERS, Glb, _array, _compact, _parents, _piece_of, _world

UPRIGHT = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # from glTF (Y up) to the builder's axes


class Part(NamedTuple):
    """One mesh object of the model."""
    name: str
    piece: str
    points: np.ndarray
    faces: np.ndarray
    fibers: bool


def _values(model: Glb, index: int, width: int) -> np.ndarray:
    accessor = model.doc["accessors"][index]
    if accessor["componentType"] != 5126 or "sparse" in accessor or "bufferView" not in accessor:
        raise ValueError("this file packs its points in a way this tool cannot change. Use the plain model.glb")
    if width == 3:
        return np.array(_array(model, index), float)
    view = model.doc["bufferViews"][accessor["bufferView"]]
    start, step = view.get("byteOffset", 0) + accessor.get("byteOffset", 0), view.get("byteStride", 4 * width)
    return np.array(np.ndarray((accessor["count"], width), "<f4", model.data, start, (step, 4)), float)


def _mesh_nodes(model: Glb) -> List[int]:
    doc = model.doc
    if doc.get("skins") or doc.get("animations"):
        raise ValueError("this model is rigged or animated. Use the plain model.glb, and rig the result")
    found = [i for i, n in enumerate(doc.get("nodes", [])) if "mesh" in n]
    for i in found:
        if "EXT_mesh_gpu_instancing" in (doc["nodes"][i].get("extensions") or {}):
            raise ValueError("this file holds copies that only the viewer makes. Export it without instancing")
        if any(p.get("targets") for p in doc["meshes"][doc["nodes"][i]["mesh"]]["primitives"]):
            raise ValueError("this model has shape keys. Apply them before exporting it")
    if not found:
        raise ValueError("the file holds no surface")
    return found


def _names(model: Glb, nodes: List[int]) -> Dict[int, str]:
    """Return a name of its own for every node: glTF allows none, and the same one twice."""
    out: Dict[int, str] = {}
    taken = {model.doc["nodes"][i].get("name") for i in nodes}
    for i in nodes:
        first = model.doc["nodes"][i].get("name") or f"node {i}"
        name, k = first, 1
        while name in out.values() or (k > 1 and name in taken):
            k += 1
            name = f"{first} #{k}"
        out[i] = name
    return out


def _triangles(order: np.ndarray, mode: int) -> np.ndarray:
    """Return the triangles of a primitive. Lines and loose points have none."""
    if mode == 4:
        return order[:len(order) // 3 * 3].reshape(-1, 3)
    if mode not in (5, 6) or len(order) < 3:
        return np.zeros((0, 3), int)
    a, b, c = order[:-2], order[1:-1], order[2:]
    if mode == 6:
        return np.stack([np.full(len(a), order[0]), b, c], axis=1)
    odd = np.arange(len(a)) % 2 == 1
    return np.stack([np.where(odd, b, a), np.where(odd, a, b), c], axis=1)


def parts_of(model: Glb) -> List[Part]:
    """Return every mesh object at its place in the scene."""
    out, parents, nodes = [], _parents(model.doc), _mesh_nodes(model)
    names = _names(model, nodes)
    for i in nodes:
        world, points, faces, count = _world(model.doc, i, parents), [], [], 0
        for prim in model.doc["meshes"][model.doc["nodes"][i]["mesh"]]["primitives"]:
            p = _values(model, prim["attributes"]["POSITION"], 3)
            order = np.arange(len(p))
            if "indices" in prim:
                read = _array(model, prim["indices"])
                if read is None:
                    raise ValueError("the triangles of this file cannot be read")
                order = read.ravel().astype(int)
            points.append((p @ world[:3, :3].T + world[:3, 3]) @ UPRIGHT.T)
            found = _triangles(order, prim.get("mode", 4)) + count
            faces.append(found[:, ::-1] if np.linalg.det(world[:3, :3]) < 0 else found)  # a mirrored part would be inside out
            count += len(p)
        if count:
            name = names[i]
            out.append(Part(name, _piece_of(model.doc["nodes"][i]) or name, np.concatenate(points), np.concatenate(faces), bool(FIBERS.search(model.doc["nodes"][i].get("name", "")))))
    return out


def spread(parts: List[Part], count: int, seed: int = 0, least: int = 60) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return points spread evenly over the surfaces, their directions, and the number of the part each lies on."""
    rng = np.random.default_rng(seed)
    corners = [p.points[p.faces] for p in parts]
    across = [np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) for c in corners]
    areas = [np.linalg.norm(a, axis=1) / 2 for a in across]
    total = sum(float(a.sum()) for a in areas)
    if total <= 0:
        raise ValueError("the model has no surface")
    points, ways, owner = [], [], []
    for k, (c, way, area) in enumerate(zip(corners, across, areas)):
        if area.sum() <= 0:
            continue
        some = rng.choice(len(area), max(least, round(count * float(area.sum()) / total)), p=area / area.sum())
        u, v = rng.random((2, len(some), 1))
        u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
        points.append(c[some, 0] + (c[some, 1] - c[some, 0]) * u + (c[some, 2] - c[some, 0]) * v)
        ways.append(way[some] / (2 * area[some, None]))
        owner.append(np.full(len(some), k))
    return np.concatenate(points), np.concatenate(ways), np.concatenate(owner)


Change = Callable[[np.ndarray, str], Tuple[np.ndarray, np.ndarray]]


def reshape(model: Glb, change: Change, keep_height: bool = True, times: float = 1.0) -> Tuple[Glb, np.ndarray, float]:
    """Return the model with every point moved, and the shift and scale that were added at the end.

    ``change(points, part name)`` gives the new points and the 3 x 3 matrix by which space changes at each. With
    ``keep_height`` the longest side stays as long as before (the height of a figure, the length of a car) and the model
    stands where it stood; loose fibers do not count.
    """
    doc, parents, made = copy.deepcopy(model.doc), _parents(model.doc), []
    before, after, is_loose = [], [], []
    nodes = _mesh_nodes(model)
    names = _names(model, nodes)
    for i in nodes:
        world, name = _world(model.doc, i, parents), names[i]
        linear = UPRIGHT @ world[:3, :3]
        if abs(np.linalg.det(linear)) < 1e-9 * max(np.linalg.norm(linear) ** 3, 1e-300):
            raise ValueError(f"{name} is squeezed flat by its own scale. Apply the scale before exporting")
        mesh = copy.deepcopy(doc["meshes"][doc["nodes"][i]["mesh"]])  # a mesh used twice may change differently
        doc["meshes"].append(mesh)
        doc["nodes"][i]["mesh"] = len(doc["meshes"]) - 1
        done: Dict[Tuple[int, ...], Dict[str, int]] = {}
        for prim in mesh["primitives"]:
            at = prim["attributes"]
            key = tuple(at.get(n, -1) for n in ("POSITION", "NORMAL", "TANGENT"))
            if key not in done:
                old = _values(model, at["POSITION"], 3) @ linear.T + UPRIGHT @ world[:3, 3]
                new, turn = change(old, name)
                if len(old):
                    is_loose.append(bool(FIBERS.search(name)))
                    before.append((old.min(axis=0), old.max(axis=0)))
                    after.append((new.min(axis=0), new.max(axis=0)))
                fresh = dict(POSITION=len(made))
                made.append((new, linear, UPRIGHT @ world[:3, 3], doc["accessors"][at["POSITION"]]))
                if "NORMAL" in at:
                    ways = np.linalg.solve(linear.T, _values(model, at["NORMAL"], 3).T).T
                    ways = np.linalg.solve(turn.transpose(0, 2, 1), ways[..., None])[..., 0] @ linear
                    fresh["NORMAL"] = len(made)
                    made.append((_unit(ways), None, None, doc["accessors"][at["NORMAL"]]))
                if "TANGENT" in at:
                    given = _values(model, at["TANGENT"], 4)
                    along = np.einsum("nij,nj->ni", turn, given[:, :3] @ linear.T)
                    along = _unit(np.linalg.solve(linear, along.T).T)
                    if "NORMAL" in fresh:
                        up = made[fresh["NORMAL"]][0]
                        along = _unit(along - (along * up).sum(axis=1, keepdims=True) * up)
                    fresh["TANGENT"] = len(made)
                    made.append((np.c_[along, given[:, 3]], None, None, doc["accessors"][at["TANGENT"]]))
                done[key] = fresh
            for n, k in done[key].items():
                at[n] = -1 - k  # filled in below
    scale, lift = 1.0, np.zeros(3)
    if not all(is_loose):  # loose fibers count only where there is nothing else
        before, after = ([r for r, loose in zip(rows, is_loose) if not loose] for rows in (before, after))
    if keep_height and after:
        scale, lift = as_large_as(*((np.min([r[0] for r in rows], axis=0), np.max([r[1] for r in rows], axis=0)) for rows in (before, after)), times)
    data, first = bytearray(model.data), len(doc["accessors"])
    for values, linear, start, like in made:
        if linear is not None:
            values = np.linalg.solve(linear, (values * scale + lift - start).T).T
        values = values.astype("<f4")
        data += b"\0" * (-len(data) % 4)
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=values.nbytes, target=34962))
        entry = dict(bufferView=len(doc["bufferViews"]) - 1, componentType=5126, count=len(values), type=like["type"])
        if linear is not None:
            entry.update(min=[float(v) for v in values.min(axis=0)], max=[float(v) for v in values.max(axis=0)])
        doc["accessors"].append(entry)
        data += values.tobytes()
    for node in doc["nodes"]:
        for prim in doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else ():
            for n, k in prim["attributes"].items():
                if k < 0:
                    prim["attributes"][n] = first - 1 - k
    return _compact(Glb(doc, bytes(data))), lift, scale


Corners = Tuple[np.ndarray, np.ndarray]


def as_large_as(old: Corners, new: Corners, times: float = 1.0) -> Tuple[float, np.ndarray]:
    """Return the scale and the shift that give a changed model its longest side, its middle and its floor back.

    With ``times`` its longest side becomes that many times as long.
    """
    axis = int(np.argmax(old[1] - old[0]))
    scale = times * float((old[1] - old[0])[axis] / max((new[1] - new[0])[axis], 1e-12))
    shift = (old[0] + old[1]) / 2 - scale * (new[0] + new[1]) / 2
    shift[2] = old[0][2] - scale * new[0][2]
    return scale, shift


def _unit(v: np.ndarray) -> np.ndarray:
    long = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(long > 1e-12, v / np.maximum(long, 1e-12), [0.0, 0.0, 1.0])


def limits(parts: List[Part]) -> Tuple[np.ndarray, np.ndarray]:
    """Return the lowest and the highest corner of the model, without its loose fibers if it has other parts."""
    solid = [p.points for p in parts if not p.fibers] or [p.points for p in parts]
    return np.min([p.min(axis=0) for p in solid], axis=0), np.max([p.max(axis=0) for p in solid], axis=0)


def host_of(name: str, names: List[str]) -> Optional[str]:
    """Return the part that loose fibers grow on, by its name."""
    found = FIBERS.search(name)
    if not found:
        return None
    stem, again = name[:found.start()], found.group(2) or ""
    if again and stem + again in names:
        return stem + again  # Blender numbers the copy of a part and the copy of its fibers alike
    return stem if stem in names and not again else None
