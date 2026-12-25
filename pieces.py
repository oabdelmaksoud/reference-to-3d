"""Models made of pieces that come off: name them while building, then list, remove, recolor or replace them in the GLB.

In a builder (metres; front is -Y, up is +Z):

    with piece("Body"):                       # complete, also where clothes will hide it
        skin.part("Torso", torso)
    with piece("Coat", over="Body"):          # everything made in here belongs to the coat, buttons too
        wool.part("Coat_Shell", cover(torso, coat, .004))

On a finished model, with plain Python and without Blender:

    python3 KIT/pieces.py list model.glb
    python3 KIT/pieces.py move model.glb "Table" out.glb --by 0.5 0 0 --turn 90
    python3 KIT/pieces.py remove model.glb "Coat" out.glb
    python3 KIT/pieces.py recolor model.glb "Coat" 7a1f1f out.glb
    python3 KIT/pieces.py replace model.glb "Coat" other.glb "Raincoat" out.glb
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import struct
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import numpy as np

PACKED = {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression"}
TAG, OVER = "piece", "piece_over"
HOLE_SHARE = 0.03  # share of what a removed piece uncovers that may look into an open shell
STANDS = 0.03  # a core may end this share of the model's size above the lowest piece, as a foot does over its sole
POKE_SHARE = 0.06  # share of a piece through which its core may show, for its cut-outs and thin edges
POKE_DEPTH = 0.012  # how far out the core comes there at most, as a share of the model's size
TOUCHING = 0.012  # parts nearer to each other than this share of the model's size hold together
_open_blocks: List[Set[str]] = []  # for each piece() block being built, the objects that blocks inside it tagged
FIBERS = re.compile(r"(\.fibers|_WoolFibers)(\.\d+)?$")


# --- While building, in Blender -------------------------------------------------------------------------------------

@contextmanager
def piece(name: str, over: Union[str, Sequence[str]] = ()) -> Iterator[None]:
    """Make every mesh created inside the block belong to the piece ``name``.

    ``over`` names the pieces it is worn on or fixed to. Pieces without it are the core, which stays when
    everything else is taken off.
    """
    import bpy
    if not name.strip():
        raise ValueError("a piece needs a name")
    before, inner = {o.name for o in bpy.data.objects}, set()
    _open_blocks.append(inner)
    try:
        yield
    finally:
        _open_blocks.pop()
    worn = [over] if isinstance(over, str) else list(over)
    # A copy of a part brings its old tag along, so only what a block inside this one tagged keeps its own.
    made = [o for o in bpy.data.objects if o.name not in before and o.type == "MESH" and o.name not in inner]
    if not made:
        raise ValueError(f"nothing was built in the piece {name!r}")
    for obj in made:
        obj[TAG], obj[OVER] = name, ",".join(worn)
    for outer in _open_blocks:
        outer.update({o.name for o in made} | inner)


GUESSED = "guessed"


@contextmanager
def guessed() -> Iterator[None]:
    """Mark the parts built inside as not shown by any picture. They keep their own materials when a photo is painted on."""
    import bpy
    before = {o.name for o in bpy.data.objects}
    yield
    for obj in bpy.data.objects:
        if obj.name not in before and obj.type == "MESH":
            obj[GUESSED] = True


def check_pieces(objects: Sequence[Any], rays: int = 40) -> Tuple[Dict[str, Any], List[str]]:
    """Return what each piece consists of, and advice about pieces that cannot be taken off cleanly.

    Takes each worn piece away in thought and looks at what it covered from ten sides: a hole shows the inside of
    an open shell, a hand that was held only by its sleeve hangs in the air, and a leg shows through its boot.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    tagged = [o for o in objects if TAG in o]
    if not tagged:
        return {}, []
    found: Dict[str, Any] = {}
    for obj in tagged:
        entry = found.setdefault(obj[TAG], dict(over=[w for w in str(obj.get(OVER, "")).split(",") if w],
                                                objects=[], triangles=0, materials=[]))
        entry["objects"].append(obj.name)
        entry["triangles"] += sum(len(p.vertices) - 2 for p in obj.data.polygons)
        entry["materials"] = sorted({*entry["materials"], *(m.name for m in obj.data.materials if m)})
    notes = [f"{o.name} belongs to no piece: build it inside a piece() block." for o in objects if TAG not in o]
    for name, entry in found.items():
        for worn in entry["over"]:
            if worn not in found:
                notes.append(f"The piece {name} is over {worn}, which does not exist.")

    solid = [o for o in objects if not FIBERS.search(o.name) and len(o.data.polygons)]
    points, trees = [], []
    for obj in solid:
        spots = [obj.matrix_world @ v.co for v in obj.data.vertices]
        points.append(np.array(spots))
        way = -1 if obj.matrix_world.determinant() < 0 else 1  # a mirrored part is wound the other way round
        trees.append(BVHTree.FromPolygons(spots, [tuple(p.vertices)[::way] for p in obj.data.polygons]))
    low, high = np.min([p.min(axis=0) for p in points], axis=0), np.max([p.max(axis=0) for p in points], axis=0)
    size = float(np.linalg.norm(high - low))
    owners = [o.get(TAG, "") for o in solid]
    open_sheet = [any(m and not m.use_backface_culling for m in o.data.materials) for o in solid]
    worn_names = [n for n, e in found.items() if e["over"]]

    uncovered = {n: 0 for n in worn_names}
    inside = {n: {} for n in worn_names}
    poked = {(n, c): [0, 0] for n in worn_names for c in found[n]["over"] if c in found}
    middle = (low + high) / 2
    ways = [np.array([np.sin(a), -np.cos(a), 0]) for a in np.arange(8) * np.pi / 4] + [np.array([0, 0, s]) for s in (1, -1)]
    for way in ways:
        side = np.cross(way, [0, 0, 1.0]) if abs(way[2]) < 0.5 else np.array([1.0, 0, 0])
        up = np.cross(side, way)
        for i in np.linspace(-0.5, 0.5, rays):
            for j in np.linspace(-0.5, 0.5, rays):
                start = Vector(middle + (way + i * side + j * up) * size)
                hits = _hits(trees, points, start, Vector(-way), 2 * size)
                for (name, under), count in poked.items():
                    two = [h for h in hits if owners[h[1]] in (name, under)][:2]
                    if two and owners[two[0][1]] == name:
                        count[0] += 1
                    elif len(two) == 2 and owners[two[1][1]] == name and two[1][0] - two[0][0] < POKE_DEPTH * size \
                            and not two[0][2] and not two[1][2]:
                        count[1] += 1
                if not hits or owners[hits[0][1]] not in uncovered:
                    continue
                top = owners[hits[0][1]]
                below = next((h for h in hits if owners[h[1]] != top), None)
                if below is None:
                    continue
                uncovered[top] += 1
                if below[2] and not open_sheet[below[1]]:
                    shown = inside[top]
                    shown[solid[below[1]].name] = shown.get(solid[below[1]].name, 0) + 1
    for name in worn_names:
        holes = sum(inside[name].values())
        if holes > max(3, HOLE_SHARE * uncovered[name]):
            worst = max(inside[name], key=inside[name].get)
            notes.append(f"Without the piece {name} there is a hole: the inside of {worst} shows. "
                         "Make what lies under it complete and closed.")

    core_low = min((p[:, 2].min() for p, n in zip(points, owners) if n in found and not found[n]["over"]), default=low[2])
    if core_low - low[2] > STANDS * size:
        lowest = int(np.argmin([p[:, 2].min() for p in points]))
        feet = owners[lowest] or solid[lowest].name
        notes.append(f"The core ends {1000 * (core_low - low[2]):.0f} mm above the floor. Without {feet} the model hangs "
                     "in the air. If it is a figure, or stands on its core, carry the core on down: feet inside the "
                     "boots. Wheels, tassels and other parts that belong below the core can stay as they are.")
    for (name, under), (seen, through) in poked.items():
        if through > max(3, POKE_SHARE * (seen + through)):
            notes.append(f"{under} shows through the piece {name}. Build {name} with cover() from soft_details.py, "
                         "or make what is under it slimmer.")

    links = _links(points, trees, TOUCHING * size)
    weight = [found[n]["triangles"] if n in found and not found[n]["over"] else 0 for n in owners]
    whole = _groups(links, set(range(len(solid))), weight)
    loose_anyway = {k for g in whole[1:] for k in g}
    riders = {n: _worn_on(found, n) for n in worn_names}
    for name in worn_names:
        rest = {k for k in range(len(solid)) if owners[k] != name}
        for group in _groups(links, rest, weight)[1:]:
            lost = [solid[k].name for k in group if k not in loose_anyway and owners[k] not in riders[name]]
            if lost:
                notes.append(f"Without the piece {name}, {', '.join(sorted(lost)[:4])} hangs in the air. "
                             f"Join it to the core below {name}, or make it part of {name}.")
    return found, notes


def _worn_on(found: Dict[str, Any], name: str) -> Set[str]:
    """Return the pieces that rest on ``name``, directly or on something that does."""
    riders: Set[str] = set()
    while True:
        more = {n for n, e in found.items() if n not in riders and n != name and {name, *riders} & set(e["over"])}
        if not more:
            return riders
        riders |= more


def _hits(trees: Sequence[Any], points: Sequence[np.ndarray], start: Any, way: Any, reach: float) -> List[Tuple[float, int, bool]]:
    """Return the first hit on each object along a ray as (distance, object, seen from inside), nearest first."""
    out = []
    for k, tree in enumerate(trees):
        spot, normal, _, far = tree.ray_cast(start, way, reach)
        if spot is not None:
            out.append((far, k, normal.dot(way) > 0))
    return sorted(out)


def _links(points: Sequence[np.ndarray], trees: Sequence[Any], near: float) -> List[Tuple[int, int]]:
    lows, highs = [p.min(axis=0) - near for p in points], [p.max(axis=0) + near for p in points]
    links = []
    for a in range(len(points)):
        for b in range(a + 1, len(points)):
            if (lows[a] > highs[b]).any() or (lows[b] > highs[a]).any():
                continue
            if _near(points[a], trees[b], lows[b], highs[b], near) or _near(points[b], trees[a], lows[a], highs[a], near) \
                    or trees[a].overlap(trees[b]):
                links.append((a, b))
    return links


def _near(points: np.ndarray, tree: Any, low: np.ndarray, high: np.ndarray, near: float) -> bool:
    """Tell whether a point lies near a surface. Both parts need asking: a plate has points only at its corners."""
    from mathutils import Vector
    in_box = points[((points > low) & (points < high)).all(axis=1)]
    return any(tree.find_nearest(Vector(p), near)[0] is not None for p in in_box[:: max(1, len(in_box) // 400)])


def _groups(links: Sequence[Tuple[int, int]], members: Set[int], weight: Sequence[float]) -> List[Set[int]]:
    """Return the groups of ``members`` that hold together, the one with most of the core first."""
    left, groups = set(members), []
    near: Dict[int, Set[int]] = {}
    for a, b in links:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    while left:
        group, edge = set(), {left.pop()}
        while edge:
            group |= edge
            edge = {n for k in edge for n in near.get(k, ())} & left
            left -= edge
        groups.append(group)
    return sorted(groups, key=lambda g: (sum(weight[k] for k in g), len(g)), reverse=True)


# --- On a finished GLB, without Blender -----------------------------------------------------------------------------

class Glb(NamedTuple):
    doc: Dict[str, Any]
    data: bytes


def read_glb(path: Union[str, Path]) -> Glb:
    raw = Path(path).read_bytes()
    if raw[:4] != b"glTF" or len(raw) < 20:
        raise ValueError(f"{path} is not a GLB file")
    size = struct.unpack("<I", raw[12:16])[0]
    rest = raw[20 + size:]
    data = rest[8:8 + struct.unpack("<I", rest[:4])[0]] if len(rest) >= 8 else b""
    doc = json.loads(raw[20:20 + size])
    packed = PACKED & set(doc.get("extensionsUsed", []))
    if packed:
        raise ValueError(f"{path} is compressed with {', '.join(sorted(packed))}. Change the uncompressed model.glb, "
                         "then compress the result")
    return Glb(doc, data)


def write_glb(model: Glb, path: Union[str, Path]) -> None:
    text = json.dumps(model.doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    data = model.data + b"\0" * (-len(model.data) % 4)
    chunks = struct.pack("<I4s", len(text), b"JSON") + text
    if data:
        chunks += struct.pack("<I4s", len(data), b"BIN\0") + data
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)


def _piece_of(node: Dict[str, Any]) -> str:
    return (node.get("extras") or {}).get(TAG) or FIBERS.sub("", node.get("name", ""))


def list_pieces(model: Glb) -> Dict[str, Dict[str, Any]]:
    """Return every piece with what it is worn over, its nodes, materials and triangles. Untagged parts count alone."""
    doc, out = model.doc, {}
    for i, node in enumerate(doc.get("nodes", [])):
        if "mesh" not in node:
            continue
        over = str((node.get("extras") or {}).get(OVER, ""))
        entry = out.setdefault(_piece_of(node), dict(over=[w for w in over.split(",") if w], nodes=[], materials=[], triangles=0))
        entry["nodes"].append(i)
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            entry["triangles"] += doc["accessors"][prim.get("indices", prim["attributes"]["POSITION"])]["count"] // 3
            if "material" in prim and prim["material"] not in entry["materials"]:
                entry["materials"].append(prim["material"])
    return out


def _find(model: Glb, name: str) -> Dict[str, Any]:
    pieces = list_pieces(model)
    if name not in pieces:
        raise ValueError(f"no piece {name!r}. The model has: {', '.join(sorted(pieces))}")
    return pieces[name]


def remove(model: Glb, name: str) -> Glb:
    """Return the model without a piece and without the data only that piece used."""
    doc, gone = copy.deepcopy(model.doc), set(_find(model, name)["nodes"])
    if len(gone) == sum("mesh" in n for n in doc["nodes"]):
        raise ValueError(f"{name} is the only piece")
    for i in gone:  # a node may still carry others, so first only its mesh goes
        for key in ("mesh", "skin", "weights"):
            doc["nodes"][i].pop(key, None)
    for clip in doc.get("animations", []):  # without a mesh there is nothing left to morph
        clip["channels"] = [c for c in clip["channels"]
                            if not (c["target"].get("node") in gone and c["target"]["path"] == "weights")]
    joints = {i for skin in doc.get("skins", []) for i in [*skin["joints"], skin.get("skeleton")]}
    gone -= joints
    dropped: Set[int] = set()
    while True:
        empty = {i for i in gone - dropped if not set(doc["nodes"][i].get("children", [])) - dropped}
        if not empty:
            break
        dropped |= empty
    return _compact(Glb(_drop_nodes(doc, dropped), model.data))


def _drop_nodes(doc: Dict[str, Any], dropped: Set[int]) -> Dict[str, Any]:
    new = {old: k for k, old in enumerate(i for i in range(len(doc["nodes"])) if i not in dropped)}
    doc["nodes"] = [n for i, n in enumerate(doc["nodes"]) if i not in dropped]
    for holder, key in [(n, "children") for n in doc["nodes"]] + [(s, "nodes") for s in doc.get("scenes", [])]:
        if key in holder:
            holder[key] = [new[i] for i in holder[key] if i in new]
            if not holder[key]:
                del holder[key]
    for skin in doc.get("skins", []):
        skin["joints"] = [new[i] for i in skin["joints"]]
        if "skeleton" in skin:
            skin["skeleton"] = new[skin["skeleton"]]
    for clip in doc.get("animations", []):
        clip["channels"] = [c for c in clip["channels"] if c["target"].get("node") in new]
        for channel in clip["channels"]:
            channel["target"]["node"] = new[channel["target"]["node"]]
    if "animations" in doc:
        doc["animations"] = [a for a in doc["animations"] if a["channels"]]
        if not doc["animations"]:
            del doc["animations"]
    return doc


def _texture_slots(material: Any) -> Iterator[Dict[str, Any]]:
    """Yield every {"index": texture} in a material, extensions included."""
    if isinstance(material, dict):
        for key, value in material.items():
            if key.endswith("Texture") and isinstance(value, dict) and "index" in value:
                yield value
            elif key != "extras":
                yield from _texture_slots(value)


def _uses(doc: Dict[str, Any]) -> Iterator[Tuple[str, Dict[str, Any], str]]:
    """Yield every reference to a list of the document as (list name, holder, key), users before what they use."""
    for node in doc.get("nodes", []):
        for key, kind in (("mesh", "meshes"), ("skin", "skins")):
            if key in node:
                yield kind, node, key
        copies = (node.get("extensions") or {}).get("EXT_mesh_gpu_instancing", {}).get("attributes", {})
        for key in copies:
            yield "accessors", copies, key
    for mesh in doc.get("meshes", []):
        for prim in mesh["primitives"]:
            for holder in [prim["attributes"], *prim.get("targets", [])]:
                for key in holder:
                    yield "accessors", holder, key
            for key, kind in (("indices", "accessors"), ("material", "materials")):
                if key in prim:
                    yield kind, prim, key
            for choice in (prim.get("extensions") or {}).get("KHR_materials_variants", {}).get("mappings", []):
                yield "materials", choice, "material"
    for skin in doc.get("skins", []):
        if "inverseBindMatrices" in skin:
            yield "accessors", skin, "inverseBindMatrices"
    for clip in doc.get("animations", []):
        for sampler in clip["samplers"]:
            yield "accessors", sampler, "input"
            yield "accessors", sampler, "output"
    for material in doc.get("materials", []):
        for slot in _texture_slots(material):
            yield "textures", slot, "index"
    for texture in doc.get("textures", []):
        if "sampler" in texture:
            yield "samplers", texture, "sampler"
        for holder in [texture, *(texture.get("extensions") or {}).values()]:
            if "source" in holder:
                yield "images", holder, "source"
    for accessor in doc.get("accessors", []):
        sparse = accessor.get("sparse", {})
        for holder in (accessor, sparse.get("indices", {}), sparse.get("values", {})):
            if "bufferView" in holder:
                yield "bufferViews", holder, "bufferView"
    for image in doc.get("images", []):
        if "bufferView" in image:
            yield "bufferViews", image, "bufferView"


def _compact(model: Glb) -> Glb:
    """Drop everything that no node leads to any more, and close the gaps."""
    doc = model.doc
    for kind in ("meshes", "skins", "materials", "textures", "samplers", "images", "accessors", "bufferViews"):
        if kind not in doc:
            continue
        slots = [(holder, key) for k, holder, key in _uses(doc) if k == kind]
        kept = sorted({holder[key] for holder, key in slots})
        new = {old: k for k, old in enumerate(kept)}
        for holder, key in slots:
            holder[key] = new[holder[key]]
        doc[kind] = [doc[kind][i] for i in kept]
        if not doc[kind]:
            del doc[kind]
    data = bytearray()
    for view in doc.get("bufferViews", []):
        start = view.get("byteOffset", 0)
        data += b"\0" * (-len(data) % 4)
        view["byteOffset"], chunk = len(data), model.data[start:start + view["byteLength"]]
        data += chunk
    if data:
        doc["buffers"] = [{"byteLength": len(data)}]
    else:
        doc.pop("buffers", None)
    return Glb(doc, bytes(data))


def _array(model: Glb, index: int) -> Optional[np.ndarray]:
    """Return the values of a plain accessor, or None for the rare kinds that need more than reading."""
    accessor = model.doc["accessors"][index]
    if "sparse" in accessor or "bufferView" not in accessor:
        return None
    view = model.doc["bufferViews"][accessor["bufferView"]]
    kind = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}.get(accessor["componentType"], "u1"))
    width = {"SCALAR": 1, "VEC3": 3}.get(accessor["type"], 1)
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    step = view.get("byteStride", kind.itemsize * width)
    return np.ndarray((accessor["count"], width), kind, model.data, start, (step, kind.itemsize))


def _area(model: Glb, prim: Dict[str, Any], world: np.ndarray) -> float:
    """Return how much surface a primitive has at its size in the scene, so that a dense little knob does not pass for the main part."""
    points = _array(model, prim["attributes"]["POSITION"])
    order = _array(model, prim["indices"]) if "indices" in prim else None
    if points is None or prim.get("mode", 4) != 4 or ("indices" in prim and order is None):
        return 0.0
    order = np.arange(len(points)) if order is None else order.ravel()
    corners = (points.astype(float) @ world[:3, :3].T)[order[: len(order) // 3 * 3]].reshape(-1, 3, 3)
    return float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2)


def recolor(model: Glb, name: str, color: str, material: Optional[str] = None) -> Glb:
    """Return the model with one piece in another color, a hex value such as 7a1f1f.

    Changes the material that covers most of the piece, with its loose fibers and yarn; metal buttons on a coat keep
    theirs. ``material`` picks another one by name. Other pieces keep their color even if they shared the material.
    """
    if not re.fullmatch(r"#?[0-9a-fA-F]{6}", color):
        raise ValueError("the color must be six hex digits, such as 7a1f1f")
    srgb = np.array([int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]) / 255
    linear = [float(c) for c in np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)]
    entry, doc = _find(model, name), copy.deepcopy(model.doc)
    if not entry["materials"]:
        raise ValueError(f"the piece {name} has no material")
    names = {i: doc["materials"][i].get("name", str(i)) for i in entry["materials"]}
    if material is None:
        weight: Dict[int, float] = {}
        parents = _parents(doc)
        for i in entry["nodes"]:
            if FIBERS.search(doc["nodes"][i].get("name", "")):
                continue
            world = _world(doc, i, parents)
            for prim in doc["meshes"][doc["nodes"][i]["mesh"]]["primitives"]:
                if "material" in prim:
                    weight[prim["material"]] = weight.get(prim["material"], 0) + _area(model, prim, world)
        chosen = max(weight, key=weight.get) if weight else entry["materials"][0]
    else:
        chosen = next((i for i, n in names.items() if n == material), None)
        if chosen is None:
            raise ValueError(f"{name} has no material {material!r}, only {', '.join(sorted(names.values()))}")
    def stem(text: str) -> str:  # Wool, Wool_Plain and Wool_Fuzz are one material; Material and Material.001 are two
        return re.sub(r"_(Plain|Fuzz)(?=(\.\d+)?$)", "", text)
    family = {i for i, n in names.items() if stem(n) == stem(names[chosen])}
    copies = {}
    for i in sorted(family):
        fresh = copy.deepcopy(doc["materials"][i])
        look = fresh.setdefault("pbrMetallicRoughness", {})
        look["baseColorFactor"] = [*linear, look.get("baseColorFactor", [1, 1, 1, 1])[3]]
        if any(fresh.get("emissiveFactor", ())) and "emissiveTexture" not in fresh:
            fresh["emissiveFactor"] = linear
        doc["materials"].append(fresh)
        copies[i] = len(doc["materials"]) - 1
    for i in entry["nodes"]:  # a mesh shared with another piece must not change there
        mesh = copy.deepcopy(doc["meshes"][doc["nodes"][i]["mesh"]])
        for prim in mesh["primitives"]:
            prim["material"] = copies.get(prim.get("material"), prim.get("material"))
            if prim["material"] is None:
                del prim["material"]
        doc["meshes"].append(mesh)
        doc["nodes"][i]["mesh"] = len(doc["meshes"]) - 1
    return _compact(Glb(doc, model.data))


def _matrix(node: Dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = turn * np.array(node.get("scale", (1, 1, 1))), node.get("translation", (0, 0, 0))
    return out


def _parents(doc: Dict[str, Any]) -> Dict[int, int]:
    return {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", [])}


def _world(doc: Dict[str, Any], at: int, parents: Dict[int, int]) -> np.ndarray:
    """Return where a node stands in the scene, with everything it hangs from."""
    world = _matrix(doc["nodes"][at])
    while at in parents:
        at = parents[at]
        world = _matrix(doc["nodes"][at]) @ world
    return world


def replace(model: Glb, name: Optional[str], donor: Glb, donor_name: str) -> Glb:
    """Return the model with a piece swapped for one from another model, at the place it has there.

    Without a ``name`` the new piece is added and nothing goes.

    Both models need the same size and stance. A rigged model is refused: swap in the plain one, then rig that.
    """
    if model.doc.get("skins") or donor.doc.get("skins"):
        raise ValueError("this model is rigged. Replace the piece in the unrigged model.glb, then rig the result")
    old = _find(model, name) if name else dict(over=[])
    new, others = _find(donor, donor_name), [n for n in list_pieces(model) if n != name]
    if donor_name in others:
        raise ValueError(f"the model already has a piece {donor_name}")
    # A new piece is worn over what it was made over, as far as that is here.
    over = old["over"] if name else [w for w in new["over"] if w in others]
    parents, placed = _parents(donor.doc), []
    for i in new["nodes"]:
        world = _world(donor.doc, i, parents)
        node = {k: copy.deepcopy(v) for k, v in donor.doc["nodes"][i].items()
                if k not in ("children", "matrix", "translation", "rotation", "scale")}
        if not np.allclose(world, np.eye(4)):
            node["matrix"] = [float(x) for x in world.T.ravel()]
        node["extras"] = {**(node.get("extras") or {}), TAG: donor_name, OVER: ",".join(over)}
        placed.append(node)
    part = copy.deepcopy(donor.doc)
    part["nodes"] = placed
    part.pop("animations", None)
    part = _compact(Glb(part, donor.data))
    base = remove(model, name) if name else Glb(copy.deepcopy(model.doc), model.data)
    doc = base.doc
    for node in doc["nodes"]:  # what lay over the old piece lies over the new one
        extras = node.get("extras") or {}
        if name in str(extras.get(OVER, "")).split(","):
            extras[OVER] = ",".join(donor_name if n == name else n for n in extras[OVER].split(","))
    pad = -len(base.data) % 4
    shift = {kind: len(doc.get(kind, [])) for kind in
             ("meshes", "materials", "textures", "samplers", "images", "accessors", "bufferViews")}
    for kind, holder, key in list(_uses(part.doc)):
        holder[key] += shift[kind]
    for view in part.doc.get("bufferViews", []):
        view["byteOffset"] += len(base.data) + pad
    for kind in shift:
        if part.doc.get(kind):
            doc.setdefault(kind, []).extend(part.doc[kind])
    first = len(doc["nodes"])
    doc["nodes"].extend(part.doc["nodes"])
    doc["scenes"][doc.get("scene", 0)].setdefault("nodes", []).extend(range(first, len(doc["nodes"])))
    for key in ("extensionsUsed", "extensionsRequired"):
        both = sorted({*doc.get(key, []), *part.doc.get(key, [])})
        if both:
            doc[key] = both
    data = base.data + b"\0" * pad + part.data
    doc["buffers"] = [{"byteLength": len(data)}]
    return Glb(doc, data)


def _box(model: Glb, nodes: Sequence[int]) -> np.ndarray:
    """Return the lowest and highest corner of some nodes, as x, y and z of the builder (Z up)."""
    doc, corners, parents = model.doc, [], _parents(model.doc)
    for i in nodes:
        world = _world(doc, i, parents)
        for prim in doc["meshes"][doc["nodes"][i]["mesh"]]["primitives"]:
            index = prim["attributes"]["POSITION"]
            at = doc["accessors"][index]
            if "min" in at and "max" in at:
                ends = at["min"], at["max"]
            else:
                points = _array(model, index)
                if points is None:
                    raise ValueError("the points of this model cannot be read")
                ends = points.min(axis=0), points.max(axis=0)
            for pick in np.ndindex(2, 2, 2):
                corner = [ends[p][k] for k, p in enumerate(pick)]
                corners.append((world @ [*corner, 1.0])[:3])
    x, up, back = np.array(corners).T
    ours = np.stack([x, -back, up], axis=1)
    return np.stack([ours.min(axis=0), ours.max(axis=0)])


def standing_on(model: Glb, name: str, inside: bool = False) -> List[str]:
    """Return the pieces that rest on a piece, and what rests on those: the mug and the book on a table.

    With ``inside``, also what is worn over it and what lies wholly within it, such as its shelf or what is in a bag.
    Judged by bounding boxes, but for what is worn.
    """
    found = list_pieces(model)
    boxes = {n: _box(model, entry["nodes"]) for n, entry in found.items()}
    if name not in boxes:
        _find(model, name)
    carried, todo = [], [name]
    while todo:
        under = todo.pop()
        low, high = boxes[under]
        for other, (start, end) in boxes.items():
            if other == name or other in carried:
                continue
            shared = np.minimum(high, end)[:2] - np.maximum(low, start)[:2]
            held = (shared > 0.2 * np.minimum(end - start, high - low)[:2]).all() and high[2] - 0.03 < start[2] < high[2] + 0.02
            within = under in found[other]["over"] or (start > low - 0.02).all() and (end < high + 0.02).all()
            if held or inside and within:
                carried.append(other)
                todo.append(other)
    return sorted(carried)


def move(model: Glb, names: Union[str, Sequence[str]], by: Sequence[float] = (0, 0, 0), turn: float = 0.0) -> Glb:
    """Return the model with pieces moved by x, y and z metres and turned by degrees, seen from above, against the clock.

    Several pieces move as one, around the middle of the first. Axes are the builder's: Z up, front at -Y.
    """
    names = [names] if isinstance(names, str) else list(names)
    nodes = {i for n in names for i in _find(model, n)["nodes"]}
    doc = copy.deepcopy(model.doc)
    if doc.get("skins"):
        raise ValueError("this model is rigged. Move the piece in the unrigged model.glb, then rig the result")
    low, high = _box(model, _find(model, names[0])["nodes"])
    middle = np.array([(low[0] + high[0]) / 2, 0.0, -(low[1] + high[1]) / 2])
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    change = np.eye(4)
    change[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]  # glTF has Y up
    change[:3, 3] = middle - change[:3, :3] @ middle + [by[0], by[2], -by[1]]
    parents = _parents(doc)
    before = {i: _world(doc, i, parents) for i in range(len(doc["nodes"]))}
    after = {i: change @ w if i in nodes else w for i, w in before.items()}
    moved = {clip["target"].get("node") for a in doc.get("animations", []) for clip in a["channels"]}
    for i, node in enumerate(doc["nodes"]):
        above = parents.get(i)
        if i not in nodes and above not in nodes:
            continue
        if i in moved:
            raise ValueError("this piece is animated. Move it in the model without animation")
        for key in ("translation", "rotation", "scale"):
            node.pop(key, None)
        local = after[i] if above is None else np.linalg.inv(after[above]) @ after[i]
        square = local[:3, :3].T @ local[:3, :3]
        if np.abs(square - np.diag(np.diag(square))).max() > 1e-4 * np.diag(square).max():
            raise ValueError(f"{node.get('name', i)} hangs from a part that is stretched to one side, so it cannot be turned: move it without --turn")
        node["matrix"] = [float(x) for x in local.T.ravel()]
    return Glb(doc, model.data)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = argparse.ArgumentParser(description="List, add, move, remove, recolor or replace the pieces of a GLB.")
    todo = cli.add_subparsers(dest="todo", required=True)
    for command, extra in (("list", ()), ("move", ("piece", "output")), ("remove", ("piece", "output")), ("recolor", ("piece", "color", "output")),
                           ("replace", ("piece", "donor", "donor_piece", "output")),
                           ("add", ("donor", "donor_piece", "output"))):
        sub = todo.add_parser(command)
        for arg in ("model", *extra):
            sub.add_argument(arg)
        if command == "recolor":
            sub.add_argument("--material", help="recolor this material of the piece instead of its main one")
        if command == "move":
            sub.add_argument("--by", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "Z"), help="metres to the right, to the back and up")
            sub.add_argument("--turn", type=float, default=0.0, help="degrees around its middle, against the clock from above")
            sub.add_argument("--alone", action="store_true", help="leave what stands on or in it where it is")
    args = cli.parse_args(argv)
    try:
        model = read_glb(args.model)
        if args.todo == "list":
            for name, entry in list_pieces(model).items():
                over = f", over {' and '.join(entry['over'])}" if entry["over"] else ", core"
                looks = ", ".join(model.doc["materials"][i].get("name", str(i)) for i in entry["materials"])
                print(f"{name}{over}: {entry['triangles']:,} triangles; {looks}")
            return 0
        if Path(args.output).exists():
            raise ValueError(f"{args.output} exists already")
        loose = args.todo == "move" or args.todo == "remove" and not _find(model, args.piece)["over"]
        resting = standing_on(model, args.piece, inside=args.todo == "move") if loose else []
        if args.todo == "move":
            out = move(model, [args.piece, *([] if args.alone else resting)], args.by, args.turn)
            if resting:
                print(("Left where they were: " if args.alone else "Moved with it: ") + ", ".join(resting))
        elif args.todo == "remove":
            out = remove(model, args.piece)
            if resting:
                print("NOTE: these stood on it and now hang in the air: " + ", ".join(resting))
        elif args.todo == "recolor":
            out = recolor(model, args.piece, args.color, args.material)
        else:
            out = replace(model, args.piece if args.todo == "replace" else None, read_glb(args.donor), args.donor_piece)
        write_glb(out, args.output)
        print(f"Saved {args.output}")
        return 0
    except (OSError, ValueError) as problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
