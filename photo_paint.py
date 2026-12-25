"""Put a picture onto a scene that was built from it, piece by piece, and tell how well the two agree.

    def build():
        ...                                                   # shapes from photo_shapes.py, in ``with piece(...)``
        photo_paint.paint(view, "room.jpg", json.loads(Path("outlines.json").read_text()))

outlines.json draws each piece as the picture shows it, farthest first. null stands for something that does not
belong in the model, such as a person or a hand:

    {"pieces": [["Rug", {"outline": [[x, y], ...], "holes": []}], [null, {"outline": [...]}], ["Mug", {...}]]}

Every piece gets its own layer of the picture. Where another piece or something left out hides it, the layer
continues with the piece's own color and grain, so that a piece can be taken away or moved. A layer already holds
the light of the picture, so its material shows it as it is, without lighting it again (glTF: unlit).

A repainted picture agrees with itself whatever the shapes are. So the report judges the shapes by their outlines
("shape"), before any paint, and studio.py also renders from a step to the side, where wrong shapes show.
"""
from __future__ import annotations

import re
import struct
from functools import partial
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from photo_shapes import View, box_blur, inside, snap

# Lengths in pixels hold for a picture 2500 pixels across, and scale with it.
FULL_SIZE = 2500
EDGE_PIXELS = 44         # edges longer than this in the picture are cut, so that the layer follows perspective
FLAT_SHARE = 0.0015      # a surface this large a share of the picture may lend its grain to its hidden parts
MIN_FLAT = 1500          # pixels, for the same
LEFT_OUT_RIM = 5         # pixels
REACH = 6                # pixels a silhouette may move to meet its outline
LONG = 5                 # a surface this many times longer than wide, such as a skirting board, continues lengthwise
SWATCH = 512             # pixels across a sample of a surface's grain
GRAZING = 0.17           # sine of the angle to the line of sight below which the picture of a face is only a smear
UNFINISHED = 0.4         # share of a piece's faces in one flat color from which its hidden sides count as not built
MARGIN = 72              # pixels, at least, by which a layer runs on past the frame, so that no face straddles its edge
RAYS = 400_000           # rays followed at a time, which keeps the memory of a large photo small
NOBODY, LEFT_OUT = -1, -2
GOOD_SHAPE = 0.9
LAST: Dict[str, Any] = {}


class Hit(NamedTuple):
    owner: np.ndarray    # index of the object seen at each pixel, NOBODY where there is none
    reach: np.ndarray    # depth
    plane: np.ndarray    # which flat surface of the object, NOBODY for curved ones


def _orientation(path: Path) -> int:
    """Return how the camera was held: the Exif orientation, 1 to 8. Blender ignores it, other programs turn the picture."""
    data = Path(path).read_bytes()  # a TIFF may keep it at its very end
    at = -1
    if data[:2] == b"\xff\xd8":
        k = 2
        while k + 10 < len(data) and data[k] == 0xFF and data[k + 1] not in (0xD9, 0xDA):
            length = struct.unpack(">H", data[k + 2:k + 4])[0]
            if data[k + 1] == 0xE1 and data[k + 4:k + 10] == b"Exif\0\0":
                at = k + 10
                break
            k += 2 + length
    elif data[:4] in (b"II*\0", b"MM\0*"):
        at = 0
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP" and b"EXIF" in data:
        at = data.index(b"EXIF") + 8
        at += 6 if data[at:at + 6] == b"Exif\0\0" else 0
    elif data[:8] == b"\x89PNG\r\n\x1a\n" and b"eXIf" in data:
        at = data.index(b"eXIf") + 4
    order = {b"II": "<", b"MM": ">"}.get(data[at:at + 2]) if at >= 0 else None
    if order is None:
        return 1
    try:
        first = at + struct.unpack(order + "I", data[at + 4:at + 8])[0]
        for k in range(struct.unpack(order + "H", data[first:first + 2])[0]):
            tag, kind, _, value = struct.unpack(order + "HHIH", data[first + 2 + 12 * k:first + 12 + 12 * k])
            if tag == 0x0112 and kind == 3 and 1 <= value <= 8:
                return value
    except struct.error:  # a torn tag says nothing
        pass
    return 1


def _upright(pixels: np.ndarray, orientation: int) -> np.ndarray:
    if orientation >= 5:
        pixels = pixels.transpose(1, 0, 2)
    return {2: pixels[:, ::-1], 3: pixels[::-1, ::-1], 4: pixels[::-1], 6: pixels[:, ::-1], 7: pixels[::-1, ::-1],
            8: pixels[::-1]}.get(orientation, pixels)


def _display(light: np.ndarray) -> np.ndarray:
    """Turn linear light into the values that a picture file holds."""
    light = np.clip(light, 0, 1)
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)


def _read(path: Any) -> np.ndarray:
    """Return a picture as rows from the top, RGB 0 to 1, in its display colors."""
    import bpy
    image = bpy.data.images.load(str(Path(path).resolve()), check_existing=False)
    try:
        wide, high = image.size
        if not wide:
            raise ValueError(f"{path} is not a picture Blender can read")
        flat = np.empty(wide * high * 4, dtype=np.float32)
        image.pixels.foreach_get(flat)
        pixels = flat.reshape(high, wide, 4)[::-1, :, :3]
        if image.is_float:  # Blender holds pictures with 16 bits or more as linear light
            pixels = _display(pixels)
        return _upright(pixels, _orientation(Path(path))).astype(np.float32)
    finally:
        bpy.data.images.remove(image)


def _store(name: str, pixels: np.ndarray) -> Any:
    import bpy
    high, wide = pixels.shape[:2]
    image = bpy.data.images.new(name, wide, high, alpha=False)
    full = np.ones((high, wide, 4), dtype=np.float32)
    full[..., :3] = np.clip(pixels[::-1], 0, 1)
    image.pixels.foreach_set(full.ravel())
    image.update()
    image.pack()
    return image


def unlit(name: str, image: Any, mirrored: bool = False) -> Any:
    """A material that shows an image as it is. Blender exports this set of nodes as KHR_materials_unlit."""
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    kinds = ("OutputMaterial", "MixShader", "LightPath", "BsdfTransparent", "Emission", "TexImage")
    out, mix, path, clear, glow, tex = (nodes.new("ShaderNode" + kind) for kind in kinds)
    tex.image, tex.extension = image, "MIRROR" if mirrored else "EXTEND"
    links.new(tex.outputs["Color"], glow.inputs["Color"])
    links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(glow.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


# --- What the camera sees ------------------------------------------------------------------------------------------

def lit(name: str, image: Any, mirrored: bool = False, rough: float = 0.6, metal: float = 0.0, coat: float = 0.0,
        clear: float = 0.0, color: Optional[str] = None) -> Any:
    """A material that the lamps of the scene light. ``image`` holds colors without light; ``color`` replaces it.

    ``rough`` runs from 0, a mirror, to 1, felt. ``coat`` is varnish or a glossy film, ``clear`` lets light through.
    """
    import bpy
    from reference_paint import srgb_to_linear
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    face = nodes["Principled BSDF"].inputs
    face["Roughness"].default_value, face["Metallic"].default_value = rough, metal
    face["Coat Weight"].default_value, face["Coat Roughness"].default_value = coat, 0.05
    if clear:
        face["Alpha"].default_value = 1 - clear
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
    if color:
        rgb = np.array([int(color.lstrip("#")[k:k + 2], 16) for k in (0, 2, 4)]) / 255
        face["Base Color"].default_value = (*srgb_to_linear(rgb), 1)
    else:
        tex = nodes.new("ShaderNodeTexImage")
        tex.image, tex.extension = image, "MIRROR" if mirrored else "EXTEND"
        links.new(tex.outputs["Color"], face["Base Color"])
    mat.use_backface_culling = True
    return mat


def _check_looks(looks: Dict[str, Any], names: Sequence[str]) -> None:
    """Complain before anything is painted, not halfway."""
    known = {"rough", "metal", "coat", "clear", "color", "behind"}
    unbuilt = sorted(set(looks) - set(names))
    if unbuilt:
        raise ValueError(f"looks= names pieces that were not built: {', '.join(unbuilt)}")
    for name, look in looks.items():
        if look == "own":
            continue
        if not isinstance(look, dict) or set(look) - known:
            raise ValueError(f"looks= for {name} takes \"own\" or dict() with {', '.join(sorted(known))}, not {look!r}")
        for key, value in look.items():
            if key in ("color", "behind"):
                if not isinstance(value, str) or not re.fullmatch(r"#?[0-9a-fA-F]{6}", value):
                    raise ValueError(f"{key} of {name} must be six hex digits such as \"d9a520\", not {value!r}")
            elif not isinstance(value, Real) or not 0 <= value <= 1:
                raise ValueError(f"{key} of {name} must be a number from 0 to 1, not {value!r}")


def _scale(size: Sequence[int]) -> float:
    return max(size) / FULL_SIZE


def _to_outline(px: np.ndarray, out: np.ndarray, mask: np.ndarray, reach: float) -> np.ndarray:
    """Return how far each spot must move along ``out`` to reach the edge of the mask: never back, at most ``reach``."""
    high, wide = mask.shape
    far, going = np.zeros(len(px)), np.ones(len(px), dtype=bool)
    for step in np.arange(0.0, reach + 0.25, 0.5):
        c, r = np.floor(px + out * step).astype(int).T
        on = (c >= 0) & (r >= 0) & (c < wide) & (r < high)
        on[on] = mask[r[on], c[on]]
        going &= on | (step < 1)  # a spot on the edge itself may count as outside; a gap further on ends the way
        far[on & going] = step + 0.5
    return np.where(far > reach, 0.0, far)  # still inside after the whole way: this is no edge of the outline


def _longest_edge(size: Sequence[int]) -> float:
    return max(EDGE_PIXELS * _scale(size), 12)


def _even(px: np.ndarray, way: np.ndarray, far: np.ndarray, reach: float) -> np.ndarray:
    """Let neighbors on the same stretch of a silhouette move alike, so that a straight edge stays straight."""
    out = far.copy()
    for k in range(len(px)):
        near = (np.abs(px - px[k]).max(axis=1) < reach) & (way @ way[k] > 0.94)
        out[k] = np.median(far[near])
    return out


def _cut_fine(obj: Any, view: View, mask: Optional[np.ndarray], even: bool = False) -> None:
    """Apply the modifiers, cut long edges until each covers few pixels, and let the silhouette meet its outline.

    With ``even`` straight edges stay straight. Paint hides a ragged edge that real light would show.
    """
    import bmesh
    import bpy
    graph = bpy.context.evaluated_depsgraph_get()
    data = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    obj.modifiers.clear()
    old, obj.data = obj.data, data
    if not old.users:
        bpy.data.meshes.remove(old)
    bm = bmesh.new()
    bm.from_mesh(data)
    if not bm.faces:
        bm.free()
        return
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    place = np.array(obj.matrix_world)
    for _ in range(9):
        bm.verts.ensure_lookup_table()
        points = np.array([v.co for v in bm.verts]) @ place[:3, :3].T + place[:3, 3]
        edges = list(bm.edges)
        ends = np.array([[e.verts[0].index, e.verts[1].index] for e in edges])
        a, b = points[ends[:, 0]], points[ends[:, 1]]
        t = np.clip(np.einsum("ij,ij->i", view.eye - a, b - a) / (np.einsum("ij,ij->i", b - a, b - a) + 1e-18), 0, 1)
        away = np.linalg.norm(a + t[:, None] * (b - a) - view.eye, axis=1)
        long = np.linalg.norm(b - a, axis=1) * view.focal / np.maximum(away, 0.1) > _longest_edge(view.camera["picture"])
        if not long.any():
            break
        bmesh.ops.subdivide_edges(bm, edges=[e for e, cut in zip(edges, long) if cut], cuts=1, use_grid_fill=True)
        bm.verts.index_update()
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-6)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.verts.index_update()
    if mask is not None:
        # Only the silhouette moves, and only sideways: a thin sheet must stay above what it lies on.
        bm.normal_update()
        back = np.linalg.pinv(place[:3, :3])
        edge = []
        for v in bm.verts:
            at = place[:3, :3] @ np.array(v.co) + place[:3, 3]
            ray = at - view.eye
            normals = np.array([back.T @ np.array(f.normal) for f in v.link_faces]).reshape(-1, 3)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            depth = float(ray @ -view.out)
            if depth <= 0 or not len(normals):
                continue
            if len({bool(n @ ray < 0) for n in normals}) == 2:
                out = normals.sum(axis=0)
            elif v.is_boundary:  # the edge of an open sheet: away from its faces
                out = sum(at - (place[:3, :3] @ np.array(f.calc_center_median()) + place[:3, 3]) for f in v.link_faces)
            else:
                continue
            ray /= np.linalg.norm(ray)
            out -= (out @ ray) * ray
            if np.linalg.norm(out) > 1e-6:
                edge.append((v, at, out / np.linalg.norm(out) * depth / view.focal))  # one pixel sideways
        if edge:
            at, side = np.array([e[1] for e in edge]), np.array([e[2] for e in edge])
            px = view.see(at)
            way = view.see(at + side) - px
            fine = np.isfinite(px).all(axis=1) & np.isfinite(way).all(axis=1)
            way = np.where(fine[:, None], way / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None], 0.0)
            far = _to_outline(np.where(fine[:, None], px, -1.0), way, mask, max(REACH * _scale(view.camera["picture"]), 2.0))
            if even:
                far = _even(np.where(fine[:, None], px, -1e6), way, far, 3 * _longest_edge(view.camera["picture"]))
            for (v, _, one), steps in zip(edge, far):
                v.co = np.array(v.co) + back @ (one * steps)
    seen, drop = set(), []
    for f in bm.faces:
        key = frozenset(v.index for v in f.verts)
        if key in seen or f.calc_area() < 1e-11:
            drop.append(f)
        seen.add(key)
    bmesh.ops.delete(bm, geom=drop, context="FACES_ONLY")
    bm.to_mesh(data)
    bm.free()
    data.update()


class Solid(NamedTuple):
    obj: Any
    piece: str
    points: np.ndarray
    faces: List[Tuple[int, ...]]
    normals: np.ndarray
    centers: np.ndarray
    plane: np.ndarray            # per face
    planes: Dict[int, Tuple[np.ndarray, float]]


def _solid(obj: Any, piece: str) -> Solid:
    data, place, shaped = obj.data, np.array(obj.matrix_world), None
    if obj.modifiers:
        import bpy
        graph = bpy.context.evaluated_depsgraph_get()
        data = shaped = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    points = np.array([v.co for v in data.vertices]) @ place[:3, :3].T + place[:3, 3]
    faces = [tuple(p.vertices) for p in data.polygons]
    if shaped:
        bpy.data.meshes.remove(shaped)
    normals, centers, areas = np.zeros((len(faces), 3)), np.zeros((len(faces), 3)), np.zeros(len(faces))
    for k, f in enumerate(faces):
        q = points[list(f)]
        n = np.cross(q - q[0], np.roll(q, -1, axis=0) - q[0]).sum(axis=0)
        size = np.linalg.norm(n)
        normals[k], centers[k], areas[k] = n / max(size, 1e-15), q.mean(axis=0), size / 2
    if np.linalg.det(place[:3, :3]) < 0:
        normals = -normals
    key = np.c_[np.round(normals * 40), np.round(np.einsum("ij,ij->i", normals, centers) * 250)]
    _, label = np.unique(key, axis=0, return_inverse=True)
    label = label.ravel()
    share = np.bincount(label, areas) / max(areas.sum(), 1e-15)
    planes, plane = {}, np.full(len(faces), NOBODY)
    for k in np.flatnonzero(share > 0.03):
        mine = label == k
        n = normals[mine][0]
        planes[int(k)], plane[mine] = (n, float(n @ centers[mine][0])), k
    return Solid(obj, piece, points, faces, normals, centers, plane, planes)


def _look(solids: Sequence[Solid], view: View, pixels: np.ndarray) -> Hit:
    """Find what each pixel shows by following its ray."""
    from mathutils.bvhtree import BVHTree
    faces, who, surface, base = [], [], [], 0
    for k, s in enumerate(solids):
        faces += [tuple(i + base for i in f) for f in s.faces]
        who.append(np.full(len(s.faces), k))
        surface.append(s.plane)
        base += len(s.points)
    tree = BVHTree.FromPolygons(np.concatenate([s.points for s in solids]).tolist(), faces, epsilon=0.0)
    who, surface = np.concatenate(who), np.concatenate(surface)
    eye, cast, n = tuple(view.eye), tree.ray_cast, len(pixels)
    face, reach = np.full(n, NOBODY, dtype=np.int32), np.zeros(n, dtype=np.float32)
    for start in range(0, n, RAYS):
        rays = view.rays(pixels[start:start + RAYS] + 0.5)
        length = np.linalg.norm(rays, axis=1)
        for k, way in enumerate((rays / length[:, None]).tolist(), start):
            _, _, hit, away = cast(eye, way)
            if hit is not None:
                face[k], reach[k] = hit, away
        reach[start:start + RAYS] /= length
    seen = face >= 0
    return Hit(np.where(seen, who[face], NOBODY), reach, np.where(seen, surface[face], NOBODY))


def _drawn(outlines: Dict[str, Any], names: Sequence[str], picture: np.ndarray, sharp: bool, grown: bool, margin: int) -> np.ndarray:
    """Return which piece the outlines claim for each pixel. Later ones lie in front."""
    high, wide = picture.shape[:2]
    claim = np.full((high, wide), NOBODY)
    listed = [(n, o) for n, o in outlines.get("pieces", [])]
    unknown = sorted({n for n, _ in listed if n is not None} - set(names))
    if unknown:
        raise ValueError(f"The outlines name pieces that were not built: {', '.join(unknown)}")
    for name, drawn in listed:
        if any(np.ndim(r) != 2 or len(r) < 3 for r in (drawn["outline"], *drawn.get("holes", []))):
            raise ValueError(f"The outline of {name or 'something left out'} needs at least three [x, y] pixels")
        rings = [np.asarray(r, float) + margin for r in (drawn["outline"], *drawn.get("holes", []))]
        low = np.clip(np.floor(rings[0].min(axis=0)).astype(int) - 24, 0, (wide - 1, high - 1))
        top = np.clip(np.ceil(rings[0].max(axis=0)).astype(int) + 24, 1, (wide, high))
        x, y = np.meshgrid(np.arange(low[0], top[0]) + 0.5, np.arange(low[1], top[1]) + 0.5)
        mask = inside(np.stack([x.ravel(), y.ravel()], axis=1), rings).reshape(x.shape)
        if sharp and drawn.get("snap", True):
            moved = snap(mask, picture[low[1]:top[1], low[0]:top[0]], drawn.get("snap_pixels", 5))
            if 0.7 < moved.sum() / max(mask.sum(), 1) < 1.4:  # what is thinner than the reach would dissolve
                mask = moved
        if grown and name is not None:
            mask = box_blur(mask.astype(float), 1) > 0.01  # the blend at its edge belongs to the piece in front
        if name is None:
            mask = box_blur(mask.astype(float), max(round(LEFT_OUT_RIM * _scale((wide, high))), 2)) > 0.02  # its blurred edge does not belong to the model either
        claim[low[1]:top[1], low[0]:top[0]][mask] = LEFT_OUT if name is None else names.index(name)
    return claim


# --- Filling what is hidden ----------------------------------------------------------------------------------------

def spread(colors: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Fill the unknown pixels smoothly from the known ones, near ones first."""
    levels, c, w = [], colors * known[..., None], known.astype(np.float64)
    while min(w.shape) > 1 or max(w.shape) > 2:
        levels.append((c, w))
        c = np.pad(c, ((0, c.shape[0] % 2), (0, c.shape[1] % 2), (0, 0)))
        w = np.pad(w, ((0, w.shape[0] % 2), (0, w.shape[1] % 2)))
        c = c[::2, ::2] + c[1::2, ::2] + c[::2, 1::2] + c[1::2, 1::2]
        w = w[::2, ::2] + w[1::2, ::2] + w[::2, 1::2] + w[1::2, 1::2]
        much = np.maximum(w, 1.0)
        c, w = c / much[..., None], w / much
        if min(w.shape) == 1 and max(w.shape) <= 2:
            break
    full = np.broadcast_to((c.sum(axis=(0, 1)) / max(w.sum(), 1e-9)), c.shape) * (1 - np.minimum(w, 1))[..., None] + c
    for c, w in reversed(levels):
        high, wide = w.shape
        y, x = (np.arange(high) + 0.5) / 2 - 0.5, (np.arange(wide) + 0.5) / 2 - 0.5
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = (y - y0)[:, None, None], (x - x0)[None, :, None]
        ys, xs = (np.clip([y0, y0 + 1], 0, full.shape[0] - 1), np.clip([x0, x0 + 1], 0, full.shape[1] - 1))
        up = ((full[ys[0]][:, xs[0]] * (1 - fx) + full[ys[0]][:, xs[1]] * fx) * (1 - fy)
              + (full[ys[1]][:, xs[0]] * (1 - fx) + full[ys[1]][:, xs[1]] * fx) * fy)
        full = c + up * (1 - np.minimum(w, 1))[..., None]
    return full


class Swatch(NamedTuple):
    """A square of a surface's own look. ``across`` and ``along`` turn a place into a spot on it, in squares."""
    colors: np.ndarray
    grain: np.ndarray
    across: np.ndarray
    along: np.ndarray

    def spots(self, points: np.ndarray) -> np.ndarray:
        return np.stack([points @ self.across[:3] + self.across[3], points @ self.along[:3] + self.along[3]], axis=1)

    def look(self, points: np.ndarray) -> np.ndarray:
        """The grain at places on the surface. Every second square is mirrored, so that there are no seams."""
        uv = np.mod(self.spots(points), 2.0)
        ij = np.clip((np.where(uv > 1, 2 - uv, uv) * SWATCH).astype(int), 0, SWATCH - 1)
        return self.grain[ij[:, 1], ij[:, 0]]


def _swatch(view: View, plane: Tuple[np.ndarray, float], clean: np.ndarray, picture: np.ndarray) -> Optional[Swatch]:
    """Cut the largest fully visible square out of a flat surface, seen straight on."""
    normal, offset = plane
    first = np.cross(normal, (0, 0, 1.0) if abs(normal[2]) < 0.9 else (0, 1.0, 0))
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    ys, xs = np.nonzero(clean[::4, ::4])
    if len(xs) < 40:
        return None
    rays = view.rays(np.stack([xs, ys], axis=1) * 4.0 + 0.5)
    points = view.eye + rays * ((offset - view.eye @ normal) / (rays @ normal))[:, None]
    flat = np.stack([points @ first, points @ second], axis=1)
    high, wide = clean.shape
    grid = (np.arange(16) + 0.5) / 16 - 0.5
    gx, gy = (g.ravel() for g in np.meshgrid(grid, grid))
    rng = np.random.default_rng(0)
    best, chosen = 0.0, None  # the finest detail counts, and large squares repeat less
    order = rng.permutation(len(flat))[:400]
    for side in np.ptp(flat, axis=0).max() * np.array([0.5, 0.35, 0.25, 0.17, 0.12, 0.08, 0.05]):
        for k in order:
            square = np.outer(flat[k, 0] + gx * side, first) + np.outer(flat[k, 1] + gy * side, second) + normal * offset
            px = view.see(square)
            if not np.isfinite(px).all():
                continue
            c, r = px[:, 0].astype(int), px[:, 1].astype(int)
            if c.min() < 0 or r.min() < 0 or c.max() >= wide or r.max() >= high or not clean[r, c].all():
                continue
            across = min(np.ptp(px[:, 0]), np.ptp(px[:, 1]))
            if across > 40 and across / side ** 0.6 > best:
                best, chosen = across / side ** 0.6, (flat[k], side)
    if chosen is None:
        return None
    (u, v), side = chosen
    fine = (np.arange(SWATCH) + 0.5) / SWATCH - 0.5
    fx, fy = (g.ravel() for g in np.meshgrid(fine, fine))
    px = view.see(np.outer(u + fx * side, first) + np.outer(v + fy * side, second) + normal * offset) - 0.5
    colors = _between(picture, px).reshape(SWATCH, SWATCH, 3)
    soft = box_blur(colors, SWATCH // 10)
    return Swatch(colors - soft + colors.mean(axis=(0, 1)), colors - soft,
                  np.r_[first / side, 0.5 - u / side], np.r_[second / side, 0.5 - v / side])


def _between(picture: np.ndarray, px: np.ndarray) -> np.ndarray:
    high, wide = picture.shape[:2]
    x, y = np.clip(px[:, 0], 0, wide - 1.001), np.clip(px[:, 1], 0, high - 1.001)
    c, r = x.astype(int), y.astype(int)
    fx, fy = (x - c)[:, None], (y - r)[:, None]
    return ((picture[r, c] * (1 - fx) + picture[r, c + 1] * fx) * (1 - fy)
            + (picture[r + 1, c] * (1 - fx) + picture[r + 1, c + 1] * fx) * fy)


def _beside_nearer(first: Hit, k: int, by: int = 2) -> np.ndarray:
    """Where something nearer than object ``k`` is within ``by`` pixels: there its edge may show on ``k``."""
    high, wide = first.reach.shape
    out = np.zeros((high, wide), dtype=bool)
    mine = first.owner == k
    if not mine.any():
        return out
    r, c = np.nonzero(mine)
    for dy in range(-by, by + 1):
        for dx in range(-by, by + 1):
            y, x = np.clip(r + dy, 0, high - 1), np.clip(c + dx, 0, wide - 1)
            other = first.owner[y, x]
            out[r, c] |= (other != k) & (other != NOBODY) & (first.reach[y, x] < first.reach[r, c])
    return out


def _shrunk(mask: np.ndarray, by: int) -> np.ndarray:
    return box_blur(mask.astype(np.float64), by) > 0.999


def _lengthwise(layer: np.ndarray, part: np.ndarray, known: np.ndarray, hidden: np.ndarray, view: View, low: np.ndarray,
                solid: Solid, p: int) -> None:
    """Continue the lines that run along a long, narrow surface where it is hidden."""
    normal, offset = solid.planes[p]
    corners = solid.points[sorted({i for k in np.flatnonzero(solid.plane == p) for i in solid.faces[k]})]
    middle = corners.mean(axis=0)
    _, spans, axes = np.linalg.svd(corners - middle, full_matrices=False)
    along, across = axes[0], np.cross(normal, axes[0])
    length, width = np.ptp(corners @ along), np.ptp(corners @ across)
    if known.sum() < 200 or width < 1e-6 or length < LONG * width:
        return

    def place(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r, c = np.nonzero(mask)
        rays = view.rays(np.stack([c + low[0], r + low[1]], axis=1) + 0.5)
        points = view.eye + rays * ((offset - view.eye @ normal) / (rays @ normal))[:, None] - middle
        return r, c, points @ along, points @ across / width + 0.5 - (corners - middle).mean(axis=0) @ across / width
    bins = 48
    r, c, _, v = place(known)
    row = np.clip((v * bins).astype(int), 0, bins - 1)
    count = np.bincount(row, minlength=bins)
    if (count > 3).sum() < 6:
        return
    look = np.stack([np.bincount(row, part[r, c, k], bins) for k in range(3)], axis=1) / np.maximum(count, 1)[:, None]
    good = np.flatnonzero(count > 3)
    look = np.stack([np.interp(np.arange(bins), good, look[good, k]) for k in range(3)], axis=1)
    r, c, u, v = place(hidden)
    inside_it = (v > 0) & (v < 1) & (np.abs(u) < length)
    r, c, v = r[inside_it], c[inside_it], v[inside_it]
    spot = v * bins - 0.5
    layer[r, c] = np.stack([np.interp(spot, np.arange(bins), look[:, k]) for k in range(3)], axis=1)


# --- Painting ------------------------------------------------------------------------------------------------------

def _layer(k: int, solid: Solid, view: View, picture: np.ndarray, first: Hit, mine: np.ndarray,
           swatches: Dict[int, Swatch], clean_edges: bool, sure: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], np.ndarray]:
    """Return the layer of one object, where it lies in the picture, and the object's usual color."""
    high, wide = mine.shape
    px = view.see(solid.points)
    px = px[np.isfinite(px).all(axis=1)]
    ahead = ((solid.points - view.eye) @ -view.out) > 0.02
    if len(px) == 0:
        return np.zeros((0, 0, 3)), (0, 0), picture.mean(axis=(0, 1))
    low = np.zeros(2, int) if not ahead.all() else np.clip(np.floor(px.min(axis=0)).astype(int) - 3, 0, (wide, high))
    top = np.array([wide, high]) if not ahead.all() else np.clip(np.ceil(px.max(axis=0)).astype(int) + 3, 0, (wide, high))
    if (top - low).min() < 1:
        return np.zeros((0, 0, 3)), (0, 0), picture.mean(axis=(0, 1))
    box = np.s_[low[1]:top[1], low[0]:top[0]]
    seen, part = mine[box], picture[box]
    # A pixel or two beside another piece mix in its color, so they are no guide to what is hidden.
    source = next((c for c in (_shrunk(seen, by) for by in (5, 3, 2, 1)) if c.sum() > max(30, 0.3 * seen.sum())), seen)
    if not source.any():
        return np.zeros((0, 0, 3)), (0, 0), part.mean(axis=(0, 1))
    usual = np.median(part[source], axis=0)
    layer = spread(part, source)
    planes = first.plane[box]
    hidden = ~seen
    if swatches and hidden.any():
        every = 1 if hidden.sum() < 500_000 else 2
        ys, xs = np.nonzero(hidden[::every, ::every])
        spots = np.stack([xs * every + low[0], ys * every + low[1]], axis=1).astype(float)
        own = _look([solid], view, spots)
        surface = np.full((*hidden[::every, ::every].shape,), NOBODY)
        surface[ys, xs] = own.plane
        surface = np.repeat(np.repeat(surface, every, axis=0), every, axis=1)[:hidden.shape[0], :hidden.shape[1]]
        for p, swatch in swatches.items():
            here = hidden & (surface == p)
            known = source & (planes == p)
            if not here.any() or not known.any():
                continue
            smooth = spread(box_blur(part * known[..., None], 6) / np.maximum(box_blur(known.astype(float), 6), 1e-6)[..., None], known)
            r, c = np.nonzero(here)
            normal, offset = solid.planes[p]
            rays = view.rays(np.stack([c + low[0], r + low[1]], axis=1) + 0.5)
            points = view.eye + rays * ((offset - view.eye @ normal) / (rays @ normal))[:, None]
            layer[r, c] = smooth[r, c] + swatch.look(points)
    if hidden.any():
        for p, (normal, offset) in solid.planes.items():
            _lengthwise(layer, part, source & (planes == p), hidden, view, low, solid, p)
    if clean_edges and source is not seen:
        seen = seen & (_shrunk(seen, 1) | (np.abs(part - layer).max(axis=2) < 0.12) | sure[box])
    layer[seen] = part[seen]
    return np.clip(layer, 0, 1), (int(low[0]), int(low[1])), usual


def _dress(solid: Solid, view: View, layer: np.ndarray, corner: Tuple[int, int], usual: np.ndarray,
           swatches: Dict[int, Swatch], size: Tuple[int, int], made_of: Any = unlit, behind: Optional[str] = None) -> Tuple[float, float]:
    """Give the faces their places on the layer, and those the picture cannot show the surface's usual look.

    Returns the area of upright and upper faces that got one flat color, and that of all of them.
    """
    data, name = solid.obj.data, solid.obj.name
    to_eye = np.einsum("ij,ij->i", view.eye - solid.centers, solid.normals)
    px = view.see(solid.points)
    good = np.isfinite(px).all(axis=1) & (px >= 0).all(axis=1) & (px <= size).all(axis=1)
    in_view = np.array([good[list(f)].all() for f in solid.faces]) & bool(layer.size)
    # The far side of something round continues what the near side shows. That of a box has its own faces.
    on_layer = in_view & ((to_eye > 0) | (solid.plane == NOBODY))
    if behind:  # and with a known color there is no need to stretch the picture round the sides
        on_layer &= to_eye > GRAZING * np.linalg.norm(view.eye - solid.centers, axis=1)
    data.materials.clear()
    slots: Dict[Any, int] = {}

    def slot(key: Any, make: Any) -> int:
        if key not in slots:
            data.materials.append(make())
            slots[key] = len(data.materials) - 1
        return slots[key]
    for old in list(data.uv_layers):
        data.uv_layers.remove(old)
    uvs = data.uv_layers.new(name="Photo")
    flat = np.zeros((len(data.loops), 2), dtype=np.float32)
    index = np.zeros(len(solid.faces), dtype=np.int32)
    high, wide = layer.shape[:2]
    for k, polygon in enumerate(data.polygons):
        loops = np.arange(polygon.loop_start, polygon.loop_start + polygon.loop_total)
        ids = list(solid.faces[k])
        if on_layer[k]:
            index[k] = slot("layer", lambda: made_of(f"{name} photo", _store(f"{name} photo", layer)))
            flat[loops] = (px[ids] - corner) / (wide, high) * (1, -1) + (0, 1)
        elif int(solid.plane[k]) in swatches:
            swatch = swatches[int(solid.plane[k])]
            index[k] = slot(int(solid.plane[k]), lambda: made_of(f"{name} grain {solid.plane[k]}", _store(f"{name} grain {solid.plane[k]}", swatch.colors[::-1]), True))
            flat[loops] = swatch.spots(solid.points[ids])
        else:
            index[k] = slot("usual", lambda: made_of(f"{name} behind", None, color=behind) if behind else
                            made_of(f"{name} usual", _store(f"{name} usual", np.broadcast_to(usual, (4, 4, 3)))))
            flat[loops] = 0.5
    uvs.data.foreach_set("uv", flat.ravel())
    data.polygons.foreach_set("material_index", index)
    data.update()
    area = np.array([p.area for p in data.polygons]) * (solid.normals[:, 2] > -0.7)
    return 0.0 if behind else float(area[index == slots.get("usual", -1)].sum()), float(area.sum())


def _shapes(names: Sequence[str], owner: np.ndarray, claim: np.ndarray, listed: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Compare what each piece covers with its outline, leaving aside what the picture has and the model leaves out."""
    fair, out = claim != LEFT_OUT, {}
    for k, name in enumerate(names):
        if name in listed:
            ours, theirs = (owner == k) & fair, claim == k
            both = float((ours & theirs).sum())
            out[name] = dict(shape=round(both / max(float((ours | theirs).sum()), 1.0), 3), pixels=int(theirs.sum()),
                             extra=int((ours & ~theirs).sum()), missing=int((theirs & ~ours).sum()))
    return out


def paint(view: View, picture: Any, outlines: Dict[str, Any], sharp: bool = True, clean_edges: bool = True,
          colors: Any = None, looks: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Paint every mesh of the scene from the picture and return how well the shapes agree with the outlines.

    An edge pixel of a picture mixes the colors of both sides. With ``clean_edges`` the silhouettes of outlined pieces
    move by a few pixels until they meet their outlines, and what lies behind is cleaned of them: then no thin line stays
    behind when a piece is moved. Without it the shapes stay as they were built.

    ``colors`` is the picture without its light, from photo_light.without_light(). Then real lamps light the pieces and
    cast their shadows, and ``looks`` tells for each piece what it is made of, as lit() takes it: dict(rough=.9) for
    cloth, dict(metal=1, rough=.15, color="d9a520") for foil, whose picture shows its surroundings, not its color.
    behind="4a1f12" is the color of the faces that the picture does not show, where you know it: the back of a guitar.
    "own" leaves a piece the materials that it was built with, and so do parts built in ``with guessed():``.
    """
    import bpy
    from pieces import GUESSED, TAG
    pixels = _read(picture)
    plain = _read(colors) if colors is not None else pixels
    if plain.shape != pixels.shape:
        raise ValueError("The picture without light has another size than the picture")
    looks = looks or {}
    if looks and colors is None:
        raise ValueError("looks= needs colors=, the picture without its light")
    high, wide = pixels.shape[:2]
    if [wide, high] != list(view.camera["picture"]):
        raise ValueError(f"The camera belongs to a picture of {view.camera['picture']}, not {[wide, high]}")
    # Work on a wider picture whose border is unknown, so that everything runs on past the frame.
    margin = max(MARGIN, int(np.ceil(2.5 * _longest_edge((wide, high)))))
    pixels, plain = (np.pad(p, ((margin, margin), (margin, margin), (0, 0)), mode="edge") for p in (pixels, plain))
    high, wide = pixels.shape[:2]
    view = View(dict(view.camera, picture=[wide, high], lens=view.focal * 36.0 / wide))
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    if not meshes:
        raise ValueError("There is nothing to paint: build the shapes first")
    listed = {n for n, _ in outlines.get("pieces", [])} - {None}
    names = sorted({o.get(TAG, o.name) for o in meshes})
    _check_looks(looks, names)
    claim = _drawn(outlines, names, pixels, sharp, clean_edges, margin)
    for obj in meshes:
        name = obj.get(TAG, obj.name)
        # What has a color or materials of its own does not need to meet its outline to the pixel.
        own = colors is not None and (looks.get(name) == "own" or "color" in looks.get(name, {}) or GUESSED in obj)
        _cut_fine(obj, view, claim == names.index(name) if clean_edges and name in listed and not own else None, colors is not None)
    solids = [_solid(o, o.get(TAG, o.name)) for o in meshes if len(o.data.polygons)]
    if not solids:
        raise ValueError("There is nothing to paint: no mesh has faces")
    border = np.ones((high, wide), dtype=bool)
    border[margin:-margin, margin:-margin] = False
    claim[border] = LEFT_OUT
    x, y = np.meshgrid(np.arange(wide), np.arange(high))
    first = _look(solids, view, np.stack([x.ravel(), y.ravel()], axis=1).astype(float))
    first = Hit(*(a.reshape(high, wide) for a in first))
    of = np.array([names.index(s.piece) for s in solids] + [NOBODY])
    owner = of[first.owner]
    allowed = (claim == owner) | (claim == NOBODY)
    bare: Dict[str, np.ndarray] = {}
    for k, solid in enumerate(solids):
        look = looks.get(solid.piece, {})
        if look == "own" or solid.obj.get(GUESSED):
            continue
        behind = look.get("behind")
        made_of = unlit if colors is None else partial(lit, **{key: v for key, v in look.items() if key != "behind"})
        if "color" in look:
            solid.obj.data.materials.clear()
            solid.obj.data.materials.append(made_of(solid.obj.name + " color", None))
            solid.obj.data.polygons.foreach_set("material_index", np.zeros(len(solid.obj.data.polygons), dtype=np.int32))
            continue
        mine = (first.owner == k) & allowed
        clean = _shrunk(mine, 3)
        swatches = {}
        for p, plane in solid.planes.items():
            here = clean & (first.plane == p)
            if here.sum() > max(MIN_FLAT, FLAT_SHARE * wide * high):
                found = _swatch(view, plane, here, plain)
                if found is not None:
                    swatches[p] = found
        layer, corner, usual = _layer(k, solid, view, plain, first, mine, swatches, clean_edges, ~_beside_nearer(first, k))
        bare[solid.piece] = bare.get(solid.piece, 0) + np.array(_dress(solid, view, layer, corner, usual, swatches, (wide, high), made_of, behind))
    for mat in [m for m in bpy.data.materials if not m.users]:
        bpy.data.materials.remove(mat)  # what the pieces were built with
    shapes = _shapes(names, owner, claim, listed)
    real = np.s_[margin:-margin, margin:-margin]
    pixels, owner, claim = pixels[real], owner[real], claim[real]
    LAST.clear()
    LAST.update(lit=colors is not None, picture=pixels, owner=owner, claim=claim, names=names,
                report=dict(shapes=shapes, not_outlined=[n for n in names if n not in listed],
                            unfinished={n: round(float(a / t), 2) for n, (a, t) in sorted(bare.items()) if t > 0 and a > UNFINISHED * t},
                            empty=round(float((owner == NOBODY).mean()), 4)))
    return LAST["report"]


# --- Judging the finished render -----------------------------------------------------------------------------------

def _seen(rgb: np.ndarray) -> np.ndarray:
    """Oklab, lifted a little as by stray light: no eye sees a difference between two shades of black."""
    from reference_paint import srgb_to_linear
    lms = srgb_to_linear(rgb) @ np.array([[0.4122, 0.2119, 0.0883], [0.5363, 0.6807, 0.2817], [0.0514, 0.1074, 0.6300]])
    return np.cbrt(lms + 0.005) @ np.array([[0.2105, 1.9780, 0.0259], [0.7936, -2.4286, 0.7828], [-0.0041, 0.4506, -0.8087]])


def judge(render: Any, out: Any) -> Dict[str, Any]:
    """Compare a render from the camera with the picture.

    Saves a map in which wrong colors light up, and shapes.png beside it: red where a piece does not reach its
    outline, blue where it covers too much, magenta where one piece stands in another's place.
    """
    import bpy
    ours, theirs = _read(render), LAST["picture"]
    high, wide = ours.shape[:2]
    if abs(wide / high - theirs.shape[1] / theirs.shape[0]) > 0.02:
        raise ValueError("The render has other proportions than the picture")
    # The width fixes the scale and the middles agree, as in the camera. The heights may differ by part of a pixel.
    scale = theirs.shape[1] / wide
    r = np.clip(np.round(theirs.shape[0] / 2 + (np.arange(high + 1) - high / 2) * scale), 0, theirs.shape[0]).astype(int)
    c = np.round(np.arange(wide + 1) * scale).astype(int)
    total = np.pad(np.cumsum(np.cumsum(theirs, axis=0, dtype=np.float64), axis=1), ((1, 0), (1, 0), (0, 0)))
    small = (total[r[1:]][:, c[1:]] - total[r[:-1]][:, c[1:]] - total[r[1:]][:, c[:-1]] + total[r[:-1]][:, c[:-1]])
    small /= np.maximum(np.diff(r)[:, None] * np.diff(c)[None], 1)[..., None]
    middle = np.ix_(np.minimum((r[:-1] + r[1:]) // 2, theirs.shape[0] - 1), (c[:-1] + c[1:]) // 2)
    fair, owner = LAST["claim"][middle] != LEFT_OUT, LAST["claim"][middle]
    owner = np.where(owner == NOBODY, LAST["owner"][middle], owner)
    gap = np.linalg.norm(_seen(ours) - _seen(small), axis=2) * 100
    shapes = LAST["report"]["shapes"]
    worst = {}
    for k, name in enumerate(LAST["names"]):
        here = fair & (owner == k)
        if here.sum() > 20:
            worst[name] = round(float(gap[here].mean()), 2)
    glow = np.where(fair[..., None], np.clip(gap / 15, 0, 1)[..., None] * (1.0, 0.75, 0.3), (0.1, 0.1, 0.35))
    image = _store("difference", glow)
    image.filepath_raw, image.file_format = str(out), "PNG"
    image.save()
    bpy.data.images.remove(image)
    listed = np.isin(LAST["claim"], [k for k, n in enumerate(LAST["names"]) if n in shapes])
    ours_too = np.isin(LAST["owner"], [k for k, n in enumerate(LAST["names"]) if n in shapes]) & (LAST["claim"] != LEFT_OUT)
    wrong = LAST["owner"] != LAST["claim"]
    marks = theirs * 0.55
    marks[listed & wrong] = marks[listed & wrong] * 0.4 + np.array([0.6, 0.0, 0.0])
    marks[ours_too & wrong] = marks[ours_too & wrong] * 0.4 + np.array([0.0, 0.15, 0.6])
    image = _store("outlines", marks)
    image.filepath_raw, image.file_format = str(Path(out).with_name("shapes.png")), "PNG"
    image.save()
    bpy.data.images.remove(image)
    ranked = sorted(shapes.items(), key=lambda kv: kv[1]["shape"])
    return dict(LAST["report"], same_color=round(float((gap[fair] < 2.5).mean()), 4), mean_gap=round(float(gap[fair].mean()), 2),
                judged=round(float(fair.mean()), 4), color_gaps=dict(sorted(worst.items(), key=lambda kv: -kv[1])),
                redo=[n for n, s in ranked if s["shape"] < GOOD_SHAPE])
