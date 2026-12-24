"""Paint a model with the colors of its reference views, part by part.

A model built from shapes has the right outline but flat color. Its reference pictures hold the wear,
dye changes and stitches that make cloth look real. This module projects them onto the points of the
model. Each part only accepts colors that resemble its own material, so a shape that does not line up
exactly with the picture does not pick up its neighbour's color.

Views are orthographic turnaround pictures at equal steps, front first, such as an image model can draw
from a single picture. The model stands upright, faces -Y, and needs a point about every pixel.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from detail import _set_tint, _shows_vertex_color, fit_under_white

LIKENESS = 0.09        # how far, in Oklab, a sample may be from the part's color before it counts for little
LIGHTNESS_SHARE = 0.4  # shading and wear change lightness freely, so it counts less than hue
MIN_FACING = 0.2       # surfaces seen at a steeper angle than this are smeared, so they are not sampled
VIEW_CHOICE = 6        # high powers let the most frontal view win instead of blurring all views together
MAX_SHIFT = 0.04       # a part may look for its place this far away, as a share of the figure's height
DEPTH_CELLS = 160      # the figure's height in cells of the visibility test
DEPTH_SLACK = 0.025    # points this share of the height behind the nearest surface still count as visible
OUTLINE_CELLS = 3      # how far inside the model's outline a pixel must lie to count without the mask
FILL_STEPS = 60
HUE_SHARE = 0.4        # the share of a spot's change in hue that is kept
MAX_STAIN = 3.0        # no spot gets paler or darker than its part by more than this factor
FIBER_POINTS = 7       # points per strand in detail.fibers()
TURN_MARGIN = 0.01      # the two ways round must differ by this share for the better one to be believed


class Part(NamedTuple):
    """One part of the model. ``color`` is its material's sRGB color, 0 to 1."""
    name: str
    points: np.ndarray
    normals: np.ndarray
    color: Tuple[float, float, float]
    edges: Optional[np.ndarray] = None


class Painted(NamedTuple):
    """Linear RGB per point of each part, the share of each part that the views showed, and their turn."""
    colors: Dict[str, np.ndarray]
    coverage: Dict[str, float]
    turn: int


def srgb_to_linear(rgb: Any) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0.0) + 0.055) / 1.055) ** 2.4)


def _oklab(rgb: np.ndarray) -> np.ndarray:
    lin = srgb_to_linear(rgb)
    lms = lin @ np.array([[0.4122214708, 0.2119034982, 0.0883024619],
                          [0.5363325363, 0.6806995451, 0.2817188376],
                          [0.0514459929, 0.1073969566, 0.6299787005]])
    lms = np.cbrt(np.maximum(lms, 0.0))
    return lms @ np.array([[0.2104542553, 1.9779984951, 0.0259040371],
                           [0.7936177850, -2.4285922050, 0.7827717662],
                           [-0.0040720468, 0.4505937099, -0.8086757660]])


def view_axes(azimuth: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return the picture's right direction and the direction toward the camera, for degrees from the front."""
    a = np.radians(azimuth)
    return np.array([np.cos(a), np.sin(a), 0.0]), np.array([np.sin(a), -np.cos(a), 0.0])


def figure_mask(image: np.ndarray, contrast: float = 0.10) -> np.ndarray:
    """Return which pixels show the figure rather than its plain or softly shaded backdrop."""
    h, w = image.shape[:2]
    margin = max(1, w // 40)
    left, right = image[:, :margin].mean(axis=1), image[:, -margin:].mean(axis=1)
    t = np.linspace(0, 1, w)[None, :, None]
    backdrop = left[:, None] * (1 - t) + right[:, None] * t
    # Hue and saturation tell a figure from its shadow, which only darkens the backdrop.
    ours, theirs = _oklab(image), _oklab(backdrop)
    apart = np.linalg.norm((ours - theirs) * [0.6, 1.6, 1.6], axis=2) > contrast
    # A face can have the backdrop's own color. It still counts, because the figure closes around it.
    reach = max(1, h // 170)
    closed = ~_shrink(~apart, reach)
    outside = _reachable_from_border(~closed)
    return apart | _shrink(~outside, reach)


def _reachable_from_border(open_: np.ndarray) -> np.ndarray:
    """Return the open pixels that connect to the border through other open pixels."""
    found = np.zeros_like(open_)
    found[[0, -1]], found[:, [0, -1]] = open_[[0, -1]], open_[:, [0, -1]]
    while True:
        before = int(found.sum())
        for axis in (0, 1):
            for flip in (False, True):
                f, o = (np.flip(m, axis) if flip else m for m in (found, open_))
                shape = [1, 1]
                shape[axis] = -1
                step = np.arange(1, f.shape[axis] + 1).reshape(shape)
                last_found = np.maximum.accumulate(np.where(f, step, 0), axis=axis)
                last_wall = np.maximum.accumulate(np.where(o, 0, step), axis=axis)
                spread = last_found > last_wall
                found = np.flip(spread, axis) if flip else spread
        if int(found.sum()) == before:
            return found


def find_figure(image: np.ndarray) -> Tuple[int, int, int, int]:
    """Return the left, top, right and bottom of the figure in front of its backdrop."""
    apart = figure_mask(image)
    h, w = apart.shape
    rows, cols = np.flatnonzero(apart.sum(axis=1) > 0.02 * w), np.flatnonzero(apart.sum(axis=0) > 0.02 * h)
    if not len(rows) or not len(cols):
        raise ValueError("No figure found: it does not stand out from the backdrop")
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def _shrink(mask: np.ndarray, times: int = 1) -> np.ndarray:
    """Drop the pixels at the mask's edge, which mix the figure with what is behind it."""
    for _ in range(times):
        p = np.pad(mask, 1, mode="edge")
        mask = mask & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask


def _reached_from_edge(free: np.ndarray) -> np.ndarray:
    """Return the free cells that connect to the edge of the grid through other free cells."""
    def fill_runs(cells: np.ndarray, open_cells: np.ndarray) -> np.ndarray:
        """Spread along every row at once: a run of free cells is reached if any of it is."""
        run = np.cumsum(~np.pad(open_cells, ((0, 0), (1, 0))), axis=None).reshape(len(cells), -1)[:, 1:]
        hit = np.bincount(run.ravel(), (cells & open_cells).ravel()) > 0
        return open_cells & hit[run]

    reached = free.copy()
    reached[1:-1, 1:-1] = False
    while True:
        grown = fill_runs(fill_runs(reached, free).T, free.T).T
        if (grown == reached).all():
            return reached
        reached = grown


def _sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    x, y = np.clip(x - 0.5, 0, w - 1.001), np.clip(y - 0.5, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    fx, fy = (x - i)[..., None], (y - j)[..., None]
    top = image[j, i] * (1 - fx) + image[j, i + 1] * fx
    return top * (1 - fy) + (image[j + 1, i] * (1 - fx) + image[j + 1, i + 1] * fx) * fy


class _View:
    """One picture, the placement of the model in it, and what the model hides from it."""

    def __init__(self, image: np.ndarray, azimuth: float, occluder: np.ndarray) -> None:
        self.image, self.lab = image, _oklab(image)
        self.across, self.toward = view_axes(azimuth)
        x, z = occluder @ self.across, occluder[:, 2]
        self.x0, self.z1 = float(x.min()), float(z.max())
        _, top, _, bottom = find_figure(image)
        mask = figure_mask(image)
        self.height = max(float(np.ptp(z)), 1e-9)
        self.cell = self.height / DEPTH_CELLS
        i, j = self._cells(occluder)
        nearest = np.full((i.max() + 3, j.max() + 3), -np.inf)
        np.maximum.at(nearest, (i + 1, j + 1), occluder @ self.toward)
        self.nearest = nearest
        # One scale for both directions, set by the height: stray hair or a scarf end changes the width.
        # The middle of the figure's area, not of its extent, then lines the two up sideways.
        self.per_metre = (bottom - top) / self.height
        shown = np.isfinite(nearest).sum(axis=1)
        middle = np.searchsorted(np.cumsum(shown), shown.sum() / 2) - 0.5
        columns = mask[top:bottom].sum(axis=0)
        middle_px = np.searchsorted(np.cumsum(columns), columns.sum() / 2) + 0.5
        self.origin = np.array([middle_px - middle * self.cell * self.per_metre, top], dtype=float)
        # A cream muzzle on a tan backdrop is missing from the mask. Well inside the model's own outline the
        # picture must show the figure, whatever its color.
        gaps = 3  # cells that the surface samples happened to miss
        covered = np.pad(np.isfinite(nearest), gaps)
        # Only holes with the figure all around them: the strip between two legs shows the backdrop.
        filled = covered | (~_shrink(~covered, gaps) & ~_reached_from_edge(~covered))
        inside = _shrink(filled, OUTLINE_CELLS)[gaps:-gaps, gaps:-gaps]
        h, w = mask.shape
        i = ((np.arange(w) + 0.5 - self.origin[0]) / self.per_metre / self.cell).astype(int) + 1
        j = ((np.arange(h) + 0.5 - self.origin[1]) / self.per_metre / self.cell).astype(int) + 1
        on = (i >= 0) & (i < inside.shape[0]), (j >= 0) & (j < inside.shape[1])
        body = np.zeros_like(mask)
        body[np.ix_(on[1], on[0])] = inside[np.ix_(i[on[0]], j[on[1]])].T
        self.solid = (_shrink(mask) | body).astype(float)[..., None]

    def _cells(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        i = ((points @ self.across - self.x0) / self.cell).astype(int)
        j = ((self.z1 - points[:, 2]) / self.cell).astype(int)
        return np.maximum(i, 0), np.maximum(j, 0)

    def pixels(self, points: np.ndarray) -> np.ndarray:
        place = np.stack((points @ self.across - self.x0, self.z1 - points[:, 2]), axis=1)
        return self.origin + place * self.per_metre

    def sees(self, points: np.ndarray) -> np.ndarray:
        i, j = self._cells(points)
        i, j = np.minimum(i + 1, self.nearest.shape[0] - 1), np.minimum(j + 1, self.nearest.shape[1] - 1)
        return points @ self.toward > self.nearest[i, j] - DEPTH_SLACK * self.height


def _likeness(lab: np.ndarray, target: np.ndarray) -> np.ndarray:
    apart = (lab - target) * [LIGHTNESS_SHARE, 1.0, 1.0]
    return np.exp(-(apart ** 2).sum(axis=-1) / LIKENESS ** 2)


def _find_shift(view: _View, pixels: np.ndarray, weight: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the small move, in pixels, that puts the part on the most pixels of its own color."""
    pick = np.linspace(0, len(pixels) - 1, min(len(pixels), 1500)).astype(int)
    steps = np.linspace(-MAX_SHIFT, MAX_SHIFT, 9) * view.height * view.per_metre
    best, move = -1.0, np.zeros(2)
    for dx in steps:
        for dy in steps:
            place = pixels[pick] + [dx, dy]
            near = 1.0 - 0.15 * np.hypot(dx, dy) / (MAX_SHIFT * view.height * view.per_metre)  # stay put unless it helps
            score = near * float((weight[pick] * _likeness(_sample(view.lab, *place.T), target)).sum())
            if score > best:
                best, move = score, np.array([dx, dy])
    return move


def _gather(part: Part, views: Sequence[_View]) -> Tuple[np.ndarray, np.ndarray]:
    """Return the weighted color sum and the weight per point of one part over all views."""
    total, weight = np.zeros((len(part.points), 3)), np.zeros(len(part.points))
    target = _oklab(np.asarray(part.color, dtype=float)[None])[0]
    for view in views:
        facing = part.normals @ view.toward
        idx = np.flatnonzero(facing > MIN_FACING)
        idx = idx[view.sees(part.points[idx])] if len(idx) else idx
        if not len(idx):
            continue
        frontal = facing[idx] ** VIEW_CHOICE
        pixels = view.pixels(part.points[idx])
        pixels = pixels + _find_shift(view, pixels, frontal, target)
        alike = _likeness(_sample(view.lab, *pixels.T), target)
        w = frontal * np.where(alike > 0.25, alike, 0.0) * (_sample(view.solid, *pixels.T)[:, 0] > 0.99)
        total[idx] += w[:, None] * srgb_to_linear(_sample(view.image, *pixels.T))
        weight[idx] += w
    return total, weight


def _fill(colors: np.ndarray, seen: np.ndarray, edges: Optional[np.ndarray]) -> np.ndarray:
    """Carry colors from the points that a view showed to their neighbours, then use the part's average."""
    known = seen.copy()
    out = np.where(known[:, None], colors, 0.0)
    if edges is not None and len(edges):
        a, b = np.asarray(edges, dtype=np.int64).T
        for _ in range(FILL_STEPS):
            if known.all():
                break
            count = np.bincount(a, known[b], len(out)) + np.bincount(b, known[a], len(out))
            new = ~known & (count > 0)
            if not new.any():
                break
            for k in range(3):
                near = np.bincount(a, out[b, k] * known[b], len(out)) + np.bincount(b, out[a, k] * known[a], len(out))
                out[new, k] = near[new] / count[new]
            known = known | new
    out[~known] = np.median(colors[seen], axis=0)
    return out


def paint_parts(parts: Sequence[Part], images: Sequence[np.ndarray], occluder: np.ndarray, turn: int = 0) -> Painted:
    """Color the points of ``parts`` from ``images``: sRGB arrays, 0 to 1, front view first.

    ``occluder`` is a dense sample of the whole model's surface. ``turn`` is 1 if the second view shows
    the model's +X side, -1 if it shows the -X side, and 0 to find out.
    """
    if not images:
        raise ValueError("Give at least the front view")
    step = 360.0 / len(images)
    tried = []
    for way in (turn,) if turn else (1, -1) if len(images) > 2 else (1,):
        views = [_View(np.asarray(im, dtype=float), way * k * step, occluder) for k, im in enumerate(images)]
        found = [_gather(part, views) for part in parts]
        # The right way round shows more of each part in its own color; small parts count as much as big ones.
        score = sum(float(np.mean(np.minimum(w, 1.0))) for _, w in found)
        tried.append((score, way, found))
    if len(tried) == 2 and abs(tried[0][0] - tried[1][0]) < TURN_MARGIN * max(tried[0][0], 1e-9):
        raise ValueError("Cannot tell which way the views turn: pass turn=1 or turn=-1")
    _, way, found = max(tried, key=lambda t: t[0])
    colors, coverage = {}, {}
    for part, (total, weight) in zip(parts, found):
        seen = weight > 1e-4
        coverage[part.name] = float(seen.mean()) if len(seen) else 0.0
        if not seen.any():
            colors[part.name] = np.tile(srgb_to_linear(part.color), (len(part.points), 1))
            continue
        colors[part.name] = _fill(total / np.maximum(weight, 1e-12)[:, None], seen, part.edges)
    return Painted(colors, coverage, way)


def _samples_on(points: np.ndarray, faces: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    a, b, c = points[faces.T]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not area.sum():
        return points
    pick = rng.choice(len(faces), count, p=area / area.sum())
    return (points[faces[pick]] * rng.dirichlet([1, 1, 1], count)[..., None]).sum(axis=1)


def _stain(colors: np.ndarray, usual: np.ndarray) -> np.ndarray:
    """Return how much paler or darker each point is than usual, with only part of its change in hue.

    Small slips in alignment show up as odd hues, while wear is mostly a change in lightness.
    """
    luma = np.array([0.2126, 0.7152, 0.0722])
    lightness = (np.maximum(colors @ luma, 1e-5) / max(float(usual @ luma), 1e-5))[:, None]
    hue = np.maximum(colors, 1e-5) / np.maximum(usual, 1e-5) / lightness
    return np.clip(lightness * hue ** HUE_SHARE, 1 / MAX_STAIN, MAX_STAIN)


def _within_white(colors: np.ndarray) -> np.ndarray:
    """Bring colors that are too pale down to 1 as a whole: capping red alone turns cream into mint."""
    return np.maximum(colors, 0.0) / np.maximum(colors.max(axis=1, keepdims=True), 1.0)


def _is_fibers(obj: Any) -> bool:
    return re.search(r"(\.fibers|_woolfibers)(\.\d+)?$", obj.name.lower()) is not None  # Blender may add .001


def _recolor_fibers(child: Any, obj: Any, shade: np.ndarray, palest: np.ndarray,
                    recolored: Dict[str, np.ndarray]) -> None:
    """Give each strand the shade of the spot it grows from. A material shared by several parts changes once."""
    if child.type != "MESH" or not _is_fibers(child):
        return
    attr, mat = child.data.color_attributes.get("Color"), child.active_material
    if attr is None or mat is None or "expected_tint" not in mat:
        return
    if len(child.data.vertices) % FIBER_POINTS:
        raise ValueError(f"{child.name} was not made by detail.fibers(): its strands cannot be told apart")
    from mathutils import kdtree
    tree = kdtree.KDTree(len(obj.data.vertices))
    for i, vert in enumerate(obj.data.vertices):
        tree.insert(vert.co, i)
    tree.balance()
    roots = [tree.find(child.data.vertices[k].co)[1] for k in range(0, len(child.data.vertices), FIBER_POINTS)]
    color = np.empty(4 * len(attr.data), dtype=np.float32)
    attr.data.foreach_get("color", color)
    color = color.reshape(-1, 4)
    if mat != obj.active_material and mat.name not in recolored:
        recolored[mat.name] = palest
        _set_tint(mat, np.minimum(np.asarray(mat["expected_tint"], dtype=float) * palest, 1.0))
    # Fibers that share their material with another part make up the difference in their own colors.
    even = palest / recolored.get(mat.name, palest)
    color[:, :3] = _within_white(color[:, :3] * np.repeat(shade[roots, :3], FIBER_POINTS, axis=0) * even)
    attr.data.foreach_set("color", color.ravel())


def load_views(path: Any, rows: int = 1, cols: int = 1) -> List[np.ndarray]:
    """Load a turnaround sheet with Blender and cut it into its views, front first."""
    import bpy
    image = bpy.data.images.load(str(path), check_existing=False)
    w, h = image.size
    pixels = np.empty(w * h * image.channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    rgb = pixels.reshape(h, w, image.channels)[::-1, :, :3].astype(np.float64)
    if image.is_float:  # Blender hands out 16-bit pictures as linear light, 8-bit ones as sRGB
        rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.maximum(rgb, 0.0) ** (1 / 2.4) - 0.055)
    bpy.data.images.remove(image)
    return [rgb[h * r // rows:h * (r + 1) // rows, w * c // cols:w * (c + 1) // cols]
            for r in range(rows) for c in range(cols)]


def paint_from_reference(objs: Sequence[Any], images: Sequence[np.ndarray], turn: int = 0) -> Dict[str, Any]:
    """Paint Blender meshes from reference views, in place, and return the share of each that was seen.

    Only parts whose material comes from ``material(vertex_color=True)`` are painted; metal, glass and
    other hard parts keep their own color. Fibers take the color of the part they grow from.
    """
    import bpy
    bpy.context.view_layer.update()  # or parts that were just moved would be painted where they used to be
    rng = np.random.default_rng(0)
    parts, occluder, painted_objs = [], [], []
    for obj in objs:
        if obj.type != "MESH" or not len(obj.data.polygons) or _is_fibers(obj):
            continue
        data = obj.data
        points = np.empty(3 * len(data.vertices), dtype=np.float32)
        data.vertices.foreach_get("co", points)
        turned = np.array(obj.matrix_world, dtype=float)
        points = points.reshape(-1, 3) @ turned[:3, :3].T + turned[:3, 3]
        data.calc_loop_triangles()
        faces = np.empty(3 * len(data.loop_triangles), dtype=np.int32)
        data.loop_triangles.foreach_get("vertices", faces)
        occluder.append(_samples_on(points, faces.reshape(-1, 3), 20000, rng))
        mat = obj.active_material
        if not _shows_vertex_color(mat) or "hex_color" not in mat:
            continue
        if obj.get("reference_painted"):
            raise ValueError(obj.name + " is already painted: paint once, as the last step, with all views together")
        normals = np.empty(3 * len(data.vertices), dtype=np.float32)
        data.vertices.foreach_get("normal", normals)
        normals = normals.reshape(-1, 3) @ np.linalg.inv(turned[:3, :3])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        edges = np.empty(2 * len(data.edges), dtype=np.int32)
        data.edges.foreach_get("vertices", edges)
        color = tuple(int(mat["hex_color"].lstrip("#")[k:k + 2], 16) / 255 for k in (0, 2, 4))
        parts.append(Part(obj.name, points, normals, color, edges.reshape(-1, 2)))
        painted_objs.append(obj)
    if not parts:
        raise ValueError("Nothing to paint: create the soft materials with material(vertex_color=True)")
    result = paint_parts(parts, images, np.concatenate(occluder), turn)

    by_material: Dict[Any, List[Any]] = {}
    for obj in painted_objs:
        by_material.setdefault(obj.active_material, []).append(obj)
    recolored: Dict[str, np.ndarray] = {}
    for mat, group in by_material.items():
        # A picture holds its own light, so its colors would be lit twice. The material keeps the color it
        # was given, and the picture says where the part is darker, paler or stained.
        usual = np.median(np.concatenate([result.colors[o.name] for o in group]), axis=0)
        shades = {}
        for obj in group:
            wear = np.empty(4 * len(obj.data.vertices), dtype=np.float32)
            obj.data.color_attributes["Color"].data.foreach_get("color", wear)
            wear = wear.reshape(-1, 4)[:, :3].astype(float)  # creases and weave from a soft finish
            stain = _stain(result.colors[obj.name], usual)
            shades[obj] = stain * wear / np.maximum(np.median(wear, axis=0), 1e-3)
        # Vertex colors can only darken, so the material takes the palest shade and they darken from there.
        # A soft finish raises the material to make up for its own dark creases, which are evened out above.
        tint = np.asarray(mat.get("given_tint", mat["expected_tint"]), dtype=float)
        mat["given_tint"] = list(tint)
        level = float(mat.get("map_level", 1.0))  # a texture tile darkens the part evenly: make up for it
        palest = np.percentile(np.concatenate(list(shades.values())), 98, axis=0) / level
        palest = np.minimum(palest, 1 / np.maximum(tint, 1e-4))
        _set_tint(mat, tint * palest)
        fitted = fit_under_white(np.concatenate(list(shades.values())) / level / palest)
        fitted = dict(zip(shades, np.split(fitted, np.cumsum([len(s) for s in shades.values()])[:-1])))
        for obj in group:
            shade = np.ones((len(obj.data.vertices), 4), dtype=np.float32)
            shade[:, :3] = fitted[obj]
            obj.data.color_attributes["Color"].data.foreach_set("color", shade.ravel())
            obj["reference_painted"] = True
            for child in obj.children:
                _recolor_fibers(child, obj, shade, palest * level, recolored)  # fibers have no tile
    return dict(turn=result.turn, coverage={k: round(v, 3) for k, v in result.coverage.items()})
