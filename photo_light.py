"""Find the lamps of a photo and take their light and shadows out of it, so that real lamps can light the model.

    plain = [["Wall_Back", "Wall_Left"], "Floor"]  # the walls share one paint
    found = photo_light.find_lamps(view, "room.jpg", plain, ceiling=2.4)
    done = photo_light.without_light(view, "room.jpg", found["lights"], "room_colors.png", plain, white="Paper")

Build the whole room first, also the ceiling and the walls behind the camera: they throw light back. ``plain`` names
pieces of one even color, such as painted walls and a carpet. What varies on them is light, and that gives the lamps
away. The scene is rendered small, once for each place where a lamp could hang; light adds up, so a sum of those
pictures with the right strengths explains the photo.

Pass the same ``outlines`` as to photo_paint.paint(), so that people and hands in the photo are left aside.

One photo gives a good estimate, not a measurement. Mirrors, foil and screens show other things, not their own color:
give those a material of their own. A phone also evens out light and dark, so strengths are only roughly true.
"""
from __future__ import annotations

import math
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from photo_paint import _read, _store
from photo_shapes import View, box_blur, inside
from reference_paint import srgb_to_linear

SMALL = 240             # pixels across the pictures that are used to search
APART = 0.75            # metres between the places tried under the ceiling
PLACES = 9              # at most, along each side
MOST = 8                # lamps
WORTH = 0.05            # share of the misfit that one more lamp must remove
LEAST = 0.02            # and the misfit it must remove at least: below this only the noise is fitted
ODD = 0.15              # a spot that is off by more than this share is likely something else: a stain, a wrong edge
SPOTS = 4000            # pixels that are compared
SIZE = 0.15             # metres across a ceiling lamp, unless told
GRAY = 0.5              # color of a piece before its own is known
DARKEST = 0.12          # share of the usual light below which a spot tells nothing about its color
DIM = 0.5                # share of the usual light below which a color is held to what the lit part of its piece shows
WATTS = 100.0
BLOWN = 0.99             # linear light of a pixel that is as bright as a photo can hold
WHITE = 0.8             # share of the light that white paper and paint give back


class Shot(NamedTuple):
    light: np.ndarray    # what falls on each pixel, as a white surface would show it
    owner: np.ndarray    # index of the piece, or -1


def _linear(picture: Any, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Return a picture as linear light, made smaller by averaging."""
    full = srgb_to_linear(_read(picture))
    if size is None:
        return full
    wide, high = size
    rows = np.linspace(0, full.shape[0], high + 1).round().astype(int)
    columns = np.linspace(0, full.shape[1], wide + 1).round().astype(int)
    out = np.add.reduceat(np.add.reduceat(full, rows[:-1], axis=0), columns[:-1], axis=1)
    return out / (np.diff(rows)[:, None, None] * np.diff(columns)[None, :, None])


def _pieces() -> Tuple[List[Any], List[str]]:
    import bpy
    from pieces import TAG
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render and len(o.data.polygons)]
    if not meshes:
        raise ValueError("Build the shapes first: there is nothing for the light to fall on")
    return meshes, [o.get(TAG, o.name) for o in meshes]


@contextmanager
def _clay(view: View, size: Tuple[int, int], samples: int, colors: Dict[str, np.ndarray]) -> Iterator[Any]:
    """Dress every piece in one flat color and set the camera, and undo all of it afterward."""
    import bpy
    scene = bpy.context.scene
    meshes, names = _pieces()
    r = scene.render
    engine = r.engine
    r.engine = "CYCLES"
    c = scene.cycles
    kept = {(o, k): getattr(o, k) for o, keys in (
        (r, ("resolution_x", "resolution_y", "resolution_percentage", "filepath", "use_persistent_data")),
        (c, ("samples", "use_denoising", "device", "pixel_filter_type", "max_bounces", "diffuse_bounces")),
        (r.image_settings, ("file_format", "color_mode", "color_depth")),
        (scene, ("camera", "world"))) for k in keys}
    # Several objects may share one mesh, and an object may wear a material of its own over that of its mesh.
    shapes = {o.data.name_full: o.data for o in meshes}
    own = {n: (list(d.materials), np.array([p.material_index for p in d.polygons], dtype=np.int32)) for n, d in shapes.items()}
    worn = [[(k, slot.material) for k, slot in enumerate(o.material_slots) if slot.link == "OBJECT"] for o in meshes]
    hidden = [o for o in scene.objects if o.type == "LIGHT" and not o.hide_render]
    made: List[Any] = []
    clay: Dict[str, Any] = {}
    dark = None
    try:
        for name in set(names):
            mat = bpy.data.materials.new("clay " + name)
            mat.use_nodes = True
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            nodes.clear()
            out, matt = nodes.new("ShaderNodeOutputMaterial"), nodes.new("ShaderNodeBsdfDiffuse")
            matt.inputs["Color"].default_value = (*colors.get(name, np.full(3, GRAY)), 1)
            links.new(matt.outputs[0], out.inputs["Surface"])
            clay[name] = mat
        for data in shapes.values():
            data.materials.clear()
            data.materials.append(None)
        for o, name in zip(meshes, names):
            o.material_slots[0].link = "OBJECT"
            o.material_slots[0].material = clay[name]
        for lamp in hidden:
            lamp.hide_render = True
        data = bpy.data.cameras.new("photo light")
        data.sensor_fit, data.sensor_width, data.clip_start = "HORIZONTAL", 36.0, 0.01
        data.lens = view.camera["lens"]
        eye = bpy.data.objects.new("photo light", data)
        made += [eye]
        scene.collection.objects.link(eye)
        from mathutils import Matrix
        turn = np.stack([view.right, view.up, view.out], axis=1)
        eye.matrix_world = Matrix.Translation(view.eye.tolist()) @ Matrix(turn.tolist()).to_4x4()
        scene.camera = eye
        dark = world = bpy.data.worlds.new("dark")
        world.use_nodes = True
        world.node_tree.nodes["Background"].inputs[1].default_value = 0
        scene.world = world
        r.resolution_x, r.resolution_y, r.resolution_percentage = size[0], size[1], 100
        r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "OPEN_EXR", "RGB", "32"
        c.samples, c.use_denoising, c.pixel_filter_type = samples, True, "BOX"
        c.max_bounces = c.diffuse_bounces = 6
        r.use_persistent_data = True  # many pictures of the same shapes
        _graphics_card(c)
        yield scene
    finally:
        for (o, k), value in kept.items():
            setattr(o, k, value)
        r.engine = engine
        for lamp in hidden:
            lamp.hide_render = False
        for o in meshes:
            for slot in o.material_slots:
                slot.material, slot.link = None, "DATA"
        for n, data in shapes.items():
            data.materials.clear()
            for mat in own[n][0]:
                data.materials.append(mat)
            data.polygons.foreach_set("material_index", own[n][1])
        for o, mats in zip(meshes, worn):
            for k, mat in mats:
                o.material_slots[k].link = "OBJECT"
                o.material_slots[k].material = mat
        for o in made:
            data = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.cameras.remove(data)
        if dark:
            bpy.data.worlds.remove(dark)
        for mat in clay.values():
            bpy.data.materials.remove(mat)


def _graphics_card(cycles: Any) -> None:
    import bpy
    addon = bpy.context.preferences.addons.get("cycles")
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI") if addon else ():
        try:
            addon.preferences.compute_device_type = kind
            addon.preferences.get_devices()
        except TypeError:  # this Blender was built without it
            continue
        cards = [d for d in addon.preferences.devices if d.type == kind]
        if cards:
            for d in addon.preferences.devices:
                d.use = d.type == kind
            cycles.device = "GPU"
            return


def _render(scene: Any, lamps: Sequence[Dict[str, Any]], folder: str) -> np.ndarray:
    """Return what the camera sees by these lamps, in linear light."""
    import bpy
    made = []
    for lamp in lamps:
        data = bpy.data.lights.new("lamp", "AREA")
        data.shape, data.size, data.energy = "DISK", float(lamp.get("size", SIZE)), float(lamp.get("watts", WATTS))
        data.color = lamp.get("color", (1, 1, 1))
        o = bpy.data.objects.new("lamp", data)
        o.location = lamp["xyz"]
        o.visible_camera = False
        scene.collection.objects.link(o)
        made.append(o)
    scene.render.filepath = str(Path(folder) / "light.exr")
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        for o in made:
            data = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.lights.remove(data)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    try:
        image.colorspace_settings.name = next(n for n in ("Linear Rec.709", "Linear") if n in
                                              {i.identifier for i in image.colorspace_settings.bl_rna.properties["name"].enum_items} or n == "Linear")
        wide, high = image.size
        flat = np.empty(wide * high * 4, dtype=np.float32)
        image.pixels.foreach_get(flat)
        return flat.reshape(high, wide, 4)[::-1, :, :3].astype(np.float64)
    finally:
        bpy.data.images.remove(image)


def _seen(view: View, size: Tuple[int, int]) -> Tuple[np.ndarray, List[str]]:
    """Return which piece each pixel of a small picture shows."""
    from photo_paint import _look, _solid
    meshes, names = _pieces()
    solids = [_solid(o, n) for o, n in zip(meshes, names)]
    few = sorted(set(names))
    x, y = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    grown = View(dict(view.camera, picture=list(size)))
    owner = _look(solids, grown, np.stack([x.ravel(), y.ravel()], axis=1).astype(float)).owner.reshape(size[1], size[0])
    of = np.array([few.index(n) for n in names] + [-1])
    return of[owner], few


def _left_out(outlines: Optional[Dict[str, Any]], view: View, size: Tuple[int, int]) -> np.ndarray:
    """Where the photo shows something that the model leaves out, a little widened."""
    mask = np.zeros((size[1], size[0]), dtype=bool)
    x, y = np.meshgrid(np.arange(size[0]) + .5, np.arange(size[1]) + .5)
    spots = np.stack([x.ravel(), y.ravel()], axis=1)
    for name, drawn in (outlines or {}).get("pieces", []):
        if name is None:
            ring = np.asarray(drawn["outline"], float) * size[0] / view.camera["picture"][0]
            mask |= inside(spots, [ring]).reshape(mask.shape)
    return box_blur(mask.astype(float), max(1, round(size[0] / 250))) > 0.01


def _positive(square: np.ndarray, side: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Least squares with no value below 0, one value at a time."""
    x = start.copy()
    for _ in range(60):
        for k in range(len(x)):
            x[k] = max(0.0, x[k] + (side[k] - square[k] @ x) / max(square[k, k], 1e-15))
    return x


def _strengths(shots: np.ndarray, seen: np.ndarray, paint: np.ndarray, rounds: int = 25) -> Tuple[np.ndarray, float, float]:
    """Return the strength of each lamp, the misfit that counts, and how far off a usual spot is.

    ``shots`` holds a row for each lamp and ``seen`` the photo, for spots of plain surfaces; ``paint`` tells which color.
    """
    groups = [paint == k for k in np.unique(paint)]
    usual = shots.mean(axis=1, keepdims=True)
    even = shots / usual
    power, trust, off = np.full(len(shots), 1.0 / len(shots)), np.ones(len(seen)), np.zeros(len(seen))
    for _ in range(rounds):
        light = np.maximum(power @ even, 1e-9)
        shade = np.empty(len(seen))
        for mine in groups:
            shade[mine] = np.median(seen[mine] / light[mine])
        ratio = light * shade / seen
        off = np.log(ratio)
        # A few spots that are far off, such as the dark below a table, must not outweigh all others.
        trust = 1 / (np.sqrt(1 + (off / ODD) ** 2) * np.maximum(ratio, 0.3) ** 2)
        rows = even * shade / seen
        power = _positive((rows * trust) @ rows.T, (rows * trust).sum(axis=1), power)
        if not power.any():
            power[:] = 1.0 / len(power)
    return power / usual[:, 0], float((np.sqrt(1 + (off / ODD) ** 2) - 1).mean()), float(np.median(np.abs(off)))


def _choose(shots: np.ndarray, seen: np.ndarray, paint: np.ndarray, most: int) -> List[int]:
    """Pick the fewest lamps that explain the photo."""
    chosen: List[int] = []
    miss = math.inf
    while len(chosen) < min(most, len(shots)):
        now, k = min((_strengths(shots[[*chosen, k]], seen, paint, 8)[1], k) for k in range(len(shots)) if k not in chosen)
        if chosen and miss - now < max(LEAST, WORTH * miss):
            break
        chosen, miss = [*chosen, k], now
    while len(chosen) > 1:  # one that was picked early may not be needed beside those picked later
        now, k = min((_strengths(shots[[c for c in chosen if c != k]], seen, paint)[1], k) for k in chosen)
        if now - _strengths(shots[chosen], seen, paint)[1] > max(LEAST, WORTH * miss):
            break
        chosen.remove(k)
    return chosen


def _paints(plain: Sequence[Any], names: Sequence[str]) -> List[List[str]]:
    groups = [[p] if isinstance(p, str) else list(p) for p in plain]
    unknown = sorted({n for g in groups for n in g} - set(names))
    if unknown or not groups:
        raise ValueError(f"Name plain pieces that were built. Not found: {', '.join(unknown) or 'none given'}")
    return groups


def find_lamps(view: View, picture: Any, plain: Sequence[Any], ceiling: float, area: Optional[Sequence[float]] = None,
               most: int = MOST, size: float = SIZE, outlines: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return ``lights`` for camera.json, how well they explain the photo, and warnings.

    ``plain`` holds names, or lists of names that share one color. ``area`` is [left, front, right, back] of the ceiling
    in metres; without it the whole scene is searched.
    """
    meshes, names = _pieces()
    paints = _paints(plain, names)
    if area is None:
        points = np.concatenate([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in meshes])
        area = [*points.min(axis=0)[:2], *points.max(axis=0)[:2]]
    wide, high = view.camera["picture"]
    small = (SMALL, max(1, round(SMALL * high / wide)))
    photo = _linear(picture, small)
    owner, few = _seen(view, small)
    paint = np.full(owner.shape, -1)
    for k, group in enumerate(paints):
        paint[np.isin(owner, [few.index(n) for n in group])] = k
    gray = photo.mean(axis=2)
    use = (paint >= 0) & ~_left_out(outlines, view, small) & (gray > 1e-4)
    for way, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):  # an edge shows two things at once
        use &= np.roll(owner, way, axis) == owner
    if use.sum() < 200:
        raise ValueError("Too little of the plain pieces shows in the photo to find the lamps")
    rows, columns = np.nonzero(use)
    some = np.random.default_rng(0).permutation(len(rows))[:SPOTS]
    spots = rows[some], columns[some]
    seen, colors = gray[spots], paint[spots]
    height = ceiling - 0.02
    count = [int(np.clip(math.ceil((area[k + 2] - area[k]) / APART), 1, PLACES)) for k in (0, 1)]
    step = [(area[k + 2] - area[k]) / count[k] for k in (0, 1)]
    places = [(area[0] + step[0] * (i + .5), area[1] + step[1] * (j + .5)) for i in range(count[0]) for j in range(count[1])]
    with tempfile.TemporaryDirectory() as folder, _clay(view, small, 48, {}) as scene:
        def shoot(where: Sequence[Tuple[float, float]]) -> np.ndarray:
            return np.array([_render(scene, [dict(xyz=(*p, height), size=size)], folder).mean(axis=2)[spots] for p in where]) + 1e-9
        shots = shoot(places)
        # Behind a slanted wall a lamp lights nothing, whatever its strength.
        usual = np.median(shots, axis=1)
        inside_room = usual > 0.15 * np.median(usual)
        places, shots = [p for p, k in zip(places, inside_room) if k], shots[inside_room]
        chosen = _choose(shots, seen, colors, most)
        for shrink in (.4, .2, .1):  # look closer around each lamp that was found
            near = [(places[k][0] + step[0] * shrink * i, places[k][1] + step[1] * shrink * j) for k in chosen
                    for i, j in ((-1, 0), (1, 0), (0, -1), (0, 1))]
            power = _strengths(shots[chosen], seen, colors)[0]
            for a, k in enumerate(chosen):  # two lamps side by side may stand for one between them
                for c in range(a + 1, len(chosen)):
                    one, two = np.array(places[k]), np.array(places[chosen[c]])
                    if (np.abs(one - two) <= 1.5 * np.array(step)).all() and power[a] + power[c] > 0:
                        near.append(tuple((one * power[a] + two * power[c]) / (power[a] + power[c])))
            near = [p for p in near if area[0] < p[0] < area[2] and area[1] < p[1] < area[3]]
            places = [*(places[k] for k in chosen), *near]
            shots = np.concatenate([shots[chosen], shoot(near)]) if near else shots[chosen]
            chosen = _choose(shots, seen, colors, most)
    power, _, off = _strengths(shots[chosen], seen, colors)
    given = power * shots[chosen].mean(axis=1)
    # The lamps are white: how warm their light is stays in the colors of the picture.
    lights = [dict(xyz=[round(float(places[k][0]), 3), round(float(places[k][1]), 3), round(height, 3)], size=size, color=[1.0, 1.0, 1.0],
                   watts=round(float(p) * WATTS, 3)) for k, p, g in zip(chosen, power, given) if g > 0.02 * given.sum()]
    warnings = []
    if off > 0.12:
        warnings.append(f"The lamps leave the plain pieces off by {100 * off:.0f}%. Is there daylight, a lamp elsewhere, or a piece that is not plain?")
    if len(chosen) == most:
        warnings.append(f"All {most} lamps were used up; there may be more, or a wide light such as a window")
    return dict(lights=lights, off=round(off, 3), warnings=warnings)


def without_light(view: View, picture: Any, lights: Sequence[Dict[str, Any]], out: Any, plain: Sequence[Any] = (), white: Optional[str] = None,
                  samples: int = 128, outlines: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Save the photo as the colors of the things in it, and return ``lights`` with the strength that fits those colors.

    ``white`` names a piece that is white and matt, such as paper or white paint: it sets how bright all others are.
    Without it the whitest piece is taken for white.
    """
    if not lights:
        raise ValueError("Give at least one lamp, from find_lamps() or placed by hand")
    wide, high = view.camera["picture"]
    photo = _linear(picture)
    owner, few = _seen(view, (wide, high))
    paints = _paints(plain, few) if plain else []
    if white is not None and white not in few:
        raise ValueError(f"There is no piece {white!r} to take for white")
    # The studio gives a lamp without a color a warm one, but here all are taken for white.
    lights = [dict(dict(color=[1.0, 1.0, 1.0]), **lamp) for lamp in lights]
    seen = (owner >= 0) & ~_left_out(outlines, view, (wide, high))
    colors: Dict[str, np.ndarray] = {}
    size = (min(wide, 1600), round(min(wide, 1600) * high / wide))
    with tempfile.TemporaryDirectory() as folder:
        for step in range(3):  # light that bounces off a wall takes its color along, so go round a few times
            last = step == 2
            now = size if last else (400, round(400 * high / wide))
            with _clay(view, now, samples if last else 48, colors) as scene:
                shown = _render(scene, lights, folder)
            few_owner = owner if now == (wide, high) else _seen(view, now)[0]
            for k, name in enumerate(few):  # what falls on a piece is what it shows, over its color
                mine = few_owner == k
                shown[mine] /= colors.get(name, np.full(3, GRAY))
            light = _larger(shown, few_owner, owner)
            usual = float(np.median(light[seen]))
            told = seen & (light.mean(axis=2) > DARKEST * usual)
            share = np.where(told[..., None], photo / np.maximum(light, 1e-9), np.nan)
            # One piece sets the scale. A highlight or a blown out spot must not.
            parts = {n: told & (owner == k) for k, n in enumerate(few)}
            shades = {n: float(np.nanmedian(share[mine].max(axis=1))) for n, mine in parts.items() if mine.sum() > max(60, 2e-4 * seen.sum())}
            if white is not None and white not in shades:
                raise ValueError(f"Too little of {white!r} shows in the light to take it for white")
            if not shades:
                raise ValueError("These lamps light no piece that shows in the photo. Look at lights= and at how bright the photo is")
            top = shades[white] if white else max(shades.values())
            share = share * WHITE / top
            colors = {name: np.clip(np.nanmedian(share[owner == k], axis=0), 0.02, 0.9)
                      for k, name in enumerate(few) if (told & (owner == k)).any()}
    deep = seen & ~told  # too dark to tell: take the piece's usual color, and what the photo adds to it
    for k, name in enumerate(few):
        mine = deep & (owner == k)
        if mine.any() and name in colors:
            share[mine] = colors[name]
    share = np.where(np.isfinite(share), share, photo)
    near = max(3, round(wide / 320))
    lit = share.copy()
    # The lamps are an estimate. On an even surface whatever slowly varies in the photo itself is light, and what is
    # left is its grain. The edge of a shadow is sharp too, but with its light taken out only the grain stays: of the two
    # pictures the one that is more even there is right. Beside something left out, and in the dark, the surface goes on in its own color.
    for group in paints:
        known = [colors[n] for n in group if n in colors]
        if not known:
            continue
        shared = np.median(known, axis=0)
        for name in group:
            colors[name] = shared
            whole = owner == few.index(name)
            mine = whole & seen
            weight = np.maximum(box_blur(mine.astype(float), near), 1e-6)[..., None]
            grain, off = np.ones_like(share), np.full(owner.shape, np.inf)
            for shown in (photo, lit):
                slow = box_blur(shown * mine[..., None], near) / weight
                ratio = np.clip(shown / np.maximum(slow, 1e-6), 0.4, 2.5)
                # Judge by the surroundings: pixel by pixel this would pick the flatter one and wash the grain out.
                uneven = np.sqrt(box_blur(np.where(mine, np.log(ratio.mean(axis=2)), 0) ** 2, 2) / np.maximum(box_blur(mine.astype(float), 2), 1e-6))
                better = uneven < 0.9 * off
                grain[better], off[better] = ratio[better], uneven[better]
            share[whole] = shared
            share[mine] = (shared * grain)[mine]
    bright = light.mean(axis=2)
    for k, name in enumerate(few):
        # In a deep shadow a small error of the light is a large one of the color: nothing there is brighter than
        # the piece is where the light falls on it.
        mine = seen & (owner == k)
        lit, dim = mine & (bright > DIM * usual), mine & (bright <= DIM * usual)
        if lit.sum() > 200 and dim.any():
            most = float(np.percentile(share[lit].mean(axis=1), 80))
            share[dim] *= np.minimum(1, most / np.maximum(share[dim].mean(axis=1), 1e-6))[:, None]
    share = np.clip(share, 0, 0.95)
    from photo_paint import _display
    image = _store("colors", _display(share))
    image.filepath_raw, image.file_format = str(out), "PNG"
    image.save()
    import bpy
    bpy.data.images.remove(image)
    warnings = []
    judge = white or max(shades, key=shades.get)
    blown = float((photo[parts[judge]].max(axis=1) > BLOWN).mean())
    if blown > 0.2:
        warnings.append(f"{100 * blown:.0f}% of {judge} is blown out in the photo, so all colors come out too bright. "
                        "Name another white piece with white=, one that shows some shade")
        print("WARNING:", warnings[-1])
    scale = float(top / WHITE)
    return dict(lights=[dict(lamp, watts=round(lamp.get("watts", WATTS) * scale, 3)) for lamp in lights],
                colors={n: [round(float(v), 3) for v in c] for n, c in colors.items()}, untold=round(float(deep.sum() / max(seen.sum(), 1)), 3), warnings=warnings)


def _larger(small: np.ndarray, small_owner: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """Enlarge a picture of the light, each piece on its own: light must not run over an edge onto the next one."""
    from photo_paint import _between
    if small.shape[:2] == owner.shape:
        return small
    high, wide = owner.shape
    scale = np.array([small.shape[1] / wide, small.shape[0] / high])
    out = np.zeros((high, wide, 3))
    for k in np.unique(owner):
        rows, columns = np.nonzero(owner == k)
        near = small_owner == k
        if not near.any():
            near = np.ones_like(near)
        own = np.concatenate([small * near[..., None], near[..., None]], axis=2)
        got = np.empty((len(rows), 4))
        for a in range(0, len(rows), 1_000_000):
            spots = (np.stack([columns[a:a + 1_000_000], rows[a:a + 1_000_000]], axis=1) + .5) * scale - .5
            got[a:a + 1_000_000] = _between(own, spots)
        thin = got[:, 3] < 0.05
        out[rows, columns] = np.where(thin[:, None], small[near].mean(axis=0), got[:, :3] / np.maximum(got[:, 3:], 0.05))
    return out
