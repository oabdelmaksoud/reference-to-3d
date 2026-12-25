"""Run in a fresh background Blender process. See README.md."""
import bpy as b
import numpy as np
import colorsys, json, re, shutil, sys, runpy, math, struct
from pathlib import Path
from mathutils import Euler, Matrix, Vector

LOW_DISK_GB = 2.0
raw_args = sys.argv[sys.argv.index("--") + 1:]
render_id_map = False
shape_fit = None
render_turntable8 = False
render_light_sweep = False
match_view_arg = None
scene_camera = None  # the place a picture was taken from inside the scene, from scene_view.py
draft = False  # only the pictures asked for and no model, for tuning shapes and colors
keep_blend = False  # also save master.blend, which is as large as the model
final_size = 0  # longest side in pixels of the finished pictures; 0 keeps the quick proofs only
auto_rig_category = None
auto_rig_clips = None
pos_args = []
i = 0
while i < len(raw_args):
    tok = raw_args[i]
    if tok == "--id-map":
        render_id_map = True
    elif tok == "--turntable8":
        render_turntable8 = True
    elif tok == "--light-sweep":
        render_light_sweep = True
    elif tok.startswith("--match-view="):
        match_view_arg = tok.split("=", 1)[1]
    elif tok == "--match-view" and i + 1 < len(raw_args):
        match_view_arg = raw_args[i + 1]
        i += 1
    elif tok == "--camera" or tok.startswith("--camera="):
        if "=" not in tok:
            i += 1  # also accept "--camera camera.json"
        camera_file = tok.split("=", 1)[1] if "=" in tok else "".join(raw_args[i:i + 1])
        if not camera_file:
            raise ValueError("--camera needs the file that scene_view.py camera wrote")
        scene_camera = json.loads(Path(camera_file).read_text())
        missing = {"location", "azimuth", "elevation", "roll", "lens", "picture"} - set(scene_camera)
        if missing:
            raise ValueError(f"{camera_file} lacks {', '.join(sorted(missing))}")
    elif tok == "--fit" or tok.startswith("--fit="):
        if "=" not in tok:
            i += 1
        fit_file = Path(tok.split("=", 1)[1] if "=" in tok else (raw_args + [""])[i])
        shape_fit = json.loads(fit_file.read_text())
        if not {"id", "model", "cameras", "motion"} <= set(shape_fit):
            raise ValueError(f"{fit_file} was not made by shape_fit.py")
        render_turntable8 = True  # from the angles of the pictures, not in equal steps
    elif tok == "--auto-rig":
        if i + 1 < len(raw_args) and not raw_args[i + 1].startswith("-"):
            auto_rig_category = raw_args[i + 1]
            i += 1
        else:
            auto_rig_category = "auto"
    elif tok.startswith("--auto-rig="):
        auto_rig_category = tok.split("=", 1)[1]
    elif tok == "--draft":
        draft = True
    elif tok == "--blend":
        keep_blend = True
    elif tok.startswith("--final-size"):
        if "=" not in tok:
            i += 1  # also accept "--final-size 8192"
        final_size = int(tok.split("=", 1)[1] if "=" in tok else (raw_args + ["0"])[i])
        if not 800 <= final_size <= 16384:
            raise ValueError("--final-size must be between 800 and 16384 pixels")
    elif tok == "--clips" and i + 1 < len(raw_args):
        auto_rig_clips = [c.strip() for c in raw_args[i + 1].split(",") if c.strip()]
        i += 1
    elif tok.startswith("--clips="):
        auto_rig_clips = [c.strip() for c in tok.split("=", 1)[1].split(",") if c.strip()]
    else:
        pos_args.append(tok)
    i += 1

if draft and (final_size or keep_blend):
    raise ValueError("--draft makes no finished pictures and keeps no model: use --final-size and --blend in a full run")
source, dest = map(lambda s: Path(s).resolve(), pos_args[:2])
if not b.app.background:
    raise RuntimeError("Use a new background Blender process")
if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
    raise FileExistsError(f"{dest} exists already and is not empty: use a new output folder")
dest.mkdir(parents=True, exist_ok=True)  # a failed run may have left it empty
free_gb = shutil.disk_usage(dest).free / 1e9
if free_gb < LOW_DISK_GB:
    print(f"ADVICE: only {free_gb:.1f} GB of disk is free. Use --draft, and delete older runs or ask the user to make room.")
b.ops.wm.read_factory_settings(use_empty=True)
spec = {}
if source.suffix == ".py":
    # The builder may live anywhere: let it import the kit and the files beside it, and leave no caches behind.
    sys.dont_write_bytecode = True
    kit = Path(__file__).resolve().parent
    sys.path.insert(0, str(kit))
    sys.path.append(str(source.parent))  # last, so that a file there cannot replace a module of Python or Blender
    from toolbox import attach
    attach()  # tools of the user's own, for builders that import them
    hidden = sorted(p.name for p in source.parent.glob("*.py") if source.parent != kit and p != source and (kit / p.name).exists())
    if hidden:
        print("ADVICE:", ", ".join(hidden), "beside the builder has the name of a kit module, and the kit's is imported. Rename yours.")
    if shape_fit:
        import reference_paint
        if "scale" in shape_fit and all(c is None or "picture" in c.get("pixels", {}) for c in shape_fit["cameras"]):
            reference_paint.FIT = shape_fit  # the builder paints before its parts are fitted
        else:
            print("NOTE: this fit comes from an older version, so paint is placed without it. Run shape_fit.py again.")
    result = runpy.run_path(str(source))["build"](*pos_args[2:])
    if isinstance(result, dict):
        spec = result
elif source.suffix == ".glb":
    b.ops.import_scene.gltf(filepath=str(source))
else:
    raise ValueError("Expected a trusted builder.py or a GLB")


# Set so that a material shows about the color it was given: middle gray 119 renders near 119.
LAMP_LEVEL = 0.5
AMBIENT = 0.25


def is_fibers(obj):
    return re.search(r"(\.fibers|_WoolFibers)(\.\d+)?$", obj.name) is not None  # Blender may add .001


def measure():
    b.context.view_layer.update()
    graph = b.context.evaluated_depsgraph_get()
    points, solid, triangles, parts, heavy = [], [], 0, [], {}
    for obj in b.context.scene.objects:
        if obj.type != "MESH":
            continue
        ev = obj.evaluated_get(graph)
        mesh_data = ev.to_mesh()
        mesh_data.calc_loop_triangles()
        triangles += len(mesh_data.loop_triangles)
        heavy[obj.name] = len(mesh_data.loop_triangles)
        if len(mesh_data.vertices):
            xyz = np.empty((len(mesh_data.vertices), 3), dtype='f')
            mesh_data.vertices.foreach_get("co", xyz.ravel())
            matrix = np.asarray(ev.matrix_world, dtype='f')
            world = xyz @ matrix[:3, :3].T + matrix[:3, 3]
            points.extend([world.min(axis=0), world.max(axis=0)])
            if not is_fibers(obj):
                solid.append((float(world[:, 2].min()), obj.name))
        parts.append(obj.name)
        ev.to_mesh_clear()
    if not triangles or not all(math.isfinite(x) for p in points for x in p):
        raise ValueError("Empty or invalid bounds")
    low, high = [Vector([fn(axis) for axis in zip(*points)]) for fn in (min, max)]
    materials = sorted({m.name for o in b.context.scene.objects if o.type == "MESH" for m in o.data.materials if m})
    heaviest = dict(sorted(heavy.items(), key=lambda item: -item[1])[:8])
    return dict(materials=materials, parts=sorted(parts), triangles=triangles, heaviest=heaviest,
                floor=min(solid, default=(low[2], ""))[0], lowest=min(solid, default=(low[2], ""))[1], low=list(low), high=list(high))


HEAVY_PART, HEAVY_MODEL = 250_000, 1_500_000


def advice(found):
    """Return what to look at again in a model that exports without error."""
    height, below = found["high"][2] - found["low"][2], -found["floor"]  # loose fibers may reach below
    notes = []
    if .002 * height < below < .10 * height:
        notes.append(f"The lowest point, in {found.get('lowest') or 'the model'}, is {1000 * below:.1f} mm below the floor "
                     "(Z = 0): raise that part, or the whole model, by that much.")
    notes += [f"{name} has {count:,} triangles. " + (
                  "Use a lower fuzz." if ".fibers" in name else
                  "Give threads a larger stitch, other finishes a smaller part, and your own meshes fewer divisions.")
              for name, count in found["heaviest"].items() if count > HEAVY_PART]
    if found["triangles"] > HEAVY_MODEL:
        notes.append(f"The model has {found['triangles']:,} triangles: too many for most games. "
                     "quad_retopo_and_bake() in retopo_bake.py makes a light copy of one part at a time.")
    return notes


def inspect_export(path, expected):
    """Inspect the GLB itself for tint, packed ORM, translucency and double-sided flags."""
    with open(path, "rb") as stream:
        stream.seek(12)
        length, tag = struct.unpack("<I4s", stream.read(8))
        if tag != b"JSON":
            raise ValueError("Missing GLB JSON")
        doc = json.loads(stream.read(length))
    mats = {m["name"]: m for m in doc.get("materials", []) if "name" in m}
    mapped = {}
    for name, meta in expected.items():
        m = mats[name]
        pbr = m.get("pbrMetallicRoughness", {})
        if not np.allclose(pbr.get("baseColorFactor", [1] * 4)[:3], meta["tint"], atol=.00005):
            raise ValueError("Tint lost on " + name)
        if meta["alpha_mode"] == "BLEND" and m.get("alphaMode", "OPAQUE") != "BLEND":
            raise ValueError("Translucent alphaMode=BLEND lost on " + name)
        if meta["double_sided"] and not m.get("doubleSided", False):
            raise ValueError("doubleSided flag lost on " + name)
        if meta["textured"]:
            maps = [pbr["baseColorTexture"], m["normalTexture"],
                    pbr["metallicRoughnessTexture"], m["occlusionTexture"]]
            mapped[name] = [doc["textures"][t["index"]]["source"] for t in maps]
            if mapped[name][2] != mapped[name][3]:
                raise ValueError("Expected packed ORM on " + name)
    return mapped


def build_softbox_world():
    """Procedural 3-panel Cycles studio softbox HDRI so metals & glass catch crisp reflections."""
    world = b.data.worlds.new("StudioSoftbox")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.12, 0.10, 0.08, 1.0)
    e_mid = ramp.color_ramp.elements.new(0.45)
    e_mid.color = (0.30, 0.28, 0.26, 1.0)
    ramp.color_ramp.elements[-1].position = 0.85
    ramp.color_ramp.elements[-1].color = (0.86, 0.82, 0.76, 1.0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.42
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return world


def build_white_world():
    """Unlinked pure-white Cycles world for clean silhouette extraction in QA passes."""
    world = b.data.worlds.new("WhiteQA")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    # White for the camera only. If it also lit the model, every color would come out pale.
    ray = nt.nodes.new("ShaderNodeLightPath")
    level = nt.nodes.new("ShaderNodeMapRange")
    level.inputs["To Min"].default_value = AMBIENT
    level.inputs["To Max"].default_value = 1.0
    nt.links.new(ray.outputs["Is Camera Ray"], level.inputs["Value"])
    nt.links.new(level.outputs["Result"], bg.inputs["Strength"])
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return world


def parse_match_view(arg, spec_cfg):
    """Parse --match-view AZ,EL[,LENS|ortho] or builder spec['match_view']."""
    if arg:
        parts = [p.strip() for p in arg.split(",") if p.strip()]
        az = float(parts[0]) if len(parts) >= 1 else 0.0
        el = float(parts[1]) if len(parts) >= 2 else 0.0
        if len(parts) >= 3 and parts[2].lower() == "ortho":
            return dict(azimuth=az, elevation=el, ortho=True, lens=50.0)
        lens = float(parts[2]) if len(parts) >= 3 else 50.0
        return dict(azimuth=az, elevation=el, ortho=False, lens=lens)
    if isinstance(spec_cfg, dict):
        return dict(
            azimuth=float(spec_cfg.get("azimuth", 0.0)),
            elevation=float(spec_cfg.get("elevation", 0.0)),
            ortho=bool(spec_cfg.get("ortho", False)),
            lens=float(spec_cfg.get("lens", 50.0)),
        )
    return None


def fitted_to(source_glb, target_glb, focus=None):
    """Give a GLB the shape that shape_fit.py found. Return its new corners with everything in it, and where ``focus`` went."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from glb_shape import parts_of
    from pieces import read_glb, write_glb
    from shape_fit import apply_fit
    model = read_glb(source_glb)
    focus = None if focus is None else np.array(list(focus), dtype=float)
    old = parts_of(model) if focus is not None else []
    made = apply_fit(model, shape_fit)
    write_glb(made, target_glb)
    new = parts_of(made)
    corners = [f(axis=0) for p in new for f in (p.points.min, p.points.max)]
    nearest = None
    for a, c in zip(old, new):  # the close-up follows the spot of the surface that it was aimed at
        away = ((a.points - focus) ** 2).sum(axis=1)
        if len(away) and (nearest is None or away.min() < nearest[0]):
            nearest = away.min(), [float(v) for v in focus + c.points[away.argmin()] - a.points[away.argmin()]]
    return *([float(fn(c[k] for c in corners)) for k in range(3)] for fn in (min, max)), nearest and nearest[1]


if shape_fit and source.suffix == ".glb":
    fitted_to(source, dest / "model.glb")
    b.ops.wm.read_factory_settings(use_empty=True)
    b.ops.import_scene.gltf(filepath=str(dest / "model.glb"))
before = measure()
mapped = {}
if source.suffix == ".py":
    worn = {slot.material.name for o in b.context.scene.objects for slot in o.material_slots if slot.material}
    expected = {
        m.name: dict(
            tint=list(m["expected_tint"]),
            textured=bool(m.get("expected_maps")),
            alpha_mode=str(m.get("expected_alpha_mode", "OPAQUE")),
            double_sided=bool(m.get("expected_double_sided", False)),
        )
        for m in b.data.materials if "expected_tint" in m and m.name in worn  # meshes left over from a rebuild still count as users
    }
    if keep_blend and not shape_fit:
        b.ops.wm.save_as_mainfile(filepath=str(dest / "master.blend"), compress=True)
    path = str(dest / "model.glb")
    b.ops.export_scene.gltf(filepath=path, export_apply=True, export_format="GLB", export_extras=True,
                            export_cameras=False, export_lights=False)
    mapped = inspect_export(path, expected)
    if shape_fit:
        before["low"], before["high"], focus_now = fitted_to(path, path, spec.get("focus"))
        if focus_now:
            spec = {**spec, "focus": focus_now, "width": spec["width"] * shape_fit.get("times", 1.0)}
    b.ops.wm.read_factory_settings(use_empty=True)
    b.ops.import_scene.gltf(filepath=path)
    if keep_blend and shape_fit:  # the builder's own scene does not have the fitted shape
        b.ops.wm.save_as_mainfile(filepath=str(dest / "master.blend"), compress=True)

after = measure()
delta = max(abs(a - c) for k in ("low", "high") for a, c in zip(before[k], after[k]))
images = {im.name: list(im.size) for im in b.data.images if im.source == "FILE"}
fiber_faces = sum(len(o.data.polygons) for o in b.context.scene.objects
                  if o.type == "MESH" and is_fibers(o))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pieces import check_pieces  # noqa: E402

from scene_physics import check_support  # noqa: E402

from blender_images import render_with_outline  # noqa: E402

meshes = [o for o in b.context.scene.objects if o.type == "MESH"]
pieces, piece_notes = check_pieces(meshes)
if scene_camera:
    piece_notes += check_support(meshes)
report = dict(input_meshes=before, reopened=after, bounds_change=delta, images=images, texture_indices=mapped,
              ribbon_triangles=fiber_faces, pieces=pieces, advice=advice(after) + piece_notes)
(dest / "report.json").write_text(json.dumps(report, indent=2))
for note in report["advice"]:
    print("ADVICE:", note)
if before["materials"] != after["materials"] or before["triangles"] != after["triangles"] or before["parts"] != after["parts"] or delta > .0001:
    changed = [f"{k}: {len(before[k])} -> {len(after[k])}, now {sorted(set(after[k]) ^ set(before[k]))}"
               for k in ("materials", "parts") if before[k] != after[k]]
    if before["triangles"] != after["triangles"]:
        changed.append(f"triangles: {before['triangles']} -> {after['triangles']}")
    if delta > .0001:
        changed.append(f"bounds moved by {delta:.5f}")
    hint = (" A material used both with and without vertex colors is split on import: give shaded fibers "
            "their own material(vertex_color=True)." if before["materials"] != after["materials"] else "")
    raise ValueError("The exported file does not match the build. " + "; ".join(changed) + "." + hint)

if "fibers" in spec and fiber_faces != spec["fibers"] * 5:
    raise ValueError("Unexpected ribbon triangle count")
if "maps" in spec:
    n = spec["maps"]
    for key, minimum in (("color", n), ("normal", n // 2), ("orm", n // 2)):
        if not mapped or not any(k.split(".")[0] == key and min(v) >= minimum for k, v in images.items()):
            raise ValueError("Missing or undersized " + key + " map. Check the tile folder and mode.")

scene = b.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 24
try:
    import _cycles
    scene.cycles.use_denoising = bool(getattr(_cycles, "with_openimagedenoise", False))
except Exception:
    scene.cycles.use_denoising = False
scene.render.resolution_x = 800
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
try:
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    try:
        scene.view_settings.view_transform = "Filmic"
    except Exception:
        pass
photo = sys.modules.get("photo_paint")
photo = photo if photo is not None and photo.LAST else None
# The lamps found in a photo light its room: colors come out as in the photo only without a film look on top.
relit = bool(photo and photo.LAST["lit"]) or bool(scene_camera and scene_camera.get("relit"))
own_light = bool(photo) and not relit
if source.suffix == ".glb":  # a painted scene that was changed afterward still shows the light of its picture
    unlit = {m.name for m in b.data.materials if m.use_nodes and not any(n.type == "BSDF_PRINCIPLED" for n in m.node_tree.nodes)}
    shares = [0.0, 0.0]  # by area, since one new piece may bring more materials than a whole painted room has
    for o in b.context.scene.objects:
        if o.type == "MESH" and unlit:
            worn_by = [bool(slot.material) and slot.material.name in unlit for slot in o.material_slots] or [False]
            points = [o.matrix_world @ v.co for v in o.data.vertices]
            for p in o.data.polygons:
                first, *rest = (points[k] for k in p.vertices)
                area = sum(((a - first).cross(c - first) for a, c in zip(rest, rest[1:])), Vector()).length / 2
                shares[worn_by[min(p.material_index, len(worn_by) - 1)]] += area
    own_light = shares[1] > shares[0]
if own_light or relit:  # the layers already hold the finished colors of the picture
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
softbox_world = build_softbox_world()
white_world = build_white_world()
scene.world = softbox_world



def use_gpu():
    """Render on the graphics card if there is one, and tell whether that worked."""
    prefs = b.context.preferences.addons.get("cycles")
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI") if prefs else ():
        try:
            prefs.preferences.compute_device_type = kind
        except TypeError:  # this Blender was built without it
            continue
        prefs.preferences.refresh_devices()
        cards = [d for d in prefs.preferences.devices if d.type == kind]
        if cards:
            for device in prefs.preferences.devices:
                device.use = device.type == kind
            scene.cycles.device = "GPU"
            return True
    return False


def render_final(name, fill=False):
    """Render the present view once more at --final-size, with ``fill`` framed closely around the model.

    The proofs stay small and loosely framed: the QA limits fit them.
    """
    if not final_size:
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blender_images import frame_tightly, render_in_tiles
    cycles, r = scene.cycles, scene.render
    settings = ("samples", "device", "use_adaptive_sampling", "adaptive_threshold")
    before_final = {key: getattr(cycles, key) for key in settings}
    # An 8K picture holds about a hundred times the pixels of a proof, so each needs fewer samples.
    cycles.samples, cycles.use_adaptive_sampling, cycles.adaptive_threshold = 32, True, 0.05
    use_gpu()
    ratio, lens = r.resolution_y / r.resolution_x, (cam.data.lens, cam.data.shift_x, cam.data.shift_y)
    if fill:
        b.context.view_layer.update()
        to_cam = cam.matrix_world.inverted()
        spots = [to_cam @ (o.matrix_world @ Vector(c)) for o in scene.objects if o.type == "MESH" and o != floor
                 for c in o.bound_box]
        slopes = [(s.x / -s.z, s.y / -s.z) for s in spots]
        view, cam.data.shift_x, cam.data.shift_y, ratio = frame_tightly(
            [min(s[k] for s in slopes) for k in (0, 1)], [max(s[k] for s in slopes) for k in (0, 1)])
        cam.data.lens = cam.data.sensor_width / view
    longest = final_size / max(1.0, ratio)
    render_in_tiles(scene, dest / f"{name}_final.png", round(longest), round(longest * ratio))
    cam.data.lens, cam.data.shift_x, cam.data.shift_y = lens
    for key, value in before_final.items():
        setattr(cycles, key, value)


lo, hi = map(Vector, (after["low"], after["high"]))
center = (lo + hi) / 2
size = (hi - lo).length


def aim(obj, target=center):
    obj.rotation_euler = (target - obj.location).to_track_quat('-Z', 'Y').to_euler()


b.ops.mesh.primitive_plane_add(size=200 * size, location=(center.x, center.y, lo.z))
floor = b.context.object
floor_mat = b.data.materials.new("Studio")
floor_mat.use_nodes = True
floor_bs = floor_mat.node_tree.nodes.get("Principled BSDF").inputs
floor_bs["Base Color"].default_value = (.57, .52, .45, 1.0)
floor_bs["Roughness"].default_value = 0.88
floor.data.materials.append(floor_mat)


def interior_lamps(eye):
    """Light a scene from inside: the builder's spec["lights"], or one soft lamp under the ceiling above ``eye``.

    A light is dict(xyz=..., size=metres), with optional watts, color and target (straight down without one).
    """
    # A gray floor shows its own brightness at about pi watts for each square metre.
    enough = math.pi * max((hi.x - lo.x) * (hi.y - lo.y), 1e-6)
    wide = 0.5 * min(hi.x - lo.x, hi.y - lo.y)
    b.context.view_layer.update()
    # Look up from two spots: a shelf or a beam over one of them is not the ceiling.
    hits = [scene.ray_cast(b.context.evaluated_depsgraph_get(), Vector((*spot, eye[2])), Vector((0, 0, 1)))
            for spot in (eye[:2], center[:2])]
    top = max(hit[1].z if hit[0] else hi.z for hit in hits)
    given = spec.get("lights") or scene_camera.get("lights") or [dict(xyz=(center.x, center.y, top - 0.03 * (top - lo.z)), size=wide)]
    made = []
    for light in given:
        b.ops.object.light_add(type="AREA", location=Vector(light["xyz"]))
        lamp = b.context.object
        lamp.data.energy = float(light.get("watts", enough / len(given)))
        lamp.data.size = float(light.get("size", wide))
        lamp.data.color = light.get("color", (1.0, 0.97, 0.93))
        lamp.visible_camera = False
        aim(lamp, Vector(light.get("target", Vector(light["xyz"]) - Vector((0, 0, 1)))))
        made.append(lamp)
    if relit:  # so that a changed copy of the model can be rendered in the same light
        (dest / "camera_lit.json").write_text(json.dumps(dict(scene_camera, lights=given, relit=True), indent=1))
    return made


STEP_ASIDE = 0.35  # metres


def render_around(view):
    """Render around_left.png, around_far.png and around_right.png: the scene from the sides its photo does not show."""
    graph, eye = b.context.evaluated_depsgraph_get(), Vector(view["location"])
    middle = Vector((center.x, center.y, lo.z + 0.15 * (hi.z - lo.z)))
    eye.z = max(eye.z, lo.z + 0.6 * (hi.z - lo.z))
    out = Vector((eye.x - middle.x, eye.y - middle.y, 0.0))
    away = 0.5 * size
    out = out.normalized() if out.length > 1e-6 else Vector((0, -1, 0))
    r = scene.render
    r.resolution_x, r.resolution_y = 1280, 720
    cam.data.lens = min(view["lens"], 20.0)
    sides = [Vector(v) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1))]

    def look(spot, way):
        hit = scene.ray_cast(graph, spot, way)
        return (hit[1] - spot).length if hit[0] else math.inf, hit[0] and hit[2].dot(way) > 0

    walled = [look(eye, way)[0] < math.inf for way in sides]

    def is_free(spot):
        """Whether a camera can stand there: in the same room as the photo's, not in a cupboard and not close to a wall."""
        seen = [look(spot, way) for way in sides]
        return (all(far < math.inf or not wall for (far, _), wall in zip(seen, walled))
                and min(far for far, _ in seen) > 0.15 and sum(inside for _, inside in seen) < 3)

    for name, turn in (("left", -90), ("far", 180), ("right", 90)):
        way = Matrix.Rotation(math.radians(turn), 3, "Z") @ out
        start = Vector((middle.x, middle.y, eye.z))
        spots = [start + way * away * k / 20 for k in range(20, 0, -1)]
        cam.location = next((spot for spot in spots if is_free(spot)), eye)
        aim(cam, middle)
        scene.render.filepath = str(dest / f"around_{name}.png")
        b.ops.render.render(write_still=True)


def render_inside(view):
    """Render inside.png from the place a picture was taken, in that picture's proportions."""
    r, cycles = scene.render, scene.cycles
    before_inside = r.resolution_x, r.resolution_y, cycles.samples
    device = cycles.device
    use_gpu()
    wide, high = view["picture"]
    longest = min(max(wide, high), 4096) if own_light else min(max(wide, high), 1920) if relit else 1280
    r.resolution_x, r.resolution_y = (round(side * longest / max(wide, high)) for side in (wide, high))
    cycles.samples = 64  # light that bounces between walls is noisier than an object in the open
    if own_light:  # nothing is lit, so there is no noise to hide, and smoothing would only blur the picture
        cycles.samples, cycles.use_denoising, cycles.pixel_filter_type = 16, False, "BOX"
    cam.data.type, cam.data.sensor_fit, cam.data.sensor_width = "PERSP", "HORIZONTAL", 36.0
    cam.data.lens, cam.data.clip_start = view["lens"], 0.01
    az, el = math.radians(view["azimuth"]), math.radians(view["elevation"])
    cam.rotation_euler = (Euler((math.pi / 2 - el, 0, az)).to_matrix()
                          @ Matrix.Rotation(math.radians(view["roll"]), 3, "Z")).to_euler()
    cam.location = view["location"]
    for lamp in lamps:
        lamp.hide_render = True
    floor.hide_render = True
    inner = interior_lamps(view["location"])
    scene.render.filepath = str(dest / "inside.png")
    b.ops.render.render(write_still=True)
    if photo:
        # A painted scene agrees with its picture from here whatever its shapes are. A step aside shows them.
        report["photo"] = photo.judge(dest / "inside.png", dest / "difference.png")
        (dest / "report.json").write_text(json.dumps(report, indent=2))
        cam.location = Vector(view["location"]) + cam.rotation_euler.to_matrix() @ Vector((STEP_ASIDE, 0.0, 0.0))
        scene.render.filepath = str(dest / "step_aside.png")
        b.ops.render.render(write_still=True)
        cam.location = view["location"]
    before_final = cam.rotation_euler.copy()
    render_final("inside")
    if relit and not draft:
        render_around(view)
        cam.rotation_euler = before_final
    for lamp in inner:
        b.data.objects.remove(lamp, do_unlink=True)
    for lamp in lamps:
        lamp.hide_render = False
    floor.hide_render = False
    cam.data.sensor_fit, cam.data.clip_start = "AUTO", .001 * size
    r.resolution_x, r.resolution_y, cycles.samples = before_inside
    cycles.device = device


lamps = []
# Directional 3-point lookdev rig: warm side key (form + micro-relief), subtle cool fill, warm rim (fur/knit halo).
for xyz, power, lsize, lcol in [
    ((-1.35, -1.25, 1.85), 165, 0.85, (1.00, 0.96, 0.91)),
    ((1.60, -1.50, 0.90), 32, 1.80, (0.91, 0.95, 1.00)),
    ((1.15, 1.45, 1.55), 115, 0.75, (1.00, 0.95, 0.88)),
]:
    b.ops.object.light_add(type="AREA", location=center + Vector(xyz) * size)
    lamp = b.context.object
    lamp.data.energy = LAMP_LEVEL * power * size ** 2
    lamp.data.size = lsize * size
    lamp.data.color = lcol
    aim(lamp)
    lamps.append(lamp)

b.ops.object.camera_add()
cam = scene.camera = b.context.object
cam.data.clip_start, cam.data.clip_end = .001 * size, 100 * size

# Perspective 50mm hero view (natural lookdev depth) + orthographic elevation views (parallax-free silhouette checks).
cam.data.type = "PERSP"
cam.data.lens = 50.0
cam.location = center + Vector((.95, -2.0, .84)) * size
aim(cam)
mv = parse_match_view(match_view_arg, spec.get("match_view"))
if not (draft and (mv or scene_camera)):
    scene.render.filepath = str(dest / "hero.png")
    b.ops.render.render(write_still=True)
    render_final("hero", fill=True)

cam.data.type = "ORTHO"
cam.data.ortho_scale = size * 1.13
for name, xyz in [] if draft or relit else [("front", (0, -2, 0)), ("side", (2, 0, 0)), ("back", (0, 2, 0))]:
    cam.location = center + Vector(xyz) * size
    aim(cam)
    scene.render.filepath = str(dest / (name + ".png"))
    b.ops.render.render(write_still=True)

if "focus" in spec and not draft:
    # 85mm portrait macro at 48 samples so Cycles denoising preserves tactile yarn & fiber silhouette.
    focus = Vector(spec["focus"])
    direction = Vector(spec.get("direction", (.8, -2, .95))).normalized()
    scene.cycles.samples = 48
    cam.data.type = "PERSP"
    cam.data.lens = 85.0
    fov_h = 2.0 * math.atan((cam.data.sensor_width * 0.5) / cam.data.lens)
    dist_macro = (spec["width"] * 0.5) / math.tan(fov_h * 0.5)
    cam.location = focus + direction * dist_macro
    aim(cam, focus)
    scene.render.filepath = str(dest / "macro.png")
    b.ops.render.render(write_still=True)
    render_final("macro")
    scene.cycles.samples = 24

if render_light_sweep:
    # Grazing-light macro sweep (left / center / right) to distinguish real relief from baked highlights.
    target_pt = Vector(spec["focus"]) if "focus" in spec else center
    if "focus" in spec:
        direction = Vector(spec.get("direction", (.8, -2, .95))).normalized()
        cam.data.type = "PERSP"
        cam.data.lens = 85.0
        fov_h = 2.0 * math.atan((cam.data.sensor_width * 0.5) / cam.data.lens)
        dist_m = (spec["width"] * 0.5) / math.tan(fov_h * 0.5)
        cam.location = target_pt + direction * dist_m
    else:
        cam.data.type = "PERSP"
        cam.data.lens = 50.0
        cam.location = center + Vector((.95, -2.0, .84)) * size
    aim(cam, target_pt)
    for lmp in lamps:
        lmp.hide_render = True
    b.ops.object.light_add(type="AREA", location=center)
    sweep_lamp = b.context.object
    sweep_lamp.data.size = 0.85 * size
    sweep_lamp.data.energy = LAMP_LEVEL * 155 * size ** 2
    scene.cycles.samples = 32
    for sname, sxyz in [("sweep_left", (-2.2, -0.5, 0.8)),
                        ("sweep_center", (0.0, -2.2, 1.4)),
                        ("sweep_right", (2.2, -0.5, 0.8))]:
        sweep_lamp.location = target_pt + Vector(sxyz) * size
        aim(sweep_lamp, target_pt)
        scene.render.filepath = str(dest / f"{sname}.png")
        b.ops.render.render(write_still=True)
    b.data.objects.remove(sweep_lamp, do_unlink=True)
    for lmp in lamps:
        lmp.hide_render = False
    scene.cycles.samples = 24

if mv is not None:
    # Single-view matched camera on a pure-white world for 1-view quantitative Silhouette IoU QA.
    floor.hide_render = True
    scene.world = white_world
    az = math.radians(mv["azimuth"])
    el = math.radians(mv["elevation"])
    vdir = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    if mv["ortho"]:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = size * 1.13
        cam.location = center + vdir * (2.0 * size)
    else:
        cam.data.type = "PERSP"
        cam.data.lens = mv["lens"]
        fov_h = 2.0 * math.atan((cam.data.sensor_width * 0.5) / cam.data.lens)
        dist_v = (size * 0.58) / math.tan(fov_h * 0.5)
        cam.location = center + vdir * dist_v
    aim(cam)
    render_with_outline(scene, dest / "matched.png")
    scene.world = softbox_world
    floor.hide_render = False

if scene_camera:
    render_inside(scene_camera)

if render_turntable8:
    floor.hide_render = True
    scene.world = white_world
    if shape_fit:
        from shape_solver import camera_axes
        for idx_v, seen in enumerate(shape_fit["cameras"]):
            if seen is None:
                continue
            toward, right, up = camera_axes(*(math.radians(seen[k]) for k in ("azimuth", "elevation", "roll")))[0]
            cam.data.type = "PERSP" if seen["distance"] else "ORTHO"
            # The fit works on a square: all of it has to fit into the picture's height as well.
            wide = seen["width"] * max(1.0, scene.render.resolution_x / scene.render.resolution_y)
            cam.data.sensor_fit, cam.data.ortho_scale = "HORIZONTAL", wide
            far = seen["distance"] or 2.0 * size
            cam.data.lens = cam.data.sensor_width * far / wide
            cam.rotation_euler = Matrix((right, up, toward)).transposed().to_euler()
            cam.location = Vector(seen["middle"]) + Vector(toward) * far
            render_with_outline(scene, dest / f"v{idx_v}.png")
        cam.data.sensor_fit = "AUTO"
        (dest / "views.json").write_text(json.dumps(dict(pictures=[c is not None for c in shape_fit["cameras"]], names=shape_fit.get("names"))))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = size * 1.13
    for idx_v in range(0 if shape_fit else 8):
        ang = math.radians(idx_v * 45.0)
        cam.location = center + Vector((2.0 * math.sin(ang), -2.0 * math.cos(ang), 0.0)) * size
        aim(cam)
        render_with_outline(scene, dest / f"v{idx_v}.png")
    scene.world = softbox_world
    floor.hide_render = False

if render_id_map:
    mat_names = after["materials"]
    id_mats = {}
    for idx_m, mname in enumerate(mat_names):
        hue = (idx_m * 0.61803398875) % 1.0
        r_c, g_c, b_c = colorsys.hsv_to_rgb(hue, 0.85, 0.90)
        im = b.data.materials.new(f"__ID_{idx_m}")
        im.use_nodes = True
        bs = im.node_tree.nodes.get("Principled BSDF").inputs
        bs["Base Color"].default_value = (r_c, g_c, b_c, 1.0)
        bs["Roughness"].default_value = 0.65
        bs["Metallic"].default_value = 0.0
        id_mats[mname] = im
    for obj in b.context.scene.objects:
        if obj.type != "MESH" or obj == floor:
            continue
        if is_fibers(obj):
            obj.hide_render = True
            continue
        for slot in obj.material_slots:
            if slot.material and slot.material.name in id_mats:
                slot.material = id_mats[slot.material.name]
    cam.data.type = "PERSP"
    cam.data.lens = 50.0
    cam.location = center + Vector((.95, -2.0, .84)) * size
    aim(cam)
    scene.cycles.samples = 16
    scene.render.filepath = str(dest / "id_map.png")
    b.ops.render.render(write_still=True)

if auto_rig_category is not None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import auto_rig
    rig_src = (dest / "model.glb") if (dest / "model.glb").exists() else source
    b.ops.wm.read_factory_settings(use_empty=True)
    b.ops.import_scene.gltf(filepath=str(rig_src))
    rig_meshes = [o for o in b.context.scene.objects if o.type == "MESH"]
    arm_obj, skel, created_clips = auto_rig.build_rig_and_animations_in_blender(
        rig_meshes, category=auto_rig_category, clips=auto_rig_clips
    )
    auto_rig.export_standard_deliverables(
        arm_obj,
        rig_meshes,
        skel,
        created_clips,
        dest / "deliverables",
        stem="model",
        hero_glb_path=dest / "model_rigged.glb",
        pose_samples=32,
        reel_samples=12,
    )

if draft and (source.suffix == ".py" or shape_fit) and auto_rig_category is None:
    (dest / "model.glb").unlink()  # a draft is for looking at, and ten of them would fill a disk
