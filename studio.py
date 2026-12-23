"""Run in a fresh background Blender process. See README.md."""
import bpy as b
import json, sys, runpy, math
from pathlib import Path
from mathutils import Vector

args = sys.argv[sys.argv.index("--")+1:]
source, dest = map(lambda s: Path(s).resolve(), args[:2])
if not b.app.background:
    raise RuntimeError("Use a new background Blender process")
dest.mkdir(parents=True, exist_ok=False)
b.ops.wm.read_factory_settings(use_empty=True)
if source.suffix == ".py":
    runpy.run_path(str(source))["build"](*args[2:])
elif source.suffix == ".glb":
    b.ops.import_scene.gltf(filepath=str(source))
else:
    raise ValueError("Expected a trusted builder.py or a GLB")

def measure():
    b.context.view_layer.update()
    graph = b.context.evaluated_depsgraph_get()
    points, triangles, parts = [], 0, []
    for obj in b.context.scene.objects:
        if obj.type != "MESH":
            continue
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh()
        mesh.calc_loop_triangles()
        triangles += len(mesh.loop_triangles)
        points.extend(ev.matrix_world @ v.co for v in mesh.vertices)
        parts.append(obj.name)
        ev.to_mesh_clear()
    if not triangles or not all(math.isfinite(x) for p in points for x in p):
        raise ValueError("Empty or invalid bounds")
    low, high = [Vector([fn(axis) for axis in zip(*points)]) for fn in (min, max)]
    materials = sorted({m.name for o in b.context.scene.objects if o.type == "MESH" for m in o.data.materials if m})
    return dict(materials=materials, parts=sorted(parts), triangles=triangles, low=list(low), high=list(high))

before = measure()
if source.suffix == ".py":
    b.ops.wm.save_as_mainfile(filepath=str(dest/"master.blend"))
    path = str(dest/"model.glb")
    b.ops.export_scene.gltf(filepath=path, export_apply=True, export_format="GLB",
                            export_cameras=False, export_lights=False)
    b.ops.wm.read_factory_settings(use_empty=True)
    b.ops.import_scene.gltf(filepath=path)
after = measure()
delta = max(abs(a-c) for k in ("low","high") for a,c in zip(before[k], after[k]))
report = dict(input_meshes=before, reopened=after, bounds_change=delta)
(dest/"report.json").write_text(json.dumps(report, indent=2))
if before["materials"] != after["materials"] or before["triangles"] != after["triangles"] or before["parts"] != after["parts"] or delta > .0001:
    raise ValueError("Materials, mesh names, triangles or bounds changed. Inspect report.json")

scene = b.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 8
scene.cycles.use_denoising = True
scene.render.resolution_x = 800
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.world = b.data.worlds.new("Softbox")
scene.world.color = (.34,.37,.43)
lo, hi = map(Vector, (after["low"], after["high"]))
center = (lo+hi)/2
size = (hi-lo).length
def aim(obj):
    obj.rotation_euler = (center-obj.location).to_track_quat('-Z','Y').to_euler()

b.ops.mesh.primitive_plane_add(size=200*size, location=(center.x,center.y,lo.z))
floor = b.context.object
mat = b.data.materials.new("Studio")
mat.diffuse_color = (.57,.52,.45,1)
floor.data.materials.append(mat)
for xyz, power in [((-1,-1,2),95), ((1,1,1.5),120), ((1,-2,1),35)]:
    b.ops.object.light_add(type="AREA",location=center+Vector(xyz)*size)
    lamp = b.context.object
    lamp.data.energy = power*size**2
    lamp.data.size = 1.3*size
    aim(lamp)
b.ops.object.camera_add()
cam = scene.camera = b.context.object
cam.data.type = "ORTHO"
cam.data.ortho_scale = size*1.13
cam.data.clip_start, cam.data.clip_end = .001*size, 100*size
for name, xyz in [("hero",(.95,-2,.84)), ("front",(0,-2,0)),
                  ("side",(2,0,0)), ("back",(0,2,0))]:
    cam.location = center+Vector(xyz)*size
    aim(cam)
    scene.render.filepath = str(dest/(name+".png"))
    b.ops.render.render(write_still=True)
