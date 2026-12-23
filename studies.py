"""Use through studio.py. Reinterpret the existing bird or build a machined dial."""
from pathlib import Path
import sys
import runpy
import numpy as np
import bpy
sys.path.insert(0, str(Path(__file__).resolve().parent))
from detail import TAU, material, mesh, surface, knit, fibers, sweep


def bird(folder, full):
    runpy.run_path(str(Path(__file__).with_name("examples.py")))["bird"]()
    layers = []
    for obj in list(bpy.context.scene.objects):
        if obj.name.startswith(("Eye", "Glint")):
            obj.location.y -= .0038  # Seat the eyes on top of the raised stitches.
            obj.data.materials[0].node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = .085
            continue
        mat0 = obj.data.materials[0]
        rgb = mat0.get("hex_color", mat0.name)
        obj.data.materials[0] = material(obj.name + ".base", rgb, rough=.88)
        yarn = material(obj.name + ".yarn", rgb, folder, sheen=.26)
        nap = material(obj.name + ".nap", rgb, rough=.94, sheen=.42, double_sided=True)
        a, b, c = obj.scale
        pitch = .010 if obj.name.startswith(("Body", "Head", "Wing")) else .0078
        radius = pitch * .265

        def ellipsoid(u, v):
            theta, phi = TAU * u, np.pi * (v - .5)
            return np.stack((a * np.cos(theta) * np.cos(phi), b * np.sin(theta) * np.cos(phi),
                             c * np.sin(phi)), -1)

        loops = knit(obj.name + ".loops", ellipsoid, yarn, round(np.pi * c / (pitch * .69)),
                     pitch, radius, 20 if full else 10, 14 if full else 6)
        loops.location = obj.location
        loops.rotation_euler = obj.rotation_euler
        layers.append((loops, nap))
    weight = np.array([len(o.data.polygons) for o, _ in layers])
    ends = np.rint(weight.cumsum() / weight.sum() * (110000 if full else 5000))
    for i, ((obj, nap), n) in enumerate(zip(layers, np.diff(ends, prepend=0))):
        # Practical tactile wool dimensions (4.5 mm length, 0.32 mm width) so fibers survive macro render & denoising.
        fibers(obj, nap, int(n), .0045, .00032, seed=170 + i)


def dial(folder, full):
    metal = material("Brushed brass", "f1b66c", folder)
    black = material("Enamel", "143d40", rough=.26)
    ivory = material("Inlay", "ffedb8", rough=.38)

    def band(u, v):
        a = TAU * u
        h = .006 + .022 * v
        ridges = np.cos(60 * a + TAU * 6 * v) * np.cos(60 * a - TAU * 6 * v)
        r = .045 + .00063 * ridges * np.sin(np.pi * v) ** .32
        return np.stack((r * np.cos(a), r * np.sin(a), h), -1)

    surface("Diamond grip", band, metal, 1440 if full else 480,
            360 if full else 96, (4, 1))

    def cylinder(name, r, z, depth, mat, edge):
        bpy.ops.mesh.primitive_cylinder_add(vertices=192, radius=r, depth=depth, location=(0, 0, z))
        o = bpy.context.object
        o.name = name
        o.data.materials.append(mat)
        bevel = o.modifiers.new("Rounded edge", "BEVEL")
        bevel.width, bevel.segments = edge, 8
        o.modifiers.new("Normals", "WEIGHTED_NORMAL")

    cylinder("Foot", .042, .003, .006, black, .001)
    cylinder("Core", .044, .017, .026, black, .001)
    for z in (.005, .029):
        cylinder("Rim", .0452, z, .0026, metal, .0005)
    cylinder("Face", .042, .030, .002, black, .0006)
    for i in range(60):
        t = TAU * i / 60

        def point(r):
            return [r * np.cos(t), r * np.sin(t), .031]

        p, f, uv = sweep([point(.033 if i % 5 == 0 else .036), point(.039)], .00036)
        mesh("Tick", p, f, ivory, uv)
    for r in (.029, .040):
        a = np.linspace(0, TAU, 241)
        p, f, uv = sweep(np.stack([r * np.cos(a), r * np.sin(a), 0 * a + .031], -1), .0004, closed=True)
        mesh("Border", p, f, metal, uv)
    cylinder("Hub", .011, .032, .004, metal, .001)
    p, f, uv = sweep([[0, 0, .032], [.010, .025, .032]], .00095, 24)
    mesh("Needle", p, f, ivory, uv)


def build(subject, folder, mode="proof"):
    if mode not in ("proof", "master"):
        raise ValueError(mode)
    {"bird": bird, "dial": dial}[subject](folder, mode == "master")
    return dict(focus=(.032, -.094, .207) if subject == "bird" else (.014, -.041, .022),
                width=.104 if subject == "bird" else .036,
                maps=8192 if mode == "master" else 512,
                fibers=(110000 if mode == "master" else 5000) if subject == "bird" else 0)
