"""Use through studio.py. Studies: wool penguin (bird), brass dial (dial), and v2 hybrid charm (charm)."""
from pathlib import Path
import sys
import runpy
import numpy as np
import bpy
sys.path.insert(0, str(Path(__file__).resolve().parent))
from detail import TAU, material, mesh, surface, knit, fibers, sweep, lathe, torus, gear, chain, pin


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
        nap = material(obj.name + ".nap", rgb, rough=.94, sheen=.42,
                       double_sided=True, vertex_color=True)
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

        p, f, uv = sweep([point(.033 if i % 5 == 0 else .036), point(.039)], .00036, cap=True)
        mesh("Tick", p, f, ivory, uv)
    for r in (.029, .040):
        a = np.linspace(0, TAU, 241)
        p, f, uv = sweep(np.stack([r * np.cos(a), r * np.sin(a), 0 * a + .031], -1), .0004, closed=True)
        mesh("Border", p, f, metal, uv)
    cylinder("Hub", .011, .032, .004, metal, .001)
    p, f, uv = sweep([[0, 0, .032], [.010, .025, .032]], .00095, 24, cap=True)
    mesh("Needle", p, f, ivory, uv)


def charm(folder, full):
    """Runnable v2 Hybrid Precision study exercising burlap, sheer organza BLEND,
    watertight brass gear, lathed wind-up key, interlinked chain and glass-head pin.

    Pass either a parent folder containing `burlap/`, `organza/` and `brass/` tile
    subfolders, or a single tile folder (used as fallback for all textured surfaces).
    """
    root = Path(folder).resolve()

    def _tile(sub):
        cand = root / sub
        return cand if (cand / "color.jpg").exists() else root

    burlap_mat = material("Mat_Burlap_Pouch", "c99b70", _tile("burlap"), rough=.91, sheen=.18)
    lining_mat = material("Mat_Inner_Collar", "5c2320", rough=.88)
    organza_mat = material("Mat_Organza_Ruffle", "c8463e", _tile("organza"),
                           rough=.68, alpha=0.82, alpha_mode="BLEND", double_sided=True)
    brass_mat = material("Mat_Antique_Brass", "d9a954", _tile("brass"), rough=.32, metal=1.0)
    steel_mat = material("Mat_Pin_Steel", "d4d8de", rough=.20, metal=1.0)
    glass_mat = material("Mat_Pin_GlassHead", "b8231e", rough=.08, metal=0.0)

    nu, nv = (128, 64) if full else (64, 32)

    def pouch(u, v):
        a = TAU * u
        phi = np.pi * (v - 0.5)
        r = 0.042 * np.cos(phi) * (1.0 + 0.06 * np.cos(6 * a) * np.cos(phi))
        z = 0.046 + 0.044 * np.sin(phi)
        return np.stack((r * np.cos(a), r * np.sin(a), z), -1)

    surface("01_Burlap_Pouch", pouch, burlap_mat, nu, nv, (3, 2))

    # Opaque inner collar beneath sheer organza ruffle.
    lathe("02_Inner_Collar", (0, 0, 0.082), (0, 0, 1),
          [(0.015, 0.0), (0.022, 0.008), (0.020, 0.018), (0.014, 0.022)], lining_mat, nu=48)

    def ruffle(u, v):
        a = TAU * u
        r = 0.021 + 0.024 * v + 0.0045 * np.sin(10 * a) * v
        z = 0.095 - 0.016 * v + 0.003 * np.cos(10 * a) * v
        return np.stack((r * np.cos(a), r * np.sin(a), z), -1)

    surface("03_Organza_Ruffle", ruffle, organza_mat, nu, nv // 2, (4, 1))

    # Watertight brass clockwork gear mounted on the front face.
    gear("04_Brass_Gear", (0.0, -0.044, 0.050), (0, -1, 0), 0.022, brass_mat,
         teeth=14, spokes=6, thickness=0.0034)

    # Back-protruding lathed wind-up key stem + trefoil torus bow.
    lathe("05_Windup_Stem", (0, 0.040, 0.054), (0, 1, 0),
          [(0.0048, 0.0), (0.0052, 0.008), (0.0036, 0.014), (0.0042, 0.028), (0.0020, 0.032)],
          brass_mat, nu=36)
    torus("05b_Windup_Bow_Top", (0, 0.072, 0.068), (0, 1, 0), 0.011, 0.0026, brass_mat)
    torus("05c_Windup_Bow_L", (-0.012, 0.072, 0.052), (0, 1, 0), 0.010, 0.0026, brass_mat)
    torus("05d_Windup_Bow_R", (0.012, 0.072, 0.052), (0, 1, 0), 0.010, 0.0026, brass_mat)

    # Interlinked 8-link brass hanging chain + red glass-head sewing pin.
    chain("06_Brass_Chain", (0.028, -0.026, 0.056), (0.028, -0.026, 0.006),
          brass_mat, links=8, minor_r=0.0014)
    pin("07_Sewing_Pin", (-0.020, -0.014, 0.076), (-0.55, -0.25, 0.80),
        steel_mat, glass_mat, length=0.042, shaft_r=0.0011, head_r=0.0046)


def build(subject, folder, mode="proof"):
    if mode not in ("proof", "master"):
        raise ValueError(mode)
    {"bird": bird, "dial": dial, "charm": charm}[subject](folder, mode == "master")
    if subject == "bird":
        return dict(focus=(.032, -.094, .207), width=.104,
                    maps=8192 if mode == "master" else 512,
                    fibers=110000 if mode == "master" else 5000)
    if subject == "charm":
        return dict(focus=(0.0, -0.044, 0.052), width=.075,
                    maps=4096 if mode == "master" else 512,
                    fibers=0)
    return dict(focus=(.014, -.041, .022), width=.036,
                maps=8192 if mode == "master" else 512,
                fibers=0)
