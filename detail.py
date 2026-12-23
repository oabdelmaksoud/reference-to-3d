"""Reusable Blender geometry and PBR tools. All spatial inputs are metres."""
from pathlib import Path
import bpy
import numpy as np

TAU = 2*np.pi


def unit(x):
    return x/np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def material(name, rgb, folder=None, rough=.5, metal=0, sheen=0):
    """Use one tile set for multiple independently tintable materials."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    bs = nodes.get("Principled BSDF").inputs
    tint = (*(float(i/255)**2.2 for i in bytes.fromhex(rgb)), 1.)
    bs["Base Color"].default_value = tint
    bs["Metallic"].default_value = metal
    bs["Roughness"].default_value = rough
    bs["Sheen Weight"].default_value = sheen
    bs["Sheen Tint"].default_value = (*[v*sheen for v in tint[:3]], 1.)
    mat["expected_tint"] = list(tint[:3])
    if folder is None:
        return mat

    def texture(filename, y):
        node = nodes.new("ShaderNodeTexImage")
        node.location = (-1200, y)
        img = bpy.data.images.load(str(Path(folder).resolve()/filename), check_existing=True)
        if filename != "color.jpg":
            img.colorspace_settings.name = "Non-Color"
        if not img.packed_file:
            img.pack()
        node.image = img
        return node.outputs["Color"]

    mat["expected_maps"] = True
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.location = (-650, 400)
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 1
    mix.inputs[7].default_value = tint
    link(texture("color.jpg", 500), mix.inputs[6])
    link(mix.outputs[2], bs["Base Color"])
    norm = nodes.new("ShaderNodeNormalMap")
    norm.location = (-650, -400)
    link(texture("normal.png", -400), norm.inputs["Color"])
    link(norm.outputs[0], bs["Normal"])
    split = nodes.new("ShaderNodeSeparateColor")
    split.location = (-650, 0)
    link(texture("orm.png", 50), split.inputs[0])
    link(split.outputs[1], bs["Roughness"])
    link(split.outputs[2], bs["Metallic"])
    group = bpy.data.node_groups.get("glTF Material Output")
    if group is None:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    out = nodes.new("ShaderNodeGroup")
    out.node_tree = group
    out.location = (-350, -700)
    link(split.outputs[0], out.inputs["Occlusion"])
    return mat


def mesh(name, points, faces, mat, uv=None):
    """Build a triangle mesh in bulk. UVs here are per vertex."""
    p = np.asarray(points, dtype='f').reshape(-1, 3)
    f = np.asarray(faces, dtype='i').reshape(-1, 3)
    if not np.isfinite(p).all() or f.min() < 0 or f.max() >= len(p):
        raise ValueError("Invalid surface")
    data = bpy.data.meshes.new(name)
    data.vertices.add(len(p))
    data.vertices.foreach_set("co", p.ravel())
    data.loops.add(f.size)
    data.loops.foreach_set("vertex_index", f.ravel())
    data.polygons.add(len(f))
    data.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype='i'))
    data.polygons.foreach_set("use_smooth", np.ones(len(f), dtype=bool))
    data.update()
    if uv is not None:
        tex = np.asarray(uv, dtype='f').reshape(-1, 2)
        data.uv_layers.new().data.foreach_set("uv", tex[f].ravel())
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(mat)
    return obj


def grid(p, repeat=(1, 1)):
    """Rows advance v, columns advance u. Face normal is du cross dv."""
    rows, cols = p.shape[:2]
    starts = np.arange(rows*cols).reshape(rows, cols)[:-1, :-1].ravel()
    f = starts[:, None]+[0, 1, cols, cols, 1, cols+1]
    uv = np.stack(np.meshgrid(np.linspace(0, repeat[0], cols),
                              np.linspace(0, repeat[1], rows)), -1)
    return p.reshape(-1, 3), f.reshape(-1, 3), uv.reshape(-1, 2)


def surface(name, fn, mat, nu=128, nv=64, repeat=(1, 1)):
    """Sample any vectorized parametric patch fn(u,v) -> (...,3)."""
    u, v = np.meshgrid(np.linspace(0, 1, nu+1), np.linspace(0, 1, nv+1))
    p, f, tex = grid(fn(u, v), repeat)
    return mesh(name, p, f, mat, tex)


def sweep(path, radius, sides=12, closed=False):
    """Follow a smooth path with parallel-transported rings and arclength UVs."""
    p = np.asarray(path, float)
    if closed and not np.allclose(p[0], p[-1]):
        raise ValueError("Repeat the first point to close a path")
    t = unit(np.gradient(p, axis=0))
    if closed:
        t[0] = t[-1] = unit(p[1]-p[-2])
    # Rotate the local frame by the shortest turn between successive tangents.
    axis = np.cross(t[:-1], t[1:])
    dot = np.sum(t[:-1]*t[1:], axis=1)
    if dot.min() < -.9999:
        raise ValueError("Resample the sharp reversal")
    x = np.zeros_like(p)
    x[0] = unit(np.cross(t[0], np.eye(3)[np.argmin(abs(t[0]))]))
    for i, (a, d) in enumerate(zip(axis, dot)):
        w = x[i]
        x[i+1] = d*w + (a[1]*w[2]-a[2]*w[1], a[2]*w[0]-a[0]*w[2],
                         a[0]*w[1]-a[1]*w[0]) + a*(a@w)/(1+d)
    y = np.cross(t, x)
    s = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    twist = np.arctan2(x[0]@y[-1], x[0]@x[-1]) if closed else 0
    a = np.linspace(0, TAU, sides+1)[None, :] + twist*s[:, None]/s[-1]
    radial = np.cos(a)[..., None]*x[:, None] + np.sin(a)[..., None]*y[:, None]
    r = np.broadcast_to(radius, (len(p),))
    points, faces, uv = grid(p[:, None]+radial*r[:, None, None])
    uv[:, 1] = np.repeat(s/(TAU*r.mean()), sides+1)
    return points, faces, uv


def combine(name, patches, mat):
    points, faces, uv, offset = [], [], [], 0
    for p, f, tex in patches:
        points.append(p)
        faces.append(f+offset)
        uv.append(tex)
        offset += len(p)
    return mesh(name, np.concatenate(points), np.concatenate(faces), mat, np.concatenate(uv))


def knit(name, fn, mat, rows, pitch, radius, steps=20, sides=12):
    """Wrap interlocking raised loops around a periodic surface, e.g. a sleeve."""
    def courses():
        for j in range(rows):
            v = (j+.5)/rows
            ring = fn(np.linspace(0, 1, 129), np.full(129, v))
            length = np.linalg.norm(np.diff(ring, axis=0), axis=1).sum()
            count = max(5, round(length/pitch))
            t = np.linspace(0, TAU*count, steps*count+1)
            u = (t+1.18*np.sin(t)+.45*(j%2))/(TAU*count)
            h = v + .405*np.cos(t)/rows
            p = fn(u, h)
            n = unit(np.cross(fn(u+1e-5, h)-p, fn(u, h+1e-5)-p))
            r = min(radius, length/count*.34)
            path = p + n*(r*(.54+.44*np.sin(t)))[:, None]
            yield sweep(path, r*(1+.047*np.cos(t*2)), sides, True)
    return combine(name, courses(), mat)


def fibers(obj, mat, count, length, width, seed=1803):
    """Attach tapered, five-triangle ribbons by area to a local mesh."""
    if count <= 0:
        return
    rng = np.random.default_rng(seed)
    data = obj.data
    data.calc_loop_triangles()
    p = np.empty((len(data.vertices), 3), dtype='f')
    data.vertices.foreach_get("co", p.ravel())
    f = np.empty((len(data.loop_triangles), 3), dtype='i')
    data.loop_triangles.foreach_get("vertices", f.ravel())
    a, b, c = p[f.T]
    cross = np.cross(b-a, c-a)
    area = np.linalg.norm(cross, axis=1).astype(float)
    ids = rng.choice(len(f), count, p=area/area.sum())
    root = (p[f[ids]]*rng.dirichlet([1,1,1], count)[..., None]).sum(axis=1)
    normal = unit(cross[ids])
    side = unit(np.cross(normal, rng.normal(size=root.shape)))
    drift = np.cross(side, normal)
    size = length*rng.uniform(.45, 1.35, (count, 1))
    edge = side*width*rng.uniform(.28, .55, (count, 1))
    layers = []
    for t in (0, .33, .67, 1):
        center = root+size*((t-.62*t*t-.018)*normal + .77*t*t*drift)
        layers.append(center-edge*(1-t))
        if t < 1:
            layers.append(center+edge*(1-t))
    idx = np.arange(count)[:, None]*7 + [0,1,2, 2,1,3, 2,3,4, 4,3,5, 4,5,6]
    fuzz = mesh(name=obj.name+".fibers", points=np.stack(layers, axis=1), faces=idx, mat=mat)
    fuzz.parent = obj
    return fuzz
