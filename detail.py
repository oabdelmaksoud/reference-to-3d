"""Reusable Blender geometry and PBR tools. All spatial inputs are metres.

Pure-NumPy geometry helpers (srgb_to_linear, hex_to_linear_rgba, grid, sweep,
patch builders) can be imported and unit-tested outside Blender without bpy.
"""
from pathlib import Path
import numpy as np

try:
    import bpy
except ImportError:  # Allow pure-NumPy unit tests outside Blender.
    bpy = None

TAU = 2 * np.pi


def _require_bpy():
    if bpy is None:
        raise RuntimeError("This function requires Blender's bpy module")


def srgb_to_linear(value):
    """Exact IEC 61966-2-1 sRGB to linear transfer function."""
    x = np.asarray(value, dtype=np.float64)
    out = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return float(out) if np.ndim(value) == 0 else out


def hex_to_linear_rgba(rgb_hex, alpha=1.0):
    """Convert 6-digit hex sRGB string to linear RGBA tuple."""
    vals = [srgb_to_linear(b / 255.0) for b in bytes.fromhex(rgb_hex)]
    return (vals[0], vals[1], vals[2], float(alpha))


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def material(name, rgb, folder=None, rough=.5, metal=0, sheen=0,
             alpha=1.0, alpha_mode="OPAQUE", double_sided=False,
             vertex_color=False):
    """Use one tile set for multiple independently tintable materials.

    Supports opaque PBR wool/metal/leather/burlap, sheer translucent organza
    (pass alpha_mode='BLEND' or a folder containing alpha.png), and root-to-tip
    vertex color shading in both Cycles and glTF (vertex_color=True).
    """
    _require_bpy()
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    has_alpha_map = folder is not None and (Path(folder).resolve() / "alpha.png").exists()
    effective_alpha_mode = "BLEND" if (alpha_mode == "BLEND" or has_alpha_map) else "OPAQUE"
    effective_double_sided = bool(double_sided or has_alpha_map)
    mat.use_backface_culling = not effective_double_sided
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    bs = nodes.get("Principled BSDF").inputs
    tint = hex_to_linear_rgba(rgb, alpha=1.0)
    bs["Base Color"].default_value = tint
    bs["Metallic"].default_value = metal
    bs["Roughness"].default_value = rough
    if "Alpha" in bs:
        bs["Alpha"].default_value = float(alpha)
    if "Sheen Weight" in bs:
        bs["Sheen Weight"].default_value = sheen
    if "Sheen Roughness" in bs:
        bs["Sheen Roughness"].default_value = 0.80
    if "Sheen Tint" in bs:
        # Warm soft grazing wool tint — NEVER pre-multiply by sheen weight.
        warm = (0.95, 0.92, 0.88)
        sheen_rgb = tuple(0.30 * v + 0.70 * w for v, w in zip(tint[:3], warm))
        bs["Sheen Tint"].default_value = (*sheen_rgb, 1.0)
    if effective_alpha_mode == "BLEND" and hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    mat["expected_tint"] = list(tint[:3])
    mat["hex_color"] = rgb
    mat["expected_alpha_mode"] = effective_alpha_mode
    mat["expected_double_sided"] = effective_double_sided

    def _wire_vertex_color(base_output=None):
        vcol_node = nodes.new("ShaderNodeVertexColor")
        vcol_node.layer_name = "Color"
        vcol_node.location = (-650, 620)
        vmix = nodes.new("ShaderNodeMix")
        vmix.data_type = "RGBA"
        vmix.blend_type = "MULTIPLY"
        vmix.location = (-360, 440)
        vmix.inputs[0].default_value = 1.0
        if base_output is not None:
            link(base_output, vmix.inputs[6])
        else:
            vmix.inputs[6].default_value = tint
        link(vcol_node.outputs["Color"], vmix.inputs[7])
        link(vmix.outputs[2], bs["Base Color"])

    if folder is None:
        if vertex_color:
            _wire_vertex_color(None)
        return mat

    folder = Path(folder).resolve()

    def texture(filename, y, non_color=True):
        node = nodes.new("ShaderNodeTexImage")
        node.location = (-1200, y)
        img = bpy.data.images.load(str(folder / filename), check_existing=True)
        if non_color:
            img.colorspace_settings.name = "Non-Color"
        if not img.packed_file:
            img.pack()
        node.image = img
        return node

    mat["expected_maps"] = True
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.location = (-650, 400)
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 1
    mix.inputs[7].default_value = tint
    link(texture("color.jpg", 500, non_color=False).outputs["Color"], mix.inputs[6])
    if vertex_color:
        _wire_vertex_color(mix.outputs[2])
    else:
        link(mix.outputs[2], bs["Base Color"])

    norm = nodes.new("ShaderNodeNormalMap")
    norm.location = (-650, -400)
    link(texture("normal.png", -400).outputs["Color"], norm.inputs["Color"])
    link(norm.outputs[0], bs["Normal"])

    split = nodes.new("ShaderNodeSeparateColor")
    split.location = (-650, 0)
    link(texture("orm.png", 50).outputs["Color"], split.inputs[0])
    link(split.outputs[1], bs["Roughness"])
    link(split.outputs[2], bs["Metallic"])

    if has_alpha_map and "Alpha" in bs:
        a_node = texture("alpha.png", -200, non_color=True)
        if alpha < 0.999:
            a_mul = nodes.new("ShaderNodeMath")
            a_mul.operation = "MULTIPLY"
            a_mul.location = (-650, -200)
            a_mul.inputs[1].default_value = float(alpha)
            link(a_node.outputs["Alpha"], a_mul.inputs[0])
            link(a_mul.outputs["Value"], bs["Alpha"])
        else:
            link(a_node.outputs["Alpha"], bs["Alpha"])

    group = bpy.data.node_groups.get("glTF Material Output")
    if group is None:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    out = nodes.new("ShaderNodeGroup")
    out.node_tree = group
    out.location = (-350, -700)
    link(split.outputs[0], out.inputs["Occlusion"])
    return mat


def mesh(name, points, faces, mat, uv=None, vcol=None):
    """Build a triangle mesh in bulk. UVs and optional vertex colors are per vertex."""
    _require_bpy()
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
    if vcol is not None:
        col = np.asarray(vcol, dtype='f').reshape(-1, 4)
        attr = data.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
        attr.data.foreach_set("color", col.ravel())
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(mat)
    return obj


def grid(p, repeat=(1, 1)):
    """Rows advance v, columns advance u. Face normal is du cross dv."""
    rows, cols = p.shape[:2]
    starts = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel()
    f = starts[:, None] + [0, 1, cols, cols, 1, cols + 1]
    uv = np.stack(np.meshgrid(np.linspace(0, repeat[0], cols),
                              np.linspace(0, repeat[1], rows)), -1)
    return p.reshape(-1, 3), f.reshape(-1, 3), uv.reshape(-1, 2)


def surface(name, fn, mat, nu=128, nv=64, repeat=(1, 1)):
    """Sample any vectorized parametric patch fn(u,v) -> (...,3)."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    p, f, tex = grid(fn(u, v), repeat)
    return mesh(name, p, f, mat, tex)


def sweep(path, radius, sides=12, closed=False, cap=False):
    """Follow a smooth path with parallel-transported rings and arclength UVs.

    Set cap=True on open paths to close both ends with outward-oriented triangle fans.
    """
    p = np.asarray(path, float)
    if closed and not np.allclose(p[0], p[-1]):
        raise ValueError("Repeat the first point to close a path")
    t = unit(np.gradient(p, axis=0))
    if closed:
        t[0] = t[-1] = unit(p[1] - p[-2])
    axis = np.cross(t[:-1], t[1:])
    dot = np.sum(t[:-1] * t[1:], axis=1)
    if dot.min() < -.9999:
        raise ValueError("Resample the sharp reversal")
    x = np.zeros_like(p)
    x[0] = unit(np.cross(t[0], np.eye(3)[np.argmin(abs(t[0]))]))
    for i, (a, d) in enumerate(zip(axis, dot)):
        w = x[i]
        x[i + 1] = d * w + (a[1] * w[2] - a[2] * w[1], a[2] * w[0] - a[0] * w[2],
                            a[0] * w[1] - a[1] * w[0]) + a * (a @ w) / (1 + d)
    y = np.cross(t, x)
    s = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    twist = np.arctan2(x[0] @ y[-1], x[0] @ x[-1]) if closed else 0
    a = np.linspace(0, TAU, sides + 1)[None, :] + twist * s[:, None] / max(s[-1], 1e-12)
    radial = np.cos(a)[..., None] * x[:, None] + np.sin(a)[..., None] * y[:, None]
    r = np.broadcast_to(radius, (len(p),))
    points, faces, uv = grid(p[:, None] + radial * r[:, None, None])
    uv[:, 1] = np.repeat(s / max(TAU * r.mean(), 1e-12), sides + 1)

    if cap and not closed:
        cols = sides + 1
        n_pts = len(points)
        c_start = n_pts
        c_end = n_pts + 1
        end_base = (len(p) - 1) * cols
        j = np.arange(sides, dtype=faces.dtype)
        # Start cap faces -t[0]; end cap faces +t[-1].
        f_start = np.stack([np.full(sides, c_start, dtype=faces.dtype), j + 1, j], axis=1)
        f_end = np.stack([np.full(sides, c_end, dtype=faces.dtype), end_base + j, end_base + j + 1], axis=1)
        points = np.vstack([points, p[0][None, :], p[-1][None, :]])
        uv = np.vstack([uv, np.array([[0.5, 0.0], [0.5, float(uv[-1, 1])]])])
        faces = np.vstack([faces, f_start, f_end])
    return points, faces, uv


def merge_patches(patches):
    """Concatenate (points, faces, uv) patch tuples into one indexed triangle mesh."""
    points, faces, uv, offset = [], [], [], 0
    for p, f, tex in patches:
        points.append(p)
        faces.append(f + offset)
        uv.append(tex)
        offset += len(p)
    return np.concatenate(points), np.concatenate(faces), np.concatenate(uv)


def combine(name, patches, mat):
    p, f, uv = merge_patches(patches)
    return mesh(name, p, f, mat, uv)


def _sphere_patch(center, radius, nu=20, nv=12):
    u = np.linspace(0, TAU, nu + 1)
    v = np.linspace(0.001, np.pi - 0.001, nv + 1)
    uu, vv = np.meshgrid(u, v)
    c = np.asarray(center, float)
    pts = np.stack([
        c[0] + radius * np.sin(vv) * np.cos(uu),
        c[1] + radius * np.sin(vv) * np.sin(uu),
        c[2] + radius * np.cos(vv),
    ], axis=-1)
    return grid(pts)


def _torus_patch(center, normal_axis, major_r, minor_r, nu=36, nv=14, oval_aspect=1.0, major_dir=None):
    n = unit(np.asarray(normal_axis, float))
    if major_dir is None:
        t1 = unit(np.cross(n, np.eye(3)[np.argmin(np.abs(n))]))
    else:
        md = np.asarray(major_dir, float)
        t1 = unit(md - n * (md @ n))
    t2 = np.cross(n, t1)
    u = np.linspace(0, TAU, nu + 1)
    v = np.linspace(0, TAU, nv + 1)
    uu, vv = np.meshgrid(u, v)
    cu, su, cv, sv = np.cos(uu), np.sin(uu), np.cos(vv), np.sin(vv)
    ring = major_r * (oval_aspect * cu[..., None] * t1 + su[..., None] * t2)
    out = unit(cu[..., None] * t1 / max(oval_aspect, 0.1) + su[..., None] * t2)
    pts = np.asarray(center, float) + ring + minor_r * (cv[..., None] * out + sv[..., None] * n)
    return grid(pts, (4, 1))


def _lathe_patch(origin, axis, profile_rz, nu=36):
    d = unit(np.asarray(axis, float))
    t1 = unit(np.cross(d, np.eye(3)[np.argmin(np.abs(d))]))
    t2 = np.cross(d, t1)
    u = np.linspace(0, TAU, nu + 1)
    prof = np.asarray(profile_rz, float)
    r, z = prof[:, 0][:, None], prof[:, 1][:, None]
    pts = np.asarray(origin, float) + z[..., None] * d + r[..., None] * (
        np.cos(u)[None, :, None] * t1 + np.sin(u)[None, :, None] * t2
    )
    return grid(pts, (2, 1))


def _gear_patches(center, normal_axis, outer_r, teeth=14, spokes=6, thickness=0.0036):
    c = np.asarray(center, float)
    n = unit(np.asarray(normal_axis, float))
    t1 = unit(np.cross(n, np.eye(3)[np.argmin(np.abs(n))]))
    t2 = np.cross(n, t1)
    rim_r = outer_r * 0.80
    patches = [
        _torus_patch(c, n, rim_r, thickness * 0.58, nu=48, nv=14),
        _torus_patch(c, n, outer_r * 0.24, thickness * 0.62, nu=24, nv=12),
    ]
    for k in range(spokes):
        ang = TAU * k / spokes
        dv = np.cos(ang) * t1 + np.sin(ang) * t2
        patches.append(sweep([c + dv * (outer_r * 0.22), c + dv * rim_r],
                             thickness * 0.36, sides=10, cap=True))
    for k in range(teeth):
        ang = TAU * k / teeth
        dv = np.cos(ang) * t1 + np.sin(ang) * t2
        patches.append(sweep([c + dv * (rim_r * 0.96), c + dv * outer_r],
                             thickness * 0.42, sides=8, cap=True))
    return patches


def _chain_patches(start, end, links=10, minor_r=0.0015):
    a, b = np.asarray(start, float), np.asarray(end, float)
    delta = b - a
    length = float(np.linalg.norm(delta))
    u_dir = delta / max(length, 1e-8)
    n1 = unit(np.cross(u_dir, np.eye(3)[np.argmin(np.abs(u_dir))]))
    n2 = np.cross(u_dir, n1)
    step = length / max(links, 1)
    patches = []
    for i in range(links):
        center = a + u_dir * ((i + 0.5) * step)
        patches.append(_torus_patch(center, n1 if i % 2 == 0 else n2,
                                    major_r=step * 0.56, minor_r=minor_r,
                                    nu=24, nv=10, oval_aspect=1.35, major_dir=u_dir))
    return patches


def _pin_patches(base, direction, length=0.045, shaft_r=0.0011, head_r=0.0048):
    b = np.asarray(base, float)
    d = unit(np.asarray(direction, float))
    tip = b + d * length
    shaft_patches = [sweep([b, tip], shaft_r, sides=12, cap=True)]
    head_patches = [_sphere_patch(tip, head_r, 24, 16)]
    return shaft_patches, head_patches


def lathe(name, origin, axis, profile_rz, mat, nu=36):
    """Build a watertight revolved solid from (radius, distance_along_axis) pairs."""
    p, f, uv = _lathe_patch(origin, axis, profile_rz, nu=nu)
    return mesh(name, p, f, mat, uv)


def torus(name, center, normal_axis, major_r, minor_r, mat, nu=36, nv=14, oval_aspect=1.0, major_dir=None):
    """Build a watertight circular or oval torus (key bows, eyelet rings, chain links)."""
    p, f, uv = _torus_patch(center, normal_axis, major_r, minor_r, nu, nv, oval_aspect, major_dir)
    return mesh(name, p, f, mat, uv)


def gear(name, center, normal_axis, outer_r, mat, teeth=14, spokes=6, thickness=0.0036):
    """Build a watertight toothed spoked clockwork gear with capped spokes and teeth."""
    return combine(name, _gear_patches(center, normal_axis, outer_r, teeth, spokes, thickness), mat)


def chain(name, start, end, mat, links=10, minor_r=0.0015):
    """Build a real 3D alternating-plane interlinked metal chain between two points."""
    return combine(name, _chain_patches(start, end, links, minor_r), mat)


def pin(name, base, direction, shaft_mat, head_mat, length=0.045, shaft_r=0.0011, head_r=0.0048):
    """Build a separate capped steel needle shaft and glossy bead pinhead pair."""
    shaft_patches, head_patches = _pin_patches(base, direction, length, shaft_r, head_r)
    shaft = combine(name + ".shaft", shaft_patches, shaft_mat)
    head = combine(name + ".head", head_patches, head_mat)
    return shaft, head


def knit(name, fn, mat, rows, pitch, radius, steps=20, sides=12):
    """Wrap interlocking raised loops around a periodic surface, e.g. a sleeve."""
    def courses():
        for j in range(rows):
            v = (j + .5) / rows
            ring = fn(np.linspace(0, 1, 129), np.full(129, v))
            length = np.linalg.norm(np.diff(ring, axis=0), axis=1).sum()
            count = max(5, round(length / pitch))
            t = np.linspace(0, TAU * count, steps * count + 1)
            u = (t + 1.18 * np.sin(t) + .45 * (j % 2)) / (TAU * count)
            h = v + .405 * np.cos(t) / rows
            p = fn(u, h)
            n = unit(np.cross(fn(u + 1e-5, h) - p, fn(u, h + 1e-5) - p))
            r = min(radius, length / count * .34)
            path = p + n * (r * (.54 + .44 * np.sin(t)))[:, None]
            yield sweep(path, r * (1 + .047 * np.cos(t * 2)), sides, True)
    return combine(name, courses(), mat)


def fibers(obj, mat, count, length, width, seed=1803, outward_bias=0.35,
           center=None, vertex_gradient=True):
    """Attach tapered, five-triangle wool ribbons by outward-biased visible area."""
    _require_bpy()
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
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1).astype(float)
    tri_nrm = unit(cross)
    tri_ctr = (a + b + c) / 3.0
    ref_ctr = np.asarray(center, dtype=float) if center is not None else p.mean(axis=0)
    out_dir = unit(tri_ctr - ref_ctr)
    # Bias sampling toward outward-facing visible faces rather than hidden loop backsides.
    out_w = np.clip(np.sum(tri_nrm * out_dir, axis=1) + outward_bias, 0.12, 1.35)
    weights = area * out_w
    ids = rng.choice(len(f), count, p=weights / weights.sum())
    root = (p[f[ids]] * rng.dirichlet([1, 1, 1], count)[..., None]).sum(axis=1)
    normal = tri_nrm[ids]
    side = unit(np.cross(normal, rng.normal(size=root.shape)))
    drift = np.cross(side, normal)
    size = length * rng.uniform(.45, 1.35, (count, 1))
    edge = side * width * rng.uniform(.35, .65, (count, 1))
    layers = []
    for t in (0, .33, .67, 1):
        center_pt = root + size * ((t - .62 * t * t - .018) * normal + .77 * t * t * drift)
        layers.append(center_pt - edge * (1 - t))
        if t < 1:
            layers.append(center_pt + edge * (1 - t))
    idx = np.arange(count)[:, None] * 7 + [0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5, 4, 5, 6]
    vcol = None
    if vertex_gradient:
        # Neutral root-to-tip backlit shading gradient (keeps Base Color 100% recolorable).
        shade = np.array([0.74, 0.74, 0.86, 0.86, 0.94, 0.94, 1.00], dtype=np.float32)
        vcol = np.ones((count, 7, 4), dtype=np.float32)
        vcol[:, :, :3] = shade[None, :, None]
    fuzz = mesh(name=obj.name + ".fibers", points=np.stack(layers, axis=1),
                faces=idx, mat=mat, vcol=vcol)
    fuzz.parent = obj
    return fuzz
