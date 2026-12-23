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
        # The glTF exporter writes the tint and drops the weight, so the tint carries the strength.
        bs["Sheen Weight"].default_value = 1.0 if sheen else 0.0
    if "Sheen Roughness" in bs:
        bs["Sheen Roughness"].default_value = 0.80
    if "Sheen Tint" in bs:
        # Warm soft grazing wool tint.
        warm = (0.95, 0.92, 0.88)
        sheen_rgb = tuple(sheen * (0.30 * v + 0.70 * w) for v, w in zip(tint[:3], warm))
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


def gather_profile(width, cut, pleat=False):
    """Solve a constant-arc-length gather or knife-pleat cross-section (from Humanoit).

    Given finished target span `width` and actual surplus cloth length `cut >= width`,
    returns a callable `fn(phase_0_to_1) -> (tangent_run, normal_lift)` in metres.
    """
    width = float(width)
    cut = max(float(cut), width)
    if pleat:
        overlap = min(0.18 * width, 0.25 * (cut - width))
        shape = np.array([[0.0, 0.0], [0.65 * width, 1.0],
                          [0.65 * width - overlap, 0.0], [width, 0.0]], dtype=float)
    else:
        k = np.arange(33, dtype=float)
        shape = np.stack([k * width / 32.0, 0.5 - 0.5 * np.cos(np.pi * k / 16.0)], axis=1)

    def _arc_lengths(height):
        dx = np.diff(shape[:, 0])
        dy = height * np.diff(shape[:, 1])
        return np.r_[0.0, np.cumsum(np.hypot(dx, dy))]

    lo, hi = 0.0, 0.5 * cut
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if _arc_lengths(mid)[-1] < cut:
            lo = mid
        else:
            hi = mid
    arc = _arc_lengths(hi)
    total = float(arc[-1])

    def eval_profile(phase):
        f = np.asarray(phase, dtype=float) % 1.0
        d = total * f
        idx = np.clip(np.searchsorted(arc, d, side="right"), 1, len(arc) - 1)
        seg = np.maximum(arc[idx] - arc[idx - 1], 1e-12)
        t = (d - arc[idx - 1]) / seg
        x = shape[idx - 1, 0] + (shape[idx, 0] - shape[idx - 1, 0]) * t - width * f
        y = hi * (shape[idx - 1, 1] + (shape[idx, 1] - shape[idx - 1, 1]) * t)
        return x, y

    return eval_profile


def _bow_patches(origin, normal_axis, up_axis=(0, 0, 1), scale=1.0, fan=False):
    """Build parametric 3D ribbon bow patches (loops, center knot, hanging tails; from Humanoit)."""
    o = np.asarray(origin, float)
    out = unit(np.asarray(normal_axis, float))
    up_raw = np.asarray(up_axis, float)
    up = unit(up_raw - out * (up_raw @ out))
    tan = np.cross(up, out)
    s_mm = 0.001 * float(scale)

    def _strip(lu, lv, length_mm, width_mm, fn):
        uu, vv = np.meshgrid(np.linspace(0.0, 1.0, lu + 1), np.linspace(-1.0, 1.0, lv + 1))
        lx, ly, lz = fn(uu, vv)
        pts = (o
               + (lx * s_mm)[..., None] * tan
               + (ly * s_mm)[..., None] * up
               + (lz * s_mm)[..., None] * out)
        p, f, uv = grid(pts, (length_mm * 0.001, width_mm * 0.001))
        return p, f, uv

    patches = []
    for s in (-1.0, 1.0):
        if fan:
            def _fl(u, v, s=s):
                t = np.sin(np.pi * u)
                curl = np.sin(TAU * u)
                spread = v * (4.0 + 14.0 * t)
                pleat = np.sin(5.0 * v + 0.43 * s + 2.0 * t) * (1.0 - t) * 1.3
                corner = (t ** 4) * (np.abs(v) ** 5)
                return (s * (2.0 + (33.0 + s + 10.0 * v) * t - 2.0 * corner),
                        spread - (9.0 + 3.0 * s) * t + 1.4 * curl - 1.4 * v * corner + 2.4 * t * (1.0 - t) * v,
                        9.0 + 5.0 * curl + pleat + 2.0 * t + (2.0 * s * t - 2.0 * curl) * v - 2.8 * t * v * v - 1.7 * t * (v ** 8))
            patches.append(_strip(40, 16, 86.0, 34.0, _fl))
        else:
            def _cl(u, v, s=s):
                arch = np.sin(np.pi * u)
                curl = np.sin(TAU * u)
                half = v * (3.6 + 4.5 * arch)
                return (s * (2.0 + (27.0 + s) * arch - 0.24 * half),
                        0.4 + (7.0 + s) * arch + 3.9 * curl + half,
                        11.0 + 3.4 * arch + 4.4 * curl + (0.2 * curl - 0.45) * half - 0.85 * v * v)
            patches.append(_strip(32, 10, 62.0, 14.0, _cl))

    # Center wrapped knot
    def _knot(u, v):
        a = TAU * u
        r = 6.5 + 0.45 * np.cos(v * np.pi) + 0.32 * np.sin(2.0 * a)
        return (v * 5.5 + 0.74 * np.sin(a),
                r * np.cos(a) - 0.55 * v,
                10.5 + 0.89 * r * np.sin(a) - (6.0 * np.maximum(0.0, -np.sin(a)) ** 3 if fan else 0.0))
    patches.append(_strip(24, 10, 28.0, 13.0, _knot))

    # Hanging twisted ribbon tails
    for s in (-1.0, 1.0):
        if fan:
            long_t = s > 0
            def _ft(u, v, s=s, long_t=long_t):
                half = v * (4.0 + (6.0 if long_t else 9.0) * (1.0 - np.exp(-9.0 * u)))
                twist = 0.33 * np.sin(7.0 * u) - 0.06 if long_t else 0.36 * np.cos(5.0 * u)
                x = (21.0 * (1.0 - np.exp(-3.0 * u)) + 5.0 * np.sin(np.pi * u)) if long_t else (-18.0 * u - 1.8 * np.sin(np.pi * u))
                swale = 2.7 * np.sin(3.0 * np.pi * u - 0.2) if long_t else 2.3 * np.sin(TAU * u)
                pinch = 1.2 * np.sin(np.pi * (v + 0.24)) * np.exp(-4.0 * u)
                return (s * 3.0 + x + half * np.cos(twist),
                        -3.0 - (145.0 if long_t else 65.0) * u + half * ((0.32 * np.exp(-3.0 * u) + 0.06 * np.cos(np.pi * u)) if long_t else -0.12),
                        5.0 + (11.0 if long_t else 8.0) * u + 5.0 * np.sin(np.pi * u) + half * np.sin(twist) - 1.3 * v * v + swale + pinch - 0.54 * (v ** 10))
            patches.append(_strip(48 if long_t else 32, 14, 164.0 if long_t else 80.0, 22.0 if long_t else 28.0, _ft))
        else:
            def _ct(u, v, s=s):
                half = v * (3.3 + 4.6 * np.sin(1.85 * u))
                twist = 0.47 * np.sin(4.75 * u + 0.58 * s)
                return (s * (1.8 + 16.0 * u + 5.1 * np.sin(u * np.pi)) + half * np.cos(twist),
                        -2.0 - (65.0 + 7.0 * s) * u + 8.0 * (1.0 - np.abs(v)) * (u ** 9) + s * half * (0.23 - 0.4 * u),
                        6.1 + 9.8 * u + 2.8 * np.sin(7.1 * u) + np.sin(twist) * half - 0.81 * v * v)
            patches.append(_strip(28, 10, 72.0, 16.0, _ct))
    return patches


def bow(name, origin, normal_axis, mat, up_axis=(0, 0, 1), scale=1.0, fan=False):
    """Build a parametric 3D ribbon bow (loops, wrapped knot, hanging tails)."""
    return combine(name, _bow_patches(origin, normal_axis, up_axis, scale, fan), mat)


def _pleated_surface_patch(waist_r, hem_r, height, pleats=12, depth=0.018, origin=(0, 0, 0), rows=24):
    """True 3-layer folded knife-pleat skirt/collar patch (from Humanoit pattern-pleats.js)."""
    flat = np.array([0.0, 0.215, 0.404, 0.613, 0.804, 1.0])
    knife = np.array([0.0, 0.305, 0.580, 0.375, 0.640, 1.0])
    h_col = np.array([0.70, 0.88, 1.00, 0.00, 0.34, 0.70])
    pleats = max(4, int(pleats))
    cols = 5 * pleats
    j_arr = np.linspace(0.0, 1.0, rows + 1)
    open_f = np.clip((j_arr - 0.065) / 0.86, 0.0, 1.0)
    open_s = open_f * open_f * (3.0 - 2.0 * open_f)
    i_idx = np.arange(cols + 1)
    col_m = i_idx % 5
    fold_i = i_idx // 5
    # Ensure last vertex closes seam cleanly at u=1.0.
    col_m[-1] = 5
    fold_i[-1] = pleats - 1

    proj = (fold_i[None, :] + flat[col_m][None, :] * (1.0 - open_s[:, None]) + knife[col_m][None, :] * open_s[:, None]) / pleats
    ang = TAU * proj
    base_r = waist_r + (hem_r - waist_r) * (j_arr ** 1.25)
    r = base_r[:, None] + (depth * open_s)[:, None] * h_col[col_m][None, :]
    o = np.asarray(origin, float)
    z = o[2] - j_arr[:, None] * height
    pts = np.stack([o[0] + r * np.cos(ang), o[1] + r * np.sin(ang), np.broadcast_to(z, r.shape)], axis=-1)
    return grid(pts, (float(pleats) * 0.5, 1.0))


def pleated_surface(name, waist_r, hem_r, height, mat, pleats=12, depth=0.018, origin=(0, 0, 0), rows=24):
    """Build a 3-layer folded knife-pleat skirt, petticoat or ruffled collar."""
    p, f, uv = _pleated_surface_patch(waist_r, hem_r, height, pleats, depth, origin, rows)
    return mesh(name, p, f, mat, uv)


def _curl_lock_patch(guide_path, radius, turns=4.5, amplitude=0.008, taper=0.25, samples=64, sides=10):
    """Clean-room helical hair-lock / crochet-curl sweep wrapped along a 3D guide curve."""
    g = np.asarray(guide_path, float)
    s_raw = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
    u_raw = s_raw / max(s_raw[-1], 1e-12)
    u = np.linspace(0.0, 1.0, max(16, int(samples)))
    pts = np.column_stack([np.interp(u, u_raw, g[:, k]) for k in range(3)])
    t = unit(np.gradient(pts, axis=0))
    x = np.zeros_like(pts)
    x[0] = unit(np.cross(t[0], np.eye(3)[np.argmin(np.abs(t[0]))]))
    for i in range(len(pts) - 1):
        a = np.cross(t[i], t[i + 1])
        d = float(np.clip(t[i] @ t[i + 1], -0.9999, 1.0))
        w = x[i]
        x[i + 1] = unit(d * w + np.cross(a, w) + a * (a @ w) / (1.0 + d))
    y = np.cross(t, x)
    env = np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 0.65
    theta = TAU * float(turns) * u
    helix = pts + (float(amplitude) * env)[:, None] * (np.cos(theta)[:, None] * x + np.sin(theta)[:, None] * y)
    r_arr = float(radius) * (1.0 - (1.0 - float(taper)) * (u ** 1.3))
    return sweep(helix, r_arr, sides=sides, closed=False, cap=True)


def curl_lock(name, guide_path, radius, mat, turns=4.5, amplitude=0.008, taper=0.25, samples=64, sides=10):
    """Build a watertight helical hair lock or crochet yarn curl along a 3D guide curve."""
    p, f, uv = _curl_lock_patch(guide_path, radius, turns, amplitude, taper, samples, sides)
    return mesh(name, p, f, mat, uv)


def _tri_separated_2d(px, py, qx, qy):
    """Separating-axis test for two projected 2D triangles (shared edge allowed, overlap forbidden)."""
    for i in range(3):
        j = (i + 1) % 3
        x, y = px[i], py[i]
        dx, dy = px[j] - x, py[j] - y
        if all(dx * (qy[k] - y) - dy * (qx[k] - x) <= 1e-12 for k in range(3)):
            return True
    return False


def pack_uv_atlas(points, faces, size=2048, pad=4):
    """Grow non-overlapping planar UV charts and shelf-pack at uniform texel density (from Humanoit knit-atlas.js).

    Returns `(split_points, split_faces, atlas_uv, chart_count, texel_scale)` where
    `atlas_uv` lies strictly in `[0, 1]^2` with zero inter- or intra-chart triangle overlap.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    v0, v1, v2 = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    areas = np.linalg.norm(cr, axis=1)
    valid = areas > 1e-14
    normals = np.zeros_like(cr)
    normals[valid] = cr[valid] / areas[valid, None]

    # Build face adjacency across shared undirected edges.
    edge_map = {}
    nbrs = [[] for _ in range(len(f))]
    for fi in range(len(f)):
        tri = f[fi]
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            other = edge_map.get(key)
            if other is None:
                edge_map[key] = fi
            else:
                nbrs[fi].append(other)
                nbrs[other].append(fi)

    order = np.argsort(-areas)
    assigned = np.full(len(f), -1, dtype=np.int32)
    charts = []
    for seed in order.tolist():
        if assigned[seed] >= 0 or not valid[seed]:
            continue
        cid = len(charts)
        n_abs = np.abs(normals[seed])
        axis = int(np.argmax(n_abs))
        sign = 1.0 if normals[seed, axis] >= 0 else -1.0
        u_ax, v_ax = (axis + 1) % 3, (axis + 2) % 3
        chart_faces = []
        chart_xy = []
        grid_buckets = {}
        tried = set()
        queue = [seed]
        l_min = b_min = float("inf")
        r_max = t_max = -float("inf")
        qi = 0
        while qi < len(queue):
            fi = queue[qi]; qi += 1
            if assigned[fi] >= 0 or fi in tried or not valid[fi]:
                continue
            if sign * normals[fi, axis] < 0.45:
                continue
            tried.add(fi)
            tri = f[fi]
            fx = [sign * p[int(vi), u_ax] for vi in tri]
            fy = [p[int(vi), v_ax] for vi in tri]
            fl, fr, fb, ft = min(fx), max(fx), min(fy), max(fy)
            cells = []
            overlaps = False
            ix0, ix1 = int(np.floor(fl * 32)), int(np.floor(fr * 32))
            iy0, iy1 = int(np.floor(fb * 32)), int(np.floor(ft * 32))
            for gx in range(ix0, ix1 + 1):
                for gy in range(iy0, iy1 + 1):
                    bucket = grid_buckets.setdefault((gx, gy), [])
                    if any(not _tri_separated_2d(ox, oy, fx, fy) and not _tri_separated_2d(fx, fy, ox, oy)
                           for ox, oy in bucket):
                        overlaps = True
                        break
                    cells.append(bucket)
                if overlaps:
                    break
            if overlaps:
                continue
            for bucket in cells:
                bucket.append((fx, fy))
            assigned[fi] = cid
            chart_faces.append(fi)
            chart_xy.append((fx, fy))
            l_min, r_max = min(l_min, fl), max(r_max, fr)
            b_min, t_max = min(b_min, fb), max(t_max, ft)
            queue.extend(nbrs[fi])
        charts.append(dict(
            faces=chart_faces, xy=chart_xy,
            left=l_min, bottom=b_min,
            width=max(1e-9, r_max - l_min), height=max(1e-9, t_max - b_min),
            x=0, y=0,
        ))

    charts.sort(key=lambda c: -c["height"])
    if not charts:
        return p.astype(np.float32), f, np.zeros((len(p), 2), dtype=np.float32), 0, 0.0

    def _place(scale):
        x = y = row_h = 0
        for c in charts:
            cw = max(1, int(np.ceil(c["width"] * scale))) + 2 * pad
            ch = max(1, int(np.ceil(c["height"] * scale))) + 2 * pad
            if x + cw > size:
                y += row_h
                row_h = x = 0
            if cw > size or y + ch > size:
                return False
            c["x"] = x + pad
            c["y"] = y + pad
            row_h = max(row_h, ch)
            x += cw
        return True

    lo, hi = 0.0, size / max(c["height"] for c in charts)
    if not _place(0.0):
        raise ValueError("Charts cannot fit in atlas; increase size or decrease pad")
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if _place(mid):
            lo = mid
        else:
            hi = mid
    _place(lo)

    out_pts, out_uv, out_faces = [], [], []
    for c in charts:
        vmap = {}
        for fi, (fx, fy) in zip(c["faces"], c["xy"]):
            tri = f[fi]
            new_tri = []
            for k in range(3):
                vi = int(tri[k])
                nvi = vmap.get(vi)
                if nvi is None:
                    nvi = len(out_pts)
                    vmap[vi] = nvi
                    out_pts.append(p[vi])
                    u_px = (c["x"] + (fx[k] - c["left"]) * lo) / size
                    v_px = (c["y"] + (fy[k] - c["bottom"]) * lo) / size
                    out_uv.append((u_px, v_px))
                new_tri.append(nvi)
            out_faces.append(new_tri)
    return (np.asarray(out_pts, dtype=np.float32),
            np.asarray(out_faces, dtype=np.int32),
            np.asarray(out_uv, dtype=np.float32),
            len(charts),
            float(lo))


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


def _vertex_normals(points, faces):
    """Compute smooth area-weighted per-vertex normals in pure NumPy."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    n = np.zeros_like(p)
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return unit(n)


def organic_displace(points, faces, strength=0.004, freq=14.0, seed=1803, slump=0.0):
    """Apply multi-octave organic 3D surface displacement and optional gravity slump.

    Breaks rigid CAD flatness on plush hats, mittens, sleeves, aprons and boots.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3).copy()
    nrm = _vertex_normals(p, faces)
    rng = np.random.default_rng(int(seed))
    disp = np.zeros(len(p), dtype=np.float64)
    amp = float(strength)
    f_cur = float(freq)
    for _ in range(3):
        dirs = rng.normal(size=(4, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        phases = rng.uniform(0.0, TAU, size=4)
        proj = (p @ dirs.T) * f_cur + phases[None, :]
        disp += amp * np.mean(np.sin(proj), axis=1)
        amp *= 0.48
        f_cur *= 2.07
    p += nrm * disp[:, None]
    if slump:
        z_min, z_max = float(p[:, 2].min()), float(p[:, 2].max())
        span = max(z_max - z_min, 1e-6)
        t = (p[:, 2] - z_min) / span
        # Soft gravity puff: lower-middle bulges outward slightly and settles downward.
        puff = np.sin(np.pi * np.clip(t, 0.0, 1.0)) * (1.0 - 0.55 * t)
        ctr_xy = p[:, :2].mean(axis=0)
        rad = p[:, :2] - ctr_xy
        r_len = np.linalg.norm(rad, axis=1, keepdims=True)
        r_dir = np.where(r_len > 1e-8, rad / np.maximum(r_len, 1e-8), 0.0)
        p[:, :2] += r_dir * (float(slump) * 0.65 * puff)[:, None]
        p[:, 2] -= float(slump) * 0.45 * (t * (1.0 - 0.35 * t))
    return p.astype(np.float32)


def knit_displace(points, faces, uv, rows=28, cols=44, depth=0.0028):
    """Displace a subdivided garment mesh along normals with 3D V-stitch knit/rib relief."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    nrm = _vertex_normals(p, faces)
    uv_arr = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    u_ang = TAU * float(cols) * uv_arr[:, 0]
    v_ang = TAU * float(rows) * uv_arr[:, 1]
    # Chunky hand-knit V-stitch + vertical rib silhouette displacement.
    v_shift = 0.55 * np.abs(np.sin(0.5 * u_ang))
    course = 0.5 + 0.5 * np.cos(v_ang - 1.4 * v_shift)
    rib = 0.5 + 0.5 * np.cos(u_ang)
    relief = (0.65 * (course * rib) + 0.35 * rib - 0.42) * float(depth)
    return (p + nrm * relief[:, None]).astype(np.float32)


def _running_stitch_patches(path, normal_hint=(0, -1, 0), pitch=0.009, dash_ratio=0.58,
                            radius=0.0012, lift=0.0011, sides=8):
    """Build physical 3D arched dashed hand-sewn running stitches along a seam path."""
    g = np.asarray(path, dtype=float).reshape(-1, 3)
    s_raw = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
    total = float(s_raw[-1])
    if total < 1e-6:
        return []
    n_st = max(2, int(round(total / float(pitch))))
    nh = unit(np.asarray(normal_hint, dtype=float))
    patches = []
    for i in range(n_st):
        s0 = (i + 0.5 * (1.0 - dash_ratio)) * (total / n_st)
        s1 = (i + 0.5 * (1.0 + dash_ratio)) * (total / n_st)
        ss = np.linspace(s0, s1, 7)
        pts = np.column_stack([np.interp(ss, s_raw, g[:, k]) for k in range(3)])
        arch = np.sin(np.pi * np.linspace(0.0, 1.0, 7))
        pts = pts + nh[None, :] * (float(lift) * arch - 0.35 * float(radius))[:, None]
        patches.append(sweep(pts, float(radius), sides=sides, closed=False, cap=True))
    return patches


def running_stitch(name, path, mat, normal_hint=(0, -1, 0), pitch=0.009,
                   dash_ratio=0.58, radius=0.0012, lift=0.0011):
    """Create physical 3D hand-sewn dashed running stitches along an apron, pocket or boot seam."""
    return combine(name, _running_stitch_patches(path, normal_hint, pitch, dash_ratio, radius, lift), mat)


def _felt_fuzz_patches(points, faces, count, length=0.0065, width=0.00055,
                       curl=0.38, seed=1803, outward_bias=0.40, center=None):
    """Generate dense, short, multi-angle curled needle-felted wool tufts with COLOR_0 gradient."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    rng = np.random.default_rng(int(seed))
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    tri_nrm = unit(cross)
    tri_ctr = (a + b + c) / 3.0
    ref_ctr = np.asarray(center, dtype=float) if center is not None else p.mean(axis=0)
    out_w = np.clip(np.sum(tri_nrm * unit(tri_ctr - ref_ctr), axis=1) + outward_bias, 0.10, 1.40)
    weights = np.maximum(area * out_w, 1e-12)
    ids = rng.choice(len(f), int(count), p=weights / weights.sum())
    bary = rng.dirichlet([1.0, 1.0, 1.0], int(count))
    root = (p[f[ids]] * bary[..., None]).sum(axis=1)
    normal = tri_nrm[ids]
    side = unit(np.cross(normal, rng.normal(size=root.shape)))
    drift = np.cross(side, normal)
    sz = float(length) * rng.uniform(0.42, 1.45, (int(count), 1))
    edge = side * float(width) * rng.uniform(0.40, 0.72, (int(count), 1))
    # Curled fuzzy felted silhouette: shorter, springier, higher normal lift for backlit fur halo.
    bend = float(curl) * rng.uniform(-1.0, 1.0, (int(count), 1))
    layers = []
    for t in (0.0, 0.35, 0.70, 1.0):
        c_pt = (root
                + sz * ((0.95 * t - 0.32 * t * t - 0.015) * normal
                        + (0.58 * t * t) * drift
                        + (bend * (t ** 1.6)) * side))
        layers.append(c_pt - edge * (1.0 - 0.85 * t))
        if t < 1.0:
            layers.append(c_pt + edge * (1.0 - 0.85 * t))
    pts_out = np.stack(layers, axis=1).astype(np.float32)
    idx = np.arange(int(count), dtype=np.int32)[:, None] * 7 + np.array(
        [0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5, 4, 5, 6], dtype=np.int32
    )
    shade = np.array([0.70, 0.70, 0.84, 0.84, 0.94, 0.94, 1.00], dtype=np.float32)
    vcol = np.ones((int(count), 7, 4), dtype=np.float32)
    vcol[:, :, :3] = shade[None, :, None]
    return pts_out.reshape(-1, 3), idx.reshape(-1, 3), vcol.reshape(-1, 4)


def felt_fuzz(obj, mat, count, length=0.0065, width=0.00055, curl=0.38,
              seed=1803, outward_bias=0.40, center=None):
    """Attach dense needle-felted wool silhouette fuzz to a plush/animal Blender mesh."""
    _require_bpy()
    if count <= 0:
        return None
    data = obj.data
    data.calc_loop_triangles()
    p = np.empty((len(data.vertices), 3), dtype='f')
    data.vertices.foreach_get("co", p.ravel())
    f = np.empty((len(data.loop_triangles), 3), dtype='i')
    data.loop_triangles.foreach_get("vertices", f.ravel())
    pts, idx, vcol = _felt_fuzz_patches(p, f, count, length, width, curl, seed, outward_bias, center)
    fuzz = mesh(name=obj.name + ".fibers", points=pts, faces=idx, mat=mat, vcol=vcol)
    fuzz.visible_shadow = False
    fuzz.parent = obj
    return fuzz


def displace_mesh(obj, strength=0.004, freq=14.0, seed=1803, slump=0.0):
    """Apply organic_displace() in-place on a Blender mesh object."""
    _require_bpy()
    data = obj.data
    data.calc_loop_triangles()
    p = np.empty((len(data.vertices), 3), dtype='f')
    data.vertices.foreach_get("co", p.ravel())
    f = np.empty((len(data.loop_triangles), 3), dtype='i')
    data.loop_triangles.foreach_get("vertices", f.ravel())
    new_p = organic_displace(p, f, strength=strength, freq=freq, seed=seed, slump=slump)
    data.vertices.foreach_set("co", new_p.ravel())
    data.update()
    return obj


def displace_knit(obj, rows=28, cols=44, depth=0.0028):
    """Apply knit_displace() in-place on a UV-mapped Blender garment mesh."""
    _require_bpy()
    data = obj.data
    if not data.uv_layers.active:
        raise ValueError("displace_knit requires an active UV layer on " + obj.name)
    data.calc_loop_triangles()
    p = np.empty((len(data.vertices), 3), dtype='f')
    data.vertices.foreach_get("co", p.ravel())
    f = np.empty((len(data.loop_triangles), 3), dtype='i')
    data.loop_triangles.foreach_get("vertices", f.ravel())
    uv_per_vert = np.zeros((len(data.vertices), 2), dtype=np.float32)
    uv_layer = data.uv_layers.active.data
    for poly in data.polygons:
        for li in poly.loop_indices:
            vi = data.loops[li].vertex_index
            uv_per_vert[vi] = uv_layer[li].uv
    new_p = knit_displace(p, f, uv_per_vert, rows=rows, cols=cols, depth=depth)
    data.vertices.foreach_set("co", new_p.ravel())
    data.update()
    return obj
