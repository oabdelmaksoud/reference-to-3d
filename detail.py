"""Reusable Blender geometry and PBR tools. All spatial inputs are metres.

Pure-NumPy geometry helpers (srgb_to_linear, hex_to_linear_rgba, grid, sweep,
patch builders) can be imported and unit-tested outside Blender without bpy.
"""
from pathlib import Path
import json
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
             vertex_color=False, coat=0.0, glow=0.0, transmission=0.0):
    """Use one tile set for multiple independently tintable materials.

    Supports opaque PBR wool/metal/leather/burlap, sheer translucent organza
    (pass alpha_mode='BLEND' or a folder containing alpha.png), and root-to-tip
    vertex color shading in both Cycles and glTF (vertex_color=True).
    ``coat`` from 0 to 1 is a clear film on top: wet leather, varnish, enamel. ``glow`` is the strength of
    light in the material's own color: about 2 for a lamp whose color still shows, more burns out to white.
    ``transmission`` from 0 to 1 is clear glass or water. All three are kept in the GLB.
    """
    _require_bpy()
    if min(coat, glow, transmission) < 0 or max(coat, transmission) > 1:
        raise ValueError("coat and transmission go from 0 to 1, and glow from 0 up")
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
    bs["Coat Weight"].default_value = coat
    bs["Coat Roughness"].default_value = 0.08
    bs["Transmission Weight"].default_value = transmission
    if glow:
        bs["Emission Color"].default_value = tint
        bs["Emission Strength"].default_value = glow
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

    about = folder / "tile.json"
    if about.exists():  # made by soft_tiles.py for one of the soft finishes
        tile = json.loads(about.read_text())
        mat["tile_kind"], mat["tile_size"] = tile["kind"], float(tile["size_m"])
        mat["tile_threads"], mat["map_level"] = int(tile["threads"]), float(tile["level"])

    def texture(filename, y, non_color=True):
        if not (folder / filename).exists():
            filename = str(Path(filename).with_suffix(".jpg"))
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


def _set_tint(mat, tint):
    """Change the color that a material() multiplies its texture and vertex colors by."""
    old = np.asarray(mat["expected_tint"], dtype=float)
    value = (*[float(v) for v in tint], 1.0)
    nodes = mat.node_tree.nodes
    sockets = [nodes.get("Principled BSDF").inputs["Base Color"]]
    sockets += [n.inputs[k] for n in nodes if n.bl_idname == "ShaderNodeMix" for k in (6, 7)]
    for socket in sockets:
        if not socket.is_linked and np.allclose(socket.default_value[:3], old, atol=1e-4):
            socket.default_value = value
    mat["expected_tint"] = list(value[:3])


def _shows_vertex_color(mat):
    return bool(mat and mat.use_nodes and any(
        node.bl_idname == "ShaderNodeVertexColor" for node in mat.node_tree.nodes))


def _joined(points, faces):
    """Return (kept, joined): the points to keep, and the faces through them, with points at one place made one.

    A round part starts and ends its turn at the same place and has a whole ring of points at each pole. While
    those are separate, shading breaks there: a hard line down the side and what looks like a hole in the middle.
    """
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    step = max(float(np.ptp(p, axis=0).max()), 1e-12) * 1e-6
    _, kept, new = np.unique(np.round((p - p.min(axis=0)) / step + 0.318).astype(np.int64), axis=0,
                             return_index=True, return_inverse=True)
    joined = new.reshape(-1)[np.asarray(faces, dtype=int).reshape(-1, 3)]
    return kept, joined


def mesh(name, points, faces, mat, uv=None, vcol=None, join=False):
    """Build a triangle mesh in bulk. UVs and optional vertex colors are per vertex.

    ``join`` makes points at the same place one, so that shading runs on across the seam of a round part.
    """
    _require_bpy()
    p = np.asarray(points, dtype='f').reshape(-1, 3)
    f = np.asarray(faces, dtype='i').reshape(-1, 3)
    if not np.isfinite(p).all() or f.min() < 0 or f.max() >= len(p):
        raise ValueError("Invalid surface")
    corners = f  # texture places stay with the points as given, since a seam has two
    if join:
        kept, joined = _joined(points, f)
        real = (joined != np.roll(joined, 1, axis=1)).all(axis=1)  # at a pole every second triangle has no area
        if real.any():
            p, f, corners = p[kept], joined[real].astype('i'), f[real]
            vcol = None if vcol is None else np.asarray(vcol).reshape(-1, 4)[kept]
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
        data.uv_layers.new().data.foreach_set("uv", tex[corners].ravel())
    if vcol is None and _shows_vertex_color(mat):
        vcol = np.ones((len(p), 4), dtype='f')  # without colors, Blender would render the part black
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


def surface(name, fn, mat, nu=128, nv=64, repeat=(1, 1), join=True):
    """Sample any vectorized parametric patch fn(u,v) -> (...,3). ``join`` closes the seam of a round one."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    p, f, tex = grid(fn(u, v), repeat)
    return mesh(name, p, f, mat, tex, join=join)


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
    return mesh(name, p, f, mat, uv, join=True)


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


def lathe(name, origin, axis, profile_rz, mat, nu=36, tile=None):
    """Build a watertight revolved solid from (radius, distance_along_axis) pairs.

    ``tile`` is the real size of the material's texture in metres. The texture then runs round the part, so
    ``brushed`` gives the fine rings of spun metal. For marks that lie any way, see lay_texture().
    """
    p, f, uv = _lathe_patch(origin, axis, profile_rz, nu=nu)
    if tile is not None:
        if tile <= 0:
            raise ValueError("tile is the size of the texture in metres")
        prof = np.asarray(profile_rz, float)
        along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))])
        around = np.linspace(0, max(1, round(TAU * prof[:, 0].max() / tile)), nu + 1)
        uv = np.stack(np.meshgrid(around, along / tile), -1).reshape(-1, 2)
    return mesh(name, p, f, mat, uv, join=True)


def lay_texture(obj, tile):
    """Lay the texture on a hard part at its real size, ``tile`` metres, from the side each face looks to.

    It neither stretches nor crowds at a pole or on a flat end, which suits marks without a direction:
    ``hammered``, ``aged_metal``, ``stone``. Give the part back.
    """
    if tile <= 0:
        raise ValueError("tile is the size of the texture in metres")
    data = obj.data
    points = np.empty(len(data.vertices) * 3, dtype='f')
    data.vertices.foreach_get("co", points)
    order = np.empty(len(data.loops), dtype='i')
    data.loops.foreach_get("vertex_index", order)
    normals = np.empty(len(data.polygons) * 3, dtype='f')
    data.polygons.foreach_get("normal", normals)
    counts = np.empty(len(data.polygons), dtype='i')
    data.polygons.foreach_get("loop_total", counts)
    side = np.repeat(np.abs(normals.reshape(-1, 3)).argmax(axis=1), counts)
    spots = points.reshape(-1, 3)[order] / tile
    pairs = np.array([(1, 2), (0, 2), (0, 1)])[side]  # the two directions across the one each face looks to
    layer = data.uv_layers.active or data.uv_layers.new()
    layer.data.foreach_set("uv", np.take_along_axis(spots, pairs, axis=1).astype('f').ravel())
    data.update()
    return obj


def torus(name, center, normal_axis, major_r, minor_r, mat, nu=36, nv=14, oval_aspect=1.0, major_dir=None):
    """Build a watertight circular or oval torus (key bows, eyelet rings, chain links)."""
    p, f, uv = _torus_patch(center, normal_axis, major_r, minor_r, nu, nv, oval_aspect, major_dir)
    return mesh(name, p, f, mat, uv, join=True)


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


def _refuse_tile(mat, what):
    if mat is not None and "tile_kind" in mat:
        raise ValueError(f"{what} have no UVs, so they cannot show the maps of {mat.name}: give them a plain material")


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
    _refuse_tile(mat, "Fibers")
    fuzz = mesh(name=obj.name + ".fibers", points=np.stack(layers, axis=1),
                faces=idx, mat=mat, vcol=vcol)
    fuzz.parent = obj
    return fuzz


def tuft_points(roots, normals, length, width, flow=(0.0, 0.0, -1.0), lift=0.35, seed=1803):
    """Return points (count, TUFT_RINGS, TUFT_SIDES, 3) and shades for thick locks combed along ``flow``.

    Each lock leaves its root, lies down along the surface in the direction of ``flow`` and ends in a
    point. ``lift`` is how far its middle stands off the surface, as a share of its length.
    """
    root, normal = np.asarray(roots, dtype=float), unit(np.asarray(normals, dtype=float))
    rng, count = np.random.default_rng(seed), len(root)
    along = np.asarray(flow, dtype=float) + rng.normal(0, 0.22 * np.linalg.norm(flow), (count, 3))
    along = along - (along * normal).sum(axis=1, keepdims=True) * normal
    along = unit(along)
    side = np.cross(normal, along)
    size = length * rng.uniform(0.65, 1.25, count)
    sway = rng.uniform(-0.22, 0.22, count)
    t = np.linspace(0.0, 1.0, TUFT_RINGS)
    path = (root[:, None]
            + (size[:, None] * t)[..., None] * along[:, None]
            + (size[:, None] * lift * (t - 0.75 * t * t) - 0.3 * width)[..., None] * normal[:, None]
            + (size[:, None] * sway[:, None] * t * t)[..., None] * side[:, None])
    thick = width * rng.uniform(0.75, 1.2, count)[:, None] * (0.55 + 0.9 * t) * np.sqrt(np.clip(1.0 - t ** 2.5, 0, 1))
    a = np.arange(TUFT_SIDES) * TAU / TUFT_SIDES
    ring = (np.cos(a)[:, None] * side[:, None, None] + 0.6 * np.sin(a)[:, None] * normal[:, None, None])
    shade = (0.62 + 0.38 * t ** 0.6)[None, :] * rng.uniform(0.86, 1.0, count)[:, None]
    shade = np.repeat(shade[..., None], TUFT_SIDES, axis=2) * (0.86 + 0.14 * np.sin(a))
    return path[:, :, None] + thick[..., None, None] * ring, shade


def tufts(name, obj, mat, count, length, width, flow=(0.0, 0.0, -1.0), lift=0.35, seed=1803):
    """Cover a part with thick combed locks: a fluffy tail, a mane, a shaggy ruff.

    ``length`` and ``width`` are in the part's units, ``flow`` is the way the locks are combed. The locks
    are one ordinary part, so they can be painted from a reference and can grow fibers() of their own.
    """
    _require_bpy()
    if count <= 0:
        raise ValueError("tufts() needs a count above zero")
    _refuse_tile(mat, "Locks")
    data = obj.data
    data.calc_loop_triangles()
    p, f = np.empty((len(data.vertices), 3)), np.empty((len(data.loop_triangles), 3), dtype=np.int32)
    data.vertices.foreach_get("co", p.ravel())
    data.loop_triangles.foreach_get("vertices", f.ravel())
    cross = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    area = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(f), count, p=area / area.sum())
    roots = (p[f[ids]] * rng.dirichlet([1, 1, 1], count)[..., None]).sum(axis=1)
    normals = _vertex_normals(p, f)[f[ids]].mean(axis=1)
    points, shade = tuft_points(roots, normals, length, width, flow, lift, seed)
    ring, turn = np.meshgrid(np.arange(TUFT_RINGS - 1), np.arange(TUFT_SIDES), indexing="ij")
    here, after = ring * TUFT_SIDES + turn, ring * TUFT_SIDES + (turn + 1) % TUFT_SIDES
    first = np.stack((here, after, after + TUFT_SIDES), -1)
    second = np.stack((here, after + TUFT_SIDES, here + TUFT_SIDES), -1)[:-1]  # the last ring is a single point
    faces = np.vstack((first.reshape(-1, 3), second.reshape(-1, 3)))
    colors = np.ones((count, TUFT_RINGS * TUFT_SIDES, 4), dtype=np.float32)
    colors[..., :3] = shade.reshape(count, -1, 1)
    offsets = np.arange(count)[:, None, None] * TUFT_RINGS * TUFT_SIDES
    locks = mesh(name, points.reshape(-1, 3), (offsets + faces).reshape(-1, 3), mat, vcol=colors.reshape(-1, 4))
    locks.parent = obj
    return locks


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


def weave_displace(points, faces, uv, cols=40, rows=40, depth=0.0015):
    """Displace a subdivided mesh along its normals with a plain weave: threads passing over and under.

    ``cols`` warp threads run along v and ``rows`` weft threads along u, per unit of ``uv``. The mesh
    needs about four points per thread. Burlap, linen and canvas read as cloth only with this relief.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    nrm = _vertex_normals(p, faces)
    tex = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    a, b = np.pi * float(cols) * tex[:, 0], np.pi * float(rows) * tex[:, 1]
    column = np.where(np.floor(a / np.pi) % 2 == 0, 1.0, -1.0)
    row = np.where(np.floor(b / np.pi) % 2 == 0, 1.0, -1.0)
    # In every second cell the warp thread is on top, in the others the weft: a checkerboard of ridges
    # that run along v and along u.
    warp = np.abs(np.sin(a)) * (0.5 + 0.5 * column * np.sin(b))
    weft = np.abs(np.sin(b)) * (0.5 - 0.5 * row * np.sin(a))
    relief = (2.0 * np.maximum(warp, weft) - 1.0) * float(depth)
    return (p + nrm * relief[:, None]).astype(np.float32)


def stitch_displace(points, faces, uv, cols=30, rows=30, depth=0.0018):
    """Displace a subdivided mesh along its normals with rows of knitted V stitches.

    Each of the ``cols`` columns is a pair of slanted, overlapping yarn legs, repeated ``rows`` times per
    unit of ``uv``. knit_displace() gives soft ribs instead.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    nrm = _vertex_normals(p, faces)
    tex = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    side = np.abs(2.0 * ((tex[:, 0] * float(cols)) % 1.0) - 1.0)  # 0 in the middle of a V, 1 between columns
    leg = np.sin(np.pi * np.clip(side, 0.0, 1.0)) ** 0.7
    along = (tex[:, 1] * float(rows) - 0.75 * side) % 1.0          # the legs rise away from the middle
    plump = np.sin(np.pi * along) ** 0.6
    # The slanted grooves between rows draw the V, so they are the deep ones. Deep grooves between the
    # columns as well would cut every leg into a bead.
    relief = (2.0 * (0.55 + 0.45 * leg) * plump - 1.0) * float(depth)
    return (p + nrm * relief[:, None]).astype(np.float32)


def wear_colors(points, faces, seed=1803, cavity=0.35, mottle=0.15, freq=45.0):
    """Return per-vertex RGBA shading that makes cloth look used: dark valleys, pale ridges, uneven dye.

    Multiply it into the base color (``material(vertex_color=True)``); it is neutral gray, so the part
    stays tintable. ``cavity`` is the share of darkening in creases and between threads, ``mottle`` the
    share of slow blotchy variation at ``freq`` waves per metre.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    nrm = _vertex_normals(p, f)
    total, count, reach = np.zeros_like(p), np.zeros(len(p)), np.zeros(len(p))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        for a, b in ((f[:, i], f[:, j]), (f[:, j], f[:, i])):
            np.add.at(total, a, p[b])
            np.add.at(count, a, 1.0)
            np.add.at(reach, a, np.linalg.norm(p[b] - p[a], axis=1))
    count = np.maximum(count, 1.0)
    # How far a point stands above the average of its neighbours, in edge lengths: ridge or valley.
    height = np.sum((p - total / count[:, None]) * nrm, axis=1) / np.maximum(reach / count, 1e-12)
    scale = float(np.percentile(np.abs(height), 95))
    height = np.clip(height / scale, -1.0, 1.0) if scale > 1e-6 else np.zeros(len(p))
    rng = np.random.default_rng(int(seed))
    blotch, amp, f_cur = np.zeros(len(p)), 1.0, float(freq)
    for _ in range(3):
        dirs = rng.normal(size=(4, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        blotch += amp * np.mean(np.sin((p @ dirs.T) * f_cur + rng.uniform(0.0, TAU, size=4)[None, :]), axis=1)
        amp *= 0.5
        f_cur *= 2.3
    shade = (1.0 - 0.5 * cavity - 0.5 * mottle) + 0.5 * cavity * height + 0.5 * mottle * np.clip(blotch, -1.0, 1.0)
    out = np.ones((len(p), 4), dtype=np.float32)
    out[:, :3] = np.clip(shade, 0.0, 1.0)[:, None]
    return out


def yarn(path, radius, plies=3, turns=8.0, sides=18, cap=True):
    """Return a patch for a strand of plied yarn: a rope whose grooves wind ``turns`` times along it.

    Hair, cords and tassels made of smooth tubes read as wire; plies read as spun wool.
    """
    if plies < 2:
        raise ValueError("Yarn needs at least two plies")
    points, faces, uv = sweep(path, radius, sides, cap=cap)
    path = np.asarray(path, float)
    cols, rings = sides + 1, len(path)
    along = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    along = along / max(along[-1], 1e-12)
    around = np.linspace(0, TAU, cols)
    groove = 0.86 + 0.14 * np.cos(plies * around[None, :] - TAU * float(turns) * along[:, None])
    ring_points = points[:rings * cols].reshape(rings, cols, 3)
    centers = path[:, None, :]
    points[:rings * cols] = (centers + (ring_points - centers) * groove[..., None]).reshape(-1, 3)
    return points, faces, uv


# What makes each soft material read as itself, at real size in metres. ``pitch`` is the distance between
# threads or stitches and ``depth`` their relief; ``grain`` is fine surface noise (height, waves per metre);
# ``wrinkle`` is slow creasing (height, waves per metre); ``cavity`` and ``mottle`` feed wear_colors();
# ``fuzz`` is loose fibers per square metre and their length.
SOFT_FINISHES = {
    "burlap": dict(relief="weave", pitch=0.0024, depth=0.00055, wrinkle=(0.0012, 22.0), cavity=0.60, mottle=0.18,
                   fuzz=(6.0e4, 0.0020)),
    # Linen threads are too fine to model: its weave belongs in the normal map, its slubs and creases here.
    "linen": dict(relief="grain", grain=(0.00028, 700.0), wrinkle=(0.0022, 26.0), cavity=0.50, mottle=0.35,
                  fuzz=(4.0e4, 0.0014)),
    "knit": dict(relief="knit", pitch=0.0050, depth=0.0011, wrinkle=(0.0015, 20.0), cavity=0.60, mottle=0.15,
                 fuzz=(1.2e5, 0.0030)),
    "felt": dict(relief="grain", grain=(0.00040, 900.0), wrinkle=(0.0024, 18.0), cavity=0.45, mottle=0.35,
                 fuzz=(6.0e5, 0.0026)),
    "leather": dict(relief="grain", grain=(0.00020, 1400.0), wrinkle=(0.0016, 30.0), cavity=0.55, mottle=0.40,
                    fuzz=(0.0, 0.0)),
    "wool": dict(relief="grain", grain=(0.00040, 1100.0), wrinkle=(0.0012, 30.0), cavity=0.50, mottle=0.30,
                 fuzz=(6.0e5, 0.0034)),
}
POINTS_PER_THREAD = 3.0
TUFT_RINGS, TUFT_SIDES = 9, 7  # points along and around one lock of tufts()
SAME_POINT = 1e-5  # metres at scale 1; closer points belong to one spot of the surface


def _metres_per_uv(points, faces, uv):
    """Return how many metres one unit of u and of v covers on the surface (area-weighted medians)."""
    p, tex = np.asarray(points, dtype=np.float64), np.asarray(uv, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    e1, e2 = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    d1, d2 = tex[f[:, 1]] - tex[f[:, 0]], tex[f[:, 2]] - tex[f[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    ok = np.abs(det) > 1e-14
    if not ok.any():
        raise ValueError("The mesh has no usable UV map")
    along_u = (e1[ok] * d2[ok, 1:2] - e2[ok] * d1[ok, 1:2]) / det[ok, None]
    along_v = (e2[ok] * d1[ok, 0:1] - e1[ok] * d2[ok, 0:1]) / det[ok, None]
    return float(np.median(np.linalg.norm(along_u, axis=1))), float(np.median(np.linalg.norm(along_v, axis=1)))


def _grain_displace(points, faces, strength, freq, seed):
    """Displace along the normals by random bumps, ``freq`` waves per metre in radians as in organic_displace().

    organic_displace() adds up a few straight waves. That suits slow creases, but as fine grain they
    cross like a weave.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)

    def random(cell):
        n = (cell * np.array([374761393, 668265263, 1274126177]) + int(seed) * 7919).sum(axis=-1).astype(np.uint32)
        n = (n ^ (n >> np.uint32(15))) * np.uint32(2654435761)
        n = (n ^ (n >> np.uint32(13))) * np.uint32(3266489917)
        return ((n ^ (n >> np.uint32(16))) & np.uint32(0xFFFFFF)) / float(0xFFFFFF)

    total = np.zeros(len(p))
    turn = np.array([[0.36, 0.48, -0.80], [-0.80, 0.60, 0.0], [0.48, 0.64, 0.60]])  # no grid lines along the axes
    for share, finer in ((0.7, 1.0), (0.3, 1.9)):
        at = (p @ (turn if finer == 1.0 else turn.T)) * (freq * finer / np.pi)
        cell = np.floor(at).astype(np.int64)
        near = at - cell
        near = near * near * (3.0 - 2.0 * near)
        level = np.zeros(len(p))
        for corner in np.ndindex(2, 2, 2):
            weight = np.prod(np.where(corner, near, 1.0 - near), axis=1)
            level += weight * random(cell + np.array(corner))
        total += share * (2.0 * level - 1.0)
    return p + _vertex_normals(p, faces) * (float(strength) * 1.6 * total)[:, None]


def _spec(kind, scale, stitch, relief):
    """Return a finish at the wanted size, in real metres."""
    if kind not in SOFT_FINISHES:
        raise ValueError(f"Unknown finish {kind!r}: use one of {sorted(SOFT_FINISHES)}")
    spec = dict(SOFT_FINISHES[kind])
    if stitch is not None:
        if "pitch" not in spec:
            raise ValueError(f"{kind} has no threads to size: stitch is for burlap and knit")
        if stitch <= 0:
            raise ValueError("stitch must be above zero")
        spec["depth"] *= min(stitch / (spec["pitch"] * scale), 2.0)  # large stitches are flatter for their size
        spec["pitch"] = stitch / scale
    if relief < 0:
        raise ValueError("relief cannot be negative")
    for key in ("wrinkle", "grain"):
        if key in spec:
            spec[key] = (spec[key][0] * relief, spec[key][1])
    if "depth" in spec:
        spec["depth"] *= relief
    return spec


def finish_points(points, faces, uv, kind, seed=1803, scale=1.0, stitch=None, relief=1.0):
    """Give a smooth soft surface the relief and wear of ``kind``: one of :data:`SOFT_FINISHES`.

    Returns the moved points, the wear_colors() to multiply into the base color, and a report. Sizes
    are in metres at real size; pass ``scale`` for a character built larger or smaller than life. The
    thread count follows the surface's size, not its UV repeat.
    """
    spec = _spec(kind, scale, stitch, relief)
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    start = p
    report = dict(kind=kind, relief=spec["relief"], metres_per_uv=_metres_per_uv(p, f, uv))
    strength, freq = spec["wrinkle"]
    if strength:
        p = organic_displace(p, f, strength=strength * scale, freq=freq / scale, seed=seed).astype(np.float64)
    if spec["relief"] in ("weave", "knit"):
        pitch = spec["pitch"] * scale
        edge = float(np.median(np.linalg.norm(p[f[:, 1]] - p[f[:, 0]], axis=1)))
        if edge * POINTS_PER_THREAD > pitch:
            raise ValueError(
                f"{kind} relief needs points no more than {1000 * pitch / POINTS_PER_THREAD:.2f} mm apart; "
                f"this mesh has them {1000 * edge:.2f} mm apart. Build it with more divisions.")
        metres_u, metres_v = _metres_per_uv(p, f, uv)
        cols, rows = max(1, round(metres_u / pitch)), max(1, round(metres_v / pitch))
        displace = weave_displace if spec["relief"] == "weave" else stitch_displace
        p = displace(p, f, uv, cols=cols, rows=rows, depth=spec["depth"] * scale).astype(np.float64)
        report.update(thread_pitch_m=pitch, threads_per_uv=(cols, rows))
    else:
        height, waves = spec["grain"]
        p = _grain_displace(p, f, height * scale, waves / scale, seed + 1)
    colors = wear_colors(p, f, seed=seed, cavity=spec["cavity"], mottle=spec["mottle"], freq=45.0 / scale)
    # Where the two edges of a tube meet, each got its own relief. Bring them together or a slit opens.
    _, group = np.unique(np.round(start / (SAME_POINT * scale)).astype(np.int64), axis=0, return_inverse=True)
    group = group.ravel()
    count = np.bincount(group)
    if len(count) < len(p):
        p = np.stack([np.bincount(group, p[:, k]) / count for k in range(3)], axis=1)[group]
        shade = (np.bincount(group, colors[:, 0]) / count)[group]
        colors[:, :3] = shade[:, None].astype(np.float32)
    return p.astype(np.float32), colors, report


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
    _refuse_tile(mat, "Fibers")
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


MAX_GRAIN_STRETCH = 1.6  # above this, grain laid along the UVs shows as streaks


def _uv_stretch(points, uv):
    """Return how unevenly a tile lies on triangles: the 90th percentile over the surface, 1 being perfect.

    ``points`` has shape (n, 3, 3) and ``uv`` (n, 3, 2), both in metres.
    """
    e1, e2 = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    area = np.linalg.norm(np.cross(e1, e2), axis=1)
    good = (np.abs(det) > 1e-14) & (area > 1e-14)
    if not good.any():
        return float("inf")
    e1, e2, d1, d2, det = e1[good], e2[good], d1[good], d2[good], det[good, None]
    du = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det
    dv = (e2 * d1[:, :1] - e1 * d2[:, :1]) / det
    uu, vv, cross = (du * du).sum(1), (dv * dv).sum(1), (du * dv).sum(1)
    half, root = (uu + vv) / 2, np.sqrt(((uu - vv) / 2) ** 2 + cross ** 2)
    # Both a skewed tile and one of the wrong size count.
    ratio = np.sqrt(np.maximum(half + root, 1 / np.maximum(half - root, 1e-9)))
    order = np.argsort(ratio)
    total = np.cumsum(area[good][order])
    return float(ratio[order][np.searchsorted(total, 0.9 * total[-1])])


def _box_uv(points, normals):
    """Lay UVs in metres from the nearest of the six box sides, never mirrored: a mirrored tile looks sunken."""
    axis = np.abs(normals).argmax(axis=1)
    sign = np.where(np.take_along_axis(normals, axis[:, None], 1)[:, 0] < 0, -1.0, 1.0)
    across, up = np.array([1, 0, 0])[axis], np.array([2, 2, 1])[axis]
    rows = np.arange(len(points))
    turn = np.where(axis == 1, -sign, sign)
    return np.stack((points[rows, across] * turn, points[rows, up]), axis=1)


def _tube_edges_meet(points, loop_uv, k, tolerance):
    """Return whether the first and last edge of a part along UV direction ``k`` lie on each other."""
    ends = []
    for edge in (loop_uv[:, k].min(), loop_uv[:, k].max()):
        there = np.abs(loop_uv[:, k] - edge) < 1e-6
        order, spots = np.unique(np.round(loop_uv[there, 1 - k], 6), return_index=True)
        ends.append((order, points[there][spots]))
    (first, a), (last, b) = ends
    return len(first) == len(last) and np.allclose(a, b, atol=tolerance)


def _fit_tile(data, loop_uv, points, report, mat, scale):
    """Lay the UVs so that a soft_tiles.py tile has its real size and its fibers follow the modeled threads."""
    if mat is None or "tile_kind" not in mat:
        return
    corners = np.empty(len(data.loops), dtype=np.int32)
    data.loops.foreach_get("vertex_index", corners)
    real = mat["tile_size"] * scale
    if mat["tile_threads"]:
        repeat = np.array(report["threads_per_uv"], dtype=float) / mat["tile_threads"]
    else:
        repeat = np.array(report["metres_per_uv"]) / real
        for k in (0, 1):  # where the two edges of a tube meet, the tile must meet itself
            if _tube_edges_meet(points[corners], loop_uv, k, SAME_POINT * scale):
                span = max(float(np.ptp(loop_uv[:, k])), 1e-9)
                repeat[k] = max(1.0, round(repeat[k] * span)) / span
    new_uv = loop_uv * repeat
    report["tile_repeat"] = tuple(repeat)
    if mat["tile_kind"] in ("felt", "leather", "wool"):  # grain without a direction
        tri_loops, owner = np.empty(3 * len(data.loop_triangles), dtype=np.int32), np.empty(len(data.loop_triangles), dtype=np.int32)
        data.loop_triangles.foreach_get("loops", tri_loops)
        data.loop_triangles.foreach_get("polygon_index", owner)
        tri_loops = tri_loops.reshape(-1, 3)
        spots = points[corners[tri_loops]].astype(float)
        report["tile_stretch"] = _uv_stretch(spots, new_uv[tri_loops] * real)
        if report["tile_stretch"] > MAX_GRAIN_STRETCH:
            counts = np.empty(len(data.polygons), dtype=np.int32)
            data.polygons.foreach_get("loop_total", counts)
            # From the shape before its relief: creases would send neighboring faces to different sides.
            normals = np.zeros((len(counts), 3))
            np.add.at(normals, owner, np.cross(spots[:, 1] - spots[:, 0], spots[:, 2] - spots[:, 0]))
            new_uv = _box_uv(points[corners], np.repeat(normals, counts, axis=0)) / real
            report["tile_repeat"] = "box"
    data.uv_layers.active.data.foreach_set("uv", new_uv.astype('f').ravel())


def fit_under_white(colors):
    """Bring vertex colors above 1 into range, keeping their hue and the shading of their pale areas.

    Cutting them off at 1 would leave a pale part flat. Instead the brightest tones bend smoothly toward
    white, as on film, and darker ones stay as they are. The further above 1 they reach, the earlier it starts.
    """
    colors = np.maximum(np.asarray(colors, dtype=float), 0.0)
    level = colors.max(axis=1)
    over = float(np.percentile(level, 98)) - 1.0
    if over > 0.0:
        room = min(0.5 * over, 0.6)
        knee = 1.0 - room
        bent = knee + room * (1.0 - np.exp(-np.maximum(level - knee, 0.0) / room))
        colors = colors * np.where(level > knee, bent / np.maximum(level, 1e-9), 1.0)[:, None]
    return colors / np.maximum(colors.max(axis=1, keepdims=True), 1.0)


def soft_finish(obj, kind, fiber_mat=None, seed=1803, scale=1.0, fuzz=1.0, stitch=None, relief=1.0):
    """Turn a smooth soft part into ``kind`` in place: relief, creases, wear shading and loose fibers.

    ``kind`` is one of :data:`SOFT_FINISHES`. The part's material must come from
    ``material(vertex_color=True)`` so the wear shading shows. Fibers are added as ``<part>.fibers``
    when ``fiber_mat`` is given; ``fuzz`` scales how many. Returns a report of what was done.

    Wear only darkens, so the material is raised once to keep the part at the color it was given. Give
    parts without a finish a material of their own, or they come out too pale.
    """
    _require_bpy()
    data = obj.data
    if not data.uv_layers.active:
        raise ValueError("soft_finish requires an active UV layer on " + obj.name)
    for slot in obj.material_slots:
        made_for = slot.material.get("tile_kind", kind) if slot.material else kind
        if made_for != kind:
            raise ValueError(f"{slot.material.name} has a {made_for} tile, but {obj.name} is to be {kind}")
    if not any(_shows_vertex_color(slot.material) for slot in obj.material_slots):
        raise ValueError(obj.name + " would not show its wear: create its material with vertex_color=True")
    data.calc_loop_triangles()
    p = np.empty((len(data.vertices), 3), dtype='f')
    data.vertices.foreach_get("co", p.ravel())
    f = np.empty((len(data.loop_triangles), 3), dtype='i')
    data.loop_triangles.foreach_get("vertices", f.ravel())
    loop_vertex = np.empty(len(data.loops), dtype='i')
    data.loops.foreach_get("vertex_index", loop_vertex)
    loop_uv = np.empty((len(data.loops), 2), dtype='f')
    data.uv_layers.active.data.foreach_get("uv", loop_uv.ravel())
    uv = np.zeros((len(p), 2), dtype='f')
    uv[loop_vertex] = loop_uv
    new_p, colors, report = finish_points(p, f, uv, kind, seed=seed, scale=scale, stitch=stitch, relief=relief)
    data.vertices.foreach_set("co", new_p.ravel())
    spec = SOFT_FINISHES[kind]
    wear_level = 1.0 - 0.5 * spec["cavity"] - 0.5 * spec["mottle"]
    _fit_tile(data, loop_uv, p, report, obj.active_material, scale)
    for slot in obj.material_slots:
        mat = slot.material
        raise_by = 1.0 / (wear_level * mat.get("map_level", 1.0)) if mat else 1.0
        if not _shows_vertex_color(mat) or "expected_tint" not in mat:
            continue
        if "given_tint" not in mat:
            mat["given_tint"] = list(mat["expected_tint"])
            _set_tint(mat, np.minimum(np.asarray(mat["given_tint"]) * raise_by, 1.0))
        # Near white, or with another finish on the same material, the tint cannot do it all: lighten the wear.
        missing = np.asarray(mat["given_tint"]) * raise_by / np.maximum(np.asarray(mat["expected_tint"]), 1e-6)
        if mat == obj.active_material:
            colors[:, :3] = fit_under_white(colors[:, :3] * missing)
    attr = data.color_attributes.get("Color")
    if attr is not None and attr.domain != "POINT":
        data.color_attributes.remove(attr)
        attr = None
    attr = attr or data.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
    attr.data.foreach_set("color", colors.ravel())
    data.update()
    density, length = SOFT_FINISHES[kind]["fuzz"]
    a, b, c = new_p[f[:, 0]], new_p[f[:, 1]], new_p[f[:, 2]]
    area = 0.5 * float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
    count = int(density * fuzz * area / (scale * scale)) if fiber_mat is not None else 0
    if count:
        if kind == "felt":
            felt_fuzz(obj, fiber_mat, count, length=length * scale, width=0.00022 * scale, seed=seed)
        else:
            fibers(obj, fiber_mat, count, length * scale, 0.0002 * scale, seed=seed)
    report.update(fibers=count, area_m2=area)
    return report


MAX_SURFACE_POINTS = 1_500_000


def _faces_inward(grid):
    """Return whether a grid of points, shaped (nv, nu, 3), has its front on the inside of its own curve.

    Relief, fibers and paint all go on the front, so an inside-out part would come out bare.
    """
    p = np.asarray(grid, dtype=float)
    area = np.cross(p[:-1, 1:] - p[:-1, :-1], p[1:, :-1] - p[:-1, :-1])
    middle = (p[:-1, :-1] + p[1:, 1:]) / 2
    outward = (area * (middle - middle.reshape(-1, 3).mean(axis=0))).sum(axis=-1)
    return float(outward.sum()) < -1e-3 * float(np.abs(outward).sum())


def _evenly(fn):
    """Return the same shape with its points spread evenly, so threads keep their size and corners do not bunch."""
    line = np.linspace(0, 1, 193)
    p = np.asarray(fn(*np.meshgrid(line, line)), dtype=float)
    steps = []
    for axis in (1, 0):
        length = np.linalg.norm(np.diff(p, axis=axis), axis=2).mean(axis=1 - axis)
        if length.max() < 1.15 * max(length.min(), 1e-12) or length.sum() <= 0:
            steps.append(line)
            continue
        length = np.maximum(length, 0.02 * length.mean())
        steps.append(np.r_[0.0, length.cumsum()] / length.sum())
    return lambda u, v: fn(np.interp(u, steps[0], line), np.interp(v, steps[1], line))


SMALL_STITCH, WIDE_STITCH = 0.005, 0.008  # from the first to the second, stitches get more points, to show each V


def soft_surface(name, fn, mat, kind, fiber_mat=None, repeat=(1, 1), seed=1803, scale=1.0, fuzz=1.0, flip=None,
                 stitch=None, relief=1.0):
    """Build a parametric patch as soft material ``kind``, dense enough for its threads to show.

    Like surface() followed by soft_finish(), with the divisions chosen from the part's real size. A
    closed tube or ball that ``fn`` describes inside out is turned, so its finish ends up on the outside.
    An open patch keeps the front it has, since either side may be meant: ``flip=True`` turns it.
    ``stitch`` is the width of one knitted V or burlap thread in metres: measure it in the picture.
    ``relief`` deepens or flattens threads, grain and creases. ``scale`` is only for a model built larger or
    smaller than life. soft_shapes.py has ready shapes for ``fn``.
    """
    _require_bpy()
    spec = _spec(kind, scale, stitch, relief)
    fn = _evenly(fn)
    points_per_thread = np.interp(spec.get("pitch", 0.0) * scale, (SMALL_STITCH, WIDE_STITCH), (POINTS_PER_THREAD + 1.0, 9.0))
    spacing = scale * (spec["pitch"] / points_per_thread if "pitch" in spec else 2.0 / spec["grain"][1])
    u, v = np.meshgrid(np.linspace(0, 1, 97), np.linspace(0, 1, 97))
    p = np.asarray(fn(u, v), dtype=float)
    across = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(axis=1).max()
    along = np.linalg.norm(np.diff(p, axis=0), axis=2).sum(axis=0).max()
    nu, nv = max(8, int(np.ceil(across / spacing))), max(8, int(np.ceil(along / spacing)))
    if (nu + 1) * (nv + 1) > MAX_SURFACE_POINTS:
        raise ValueError(f"{name} would need {(nu + 1) * (nv + 1):,} points as {kind}: split it into parts, "
                         "or pass a larger scale if it was built larger than life.")
    if flip is None:
        wraps = np.allclose(p[:, 0], p[:, -1], atol=1e-6 * max(across, along))
        flip = wraps and _faces_inward(p)
    if flip:
        shape = fn
        fn = lambda u, v: shape(1.0 - u, v)  # noqa: E731  (the same shape, wound the other way round)
    obj = surface(name, fn, mat, nu, nv, repeat, join=False)  # the finish sets its own shading across the seam
    return obj, soft_finish(obj, kind, fiber_mat=fiber_mat, seed=seed, scale=scale, fuzz=fuzz,
                            stitch=stitch, relief=relief)
