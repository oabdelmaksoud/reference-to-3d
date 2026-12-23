"""Multi-view 2D-mask-to-3D-face part back-projection and modular mesh splitting.

Adapted from VAST-AI-Research/GeoSAM2 (Apache-2.0 License, CVPR 2026) into pure
NumPy + PIL (zero PyTorch/CUDA requirement) with optional Blender (``bpy``)
multi-view depth rendering and semantic mesh separation helpers.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


def projection_matrix(
    fovy_deg: float,
    aspect: float = 1.0,
    near: float = 0.05,
    far: float = 20.0,
) -> np.ndarray:
    """Return an OpenGL / Blender right-handed perspective projection matrix (4, 4)."""
    fovy = math.radians(float(fovy_deg))
    f = 1.0 / math.tan(0.5 * fovy)
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = f / float(aspect)
    proj[1, 1] = f
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -(2.0 * far * near) / (far - near)
    proj[3, 2] = -1.0
    return proj


def project_points_to_views(
    points: np.ndarray,
    c2ws: np.ndarray,
    fovy_deg: float,
    img_h: int,
    img_w: int,
    near: float = 0.05,
    far: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D world points ``(P, 3)`` into ``V`` camera views ``c2ws (V, 4, 4)``.

    Returns:
        px: ``(V, P)`` integer column indices in ``[0, img_w - 1]``
        py: ``(V, P)`` integer row indices in ``[0, img_h - 1]`` (top-down image coords)
        depth: ``(V, P)`` positive camera-space linear depth ``-z_cam``
    """
    pts = np.asarray(points, dtype=np.float64)
    cams = np.asarray(c2ws, dtype=np.float64)
    V = cams.shape[0]
    P = pts.shape[0]
    pts_h = np.concatenate([pts, np.ones((P, 1), dtype=np.float64)], axis=1)  # (P, 4)

    w2cs = np.linalg.inv(cams)  # (V, 4, 4)
    proj = projection_matrix(fovy_deg, aspect=img_w / float(img_h), near=near, far=far)
    mvps = proj[None, :, :] @ w2cs  # (V, 4, 4)

    # Camera-space coordinates -> linear depth along -Z camera forward axis
    pos_cam = np.einsum("vij,pj->vpi", w2cs, pts_h)
    depth = -pos_cam[:, :, 2]

    # Clip-space -> NDC [-1, 1] -> pixel coords (u right, v down)
    pos_clip = np.einsum("vij,pj->vpi", mvps, pts_h)
    w = np.where(np.abs(pos_clip[:, :, 3]) < 1e-8, 1e-8, pos_clip[:, :, 3])
    ndc_x = pos_clip[:, :, 0] / w
    ndc_y = pos_clip[:, :, 1] / w

    u = (ndc_x + 1.0) * 0.5 * (img_w - 1)
    v = (1.0 - ndc_y) * 0.5 * (img_h - 1)
    px = np.rint(u).astype(np.int32)
    py = np.rint(v).astype(np.int32)
    return px, py, depth


def sample_face_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    samples_per_face: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample deterministic barycentric points per triangle face.

    Returns:
        pts: ``(F * S, 3)`` sampled 3D points
        face_normals: ``(F, 3)`` unit triangle normals
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(b - a, c - a)
    nrm_len = np.linalg.norm(cross, axis=1, keepdims=True)
    face_normals = cross / np.maximum(nrm_len, 1e-12)

    if samples_per_face <= 1:
        barys = [(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)]
    elif samples_per_face == 3:
        barys = [
            (0.60, 0.20, 0.20),
            (0.20, 0.60, 0.20),
            (0.20, 0.20, 0.60),
        ]
    else:
        barys = [
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            (0.64, 0.18, 0.18),
            (0.18, 0.64, 0.18),
            (0.18, 0.18, 0.64),
        ][:samples_per_face]

    chunks = [w0 * a + w1 * b + w2 * c for w0, w1, w2 in barys]
    # Interleave per face -> shape (F, S, 3) -> (F * S, 3)
    pts = np.stack(chunks, axis=1).reshape(-1, 3)
    return pts, face_normals


def backproject_2d_masks_to_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    masks_2d: np.ndarray,
    depth_maps: np.ndarray,
    c2ws: np.ndarray,
    fovy_deg: float,
    *,
    samples_per_face: int = 3,
    depth_tol: float = 0.02,
    normal_cos_thresh: float = 0.05,
) -> np.ndarray:
    """Back-project multi-view 2D integer part masks onto 3D mesh faces via visibility voting.

    Args:
        vertices: ``(N, 3)`` mesh vertex coordinates.
        faces: ``(F, 3)`` triangle vertex indices.
        masks_2d: ``(V, H, W)`` integer label maps (``0`` = background/unlabeled, ``1..K`` = part IDs).
        depth_maps: ``(V, H, W)`` positive linear camera-space depth per view.
        c2ws: ``(V, 4, 4)`` OpenGL/Blender camera-to-world matrices.
        fovy_deg: vertical field of view in degrees.
        samples_per_face: deterministic barycentric samples per triangle (1, 3, or 4).
        depth_tol: absolute depth visibility tolerance in scene units (metres).
        normal_cos_thresh: minimum dot(face_normal, toward_camera) to accept a vote.

    Returns:
        ``(F,)`` int32 array of per-face part labels (``0`` if occluded in all views).
    """
    masks = np.asarray(masks_2d, dtype=np.int32)
    depths = np.asarray(depth_maps, dtype=np.float64)
    cams = np.asarray(c2ws, dtype=np.float64)
    V, H, W = masks.shape
    F = len(faces)
    S = max(1, min(int(samples_per_face), 4))

    pts, face_nrm = sample_face_points(vertices, faces, samples_per_face=S)
    px, py, pt_depth = project_points_to_views(pts, cams, fovy_deg, H, W)

    # Check bounds, depth visibility, and front-facing normal visibility per view.
    in_bounds = (px >= 0) & (px < W) & (py >= 0) & (py < H) & (pt_depth > 0.0)
    px_c = np.clip(px, 0, W - 1)
    py_c = np.clip(py, 0, H - 1)

    v_idx = np.arange(V)[:, None]
    sampled_depth = depths[v_idx, py_c, px_c]
    sampled_label = masks[v_idx, py_c, px_c]
    depth_ok = np.abs(sampled_depth - pt_depth) <= float(depth_tol)

    # Front-facing check: camera position - sample point dotted with face normal
    cam_pos = cams[:, :3, 3]  # (V, 3)
    to_cam = cam_pos[:, None, :] - pts[None, :, :]
    to_cam_len = np.linalg.norm(to_cam, axis=2, keepdims=True)
    to_cam_dir = to_cam / np.maximum(to_cam_len, 1e-12)
    pt_nrm = np.repeat(face_nrm, S, axis=0)  # (F*S, 3)
    front_ok = np.einsum("vpj,pj->vp", to_cam_dir, pt_nrm) >= float(normal_cos_thresh)

    valid = in_bounds & depth_ok & front_ok & (sampled_label > 0)
    votes = np.where(valid, sampled_label, 0).reshape(V, F, S).transpose(1, 0, 2).reshape(F, V * S)

    max_lbl = int(masks.max())
    if max_lbl <= 0:
        return np.zeros(F, dtype=np.int32)

    # Vectorized majority vote per face (ignoring 0 votes)
    counts = np.zeros((F, max_lbl + 1), dtype=np.int32)
    row_ids = np.repeat(np.arange(F, dtype=np.int32), V * S)
    flat_votes = votes.ravel()
    nz = flat_votes > 0
    np.add.at(counts, (row_ids[nz], flat_votes[nz]), 1)

    counts[:, 0] = 0
    best = counts.argmax(axis=1).astype(np.int32)
    best[counts.max(axis=1) == 0] = 0
    return best


def build_face_adjacency(faces: np.ndarray) -> Dict[int, Set[int]]:
    """Build triangle edge-sharing adjacency graph in pure Python/NumPy."""
    f = np.asarray(faces, dtype=np.int32)
    edge_to_faces: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for fi in range(len(f)):
        v0, v1, v2 = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        for a, b in ((v0, v1), (v1, v2), (v2, v0)):
            e = (a, b) if a < b else (b, a)
            edge_to_faces[e].append(fi)
    adj: Dict[int, Set[int]] = defaultdict(set)
    for flist in edge_to_faces.values():
        if len(flist) == 2:
            f0, f1 = flist
            adj[f0].add(f1)
            adj[f1].add(f0)
        elif len(flist) > 2:
            for i in range(len(flist)):
                for j in range(i + 1, len(flist)):
                    adj[flist[i]].add(flist[j])
                    adj[flist[j]].add(flist[i])
    return adj


def label_components(face_labels: np.ndarray, adj: Dict[int, Set[int]]) -> List[Set[int]]:
    """Group faces into connected components sharing the same non-zero label."""
    visited: Set[int] = set()
    comps: List[Set[int]] = []
    n_f = len(face_labels)
    for fi in range(n_f):
        lbl = int(face_labels[fi])
        if fi in visited or lbl == 0:
            continue
        comp: Set[int] = set()
        stack = [fi]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.add(cur)
            for nb in adj.get(cur, ()):
                if nb not in visited and int(face_labels[nb]) == lbl:
                    stack.append(nb)
        comps.append(comp)
    return comps


def complete_face_labels(
    face_labels: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    min_component_ratio: float = 0.025,
    adjacent_iters: int = 64,
    knn_k: int = 3,
) -> np.ndarray:
    """Clean tiny stray label islands and fill occluded/unlabeled faces cleanly.

    Implements GeoSAM2's three-stage label completion in pure NumPy:
      1. Drop tiny disconnected components smaller than ``min_component_ratio``
         of the largest component in *both* face count and surface area.
      2. Flood-fill unlabeled faces via iterative edge-adjacency majority voting.
      3. Assign any remaining isolated unlabeled faces via k-NN centroid voting.
    """
    labels = np.asarray(face_labels, dtype=np.int32).copy()
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    if (labels > 0).sum() == 0:
        return labels

    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    centroids = (a + b + c) / 3.0
    adj = build_face_adjacency(f)

    # Stage 1: prune tiny noise islands
    comps = label_components(labels, adj)
    if comps and min_component_ratio > 0.0:
        comp_areas = [float(sum(areas[fi] for fi in comp)) for comp in comps]
        max_sz = max(len(comp) for comp in comps)
        max_ar = max(comp_areas)
        for comp, ar in zip(comps, comp_areas):
            if len(comp) < max_sz * min_component_ratio and ar < max_ar * min_component_ratio:
                for fi in comp:
                    labels[fi] = 0

    if (labels > 0).sum() == 0:
        return np.asarray(face_labels, dtype=np.int32).copy()

    # Stage 2: iterative adjacency majority flood-fill
    for _ in range(int(adjacent_iters)):
        unlabeled = np.flatnonzero(labels == 0)
        if len(unlabeled) == 0:
            break
        updates: Dict[int, int] = {}
        for fi in unlabeled:
            nbs = [int(labels[nb]) for nb in adj.get(int(fi), ()) if int(labels[nb]) != 0]
            if nbs:
                updates[int(fi)] = Counter(nbs).most_common(1)[0][0]
        if not updates:
            break
        for fi, lbl in updates.items():
            labels[fi] = lbl

    # Stage 3: pure-NumPy k-NN centroid fallback for any disconnected unlabeled faces
    rem = np.flatnonzero(labels == 0)
    if len(rem) > 0:
        known = np.flatnonzero(labels > 0)
        k = min(int(knn_k), len(known))
        known_pts = centroids[known]
        known_lbls = labels[known]
        # Chunked pairwise distance to keep peak memory bounded on large meshes.
        chunk = 1024
        for start in range(0, len(rem), chunk):
            sub = rem[start:start + chunk]
            diff = centroids[sub][:, None, :] - known_pts[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
            nn_lbls = known_lbls[nn]
            for idx_local, fi in enumerate(sub):
                labels[fi] = Counter(nn_lbls[idx_local].tolist()).most_common(1)[0][0]

    return labels


def render_multiview_depth(
    obj: Any,
    out_dir: Any,
    *,
    views: int = 12,
    resolution: int = 512,
    fovy_deg: float = 40.0,
    elevations_deg: Sequence[float] = (0.0, 22.0),
) -> Path:
    """Render multi-view RGB + exact linear Z-depth ``.npy`` + ``cameras.json`` in Blender."""
    import bpy
    from mathutils import Vector

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.render.resolution_x = int(resolution)
    scene.render.resolution_y = int(resolution)
    scene.view_layers[0].use_pass_z = True

    # Enable compositor depth viewer/file output via pure math from Render Layers Z pass
    scene.use_nodes = True
    ct = scene.node_tree
    ct.nodes.clear()
    rl = ct.nodes.new("CompositorNodeRLayers")
    comp = ct.nodes.new("CompositorNodeComposite")
    ct.links.new(rl.outputs["Image"], comp.inputs["Image"])
    fout = ct.nodes.new("CompositorNodeOutputFile")
    fout.base_path = str(out)
    fout.format.file_format = "OPEN_EXR"
    fout.format.color_depth = "32"
    fout.file_slots[0].path = "depth_"
    ct.links.new(rl.outputs["Depth"], fout.inputs[0])

    # Compute object bounding sphere
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    bmin = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    bmax = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    center = 0.5 * (bmin + bmax)
    radius = max((bmax - bmin).length * 0.5, 0.05)
    dist = radius / math.sin(math.radians(fovy_deg) * 0.5) * 1.18

    bpy.ops.object.camera_add()
    cam = scene.camera = bpy.context.object
    cam.data.sensor_fit = "VERTICAL"
    cam.data.angle_y = math.radians(fovy_deg)

    meta_views = []
    per_ring = max(1, int(math.ceil(views / len(elevations_deg))))
    idx = 0
    for el_deg in elevations_deg:
        el = math.radians(el_deg)
        for k in range(per_ring):
            if idx >= views:
                break
            az = 2.0 * math.pi * k / per_ring
            offset = Vector((
                math.cos(el) * math.sin(az),
                -math.cos(el) * math.cos(az),
                math.sin(el),
            )) * dist
            cam.location = center + offset
            cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
            bpy.context.view_layer.update()

            scene.frame_set(idx + 1)
            rgb_path = out / f"view_{idx:02d}.png"
            scene.render.filepath = str(rgb_path)
            bpy.ops.render.render(write_still=True)

            exr_path = out / f"depth_{idx + 1:04d}.exr"
            depth_npy = out / f"depth_{idx:02d}.npy"
            if exr_path.exists():
                dim = bpy.data.images.load(str(exr_path))
                px = np.asarray(dim.pixels[:], dtype=np.float32).reshape(resolution, resolution, 4)[::-1, :, 0]
                np.save(depth_npy, px)
                bpy.data.images.remove(dim)

            c2w = np.asarray(cam.matrix_world, dtype=np.float64).tolist()
            meta_views.append({
                "index": idx,
                "rgb": rgb_path.name,
                "depth": depth_npy.name,
                "c2w": c2w,
            })
            idx += 1

    meta_path = out / "cameras.json"
    meta_path.write_text(
        json.dumps({"fovy_deg": fovy_deg, "resolution": resolution, "views": meta_views}, indent=2)
    )
    return meta_path


def separate_mesh_by_labels(
    obj: Any,
    face_labels: Sequence[int],
    label_names: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Split a Blender mesh into clean named modular sub-objects by per-face part labels."""
    import bpy

    labels = np.asarray(face_labels, dtype=np.int32)
    mesh = obj.data
    if len(labels) != len(mesh.polygons):
        raise ValueError(f"Expected {len(mesh.polygons)} face labels, got {len(labels)}.")

    unique_ids = sorted({int(x) for x in labels if int(x) > 0})
    if not unique_ids:
        return {obj.name: obj}

    base_mat = mesh.materials[0] if len(mesh.materials) > 0 else None
    mesh.materials.clear()
    id_to_slot: Dict[int, int] = {}
    id_to_name: Dict[int, str] = {}
    for slot_idx, lid in enumerate(unique_ids):
        pname = (label_names or {}).get(lid, f"{obj.name}_Part_{lid}")
        mat = base_mat.copy() if base_mat is not None else bpy.data.materials.new(f"Mat_{pname}")
        mat.name = f"Mat_{pname}"
        mesh.materials.append(mat)
        id_to_slot[lid] = slot_idx
        id_to_name[lid] = pname

    fallback_slot = 0
    slot_arr = np.array([id_to_slot.get(int(x), fallback_slot) for x in labels], dtype=np.int32)
    mesh.polygons.foreach_set("material_index", slot_arr)
    mesh.update()

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.mesh.separate(type="MATERIAL")

    created: Dict[str, Any] = {}
    for cand in list(bpy.context.selected_objects):
        if cand.type != "MESH" or not cand.data.materials:
            continue
        mname = cand.data.materials[0].name
        for lid, pname in id_to_name.items():
            if mname == f"Mat_{pname}":
                cand.name = pname
                cand.data.name = pname
                while len(cand.data.materials) > 1:
                    for i in range(len(cand.data.materials) - 1, -1, -1):
                        if cand.data.materials[i].name != mname:
                            cand.data.materials.pop(index=i)
                created[pname] = cand
                break
    return created
