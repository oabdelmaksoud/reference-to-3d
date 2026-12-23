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
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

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


def build_face_adjacency(
    faces: np.ndarray,
    vertices: Optional[np.ndarray] = None,
    weld_eps: float = 1e-4,
) -> Dict[int, Set[int]]:
    """Build triangle edge-sharing adjacency graph, optionally welding UV seams.

    When ``vertices`` is provided and ``weld_eps > 0``, coincident 3D vertex
    positions are quantized to a ``weld_eps`` grid before pairing edges so
    glTF/OBJ UV seam splits never shatter continuous regions (such as faces or
    garments) into disconnected islands.
    """
    f = np.asarray(faces, dtype=np.int32)
    if vertices is not None and weld_eps > 0.0 and len(f) > 0:
        v = np.asarray(vertices, dtype=np.float64)
        q = np.rint(v / float(weld_eps)).astype(np.int64)
        q -= q.min(axis=0)
        strides = (q.max(axis=0) + 2).astype(np.int64)
        keys = q[:, 0] * (strides[1] * strides[2]) + q[:, 1] * strides[2] + q[:, 2]
        _, inv = np.unique(keys, return_inverse=True)
        f = inv[f].astype(np.int32)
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
    locked_labels: Sequence[int] = (),
    weld_eps: float = 1e-4,
) -> np.ndarray:
    """Clean tiny stray label islands and fill occluded/unlabeled faces cleanly.

    Implements GeoSAM2's three-stage label completion in pure NumPy:
      1. Drop tiny disconnected components smaller than ``min_component_ratio``
         of the largest component in *both* face count and surface area
         (skipping any label listed in ``locked_labels`` so precision micro-parts
         like eyes, stitched smiles, buttons, or brass snaps are never pruned).
      2. Flood-fill unlabeled faces via iterative UV-seam-welded adjacency voting.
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
    adj = build_face_adjacency(f, vertices=v, weld_eps=weld_eps)
    locked_set = {int(x) for x in locked_labels}

    # Stage 1: prune tiny noise islands (never prune protected micro-parts)
    comps = label_components(labels, adj)
    if comps and min_component_ratio > 0.0:
        comp_areas = [float(sum(areas[fi] for fi in comp)) for comp in comps]
        max_sz = max(len(comp) for comp in comps)
        max_ar = max(comp_areas)
        for comp, ar in zip(comps, comp_areas):
            first_lbl = int(labels[next(iter(comp))])
            if first_lbl in locked_set:
                continue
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


def _query_spatial_knn(points: np.ndarray, k: int) -> np.ndarray:
    """Return ``(N, k)`` nearest-neighbor indices in 3D space (cKDTree if available, else chunked NumPy)."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    k_eff = max(1, min(int(k), n))
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        _, nn = tree.query(pts, k=k_eff, workers=-1)
        return np.asarray(nn, dtype=np.int32).reshape(n, k_eff)
    except Exception:
        out = np.empty((n, k_eff), dtype=np.int32)
        chunk = 512
        for start in range(0, n, chunk):
            sub = pts[start:start + chunk]
            diff = sub[:, None, :] - pts[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            nn = np.argpartition(d2, k_eff - 1, axis=1)[:, :k_eff]
            out[start:start + chunk] = nn
        return out


def refine_labels_spatial_knn(
    face_labels: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    k_values: Sequence[int] = (48, 160),
    consensus: float = 0.60,
    passes: int = 3,
    locked_labels: Sequence[int] = (),
    active_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """UV-seam-immune multi-scale 3D spatial k-NN consensus label cleanup.

    Removes shadowed stitch-valley speckles, highlight flecks, and tiny
    color-threshold freckles trapped inside textured regions without eroding
    curved part boundaries (such as diagonal hairlines, collars, or hems, where
    local consensus stays near 50% < ``consensus``).

    Protected ``locked_labels`` (e.g., glossy bead eyes, stitched smiles, brass
    snaps) are never eroded into surrounding labels, while enclosed speckles
    *inside* a locked micro-part are still cleanly filled into that locked label.
    """
    labels = np.asarray(face_labels, dtype=np.int32).copy()
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    n_f = len(f)
    if n_f == 0:
        return labels

    centroids = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0
    if active_mask is not None:
        sub_idx = np.flatnonzero(np.asarray(active_mask, dtype=bool))
    else:
        sub_idx = np.arange(n_f, dtype=np.int32)
    if len(sub_idx) < 4:
        return labels

    sub_pts = centroids[sub_idx]
    locked_set = {int(x) for x in locked_labels}
    thresh = float(consensus)

    for scale_i, k_req in enumerate(k_values):
        k_eff = min(int(k_req), len(sub_idx))
        if k_eff < 3:
            continue
        nn = _query_spatial_knn(sub_pts, k_eff)
        n_pass = int(passes) if scale_i == 0 else 1
        scale_thresh = thresh if scale_i == 0 else max(thresh, 0.68)

        for _ in range(n_pass):
            cur = labels[sub_idx]
            nb_l = cur[nn]  # (M, k_eff)
            uniq = [int(u) for u in np.unique(cur) if int(u) > 0]
            if len(uniq) <= 1:
                break
            best_frac = np.zeros(len(sub_idx), dtype=np.float32)
            best_lbl = cur.copy()
            for u in uniq:
                frac = (nb_l == u).mean(axis=1)
                better = frac > best_frac
                best_frac[better] = frac[better]
                best_lbl[better] = u

            new_cur = cur.copy()
            flip = (best_lbl != cur) & (best_frac >= scale_thresh)
            if locked_set:
                is_locked = np.isin(cur, list(locked_set))
                # Never erode a locked micro-part; still allow speckles inside a locked part to fill in.
                flip &= ~is_locked
            new_cur[flip] = best_lbl[flip]
            if not np.any(new_cur != cur):
                break
            labels[sub_idx] = new_cur

    return labels


def audit_label_cleanliness(
    face_labels: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    k: int = 48,
    speckle_consensus: float = 0.72,
    locked_labels: Sequence[int] = (),
    max_speckle_ratio: float = 0.005,
) -> Dict[str, Any]:
    """Quantitatively audit a modular segmentation for trapped speckles/freckles.

    Counts non-locked faces whose 3D ``k``-NN neighborhood has at least
    ``speckle_consensus`` agreement on a *different* label — the exact signature
    of shadowed stitch-valley freckles or stray highlight specks that cause dark
    mottling under per-part tint multiplication.
    """
    labels = np.asarray(face_labels, dtype=np.int32)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    n_f = len(f)
    if n_f == 0:
        return {"total_faces": 0, "speckle_count": 0, "speckle_ratio": 0.0, "passed": True}

    centroids = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0
    k_eff = min(int(k), n_f)
    nn = _query_spatial_knn(centroids, k_eff)
    nb_l = labels[nn]
    uniq = [int(u) for u in np.unique(labels) if int(u) > 0]
    best_frac = np.zeros(n_f, dtype=np.float32)
    best_lbl = labels.copy()
    for u in uniq:
        frac = (nb_l == u).mean(axis=1)
        better = frac > best_frac
        best_frac[better] = frac[better]
        best_lbl[better] = u

    speckle = (best_lbl != labels) & (best_frac >= float(speckle_consensus))
    if locked_labels:
        speckle &= ~np.isin(labels, [int(x) for x in locked_labels])
    cnt = int(speckle.sum())
    ratio = float(cnt / max(n_f, 1))
    return {
        "total_faces": int(n_f),
        "speckle_count": cnt,
        "speckle_ratio": round(ratio, 6),
        "unique_labels": uniq,
        "passed": bool(ratio <= float(max_speckle_ratio)),
    }


def refine_labels_multimodal_mrf(
    face_labels: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    face_rgb: Optional[np.ndarray] = None,
    face_roughness: Optional[np.ndarray] = None,
    face_metallic: Optional[np.ndarray] = None,
    weld_eps: float = 1e-4,
    iterations: int = 8,
    data_weight: float = 1.25,
    smooth_weight: float = 1.0,
    rgb_sigma: float = 0.18,
    roughness_sigma: float = 0.14,
    metallic_sigma: float = 0.20,
    normal_sigma: float = 0.35,
    locked_labels: Sequence[int] = (),
) -> np.ndarray:
    """Multi-modal 3D Potts-MRF / bilateral Graph-Cut label refinement.

    Minimizes the discrete pairwise energy over UV-seam-welded 3D face adjacency:

        E(L) = sum_i data_weight * [L_i != L_i^0]
             + sum_(i,j) smooth_weight * w_ij * [L_i != L_j]

    where each edge coupling ``w_ij`` decays exponentially across:
      - PBR roughness contrast (e.g., matte yarn ``0.93`` vs. glossy leather ``0.40``),
      - PBR metallic contrast (e.g., brass hardware ``1.0`` vs. dielectric cloth ``0.0``),
      - RGB albedo contrast, and
      - dihedral surface-normal crease angle ``(1 - n_i . n_j)``.

    Edges crossing a real material or geometric boundary receive near-zero
    coupling weight (blocking cross-part bleed even when two touching parts
    share identical RGB color), while interior speckles and stitch-valley
    outliers are cleanly absorbed into their surrounding part.
    """
    init = np.asarray(face_labels, dtype=np.int32).copy()
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    n_f = len(f)
    if n_f == 0:
        return init

    adj = build_face_adjacency(f, vertices=v, weld_eps=weld_eps)
    # Build flat directed edge arrays (u -> v) for fast vectorized message passing
    eu_list: List[int] = []
    ev_list: List[int] = []
    for fi, nbs in adj.items():
        for fj in nbs:
            if fi < fj:
                eu_list.append(fi)
                ev_list.append(fj)
    if not eu_list:
        return init
    eu = np.asarray(eu_list, dtype=np.int32)
    ev = np.asarray(ev_list, dtype=np.int32)

    # Compute unit face normals for dihedral crease weighting
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    nrm = np.cross(e1, e2)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)

    # Pairwise bilateral edge affinity w_ij in (0, 1]
    cos_ang = np.clip(np.einsum("ij,ij->i", nrm[eu], nrm[ev]), -1.0, 1.0)
    w_edge = np.exp(-((1.0 - cos_ang) / max(float(normal_sigma), 1e-4)))

    if face_rgb is not None:
        rgb = np.asarray(face_rgb, dtype=np.float64)
        d2_rgb = np.sum((rgb[eu] - rgb[ev]) ** 2, axis=1)
        w_edge *= np.exp(-0.5 * d2_rgb / max(float(rgb_sigma) ** 2, 1e-6))
    if face_roughness is not None:
        rgh = np.asarray(face_roughness, dtype=np.float64).ravel()
        d2_r = (rgh[eu] - rgh[ev]) ** 2
        w_edge *= np.exp(-0.5 * d2_r / max(float(roughness_sigma) ** 2, 1e-6))
    if face_metallic is not None:
        met = np.asarray(face_metallic, dtype=np.float64).ravel()
        d2_m = (met[eu] - met[ev]) ** 2
        w_edge *= np.exp(-0.5 * d2_m / max(float(metallic_sigma) ** 2, 1e-6))

    w_edge = (float(smooth_weight) * w_edge).astype(np.float64)

    # Symmetric directed edge lists
    src = np.concatenate([eu, ev])
    dst = np.concatenate([ev, eu])
    w_dir = np.concatenate([w_edge, w_edge])

    uniq = [int(u) for u in np.unique(init) if int(u) > 0]
    if len(uniq) <= 1:
        return init

    locked_set = {int(x) for x in locked_labels}
    is_locked = np.isin(init, list(locked_set)) if locked_set else np.zeros(n_f, dtype=bool)
    cur = init.copy()
    has_data = init > 0

    for _ in range(max(1, int(iterations))):
        best_score = np.full(n_f, -1e18, dtype=np.float64)
        best_lbl = cur.copy()
        for u in uniq:
            score = np.zeros(n_f, dtype=np.float64)
            score[(init == u) & has_data] += float(data_weight)
            same_nb = cur[src] == u
            if np.any(same_nb):
                np.add.at(score, dst[same_nb], w_dir[same_nb])
            better = score > best_score
            best_score[better] = score[better]
            best_lbl[better] = u

        if locked_set:
            best_lbl[is_locked] = init[is_locked]
        if np.array_equal(best_lbl, cur):
            break
        cur = best_lbl

    return cur


def _min_point_distances(pts_a: np.ndarray, pts_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(min_dist, nearest_b_index)`` for each point in ``pts_a`` to ``pts_b``."""
    try:
        from scipy.spatial import cKDTree
        d, idx = cKDTree(pts_b).query(pts_a, k=1)
        return np.asarray(d, dtype=np.float64), np.asarray(idx, dtype=np.int32)
    except Exception:
        n_a = len(pts_a)
        d_out = np.empty(n_a, dtype=np.float64)
        i_out = np.empty(n_a, dtype=np.int32)
        for s in range(0, n_a, 256):
            chunk = pts_a[s:s + 256]
            d2 = np.sum((chunk[:, None, :] - pts_b[None, :, :]) ** 2, axis=2)
            bi = np.argmin(d2, axis=1)
            i_out[s:s + 256] = bi
            d_out[s:s + 256] = np.sqrt(np.maximum(d2[np.arange(len(chunk)), bi], 0.0))
        return d_out, i_out


def detect_fused_contact_bridges(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    part_a: int,
    part_b: int,
    *,
    clearance: float = 0.008,
    weld_eps: float = 1e-4,
    protect_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Detect topologically welded or sub-clearance bridge faces on ``part_a`` touching ``part_b``.

    Generalizes surgical arm-to-satchel / hand-to-hip contact auditing for any
    modular character mesh.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    lbl = np.asarray(face_labels, dtype=np.int32)
    mask_a = lbl == int(part_a)
    mask_b = lbl == int(part_b)
    n_f = len(f)
    if not np.any(mask_a) or not np.any(mask_b):
        return {
            "bridge_mask": np.zeros(n_f, dtype=bool),
            "welded_face_count": 0,
            "proximity_face_count": 0,
            "min_clearance_mm": float("inf"),
        }

    adj = build_face_adjacency(f, vertices=v, weld_eps=weld_eps)
    welded = np.zeros(n_f, dtype=bool)
    for fi in np.where(mask_a)[0]:
        for fj in adj.get(int(fi), ()):
            if mask_b[fj]:
                welded[fi] = True
                break

    cent_a = (v[f[mask_a, 0]] + v[f[mask_a, 1]] + v[f[mask_a, 2]]) / 3.0
    verts_b = v[np.unique(f[mask_b].ravel())]
    verts_a = v[np.unique(f[mask_a].ravel())]
    d_a, _ = _min_point_distances(cent_a, verts_b)
    d_va, _ = _min_point_distances(verts_a, verts_b)
    min_clear_mm = float(d_va.min() * 1000.0) if len(d_va) > 0 else float("inf")

    prox = np.zeros(n_f, dtype=bool)
    idx_a = np.where(mask_a)[0]
    prox[idx_a[d_a < float(clearance)]] = True

    bridge = welded | prox
    if protect_mask is not None:
        bridge &= ~np.asarray(protect_mask, dtype=bool)

    return {
        "bridge_mask": bridge,
        "welded_face_count": int(welded.sum()),
        "proximity_face_count": int(prox.sum()),
        "bridge_face_count": int(bridge.sum()),
        "min_clearance_mm": round(min_clear_mm, 3),
    }


def cap_open_boundary_loops(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Close open boundary edge loops on a triangle mesh with consistently oriented centroid fans.

    Returns ``(new_vertices, new_faces, loops_capped)``. Every boundary half-edge
    ``(a -> b)`` with no opposite twin ``(b -> a)`` is chained into closed loops;
    each loop is capped with outward-oriented triangles ``(b, a, center_idx)``
    matching the adjacent surface winding.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    if len(f) == 0:
        return v.copy(), f.copy(), 0

    directed_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for tri in f:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        directed_counts[(a, b)] += 1
        directed_counts[(b, c)] += 1
        directed_counts[(c, a)] += 1

    # Boundary half-edges have no opposite directed edge (b, a)
    next_map: Dict[int, List[int]] = defaultdict(list)
    boundary_edges: Set[Tuple[int, int]] = set()
    for (a, b), cnt in directed_counts.items():
        if cnt == 1 and directed_counts.get((b, a), 0) == 0:
            next_map[a].append(b)
            boundary_edges.add((a, b))

    if not boundary_edges:
        return v.copy(), f.copy(), 0

    visited: Set[Tuple[int, int]] = set()
    extra_verts: List[np.ndarray] = []
    extra_faces: List[Tuple[int, int, int]] = []
    base_nv = len(v)
    loops_capped = 0

    for start_edge in sorted(boundary_edges):
        if start_edge in visited:
            continue
        loop_edges: List[Tuple[int, int]] = []
        cur = start_edge
        while cur not in visited:
            visited.add(cur)
            loop_edges.append(cur)
            nxt_cands = [nb for nb in next_map.get(cur[1], ()) if (cur[1], nb) not in visited]
            if not nxt_cands:
                break
            cur = (cur[1], nxt_cands[0])
            if cur[0] == start_edge[0]:
                break
        # Require a closed loop of at least 3 edges
        if len(loop_edges) >= 3 and loop_edges[-1][1] == loop_edges[0][0]:
            loop_v = [e[0] for e in loop_edges]
            c_idx = base_nv + len(extra_verts)
            extra_verts.append(v[loop_v].mean(axis=0))
            # Reverse boundary direction (b, a, c) so the cap matches existing outward winding
            for a, b in loop_edges:
                extra_faces.append((b, a, c_idx))
            loops_capped += 1

    if not extra_verts:
        return v.copy(), f.copy(), 0

    new_v = np.vstack([v, np.asarray(extra_verts, dtype=np.float64)])
    new_f = np.vstack([f, np.asarray(extra_faces, dtype=np.int32)])
    return new_v, new_f, loops_capped


def sever_contact_and_recess(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    part_a: int,
    part_b: int,
    *,
    clearance: float = 0.008,
    recess_dist: float = 0.004,
    cap_holes: bool = True,
    weld_eps: float = 1e-4,
    protect_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Surgically sever a fused contact bridge between ``part_a`` and ``part_b``, recess rims, and cap openings.

    Returns clean separated meshes ``part_a_mesh`` and ``part_b_mesh`` as
    ``(vertices, faces)`` tuples along with before/after clearance metrics.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    lbl = np.asarray(face_labels, dtype=np.int32)

    det = detect_fused_contact_bridges(
        v, f, lbl, part_a, part_b, clearance=clearance, weld_eps=weld_eps, protect_mask=protect_mask
    )
    bridge = det["bridge_mask"]

    keep_a = (lbl == int(part_a)) & ~bridge
    keep_b = lbl == int(part_b)

    def _extract_submesh(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sub_f = f[mask]
        if len(sub_f) == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
        u_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
        return v[u_v].copy(), inv.reshape(-1, 3).astype(np.int32)

    va, fa = _extract_submesh(keep_a)
    vb, fb = _extract_submesh(keep_b)

    # Smoothly recess near-contact vertices on part_a away from part_b to guarantee clearance
    if len(va) > 0 and len(vb) > 0 and recess_dist > 0.0:
        da, idx_nb = _min_point_distances(va, vb)
        near = da < (float(clearance) + float(recess_dist))
        if np.any(near):
            away = va[near] - vb[idx_nb[near]]
            alen = np.linalg.norm(away, axis=1, keepdims=True)
            # Fallback push direction away from part_b centroid if coincident
            fallback = va[near] - vb.mean(axis=0, keepdims=True)
            fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-9)
            dir_v = np.where(alen > 1e-7, away / np.maximum(alen, 1e-7), fallback)
            t = np.clip(1.0 - da[near] / max(float(clearance) + float(recess_dist), 1e-6), 0.0, 1.0)
            push = (t * t * (3.0 - 2.0 * t)) * float(recess_dist)
            va[near] += dir_v * push[:, None]

    loops_a = 0
    loops_b = 0
    if cap_holes:
        va, fa, loops_a = cap_open_boundary_loops(va, fa)
        vb, fb, loops_b = cap_open_boundary_loops(vb, fb)

    if len(va) > 0 and len(vb) > 0:
        d_after, _ = _min_point_distances(va, vb)
        after_mm = round(float(d_after.min() * 1000.0), 3)
    else:
        after_mm = float("inf")

    return {
        "part_a_mesh": (va, fa),
        "part_b_mesh": (vb, fb),
        "removed_bridge_faces": int(bridge.sum()),
        "loops_capped_a": int(loops_a),
        "loops_capped_b": int(loops_b),
        "before_clearance_mm": det["min_clearance_mm"],
        "after_clearance_mm": after_mm,
    }


def separate_contacts_in_blender(
    obj_a: Any,
    obj_b: Any,
    *,
    clearance: float = 0.008,
    recess_dist: float = 0.004,
    cap_holes: bool = True,
) -> Dict[str, Any]:
    """Remove sub-clearance contact faces on ``obj_a`` touching ``obj_b``, recess rims, and cap openings in Blender."""
    import bmesh

    def _world_verts(o: Any) -> np.ndarray:
        nv = len(o.data.vertices)
        co = np.empty((nv, 3), dtype=np.float64)
        o.data.vertices.foreach_get("co", co.ravel())
        mw = np.asarray(o.matrix_world, dtype=np.float64)
        return (co @ mw[:3, :3].T) + mw[:3, 3]

    vb = _world_verts(obj_b)
    va = _world_verts(obj_a)
    if len(va) == 0 or len(vb) == 0:
        return {"removed_faces": 0, "before_clearance_mm": float("inf"), "after_clearance_mm": float("inf")}

    d_before, _ = _min_point_distances(va, vb)
    bm = bmesh.new()
    bm.from_mesh(obj_a.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    mw = np.asarray(obj_a.matrix_world, dtype=np.float64)
    mw_inv = np.linalg.inv(mw)
    f_cents = np.array([tuple(f.calc_center_median()) for f in bm.faces], dtype=np.float64)
    f_cents_w = (f_cents @ mw[:3, :3].T) + mw[:3, 3]
    df, _ = _min_point_distances(f_cents_w, vb)
    del_faces = [bm.faces[i] for i in np.where(df < float(clearance))[0]]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
        bm.verts.ensure_lookup_table()

    # Smoothly push remaining close vertices away from obj_b
    if len(bm.verts) > 0 and recess_dist > 0.0:
        rem_local = np.array([tuple(v.co) for v in bm.verts], dtype=np.float64)
        rem_w = (rem_local @ mw[:3, :3].T) + mw[:3, 3]
        dv, idx_nb = _min_point_distances(rem_w, vb)
        near = dv < (float(clearance) + float(recess_dist))
        if np.any(near):
            away = rem_w[near] - vb[idx_nb[near]]
            alen = np.linalg.norm(away, axis=1, keepdims=True)
            dir_v = away / np.maximum(alen, 1e-7)
            t = np.clip(1.0 - dv[near] / max(float(clearance) + float(recess_dist), 1e-6), 0.0, 1.0)
            rem_w[near] += dir_v * ((t * t * (3.0 - 2.0 * t)) * float(recess_dist))[:, None]
            new_local = (rem_w @ mw_inv[:3, :3].T) + mw_inv[:3, 3]
            for idx_v in np.where(near)[0]:
                bm.verts[idx_v].co = tuple(new_local[idx_v].tolist())

    if cap_holes:
        open_edges = [e for e in bm.edges if e.is_boundary]
        if open_edges:
            bmesh.ops.holes_fill(bm, edges=open_edges, sides=0)

    bm.to_mesh(obj_a.data)
    bm.free()
    obj_a.data.update()

    va_after = _world_verts(obj_a)
    d_after, _ = _min_point_distances(va_after, vb) if len(va_after) > 0 else (np.array([float("inf")]), None)
    return {
        "removed_faces": len(del_faces),
        "before_clearance_mm": round(float(d_before.min() * 1000.0), 3),
        "after_clearance_mm": round(float(d_after.min() * 1000.0), 3),
    }


def _setup_depth_output(scene: Any, out: Path) -> Callable[[int], Path]:
    """Make each render also write its Z pass as EXR.

    Returns a function that takes the frame number about to be rendered and
    gives the depth file for it. Blender 5 replaced the scene compositor tree
    with a node group and changed how File Output nodes name their files.
    """
    import bpy

    is_blender_5 = hasattr(scene, "compositing_node_group")
    if is_blender_5:
        tree = bpy.data.node_groups.new("DepthOutput", "CompositorNodeTree")
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        scene.compositing_node_group = tree
        final = tree.nodes.new("NodeGroupOutput")
    else:
        scene.use_nodes = True
        tree = scene.node_tree
        tree.nodes.clear()
        final = tree.nodes.new("CompositorNodeComposite")
    layers = tree.nodes.new("CompositorNodeRLayers")
    tree.links.new(layers.outputs["Image"], final.inputs[0])

    writer = tree.nodes.new("CompositorNodeOutputFile")
    if is_blender_5:
        writer.format.media_type = "IMAGE"
        writer.directory = str(out)
        writer.file_output_items.new("FLOAT", "z")
    else:
        writer.base_path = str(out)
        writer.file_slots[0].path = "depth_"
    writer.format.file_format = "OPEN_EXR"
    writer.format.color_depth = "32"
    tree.links.new(layers.outputs["Depth"], writer.inputs[0])

    def depth_file(frame: int) -> Path:
        if not is_blender_5:
            return out / f"depth_{frame:04d}.exr"
        writer.file_name = f"depth_{frame:04d}_"
        return out / f"depth_{frame:04d}_z.exr"

    return depth_file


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

    depth_file = _setup_depth_output(scene, out)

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
            exr_path = depth_file(idx + 1)
            exr_path.unlink(missing_ok=True)  # never read a depth map left by an earlier run
            bpy.ops.render.render(write_still=True)
            if not exr_path.exists():
                raise RuntimeError(f"Blender did not write the depth map {exr_path}")

            depth_npy = out / f"depth_{idx:02d}.npy"
            dim = bpy.data.images.load(str(exr_path))
            px = np.asarray(dim.pixels[:], dtype=np.float32).reshape(resolution, resolution, -1)[::-1, :, 0]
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
