"""Similarity alignment, skin-weight hygiene, Blender armature I/O, and persistent Blender worker.

Adapted from VAST-AI-Research/SkinTokens (MIT License, 2026):
  - Exact Umeyama (1991) & PCA 3D similarity transform estimation for rig/prop alignment.
  - glTF/engine-compliant top-K skin-weight pruning and normalization.
  - Blender armature creation & skin-weight vertex-group binding helpers.
  - Zero-dependency stdlib HTTP persistent Blender worker (no bottle/tornado required).
"""
from __future__ import annotations

import json
import queue
import threading
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def umeyama_similarity(src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Compute exact closed-form 4x4 Umeyama (1991) similarity transform ``tgt ~= T @ src``.

    Solves ``min_{s, R, t} || s * R @ src + t - tgt ||_F^2`` with proper
    ``det(R) = +1`` reflection handling on both rotation and scale.
    """
    s_arr = np.asarray(src, dtype=np.float64)
    t_arr = np.asarray(tgt, dtype=np.float64)
    if s_arr.shape != t_arr.shape or s_arr.ndim != 2 or s_arr.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {s_arr.shape} and {t_arr.shape}.")
    n = s_arr.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 corresponding 3D points for Umeyama alignment.")

    src_mean = s_arr.mean(axis=0)
    tgt_mean = t_arr.mean(axis=0)
    src_c = s_arr - src_mean
    tgt_c = t_arr - tgt_mean

    cov = (tgt_c.T @ src_c) / float(n)
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        d[-1] = -1.0
    R = U @ np.diag(d) @ Vt
    var_src = float((src_c ** 2).sum() / float(n))
    if var_src < 1e-12:
        raise ValueError("Degenerate zero-variance source point cloud.")
    scale = float((S * d).sum() / var_src)
    trans = tgt_mean - scale * (R @ src_mean)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = scale * R
    T[:3, 3] = trans
    return T


def pca_similarity(src: np.ndarray, tgt: np.ndarray, max_points: int = 4096, seed: int = 0) -> np.ndarray:
    """Estimate a 4x4 similarity transform between unaligned point clouds via PCA."""
    rng = np.random.default_rng(int(seed))
    s_arr = np.asarray(src, dtype=np.float64)
    t_arr = np.asarray(tgt, dtype=np.float64)
    if len(s_arr) > max_points:
        s_arr = s_arr[rng.choice(len(s_arr), max_points, replace=False)]
    if len(t_arr) > max_points:
        t_arr = t_arr[rng.choice(len(t_arr), max_points, replace=False)]

    src_mean = s_arr.mean(axis=0)
    tgt_mean = t_arr.mean(axis=0)
    src_c = s_arr - src_mean
    tgt_c = t_arr - tgt_mean

    U_src, _, _ = np.linalg.svd(src_c.T @ src_c)
    U_tgt, _, _ = np.linalg.svd(tgt_c.T @ tgt_c)
    R = U_tgt @ U_src.T
    if np.linalg.det(R) < 0.0:
        U_tgt[:, -1] *= -1.0
        R = U_tgt @ U_src.T

    var_src = max(float((src_c ** 2).sum()), 1e-12)
    var_tgt = float((tgt_c ** 2).sum())
    scale = float(np.sqrt(var_tgt / var_src))
    trans = tgt_mean - scale * (R @ src_mean)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = scale * R
    T[:3, 3] = trans
    return T


def estimate_similarity_transform(src: np.ndarray, tgt: np.ndarray, max_points: int = 4096) -> np.ndarray:
    """Use exact Umeyama when point counts match, else fall back to PCA alignment."""
    s_arr = np.asarray(src, dtype=np.float64)
    t_arr = np.asarray(tgt, dtype=np.float64)
    if s_arr.shape == t_arr.shape:
        return umeyama_similarity(s_arr, t_arr)
    return pca_similarity(s_arr, t_arr, max_points=max_points)


def apply_transform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a 4x4 affine/similarity transform to ``(N, 3)`` points."""
    p = np.asarray(points, dtype=np.float64)
    T = np.asarray(transform, dtype=np.float64)
    return (p @ T[:3, :3].T) + T[:3, 3]


def normalize_skin_weights(
    weights: np.ndarray,
    *,
    max_influences: int = 4,
    min_weight: float = 1e-3,
    soft_top_k: bool = False,
) -> np.ndarray:
    """Prune tiny bleed weights, enforce glTF top-K bone influences, and normalize rows to 1.

    When ``soft_top_k=True``, subtracts the exact ``(K+1)``-th largest raw weight per vertex
    before clamping at zero (``w_i' = max(0, w_i - w_{(K+1)})``), guaranteeing at most ``K``
    non-zero influences while remaining strictly ``C^0``-continuous across rank-K swaps (no
    step-function tearing cliffs across dense mesh edges).
    """
    w = np.maximum(np.asarray(weights, dtype=np.float32), 0.0).copy()
    if w.ndim != 2:
        raise ValueError(f"Expected 2D skin weight matrix (V, B), got {w.shape}.")
    n_v, n_b = w.shape
    if not soft_top_k:
        w[w < float(min_weight)] = 0.0

    k = min(int(max_influences), n_b)
    if k < n_b:
        if soft_top_k:
            part = np.partition(w, n_b - k - 1, axis=1)
            thresh = part[:, n_b - k - 1 : n_b - k]
            w_soft = np.maximum(w - thresh, 0.0)
            # Rare exact tie where top-(K+1) weights are identical -> fall back to hard top-K
            tied = (w_soft.sum(axis=1) <= 1e-8) & (w.sum(axis=1) > 1e-8)
            if tied.any():
                sub = w[tied]
                order = np.argsort(-sub, axis=1)
                keep = np.zeros_like(sub, dtype=bool)
                keep[np.arange(len(sub))[:, None], order[:, :k]] = True
                w_soft[tied] = np.where(keep, sub, 0.0)
            w = w_soft
        else:
            # Keep only the top-K bone weights per vertex
            order = np.argsort(-w, axis=1)
            keep = np.zeros_like(w, dtype=bool)
            rows = np.arange(n_v)[:, None]
            keep[rows, order[:, :k]] = True
            w = np.where(keep, w, 0.0)

    row_sum = w.sum(axis=1, keepdims=True)
    # Any completely zero vertex falls back to root bone 0 so glTF skinning stays valid.
    zero_rows = (row_sum[:, 0] <= 1e-8)
    if zero_rows.any() and n_b > 0:
        w[zero_rows, 0] = 1.0
        row_sum = w.sum(axis=1, keepdims=True)
    out = w / np.maximum(row_sum, 1e-8)
    if soft_top_k and float(min_weight) > 0.0:
        out[out < float(min_weight)] = 0.0
        rs2 = out.sum(axis=1, keepdims=True)
        z2 = (rs2[:, 0] <= 1e-8)
        if z2.any() and n_b > 0:
            out[z2, 0] = 1.0
            rs2 = out.sum(axis=1, keepdims=True)
        out = out / np.maximum(rs2, 1e-8)
    return out


def build_armature(
    name: str,
    joints: np.ndarray,
    parents: Sequence[int],
    bone_names: Optional[Sequence[str]] = None,
    *,
    min_bone_length: float = 0.015,
) -> Any:
    """Create a clean Blender ARMATURE object from joint positions and parent indices."""
    import bpy
    from mathutils import Vector

    j_arr = np.asarray(joints, dtype=np.float64)
    n_b = len(j_arr)
    if len(parents) != n_b:
        raise ValueError(f"joints ({n_b}) and parents ({len(parents)}) length mismatch.")
    names = list(bone_names) if bone_names is not None else [f"bone_{i:02d}" for i in range(n_b)]

    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    children_map: Dict[int, List[int]] = {i: [] for i in range(n_b)}
    for i, p in enumerate(parents):
        if p >= 0:
            children_map[int(p)].append(i)

    ebones = []
    for i in range(n_b):
        eb = arm_data.edit_bones.new(names[i])
        head = Vector(j_arr[i].tolist())
        eb.head = head
        kids = children_map[i]
        if kids:
            tail = sum((Vector(j_arr[k].tolist()) for k in kids), Vector((0.0, 0.0, 0.0))) / len(kids)
        elif parents[i] >= 0:
            direction = head - Vector(j_arr[int(parents[i])].tolist())
            if direction.length < 1e-5:
                direction = Vector((0.0, 0.0, 1.0))
            tail = head + direction.normalized() * float(min_bone_length)
        else:
            tail = head + Vector((0.0, 0.0, float(min_bone_length)))
        if (tail - head).length < float(min_bone_length) * 0.5:
            tail = head + Vector((0.0, 0.0, float(min_bone_length)))
        eb.tail = tail
        ebones.append(eb)

    for i, p in enumerate(parents):
        if p >= 0:
            ebones[i].parent = ebones[int(p)]

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def bind_skin_weights(
    mesh_obj: Any,
    arm_obj: Any,
    weights: np.ndarray,
    bone_names: Sequence[str],
    *,
    max_influences: int = 4,
    min_weight: float = 1e-3,
) -> Any:
    """Bind normalized per-vertex skin weights and an ARMATURE modifier onto *mesh_obj*."""
    w = normalize_skin_weights(weights, max_influences=max_influences, min_weight=min_weight)
    n_v = len(mesh_obj.data.vertices)
    if w.shape != (n_v, len(bone_names)):
        raise ValueError(f"Weight shape {w.shape} does not match ({n_v} verts, {len(bone_names)} bones).")

    mesh_obj.vertex_groups.clear()
    for bi, bname in enumerate(bone_names):
        vg = mesh_obj.vertex_groups.new(name=bname)
        nz = np.flatnonzero(w[:, bi] > 0.0)
        for vi in nz:
            vg.add([int(vi)], float(w[vi, bi]), "REPLACE")

    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.get("Armature") or mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    return mod


class BlenderWorkerServer:
    """Stdlib-only persistent HTTP worker executing tasks sequentially on the main thread.

    Eliminates repeated Blender cold-start overhead across iterative QA, swatch
    rendering, and modular export loops (zero external HTTP framework needed).
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        handlers: Optional[Dict[str, Callable[[Dict[str, Any]], Any]]] = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = dict(handlers or {})
        self._task_q: "queue.Queue[Optional[Tuple[str, Dict[str, Any], queue.Queue]]]" = queue.Queue()
        self._httpd: Optional[HTTPServer] = None
        self._http_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def register(self, op: str, fn: Callable[[Dict[str, Any]], Any]) -> None:
        self.handlers[op] = fn

    def start_http(self) -> Tuple[str, int]:
        """Start the background HTTP listener and return bound ``(host, port)``."""
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: Any) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/ping":
                    self._send_json(200, {"status": "ok", "ops": sorted(server_ref.handlers)})
                else:
                    self._send_json(404, {"error": f"Unknown GET path {self.path}"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return

                if self.path == "/shutdown":
                    server_ref._stop_event.set()
                    server_ref._task_q.put(None)
                    self._send_json(200, {"status": "shutting_down"})
                    return

                op = self.path.lstrip("/")
                reply_q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
                server_ref._task_q.put((op, payload, reply_q))
                res = reply_q.get()
                code = 200 if "error" not in res else 500
                self._send_json(code, res)

        self._httpd = HTTPServer((self.host, self.port), _Handler)
        bound_host, bound_port = self._httpd.server_address
        self.port = int(bound_port)
        self._http_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._http_thread.start()
        return str(bound_host), int(bound_port)

    def serve_main_loop(self) -> None:
        """Process queued tasks on the calling (Blender main) thread until shutdown."""
        if self._httpd is None:
            self.start_http()
        try:
            while not self._stop_event.is_set():
                item = self._task_q.get()
                if item is None:
                    break
                op, payload, reply_q = item
                fn = self.handlers.get(op)
                if fn is None:
                    reply_q.put({"error": f"Unsupported op '{op}'"})
                    continue
                try:
                    result = fn(payload)
                    reply_q.put({"status": "ok", "result": result})
                except Exception as exc:
                    reply_q.put({
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    })
        finally:
            if self._httpd is not None:
                self._httpd.shutdown()
                self._httpd.server_close()
                self._httpd = None


class BlenderWorkerClient:
    """Lightweight stdlib client for talking to a running ``BlenderWorkerServer``."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765, timeout: float = 120.0) -> None:
        self.base_url = f"http://{host}:{int(port)}"
        self.timeout = float(timeout)

    def ping(self) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/ping", timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def call(self, op: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        data = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/{op.lstrip('/')}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def shutdown(self) -> Dict[str, Any]:
        return self.call("shutdown", {})
