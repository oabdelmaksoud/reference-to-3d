"""Category-aware 3D Auto-Rig & Procedural Animation Engine for Blender and glTF.

Supports five character/asset archetypes (with automatic category detection):
  - ``humanoid``   : 19-bone game-ready biped skeleton (idle, walk, run, jump, wave)
  - ``biped_ears`` : 22-bone stylized/mascot biped with articulated ears & tail (idle, walk, run, jump, wave)
  - ``quadruped``  : 20-bone four-legged creature skeleton (idle, trot, gallop, jump)
  - ``avian``      : 11-bone bird/penguin skeleton with articulated wings/flippers (idle, waddle, flap)
  - ``prop``       : 2-bone collectible/product rig (idle_hover, turntable_360, inspect_bounce)

Works 100% locally on CPU + Blender (zero GPU or external API required), handles
both monolithic and multi-part modular meshes (including child fiber layers), and
exports all requested clips as named glTF NLA animations in a single ``.glb``.

CLI usage:
    blender -b --factory-startup --python-exit-code 1 -P auto_rig.py -- \\
        input.glb output_rigged.glb --category auto --clips idle,walk,run,jump \\
        --preview output_poses.png
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import rig_utils

CATEGORIES = ("humanoid", "biped_ears", "quadruped", "avian", "prop")

DEFAULT_CLIPS: Dict[str, Tuple[str, ...]] = {
    "humanoid": ("idle", "walk", "run", "jump"),
    "biped_ears": ("idle", "walk", "run", "jump"),
    "quadruped": ("idle", "trot", "gallop", "jump"),
    "avian": ("idle", "waddle", "flap"),
    "prop": ("idle_hover", "turntable_360"),
}

ALL_CLIPS: Dict[str, Tuple[str, ...]] = {
    "humanoid": ("idle", "walk", "run", "jump", "wave"),
    "biped_ears": ("idle", "walk", "run", "jump", "wave"),
    "quadruped": ("idle", "trot", "gallop", "jump"),
    "avian": ("idle", "waddle", "flap"),
    "prop": ("idle_hover", "turntable_360", "inspect_bounce"),
}


@dataclass
class SkeletonSpec:
    category: str
    bone_names: List[str]
    parents: List[int]
    heads: np.ndarray  # (B, 3)
    tails: np.ndarray  # (B, 3)
    regions: List[str]  # anatomical region tags for bleed-free skinning


def detect_category(
    vertices: np.ndarray,
    part_names: Optional[Sequence[str]] = None,
) -> str:
    """Heuristically classify a 3D mesh into humanoid, biped_ears, quadruped, avian, or prop."""
    names_low = " ".join(part_names or ()).lower()
    if any(k in names_low for k in ("wing", "beak", "flipper", "penguin", "bird", "feather")):
        return "avian"
    if any(k in names_low for k in ("ear", "bunny", "rabbit", "fox", "cat_ear", "mascot")):
        return "biped_ears"
    if any(k in names_low for k in ("paw", "hoof", "quadruped", "dog", "horse", "dragon")):
        return "quadruped"
    if any(k in names_low for k in ("radio", "vase", "vessel", "dial", "lamp", "chair", "table", "bottle", "charm")):
        return "prop"

    v = np.asarray(vertices, dtype=np.float64)
    if len(v) == 0:
        return "prop"
    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-6)
    wx, wy, hz = float(span[0]), float(span[1]), float(span[2])

    # Elongated along forward/back Y axis relative to height -> quadruped
    if wy > hz * 1.15 and wy > wx * 1.20:
        return "quadruped"

    # Tall standing figure: check if upper 18% splits into two lateral peaks (bunny/animal ears)
    if hz >= wx * 1.15:
        zn = (v[:, 2] - bmin[2]) / hz
        top_v = v[zn > 0.84]
        if len(top_v) > 20:
            x_center = 0.5 * (bmin[0] + bmax[0])
            top_x = top_v[:, 0] - x_center
            mid_gap = (np.abs(top_x) < wx * 0.06).mean()
            side_mass = (np.abs(top_x) > wx * 0.12).mean()
            if mid_gap < 0.18 and side_mass > 0.50:
                return "biped_ears"
        # Check if lower silhouette has two distinct legs (gap near X=0 at z in [0.05, 0.25])
        leg_v = v[(zn > 0.06) & (zn < 0.24)]
        if len(leg_v) > 20:
            x_center = 0.5 * (bmin[0] + bmax[0])
            center_density = (np.abs(leg_v[:, 0] - x_center) < wx * 0.05).mean()
            if center_density < 0.16:
                return "humanoid"
        # Check compact ovoid silhouette with side flippers -> avian
        if hz / wx < 1.55 and wy / wx > 0.55:
            return "avian"
        return "humanoid"

    return "prop"


def _slice_x_extent(v: np.ndarray, z_lo: float, z_hi: float, fallback_half_w: float) -> Tuple[float, float]:
    """Measure robust left/right X extent inside a normalized Z band."""
    z0, z1 = float(v[:, 2].min()), float(v[:, 2].max())
    hz = max(z1 - z0, 1e-6)
    zn = (v[:, 2] - z0) / hz
    band = v[(zn >= z_lo) & (zn <= z_hi)]
    cx = float(0.5 * (v[:, 0].min() + v[:, 0].max()))
    if len(band) < 12:
        return cx - fallback_half_w, cx + fallback_half_w
    lo, hi = np.percentile(band[:, 0], [3.0, 97.0])
    return float(lo), float(hi)


def fit_skeleton(
    vertices: np.ndarray,
    category: str = "auto",
    part_names: Optional[Sequence[str]] = None,
) -> SkeletonSpec:
    """Fit a category-appropriate 3D skeleton dynamically to the mesh geometry (Z up, front -Y)."""
    v = np.asarray(vertices, dtype=np.float64)
    cat = detect_category(v, part_names) if category == "auto" else str(category).lower()
    if cat not in CATEGORIES:
        raise ValueError(f"Unknown category '{cat}'. Expected one of {CATEGORIES} or 'auto'.")

    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-4)
    cx = float(0.5 * (bmin[0] + bmax[0]))
    cy = float(0.5 * (bmin[1] + bmax[1]))
    z0 = float(bmin[2])
    wx, wy, hz = float(span[0]), float(span[1]), float(span[2])

    bones: List[Tuple[str, int, Sequence[float], Sequence[float], str]] = []

    if cat in ("humanoid", "biped_ears"):
        # Measure actual torso/arm/leg proportions from the mesh
        has_ears = (cat == "biped_ears")
        # Stylized characters with tall ears/hats have torso/head slightly lower in normalized Z
        z_hips = z0 + hz * (0.36 if has_ears else 0.50)
        z_spine = z0 + hz * (0.45 if has_ears else 0.60)
        z_chest = z0 + hz * (0.54 if has_ears else 0.72)
        z_neck = z0 + hz * (0.60 if has_ears else 0.80)
        z_head = z0 + hz * (0.66 if has_ears else 0.86)
        z_head_top = z0 + hz * (0.80 if has_ears else 0.99)
        z_knee = z0 + hz * (0.20 if has_ears else 0.27)
        z_ankle = z0 + hz * (0.06 if has_ears else 0.06)

        arm_lo, arm_hi = _slice_x_extent(v, 0.34 if has_ears else 0.45, 0.58 if has_ears else 0.78, wx * 0.46)
        arm_span_l = max(abs(arm_lo - cx), wx * 0.28)
        arm_span_r = max(abs(arm_hi - cx), wx * 0.28)
        sh_x = min(wx * 0.22, 0.42 * min(arm_span_l, arm_span_r))
        el_x_l = cx - max(sh_x * 1.45, arm_span_l * 0.66)
        el_x_r = cx + max(sh_x * 1.45, arm_span_r * 0.66)
        wr_x_l = cx - max(sh_x * 1.85, arm_span_l * 0.90)
        wr_x_r = cx + max(sh_x * 1.85, arm_span_r * 0.90)
        hand_x_l = cx - max(sh_x * 2.05, arm_span_l * 0.99)
        hand_x_r = cx + max(sh_x * 2.05, arm_span_r * 0.99)

        # Arm droop angle (A-pose stylized plush vs T-pose)
        z_sh = z_chest - hz * 0.01
        z_el = z_sh - hz * (0.10 if has_ears else 0.14)
        z_wr = z_el - hz * (0.09 if has_ears else 0.13)
        z_ha = z_wr - hz * (0.04 if has_ears else 0.05)

        leg_lo, leg_hi = _slice_x_extent(v, 0.02, 0.22, wx * 0.24)
        hip_x = max(wx * 0.11, 0.36 * (leg_hi - leg_lo) * 0.5)
        foot_fwd = -max(wy * 0.22, hz * 0.06)

        bones = [
            # 0..4: Torso & Head
            ("hips",        -1, (cx, cy, z_hips),        (cx, cy, z_spine),       "torso"),
            ("spine",        0, (cx, cy, z_spine),       (cx, cy, z_chest),       "torso"),
            ("chest",        1, (cx, cy, z_chest),       (cx, cy, z_neck),        "torso"),
            ("neck",         2, (cx, cy, z_neck),        (cx, cy, z_head),        "head"),
            ("head",         3, (cx, cy, z_head),        (cx, cy, z_head_top),    "head"),
            # 5..8: Left Arm (-X in Blender front=-Y? Note: viewer's right is +X = character's Left)
            ("shoulder_L",   2, (cx + sh_x * 0.35, cy, z_sh), (cx + sh_x, cy, z_sh), "arm_L"),
            ("upper_arm_L",  5, (cx + sh_x, cy, z_sh),        (el_x_r, cy, z_el),    "arm_L"),
            ("forearm_L",    6, (el_x_r, cy, z_el),           (wr_x_r, cy, z_wr),    "arm_L"),
            ("hand_L",       7, (wr_x_r, cy, z_wr),           (hand_x_r, cy, z_ha),  "arm_L"),
            # 9..12: Right Arm (-X = character's Right)
            ("shoulder_R",   2, (cx - sh_x * 0.35, cy, z_sh), (cx - sh_x, cy, z_sh), "arm_R"),
            ("upper_arm_R",  9, (cx - sh_x, cy, z_sh),        (el_x_l, cy, z_el),    "arm_R"),
            ("forearm_R",   10, (el_x_l, cy, z_el),           (wr_x_l, cy, z_wr),    "arm_R"),
            ("hand_R",      11, (wr_x_l, cy, z_wr),           (hand_x_l, cy, z_ha),  "arm_R"),
            # 13..15: Left Leg (+X)
            ("thigh_L",      0, (cx + hip_x, cy, z_hips),     (cx + hip_x, cy, z_knee),  "leg_L"),
            ("shin_L",      13, (cx + hip_x, cy, z_knee),     (cx + hip_x, cy, z_ankle), "leg_L"),
            ("foot_L",      14, (cx + hip_x, cy, z_ankle),    (cx + hip_x, cy + foot_fwd, z0 + hz * 0.02), "leg_L"),
            # 16..18: Right Leg (-X)
            ("thigh_R",      0, (cx - hip_x, cy, z_hips),     (cx - hip_x, cy, z_knee),  "leg_R"),
            ("shin_R",      16, (cx - hip_x, cy, z_knee),     (cx - hip_x, cy, z_ankle), "leg_R"),
            ("foot_R",      17, (cx - hip_x, cy, z_ankle),    (cx - hip_x, cy + foot_fwd, z0 + hz * 0.02), "leg_R"),
        ]
        if has_ears:
            ear_base_z = z0 + hz * 0.80
            ear_tip_z = z0 + hz * 0.98
            ear_x = wx * 0.22
            bones.extend([
                ("ear_L", 4, (cx + ear_x * 0.85, cy, ear_base_z), (cx + ear_x * 1.15, cy, ear_tip_z), "ear_L"),
                ("ear_R", 4, (cx - ear_x * 0.85, cy, ear_base_z), (cx - ear_x * 1.15, cy, ear_tip_z), "ear_R"),
                ("tail",  0, (cx, cy + wy * 0.24, z_hips * 0.94), (cx, cy + wy * 0.48, z_hips * 0.90), "tail"),
            ])

    elif cat == "quadruped":
        # Elongated along Y (front = -Y, back = +Y), Z up
        z_back = z0 + hz * 0.56
        z_knee = z0 + hz * 0.28
        z_paw = z0 + hz * 0.04
        y_hip = cy + wy * 0.24
        y_mid = cy
        y_chest = cy - wy * 0.22
        y_neck = cy - wy * 0.34
        y_head = cy - wy * 0.48
        lx = wx * 0.26
        bones = [
            ("hips",          -1, (cx, y_hip, z_back),         (cx, y_mid, z_back),          "torso"),
            ("spine",          0, (cx, y_mid, z_back),         (cx, y_chest, z_back),        "torso"),
            ("chest",          1, (cx, y_chest, z_back),       (cx, y_neck, z_back + hz * 0.08), "torso"),
            ("neck",           2, (cx, y_neck, z_back + hz * 0.08), (cx, y_head + wy * 0.06, z0 + hz * 0.78), "head"),
            ("head",           3, (cx, y_head + wy * 0.06, z0 + hz * 0.78), (cx, bmin[1], z0 + hz * 0.74), "head"),
            ("tail_01",        0, (cx, y_hip + wy * 0.06, z_back), (cx, y_hip + wy * 0.20, z_back + hz * 0.06), "tail"),
            ("tail_02",        5, (cx, y_hip + wy * 0.20, z_back + hz * 0.06), (cx, bmax[1], z_back + hz * 0.14), "tail"),
            # Front Left (+X, -Y)
            ("front_upper_L",  2, (cx + lx, y_chest, z_back * 0.92), (cx + lx, y_chest, z_knee), "leg_FL"),
            ("front_lower_L",  7, (cx + lx, y_chest, z_knee),        (cx + lx, y_chest, z_paw),  "leg_FL"),
            ("front_paw_L",    8, (cx + lx, y_chest, z_paw),         (cx + lx, y_chest - wy * 0.06, z0 + hz * 0.02), "leg_FL"),
            # Front Right (-X, -Y)
            ("front_upper_R",  2, (cx - lx, y_chest, z_back * 0.92), (cx - lx, y_chest, z_knee), "leg_FR"),
            ("front_lower_R", 10, (cx - lx, y_chest, z_knee),        (cx - lx, y_chest, z_paw),  "leg_FR"),
            ("front_paw_R",   11, (cx - lx, y_chest, z_paw),         (cx - lx, y_chest - wy * 0.06, z0 + hz * 0.02), "leg_FR"),
            # Back Left (+X, +Y)
            ("back_upper_L",   0, (cx + lx, y_hip, z_back * 0.92),   (cx + lx, y_hip, z_knee),   "leg_BL"),
            ("back_lower_L",  13, (cx + lx, y_hip, z_knee),          (cx + lx, y_hip, z_paw),    "leg_BL"),
            ("back_paw_L",    14, (cx + lx, y_hip, z_paw),           (cx + lx, y_hip - wy * 0.06, z0 + hz * 0.02), "leg_BL"),
            # Back Right (-X, +Y)
            ("back_upper_R",   0, (cx - lx, y_hip, z_back * 0.92),   (cx - lx, y_hip, z_knee),   "leg_BR"),
            ("back_lower_R",  16, (cx - lx, y_hip, z_knee),          (cx - lx, y_hip, z_paw),    "leg_BR"),
            ("back_paw_R",    17, (cx - lx, y_hip, z_paw),           (cx - lx, y_hip - wy * 0.06, z0 + hz * 0.02), "leg_BR"),
        ]

    elif cat == "avian":
        z_hips = z0 + hz * 0.24
        z_spine = z0 + hz * 0.46
        z_chest = z0 + hz * 0.66
        z_head = z0 + hz * 0.78
        w_sh = wx * 0.28
        w_mid = wx * 0.42
        w_tip = wx * 0.49
        lx = wx * 0.16
        bones = [
            ("hips",         -1, (cx, cy, z_hips),               (cx, cy, z_spine),               "torso"),
            ("spine",         0, (cx, cy, z_spine),              (cx, cy, z_chest),               "torso"),
            ("chest",         1, (cx, cy, z_chest),              (cx, cy, z_head),                "torso"),
            ("head",          2, (cx, cy, z_head),               (cx, cy - wy * 0.10, z0 + hz * 0.97), "head"),
            ("wing_upper_L",  2, (cx + w_sh, cy, z_chest),       (cx + w_mid, cy, z_spine),       "arm_L"),
            ("wing_tip_L",    4, (cx + w_mid, cy, z_spine),      (cx + w_tip, cy, z_hips + hz * 0.06), "arm_L"),
            ("wing_upper_R",  2, (cx - w_sh, cy, z_chest),       (cx - w_mid, cy, z_spine),       "arm_R"),
            ("wing_tip_R",    6, (cx - w_mid, cy, z_spine),      (cx - w_tip, cy, z_hips + hz * 0.06), "arm_R"),
            ("leg_L",         0, (cx + lx, cy, z_hips),          (cx + lx, cy - wy * 0.14, z0 + hz * 0.03), "leg_L"),
            ("leg_R",         0, (cx - lx, cy, z_hips),          (cx - lx, cy - wy * 0.14, z0 + hz * 0.03), "leg_R"),
            ("tail",          0, (cx, cy + wy * 0.20, z_hips),   (cx, cy + wy * 0.46, z_hips * 0.85), "tail"),
        ]

    else:  # prop
        bones = [
            ("root", -1, (cx, cy, z0),             (cx, cy, z0 + hz * 0.20), "prop"),
            ("body",  0, (cx, cy, z0 + hz * 0.20), (cx, cy, z0 + hz * 0.85), "prop"),
        ]

    names = [b[0] for b in bones]
    parents = [b[1] for b in bones]
    heads = np.array([b[2] for b in bones], dtype=np.float64)
    tails = np.array([b[3] for b in bones], dtype=np.float64)
    regions = [b[4] for b in bones]
    return SkeletonSpec(category=cat, bone_names=names, parents=parents, heads=heads, tails=tails, regions=regions)


def _point_to_segment_dist2(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute squared distance from ``(V, 3)`` points to ``(B, 3)`` bone segments -> ``(V, B)``."""
    ab = b - a  # (B, 3)
    ab2 = np.maximum(np.sum(ab * ab, axis=1), 1e-10)  # (B,)
    # Chunk vertices for bounded memory on multi-million-vertex characters
    n_v = len(pts)
    n_b = len(a)
    out = np.empty((n_v, n_b), dtype=np.float32)
    chunk = 16384
    for s in range(0, n_v, chunk):
        p = pts[s:s + chunk]  # (C, 3)
        ap = p[:, None, :] - a[None, :, :]  # (C, B, 3)
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        diff = p[:, None, :] - proj
        out[s:s + chunk] = np.sum(diff * diff, axis=2).astype(np.float32)
    return out


def compute_capsule_skin_weights(
    vertices: np.ndarray,
    skel: SkeletonSpec,
    *,
    falloff_power: float = 4.0,
    max_influences: int = 4,
    part_hint: Optional[str] = None,
) -> np.ndarray:
    """Compute bleed-free anatomical capsule skin weights ``(V, B)`` in pure NumPy.

    Enforces lateral (Left/Right) symmetry barriers so left-leg vertices never
    receive right-leg weights and arm bones do not bleed into the opposite side.
    """
    pts = np.asarray(vertices, dtype=np.float64)
    n_v = len(pts)
    n_b = len(skel.bone_names)
    if skel.category == "prop" and n_b == 2:
        w = np.zeros((n_v, 2), dtype=np.float32)
        w[:, 1] = 1.0
        return w

    d2 = _point_to_segment_dist2(pts, skel.heads, skel.tails)
    scale = max(float(np.linalg.norm(skel.heads.max(axis=0) - skel.heads.min(axis=0))), 0.1)
    eps2 = (0.015 * scale) ** 2
    raw = (1.0 / np.power(d2 + eps2, 0.5 * float(falloff_power))).astype(np.float32)

    # Lateral Left (+X) / Right (-X) bleed barrier around skeleton centerline
    cx = float(skel.heads[0, 0])
    vx = pts[:, 0] - cx
    margin = 0.012 * scale
    for bi, reg in enumerate(skel.regions):
        if reg.endswith("_L") or reg in ("leg_FL", "leg_BL"):
            raw[vx < -margin, bi] = 0.0
        elif reg.endswith("_R") or reg in ("leg_FR", "leg_BR"):
            raw[vx > margin, bi] = 0.0

    # Optional semantic part-name hint boost for modular meshes (e.g. Basil_ChefHat -> head)
    if part_hint:
        hl = part_hint.lower()
        allowed: Optional[Tuple[str, ...]] = None
        if any(k in hl for k in ("ear",)):
            allowed = ("ear_L", "ear_R", "head")
        elif any(k in hl for k in ("hat", "eye", "glint", "cheek", "beak", "bill", "glasses", "nose")):
            allowed = ("head",)
        elif any(k in hl for k in ("head", "hair")):
            allowed = ("head", "ear_L", "ear_R")
        elif any(k in hl for k in ("overall", "dungaree", "jumpsuit")):
            allowed = ("torso", "leg_L", "leg_R", "tail")
        elif "sweater" in hl and "sleeve" in hl:
            allowed = ("arm_L", "arm_R", "torso")
        elif any(k in hl for k in ("wing", "arm", "sleeve", "mitt", "glove", "hand", "flipper")):
            allowed = ("arm_L", "arm_R")
        elif any(k in hl for k in ("boot", "shoe", "foot", "feet", "leg", "paw", "pant", "trouser")):
            allowed = ("leg_L", "leg_R", "leg_FL", "leg_FR", "leg_BL", "leg_BR", "torso")
        elif any(k in hl for k in ("tail",)):
            allowed = ("tail", "torso")
        elif any(k in hl for k in ("body", "belly", "torso", "bow", "apron", "scarf", "coat", "bodice", "sweater", "shirt", "vest")):
            allowed = ("torso", "head")

        if allowed is not None:
            mask = np.array([reg in allowed for reg in skel.regions], dtype=bool)
            if mask.any():
                # Preserve nonzero fallback if a lateral barrier zeroed all allowed cols
                masked = raw.copy()
                masked[:, ~mask] = 0.0
                ok = masked.sum(axis=1) > 0.0
                raw[ok] = masked[ok]

    return rig_utils.normalize_skin_weights(raw, max_influences=max_influences, min_weight=1e-3)


def generate_clip_keyframes(
    category: str,
    clip_name: str,
    fps: int = 24,
) -> Tuple[int, Dict[str, List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]]]:
    """Generate procedural looping/action keyframes ``{bone_name: [(frame, loc_delta, rot_euler_deg), ...]}``.

    Returns:
        (frame_end, keyframes_by_bone)
    """
    cat = category.lower()
    clip = clip_name.lower()
    if clip not in ALL_CLIPS.get(cat, ()):
        raise ValueError(f"Clip '{clip}' is not defined for category '{cat}'. Available: {ALL_CLIPS.get(cat)}")

    kf: Dict[str, List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]] = {}

    def add(bone: str, frame: int, loc=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0)) -> None:
        kf.setdefault(bone, []).append((int(frame), tuple(float(x) for x in loc), tuple(float(x) for x in rot)))

    if cat in ("humanoid", "biped_ears"):
        has_ears = (cat == "biped_ears")
        if clip == "idle":
            end = 48
            for f in (0, 12, 24, 36, 48):
                ph = 2.0 * math.pi * f / end
                s = math.sin(ph)
                c = math.cos(ph)
                add("hips", f, loc=(0.0, 0.0, 0.006 * s), rot=(0.0, 1.2 * s, 1.5 * s))
                add("spine", f, rot=(2.2 * s, 0.0, 0.0))
                add("chest", f, rot=(2.5 * s, 0.0, -1.5 * s))
                add("head", f, rot=(-2.0 * s, 2.0 * c, 2.5 * s))
                add("upper_arm_L", f, rot=(2.0 * s, 0.0, -2.5 * s))
                add("upper_arm_R", f, rot=(-2.0 * s, 0.0, 2.5 * s))
                if has_ears:
                    add("ear_L", f, rot=(5.0 * s, 4.0 * c, 0.0))
                    add("ear_R", f, rot=(5.0 * s, -4.0 * c, 0.0))
                    add("tail", f, rot=(6.0 * s, 0.0, 8.0 * c))
            return end, kf

        if clip == "walk":
            end = 24
            for f in (0, 6, 12, 18, 24):
                ph = 2.0 * math.pi * f / end
                s = math.sin(ph)
                bob = abs(math.sin(ph)) * 0.024
                add("hips", f, loc=(0.0, 0.0, bob), rot=(3.0, 3.0 * s, 6.0 * s))
                add("spine", f, rot=(2.0, -2.0 * s, -5.0 * s))
                add("chest", f, rot=(1.5, -2.0 * s, -6.0 * s))
                add("head", f, rot=(-2.0, 0.0, 3.0 * s))
                # Legs
                add("thigh_L", f, rot=(28.0 * s, 0.0, 0.0))
                add("shin_L", f, rot=(-max(0.0, -math.cos(ph)) * 34.0 - 6.0, 0.0, 0.0))
                add("foot_L", f, rot=(-10.0 * s, 0.0, 0.0))
                add("thigh_R", f, rot=(-28.0 * s, 0.0, 0.0))
                add("shin_R", f, rot=(-max(0.0, math.cos(ph)) * 34.0 - 6.0, 0.0, 0.0))
                add("foot_R", f, rot=(10.0 * s, 0.0, 0.0))
                # Contra-lateral arms
                add("upper_arm_L", f, rot=(-24.0 * s, 0.0, 0.0))
                add("forearm_L", f, rot=(12.0 + 10.0 * max(0.0, -s), 0.0, 0.0))
                add("upper_arm_R", f, rot=(24.0 * s, 0.0, 0.0))
                add("forearm_R", f, rot=(12.0 + 10.0 * max(0.0, s), 0.0, 0.0))
                if has_ears:
                    add("ear_L", f, rot=(-12.0 * abs(s), 4.0 * s, 0.0))
                    add("ear_R", f, rot=(-12.0 * abs(s), -4.0 * s, 0.0))
                    add("tail", f, rot=(8.0 * abs(s), 0.0, 14.0 * s))
            return end, kf

        if clip == "run":
            end = 18
            for f in (0, 4, 9, 13, 18):
                ph = 2.0 * math.pi * f / end
                s = math.sin(ph)
                bob = abs(math.sin(ph)) * 0.055
                add("hips", f, loc=(0.0, 0.0, bob), rot=(12.0, 4.0 * s, 10.0 * s))
                add("spine", f, rot=(8.0, -3.0 * s, -8.0 * s))
                add("chest", f, rot=(6.0, -3.0 * s, -9.0 * s))
                add("head", f, rot=(-14.0, 0.0, 5.0 * s))
                add("thigh_L", f, rot=(48.0 * s + 6.0, 0.0, 0.0))
                add("shin_L", f, rot=(-max(0.0, -math.cos(ph)) * 58.0 - 12.0, 0.0, 0.0))
                add("thigh_R", f, rot=(-48.0 * s + 6.0, 0.0, 0.0))
                add("shin_R", f, rot=(-max(0.0, math.cos(ph)) * 58.0 - 12.0, 0.0, 0.0))
                add("upper_arm_L", f, rot=(-46.0 * s, 0.0, 0.0))
                add("forearm_L", f, rot=(42.0, 0.0, 0.0))
                add("upper_arm_R", f, rot=(46.0 * s, 0.0, 0.0))
                add("forearm_R", f, rot=(42.0, 0.0, 0.0))
                if has_ears:
                    add("ear_L", f, rot=(-26.0 - 10.0 * abs(s), 6.0 * s, 0.0))
                    add("ear_R", f, rot=(-26.0 - 10.0 * abs(s), -6.0 * s, 0.0))
                    add("tail", f, rot=(14.0, 0.0, 18.0 * s))
            return end, kf

        if clip == "jump":
            end = 30
            # 0: rest, 6: anticipation crouch, 15: apex tuck, 23: landing absorb, 30: rest
            stages = [
                (0,  0.00,  0.0,  0.0,  0.0,   0.0,  0.0),
                (6, -0.07, 16.0, 32.0, -52.0, -24.0, 22.0),
                (15, 0.22, -6.0, 28.0, -48.0,  58.0, 18.0),
                (23,-0.06, 14.0, 28.0, -46.0, -16.0, 20.0),
                (30, 0.00,  0.0,  0.0,  0.0,   0.0,  0.0),
            ]
            for f, dz, torso_x, thigh_x, shin_x, arm_x, fore_x in stages:
                add("hips", f, loc=(0.0, 0.0, dz), rot=(torso_x * 0.5, 0.0, 0.0))
                add("spine", f, rot=(torso_x * 0.5, 0.0, 0.0))
                add("thigh_L", f, rot=(thigh_x, 0.0, 0.0))
                add("shin_L", f, rot=(shin_x, 0.0, 0.0))
                add("thigh_R", f, rot=(thigh_x, 0.0, 0.0))
                add("shin_R", f, rot=(shin_x, 0.0, 0.0))
                add("upper_arm_L", f, rot=(arm_x, 0.0, -12.0 if dz > 0 else 0.0))
                add("forearm_L", f, rot=(fore_x, 0.0, 0.0))
                add("upper_arm_R", f, rot=(arm_x, 0.0, 12.0 if dz > 0 else 0.0))
                add("forearm_R", f, rot=(fore_x, 0.0, 0.0))
                if has_ears:
                    ear_rx = -28.0 if dz > 0.05 else (12.0 if dz < -0.02 else 0.0)
                    add("ear_L", f, rot=(ear_rx, 8.0 if dz > 0.05 else 0.0, 0.0))
                    add("ear_R", f, rot=(ear_rx, -8.0 if dz > 0.05 else 0.0, 0.0))
                    add("tail", f, rot=(18.0 if dz > 0.05 else -6.0, 0.0, 0.0))
            return end, kf

        if clip == "wave":
            end = 36
            for f in (0, 8, 14, 20, 26, 36):
                raised = 1.0 if 8 <= f <= 26 else 0.0
                wag = 18.0 if f in (14, 26) else (-18.0 if f == 20 else 0.0)
                add("chest", f, rot=(0.0, -4.0 * raised, 4.0 * raised))
                add("head", f, rot=(3.0 * raised, 7.0 * raised, -4.0 * raised))
                add("upper_arm_R", f, rot=(72.0 * raised, 0.0, 32.0 * raised))
                add("forearm_R", f, rot=(58.0 * raised, wag, 0.0))
                add("hand_R", f, rot=(0.0, wag * 0.8, 0.0))
                if has_ears:
                    add("ear_L", f, rot=(6.0 * raised, 5.0 * raised, 0.0))
                    add("ear_R", f, rot=(6.0 * raised, -5.0 * raised, 0.0))
            return end, kf

    elif cat == "quadruped":
        if clip == "idle":
            end = 48
            for f in (0, 12, 24, 36, 48):
                s = math.sin(2.0 * math.pi * f / end)
                c = math.cos(2.0 * math.pi * f / end)
                add("spine", f, rot=(2.0 * s, 0.0, 0.0))
                add("head", f, rot=(-3.0 * s, 0.0, 6.0 * c))
                add("tail_01", f, rot=(6.0 * s, 0.0, 18.0 * c))
                add("tail_02", f, rot=(8.0 * s, 0.0, 24.0 * c))
            return end, kf

        if clip == "trot":
            end = 24
            for f in (0, 6, 12, 18, 24):
                ph = 2.0 * math.pi * f / end
                s = math.sin(ph)
                add("hips", f, loc=(0.0, 0.0, abs(s) * 0.025), rot=(2.0 * s, 0.0, 3.0 * s))
                # Diagonal pairs (FL+BR vs FR+BL)
                add("front_upper_L", f, rot=(26.0 * s, 0.0, 0.0))
                add("back_upper_R",  f, rot=(26.0 * s, 0.0, 0.0))
                add("front_upper_R", f, rot=(-26.0 * s, 0.0, 0.0))
                add("back_upper_L",  f, rot=(-26.0 * s, 0.0, 0.0))
                add("tail_01", f, rot=(4.0, 0.0, 12.0 * s))
            return end, kf

        if clip == "gallop":
            end = 18
            for f in (0, 4, 9, 13, 18):
                ph = 2.0 * math.pi * f / end
                s = math.sin(ph)
                c = math.cos(ph)
                add("hips", f, loc=(0.0, 0.0, abs(s) * 0.06), rot=(12.0 * c, 0.0, 0.0))
                add("spine", f, rot=(-18.0 * c, 0.0, 0.0))
                add("front_upper_L", f, rot=(42.0 * s, 0.0, 0.0))
                add("front_upper_R", f, rot=(36.0 * math.sin(ph - 0.35), 0.0, 0.0))
                add("back_upper_L",  f, rot=(-42.0 * s, 0.0, 0.0))
                add("back_upper_R",  f, rot=(-36.0 * math.sin(ph - 0.35), 0.0, 0.0))
                add("tail_01", f, rot=(-10.0 * c, 0.0, 0.0))
            return end, kf

        if clip == "jump":
            end = 30
            for f, dz, pitch, leg in ((0, 0.0, 0.0, 0.0), (7, -0.06, 12.0, 26.0), (16, 0.24, -16.0, -34.0), (24, -0.05, 10.0, 22.0), (30, 0.0, 0.0, 0.0)):
                add("hips", f, loc=(0.0, 0.0, dz), rot=(pitch, 0.0, 0.0))
                add("spine", f, rot=(-pitch * 0.6, 0.0, 0.0))
                add("front_upper_L", f, rot=(leg, 0.0, 0.0))
                add("front_upper_R", f, rot=(leg, 0.0, 0.0))
                add("back_upper_L",  f, rot=(-leg, 0.0, 0.0))
                add("back_upper_R",  f, rot=(-leg, 0.0, 0.0))
            return end, kf

    elif cat == "avian":
        if clip == "idle":
            end = 40
            for f in (0, 10, 20, 30, 40):
                s = math.sin(2.0 * math.pi * f / end)
                add("hips", f, loc=(0.0, 0.0, 0.006 * s))
                add("head", f, rot=(4.0 * s, 3.0 * math.cos(2.0 * math.pi * f / end), 5.0 * s))
                add("wing_upper_L", f, rot=(0.0, -4.0 * s, 0.0))
                add("wing_upper_R", f, rot=(0.0, 4.0 * s, 0.0))
            return end, kf

        if clip == "waddle":
            end = 24
            for f in (0, 6, 12, 18, 24):
                s = math.sin(2.0 * math.pi * f / end)
                add("hips", f, loc=(0.015 * s, 0.0, abs(s) * 0.018), rot=(3.0, 11.0 * s, 6.0 * s))
                add("head", f, rot=(-2.0, -6.0 * s, -4.0 * s))
                add("wing_upper_L", f, rot=(0.0, -14.0 - 8.0 * s, 0.0))
                add("wing_upper_R", f, rot=(0.0, 14.0 - 8.0 * s, 0.0))
                add("leg_L", f, rot=(22.0 * s, 0.0, 0.0))
                add("leg_R", f, rot=(-22.0 * s, 0.0, 0.0))
            return end, kf

        if clip == "flap":
            end = 24
            for f in (0, 6, 12, 18, 24):
                s = math.sin(2.0 * math.pi * f / end)
                add("hips", f, loc=(0.0, 0.0, max(0.0, s) * 0.055), rot=(-4.0 * s, 0.0, 0.0))
                add("wing_upper_L", f, rot=(0.0, -48.0 * s - 12.0, 0.0))
                add("wing_tip_L",   f, rot=(0.0, -24.0 * s, 0.0))
                add("wing_upper_R", f, rot=(0.0, 48.0 * s + 12.0, 0.0))
                add("wing_tip_R",   f, rot=(0.0, 24.0 * s, 0.0))
            return end, kf

    else:  # prop
        if clip == "idle_hover":
            end = 48
            for f in (0, 12, 24, 36, 48):
                s = math.sin(2.0 * math.pi * f / end)
                c = math.cos(2.0 * math.pi * f / end)
                add("body", f, loc=(0.0, 0.0, 0.03 * s), rot=(3.0 * s, 3.0 * c, 0.0))
            return end, kf
        if clip == "turntable_360":
            end = 72
            for f in (0, 18, 36, 54, 72):
                add("body", f, rot=(0.0, 0.0, 360.0 * f / end))
            return end, kf
        if clip == "inspect_bounce":
            end = 36
            for f, dz, rz in ((0, 0.0, 0.0), (9, 0.12, 90.0), (18, 0.0, 180.0), (27, 0.07, 270.0), (36, 0.0, 360.0)):
                add("body", f, loc=(0.0, 0.0, dz), rot=(0.0, 0.0, rz))
            return end, kf

    return 24, kf


def build_rig_and_animations_in_blender(
    mesh_objs: Sequence[Any],
    *,
    category: str = "auto",
    clips: Optional[Sequence[str]] = None,
    fps: int = 24,
    rig_name: str = "CharacterRig",
) -> Tuple[Any, SkeletonSpec, List[str]]:
    """Auto-rig one or more Blender meshes and bake category-aware NLA animation clips."""
    import bpy
    from mathutils import Vector

    meshes = [o for o in mesh_objs if o.type == "MESH"]
    if not meshes:
        raise ValueError("No mesh objects provided to auto-rig.")

    # Separate primary structural meshes from decorative child fiber overlays (*.fibers / *WoolFibers)
    primary = [o for o in meshes if not (o.name.endswith(".fibers") or "fibers" in o.name.lower())]
    if not primary:
        primary = meshes

    # Collect world-space vertices across all primary meshes for accurate skeleton fitting
    all_pts = []
    for o in primary:
        nv = len(o.data.vertices)
        if nv == 0:
            continue
        co = np.empty((nv, 3), dtype=np.float64)
        o.data.vertices.foreach_get("co", co.ravel())
        mw = np.asarray(o.matrix_world, dtype=np.float64)
        all_pts.append((co @ mw[:3, :3].T) + mw[:3, 3])
    merged_pts = np.concatenate(all_pts, axis=0)

    skel = fit_skeleton(merged_pts, category=category, part_names=[o.name for o in primary])
    clip_list = list(clips) if clips else list(DEFAULT_CLIPS[skel.category])

    # Build exact Blender ARMATURE using fitted heads & tails
    arm_data = bpy.data.armatures.new(rig_name)
    arm_obj = bpy.data.objects.new(rig_name, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    ebones = []
    for i, bname in enumerate(skel.bone_names):
        eb = arm_data.edit_bones.new(bname)
        eb.head = Vector(skel.heads[i].tolist())
        eb.tail = Vector(skel.tails[i].tolist())
        if (eb.tail - eb.head).length < 1e-4:
            eb.tail = eb.head + Vector((0.0, 0.0, 0.02))
        ebones.append(eb)
    for i, p in enumerate(skel.parents):
        if p >= 0:
            ebones[i].parent = ebones[p]
            ebones[i].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    # Apply transforms cleanly and bind every mesh (including fiber layers!) to the armature
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        if o.parent is not None:
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
            o.select_set(False)
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        o.select_set(False)

        nv = len(o.data.vertices)
        if nv == 0:
            continue
        co = np.empty((nv, 3), dtype=np.float64)
        o.data.vertices.foreach_get("co", co.ravel())
        w = compute_capsule_skin_weights(co, skel, part_hint=o.name)
        rig_utils.bind_skin_weights(o, arm_obj, w, skel.bone_names, max_influences=4)

    # Bake each requested clip into an Action and push onto its own NLA Track for multi-clip glTF export!
    scene = bpy.context.scene
    scene.render.fps = int(fps)
    arm_obj.animation_data_create()
    created_clips: List[str] = []

    for clip_name in clip_list:
        frame_end, keyframes = generate_clip_keyframes(skel.category, clip_name, fps=fps)
        action = bpy.data.actions.new(name=clip_name)
        arm_obj.animation_data.action = action

        # Reset all pose bones before keyframing
        for pb in arm_obj.pose.bones:
            pb.rotation_mode = "XYZ"
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)

        for bname, keys in keyframes.items():
            pb = arm_obj.pose.bones.get(bname)
            if pb is None:
                continue
            pb.rotation_mode = "XYZ"
            for fr, loc, rot_deg in keys:
                pb.location = loc
                pb.rotation_euler = tuple(math.radians(a) for a in rot_deg)
                pb.keyframe_insert(data_path="location", frame=fr)
                pb.keyframe_insert(data_path="rotation_euler", frame=fr)

        # Smooth sinusoidal/cubic easing for organic motion
        for fcu in action.fcurves:
            for kp in fcu.keyframe_points:
                kp.interpolation = "BEZIER"

        track = arm_obj.animation_data.nla_tracks.new()
        track.name = clip_name
        strip = track.strips.new(clip_name, 1, action)
        strip.frame_end = max(2, frame_end)
        created_clips.append(clip_name)

    # Leave the first clip active in the scene timeline for immediate previewing
    if created_clips:
        arm_obj.animation_data.action = bpy.data.actions[created_clips[0]]
        scene.frame_start = 0
        scene.frame_end = int(bpy.data.actions[created_clips[0]].frame_range[1])

    return arm_obj, skel, created_clips


def render_pose_preview_sheet(
    arm_obj: Any,
    mesh_objs: Sequence[Any],
    clips: Sequence[str],
    out_path: Any,
    *,
    size: int = 320,
    samples: int = 20,
) -> Path:
    """Render a multi-panel pose verification strip across the generated animation clips."""
    import bpy
    from mathutils import Vector
    from PIL import Image, ImageDraw

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = False
    scene.render.resolution_x = int(size)
    scene.render.resolution_y = int(size)

    world = bpy.data.worlds.new("RigPreviewWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.94, 0.93, 0.91, 1.0)
    bg.inputs["Strength"].default_value = 0.75
    scene.world = world

    # Compute overall bounds
    corners = []
    for o in mesh_objs:
        if o.type == "MESH":
            corners.extend(o.matrix_world @ Vector(c) for c in o.bound_box)
    bmin = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    bmax = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    center = 0.5 * (bmin + bmax)
    span = max((bmax - bmin).length, 0.2)

    def _aim(obj: Any, tgt: Vector) -> None:
        obj.rotation_euler = (tgt - obj.location).to_track_quat("-Z", "Y").to_euler()

    for offset, energy in (
        (Vector((-1.5, -1.8, 1.8)), 160.0),
        (Vector((1.6, -1.4, 0.9)), 45.0),
        (Vector((0.8, 1.8, 1.5)), 110.0),
    ):
        bpy.ops.object.light_add(type="AREA", location=center + offset * span)
        l = bpy.context.object
        l.data.energy = energy * (span ** 2)
        l.data.size = 1.2 * span
        _aim(l, center)

    bpy.ops.object.camera_add(location=center + Vector((-0.75 * span, -1.95 * span, 0.25 * span)))
    cam = scene.camera = bpy.context.object
    cam.data.lens = 55.0
    _aim(cam, center)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    panels = []
    chosen = list(clips)[:4]
    for cname in chosen:
        act = bpy.data.actions.get(cname)
        if act is None:
            continue
        arm_obj.animation_data.action = act
        # Pick an expressive mid-action frame (apex for jump, mid-stride for walk/run)
        fr_end = int(act.frame_range[1])
        sample_fr = max(1, fr_end // 2) if cname == "jump" else max(1, fr_end // 4)
        scene.frame_set(sample_fr)
        tmp_img = out_p.parent / f"_pose_{cname}.png"
        scene.render.filepath = str(tmp_img)
        bpy.ops.render.render(write_still=True)
        panels.append((f"{cname} (f{sample_fr})", Image.open(tmp_img).convert("RGB")))
        tmp_img.unlink(missing_ok=True)

    if not panels:
        return out_p
    header = 30
    strip = Image.new("RGB", (size * len(panels), size + header), (32, 30, 28))
    draw = ImageDraw.Draw(strip)
    for i, (lbl, im) in enumerate(panels):
        draw.text((i * size + 12, 8), lbl, fill=(246, 234, 206))
        strip.paste(im, (i * size, header))
    strip.save(out_p)
    return out_p


def main(argv: Optional[Sequence[str]] = None) -> int:
    import bpy

    args_raw = list(argv) if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    )
    ap = argparse.ArgumentParser(description="Auto-rig and animate a 3D GLB/Blend asset in Blender.")
    ap.add_argument("input", help="Input .glb/.gltf/.blend path")
    ap.add_argument("output", help="Output rigged & animated .glb path")
    ap.add_argument("--category", default="auto", choices=("auto",) + CATEGORIES)
    ap.add_argument("--clips", default="", help="Comma-separated clip names (default: category preset)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--blend", default="", help="Optional path to also save rigged .blend")
    ap.add_argument("--preview", default="", help="Optional pose verification strip PNG path")
    ap.add_argument("--report", default="", help="Optional JSON summary path")
    ns = ap.parse_args(args_raw)

    inp = Path(ns.input)
    out = Path(ns.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    if inp.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(inp))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(inp))

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    req_clips = [c.strip() for c in ns.clips.split(",") if c.strip()] or None
    arm_obj, skel, created = build_rig_and_animations_in_blender(
        meshes, category=ns.category, clips=req_clips, fps=ns.fps
    )

    if ns.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(ns.blend))

    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_skins=True,
        export_animations=True,
        export_nla_strips=True,
        export_cameras=False,
        export_lights=False,
    )

    summary = {
        "input": str(inp),
        "output": str(out),
        "category": skel.category,
        "bone_count": len(skel.bone_names),
        "bones": skel.bone_names,
        "clips": created,
        "fps": ns.fps,
    }
    if ns.preview:
        render_pose_preview_sheet(arm_obj, meshes, created, ns.preview)
        summary["preview"] = str(ns.preview)
    if ns.report:
        Path(ns.report).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
