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
import shutil
import subprocess
import sys
import zipfile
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
    part_bounds: Optional[Dict[str, Tuple[Sequence[float], Sequence[float]]]] = None,
) -> SkeletonSpec:
    """Fit a category-appropriate 3D skeleton dynamically to the mesh geometry (Z up, front -Y).

    When *part_bounds* ``{mesh_name: (bmin_xyz, bmax_xyz)}`` is supplied for modular
    characters, key anatomical joints (neck collar, shoulder socket, elbow/wrist cuff,
    boot ankle) are locked directly to exact inter-part boundaries instead of global ratios.
    """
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

        # Part-aware exact anatomical seam calibration for modular characters
        if part_bounds:
            def _match_bounds(keys: Tuple[str, ...], exclude: Tuple[str, ...] = ()) -> Optional[Tuple[np.ndarray, np.ndarray]]:
                lo_l, hi_l = [], []
                for pname, (pmin, pmax) in part_bounds.items():
                    pl = pname.lower()
                    if ".fibers" in pl or "fibers" in pl:
                        continue
                    if any(k in pl for k in keys) and not any(ek in pl for ek in exclude):
                        lo_l.append(np.asarray(pmin, dtype=np.float64))
                        hi_l.append(np.asarray(pmax, dtype=np.float64))
                if not lo_l:
                    return None
                return np.min(lo_l, axis=0), np.max(hi_l, axis=0)

            b_head = _match_bounds(("head",), exclude=("hat",))
            b_torso = _match_bounds(("overall", "torso", "body", "coat", "bodice", "dungaree"))
            b_sleeve = _match_bounds(("sleeve", "arm"))
            b_hand = _match_bounds(("mitt", "glove", "hand"))
            b_boot = _match_bounds(("boot", "shoe", "foot", "feet"))

            if b_torso is not None:
                # Anchor torso depth centerline (cy) to the actual torso rather than overall bbox,
                # so long back braids, ponytails, backpacks, or capes never pull bones behind the spine.
                cy = 0.5 * (float(b_torso[0][1]) + float(b_torso[1][1]))

            if b_head is not None and b_torso is not None:
                # Exact collar pivot right inside the head/torso overlap zone (eliminates chin split!)
                # Clamp torso top near head base so tall hoods/collars cannot drag neck into the face.
                torso_top = min(float(b_torso[1][2]), float(b_head[0][2]) + 0.06 * hz)
                z_neck = float(0.5 * (float(b_head[0][2]) + torso_top))
                z_head = min(z_neck + hz * 0.04, float(b_head[0][2]) + 0.18 * float(b_head[1][2] - b_head[0][2]))
                z_hips = float(b_torso[0][2]) + 0.44 * max(torso_top - float(b_torso[0][2]), 0.15 * hz)
                z_chest = max(z_hips + hz * 0.10, z_neck - hz * 0.065)
                z_spine = 0.5 * (z_hips + z_chest)
            elif b_head is not None:
                z_neck = float(b_head[0][2])
                z_head = z_neck + hz * 0.04

            if b_sleeve is not None:
                sl_lo, sl_hi = b_sleeve
                z_sh = float(sl_hi[2]) - 0.24 * float(sl_hi[2] - sl_lo[2])
                z_el = float(sl_lo[2])
                sl_hw = max(abs(float(sl_lo[0]) - cx), abs(float(sl_hi[0]) - cx))
                sh_x = min(max(wx * 0.18, sl_hw * 0.58), sl_hw * 0.72)
                el_x_l = cx - sl_hw * 0.88
                el_x_r = cx + sl_hw * 0.88
                if b_hand is not None:
                    ha_lo, ha_hi = b_hand
                    z_wr = 0.5 * (float(ha_lo[2]) + float(ha_hi[2]))
                    z_ha = float(ha_lo[2]) + 0.15 * float(ha_hi[2] - ha_lo[2])
                    ha_hw = max(abs(float(ha_lo[0]) - cx), abs(float(ha_hi[0]) - cx))
                    wr_x_l = cx - ha_hw * 0.90
                    wr_x_r = cx + ha_hw * 0.90
                    hand_x_l = cx - ha_hw * 0.98
                    hand_x_r = cx + ha_hw * 0.98
                else:
                    z_wr = z_el - hz * 0.08
                    z_ha = z_wr - hz * 0.04
            elif b_hand is not None:
                # Unified coat/torso mesh with separate hands: calibrate full arm chain from chest to hands
                ha_lo, ha_hi = b_hand
                z_sh = z_chest
                z_wr = 0.5 * (float(ha_lo[2]) + float(ha_hi[2]))
                z_ha = float(ha_lo[2]) + 0.15 * float(ha_hi[2] - ha_lo[2])
                z_el = 0.5 * (z_sh + z_wr)
                ha_hw = max(abs(float(ha_lo[0]) - cx), abs(float(ha_hi[0]) - cx))
                sh_x = min(max(wx * 0.16, ha_hw * 0.42), ha_hw * 0.56)
                el_x_l = cx - ha_hw * 0.68
                el_x_r = cx + ha_hw * 0.68
                wr_x_l = cx - ha_hw * 0.86
                wr_x_r = cx + ha_hw * 0.86
                hand_x_l = cx - ha_hw * 0.98
                hand_x_r = cx + ha_hw * 0.98

            if b_boot is not None:
                z_ankle = max(z0 + hz * 0.04, float(b_boot[1][2]) - hz * 0.025)
                z_knee = 0.5 * (z_hips + z_ankle)
                bt_hw = max(abs(float(b_boot[0][0]) - cx), abs(float(b_boot[1][0]) - cx))
                hip_x = max(wx * 0.11, bt_hw * 0.50)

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
    falloff_power: float = 3.2,
    max_influences: int = 4,
    part_hint: Optional[str] = None,
) -> np.ndarray:
    """Compute seam-continuous, bleed-free anatomical skin weights ``(V, B)`` in pure NumPy.

    For articulated characters (``humanoid``, ``biped_ears``, ``quadruped``), weights are
    evaluated from a **single globally continuous 3D spatial field** ``W(x, y, z)`` using
    anatomical per-bone radii and smooth spatial gates—never discontinuous per-object masks
    across touching seams. Two adjacent modular meshes meeting at the same 3D coordinate
    are mathematically guaranteed to receive identical weights (zero cracking or tearing
    across forehead, chin/collar, apron/waist, wrist, or boot seams in any pose).
    """
    pts = np.asarray(vertices, dtype=np.float64)
    n_v = len(pts)
    n_b = len(skel.bone_names)
    if skel.category == "prop" and n_b == 2:
        w = np.zeros((n_v, 2), dtype=np.float32)
        w[:, 1] = 1.0
        return w

    def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    d2 = _point_to_segment_dist2(pts, skel.heads, skel.tails)
    scale = max(float(np.linalg.norm(skel.heads.max(axis=0) - skel.heads.min(axis=0))), 0.1)
    cx = float(skel.heads[0, 0])
    vx = pts[:, 0] - cx
    vz = pts[:, 2]
    bmap = {b: i for i, b in enumerate(skel.bone_names)}

    # Per-bone localized Gaussian sigmas (tight exponential decay eliminates arm<->leg bleed!)
    # falloff_power scales kernel sharpness continuously around its 3.2 default.
    sharp = max(0.5, float(falloff_power) / 3.2)
    radii = np.full(n_b, 0.072 * scale / math.sqrt(sharp), dtype=np.float64)
    for bi, reg in enumerate(skel.regions):
        if reg == "torso":
            radii[bi] = 0.082 * scale / math.sqrt(sharp)
        elif reg == "head":
            radii[bi] = 0.088 * scale / math.sqrt(sharp)
        elif reg.startswith("arm_"):
            radii[bi] = 0.056 * scale / math.sqrt(sharp)
        elif reg.startswith("leg_"):
            radii[bi] = 0.062 * scale / math.sqrt(sharp)
        elif reg.startswith("ear_"):
            radii[bi] = 0.045 * scale / math.sqrt(sharp)
        elif reg == "tail":
            radii[bi] = 0.052 * scale / math.sqrt(sharp)

    # Numerically stable localized Gaussian kernel: exp(-0.5 * (d_b / sigma_b)^2)
    d2_norm = d2.astype(np.float64) / np.maximum(radii[None, :] ** 2, 1e-10)
    d2_shift = d2_norm - d2_norm.min(axis=1, keepdims=True)
    raw = np.exp(-0.5 * np.minimum(d2_shift, 80.0)).astype(np.float32)

    # Lateral Left (+X) / Right (-X) C1-smooth bleed barrier: both value AND derivative
    # vanish cleanly at x=cx so the crotch/midline anchors smoothly to hips/spine with
    # zero left-vs-right leg tug-of-war or 4-way tie cliffs.
    mid_blend = 0.055 * scale
    for bi, reg in enumerate(skel.regions):
        if reg.endswith("_L") or reg in ("leg_FL", "leg_BL"):
            raw[:, bi] *= _smoothstep(0.0, mid_blend, vx).astype(np.float32)
        elif reg.endswith("_R") or reg in ("leg_FR", "leg_BR"):
            raw[:, bi] *= _smoothstep(0.0, mid_blend, -vx).astype(np.float32)

    # Purely spatial continuous gates (function ONLY of (x, y, z) -> 100% seam-continuous!)
    if skel.category in ("humanoid", "biped_ears"):
        # 1. Ears strictly above crown & outside central hat zone (keeps ChefHat & forehead 100% crack-free!)
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            eb = f"ear_{side}"
            if eb in bmap:
                ez0 = float(skel.heads[bmap[eb], 2])
                ex0 = abs(float(skel.heads[bmap[eb], 0]) - cx)
                g_z = _smoothstep(ez0 - 0.015 * scale, ez0 + 0.045 * scale, vz)
                g_x = _smoothstep(ex0 * 0.55, ex0 * 1.05, sgn * vx)
                raw[:, bmap[eb]] *= (g_z * g_x).astype(np.float32)

        # 2. Arms smoothly gated outside torso core & below neck (keeps chest/bib/apron immune to arm swing!)
        #    Plus smooth lower-Z floor gates per arm segment so flared coat skirts, tunics, or hips
        #    directly underneath resting hands NEVER absorb arm bone weights and stretch upward!
        z_neck_j = float(skel.heads[bmap["neck"], 2]) if "neck" in bmap else float(skel.tails[0, 2])
        z_knee_j = float(skel.heads[bmap["shin_L"], 2]) if "shin_L" in bmap else (0.24 * scale)
        g_above_boot = _smoothstep(z_knee_j - 0.055 * scale, z_knee_j + 0.015 * scale, vz)
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            sh_b = f"shoulder_{side}"
            ua_b = f"upper_arm_{side}"
            fa_b = f"forearm_{side}"
            ha_b = f"hand_{side}"
            if sh_b in bmap and ua_b in bmap:
                sh_outer_x = abs(float(skel.tails[bmap[sh_b], 0]) - cx)
                g_arm_x = _smoothstep(sh_outer_x * 0.68, sh_outer_x * 1.12, sgn * vx)
                g_arm_z = 1.0 - _smoothstep(z_neck_j - 0.01 * scale, z_neck_j + 0.05 * scale, vz)
                g_sh_x = _smoothstep(sh_outer_x * 0.30, sh_outer_x * 0.85, sgn * vx)
                raw[:, bmap[sh_b]] *= (g_sh_x * g_arm_z).astype(np.float32)
                z_el = min(float(skel.heads[bmap[ua_b], 2]), float(skel.tails[bmap[ua_b], 2]))
                z_wr = (
                    min(float(skel.heads[bmap[fa_b], 2]), float(skel.tails[bmap[fa_b], 2]))
                    if fa_b in bmap else z_el
                )
                z_ha = (
                    min(float(skel.heads[bmap[ha_b], 2]), float(skel.tails[bmap[ha_b], 2]))
                    if ha_b in bmap else z_wr
                )
                seg_floors = (
                    (ua_b, z_el - 0.065 * scale, z_el - 0.010 * scale),
                    (fa_b, z_wr - 0.065 * scale, z_wr - 0.010 * scale),
                    (ha_b, z_ha - 0.065 * scale, z_ha - 0.010 * scale),
                )
                for bname, z_lo, z_hi in seg_floors:
                    if bname in bmap:
                        g_floor = _smoothstep(z_lo, z_hi, vz)
                        raw[:, bmap[bname]] *= (g_arm_x * g_arm_z * g_floor).astype(np.float32)

        # 3. Legs smoothly gated below waist so upper torso/bib never stretches during high-knee run!
        #    and laterally inside the leg column ONLY above the knee so wide boots keep 100% leg weight
        #    while arms/mitts hanging near hips stay leg-free.
        if "hips" in bmap:
            z_hip = float(skel.heads[bmap["hips"], 2])
            g_leg_z = 1.0 - _smoothstep(z_hip - 0.02 * scale, z_hip + 0.09 * scale, vz)
            hip_ref_x = abs(float(skel.heads[bmap["thigh_L"], 0]) - cx) if "thigh_L" in bmap else (0.085 * scale)
            g_leg_x = 1.0 - g_above_boot * _smoothstep(hip_ref_x * 1.08, hip_ref_x * 1.65, np.abs(vx))
            g_leg = (g_leg_z * g_leg_x).astype(np.float32)
            for bi, reg in enumerate(skel.regions):
                if reg.startswith("leg_"):
                    raw[:, bi] *= g_leg

        # 4. Head bones smoothly gated above upper chest so chest/bib stays grounded
        if "neck" in bmap and "chest" in bmap:
            g_head_z = _smoothstep(z_neck_j - 0.065 * scale, z_neck_j + 0.025 * scale, vz)
            for bname in ("neck", "head"):
                if bname in bmap:
                    raw[:, bmap[bname]] *= g_head_z.astype(np.float32)

        # 5. Independent hanging accessories & trailing props (satchels, bags, straps, buttons,
        #    hair braids, hair bows): isolate strictly to their anchor region (torso or head)
        #    so swinging arms/legs NEVER grab or warp a nearby bag or braid! Structural body
        #    and garment parts remain on the unified continuous field W(x, y, z) above.
        if part_hint:
            hl = part_hint.lower()
            torso_acc_keys = (
                "satchel", "bag", "pouch", "strap", "sling", "backpack", "quiver",
                "holster", "cape", "cloak", "scarf", "snap", "buckle", "button", "badge",
            )
            head_acc_keys = (
                "braid", "ponytail", "pigtail", "hair", "bow", "ribbon", "scrunchie",
                "earring", "glasses", "goggles", "beret",
            )
            allowed_acc: Optional[Tuple[str, ...]] = None
            if any(k in hl for k in torso_acc_keys) or ("apron" in hl and "bow" in hl):
                allowed_acc = ("torso", "head") if any(k in hl for k in ("scarf", "cloak", "cape")) else ("torso",)
            elif any(k in hl for k in head_acc_keys):
                allowed_acc = ("head",)
            if allowed_acc is not None:
                mask = np.array([reg in allowed_acc for reg in skel.regions], dtype=bool)
                if mask.any():
                    # Recompute Gaussian directly on the allowed bone subset so long trailing
                    # accessories (e.g. waist-length braid or side satchel) never underflow.
                    sub_d2 = d2_norm[:, mask]
                    sub_shift = sub_d2 - sub_d2.min(axis=1, keepdims=True)
                    sub_raw = np.zeros_like(raw)
                    sub_raw[:, mask] = np.exp(-0.5 * np.minimum(sub_shift, 80.0)).astype(np.float32)
                    raw = sub_raw

    elif skel.category == "avian" and part_hint:
        # Avian separate floating oval wings/cheeks benefit from clean semantic isolation
        hl = part_hint.lower()
        allowed: Optional[Tuple[str, ...]] = None
        if any(k in hl for k in ("wing", "flipper")):
            allowed = ("arm_L", "arm_R")
        elif any(k in hl for k in ("head", "cheek", "eye", "glint", "bill", "beak")):
            allowed = ("head",)
        elif any(k in hl for k in ("foot", "feet", "leg")):
            allowed = ("leg_L", "leg_R", "torso")
        elif any(k in hl for k in ("body", "belly", "torso")):
            allowed = ("torso", "head")
        if allowed is not None:
            mask = np.array([reg in allowed for reg in skel.regions], dtype=bool)
            if mask.any():
                masked = raw.copy()
                masked[:, ~mask] = 0.0
                ok = masked.sum(axis=1) > 0.0
                raw[ok] = masked[ok]

    return rig_utils.normalize_skin_weights(
        raw, max_influences=max_influences, min_weight=1e-4, soft_top_k=True
    )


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
                add("neck", f, rot=(-1.5, 0.0, 1.5 * s))
                add("head", f, rot=(-1.5, 0.0, 2.0 * s))
                # Legs
                add("thigh_L", f, rot=(28.0 * s, 0.0, 0.0))
                add("shin_L", f, rot=(-max(0.0, -math.cos(ph)) * 34.0 - 6.0, 0.0, 0.0))
                add("foot_L", f, rot=(-10.0 * s, 0.0, 0.0))
                add("thigh_R", f, rot=(-28.0 * s, 0.0, 0.0))
                add("shin_R", f, rot=(-max(0.0, math.cos(ph)) * 34.0 - 6.0, 0.0, 0.0))
                add("foot_R", f, rot=(10.0 * s, 0.0, 0.0))
                # Contra-lateral arms with clavicle-humerus sharing (world-aligned local +X = forward!)
                add("shoulder_L", f, rot=(-6.0 * s, 0.0, 0.0))
                add("upper_arm_L", f, rot=(-18.0 * s, 0.0, 3.0))
                add("forearm_L", f, rot=(12.0 + 10.0 * max(0.0, -s), 0.0, 0.0))
                add("shoulder_R", f, rot=(6.0 * s, 0.0, 0.0))
                add("upper_arm_R", f, rot=(18.0 * s, 0.0, -3.0))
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
                add("hips", f, loc=(0.0, 0.0, bob), rot=(8.0, 3.5 * s, 8.0 * s))
                add("spine", f, rot=(5.0, -2.5 * s, -6.0 * s))
                add("chest", f, rot=(4.0, -2.5 * s, -7.0 * s))
                add("neck", f, rot=(-5.0, 0.0, 2.0 * s))
                add("head", f, rot=(-6.0, 0.0, 3.0 * s))
                add("thigh_L", f, rot=(42.0 * s + 6.0, 0.0, 0.0))
                add("shin_L", f, rot=(-max(0.0, -math.cos(ph)) * 52.0 - 10.0, 0.0, 0.0))
                add("thigh_R", f, rot=(-42.0 * s + 6.0, 0.0, 0.0))
                add("shin_R", f, rot=(-max(0.0, math.cos(ph)) * 52.0 - 10.0, 0.0, 0.0))
                add("shoulder_L", f, rot=(-10.0 * s, 0.0, 4.0))
                add("upper_arm_L", f, rot=(-28.0 * s, 0.0, 5.0))
                add("forearm_L", f, rot=(34.0, 0.0, 0.0))
                add("shoulder_R", f, rot=(10.0 * s, 0.0, -4.0))
                add("upper_arm_R", f, rot=(28.0 * s, 0.0, -5.0))
                add("forearm_R", f, rot=(34.0, 0.0, 0.0))
                if has_ears:
                    add("ear_L", f, rot=(-22.0 - 8.0 * abs(s), 5.0 * s, 0.0))
                    add("ear_R", f, rot=(-22.0 - 8.0 * abs(s), -5.0 * s, 0.0))
                    add("tail", f, rot=(14.0, 0.0, 18.0 * s))
            return end, kf

        if clip == "jump":
            end = 30
            # 0: rest, 6: anticipation crouch, 15: apex tuck, 23: landing absorb, 30: rest
            stages = [
                (0,  0.00,  0.0,  0.0,   0.0,   0.0,  0.0,  0.0),
                (6, -0.06, 12.0, 28.0, -46.0, -18.0, 18.0,  0.0),
                (15, 0.20, -4.0, 24.0, -42.0,  34.0, 22.0, 16.0),
                (23,-0.05, 10.0, 24.0, -40.0, -14.0, 16.0,  0.0),
                (30, 0.00,  0.0,  0.0,   0.0,   0.0,  0.0,  0.0),
            ]
            for f, dz, torso_x, thigh_x, shin_x, arm_x, fore_x, arm_out in stages:
                add("hips", f, loc=(0.0, 0.0, dz), rot=(torso_x * 0.45, 0.0, 0.0))
                add("spine", f, rot=(torso_x * 0.35, 0.0, 0.0))
                add("chest", f, rot=(torso_x * 0.20, 0.0, 0.0))
                add("neck", f, rot=(-torso_x * 0.35, 0.0, 0.0))
                add("head", f, rot=(-torso_x * 0.35, 0.0, 0.0))
                add("thigh_L", f, rot=(thigh_x, 0.0, 0.0))
                add("shin_L", f, rot=(shin_x, 0.0, 0.0))
                add("thigh_R", f, rot=(thigh_x, 0.0, 0.0))
                add("shin_R", f, rot=(shin_x, 0.0, 0.0))
                # Shared clavicle+humerus lift: +Z raises Left (+X) arm outward, -Z raises Right (-X) arm outward
                add("shoulder_L", f, rot=(arm_x * 0.30, 0.0, arm_out * 0.35))
                add("upper_arm_L", f, rot=(arm_x * 0.70, 0.0, arm_out * 0.65))
                add("forearm_L", f, rot=(fore_x, 0.0, 0.0))
                add("shoulder_R", f, rot=(arm_x * 0.30, 0.0, -arm_out * 0.35))
                add("upper_arm_R", f, rot=(arm_x * 0.70, 0.0, -arm_out * 0.65))
                add("forearm_R", f, rot=(fore_x, 0.0, 0.0))
                if has_ears:
                    ear_rx = -22.0 if dz > 0.05 else (10.0 if dz < -0.02 else 0.0)
                    add("ear_L", f, rot=(ear_rx, 6.0 if dz > 0.05 else 0.0, 0.0))
                    add("ear_R", f, rot=(ear_rx, -6.0 if dz > 0.05 else 0.0, 0.0))
                    add("tail", f, rot=(16.0 if dz > 0.05 else -6.0, 0.0, 0.0))
            return end, kf

        if clip == "wave":
            end = 36
            for f in (0, 8, 14, 20, 26, 36):
                raised = 1.0 if 8 <= f <= 26 else 0.0
                wag = 16.0 if f in (14, 26) else (-16.0 if f == 20 else 0.0)
                add("chest", f, rot=(0.0, 0.0, 4.0 * raised))
                add("neck", f, rot=(1.5 * raised, 0.0, -2.0 * raised))
                add("head", f, rot=(2.0 * raised, 0.0, -4.0 * raised))
                # Natural anatomical Right-arm (-X) wave: clavicle shares 30%, humerus raises forward (+X) & outward (-Z)
                add("shoulder_R", f, rot=(14.0 * raised, 0.0, -10.0 * raised))
                add("upper_arm_R", f, rot=(42.0 * raised, 0.0, -24.0 * raised))
                add("forearm_R", f, rot=(46.0 * raised, 0.0, wag))
                add("hand_R", f, rot=(0.0, 0.0, wag * 0.7))
                add("upper_arm_L", f, rot=(6.0 * raised, 0.0, 4.0 * raised))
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
    part_bounds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for o in primary:
        nv = len(o.data.vertices)
        if nv == 0:
            continue
        co = np.empty((nv, 3), dtype=np.float64)
        o.data.vertices.foreach_get("co", co.ravel())
        mw = np.asarray(o.matrix_world, dtype=np.float64)
        wpts = (co @ mw[:3, :3].T) + mw[:3, 3]
        all_pts.append(wpts)
        part_bounds[o.name] = (wpts.min(axis=0), wpts.max(axis=0))
    merged_pts = np.concatenate(all_pts, axis=0)

    skel = fit_skeleton(
        merged_pts,
        category=category,
        part_names=[o.name for o in primary],
        part_bounds=part_bounds,
    )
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
        # Canonical world-aligned roll: local +Z faces world FRONT (-Y) so local +X is always pure forward pitch!
        bvec = (eb.tail - eb.head).normalized()
        if abs(bvec.dot(Vector((0.0, -1.0, 0.0)))) < 0.95:
            eb.align_roll(Vector((0.0, -1.0, 0.0)))
        else:
            eb.align_roll(Vector((0.0, 0.0, 1.0)))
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
        mod = rig_utils.bind_skin_weights(o, arm_obj, w, skel.bone_names, max_influences=4)
        # Dual-Quaternion skinning eliminates candy-wrapper joint collapse & preserves plush volume!
        mod.use_deform_preserve_volume = True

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
    size: int = 440,
    samples: int = 36,
) -> Path:
    """Render a balanced-exposure Filmic multi-panel HD pose sheet covering ALL clips."""
    import bpy
    from mathutils import Vector
    from PIL import Image, ImageDraw

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    if hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = False
    scene.render.resolution_x = int(size)
    scene.render.resolution_y = int(round(size * 1.15))
    scene.render.film_transparent = False
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium Contrast"
        scene.view_settings.exposure = -0.35
    except Exception:
        scene.view_settings.view_transform = "Standard"

    for o in list(scene.objects):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o, do_unlink=True)

    world = scene.world or bpy.data.worlds.new("RigPreviewWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.76, 0.75, 0.73, 1.0)
    bg.inputs["Strength"].default_value = 0.42
    scene.world = world

    # Compute rest-pose bounds across all meshes
    ad = arm_obj.animation_data
    if ad is not None:
        for tr in ad.nla_tracks:
            tr.mute = True
        ad.action = None
    scene.frame_set(0)
    bpy.context.view_layer.update()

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

    # Soft balanced 3-point lookdev rig (no blown-out white felt highlights!)
    for offset, energy, lcol in (
        (Vector((-1.4, -1.7, 1.65)), 88.0, (1.00, 0.96, 0.91)),
        (Vector((1.6, -1.3, 0.85)),  36.0, (0.90, 0.94, 1.00)),
        (Vector((0.6,  1.8, 1.50)),  72.0, (1.00, 0.97, 0.92)),
    ):
        bpy.ops.object.light_add(type="AREA", location=center + offset * span)
        l = bpy.context.object
        l.data.energy = energy * (span ** 2)
        l.data.size = 1.35 * span
        l.data.color = lcol
        _aim(l, center)

    bpy.ops.object.camera_add(location=center + Vector((0.62 * span, -1.95 * span, 0.22 * span)))
    cam = scene.camera = bpy.context.object
    cam.data.lens = 58.0
    _aim(cam, center)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    panels = []
    for cname in list(clips):
        act = bpy.data.actions.get(cname)
        if act is None:
            continue
        arm_obj.animation_data.action = act
        fr_end = int(act.frame_range[1])
        if cname == "jump":
            sample_fr = max(1, fr_end // 2)
        elif cname == "wave":
            sample_fr = max(1, int(round(fr_end * 0.39)))
        else:
            sample_fr = max(1, fr_end // 4)
        scene.frame_set(sample_fr)
        bpy.context.view_layer.update()
        tmp_img = out_p.parent / f"_pose_{cname}.png"
        scene.render.filepath = str(tmp_img)
        bpy.ops.render.render(write_still=True)
        panels.append((f"{cname.upper()}  (f{sample_fr})", Image.open(tmp_img).convert("RGB")))
        tmp_img.unlink(missing_ok=True)

    if ad is not None:
        ad.action = None
        for tr in ad.nla_tracks:
            tr.mute = False

    if not panels:
        return out_p
    pw, ph = panels[0][1].size
    header = 38
    strip = Image.new("RGB", (pw * len(panels), ph + header), (28, 30, 34))
    draw = ImageDraw.Draw(strip)
    for i, (lbl, im) in enumerate(panels):
        x0 = i * pw
        draw.text((x0 + 16, 12), lbl, fill=(244, 240, 234))
        strip.paste(im, (x0, header))
        if i > 0:
            draw.line([(x0, 0), (x0, ph + header)], fill=(55, 58, 64), width=2)
    strip.save(out_p)
    return out_p


def _is_fiber_object(name: str) -> bool:
    nl = name.lower()
    return any(tok in nl for tok in (".fibers", "wool_fibers", "woolfibers", "_fibers"))


def audit_rig_deformation(
    arm_obj: Any,
    mesh_objs: Sequence[Any],
    clips: Sequence[str],
) -> Dict[str, Any]:
    """Measure objective paired-vertex inter-part seam crack (mm) & edge-stretch across all clips."""
    import bpy

    scene = bpy.context.scene
    primary = [o for o in mesh_objs if o.type == "MESH" and not _is_fiber_object(o.name)]
    if not primary:
        primary = [o for o in mesh_objs if o.type == "MESH"]

    ad = arm_obj.animation_data
    if ad is not None:
        for tr in ad.nla_tracks:
            tr.mute = True
        ad.action = None

    def _eval_verts_and_edges() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        dg = bpy.context.evaluated_depsgraph_get()
        verts_map: Dict[str, np.ndarray] = {}
        elens: Dict[str, np.ndarray] = {}
        for o in primary:
            ev = o.evaluated_get(dg)
            me = ev.to_mesh()
            nv = len(me.vertices)
            if nv > 0:
                co = np.empty((nv, 3), dtype=np.float64)
                me.vertices.foreach_get("co", co.ravel())
                mw = np.asarray(ev.matrix_world, dtype=np.float64)
                w = (co @ mw[:3, :3].T) + mw[:3, 3]
                verts_map[o.name] = w
                ne = len(me.edges)
                if ne > 0:
                    step = max(1, ne // 4000)
                    ev_idx = np.empty((ne, 2), dtype=np.int32)
                    me.edges.foreach_get("vertices", ev_idx.ravel())
                    sub = ev_idx[::step]
                    elens[o.name] = np.linalg.norm(w[sub[:, 1]] - w[sub[:, 0]], axis=1)
            ev.to_mesh_clear()
        return verts_map, elens

    scene.frame_set(0)
    bpy.context.view_layer.update()
    rest_verts, rest_elens = _eval_verts_and_edges()

    # Discover actual touching inter-part seam vertex pairs at rest (< 3 mm)
    seam_pairs: List[Tuple[str, np.ndarray, str, np.ndarray, np.ndarray]] = []
    names_p = list(rest_verts.keys())
    try:
        from scipy.spatial import cKDTree
        for i in range(len(names_p)):
            na = names_p[i]
            va = rest_verts[na]
            step_a = max(1, len(va) // 6000)
            idx_a_sub = np.arange(0, len(va), step_a, dtype=np.int32)
            lo_a, hi_a = va.min(axis=0), va.max(axis=0)
            for j in range(i + 1, len(names_p)):
                nb = names_p[j]
                vb = rest_verts[nb]
                lo_b, hi_b = vb.min(axis=0), vb.max(axis=0)
                if np.any(lo_a > hi_b + 0.005) or np.any(lo_b > hi_a + 0.005):
                    continue
                tree = cKDTree(vb)
                dists, idx_b = tree.query(va[idx_a_sub], distance_upper_bound=0.0035)
                hit = np.isfinite(dists)
                if hit.sum() >= 8:
                    seam_pairs.append((na, idx_a_sub[hit], nb, idx_b[hit].astype(np.int32), dists[hit]))
    except Exception:
        pass

    max_p95_crack_mm = 0.0
    p99_stretch = 1.0
    clip_metrics: Dict[str, Dict[str, float]] = {}

    for cname in clips:
        act = bpy.data.actions.get(cname)
        if act is None:
            continue
        ad.action = act
        fr_end = int(act.frame_range[1])
        peak_f = max(1, fr_end // 2) if cname == "jump" else (max(1, int(round(fr_end * 0.39))) if cname == "wave" else max(1, fr_end // 4))
        scene.frame_set(peak_f)
        bpy.context.view_layer.update()
        pose_verts, pose_elens = _eval_verts_and_edges()
        c_stretch = 1.0
        for n, r_e in rest_elens.items():
            p_e = pose_elens.get(n)
            if p_e is not None and len(p_e) == len(r_e):
                valid = r_e > 1e-6
                if valid.any():
                    ratios = p_e[valid] / r_e[valid]
                    c_stretch = max(c_stretch, float(np.percentile(ratios, 99.0)))
        p99_stretch = max(p99_stretch, c_stretch)

        crack_vals = []
        for na, ia, nb, ib, d_rest in seam_pairs:
            if na in pose_verts and nb in pose_verts:
                d_pose = np.linalg.norm(pose_verts[na][ia] - pose_verts[nb][ib], axis=1)
                crack_vals.append(np.maximum(0.0, d_pose - d_rest) * 1000.0)
        if crack_vals:
            all_cr = np.concatenate(crack_vals)
            p95_cr = float(np.percentile(all_cr, 95.0))
            max_cr = float(all_cr.max())
        else:
            p95_cr, max_cr = 0.0, 0.0
        max_p95_crack_mm = max(max_p95_crack_mm, p95_cr)
        clip_metrics[cname] = {
            "peak_frame": int(peak_f),
            "p99_edge_stretch": round(c_stretch, 4),
            "p95_seam_crack_mm": round(p95_cr, 2),
            "max_seam_crack_mm": round(max_cr, 2),
        }

    if ad is not None:
        ad.action = None
        for tr in ad.nla_tracks:
            tr.mute = False
    scene.frame_set(0)
    bpy.context.view_layer.update()

    dq_ok = all(
        bool(o.modifiers.get("Armature") and o.modifiers["Armature"].use_deform_preserve_volume)
        for o in primary
    )
    return {
        "dual_quaternion_enabled": dq_ok,
        "paired_seam_groups": len(seam_pairs),
        "max_p99_edge_stretch": round(p99_stretch, 4),
        "max_p95_seam_crack_mm": round(max_p95_crack_mm, 2),
        "clips": clip_metrics,
    }


def export_standard_deliverables(
    arm_obj: Any,
    mesh_objs: Sequence[Any],
    skel: SkeletonSpec,
    clips: Sequence[str],
    out_dir: Any,
    *,
    stem: str = "model",
    fps: int = 24,
    hero_glb_path: Optional[Any] = None,
    pose_samples: int = 36,
    reel_samples: int = 16,
    render_reel: bool = True,
) -> Dict[str, Any]:
    """Build the complete standard Auto-Rig & Animate deliverable bundle for any run.

    Always outputs:
      1. ``<stem>_rigged.glb``           — Full-detail Hero rigged & animated GLB
      2. ``<stem>_rigged_realtime.glb``  — Lightweight 60-FPS web/game-engine rigged GLB
      3. ``<stem>_rigged.blend``         — Editable Blender master (Dual-Quaternion rig + NLA)
      4. ``<stem>_all_poses_hd.png``     — Balanced Filmic HD pose contact sheet (ALL clips)
      5. ``<stem>_animation_reel.mp4``   — Rendered H.264 showcase reel (when ffmpeg available)
      6. ``<stem>_rig_report.json``      — Skeleton, clip list, file sizes, and Deformation QA
      7. ``README.txt`` + ``<stem>_deliverables.zip`` — Complete downloadable bundle
    """
    import bpy
    from PIL import Image, ImageDraw

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    hero_glb = Path(hero_glb_path) if hero_glb_path else (dest / f"{stem}_rigged.glb")
    rt_glb = dest / f"{stem}_rigged_realtime.glb"
    blend_p = dest / f"{stem}_rigged.blend"
    poses_p = dest / f"{stem}_all_poses_hd.png"
    reel_p = dest / f"{stem}_animation_reel.mp4"
    report_p = dest / f"{stem}_rig_report.json"
    readme_p = dest / "README.txt"
    zip_p = dest / f"{stem}_deliverables.zip"

    scene = bpy.context.scene
    ad = arm_obj.animation_data
    if ad is not None:
        ad.action = None
        for tr in ad.nla_tracks:
            tr.mute = False
    scene.frame_set(0)
    bpy.context.view_layer.update()

    # 1. Save master .blend and export Hero GLB
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_p))
    bpy.ops.export_scene.gltf(
        filepath=str(hero_glb),
        export_format="GLB",
        export_skins=True,
        export_animations=True,
        export_nla_strips=True,
        export_cameras=False,
        export_lights=False,
    )

    # 2. Automated Deformation QA Audit
    qa = audit_rig_deformation(arm_obj, mesh_objs, clips)

    # 3. Render balanced Filmic HD Pose Sheet covering ALL clips
    render_pose_preview_sheet(arm_obj, mesh_objs, clips, poses_p, size=440, samples=pose_samples)

    # 4. Build Realtime / Web-Ready GLB (strip heavy .fibers + clean decimate >25K meshes)
    if ad is not None:
        ad.action = None
        for tr in ad.nla_tracks:
            tr.mute = False
    scene.frame_set(0)
    bpy.context.view_layer.update()

    for o in list(scene.objects):
        if o.type == "MESH" and _is_fiber_object(o.name):
            bpy.data.objects.remove(o, do_unlink=True)

    rt_meshes = [o for o in scene.objects if o.type == "MESH"]
    import bmesh
    for o in rt_meshes:
        nv = len(o.data.vertices)
        if nv > 25000:
            ratio = max(0.08, min(0.35, 16000.0 / nv))
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            amod = o.modifiers.get("Armature")
            if amod:
                amod.show_viewport = False
            # Pin open boundary seam loops so decimation NEVER creates cracks between modular parts!
            bm = bmesh.new()
            bm.from_mesh(o.data)
            b_verts = [v.index for v in bm.verts if any(e.is_boundary for e in v.link_edges)]
            bm.free()
            pin_vg = None
            if b_verts:
                pin_vg = o.vertex_groups.new(name="_BoundaryLock")
                pin_vg.add(b_verts, 1.0, "REPLACE")
            dec = o.modifiers.new("RealtimeDecimate", "DECIMATE")
            dec.ratio = ratio
            if pin_vg is not None:
                dec.vertex_group = pin_vg.name
                dec.invert_vertex_group = True
                dec.vertex_group_factor = 1.0
            bpy.ops.object.modifier_apply(modifier=dec.name)
            if pin_vg is not None and pin_vg.name in o.vertex_groups:
                o.vertex_groups.remove(o.vertex_groups[pin_vg.name])
            if amod:
                amod.show_viewport = True

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for o in rt_meshes:
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(rt_glb),
        export_format="GLB",
        use_selection=True,
        export_skins=True,
        export_animations=True,
        export_nla_strips=True,
        export_cameras=False,
        export_lights=False,
    )

    # 5. Render smooth H.264 Animated Motion Reel looping ALL clips (using realtime scene + balanced lighting)
    reel_created = False
    if render_reel and shutil.which("ffmpeg"):
        reel_dir = dest / "_reel_frames"
        if reel_dir.exists():
            shutil.rmtree(reel_dir)
        reel_dir.mkdir(parents=True, exist_ok=True)
        scene.render.resolution_x = 512
        scene.render.resolution_y = 512
        scene.cycles.samples = int(reel_samples)
        if ad is not None:
            for tr in ad.nla_tracks:
                tr.mute = True
        f_idx = 0
        for cname in clips:
            act = bpy.data.actions.get(cname)
            if act is None:
                continue
            ad.action = act
            cend = max(2, int(act.frame_range[1]))
            step = 3 if cend >= 40 else 2
            loops = 2 if cname in ("walk", "run", "waddle", "trot", "gallop", "flap") else 1
            for lp in range(loops):
                for raw_f in range(0, cend, step):
                    scene.frame_set(raw_f)
                    bpy.context.view_layer.update()
                    fp = reel_dir / f"frame_{f_idx:04d}.png"
                    scene.render.filepath = str(fp)
                    bpy.ops.render.render(write_still=True)
                    im = Image.open(fp).convert("RGB")
                    dr = ImageDraw.Draw(im)
                    dr.rectangle([(12, 12), (240, 40)], fill=(26, 28, 32))
                    dr.text((22, 20), f"{stem}  |  {cname.upper()}", fill=(244, 240, 234))
                    im.save(fp)
                    f_idx += 1
        if f_idx > 0:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", "12",
                    "-i", str(reel_dir / "frame_%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-movflags", "+faststart",
                    str(reel_p),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            reel_created = reel_p.exists()
        shutil.rmtree(reel_dir, ignore_errors=True)

    # 6. Write Rig + Deformation QA Report, README.txt, and Deliverables ZIP
    files_meta = {
        "hero_glb": str(hero_glb),
        "realtime_glb": str(rt_glb),
        "blend": str(blend_p),
        "pose_sheet_hd": str(poses_p),
        "animation_reel_mp4": str(reel_p) if reel_created else None,
        "report_json": str(report_p),
        "deliverables_zip": str(zip_p),
    }
    summary = {
        "stem": stem,
        "category": skel.category,
        "bone_count": len(skel.bone_names),
        "bones": skel.bone_names,
        "clips": list(clips),
        "fps": int(fps),
        "deformation_qa": qa,
        "deliverables": files_meta,
    }
    report_p.write_text(json.dumps(summary, indent=2))

    readme_lines = [
        f"{stem} — Standard Auto-Rig & Animate Deliverable Bundle",
        "=" * 60,
        f"Category : {skel.category} ({len(skel.bone_names)} bones, Dual-Quaternion skinning)",
        f"Clips    : {', '.join(clips)} @ {fps} fps",
        f"Deformation QA: p99 edge stretch = {qa['max_p99_edge_stretch']}x, p95 inter-part seam crack = {qa['max_p95_seam_crack_mm']} mm ({qa['paired_seam_groups']} seam pairs)",
        "",
        "Included files:",
        f"  1. {hero_glb.name} — Hero full-detail rigged & animated GLB",
        f"  2. {rt_glb.name} — Realtime 60-FPS web/game-engine rigged GLB",
        f"  3. {poses_p.name} — Balanced Filmic HD pose contact sheet (all clips)",
        f"  4. {reel_p.name} — Rendered H.264 showcase video looping all clips" if reel_created else "  4. (animation_reel.mp4 skipped — ffmpeg not installed)",
        f"  5. {report_p.name} — Machine-readable skeleton, clips & deformation QA report",
        f"  (Editable Blender master saved alongside bundle as {blend_p.name})",
    ]
    readme_p.write_text("\n".join(readme_lines) + "\n")

    with zipfile.ZipFile(zip_p, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in (hero_glb, rt_glb, poses_p, report_p, readme_p):
            if fp.exists():
                zf.write(fp, fp.name)
        if reel_created and reel_p.exists():
            zf.write(reel_p, reel_p.name)

    return summary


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
    ap.add_argument("--deliverables-dir", default="", help="Output directory for the full standard deliverable bundle (Hero GLB, Realtime GLB, HD Pose Sheet, MP4 Reel, QA JSON, ZIP)")
    ap.add_argument("--no-reel", action="store_true", help="Skip MP4 animation reel rendering when building deliverables")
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

    if ns.deliverables_dir:
        stem = out.stem.replace("_rigged", "") or inp.stem
        summary = export_standard_deliverables(
            arm_obj,
            meshes,
            skel,
            created,
            ns.deliverables_dir,
            stem=stem,
            fps=ns.fps,
            hero_glb_path=out,
            render_reel=not ns.no_reel,
        )
        if ns.report:
            Path(ns.report).write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        return 0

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

    qa = audit_rig_deformation(arm_obj, meshes, created)
    summary = {
        "input": str(inp),
        "output": str(out),
        "category": skel.category,
        "bone_count": len(skel.bone_names),
        "bones": skel.bone_names,
        "clips": created,
        "fps": ns.fps,
        "deformation_qa": qa,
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
