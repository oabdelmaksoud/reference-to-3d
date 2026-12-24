"""Category-aware 3D Auto-Rig & Procedural Animation Engine for Blender and glTF.

Supports five character/asset archetypes (with automatic category detection):
  - ``humanoid``   : 19-bone game-ready biped skeleton (idle, walk, run, jump, wave)
  - ``biped_ears`` : 22-bone stylized/mascot biped with articulated ears & tail (idle, walk, run, jump, wave)
  - ``quadruped``  : 19-bone four-legged creature skeleton (idle, trot, gallop, jump)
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
import heapq
import json
import math
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import rig_utils
import stiff_parts
import surface_pieces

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


PartBounds = Dict[str, Tuple[Sequence[float], Sequence[float]]]
TORSO_PARTS = ("overall", "torso", "body", "coat", "bodice", "dungaree")
SLEEVE_PARTS = ("sleeve", "arm")
HAND_PARTS = ("mitt", "glove", "hand")
BOOT_PARTS = ("boot", "shoe", "foot", "feet")
HAIR_PARTS = ("hair", "wig")
LEG_PARTS = ("leg", "legging", "thigh", "trouser", "pants", "shorts", "jeans")  # whole words
# The hip joint sits this far down the legs, as a share of their length. Legs that end below
# LEG_TOP_MIN of the figure are leg warmers or patches and say nothing about the hips.
HIP_DEPTH = 0.15
LEG_TOP_MIN = 0.25
# An ear is an animal's if its top is at least this far up the head, or if it is at least this long,
# both in head heights. Human ears end near the brow and are about a third of the head.
ANIMAL_EAR_TOP = 0.70
ANIMAL_EAR_LENGTH = 0.50


def _names_part(name: str, words: Sequence[str]) -> bool:
    """Tell whether a part name contains one of these as a whole word, as in "LeftLeg" or "Ears.001"."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()
    return bool(re.search(rf"(?<![a-z])(left|right)?({'|'.join(words)})s?(?![a-z])", spaced))


def _has_animal_ears(part_names: Sequence[str], part_bounds: Optional[PartBounds]) -> bool:
    """Tell whether a part named "ear" (as a word, so not "Gear") is an animal's ear.

    Without a head part, an ear that ends less than its own length below the top of the figure counts
    as an animal's. Without the bounds of the ears, any ear does.
    """
    ears = [n for n in part_names if _names_part(n, ("ear",))]
    boxes = [part_bounds[n] for n in ears if n in (part_bounds or {})]
    head = _match_bounds(part_bounds or {}, ("head",), exclude=("hat",))
    if not boxes:
        return bool(ears)
    if head is None:
        top = max(float(high[2]) for _, high in part_bounds.values())
        return any(top - float(high[2]) < float(high[2]) - float(low[2]) for low, high in boxes)
    bottom, height = float(head[0][2]), max(float(head[1][2] - head[0][2]), 1e-9)
    return any(
        float(high[2]) >= bottom + ANIMAL_EAR_TOP * height
        or float(high[2]) - float(low[2]) >= ANIMAL_EAR_LENGTH * height
        for low, high in boxes
    )


def _match_bounds(
    part_bounds: PartBounds, keys: Sequence[str], exclude: Sequence[str] = ()
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return the box around all parts whose name contains one of ``keys``."""
    boxes = [box for name, box in part_bounds.items()
             if "fibers" not in name.lower()
             and any(k in name.lower() for k in keys) and not any(k in name.lower() for k in exclude)]
    if not boxes:
        return None
    lows, highs = zip(*boxes)
    return np.min(np.asarray(lows, dtype=np.float64), axis=0), np.max(np.asarray(highs, dtype=np.float64), axis=0)


def _body_x_extent(v: np.ndarray, z_lo: float, z_hi: float) -> Tuple[float, float]:
    """Return the left/right extent inside a normalized Z band, without a staff or strap beside the body."""
    height = max(float(np.ptp(v[:, 2])), 1e-6)
    zn = (v[:, 2] - float(v[:, 2].min())) / height
    x = np.sort(v[(zn >= z_lo) & (zn <= z_hi), 0])
    if len(x) < 12:
        return math.nan, math.nan
    groups = np.split(x, np.flatnonzero(np.diff(x) > 0.02 * height) + 1)
    widths = [float(np.ptp(g)) for g in groups]
    kept = [g for g, w in zip(groups, widths) if w >= 0.35 * max(widths)]
    if len(kept) < len(groups) - 1:  # several thin groups are the corners of a coarse body, not a staff
        return math.nan, math.nan
    low, high = np.percentile(np.concatenate(kept), [3.0, 97.0])
    return float(low), float(high)


def _body_center_x(v: np.ndarray, part_bounds: Optional[PartBounds]) -> float:
    """Return the left-right center of a biped.

    The median over body regions ignores a scarf end, bag or raised arm that sticks out to one side.
    Limbs modeled on one side only say nothing about the center, so they are left out.
    """
    bounds = part_bounds or {}
    core = [b for b in (_match_bounds(bounds, ("head",), ("hat",)), _match_bounds(bounds, TORSO_PARTS)) if b]
    limbs = [b for b in (_match_bounds(bounds, keys) for keys in (SLEEVE_PARTS, HAND_PARTS, BOOT_PARTS)) if b]
    # A one-piece character is often called "Body", but its bounds include the arms.
    tall = 0.9 * float(np.ptp(v[:, 2]))
    core = [(low, high) for low, high in core if high[2] - low[2] < tall]
    centers = [0.5 * float(low[0] + high[0]) for low, high in core]
    if centers:
        middle = float(np.median(centers))
        limbs = [(low, high) for low, high in limbs if low[0] < middle < high[0]]
    centers += [0.5 * float(low[0] + high[0]) for low, high in limbs]
    if len(centers) < 3:
        # Measure the feet and the head from the points instead, where there are enough of them.
        # Without named parts, measure every height: a raised arm shifts only the bands it crosses.
        ends = [(0.0, 0.10), (0.80, 1.0)]
        bands = ends if core else [(0.1 * i, 0.1 * (i + 1)) for i in range(10)]
        slices = [_body_x_extent(v, z_lo, z_hi) for z_lo, z_hi in bands]
        measured = [0.5 * (low + high) for low, high in slices if not math.isnan(low)]
        if len(measured) <= len(bands) // 2:  # too coarse to tell the body from what it holds
            slices = [_slice_x_extent(v, z_lo, z_hi, math.nan) for z_lo, z_hi in ends]
            measured = [0.5 * (low + high) for low, high in slices if not math.isnan(low)]
            if not core:
                measured.append(0.5 * float(v[:, 0].min() + v[:, 0].max()))
        centers += measured
    if not centers:
        centers.append(0.5 * float(v[:, 0].min() + v[:, 0].max()))
    return float(np.median(centers))


def _outer_arm_ends(v: np.ndarray, cx: float, z_lo: float, z_hi: float) -> Tuple[float, float]:
    """Return how far the hands reach sideways and their height, from the outermost points in a height range."""
    band = v[(v[:, 2] > z_lo) & (v[:, 2] < z_hi)]
    if len(band) < 12:
        return 0.28 * float(np.ptp(v[:, 0])), 0.5 * (z_lo + z_hi)
    reach = np.abs(band[:, 0] - cx)
    arm_x = float(np.percentile(reach, 99.0))
    return arm_x, float(np.median(band[reach >= 0.92 * arm_x, 2]))


def detect_category(
    vertices: np.ndarray,
    part_names: Optional[Sequence[str]] = None,
    part_bounds: Optional[PartBounds] = None,
) -> str:
    """Heuristically classify a 3D mesh into humanoid, biped_ears, quadruped, avian, or prop."""
    names_low = " ".join(part_names or ()).lower()
    if any(k in names_low for k in ("wing", "beak", "flipper", "penguin", "bird", "feather")):
        return "avian"
    if any(k in names_low for k in ("bunny", "rabbit", "fox", "mascot")):
        return "biped_ears"
    if _has_animal_ears(part_names or (), part_bounds):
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

    # Tall standing figure: check if upper 18% splits into two lateral peaks (bunny/animal ears).
    # On a figure with a full head of hair, those peaks are the hair and what is pinned in it.
    if hz >= wx * 1.15:
        zn = (v[:, 2] - bmin[2]) / hz
        top_v = v[zn > 0.84]
        top_width = float(np.ptp(top_v[:, 0]))
        widths = [float(high[0]) - float(low[0]) for low, high in
                  ((part_bounds or {}).get(n, (bmin, bmax)) for n in part_names or () if _names_part(n, HAIR_PARTS))]
        has_hair = any(width > 0.5 * top_width for width in widths)  # wider than a tuft or a bow
        if len(top_v) > 20 and not has_hair:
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
    part_bounds: Optional[PartBounds] = None,
) -> SkeletonSpec:
    """Fit a category-appropriate 3D skeleton dynamically to the mesh geometry (Z up, front -Y).

    When *part_bounds* ``{mesh_name: (bmin_xyz, bmax_xyz)}`` is supplied for modular
    characters, key anatomical joints (neck collar, shoulder socket, elbow/wrist cuff,
    boot ankle) are locked directly to exact inter-part boundaries instead of global ratios.
    """
    v = np.asarray(vertices, dtype=np.float64)
    cat = detect_category(v, part_names, part_bounds) if category == "auto" else str(category).lower()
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
        cx = _body_center_x(v, part_bounds)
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
            b_head = _match_bounds(part_bounds, ("head",), exclude=("hat",))
            b_torso = _match_bounds(part_bounds, TORSO_PARTS)
            b_sleeve = _match_bounds(part_bounds, SLEEVE_PARTS)
            b_hand = _match_bounds(part_bounds, HAND_PARTS)
            b_boot = _match_bounds(part_bounds, BOOT_PARTS)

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

            if b_head and b_torso and not (b_sleeve or b_hand) and z_sh > float(b_torso[1][2]):
                # The head of a big-headed figure takes the height where the arms usually are. Compare with
                # the body, not the neck: long hair or a hood also brings the neck down.
                z_sh = z_chest
                arm_x, z_ha = _outer_arm_ends(v, cx, z_hips, z_neck)
                z_ha = min(z_ha, z_sh - 0.05 * hz)
                z_el, z_wr = z_sh + 0.45 * (z_ha - z_sh), z_sh + 0.85 * (z_ha - z_sh)
                sh_x = 0.42 * arm_x
                el_x_l, el_x_r = cx - 0.68 * arm_x, cx + 0.68 * arm_x
                wr_x_l, wr_x_r = cx - 0.90 * arm_x, cx + 0.90 * arm_x
                hand_x_l, hand_x_r = cx - 0.99 * arm_x, cx + 0.99 * arm_x

            b_leg = _match_bounds({n: b for n, b in part_bounds.items() if _names_part(n, LEG_PARTS)}, LEG_PARTS)
            if b_leg is not None and float(b_leg[1][2]) > z0 + LEG_TOP_MIN * hz:
                # Legs swing from their own top. A joint above it drags the crotch and torso along.
                z_joint = float(b_leg[1][2]) - HIP_DEPTH * float(b_leg[1][2] - b_leg[0][2])
                boot_top = float(b_boot[1][2]) if b_boot is not None else z_ankle
                if boot_top + 0.05 * hz < z_joint < z_hips:  # tall boots can hide where the legs start
                    z_hips = z_joint
                    z_spine = 0.5 * (z_hips + z_chest)
                    z_knee = min(z_knee, 0.5 * (z_hips + z_ankle))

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


# Share of a point's distance that lies on the leg side, d_leg / (d_leg + d_arm), over which
# control passes from leg to arm. It starts past the midpoint because thighs are thicker than arms.
ARM_LEG_BLEND = (0.56, 0.72)
# Distance from the midline, in hip-joint offsets, over which points outside the leg pass to the arm.
LEG_OUTER_BLEND = (2.0, 2.8)
# Heights relative to the hips, in skeleton sizes, below which sleeves and legs are looked for as separate
# branches of a larger piece, and the height over which a branch passes to its own limb.
BRANCH_LEVELS = tuple(np.linspace(0.09, -0.06, 11))
BRANCH_BLEND = 0.015
# Half-width of the band around the midline where left and right limbs fade out, in skeleton sizes.
MIDLINE_BLEND = 0.055
# A piece that crosses the midline by up to this share of its width still belongs to one side.
MIDLINE_OVERLAP = 0.10
# On narrow shoulders a sleeve reaches into the midline band. It may, with up to this share of its
# points, but no closer to the midline than this share of the band.
SLEEVE_OVERLAP = 0.25
SLEEVE_CLEARANCE = 0.5
# Such a sleeve surrounds an arm bone, apart from an opening of at most this angle in radians.
SLEEVE_OPENING = 0.5 * math.pi
# It comes near the midline only at the shoulder, while the edge of a jacket half runs down to the waist.
# All but a few of its points are also this close to the arm, in skeleton sizes.
SLEEVE_RADIUS = 0.12
SLEEVE_STRAY = 0.05
# A piece reaching this far below the hips, in skeleton sizes, as one tube around both legs is a skirt.
SKIRT_DROP = 0.04
# Trousers and skirts start at least this far below the shoulders, in skeleton sizes, and have no arms.
# A band up to BELT_HEIGHT tall is a belt and has to move with the body under it.
BELOW_SHOULDER = 0.08
BELT_HEIGHT = 0.12
# How far below the shoulders, in skeleton sizes, a sleeveless top still blends with separate arms.
ARM_SEAM = 0.12
# How far below the hips, in skeleton sizes, legs must still be joined to blend into each other, and the
# height over which that ends below the join.
JOINED_LEGS = (0.06, 0.12)
JOIN_FADE = 0.20
# How quickly a skirt passes from one leg to the other. Cloth in front of a leg mostly follows that leg.
SKIRT_SPLIT = 1.4
# Heights relative to the hips, in skeleton sizes, at which an arm whose hand is fused to the body is
# looked for, and the thickness of each slice.
FUSED_ARM_LEVELS = tuple(np.linspace(-0.12, 0.24, 13))
FUSED_ARM_SLICE = 0.03
# An arm that still has a loose end this long, in skeleton sizes, only touches the body with its elbow.
FREE_ARM_END = 0.02
HAND_END = 0.05
# How close, in skeleton sizes, a patch or panel must be to a surface to move with it.
HOST_REACH = 0.004
# How close, in skeleton sizes, all of a stitch, trim or ruffle edge must be to a skirt to hang with it.
TRIM_REACH = 0.008
# How close a pocket or holster must be to the body to move with it instead of the nearest limb.
BODY_REACH = 0.02


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _is_off_midline(points: np.ndarray, vx: np.ndarray, skel: SkeletonSpec, scale: float) -> bool:
    """Tell whether a piece lies on one side of the body, clear of the band around the midline.

    A puffed sleeve, which surrounds an arm bone, may reach a little into the band.
    """
    if vx.min() <= 0.0 <= vx.max():
        return False
    band, from_midline = MIDLINE_BLEND * scale, np.abs(vx)
    if from_midline.min() > band:
        return True
    if from_midline.min() <= SLEEVE_CLEARANCE * band or np.mean(from_midline <= band) > SLEEVE_OVERLAP:
        return False
    z_shoulder, z_hip = (float(skel.heads[skel.bone_names.index(bone), 2]) for bone in ("upper_arm_L", "hips"))
    if points[from_midline <= band, 2].min() < 0.5 * (z_shoulder + z_hip):
        return False
    arms = [i for i, bone in enumerate(skel.bone_names) if bone.startswith(("upper_arm_", "forearm_"))]
    from_arm = np.sqrt(_point_to_segment_dist2(points, skel.heads[arms], skel.tails[arms]).min(axis=1))
    if np.mean(from_arm > SLEEVE_RADIUS * scale) > SLEEVE_STRAY:
        return False
    return any(surface_pieces.surrounds_bone(points, skel.heads[i], skel.tails[i], SLEEVE_OPENING) for i in arms)


def _leg_distance_share(vx: np.ndarray, d2: np.ndarray, skel: SkeletonSpec) -> np.ndarray:
    """Return d_leg / (d_leg + d_arm) on each point's side: below 0.5 the leg is nearer, above 0.5 the arm is."""
    sides = []
    for side in ("L", "R"):
        arm = [i for i, r in enumerate(skel.regions) if r == f"arm_{side}"]
        leg = [i for i, r in enumerate(skel.regions) if r == f"leg_{side}"]
        d_arm = np.sqrt(d2[:, arm].min(axis=1).astype(np.float64))
        d_leg = np.sqrt(d2[:, leg].min(axis=1).astype(np.float64))
        sides.append(d_leg / np.maximum(d_leg + d_arm, 1e-9))
    return np.where(vx >= 0.0, *sides)


def _arm_share(vx: np.ndarray, nearness: np.ndarray, hold: np.ndarray, skel: SkeletonSpec) -> np.ndarray:
    """Return how far each point follows the arm (1) rather than the leg (0).

    ``hold`` (from :func:`choose_piece_limbs`) overrides the blend by position as it firms up.
    """
    skirt, fused, hold = hold[:, 2], hold[:, 4], hold[:, 0]
    hip_x = abs(float(skel.heads[skel.bone_names.index("thigh_L"), 0] - skel.heads[0, 0]))
    by_position = np.maximum(
        _smoothstep(*ARM_LEG_BLEND, nearness),
        _smoothstep(*LEG_OUTER_BLEND, np.abs(vx) / max(hip_x, 1e-9)),
    )
    return (by_position * (1.0 - np.abs(hold)) * (1.0 - skirt) + np.maximum(hold, 0.0)) * (1.0 - fused)


def _skeleton_scale(skel: SkeletonSpec) -> float:
    return max(float(np.linalg.norm(skel.heads.max(axis=0) - skel.heads.min(axis=0))), 0.1)


def choose_piece_limbs(
    points: np.ndarray, pieces: np.ndarray, skel: SkeletonSpec,
    welded: Optional[np.ndarray] = None, edges: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a row per point: how firmly it is held to one limb, and the side of that limb.

    The first column is 1 for the arm, -1 for the leg and 0 to blend. The second is 1 for left (+X),
    -1 for right and 0 for neither. The third is 1 on a skirt or coat hem around both legs, and the
    fourth is the share (0 to 1) of such a point that follows the left leg. The fifth grows from 0 at
    the shoulder to 1 at the hand along an arm whose hand is fused to the body, which holds it still,
    and is 1 on trousers, skirts and sleeveless tops, which contain no arm. The sixth is 1 where the
    legs are joined well below the hips, and fades away from the join, so that one leg blends into the other across the join.

    A piece off the midline (mitt, cuff, pouch, boot) moves with one limb, because blending from
    leg to arm inside it would tear it. A piece that reaches the midline spans several limbs, but
    below the hips its sleeves and legs are separate branches, and each branch moves with its own limb.
    """
    hold = np.zeros((len(points), 6))
    if skel.category not in ("humanoid", "biped_ears") or not len(points):
        return hold
    scale = _skeleton_scale(skel)
    vx = points[:, 0] - float(skel.heads[0, 0])
    nearness = _leg_distance_share(vx, _point_to_segment_dist2(points, skel.heads, skel.tails), skel)
    spans_limbs = np.zeros(len(points), dtype=bool)
    z_shoulder = float(skel.heads[skel.bone_names.index("upper_arm_L"), 2])
    z_hip = float(skel.heads[skel.bone_names.index("hips"), 2])
    elbow_x = min(abs(float(skel.heads[skel.bone_names.index(bone), 0] - skel.heads[0, 0]))
                  for bone in ("forearm_L", "forearm_R"))
    arm_length = float(np.linalg.norm(
        skel.heads[skel.bone_names.index("hand_L")] - skel.heads[skel.bone_names.index("upper_arm_L")]))
    may_be_trousers: List[np.ndarray] = []
    may_be_tops: List[np.ndarray] = []
    separate_arms: Set[float] = set()
    members = surface_pieces.members_by_piece(pieces)
    for idx in members.values():
        if _is_off_midline(points[idx], vx[idx], skel, scale):
            if np.median(nearness[idx]) > 0.5 and np.linalg.norm(np.ptp(points[idx], axis=0)) > 0.5 * arm_length:
                separate_arms.add(float(np.sign(vx[idx[0]])))
            hold[idx] = (1.0 if np.median(nearness[idx]) > 0.5 else -1.0, np.sign(vx[idx[0]]), 0.0, 0.0, 0.0, 0.0)
        else:
            spans_limbs[idx] = True
            low, high = points[idx, 2].min(), points[idx, 2].max()
            is_tall = high - low > BELT_HEIGHT * scale
            is_narrow = np.abs(vx[idx]).max() < elbow_x
            if high < z_shoulder - BELOW_SHOULDER * scale and low < z_hip and is_tall and is_narrow:
                may_be_trousers.append(idx)
            elif is_narrow and low < z_shoulder - 0.5 * ARM_SEAM * scale:
                may_be_tops.append(idx)
    if welded is None or edges is None:
        return hold

    edges_of = surface_pieces.members_by_piece(pieces[edges[:, 0]])

    def has_side_branches(idx: np.ndarray) -> bool:
        """Look at the piece by itself, so that a thousand strands of hair do not each search the whole figure."""
        own_edges = np.searchsorted(idx, edges[edges_of.get(int(pieces[idx[0]]), np.zeros(0, dtype=np.int64))])
        return _has_side_branches(points[idx], vx[idx], welded[idx], own_edges, scale)

    for idx in may_be_trousers:
        if not has_side_branches(idx):
            hold[idx, 4] = 1.0
    if separate_arms == {1.0, -1.0}:
        # A top without sleeves meets the arms at the shoulders, but lower down they only hang beside it.
        z_free = z_shoulder - ARM_SEAM * scale
        for idx in may_be_tops:
            if not has_side_branches(idx):
                hold[idx, 4] = 1.0 - _smoothstep(z_free, z_free + 0.5 * ARM_SEAM * scale, points[idx, 2])
    all_edges = edges
    joined: List[np.ndarray] = []
    for level in BRANCH_LEVELS:
        top = z_hip + level * scale
        below = spans_limbs & (points[:, 2] < top)
        idx_below = np.flatnonzero(below)
        local = np.zeros(len(points), dtype=np.int64)
        local[idx_below] = np.arange(len(idx_below))
        edges = edges[below[edges].all(axis=1)]  # each level lies inside the one before
        same_place = np.unique(welded[idx_below], return_inverse=True)[1].ravel()
        branches = surface_pieces.connected_pieces(same_place, local[edges])
        for members in surface_pieces.members_by_piece(branches).values():
            idx = idx_below[members]
            left, right = max(vx[idx].max(), 0.0), max(-vx[idx].min(), 0.0)
            if min(left, right) > MIDLINE_OVERLAP * (left + right):
                if level == BRANCH_LEVELS[0]:
                    _hold_skirt(hold, idx, points, vx, welded, all_edges, skel, top, scale)
                    if not hold[idx, 2].any():
                        joined.append(idx)
                continue
            limb = 1.0 if np.median(nearness[idx]) > 0.5 else -1.0
            firmness = 1.0 - _smoothstep(top - BRANCH_BLEND * scale, top, points[idx, 2])
            # Lower down, a slanted hem is cut into one-sided arcs, but it stays one skirt.
            firmer = (firmness > np.abs(hold[idx, 0])) & (hold[idx, 2] == 0.0)
            hold[idx[firmer], 0] = limb * firmness[firmer]
            hold[idx[firmer], 1] = 1.0 if left > right else -1.0
    _blend_joined_legs(hold, joined, points, vx, all_edges, z_hip, scale)
    _hold_fused_arms(hold, points, vx, nearness, welded, all_edges, spans_limbs, skel, scale)
    return hold


def _connected_within(mask: np.ndarray, welded: np.ndarray, edges: np.ndarray) -> List[np.ndarray]:
    """Return the connected pieces of the points in ``mask``, using only edges inside it."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    local = np.zeros(len(mask), dtype=np.int64)
    local[idx] = np.arange(len(idx))
    same_place = np.unique(welded[idx], return_inverse=True)[1].ravel()
    pieces = surface_pieces.connected_pieces(same_place, local[edges[mask[edges].all(axis=1)]])
    return [idx[members] for members in surface_pieces.members_by_piece(pieces).values()]


def _crosses_midline(vx: np.ndarray) -> bool:
    left, right = max(float(vx.max()), 0.0), max(-float(vx.min()), 0.0)
    return min(left, right) > MIDLINE_OVERLAP * (left + right)


def _has_side_branches(
    points: np.ndarray, vx: np.ndarray, welded: np.ndarray, edges: np.ndarray, scale: float,
) -> bool:
    """Tell whether a level slice of one piece shows more than two parts, as arms beside a body do.

    The body of a big-headed figure starts as low as trousers, but trousers only split into two legs.
    """
    z = points[:, 2]
    thickness = FUSED_ARM_SLICE * scale
    for low in np.arange(float(z.min()), float(z.max()), thickness):
        parts = _connected_within((z >= low) & (z < low + thickness), welded, edges)
        sides = [float(np.sign(np.median(vx[part]))) for part in parts if np.ptp(vx[part]) > 0.01 * scale]
        if len(sides) > 2 and 1.0 in sides and -1.0 in sides:
            return True
    return False


def _has_loose_end(
    points: np.ndarray, off_midline: np.ndarray, welded: np.ndarray, edges: np.ndarray,
    may_be_arm: np.ndarray, tube: np.ndarray, loose_length: float, scale: float,
) -> bool:
    """Tell whether an arm joined to the body lower down still ends in a free forearm or hand.

    With the upper arm cut at ``tube``, walk over the surface away from the body. A fused hand leads
    only back up to the cut, while a free one is a second branch that ends by itself.
    """
    cut = np.zeros(len(points), dtype=bool)
    cut[tube] = True
    walk = may_be_arm & ~cut
    beside_cut = np.zeros(len(points), dtype=bool)
    beside_cut[edges[cut[edges].any(axis=1)].ravel()] = True
    arm = np.flatnonzero(walk)
    if not len(arm):
        return False
    local = np.zeros(len(points), dtype=np.int64)
    local[arm] = np.arange(len(arm))
    edges = local[edges[walk[edges].all(axis=1)]]
    # Join points that touch within a small cell. A dense arm becomes a small graph of the same shape.
    cell = np.unique(np.floor(points[arm] / (0.25 * loose_length)).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    same_place = np.unique(welded[arm], return_inverse=True)[1].ravel()
    in_cell = edges[cell[edges[:, 0]] == cell[edges[:, 1]]]
    node = np.unique(surface_pieces.connected_pieces(same_place, in_cell), return_inverse=True)[1].ravel()
    count = np.bincount(node)
    center = np.column_stack([np.bincount(node, points[arm, axis]) / count for axis in range(3)])
    at_cut = np.bincount(node, beside_cut[arm]) > 0
    at_body = np.bincount(node, off_midline[arm] < MIDLINE_BLEND * scale) > 0
    links = np.unique(np.sort(node[edges], axis=1), axis=0)
    links = links[links[:, 0] != links[:, 1]]
    lengths = np.linalg.norm(center[links[:, 0]] - center[links[:, 1]], axis=1)
    neighbours: Dict[int, List[Tuple[int, float]]] = {}
    for a, b, length in zip(links[:, 0].tolist(), links[:, 1].tolist(), lengths.tolist()):
        neighbours.setdefault(a, []).append((b, length))
        neighbours.setdefault(b, []).append((a, length))
    walked = np.full(len(center), np.inf)
    walked[at_body] = 0.0
    queue = [(0.0, place) for place in np.flatnonzero(at_body).tolist()]
    while queue:
        so_far, place = heapq.heappop(queue)
        if so_far > walked[place]:
            continue
        for other, length in neighbours.get(place, ()):
            if so_far + length < walked[other]:
                walked[other] = so_far + length
                heapq.heappush(queue, (so_far + length, other))
    reached = np.isfinite(walked)
    if not reached.any():
        return False
    nodes = np.arange(len(center))
    for level in np.arange(0.0, float(walked[reached].max()) - loose_length, 0.5 * loose_length):
        for branch in _connected_within(reached & (walked > level), nodes, links):
            if not at_cut[branch].any() and walked[branch].max() - level > loose_length:
                return True
    return False


def _hold_fused_arms(
    hold: np.ndarray, points: np.ndarray, vx: np.ndarray, nearness: np.ndarray, welded: np.ndarray,
    edges: np.ndarray, spans_limbs: np.ndarray, skel: SkeletonSpec, scale: float,
) -> None:
    """Fade out the arm in ``hold`` where a hand is fused to the hips or a thigh.

    Such an arm is a separate tube at some height, yet joined to the body both above and below it,
    with no loose end.
    """
    z = points[:, 2]
    z_hip = float(skel.heads[skel.bone_names.index("hips"), 2])
    z_shoulder = float(skel.heads[skel.bone_names.index("upper_arm_L"), 2])
    contact: Dict[float, float] = {}  # side -> lowest height of the tube
    highest_tube: Dict[float, np.ndarray] = {}
    for level in FUSED_ARM_LEVELS:
        low = z_hip + level * scale
        if low >= z_shoulder:
            break
        tubes: Dict[float, np.ndarray] = {}
        for idx in _connected_within(spans_limbs & (z >= low) & (z < low + FUSED_ARM_SLICE * scale), welded, edges):
            side = float(np.sign(np.median(vx[idx])))
            if _crosses_midline(vx[idx]) or np.median(nearness[idx]) <= 0.5:
                continue
            if side not in tubes or np.abs(vx[idx]).max() > np.abs(vx[tubes[side]]).max():
                tubes[side] = idx
        if not tubes:
            continue
        for below in _connected_within(spans_limbs & (z < low + FUSED_ARM_SLICE * scale), welded, edges):
            if not _crosses_midline(vx[below]):
                continue
            for side, tube in tubes.items():
                if np.isin(tube[0], below):
                    contact.setdefault(side, low)
                    highest_tube[side] = tube
    for side, low in contact.items():
        tube = highest_tube[side]
        whole = next(p for p in _connected_within(spans_limbs, welded, edges) if tube[0] in p)
        on_side = whole[vx[whole] * side > 0.0]
        may_be_arm = np.zeros(len(points), dtype=bool)
        may_be_arm[on_side] = (nearness[on_side] > 0.5) & (z[on_side] < z_shoulder)
        # No elbow reaches down to a thigh, so what touches there is a hand and its fingers may stick out.
        loose = HAND_END if low < z_hip - FUSED_ARM_SLICE * scale else FREE_ARM_END
        if _has_loose_end(points, np.abs(vx), welded, edges, may_be_arm, tube, loose * scale, scale):
            continue
        hold[on_side, 4] = 1.0 - _smoothstep(low, z_shoulder, z[on_side])


def _is_pinched(points: np.ndarray, vx: np.ndarray, edges: np.ndarray, height: float) -> bool:
    """Tell whether the surface cut at ``height`` looks like two legs side by side.

    Between legs, touching or not, both the front and the back of the outline fall in toward the
    middle. Cloth around the legs stays wide on at least one side, even if it is open at the front.
    """
    z = points[:, 2]
    a, b = edges[:, 0], edges[:, 1]
    crossing = (z[a] < height) != (z[b] < height)
    a, b = a[crossing], b[crossing]
    if not len(a):
        return False
    t = (height - z[a]) / (z[b] - z[a])
    x, y = vx[a] + t * (vx[b] - vx[a]), points[a, 1] + t * (points[b, 1] - points[a, 1])
    depth, middle, half_width = float(np.ptp(y)), 0.5 * float(y.min() + y.max()), float(np.abs(x).max())
    falls_in = []
    for is_side, outer in ((y < middle, float(y.min())), (y >= middle, float(y.max()))):
        nearest = []
        for place in (0.0, -0.5 * half_width, 0.5 * half_width):
            left, right = is_side & (x <= place), is_side & (x >= place)
            if left.any() and right.any():
                nearest += [y[left][x[left].argmax()], y[right][x[right].argmin()]]
            elif place == 0.0:
                break  # this side does not reach across the midline
        if nearest:
            falls_in.append(max(abs(float(value) - outer) for value in nearest) > 0.2 * depth)
    return bool(falls_in) and all(falls_in)


def _blend_joined_legs(
    hold: np.ndarray, joined: Sequence[np.ndarray], points: np.ndarray, vx: np.ndarray, edges: np.ndarray,
    z_hip: float, scale: float,
) -> None:
    """Mark the ``joined`` pieces in ``hold`` near the heights where a surface joins the left and right leg.

    They share these heights, so a belt moves with the trousers or body under it.
    """
    inside = np.zeros(len(points), dtype=bool)
    for idx in joined:
        inside[idx] = True
    own = edges[inside[edges].all(axis=1)]
    joins = own[(vx[own[:, 0]] < 0.0) != (vx[own[:, 1]] < 0.0)]
    if not len(joins):
        return
    lowest = float(points[joins, 2].min())
    is_deep = float(_smoothstep(*JOINED_LEGS, np.array([(z_hip - lowest) / scale]))[0])
    heights = np.unique(points[joins, 2])
    z = points[inside, 2]
    after = np.searchsorted(heights, z)
    gap = np.minimum(np.abs(z - heights[np.maximum(after - 1, 0)]), np.abs(z - heights[np.minimum(after, len(heights) - 1)]))
    hold[inside, 5] = is_deep * (1.0 - _smoothstep(0.0, JOIN_FADE * scale, gap))


# A skirt is cut at this many heights to find where legs come out below its hem. The legs are at most this
# share of the cloth's width times depth.
HEM_SAMPLES = 24
HEM_NARROWING = 0.6
# The legs under a hem stay within this many leg radii of their bones. The change from leg to cloth is
# spread along the surface over about this distance, in skeleton sizes, whatever the mesh density: each
# averaging step spreads it by one edge, and the spread grows with the square root of the steps.
HEM_LEG_REACH = 1.5
# A hem with bare legs below it lies at least this share of the thigh below the hips.
HEM_THIGH_SHARE = 0.4
HEM_BLEND = 0.05
HEM_BLEND_MAX_STEPS = 300


def _hold_skirt(
    hold: np.ndarray, idx: np.ndarray, points: np.ndarray, vx: np.ndarray, welded: np.ndarray, edges: np.ndarray,
    skel: SkeletonSpec, top: float, scale: float,
) -> None:
    """Mark the points ``idx`` in ``hold`` if they are a skirt around both legs, or a tail between them."""
    z_hip = float(skel.heads[skel.bone_names.index("hips"), 2])
    bottom = float(points[idx, 2].min())
    if bottom > z_hip - SKIRT_DROP * scale:
        return
    leg_x = abs(float(skel.heads[skel.bone_names.index("thigh_L"), 0] - skel.heads[0, 0]))
    left, right = float(vx[idx].max()), -float(vx[idx].min())
    if max(left, right) < leg_x and float(np.ptp(points[idx, 2])) > 2.0 * (left + right):
        left_share = np.full(len(idx), 0.5)  # a tail follows both thighs alike, so it stays whole
        hem, leg_height = bottom, bottom
    elif min(left, right) < leg_x:
        return
    else:
        inside = np.zeros(len(points), dtype=bool)
        inside[idx] = True
        own_edges = edges[inside[edges].all(axis=1)]
        hem, leg_height = _find_hem(points, vx, own_edges, bottom, min(top, z_hip))
        if hem > z_hip - SKIRT_DROP * scale:
            return
        z_knee = float(skel.heads[skel.bone_names.index("shin_L"), 2])
        if hem > bottom and hem > z_hip - HEM_THIGH_SHARE * (z_hip - z_knee):
            return  # a belly over thin legs ends at the hips, a skirt part of the way down the thighs
        left_share = 0.5 + 0.5 * np.clip(SKIRT_SPLIT * vx[idx] / max(left, right), -1.0, 1.0)
    is_cloth = 1.0
    if hem > bottom:
        is_cloth = _cloth_around_legs(idx, points, welded, edges, skel, hem, leg_height, scale)
    hold[idx, 2] = (1.0 - _smoothstep(top - 3.0 * BRANCH_BLEND * scale, top, points[idx, 2])) * is_cloth
    hold[idx, 3] = left_share


def _cloth_around_legs(
    idx: np.ndarray, points: np.ndarray, welded: np.ndarray, edges: np.ndarray, skel: SkeletonSpec,
    hem: float, leg_height: float, scale: float,
) -> np.ndarray:
    """Return 1 for the points ``idx`` on a skirt and 0 on the bare legs that come out below its ``hem``.

    The legs are what is connected to their cut at ``leg_height`` while staying close to a leg bone: they
    end a little above the hem, inside the skirt. A ruffle or scalloped edge hangs clear of them. The
    change from leg to cloth is spread over the hidden underside of the skirt. A hand that has grown
    into the skirt stays on it, as one grown into the hips stays on the hips.
    """
    z = points[idx, 2]
    inside = np.zeros(len(points), dtype=bool)
    inside[idx] = True
    own = edges[inside[edges].all(axis=1)]
    on_legs = np.zeros(len(points), dtype=bool)

    def from_bones(places: np.ndarray, bones: Sequence[int]) -> np.ndarray:
        return np.sqrt(_point_to_segment_dist2(places, skel.heads[bones], skel.tails[bones]).min(axis=1))

    def mark_limb(seeds: np.ndarray, bones: Sequence[int], radius: float, allowed: np.ndarray) -> None:
        """Mark what is connected to ``seeds`` while staying within the limb's reach of its bones."""
        close = np.zeros(len(points), dtype=bool)
        close[idx[seeds | ((from_bones(points[idx], bones) < HEM_LEG_REACH * radius) & allowed)]] = True
        started = np.zeros(len(points), dtype=bool)
        started[idx[seeds]] = True
        for part in _connected_within(close, welded, edges):
            if started[part].any():
                on_legs[part] = True

    legs = [i for i, region in enumerate(skel.regions) if region.startswith("leg_")]
    a, b = own[:, 0], own[:, 1]
    crossing = (points[a, 2] < leg_height) != (points[b, 2] < leg_height)
    a, b = a[crossing], b[crossing]
    if len(a):
        t = ((leg_height - points[a, 2]) / (points[b, 2] - points[a, 2]))[:, None]
        radius = float(np.percentile(from_bones(points[a] + t * (points[b] - points[a]), legs), 95))
        mark_limb(z <= leg_height, legs, radius, z < hem + 2.0 * (hem - leg_height))
    else:  # too coarse to measure: all that is left below the hem is leg
        on_legs[idx[z < hem]] = True

    local = np.full(len(points), -1, dtype=np.int64)
    local[idx] = np.unique(welded[idx], return_inverse=True)[1].ravel()
    links = local[own]
    count = int(local.max()) + 1
    is_cloth = np.zeros(count)
    is_cloth[local[idx]] = 1.0 - on_legs[idx]
    if not len(links):
        return is_cloth[local[idx]]
    edge_length = float(np.median(np.linalg.norm(points[own[:, 0]] - points[own[:, 1]], axis=1)))
    steps = int(np.clip(np.ceil((HEM_BLEND * scale / max(edge_length, 1e-9)) ** 2), 1, HEM_BLEND_MAX_STEPS))
    neighbours = 1.0 + np.bincount(links.ravel(), minlength=count)
    for _ in range(steps):
        total = is_cloth + np.bincount(links[:, 0], weights=is_cloth[links[:, 1]], minlength=count)
        total += np.bincount(links[:, 1], weights=is_cloth[links[:, 0]], minlength=count)
        is_cloth = total / neighbours
    return is_cloth[local[idx]]


def _cut_size(points: np.ndarray, vx: np.ndarray, edges: np.ndarray, height: float) -> float:
    """Return the width times the depth of the surface cut at ``height``."""
    z = points[:, 2]
    a, b = edges[:, 0], edges[:, 1]
    crossing = (z[a] < height) != (z[b] < height)
    if not crossing.any():
        return 0.0
    return float(np.ptp(vx[a[crossing]]) * np.ptp(points[a[crossing], 1]))


def _find_hem(
    points: np.ndarray, vx: np.ndarray, edges: np.ndarray, bottom: float, top: float
) -> Tuple[float, float]:
    """Return the height where a skirt ends, and a height below it where only legs are left.

    Both are ``bottom`` for a skirt alone. Where bare legs come out below a hem, the hem is the lowest cut
    that is still one outline.

    Legs are looked for below the hips only. Cloth is much wider than the legs under it, while thighs
    that merge into one trunk are as wide as the legs they split into: that trunk is no skirt, so
    ``top`` is returned for it.
    """
    heights = np.linspace(top, bottom, HEM_SAMPLES + 2)[1:-1]
    if _is_pinched(points, vx, edges, float(heights[0])):
        return top, top
    for i in range(1, len(heights)):
        if _is_pinched(points, vx, edges, float(heights[i])):
            # A wavy or ruffled hem is cut first, so the legs are measured a little further down.
            sizes = [_cut_size(points, vx, edges, float(h)) for h in heights[i:i + 3]]
            if min(sizes) >= HEM_NARROWING * _cut_size(points, vx, edges, float(heights[i - 1])):
                return top, top
            return float(heights[i - 1]), float(heights[i + int(np.argmin(sizes))])
    return bottom, bottom


def compute_capsule_skin_weights(
    vertices: np.ndarray,
    skel: SkeletonSpec,
    *,
    falloff_power: float = 3.2,
    max_influences: int = 4,
    part_hint: Optional[str] = None,
    hold: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute seam-continuous, bleed-free anatomical skin weights ``(V, B)`` in pure NumPy.

    For articulated characters (``humanoid``, ``biped_ears``, ``quadruped``), weights are
    evaluated from a **single globally continuous 3D spatial field** ``W(x, y, z)`` using
    anatomical per-bone radii and smooth spatial gates—never discontinuous per-object masks
    across touching seams. Two adjacent modular meshes meeting at the same 3D coordinate
    are mathematically guaranteed to receive identical weights (zero cracking or tearing
    across forehead, chin/collar, apron/waist, wrist, or boot seams in any pose).
    Two exceptions are decided per part instead: hanging accessories, and points that
    ``hold`` (from :func:`choose_piece_limbs`) ties to the arm or leg their surface belongs to.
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
    # A held piece keeps the limb on its own side right up to x=cx, and in any sliver that crosses it.
    mid_blend = MIDLINE_BLEND * scale
    if hold is None:
        hold = np.zeros((n_v, 6))
    held = np.abs(hold[:, 0])
    for bi, reg in enumerate(skel.regions):
        sgn = 1.0 if reg.endswith("_L") or reg in ("leg_FL", "leg_BL") else -1.0
        if sgn > 0.0 or reg.endswith("_R") or reg in ("leg_FR", "leg_BR"):
            by_position = _smoothstep(0.0, mid_blend, sgn * vx)
            if reg.startswith("leg_"):
                by_position = np.maximum(by_position, hold[:, 5])
            raw[:, bi] *= (by_position * (1.0 - held) + held * (hold[:, 1] == sgn)).astype(np.float32)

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
        if "hips" in bmap:
            z_hip = float(skel.heads[bmap["hips"], 2])
            g_leg_z = 1.0 - _smoothstep(z_hip - 0.02 * scale, z_hip + 0.09 * scale, vz)
            for bi, reg in enumerate(skel.regions):
                if reg.startswith("leg_"):
                    raw[:, bi] *= g_leg_z.astype(np.float32)

        # 4. Head bones smoothly gated above upper chest so chest/bib stays grounded
        if "neck" in bmap and "chest" in bmap:
            g_head_z = _smoothstep(z_neck_j - 0.065 * scale, z_neck_j + 0.025 * scale, vz)
            for bname in ("neck", "head"):
                if bname in bmap:
                    raw[:, bmap[bname]] *= g_head_z.astype(np.float32)

        # 5. Each point follows its nearer limb, never both, so thighs ignore resting hands and mitts
        #    ignore legs. Blending two normalized weight sets keeps the hand-over smooth.
        #    Below the knee legs keep their weight, so wide boots stay with the leg.
        nearness = _leg_distance_share(vx, d2, skel)
        leg_kept = 1.0 - g_above_boot
        share = _arm_share(vx, nearness, hold, skel)
        leg_kept = leg_kept * (1.0 - np.maximum(hold[:, 0], 0.0))
        is_arm = np.array([reg.startswith("arm_") for reg in skel.regions])
        is_leg = np.array([reg.startswith("leg_") for reg in skel.regions])
        leg_side = raw.astype(np.float64) * ~is_arm
        if hold[:, 2].any():
            # A skirt hangs from the hips and thighs. Knees bend inside it, and a wide blend between
            # the thighs keeps the cloth in the middle from tearing when the legs part.
            leg_side /= np.maximum(leg_side.sum(axis=1, keepdims=True), 1e-30)
            on_legs = 1.0 - _smoothstep(z_hip - 0.02 * scale, z_hip + 0.09 * scale, vz)
            cloth = np.zeros_like(leg_side)
            cloth[:, bmap["hips"]] = 1.0 - on_legs
            cloth[:, bmap["thigh_L"]] = on_legs * hold[:, 3]
            cloth[:, bmap["thigh_R"]] = on_legs * (1.0 - hold[:, 3])
            leg_side = leg_side * (1.0 - hold[:, 2:3]) + cloth * hold[:, 2:3]
        arm_side = raw * np.where(is_leg[None, :], leg_kept[:, None], 1.0)
        # A mitt or cuff beside the hips belongs to the arm, so the hips and lower spine do not pull it.
        # The small rest keeps a bone for points that no arm bone reaches.
        for bone in ("hips", "spine"):
            arm_side[:, bmap[bone]] *= np.maximum(1.0 - np.maximum(hold[:, 0], 0.0), 1e-6)
        leg_side /= np.maximum(leg_side.sum(axis=1, keepdims=True), 1e-30)
        arm_side /= np.maximum(arm_side.sum(axis=1, keepdims=True), 1e-30)
        raw = ((1.0 - share[:, None]) * leg_side + share[:, None] * arm_side).astype(np.float32)

        # 6. Independent hanging accessories & trailing props (satchels, bags, straps, buttons,
        #    hair braids, hair bows): isolate strictly to their anchor region (torso or head)
        #    so swinging arms/legs NEVER grab or warp a nearby bag or braid! Structural body
        #    and garment parts remain on the unified continuous field W(x, y, z) above.
        if part_hint:
            hl = part_hint.lower()
            torso_acc_keys, head_acc_keys = TORSO_ACCESSORY_KEYS, HEAD_ACCESSORY_KEYS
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


def compute_heat_diffusion_skin_weights(
    vertices: np.ndarray,
    faces: np.ndarray,
    skel: SkeletonSpec,
    *,
    weld_eps: float = 1e-4,
    diffusion_scale: float = 1.0,
    seed_strength: float = 6.0,
    max_influences: int = 4,
    part_hint: str = "",
    falloff_power: float = 3.2,
    hold: Optional[np.ndarray] = None,
    places: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute topology-aware surface Laplacian heat-diffusion skinning weights (N, B).

    Welds UV-split duplicate vertices into unique 3D spatial nodes so UV seams
    never block diffusion, builds a symmetric edge-weighted surface graph
    Laplacian ``L = D - W`` across connected mesh topology only, and solves the
    screened heat equilibrium system ``(L + diag(c)) U = diag(c) P`` for all
    bones simultaneously.

    Because diffusion travels strictly along connected mesh edges, bone heat
    never jumps across empty air between disconnected or non-adjacent surfaces
    (e.g., an arm hanging beside a coat skirt or satchel). Uses
    ``scipy.sparse.linalg.spsolve`` when SciPy is installed and falls back to a
    deterministic pure-NumPy Jacobi/CG solver otherwise.
    ``places`` are the points at which the bone prior is taken, by default the vertices.
    """
    pts = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    n_v = len(pts)
    n_b = len(skel.bone_names)
    if n_v == 0:
        return np.zeros((0, n_b), dtype=np.float32)

    prior = compute_capsule_skin_weights(
        pts if places is None else places, skel, falloff_power=falloff_power, max_influences=n_b, part_hint=part_hint,
        hold=hold,
    ).astype(np.float64)
    if len(f) == 0:
        return rig_utils.normalize_skin_weights(
            prior.astype(np.float32), max_influences=max_influences, min_weight=1e-4, soft_top_k=True
        )

    # 1. Weld UV-split vertices sharing the same 3D coordinates (tolerance weld_eps)
    if weld_eps > 0.0:
        q = np.round(pts / float(weld_eps)).astype(np.int64)
        _, unique_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        n_u = len(unique_idx)
        u_pts = pts[unique_idx]
        u_prior = np.zeros((n_u, n_b), dtype=np.float64)
        u_cnt = np.bincount(inv, minlength=n_u).astype(np.float64)
        for bi in range(n_b):
            np.add.at(u_prior[:, bi], inv, prior[:, bi])
        u_prior /= np.maximum(u_cnt[:, None], 1.0)
        wf = inv[f]
    else:
        n_u = n_v
        inv = np.arange(n_v, dtype=np.int32)
        u_pts = pts
        u_prior = prior
        wf = f

    # 2. Build undirected connected-surface edges with inverse-length Gaussian weights
    e01 = wf[:, [0, 1]]
    e12 = wf[:, [1, 2]]
    e20 = wf[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    lo = np.minimum(edges[:, 0], edges[:, 1])
    hi = np.maximum(edges[:, 0], edges[:, 1])
    valid_e = lo != hi
    lo, hi = lo[valid_e], hi[valid_e]
    if len(lo) == 0:
        return rig_utils.normalize_skin_weights(
            prior.astype(np.float32), max_influences=max_influences, min_weight=1e-4, soft_top_k=True
        )
    pairs = np.unique(np.stack([lo, hi], axis=1), axis=0)
    ia, ib = pairs[:, 0], pairs[:, 1]
    elens = np.linalg.norm(u_pts[ib] - u_pts[ia], axis=1)
    mean_e = max(float(np.median(elens)), 1e-5)
    ew = float(max(diffusion_scale, 1e-3)) / np.maximum(elens / mean_e, 0.25)

    # 3. Confidence weights c_i: strongest where vertex lies closest to its nearest bone segment
    d2 = _point_to_segment_dist2(u_pts, skel.heads, skel.tails)
    scale = max(float(np.linalg.norm(skel.heads.max(axis=0) - skel.heads.min(axis=0))), 0.1)
    d_min = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    # High confidence on vertices near bone cores; smooth decay farther out so heat diffuses cleanly
    sigma_c = 0.085 * scale
    conf = np.exp(-0.5 * (d_min / max(sigma_c, 1e-5)) ** 2)
    # Ensure every connected component has non-zero anchoring even if far from skeleton
    c_diag = float(max(seed_strength, 1e-3)) * (0.04 + 0.96 * conf)

    # 4. Solve (L + diag(c_diag)) U = diag(c_diag) * u_prior
    deg = np.zeros(n_u, dtype=np.float64)
    np.add.at(deg, ia, ew)
    np.add.at(deg, ib, ew)
    rhs = c_diag[:, None] * u_prior

    u_sol: Optional[np.ndarray] = None
    try:
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        rows = np.concatenate([ia, ib, np.arange(n_u, dtype=np.int64)])
        cols = np.concatenate([ib, ia, np.arange(n_u, dtype=np.int64)])
        vals = np.concatenate([-ew, -ew, deg + c_diag])
        mat = sp.csc_matrix((vals, (rows, cols)), shape=(n_u, n_u))
        u_sol = np.asarray(spla.spsolve(mat, rhs), dtype=np.float64)
        if u_sol.ndim == 1:
            u_sol = u_sol[:, None]
    except Exception:
        # Pure-NumPy diagonally preconditioned Conjugate Gradient fallback (SPD matrix)
        diag_a = deg + c_diag
        inv_diag = 1.0 / np.maximum(diag_a, 1e-12)

        def _matvec(X: np.ndarray) -> np.ndarray:
            Y = diag_a[:, None] * X
            np.add.at(Y, ia, -ew[:, None] * X[ib])
            np.add.at(Y, ib, -ew[:, None] * X[ia])
            return Y

        X = u_prior.copy()
        R = rhs - _matvec(X)
        Z = inv_diag[:, None] * R
        P = Z.copy()
        rz_old = np.sum(R * Z, axis=0)
        for _ in range(120):
            if float(np.max(np.abs(R))) < 1e-6:
                break
            AP = _matvec(P)
            denom = np.maximum(np.sum(P * AP, axis=0), 1e-18)
            alpha = rz_old / denom
            X = X + P * alpha[None, :]
            R = R - AP * alpha[None, :]
            Z = inv_diag[:, None] * R
            rz_new = np.sum(R * Z, axis=0)
            beta = rz_new / np.maximum(rz_old, 1e-18)
            P = Z + P * beta[None, :]
            rz_old = rz_new
        u_sol = X

    u_sol = np.maximum(u_sol, 0.0)
    full = u_sol[inv].astype(np.float32)
    return rig_utils.normalize_skin_weights(
        full, max_influences=max_influences, min_weight=1e-4, soft_top_k=True
    )


def solve_two_bone_ik(
    hip: Sequence[float],
    knee: Sequence[float],
    ankle: Sequence[float],
    target_ankle: Sequence[float],
) -> Tuple[float, float]:
    """Analytical 2-bone sagittal-plane (Y-Z) leg IK returning ``(thigh_pitch_deg, shin_pitch_deg)``.

    Uses the law of cosines on rest upper-leg length ``L1`` and lower-leg length
    ``L2`` to compute exact forward-pitch deltas (in degrees, matching canonical
    local ``+X`` forward-pitch convention where negative shin pitch bends the
    knee backward).
    """
    h = np.asarray(hip, dtype=np.float64)
    k = np.asarray(knee, dtype=np.float64)
    a = np.asarray(ankle, dtype=np.float64)
    t = np.asarray(target_ankle, dtype=np.float64)

    l1 = max(float(np.linalg.norm(k - h)), 1e-5)
    l2 = max(float(np.linalg.norm(a - k)), 1e-5)
    rel = t - h
    # Sagittal Y-Z projection (-Y is forward, -Z is downward)
    fwd = -float(rel[1])
    down = -float(rel[2])
    dist = math.hypot(fwd, down)
    dist = max(abs(l1 - l2) + 1e-4, min(l1 + l2 - 1e-4, dist))

    # Interior knee angle via law of cosines
    cos_knee = max(-1.0, min(1.0, (l1 * l1 + l2 * l2 - dist * dist) / (2.0 * l1 * l2)))
    knee_bend = math.pi - math.acos(cos_knee)  # >= 0, bends knee backward (-X)

    cos_hip_off = max(-1.0, min(1.0, (l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)))
    hip_off = math.acos(cos_hip_off)
    aim_angle = math.atan2(fwd, max(down, 1e-6))
    thigh_pitch = aim_angle + hip_off
    shin_pitch = -knee_bend
    return math.degrees(thigh_pitch), math.degrees(shin_pitch)


def _rot_xyz(deg: Sequence[float]) -> np.ndarray:
    """Return the matrix for Blender XYZ Euler angles in degrees (X is applied first)."""
    (cx, cy, cz), (sx, sy, sz) = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


# Bones whose clip rotations are written in character axes: X = pitch forward,
# Y = roll about the front/back axis, Z = yaw about vertical. All other bones
# use bone-local angles (local +X swings the bone tip forward).
_UPRIGHT_CHARACTER_BONES = frozenset({
    "root", "body", "hips", "spine", "chest", "neck", "head", "ear_L", "ear_R", "tail",
    "wing_upper_L", "wing_upper_R", "wing_tip_L", "wing_tip_R",
})


def uses_character_axes(category: str, bone_name: str) -> bool:
    """Return True if this bone's clip rotations are written in character axes."""
    # Quadruped spines lie along Y, so their clips were written for bone-local axes.
    return category != "quadruped" and bone_name in _UPRIGHT_CHARACTER_BONES


def bone_rest_frame(head: Sequence[float], tail: Sequence[float]) -> np.ndarray:
    """Return the 3x3 rest matrix (columns = local X, Y, Z) that the rig builder gives a bone."""
    y = np.asarray(tail, dtype=np.float64) - np.asarray(head, dtype=np.float64)
    length = float(np.linalg.norm(y))
    y = y / length if length >= 1e-4 else np.array([0.0, 0.0, 1.0])
    front = np.array([0.0, -1.0, 0.0])
    toward = front if abs(float(y @ front)) < 0.95 else np.array([0.0, 0.0, 1.0])
    z = toward - y * float(toward @ y)
    z /= np.linalg.norm(z)
    return np.column_stack([np.cross(y, z), y, z])


def character_axis_map(frame: np.ndarray) -> Tuple[str, Tuple[int, ...], Tuple[float, ...]]:
    """Match character X/Y/Z to the nearest bone axes.

    Returns the Blender rotation order plus, for each character axis, the bone
    axis index and sign. Remapping angles (rather than converting matrices)
    keeps full turns such as 0 to 360 degrees intact.
    """
    m = np.asarray(frame, dtype=np.float64)
    y_world = int(np.argmax(np.abs(m[:, 1])))
    z_score = np.abs(m[:, 2])
    z_score[y_world] = -1.0
    z_world = int(np.argmax(z_score))
    snapped = np.zeros((3, 3))
    snapped[y_world, 1] = math.copysign(1.0, m[y_world, 1])
    snapped[z_world, 2] = math.copysign(1.0, m[z_world, 2])
    snapped[:, 0] = np.cross(snapped[:, 1], snapped[:, 2])
    axes = tuple(int(np.argmax(np.abs(snapped[i]))) for i in range(3))
    signs = tuple(float(snapped[i, axes[i]]) for i in range(3))
    return "".join("XYZ"[a] for a in axes), axes, signs


def to_bone_euler(
    rot: Sequence[float], axes: Sequence[int], signs: Sequence[float]
) -> Tuple[float, float, float]:
    """Move character-axis angles onto the bone axes found by :func:`character_axis_map`."""
    out = [0.0, 0.0, 0.0]
    for angle, axis, sign in zip(rot, axes, signs):
        out[axis] = float(angle) * sign
    return out[0], out[1], out[2]


def apply_foot_grounding_ik(
    skel: SkeletonSpec,
    keyframes: Dict[str, List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]],
    frame_end: int,
    *,
    floor_z: Optional[float] = None,
) -> Dict[str, List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]]:
    """Ground biped feet cleanly to ``floor_z`` using forward kinematics + 2-bone leg IK.

    Evaluates left/right leg chains at every keyframe; whenever a posed foot
    dips below ``floor_z``, lifts ``hips`` or applies analytical 2-bone knee
    flexion so stance feet remain planted at ``Z >= floor_z`` with zero floor
    penetration.
    """
    if skel.category not in ("humanoid", "biped_ears"):
        return keyframes
    bmap = {b: i for i, b in enumerate(skel.bone_names)}
    req = ("hips", "thigh_L", "shin_L", "foot_L", "thigh_R", "shin_R", "foot_R")
    if any(r not in bmap for r in req):
        return keyframes

    rest_foot_z = min(
        float(skel.heads[bmap["foot_L"], 2]),
        float(skel.tails[bmap["foot_L"], 2]),
        float(skel.heads[bmap["foot_R"], 2]),
        float(skel.tails[bmap["foot_R"], 2]),
    )
    fz = rest_foot_z if floor_z is None else float(floor_z)

    out: Dict[str, List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]] = {
        k: list(v) for k, v in keyframes.items()
    }
    frames = sorted({fr for keys in out.values() for fr, _, _ in keys})
    if not frames:
        return out

    def _get(bname: str, fr: int) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        for f_i, loc, rot in out.get(bname, ()):
            if f_i == fr:
                return loc, rot
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    def _set(bname: str, fr: int, loc: Tuple[float, float, float], rot: Tuple[float, float, float]) -> None:
        lst = out.setdefault(bname, [])
        for idx, (f_i, _, _) in enumerate(lst):
            if f_i == fr:
                lst[idx] = (fr, loc, rot)
                return
        lst.append((fr, loc, rot))
        lst.sort(key=lambda item: item[0])

    rest_frames = {b: bone_rest_frame(skel.heads[bmap[b]], skel.tails[bmap[b]]) for b in req}

    def _eval_foot_z(
        side: str, hip_dz: float, h_rot: Sequence[float], th_rot: Sequence[float], sh_rot: Sequence[float],
        ft_rot: Sequence[float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Forward kinematics matching the baked rig: hips in character axes, legs bone-local."""
        chain = [f"thigh_{side}", f"shin_{side}", f"foot_{side}"]
        parent_head = skel.heads[bmap["hips"]]
        pos = parent_head + np.array([0.0, 0.0, hip_dz])
        turn = _rot_xyz(h_rot)
        for bname, rot in zip(chain, (th_rot, sh_rot, ft_rot)):
            head = skel.heads[bmap[bname]]
            pos = pos + turn @ (head - parent_head)
            frame = rest_frames[bname]
            turn = turn @ frame @ _rot_xyz(rot) @ frame.T
            parent_head = head
        return pos, pos + turn @ (skel.tails[bmap[chain[-1]]] - parent_head)

    for fr in frames:
        h_loc, h_rot = _get("hips", fr)
        thL_loc, thL_rot = _get("thigh_L", fr)
        shL_loc, shL_rot = _get("shin_L", fr)
        thR_loc, thR_rot = _get("thigh_R", fr)
        shR_loc, shR_rot = _get("shin_R", fr)
        ftL_rot = _get("foot_L", fr)[1]
        ftR_rot = _get("foot_R", fr)[1]

        fLh, fLt = _eval_foot_z("L", h_loc[2], h_rot, thL_rot, shL_rot, ftL_rot)
        fRh, fRt = _eval_foot_z("R", h_loc[2], h_rot, thR_rot, shR_rot, ftR_rot)
        min_z = min(float(fLh[2]), float(fLt[2]), float(fRh[2]), float(fRt[2]))

        if min_z < fz - 1e-4:
            lift = (fz - min_z)
            new_h_loc = (h_loc[0], h_loc[1], h_loc[2] + lift)
            _set("hips", fr, new_h_loc, h_rot)
            # If one leg was raised and the other still dips slightly after torso pitch, refine via 2-bone IK
            for side, (th_loc, th_rot), (sh_loc, sh_rot), ft_rot in (
                ("L", (thL_loc, thL_rot), (shL_loc, shL_rot), ftL_rot),
                ("R", (thR_loc, thR_rot), (shR_loc, shR_rot), ftR_rot),
            ):
                fh, ft = _eval_foot_z(side, new_h_loc[2], h_rot, th_rot, sh_rot, ft_rot)
                low_pt = fh if fh[2] <= ft[2] else ft
                if low_pt[2] < fz - 1e-4:
                    tgt = fh.copy()
                    tgt[2] += (fz - low_pt[2])
                    hip_w = skel.heads[bmap[f"thigh_{side}"]] + np.array([0.0, 0.0, new_h_loc[2]])
                    knee_w = skel.heads[bmap[f"shin_{side}"]] + np.array([0.0, 0.0, new_h_loc[2]])
                    ank_w = skel.heads[bmap[f"foot_{side}"]] + np.array([0.0, 0.0, new_h_loc[2]])
                    ik_th, ik_sh = solve_two_bone_ik(hip_w, knee_w, ank_w, tgt)
                    _set(f"thigh_{side}", fr, th_loc, (ik_th - h_rot[0], th_rot[1], th_rot[2]))
                    _set(f"shin_{side}", fr, sh_loc, (ik_sh, sh_rot[1], sh_rot[2]))

    return out


def simulate_damped_spring_chain(
    driver_signal: Sequence[float],
    *,
    fps: float = 24.0,
    natural_freq_hz: float = 2.4,
    damping_ratio: float = 0.42,
    coupling: float = 0.45,
    periodic: bool = True,
) -> np.ndarray:
    """Simulate a 2nd-order damped harmonic secondary-motion chain from a parent acceleration signal.

    Integrates ``theta'' + 2*zeta*w*theta' + w^2*theta = -coupling * driver''(t)``
    with semi-implicit Euler across 3 warm-up cycles when ``periodic=True`` so
    looping clips wrap seamlessly with physical lag, overshoot, and settle.
    """
    sig = np.asarray(driver_signal, dtype=np.float64)
    n = len(sig)
    if n < 3:
        return np.zeros(n, dtype=np.float64)
    dt = 1.0 / max(float(fps), 1.0)
    w = 2.0 * math.pi * max(float(natural_freq_hz), 0.1)
    zeta = max(0.05, float(damping_ratio))

    if periodic:
        acc = (np.roll(sig, -1) - 2.0 * sig + np.roll(sig, 1)) / (dt * dt)
    else:
        acc = np.zeros_like(sig)
        acc[1:-1] = (sig[2:] - 2.0 * sig[1:-1] + sig[:-2]) / (dt * dt)

    cycles = 3 if periodic else 1
    theta = 0.0
    vel = 0.0
    out = np.zeros(n, dtype=np.float64)
    substeps = 4
    h = dt / substeps
    for cyc in range(cycles):
        for i in range(n):
            a_drv = float(acc[i])
            for _ in range(substeps):
                a_spring = -float(coupling) * a_drv - 2.0 * zeta * w * vel - (w * w) * theta
                vel += a_spring * h
                theta += vel * h
            if cyc == cycles - 1:
                out[i] = theta
    return out


def add_secondary_spring_motion(
    keyframes: Dict[str, List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]],
    frame_end: int,
    category: str,
    *,
    fps: int = 24,
) -> Dict[str, List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]]:
    """Overlay damped-spring secondary bounce/lag onto trailing bones (ears, tail)."""
    out: Dict[str, List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]] = {
        k: list(v) for k, v in keyframes.items()
    }
    if frame_end < 4 or "hips" not in out:
        return out
    hip_keys = sorted(out["hips"], key=lambda x: x[0])
    if len(hip_keys) < 3:
        return out

    kf_frames = np.array([k[0] for k in hip_keys], dtype=np.float64)
    kf_dz = np.array([k[1][2] for k in hip_keys], dtype=np.float64)
    kf_yaw = np.array([k[2][2] for k in hip_keys], dtype=np.float64)
    dense_f = np.arange(0, frame_end, dtype=np.float64)
    dz_dense = np.interp(dense_f, kf_frames, kf_dz)
    yaw_dense = np.interp(dense_f, kf_frames, kf_yaw)

    spring_pitch = np.clip(
        simulate_damped_spring_chain(dz_dense * 90.0, fps=fps, natural_freq_hz=2.5, damping_ratio=0.45, coupling=0.35),
        -18.0, 18.0,
    )
    spring_sway = np.clip(
        simulate_damped_spring_chain(yaw_dense, fps=fps, natural_freq_hz=2.1, damping_ratio=0.40, coupling=0.28),
        -20.0, 20.0,
    )

    secondary_map: Dict[str, Tuple[float, float]] = {}
    if category == "biped_ears":
        secondary_map = {"ear_L": (0.85, 0.35), "ear_R": (0.85, -0.35), "tail": (0.75, 0.90)}
    elif category == "quadruped":
        secondary_map = {"tail_01": (0.65, 0.75), "tail_02": (0.95, 1.15)}
    elif category == "avian":
        secondary_map = {"tail": (0.70, 0.85)}

    for bname, (g_pitch, g_sway) in secondary_map.items():
        if bname not in out:
            continue
        updated = []
        for fr, loc, rot in out[bname]:
            idx = int(fr) % frame_end
            pitch = rot[0] + g_pitch * float(spring_pitch[idx])
            sway = g_sway * float(spring_sway[idx])
            # Upright ears sway by leaning sideways (roll); tails sway by turning (yaw).
            swayed = (pitch, rot[1] - sway, rot[2]) if bname.startswith("ear_") else (pitch, rot[1], rot[2] + sway)
            updated.append((fr, loc, swayed))
        out[bname] = updated
    return out


def generate_clip_keyframes(
    category: str,
    clip_name: str,
    fps: int = 24,
    *,
    skel: Optional[SkeletonSpec] = None,
    ground_feet: bool = False,
    secondary_physics: bool = False,
) -> Tuple[int, Dict[str, List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]]]:
    """Generate procedural looping/action keyframes ``{bone_name: [(frame, loc_delta, rot_euler_deg), ...]}``.

    ``loc_delta`` is in armature space (Z up, metres). ``rot_euler_deg`` is in
    character axes where :func:`uses_character_axes` is true, else bone-local.

    Returns:
        (frame_end, keyframes_by_bone)
    """
    end, kf = _generate_raw_clip_keyframes(category, clip_name, fps=fps)
    if ground_feet and skel is not None and clip_name.lower() in ("idle", "walk", "run", "jump"):
        kf = apply_foot_grounding_ik(skel, kf, end)
    if secondary_physics:
        kf = add_secondary_spring_motion(kf, end, category.lower(), fps=fps)
    return end, kf


def _generate_raw_clip_keyframes(
    category: str,
    clip_name: str,
    fps: int = 24,
) -> Tuple[int, Dict[str, List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]]]:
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
                # 0 at the bottom of the stroke, so wings never swing inward through the body.
                lift = 0.5 + 0.5 * s
                add("wing_upper_L", f, rot=(0.0, -60.0 * lift, 0.0))
                add("wing_tip_L",   f, rot=(0.0, -24.0 * lift, 0.0))
                add("wing_upper_R", f, rot=(0.0, 60.0 * lift, 0.0))
                add("wing_tip_R",   f, rot=(0.0, 24.0 * lift, 0.0))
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


def _action_fcurves(action: Any) -> List[Any]:
    """List an action's F-curves on Blender 4.x and on 5.x, where ``Action.fcurves`` was removed."""
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return [
        fcu for layer in action.layers for strip in layer.strips
        for bag in strip.channelbags for fcu in bag.fcurves
    ]


def _reset_pose(arm_obj: Any) -> None:
    """Return every pose bone to rest; clearing the action alone keeps the last pose."""
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)


def _set_rotation_orders(arm_obj: Any, category: str) -> None:
    """Fix each bone's rotation order once: it belongs to the bone, so all clips share it."""
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = (
            character_axis_map(np.array(pb.bone.matrix_local.to_3x3()))[0]
            if uses_character_axes(category, pb.name) else "XYZ"
        )


def _key_bone(pb: Any, keys: Sequence[Tuple[int, Any, Any]], category: str) -> None:
    """Convert authored keys to the bone's local axes and insert them."""
    from mathutils import Vector

    rest = pb.bone.matrix_local.to_3x3()
    to_local = rest.inverted()
    axis_map = None
    if uses_character_axes(category, pb.name):
        axis_map = character_axis_map(np.array(rest))[1:]
    for fr, loc, rot_deg in keys:
        angles = to_bone_euler(rot_deg, *axis_map) if axis_map else rot_deg
        pb.location = to_local @ Vector(loc)
        pb.rotation_euler = tuple(math.radians(a) for a in angles)
        pb.keyframe_insert(data_path="location", frame=fr)
        pb.keyframe_insert(data_path="rotation_euler", frame=fr)


# Names of hanging accessories: they follow the torso or the head only, never a limb that swings past.
TORSO_ACCESSORY_KEYS = (
    "satchel", "bag", "pouch", "strap", "sling", "backpack", "quiver",
    "holster", "cape", "cloak", "scarf", "snap", "buckle", "button", "badge",
)
HEAD_ACCESSORY_KEYS = (
    "braid", "ponytail", "pigtail", "hair", "bow", "ribbon", "scrunchie",
    "earring", "glasses", "goggles", "beret",
)
# Meshes that share at least this many point positions are cut from one shell.
SHELL_SEAM_POINTS = 16


def _find_shell_layers(primary: Sequence[Any], starts: np.ndarray, welded: np.ndarray) -> Set[str]:
    """Return the names of the meshes that are layers cut from the body's shell, as a reconstructed model has.

    Such a layer meets its neighbours point for point, so it must move exactly as they do along that
    seam: its name does not make it a hanging accessory. An accessory made of several meshes that only
    meet each other stays one.
    """
    owner = np.repeat(np.arange(len(primary)), np.diff(starts))
    lowest = np.full(int(welded.max()) + 1 if len(welded) else 0, len(primary), dtype=np.int64)
    highest = np.full(len(lowest), -1, dtype=np.int64)
    np.minimum.at(lowest, welded, owner)
    np.maximum.at(highest, welded, owner)
    shared = lowest != highest
    pairs, counts = np.unique(np.stack([lowest[shared], highest[shared]], axis=1), axis=0, return_counts=True)
    group = list(range(len(primary)))
    for (a, b), count in zip(pairs.tolist(), counts.tolist()):
        if count >= SHELL_SEAM_POINTS and group[a] != group[b]:
            group = [group[a] if g == group[b] else g for g in group]
    names = [o.name.lower() for o in primary]
    is_accessory = [any(k in n for k in TORSO_ACCESSORY_KEYS + HEAD_ACCESSORY_KEYS) for n in names]
    on_body = {g for g, accessory in zip(group, is_accessory) if not accessory}
    return {o.name for o, g in zip(primary, group) if g in on_body and group.count(g) > 1}


def _choose_limbs_per_mesh(
    meshes: Sequence[Any], primary: Sequence[Any], skel: SkeletonSpec
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Set[str]]:
    """Return, per mesh name, :func:`choose_piece_limbs` and the places to weight its points at.

    Also return the names of the meshes that :func:`_find_shell_layers` finds, with their fibers.

    Patches, stitches and sewn-on panels copy the hold of the surface they sit on, and fibers that of
    the one they grow from. The places are the points themselves, except for a pocket or holster: it is
    weighted at the nearest points of the body, so it moves exactly as the body does there.
    """
    surface = surface_pieces.merge_surface(primary)
    scale = _skeleton_scale(skel)
    welded = surface_pieces.weld_by_position(surface.points, 1e-5 * scale)
    pieces = surface_pieces.connected_pieces(welded, surface.edges)
    hold = choose_piece_limbs(surface.points, pieces, skel, welded, surface.edges)
    places = surface.points.copy()
    if skel.category in ("humanoid", "biped_ears"):
        vx = surface.points[:, 0] - float(skel.heads[0, 0])
        nearness = _leg_distance_share(vx, _point_to_segment_dist2(surface.points, skel.heads, skel.tails), skel)
        members = surface_pieces.members_by_piece(pieces)
        trees: Dict[int, Any] = {}

        def nearest_on_host(host: int, idx: np.ndarray) -> np.ndarray:
            if host not in trees:
                trees[host] = surface_pieces.point_tree(surface.points[members[host]])
            return members[host][[trees[host].find(p)[1] for p in surface.points[idx].tolist()]]

        def hold_of_host(host: int, idx: np.ndarray) -> np.ndarray:
            """Return the host's hold where it is nearest to each of these points."""
            on_host = members[host]
            if not np.ptp(hold[on_host], axis=0).any():
                return np.tile(hold[on_host[0]], (len(idx), 1))
            return hold[nearest_on_host(host, idx)]

        def would_crack(idx: np.ndarray, host: int) -> np.ndarray:
            own, other = (_arm_share(vx[idx], nearness[idx], h, skel) for h in (hold[idx], hold_of_host(host, idx)))
            return np.abs(own - other) > 0.05

        separate = [p for p, idx in members.items()
                    if _is_off_midline(surface.points[idx], vx[idx], skel, scale)]
        index = surface_pieces.index_pieces(surface, pieces) if surface.polygons else None
        hosted: Set[int] = set()
        for piece, host in surface_pieces.find_host_pieces(
            surface, welded, index, separate, would_crack, HOST_REACH * scale
        ) if index else ():
            hold[members[piece]] = hold_of_host(host, members[piece])
            hosted.add(piece)

        # Embroidery and trim hang with the skirt under them, also where they cross the midline.
        skirts = [p for p, idx in members.items() if hold[idx, 2].any()]
        for piece, host in surface_pieces.find_trim(surface, index, skirts, TRIM_REACH * scale) if index else ():
            hold[members[piece]] = hold_of_host(host, members[piece])
            hosted.add(piece)

        # A pocket or holster on the body can be nearest to an arm or leg without being part of it.
        limb_bones = [i for i, region in enumerate(skel.regions) if region.startswith(("arm_", "leg_"))]
        for piece, host in surface_pieces.find_pieces_on_body(
            surface, index, separate, skel.heads[limb_bones], skel.tails[limb_bones], BODY_REACH * scale
        ) if index else ():
            if piece in hosted:  # already moves with the surface it lies on
                continue
            on_body = nearest_on_host(host, members[piece])
            hold[members[piece]] = hold[on_body]
            places[members[piece]] = places[on_body]

    spans = {o.name: slice(int(a), int(b)) for o, a, b in zip(primary, surface.starts, surface.starts[1:])}
    choices = {name: (hold[span], places[span]) for name, span in spans.items()}
    layers = _find_shell_layers(primary, surface.starts, welded)
    for o in meshes:
        if o.name not in choices and len(o.data.vertices):
            host_name = re.sub(r"[._]?(wool_?)?fibers.*$", "", o.name, flags=re.IGNORECASE)
            if host_name in layers:
                layers.add(o.name)
            host = spans.get(host_name, slice(0, len(hold)))
            points = surface_pieces.world_points(o)
            near = surface_pieces.nearest_point_on(surface, points, host, 0.03 * scale)
            on_pocket = (near >= 0) & (places[near] != surface.points[near]).any(axis=1)
            choices[o.name] = (
                np.where(near[:, None] >= 0, hold[near], 0.0),
                np.where(on_pocket[:, None], places[near], points),
            )
    return choices, layers


def build_rig_and_animations_in_blender(
    mesh_objs: Sequence[Any],
    *,
    category: str = "auto",
    clips: Optional[Sequence[str]] = None,
    fps: int = 24,
    rig_name: str = "CharacterRig",
    skinning_mode: str = "capsule",
    ground_feet: bool = True,
    secondary_physics: bool = True,
) -> Tuple[Any, SkeletonSpec, List[str]]:
    """Auto-rig one or more Blender meshes and bake category-aware NLA animation clips."""
    import bpy
    from mathutils import Vector

    bpy.context.view_layer.update()  # a script may just have moved or scaled the parts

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
        wpts = surface_pieces.world_points(o)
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
    limb_choices, shell_layers = _choose_limbs_per_mesh(meshes, primary, skel)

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
        # Canonical world-aligned roll: local +Z faces world FRONT (-Y) so local +X swings the bone tip forward.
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
    weighted: List[Tuple[Any, Any]] = []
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
        hold, places = limb_choices[o.name]
        part_hint = "" if o.name in shell_layers and skel.category != "avian" else o.name
        if skinning_mode == "heat" and not _is_fiber_object(o.name) and len(o.data.polygons) > 0:
            o.data.calc_loop_triangles()
            n_tri = len(o.data.loop_triangles)
            tri_idx = np.empty((n_tri, 3), dtype=np.int32)
            o.data.loop_triangles.foreach_get("vertices", tri_idx.ravel())
            w = compute_heat_diffusion_skin_weights(
                co, tri_idx, skel, part_hint=part_hint, hold=hold, places=places)
        else:
            w = compute_capsule_skin_weights(places, skel, part_hint=part_hint, hold=hold)
        weighted.append((o, stiff_parts.RigPart(o.name, co, w, stiff_parts.is_metal(o), _is_fiber_object(o.name))))

    # A layer of a reconstructed shell must keep the weights that match its neighbours along the seam.
    settled = stiff_parts.settle([part for o, part in weighted if o.name not in shell_layers],
                                 skel.bone_names, skel.heads, skel.tails)
    for o, part in weighted:
        w = settled.get(o.name, part.weights)
        mod = rig_utils.bind_skin_weights(o, arm_obj, w, skel.bone_names, max_influences=4)
        # Dual-Quaternion skinning eliminates candy-wrapper joint collapse & preserves plush volume!
        mod.use_deform_preserve_volume = True

    # Bake each requested clip into an Action and push onto its own NLA Track for multi-clip glTF export!
    scene = bpy.context.scene
    scene.render.fps = int(fps)
    arm_obj.animation_data_create()
    created_clips: List[str] = []
    _set_rotation_orders(arm_obj, skel.category)

    for clip_name in clip_list:
        frame_end, keyframes = generate_clip_keyframes(
            skel.category,
            clip_name,
            fps=fps,
            skel=skel,
            ground_feet=ground_feet,
            secondary_physics=secondary_physics,
        )
        action = bpy.data.actions.new(name=clip_name)
        arm_obj.animation_data.action = action

        _reset_pose(arm_obj)

        for bname, keys in keyframes.items():
            pb = arm_obj.pose.bones.get(bname)
            if pb is not None:
                _key_bone(pb, keys, skel.category)

        # Smooth sinusoidal/cubic easing for organic motion
        for fcu in _action_fcurves(action):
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


def _fit_camera_to_clips(cam: Any, arm_obj: Any, mesh_objs: Sequence[Any], clips: Sequence[str]) -> None:
    """Move the camera along its view so that every pose of every clip stays in the picture."""
    import bpy
    from mathutils import Vector

    frames_per_clip, margin = 8, 0.10
    scene = bpy.context.scene
    corners: List[Any] = []
    for clip in clips:
        action = bpy.data.actions.get(clip)
        if action is None:
            continue
        arm_obj.animation_data.action = action
        start, end = action.frame_range
        for frame in sorted({int(round(f)) for f in np.linspace(start, end, frames_per_clip + 1)}):
            _reset_pose(arm_obj)
            scene.frame_set(frame)
            graph = bpy.context.evaluated_depsgraph_get()
            for obj in mesh_objs:
                if obj.type == "MESH":
                    posed = obj.evaluated_get(graph)
                    corners.extend(posed.matrix_world @ Vector(c) for c in posed.bound_box)
    if not corners:
        return
    graph = bpy.context.evaluated_depsgraph_get()
    location, _ = cam.camera_fit_coords(graph, [x for corner in corners for x in corner])
    middle = sum(corners, Vector()) / len(corners)
    backward = cam.matrix_world.to_quaternion() @ Vector((0.0, 0.0, 1.0))
    cam.location = location + backward * margin * (location - middle).length
    bpy.context.view_layer.update()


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
    from blender_images import set_render_label, stitch_horizontal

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
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
        scene.view_settings.exposure = -0.20
    except Exception:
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
    _reset_pose(arm_obj)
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
    bpy.context.view_layer.update()
    _fit_camera_to_clips(cam, arm_obj, mesh_objs, clips)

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
        _reset_pose(arm_obj)
        scene.frame_set(sample_fr)
        bpy.context.view_layer.update()
        tmp_img = out_p.parent / f"_pose_{cname}.png"
        scene.render.filepath = str(tmp_img)
        set_render_label(scene, f"{cname.upper()}  (f{sample_fr})")
        bpy.ops.render.render(write_still=True)
        panels.append(tmp_img)
    set_render_label(scene, None)

    if ad is not None:
        ad.action = None
        for tr in ad.nla_tracks:
            tr.mute = False

    if not panels:
        return out_p
    stitch_horizontal(panels, out_p)
    for panel in panels:
        panel.unlink(missing_ok=True)
    return out_p


# Vertices of different parts closer than this at rest count as one seam.
SEAM_PAIR_RADIUS_M = 0.0035


def _is_fiber_object(name: str) -> bool:
    nl = name.lower()
    return any(tok in nl for tok in (".fibers", "wool_fibers", "woolfibers", "_fibers"))


def nearest_within(points: np.ndarray, targets: np.ndarray, radius: float) -> Tuple[np.ndarray, np.ndarray]:
    """Find each point's nearest target no farther than ``radius``.

    Returns ``(distances, indices)``. Points without a match get ``inf`` and
    ``-1``. Targets are binned into radius-sized cells, so only the 27 cells
    around each point are searched.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    best = np.full(len(p), np.inf)
    best_idx = np.full(len(p), -1, dtype=np.int64)
    if not len(p) or not len(t):
        return best, best_idx
    origin = np.minimum(p.min(axis=0), t.min(axis=0)) - 2.0 * radius
    p_cell = np.floor((p - origin) / radius).astype(np.int64)
    t_cell = np.floor((t - origin) / radius).astype(np.int64)
    dims = np.maximum(p_cell.max(axis=0), t_cell.max(axis=0)) + 2
    stride = np.array([dims[1] * dims[2], dims[2], 1], dtype=np.int64)
    t_key = t_cell @ stride
    by_cell = np.argsort(t_key, kind="stable")
    t_key = t_key[by_cell]
    for shift in np.ndindex(3, 3, 3):
        key = (p_cell + np.array(shift) - 1) @ stride
        first = np.searchsorted(t_key, key, side="left")
        last = np.searchsorted(t_key, key, side="right")
        for offset in range(int((last - first).max())):
            rows = np.flatnonzero(first + offset < last)
            cand = by_cell[first[rows] + offset]
            dist = np.linalg.norm(p[rows] - t[cand], axis=1)
            closer = (dist <= radius) & (dist < best[rows])
            best[rows[closer]] = dist[closer]
            best_idx[rows[closer]] = cand[closer]
    return best, best_idx


def audit_pose_physics(
    rest_verts_by_part: Dict[str, np.ndarray],
    posed_verts_by_part: Dict[str, np.ndarray],
    *,
    floor_z: Optional[float] = None,
    rest_min_sep_mm: float = 6.0,
    collision_thresh_mm: float = 2.0,
) -> Dict[str, Any]:
    """Pure-Python animation physics QA: floor penetration and non-touching cross-part collisions.

    - ``max_floor_penetration_mm``: deepest vertex dip below ``floor_z`` (default: rest minimum Z).
    - ``collision_pairs`` / ``collision_vertex_count``: pairs of modular parts that were separated
      by at least ``rest_min_sep_mm`` at rest but closed within ``collision_thresh_mm`` during motion.
    """
    if not rest_verts_by_part or not posed_verts_by_part:
        return {"max_floor_penetration_mm": 0.0, "collision_vertex_count": 0, "collision_pairs": []}

    if floor_z is None:
        fz = min(float(v[:, 2].min()) for v in rest_verts_by_part.values() if len(v) > 0)
    else:
        fz = float(floor_z)

    min_posed_z = min(float(v[:, 2].min()) for v in posed_verts_by_part.values() if len(v) > 0)
    floor_pen_mm = max(0.0, (fz - min_posed_z) * 1000.0)

    rest_sep = float(rest_min_sep_mm) / 1000.0
    col_thr = float(collision_thresh_mm) / 1000.0
    names = sorted(k for k in rest_verts_by_part if k in posed_verts_by_part and len(rest_verts_by_part[k]) > 0)

    def _nn_min_dist(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        try:
            from scipy.spatial import cKDTree
            d, _ = cKDTree(vb).query(va, k=1)
            return np.asarray(d, dtype=np.float64)
        except Exception:
            # Bounded chunked NumPy fallback
            out = np.empty(len(va), dtype=np.float64)
            for s in range(0, len(va), 256):
                chunk = va[s:s + 256]
                d2 = np.sum((chunk[:, None, :] - vb[None, :, :]) ** 2, axis=2)
                out[s:s + 256] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
            return out

    col_pairs: List[str] = []
    col_verts = 0
    for i in range(len(names)):
        na = names[i]
        ra, pa = rest_verts_by_part[na], posed_verts_by_part[na]
        step_a = max(1, len(ra) // 1500)
        ra_s, pa_s = ra[::step_a], pa[::step_a]
        p_lo_a, p_hi_a = pa_s.min(axis=0), pa_s.max(axis=0)
        for j in range(i + 1, len(names)):
            nb = names[j]
            rb, pb = rest_verts_by_part[nb], posed_verts_by_part[nb]
            step_b = max(1, len(rb) // 1500)
            rb_s, pb_s = rb[::step_b], pb[::step_b]
            p_lo_b, p_hi_b = pb_s.min(axis=0), pb_s.max(axis=0)
            if np.any(p_lo_a > p_hi_b + col_thr) or np.any(p_lo_b > p_hi_a + col_thr):
                continue
            # Only flag pairs that were genuinely separated at rest (not intentional seams)
            d_rest = _nn_min_dist(ra_s, rb_s)
            if float(d_rest.min()) < rest_sep:
                continue
            d_pose = _nn_min_dist(pa_s, pb_s)
            hits = int((d_pose < col_thr).sum())
            if hits > 0:
                col_verts += hits
                col_pairs.append(f"{na}<->{nb}")

    return {
        "max_floor_penetration_mm": round(float(floor_pen_mm), 2),
        "collision_vertex_count": int(col_verts),
        "collision_pairs": col_pairs,
    }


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
    _reset_pose(arm_obj)
    bpy.context.view_layer.update()
    rest_verts, rest_elens = _eval_verts_and_edges()

    # Discover actual touching inter-part seam vertex pairs at rest (< 3 mm)
    seam_pairs: List[Tuple[str, np.ndarray, str, np.ndarray, np.ndarray]] = []
    names_p = list(rest_verts.keys())
    for i, na in enumerate(names_p):
        va = rest_verts[na]
        step_a = max(1, len(va) // 6000)
        idx_a_sub = np.arange(0, len(va), step_a, dtype=np.int32)
        lo_a, hi_a = va.min(axis=0), va.max(axis=0)
        for nb in names_p[i + 1:]:
            vb = rest_verts[nb]
            lo_b, hi_b = vb.min(axis=0), vb.max(axis=0)
            if np.any(lo_a > hi_b + 0.005) or np.any(lo_b > hi_a + 0.005):
                continue
            dists, idx_b = nearest_within(va[idx_a_sub], vb, SEAM_PAIR_RADIUS_M)
            hit = np.isfinite(dists)
            if hit.sum() >= 8:
                seam_pairs.append((na, idx_a_sub[hit], nb, idx_b[hit].astype(np.int32), dists[hit]))

    # None means that no touching parts were found, so there was no seam to measure.
    max_p95_crack_mm: Optional[float] = None
    p99_stretch = 1.0
    max_floor_pen_mm = 0.0
    total_col_verts = 0
    clip_metrics: Dict[str, Dict[str, Any]] = {}
    rest_floor_z = min((float(v[:, 2].min()) for v in rest_verts.values() if len(v) > 0), default=0.0)

    for cname in clips:
        act = bpy.data.actions.get(cname)
        if act is None:
            continue
        ad.action = act
        fr_end = int(act.frame_range[1])
        peak_f = max(1, fr_end // 2) if cname == "jump" else (max(1, int(round(fr_end * 0.39))) if cname == "wave" else max(1, fr_end // 4))
        _reset_pose(arm_obj)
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
            p95_cr, max_cr = None, None
        if p95_cr is not None:
            max_p95_crack_mm = max(max_p95_crack_mm or 0.0, p95_cr)
        phys = audit_pose_physics(rest_verts, pose_verts, floor_z=rest_floor_z)
        max_floor_pen_mm = max(max_floor_pen_mm, float(phys["max_floor_penetration_mm"]))
        total_col_verts += int(phys["collision_vertex_count"])
        clip_metrics[cname] = {
            "peak_frame": int(peak_f),
            "p99_edge_stretch": round(c_stretch, 4),
            "p95_seam_crack_mm": None if p95_cr is None else round(p95_cr, 2),
            "max_seam_crack_mm": None if max_cr is None else round(max_cr, 2),
            "floor_penetration_mm": phys["max_floor_penetration_mm"],
            "collision_vertex_count": phys["collision_vertex_count"],
        }

    if ad is not None:
        ad.action = None
        for tr in ad.nla_tracks:
            tr.mute = False
    _reset_pose(arm_obj)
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
        "max_p95_seam_crack_mm": None if max_p95_crack_mm is None else round(max_p95_crack_mm, 2),
        "max_floor_penetration_mm": round(max_floor_pen_mm, 2),
        "total_collision_vertices": int(total_col_verts),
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
    optimize_realtime: bool = False,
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
    from blender_images import set_render_label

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
        export_extras=True,  # keeps the names of the pieces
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
        export_extras=True,  # keeps the names of the pieces
        use_selection=True,
        export_skins=True,
        export_animations=True,
        export_nla_strips=True,
        export_cameras=False,
        export_lights=False,
    )
    realtime_optimization = "not requested"
    if optimize_realtime and rt_glb.exists():
        try:
            import retopo_bake
            opt_tmp = dest / f"_{stem}_rt_opt.glb"
            retopo_bake.optimize_glb_realtime(rt_glb, opt_tmp, max_dim=2048, image_format="webp", quality=86)
            if opt_tmp.exists() and opt_tmp.stat().st_size < rt_glb.stat().st_size:
                opt_tmp.replace(rt_glb)
                realtime_optimization = "applied"
            else:
                opt_tmp.unlink(missing_ok=True)
                realtime_optimization = "kept original (WebP was not smaller)"
        except Exception as exc:
            realtime_optimization = f"failed: {exc}"
            print(f"WARNING: realtime GLB was not optimized: {exc}", file=sys.stderr)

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
        _fit_camera_to_clips(scene.camera, arm_obj, rt_meshes, clips)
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
                    _reset_pose(arm_obj)
                    scene.frame_set(raw_f)
                    bpy.context.view_layer.update()
                    fp = reel_dir / f"frame_{f_idx:04d}.png"
                    scene.render.filepath = str(fp)
                    set_render_label(scene, f"{stem}  |  {cname.upper()}")
                    bpy.ops.render.render(write_still=True)
                    f_idx += 1
        set_render_label(scene, None)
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
        "realtime_optimization": realtime_optimization,
        "deliverables": files_meta,
    }
    report_p.write_text(json.dumps(summary, indent=2))

    crack = qa["max_p95_seam_crack_mm"]
    seam_text = (
        "inter-part seams not measured (no touching parts found)" if crack is None
        else f"p95 inter-part seam crack = {crack} mm ({qa['paired_seam_groups']} seam pairs)"
    )
    readme_lines = [
        f"{stem} — Standard Auto-Rig & Animate Deliverable Bundle",
        "=" * 60,
        f"Category : {skel.category} ({len(skel.bone_names)} bones, Dual-Quaternion skinning)",
        f"Clips    : {', '.join(clips)} @ {fps} fps",
        f"Deformation QA: p99 edge stretch = {qa['max_p99_edge_stretch']}x, {seam_text}",
        "",
        "Included files:",
        f"  1. {hero_glb.name} — Hero full-detail rigged & animated GLB",
        f"  2. {rt_glb.name} — Realtime 60-FPS web/game-engine rigged GLB",
        f"  3. {poses_p.name} — Balanced Filmic HD pose contact sheet (all clips)",
        f"  4. {reel_p.name} — Rendered H.264 showcase video looping all clips" if reel_created else "  4. (animation_reel.mp4 skipped — ffmpeg not installed)",
        f"  5. {report_p.name} — Machine-readable skeleton, clips & deformation QA report",
        f"  (Editable Blender master saved alongside bundle as {blend_p.name})",
    ]
    readme_p.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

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
    ap.add_argument("--skinning", default="capsule", choices=("capsule", "heat"), help="Skinning solver: continuous 3D Gaussian 'capsule' (default) or surface Laplacian 'heat' diffusion")
    ap.add_argument("--no-ground-feet", action="store_true", help="Disable analytical 2-bone foot-grounding IK")
    ap.add_argument("--no-secondary-physics", action="store_true", help="Disable damped-spring secondary motion on ears/tail")
    ap.add_argument("--optimize-realtime", action="store_true", help="Recompress realtime GLB textures to WebP (<=2K) via retopo_bake")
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
        meshes,
        category=ns.category,
        clips=req_clips,
        fps=ns.fps,
        skinning_mode=ns.skinning,
        ground_feet=not ns.no_ground_feet,
        secondary_physics=not ns.no_secondary_physics,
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
            optimize_realtime=ns.optimize_realtime,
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
        export_extras=True,  # keeps the names of the pieces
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
