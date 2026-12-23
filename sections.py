"""Turn measured front/side (or single-view front-only) sections into a parametric surface."""
from pathlib import Path
import csv
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def measured(path, depth_ratio=1.0, front_offset=0.0):
    """Interpolate aligned outline extrema in metres. Preserve center drift.

    Supports two CSV formats:
    - Multi-view (front + side): columns `z,left,right,front,back`
    - Single-view (front photo/sketch only): columns `z,left,right`, inferring
      depth symmetrically via `depth_ratio * (right - left)` around `front_offset`.
    """
    depth_ratio = float(depth_ratio)
    front_offset = float(front_offset)
    if depth_ratio <= 0:
        raise ValueError("Require positive depth_ratio")
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        has_depth = {"front", "back"}.issubset(fields)
        if not {"z", "left", "right"}.issubset(fields):
            raise ValueError("CSV requires columns z,left,right (plus optional front,back)")
        raw = []
        for row in reader:
            z_v = float(row["z"])
            l_v = float(row["left"])
            r_v = float(row["right"])
            if has_depth:
                f_v, b_v = float(row["front"]), float(row["back"])
            else:
                half_d = 0.5 * (r_v - l_v) * depth_ratio
                f_v, b_v = front_offset - half_d, front_offset + half_d
            raw.append([z_v, l_v, r_v, f_v, b_v])
        rows = np.array(raw, dtype=float)
    if len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("Supply at least two finite measured rows")
    z, left, right, front, back = rows.T
    if np.any(np.diff(z) <= 0) or np.any(left >= right) or np.any(front >= back):
        raise ValueError("Require increasing z, left < right and front < back")

    def section(u, v):
        u, v = np.broadcast_arrays(u, v)
        height = z[0] + v * (z[-1] - z[0])
        l, r, f, b = [np.interp(height, z, values) for values in rows.T[1:]]
        angle = 2 * np.pi * u
        return np.stack(((l + r + (r - l) * np.cos(angle)) / 2,
                         (f + b + (b - f) * np.sin(angle)) / 2, height), -1)
    return section


def measured_single_view(path, depth_ratio=1.0, front_offset=0.0):
    """Explicit single-view constructor for front-only (z,left,right) section CSVs."""
    return measured(path, depth_ratio=depth_ratio, front_offset=front_offset)


def build(path, folder, finish, tint, pitch="0.01", depth_ratio="1.0"):
    from detail import surface, material, knit, fibers
    shape = measured(path, depth_ratio=float(depth_ratio))
    pitch = float(pitch)
    if pitch <= 0:
        raise ValueError("Use positive pitch in metres")
    height = float(shape(0, 1)[2] - shape(0, 0)[2])
    rows = round(height / (pitch * .7))
    if finish == "knit":
        if not 2 <= rows <= 200:
            raise ValueError("Check pitch and measurement units")
        surface("Lining", shape, material("Underlay", tint, rough=.96), 192, 128)
        yarn = material("Surface", tint, folder, sheen=.26)
        loops = knit("Stitches", shape, yarn, rows, pitch, pitch * .27, 20, 14)
        # Tactile visible wool fiber dimensions so strands survive Cycles macro denoising.
        f_len = max(pitch * .45, .0040)
        f_wid = max(pitch * .035, .00032)
        fuzz_mat = material("Fuzz", tint, rough=.94, sheen=.38,
                            double_sided=True, vertex_color=True)
        fibers(loops, fuzz_mat, 110000, f_len, f_wid)
    elif finish == "smooth":
        surface("Skin", shape, material("Surface", tint, folder), 384, 192)
    else:
        raise ValueError("Choose knit or smooth")
    return dict(focus=shape(.75, .5), width=min(height * .65, pitch * 10),
                fibers=110000 if finish == "knit" else 0)
