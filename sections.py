"""Turn measured front/side sections of one part into a parametric surface."""
from pathlib import Path
import csv
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def measured(path):
    """Interpolate aligned outline extrema in metres. Preserve center drift."""
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        rows = np.array([[float(row[k]) for k in ("z", "left", "right", "front", "back")]
                         for row in reader])
    if len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("Supply at least two finite measured rows")
    z, left, right, front, back = rows.T
    if np.any(np.diff(z) <= 0) or np.any(left >= right) or np.any(front >= back):
        raise ValueError("Require increasing z, left < right and front < back")

    def section(u, v):
        u, v = np.broadcast_arrays(u, v)
        height = z[0]+v*(z[-1]-z[0])
        l, r, f, b = [np.interp(height, z, values) for values in rows.T[1:]]
        angle = 2*np.pi*u
        return np.stack(((l+r+(r-l)*np.cos(angle))/2,
                         (f+b+(b-f)*np.sin(angle))/2, height), -1)
    return section


def build(path, folder, finish, tint, pitch="0.01"):
    from detail import surface, material, knit, fibers
    shape = measured(path)
    pitch = float(pitch)
    if pitch <= 0:
        raise ValueError("Use positive pitch in metres")
    height = float(shape(0, 1)[2]-shape(0, 0)[2])
    rows = round(height/(pitch*.7))
    if finish == "knit":
        if not 2 <= rows <= 200:
            raise ValueError("Check pitch and measurement units")
        surface("Lining", shape, material("Underlay", tint, rough=.96), 192, 128)
        yarn = material("Surface", tint, folder, sheen=.24)
        loops = knit("Stitches", shape, yarn, rows, pitch, pitch*.27, 20, 14)
        fibers(loops, material("Fuzz", tint, rough=.94), 110000, pitch*.22, pitch*.012)
    elif finish == "smooth":
        surface("Skin", shape, material("Surface", tint, folder), 384, 192)
    else:
        raise ValueError("Choose knit or smooth")
    return dict(focus=shape(.75, .5), width=min(height*.65, pitch*10),
                fibers=110000 if finish=="knit" else 0)
