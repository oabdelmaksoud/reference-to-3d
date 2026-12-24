"""Match one picture before building: find its camera, and cut the object out of a busy background.

    python reference_view.py camera marks.json          # prints the --match-view to use
    python reference_view.py mask picture.png outline.json mask.png

marks.json lists at least five spots you can name both in the picture and on the object:
    {"size": 0.6, "marks": [{"xyz": [0, 0, 0.55], "pixel": [412, 96]}, ...]}
``size`` is the diagonal of the whole model in metres. Spread the marks over height, width and depth.
With the front at -Y, +X is on the right of a front view: that is the figure's own left hand.
outline.json holds one or more outlines as pixel positions: [[[x, y], [x, y], ...], ...]. They add up;
one that lies wholly inside those before it cuts a hole.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np


def _axes(azimuth: float, elevation: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the directions toward the camera, to its right and up in the picture."""
    az, el = np.radians(azimuth), np.radians(elevation)
    out = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    right = np.array([np.cos(az), np.sin(az), 0.0])
    return out, right, np.cross(out, right)


def project(points: np.ndarray, size: float, azimuth: float, elevation: float, lens: float) -> np.ndarray:
    """Return where studio.py --match-view shows points, up to the shift and zoom that the QA removes."""
    out, right, up = _axes(azimuth, elevation)
    p = points - points.mean(axis=0)
    depth = size * 0.58 * lens / 18.0 - p @ out
    return np.stack([p @ right, -(p @ up)], axis=1) / np.maximum(depth, 1e-3 * size)[:, None]


def placer(view: Sequence[float], size: float, known: Sequence[Tuple[Sequence[float], Sequence[float]]]) -> Callable[..., np.ndarray]:
    """Return a function that turns a spot in the picture into a 3D point, to build a model from the picture.

    ``view`` is (azimuth, elevation, lens) and ``size`` the diagonal of the model in metres. ``known`` holds two or
    more (xyz, pixel) pairs that fix the scale, such as the top of the head and a sole. A picture does not show
    depth, so give one coordinate and get the other two:

        at = placer((25, 10, 70), .7, [((0, 0, .57), (412, 60)), ((.05, 0, 0), (430, 690))])
        elbow = at((520, 300), y=.02)
    """
    points, pixels = (np.asarray(v, float) for v in zip(*known))
    if len(points) < 2:
        raise ValueError("placer() needs at least two known points")
    center, (azimuth, elevation, lens) = points.mean(axis=0), view
    shown = project(points, size, *view)
    a, b = shown - shown.mean(axis=0), pixels - pixels.mean(axis=0)
    zoom = float((a * b).sum() / max((a * a).sum(), 1e-18))
    if zoom <= 0:
        raise ValueError("The known points do not fit this view: check their pixels, and that y counts down from the top")
    shift = pixels.mean(axis=0) - zoom * shown.mean(axis=0)
    out, right, up = _axes(azimuth, elevation)
    distance = size * 0.58 * lens / 18.0

    def at(pixel: Sequence[float], x: Optional[float] = None, y: Optional[float] = None, z: Optional[float] = None) -> np.ndarray:
        given = [(k, value) for k, value in enumerate((x, y, z)) if value is not None]
        if len(given) != 1:
            raise ValueError("Give exactly one of x, y and z")
        axis, value = given[0]
        across, down = (np.asarray(pixel, float) - shift) / zoom
        rows = np.stack([right + across * out, -up + down * out, np.eye(3)[axis]])
        if abs(np.linalg.det(rows)) < 0.05:
            raise ValueError("This view looks along that plane, so it cannot place the point: give another coordinate")
        return center + np.linalg.solve(rows, [across * distance, down * distance, value - center[axis]])
    return at


def _miss(points: np.ndarray, pixels: np.ndarray, size: float, view: Sequence[float]) -> float:
    shown = project(points, size, *view)
    a, b = shown - shown.mean(axis=0), pixels - pixels.mean(axis=0)
    zoom = max(float((a * b).sum() / max((a * a).sum(), 1e-18)), 0.0)  # never mirrored
    return float(np.sqrt(((zoom * a - b) ** 2).sum(axis=1).mean()))


def _solve(points: np.ndarray, pixels: np.ndarray, size: float) -> Tuple[float, Tuple[float, float, float]]:
    starts = [(az, el, lens) for az in range(0, 360, 15) for el in range(-45, 76, 15) for lens in (35.0, 100.0)]
    starts = sorted(starts, key=lambda view: _miss(points, pixels, size, view))[:6]
    found = []
    for view in starts:
        best, step = list(view), [8.0, 8.0, 0.3]
        miss = _miss(points, pixels, size, best)
        while step[0] > 0.02:
            better = False
            for k in range(3):
                for sign in (1, -1):
                    trial = list(best)
                    trial[k] = trial[k] * np.exp(sign * step[2]) if k == 2 else trial[k] + sign * step[k]
                    trial[1], trial[2] = float(np.clip(trial[1], -89, 89)), float(np.clip(trial[2], 18, 300))
                    now = _miss(points, pixels, size, trial)
                    if now < miss - 1e-9:
                        best, miss, better = trial, now, True
            if not better:
                step = [s / 2 for s in step]
        found.append((miss, best))
    miss, (az, el, lens) = min(found)
    return miss, (float((az + 180) % 360 - 180), float(el), float(lens))


def find_camera(points: Any, pixels: Any, size: float) -> Dict[str, Any]:
    """Return azimuth, elevation and lens for --match-view, and the average miss in pixels.

    Azimuth 0 looks at the front, 90 at the model's +X side and 180 at its back. Elevation above 0 looks
    down from above. ``warnings`` lists reasons to doubt the answer. The lens is the least certain: a flat set of marks cannot tell it.
    """
    points, pixels = np.asarray(points, float), np.asarray(pixels, float)
    if len(points) < 5 or points.shape != (len(pixels), 3) or pixels.shape[1:] != (2,):
        raise ValueError("Give at least five marks, each with xyz and pixel")
    if np.linalg.matrix_rank(points - points.mean(axis=0), tol=0.02 * size) < 3:
        raise ValueError("The marks lie on one plane. Add some that are nearer or farther, such as a nose or a heel")
    miss, (az, el, lens) = _solve(points, pixels, size)
    warnings = []
    swapped = _solve(points * (-1, 1, 1), pixels, size)[0]
    height = float(np.ptp(pixels, axis=0).max())
    if miss > 0.003 * height and swapped < 0.6 * miss:
        warnings.append("Left and right look swapped: the marks fit better with every x negated. The front faces -Y, "
                        "so +X is on the right of a front view, which is the figure's own left hand")
    if not 20 < lens < 280:
        warnings.append("The lens ran to its limit, so a mark is probably wrong, or left and right are swapped")
    if miss > 0.03 * height:
        warnings.append("The marks miss by more than 3% of their extent, so a mark is probably wrong, or left and right are swapped")
    return dict(azimuth=az, elevation=el, lens=lens, miss_px=miss, warnings=warnings)


def draw_mask(size: Tuple[int, int], outlines: Any, path: Optional[Any] = None) -> Any:
    """Return a black picture with the outlined areas white, for multiview_qa.py --ref-mask.

    Outlines add up. One that lies wholly inside those before it cuts a hole.
    """
    from PIL import Image, ImageChops, ImageDraw
    mask = Image.new("1", size, 0)
    for outline in outlines:
        if len(outline) < 3:
            raise ValueError("An outline needs at least three points")
        area = Image.new("1", size, 0)
        ImageDraw.Draw(area).polygon([tuple(p) for p in outline], fill=1)
        outside = ImageChops.logical_and(area, ImageChops.invert(mask)).getbbox()
        mask = ImageChops.logical_or(mask, area) if outside else ImageChops.logical_xor(mask, area)
    mask = mask.convert("L")
    if path is not None:
        mask.save(path)
    return mask


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    todo = cli.add_subparsers(dest="what", required=True)
    camera = todo.add_parser("camera")
    camera.add_argument("marks", type=Path)
    mask = todo.add_parser("mask")
    for name in ("picture", "outline", "out"):
        mask.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.what == "camera":
        given = json.loads(args.marks.read_text())
        view = find_camera([m["xyz"] for m in given["marks"]], [m["pixel"] for m in given["marks"]], given["size"])
        print(f"--match-view={view['azimuth']:.1f},{view['elevation']:.1f},{view['lens']:.0f}   "
              f"(marks miss by {view['miss_px']:.1f} pixels on average)")
        for warning in view["warnings"]:
            print("WARNING:", warning + ".")
    else:
        from PIL import Image
        with Image.open(args.picture) as picture:
            draw_mask(picture.size, json.loads(args.outline.read_text()), args.out)


if __name__ == "__main__":
    main()
