"""Work from a picture taken inside a scene, such as a photo of a room, a shelf or a street.

    python scene_view.py camera marks.json photo.jpg camera.json    # where the photographer stood
    python scene_view.py compare photo.jpg out/v01/inside.png pairs.png

studio.py --camera camera.json then renders inside.png from that very place, lit from inside the scene.
marks.json lists at least six spots you can name both in the picture and in the scene, in metres:
    {"marks": [{"xyz": [-0.72, 3.9, 0.45], "pixel": [820, 390]}, ...]}
Add "lens": 15 beside "marks" if you know it, in mm for a picture 36 mm wide. For an upright picture that is
1.5 times the full-frame value that a phone or camera states. The picture must not be cropped to one side.
Corners of the room and of large furniture are best. Spread them over width, height and depth.
Z is up, the floor is Z = 0, and the wall the picture looks at is toward +Y, so +X is on the right.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

SENSOR = 36.0  # mm across the width of the picture, so the lens reads like that of a full-frame camera
LENS_LIMITS = (9.0, 300.0)


def _frame(azimuth: float, elevation: float, roll: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the directions back toward the photographer, to the right and up in the picture."""
    from reference_view import _axes
    out, right, up = _axes(azimuth, elevation)
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    return out, c * right + s * up, c * up - s * right


def _slopes(pixels: np.ndarray, lens: float, size: Sequence[int]) -> np.ndarray:
    return (pixels - np.asarray(size, float) / 2) * (1, -1) * SENSOR / (lens * size[0])


def to_pixels(camera: Dict[str, Any], points: Any) -> np.ndarray:
    """Return where the camera shows points, in pixels. Points behind it come back as NaN."""
    out, right, up = _frame(camera["azimuth"], camera["elevation"], camera["roll"])
    p = np.asarray(points, float) - camera["location"]
    depth = -(p @ out)
    depth = np.where(depth > 1e-6, depth, np.nan)
    size = np.asarray(camera["picture"], float)
    return np.stack([p @ right / depth, -(p @ up) / depth], axis=-1) * camera["lens"] * size[0] / SENSOR + size / 2


def placer(camera: Dict[str, Any]) -> Callable[..., np.ndarray]:
    """Return a function that turns a spot in the picture into a 3D point.

    A picture does not show depth, so give the one coordinate you know: z=0 for a spot on the floor, or the
    y of the wall or cabinet front it lies on.

        at = placer(json.loads(Path("camera.json").read_text()))
        table_leg = at((1490, 1070), z=0)
    """
    out, right, up = _frame(camera["azimuth"], camera["elevation"], camera["roll"])
    start = np.asarray(camera["location"], float)

    def at(pixel: Sequence[float], x: Optional[float] = None, y: Optional[float] = None, z: Optional[float] = None) -> np.ndarray:
        given = [(k, value) for k, value in enumerate((x, y, z)) if value is not None]
        if len(given) != 1:
            raise ValueError("Give exactly one of x, y and z")
        axis, value = given[0]
        across, rise = _slopes(np.asarray(pixel, float), camera["lens"], camera["picture"])
        ray = across * right + rise * up - out
        if abs(ray[axis]) < 0.02 * np.linalg.norm(ray):
            raise ValueError("This spot is seen along that plane, so it cannot be placed: give another coordinate")
        reach = (value - start[axis]) / ray[axis]
        if reach <= 0:
            raise ValueError(f"{'xyz'[axis]} = {value} lies behind the camera for this spot")
        return start + reach * ray
    return at


def _stand(points: np.ndarray, pixels: np.ndarray, size: Sequence[int], turn: Sequence[float]) -> np.ndarray:
    """Return the best place to stand for a given direction and lens. That is a linear problem."""
    azimuth, elevation, roll, lens = turn
    out, right, up = _frame(azimuth, elevation, roll)
    slopes = _slopes(pixels, lens, size)
    rows = np.concatenate([right + slopes[:, :1] * out, up + slopes[:, 1:] * out])
    return np.linalg.lstsq(rows, (rows * np.tile(points, (2, 1))).sum(axis=1), rcond=None)[0]


def _camera(size: Sequence[int], v: Sequence[float]) -> Dict[str, Any]:
    return dict(location=np.asarray(v[:3], float), azimuth=v[3], elevation=v[4], roll=v[5], lens=float(np.exp(v[6])), picture=size)


def _slope(off: Callable[[np.ndarray], np.ndarray], v: np.ndarray, lens_known: bool) -> np.ndarray:
    """Return how the misses change with each of the seven unknowns."""
    step = np.array([1e-4] * 3 + [1e-3] * 3 + [1e-5])
    slope = np.stack([(off(v + step * e) - off(v)) / step[k] for k, e in enumerate(np.eye(7))], axis=1)
    if lens_known:
        slope[:, 6] = 0
    return slope


def _misses(points: np.ndarray, pixels: np.ndarray, size: Sequence[int]) -> Callable[[np.ndarray], np.ndarray]:
    return lambda v: np.nan_to_num(to_pixels(_camera(size, v), points) - pixels, nan=10.0 * size[0]).ravel()


def _refine(points: np.ndarray, pixels: np.ndarray, size: Sequence[int], start: np.ndarray,
            lens_known: bool) -> Tuple[float, np.ndarray]:
    """Levenberg-Marquardt over place, direction and lens. Marks behind the camera count as very far off."""
    off = _misses(points, pixels, size)
    best, miss, damp = start, off(start), 1e-2
    for _ in range(80):
        slope = _slope(off, best, lens_known)
        square = slope.T @ slope
        trial = best - np.linalg.lstsq(square + damp * np.diag(np.diag(square) + 1e-12), slope.T @ miss, rcond=None)[0]
        trial[6] = np.clip(trial[6], *np.log(LENS_LIMITS))
        now = off(trial)
        if now @ now < miss @ miss:
            done = miss @ miss - now @ now < 1e-9 * (miss @ miss)
            best, miss, damp = trial, now, damp / 5
            if done:
                break
        else:
            damp *= 5
            if damp > 1e9:
                break
    return float(np.sqrt((miss ** 2).sum() / len(points))), best


def _solve(points: np.ndarray, pixels: np.ndarray, size: Sequence[int], known: Optional[float]) -> Tuple[float, np.ndarray]:
    starts = []
    for azimuth in range(0, 360, 20):
        for elevation in (-30, 0, 25, 50):
            for lens in (14.0, 26.0, 60.0) if known is None else (known,):
                place = _stand(points, pixels, size, (azimuth, elevation, 0.0, lens))
                v = np.array([*place, azimuth, elevation, 0.0, np.log(lens)])
                gap = to_pixels(_camera(size, v), points) - pixels
                starts.append((float((np.nan_to_num(gap, nan=10.0 * size[0]) ** 2).sum()), len(starts), v))
    return min((_refine(points, pixels, size, v, known is not None) for _, _, v in sorted(starts)[:8]), key=lambda found: found[0])


def _doubt(points: np.ndarray, pixels: np.ndarray, size: Sequence[int], v: np.ndarray, miss: float, lens_known: bool) -> float:
    """Return how many metres the place could be off, given how well the marks fit."""
    slope = _slope(_misses(points, pixels, size), v, lens_known)
    spread = np.linalg.pinv(slope.T @ slope, rcond=1e-14) * max(miss, 0.002 * size[0]) ** 2
    return float(np.sqrt(np.trace(spread[:3, :3])))


def _leaning(points: np.ndarray, pixels: np.ndarray, size: Sequence[int], v: np.ndarray, lens_known: bool) -> Tuple[float, int]:
    """Return how far the place moves when one mark is left out, and which mark matters that much."""
    moves = []
    for k in range(len(points)):
        rest = np.arange(len(points)) != k
        moves.append(float(np.linalg.norm(_refine(points[rest], pixels[rest], size, v, lens_known)[1][:3] - v[:3])))
    return max(moves), int(np.argmax(moves))


def find_camera(points: Any, pixels: Any, size: Sequence[int], lens: Optional[float] = None) -> Dict[str, Any]:
    """Return the place, direction, lens and tilt of the camera, how far each mark misses, and warnings.

    ``size`` is the width and height of the uncropped picture; give ``lens`` if you know it. The answer is for studio.py --camera and placer().
    """
    points, pixels = np.asarray(points, float), np.asarray(pixels, float)
    if len(points) < 6 or points.shape != (len(pixels), 3) or pixels.shape[1:] != (2,):
        raise ValueError("Give at least six marks, each with xyz and pixel")
    spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    if spread[2] < 0.03 * spread[0]:
        raise ValueError("The marks lie on one plane. Add some that are nearer or farther than the rest")
    if lens is not None and not LENS_LIMITS[0] <= lens <= LENS_LIMITS[1]:
        raise ValueError(f"The lens must be between {LENS_LIMITS[0]:.0f} and {LENS_LIMITS[1]:.0f} mm")
    miss, v = _solve(points, pixels, size, lens)
    camera = _camera(size, v)
    each = np.linalg.norm(np.nan_to_num(to_pixels(camera, points) - pixels, nan=10.0 * size[0]), axis=1)
    warnings = []
    if miss > 0.01 * size[0]:
        warnings.append(f"The marks miss by {miss:.0f} pixels. Mark {int(each.argmax()) + 1} is the farthest off: check its place and pixel")
    doubt = _doubt(points, pixels, size, v, miss, lens is not None)
    near = float(np.linalg.norm(points - camera["location"], axis=1).min())
    if doubt > 0.12 * near:
        warnings.append(f"The marks do not settle where the camera stands: it could be {doubt:.1f} m off, though they fit. "
                        "Add three or more marks on the things nearest to the camera. Knowing the lens helps too, but less")
    else:
        lean, k = _leaning(points, pixels, size, v, lens is not None)
        if lean > 0.3 * near:
            warnings.append(f"The answer leans on mark {k + 1}: without it the camera would stand {lean:.1f} m elsewhere. "
                            "Check that mark, and add more near ones")
    if lens is None and not 1.05 * LENS_LIMITS[0] < camera["lens"] < 0.95 * LENS_LIMITS[1]:
        warnings.append("The lens ran to its limit, so a mark is probably wrong")
    if abs(camera["roll"]) > 15:
        warnings.append(f"The camera is tilted sideways by {camera['roll']:.0f} degrees: check the marks unless the picture shows that")
    return dict(location=[round(float(c), 4) for c in camera["location"]], azimuth=float((v[3] + 180) % 360 - 180),
                elevation=float(v[4]), roll=float(v[5]), lens=camera["lens"], picture=[int(s) for s in size],
                miss_px=round(miss, 2), doubt_m=round(doubt, 3), each_px=[round(float(e), 1) for e in each], warnings=warnings)


def compare(picture: Any, render: Any, out: Any, grid: Tuple[int, int] = (2, 3), width: int = 760) -> None:
    """Save the whole picture beside the render, and under it the same parts of both enlarged."""
    from PIL import Image, ImageOps
    with Image.open(picture) as a, Image.open(render) as b_:
        ours = b_.convert("RGB")
        theirs = ImageOps.exif_transpose(a).convert("RGB")
    if abs(theirs.width / theirs.height - ours.width / ours.height) > 0.02 * theirs.width / theirs.height:
        raise ValueError("The two pictures have different proportions, so they do not show the same view")
    rows, columns = grid
    boxes = [(0, 0, 1, 1)] + [(c / columns, r / rows, (c + 1) / columns, (r + 1) / rows) for r in range(rows) for c in range(columns)]
    gap, pairs = 8, []
    for box in boxes:
        pairs.append([im.crop(tuple(round(v * s) for v, s in zip(box, im.size * 2))) for im in (theirs, ours)])
    heights = [round(width * left.height / left.width) for left, _ in pairs]
    sheet = Image.new("RGB", (2 * width + gap, sum(heights) + gap * (len(pairs) - 1)), "white")
    top = 0
    for pair, height in zip(pairs, heights):
        for k, part in enumerate(pair):
            sheet.paste(part.resize((width, height), Image.LANCZOS), (k * (width + gap), top))
        top += height + gap
    sheet.save(out)


def zoom(picture: Any, box: Sequence[float], out: Any, renders: Sequence[Any], width: int = 700) -> None:
    """Save one part of the picture beside the same part of each render. ``box`` is left, top, right, bottom in picture pixels."""
    from PIL import Image, ImageOps
    with Image.open(picture) as opened:
        first = ImageOps.exif_transpose(opened).convert("RGB")
    left, top, right, bottom = box
    if not (0 <= left < right <= first.width and 0 <= top < bottom <= first.height):
        raise ValueError(f"The box must lie inside the picture, {first.width} by {first.height}")
    parts = [first.crop(tuple(round(v) for v in box))]
    for path in renders:
        with Image.open(path) as opened:
            im = opened.convert("RGB")
        if abs(first.width / first.height - im.width / im.height) > 0.02 * first.width / first.height:
            raise ValueError(f"{path} has other proportions than the picture, so it does not show the same view")
        scale = im.width / first.width, im.height / first.height
        parts.append(im.crop(tuple(round(v * scale[k % 2]) for k, v in enumerate(box))))
    height = max(1, round(width * (bottom - top) / (right - left)))
    sheet = Image.new("RGB", (len(parts) * (width + 8) - 8, height), "white")
    for k, part in enumerate(parts):
        sheet.paste(part.resize((width, height), Image.LANCZOS), (k * (width + 8), 0))
    sheet.save(out)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    todo = cli.add_subparsers(dest="what", required=True)
    camera = todo.add_parser("camera")
    for name in ("marks", "picture", "out"):
        camera.add_argument(name, type=Path)
    pair = todo.add_parser("compare")
    for name in ("picture", "render", "out"):
        pair.add_argument(name, type=Path)
    part = todo.add_parser("zoom", help="one part of the picture beside the same part of each render")
    for name in ("picture", "box", "out"):
        part.add_argument(name, type=str if name == "box" else Path)
    part.add_argument("renders", type=Path, nargs="+")
    args = cli.parse_args()
    if args.what == "zoom":
        zoom(args.picture, [float(v) for v in args.box.split(",")], args.out, args.renders)
        return
    if args.what == "compare":
        compare(args.picture, args.render, args.out)
        return
    from PIL import Image, ImageOps
    with Image.open(args.picture) as picture:
        size = ImageOps.exif_transpose(picture).size
    given = json.loads(args.marks.read_text())
    marks = given["marks"]
    found = find_camera([m["xyz"] for m in marks], [m["pixel"] for m in marks], size, given.get("lens"))
    args.out.write_text(json.dumps(found, indent=1))
    x, y, z = found["location"]
    print(f"The camera stands at x {x:.2f}, y {y:.2f}, z {z:.2f} m, azimuth {found['azimuth']:.1f}, elevation "
          f"{found['elevation']:.1f}, roll {found['roll']:.1f}, lens {found['lens']:.1f} mm. The place is good to about {found['doubt_m']:.2f} m.")
    print("Each mark misses by", ", ".join(f"{e:.0f}" for e in found["each_px"]), "pixels.")
    for warning in found["warnings"]:
        print("WARNING:", warning + ".")


if __name__ == "__main__":
    main()
