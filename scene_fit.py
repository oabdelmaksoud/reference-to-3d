"""Find the camera of a picture together with the sizes and places that nobody measured.

    python scene_fit.py marks.json photo.jpg camera.json

A picture taken inside a scene shows many corners whose place you do not know, but whose shape you do: a table
is a box, a shelf stands on the floor. Name what is unknown and the marks settle it together with the camera:

    {"guess": {"table_w": 1.2, "table_d": 0.7, "table_h": 0.45},
     "things": {"table": {"at": [0.1, 1.5], "turn": 0}},
     "marks": [{"thing": "table", "xyz": ["table_w", 0, "table_h"], "pixel": [2101, 1077]},
               {"xyz": [null, "back", 0], "pixel": [900, 610]}]}

A number is known. A name is one unknown shared by every mark that uses it; "-name" is its opposite. null is
unknown for this mark alone, for a spot somewhere along an edge. A thing stands on the floor at an unknown
place and turn, and its marks are given in its own axes. With "fixed": true its place and turn are as given: do this
for one thing, or give marks that belong to none, since otherwise the whole scene may slide and turn as one.
Know at least one real size, or nothing sets the scale.
"stand": [x, y, z] says roughly where the photographer was; without it all sides are tried. "lens" fixes the lens, as in scene_view.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Sequence, Set, Tuple

import numpy as np

from scene_view import LENS_LIMITS, _camera, to_pixels

START_LENSES = (13.0, 18.0, 26.0, 50.0)
START_DOWN = (0.0, 20.0, 40.0)
START_TURNS = (0.0, 60.0, -60.0, 120.0, -120.0, 180.0)
LOOSE = 2.0      # metres by which a guess may be off before it costs as much as ten pixels
UNSURE = 0.15    # share by which a size may be in doubt before there is a warning
GROSS = 6.0      # pixels: beyond this a mark pulls less and less, so one wrong mark cannot bend the rest


class Problem(NamedTuple):
    names: List[str]
    start: np.ndarray
    place: Callable[[np.ndarray], np.ndarray]


def _problem(given: Dict[str, Any]) -> Problem:
    guess, things, marks = dict(given.get("guess", {})), given.get("things", {}), given["marks"]
    values: Dict[str, float] = {k: float(v) for k, v in guess.items()}
    held = {name for name, thing in things.items() if thing.get("fixed")}
    for name, thing in things.items():
        if name in held:
            continue
        values.update({f"{name}.x": float(thing["at"][0]), f"{name}.y": float(thing["at"][1]), f"{name}.turn": float(thing.get("turn", 0))})
    terms = []
    for k, mark in enumerate(marks):
        if mark.get("thing") is not None and mark["thing"] not in things:
            raise ValueError(f"Mark {k + 1} belongs to {mark['thing']!r}, which is not among the things")
        row = []
        for axis, value in enumerate(mark["xyz"]):
            if value is None:
                name = f"mark{k + 1}.{'xyz'[axis]}"
                values[name] = float(mark.get("near", [0.0, 0.0, 0.0])[axis])
                row.append((1.0, name))
            elif isinstance(value, str):
                name = value.lstrip("-")
                if name not in guess:
                    raise ValueError(f"Mark {k + 1} uses {name!r}, which has no guess")
                row.append((-1.0 if value.startswith("-") else 1.0, name))
            else:
                row.append((float(value), None))
        terms.append(row)
    names = list(values)
    index = {name: k for k, name in enumerate(names)}

    def place(v: np.ndarray) -> np.ndarray:
        points = np.array([[f if name is None else f * v[index[name]] for f, name in row] for row in terms])
        for name in things:
            mine = [k for k, mark in enumerate(marks) if mark.get("thing") == name]
            if mine:
                x, y, turned = ((*things[name]["at"], things[name].get("turn", 0)) if name in held
                                else (v[index[f"{name}.{part}"]] for part in ("x", "y", "turn")))
                a = np.radians(turned)
                turn = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
                points[mine] = points[mine] @ turn + (x, y, 0)
        return points
    return Problem(names, np.array([values[n] for n in names]), place)


def _descend(off: Callable[[np.ndarray], np.ndarray], start: np.ndarray, rounds: int) -> Tuple[float, np.ndarray]:
    best, miss, damp = start, off(start), 1e-2
    for _ in range(rounds):
        slope = np.stack([(off(best + 1e-5 * e) - miss) / 1e-5 for e in np.eye(len(best))], axis=1)
        square = slope.T @ slope
        trial = best - np.linalg.lstsq(square + damp * np.diag(np.diag(square) + 1e-9), slope.T @ miss, rcond=None)[0]
        now = off(trial)
        if now @ now < miss @ miss:
            done = miss @ miss - now @ now < 1e-8 * (miss @ miss)
            best, miss, damp = trial, now, damp / 4
            if done:
                break
        else:
            damp *= 6
            if damp > 1e10:
                break
    return float(miss @ miss), best


def _unsettled(off: Callable[[np.ndarray], np.ndarray], v: np.ndarray, names: Sequence[str], sizes: Set[str], lens_known: bool,
               miss: float, wide: float) -> List[str]:
    """Return the sizes, and the lens, that could be more than ``UNSURE`` off although the marks fit.

    Where the scene as a whole lies is not asked, since it may be free.
    """
    slope = np.stack([(off(v + 1e-5 * e) - off(v - 1e-5 * e)) / 2e-5 for e in np.eye(len(v))], axis=1)
    length = np.maximum(np.linalg.norm(slope, axis=0), 1e-9)
    _, strong, ways = np.linalg.svd(slope / length, full_matrices=False)
    doubt = np.sqrt(((ways / np.maximum(strong, 1e-7)[:, None]) ** 2).sum(axis=0)) / length * miss
    out = [n for n, value, d in zip(names, v[7:], doubt[7:]) if n in sizes and d > UNSURE * max(abs(value), 0.1 * wide)]
    return out + (["the lens"] if not lens_known and doubt[6] > UNSURE else [])


def _extent(points: np.ndarray) -> Tuple[np.ndarray, float]:
    low, high = points.min(axis=0), points.max(axis=0)
    return (low + high) / 2, max(float(np.linalg.norm(high - low)), 0.5)


def fit(given: Dict[str, Any], size: Sequence[int]) -> Dict[str, Any]:
    """Return the camera as scene_view.find_camera() does, plus ``found``: every unknown by name."""
    problem = _problem(given)
    pixels = np.array([m["pixel"] for m in given["marks"]], float)
    unknown = len(problem.names) + (6 if given.get("lens") else 7)
    if given.get("lens") is not None and not LENS_LIMITS[0] <= given["lens"] <= LENS_LIMITS[1]:
        raise ValueError(f"The lens must be between {LENS_LIMITS[0]:.0f} and {LENS_LIMITS[1]:.0f} mm")
    if 2 * len(pixels) < unknown + 2:
        raise ValueError(f"{len(pixels)} marks cannot settle {unknown} unknowns. Add marks or measure something")
    lens, stand = given.get("lens"), given.get("stand")
    middle, wide = _extent(problem.place(problem.start))
    pin = 0.0 if stand is None else 2 / LOOSE
    spots = {turn: np.array([middle[0] + 1.5 * wide * np.sin(np.radians(turn)), middle[1] - 1.5 * wide * np.cos(np.radians(turn)), max(middle[2], 1.2)])
             if stand is None else np.asarray(stand, float) for turn in START_TURNS}
    stand = spots[0.0]

    def camera(v: np.ndarray) -> Dict[str, Any]:
        full = np.array([*v[:6], np.log(lens) if lens else np.clip(v[6], *np.log(LENS_LIMITS))])
        full[3:6] = full[3:6] * 10.0
        return _camera(size, full)

    trusted = np.ones(len(pixels), dtype=bool)

    def off(v: np.ndarray, pull: float = 1.0) -> np.ndarray:
        gap = np.nan_to_num(to_pixels(camera(v), problem.place(v[7:])) - pixels, nan=4.0 * size[0])
        far = np.linalg.norm(gap, axis=1, keepdims=True)
        gap = gap * np.sqrt(2 * GROSS * np.maximum(far, GROSS) - GROSS ** 2) / np.maximum(far, GROSS)
        return np.concatenate([(gap * trusted[:, None]).ravel(), pull * (v[7:] - problem.start) * 10 / LOOSE * firmness, pull * pin * (v[:3] - stand)])

    firmness = np.array([0.02 if n.endswith(".turn") else 0.2 for n in problem.names])
    lenses = (lens,) if lens else START_LENSES
    starts = [np.array([*spots[turn], turn / 10, down / 10, 0.0, np.log(f), *problem.start])
              for turn in START_TURNS for f in lenses for down in START_DOWN]
    rough = sorted((_descend(off, v, 25) for v in starts), key=lambda r: r[0])[:3]
    # The guesses lead the way there, and then let go, so that only the marks decide.
    close = (_descend(off, r[1], 200)[1] for r in rough)
    _, v = min((_descend(lambda v: off(v, 0.005), v, 200) for v in close), key=lambda r: r[0])

    def misses(v: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.nan_to_num(to_pixels(camera(v), problem.place(v[7:])) - pixels, nan=4.0 * size[0]), axis=1)
    # Leave out marks that are plainly wrong, worst first, as long as the others still settle everything.
    for _ in range(max(0, min(len(pixels) // 5, (2 * len(pixels) - unknown - 2) // 2))):
        each = misses(v)
        worst = int(np.where(trusted, each, 0).argmax())
        if each[worst] <= max(2 * GROSS, 4 * float(np.median(each[trusted]))):
            break
        trusted[worst] = False
        v = _descend(lambda v: off(v, 0.005), v, 200)[1]
    cam, each = camera(v), misses(v)
    warnings = [f"Mark {k + 1} misses by {e:.0f} pixels{'' if trusted[k] else ' and was left out'}: check its place and pixel"
                for k, e in enumerate(each) if e > 2 * GROSS]
    unsure = _unsettled(lambda v: off(v, 0.0), v, problem.names, set(given.get("guess", {})), bool(lens), max(float(np.sqrt((each[trusted] ** 2).mean())), size[0] / 2000), wide)
    if unsure:
        warnings.append(f"The marks do not settle {', '.join(unsure)}. Measure one real size, or add marks that are nearer or farther than the rest")
    return dict(location=[round(float(c), 4) for c in cam["location"]], azimuth=float((cam["azimuth"] + 180) % 360 - 180),
                elevation=float(cam["elevation"]), roll=float(cam["roll"]), lens=cam["lens"], picture=[int(s) for s in size],
                miss_px=round(float(np.sqrt((each ** 2).mean())), 2), each_px=[round(float(e), 1) for e in each],
                found={n: round(float(c), 4) for n, c in zip(problem.names, v[7:])}, warnings=warnings)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("marks", "picture", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    from PIL import Image, ImageOps
    with Image.open(args.picture) as picture:
        size = ImageOps.exif_transpose(picture).size
    done = fit(json.loads(args.marks.read_text()), size)
    args.out.write_text(json.dumps(done, indent=1))
    print("Camera at", done["location"], f"lens {done['lens']:.1f} mm, elevation {done['elevation']:.1f}, roll {done['roll']:.1f}")
    print("Found:", ", ".join(f"{k} {v:g}" for k, v in done["found"].items()))
    print(f"The marks miss by {done['miss_px']:.1f} pixels:", ", ".join(f"{e:g}" for e in done["each_px"]))
    for warning in done["warnings"]:
        print("WARNING:", warning + ".")


if __name__ == "__main__":
    main()
