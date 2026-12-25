"""Find what the photos of a scan did not show well, and where to take the next ones.

    python3 scan_plan.py scan.glb scan_photos.json            # both made by photo_scan.py
    python3 scan_plan.py scan.glb scan_photos.json --photos 40

A scan is only as complete as its photos: a place that fewer than four of them see at a fair angle comes out rough or
closed over. This writes scan_plan.png, with those places in red, and scan_plan.json, with a spot to stand for each new
photo. Put the new photos into the same folder as the first ones, and scan again under a new name.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from glb_shape import limits, parts_of, spread
from pieces import read_glb
from shape_solver import nearest

ENOUGH = 4            # photos that have to see a place well
WANTED = 8            # and as many are planned, since not every photo turns out well
HALF_VIEW = 32.0      # degrees from the middle of a photo to its edge, about that of a phone
SLANT = 0.2           # sine of the flattest angle that still counts as seen well
CELLS = 420
SLACK = 0.004         # in sizes of the object
SPOTS = 24_000
SIDES = ("front", "front left", "left", "back left", "back", "back right", "right", "front right")  # for one who faces it


class Watcher:
    """Tells what a camera sees of an object of size 1 around the origin."""

    def __init__(self, dense: np.ndarray, spots: np.ndarray, ways: np.ndarray) -> None:
        self.dense, self.spots, self.ways = dense, spots, ways

    def sees(self, eye: np.ndarray, toward: np.ndarray) -> np.ndarray:
        ahead = toward / np.linalg.norm(toward)
        side = np.cross(ahead, [0, 0, 1.0] if abs(ahead[2]) < 0.99 else [0, 1.0, 0])
        side /= np.linalg.norm(side)
        up = np.cross(side, ahead)
        # from far away the object fills less of the photo, and needs no more than that part of it
        half = min(np.tan(np.radians(HALF_VIEW)), 0.9 / max(float(np.linalg.norm(eye)), 0.01))
        zoom = CELLS / 2 / half

        def cells(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            away = (points - eye) @ ahead
            near = np.maximum(away, 0.02)
            i, j = ((points - eye) @ side / near * zoom + CELLS / 2).astype(int), (CELLS / 2 - (points - eye) @ up / near * zoom).astype(int)
            inside = (away > 0.02) & (i >= 0) & (i < CELLS) & (j >= 0) & (j < CELLS)
            return j[inside] * CELLS + i[inside], away[inside], inside
        front = np.full(CELLS * CELLS, np.inf)
        at, away, _ = cells(self.dense)
        np.minimum.at(front, at, away)
        at, away, inside = cells(self.spots)
        seen = np.zeros(len(self.spots), bool)
        seen[inside] = away < front[at] + SLACK + 2 * half / CELLS * away
        line = eye - self.spots
        return seen & (np.einsum("nj,nj->n", line, self.ways) > SLANT * np.linalg.norm(line, axis=1))


def plan(scan: Path, photos: Sequence[Dict[str, Any]], count: int, stands: bool = False) -> Dict[str, Any]:
    """Return how well the photos cover the scan and where to take ``count`` more. Lengths are those of the scan.

    With ``stands`` the object cannot be turned over, and no place below its foot is planned.
    """
    parts = parts_of(read_glb(scan))
    low, high = limits(parts)
    middle, size = (low + high) / 2, float((high - low).max())
    dense = (spread(parts, 900_000, 1)[0] - middle) / size
    spots, ways, _ = spread(parts, SPOTS, 2)
    spots = (spots - middle) / size
    watcher = Watcher(dense, spots, ways)
    have = np.zeros(len(spots), int)
    for photo in photos:
        have += watcher.sees((np.array(photo["eye"]) - middle) / size, np.array(photo["toward"]))
    weak, rng = np.flatnonzero(have < ENOUGH), np.random.default_rng(0)
    tries: List[Tuple[np.ndarray, np.ndarray]] = []
    if len(weak) and count:
        for k in rng.choice(weak, 12 * max(count, 20)):
            way = ways[k] + rng.normal(0, 0.45, 3)
            eye = spots[k] + way / np.linalg.norm(way) * rng.uniform(0.35, 0.6)
            tries.append((eye, spots[k] - eye))
        foot = (low[2] - middle[2]) / size
        tries = [t for t in tries if not stands or t[0][2] > foot + 0.05]
    if tries:
        free = nearest(dense[::25], np.array([t[0] for t in tries]))[0] > 0.2
        tries = [t for t, is_free in zip(tries, free) if is_free]
    chosen: List[int] = []
    after = have.copy()
    if tries:
        views = np.array([watcher.sees(*t) for t in tries])
        need = np.maximum(WANTED - have, 0) * (have < ENOUGH)
        while len(chosen) < count:
            gain = (views & (need > 0)).sum(axis=1)
            gain[chosen] = 0
            if gain.max() < 3:
                break
            chosen.append(int(gain.argmax()))
            need = np.maximum(need - views[chosen[-1]], 0)
        after = have + views[chosen].sum(axis=0) if chosen else have
    return dict(
        seen_well_percent=round(100 * float((have >= ENOUGH).mean()), 1), after_new_photos_percent=round(100 * float((after >= ENOUGH).mean()), 1),
        never_seen_percent=round(100 * float((have == 0).mean()), 1), photos=len(photos),
        new_photos=[_spot(*tries[k], middle, size, low[2], high[2]) for k in chosen], weak=(spots[weak] * size + middle).tolist())


def _spot(eye: np.ndarray, toward: np.ndarray, middle: np.ndarray, size: float, foot: float, top: float) -> Dict[str, Any]:
    look = eye + toward
    at = 100 * np.clip(((look * size + middle)[2] - foot) / max(top - foot, 1e-9), 0, 1)
    over = "turn it over or lift it: " if (eye * size + middle)[2] < foot else ""
    flat = float(np.degrees(np.arctan2(-toward[0], toward[1]))) % 360
    around = SIDES[int((flat + 22.5) // 45) % 8]
    rise = float(np.degrees(np.arcsin(np.clip(-toward[2] / np.linalg.norm(toward), -1, 1))))
    tilt = "level" if abs(rise) < 12 else f"{abs(rise):.0f} degrees {'above' if rise > 0 else 'below'}"
    return dict(eye=(eye * size + middle).round(5).tolist(), look=(look * size + middle).round(5).tolist(),
                say=f"{over}from its {around}, {tilt}, {100 * np.linalg.norm(toward):.0f}% of its size away, aimed at {at:.0f}% of its height")


def picture(scan: Path, found: Dict[str, Any], path: Path) -> None:
    """Draw the scan from four sides and below, with the weak places in red."""
    from PIL import Image, ImageDraw
    from shape_solver import camera_axes
    parts = parts_of(read_glb(scan))
    low, high = limits(parts)
    middle, size, side = (low + high) / 2, float((high - low).max()), 420
    points, ways, _ = spread(parts, 700_000, 3)
    points = (points - middle) / size
    weak = (np.array(found["weak"]).reshape(-1, 3) - middle) / size
    tiles = []
    for label, around, up in (("front", 0, 10), (SIDES[2], 90, 10), ("back", 180, 10), (SIDES[6], 270, 10), ("from below", 0, -60), ("from above", 0, 70)):
        out, right, top = camera_axes(*np.radians([around, up, 0.0]))[0]

        def cells(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return tuple(np.clip(((v / 1.35 + 0.5) * side).astype(int), 0, side - 1) for v in (p @ right, -(p @ top)))
        tile, front = np.full((side, side, 3), 245, np.uint8), np.full((side, side), -np.inf)
        i, j = cells(points)
        order = np.argsort(points @ out)
        tile[j[order], i[order]] = (90 + 130 * np.clip(ways @ out, 0, 1))[order, None]
        np.maximum.at(front, (j, i), points @ out)
        if len(weak):
            i, j = cells(weak)
            seen = weak @ out > front[j, i] - 0.01
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    tile[np.clip(j[seen] + dj, 0, side - 1), np.clip(i[seen] + di, 0, side - 1)] = (220, 40, 30)
        named = Image.fromarray(tile)
        ImageDraw.Draw(named).text((10, 8), label, fill=(20, 20, 20))
        tiles.append(np.asarray(named))
    Image.fromarray(np.concatenate([np.concatenate(tiles[:3], axis=1), np.concatenate(tiles[3:], axis=1)])).save(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("scan", type=Path)
    cli.add_argument("photos_json", type=Path, help="where the photos were taken: photo_scan.py writes it beside the scan")
    cli.add_argument("--photos", type=int, default=40, help="how many new photos to plan at most (default: %(default)s)")
    cli.add_argument("--stands", action="store_true", help="the object cannot be lifted or turned over")
    args = cli.parse_args(argv)
    try:
        photos = json.loads(args.photos_json.read_text())["photos"]
        found = plan(args.scan, photos, max(args.photos, 0), args.stands)
        drawn, listed = (args.scan.with_name(args.scan.stem + "_plan" + end) for end in (".png", ".json"))
        picture(args.scan, found, drawn)
        found.pop("weak")
        listed.write_text(json.dumps(found, indent=1))
    except FileNotFoundError as problem:
        print(f"ERROR: {problem.filename} is missing. photo_scan.py writes the places of the photos beside the scan", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return 1
    print(f"{found['seen_well_percent']}% of the scan was seen well, by {ENOUGH} photos or more; {found['never_seen_percent']}% by none.")
    if found["new_photos"]:
        print(f"{len(found['new_photos'])} more photos would bring it to {found['after_new_photos_percent']}%. Red in {drawn} shows where they are needed, and which side is called its front. Take them")
        for spot in found["new_photos"][:12]:
            print("  -", spot["say"])
        if len(found["new_photos"]) > 12:
            print(f"  and {len(found['new_photos']) - 12} more in {listed}")
        print("Places inside a closed form, or where the scan has closed a gap that is open in reality, do not show up here.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
