"""Calculate the shape of a finished model from its pictures: every part moves, turns, stretches and bends until the
outlines match, and the angle each picture was drawn from is found on the way.

    python3 KIT/shape_fit.py out/v03/model.glb out/v03/fitted.glb --sheet sheet.jpg --grid 2x4
    python3 KIT/shape_fit.py model.glb fitted.glb --pictures front.png side.png --angles 0,90
    python3 KIT/shape_fit.py model.glb fitted.glb --reuse old_fit.json      # the same parts again, with other materials

Next to fitted.glb it writes fitted_fit.json (for studio.py --fit), fitted_fit.png (outlines before and after) and says
which parts to rebuild. Pieces, names, materials and textures stay. See docs/ACCURACY.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from glb_shape import Part, as_large_as, host_of, limits, parts_of, reshape, spread
from mask_tools import close_gaps, overlap, patches
from pieces import Glb, read_glb, write_glb
from shape_solver import FIELD, PIXELS, Motion, Solver, View, nearest

POINTS = 300_000
FIBER_POINTS = 90_000
TRIM = 0.16         # a part smaller than this share of the model is trim: it goes along with what it sits on
LYING = 0.7         # so does a part with this share of its surface close to a larger one, such as a strip or a belt
CLOSE = 0.012
SLID = 0.007       # a part of the same piece, or a small one, that slides this far off a larger one is fixed to it
SMALL = 0.35
START_UP, START_FAR = 6.0, 5.0  # sheets are mostly drawn from a little above, with little perspective
APART = 30.0        # two outlines from nearer directions, or from opposite ones, say the same
CLEARLY = 0.01      # overlap by which one way round must beat the other
STRETCHED, SQUEEZED, MOVED = 1.5, 0.6, 0.12
FAR_OFF = 25.0      # degrees between where a picture should be drawn from and where it seems to be
SAME = 0.01
MATCHES = 0.95      # a model this close needs no fit
UNLIKE = 0.8        # pictures that agree less than this with the fitted model show something else


class Target(NamedTuple):
    """One picture: the outline as a square mask, the direction it should be seen from, and its number."""
    outline: np.ndarray
    azimuth: float
    number: int
    per_unit: float = 1.0                     # pixels of the picture per size of the model
    zero: Tuple[float, float] = (0.0, 0.0)    # the pixel that the middle of the square mask shows
    drawn: Tuple[int, int] = (0, 0)           # width and height of the object, in pixels
    picture: Tuple[int, int] = (0, 0)         # width and height of the whole picture


class Frame(NamedTuple):
    middle: np.ndarray
    size: float


# --- The model ----------------------------------------------------------------------------------------------------------

def hosts(parts: Sequence[Part], points: np.ndarray, owner: np.ndarray, frame: Frame) -> np.ndarray:
    """Return for every part the one it moves with: itself, or for trim and fibers the part it sits on."""
    names, lead = [p.name for p in parts], np.arange(len(parts))
    solid = [k for k in range(len(parts)) if not parts[k].fibers and (owner == k).any()] or sorted({int(k) for k in owner})
    rng = np.random.default_rng(0)
    some = {k: points[rng.permutation(np.flatnonzero(owner == k))[:1500]] for k in solid}
    extent = {k: float(np.linalg.norm(np.ptp(points[owner == k], axis=0))) for k in solid}
    area = np.bincount(owner, minlength=len(parts))
    order = sorted(solid, key=lambda k: -area[k])
    free: List[int] = []
    for k in order:
        larger = [j for j in free if area[j] > 1.5 * area[k]] or free
        if larger:
            share = {j: float((nearest(some[j], some[k])[0] < CLOSE).mean()) for j in larger}
            own = [j for j in larger if parts[j].piece == parts[k].piece and share[j] > 0.2]
            best = max(own or larger, key=lambda j: share[j])
            if extent[k] < TRIM or share[best] > LYING:
                if share[best] == 0:
                    best = min(larger, key=lambda j: float(np.percentile(nearest(some[j], some[k])[0], 10)))
                lead[k] = best
                continue
        free.append(k)
    for k, part in enumerate(parts):
        if k in solid:
            continue
        host = names.index(host_of(part.name, names) or part.name)
        if host not in solid:  # it has no surface or no part of its name: it goes with what is nearest
            sample = (part.points[::max(1, len(part.points) // 500)] - frame.middle) / frame.size
            host = min(solid, key=lambda j: float(np.median(nearest(some[j], sample)[0])))
        lead[k] = lead[host]
    return lead


def cloud(parts: Sequence[Part], frame: Frame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return points on the model in the solver's box, their part, and the part each part goes along with.

    Of loose fibers only the dense fuzz counts: a picture's outline runs there, not along the longest hair.
    """
    full = [k for k, p in enumerate(parts) if len(p.faces)]
    solid = [k for k in full if not parts[k].fibers] or full
    points, _, owner = spread([parts[k] for k in solid], POINTS)
    points, owner = (points - frame.middle) / frame.size, np.array(solid)[owner]
    lead = hosts(parts, points, owner, frame)
    loose = [k for k in full if k not in solid]
    if loose:
        fuzz, _, whose = spread([parts[k] for k in loose], FIBER_POINTS, seed=3)
        fuzz, whose = (fuzz - frame.middle) / frame.size, np.array(loose)[whose]
        far = nearest(points[::10], fuzz)[0]
        usual = {k: np.percentile(far[whose == k], 95) for k in np.unique(whose)}
        dense = far < 0.6 * np.array([usual[k] for k in whose])
        points, owner = np.concatenate([points, fuzz[dense]]), np.concatenate([owner, whose[dense]])
    return points, owner, lead


# --- The pictures -------------------------------------------------------------------------------------------------------

def angles_from(text: Optional[str], count: int) -> List[Optional[float]]:
    """Return the direction of every picture; "-" leaves one out. Without a text they go round in equal steps."""
    if not text:
        return [360.0 * i / count for i in range(count)]
    found = [None if t.strip() == "-" else float(t) for t in text.split(",")]
    if len(found) != count:
        raise ValueError(f"--angles names {len(found)} directions for {count} pictures")
    return found


def framed(masks: Sequence[np.ndarray], azimuths: Sequence[float], numbers: Sequence[int], points: np.ndarray, one_scale: bool) -> List[Target]:
    """Bring every mask to the solver's scale and place: as large and where the model appears from there."""
    boxes, spots = [], []
    for mask, azimuth, number in zip(masks, azimuths, numbers):
        ys, xs = np.nonzero(mask)
        if len(ys) < 50:
            raise ValueError(f"no object found in picture {number + 1}")
        if min(xs.min(), ys.min()) == 0 or xs.max() == mask.shape[1] - 1 or ys.max() == mask.shape[0] - 1:
            print(f"NOTE: picture {number + 1} touches the edge of its frame. If it is cut off there, leave it out: --angles with a -", file=sys.stderr)
        boxes.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        flat = Solver(points[::40], np.zeros(len(points[::40]), int), [View(azimuth, START_UP, 0.0, START_FAR)], [np.ones((8, 8), bool)], move=False, bend=False)
        seen = flat.project(points[::40].astype(np.float32), 0)[0]
        spots.append((seen.min(axis=0), seen.max(axis=0)))
    scale = np.array([np.linalg.norm(hi - lo) / np.hypot(b[2] - b[0], b[3] - b[1]) for b, (lo, hi) in zip(boxes, spots)])
    scale = np.full(len(scale), np.median(scale)) if one_scale else scale
    # The model may be too short: what the pictures show must still fit in.
    widest = np.array([max(b[2] - b[0], b[3] - b[1]) for b in boxes]) * scale
    scale = scale * min(1.0, 0.94 * FIELD / widest.max())
    out = []
    for mask, box, (lo, hi), each, azimuth, number in zip(masks, boxes, spots, scale, azimuths, numbers):
        middle = np.array([box[0] + box[2], box[1] + box[3]]) / 2
        at = ((np.arange(PIXELS) + 0.5) / PIXELS - 0.5) * FIELD
        out.append(Target(_resampled(mask, (at - (lo[0] + hi[0]) / 2) / each + middle[0], (at - (lo[1] + hi[1]) / 2) / each + middle[1], FIELD / PIXELS / each), azimuth, number, float(1 / each),
                          tuple(middle - (lo + hi) / 2 / each), (int(box[2] - box[0]), int(box[3] - box[1])), mask.shape[::-1]))
    return out


def _resampled(mask: np.ndarray, x: np.ndarray, y: np.ndarray, step: float) -> np.ndarray:
    """Read a mask at rows y and columns x, each pixel averaged over ``step`` pixels of the mask."""
    total = np.pad(np.cumsum(np.cumsum(mask, axis=0, dtype=float), axis=1), ((1, 0), (1, 0)))
    h, w = mask.shape
    half = max(step, 1.0) / 2
    y0, y1, x0, x1 = (np.clip(np.round(a).astype(int), 0, n) for a, n in ((y - half, h), (y + half, h), (x - half, w), (x + half, w)))
    y1, x1 = np.maximum(y1, np.minimum(y0 + 1, h)), np.maximum(x1, np.minimum(x0 + 1, w))
    inside = total[np.ix_(y1, x1)] - total[np.ix_(y0, x1)] - total[np.ix_(y1, x0)] + total[np.ix_(y0, x0)]
    return inside > 0.5 * np.maximum(np.outer(y1 - y0, x1 - x0), 1)


# --- The calculation ----------------------------------------------------------------------------------------------------

def shown(solver: Solver, points: np.ndarray) -> List[np.ndarray]:
    """Return the outline that a cloud of points makes in every view."""
    out = []
    for v in range(len(solver.views)):
        at = np.floor((solver.project(points.astype(np.float32), v)[0] / FIELD + 0.5) * PIXELS).astype(int)
        at = at[((at >= 0) & (at < PIXELS)).all(axis=1)]
        hit = np.zeros((PIXELS, PIXELS), bool)
        hit[at[:, 1], at[:, 0]] = True
        out.append(close_gaps(hit) | hit)
    return out


def scores(solver: Solver, points: np.ndarray, targets: Sequence[Target]) -> List[float]:
    return [overlap(a, t.outline) for a, t in zip(shown(solver, points), targets)]


def find_cameras(points: np.ndarray, targets: Sequence[Target], way: int = 1) -> Solver:
    """Find where every picture was taken from, for a shape that stays as it is."""
    views = [View(way * t.azimuth, START_UP, 0.0, START_FAR) for t in targets]
    return Solver(points, np.zeros(len(points), int), views, [t.outline for t in targets], move=False, bend=False).run((150,))


def fit_shape(points: np.ndarray, unit: np.ndarray, targets: Sequence[Target], way: int, bend: bool) -> Solver:
    views = [View(way * t.azimuth, START_UP, 0.0, START_FAR) for t in targets]
    return Solver(points, unit, views, [t.outline for t in targets], bend=bend).run()


def slipped(parts: Sequence[Part], points: np.ndarray, owner: np.ndarray, lead: np.ndarray, now: np.ndarray) -> Dict[int, int]:
    """Return which moving parts slid off a larger one that they touch and belong to, with that one."""
    solid = np.flatnonzero(~np.isin(owner, [k for k, p in enumerate(parts) if p.fibers]))
    some = np.random.default_rng(0).permutation(solid)[:50000]
    unit, area, out = lead[owner], np.bincount(lead[owner], minlength=len(parts)), {}
    for k in np.unique(unit[some]):
        own, others = some[unit[some] == k], some[area[unit[some]] > area[k]]
        if len(own) < 20 or not len(others):
            continue
        far, at = nearest(points[others], points[own])
        near = far < CLOSE
        if near.sum() < 8:
            continue
        host = int(np.bincount(unit[others[at[near]]]).argmax())
        near &= unit[others[at]] == host
        a, b = own[near], others[at[near]]
        slid = np.linalg.norm((now[a] - now[b]) - (points[a] - points[b]), axis=1)
        belongs = parts[k].piece == parts[host].piece or np.linalg.norm(np.ptp(points[own], axis=0)) < SMALL
        if belongs and np.percentile(slid, 75) > SLID:
            out[int(k)] = host
    return out


def moved(solver: Solver, points: np.ndarray, unit: np.ndarray) -> np.ndarray:
    return Motion(solver.motion())(points, np.searchsorted(solver.names, unit))


def which_way(points: np.ndarray, targets: Sequence[Target], turn: int = 0) -> Tuple[int, Solver]:
    """Return 1 if the pictures go round toward the model's +X side, -1 if the other way, and the cameras."""
    if turn or all(t.azimuth % 180 == 0 for t in targets):
        return turn or 1, find_cameras(points, targets, turn or 1)
    tried = {way: find_cameras(points, targets, way) for way in (1, -1)}
    worth = {way: float(np.mean(scores(s, points, targets))) for way, s in tried.items()}
    best = -1 if worth[-1] > worth[1] + CLEARLY else 1
    if abs(worth[1] - worth[-1]) < CLEARLY:
        print("NOTE: both ways round fit equally well, so the pictures are taken to turn toward the model's +X side. Pass --turn -1 if not", file=sys.stderr)
    return best, tried[best]


def directions(targets: Sequence[Target]) -> int:
    """Count the directions that tell something new: an outline from behind is the one from the front, mirrored."""
    kept: List[float] = []
    for t in targets:
        if all(min((t.azimuth - k) % 180, (k - t.azimuth) % 180) >= APART for k in kept):
            kept.append(t.azimuth)
    return len(kept)


def held_out(count: int) -> List[List[int]]:
    """Return which views to leave out in each trial, so that the rest still shows the object from different sides."""
    if count >= 6:
        return [[count * 3 // 8, count * 6 // 8], [count // 8, count * 4 // 8]]
    return [[k] for k in range(count)][1:3] if count >= 4 else []


def trial(points: np.ndarray, unit: np.ndarray, targets: Sequence[Target], way: int, bend: bool) -> Optional[Tuple[float, float]]:
    """Fit without some views and return how well those are met before and after. None if there are too few views."""
    before, after = [], []
    for out in held_out(len(targets)):
        rest, hidden = [t for i, t in enumerate(targets) if i not in out], [targets[i] for i in out]
        if directions(rest) < 2:
            continue
        shaped = moved(fit_shape(points, unit, rest, way, bend), points, unit)
        before += scores(find_cameras(points, hidden, way), points, hidden)
        after += scores(find_cameras(shaped, hidden, way), shaped, hidden)
    return (float(np.mean(before)), float(np.mean(after))) if before else None


# --- What to tell -------------------------------------------------------------------------------------------------------

def part_report(parts: Sequence[Part], points: np.ndarray, owner: np.ndarray, lead: np.ndarray, solver: Solver, frame: Frame,
                scale: float, shift: np.ndarray) -> List[Dict[str, Any]]:
    """Say for every part that moves by itself how far it went and how much it changed, and whether to rebuild it."""
    motion, rows = Motion(solver.motion()), []
    for k in np.unique(lead):
        own = points[owner == k]
        if not len(own):
            continue
        own = own[:4000]
        new, change = motion(own, np.full(len(own), int(np.searchsorted(solver.names, k))), slopes=True)
        new = (scale * (new * frame.size + frame.middle) + shift - frame.middle) / frame.size  # as it is in the file
        grown = np.linalg.svd(scale * change, compute_uv=False)
        most, least = float(np.percentile(grown[:, 0], 90)), float(np.percentile(grown[:, 2], 10))
        way = (new - own).mean(axis=0)
        wide = np.ptp(new, axis=0) / np.maximum(np.ptp(own, axis=0), 1e-6)
        reasons = []
        if most > STRETCHED:
            reasons.append(f"stretched up to {most:.1f} times")
        if least < SQUEEZED:
            reasons.append(f"squeezed to {least:.1f} of its size")
        if np.linalg.norm(way) > MOVED:
            reasons.append(f"moved by {100 * np.linalg.norm(way):.0f}% of the model's size")
        rows.append(dict(part=parts[k].name, piece=parts[k].piece, moved_mm=[round(float(v), 1) for v in 1000 * frame.size * way],
                         size_times=[round(float(v), 2) for v in wide], most_stretched=round(most, 2), most_squeezed=round(least, 2),
                         rebuild=" and ".join(reasons), carries=[parts[j].name for j in np.flatnonzero(lead == k) if j != k and not parts[j].fibers]))
    return sorted(rows, key=lambda r: (not r["rebuild"], -r["most_stretched"]))


def board(before: Sequence[np.ndarray], after: Sequence[np.ndarray], targets: Sequence[Target], path: Path) -> None:
    from PIL import Image, ImageDraw
    sheet = Image.new("RGB", (PIXELS * len(targets), PIXELS * 2), (248, 245, 240))
    draw = ImageDraw.Draw(sheet)
    for row, (label, shapes) in enumerate((("before", before), ("after", after))):
        for v, (mine, target) in enumerate(zip(shapes, targets)):
            cell = np.full((PIXELS, PIXELS, 3), (248, 245, 240), np.uint8)
            cell[mine & target.outline], cell[target.outline & ~mine], cell[mine & ~target.outline] = (190, 195, 195), (245, 95, 55), (25, 185, 195)
            sheet.paste(Image.fromarray(cell), (v * PIXELS, row * PIXELS))
            draw.text((v * PIXELS + 6, row * PIXELS + 6), f"picture {target.number + 1} {label}: {overlap(mine, target.outline):.3f}", fill=(30, 30, 30))
    sheet.save(path)


# --- The file -----------------------------------------------------------------------------------------------------------

def frame_of(parts: Sequence[Part]) -> Frame:
    low, high = limits(list(parts))
    solid = np.concatenate([p.points[::max(1, len(p.points) // 5000)] for p in parts if not p.fibers] or [parts[0].points])
    middle = (low + high) / 2
    round_ = 2 * float(np.linalg.norm(solid[:, :2] - middle[:2], axis=1).max())
    return Frame(middle, max(float(high[2] - low[2]), 0.85 * round_, 1e-9))


def signature(parts: Sequence[Part]) -> Dict[str, Any]:
    low, high = limits(list(parts))
    boxes = {p.name: [float(v) for f in (p.points.min, p.points.max) for v in f(axis=0)] for p in parts if not p.fibers and len(p.points)}
    return dict(parts=sorted(p.name for p in parts if not p.fibers), boxes=boxes, low=[float(v) for v in low], high=[float(v) for v in high])


def fitted_place(fit: Dict[str, Any], points: np.ndarray, name: str, names: Sequence[str] = ()) -> Tuple[np.ndarray, np.ndarray]:
    """Return where points of a part will be once the fit is applied, and the 3 x 3 change of space at each."""
    middle, size = np.array(fit["frame"]["middle"]), fit["frame"]["size"]
    new, slopes = points, np.tile(np.eye(3), (len(points), 1, 1))
    if fit["motion"]:
        unit = fit["units"].get(name, fit["units"].get(host_of(name, list(names) or list(fit["units"])) or ""))
        if unit is None:  # the builder joins or renames it later: it moves with the part that it will belong to
            at = (points.min(axis=0) + points.max(axis=0)) / 2
            boxes = {n: np.reshape(b, (2, 3)) for n, b in fit["model"]["boxes"].items() if n in fit["units"]}
            away = {n: (float(np.linalg.norm(at - np.clip(at, *b))), float(np.prod(np.ptp(b, axis=0)))) for n, b in boxes.items()}
            other = min(away, key=away.get)
            print(f"NOTE: the fit does not know {name}. It is painted as if it moved with {other}.")
            unit = fit["units"][other]
        new, slopes = Motion(fit["motion"])((points - middle) / size, np.full(len(points), unit), slopes=True)
        new = new * size + middle
    return new * fit["scale"] + np.array(fit["shift"]), slopes * fit["scale"]


def _marks(model: Glb) -> Dict[str, Any]:
    marks = model.doc.setdefault("asset", dict(version="2.0")).get("extras")
    return marks if isinstance(marks, dict) else {}


def apply_fit(model: Glb, fit: Dict[str, Any]) -> Glb:
    """Return the model in the shape that a fit found. Refuses a model whose parts or size are not those of the fit."""
    if _marks(model).get("shape_fit") == fit["id"]:
        return model  # it has this shape already
    parts = parts_of(model)
    now, then = signature(parts), fit["model"]
    if now["parts"] != then["parts"]:
        other = sorted(set(now["parts"]) ^ set(then["parts"]))
        raise ValueError(f"the parts of the model have changed since the fit ({', '.join(other[:6])}): run shape_fit.py again")
    size = fit["frame"]["size"]
    if max(abs(a - b) for e in ("low", "high") for a, b in zip(now[e], then[e])) > SAME * size:
        raise ValueError("the size of the model has changed since the fit: run shape_fit.py again")
    changed = [name for name, box in now["boxes"].items() if np.abs(np.subtract(box, then.get("boxes", {}).get(name, box))).max() > SAME * size]
    if changed:
        raise ValueError(f"the size or place of {', '.join(changed[:6])} has changed since the fit: run shape_fit.py again")
    times = fit.get("times", 1.0)
    if fit["motion"] is None and times == 1.0:
        return model
    motion, middle, units = fit["motion"] and Motion(fit["motion"]), np.array(fit["frame"]["middle"]), fit["units"]
    names = [p.name for p in parts]

    def change(points: np.ndarray, name: str) -> Tuple[np.ndarray, np.ndarray]:
        if motion is None:
            return points, np.tile(np.eye(3), (len(points), 1, 1))
        unit = units.get(name, units.get(host_of(name, names) or ""))
        if unit is None:
            raise ValueError(f"the fit does not know the part {name}: run shape_fit.py again")
        new, slopes = motion((points - middle) / size, np.full(len(points), unit), slopes=True)
        if len(slopes) and np.linalg.det(slopes).min() <= 0:
            raise ValueError(f"{name} would be turned inside out. Fit with --straight, or rebuild that part first")
        return new * size + middle, slopes
    out, _, _ = reshape(model, change, times=times)
    out.doc["asset"]["extras"] = {**_marks(out), "shape_fit": fit["id"]}
    return out


def cameras_in_scene(solver: Solver, targets: Sequence[Target], frame: Frame, shift: np.ndarray, scale: float, count: int) -> List[Optional[Dict[str, float]]]:
    """Return a camera per picture, in the scene of the fitted model. Pictures that were left out have none."""
    out: List[Optional[Dict[str, float]]] = [None] * count
    middle = frame.middle * scale + shift
    for view, target, (across, down, zoom) in zip(solver.found_views(), targets, solver.x["place"]):
        out[target.number] = dict(azimuth=round(view.azimuth, 2), elevation=round(view.elevation, 2), roll=round(view.roll, 2),
                                  distance=view.distance * frame.size * scale, width=FIELD * frame.size * scale, middle=[float(v) for v in middle],
                                  # where the picture shows a point that appears (x, y) sizes of the model right of and below the middle
                                  pixels=dict(per_size=float(target.per_unit * np.exp(zoom)), size=frame.size * scale, picture=[int(v) for v in target.picture],
                                              zero=[float(z + v * target.per_unit) for z, v in zip(target.zero, (across, down))]))
    return out


AXES = dict(width=0, depth=1, height=2)


def size_from(text: Optional[str]) -> Optional[Tuple[str, float]]:
    """Read "height=1.72" or "Table.height=0.75": what was measured, and its length in metres."""
    if not text:
        return None
    what, _, length = text.rpartition("=")
    try:
        metres = float(length)
    except ValueError:
        metres = 0.0
    if what.rpartition(".")[2] not in AXES or not 0 < metres < 1e5:
        raise ValueError(f"--size takes width, depth or height in metres, such as height=1.72 or Table.height=0.75, not {text!r}")
    return what, metres


def _length(what: str, corners: Sequence[Tuple[Part, np.ndarray, np.ndarray]], scale: float) -> float:
    name, _, axis = what.rpartition(".")
    own = [c for c in corners if not name or name in (c[0].name, c[0].piece)]
    if not own:
        raise ValueError(f"--size: the model has no piece or part {name!r}")
    length = scale * float((np.max([c[2] for c in own], axis=0) - np.min([c[1] for c in own], axis=0))[AXES[axis]])
    if length <= 1e-9:
        raise ValueError(f"--size: {what} has no length in the model")
    return length


def sizes(corners: Sequence[Tuple[Part, np.ndarray, np.ndarray]], solver: Solver, now: np.ndarray, targets: Sequence[Target],
          per_size: np.ndarray, size: float, scale: float, is_measured: bool) -> Dict[str, Any]:
    """Return the size of the whole and of every piece, and how far the whole is off in each picture. All in millimetres."""
    mm = 1000 * size * scale
    pieces: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for part, low, high in corners:
        pieces.setdefault(part.piece, []).append((low, high))
    boxes = {name: 1000 * scale * (np.max([b[1] for b in own], axis=0) - np.min([b[0] for b in own], axis=0)) for name, own in pieces.items()}
    low, high = np.min([c[1] for c in corners], axis=0), np.max([c[2] for c in corners], axis=0)
    rows = []
    for v, (target, each) in enumerate(zip(targets, per_size)):
        flat = solver.project(now.astype(np.float32), v)[0] / np.exp(solver.x["place"][v, 2])
        drawn, made = np.array(target.drawn) / each * mm, np.ptp(flat, axis=0) * mm
        rows.append(dict(picture=target.number + 1, drawn_mm=np.round(drawn, 1).tolist(), model_mm=np.round(made, 1).tolist(),
                         off_percent=np.round(100 * (made / drawn - 1), 1).tolist()))
    return dict(is_measured=is_measured, whole_mm=np.round(1000 * scale * (high - low), 1).tolist(),
                pieces_mm={name: np.round(box, 1).tolist() for name, box in sorted(boxes.items())}, pictures=rows)


def fit_model(model: Glb, masks: Sequence[np.ndarray], angles: Sequence[Optional[float]], one_scale: bool = True, turn: int = 0,
              straight: bool = False, cameras_only: bool = False, picture: Optional[Path] = None,
              pixel_mm: Optional[float] = None, size: Optional[Tuple[str, float]] = None) -> Tuple[Glb, Dict[str, Any]]:
    """Return the fitted model and all that is known about the fit. See the top of this file."""
    if pixel_mm is not None and not 0 < pixel_mm < 1e5:
        raise ValueError("--pixel-mm must be more than 0: how many millimetres a pixel stands for")
    parts = parts_of(model)
    frame = frame_of(parts)
    points, owner, lead = cloud(parts, frame)
    unit = lead[owner]
    used = [i for i, a in enumerate(angles) if a is not None]
    targets = framed([masks[i] for i in used], [angles[i] for i in used], used, points, one_scale)
    way, plain = which_way(points, targets, turn)
    before = shown(plain, points)
    notes: List[str] = []
    solver, checked, fine = plain, None, cameras_only
    if not cameras_only and directions(targets) < 2:
        cameras_only = True
        notes.append("Only the cameras were found: one outline says nothing about depth. Give a second picture from another side to calculate the shape.")
    if not cameras_only:
        for _ in range(3):
            solver = fit_shape(points, unit, targets, way, not straight)
            loose = slipped(parts, points, owner, lead, moved(solver, points, unit))
            if not loose:
                break
            for k in sorted(loose, key=lambda k: -float((unit == k).sum())):  # larger ones first, so that chains end at one part
                lead[lead == k] = lead[loose[k]]
            unit = lead[owner]
        else:
            solver = fit_shape(points, unit, targets, way, not straight)
        checked = trial(points, unit, targets, way, not straight)
        # With few pictures there are none to keep back: then at least those that were used must agree better.
        judged = checked or tuple(float(np.mean(a)) for a in (scores(plain, points, targets), scores(solver, moved(solver, points, unit), targets)))
        if judged[0] >= MATCHES and judged[1] <= judged[0] + 0.005:
            cameras_only, solver, fine = True, plain, True
            notes.append(f"The model matches its pictures already ({judged[0]:.3f}), so its shape was left as it is.")
        elif judged[1] <= judged[0] or judged[1] < UNLIKE:
            cameras_only, solver = True, plain
            notes.append(f"The shape was left as it is: {'pictures kept back for a test' if checked else 'the pictures'} agree {judged[0]:.3f} before the fit and {judged[1]:.3f} after it. "
                         f"After has to be more than before, and {UNLIKE} at least. "
                         "Look for a missing part, a wrong direction (--angles, --turn) or a bad outline.")
        elif checked is None:
            notes.append("There were too few pictures to keep some back for a test: look at the result from all sides.")
    units = {parts[k].name: int(np.searchsorted(solver.names, lead[k])) for k in range(len(parts))} if not cameras_only else {}
    motion = None if cameras_only else solver.motion()
    now = points if motion is None else moved(solver, points, unit)
    after = shown(solver, now)
    motion_of = Motion(motion) if motion else None
    corners = []
    for p in parts:
        if len(p.points):
            at = p.points if motion_of is None else motion_of((p.points - frame.middle) / frame.size, np.full(len(p.points), units[p.name])) * frame.size + frame.middle
            corners.append((p, at.min(axis=0), at.max(axis=0)))
    solid = [c for c in corners if not c[0].fibers] or corners
    whole = np.min([c[1] for c in solid], axis=0), np.max([c[2] for c in solid], axis=0)
    scale, shift = as_large_as(limits(parts), whole)
    per_size = np.array([t.per_unit * np.exp(z) for t, z in zip(targets, solver.x["place"][:, 2])])
    times = 1.0
    if pixel_mm:
        times = pixel_mm / 1000 / float(np.median(frame.size * scale / per_size))
    elif size:
        times = size[1] / _length(size[0], solid, scale)
    fit: Dict[str, Any] = dict(version=1, id="", model=signature(parts), frame=dict(middle=[float(v) for v in frame.middle], size=frame.size),
                               units=units, motion=motion, times=times)
    fit["id"] = hashlib.sha256(json.dumps(fit, sort_keys=True).encode()).hexdigest()[:16]
    out = apply_fit(model, fit)
    report_scale, report_shift = scale, shift
    scale, shift = as_large_as(limits(parts), whole, times)
    fit.update(scale=scale, shift=[float(v) for v in shift])
    fit["cameras"] = cameras_in_scene(solver, targets, frame, shift, scale, len(masks))
    for view, target in zip(solver.found_views(), targets):
        off = (view.azimuth - way * target.azimuth + 180) % 360 - 180
        if abs(off) > FAR_OFF or abs(view.elevation) > 45:
            notes.append(f"Picture {target.number + 1} seems to be seen from {off:+.0f} degrees beside its place and {view.elevation:.0f} degrees up: "
                         "check --angles, or leave it out with a -")
    fit["report"] = dict(
        turn=way, fine=bool(fine or motion), before=[round(overlap(a, t.outline), 4) for a, t in zip(before, targets)], after=[round(overlap(a, t.outline), 4) for a, t in zip(after, targets)],
        kept_back=None if checked is None else dict(before=round(checked[0], 4), after=round(checked[1], 4)),
        parts=part_report(parts, points, owner, lead, solver, frame, report_scale, report_shift) if motion else [],
        size=sizes(solid, solver, now, targets, per_size, frame.size, scale, bool(pixel_mm or size)),
        missing=[dict(picture=t.number + 1, **p) for a, t in zip(after, targets) for p in patches(t.outline, a)],
        too_much=[dict(picture=t.number + 1, **p) for a, t in zip(after, targets) for p in patches(a, t.outline)], notes=notes)
    if picture is not None:
        board(before, after, targets, picture)
    return out, fit


# --- The command --------------------------------------------------------------------------------------------------------

def _masks(args: argparse.Namespace) -> List[np.ndarray]:
    from multiview_qa import _open_preserve_alpha, parse_grid, reference_mask, split_turnaround_sheet
    images = (split_turnaround_sheet(args.sheet, *parse_grid(args.grid)) if args.sheet
              else [_open_preserve_alpha(p) for p in args.pictures])
    if args.masks and len(args.masks) != len(images):
        raise ValueError(f"{len(args.masks)} masks were given for {len(images)} pictures")
    return [reference_mask(im, args.masks[i] if args.masks else None) for i, im in enumerate(images)]


def tell(fit: Dict[str, Any]) -> None:
    r = fit["report"]
    print(f"Outlines: {np.mean(r['before']):.3f} before, {np.mean(r['after']):.3f} after (picture by picture {r['after']})")
    if r["kept_back"]:
        print(f"Pictures kept back for a test: {r['kept_back']['before']:.3f} before, {r['kept_back']['after']:.3f} after")
    print("Seen from:", "; ".join("left out" if c is None else f"{c['azimuth']:.0f} deg round, {c['elevation']:.0f} up" for c in fit["cameras"]))
    for row in r["parts"]:
        if row["rebuild"]:
            print(f"REBUILD {row['part']}: {row['rebuild']}. The picture probably shows something there that the model lacks.")
    size = r["size"]
    print(f"Size in mm, width x depth x height: {' x '.join(f'{v:g}' for v in size['whole_mm'])}"
          + ("" if size["is_measured"] else " (as built: outlines give proportions only. Set the real size with --pixel-mm or --size)"))
    print("Width and height against the pictures, in percent:", "; ".join("{:+.1f}, {:+.1f}".format(*p["off_percent"]) for p in size["pictures"]))
    for title, key in (("MISSING", "missing"), ("TOO MUCH", "too_much")):
        for p in sorted(r[key], key=lambda p: -p["share"])[:6]:
            print(f"{title} in picture {p['picture']}: {100 * p['share']:.0f}% of the figure, box {p['box']}")
    for note in r["notes"]:
        print("NOTE:", note)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path, help="the GLB to write")
    given = cli.add_mutually_exclusive_group(required=True)
    given.add_argument("--sheet", type=Path, help="one picture with several views, cut by --grid")
    given.add_argument("--pictures", type=Path, nargs="+", help="one picture per view")
    given.add_argument("--reuse", type=Path, help="a _fit.json made earlier for a model with the same parts")
    cli.add_argument("--grid", default="2x4", help="rows x columns of the sheet (default: %(default)s)")
    cli.add_argument("--angles", help='direction of every picture in degrees, "0,90,180"; 0 is the front, "-" leaves a picture out')
    cli.add_argument("--masks", type=Path, nargs="+", help="outlines drawn by hand, white on black, one per picture")
    cli.add_argument("--turn", type=int, choices=(-1, 0, 1), default=0, help="1 if the angles go toward the model's +X side, -1 if the other way; 0 finds out")
    cli.add_argument("--straight", action="store_true", help="bend nothing: for furniture, machines, buildings and other hard things")
    cli.add_argument("--cameras-only", action="store_true", help="leave the shape alone and only find where the pictures were taken from")
    known = cli.add_mutually_exclusive_group()
    known.add_argument("--pixel-mm", type=float, help="how many millimetres a pixel of the pictures stands for: sets the real size")
    known.add_argument("--size", help="one length that was measured, in metres: height=1.72, or Table.height=0.75 for a piece")
    words = list(sys.argv[1:] if argv is None else argv)
    if "--angles" in words[:-1]:  # "-,0,90" and "-45,45" look like options
        k = words.index("--angles")
        words[k:k + 2] = [f"--angles={words[k + 1]}"]
    args = cli.parse_args(words)
    try:
        notes = args.output.with_name(args.output.stem + "_fit.json")
        for path in (args.output, notes):
            if path.exists():
                raise ValueError(f"{path} exists already")
        model = read_glb(args.model)
        if args.reuse:
            if args.size or args.pixel_mm is not None:
                raise ValueError("--reuse takes the size from the fit: leave out --size and --pixel-mm, or fit again with them")
            write_glb(apply_fit(model, json.loads(args.reuse.read_text())), args.output)
            print(f"Saved {args.output}")
            return 0
        masks = _masks(args)
        out, fit = fit_model(model, masks, angles_from(args.angles, len(masks)), bool(args.sheet), args.turn, args.straight,
                             args.cameras_only, args.output.with_name(args.output.stem + "_fit.png"), args.pixel_mm, size_from(args.size))
        fit["names"] = None if args.sheet else [p.name for p in args.pictures]
        write_glb(out, args.output)
        notes.write_text(json.dumps(fit, indent=1))
        tell(fit)
        print(f"Saved {args.output} and {notes}")
        return 0 if fit["report"]["fine"] else 2
    except (OSError, ValueError, KeyError) as problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
