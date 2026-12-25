"""Measure how far a model's real shape is from a true one, such as a scan or a CAD file of the same object.

    python3 KIT/shape_error.py model.glb truth.glb
    python3 KIT/shape_error.py model.glb truth.glb --turn 90 --minimum 80

An outline can match while the shape is wrong. This compares the surfaces themselves, after bringing the model to the
size, direction and place that fit best. Only what can be seen from outside counts, and both must stand upright.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from glb_shape import parts_of, spread
from pieces import read_glb
from shape_solver import camera_axes, nearest

COUNT = 60000
NEAR_SHARE = 0.01  # a spot is right if it is this share of the object's size from the other surface
FIELD = 1.8        # width of the pictures that tell what is outside, in sizes of the object


def seen_from_outside(points: np.ndarray, pixels: int = 160, slack: float = 0.015) -> np.ndarray:
    """Return which points of an object of size 1 around the origin some camera around it can see."""
    seen = np.zeros(len(points), bool)
    for up in (-15, 20, 55):
        for around in range(0, 360, 30):
            out, right, top = camera_axes(*np.radians([around, up, 0.0]))[0]
            i, j = (np.clip(((points @ a / FIELD + 0.5) * pixels).astype(int), 0, pixels - 1) for a in (right, top))
            front = np.full(pixels * pixels, -np.inf)
            depth = points @ out
            np.maximum.at(front, j * pixels + i, depth)
            seen |= depth > front[j * pixels + i] - slack
    return seen


def surface(path: Path, seed: int) -> np.ndarray:
    """Return points on the outside of a model."""
    parts = [p for p in parts_of(read_glb(path)) if not p.fibers]
    if not parts:
        raise ValueError(f"{path} holds nothing but loose fibers")
    points = spread(parts, 3 * COUNT, seed)[0]
    low, high = points.min(axis=0), points.max(axis=0)
    outside = points[seen_from_outside((points - (low + high) / 2) / (high - low).max())]
    return outside[np.random.default_rng(seed).choice(len(outside), min(COUNT, len(outside)), replace=False)]


def _placed(mine: np.ndarray, true: np.ndarray, start: float, rounds: int, few: int) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Return the scale, rotation and shift that bring ``mine`` onto ``true``, and what is left on average."""
    rng = np.random.default_rng(1)
    a, b = (x[rng.choice(len(x), min(few, len(x)), replace=False)] for x in (mine, true))
    c, s = np.cos(np.radians(start)), np.sin(np.radians(start))
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    boxes = [(np.min(x, axis=0), np.max(x, axis=0)) for x in (a @ turn.T, b)]
    scale = np.ptp(boxes[1][0][2:].tolist() + boxes[1][1][2:].tolist()) / max(np.ptp(boxes[0][0][2:].tolist() + boxes[0][1][2:].tolist()), 1e-9)
    shift, left = sum(boxes[1]) / 2 - scale * sum(boxes[0]) / 2, np.inf
    for _ in range(rounds):
        now = scale * a @ turn.T + shift
        (d, i), (e, j) = nearest(b, now), nearest(now, b)
        p, q, far = np.concatenate([a, a[j]]), np.concatenate([b[i], b]), np.concatenate([d, e])
        left = float(far.mean())
        good = far <= np.percentile(far, 90)
        p, q = p[good], q[good]
        mp, mq = p.mean(axis=0), q.mean(axis=0)
        u, size, v = np.linalg.svd((q - mq).T @ (p - mp))
        flip = np.array([1, 1, np.sign(np.linalg.det(u @ v))])
        turn = (u * flip) @ v
        scale = float((size * flip).sum() / ((p - mp) ** 2).sum())
        shift = mq - scale * turn @ mp
    return scale, turn, shift, left


def laid_over(mine: np.ndarray, true: np.ndarray, turn: Optional[float] = 0.0) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Return the scale, rotation and shift that lay one surface over the other, and the turn it started from."""
    middle, size = (true.min(axis=0) + true.max(axis=0)) / 2, float(np.ptp(true, axis=0).max())
    start, large = mine.mean(axis=0), float(np.ptp(mine, axis=0).max())
    a, b = (mine - start) / large, (true - middle) / size
    if turn is None:
        turn = min(range(0, 360, 30), key=lambda t: _placed(a, b, t, 8, 1500)[3])
    scale, rotation, shift, _ = _placed(a, b, turn, 25, 6000)
    scale = scale * size / large
    return scale, rotation, size * shift + middle - scale * rotation @ start, turn


def compare(mine: np.ndarray, true: np.ndarray, turn: Optional[float] = 0.0) -> Dict[str, float]:
    """Return the distances between two surfaces, in percent of the true object's size.

    ``turn`` is how far the model must be turned to face as the true one does, against the clock from above. None tries
    all directions: never do so for something round, which fits in any.
    """
    middle, size = (true.min(axis=0) + true.max(axis=0)) / 2, float(np.ptp(true, axis=0).max())
    scale, rotation, shift, turn = laid_over(mine, true, turn)
    true, now = (true - middle) / size, (scale * mine @ rotation.T + shift - middle) / size
    there, back = nearest(true, now)[0], nearest(now, true)[0]
    right, found = float((there < NEAR_SHARE).mean()), float((back < NEAR_SHARE).mean())
    both = np.concatenate([there, back])
    return dict(within_1_percent=round(200 * right * found / max(right + found, 1e-9), 1),
                mean_error=round(50 * float(there.mean() + back.mean()), 2), nine_tenths_below=round(100 * float(np.percentile(both, 90)), 2),
                model_near_truth=round(100 * right, 1), truth_covered=round(100 * found, 1), turned=float(turn))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli.add_argument("model", type=Path)
    cli.add_argument("truth", type=Path)
    cli.add_argument("--turn", default="0", help='degrees to turn the model so that it faces as the truth does, or "find"')
    cli.add_argument("--minimum", type=float, default=None, help="fail if less than this percentage of the surface is right")
    args = cli.parse_args()
    try:
        turn = None if args.turn == "find" else float(args.turn)
        result = compare(surface(args.model, 0), surface(args.truth, 1), turn)
    except (OSError, ValueError) as problem:
        raise SystemExit(f"ERROR: {problem}")
    print(json.dumps(result, indent=2))
    print(f"{result['within_1_percent']}% of the surface lies within 1% of the object's size of its true place", file=sys.stderr)
    if args.minimum is not None and result["within_1_percent"] < args.minimum:
        raise SystemExit(f"Below the minimum of {args.minimum}%")


if __name__ == "__main__":
    main()
