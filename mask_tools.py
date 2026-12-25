"""Small tools for black-and-white pictures (outlines), with NumPy only."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


def label_regions(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Number the connected regions of a mask (by sides, not corners) and return the numbers, 0 outside, and their sizes.

    ``sizes[n]`` belongs to region n; ``sizes[0]`` is 0.
    """
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    edge = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    row, start = np.nonzero(edge == 1)
    end = np.nonzero(edge == -1)[1]  # every run of pixels in a row: [start, end)
    if not len(row):
        return np.zeros((h, w), int), np.zeros(1, int)
    parent = list(range(len(row)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = np.searchsorted(row, np.arange(h + 1)).tolist()
    starts, ends = start.tolist(), end.tolist()
    for y in range(1, h):
        a, b = first[y - 1], first[y]
        while a < first[y] and b < first[y + 1]:
            if starts[a] < ends[b] and starts[b] < ends[a]:
                parent[root(b)] = root(a)
            if ends[a] < ends[b]:
                a += 1
            else:
                b += 1
    number = np.unique([root(i) for i in range(len(row))], return_inverse=True)[1] + 1
    steps = np.zeros((h, w + 1), int)
    steps[row, start] = number
    steps[row, end] -= number
    sizes = np.bincount(number, end - start).astype(int)
    return np.cumsum(steps, axis=1)[:, :w], sizes


def largest_region(mask: np.ndarray) -> np.ndarray:
    regions, sizes = label_regions(mask)
    return regions == sizes.argmax() if sizes.any() else np.zeros_like(mask, bool)


def grow(mask: np.ndarray, times: int = 1) -> np.ndarray:
    """Add the pixels beside the mask, ``times`` over."""
    out = np.asarray(mask, bool).copy()
    for _ in range(times):
        p = np.pad(out, 1)
        out = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return out


def shrink(mask: np.ndarray, times: int = 1) -> np.ndarray:
    """Take away the pixels at the mask's edge, ``times`` over. The border of the picture is no edge."""
    return ~grow(~np.asarray(mask, bool), times)


def close_gaps(mask: np.ndarray, times: int = 2) -> np.ndarray:
    """Fill holes and slits up to about twice ``times`` pixels wide."""
    p = np.pad(np.asarray(mask, bool), 2 * times)
    return shrink(grow(p, times), times)[2 * times:-2 * times, 2 * times:-2 * times]


def distance_to(mask: np.ndarray) -> np.ndarray:
    """Return how far every pixel is from the nearest pixel of the mask, in pixels."""
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    if not mask.any():
        return np.full((h, w), float(h + w))
    rows, far = np.arange(h)[:, None], h + w
    above = np.maximum.accumulate(np.where(mask, rows, -far), axis=0)
    below = np.minimum.accumulate(np.where(mask, rows, far + h)[::-1], axis=0)[::-1]
    down = np.minimum(rows - above, below - rows).astype(np.float32) ** 2
    across = (np.arange(w)[:, None] - np.arange(w)[None]).astype(np.float32) ** 2
    out = np.empty((h, w), np.float32)
    for y in range(h):  # the nearest pixel lies in some column, straight up or down in it
        out[y] = (across + down[y]).min(axis=1)
    return np.sqrt(out)


def box_mean(values: np.ndarray, reach: int) -> np.ndarray:
    """Average over a square window that reaches ``reach`` pixels to each side; edges are repeated."""
    out = np.asarray(values, float)
    for axis in (0, 1):
        pad = [(reach + 1, reach) if k == axis else (0, 0) for k in range(out.ndim)]
        total = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        n, wide = out.shape[axis], 2 * reach + 1
        out = (np.take(total, np.arange(wide, n + wide), axis=axis) - np.take(total, np.arange(n), axis=axis)) / wide
    return out


def _peak(values: np.ndarray, reach: int) -> np.ndarray:
    """Return the largest value in a square window around every pixel."""
    out = np.pad(values, reach)
    for axis in (0, 1):
        out = np.max(np.lib.stride_tricks.sliding_window_view(out, 2 * reach + 1, axis=axis), axis=-1)
    return out


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Shared area of two masks as a share of their joint area."""
    return float((a & b).sum() / max(int((a | b).sum()), 1))


def _extent(mask: np.ndarray) -> int:
    ys, xs = np.nonzero(mask)
    return max(int(np.ptp(ys)), int(np.ptp(xs))) + 1 if len(ys) else 1


def _sampled(mask: np.ndarray, scale: float, size: int) -> np.ndarray:
    """Return a mask scaled by ``scale``, its bounding box centered on a square canvas."""
    ys, xs = np.nonzero(mask)
    out = np.zeros((size, size), bool)
    if not len(ys):
        return out
    middle = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    at = np.arange(size) + 0.5 - size / 2
    j, i = (np.floor(at / scale + m + 0.5).astype(int) for m in middle)
    jn, im = (j >= 0) & (j < mask.shape[0]), (i >= 0) & (i < mask.shape[1])
    out[np.ix_(jn, im)] = mask[np.ix_(j[jn], i[im])]
    return out


LARGEST_CANVAS = 1024


def best_overlap(ref: np.ndarray, other: np.ndarray, size: int = 200, spread: float = 0.10, steps: int = 21) -> Tuple[np.ndarray, np.ndarray]:
    """Return both masks on one square canvas, the second at the size and place where it covers the first best.

    Bounding boxes would not do: one stray hair moves them, and with them the whole figure. Only one size for both
    directions and the place are free, so a wrong shape stays wrong. The first is drawn ``size`` pixels large, and the
    canvas holds all of both, so nothing that sticks out goes uncounted.
    """
    if not ref.any() or not other.any():
        return _sampled(ref, size / _extent(ref), size + 8), _sampled(other, size / _extent(other), size + 8)
    alike = float(np.sqrt(ref.sum() / other.sum()))  # as large as the other by area, which a hair hardly changes
    needed = 1 + 1.12 * alike * _extent(other) / _extent(ref)
    size = min(size, int(LARGEST_CANVAS / needed))
    canvas = int(np.ceil(size * needed / 16)) * 16 + 16
    base = _sampled(ref, size / _extent(ref), canvas)
    turned, area, best = np.conj(np.fft.rfft2(base)), int(base.sum()), (-1.0, None)
    for change in np.linspace(-spread, spread, steps):
        tried = _sampled(other, size / _extent(ref) * alike * np.exp(change), canvas)
        shared = np.fft.irfft2(np.fft.rfft2(tried) * turned, s=(canvas, canvas))
        k = int(shared.argmax())
        score = shared.flat[k] / (area + int(tried.sum()) - shared.flat[k])
        if score > best[0] + 1e-9:
            best = score, (tried, np.unravel_index(k, shared.shape))
    tried, shift = best[1]
    # The canvas is as wide as both together, so what the shift takes over one edge comes in empty at the other.
    pad = canvas // 2
    wide, (ys, xs) = np.zeros((canvas + 2 * pad,) * 2, bool), np.nonzero(tried)
    dy, dx = (int((d + canvas // 2) % canvas - canvas // 2) for d in shift)
    wide[ys - dy + pad, xs - dx + pad] = True
    base = np.pad(base, pad)
    ys, xs = np.nonzero(base | wide)
    side = max(int(np.ptp(ys)), int(np.ptp(xs))) + 9
    top, left = (int(v.min() + v.max() + 1 - side) // 2 for v in (ys, xs))
    big = [np.pad(m, side)[top + side:top + 2 * side, left + side:left + 2 * side] for m in (base, wide)]
    return big[0], big[1]


def patches(outline: np.ndarray, other: np.ndarray, reach: float = 0.012, smallest: float = 0.01) -> List[Dict[str, Any]]:
    """Return the larger places of one outline that lie away from the other: a handle or an arm that one of them lacks.

    ``reach`` is in shares of the figure's larger side. Each place comes with its share of the outline, how far it
    sticks out, and its box in shares of the box around both, as left, top, right and bottom.
    """
    if not outline.any() or not other.any():
        return []
    ys, xs = np.nonzero(outline | other)
    left, top, wide, high = xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1
    away = distance_to(other) / _extent(outline)
    regions, sizes = label_regions(outline & (away > reach))
    found = []
    for k in np.flatnonzero(sizes > smallest * outline.sum()):
        y, x = np.nonzero(regions == k)
        found.append(dict(share=round(float(sizes[k] / outline.sum()), 3), reach=round(float(away[regions == k].max()), 3), box=[round(float(v), 2) for v in (
            (x.min() - left) / wide, (y.min() - top) / high, (x.max() + 1 - left) / wide, (y.max() + 1 - top) / high)]))
    return sorted(found, key=lambda f: -f["share"])
