"""Cut the object of a picture out of its backdrop.

    python3 KIT/cutout.py picture.png mask.png

On a Mac with macOS 14 and the Xcode command line tools, Apple's own subject finder does it, on this computer only.
Elsewhere color does: that works on plain and softly shaded backdrops, but loses a part that has the backdrop's color.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from mask_tools import _peak, box_mean, grow, label_regions, largest_region, overlap, shrink

SMALLEST_GAP = 0.0005  # share of the figure: smaller holes in it are faults of the cut-out, not gaps
MOST_HOLES = 400      # of a busy picture only the largest holes are looked at one by one
GAP_CONTRAST = 20.0   # a true gap shows the backdrop: its color is this near (0-441) to what lies beside the figure
FAINT = 60.0          # and only if its contrast is below this: a thin pale strap beside a dark coat is no blur
HALF = 0.35           # an edge pixel with less than this share of the contrast beside it is mostly backdrop
AGREE = 0.75          # below this overlap the two ways have found different things
PLAIN = 12.0          # brightness of a plain backdrop varies less than this along the picture's edge, after its shading


def _adaptive_row_backdrop_mask(arr_rgb):
    """Dual-margin adaptive row follower (from Humanoit silhouette.js).

    Follows smooth studio radial gradients independently from left and right
    margins, freezing the estimate if an arm enters a margin, and bridges only
    the occluded backdrop between first contrast boundaries.
    """
    h, w = arr_rgb.shape[:2]
    if w < 20 or h < 20:
        return np.zeros((h, w), dtype=bool)
    top_rows = max(2, int(np.ceil(h * 0.12)))
    m_span = min(7, max(2, w // 12))
    left_edge = np.median(arr_rgb[:top_rows, 1:1 + m_span], axis=(0, 1)).astype(np.float32)
    right_edge = np.median(arr_rgb[:top_rows, w - 1 - m_span:w - 1], axis=(0, 1)).astype(np.float32)
    mask = np.zeros((h, w), dtype=bool)

    for y in range(h):
        row = arr_rgb[y]
        ls = np.median(row[1:1 + m_span], axis=0)
        rs = np.median(row[w - 1 - m_span:w - 1], axis=0)
        if np.all(np.abs(ls - left_edge) <= 16.0):
            left_edge = ls
        if np.all(np.abs(rs - right_edge) <= 16.0):
            right_edge = rs

        # Follow smooth backdrop from left edge inward.
        c_l = left_edge.copy()
        start = w
        for x in range(w):
            px = row[x]
            if np.max(np.abs(px - c_l)) > 14.0:
                start = x
                break
            c_l += 0.25 * (px - c_l)
        if start == w:
            continue

        # Follow smooth backdrop from right edge inward.
        c_r = right_edge.copy()
        end = -1
        for x in range(w - 1, start - 1, -1):
            px = row[x]
            if np.max(np.abs(px - c_r)) > 14.0:
                end = x
                break
            c_r += 0.25 * (px - c_r)
        if end < start:
            continue

        span = max(1, end - start)
        t = (np.arange(start, end + 1, dtype=np.float32) - start) / span
        interp_bg = c_l[None, :] + t[:, None] * (c_r - c_l)[None, :]
        delta = row[start:end + 1] - interp_bg
        hi = np.max(delta, axis=1)
        lo = np.min(delta, axis=1)
        mask[y, start:end + 1] = (hi > 20.0) | ((hi - lo) > 18.0) | (lo < -20.0)
    return mask


def trim_contact_shadow(mask, arr_rgb):
    """Trim abrupt wide floor contact shadows beneath shoes/feet (from Humanoit silhouette.js)."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return mask
    top, end = int(ys.min()), int(ys.max()) + 1
    height = end - top
    if height < 40:
        return mask
    depth = max(2, int(np.ceil(height * 0.065)))
    ref_y = end - depth - 1
    if ref_y <= top:
        return mask
    row_xs = np.where(mask[ref_y])[0]
    if len(row_xs) == 0:
        return mask
    legs_w = int(row_xs[-1] - row_xs[0] + 1)
    cut_y = end
    for y in range(end - depth, end):
        rxs = np.where(mask[y])[0]
        if len(rxs) == 0:
            continue
        rw = int(rxs[-1] - rxs[0] + 1)
        if rw > max(legs_w * 1.8, height * 0.28):
            before = y - 1
            bxs = np.where(mask[before])[0]
            if len(bxs) == 0:
                cut_y = y
                break
            b_left, b_right = int(bxs[0]), int(bxs[-1]) + 1
            b_w = max(1, b_right - b_left)
            yy = y
            while yy < end:
                diff = np.max(np.abs(arr_rgb[before, b_left:b_right] - arr_rgb[yy, b_left:b_right]), axis=1)
                matches = int(np.sum((diff < 12.0) & mask[yy, b_left:b_right]))
                if matches < b_w * 0.15:
                    break
                yy += 1
            cut_y = yy
            break
    if cut_y < end:
        trimmed = mask.copy()
        trimmed[cut_y:, :] = False
        return trimmed
    return mask


def extract_foreground_mask(img, thresh_white=12.0, thresh_vignette=26.0, alpha_thresh=128,
                            trim_shadow=True, keep_largest=True):
    """Extract binary foreground mask from RGBA alpha, white background, or studio vignette."""
    if "A" in img.getbands():
        alpha = np.asarray(img.getchannel("A"), dtype=np.uint8)
        if int(alpha.min()) < alpha_thresh and int(alpha.max()) >= alpha_thresh:
            mask = alpha >= alpha_thresh
            return largest_region(mask) if keep_largest else mask

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    if float(np.median(border)) > 246.0:
        mask = np.linalg.norm(arr - 255.0, axis=2) > thresh_white
    else:
        # Primary: Humanoit dual-margin adaptive row tracker for uneven studio/radial backdrops.
        mask = _adaptive_row_backdrop_mask(arr)
        area_frac = float(mask.mean())
        if area_frac < 0.015 or area_frac > 0.90:
            # Fallback: global 2D quadratic backdrop surface fit.
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            xn = (xx / max(w, 1)) * 2.0 - 1.0
            yn = (yy / max(h, 1)) * 2.0 - 1.0
            bmask = (xx < w * 0.14) | (xx > w * 0.86) | (yy < h * 0.03) | (yy > h * 0.97)
            design = np.stack([np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn], axis=-1)
            ab = design[bmask]
            bg_fit = np.empty_like(arr)
            for c in range(3):
                coef, _, _, _ = np.linalg.lstsq(ab, arr[bmask, c], rcond=None)
                bg_fit[:, :, c] = np.tensordot(design, coef, axes=([-1], [0]))
            mask = np.linalg.norm(arr - bg_fit, axis=2) > thresh_vignette
            mask[:2, :] = False; mask[-2:, :] = False
            mask[:, :2] = False; mask[:, -2:] = False

    if keep_largest and mask.any():
        mask = largest_region(mask)
    if trim_shadow and mask.any():
        mask = trim_contact_shadow(mask, arr)
    return mask


def load_binary_mask(mask_src, target_size=None):
    """Load an explicit binary foreground mask (white foreground, black background)."""
    if isinstance(mask_src, np.ndarray):
        arr = mask_src.astype(bool)
        if target_size is not None and (arr.shape[1], arr.shape[0]) != target_size:
            im = Image.fromarray((arr * 255).astype(np.uint8)).resize(target_size, Image.NEAREST)
            return np.asarray(im) >= 128
        return arr
    im = mask_src if isinstance(mask_src, Image.Image) else Image.open(mask_src)
    im = im.convert("L")
    if target_size is not None and im.size != target_size:
        im = im.resize(target_size, Image.NEAREST)
    return np.asarray(im) >= 128


def _row_backdrop(rgb, mask, gap=4, span=6):
    """Return the backdrop behind the figure: in every row, the colors just beside it joined by a straight line."""
    h, w = mask.shape
    has, rows = mask.any(axis=1), np.arange(h)
    left = np.where(has, mask.argmax(axis=1), w // 2)
    right = np.where(has, w - mask[:, ::-1].argmax(axis=1), w // 2)
    total = np.pad(np.cumsum(rgb, axis=1), ((0, 0), (1, 0), (0, 0)))

    def mean(start, end):
        start, end = np.clip(start, 0, w), np.clip(end, 0, w)
        return (total[rows, end] - total[rows, start]) / np.maximum(end - start, 1)[:, None], (end > start)[:, None]
    (a, has_a), (b, has_b) = mean(left - gap - span, left - gap), mean(right + gap, right + gap + span)
    border = np.median(np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), axis=0)
    a, b = np.where(has_a, a, np.where(has_b, b, border)), np.where(has_b, b, np.where(has_a, a, border))
    t = np.clip((np.arange(w)[None] - left[:, None]) / np.maximum(right - left, 1)[:, None], 0, 1)[..., None]
    return a[:, None] * (1 - t) + b[:, None] * t


def refine_mask(mask, img):
    """Return the mask without the rim that is mostly backdrop, and without holes that do not show the backdrop."""
    mask = np.asarray(mask, bool)
    if not mask.any() or mask.all():
        return mask
    rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    contrast = np.linalg.norm(rgb - _row_backdrop(rgb, mask), axis=2)
    light = rgb.mean(axis=2)
    grain = np.abs(light - box_mean(light, 2))
    beside = ~grow(mask, 5)
    quiet = float(np.median(grain[beside])) if beside.any() else 0.0
    holes, sizes = label_regions(~mask)
    outside = np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))
    out = mask.copy()
    enclosed = np.setdiff1d(np.arange(1, len(sizes)), outside)
    enclosed = enclosed[np.argsort(-sizes[enclosed])]
    judged = [k for k in enclosed[:MOST_HOLES] if sizes[k] > SMALLEST_GAP * mask.sum()]
    fill = np.zeros(len(sizes), bool)
    fill[np.setdiff1d(enclosed, judged)] = True
    out |= fill[holes]
    order = np.argsort(holes, axis=None, kind="stable") if judged else None
    first = np.concatenate([[0], np.cumsum(np.bincount(holes.ravel()))]) if judged else None
    for k in judged:
        ys, xs = np.unravel_index(order[first[k]:first[k + 1]], holes.shape)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        hole = holes[box] == k
        inner = shrink(np.pad(hole, 1))[1:-1, 1:-1]
        inner = inner if inner.any() else hole
        # The grain is read from a window of 5 pixels: in a narrower slit it would only show the slit's own edges.
        deep = shrink(np.pad(hole, 3), 3)[3:-3, 3:-3]
        is_gap = np.median(contrast[box][inner]) < GAP_CONTRAST and (not deep.any() or np.median(grain[box][deep]) < 3 * quiet + 1)
        if not is_gap:
            out[box] |= hole
    inside = shrink(out, 2)
    out &= inside | (contrast >= np.minimum(HALF * _peak(np.where(out, contrast, 0.0), 3), FAINT))
    return largest_region(out)


_failed: List[bool] = []  # a compiler that failed once is not asked again for every picture


def _tool() -> Optional[str]:
    """Return the compiled subject finder, compiling it on first use, or None where it cannot run."""
    if (_failed or platform.system() != "Darwin" or os.environ.get("KIT_CUTOUT") == "color"
            or int((platform.mac_ver()[0] or "0").split(".")[0]) < 14 or not shutil.which("xcrun")):
        return None
    source = Path(__file__).with_name("cutout.swift")
    name = "cutout-" + hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    kept = Path.home() / ".reference-to-3d" / "bin" / name
    if kept.is_file():
        return str(kept)
    try:
        kept.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=kept.parent) as work:
            made = Path(work) / name
            done = subprocess.run(["xcrun", "swiftc", "-O", str(source), "-o", str(made)], capture_output=True, text=True, timeout=300)
            if done.returncode:
                raise OSError((done.stderr.strip() or "swiftc failed").splitlines()[-1])
            made.replace(kept)
    except (OSError, subprocess.TimeoutExpired) as problem:
        _failed.append(True)
        print(f"NOTE: the subject finder of macOS could not be set up ({problem}): cutting out by color", file=sys.stderr)
        return None
    return str(kept)


def _by_system(img) -> Optional[np.ndarray]:
    tool = _tool()
    if tool is None:
        return None
    with tempfile.TemporaryDirectory(prefix="cutout-") as work:
        source, made = Path(work) / "in.png", Path(work) / "out.png"
        img.convert("RGB").save(source)
        try:
            done = subprocess.run([tool, str(source), str(made)], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as problem:
            print(f"NOTE: the subject finder of macOS failed ({problem}): cutting out by color", file=sys.stderr)
            return None
        if done.returncode or not made.is_file():
            return None
        with Image.open(made) as found:
            mask = np.asarray(found.convert("L").resize(img.size)) >= 128
    return largest_region(mask) if mask.any() else None


def _is_plain(img) -> bool:
    """Whether the picture's edge is an even or softly shaded backdrop."""
    light = np.asarray(img.convert("L"), dtype=float)
    sides = [light[0], light[-1], light[:, 0], light[:, -1]]
    return all(np.std(s - box_mean(s[:, None], max(2, len(s) // 12))[:, 0]) < PLAIN for s in sides)


def outline_of(img) -> Tuple[np.ndarray, str]:
    """Return the mask of the object in a reference picture and how it was found: "alpha", "system" or "color"."""
    if "A" in img.getbands():
        alpha = np.asarray(img.getchannel("A"))
        if alpha.min() < 128 <= alpha.max():
            return extract_foreground_mask(img), "alpha"
    found = _by_system(img)
    if found is not None and not _is_plain(img):
        return found, "system"  # color says little on a busy picture
    by_color = refine_mask(extract_foreground_mask(img), img)
    if found is None:
        return by_color, "color"
    if by_color.any() and overlap(found, by_color) < AGREE:
        print("NOTE: two ways of cutting the object out of the reference disagree, so the one by color is used. Look at the "
              "outline in the audit picture, and pass --ref-mask if it is wrong", file=sys.stderr)
        return by_color, "color"
    return found, "system"


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli.add_argument("picture", type=Path)
    cli.add_argument("mask", type=Path, help="the PNG to write: white is the object")
    args = cli.parse_args()
    if args.mask.exists():
        raise SystemExit(f"ERROR: {args.mask} exists already")
    with Image.open(args.picture) as img:
        img.load()
    mask, how = outline_of(img)
    if not mask.any():
        raise SystemExit("ERROR: no object found")
    Image.fromarray((mask * 255).astype(np.uint8)).save(args.mask)
    print(f"Saved {args.mask}, found by {how}. Look at it before you use it.")


if __name__ == "__main__":
    main()
