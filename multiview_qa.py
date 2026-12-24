"""Automated single-view & multi-view Silhouette IoU + signed proportion QA gate (pure NumPy + Pillow).

Includes MIT-licensed silhouette segmentation, contact-shadow trimming, registered framing
and signed proportion diagnostics adapted from Humanoit (Avetis Zakharyan).

Supports transparent RGBA cutouts, explicit --ref-mask binary masks (for cluttered
real-world photos), pure-white renders, and uneven/vignetted studio sheets across
three workflows:

  1. Single reference photo/sketch (1 view, optional --ref-mask or transparent PNG):
       python multiview_qa.py reference.jpg out/matched.png out/audit_1view.png --minimum 0.80
       python multiview_qa.py desk_photo.jpg out/matched.png out/audit_1view.png --ref-mask mask.png --minimum 0.80

  2. Single turnaround sheet image (auto-cropped into grid cells, e.g. 2x4 or 1x4):
       python multiview_qa.py --sheet turnaround.jpg --grid 2x4 out/ out/audit_8view.png --minimum 0.80

  3. Directory of pre-sliced reference views (v0..v7):
       python multiview_qa.py refs/ out/ out/audit_8view.png --minimum 0.80
"""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
# Largest accepted distance between the mean RGB colors of the subject in the reference and the
# render (0-441). Good matches stay under about 40, and lighting alone can add some 50.
MAX_COLOR_DELTA = 100.0
# A block of plain, smoothly shaded surface varies by less than this share of its own brightness,
# so a dark render is judged like a bright one. Half a level allows for 8-bit rounding.
SMOOTH_BLOCK_VARIATION = 0.02
SMOOTH_ROUNDING = 0.5
SMOOTH_BLOCK_PX = 8
SMOOTH_FIGURE_HEIGHT = 512
SMOOTH_MIN_HEIGHT = 256  # below this, fine cloth and a plain surface look alike
# Largest share of the figure that may be plain in the render beyond what is plain in the reference.
# Wool, knit and burlap models measured 0.00-0.01 over their references (0.03 when darkened to 15%);
# one built from bare shapes measured 0.07-0.12 in the overexposed studio light used before, and 0.024 in the
# light that shows true colors.
MAX_SMOOTH_EXCESS = 0.015


def _largest_component(mask):
    """Keep only the largest 4-connected foreground region to drop stray specks."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return mask, 0, 0
    best_pixels = []
    second_count = 0
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        comp = []
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            if x > 0 and mask[y, x - 1] and not visited[y, x - 1]:
                visited[y, x - 1] = True; q.append((y, x - 1))
            if x + 1 < w and mask[y, x + 1] and not visited[y, x + 1]:
                visited[y, x + 1] = True; q.append((y, x + 1))
            if y > 0 and mask[y - 1, x] and not visited[y - 1, x]:
                visited[y - 1, x] = True; q.append((y - 1, x))
            if y + 1 < h and mask[y + 1, x] and not visited[y + 1, x]:
                visited[y + 1, x] = True; q.append((y + 1, x))
        if len(comp) > len(best_pixels):
            second_count = len(best_pixels)
            best_pixels = comp
        else:
            second_count = max(second_count, len(comp))
    out = np.zeros((h, w), dtype=bool)
    if best_pixels:
        by, bx = zip(*best_pixels)
        out[np.array(by), np.array(bx)] = True
    return out, len(best_pixels), second_count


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
            return _largest_component(mask)[0] if keep_largest else mask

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
        mask, _, _ = _largest_component(mask)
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


def silhouette_marks(mask):
    """Return normalized [center_x, top_y, bottom_y] anchors and edge-touch warnings."""
    h, w = mask.shape
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return [0.5, 0.0, 1.0], ["empty_silhouette"]
    top, end = int(ys.min()), int(ys.max()) + 1
    height = max(1, end - top)
    mid_centers = []
    for y in range(top + int(0.25 * height), top + int(0.65 * height)):
        rxs = np.where(mask[y])[0]
        if len(rxs):
            mid_centers.append(0.5 * (float(rxs[0]) + float(rxs[-1] + 1)))
    cx = float(np.median(mid_centers)) if mid_centers else 0.5 * (float(xs.min()) + float(xs.max() + 1))
    warnings = []
    if top == 0:
        warnings.append("touches_top_edge")
    if end == h:
        warnings.append("touches_bottom_edge")
    if int(xs.min()) == 0 or int(xs.max()) == w - 1:
        warnings.append("touches_side_edge")
    return [cx / w, top / h, end / h], warnings


def registered_frames(images, marks, panel_w, panel_h):
    """Crown-to-baseline registered placement preserving uncropped aspect ratios (from comparison.js)."""
    bounds = []
    for im, (cx, top, bot) in zip(images, marks):
        w, h = im.size
        span = max(0.05, bot - top)
        bounds.append(dict(
            left=cx * (w / h) / span,
            right=(1.0 - cx) * (w / h) / span,
            top=top / span,
            bottom=(1.0 - top) / span,
        ))
    ml = max(b["left"] for b in bounds)
    mr = max(b["right"] for b in bounds)
    mt = max(b["top"] for b in bounds)
    mb = max(b["bottom"] for b in bounds)
    scale = min(panel_w / max(ml + mr, 1e-6), panel_h / max(mt + mb, 1e-6))
    ox = 0.5 * (panel_w + scale * (ml - mr))
    oy = 0.5 * (panel_h + scale * (mt - mb))
    return [
        (int(round(ox - b["left"] * scale)), int(round(oy - b["top"] * scale)),
         max(1, int(round((b["left"] + b["right"]) * scale))),
         max(1, int(round((b["top"] + b["bottom"]) * scale))))
        for b in bounds
    ]


def silhouette_profile(mask):
    """Measure normalized widths and centerlines across upper/mid/lower height zones."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return {}
    top, end = int(ys.min()), int(ys.max()) + 1
    height = max(1, end - top)
    all_mid = []
    for y in range(top + int(0.25 * height), top + int(0.65 * height)):
        rxs = np.where(mask[y])[0]
        if len(rxs):
            all_mid.append(0.5 * (float(rxs[0]) + float(rxs[-1] + 1)))
    center = float(np.median(all_mid)) if all_mid else 0.5 * (float(xs.min()) + float(xs.max() + 1))

    zones = {"upper": (0.08, 0.28), "mid": (0.28, 0.58), "lower": (0.58, 0.90)}
    profile = {}
    for zname, (t0, t1) in zones.items():
        widths, offsets = [], []
        for t in np.linspace(t0, t1, 9):
            y = min(end - 1, top + int(round(t * (height - 1))))
            rxs = np.where(mask[y])[0]
            if len(rxs):
                l_x, r_x = float(rxs[0]), float(rxs[-1] + 1)
                widths.append((r_x - l_x) / height)
                offsets.append((0.5 * (l_x + r_x) - center) / height)
        if widths:
            profile[zname] = dict(width=float(np.mean(widths)),
                                  center_offset=float(np.mean(offsets)))
    return profile


def diagnose_differences(ref_mask, ren_mask, threshold=0.025):
    """Produce signed directional fix hints (in % of height) comparing render vs reference."""
    p_ref = silhouette_profile(ref_mask)
    p_ren = silhouette_profile(ren_mask)
    hints = []
    for zone in ("upper", "mid", "lower"):
        if zone not in p_ref or zone not in p_ren:
            continue
        dw = p_ren[zone]["width"] - p_ref[zone]["width"]
        dc = p_ren[zone]["center_offset"] - p_ref[zone]["center_offset"]
        if abs(dw) >= threshold:
            direction = "wide" if dw > 0 else "narrow"
            hints.append(f"{zone} width {dw * 100:+.1f}% ({direction})")
        if abs(dc) >= threshold:
            side = "right" if dc > 0 else "left"
            hints.append(f"{zone} center {dc * 100:+.1f}% ({side})")
    return hints


def texture_and_contrast_metrics(ref_img, ren_img, ref_mask, ren_mask, size=256):
    """Compare interior micro-texture energy and local shading contrast (catches flat plastic renders)."""
    def _crop_luma_and_mask(img, mask):
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=bool)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        rgb = img.convert("RGB").crop((x0, y0, x1, y1)).resize((size, size), Image.BICUBIC)
        m = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
        arr = np.asarray(rgb, dtype=np.float32)
        luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        m_bool = np.asarray(m) >= 128
        # Erode 2 px so background edges never leak into interior texture energy.
        eroded = m_bool.copy()
        eroded[:2, :] = False; eroded[-2:, :] = False; eroded[:, :2] = False; eroded[:, -2:] = False
        eroded[2:-2, 2:-2] &= (m_bool[:-4, 2:-2] & m_bool[4:, 2:-2] & m_bool[2:-2, :-4] & m_bool[2:-2, 4:])
        return luma, eroded

    l_ref, m_ref = _crop_luma_and_mask(ref_img, ref_mask)
    l_ren, m_ren = _crop_luma_and_mask(ren_img, ren_mask)
    if not m_ref.any() or not m_ren.any():
        return dict(texture_energy_ratio=1.0, contrast_ratio=1.0, lookdev_warnings=[])

    def _lap_energy(luma, m):
        lap = (4.0 * luma[1:-1, 1:-1]
               - luma[:-2, 1:-1] - luma[2:, 1:-1]
               - luma[1:-1, :-2] - luma[1:-1, 2:])
        return float(np.mean(np.abs(lap[m[1:-1, 1:-1]])))

    e_ref = _lap_energy(l_ref, m_ref)
    e_ren = _lap_energy(l_ren, m_ren)
    c_ref = float(np.std(l_ref[m_ref]))
    c_ren = float(np.std(l_ren[m_ren]))
    tex_ratio = float(e_ren / max(e_ref, 1e-3)) if e_ref >= 1.5 else 1.0
    con_ratio = float(c_ren / max(c_ref, 1e-3)) if c_ref >= 6.0 else 1.0
    warnings = []
    if e_ref >= 3.0 and tex_ratio < 0.62:
        warnings.append(f"flat_texture (energy_ratio={tex_ratio:.2f})")
    if c_ref >= 12.0 and con_ratio < 0.68:
        warnings.append(f"flat_lighting_or_low_ao (contrast_ratio={con_ratio:.2f})")
    return dict(
        texture_energy_ratio=round(tex_ratio, 4),
        contrast_ratio=round(con_ratio, 4),
        lookdev_warnings=warnings,
    )


def bbox_align_mask(mask, size=256, pad=12):
    """Crop a binary mask to its tight bounding box and center-fit onto a square canvas."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros((size, size), dtype=bool)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ch, cw = crop.shape
    scale = (size - 2 * pad) / max(ch, cw)
    nh, nw = max(1, int(round(ch * scale))), max(1, int(round(cw * scale)))
    im = Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), Image.NEAREST)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas) >= 128


def split_turnaround_sheet(sheet_img, rows=2, cols=4):
    """Split a single turnaround sheet image into (rows * cols) ordered cell images."""
    if rows < 1 or cols < 1:
        raise ValueError("Grid rows and cols must be >= 1")
    im = sheet_img.copy() if isinstance(sheet_img, Image.Image) else Image.open(sheet_img)
    mode = "RGBA" if "A" in im.getbands() else "RGB"
    im = im.convert(mode)
    w, h = im.size
    cw, ch = w / cols, h / rows
    cells = []
    for r in range(rows):
        for c in range(cols):
            box = (int(round(c * cw)), int(round(r * ch)),
                   int(round((c + 1) * cw)), int(round((r + 1) * ch)))
            cells.append(im.crop(box))
    return cells


def parse_grid(grid_str):
    parts = grid_str.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected grid like 2x4 or 1x4, got {grid_str!r}")
    return int(parts[0]), int(parts[1])


def compare_pair(ref_img, ren_img, size=256, ref_mask=None):
    """Return (iou, mean_rgb_delta, diff_image) for one reference/render view pair."""
    m_ref_raw = (load_binary_mask(ref_mask, target_size=ref_img.size)
                 if ref_mask is not None else extract_foreground_mask(ref_img))
    m_ren_raw = extract_foreground_mask(ren_img)
    m_ref = bbox_align_mask(m_ref_raw, size=size)
    m_ren = bbox_align_mask(m_ren_raw, size=size)
    inter = int((m_ref & m_ren).sum())
    union = int((m_ref | m_ren).sum())
    iou = float(inter / max(union, 1))

    ref_arr = np.asarray(ref_img.convert("RGB"), dtype=np.float32)
    ren_arr = np.asarray(ren_img.convert("RGB"), dtype=np.float32)
    mean_ref = ref_arr[m_ref_raw].mean(axis=0) if m_ref_raw.any() else np.zeros(3)
    mean_ren = ren_arr[m_ren_raw].mean(axis=0) if m_ren_raw.any() else np.zeros(3)
    color_delta = float(np.linalg.norm(mean_ref - mean_ren))

    diff = np.zeros((size, size, 3), dtype=np.uint8)
    diff[m_ref & m_ren] = [215, 220, 220]   # overlap (gray)
    diff[m_ref & ~m_ren] = [245, 95, 55]    # missing in render (orange)
    diff[m_ren & ~m_ref] = [25, 185, 195]   # excess in render (cyan)
    return iou, color_delta, Image.fromarray(diff)


CUT_SIDES = ("top", "bottom", "left", "right")


def cut_like_reference(ref_img, ren_img, side, ref_mask=None):
    """Return the render without what the reference picture cuts off at ``side``.

    A chain that runs out of the picture has no end to line up with. The render is cut where what is left has the
    proportions of the reference; where several cuts do, the one whose outline fits best is taken.
    """
    if side not in CUT_SIDES:
        raise ValueError(f"the cut side must be one of {', '.join(CUT_SIDES)}")
    ref, ren = _open_preserve_alpha(ref_img), _open_preserve_alpha(ren_img)
    m_ref = load_binary_mask(ref_mask, target_size=ref.size) if ref_mask is not None else extract_foreground_mask(ref)
    m_ren = extract_foreground_mask(ren)
    if not m_ref.any() or not m_ren.any():
        return ren
    turn = {"top": 0, "right": 1, "bottom": 2, "left": 3}[side]  # quarter turns that bring the cut side up
    a, b = np.rot90(m_ref, turn), np.rot90(m_ren, turn).copy()
    (ya, xa), rows = np.where(a), np.flatnonzero(b.any(axis=1))[::-1]  # from the far end towards the cut
    left = np.minimum.accumulate(b[rows].argmax(axis=1))
    right = np.maximum.accumulate(b.shape[1] - b[rows][:, ::-1].argmax(axis=1))
    shape = (rows[0] + 1 - rows) / (right - left)
    off = np.abs(np.log(shape * (np.ptp(xa) + 1) / (np.ptp(ya) + 1)))
    near = np.flatnonzero(off <= off.min() + 0.03)
    goal = bbox_align_mask(a, 128, 4)

    def fit(cut):
        part = bbox_align_mask(b[cut:], 128, 4)
        return (part & goal).sum() / max((part | goal).sum(), 1)
    b[:max((int(rows[k]) for k in near[::max(1, len(near) // 40)]), key=fit)] = False
    keep = np.rot90(b, -turn)
    return Image.fromarray(np.dstack([np.asarray(ren.convert("RGB")), (keep * 255).astype(np.uint8)]), "RGBA")


def _figure_crop(img, mask, size):
    """Return the figure cut out at its bounding box as an RGB array of (width, height) ``size`` and its mask."""
    ys, xs = np.where(mask)
    if not len(ys):
        return np.zeros((size[1], size[0], 3), np.float32), np.zeros((size[1], size[0]), bool)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    rgb = np.asarray(_to_preview_rgb(img).crop(box).resize(size, Image.BICUBIC), dtype=np.float32)
    inside = Image.fromarray((mask[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8)).resize(size, Image.NEAREST)
    return rgb, np.asarray(inside) >= 128


def sheet_turn(refs, renders):
    """Return 1 if the reference views turn the way the renders do, -1 if they turn the other way.

    studio.py's second view shows the model's +X side; many sheets show the other side second, and pairing
    them in order would compare every side view with its mirror image.
    """
    count = len(refs)
    if count < 3 or count != len(renders):
        return 1
    refs, renders = [[Image.open(i) if not isinstance(i, Image.Image) else i for i in group] for group in (refs, renders)]
    ref_masks, ren_masks = ([extract_foreground_mask(i) for i in group] for group in (refs, renders))

    def likeness(i, j):
        a, b = bbox_align_mask(ref_masks[i], 128, 4), bbox_align_mask(ren_masks[j], 128, 4)
        outline = (a & b).sum() / max((a | b).sum(), 1)
        (p, m), (q, n) = _figure_crop(refs[i], ref_masks[i], (24, 48)), _figure_crop(renders[j], ren_masks[j], (24, 48))
        both = m & n
        if both.sum() < 20:
            return outline
        x, y = p[both] - p[both].mean(axis=0), q[both] - q[both].mean(axis=0)
        return outline + float((x * y).sum() / max(np.sqrt((x ** 2).sum() * (y ** 2).sum()), 1e-6))
    sides = [i for i in range(1, count) if i * 2 != count]
    same, other = (sum(likeness(i, way * i % count) for i in sides) for way in (1, -1))
    return -1 if other > same else 1


def closeups(pairs, output_png, cell=300):
    """Save reference and render side by side, enlarged, for up to four views, and return the pictures' paths.

    Every view gets its own picture, NAME_1.png and on. The object is cut into rows, enlarged so that its
    longer side takes four or five windows, so a car or a pot is enlarged as much as a slender figure.
    """
    chosen, output_png, saved = pairs[::max(1, len(pairs) // 4)][:4], Path(output_png), []
    output_png.parent.mkdir(parents=True, exist_ok=True)
    label_h, gap = 20, 10
    for number, item in enumerate(chosen, 1):
        frames = [_figure_frame(item[1], item[3] if len(item) > 3 else None), _figure_frame(item[2])]
        if None in frames:
            continue
        wide = max(f[3] / f[4] for f in frames)  # in heights of the object
        window = max(wide, 1.0) / (4 if 0.4 < wide < 2.5 else 5)
        across, down = max(1, int(np.ceil(wide / window - 0.15))), max(1, int(np.ceil(1 / window - 0.15)))
        board = Image.new("RGB", (across * cell * 2 + gap, down * (cell + label_h)), (248, 245, 240))
        draw = ImageDraw.Draw(board)
        for side, (rgb, left, top, width, height) in enumerate(frames):
            for row in range(down):
                middle = (left + width / 2, top + height * (row + 0.5) / down)
                x, y = side * (across * cell + gap), row * (cell + label_h)
                strip = _window(rgb, middle, across * window * height / 2, window * height / 2)
                board.paste(strip.resize((across * cell, cell), Image.LANCZOS), (x, y + label_h))
                draw.text((x + 4, y + 4), f"{item[0]} {'render' if side else 'reference'}, row {row + 1} of {down}",
                          fill=(30, 30, 30))
        saved.append(output_png.with_name(f"{output_png.stem}_{number}{output_png.suffix}"))
        board.save(saved[-1])
    return saved


def _figure_frame(source, given_mask=None):
    """Return the picture and its object's left, top, width and height, or None if there is no object."""
    img = _open_preserve_alpha(source)
    mask = load_binary_mask(given_mask, target_size=img.size) if given_mask is not None else extract_foreground_mask(img)
    ys, xs = np.where(mask)
    if not len(ys):
        return None
    return _to_preview_rgb(img), int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1


def _window(rgb, middle, reach, reach_up=None):
    """Cut a box out of a picture, ``reach`` to each side, continuing the corner color past the picture's edge."""
    up = reach if reach_up is None else reach_up
    box = [int(round(v)) for v in (middle[0] - reach, middle[1] - up, middle[0] + reach, middle[1] + up)]
    cut = Image.new("RGB", (max(1, box[2] - box[0]), max(1, box[3] - box[1])), rgb.getpixel((0, 0)))
    cut.paste(rgb, (-box[0], -box[1]))
    return cut


def read_plan(path, model_report=None):
    """Return the pieces of a plan file, checked: [{"piece", "box", "view", ...}]. See docs/PIECES.md."""
    plan = json.loads(Path(path).read_text())
    rows = plan.get("pieces") if isinstance(plan, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'{path} needs a list "pieces"')
    names = [row.get("piece") for row in rows]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("every entry of the plan needs its own \"piece\" name")
    for row in rows:
        for worn in row.get("over", []):
            if worn not in names:
                raise ValueError(f"{row['piece']} is over {worn}, which is not in the plan")
        box = row.get("box")
        if box is None and not row.get("inferred"):
            raise ValueError(f"{row['piece']} needs a \"box\", or \"inferred\": true if no view shows it")
        if box is not None and not (len(box) == 4 and box[0] < box[2] and box[1] < box[3]):
            raise ValueError(f"the box of {row['piece']} must be [left, top, right, bottom]")
    if model_report is not None:
        built = set(model_report.get("pieces", {}))
        missing = [n for n in names if n not in built]
        if missing:
            raise ValueError("planned but not built: " + ", ".join(missing))
    return rows


def piece_board(rows, pairs, output_png, cell=360):
    """Save reference and render of every piece side by side, cut out at its box and enlarged.

    A box is [left, top, right, bottom] as fractions of the figure's own bounding box in that view, so the same
    box fits the reference and the render.
    """
    shown = [row for row in rows if row.get("box") is not None]
    if not shown:
        raise ValueError("no piece of the plan has a box, so there is nothing to compare")
    across, label_h, gap = 3, 20, 10
    lines = -(-len(shown) // across)
    board = Image.new("RGB", ((2 * cell + gap) * across, (cell + label_h) * lines), (248, 245, 240))
    draw = ImageDraw.Draw(board)
    frames = {}
    for k, row in enumerate(shown):
        view = int(row.get("view", 0))
        if not 0 <= view < len(pairs):
            raise ValueError(f"{row['piece']} asks for view {view}, but there are {len(pairs)}")
        if view not in frames:
            given = pairs[view][3] if len(pairs[view]) > 3 else None
            frames[view] = [_figure_frame(pairs[view][1], given), _figure_frame(pairs[view][2])]
            if None in frames[view]:
                raise ValueError(f"no object found in view {view}")
        x, y = (k % across) * (2 * cell + gap), (k // across) * (cell + label_h)
        for side, (rgb, left, top, wide, tall) in enumerate(frames[view]):
            a, b, c, d = row["box"]
            middle = (left + wide * (a + c) / 2, top + tall * (b + d) / 2)
            reach = max(wide * (c - a), tall * (d - b)) * 0.56
            board.paste(_window(rgb, middle, reach).resize((cell, cell), Image.LANCZOS), (x + side * cell, y + label_h))
            draw.text((x + side * cell + 4, y + 4), f"{row['piece']}: {'render' if side else 'reference'}", fill=(30, 30, 30))
    Path(output_png).parent.mkdir(parents=True, exist_ok=True)
    board.save(output_png)


def _figure_height(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    return int(rows[-1] - rows[0] + 1) if len(rows) else 0


def smooth_area_share(img, mask, height=SMOOTH_FIGURE_HEIGHT):
    """Return the share of the figure that is plain: blocks with almost no change in brightness.

    Seams and embroidery raise the average edge energy of a model built from bare shapes, but the
    panels between them stay plain, while cloth, fibers and displaced surfaces vary everywhere.
    The figure is scaled to ``height`` first. Compare two images at the height of the smaller figure:
    enlarging a small one would blur it and make it read as plain.
    """
    ys, xs = np.where(mask)
    if not len(ys):
        return 0.0
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    block = SMOOTH_BLOCK_PX
    height = max(block, int(height))
    size = (max(block, round((x1 - x0) * height / (y1 - y0))), height)
    luma = np.asarray(img.convert("L").crop((x0, y0, x1, y1)).resize(size, Image.LANCZOS), dtype=np.float32)
    inside = np.asarray(
        Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8)).resize(size, Image.NEAREST)) >= 128
    rows, cols = size[1] // block, size[0] // block

    def in_blocks(values):
        return values[:rows * block, :cols * block].reshape(rows, block, cols, block).swapaxes(1, 2).reshape(rows, cols, -1)

    whole = in_blocks(inside).all(axis=2)
    if not whole.any():
        return 0.0
    levels = in_blocks(luma)
    plain = levels.std(axis=2) < SMOOTH_BLOCK_VARIATION * levels.mean(axis=2) + SMOOTH_ROUNDING
    return float(np.mean(plain[whole]))


def _open_preserve_alpha(item):
    if isinstance(item, Image.Image):
        return item.convert("RGBA" if "A" in item.getbands() else "RGB")
    with Image.open(item) as im:
        return im.convert("RGBA" if "A" in im.getbands() else "RGB")


def _to_preview_rgb(im):
    if "A" in im.getbands():
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, im.convert("RGBA")).convert("RGB")
    return im.convert("RGB")


def audit_views(pairs, output_png, report_json=None):
    """Run single- or multi-view audit with anchor registration and signed proportion hints."""
    cols = min(4, max(1, len(pairs)))
    rows = (len(pairs) + cols - 1) // cols
    cell_w, cell_h = 470, 310
    sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), (248, 245, 240))
    draw = ImageDraw.Draw(sheet)
    results = []

    for idx, entry in enumerate(pairs):
        if len(entry) == 4:
            label, ref_src, ren_src, mask_src = entry
        else:
            label, ref_src, ren_src = entry
            mask_src = None
        ref_im = _open_preserve_alpha(ref_src)
        ren_im = _open_preserve_alpha(ren_src)
        m_ref_raw = (load_binary_mask(mask_src, target_size=ref_im.size)
                     if mask_src is not None else extract_foreground_mask(ref_im))
        m_ren_raw = extract_foreground_mask(ren_im)
        iou, cdelta, diff_im = compare_pair(ref_im, ren_im, ref_mask=m_ref_raw)
        hints = diagnose_differences(m_ref_raw, m_ren_raw)
        lookdev = texture_and_contrast_metrics(ref_im, ren_im, m_ref_raw, m_ren_raw)
        color_warnings = [f"color_shift (delta={cdelta:.0f})"] if cdelta > MAX_COLOR_DELTA else []
        shared_height = min(SMOOTH_FIGURE_HEIGHT, _figure_height(m_ren_raw), _figure_height(m_ref_raw))
        if shared_height < SMOOTH_MIN_HEIGHT:
            # Too few pixels to tell cloth from a plain surface: say so instead of reporting a pass.
            smooth_ren = smooth_excess = None
            smooth_warnings = [f"smooth_not_measured (figure under {SMOOTH_MIN_HEIGHT} px tall)"]
        else:
            smooth_ren = smooth_area_share(_to_preview_rgb(ren_im), m_ren_raw, shared_height)
            smooth_excess = smooth_ren - smooth_area_share(_to_preview_rgb(ref_im), m_ref_raw, shared_height)
            smooth_warnings = ([f"smooth_surface (excess={smooth_excess:.2f})"]
                               if smooth_excess > MAX_SMOOTH_EXCESS else [])
        mark_ref, warn_ref = silhouette_marks(m_ref_raw)
        mark_ren, warn_ren = silhouette_marks(m_ren_raw)
        results.append(dict(
            view=label,
            iou=round(iou, 5),
            color_delta_rgb=round(cdelta, 2),
            texture_energy_ratio=lookdev["texture_energy_ratio"],
            contrast_ratio=lookdev["contrast_ratio"],
            smooth_area_share=None if smooth_ren is None else round(smooth_ren, 4),
            smooth_area_excess=None if smooth_excess is None else round(smooth_excess, 4),
            diagnostics=hints,
            warnings=sorted(set(
                warn_ref + warn_ren + lookdev["lookdev_warnings"] + color_warnings + smooth_warnings)),
        ))

        col, row = idx % cols, idx // cols
        ox, oy = col * cell_w, row * cell_h
        p_ref = _to_preview_rgb(ref_im)
        p_ren = _to_preview_rgb(ren_im)
        rects = registered_frames([p_ref, p_ren], [mark_ref, mark_ren], 165, 232)
        for slot, (im_rgb, (dx, dy, rw, rh)) in enumerate(zip((p_ref, p_ren), rects)):
            box_x = ox + 6 + slot * 172
            box_y = oy + 30
            panel = Image.new("RGB", (165, 232), (240, 236, 230))
            panel.paste(im_rgb.resize((rw, rh), Image.BICUBIC), (dx, dy))
            sheet.paste(panel, (box_x, box_y))
        sheet.paste(diff_im.resize((104, 104), Image.NEAREST), (ox + 356, oy + 92))
        draw.text((ox + 8, oy + 8), f"{label} | IoU: {iou:.3f} | dRGB: {cdelta:.1f}", fill=(30, 30, 30))
        sub_notes = color_warnings + smooth_warnings + hints[:2] + lookdev["lookdev_warnings"][:1]
        if sub_notes:
            draw.text((ox + 8, oy + 272), " | ".join(sub_notes)[:68], fill=(165, 62, 28))

    Path(output_png).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_png)
    mean_iou = float(np.mean([r["iou"] for r in results])) if results else 0.0
    min_iou = float(np.min([r["iou"] for r in results])) if results else 0.0
    mean_tex = float(np.mean([r["texture_energy_ratio"] for r in results])) if results else 1.0
    mean_con = float(np.mean([r["contrast_ratio"] for r in results])) if results else 1.0
    summary = dict(
        mode="single_view" if len(results) == 1 else "multi_view",
        view_count=len(results),
        mean_iou=round(mean_iou, 5),
        min_iou=round(min_iou, 5),
        max_color_delta_rgb=max((r["color_delta_rgb"] for r in results), default=0.0),
        mean_texture_energy_ratio=round(mean_tex, 4),
        mean_contrast_ratio=round(mean_con, 4),
        max_smooth_area_excess=max(
            (r["smooth_area_excess"] for r in results if r["smooth_area_excess"] is not None), default=None),
        views=results,
    )
    if report_json:
        Path(report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(report_json).write_text(json.dumps(summary, indent=2))
    return summary


def _pick_single_render(ren_path):
    """Resolve a single render file directly or auto-pick matched/front/hero inside a folder."""
    if ren_path.is_file():
        return ren_path
    for candidate in ("matched.png", "v0.png", "front.png", "hero.png"):
        p = ren_path / candidate
        if p.exists():
            return p
    imgs = sorted(p for p in ren_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if len(imgs) == 1:
        return imgs[0]
    raise SystemExit(f"Could not pick a single render inside {ren_path}; pass an explicit image file.")


def _collect_turnaround_renders(ren_dir, expected_count):
    """Prefer studio.py's v0..vN renders if present; otherwise fall back to sorted images."""
    numbered = [ren_dir / f"v{i}.png" for i in range(expected_count)]
    ring = [ren_dir / f"v{i}.png" for i in range(8)]  # --turntable8 goes round in eighths
    if expected_count in (2, 4) and all(p.exists() for p in ring):
        return ring[::8 // expected_count]
    if all(p.exists() for p in numbered):
        return numbered
    return sorted(p for p in ren_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Single-view & multi-view Silhouette IoU + signed proportion QA gate."
    )
    cli.add_argument("ref_source", type=Path, nargs="?",
                     help="Single reference image OR folder of reference views (omit when using --sheet)")
    cli.add_argument("ren_source", type=Path,
                     help="Single rendered image OR folder of matched renders")
    cli.add_argument("output", type=Path, help="Output contact sheet PNG path")
    cli.add_argument("--sheet", type=Path, default=None,
                     help="Single turnaround sheet image to auto-crop into grid views")
    cli.add_argument("--grid", type=str, default="2x4",
                     help="Turnaround sheet grid as ROWSxCOLS when using --sheet (default: 2x4)")
    cli.add_argument("--ref-mask", type=Path, default=None,
                     help="Optional binary foreground mask (white=object) for cluttered single-view photos")
    cli.add_argument("--minimum", type=float, default=0.75, help="Minimum required IoU in every view")
    cli.add_argument("--min-texture-ratio", type=float, default=0.0,
                     help="Optional minimum interior texture-energy ratio vs reference (e.g. 0.62 to block flat plastic)")
    cli.add_argument("--max-color-delta", type=float, default=MAX_COLOR_DELTA,
                     help="Largest accepted mean RGB color distance in any view (default: %(default)s)")
    cli.add_argument("--max-smooth-excess", type=float, default=MAX_SMOOTH_EXCESS,
                     help="Largest share of the figure that may be plain in any view beyond what is plain "
                          "in the reference (default: %(default)s)")
    cli.add_argument("--ref-cut", choices=CUT_SIDES, default=None,
                     help="Side at which the reference picture cuts the object off: the render is compared only as far")
    cli.add_argument("--plan", type=Path, default=None,
                     help="Plan of the pieces (docs/PIECES.md): saves a picture of every piece beside its reference, "
                          "and fails if one is missing from report.json beside the renders")
    cli.add_argument("--turn", type=int, choices=(-1, 0, 1), default=0,
                     help="1 if the sheet's second view shows the model's +X side, -1 if it shows the other side; "
                          "0 finds out (default)")
    cli.add_argument("--report", type=Path, default=None, help="Optional JSON metrics report path")
    args = cli.parse_args()

    if args.sheet is not None:
        gr, gc = parse_grid(args.grid)
        ref_imgs = split_turnaround_sheet(args.sheet, rows=gr, cols=gc)
        if len(ref_imgs) == 1:
            pairs = [("v0_single", ref_imgs[0], _pick_single_render(args.ren_source), args.ref_mask)]
        else:
            rens = _collect_turnaround_renders(args.ren_source, len(ref_imgs))
            if len(rens) != len(ref_imgs):
                raise SystemExit(f"Sheet produced {len(ref_imgs)} cells vs {len(rens)} renders in {args.ren_source}")
            turn = args.turn or sheet_turn(ref_imgs, rens)
            if turn < 0:
                print("NOTE: the sheet turns the other way round from the renders, so its view 1 is compared with "
                      f"render {len(rens) - 1}, and so on. Pass --turn 1 if that is wrong.", file=sys.stderr)
            pairs = [(f"v{i}", r_im, rens[turn * i % len(rens)]) for i, r_im in enumerate(ref_imgs)]
    else:
        if args.ref_source is None:
            cli.error("Provide ref_source (image or folder) or --sheet")
        if args.ref_source.is_file():
            ren_file = _pick_single_render(args.ren_source)
            pairs = [(f"single_{args.ref_source.stem}", args.ref_source, ren_file, args.ref_mask)]
        else:
            refs = sorted(p for p in args.ref_source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            if len(refs) == 1:
                pairs = [(f"single_{refs[0].stem}", refs[0], _pick_single_render(args.ren_source), args.ref_mask)]
            else:
                rens = _collect_turnaround_renders(args.ren_source, len(refs))
                if not refs or len(refs) != len(rens):
                    raise SystemExit(f"Expected matching view counts (found {len(refs)} refs vs {len(rens)} renders)")
                pairs = [(f"v{i}_{r.stem}", r, n) for i, (r, n) in enumerate(zip(refs, rens))]

    if args.ref_cut:
        pairs = [(p[0], p[1], cut_like_reference(p[1], p[2], args.ref_cut, p[3] if len(p) > 3 else None), *p[3:]) for p in pairs]
    summary = audit_views(pairs, args.output, args.report)
    print(json.dumps(summary, indent=2))
    close = args.output.with_name(f"{args.output.stem}_closeups.png")
    shots = closeups(pairs, close)
    if args.plan is not None:
        built = (args.ren_source if args.ren_source.is_dir() else args.ren_source.parent) / "report.json"
        try:
            rows = read_plan(args.plan, json.loads(built.read_text()) if built.exists() else None)
            board = args.output.with_name(f"{args.output.stem}_pieces.png")
            piece_board(rows, pairs, board)
        except ValueError as problem:
            raise SystemExit(f"Plan: {problem}") from problem
        print(f"LOOK: open {board} and judge every piece on its own.", file=sys.stderr)
    print(f"LOOK: open {', '.join(map(str, shots))} and compare every pair. The numbers cannot see a wrong shape, edge, "
          "pattern size, surface or missing part.", file=sys.stderr)
    failed = [f"{v['view']} {v['iou']:.4f}" for v in summary["views"] if v["iou"] < args.minimum]
    if failed:
        raise SystemExit(f"IoU below minimum {args.minimum:.4f} in {', '.join(failed)}")
    if args.min_texture_ratio > 0.0 and summary["mean_texture_energy_ratio"] < args.min_texture_ratio:
        raise SystemExit(
            f"Mean texture energy ratio {summary['mean_texture_energy_ratio']:.4f} "
            f"below minimum {args.min_texture_ratio:.4f} (flat plastic render)"
        )
    if (summary["max_smooth_area_excess"] or 0.0) > args.max_smooth_excess:
        raise SystemExit(
            f"Smooth area {summary['max_smooth_area_excess']:.4f} above maximum {args.max_smooth_excess:.4f}: "
            "too much of the model is plain where the reference has cloth, fibers or relief. If that area is polished "
            "metal, glass or glaze in the reference, do not roughen it to pass: use --max-smooth-excess 0.15 and say so"
        )
    if summary["max_color_delta_rgb"] > args.max_color_delta:
        raise SystemExit(
            f"Color difference {summary['max_color_delta_rgb']:.1f} above maximum {args.max_color_delta:.1f}"
        )
