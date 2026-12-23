"""Automated multi-view Silhouette IoU & color-delta QA gate (pure NumPy + Pillow).

Supports both clean white renders and vignetted studio/parchment reference sheets
(e.g. 8-angle turnaround sheets). Run outside Blender:

    python multiview_qa.py ref_dir render_dir audit_sheet.png --minimum 0.80
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def extract_foreground_mask(img_rgb, thresh_white=12.0, thresh_vignette=26.0):
    """Extract binary foreground mask on either pure white or vignetted parchment backgrounds."""
    arr = np.asarray(img_rgb.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    if float(np.median(border)) > 246.0:
        return np.linalg.norm(arr - 255.0, axis=2) > thresh_white

    # Fit a smooth 2D quadratic background surface to outer border strips to handle studio vignettes.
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
    mask[:2, :] = False
    mask[-2:, :] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    return mask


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


def compare_pair(ref_img, ren_img, size=256):
    """Return (iou, mean_rgb_delta, diff_image) for one reference/render view pair."""
    m_ref_raw = extract_foreground_mask(ref_img)
    m_ren_raw = extract_foreground_mask(ren_img)
    m_ref = bbox_align_mask(m_ref_raw, size=size)
    m_ren = bbox_align_mask(m_ren_raw, size=size)
    inter = int((m_ref & m_ren).sum())
    union = int((m_ref | m_ren).sum())
    iou = float(inter / max(union, 1))

    # Mean foreground RGB delta (0..255) to detect washed-out palettes or lost tints.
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


def audit_views(pairs, output_png, report_json=None):
    """Run multi-view audit on list of (label, ref_path, ren_path) tuples."""
    cols = min(4, max(1, len(pairs)))
    rows = (len(pairs) + cols - 1) // cols
    cell_w, cell_h = 460, 290
    sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), (248, 245, 240))
    draw = ImageDraw.Draw(sheet)
    results = []

    for idx, (label, ref_p, ren_p) in enumerate(pairs):
        with Image.open(ref_p) as r0, Image.open(ren_p) as r1:
            ref_im = r0.convert("RGB")
            ren_im = r1.convert("RGB")
        iou, cdelta, diff_im = compare_pair(ref_im, ren_im)
        results.append(dict(view=label, iou=round(iou, 5), color_delta_rgb=round(cdelta, 2)))
        col, row = idx % cols, idx // cols
        ox, oy = col * cell_w, row * cell_h
        t_ref = ref_im.copy(); t_ref.thumbnail((165, 235))
        t_ren = ren_im.copy(); t_ren.thumbnail((165, 235))
        sheet.paste(t_ref, (ox + 6, oy + 32))
        sheet.paste(t_ren, (ox + 178, oy + 32))
        sheet.paste(diff_im.resize((100, 100), Image.NEAREST), (ox + 350, oy + 90))
        draw.text((ox + 8, oy + 8), f"{label} | IoU: {iou:.3f} | dRGB: {cdelta:.1f}", fill=(30, 30, 30))

    sheet.save(output_png)
    mean_iou = float(np.mean([r["iou"] for r in results])) if results else 0.0
    min_iou = float(np.min([r["iou"] for r in results])) if results else 0.0
    summary = dict(mean_iou=round(mean_iou, 5), min_iou=round(min_iou, 5), views=results)
    if report_json:
        Path(report_json).write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Multi-view Silhouette IoU & color QA gate.")
    cli.add_argument("ref_dir", type=Path, help="Folder of reference images (v0..v7 or sorted PNG/JPG)")
    cli.add_argument("ren_dir", type=Path, help="Folder of matched render images")
    cli.add_argument("output", type=Path, help="Output contact sheet PNG path")
    cli.add_argument("--minimum", type=float, default=0.75, help="Minimum required mean IoU")
    cli.add_argument("--report", type=Path, default=None, help="Optional JSON metrics report path")
    args = cli.parse_args()

    refs = sorted(p for p in args.ref_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    rens = sorted(p for p in args.ren_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not refs or len(refs) != len(rens):
        raise SystemExit(f"Expected matching view counts (found {len(refs)} refs vs {len(rens)} renders)")

    pairs = [(f"v{i}_{r.stem}", r, n) for i, (r, n) in enumerate(zip(refs, rens))]
    summary = audit_views(pairs, args.output, args.report)
    print(json.dumps(summary, indent=2))
    if summary["mean_iou"] < args.minimum:
        raise SystemExit(f"Mean IoU {summary['mean_iou']:.4f} below minimum {args.minimum:.4f}")
