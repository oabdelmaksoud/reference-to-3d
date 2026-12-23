"""Automated single-view & multi-view Silhouette IoU + color-delta QA gate (pure NumPy + Pillow).

Supports transparent RGBA cutouts, explicit --ref-mask binary masks (for cluttered
real-world photos), pure-white renders, and vignetted studio/parchment sheets across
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
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def extract_foreground_mask(img, thresh_white=12.0, thresh_vignette=26.0, alpha_thresh=128):
    """Extract binary foreground mask from RGBA alpha, white background, or vignetted studio sheet."""
    if "A" in img.getbands():
        alpha = np.asarray(img.getchannel("A"), dtype=np.uint8)
        if int(alpha.min()) < alpha_thresh and int(alpha.max()) >= alpha_thresh:
            return alpha >= alpha_thresh

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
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
    """Run single- or multi-view audit on (label, ref, ren[, ref_mask]) tuples."""
    cols = min(4, max(1, len(pairs)))
    rows = (len(pairs) + cols - 1) // cols
    cell_w, cell_h = 460, 290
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
        iou, cdelta, diff_im = compare_pair(ref_im, ren_im, ref_mask=mask_src)
        results.append(dict(view=label, iou=round(iou, 5), color_delta_rgb=round(cdelta, 2)))
        col, row = idx % cols, idx // cols
        ox, oy = col * cell_w, row * cell_h
        t_ref = _to_preview_rgb(ref_im)
        t_ref.thumbnail((165, 235))
        t_ren = _to_preview_rgb(ren_im)
        t_ren.thumbnail((165, 235))
        sheet.paste(t_ref, (ox + 6, oy + 32))
        sheet.paste(t_ren, (ox + 178, oy + 32))
        sheet.paste(diff_im.resize((100, 100), Image.NEAREST), (ox + 350, oy + 90))
        draw.text((ox + 8, oy + 8), f"{label} | IoU: {iou:.3f} | dRGB: {cdelta:.1f}", fill=(30, 30, 30))

    Path(output_png).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_png)
    mean_iou = float(np.mean([r["iou"] for r in results])) if results else 0.0
    min_iou = float(np.min([r["iou"] for r in results])) if results else 0.0
    summary = dict(
        mode="single_view" if len(results) == 1 else "multi_view",
        view_count=len(results),
        mean_iou=round(mean_iou, 5),
        min_iou=round(min_iou, 5),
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
    if all(p.exists() for p in numbered):
        return numbered
    return sorted(p for p in ren_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Single-view & multi-view Silhouette IoU + color-delta QA gate."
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
    cli.add_argument("--minimum", type=float, default=0.75, help="Minimum required mean IoU")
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
            pairs = [(f"v{i}", r_im, ren_p) for i, (r_im, ren_p) in enumerate(zip(ref_imgs, rens))]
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

    summary = audit_views(pairs, args.output, args.report)
    print(json.dumps(summary, indent=2))
    if summary["mean_iou"] < args.minimum:
        raise SystemExit(f"Mean IoU {summary['mean_iou']:.4f} below minimum {args.minimum:.4f}")
