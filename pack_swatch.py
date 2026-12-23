"""Seal seams and anchor normals on a 2x2 material swatch atlas (pure NumPy + Pillow).

Adapted from Humanoit's pack-swatch.mjs (MIT License, Avetis Zakharyan).
Expects a square 2x2 pixel-registered swatch atlas:
  - Upper-left:  height (white = peaks)
  - Upper-right: tangent-space OpenGL +Y normal map
  - Lower-left:  grayscale perceptual roughness (white = rough)
  - Lower-right: local ambient occlusion (white = exposed)

Outputs a ready-to-use reference-to-3d tile folder (`color.jpg`, `normal.png`, `orm.png`):

    python pack_swatch.py swatch_2x2.png tiles/custom_fabric --size 1024
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def _find_period(height, vertical, min_period, max_period, overlap):
    """Find the periodic repeat step minimizing squared height mismatch across the overlap."""
    best_score = float("inf")
    best_d = min_period
    span_b = min(height.shape[1 if vertical else 0] - overlap, 440)
    a_idx = np.arange(0, overlap, 2)
    b_idx = np.arange(0, span_b, 3)
    for d in range(min_period, max_period + 1):
        if vertical:
            diff = height[a_idx[:, None], b_idx[None, :]] - height[(a_idx + d)[:, None], b_idx[None, :]]
        else:
            diff = height[b_idx[:, None], a_idx[None, :]] - height[b_idx[:, None], (a_idx + d)[None, :]]
        score = float(np.sum(diff * diff))
        if score < best_score:
            best_score = score
            best_d = d
    return best_d


def _standardize(arr):
    mean = float(arr.mean())
    dev = float(arr.std())
    return (arr - mean) / max(6.0, dev)


def _align_slope(slope, normal_chan):
    """Re-anchor generated/photographed normal component to periodic height slope."""
    s_dev = float(slope.std())
    s = (slope - float(slope.mean())) / max(1e-6, s_dev)
    n_dev = float(normal_chan.std())
    n_norm = (normal_chan - float(normal_chan.mean())) / max(1e-6, n_dev)
    corr = float(np.clip(np.mean(n_norm * s), -1.0, 1.0))
    blend = min(0.72, abs(corr))
    sign = 1.0 if corr >= 0 else -1.0
    aligned = s * (1.0 - blend) + normal_chan * (blend * sign)
    return aligned, corr


def pack_swatch(source_atlas, dest_folder, output_size=1024, base_roughness=0.72, metallic=0.0):
    """Process a 2x2 swatch atlas into seamless `color.jpg`, `normal.png`, `orm.png`.

    Returns a diagnostics dict with detected repeat `(period_x, period_y)` and
    `(corr_x, corr_y)` normal-vs-height correlations.
    """
    dest = Path(dest_folder)
    dest.mkdir(parents=True, exist_ok=False)

    with Image.open(source_atlas) as im:
        atlas = np.asarray(im.convert("RGB").resize((1024, 1024), Image.BICUBIC), dtype=np.float32)

    q = 512
    margin = 8
    overlap = 40
    # Crop each quadrant inside its inner margin to exclude divider seams.
    h_q = atlas[margin:q - margin, margin:q - margin, 1]
    nx_q = atlas[margin:q - margin, q + margin:2 * q - margin, 0]
    ny_q = atlas[margin:q - margin, q + margin:2 * q - margin, 1]
    r_q = atlas[q + margin:2 * q - margin, margin:q - margin, 1]
    ao_q = atlas[q + margin:2 * q - margin, q + margin:2 * q - margin, 1]

    max_p = h_q.shape[0] - overlap - 1
    min_p = max(128, int(max_p * 0.84))
    width = _find_period(h_q, vertical=False, min_period=min_p, max_period=max_p, overlap=overlap)
    rows = _find_period(h_q, vertical=True, min_period=min_p, max_period=max_p, overlap=overlap)

    # Cosine-feather periodic overlap across all 5 channels.
    xs_i = np.arange(width, dtype=np.float32)
    ys_i = np.arange(rows, dtype=np.float32)
    u = np.where(xs_i < overlap, 0.5 + 0.5 * np.cos(np.pi * xs_i / overlap), 0.0)[None, :]
    v = np.where(ys_i < overlap, 0.5 + 0.5 * np.cos(np.pi * ys_i / overlap), 0.0)[:, None]

    def feather(plane):
        a00 = plane[:rows, :width]
        out = (1.0 - u) * (1.0 - v) * a00
        # Only read shifted indices inside the overlap band where u > 0 or v > 0.
        out[:, :overlap] += u[:, :overlap] * (1.0 - v) * plane[:rows, width:width + overlap]
        out[:overlap, :] += (1.0 - u) * v[:overlap, :] * plane[rows:rows + overlap, :width]
        out[:overlap, :overlap] += u[:, :overlap] * v[:overlap, :] * plane[rows:rows + overlap, width:width + overlap]
        return out

    h_f = _standardize(feather(h_q))
    nx_f = _standardize(feather(nx_q))
    ny_f = _standardize(feather(ny_q))
    r_f = _standardize(feather(r_q))
    ao_f = _standardize(feather(ao_q))

    # Periodic central-difference slopes (image y points down -> flip for OpenGL +Y normal).
    dx_slope = np.roll(h_f, 1, axis=1) - np.roll(h_f, -1, axis=1)
    dy_slope = np.roll(h_f, -1, axis=0) - np.roll(h_f, 1, axis=0)
    ax, corr_x = _align_slope(dx_slope, nx_f)
    ay, corr_y = _align_slope(dy_slope, ny_f)

    # Encode unit OpenGL tangent-space normal map.
    nx_val = np.clip(ax * 0.32, -0.92, 0.92)
    ny_val = np.clip(ay * 0.32, -0.92, 0.92)
    nz_val = np.sqrt(np.maximum(0.05, 1.0 - nx_val * nx_val - ny_val * ny_val))
    inv_l = 1.0 / np.sqrt(nx_val * nx_val + ny_val * ny_val + nz_val * nz_val)
    nrm = np.stack([nx_val * inv_l, ny_val * inv_l, nz_val * inv_l], axis=-1)
    nrm_u8 = np.clip((0.5 + 0.5 * nrm) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Neutral tintable luminance albedo (bright peaks, subtle crevice depth).
    albedo = np.clip(0.88 + 0.07 * h_f, 0.55, 1.0)
    albedo_u8 = np.clip(albedo * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Physical glTF ORM (R=AO, G=Roughness, B=Metallic).
    ao_out = np.clip(0.90 + 0.10 * ao_f + 0.07 * h_f, 0.25, 1.0)
    rough_out = np.clip(float(base_roughness) + 0.12 * r_f - 0.03 * h_f, 0.06, 0.99)
    metal_out = np.full_like(ao_out, np.clip(float(metallic), 0.0, 1.0))
    orm_u8 = np.clip(np.stack([ao_out, rough_out, metal_out], axis=-1) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    n_col = int(output_size)
    n_map = max(256, n_col // 2)
    Image.fromarray(albedo_u8, mode="L").convert("RGB").resize((n_col, n_col), Image.BICUBIC).save(
        dest / "color.jpg", quality=95, subsampling=0
    )
    Image.fromarray(nrm_u8, mode="RGB").resize((n_map, n_map), Image.BICUBIC).save(
        dest / "normal.png", compress_level=1
    )
    Image.fromarray(orm_u8, mode="RGB").resize((n_map, n_map), Image.BICUBIC).save(
        dest / "orm.png", compress_level=1
    )

    return dict(
        period_x=int(width),
        period_y=int(rows),
        corr_x=round(corr_x, 4),
        corr_y=round(corr_y, 4),
        color_size=n_col,
        map_size=n_map,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Seal seams and align normals on a 2x2 swatch atlas.")
    cli.add_argument("source", type=Path, help="Input 2x2 swatch atlas PNG/JPG")
    cli.add_argument("dest", type=Path, help="Fresh destination tile folder")
    cli.add_argument("--size", type=int, default=1024, choices=[512, 1024, 2048, 4096, 8192])
    cli.add_argument("--roughness", type=float, default=0.72, help="Base perceptual roughness (0..1)")
    cli.add_argument("--metallic", type=float, default=0.0, help="Base metallic factor (0..1)")
    args = cli.parse_args()
    info = pack_swatch(args.source, args.dest, args.size, args.roughness, args.metallic)
    print(json.dumps(info, indent=2))
