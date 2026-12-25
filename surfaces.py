"""Generate seamless, reusable PBR tiles outside Blender. Requires numpy and Pillow."""
import argparse
import struct
import zlib
from pathlib import Path
import numpy as np
from PIL import Image

EXTRA = {}  # textures being tried out by toolbox.py: name -> surface_field
KINDS = ("wool", "felt", "oatmeal_linen", "aged_leather",
         "brushed", "wood", "stone", "leather", "ceramic", "burlap", "organza",
         "hammered", "aged_metal")
DENTS = 9  # hammer marks along each side of a tile

# Fixed physical-frequency noise tile (512x512) sampled bilinearly so continuous
# grain and normal relief remain resolution-invariant from 512 up to 8192.
_NOISE_CACHE = {}


def _periodic_grain(u, v, seed, base_res=512):
    """Sample a deterministic seamless Gaussian noise field at fixed physical scale."""
    key = (int(seed), int(base_res))
    grid = _NOISE_CACHE.get(key)
    if grid is None:
        rng = np.random.default_rng(int(seed))
        grid = rng.standard_normal((base_res, base_res)).astype(np.float32)
        _NOISE_CACHE[key] = grid
    fu = (u % 1.0) * base_res
    fv = (v % 1.0) * base_res
    u0 = np.floor(fu).astype(np.int32) % base_res
    v0 = np.floor(fv).astype(np.int32) % base_res
    u1 = (u0 + 1) % base_res
    v1 = (v0 + 1) % base_res
    du = (fu - np.floor(fu)).astype(np.float32)
    dv = (fv - np.floor(fv)).astype(np.float32)
    c00 = grid[v0, u0]
    c10 = grid[v0, u1]
    c01 = grid[v1, u0]
    c11 = grid[v1, u1]
    return (c00 * (1 - du) + c10 * du) * (1 - dv) + (c01 * (1 - du) + c11 * du) * dv


def _tarnish(u, v, seed):
    """Return soft uneven patches, about -1..1, at several sizes."""
    return sum(w * _periodic_grain(u, v, seed + k, base_res=n) for k, (n, w) in enumerate(((5, .5), (13, .3), (37, .2))))


def _hammer_marks(u, v, seed):
    """Return overlapping shallow dents with soft ridges between them: 0 in the middle of a dent, 1 on a ridge."""
    rng = np.random.default_rng(int(seed) + 11)
    shift, weight = rng.uniform(.15, .85, (DENTS, DENTS, 2)), rng.uniform(0, .25, (DENTS, DENTS))
    x, y = np.broadcast_arrays(np.asarray(u, dtype=np.float32) % 1.0 * DENTS, np.asarray(v, dtype=np.float32) % 1.0 * DENTS)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    first = second = np.full(x.shape, 9.0, dtype=np.float32)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            a, b = i + di, j + dj
            at = shift[b % DENTS, a % DENTS]
            far = np.hypot(a + at[..., 0] - x, b + at[..., 1] - y) + weight[b % DENTS, a % DENTS]
            first, second = np.minimum(first, far), np.minimum(second, np.maximum(first, far))
    return 1.0 - np.clip((second - first) / .55, 0, 1) ** .8


def field(kind, u, v, seed):
    """Return centered height (valleys < 0, peaks > 0), neutral albedo, roughness and metallic."""
    if kind not in KINDS:
        if kind not in EXTRA:
            from toolbox import texture
            EXTRA[kind] = texture(kind)
        parts = EXTRA[kind](u, v, seed)
        shape = np.broadcast_shapes(np.shape(u), np.shape(v))
        return (*(np.broadcast_to(np.asarray(part, np.float32), shape) for part in parts[:3]), parts[3])
    a, b = 2 * np.pi * u, 2 * np.pi * v
    wave = np.sin(5 * a + 3 * b) + .45 * np.sin(13 * a - 8 * b)
    grain = _periodic_grain(u, v, seed)
    macro = _periodic_grain(u, v, seed + 101, base_res=48)
    if kind == "wool":
        phase = 24 * a + 9 * b + .45 * wave + .16 * np.sin(47 * a - 11 * b)
        # Ply groove peaks at 1.0 in recessed crevices and 0.0 on yarn crowns.
        ply = (.5 + .5 * np.cos(phase)) ** 3
        h = (0.3125 - ply) + .16 * np.sin(6 * phase + wave) + .042 * grain + .035 * macro
        return h, .90 - .16 * ply + .032 * grain + .028 * macro, .91 + .025 * wave + .018 * macro, 0
    if kind == "felt":
        # Chaotic multi-directional needle-felted wool fur (zero grid weave!) with salt-and-pepper mottling.
        warp = _periodic_grain(u, v, seed + 203, base_res=96)
        fib = np.zeros_like(grain, dtype=np.float32)
        for k, (fx, fy, w_k) in enumerate([
            (19, 7, 0.22), (-11, 23, 0.20), (29, -17, 0.18),
            (-31, -13, 0.16), (43, 19, 0.14), (-23, 41, 0.12), (53, -37, 0.10),
        ]):
            fib += w_k * np.sin(fx * a + fy * b + 1.35 * warp + 0.7 * k)
        fine = _periodic_grain(u, v, seed + 307, base_res=256)
        speck = np.clip(grain, -2.2, 2.2)
        h = 0.42 * fib + 0.18 * fine + 0.12 * macro + 0.06 * speck
        # Rich salt-and-pepper multi-tone needle-felt luminance variation (remains 100% tintable).
        albedo = 0.84 + 0.08 * fib + 0.075 * macro + 0.055 * fine + 0.045 * speck
        rough = 0.95 - 0.02 * fib + 0.015 * macro
        return h, albedo, rough, 0
    if kind == "oatmeal_linen":
        # Soft irregular slub linen/canvas with organic oatmeal speckles and warm mottling.
        slub_u = 0.35 * _periodic_grain(u, v, seed + 401, base_res=64)
        slub_v = 0.35 * _periodic_grain(u, v, seed + 409, base_res=64)
        wx = np.cos(38.0 * a + slub_u)
        wy = np.cos(36.0 * b + slub_v)
        weave = 0.5 * (np.maximum(0.0, wx) + np.maximum(0.0, wy))
        fleck_g = _periodic_grain(u, v, seed + 419, base_res=256)
        dark_fleck = np.maximum(0.0, fleck_g - 1.35) * 0.22
        light_fleck = np.maximum(0.0, -fleck_g - 1.35) * 0.14
        h = 0.58 * (weave - 0.36) + 0.09 * macro + 0.04 * grain
        albedo = 0.87 + 0.08 * (weave - 0.36) + 0.065 * macro - dark_fleck + light_fleck + 0.025 * grain
        rough = 0.89 - 0.03 * weave + 0.025 * macro
        return h, albedo, rough, 0
    if kind == "aged_leather":
        # Chunky worn pebbled boot/strap leather with subtle scuffs and dusty speckle patina.
        peb = np.abs(np.sin(29 * a + 0.8 * wave + 0.6 * macro) * np.sin(25 * b - 0.8 * wave)) ** 0.48
        dust_g = _periodic_grain(u, v, seed + 503, base_res=256)
        dust = np.maximum(0.0, dust_g - 1.50) * 0.18
        scuff = 0.05 * np.maximum(0.0, macro - 0.4)
        h = 0.62 * (peb - 0.64) + 0.07 * macro + 0.04 * grain
        albedo = 0.74 + 0.18 * peb + 0.06 * macro + dust + scuff
        rough = 0.64 - 0.10 * peb + 0.14 * dust + 0.05 * macro
        return h, albedo, rough, 0
    if kind == "brushed":
        lines = np.sin(301 * b + .3 * wave) + .55 * np.cos(173 * b + wave)
        return .08 * lines + .018 * grain, .92 + .023 * lines, .33 + .065 * lines + .025 * grain, 1
    if kind == "hammered":
        ridge, old = _hammer_marks(u, v, seed), _tarnish(u, v, seed + 300)
        return (.55 * ridge - .3 + .01 * grain, .84 + .08 * ridge + .10 * old - .05 * np.maximum(old, 0) ** 2,
                .30 - .07 * ridge - .07 * old + .02 * grain, 1)
    if kind == "aged_metal":
        old = _tarnish(u, v, seed + 300)
        way = _periodic_grain(u, v, seed + 77, base_res=64)
        scratch = np.maximum(0, np.sin(211 * a + 47 * b + 2 * way)) ** 24 + np.maximum(0, np.sin(61 * a - 197 * b + 2 * way)) ** 24
        return (.03 * old - .05 * scratch + .012 * grain, .84 + .13 * old + .05 * scratch, .34 - .10 * old - .06 * scratch + .02 * grain, 1)
    if kind == "wood":
        rings = np.sin(19 * a + 3 * wave + np.cos(2 * b))
        pores = np.maximum(0, np.sin(129 * a + wave + 2 * b)) ** 8
        return .16 * rings - .18 * pores, .81 + .1 * rings - .08 * pores + .015 * grain, .52 + .05 * rings, 0
    if kind == "stone":
        vein = np.exp(-22 * np.sin(a + 2 * b + wave) ** 2)
        return .22 * wave + .07 * grain, .76 + .08 * wave + .16 * vein + .03 * grain, .64 + .08 * wave, 0
    if kind == "leather":
        crease = np.abs(np.sin(31 * a + wave) * np.sin(27 * b - wave)) ** .45
        # Pebbles rise above 0; leather crevices sit below 0 so AO darkens creases.
        return .57 * (crease - 0.65) + .035 * grain, .72 + .22 * crease, .59 - .08 * crease, 0
    if kind == "ceramic":
        return .02 * wave + .006 * grain, .96 + .011 * grain, .21 + .015 * wave, 0
    if kind == "burlap":
        # Mathematical plain-weave over-under jute/linen burlap (spotless uniform grid).
        freq = 44.0
        wx = np.cos(freq * a)
        wy = np.cos(freq * b)
        checker = np.cos(0.5 * freq * a) * np.cos(0.5 * freq * b)
        warp = np.maximum(0.0, wx) * (0.65 + 0.35 * np.clip(checker * 2.0, -1.0, 1.0))
        weft = np.maximum(0.0, wy) * (0.65 - 0.35 * np.clip(checker * 2.0, -1.0, 1.0))
        weave = np.maximum(warp, weft)
        h = (weave - 0.44) * 0.95 + 0.025 * grain
        albedo = 0.88 + 0.14 * (weave - 0.44) + 0.022 * grain
        rough = 0.92 - 0.03 * weave + 0.015 * grain
        return h, albedo, rough, 0
    if kind == "organza":
        # Sheer fine woven silk-organza gauze (used with alpha.png + alphaMode=BLEND).
        freq = 96.0
        warp = (.5 + .5 * np.cos(freq * a)) ** 2.2
        weft = (.5 + .5 * np.cos(freq * b)) ** 2.2
        thread = np.maximum(warp, weft)
        shimmer = 0.04 * np.sin(6 * a + 4 * b)
        h = (thread - 0.48) * 0.28 + 0.012 * grain
        albedo = 0.94 + 0.05 * (thread - 0.48) + shimmer
        rough = 0.74 - 0.06 * thread + 0.02 * shimmer
        return h, albedo, rough, 0
    raise ValueError(kind)


def organza_alpha(u, v):
    """Return seamless woven gauze opacity in [0.54, 0.97] for translucent organza/tulle."""
    a, b = 2 * np.pi * u, 2 * np.pi * v
    freq = 96.0
    warp = (.5 + .5 * np.cos(freq * a)) ** 2.2
    weft = (.5 + .5 * np.cos(freq * b)) ** 2.2
    thread = np.maximum(warp, weft)
    shimmer = 0.04 * np.sin(6 * a + 4 * b)
    return np.clip(0.58 + 0.38 * thread + shimmer, 0.54, 0.97)


def write_png_16bit(path, arr_u16):
    """Write a spec-compliant 16-bit big-endian grayscale (H,W) or RGB (H,W,3) PNG using stdlib only."""
    a = np.asarray(arr_u16, dtype=">u2")
    if a.ndim == 2:
        h, w = a.shape
        color_type = 0  # 16-bit grayscale
    elif a.ndim == 3 and a.shape[2] == 3:
        h, w, _ = a.shape
        color_type = 2  # 16-bit RGB
    else:
        raise ValueError(f"Expected (H,W) or (H,W,3) uint16 array, got {a.shape}")

    raw_rows = bytearray()
    for r in range(h):
        raw_rows.append(0)  # PNG filter type 0 (None)
        raw_rows.extend(a[r].tobytes())
    compressed = zlib.compress(bytes(raw_rows), level=6)

    def _chunk(tag, payload):
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
    Path(path).write_bytes(png)


def read_png_header(path):
    """Return ``(width, height, bit_depth, color_type)`` from a PNG file's IHDR chunk."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a PNG file")
    w, h, bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
    return int(w), int(h), int(bit_depth), int(color_type)


def tangent_flow(kind, u, v, seed):
    """Return unit anisotropic tangent direction ``(tx, ty)`` in [-1, 1] for yarn ply, weave, or metal grain."""
    a, b = 2 * np.pi * u, 2 * np.pi * v
    wave = np.sin(5 * a + 3 * b) + .45 * np.sin(13 * a - 8 * b)
    if kind == "wool":
        # Follows the helical wool ply twist angle (~20.5 deg + local wave perturbation)
        ang = np.arctan2(9.0, 24.0) + 0.14 * wave
    elif kind == "brushed":
        # Fine horizontal brushed-metal grooves along U
        ang = 0.03 * wave
    elif kind == "wood":
        # Vertical wood-grain rings with organic undulation
        ang = (0.5 * np.pi) + 0.18 * np.sin(2.0 * b + 0.6 * wave)
    elif kind in ("burlap", "oatmeal_linen", "organza"):
        # Alternating warp/weft thread direction
        freq = 96.0 if kind == "organza" else (44.0 if kind == "burlap" else 38.0)
        warp_dom = np.abs(np.cos(freq * a)) >= np.abs(np.cos(freq * b))
        ang = np.where(warp_dom, 0.0, 0.5 * np.pi)
    elif kind == "felt":
        # Smooth chaotic multi-directional swirl field
        warp = _periodic_grain(u, v, seed + 203, base_res=96)
        ang = np.pi * warp
    else:
        ang = 0.25 * wave
    tx = np.cos(ang).astype(np.float32)
    ty = np.sin(ang).astype(np.float32)
    return tx, ty


def generate(folder, kind, size, seed, *, bit_depth=8, export_height=False, export_tangent=False):
    if bit_depth not in (8, 16):
        raise ValueError(f"bit_depth must be 8 or 16, got {bit_depth}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for n, color in [(size, True), (size // 2, False)]:
        x = np.arange(n, dtype=np.float32)[None, :] / n
        if color:
            base = Image.new("L", (n, n))
            alpha_img = Image.new("RGBA", (n, n)) if kind == "organza" else None
        else:
            normal = None if bit_depth == 16 else Image.new("RGB", (n, n))
            normal_u16 = np.empty((n, n, 3), dtype=np.uint16) if bit_depth == 16 else None
            height_u16 = np.empty((n, n), dtype=np.uint16) if export_height else None
            tangent_img = Image.new("RGB", (n, n)) if export_tangent else None
            orm = Image.new("RGB", (n, n))
        # Resolution-invariant derivative scale (calibrated to the 512 normal reference).
        grad_scale = 0.58 * (n / 512.0)
        for start in range(0, n, 128):
            rows_n = min(128, n - start)
            y = np.arange(start - 1, start + rows_n + 1) % n
            yv = y[:, None].astype('f') / n
            h, value, rough, metal = field(kind, x, yv, seed)

            def tile(pixels):
                return Image.fromarray(np.clip(pixels * 255 + .5, 0, 255).astype('uint8'))

            if color:
                base.paste(tile(value[1:-1]), (0, start))
                if alpha_img is not None:
                    a_px = organza_alpha(x, yv[1:-1])
                    rgba = np.empty((*a_px.shape, 4), dtype=np.uint8)
                    rgba[:, :, :3] = 255
                    rgba[:, :, 3] = np.clip(a_px * 255 + .5, 0, 255).astype(np.uint8)
                    alpha_img.paste(Image.fromarray(rgba, mode="RGBA"), (0, start))
                continue

            mid = h[1:-1]
            dx = (np.roll(mid, 1, 1) - np.roll(mid, -1, 1)) * grad_scale
            dy = (h[2:] - h[:-2]) * grad_scale
            z = 1.0 / np.sqrt(1.0 + dx * dx + dy * dy)
            nrm = .5 + .5 * np.stack((dx * z, dy * z, z), -1)
            if bit_depth == 16:
                normal_u16[start:start + rows_n] = np.clip(nrm * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
            else:
                normal.paste(tile(nrm), (0, start))
            if height_u16 is not None:
                h01 = np.clip(0.5 + 0.35 * mid, 0.0, 1.0)
                height_u16[start:start + rows_n] = np.clip(h01 * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
            if tangent_img is not None:
                tx, ty = tangent_flow(kind, x, yv[1:-1], seed)
                t_rgb = np.stack((0.5 + 0.5 * tx, 0.5 + 0.5 * ty, np.full_like(tx, 0.5)), -1)
                tangent_img.paste(tile(t_rgb), (0, start))
            # Physical crevice AO: darken recessed valleys (mid < 0), keep raised peaks bright (1.0).
            valley = np.maximum(-mid, 0.0)
            ao = np.clip(1.0 - 0.38 * valley, 0.50, 1.0)
            mask = np.stack((ao, np.clip(rough[1:-1], 0.0, 1.0),
                             np.full_like(mid, metal)), -1)
            orm.paste(tile(mask), (0, start))

        if color:
            base.convert("RGB").save(folder / "color.jpg", quality=95, subsampling=0)
            if alpha_img is not None:
                alpha_img.save(folder / "alpha.png", compress_level=1)
        else:
            if bit_depth == 16:
                write_png_16bit(folder / "normal.png", normal_u16)
            else:
                normal.save(folder / "normal.png", compress_level=1)
            if height_u16 is not None:
                write_png_16bit(folder / "height.png", height_u16)
            if tangent_img is not None:
                tangent_img.save(folder / "tangent.png", compress_level=1)
            orm.save(folder / "orm.png", compress_level=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("kind", help=f"{', '.join(KINDS)}, or a texture you kept with toolbox.py")
    p.add_argument("--size", type=int, choices=[512, 1024, 2048, 4096, 8192], default=1024)
    p.add_argument("--seed", type=int, default=1803)
    p.add_argument("--bit-depth", type=int, choices=[8, 16], default=8,
                   help="Normal map precision: 8-bit (default) or 16-bit RGB PNG")
    p.add_argument("--height", action="store_true", help="Also export 16-bit grayscale height.png")
    p.add_argument("--tangent", action="store_true", help="Also export anisotropic tangent.png flow map")
    args = p.parse_args()
    if args.kind not in KINDS:
        from toolbox import texture
        try:
            EXTRA[args.kind] = texture(args.kind)  # before the folder is made
        except (ImportError, ValueError) as problem:
            p.error(str(problem))
    generate(args.folder, args.kind, args.size, args.seed,
             bit_depth=args.bit_depth, export_height=args.height, export_tangent=args.tangent)
