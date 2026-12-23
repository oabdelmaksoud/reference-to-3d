"""Generate seamless, reusable PBR tiles outside Blender. Requires numpy and Pillow."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

KINDS = ("wool", "brushed", "wood", "stone", "leather", "ceramic")


def field(kind, u, v, seed):
    """Return height, neutral albedo, roughness and metallic on a unit tile."""
    a, b = 2*np.pi*u, 2*np.pi*v
    wave = np.sin(5*a+3*b) + .45*np.sin(13*a-8*b)
    grain = np.stack([np.random.default_rng(seed+int(row)).standard_normal(
        wave.shape[1], dtype=np.float32) for row in np.rint(v[:, 0]*wave.shape[1])])
    if kind == "wool":
        phase = 24*a + 9*b + .45*wave + .16*np.sin(47*a-11*b)
        ply = (.5+.5*np.cos(phase))**3
        h = ply + .16*np.sin(6*phase+wave) + .042*grain
        return h, .91-.14*ply+.032*grain, .91+.025*wave, 0
    if kind == "brushed":
        lines = np.sin(301*b+.3*wave)+.55*np.cos(173*b+wave)
        return .08*lines+.018*grain, .92+.023*lines, .33+.065*lines+.025*grain, 1
    if kind == "wood":
        rings = np.sin(19*a + 3*wave + np.cos(2*b))
        pores = np.maximum(0, np.sin(129*a + wave + 2*b))**8
        return .16*rings-.18*pores, .81+.1*rings-.08*pores+.015*grain, .52+.05*rings, 0
    if kind == "stone":
        vein = np.exp(-22*np.sin(a+2*b+wave)**2)
        return .22*wave+.07*grain, .76+.08*wave+.16*vein+.03*grain, .64+.08*wave, 0
    if kind == "leather":
        crease = np.abs(np.sin(31*a+wave)*np.sin(27*b-wave))**.45
        return .57*crease+.035*grain, .72+.22*crease, .59-.08*crease, 0
    if kind == "ceramic":
        return .02*wave+.006*grain, .96+.011*grain, .21+.015*wave, 0
    raise ValueError(kind)


def generate(folder, kind, size, seed):
    folder.mkdir(parents=True, exist_ok=False)
    for n, color in [(size, True), (size//2, False)]:
        x = np.arange(n, dtype=np.float32)[None, :]/n
        if color:
            base = Image.new("L", (n, n))
        else:
            normal = Image.new("RGB", (n, n))
            orm = Image.new("RGB", (n, n))
        for start in range(0, n, 128):
            # Repeat the same random row at both sides of chunk boundaries.
            y = np.arange(start-1, start+129) % n
            h, value, rough, metal = field(kind, x, y[:, None].astype('f')/n, seed)
            def tile(pixels):
                return Image.fromarray(np.clip(pixels*255+.5, 0, 255).astype('uint8'))
            if color:
                base.paste(tile(value[1:-1]), (0, start))
                continue
            mid = h[1:-1]
            dx = (np.roll(mid, 1, 1)-np.roll(mid, -1, 1))*.58
            dy = (h[2:]-h[:-2])*.58
            z = 1/np.sqrt(1+dx*dx+dy*dy)
            normal.paste(tile(.5+.5*np.stack((dx*z, dy*z, z), -1)), (0, start))
            mask = np.stack((1-.12*np.maximum(mid, 0), rough[1:-1],
                             np.full_like(mid, metal)), -1)
            orm.paste(tile(mask), (0, start))
        if color:
            base.convert("RGB").save(folder/"color.jpg", quality=95, subsampling=0)
        else:
            normal.save(folder/"normal.png", compress_level=1)
            orm.save(folder/"orm.png", compress_level=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--size", type=int, choices=[512, 1024, 2048, 4096, 8192], default=1024)
    p.add_argument("--seed", type=int, default=1803)
    args = p.parse_args()
    generate(args.folder, args.kind, args.size, args.seed)
