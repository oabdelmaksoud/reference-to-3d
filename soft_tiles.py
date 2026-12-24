"""Seamless fiber-level tiles for the soft finishes in detail.py. Requires numpy and Pillow, not Blender.

The mesh carries a finish's threads and creases. These tiles carry what is too fine to model: single
fibers, the twist of a yarn, leather pores. A tile covers a real size, so at 8192 pixels one pixel is
about a hundredth of a millimetre, and its fibers follow the threads that the finish modeled.

    python soft_tiles.py tiles/fox knit leather linen --size 8192
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

import numpy as np
from PIL import Image


class Tile(NamedTuple):
    """Real size of one tile in metres, and how many modeled threads cross it (0 where none are)."""
    size: float
    threads: int = 0


# A tile's threads must be as wide as those of the finish: size / threads is the finish's pitch.
TILES: Dict[str, Tile] = {
    "burlap": Tile(0.0768, 32),
    "knit": Tile(0.0800, 16),
    "linen": Tile(0.0640),
    "felt": Tile(0.0480),
    "leather": Tile(0.0800),
    "wool": Tile(0.0480),
}
LINEN_THREADS = 80  # linen is too fine to model, so its whole weave is in the tile
ROWS_AT_ONCE = 64
WORKERS = 4


def _hash(i: np.ndarray, j: np.ndarray, seed: int) -> np.ndarray:
    """Return a repeatable random value in 0..1 for each pair of whole numbers."""
    n = (i.astype(np.uint32) * np.uint32(374761393)) ^ (j.astype(np.uint32) * np.uint32(668265263))
    n = n + np.uint32((seed * 2246822519) & 0xFFFFFFFF)
    n = (n ^ (n >> np.uint32(15))) * np.uint32(2654435761)
    n = (n ^ (n >> np.uint32(13))) * np.uint32(3266489917)
    return ((n ^ (n >> np.uint32(16))) >> np.uint32(8)).astype(np.float32) / np.float32(1 << 24)


def _noise(x: np.ndarray, y: np.ndarray, across: int, down: int, seed: int) -> np.ndarray:
    """Return smooth noise in -1..1 with one bump per unit, repeating every ``across`` by ``down`` units."""
    i, j = np.floor(x), np.floor(y)
    fx, fy = (x - i).astype(np.float32), (y - j).astype(np.float32)
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    i, j = i.astype(np.int64), j.astype(np.int64)
    i0, i1, j0, j1 = i % across, (i + 1) % across, j % down, (j + 1) % down
    top = _hash(i0, j0, seed) * (1 - fx) + _hash(i1, j0, seed) * fx
    low = _hash(i0, j1, seed) * (1 - fx) + _hash(i1, j1, seed) * fx
    return 2 * (top * (1 - fy) + low * fy) - 1


def _yarn(along: np.ndarray, across: np.ndarray, thread: np.ndarray, period: int, width: float,
          plies: int, twist: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return height in metres and shade of a twisted yarn.

    ``along`` counts yarn widths and repeats after ``period`` of them, ``across`` runs -1..1 over the
    yarn, ``thread`` is a different whole number for each thread, and ``width`` is the yarn's in metres.
    """
    round_ = np.sqrt(np.clip(1 - across * across, 0.02, 1))
    turned = np.arcsin(np.clip(across, -1, 1)) / np.pi + 0.5 + twist * along  # the plies wind around the yarn
    ply = np.abs(np.sin(np.pi * plies * turned))
    # Fibers lie along the plies: long that way, and a few hundredths of a millimetre wide.
    # Two sizes of fiber, and every thread draws its own part of the noise.
    strands = max(4, int(round(width / 45e-6)))
    few = max(3, strands // 3)
    start = np.floor(period * _hash(thread, thread * 0 + 7, seed))
    coarse = _noise((along + start) * 2.0, turned * few, 2 * period, few, seed)
    fine = _noise((along + start) * 5.0, turned * strands, 5 * period, strands, seed + 1)
    height = width * (0.050 * ply ** 0.6 + round_ * (0.012 * coarse + 0.012 * fine))
    shade = 0.80 + 0.13 * ply ** 0.5 + 0.045 * coarse + 0.075 * fine
    return height, shade


def _strands(u: np.ndarray, v: np.ndarray, size: float, width: float, layers: int, wave: float,
             seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return height in metres and shade of loose fibers lying over each other in every direction."""
    ways = ((1, 0), (1, 1), (0, 1), (-1, 1), (2, 1), (1, 2), (-2, 1), (-1, 2))  # whole steps keep the tile seamless
    height, shade = np.zeros_like(u, dtype=np.float32), np.full_like(u, 0.72, dtype=np.float32)
    for k in range(layers):
        p, q = ways[k % len(ways)]
        length = float(np.hypot(p, q))
        bend_u = wave * _noise(u * 9, v * 9, 9, 9, seed + 31 * k) + 0.3 * wave * _noise(u * 31, v * 31, 31, 31, seed + 31 * k + 1)
        bend_v = wave * _noise(u * 9, v * 9, 9, 9, seed + 31 * k + 2)
        x, y = u + bend_u, v + bend_v
        lanes = max(8, int(round(size / (width * 2.2) / length)))
        side = (-q * x + p * y) * lanes
        lane = np.floor(side)
        run = (p * x + q * y) * 6 + 0.0
        here = _noise(run, lane * 7 + 0.5, 6, 7 * lanes, seed + 31 * k + 3)  # where each fiber starts and stops
        ridge = np.sqrt(np.clip(1 - (2.4 * (side - lane - 0.5)) ** 2, 0, 1)) * np.clip(2.5 * here + 0.6, 0, 1)
        level = width * (0.35 * k / layers + 0.65) * ridge
        on_top = level > height
        tone = 0.80 + 0.16 * _hash(lane.astype(np.int64) % lanes, np.full_like(lane, k, dtype=np.int64), seed + 5)
        height = np.where(on_top, level, height)
        shade = np.where(on_top, tone * (0.86 + 0.14 * ridge), shade)
    return height.astype(np.float32), shade.astype(np.float32)


def _cells(x: np.ndarray, y: np.ndarray, count: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return how far each spot is from the crease between two random cells, and a value per cell."""
    i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    first, second = np.full(x.shape, 9.0, np.float32), np.full(x.shape, 9.0, np.float32)
    value = np.zeros(x.shape, np.float32)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            a, b = (i + di) % count, (j + dj) % count
            far = np.hypot(x - i - di - _hash(a, b, seed), y - j - dj - _hash(a, b, seed + 1)).astype(np.float32)
            closer = far < first
            second = np.where(closer, first, np.minimum(second, far))
            value = np.where(closer, _hash(a, b, seed + 2), value)
            first = np.where(closer, far, first)
    return second - first, value


def _weave(u: np.ndarray, v: np.ndarray, threads: int, size: float, seed: int, modeled: bool) -> Any:
    """Return the fibers of a plain weave with the same threads on top as detail.weave_displace()."""
    a, b = u * threads, v * threads
    ia, ib = np.floor(a), np.floor(b)
    fa, fb = np.sin(np.pi * (a - ia)), np.sin(np.pi * (b - ib))
    over = np.where((ia + ib) % 2 == 0, 1.0, -1.0)
    warp, weft = fa * (0.5 + 0.5 * over * fb), fb * (0.5 - 0.5 * over * fa)
    top = warp >= weft
    along, across = np.where(top, b, a), 2 * np.where(top, a - ia, b - ib) - 1
    thread = np.where(top, ia % threads, threads + ib % threads).astype(np.int64)
    pitch = size / threads
    height, shade = _yarn(along, across, thread, threads, pitch, 2, 0.5, seed)
    if not modeled:
        slub = _noise(along / 4, thread + 0.5, threads // 4, 1 << 16, seed + 9)
        ridge = np.maximum(warp, weft)
        height = height + pitch * 0.30 * ridge * (1 + 0.35 * slub)
        shade = shade * (0.74 + 0.26 * ridge ** 0.5) * (1 + 0.07 * slub)
    return height, shade, 0.90 - 0.05 * shade


def field(kind: str, u: np.ndarray, v: np.ndarray, seed: int = 1803) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return height in metres, neutral shade and roughness at positions 0..1 of the tile; v points up."""
    size, threads = TILES[kind]
    if kind == "burlap":
        return _weave(u, v, threads, size, seed, modeled=True)
    if kind == "linen":
        height, shade, rough = _weave(u, v, LINEN_THREADS, size, seed, modeled=False)
        return height, 1 - 0.6 * (1 - shade), rough
    if kind == "knit":
        # The same slanted legs as detail.stitch_displace().
        column = np.floor(u * threads)
        signed = 2 * (u * threads - column) - 1
        side = np.abs(signed)
        slant = v * threads - 0.75 * side
        row = np.floor(slant)
        thread = ((column % threads) * 2 + (signed > 0)) * threads + row % threads
        across = 2 * (slant - row) - 1
        height, shade = _yarn(side * 1.6, across, thread, 1 << 12, size / threads, 3, 0.42, seed)
        # Light does not reach the slanted grooves between rows, nor quite the middle of a V. They draw it.
        shade = shade * (1 - 0.50 * np.abs(across) ** 5) * (1 - 0.22 * (np.abs(2 * side - 1)) ** 8)
        return height, shade, 0.92 - 0.04 * shade
    if kind in ("felt", "wool"):
        width, layers, wave = (24e-6, 10, 0.030) if kind == "felt" else (34e-6, 7, 0.018)
        height, shade = _strands(u, v, size, width, layers, wave, seed)
        shade = 1 - 0.6 * (1 - shade)  # a dark tile would leave no room for cream or white
        return height, shade, 0.95 - 0.04 * shade
    if kind == "leather":
        bend = 0.35 * _noise(u * 40, v * 40, 40, 40, seed + 7)
        crease, tone = _cells(u * 90 + bend, v * 90 + bend, 90, seed)
        small, _ = _cells(u * 270 + bend, v * 270 - bend, 270, seed + 11)
        fine = _noise(u * 1400, v * 1400, 1400, 1400, seed + 13)
        pore, _ = _cells(u * 150, v * 150, 150, seed + 17)
        hole = np.clip(1 - 9 * (1.0 - np.clip(pore, 0, 1)), 0, 1)
        scuff = np.clip(_noise(u * 7, v * 7, 7, 7, seed + 19) + 0.6 * _noise(u * 53, v * 300, 53, 300, seed + 23) - 0.35, 0, 1)
        peb, tiny = np.clip(3.0 * crease, 0, 1) ** 0.5, np.clip(3.0 * small, 0, 1) ** 0.5
        height = 95e-6 * peb + 22e-6 * tiny + 3e-6 * fine - 40e-6 * hole
        shade = 0.60 + 0.20 * peb + 0.07 * tiny + 0.05 * (tone - 0.5) + 0.02 * fine + 0.16 * scuff - 0.15 * hole
        shade = 1 - 0.65 * (1 - shade)
        return height, shade, 0.62 - 0.14 * peb - 0.04 * tiny + 0.22 * scuff
    raise ValueError(f"Unknown kind {kind!r}: use one of {sorted(TILES)}")


def _rows(kind: str, n: int, start: int, count: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the fields for some image rows; the top row of an image has the highest v."""
    u = np.broadcast_to((np.arange(n) + 0.5) / n, (count, n))
    v = np.broadcast_to((1 - (np.arange(start, start + count) + 0.5) / n)[:, None], (count, n)) % 1.0
    return field(kind, u, v, seed)


def _to_bytes(values: np.ndarray) -> np.ndarray:
    return np.clip(values * 255 + 0.5, 0, 255).astype(np.uint8)


def generate(folder: Any, kind: str, size: int = 8192, seed: int = 1803) -> Dict[str, Any]:
    """Write color.jpg at ``size``, normal.jpg and orm.jpg at half of it, and tile.json. Returns the last."""
    if kind not in TILES:
        raise ValueError(f"Unknown kind {kind!r}: use one of {sorted(TILES)}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    half = size // 2
    color = np.empty((size, size), np.uint8)
    normal, orm = np.empty((half, half, 3), np.uint8), np.empty((half, half, 3), np.uint8)
    metres = TILES[kind].size / half

    def paint_color(start: int) -> float:
        count = min(ROWS_AT_ONCE, size - start)
        color[start:start + count] = _to_bytes(_rows(kind, size, start, count, seed)[1])
        s = color[start:start + count] / 255.0
        return float(np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4).sum())

    def paint_relief(start: int) -> None:
        count = min(ROWS_AT_ONCE, half - start)
        height, shade, rough = _rows(kind, half, start - 1, count + 2, seed)
        middle = height[1:-1]
        right = (np.roll(middle, -1, 1) - np.roll(middle, 1, 1)) / (2 * metres)
        up = (height[:-2] - height[2:]) / (2 * metres)
        n = np.stack((-right, -up, np.ones_like(right)), -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        normal[start:start + count] = _to_bytes(0.5 + 0.5 * n)
        shade, rough = shade[1:-1], np.clip(rough[1:-1], 0.05, 1)
        orm[start:start + count] = _to_bytes(np.stack((np.clip(0.45 + 0.6 * shade, 0, 1), rough, 0 * rough), -1))

    with ThreadPoolExecutor(WORKERS) as pool:
        total = sum(pool.map(paint_color, range(0, size, ROWS_AT_ONCE)))
        list(pool.map(paint_relief, range(0, half, ROWS_AT_ONCE)))
    Image.fromarray(color).convert("RGB").save(folder / "color.jpg", quality=93, subsampling=0)
    Image.fromarray(normal).save(folder / "normal.jpg", quality=95, subsampling=0)
    Image.fromarray(orm).save(folder / "orm.jpg", quality=92, subsampling=0)
    about = dict(kind=kind, pixels=size, size_m=TILES[kind].size, threads=TILES[kind].threads,
                 level=total / size ** 2)  # mean of the color in linear light, for detail.soft_finish()
    (folder / "tile.json").write_text(json.dumps(about, indent=2))
    return about


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli.add_argument("folder", type=Path, help="New folders are made here, one per kind")
    cli.add_argument("kinds", nargs="+", choices=sorted(TILES))
    cli.add_argument("--size", type=int, choices=[512, 1024, 2048, 4096, 8192], default=8192)
    cli.add_argument("--seed", type=int, default=1803)
    args = cli.parse_args()
    for name in args.kinds:
        generate(args.folder / name, name, args.size, args.seed)
