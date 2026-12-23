"""Compare aligned silhouette masks. White foreground, black background."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image


def compare(reference, rendered, output):
    def read(path):
        with Image.open(path) as im:
            return np.asarray(im.convert("L")) >= 128
    a, b = read(reference), read(rendered)
    if a.shape != b.shape or any(not m.any() or m.all() for m in (a, b)):
        raise ValueError("Use matching canvases with both foreground and background")
    pixels = np.zeros((*a.shape, 3), dtype="uint8")
    pixels[a & b] = [222, 225, 224]
    pixels[a & ~b] = [246, 96, 56]
    pixels[b & ~a] = [21, 185, 193]
    with Path(output).open("xb") as f:
        Image.fromarray(pixels).save(f, "PNG")
    return float((a & b).sum()/(a | b).sum())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("reference")
    cli.add_argument("rendered")
    cli.add_argument("output")
    cli.add_argument("--minimum", type=float, required=True)
    args = cli.parse_args()
    if not 0 < args.minimum <= 1:
        cli.error("Minimum overlap must be in (0, 1]")
    score = compare(args.reference, args.rendered, args.output)
    print(f"Silhouette IoU {score:.5f}")
    if score < args.minimum:
        raise SystemExit("Revise the camera or geometry")
