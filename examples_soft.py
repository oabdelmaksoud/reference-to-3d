"""A small knitted figure with a leather satchel: a starting point for soft characters.

    python soft_tiles.py tiles/doll knit felt leather --size 1024
    blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples_soft.py out/doll tiles/doll

Metres, front at -Y, up +Z, soles on Z = 0. Copy the way it is put together, not the figure: take the parts,
sizes, stitches and colors from your own reference.
"""
import numpy as np

import detail
from soft_shapes import TAU, SoftMaterial, ball, limb, ring


def curls(center, radii, count, size, seed=7):
    """Return loops of yarn spread evenly over a head, leaving the face free."""
    rng = np.random.default_rng(seed)
    k = np.arange(count) + 0.5
    height, turn = 1 - 2 * k / count, np.pi * (1 + 5 ** 0.5) * k
    out = np.stack([np.sqrt(1 - height ** 2) * np.cos(turn), np.sqrt(1 - height ** 2) * np.sin(turn), height], 1)
    out = out[~((out[:, 1] < -0.30) & (out[:, 2] < 0.45)) & (out[:, 2] > -0.55)]
    patches = []
    for way in out:
        side = detail.unit(np.cross(way, rng.normal(size=3)))
        other = np.cross(way, side)
        t = np.linspace(0, 1, 30)
        a = TAU * 1.3 * t
        r = size * (1 - 0.35 * t)
        path = (np.asarray(center) + way * np.asarray(radii) + np.outer(r * np.cos(a), side)
                + np.outer(r * np.sin(a), other) + np.outer(size * 0.7 * t, way))
        thick = size * 0.34 * np.clip(np.minimum(t, 1 - t) / 0.12, 0.25, 1) ** 0.5
        patches.append(detail.yarn(path, thick, plies=3, turns=3.5, sides=18))
    return patches


def build(tiles=None, *_):
    skin = SoftMaterial("Skin", "d6a173", "felt", tiles)
    sweater = SoftMaterial("Sweater", "2f6b6a", "knit", tiles, seed=100)
    trousers = SoftMaterial("Trousers", "6a4a35", "knit", tiles, seed=200)
    leather = SoftMaterial("Leather", "7a4522", "leather", tiles, seed=300, rough=.55)
    hair = detail.material("Hair", "4a2a1c", rough=.95)
    brass = detail.material("Brass", "c08a35", rough=.28, metal=1)
    black = detail.material("Eyes", "0b0908", rough=.08)
    thread = detail.material("Thread", "e6cf9c", rough=.9)

    skin.part("Head", ball((0, 0, .335), (.070, .066, .068)))
    detail.combine("Hair", curls((0, .006, .340), (.070, .066, .068), 190, .0130), hair)
    skin.part("Nose", ball((0, -.069, .328), (.009, .008, .008)))
    for side, x in (("L", 1), ("R", -1)):
        detail.lathe(f"Eye_{side}", (x * .026, -.0615, .345), (x * .25, -1, .05),
                     [(0, 0), (.0070, 0), (.0062, .0035), (.0035, .0056), (0, .0062)], black)
        sweater.part(f"Arm_{side}", limb([(x * .040, 0, .245), (x * .078, -.004, .215), (x * .098, -.014, .165)],
                                         [.021, .021, .018]), stitch=.009)
        sweater.part(f"Cuff_{side}", ring((x * .099, -.015, .158), (x * .30, -.2, -1), .0145, .0060), stitch=.007)
        skin.part(f"Hand_{side}", ball((x * .102, -.018, .139), (.015, .013, .018)))
        trousers.part(f"Leg_{side}", limb([(x * .024, 0, .140), (x * .030, 0, .085), (x * .031, 0, .040)],
                                          [.027, .025, .022]), stitch=.009)
        leather.part(f"Boot_{side}", ball((x * .032, -.012, .025), (.026, .038, .0235), boxy=.35))
    sweater.part("Body", limb([(0, 0, .135), (0, 0, .185), (0, 0, .245)], [.046, .050, .034], depth=.82), stitch=.009)
    sweater.part("Collar", ring((0, 0, .266), (0, 0, 1), .028, .0105), stitch=.009)

    leather.part("Satchel", ball((.052, -.047, .135), (.030, .013, .024), boxy=.85))
    leather.part("Satchel_Flap", ball((.052, -.052, .144), (.031, .0115, .0165), boxy=.85))
    detail.torus("Buckle", (.052, -.0655, .134), (0, -1, 0), .0058, .0015, brass)
    edge = np.linspace(-1, 1, 24)
    detail.running_stitch("Satchel_Stitches", np.stack([.052 + .024 * edge, np.full(24, -.0612), np.full(24, .1165)], 1),
                          thread, pitch=.0052, radius=.0006, lift=.0006)
    # From the bag across the chest, over the other shoulder and down the back.
    knots = [(.060, -.047, .156), (.030, -.052, .185), (-.004, -.046, .222), (-.034, -.022, .262),
             (-.040, .008, .266), (-.026, .040, .235), (.012, .052, .185), (.046, .040, .150)]
    detail.combine("Strap", [detail.sweep(limb(knots, [.01] * 8).path, .0032, 10, cap=True)], leather.plain)
    return dict(focus=(0, -.03, .32), width=.20)
