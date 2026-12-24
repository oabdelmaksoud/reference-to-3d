"""A small knitted figure with a leather satchel: a starting point for soft characters.

    python soft_tiles.py tiles/doll knit felt leather --size 1024
    blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples_soft.py out/doll tiles/doll

Metres, front at -Y, up +Z, soles on Z = 0. Copy the way it is put together, not the figure: take the parts,
sizes, stitches and colors from your own reference.
"""
import numpy as np

import detail
from soft_details import boot, curls, lock, snap, sole, strap
from soft_shapes import SoftMaterial, ball, limb, ring


def leave_face_free(ways):
    """Return where hair grows: not on the face or the neck."""
    return ~((ways[:, 1] < -0.30) & (ways[:, 2] < 0.45)) & (ways[:, 2] > -0.55)


def build(tiles=None, *_):
    skin = SoftMaterial("Skin", "d6a173", "felt", tiles)
    sweater = SoftMaterial("Sweater", "2f6b6a", "knit", tiles, seed=100)
    trousers = SoftMaterial("Trousers", "6a4a35", "knit", tiles, seed=200)
    leather = SoftMaterial("Leather", "7a4522", "leather", tiles, seed=300, rough=.55)
    hair = SoftMaterial("Hair", "5a3322", "wool", seed=400)
    rubber = detail.material("Rubber", "1f1a16", rough=.85)
    brass = detail.material("Brass", "c08a35", rough=.28, metal=1)
    black = detail.material("Eyes", "0b0908", rough=.08)
    thread = detail.material("Thread", "e6cf9c", rough=.9)

    head = ball((0, 0, .335), (.070, .066, .068))
    skin.part("Head", head)
    hair.strands("Hair", curls((0, .004, .338), (.068, .065, .067), 300, .0200, leave_face_free))
    skin.part("Nose", ball((0, -.069, .328), (.009, .008, .008)))
    for side, x in (("L", 1), ("R", -1)):
        eye = snap(head, (x * .026, -.07, .345))
        hair.strands(f"Brow_{side}", lock([(x * .014, -.067, .366), (x * .026, -.064, .370), (x * .038, -.056, .366)], .008, 7))
        detail.lathe(f"Eye_{side}", eye.point, eye.normal,
                     [(0, 0), (.0070, 0), (.0062, .0035), (.0035, .0056), (0, .0062)], black)
        sweater.part(f"Arm_{side}", limb([(x * .040, 0, .245), (x * .078, -.004, .215), (x * .098, -.014, .165)],
                                         [.021, .021, .018]), stitch=.009)
        sweater.part(f"Cuff_{side}", ring((x * .099, -.015, .158), (x * .30, -.2, -1), .0145, .0060), stitch=.007)
        skin.part(f"Hand_{side}", ball((x * .102, -.018, .139), (.015, .013, .018)))
        trousers.part(f"Leg_{side}", limb([(x * .024, 0, .140), (x * .030, 0, .085), (x * .031, 0, .040)],
                                          [.027, .025, .022]), stitch=.009)
        ankle, size = (x * .032, 0, .009), dict(length=.078, width=.050, turn=x * 8)
        upper = boot(ankle, height=.050, **size)
        leather.part(f"Boot_{side}", upper)
        detail.surface(f"Sole_{side}", sole(ankle, thickness=.009, lugs=16, **size), rubber, 256, 24)
        around = np.linspace(0, 2 * np.pi, 13)
        leather.part(f"Boot_Strap_{side}", strap(upper, np.stack(
            [x * .032 + .03 * np.cos(around), .03 * np.sin(around), np.full(13, .046)], 1), .008, .002, closed=True))
    body = limb([(0, 0, .135), (0, 0, .185), (0, 0, .245)], [.046, .050, .034], depth=.82)
    sweater.part("Body", body, stitch=.009)
    sweater.part("Collar", ring((0, 0, .266), (0, 0, 1), .028, .0105), stitch=.009)

    leather.part("Satchel", ball((.052, -.047, .135), (.030, .013, .024), boxy=.85))
    leather.part("Satchel_Flap", ball((.052, -.052, .144), (.031, .0115, .0165), boxy=.85))
    detail.torus("Buckle", (.052, -.0655, .134), (0, -1, 0), .0058, .0015, brass)
    edge = np.linspace(-1, 1, 24)
    detail.running_stitch("Satchel_Stitches", np.stack([.052 + .024 * edge, np.full(24, -.0612), np.full(24, .1165)], 1),
                          thread, pitch=.0052, radius=.0006, lift=.0006)
    # From the bag across the chest, over the other shoulder and down the back.
    knots = [(.050, -.042, .150), (.030, -.045, .185), (.002, -.045, .222), (-.024, -.030, .258),
             (-.030, .002, .272), (-.020, .032, .250), (.012, .045, .205), (.044, .030, .155)]
    leather.part("Strap", strap(body, knots, .010, .0028))
    return dict(focus=(0, -.03, .32), width=.20)
