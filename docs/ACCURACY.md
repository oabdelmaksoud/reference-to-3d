# Calculating the shape

Looking at a picture and adjusting numbers by eye stops at some point: sizes and places stay a few percent off, however often you look again. From there on, let the kit calculate. You build every part; `shape_fit.py` moves, turns, stretches and gently bends them until the outlines match, and finds the angle each picture was really drawn from. It needs only NumPy and Pillow and takes about a minute.

## Which way, by what you were given

| Given | Do | What to expect |
| --- | --- | --- |
| The real object | 150 to 230 sharp, overlapping photos from above, around and below, [a scan](PHOTO_MATCH.md) with `--detail full`, then `scan_pieces.py` | By far the most exact. With ideal computer-made photos: 100% of the surface right for a pot with a chain (its tiniest links came out partly closed), 99.6% for a figure with loose hair, 94.5% for one with linings and deep folds. Cut into pieces: 100, 98.5 and 95%. Expect less from real photos |
| A turnaround sheet, or pictures from two or more sides | `shape_fit.py` | Surface right rose from 38 to 55%, 57 to 66% and 90 to 96% on three objects whose true shape was known, from eight outlines each |
| One picture | Nothing to calculate but the camera: depth stays a guess. Ask for a side view | Almost no gain |

"Right" means within 1% of the object's size of its true place.

## Fit a model to its pictures

```bash
blender -b --factory-startup --python-exit-code 1 -P KIT/studio.py -- my_builder.py out/v03
python3 KIT/shape_fit.py out/v03/model.glb out/v03/fitted.glb --sheet sheet.jpg --grid 2x4
blender -b --factory-startup --python-exit-code 1 -P KIT/studio.py -- my_builder.py out/v04 --fit out/v03/fitted_fit.json
python3 KIT/multiview_qa.py --sheet sheet.jpg --grid 2x4 out/v04 out/v04/audit.png --minimum 0.88
```

Fit once every part exists and the outlines already agree to about 0.80; before that, build. `--fit` gives the builder's model the calculated shape and renders `v0.png` and on from the angles of the pictures, which the check then uses. It also takes a finished GLB. Pieces, names, materials and textures stay, and the model keeps the length of its longest side and stands where it stood. Outlines give proportions, never the size in metres. Rig afterwards.

- **Which way the pictures look:** they go round in equal steps from the front. For others, say so: `--pictures front.png side.png --angles 0,90`. A `-` leaves a picture out, such as a detail or one that is cut off. The way round is found, or given with `--turn`.
- **Hard things** (furniture, machines, buildings): add `--straight`, so that nothing bends.
- **A bad outline** bends the model to the mistake. Look at `fitted_fit.png`: gray fits, orange is missing, blue is too much. `cutout.py picture.png mask.png` makes a mask to correct by hand; pass it with `--masks`.

## Real dimensions

Outlines give proportions, never the size in metres. Tell it one thing that is known:

- `--pixel-mm 1`: what a pixel of the pictures stands for.
- `--size height=1.72`, or `--size Table.height=0.75` for one piece: a length that was measured, in metres.

Everything grows with it. `report.size` in `fitted_fit.json` lists the whole and every piece in millimetres, and how far width and height are off in each picture.

## Texture details in their place

A builder that ends with `reference_paint.paint_from_reference()` (see [DETAIL.md](DETAIL.md#soft-characters-without-a-base-mesh)) needs no change if it loads the pictures of the fit, in the same order. With `--fit` every point takes its color from the pixel where the fitted model shows it, from the angle and with the perspective that were found. Wear and stains of another color than the part then come through too, except right beside another material.

This is not a copy of the picture. Detail ends at the size of a pixel. Outlines also cannot tell how far something slid along a surface: in a test with a checkered figure the painter reached 0.8 of 1 with the true shape and place, and 0.2 to 0.3 after a fit, against 0 to 0.1 without one.

Join and rename parts before you paint: a part that the fit does not know is painted as if it moved with the one around it.

## Read what it tells you

- `REBUILD Hair: stretched up to 1.8 times` or `MISSING in picture 3 ... box [...]`: the picture shows something the model lacks, and the fit can only stretch what is there. Enlarge that place, build the part, and fit again. The box counts in shares of the figure, as in `plan.json`.
- `Pictures kept back for a test`: the fit is tried without some pictures and judged by them. If they do not get better, or agree less than 0.80, the shape is left alone and the command ends with code 2. Look for a missing part, a wrong angle or a bad outline; do not force it. With two or three pictures none can be kept back, so look at the result from all sides.
- `parts` in `fitted_fit.json` lists how far each part went and how its size changed. Put large changes into the builder and fit again: a fit is best when it has little to do.
- A fit belongs to one model. After a change to the parts or their sizes `--fit` refuses it: run `shape_fit.py` again. New materials or finer textures are fine.

## A part that is missing altogether

A figure without an arm still overlaps its picture by more than 0.9. So `multiview_qa.py` also looks at every single place where the outlines part: one with more than 6% of the figure's area, or that sticks out by more than 13% of its size, fails the check whatever the overlap, and the message says where it is.

## Measure the real error

An outline can match while the shape is wrong. When there is a scan, a CAD file or another trusted model of the object:

```bash
python3 KIT/shape_error.py model.glb truth.glb --minimum 80
```

It lays one over the other at the best size, direction and place, and says how much of the surface is right. Both must stand upright and face the same way; otherwise pass `--turn 90`, or `--turn find` for things that are not round.

## When 100% is out of reach

No photo shows an arm inside a sleeve or the inner side of a lining, but the measure counts what lies closely below the outside. A scan without any error would reach 99.1% on the figure with linings. What helped, in this order: photos from below as well, 12 megapixels instead of 4, then the close-ups that `scan_plan.py` asks for. Cutting costs up to about a point, because what a piece covers is the model's guess.

## What it cannot do

It sees outlines only: a dent, a face or a fold inside the outline stays as you built it. It invents no parts. It was tried on characters, a pot and a cart, not on rooms or whole buildings; for those see [Scenes](PRECISION.md#scenes-a-picture-taken-from-inside).
