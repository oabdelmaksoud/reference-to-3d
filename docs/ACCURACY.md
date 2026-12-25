# Calculating the shape

Looking at a picture and adjusting numbers by eye stops at some point: sizes and places stay a few percent off, however often you look again. From there on, let the kit calculate. You build every part; `shape_fit.py` moves, turns, stretches and gently bends them until the outlines match, and finds the angle each picture was really drawn from. It needs only NumPy and Pillow and takes about a minute.

## Which way, by what you were given

| Given | Do | What to expect |
| --- | --- | --- |
| The real object or place | 60 to 150 overlapping photos and [a scan](PHOTO_MATCH.md) | By far the most exact: 93% of the surface right in a test with ideal photos |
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

## What it cannot do

It sees outlines only: a dent, a face or a fold inside the outline stays as you built it. It invents no parts. It was tried on characters, a pot and a cart, not on rooms or whole buildings; for those see [Scenes](PRECISION.md#scenes-a-picture-taken-from-inside).
