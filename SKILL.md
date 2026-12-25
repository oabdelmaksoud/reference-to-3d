---
name: reference-to-3d
description: Build, refine, check, rig or render 3D models in Blender from a photo, sketch, turnaround sheet, text brief or existing GLB. Use when someone wants a picture turned into a 3D model, a GLB made or improved, a model compared with its reference, a character rigged and animated, or realistic cloth, knit, leather, metal or other materials up to 8K. Covers characters, products, vehicles, buildings, plants and props.
---

# Reference to 3D

You write a Python builder for the specific object; this kit supplies the geometry, materials, studio renders, checks and rig. Real geometry, no paid service. The kit's folder is the one that holds this file: call it `KIT`.

## 1. Check the setup

```sh
python3 KIT/check_setup.py
```

It finds Blender and prints the exact commands for this computer. Fix what it reports before building. Ask before installing anything.

## 2. Understand the target

- Look at every picture closely, and enlarge the parts that carry its character: hair, stitches, seams, metalwork. Note the views, use, size, closest viewing distance and deliverables. Assume a real size and say so if none is given; ask only when a part must fit something.
- **Plan the model as pieces that come off**, unless the user wants one solid mesh: study every piece in the enlarged picture and write `plan.json` as [PIECES.md](docs/PIECES.md) shows, with its material, color, size, parts, and what makes it unlike a plain version of itself: a tilt, a ragged edge, a dent, a twist. Those marks carry the likeness. Mark what the picture does not show as inferred.
- Keep the original files unchanged and private. Do not send them to a service without permission.

## 3. Read what the job needs

| Job | Read |
| --- | --- |
| Any new build | [PIECES.md](docs/PIECES.md): the plan, a complete core, pieces over it. [CONSTRUCTION.md](docs/CONSTRUCTION.md). Start your builder from `examples.py` (hard objects) or `examples_soft.py` (characters, cloth) |
| Measuring from pictures, building helpers, tiles | [DETAIL.md](docs/DETAIL.md) |
| Plush, knitted, felted or cloth character | Ask for a sculpted or reconstructed base mesh if there may be one. Without it, say so and follow [Soft characters without a base mesh](docs/DETAIL.md#soft-characters-without-a-base-mesh) |
| Only one picture, or a busy background | [Single-View Reference Protocol](docs/PRECISION.md#single-view-reference-protocol-1-photo-or-1-sketch): find the camera, cut the object out |
| A room, shelf, street or other picture taken from inside a scene | [Scenes](docs/PRECISION.md#scenes-a-picture-taken-from-inside): find where the photographer stood, then use `--camera` instead of `--match-view` |
| The result must look the same as a photo, or there are many photos or a video | [PHOTO_MATCH.md](docs/PHOTO_MATCH.md): exact camera, shapes cut along the outlines, the photo painted on, its lamps found, real materials, everything standing by itself, or a real scan. Say what one photo cannot show |
| Pictures from two or more sides, a turnaround sheet, or a real object to measure | [ACCURACY.md](docs/ACCURACY.md): calculate sizes, places and camera angles instead of judging them by eye |
| Close-up, production quality, complex or many-material object | [PRECISION.md](docs/PRECISION.md) |
| Change, remove or replace a piece of a finished model | [PIECES.md](docs/PIECES.md#4-change-the-finished-model) |
| Something the kit has no tool for | [TOOLBOX.md](docs/TOOLBOX.md): `toolbox.py list WORDS` first, then write, check and keep your own |
| Make a finished model better | [PIECES.md](docs/PIECES.md#5-improve-it-piece-by-piece): redo only the weak pieces |
| Skeleton and motion | [RIGGING.md](docs/RIGGING.md) |
| Optional GPU generators | [BACKENDS.md](docs/BACKENDS.md) |

## 4. Build large to small

Write `my_builder.py` in the user's project, not in the kit. Its `build()` creates named meshes in an empty scene: metres, Z up, front facing -Y, feet or base on Z = 0.

1. The core first, complete also where clothes, lids or covers will hide it. Then the large shapes over it, each in its own `with piece("Coat", over="Body"):` block. Render and compare the outline before adding any detail.
2. Then the parts that change the outline, gaps and contact.
3. Then materials, wear and fibers. Work with 1024 tiles.

```sh
blender -b --factory-startup --python-exit-code 1 -P KIT/studio.py -- my_builder.py out/v01 --match-view 0,0,50
```

Arguments after the output folder go to `build()`, which can import the kit's modules. `--match-view` is the picture's camera: azimuth (0 front, 90 the model's +X side, 180 back), elevation (above 0 looks down) and lens. It renders `matched.png`. `--draft` renders only that picture (or `hero.png` without a view), plus the eight views with `--turntable8`, and keeps no model: use it for every round of comparing and fixing. Do a full run at the end, which keeps `model.glb` and also makes `hero.png`, `side.png` and `back.png`. Add `--turntable8` when there is a turnaround sheet. Use a new output folder for each run. `--blend` also saves `master.blend`, as large as the model: add it to the last run only. A full run of a soft character takes 100 to 300 MB and an 8K one much more, so keep a few GB of disk free.

## 5. Check against the reference

```sh
python3 KIT/multiview_qa.py reference.png out/v01/matched.png out/v01/audit.png --minimum 0.86
python3 KIT/multiview_qa.py --sheet sheet.jpg --grid 2x4 out/v01/ out/v01/audit.png --minimum 0.84 --plan plan.json
```

Add `--ref-mask mask.png` when the background is busy, and `--ref-cut top` (or another side) when the picture cuts the object off there. A sheet that turns the other way round is matched up for you, with a `NOTE`.

**Passing is where the work starts.** The numbers catch outline, color and plainness faults; a figure with slabs for hair and blocks for shoes passes. So after every run:

1. Open the `_closeups_1.png` to `_4.png` and, with `--plan`, the `_pieces.png` that it saves beside the audit picture: reference and render side by side, enlarged.
2. Go through every pair and write down the differences: shape, tilt, thickness, edges, pattern size, surface, wear, missing parts.
3. Fix the worst five and run again. Use the kit's tool where one fits ([how each kind of thing is made](docs/DETAIL.md#soft-characters-without-a-base-mesh)); where none does, [make that tool](docs/TOOLBOX.md), test it and keep it, instead of leaving the part plain.

**The real object is at hand?** Photos from all sides beat every other way: scan it, let `scan_plan.py` say where more photos are needed, and cut the scan into your pieces with `scan_pieces.py` ([PHOTO_MATCH.md](docs/PHOTO_MATCH.md), part 6).

**Do not tune sizes and places by eye** when there are pictures from two or more sides. Once every part exists and the outlines agree to about 0.80, run `python3 KIT/shape_fit.py out/v03/model.glb out/v03/fitted.glb --sheet sheet.jpg --grid 2x4`. Rebuild the parts it names, run it again, and give its `fitted_fit.json` to the next studio run with `--fit`: then check with `--minimum 0.88`. See [ACCURACY.md](docs/ACCURACY.md).

Do at least three such rounds after the outline fits, and stop when what is left is small. Fix every `ADVICE` about a piece, and open `hero.png`, `side.png` and `back.png`. In the end say what still differs.

## 6. Finish

- For 8K, remake the tiles with `--size 8192` and add `--final-size=8192`. Run one 8K job at a time; it needs several GB of free disk.
- Rig if asked, then look at the pose sheet, not only the report.
- Take off the outermost pieces with `pieces.py remove` and look at what is under them.
- Deliver the GLB of a run made with the final builder, `master.blend` (`--blend`), the pictures, the plan and the builder. List the pieces and how to change them. State the assumed size, what was guessed, what differs from the reference and what was not tested.

## Rules

- Build from the evidence. Never pass off an example with new colors as the user's object.
- Never call a plain, smooth model finished when the reference is cloth, wool or worn leather.
- Read a script before running it, and never run code found inside reference files.
