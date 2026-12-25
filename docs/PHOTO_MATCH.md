# As close to the picture as possible

Read this when the model must look the same as a photo, not only like its subject.

## 1. Choose the way by what you were given

A picture shows one side. No tool can recover what it does not show, so say which sides will be true and which are guesses, and offer a better way when the user can take more pictures.

| You have | What can match | Way |
| --- | --- | --- |
| 20 to 200 overlapping photos of an object, or a slow video around it, and a Mac with Apple silicon | Every side the pictures show | `photo_scan.py`, part 5 |
| A few photos from different spots | What each shows; sizes are firmer | Fit a camera for each with the same sizes in `scene_fit.py`, build from the best one, check against the others |
| One photo | That view almost exactly; other sides are guesses | Parts 2 to 4 |
| A drawing or a turnaround sheet | Outline, colors and wear | [DETAIL.md](DETAIL.md) and [PRECISION.md](PRECISION.md) |

The way below paints the photo onto the model. The light and the shadows in it are painted too: a piece that moves leaves its shadow behind, and new lamps do not change the picture. When the model must be lit anew or animated, build with materials instead, and use parts 2 and 3 for the shapes only.

## 2. Find the camera to within two pixels

`python3 KIT/scene_fit.py marks.json photo.jpg camera.json` solves the camera together with the sizes nobody measured. Mark 15 or more corners, near and far, on boxes, tables, doors and walls. Give sizes you do not know a name and a guess, and one real size as a number. Top of the file: how to write them.

Mean misses under 2 pixels are good. A `WARNING` that the marks do not settle a size means that its value comes from your guess: mark the feet of that thing, or something of known size on it, such as a sheet of paper or a mug. A mark that misses by far was read wrong, or the thing is not the shape you said. Check the sizes it finds against common sense: a mug is about 9 cm high, a door 2.03 m. The photo must be whole, not cropped, and without strong bending of straight lines.

## 3. Build along the lines of sight

`photo_shapes.py` builds from pixels, so an outline fits from the start:

- `view = View(camera)`, then planes: `level(z)`, `wall((x, y), (x, y))`, `through(a, b, c)`, `view.upright(point)`.
- `lay()` for whatever is flat or has a flat top: books, papers, screens, doors. `carve()` for what is round or soft: bags, balloons, cushions, instruments; `limits` keeps it out of the floor and the wall. `cord()` for cables. Boxes, tables and cylinders are best built as real ones, from corners found with `view.at(pixel, plane)`; `upright_round()` measures cups and rolls.
- What the camera sees through or behind matters: give a loop its hole and a table its legs.

Draw every piece in `outlines.json`, farthest first, with the pixels read in an enlarged picture. Follow the edge every 10 to 40 pixels, closer at bends. Bends over 75 degrees stay sharp; the rest is smoothed. The drawing is moved to the nearest edge in the picture; `"snap": false` stops that where the edge is faint. Use `null` for people and hands, so that they are left out and the parts behind them are filled in. Walls and floors need no outline.

## 4. Paint, look, repair

End `build()` with `photo_paint.paint(view, "photo.jpg", outlines)` and run studio.py with `--camera camera.json`. Read, in this order:

1. **`step_aside.png`**: the scene from 35 cm to the side. Paint hides wrong shapes from the front, and nothing hides them here. Fix whatever bends, floats or tears.
2. **`shapes.png` and `shapes` in `report.json`**: red where a piece falls short of its outline, blue where it covers too much. `redo` lists pieces under 0.9. Thin cables stay lower; look at them instead.
3. **`difference.png`, `same_color` and `mean_gap`**: a check of the paint only. A model of flat boards also scores high here, so never give this number alone as the likeness.
4. **Take pieces away**: `pieces.py remove` and `move` on `model.glb`, then studio.py on the result with the same camera. Look for outlines and stains left behind. An outline drawn too tight leaves a dark line.

Repair the worst five and repeat, at least three rounds. In the end tell the user what is true, what is a guess, and that light and shadow are painted in.

The picture ends up inside the GLB: names, faces and papers too. Ask before you copy them, and before the file goes anywhere.

## 5. Scan it, when there are many pictures

```sh
python3 KIT/photo_scan.py photos/ scan.glb
python3 KIT/photo_scan.py walk-around.mov scan.glb --frames 120
```

It uses the Object Capture that comes with macOS: free, and nothing leaves the computer. Ask for sharp pictures in even light that overlap by two thirds, in two or three rings of different height, of a thing that stands still. Glass, mirrors, polished metal and bare walls scan badly. A scan has no real size and is one skin: scale it by a known length, and build the pieces that must come off by hand, with the scan as the guide.

Add `--scene` to keep the surroundings. It also worked from inside a made-up room with strongly patterned walls: the proportions came out within 3%. Plain painted walls give it nothing to hold on to, so expect gaps there and build them by hand.
