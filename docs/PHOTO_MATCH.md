# As close to the picture as possible

Read this when the model must look the same as a photo, not only like its subject.

## 1. Choose the way by what you were given

A picture shows one side. No tool can recover what it does not show, so say which sides will be true and which are guesses, and offer a better way when the user can take more pictures.

| You have | What can match | Way |
| --- | --- | --- |
| 20 to 200 overlapping photos of an object, or a slow video around it, and a Mac with Apple silicon | Every side the pictures show | `photo_scan.py`, part 6 |
| A few photos from different spots | What each shows; sizes are firmer | Fit a camera for each with the same sizes in `scene_fit.py`, build from the best one, check against the others |
| One photo | That view almost exactly; other sides are guesses | Parts 2 to 5 |
| A drawing or a turnaround sheet | Outline, colors and wear | [DETAIL.md](DETAIL.md) and [PRECISION.md](PRECISION.md) |

There are two ways to finish a scene from one photo. Say which one you made.

- **Painted** (part 4): the photo itself is on the model. Closest from the photo's own spot, but light and shadow are painted in: a piece that moves leaves its shadow behind.
- **Lit** (parts 4 and 5): the light is taken out of the photo, and lamps, materials and gravity do the rest. It holds from every side and when pieces move, and differs a little more from the photo. Choose this one unless only the photo's own view counts.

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

Repair the worst five and repeat, at least three rounds. In the end tell the user what is true, what is a guess, and, for a painted scene, that light and shadow are painted in.

The picture ends up inside the GLB: names, faces and papers too. Ask before you copy them, and before the file goes anywhere.

## 5. Light, materials, whole objects, gravity

Build the whole scene before you look for its lamps: also the ceiling and the walls behind the camera, since they throw light back.

1. **Complete every object.** The photo shows one side; you know the rest. A guitar has a back, a drum a body and a foot, headphones a whole band, a sofa a back and an arm, a television a housing with ports. Build what is hidden in `with piece("Drum"), guessed():` with materials of its own. For the plain far side of something the photo does show, `behind="4a1c10"` in `looks` is enough.
2. **Find the lamps and take their light out.** Name the surfaces of one even color; those with the same paint go in one list:

   ```python
   plain = [["Wall_Back", "Wall_Left"], "Floor"]
   found = photo_light.find_lamps(view, "photo.jpg", plain, ceiling=2.4, outlines=outlines)
   done = photo_light.without_light(view, "photo.jpg", found["lights"], "colors.png", plain + ["Table"], white="Cabinet", outlines=outlines)
   Path("light.json").write_text(json.dumps(done))   # this takes minutes: keep it, and read it in later runs
   ```

   Look at `colors.png`. Walls must be even, white things white, and no shadow left. `white=` must not be blown out in the photo. `off` under 0.1 is good. It looks for lamps under a ceiling; daylight through a window needs a lamp placed by hand.
3. **Say what each piece is made of**, and return the lamps from `build()`:

   ```python
   looks = {"Floor": dict(rough=1), "Guitar": dict(rough=.25, coat=.8, behind="4a1c10"), "Balloon": dict(metal=1, rough=.15, color="e3bb33")}
   photo_paint.paint(view, "photo.jpg", outlines, colors="colors.png", looks=looks)
   return dict(lights=done["lights"])
   ```

   Foil, chrome, mirrors and dark screens show the room, not their own color: give them a `color`. Do the same for a plain table or sofa whose edges come out ragged. `"own"` keeps the materials you built with.
4. **Set things down**, after painting so that each keeps its part of the photo: `settle("Mug")` from `scene_physics.py`; `settle("Balloon", sag=.02)` for what is soft; `onto="Floor"` when it touches something at its side first, such as a skirting board; move it clear of that afterward. What a person held cannot stay in the air once the person is left out: put it where it would stand, and tell the user.
5. **Read the advice.** studio.py names what hangs, would tip over, is held only from the side, or is inside something else. Build fixed things with `over=`: a socket over its wall. `unfinished` in `report.json` lists pieces whose far sides have one flat color.
6. **Look from all sides**: `around_left.png`, `around_far.png` and `around_right.png`. Smears, torn corners and flat boards show there.

`camera_lit.json` in the output holds the lamps, for rendering a changed `model.glb` in the same light. The GLB itself holds no lamps, so other viewers use their own. Sizes, lamps and all hidden sides are estimates: tell the user which objects you completed from knowledge.

## 6. Scan it, when there are many pictures

```sh
python3 KIT/photo_scan.py photos/ scan.glb
python3 KIT/photo_scan.py walk-around.mov scan.glb --frames 120
```

It uses the Object Capture that comes with macOS: free, and nothing leaves the computer. Ask for sharp pictures in even light that overlap by two thirds, in two or three rings of different height, of a thing that stands still. Glass, mirrors, polished metal and bare walls scan badly. A scan has no real size and is one skin: scale it by a known length, and build the pieces that must come off by hand, with the scan as the guide.

Add `--scene` to keep the surroundings. It also worked from inside a made-up room with strongly patterned walls: the proportions came out within 3%. Plain painted walls give it nothing to hold on to, so expect gaps there and build them by hand.
