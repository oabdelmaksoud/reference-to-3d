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

It uses the Object Capture that comes with macOS: free, and nothing leaves the computer. Ask for sharp pictures in even light that overlap by two thirds, in two or three rings of different height, of a thing that stands still. Glass, mirrors, polished metal and bare walls scan badly. A scan has no real size and is one skin. To use it as it is, scale it by a known length; or cut it into pieces as below, where it takes the size of the model.

Small loose bits of the backdrop are removed, and the untouched scan is then kept as `scan_everything.glb`. If it holds something large beside the object, nothing is removed and a note says so.

**Take the photos so that nothing is missed.** Go round in six rings of 24: level, a little above, well above, nearly from the top, and two from below. For the last two, lay the object on its side or turn it over, and photograph it before the same plain backdrop. Fill the frame with the object. Then ask what is still missing:

```sh
python3 KIT/scan_plan.py scan.glb scan_photos.json
```

`photo_scan.py` writes `scan_photos.json`, the places it found for the photos. The plan shows in red what fewer than four photos saw well and says where to stand for each new one. The words front and left are explained in `scan_plan.png`, since a scan does not know its own front. Add `--stands` for a thing that cannot be lifted. Put the new photos into the folder of the first ones and scan again under a new name. This needs macOS 14 and a folder of photos: the pictures cut from a video are not kept, so film the places again, or photograph them.

**Smooth, one-coloured things cannot be scanned as they are**: the scan needs marks that it can find again in the next photo. Dab on chalk, washable paint or small stickers, scan, and take the colors from photos without the marks.

**Cut it into pieces.** Build a model with named pieces first, as for any reference; it may be a few percent off. Then:

```sh
python3 KIT/scan_pieces.py scan.glb out/v03/model.glb pieces.glb
```

The result has the size and place of the model, so give the model its real size first (`shape_fit.py --size`). Every bit of the scan goes to the piece that lies there. What shows is the scan, with its own texture; what a piece covers, such as the body below a coat, comes from the model and stays a guess (`scanned: false` in the extras of that node). It names the parts it left out because the scan has nothing there. The borders between pieces run where the model has them, so a better model gives cleaner borders. Check with `pieces.py`, taking off one piece after the other.

Add `--scene` to keep the surroundings. It also worked from inside a made-up room with strongly patterned walls: the proportions came out within 3%. Plain painted walls give it nothing to hold on to, so expect gaps there and build them by hand.
