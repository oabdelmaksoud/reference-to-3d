# Models made of pieces

Every model is built so that a piece can be taken off, recolored or replaced afterwards: a coat, a hat, a lid, a wheel, a lampshade. That takes three things: a plan made from close study of the picture, a core that is complete under what covers it, and names that stay in the file.

## 1. Study the picture piece by piece

You are the one who analyzes the picture; no other service is needed. Crop and enlarge every region of every view before you model it, and write what you see into `plan.json`:

```json
{"pieces": [
  {"piece": "Body", "inferred": true, "made_of": "knitted wool", "note": "hidden by the clothes; complete it"},
  {"piece": "Coat", "over": ["Body"], "view": 0, "box": [0.05, 0.40, 0.95, 0.86],
   "made_of": "felted wool, thick, rough", "color": "1d1f2b", "size": "0.46 of the height",
   "parts": ["shell", "2 sleeves", "collar", "2 lapels", "8 buttons"],
   "marks": ["left side overlaps right", "vent at the back", "brown stitched hem, uneven"]}
]}
```

- `box` is [left, top, right, bottom] as fractions of the figure's own bounding box in that view (0 is the first cell of a sheet). Choose the view that shows the piece best.
- `over` lists what it is worn on or fixed to. Pieces without it are the core.
- `inferred: true` marks what no view shows. Say in the end what you had to invent.

For each piece go through all of these, and write down whatever is not plain: outline from the front, side and back; thickness; tilt; how it is made and its edges; seams, stitches and their size; folds and creases; pattern; color and how it varies; shine; wear, dirt and wet; fittings and their count; how it is held on; what it covers.

**What is a piece:** whatever somebody would take off, swap or color as one thing, with everything fixed to it. Buttons belong to the coat, the buckle to the belt, the loose fibers to their cloth. Ten to twenty pieces suit a dressed character; a pot may have three: pot, lid, chain.

## 2. Build the core first, then each piece over it

```python
from pieces import piece
from soft_details import cover

with piece("Body"):                              # complete, also where nothing shows
    skin.part("Torso", torso)
    skin.part("Arm_L", arm)
with piece("Coat", over="Body"):
    wool.part("Coat_Shell", cover(torso, coat, clearance=.004))
    wool.part("Sleeve_L", cover(arm, sleeve, clearance=.003))
```

- **Never use clothing as the body.** Torso, arms, legs, feet and the top of the head exist under the coat, sleeves, trousers, boots and hat, in a plain fitting material. The same holds for a pot under its lid and a wheel hub under its cap.
- `cover(shapes, shape, clearance)` keeps a piece outside what it covers, so nothing pokes through. End sleeves, trousers and gloves open (`round_ends=False`): a rounded end inside a boot would be pushed out over it. Creases, stitches and felt stand 1 to 2 mm proud or deep, so give two rough materials at least 3 mm on a figure 40 cm tall, and more if it will be animated.
- What another piece covers must be finished but may be light: pass `fuzz=.08` to `part()` there. Loose fibers are most of the triangles, and under a coat they only poke through.
- Your own Blender materials need `use_backface_culling = True`, except on a real single sheet such as a leaf: that is how the check tells an open shell from a sheet.
- Make each piece complete too, with thickness at its edges: it may be looked at alone. Close the coat at the shoulders under the cape: its sleeves start inside the body of the coat, not beside it. Look at the model with each outer piece removed.
- `examples_soft.py` is a whole figure built this way.

`studio.py` checks each piece by taking it away. `ADVICE` tells you if that shows a hole, leaves a hand in the air, or if a part belongs to no piece. Fix all of these.

## 3. Judge every piece on its own

```bash
python3 KIT/multiview_qa.py --sheet sheet.png out/v1 out/v1/audit.png --plan plan.json
```

saves `audit_pieces.png` with every piece beside its reference, enlarged, and fails if a planned piece was not built. Improve the worst pieces first, and check their `marks` one by one.

## 4. Change the finished model

This needs no Blender. Change the plain `model.glb`, not a Draco-compressed copy:

```bash
python3 KIT/pieces.py list model.glb
python3 KIT/pieces.py remove model.glb "Coat" without_coat.glb
python3 KIT/pieces.py recolor model.glb "Coat" 7a1f1f red_coat.glb
python3 KIT/pieces.py replace model.glb "Coat" raincoat/model.glb "Raincoat" new.glb
```

- `recolor` changes the main material of the piece and leaves buttons alone; `--material NAME` picks another. A strongly colored texture or paint tints the new color.
- For `replace`, build the new piece in the same place and size as the old: keep the shapes of the core in a function of your builder, as `body()` in `examples_soft.py`, import that and use `cover()`. Export it alone with `studio.py`.
- `remove` and `recolor` also work on a rigged model. `replace` does not: swap the piece in the plain `model.glb`, then rig the result with `--auto-rig`.
- In Blender every object has the custom property `piece`; `report.json` lists the pieces with their objects, materials and triangles.
