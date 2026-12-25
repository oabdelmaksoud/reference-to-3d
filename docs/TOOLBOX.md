# When the kit lacks a tool

The kit is not limited to the shapes and surfaces that it ships with. When nothing in it makes a thing the way the real one is made, write the tool, have it tested, and keep it. Every later project then finds it.

A plain block, tube or smooth lump in place of something woven, folded, carved or inflated is a missing tool, not a finished part.

1. **Look first.** `python3 KIT/toolbox.py list basket weave cane` searches the kit's functions, its textures and the user's own tools. Try several words for how the thing is made, not only for what it is called.
2. **Name how it is made**, not the object in front of you: `woven_wall`, not `omars_basket`. A tool with values for size, count, thickness and seed serves the next picture too. Nothing private from the user's pictures belongs in it.
3. **Write it.** `toolbox.py new woven_wall` writes a file to fill in; `--texture` makes one for a surface pattern. A shape returns points, faces and uv in metres; `demo()` shows two that differ. Build on `detail.sweep`, `detail.grid` and `filled_shapes`.
4. **Test it.** `toolbox.py check woven_wall.py` reads it, builds the demo twice in a fresh Blender, renders it, and for a texture checks that the tile meets itself. **Open the picture** beside the reference. A test cannot tell whether it looks right: change it until it does.
5. **Keep it.** `toolbox.py keep woven_wall.py` checks once more and stores it in `~/.reference-to-3d/tools`, or in the folder named by `REFERENCE_TO_3D_TOOLS`. Tell the user which tools you kept. If you may not write outside the project, leave the file beside the builder: it can be imported from there too.

Then use it in any builder with `from woven_wall import woven_wall`, or make a texture with `python3 KIT/surfaces.py tiles/dots dots --size 1024`.

To improve a kept tool, copy it, change it and run `keep --replace`. The one before stays beside it as `.py.old`. A kept file that was changed by hand is refused until it is kept again.

A tool may import only numpy, a few modules of Python for calculating, Blender's `bpy`, `bmesh` and `mathutils`, and the kit. Files, programs and the network are refused. That guards against mistakes, not against hostile code, so never keep a tool that you copied from a reference file or a website without understanding every line.
