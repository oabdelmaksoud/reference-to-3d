# Building a detailed master from a new reference

`KIT` below is the kit's own folder, the one that holds `SKILL.md`. Work in your project's folder, so that the environment, tiles and output stay there; a plugin update can replace the kit's folder. These examples support Blender 4.2–5.3 and a Python 3.11+ environment with `requirements.txt` (`numpy` and `pillow`). Blender includes its own NumPy. Review Python files before execution. Use fresh output paths. Allow several GB of free disk space for master builds.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r KIT/requirements.txt
python -m unittest discover -s KIT -p test_detail.py
~~~

## Measure the part

For each visible part record the source view, real or assumed scale, dimensions, material, landmark positions, repeating feature count, thickness, contact, hidden areas and proposed close-up. Keep fixed landmarks separate from artistic guesses. Use the same lens, pose, crop and scale when comparing renders.

For example, a sleeve with 32 stitches around a 90 mm diameter has a pitch near 8.84 mm. Use circumference divided by count. The diameter here belongs to the support surface. Account for the raised loops when fitting the outer silhouette.

1. Rectify the front and side views. Align their baselines. For each height, measure left and right X from the front and front and back Y from the side. Blender uses Z up and negative Y forward here. If a 200 mm span covers 800 pixels, each pixel measures 0.00025 m in that plane.
2. Copy [sleeve.csv](../sleeve.csv) and replace the rows with those measurements in metres. Use increasing heights. Add rows at changes of curvature. Each row is a single ellipse that can shift off center. If you only have **one reference view** (front photo or sketch), provide a 3-column CSV (`z,left,right`) and pass a `depth_ratio` argument (e.g. `0.85` for a torso or `1.0` for a circular sleeve) to `sections.measured_single_view()` or `sections.py`. Keep separate outlines for branches, limbs, handles and cavities. This builder produces an open surface. Add rims, caps or lining as needed.
3. Run a small texture trial. Replace the CSV, hexadecimal tint and pitch with your own. Switch from knit to smooth for an undecorated skin. For a finished textile rerun with a new tile directory and size 8192.

~~~sh
python KIT/surfaces.py tiles/sample wool --size 1024
blender -b --factory-startup --python-exit-code 1 -P KIT/studio.py -- KIT/sections.py out/sleeve KIT/sleeve.csv tiles/sample knit a52b24 .009
# Single-view CSV (z,left,right) with explicit depth_ratio=0.85 and matched camera pass:
blender -b --factory-startup --python-exit-code 1 -P KIT/studio.py -- KIT/sections.py out/sleeve_1v front_only.csv tiles/sample knit a52b24 .009 0.85 --match-view 0,0,50
~~~

## Handle other shapes

Write a new builder that exports build() and imports the helpers as shown in [studies.py](../studies.py). Retain the original dimensions and articulation. For a complex model use subdivision, sculpting, booleans or retopology in Blender where needed.

- **Arbitrary patches.** Define fn(u,v) returning XYZ arrays with the same leading dimensions as u and v. Use surface(name, fn, mat, nu, nv, repeat) for a UV grid. Check normals with the right-hand rule from u to v. Increase sampling until the silhouette stabilizes at the target zoom. Use measured(path) from sections.py as one possible function.
- **Cables, piping, trim, hair and seams.** Use `sweep(path, radius, sides, closed=False, cap=False)` to get points, triangles and UVs. Pass them to `mesh(name, points, faces, mat)`. Supply a radius per point for taper. For a closed path repeat its first point and set `closed=True`; for an open solid rod or pin set `cap=True` to generate outward-oriented end caps automatically. Use `combine(name, patches, mat)` for repeated paths sharing a material.
- **Precision mechanical props & hardware.** For clockwork keys, gears, chains, sewing pins, eyelets and turned collars, use the watertight procedural helpers in `detail.py`: `lathe(name, origin, axis, profile_rz, mat)`, `torus(name, center, normal, major_r, minor_r, mat)`, `gear(name, center, normal, outer_r, mat, teeth, spokes)`, `chain(name, start, end, mat, links)` and `pin(name, base, direction, shaft_mat, head_mat)`. Never leave thin metal hardware fused into a sculpted organic base.
- **Garment structure, ribbon bows & helical curls.** Use `bow(name, origin, normal_axis, mat, up_axis, scale, fan=False)` for 3D looped ribbons (classic or pleated `fan=True`), `pleated_surface(name, waist_r, hem_r, height, mat, pleats, depth)` for true 3-layer folded knife-pleated skirts/collars, `gather_profile(width, cut, pleat=False)` for constant-arc-length gathers without UV stretching, and `curl_lock(name, guide_path, radius, mat, turns, amplitude, taper)` for watertight helical hair locks and crochet yarn curls.
- **Organic plush deformation, 3D knit relief, hand-stitching & needle-felt fuzz.** Never leave plush hats, mittens, sleeves, aprons or boots as smooth geometric primitives. Apply `organic_displace()` / `displace_mesh(obj, strength, freq, slump)` to add soft multi-octave puff and gravity slump, `knit_displace()` / `displace_knit(obj, rows, cols, depth)` to push real 3D chunky knit ribs into the silhouette, `running_stitch(name, path, mat, ...)` for physical 3D arched dashed thread seams on aprons/pockets/boots, and `felt_fuzz(obj, mat, count, length, width, curl)` on needle-felted heads and ears for a genuine backlit fur halo.
- **Non-overlapping UV atlases.** For folded, overhanging or sculpted meshes that need clean baked maps or seam-free grain, call `pack_uv_atlas(points, faces, size=2048, pad=4)` in `detail.py` to split the mesh into separating-axis overlap-free charts and shelf-pack them at uniform texel density inside `[0, 1]^2`.
- **Woven detail & fibers.** Use `knit(name, fn, mat, rows, pitch, radius)` on a smooth surface periodic in `u`. Start around `0.26 * pitch` for yarn radius. Use `fibers(obj, mat, count, length, width, seed, outward_bias=0.35, vertex_gradient=True)` on selected wool meshes with applied scale, and pass `vertex_color=True` to `detail.material()` so the neutral root-to-tip gradient (`COLOR_0`) renders identically in Cycles and glTF while keeping full recolorability. Use visible tactile widths (`0.0003–0.0005 m` at figure scale) so strands survive Cycles denoising at 48 macro samples.
- **Surface tile library, 16-bit PBR & custom swatch packer.** Generate seamless resolution-invariant PBR tiles with `surfaces.py` across all thirteen kinds (`wool`, `felt`, `oatmeal_linen`, `aged_leather`, `burlap`, `organza`, `brushed`, `hammered`, `aged_metal`, `ceramic`, `stone`, `leather`, `wood`) — pass `--bit-depth 16 --height --tangent` for 16-bit RGB `normal.png`, 16-bit grayscale `height.png`, and anisotropic `tangent.png` flow maps — or turn any custom 2×2 height/normal/roughness/AO swatch atlas into a seamless `color.jpg` + `normal.png` + `orm.png` tile folder with `python KIT/pack_swatch.py swatch_2x2.png tiles/custom --size 2048`. Use `felt` (never a rectangular weave!) on needle-felted animal fur, `oatmeal_linen` on speckled canvas/aprons/mitts and `aged_leather` on worn plush boots. Pass `alpha_mode="BLEND", double_sided=True` to `detail.material()` for translucent organza/tulle over a modeled opaque inner lining.
- **Editable procedural Blender shaders (`shader_dsl.py`).** Author validated, resolution-independent Blender node graphs (`ShaderGraph.from_dsl()`, `validate_dsl()`, `to_bpy()`) or start from built-in presets (`porcelain_glaze`, `patinated_brass`, `translucent_jade`, `frosted_glass`, `velvet_plush`, `weathered_copper`), and inspect materials before full scene assembly via `shader_dsl.render_swatch()` (canonical `plane`, `bright_ball`, `dark_ball` Cycles strip).
- **Multi-view 2D-to-3D modular part splitting & contact surgery (`segment_parts.py`).** Render RGB + exact linear Z-depth + camera matrices with `render_multiview_depth()`, project 2D garment/part masks onto mesh faces with `backproject_2d_masks_to_faces()`, clean islands and fill occluded creases across UV-seam-welded 3D adjacency (`weld_eps=1e-4`) with `complete_face_labels(..., locked_labels=...)`, run multi-modal RGB + roughness + metallic + dihedral crease Potts-MRF refinement (`refine_labels_multimodal_mrf()`), remove stitch-valley freckles via `refine_labels_spatial_knn()`, enforce `audit_label_cleanliness()`, sever fused rest-pose contact bridges with watertight boundary loop capping (`sever_contact_and_recess()`, `separate_contacts_in_blender()`), and separate into named Blender sub-objects with `separate_mesh_by_labels()`.
- **Quad retopology, multi-res baking & WebP realtime GLB delivery (`retopo_bake.py`).** Remesh sculpted masters into clean quad cages with Cycles Normal/AO/Diffuse bakes via `quad_retopo_and_bake()`, inspect embedded GLB texture/triangle budgets with `python3 KIT/retopo_bake.py inspect model.glb`, and shrink realtime GLBs via `python3 KIT/retopo_bake.py optimize in.glb out.glb --max-dim 2048 --format webp` (`EXT_texture_webp` + compact 4-byte BIN repack + optional `--draco`).
- **Rig alignment, skin-weight hygiene & persistent Blender worker (`rig_utils.py`).** Align rigs or props across scales via `umeyama_similarity()` / `pca_similarity()`, enforce glTF top-4 bone weights via `normalize_skin_weights()`, bind armatures with `build_armature()` + `bind_skin_weights()`, and keep Blender warm across rapid QA iterations with `BlenderWorkerServer` / `BlenderWorkerClient`.
- **Close-ups.** Return a dictionary from build(), for example dict(focus=(0,-.04,.02), width=.035, direction=(1,-2,1), maps=8192, fibers=0). The focus is world XYZ, width is the macro frame width in metres and direction points from the target toward the camera. Set maps to the required color resolution for the standard tile set and fibers to the expected ribbon count. Omit irrelevant keys.

## Soft characters without a base mesh

Use this when no sculpted or reconstructed mesh is available. It needs no 3D generator and no GPU.

1. **Get a turnaround.** Painting needs eight views at 45-degree steps in two rows of four, front first, on a plain backdrop, with the figure upright, in the same pose and at the same size in every view. If the user has one picture, an image model can draw the sheet from it. Compare it with the picture before using it: invented backs are common. Without a sheet, skip step 4.
2. **Build the shapes in real size.** Threads are sized in metres, so a 0.5 m doll must be 0.5 m tall. Pass `scale=10` for a model built ten times life size.
3. **Make each soft part from its material.** One call adds threads or grain, creases, wear and loose fibers:

```python
from soft_shapes import SoftMaterial, ball, limb, ring
import detail

yarn = SoftMaterial("Sweater", "7d2f86", "knit", tiles="tiles/doll")
skin = SoftMaterial("Skin", "c98f63", "felt", tiles="tiles/doll")
skin.part("Head", ball((0, 0, .40), (.08, .08, .09)))
yarn.part("Arm_L", limb([(.05, 0, .30), (.10, 0, .26), (.13, -.03, .20)], [.025, .024, .020]), stitch=.010)
yarn.part("Collar", ring((0, 0, .32), (0, 0, 1), .045, .012), stitch=.010)
```

   Start from [examples_soft.py](../examples_soft.py), a whole small figure with a satchel. `ball(..., boxy=.8)` makes bags, boots and cushions. Any function `fn(u, v)` that returns points works too.
   **Ask of every part how the real thing is made, and build it that way.** Bare tubes, cones and boxes are what make a model read as a toy sketch. The names in the last column are examples, not limits:

| How it is made | Use | For example |
| --- | --- | --- |
| A sheet hanging from a line | `soft.part(name, drape(top, hem, folds, depth, ragged))`: folds that differ and deepen, an uneven edge, real thickness. Count the folds in the picture | cape, coat tail, skirt, curtain, flag, tablecloth, sail |
| A bundle of strands along a line | `soft.strands(name, lock(guide, width, strands))`: separate strands, shaded gaps, loose fibers | moustache, ponytail, tassel, broom, frayed rope, straw |
| Loops or tufts over a surface | `soft.strands(name, curls(...))`, `tufts(...)`, `fibers(...)` | curly hair, fleece, mane, moss, grass |
| A band lying on something | `strap(shapes, points, width, thickness, closed)` lies on whatever it crosses; `.path` guides a `running_stitch()` | belt, bag strap, ribbon, label, tape, barrel hoop |
| Something put over something else | `cover(shapes, shape, clearance)` keeps it outside what it covers; see [PIECES.md](PIECES.md) | coat, glove, sleeve, lampshade, lid |
| Something seated on a surface | `snap(shape, point)` gives the spot and its direction | button, rivet, eye, knob, badge |
| Blown up from flat sheets | `filled_shapes.inflated([outline, hole])`, or `inflated_line(points, width)` for digits, letters and rings: round, with creases from the seam | foil balloon, pillow, air mattress, swim ring |
| Stuffed and upholstered | `filled_shapes.cushion(size, crown, edge, dents=...)`: swollen sides, round edges, a hollow under what lies on it | sofa seat, mattress, ottoman, bench pad |
| A thin sheet, crushed | `filled_shapes.crumpled_sheet(w, d, squeeze)`, `crumpled_ball(radii)`, `crumpled_bag(radii, mouth)`. Set each with `add(name, shape, mat, at, turn)` | tissue, page, wrapper, carrier bag, sack |
| Turned or round about an axis | `lathe()`, `torus()` | bowl, wheel, cork, lens ring |
| A bent rod, pipe or cord | `sweep()`, `yarn()`, `chain()` | handle, frame, cable, twig |
| A shell with a foot in it | `boot(...)`, `sole(..., lugs)` | boot, shoe, paw in a sock |
| Wet, varnished or glazed | `coat=.6` on the material; `combine(name, drops(shape, count, size), water)` with `material("Water", "ffffff", rough=.02, transmission=1)` | wet leather, lacquer, glaze, dew |
| Shining by itself | `glow=2` on the material. Much more burns its color out to white | lamp, ember, screen |
| **Anything else** | [Make the tool](TOOLBOX.md) and keep it | whatever this table lacks |

   **No picture fits the table completely.** For a part that has no tool, write its `fn(u, v)`: `u` around, `v` along, returning points in metres. Take its outline from the picture at five or more heights, interpolate between them, then add what makes it that thing and no other: the crease, the rim, the seam, the dent, the uneven edge. Keep it in your own builder. Leaving the part simpler because no tool exists is the usual reason a model falls short; if you do, say so.
   A hat or head that leans needs `up=(0, -.3, 1)` on `ball()`: read the angle in the side view.
   The helpers and their options (`yarn` and `sweep` return a patch for `combine`; the others build an object):

```python
# soft_shapes: shapes for part()
ball(center, radii, boxy=0.0, up=(0, 0, 1), turn=0.0)
limb(points, radii, depth=1.0, round_ends=True)
ring(center, axis, radius, thickness, depth=1.0)
SoftMaterial(name, color, kind, tiles=None, seed=1803, **material_options)
    .part(name, shape, **soft_surface_options)
    .strands(name, patches, fuzz=1.0, vary=0.22)
# soft_details: shapes for part(), then patches for strands() and combine()
drape(top, hem, folds=7, depth=0.01, ragged=0.0, thickness=0.002, bulge=0.0, seed=1803)
boot(ankle, length, width, height, toe=0.46, shaft=0.72, wrinkles=0.02, turn=0.0, seed=1803)
sole(ankle, length, width, thickness, lugs=0, turn=0.0, margin=0.06)
strap(shapes, points, width, thickness, closed=False)
cover(shapes, shape, clearance=0.002)
snap(shapes, point)  # .point and .normal
lock(guide, width, strands=12, depth=0.7, twist=0.6, tips=0.25, loose=0.25, plies=2, seed=1803)
curls(center, radii, count, size, keep=None, turns=1.6, seed=1803)
drops(shape, count, size, flow=(0, 0, -1), seed=1803)
# detail
material(name, rgb, folder=None, rough=0.5, metal=0, sheen=0, alpha=1.0, alpha_mode='OPAQUE', double_sided=False, vertex_color=False, coat=0.0, glow=0.0, transmission=0.0)
soft_surface(name, fn, mat, kind, fiber_mat=None, repeat=(1, 1), seed=1803, scale=1.0, fuzz=1.0, flip=None, stitch=None, relief=1.0)
soft_finish(obj, kind, fiber_mat=None, seed=1803, scale=1.0, fuzz=1.0, stitch=None, relief=1.0)
tufts(name, obj, mat, count, length, width, flow=(0.0, 0.0, -1.0), lift=0.35, seed=1803)
yarn(path, radius, plies=3, turns=8.0, sides=18, cap=True)
sweep(path, radius, sides=12, closed=False, cap=False)
running_stitch(name, path, mat, normal_hint=(0, -1, 0), pitch=0.009, dash_ratio=0.58, radius=0.0012, lift=0.0011)
combine(name, patches, mat)
lathe(name, origin, axis, profile_rz, mat, nu=36)
torus(name, center, normal_axis, major_r, minor_r, mat, nu=36, nv=14, oval_aspect=1.0, major_dir=None)
chain(name, start, end, mat, links=10, minor_r=0.0015)
```

   **Measure the stitch.** Count the V shapes across a part in the picture, divide the part's width by that, and pass it as `stitch`, in metres. This decides more than anything else whether knitting looks right. `relief` deepens or flattens the threads or grain. Compare a close-up with the picture: smooth, printed-looking knitting needs about `relief=.6`. The quality check does not notice a wrong stitch size.
   The finishes are `burlap`, `linen`, `knit`, `felt`, `leather` and `wool`. `detail.soft_finish(obj, kind)` does the same to a mesh that already has UVs and enough points; it says so if there are too few. Give metal, eyes and other parts without a finish a plain `detail.material()`.
   For a fluffy tail, a mane or a shaggy ruff, cover the finished part with `tufts(name, obj, mat, count, length, width, flow=(0, 0, -1))`. `flow` is the way the locks are combed. They stand off the surface, so make the part under them thinner by about a lock's width.
   **For 8K output, give each finish its fiber-level maps.** The mesh carries the threads; the maps carry what is too fine to model: single fibers, the twist of a yarn, leather pores.

```sh
python KIT/soft_tiles.py tiles/fox knit leather linen --size 8192   # use --size 1024 while you iterate
```

   Pass the folder above them as `tiles` to `SoftMaterial`, or the folder of the same finish to `detail.material("Coat", "2b2429", "tiles/fox/knit", vertex_color=True)`. `soft_surface()` then lays the tile at its real size with its fibers along the modeled threads, and keeps the color you gave. Locks made by `tufts()` and loose fibers have no UVs: give them a plain material. Each 8K finish adds about 30 to 50 MB to the GLB.
4. **Paint the wear from the sheet**, as the last step of `build()`:

```python
import bpy, reference_paint
views = reference_paint.load_views("sheet.png", rows=2, cols=4)
print(reference_paint.paint_from_reference(bpy.data.objects[:], views))
```

   A part keeps the color of its material. The sheet adds where it is darker, paler or stained, and only from pixels that resemble the part, so choose each color from the picture first. `coverage` tells how much of each part the views showed; the rest is filled in from its surroundings. After [a calculated fit](ACCURACY.md#texture-details-in-their-place) the same call places the details more exactly. If it cannot tell which way the sheet turns, pass `turn=1` when the second view shows the model's +X side, or `turn=-1`.
5. **Render and run the QA gate** as below, and open its `_closeups_1.png` to `_4.png`. Go through every pair and write down what differs in shape, hair, folds, stitch size and fittings; fix the worst five and run again, until what is left is small. The studio's light shows a material in about the color it was given, so a wrong color in the render is a wrong color in the builder.
6. **Render the finished pictures** with `--final-size=8192`. It adds `hero_final.png`, framed closely around the model, and `macro_final.png` if the builder returns a `focus`. They are rendered in pieces, on the graphics card if there is one, so 8K fits in ordinary memory. The small proofs stay as they are, because the QA limits fit them. The picture can only be as sharp as the maps: use 8192 tiles for an 8K close-up.

## Reproduce the benchmark tests

Run a proof first. Replace 8192 with 1024 and master with proof in a fresh folder for faster iteration. The proof bird uses 5,000 ribbons and fewer loop segments.

~~~sh
python KIT/surfaces.py tiles/wool wool --size 8192
blender -b --factory-startup --python-exit-code 1 -P KIT/studio.py -- KIT/studies.py out/bird bird tiles/wool master
python KIT/surfaces.py tiles/brass brushed --size 8192
blender -b --factory-startup --python-exit-code 1 -P KIT/studio.py -- KIT/studies.py out/dial dial tiles/brass master
# v2 Hybrid Precision study (burlap + translucent organza BLEND + brass gear/key/chain + pin):
python KIT/surfaces.py tiles/charm/burlap burlap --size 4096
python KIT/surfaces.py tiles/charm/organza organza --size 4096
python KIT/surfaces.py tiles/charm/brass brushed --size 4096
blender -b --factory-startup --python-exit-code 1 -P KIT/studio.py -- KIT/studies.py out/charm charm tiles/charm master --id-map
~~~

The penguin reuses the proportions of the smooth example. It adds separate stitch courses, surface fibers and glossy eyes. The dial uses crossed machined ridges, individual inlays, beveled rims and brushed brass. Both produce model.glb, report.json, four views and macro.png, and with `--blend` master.blend.

| Blender 5.3.1 check | Penguin | Dial |
| --- | ---: | ---: |
| Reopened triangles | 4,997,408 | 1,091,256 |
| Ribbon triangles | 550,000 | 0 |
| Color | 8192² | 8192² |
| Normal and ORM | 4096² each | 4096² each |
| Largest bound change | 0 m | 0 m |

## Review before delivery

Read `report.json`. The studio checks round-trip geometry, material names and, for materials made with `detail.material`, exact IEC sRGB-to-linear tint, packed ORM map connections, `alphaMode=BLEND` translucency and `doubleSided` flags. Pass `--id-map` to `studio.py` to generate a high-contrast material segmentation pass (`id_map.png`) and `--light-sweep` to render the same macro view under grazing left, center and right lights (`sweep_left.png`, `sweep_center.png`, `sweep_right.png`) so baked highlights, flat normals and seam breaks show up immediately.

For a single matched binary mask pair, run `compare_masks.py`. For **single-view references** (1 photo/sketch) or **full 4- or 8-angle turnaround sheets** (including uneven studio or vignetted backgrounds with floor contact shadows), render with `--match-view` or `--turntable8` and run `multiview_qa.py`—which trims floor contact shadows, registers reference and render crown-to-baseline, and reports signed proportion `diagnostics` (e.g. `lower width +4.8% (wide)`):

~~~sh
python KIT/compare_masks.py reference-mask.png render-mask.png difference.png --minimum 0.95
# 1-view reference photo/sketch QA:
python KIT/multiview_qa.py reference.jpg out/v01/matched.png out/v01/audit_1view.png --minimum 0.86 --report out/v01/qa.json
# Cluttered real-world 1-view photo with explicit foreground mask (or pass a transparent RGBA PNG):
python KIT/multiview_qa.py desk_photo.jpg out/v01/matched.png out/v01/audit_1view.png --ref-mask mask.png --minimum 0.86
# Full turnaround sheet auto-crop QA (e.g. 2x4 = 8 views):
python KIT/multiview_qa.py --sheet turnaround.jpg --grid 2x4 out/review/ out/review/audit_8view.png --minimum 0.84 --min-texture-ratio 0.62 --report out/review/qa.json
# Every run also fails a view that is plainer than its reference (smooth_area_excess above 0.015; --max-smooth-excess).
# Figures under 256 px tall are reported as smooth_not_measured instead.
# Pre-sliced reference folder QA:
python KIT/multiview_qa.py refs/ out/review/ out/review/audit_8view.png --minimum 0.84 --report out/review/qa.json
~~~

The overlay marks missing areas in orange and excess in cyan, while gray shows overlap and `dRGB` flags washed-out palettes or lost tints. The command fails when any single view is below the `--minimum` IoU, or when the mean subject color of any view differs by more than 100 RGB units (change it with `--max-color-delta`). Check interior landmarks, small features, highlights and hidden surfaces separately. Inspect the 50 mm perspective `hero.png` and 48-sample 85 mm `macro.png` under a second light direction. Record visible discrepancies and which views were inferred.

## Auto-Rig & Animate (`auto_rig.py`)

Pass `--deliverables-dir DIR` to `auto_rig.py` (or `--auto-rig [auto|humanoid|biped_ears|quadruped|avian|prop] --clips ...` to `studio.py`) to detect the character archetype (`19`-bone `humanoid`, `22`-bone `biped_ears`, `19`-bone `quadruped`, `11`-bone `avian`, or `2`-bone `prop`), calibrate modular seam joints (`part_bounds`), bind Dual-Quaternion continuous 3D Gaussian (`--skinning capsule`) or UV-seam-welded surface Laplacian heat-diffusion skinning (`--skinning heat`) with $C^0$ soft top-4 glTF pruning, 2-bone foot-grounding IK, periodic damped-spring secondary physics on trailing ears/tails, per-segment $C^1$ lower-Z arm floor gates, and automatic torso/head hanging-accessory isolation, audit paired-seam deformation & pose physics QA (`audit_rig_deformation()`, `audit_pose_physics()`), and emit the full standard deliverable bundle (`<stem>_rigged.glb`, `<stem>_rigged_realtime.glb` with optional `--optimize-realtime` WebP repacking, `<stem>_rigged.blend`, balanced AgX/Filmic `<stem>_all_poses_hd.png`, `<stem>_animation_reel.mp4`, `<stem>_rig_report.json`, `README.txt`, and `<stem>_deliverables.zip`).
