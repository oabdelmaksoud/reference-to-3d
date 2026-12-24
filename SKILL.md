---
name: reference-to-3d
description: Build or refine editable 3D assets from photos, sketches, turnarounds, text briefs or existing meshes. Use for arbitrary subjects and styles, including characters, products, vehicles, architecture, plants, fabric and hybrid assemblies. Match references, create geometry and materials, export GLB and inspect the result in Blender.
---

# Reference to 3D

Work from the specific object. Preserve its design, scale and intended use. Produce actual geometry when asked to build. For a review or plan, stay within that scope.

## Establish the target

1. Inspect available views, dimensions, use case, target renderer, closest viewing distance and any quality benchmark. Separate identity references from finish references. Record which governs when they conflict. Keep the original files intact.
2. Write a short build sheet with units, origin, front, contact plane or mount, moving parts, intended deliverables, visual landmarks and tolerances. If size is unknown, state an assumed scale. For fit-critical tasks request the missing dimension before certifying fit.
3. Match the reference camera. Check vanishing lines and focal compression. For orthographic art align the centerline and baseline across views. Mark several landmarks as fractions of image width and height inside the object bounds. Include negative spaces such as a handle opening. A single view leaves depth and hidden surfaces uncertain. Label extrapolations. Preserve asymmetry and avoid mirroring readable markings.
4. From text alone, select a coherent silhouette, construction method, palette and level of realism. Keep a stable design across views. Use only authorized source material and services. Keep private inputs local unless sharing is approved.

## Choose construction per part

Mix methods within an object. Choose by how the surface is formed, including for subjects outside these examples.

| Surface or function | Construction | First check |
| --- | --- | --- |
| Manufactured shell, machine, product | Fit sections, cut real openings, bevel edges to scale, separate fasteners and controls | Reflection across seams, wall thickness and pivot travel |
| Lathed or swept form | Trace a section, revolve or sweep it, return along the inside wall, cap ends | Open rim, continuous normals and bend clearance |
| Vehicle | Establish wheelbase, track, tire diameter and axle lines before lofting panels | Steer wheels through arches, inspect glass depth |
| Organic character or creature | Block volumes around landmarks, sculpt transitions, retopologize where bending occurs | Profile, joints, expression and ground contact |
| Cloth, knit, fur | Drape around supports, give hems thickness, orient weave along panels, reserve strands for silhouette and close shots | Gravity, intersections, pattern scale and grazing light |
| Plant, rock or terrain | Branch from large masses into seeded variations, instance repetitions, preserve growth direction or strata | Readable silhouette and plausible attachment |
| Architecture or furniture | Set a module grid and support spans, instance trim, cut through openings | Wall returns, aligned sockets and usable clearances |

For example, treat a backpack as a soft shell with rigid buckles and swept straps. Follow strap tension through each buckle. For an unfamiliar object, describe its support, cross sections, assembly and surface response, then choose the simplest editable representation for each.

## Build, compare, refine

- Use a fresh version folder. In Blender use metres, Z up and front facing negative Y unless the project specifies otherwise. Set pivots at real hinges, axles or attachment points. Keep replaceable parts named and separate. Preserve the editable source before applying destructive operations.
- Build the large masses first. Render a clay pass at the source angle. Overlay silhouettes and compare landmark offsets relative to the object size. Correct camera error before changing shape. Check an independent view to catch a flattened profile. Repeat until the agreed tolerances hold or document the residual.
- Model details that affect outline, gaps, contact or parallax. Use normal or height detail for smaller relief and roughness variation for microscopic wear. Match observed density at the intended camera. Keep procedural seeds, dimensions and palettes editable. Avoid chasing triangle counts from an unrelated object.
- Use Principled BSDF nodes. Use sRGB for base color and non-color data for normals and packed masks. For glTF ORM pack occlusion in R, roughness in G and metallic in B. Treat paint as dielectric even over metal. Give glass an interior and check transmission support. For stylized work preserve intentional flat shading and palette limits. Bake unsupported node networks to UV maps and check seams, padding and texture scale.
- Inspect the back, underside and inside openings. Check winding, duplicate faces, shading, support contact, material boundaries and clipping. Toggle removable parts and recolor one material to catch unwanted sharing. For animation, test extreme poses and transitions. For printing, validate manifoldness, wall thickness and units in the intended slicer separately.

## High-detail reference work

For a close-up, production master, Red Scarf quality request or detailed reference, read [docs/DETAIL.md](docs/DETAIL.md) and execute its workflow. Treat the three basic examples as blockouts. Build a fresh subject from the supplied evidence. Never substitute an example with a palette change.

### 5-Pillar Hybrid Precision Architecture (v2)

For complex characters, props and multi-material assemblies where >95% reference fidelity is required, execute all five pillars in order:

1. **Pillar 1 — Multi-View Anchor Before Detail.** List every visible part, count recurring features and verify front, side and back landmarks across all available turnaround views (4 or 8 angles) before sculpting micro-detail. Fit measured sections with `sections.py` where appropriate and lock attachment coordinates for protruding hardware (keys, straps, handles, hinges, pendants).
2. **Pillar 2 — Hybrid Organic Base + Watertight Procedural CAD Props.** Never rely on an AI-reconstructed or coarsely sculpted mesh for precision mechanical or thin-silhouette parts (clockwork keys, toothed gears, interlinked metal chains, needles/pinheads, cord laces, buckles, eyewear). Surgically remove hallucinated or fused base lumps and replace them with watertight procedural primitives from `detail.py` (`lathe`, `torus`, `gear`, `chain`, `pin`, `sweep`).
   - For textile bows, knife-pleated skirts/collars, gathered ruffles and helical hair/yarn curls, use `detail.py`'s parametric builders (`bow`, `pleated_surface`, `gather_profile`, `curl_lock`) and `pack_uv_atlas()` whenever a folded mesh needs guaranteed non-overlapping uniform-texel UVs.
   - **Soft characters start from an organic base.** For a plush, felt, knitted or cloth character, get a sculpted or reconstructed base mesh before modelling (an image-to-3D GLB, a sculpt, or a backend in [docs/BACKENDS.md](docs/BACKENDS.md)) and open it with `studio.py base.glb`. If there is none and none can be made, tell the user before building from shapes, then follow [Soft characters without a base mesh](docs/DETAIL.md#soft-characters-without-a-base-mesh): it gives real cloth, but less sculpted detail than a reconstructed base. `multiview_qa.py` fails a build whose plain area exceeds the reference's (`smooth_area_excess`).
   - **Organic & plush character rule:** Never assemble an organic plush, felt or knitted character purely from smooth undisplaced CAD ellipses, stovepipe cylinders or flat cardboard slabs. Either start from a sculpted/reconstructed organic base mesh and layer procedural hardware/stitches/fibers on top, OR deform every soft volume with `organic_displace()` / `displace_mesh()` (multi-octave organic puff & gravity slump), break knit silhouettes geometrically with `knit_displace()` / `displace_knit()`, sew apron/pocket/boot seams with physical 3D `running_stitch()`, and add dense backlit silhouette fuzz (`felt_fuzz()` on felted/furry heads & ears; `fibers()` on knit garments).
3. **Pillar 3 — True Material Physics.** Match the real optical construction of every surface using `surfaces.py` and `detail.py`:
   - **Sheer translucent textiles** (organza, tulle, chiffon, lace): generate an `organza` tile (`alpha.png` woven gauze RGBA) and assign `alpha_mode="BLEND"`, `double_sided=True` over a modeled opaque inner lining (arms, petticoat, under-layer).
   - **Needle-felted wool & plush fur**: **never** put a regular rectangular weave (`burlap` or plain grid) on a furry or felted animal head/ears. Use `surfaces.py`'s chaotic multi-directional `felt` tile (salt-and-pepper multi-tone mottling, zero grid) paired with `felt_fuzz()` so ears, cheeks and muzzles carry a real fuzzy backlit halo.
   - **Weathered canvas, aprons, mittens & boots**: use `oatmeal_linen` (organic slub + light/dark oatmeal flecks + warm mottling) and `aged_leather` (pebbled grain + subtle scuff/dust patina) instead of flat single-tone beige or plastic-smooth brown. Reserve `burlap` for crisp uniform plain-weave faces/sacks.
   - **8K soft materials**: for parts made with `soft_surface()` or `soft_finish()`, run `python soft_tiles.py tiles/<name> knit leather linen --size 8192` (1024 while iterating; also `burlap`, `felt`, `wool`) and pass the folder of the same finish to `detail.material(..., vertex_color=True)`. Give locks and loose fibers a plain material. Render the finished pictures with `studio.py ... --final-size=8192`. See [Soft characters without a base mesh](docs/DETAIL.md#soft-characters-without-a-base-mesh).
   - **Hand-knitted wool**: verify recessed ply valleys darken AO (`ao = 1 - 0.38*valley`), use exact IEC sRGB-to-linear tints, set a warm `Sheen Tint` scaled by the sheen strength with `Sheen Weight` at 1 (GLB export drops the weight; `detail.material(sheen=...)` does this), add subtle macro mottling, and pair `knit_displace()` with outward-biased `fibers()` (`COLOR_0` neutral root-to-tip shading, `4–9 mm` length, `0.3–0.5 mm` width at character scale).
   - **16-bit normal/height & anisotropic tangent flow**: pass `--bit-depth 16 --height --tangent` to `surfaces.py` when macro close-ups or displacement need staircase-free 16-bit RGB normals, 16-bit grayscale height maps, or directional yarn/grain tangent flow (`tangent.png`).
   - **Custom photographed or generated swatches**: run `pack_swatch.py` on any 2×2 aligned height/normal/roughness/AO swatch atlas to auto-detect the yarn repeat period, cosine-feather tile seams and re-anchor normal maps directly to height gradients.
   - **Arbitrary editable Blender procedural shaders**: when a surface goes beyond `surfaces.py`'s 11 image tiles (translucent jade, frosted glass, porcelain glaze, patinated brass, velvet, weathered copper), write a validated node graph with `shader_dsl.py` (`ShaderGraph.from_dsl()`, `validate_dsl()`, `to_bpy()`, and `render_swatch()` for canonical `plane`/`bright_ball`/`dark_ball` lookdev checks).
4. **Pillar 4 — Modular Multi-Layer Hierarchy & Full-Spectrum Tintability.** Keep every customizable component on its own named mesh and material (never key materials by hex string). Parent wool fiber meshes under their parent part (`<Part>.fibers` or `<Part>_WoolFibers`) so hiding or recoloring a part stays synchronized. Use neutral/luminance-normalized albedo maps multiplied by `baseColorFactor` so a single-click tint change preserves full 8K micro-detail across any hue.
   - **Automatic 2D-mask-to-3D modular splitting**: when decomposing an existing or sculpted single-mesh character into editable garment/accessory parts, use `segment_parts.py` (`render_multiview_depth()`, `backproject_2d_masks_to_faces()`, `complete_face_labels()`, `refine_labels_spatial_knn()`, `audit_label_cleanliness()`, `separate_mesh_by_labels()`) rather than brittle manual bounding-box splits.
   - **Segmentation, Multi-Modal MRF & Contact Surgery**: never place hard-coded axis-aligned bounding-box cuts across textured skin, faces, or curved hairlines — when neutralized albedo textures are multiplied by per-part `baseColorFactor`, any misassigned forehead, cheek, or stitch-valley triangle flips to the neighboring part's tint. Always use UV-seam-welded adjacency (`weld_eps=1e-4`), protect precision micro-parts (`locked_labels`), refine labels with `refine_labels_multimodal_mrf()` (joint RGB + PBR roughness + metallic + dihedral crease) and `refine_labels_spatial_knn()`, and verify `audit_label_cleanliness()["passed"]`. When two touching parts are fused at rest (e.g., sleeve touching satchel), sever and cap them cleanly with `sever_contact_and_recess()` / `separate_contacts_in_blender()`.
   - **Rig alignment & persistent iteration**: use `rig_utils.py` for exact Umeyama/PCA similarity alignment, glTF top-4 skin-weight hygiene (`normalize_skin_weights`), Blender armature binding (`build_armature`, `bind_skin_weights`), and a persistent stdlib HTTP Blender worker (`BlenderWorkerServer` / `BlenderWorkerClient`). See [docs/BACKENDS.md](docs/BACKENDS.md) for optional GPU plugins.
   - **Quad Retopology, Baking & Realtime WebP Delivery**: for sculpted masters or heavy realtime GLBs, use `retopo_bake.py` (`quad_retopo_and_bake()` for QuadriFlow quad cages + Cycles Normal/AO/Diffuse bakes, and `optimize_glb_realtime()` for `EXT_texture_webp` texture compression + optional Draco).
5. **Pillar 5 — Automated Multi-View Quantitative QA Gate & Grazing-Light Audit.** Reopen the exported GLB through `studio.py` with `--id-map` and `--light-sweep` (plus `--turntable8` for turnaround sheets or `--match-view` for single-view references). Inspect `report.json`, `hero.png`, `macro.png`, `sweep_left/center/right.png`, `id_map.png` and `multiview_qa.py`'s registered contact sheet, signed `diagnostics` (e.g. `lower width +4.2% (wide)`), `mean_texture_energy_ratio` and `mean_contrast_ratio`. `multiview_qa.py` rejects a view whose share of plain, untextured area is more than 0.015 above the reference's (`smooth_area_excess`, `--max-smooth-excess`), so a model built from bare shapes cannot pass against a cloth or wool reference, even when seams and embroidery keep its edge energy high. On tactile/organic references also pass `--min-texture-ratio 0.62`. Change one variable at a time between checkpoints until every silhouette, proportion and material defect clears. Report structural and visual acceptance independently.

### Photographic Material Rejection Checklist

Before accepting a finished asset, inspect `macro.png` alongside `sweep_left.png`, `sweep_center.png` and `sweep_right.png` (`studio.py --light-sweep`) and reject any material that shows:

- **White hotspots on dark matte cloth** — roughness is too low (`< 0.65`) or specular/coat is overpowering diffuse weave.
- **Baked highlights that ignore the moving light** — shadows or bright glints painted into `color.jpg` stay frozen between `sweep_left` and `sweep_right` instead of shifting with real normal relief.
- **Inverted or flat normals** — creases brighten on the shadow side or read as painted stripes under grazing light; re-run `pack_swatch.py` or verify OpenGL `+Y` normal polarity.
- **Visible tile seams, repeating creases or mirrored wear** — period mismatch, non-periodic noise or symmetric UV mirroring; seal seams with `pack_swatch.py` or break repetition across independent UV charts (`pack_uv_atlas()`).
- **Sliding grain across hems or seams** — UV orientation jumps abruptly across adjacent panels instead of following warp/weft grain.
- **Moiré shimmer at mid-shot distance** — weave frequency is too fine for the pixel pitch; reduce UV repeat or blend micro-roughness.

### Single-View Reference Protocol (1 Photo or 1 Sketch)

When the user supplies **only a single reference image** (front photo, 3/4 concept art or product shot) instead of a multi-angle turnaround, keep the exact same 5-Pillar quality bar while making every depth assumption explicit and reversible:

1. **Recover camera angle before sculpting.** Estimate the reference's yaw (`azimuth`), pitch (`elevation`) and focal length (`lens` or `ortho`) from horizon lines, foreshortening or elliptical rims. Pass `--match-view AZ,EL,LENS` (or return `match_view=dict(azimuth=..., elevation=..., lens=...)` from `build()`) so `studio.py` renders `matched.png` on a clean white background at the exact reference viewpoint.
2. **Reconstruct plausible 3D depth—never flat extrusions.** For symmetric or revolved sections, measure `z,left,right` from the single view and pass a documented `depth_ratio` to `sections.measured_single_view()` (e.g. `1.0` for circular limbs/vessels, `0.65–0.85` for torsos, coats or cushions). Infer believable back and underside structure (closed collar wraps, hair buns, rear seams, hinge returns, soles and mounting tabs) so the asset holds up from all 360°.
3. **Keep inferred hardware modular.** Put any inferred rear/hidden components (clasp, back key, rear pocket, underside plate) on separate named meshes so the user can adjust or remove them without rebuilding the visible front.
4. **Verify both the matched view and unseen angles.** Run `multiview_qa.py` directly on the single reference image—passing a transparent RGBA cutout or `--ref-mask mask.png` if the photo has a cluttered real-world background (`python multiview_qa.py reference.jpg out/v01/matched.png out/v01/audit_1view.png --minimum 0.82`)—AND visually inspect `side.png`, `back.png` and `hero.png` to confirm natural depth, ground contact and zero collapsed profiles.
5. **Log every inference clearly.** In your delivery note, separate *directly observed features* from *inferred depth ratios and back-side details* so the user can refine any assumption in one quick pass.

## Execute and verify

Use Blender directly or write a trusted Python builder alongside the project. Read examples.py for three unrelated construction techniques. Implement build() to create the requested mesh objects in an empty scene. Use the bundled studio.py from this skill directory with absolute paths when working elsewhere.

~~~sh
blender -b --factory-startup --python-exit-code 1 -P studio.py -- my_builder.py out/v01 --id-map --light-sweep --match-view 0,0,50
blender -b --factory-startup --python-exit-code 1 -P studio.py -- existing.glb out/review --id-map --light-sweep --turntable8
blender -b --factory-startup --python-exit-code 1 -P auto_rig.py -- existing.glb out/rigged.glb --category auto --clips idle,walk,run,jump,wave --deliverables-dir out/deliverables
python pack_swatch.py swatch_2x2.png tiles/custom_fabric --size 2048
python multiview_qa.py reference.jpg out/v01/matched.png out/v01/audit_1view.png --minimum 0.82 --report out/v01/qa.json
python multiview_qa.py --sheet turnaround.jpg --grid 2x4 out/review/ out/review/audit_8view.png --minimum 0.80 --report out/review/qa.json
~~~

Use a new destination each run. Review scripts before execution. Never run untrusted Python from reference files. Convert curves, instances and procedural geometry to ordinary meshes on an export copy if needed. The helper targets static mesh studies. For rigs, animation, large scenes or special shaders use a dedicated exporter and target-specific tests. If Blender is unavailable, report which steps remain untested.

In builder mode compare report.json before and after export. Diagnose differences in mesh names, material names, triangle totals or world bounds. In GLB mode only the imported state is available. Inspect hero, front, side and back images visually. Add the matched source camera and close-ups separately. Rotate the key light to distinguish painted highlights from surface relief. Retest after fixes.

Deliver the editable master, requested interchange files, previews and a short report listing measured dimensions, mesh counts, assumptions, deviations and outstanding checks. Keep optimized copies separate. Verify budget, materials, motion and performance in the target application before claiming runtime readiness.

### Auto-Rig & Animate (`auto_rig.py`)

Whenever a character or prop needs a skeleton and motion clips, run `auto_rig.py --deliverables-dir DIR` (or pass `--auto-rig [auto|humanoid|biped_ears|quadruped|avian|prop] --clips ...` to `studio.py`). It auto-detects the archetype (`humanoid`, `biped_ears`, `quadruped`, `avian`, or `prop`), calibrates modular inter-part seam joints (`part_bounds`), supports both continuous 3D Gaussian (`--skinning capsule`) and UV-seam-welded surface Laplacian heat-diffusion skinning (`--skinning heat`), solves analytical 2-bone foot-grounding IK, layers periodic damped-spring secondary physics onto trailing ears/tails, and applies $C^0$ soft top-4 glTF pruning, per-segment $C^1$ lower-Z arm floor gates, and automatic torso/head hanging-accessory bone isolation. Every run binds with Dual-Quaternion skinning, runs automated paired-seam deformation & pose physics QA (`audit_rig_deformation()`, `audit_pose_physics()`), and emits the complete standard deliverable set: Hero Rigged GLB, boundary-locked 60-FPS Realtime GLB (optionally WebP-optimized via `--optimize-realtime`), editable `.blend`, balanced AgX/Filmic HD all-clip pose contact sheet, H.264 MP4 animation reel, `rig_report.json`, `README.txt`, and `deliverables.zip`.
