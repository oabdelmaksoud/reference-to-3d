# Reference to 3D

[![Tests](https://github.com/oabdelmaksoud/reference-to-3d/actions/workflows/test.yml/badge.svg)](https://github.com/oabdelmaksoud/reference-to-3d/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Turn a single photo, a sketch, a multi-view turnaround or a written brief into an editable Blender model with a coding agent. The agent chooses a construction method for each part, builds the asset, then checks the exported model against the reference.

**Jump to:** [Basic Examples](#run-the-examples) · [Red Scarf](#red-scarf) · [Clockwork Seamstress (v2)](#clockwork-seamstress) · [Single-View References](#single-view-references) · [5-Pillar Architecture](#build-at-close-up-detail) · [Quick Start](#start-with-your-own-object)

| [Pocket radio](#run-the-examples) | [Fluted vase](#run-the-examples) | [Penguin figurine](#run-the-examples) |
|:---:|:---:|:---:|
| ![Teal radio with brass controls and individual grille slats](assets/radio.png) | ![Terracotta vase with curved flutes and an open lip](assets/vessel.png) | ![Navy and cream penguin with separate wings and feet](assets/bird.png) |
| Bevels and repeated parts | Revolved profile and relief | Layered organic forms |
| 38,976 triangles | 88,064 triangles | 69,888 triangles |

These are Cycles renders of the three GLBs after reimport. Each example is built locally from [Python geometry](examples.py). No model downloads, paid services or API keys are needed to run them.

## Red Scarf

| Original reference | Final 3D model |
|:---:|:---:|
| <img src="assets/red-scarf-reference.png" width="380" alt="Front view from the original eight-view artwork"> | <img src="assets/red-scarf-model.png" width="380" alt="Matching front render of the finished crochet figure"> |

[See all eight original views](assets/red-scarf-sheet.png) · [Watch the 360° turntable (MP4, 4 seconds)](https://github.com/oabdelmaksoud/reference-to-3d/raw/refs/heads/main/assets/red-scarf-360.mp4)

Follow the scarf as the model turns. Two wraps cross beneath the chin and split into fringed tails at the back. The model uses thicker stitches than the artwork, especially around the cheeks and collar.

| Close-ups | 360° view |
|:---:|:---:|
| <img src="assets/red-scarf-details.jpg" width="560" alt="Four close-ups showing the stitched smile, yarn curls, sweater loops and scarf fringe"> | <img src="assets/red-scarf-spin.gif" width="240" alt="Looping turntable of the finished Red Scarf model"> |

[Inspect the close-ups at full size](assets/red-scarf-details.jpg)

The static art master has **2,480,390 triangles**, including **110,000 tapered fiber ribbons**. An 8K yarn color map and 4K normal and surface maps carry the finer detail. The modular version separates the figure into 16 editable parts, so the curls, scarf and sweater can change independently.

Red Scarf inspired this workflow. It was built with a custom procedural script. The gallery shares the artwork and renders only. The three examples above and the three studies in [studies.py](studies.py) are the builds you can reproduce directly with this repository.

## Clockwork Seamstress

| Original reference | Final 3D model (v2 Hybrid Precision) |
|:---:|:---:|
| <img src="assets/clockwork-seamstress-reference.png" width="380" alt="Front view from the original eight-view Clockwork Seamstress artwork"> | <img src="assets/clockwork-seamstress-model.png" width="380" alt="Matching front render of the Clockwork Seamstress v2 modular 3D model"> |

[See all eight original views](assets/clockwork-seamstress-sheet.jpg)

Built with the **5-Pillar Hybrid Precision** workflow introduced in v2, Clockwork Seamstress pairs an organic sculpted wool body with watertight procedural mechanical props and layered translucent fabrics: a plain-weave burlap face with obsidian glass bead eyes, sheer ruby-crimson organza sleeves and underskirt ruffle (`BLEND`) over opaque knitted inner arms and a tucked pleated petticoat, an antique brass wind-up key protruding cleanly from the upper back, a 14-tooth 6-spoke hair-spool gear, a 10-link interlinked brass medallion chain, three steel pins with glass heads, 3D criss-cross red boot laces, and 24 flowing yarn hair wisps.

| Macro close-ups | 360° turntable |
|:---:|:---:|
| <img src="assets/clockwork-seamstress-details.jpg" width="560" alt="Four macro close-ups: woven burlap face and obsidian bead eye, sheer organza sleeve over knitted inner arm, waist scissors with pins and 10-link brass medallion chain, and protruding back wind-up key"> | <img src="assets/clockwork-seamstress-spin.gif" width="240" alt="Looping 360-degree turntable of Clockwork Seamstress v2"> |

[Inspect the macro close-ups at full size](assets/clockwork-seamstress-details.jpg)

### Modular editing & 8-view silhouette audit

<img src="assets/clockwork-seamstress-recolor.jpg" width="760" alt="Live one-click modular recoloring of independent Clockwork Seamstress parts alongside a macro view of the boots and 3D red laces">

The modular GLB separates the character into **28 independent named parts and materials** (plus dedicated `*_WoolFibers` layers totaling **120,000 outward-biased fibers**), packed with a tintable 8K albedo map, 4K 4:4:4 ORM map, 4K normal map and a 1K procedural organza gauze alpha map. Recoloring the hair, sheer sleeves, bodice, pincushion, brass hardware or boot laces requires changing only the target material's `baseColorFactor`.

<img src="assets/clockwork-seamstress-audit.jpg" width="760" alt="Automated 8-view quantitative Silhouette IoU audit comparing Clockwork Seamstress v2 against all eight views of the reference turnaround">

[Inspect the 8-view Silhouette IoU audit at full size](assets/clockwork-seamstress-audit.jpg) — Every view (`v0`–`v7`) improved over the v1 baseline (`+0.0213` on `v6 Left`, `+0.0175` on `v2 Right`, `+0.0109` mean IoU across all 8 angles) using the automated QA gate in [multiview_qa.py](multiview_qa.py).

## Single-view references

You do **not** need an 8-view turnaround sheet to use this skill. If you only have **one photo or one sketch**, the skill switches into its [Single-View Reference Protocol](SKILL.md#single-view-reference-protocol-1-photo-or-1-sketch):

- **Front-only measured sections**: [sections.py](sections.py) accepts 3-column (`z,left,right`) CSVs and infers clean elliptical depth via an explicit `depth_ratio` parameter (`sections.measured_single_view()`).
- **Matched camera rendering**: pass `--match-view AZ,EL,LENS` (or `--match-view 0,0,ortho`) to [studio.py](studio.py) to render `matched.png` on a pure-white QA background at the exact viewpoint of your reference image.
- **1-view Silhouette IoU & color QA**: run [multiview_qa.py](multiview_qa.py) directly on your single image—automatically supporting transparent RGBA cutouts, white/studio backgrounds, or cluttered real-world photos via `--ref-mask mask.png` (`python multiview_qa.py photo.jpg out/v01/matched.png out/v01/audit_1view.png --minimum 0.82`)—while inspecting `side.png`, `back.png` and `hero.png` so hidden sides look natural rather than flat.
- **Transparent inference log**: the agent separates directly observed features from inferred depth ratios and rear-side details, keeping inferred back parts on separate named meshes so they are trivial to adjust.

> Use $reference-to-3d on this single front photo of my crochet character. Estimate the camera angle, infer clean 3D depth with documented depth ratios, keep all garments and accessories modular, verify the matched view with `multiview_qa.py` and list any back-side assumptions.

## Build at close-up detail

Follow the [high-detail guide](DETAIL.md) and the **5-Pillar Hybrid Precision Architecture** in [SKILL.md](SKILL.md) to measure your own reference and build a custom master. The included [studies](studies.py) provide three runnable benchmarks:

- **`bird`** — turns the smooth penguin into a knitted figure with 110,000 outward-biased tapered fibers and backlit root-to-tip vertex shading (`COLOR_0`).
- **`dial`** — builds a brushed-brass machined dial with diamond grip ridges, individual tick inlays and beveled rims.
- **`charm`** — a compact **v2 Hybrid Precision** study combining `burlap`, translucent `organza` (`alphaMode=BLEND`, `doubleSided=True`) over an opaque inner collar, a watertight 14-tooth brass `gear()`, a lathed wind-up key with trefoil `torus()` bow, an 8-link interlinked brass `chain()` and a steel/glass `pin()`.

For your own subject, combine [measured sections](sections.py), resolution-invariant procedural PBR tiles (`surfaces.py`: `wool`, `felt`, `oatmeal_linen`, `aged_leather`, `burlap`, `organza`, `brushed`, `wood`, `stone`, `leather`, `ceramic`), custom 2×2 swatch seam-sealing ([pack_swatch.py](pack_swatch.py)), editable procedural Blender node graphs ([shader_dsl.py](shader_dsl.py)), multi-view 2D-to-3D modular part splitting ([segment_parts.py](segment_parts.py)), rig/similarity utilities and persistent Blender worker ([rig_utils.py](rig_utils.py)), watertight mechanical & organic textile helpers in [detail.py](detail.py), directional lookdev & grazing-light sweeps (`studio.py --light-sweep`), optional GPU backends ([BACKENDS.md](BACKENDS.md)), and automated silhouette + texture-energy QA via [multiview_qa.py](multiview_qa.py).

> Use $reference-to-3d in high-detail mode on my attached reference. Measure the silhouette and repeating details, build a proof, then create an editable master. Show matched views, material close-ups, any inferred areas and the GLB inspection report.

## Start with your own object

Clone the repository into a new folder and open it in your coding agent. For a project that discovers skills under `.agents/skills`, run this from the project root.

~~~sh
git clone https://github.com/oabdelmaksoud/reference-to-3d.git .agents/skills/reference-to-3d
~~~

You can also clone anywhere and point your agent directly to [SKILL.md](SKILL.md). Give it access to Blender and attach your references (a single photo, multiple angles or a turnaround sheet). Include one real dimension if scale matters, the intended use and anything that must stay editable.

> Use $reference-to-3d with the attached front and side photos of my desk lamp. The base is 18 cm across. Preserve the asymmetric shade, brass hinge and fabric cord. Keep the shade pivot editable. Deliver a Blender master, GLB, matching camera views and a report of anything you had to infer.

**How it works** — The agent interprets the images and writes a subject-specific builder or works directly in Blender. [studio.py](studio.py) handles export, inspection and rendering. It accepts a Python builder or GLB. It cannot interpret a photograph on its own.

## Run the examples

Tested with Blender 5.3.1. Use a terminal in this repository with `blender` on your PATH. On macOS you can substitute `/Applications/Blender.app/Contents/MacOS/Blender` for `blender`. Choose a fresh destination for each run.

~~~sh
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/radio radio
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/vase vessel
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/penguin bird
~~~

Open `out/radio/master.blend` to edit the radio. To see a change propagate through the pipeline, copy `examples.py`, replace the enamel color `126866` with `982f35` and run the copy with a new destination.

| Generated file | What to inspect |
| --- | --- |
| master.blend | Editable parts and modifiers before studio lights are added |
| model.glb | Portable geometry and materials |
| hero.png, front.png, side.png, back.png | 50 mm perspective hero + orthographic elevations under procedural 3-panel softbox lighting |
| macro.png | 48-sample 85 mm macro close-up when builder returns `focus` and `width` |
| sweep_left.png, sweep_center.png, sweep_right.png | Optional `--light-sweep` grazing macro passes to catch baked highlights or flat normals |
| matched.png | Optional `--match-view AZ,EL,LENS` white-background render for 1-view QA |
| id_map.png, v0.png..v7.png | Optional `--id-map` segmentation check and `--turntable8` pure-white views for `multiview_qa.py` |
| report.json | Mesh and material names, triangle totals and world bounds in Blender coordinates |
| model_rigged.glb, deliverables/* | Optional `--auto-rig [CATEGORY] --clips ...` full standard deliverable bundle: Hero GLB, Realtime 60-FPS GLB, editable `.blend`, Filmic HD all-clip pose sheet, H.264 MP4 animation reel, Deformation QA `rig_report.json`, and `deliverables.zip` |

To render an existing static GLB without rebuilding it, run the following. This mode produces the report and images only.

~~~sh
blender -b --factory-startup --python-exit-code 1 -P studio.py -- out/radio/model.glb out/review --id-map --turntable8
~~~

## Auto-Rig & Animate

Any generated or imported `.glb` / `.blend` can be automatically rigged and animated locally in Blender with [auto_rig.py](auto_rig.py) (or directly via `studio.py --auto-rig`). It performs part-aware exact seam joint fitting (neck collar, shoulder socket, elbow/wrist cuff, boot ankle), canonical world-aligned bone rolls, Dual-Quaternion volume-preserving skinning with smooth collar/socket pinning, automated deformation QA (`max_p99_edge_stretch`, `max_neck_seam_delta_mm`), and exports the **complete standard deliverable bundle** on every run:

- `<stem>_rigged.glb` — Hero full-detail multi-clip rigged GLB (all modular meshes + fiber layers)
- `<stem>_rigged_realtime.glb` — Lightweight 60-FPS web/game-engine rigged GLB (PBR textures, skeleton, and all NLA clips)
- `<stem>_rigged.blend` — Editable Blender master scene (Dual-Quaternion Armature + NLA tracks)
- `<stem>_all_poses_hd.png` — Balanced Filmic 3-point HD contact sheet covering **all** generated clips
- `<stem>_animation_reel.mp4` — Rendered H.264 showcase video looping through every clip (when `ffmpeg` is available)
- `<stem>_rig_report.json`, `README.txt`, and `<stem>_deliverables.zip` — Full rig/QA manifest and one-click bundle

| Category | Skeleton | Available Clips |
| --- | --- | --- |
| `humanoid` | 19-bone game-ready biped | `idle`, `walk`, `run`, `jump`, `wave` |
| `biped_ears` | 22-bone stylized/mascot biped (+ articulated ears & tail) | `idle`, `walk`, `run`, `jump`, `wave` |
| `quadruped` | 20-bone four-legged creature (+ articulated tail) | `idle`, `trot`, `gallop`, `jump` |
| `avian` | 11-bone bird/penguin (+ articulated wings/flippers & tail) | `idle`, `waddle`, `flap` |
| `prop` | 2-bone collectible/product rig | `idle_hover`, `turntable_360`, `inspect_bounce` |

~~~sh
# Standalone Auto-Rig & Animate with full standard deliverable bundle (Hero GLB + Realtime GLB + HD Pose Sheet + MP4 Reel + QA JSON + ZIP)
blender -b --factory-startup --python-exit-code 1 -P auto_rig.py -- model.glb out/model_rigged.glb --category auto --clips idle,walk,run,jump,wave --deliverables-dir out/deliverables

# Or build + QA + full standard rigged deliverable bundle in one studio.py pass
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/penguin_rigged bird --auto-rig avian --clips idle,waddle,flap
~~~

## Beyond the examples

| Brief | What to model first | What to verify |
| --- | --- | --- |
| Restore a vintage car from side and rear photos | Axle centers, wheelbase, roof profile | Wheel clearance and continuous panel reflections |
| Build a woven backpack from a single sketch | Filled volume, inferred `depth_ratio`, seam lines and strap paths | Buckle openings, back strap return and fabric tension |
| Recreate a stone archway for a game | Span, depth and spring line | Walkable opening and matching collision |
| Make a stylized tree from a paragraph | Trunk taper, branch hierarchy and canopy masses | Silhouette from below and believable attachments |
| Model a crochet character from 1 or 8 views | Proportions, facial landmarks and garment layers | Stitch direction, fiber density, sheer lining and foot contact |

For a new procedural asset, ask the agent to write a Python file defining `build()` in an empty scene. Use metres, Z up and front toward negative Y. Create named meshes and use Principled BSDF nodes for materials. Extra command arguments are passed to the function as strings. Review builders before running them because they execute Python with local file access.

~~~sh
blender -b --factory-startup --python-exit-code 1 -P studio.py -- lamp.py out/lamp-v01
~~~

Here `lamp.py` is your new builder. The three example functions and three studies are starting points. Any mesh design can use the same handoff.

## Know what passed

Builder mode stops if mesh or material names change, the total triangle count changes, a world bound shifts by more than 0.1 mm at metre scale, or a `detail.material` loses its linear tint, packed ORM map, `alphaMode=BLEND` translucency or `doubleSided` flag. Read `report.json` for differences. Check the rendered colors, silhouette, contact and fine detail yourself. Matching geometry statistics cannot prove a visual match.

Run the pure-Python unit test suite outside Blender at any time (also executed automatically via GitHub Actions on every push):

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v test_detail
~~~

The core studio helper targets static and modular meshes, while [rig_utils.py](rig_utils.py) provides Umeyama similarity alignment, glTF top-4 skin-weight normalization, Blender armature binding, and a persistent stdlib HTTP Blender worker. Released under the [MIT License](LICENSE); selected algorithms are adapted from MIT-licensed [Humanoit](https://github.com/azakhary/humanoit) and MIT/Apache-2.0 [VAST AI Research](https://github.com/VAST-AI-Research) projects (`ShaderAgent`, `GeoSAM2`, `SkinTokens`) — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
