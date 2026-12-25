<div align="center">

# Reference to 3D

**Deterministic Blender / glTF 2.0 pipeline and coding-agent skill for turning photos, sketches, turnarounds, or text briefs into modular, macro-detailed, rigged and animated 3D assets locally on CPU.**

[![Tests](https://github.com/oabdelmaksoud/reference-to-3d/actions/workflows/test.yml/badge.svg)](https://github.com/oabdelmaksoud/reference-to-3d/actions/workflows/test.yml)
[![Release](https://img.shields.io/github/v/release/oabdelmaksoud/reference-to-3d?color=2ea44f)](https://github.com/oabdelmaksoud/reference-to-3d/releases/latest)
[![Blender](https://img.shields.io/badge/Blender-4.2%20--%205.3-orange?logo=blender&logoColor=white)](https://www.blender.org/)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Showcases](#showcases) · [Quick Start](#quick-start) · [Architecture](#architecture--modules) · [Auto-Rig & Animate](#auto-rig--animate) · [Testing & CI](#testing--ci)

</div>

---

## Showcases

### Rigged & Animated Characters (`auto_rig.py`)

| **Teal-Coat Crochet Traveler** — `humanoid` (19 bones · 5 clips: IDLE, WALK, RUN, JUMP, WAVE) · [Watch MP4 reel](https://github.com/oabdelmaksoud/reference-to-3d/raw/refs/heads/main/assets/teal-coat-reel.mp4) |
| :---: |
| <img src="assets/teal-coat-poses.jpg" width="880" alt="Teal-Coat Crochet Traveler Filmic HD 5-clip pose sheet: IDLE, WALK, RUN, JUMP, WAVE"> |

| **Basil the Chef Bunny v2** — `biped_ears` (22 bones with ears & tail · `0.16 mm` max p95 seam crack across 13 paired seams) |
| :---: |
| <img src="assets/basil-v2-poses.jpg" width="880" alt="Basil the Chef Bunny v2 Filmic HD 5-clip pose sheet: IDLE, WALK, RUN, JUMP, WAVE"> |

### High-Detail Static Masters

| **Clockwork Seamstress** (28 modular parts · 120K wool fibers) | **Red Scarf** (16 modular parts · 2.48M tris · 110K fiber ribbons) |
| :---: | :---: |
| <img src="assets/clockwork-seamstress-model.png" width="380" alt="Clockwork Seamstress v2 modular 3D model"> | <img src="assets/red-scarf-model.png" width="380" alt="Red Scarf finished crochet 3D model"> |

<details>
<summary><b>Clockwork Seamstress — Reference, Macro Close-Ups, 360° Spin, Modular Recolor & 8-View IoU Audit</b></summary>

| Original Front Reference | Macro Close-Ups | 360° Turntable |
| :---: | :---: | :---: |
| <img src="assets/clockwork-seamstress-reference.png" width="230" alt="Clockwork Seamstress original front reference"> | <img src="assets/clockwork-seamstress-details.jpg" width="380" alt="Clockwork Seamstress macro close-ups"> | <img src="assets/clockwork-seamstress-spin.gif" width="210" alt="Clockwork Seamstress 360-degree spin"> |

[All 8 original turnaround views](assets/clockwork-seamstress-sheet.jpg) · Burlap face, bead eyes, sheer crimson organza (`BLEND`) over knitted inner arms and pleated petticoat, watertight brass wind-up key, 14-tooth gear, 10-link brass chain, 3 glass-head pins, 3D boot laces, and 24 yarn hair wisps.

<img src="assets/clockwork-seamstress-recolor.jpg" width="760" alt="One-click modular recoloring of independent Clockwork Seamstress parts">

<img src="assets/clockwork-seamstress-audit.jpg" width="760" alt="Automated 8-view Silhouette IoU audit">

</details>

<details>
<summary><b>Red Scarf — Reference, Macro Close-Ups & 360° Turntable</b></summary>

| Original Front Reference | Macro Close-Ups | 360° Turntable |
| :---: | :---: | :---: |
| <img src="assets/red-scarf-reference.png" width="230" alt="Red Scarf original front reference"> | <img src="assets/red-scarf-details.jpg" width="380" alt="Red Scarf macro close-ups"> | <img src="assets/red-scarf-spin.gif" width="210" alt="Red Scarf 360-degree spin"> |

[All 8 original views](assets/red-scarf-sheet.png) · [Watch 360° MP4 turntable](https://github.com/oabdelmaksoud/reference-to-3d/raw/refs/heads/main/assets/red-scarf-360.mp4) · 8K yarn albedo, 4K normal/ORM maps, 110,000 tapered fiber ribbons, and 16 modular parts.

</details>

### Baseline Procedural Examples (`examples.py`, Zero External Dependencies)

| Pocket Radio (`38,976` tris) | Fluted Vase (`88,064` tris) | Penguin Figurine (`69,888` tris) |
| :---: | :---: | :---: |
| ![Teal radio with brass controls and grille slats](assets/radio.png) | ![Terracotta vase with curved flutes](assets/vessel.png) | ![Navy and cream penguin with separate wings and feet](assets/bird.png) |

---

## Quick Start

**Requirements**: Blender 4.2–5.3, Python 3.11+, `numpy`, and `pillow`. Optional: `ffmpeg` (for H.264 MP4 animation reels) and `scipy` (accelerates `cKDTree` queries; pure-NumPy fallback is built in). `requirements.txt` installs into your system Python; scripts run inside Blender do not need Pillow, except `--optimize-realtime`. Without Pillow in Blender's own Python, that flag leaves the realtime GLB unchanged and says so in the report; run step 8 on the file instead.

**As a plugin.** In Claude Code, run this in a session, then start a new one:

```text
/plugin install reference-to-3d --marketplace oabdelmaksoud/reference-to-3d
```

Then ask for a 3D model and attach the picture. A local clone works too: give its path in place of `oabdelmaksoud/reference-to-3d`. The plugin does not install Blender or the Python packages; the skill's first step checks for them.

**As a skill folder, for Codex and other assistants, or on its own.** Codex does not load this plugin's skill, so clone the kit into its skills folder instead: `.agents/skills` in a project, or `~/.agents/skills` for every project.

```sh
# 1. Install as a coding-agent skill (or clone standalone)
git clone https://github.com/oabdelmaksoud/reference-to-3d.git .agents/skills/reference-to-3d
python3 -m pip install -r .agents/skills/reference-to-3d/requirements.txt

cd .agents/skills/reference-to-3d
python3 check_setup.py   # finds Blender and says what is missing

# 2. Build & QA a baseline example (exports GLB, renders, report.json; add --blend for the .blend)
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/radio radio

# 3. Generate PBR tiles and run the v2 hybrid study (burlap + organza BLEND + brass CAD props)
python3 surfaces.py tiles/charm/burlap burlap --size 1024
python3 surfaces.py tiles/charm/organza organza --size 1024
python3 surfaces.py tiles/charm/brass brushed --size 1024
blender -b --factory-startup --python-exit-code 1 -P studio.py -- \
  studies.py out/charm charm tiles/charm proof --id-map --light-sweep

# 4. Auto-Rig & Animate any modular or monolithic GLB into the full deliverable bundle
blender -b --factory-startup --python-exit-code 1 -P auto_rig.py -- \
  character.glb out/character_rigged.glb \
  --category auto \
  --skinning heat \
  --optimize-realtime \
  --clips idle,walk,run,jump,wave \
  --deliverables-dir out/deliverables

# 5. Build + QA + Auto-Rig in one pass
blender -b --factory-startup --python-exit-code 1 -P studio.py -- \
  examples.py out/penguin_rigged bird \
  --auto-rig avian --clips idle,waddle,flap

# 6. Quantitative QA: outline (IoU), color and plain-area share against the reference (single photo or turnaround sheet)
python3 multiview_qa.py reference.png out/v01/matched.png out/v01/audit_1view.png --minimum 0.86
python3 multiview_qa.py --sheet turnaround.jpg --grid 2x4 out/review/ out/review/audit_8view.png --minimum 0.84

# 7. Calculate the shape from the pictures, then render from their own angles (see docs/ACCURACY.md)
python3 shape_fit.py out/review/model.glb out/review/fitted.glb --sheet turnaround.jpg --grid 2x4
blender -b --factory-startup --python-exit-code 1 -P studio.py -- my_builder.py out/fitted --fit out/review/fitted_fit.json
python3 multiview_qa.py --sheet turnaround.jpg --grid 2x4 out/fitted out/fitted/audit.png --minimum 0.88

# 8. Optimize any GLB for 60-FPS realtime delivery (WebP EXT_texture_webp + compact 4-byte repack)
python3 retopo_bake.py optimize character_rigged_realtime.glb character_webp.glb --max-dim 2048 --format webp  # viewer must support WebP; use --format png or jpeg otherwise
```

> On macOS, substitute `/Applications/Blender.app/Contents/MacOS/Blender` if `blender` is not on `PATH`. Review third-party builder scripts before running them, as Blender executes them with local Python file access.

---

## Architecture & Modules

```mermaid
flowchart LR
    A[Reference Intake<br/>1-View · Multi-View · Brief] --> B[Geometry & Segmentation<br/>sections.py · detail.py<br/>segment_parts.py]
    B --> C[PBR & Shaders<br/>surfaces.py · pack_swatch.py<br/>shader_dsl.py]
    C --> D[Studio & QA Gate<br/>studio.py · multiview_qa.py]
    D -->|IoU / Light-Sweep<br/>Feedback| B
    D -->|Verified Static GLB| E[Auto-Rig & Animate<br/>auto_rig.py · rig_utils.py]
    E --> F[Deliverable Bundle<br/>Hero + Realtime GLB · .blend<br/>HD Sheet · MP4 · QA JSON · ZIP]
```

| Stage | Modules | Capabilities & Automated Gates |
| --- | --- | --- |
| **Geometry & Modularity** | [sections.py](sections.py), [detail.py](detail.py), [segment_parts.py](segment_parts.py), [sleeve.csv](sleeve.csv) | Front/side or single-view (`depth_ratio`) measured cross-sections; watertight `gear`, `chain`, `lathe`, `pin`, `bow`, `pleated_surface`, `curl_lock`, `organic_displace`, `knit_displace`, `running_stitch`, `felt_fuzz`, `pack_uv_atlas`; depth-buffered 2D-to-3D part splitting with UV-seam welding (`weld_eps=1e-4`), `locked_labels`, multi-modal RGB + roughness + metallic + normal Potts-MRF (`refine_labels_multimodal_mrf`), 3D k-NN speckle QA (`audit_label_cleanliness`), and fused-contact severing + watertight loop capping (`sever_contact_and_recess`, `separate_contacts_in_blender`) |
| **PBR, Shaders & Retopo** | [surfaces.py](surfaces.py), [pack_swatch.py](pack_swatch.py), [shader_dsl.py](shader_dsl.py), [retopo_bake.py](retopo_bake.py) | 13 resolution-invariant procedural PBR tiles (`wool`, `felt`, `oatmeal_linen`, `aged_leather`, `burlap`, `organza`, `brushed`, `hammered`, `aged_metal`, `wood`, `stone`, `leather`, `ceramic`) with 8- or 16-bit normal/height PNG export (`--bit-depth 16 --height`) and anisotropic `--tangent` flow maps; 2×2 periodic swatch seam sealing; ShaderAgent-compatible DSL; QuadriFlow quad retopology + Cycles Normal/AO/Diffuse baking (`quad_retopo_and_bake`) and WebP/Draco GLB optimization (`optimize_glb_realtime`) |
| **Your Own Tools** | [toolbox.py](toolbox.py), [docs/TOOLBOX.md](docs/TOOLBOX.md) | When the kit lacks a shape or surface: write it, have it tested and rendered, and keep it for every later project. |
| **Removable Pieces** | [pieces.py](pieces.py), [docs/PIECES.md](docs/PIECES.md) | Models are built as named pieces over a complete core. List, remove, recolor or replace a coat, hat or lid in the finished GLB, without Blender. |
| **Matching a Photo** | [scene_fit.py](scene_fit.py), [photo_shapes.py](photo_shapes.py), [photo_paint.py](photo_paint.py), [photo_light.py](photo_light.py), [scene_physics.py](scene_physics.py), [photo_scan.py](photo_scan.py), [scan_plan.py](scan_plan.py), [scan_pieces.py](scan_pieces.py), [docs/PHOTO_MATCH.md](docs/PHOTO_MATCH.md) | Solves the camera together with unknown sizes, cuts shapes along the outlines in the photo, paints the photo onto each piece and fills in what was hidden, so that pieces can still be moved. Scores shapes and colors separately, and renders from a step to the side. `photo_scan.py` turns many photos or a video into a real scan on a Mac, free and offline; `scan_plan.py` says where more photos are needed, and `scan_pieces.py` cuts the scan into the named pieces of your model. |
| **Soft Materials & Painting** | [detail.py](detail.py), [soft_shapes.py](soft_shapes.py), [filled_shapes.py](filled_shapes.py), [soft_details.py](soft_details.py), [soft_tiles.py](soft_tiles.py), [reference_paint.py](reference_paint.py) | `soft_surface()` builds a part as burlap, linen, knit, felt, leather or wool in one call, with threads, creases, wear and loose fibers in real sizes; `soft_tiles.py` adds matching 8K maps of single fibers, yarn twist and leather pores; `tufts()` adds thick combed locks for tails and manes; `yarn()` makes plied strands; `paint_from_reference()` puts the wear and stains of a turnaround sheet on the model |
| **Calculated Shape** | [shape_fit.py](shape_fit.py), [shape_solver.py](shape_solver.py), [glb_shape.py](glb_shape.py), [shape_error.py](shape_error.py), [cutout.py](cutout.py), [mask_tools.py](mask_tools.py), [docs/ACCURACY.md](docs/ACCURACY.md) | From a turnaround sheet or two or more pictures, calculates the size, place and bend of every part and the angle of every picture, tested on pictures kept back. Names the parts to rebuild. Sets the real size from one known length, and places the paint of the pictures through the fit. `shape_error.py` measures the true 3D error against a scan or CAD file. NumPy only. |
| **Studio & QA** | [studio.py](studio.py), [reference_view.py](reference_view.py), [scene_view.py](scene_view.py), [multiview_qa.py](multiview_qa.py), [compare_masks.py](compare_masks.py) | Headless Cycles renderer (`--id-map`, `--light-sweep`, `--match-view`, `--turntable8`, `--fit`, `--auto-rig`, `--final-size=8192` for 8K pictures); GLB round-trip parity (`< 0.1 mm` bound drift, linear tint, ORM, `BLEND` checks); 1-view / sheet Silhouette IoU (RGBA alpha, studio white, or `--ref-mask`), shadow trimming, signed proportion diagnostics, and tactile texture-energy grading |
| **Rigging & Worker** | [auto_rig.py](auto_rig.py), [surface_pieces.py](surface_pieces.py), [stiff_parts.py](stiff_parts.py), [rig_utils.py](rig_utils.py) | 5 parametric skeletons, part-bounds seam fitting, Dual-Quaternion continuous 3D Gaussian or surface Laplacian heat-diffusion skinning (`--skinning capsule\|heat`), 2-bone sagittal leg IK foot grounding, damped-spring secondary physics (ears/tails), Umeyama alignment, $C^0$ soft top-4 glTF weights, deformation & physics QA (`audit_rig_deformation`, `audit_pose_physics`), AgX lookdev, and stdlib HTTP Blender worker |
| **Examples, Tests & Guides** | [examples.py](examples.py), [examples_soft.py](examples_soft.py), [studies.py](studies.py), [test_detail.py](test_detail.py), [test_shape.py](test_shape.py), [SKILL.md](SKILL.md), [docs/DETAIL.md](docs/DETAIL.md), [docs/BACKENDS.md](docs/BACKENDS.md) | 3 baseline builders, 3 high-detail studies, 187 pure-Python unit tests, agent-skill spec (including the [Single-View Reference Protocol](docs/PRECISION.md#single-view-reference-protocol-1-photo-or-1-sketch)), master build cookbook, and optional Tier-2 GPU plugins (`TripoSG`, `TripoSF`, `DetailGen3D`, `GeoSAM2`, `HoloPart`, `SkinTokens`, `MIDI-3D`) |

---

## Auto-Rig & Animate

### Skinning Mechanics

- **Continuous 3D Gaussian Field**: Evaluates one localized 3D Gaussian field across all structural body and garment meshes, giving vertices at shared rest-pose coordinates across adjacent modular parts identical bone weights.
- **Surface Heat-Diffusion Skinning (`--skinning heat`)**: Solves the UV-seam-welded sparse surface Laplacian heat equilibrium $(L + \operatorname{diag}(c)) U = \operatorname{diag}(c) P$ (via `scipy.sparse.linalg.spsolve` with a built-in pure-NumPy preconditioned Conjugate Gradient fallback), preventing bone influence from jumping across air gaps between arms, skirts, and satchels.
- **2-Bone Foot-Grounding IK & Secondary Spring Physics**: Automatically solves analytical law-of-cosines leg IK to plant stance feet at $Z \ge \text{floor}$ (`--no-ground-feet` to disable) and integrates a periodic 2nd-order damped harmonic oscillator onto trailing ears and tails (`--no-secondary-physics` to disable).
- **Per-Segment $C^1$ Lower-Z Arm Floor Gates**: Smoothly gates `upper_arm`, `forearm`, and `hand` capsules from below (in addition to the upper-Z neck guard), keeping flared coat skirts and hip geometry beneath resting hands at `0.0` arm weight.
- **$C^0$ Soft Top-4 glTF Pruning**: Applies $w_i' = \max(0, w_i - w_{(5)})$ before renormalization so rank-4/5 bone swaps across seams stay continuous while satisfying glTF 2.0 4-joint normalization ($\sum_i \hat{w}_i = 1$).
- **Hanging-Accessory Bone Isolation**: Automatically isolates `satchel`, `bag`, `pouch`, `strap`, `sling`, `backpack`, `quiver`, `holster`, `snap`, `buckle`, `button`, `badge`, and `apron`+`bow` to torso bones; `scarf`, `cloak`, and `cape` to torso + head; and `braid`, `ponytail`, `pigtail`, `hair`, `bow`, `ribbon`, `scrunchie`, `earring`, `glasses`, `goggles`, and `beret` to head bones.
- **Boundary-Locked & WebP Realtime Export**: Locks open part-seam edges (`_BoundaryLock`) prior to decimation, strips `.fibers` / `_WoolFibers` companion meshes, and optionally repacks textures with `--optimize-realtime` (`EXT_texture_webp`, e.g., shrinking the Teal-Coat realtime GLB from `60.89 MB` to `16.47 MB` / `-72.95%` with identical triangle count).

### Categories & Standard 8-File Deliverable Bundle

| Category | Skeleton | Default Clips | Additional `--clips` |
| --- | --- | --- | --- |
| `humanoid` | 19 bones | `idle`, `walk`, `run`, `jump` | `wave` |
| `biped_ears` | 22 bones (+ ears & tail) | `idle`, `walk`, `run`, `jump` | `wave` |
| `quadruped` | 19 bones (+ 2-bone tail) | `idle`, `trot`, `gallop`, `jump` | — |
| `avian` | 11 bones (+ wings & tail) | `idle`, `waddle`, `flap` | — |
| `prop` | 2 bones (`root`, `body`) | `idle_hover`, `turntable_360` | `inspect_bounce` |

Running `auto_rig.py --deliverables-dir DIR` (or `studio.py --auto-rig`) outputs:
1. `<stem>_rigged.glb` — Full-detail hero glTF 2.0 (all modular parts, PBR maps, fiber layers, skeleton, NLA clips)
2. `<stem>_rigged_realtime.glb` — Lightweight 60-FPS realtime glTF 2.0 (boundary-locked decimation, fibers stripped)
3. `<stem>_rigged.blend` — Editable Blender master scene (Dual-Quaternion armature + named NLA tracks)
4. `<stem>_all_poses_hd.png` — Balanced AgX (with Filmic fallback) Cycles HD pose contact sheet covering all generated clips
5. `<stem>_animation_reel.mp4` — H.264 looping showcase video across all clips (requires `ffmpeg`; pass `--no-reel` to skip)
6. `<stem>_rig_report.json` — Rig metadata, paired-seam deformation QA (`p95_seam_crack_mm`, `p99_edge_stretch`), and pose physics QA (`max_floor_penetration_mm`, `total_collision_vertices`). Seam values are `null` when no touching parts were found to measure
7. `README.txt` — Bundle manifest and engine import notes
8. `<stem>_deliverables.zip` — Portable archive of the bundle

---

## Testing & CI

Run the 187 pure-Python unit tests locally without Blender (also enforced in GitHub Actions on Python 3.11 and 3.12 on every push and PR):

```sh
python3 -m pip install -r requirements.txt
python3 -m py_compile *.py
python3 -m unittest -v test_detail test_shape
```

Run the rig, retopology, depth-render, pose-sheet and shader-swatch integration tests in real Blender (GitHub Actions runs them on Blender 4.2, 4.5 and 5.3, on Linux and Windows):

```sh
blender -b --factory-startup --python-exit-code 1 -P test_blender.py
```

---

## License

Released under the [MIT License](LICENSE). Selected algorithms are adapted from MIT-licensed [Humanoit](https://github.com/azakhary/humanoit) and MIT/Apache-2.0 [VAST AI Research](https://github.com/VAST-AI-Research) projects (`ShaderAgent`, `GeoSAM2`, `SkinTokens`) — see [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).
