# Reference to 3D

[![Tests](https://github.com/oabdelmaksoud/reference-to-3d/actions/workflows/test.yml/badge.svg)](https://github.com/oabdelmaksoud/reference-to-3d/actions/workflows/test.yml)
[![Release](https://img.shields.io/github/v/release/oabdelmaksoud/reference-to-3d?color=2ea44f)](https://github.com/oabdelmaksoud/reference-to-3d/releases/tag/v2.4.1)
[![Blender](https://img.shields.io/badge/Blender-4.0%20--%205.3-orange?logo=blender&logoColor=white)](https://www.blender.org/)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**A deterministic, QA-gated engineering framework and coding-agent skill for turning single photos, sketches, multi-view turnarounds, or written briefs into modular, macro-detailed, rigged and animated Blender / glTF 2.0 3D assets.**

Every stage is verifiable: measured cross-sections, resolution-invariant PBR micro-surface synthesis, automated Silhouette IoU and texture-energy grading, continuous-field Dual-Quaternion auto-rigging with objective millimetre-scale seam-crack auditing, and one-command production deliverable bundling — all running **100% locally on CPU** with zero mandatory cloud APIs or paid dependencies.

**Quick Navigation:**
[Architecture](#system-architecture) · [Auto-Rig & Animate (v2.4.1)](#auto-rig--animate-v241) · [5-Pillar Hybrid Precision](#5-pillar-hybrid-precision-engineering) · [Module Matrix](#module--subsystem-matrix) · [Showcases](#production-showcases) · [Single-View Protocol](#single-view-reference-protocol) · [GPU Studio Plugins](#optional-tier-2-gpu-character-studio-plugins) · [CLI Cookbook](#cli-cookbook) · [Verification & CI](#verification--ci-gates)

---

## System Architecture

```mermaid
flowchart LR
    A[Reference Intake<br/>1-View / Multi-View / 8-View / Brief] --> B[Geometry & Modularity<br/>sections.py · detail.py<br/>segment_parts.py]
    B --> C[Micro-Surface Lookdev<br/>surfaces.py · pack_swatch.py<br/>shader_dsl.py]
    C --> D[Studio Render & QA Gate<br/>studio.py · multiview_qa.py<br/>compare_masks.py]
    D -->|Silhouette IoU / Light-Sweep<br/>Delta Feedback| B
    D -->|Verified Static Master| E[Continuous-Field Auto-Rig<br/>auto_rig.py · rig_utils.py]
    E --> F[Standard Production Bundle<br/>Hero GLB · 60-FPS Realtime GLB<br/>.blend · HD Pose Sheet<br/>H.264 Reel · QA JSON · ZIP]
```

| Stage | Core Principle | Hard Automated Gate |
| --- | --- | --- |
| **1. Measurement & Construction** | Measured 3D sections (`z,left,right,front,back` or single-view `z,left,right` + `depth_ratio`), watertight mechanical solids, organic knit/felt displacement, and multi-view 2D-to-3D part partitioning | Exact mesh/material naming, watertightness, non-overlapping UV charts (`pack_uv_atlas`) |
| **2. Micro-Surface Lookdev** | Resolution-invariant normal tilt, physically recessed ply grooves + valley AO, periodic 2×2 swatch seam sealing, inverted-Y normal anchoring, and round-trip Shader DSL graphs | Linear tint preservation, packed 4:4:4 ORM integrity, `alphaMode=BLEND` + `doubleSided` checks, grazing `--light-sweep` audit |
| **3. Multi-View & Single-View QA** | Automated silhouette extraction (RGBA alpha, studio white, or explicit `--ref-mask`), contact-shadow trimming, largest-component cleanup, signed boundary diagnostics, and texture-energy grading | Configurable Silhouette IoU floor (`multiview_qa.py --minimum 0.82`), GLB round-trip bound drift `< 0.1 mm` |
| **4. Auto-Rig & Animate (`v2.4.1`)** | Part-aware anatomical joint fitting, unified continuous 3D Gaussian skinning field, $C^0$ soft top-K pruning, Dual-Quaternion binding, automatic hanging-accessory bone isolation, and boundary-locked realtime decimation | Paired-vertex `cKDTree` seam-crack QA (`p95_seam_crack_mm`), `p99_edge_stretch`, 4-joint glTF weight normalization (`sum == 1.0`) |

---

## Auto-Rig & Animate (`v2.4.1`)

Any modular or monolithic `.glb` / `.blend` can be rigged, animated, deformation-audited, and packaged in one headless Blender command via [auto_rig.py](auto_rig.py) (or inline through `studio.py --auto-rig`).

### Mathematical Guarantees

1. **Seam-Continuity Theorem (Unified 3D Skinning Field)**
   Per-object bone masks create discontinuous weight cliffs wherever two modular parts share an open border (e.g., head-to-collar, sleeve-to-hand, overalls-to-boots). For `humanoid`, `biped_ears`, and `quadruped` characters, `auto_rig.py` evaluates a **single continuous 3D localized Gaussian skinning field** $W(x, y, z)$ across all structural body and garment meshes using log-sum-exp stabilization, a $C^1$ zero-anchored midline smoothstep, and knee-conditioned lateral leg gates. Any two vertices on adjacent parts sharing rest-pose position $(x, y, z)$ receive **mathematically identical bone weights**, guaranteeing zero inter-part cracking under motion.
   - **Per-segment $C^1$ lower-Z arm floor gates**: Every arm capsule (`upper_arm`, `forearm`, `hand`) is gated smoothly from below (`z_seg - 0.065·H` to `z_seg - 0.010·H`) in addition to the upper-Z neck guard, ensuring flared coat skirts, aprons, and pouches hanging beneath resting hands receive **0.0 arm weight** while preserving seamless cuff-to-hand continuity.

2. **$C^0$ Continuous Soft Top-K Weight Pruning (`rig_utils.py`)**
   Standard glTF 2.0 restricts skinning to at most $K = 4$ bone influences per vertex. Naive hard top-K truncation introduces a discontinuous step cliff whenever the 4th and 5th ranked weights swap across a seam. `normalize_skin_weights(..., soft_top_k=True)` applies soft thresholding prior to renormalization:
   $$w_i' = \max\!\big(0,\; w_i - w_{(K+1)}\big), \qquad \hat{w}_i = \frac{w_i'}{\sum_{j=1}^{K} w_j'}$$
   eliminating rank-4/5 tearing cliffs while strictly satisfying glTF 2.0 top-4 normalization ($\sum_i \hat{w}_i = 1$).

3. **Automatic Hanging-Accessory Weight Isolation**
   Independent hanging accessories and trailing props are automatically isolated to their anatomical anchor region so swinging arms or legs never grab or warp nearby bags, straps, or hair — using subset Gaussian recomputation to prevent floating-point underflow on waist-length trails:
   - **Torso-isolated (`100% torso`, `0% arm/leg`)**: `satchel`, `bag`, `pouch`, `strap`, `sling`, `backpack`, `quiver`, `holster`, `snap`, `buckle`, `button`, `badge`, plus waist-tied `apron` + `bow`.
   - **Torso + Head**: `scarf`, `cloak`, `cape`.
   - **Head-isolated (`100% head`, `0% arm/leg`)**: `braid`, `ponytail`, `pigtail`, `hair`, `bow`, `ribbon`, `scrunchie`, `earring`, `glasses`, `goggles`, `beret`.

4. **Part-Aware Anatomical Joint Calibration & Boundary-Locked Realtime Export**
   - **Torso-depth centering (`cy`)**: Anchors spine/limb depth to `b_torso` when present so thick back braids, capes, or backpacks never pull joints behind the spine.
   - **Collar clamp & hand-only arm fallback**: Clamps `z_neck` against tall hoods/collars and calibrates the full shoulder-to-wrist chain directly from `b_hand` even when sleeves are part of a unified coat mesh.
   - **Boundary-locked `DECIMATE`**: Locks all open part-seam edges (`_BoundaryLock` on `e.is_boundary`) before realtime mesh decimation and automatically strips `.fibers` / `_WoolFibers` / `wool_fibers` companion layers for 60-FPS web and game-engine delivery.

### Verified Rigging Showcases (`v2.4.1`)

| **Basil the Chef Bunny v2** (`biped_ears`, 22 bones — `max_p95_seam_crack_mm = 0.16 mm` across 13 paired seams) |
| :---: |
| <img src="assets/basil-v2-poses.jpg" width="880" alt="Basil the Chef Bunny v2 Filmic HD 5-clip pose sheet: IDLE, WALK, RUN, JUMP, WAVE with 0.16 mm max p95 seam crack"> |

| **Teal-Coat Crochet Traveler** (`humanoid`, 19 bones — isolated satchel `p99 = 1.008`, isolated back braid `p99 = 1.016`, zero sleeve webbing) |
| :---: |
| <img src="assets/teal-coat-poses.jpg" width="880" alt="Teal-Coat Crochet Traveler Filmic HD 5-clip pose sheet: IDLE, WALK, RUN, JUMP, WAVE with torso-isolated leather satchel and head-isolated braid"> |

### Supported Rig Categories & Standard Deliverable Bundle

| Category | Skeleton | Built-In Procedural Clips | Best For |
| --- | --- | --- | --- |
| `humanoid` | 19-bone game-ready biped | `idle`, `walk`, `run`, `jump`, `wave` | Characters, dolls, crochet/stylized humans |
| `biped_ears` | 22-bone mascot biped (+ articulated ears & tail) | `idle`, `walk`, `run`, `jump`, `wave` | Anthropomorphic animals, plush mascots |
| `quadruped` | 20-bone four-legged rig (+ articulated tail) | `idle`, `trot`, `gallop`, `jump` | Animals, mounts, fantasy creatures |
| `avian` | 11-bone bird rig (+ articulated wings/flippers & tail) | `idle`, `waddle`, `flap` | Penguins, owls, stylized birds |
| `prop` | 2-bone turntable/inspect rig | `idle_hover`, `turntable_360`, `inspect_bounce` | Collectibles, hardware, hero products |

Every Auto-Rig run produces the **complete standard deliverable bundle** automatically:

| Artifact | Purpose |
| --- | --- |
| `<stem>_rigged.glb` | Full-detail hero glTF 2.0 binary (all modular parts, PBR textures, fiber layers, skeleton, NLA clips) |
| `<stem>_rigged_realtime.glb` | Lightweight 60-FPS WebGL / Unity / Godot / Unreal GLB (boundary-locked decimation, stripped fiber strands) |
| `<stem>_rigged.blend` | Editable Blender master scene (Dual-Quaternion Armature + named NLA tracks) |
| `<stem>_all_poses_hd.png` | Balanced Filmic 3-point Cycles HD contact sheet covering **every** generated clip |
| `<stem>_animation_reel.mp4` | H.264 showcase video looping smoothly through every animation clip (`ffmpeg`) |
| `<stem>_rig_report.json` | Objective deformation QA manifest (`paired_seam_groups`, `p95_seam_crack_mm`, `p99_edge_stretch`, bone/clip metadata) |
| `README.txt` & `<stem>_deliverables.zip` | One-click portable archive and integration guide |

---

## 5-Pillar Hybrid Precision Engineering

Detailed in [SKILL.md](SKILL.md) and [DETAIL.md](DETAIL.md), v2 combines sculptural fidelity with deterministic procedural craftsmanship:

1. **Measured Silhouettes & Organic/Mechanical Primitives** — `sections.py` interpolates front/side/single-view CSV contours; `detail.py` provides capped-normal sweeps, watertight gears, chains, lathed keys, pins, bows, gathered hems, 3-layer pleated surfaces, helical curl locks, `organic_displace`, `knit_displace`, `running_stitch`, and outward-biased backlit `felt_fuzz` / wool fibers (`COLOR_0`).
2. **Resolution-Invariant Procedural PBR & Swatch Sealing** — `surfaces.py` generates deterministic 512–4K tiles (`wool`, `felt`, `oatmeal_linen`, `aged_leather`, `burlap`, `organza`, `brushed`, `wood`, `stone`, `leather`, `ceramic`) with resolution-invariant normal tilt scaling and physically recessed ply grooves + valley AO. `pack_swatch.py` turns 2×2 custom texture swatches into seamless periodic PBR sets and automatically fixes inverted-Y normal maps.
3. **Editable Node-Graph DSL & Non-Overlapping UV Packing** — `shader_dsl.py` parses, validates, round-trips, and builds ShaderAgent-compatible Blender Principled BSDF node trees; `detail.pack_uv_atlas()` splits folded pleated geometry into non-overlapping `[0, 1]^2` UV charts.
4. **Multi-View 2D-to-3D Modular Segmentation & Tint-Bleed Hardening** — `segment_parts.py` renders multi-view RGB/depth + camera manifests, lifts 2D masks onto 3D mesh faces via depth-tested visibility voting, welds glTF UV seams (`weld_eps=1e-4`) before island pruning and flood-fill (`locked_labels` preserves micro-parts like eyes, smiles, snaps, and buttons), applies UV-seam-immune multi-scale 3D spatial k-NN consensus cleanup (`refine_labels_spatial_knn()`), and enforces a speckle QA gate (`audit_label_cleanliness()`) before `separate_mesh_by_labels()`.
5. **Automated Lookdev, Silhouette & Deformation QA** — `studio.py` + `multiview_qa.py` enforce GLB round-trip parity (`< 0.1 mm` bound drift), grazing-angle `--light-sweep` normal checks, flat-plastic texture-energy detection, 1-view or 8-view Silhouette IoU grading, and persistent HTTP Blender worker execution (`rig_utils.py`).

---

## Module & Subsystem Matrix

| Module | Runtime | Core Responsibilities & Key APIs |
| --- | --- | --- |
| [studio.py](studio.py) | Blender | Headless build/import orchestrator, 3-panel Cycles softbox lighting, `--match-view`, `--light-sweep`, `--id-map`, `--turntable8`, `--auto-rig`, GLB round-trip contract gate, `report.json` |
| [auto_rig.py](auto_rig.py) | Blender + Pure Python | Category auto-detection, 5 parametric skeletons, part-bounds seam fitting, continuous 3D Gaussian skinning, hanging-accessory isolation, procedural NLA clips, `audit_rig_deformation()`, standard deliverable packager |
| [rig_utils.py](rig_utils.py) | Pure Python (+ Blender bind) | Exact Umeyama similarity alignment (`umeyama_similarity`), glTF top-4 $C^0$ soft top-K `normalize_skin_weights()`, armature construction, persistent stdlib HTTP Blender worker |
| [detail.py](detail.py) | Blender + Pure Python | Linear sRGB/hex color math, watertight `gear`/`chain`/`lathe`/`pin`/`torus`/`bow`, `pleated_surface`, `curl_lock`, `organic_displace`, `knit_displace`, `running_stitch`, `felt_fuzz`, `pack_uv_atlas` |
| [surfaces.py](surfaces.py) | Pure Python (`numpy`/`PIL`) | Deterministic resolution-invariant procedural PBR tile generator (albedo, height, normal, packed ORM, organza alpha) with valley AO |
| [sections.py](sections.py) | Pure Python | Multi-view (`z,left,right,front,back`) and single-view (`z,left,right` + `depth_ratio`) measured cross-section parser & interpolator |
| [pack_swatch.py](pack_swatch.py) | Pure Python | 2×2 periodic seam sealing, inverted-Y normal detection/flipping, packed ORM synthesis |
| [shader_dsl.py](shader_dsl.py) | Pure Python (+ Blender build) | ShaderAgent-compatible declarative material DSL parser, validator, serializer, and presets |
| [segment_parts.py](segment_parts.py) | Pure Python (+ Blender split) | Multi-view depth-buffered 2D-mask backprojection, UV-seam-welded adjacency, `locked_labels` flood-fill, multi-scale 3D spatial k-NN speckle cleanup (`refine_labels_spatial_knn`), and `audit_label_cleanliness` QA gate |
| [multiview_qa.py](multiview_qa.py) | Pure Python | 1-view, 2×2 sheet, and 8-view Silhouette IoU & color/texture-energy QA with RGBA alpha, shadow trimming, `--ref-mask`, and signed boundary diagnostics |
| [compare_masks.py](compare_masks.py) | Pure Python | Fast pairwise silhouette mask diff & overlay generator |
| [examples.py](examples.py) & [studies.py](studies.py) | Blender | Runnable baseline builders (`radio`, `vessel`, `bird`) and high-detail studies (`bird` fibers, `dial` brass, `charm` v2 Hybrid Precision) |
| [test_detail.py](test_detail.py) | Pure Python | **22 deterministic unit tests** covering geometry, PBR math, seam-continuity theorems, accessory isolation, UV-seam-welded spatial segmentation hardening, UV packing, DSL, and QA (run in CI on Python 3.11 & 3.12) |

---

## Production Showcases

### Baseline Procedural Examples (Zero External Dependencies)

| [Pocket radio](#cli-cookbook) | [Fluted vase](#cli-cookbook) | [Penguin figurine](#cli-cookbook) |
| :---: | :---: | :---: |
| ![Teal radio with brass controls and individual grille slats](assets/radio.png) | ![Terracotta vase with curved flutes and an open lip](assets/vessel.png) | ![Navy and cream penguin with separate wings and feet](assets/bird.png) |
| Bevels and repeated parts | Revolved profile and relief | Layered organic forms |
| 38,976 triangles | 88,064 triangles | 69,888 triangles |

Cycles renders of the three GLBs after reimport, built locally from [examples.py](examples.py). No model downloads, paid services, or API keys required.

### Clockwork Seamstress (v2 Hybrid Precision)

| Original reference | Final 3D model (v2 Hybrid Precision) |
| :---: | :---: |
| <img src="assets/clockwork-seamstress-reference.png" width="380" alt="Front view from the original eight-view Clockwork Seamstress artwork"> | <img src="assets/clockwork-seamstress-model.png" width="380" alt="Matching front render of the Clockwork Seamstress v2 modular 3D model"> |

[See all eight original views](assets/clockwork-seamstress-sheet.jpg)

Pairs an organic sculpted wool body with watertight procedural mechanical props and layered translucent fabrics: plain-weave burlap face with obsidian glass bead eyes, sheer ruby-crimson organza sleeves and underskirt ruffle (`BLEND`) over opaque knitted inner arms and a tucked pleated petticoat, an antique brass wind-up key protruding cleanly from the upper back, a 14-tooth 6-spoke hair-spool gear, a 10-link interlinked brass medallion chain, three steel pins with glass heads, 3D criss-cross red boot laces, and 24 flowing yarn hair wisps.

| Macro close-ups | 360° turntable |
| :---: | :---: |
| <img src="assets/clockwork-seamstress-details.jpg" width="560" alt="Four macro close-ups: woven burlap face and obsidian bead eye, sheer organza sleeve over knitted inner arm, waist scissors with pins and 10-link brass medallion chain, and protruding back wind-up key"> | <img src="assets/clockwork-seamstress-spin.gif" width="240" alt="Looping 360-degree turntable of Clockwork Seamstress v2"> |

[Inspect the macro close-ups at full size](assets/clockwork-seamstress-details.jpg)

#### Modular Recoloring & 8-View Silhouette IoU Audit

<img src="assets/clockwork-seamstress-recolor.jpg" width="760" alt="Live one-click modular recoloring of independent Clockwork Seamstress parts alongside a macro view of the boots and 3D red laces">

Separated into **28 independent named parts and materials** (plus dedicated `*_WoolFibers` layers totaling **120,000 outward-biased fibers**), packed with a tintable 8K albedo map, 4K 4:4:4 ORM map, 4K normal map, and a 1K procedural organza gauze alpha map. Recoloring any garment or hardware piece requires editing only its `baseColorFactor`.

<img src="assets/clockwork-seamstress-audit.jpg" width="760" alt="Automated 8-view quantitative Silhouette IoU audit comparing Clockwork Seamstress v2 against all eight views of the reference turnaround">

[Inspect the 8-view Silhouette IoU audit at full size](assets/clockwork-seamstress-audit.jpg) — Every angle (`v0`–`v7`) improved over v1 (`+0.0213` on `v6 Left`, `+0.0175` on `v2 Right`, `+0.0109` mean IoU across all 8 views) via [multiview_qa.py](multiview_qa.py).

### Red Scarf (Static Art Master Benchmark)

| Original reference | Final 3D model |
| :---: | :---: |
| <img src="assets/red-scarf-reference.png" width="380" alt="Front view from the original eight-view artwork"> | <img src="assets/red-scarf-model.png" width="380" alt="Matching front render of the finished crochet figure"> |

[See all eight original views](assets/red-scarf-sheet.png) · [Watch the 360° turntable (MP4, 4 seconds)](https://github.com/oabdelmaksoud/reference-to-3d/raw/refs/heads/main/assets/red-scarf-360.mp4)

| Close-ups | 360° view |
| :---: | :---: |
| <img src="assets/red-scarf-details.jpg" width="560" alt="Four close-ups showing the stitched smile, yarn curls, sweater loops and scarf fringe"> | <img src="assets/red-scarf-spin.gif" width="240" alt="Looping turntable of the finished Red Scarf model"> |

[Inspect the close-ups at full size](assets/red-scarf-details.jpg) — **2,480,390 triangles** including **110,000 tapered fiber ribbons**, 8K yarn color map, 4K normal/ORM maps, and 16 modular editable parts.

---

## Single-View Reference Protocol

You do **not** need an 8-view turnaround sheet. Given **one photo or sketch**, the skill automatically engages its [Single-View Reference Protocol](SKILL.md#single-view-reference-protocol-1-photo-or-1-sketch):

- **Front-only measured sections**: [sections.py](sections.py) parses 3-column (`z,left,right`) CSVs and infers clean elliptical 3D depth via explicit `depth_ratio` (`sections.measured_single_view()`).
- **Exact camera-matched QA**: Pass `--match-view AZ,EL,LENS` (or `0,0,ortho`) to [studio.py](studio.py) to render `matched.png` on pure white at the reference camera angle.
- **1-view Silhouette IoU & color QA**: Run [multiview_qa.py](multiview_qa.py) directly on RGBA cutouts, studio backgrounds, or cluttered photos (`--ref-mask mask.png`) while checking `side.png`, `back.png`, and `hero.png` for natural depth.
- **Explicit inference log**: Directly observed features are separated from inferred rear/depth geometry, with inferred parts kept on independent named meshes for effortless editing.

> Use `$reference-to-3d` on this single front photo of my crochet character. Estimate the camera angle, infer clean 3D depth with documented depth ratios, keep all garments and accessories modular, verify the matched view with `multiview_qa.py`, auto-rig with standard deliverables, and list any back-side assumptions.

---

## Optional Tier-2 GPU Character Studio Plugins

Core `reference-to-3d` requires **only CPU + Blender + `numpy` + `Pillow`**. When an NVIDIA GPU or Hugging Face Space is available, open-weights backends from [VAST AI Research](https://github.com/VAST-AI-Research) plug directly into the same QA, segmentation, and rigging contracts (full guide in [BACKENDS.md](BACKENDS.md)):

| Stage | Optional Backend | License | Integration Hook |
| --- | --- | --- | --- |
| Local single-image sculpted base | `TripoSG` / `TripoSR` | MIT | Export base GLB → `studio.py` + `multiview_qa.py` |
| Thin open cloth & coat hems | `TripoSF` (SparseFlex $1024^3$) | MIT | Open-shell garments without solid-blob artifacts |
| Coarse procedural → micro-relief | `DetailGen3D` | MIT | Sculpt folds onto exact `sections.py` silhouettes |
| Auto modular segmentation & completion | `GeoSAM2` + `HoloPart` | Apache-2.0 / MIT | `segment_parts.render_multiview_depth()` → backprojection + flood-fill |
| Learned arbitrary-topology rigging | `SkinTokens` / `AniGen` | MIT | `rig_utils.umeyama_similarity()` → `build_armature()` + `bind_skin_weights()` |
| Multi-object 3D scenes & dioramas | `MIDI-3D` / `Mira-Scene` | Apache-2.0 / MIT | Spatially aligned environments around hero characters |

---

## CLI Cookbook

### 1. Install as a Coding-Agent Skill

```sh
git clone https://github.com/oabdelmaksoud/reference-to-3d.git .agents/skills/reference-to-3d
python3 -m pip install -r .agents/skills/reference-to-3d/requirements.txt
```

On macOS, substitute `/Applications/Blender.app/Contents/MacOS/Blender` for `blender` if Blender is not on `PATH`.

### 2. Build, Render & Inspect Baseline Examples or High-Detail Studies

```sh
# Baseline procedural examples
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/radio radio
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/vase vessel
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/penguin bird

# High-detail hybrid study (burlap + sheer organza + watertight brass gear/chain/key)
blender -b --factory-startup --python-exit-code 1 -P studio.py -- studies.py out/charm charm --light-sweep

# Inspect any existing GLB with segmentation ID map and 8-view QA turntable
blender -b --factory-startup --python-exit-code 1 -P studio.py -- out/radio/model.glb out/review --id-map --turntable8
```

### 3. Auto-Rig & Animate with Standard Production Deliverables

```sh
# Standalone Auto-Rig on any modular or monolithic GLB (outputs Hero GLB, Realtime GLB,
# editable .blend, Filmic HD pose sheet, H.264 MP4 reel, Deformation QA JSON, and ZIP)
blender -b --factory-startup --python-exit-code 1 -P auto_rig.py -- \
  character.glb out/character_rigged.glb \
  --category auto \
  --clips idle,walk,run,jump,wave \
  --deliverables-dir out/deliverables

# End-to-end build + QA + full rigged deliverable bundle in one pass
blender -b --factory-startup --python-exit-code 1 -P studio.py -- \
  examples.py out/penguin_rigged bird \
  --auto-rig avian --clips idle,waddle,flap
```

### 4. Quantitative Silhouette & Lookdev QA

```sh
# Single-view QA against a photo (optional --ref-mask for cluttered backgrounds)
python3 multiview_qa.py reference.png out/v01/matched.png out/v01/audit_1view.png --minimum 0.82

# 2x2 reference sheet auto-crop QA
python3 multiview_qa.py --sheet turnaround_2x2.png out/v01 out/v01/audit_sheet.png --minimum 0.82
```

### 5. Authoring a Custom Procedural Builder

Create any Python file exposing `build()` in an empty Blender scene using **metres**, **+Z up**, and **front toward -Y** with named meshes and Principled BSDF materials, then execute via `studio.py`:

```sh
blender -b --factory-startup --python-exit-code 1 -P studio.py -- custom_character.py out/custom-v01
```

> **Security note**: Review third-party builder scripts before running them, as Blender executes them with local Python file access.

---

## Verification & CI Gates

`studio.py` fails fast in builder mode if mesh or material names drift, total triangle counts change on GLB round-trip, world bounds shift by more than **0.1 mm** at metre scale, or a `detail.material` loses its linear tint, packed ORM map, `alphaMode=BLEND` translucency, or `doubleSided` flag.

Run the pure-Python test suite locally without Blender (also enforced via GitHub Actions on Python 3.11 & 3.12 on every push):

```sh
python3 -m pip install -r requirements.txt
python3 -m py_compile *.py
python3 -m unittest -v test_detail
```

| Test Group (`test_detail.py` — 22/22 Passing) | Verified Invariants |
| --- | --- |
| **Auto-Rig Seam Continuity & Accessory Isolation** | Category auto-detection, all 5 skeletons, Seam-Continuity Theorem (`max diff == 0` at shared boundaries), $C^0$ soft top-K rank-swap continuity, 1 mm spatial Lipschitz continuity (`< 0.05`), satchel/braid/apron-bow bone isolation (`0.000000` arm/leg bleed) |
| **Umeyama Alignment, Skinning & Worker** | Exact similarity recovery (`R, s, t`), glTF top-4 skin-weight sum & pruning, stdlib persistent HTTP Blender worker |
| **Procedural Geometry & UV Packing** | Capped sweep normals, watertight `gear`/`chain`/`lathe`/`pin`, `bow`/`gather_profile`/`pleated_surface`/`curl_lock`, non-overlapping `pack_uv_atlas` |
| **Procedural PBR & Swatch Sealing** | Deterministic tile generation, resolution-invariant normal tilt (512 vs 1024), recessed wool grooves & valley AO, 2×2 periodic seam sealing & inverted-Y normal fix |
| **Shader DSL, Segmentation & Multi-View QA** | ShaderAgent DSL round-trip, 2D-mask-to-3D-face visibility voting & flood-fill, UV-seam-welded adjacency, `locked_labels` micro-part protection, 3D spatial k-NN speckle cleanup & `audit_label_cleanliness`, RGBA/shadow-trimmed/masked/sheet Silhouette IoU, organic plush lookdev QA |

---

## License & Attribution

Released under the [MIT License](LICENSE). Selected algorithms are adapted from MIT-licensed [Humanoit](https://github.com/azakhary/humanoit) and MIT/Apache-2.0 [VAST AI Research](https://github.com/VAST-AI-Research) projects (`ShaderAgent`, `GeoSAM2`, `SkinTokens`) — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full notices and license provenance.
