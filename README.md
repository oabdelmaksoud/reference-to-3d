<div align="center">

# Reference to 3D

**Turn single photos, sketches, multi-view turnarounds, or text briefs into modular, macro-detailed, rigged and animated Blender / glTF 2.0 3D assets — 100% locally on CPU.**

[![Tests](https://github.com/oabdelmaksoud/reference-to-3d/actions/workflows/test.yml/badge.svg)](https://github.com/oabdelmaksoud/reference-to-3d/actions/workflows/test.yml)
[![Release](https://img.shields.io/github/v/release/oabdelmaksoud/reference-to-3d?color=2ea44f)](https://github.com/oabdelmaksoud/reference-to-3d/releases/latest)
[![Blender](https://img.shields.io/badge/Blender-4.0%20--%205.3-orange?logo=blender&logoColor=white)](https://www.blender.org/)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Quick Start](#quick-start) · [Pipeline](#pipeline) · [Auto-Rig & Animate](#auto-rig--animate) · [Showcases](#showcases) · [Modules](#repository-layout) · [Testing & CI](#testing--ci)

</div>

---

## Live Showcases

### Rigged & Animated Characters (`auto_rig.py`)

| **Teal-Coat Crochet Traveler** — `humanoid` (19 bones) · Spotless face & satchel separation · Zero right-sleeve webbing · [Watch 5-clip MP4 reel](https://github.com/oabdelmaksoud/reference-to-3d/raw/refs/heads/main/assets/teal-coat-reel.mp4) |
| :---: |
| <img src="assets/teal-coat-poses.jpg" width="880" alt="Teal-Coat Crochet Traveler Filmic HD 5-clip pose sheet: IDLE, WALK, RUN, JUMP, WAVE"> |

| **Basil the Chef Bunny v2** — `biped_ears` (22 bones with articulated ears & tail) · `0.16 mm` max p95 seam crack across 13 paired seams |
| :---: |
| <img src="assets/basil-v2-poses.jpg" width="880" alt="Basil the Chef Bunny v2 Filmic HD 5-clip pose sheet: IDLE, WALK, RUN, JUMP, WAVE"> |

### High-Detail Static Masters (Hybrid Organic + Procedural CAD)

| Clockwork Seamstress (28 modular parts · 120K fibers) | Red Scarf (16 modular parts · 2.48M tris · 110K fibers) |
| :---: | :---: |
| <img src="assets/clockwork-seamstress-model.png" width="380" alt="Clockwork Seamstress v2 modular 3D model"> | <img src="assets/red-scarf-model.png" width="380" alt="Red Scarf finished crochet 3D model"> |

---

## Quick Start

### 1. Install as a Coding-Agent Skill or Standalone Toolkit

```sh
git clone https://github.com/oabdelmaksoud/reference-to-3d.git .agents/skills/reference-to-3d
python3 -m pip install -r .agents/skills/reference-to-3d/requirements.txt
```

> On macOS, substitute `/Applications/Blender.app/Contents/MacOS/Blender` if `blender` is not on `PATH`. Core execution requires only **Blender 4.0–5.3 + `numpy` + `pillow`** (no paid APIs or GPU required).

### 2. Core Commands

```sh
# Build & QA a procedural model or high-detail study (exports GLB, .blend, renders, report.json)
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/radio radio
blender -b --factory-startup --python-exit-code 1 -P studio.py -- studies.py out/charm charm --id-map --light-sweep

# Auto-Rig & Animate any modular or monolithic GLB into the full 8-file deliverable bundle
blender -b --factory-startup --python-exit-code 1 -P auto_rig.py -- \
  character.glb out/character_rigged.glb \
  --category auto \
  --clips idle,walk,run,jump,wave \
  --deliverables-dir out/deliverables

# End-to-end build + QA + Auto-Rig in a single pass
blender -b --factory-startup --python-exit-code 1 -P studio.py -- \
  examples.py out/penguin_rigged bird \
  --auto-rig avian --clips idle,waddle,flap

# Quantitative Silhouette IoU & tactile texture-energy QA (1-view photo or 2x4 turnaround sheet)
python3 multiview_qa.py reference.png out/v01/matched.png out/v01/audit_1view.png --minimum 0.82
python3 multiview_qa.py --sheet turnaround.jpg --grid 2x4 out/review/ out/review/audit_8view.png --minimum 0.80
```

---

## Pipeline

```mermaid
flowchart LR
    A[Reference Intake<br/>1-View · Multi-View · Brief] --> B[Geometry & Modularity<br/>sections.py · detail.py<br/>segment_parts.py]
    B --> C[Micro-Surface Lookdev<br/>surfaces.py · pack_swatch.py<br/>shader_dsl.py]
    C --> D[Studio Render & QA Gate<br/>studio.py · multiview_qa.py]
    D -->|IoU / Light-Sweep<br/>Feedback| B
    D -->|Verified Master| E[Continuous-Field Auto-Rig<br/>auto_rig.py · rig_utils.py]
    E --> F[Standard Deliverable Bundle<br/>Hero + Realtime GLB · .blend<br/>HD Sheet · MP4 · QA JSON · ZIP]
```

| Stage | What It Does | Automated Gate |
| --- | --- | --- |
| **1. Geometry & Modularity** | Measured front/side or single-view (`depth_ratio`) cross-sections, watertight procedural hardware (`gear`, `chain`, `lathe`, `pin`, `bow`, `pleated_surface`), organic knit/felt displacement, and UV-seam-welded 2D-to-3D part splitting (`refine_labels_spatial_knn`) | Named modular meshes, watertight solids, non-overlapping UVs (`pack_uv_atlas`), speckle QA (`audit_label_cleanliness`) |
| **2. Micro-Surface Lookdev** | Resolution-invariant PBR tiles (`wool`, `felt`, `oatmeal_linen`, `aged_leather`, `burlap`, `organza`, `brushed`, etc.) with recessed ply grooves + valley AO, periodic 2×2 swatch sealing, and declarative Shader DSL graphs | Linear tint preservation, 4:4:4 packed ORM integrity, `alphaMode=BLEND` + `doubleSided`, grazing `--light-sweep` |
| **3. Silhouette & Texture QA** | Automatic foreground extraction (RGBA alpha, studio white, or `--ref-mask`), contact-shadow trimming, signed proportion diagnostics, and tactile texture-energy grading | Configurable Silhouette IoU floor (`--minimum`), GLB round-trip bound drift `< 0.1 mm` |
| **4. Auto-Rig & Animate** | Part-aware seam joint calibration, unified continuous 3D Gaussian skinning field, $C^0$ soft top-4 glTF pruning, $C^1$ lower-Z arm floor gates, Dual-Quaternion binding, accessory isolation, and boundary-locked realtime export | Paired-vertex seam-crack QA (`p95_seam_crack_mm`), `p99_edge_stretch`, strict glTF top-4 weight sum (`== 1.0`) |

---

## Auto-Rig & Animate

### Skinning & Deformation Guarantees

- **Unified 3D Skinning Field (Zero Seam Cracking)**: Evaluates one continuous localized 3D Gaussian field across all structural body and garment parts, so vertices on neighboring modular parts at identical rest coordinates receive mathematically identical weights.
- **Per-Segment $C^1$ Lower-Z Arm Floor Gates**: Smoothly gates `upper_arm`, `forearm`, and `hand` capsules from below as well as below the neck, guaranteeing flared coat skirts, aprons, and hip accessories beneath resting hands receive `0.0` arm weight.
- **$C^0$ Continuous Soft Top-K glTF Pruning (`rig_utils.py`)**: Applies soft thresholding $w_i' = \max(0, w_i - w_{(5)})$ before renormalization so rank-4/5 swaps never create tearing cliffs across seams while keeping strict glTF 2.0 4-bone compliance.
- **Automatic Hanging-Accessory Bone Isolation**: Isolates bags, satchels, straps, snaps, buttons, and waist-tied aprons to `100% torso`, scarves/capes to `torso + head`, and braids, bows, glasses, and hats to `100% head`.
- **Boundary-Locked Realtime Export**: Locks open part-seam boundaries before decimation and strips companion `_WoolFibers` / `.fibers` strands for lightweight 60-FPS WebGL, Unity, Godot, and Unreal delivery.

### Supported Categories & Standard 8-File Deliverable Bundle

| Category | Skeleton | Built-In Clips |
| --- | --- | --- |
| `humanoid` | 19-bone biped | `idle`, `walk`, `run`, `jump`, `wave` |
| `biped_ears` | 22-bone mascot (+ ears & tail) | `idle`, `walk`, `run`, `jump`, `wave` |
| `quadruped` | 20-bone four-legged (+ tail) | `idle`, `trot`, `gallop`, `jump` |
| `avian` | 11-bone bird (+ wings & tail) | `idle`, `waddle`, `flap` |
| `prop` | 2-bone turntable/inspect | `idle_hover`, `turntable_360`, `inspect_bounce` |

Every `auto_rig.py --deliverables-dir` run outputs the complete standard bundle:
1. `<stem>_rigged.glb` — Full-detail hero glTF 2.0 (all modular parts, PBR textures, fiber layers, skeleton, NLA clips)
2. `<stem>_rigged_realtime.glb` — Lightweight 60-FPS realtime glTF 2.0 (boundary-locked decimation, fibers stripped)
3. `<stem>_rigged.blend` — Editable Blender master scene (Dual-Quaternion armature + named NLA tracks)
4. `<stem>_all_poses_hd.png` — Balanced Filmic 3-point Cycles HD pose sheet across all clips
5. `<stem>_animation_reel.mp4` — H.264 showcase video looping smoothly through every clip
6. `<stem>_rig_report.json` — Deformation QA report (`paired_seam_groups`, `p95_seam_crack_mm`, `p99_edge_stretch`)
7. `README.txt` & `<stem>_deliverables.zip` — Integration notes and one-click portable archive

---

## Showcases

### Baseline Procedural Examples (Zero External Dependencies)

| Pocket Radio (`38,976` tris) | Fluted Vase (`88,064` tris) | Penguin Figurine (`69,888` tris) |
| :---: | :---: | :---: |
| ![Teal radio with brass controls and grille slats](assets/radio.png) | ![Terracotta vase with curved flutes](assets/vessel.png) | ![Navy and cream penguin with separate wings and feet](assets/bird.png) |

<details>
<summary><b>Clockwork Seamstress — Reference Comparison, Macro Close-Ups, Turntable, Modular Recolor & 8-View IoU Audit</b></summary>

| Original Reference | Final 3D Model |
| :---: | :---: |
| <img src="assets/clockwork-seamstress-reference.png" width="360" alt="Clockwork Seamstress original front reference"> | <img src="assets/clockwork-seamstress-model.png" width="360" alt="Clockwork Seamstress v2 3D render"> |

[View all 8 original turnaround views](assets/clockwork-seamstress-sheet.jpg) · Plain-weave burlap face, obsidian glass bead eyes, sheer crimson organza (`BLEND`) over knitted inner arms and pleated petticoat, antique brass wind-up key, 14-tooth gear, 10-link interlinked brass chain, 3 glass-head pins, 3D red boot laces, and 24 yarn hair wisps across **28 independent parts** + **120,000 wool fibers**.

| Macro Close-Ups | 360° Turntable |
| :---: | :---: |
| <img src="assets/clockwork-seamstress-details.jpg" width="540" alt="Clockwork Seamstress macro close-ups"> | <img src="assets/clockwork-seamstress-spin.gif" width="230" alt="Clockwork Seamstress 360-degree spin"> |

<img src="assets/clockwork-seamstress-recolor.jpg" width="760" alt="One-click modular recoloring of independent Clockwork Seamstress parts">

<img src="assets/clockwork-seamstress-audit.jpg" width="760" alt="Automated 8-view Silhouette IoU audit">

</details>

<details>
<summary><b>Red Scarf — Reference Comparison, Macro Close-Ups & 360° Turntable</b></summary>

| Original Reference | Final 3D Model |
| :---: | :---: |
| <img src="assets/red-scarf-reference.png" width="360" alt="Red Scarf original front reference"> | <img src="assets/red-scarf-model.png" width="360" alt="Red Scarf finished 3D model"> |

[View all 8 original views](assets/red-scarf-sheet.png) · [Watch 360° MP4 turntable](https://github.com/oabdelmaksoud/reference-to-3d/raw/refs/heads/main/assets/red-scarf-360.mp4) · **2,480,390 triangles**, **110,000 tapered fiber ribbons**, 8K albedo, 4K normal/ORM, and 16 modular editable parts.

| Macro Close-Ups | 360° Turntable |
| :---: | :---: |
| <img src="assets/red-scarf-details.jpg" width="540" alt="Red Scarf macro close-ups"> | <img src="assets/red-scarf-spin.gif" width="230" alt="Red Scarf 360-degree spin"> |

</details>

---

## Single-View & Optional GPU Workflows

- **Single-View Reference Protocol (1 Photo or Sketch)**: No turnaround sheet required — `sections.py` infers 3D depth from 3-column (`z,left,right`) CSVs via `depth_ratio`, `studio.py --match-view AZ,EL,LENS` renders exact camera-matched QA views, and `multiview_qa.py` scores RGBA cutouts or cluttered photos (`--ref-mask`). Full protocol in [SKILL.md](SKILL.md#single-view-reference-protocol-1-photo-or-1-sketch).
- **Optional Tier-2 GPU Plugins**: When an NVIDIA GPU or Hugging Face Space is available, MIT/Apache-2.0 models from [VAST AI Research](https://github.com/VAST-AI-Research) (`TripoSG`, `TripoSF`, `DetailGen3D`, `GeoSAM2`, `HoloPart`, `SkinTokens`, `MIDI-3D`) plug directly into `studio.py`, `segment_parts.py`, and `rig_utils.py`. See [docs/BACKENDS.md](docs/BACKENDS.md).

---

## Repository Layout

| Area | Files | Purpose |
| --- | --- | --- |
| **Studio & QA** | [studio.py](studio.py), [multiview_qa.py](multiview_qa.py), [compare_masks.py](compare_masks.py) | Headless Cycles renderer (`--id-map`, `--light-sweep`, `--match-view`, `--turntable8`, `--auto-rig`), GLB round-trip gate, Silhouette IoU & texture-energy QA |
| **Geometry & PBR** | [detail.py](detail.py), [sections.py](sections.py), [surfaces.py](surfaces.py), [pack_swatch.py](pack_swatch.py), [shader_dsl.py](shader_dsl.py) | Measured cross-sections, watertight CAD/textile primitives, organic/knit displacement, fibers, UV atlas packing, 11 PBR tile types, swatch seam sealing, Shader DSL |
| **Segmentation & Rigging** | [segment_parts.py](segment_parts.py), [auto_rig.py](auto_rig.py), [rig_utils.py](rig_utils.py) | Multi-view depth-tested 2D-to-3D part splitting with UV-seam welding & 3D k-NN speckle QA, continuous-field Dual-Quaternion auto-rigging, Umeyama alignment & HTTP Blender worker |
| **Examples & Tests** | [examples.py](examples.py), [studies.py](studies.py), [sleeve.csv](sleeve.csv), [test_detail.py](test_detail.py) | Zero-dependency baseline builders, high-detail hybrid studies, sample section CSV, and 22 pure-Python unit tests |
| **Skill & Guides** | [SKILL.md](SKILL.md), [docs/DETAIL.md](docs/DETAIL.md), [docs/BACKENDS.md](docs/BACKENDS.md), [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md) | Coding-agent skill spec, master production cookbook, optional GPU plugin guide, and third-party license notices |

> **Security note**: Review third-party builder scripts before running them, as Blender executes them with local Python file access.

---

## Testing & CI

Run the full pure-Python test suite locally without Blender (also verified via GitHub Actions on Python 3.11 & 3.12 on every push):

```sh
python3 -m pip install -r requirements.txt
python3 -m py_compile *.py
python3 -m unittest -v test_detail
```

Covers all **22 deterministic tests**: Auto-Rig seam continuity, $C^0$ soft top-K pruning, lower-Z arm floor gates, hanging-accessory bone isolation, Umeyama alignment & HTTP worker, watertight procedural geometry & UV packing, resolution-invariant PBR normals & swatch sealing, Shader DSL round-trip, UV-seam-welded 3D k-NN segmentation hardening, and single/multi-view Silhouette IoU + tactile lookdev QA.

---

## License

Released under the [MIT License](LICENSE). Selected algorithms are adapted from MIT-licensed [Humanoit](https://github.com/azakhary/humanoit) and MIT/Apache-2.0 [VAST AI Research](https://github.com/VAST-AI-Research) projects (`ShaderAgent`, `GeoSAM2`, `SkinTokens`) — see [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).
