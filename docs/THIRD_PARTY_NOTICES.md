# Third-Party Notices

This repository includes original Python/NumPy adaptations of selected MIT-licensed algorithms and workflow patterns from **Humanoit** ([github.com/azakhary/humanoit](https://github.com/azakhary/humanoit)):

- `multiview_qa.py`, `cutout.py` — dual-margin adaptive backdrop follower, connected-component silhouette filtering, contact-shadow trimming, crown-to-baseline registered framing, and signed height-slice proportion diagnostics adapted from `src/wizard/silhouette.js`, `src/wizard/body-outline.js`, and `src/wizard/comparison.js`.
- `detail.py` — parametric ribbon bow geometry (`bow`), true 3-layer folded knife-pleat profile (`pleated_surface`), constant-arc-length gather/pleat solver (`gather_profile`), and separating-axis multi-chart UV shelf packer (`pack_uv_atlas`) adapted from `src/clothing/fitted-bow.js`, `src/clothing/pattern-pleats.js`, `src/clothing/pattern-gathers.js`, and `src/clothing/knit-atlas.js`.
- `pack_swatch.py` — periodic repeat period search, cosine overlap feathering, and height-anchored normal alignment adapted from `skills/humanoit-clothing/scripts/pack-swatch.mjs`.
- `studio.py`, `SKILL.md`, and `DETAIL.md` — grazing-light macro sweep (`--light-sweep`) and photographic material review checklist adapted from `skills/humanoit-clothing/references/materials.md` and `skills/humanoit-fitting/SKILL.md`.

All adapted components remain under the MIT License:

```text
MIT License

Copyright (c) 2026 Avetis Zakharyan and Humanoit contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

This repository also includes original CPU-friendly Python/NumPy/Blender adaptations of selected algorithms from **VAST AI Research** ([github.com/VAST-AI-Research](https://github.com/VAST-AI-Research)):

- `shader_dsl.py` — declarative Blender shader-node DSL grammar, catastrophic-backtracking-safe comment scanner, pre-Blender DAG validator, and `to_bpy` compiler adapted from MIT-licensed source code in **ShaderAgent** ([github.com/VAST-AI-Research/ShaderAgent](https://github.com/VAST-AI-Research/ShaderAgent), Copyright (c) 2026 ShaderAgent authors). No third-party CC BY-NC-SA `.blend` preview files are included; preview swatches are constructed procedurally in Python.
- `segment_parts.py` — multi-view perspective depth visibility back-projection, connected-component island pruning, and adjacency/k-NN occluded-face label completion adapted from Apache-2.0-licensed **GeoSAM2** ([github.com/VAST-AI-Research/GeoSAM2](https://github.com/VAST-AI-Research/GeoSAM2), Copyright (c) 2026 VAST AI Research).
- `rig_utils.py` — Umeyama & PCA 3D similarity transform alignment, skin-weight normalization, Blender armature/vertex-group binding helpers, and persistent Blender worker server architecture adapted from MIT-licensed **SkinTokens** ([github.com/VAST-AI-Research/SkinTokens](https://github.com/VAST-AI-Research/SkinTokens), Copyright (c) 2026 VAST AI Research).
