# Reference to 3D

Turn a photo, a sketch, a turnaround or a written brief into an editable Blender model with a coding agent. The agent chooses a construction method for each part, builds the asset, then checks the exported model against the reference.

| [Pocket radio](#run-the-examples) | [Fluted vase](#run-the-examples) | [Penguin figurine](#run-the-examples) |
|:---:|:---:|:---:|
| ![Teal radio with brass controls and individual grille slats](radio.png) | ![Terracotta vase with curved flutes and an open lip](vessel.png) | ![Navy and cream penguin with separate wings and feet](bird.png) |
| Bevels and repeated parts | Revolved profile and relief | Layered organic forms |
| 38,976 triangles | 88,064 triangles | 69,888 triangles |

These are Cycles renders of the three GLBs after reimport. Each example is built locally from [Python geometry](examples.py). No model downloads, paid services or API keys are needed to run them.

## Red Scarf

| Original reference | Final 3D model |
|:---:|:---:|
| <img src="red-scarf-reference.png" width="380" alt="Front view from the original eight-view artwork"> | <img src="red-scarf-model.png" width="380" alt="Matching front render of the finished crochet figure"> |

[See all eight original views](red-scarf-sheet.png) · [Watch the 360° turntable (MP4, 4 seconds)](https://github.com/oabdelmaksoud/reference-to-3d/raw/refs/heads/main/red-scarf-360.mp4)

Follow the scarf as the model turns. Two wraps cross beneath the chin and split into fringed tails at the back. The model uses thicker stitches than the artwork, especially around the cheeks and collar.

| Close-ups | 360° view |
|:---:|:---:|
| <img src="red-scarf-details.jpg" width="560" alt="Four close-ups showing the stitched smile, yarn curls, sweater loops and scarf fringe"> | <img src="red-scarf-spin.gif" width="240" alt="Looping turntable of the finished Red Scarf model"> |

[Inspect the close-ups at full size](red-scarf-details.jpg)

The static art master has **2,480,390 triangles**, including **110,000 tapered fiber ribbons**. An 8K yarn color map and 4K normal and surface maps carry the finer detail. The modular version separates the figure into 16 editable parts, so the curls, scarf and sweater can change independently.

Red Scarf inspired this workflow. It was built with a custom procedural script. The gallery shares the artwork and renders only. The three examples above are the builds you can reproduce with this repository.

## Build at close-up detail

Follow the [high-detail guide](DETAIL.md) to measure your own reference and build a custom master. The included [studies](studies.py) turn the smooth penguin into a knitted figure with 110,000 tapered fibers and build a brass dial with modeled grip ridges. Both were exported and reopened with 8K color and 4K normal and ORM maps.

For your own subject, start with [measured sections](sections.py) or write a custom Blender builder using [surface and geometry tools](detail.py). The agent interprets the reference. The tools build geometry, generate material maps and check the result. The original Red Scarf character builder remains separate.

> Use $reference-to-3d in high-detail mode on my attached reference. Measure the silhouette and repeating details, build a proof, then create an editable master. Show matched views, material close-ups, any inferred areas and the GLB inspection report.

## Start with your own object

Clone the repository into a new folder and open it in your coding agent. For a project that discovers skills under `.agents/skills`, run this from the project root.

~~~sh
git clone https://github.com/oabdelmaksoud/reference-to-3d.git .agents/skills/reference-to-3d
~~~

You can also clone anywhere and point your agent directly to [SKILL.md](SKILL.md). Give it access to Blender and attach your references. Include one real dimension if scale matters, the intended use and anything that must stay editable.

> Use $reference-to-3d with the attached front and side photos of my desk lamp. The base is 18 cm across. Preserve the asymmetric shade, brass hinge and fabric cord. Keep the shade pivot editable. Deliver a Blender master, GLB, matching camera views and a report of anything you had to infer.

**How it works** — The agent interprets the images and writes a subject-specific builder or works directly in Blender. [studio.py](studio.py) handles export, inspection and rendering. It accepts a Python builder or GLB. It cannot interpret a photograph on its own. A single view can leave depth, scale and hidden details uncertain.

## Run the examples

Tested with Blender 5.3.1. Use a terminal in this repository with `blender` on your PATH. On macOS you can substitute `/Applications/Blender.app/Contents/MacOS/Blender` for `blender`. Choose a fresh destination for each run.

~~~sh
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/radio radio
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/vase vessel
blender -b --factory-startup --python-exit-code 1 -P studio.py -- examples.py out/penguin bird
~~~

Open `out/radio/master.blend` to edit the radio. To see a change propagate through the pipeline, copy examples.py, replace the enamel color `126866` with `982f35` and run the copy with a new destination.

| Generated file | What to inspect |
| --- | --- |
| master.blend | Editable parts and modifiers before studio lights are added |
| model.glb | Portable geometry and materials |
| hero.png, front.png, side.png, back.png | Reopened asset under consistent lighting |
| report.json | Mesh and material names, triangle totals and world bounds in Blender coordinates |

To render an existing static GLB without rebuilding it, run the following. This mode produces the report and images only. Both measurements describe the same import.

~~~sh
blender -b --factory-startup --python-exit-code 1 -P studio.py -- out/radio/model.glb out/review
~~~

## Beyond the examples

| Brief | What to model first | What to verify |
| --- | --- | --- |
| Restore a vintage car from side and rear photos | Axle centers, wheelbase, roof profile | Wheel clearance and continuous panel reflections |
| Build a woven backpack from a sketch | Filled volume, seam lines and strap paths | Buckle openings, stitching scale and fabric tension |
| Recreate a stone archway for a game | Span, depth and spring line | Walkable opening and matching collision |
| Make a stylized tree from a paragraph | Trunk taper, branch hierarchy and canopy masses | Silhouette from below and believable attachments |
| Model a crochet character from eight views | Proportions, facial landmarks and garment layers | Stitch direction, fiber density and foot contact |

For a new procedural asset, ask the agent to write a Python file defining `build()` in an empty scene. Use metres, Z up and front toward negative Y. Create named meshes and use Principled BSDF nodes for materials. Extra command arguments are passed to the function as strings. Review builders before running them because they execute Python with local file access.

~~~sh
blender -b --factory-startup --python-exit-code 1 -P studio.py -- lamp.py out/lamp-v01
~~~

Here `lamp.py` is your new builder. The three example functions are starting points. Any mesh design can use the same handoff.

## Know what passed

Builder mode stops if mesh or material names change, the total triangle count changes or a world bound shifts by more than 0.1 mm at metre scale. Read report.json for differences. Check the rendered colors, silhouette, contact and fine detail yourself. Matching geometry statistics cannot prove a visual match.

The helper is designed for static meshes. Realize instances and convert curves on an export copy. Use separate checks for skinning, animation, print tolerances, engine performance and specialized shaders. The examples demonstrate construction and export, with no claim of automatic reconstruction accuracy.
