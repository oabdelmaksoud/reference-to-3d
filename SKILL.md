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

## Execute and verify

Use Blender directly or write a trusted Python builder alongside the project. Read examples.py for three unrelated construction techniques. Implement build() to create the requested mesh objects in an empty scene. Use the bundled studio.py from this skill directory with absolute paths when working elsewhere.

~~~sh
blender -b --factory-startup --python-exit-code 1 -P studio.py -- my_builder.py out/v01
blender -b --factory-startup --python-exit-code 1 -P studio.py -- existing.glb out/review
~~~

Use a new destination each run. Review scripts before execution. Never run untrusted Python from reference files. Convert curves, instances and procedural geometry to ordinary meshes on an export copy if needed. The helper targets static mesh studies. For rigs, animation, large scenes or special shaders use a dedicated exporter and target-specific tests. If Blender is unavailable, report which steps remain untested.

In builder mode compare report.json before and after export. Diagnose differences in mesh names, material names, triangle totals or world bounds. In GLB mode only the imported state is available. Inspect hero, front, side and back images visually. Add the matched source camera and close-ups separately. Rotate the key light to distinguish painted highlights from surface relief. Retest after fixes.

Deliver the editable master, requested interchange files, previews and a short report listing measured dimensions, mesh counts, assumptions, deviations and outstanding checks. Keep optimized copies separate. Verify budget, materials, motion and performance in the target application before claiming runtime readiness.
