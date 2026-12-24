# Choosing how to build each part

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

## Metal, glass and other hard surfaces

- `detail.lathe`, `torus`, `sweep`, `gear`, `chain` and `pin` build watertight parts. `lathe(name, origin, axis, profile_rz, mat)` turns (radius, height) pairs around an axis; list the inside wall too, so that an open pot has thickness.
- Polished metal is smooth. Use `detail.material(name, hex, metal=1, rough=.2 to .35)` and let the reflections do the work. Few real things are that clean, so enlarge the picture and look for marks. Tiles from `surfaces.py`: `hammered` for beaten copper and iron, `aged_metal` for tarnish and scratches, `brushed` for grinding marks; `shader_dsl.py` has more. Put `hammered` and `aged_metal` on with `lay_texture(obj, tile=.08)`, the real size of the texture in metres, and `brushed` with `lathe(..., tile=.03)` for the rings of spun metal. Dents deep enough to change the outline belong in the shape. A tile brings its own roughness and metal, so `rough` and `metal` do nothing beside it.
- Measure every rod, strap and handle in the picture, as a share of the whole: too thin a handle is the commonest fault. Look for how it is fixed on: feet, rivets, a hinge, a clasp with a gap.
- If the plainness check fails on polished metal, glass or glaze, keep the surface smooth and pass `--max-smooth-excess 0.15`.
- A prop that hangs, swings or turns needs its origin at the hook or hinge. Build and check it standing on Z = 0, then move the origin in the delivered copy and say where it is.
