# Building a detailed master from a new reference

Start in the repository directory. These examples use Blender 5.3.1 and a separate Python 3 environment with NumPy and Pillow. Blender includes its own NumPy. Review Python files before execution. Use fresh output paths. Allow several GB of free disk space for master builds.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy pillow
python -m unittest test_detail
~~~

## Measure the part

For each visible part record the source view, real or assumed scale, dimensions, material, landmark positions, repeating feature count, thickness, contact, hidden areas and proposed close-up. Keep fixed landmarks separate from artistic guesses. Use the same lens, pose, crop and scale when comparing renders.

For example, a sleeve with 32 stitches around a 90 mm diameter has a pitch near 8.84 mm. Use circumference divided by count. The diameter here belongs to the support surface. Account for the raised loops when fitting the outer silhouette.

1. Rectify the front and side views. Align their baselines. For each height, measure left and right X from the front and front and back Y from the side. Blender uses Z up and negative Y forward here. If a 200 mm span covers 800 pixels, each pixel measures 0.00025 m in that plane.
2. Copy [sleeve.csv](sleeve.csv) and replace the rows with those measurements in metres. Use increasing heights. Add rows at changes of curvature. Each row is a single ellipse that can shift off center. Keep separate outlines for branches, limbs, handles and cavities. This builder produces an open surface. Add rims, caps or lining as needed.
3. Run a small texture trial. Replace the CSV, hexadecimal tint and pitch with your own. Switch from knit to smooth for an undecorated skin. For a finished textile rerun with a new tile directory and size 8192.

~~~sh
python surfaces.py tiles/sample wool --size 1024
blender -b --factory-startup --python-exit-code 1 -P studio.py -- sections.py out/sleeve sleeve.csv tiles/sample knit a52b24 .009
~~~

## Handle other shapes

Write a new builder that exports build() and imports the helpers as shown in [studies.py](studies.py). Retain the original dimensions and articulation. For a complex model use subdivision, sculpting, booleans or retopology in Blender where needed.

- **Arbitrary patches.** Define fn(u,v) returning XYZ arrays with the same leading dimensions as u and v. Use surface(name, fn, mat, nu, nv, repeat) for a UV grid. Check normals with the right-hand rule from u to v. Increase sampling until the silhouette stabilizes at the target zoom. Use measured(path) from sections.py as one possible function.
- **Cables, piping, trim, hair and seams.** Use sweep(path, radius, sides) to get points, triangles and UVs. Pass them to mesh(name, points, faces, mat). Supply a radius per point for taper. For a closed path repeat its first point and set closed=True. Cap open ends separately. Use combine(name, patches, mat) for repeated paths sharing a material.
- **Woven detail.** Use knit(name, fn, mat, rows, pitch, radius) on a smooth surface periodic in u. Start around 0.26 pitch for the yarn radius. Adjust to the observed spacing. It models a loop pattern, not a simulation of every knitting technique. Use fibers(obj, mat, count, length, width, seed) on selected meshes with applied scale. Split the count by visible area, exclude eyes and hardware, and check roots and tips against adjacent parts. Each ribbon has five triangles.
- **Metal, glaze, stone, leather and wood.** Generate a tile with surfaces.py using brushed, ceramic, stone, leather or wood. Give detail.material a six-digit tint and the tile folder. Align UVs to grain. Use separate layers for bare metal and paint. Extend field() for a new surface, or substitute your own color.jpg, normal.png and orm.png. These procedural tiles are starting points. Use reference-specific scans, paint or bakes for unique markings. The occlusion channel describes local relief only.
- **Close-ups.** Return a dictionary from build(), for example dict(focus=(0,-.04,.02), width=.035, direction=(1,-2,1), maps=8192, fibers=0). The focus is world XYZ, width is the macro frame width in metres and direction points from the target toward the camera. Set maps to the required color resolution for the standard tile set and fibers to the expected ribbon count. Omit irrelevant keys.

## Reproduce the benchmark tests

Run a proof first. Replace 8192 with 1024 and master with proof in a fresh folder for faster iteration. The proof bird uses 5,000 ribbons and fewer loop segments.

~~~sh
python surfaces.py tiles/wool wool --size 8192
blender -b --factory-startup --python-exit-code 1 -P studio.py -- studies.py out/bird bird tiles/wool master
python surfaces.py tiles/brass brushed --size 8192
blender -b --factory-startup --python-exit-code 1 -P studio.py -- studies.py out/dial dial tiles/brass master
~~~

The penguin reuses the proportions of the smooth example. It adds separate stitch courses, surface fibers and glossy eyes. The dial uses crossed machined ridges, individual inlays, beveled rims and brushed brass. Both produce master.blend, model.glb, report.json, four views and macro.png.

| Blender 5.3.1 check | Penguin | Dial |
| --- | ---: | ---: |
| Reopened triangles | 4,997,408 | 1,091,256 |
| Ribbon triangles | 550,000 | 0 |
| Color | 8192² | 8192² |
| Normal and ORM | 4096² each | 4096² each |
| Largest bound change | 0 m | 0 m |

## Review before delivery

Read report.json. The studio checks round-trip geometry, material names and, for materials made with detail.material, tint and map connections. Inspect texture_indices in color, normal, metallic-roughness and occlusion order. Repeated last indices indicate the packed map. A global map-size check cannot certify individual UV density.

For a matched view, prepare two binary masks on identical canvases with white foreground and black background. Choose the overlap target before inspection according to viewpoint uncertainty. Here 0.95 is an example.

~~~sh
python compare_masks.py reference-mask.png render-mask.png difference.png --minimum 0.95
~~~

The overlay marks missing areas in orange and excess in cyan. Gray shows overlap. The command fails below the specified intersection-over-union score. Check interior landmarks, small features, highlights and hidden surfaces separately. Inspect the hero view and macro under a second light direction. Record visible discrepancies and which views were inferred. A successful export or high overlap alone cannot establish artistic fidelity.
