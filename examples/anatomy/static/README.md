# Static whole-body specimen

Run from the repository root with Kata built and the [offline authoring dependencies](../README.md#reproduce) installed. The default specimen needs no reference files.

```sh
python -m examples.anatomy.static.run out/static
python -m examples.anatomy.static.run out/refill --max-cell-mm3 850
```

An optional `--recipe` accepts a JSON object with `base` overrides for `kata.body.compose` and `layers` for `kata.body_surface`. Change the input geometry before meshing. A new base, cuff, or layer can invalidate the cavity layout. Use a fresh directory for each run.

[body.json](body.json) locates separate closed rigid proxies relative to construction section centers in mm. Each profile ends in two radii. Digit entries select two sections, a length fraction and a radius. The neck rim closes the tissue volume and holds the open skin at the head seam. Cavity walls are fixed. The specimen hangs from those supports under gravity with no floor load.

[tissue.json](tissue.json) assigns each tetrahedron one material at rest. The outer band uses regional depth and a minimum one-cell layer. Local ellipsoids select thicker pads. Muscle guides compete by distance in units of guide radius in the remaining interior. Cells share nodes across labels. These regions approximate bulk support and can be disconnected. They do not establish tendon attachments. A finer fill also resamples the regions. The stiffness multiplier, fiber rest stretches and shell prestress are design inputs without subject-specific calibration.

The authored cage sets the unloaded shape. The native solve balances the tissue and the sampled Catmull-Clark skin together. Inspect `equilibrium.json` for per-cell strain, reaction forces and crossing tests. A failed solve stops before export. `summary.json` includes the resultant of support forces and weight. `body.glb` is the evaluated static surface, checked against the solved samples after readback. No motion or skinning validation is implied.

Keep `cage.glb` for edits. Its recipe contains the rest checkpoint, cells, material parameters and loads. To change only a load with the installed package:

```python
import kata
from kata import body

c = kata.load("out/static/cage.glb")[0]
path = body.SKIN
tip = kata.recipe(c, path)["steps"][-1]
params = tip["params"]
params["load"]["gravity"] = [0, 0, 0]
edited = kata.revise(c, path, tip["step"], params)
view, info = kata.subd_evaluate(edited.part(path), params["system"]["skin"]["level"])
```
