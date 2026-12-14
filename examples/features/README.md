# Feature recipes

[ink.json](ink.json) is a synthetic example with two lid strips, a brow expression, rest shape edits and two painted parts. Run this from the repo root with the project Python. Swap in an annotated character or a compatible `param_generate` result to work on another face.

```python
import json
from pathlib import Path
import kata
from tests.synthetic import face

base = face()
recipe = json.loads(Path("examples/features/ink.json").read_text())
styled, receipt = kata.feature_recipe(base, recipe)
print(receipt.measures["face.eye.L.opening"])
print(receipt["ranges"]["items"]["face.eye.L.tilt"])

# Change a single pupil parameter on the result, even after native GLB reload.
iris = styled.part("eye.iris").recipe["params"]["paint"]
iris["irises"][0]["power"] = 1
diamond = kata.feature_recipe(styled, {"paint": {"eye.iris": iris}})
print(diamond.receipt.diff)
```

The CLI takes the same JSON. Supply `--guide=guide.json` to use custom bands.

```sh
kata feature recipe annotated.glb styled.glb --recipe=examples/features/ink.json
```

## How to edit

All sections are optional. To compare variants change one number, run the full recipe on the **same input** and render with a fixed camera. Shape deltas accumulate if you apply them to a previously styled character. To touch only one part, pass only that path and section with its complete replacement value.

| Section in execution order | What to change |
| --- | --- |
| `controls`, `field` | Use `deform_controls()` for names and units. A `deform` field can move individual corners or add depth. |
| `sculpts[path]` | Give `iterations` and a `target` in the format of a single `expression_bind` control. Shape a lid with curve offsets or scale a brow region. The solver runs on the input mesh. Its rest displacements join the controls and field in one guarded `deform`. |
| `expressions[path]` | Pass an `expression_bind` profile with controls and mixes. |
| `layers[path]` | Pass a `layer_bind` definition. Bind an existing surface or give rows to grow strips. Drivers are built first. Taper a strip with per-mark offsets or add a pose response. |
| `materials[path]` | Give a full material, e.g. a linear base color for a lash strip. |
| `paint[path]` | Supply `size` in pixels and a `base` RGBA fill. Draw `irises` then `strokes` in list order. Colors are sRGB bytes with optional alpha as shown in the JSON. |

### Marks and pigment

- A stroke has a descriptive `name`, `curves` of landmark names or chain prefixes, RGBA `color` and `points` of `[t, dy, radius]`. On a chain, X runs from the first mark at 0 to the last at 1. Values past the endpoints can form a wing. Y follows the marks, or their straight chord with `chord: true`. On a single mark, `t` is an X offset in meters. Use meters for `dy` and radius. One point gives a dot. `feather` is a fraction of the radius, from a sharp line at 0 to a soft wash at 1.
- Each iris names one or more mesh `regions`. Use separate entries for asymmetry. `offset` moves the center in XY meters. `radius` scales the region's XY half extents. `rim_width`, `pupil` radii and glint positions and radii are relative to the iris radii, with positive Y up. `power` controls the pupil outline (1 diamond, 2 ellipse). `rays` controls the radial fiber count.
- Paint projects rest XY to new UVs and replaces the base texture. Use front-facing parts since overlapping XY shares pigment. The current material still tints the texture unless replaced. Choose a suitable alpha mode for transparent pixels. Existing users of shared materials and images keep their appearance.

### Readback

`receipt.measures` pairs old and new measurements. `receipt["steps"]` carries the individual edit reports including the solver residual in meters and the applied deformation factor. Pass a `range_guide` profile as `guide=` for preferred intervals on the final geometry. `outside` is advisory. Mesh measurements cannot describe painted edges. Check the rendered face at rest, turned and blinking. Use `face_measure`, `layer_check` and `expression_check` for closure, intersections and motion.
