# Drawing long curls on a mapped head

Run `pixi run python -m examples.whale .tmp/waves` from the repo root. Add `--base bare.glb` for a mapped head, `--sheet drawing.json` for your own copy of [the strokes](whale.json) and `--prior prior.json --group all` for local quantiles. The example writes an editable draft and a refined GLB, their measurements in `volume.json` and a comparison in `review.png`. Without a base, the example draws the hair alone with one drawing unit E equal to one meter.

## Start with the drawing

- Use front X and profile depth at the same Y. The profile faces left, so increasing Z moves toward the left edge. For this drawing use `X = front_x - 360`, `Y = row - 36`, `Z = 395 - side_x` in pixels. The rear projects to `360 - X`. The face is centered on X. Y grows downward. One E is the distance from the iris line to the chin. The corresponding head-local origin lies one E behind the foremost iris point.
- The `cage` is the ellipsoid under the hair. A sewn `fan` covers the scalp. Trace the nape, sweep on each side and crown before the outside loops. Each `masses` entry gives points as `[X, Y, Z, half width]`, ending at a zero-width tip. Set `pair` for independent mirrored IDs. The roll in degrees can be constant or sampled at each point before the tip. The example converts pixels to scalp coordinates and doubles the half width for the public operation.
- A `section` lists rise divided by width. The optional second value draws an underside using reversed rails. Both surfaces remain individually editable. Keep the same edges on both when moving a closed curl. Each `tone` indexes a swatch containing two sRGB colors, blend amount, fade start, glint position and spread.
- Optional priors are read from `summary[group].stats[key].q` in P10, P25, P50, P75, P90 order. Missing volume targets use the median when present. The median `guide_aspect` seeds the depth of the narrower accents and flyaways. The sheet overrides defaults. Omit a prior to keep the drawn proportions. The example uses one proportional correction, so a requested radius and its readback can differ.

## Refine and measure again

Call `examples.whale.design(base, sheet, stats)` for the two values. In `panels` draw each row as left XYZ followed by right XYZ and give a separate tip. An explicit panel replaces the proposed lock with the same ID. The example uses a new layout because it adds IDs. To refit an existing topology or change a single lock, use the expanded controls directly.

```python
from kata import legacy as kata
from examples.hair import PATH
from examples.hair_volume import Frame, fit, measure

c, _ = kata.load(".tmp/waves/whale.glb")
frame = Frame.on(c)  # use Frame.on(kata.Character()) for the standalone drawing
pinned = kata.hair_edit(c, PATH, {"edits": [{"id": "fringe.cross", "freeze": True}]})
shorter = fit(pinned, PATH, frame, {"lowest": 4.5})
print(measure(shorter, PATH, frame), shorter.receipt["rebuilt"])
```

The readback uses `surface_section` on the actual mesh in bind pose. The radii are median outer hits in the polar sectors given in [hair_volume.py](hair_volume.py). `lowest` is positive down from the eyes. `width-4.0` spans the X extremes four E below them and is absent if there is no cut. Missed sectors have no estimate. A value outside P10–P90 is a drawing hint. Check the silhouette, eye clearance and curl order in several views. The head binding is rigid, so check the chest and shoulders again when changing the body or pose.
