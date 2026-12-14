# From solved poses to a runtime skin

For anatomy inputs see the [solve handoff](handoff.md). Use an unposed character with inverse binds and one mesh layout shared by all solved poses. Keep all positions in model space in metres. Save the bind sample as the part's rest positions. A sample pairs a Kata pose with the final positions after skinning, in vertex order. Give each sample a unique pose name. Hold out entire controls or motion planes before fitting.

Use a hardware Vulkan adapter for glide, sampled weight fitting, corrective displacements, morph blending, skinning and geometric measurements. These kernels run in float32. The receipts for fitting and correctives and the skin report identify the adapter in `gpu`. Inspect the shape of the result on held-out poses. Near ties between joint subsets can yield different weights on different devices.

## Coupled joints

[raise.json](raise.json) is an example left shoulder control. The character needs the chain `clavicle.L` → `scapula.L` → `upper_arm.L`, pivoted at the sternoclavicular joint, acromioclavicular joint and humeral head respectively. The standard lists the scapula as a girdle joint. Insert it in the chain for independent scapular rotation. The compact hierarchy can keep the upper arm directly under the clavicle. Refit its coupling and weights for that hierarchy.

```python
import json
from pathlib import Path
import kata

controls = json.loads(Path("examples/rig/raise.json").read_text())
c = c.with_relations({**c.relations, "couplings": controls})
turns = kata.rig_pose(c, {"raise.L": (85, 30)})
xyz = kata.evaluate(kata.pose(c, turns))["body.skin"]
```

The coordinates are arm elevation from down and plane towards the front, in degrees. Bind is 50° abduction. The first two links use group mean raising curves read from figures 5A and 5C of [Ludewig et al. (2009)](https://doi.org/10.2106/JBJS.G.01483). The three planes are nominal experimental conditions. Manual graph readings have roughly one degree precision. The last link prescribes the requested arm direction with a minimal swing from down. This leaves axial rotation and scapula contact for separate calibration. The data do not describe lowering or elevation beyond 120°.

Each link stores three axes in the model's rest frame and unwrapped angle triples on a rectangular grid, first coordinate varying fastest. Use one knot on a constant axis. Angles interpolate bilinearly. The ordered rotation product at the query times the inverse bind product gives the required total turn. The chain removes the parent's inherited turn before producing a local contribution. Pose a fresh copy of the same bind character for each sample.

## Following a support surface

Add `glide` to a coupling to let its first two links adjust while later links retain their requested total rotations. Supply a fixed support mesh with triangle `indices` and `positions`, and a list of `markers` attached to the second link. Both positions and markers are in bind model space in metres. For a shoulder, use the thorax and landmarks on the medial edge of the scapula.

Choose one or both terms. Each runs for `iterations` steps on the GPU. Both adjust rotations only, so pivots stay connected.

- `prior_m` tracks each marker's bind clearance by Gauss–Newton fitting, with an angular penalty scaled by `prior_m` squared. This positive scale is in metres per radian. Increasing it favors the motion measurements. Recalibrate it when changing marker count or model scale. Used alone, this term measures unsigned distances and needs markers off the surface.
- `minimum_gap_m` blends normal corrections across violating markers after any tracking pass, weighting each by penetration depth and rotational mobility. Use a consistently outward-wound surface and markers on or outside it at bind. The closest face gives the sign. Each marker keeps a lower bound of the smaller of its bind clearance and the requested nonnegative gap. Omit `prior_m` for frictionless contact with free separation. For a shoulder sample the entire costal side of the blade.

Check remaining clearances and triangle crossings separately. Projection only sees the supplied markers, can run out of iterations and uses local winding, which can give ambiguous signs near sharp edges and open boundaries.

## Skinning and editing

A driver in `c.relations["drivers"]` maps a destination joint to `{"source": "upper_arm.L", "weight": 0.5}`. It scales the shortest local rotation relative to rest. Negative factors counter-rotate and factors above one amplify the turn. Native poses list these in `extrapolated_drivers`. VRM node constraints require factors in [0,1]. Add `"roll": "X"` to keep only twist around the destination's local X axis. Align the helper's bind axis with its shaft. Define drivers before fitting. Pose resolves dependencies and rejects cycles and direct turns of driven joints.

```python
path = "body.skin"
fit = kata.skin_fit(c, path, samples, candidates, prior_m)
stats = kata.skin_report(fit, path, predicted, solved, region="shoulder")
paint = kata.skin_paint(fit, path, [{"point": point_id, "weights": joint_weights}])
baked = kata.skin_correctives(paint, path, samples)
```

Choose a short candidate list for each joint. The solver minimizes stacked squared positional error plus squared `prior_m` times squared distance to existing weights. It searches all supports up to four joints and enforces nonnegative unit sums. Cost grows with the number of subsets. For a partial fit, initialize weights first and pass `region`. Seam copies share the fitted row. Inspect `fit.receipt["errors_m"]` by sample and vertex. Sparse paint replaces whole rows by stable point ID. Revising a fit replays paint and recomputes downstream corrective targets. Dense sample replay checks point ID order.

### Measuring four-slot compression

Use matching `(vertex count, influence count)` arrays in `Part` and `Part.replace`. The joint column is uint16 and the weight column float32. Pad shorter rows with zeros. Painting can widen the arrays. The native GLB stores each group of four slots in a numbered pair of skin attributes and records the original width when the last group needs padding. Check whether the target player uses every set.

For a player that consumes one set, measure the cost with representative poses before exporting. A wider prior for the four-slot solver `skin_fit` also needs this explicit step.

```python
packed = kata.skin_compress(c, path, poses)
for frame in packed.receipt["pose_errors"]:
    print(frame["name"], frame["p95_m"], frame["max_m"], frame["worst_point_id"])
packed.value.save("runtime.glb")
```

The input stays intact. For each vertex, repeated joints are combined, the largest `limit` weights are retained (default four, ties favor lower joint indices), and the survivors are normalized. Zero rows stay zero. Read `mass` and `dropped` alongside `point_ids` in the receipt for original and discarded mass before normalization. Each frame has `errors_m` in the same order. Both skins see the same posed skeleton and morphs. These distances isolate compression from the error against a tissue solve. Use `revise` on the recorded step to change poses or limit.

### Refitting a runtime skin over many poses

Set `refit` to fit the compressed rows to motion of the full source skin. Supply a local list of joint names and joint-only training poses. The initial ranked rows provide the weight prior. The optional `strain` fields are the same as for `skin_fit`.

```python
refit = {"poses": training, "joints": candidates, "prior_m": prior_m, "strain": strain}
packed = kata.skin_compress(c, path, held_out, refit=refit)
for key in ("ranked_pose_errors", "pose_errors"):
    print(key, [row["p95_m"] for row in packed.receipt[key]])
```

`dropped` sums the original mass on joints absent from the final positive support. It can increase when pose error decreases. A refit needs a nonzero skin on every point. Revising a prior step regenerates the training targets from the current source. Set `refit` to `None` to recover the ranking comparison alone.

### Reducing folds in a weight-only rig

Independent point fits can introduce abrupt changes in error across short edges. To penalize those changes, pass a `strain` mapping to `skin_fit`. Keep the target poses and candidates unchanged when comparing the two fits.

| Parameter | Meaning |
| --- | --- |
| `length_m` | Initial length in metres multiplying the surface gradient of positional error. Larger values trade position accuracy for closer local deformation. |
| `ceiling_m` | Maximum length after adaptation, at least `length_m`. |
| `target` | Positive dimensionless target for the Frobenius norm of that gradient. |
| `ratio` | Positive lower and upper bounds spanning one for changes to the squared length. |
| `passes` | List of positive sweep counts. Each entry defines a batch with fixed penalties. |
| `settle_m` | Optional positive movement threshold in metres. Stop at a batch boundary when every pose has an RMS surface displacement at or below that value. Omit to use all batches. |
| `seed` | Optional subset of candidate joint names used for the initial point fit. Every sweep searches the full candidate list. |
| `bending` | Optional object with a positive `length_m` per radian of fold error and nonnegative `normal_weight` for extra positional cost along the solved normal. |

For each solved triangle and sample the fit measures the residual gradient in the triangle's own metric. Degenerate targets are errors. Between batches the squared length is multiplied by the measured norm divided by `target`, subject to `ratio` and length bounds. Each sweep updates independent groups of material points with the current errors of their neighbors. Seam copies move together. Vertices outside a selected region keep their input weights and supply boundary errors. Each sweep repeats the sparse support search. The result can depend on sweep order. Check folds, crossings, normal angles and held-out point errors before accepting a fit.

Choose `settle_m` from the model-space size of a pixel at the intended close-up. The first batch starts at the point fit. The receipt records completed `sweeps` and the last batch’s `movement_m` as the largest per-pose RMS over selected material points and the largest individual displacement. Inspect local folds even when RMS is small. The `gradient` column of `skin_report` gives the per-face norm used for adaptation.

Use `bending` when neighboring points pick different joints and the resulting creases are absent from the solved surface. Each interior edge contributes the squared first-order change in its signed dihedral angle about that sample. This preserves folds already present in the target. The fit groups independent updates using both face and hinge neighbors. A common `seed` can help adjacent points start on similar influences.

A fit sample can include `importance`, one positive value per vertex in mesh order, identical across seam copies. It scales the squared position and normal-displacement terms together. For example, emphasize the two sides of a narrow contact gap in the poses where it closes. This soft penalty gives no collision guarantee. Omit `importance` when passing samples to `skin_correctives`.

Read `skin_report(...)["bends"]` after export. It pairs opposite uses of a material edge inside the requested region. Each entry has two point IDs, two face indices, a signed reference angle and the exact signed change wrapped at 180 degrees. Open, inconsistently wound and non-manifold edges are skipped. Degenerate measurements are null. Use `p95_abs_deg` for an overview and trace individual `delta_deg` values by `edge_point_ids` across poses to find persistent creases.

### Correctives

Correctives pull residuals through the inverse linear part of each blended skin matrix. Use a per-vertex mask to localize the correction. To drive them, add `shapes` to the coupling, one entry per surface with `part`, `grid` and `keys`. Each key names a morph created from the corresponding pose name. Use JSON null for zero correction, including bind. Shape and joint grids may have different knots. Save the updated relations on the baked character. On held-out samples measure vertex errors, normal angles, principal stretches and triangle crossings after loading the saved file.

## Delivery

- Native `Character.save` retains the rig rules and recipe in GLB extras. Kata evaluates the controls. Plain glTF consumers need their own driver.
- VRM 1.0 exports joint rotation and roll drivers as [node constraints](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_node_constraint-1.0/README.md). Fit with the target bind pose and hierarchy. The host supplies the input bone rotations. Read the export manifest for dropped controls.
- For a custom host, map each corrective to a separate VRM custom expression with a unit morph bind. Preserve the coupling as host data. Apply the interpolated expression weights on every update, clearing unused weights. A player that only supplies joint motion gets the helper-only result. Measure the two paths separately.
