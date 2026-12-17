# One-sided shoulder experiment

For a neutral skeleton, muscle, joint and attachment inventory, see [the atlas import](atlas.md).

For reference fitting, live recipes and CUDA, see the [static study](static/README.md).

This is a quasi-static load test from the torso midline to the left elbow. It uses the quad cage in [cage.json](cage.json), four authored convex solids, a constrained tetrahedral fill and a single open skin. The solids prescribe the motion of the cavity walls. Each cell belongs to one of six muscle regions, the chest pad or the surrounding support. The default A0 regions are spatial proxies. The optional shoulder girdle study takes separately registered bone surfaces and builds muscle paths through the intervening tissue. Only the deltoid changes its active stretch.

## Reproduce

Run from the checkout with the native package installed. Offline construction was tested with SciPy 1.18.1 and MeshPy 2026.1.1 (TetGen). They are optional authoring dependencies. Native GLB replay only needs the installed Kata package. Use separate output directories.

```sh
python -m examples.anatomy.run out/refined refined
python -m examples.anatomy.run out/fine fine
python -m examples.anatomy.audit out/refined out/fine
```

[shoulder.json](shoulder.json) holds geometry, constitutive parameters, boundary motion, the axilla measurement window and solver settings. X points to anatomical left, Y up and Z forward. The origin lies on the midline at shoulder height and depth. Angles run from the downward vertical through horizontal. Start at the standard 50° A-pose, raise to 90° and 170°, return via 90° to 50°, then lower to 12° for a separate compression test. The last probe uses a prescribed clearance between pairs drawn from the same coarse material samples in each case. It measures response to a known load. It does not estimate skin thickness.

The predictor extends boundary displacements harmonically and extrapolates the previous solution. An inverted starting cell triggers a smaller angle step. Every solve uses the original rest part. No pose mesh becomes a new rest shape. Each waypoint saves a standalone GLB with the load, starting state and rest checkpoint.

| Cases | Controlled change |
| --- | --- |
| `shared`, `dense` | Same coarse controls and shared tissue nodes. Increase skin sampling by one level. |
| `dense`, `refined`, `fine` | Same dense samples and bonds. Use the coarse cage, one uniform refinement, then independent triangle vertices. |
| `front`, `rear`, `two` | Release deltoid/pectoralis, latissimus/serratus, then both on the coarse control grid. Compare with `shared`. |
| `local`, `all` | Release all eligible interfaces among the four shoulder regions, then include both upper arm regions. Exterior and pinned nodes stay shared. |
| `guarded` | Refined controls with two selected interface pairs. Only open a vertex if its incident face normals admit a common outward direction. Use oriented clearance penalties. |
| `two_refined`, `two_free` | Repeat the two-patch experiment with refined controls and independent vertices. |
| `tight`, `passive`, `no_gravity`, `no_contact` | Change only the force tolerance, active stretch, gravity or pair constraints relative to `shared`. |
| `wide`, `supported` | Extend the trunk and remesh. On the extended mesh, change which lower nodes are fixed. |

## Registered shoulder study

Keep licensed geometry and all resulting artifacts outside the checkout. The input is a JSON object keyed by the solid names in [shoulder.json](shoulder.json). Each supplied solid needs `points_mm` in the specimen frame, outward `faces` indexing those points from zero, and one `inside_mm` point strictly inside the closed surface. Omitted solids retain their procedural profiles. Use disjoint closed two-manifolds entirely inside the capped skin. The fill must preserve all input facets. Supply the same data for both runs.

```sh
python -m examples.anatomy.run "$OUT/shared" refined --anatomy "$SOLIDS"
python -m examples.anatomy.run "$OUT/slip" guarded --anatomy "$SOLIDS"
python -m examples.anatomy.trace "$OUT/slip"
python -m examples.anatomy.audit "$OUT/slip" "$OUT/shared"
```

[The girdle data](girdle.json) specifies the linked sternoclavicular, acromioclavicular and humeral pivots. The angles are prescribed test loads. They do not measure a subject's motion. Each route specifies two structures, a radius and guide coordinates in mm. The end guides select pinned triangular attachment faces. Dijkstra traversal connects the two owner cells through shared faces, penalizing deviations from the guide and excluding earlier muscles' core cells. Assignment order matters. The remaining cells use distance to the closest guide relative to its radius, competing with pad and support. Each muscle cell takes the tangent of its closest guide segment as the reference fiber. The posterior trunk origin is truncated at the rib wall. The upper arm flexor and extensor terminate at the elbow cut.

`bundles.json` lists the structures, end faces and ordered cell indices in `rest.npz`. The trace checks unique ownership, membership of the end nodes and adjacency after splitting. Connecting successive face centroids gives one segment per convex cell. This construction confines a core to its muscle while the cells stay positive and the domain stays embedded. `trace.json` gives these discrete route lengths. They depend on meshing and differ from fiber stretch.

## Read the result

- `system.json` contains the reference system. `rest.npz` stores construction nodes, shoulder head and origin in mm, unit axis, cell and rigid triangle indices, and skin sample positions `ref` in metres with triangles `faces`.
- `log.json` records each load, iteration count, peak free force in N, last step and energy decrease, per-block volumes, cell determinant range and strict skin crossings. The run stops on a failed solve.
- Each numbered NPZ contains the full state in metres, sampled skin `p`, tissue anchors `base`, signed clearance errors `gaps`, per-cell strain by block name and paired offsets by patch name.
- The audit matches one-to-one rest samples and successive occurrences of each angle. Extra adaptive samples without a matching pose have null distance metrics. Compare cases with equal sampling. It writes `audit.json` in the first directory. Read the measured humerus angle, displacement from the first equilibrium, active pair count, patch offsets, axilla P95 distance, global maximum and triangle pairs. `crossings_with_bones` checks the combined skin and rigid surface. `tissue_crossings` checks every singly incident tetrahedral face, including exposed internal interfaces. These are discrete checks at solved poses.
- For a GLB, load the character, read the last step of `kata.recipe(character, "body.skin")["steps"]` and call `kata.revise(character, "body.skin", step["step"], step["params"])` to solve again. Inspect the result against the saved positions.

## Physical contract

Use `kata.spec("tissue_solve")` for the fields. The operator uses SI units. Supply positively oriented tetrahedra, density in kg/m³, shear and volumetric coefficients in Pa, one nonzero reference fiber per block or per cell in cell order, and a dimensionless active length ratio. Transverse expansion preserves active volume. Pins are prescribed tissue node positions grouped by structure. The solver uses double precision, a compression penalty below the configured determinant, and a positive-determinant line search. The returned mesh stores single-precision control positions.

The skin uses area-weighted springs, area strain and dihedral bending. Its geometric samples follow the Catmull-Clark limit rows, or the identity at level zero. Shared point IDs give a single force and position even across UV splits. Anchor rows map volume nodes to the material surface beneath the skin. Skin and tissue exchange force. A paired interface uses coincident reference triangles with the first normal pointing toward the second side. Compression, separation and tangential coefficients are in N/m³. Pairs retain material correspondence through motion. They permit finite overlap and cannot enforce general sliding contact.

`edit.receipt["equilibrium"]` includes the full next starting state ordered by volume nodes then unique cage controls, sample and anchor positions, mass, force progress and per-block volumes. The strain columns are determinant, physical fiber length ratio and Frobenius norm of elastic C minus identity. Each patch returns signed normal gap and tangential distance per triangle corner. Negative contact gaps mean the specified clearance has been violated.

### Contact and geometric validity

An optional positive `patch.clearance_m` sweeps each released corner of a paired face to the opposite side. The resulting tetrahedra use a consistent diagonal at shared edges. Each signed height is six times swept volume divided by twice the reference face area. It is a volume measure in metres, independent of the current closest-point distance. A one-sided quartic compression energy acts below the requested clearance. The moving pair still supplies tangential traction and a normal tether with the separation coefficient. This penalty starts at coincident positions and has no continuous nonpenetration guarantee.

Check both `progress.converged` and `geometry.valid`. The latter requires positive `heights_m` in `wedges` order and no detected strict crossings. `tissue_crossings` reports pairs of node triples on singly incident faces. `skin_crossings` uses geometric sample indices. `rigid_crossings` maps structure names to pairs of skin sample and pinned node triples for the supplied `rigid_faces`. This last check is diagnostic and supplies no force. The example supplies all four solids. Coincidence, complete containment and crossings between samples or poses require separate investigation. Invalid geometry returns a warning and remains available in the log for comparison.

## Decision and limits

Use `refined` for the A0 specimen. First calibrate numerical resolution by tightening the force tolerance, varying the skin sample count and comparing against `fine`. Check the full displacement distribution separately from the compression window, including the return to rest. Require successful force convergence, positive cell orientation and no strict skin, rigid or tissue boundary crossings. Recheck with a wider torso before drawing conclusions about boundary independence. Treat the independent shell as a discretization comparison. It supplies no anatomical ground truth.

In this configuration the refined cage reduced axilla P95 against the independent shell from 0.517 to 0.152 mm at 170° and from 1.375 to 0.610 mm at 12°. The largest discrepancy at 170° was still 6.72 mm near the upper shoulder. The original split variants produced internal crossings. Use `guarded` to test localized sliding against shared nodes. Keep the shared model as the control pending independent motion evidence. The wide cut also produced tissue boundary crossings under compression. These failure cases are included for regression work. No continuous collision guarantee or calibrated biological material law is implied.
