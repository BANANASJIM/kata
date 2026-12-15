# Static tissue from cross sections

Measure a star-shaped limb span using a reference skin and separate closed solids. Each source supplies its own axis, transverse direction and part names. Use corresponding start and end landmarks, in meters. The two section planes stay open on the skin. Crop away joints, clothing, gaps and branches before fitting. See [the standalone test](../../../tests/test_tissue_section.py) for complete synthetic inputs.

```python
import kata

fit = kata.tissue_fit(observations, target_path, sampling)
profile = fit["profile"]
cage = kata.tissue_mesh(kata.Character(), path, profile, settings)
solved = kata.tissue_solve(cage, path, {"from_mesh": True}, {"gravity": gravity})
equilibrium = solved.receipt["equilibrium"]
```

Each ring stores a transverse center, filtered core radii and a radial fat allowance. The prescribed fat thickness consumes part of the measured radius. Editing thickness later moves the outer boundary. Check the signed radial residuals, rays with multiple hits and sectors with no source. For faceted targets the optional `fair` request runs the same regularizer as `subd_fair` on the fitted control rings and moves each fully mobile ring center by its mean transverse shift and keeps the radial component of the remaining moves. Number controls in station order, then angular order. Protect the cut rims by omitting them from the selection. Compare curvature and distance separately.

The interior at each interval midpoint uses paired solid crossings, normalized to the outermost observed tissue in each sector. A material occupies a cell when it covers the radial midpoint. Rigid material takes priority over soft material. Within each class the first span wins, in source order then lexical part order. Gaps use the support material. The outer fat layer has one cell through its thickness. Keep the profile fixed when comparing radial resolutions. Inspect `missing`, component connectivity and volumes before using the interior. Axial fibers and bonded cells approximate bulk response. One reference pose cannot determine material stiffness, internal geometry or fat thickness uniquely.

`from_mesh` rebuilds the volume and pins from the preceding generator on replay. Preserve the solved cage GLB to revise either step. For an explicit snapshot pass `cage.receipt["system"]` and include `cage.receipt["pins"]` in the load. Such a snapshot stays fixed when the upstream profile changes. Shared rigid nodes appear once in the pins and list all owners in `shared_rigid`. Resolve them before driving structures independently. Scope skin IDs by specimen, part and subdivision level. Node indices address one discretization.

## GPU equilibrium

Bulk atlas registration and equilibrium run on an NVIDIA GPU. Ray, visibility and nearest-surface queries use the [bundled cuBQL headers](../../../crates/kata-anatomy/vendor/README.md) to index triangles. Cargo embeds a native worker when nvcc is on PATH. It runs from a temporary executable and requires the CUDA runtime and cuBLAS on the target system. Use a writable, executable TMPDIR. For an external worker, compile the same revision at the repository root and set the override below.

```sh
nvcc -O3 -arch=native --extended-lambda -std=c++17 -Icrates/kata-anatomy/vendor crates/kata-anatomy/src/cuda/worker.cu -lcublas -o .cache/tissue-cuda
export KATA_TISSUE_CUDA="$PWD/.cache/tissue-cuda"
```

The worker solves the volumes, sampled shell, explicit sliding patches and skin contacts. Inspect `equilibrium.cuda` for the device, interface and contact counts and solver time. The returned state includes reactions. Geometry audits run on the host. Use `equilibrium.pin_spans` to find edges and locked cells spanning multiple pin groups before applying relative motion.

Set `system["solver"]["shape_stop"]` to a dictionary with `steps` and `tolerance_m` for a visual stopping criterion. The maximum sampled skin displacement from the start of a complete window must stay within the tolerance throughout that window. Use windows long enough to include the initial response. Check `progress.shape_stable`, `progress.window_m`, `progress.residual_n` and `geometry.valid` separately. A stable surface can still have internal forces.

## Register a rest atlas

Use `kata.anatomy_register(character, path, fit)` on a rest mesh. The default thin-plate map uses noncoplanar landmark `pairs` of `source` and `target` positions in metres and the spatial derivative step `probe_m`. Optional `paths` map names to polylines and `anchors` map names to positions or dictionaries with a `point_id`. The same map transforms the mesh and rebinds the skeleton. Inspect `receipt["registration"]` for `paths_m`, `anchors_m`, landmark errors in `residual_m` and `folded_point_ids`. The Jacobian diagnostic samples the atlas vertices and cannot rule out folds between them. Save the GLB and revise the landmark pairs to generate another shape.

Use `kata.anatomy_warp(character, path, fit, values=controls)` for an independent surface adjustment with the skeleton fixed. A nail plate, for example, can keep its own width and curvature controls. The fit lives on the plate, so revising its coefficients replays only the plate and its readers. The registration receipt and `anatomy_trace` expose the mapped anchors and paths. Other meshes can share the step through `anatomy_follow`. Check support against the surrounding tissue after a change.

For a regional adjustment set `fit["support_m"]` to a positive radius in metres. This fits displacements with a compact Wendland C2 kernel from one or more distinct landmarks. Points outside the union of their support spheres stay fixed before any post-registration field. Include all landmarks that should cooperate in one step. Nearby stationary landmarks can still transmit influence through the interpolation system. Compare several radii and inspect folds, joint alignment and clearance. A small radius relative to the requested displacement can turn a valid target into a folded surface. The same radius applies to registration, response queries, fitting and replay.

Use `fit["falloff_m"] = [[fixed, full], ...]` to keep adjacent structures still. The two XYZ positions in metres define parallel planes perpendicular to the segment. Project each rest point along that segment. Spline displacement is zero on the fixed side, full beyond the second plane and weighted by cubic smoothstep between them. Several ramps multiply. This acts on the evaluated displacement before the ambient field, so an attenuated landmark can have a nonzero `residual_m`. Inspect `min_determinant` and `folded_point_ids` when narrowing a transition. The same ramps apply to basis evaluation, estimation, skeleton frames, paths and free anchors.

For a family of shapes, put sparse named responses in `fit["controls"]`. Each entry is a list of zero-based pair indices and target offset vectors in metres. Use `values={"length": 0.2}` to add one fifth of the offsets named `length`. Inspect the resolved `values` and `targets_m` in the receipt. A revision such as `kata.revise(saved, path, step, {"values": {"depth": -0.15}})` retains other coefficients. Use the same rest sites across variants. Use `anatomy_warp` for shell thickness adjustments that leave all joint frames fixed.

Use `basis, report = kata.anatomy_basis(fit, rest_points, controls)` to estimate a revision or fit many measurements without rebuilding the character. The CUDA worker factors the normalized interpolation system once with pivoted LU in cuBLAS and solves for all requested directions together. Check the landmark residuals after revising large or closely spaced sets of sites. For a linear registration, `basis @ [1, *coefficients]` gives world positions in metres in the requested control order. The first column includes the static target offsets. A post-registration field changes this relationship and must be evaluated separately.

Use `surface_response` to map measured spans, ray depths or a custom directional measurement to the controls. Evaluate the basis on the source points of the registration. Take hits on the resulting surface with the same topology. Omit misses and flatten layers before projecting.

```python
basis, _ = kata.anatomy_basis(fit, rest_points, names, values=current)
hits = kata.surface_rays(body, "body.skin", probes)["hits"]
samples = [hit for hit in hits if hit is not None]
response, report = kata.surface_response(body, "body.skin", samples, basis[:, :, 1:])
```

Each column predicts a scalar change per unit of its control. For a triangle from `kata.explain`, resolve the point order and supply `{"anchor": anchor, "gradient": normal}` to measure motion along a normal. The query interpolates the three XYZ motions at the anchor before projecting them. It requires at least one sample. Remeasure after an edit to check face switches, visibility and downstream deformations.

To screen a fitted adjustment for folds, use `J, report = kata.anatomy_jacobian(fit, probes, names, values=current)`. For a control increment `step` in that order, `J[..., 0] + J[..., 1:] @ step` predicts the deformation gradient at each probe. The rows correspond to mapped XYZ and the columns to rest XYZ. Each gradient includes the spatial change in the falloff ramps. Check for a nonpositive determinant around thin areas and where control regions meet. Recompute after a turn, since the prediction is local in angle. A positive determinant at the probes gives no guarantee between them. Check the final mesh for intersections as well.

For the inverse problem, `kata.anatomy_estimate(fit, rest_points, targets, penalties, values=prior)` estimates only the named controls in the positive penalty map. A penalty expresses metres of residual per unit of coefficient change. Fixed controls retain their input values. The CUDA worker uses a regularized QR solve. Supply `directions` for point-to-plane samples, for instance when precise correspondence along a limb is unknown. Omit occluded samples. Inspect `residual_m` and check the result on different observations. Pass the returned `values` to `anatomy_register` to record the fitted shape without storing the observation cloud in the recipe.

### Drive several rest meshes from one registration

Keep the rig and its anatomical anchors on one atlas. Add skin, nails and other layers in the same rest coordinates before fitting. Give each follower the name of the registration step to read. The link survives saving and loading. Geometry on a follower can have different topology and point IDs.

```python
bones = kata.anatomy_register(character, "atlas", fit, values=bone_values)
source = kata.recipe(bones, "atlas")["steps"][-1]["step"]
skin = kata.anatomy_follow(bones, "body.skin", "atlas", source, values=skin_overrides)
surface = kata.recipe(skin, "body.skin")["steps"][-1]["step"]
body = kata.anatomy_follow(skin, "body.nails", "body.skin", surface)
candidate = kata.revise(body, "atlas", source, {"values": {"length": 0.3}})
```

The named controls must exist in `fit`. A layer can override an inherited coefficient with an absolute value. Use `kata.revise(body, "body.skin", surface, {"values": {"depth": None}})` to remove a depth override. Following reads the step's map and parameters. Freezing a mesh or changing its vertices does not change those inputs. Freeze the follower itself to hold its geometry. Check the resolved values and sampled determinants in the registration receipt or in the replay notes after a revision. A local adjustment to one layer still needs a clearance check against adjacent layers.

A follower inherits the nearest explicit `falloff_m` along its chain. For a pelvis adjustment, the atlas can protect the femur while the skin blends down the thigh. Pass `falloff_m=[[thigh_station, crest_station]]` to `anatomy_follow` for that layer, or `[]` to apply the entire spline. Revise the override to `None` to inherit again. Use the resolved ramps in the registration receipt when predicting the follower's response.

### Read paths after a local registration

Use `kata.anatomy_trace(character, "atlas", source)` with the name of the step that declared the paths and anchors. It maps that set through its own registration and every subsequent registration or follower on the atlas. This also works after reloading a GLB. Later copies of a name do not overwrite the selected declaration. Read `paths_m` and `anchors_m` in metres. Anchors attached by point ID follow the final mesh.

Inspect `steps`, `frozen` and `unmapped` before using a trace. Free sites follow the declared maps, even when a freeze holds back the geometry. A later edit to vertices cannot specify an interior deformation. The query reports these steps separately. A traced tendon route can still pass outside a fitted skin. Check containment and attachments separately.

### Separate joint placement from limb shape

Use three world-space joint centres and a forward guide. The sampling radii describe where to place control rings in metres. The resulting fit can be inspected, edited and passed to any of the registration queries. Reuse the two names and set `mirror=True` on the opposite chain for shared bilateral coefficients. Supply both sets of positions.

```python
chain = dict(names=["upper", "lower"], points_m=[shoulder, elbow, wrist], radii_m=radii, forward=front)
fit = kata.anatomy_chain([chain], intervals=intervals, sides=sides, support_m=support, probe_m=probe)
bones = kata.anatomy_register(character, "atlas", fit, values={"lower.pivot.depth": elbow_shift_mm})
step = kata.recipe(bones, "atlas")["steps"][-1]["step"]
skin = kata.anatomy_follow(bones, "body.skin", "atlas", step, values={"upper.bulge.radius_side": width_mm})
```

The pivot moves in the plane perpendicular to the line from start to end. Both segments share the same pivot ring, sampled in the first segment's frame. On each segment, `side` and `depth` translate the cross section. `radius_side` and `radius_depth` change the corresponding radii. Coefficients are in millimetres. At station fraction t the `bulge` response is weighted by `(4*t*(1-t))**2`. The `bias` response multiplies this by `2*t-1` to redistribute the change along the segment. Both vanish at the end rings. Check the interpolated shape between stations and outside the limb wherever support balls overlap other parts.

For fitting, check opposing bearings on several sections. Missing skin on one segment limits the evidence for moving the pivot. Test a local change with the pivot held fixed, compare the adjacent segment and verify bone clearance before keeping the result. Changing the source skeleton later leaves the recorded stations in world space. Rebuild the fit from updated anchors to relocate them.

### Separate rest posture from thickness

Use `turns` for angles and `controls` for additive offsets. Each turn rotates its target sites about a world-space pivot and axis. A weight of one applies the full angle in radians. Half the weight applies half the angle. To couple the two sides, repeat a name and specify the second pivot and axis independently.

```python
fit["turns"] = [
    dict(name="flex", pivot_m=joint, axis=across, weights=distal_sites),
    dict(name="pitch", pivot_m=root, axis=lateral, weights=all_sites),
]
values = {"flex": flex_rad, "pitch": pitch_rad}
response, info = kata.anatomy_basis(fit, samples, ["flex", "pitch"], values=values)
placed = response[:, :, 0]
derivatives = response[:, :, 1:]
registered = kata.anatomy_register(character, "atlas", fit, values=values)
```

Each weights list contains pairs of zero-based site index and angle multiplier. Turns compose in list order. List the distal joint before the parent so the parent carries both segments. Linear offsets apply last in world space. Sharing a name between an offset and a turn drives the offset per radian. The rotation is exact at fully weighted sites. The interpolation between sites can deform a bone or fold the skin.

With turns, `anatomy_estimate` takes a single Gauss-Newton step. Its `linearized` flag identifies a predicted residual. Check the actual positions with `anatomy_basis(fit, samples, [], values=result["values"])` before taking another step. Update correspondences when fitting a visible surface. Keep the observed pose coefficients separate from the shape parameters in a preset.

### Separate thickness and width from pose

A ring in `anatomy_register` samples a centre and a rim in the frame of a bone or a surface landmark. Supply two independent world vectors in metres from the centre to the rim. Each named control gives four gains in millimetres per coefficient along their unit directions, ordered as side shift, depth shift, side radius and depth radius. Use shared names across stations to describe a profile and omit controls on rings that should stay fixed.

```python
ring = dict(
    center_m=center,
    side_m=side_radius_vector,
    depth_m=depth_radius_vector,
    sides=sample_count,
    controls={"width": [0, 0, 0.5, 0], "pad": [0, 0.5, 0, 0.5]},
)
fit = dict(rings=[ring], support_m=support, probe_m=probe)
response, report = kata.anatomy_basis(fit, points, ["width", "pad"])
```

A unit of width moves each side out by half a millimetre. A unit of pad moves the positive depth pole out by one millimetre while leaving the opposite pole in place. These are site displacements. Check clearance between sites and across nearby fingers. The support radius controls how far changes extend, and too little overlap can leave visible ridges.

To change one part of the circumference while holding the centre, add a periodic radial profile. Each list supplies at least three cubic B-spline gains in millimetres per coefficient, starting at the side vector and turning toward depth. Omit the repeated seam pole. The sampling density of the rim is independent of the number of gains.

```python
profile = {**ring, "radial_mm": {"ridge": [0, 3, 0, 0]}}
fit = dict(rings=[profile], support_m=support, probe_m=probe)
skin = kata.anatomy_warp(character, path, fit, values={"ridge": height})
```

For a unit coefficient the profile adds 2 mm at a site on the positive depth axis, 0.5 mm at either side and zero on the opposite depth axis. Each site moves along its own centre-to-rim direction. Use `surface_basis` with a periodic first axis to inspect intermediate gains. A shared name in `controls` and `radial_mm` adds the two displacements. Check several longitudinal silhouettes as well as the section area to detect abrupt transitions between neighbouring profiles.

When mixed with explicit pairs, each ring contributes its centre followed by its rim in order after those pairs. The first rim point is at the side vector, and the angle increases toward depth. The recipe stores the original ring declarations. Revise named values individually or replace the `rings` array. To change skin and nails without changing bone size, leave those coefficients zero on the atlas and override just the fitted names on the skin follower. An explicit zero override also masks later changes on its driver.

### Relax skin over registered paths

Use `tissue_drape` to test local support on the current skin. The following example uses a muscle path declared in the atlas registration and a second polyline in world space. All lengths are in metres.

```python
settings = dict(
    driver=dict(path="atlas", step=registration_step),
    length_m=tension_length,
    iterations=iteration_limit,
    relative_tolerance=residual_ratio,
    bands={
        "belly": dict(path_m=muscle_name, fade_m=falloff, radius_m=radius, lift_m=lift),
        "attachment": dict(path_m=attachment_points, fade_m=edge, radius_m=0, lift_m=0, anchor=True),
    },
)
edit = kata.tissue_drape(character, "body.skin", settings)
report = edit.receipt["drape"]
```

Inspect the resolved support paths in `report["paths_m"]`. A revision of the atlas re-evaluates named routes through its registration chain. Omit the driver when no band names an atlas route. The solve welds seam copies by point ID and preserves the mesh topology.

By default the membrane relaxes the input shape inside active bands even with zero lift. For a second layer of support on an already balanced shape, set `settings["preserve_rest"] = True`. Tension then smooths changes to the surface. With zero lift and no radius deficit the input stays fixed. The same option applies to `tissue_drape_basis`. It changes the base solution and leaves lift derivatives unchanged for the same input.

For support that travels with the input skin, use material sites in a band's `path_m`. Each site combines point IDs on this part with signed weights, normalized by their nonzero sum. A sample from `surface_spans` can locate the edge of a finger web.

```python
sample = kata.address(character, "body.skin", end["anchor"])
weights = list(zip(sample["point_ids"], sample["anchor"]["barycentric"], strict=True))
band["path_m"] = [{"point_weights": weights}]
```

Use addresses on the input mesh at its stored resolution. Replay resolves the sites after upstream edits and before relaxing the skin. A missing ID invalidates the site. Literal XYZ entries in the same path stay in world space. Fade distances, radii, lift and tension lengths stay in metres when the input changes size.

Each band acts by distance to its nearest segment. Influence is one inside the first fade distance and falls smoothly to zero at the second. The strongest support influence sets mobility. The largest positive weighted radius deficit and the sum of weighted lifts set a target offset along the input normal. The strongest anchor reduces mobility and offset together. Points outside the supports and inside anchor cores remain fixed.

To taper a lift along a continuous path, supply one signed `lift_weights` multiplier per site. For example, `[0, 1, 0]` on a three-site path puts full lift at the middle site and zero lift at the ends. The nearest segment interpolates the multipliers linearly. Exact ties use the earliest segment. The multipliers leave the support radius and mobility unchanged. Omit them for uniform lift. Anchors have no lift profile.

To control several parts of one path independently, give each band a `profiles` map. Each entry supplies one signed gain per site. Reuse a profile name on several paths to drive them with a single value in metres. For example, on two three-site paths running in the same direction, a shared rise can coexist with a tilt that reverses across the two sides.

```python
for side, sign in [("left", 1), ("right", -1)]:
    settings["bands"][side]["profiles"] = {"rise": [0, 1, 0], "tilt": [-sign, 0, sign]}
settings["values_m"] = {"rise": rise_m, "tilt": tilt_m}
basis, report = kata.tissue_drape_basis(character, "body.skin", settings, ["rise", "tilt"])
```

The solver adds the sum of profile gains times their values to the site's weighted band lift. Omitted profile values default to zero. Inspect `report["values_m"]` for the resolved controls. A profile name must differ from every band name. To change both sides of a saved drape, revise `settings.values_m` on its recipe step.

The CUDA solve balances these targets against linearized membrane tension using lumped area and cotangent stiffness. The smoothing length is the square root of tension divided by foundation stiffness. An optional world vector `fiber_m` adds directional tension. Its projection onto each triangle contributes the outer product of the projected vector with itself to the isotropic tensor. For example, set the direction along a finger to relax sharp turns along the shaft while keeping less tension around its circumference. Use separate solves for areas with different directions. Set both lengths to zero to inspect the targets alone.

Check displacement and silhouette as the iteration limit increases. The residual describes the scaled linear system. It gives no guarantee about shape quality, volume, clearance or self-contact. Inspect `reversed_face_ids` for local turns of at least 90 degrees or newly collapsed triangles. Check `degenerate_input_face_ids` separately for zero-area input triangles.

To identify which support moves a surface feature, pass band and profile names in the desired order. The query reuses the CUDA stiffness matrix. Column zero contains the draped XYZ positions. The remaining columns give XYZ response per metre of signed lift, in the order requested. Interpolate across the three corners for a surface hit. Check the base solve and each entry in `report["responses"]` for convergence.

For lift changes in metres, `basis[:, :, 0] + basis[:, :, 1:] @ changes` predicts the supported skin up to solver tolerance and rounding. Recompute after changing a path, influence zone, anchor, radius, tension or the underlying mesh. Use `tissue_drape` for the actual edit and check the resulting faces and clearance.

### Cross sections

Use `surface_contours` to measure each connected path independently, including sections where an arm and the torso overlap in projection. All lengths and world coordinates use metres. The signed area uses square metres. Offsets are measured from the origin along the normalized plane normal.

```python
plane = dict(origin=origin, normal=up, offsets_m=stations)
sections = kata.surface_contours(character, "body.skin", plane)
for row in sections["rows"]:
    for contour in row["contours"]:
        points = contour["points_m"]
        source = kata.address(character, "body.skin", contour["anchors"][0])
        if contour["closed"]:
            perimeter = contour["length_m"]
            area = contour["signed_area_m2"]
```

The last point of a closed path connects to the first. Winding sets the area sign. A cavity with reversed winding subtracts area. Intersections contribute algebraically. Select the relevant loop before measuring a body region. The query follows shared indexed edges and leaves open cuts unfilled, with a null area. Triangle regions and unwelded seams can split a loop. Recheck alignment when a cut passes through a joint or a point on the plane.

To measure individual widths when fingers overlap in a view, include `axes=[across, depth]` in the plane. The report adds the normalized in-plane axes. Each path gains one pair of endpoints per axis in that order, even for an open cut.

```python
sections = kata.surface_contours(character, "body.skin", dict(plane, axes=[across, depth]))
for row in sections["rows"]:
    for path in row["contours"]:
        lateral, dorsal = path["spans"]
        width_m = lateral[1]["at_m"] - lateral[0]["at_m"]
        responses, _ = kata.surface_response(character, "body.skin", lateral, motions)
        width_response = responses[1] - responses[0]
```

Here `motions` holds XYZ point displacements in columns. A path can move between rows or merge with another. Identify the path from its points or anchors before comparing sections. As with `surface_spans`, remeasure when a different edge takes over an extremum.

To compare the sharpness of a fold across different meshes, choose a distance along the curve on each side of the measured point. Use the same physical distance on both models or scale it by a shared anatomical length.

```python
sections = kata.surface_contours(character, "body.skin", dict(plane, turn_m=arc_distance))
for row in sections["rows"]:
    for path in row["contours"]:
        for angle, anchor in zip(path["turns_rad"], path["anchors"], strict=True):
            if angle is not None and angle < 0:
                site = kata.address(character, "body.skin", anchor)
```

Each angle is the signed turn from the incoming chord to the outgoing chord, in radians about the plane normal. Chord endpoints interpolate along the polyline. A convex corner on a positively wound outer loop gives a positive angle. Reversing the mesh winding reverses the sign. A missing chord on an open cut, a zero chord or a distance at least half a closed perimeter gives `None`. Sample locations still follow mesh edges. Inspect spacing and visibility before comparing extrema.

### Projected widths and gaps

Use `surface_spans` to locate the edges of adjacent digits in parallel orthographic slices. Supply a plane origin, normal, transverse measurement axis and offsets along the normal in metres. The query projects and normalizes the axis, then returns all runs of the projected section in increasing order. It accepts open surfaces and an optional triangle region. Rows follow input order even for repeated offsets.

```python
plane = dict(origin=origin, normal=forward, axis=across, offsets_m=stations)
profile = kata.surface_spans(character, "body.skin", plane)
for row in profile["rows"]:
    spans = row["spans"]
    for (_, left), (right, _) in zip(spans, spans[1:]):
        gap = right["at_m"] - left["at_m"]
        samples = [kata.address(character, "body.skin", end["anchor"]) for end in (left, right)]
```

A missing surface can create an apparent gap. A projected overlap can hide separate surfaces at different depths. Keep visibility masks and contact measurements separate. Use `axes` in place of `axis` to project the same cuts onto several measurement directions in one GPU call. Each entry in `result["profiles"]` contains an axis and rows in the requested order. For a side outline, use the last endpoint of the last span in each nonempty row. Track the original material and visibility separately so a clothing edge does not become a fit target.

Each endpoint includes a dimensionless world-space `gradient`. At a fixed plane offset, the intersection moves along the edge as the vertices move. The gradient includes that motion. To measure how a parameter changes the outline, use the basis for the same positions and triangle order as the measured surface.

```python
a = end["anchor"]
corners = part.indices[a["face"]]
motion = np.einsum("i,ijk->jk", a["barycentric"], basis[corners, :, 1:])
response = end["gradient"] @ motion
```

The response is in metres per parameter unit. Subtract two endpoint responses to predict a width or gap change. The derivative describes the active edge only. It can be steep near a grazing cut and non-unique at a tie or a vertex. Measure again after each step, including after a silhouette switches to a different surface.

### Closest surface points

Use fixed world samples to measure an unevenly observed surface. Limit the search to an anatomical region when the neighbouring finger or the other side of a fold can win.

```python
result = kata.surface_nearest(character, "body.skin", samples_m, region=region)
matched = [(i, hit) for i, hit in enumerate(result["hits"]) if hit is not None]
if matched:
    rows = [hit for _, hit in matched]
    site = kata.address(character, "body.skin", rows[0]["anchor"])
    sensitivity, info = kata.surface_response(character, "body.skin", rows, fields)
```

Each distance is unsigned. Its gradient points from the query to the measured point, including on edges and corners. At contact the op reports a zero gradient. To measure displacement along a particular direction instead, pass that direction as the gradient of the anchored sample. Revisit correspondences after a move. A small distance alone says nothing about occlusion or whether the selected face belongs to the intended surface.

For oriented samples add `normals=world_normals, min_cos=cosine` to the query. The search skips triangles whose oriented geometric normal falls outside the permitted angle and continues to the closest compatible face. Use consistent winding. A miss produces a null hit in the original row. Count misses alongside distances and check the returned anchors. A distant face with a compatible normal may belong to another digit.

When the same controls move the inner layer, supply its displacement at each matched probe. Use the same control order and units for both fields. A translation shared by both layers then has zero effect on the gap.

```python
if matched:
    probes = bone_fields[[i for i, _ in matched]]
    gap_response, info = kata.surface_response(character, "body.skin", rows, fields, query_motions=probes)
```

Compare the response with the requested change and the available range of each control. A small deficit at a thin site with little leverage can demand a large shape change elsewhere. For a preservation constraint, cap the minimum gap at the measured starting gap. Check intersections separately after applying the controls.

### Shared visibility

Use the same triangle rows and barycentric weights on successive poses of a part. Directions point from the surface towards the camera. Include clothing and other blockers even when measuring just one skin region.

```python
views = {"directions": eyes, "occluders": ["coat"], "min_abs_cos": incidence, "offset_m": contact_gap}
codes, report = kata.surface_visibility(character, "body.skin", faces, weights, views)
seen = codes == 0
grazing = codes == report["grazing"]
for part in report["parts"]:
    start = part["first_code"]
    blocked = (codes >= start) & (codes < start + part["triangles"])
    triangles = codes[blocked] - start
```

Visibility belongs to a point and direction. A visible corner gives no evidence for the covered end of the same triangle. When comparing two meshes, test each point and its counterpart in the same directions, then intersect the masks. Use `offset_m` to skip a known contact layer. A large offset can skip thin clothing too.

### Local depth and support

Use paired first hits to distinguish an outer contour change from a change in the depth of a local groove. Supply one origin in metres and one world direction per ray. Both sides of a triangle can be hit. A miss stays in its input slot.

```python
probes = {"origins_m": origins.tolist(), "directions": directions.tolist()}
measurement = kata.surface_rays(character, "body.skin", probes)
for hit in measurement["hits"]:
    if hit is None:
        continue
    sample = kata.address(character, "body.skin", hit["anchor"])
    depth = hit["distance_m"]
```

For a stationary ray of unit direction `d` hitting a triangle with winding normal `n`, the depth gradient is `n / dot(n, d)`. Use it in the endpoint response calculation above. Remeasure when a nearer surface moves across a ray. Grazing hits have large sensitivities. Check visibility separately when probing a named region, since excluded faces cannot occlude it. Two opposing hits give an outer extent, which can include gaps between separate surfaces.

Set `probes["all_hits"] = True` to inspect a stack of layers in a single pass through the API. Each slot in `measurement["hits"]` then contains one list of triangle hits in increasing depth order, empty on a miss. Shared edges can return more than one face at the same depth. The query keeps ties in selection order so you can inspect the winding and addresses on both faces.

For example, cast the same probes from above a nail through the plate and the supporting skin. For an unambiguous pair of entry and exit hits on a single plate, subtract its exit depth from the first skin depth. Positive values measure space under the plate along the ray. Negative values indicate that the skin surface is closer to the origin than the plate exit. Keep missing, grazing and ambiguous samples separate. A section through several digits or a folded surface can have multiple intervals.

### Choose the next measurements

Use `surface_probe_order` when several possible measurements constrain the same controls. Rows of the two response matrices describe observable and desired lengths. A column in each matrix is the displacement in metres for one standard deviation of an independent control. For correlated controls multiply both matrices by the same covariance factor first. Include only locations that can actually be observed.

```python
plan = kata.surface_probe_order(
    candidate_response * control_std,
    target_response * control_std,
    noise_m,
    count=budget,
)
for pick in plan["picks"]:
    print(candidate_anchors[pick["row"]], pick["reduction_m2"])
```

The initial sum of target variances is `prior_m2`. Each reduction accounts for earlier picks. A low remaining variance describes the supplied local model. It cannot detect a missing shape mode, a biased clothing offset or an observation on the wrong surface. Recompute the responses after a large fit.

### Regularize a local fit

A small nearest-surface residual can hide a ripple between measurements. Use
`surface_bending` to measure the change in differential coordinates induced by
the same motion columns used for `surface_response`.

```python
motion = basis[:, :, 1:]
gram, coverage = kata.surface_bending(character, path, motion)
energy = delta @ gram @ delta
```

For displacement fields in metres, the energy is dimensionless. Add a
weighted multiple of the Gram matrix to the control normal matrix. Choose
the weight in the units of the data loss. This term preserves details already
present in the input and measures variation in the new displacement. It can
also penalize rotations on a curved rest surface. Align the gross pose first.

Check `samples` and `area_m2` before comparing patches. Each triangle
contributes one third of its area at each retained vertex. Rows at cut
boundaries, split seams, nonmanifold edges or degenerate triangles are
omitted. A patch with no retained vertices returns a zero matrix.
