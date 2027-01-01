---
name: kata
description: Build, deform, rig, skin, shade, render, and export 3D anime character models using Kata's immutable recipe DAG and built-in algorithms.
---

# Kata

## Mental Model

- **Four immutable values**: `Geometry`, `Skeleton`, `Image`, and `Data` (every edit returns a new value).
- **`Character` recipe DAG**: ordered steps over named slots with `kata.At(slot, step)` and `kata.Live(slot)` reads; edits return a new `Character` and `Receipt` (overwrite a slot in place with `At(slot, prev_step)` rather than `Live(slot)`).
- **`Library` and persistence**: `Library` holds versioned immutable assets added via `Library.add` (keyword-only `kind`, `source`, `author`, `license`); `kata.save` and `kata.open` persist a `Character` with content-fingerprinted caching.
- **Read the warnings**: `Character.warnings` lists what the steps noticed about the values as they are now, also after cache hits and `kata.open`. When later steps write over a result, what was said of it moves to `Character.earlier_warnings`, with the names of those steps: look at the finished slot to see whether it still holds. A change tells its new ones once as `kata.StepWarning`, and `kata.compare(a, b)` gives `warnings_added` and `warnings_removed`. Read them before handing work over; whether one matters is yours to judge from the picture.
- **A pending step** has no code or asset here and is passed over, whatever is cached. Add a folder that holds it to the `Library`, or give the step its value with `Character.freeze(id, value)`; `freeze(id)` alone keeps the value a step has. Either stays until `unfreeze(id)`.
- **Look for a tool before you write one**: say what you want to do, in your own words. The best tools come first, each with what it is for and, where that does not tell, the passage that answers. If `found` is empty, nothing clearly matches, which does not mean that Kata has no tool: look at `nearest` and search again in other words. Only `absent` says what Kata leaves out:

```python
import kata

kata.spec(search="stop the skirt clipping the legs")  # the tools that do it, best first
kata.spec("subd_fit", search="keep both sides the same")  # the parts of one long docstring about something
kata.spec("clearance")  # one tool in full: parameters, ranges, docstring; also "Character.apply"
kata.spec()  # every module, what it is about and its tools
kata.spec(module="shading")  # one module; input_type="Skeleton" lists what takes that type
kata.spec("api")  # top-level functions, types, and Character signatures
kata.spec("standard")  # the part slots, joints, expressions and landmarks a finished character uses
```

## Making a Part After a Reference

These skills beside this one each begin with an example that runs without any files: [head](../kata-head/SKILL.md), [body, hands and feet](../kata-body/SKILL.md), [clothes](../kata-garment/SKILL.md), [hair](../kata-hair/SKILL.md). [Comparing with a reference](references/compare.md) tells how to judge the result.

## Common Chains

| Workflow | Chain |
| --- | --- |
| External UV / sculpt round-trip | `kata.io.external.read` -> `texture.apply_uv` / `shape.capture_offset` -> `shape.offset(**cap)` |
| Soft-body cage & clearance | `volume.enclosing_cage` -> `volume.tet_mesh` -> `deform.cage_bind` -> `deform.resolve_clearance` |
| Slide on a moving support | `connect.bind` with `kind='slide'` in `connections` -> `simulate.soft_bindings` -> `simulate.soft_solve(bindings=...)`. The point keeps its signed gap as it moves along the support. Inspect `geometry.inherited_rest_overlaps` when explicitly using `cross_contact_mode='ignore_rest_overlap'` |
| Carry a fine surface through simulation | Match a fine mesh to the intended rest shape -> `deform.cage_bind(fine, cage, method='surface')` -> `simulate.soft_solve` on the coarse cage -> `deform.cage_deform(fine, binding, solved_cage)` to keep offsets without further subdivision |
| Drape a garment | Write `garment.garment_prepare_soft` to `{'geometry': 'film', 'body': 'cloth_cfg'}` -> `simulate.soft_solve(..., cloth='film', bodies={'cloth': kata.Live('cloth_cfg')})` so changes to the cut, fabric and gravity reach the solve -> `shape.place`. For welded grids, `drawing = garment.panel_curves(placed, assembly_report)` reads back editable lines for `surface.surface_panels(**drawing)` with one anchor per shared point. |
| Move a soft boundary | Use `c.apply(simulate.soft_state, 'start', wall=kata.Live('wall/rest'))`, `simulate.oriented_hinges(sheet, bending_nm=0.001, body=...)` for signed folds, and `targets={'geometry': 'wall', 'points': 'rim'}` on a pin group. Read the moving wall in `simulate.soft_solve`. Check its residual and pass crossing IDs to `mesh.locate`. |
| Soft-selected partial edit | `sculpt.soft_select` -> `weights=` in `sculpt.sculpt`, `shape.fair`, `deform.cage_deform`, `deform.resolve_clearance`, `shading.transfer_proxy_normals` |
| Revise shared junctions | Name a point in `surface.curve_set` and set its position in `anchors`. Write the result to `guides`, use `curves=kata.Live('guides')` in `surface.subd_fit` and `curve=kata.Live('guides'), curve_name='line'` in `sculpt.stroke`. Measure with `surface.subd_measure(c['fit'], curves=c['guides'])` |
| Trace a visible point | `hit = picture.pick(x, y)` -> `c.trace_details(hit['slot'], hit['points'])` for slots, step IDs and sources, or `c.trace(hit['slot'], hit['points'], follow_inputs=False)` for just the edits in that slot |
| Shape a surface from named curves | `surface.subd_fit` on a cage that already looks right, each curve paired with a line of the cage -> read its warnings, render the drawing of `surface.subd_measure` -> `surface.subd_evaluate`. With a reference, draw only the lines that matter, give it as `target` outside the recipe, look at `subd_measure`, and `surface.subd_curves` finds the other lines. To change a line later, add a `subd_fit` step with that curve alone and `reach_m` |
| Assemble a character | Collect the steps for all its parts and run `c = c.apply_steps(steps)` once. For each garment append `(surface.surface_panels, slot, dict(id=cut, **drawing))` and then `(surface.subd_evaluate, outer, dict(cage=kata.Live(slot), level=1))`, using distinct names. Later use `c.revise(cut, anchors=anchors)` to edit one cut. Check the finished parts with `mesh.intersecting_pairs(parts, detail=True)` and the declared contacts with `skin.attachment_gaps(parts, links, tolerance_m=gap)` |
| Fit hands, feet and a head already in place | `g, report = mesh.combine(stitch='body', body=body, head=head, mirror=True, **{'hand.L': hand, 'foot.L': foot})` fits and welds the closest open rings of equal size. `report['warnings']` names a part left too far from its opening and any sharp turn. After shaping or subdivision, `mesh.extract_faces(g, part='hand.R')` returns the hand with its own point and face IDs |
| Add many parts at once | `c.apply_steps([(source.load, 'clothes/coat', {'id': 'coat', 'value': coat}), ...])` works everything out once. `apply` does so after every step: 30 steps took 159 seconds one by one and about 7 in one call |
| Put pieces together and export | `piece.share(id, outer={'cards': {'default': 'hair/front'}}, ...)` says which standard slot (`kata.spec('standard')`) each finished part goes to -> `c.use(shared, prefix='locks')` keeps the rest and its materials apart -> `rig.attach_joints` into the slot `skeleton` -> `rig.merge_drivers` for the assembled skeleton -> `rig.pose_rigid(..., rest=its skeleton)` moves each part in its own slot, `skin.transfer_weights` for parts without weights -> `kata.export_vrm(c, meta=...)`: read `report['exported']` and `report['warnings']`, settle what they ask with `mesh.set_deliver`, look at `kata.render(kata.map_for_export(c, 'vrm1')[0], camera)` |
| Hair, pleats or ribbons on a shape | named lines from root to tip -> `surface.surface_loft` -> `surface.surface_grid_curves` with `strips` (which lines each covers, where its tip lands) and `body` -> `hair.hair_cards`, with the layer above as `cover`; write one side (`lock.L`) and give `mirror=True`; see which lock is which with `look={'names': slot}`; to change the shape later, `revise` a line |
| Make strands move | join the cards with `mesh.combine` -> `rig.cluster_chains(..., chains={'tail.L': {'strands': 'tail*.L'}, 'back': {'strands': 'back*', 'count': 5, 'start': 0.3}})` into the slots `skeleton` and `chains`; strands it does not name stay -> `skin.bind_chains(..., chains=kata.Live('chains'))` -> `rig.fit_colliders(body, ..., clear=kata.Live('chains'))` -> `rig.spring_bones(..., strands=...)` into the slot `spring_bones` -> `skin.strand_trial(..., head=..., body=...)` tries poses and tells what gets into the body; read `Character.warnings` and the sides and strands in the report of the chains -> look at `kata.render(kata.posed(c, skeleton), camera)` with the skeleton of `rig.pose_skeleton` -> `simulate.spring_settle`, or of `simulate.spring_swing` in the middle of a quick turn |
| Preserve rig metadata on export | `kata.io.external.read` -> `kata.export_vrm` for `mapping`, `drivers`, `spring_bones` and `first_person`, or `kata.export_glb` for `spring_bones`. Use `kata.export_usd(values, drivers=driver)` for the full result of `rig.fit_pose_driver`. |
| VRM camera visibility | `kata.export_vrm(values, meta=meta, first_person={slot: 'thirdPersonOnly'})` applies to every material of the mesh slot. Other modes are `auto`, `both` and `firstPersonOnly`. |
| Inspect UV orientation and polygon flow | `kata.render(values, look={'shader': 'uv_checker', 'wireframe': True, 'poles': True})` shows +U in orange and +V in green. Set `uv_set` and `checker_tiles` to inspect another column or scale. Use `names` with `only` or `hide` to identify visible regions. |
| See where a named line starts | `pic = kata.render(values, camera, look={'names': 'head:lip*'})` marks the start and direction of `topology.trace_loop`. `pic.report.value['unlabeled_lines']` lists skipped lines by part and explains why. |
| Find the cage points of a row | `kata.render(values, camera, look={'cage': slot})` draws each with its ID -> `topology.trace_loop(cage, [116, 117])` |
| Name lines and faces once | `mesh.tag_region(cage, 'jaw_ridge.L', line=point_ids)` or `border=[line, line]` for the faces inside -> give the name in place of IDs: `topology.crease(cage, edges='jaw_ridge.L', sharpness=2)`, `topology.inset(cage, 'ear_plate.L', ...)`. Taken by `topology.*`, the `faces`, `points`, loops and `seam` of `mesh.*`, `uv_unwrap(seams=)`, `surface_shell(rim=)`, `assign_material(faces=)` and the points to work on (`ids`, `fixed`, `pin`, `points`) in `shape`, `deform`, `sculpt`, `volume`, `clearance`, `bind_chains` and `smooth_weights`. Use names for `soft_solve` pins and `connect.bind` point IDs. Give explicit IDs to `garment`, `body` and `mesh.set_landmarks`. In `subd_*` settings use a name only as the `start` of a curve. Pass named open edges or face regions directly to `surface.subd_fit(..., boundary_locks={'rim': 'rigid'})` to preserve their shape |
| Exclude a boundary | Give `shape.fair` or `deform.surface_relax` `ids={'exclude': ['rim']}`, or use the same selector for `vertices` in `surface.subd_fair`. Nest `union`, `intersect` and `exclude` with face regions, lines, landmarks and IDs |
| Grow a cavity, a hem or a finger from an opening | `topology.roll_in(cage, vertices='mouth_slit', rings=[('lip_back', curve), ...], close=True)` |
| Keep a shape as a morph and look at it | pull or pose the cage in a slot of its own -> `shape.morph(cage, **{'mouth.aa': shape})` -> `surface.subd_evaluate` -> `kata.render(character, look={'morphs': {'mouth.aa': 1.0}})` |
| Make the other side | `mesh.mirror` on the part, on its skeleton and on its twist drivers, each into a slot of its own; the names of joints, morphs, lines and landmarks change sides with them. For one file, `rig.attach_joints` both rigs under a joint of no side in the slot `skeleton` |
| Bind a part to its joints | fingers, toes, arms and legs: `skin.bind_lines` with the named line where each joint bends; hair, tails and cloth: `skin.bind_chains` by distance; clothes and pieces on a bound body: `skin.transfer_weights`; what is left by hand: `skin.skin_paint`, then `skin.smooth_weights` |
| Pull a finished head or hand into another character | `surface.subd_fit` on the cage -> `deform.transfer_morphs(source=cage before, target=cage after)` for its mouth shapes -> `connect.follow` for teeth and tongue, `deform.deform_skeleton` for joints |
| See the weight of a joint | `kata.render(part, camera, look={'shader': 'attribute', 'attribute': 'weight/hand.L'})` |
| Compare with a reference while you work | `kata.sheet({'reference': ref, 'mine': c}).save('all.png')` shows both from all round in one call -> edit -> `kata.sheet({'reference': ref, 'mine': new}, since={'mine': c})` closes in on what changed -> `sheet.pick(x, y)` tells the model, the view and the point. A character is drawn with every part: of one with a start head give `c['head/skin']` |
| Compare silhouettes, surface gaps and segment directions | `board = kata.sheet({'ref': ref, 'mine': skin}, overlay=('ref', 'mine'), tolerance_m=0.001)` -> `board.report.value['overlay']` gives both directions and the worse one. Give `regions` to separate measured and inferred points, `segments` to check axes. `board.mask(cell)` reads a model silhouette |
| Align models of different sizes | `kata.sheet(models, rows={'ref': {'origin': anchor, 'scale': 2, 'clip': plane}})` puts the anchor at zero and shows a scale bar. A plane keeps the side its normal points to. Use `look={'clip': {'origin': anchor, 'normal': [0, 1, 0]}}` to cut every row at once |
| Take points off a reference | `pic = kata.render({'ref': ref}, kata.orbit_camera(target, azimuth_deg=0, height_m=0.1), look={'shader': 'clay', 'grid': True})` -> `pic.points_at([(34, 77), (28, 60)])` in the millimetres of the grid -> `surface.curve_trace` -> draw it back over the picture. A rim or an outline: `points_at(..., edge=True)`. A slit or a joint inside: read it in two pictures, `front.points_at(places, also=(side, places_there))` |
| Measure round a finger, an arm or a neck | `pic.points_at` at some places along it -> `surface.surface_rings(ref, points)['rings']` -> `surface.curve_trace(ref, ring['points'], name, closed=True)` |
| See where the faces of a report are | `mesh.locate(cage, report['folded_face_ids'])` names the place -> `kata.render(values, place['camera'])` |
| Give a head eyes | `face.eye_rig(head)` -> `face.eye_layers` with its `face` and `skeleton` -> `layer.layer_strip` for lashes on `eye.L.upper`, crease and brow -> `face.eye_gaze(skeleton, expressions, blink=0.5)` -> `rig.pose_skeleton` -> `skin.pose_skin` on every part, whose morphs share names |
| See how far in or out of a reference | `skin.closest_points(ref, geometry.point['position'])['signed_distance']` as a point column -> `look={'shader': 'attribute', 'attribute': name, 'colormap': 'diverging', 'range': [-0.002, 0.002]}` |
| Inspect surface continuity | `kata.render(character, look={'shader': 'zebra'})` / `look={'shader': 'matcap'}` (both show the form itself; add `'normals': 'stored'` to inspect the stored normals) |
| Inspect signed curvature heatmap | `surface.curvature` -> `kata.render(character, look={'shader': 'attribute', 'attribute': 'mean_curvature', 'colormap': 'diverging', 'range': [-v, v]})` |
| Inspect discrete groups in shaded clay | `kata.render(character, look={'shader': 'polygroup'})` / `group_by='regions'\|'component'` / `attribute='curve_index'\|'region/*'` |

## Core & IO API

| Name | Signature | Summary |
| --- | --- | --- |
| `kata.save` | `save(character: 'Character', folder: 'str \| Path', *, cache: "Literal['reachable', 'all', 'none']" = 'reachable', store: 'str \| Path \| None' = None) -> 'Receipt'` | Save a character to disk, in a folder, and tell what changed since it was last saved there. |
| `kata.open` | `open(folder: 'str \| Path', library: 'Library', *, store: 'str \| Path \| None' = None, cache: 'str \| Path \| bool \| None' = 'auto') -> 'Character'` | Load a saved character. Cached steps do not run again. |
| `kata.gc` | `gc(store_or_folder: 'str \| Path', *, roots: 'Iterable[str \| Path] \| None' = None, library: 'Library \| None' = None, min_age_seconds: 'float' = 3600.0, include_arrays: 'bool' = False, include_kept: 'bool' = False) -> 'dict[str, int]'` | Free disk space: delete cached results that no saved character needs. |
| `kata.compare` | `compare(before: 'Character \| Mapping[str, Value]', after: 'Character \| Mapping[str, Value]') -> 'Receipt'` | Tell what changed between two versions of a character, or because of an edit: slots, attributes, warnings. |
| `kata.render` | `render(values: 'Mapping[str, Any] \| _HasValues', camera: 'Any' = None, *, look: 'Data \| Mapping[str, Any] \| None' = None, size: 'tuple[int, int] \| None' = None) -> 'Picture'` | Show a model: draw a picture of it from a camera, shaded, as wireframe, or colored by weights, regions or data. |
| `kata.sheet` | `sheet(models: 'Mapping[str, Given]', views: 'Mapping[str, Any] \| None' = None, *, rows: 'Mapping[str, RowSettings] \| None' = None, since: 'Mapping[str, Given] \| None' = None, overlay: 'tuple[str, str] \| None' = None, regions: 'Mapping[str, Any] \| None' = None, segments: 'Mapping[str, Any] \| None' = None, tolerance_m: 'float \| None' = None, look: 'Data \| Mapping[str, Any] \| None' = None, target: 'Sequence[float] \| None' = None, height_m: 'float \| None' = None, size: 'tuple[int, int] \| None' = None) -> 'Sheet'` | See a model from many sides in one picture, or compare several side by side, such as yours and a reference. |
| `kata.orbit_camera` | `orbit_camera(target: 'Sequence[float] \| NDArray[Any]', *, azimuth_deg: 'float' = 0.0, elevation_deg: 'float' = 0.0, distance_m: 'float \| None' = None, fov_deg: 'float' = 35.0, lens_mm: 'float \| None' = None, height_m: 'float \| None' = None, roll_deg: 'float' = 0.0, aspect: 'float \| None' = None) -> 'dict[str, Any]'` | Look at a model from an angle, as from above, the side or the back: a perspective or orthographic camera. |
| `kata.frame_camera` | `frame_camera(values: 'Mapping[str, Any] \| _HasValues', *, focus: 'str \| Sequence[str] \| None' = None, landmarks: 'str \| Sequence[str] \| None' = None, azimuth_deg: 'float' = 0.0, elevation_deg: 'float' = 0.0, roll_deg: 'float' = 0.0, fov_deg: 'float' = 35.0, lens_mm: 'float \| None' = None, orthographic: 'bool' = False, fill: 'float' = 0.88, aspect: 'float' = 1.0, look: 'Data \| Mapping[str, Any] \| None' = None) -> 'dict[str, Any]'` | Zoom in so that a part, a region or landmarks fill the picture: a camera for `kata.render`. |
| `kata.image_camera` | `image_camera(image: 'Image \| tuple[int, int]', *, azimuth_deg: 'float' = 0.0, elevation_deg: 'float' = 0.0, roll_deg: 'float' = 0.0, anchors: 'Sequence[tuple[Sequence[float], Sequence[float]]]', mode: 'ImageCameraMode' = 'orthographic', fov_deg: 'float \| None' = None, lens_mm: 'float \| None' = None, principal_point: 'Sequence[float] \| None' = None) -> 'dict[str, Any]'` | Line the camera up with a reference image, so that a render can be laid over the drawing or photo. |
| `kata.compare_images` | `compare_images(a: 'Image \| Picture', b: 'Image \| Picture', *, mode: 'CompareMode' = 'triptych', overlay: 'OverlayMode' = 'red_cyan', alpha: 'float' = 0.5, max_angle_deg: 'float' = 15.0) -> 'Image'` | Overlay two images to see where they differ, such as a render on its reference: silhouettes, normals, blink. |
| `kata.compare_metrics` | `compare_metrics(a: 'Image \| Picture', b: 'Image \| Picture') -> 'dict[str, Any]'` | Score how much two images differ, in numbers: color error, silhouette overlap. |
| `kata.inspect.contact_sheet` | `contact_sheet(items: 'Iterable[Image \| Picture]', *, cols: 'int \| None' = None, labels: 'Sequence[str] \| None' = None, title: 'str \| None' = None, pad_px: 'int' = 4, background: 'tuple[int, int, int]' = (24, 24, 28)) -> 'Image'` | Put several images in one picture with labels, as a grid. |
| `kata.study_layers` | `study_layers(values: 'Mapping[str, Any] \| _HasValues', slots: 'Sequence[str]', *, views: 'Mapping[str, tuple[float, float]]', framing: 'Mapping[str, Any] \| None' = None, size: 'tuple[int, int]' = (512, 512)) -> 'dict[str, Any]'` | See where layers cross and how they lie on each other, such as a collar and the neck: each alone and together. |
| `kata.render_orbit` | `render_orbit(values: 'Mapping[str, Any] \| _HasValues', *, target: 'Sequence[float] \| NDArray[Any] \| None' = None, azimuths: 'Iterable[float]' = range(0, 360, 30), elevation_deg: 'float' = 0.0, distance_m: 'float \| None' = None, fov_deg: 'float' = 35.0, lens_mm: 'float \| None' = None, height_m: 'float \| None' = None, roll_deg: 'float' = 0.0, looks: 'Sequence[Data \| Mapping[str, Any] \| None]' = (None, {'shader': 'zebra'}), size: 'tuple[int, int]' = (512, 512)) -> 'list[Picture]'` | Draw a model from all round, as a turntable: one picture per angle for each look. |
| `kata.export` | `export(target: 'Character \| Mapping[str, Value]', format: "Literal['gltf', 'vrm1', 'mtlx', 'usd', 'usda', 'usdc', 'usdz'] \| Path", *, mapping: 'Data \| Mapping[str, Any] \| None' = None, drivers: 'Data \| Mapping[str, Any] \| None' = None, spring_bones: 'Data \| Mapping[str, Any] \| None' = None, meta: 'Mapping[str, Any] \| None' = None, image_files: 'Mapping[str, str] \| None' = None, path: 'str \| Path \| None' = None, normals: "Literal['transform', 'recompute']" = 'transform', shading_normals: "Literal['bake_to_normal', 'keep']" = 'bake_to_normal', look_at: "Literal['auto', 'expression', 'bone']" = 'auto', look_at_output_scale: 'float \| None' = None, look_at_ranges: 'float \| Mapping[str, float] \| None' = None, first_person: 'Mapping[str, io_export.FirstPersonType] \| None' = None, include_non_deliver: 'bool' = False) -> 'tuple[bytes, dict[str, Any]] \| tuple[dict[str, str], dict[str, Any]]'` | Export a character to a file for a game engine, Blender or a VRM app: glTF, VRM, USD or MaterialX. |
| `kata.export_glb` | `export_glb(target: 'Character \| Mapping[str, Value]', *, mapping: 'Data \| Mapping[str, Any] \| None' = None, drivers: 'Data \| Mapping[str, Any] \| None' = None, spring_bones: 'Data \| Mapping[str, Any] \| None' = None, shading_normals: "Literal['bake_to_normal', 'keep']" = 'bake_to_normal') -> 'tuple[bytes, dict[str, Any]]'` | Export a character as GLB (glTF) for Blender, Unity, Godot or the web, with a report of what was lost. |
| `kata.export_vrm` | `export_vrm(target: 'Character \| Mapping[str, Value]', *, meta: 'Mapping[str, Any]', mapping: 'Data \| Mapping[str, Any] \| None' = None, drivers: 'Data \| Mapping[str, Any] \| None' = None, spring_bones: 'Data \| Mapping[str, Any] \| None' = None, profile: 'str \| Path' = 'vrm1', normals: "Literal['transform', 'recompute']" = 'transform', shading_normals: "Literal['bake_to_normal', 'keep']" = 'bake_to_normal', look_at: "Literal['auto', 'expression', 'bone']" = 'auto', look_at_output_scale: 'float \| None' = None, look_at_ranges: 'float \| Mapping[str, float] \| None' = None, first_person: 'Mapping[str, io_export.FirstPersonType] \| None' = None) -> 'tuple[bytes, dict[str, Any]]'` | Export a character as VRM 1.0 for VTuber and VR apps, with a report of what was lost. |
| `kata.export_mtlx` | `export_mtlx(target: 'Character \| Mapping[str, Value]', *, image_files: 'Mapping[str, str] \| None' = None) -> 'tuple[dict[str, str], dict[str, Any]]'` | Export the materials of a character as MaterialX (`.mtlx`). |
| `kata.export_usd` | `export_usd(target: 'Character \| Mapping[str, Value]', *, path: 'str \| Path \| None' = None, format: "Literal['usd', 'usda', 'usdc', 'usdz'] \| None" = None, image_files: 'Mapping[str, str] \| None' = None, mapping: 'Data \| Mapping[str, Any] \| None' = None, drivers: 'Data \| Mapping[str, Any] \| None' = None, include_non_deliver: 'bool' = False) -> 'tuple[bytes, dict[str, Any]]'` | Export a character as OpenUSD (`.usdz`, `.usda`, `.usdc`, `.usd`), for Blender, Houdini or Omniverse. |
| `kata.map_for_export` | `map_for_export(target: 'Character \| Mapping[str, Value]', format: "Literal['gltf', 'vrm1']", *, look_at: "Literal['auto', 'expression', 'bone']" = 'auto') -> 'tuple[dict[str, Value], dict[str, Any]]'` | Preview an export with `kata.render`: the parts, skeleton and materials as the file would hold them. |
| `kata.posed` | `posed(target: 'Character \| Mapping[str, Value]', skeleton: 'Skeleton', *, pose: 'Data \| None' = None) -> 'dict[str, Value]'` | Show a skinned character in a pose, for `kata.render`: every part with weights moves with the skeleton. |
| `kata.spec` | `spec(id: 'str \| Algorithm \| Asset \| None' = None, version: 'int \| None' = None, *, library: 'Library \| None' = None, module: 'str \| None' = None, search: 'str \| None' = None, input_type: 'str \| None' = None, summary: 'bool' = False) -> 'Any'` | Find a tool for what you want to do, list all that are available, or explain one: parameters, ranges, docstring. |
| `kata.note` | `note(text: 'str', *, detail: 'str \| None' = None, images: 'Sequence[str \| Path] \| None' = None, ask: 'bool' = False, done: 'bool' = False) -> 'None'` | Leave a note on this version for the person who watches the board: images, or a request to review it. |
| `kata.read_image` | `read_image(path: 'str \| Path', *, colorspace: 'ImageColorspace' = 'srgb') -> 'Image'` | Load an image file (PNG, JPEG, BMP or TGA), such as a texture or a reference, as an `Image`. |
| `kata.write_image` | `write_image(image: 'Image', path: 'str \| Path') -> 'None'` | Save an `Image` to a PNG (8-bit or 16-bit, 1-4 channels) or JPEG (8-bit, 1 or 3 channels) file. |
| `kata.io.external.read` | `read(file: 'str \| Path', *, mmd_unit_meters: 'float \| None' = None) -> 'tuple[dict[str, Value], dict[str, list[str]]]'` | Import a model file (OpenUSD, glTF/GLB, VRM, FBX, PMX) with bones, materials and textures, as `{name: Value}`. |
| `kata.algorithm.register` | `register(*, id: 'str', version: 'int' = 1, live: 'tuple[str, ...]' = (), parallel: 'bool' = False, fields: 'Mapping[str, Callable[[], Mapping[str, Any]]] \| None' = None, slot_parameters: 'Mapping[str, str \| None] \| None' = None, point_sources: 'PointSources \| None' = None) -> 'Callable[[F], Algorithm]'` | Add a tool to Kata itself: register a function as a built-in step algorithm under an id and version. |
| `kata.algorithm.query` | `query(*, id: 'str') -> 'Callable[[F], F]'` | Add a read-only function, such as your own measurement, to the catalog, so that `kata.spec()` finds it. |
| `kata.algorithm.publish` | `publish(library: 'Library', function: 'Callable[..., Any]', *, id: 'str', live: 'tuple[str, ...]' = (), slot_parameters: 'Mapping[str, str \| None] \| None' = None, point_sources: 'PointSources \| None' = None, modules: 'Sequence[str \| Path]' = (), **about: 'Any') -> 'Algorithm'` | Add your own custom algorithm as a step, and share it: store the function and its modules in a Library. |
| `kata.Character` | `Character(library: 'asset.Library', recipe: 'Recipe \| None' = None, store: 'Store \| None' = None, receipt: 'receipts.Receipt \| None' = None, upto: 'str \| None' = None, *, cache: 'str \| Path \| bool \| None' = 'auto') -> 'None'` | Start and edit a character: a recipe of steps that you add to, change or undo. Each edit gives a new Character. |
| `kata.Library` | `Library(root: 'str \| Path', *more: 'str \| Path', max_cache_bytes: 'int \| None' = 536870912) -> 'None'` | Open folders of reusable assets: presets, shared recipes, algorithms, textures. New versions go to the first. |
| `Library.add` | `add(id: 'str', content: 'Any', *, kind: 'str', source: 'str', author: 'str', license: 'str', public: 'bool' = False, uses: 'tuple[tuple[str, int], ...]' = (), extra: 'Mapping[str, Any] \| None' = None) -> 'Asset'` | Store a new version of an asset in a Library (needs `kind`, `source`, `author`, `license`). |
| `Library.get` | `get(id: 'str', version: 'int \| None' = None) -> 'Asset'` | Fetch an asset by its id: the latest version when none is named, from the first folder that has it. |
| `Library.ids` | `ids(*, kind: 'str \| None' = None, form: 'str \| None' = None) -> 'list[str]'` | List which assets are stored in a Library, optionally of one `kind` or `form`. |
| `Library.versions` | `versions(id: 'str') -> 'list[int]'` | List which versions of an asset or preset there are, across every folder. |
| `kata.Geometry` | `Geometry(point: 'Arrays' = <factory>, corner: 'Arrays' = <factory>, face: 'Arrays' = <factory>, edge: 'Arrays' = <factory>, whole: 'Mapping[str, Any]' = <factory>) -> None` | The data type of a mesh or curve: points, corners, polygon faces and edges, with columns of attributes on each. |
| `Geometry.polygons` | `polygons(positions: 'Any', corners: 'Any', sizes: 'Any' = 3, *, point_ids: 'Any' = None, face_ids: 'Any' = None) -> 'Geometry'` | Make a mesh from arrays: `(N, 3)` `positions`, flat or nested `corners` indices, and `sizes`. |
| `Geometry.replace` | `replace(**changes: 'Mapping[str, Any]') -> 'Geometry'` | Set or remove attributes of a mesh, such as positions, colors or UVs; None removes one. |
| `kata.Skeleton` | `Skeleton(names: 'tuple[str, ...]' = (), joint: 'Arrays' = <factory>) -> None` | How bones are stored: joint names, and a column per property, as the standard's `joint` table lists them. |
| `kata.Image` | `Image(pixels: 'NDArray[Any]', colorspace: 'str' = 'srgb') -> 'None'` | How a texture or picture is stored: an array of pixels, height by width by channels, in a named color space. |
| `kata.Data` | `Data(value: 'Any' = None, arrays: 'Arrays' = <factory>) -> None` | Settings and other plain data that JSON can hold, with named arrays beside it, such as a material or a pose. |
| `Data.to_plain` | `to_plain() -> 'Any'` | Get the content of a `Data` as plain dicts and lists that you may change or write as JSON. |
| `kata.Picture` | `Picture(images: 'Mapping[str, Image]', camera: 'Data', look: 'Data', shown: 'Mapping[str, Geometry]', png: 'bytes', report: 'Data') -> None` | What a render contains: the image, depth, normals and IDs of one drawing, its camera, look and report. |
| `Picture.save` | `save(file: 'str \| Path') -> 'None'` | Write a render to a PNG file, its captions below it (`present` when configured, else `color`). |
| `Picture.pick` | `pick(x: 'int', y: 'int') -> 'dict[str, Any] \| None'` | Tell what you clicked in a render: slot, face ID (None for curves), point IDs, position and depth at a pixel. |
| `Picture.points_at` | `points_at(mm: 'ArrayLike', *, edge: 'bool' = False, also: 'tuple[Picture, ArrayLike] \| None' = None) -> 'NDArray[np.float64]'` | Get 3D points from places read off a render: `(right, up)` millimetres of the grid of `look={"grid": True}`. |
| `Picture.parts_at` | `parts_at(mm: 'ArrayLike', *, edge: 'bool' = False) -> 'list[str \| None]'` | Tell which part is at places read off a render with a grid, as `points_at` takes them, or None. |
| `kata.Sheet` | `Sheet(image: 'Image', views: 'Mapping[str, Mapping[str, Any]]', size: 'tuple[int, int]', cells: 'Sequence[Cell]', report: 'Data', png: 'bytes', _models: 'Mapping[str, Model]', _pictures: 'Mapping[Cell, Shot]' = <factory>) -> None` | What `kata.sheet` gives: a comparison picture of several models in the same views, a row for each. |
| `Sheet.save` | `save(file: 'str \| Path') -> 'None'` | Write a comparison sheet to a PNG file. |
| `Sheet.pick` | `pick(x: 'int', y: 'int') -> 'dict[str, Any] \| None'` | Tell which model and place is at a pixel of a comparison: its `model`, `view`, and what `Picture.pick` tells. |
| `Sheet.mask` | `mask(cell: 'Cell') -> 'NDArray[np.bool_]'` | Get the silhouette mask of one picture of a sheet: true or false per pixel, for one of `sheet.cells`. |
| `kata.Receipt` | `Receipt(created: 'tuple[str, ...]' = (), removed: 'tuple[str, ...]' = (), changed: 'Mapping[str, Mapping[str, Any]]' = <factory>, recomputed: 'tuple[str, ...]' = (), pending: 'tuple[str, ...]' = (), reports: 'Mapping[str, Any]' = <factory>, warnings: 'tuple[str, ...]' = (), warnings_added: 'tuple[str, ...]' = (), warnings_removed: 'tuple[str, ...]' = (), warnings_unsure: 'tuple[str, ...]' = (), warnings_unknown: 'tuple[str, ...]' = (), cached: 'int' = 0, sources: 'Mapping[str, tuple[str, ...]]' = <factory>, note: 'str' = '') -> None` | Tell what the last change to a character did: slots made, removed and changed, steps run again, new warnings. |
| `kata.At` | `At(slot: 'str', step: 'str \| None' = None) -> None` | Read a slot as an earlier step left it, untouched by later changes: after `step`, or just before the reader. |
| `kata.Live` | `Live(slot: 'str') -> None` | Keep an input up to date with a slot: the step that reads it runs again whenever the slot changes. |
| `kata.core.recipe.Recipe` | `Recipe(attributes: 'int', protocol: 'int', entries: 'tuple[Entry, ...]' = ()) -> None` | The list of build steps that makes a character, with the uses of shared recipes, in order. |
| `Recipe.replace` | `replace(id: 'str', item: 'Entry') -> 'Recipe'` | Swap one entry of a recipe for another, in place. |
| `Recipe.insert` | `insert(item: 'Entry', *, before: 'str \| None' = None, after: 'str \| None' = None) -> 'Recipe'` | Put a step into a recipe immediately `before` or `after` an existing entry. |
| `kata.core.recipe.Step` | `Step(id: 'str', algorithm: 'str', version: 'int' = 1, sha256: 'str' = '', writes: 'Mapping[str, str]' = <factory>, origin: "Literal['builtin', 'library']" = 'builtin', parameters: 'Mapping[str, Any]' = <factory>, previous: 'Mapping[str, str]' = <factory>, at: 'Mapping[str, tuple[str, str \| None]]' = <factory>, live: 'Mapping[str, str]' = <factory>, sequences: 'Mapping[str, tuple[tuple[str, Any], ...]]' = <factory>, freeze: 'str \| None' = None, freeze_names: 'Mapping[str, str]' = <factory>, note: 'Any' = None, source: 'tuple[str, ...]' = ()) -> None` | One recipe step: an algorithm, what it reads and its parameters, and the slots it writes. |
| `kata.core.recipe.Use` | `Use(id: 'str', recipe: 'str', version: 'int' = 1, sha256: 'str' = '', parameters: 'Mapping[str, Any]' = <factory>, prefix: 'str' = '', outer: 'Mapping[str, str]' = <factory>, changes: 'tuple[Mapping[str, Any], ...]' = (), source: 'tuple[str, ...]' = ()) -> None` | Reuse a preset with changes: a shared recipe as one entry, with steps removed, replaced, added or revised. |
| `Character.step` | `step(found: 'Algorithm \| asset.Asset', writes: 'str \| Mapping[str, str]', *, id: 'str \| None' = None, note: 'Any' = None, **arguments: 'Any') -> 'Step'` | Create a step without running it, for `apply_steps` or `insert`, from an algorithm or `library.get(id)`. |
| `Character.apply` | `apply(found: 'Algorithm \| asset.Asset', writes: 'str \| Mapping[str, str]', *, id: 'str \| None' = None, note: 'Any' = None, **arguments: 'Any') -> 'Character'` | Run a tool on a character: add a step that calls `found`, and get the changed character with a receipt. |
| `Character.apply_steps` | `apply_steps(steps: 'Iterable[StepSpec]') -> 'Character'` | Run several operations in one go: add many steps with a single evaluation and receipt. |
| `Character.revise` | `revise(id: 'str \| Mapping[str, Mapping[str, Any]]', **parameters: 'Any') -> 'Character'` | Change the parameters of an earlier step; what depends on it is made again. Several at once as a mapping: |
| `Character.replace` | `replace(id: 'str', found: 'Algorithm \| asset.Asset', writes: 'str \| Mapping[str, str] \| None' = None, *, note: 'Any' = Ellipsis, **arguments: 'Any') -> 'Character'` | Swap a step or use for another one in the same place, with the same `id`. |
| `Character.insert` | `insert(found: 'Algorithm \| asset.Asset', writes: 'str \| Mapping[str, str] \| None' = None, *, before: 'str \| None' = None, after: 'str \| None' = None, id: 'str \| None' = None, note: 'Any' = None, **arguments: 'Any') -> 'Character'` | Add a step or shared-recipe use in the middle of the recipe, `before` or `after` an existing entry. |
| `Character.remove` | `remove(id: 'str') -> 'Character'` | Delete a step or use from the recipe of a character, as to undo one edit and keep the later ones. |
| `Character.move` | `move(id: 'str', *, before: 'str \| None' = None) -> 'Character'` | Change the order of steps: put one before another entry, or at the end. |
| `Character.at` | `at(step: 'str') -> 'Character'` | Go back to an earlier state: the character as it was after `step`. |
| `Character.changed` | `changed(changed: 'Recipe', *, op: 'str' = 'changed', **summary: 'Any') -> 'Character'` | Apply a whole edited recipe to a character, with a receipt of the difference; raises if it cannot build. |
| `Character.report` | `report(step_id: 'str') -> 'dict[str, Any] \| None'` | Read what one step reported: what it measured and warned about. None when that step returns none. |
| `Character.reports` | `@property reports -> dict[str, dict[str, Any]]` | Read the numbers and reports of every step at once, by step id in recipe order (pending steps have none). |
| `Character.warnings` | `@property warnings -> tuple[str, ...]` | List any warnings on the character as it is now: what its steps noticed about results still in a slot. |
| `Character.earlier_warnings` | `@property earlier_warnings -> dict[str, dict[str, list[str]]]` | List old problems that later edits may have fixed: `{warning: {slot: [steps that wrote it since]}}`. |
| `Character.trace` | `trace(slot: 'str', point_ids: 'Iterable[int]', *, follow_inputs: 'bool' = True) -> 'list[str]'` | Find which steps made or moved given points: each step once, in recipe order, with those before it. |
| `Character.trace_details` | `trace_details(slot: 'str', point_ids: 'Iterable[int]', *, follow_inputs: 'bool' = True) -> 'list[tuple[str, str, tuple[str, ...]]]'` | As `trace`, also with the slot and the place in your code: (slot, step ID, source locations) for each. |
| `Character.to_dot` | `to_dot(*, name: 'str' = 'recipe') -> 'str'` | Draw a diagram of the recipe, which step feeds which, as Graphviz DOT text. |
| `Character.plan` | `plan(changed: 'Recipe') -> 'list[str]'` | Tell which steps would rerun if you change something, before you wait for it: those of another recipe. |
| `Character.freeze` | `freeze(id: 'str', value: 'value.Value \| dict[str, value.Value] \| None' = None, *, note: 'Any' = None) -> 'Character'` | Lock the result of a step so that it is not recomputed, or give a pending step its `value`. |
| `Character.unfreeze` | `unfreeze(id: 'str') -> 'Character'` | Let a frozen step be computed again: it goes by its algorithm, or is pending without its code. |
| `Character.share` | `share(id: 'str', recipe: 'Recipe \| None' = None, *, outer: 'Mapping[str, Mapping[str, Any]] \| None' = None, parameters: 'Mapping[str, Mapping[str, Any]] \| None' = None, include_frozen: 'bool' = False, **about: 'Any') -> 'asset.Asset'` | Save the steps of a character as a preset for other characters: a shared recipe in the Library. |
| `Character.use` | `use(shared: 'asset.Asset', *, id: 'str \| None' = None, prefix: 'str' = '', outer: 'Mapping[str, str] \| None' = None, **parameters: 'Any') -> 'Character'` | Reuse a preset: append a use of a shared recipe from the Library. |
| `Character.writers` | `writers(slot: 'str') -> 'list[str]'` | Tell which steps write or edit a slot, in order. |
| `Character.attributes` | `attributes(slot: 'str') -> 'dict[str, dict[str, Any]]'` | List the attribute columns of a mesh or other slot: element, type and rows of each. |
| `Character.steps` | `@property steps -> tuple[Step, ...]` | List everything that was done to build a character: all steps in order, with shared recipes expanded. |
| `Character.sources` | `@property sources -> dict[str, tuple[str, ...]]` | Tell which line of your script made each step (`step id -> (file:line, ...)`), where recorded. |
| `Character.values` | `@property values -> Mapping[str, Value]` | Get all meshes and other results of a character: every slot and its value. |
| `Character.pending` | `@property pending -> list[str]` | Tell which steps could not run and were skipped: code or an asset is missing here, and no value was given. |
| `Character.parts` | `@property parts -> dict[str, list[dict[str, Any]]]` | List the parts of a character: each slot that holds a mesh, and the assets its steps name. |
| `Character.made_into` | `@property made_into -> dict[str, dict[str, str]]` | Tell which slots were derived from which, to find leftovers: `{slot: {slot made from it: step id}}`. |
| `Character.making` | `making(slot: 'str') -> 'Iterator[evaluate.Making]'` | Tell how a mesh or other slot was made, last step first: each that wrote it, with calls for its values. |
| `Character.connections` | `@property connections -> list[dict[str, Any]]` | Tell which parts depend live on others: each step that reads another slot live, what it writes and reads. |

## Algorithms & Queries by Module

Each built-in algorithm or query is imported directly from its module and can be inspected with `kata.spec(id)`.

### `kata.algorithms.anatomy`

Measure a body or head, and give an imported character standard names. Import via `from kata.algorithms.anatomy import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `anatomy` | query | Measure a body or head, as how long its legs are for its height: landmarks, proportions, sections, girths. | — |
| `annotate` | query | Prepare an imported character: standard names for its joints, parts, landmarks and expressions. | — |

### `kata.algorithms.body`

Change body proportions, shape muscles, fit bones inside the body, check its open ends. Import via `from kata.algorithms.body import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `body_proportion` | step | Change body proportions: longer legs, wider shoulders, a slimmer waist, with skeleton, muscles and skin together. | `cuff_mode: Literal['rigid', 'fixed']` |
| `cuff_check` | query | Check whether neck, wrist and ankle openings match, to swap heads, hands and feet: counts, flatness, symmetry. | `symmetry_axis: Literal['x', 'y', 'z']` |
| `muscle_profile` | step | Shape the bulge of a muscle along its length: thicker, flatter, a bigger belly. Its ends stay in place. | — |
| `muscle_shape` | step | Make a muscle, such as a biceps, taper towards the two places where it attaches. | — |
| `structure_align` | step | Move bones and muscles to where the joints are now, inside the skin: each bone with its muscles. | — |

### `kata.algorithms.connect`

Fasten parts to others and carry them along: muscles on bones, buttons on a shirt. Import via `from kata.algorithms.connect import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `bind` | step | Fasten a part to what it sits on, as a muscle to bones or a button to a shirt, for `follow` to carry it along. | `BindConnectionSpec.weight: (float \| Sequence[float]) [0, 1]`, `BindCoverSpec.reach_m: float > 0`, `BindCoverSpec.fat_m: float >= 0`, `BindCoverSpec.smooth: int >= 0`, `BindMeetSpec.at: float [0, 1]`, `BindMeetSpec.gap_m: float finite`, `BindMeetSpec.fade_m: float >= 0` |
| `follow` | step | Make a part move with what `bind` fastened it to, such as a trim with the cloth, after that has changed. | — |

### `kata.algorithms.curve`

Style hair strands and other curves: braid, curl, clump, tie, smooth, resample. Import via `from kata.algorithms.curve import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `align_normal` | step | Turn hair strands to face away from the head, flat at the root and free towards the tip. | `min_inner_clearance_m: float >= 0 \| None`, `max_outer_clearance_m: float >= 0 \| None` |
| `clump` | step | Clump hair strands into tufts that meet at the tips, at several levels. | `clump_count: int >= 1 \| None`, `twist_deg: float finite`, `crossover_rate: float [0, 1]`, `seed: int [0, 18446744073709551615]` |
| `curl_noise_3d` | query | Get swirling noise vectors at given points, for messy hair or a flowing look. | `kind: Literal['perlin', 'simplex', 'cellular', 'value']`, `seed: int [-2147483648, 2147483647]`, `frequency: float > 0`, `octaves: int >= 1`, `lacunarity: float > 0`, `gain: float >= 0` |
| `curve_braid` | step | Braid hair: weave strands along a curve into a plait, a fishtail, a French braid or a rope twist. | `pattern: Literal['three_strand', 'fishtail', 'french', 'dutch', 'rope_twist', 'four_strand_flat', 'four_strand_round']`, `crossings: float > 0 \| None`, `width_m: float > 0 \| None`, `depth_m: float > 0 \| None`, `taper: float [0, 1]`, `start_u: float [0, 1]`, `end_u: float [0, 1]`, `samples: int >= 4 \| None`, `strand_width_scale: float > 0`, `feed_pairs: int >= 0`, `feed_end_u: float (0, 1] \| None`, `tightness: float [0, 1]`, `strand_bank_deg: float [-85, 85]`, `flatten_ratio: float (0, 1] \| None`, `seat_clearance_m: float >= 0` |
| `curve_clump_bundle` | step | Thicken each hair guide into a lock of several blades: a main one, side blades and thin ones below. | `flank_count: int >= 0`, `flank_spread_scale: float >= 0`, `flank_width_scale: float > 0`, `flank_length_stagger: float [0, 0.8]`, `flank_phase_jitter: float [0, 1]`, `flank_tip_splay: float >= 0`, `liner_count: int >= 0`, `liner_offset_m: float >= 0`, `liner_width_scale: float > 0`, `detail_count: int >= 0`, `detail_curl_amplitude_m: float >= 0`, `detail_curl_frequency: float > 0`, `detail_width_scale: float > 0`, `asymmetry: float [0, 1]`, `seed: int [-2147483648, 2147483647]` |
| `curve_curvature` | query | Find kinks and sharp bends in hair guides and other curves. | — |
| `curve_fair` | step | Smooth curves and hair guides: take out kinks and wobbles without changing the overall flow. | `smooth: float >= 0`, `laplacian_weight: float >= 0 \| None`, `biharmonic_weight: float >= 0 \| None`, `transport: Literal['rmf', 'none']` |
| `curve_field_deform` | step | Bend hair strands or curves together with wind, waves, gravity, swirls or noise. | `wave_amplitude: float finite`, `wave_frequency: float finite`, `wave_direction: tuple[float, float, float] finite`, `wave_axis: tuple[float, float, float] finite`, `wave_phase: float finite`, `curl_amplitude: float finite`, `curl_frequency: float finite`, `curl_seed: int [-2147483648, 2147483647]`, `curl_octaves: int [-2147483648, 2147483647]`, `curl_lacunarity: float finite`, `curl_gain: float finite`, `curl_kind: Literal['perlin', 'simplex', 'cellular', 'value']`, `vortex_angle_deg: float finite`, `vortex_origin: tuple[float, float, float] finite`, `vortex_axis: tuple[float, float, float] finite`, `vortex_falloff_m: float > 0 \| None`, `gravity: (float \| tuple[float, float, float]) finite`, `radial_expand: float finite`, `radial_origin: tuple[float, float, float] finite`, `start_u: float finite`, `end_u: float finite`, `envelope_power: float > 0`, `transport: Literal['rmf', 'none']` |
| `curve_gather` | step | Gather hair into a ponytail, pigtails or a tied bundle. | `center: tuple[float, float, float] finite`, `axis: tuple[float, float, float] finite \| None`, `cinch_mode: Literal['u_norm', 'plane']`, `radius_m: float >= 0`, `gather_u: float [0, 1]`, `width_before: float > 0`, `width_after: float > 0`, `strength: float [0, 1]`, `flare: float finite`, `min_clearance_m: float >= 0` |
| `curve_helix` | step | Curl hair: turn strands into ringlets, drill curls or spirals. | `radius_m: (float \| Sequence[float]) >= 0`, `turns: float finite`, `pitch_m: float > 0 \| None`, `eccentricity: float [0, 1]`, `phase_deg: float finite`, `spatial_phase: float finite`, `taper: float [0, 1]`, `taper_power: float > 0`, `start_u: float [0, 1]`, `end_u: float [0, 1]`, `ramp_u: float >= 0`, `handedness: float finite`, `strands: int >= 1`, `strand_phase_offset_deg: float finite \| None`, `strand_radius_scale: (float \| Sequence[float]) > 0 \| None`, `normal_mode: Optional[Literal['cone_tangent', 'outward', 'rmf']]`, `ribbon_bank_deg: float [-180, 180]` |
| `curve_indent_by_collider` | step | Press hair in where a headband, hat, ribbon or strap sits on it. | `min_surface_clearance_m: float >= 0`, `presser_clearance_m: float >= 0`, `band_falloff_m: float > 0`, `thickness_compress: float [0, 1]`, `shoulder_bulge: float >= 0`, `transport: Literal['rmf', 'none']` |
| `curve_knot` | step | Make a ribbon bow, a rosette, a knot or a hair bun from curves. | `pattern: Literal['rosette', 'figure_eight', 'torus_coil', 'folded_bun']`, `center: tuple[float, float, float] finite`, `axis: tuple[float, float, float] finite \| None`, `up: tuple[float, float, float] finite \| None`, `radius_m: float > 0`, `lobes: int >= 1`, `layers: int >= 1`, `turns: float > 0`, `samples: int >= 8`, `width_m: float > 0`, `thickness_m: float > 0`, `tuck_center: float [0, 0.9]`, `overlap_lift_m: float >= 0`, `ribbon_roll_deg: float [-85, 85]`, `tilt_deg: float [-60, 60]`, `seat_offset_m: float >= 0` |
| `curve_resample` | step | Give a hair curve or strand more points, or fewer, evenly spaced along it or closer together in the bends. | `step_m: float > 0 \| None`, `count: int >= 2 \| None`, `curvature_weight: float >= 0`, `max_turn_deg: float (0, 180) \| None`, `interpolation: Literal['linear', 'catmull_rom', 'cubic_bspline']` |
| `curve_resolve_overlap` | step | Push hair strands apart where they run through each other. | `min_clearance_m: float >= 0`, `min_surface_clearance_m: float >= 0`, `radius_mode: Literal['thickness', 'width', 'anisotropic']`, `iterations: int >= 1`, `stiffness: float (0, 1]`, `root_pin_u: float [0, 1]`, `root_fade_u: float [0, 1]`, `max_push_m: float > 0 \| None`, `convergence_tol_m: float >= 0`, `transport: Literal['rmf', 'none']` |
| `curve_sub_strands` | step | Add thin flyaway strands beside each hair guide, for more detail. | `count: int >= 1`, `width_scale: float > 0`, `thickness_scale: float >= 0`, `lateral_offset_m: float >= 0 \| None`, `normal_offset_m: float finite`, `jitter_amplitude_m: float >= 0`, `jitter_frequency: float finite`, `root_taper: float > 0`, `tip_taper: float >= 0`, `seed: int [-2147483648, 2147483647]` |
| `curve_wrap_surface` | step | Wind ribbons, straps or strands around a leg, an arm or another part. | `strands: int >= 1`, `turns: float > 0`, `samples: int >= 4`, `axis: tuple[float, float, float] finite \| None`, `origin: tuple[float, float, float] finite \| None`, `clearance_m: float >= 0`, `width_m: float > 0`, `thickness_m: float > 0`, `start_latitude_deg: float (-89, 89)`, `end_latitude_deg: float (-89, 89)`, `phase_deg: float finite`, `handedness: float finite`, `layer_step_m: float >= 0`, `tuck_depth_m: float >= 0`, `tuck_u: float (0, 0.5]` |
| `interpolate_guides` | step | Fill in many hair strands between a few guide curves. | `k: int >= 1`, `length_jitter: float [0, 1)`, `seed: int [0, 18446744073709551615]` |

### `kata.algorithms.deform`

Bend, warp and re-pose meshes, lay parts on surfaces, stop clothes from clipping. Import via `from kata.algorithms.deform import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `cage_bind` | step | Tie a detailed mesh to a simpler cage around it, so that `cage_deform` can move it with that cage. | `method: Literal['auto', 'tet', 'mvc', 'green', 'surface']`, `exterior: Literal['rigid', 'affine']` |
| `cage_deform` | step | Move a detailed mesh with its simpler cage, as to take the result of a simulation over to the final mesh. | `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `deform` | step | Bend or reshape a mesh by a field from `deform_field`. Normals, morphs and the rest shape come along. | `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `deform_field` | step | Describe a soft deformation, as moving or turning a few handles with falloff, for `deform` to apply to any part. | `controls: Mapping[str, float] finite \| None` |
| `deform_residual` | step | Add the rest of a deformation to a part that already follows its supports, without applying it twice. | `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `deform_skeleton` | step | Refit the bones after a mesh was reshaped: move them along with the body they belong to. | `tolerance: float >= 0` |
| `displace` | step | Move every point of a mesh by an array of offsets in meters that you have worked out yourself. | `transport: Literal['surface', 'vertex']`, `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `displace_points` | query | Preview where points would land under a `deform_field`, without moving anything. | — |
| `envelope_relief` | step | Let the shape of what lies beneath show through clothes, as a body or a belt under cloth. | `thickness_m: float >= 0`, `reach_m: float > 0`, `blend_m: float >= 0`, `smooth_radius_m: float >= 0`, `bending_weight: float [0, 1]`, `relief_strength: float >= 0`, `preserve_silhouette: float [0, 1]`, `silhouette_radius_m: float > 0 \| None`, `inward_scale: float >= 0`, `max_outward_m: float >= 0 \| None`, `max_inward_m: float >= 0 \| None`, `min_clearance_m: float >= 0 \| None`, `ReliefGroup.thickness_m: float >= 0`, `ReliefGroup.reach_m: float > 0`, `ReliefGroup.blend_m: float >= 0`, `ReliefGroup.smooth_radius_m: float >= 0`, `ReliefGroup.bending_weight: float [0, 1]`, `ReliefGroup.relief_strength: float >= 0`, `ReliefGroup.preserve_silhouette: float [0, 1]`, `ReliefGroup.silhouette_radius_m: float > 0 \| None`, `ReliefGroup.inward_scale: float >= 0`, `ReliefGroup.weight: float >= 0` |
| `geodesic_weights` | query | Get smooth falloff weights round regions or points, measured along the surface, one column for each handle. | `mode: Literal['harmonic', 'voronoi']`, `geodesic_band_m: float > 0 \| None` |
| `harmonic_pose` | step | Pose a mesh that has no skeleton: turn or move chosen regions, and the rest bends smoothly in between. | `mode: Literal['harmonic', 'voronoi']`, `geodesic_band_m: float > 0 \| None` |
| `patch_sculpt` | step | Raise a long fold or ridge on a strip of quads, as the crest of a wave in cloth or hair. | `window: tuple[float, float, float, float] [0, 1]`, `radii: tuple[float, float] > 0`, `peak: tuple[float, float] finite`, `edge: Optional[Literal['left', 'right']]`, `height: float finite`, `slide: float finite`, `twist_deg: float finite`, `normal_mode: Literal['row', 'surface']`, `domain: tuple[float, float] [0, 1]` |
| `rbf_warp` | step | Stretch a mesh or skeleton to match another by pairs of points: landmarks land in place, the rest follows. | `kernel: Literal['thin_plate', 'biharmonic', 'wendland']`, `smoothing: float >= 0`, `support_radius: float > 0 \| None` |
| `resolve_clearance` | step | Stop clothes or hair from going into the body or clipping the skin: push them out, report what still crosses. | `clearance_m: float >= 0`, `falloff_m: float >= 0`, `smooth_iters: int >= 0`, `max_shift_m: float > 0 \| None` |
| `surface_conform` | step | Press or shrink-wrap a part onto a surface, such as a collar or belt: chosen points touch, the rest follows. | `falloff: Literal['arap', 'poisson', 'harmonic']`, `falloff_m: float > 0 \| None`, `iterations: int >= 0`, `transport: Literal['surface', 'vertex']`, `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `surface_relax` | step | Even out the quads of a mesh, smooth its topology without leaving the surface, or lay it closer to a target. | `iterations: int >= 0`, `step: float [0, 1]`, `mode: Literal['laplacian', 'equalize', 'isotropic']`, `max_aspect: float >= 1`, `corner_angle_deg: float [0, 180]`, `boundary: Literal['fix', 'slide', 'free']`, `max_slide_m: float > 0 \| None`, `min_normal_dot: float [-1, 1]`, `transport: Literal['surface', 'vertex']`, `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `transfer_morphs` | step | Move blendshapes to a reshaped face: take visemes, blinks and other morphs over to another shape of the mesh. | `regularization: float >= 0`, `zero_threshold: float >= 0` |

### `kata.algorithms.expression`

Facial expressions as morphs: make, mix and check them. Import via `from kata.algorithms.expression import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `expression_bind` | step | Create facial expressions, such as a smile or anger, as morphs: from curves, regions and other morphs. | `iterations: int >= 0` |
| `expression_check` | query | Check whether blendshapes break the face: faces that flip over, and bad combinations. | `extra: Mapping[str, Mapping[str, float]] finite \| None` |
| `expression_mix` | step | Combine morphs, visemes and joint turns into a named expression control, such as half a smile with a blink. | `mixes: Mapping[str, Mapping[str, float]] finite \| None` |

### `kata.algorithms.face`

Eyes, eyelids, gaze, brows, mouth, teeth and tongue. Import via `from kata.algorithms.face import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `brow_rig` | step | Make a face raise, lower and frown its brows, and lift its cheeks, while the eye rims stay still. | — |
| `eye_fit` | query | Trace an eye from a drawing or concept art, to build that eye: lids traced in pixels, and boxes around its parts. | — |
| `eye_gaze` | step | Make the eyes look left, right, up, down or at a point, blink and smile, and take the lids along. | `yaw: float finite`, `pitch: float finite`, `blink: (float \| tuple[float, float]) [0, 1]`, `mix: Mapping[str, float] finite \| None`, `forward_axis: tuple[float, float, float] finite`, `target: tuple[float, float, float] finite \| None`, `pitch_scale_deg: float > 0 \| None` |
| `eye_layers` | step | Build an eye in layers behind the lids: white, iris, pupil, highlight, cornea, inner lid, shadow. | — |
| `eye_rig` | step | Make the eyelids blink, smile and follow the gaze, and give the face joints for the eyes. | — |
| `face_measure` | query | Measure a rigged face: how far eyes and mouth open, and how far the iris travels. | `pitch_deg: float finite \| None` |
| `mouth_layers` | step | Build the inside of the mouth: teeth, tongue and the cavity behind the lips. | — |
| `mouth_rig` | step | Make the mouth open and talk: seal the lips at rest and make visemes and mouth expressions as morphs. | — |

### `kata.algorithms.garment`

Clothes from sewing patterns: panels, seams, pleats, fabric, lining, fit. Import via `from kata.algorithms.garment import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `draft_from_body` | step | Make fitted clothes from the body: copy an area of skin as panels with flat sewing patterns. | `offset_m: (float \| Mapping[str, float]) > 0`, `ease: (float \| Sequence[float]) > 0`, `smooth_iters: int >= 0` |
| `garment_align` | step | Move, turn and scale a garment or hat as a whole so that its markers meet places on the body. | — |
| `garment_assemble` | step | Sew a garment from flat pattern panels that you place round the body: seams, pleats, gathers, elastic. | — |
| `garment_fold` | step | Press folds or creases into cloth along lines drawn in its UV space. | — |
| `garment_measure` | query | Check the fit of a garment: where the cloth is stretched or tight, crosses itself, or is in the body. | — |
| `garment_prepare_soft` | step | Set the fabric of a garment for `soft_solve`, which drapes it: stretch, bending, weight, pleats, elastic cords. | `gravity: tuple[float, float, float] finite`, `guide_n_m: float >= 0`, `thickness_m: float >= 0 \| None` |
| `garment_seam_anchors` | query | Pick points along a seam, by a share of its length, to attach a button, lace or trim there. | — |
| `garment_shell` | step | Give finished cloth thickness: add a lining inside and a rim. The outer sheet keeps its point and face IDs. | `thickness_m: float >= 0` |
| `panel_curves` | query | Read draped panels back as editable vertical lines, keeping sewn edges together. | — |

### `kata.algorithms.hair`

Hair meshes from guide curves: locks, caps that split into locks, flat pieces. Import via `from kata.algorithms.hair import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `hair_canopy` | step | Make a smooth hair cap over the head that splits into separate locks lower down, as for a bob or bangs. | `split_u: (float \| Sequence[float]) (0, 1)`, `flute_depth: (float \| Sequence[float \| Sequence[float]] \| Mapping[str \| int, float \| Sequence[float]]) [0, 1]`, `seam_depth_m: float >= 0 \| None`, `section: Literal['flat', 'crescent', 'diamond', 'blade', 'm_ridge', 'wedge']`, `grooves: int [0, 4]`, `groove_depth: float [0, 1]`, `groove_open_u: float [0, 1]`, `tip: Optional[Literal['welded_point', 'quad_chisel', 'blunt_cap']]`, `tip_width: float [0, 1] \| None`, `tip_thickness: float [0, 1] \| None`, `taper_from: float [0, 1) \| None`, `root_flatness: float [0, 1]`, `cut_tip: Literal['feathered', 'blunt']`, `max_turn_deg: float (0, 180) \| None`, `root_thickness_floor: float [0, 1]`, `uv_pad: float [0, 0.45)`, `uv_layout: Literal['single_row', 'atlas_rows', 'shared_slots']`, `uv_density: Literal['area', 'equal']`, `uv_slots: int >= 1`, `release_aspect: float > 0`, `release_rings: int [1, 64]`, `custom_section: Sequence[Sequence[float]] finite \| None`, `custom_creases: Sequence[int] >= 0 \| None` |
| `hair_cards` | step | Make hair: turn guide curves into solid anime locks with a section shape, tips and UVs. | `section: Literal['flat', 'crescent', 'diamond', 'blade', 'm_ridge', 'wedge']`, `grooves: int [0, 4]`, `groove_depth: float [0, 1]`, `groove_open_u: float [0, 1]`, `tip: Optional[Literal['welded_point', 'quad_chisel', 'blunt_cap']]`, `tip_width: float [0, 1] \| None`, `tip_thickness: float [0, 1] \| None`, `taper_from: float [0, 1) \| None`, `root_flatness: float [0, 1]`, `cut_tip: Literal['feathered', 'blunt']`, `max_turn_deg: float (0, 180) \| None`, `root_thickness_floor: float [0, 1]`, `uv_pad: float [0, 0.45)`, `uv_layout: Literal['single_row', 'atlas_rows', 'shared_slots']`, `uv_density: Literal['area', 'equal']`, `uv_slots: int >= 1`, `release_aspect: float > 0`, `release_rings: int [1, 64]`, `custom_section: Sequence[Sequence[float]] finite \| None`, `custom_creases: Sequence[int] >= 0 \| None` |
| `hair_guides` | step | Draw hair by its center lines: named guide curves with points, width and twist, for bangs, side locks, back. | — |
| `hair_sheet` | step | Make a lock or flat piece of hair between a left and a right edge curve, with or without a third for its crest. | `section: Literal['flat', 'crescent', 'diamond', 'blade', 'm_ridge', 'wedge']`, `tip: Literal['welded_point', 'quad_chisel', 'blunt_cap']`, `thickness_m: float >= 0 \| None`, `root_flatness: float [0, 1]`, `root_thickness_floor: float [0, 1]`, `samples: int >= 2 \| None`, `uv_pad: float [0, 0.45)`, `uv_layout: Literal['single_row', 'atlas_rows', 'shared_slots']`, `uv_density: Literal['area', 'equal']`, `uv_slots: int >= 1`, `custom_section: Sequence[Sequence[float]] finite \| None`, `custom_creases: Sequence[int] >= 0 \| None` |

### `kata.algorithms.layer`

Lashes, brows, eyeliner and trims drawn on a surface, and parts that sit on it. Import via `from kata.algorithms.layer import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `layer_seat` | step | Set a hard part, such as a button, badge or hair clip, on a surface. | `axis: tuple[float, float, float] finite`, `clearance: float finite`, `tolerance: float >= 0` |
| `layer_strip` | step | Draw eyelashes, eyeliner, an eyelid crease, brows, lips or a trim as strokes on a surface. | `lift_m: float >= 0`, `spacing_m: float > 0`, `Stroke.width: (float \| Sequence[float]) >= 0 \| None`, `Stroke.depth: (float \| Sequence[float]) >= 0 \| None`, `Stroke.rear_share: float [0, 1]`, `Stroke.bevel: float [0, 1]`, `Stroke.under: float [0, 1]`, `Stroke.lift_m: float >= 0`, `Stroke.uv: Sequence[float] finite \| None` |
| `layer_transfer` | step | Make a thin layer, such as lashes, brows or makeup, move with the skin below: copy weights and morphs from it. | — |

### `kata.algorithms.mesh`

Combine, cut, mirror, weld, name and check meshes; find crossings, holes and loose pieces. Import via `from kata.algorithms.mesh import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `boundary_loops` | query | Find the holes and open edges of a mesh: point IDs of each loop, in order. UV seams are not counted. | — |
| `cap_holes` | step | Fill the holes of a mesh: close every open boundary loop with triangles. | — |
| `combine` | step | Join meshes into one: attach a head, hands or other parts to a body and weld their open rims. | `weld_tolerance_m: float >= 0 \| None` |
| `cull_faces` | step | Delete the faces that nobody sees, such as skin hidden under clothes. | `mode: Literal['visibility', 'rays', 'inside']`, `clearance_m: float finite`, `max_distance_m: float >= 0 \| None`, `cone_deg: float [0, 90) \| None`, `coverage: float (0, 1]`, `margin_rings: int >= 0` |
| `extract_faces` | step | Take a part off or out of a mesh: chosen faces, loose pieces, one side of a seam, or a part welded on before. | `pieces: (int \| Sequence[int]) >= 0 \| None` |
| `flip_caps` | step | Fix bad thin triangles: flip the edges of slivers (caps). The report names those that it has to leave. | — |
| `flip_faces` | step | Turn inside-out faces the right way round: reverse their winding and flip their normals. | — |
| `intersecting_faces` | query | Find where a mesh passes through itself or through another one: pairs of face IDs, each pair once. | `touch: float finite \| None` |
| `intersecting_faces_diff` | query | Tell which self-intersections or other crossings of a mesh an edit added and which it removed. | `touch: float finite \| None` |
| `intersecting_pairs` | query | Find which parts intersect each other and where panels cross, in one call. | `touch: float >= 0 \| None`, `max_pairs: int >= 0` |
| `locate` | query | Tell what place on the model face IDs mean, and how to look at it: for the IDs from a report or a query. | — |
| `mirror` | step | Make the other side from one: a right hand, foot, eye, ear or sleeve from the left, with its skeleton and names. | `axis: Literal['x', 'y', 'z']`, `uv_mode: Literal['flip', 'offset_u', 'keep']` |
| `pieces` | query | List the loose pieces of a mesh (connected components), the largest first. | — |
| `ray_hits` | query | Shoot rays at a mesh (raycast) and get where they hit, as to find the surface in front of a point. | — |
| `repetition_report` | query | Measure whether repeated parts, such as pleats, locks or teeth, are even: spacing, width and turn of each. | `flat_eps: float >= 0`, `samples: int >= 2` |
| `seam_check` | query | Check whether two open borders will weld cleanly: gaps, normals, UVs, weights. | `tolerance_m: float finite`, `expected_open_loops: int >= 0 \| None` |
| `seam_sync` | step | Close the gap or step where two parts meet, as at a neck or wrist, by moving only one of them to the other. | `position_blend: float [0, 1]`, `transition_rings: int >= 0`, `max_distance_m: float >= 0` |
| `set_deliver` | step | Leave a part out of exported files, such as a helper mesh (`False`), or mark it as finished (`True`). | — |
| `set_landmarks` | step | Name places on a mesh, such as the chin or the tip of the nose, by point ID, name or nearest position. | — |
| `sheets` | step | Turn grids of points that you computed into one mesh. | — |
| `stitch_seam` | step | Weld a part onto another along their open edges, as a hand to an arm, with matching normals, weights, UVs. | `align: Literal['similarity', 'rigid', 'none']`, `mode: Literal['weld', 'keep_split']`, `balance: float [0, 1]`, `normal_mode: Literal['average', 'host', 'part']`, `skin_mode: Literal['blend', 'host', 'part']`, `transition_rings: int >= 0` |
| `symmetry_map` | query | Find the twin of each point on the other side of a mesh, and check whether the mesh is symmetric. | `axis: Literal['x', 'y', 'z']`, `center: float finite`, `tolerance_m: float > 0` |
| `tag_region` | step | Name a group of faces or a line of edges (a region, like a vertex group), for later steps to take by name. | — |
| `vertex_normals` | query | Get one smooth normal per vertex as an array, the same on both sides of a seam. | — |
| `weld` | step | Merge duplicate vertices: points at the same place become one, which also closes split seams. | `grid_m: float > 0 \| None` |

### `kata.algorithms.rig`

Skeletons: add, join, pose and retarget bones, springs, colliders, helper and twist bones. Import via `from kata.algorithms.rig import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `append_chains` | step | Make a skeleton or add bones to one: named chains of joints for a body, fingers, hair, a tail or a skirt. | — |
| `attach_joints` | step | Join two skeletons: hang the bones of one, such as a head rig, below a joint of the other. | `overlap: Literal['refuse', 'merge', 'replace']` |
| `cluster_chains` | step | Choose which locks of hair, ribbons or parts of a skirt move, and make a chain of bones for each. | `symmetry_axis: Optional[Literal['x', 'y', 'z']]` |
| `eval_pose_driver` | step | Get what a pose driver from `fit_pose_driver` does in a pose: helper joint transforms and morph weights. | `space: Literal['model', 'local']`, `controls: Mapping[str, float] finite \| None` |
| `fit_colliders` | step | Keep hair and skirts from entering the body when they bounce: spheres and capsules on its bones (colliders). | `kind: Literal['auto', 'sphere', 'capsule']`, `margin_m: float >= 0`, `max_colliders_per_joint: int >= 1`, `capsule_aspect: float > 1`, `min_weight: float [0, 1]`, `max_shrink_ratio: float [0, 1] \| None` |
| `fit_pose_driver` | step | Change the shape as a joint bends, such as a thicker thigh: morphs and helper bones driven by the pose. | `scalar_controls: Mapping[str, Mapping[str, float]] finite \| None`, `morph_weights: Mapping[str, Mapping[str, float]] finite \| None`, `kernel: Literal['wendland', 'thin_plate', 'multiquadric']`, `radius: float > 0 \| None`, `regularization: float >= 0` |
| `joint_frames` | query | Get where joints are in a pose, or solve how a limb reaches a target, without changing the skeleton. | — |
| `merge_drivers` | step | Keep the twist and roll drivers of the added bones when two skeletons were joined by `attach_joints`. | `overlap: Literal['refuse', 'merge', 'replace']` |
| `pose_rigid` | step | Move a prop or another hard part along with a bone, where it has no weights. | — |
| `pose_skeleton` | step | Pose a character: raise an arm or bend a joint by degrees, reach a target with a hand (IK), or take a pose. | `space: Literal['model', 'local']`, `Move.move: tuple[float, float, float] finite`, `Reach.at: tuple[float, float, float] finite`, `Reach.pole: tuple[float, float, float] finite`, `Reach.normal: tuple[float, float, float] finite` |
| `propose_helpers` | step | Suggest and add extra helper bones where bending looks bad, as at an elbow, knee or hip. | `max_helpers: int >= 1`, `min_error_m: float >= 0`, `symmetry_axis: Optional[Literal['x', 'y', 'z']]` |
| `prune_joints` | step | Remove unused bones: keep only the named joints, where they are in the model. | — |
| `rename_joints` | step | Rename bones to match an engine, VRM or Mixamo, without changing anything else. | — |
| `retarget` | step | Keep skin weights when the skeleton is simplified or swapped: move them to its joints, by name or a mapping. | — |
| `rig_pose` | step | Turn control values, such as for an eye or a finger, into joint turns and morph weights by coupling grids. | — |
| `rig_refit` | step | Fit a skeleton to another body: put each joint at the landmarks, centers or loops where it belongs. | — |
| `sheet_chains` | step | Add swinging bones to a skirt, a coat tail or a cape: chains of joints along its mesh, for `spring_bones`. | `chains: int >= 1`, `bones_per_chain: int >= 1`, `symmetry_axis: Literal['x', 'y', 'z']`, `start: float [0, 1)` |
| `spring_bones` | step | Make hair, skirts, ears or a tail sway, bounce and jiggle in a game engine: springs on chains of joints. | `stiffness_force: (float \| Sequence[float] \| Mapping[str, float \| Sequence[float]]) >= 0 \| None`, `drag_force: (float \| Sequence[float] \| Mapping[str, float \| Sequence[float]]) [0, 1] \| None`, `gravity_power: (float \| Sequence[float] \| Mapping[str, float \| Sequence[float]]) >= 0 \| None`, `gravity_dir: tuple[float, float, float] finite`, `hit_radius: (float \| Sequence[float] \| Mapping[str, float \| Sequence[float]]) >= 0 \| None` |
| `twist_chain` | step | Add twist bones, so that a forearm, upper arm or thigh does not collapse like a candy wrapper when it turns. | `count: int >= 1`, `axis: Optional[Literal['X', 'Y', 'Z']]`, `weights: Sequence[float] [0, 1] \| None`, `mode: Literal['distal', 'proximal']` |
| `world_matrices` | query | Get where each joint is in the model: its world matrix, in joint order. | — |

### `kata.algorithms.sculpt`

Soft selection, sculpt brushes and strokes along a curve. Import via `from kata.algorithms.sculpt import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `hold_points` | step | Keep chosen points or lines still, such as a wrist ring, while the rest of the mesh is reshaped. | — |
| `proximity_weights` | query | Select the points close to another mesh, or in a narrow gap, as between fingers or in a cloth fold. | `near_m: float >= 0`, `far_m: float > 0`, `exclude_hops: int >= 0`, `facing: Optional[Literal['opposing', 'any', 'same']]`, `falloff: Literal['smoothstep', 'cosine', 'linear']` |
| `sculpt` | step | Sculpt with a brush, as to puff up cheeks: grab, inflate, smooth, flatten, pinch or crease chosen points. | `scale: float finite`, `transport: Literal['surface', 'vertex']`, `CreaseBrushSpec.depth_m: float finite`, `CreaseBrushSpec.pinch: float finite`, `CreaseBrushSpec.toward: tuple[float, float, float] finite \| None`, `FlattenBrushSpec.normal: tuple[float, float, float] finite \| None`, `FlattenBrushSpec.through: tuple[float, float, float] finite \| None`, `PinchBrushSpec.strength: float finite`, `PinchBrushSpec.toward: tuple[float, float, float] finite \| None`, `SculptBrushSpec.grab: tuple[float, float, float] finite`, `SculptBrushSpec.inflate: float finite`, `SmoothBrushSpec.iterations: int >= 0`, `SmoothBrushSpec.strength: float finite`, `SoftSelectionSpec.at: tuple[float, float, float] finite`, `SoftSelectionSpec.extent: float > 0`, `SoftSelectionSpec.shape: tuple[float, float, float] finite`, `SoftSelectionSpec.axes: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] finite`, `SoftSelectionSpec.falloff: tuple[float, float] >= 0`, `SurfaceAnchorSpec.barycentric: tuple[float, float, float] finite` |
| `soft_select` | query | Select points with a soft falloff round a place, landmark or region, for `sculpt`; by stable point ID. | `at: tuple[float, float, float] finite \| None`, `extent: float > 0 \| None`, `shape: tuple[float, float, float] finite`, `axes: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] finite \| None`, `falloff: tuple[float, float] >= 0`, `SurfaceAnchorSpec.barycentric: tuple[float, float, float] finite` |
| `stroke` | step | Sculpt along a curve: a groove, ridge, fold or crease of a given width on a surface. | `brush: Literal['crease', 'pinch', 'inflate', 'flatten', 'smooth']`, `radius_m: float > 0`, `depth_m: float finite`, `pinch: float finite`, `strength: float finite`, `iterations: int >= 0`, `falloff: tuple[float, float] [0, 1]`, `taper: tuple[float, float] [0, 0.5]`, `distance: Literal['geodesic', 'euclidean']`, `transport: Literal['surface', 'vertex']` |

### `kata.algorithms.shading`

Materials, normals, toon face shading, outlines, ambient occlusion. Import via `from kata.algorithms.shading import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `assign_material` | step | Give a mesh, or chosen faces of it such as the sole of a shoe, a material of its own. | — |
| `bake_ao` | step | Bake ambient occlusion into the points: how much creases and covered places are darkened. | `rays: int >= 1`, `max_distance_m: float > 0`, `seed: int [0, 18446744073709551615]` |
| `material_from_mtlx` | step | Load a MaterialX material (`.mtlx` text), such as a leather preset from a Library. | — |
| `material_set` | step | Make or change a material: color, roughness, textures, toon shading, outline (`open_pbr`, `kata_toon`, `draw`). | — |
| `outline_normals` | step | Set the direction and width of the black outline of a toon shader, without gaps at hard edges. | `widths: (float \| Mapping[str, float] \| Sequence[float]) >= 0 \| None`, `z_offsets: (float \| Mapping[str, float] \| Sequence[float]) [-3.4028234663852886e+38, 3.4028234663852886e+38] \| None` |
| `recompute_normals` | step | Fix shading that looks faceted or wrong: recompute the normals, smooth or with hard edges above an angle. | `angle_deg: float [0, 180] \| None` |
| `transfer_proxy_normals` | step | Clean up anime shading on a face or hair, with no ugly nose shadow: take normals from a simpler shape. | `blend: float [0, 1]`, `blend_weight: (float \| Sequence[float]) [0, 1] \| None`, `smooth_iters: int >= 0`, `max_distance_m: float >= 0 \| None`, `falloff_m: float >= 0`, `radial_center: tuple[float, float, float] finite \| None`, `radial_axes: tuple[float, float, float] > 0 \| None`, `min_dot: float [-1, 1] \| None`, `min_dot_softness: float >= 0`, `crease_angle_deg: float [0, 180] \| None`, `flow_up_axis: tuple[float, float, float] finite` |

### `kata.algorithms.shape`

Move points, smooth, symmetrize, keep morphs, save and replay detail. Import via `from kata.algorithms.shape import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `apply_relief` | step | Put the fine detail saved by `capture_relief` back on the mesh after its shape has changed. | `weight: float finite`, `scale_mode: Literal['preserve', 'proportional']`, `transport: Optional[Literal['geodesic']]` |
| `capture_offset` | query | Save the difference between two shapes of a mesh, such as an edit made in Blender, to replay it with `offset`. | `match: Literal['auto', 'id', 'topology']` |
| `capture_relief` | step | Save the fine detail of a surface, such as wrinkles or carving, to put it back once the shape has changed. | `radius_m: float >= 0 \| None`, `smooth_iters: int >= 0 \| None`, `preserve_volume: float [0, 1]`, `boundary: Literal['fixed', 'free']`, `frame: Literal['tangent', 'normal', 'world']` |
| `fair` | step | Smooth a mesh or surface: take out bumps, dents, ripples and noise. | `radius_m: float >= 0 \| None`, `mode: Literal['cotangent', 'uniform']`, `relax: float [0, 1] \| None`, `preserve_volume: float [0, 1]`, `iterations: int >= 0`, `boundary: Literal['fixed', 'free']`, `transport: Literal['surface', 'vertex']` |
| `morph` | step | Save another shape of a mesh as a shape key (blendshape, morph), such as a viseme, a blink or a fist. | — |
| `offset` | step | Nudge chosen points by hand: each stable ID by its own distance in meters. | `frame: Literal['surface', 'world']`, `transport: Literal['surface', 'vertex']` |
| `place` | step | Apply point positions from a solver or a measurement: `result` holds the stable `id` and `position` of each. | — |
| `set_stiffness` | step | Keep areas rigid, such as buttons or a collar, while the rest deforms: from 0 (free) to 1 (rigid). | `value: float [0, 1]`, `near_m: float >= 0`, `far_m: float > 0`, `mode: Literal['replace', 'max', 'min', 'add']` |
| `symmetrize` | step | Make a mesh symmetric: both sides become the same, for positions, normals, morphs and the rest shape. | `axis: Literal['x', 'y', 'z']`, `center: float finite`, `source: Literal['average', 'positive', 'negative']`, `blend: float [0, 1]`, `tolerance_m: float > 0` |
| `transform` | step | Scale, rotate or move a whole mesh by a 4 by 4 matrix (row-major, applied to column vectors). | — |

### `kata.algorithms.simulate`

Simulate cloth and soft bodies, and show how springs of hair and skirts hang and swing. Import via `from kata.algorithms.simulate import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `measure_rest` | query | Measure how much volume a soft body encloses at rest, and its size, or explain why it has no volume. | — |
| `oriented_hinges` | step | Make a sheet resist folding in a simulation, and remember the angles at which it is folded now. | `bending_nm: float >= 0` |
| `soft_bindings` | step | Attach cloth or soft bodies to the body or to each other for `soft_solve`, fixed or sliding, by `bind` results. | `stiffness_n_m: float > 0`, `tolerance_m: float >= 0 \| None` |
| `soft_diagnostics` | query | Find out why a simulation went wrong: stretched, squashed or inverted places, lost volume, anchors that slipped. | `max_inverted_cells: int >= 0` |
| `soft_solve` | step | Simulate cloth, flesh and cords: drape a garment by the `gravity` you give, let soft parts press and rest. | `iterations: int [1, 4294967295]`, `tolerance_n: float > 0`, `cross_contact_mode: Literal['strict', 'ignore_rest_overlap']`, `pair_friction: Sequence[float] >= 0`, `gravity: tuple[float, float, float] finite`, `backend: Literal['auto', 'uipc', 'stark']`, `continuation_steps: (int \| Literal['auto']) [1, 4294967295]`, `threads: int [1, 4294967295] \| None`, `SoftAttachmentSpec.gaps_m: Sequence[float] finite`, `SoftAttachmentSpec.stiffness_n_m: float > 0`, `SoftAttachmentSpec.tolerance_m: float >= 0 \| None`, `SoftLinkSpec.rest_m: float >= 0`, `SoftLinkSpec.stiffness_n_m: float > 0`, `SoftSolverSpec.near_m: float > 0`, `SoftSolverSpec.min_gap_m: float > 0`, `SoftSolverSpec.attempts: int [1, 4294967295]`, `SoftSolverSpec.halvings: int [1, 4294967295]`, `SoftSolverSpec.timeout_s: float > 0`, `SoftSolverSpec.pin_stiffness_n_m: float > 0`, `SoftSolverSpec.pin_tolerance_m: float > 0 \| None`, `SoftSolverSpec.step_reach_m: float > 0`, `SoftSolverSpec.min_contact_stiffness: float > 0`, `SoftSolverSpec.max_contact_stiffness: float > 0`, `SoftSolverSpec.friction_stick_slide_threshold: float > 0` |
| `soft_state` | step | Continue a simulation from an earlier result, or start it from the current shape. | — |
| `soft_volumes` | step | Pass the tetrahedra of several solid soft bodies into one `soft_solve`. | — |
| `soften` | step | Make a mesh soft and squishy for `soft_solve`, such as a chest or cloth: store its material and rest shape. | — |
| `spring_settle` | step | Show how hair, ribbons or a skirt hang in a pose that is held: let the springs of the skeleton come to rest. | `dt: float > 0`, `max_steps: int >= 1`, `tolerance_m: float >= 0` |
| `spring_swing` | step | Show hair or a skirt in the middle of a motion, swinging behind, as in a quick turn of the head. | `over_s: float >= 0`, `at_s: float >= 0 \| None`, `dt: float > 0` |

### `kata.algorithms.skin`

Skin weights: bind, copy, smooth, paint, fit to poses, correct and measure. Import via `from kata.algorithms.skin import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `attachment_gaps` | query | Find floating straps, rings and trim by checking the gaps at their attachment points or edges. | `tolerance_m: float >= 0` |
| `bind_chains` | step | Skin hair, ribbons or a skirt to chains of bones, each strand to its own chain only. | `isolate_by: Optional[Literal['region', 'structure']]`, `metric: Literal['euclidean', 'geodesic']`, `falloff_m: float > 0`, `root_blend_m: float >= 0`, `smooth_iters: int >= 0`, `max_influences: int >= 1` |
| `bind_lines` | step | Make skin weights from the lines where a part bends: fingers, toes, an elbow, a knee, a twist, a sleeve. | `rows: int >= 0` |
| `bind_rigid` | step | Attach a hard part, such as an earring, armor or a button, fully to one bone. | — |
| `closest_points` | query | Measure how far points stand off a surface, such as a glove off a hand: the nearest place and the side. | `max_angle_deg: float [0, 180] \| None`, `max_distance_m: float >= 0 \| None` |
| `extend_joints` | step | Update the bone list of a skinned mesh after joints were added to its skeleton; the weights stay as they are. | — |
| `fit_bone_transforms` | step | Solve bone motion from deformed or animated vertices: the joint transforms, and weights, that reproduce them. | `limit: int [1, 2147483647]`, `iterations: int [0, 2147483647]`, `transform_iterations: int [0, 2147483647]`, `weight_iterations: int [0, 2147483647]`, `smooth: float >= 0`, `smooth_step: float >= 0`, `affine: float >= 0`, `affine_norm: float > 0`, `prior_lock: float [0, 1]` |
| `pose_skin` | step | Deform a skinned mesh with a posed skeleton, its morphs applied first. | `morphs: Mapping[str, float] finite \| None` |
| `skin_compress` | step | Limit how many bones a vertex follows, such as at most 4 for a game engine, and measure what it costs. | `limit: int [1, 4]`, `min_weight: float [0, 1)` |
| `skin_correctives` | step | Fix a joint that loses volume when bent, such as an elbow: corrective morphs that repair the skin in each pose. | `base_morphs: (Mapping[str, float] \| Mapping[str, Mapping[str, float]]) finite \| None`, `threshold_m: (int \| float) >= 0` |
| `skin_fit` | step | Solve skin weights so that the bones reproduce given poses, sculpted or from a simulation or scan. | `prior_m: float >= 0`, `limit: int [1, 4]`, `SkinBending.length_m: float > 0`, `SkinBending.normal_weight: float >= 0`, `SkinStrain.length_m: float > 0`, `SkinStrain.ceiling_m: float > 0`, `SkinStrain.target: float > 0`, `SkinStrain.ratio: tuple[float, float] > 0`, `SkinStrain.passes: Sequence[int] >= 1`, `SkinStrain.settle_m: float > 0 \| None` |
| `skin_paint` | step | Set skin weights by hand: which bones chosen points belong to, and how much. | — |
| `skin_report` | query | Measure how far posed skin is off its reference: errors, stretching, folding. | — |
| `skin_sample` | step | Store a posed shape with its joint transforms, as an example for `skin_fit`, `skin_correctives` and others. | — |
| `smooth_weights` | step | Smooth skin weights that are jagged or change too abruptly. The copies of a point on a seam stay together. | `iterations: int >= 0`, `relax: float [0, 1]`, `limit: int >= 1` |
| `strand_trial` | step | Check whether hair or a skirt goes into the body when the character moves: try its springs in several poses. | `over_s: float >= 0` |
| `transfer_weights` | step | Copy skin weights from one mesh to another, as from the body to its clothes. | `limit: int [1, 4]`, `method: Literal['robust', 'closest']`, `max_distance_ratio: float >= 0`, `max_normal_angle_deg: float [0, 180]` |

### `kata.algorithms.source`

Bring an asset or a value into a character. Import via `from kata.algorithms.source import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `load` | step | Start a character or a branch of its recipe from a Library asset or a value, put into a slot unchanged. | — |

### `kata.algorithms.surface`

Build surfaces from rows, sections, sweeps or panels; fit cages and curves to a reference; cut and measure. Import via `from kata.algorithms.surface import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `clearance` | step | Keep points a set distance off a surface, as a layer over the body: push out those too close to it or below it. | `clearance_m: (float \| Sequence[float]) finite` |
| `coverage_raycast` | query | Check whether hair or clothes cover the skin: find a bald spot on the scalp or skin that shows through a gap. | `max_distance_m: float >= 0` |
| `curvature` | step | Measure where and how strongly a surface curves, and whether it is a bulge or a hollow there. | — |
| `curve_fit` | query | Fit smooth curves to one or many rows of 3D points within a tolerance, even on long pleats. | `points: (Sequence[tuple[float, float, float]] \| Mapping[str, Sequence[tuple[float, float, float]]]) finite`, `tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `tolerance_m: float > 0 \| None` |
| `curve_lift` | query | Turn lines drawn on reference images, from the front or several views, into a 3D curve. | `pairing: Literal['epipolar', 'paired']`, `offset_m: float finite`, `tolerance_m: float > 0 \| None` |
| `curve_sample` | query | Get points along one or many curves: evenly spaced, or at given fractions or distances. | `count: int [2, 4294967295] \| None`, `t: (Sequence[float] \| Mapping[str, Sequence[float]]) [0, 1] \| None`, `s_m: (Sequence[float] \| Mapping[str, Sequence[float]]) >= 0 \| None`, `tolerance_m: float > 0 \| None`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None` |
| `curve_set` | step | Define named guide curves for `subd_fit`, `subd_measure` and `stroke`, with shared points where they meet. | `anchors: Mapping[str, tuple[float, float, float]] finite \| None`, `GuideCurve.normals: Mapping[str, tuple[float, float, float]] finite`, `GuideCurve.tolerance_m: float > 0`, `GuideCurve.normal_tolerance_deg: float > 0` |
| `curve_trace` | query | Draw a smooth curve or line on a surface through a few picked points, and say how well it lies there. | `points: Sequence[tuple[float, float, float]] finite`, `follow: Optional[Literal['groove', 'ridge']]`, `reach_m: float > 0 \| None`, `tolerance_m: float > 0 \| None` |
| `extract_strands` | step | Get hair curves from an existing hair mesh: the center line of each strand, to rebuild or restyle it. | `samples: int >= 2`, `min_length_m: float > 0`, `max_aspect_ratio: float > 0`, `uv_monotone_threshold: float [0, 1]`, `persistence_ratio: float [0, 1]`, `fallback_thickness_m: float > 0`, `min_component_triangles: int >= 0` |
| `heat_distance` | query | Measure distances along a surface from given points, not through the air. | `seeds: Sequence[tuple[float, float, float]] finite` |
| `round_facets` | query | Turn a low-poly model into the smooth shape its shading suggests, to look at it and measure it as a reference. | `angle_deg: float [0, 180]` |
| `scatter_points` | step | Spread points evenly over a surface, as roots for hair or places for studs. | `count: int >= 1 \| None`, `min_spacing_m: float > 0 \| None`, `seed: int [0, 18446744073709551615]` |
| `sheet_build` | step | Build a sheet of quads that divides into branches, as a coat back with two tails, a collar or split hair. | `uv_pad: float [0, 0.5)`, `SheetFork.cuts: Sequence[int] >= 1`, `SheetNode.rows: Sequence[Sequence[tuple[float, float, float]]] finite`, `SheetNode.columns: int >= 2`, `SheetSection.center: tuple[float, float, float] finite`, `SheetSection.tangent: tuple[float, float, float] finite`, `SheetSection.spans: tuple[float, float] > 0`, `SheetSection.side: tuple[float, float, float] finite`, `SheetSection.bow: float finite`, `SheetSection.offset: float finite` |
| `subd_cage` | step | Make a quad mesh or cage from rows of points, open or closed to a tube. | `rows: Sequence[Sequence[tuple[float, float, float]]] finite` |
| `subd_curves` | query | Extract edge lines of a mesh as curves, to edit them or to keep a fit without its reference (see `subd_fit`). | `tolerance_m: (float \| Mapping[str, float]) > 0 \| None`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `SubdCoverageSpec.samples: int [1, 4294967295]`, `SubdCurveSpec.normals: Mapping[str, tuple[float, float, float]] finite`, `SubdCurveSpec.points: Sequence[tuple[float, float, float]] finite`, `SubdCurveSpec.tolerance_m: float > 0 \| None`, `SubdCurveSpec.normal_tolerance_deg: float > 0 \| None`, `SubdFitSettings.points: (Mapping[int \| str, tuple[float, float, float]]) finite`, `SubdFitSettings.reach_m: float > 0 \| None`, `SubdFitSettings.size: float > 0 \| None`, `SubdFitSettings.tolerance_m: float > 0 \| None`, `SubdFitSettings.feature_m: float > 0 \| None`, `SubdMeetSpec.gap_m: float >= 0 \| None`, `SubdMeetSpec.tolerance_m: float > 0 \| None`, `SubdRegionSpec.fair: float >= 0 \| None`, `SubdRegionSpec.weight: float >= 0 \| None`, `SubdRegionSpec.tolerance_m: float > 0 \| None`, `SubdSeparationSpec.clearance_m: float >= 0`, `SubdSeparationSpec.passes: int >= 1`, `SubdSlideSpec.direction: tuple[float, float, float] finite \| None`, `SubdSlideSpec.normal: tuple[float, float, float] finite \| None`, `SubdStageSpec.level: int >= 1`, `SubdStageSpec.iterations: int >= 1`, `SubdStageSpec.fair: float >= 0 \| None`, `SubdStageSpec.hinge: float >= 0`, `SubdStageSpec.bend: float >= 0`, `SubdStageSpec.stretch: float >= 0`, `SubdStageSpec.tangent: float [0, 1]`, `SubdStageSpec.step_m: float > 0`, `SubdStageSpec.huber_m: float > 0` |
| `subd_evaluate` | step | Subdivide a cage to see or use its smooth surface (Catmull-Clark limit). | `level: int >= 1` |
| `subd_fair` | step | Smooth chosen points of a subdivision cage, by no more than a limit, with lines that stay and mirrored sides. | `level: int >= 1`, `SubdFairSettings.fair: float >= 0`, `SubdFairSettings.hinge: float >= 0`, `SubdFairSettings.max_move_m: float > 0` |
| `subd_fit` | step | Fit or wrap a clean quad mesh onto a scan or reference model, or pull it to lines that you draw. | `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `SubdCoverageSpec.samples: int [1, 4294967295]`, `SubdCurveSpec.normals: Mapping[str, tuple[float, float, float]] finite`, `SubdCurveSpec.points: Sequence[tuple[float, float, float]] finite`, `SubdCurveSpec.tolerance_m: float > 0 \| None`, `SubdCurveSpec.normal_tolerance_deg: float > 0 \| None`, `SubdFitSettings.points: (Mapping[int \| str, tuple[float, float, float]]) finite`, `SubdFitSettings.reach_m: float > 0 \| None`, `SubdFitSettings.size: float > 0 \| None`, `SubdFitSettings.tolerance_m: float > 0 \| None`, `SubdFitSettings.feature_m: float > 0 \| None`, `SubdMeetSpec.gap_m: float >= 0 \| None`, `SubdMeetSpec.tolerance_m: float > 0 \| None`, `SubdRegionSpec.fair: float >= 0 \| None`, `SubdRegionSpec.weight: float >= 0 \| None`, `SubdRegionSpec.tolerance_m: float > 0 \| None`, `SubdSeparationSpec.clearance_m: float >= 0`, `SubdSeparationSpec.passes: int >= 1`, `SubdSlideSpec.direction: tuple[float, float, float] finite \| None`, `SubdSlideSpec.normal: tuple[float, float, float] finite \| None`, `SubdStageSpec.level: int >= 1`, `SubdStageSpec.iterations: int >= 1`, `SubdStageSpec.fair: float >= 0 \| None`, `SubdStageSpec.hinge: float >= 0`, `SubdStageSpec.bend: float >= 0`, `SubdStageSpec.stretch: float >= 0`, `SubdStageSpec.tangent: float [0, 1]`, `SubdStageSpec.step_m: float > 0`, `SubdStageSpec.huber_m: float > 0` |
| `subd_measure` | query | Measure how far a cage is from its curves or its reference, or find which controls cause a bump (`at`). | `level: int >= 1`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `SubdCoverageSpec.samples: int [1, 4294967295]`, `SubdCurveSpec.normals: Mapping[str, tuple[float, float, float]] finite`, `SubdCurveSpec.points: Sequence[tuple[float, float, float]] finite`, `SubdCurveSpec.tolerance_m: float > 0 \| None`, `SubdCurveSpec.normal_tolerance_deg: float > 0 \| None`, `SubdFitSettings.points: (Mapping[int \| str, tuple[float, float, float]]) finite`, `SubdFitSettings.reach_m: float > 0 \| None`, `SubdFitSettings.size: float > 0 \| None`, `SubdFitSettings.tolerance_m: float > 0 \| None`, `SubdFitSettings.feature_m: float > 0 \| None`, `SubdMeetSpec.gap_m: float >= 0 \| None`, `SubdMeetSpec.tolerance_m: float > 0 \| None`, `SubdProbeSpec.position: (Sequence[float] \| Sequence[tuple[float, float, float]]) finite`, `SubdProbeSpec.radius_m: float > 0`, `SubdRegionSpec.fair: float >= 0 \| None`, `SubdRegionSpec.weight: float >= 0 \| None`, `SubdRegionSpec.tolerance_m: float > 0 \| None`, `SubdSeparationSpec.clearance_m: float >= 0`, `SubdSeparationSpec.passes: int >= 1`, `SubdSlideSpec.direction: tuple[float, float, float] finite \| None`, `SubdSlideSpec.normal: tuple[float, float, float] finite \| None`, `SubdStageSpec.level: int >= 1`, `SubdStageSpec.iterations: int >= 1`, `SubdStageSpec.fair: float >= 0 \| None`, `SubdStageSpec.hinge: float >= 0`, `SubdStageSpec.bend: float >= 0`, `SubdStageSpec.stretch: float >= 0`, `SubdStageSpec.tangent: float [0, 1]`, `SubdStageSpec.step_m: float > 0`, `SubdStageSpec.huber_m: float > 0` |
| `surface_basis` | query | Get the spline weights of each control point at UV positions, for a surface of your own formula. | `v: Sequence[float] finite`, `points: Sequence[tuple[float, float]] finite`, `support: tuple[float, float, float, float, float, float] finite \| None` |
| `surface_contact_review` | query | Check cloth against a body: how much it is stretched, where it crosses itself or comes too close. | `SettleContactSpec.clearance: float finite`, `SettleContactSpec.reach: float >= 0 \| None` |
| `surface_grid_curves` | step | Cut a surface into strips for locks of hair, pleats or ribbons: curves for `hair_cards` that lie on it. | `away_from: tuple[float, float, float] finite \| None`, `lift_m: float finite`, `tilt_deg: float finite`, `thickness: (float \| Sequence[float]) >= 0 \| None`, `width_overlap: float > 0`, `steps: int >= 2 \| None`, `root_point: tuple[float, float, float] finite \| None`, `spacing_m: float > 0 \| None`, `field_constraints: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]] finite \| None`, `field: Sequence[tuple[float, float, float]] finite \| None`, `StripSpec.curl_deg: (float \| Sequence[float]) finite \| None`, `StripSpec.bend_from: float [0, 1) \| None`, `StripSpec.taper_from: float [0, 1) \| None`, `StripSpec.tip_width: float [0, 1] \| None`, `StripSpec.width: (float \| Sequence[float]) >= 0 \| None`, `StripSpec.thickness: (float \| Sequence[float]) >= 0 \| None`, `StripSpec.cut: Sequence[tuple[float, float]] [0, 1] \| None`, `StripSpec.root: float finite \| None`, `StripSpec.lift_m: float finite \| None` |
| `surface_loft` | step | Build a tube or body from sections, such as a tongue, teeth, a horn, a sleeve or a skirt. | `columns: (Sequence[float] \| int) >= 0`, `rows: (Sequence[float] \| int) >= 0`, `guides: Mapping[str, float] [0, 1] \| None`, `space: Literal['cage', 'limit']`, `AlignmentSpec.phase: float finite`, `AlignmentSpec.marks: Mapping[str, tuple[float, float]] (0, 1)`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `FairnessSpec.strength: float > 0`, `FairnessSpec.max_error_m: float > 0` |
| `surface_loft_grid` | step | Get a regular grid of points from a few control points, as for a smooth sheet. | `v: Sequence[float] finite`, `poles: Sequence[Sequence[tuple[float, float, float]]] finite`, `columns: Sequence[float] finite`, `rows: Sequence[float] finite`, `support: tuple[float, float, float, float, float, float] finite \| None` |
| `surface_offset` | step | Push a whole mesh outward or inward along its normals, as for a second skin or a layer of clothes. | `distance_m: float finite` |
| `surface_panels` | step | Build clothes from panels placed in 3D, sewn along their edges, as quads or with UVs and a lining. | `check_seams_m: float >= 0 \| None`, `anchors: Mapping[str, tuple[float, float, float]] finite \| None`, `thickness: float >= 0`, `BandSpec.points: Sequence[tuple[float, float, float]] finite`, `BandSpec.width: (float \| Sequence[float]) finite`, `BandSpec.offset: (float \| Sequence[float]) finite`, `PanelBoundary.range: tuple[int, int] >= 0 \| None`, `PanelSpec.rows: Sequence[Sequence[tuple[float, float, float]]] finite \| None`, `PanelSpec.columns: int [2, 65535] \| None`, `PanelSpec.uvs: Sequence[tuple[float, float]] finite \| None`, `PanelSpec.normals: Sequence[tuple[float, float, float]] finite \| None` |
| `surface_relief` | query | Get height values for bumps and ridges placed in UV space, to displace a surface with. | `points: Sequence[tuple[float, float]] finite`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `ReliefSpec.point: tuple[float, float, float, float] finite`, `ReliefSpec.sigma: float > 0` |
| `surface_rings` | query | Measure round a finger, a toe, an arm or a neck: one ring square across it at each place picked along it. | `along: Sequence[tuple[float, float, float]] finite` |
| `surface_section` | query | Cut a mesh with a plane to get its outline at a height (cross-section), all of it or only the nearest loop. | `near: tuple[float, float, float] finite \| None`, `radius_m: float > 0 \| None`, `SectionPlane.origin: tuple[float, float, float] finite`, `SectionPlane.normal: tuple[float, float, float] finite`, `SectionPlane.rays: Sequence[tuple[float, float, float]] finite` |
| `surface_settle` | step | Push cloth out of the body and keep it there, with little stretching and bending. There is no gravity. | `iterations: int [0, 4294967295]`, `mobility: (float \| Sequence[float] \| Mapping[int \| str, float]) [0, 1] \| None`, `initial: Sequence[tuple[float, float, float]] finite \| None`, `stretch: float [0, 1]`, `bend: float [0, 1]`, `tether: float [0, 1]`, `SettleContactSpec.clearance: float finite`, `SettleContactSpec.reach: float >= 0 \| None` |
| `surface_shell` | step | Solidify a sheet or cage: give it thickness, a closed rim and raised hems or seams, as for a jacket or armor. | `thickness_m: float > 0`, `roll_m: float >= 0`, `seams_m: Mapping[str, float] >= 0 \| None` |
| `surface_sweep` | step | Make a tube, band or other profile along a curve, as for a belt, piping, a horn or a tail. | `across: tuple[float, float, float] finite`, `columns: Sequence[float] [0, 1]`, `rows: Sequence[float] [0, 1]`, `law: Sequence[tuple[float, float, float, float]] finite \| None`, `space: Literal['cage', 'limit']`, `AlignmentSpec.phase: float finite`, `AlignmentSpec.marks: Mapping[str, tuple[float, float]] (0, 1)`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `FairnessSpec.strength: float > 0`, `FairnessSpec.max_error_m: float > 0` |
| `surface_trace_guides` | step | Grow hair guides along a scalp from given roots, lifted off it, along a direction field. | `field_constraints: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]] finite \| None`, `field: (Sequence[tuple[float, float, float]] \| Sequence[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]) finite \| None`, `length_m: float > 0`, `step_m: float > 0`, `lift_profile: Sequence[float] >= 0`, `detach_u: float (0, 1] \| None`, `free_dir: tuple[float, float, float] finite`, `free_turn_m: float > 0`, `width_m: float > 0`, `thickness_m: float > 0`, `clearance_m: float >= 0` |
| `tufted_fiedler` | query | Get a value that runs from one end of a mesh to the other, as from root to tip of a hair strand without UVs. | — |
| `vector_heat_field` | query | Spread a few given directions smoothly over a surface, as the flow of hair on a scalp. | `constraints: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]] finite`, `level: Literal['vertex', 'corner']` |

### `kata.algorithms.texture`

Images and UVs: unwrap, pack, bake maps, paint, ramps, masks, noise. Import via `from kata.algorithms.texture import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `apply_uv` | step | Copy the UVs of one mesh onto another with the same faces, as after unwrapping it in Blender. | `match: Literal['auto', 'id', 'topology']` |
| `bake_attribute` | step | Bake values of points, corners or faces, such as vertex colors, occlusion or a region mask, into a texture. | `width: int >= 1`, `height: int >= 1`, `level: Literal['auto', 'point', 'corner', 'face']`, `bleed_radius: int >= 0`, `background: (float \| Sequence[float]) finite`, `value_range: Sequence[float] finite \| None`, `colorspace: Literal['srgb', 'linear']`, `dtype: Literal['float32', 'uint8', 'uint16']` |
| `bake_maps` | step | Bake the detail of a high-poly mesh into textures of a low-poly one: normal map, occlusion, curvature, thickness. | `width: int >= 1`, `height: int >= 1`, `samples: int >= 1`, `max_distance_m: float > 0`, `ray_distance_m: float > 0`, `cage_distance_m: float > 0 \| None`, `bias_m: float >= 0 \| None`, `supersample: Literal[1, 2, 4]`, `bleed_px: int >= 0`, `seed: int [0, 18446744073709551615]`, `dtype: Literal['float32', 'uint8', 'uint16']` |
| `bake_shadow_sdf` | step | Bake the face shadow map of an anime shader: where the shadow falls on the face as the light goes round. | `width: int >= 1`, `height: int >= 1`, `angle_steps: int >= 2`, `angles: Sequence[float] [0, 180.0] \| None`, `elevation_deg: float (-90, 90)`, `normal_source: Literal['shading_normal', 'normal', 'geometric']`, `shadow_bias_m: float >= 0`, `bias: float finite`, `region_bias: Mapping[str, float] finite \| None`, `keyframe_angles: Sequence[float] [0, 180.0] \| None`, `keyframe_mode: Literal['replace', 'blend']`, `keyframe_blend: float [0, 1]`, `keyframe_cutoff: float [0, 1]`, `smooth_sigma_px: float >= 0`, `monotonic: Literal['first_shadow', 'last_lit']`, `bleed_px: int >= 0`, `dtype: Literal['float32', 'uint8', 'uint16']` |
| `bake_threshold_map` | step | Merge painted shadow shapes for several light angles into one face shadow map (SDF) that blends between them. | `thresholds: Sequence[float] [0, 1] \| None`, `angles: Sequence[float] [0, 180.0] \| None`, `cutoff: float [0, 1]`, `monotonic: Literal['first_shadow', 'last_lit']`, `bleed_radius: int >= 0`, `dtype: Literal['float32', 'uint8', 'uint16']` |
| `image_composite` | step | Layer one image over another, as a decal, tattoo or makeup over a skin texture. | `mode: Literal['over', 'multiply', 'screen', 'add', 'overlay']`, `opacity: float [0, 1]` |
| `image_from_svg` | step | Make a texture from SVG: text or words, a logo or another print, stripes, an iris. | `width: int >= 1`, `height: int >= 1`, `colorspace: Literal['srgb', 'linear']` |
| `image_noise` | step | Make a random noise or cloud texture. | `width: int >= 1`, `height: int >= 1`, `kind: Literal['perlin', 'simplex', 'cellular', 'value']`, `seed: int [-2147483648, 2147483647]`, `frequency: float > 0`, `octaves: int >= 1`, `lacunarity: float > 0`, `gain: float >= 0`, `scale: Sequence[float] finite`, `offset: Sequence[float] finite` |
| `image_pack` | step | Put grayscale masks into the red, green, blue and alpha channels of one texture. | `colorspace: Literal['srgb', 'linear']`, `default: Sequence[float] finite` |
| `image_ramp` | step | Make a toon ramp texture: the color steps from light to shadow. | `width: int >= 1`, `row_height: int >= 1`, `interpolation: Literal['linear', 'smooth', 'step']`, `colorspace: Literal['srgb', 'linear']`, `dtype: Optional[Literal['float32', 'uint8', 'uint16']]` |
| `image_solid` | step | Make a texture of one flat color, such as plain white (`uint8` for `srgb`, `float32` for `linear`). | `width: int >= 1`, `height: int >= 1`, `colorspace: Literal['srgb', 'linear']` |
| `paint` | step | Paint makeup on a face as it looks from the front: eyeshadow, blush, lip colour, freckles, a tattoo. | `width: int >= 1 \| None`, `height: int >= 1 \| None` |
| `uv_bleed` | step | Add padding round the UV islands of a texture, so that no dark or colored lines show at the seams. | `pixels: int >= 0` |
| `uv_inspect` | query | Check the UVs of a mesh: overlaps, stretching, flipped faces, unused space, texel density. | `resolution: int >= 1` |
| `uv_mask` | step | Make a black and white mask of the UV islands, or of the texture area of one face region. | `width: int >= 1`, `height: int >= 1` |
| `uv_pack` | step | Arrange the UV islands of a mesh in the texture square without overlap. | `region_weights: Mapping[str, float] > 0 \| None`, `margin: float [0, 0.25)`, `rotation: Literal['none', 'cardinal', 'free']`, `align: Literal['upright_y', 'min_bbox', 'keep']`, `target_texel_density: float > 0 \| None`, `grid_size: int [64, 2048]`, `stack_offset_u: float integer-valued` |
| `uv_pack_atlas` | step | Put several parts, such as body, face and clothes, on one texture: pack their UVs into a shared atlas. | `margin: float [0, 0.25)`, `rotation: Literal['none', 'cardinal', 'free']`, `stack_offset_u: float integer-valued`, `grid_size: int [64, 2048]` |
| `uv_project` | step | Make simple UVs by projecting from the front or round a cylinder. For curves: take the UV at each hair root. | `mode: Literal['frontal_ortho', 'cylindrical', 'surface_root']` |
| `uv_rectify` | step | Straighten the UVs of a curved strip, such as a strap or a lock of hair, into a rectangle. | `axis: Literal['longest', '3d_y', 'edge_loop']`, `spacing: Literal['arc_length', 'uniform']` |
| `uv_template` | query | Draw the UV layout as an image, to paint over or to look at. | `width: int >= 1`, `height: int >= 1` |
| `uv_unwrap` | step | Unwrap a mesh: cut it at the seams and lay it flat as UVs, packed in the texture square. | `method: Literal['slim', 'bff', 'lscm', 'cylindrical']`, `margin: float [0, 0.25)`, `rotation: Optional[Literal['none', 'cardinal', 'free']]`, `align: Literal['upright_y', 'min_bbox', 'keep']`, `iterations: int >= 0`, `grid_size: int [64, 2048]`, `uv_bounds: Sequence[float] finite \| None` |

### `kata.algorithms.topology`

Edit a quad cage: edge loops, bevels, extrusions, patches, bridges, edge flow; check its quality. Import via `from kata.algorithms.topology import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `bevel` | step | Bevel, chamfer or round off a hard edge: a strip of quads (`segments=1`), or support loops beside it (`2`). | `width_m: float > 0`, `segments: Literal[1, 2]` |
| `bridge_loops` | step | Connect two open edge loops with a strip of quads, as an arm to the opening of a torso. | `rows: int >= 1` |
| `cage_topology` | query | Check a mesh: count triangles, quads and poles, find inside-out, bad or folded faces and self-intersections. | `level: int >= 1 \| None` |
| `crease` | step | Keep edges, named lines or corners sharp after subdivision, each as much as you say, or make them soft again. | `sharpness: (int \| float \| Mapping[str, int \| float]) [0, 3]` |
| `curve_bind` | step | Make a line of edges follow a curve: pull its points onto it, with more points along it where asked. | `t: Sequence[float] [0, 1] \| None`, `divisions: int >= 1`, `level: int >= 1`, `tolerance_m: float > 0 \| None` |
| `densify` | step | Add edge loops to one part of a cage for more resolution: cut strips of quads in half. | — |
| `edge_slide` | step | Slide an edge loop along the surface between its neighbors, without changing topology or IDs. | `factor: float finite \| None`, `distance_m: float finite \| None`, `side: Literal['auto', 'left', 'right']` |
| `inset` | step | Inset or extrude faces, with a border of quads around them. | `thickness_m: float >= 0`, `depth_m: float finite` |
| `patch_replace` | step | Swap an area of faces for other geometry, such as a new eye socket or ear, and stitch it in. | `mode: Literal['auto', 'stitch', 'bridge']`, `uv: Literal['auto', 'fit', 'patch']`, `point_id_start: int [0, 18446744073709551615] \| None`, `face_id_start: int [0, 18446744073709551615] \| None` |
| `pole_move` | step | Move a pole, a point where three or five edges meet, to the next point, for a better edge flow. | — |
| `quad_patch` | step | Fill a hole or outline with quads: a closed loop of 2 to 6 lines of points becomes a mesh of its own. | — |
| `reroute` | step | Spin an edge between two faces to another pair of corners, to fix the edge flow of a mesh. | — |
| `resample` | step | Change how many points an edge line has, evenly spaced, with quads to the rows beside it. | `count: int >= 2`, `transition: int >= 0 \| None` |
| `ring_insert` | step | Insert an edge loop: cut the whole strip of quads that a seed edge crosses, at a fraction along that edge. | `fraction: float (0, 1)` |
| `ring_remove` | step | Remove an edge loop: dissolve a line of points between two strips of quads. | — |
| `roll_in` | step | Extrude inward from an opening with new rows of quads, as for a mouth, eye socket or hem, or fill the hole. | `offsets: Sequence[Sequence[tuple[float, float, float]]] finite` |
| `subdivide_region` | step | Add detail to an area: subdivide chosen quads only, with clean quads around them. | `levels: int [1, 3]`, `mode: Literal['3x', '2x']` |
| `surface_layer` | step | Copy chosen faces as a second layer, moved by an offset, as for a pocket or a flap. | `offset: tuple[float, float, float] finite` |
| `trace_loop` | query | Read the points of all named lines at once, or of an edge loop or edge ring from one edge, in order. | `mode: Literal['loop', 'ring']` |

### `kata.algorithms.volume`

Tetrahedra inside a mesh, for soft body simulation. Import via `from kata.algorithms.volume import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `enclosing_cage` | step | Wrap a closed, simpler shell around a mesh, for a cage deformer or to fill with tetrahedra. | `outer_margin_m: float > 0`, `inner_margin_m: float > 0`, `smooth_iters: int >= 0`, `target_edge_m: float > 0 \| None` |
| `moduli_from_pins` | step | Make a soft body stiffer near the points that hold it, and softer away from them. | `pin_moduli_pa: tuple[float, float] > 0`, `core_moduli_pa: tuple[float, float] > 0`, `transition_m: float > 0` |
| `tet_mesh` | step | Fill a closed mesh with tetrahedra, for a soft body simulation of flesh. | `max_edge_m: float > 0 \| None`, `min_edge_m: float > 0 \| None`, `size_factor: float > 0`, `fiber: tuple[float, float, float] finite`, `stretch: float > 0` |
| `tet_quality` | query | Check the tetrahedra of a soft body for bad or inverted cells before a simulation. | — |
| `tet_update` | step | Update the tetrahedra inside a soft body after its surface was edited or posed. | `untangle_iters: int >= 0`, `on_inversion: Literal['remesh', 'error', 'warn']` |
| `tet_volume` | step | Make a volume for simulation from tetrahedral cells of your own. | `stretch: float > 0` |
