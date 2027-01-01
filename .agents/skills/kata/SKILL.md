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
- **Discover in one call**: inspect APIs, filtered summaries, or full parameter specs from live code:

```python
import kata

kata.spec("api")  # top-level, types, and Character signatures
kata.spec("export_vrm")  # full docstring and signature of any top-level or Character API
kata.spec("standard")  # the part slots, joints, expressions and landmarks a finished character uses
kata.spec("shading.recompute_normals")  # qualified module.fn or bare id lookup
kata.spec(search="insert an edge loop")  # what you want to do; best first, not every word has to match
kata.spec(module="shading")  # filter by algorithm module
kata.spec(input_type="Skeleton")  # filter by accepted value type
```

## Common Chains

| Workflow | Chain |
| --- | --- |
| External UV / sculpt round-trip | `kata.io.external.read` -> `texture.apply_uv` / `shape.capture_offset` -> `shape.offset(**cap)` |
| Soft-body cage & clearance | `volume.enclosing_cage` -> `volume.tet_mesh` -> `deform.cage_bind` -> `deform.resolve_clearance` |
| Slide on a moving support | `connect.bind` with `kind='slide'` in `connections` -> `simulate.soft_bindings` -> `simulate.soft_solve(bindings=...)`. The point keeps its signed gap as it moves along the support. Inspect `geometry.inherited_rest_overlaps` when explicitly using `cross_contact_mode='ignore_rest_overlap'` |
| Carry a fine surface through simulation | Match a fine mesh to the intended rest shape -> `deform.cage_bind(fine, cage, method='surface')` -> `simulate.soft_solve` on the coarse cage -> `deform.cage_deform(fine, binding, solved_cage)` to keep offsets without further subdivision |
| Drape a garment | Write `garment.garment_prepare_soft` to `{'geometry': 'film', 'body': 'cloth_cfg'}` -> `simulate.soft_solve(..., cloth='film', bodies={'cloth': kata.Live('cloth_cfg')})` so changes to the cut, fabric and gravity reach the solve -> `shape.place` |
| Move a soft boundary | Use `c.apply(simulate.soft_state, 'start', wall=kata.Live('wall/rest'))`, `simulate.oriented_hinges(sheet, bending_nm=0.001, body=...)` for signed folds, and `targets={'geometry': 'wall', 'points': 'rim'}` on a pin group. Read the moving wall in `simulate.soft_solve`. Check its residual and pass crossing IDs to `mesh.locate`. |
| Soft-selected partial edit | `sculpt.soft_select` -> `weights=` in `sculpt.sculpt`, `shape.fair`, `deform.cage_deform`, `deform.resolve_clearance`, `shading.transfer_proxy_normals` |
| Revise shared junctions | Name a point in `surface.curve_set` and set its position in `anchors`. Write the result to `guides`, use `curves=kata.Live('guides')` in `surface.subd_fit` and `curve=kata.Live('guides'), curve_name='line'` in `sculpt.stroke`. Measure with `surface.subd_measure(c['fit'], curves=c['guides'])` |
| Trace a visible point | `hit = picture.pick(x, y)` -> `c.trace_details(hit['slot'], hit['points'])` for slots, step IDs and sources, or `c.trace(hit['slot'], hit['points'], follow_inputs=False)` for just the edits in that slot |
| Shape a surface from named curves | `surface.subd_fit` on a cage that already looks right, each curve paired with a line of the cage -> read its warnings, render the drawing of `surface.subd_measure` -> `surface.subd_evaluate`. With a reference, draw only the lines that matter, give it as `target` outside the recipe, look at `subd_measure`, and `surface.subd_curves` finds the other lines. To change a line later, add a `subd_fit` step with that curve alone and `reach_m` |
| Fit hands, feet and a head already in place | `g, report = mesh.combine(stitch='body', body=body, head=head, mirror=True, **{'hand.L': hand, 'foot.L': foot})` fits and welds the closest open rings of equal size. `report['warnings']` names a part left too far from its opening and any sharp turn. After shaping or subdivision, `mesh.extract_faces(g, part='hand.R')` returns the hand with its own point and face IDs |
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
| `kata.save` | `save(character: 'Character', folder: 'str \| Path', *, cache: "Literal['reachable', 'all', 'none']" = 'reachable', store: 'str \| Path \| None' = None) -> 'Receipt'` | Write a character atomically in the native format and return a `Receipt` summarizing the build or diff. |
| `kata.open` | `open(folder: 'str \| Path', library: 'Library', *, store: 'str \| Path \| None' = None, cache: 'str \| Path \| bool \| None' = 'auto') -> 'Character'` | Read a character saved by `save` (from `store` when shared). Cached steps do not run again. |
| `kata.gc` | `gc(store_or_folder: 'str \| Path', *, roots: 'Iterable[str \| Path] \| None' = None, library: 'Library \| None' = None, min_age_seconds: 'float' = 3600.0, include_arrays: 'bool' = False, include_kept: 'bool' = False) -> 'dict[str, int]'` | Collect unreferenced cache refs, expired build stamps, and orphaned blobs in a native store. |
| `kata.compare` | `compare(before: 'Character \| Mapping[str, Value]', after: 'Character \| Mapping[str, Value]') -> 'Receipt'` | Compare two characters (or value mappings) and return a `Receipt` of slot and attribute differences. |
| `kata.render` | `render(values: 'Mapping[str, Any] \| _HasValues', camera: 'Any' = None, *, look: 'Data \| Mapping[str, Any] \| None' = None, size: 'tuple[int, int] \| None' = None) -> 'Picture'` | Draw the Geometry values from `camera` with `look`. |
| `kata.sheet` | `sheet(models: 'Mapping[str, Given]', views: 'Mapping[str, Any] \| None' = None, *, rows: 'Mapping[str, RowSettings] \| None' = None, since: 'Mapping[str, Given] \| None' = None, overlay: 'tuple[str, str] \| None' = None, regions: 'Mapping[str, Any] \| None' = None, segments: 'Mapping[str, Any] \| None' = None, tolerance_m: 'float \| None' = None, look: 'Data \| Mapping[str, Any] \| None' = None, target: 'Sequence[float] \| None' = None, height_m: 'float \| None' = None, size: 'tuple[int, int] \| None' = None) -> 'Sheet'` | Compare models side by side: one labelled picture with the same views of each, such as yours and a reference. |
| `kata.orbit_camera` | `orbit_camera(target: 'Sequence[float] \| NDArray[Any]', *, azimuth_deg: 'float' = 0.0, elevation_deg: 'float' = 0.0, distance_m: 'float \| None' = None, fov_deg: 'float' = 35.0, lens_mm: 'float \| None' = None, height_m: 'float \| None' = None, roll_deg: 'float' = 0.0, aspect: 'float \| None' = None) -> 'dict[str, Any]'` | Build a gimbal-lock-free orbit camera dict consumable directly by `kata.render`. |
| `kata.frame_camera` | `frame_camera(values: 'Mapping[str, Any] \| _HasValues', *, focus: 'str \| Sequence[str] \| None' = None, landmarks: 'str \| Sequence[str] \| None' = None, azimuth_deg: 'float' = 0.0, elevation_deg: 'float' = 0.0, roll_deg: 'float' = 0.0, fov_deg: 'float' = 35.0, lens_mm: 'float \| None' = None, orthographic: 'bool' = False, fill: 'float' = 0.88, aspect: 'float' = 1.0, look: 'Data \| Mapping[str, Any] \| None' = None) -> 'dict[str, Any]'` | Build an `orbit_camera` tightly framing a part, `slot:region` pattern, or landmark set. |
| `kata.image_camera` | `image_camera(image: 'Image \| tuple[int, int]', *, azimuth_deg: 'float' = 0.0, elevation_deg: 'float' = 0.0, roll_deg: 'float' = 0.0, anchors: 'Sequence[tuple[Sequence[float], Sequence[float]]]', mode: 'ImageCameraMode' = 'orthographic', fov_deg: 'float \| None' = None, lens_mm: 'float \| None' = None, principal_point: 'Sequence[float] \| None' = None) -> 'dict[str, Any]'` | Fit an orthographic or perspective camera to a 2D reference image from `(pixel_xy, world_xyz)` anchors. |
| `kata.compare_images` | `compare_images(a: 'Image \| Picture', b: 'Image \| Picture', *, mode: 'CompareMode' = 'triptych', overlay: 'OverlayMode' = 'red_cyan', alpha: 'float' = 0.5, max_angle_deg: 'float' = 15.0) -> 'Image'` | Compare images visually, including silhouettes and world-space normals from two `Picture` values. |
| `kata.compare_metrics` | `compare_metrics(a: 'Image \| Picture', b: 'Image \| Picture') -> 'dict[str, Any]'` | Return quantitative comparison metrics between two `Image` or `Picture` values (pure measurements only). |
| `kata.inspect.contact_sheet` | `contact_sheet(items: 'Iterable[Image \| Picture]', *, cols: 'int \| None' = None, labels: 'Sequence[str] \| None' = None, title: 'str \| None' = None, pad_px: 'int' = 4, background: 'tuple[int, int, int]' = (24, 24, 28)) -> 'Image'` | Compose a labeled multi-angle or comparison grid of `Image` / `Picture` tiles into a single sRGB `Image`. |
| `kata.study_layers` | `study_layers(values: 'Mapping[str, Any] \| _HasValues', slots: 'Sequence[str]', *, views: 'Mapping[str, tuple[float, float]]', framing: 'Mapping[str, Any] \| None' = None, size: 'tuple[int, int]' = (512, 512)) -> 'dict[str, Any]'` | Study selected polygon layers in matched views with an X-ray intersection overlay. |
| `kata.render_orbit` | `render_orbit(values: 'Mapping[str, Any] \| _HasValues', *, target: 'Sequence[float] \| NDArray[Any] \| None' = None, azimuths: 'Iterable[float]' = range(0, 360, 30), elevation_deg: 'float' = 0.0, distance_m: 'float \| None' = None, fov_deg: 'float' = 35.0, lens_mm: 'float \| None' = None, height_m: 'float \| None' = None, roll_deg: 'float' = 0.0, looks: 'Sequence[Data \| Mapping[str, Any] \| None]' = (None, {'shader': 'zebra'}), size: 'tuple[int, int]' = (512, 512)) -> 'list[Picture]'` | Render a perspective or orthographic turntable, one picture per azimuth for each look. |
| `kata.export` | `export(target: 'Character \| Mapping[str, Value]', format: "Literal['gltf', 'vrm1', 'mtlx', 'usd', 'usda', 'usdc', 'usdz'] \| Path", *, mapping: 'Data \| Mapping[str, Any] \| None' = None, drivers: 'Data \| Mapping[str, Any] \| None' = None, spring_bones: 'Data \| Mapping[str, Any] \| None' = None, meta: 'Mapping[str, Any] \| None' = None, image_files: 'Mapping[str, str] \| None' = None, path: 'str \| Path \| None' = None, normals: "Literal['transform', 'recompute']" = 'transform', shading_normals: "Literal['bake_to_normal', 'keep']" = 'bake_to_normal', look_at: "Literal['auto', 'expression', 'bone']" = 'auto', look_at_output_scale: 'float \| None' = None, look_at_ranges: 'float \| Mapping[str, float] \| None' = None, first_person: 'Mapping[str, io_export.FirstPersonType] \| None' = None, include_non_deliver: 'bool' = False) -> 'tuple[bytes, dict[str, Any]] \| tuple[dict[str, str], dict[str, Any]]'` | Export a character or value mapping to `'gltf'`, `'vrm1'` (or a profile `Path`), `'mtlx'`, or USD. |
| `kata.export_glb` | `export_glb(target: 'Character \| Mapping[str, Value]', *, mapping: 'Data \| Mapping[str, Any] \| None' = None, drivers: 'Data \| Mapping[str, Any] \| None' = None, spring_bones: 'Data \| Mapping[str, Any] \| None' = None, shading_normals: "Literal['bake_to_normal', 'keep']" = 'bake_to_normal') -> 'tuple[bytes, dict[str, Any]]'` | Export a character or value mapping to standard metallic-roughness GLB bytes and a loss report. |
| `kata.export_vrm` | `export_vrm(target: 'Character \| Mapping[str, Value]', *, meta: 'Mapping[str, Any]', mapping: 'Data \| Mapping[str, Any] \| None' = None, drivers: 'Data \| Mapping[str, Any] \| None' = None, spring_bones: 'Data \| Mapping[str, Any] \| None' = None, profile: 'str \| Path' = 'vrm1', normals: "Literal['transform', 'recompute']" = 'transform', shading_normals: "Literal['bake_to_normal', 'keep']" = 'bake_to_normal', look_at: "Literal['auto', 'expression', 'bone']" = 'auto', look_at_output_scale: 'float \| None' = None, look_at_ranges: 'float \| Mapping[str, float] \| None' = None, first_person: 'Mapping[str, io_export.FirstPersonType] \| None' = None) -> 'tuple[bytes, dict[str, Any]]'` | Export a character or value mapping to VRM 1.0 bytes (direct MToon + humanoid validation) and a loss report. |
| `kata.export_mtlx` | `export_mtlx(target: 'Character \| Mapping[str, Value]', *, image_files: 'Mapping[str, str] \| None' = None) -> 'tuple[dict[str, str], dict[str, Any]]'` | Export materials from a character or value mapping to standard `open_pbr_surface` `.mtlx` XML. |
| `kata.export_usd` | `export_usd(target: 'Character \| Mapping[str, Value]', *, path: 'str \| Path \| None' = None, format: "Literal['usd', 'usda', 'usdc', 'usdz'] \| None" = None, image_files: 'Mapping[str, str] \| None' = None, mapping: 'Data \| Mapping[str, Any] \| None' = None, drivers: 'Data \| Mapping[str, Any] \| None' = None, include_non_deliver: 'bool' = False) -> 'tuple[bytes, dict[str, Any]]'` | Export a character or value mapping to OpenUSD (`.usdz`, `.usda`, `.usdc`, or `.usd`) bytes and a report. |
| `kata.map_for_export` | `map_for_export(target: 'Character \| Mapping[str, Value]', format: "Literal['gltf', 'vrm1']", *, look_at: "Literal['auto', 'expression', 'bone']" = 'auto') -> 'tuple[dict[str, Value], dict[str, Any]]'` | What an export would hold, for `kata.render`: the parts and skeleton, with materials as it shows them. |
| `kata.posed` | `posed(target: 'Character \| Mapping[str, Value]', skeleton: 'Skeleton', *, pose: 'Data \| None' = None) -> 'dict[str, Value]'` | The values with every part that has weights moved to a posed skeleton, for `kata.render`. |
| `kata.spec` | `spec(id: 'str \| Algorithm \| Asset \| None' = None, version: 'int \| None' = None, *, library: 'Library \| None' = None, module: 'str \| None' = None, search: 'str \| None' = None, input_type: 'str \| None' = None, summary: 'bool' = False) -> 'Any'` | Inspect one algorithm, query, API function/method, shared recipe, `'api'`, or filter the built-in catalog. |
| `kata.note` | `note(text: 'str', *, detail: 'str \| None' = None, images: 'Sequence[str \| Path] \| None' = None, ask: 'bool' = False, done: 'bool' = False) -> 'None'` | Mark the current model on the timeline, optionally attaching images or asking for review. |
| `kata.read_image` | `read_image(path: 'str \| Path', *, colorspace: 'ImageColorspace' = 'srgb') -> 'Image'` | Read an image file (8-bit/16-bit PNG, JPEG, BMP, or TGA) into an `Image` value. |
| `kata.write_image` | `write_image(image: 'Image', path: 'str \| Path') -> 'None'` | Write an `Image` value to `.png` (8-bit or 16-bit, 1-4 channels) or `.jpg`/`.jpeg` (8-bit, 1 or 3 channels). |
| `kata.io.external.read` | `read(file: 'str \| Path', *, mmd_unit_meters: 'float \| None' = None) -> 'tuple[dict[str, Value], dict[str, list[str]]]'` | Read an external file (OpenUSD, glTF/GLB, VRM, FBX, PMX) into `{name: Value}` and a loss report. |
| `kata.algorithm.register` | `register(*, id: 'str', version: 'int' = 1, live: 'tuple[str, ...]' = (), parallel: 'bool' = False, fields: 'Mapping[str, Callable[[], Mapping[str, Any]]] \| None' = None, slot_parameters: 'Mapping[str, str \| None] \| None' = None, point_sources: 'PointSources \| None' = None) -> 'Callable[[F], Algorithm]'` | Register a built-in step algorithm under an id and version. |
| `kata.algorithm.query` | `query(*, id: 'str') -> 'Callable[[F], F]'` | Register a read-only query function so `kata.spec()` discovers it without making it a recipe step. |
| `kata.algorithm.publish` | `publish(library: 'Library', function: 'Callable[..., Any]', *, id: 'str', live: 'tuple[str, ...]' = (), slot_parameters: 'Mapping[str, str \| None] \| None' = None, point_sources: 'PointSources \| None' = None, modules: 'Sequence[str \| Path]' = (), **about: 'Any') -> 'Algorithm'` | Publish a function and its sibling Python modules as a versioned Library algorithm. |
| `kata.Character` | `Character(library: 'asset.Library', recipe: 'Recipe \| None' = None, store: 'Store \| None' = None, receipt: 'receipts.Receipt \| None' = None, upto: 'str \| None' = None, *, cache: 'str \| Path \| bool \| None' = 'auto') -> 'None'` | Immutable character holding a recipe, store, Library and receipt; every edit returns a new Character. |
| `kata.Library` | `Library(root: 'str \| Path', *more: 'str \| Path', max_cache_bytes: 'int \| None' = 536870912) -> 'None'` | Assets under the folders the agent names, searched in order. Versions are only ever added, to the first. |
| `Library.add` | `add(id: 'str', content: 'Any', *, kind: 'str', source: 'str', author: 'str', license: 'str', public: 'bool' = False, uses: 'tuple[tuple[str, int], ...]' = (), extra: 'Mapping[str, Any] \| None' = None) -> 'Asset'` | Store content as the next version of `id` (requires keyword-only `kind`, `source`, `author`, `license`). |
| `Library.get` | `get(id: 'str', version: 'int \| None' = None) -> 'Asset'` | One version of an asset, the latest when none is named, from the first folder that holds it. |
| `Library.ids` | `ids(*, kind: 'str \| None' = None, form: 'str \| None' = None) -> 'list[str]'` | List sorted asset IDs available across Library folders, optionally filtered by `kind` or `form`. |
| `kata.Geometry` | `Geometry(point: 'Arrays' = <factory>, corner: 'Arrays' = <factory>, face: 'Arrays' = <factory>, edge: 'Arrays' = <factory>, whole: 'Mapping[str, Any]' = <factory>) -> None` | Points, corners, faces and edges, each with named attribute columns, and attributes of the whole. |
| `Geometry.polygons` | `polygons(positions: 'Any', corners: 'Any', sizes: 'Any' = 3, *, point_ids: 'Any' = None, face_ids: 'Any' = None) -> 'Geometry'` | Build a polygon `Geometry` from `(N, 3)` `positions`, flat or nested `corners` indices, and `sizes`. |
| `Geometry.replace` | `replace(**changes: 'Mapping[str, Any]') -> 'Geometry'` | A geometry with some attributes set; an attribute given as None is removed. |
| `kata.Skeleton` | `Skeleton(names: 'tuple[str, ...]' = (), joint: 'Arrays' = <factory>) -> None` | A table of joints: names, and a column per property, as the standard's `joint` table lists them. |
| `kata.Image` | `Image(pixels: 'NDArray[Any]', colorspace: 'str' = 'srgb') -> 'None'` | Pixels as height by width by channels, in a named color space. |
| `kata.Data` | `Data(value: 'Any' = None, arrays: 'Arrays' = <factory>) -> None` | Plain data that JSON can hold, with named arrays beside it. |
| `Data.to_plain` | `to_plain() -> 'Any'` | Return a mutable plain-Python copy of `self.value` (dicts and lists) safe for JSON and export APIs. |
| `kata.Picture` | `Picture(images: 'Mapping[str, Image]', camera: 'Data', look: 'Data', shown: 'Mapping[str, Geometry]', png: 'bytes', report: 'Data') -> None` | One drawing: channel images, camera, look, drawn geometry, PNG bytes and renderer report. |
| `Picture.save` | `save(file: 'str \| Path') -> 'None'` | Write the displayed image (`present` when configured, else `color`) as a PNG, its captions below it. |
| `Picture.pick` | `pick(x: 'int', y: 'int') -> 'dict[str, Any] \| None'` | What the pixel shows: slot, face stable ID (None for faceless curves), point stable IDs, position and depth. |
| `kata.Sheet` | `Sheet(image: 'Image', views: 'Mapping[str, Mapping[str, Any]]', size: 'tuple[int, int]', cells: 'Sequence[Cell]', report: 'Data', png: 'bytes', _models: 'Mapping[str, Model]', _pictures: 'Mapping[Cell, Shot]' = <factory>) -> None` | Models from the same views in one picture, a row for each model. |
| `Sheet.save` | `save(file: 'str \| Path') -> 'None'` | Write the sheet as a PNG. |
| `Sheet.pick` | `pick(x: 'int', y: 'int') -> 'dict[str, Any] \| None'` | The `model` and `view` at a pixel of the sheet, with what `Picture.pick` tells of the place seen there. |
| `Sheet.mask` | `mask(cell: 'Cell') -> 'NDArray[np.bool_]'` | The foreground in one of `sheet.cells`, a boolean array (height, width) from the cached part IDs. |
| `kata.At` | `At(slot: 'str', step: 'str \| None' = None) -> None` | Read a slot as it was after `step`; with no step, as it was just before the reading step. |
| `kata.Live` | `Live(slot: 'str') -> None` | Read a slot as it is now: the reading step runs again whenever the slot changes. |
| `kata.core.recipe.Recipe` | `Recipe(attributes: 'int', protocol: 'int', entries: 'tuple[Entry, ...]' = ()) -> None` | The ordered sequence of steps and shared-recipe uses that defines a character build. |
| `Recipe.replace` | `replace(id: 'str', item: 'Entry') -> 'Recipe'` | The recipe with entry `id` replaced in place by `item`. |
| `Recipe.insert` | `insert(item: 'Entry', *, before: 'str \| None' = None, after: 'str \| None' = None) -> 'Recipe'` | The recipe with `item` inserted immediately `before` or `after` an existing entry. |
| `kata.core.recipe.Step` | `Step(id: 'str', algorithm: 'str', version: 'int' = 1, sha256: 'str' = '', writes: 'Mapping[str, str]' = <factory>, origin: "Literal['builtin', 'library']" = 'builtin', parameters: 'Mapping[str, Any]' = <factory>, previous: 'Mapping[str, str]' = <factory>, at: 'Mapping[str, tuple[str, str \| None]]' = <factory>, live: 'Mapping[str, str]' = <factory>, sequences: 'Mapping[str, tuple[tuple[str, Any], ...]]' = <factory>, freeze: 'str \| None' = None, freeze_names: 'Mapping[str, str]' = <factory>, note: 'Any' = None, source: 'tuple[str, ...]' = ()) -> None` | One call of an algorithm. |
| `Character.step` | `step(found: 'Algorithm \| asset.Asset', writes: 'str \| Mapping[str, str]', *, id: 'str \| None' = None, note: 'Any' = None, **arguments: 'Any') -> 'Step'` | A step that calls an algorithm, a built-in one or an asset from `library.get(id)`, not yet in the recipe. |
| `Character.apply` | `apply(found: 'Algorithm \| asset.Asset', writes: 'str \| Mapping[str, str]', *, id: 'str \| None' = None, note: 'Any' = None, **arguments: 'Any') -> 'Character'` | Append a step calling `found` to the recipe and return the updated character with a receipt. |
| `Character.apply_steps` | `apply_steps(steps: 'Iterable[StepSpec]') -> 'Character'` | The character with several steps appended in a single evaluation and receipt. |
| `Character.revise` | `revise(id: 'str \| Mapping[str, Mapping[str, Any]]', **parameters: 'Any') -> 'Character'` | Change parameters of a step or a use, or of several at once, where one alone would not fit the others: |
| `Character.replace` | `replace(id: 'str', found: 'Algorithm \| asset.Asset', writes: 'str \| Mapping[str, str] \| None' = None, *, note: 'Any' = Ellipsis, **arguments: 'Any') -> 'Character'` | Replace an existing step or use in place while keeping its `id` and position. |
| `Character.insert` | `insert(found: 'Algorithm \| asset.Asset', writes: 'str \| Mapping[str, str] \| None' = None, *, before: 'str \| None' = None, after: 'str \| None' = None, id: 'str \| None' = None, note: 'Any' = None, **arguments: 'Any') -> 'Character'` | Insert a new step or shared-recipe use immediately `before` or `after` an existing entry. |
| `Character.remove` | `remove(id: 'str') -> 'Character'` | The character with the named entry deleted from its recipe. |
| `Character.move` | `move(id: 'str', *, before: 'str \| None' = None) -> 'Character'` | The character with the named entry moved before another entry (or to the end). |
| `Character.at` | `at(step: 'str') -> 'Character'` | The character as it was after `step`. |
| `Character.changed` | `changed(changed: 'Recipe', *, op: 'str' = 'changed', **summary: 'Any') -> 'Character'` | The character with another recipe, and the receipt of the difference; raises if it cannot be built. |
| `Character.report` | `report(step_id: 'str') -> 'dict[str, Any] \| None'` | The report dictionary produced by `step_id`, or None when that step returns no report. |
| `Character.reports` | `@property reports -> dict[str, dict[str, Any]]` | Every non-None reachable step report in recipe order, keyed by step id (skipping pending steps). |
| `Character.warnings` | `@property warnings -> tuple[str, ...]` | The warnings about results that still stand in a slot. `earlier_warnings` has those later steps wrote over. |
| `Character.earlier_warnings` | `@property earlier_warnings -> dict[str, dict[str, list[str]]]` | The warnings about a result that no slot holds any more: `{warning: {slot: [steps that wrote it since]}}`. |
| `Character.trace` | `trace(slot: 'str', point_ids: 'Iterable[int]', *, follow_inputs: 'bool' = True) -> 'list[str]'` | Steps that created, removed or changed the points and their upstream sources, once each in recipe order. |
| `Character.trace_details` | `trace_details(slot: 'str', point_ids: 'Iterable[int]', *, follow_inputs: 'bool' = True) -> 'list[tuple[str, str, tuple[str, ...]]]'` | As `trace`, with a (slot, step ID, source locations) tuple per contributing output in recipe order. |
| `Character.to_dot` | `to_dot(*, name: 'str' = 'recipe') -> 'str'` | The evaluated recipe graph as read-only Graphviz DOT text. |
| `Character.plan` | `plan(changed: 'Recipe') -> 'list[str]'` | The steps another recipe would run, by fingerprint alone. |
| `Character.freeze` | `freeze(id: 'str', value: 'value.Value \| dict[str, value.Value] \| None' = None, *, note: 'Any' = None) -> 'Character'` | Keep a step's value from now on: the one it has, or `value`, which is how to fill a pending step. |
| `Character.unfreeze` | `unfreeze(id: 'str') -> 'Character'` | The character with a frozen step going by its algorithm again: computed, or pending without its code. |
| `Character.share` | `share(id: 'str', recipe: 'Recipe \| None' = None, *, outer: 'Mapping[str, Mapping[str, Any]] \| None' = None, parameters: 'Mapping[str, Mapping[str, Any]] \| None' = None, include_frozen: 'bool' = False, **about: 'Any') -> 'asset.Asset'` | Store a recipe, this character's unless another is given, in the Library as a shared recipe. |
| `Character.use` | `use(shared: 'asset.Asset', *, id: 'str \| None' = None, prefix: 'str' = '', outer: 'Mapping[str, str] \| None' = None, **parameters: 'Any') -> 'Character'` | Append a use of a shared recipe. |
| `Character.writers` | `writers(slot: 'str') -> 'list[str]'` | The steps that write a slot, in order. |
| `Character.attributes` | `attributes(slot: 'str') -> 'dict[str, dict[str, Any]]'` | The attributes of a slot's value: element, type and rows of each. |
| `Character.steps` | `@property steps -> tuple[Step, ...]` | The recipe with every use expanded. |
| `Character.sources` | `@property sources -> dict[str, tuple[str, ...]]` | Call-site provenance for each expanded step that recorded one (`step id -> (file:line, ...)`). |
| `Character.values` | `@property values -> Mapping[str, value.Value]` | Every slot and its value. |
| `Character.pending` | `@property pending -> list[str]` | The step IDs passed over because their code or an asset is missing here and no value was given by `freeze`. |
| `Character.parts` | `@property parts -> dict[str, list[dict[str, Any]]]` | Each slot that holds a Geometry, and the assets its steps name. |
| `Character.made_into` | `@property made_into -> dict[str, dict[str, str]]` | Each slot other values of its kind were made from: `{slot: {slot made from it: step id}}`. |
| `Character.connections` | `@property connections -> list[dict[str, Any]]` | Each step that reads another slot live: its id, what it writes, and what it reads. |

## Algorithms & Queries by Module

Each built-in algorithm or query is imported directly from its module and can be inspected with `kata.spec(id)`.

### `kata.algorithms.anatomy`

Read anatomy and standardize imported parts. Import via `from kata.algorithms.anatomy import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `anatomy` | query | Read landmarks, curves, sections and anthropometric measurements on the supplied parts in rest space. | — |
| `annotate` | query | Standardize imported parts and return external-read keys plus the annotation report. | — |

### `kata.algorithms.body`

Fit anatomy and edit body proportions. Import via `from kata.algorithms.body import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `body_proportion` | step | Edit segment lengths, profiles, joint targets and an optional continuous skin mesh. | `cuff_mode: Literal['rigid', 'fixed']` |
| `cuff_check` | query | Measure modular basemodel open-loop cuffs: vertex counts, planarity, edge lengths, symmetry and alignment. | `symmetry_axis: Literal['x', 'y', 'z']` |
| `muscle_profile` | step | Shape each shell along long_axis with transverse width_axis and fixed points. | — |
| `muscle_shape` | step | Taper a muscle between two patches of points by relative surface distance. | — |
| `structure_align` | step | Fit segment bones under closed skin and carry their muscles to target joints in metres. | — |

### `kata.algorithms.connect`

Making one geometry follow others. Import via `from kata.algorithms.connect import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `bind` | step | Capture how `driven` sits on its supports; `follow` reads the binding. Each support goes by a name. | `BindConnectionSpec.weight: (float \| Sequence[float]) [0, 1]`, `BindCoverSpec.reach_m: float > 0`, `BindCoverSpec.fat_m: float >= 0`, `BindCoverSpec.smooth: int >= 0`, `BindMeetSpec.at: float [0, 1]`, `BindMeetSpec.gap_m: float finite`, `BindMeetSpec.fade_m: float >= 0` |
| `follow` | step | Carry `driven` with its supports from where the binding captured them. | — |

### `kata.algorithms.curve`

Part-agnostic directed-tree curve RMF resampling, spatial field deformation, and curve modifiers. Import via `from kata.algorithms.curve import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `align_normal` | step | Align `point["curve_normal"]` to `surface` outward normals blended along `curve_u` into Wang 2008 RMF. | `min_inner_clearance_m: float >= 0 \| None`, `max_outer_clearance_m: float >= 0 \| None` |
| `clump` | step | Apply generic multi-level hierarchical curve clumping with profile ramp, twist, and group isolation. | `clump_count: int >= 1 \| None`, `twist_deg: float finite`, `crossover_rate: float [0, 1]`, `seed: int [0, 18446744073709551615]` |
| `curl_noise_3d` | query | Evaluate deterministic RMS-normalized divergence-free 3D curl-noise vectors at `(N, 3)` positions. | `kind: Literal['perlin', 'simplex', 'cellular', 'value']`, `seed: int [-2147483648, 2147483647]`, `frequency: float > 0`, `octaves: int >= 1`, `lacunarity: float > 0`, `gain: float >= 0` |
| `curve_braid` | step | Weave unbranched spine curves into surface-seated, interlocked multi-strand braids in local RMF space. | `pattern: Literal['three_strand', 'fishtail', 'french', 'dutch', 'rope_twist', 'four_strand_flat', 'four_strand_round']`, `crossings: float > 0 \| None`, `width_m: float > 0 \| None`, `depth_m: float > 0 \| None`, `taper: float [0, 1]`, `start_u: float [0, 1]`, `end_u: float [0, 1]`, `samples: int >= 4 \| None`, `strand_width_scale: float > 0`, `feed_pairs: int >= 0`, `feed_end_u: float (0, 1] \| None`, `tightness: float [0, 1]`, `strand_bank_deg: float [-85, 85]`, `flatten_ratio: float (0, 1] \| None`, `seat_clearance_m: float >= 0` |
| `curve_clump_bundle` | step | Expand directed-tree curves into multi-blade bundles along continuous root-to-tip paths. | `flank_count: int >= 0`, `flank_spread_scale: float >= 0`, `flank_width_scale: float > 0`, `flank_length_stagger: float [0, 0.8]`, `flank_phase_jitter: float [0, 1]`, `flank_tip_splay: float >= 0`, `liner_count: int >= 0`, `liner_offset_m: float >= 0`, `liner_width_scale: float > 0`, `detail_count: int >= 0`, `detail_curl_amplitude_m: float >= 0`, `detail_curl_frequency: float > 0`, `detail_width_scale: float > 0`, `asymmetry: float [0, 1]`, `seed: int [-2147483648, 2147483647]` |
| `curve_curvature` | query | Measure read-only discrete arc-length curvature diagnostics across every directed-tree curve chain. | — |
| `curve_fair` | step | Fair directed-tree curves with an unconditionally stable SPD screened biharmonic solver. | `smooth: float >= 0`, `laplacian_weight: float >= 0 \| None`, `biharmonic_weight: float >= 0 \| None`, `transport: Literal['rmf', 'none']` |
| `curve_field_deform` | step | Deform directed-tree curves by shared Eulerian wave, 3D curl-noise, vortex, gravity, and radial fields. | `wave_amplitude: float finite`, `wave_frequency: float finite`, `wave_direction: tuple[float, float, float] finite`, `wave_axis: tuple[float, float, float] finite`, `wave_phase: float finite`, `curl_amplitude: float finite`, `curl_frequency: float finite`, `curl_seed: int [-2147483648, 2147483647]`, `curl_octaves: int [-2147483648, 2147483647]`, `curl_lacunarity: float finite`, `curl_gain: float finite`, `curl_kind: Literal['perlin', 'simplex', 'cellular', 'value']`, `vortex_angle_deg: float finite`, `vortex_origin: tuple[float, float, float] finite`, `vortex_axis: tuple[float, float, float] finite`, `vortex_falloff_m: float > 0 \| None`, `gravity: (float \| tuple[float, float, float]) finite`, `radial_expand: float finite`, `radial_origin: tuple[float, float, float] finite`, `start_u: float finite`, `end_u: float finite`, `envelope_power: float > 0`, `transport: Literal['rmf', 'none']` |
| `curve_gather` | step | Gather selected curves into a ponytail or tied bundle at a fraction of each length or a shared plane. | `center: tuple[float, float, float] finite`, `axis: tuple[float, float, float] finite \| None`, `cinch_mode: Literal['u_norm', 'plane']`, `radius_m: float >= 0`, `gather_u: float [0, 1]`, `width_before: float > 0`, `width_after: float > 0`, `strength: float [0, 1]`, `flare: float finite`, `min_clearance_m: float >= 0` |
| `curve_helix` | step | Curl selected strands into single or multi-ribbon tapered drill helices in local RMF space. | `radius_m: (float \| Sequence[float]) >= 0`, `turns: float finite`, `pitch_m: float > 0 \| None`, `eccentricity: float [0, 1]`, `phase_deg: float finite`, `spatial_phase: float finite`, `taper: float [0, 1]`, `taper_power: float > 0`, `start_u: float [0, 1]`, `end_u: float [0, 1]`, `ramp_u: float >= 0`, `handedness: float finite`, `strands: int >= 1`, `strand_phase_offset_deg: float finite \| None`, `strand_radius_scale: (float \| Sequence[float]) > 0 \| None`, `normal_mode: Optional[Literal['cone_tangent', 'outward', 'rmf']]`, `ribbon_bank_deg: float [-180, 180]` |
| `curve_indent_by_collider` | step | Press directed curves inward toward an impenetrable backing `surface` beneath external `pressers`. | `min_surface_clearance_m: float >= 0`, `presser_clearance_m: float >= 0`, `band_falloff_m: float > 0`, `thickness_compress: float [0, 1]`, `shoulder_bulge: float >= 0`, `transport: Literal['rmf', 'none']` |
| `curve_knot` | step | Generate parametric folded-loop, rosette, figure-eight, torus-coil, or bun directed-tree curves. | `pattern: Literal['rosette', 'figure_eight', 'torus_coil', 'folded_bun']`, `center: tuple[float, float, float] finite`, `axis: tuple[float, float, float] finite \| None`, `up: tuple[float, float, float] finite \| None`, `radius_m: float > 0`, `lobes: int >= 1`, `layers: int >= 1`, `turns: float > 0`, `samples: int >= 8`, `width_m: float > 0`, `thickness_m: float > 0`, `tuck_center: float [0, 0.9]`, `overlap_lift_m: float >= 0`, `ribbon_roll_deg: float [-85, 85]`, `tilt_deg: float [-60, 60]`, `seat_offset_m: float >= 0` |
| `curve_resample` | step | Resample directed-tree curves along arc length with spline interpolation, curvature adaptation, and RMF. | `step_m: float > 0 \| None`, `count: int >= 2 \| None`, `curvature_weight: float >= 0`, `max_turn_deg: float (0, 180) \| None`, `interpolation: Literal['linear', 'catmull_rom', 'cubic_bspline']` |
| `curve_resolve_overlap` | step | Resolve curve-to-curve overlaps with a deterministic BVH iterative PBD clearance solver. | `min_clearance_m: float >= 0`, `min_surface_clearance_m: float >= 0`, `radius_mode: Literal['thickness', 'width', 'anisotropic']`, `iterations: int >= 1`, `stiffness: float (0, 1]`, `root_pin_u: float [0, 1]`, `root_fade_u: float [0, 1]`, `max_push_m: float > 0 \| None`, `convergence_tol_m: float >= 0`, `transport: Literal['rmf', 'none']` |
| `curve_sub_strands` | step | Generate secondary sub-strand curves offset in local RMF frame with deterministic 3D curl-noise jitter. | `count: int >= 1`, `width_scale: float > 0`, `thickness_scale: float >= 0`, `lateral_offset_m: float >= 0 \| None`, `normal_offset_m: float finite`, `jitter_amplitude_m: float >= 0`, `jitter_frequency: float finite`, `root_taper: float > 0`, `tip_taper: float >= 0`, `seed: int [-2147483648, 2147483647]` |
| `curve_wrap_surface` | step | Wrap uniformly angularly spaced spiral/loop curves around a target manifold shell `surface`. | `strands: int >= 1`, `turns: float > 0`, `samples: int >= 4`, `axis: tuple[float, float, float] finite \| None`, `origin: tuple[float, float, float] finite \| None`, `clearance_m: float >= 0`, `width_m: float > 0`, `thickness_m: float > 0`, `start_latitude_deg: float (-89, 89)`, `end_latitude_deg: float (-89, 89)`, `phase_deg: float finite`, `handedness: float finite`, `layer_step_m: float >= 0`, `tuck_depth_m: float >= 0`, `tuck_u: float (0, 0.5]` |
| `interpolate_guides` | step | Interpolate guide curves onto scattered `roots` via group-isolated kNN in local surface tangent frames. | `k: int >= 1`, `length_jitter: float [0, 1)`, `seed: int [0, 18446744073709551615]` |

### `kata.algorithms.deform`

Deforming geometries and skeletons with smooth fields and per-vertex displacements. Import via `from kata.algorithms.deform import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `cage_bind` | step | Bind target `geometry` points to a tetrahedral or surface `cage`. | `method: Literal['auto', 'tet', 'mvc', 'green', 'surface']`, `exterior: Literal['rigid', 'affine']` |
| `cage_deform` | step | Deform `geometry` using a `cage_bind` binding and a `Geometry`, `soft_solve` or `Volume` `Data` `cage`. | `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `deform` | step | Deform a geometry with a resolved field `Data`, updating normals, morphs and any `rest` shape. | `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `deform_field` | step | Resolve field terms and optional controls into a world-coordinate field Data. | `controls: Mapping[str, float] finite \| None` |
| `deform_residual` | step | Add only the deformation that following supports did not already give a driven geometry. | `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `deform_skeleton` | step | Move skeleton joints to follow a deformed skinned geometry and update inverse bind matrices. | `tolerance: float >= 0` |
| `displace` | step | Apply raw per-point displacements `(N, 3)` in meters, carrying normals, morphs and any `rest` shape. | `transport: Literal['surface', 'vertex']`, `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `displace_points` | query | Read-only query: where `points` `(N, 3)` would move under a resolved `field`. | — |
| `envelope_relief` | step | Transfer smooth, silhouette-preserving relief from enclosed or nearby obstacle layers onto `geometry`. | `thickness_m: float >= 0`, `reach_m: float > 0`, `blend_m: float >= 0`, `smooth_radius_m: float >= 0`, `bending_weight: float [0, 1]`, `relief_strength: float >= 0`, `preserve_silhouette: float [0, 1]`, `silhouette_radius_m: float > 0 \| None`, `inward_scale: float >= 0`, `max_outward_m: float >= 0 \| None`, `max_inward_m: float >= 0 \| None`, `min_clearance_m: float >= 0 \| None`, `ReliefGroup.thickness_m: float >= 0`, `ReliefGroup.reach_m: float > 0`, `ReliefGroup.blend_m: float >= 0`, `ReliefGroup.smooth_radius_m: float >= 0`, `ReliefGroup.bending_weight: float [0, 1]`, `ReliefGroup.relief_strength: float >= 0`, `ReliefGroup.preserve_silhouette: float [0, 1]`, `ReliefGroup.silhouette_radius_m: float > 0 \| None`, `ReliefGroup.inward_scale: float >= 0`, `ReliefGroup.weight: float >= 0` |
| `geodesic_weights` | query | Compute surface weights for handles named by the caller, one column per handle. | `mode: Literal['harmonic', 'voronoi']`, `geodesic_band_m: float > 0 \| None` |
| `harmonic_pose` | step | Re-pose an unrigged surface with harmonic handle weights and dual quaternion skinning. | `mode: Literal['harmonic', 'voronoi']`, `geodesic_band_m: float > 0 \| None` |
| `patch_sculpt` | step | Lift, slide and roll a drifting crest on a rectangular quad patch. | `window: tuple[float, float, float, float] [0, 1]`, `radii: tuple[float, float] > 0`, `peak: tuple[float, float] finite`, `edge: Optional[Literal['left', 'right']]`, `height: float finite`, `slide: float finite`, `twist_deg: float finite`, `normal_mode: Literal['row', 'surface']`, `domain: tuple[float, float] [0, 1]` |
| `rbf_warp` | step | Warp a `Geometry` or `Skeleton` with a 3D sparse-landmark RBF + affine spatial warp. | `kernel: Literal['thin_plate', 'biharmonic', 'wendland']`, `smoothing: float >= 0`, `support_radius: float > 0 \| None` |
| `resolve_clearance` | step | Push overlapping layers clear of obstacles and report remaining vertex and face crossings. | `clearance_m: float >= 0`, `falloff_m: float >= 0`, `smooth_iters: int >= 0`, `max_shift_m: float > 0 \| None` |
| `surface_conform` | step | Conform contact vertices of `geometry` onto `support` with smooth ARAP, Poisson, or harmonic falloff. | `falloff: Literal['arap', 'poisson', 'harmonic']`, `falloff_m: float > 0 \| None`, `iterations: int >= 0`, `transport: Literal['surface', 'vertex']`, `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `surface_relax` | step | Relax `geometry` along `target` with optional X=0 symmetry and 1D feature-curve locks, preserving attributes. | `iterations: int >= 0`, `step: float [0, 1]`, `mode: Literal['laplacian', 'equalize', 'isotropic']`, `max_aspect: float >= 1`, `corner_angle_deg: float [0, 180]`, `boundary: Literal['fix', 'slide', 'free']`, `max_slide_m: float > 0 \| None`, `min_normal_dot: float [-1, 1]`, `transport: Literal['surface', 'vertex']`, `gap: float >= 0 \| None`, `FoldPolicy.min_area_ratio: float finite`, `FoldPolicy.squashed: float finite` |
| `transfer_morphs` | step | Refit the mouth shapes, blinks and other morphs of one character to another shape of the same mesh. | `regularization: float >= 0`, `zero_threshold: float >= 0` |

### `kata.algorithms.expression`

Bake expression controls, compose named poses and audit surface motion. Import via `from kata.algorithms.expression import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `expression_bind` | step | Bake named controls from basis morphs, landmark curves and moved regions into `morph/expression.<name>`. | `iterations: int >= 0` |
| `expression_check` | query | Audit morph motion against explicit grouped controls and compounds. Joint motion requires a rig and is excluded. | `extra: Mapping[str, Mapping[str, float]] finite \| None` |
| `expression_mix` | step | Merge expression tables and mix named poses from morphs, joint turns and other expressions. | `mixes: Mapping[str, Mapping[str, float]] finite \| None` |

### `kata.algorithms.face`

Eye, brow and mouth rigs, facial layers and measurements. Import via `from kata.algorithms.face import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `brow_rig` | step | Move the brow ridges and cheeks while holding the eye rims still. | — |
| `eye_fit` | query | Read an eye off a drawing: lids traced in pixels from the inner to the outer corner, and boxes around its parts. | — |
| `eye_gaze` | step | Turn the eyes by degrees or aim at a world point, blink, smile, and take the lids along. | `yaw: float finite`, `pitch: float finite`, `blink: (float \| tuple[float, float]) [0, 1]`, `mix: Mapping[str, float] finite \| None`, `forward_axis: tuple[float, float, float] finite`, `target: tuple[float, float, float] finite \| None`, `pitch_scale_deg: float > 0 \| None` |
| `eye_layers` | step | Build the eye behind the lids of a face from `eye_rig`: iris, pupil, highlight, cornea, white, inner lid, shadow. | — |
| `eye_rig` | step | Make the eyelids of a face blink, smile and follow the gaze, and give it joints for the eyes. | — |
| `face_measure` | query | Measure an explicit rig, optionally sampling expression closures and iris travel. | `pitch_deg: float finite \| None` |
| `mouth_layers` | step | Build all-quad oral cavity, stylized upper/lower dental arches, and tongue anchored to `whole["mouth"]`. | — |
| `mouth_rig` | step | Seal the resting lip profile, tag mouth curves, and author VRM 1.0 viseme and expression morphs. | — |

### `kata.algorithms.garment`

Pattern geometry, membrane preparation and garment inspection. Import via `from kata.algorithms.garment import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `draft_from_body` | step | Draft fitted panels from face regions, stable face IDs, or face `Selector` expressions with SLIM rest patterns. | `offset_m: (float \| Mapping[str, float]) > 0`, `ease: (float \| Sequence[float]) > 0`, `smooth_iters: int >= 0` |
| `garment_align` | step | Fit a similarity to XYZ, point IDs, landmark names, or single-point `Selector` mappings. | — |
| `garment_assemble` | step | Sample panel rows in XYZ against flat rest dimensions in metres. Seams pair named interfaces. | — |
| `garment_fold` | step | Displace along normals by fold depth in metres around UV polylines. | — |
| `garment_measure` | query | Inspect strain and self crossings. Supply the pattern for panel and sewing metrics. | — |
| `garment_prepare_soft` | step | Prepare a membrane with panel-local rest metrics, grain springs, pleat hinges, and machine/elastic cords. | `gravity: tuple[float, float, float] finite`, `guide_n_m: float >= 0`, `thickness_m: float >= 0 \| None` |
| `garment_seam_anchors` | query | Sample a seam or interface by fractional material arc length as stable face anchors. | — |
| `garment_shell` | step | Add a lining and rim. The outer sheet keeps its point and face IDs. | `thickness_m: float >= 0` |

### `kata.algorithms.hair`

Anime hair guide construction, closed-section card sweeping, continuous canopy detachment, and rail lofting. Import via `from kata.algorithms.hair import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `hair_canopy` | step | Sweep a canopy that splits into locks at `split_u` and check it against optional `body` and `cover` surfaces. | `split_u: (float \| Sequence[float]) (0, 1)`, `flute_depth: (float \| Sequence[float \| Sequence[float]] \| Mapping[str \| int, float \| Sequence[float]]) [0, 1]`, `seam_depth_m: float >= 0 \| None`, `section: Literal['flat', 'crescent', 'diamond', 'blade', 'm_ridge', 'wedge']`, `grooves: int [0, 4]`, `groove_depth: float [0, 1]`, `groove_open_u: float [0, 1]`, `tip: Optional[Literal['welded_point', 'quad_chisel', 'blunt_cap']]`, `tip_width: float [0, 1] \| None`, `tip_thickness: float [0, 1] \| None`, `taper_from: float [0, 1) \| None`, `root_flatness: float [0, 1]`, `cut_tip: Literal['feathered', 'blunt']`, `max_turn_deg: float (0, 180) \| None`, `root_thickness_floor: float [0, 1]`, `uv_pad: float [0, 0.45)`, `uv_layout: Literal['single_row', 'atlas_rows', 'shared_slots']`, `uv_density: Literal['area', 'equal']`, `uv_slots: int >= 1`, `release_aspect: float > 0`, `release_rings: int [1, 64]`, `custom_section: Sequence[Sequence[float]] finite \| None`, `custom_creases: Sequence[int] >= 0 \| None` |
| `hair_cards` | step | Sweep directed-tree edge-curve `Geometry` IR into anime hair cards with manifold Y-splits and dual UV. | `section: Literal['flat', 'crescent', 'diamond', 'blade', 'm_ridge', 'wedge']`, `grooves: int [0, 4]`, `groove_depth: float [0, 1]`, `groove_open_u: float [0, 1]`, `tip: Optional[Literal['welded_point', 'quad_chisel', 'blunt_cap']]`, `tip_width: float [0, 1] \| None`, `tip_thickness: float [0, 1] \| None`, `taper_from: float [0, 1) \| None`, `root_flatness: float [0, 1]`, `cut_tip: Literal['feathered', 'blunt']`, `max_turn_deg: float (0, 180) \| None`, `root_thickness_floor: float [0, 1]`, `uv_pad: float [0, 0.45)`, `uv_layout: Literal['single_row', 'atlas_rows', 'shared_slots']`, `uv_density: Literal['area', 'equal']`, `uv_slots: int >= 1`, `release_aspect: float > 0`, `release_rings: int [1, 64]`, `custom_section: Sequence[Sequence[float]] finite \| None`, `custom_creases: Sequence[int] >= 0 \| None` |
| `hair_guides` | step | Build directed-tree edge-curve `Geometry` IR with standard curve attributes and region masks. | — |
| `hair_sheet` | step | Loft two edge rails and an optional third crest rail for varying thickness and ridge position. | `section: Literal['flat', 'crescent', 'diamond', 'blade', 'm_ridge', 'wedge']`, `tip: Literal['welded_point', 'quad_chisel', 'blunt_cap']`, `thickness_m: float >= 0 \| None`, `root_flatness: float [0, 1]`, `root_thickness_floor: float [0, 1]`, `samples: int >= 2 \| None`, `uv_pad: float [0, 0.45)`, `uv_layout: Literal['single_row', 'atlas_rows', 'shared_slots']`, `uv_density: Literal['area', 'equal']`, `uv_slots: int >= 1`, `custom_section: Sequence[Sequence[float]] finite \| None`, `custom_creases: Sequence[int] >= 0 \| None` |

### `kata.algorithms.layer`

Draw strokes on a surface, and seat or transfer motion to layers over it. Import via `from kata.algorithms.layer import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `layer_seat` | step | Seat a rigid base region along the outward axis on a driver region. | `axis: tuple[float, float, float] finite`, `clearance: float finite`, `tolerance: float >= 0` |
| `layer_strip` | step | Draw strokes on a surface from a few points and widths: eyelash, eyeliner, eyelid crease, brow, lips, trim. | `lift_m: float >= 0`, `spacing_m: float > 0`, `Stroke.width: (float \| Sequence[float]) >= 0 \| None`, `Stroke.depth: (float \| Sequence[float]) >= 0 \| None`, `Stroke.rear_share: float [0, 1]`, `Stroke.bevel: float [0, 1]`, `Stroke.under: float [0, 1]`, `Stroke.lift_m: float >= 0`, `Stroke.uv: Sequence[float] finite \| None` |
| `layer_transfer` | step | Take skin and morphs from a driver, at stable face anchors or at the nearest points of one of its regions. | — |

### `kata.algorithms.mesh`

Mesh geometry steps (weld, mirror, combine, extract_faces, tag_region, set_deliver and others) and queries. Import via `from kata.algorithms.mesh import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `boundary_loops` | query | Ordered stable point IDs of each closed open-boundary loop. UV seams are not boundaries. | — |
| `cap_holes` | step | Fill every open polygon boundary loop with a centroid triangle fan of coherent outward winding. | — |
| `combine` | step | Attach parts such as a head or hands to the open rims of a body, or join any meshes into one. | `weld_tolerance_m: float >= 0 \| None` |
| `cull_faces` | step | Remove faces occluded behind one or more cover geometries, such as skin hidden under layered clothes. | `mode: Literal['visibility', 'rays', 'inside']`, `clearance_m: float finite`, `max_distance_m: float >= 0 \| None`, `cone_deg: float [0, 90) \| None`, `coverage: float (0, 1]`, `margin_rings: int >= 0` |
| `extract_faces` | step | Keep selected faces, loose pieces or one side of a seam, or recover a welded part with its original IDs. | `pieces: (int \| Sequence[int]) >= 0 \| None` |
| `flip_caps` | step | Flip outer edges of interior three-face caps until none remain or caps repeat. | — |
| `flip_faces` | step | Turn faces over, so that they look the other way: reverse their winding and flip their normals. | — |
| `intersecting_faces` | query | Where a surface passes through itself, or through `b`: pairs of stable face IDs, each pair once. | `touch: float finite \| None` |
| `intersecting_faces_diff` | query | Compare crossing and touching polygon face pairs before and after an edit by stable face ID. | `touch: float finite \| None` |
| `intersecting_pairs` | query | Batched triangle intersection checks across named geometries, building each BVH once in parallel. | `touch: float >= 0 \| None`, `max_pairs: int >= 0` |
| `locate` | query | Tell which place of the model faces are, and how to look at it: for the IDs a report or a query gives. | — |
| `mirror` | step | Make the other side: a right hand, foot, eye, ear or sleeve from the left one, with its skeleton and its names. | `axis: Literal['x', 'y', 'z']`, `uv_mode: Literal['flip', 'offset_u', 'keep']` |
| `pieces` | query | List loose pieces of a polygon mesh (connected components), largest face count first. | — |
| `ray_hits` | query | Shoot rays `(origins, directions)` at a surface, or at one `face["region/<name>"]`, and say where they hit. | — |
| `repetition_report` | query | Measure boundary extrema and compare ordered tracks at common arc-length stations. | `flat_eps: float >= 0`, `samples: int >= 2` |
| `seam_check` | query | Validate two open polygon geometries across an open boundary interface before welding. | `tolerance_m: float finite`, `expected_open_loops: int >= 0 \| None` |
| `seam_sync` | step | Fit the open border of `target` to that of `source`, closing the gap at a neck or wrist; no point or ID changes. | `position_blend: float [0, 1]`, `transition_rings: int >= 0`, `max_distance_m: float >= 0` |
| `set_deliver` | step | Say whether a part is finished: `True` exports it, `False` keeps it out of every exported file. | — |
| `set_landmarks` | step | Name places on the surface by point ID, existing landmark, single-point name/selector, or closest XYZ. | — |
| `sheets` | step | Connect named sample grids into one triangulated Geometry with station-based stable IDs. | — |
| `stitch_seam` | step | Align, blend, unify normals, skin weights and UV orientation, and weld or keep-split `part` onto `host`. | `align: Literal['similarity', 'rigid', 'none']`, `mode: Literal['weld', 'keep_split']`, `balance: float [0, 1]`, `normal_mode: Literal['average', 'host', 'part']`, `skin_mode: Literal['blend', 'host', 'part']`, `transition_rings: int >= 0` |
| `symmetry_map` | query | Compute deterministic bilateral mirror pairing by stable `uint64` point ID across `coord[axis] == center`. | `axis: Literal['x', 'y', 'z']`, `center: float finite`, `tolerance_m: float > 0` |
| `tag_region` | step | Name a line of edges or a group of faces, so that later steps can take the name for point, edge or face IDs. | — |
| `vertex_normals` | query | Smooth unit vertex normals (meshoptimizer), averaged across equal-position seams. | — |
| `weld` | step | Weld split seams by merging points at equal positions or in the same grid cell into the first of them. | `grid_m: float > 0 \| None` |

### `kata.algorithms.rig`

Skeleton construction, binding and posing. Import via `from kata.algorithms.rig import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `append_chains` | step | Append chains of named model-space pivots under a common parent: bones for fingers, hair, a tail or a skirt. | — |
| `attach_joints` | step | Hang a branch skeleton's joints below `joint`, or union two disjoint-root skeletons when `joint is None`. | `overlap: Literal['refuse', 'merge', 'replace']` |
| `cluster_chains` | step | Give the strands that shall move chains of joints below `parent`: locks of hair, a pony tail, ribbons, a skirt. | `symmetry_axis: Optional[Literal['x', 'y', 'z']]` |
| `eval_pose_driver` | step | Evaluate a fitted pose driver at arbitrary `turns` or `pose` and scalar `controls`. | `space: Literal['model', 'local']`, `controls: Mapping[str, float] finite \| None` |
| `fit_colliders` | step | Fit tight VRM-1.0-compatible sphere and capsule colliders in joint-local frames. | `kind: Literal['auto', 'sphere', 'capsule']`, `margin_m: float >= 0`, `max_colliders_per_joint: int >= 1`, `capsule_aspect: float > 1`, `min_weight: float [0, 1]`, `max_shrink_ratio: float [0, 1] \| None` |
| `fit_pose_driver` | step | Fit a pose-space RBF driver over scattered training poses and optional scalar controls. | `scalar_controls: Mapping[str, Mapping[str, float]] finite \| None`, `morph_weights: Mapping[str, Mapping[str, float]] finite \| None`, `kernel: Literal['wendland', 'thin_plate', 'multiquadric']`, `radius: float > 0 \| None`, `regularization: float >= 0` |
| `joint_frames` | query | Solve transforms and reach targets from a skeleton or explicit joint frames. | — |
| `merge_drivers` | step | Merge a branch's rotation drivers into the drivers of the assembled skeleton after `attach_joints`. | `overlap: Literal['refuse', 'merge', 'replace']` |
| `pose_rigid` | step | Move a rigid geometry from a rest frame or the joint's bind frame. | — |
| `pose_skeleton` | step | Pose a skeleton with model or local turns, transforms, reach targets, a rig pose or a fitted sample. | `space: Literal['model', 'local']`, `Move.move: tuple[float, float, float] finite`, `Reach.at: tuple[float, float, float] finite`, `Reach.pole: tuple[float, float, float] finite`, `Reach.normal: tuple[float, float, float] finite` |
| `propose_helpers` | step | Propose and append helper joints where linear blend skinning residuals exceed `min_error_m`. | `max_helpers: int >= 1`, `min_error_m: float >= 0`, `symmetry_axis: Optional[Literal['x', 'y', 'z']]` |
| `prune_joints` | step | Keep named joints in hierarchy order while preserving model-space frames. | — |
| `rename_joints` | step | Rename joints without changing the rows. | — |
| `retarget` | step | Merge weights onto the nearest mapped ancestor and replace the skin palette. | — |
| `rig_pose` | step | Sample two-axis coupling grids and apply their glide constraints. | — |
| `rig_refit` | step | Resolve points, joint pivots, centers, regions, landmarks and weighted mixtures before moving any pivot. | — |
| `sheet_chains` | step | Extract symmetry-paired radial/columnar spring-bone chains from a polygon garment sheet mesh. | `chains: int >= 1`, `bones_per_chain: int >= 1`, `symmetry_axis: Literal['x', 'y', 'z']`, `start: float [0, 1)` |
| `spring_bones` | step | Make chains of joints sway, bounce and jiggle in a game engine: springs for hair, skirts, ears and tails. | `stiffness_force: (float \| Sequence[float] \| Mapping[str, float \| Sequence[float]]) >= 0 \| None`, `drag_force: (float \| Sequence[float] \| Mapping[str, float \| Sequence[float]]) [0, 1] \| None`, `gravity_power: (float \| Sequence[float] \| Mapping[str, float \| Sequence[float]]) >= 0 \| None`, `gravity_dir: tuple[float, float, float] finite`, `hit_radius: (float \| Sequence[float] \| Mapping[str, float \| Sequence[float]]) >= 0 \| None` |
| `twist_chain` | step | Add evenly spaced twist joints from `parent` to its child joint, with VRM-1.0-valid roll/aim drivers. | `count: int >= 1`, `axis: Optional[Literal['X', 'Y', 'Z']]`, `weights: Sequence[float] [0, 1] \| None`, `mode: Literal['distal', 'proximal']` |
| `world_matrices` | query | Return model matrices in joint order. | — |

### `kata.algorithms.sculpt`

Soft selection, sculpt brushes, curve-guided strokes and partial point holds. Import via `from kata.algorithms.sculpt import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `hold_points` | step | Hold chosen points (and their `rest` coordinates, when present) where `reference` has them. | — |
| `proximity_weights` | query | Select points by distance to another surface or to a nearby fold of the same mesh. | `near_m: float >= 0`, `far_m: float > 0`, `exclude_hops: int >= 0`, `facing: Optional[Literal['opposing', 'any', 'same']]`, `falloff: Literal['smoothstep', 'cosine', 'linear']` |
| `sculpt` | step | Apply one sculpt brush (`grab`, `inflate`, `smooth`, `flatten`, `pinch`, or `crease`) over weighted vertices. | `scale: float finite`, `transport: Literal['surface', 'vertex']`, `CreaseBrushSpec.depth_m: float finite`, `CreaseBrushSpec.pinch: float finite`, `CreaseBrushSpec.toward: tuple[float, float, float] finite \| None`, `FlattenBrushSpec.normal: tuple[float, float, float] finite \| None`, `FlattenBrushSpec.through: tuple[float, float, float] finite \| None`, `PinchBrushSpec.strength: float finite`, `PinchBrushSpec.toward: tuple[float, float, float] finite \| None`, `SculptBrushSpec.grab: tuple[float, float, float] finite`, `SculptBrushSpec.inflate: float finite`, `SmoothBrushSpec.iterations: int >= 0`, `SmoothBrushSpec.strength: float finite`, `SoftSelectionSpec.at: tuple[float, float, float] finite`, `SoftSelectionSpec.extent: float > 0`, `SoftSelectionSpec.shape: tuple[float, float, float] finite`, `SoftSelectionSpec.axes: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] finite`, `SoftSelectionSpec.falloff: tuple[float, float] >= 0`, `SurfaceAnchorSpec.barycentric: tuple[float, float, float] finite` |
| `soft_select` | query | Compute soft-selection weights in `[0, 1]` on a geometry, keyed by stable point ID. | `at: tuple[float, float, float] finite \| None`, `extent: float > 0 \| None`, `shape: tuple[float, float, float] finite`, `axes: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] finite \| None`, `falloff: tuple[float, float] >= 0`, `SurfaceAnchorSpec.barycentric: tuple[float, float, float] finite` |
| `stroke` | step | Apply a curve-guided surface sculpt stroke with radius-bounded geodesic or Euclidean falloff. | `brush: Literal['crease', 'pinch', 'inflate', 'flatten', 'smooth']`, `radius_m: float > 0`, `depth_m: float finite`, `pinch: float finite`, `strength: float finite`, `iterations: int >= 0`, `falloff: tuple[float, float] [0, 1]`, `taper: tuple[float, float] [0, 0.5]`, `distance: Literal['geodesic', 'euclidean']`, `transport: Literal['surface', 'vertex']` |

### `kata.algorithms.shading`

Materials, per-face assignment, corner normals and outline normals. Import via `from kata.algorithms.shading import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `assign_material` | step | Assign a `material/<name>` slot path to all faces, chosen faces (stable IDs or names), or a named region. | — |
| `bake_ao` | step | Bake deterministic hemisphere raycast ambient occlusion into `point["ao"]` in `[0.0, 1.0]`. | `rays: int >= 1`, `max_distance_m: float > 0`, `seed: int [0, 18446744073709551615]` |
| `material_from_mtlx` | step | Convert an `.mtlx` XML text (typically from a Library preset asset) into a structured material Data value. | — |
| `material_set` | step | Create or override fields of a structured `material/<name>` Data value (`open_pbr`, `kata_toon`, `draw`). | — |
| `outline_normals` | step | Bake angle-weighted normals welded across equal positions into `point["outline_normal"]`. | `widths: (float \| Mapping[str, float] \| Sequence[float]) >= 0 \| None`, `z_offsets: (float \| Mapping[str, float] \| Sequence[float]) [-3.4028234663852886e+38, 3.4028234663852886e+38] \| None` |
| `recompute_normals` | step | Recompute unit `float32` `corner["normal"]` from polygon positions using corner-angle-weighted normals. | `angle_deg: float [0, 180] \| None` |
| `transfer_proxy_normals` | step | Transfer smooth stylized shading normals from a proxy surface, analytic dome, or internal Laplacian proxy. | `blend: float [0, 1]`, `blend_weight: (float \| Sequence[float]) [0, 1] \| None`, `smooth_iters: int >= 0`, `max_distance_m: float >= 0 \| None`, `falloff_m: float >= 0`, `radial_center: tuple[float, float, float] finite \| None`, `radial_axes: tuple[float, float, float] > 0 \| None`, `min_dot: float [-1, 1] \| None`, `min_dot_softness: float >= 0`, `crease_angle_deg: float [0, 180] \| None`, `flow_up_axis: tuple[float, float, float] finite` |

### `kata.algorithms.shape`

Changing where points are. Import via `from kata.algorithms.shape import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `apply_relief` | step | Replay detail from `shape.capture_relief` on a deformed surface by stable point ID. | `weight: float finite`, `scale_mode: Literal['preserve', 'proportional']`, `transport: Optional[Literal['geodesic']]` |
| `capture_offset` | query | Record point displacements from `before` to `after` in surface frames, with polygon fallback anchors. | `match: Literal['auto', 'id', 'topology']` |
| `capture_relief` | step | Capture surface detail for replay on a reshaped mesh with the same stable point IDs. | `radius_m: float >= 0 \| None`, `smooth_iters: int >= 0 \| None`, `preserve_volume: float [0, 1]`, `boundary: Literal['fixed', 'free']`, `frame: Literal['tangent', 'normal', 'world']` |
| `fair` | step | Smooth surface noise via implicit cotangent fairing or uniform 1-ring relaxation. | `radius_m: float >= 0 \| None`, `mode: Literal['cotangent', 'uniform']`, `relax: float [0, 1] \| None`, `preserve_volume: float [0, 1]`, `iterations: int >= 0`, `boundary: Literal['fixed', 'free']`, `transport: Literal['surface', 'vertex']` |
| `morph` | step | Keep other shapes of a geometry as its morphs: visemes, a blink, a clenched fist, any blendshape. | — |
| `offset` | step | Move chosen points, named by stable ID, each by its own delta in meters. | `frame: Literal['surface', 'world']`, `transport: Literal['surface', 'vertex']` |
| `place` | step | Put points where a result says: `result` holds the stable `id` and the `position` of each point it places. | — |
| `set_stiffness` | step | Set point stiffness from 0 (fully compliant, the default field) to 1 (rigid). | `value: float [0, 1]`, `near_m: float >= 0`, `far_m: float > 0`, `mode: Literal['replace', 'max', 'min', 'add']` |
| `symmetrize` | step | Symmetrize vertex positions, normals, `morph/*` deltas, and optional `rest` across `coord[axis] == center`. | `axis: Literal['x', 'y', 'z']`, `center: float finite`, `source: Literal['average', 'positive', 'negative']`, `blend: float [0, 1]`, `tolerance_m: float > 0` |
| `transform` | step | Move every point by a 4 by 4 matrix (row-major, applied to column vectors). | — |

### `kata.algorithms.simulate`

Solving for where soft bodies rest. Import via `from kata.algorithms.simulate import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `measure_rest` | query | Measure rest extent and closed volume in metres and cubic metres, or explain unmeasured volume. | — |
| `oriented_hinges` | step | Build a soft body Data slot with signed dihedral hinges from the current geometry. | `bending_nm: float >= 0` |
| `soft_bindings` | step | Bundle `connect.bind` outputs as fixed or sliding surface attachments for `soft_solve`. | `stiffness_n_m: float > 0`, `tolerance_m: float >= 0 \| None` |
| `soft_diagnostics` | query | Compute volumetric deformation, surface edge ratio, anchor drift and inversion preflight diagnostics. | `max_inverted_cells: int >= 0` |
| `soft_solve` | step | Balance soft bodies (solid, membrane, composite, and 1D cable layers) in quasi-static equilibrium with contact. | `iterations: int [1, 4294967295]`, `tolerance_n: float > 0`, `cross_contact_mode: Literal['strict', 'ignore_rest_overlap']`, `pair_friction: Sequence[float] >= 0`, `gravity: tuple[float, float, float] finite`, `backend: Literal['auto', 'uipc', 'stark']`, `continuation_steps: (int \| Literal['auto']) [1, 4294967295]`, `threads: int [1, 4294967295] \| None`, `SoftAttachmentSpec.gaps_m: Sequence[float] finite`, `SoftAttachmentSpec.stiffness_n_m: float > 0`, `SoftAttachmentSpec.tolerance_m: float >= 0 \| None`, `SoftLinkSpec.rest_m: float >= 0`, `SoftLinkSpec.stiffness_n_m: float > 0`, `SoftSolverSpec.near_m: float > 0`, `SoftSolverSpec.min_gap_m: float > 0`, `SoftSolverSpec.attempts: int [1, 4294967295]`, `SoftSolverSpec.halvings: int [1, 4294967295]`, `SoftSolverSpec.timeout_s: float > 0`, `SoftSolverSpec.pin_stiffness_n_m: float > 0`, `SoftSolverSpec.pin_tolerance_m: float > 0 \| None`, `SoftSolverSpec.step_reach_m: float > 0`, `SoftSolverSpec.min_contact_stiffness: float > 0`, `SoftSolverSpec.max_contact_stiffness: float > 0`, `SoftSolverSpec.friction_stick_slide_threshold: float > 0` |
| `soft_state` | step | Bundle solve results or current geometry positions into one `start` for a later solve. | — |
| `soft_volumes` | step | Bundle named `Volume` `Data` values into one `volumes` input for `soft_solve`. | — |
| `soften` | step | Make a geometry a soft body: store its material, and its shape now as the rest shape if it has none. | — |
| `spring_settle` | step | Let the springs of a posed skeleton come to rest: how hair, ribbons or a skirt hang in a pose that is held. | `dt: float > 0`, `max_steps: int >= 1`, `tolerance_m: float >= 0` |
| `spring_swing` | step | One moment of a motion with its springs swinging behind: hair in the middle of a quick turn of the head. | `over_s: float >= 0`, `at_s: float >= 0 \| None`, `dt: float > 0` |

### `kata.algorithms.skin`

Skin weights, posed samples and surface errors. Import via `from kata.algorithms.skin import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `bind_chains` | step | Bind strands to chains of joints, optionally isolating weights by region or structure. | `isolate_by: Optional[Literal['region', 'structure']]`, `metric: Literal['euclidean', 'geodesic']`, `falloff_m: float > 0`, `root_blend_m: float >= 0`, `smooth_iters: int >= 0`, `max_influences: int >= 1` |
| `bind_lines` | step | Skin weights from the lines where joints bend: finger and toe bones, an elbow, a knee, a twist, a sleeve. | `rows: int >= 0` |
| `bind_rigid` | step | Bind all points (or those in `region`) rigidly with weight 1.0 to a single named `joint`. | — |
| `closest_points` | query | Find the nearest surface points and stable face IDs, optionally filtering by normal and distance. | `max_angle_deg: float [0, 180] \| None`, `max_distance_m: float >= 0 \| None` |
| `extend_joints` | step | Remap `point["skin_joint"]` and set `whole["joints"]` to match `skeleton.names` without altering weights. | — |
| `fit_bone_transforms` | step | Fit rigid relative transforms for free joints and optional sparse skinning weights. | `limit: int [1, 2147483647]`, `iterations: int [0, 2147483647]`, `transform_iterations: int [0, 2147483647]`, `weight_iterations: int [0, 2147483647]`, `smooth: float >= 0`, `smooth_step: float >= 0`, `affine: float >= 0`, `affine_norm: float > 0`, `prior_lock: float [0, 1]` |
| `pose_skin` | step | Apply morphs before skinning with an already posed skeleton. Bake also carries morph directions. | `morphs: Mapping[str, float] finite \| None` |
| `skin_compress` | step | Rank influences and measure the loss at each supplied pose. | `limit: int [1, 4]`, `min_weight: float [0, 1)` |
| `skin_correctives` | step | Store each inverse-skinned residual as a morph named after its sample. | `base_morphs: (Mapping[str, float] \| Mapping[str, Mapping[str, float]]) finite \| None`, `threshold_m: (int \| float) >= 0` |
| `skin_fit` | step | Fit weights to named skin samples (setting whole["joints"]), optionally within a face region. | `prior_m: float >= 0`, `limit: int [1, 4]`, `SkinBending.length_m: float > 0`, `SkinBending.normal_weight: float >= 0`, `SkinStrain.length_m: float > 0`, `SkinStrain.ceiling_m: float > 0`, `SkinStrain.target: float > 0`, `SkinStrain.ratio: tuple[float, float] > 0`, `SkinStrain.passes: Sequence[int] >= 1`, `SkinStrain.settle_m: float > 0 \| None` |
| `skin_paint` | step | Replace rows by stable ID. Use joint names with a skeleton (setting whole["joints"]) or indices without one. | — |
| `skin_report` | query | Measure point errors, stretch, surface gradients and bending against a reference. | — |
| `skin_sample` | step | Pair solver or posed point IDs and positions with named skin transforms. | — |
| `smooth_weights` | step | Smooth skin weights along polygon edges, treating the copies on a seam as one point. | `iterations: int >= 0`, `relax: float [0, 1]`, `limit: int >= 1` |
| `strand_trial` | step | Try the springs in several poses and locate the deepest penetration of each chain in world space. | `over_s: float >= 0` |
| `transfer_weights` | step | Interpolate source skin weights onto `geometry`, propagating or clearing `whole["joints"]`. | `limit: int [1, 4]`, `method: Literal['robust', 'closest']`, `max_distance_ratio: float >= 0`, `max_normal_angle_deg: float [0, 180]` |

### `kata.algorithms.source`

Bringing an asset into a character. Import via `from kata.algorithms.source import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `load` | step | Ingest an initial Library or external value into a slot at branch start; returns `value` unchanged. | — |

### `kata.algorithms.surface`

Curve queries, surface construction and subdivision cages. Import via `from kata.algorithms.surface import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `clearance` | step | Push points closer than `clearance_m` to `surface` (or `surface.face["region/<region>"]`) out to `clearance_m`. | `clearance_m: (float \| Sequence[float]) finite` |
| `coverage_raycast` | query | Cast outward surface rays from `base` (or one named `region`) against `cover_parts` to measure coverage. | `max_distance_m: float >= 0` |
| `curvature` | step | Compute discrete signed mean curvature (`1/m`) and Gaussian curvature (`1/m^2`) as point attributes. | — |
| `curve_fit` | query | Turn a row of 3D points into a smooth curve with a few controls. Omit the repeated end of a closed one. | `points: (Sequence[tuple[float, float, float]] \| Mapping[str, Sequence[tuple[float, float, float]]]) finite`, `tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `tolerance_m: float > 0 \| None` |
| `curve_lift` | query | Lift 2D polylines from one or more calibrated views into a named 3D cubic curve with geometric diagnostics. | `pairing: Literal['epipolar', 'paired']`, `offset_m: float finite`, `tolerance_m: float > 0 \| None` |
| `curve_sample` | query | Get points along a curve: evenly spaced, or at given fractions or distances. | `count: int [2, 4294967295] \| None`, `t: (Sequence[float] \| Mapping[str, Sequence[float]]) [0, 1] \| None`, `s_m: (Sequence[float] \| Mapping[str, Sequence[float]]) >= 0 \| None`, `tolerance_m: float > 0 \| None`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None` |
| `curve_set` | step | Build named curves for `subd_fit`, `subd_measure` and `sculpt.stroke`, sharing positions by anchor name. | `anchors: Mapping[str, tuple[float, float, float]] finite \| None`, `GuideCurve.normals: Mapping[str, tuple[float, float, float]] finite`, `GuideCurve.tolerance_m: float > 0`, `GuideCurve.normal_tolerance_deg: float > 0` |
| `curve_trace` | query | Draw a smooth named curve on a surface through a few picked points, and say how well it lies there. | `points: Sequence[tuple[float, float, float]] finite`, `follow: Optional[Literal['groove', 'ridge']]`, `reach_m: float > 0 \| None`, `tolerance_m: float > 0 \| None` |
| `extract_strands` | step | Extract directed edge-curve centerlines and open-sheet fallback shells from a strand mesh. | `samples: int >= 2`, `min_length_m: float > 0`, `max_aspect_ratio: float > 0`, `uv_monotone_threshold: float [0, 1]`, `persistence_ratio: float [0, 1]`, `fallback_thickness_m: float > 0`, `min_component_triangles: int >= 0` |
| `heat_distance` | query | Compute smooth geodesic distances from 3D `seeds` across a manifold surface via the Heat Method. | `seeds: Sequence[tuple[float, float, float]] finite` |
| `round_facets` | query | Turn a low-poly surface into the smooth shape its shading suggests, as many small triangles. | `angle_deg: float [0, 180]` |
| `scatter_points` | step | Scatter deterministic weighted Poisson-disk / blue-noise points on a manifold triangle surface. | `count: int >= 1 \| None`, `min_spacing_m: float > 0 \| None`, `seed: int [0, 18446744073709551615]` |
| `sheet_build` | step | Build a branching quad sheet from a JSON tree of named rows or swept sections. | `uv_pad: float [0, 0.5)`, `SheetFork.cuts: Sequence[int] >= 1`, `SheetNode.rows: Sequence[Sequence[tuple[float, float, float]]] finite`, `SheetNode.columns: int >= 2`, `SheetSection.center: tuple[float, float, float] finite`, `SheetSection.tangent: tuple[float, float, float] finite`, `SheetSection.spans: tuple[float, float] > 0`, `SheetSection.side: tuple[float, float, float] finite`, `SheetSection.bow: float finite`, `SheetSection.offset: float finite` |
| `subd_cage` | step | Build a quad cage from rows of XYZ points, optionally joining the last column to the first. | `rows: Sequence[Sequence[tuple[float, float, float]]] finite` |
| `subd_curves` | query | Read point ID paths or edge regions as curves for `subd_fit`. With `start`, find the lines that recover the cage. | `tolerance_m: (float \| Mapping[str, float]) > 0 \| None`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `SubdCoverageSpec.samples: int [1, 4294967295]`, `SubdCurveSpec.normals: Mapping[str, tuple[float, float, float]] finite`, `SubdCurveSpec.points: Sequence[tuple[float, float, float]] finite`, `SubdCurveSpec.tolerance_m: float > 0 \| None`, `SubdCurveSpec.normal_tolerance_deg: float > 0 \| None`, `SubdFitSettings.points: (Mapping[int \| str, tuple[float, float, float]]) finite`, `SubdFitSettings.reach_m: float > 0 \| None`, `SubdFitSettings.size: float > 0 \| None`, `SubdFitSettings.tolerance_m: float > 0 \| None`, `SubdFitSettings.feature_m: float > 0 \| None`, `SubdMeetSpec.gap_m: float >= 0 \| None`, `SubdMeetSpec.tolerance_m: float > 0 \| None`, `SubdRegionSpec.fair: float >= 0 \| None`, `SubdRegionSpec.weight: float >= 0 \| None`, `SubdRegionSpec.tolerance_m: float > 0 \| None`, `SubdSeparationSpec.clearance_m: float >= 0`, `SubdSeparationSpec.passes: int >= 1`, `SubdSlideSpec.direction: tuple[float, float, float] finite \| None`, `SubdSlideSpec.normal: tuple[float, float, float] finite \| None`, `SubdStageSpec.level: int >= 1`, `SubdStageSpec.iterations: int >= 1`, `SubdStageSpec.fair: float >= 0 \| None`, `SubdStageSpec.hinge: float >= 0`, `SubdStageSpec.bend: float >= 0`, `SubdStageSpec.stretch: float >= 0`, `SubdStageSpec.tangent: float [0, 1]`, `SubdStageSpec.step_m: float > 0`, `SubdStageSpec.huber_m: float > 0` |
| `subd_evaluate` | step | Sample the subdivision limit, optionally with its Jacobian. | `level: int >= 1` |
| `subd_fair` | step | Smooth selected cage vertices within a movement limit, with optional mirrored moves and protected chains. | `level: int >= 1`, `SubdFairSettings.fair: float >= 0`, `SubdFairSettings.hinge: float >= 0`, `SubdFairSettings.max_move_m: float > 0` |
| `subd_fit` | step | Fit a subdivision cage to curves, points or a target surface. | `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `SubdCoverageSpec.samples: int [1, 4294967295]`, `SubdCurveSpec.normals: Mapping[str, tuple[float, float, float]] finite`, `SubdCurveSpec.points: Sequence[tuple[float, float, float]] finite`, `SubdCurveSpec.tolerance_m: float > 0 \| None`, `SubdCurveSpec.normal_tolerance_deg: float > 0 \| None`, `SubdFitSettings.points: (Mapping[int \| str, tuple[float, float, float]]) finite`, `SubdFitSettings.reach_m: float > 0 \| None`, `SubdFitSettings.size: float > 0 \| None`, `SubdFitSettings.tolerance_m: float > 0 \| None`, `SubdFitSettings.feature_m: float > 0 \| None`, `SubdMeetSpec.gap_m: float >= 0 \| None`, `SubdMeetSpec.tolerance_m: float > 0 \| None`, `SubdRegionSpec.fair: float >= 0 \| None`, `SubdRegionSpec.weight: float >= 0 \| None`, `SubdRegionSpec.tolerance_m: float > 0 \| None`, `SubdSeparationSpec.clearance_m: float >= 0`, `SubdSeparationSpec.passes: int >= 1`, `SubdSlideSpec.direction: tuple[float, float, float] finite \| None`, `SubdSlideSpec.normal: tuple[float, float, float] finite \| None`, `SubdStageSpec.level: int >= 1`, `SubdStageSpec.iterations: int >= 1`, `SubdStageSpec.fair: float >= 0 \| None`, `SubdStageSpec.hinge: float >= 0`, `SubdStageSpec.bend: float >= 0`, `SubdStageSpec.stretch: float >= 0`, `SubdStageSpec.tangent: float [0, 1]`, `SubdStageSpec.step_m: float > 0`, `SubdStageSpec.huber_m: float > 0` |
| `subd_measure` | query | Compare a cage with curves, point goals or a target, or use `at` to find the controls behind a bump. | `level: int >= 1`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `SubdCoverageSpec.samples: int [1, 4294967295]`, `SubdCurveSpec.normals: Mapping[str, tuple[float, float, float]] finite`, `SubdCurveSpec.points: Sequence[tuple[float, float, float]] finite`, `SubdCurveSpec.tolerance_m: float > 0 \| None`, `SubdCurveSpec.normal_tolerance_deg: float > 0 \| None`, `SubdFitSettings.points: (Mapping[int \| str, tuple[float, float, float]]) finite`, `SubdFitSettings.reach_m: float > 0 \| None`, `SubdFitSettings.size: float > 0 \| None`, `SubdFitSettings.tolerance_m: float > 0 \| None`, `SubdFitSettings.feature_m: float > 0 \| None`, `SubdMeetSpec.gap_m: float >= 0 \| None`, `SubdMeetSpec.tolerance_m: float > 0 \| None`, `SubdProbeSpec.position: (Sequence[float] \| Sequence[tuple[float, float, float]]) finite`, `SubdProbeSpec.radius_m: float > 0`, `SubdRegionSpec.fair: float >= 0 \| None`, `SubdRegionSpec.weight: float >= 0 \| None`, `SubdRegionSpec.tolerance_m: float > 0 \| None`, `SubdSeparationSpec.clearance_m: float >= 0`, `SubdSeparationSpec.passes: int >= 1`, `SubdSlideSpec.direction: tuple[float, float, float] finite \| None`, `SubdSlideSpec.normal: tuple[float, float, float] finite \| None`, `SubdStageSpec.level: int >= 1`, `SubdStageSpec.iterations: int >= 1`, `SubdStageSpec.fair: float >= 0 \| None`, `SubdStageSpec.hinge: float >= 0`, `SubdStageSpec.bend: float >= 0`, `SubdStageSpec.stretch: float >= 0`, `SubdStageSpec.tangent: float [0, 1]`, `SubdStageSpec.step_m: float > 0`, `SubdStageSpec.huber_m: float > 0` |
| `surface_basis` | query | Return sparse (pole index, weight) rows at UV pairs, u varying fastest. Integer u denotes a periodic pole count. | `v: Sequence[float] finite`, `points: Sequence[tuple[float, float]] finite`, `support: tuple[float, float, float, float, float, float] finite \| None` |
| `surface_contact_review` | query | Measure surface strain, self-crossings and contact clearance against frozen collider geometries. | `SettleContactSpec.clearance: float finite`, `SettleContactSpec.reach: float >= 0 \| None` |
| `surface_grid_curves` | step | Cut a surface into strips, given as directed edge curves for `hair.hair_cards` and the `curve` algorithms. | `away_from: tuple[float, float, float] finite \| None`, `lift_m: float finite`, `tilt_deg: float finite`, `thickness: (float \| Sequence[float]) >= 0 \| None`, `width_overlap: float > 0`, `steps: int >= 2 \| None`, `root_point: tuple[float, float, float] finite \| None`, `spacing_m: float > 0 \| None`, `field_constraints: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]] finite \| None`, `field: Sequence[tuple[float, float, float]] finite \| None`, `StripSpec.curl_deg: (float \| Sequence[float]) finite \| None`, `StripSpec.bend_from: float [0, 1) \| None`, `StripSpec.taper_from: float [0, 1) \| None`, `StripSpec.tip_width: float [0, 1] \| None`, `StripSpec.width: (float \| Sequence[float]) >= 0 \| None`, `StripSpec.thickness: (float \| Sequence[float]) >= 0 \| None`, `StripSpec.cut: Sequence[tuple[float, float]] [0, 1] \| None`, `StripSpec.root: float finite \| None`, `StripSpec.lift_m: float finite \| None` |
| `surface_loft` | step | Loft named sections at v stations with optional guides at u stations. Use cage or limit space. | `columns: (Sequence[float] \| int) >= 0`, `rows: (Sequence[float] \| int) >= 0`, `guides: Mapping[str, float] [0, 1] \| None`, `space: Literal['cage', 'limit']`, `AlignmentSpec.phase: float finite`, `AlignmentSpec.marks: Mapping[str, tuple[float, float]] (0, 1)`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `FairnessSpec.strength: float > 0`, `FairnessSpec.max_error_m: float > 0` |
| `surface_loft_grid` | step | Sample a tensor product grid of XYZ poles using surface_basis stations. Omit the seam for periodic u. | `v: Sequence[float] finite`, `poles: Sequence[Sequence[tuple[float, float, float]]] finite`, `columns: Sequence[float] finite`, `rows: Sequence[float] finite`, `support: tuple[float, float, float, float, float, float] finite \| None` |
| `surface_offset` | step | Offset a polygon cage along area-weighted vertex normals by `distance_m` in metres. | `distance_m: float finite` |
| `surface_panels` | step | Build clothes from panels placed in 3D: sewn into one mesh with regions, UVs and a lining. | `thickness: float >= 0`, `BandSpec.points: Sequence[tuple[float, float, float]] finite`, `BandSpec.width: (float \| Sequence[float]) finite`, `BandSpec.offset: (float \| Sequence[float]) finite`, `PanelBoundary.range: tuple[int, int] >= 0 \| None`, `PanelSpec.rows: Sequence[Sequence[tuple[float, float, float]]] finite \| None`, `PanelSpec.columns: int [2, 65535] \| None`, `PanelSpec.uvs: Sequence[tuple[float, float]] finite \| None`, `PanelSpec.normals: Sequence[tuple[float, float, float]] finite \| None` |
| `surface_relief` | query | Evaluate named point [u,v,width,height] and curve ridge weights at chart coordinates. | `points: Sequence[tuple[float, float]] finite`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `ReliefSpec.point: tuple[float, float, float, float] finite`, `ReliefSpec.sigma: float > 0` |
| `surface_rings` | query | Measure round a finger, a toe, an arm or a neck: one ring square across it at each place picked along it. | `along: Sequence[tuple[float, float, float]] finite` |
| `surface_section` | query | Cut a surface with a plane, optionally keeping only the nearest outline or those within a radius. | `near: tuple[float, float, float] finite \| None`, `radius_m: float > 0 \| None`, `SectionPlane.origin: tuple[float, float, float] finite`, `SectionPlane.normal: tuple[float, float, float] finite`, `SectionPlane.rays: Sequence[tuple[float, float, float]] finite` |
| `surface_settle` | step | Project a surface sheet against frozen collider geometries with stretch, bend and tether constraints. | `iterations: int [0, 4294967295]`, `mobility: (float \| Sequence[float] \| Mapping[int \| str, float]) [0, 1] \| None`, `initial: Sequence[tuple[float, float, float]] finite \| None`, `stretch: float [0, 1]`, `bend: float [0, 1]`, `tether: float [0, 1]`, `SettleContactSpec.clearance: float finite`, `SettleContactSpec.reach: float >= 0 \| None` |
| `surface_shell` | step | Give a sheet or mesh thickness: an inner side and a closed rim, as for a jacket, collar, armor or hat. | `thickness_m: float > 0`, `roll_m: float >= 0`, `seams_m: Mapping[str, float] >= 0 \| None` |
| `surface_sweep` | step | Transport a named profile along a rail. Law rows give station, two scales and twist in degrees. | `across: tuple[float, float, float] finite`, `columns: Sequence[float] [0, 1]`, `rows: Sequence[float] [0, 1]`, `law: Sequence[tuple[float, float, float, float]] finite \| None`, `space: Literal['cage', 'limit']`, `AlignmentSpec.phase: float finite`, `AlignmentSpec.marks: Mapping[str, tuple[float, float]] (0, 1)`, `CurveSpec.controls: Mapping[str, tuple[float, float, float]] finite`, `CurveSpec.tangents: tuple[tuple[float, float, float], tuple[float, float, float]] finite \| None`, `FairnessSpec.strength: float > 0`, `FairnessSpec.max_error_m: float > 0` |
| `surface_trace_guides` | step | Trace directed surface-hugging guide curves with lift profile and obstacle clearance. | `field_constraints: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]] finite \| None`, `field: (Sequence[tuple[float, float, float]] \| Sequence[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]) finite \| None`, `length_m: float > 0`, `step_m: float > 0`, `lift_profile: Sequence[float] >= 0`, `detach_u: float (0, 1] \| None`, `free_dir: tuple[float, float, float] finite`, `free_turn_m: float > 0`, `width_m: float > 0`, `thickness_m: float > 0`, `clearance_m: float >= 0` |
| `tufted_fiedler` | query | Compute the normalized `[0, 1]` Fiedler scalar field via the tufted intrinsic Delaunay Laplacian. | — |
| `vector_heat_field` | query | Interpolate sparse `(point_xyz, direction_xyz)` tangent constraints across a manifold surface. | `constraints: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]] finite`, `level: Literal['vertex', 'corner']` |

### `kata.algorithms.texture`

Procedural texture authoring: solid fills, SVG rasterization, 2D noise, compositing, packing and UV tools. Import via `from kata.algorithms.texture import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `apply_uv` | step | Transfer corner UV sets (and optional edge seams) from `uv_source` onto `geometry` non-destructively. | `match: Literal['auto', 'id', 'topology']` |
| `bake_attribute` | step | Rasterize a scalar or multi-channel point, corner or face attribute onto a UV-space `Image`. | `width: int >= 1`, `height: int >= 1`, `level: Literal['auto', 'point', 'corner', 'face']`, `bleed_radius: int >= 0`, `background: (float \| Sequence[float]) finite`, `value_range: Sequence[float] finite \| None`, `colorspace: Literal['srgb', 'linear']`, `dtype: Literal['float32', 'uint8', 'uint16']` |
| `bake_maps` | step | Bake texel-space high-to-low and geometric texture maps onto a low-poly mesh's primary `[0, 1]^2` UV tile. | `width: int >= 1`, `height: int >= 1`, `samples: int >= 1`, `max_distance_m: float > 0`, `ray_distance_m: float > 0`, `cage_distance_m: float > 0 \| None`, `bias_m: float >= 0 \| None`, `supersample: Literal[1, 2, 4]`, `bleed_px: int >= 0`, `seed: int [0, 18446744073709551615]`, `dtype: Literal['float32', 'uint8', 'uint16']` |
| `bake_shadow_sdf` | step | Bake a linear `[0, 1]` directional shadow threshold SDF map from 3D geometry and optional 2D keyframes. | `width: int >= 1`, `height: int >= 1`, `angle_steps: int >= 2`, `angles: Sequence[float] [0, 180.0] \| None`, `elevation_deg: float (-90, 90)`, `normal_source: Literal['shading_normal', 'normal', 'geometric']`, `shadow_bias_m: float >= 0`, `bias: float finite`, `region_bias: Mapping[str, float] finite \| None`, `keyframe_angles: Sequence[float] [0, 180.0] \| None`, `keyframe_mode: Literal['replace', 'blend']`, `keyframe_blend: float [0, 1]`, `keyframe_cutoff: float [0, 1]`, `smooth_sigma_px: float >= 0`, `monotonic: Literal['first_shadow', 'last_lit']`, `bleed_px: int >= 0`, `dtype: Literal['float32', 'uint8', 'uint16']` |
| `bake_threshold_map` | step | Bake a linear `[0, 1]` exact-EDT monotonic threshold map from ordered binary sweep masks. | `thresholds: Sequence[float] [0, 1] \| None`, `angles: Sequence[float] [0, 180.0] \| None`, `cutoff: float [0, 1]`, `monotonic: Literal['first_shadow', 'last_lit']`, `bleed_radius: int >= 0`, `dtype: Literal['float32', 'uint8', 'uint16']` |
| `image_composite` | step | Composite `overlay` onto `base` in linear light and return the result in `base.colorspace`. | `mode: Literal['over', 'multiply', 'screen', 'add', 'overlay']`, `opacity: float [0, 1]` |
| `image_from_svg` | step | Rasterize an SVG document deterministically into a straight-alpha RGBA Image. | `width: int >= 1`, `height: int >= 1`, `colorspace: Literal['srgb', 'linear']` |
| `image_noise` | step | Generate a deterministic linear float32 `(height, width)` procedural noise Image in `[0.0, 1.0]`. | `width: int >= 1`, `height: int >= 1`, `kind: Literal['perlin', 'simplex', 'cellular', 'value']`, `seed: int [-2147483648, 2147483647]`, `frequency: float > 0`, `octaves: int >= 1`, `lacunarity: float > 0`, `gain: float >= 0`, `scale: Sequence[float] finite`, `offset: Sequence[float] finite` |
| `image_pack` | step | Pack single-channel images into an RGB or RGBA Image (`float32` for `linear`, `uint8` for `srgb`). | `colorspace: Literal['srgb', 'linear']`, `default: Sequence[float] finite` |
| `image_ramp` | step | Generate a deterministic 1D or multi-row 2D shadow ramp LUT `Image` from declarative `{at, color}` stops. | `width: int >= 1`, `row_height: int >= 1`, `interpolation: Literal['linear', 'smooth', 'step']`, `colorspace: Literal['srgb', 'linear']`, `dtype: Optional[Literal['float32', 'uint8', 'uint16']]` |
| `image_solid` | step | Create a constant-color Image (`uint8` for `srgb`, `float32` for `linear`). | `width: int >= 1`, `height: int >= 1`, `colorspace: Literal['srgb', 'linear']` |
| `paint` | step | Paint makeup on a face as it looks from the front: eyeshadow, blush, lip colour, freckles, a tattoo. | `width: int >= 1 \| None`, `height: int >= 1 \| None` |
| `uv_bleed` | step | Dilate UV island boundaries into empty gutters and optionally sample across 3D welded seams. | `pixels: int >= 0` |
| `uv_inspect` | query | Inspect a UV channel on any polygon geometry and return quantitative atlas quality metrics. | `resolution: int >= 1` |
| `uv_mask` | step | Rasterize a geometry's UV islands (or one named face region) into a linear `uint8` `(height, width)` mask. | `width: int >= 1`, `height: int >= 1` |
| `uv_pack` | step | Pack existing UV islands using the 64-bit concave `BitCanvas` packer with region weights, UDIM, and stacking. | `region_weights: Mapping[str, float] > 0 \| None`, `margin: float [0, 0.25)`, `rotation: Literal['none', 'cardinal', 'free']`, `align: Literal['upright_y', 'min_bbox', 'keep']`, `target_texel_density: float > 0 \| None`, `grid_size: int [64, 2048]`, `stack_offset_u: float integer-valued` |
| `uv_pack_atlas` | step | Pack multiple parts or named face regions into a shared collision-free `[0, 1]^2` or UDIM atlas. | `margin: float [0, 0.25)`, `rotation: Literal['none', 'cardinal', 'free']`, `stack_offset_u: float integer-valued`, `grid_size: int [64, 2048]` |
| `uv_project` | step | Project deterministic coordinates onto `corner[uv_set]` or sample `point["curve_root_uv"]` from a surface. | `mode: Literal['frontal_ortho', 'cylindrical', 'surface_root']` |
| `uv_rectify` | step | Straighten curved quad strips or grids into axis-aligned UV rectangles using deterministic BFS arc length. | `axis: Literal['longest', '3d_y', 'edge_loop']`, `spacing: Literal['arc_length', 'uniform']` |
| `uv_template` | query | Render an inspection UV wireframe template over optional island fill into an sRGB RGBA8 Image. | `width: int >= 1`, `height: int >= 1` |
| `uv_unwrap` | step | Unwrap (unfold) polygon islands into flip-free, non-overlapping `[0, 1]^2` corner UVs. | `method: Literal['slim', 'bff', 'lscm', 'cylindrical']`, `margin: float [0, 0.25)`, `rotation: Optional[Literal['none', 'cardinal', 'free']]`, `align: Literal['upright_y', 'min_bbox', 'keep']`, `iterations: int >= 0`, `grid_size: int [64, 2048]`, `uv_bounds: Sequence[float] finite \| None` |

### `kata.algorithms.topology`

Polygon cage queries and edits addressed by stable point and face IDs, or by the names of lines and regions. Import via `from kata.algorithms.topology import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `bevel` | step | Bevel a line of edges into a strip of quads (`segments=1`), or lay a support loop on each side (`segments=2`). | `width_m: float > 0`, `segments: Literal[1, 2]` |
| `bridge_loops` | step | Connect two open boundary loops on two geometries (or one when `b is None`) with a quad transition strip. | `rows: int >= 1` |
| `cage_topology` | query | Report cage topology and quad quality. Give a level to check both cage and limit surface for intersections. | `level: int >= 1 \| None` |
| `crease` | step | Keep an edge or corner sharp after subdivision, or make it soft again. | `sharpness: (int \| float \| Mapping[str, int \| float]) [0, 3]` |
| `curve_bind` | step | Bind a directed curve to an ordered point chain and refit its limit samples. | `t: Sequence[float] [0, 1] \| None`, `divisions: int >= 1`, `level: int >= 1`, `tolerance_m: float > 0 \| None` |
| `densify` | step | Add columns of edges: cut strips of quads in half, each from a seed edge, optionally ending at given faces. | — |
| `edge_slide` | step | Slide a chain or loop of vertices along adjacent transverse edges without changing topology or IDs. | `factor: float finite \| None`, `distance_m: float finite \| None`, `side: Literal['auto', 'left', 'right']` |
| `inset` | step | Inset or extrude faces, by name or stable ID, with a border of quads around them. | `thickness_m: float >= 0`, `depth_m: float finite` |
| `patch_replace` | step | Replace a patch of faces with prepared geometry by exact-boundary stitching or bridging. | `mode: Literal['auto', 'stitch', 'bridge']`, `uv: Literal['auto', 'fit', 'patch']`, `point_id_start: int [0, 18446744073709551615] \| None`, `face_id_start: int [0, 18446744073709551615] \| None` |
| `pole_move` | step | Move a three- or five-pole to an adjacent regular interior point. | — |
| `quad_patch` | step | Fill a closed loop of 2..6 ordered XYZ point chains with quads, as a mesh of its own. | — |
| `reroute` | step | Turn an edge between two faces to another pair of corners, to change where the flow of edges leads. | — |
| `resample` | step | Space the points of a line anew by arc length, with `count` of them, and bridge to the rows beside it. | `count: int >= 2`, `transition: int >= 0 \| None` |
| `ring_insert` | step | Insert an edge loop: cut the whole strip of quads that a seed edge crosses, at a fraction along that edge. | `fraction: float (0, 1)` |
| `ring_remove` | step | Remove an edge loop: dissolve a line of points between two strips of quads. | — |
| `roll_in` | step | Grow new rows of quads from an opening, through rings you draw, and close them off at the end. | `offsets: Sequence[Sequence[tuple[float, float, float]]] finite` |
| `subdivide_region` | step | Refine selected quads without T-junctions. Use `3x` to limit transitions to edge neighbors. | `levels: int [1, 3]`, `mode: Literal['3x', '2x']` |
| `surface_layer` | step | Copy selected faces into a new region translated by offset. | `offset: tuple[float, float, float] finite` |
| `trace_loop` | query | Read all named lines in order, one named line, or a quad loop or ring from a seed edge. | `mode: Literal['loop', 'ring']` |

### `kata.algorithms.volume`

Volumetric tetrahedral meshing, explicit volume construction, interior updates and quality queries. Import via `from kata.algorithms.volume import <fn>`.

| Function | Kind | Summary | Ranges and choices |
| --- | --- | --- | --- |
| `enclosing_cage` | step | Construct a watertight outward-oriented enclosing surface shell around a geometry or sub-surface. | `outer_margin_m: float > 0`, `inner_margin_m: float > 0`, `smooth_iters: int >= 0`, `target_edge_m: float > 0 \| None` |
| `moduli_from_pins` | step | Assign spatially varying per-tetrahedron moduli transitioning smoothly from pinned boundary nodes. | `pin_moduli_pa: tuple[float, float] > 0`, `core_moduli_pa: tuple[float, float] > 0`, `transition_m: float > 0` |
| `tet_mesh` | step | Generate a boundary-conforming tetrahedral `Volume` `Data` inside a closed surface `geometry`. | `max_edge_m: float > 0 \| None`, `min_edge_m: float > 0 \| None`, `size_factor: float > 0`, `fiber: tuple[float, float, float] finite`, `stretch: float > 0` |
| `tet_quality` | query | Audit rest and current-pose tetrahedral quality metrics for a `Volume` `Data`. | — |
| `tet_update` | step | Propagate surface rest and pose edits on `geometry` into a `Volume` `Data`'s interior nodes. | `untangle_iters: int >= 0`, `on_inversion: Literal['remesh', 'error', 'warn']` |
| `tet_volume` | step | Construct a validated `Volume` `Data` from explicit tetrahedral `cells` and optional interior nodes. | `stretch: float > 0` |
