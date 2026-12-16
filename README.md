# Kata

Agent-native, headless toolkit for 3D anime-style humanoid characters: modeling, rig and skin, no animation.
A Rust kernel with a Python API and a Unix CLI over the same ops: `kata.spec()` (`kata spec`) lists them one line each, and `kata.spec("deform")` (`kata spec --name=deform`) gives one op's contract: signature, input and output schema with units and defaults, footprint, error codes and examples. Docstrings, `kata/_kata.pyi` (`pixi run stubs`) and CLI help come from that contract.

`kata.resources(kind=None, *, index=None)` (`kata resources --kind=KIND`) lists local templates, component libraries, bases and reference characters with name, kind, absolute path, description and provenance. It reads the JSON index named by `index` or the `KATA_LOCAL_INDEX` environment variable: `{"resources": [{name, kind, path, description, provenance}]}`, paths relative to the index file. The index stays with the local assets, not in this repository.
Modeling operations return an `Edit` that passes wherever a `Character` does. Read the character alone from `edit.value`. Its `edit.receipt` contains `diff`, `defaults` used, `losses`, `warnings` (undeclared changes, out-of-range values, open closures), moved `measures` and the op's own details by key; `receipt.summary()` reads at a glance, and `value, receipt = edit` unpacks. A call Kata cannot carry out raises `kata.KataError` (a `ValueError`) with `code`, `target`, `expected`, `actual` and `suggestion`; the CLI prints the same fields on stderr.
The low-level `Character.with_*` and `without_*` methods return a `Character` directly. Use `kata.diff(before, after)` to inspect changes. `part.replace(attributes=part.attributes)` preserves column types, levels, carry rules and edge IDs. To set a schema explicitly, combine each entry of `part.attribute_specs` with its `values`. Scalar columns accept shape `(N,)` and read back as `(N, 1)`.

A character is a value: edits return new values, `kata.diff` reports what changed, and GLB with Kata extras round-trips bit for bit.
Materials (glTF PBR plus the `KATA_materials_toon` semantic channels, registered in `kata.default_standard()["materials"]`) and images are data in the character; `kata.export(character, "vrm1", meta=meta)` and `kata model export` write VRM 1.0 and return what the file lost.
Start with [From pixels to edits](#from-pixels-to-edits) to trace a render back to controls and compare a candidate in the same view.
See [Character shading](examples/shading/README.md) for the default hybrid program, eye layers, light sweeps, display effects and export comparisons.
`kata.load` and every CLI FILE read glTF, GLB, VRM, FBX and PMX 2.0/2.1, told apart by content; FBX and PMX are converted to meters, +Y up, +Z forward, and the report lists what they had that Kata does not keep (`kata.load(file, mmd_unit_meters=...)` sets PMX's unit, 0.08 m by default).
`pixi run check` runs every gate; `pixi run wheel` builds the Python wheel.

```python
import kata

ch, report = kata.load("in.glb")  # report.losses: what the file had that Kata does not keep
print(ch.parts("hair"))  # ['hair.bangs', 'hair.tail']
bangs = ch.part("hair.bangs")
lifted = bangs.replace(positions=bangs.positions + [0.0, 0.01, 0.0])
edited = ch.with_part("hair.bangs", lifted)
print(kata.diff(ch, edited).changed)  # ['hair.bangs/positions']
edited.save("out.glb")
```

```sh
kata parts list in.glb --format=tsv | cut -f1
kata part get out.glb --path=hair.bangs --field=positions --format=csv | head -n 2
```

### Looking from anywhere

A camera says where a picture is taken from. Place one yourself, let `kata.frame` place it round something, or give its matrices. Every function that looks at a character takes it.

```python
kata.render(ch, [150, -35]).save("below.png")  # yaw and pitch in degrees: the whole character from behind, below

cam = kata.frame(ch, [30, -10], part="head.face")  # or bone=, or at= with radius=
cam = kata.camera(position=[0.3, 1.5, 0.6], look_at=[0, 1.45, 0.1], fov=30)
cam = cam.replace(position=[0.3, 1.5, 0.4])  # changes one thing, keeps the rest

shifted = cam.projection.copy()
shifted[0, 2] = 0.3
image = kata.render(ch, cam.replace(projection=shifted))

point = kata.pick(image, [(512, 300)])["hits"][0]["point"]  # what that pixel shows
around = kata.render(ch, image.camera.replace(orbit=[40, 20]))
close = kata.render(ch, image.camera.replace(crop=[0.25, 0.25, 0.5, 0.5]))
sheet, report = kata.review(candidate, ch, views=[[0, 90], cam, around])
kata.render_video(ch, {"turntable": {}}, "around.mp4", camera=cam)
```

- Yaw 0 faces the character, 90 looks at its left side (+X) and 180 at its back. Pitch 90 looks down from above, -90 up from below.
- `position`, `look_at`, `direction`, `up`, `fov` or `height`, `offset`, `near`, `far`, `aspect`, `view`, `projection` and `matrix` all set a camera, and all read back from one. A value its matrices do not have is `None`, and `notes` says why. `kata.spec("camera")` has the matrix convention.
- The matrices are the camera. In JSON, change `view`, `projection`, `aspect` or `look_at`, or add any field above, like `"fov": 20`. What stands under `derived` is for reading.
- `replace(look_at=point)` brings the point to the middle of the picture. `orbit` and `direction` turn about `look_at`, which a camera keeps when you replace its `view`. Give one to a camera made from matrices alone.
- Any matrix with an inverse works: off-centre, skewed, stretched, mirrored, with a tilted near plane, or only the product of projection and view. IDs, depth, positions and picks follow from it. A matrix that cannot work is refused with what to change.
- Framing only places the camera. What stands in front is drawn. Set `near` to cut it away.
- `summary["losses"]` says when a perspective camera has part of the model behind it, or when a picture shows nothing. Reviews and comparisons list the same under `warnings`.
- `image.color`, `image.depth`, `image.position`, `image.normal`, `image.id`, `image.linear` and `image.present` are its pixels as arrays.
- A picture of another shape than the camera's `aspect` shows more on two sides. `image.camera` is the exact camera of the picture, so `crop` fractions and `image.project` refer to its pixels.
- A `camera` argument takes a camera, a render, to look through its camera, or `[yaw, pitch]`. That frames what the function is about: the whole character in `render`, the head in `review_head`, the named hair in `hair_review`, the selected parts of the reference in a review plan, every state at once in `pose_sweep`.
- `recipe` says how to draw, whatever the camera: `hide` or `only` some parts, `lighting`, `shading`, `outline`, `msaa`, `shadows`, `highlight` and `present`. Reviews of depth, features, faces, hair and anatomy take it too, like `recipe={"hide": ["hair.*"]}`. `kata.default_recipe()` lists what applies unless told.

```sh
kata view frame in.glb --direction='[30,-10]' --part=head.face > cam.json
kata view render in.glb face.png --camera=cam.json  # the JSON printed has the camera, to change and pass back
```

### Checking every combination of states

Holes and poke-through often show only between the poses you looked at. Name the states and the views, and `pose_sweep` draws and measures every combination.

```python
bends = [{"name": f"bend {d}", "bones": {"forearm.L": {"axis": [0, 1, 0], "degrees": d}}} for d in (0, 45, 90)]
weights = [{"name": f"puff {w}", "morphs": [{"part": "sleeve", "morph": "puff", "weight": w}]} for w in (0, 0.5, 1)]
png, report = kata.pose_sweep(
    ch,
    [bends, weights],
    views=[[0, 0], [45, 0], [135, 20]],
    expect=[{"part": "arm.L", "show": "covered"}, {"part": "badge", "show": "seen", "when": ["bend 0"]}],
    intended=[{"parts": ["sleeve", "cuff"]}],
)
worst = report["exposed"][0]["worst"]  # state, view, pixel, point and the layers there
kata.pose_sweep_at(
    ch, [bends, weights], report["views"][worst["view"]], [*worst["pixel"], 1, 1]
)  # the same spot in every state
```

- The report lists `hole`, `exposed`, `hidden`, `inside` and `pierce`, worst first. Sightings of one place join into one item over states and views, but a place whose faces change much between poses can appear several times. Tiles in the picture follow the same order. It states facts. Which overlaps and gaps are wrong is yours to judge.
- Any background with surface all around it is a `hole`, also the space between an arm and the body. `ends` tells them apart: near 1 surfaces stop at the gap, near 0 they curve away beside it. `ends_px` counts those that stop, which shows a tear opening into a wide gap.
- Pass an item's `mark` in `intended` to leave out that finding. It holds for the place and size you saw, with the same states and `size`, so a worse or a new one comes back. Pass the first report's views again with its marks, `views=list(report["views"].values())`. `[yaw, pitch]` frames the character anew, so even a small edit elsewhere would bring many marked holes back. `{"parts": [...]}` accepts everything between a pair of parts, optionally with `kind` and `up_to`. `allowed_contacts` stored on the character silences `pierce` as in `check`.
- `from` is `texture` where the base texture's alpha opens the view, and `geometry` otherwise. Shading never enters, so a wrong colour with nothing reported is in the texture or shader. Every face counts as drawn from both sides. `double_sided` on an `inside` item says whether the material asks for that.
- Views are sampled at pixel centres. Repeat with `views=[kata.frame(ch, [45, 0], at=point, radius=0.03)]` around a suspicious place, and with states closer together, to find thinner gaps. `pierce` does not depend on the views. `at` and `radius` keep only the crossings in that sphere. `not_seen_from` names the sides that no view looked at.
- An empty report is not proof. A tear that reaches the outline in a view is open background there and no `hole`, so add views that show it closed. Surfaces that meet exactly edge on edge are no `pierce`. The report repeats this under `unchecked`.

### Reading an edit and trying it on

Every `Edit` has the same receipt keys in Python and CLI JSON. Keep the original character until you decide whether to adopt the candidate.

```python
import kata

before = kata.head_surface(kata.Character(), "head.face")
candidate = kata.revise(before, "head.face", "head_surface#0", {"design": {"controls": {"nose.tip": 2}}})
r = candidate.receipt
print(r.summary())
print(r["effects"], r["checks"], r["scope"]["invalidated"])
if r["mode"] == "candidate" and r["preview"] is not None:
    sheet, study = kata.review(candidate, before, plan=r["preview"])
    gap = kata.compare(candidate, before, plan=study["plan"])
    assert study["inputs"] == gap["inputs"]
    # After inspecting the sheet, checks, warnings and gap, keep this exact result.
    accepted = candidate.value
```

- `mode` distinguishes a `candidate` from a `revise` dry run. A `plan` predicts the replay. A `coarse` run also samples isolated patches. An `exact` run measures a hypothetical candidate. **All three return the input** and have no renderable preview. Export has mode `report`.
- `diff` lists field changes. `scope.parts[path]` gives before and after counts, the final recipe step and bind-space motion. `motion` counts distinct matched, added and removed points. `max_mm` and `point_id` locate the largest retained-point move. Matching uses explicit point IDs or, for unchanged implicit topology, row numbers. Missing correspondence gives null. Pose and shading still need visual review.
- `scope.rebuilt`, `kept` and `masked` describe replay, predicted in a plan or coarse run. `invalidated` groups orphaned point IDs by layer. Check `unknown_edits` for unresolved IDs and `blocked` for skipped steps. Warnings, losses and domain evidence such as `impact`, `replay`, `equilibrium` and `folds` remain available.
- `effects` and `checks` contain `name`, `requested`, `actual` and `unit`. Checks add `status` (`pass`, `fail`, `unknown`). Rows with `step` were measured at that recipe step. Saved shape constraints are rechecked on the final bind mesh. An empty list makes no quality claim. A null actual value is unmeasured or absent. Revising a fully frozen step can store a parameter without evaluating it. Inspect `scope.blocked` before unfreezing.
- `preview` is a starting review plan framing the union of the selected inputs, or null for no visual comparison. Override views, parts or subdivision before review. Use the returned plan for fixed cameras, including `review_frame` and pixel-level `preview`. An addition with no reference can show extra pixels while distance stays unknown.
- `repeat` is a JSON call on the same original input, including dry-run mode. When present, use `getattr(kata, call["op"])(before, **call["args"])` with `call = r["repeat"]`. This is separate from the part's saved recipe and may include large input arrays. `next` suggests a follow-up. Both calls list positional roles in `inputs` and keyword arguments in `args`. Review takes the candidate and original, dry-run continuations take the original, and texture retries take the result. Inspect the suggestion before calling it.

The first domains to supply explicit readings and repeat calls are deformation, body surfaces, hair layout and editing, garment drapes, edits and shells, tissue solves, surface offsets and shells, and recipe revision. Other edits share the envelope and can leave readings empty and `repeat` null.

For a frozen hair lock or local garment solve, read the frozen point count under `checks` and the boundary jump in mm under `effects`. The garment's selected sample count refers to the pattern, while the frozen point count includes both walls. For a coupled deformation, `scope.blocked` explains why individual steps cannot replay. Follow `next` on the original character to rerun the full edit.

### Relinking external textures

`load` defers external glTF images. Read `report.texture_manifest` for the image names, relative URIs and material slots with their samplers and UV settings. The proposed call in `report.next` uses the model directory as its root. Inspect it before reading files.

```python
character, report = kata.load("scene.gltf")
if report.next:
    linked = kata.relink_textures(character, **report.next["args"])
    print(linked.receipt["missing"])
    character = linked.value
```

Only PNG and JPEG files inside the selected directory are eligible. On a partial result, correct the URIs or root in `linked.receipt["next"]["args"]` and call `kata.relink_textures` on the result to retry just the missing files. For the CLI, save the `texture_manifest` field from `kata model convert scene.gltf scene.glb` as JSON and run `kata model relink scene.glb linked.glb --manifest=manifest.json --root=.`.

## Watching work as it happens

`pixi run watch` serves a read-only page at `http://localhost:8730`: the tasks agents have under way, the current model in 3D, and a timeline to play back. Opening it once creates the record directory, and from then on every script that uses the Python package records its calls, models and pictures there by itself. The `kata` command does not record yet. The page is the separate package in `board/`. It reads the files described in `protocol/README.md` and needs neither Kata nor a running script.

```python
kata.note("Thinning the deltoids, the shoulder cap reads too wide")
kata.note("Two shoulder shapes", images=["a.png", "b.png"], detail="B keeps the hollow", ask=True)
```

A note is one step on the timeline, with the model as it was then. It is optional: say what the calls cannot show. `ask` marks a question without waiting for the answer, and `done` closes the task. Set `KATA_RECORD_ROOT` to a directory without a `v1` folder to record nothing.

## The Kata standard

Kata describes every character in its own vocabulary, `kata.default_standard()` (`assets/standard.json`, versioned): joint names like `pelvis`, `upper_arm.L` and `finger.L.index.01` with secondary namespaces (`face.*`, `spring.hair.*`, `spring.cloth.*`, `twist.*`, `corrective.*`, `extra.*`), part roles with semantic paths (`body.skin`, `head.face`, `eye.L.iris`, `hair.front`, `cloth.skirt`, `accessory.neck`...), regions and landmarks per part type, expression controls (`eye.blink.L`, `mouth.aa`...) and compounds (`happy`...), the A-pose rest (arms 40 degrees down, legs 3 degrees out), and the geometry bands `conform` judges against.
Source formats are edge data, one map per source in `assets/sources/` (`kata.sources()`): VRM 0.x and 1.0, VRoid, MMD/PMX, Mixamo and a generic map.

The character carries its mapping, `{bones: {Kata joint: joint}, expressions: {Kata expression: binds}}`; `pose`, `check`, `deform`, `deform_displace`, `render` and `export` use it when given none.
Loading a VRM fills it from the file's humanoid and expressions and converts MToon (VRM 1.0, and VRM 0.x through MToon 1.0) to Kata's toon channels; export maps them back.
`kata.annotate` fills the rest and normalizes: it maps joints by the source's names, names each part by role (name tokens, checked against which joints its vertices follow), adds regions and landmarks, finds and composes expressions, turns a character that faces -Z, and bakes the A-pose.
Its report gives every joint, part, landmark and expression a status (authored, inferred, composed or missing) with confidence and evidence; `parts[].from` is the source path.

```python
normalized, report = kata.annotate(kata.load("avatar.vrm")[0])
print(report["summary"]["parts"], report["facing"]["turned"])
face = normalized.part("head.face").landmarks["eye.L.inner"]
```

`kata model annotate in.vrm out.glb` prints the report; `kata check standard` and `kata model sources` print the data.

## Editing a neutral body in layers

A preset can contain two kinds of muscle controls. `muscle_shape` follows two selected bone surfaces. `muscle_profile` reshapes a part locally without claiming any attachment. Both update dependent layers such as a `body_cover` skin. Neither creates missing anatomy.

**Edit an existing preset.** Find the step for the part you want. The example tries a 1% increase on the first editable part. Choose the change for that particular mesh and check contacts even for small edits.

```python
import kata

body, _ = kata.load("neutral.kata")
parts = kata.recipe(body)["parts"]
controls = {"muscle_shape@1": "shape", "muscle_profile@1": "profile"}
editable = [p for p, steps in parts.items() if any(s.split()[-1] in controls for s in steps)]
print(len(editable), editable[:5])
path = editable[0]
row = next(s for s in kata.recipe(body, path)["steps"] if s["op"] in controls)
step, key = row["step"], controls[row["op"]]
current = row["params"][key].get("width_scale", 1)
print(path, step, current, row["reads"])
change = {key: {"width_scale": current * 1.01}}
trial = kata.revise(body, path, step, change, dry_run="exact")
replay = trial.receipt["replay"]
print(replay["rebuilt"], replay["notes"][f"{path}:{step}"]["peak_move_m"], trial.receipt["warnings"])
wider = kata.revise(body, path, step, change)
mesh = wider.part(path)
print(kata.intersecting_faces(mesh.positions, mesh.indices, touch=0)["crossing"])
reset = kata.revise(wider, path, step, {key: {"width_scale": None}})
```

`width_scale` and `depth_scale` are positive multipliers at the middle. `guide_m` offsets it by XYZ metres. Set a control to `None` to restore its default (1, 1 and zero displacement respectively). For a preset with custom values, keep the original character or reapply its saved parameters. Check crossings against neighboring parts separately by passing their positions and indices as the third and fourth arguments to `intersecting_faces`.

**Set up a new part.** Choose one method per mesh. The examples assume a fresh character with parts named `lower`, `upper`, `muscle` and `skin`, with the muscle running along +Y and its width along X. Use stable IDs from `part("muscle").point_ids` for every selection.

For local shaping, supply two XYZ directions and any points to protect in `fixed`. Each connected shell scales around its own fitted centre line. Influence fades at both axial extremes and near fixed points along the surface. Use `fixed=[]` if no additional points need protection. Check `inactive_component_ids` for shells without a free interior point.

```python
body, _ = kata.load("unbound.kata")
local = kata.muscle_profile(body, "muscle", {"long_axis": [0, 1, 0], "width_axis": [1, 0, 0], "fixed": [41, 42]})
print(local.receipt["profile"])
```

For bone following, choose the anatomical patches and bone paths for your asset. Start from the original body.

```python
muscle = kata.muscle_shape(
    body,
    "muscle",
    {
        "origin": {"bone": "lower", "point_ids": [41, 42, 43, 44]},
        "insertion": {"bone": "upper", "point_ids": [49, 50, 51, 52]},
        "width_axis": [1, 0, 0],
    },
)
covered = kata.body_cover(
    muscle,
    "skin",
    {
        "supports": ["muscle"],
        "reach_m": 0.05,
        "fat_m": 0.01,
    },
)
print(covered.receipt["cover"])

# On a saved body with these bindings, start here with the loaded character.
belly = next(s for s in kata.recipe(covered, "muscle")["steps"] if s["op"] == "muscle_shape@1")
surface = next(s for s in kata.recipe(covered, "skin")["steps"] if s["op"] == "body_cover@1")
print(belly["params"], surface["params"])
fuller = kata.revise(covered, "muscle", belly["step"], {"shape": {"depth_scale": 1.08}})
padded = kata.revise(fuller, "skin", surface["step"], {"settings": {"fat_m": 0.012}})
print(padded.receipt["replay"]["notes"])
padded.save("variant.kata")
```

The initial binding allocates 10 mm of the existing gap to fat. The revisions increase belly depth by 8% and request another 2 mm of cover. Check `bound`, `lost` and `conflicts` before accepting a result. Support within reach gives a local constraint, with no guarantee of global clearance.

Direct `kata.deform`, `kata.sculpt` and `kata.revise` refresh downstream readers. These alternatives each move the same bone 1 mm along X from the same bound input. Removing the sculpt also updates muscle and skin.

```python
import numpy as np

delta = np.zeros_like(covered.part("upper").positions)
delta[:, 0] = 0.001
moved = kata.deform(covered, displacements={"upper": delta})
pulled = kata.sculpt(covered, "upper", "pull", {"grab": [0.001, 0, 0]}, {})
print(moved.receipt["replay"]["rebuilt"], pulled.receipt["replay"]["rebuilt"])
restored = kata.sculpt(pulled, "upper", "pull", remove=True)
```

`Character.with_part` replaces a mesh at a low level and leaves dependent meshes as they were. For immediate propagation, edit the original input with one of the calls above. Simultaneous explicit writes take precedence over downstream replay and can block later revision of a deformation. Keep the original file for such edits. Changing attachment topology can invalidate a binding. Inspect errors and lost points and rebind from the neutral meshes when necessary.

A cheap `dry_run=True` on a revision estimates impact. Use `dry_run="exact"` to validate the controls and evaluate the geometry. Check warnings and replay notes before applying the change.

### Editing chest shape at a given volume

On a rest skin with a saved `chest_profile`, inspect each side's named shapes and change just the controls you need. This example starts from a neutral profile with a `width` shape. Preview the left side halfway toward that shape while keeping its original volume.

```python
path = "skin"
step = next(s for s in kata.recipe(body, path)["steps"] if s["op"] == "chest_profile@1")
left = step["params"]["profile"]["left"]
print(list(left.get("basis_m", {})), left.get("weights", {}), left.get("volume_scale", 1))
patch = {"profile": {"left": {"weights": {"width": 0.5}, "volume_scale": 1}}}
trial = kata.revise(body, path, step["step"], patch, dry_run="exact")
print(trial.receipt["replay"]["notes"][f"{path}:{step['step']}"]["left"])
wider = kata.revise(body, path, step["step"], patch)
reset = kata.revise(wider, path, step["step"], {"profile": {"left": {"weights": None, "volume_scale": None}}})
```

To author a profile, call `kata.chest_profile(body, path, profile)` once after any `body_cover` step. Supply `left`, `right` or both. Each side contains distinct stable `point_ids` and matching `offset_m` XYZ vectors from a fitted wall to the input skin. Give each optional `basis_m` entry a name and a list of XYZ displacements from that skin in the same ID order. Use metres, fade the vectors toward the boundary and leave a row of untouched points between sides. The recipe stores these arrays. Upstream muscle and cover edits move the wall with the skin while the vectors retain their rest axes.

Each weight multiplies one displacement field. The fields add and omitted weights default to zero on creation. Sparse revisions retain earlier weights. When switching shapes, set unused weights to zero. Setting `weights` to `None` resets the whole side's weight map.

Each side scales the combined offsets to target the input skin's signed volume times `volume_scale` (default 1, zero returns to the wall). Volume measures the space swept by outward-facing triangles from the recovered wall. The solver follows the increasing branch up to the first maximum. If the sweep starts inward or stays flat, it leaves the blend unscaled for inspection. Compare `base_ml`, `target_ml`, `actual_ml` and `met` in `receipt["chest"]` or replay notes. Measurements include frozen neighbors. Inspect `conflicts` for point IDs blocked by a partial freeze or on triangles turning through 90 degrees. Check self-intersections, clearance and the shape in several views separately.

## Building a body from sections

`kata.body` generates a symmetric, skinned `body.skin` from anatomical sections, with an open neck for the head. It works without an asset directory. The form defines the joint spans, volumes and static muscle relief. A second layer edits the construction cage in local millimetres. Later layers replace only the named values. The skin stores the resolved recipe, including defaults.

```python
import kata
from kata import body

base = body.generate()
shape = {"form": {"trunk": 412, "waist_width": 156, "clavicle": 5}}
detail = {"handles": {"arm.4.2": [0, 1.5, 0]}}
variant = body.generate(body.recipe(base), shape, detail)
variant.save("body.glb")
saved = body.recipe(kata.load("body.glb")[0])
longer = body.generate(saved, {"form": {"upper_arm": 255}})
rim, neck_to_world = body.neck(longer)
```

- `body.Form()` lists the parameters. Lengths, full widths, radii and relief use mm. Finger and thumb spread and curl use degrees. `body.compose(*layers)` resolves a JSON recipe. Read a local preset with `json.loads(Path(entry["path"]).read_text())` from `kata.resources("body_preset")["resources"]`.
- `body.build(body.Form(**saved["form"]))` exposes construction rows, joint origins and skin weights. Its `names` address the left half and shared midline before mirroring. `body.frame(name)` gives the three local axes. The version fixes the row layout. `level=0` gives quads, each additional level applies a uniform cubic subdivision step to positions and weights. Native mesh positions and the ordered neck rim use metres.
- `body.field(longer, "biceps", delta=2)` measures the change on the evaluated skin in metres. The field follows the joint span. It measures a static edit. Motion uses initial linear skinning weights and still needs pose validation. Expression controls belong to the attached head.
- Keep local edits in `handles` to replay them after a form change. Rebuild before external edits or assembly. `generate` creates a new body and does not carry attachments, downstream sculpt layers or a face. Inspect extreme combinations with `kata.intersecting_faces` and render several views.
- [Offline fitting](examples/fit_body.py) uses SciPy in a separate authoring environment. Run `kata.annotate` on the input, select skin only, ground the feet and center the hip midpoint on the Y axis. Supply the joint lengths and a starting form to `fit(skin, form, partial=True)` for incomplete observations. The solver fits mirrored construction handles against triangles, smooths across neighboring rows and reports local collision backoff. Save its first return value as a local JSON preset. Replay uses Kata and NumPy alone.
- The [one-sided shoulder experiment](examples/anatomy/README.md) couples a continuous skin to tetrahedra and prescribed rigid boundaries. Register an atlas with `kata.anatomy_register` and set up [CUDA equilibrium](examples/anatomy/static/README.md). Run `edit = kata.tissue_solve(character, "body.skin", system, load)` on the reference cage in metres. Inspect `edit.receipt["equilibrium"]` for force convergence, cell strains, interface gaps and the next starting state. Check both `progress.converged` and `geometry.valid`. Include pinned bone triangles in `system.rigid_faces` to audit the skin against them.
- [Bake solved poses](examples/rig/README.md) with `rig_pose`, `skin_fit`, `skin_paint` and `skin_correctives`. Measure four-slot packing with `skin_compress` and compare held-out skin samples with `skin_report`.

### Shaping the anatomical surface

Use `kata.body_surface` on a fresh subdivided body. Level 2 resolves the small folds. Inspect the defaults and units with `kata.body_surface_spec()["controls"]`. A layer overrides only the controls it names. The receipt lists the zero-based writers of each overlapping control.

```python
import kata
from kata import body

base = body.generate({"form": {"waist_width": 161}}, level=2)
chest = {"breast.volume": 1.1, "breast.yaw": 12, "breast.upper_slope": 1.04}
flank = {"rib.angle": 19, "waist.span": 1.12, "back.scapula": 5}
result = kata.body_surface(base, layers=[chest, flank])
left_right = result.receipt["seams"]["arm.hand"]
rim, neck_to_world = body.neck(result)
surface = kata.recipe(result, "body.skin")["steps"][-1]
variant = kata.revise(result, "body.skin", surface["step"], {"controls": {"hip.crest": 3}})
```

- The form sets the rib dimensions, breast root, spacing, height, projection and pelvic proportions. The surface fits a new envelope over those sections. Within that envelope use the surface controls for the costal margin, fold, scapulae, spine groove and lumbar relief. Cage handle displacements survive the replacement. `breast.spacing` adds to the full separation along the rib arc. `breast.height` shifts the base. `breast.volume` scales projection and relief at fixed footprint, with zero leaving the chest wall. It has no calibration in millilitres.
- The skin stays welded. `kata.default_standard()["body_surface"]` names the modules and their interfaces. `body.module` assigns each quad. Each seam contains one or two ordered loops of point IDs following its first module's winding. Use `body.neck` for the head attachment order. `body.chart` carries signed lateral and anterior coordinates, trunk height and support. `body.digit` carries side, dorsal, length fraction and digit code. `body.rest` stores the procedural reference in metres before handle edits. These fields stay on the rest mesh for future pose corrections.
- The navel inset adds topology. Its footprint follows the local quad spacing. Compare variations at the same subdivision level. Native saves keep the input skin and ordered layers. Revise the surface step with `layers` to replace the stack or `controls` to append an override. Read resolved values in the initial receipt or the step's replay notes. To change the base form, call `body.generate` again with the base parameters, then reapply the layers. Local `body_surface_preset` resources store `surface` (version), `base` and `layers`. Check the version against `body_surface_spec()["version"]` before replaying them.

## A head from sections

Start from an empty character. The bundled skull prior, profile and eye and lip curves define a symmetric, neutral skin. It faces +Z, with +X on the character's left. The neck, eyes and mouth are open. Ear patches are optional. Eyeballs, brows and a rig are separate work.

```python
import kata

spec = kata.head_surface_spec()
design = {
    "version": spec["version"],
    "controls": {"eye.width": 44, "nose.tip": 1.2},
    "ears": {"controls": {"point": 24, "rise": 6, "sweep": 12}},
    "layers": [{"mouth.smile": 0.4}, {"eye.width": 43}],
}
head = kata.head_surface(kata.Character(), "head.face", design=design, derivatives=True)
print(head.receipt["overlap"], head.receipt["landmarks_mm"]["nose.tip"])
cage = head.part("head.face")
skin, info = kata.subd_evaluate(cage, 2)
print(kata.intersecting_faces(skin.positions, skin.indices, touch=0)["crossing"])
```

- Read `spec["form"]` for the absolute dimensions. `scale` converts design mm to real mm. Widths around the head are arc lengths at the chart radius. Positive eye tilt raises the outer corner. A positive smile raises the mouth corners. The volumes add signed radial relief in design mm. Each entry gives the center and two standard deviations in chart coordinates. Check the resulting physical dimensions in `landmarks_mm`.
- In `kata.head@2`, each skull section supplies both a radius and a level. Pitch rotates the radial direction under the jaw. The cranial envelope clamps inward relief. Inspect `vault_contacts` for saturated stations. The `skull.shifts` entries give center, spreads and YZ direction for reach and height adjustments. The named `lid.<station>.u` and `.v` controls shape the low-frequency eye outline. `temple.arc` and `temple.level` move the lateral chart including the ear roots. Explicit version `kata.head@1` still evaluates earlier recipes.
- Pass `ears={}` inside the design to connect both pinnae. Read `spec["ears"]["temple"]["controls"]` for half-width, half-height, projection, tip sweep and relief. For upright ears use `{"crown": True}` inside `ears` and read `spec["ears"]["crown"]["controls"]` for the section dimensions and total height. The helix, antihelix, concha, tragus and lobe have separate amplitudes and landmark names such as `ear.L.tragus`.
- The optional `ears.detail` is a flattened square array of XYZ displacements in design mm on the positive-X ear. Both axes use the knots in `spec["ears"]["detail"]`, with U changing fastest. Mirroring reverses X. The receipt gives the first cage index, local UVs and root blend gains for each ear. Ear stations control the cage directly. The surrounding skin interpolates its limit stations. With ears, `source_indices` maps the surviving skin rows to the earless net. The neck and aperture boundaries keep their point IDs.
- Use `loft.row.column` for cross sections and `profile.row.column` for the tapered central patch. Read the stations from `fields`. The eye outline uses periodic `eye.u.i` and `eye.v.i` poles from the inner corner toward the upper lid. The mirrored lip outline uses `mouth.v.i`. The `eye.r.row.i` and `mouth.r.row.i` poles control relief across the support rings. Row zero joins the surrounding field. The receipt indexes eye and mouth rings from the outer support to the rim. Numbered upper and lower landmarks run from inner to outer canthus, and from right to left across the mouth.
- The derivative receipt describes the radial fine controls at fixed shape and opening curves. For column `j`, sum the weights with that index in `basis["rows"][i]`. Multiply by `basis["rays"][i]` and `scale` to obtain the XYZ change in mm per unit at limit station `i`. Those stations come first in the evaluated skin. The separate `subd_evaluate(..., derivatives=True)` Jacobian maps cage edits to all skin samples.
- A local `head_surface_preset` is a JSON design. Supply sparse layers in order. The last value wins and the receipt numbers the base controls as writer zero. Save `head.receipt["design"]` for a resolved preset. Keep final point edits on the cage with `with_part`. Change a dimension with `kata.revise(edited, "head.face", "head_surface#0", {"design": {"controls": {"eye.width": 42}}})`. Check the replay for orphans and inspect the cage and skin for crossings after combining controls.

### Inspecting the nose and ears

The head uses the same chart fields and named sections as other surfaces. Pass `derivatives=True` to get the skin coordinates and local ear patches. For the current head version, this reads the same nose weights and rebuilds the left ear sleeve from the example above.

```python
uv = [[abs(u), v] for u, v in head.receipt["basis"]["uv"]]
profile = kata.surface_basis(**spec["fields"]["profile"], points=uv)
tip = kata.surface_relief({"tip": spec["relief"]["nose.tip"]}, uv)["tip"]
ear = head.receipt["construction"]["ear.L"]
sleeve = kata.surface_loft(kata.Character(), "ear.L", ear["loft"])
ridges = kata.surface_relief(spec["ears"]["relief"], head.receipt["ears"]["ear.L"]["uv"])
```

- The profile rows use local column numbers, starting at `profile.0.0`. Multiply radial weights by the skin rays and scale. The head also applies the skull floor. Check `vault_contacts` before using a local derivative.
- `surface_relief` returns unit-amplitude Gaussian weights per name. A point takes `[u, v, sigma_u, sigma_v]`, with optional `mirror` about u = 0. A ridge takes a linear structure curve with controls `[u, v, 0]` and a positive `sigma` in the same chart. The head applies the anatomical gains separately.
- Each ear loft uses local meters. Multiply each row by the corresponding `row_scale` and add `center_m`. The first ring shares the head's skin stations before limit inversion. Subsequent rows map to the corresponding cage rings. The head handles winding and closes the inner disk. The exported patch is a snapshot. Revise the head's design to change the attached ear.

### Lofting other patches

`surface_basis(u, v, points)` gives sparse rows for fitting or evaluating the same cubic interpolation as `surface_loft`. Open sections use increasing knots. Optional `support=[u_full, u_end, v_start, v_full, v_fade, v_end]` tapers the weights smoothly to zero along high u and both ends of v. Pass an integer pole count for periodic sections and sample one turn without repeating the seam. Rows and columns are increasing sample coordinates. Changing the density preserves the IDs of retained samples. The cage vertices lie on the loft. Subdivision of that cage can change the shape.

```python
patch = {
    "u": [0, 1, 2],
    "v": [0, 1],
    "poles": [
        [[0, 0, 0], [0.01, 0, 0.004], [0.02, 0, 0]],
        [[0, 0.01, 0], [0.01, 0.01, 0.006], [0.02, 0.01, 0]],
    ],
    "columns": [0, 0.5, 1, 1.5, 2],
    "rows": [0, 0.5, 1],
}
sheet = kata.surface_loft(kata.Character(), "sheet", patch)
```

### Bind a structure curve

The curve owns its direction and material coordinates. Cage indices are only inputs at bind time. In the loft above, bind the middle column, edit an inserted point and change both the curve and the density in the same recipe.

```python
column = [2, 7, 12]
points = kata.subd_evaluate(sheet.part("sheet"), 1)[0].positions[column].tolist()
names = ["start", "crest", "end"]
fit = kata.curve_fit(points, names)
line = kata.curve_bind(
    sheet,
    "sheet",
    "ridge",
    column,
    fit["curve"],
    settings={
        "marks": {"middle": 1},
        "divisions": 2,
        "t": fit["t"],
        "plane": {"origin": points[0], "normal": [1, 0, 0]},
    },
)
station = line.receipt["replay"]["notes"]["sheet:ridge"]["stations"][1]
part = line.part("sheet")
xyz = part.positions.copy()
xyz[station["vertex"], 2] += 0.00015
edited = line.with_part("sheet", part.replace(positions=xyz))
points[1][2] += 0.0002
refit = kata.curve_fit(points, names)
dense = kata.revise(edited, "sheet", "ridge", {"curve": refit["curve"], "divisions": 3})
print(dense.receipt["constraints"]["sheet:ridge"], dense.receipt["orphans"])
location = {"curve": "ridge", "t": station["t"]}
sample = kata.address(dense, "sheet", location, level=2)
```

- `curve_fit` fits ordered bind-space observations in meters by least squares. Open Hermite sections interpolate the endpoints. Supply two XYZ derivatives with respect to normalized `t` in `tangents`, or use the end secants. With `closed=True`, order points from the seam and omit the closing duplicate. Periodic cubic B-spline poles need not lie on the curve. Reuse control names when refitting. The recipe keeps the curve and its binding, without the observation set.
- `curve_sample(curve, count=32)` spaces points by approximate arc length. Alternatively give a list of `t` or `s_m` values, or omit all three to subdivide to a chord error tolerance. The arc table uses `tolerance_m`. Each point is the weighted sum of named controls plus the tangent contribution `offset`. A direct curve needs `order` and `controls` (name to XYZ). Set `linear=True` for straight segments. Open cubics without a tangents field have stationary ends.
- `curve_bind` stores the input chain by point ID within one UV island. Supply increasing `t` per input vertex or use its original normalized chord lengths. A closed chain starts at zero and excludes one. `marks` name offsets in this chain. `pins` fixes named cage points at their bind positions and takes priority over a plane. The plane applies to every station. The solver moves just the chain, minimizing paired distances on the sampled subdivision limit surface. `level` controls the samples per edge. `tolerance_m` is the acceptance threshold.
- `divisions` splits each input edge in material space, rebuilding the adjacent strips. Lowering it can remove generated points. Edited and selectively frozen fractions stay, so inspect `stations` and `retained` in the step's replay notes. Hand offsets use the directed curve and the plane normal or mesh normal. The fit report precedes hand edits. Check the final `plane`, `pins` and `limit` groups, warnings and omitted attributes. Check the surrounding surface and crossings independently.
- For another level or density, call `address` again with the same location or with `{"curve": "ridge", "mark": "middle"}`. It interpolates on the current evaluated chain. Pass the returned address to `explain` on a matching review frame. Local control probes follow the strongest supported station. Their ranges describe tested perturbations only.

### Construct and audit a surface from curves

Use the same named curves for several patches. A local entry in `curves` takes a `curve_fit` result's `curve`. A live entry can read another part's design curve with `{"path": path, "step": "ridge"}` for a binding or `{"path": path, "step": "surface_loft#0", "curve": "rail"}` for a local curve on that patch. Revising the source rebuilds the readers. Hand offsets on the source mesh stay local to that mesh.

```python
rail = kata.curve_fit([[0, 0, 0], [0, 0.01, 0.002], [0.004, 0.02, 0]], ["base", "bend", "tip"])["curve"]
strip = kata.curve_fit([[-0.003, 0, 0], [0.003, 0, 0]], ["left", "right"])["curve"]
design = {
    "curves": {"axis": rail, "hem": strip},
    "rail": "axis",
    "profile": "hem",
    "across": [1, 0, 0],
    "law": [[0, 1, 1, 0], [1, 0.8, 1, 15]],
    "columns": [i / 6 for i in range(7)],
    "rows": [i / 16 for i in range(17)],
    "space": "limit",
}
band = kata.surface_sweep(kata.Character(), "band", design)
site = {"uv": band.receipt["patch"]["limit"]["all_mm"]["worst_uv"]}
dense = kata.revise(band, "band", "surface_sweep#0", {"patch": {"rows": [i / 32 for i in range(33)]}})
audit = kata.surface_inspect(dense, "band")
solid = kata.surface_shell(dense, "band", 0.0004)
thickness = solid.receipt["replay"]["notes"]["band:" + solid.receipt["step"]]
inside = kata.address(solid, "band", site | {"lining": True}, level=2)
```

- Use increasing normalized `columns` (u) and `rows` (v), including 0 and 1. Omit 1 on each closed axis. U tangent cross V tangent faces out. Optional `alignment` maps a curve name to `{"marks": {"bend": [0.4, 0.5]}, "reverse": True, "phase": 0.25}`. Interior mark pairs map increasing patch to curve parameters before reversal and closed seam shift in turns. Marks are independent of the sample grid.
- `surface_loft` takes `sections` mapping names to v, including both ends. Open sections can have `guides` mapping names to u. Each guide must meet every section. The network interpolates with cubic Hermite segments, one-sided end secants and zero correction at unguided borders. Two sections interpolate linearly. Set `ruled=True` to interpolate linearly between each adjacent pair of named sections, including unevenly spaced sections. `surface_coons` takes four open curve names with `bottom` and `top` running along u, `left` and `right` along v. Incompatible corners fail before a mesh is built.
- `surface_sweep` transports a local profile along the rail with double reflection. The initial frame uses `across` projected perpendicular to the tangent, tangent cross across, and tangent. Optional `law` rows give v, X scale, Y scale and twist in degrees. A closed rail distributes residual roll by length and requires matching scales and twist modulo a turn.
- `surface_blend` uses four section names in order, `before`, `start`, `end`, `after`. Two positive `scales` multiply the local gap for the Hermite tangent lengths. The support curves specify the incoming and outgoing directions. Check `join` for gaps, estimated normal angles from the first half strip and undefined samples.
- Default `space="cage"` places controls on the design. Use `"limit"` to solve for a cage interpolating the design at the given stations. The patch receipt separates those errors from the full level-one grid including half steps, with boundary distances in mm, section curvature in inverse mm and cage crossings. Replay notes describe the rebuilt step. Run `surface_inspect` on the final grid after hand edits. Retain edited row and column coordinates when resampling to keep their IDs.
- For smoother highlights on a curve-built patch, try `{"fairness": {"strength": 4, "max_error_m": 0.0005, "keep": ["bottom"]}}` in the design. Both numbers must be positive. Omit `fairness` for the original construction. Larger strength penalizes changes in bending more heavily along both directions of the cage. A sweep translates each profile as a unit. Optional `keep` locks the pre-fairing support of listed open borders (`left`, `right`, `bottom`, `top`). Locking a longitudinal sweep side locks every profile.
- Fairing can move even interpolated stations. The maximum applies to the level-one limit samples against the curve design, including half steps. A step that cannot meet this budget without reversing faces fails. Compare `patch.fairness.before` with `patch.limit`, especially `all_mm` and `section_curvature` in both directions. `variation_per_mm2` measures changes in the oriented section curvature per mm of chord. Recheck `within_budget` after edits and judge silhouettes, zebra and curvature on finer subdivisions.
- `surface_offset` moves the cage by a signed distance in meters along point normals. `surface_shell` retains the front, creates an inward lining and bridges all borders or selected `rim` edges given as stable point ID pairs. Both take an optional `scale` scalar point attribute name. Check replay notes for both directions of closest separation, flipped triangles, collapsed triangles and crossings. The shell also measures the front and lining regions after subdivision at level one. Rounding the rim can thin the edge.
- Review with `panels=["clay", "zebra", "curvature", "error"]` and a reference. On an unchanged patch cell, `explain` returns a material `station` independent of texture UVs. Pass it back to `address` at another density or level. The step lists its strongest supported station. Local probes follow named curve controls, including a source path and step for linked controls. A single control perturbation that breaks an intersection is reported as unknown. Verify changes with `preview` on the original frame.

## Parametric heads and bodies

Start with a local Kata GLB template. `param_spec(template)` lists absolute defaults, suggested ranges, units and affected parts per control. Keep defaults for standard features and edit a few controls at a time. The example uses two separate templates.

```python
from pathlib import Path
import kata

head, body = Path("head.glb"), Path("body.glb")
jaw = kata.param_spec(head)["controls"]["jaw.width"]
shape = kata.param_generate(head, {"jaw.width": jaw["range"][0]})
print(shape.receipt.measures, kata.param_check(shape, head))

target, _ = kata.load("aligned.glb")
fit = kata.param_fit(target, body)
edit = kata.param_tune(fit, body, delta={"biceps": 0.1})
print(kata.param_spec(body, edit)["params"], edit.receipt.summary())
edit.save("variant.glb")
```

- **Generate** evaluates `P = rest + Σ column × (value − default)` and adds optional per-vertex detail `D`. Set `detail=False` to inspect P. Ranges are advisory. Generation measures compare template rest with the result.
- **Fit** expects the same driver path and rest frame in meters. Matching indices give direct observations. Other meshes use iterative closest-point projection and a distance-weighted least-squares solve with a prior around the template defaults. The receipt's `fit` gives the correspondence method, steps, driver RMS and maximum error of P in meters, and the fraction of each sampled column's squared length retained by weighting (`support`). This measures proximity on the observed surface. It cannot certify coverage under clothes.
- **Detail** on a fit is the residual from P to the target at the saved correspondences. The target keeps its own vertices, triangles, skeleton, weights and morphs. `fit_rms_m` compares P error with final error, zero when retaining the target. Missing driver landmarks follow the fitted surface. Use the returned character for subsequent edits. Copying only the parameters omits the target's detail.
- **Tune** applies absolute `params` then adds `delta`. It moves each participating part by the change in P at its original coordinates. Normals turn with the surface. Native position deltas stay fixed. Joint pivots stay fixed unless the template declares `joint_anchors`. Authored expression profiles and bound layers rebuild. The driver's param step saves the template fingerprint, parameters and any projected anchors. Use the same template after save/load. Later edits add steps over it in the part's recipe, so tuning finds the saved shape after a `deform`; named `sculpt` layers and edit layers replay over the new shape. Replacing the recipe entirely requires a fresh fit.
- **Check** compares the declared eye layers with each other and skin at rest and after skinning each sample in the optional `poses` list using the same strict triangle crossings as `intersecting_faces(touch=0)`. Look for `pass`, `fail` with part paths and face pairs, or `unknown` for missing coverage. Generation and tuning shorten a step that introduces crossings. Fitting keeps D if dropping it would introduce crossings. Inspect `receipt.losses`, `receipt["params"]` and `receipt["eyes"]` for the actual result. When a step shortens, `receipt["rejected_eyes"]` records the rejected trial. Pre-existing crossings remain reportable. Include intermediate and combined poses explicitly. Unsampled poses can still cross. Use `deform` for detail, `conform` for proportions, and `check` and `render` to review the assembled character in poses.

**Template authoring** uses ordinary `Part` fields. On one driver part set `recipe={"op": "param_template", "params": definition}`. The definition schema and control vocabulary are in `kata.default_standard()["parametric"]`. For every control add a `param.<name>` position morph on the driver and on each follower it moves, in meters per unit. The optional `param.D` morph holds detail. Generation consumes these reserved morphs and keeps the other morphs. Parts with the same eye layer label form a single layer. Measures use `deform`'s span, height, tilt, width and extent definitions. See `tests/test_param.py` for a small generated template.

### Static head presets and registration

With a local head library, use the indexed `head-standard` template for a neutral head. Each compiled identity has its own control ranges. Inspect the units before editing. Libraries with a shared basis can also expose the identity coefficients as `head_preset` resources.

```python
import kata

templates = {r["name"]: r["path"] for r in kata.resources("param_template")["resources"]}
path = templates["head-standard"]
head = kata.param_generate(path, detail=False)
jaw = kata.param_spec(path)["controls"]["jaw.width"]
variant = kata.param_tune(head, path, delta={"jaw.width": 0.2 * jaw["range"][1]})
print(variant.receipt["params"], kata.param_check(variant, path))
```

To author a shared skin basis, start from a welded, bilaterally matched neutral `Part` in meters, symmetric about X = 0. Reserve vertex indices on the eye and lip rims, chin and nose. `Cage.build` counts mirrored pairs once and distributes the remaining handles over the surface. Build and save once per topology. The dense solve is intended for low-poly control meshes.

```python
from kata.head import Cage

cage = Cage.build(neutral, landmark_ids, count=160)
cage.template().save("skin.glb")
params = cage.fit(aligned_skin, landmark_ids, target_points)
result = cage.repair(params)
if len(result.crossings) or len(result.low_area):
    raise ValueError("Review the contact pairs and compressed triangles")
skin = kata.param_generate("skin.glb", result.params, detail=False)
```

Supply an aligned target surface with corresponding XYZ samples in the same order as `landmark_ids`. The triangulations can differ. The result is a JSON-compatible dictionary of handle displacements in meters. Use the saved template for replay. Missing coverage and large folds require inspection. The repair step checks the skin alone.

For a reference cut away under hair, optionally save `coverage = cage.fit_coverage(skin.part("head.face"), aligned_skin)` alongside the fitted parameters. After editing, `cage.trim(edited.part("head.face"), coverage)` returns static geometry clipped to that coverage. It changes topology and drops attributes. Keep the uncut model. Increase the margin around poorly matched features if clipping removes observed skin.

For local edits around a fitted identity, `kata.head.FaceFrame.fields` evaluates the same anatomical displacements on skin and follower parts. Multiply each field by 0.001 for a morph controlled in mm. `kata.head.Relief.fit` fits a symmetric cubic depth sheet to XYZ observations of a thin eye layer. The author supplies the layer outline, material and occlusion order. Check the assembled layers and review side views. See `tests/test_head.py` for synthetic examples.

**Joint anchors** place a pivot inside the skin. For example, give `kata.rig_refit(character, anchors)` a pair of surface landmarks on a cross section. Bone names resolve through the mapping first. Points use the same syntax as `deform`. All targets resolve on the input before any pivot moves. Other joints keep their world positions. Inverse binds preserve the input skin, and the existing orientations and weights remain in use.

```python
front = {"landmark": ["body.skin", "upper_arm.front.L"]}
back = {"landmark": ["body.skin", "upper_arm.back.L"]}
anchors = {"upper_arm.L": {"mix": [[front, 0.5], [back, 0.5]]}}
edit = kata.rig_refit(character, anchors)
print(edit.receipt["joints"])  # world shifts in meters
```

Use `kata skeleton refit in.glb out.glb --anchors=anchors.json` for a single edit. Set `definition["joint_anchors"] = anchors` to refit automatically on generate, fit and tune, after detail and sculpt replay and before checking poses. The target needs the named joints. Fit supplies missing driver landmarks from the template.

**Shoulders** · Run `pixi run python examples/shoulder.py input.glb out` once on a mapped, skinned A-pose body or a rigged body template facing +Z. Use continuous `body.skin` around the shoulders and chest, with neck, ankle (`foot.L`), chest, clavicle and upper arm chains. Attach clothes after shaping. The [example](examples/shoulder.py) fits the cap to the neck level and cut, estimates arm radii from three shaft sections, preserves open boundaries and spreads clavicle pull across the chest and back. It keeps existing template controls and adds `girdle.lift`, `spread`, `arm_radius`, `trapezius`, `clavicle`, `deltoid`, `axilla` and `scapula` under the same prefix.

For new shoulders, `kata.default_standard()["skeleton"]["clavicle_pivot"]` sets the fraction from midline to socket, the fraction down from neck to socket height, and the front skin weight in a front/back section. This keeps changes to projected shoulder width small as the arms rise or reach forward. Use `Profile(pivot=(lateral, drop, front))` to override these fractions when compiling. The recipe becomes surface anchors that follow subsequent edits. Importing an existing rig preserves its authored pivots.

```python
import kata
from examples.shoulder import aim_arms, share_swing

body = kata.load("out/base.glb")[0]
variant = kata.param_tune(body, "out/template.glb", delta={"girdle.arm_radius": 0.01})
print(variant.receipt.measures)
reach = aim_arms(variant.value, {"L": [0, 0, 1], "R": [0, 0, 1]})
preview = kata.pose(variant.value, reach)
raised = next(p for p in kata.default_poses()["poses"] if p["name"] == "arms_raised")
overhead = kata.pose(variant.value, share_swing(variant.value, raised))
```

Inspect `girdle.top_y_m.L` relative to `girdle.neck_y_m` and `girdle.socket_y_m.L`. The surface peak above each socket approximates the acromion. Compare `girdle.acromion_span_m` with `girdle.socket_span_m` before adapting the profile to another body family.

Use `aim_arms` for directions with unspecified roll, such as a pose inferred from a sheet. It uses the shortest swing and includes clavicle motion. For authored `bones` poses, `share_swing` preserves upper arm world rotation including roll while moving the socket and hand. Apply it once. Save the returned pose for playback. The GLB has no automatic driver. Review high twist and crossed arms separately for folds and collisions.

The CLI exposes `kata param spec|generate|fit|tune|check`. For example, `kata param tune body.glb in.glb out.glb --delta='{"biceps":0.1}'` writes the character and prints its receipt. Templates, calibration data and identity assets stay outside the repository.

## Before modeling from a turnaround

Use [the sheet example](examples/sheets/__main__.py) with a **fitted** local rest model. Pick the age, game style and body type first. `examples/sheets/__init__.py` holds the Python helpers (`from examples import sheets`). `sheets.targets("female")` starts at the commercial sample median (6.7 heads). Change the design intentionally, e.g. `heads_tall=6.4` or `7.0`. Age is an art direction input, never inferred from the drawing. Sample bands, measured by `sheets.measure`, stay independent of these choices.

1. Check the mapped base with `kata.conform`. Refit it to the design before rendering, including arms, shoulder joints, hip and knees. Use `sheets.scaffold(t)` for target coordinates in metres. Adjust the shape with `kata.deform` or a local template and measure again. Include the volume of hair, shoes, skirts and asymmetric props in the block-in. Place the sole at Y=0, centre on X=Z=0 and face +Z. The example preserves this geometry. Editing the targets alone only changes the plan.
2. Save a local `design.json` like the one below. Use wearer-relative sides. Put actual fitted joints or custom attachments in `marks` in metres. Reuse the same points across pages. Inspect `preflight.json` for `conform` results, empty views and clipping warnings. Check that all six clay PNGs fit the canvas. Widen the common frame if a tip clips.
3. Send each guide as image 1, an identity reference as image 2 and the matching text to image generation. Approve the front first. Use that approved design for subsequent views. Archive raw sizes, prompts and inputs. Use a head-only model in its original world coordinates with `"head_only": true` and an explicit head frame for the hair sheet. Take detail crops from approved views and record the magnification.
4. Map actual outputs back to the guide canvas. For translation and uniform scale use `sheets.register(source, destination)` on two or more shared pixel anchors. Apply that transform to the whole panel and reserve different points for validation. Record independent picks as [x, y] from the top left in `observed.json`. Omit occluded joints. The example checks heights only for the following `rows` by default. Use centreline rows for mouth, crown (main hair cap excluding headwear and flyaways), chin, eyes and sole. Use `heel` and `toe` in profile. Only compare a 3D point when the same physical point is visible.
5. Review `audit.json` for out-of-band ratios, unknowns, cross-view height spread and projection residuals. The example flags errors over 0.06 head heights, an editable production tolerance. A point matching the projection can still disagree with another view. For legacy sheets without a model use `sheets.reconstruct(front, side)` on registered `Drawing` objects, then `sheets.compare` against held-out oblique, back and top drawings. The top view uses X right and Z down.
6. Regenerate a failed panel with `sheets.brief(frame, ["side"], t, design, marks=marks, correction="the fin tip position")`, attaching the failed output as image 3. Recheck all anchors including ones that previously passed. Keep unresolved areas out of the fitting evidence. Review the anonymous images in a fresh independent session before accepting a design.

```json
{
  "design": "Adult courier. Short navy jacket, white boots. One silver pin on her left collar.",
  "targets": {"stature": 1.53, "heads_tall": 6.7},
  "marks": {"pin": [0.048, 1.20, 0.075]},
  "frame": {"size": [960, 1200], "center": [0, 0.765, 0], "px_per_m": 600}
}
```

```sh
pixi run python -m examples.sheets prepare fitted.glb design.json out/sheet
# After drawing and marking the PNGs, e.g. "front": {"crown": [480, 141], "chin": [480, 279], "sole": [480, 1059]}
pixi run python -m examples.sheets audit out/sheet
```

## Build and refresh a part from your own code

Pass any bind-space `Part` to `freeform`, including hand-picked triangles, attributes and skin weights.
Use `sheets` when your algorithm produces grids. Here a change of sampling runs through the same recipe as a change to a part the algorithm reads.

```python
import numpy as np
import kata


def band(character, n, width):
    center = character.part("head.face").positions.mean(axis=0)
    a, y = np.meshgrid(np.arange(n) * 2 * np.pi / n, [width, 0])
    rim = np.stack([np.sin(a), 0 * y, np.cos(a)], -1)
    rest = center + 0.1 * rim + y[..., None] * [0, 1, 0]
    return kata.sheets({"band": {"rows": rest, "closed": True, "states": {"expand": rest + 0.01 * rim}}})


rig = kata.append_chains(kata.Character(), None, [[("head", [0, 0, 0])]])
base = kata.head_surface(rig, "head.face")
source = {"name": "band", "reads": ["head.face"], "params": {"n": 24, "width": 0.02}}
path = "accessory.head"
made = kata.freeform(base, path, band(base, **source["params"]), source=source, joint="head")
print(made.receipt["charts"])
patch = {"params": {"n": 48}}
plan = kata.revise(made, path, "freeform#0", patch, dry_run=True)
print(plan.receipt["requests"])
candidate = kata.revise(made, path, "freeform#0", patch)
builders = {"band": band}
while candidate.receipt["requests"]:
    job = candidate.receipt["requests"][0]
    sample = builders[job["name"]](candidate, **job["params"])
    candidate = kata.freeform(candidate, job["path"], sample)
    print(candidate.receipt["orphans"], candidate.receipt["warnings"])
sheet, report = kata.review(candidate, made, views=[[0, 0], [45, 0], [90, 0]])
```

- `source` is optional. A native save stores the declared inputs, latest sample and later edits. Your script owns the code. To refresh an independent part, call `freeform` again on the same path.
- Each receipt lists all outstanding `requests` in dependency order. Read the first job from the latest candidate each time. Return your algorithm's output before local edits. Kata replays those edits, so returning the edited mesh would apply them twice. Keep the previous character for undo.
- `kata.recipe(character)["requests"]` resumes the same work after loading or changing an input with `with_part`. While a sample is `pending`, previews and exports use the prior geometry. Inspect `pending` in recipe, check, conform and review reports, or `warnings` on a render, load report or export receipt.
- Pass `source` when changing an algorithm, its dependencies or parameters. If you submit a different mesh directly and omit its parameters, Kata keeps the last declaration and flags `params_unverified` on the step. A submission on the current candidate answers the pending request for that path, even if the result is unchanged. If an inherited sample matches the last one, the receipt reminds you to check its inputs.
- Give each driven part one way to follow other parts. If your algorithm places it, list the supports in `source.reads` and return the placed shape. To have `edit_connection` place it, give a sample independent of the support and keep `reads=[]`. You can still name the generator, revise its parameters and attach other parts to its output.
- To switch from a connection to a generator, use `kata.edit_connection(ch, path, {"detach": True})` before supplying reads. Detaching holds the current placement. The next sample with reads replaces that placement and keeps later hand edits. Pausing or freezing retains the connection. To switch back, submit an independent sample with empty reads before connecting. Each answer replaces the source sample before local edits.
- `sheets` connects adjacent rows and columns, with down cross across facing out. UVs default to column and row fractions. A closed ring takes one extra UV per row at its seam. States are absolute positions in meters with matching shape. See `kata.spec("sheets")` for mirroring and winding.
- Grids keep named face regions and stable IDs at shared sample fractions. Provide stable point and face IDs for arbitrary topology. Row numbers are usable only while topology stays the same. Unplaced edits appear in `orphans` and can return with their samples. Local skin edits require the original topology. Pruning or retargeting the rig remaps both saved samples and local weights to the new joint table.
- Use part paths, joint names and expression names from `kata.default_standard()`. A standard joint created by `append_chains` gets a mapping if missing. A rigid `joint` is reused on refresh unless you supply weights. New morphs bind to like-named expressions. Edits to bindings made with `with_mapping` survive refresh. Assign a material on the Part and use `with_image` and `with_material` for textures and material data. Choose shading separately when rendering.

## Hair sheets and garment panels

The example uses a character with a joint named `head` and a skinned part named `body`. Each call returns a new character. Rerun from the input character when revising a chain, since joint names must be unique.

```python
import math
import kata

ch, _ = kata.load("in.glb")
group = {
    "head": "head",
    "guides": {
        "fringe": {"points": [[0, 1.7, 0.07], [0.01, 1.56, 0.11]], "width": [0.03, 0.001]},
        "main": {
            "points": [[0.08, 1.65, -0.06], [0.15, 1.54, -0.12], [0.13, 1.32, -0.17]],
            "width": [0.015, 0.045, 0.002],
            "thickness": 0.009,
            "section": [[-1, 0], [-0.3, 1], [0.6, 0.5], [1, -0.2]],
            "twist": [0, 10, 30],
        },
        "flyaway": {"points": [[0.08, 1.65, -0.06], [0.18, 1.42, -0.13]], "width": 0.004},
    },
    "chains": {"tail": {"guides": ["main", "flyaway"], "joints": ["root", "bend"]}},
}
haired = kata.hair_cards(ch, "hair.locks", group)

angles = [math.tau * i / 48 for i in range(48)]
shell = {
    "body": "body",
    "layer": 1,
    "rows": [
        {"points": [[rx * math.sin(a), y, rz * math.cos(a)] for a in angles], "clearance": gap}
        for y, rx, rz, gap in [(1.15, 0.10, 0.08, 0.005), (1.0, 0.16, 0.12, 0.01), (0.74, 0.22, 0.18, 0.02)]
    ],
}
dressed = kata.garment_shell(haired, "dress.skirt", shell)
print(kata.diff(ch, dressed))
print(dressed.part("hair.locks").regions["fringe"])
print(dressed.part("dress.skirt").recipe["op"])
```

- Width, thickness, twist and clearance accept a number or one value per point. Lengths are meters and angles are degrees. Each card starts across +X projected onto the guide's normal plane. Set `across` to choose another direction. A guide with `section` sweeps an open profile in half-width and half-thickness units. Without a profile, nonzero thickness sweeps an ellipse with `sides` segments. Cards carry the root-to-tip UV direction in `_HAIR_FLOW`. See the group defaults in `kata.spec()` or `kata hair cards --help`.
- The first guide in each chain places the joints at equal arc intervals. The example creates `hair.locks.tail.root` and `hair.locks.tail.bend`. Both listed guides share the chain, and `fringe` follows the head. Give a chain one guide for independent control. Omit head and chains for unskinned cards.
- Loft rows have matching columns. U runs across a row and V runs down the rows. Ends stay open. The seam repeats at U=1 unless you pass `open=True`. Set `region` to restrict fitting and skin transfer to named faces of the body. Larger layer numbers denote outer layers.
- Clearance moves close vertices away from the nearest surface and preserves loose spans. Closed, outward-wound bodies supply a sign. On open regions, place the rows on the desired side. At contact the row direction crossed with the column direction gives the offset direction. Check the result for face crossings and deformation in poses.
- The generated part's `recipe` holds the operation and resolved parameters, including defaults. Reuse `part.recipe["params"]["shell"]` to change a loft. New arrays get `{"op": "agent", "params": {}}`; moving points of generated data adds an edit layer over the generator (see Recipes). You can also supply your own recipe.

### Sketch and revise a hair silhouette

[examples/hair.py](examples/hair.py) draws a short bob with crossing bangs and long waves with a side part. Run `pixi run python examples/hair.py .tmp/hair` for editable GLBs, color, clay, labeled regions and flow views. Add `--base bare.glb` for a mapped head with `head.scalp`, `head.face` and `eye.pair.iris`. The drawings and swatches are ordinary Python inputs. The `longer` example reuses the waves on the bob and saves a before/after comparison in `relayout.png`.

The [whale maid example](examples/whale.md) fits a volume from registered views, expands variable-width `masses` to rails, then refines the curls and measures the panels. Run `pixi run python -m examples.whale .tmp/waves`.

For two aligned rest poses, [examples/hair_compare.py](examples/hair_compare.py) measures surface error and finds views where the outlines or depths diverge. Select hair parts by path on each model. Keep the same center and radius in meters for all revisions. The sphere must contain both hairstyles. An empty union or an empty intersection gives `None` for the corresponding metric.

```python
import numpy as np
from examples.hair_compare import compare, distances, sphere, surface

a = surface(reference, ["hair.sheets"])
b = surface(candidate, ["hair.fringe", "hair.fall"])
mm = np.concatenate([distances(a, b), distances(b, a)]) * 1000
print(mm.mean(), np.percentile(mm, 95))
views = compare(a, b, [0, 1.5, 0], 0.4, sphere())
print(min((v for v in views if v["iou"] is not None), key=lambda v: v["iou"]))
```

Start with named locks, a fan, or both. This example pins one tip while sweeping the rest of the fan, then adjusts the edge of a single lock.

```python
from pathlib import Path
import kata

path = "hair.bob"
scalp = {"center": [0, 0, 0], "radii": [0.1, 0.12, 0.1]}
fan = {"count": 12, "split": 0.15, "hem": -0.65}
first = kata.hair_layout(kata.Character(), path, {"scalp": scalp, "fan": fan})
draft = kata.hair_edit(
    first,
    path,
    {
        "edits": [{"id": "fan.6", "set": {"tip": [0.01, -0.03, 0.09]}, "freeze": True}],
        "relayout": {"fan": {**fan, "sweep": 12}},
    },
)
last = kata.hair_edit(
    draft,
    path,
    {
        "edits": [
            {"id": "fan.3", "range": [3, 4], "delta": {"right": [0.003, 0, 0]}},
            {"id": "fan.3", "range": [5, 5], "set": {"width": 0.025}, "delta": {"depth": 0.005}},
        ]
    },
)
print(last.receipt["rebuilt"])  # fan.3 and fan.4 share the edited interval
png, report = kata.hair_review(last, path, first, mode="ids")
Path("review.png").write_bytes(png)
last.save("last.glb")
```

- For direct control, give `locks` as a map from ID to `{left, right, tip}`. Each side has the same number of XYZ points. Point 0 uses scalp coordinates, with position `center + radii * point`. All later points and the tip are in meters, local to the bind frame of the named `head` joint or in world space when omitted. Supplying `head` binds the part rigidly. The down direction crossed with left-to-right gives the outward normal.
- For a flat or slanted cut, set `tip_span` to the full vector from the left corner to the right corner. The two rails end at `tip ± tip_span / 2`. Zero gives a point. For example, `{"id": "fan.6", "set": {"tip_span": [0.012, 0.002, 0], "thickness": 0.002}}` cuts a lock on a slight diagonal and adds a thin inner wall. Like `tip`, the span uses scalp radii in a mass and meters in a lock or edit.
- `thickness` is always in meters. Zero keeps a single sheet. With positive thickness use at least three columns. The inner wall follows the outer arch with a parabolic gap, widest at the center and limited to a quarter of the local width. Both walls meet on the rails and last row, with independent normals and an open root. The outer silhouette and UVs stay fixed. Both sides belong to one region. Read matching row-major grids from `receipt["charts"][id]` and `receipt["inner"][id]`.
- Set `forks` to e.g. `[["outer", "inner", 2]]` to copy the outer right edge onto the inner left through point 2, then let each continue to its own tip. Editing either shared edge moves both. The optional `fan` expands to ordinary locks and forks in `part.recipe["params"]["style"]`. Reuse that style in `hair_layout` to change the graph or add locks.
- Each edit applies `set` then `delta`. An inclusive `range` selects rail controls, defaulting to all except the root. Use `[0, 0]` for roots. Width is the full span, depth the midpoint Z. Freeze protects a lock during subsequent `relayout` proposals on existing IDs. Direct edits still apply. Unchanged locks reuse their sampled positions and UVs. Face indices, smooth normals and shading directions are assembled across the part. Replacing just `joints` and/or `weights` on a live layout records `skin_override`. Subsequent `hair_edit` calls preserve the custom skin on the same sampling grid. Changing row counts or adding or removing inner walls restores the layout binding and records a loss in the receipt. Keep the editable value before baking, replacing geometry or applying other generators.
- To hold the sampled points of a lock, call `kata.revise(ch, path, "hair_layout#0", freeze={"region": lock_id})`. Both walls and the tip stay fixed across direct edits, revisions and native saves. Inspect `replay.notes[step].frozen.seam_m` for a gap at a shared fork. Release the lock with `freeze=False` before changing its sampling.
- U crosses the sheet. V follows arc length along the central ridge. Set `bulge` as a fraction of width and optionally give `ridge` as a list of extra XYZ offsets in meters, one per control. In `mode="flow"`, cyan arrows show UV flow (`_HAIR_FLOW`). Gold ticks show the bind-space tangent (`_HAIR_HIGHLIGHT`) across the flow, rotated toward the tip by `tilt` degrees.
- Review frames the current part and puts the optional reference first, with overlays on the current row. Pass `views=[kata.frame(hair, at=[0, 0, 0.09], radius=0.06)]` for a close-up. Add `features={"eyes": ["eye.*.iris"]}` to compare visible pixels. With a reference, `report["views"][0]["overlap"]["eyes"]` gives the visible pixel count for each current lock over the reference eyes. Zero counts are omitted. Use a hairless copy to diagnose occlusion or another design to spot differences. Inspect `report["views"]` for totals and `report["colors"]` in ID mode for the swatches. See `kata.spec("hair_edit")` or `kata hair edit --help` for the contract.

### Sew pieces, then check the pose

Each panel is a 3D grid in meters. The cross product of the down-row and across-column directions points out. This example assumes a left thigh joint named `Thigh.L` and splits the skirt above into two charts. One seam ends early to leave a slit. Use the same construction with `hair=True` for locks that meet at the roots and split at their tips.

```python
rings = [row["points"] for row in shell["rows"]]
pattern = {
    "body": "body",
    "panels": {
        "a": {"rows": [ring[:25] for ring in rings]},
        "b": {"rows": [ring[24:] + ring[:1] for ring in rings]},
    },
    "seams": [
        [{"panel": "a", "edge": "right"}, {"panel": "b", "edge": "left"}],
        [{"panel": "b", "edge": "right", "range": [0, 1]}, {"panel": "a", "edge": "left", "range": [0, 1]}],
    ],
}
pattern["panels"]["b"]["rows"][-1][-1] = [-0.01, *rings[-1][0][1:]]
skirt = kata.surface_panels(haired, "dress.skirt", pattern)
contacts = [{"part": "body", "side": "normal", "clearance": 0.003, "reach": 0.02}]
step = {"name": "step", "joints": {"Thigh.L": {"axis": [1, 0, 0], "degrees": -45}}}
review = kata.surface_review(skirt, "dress.skirt", {"poses": [step], "contacts": contacts})
print(skirt.receipt["charts"], review["frames"])
solve = {"iterations": 8, "contacts": contacts, "bend": 0.2, "centroids": True}
edit = kata.surface_settle(skirt, "dress.skirt", {"pose": step, "morph": "fit", "solve": solve})
print(edit.receipt["before"], edit.receipt["after"])
preview = kata.pose(edit, edit.receipt["pose"])
```

- For a fitted profile, `kata.surface_section(ch, "body", {"origin": [0, 1, 0], "normal": [0, 1, 0], "rays": [[0, 0, 1]]})` returns cut segments with face IDs and sorted distances per ray. Check for misses and multiple hits. For trim, replace a panel's `rows` with `"band": {"points": centers, "width": 0.01, "offset": 0.002}`. The band projects onto `body` or its named `region`.
- Set `columns` to resample rows by arc length. Pair equal numbers of boundary samples using inclusive ranges, reversing one to flip it. Seams average positions and preserve separate UVs. Each named panel is a face region. Optional `thickness` adds inward lining and a rim along open edges. Set `body` to transfer skin and anchors, adjust `blend` as below and call `follow` after shape changes.
- Test poses from the character's rig. Inspect strict crossings separately from sampled vertex and centroid gaps. Default `closed` reports unknown on open surfaces. Use `normal` or `reverse` when local winding is trustworthy. Optional `reach` excludes distant gap samples. Strain measures absolute change in principal stretches relative to bind.
- Solve from inner to outer with each contact part frozen. Use `mobility` to pin vertices and `initial` to supply a starting shape in the measured frame. Inspect self-crossings and strain after each solve. Omitting both `pose` and `morph` edits bind positions and updates anchor offsets. A posed solve adds a position morph and returns the pose that drives it. Pass that pose into the next layer's solve and save it alongside the native GLB. Inspect the export receipt for losses.

Use `kata surface section|panels|review|settle --help` for the CLI. See [the synthetic tests](tests/test_surfaces.py) for panel, contact and corrective examples.

### Drape and edit a garment

Give each panel a flat material size or an XY grid in meters and a separate XYZ placement. Use a strip of fabric to try it on any character `ch`.

```python
front = {
    "rest": [0.34, 0.4],
    "rows": [[[x, y, 0.18] for x in (-0.14, 0.14)] for y in (0.95, 0.55)],
    "resolution": [61, 51],
}
waist = {"edges": [{"panel": "bib", "edge": "top"}], "gather": 0.34 / 0.28}
fold = {"panel": "bib", "line": [[0, 0.1], [0.5, 0.4], [1, 0.1]], "width": 0.08, "depth": 0.008}
pattern = {"panels": {"bib": front}, "interfaces": {"waist": waist}, "pins": ["waist"], "folds": {"third": fold}}
apron = kata.garment_drape(ch, "apron", pattern)
edit = {"patch": {"folds": {"third": {"post": 0.004}}}, "local": {"fold": "third"}}
changed = kata.garment_edit(apron, "apron", edit)
print(changed.receipt["selected"], kata.garment_review(changed, "apron", {})["frames"][0]["panels"])
```

- An interface joins directed panel edges or edge ranges end to end. Give `seams={"join": ["waist", "beltBottom"]}` to sew two interfaces. A shorter whole edge can refine to match the other side. Give matching interval counts for partial seams. Gather divides the stitch length while preserving material area. Allowance records the cut margin outside the simulated stitch line.
- Folds use panel UV from top left to bottom right, independent of texture UV. Use `angle` in degrees for a signed bend bias, `depth` before relaxation and `post` after. Both displacements follow the surface normal. Use `solve.steps=0` to inspect placement. Start with separated layers, use `contacts` as in `surface_review` and set `solve.self_gap` for self contact. Recheck after smoothing, post edits and thickness.
- The result is an editable mesh. Native GLB retains the pattern, including through manual position edits. A full `garment_edit(ch, path, {})` refits from the saved placement against current obstacles and replays local point and field edits. Inspect `replay.notes` for missing panel stations and incompatible columns. A local solve uses the current exterior as a fixed boundary. Select a panel, both sides of a seam or the old and new footprint of a fold. A fold-only patch adds the difference of two local solves so repeating it preserves sculpted detail. The drape step saves the exterior point IDs on both walls and any local fold offsets. Subsequent revisions keep that boundary. Choose a new region with `garment_edit`, omit `local` for a full solve or release the boundary with `revise(..., freeze=False)` before resampling. Use `layer_bind` with `{"driver": "apron", "seam": {"id": "waist", "at": 0.5}}` to keep trim attached at a material arc fraction.
- Pass `poses` for a motion check. Give `outline` sections with a height, horizontal axis and desired projected extent. Inspect panel strain against flat material, seam length mismatch, crossings and signed outline errors. See [examples](tests/test_garment.py) and `kata garment drape|edit|review --help`.

#### Cut, pleat and attach

Try a 32 cm cotton strip folded into a 20 cm waistband. Examine the unrelaxed section first, then let it hang.

```python
strip = {
    "rows": [[[x, y, 0] for x in (-0.1, 0.1)] for y in (0.2, 0.1)],
    "rest": [0.32, 0.1],
    "resolution": [21, 81],
    "fabric": "cotton",
    "grain": 0,
    "pleat": {"kind": "knife", "count": 4, "stitch": 0.03, "spacing": 0.0016},
}
pattern = {
    "panels": {"strip": strip},
    "interfaces": {"waist": {"edges": [{"panel": "strip", "edge": "top"}]}},
    "pins": ["waist"],
    "solve": {"steps": 0},
}
cut = kata.garment_drape(kata.Character(), "skirt", pattern)
print(cut.receipt["construction"]["strip"])
solve = {"steps": 12, "self_gap": 0.0003, "backend": "auto"}
skirt = kata.garment_edit(cut, "skirt", {"patch": {"solve": solve}})
print(skirt.receipt["backend"], skirt.receipt["fit"]["panels"]["strip"])
```

- On a grid, each repeat takes the surplus over its own placement arc. Divide the column intervals evenly or specify `intervals` per repeat. For example, `{"kind": "ruffle", "count": 3, "intervals": [10, 16, 14]}` places two internal notches at columns 10 and 26 on a 41-column panel. Allow at least 5 intervals per `knife` return or 10 per mirrored `box`. Use an even count per repeat for `accordion` (at least 2), `gather` and `ruffle` (at least 4). A ruffle retains the root notches and opens toward the hem. Give it a `heading` length in meters (for example 0.018) and at least eight intervals per repeat to merge three small gathers into each free-edge flute. This eases in the excess faster near the seam. `reverse` flips the section. `memory` scales rest curvature from 0 to 1. Ties start at the top and continue for `stitch` meters. `solve.stitch` sets their stiffness. The receipt lists crease paths and ties by vertex.
- A positive `pleat.press` (angular stiffness in N·m/rad before the aspect ratio correction) replaces the fixed curvature target with a signed dihedral spring on each crease segment. The solver measures the angle in the folded panel, scales it by `memory` and updates the angular gradients in the moving cloth frame each time step. Try `"press": 0.00005` and `"memory": 0.95` on the knife pleat above.
- For a fitted or sculpted panel, `"shape_rest": [0.9, 0.25]` blends the squared rest lengths toward the placed shape, from 90% at the top to 25% at the bottom. Both weights default to zero. This changes the in-plane rest metric and leaves the panel free to move. The `guide` spring separately attracts points toward their placed positions. The original cut still determines mass, grain, UVs and the strain reported in `fit`.
- For darts or armholes, give `rest={"outline": xy}` with a simple polygon in meters, sampling curved edges at the desired notches. Closure is implicit. `rows` places the bounding box, and `resolution` controls interior sampling. Join directed spans with interfaces such as `{"perimeter": {"panel": "bib", "range": [3, 2]}}`. Each endpoint is an outline vertex index. The vertex after the last wraps to zero. See the [dart and pleat tests](tests/test_garment.py).
- Choose a [fabric](assets/fabrics.json) per panel or supply its full record. These are tunable starting values. Warp starts along material +Y. `grain` rotates it in degrees. Stretch and bend vary with grain. Density is in kg/m², friction is dimensionless and contact thickness is in meters. Render material and mesh thickness are independent. Inspect the resolved values and mass in `fit.panels`.
- `auto` uses Vulkan compute when a hardware adapter is available, with CPU fallback. `cpu` forces host execution. `gpu` requires Vulkan and also accepts a software adapter for testing. Read the backend in the receipt. Vulkan uploads topology and inputs once per solve. BVH refits, vertex–face and edge–edge searches, contact planes, dihedral presses, colored sweeps, relative friction and displacement filtering run on the device. Only the result and status return to the host. Start with separated folds and check for intersections after editing and posing.
- For a badge facing +Z, call `kata.layer_bind(ch, "badge", {"driver": "skirt", "seat": {"axis": [0, 0, 1], "clearance": 0.0002}})`. The whole piece translates along the axis to first projected contact. Limit the driver with `region` when other surfaces overlap. Replay the bind after refitting. On existing trim, pass `"keep_skin": True` to keep a continuous authored weight field across nearby folds while the seam anchors and morphs still follow the driver. Inspect the side and back in `review_exposure` and compare the silhouette with `review_turnaround`.

#### Preview a seam under tension

Place the cut pieces separately. Each basting step shortens temporary cords between matching notches. Inspect the open seams before joining their simulation points and relaxing the garment as a unit. Each edit returns a new character.

```python
band = {
    "rows": [[[x, y, 0] for x in (-0.096, 0.096)] for y in (0.11, 0.085)],
    "rest": [0.192, 0.025],
    "resolution": [9, 121],
}
flute = {
    "rows": [[[x, y, 0.009] for x in (-0.133, 0.133)] for y in (0.081, 0.005)],
    "rest": [0.266, 0.076],
    "resolution": [33, 121],
}
machine = {"pitch": 0.019, "feed": 1.38, "tension": 120, "rows": [0.0024, 0.0072], "lift": 0.0007, "foot": 0.24}
pattern = {
    "panels": {"band": band, "flute": flute},
    "interfaces": {
        "top": {"edges": [{"panel": "band", "edge": "top"}]},
        "flat": {"edges": [{"panel": "band", "edge": "bottom"}]},
        "full": {"edges": [{"panel": "flute", "edge": "top"}], "machine": machine},
    },
    "pins": ["top"],
    "seams": {"join": ["flat", "full"]},
    "sew": {"steps": 58, "preview": True},
    "solve": {"steps": 94, "iterations": 25, "guide": 15, "self_gap": 0.00035},
}
basted = kata.garment_drape(kata.Character(), "trim", pattern)
print(basted.receipt["before_weld_m"], basted.receipt["fit"]["interfaces"]["full"]["threads"])
joined = kata.garment_edit(basted, "trim", {"patch": {"sew": {"preview": False}}})
```

- Use zero basting steps with preview for placement. Inspect the largest remaining gap per seam and the crossings in `garment_review`. Joining averages residual gaps, including conflicting pinned positions. Omitting `sew` joins immediately.
- A machine takes one directed grid edge or range. `pitch` measures cut length between needle holes. `feed` gives cut length per meter of thread. The thread resists extension with stiffness `tension` in N/m. The cut keeps its full metric between holes. Use `gather` separately if you also want to shorten the cloth's edge springs. `elastic={"ratio": 0.8, "stiffness": 300}` adds a second cord at 80% of the fed length.
- `rows` are signed distances inward from the stitch line in meters. Rows snap to grid courses by depth at the first endpoint. Needle holes snap to vertices. Inspect the actual sites in `receipt["threads"]`. Refine until there are free intervals between needles. `lift` seeds alternating puckers in meters. `foot` resists local bending along each row during basting. A signed `turn` in degrees folds a supplied allowance around the directed stitch line. **Include the allowance in the cut when using turn.** Use `press` to retain the fold.
- On a pressed pleat, `release=[0.03, 0.12]` keeps the first 3 cm down each crease and gradually relaxes the target angle below it over the final solve. At 12 cm the final target is flat. Inspect `fit.panels[panel].stack` for reversed tacked returns and signed gaps below fabric thickness. These are local samples. Recheck the free folds for contact.
- Use `route={"path": stations, "across": [1, 0, 0], "twist": angles, "width": widths}` instead of `rows` on a rectangular tape. Set over/under paths in XYZ and vary twist in degrees and placed width along them. The width axis follows the bends. Use `pulls=[{"uv": [0.5, 1], "to": end, "stiffness": 100}]` for a spring at the nearest material sample. For a moving pull through a buckle, animate a pinned end via a morph and use the buckle as the collision surface in `garment_motion`.
- A rigid trim can specify a contact face region in `seat.base` and named vertex rows in `seat.pins`. The seat tilts to the supported pins and stops at first base or pin contact. `receipt["pins"]` reports each gap and flags missed supports or gaps exceeding clearance plus `tolerance`.

#### Fit an imported garment

Put a thin triangle mesh on the same character as the target surface. Use point pairs from the `deform` vocabulary for an optional initial similarity fit, including landmarks, regions and joints. Use `solve.steps=0` for alignment alone.

```python
fit = {
    "body": {"part": "body.skin", "side": "normal", "clearance": 0.005},
    "align": [[{"region": ["skirt", "belt"]}, {"landmark": ["body.skin", "waist"]}]],
    "pins": waist_rows,
    "solve": {"steps": 55, "self_gap": 0.0004},
}
fitted = kata.garment_fit(ch, "skirt", fit)
print(fitted.receipt["before"], fitted.receipt["after"])
cache, report = kata.garment_motion(fitted, "skirt", "body.skin", poses, {"substeps": 8})
```

Use names present on the supplied assets. Coincident rows simulate together while UVs, topology and IDs stay on the render mesh. Pins hold after alignment. The fit attaches to the surface and transfers its skin when available. Check for leftover crossings, especially on capped, layered or deeply embedded imports.

To change the fit, take the `garment_fit@1` step name from `kata.recipe(fitted, "skirt")["steps"]` and call `kata.revise(fitted, "skirt", step, {"fit": {"body": {"clearance": 0.006}}}, dry_run="exact")`. Inspect the replay receipt and omit `dry_run` to apply it. Replay starts from the garment before fitting and carries later point edits forward. Native saves keep the original mesh for imports.

`garment_motion` starts with the current bind mesh and takes one pose per subsequent frame. Fitted meshes use the fitted rest shape. Thin pattern garments keep their material, pressed creases, seam threads and pins. Motion replaces placement guidance with `settings.guide` and drops construction pulls. Pins follow evaluated positions. Use `settings.pins` for additional render rows of the first garment. Pass `layers=["apron", "sash"]` to append more garment paths to the same solve. Set `self_gap` for contact within and between layers. Slice the cache using the half-open ranges in `report["rows"]`. The returned array has the same layout and contact checks as `cloth_motion` below. See [sewing and fitting tests](tests/test_sewing.py).

### Bake cloth against motion

Run `pixi run python examples/cloth_motion.py out.npz --backend gpu` for a [two-layer skirt and a swinging leg](examples/cloth_motion.py). The example saves 25 body poses and 97 cloth samples, including the initial pose. A stationary skirt intersects the raised leg. The [regression test](tests/test_cloth_motion.py) checks every substep against the moving body and against the cloth itself.

```python
import numpy as np
import kata

# One welded simulation mesh in meters. Join layers by concatenating their
# positions and offsetting the face indices of each successive mesh.
body = character.part("body.skin")
track = np.stack([kata.evaluate(kata.pose(character, p).value)["body.skin"] for p in poses])
cache, report = kata.cloth_motion(
    cloth_positions,
    cloth_faces,
    track,
    body.indices,
    {
        "backend": "gpu",
        "fps": 30,
        "substeps": 5,
        "iterations": 14,
        "projection_passes": 8,
        "pins": waist_ids,
        "clearance": 0.003,
        "self_gap": 0.001,
        "cache_substeps": True,
    },
)
print(report["backend"], report["body_lower_bound_m"], report["self_lower_bound_m"])
```

- Supply a separated drape and at least two body poses with constant topology. The first pose must fit the drape. Use a thin simulation surface with positive-area triangles. Weld only the intended seams, omitting duplicate render shells. Pins stay fixed in the input coordinate system. For a traveling character work in a common root frame. The drape provides rest lengths and curvature. This motion API uses uniform coefficients, including the optional spring to the initial shape (`guide`). See `kata.spec("cloth_motion")` for defaults.
- Each frame interval has `substeps` implicit steps. The body vertices interpolate linearly. `damping` is the velocity fraction retained per step. Each step predicts motion, runs elastic VBD and projects the deepest violated contact planes with Coulomb friction. For contact against moving layers use positive `self_gap`. Setting it to `None` disables both self and inter-layer checks.
- The numerical contract is separation along the piecewise-linear substep trajectory. For disjoint triangles the solver requires an axis separating **both** endpoints by at least half the requested gap. The reported bounds in meters are clipped to the respective targets. Faces sharing a vertex use conservative advancement on their nonincident features and have no thickness floor. Verification uses float32 and a roundoff margin. The solver can reject valid paths. Check placement and pins at a rejected step, then try more substeps for rapid motion or more projection passes for stacks. Capacity and unresolved-contact errors reject the bake.
- The default cache samples frame endpoints. Set `cache_substeps=True` to play back the verified segments. The sample time in seconds is `index * report["sample_every"] / (fps * substeps)`. Check decimated motion, deformation transferred onto a render mesh and subsequent edits separately. The GPU records the entire clip and maps one staging buffer after submission. The input and output must fit the adapter's buffer limits.
- Static draping retains an [OGC-inspired](https://graphics.cs.utah.edu/research/projects/ogc/Offset_Geometric_Contact-SIGGRAPH2025.pdf) per-vertex displacement bound and soft thickness forces. Moving obstacles can outrun a stationary bound, hence the swept boxes and support-plane check in motion. Contact choices and friction can diverge over long trajectories. Check pins, separation, crossings and response on each backend. Exact vertex comparisons are useful for short regressions.

### Skin across both legs

Closest-point transfer can switch legs abruptly near the middle of a skirt. For a rig with joints named `Hips`, `Thigh.R` and `Thigh.L`, the following field keeps transferred skin at the waist and gradually shifts the front of the skirt from hips to thighs. The coordinate ranges depend on the character.

```python
side = {"ramps": [{"axis": "x", "start": -0.04, "end": 0.04}]}
legs = {"from": "Thigh.R", "to": "Thigh.L", "amount": side}
lower_front = {
    "ramps": [
        {"axis": "y", "start": 1.12, "end": 0.962},
        {"axis": "z", "start": -0.078, "end": 0.072},
    ]
}
shell["blend"] = {
    "target": {"from": "Hips", "to": legs, "amount": lower_front},
    "amount": {"ramps": [{"axis": "y", "start": 1.145, "end": 1.12}]},
}
dressed = kata.garment_shell(haired, "dress.skirt", shell)
```

Each `amount` takes a number, a flat list of values in row order (omit duplicate seams), or a product of linear ramps. Each ramp goes from 0 at `start` to 1 at `end` in fitted coordinates, in meters. Amounts and ramps clamp to [0, 1]. The outer amount mixes the transferred weights toward the target. A target can be one joint or a blend of two targets.

### Lower-level calls

- A skinned `Part` has matching `joints` and `weights` arrays of shape `(N, K)` for any positive K. Use zero weight for unused slots. Native GLB stores as many `JOINTS_n` and `WEIGHTS_n` sets as needed. Posing evaluates the full rows.
- `kata.skin_compress(ch, "body", poses)` makes a four-slot copy for a runtime. The [receipt](examples/rig/README.md#measuring-four-slot-compression) gives the discarded weight and the displacement in every supplied pose by point ID.
- `kata.closest_points(ch, "body", points)` and `kata.closest_points(positions, faces, points)` return NumPy columns keyed by `face`, `barycentric`, `point`, `distance` and `signed_distance`. A closed outward-wound surface gives negative distances inside, including across duplicated seam vertices. Unknown signs use NaN in Python and null in JSON.
- `kata.transfer_weights(ch, "body", points)` and `kata.blend_weights(joints, weights)` return NumPy columns keyed by `joints`, `weights` and `dropped`. Repeated joints sum before ranking. The strongest four are normalized. The discarded mass is recorded per vertex, with a loss of 1 for a row left unweighted. Garment shells and bound layers keep the full interpolated skin. Their `attributes["_DROPPED_WEIGHT"]` marks unweighted rows.
- `kata.merge_weights(joints, weights)` combines repeated slots in order, preserving total mass. `kata.limit_weights` and `kata.pack_weights` accept four-slot and dense weights respectively.
- `kata.profile(value, count)` expands a scalar or checks a list. `kata.strip(rows, v)` builds a Part from rows of points and one V coordinate per row. Repeat the first point at the end of each row to close a strip. `kata.append_chains(ch, parent, chains)` takes a list of chains, each a sequence of (name, bind position) pairs.

The CLI reads arrays and objects from JSON files. Generation writes a GLB and prints the diff with defaults used and any skin losses.

```sh
kata hair cards in.glb haired.glb --path=hair.locks --group=group.json
kata garment shell haired.glb dressed.glb --path=dress.skirt --shell=shell.json
kata surface closest in.glb --path=body --points=points.json
kata skin transfer in.glb --path=body --points=points.json
kata surface profile --value=width.json --count=3
kata surface strip --rows=rows.json --v=v.json
kata skin merge --joints=joints.json --weights=weights.json
kata skin blend --joints=joints.json --weights=weights.json --limit=3
kata skeleton append in.glb rigged.glb --parent=head --chains=chains.json
```

An OUT that is a GLB may be `-`: the bytes go to stdout and the JSON the verb would have printed goes to stderr as one `{"report": …}` line, so verbs chain with pipes. Writing GLB to a terminal is an input error.

```sh
kata model pose in.glb - --pose=look.json | kata deform run - - --controls=edits.json | kata check run -
```

`kata.verify(old, new, expect, check=None, control_set=None)` (`kata model verify OLD NEW --expect=FILE [--check=REPORT] [--control_set=FILE]`) checks what a script did against what the agent wrote down, one result per claim: `pass`, `fail` or `unknown`, with the location that decided it. `may_change` and `must_change` are globs over diff field paths (`*` matches any run of characters); `problems.max` bounds the problem count of a check report of `new` you pass in, and is unknown without one, with a report of another character, or when that report skipped poses; `measures` bounds a measure of the control set (or an inline measure) by `min`, `max` or `max_change` from `old`, reports it when given no bound, and is unknown where it cannot be measured. `met` is true only when every claim passes; `summary` lists the rest. The CLI exits 4 when not met.

## Geometry standard

`kata.conform(character, "female", mapping=None)` (`kata check conform FILE --profile=female [--mapping=FILE]`) measures a character against the geometry standard in `assets/standard.json` (`kata.default_standard()`, `kata check standard`). Each item reports `value`, `band`, `target`, `status` (`pass`, `fail` or `unknown`), the joints, parts and landmarks it used as `evidence`, and a model-space `location`. An item whose joint, part or landmark is missing is `unknown` and names what is missing in `missing`. The CLI exits 0 whatever the items judge.

- Standard joints such as `upper_arm.L` resolve through the mapping by standard name, then by joint name. Joints named or mapped as `spring.*` own no vertices, so physics chains stay out of widths and the crown.
- Standard parts resolve by semantic path (`eye.L.sclera`, `head.face`) or region (`face`, `mouth_interior`). While any part sits outside the standard paths, a part kind nobody carries is `unknown` (unlabelled or absent), not `fail`.
- Proportions are relative to the head height H, from the chin to the crown. The crown is the top of the hair owned by `head`. A head without hair uses the scalp top and the standard's skull fraction; a face alone gives no crown.
- The `eye.L.upper.*`/`eye.L.lower.*` and `mouth.upper.*`/`mouth.lower.*` landmarks locate the opening; its size and rings come from the face mesh's boundary loop through all of them.

## Fit a subdivision cage

Start with control rows or an existing manifold polygon part in the target's coordinate frame (meters). Choose the edge flow first. Wrap rows with `closed=True` for an eyelid or limb, and add rows through a rim and down its inside wall. The solver changes the control positions while preserving topology, IDs, seams and named regions. Here a plane learns a raised profile from an independently sampled surface.

```python
import numpy as np
import kata

x, y = np.meshgrid(*[np.linspace(-0.01, 0.01, 7)] * 2)
base = kata.subd_cage(np.stack([x, y, 0 * x], axis=-1))
cage = base.replace(regions={"nose": np.arange(len(base.indices))})
u, v = np.meshgrid(*[np.linspace(-0.01, 0.01, 41)] * 2)
z = 0.002 * np.exp(-((u / 0.005) ** 2 + (v / 0.008) ** 2))
target = kata.subd_cage(np.stack([u, v, z], axis=-1))

midline = list(range(3, 49, 7))
settings = {
    "fixed": [0, 6, 42, 48],
    "slides": [{"vertices": midline, "normal": [1, 0, 0]}],
    "curves": {"profile": {"vertices": midline, "points": np.stack([u, v, z], -1)[:, 20].tolist()}},
}
fitted, fit = kata.subd_fit(cage, target, settings)
surface, info = kata.subd_evaluate(fitted, 3, derivatives=True)
audit = kata.subd_measure(fitted, target, settings | {"maps": True, "coverage": {"samples": 4096}}, level=3)
print(audit["regions"]["nose"]["worst"], audit["curves"]["profile"]["p95_m"])
print(audit["coverage"]["worst"], fit["crossings"])
```

Save `fitted`. Its part attribute `subd_level` stores the last solve level, also used by default for evaluation and measurement. Pass the temporary `surface` to geometry consumers such as the renderer. It samples the Catmull-Clark limit at dyadic coordinates with smooth boundary chains. Each level doubles the edge resolution. Normals come from the tessellation. The view uses the shared resampling rules for morph displacements, skinning, landmarks and attributes. Corner data such as UVs follows bilinear subdivision within each island. Seam copies share one geometric sample in `info["samples"]`. See `info["omitted_attributes"]` for skipped custom attributes.

- `info["jacobian"]` is a CSR matrix with `offsets`, `indices` and `weights`. Multiply each XYZ column of `cage.positions[info["controls"]]` by it to get limit positions at that level. Its transpose maps sample gradients to control gradients. Vertices sharing a point ID use one column and must agree in position and morph displacement.
- Constraints address cage vertex indices. A slide with `direction` allows line motion. A slide with `normal` allows motion in a plane. Both pass through the original control. Pins take precedence. Curve vertices follow adjacent edges. Repeat the first vertex and first polyline point for a loop. Samples slide along the polyline unless `paired=True` pairs the two lists in order.
- For nearby sheets use e.g. `"regions": {"lid": {"target": "inner_wall"}}` to limit closest points to a target region. Eye, lid, nose, mouth, lip, brow and ear region names get 4× weight and a 0.15 mm tolerance by default. Other regions get 1× and 0.5 mm. Set `feature` explicitly for other names. Weights affect the solve. Tolerances count misses. A marked fan triangle includes its whole polygon.
- `stages` progress from coarse sampling and strong displacement regularization (`bend`, `stretch`) to fine sampling. Add `fair` to smooth curvature along strips. `backend="auto"` tries Vulkan for at least 16,384 final probes, with a CPU fallback. Force `gpu` or `cpu` to compare. The linear solve and audits run on CPU. Inspect `history` for the projector and stalled steps, and `crossings` for intersecting triangle pairs. Local fold checks cannot guarantee a collision-free result.
- Region and curve statistics count individual samples. `map` rows give group, name, surface vertex, distance and offset along the target winding normal (zero for curves), all lengths in meters. A worst sample includes its supporting controls, limit weights and the correction each can follow under its constraints. Use `coverage` to sample target area back onto the tessellated fit. Restrict it with `region` if only a patch should be covered. These sampled errors can miss narrow gaps. Measure again at a higher level and inspect silhouettes.

## Edit and compare local topology

Continue with the cage and target above. Each trial starts from the same cage. The solver also refits the original topology under the same stages and tolerances.

```python
trials = {
    "support": {"edits": [{"ring_insert": {"edge": [2, 3], "fraction": 0.6}}]},
    "slide_free": {"release": [24]},
    "ridge": {"edits": [{"crease": {"edges": [list(e) for e in zip(midline, midline[1:])], "sharpness": 1.5}}]},
}
best, comparison = kata.subd_adapt(cage, target, settings | {"coverage": {"samples": 4096}}, trials)
print(comparison["selected"], comparison["trials"]["support"]["gain"])
smoothed, report = kata.subd_fair(
    best,
    {"vertices": list(range(7, 42)), "keep": [midline], "fair": 0.1, "hinge": 0.02, "max_move_m": 0.0001},
    level=3,
)
print(report["structure_drift_m"], report["crossings"], kata.cage_topology(smoothed)["pole_sites"])
```

- Each edit takes a cage and a dictionary, and returns an edited cage and a report. Use vertex and polygon indices in the current cage. After connectivity changes, `remap` maps input vertex indices to output indices or null. Persistent point and face IDs identify survivors. Inspect `omitted_attributes` before saving.
- `ring_insert` follows opposite quad edges, including across UV seams. Use `densify` on parallel strips with optional stop polygons for three-way cuts ending in quads. `ring_remove` dissolves an interior row. `resample` spaces an open or closed row by arc length and leaves neighboring rows fixed, adding triangles where counts differ. Keep these rows within a UV island. Pass `closed` and omit the repeated endpoint. For a loop use `ring_resample` with `vertices` and `count`. When counts differ by two, the optional `transition` index on the shorter loop places an all-quad transition. Shrinking an interior loop staggers the two transitions half a loop apart. Both return the output indices in `row`.
- `reroute` rotates an interior diagonal. `pole_move` transfers a valence of three or five to a regular neighbor. Both change four valences. Use `roll_in` to extend a boundary with offset rows, `patch_replace` for an inset template and `surface_layer` for a detached copy with its own region. Map each sheet to the appropriate target region. The optional fit setting `separate` projects controls along the oriented base normal. Check crossings again on a finer evaluation.
- `crease` accepts edges and corner vertices. Sharpness decays by one per subdivision step with a fractional final step. Zero clears it. See [topology settings](assets/topology.json) for the supported range. `subd_fair` holds the support of the sampled limit chains fixed. Repeat the first vertex in a closed chain. Check off-feature turns and strip energy on the same cage before and after smoothing.
- `subd_adapt` tracks inserted vertices along guide chains. Supply replacement settings for paired guides or deleted controls. It excludes fits with reported crossings and minimizes the largest (P95 + maximum) / tolerance across groups, including reverse coverage when requested. Keep measurements comparable between trials. Inspect the result under grazing light before choosing a denser cage.
- Topology edits and `subd_fair` append replayable steps. Use `kata.recipe(character, path)["steps"]` to find the step, then pass a merge patch such as `{"edit": {"fraction": 0.4}}` to `kata.revise`. The adaptive fit records the winning edits and the fitted offsets in local point frames. Replay transports those offsets by stable ID without storing the target or guide curves. To compare alternatives again, call `subd_adapt` with the target.
- New `subd_fit` and `subd_adapt` steps remember pins, line and plane slides in the original bind frame by point ID, plus any detached-layer clearance. Read `revision.receipt["constraints"][f"{path}:{step}"]` after `revise`, including dry runs. Each group reports missing IDs, violated point count, maximum residual in mm and the worst point on the **final** cage. A pin overrides a slide. Checks allow float32 rounding. Warnings can occur with zero orphans. Target and guide distances stay unknown until measured again. Earlier files without stored rules need a fresh fit to enable these checks.

## Face

For `head.face`, `head.scalp` and their descendants, the renderer orients shading normals using the visible side of each triangle. At grazing angles it reflects only the component crossing the view tangent. This prevents bright seams across smooth cheeks and chins. The geometry normal channel remains unmodified.

Use [feature recipes](examples/features/README.md) to combine a rest sculpt, expression drivers, eyelash strips and landmark-based paint. Start with the synthetic example or find local examples with `kata.resources("feature_recipe")`. Each section works independently, including a repaint on a saved character.

Face shape edits are `deform` controls on the standard landmarks that `kata.annotate` finds on `head.face`: eye corners `eye.L.inner`/`outer` and lid chains `eye.L.upper.*`/`lower.*`, mouth corners `mouth.R`/`L` and lip chains, `nose.tip`, and the `brow.L`/`brow.R` regions of `brow`. `kata.deform_controls()` holds them beside the body controls (eyes, brows, nose, mouth, jaw width, face length); each is plain data, a list of field terms anchored on those names, so an agent can read one, copy it, change it or write its own field instead. Values scale each term; the receipt measures the control set's eye, brow, nose, mouth and jaw measures before and after.

```python
import kata

base = kata.annotate(kata.load("avatar.vrm")[0]).value
edited, receipt = kata.deform(base, controls={"eye_spacing": 0.002, "eye_tilt": 4, "mouth_width": 0.1})
print(receipt["measures"]["eye_gap"], receipt["undeclared_measures"], receipt["unclosed"])
print(kata.face_measure(edited)["unclosed"])  # []: blinks still close
png, sheet = kata.face_sheet(base, [{}, {"eye_size": 0.1}], views=[[0, 0]])
```

[Face fitting](examples/face_fit.py) is an editable recipe for upright annotated heads with open eye and mouth rims and a complete `head.face` shell. Work on the base before dressing it. From the repo root, try

```python
from examples.face_fit import fit, profile, controls

before = profile(base)
edited, fit_report = fit(
    base,
    {"eye_width": before["eye_width"] + 2, "far_over_near_45": 0.55},
    ["eye_spacing", "eye_size", "eye_wrap"],
)
print(fit_report["goals"], fit_report["after"], kata.face_measure(edited)["unclosed"])
replay = kata.deform(base, controls=fit_report["controls"], control_set=controls(base))
```

Lengths are percentages of D, the lateral distance between eye opening bounding-box centers. Section numbers are percentages of chin-to-eye height E. Widths use the surface within 0.75 D behind the nose. Depths are relative to the front edge at eye level. Far/near ratios project both openings at the named yaw in degrees without occlusion. Check actual visibility with `review_head`.

The fit uses bounded steps from neutral. `protect` adds soft targets for unchanged sections of the base. Explicit goals take priority. Inspect achieved values even when the solver returns successfully. Override a control's range with `limits` in its native units. The head-scaled fields include `chin_width`, `chin_depth`, `nose_depth`, `lip_depth`, `eye_wrap` and `eye_open`.

- Eye controls carry their side's terms in the eye's own frame (inner to outer corner, up, their cross product) and let only the eye joints follow; the other face controls move no joints. Terms whose reach overlaps, such as both eyes at the bridge of the nose, blend by weight.
- `kata.face_rig()` (`kata face rig`) is the readback rig `face_measure`, `face_sheet` and `face_compare` use: features built from landmark chains and regions, the expressions to read and which must close. Pass your own rig to read other names.
- The bundled rig measures and draws the available features. Check `missing_features`, `missing_parts` and `missing_irises` when reviewing an unfinished head. If some requested expressions lack morphs, `sheet["missing"]` lists them and `kata.face_sheet(base, **sheet["next"]["args"])` repeats the available rows. Explicit rigs keep strict checks.
- `face_measure` reports, per expression, each feature's corners (`start`, `end`), `width`, `height`, `tilt` and `opening` (the blink gap when closed), and spans such as `eye_gap`, in meters. `unclosed` lists closures whose opening stays above the rig's `closure` fraction of the neutral opening; `missing` lists expressions the character cannot pose.
- `face_sheet` draws one row per expression and one column per set of deform controls and view, all through one fixed camera, and returns every mark in cell pixels with depth and visibility, the visible fraction of each iris and the cell's measures. `face_compare(base, {"eye.L.upper.00": [x, y], ...}, image=reference_png)` fits scale and shift (no rotation) from your reference points onto the rendered landmarks and reports each landmark's offset in pixels and meters, with a side-by-side PNG.
- `param_tune` and `deform` compose: param controls set the global head or body shape, deform controls refine it locally, in either order. Each adds a step to the driver's recipe, and `param_tune` finds its saved shape among those steps.

```sh
kata deform run base.glb edited.glb --controls=edits.json
kata face measure edited.glb | jq .unclosed
kata face sheet base.glb sheet.png --edits=variants.json --views='[[0,0],[30,10]]'
kata face compare base.glb --reference=marks.json --image=reference.png --png=compare.png
```

### Layered eyes

Start with an upright +Z rest head. Each eye needs an open boundary on `head.face` with vertex landmarks for the inner and outer corners. Map `head`, `eye.L` and `eye.R` and supply a blink on the face for closure. Use `--annotate` on a normalized base that still needs landmarks and mappings. Keep the input for revisions.

```sh
pixi run python -m kata.eyes base.glb eyes.glb --radius 1.0 > build.json
pixi run python examples/eye_review.py base.glb eyes.glb --out review
```

The builder prints the resolved design, warnings, measurements and triangle counts. Edit the `design` object and pass that object alone as `--design design.json`. Missing fields take the defaults in `eyes.Design()`. Each generated part records the design, groups and material overrides in `recipe["params"]`. Keep the original head, pivot radius and any custom materials with the recipe.

To trace one eye, use front image pixels with Y down. Follow the skin rim from nose to temple on both lids, including both corners. Mark the full iris box (estimate the occluded edge). Supply boxes as left, top, right, bottom. The pupil center takes precedence when both boxes are present. Depth and unobserved quantities come from `prior`.

```python
from dataclasses import replace
import kata
from kata import eyes

base, _ = kata.load("base.glb")
draft = eyes.fit_front(
    [(20, 51), (41, 29), (70, 22), (103, 30), (120, 45)],
    [(20, 51), (40, 73), (68, 80), (100, 70), (120, 45)],
    iris=(36, 15, 98, 83),
    pupil=(59, 38, 75, 60),
    glints=[(46, 34, 54, 40)],
)
design = replace(draft, iris_wrap=0.75, blink_arc=0.04, lower_lift=0.05)
head = eyes.with_radius(eyes.build(base, design), 1.0)
print(design.warnings(), eyes.measure(head))
pose = eyes.gaze(head, yaw=8, pitch=-6, blink=0.5)
head.save("fitted.glb")
```

Distances use each eye opening's horizontal width unless marked in meters. Positive depth recedes. `iris_out` points toward the temple and `iris_up` toward the brow. Glint positions and sizes use iris radii, with +X to screen right on **both** eyes. For meshes alone, `eyes.generate(upper, lower, design, side="L")` takes two inner-to-outer XYZ chains in meters (+X toward the character's left) and returns unskinned parts with UVs.

| What to inspect | What to change |
|---|---|
| Opening shape and far eye at 45–65° | `contour`, `socket_depth` and `outer_depth` deform the face. Preview the field with `kata.deform(base, field=eyes.socket_field(base, design))` and check the applied step. |
| White cutting across the iris in a side glance | Check `sclera_depth` and `sclera_bulge` against `iris_depth`, `iris_wrap` (0 faces front, 1 follows the rim plane) and `concavity` (positive raises the rim). |
| Slender side profile or double outline | Adjust `lid_depth`, `lid_inset`, `lid_shadow`, `liner` and `lower_liner`. Compare the eyelid against the crease and wing during closure. |
| Gaze travel and excess white | `with_radius` moves the eye pivots while preserving rest geometry. `gaze` turns toward +X and +Y in degrees and mixes blink and wide controls with `follow`. Tune `blink_arc` at half closure and `lower_lift` when looking up. External players need their own drivers for these pose weights. |

By default `build` fits both sides and replaces the standard layers. Use `groups=["optics"]` to replace only iris, pupil and highlights. The other groups are `shape` (face and corrective morphs), `socket` (sclera, lid and shadow) and `ink` (lashes and crease). Rebuild dependent layers after changing the rim. Edits inside replaced layers are lost. Override the swatches with existing material IDs, e.g. `materials={"iris": "violet"}`, or a JSON map via `--materials`. Iris, pupil and each glint use separate centered disk UVs.

The [review example](examples/eye_review.py) fixes cameras from the first head and saves PNGs and a `review.json` for five views, five gaze directions and three blink weights. Each model needs a left and right iris part or region in the same rest frame. `eyes.projection(head, render)` uses the frontmost ID pass, counting pupil and glints with the iris. The white bands are contiguous sclera pixels above and below the median visible iris column, or `None` if unavailable. Check color alongside the counts for hair, translucent shadows and occlusion away from that column. These are observations for the sampled views.

### Static face gap

`kata.face_gap(candidate, reference, baseline=None, panel="overview")` compares two neutral skin shells across topologies and returns `(png, report)`. Start with `overview`, find a patch on `locate` and check its profile on `lines`. Pass the previous round as `baseline` to audit a round on identical support. `report` has frame evidence, units, windows, counts, signed differences, section data and patch anchors.

```python
import kata

goal = kata.load("reference.glb")[0]
png, gap = kata.face_gap(
    kata.load("candidate.glb")[0], goal, baseline=kata.load("previous.glb")[0], panel="locate", probes=[(0.37, 0.64)]
)
print(gap["regions"]["cheek.L"])
print(gap["probes"][0]["candidate"]["anchor"])  # original part, triangle and barycentric weights
```

Use upright +Z heads in the rest frame. The default selection follows `kata.anatomy`; `parts` and `hints` apply to every head, as for `anatomy`. For an imported material containing detached lashes, teeth or other overlays, pass `largest=True`. This keeps the largest island of each selected part by triangle count, connected by vertex index before welding. Leave it off for split halves. Check registration evidence, orientation, the chin and both eye holes. A missing frame needs better selection or hints.

Pass a nonempty `probe["candidate"]["anchor"]` directly to `kata.explain(frame, sample=anchor)` with a render of the original candidate. The address retains the original polygon and point IDs even with `largest=True`.

Each head has its own anatomy frame. E is the vertical distance from the chin bottom (t = 0, Z = 0) to the eye line (t = 1). +X is character left, +Y up and +Z forward. Deltas are candidate minus reference. Multiply a distance in %E by the candidate's `registration.candidate.e / 100` for metres. Moving the eyes or chin can change the frame. Use a different character to check style, and the same character for identity.

| `panel` | What to read |
| --- | --- |
| `overview` | Matched clay, signed depth, broad normal mismatch, short deviations and broad turns. Regional P90 pairs run from reference to candidate. Shared rays are counted against valid reference rays. |
| `locate` | Signed differences, numbered patch centres and original candidate triangle IDs, rim overlays and landmark displacements. Check central rim sections when upper and lower extrema slide sideways. |
| `lines` | Midline, front and 45 degree outlines at one pixel spacing, inclination, and eye and lip loops. Each chart expands its own axes. Gaps stay open. |
| `clay` | Front, 45 degree and profile views under the shared review relief, with normals rebuilt from the geometry and as stored. Missing normals use rebuilt ones. |
| `change` (needs `baseline`) | Change in pointwise absolute error on the same rays and section directions for all three heads. Negative is closer. Check lost coverage and local regressions. |

The frontal grid, windows, scales and sheet colors are in `assets/review.json` under `study.face_gap`. Depth compares skin on the same orthographic ray. Use patch means to locate differences. Start edits with smaller steps and remeasure. The mask discards misses, Z at or behind -0.5 E and triangles with forward normal component at or below 0.25. Near silhouettes, read the contour curves. Surface samples are weighted by projected area.

**Ripple** is the angle between the centre normal and the normalized sum of the two normals 0.04 E away. **Turn** measures the angle between broader normals 0.12 E apart. Both use vertex normals rebuilt from geometry, smoothed by three separable box passes with radii of 2 and 7 pixels respectively. Each pixel combines the available horizontal and vertical sections by root mean square. An even arc can have little ripple and a strong turn. Flattening loses that turn. A deliberate crease can score high on both. Compare the same feature across heads and check the clay before smoothing. Blank areas and unknown sections supply no evidence.

### Head turntable

`kata.review_head` registers each upright +Z head separately on the eye-to-chin height E from `kata.anatomy`. The default camera makes five complete yaw rings at 0°, ±30° and ±60°, plus a half-second hold at each pole. Yaw turns from +Z toward +X. Positive pitch looks down. Use the same options as `render_video` for labels, channels, recipes and hardware selection. Give `camera` to turn another camera about its `look_at`.

```python
cells = [("base", base), ("fit", edited)]
review = kata.review_head(cells, "orbit.mp4", orbit={"steps": 96}, size=(640, 640))
print(review["adapter"])

# Scrub angles and compare pixel counts offline. The videos stay beside or below the HTML.
from pathlib import Path
from examples.head_review import write_player

write_player(Path("review.html"), {"Comparison": review})
# Find and replay the most exposed scalp. Compare the identical view at higher resolution.
worst = max(review["frames"], key=lambda f: f["values"]["visible_pixels"][1].get("head.scalp", 0))
print(worst["index"] / review["fps"], worst["label"])
v = worst["values"]
kata.review_head(cells, "angle.png", orbit={"views": [[v["yaw"], v["pitch"]]]}, size=(1024, 1024))
```

- In the player, switch between reviews to keep the nearest angle. Use the arrow buttons to step between camera samples, including held poles. Pick a cell and a part, then jump to the minimum or maximum visible area at the current pitch.
- A part missing from a cell's visible pixel counts has zero pixels in the ID pass. Counts include any visible neck or ear on the scalp mesh. Check the frame before treating exposure as a defect.
- For close-ups give `camera=kata.frame(character, part="head.face")` with `orbit={"pitches": [0, 20, -25]}`. For unobstructed views from below, supply a second cell with the torso and clothes in its recipe's `hide` list. The original cell shows the assembly.
- For unannotated references, posed heads or exact before/after comparison, give each cell the same `camera`. It turns about its `look_at`. A single view supports PNG. The summary lists each cell's camera and each frame's direction and up.

```sh
kata review head base.glb orbit.mp4 --variants='[{"file":"fit.glb","label":"fit"}]' --orbit='{"steps":96}'
kata review head fit.glb chin.png --orbit='{"views":[[35,-35]]}'
```

### Expressions and bound layers

Start with `kata.expression_check(base)`. It samples the standard controls and compounds and any additional mappings. Inspect `missing`, `stationary` and `incomplete` before choosing what to author. A compound is incomplete when a required ingredient is missing or stationary, or a part that ingredient moves stays still in the compound. This is a coverage check. Use `moved_m`, `face_measure` and renders to judge the performance.

```python
upper = "eye.L.upper"
lower = "eye.L.lower"
rows = [{"curve": upper, "offsets": [[0, y, 0.0003]], "v": v} for v, y in enumerate([0.001, 0])]
lined = kata.layer_bind(base, "eye.L.ink", {"driver": "head.face", "rows": rows})
control = {
    "curves": {upper: {"toward": lower, "amount": 1, "nearest": True}, lower: {}},
    "min_area_ratio": 0.02,
}
profile = {"iterations": 24, "controls": {"shut": control}, "mixes": {"soft": {"shut": 0.5}}}
bound, receipt = kata.expression_bind(lined, "head.face", profile)
print(receipt["residual_m"])
edited = kata.deform(bound, controls={"eye_size": 0.04})
samples = [{"name": name, "expressions": {name: 1}} for name in ("soft", "shut")]
print(kata.layer_check(edited, {"head.face": "skin", "eye.iris": "iris"}, poses=samples))
print(kata.expression_check(edited)["reversed"].get("shut"))
```

- `layer_bind` generates UV strips on ordered landmark chains. Each row accepts one offset or one per mark. To bind any existing mesh, omit `rows` and choose a driver and optional region. The saved recipe records triangle anchors and model-space offsets. Supply your own `anchors` and `offsets` for precise placement. Skin and driver morphs follow those anchors. Limit inheritance with `morphs` or add `responses` such as `{"spark": [[0, 0.001, 0]]}` for a local movement. Material, texture, shading and lighting are independent. Keep driver topology stable.
- `expression_bind` replaces an authored control's binds on the selected part. Native targets remain available. A control can start with `basis` weights on local native morphs. Curves match by index or project onto the nearest segment of the posed chain. An empty curve holds its marks fixed. Use curve `offsets` for interpolated vectors, `regions` for translation and additive scale about a region mean, or control `offsets` for per-vertex deltas in meters. Profile updates merge by name. Mixes resolve into ordinary binds in dependency order. Reapply a mix after changing an ingredient's mapping.
- `min_area_ratio` optionally projects signed triangle area constraints during the solve. The projected area along a linear blend from rest is quadratic. `reversed` reports each nonpositive minimum as `[face, weight]`, including intermediate collapses. Inspect these candidates visually. Intentional compression and large rotations can trigger them. A low pin residual alone does not guarantee closure or separation.
- Native GLB saves the editable recipes. Call either bind op with its recipe omitted to replay. Param and deform edits refresh the expression drivers and their dependents. An explicit `deform` targeting the bound part detaches it and records the prior recipe under `params.on`. A named `sculpt` layer reapplies after the binding. VRM carries baked skin and morph binds. Check the export manifest and read back the result.
- Review selects visible triangles by part or region. For example, `eye.L.iris` can live on `eye.iris` and `brow.L` on `brow`. Check an open eye and a wink from the same camera. Use `review_overlay` for silhouettes and `review_depth` for signed depth.

### Preferred measurement ranges

Pass a guide to `kata.range_guide(base, guide)` or `kata.review(base, guide=guide)` for the same report under `ranges`. The CLI accepts a JSON file with `kata review ranges in.glb --guide=guide.json`. Discover local profiles with `kata.resources("range_guide")`. Without a guide the report uses pooled head anatomy and leaves uncalibrated measures unrated.

`kata.review_turnaround(character, "sheet/", views=None)` (`kata review turnaround in.glb sheet/ out.png`) compares a character with a 2D turnaround: the unlabelled front, side and back PNGs and `registration.json`. It renders each view orthographically at the drawing's size, with the height between the registered sole and top rows, or through your own camera from `cameras={"side": camera}`, and returns one sheet (drawing, render, overlay in the review_overlay colours) and data: silhouette IoU, signed boundary offsets in mm (positive is the character past the drawing) per band between the registered height lines and as the largest hotspots with the parts under them, mean colour per part, and where the sheet's own views disagree. When a view of `registration.json` gives `part_masks` (sheet part name to a mask PNG, white or opaque where the part is) or `part_labels` (`{file, legend: {part: [r,g,b]}, tolerance}`, a flat-colour image; the drawing itself when `file` is left out), each part is also reviewed on its own: per view its IoU, areas, the farthest it sticks out and falls short in mm with height above the sole and lateral position, and mean colour against the drawing, and across views `parts.ranked`, worst first. Sheet parts map to character parts by glob patterns, from `body.part_map` or the `part_map` argument (default: the part path of that name and what lies under it); `part="hair"` draws only that part in the overlay tile. The background threshold, mask level, colour tolerance and the cameras are in `assets/turnaround.json`.

```python
guide = {
    "profile": "female",
    "measures": {"iris": {"extent": {"part": "eye.iris", "region": "eye.L.iris", "axis": [1, 0, 0]}}},
    "bands": {"extra.iris": {"unit": "m", "best": [0.009, 0.011], "source": "synthetic example"}},
}
report = kata.range_guide(base, guide)
print(report["items"]["extra.iris"], report["outside"], report["unknown"], report["unrated"])
```

Use `profile` for body proportions, `style` for a head distribution, `rig` for a custom face rig and `measures` for extra deform measures. Band IDs start with `body.`, `head.`, `face.`, `deform.` or `extra.`. A band can record a P10, P50, P90 triple in `sample` and its count in `n`. Keep the artistic choice in `best` with a `source`. Position runs from 0 to 1 and continues past the endpoints. Signed `drift` is zero inside. Missing evidence is `unknown`, missing guidance is `unrated`. A single nose tip locates the nose but has no measurable extent. Use `head.nose_projection` and `deform.nose.reach`. Review these intervals in neutral, separately from expression travel.

## Review, compare and explain

Start with `plan={}` for a front view or choose a set of cameras. Keep the returned plan through revisions. It stores the exact cameras, registration per role, regions and sampling choices. The receipt also records input fingerprints and the selected part paths. The reference and optional baseline are read-only. Calls without the new options still produce the original relief and feature review.

```python
parts = ["hair", "reference.hair"]
png, study = kata.review(
    draft,
    target,
    baseline=previous,
    plan={
        "views": "sphere",
        "size": [320, 320],
        "parts": parts,
        "layers": {"hair": parts},
        "regions": {"hair": {"select": parts}},
    },
    panels=["clay", "zebra", "overlay"],
)
plan = study["plan"]
gap = kata.compare(draft, target, baseline=previous, plan=plan)
print(gap["surface"]["hair"]["delta"])
worst = gap["worst"]["candidate"]["hair"]["overlap_p95_mm"]
view = worst["view"]
sheet, layout = kata.review(
    draft,
    target,
    baseline=previous,
    plan=plan,
    rows=[view],
    panels=["color", "ids", "curvature", "depth_delta", "error"],
)
frame = kata.review_frame(draft, view, plan=plan)
pixel = kata.explain(frame, [worst["pixel"]])["hits"][0]["visible"]
pair = gap["surface"]["hair"]["candidate"]["from_reference"]["worst"]
hit = kata.explain(frame, sample=pair["fit"], delta=(0, -1))["sample"]
print(hit["review_regions"], hit["path"], hit["face_id"], hit["steps"])
if "hair_edit" in hit:
    edit = kata.hair_edit(draft, **hit["hair_edit"])
    after, changes = kata.preview(frame, edit)
    print(hit["hair_response"], changes["inside"])
```

- `views` takes cameras, `[yaw, pitch]` pairs in degrees, `{"steps": 24, "pitches": [0, 30, -30, 90, -90]}` or the `review_head` sphere with both poles. `compare` visits every view. Sheets render only the requested zero-based `rows`, initially the first. Read `columns` for each panel and role. Clay, color, normal, ids, zebra and curvature show each input. Curvature visualizes screen-space normal divergence. Overlay, signed depth and nearest reference surface error show each comparison. `scale_mm` sets the depth and error color range.
- `registration` defaults to identity. Use `"head"` for upright heads facing +Z with a measurable anatomy scale, or give each role a uniform scale and translation, e.g. `{"candidate": {"scale": 1.1, "offset": [0, 0.03, 0]}}`. The transform applies to evaluated positions in meters. For a close-up give cameras from `kata.frame`. `[yaw, pitch]` frames the selected reference, and `warnings` in the report says when another input reaches outside a view. Use `"framing": "union"` to frame them all. Freeze by saving the resolved plan as JSON.
- `parts` isolates a union of part patterns across roles. A region's `select` matches parts or mesh regions. Optional `bounds: [min, max]` in registered meters limits pixels and source samples. The nearest point can lie outside the box on the selected destination surface. `samples` sets the area sampling budget per region and side, including hidden surfaces. Use `{"view": 0}` to sample the visible pixels of one view instead. Read counts and both directions separately. The reported tolerance comes from the subdivision fitter's feature classification of the region name or an explicit `tolerance_mm`.
- Each view reports silhouette IoU, missing and extra pixels, absolute depth differences on all overlapping pixels and signed differences on matched layers. Positive signed depth puts the fit closer. `layers` groups part paths as in `review_depth`. Facing and jump limits appear in `pairing`. Missing observations are unknown. Deltas subtract the baseline. Worst views rank each metric separately. For depth the pixel marks the largest absolute error in that view. A missing pixel belongs to the reference. Use its character and `role="reference"` in `review_frame`.
- `explain(sample=...)` follows the triangle anchor even under occlusion. It checks the polygon and ordered point IDs. Recompare after a topology change. `point` is registered and `bind_point` stays in model space. Inspect `steps` for replayability, sculpt weights and edited points. Use `recipe` and `revise` on a live step. Baked geometry can lack a source control.
- To review an editable cage, put `"subdivision": {"candidate": {"head.face": 2}}` in the plan. Specify exact part paths and positive levels separately for each role. Omitted parts use their current mesh. Pass the live character to `review_frame` and `preview`. The same sampling applies to the camera, area comparison, pixels and preview. The receipt distinguishes input and evaluated fingerprints.
- On a subdivided hit, `hit["cage"]` contains the parent polygon, face ID and descending control weights, including shared points at UV seams. The top-level IDs and triangle still refer to the evaluated view. Use `kata.address(character, path, anchor, level=2)` for a triangle on that view. Recompare after changing level. Apply edits to the cage.
- `hit["parameters"]` gives step names and JSON pointers into their parameters for ring fractions, supported loft poles and local head dimensions. `d_bind_m` estimates XYZ meters per parameter unit at the fixed anchor by replaying nearby values. Inspect `probes` for actual displacements and violations. `safe_range` bounds the locally tested moves that retain IDs and triangle orientation, preserve stored constraints and leave no orphans. It is null if both probes fail. Only the sampled endpoints are checked. Verify intermediate values, collisions and reference errors separately.

The CLI accepts the same JSON inline or by filename. Use `kata review run draft.glb sheet.png --reference=target.glb --baseline=previous.glb --plan=plan.json`, save the returned `plan` as `fixed.json`, then run `kata review compare draft.glb target.glb --baseline=previous.glb --plan=fixed.json`. Inspect an address with `kata review frame draft.glb frame.png --plan=fixed.json --view=0 --sample=fit.json`.

## From pixels to edits

Use the same `Render` you looked at. Even a color-only crop retains its surface IDs, posed triangles and character. Coordinates start at the top left of that crop. Pick a rectangle in the image, inspect the groups, then choose the one to edit.

```python
image = kata.render(ch, size=(800, 800), channels=["color"])
box = (x, y, width, height)
q = kata.explain(image, [(x, y)], rect=box, behind=4, delta=(0, -6))
for i, group in enumerate(q["groups"]):
    print(i, group["path"], group["regions"], group["pixels"], group["sample"]["handles"])
for hidden in q["occluded"]:
    print(hidden["path"], hidden["regions"], hidden["blocked_by"])

group = q["groups"][i_to_edit]
hit = group["sample"]
if "hair_edit" in hit:
    edit = kata.hair_edit(ch, **hit["hair_edit"])
else:
    args = group["sculpt"]
    args["selection"]["extent"] = 0.005  # feather 5 mm beyond the selected triangles
    edit = kata.sculpt(ch, name="lift", **args)
after, changes = kata.preview(image, edit, rect=box)
print(changes["inside"]["transitions"], changes["outside"]["bbox"])
print(kata.explain(after, [(x, y)])["hits"])
```

- `hits` follows explicit pixels in order. Each has a `visible` sample (null on background) and up to `behind` deeper intersections, nearest first. The ID pass decides visibility. Deeper hits use two-sided geometry of the parts drawn, including back surfaces. Transparency, outlines, shadows and postprocessing can change what you see in color. Check the PNGs.
- `groups` counts unique pixels by part and set of regions, largest first. `occluded` counts each deeper group once per ray and names the front blockers. Use `behind=0` to skip ray tests. Points are unioned with the rectangle intersected with an optional nonzero `mask` of shape `(height, width)` of the entire window. Omitting all selectors uses that window. Fractions include background in the denominator.
- Each sample gives a triangle anchor, posed and bind points in meters, UV, material, landmarks, attachments and the `recipe` ops from the last step inward. Both visible and hidden samples give the zero-based `polygon` index and the same stable `face_id` and `point_ids` as `pick`. `handles` depends on recorded provenance. A hair layout gives the lock, outer or inner wall, thickness, tip span, rail, index and continuous coordinates. The group gives the covered `control_span`. A draped garment gives panel UV, folds, pins, seams and a `local` selector for `garment_edit`. Generated sheets give grid coordinates. Built eye layers give the design group and shared controls. A baked mesh may have only edit layers or no recipe at all.
- `delta` in pixels (right, down) requests a bind-space grab and, for live hair, a proposed nearest control edit. A point's `hit["sculpt"]` moves **one face** and can create a spike. Use the group's faces, `{"region": name}` for one region, or `{}` for the whole part, including both sides of paired eye layers. For example, use `args = hit["sculpt"] | {"selection": {}}` for a rigid translation of a layer.
- `hit["deform"]` lists nonzero local responses to available standard controls. Try `kata.deform(ch, controls=probe["controls"])` for a chosen row. The responses estimate the displacement before rigid constraints, fold protection and rig updates. Always preview the actual edit.
- `preview` keeps the camera, pose, lighting, shading and crop. It counts changed RGBA pixels, depth changes above 1 µm and changes in part or region names, inside and outside the requested area within the window. Each `bbox` encloses any change as `[x,y,width,height]`, or is null. Repeat with another render for another view.

The CLI includes `explain` for the original image when given `--behind`, `--mask` (a JSON boolean matrix) or `--delta`. With just `--pixels` or `--rect` it returns the lighter `pick` result. Add `--compare` to write the candidate PNG through the same camera and include `preview` counts.

```sh
kata view render in.glb after.png --size='[800,800]' \
  --pixels='[[392,182]]' --rect='[370,166,44,32]' --behind=4 --delta='[0,-6]' --compare=out.glb
```

## Recipes

Each part keeps the steps that made it in `part.recipe`: per step the op, the full parameters it ran with, the other parts it read and any arrays it keeps. Files saved before recipes load with their nested `source` as steps. `kata.recipe(character)` lists every part's steps and which parts read which; `kata.recipe(character, path)` gives one row per step and the parts that read it.

```python
rows = kata.recipe(edited, "head.face")["steps"]
row = next(row for row in rows if row["op"] == "sculpt@1")
row["params"]["layers"][0]["brush"]["grab"] = [0, 0.003, 0]
preview = kata.revise(edited, "head.face", row["step"], {"layers": row["params"]["layers"]}, dry_run=True)
impact = preview.receipt["impact"]
print(impact["would_rebuild"], impact["conflicts"], impact["invalidated"], impact["unknown_edits"])
exact = kata.revise(edited, **preview.receipt["next"]["args"])
action = exact.receipt["next"]
# A clean preview proposes applying the patch. Warnings point to recipe inspection.
result = getattr(kata, action["op"])(edited, **action["args"])
```

- `revise` applies a JSON merge patch to one step's parameters, then replays the part's later steps and every part that reads it, drivers first. All dry runs return the original character.
- `dry_run=True` plans the change without replay. Inspect `reads`, `changes` and `impact` for the rebuild order, kept and masked steps, and detectable conflicts such as missing inputs and inconsistent guide crossings. For curve grids and their linings, `invalidated` lists edited IDs absent at the proposed density. Check `unknown_edits` and `unchecked_freezes` where topology or a stored state is unavailable. The `recheck` list names constraints due for evaluation on the final part, including earlier steps. The plan leaves the geometry diff empty and `orphans` and `constraints` null.
- `dry_run={"stride": 4}` also samples every fourth station of affected curve-built patches, keeping open endpoints and at least three stations on closed axes. `impact.coarse["path:step"]` gives the proxy cage positions and triangles, stations and diagnostics, or an unavailable reason. These isolated patches skip downstream edits and shells. Fairing divides the weight by stride to the sixth power to account for wider spacing of third differences. It reports the proxy error with the budget unenforced.
- To measure the actual diff, constraints, edit transport and orphans before applying, use `dry_run="exact"`. This performs the full replay previously selected by `True`.
- Moving points of data a step made, through `Part.replace` or `with_part`, records an edit layer: offsets by stable point ID in each point's local frame. On replay a point that remains takes its offset in its new frame, one that is gone carries it to its polygon if that remains, and otherwise the entry stays in the layer as an orphan, listed in `replay.notes` and counted in `orphans`. Restoring the upstream brings it back.
- Garment and hair points carry the panel or lock name, outer or inner wall and normalized material coordinates. Hair records the rail segment and fraction within it. Changing a texture island has no effect on these IDs. Check `impact.transfers` and `impact.invalidated` in a plan, then `replay.notes["path:edit#1"]["transfer"]` and `orphans` in an exact preview or applied edit. For outlines and seams redistributed by arc length, use an exact preview when the plan lists `unknown_edits`.
- On regular panels, new samples within an edited edge or quad interpolate the surviving corners' displacements on the same panel and wall. The whole edge or quad must be edited. Isolated point edits stay discrete. Check `replay.notes[step]["interpolation"]` for the method and count. If older edits lack source resolution or named stations, follow `transfer.recovery`. Rebuild the original part and reapply the flagged stroke. Each orphan records its old ID, position (`at`) and displacement (`world`) in meters.
- Local attributes, regions, landmarks, UVs and morphs replay as a `fields` step on matching topology. A changed topology skips those assignments and retains them for restoration. Check `replay.notes[step].blocked` before reapplying them to a different sampling. Material and layer stay on the part across geometric revisions. Saved planar paint projects again on the rebuilt surface.
- Other replacements record an `agent` step that keeps the supplied geometry. A warning marks a kept but not replayable step even after unfreezing. To let upstream changes through, restore the recipe before that step and reapply the intended edits.
- `freeze=True` keeps a step's current output whatever its inputs do, `{"ids": [...]}` or `{"region": name}` keeps only those points and reports the jump at their border, and `False` reruns a replayable step. `replay.masked` lists the earlier steps a frozen or unreplayable output hides.
- A single-part `deform@2` replays its field, control set and vertex displacements. Displacements require the original topology and ordering. For a changed sampling, remove the old arrays with `{"displacements": None}` and supply new rows to `kata.deform`. A deform that changes multiple parts or the skeleton keeps its output. To recompute it, call `kata.deform(original, **receipt["next"]["args"])` on the pre-deform character. Legacy records that kept only row counts need the original arrays.
- `param_generate`, `param_fit` and `param_tune` need the external template. Match `kata.param_spec(template)["template"]` to the fingerprint in the step. Pass the file explicitly to `kata.param_tune(character, template, params)` to change the controls. The residual D travels with the mesh. There is no separate D step.
- Check `replayable`, `kept` and `blocked` in each recipe row. When a step cannot run again, a saved output can mask upstream changes. Inspect the named conflict in a plan and the recovery instructions in the receipt. Native saves preserve recipes and kept outputs. Export drops them.

## Local sculpting

Start with an annotated head. Check `base.part("head.face").landmarks` for `mouth.lower` or its numbered samples, or replace the lip selection with a screen patch. Choose a chin pixel `(x, y)` from the top left of its image, including in a cropped view. With a posed render, `point` and `normal` describe the visible surface in that pose. The triangle and barycentric weights in `anchor` locate the same spot at rest. A background pixel returns `None`.

```python
image = kata.render(base, size=(1024, 1024))
hit = kata.pick(image, [(x, y)])["hits"][0]
assert hit and hit["path"] == "head.face"  # check for occluding parts
path = hit["path"]
lip = {"at": {"landmark": [path, "mouth.lower"]}, "extent": 0.015, "shape": [2, 1, 1]}
held = kata.sculpt(base, path, "lips", "pin", lip)
spot = {"anchor": hit["anchor"], "extent": 0.03, "falloff": [0.1, 1]}
weights = kata.soft_select(held, path, spot)  # includes earlier pins
tucked = kata.sculpt(held, path, "tuck", {"grab": [0, 0.002, -0.001]}, spot)
edited = kata.sculpt(tucked, path, "blend", {"smooth": {"strength": 0.25, "iterations": 2}}, spot)
print(kata.sculpt_layers(edited, path), edited.receipt["folds"])
softer = kata.sculpt(edited, path, "tuck", scale=0.5)
comparison, report = kata.review_depth(softer, base, camera=[0, 0])
softer.save("detail.glb")
```

- To flatten a bump, pass `{"flatten": {}}` with `{"region": name, "extent": feather_m}`. For a screen patch use `faces = kata.pick(image, rect=(left, top, width, height))["faces"][path]` then `{"faces": faces, "extent": feather_m}`. Each visible triangle contributes all three vertices. A list of pixels can describe an arbitrary shape. Try `{"inflate": distance_m}` to push along surface normals.
- For a point, use a picked anchor or any `deform` point under `at`. Reach defaults to geodesic distance. Use `geodesic=False` in the selection for straight-line distance, or `mirror=True` to reflect across X=0. Grab vectors use model axes in meters. A pin protects against later brushes on this part.
- A name addresses one layer in stack order. Use `enabled=False` to mute it, `scale=1` for full strength, or `remove=True` to drop it. Passing a new selection resamples the visible shape. Otherwise weights stay with their original vertex indices through `param_fit`, `param_tune`, `deform` and native GLB reload. Keep the topology and vertex order. Smooth, inflate and flatten use the current geometry at their place in the stack.
- Inspect `moved`, `folds` and `unclosed` in the receipt. Sculpt reports folds at the requested strength. Use `kata view render --pixels` or `--rect` and `kata sculpt select`, `edit` and `layers` from the CLI.

## Deform

`kata.deform` edits the assembled character in its rest pose. Use `kata.deform_controls()` to inspect the knee, thigh, shin, shoulder, waist and hip controls and the face controls. Both deformation and preview resolve Kata joint names through the character's mapping, then by literal joint name. VRM import supplies this mapping. For another rig, use `kata.annotate` or `character.with_mapping`. Passing `mapping=` overrides the mapping for one call.

```python
controls = {"knee_height": -0.02}
points = base.part("body.skin").positions
preview = kata.deform_displace(base, points, controls=controls, path="body.skin")
lowered, receipt = kata.deform(base, controls=controls)
print(receipt["measures"]["thigh.L"], receipt["undeclared_measures"], receipt["unclosed"])
print(receipt["folds"], receipt["joint_skin_mismatch"])
```

- A field term moves, scales or turns points about a pivot. Anchor it at a point, joint, landmark, region or a weighted mix of them (`{"mix": [[POINT, 2], [POINT, -1]]}` extrapolates). Its reach on each axis is `extent * shape` in meters. Supply a right-handed orthonormal frame and `0 <= falloff[0] < falloff[1]`. Terms in a group blend by weight with a smooth envelope. Groups add. `mirror` reflects the term across the midplane.
- `geodesic: ["body.skin"]` weights the ellipsoidal radius by the ratio of surface to straight distance. Paths run across triangle edges and midpoint chords, starting at all vertices of the `seeds` region or the anchor region, else at the nearest referenced vertex. This approximation can still favor mesh directions. Exact position duplicates share a seam, including coincident sheets. Unreachable islands receive zero influence. `unreachable` reports the fraction of referenced rows per part and geodesic term.
- Morph endpoints sample the field at the target position, with geodesic weights interpolated on the closest rest triangle. Authored normals rotate with the local surface. Check intermediate or combined expressions separately. A nonlinear field can move the middle of a blend differently from the interpolated endpoints. `unclosed` reports vertex-to-triangle contacts opened by more than the control set's `gap`. A measure declared in `changes` covers itself and the measures under it (`eye.L` covers `eye.L.width`).
- Each joint follows nearby skin of the field's parts, weighted by joint influence and distance from its pivot; a field's or the controls' `joints` limit which may move. `joint_skin_mismatch` reports discrepancies above `tolerance` in meters, including locked joints. Inverse binds use the original world-times-bind matrices stored in native GLB extras. Rigid attachments sharing a joint fit one proper similarity to distinct referenced positions. Supply `rigid` to override those groups or `rigid: []` to disable them.
- `displacements={"body.skin": array}` adds per-vertex offsets after the field. `transport="surface"` interpolates the displacement at the closest rest point for each morph target. `"vertex"` keeps the original vertex's displacement. The receipt identifies joints, attachments and morphs affected by this choice.

`deform` samples the Jacobian at triangle centroids and check triangle orientation and collapse in rest and each morph target. For displacement arrays the sampled determinant uses the signed area ratio with a constant normal extension. The `folds` policy in each control set specifies the difference step, backtracking factor, retry count, minimum area ratio and `squashed`. A morph target triangle the target squashes to at most `squashed` of its rest area, like an eye white under a closed lid, is left out. A nonpositive determinant, inversion or collapse retries the edit from the original character at reduced magnitude. `folds.requested` records a rejected first trial. `folds.applied` gives the final minimum, its location, and triangle counts. A factor of zero means no trial passed. Sampling can miss folds between centroids. Use `check` for crossings.

### Attached garments and hair

The field carries included parts. For an explicit refit, edit the body alone, then call `kata.follow(lowered, "legging.L", was=base)`. It adds the change in anchor placement, preserving later edits and keeping unchanged faces bitwise local. Offsets rotate with the attachment face and retain their length under stretch. `kata.clearance` uses the winding of an open region to choose the outward direction. Transfer skin weights after refitting and compare `kata.check(refit, baseline=original)` (the earlier character is a valid baseline; no `top=0` needed).

```sh
# field.json contains {"parts":["body.skin"]}. controls.json contains {"knee_height":-0.02}.
kata deform run base.glb - --field=field.json --controls=controls.json |
  kata surface follow - followed.glb --path=legging.L --was=base.glb
```

The [local VRoid gate](tests/data/deform-gate.json) reports increases between skin primitives of the same mesh above 75° knee flexion. Other pairs involving a moved part, including touches, must stay within `before + max(8, 0.10 * before)` per pose and kind. Intersection and touch counts are pairs of triangles. The absolute allowance covers a small patch at low counts, while the relative allowance scales with existing overlap.

## Anatomy

`kata.anatomy(character)` measures the unskinned `head.face` surface after annotation. If that exact part is absent, it reads its descendants. Use `parts=[...]` to select specific surfaces. Use it to check an import and review the overlay before keeping the surface anchors. E is the vertical distance in the head frame from the chin bottom to the line through both eye openings. The report gives the world origin and left, up and forward axes, plus each anchor's part, triangle, barycentric coordinates, world position and coordinates in E.

- Start with an upright head facing +Z. For a head facing −Z use `hints={"turn": True}`. Supply a known pitch about +X in degrees with `hints={"pitch": 10}`. The eye line sets the lateral axis. Eye corners, chin and nose check the orientation. These checks cannot distinguish every small tilt from differences in face shape.
- The character’s mapping supplies weighted morphs for each part. Eye checks use `eye.blink` and the per-eye blink and wink controls. Mouth checks use `mouth.aa`, `mouth.oh` and `mouth.open`. On imports without expression bindings, the extractor can check raw morphs.
- Detection uses closed rims mirrored about the selected surface centre. The largest pair with independent closing evidence wins. Separate winks work. `scale.eye_confidence` describes the pair, while `scale.confidence` also accounts for the chin. A geometric chin limits confidence in E.
- To annotate a closed face, use `hints={"eyes": {"L": "eye.L", "R": "eye.R"}, "mouth": "mouth", "chin": "chin.bottom"}`. Each outline can be a list of landmark names in traversal order or a prefix for sorted, zero-padded names. For separate `.upper.*` and `.lower.*` rows, start both at the same corner. The optional `blink` and `open` hints select a Kata expression or a source morph.
- Missing evidence gives `{"unknown": reason}`. Horizontal widths need depth cuts on both sides. The rules, windows and pooled bands from 57 characters are in `kata.default_standard()["anatomy"]`, also available as `kata.anatomy_standard()`. The bands describe the sample. They do not determine confidence.
- `kata.anatomy_overlay(character, report)` draws closed openings and the midline profile. Inspect the front contours from the front and each cheek silhouette from its matching 45° view. The default sheet includes both angles.

```sh
kata anatomy extract head.glb --parts='["head.face"]' > report.json
jq '.metrics["head.cheek_bow"]' report.json
kata anatomy overlay head.glb overlay.png --report=report.json
```

License: GPL-3.0-or-later.
