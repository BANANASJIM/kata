# Kata

Agent-native, headless toolkit for 3D anime-style humanoid characters: modeling, rig and skin, no animation.
A Rust kernel with a Python API and a Unix CLI over the same ops (`kata.spec()` and `kata spec` list them).
A character is a value: edits return new values, `kata.diff` reports what changed, and GLB with Kata extras round-trips bit for bit.
Materials (glTF PBR and MToon 1.0) and images are data in the character; `kata.export(character, "vrm1", meta=meta)` and `kata model export` write VRM 1.0 and return what the file lost.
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

## The Kata standard

Kata describes every character in its own vocabulary, `kata.default_standard()` (`assets/standard.json`, versioned): joint names like `pelvis`, `upper_arm.L` and `finger.L.index.01` with secondary namespaces (`face.*`, `spring.hair.*`, `spring.cloth.*`, `twist.*`, `corrective.*`, `extra.*`), part roles with semantic paths (`body.skin`, `head.face`, `eye.L.iris`, `hair.front`, `cloth.skirt`, `accessory.neck`...), regions and landmarks per part type, expression controls (`eye.blink.L`, `mouth.aa`...) and compounds (`happy`...), the A-pose rest (arms 40 degrees down, legs 3 degrees out), and the geometry bands `conform` judges against.
Source formats are edge data, one map per source in `assets/sources/` (`kata.sources()`): VRM 0.x and 1.0, VRoid, MMD/PMX, Mixamo and a generic map.

The character carries its mapping, `{bones: {Kata joint: joint}, expressions: {Kata expression: binds}}`; `pose`, `check`, `render` and `export` use it when given none.
Loading a VRM fills it from the file's humanoid and expressions and converts VRM 0.x MToon to MToon 1.0.
`kata.annotate` fills the rest and normalizes: it maps joints by the source's names, names each part by role (name tokens, checked against which joints its vertices follow), adds regions and landmarks, finds and composes expressions, turns a character that faces -Z, and bakes the A-pose.
Its report gives every joint, part, landmark and expression a status (authored, inferred, composed or missing) with confidence and evidence; `parts[].from` is the source path.

```python
normalized, report = kata.annotate(kata.load("avatar.vrm")[0])
print(report["summary"]["parts"], report["facing"]["turned"])
face = normalized.part("head.face").landmarks["eye.L.inner"]
```

`kata model annotate in.vrm out.glb` prints the report; `kata check standard` and `kata model sources` print the data.

## Hair and garment strips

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
print(dressed.part("dress.skirt").source["op"])
```

- Width, thickness, twist and clearance accept a number or one value per point. Lengths are meters and angles are degrees. Each card starts across +X projected onto the guide's normal plane. Set `across` to choose another direction. Nonzero thickness sweeps an ellipse with `sides` segments. See the group defaults in `kata.spec()` or `kata hair cards --help`.
- The first guide in each chain places the joints at equal arc intervals. The example creates `hair.locks.tail.root` and `hair.locks.tail.bend`. Both listed guides share the chain, and `fringe` follows the head. Give a chain one guide for independent control. Omit head and chains for unskinned cards.
- Loft rows have matching columns. U runs across a row and V runs down the rows. Ends stay open. The seam repeats at U=1 unless you pass `open=True`. Set `region` to restrict fitting and skin transfer to named faces of the body. Larger layer numbers denote outer layers.
- Clearance moves close vertices away from the nearest surface and preserves loose spans. Closed, outward-wound bodies supply a sign. On open regions, place the rows on the desired side. At contact the row direction crossed with the column direction gives the offset direction. Check the result for face crossings and deformation in poses.
- The generated part's `source` holds the operation and resolved parameters, including defaults. Reuse `part.source["params"]["shell"]` to change a loft. New arrays and edits to generated data get `{"op": "agent", "params": {}}`. You can also supply your own source.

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

- `kata.closest_points(ch, "body", points)` and `kata.closest_points(positions, faces, points)` return NumPy columns keyed by `face`, `barycentric`, `point`, `distance` and `signed_distance`. A closed outward-wound surface gives negative distances inside, including across duplicated seam vertices. Unknown signs use NaN in Python and null in JSON.
- `kata.transfer_weights(ch, "body", points)` and `kata.blend_weights(joints, weights)` return NumPy columns keyed by `joints`, `weights` and `dropped`. Repeated joints sum before ranking. The strongest four are normalized. The discarded mass is recorded per vertex, with a loss of 1 for a row left unweighted. Garments store this column in `attributes["_DROPPED_WEIGHT"]`.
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
kata model pose in.glb - --pose=look.json | kata face edit - - --edits=edits.json | kata check run -
```

`kata.verify(old, new, expect, check=None)` (`kata model verify OLD NEW --expect=FILE [--check=REPORT]`) checks what a script did against what the agent wrote down: `may_change` and `must_change` are globs over diff field paths (`*` matches any run of characters), `problems.max` bounds the problem count of a check report you pass in. It returns `met`, `surprises`, `missing` and the problem count; the CLI exits 4 when not met.

## Geometry standard

`kata.conform(character, "female", mapping=None)` (`kata check conform FILE --profile=female [--mapping=FILE]`) measures a character against the geometry standard in `assets/standard.json` (`kata.default_standard()`, `kata check standard`). Each item reports `value`, `band`, `target`, `status` (`pass`, `fail` or `unknown`), the joints, parts and landmarks it used as `evidence`, and a model-space `location`. An item whose joint, part or landmark is missing is `unknown` and names what is missing in `missing`. The CLI exits 3 unless every item passes.

- Standard joints such as `upper_arm.L` resolve through the mapping by standard name, then by joint name. Joints named or mapped as `spring.*` own no vertices, so physics chains stay out of widths and the crown.
- Standard parts resolve by semantic path (`eye.L.sclera`, `head.face`) or region (`face`, `mouth_interior`). While any part sits outside the standard paths, a part kind nobody carries is `unknown` (unlabelled or absent), not `fail`.
- Proportions are relative to the head height H, from the chin to the crown. The crown is the top of the hair owned by `head`. A head without hair uses the scalp top and the standard's skull fraction; a face alone gives no crown.
- The `eye.L.upper.*`/`eye.L.lower.*` and `mouth.upper.*`/`mouth.lower.*` landmarks locate the opening; its size and rings come from the face mesh's boundary loop through all of them.

## Face

The base head carries its face vocabulary as data: landmarks, and correspondences such as `eye.L.upper.00`…`12` from the inner to the outer corner. `kata.face_controls()` (`kata face controls`) is the bundled face rig built on those names: features, controls with unit, typical range, falloff and the measures each one moves, the expressions to read back and which of them must close. Pass your own rig to any face call to tune it or to use other names.

```python
import kata

base, _ = kata.load("base.glb")
before = kata.face_measure(base)["expressions"]["neutral"]["spans"]["eye_gap"]
edited, receipt = kata.face_edit(base, {"eye_spacing": 0.002, "eye_tilt": 4, "mouth_width": 0.1})
print(receipt["surprises"], receipt["hints"])  # [] []: only declared measures moved, all values typical
after = kata.face_measure(edited)
print(after["unclosed"])  # []: blink, winks and the smile still close
print(round(after["expressions"]["neutral"]["spans"]["eye_gap"] - before, 4))  # 0.004 on the anime base
png, sheet = kata.face_sheet(base, [{}, {"eye_size": 0.1}], views=["front"])
```

- An edit moves, scales or turns each feature in its own frame: lateral from the first to the last point of its first mark (inner to outer corner for eyes, a line that runs back around the head), up, and forward. Everything within `falloff[0]` feature extents follows exactly; the motion fades smoothly to nothing at `falloff[1]`, and nothing beyond moves, bit for bit. Where one control's features overlap, such as both eyes at the bridge of the nose, their motions are averaged by weight and fade with the strongest falloff, so the bridge moves no more than the eyes. `kata.face_displace(base, edits, points)` tells where points would go before you edit.
- Morph targets go through the same displacement as the rest shape, so points that met in an expression still meet: lids still close, lips still touch. Eyeballs (the rig's `rigid` groups) do not bend: each moves by one similarity fitted to the field, and its eye joint moves with it, so gaze turns stay clean. The receipt's `unclosed` lists closures an edit left open.
- `face_measure` reports, per expression, each feature's corners (`start`, `end`), `width`, `height`, `tilt` and `opening` (the blink gap when closed), spans such as `eye_gap`, and widths such as `jaw_width` (a region's extent across a feature's band), in meters. `unclosed` lists closures whose opening is above the rig's `gap`.
- `face_sheet` draws one row per expression and one column per edit and view, all through one fixed camera, and returns every mark in cell pixels with depth and visibility, the visible fraction of each iris and the cell's measures. `face_compare(base, {"eye.L.upper.00": [x, y], ...}, image=reference_png)` fits scale and shift (no rotation) from your reference points onto the rendered landmarks and reports each landmark's offset in pixels and meters, with a side-by-side PNG.

```sh
kata face edit base.glb edited.glb --edits=edits.json
kata face measure edited.glb | jq .unclosed
kata face sheet base.glb sheet.png --edits=variants.json --views='["front","three_quarter"]'
kata face compare base.glb --reference=marks.json --image=reference.png --png=compare.png
```

## Deform

`kata.deform` reshapes the rest shape of any assembled character with the same mechanism as the face: a field of terms, each anchored at a joint, landmark, region or point, shaped in a frame (world, a joint's, or `along` a bone from one point to another), moving, scaling or turning, fading between two falloffs. Morph targets, rigid groups, joints and inverse binds follow. `controls` adds curated terms from `kata.deform_controls()` (knee height, thigh and shin length, shoulder, waist and hip width), written with humanoid bone names; pass `mapping={"bones": ...}` to use them on any rig.

```python
lowered, receipt = kata.deform(base, controls={"knee_height": -0.02}, mapping=mapping)
print(receipt["measures"]["thigh.L"], receipt["surprises"], receipt["unclosed"])
moved = kata.deform_displace(base, points, controls={"knee_height": -0.02}, mapping=mapping)
```

- `geodesic: ["body"]` on a term measures distance along that part's surface, so an edit to one finger does not reach the next. `mirror` adds the term's reflection across the midplane.
- `displacements={"body": array}` applies your own per-vertex moves; `transport` says how morph targets follow (`surface`: by the closest rest-surface point, so a blink that lands on the lower lid stays on it; `vertex`: each target keeps its vertex's move). The receipt lists what it did not carry: joints, attached parts, morphs.
- Garments, and hair cards given a `surface`, record per-vertex attachments. Small edits carry them by the field. For large edits, leave them out of `parts`, then `kata.follow`, `kata.clearance` and `kata.transfer_weights`, and `kata.check(..., baseline=before)`.

```sh
kata deform run base.glb out.glb --controls=controls.json --mapping=mapping.json
kata surface follow out.glb followed.glb --path=legging.L
```

License: GPL-3.0-or-later.
