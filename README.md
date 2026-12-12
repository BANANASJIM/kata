# Kata

Agent-native, headless toolkit for 3D anime-style humanoid characters: modeling, rig and skin, no animation.
A Rust kernel with a Python API and a Unix CLI over the same ops (`kata.spec()` and `kata spec` list them).
A character is a value: edits return new values, `kata.diff` reports what changed, and GLB with Kata extras round-trips bit for bit.
Materials (glTF PBR and MToon 1.0) and images are data in the character; `kata.export(character, "vrm1", mapping, meta)` and `kata model export` write VRM 1.0 and return what the file lost.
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

License: GPL-3.0-or-later.
