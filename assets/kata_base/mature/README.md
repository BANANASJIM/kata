# Use a source mesh as a base

Start with one intact character. The original neck, eyes, finger weights, sleeves and shoes already fit together. Swapping a whole outfit works best when the source includes skin underneath. Some models stop at a cuff or boot, and some paint socks onto the skin texture. Check the exposed surfaces before removing parts.

## VRM recipe

Run `pixi run develop` in the checkout. Run the example with `PYTHONPATH=assets pixi run python` and `KATA_ANIME_REFS` pointing to a local reference folder. The example uses a VRoid beta sample.

```python
import json
import os
from pathlib import Path

import kata
from kata_base.mature.vrm import load_vrm

refs = Path(os.environ["KATA_ANIME_REFS"])
out = refs.parent / "mature"
out.mkdir(exist_ok=True)
base, report = load_vrm(refs / "vroid" / "Sendagaya_Shino.vrm")
ch = base.character
ch.save(out / "shino-base.glb")
(out / "shino-base.mapping.json").write_text(json.dumps(base.mapping, indent=2))
face = next(p for p in base.parts("face") if "nose.tip" in ch.part(p).landmarks)
print(face, ch.part(face).source, base.parts("clothing"))
preview = kata.render(ch, "front", pose={"name": "wink", "expressions": {"blinkLeft": 1}}, mapping=base.mapping)
(out / "shino-wink.png").write_bytes(preview.png("color"))
```

`load_vrm` reads the original humanoid and preset morph binds alongside `kata.load`. It restores VRM 0.x MToon shade color and tooniness when the shade and base textures are shared. The returned report is the original loader report. Check it for dropped data such as physics, constraints and other material effects. Export metadata and usage permissions must come from the source.

## Other skinned models

```python
from kata_base.mature import Base, adapt

raw, report = kata.load("character.glb")
base = adapt(raw, rest="T")
baseline = kata.check(base.character, mapping=base.mapping)
```

Use the same `adapt` call on a character from a PMX or FBX reader. Input should be in meters with Y up. The adapter turns a backward rig to face +Z using the left and right joints, aims the upper and lower arms, and calls `kata.bake_rest_pose` once. A is the default for editing. VRM export applies the export profile's T pose. Unskinned attachments do not follow bones. Unrigged meshes need a skeleton first.

- [rig.json](rig.json) holds the bone aliases, arm angles and expression names. MMD deform legs take precedence over control bones. Japanese width variants, namespace prefixes and numbered Sketchfab suffixes are recognized. Inspect `base.mapping` before posing. Missing targets stay absent and `kata.check` lists skipped poses.
- [parts.json](parts.json) holds ordered role rules and geometry limits. Use `base.parts(role)` for `body`, `face`, `eye`, `brow`, `lash`, `mouth`, `hair`, `clothing`, `accessory` and `unknown`. Each part's `source["params"]` records the role, confidence, evidence, rest pose and prior source. High confidence comes from a name or explicit override, medium from joints or eye bounds, low from ambiguous or unrecognized surfaces. One material can cover multiple features.
- Correct ambiguous inputs with `adapt(raw, roles={"Object_2": "hair"}, mapping={"bones": {"head": "HeadJoint"}})`. Overrides use original paths and joint names. Expression overrides take the same bind lists as `kata.export`. Keep the returned mapping with the GLB and reload the pair with `Base(kata.load(path)[0], mapping)`.
- Shared vertex buffers are compacted per primitive. Face order, seams, attributes, UVs, morphs and skinning stay aligned. Vertex numbers can change. Joint slots with zero weight are cleared. Existing region and landmark names take precedence.
- Use `ch.without_part(path)` on a copy returned by Kata to try removing a garment. Check any expression binds and relations that referred to the removed path. The adapter retains every triangle, including masked skin. Compare edits with `kata.check(edited, mapping=base.mapping, baseline=baseline)`. The checker includes intersecting cards, hidden surfaces, mouth interiors and self-intersections. No contact exemptions are added.

## Face tools

On a face with eye joints and three recognizable open boundaries, read `eye.L.upper.00`, `eye.L.lower.00` and their right-side equivalents from inner to outer corner. Mouth chains run from character right to left. The aa target disambiguates closed lips. The corners, nose and chin are face anchors. The upper face seam estimates the hairline under the bangs. Check these positions against the render. A closed face surface or split openings may provide no usable loops.

The bundled `assets/face.json` expects all marks on `body`, individual brow and iris paths, rigid eye parts attached to named eye joints, and its own expression names. Imported meshes often share one primitive between both eyes or brows. An editor for these heads needs the marked face path, per-side vertex selections inside shared parts, the mapped eye joints, and per-part expression binds. It must carry the lids, lashes, eyes, teeth, tongue and morph targets together and measure closure on the source chains. Use `kata.pose` or `kata.render` with the mapping for expression previews.
