# Character shading

`kata.render` defaults to `hybrid`. Start with a character facing +Z. The example uses a mapped head joint and parts named `head.face`, `hair.sheets` and `eye.L.iris`. Choose the matching paths from `c.parts()`. For a standalone head without a rig, use `{"base":"front","target":{"part":"head.face"}}` as the view.

```python
from pathlib import Path
import kata

ref, report = kata.load("character.glb")
c = kata.face_threshold(ref, "head.face")


def style(c, path, role, **values):
    part = c.part(path)
    mat = c.materials[part.material] if part.material else {}
    toon = mat.setdefault("toon", {})
    toon["class"] = role
    channels = toon.setdefault("channels", {})
    channels.update({name: {"value": value} for name, value in values.items()})
    name = path + ".look"
    return c.with_material(name, mat).with_part(path, part.replace(material=name))


c = style(c, "hair.sheets", "hair", hair_width=0.055)
c = style(c, "eye.L.iris", "eye", **{"eye.layer": "iris", "eye.parallax": "offset"})
alt = style(c, "eye.L.iris", "eye", **{"eye.parallax": "pom", "eye.caustic": 0.5})
views = [{"base": "front", "target": {"part": "eye.L.iris"}}, "closeup", "three_quarter"]
png, comparison = kata.shading_sheet(c, ref, views, variants={"depth": alt}, size=(512, 512))
Path("looks.png").write_bytes(png)
png, sweep = kata.light_sweep(c, "head.face", "closeup")
Path("sweep.png").write_bytes(png)
print([point["shadow"] for point in sweep["curve"]])
c.save("look.glb")
```

Each row of `shading_sheet` locks the camera to the reference. Columns contain reference, current, named variants in sorted order, and the absolute current/reference difference in sRGB. Supply posed characters or change the lighting in a view. `light_sweep` measures mean shadow weight on the named part's visible pixels. A fully hidden part gives `None`.

## Author and bind

The registry at `kata.default_standard()["materials"]` lists all names, choices, defaults and texture encodings. Set `toon.class` for a starting point, then override individual `toon.channels`. A class is explicit. Imported mesh names do not choose a style. Source images and samplers stay on the character.

- **Regions**. Bind a linear `class_id` texture with channel `scale=255` for byte IDs. The sampler uses nearest. Set `toon.ramp.rows["7"]` to a row with its own `stops` and `interpolation` (`linear`, `smooth` or `step`). Missing IDs use the top-level row. Each stop has `at`, a channel name in `color`, and an optional `cool` channel. Rig `cool` mixes the two. Use `base`, `shade`, `mid` for sampled colours and other named channels for constants or base tints. `shadow_bias` shifts the lookup.
- **Face**. The generator projects a separate chart into a free UV set (0 or 1), driven by the nose landmark or a relative height. Edit `kata.default_shading()["face"]` and pass it as `settings`. Rebuild after major shape changes. To paint both sides, bind `face.threshold` and `face.opposite`, choose `face.layout="full"` and store absolute yaw divided by 180 as linear texels. The default mirrors about `face.mirror`. Set softness to zero for a hard cut.
- **Outline**. Set `toon.outline` to `{"mode":"hull","unit":"screen_ratio","width":2/1080}` for two pixels at 1080p, or use `world_mm`. Set mode to `none` to disable. Smooth normals weld coincident vertices within each part. Bake them with `kata.outline_normals(c, path, widths={"tips":0.25})` for named regions. Attribute overrides are `_KATA_OUTLINE_NORMAL`, `_KATA_OUTLINE_WIDTH` and `_KATA_OUTLINE_Z`. Maps use `outline.width` and `outline.z_offset`.
- **Hair**. Class `hair` selects `specular="hair_band"`. Locks share a crown frame estimated from the hair parts. `_HAIR_FLOW` gives UV direction and `_HAIR_HIGHLIGHT` supplies the transverse direction in bind space. `hair_level`, `hair_width`, `hair_shift`, `hair_breakup` and `spec_mask` tune the band. Use `_KATA_SHADING_NORMAL` for art-directed shading normals independent of picking.
- **Eyes**. Bind ordinary meshes as `eye.layer` values `sclera`, `iris`, `highlight`, `lid_shadow`, `lashes` and `overlay`. Add independent highlight parts as needed. Use skin weights for bone motion and `kata.layer_bind` for driver anchors and expression morphs. An overlay needs explicit `eye.visible=true` in hybrid. Use geometry or a morph for visibility that must survive export. Use `alphaMode="BLEND"` for a translucent layer, with `eye.opacity`, `eye.blend` (alpha, multiply, add), `eye.lid_color` and `order.queue_offset`.
- **Iris**. Choose `eye.parallax` from none, offset and pom. Supply linear `iris_height` for relief and `iris_mask` to bound the effect. Bind `matcap` on the iris for a corneal reflection. Use `eye.screen` for an additive screen reflection. Match `stencil_bit` (0–7) on each character's eye and hair parts and tune `eye.see_through_hair` with `eye.visibility_mask`. The reveal fades towards profile.
- **Highlights**. A highlight mesh can use its own base texture, or bind RGBA `eye.highlight` directly on the iris. The texture accepts `extensions.KHR_texture_transform`. Set `eye.highlight_follow` to bone, light or half_vector. Use `eye.animation` (none, tremble, flash, sine) with `eye.amplitude`, `eye.frequency`, `eye.phase` and rig `time` in seconds. Give the eyes distinct phases or materials.

## Inspect and deliver

```python
bundle = kata.default_shading()
program = bundle["programs"]["hybrid"]
program["manifest"]["params"]["rim"]["default"] = False
custom = kata.load_shading(program["manifest"], program["source"])
frame = kata.render(c, "closeup", shading=custom)
print(frame.summary["coverage"], frame.summary["losses"])
threshold = kata.render(c, "closeup", shading="debug.face.threshold").channels["linear"]
display = {"exposure": -0.1, "bloom": {"threshold": 0.8, "sigma": 9, "strength": 0.2}}
still = kata.render(c, {"base": "closeup", "present": display}, channels=["present"])
Path("still.png").write_bytes(still.png("present"))
png, report = kata.export_preview(c, "gltf", "closeup")
Path("delivery.png").write_bytes(png)
print(report["manifest"], report["materials"], report["preview_to_readback_pixels"])
```

Use `debug.shadow`, `debug.row`, `debug.eye`, `debug.hair_band`, `debug.specular`, `debug.matcap`, `debug.rim`, `debug.outline` or `debug.<hybrid input semantic>`. Inspect numerical data in `linear`. Keep geometry checks on `id`, `normal` and `depth`. Use `channel="present"` in a comparison sheet for the final display transform.

All programs use `kata.shading/1`. See [the small agent program](rim.json) and [the hybrid manifest](../../assets/shading/hybrid.json). Single-pass programs supply a surface entry. Optional passes are hull (also defines `extrude(uv0, uv1)`), cornea and reveal. `displacedAlpha` tests the returned surface opacity for displaced cutouts. Raw float output supports one pass. Store custom manifests, WGSL and recipes beside the GLB.

`export_preview` shows native, target materials and actual reimport in the target rest pose, using Kata's renderer for all three. Choose `gltf` for metallic-roughness GLB or `vrm1` with humanoid mapping and metadata for MToon. Check the profile manifest for dropped effects and the two material diffs for field changes. A matching readback proves agreement with Kata's target preview. External renderers may shade the same file differently.
