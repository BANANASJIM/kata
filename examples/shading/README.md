# Character shading

`kata.render` defaults to `hybrid`. Start with a character facing +Z. The example uses a mapped head joint and parts named `head.face`, `hair.sheets` and `eye.L.iris`. Choose the matching paths from `c.parts()`. For a standalone head without a rig, look through `kata.frame(c, part="head.face")`.

```python
from pathlib import Path
import numpy as np
from kata import legacy as kata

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
face = kata.frame(c, bone="head", fov=30)
drawn = {"lighting": "character", "msaa": True, "outline": {"unit": "screen_ratio", "scale": 1}}
for view in (kata.frame(c, part="eye.L.iris"), face):
    looks = [kata.render(x, view, recipe=drawn, size=(512, 512)).color[..., :3] for x in (ref, c, alt)]
    strip = np.hstack([*looks, np.abs(looks[1].astype(int) - looks[0]).astype(np.uint8)])
light = kata.data("render")["options"]["lighting"]["character"]
for yaw in range(-90, 91, 30):
    light["lights"][0]["direction"] = {"yaw": yaw, "pitch": 0}
    lit = kata.render(c, face, lighting=light)
    weight = kata.render(c, face, lighting=light, shading="debug.shadow")
    seen = weight.id[..., 0] == weight.parts.index("head.face")
    print(yaw, weight.linear[seen, 0].mean())
c.save("look.glb")
```

Keep one camera for everything you compare. `strip` is an ordinary array with the reference, the current look, the alternative and the absolute difference in sRGB. Save it with any image library. Turning the first light shows where the face shadow falls, and the red channel of `debug.shadow` is the shadow weight, averaged here over the visible pixels of the face.

## Author and bind

The registry at `kata.data('standard')["materials"]` lists all names, choices, defaults and texture encodings. Set `toon.class` for a starting point, then override individual `toon.channels`. A class is explicit. Imported mesh names do not choose a style. Source images and samplers stay on the character.

- **Regions**. Bind a linear `class_id` texture with channel `scale=255` for byte IDs. The sampler uses nearest. Set `toon.ramp.rows["7"]` to a row with its own `stops` and `interpolation` (`linear`, `smooth` or `step`). Missing IDs use the top-level row. Each stop has `at`, a channel name in `color`, and an optional `cool` channel. Rig `cool` mixes the two. Use `base`, `shade`, `mid` for sampled colours and other named channels for constants or base tints. `shadow_bias` shifts the lookup.
- **Face**. The generator projects a separate chart into a free UV set (0 or 1), driven by the nose landmark or a relative height. Edit `kata.data('shading')["face"]` and pass it as `settings`. Rebuild after major shape changes. To paint both sides, bind `face.threshold` and `face.opposite`, choose `face.layout="full"` and store absolute yaw divided by 180 as linear texels. The default mirrors about `face.mirror`. Set both `face.softness` and `face.penumbra` to zero for a hard cut.
- **Outline**. Set `toon.outline` to `{"mode":"hull","unit":"screen_ratio","width":2/1080}` for two pixels at 1080p, or use `world_mm`. Set mode to `none` to disable. Smooth normals weld coincident vertices within each part. Bake them with `kata.outline_normals(c, path, widths={"tips":0.25})` for named regions. Attribute overrides are `_KATA_OUTLINE_NORMAL`, `_KATA_OUTLINE_WIDTH` and `_KATA_OUTLINE_Z`. Maps use `outline.width` and `outline.z_offset`.
- **Hair**. Class `hair` selects `specular="hair_band"`. Locks share a crown frame estimated from the hair parts. `_HAIR_FLOW` gives UV direction and `_HAIR_HIGHLIGHT` supplies the transverse direction in bind space. `hair_level`, `hair_width`, `hair_shift`, `hair_breakup` and `spec_mask` tune the band. Use `hair.gloss` to round the highlight independently of `hair.volume`. Without a flow field, variation follows the head meridians. At high viewing angles the band fades into a highlight around the half vector. Use `_KATA_SHADING_NORMAL` for art-directed shading normals independent of picking.
- **Eyes**. Bind ordinary meshes as `eye.layer` values `sclera`, `iris`, `highlight`, `lid_shadow`, `lashes` and `overlay`. Add independent highlight parts as needed. Use skin weights for bone motion and `kata.layer_bind` for driver anchors and expression morphs. An overlay needs explicit `eye.visible=true` in hybrid. Use geometry or a morph for visibility that must survive export. Use `alphaMode="BLEND"` for a translucent layer, with `eye.opacity`, `eye.blend` (alpha, multiply, add), `eye.lid_color` and `order.queue_offset`.
- **Iris**. Choose `eye.parallax` from none, offset and pom. Supply linear `iris_height` for relief and `iris_mask` to bound the effect. Bind `matcap` on the iris for a corneal reflection. Use `eye.screen` for an additive screen reflection. Match `stencil_bit` (0–7) on each character's eye and hair parts and tune `eye.see_through_hair` with `eye.visibility_mask`. The reveal fades towards profile.
- **Highlights**. A highlight mesh can use its own base texture, or bind RGBA `eye.highlight` directly on the iris. The texture accepts `extensions.KHR_texture_transform`. Set `eye.highlight_follow` to bone, light or half_vector. Use `eye.animation` (none, tremble, flash, sine) with `eye.amplitude`, `eye.frequency`, `eye.phase` and rig `time` in seconds. Give the eyes distinct phases or materials.

## Fit a cheek shadow

Paint the desired light at increasing head-relative yaw angles from 0° (front) through 90° (+X) to 180° (back). Use square images in the face chart, with the nose at U = 0.5 and the top of the mesh at V = 0. White means lit. Black means in shadow. Separate islands of light are allowed. The angle where each pixel enters shadow is interpolated from its distances to the two nearest key boundaries and stored in a 16-bit PNG.

```python
keys = [[0, "front"], [60, "cheek"], [90, "side"], [180, "back"]]
for _, name in keys:
    c = c.with_image(name, Path(f"{name}.png").read_bytes(), "image/png")
fit = kata.face_threshold(c, "head.face", settings={"resolution": 512, "targets": keys})
print(fit.receipt["binding"], fit.receipt["conflicts"])
c = fit.value
```

Supply at least two keys of the specified resolution. A pixel can enter shadow only once. The fit ignores later attempts to relight it and reports the yaw, pixel count and inclusive `[row, first_column, last_column]` runs. The source images remain available for editing. Pixels that stay dark or lit receive thresholds of 0° or 180° respectively.

`face.softness` is the angular half width in half turns. `face.penumbra` adds width in side light. Both are multiplied by 180 to convert to degrees. Light directly above or below the head releases the horizontal shadow. `face.normal` blends the surface normal toward an estimate from the two opposed thresholds for skin modelling and rim light. Inspect `debug.face.threshold` and `debug.ramp` separately before adding contact shadows.

## Light a character

Set a class on each material you want to style. The face receives a short hair shadow and skin receives the main shadow. Both use the receiver's own shade colour. Hair casts into both maps. Cloth, leather and metal start with a mix of cel and metallic-roughness shading. Each example below uses the `style` helper above and an existing part path.

```python
# Sample a representative patch in unlit linear RGB, away from makeup.
c = style(
    c,
    "head.face",
    "face",
    **{
        "skin.reference": [1.0, 0.79, 0.67],
        "skin.tone": [0.86, 0.52, 0.38],
        "skin.scatter": 0.14,
        "shadow.receive": 0.6,
    },
)
c = style(
    c,
    "hair.sheets",
    "hair",
    **{
        "hair.volume": 0.45,
        "outline.recess": 3.0,
        "outline.lighten": 0.24,
    },
)
c = style(
    c,
    "coat.sleeve",
    "cloth",
    **{
        "pbr_mix": 0.65,
        "pbr_gain": 1.8,
        "sheen": [0.24, 0.21, 0.28],
    },
)
drawn["shadows"] = {"resolution": 2048, "fringe_follow": 0.38}
for mode in ("hybrid", "debug.ramp", "debug.cast", "debug.scatter", "debug.fiber"):
    kata.render(c, face, recipe=drawn, shading=mode).save(f"{mode}.png")
```

- **Skin** uses the ratio of target to reference RGB to preserve local variation. Use a nonzero reference in each channel. Match the face, ears and body by sampling each source separately and giving them a shared target. Bind a linear red-channel `skin.mask` texture to keep the effect off other regions of an atlas. The mask controls tint, form and scattering. Class defaults for the ramp, lines and shadows still apply across the material. Flat and PBR previews keep the source colour.
- **Scattering** approximates warm light around the terminator, face threshold and cast penumbra. `skin.form` adds soft diffuse shading, `skin.wrap` controls the angular band on ordinary skin and `skin.warmth` colours the contribution. Paint `skin.transmission` on thin regions such as ear tips for backlight. The shader has no thickness estimate or diffusion simulation.
- **Clothing** uses glTF base colour, normal, metallic and roughness inputs. `pbr_mix` crossfades the ramp and stylized highlights into diffuse and GGX, with `pbr_gain` scaling the physical contribution. Use a texture to vary the mix across a garment. `sheen` adds a tinted Charlie fibre lobe on nonmetals, scaled by the mix and `spec_mask`. `smooth_diffuse` suppresses normal-map detail in the ramp. The physical branch keeps those details. Inspect the input with `debug.sheen` and the actual light with `debug.fiber`.
- **Studio reflection** adds a camera-space light strip to the physical lobe in hybrid. Set `studio` to linear RGB for the colour and intensity of the reflected source. Roughness spreads the edges. Match the tint to the shot, or use black to omit the strip. Inspect its contribution before specular clamping with `debug.reflection`. Use `debug.emitted` to locate bright areas baked into emission.
- **Eye lighting** mixes ambient tint with key and fill light using `eye.light`. The key follows the same painted and projected occlusion as the face when the receivers match. This applies to sclera and iris, including the reveal pass. Corneal highlights and emission stay independent.
- **Projection** uses the first directional light. Set `shadow.cast` per material, `shadow.receive` for strength and `shadow.fringe` to select the hair-only map. That map includes casters with `hair_occluder` and blends from head forward at `fringe_follow=0` to the key at 1. Set `shadows.resolution` to 0 to disable both maps. Alpha cutouts and translucent casters use the picking test. Set `shadow.radius` in texels and raise `shadow.bias` to reduce self-shadowing. Excess bias separates contacts. `shadow_bias` is the independent ramp offset.
- **Paint** supplies a minimum occlusion through `shadow.paint`, even with the maps off. `shadow.lift` restores a fraction of the difference in luminance between shade and base, with a gain limit to preserve dark colours. `debug.cast` shows the stronger of painted and received occlusion. `debug.ramp` isolates the ramp shadow and `debug.shadow` includes both. In custom WGSL, `cast_shadow(g.position, s.normal, false, 1.2, 1.0)` returns raw projected occlusion in [0, 1]. Use a geometric normal for bias on detailed surfaces. Pass true for the hair map.
- **Line and light** controls include `outline.recess` to push the hull depth back in local line widths and `outline.lighten` to lighten automatic lines on lit edges. Explicit line colours take precedence. `hair.volume` blends the diffuse normals toward the shared crown and widens the ramp. `rim.directional` favours the key-facing edge.
- **Sampling** evaluates colour at four sample positions per pixel and uses derivative filtering on hard shading transitions when `msaa` is true. Picking, depth, normals and raw diagnostic passes always sample pixel centres. Custom programs can call `filtered_ramp` with the usual `regional_ramp` arguments and a final pixel footprint such as `fwidth(x)`.

## Inspect and deliver

```python
bundle = kata.data("shading")
program = bundle["programs"]["hybrid"]
program["manifest"]["params"]["rim"]["default"] = False
custom = kata.load_shading(program["manifest"], program["source"])
frame = kata.render(c, face, recipe=drawn, shading=custom)
print(frame.summary["coverage"], frame.summary["losses"])
threshold = kata.render(c, face, shading="debug.face.threshold").channels["linear"]
display = {"exposure": -0.1, "bloom": {"threshold": 0.8, "sigma": 9, "strength": 0.2, "redistribute": True}}
kata.render(c, face, recipe=drawn | {"present": display}).save("still.png", "present")
data, receipt = kata.export(c, "gltf")
Path("delivery.glb").write_bytes(data)
back, _ = kata.load("delivery.glb")
kata.render(back, face, recipe=drawn, shading="pbr").save("delivery.png")
print(receipt["manifest"], kata.diff(c, back).changed)
```

With `redistribute`, the display pass subtracts the selected fraction of bright linear RGB before adding its blurred version. Use strength in [0, 1] and scale sigma in pixels with the output size. A uniform field stays at the same brightness. Omit the flag for additive bloom. Neither path changes `color` or `linear`.

Other pictures take the same program: `recipe={"shading": custom}` in hair and head reviews and in videos, and `plan={"shading": custom}` for the color panel of `review`.

Use `debug.shadow`, `debug.row`, `debug.eye`, `debug.hair_band`, `debug.specular`, `debug.matcap`, `debug.rim`, `debug.outline` or `debug.<hybrid input semantic>`. Inspect numerical data in `linear`. Keep geometry checks on `id`, `normal` and `depth`. Use the `present` channel to compare the final display transform.

All programs use `kata.shading/1`. See [the small agent program](rim.json) and [the hybrid manifest](../../assets/shading/hybrid.json). Single-pass programs supply a surface entry. Optional passes are hull (also defines `extrude(uv0, uv1)`), cornea and reveal. `displacedAlpha` tests the returned surface opacity for displaced cutouts. Raw float output supports one pass. Store custom manifests, WGSL and recipes beside the GLB.

Judge an export by reading the file back and rendering it beside the original through one camera. Use `pbr` for `gltf`, which carries metallic-roughness materials, and `mtoon` for `vrm1`, which needs humanoid mapping and metadata. `vrm1` also turns the arms to its T-pose, so compare the head or pose both alike. Check the manifest for dropped effects. External renderers may shade the same file differently.
