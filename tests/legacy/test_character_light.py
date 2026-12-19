"""A swatch, a cutout over it and lights in camera space. No external assets."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import fit, window
from tests.legacy.test_hybrid import KEY, PLANE, sample
from tests.legacy.test_shading import png

pytestmark = pytest.mark.gpu

SIDE = KEY | {"lights": [KEY["lights"][0] | {"direction": [1, 0, 1]}]}


def render(c: kata.Character, shader: str = "hybrid", *, key: dict[str, Any] = SIDE, **settings: object) -> kata.Render:
    recipe = {"shadows": {"resolution": 256}, **settings}
    return kata.render(c, fit(c), recipe=recipe, shading=shader, size=(96, 96), lighting=key)


def overlap(receiver: str, caster: str) -> kata.Character:
    panel = sample(**{"class": receiver}, channels={"shadow.receive": {"value": 1}})
    points = (PLANE.positions - [0, 1.5, 0.2]) * 0.23 + [0.11, 1.5, 0.31]
    cover = PLANE.replace(positions=points, material="cover")
    return panel.with_material("cover", {"toon": {"class": caster}}).with_part("cover", cover)


def test_key_and_head_relative_maps_use_real_casters_and_preserve_geometry() -> None:
    c = overlap("skin", "cloth")
    on = render(c, msaa=True)
    off = render(c, shadows={"resolution": 0})
    for name in ("id", "normal", "depth"):
        np.testing.assert_array_equal(on.channels[name], off.channels[name])
    assert on.channels["linear"][48, 48, 1] < off.channels["linear"][48, 48, 1]
    assert render(c, "debug.cast").channels["linear"][48, 48, 0] == 1
    assert render(c, "debug.cast", shadows={"resolution": 0}).channels["linear"][48, 48, 0] == 0
    hidden = c.with_material("cover", {"toon": {"channels": {"shadow.cast": {"value": False}}}})
    assert render(hidden, "debug.cast").channels["linear"][48, 48, 0] == 0
    # A fringe receiver ignores cloth, and the projected hair follows the chosen light.
    for caster, follow, expected in [("cloth", 1, 0), ("hair", 1, 1), ("hair", 0, 0)]:
        shadow = render(overlap("face", caster), "debug.cast", shadows={"resolution": 256, "fringe_follow": follow})
        assert shadow.channels["linear"][48, 48, 0] == expected


def test_cutouts_and_crop_are_consistent_and_a_missing_key_casts_nothing() -> None:
    c = overlap("cloth", "hair")
    tex = png([[(255, 255, 255, 255), (255, 255, 255, 0)]])
    mat = {"alphaMode": "MASK", "pbrMetallicRoughness": {"baseColorTexture": {"image": "cutout"}}}
    c = c.with_image("cutout", tex, "image/png").with_material("cover", mat)
    data = render(c, "debug.cast").channels["linear"]
    assert set(data[48, [43, 53], 0]) == {0, 1}
    part = window(render(c, "debug.cast"), 36, 36, 24, 24)
    crop = kata.render(
        c,
        part,
        recipe={"shadows": {"resolution": 256}},
        shading="debug.cast",
        size=(24, 24),
        lighting=SIDE,
    )
    np.testing.assert_allclose(crop.channels["linear"], data[36:60, 36:60], atol=1e-4)
    assert render(c, "debug.cast", key=KEY | {"lights": []}).channels["linear"][48, 43, 0] == 0
    with pytest.raises(RuntimeError, match=r"shadows\.resolution"):
        render(c, shadows={"resolution": 65535})


def test_skin_swatches_and_masks_round_trip_without_changing_flat_colour(tmp_path: Path) -> None:
    channels = {
        "skin.reference": {"value": [0.8, 0.6, 0.4]},
        "skin.tone": {"value": [0.32, 0.16, 0.08]},
        "skin.mask": {"texture": {"image": "mask", "sampler": {"minFilter": "nearest", "magFilter": "nearest"}}},
    }
    material = {
        "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.6, 0.4, 1]},
        "toon": {"class": "skin", "channels": channels},
    }
    mask = png([[(255, 0, 0, 255), (0, 0, 0, 255)]])
    c = sample().with_image("mask", mask, "image/png").with_material("surface", material)
    path = tmp_path / "palette.glb"
    c.save(path)
    loaded, _ = kata.load(path)
    assert c.materials == loaded.materials
    swatches = render(loaded, key=KEY).channels["linear"][48, [24, 72], :3]
    np.testing.assert_allclose(swatches, [[0.32, 0.16, 0.08], [0.8, 0.6, 0.4]], atol=0.002)
    np.testing.assert_allclose(render(c, "flat").channels["linear"][48, 24, :3], swatches[1], atol=0.002)


def test_warm_scattering_tracks_the_terminator_and_thin_area_mask() -> None:
    def scatter(z: int, transmission: float) -> float:
        c = sample(**{"class": "skin"}, channels={"skin.transmission": {"value": transmission}})
        key = KEY | {"lights": [KEY["lights"][0] | {"direction": [int(z == 0), 0, z]}]}
        r, g, b = render(c, "debug.scatter", key=key).channels["linear"][48, 48, :3]
        assert r >= g >= b
        return float(r)

    assert scatter(0, 0) > scatter(1, 0) == 0
    assert scatter(-1, 1) > scatter(-1, 0) == 0


def test_pbr_mix_and_sheen_are_local_and_the_key_can_be_overridden_by_paint() -> None:
    c = sample(**{"class": "cloth"})
    assert render(c, "debug.fiber").channels["linear"][48, 48, 0] > 0
    channels = {"pbr_mix": {"value": 0}, "shadow.paint": {"value": 0.67}}
    matte = sample(**{"class": "cloth"}, channels=channels)
    assert render(matte, "debug.fiber").channels["linear"][48, 48, 0] == 0
    assert render(matte, "debug.shadow").channels["linear"][48, 48, 0] == pytest.approx(0.67)
    assert render(matte, "debug.ramp").channels["linear"][48, 48, 0] == 0
    physical = sample(channels={"pbr_mix": {"value": 1}})
    np.testing.assert_allclose(
        render(physical).channels["linear"][48, 48], render(physical, "pbr").channels["linear"][48, 48], atol=0.002
    )


def test_custom_program_can_read_the_maps_and_raw_output_ignores_msaa() -> None:
    manifest = {
        "abi": "kata.shading/1",
        "name": "studio.contact",
        "source": "contact.wgsl",
        "raw": True,
        "passes": [{"id": "surface", "entry": "shade"}],
    }
    program = kata.load_shading(
        manifest,
        """
        fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
            let coverage = cast_shadow(g.position, s.normal, false, 1.2, 1.0);
            return ShadeResult(vec3<f32>(coverage), 1.0);
        }
        """,
    )
    assert program["reads"]["material"] == ["shadows"]
    c = overlap("skin", "cloth")
    recipe = {"msaa": True, "shadows": {"resolution": 256}}
    frame = kata.render(c, fit(c), recipe=recipe, shading=program, lighting=SIDE, size=(96, 96))
    np.testing.assert_array_equal(frame.channels["linear"], render(c, "debug.cast").channels["linear"])


def test_physical_preview_ignores_hybrid_fibre_and_skin_controls() -> None:
    overrides = {"sheen": {"value": [0.9, 0.1, 0.2]}, "skin.tone": {"value": [0.3, 0.2, 0.1]}}
    c = sample(**{"class": "cloth"}, channels=overrides)
    np.testing.assert_array_equal(render(c, "pbr").channels["linear"], render(sample(), "pbr").channels["linear"])
