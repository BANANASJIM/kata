import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import fit
from tests.legacy.test_hybrid import KEY, draw, sample
from tests.legacy.test_shading import png

pytestmark = pytest.mark.gpu


def targets(*masks: list[str]) -> kata.Character:
    c = sample()
    for i, mask in enumerate(masks):
        image = png([[(255, 255, 255, 255) if v == "." else (0, 0, 0, 255) for v in row] for row in mask])
        c = c.with_image(str(i), image, "image/png")
    return c


def test_face_masks_interpolate_crossings_and_keep_the_first_shadow() -> None:
    c = targets(["...."] * 4, ["##.."] * 4, ["####"] * 4, ["....", ".###", "####", "#.##"])
    keys = [[0, "0"], [90, "1"], [150, "2"]]
    settings = {"resolution": 4, "targets": keys}
    fit = kata.face_threshold(c, "panel", settings=settings)
    assert fit.receipt["conflicts"] == []
    image = draw(fit.value, "debug.face.threshold").channels["linear"]
    np.testing.assert_allclose(image[24, [5, 42], 0] * 180, [22.5, 135], atol=0.01)
    conflict = kata.face_threshold(fit, "panel", settings=settings | {"targets": [*keys, [180, "3"]]})
    assert conflict.receipt["conflicts"] == [{"yaw": 180, "pixels": 6, "runs": [[0, 0, 3], [1, 0, 0], [3, 1, 1]]}]
    assert conflict.receipt.warnings
    assert conflict.images == fit.images


def test_face_targets_accept_detached_islands_and_validate_size_and_angles() -> None:
    c = targets(["....."] * 5, ["####."] * 2 + ["#.##."] + ["####."] * 2, ["#####"] * 5)
    settings = {"resolution": 5, "targets": [[0, "0"], [90, "1"], [180, "2"]]}
    fit = kata.face_threshold(c, "panel", settings=settings)
    image = draw(fit.value, "debug.face.threshold").channels["linear"]
    assert image[24, 14, 0] > 0.5 > image[24, 24, 0]
    invalid: list[dict[str, object]] = [
        {"resolution": 2},
        {"targets": [[20, "0"], [10, "1"]]},
        {"targets": [[0, "0"], [90, "missing"]]},
    ]
    for bad in invalid:
        with pytest.raises(kata.KataError, match="target"):
            kata.face_threshold(c, "panel", settings=settings | bad)


def test_side_light_softens_and_vertical_light_releases_the_cheek() -> None:
    def weight(direction: list[int], spread: float) -> float:
        c = sample(channels={"face.threshold": {"value": 0.46}, "face.penumbra": {"value": spread}})
        light = KEY | {"lights": [KEY["lights"][0] | {"direction": direction}]}
        return float(draw(c, "debug.ramp", light).channels["linear"][24, 24, 0])

    assert weight([1, 0, 0], 0) == 1
    assert 0.5 < weight([1, 0, 0], 0.1) < 1
    assert weight([1, 100, 0], 0.1) < 0.001
    assert weight([0, 1, 0], 0.1) == 0


def test_painted_fringe_attenuates_eyes_but_leaves_the_glint() -> None:
    def red(paint: float, layer: str) -> float:
        eye = sample(
            channels={"eye.layer": {"value": layer}, "shadow.paint": {"value": paint}, "eye.light": {"value": 1}}
        )
        light = KEY | {"ambient": {"color": [1, 1, 1], "intensity": 0.15}}
        return float(draw(eye, "debug.eye", light).channels["linear"][24, 24, 0])

    for layer in ("iris", "sclera"):
        assert red(1, layer) < red(0, layer)
    assert red(1, "highlight") == red(0, "highlight")


def test_redistribution_preserves_a_uniform_field_and_raw_measurements() -> None:
    c = sample(channels={"shade": {"value": [0.2, 0.2, 0.2]}})
    light = KEY | {"lights": [KEY["lights"][0] | {"intensity": 0.5}]}
    bloom = {"threshold": 0.2, "sigma": 1, "strength": 0.6, "redistribute": True}
    recipe = {"present": {"bloom": bloom}}
    r = kata.render(c, fit(c), recipe=recipe, lighting=light, size=(48, 48), channels=["present", "color", "linear"])
    np.testing.assert_array_equal(r.channels["linear"], draw(c, lighting=light).channels["linear"])
    np.testing.assert_array_equal(r.channels["color"][24, 24], r.channels["present"][24, 24])
    assert np.any(r.channels["color"] != r.channels["present"])
    bloom["strength"] = 1.1
    with pytest.raises(kata.KataError, match="redistribute"):
        kata.render(c, recipe=recipe)


def test_crown_band_fades_in_ramp_shadow_even_without_a_caster() -> None:
    hair = sample(**{"class": "hair"})
    dark = sample(**{"class": "hair", "channels": {"shadow_bias": {"value": -1}}})
    assert (
        draw(hair, "debug.hair_band").channels["linear"][..., 0].max()
        > draw(dark, "debug.hair_band").channels["linear"][..., 0].max()
    )


def test_studio_reflection_is_gated_by_the_physical_mix() -> None:
    def peak(mix: float) -> float:
        surface = sample(channels={"studio": {"value": [1, 0, 0]}, "pbr_mix": {"value": mix}})
        rgb = draw(surface, "debug.reflection").channels["linear"][..., :3]
        return float(rgb[24, 24, 0])

    assert peak(1) > peak(0.5) > peak(0) == 0
    for role in ("cloth", "leather", "metal"):
        unlit = draw(sample(**{"class": role}), "debug.reflection")
        covered = unlit.channels["id"][..., 0] == 0
        assert covered.any()
        assert not unlit.channels["linear"][covered, :3].any()


def test_shadow_lift_preserves_chromaticity() -> None:
    def shade(lift: float) -> np.ndarray:
        c = sample(
            channels={
                "face.threshold": {"value": 0.1},
                "shade": {"value": [0.3, 0.2, 0.1]},
                "shadow.lift": {"value": lift},
            }
        )
        light = KEY | {"lights": [KEY["lights"][0] | {"direction": [1, 0, 0]}]}
        return draw(c, "debug.diffuse", light).channels["linear"][24, 24, :3]

    raw, lifted = shade(0), shade(1)
    assert np.all(lifted > raw)
    np.testing.assert_allclose(lifted / lifted.sum(), raw / raw.sum(), atol=0.001)
