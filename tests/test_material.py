import pytest

import kata
from tests.test_export import PNG

TOON = {
    "class": "skin",
    "channels": {
        "shade": {"baseTint": [0.853, 0.654, 0.693]},
        "shadow_bias": {"texture": {"image": "bias", "texCoord": 0}, "scale": -0.25},
        "studio.fuzz": {"value": 0.5},
    },
    "ramp": {"stops": [{"at": -0.235, "color": "shade"}, {"at": 0.145, "color": "base"}], "interpolation": "linear"},
    "outline": {"mode": "hull", "width": 0.0015, "unit": "screen_ratio"},
}


def character() -> kata.Character:
    return kata.Character().with_image("bias", PNG, "image/png")


def test_a_new_material_states_the_core_fields_and_keeps_its_toon_channels() -> None:
    made = character().with_material("skin", {"toon": TOON})
    material = made.materials["skin"]
    assert material["pbrMetallicRoughness"]["metallicFactor"] == 0
    assert material["pbrMetallicRoughness"]["roughnessFactor"] == 1
    assert (material["alphaMode"], material["doubleSided"], material["emissiveFactor"]) == ("OPAQUE", False, [0, 0, 0])
    assert "alphaCutoff" not in material
    assert material["toon"]["channels"]["studio.fuzz"] == {"value": 0.5}
    assert material["toon"]["channels"]["shadow_bias"]["scale"] == -0.25
    masked = character().with_material("m", {"alphaMode": "MASK"})
    assert masked.materials["m"]["alphaCutoff"] == 0.5


def test_a_bad_channel_names_the_field_what_is_expected_and_what_exists() -> None:
    with pytest.raises(ValueError, match=r"material skin: /channels/shadow_bais: no such channel.*shadow_bias"):
        character().with_material("skin", {"toon": {"channels": {"shadow_bais": {"value": 0}}}})
    with pytest.raises(ValueError, match="/channels/spec_mask/value: 2 is outside the range"):
        character().with_material("skin", {"toon": {"channels": {"spec_mask": {"value": 2}}}})
    with pytest.raises(ValueError, match="uses image missing"):
        character().with_material("skin", {"toon": {"channels": {"shadow_bias": {"texture": {"image": "missing"}}}}})


def test_the_registry_is_in_the_standard() -> None:
    registry = kata.default_standard()["materials"]
    assert registry["channels"]["class_id"]["sampling"] == "nearest"
    assert registry["core"]["pbrMetallicRoughness"]["metallicFactor"] == 0
    assert set(registry["classes"]) >= {"skin", "face", "eye", "hair", "cloth", "leather", "metal", "stocking"}
