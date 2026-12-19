import re
from pathlib import Path

import pytest

from kata import legacy as kata
from tests.legacy.helpers import PNG, gltf_json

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
    with pytest.raises(ValueError, match="/channels/spec_mask/value: expected F32"):
        character().with_material("skin", {"toon": {"channels": {"spec_mask": {"value": "2"}}}})
    with pytest.raises(ValueError, match="uses image missing"):
        character().with_material("skin", {"toon": {"channels": {"shadow_bias": {"texture": {"image": "missing"}}}}})


def test_a_toon_value_outside_its_range_is_kept_and_reported(tmp_path: Path) -> None:
    note = r"material skin: /channels/spec_mask/value: 2 is outside the range \[0, 1\]"
    with pytest.warns(UserWarning, match=note):
        made = character().with_material("skin", {"toon": {"channels": {"spec_mask": {"value": 2}}}})
    assert made.materials["skin"]["toon"]["channels"]["spec_mask"] == {"value": 2}
    made.save(tmp_path / "out.glb")
    loaded, report = kata.load(tmp_path / "out.glb")
    assert loaded.materials == made.materials
    assert len(report.warnings) == 1
    assert re.fullmatch(note, report.warnings[0])


def test_the_registry_is_in_the_standard() -> None:
    registry = kata.data("standard")["materials"]
    assert registry["channels"]["class_id"]["sampling"] == "nearest"
    assert registry["core"]["pbrMetallicRoughness"]["metallicFactor"] == 0
    assert set(registry["classes"]) >= {"skin", "face", "eye", "hair", "cloth", "leather", "metal", "stocking"}


def test_the_toon_material_survives_save_and_load_and_the_file_declares_the_extension(tmp_path: Path) -> None:
    made = character().with_material("skin", {"toon": TOON})
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    made.save(first)
    again, report = kata.load(first)
    assert (report.defaults, report.losses) == ([], [])
    assert again.materials == made.materials
    root = gltf_json(first)
    assert root["extensionsUsed"] == ["KATA_materials_toon"]
    assert "extensionsRequired" not in root
    assert root["materials"][0]["extensions"]["KATA_materials_toon"]["specVersion"] == "0.1"
    again.save(second)
    assert first.read_bytes() == second.read_bytes()


def test_one_image_with_two_samplers_round_trips_as_two_textures(tmp_path: Path) -> None:
    clamp = {"wrapS": "clamp_to_edge", "wrapT": "clamp_to_edge", "magFilter": "nearest"}
    material = {
        "pbrMetallicRoughness": {"baseColorTexture": {"image": "bias"}},
        "normalTexture": {"image": "bias", "sampler": clamp},
        "toon": {"channels": {"shadow_bias": {"texture": {"image": "bias", "texCoord": 1, "sampler": clamp}}}},
    }
    made = character().with_material("m", material)
    file = tmp_path / "samplers.glb"
    made.save(file)
    root = gltf_json(file)
    assert len(root["images"]) == 1
    assert [texture.get("sampler") for texture in root["textures"]] == [None, 0]
    assert root["samplers"] == [{"magFilter": 9728, "wrapS": 33071, "wrapT": 33071}]
    again, report = kata.load(file)
    assert report.losses == []
    assert again.materials == made.materials
    shadow_bias = again.materials["m"]["toon"]["channels"]["shadow_bias"]["texture"]
    assert (shadow_bias["texCoord"], shadow_bias["sampler"]["wrapS"]) == (1, "clamp_to_edge")
