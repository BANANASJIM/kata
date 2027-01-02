"""Material editing, hybrid rendering and GLB/VRM delivery must agree."""

from __future__ import annotations

import json
import struct
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

import kata
from kata import Data, Geometry
from kata.algorithms import shading
from kata.io.external import _translate_anisotropy
from tests.io.test_export import META, _anisotropy_gltf, _gltf_json, _humanoid_values
from tests.view.test_view import _box

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from kata.core.value import Value


@pytest.mark.parametrize("vrm", [False, True])
def test_anisotropic_roughness_grid_round_trip(*, vrm: bool) -> None:
    values = _humanoid_values()
    for r in range(21):
        for a in range(21):
            pair = (r / 20, a / 20)
            values["material/skin"] = shading.material_set(
                open_pbr={"specular_roughness": pair[0], "specular_roughness_anisotropy": pair[1]}
            )
            data, _ = kata.export_vrm(values, meta=META) if vrm else kata.export_glb(values)
            back, _ = kata.io.external.read_model(data)
            material = back["material/skin"]
            assert isinstance(material, Data)
            pbr = material.value["open_pbr"]
            assert (pbr["specular_roughness"], pbr.get("specular_roughness_anisotropy", 0)) == pytest.approx(
                pair, abs=1e-4
            )


@pytest.mark.parametrize(
    ("roughness", "strength", "expected"),
    [
        (0.0, 0.0, (0.0, 0.0)),
        (0.0, 1.0, (0.0, 1.0)),
        (0.5, 0.0, (0.5, 0.0)),
        (0.5, 1.0, (0.5**0.5, 0.75)),
        (0.5, 0.5, ((0.25 * 0.4375) ** 0.25, 1 - 0.25 / 0.4375)),
        (1.0, 1.0, (1.0, 0.0)),
    ],
)
def test_external_anisotropy_without_source_metadata(
    tmp_path: Path, roughness: float, strength: float, expected: tuple[float, float]
) -> None:
    gltf = _anisotropy_gltf([255, 128, 90])
    mat = gltf["materials"][0]
    mat["pbrMetallicRoughness"] = {"roughnessFactor": roughness}
    mat["extensions"]["KHR_materials_anisotropy"] = {"anisotropyStrength": strength}
    file = tmp_path / "roughness.gltf"
    file.write_text(json.dumps(gltf))
    back, _ = kata.io.external.read(file)
    material = back["material/m"]
    assert isinstance(material, Data)
    pbr = material.value["open_pbr"]
    assert (pbr["specular_roughness"], pbr.get("specular_roughness_anisotropy", 0)) == pytest.approx(expected)


@pytest.mark.parametrize("policy", ["keep", "bake_to_normal"])
def test_split_reports_only_active_regions_and_groups_attributes(policy: Literal["keep", "bake_to_normal"]) -> None:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    values["material/other"] = Data({})
    offsets = np.array([-0.003, -0.001, 0.0, 0.002], dtype=np.float32)
    values["part/head/face"] = face.replace(
        face={"material": [0, 1], "region/second": [False, True]},
        whole={"materials": ["material/skin", "material/other"]},
        point={
            "region/first_point": [True, False, False, False],
            "outline_normal": [[0.0, 0.0, 1.0]] * 4,
            "outline_width": [1.0] * 4,
            "outline_z": offsets,
        },
        edge={"point": [[0, 1], [2, 3]], "region/last_edge": [False, True]},
        corner={"shading_normal": [[0.0, 0.0, 1.0]] * 6, "flow": [[1.0, 0.0]] * 6},
    )
    for blob, report in (
        kata.export_glb(values, shading_normals=policy),
        kata.export_vrm(values, meta=META, shading_normals=policy),
    ):
        back, _ = kata.io.external.read_model(blob)
        for material, rows in (("skin", [0, 1, 2]), ("other", [1, 2, 3])):
            piece = back[f"part/head.face.{material}"]
            assert isinstance(piece, Geometry)
            np.testing.assert_array_equal(np.sort(piece.point["outline_z"]), offsets[rows])
        for region, part in (("scalp", "skin"), ("second", "other"), ("first_point", "skin"), ("last_edge", "other")):
            losses = [line for line in report["losses"] if region in line]
            assert len(losses) == 1, losses
            assert f"head.face.{part}" in losses[0]
        for key in ("shading_normal", "_OUTLINE_NORMAL", "_OUTLINE_WIDTH", "_OUTLINE_Z", "_FLOW"):
            entries = [item for item in report["manifest"] if key in item["note"]]
            assert len(entries) == 1, entries
            assert entries[0]["kind"] == "converted"
            assert entries[0]["subject"] == "parts head.face.other, head.face.skin"
            assert sum(key in line for line in report["warnings"]) == 1


_NONFINITE_TOON = pytest.mark.parametrize(
    ("section", "bad"),
    [
        ("outline", {"mode": "hull", "width": float("nan")}),
        ("outline", {"mode": "hull", "recess": float("nan")}),
        ("outline", {"width": float("inf")}),
        ("rim", {"fresnel_power": float("nan")}),
        ("rim", {"lift": float("nan")}),
    ],
)

_INVALID_TOON = pytest.mark.parametrize(
    ("section", "bad"),
    [
        ("outline", "hull"),
        ("outline", {"width_m": 0.002}),
        ("outline", {"mode": "world"}),
        ("outline", {"mode": "screen"}),
        ("outline", {"mode": "worldCoordinates"}),
        ("outline", {"mode": "screenCoordinates"}),
        ("outline", {"mode": True}),
        ("outline", {"mode": {"hull": None}}),
        ("outline", {"mode": "hull", "unit": "px"}),
        ("outline", {"mode": "hull", "width": -1}),
        ("outline", {"mode": "hull", "width": True}),
        ("outline", {"width": {"image": "image/shift"}}),
        ("outline", {"recess": "1"}),
        ("outline", {"mode": "hull", "lighting_mix": 2}),
        ("outline", {"mode": "hull", "color": [2, 0, 0]}),
        ("outline", {"mode": "hull", "width_texture": {"image": "image/shift", "component": "q"}}),
        ("outline", {"mode": "hull", "width_texture": {"image": "image/shift", "scale": -1}}),
        ("outline", {"mode": "hull", "width_texture": {"image": "image/shift", "foo": 1}}),
        ("outline", {"width_texture": {"image": "image/shift", "factor": -1}}),
        ("outline", {"width_texture": {"image": "image/shift", "sampler": False}}),
        ("outline", {"width_texture": {"image": "image/shift", "colorspace": False}}),
        ("outline", {"width_texture": {}}),
        ("outline", {"unit": None}),
        ("outline", {"color": [0, False, 0]}),
        ("outline", {"width_texture": {"image": "image/shift", "texcoord": False}}),
        ("outline", {"texture": {"image": "image/shift"}}),
        ("rim", False),
        ("rim", {"texture": {"image": "image/shift"}}),
        ("rim", {"power": 1}),
        ("rim", {"fresnel_power": -1}),
        ("rim", {"lighting_mix": 1.5}),
        ("rim", {"color": {"image": "image/shift", "factor": [1.5, 0, 0]}}),
        ("rim", {"color": {"image": "bad"}}),
        ("rim", {"lighting_mix": -0.1}),
        ("rim", {"lift": True}),
        ("rim", {"lift": 1e40}),
        ("rim", {"color": [1, 0]}),
        ("rim", {"color": [1.5, 0, 0]}),
        ("rim", {"color": {"image": "image/albedo", "factor": True}}),
        ("rim", {"color": {"image": "image/albedo", "typo": 0}}),
    ],
)


@_NONFINITE_TOON
def test_nonfinite_toon_fields_fail_at_creation_and_data(section: str, bad: object) -> None:
    toon = {section: bad}
    with pytest.raises(ValueError, match=rf"kata_toon\.{section}.*(allowed:|It takes)"):
        shading.material_set(kata_toon=toon)
    with pytest.raises(ValueError, match="plain data requires finite numbers"):
        Data({"kata_toon": toon})


@_INVALID_TOON
def test_nested_toon_validation_at_creation_and_export(section: str, bad: object) -> None:
    toon = {section: bad}
    error = rf"kata_toon\.{section}.*(allowed:|It takes)"
    with pytest.raises(ValueError, match=error):
        shading.material_set(kata_toon=toon)
    values = _humanoid_values(material_data={"kata_toon": toon})
    with pytest.raises(ValueError, match=error):
        kata.export_glb(values)
    with pytest.raises(ValueError, match=error):
        kata.export_vrm(values, meta=META)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("mode", "unit", "width", "vrm_mode"),
    [
        ("none", "screen_ratio", 0.05, "none"),
        ("hull", "screen_ratio", 0.05, "screenCoordinates"),
        ("hull", "world_mm", 100.0, "worldCoordinates"),
    ],
)
def test_hybrid_and_vrm_outline_modes(mode: str, unit: str, width: float, vrm_mode: str) -> None:
    outline = {"mode": mode, "unit": unit, "width": width, "color": [1, 0, 0], "lighting_mix": 0}
    material = shading.material_set(
        open_pbr={"base_color": [0.8] * 3, "specular_roughness": 0.3, "base_metalness": 0.0},
        kata_toon={"outline": outline},
    )
    data, _ = kata.export_vrm(_humanoid_values(material_data=material.to_plain()), meta=META)
    mtoon = _gltf_json(data)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon["outlineWidthMode"] == vrm_mode
    assert mtoon["outlineWidthFactor"] == pytest.approx(width / 1000 if unit == "world_mm" else width)
    back, _ = kata.io.external.read_model(data)
    box = shading.outline_normals(shading.assign_material(_box(), material="material/skin")[0])
    camera = {"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2}

    def render(ink: Value) -> NDArray[np.uint8]:
        picture = kata.render(
            {"box": box, "material/skin": ink}, camera, look={"shader": "hybrid", "msaa": False}, size=(96, 96)
        )
        return picture.images["color"].pixels

    pixels = render(material)
    red = (pixels[:, :, 0] > 200) & (pixels[:, :, 1] < 30)
    assert bool(red.any()) == (mode == "hull")
    np.testing.assert_array_equal(pixels, render(back["material/skin"]))


def test_textured_roughness_keeps_its_binding_and_scalar_strength() -> None:
    values = _humanoid_values()
    values["material/skin"] = shading.material_set(
        open_pbr={
            "specular_roughness": {"image": "image/shift", "component": "g", "factor": 0.45},
            "specular_roughness_anisotropy": 0.7,
        },
    )
    for data, _ in (kata.export_glb(values), kata.export_vrm(values, meta=META)):
        back, _ = kata.io.external.read_model(data)
        material = back["material/skin"]
        assert isinstance(material, Data)
        pbr = material.value["open_pbr"]
        binding = pbr["specular_roughness"]
        assert binding["image"] in back
        assert binding["component"] == "g"
        assert binding["factor"] == pytest.approx(0.45)
        assert pbr["specular_roughness_anisotropy"] == pytest.approx(0.7)


def test_outline_texture_scales_the_default_width() -> None:
    outline = {"mode": "hull", "width_texture": {"image": "image/shift", "factor": 0.5}}
    values = _humanoid_values(material_data={"kata_toon": {"outline": outline}})
    data, _ = kata.export_vrm(values, meta=META)
    mtoon = _gltf_json(data)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon["outlineWidthMode"] == "screenCoordinates"
    assert mtoon["outlineWidthFactor"] == pytest.approx(0.0014 * 0.5)
    assert "outlineWidthMultiplyTexture" in mtoon


@pytest.mark.gpu
@_INVALID_TOON
def test_hybrid_rejects_invalid_raw_toon_fields(section: str, bad: object) -> None:
    box = shading.assign_material(_box(), material="material/ink")[0]
    material = Data({"kata_toon": {section: bad}})
    values = {"box": box, "material/ink": material, "image/shift": _humanoid_values()["image/shift"]}
    error = rf"kata_toon\.{section}.*(allowed:|It takes)"
    with pytest.raises(ValueError, match=error):
        kata.render(values, [0, 0], look={"shader": "hybrid"}, size=(32, 32))


def test_changed_gltf_factors_override_clipped_source(tmp_path: Path) -> None:
    values = _humanoid_values(
        material_data={"open_pbr": {"specular_roughness": 0.95, "specular_roughness_anisotropy": 0.8}}
    )
    mat = _gltf_json(kata.export_glb(values)[0])["materials"][0]
    assert mat["extensions"]["KHR_materials_anisotropy"]["anisotropyStrength"] == 1
    assert mat["extras"]["kataRoughness"] == pytest.approx([0.95, 0.8])
    mat["pbrMetallicRoughness"]["roughnessFactor"] = 0.5
    mat["extensions"]["KHR_materials_anisotropy"]["anisotropyStrength"] = 0.0
    gltf = _anisotropy_gltf([255, 128, 90])
    gltf["materials"] = [mat]
    file = tmp_path / "edited.gltf"
    file.write_text(json.dumps(gltf))
    back, _ = kata.io.external.read(file)
    material = back["material/skin"]
    assert isinstance(material, Data)
    assert material.value["open_pbr"]["specular_roughness"] == 0.5
    assert material.value["open_pbr"]["specular_roughness_anisotropy"] == 0


_BAD_ROUGHNESS: tuple[object, ...] = (
    None,
    "bad",
    {"image": "bad"},
    [],
    [None, 0.2],
    [0.5],
    [0.5] * 3,
    [True, 0],
    ["0", 1],
    [-0.1, 0],
    [0.5, 1.000000001],
)


@pytest.mark.parametrize("vrm", [False, True])
def test_invalid_material_extras_do_not_abort_import(*, vrm: bool) -> None:
    values = _humanoid_values(
        material_data={"open_pbr": {"specular_roughness": 0.95, "specular_roughness_anisotropy": 0.8}}
    )
    data, _ = kata.export_vrm(values, meta=META) if vrm else kata.export_glb(values)
    root = _gltf_json(data)
    mat = root["materials"][0]
    roughness = mat["pbrMetallicRoughness"]["roughnessFactor"]
    (length,) = struct.unpack_from("<I", data, 12)
    binary = data[20 + length :]
    for pair in _BAD_ROUGHNESS:
        mat["extras"]["kataRoughness"] = pair
        chunk = json.dumps(root).encode()
        chunk += b" " * (-len(chunk) % 4)
        header = data[:8] + struct.pack("<II", 20 + len(chunk) + len(binary), len(chunk)) + b"JSON"
        back, report = kata.io.external.read_model(header + chunk + binary)
        material = back["material/skin"]
        assert isinstance(material, Data)
        pbr = material.value["open_pbr"]
        assert pbr["specular_roughness"] == pytest.approx(roughness**0.5)
        assert pbr["specular_roughness_anisotropy"] == pytest.approx(1 - roughness**2)
        assert sum("extras.kataRoughness" in loss and "skin" in loss for loss in report["losses"]) == 1


@pytest.mark.parametrize("bad", [None, "foo", [1, 2], True])
def test_translate_anisotropy_ignores_non_mapping_sections(bad: object) -> None:
    pbr = {"specular_roughness": 0.5}
    _translate_anisotropy({"extras": bad, "anisotropy": {"anisotropyStrength": 1}}, pbr, "m", [])
    assert pbr["specular_roughness_anisotropy"] == 0.75
    pbr = {"specular_roughness": 0.001}
    _translate_anisotropy({"anisotropy": bad}, pbr, "m", [])
    assert pbr == {"specular_roughness": 0.001}
    _translate_anisotropy({"anisotropy": bad, "extras": {"kataRoughness": [0, 0]}}, pbr, "m", [])
    assert pbr["specular_roughness"] == 0


@pytest.mark.parametrize("bad", [*_BAD_ROUGHNESS, [0, 10**1000], [float("nan"), 0.5], [0.5, float("inf")]])
def test_translate_anisotropy_ignores_invalid_roughness_pair(bad: object) -> None:
    pbr = {"specular_roughness": 0.5}
    raw = {"anisotropy": {"anisotropyStrength": 1}, "extras": {"kataRoughness": bad}}
    losses: list[str] = []
    _translate_anisotropy(raw, pbr, "m", losses)
    assert pbr["specular_roughness_anisotropy"] == 0.75
    assert any("extras.kataRoughness" in loss for loss in losses)
