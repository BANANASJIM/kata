"""Tests for the sole MaterialX adapter in `kata.kernels.materialx`."""

from __future__ import annotations

import pytest

from kata.kernels import materialx


def test_open_pbr_schema_reads_all_official_inputs() -> None:
    schema = materialx.open_pbr_schema()
    assert len(schema) == 41
    assert schema["base_color"] == {"type": "color3", "default": [0.8, 0.8, 0.8], "folder": "Base"}
    assert schema["base_metalness"]["default"] == 0.0
    assert schema["specular_roughness"]["default"] == 0.3
    assert schema["coat_ior"]["default"] == 1.6
    assert schema["geometry_opacity"]["default"] == 1.0
    assert schema["geometry_thin_walled"]["default"] is False
    assert schema["geometry_normal"]["type"] == "vector3"


def test_validate_open_pbr_checks_keys_scalars_and_bindings() -> None:
    assert (
        materialx.validate_open_pbr(
            {
                "base_color": {"image": "image/body_base", "texcoord": 0, "colorspace": "srgb_texture"},
                "specular_roughness": {"image": "image/body_orm", "component": "g"},
                "geometry_normal": {"image": "image/body_normal", "scale": 0.8},
                "base_metalness": 0.1,
                "geometry_thin_walled": True,
            }
        )
        == []
    )
    errors = materialx.validate_open_pbr(
        {
            "unknown_param": 1.0,
            "base_metalness": "bad",
            "base_color": [1.0, 2.0],
            "geometry_thin_walled": 1,
            "specular_roughness": {"image": "", "bogus": 3, "component": "q"},
        }
    )
    assert len(errors) >= 5
    assert any("unknown_param" in err for err in errors)
    assert any("base_metalness" in err for err in errors)
    assert any("base_color" in err for err in errors)
    assert any("geometry_thin_walled" in err for err in errors)
    assert any("specular_roughness" in err for err in errors)


def test_to_mtlx_and_from_mtlx_roundtrip_without_custom_toon_nodes() -> None:
    material = {
        "open_pbr": {
            "base_color": {
                "image": "image/cloth_base",
                "colorspace": "srgb_texture",
                "texcoord": 1,
                "sampler": {"uaddressmode": "clamp", "vaddressmode": "clamp", "filtertype": "linear"},
            },
            "base_metalness": 0.15,
            "specular_roughness": {"image": "image/cloth_orm", "component": "g"},
            "coat_weight": 0.25,
            "geometry_normal": {"image": "image/cloth_normal", "scale": 0.75},
        },
        "kata_toon": {"shade_color": [0.5, 0.4, 0.55], "shading_toony": 0.9},
        "draw": {"double_sided": True},
    }
    xml = materialx.to_mtlx(
        "cloth.skirt",
        material,
        image_files={"image/cloth_base": "textures/cloth_base.png"},
    )
    assert "<open_pbr_surface" in xml
    assert "kata_toon" not in xml
    assert "textures/cloth_base.png" in xml

    parsed, report = materialx.from_mtlx(xml)
    pbr = parsed["open_pbr"]
    assert pbr["base_metalness"] == pytest.approx(0.15)
    assert pbr["coat_weight"] == pytest.approx(0.25)
    assert pbr["base_color"] == {
        "image": "image/cloth_base",
        "colorspace": "srgb_texture",
        "texcoord": 1,
        "sampler": {"uaddressmode": "clamp", "vaddressmode": "clamp", "filtertype": "linear"},
    }
    assert pbr["specular_roughness"] == {"image": "image/cloth_orm", "component": "g"}
    assert pbr["geometry_normal"] == {"image": "image/cloth_normal", "scale": 0.75}
    assert report["images"]["image/cloth_base"] == "textures/cloth_base.png"
    assert report["ignored"] == []


def test_from_mtlx_translates_standard_surface_via_official_graph() -> None:
    xml = (
        '<?xml version="1.0"?>'
        '<materialx version="1.39">'
        '<standard_surface name="SS_metal" type="surfaceshader">'
        '<input name="base_color" type="color3" value="0.9, 0.7, 0.3" />'
        '<input name="metalness" type="float" value="0.85" />'
        '<input name="specular_roughness" type="float" value="0.25" />'
        "</standard_surface>"
        '<surfacematerial name="M_metal" type="material">'
        '<input name="surfaceshader" type="surfaceshader" nodename="SS_metal" />'
        "</surfacematerial>"
        "</materialx>"
    )
    parsed, report = materialx.from_mtlx(xml)
    assert report["translated_from"] == "standard_surface"
    assert parsed["open_pbr"]["base_color"] == pytest.approx([0.9, 0.7, 0.3])
    assert parsed["open_pbr"]["base_metalness"] == pytest.approx(0.85)
    assert parsed["open_pbr"]["specular_roughness"] == pytest.approx(0.25)


def test_translate_to_gltf_pbr_scalars_textures_and_losses() -> None:
    scalar_material = {
        "open_pbr": {
            "base_color": [0.8, 0.4, 0.2],
            "base_metalness": 0.2,
            "specular_roughness": 0.5,
            "fuzz_weight": 0.6,
            "fuzz_color": [0.9, 0.8, 0.7],
            "coat_weight": 0.3,
            "coat_roughness": 0.1,
            "emission_luminance": 2.0,
            "emission_color": [1.0, 0.5, 0.25],
            "subsurface_weight": 0.4,
            "geometry_opacity": 0.75,
        },
        "kata_toon": {"shading_toony": 0.8},
    }
    gltf, losses = materialx.translate_to_gltf_pbr(scalar_material)
    assert gltf["metallic"] == pytest.approx(0.2)
    assert gltf["clearcoat"] == pytest.approx(0.3)
    assert gltf["clearcoat_roughness"] == pytest.approx(0.1)
    assert gltf["sheen_color"] == pytest.approx([0.54, 0.48, 0.42])
    assert gltf["emissive"] == pytest.approx([1.0, 0.5, 0.25])
    assert gltf["emissive_strength"] == pytest.approx(2.0)
    assert gltf["alpha"] == pytest.approx(0.75)
    assert gltf["alpha_mode"] == 2
    loss_inputs = {entry["input"] for entry in losses}
    assert "open_pbr.subsurface_weight" in loss_inputs
    assert "kata_toon" in loss_inputs

    textured_material = {
        "open_pbr": {
            "base_color": {"image": "image/albedo", "colorspace": "srgb_texture"},
            "specular_roughness": {"image": "image/rough", "component": "g"},
            "geometry_normal": {"image": "image/normal", "scale": 0.5},
        }
    }
    gltf_tex, tex_losses = materialx.translate_to_gltf_pbr(textured_material)
    assert gltf_tex["base_color"]["image"] == "image/albedo"
    assert gltf_tex["roughness"]["image"] == "image/rough"
    assert gltf_tex["roughness"]["component"] == "g"
    assert gltf_tex["normal"] == {"image": "image/normal", "scale": 0.5}
    assert gltf_tex["anisotropy_strength"] == pytest.approx(0.0)
    assert tex_losses == []
