"""Tests for the sole MaterialX adapter in `kata.kernels.materialx`."""

from __future__ import annotations

import pytest

from kata.kernels import materialx


def test_open_pbr_schema_reads_all_official_inputs_and_isolates_cache() -> None:
    schema = materialx.open_pbr_schema()
    assert len(schema) == 41
    assert schema["base_color"] == {"type": "color3", "default": [0.8, 0.8, 0.8], "folder": "Base"}
    assert schema["base_metalness"]["default"] == 0.0
    assert schema["specular_roughness"]["default"] == 0.3
    assert schema["coat_ior"]["default"] == 1.6
    assert schema["geometry_opacity"]["default"] == 1.0
    assert schema["geometry_thin_walled"]["default"] is False
    assert schema["geometry_normal"]["type"] == "vector3"

    # Mutating returned defaults must not pollute subsequent calls.
    schema["base_color"]["default"].append(99.0)
    schema["base_color"]["folder"] = "mutated"
    fresh = materialx.open_pbr_schema()
    assert fresh["base_color"] == {"type": "color3", "default": [0.8, 0.8, 0.8], "folder": "Base"}


def test_validate_open_pbr_checks_keys_scalars_and_port_typed_bindings() -> None:
    assert (
        materialx.validate_open_pbr(
            {
                "base_color": {
                    "image": "image/body_base",
                    "texcoord": 0,
                    "colorspace": "srgb_texture",
                    "sampler": {"uaddressmode": "clamp"},
                    "factor": [0.8, 0.6, 0.4],
                },
                "specular_roughness": {"image": "image/body_orm", "component": "g", "factor": 0.5},
                "geometry_normal": {"image": "image/body_normal", "scale": 0.8},
                "base_metalness": {"image": "image/body_orm", "component": "b", "factor": 0.0},
                "geometry_thin_walled": True,
            }
        )
        == []
    )
    errors = materialx.validate_open_pbr(
        {
            "unknown_param": 1.0,
            "base_metalness": "bad",
            "base_color": {
                "image": "image/albedo",
                "component": "r",
                "texcoord": -1,
                "sampler": "linear",
                "factor": 0.5,
            },
            "geometry_normal": {"image": "image/nrm", "factor": [1.0, 1.0, 1.0]},
            "geometry_thin_walled": {"image": "image/mask"},
            "specular_roughness": {"image": "", "bogus": 3, "component": "q", "factor": "bad"},
        }
    )
    assert any("unknown_param" in err for err in errors)
    assert any("base_metalness" in err for err in errors)
    assert any("only float inputs" in err for err in errors)
    assert any("non-negative integer" in err for err in errors)
    assert any("sampler: must be a mapping" in err for err in errors)
    assert any("base_color.factor" in err for err in errors)
    assert any("geometry_normal.factor" in err for err in errors)
    assert any("boolean input cannot bind a texture" in err for err in errors)
    assert any("specular_roughness.factor" in err for err in errors)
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


def test_from_mtlx_standard_surface_preserves_normalmap_and_specular_texture() -> None:
    xml = (
        '<?xml version="1.0"?>'
        '<materialx version="1.39">'
        '<nodegraph name="NG_metal">'
        '<image name="spec_img" type="color3">'
        '<input name="file" type="filename" value="tex/metal_spec.png" colorspace="srgb_texture" />'
        "</image>"
        '<image name="nrm_img" type="vector3">'
        '<input name="file" type="filename" value="tex/metal_nrm.png" />'
        "</image>"
        '<normalmap name="nm" type="vector3">'
        '<input name="in" type="vector3" nodename="nrm_img" />'
        '<input name="scale" type="float" value="0.6" />'
        "</normalmap>"
        '<output name="out_spec" type="color3" nodename="spec_img" />'
        '<output name="out_nrm" type="vector3" nodename="nm" />'
        "</nodegraph>"
        '<standard_surface name="SS_metal" type="surfaceshader">'
        '<input name="base_color" type="color3" value="0.9, 0.7, 0.3" />'
        '<input name="metalness" type="float" value="0.85" />'
        '<input name="specular_roughness" type="float" value="0.25" />'
        '<input name="specular_color" type="color3" nodegraph="NG_metal" output="out_spec" />'
        '<input name="normal" type="vector3" nodegraph="NG_metal" output="out_nrm" />'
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
    assert parsed["open_pbr"]["specular_color"]["image"] == "image/metal_spec"
    assert parsed["open_pbr"]["geometry_normal"] == {"image": "image/metal_nrm", "scale": pytest.approx(0.6)}
    assert report["images"]["image/metal_nrm"] == "tex/metal_nrm.png"
    assert report["images"]["image/metal_spec"] == "tex/metal_spec.png"


def test_from_mtlx_malformed_xml_raises_value_error() -> None:
    with pytest.raises(ValueError, match="invalid MaterialX XML"):
        materialx.from_mtlx("<materialx><broken")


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
            "transmission_dispersion_abbe_number": 35.0,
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
    assert "open_pbr.transmission_dispersion_abbe_number" in loss_inputs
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


def test_translate_to_gltf_pbr_textured_opacity_coat_sheen_and_anisotropy() -> None:
    # Textured opacity preserves component="a" through combine3 -> luminance -> extract.
    gltf_op, _ = materialx.translate_to_gltf_pbr(
        {"open_pbr": {"geometry_opacity": {"image": "image/albedo", "component": "a"}}}
    )
    assert gltf_op["alpha"] == {"image": "image/albedo", "component": "a"}
    assert gltf_op["alpha_mode"] == 2

    # Textured coat_weight never masquerades as base_color or roughness.
    gltf_coat, coat_losses = materialx.translate_to_gltf_pbr(
        {
            "open_pbr": {
                "base_color": [0.8, 0.5, 0.3],
                "specular_roughness": 0.4,
                "coat_weight": {"image": "image/coat_mask", "component": "r"},
                "coat_roughness": 0.1,
            }
        }
    )
    assert gltf_coat["base_color"] == pytest.approx([0.8, 0.5, 0.3])
    assert gltf_coat["roughness"] == pytest.approx(0.4)
    assert gltf_coat["clearcoat"]["image"] == "image/coat_mask"
    assert any(loss["input"] == "translation" for loss in coat_losses)

    # Textured coat_color keeps non-zero clearcoat, and textured fuzz_weight keeps sheen_roughness > 0.
    gltf_cc, _ = materialx.translate_to_gltf_pbr(
        {
            "open_pbr": {
                "coat_weight": 0.5,
                "coat_color": {"image": "image/coat_tint"},
                "fuzz_weight": {"image": "image/fuzz_mask", "component": "r"},
                "fuzz_roughness": 0.6,
            }
        }
    )
    assert gltf_cc["clearcoat"]["image"] == "image/coat_tint"
    assert gltf_cc["clearcoat"]["factor"] == pytest.approx(0.5)
    assert gltf_cc["sheen_roughness"] > 0.0

    # Textured anisotropy does not crash and records an approximation note.
    gltf_aniso, aniso_losses = materialx.translate_to_gltf_pbr(
        {
            "open_pbr": {
                "specular_roughness": 0.5,
                "specular_roughness_anisotropy": {"image": "image/aniso", "component": "r"},
            }
        }
    )
    assert gltf_aniso["roughness"] == pytest.approx(0.5)
    assert gltf_aniso["anisotropy_strength"]["image"] == "image/aniso"
    assert any(loss["input"] == "translation" for loss in aniso_losses)

    # Non-zero scalar anisotropy over textured roughness records an explicit translation loss.
    gltf_scalar_aniso, scalar_aniso_losses = materialx.translate_to_gltf_pbr(
        {
            "open_pbr": {
                "specular_roughness": {"image": "image/rough", "component": "g"},
                "specular_roughness_anisotropy": 0.6,
            }
        }
    )
    assert gltf_scalar_aniso["roughness"]["image"] == "image/rough"
    assert any(loss["input"] == "translation" and "anisotropy" in loss["reason"] for loss in scalar_aniso_losses)


def test_texture_binding_factors_roundtrip_mtlx_and_translate_to_gltf_pbr() -> None:
    material = {
        "open_pbr": {
            "base_color": {"image": "image/albedo", "colorspace": "srgb_texture", "factor": [0.6, 0.4, 0.2]},
            "specular_roughness": {"image": "image/mr", "component": "g", "factor": 0.5},
            "base_metalness": {"image": "image/mr", "component": "b", "factor": 0.0},
            "emission_color": {"image": "image/emissive", "colorspace": "srgb_texture", "factor": [1.0, 0.5, 0.0]},
            "emission_luminance": 0.5,
        }
    }
    xml = materialx.to_mtlx("mat", material)
    assert "<multiply" in xml
    parsed, _ = materialx.from_mtlx(xml)
    pbr = parsed["open_pbr"]
    assert pbr["base_color"] == {
        "image": "image/albedo",
        "colorspace": "srgb_texture",
        "factor": pytest.approx([0.6, 0.4, 0.2]),
    }
    assert pbr["specular_roughness"] == {"image": "image/mr", "component": "g", "factor": pytest.approx(0.5)}
    assert pbr["base_metalness"] == pytest.approx(0.0)
    assert pbr["emission_color"] == {
        "image": "image/emissive",
        "colorspace": "srgb_texture",
        "factor": pytest.approx([1.0, 0.5, 0.0]),
    }

    gltf, losses = materialx.translate_to_gltf_pbr(material)
    assert gltf["base_color"]["factor"] == pytest.approx([0.6, 0.4, 0.2])
    assert gltf["roughness"]["factor"] == pytest.approx(0.5)
    assert gltf["metallic"] == pytest.approx(0.0)
    assert gltf["emissive"]["factor"] == pytest.approx([1.0, 0.5, 0.0])
    assert gltf["emissive_strength"] == pytest.approx(0.5)
    assert losses == []


def test_validate_open_pbr_rejects_non_finite_scalars_colors_and_factors() -> None:
    errors = materialx.validate_open_pbr(
        {
            "specular_roughness": float("nan"),
            "base_metalness": {"image": "image/mr", "component": "b", "factor": float("inf")},
            "base_color": [0.5, float("-inf"), 0.2],
            "emission_color": {"image": "image/em", "factor": [1.0, float("nan"), 0.0]},
            "geometry_normal": {"image": "image/nrm", "scale": float("nan")},
        }
    )
    assert any("specular_roughness" in err for err in errors)
    assert any("base_metalness.factor" in err for err in errors)
    assert any("base_color" in err for err in errors)
    assert any("emission_color.factor" in err for err in errors)
    assert any("geometry_normal.scale" in err for err in errors)


def test_to_mtlx_respects_image_spaces_for_linear_and_srgb() -> None:
    material = {
        "open_pbr": {
            "base_color": {"image": "image/albedo_lin"},
            "specular_roughness": {"image": "image/rough_srgb", "component": "r"},
            "geometry_normal": {"image": "image/normal_srgb"},
        }
    }
    xml = materialx.to_mtlx(
        "cs_mat",
        material,
        image_spaces={
            "image/albedo_lin": "linear",
            "image/rough_srgb": "srgb",
            "image/normal_srgb": "srgb",
        },
    )
    parsed, _ = materialx.from_mtlx(xml)
    pbr = parsed["open_pbr"]
    assert pbr["base_color"]["colorspace"] == "lin_rec709"
    assert pbr["specular_roughness"]["colorspace"] == "srgb_texture"
    assert "colorspace" not in pbr["geometry_normal"]
