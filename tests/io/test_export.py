"""Tests for D1 export: GLB, VRM 1.0 (direct MToon), MaterialX `.mtlx`, and `map_for_export`."""

from __future__ import annotations

import base64
import json
import math
import shutil
import struct
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import expression, face, layer, rig, shading, skin, source
from kata.core.value import Data, Geometry, Image, Skeleton
from kata.kernels import materialx, native
from tests.algorithms.face_fixtures import face_mask
from tests.io.test_export_delivery import _bones, _skinned
from tests.io.test_external import _pmx_bytes

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.core.value import Value

TOOLS = Path(__file__).parents[2] / "tools"
VRM1_PROFILE = Path(__file__).parents[2] / "crates" / "kata-export" / "profiles" / "vrm1.json"

JOINTS: dict[str, tuple[str, str | None, list[float]]] = {
    "pelvis": ("Hips", None, [0.0, 1.0, 0.0]),
    "spine": ("Spine", "pelvis", [0.0, 0.2, 0.0]),
    "upper_chest": ("UpperChest", "spine", [0.0, 0.1, 0.0]),
    "head": ("Head", "spine", [0.0, 0.5, 0.0]),
    "upper_arm.L": ("UpperArm.L", "spine", [0.2, 0.4, 0.0]),
    "forearm.L": ("LowerArm.L", "upper_arm.L", [0.3, 0.0, 0.0]),
    "hand.L": ("Hand.L", "forearm.L", [0.3, 0.0, 0.0]),
    "upper_arm.R": ("UpperArm.R", "spine", [-0.2, 0.4, 0.0]),
    "forearm.R": ("LowerArm.R", "upper_arm.R", [-0.3, 0.0, 0.0]),
    "hand.R": ("Hand.R", "forearm.R", [-0.3, 0.0, 0.0]),
    "thigh.L": ("Thigh.L", "pelvis", [0.1, -0.05, 0.0]),
    "shin.L": ("Shin.L", "thigh.L", [0.0, -0.45, 0.0]),
    "foot.L": ("Foot.L", "shin.L", [0.0, -0.45, 0.0]),
    "thigh.R": ("Thigh.R", "pelvis", [-0.1, -0.05, 0.0]),
    "shin.R": ("Shin.R", "thigh.R", [0.0, -0.45, 0.0]),
    "foot.R": ("Foot.R", "shin.R", [0.0, -0.45, 0.0]),
}
BONES = {bone: joint for bone, (joint, _, _) in JOINTS.items() if bone != "upper_chest"}
META = {"name": "Synthetic", "authors": ["tests"]}


def _gltf_json(glb_bytes: bytes) -> dict[str, Any]:
    assert glb_bytes[:4] == b"glTF"
    (length,) = struct.unpack_from("<I", glb_bytes, 12)
    root: dict[str, Any] = json.loads(glb_bytes[20 : 20 + length])
    return root


def _validate_vrm(file: Path) -> dict[str, Any]:
    if not (TOOLS / "vrm-validator" / "node_modules" / "vrm-validator").is_dir():
        pytest.skip("the VRM validator is not installed: run `pixi run vrm-validator` first")
    node = shutil.which("node")
    assert node is not None, "node executable is required for vrm-validator"
    result = subprocess.run(  # noqa: S603
        [node, str(TOOLS / "vrm-validator" / "validate.mjs"), str(file)],
        capture_output=True,
        text=True,
        check=False,
    )
    report: dict[str, Any] = json.loads(result.stdout)
    assert result.returncode == 0, [m for m in report["issues"]["messages"] if m["severity"] == 0]
    return report


def _make_skeleton(joints: dict[str, tuple[str, str | None, list[float]]] = JOINTS) -> Skeleton:
    names = tuple(joint for joint, _, _ in joints.values())
    parents = np.array(
        [-1 if parent is None else list(joints).index(parent) for _, parent, _ in joints.values()],
        dtype=np.int32,
    )
    offsets = np.array([offset for _, _, offset in joints.values()], dtype=np.float32)
    world = offsets.copy()
    for index, parent in enumerate(parents):
        if parent >= 0:
            world[index] += world[parent]
    binds = np.tile(np.eye(4, dtype=np.float32), (len(names), 1, 1))
    binds[:, :3, 3] = -world
    count = len(names)
    return Skeleton(
        names,
        {
            "parent": parents,
            "translation": offsets,
            "rotation": np.tile([0.0, 0.0, 0.0, 1.0], (count, 1)).astype(np.float32),
            "scale": np.ones((count, 3), dtype=np.float32),
            "inverse_bind": binds,
            "inherit_scale": np.ones(count, dtype=bool),
            "follow": np.full(count, -1, dtype=np.int32),
        },
    )


def _humanoid_values(
    *,
    material_data: dict[str, Any] | None = None,
    include_helper: bool = False,
) -> dict[str, Value]:
    skeleton = _make_skeleton()
    head_idx = skeleton.names.index("Head")
    face = Geometry.polygons(
        [[0.0, 1.6, 0.0], [0.1, 1.6, 0.0], [0.0, 1.7, 0.0], [0.1, 1.7, 0.0]],
        [0, 1, 2, 2, 1, 3],
    ).replace(
        point={
            "skin_joint": np.tile([head_idx, 0, 0, 0], (4, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32),
            "morph/blink": np.tile([0.0, -0.01, 0.0], (4, 1)).astype(np.float32),
        },
        corner={"uv": np.array([[0, 0], [1, 0], [0, 1], [0, 1], [1, 0], [1, 1]], dtype=np.float32)},
        face={"material": np.array([0, 0], dtype=np.uint16), "region/scalp": np.array([True, False])},
        whole={"joints": list(skeleton.names), "materials": ("material/skin",)},
    )
    albedo = Image(np.array([[[220, 180, 160, 255]]], dtype=np.uint8), "srgb")
    shift_tex = Image(np.array([[[128, 128, 128, 255]]], dtype=np.uint8), "linear")
    mat = material_data or {
        "open_pbr": {
            "base_color": {"image": "image/albedo"},
            "specular_roughness": 0.6,
        },
        "kata_toon": {
            "shade_color": [0.6, 0.5, 0.5],
            "shading_shift": {"image": "image/shift", "scale": 0.5},
            "shading_toony": 0.8,
            "outline": {"mode": "hull", "width": 2.0, "unit": "world_mm", "color": [0.0, 0.0, 0.0]},
        },
        "draw": {"double_sided": True},
    }
    values: dict[str, Value] = {
        "skeleton": skeleton,
        "part/head/face": face,
        "material/skin": Data(mat),
        "image/albedo": albedo,
        "image/shift": shift_tex,
        "mapping": Data(
            {
                "bones": BONES,
                "expressions": {"eye.blink": [{"part": "part/head/face", "morph": "blink", "weight": 1.0}]},
            }
        ),
    }
    if include_helper:
        cage = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
            face={"material": np.array([0], dtype=np.uint16)},
            whole={"deliver": False, "materials": ("material/helper",)},
        )
        values["part/cage"] = cage
        values["material/helper"] = Data({"open_pbr": {"base_color": [1.0, 0.0, 1.0]}, "kata_toon": {}, "draw": {}})
    return values


def test_glb_round_trip_losses_defaults_and_deliver_skip(tmp_path: Path) -> None:
    values = _humanoid_values(
        material_data={
            "open_pbr": {
                "base_color": {"image": "image/albedo"},
                "specular_roughness": 0.5,
                "subsurface_weight": 0.4,
            },
            "kata_toon": {"shade_color": [0.6, 0.5, 0.5]},
            "draw": {
                "double_sided": True,
                "render_queue": 2,
                "depth_write": False,
                "stencil": {"ref": 1},
                "cast_shadow": False,
                "receive_shadow": True,
            },
        },
        include_helper=True,
    )
    values["drivers"] = Data({"UpperChest": {"source": "Spine", "weight": 0.5}})

    glb, report = kata.export(values, "gltf")
    assert set(report) == {"losses", "defaults", "warnings", "exported", "skipped", "manifest"}
    assert report["skipped"] == {"part/cage": "whole['deliver'] is False"}
    assert any("mapping: defaulted from values['mapping']" in d for d in report["defaults"])
    assert any("drivers: defaulted from values['drivers']" in d for d in report["defaults"])
    assert any(e["kind"] == "defaulted" and e["subject"] == "mapping" for e in report["manifest"])
    assert any(e["kind"] == "defaulted" and e["subject"] == "drivers" for e in report["manifest"])

    losses = "\n".join(report["losses"])
    for expected in (
        "subsurface",
        "kata_toon",
        "draw.render_queue",
        "draw.depth_write",
        "draw.stencil",
        "draw.cast_shadow",
        "draw.receive_shadow",
        "driver UpperChest",
        "mapping",
    ):
        assert expected in losses

    root = _gltf_json(glb)
    assert "extras" not in root
    assert "KATA_materials_toon" not in root.get("extensionsUsed", [])
    node_names = [node["name"] for node in root["nodes"]]
    assert "head.face" in node_names
    assert "cage" not in node_names

    out_path = tmp_path / "out.glb"
    out_path.write_bytes(glb)
    back, _ = kata.io.external.read(out_path)
    assert "part/head.face" in back
    assert "part/cage" not in back
    assert "material/skin" in back
    assert "image/albedo" in back
    reloaded = back["part/head.face"]
    assert isinstance(reloaded, Geometry)
    assert "morph/blink" in reloaded.point


def test_character_export_does_not_mutate_character_or_recipe(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2])
    mesh_asset = lib.add("mesh/tri", tri, kind="geometry", source="test", author="test", license="MIT")
    character = (
        kata.Character(lib)
        .apply(source.load, "part/tri", value=mesh_asset)
        .apply(shading.material_set, "material/base", open_pbr={"base_color": [0.8, 0.3, 0.2]})
        .apply(shading.assign_material, "part/tri", material="material/base")
    )
    steps_before = character.steps
    glb, report = kata.export(character, "gltf")
    assert glb[:4] == b"glTF"
    assert character.steps == steps_before
    assert report["skipped"] == {}


def test_slot_normalization_collision_raises() -> None:
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2])
    with pytest.raises(ValueError, match="collide"):
        kata.export_glb({"head/face": tri, "part/head.face": tri})


def test_multi_material_split_preserves_morphs_skin_and_uvs(tmp_path: Path) -> None:
    skeleton = _make_skeleton()
    head_idx = skeleton.names.index("Head")
    geo = Geometry.polygons(
        [[0.0, 1.6, 0.0], [0.1, 1.6, 0.0], [0.0, 1.7, 0.0], [0.1, 1.7, 0.0]],
        [0, 1, 2, 2, 1, 3],
    ).replace(
        point={
            "skin_joint": np.tile([head_idx, 0, 0, 0], (4, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32),
            "morph/smile": np.tile([0.0, 0.02, 0.0], (4, 1)).astype(np.float32),
        },
        corner={"uv": np.array([[0, 0], [1, 0], [0, 1], [0, 1], [1, 0], [1, 1]], dtype=np.float32)},
        face={"material": np.array([0, 1], dtype=np.uint16)},
        whole={"joints": list(skeleton.names), "materials": ("material/skin", "material/lip")},
    )
    values: dict[str, Value] = {
        "skeleton": skeleton,
        "part/head/face": geo,
        "material/skin": Data({"open_pbr": {"base_color": [0.9, 0.8, 0.7]}, "kata_toon": {}, "draw": {}}),
        "material/lip": Data({"open_pbr": {"base_color": [0.8, 0.3, 0.3]}, "kata_toon": {}, "draw": {}}),
    }
    mapping = {
        "bones": BONES,
        "expressions": {"happy": [{"part": "part/head/face", "morph": "smile", "weight": 1.0}]},
    }
    vrm, report = kata.export_vrm(values, meta=META, mapping=mapping)
    assert any(entry["kind"] == "converted" and "split multi-material" in entry["note"] for entry in report["manifest"])
    root = _gltf_json(vrm)
    names = {node["name"] for node in root["nodes"]}
    assert {"head.face.skin", "head.face.lip"} <= names
    happy_binds = root["extensions"]["VRMC_vrm"]["expressions"]["preset"]["happy"]["morphTargetBinds"]
    assert len(happy_binds) == 2

    out = tmp_path / "split.vrm"
    out.write_bytes(vrm)
    back, _ = kata.io.external.read(out)
    for part_slot in ("part/head.face.skin", "part/head.face.lip"):
        part = back[part_slot]
        assert isinstance(part, Geometry)
        assert "morph/smile" in part.point
        assert "skin_joint" in part.point
        assert "uv" in part.corner


def test_roughness_metallic_packing_srgb_decode_and_quantization(tmp_path: Path) -> None:
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        corner={"uv": np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)},
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/metal",)},
    )
    albedo_f32 = Image(np.array([[[0.5, 0.25, 0.75]]], dtype=np.float32), "srgb")
    rough_u16 = Image(np.array([[[32768, 0, 0, 65535]]], dtype=np.uint16), "linear")
    metal_srgb = Image(np.array([[[128, 0, 0, 255]]], dtype=np.uint8), "srgb")
    mat = Data(
        {
            "open_pbr": {
                "base_color": {"image": "image/albedo"},
                "specular_roughness": {"image": "image/rough", "component": "r"},
                "base_metalness": {"image": "image/metal", "component": "r"},
            },
            "kata_toon": {},
            "draw": {},
        }
    )
    glb, report = kata.export_glb(
        {
            "part/tri": tri,
            "material/metal": mat,
            "image/albedo": albedo_f32,
            "image/rough": rough_u16,
            "image/metal": metal_srgb,
        }
    )
    converted = [e["note"] for e in report["manifest"] if e["kind"] == "converted"]
    assert any("quantized float32 to uint8 RGBA" in note for note in converted)
    assert any("packed roughness/metallic" in note for note in converted)

    out = tmp_path / "packed.glb"
    out.write_bytes(glb)
    back, _ = kata.io.external.read(out)
    packed_slot = next(k for k in back if k.startswith("image/packed_mr"))
    packed = back[packed_slot]
    assert isinstance(packed, Image)
    assert packed.colorspace == "linear"
    # G = 0.5 -> 128; B = srgb_to_linear(128/255) ~= 0.21586 -> ~55.
    assert int(packed.pixels[0, 0, 1]) == 128
    assert abs(int(packed.pixels[0, 0, 2]) - 55) <= 1

    # Mismatched texture sizes drop metallicRoughnessTexture, record loss, and fall back to mean scalar factors
    # so a dielectric (metal=0) is never exported with metallicFactor=1.0.
    small_metal = Image(np.zeros((2, 2, 4), dtype=np.uint8), "linear")
    glb2, report2 = kata.export_glb(
        {
            "part/tri": tri,
            "material/metal": mat,
            "image/albedo": albedo_f32,
            "image/rough": rough_u16,
            "image/metal": small_metal,
        }
    )
    assert any("incompatible roughness and metallic" in loss for loss in report2["losses"])
    pbr2 = _gltf_json(glb2)["materials"][0]["pbrMetallicRoughness"]
    assert "metallicRoughnessTexture" not in pbr2
    assert pbr2["metallicFactor"] == pytest.approx(0.0)
    assert pbr2["roughnessFactor"] == pytest.approx(32768.0 / 65535.0, abs=1e-4)

    # Mismatched texcoords also preserve dielectric metalness safely.
    mat_mismatch_tc = Data(
        {
            "open_pbr": {
                "base_color": {"image": "image/albedo"},
                "specular_roughness": {"image": "image/rough", "component": "r", "texcoord": 0, "factor": 0.8},
                "base_metalness": {"image": "image/metal_zero", "component": "r", "texcoord": 1},
            },
            "kata_toon": {},
            "draw": {},
        }
    )
    zero_1x1 = Image(np.zeros((1, 1, 4), dtype=np.uint8), "linear")
    glb3, report3 = kata.export_glb(
        {
            "part/tri": tri,
            "material/metal": mat_mismatch_tc,
            "image/albedo": albedo_f32,
            "image/rough": rough_u16,
            "image/metal_zero": zero_1x1,
        }
    )
    assert any("incompatible roughness and metallic" in loss for loss in report3["losses"])
    pbr3 = _gltf_json(glb3)["materials"][0]["pbrMetallicRoughness"]
    assert "metallicRoughnessTexture" not in pbr3
    assert pbr3["metallicFactor"] == pytest.approx(0.0)
    assert pbr3["roughnessFactor"] == pytest.approx(0.8 * (32768.0 / 65535.0), abs=1e-4)


def test_export_mtlx_outputs_zero_config_open_pbr_and_reports_losses_and_defaults() -> None:
    values = _humanoid_values(include_helper=True)
    docs, report = kata.export(values, "mtlx", image_files={"image/albedo": "textures/albedo.png"})
    assert set(docs) == {"skin"}
    assert report["skipped"] == {"part/cage": "whole['deliver'] is False"}
    assert "kata_toon" not in docs["skin"]
    assert "open_pbr_surface" in docs["skin"]
    parsed, parse_report = materialx.from_mtlx(docs["skin"])
    assert parsed["open_pbr"]["specular_roughness"] == pytest.approx(0.6)
    assert parse_report["images"]["image/albedo"] == "textures/albedo.png"
    assert any("kata_toon.shade_color" in loss for loss in report["losses"])
    assert any("draw.double_sided" in loss for loss in report["losses"])
    assert report["defaults"] == []

    # Omitting image_files records a default for referenced open_pbr textures.
    docs_default, report_default = kata.export_mtlx(values)
    assert "skin" in docs_default
    assert any("image_files" in d for d in report_default["defaults"])


def test_map_for_export_gltf_and_vrm1_preview_transforms() -> None:
    values = _humanoid_values(
        material_data={
            "open_pbr": {
                "base_color": {"image": "image/albedo_f32"},
                "specular_roughness": 0.4,
                "subsurface_weight": 0.5,
            },
            "kata_toon": {
                "shade_color": [1.5, 0.4, -0.2],
                "ramp": {
                    "stops": [
                        {"at": -0.4, "color": "shade"},
                        {"at": 0.0, "color": "mid"},
                        {"at": 0.2, "color": "base"},
                    ],
                    "interpolation": "smooth",
                },
                "outline": {"mode": "hull", "width": 2.0, "unit": "world_mm"},
                "shadow_threshold": {"image": "image/shift"},
                "specular_band": {"width": 0.2},
            },
            "draw": {"double_sided": True, "render_queue": 20, "depth_write": True, "stencil": {"ref": 1}},
        },
        include_helper=True,
    )
    values["image/albedo_f32"] = Image(np.array([[[0.8, 0.6, 0.5]]], dtype=np.float32), "srgb")

    mapped_gltf, report_gltf = kata.map_for_export(values, "gltf")
    assert "part/cage" not in mapped_gltf
    assert report_gltf["skipped"] == {"part/cage": "whole['deliver'] is False"}
    skin_gltf = mapped_gltf["material/skin"]
    assert isinstance(skin_gltf, Data)
    assert skin_gltf.value["kata_toon"] == {}
    assert "render_queue" not in skin_gltf.value["draw"]
    assert skin_gltf.value["draw"]["double_sided"] is True
    albedo_out = mapped_gltf["image/albedo_f32"]
    assert isinstance(albedo_out, Image)
    assert albedo_out.pixels.dtype == np.uint8

    mapped_vrm, report_vrm = kata.map_for_export(values, "vrm1")
    assert "part/cage" not in mapped_vrm
    skin_vrm = mapped_vrm["material/skin"]
    assert isinstance(skin_vrm, Data)
    assert list(skin_vrm.value["kata_toon"]["shade_color"]) == pytest.approx([1.0, 0.4, 0.0])
    data, report = kata.export_vrm(values, meta=META)
    assert report_vrm == report
    mtoon = _gltf_json(data)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert skin_vrm.value["draw"]["render_queue"] == mtoon["renderQueueOffsetNumber"] == 0
    assert skin_vrm.value["draw"]["depth_write"] is True
    assert "stencil" not in skin_vrm.value["draw"]
    assert "shadow_threshold" not in skin_vrm.value["kata_toon"]
    assert "specular_band" not in skin_vrm.value["kata_toon"]
    assert any("fitted to its first and last stops" in w for w in report_vrm["warnings"])
    assert any("kata_toon.shadow_threshold" in loss for loss in report_vrm["losses"])
    assert any("kata_toon.specular_band" in loss for loss in report_vrm["losses"])
    assert not any("plain glTF PBR drops kata_toon" in loss for loss in report_vrm["losses"])


def test_vrm_direct_mtoon_mapping_clamping_ramp_and_errors(tmp_path: Path) -> None:
    values = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": {"image": "image/albedo"}, "specular_roughness": 0.5},
            "kata_toon": {
                "shade_color": [2.0, 0.5, -1.0],
                "shading_shift": {"image": "image/shift", "scale": 0.5},
                "ramp": {
                    "stops": [
                        {"at": -0.3, "color": "shade"},
                        {"at": 0.0, "color": "mid"},
                        {"at": 0.1, "color": "base"},
                    ],
                    "interpolation": "linear",
                },
                "gi_equalization": 0.25,
                "rim": {"color": [0.2, 0.3, 0.4], "lighting_mix": 0.5, "fresnel_power": 2.0, "lift": 0.1},
                "outline": {"mode": "hull", "width": 2.0, "unit": "world_mm", "color": [0.1, 0.1, 0.1]},
                "uv_animation": {"scroll_x": 0.5, "scroll_y": -0.25, "rotation": 0.1},
                "shadow_threshold": {"image": "image/shift"},
                "specular_band": {"sharpness": 0.8},
            },
            "draw": {"double_sided": True, "depth_write": False, "render_queue": 30, "stencil": {"ref": 2}},
        }
    )
    values["drivers"] = Data({"UpperChest": {"source": "Spine", "weight": 0.5}})
    vrm, report = kata.export(values, "vrm1", meta=META)

    root = _gltf_json(vrm)
    assert "KATA_materials_toon" not in root["extensionsUsed"]
    assert {"VRMC_vrm", "VRMC_materials_mtoon", "VRMC_node_constraint"} <= set(root["extensionsUsed"])
    mtoon = root["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon["specVersion"] == "1.0"
    assert mtoon["shadeColorFactor"] == pytest.approx([1.0, 0.5, 0.0])
    assert mtoon["renderQueueOffsetNumber"] == 0
    assert mtoon["transparentWithZWrite"] is False
    assert (mtoon["outlineWidthMode"], mtoon["outlineWidthFactor"]) == ("worldCoordinates", pytest.approx(0.002))
    assert mtoon["shadingShiftTexture"]["scale"] == pytest.approx(0.5)
    assert mtoon["giEqualizationFactor"] == pytest.approx(0.25)
    assert mtoon["parametricRimColorFactor"] == pytest.approx([0.2, 0.3, 0.4])
    assert mtoon["uvAnimationScrollXSpeedFactor"] == pytest.approx(0.5)

    assert not any("plain glTF PBR drops kata_toon" in loss for loss in report["losses"])
    assert any("kata_toon.shadow_threshold" in loss for loss in report["losses"])
    assert any("kata_toon.specular_band" in loss for loss in report["losses"])
    assert any("draw.stencil" in loss for loss in report["losses"])
    assert any(entry["kind"] == "suspect" and "ramp" in entry["note"] for entry in report["manifest"])

    # Humanoid, meta, hierarchy, scale, and profile validation errors.
    missing_bones = {bone: joint for bone, joint in BONES.items() if bone not in {"pelvis", "hand.L"}}
    with pytest.raises(ValueError, match=r"missing required vrm1 humanoid bones: pelvis \(hips\), hand\.L"):
        kata.export_vrm(values, meta=META, mapping={"bones": missing_bones})
    with pytest.raises(ValueError, match="meta needs authors"):
        kata.export_vrm(values, meta={"name": "only_name"})
    with pytest.raises(ValueError, match="meta needs name, authors"):
        kata.export(values, "vrm1")
    with pytest.raises(ValueError, match=r"meta\.authors must be a non-empty list of strings"):
        kata.export_vrm(values, meta={**META, "authors": "me"})
    swapped = {**BONES, "hand.L": "Hand.R", "hand.R": "Hand.L"}
    with pytest.raises(ValueError, match=r"must be below forearm\.L"):
        kata.export_vrm(values, meta=META, mapping={"bones": swapped})
    with pytest.raises(ValueError, match="built-in profiles: vrm1"):
        kata.export_vrm(values, meta=META, profile="vrm9")

    # Custom profile JSON Path works through `kata.export`.
    profile_data = json.loads(VRM1_PROFILE.read_text())
    for bone in profile_data["humanoid"]:
        bone["required"] |= bone["name"] == "chest"
    custom = tmp_path / "strict.json"
    custom.write_text(json.dumps(profile_data))
    with pytest.raises(ValueError, match=r"missing required vrm1 humanoid bones: chest \(chest\)"):
        kata.export(values, custom, meta=META)


@pytest.mark.external
def test_vrm_export_passes_the_vrm_validator(tmp_path: Path) -> None:
    values = _humanoid_values(include_helper=True)
    values["drivers"] = Data({"UpperChest": {"source": "Spine", "weight": 0.5}})
    data, report = kata.export(values, "vrm1", meta=META)

    vrm = tmp_path / "out.vrm"
    vrm.write_bytes(data)
    _validate_vrm(vrm)

    assert report["skipped"] == {"part/cage": "whole['deliver'] is False"}
    root = _gltf_json(data)
    assert "KATA_materials_toon" not in root["extensionsUsed"]
    assert {"VRMC_vrm", "VRMC_materials_mtoon", "VRMC_node_constraint"} <= set(root["extensionsUsed"])
    mtoon = root["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon["shadeColorFactor"] == pytest.approx([0.6, 0.5, 0.5])
    assert (mtoon["outlineWidthMode"], mtoon["outlineWidthFactor"]) == ("worldCoordinates", pytest.approx(0.002))
    assert mtoon["shadingShiftTexture"]["scale"] == pytest.approx(0.5)

    back, _ = kata.io.external.read(vrm)
    assert "part/head.face" in back
    assert "part/cage" not in back
    mapping = back["mapping"]
    assert isinstance(mapping, Data)
    assert mapping.value["bones"] == BONES
    assert "eye.blink" in mapping.value["expressions"]


def test_opacity_packing_preserves_base_factor_and_red_channel(tmp_path: Path) -> None:
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        corner={"uv": np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)},
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/glass",)},
    )
    mask = Image(np.array([[[128, 0, 0, 255]]], dtype=np.uint8), "linear")
    mat_const = Data(
        {
            "open_pbr": {
                "base_color": [0.5, 0.25, 0.75],
                "geometry_opacity": {"image": "image/mask"},
            },
            "kata_toon": {},
            "draw": {"alpha_mode": "blend"},
        }
    )
    glb, _ = kata.export_glb({"part/tri": tri, "material/glass": mat_const, "image/mask": mask})
    root = _gltf_json(glb)
    assert root["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([0.5, 0.25, 0.75, 1.0])
    out1 = tmp_path / "const_alpha.glb"
    out1.write_bytes(glb)
    back1, _ = kata.io.external.read(out1)
    packed_key = next(k for k in back1 if k.startswith("image/packed_albedo"))
    packed1 = back1[packed_key]
    assert isinstance(packed1, Image)
    # RGB stays white (255) so baseColorFactor is not squared; alpha takes the mask channel (128).
    assert packed1.pixels[0, 0].tolist() == [255, 255, 255, 128]

    # Same image without explicit component="a" reads red channel (64), not existing alpha (255).
    rgba = Image(np.array([[[64, 100, 150, 255]]], dtype=np.uint8), "linear")
    mat_same = Data(
        {
            "open_pbr": {
                "base_color": {"image": "image/rgba"},
                "geometry_opacity": {"image": "image/rgba"},
            },
            "kata_toon": {},
            "draw": {"alpha_mode": "blend"},
        }
    )
    glb2, _ = kata.export_glb({"part/tri": tri, "material/glass": mat_same, "image/rgba": rgba})
    out2 = tmp_path / "same_img_r_alpha.glb"
    out2.write_bytes(glb2)
    back2, _ = kata.io.external.read(out2)
    packed_key2 = next(k for k in back2 if k.startswith("image/packed_albedo"))
    packed2 = back2[packed_key2]
    assert isinstance(packed2, Image)
    assert int(packed2.pixels[0, 0, 3]) == 64


def test_split_subpath_does_not_clobber_later_geometry_slot() -> None:
    two_mat = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2, 0, 2, 3],
    ).replace(
        face={"material": np.array([0, 1], dtype=np.uint16)},
        whole={"materials": ("material/skin", "material/lip")},
    )
    existing = Geometry.polygons([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], [0, 1, 2]).replace(
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/skin",)},
    )
    values: dict[str, Value] = {
        "part/head": two_mat,
        "part/head/skin": existing,
        "material/skin": Data({"open_pbr": {"base_color": [0.9, 0.8, 0.7]}, "kata_toon": {}, "draw": {}}),
        "material/lip": Data({"open_pbr": {"base_color": [0.8, 0.3, 0.3]}, "kata_toon": {}, "draw": {}}),
    }
    glb, _ = kata.export_glb(values)
    node_names = {node["name"] for node in _gltf_json(glb)["nodes"]}
    assert node_names == {"head.skin", "head.skin_2", "head.lip"}


def test_out_of_range_weighted_skin_joint_raises() -> None:
    skeleton = _make_skeleton()
    bad_geo = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        point={
            "skin_joint": np.array([[5, 0, 0, 0]] * 3, dtype=np.uint16),
            "skin_weight": np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32),
        },
        whole={"joints": ["Hips"]},
    )
    with pytest.raises(ValueError, match="out of range"):
        kata.export_glb({"skeleton": skeleton, "part/bad": bad_geo})


def test_mtoon_ramp_and_shading_shift_are_order_independent() -> None:
    ramp = {
        "stops": [{"at": -0.2, "color": "shade"}, {"at": 0.4, "color": "base"}],
        "interpolation": "linear",
    }
    vals_a = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": [0.8, 0.7, 0.6]},
            "kata_toon": {"shading_shift": 0.1, "ramp": ramp},
            "draw": {},
        }
    )
    vals_b = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": [0.8, 0.7, 0.6]},
            "kata_toon": {"ramp": ramp, "shading_shift": 0.1},
            "draw": {},
        }
    )
    vrm_a, _ = kata.export_vrm(vals_a, meta=META)
    vrm_b, _ = kata.export_vrm(vals_b, meta=META)
    mtoon_a = _gltf_json(vrm_a)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    mtoon_b = _gltf_json(vrm_b)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon_a["shadingShiftFactor"] == pytest.approx(mtoon_b["shadingShiftFactor"])
    assert mtoon_a["shadingToonyFactor"] == pytest.approx(mtoon_b["shadingToonyFactor"])
    # -( -0.2 + 0.4 ) / 2 + 0.1 = 0.0
    assert mtoon_a["shadingShiftFactor"] == pytest.approx(0.0)


def test_gltf_factor_clamping_negative_texcoord_and_kernel_dtype_check() -> None:
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/clamped",)},
    )
    mat = Data(
        {
            "open_pbr": {
                "base_color": [1.5, -0.2, 0.5],
                "specular_roughness": 1.5,
                "base_metalness": -0.3,
            },
            "kata_toon": {},
            "draw": {"alpha_mode": "mask", "alpha_cutoff": -0.1},
        }
    )
    glb, report = kata.export_glb({"part/tri": tri, "material/clamped": mat})
    exported_mat = _gltf_json(glb)["materials"][0]
    pbr = exported_mat["pbrMetallicRoughness"]
    assert pbr["baseColorFactor"] == pytest.approx([1.0, 0.0, 0.5, 1.0])
    assert pbr["roughnessFactor"] == pytest.approx(1.0)
    assert pbr["metallicFactor"] == pytest.approx(0.0)
    assert exported_mat["alphaCutoff"] == pytest.approx(0.0)
    converted_notes = "\n".join(e["note"] for e in report["manifest"] if e["kind"] == "converted")
    for field in ("baseColorFactor", "metallicFactor", "alphaCutoff"):
        assert field in converted_notes

    # Negative texcoord is rejected for both open_pbr and kata_toon texture bindings.
    bad_tex = Image(np.zeros((1, 1, 4), dtype=np.uint8), "srgb")
    bad_mat = Data(
        {
            "open_pbr": {"base_color": {"image": "image/tex", "texcoord": -1}},
            "kata_toon": {},
            "draw": {},
        }
    )
    with pytest.raises(ValueError, match="texcoord"):
        kata.export_glb({"part/tri": tri, "material/clamped": bad_mat, "image/tex": bad_tex})

    bad_toon_vals = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": [0.8, 0.8, 0.8]},
            "kata_toon": {"shade_color": {"image": "image/albedo", "texcoord": -1}},
            "draw": {},
        }
    )
    with pytest.raises(ValueError, match="texcoord"):
        kata.export_vrm(bad_toon_vals, meta=META)

    # Native export kernel rejects non-uint8 images explicitly.
    bad_images: dict[str, Any] = {"bad": np.zeros((1, 1, 4), dtype=np.float32)}
    with pytest.raises(ValueError, match="uint8"):
        native.export_glb({}, {}, bad_images)


def _humanoid_with_spring_chain() -> tuple[dict[str, Value], dict[str, Any]]:
    joints = {
        **JOINTS,
        "chain_a": ("ChainA", "head", [0.0, -0.05, -0.1]),
        "chain_b": ("ChainB", "chain_a", [0.0, -0.1, 0.0]),
        "chain_c": ("ChainC", "chain_b", [0.0, -0.1, 0.0]),
    }
    values = _humanoid_values()
    skeleton = _make_skeleton(joints)
    head_idx = skeleton.names.index("Head")
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    values["skeleton"] = skeleton
    values["part/head/face"] = face.replace(
        point={"skin_joint": np.tile([head_idx, 0, 0, 0], (4, 1)).astype(np.uint16)},
        whole={"joints": list(skeleton.names)},
    )
    spring_bones: dict[str, Any] = {
        "colliders": {
            "head_sphere": {
                "joint": "Head",
                "shape": {"kind": "sphere", "offset": [0.0, 0.05, 0.0], "radius": 0.1},
            },
            "torso_capsule": {
                "joint": "Spine",
                "shape": {"kind": "capsule", "offset": [0.0, 0.0, 0.0], "radius": 0.12, "tail": [0.0, 0.25, 0.0]},
            },
        },
        "collider_groups": {
            "body": ["head_sphere", "torso_capsule"],
        },
        "springs": [
            {
                "name": "strand",
                "joints": [
                    {
                        "joint": "ChainA",
                        "hit_radius": 0.02,
                        "stiffness": 1.0,
                        "gravity_power": 0.2,
                        "gravity_dir": [0.0, -1.0, 0.0],
                        "drag_force": 0.4,
                    },
                    {
                        "joint": "ChainB",
                        "hit_radius": 0.02,
                        "stiffness": 1.0,
                        "gravity_power": 0.2,
                        "gravity_dir": [0.0, -1.0, 0.0],
                        "drag_force": 0.4,
                    },
                    {
                        "joint": "ChainC",
                        "hit_radius": 0.02,
                        "stiffness": 1.0,
                        "gravity_power": 0.2,
                        "gravity_dir": [0.0, -1.0, 0.0],
                        "drag_force": 0.4,
                    },
                ],
                "collider_groups": ["body"],
                "center": "Hips",
            }
        ],
    }
    return values, spring_bones


def test_vrm_and_glb_spring_bone_export_round_trip(tmp_path: Path) -> None:
    values, spring_bones = _humanoid_with_spring_chain()
    values["spring_bones"] = Data(spring_bones)

    vrm, report = kata.export(values, "vrm1", meta=META)
    assert any("spring_bones: defaulted from values['spring_bones']" in d for d in report["defaults"])
    assert any(e["kind"] == "converted" and e["subject"] == "spring_bones" for e in report["manifest"])
    assert not any(e["subject"] == "not written" and "springBone" in e["note"] for e in report["manifest"])

    root = _gltf_json(vrm)
    assert "VRMC_springBone" in root["extensionsUsed"]
    sb_ext = root["extensions"]["VRMC_springBone"]
    assert sb_ext["specVersion"] == "1.0"
    assert len(sb_ext["colliders"]) == 2
    assert len(sb_ext["colliderGroups"]) == 1
    assert len(sb_ext["springs"]) == 1
    assert sb_ext["springs"][0]["center"] == 0

    vrm_path = tmp_path / "spring.vrm"
    vrm_path.write_bytes(vrm)
    back, read_report = kata.io.external.read(vrm_path)
    assert not any("VRMC_springBone" in loss for loss in read_report["losses"])
    loaded_sb = back["spring_bones"]
    assert isinstance(loaded_sb, Data)
    assert len(loaded_sb.value["colliders"]) == 2
    assert "body" in loaded_sb.value["collider_groups"]
    assert loaded_sb.value["springs"][0]["name"] == "strand"
    assert [j["joint"] for j in loaded_sb.value["springs"][0]["joints"]] == ["ChainA", "ChainB", "ChainC"]
    assert loaded_sb.value["springs"][0]["center"] == "Hips"

    # GLB export also writes VRMC_springBone 1.0 cleanly and round-trips symmetrically.
    glb, glb_report = kata.export(values, "gltf")
    assert any(e["kind"] == "converted" and e["subject"] == "spring_bones" for e in glb_report["manifest"])
    glb_root = _gltf_json(glb)
    assert "VRMC_springBone" in glb_root.get("extensionsUsed", [])
    assert glb_root["extensions"]["VRMC_springBone"]["specVersion"] == "1.0"

    glb_path = tmp_path / "spring.glb"
    glb_path.write_bytes(glb)
    glb_back, glb_read_report = kata.io.external.read(glb_path)
    assert not any("VRMC_springBone" in loss for loss in glb_read_report["losses"])
    glb_sb = glb_back["spring_bones"]
    assert isinstance(glb_sb, Data)
    assert [j["joint"] for j in glb_sb.value["springs"][0]["joints"]] == ["ChainA", "ChainB", "ChainC"]

    # Explicit spring_bones kwarg validation errors.
    bad_center = {**spring_bones, "springs": [{**spring_bones["springs"][0], "center": "ChainB"}]}
    with pytest.raises(ValueError, match="center"):
        kata.export_vrm(values, meta=META, spring_bones=bad_center)


@pytest.mark.external
def test_vrm_spring_bone_passes_the_vrm_validator(tmp_path: Path) -> None:
    values, spring_bones = _humanoid_with_spring_chain()
    values["drivers"] = Data({"UpperChest": {"source": "Spine", "weight": 0.5}})
    values["spring_bones"] = Data(spring_bones)

    data, _ = kata.export(values, "vrm1", meta=META)
    vrm = tmp_path / "spring_valid.vrm"
    vrm.write_bytes(data)
    report = _validate_vrm(vrm)
    assert report["issues"]["numErrors"] == 0

    back, read_report = kata.io.external.read(vrm)
    assert not any("VRMC_springBone" in loss for loss in read_report["losses"])
    assert "spring_bones" in back
    assert "drivers" in back


def _glb_inverse_binds(blob: bytes) -> NDArray[np.float32]:
    (size,) = struct.unpack_from("<I", blob, 12)
    doc = json.loads(blob[20 : 20 + size])
    accessor = doc["accessors"][doc["skins"][0]["inverseBindMatrices"]]
    view = doc["bufferViews"][accessor["bufferView"]]
    offset = 28 + size + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    count = int(accessor["count"])
    raw = np.frombuffer(blob, dtype="<f4", count=count * 16, offset=offset).reshape(count, 16)
    return np.asarray(raw, dtype=np.float32)


def test_glb_export_canonicalizes_drifted_inverse_bind_row_and_rejects_non_affine() -> None:
    s = rig.append_chains(chains=[[("root", [0, 0, 0]), ("mid", [1, 0, 0])]])
    s = rig.pose_skeleton(
        s,
        turns={
            "root": {"axis": [1, 2, 3], "degrees": 2},
            "mid": {"axis": [2, 1, 0], "degrees": 2},
        },
        bake=True,
    )
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    tri = skin.skin_paint(tri, s, rows=[{"point": int(i), "weights": {"mid": 1.0}} for i in tri.point["id"]])
    blob, _ = kata.export_glb({"skeleton": s, "part/triangle": tri})
    expected = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32).view(np.uint32), (len(s.names), 1))
    exported = _glb_inverse_binds(blob).view(np.uint32)[:, [3, 7, 11, 15]]
    np.testing.assert_array_equal(exported, expected)

    drifted_binds = s.joint["inverse_bind"].copy()
    drifted_binds[0, 3] = [-0.0, 1e-7, -1e-7, 0.99999988]
    drifted_binds[1, 3] = [0.0, -0.0, 0.0, 1.0000001]
    drifted = Skeleton(s.names, dict(s.joint) | {"inverse_bind": drifted_binds})
    blob_drifted, _ = kata.export_glb({"skeleton": drifted, "part/triangle": tri})
    np.testing.assert_array_equal(_glb_inverse_binds(blob_drifted).view(np.uint32)[:, [3, 7, 11, 15]], expected)

    corrupt_binds = s.joint["inverse_bind"].copy()
    corrupt_binds[1, 3] = [0.0, 0.0, 0.5, 1.0]
    corrupt = Skeleton(s.names, dict(s.joint) | {"inverse_bind": corrupt_binds})
    with pytest.raises(ValueError, match="non-affine"):
        kata.export_glb({"skeleton": corrupt, "part/triangle": tri})


def _apose_arm_values() -> dict[str, Value]:
    apose_joints = dict(JOINTS)
    apose_joints["forearm.L"] = ("LowerArm.L", "upper_arm.L", [0.23, -0.19, 0.0])
    apose_joints["hand.L"] = ("Hand.L", "forearm.L", [0.23, -0.19, 0.0])
    apose_joints["forearm.R"] = ("LowerArm.R", "upper_arm.R", [-0.23, -0.19, 0.0])
    apose_joints["hand.R"] = ("Hand.R", "forearm.R", [-0.23, -0.19, 0.0])
    skeleton = _make_skeleton(apose_joints)

    spine_idx = skeleton.names.index("Spine")
    upper_idx = skeleton.names.index("UpperArm.L")
    shoulder = np.array([0.2, 1.6, 0.0], dtype=np.float32)
    elbow = np.array([0.43, 1.41, 0.0], dtype=np.float32)
    axis = (elbow - shoulder) / float(np.linalg.norm(elbow - shoulder))
    up = np.cross(axis, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    up /= float(np.linalg.norm(up))
    pts = np.array(
        [
            shoulder - axis * 0.1 - up * 0.05,
            shoulder - axis * 0.1 + up * 0.05,
            shoulder - up * 0.05,
            shoulder + up * 0.05,
            elbow - up * 0.05,
            elbow + up * 0.05,
        ],
        dtype=np.float32,
    )
    quads = np.array([[0, 2, 3, 1], [2, 4, 5, 3]], dtype=np.uint32)
    skin_j = np.array(
        [
            [spine_idx, 0, 0, 0],
            [spine_idx, 0, 0, 0],
            [spine_idx, upper_idx, 0, 0],
            [spine_idx, upper_idx, 0, 0],
            [upper_idx, 0, 0, 0],
            [upper_idx, 0, 0, 0],
        ],
        dtype=np.uint16,
    )
    skin_w = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    skewed_n = np.array([0.6, 0.0, 0.8], dtype=np.float32)
    skewed_n /= float(np.linalg.norm(skewed_n))
    arm = Geometry.polygons(pts, quads, 4).replace(
        point={"skin_joint": skin_j, "skin_weight": skin_w},
        corner={
            "normal": np.tile(skewed_n, (8, 1)).astype(np.float32),
            "uv": np.array([[0, 0], [0.5, 0], [0.5, 1], [0, 1], [0.5, 0], [1, 0], [1, 1], [0.5, 1]], dtype=np.float32),
        },
        face={"material": np.array([0, 0], dtype=np.uint16)},
        whole={"joints": list(skeleton.names), "materials": ("material/skin",)},
    )
    return {
        "skeleton": skeleton,
        "part/body/arm": arm,
        "material/skin": Data({"open_pbr": {"base_color": [0.9, 0.8, 0.7]}, "kata_toon": {}, "draw": {}}),
        "mapping": Data({"bones": BONES}),
    }


@pytest.mark.parametrize("already_inside", [False, True])
def test_vrm_preview_matches_split_turned_arm_and_spring_report(tmp_path: Path, *, already_inside: bool) -> None:
    values = _apose_arm_values()
    arm, rigging = values["part/body/arm"], values["skeleton"]
    assert isinstance(arm, Geometry)
    assert isinstance(rigging, Skeleton)
    values["skeleton"] = rig.append_chains(
        rigging,
        parent="Head",
        chains=[[("ChainA", [0.5, 1.7, 0]), ("ChainB", [0.5, 1.6, 0]), ("ChainC", [0.5, 1.5, 0])]],
    )
    values["part/body/arm"] = arm.replace(
        face={"material": [0, 1]}, whole={"materials": ["material/skin", "material/sleeve"]}
    )
    values["material/sleeve"] = values["material/skin"]
    _, springs = _humanoid_with_spring_chain()
    springs["colliders"] = {
        "elbow": {
            "joint": "UpperArm.L",
            "shape": {"kind": "sphere", "offset": [0.23, -0.19, 0.0], "radius": 0.25 if already_inside else 0.01},
        }
    }
    springs["collider_groups"] = {"body": ["elbow"]}
    values["spring_bones"] = Data(springs)
    c = kata.Character(kata.Library(tmp_path / "lib"))
    for slot, item in values.items():
        asset = c.library.add(slot, item, kind="test", source="test", author="test", license="MIT")
        c = c.apply(source.load, slot, value=asset)
    data, exported = kata.export_vrm(c, meta=META)
    overlap = next(line for line in exported["warnings"] if "rest-pose collider penetration" in line)
    assert "elbow" in overlap
    assert ("T-pose arm turn" in overlap) is not already_inside
    preview, report = kata.map_for_export(c, "vrm1")
    assert report == exported
    path = tmp_path / "arm.vrm"
    path.write_bytes(data)
    actual, _ = kata.io.external.read(path)
    bones, expected = preview["skeleton"], actual["skeleton"]
    assert isinstance(bones, Skeleton)
    assert isinstance(expected, Skeleton)
    np.testing.assert_allclose(rig.world_matrices(bones), rig.world_matrices(expected), atol=1e-6)
    assert not np.allclose(bones.joint["rotation"][: len(rigging.names)], rigging.joint["rotation"])
    assert "part/body/arm" not in preview
    for name in ("body.arm.skin", "body.arm.sleeve"):
        assert report["exported"][name] == "part/body/arm"
        shown, written = preview[f"part/{name}"], actual[f"part/{name}"]
        assert isinstance(shown, Geometry)
        assert isinstance(written, Geometry)
        np.testing.assert_allclose(shown.point["position"], written.point["position"], atol=1e-6)
        assert shown.whole["materials"] == written.whole["materials"]


def test_custom_rest_turn_of_a_leg_does_not_blame_the_arm(tmp_path: Path) -> None:
    values = _apose_arm_values()
    values["skeleton"] = rig.append_chains(
        values["skeleton"],
        parent="Head",
        chains=[[("ChainA", [0.55, 1.05, 0]), ("ChainB", [0.55, 0.95, 0]), ("ChainC", [0.55, 0.85, 0])]],
    )
    _, springs = _humanoid_with_spring_chain()
    springs["colliders"] = {
        "knee": {"joint": "Thigh.L", "shape": {"kind": "sphere", "offset": [0, -0.45, 0], "radius": 0.01}}
    }
    springs["collider_groups"] = {"body": ["knee"]}
    values["spring_bones"] = Data(springs)
    profile = json.loads(VRM1_PROFILE.read_text())
    profile["rest"]["aims"].append({"bone": "leftUpperLeg", "toward": "leftLowerLeg", "direction": [1, 0, 0]})
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(profile))
    _, report = kata.export_vrm(values, meta=META, profile=path)
    note = next(line for line in report["warnings"] if "introduced" in line and "knee" in line)
    assert "Thigh.L" in note
    assert "arm turn" not in note


def test_export_vrm_normals_recompute_policy_and_validation(tmp_path: Path) -> None:
    values = _apose_arm_values()
    vrm_tf, report_tf = kata.export_vrm(values, meta=META)
    vrm_rc, report_rc = kata.export_vrm(values, meta=META, normals="recompute")
    vrm_via_export, report_via_export = kata.export(values, "vrm1", meta=META, normals="recompute")
    assert vrm_rc == vrm_via_export
    assert report_rc == report_via_export

    assert not any(e["subject"] == "rest pose normals" for e in report_tf["manifest"])
    assert any(
        e["kind"] == "converted"
        and e["subject"] == "rest pose normals"
        and "recomputed smooth unit vertex normals" in e["note"]
        for e in report_rc["manifest"]
    )

    p_tf = tmp_path / "tf.vrm"
    p_rc = tmp_path / "rc.vrm"
    p_tf.write_bytes(vrm_tf)
    p_rc.write_bytes(vrm_rc)
    back_tf, _ = kata.io.external.read(p_tf)
    back_rc, _ = kata.io.external.read(p_rc)
    g_tf = back_tf["part/body.arm"]
    g_rc = back_rc["part/body.arm"]
    assert isinstance(g_tf, Geometry)
    assert isinstance(g_rc, Geometry)
    np.testing.assert_allclose(g_tf.point["position"], g_rc.point["position"], atol=1e-6)

    expected = shading.recompute_normals(g_rc, weld=True).corner["normal"]
    actual_rc = g_rc.corner["normal"]
    np.testing.assert_allclose(actual_rc, expected, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(actual_rc, axis=1), 1.0, atol=1e-5)
    assert float(np.linalg.norm(actual_rc - g_tf.corner["normal"], axis=1).max()) > 0.2

    tpose_values = _humanoid_values()
    _, tpose_report = kata.export_vrm(tpose_values, meta=META, normals="recompute")
    assert not any(e["subject"] == "rest pose normals" for e in tpose_report["manifest"])

    with pytest.raises(ValueError, match="unknown normals policy"):
        kata.export_vrm(values, meta=META, normals="smooth")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown normals policy"):
        native.export_vrm({}, {}, {}, {}, META, normals="bad")


def test_export_glb_and_vrm_map_lowercase_tangent_uv1_and_color(tmp_path: Path) -> None:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    n_corners = len(face.corner["point"])
    face = face.replace(
        corner={
            "normal": np.tile([0.0, 0.0, 1.0], (n_corners, 1)).astype(np.float32),
            "tangent": np.tile([2.0, 0.0, 0.0], (n_corners, 1)).astype(np.float32),
            "uv1": np.tile([0.25, 0.75], (n_corners, 1)).astype(np.float32),
            "color": np.tile([0.8, 0.4, 0.2, 1.0], (n_corners, 1)).astype(np.float32),
        }
    )
    values["part/head/face"] = face

    glb_bytes, glb_rep = kata.export_glb(values)
    part_losses = [loss for loss in glb_rep["losses"] if loss.startswith("part ")]
    assert not any("tangent" in loss or "uv1" in loss or "color" in loss for loss in part_losses), part_losses
    root = _gltf_json(glb_bytes)
    prim_attrs = root["meshes"][0]["primitives"][0]["attributes"]
    assert {"TANGENT", "TEXCOORD_1", "COLOR_0"} <= set(prim_attrs)

    vrm_bytes, vrm_rep = kata.export_vrm(values, meta=META)
    vrm_part_losses = [loss for loss in vrm_rep["losses"] if loss.startswith("part ")]
    assert not any("tangent" in loss or "uv1" in loss or "color" in loss for loss in vrm_part_losses), vrm_part_losses
    vrm_path = tmp_path / "attrs.vrm"
    vrm_path.write_bytes(vrm_bytes)
    _validate_vrm(vrm_path)


def test_export_glb_and_vrm_zero_weight_joints_buffer_view_targets_and_pbr_gating(tmp_path: Path) -> None:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    n_pts = len(face.point["id"])
    # Deliberately place nonzero joint indices in zero-weight slots; export must zero them (glTF 2.0 3.7.3.1).
    joints = np.tile([[3, 2, 1, 4]], (n_pts, 1)).astype(np.uint16)
    weights = np.tile([[1.0, 0.0, 0.0, 0.0]], (n_pts, 1)).astype(np.float32)
    values["part/head/face"] = face.replace(point={"skin_joint": joints, "skin_weight": weights})

    # Plain OpenPBR material must NOT emit spurious iridescence_thickness or thickness losses.
    values["material/skin"] = shading.material_set(open_pbr={"base_color": [0.7, 0.6, 0.5], "specular_roughness": 0.4})
    glb_bytes, glb_rep = kata.export_glb(values)
    assert not any("iridescence_thickness" in loss or "gltf_pbr.thickness" in loss for loss in glb_rep["losses"]), (
        glb_rep["losses"]
    )

    # Enabling thin_film_weight / transmission_weight still reports iridescence / transmission losses.
    values_ext = dict(values)
    values_ext["material/skin"] = shading.material_set(
        open_pbr={"base_color": [0.7, 0.6, 0.5], "thin_film_weight": 0.5, "transmission_weight": 0.5}
    )
    _, ext_rep = kata.export_glb(values_ext)
    assert any("gltf_pbr.iridescence" in loss for loss in ext_rep["losses"])
    assert any("gltf_pbr.transmission" in loss for loss in ext_rep["losses"])

    # Verify bufferView.target: 34962 on vertex/morph attribute views, 34963 on index views, omitted on IBM/image views.
    root = _gltf_json(glb_bytes)
    accessors = root["accessors"]
    views = root["bufferViews"]
    attr_views: set[int] = set()
    index_views: set[int] = set()
    for mesh_obj in root["meshes"]:
        for prim in mesh_obj["primitives"]:
            for acc_idx in prim["attributes"].values():
                attr_views.add(accessors[acc_idx]["bufferView"])
            for target in prim.get("targets", ()):
                for acc_idx in target.values():
                    attr_views.add(accessors[acc_idx]["bufferView"])
            if "indices" in prim:
                index_views.add(accessors[prim["indices"]]["bufferView"])
    ibm_views = {accessors[s["inverseBindMatrices"]]["bufferView"] for s in root.get("skins", ())}
    for idx in attr_views:
        assert views[idx].get("target") == 34962
    for idx in index_views:
        assert views[idx].get("target") == 34963
    for idx in ibm_views:
        assert "target" not in views[idx]

    # VRM validation must report 0 ACCESSOR_JOINTS_USED_ZERO_WEIGHT and 0 BUFFER_VIEW_TARGET_MISSING messages.
    vrm_bytes, _ = kata.export_vrm(values, meta=META)
    vrm_path = tmp_path / "clean_targets.vrm"
    vrm_path.write_bytes(vrm_bytes)
    vrm_report = _validate_vrm(vrm_path)
    codes = {msg["code"] for msg in vrm_report["issues"]["messages"]}
    assert "ACCESSOR_JOINTS_USED_ZERO_WEIGHT" not in codes
    assert "BUFFER_VIEW_TARGET_MISSING" not in codes


def test_remap_skin_joints_validates_shapes_and_preserves_1d() -> None:
    from kata.io.export.geometry import _remap_skin_joints  # noqa: PLC0415

    values = _humanoid_values()
    skeleton = values["skeleton"]
    assert isinstance(skeleton, Skeleton)
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2])

    # 1D skin_joint with matching 1D or (N, 1) skin_weight preserves 1D shape without broadcasting to (N, N).
    for weights in (
        np.array([1.0, 0.0, 1.0], dtype=np.float32),
        np.array([[1.0], [0.0], [1.0]], dtype=np.float32),
    ):
        g_1d = tri.replace(point={"skin_joint": np.array([2, 3, 1], dtype=np.uint16), "skin_weight": weights})
        cleaned = _remap_skin_joints(g_1d, skeleton, "part/tri")
        assert cleaned.point["skin_joint"].shape == (3,)
        np.testing.assert_array_equal(cleaned.point["skin_joint"], np.array([2, 0, 1], dtype=np.uint16))

        # Remapping against a local joint palette also preserves 1D shape.
        g_local = g_1d.replace(whole={"joints": (skeleton.names[1], skeleton.names[0], skeleton.names[2], "unused")})
        remapped = _remap_skin_joints(g_local, skeleton, "part/tri")
        assert remapped.point["skin_joint"].shape == (3,)
        np.testing.assert_array_equal(remapped.point["skin_joint"], np.array([2, 0, 0], dtype=np.uint16))

    # (N, 1) skin_joint with 1D (N,) skin_weight preserves (N, 1) without broadcasting to (N, N).
    g_col = tri.replace(
        point={
            "skin_joint": np.array([[2], [3], [1]], dtype=np.uint16),
            "skin_weight": np.array([1.0, 0.0, 1.0], dtype=np.float32),
        }
    )
    cleaned_col = _remap_skin_joints(g_col, skeleton, "part/tri")
    assert cleaned_col.point["skin_joint"].shape == (3, 1)
    np.testing.assert_array_equal(cleaned_col.point["skin_joint"], np.array([[2], [0], [1]], dtype=np.uint16))

    # Mismatched influence counts raise a clear ValueError instead of broadcasting.
    for bad_j, bad_w in (
        (np.zeros((3, 2), dtype=np.uint16), np.ones((3, 1), dtype=np.float32)),
        (np.zeros((3, 2), dtype=np.uint16), np.ones((3,), dtype=np.float32)),
        (np.zeros((3,), dtype=np.uint16), np.ones((3, 2), dtype=np.float32)),
    ):
        bad_geo = tri.replace(point={"skin_joint": bad_j, "skin_weight": bad_w})
        with pytest.raises(ValueError, match="skin_joint shape"):
            _remap_skin_joints(bad_geo, skeleton, "part/bad")


def _values_with_dual_normals() -> tuple[dict[str, Value], NDArray[np.float32], NDArray[np.float32]]:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    n_pts, n_corners = len(face.point["id"]), len(face.corner["point"])
    geo_n = np.tile([[0.0, 0.0, 1.0]], (n_corners, 1)).astype(np.float32)
    shading_n = np.tile([[0.0, 1.0, 0.0]], (n_corners, 1)).astype(np.float32)
    values["part/head/face"] = face.replace(
        point={
            "outline_normal": np.tile([[1.0, 0.0, 0.0]], (n_pts, 1)).astype(np.float32),
            "outline_width": np.linspace(1.0, 0.0, n_pts, dtype=np.float32),
            "outline_z": np.linspace(-0.003, 0.005, n_pts, dtype=np.float32),
        },
        corner={"normal": geo_n, "shading_normal": shading_n},
    )
    return values, geo_n, shading_n


def test_export_glb_and_vrm_dual_stream_normals_and_outline_attributes(tmp_path: Path) -> None:
    values, geo_n, shading_n = _values_with_dual_normals()

    glb_baked, rep_baked = kata.export_glb(values)
    root_baked = _gltf_json(glb_baked)
    attrs_baked = root_baked["meshes"][0]["primitives"][0]["attributes"]
    assert "NORMAL" in attrs_baked
    assert "_SHADING_NORMAL" not in attrs_baked
    assert root_baked["accessors"][attrs_baked["_OUTLINE_NORMAL"]]["type"] == "VEC3"
    assert root_baked["accessors"][attrs_baked["_OUTLINE_WIDTH"]]["type"] == "SCALAR"
    assert root_baked["accessors"][attrs_baked["_OUTLINE_Z"]]["type"] == "SCALAR"
    assert any("bake_to_normal" in e["note"] for e in rep_baked["manifest"])
    assert any("three-vrm" in e["note"] and "_OUTLINE_NORMAL" in e["note"] for e in rep_baked["manifest"])

    baked_path = tmp_path / "baked.glb"
    baked_path.write_bytes(glb_baked)
    reloaded_baked = kata.io.external.read(baked_path)[0]["part/head.face"]
    assert isinstance(reloaded_baked, Geometry)
    np.testing.assert_allclose(reloaded_baked.corner["normal"], shading_n, atol=1e-5)

    glb_kept, rep_kept = kata.export_glb(values, shading_normals="keep")
    root_kept = _gltf_json(glb_kept)
    attrs_kept = root_kept["meshes"][0]["primitives"][0]["attributes"]
    assert root_kept["accessors"][attrs_kept["_SHADING_NORMAL"]]["type"] == "VEC3"
    assert {"_OUTLINE_NORMAL", "_OUTLINE_WIDTH", "_OUTLINE_Z"} <= set(attrs_kept)
    assert any("_SHADING_NORMAL" in e["note"] for e in rep_kept["manifest"])

    kept_path = tmp_path / "kept.glb"
    kept_path.write_bytes(glb_kept)
    reloaded_kept = kata.io.external.read(kept_path)[0]["part/head.face"]
    assert isinstance(reloaded_kept, Geometry)
    np.testing.assert_allclose(reloaded_kept.corner["normal"], geo_n, atol=1e-5)

    vrm_baked, vrm_rep_baked = kata.export_vrm(values, meta=META, shading_normals="bake_to_normal")
    vrm_kept, vrm_rep_kept = kata.export_vrm(values, meta=META, shading_normals="keep")
    vrm_attrs_baked = _gltf_json(vrm_baked)["meshes"][0]["primitives"][0]["attributes"]
    assert "_SHADING_NORMAL" not in vrm_attrs_baked
    assert {"_OUTLINE_NORMAL", "_OUTLINE_WIDTH", "_OUTLINE_Z"} <= set(vrm_attrs_baked)
    assert "_SHADING_NORMAL" in _gltf_json(vrm_kept)["meshes"][0]["primitives"][0]["attributes"]
    assert any("bake_to_normal" in e["note"] for e in vrm_rep_baked["manifest"])
    assert any("_SHADING_NORMAL" in e["note"] for e in vrm_rep_kept["manifest"])

    vrm_path = tmp_path / "baked.vrm"
    vrm_path.write_bytes(vrm_baked)
    _validate_vrm(vrm_path)
    reloaded_vrm = kata.io.external.read(vrm_path)[0]["part/head.face"]
    assert isinstance(reloaded_vrm, Geometry)
    np.testing.assert_allclose(reloaded_vrm.corner["normal"], shading_n, atol=1e-5)

    with pytest.raises(ValueError, match="shading_normals"):
        kata.export_glb(values, shading_normals="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shading_normals"):
        kata.export_vrm(values, meta=META, shading_normals="invalid")  # type: ignore[arg-type]


def test_export_multi_uv_primary_and_coat_shells_preserve_dual_streams(tmp_path: Path) -> None:
    values = _humanoid_values()
    skeleton = values["skeleton"]
    assert isinstance(skeleton, Skeleton)
    head_idx = skeleton.names.index("Head")

    def _make_shell(z_offset: float, mat_slot: str) -> Geometry:
        pts = np.array(
            [
                [-0.08, 1.62, z_offset],
                [0.08, 1.62, z_offset],
                [0.08, 1.78, z_offset],
                [-0.08, 1.78, z_offset],
            ],
            dtype=np.float32,
        )
        uv0 = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        uv1 = np.array([[0.1, 0.2], [0.9, 0.2], [0.9, 0.8], [0.1, 0.8]], dtype=np.float32)
        g = Geometry.polygons(pts, [0, 1, 2, 3], 4).replace(
            point={
                "skin_joint": np.tile([head_idx, 0, 0, 0], (4, 1)).astype(np.uint16),
                "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32),
            },
            corner={"uv": uv0, "uv1": uv1},
            face={"material": np.array([0], dtype=np.uint16)},
            whole={"joints": list(skeleton.names), "materials": (mat_slot,)},
        )
        g = shading.recompute_normals(g)
        g, _ = shading.transfer_proxy_normals(
            g,
            radial_center=[0.0, 1.70, 0.0],
            radial_axes=[0.12, 0.14, 0.12],
            min_dot=-0.1,
            min_dot_softness=0.2,
            transfer_flow=True,
        )
        out = shading.outline_normals(g, widths=[1.0, 1.0, 0.2, 0.2], z_offsets=[0.0, 0.0, -0.002, 0.003])
        assert isinstance(out, Geometry)
        return out

    primary = _make_shell(0.10, "material/shell_main")
    coat = _make_shell(0.105, "material/shell_coat")
    # Both shells keep both UV0 and UV1 intact alongside transferred shading_normal, flow, and outline columns.
    for shell in (primary, coat):
        assert {"uv", "uv1", "normal", "shading_normal", "flow"} <= set(shell.corner)
        assert {"outline_normal", "outline_width", "outline_z"} <= set(shell.point)

    values["part/shell/main"] = primary
    values["part/shell/coat"] = coat
    values["material/shell_main"] = Data(
        {
            "open_pbr": {"base_color": [0.3, 0.3, 0.4], "specular_roughness": 0.5},
            "kata_toon": {"shade_color": [0.15, 0.15, 0.2]},
            "draw": {"double_sided": True},
        }
    )
    values["material/shell_coat"] = Data(
        {
            "open_pbr": {"base_color": [0.4, 0.4, 0.5], "geometry_opacity": 0.45},
            "kata_toon": {"shade_color": [0.2, 0.2, 0.3]},
            "draw": {"alpha_mode": "blend", "double_sided": True},
        }
    )

    for mode in ("bake_to_normal", "keep"):
        glb_bytes, _ = kata.export_glb(values, shading_normals=mode)
        vrm_bytes, _ = kata.export_vrm(values, meta=META, shading_normals=mode)
        for label, blob in (("glb", glb_bytes), ("vrm", vrm_bytes)):
            root = _gltf_json(blob)
            by_name = {mesh["name"]: mesh["primitives"][0]["attributes"] for mesh in root["meshes"]}
            for part_name in ("shell.main", "shell.coat"):
                attrs = by_name[part_name]
                required = {
                    "TEXCOORD_0",
                    "TEXCOORD_1",
                    "NORMAL",
                    "_OUTLINE_NORMAL",
                    "_OUTLINE_WIDTH",
                    "_OUTLINE_Z",
                    "_FLOW",
                }
                assert required <= set(attrs), (label, mode, part_name)
                assert root["accessors"][attrs["_OUTLINE_Z"]]["type"] == "SCALAR"
                assert root["accessors"][attrs["_FLOW"]]["type"] == "VEC2"
                assert root["accessors"][attrs["_FLOW"]]["componentType"] == 5126
                if mode == "keep":
                    assert "_SHADING_NORMAL" in attrs, (label, mode, part_name)
                else:
                    assert "_SHADING_NORMAL" not in attrs, (label, mode, part_name)

        # Read back VRM and verify both UV sets and exported NORMAL match on primary and coat shells.
        out_path = tmp_path / f"shells_{mode}.vrm"
        out_path.write_bytes(vrm_bytes)
        _validate_vrm(out_path)
        reloaded, _ = kata.io.external.read(out_path)
        for part_slot, src_shell in (("part/shell.main", primary), ("part/shell.coat", coat)):
            back = reloaded[part_slot]
            assert isinstance(back, Geometry)
            assert "uv" in back.corner
            assert "uv1" in back.corner
            expected_n = src_shell.corner["shading_normal"] if mode == "bake_to_normal" else src_shell.corner["normal"]
            # Quad splits into two triangles [0,1,2] and [0,2,3] -> 6 corners indexing [0,1,2,0,2,3].
            np.testing.assert_allclose(back.corner["normal"], expected_n[[0, 1, 2, 0, 2, 3]], atol=1e-5)
            np.testing.assert_allclose(back.corner["uv1"], src_shell.corner["uv1"][[0, 1, 2, 0, 2, 3]], atol=1e-5)


def test_export_glb_and_vrm_native_flow_attribute(tmp_path: Path) -> None:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    n_corners = len(face.corner["point"])
    flow = np.array(
        [[0.0, 1.0], [0.6, 0.8], [1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [-0.8, 0.6]][:n_corners],
        dtype=np.float32,
    )
    values["part/head/face"] = face.replace(corner={"flow": flow})

    glb_bytes, glb_rep = kata.export_glb(values)
    glb_root = _gltf_json(glb_bytes)
    glb_attrs = glb_root["meshes"][0]["primitives"][0]["attributes"]
    assert "_FLOW" in glb_attrs
    flow_acc = glb_root["accessors"][glb_attrs["_FLOW"]]
    assert flow_acc["type"] == "VEC2"
    assert flow_acc["componentType"] == 5126
    assert any(e["kind"] == "converted" and "_FLOW (VEC2)" in e["note"] for e in glb_rep["manifest"])
    assert not any("attributes: flow" in loss or ", flow" in loss for loss in glb_rep["losses"])

    vrm_bytes, vrm_rep = kata.export_vrm(values, meta=META)
    vrm_root = _gltf_json(vrm_bytes)
    vrm_attrs = vrm_root["meshes"][0]["primitives"][0]["attributes"]
    assert "_FLOW" in vrm_attrs
    assert vrm_root["accessors"][vrm_attrs["_FLOW"]]["type"] == "VEC2"
    assert any(e["kind"] == "converted" and "_FLOW (VEC2)" in e["note"] for e in vrm_rep["manifest"])

    vrm_path = tmp_path / "flow.vrm"
    vrm_path.write_bytes(vrm_bytes)
    vrm_val = _validate_vrm(vrm_path)
    assert vrm_val["issues"]["numErrors"] == 0

    reloaded, _ = kata.io.external.read(vrm_path)
    back = reloaded["part/head.face"]
    assert isinstance(back, Geometry)
    assert "flow" in back.corner
    assert back.corner["flow"].shape[1] == 2
    assert np.isfinite(back.corner["flow"]).all()
    # Every exported corner flow vector survives intact on its canonical corner attribute.
    exported_rows = {tuple(np.round(row, 4)) for row in back.corner["flow"].tolist()}
    expected_rows = {tuple(np.round(row, 4)) for row in flow.tolist()}
    assert expected_rows <= exported_rows


def test_normals_of_no_length_leave_as_unit_ones_and_are_told() -> None:
    # The tip of a stroke that runs out in a point has faces without area, and no normal of its own.
    sheet = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]], [0, 1, 2, 1, 3, 3])
    normals = np.array([[0, 0.6, 0.8]] * 3 + [[0, 0, 0]] * 3, np.float32)
    glb, report = kata.export_glb({"part/lash": sheet.replace(corner={"normal": normals})})
    size = struct.unpack("<I", glb[12:16])[0]
    primitive = json.loads(glb[20 : 20 + size])["meshes"][0]["primitives"][0]
    written = _read_glb_accessor_vec(glb, primitive["attributes"]["NORMAL"])
    np.testing.assert_allclose(np.linalg.norm(written, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(np.unique(written, axis=0), [[0.0, 0.0, 1.0], [0.0, 0.6, 0.8]], atol=1e-6)
    assert any("normals of no length" in line for line in report["defaults"])


def test_export_glb_and_vrm_skip_faceless_curves_without_zero_count_accessors(tmp_path: Path) -> None:
    values = _humanoid_values()
    curves = Geometry(
        point={
            "id": np.array([0, 1, 2], dtype=np.uint64),
            "position": np.array([[0.0, 1.6, 0.0], [0.0, 1.5, 0.02], [0.0, 1.4, 0.04]], dtype=np.float32),
            "curve_width": np.array([0.02, 0.015, 0.008], dtype=np.float32),
        },
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
        edge={"point": np.array([[0, 1], [1, 2]], dtype=np.uint32)},
    )
    values["part/guides"] = curves

    glb_bytes, glb_rep = kata.export_glb(values)
    assert any(
        e["kind"] == "dropped" and e["subject"] == "part guides" and "faceless" in e["note"]
        for e in glb_rep["manifest"]
    )
    glb_root = _gltf_json(glb_bytes)
    for acc in glb_root.get("accessors", []):
        assert acc["count"] >= 1
    for bv in glb_root.get("bufferViews", []):
        assert bv["byteLength"] >= 1

    vrm_bytes, vrm_rep = kata.export_vrm(values, meta=META)
    assert any(
        e["kind"] == "dropped" and e["subject"] == "part guides" and "faceless" in e["note"]
        for e in vrm_rep["manifest"]
    )
    vrm_root = _gltf_json(vrm_bytes)
    for acc in vrm_root.get("accessors", []):
        assert acc["count"] >= 1
    for bv in vrm_root.get("bufferViews", []):
        assert bv["byteLength"] >= 1

    vrm_path = tmp_path / "with_faceless_curves.vrm"
    vrm_path.write_bytes(vrm_bytes)
    vrm_val = _validate_vrm(vrm_path)
    assert vrm_val["issues"]["numErrors"] == 0


def test_export_vrm_spring_manifest_diagnostics_missing_center_and_tpose_penetration() -> None:
    values = _humanoid_values()
    base_skel = values["skeleton"]
    assert isinstance(base_skel, Skeleton)
    # Add a 4-joint spring chain attached to Head whose tail penetrates a collider placed on Head.
    extended = rig.append_chains(
        base_skel,
        parent="Head",
        chains=[
            [
                ("Chain0", [0.0, 1.70, 0.02]),
                ("Chain1", [0.0, 1.65, 0.02]),
                ("Chain2", [0.0, 1.60, 0.02]),
                ("Chain3", [0.0, 1.55, 0.02]),
            ]
        ],
    )
    values["skeleton"] = extended
    values["spring_bones"] = Data(
        {
            "colliders": {
                "head_sphere": {
                    "joint": "Head",
                    "shape": {"kind": "sphere", "offset": [0.0, 0.0, 0.0], "radius": 0.12},
                }
            },
            "collider_groups": {"head": ["head_sphere"]},
            "springs": [
                {
                    "name": "long_strand",
                    "joints": [
                        {
                            "joint": jname,
                            "hit_radius": 0.02,
                            "stiffness": 1.0,
                            "gravity_power": 0.2,
                            "gravity_dir": [0.0, -1.0, 0.0],
                            "drag_force": 0.4,
                        }
                        for jname in ("Chain0", "Chain1", "Chain2", "Chain3")
                    ],
                    "collider_groups": ["head"],
                    "center": None,
                }
            ],
        }
    )

    _, vrm_rep = kata.export_vrm(values, meta=META)
    sb_entries = [e for e in vrm_rep["manifest"] if e["subject"] == "spring_bones" and e["kind"] == "converted"]
    assert len(sb_entries) == 1
    diag = sb_entries[0]["diagnostics"]
    assert diag["active_spring_joints"] == 3
    assert diag["collider_count"] == 1
    assert diag["collision_pairs"] == 3
    assert diag["initial_penetrations"] >= 1

    suspects = [e["note"] for e in vrm_rep["manifest"] if e["subject"] == "spring_bones" and e["kind"] == "suspect"]
    assert any("without a center reference joint" in note for note in suspects)
    assert any("rest-pose collider penetration" in note for note in suspects)


def test_vrm_mtoon_textured_rim_emits_parametric_rim_color_factor() -> None:
    rim_img = Image(np.full((2, 2, 4), [200, 150, 255, 255], dtype=np.uint8), "srgb")

    # Case 1: rim.color is textured without explicit factor -> emits white [1, 1, 1] instead of black default.
    vals_color_tex = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": {"image": "image/albedo"}},
            "kata_toon": {"rim": {"color": {"image": "image/rim"}}},
            "draw": {},
        }
    )
    vals_color_tex["image/rim"] = rim_img
    vrm1, _ = kata.export_vrm(vals_color_tex, meta=META)
    mtoon1 = _gltf_json(vrm1)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert "rimMultiplyTexture" in mtoon1
    assert mtoon1["parametricRimColorFactor"] == pytest.approx([1.0, 1.0, 1.0])

    # Case 2: rim.color is textured with explicit factor -> preserves exact factor.
    vals_factor = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": {"image": "image/albedo"}},
            "kata_toon": {"rim": {"color": {"image": "image/rim", "factor": [0.8, 0.4, 0.2]}}},
            "draw": {},
        }
    )
    vals_factor["image/rim"] = rim_img
    vrm2, _ = kata.export_vrm(vals_factor, meta=META)
    mtoon2 = _gltf_json(vrm2)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert "rimMultiplyTexture" in mtoon2
    assert mtoon2["parametricRimColorFactor"] == pytest.approx([0.8, 0.4, 0.2])


def test_glb_and_vrm_roundtrip_preserves_canonical_shading_and_outline_attributes(tmp_path: Path) -> None:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    n_pts = len(face.point["id"])
    n_corners = len(face.corner["point"])
    values["part/head/face"] = face.replace(
        point={
            "outline_normal": np.tile([[0.0, 0.0, 1.0]], (n_pts, 1)).astype(np.float32),
            "outline_width": np.linspace(0.2, 1.0, n_pts, dtype=np.float32),
            "outline_z": np.linspace(-0.002, 0.002, n_pts, dtype=np.float32),
        },
        corner={
            "flow": np.tile([[0.6, 0.8]], (n_corners, 1)).astype(np.float32),
            "shading_normal": np.tile([[0.0, 1.0, 0.0]], (n_corners, 1)).astype(np.float32),
        },
    )

    glb_bytes, _ = kata.export_glb(values, shading_normals="keep")
    vrm_bytes, _ = kata.export_vrm(values, meta=META, shading_normals="keep")

    for name, raw in (("roundtrip.glb", glb_bytes), ("roundtrip.vrm", vrm_bytes)):
        out_path = tmp_path / name
        out_path.write_bytes(raw)
        reloaded, _ = kata.io.external.read(out_path)
        back = reloaded["part/head.face"]
        assert isinstance(back, Geometry)
        for pt_attr in ("outline_normal", "outline_width", "outline_z"):
            assert pt_attr in back.point, (name, pt_attr)
            assert f"_{pt_attr.upper()}" not in back.point
        for c_attr in ("flow", "shading_normal"):
            assert c_attr in back.corner, (name, c_attr)
            assert f"_{c_attr.upper()}" not in back.point
        np.testing.assert_allclose(back.corner["flow"], np.tile([[0.6, 0.8]], (n_corners, 1)), atol=1e-5)
        np.testing.assert_allclose(back.corner["shading_normal"], np.tile([[0.0, 1.0, 0.0]], (n_corners, 1)), atol=1e-5)
        assert float(back.point["outline_width"].min()) == pytest.approx(0.2, abs=1e-5)
        assert float(back.point["outline_width"].max()) == pytest.approx(1.0, abs=1e-5)
        assert float(back.point["outline_z"].min()) == pytest.approx(-0.002, abs=1e-5)
        assert float(back.point["outline_z"].max()) == pytest.approx(0.002, abs=1e-5)


def _read_glb_accessor_vec(blob: bytes, acc_idx: int) -> NDArray[np.float32]:
    (json_len,) = struct.unpack_from("<I", blob, 12)
    doc = json.loads(blob[20 : 20 + json_len])
    acc = doc["accessors"][acc_idx]
    view = doc["bufferViews"][acc["bufferView"]]
    widths = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    width = widths[acc["type"]]
    offset = 28 + json_len + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    raw = np.frombuffer(blob, dtype="<f4", count=int(acc["count"]) * width, offset=offset)
    return np.asarray(raw.reshape(int(acc["count"]), width), dtype=np.float32)


def test_unified_colorspace_across_gltf_usd_and_mtlx(tmp_path: Path) -> None:
    from pxr import Usd, UsdShade  # noqa: PLC0415

    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        corner={"uv": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)},
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/cs",)},
    )
    linear_albedo = Image(np.full((2, 2, 4), [128, 128, 128, 255], dtype=np.uint8), "linear")
    srgb_rough = Image(np.full((2, 2, 4), [128, 128, 128, 255], dtype=np.uint8), "srgb")
    srgb_normal = Image(np.full((2, 2, 4), [128, 128, 255, 255], dtype=np.uint8), "srgb")
    mat = Data(
        {
            "open_pbr": {
                "base_color": {"image": "image/albedo_lin"},
                "specular_roughness": {"image": "image/rough_srgb", "component": "r"},
                "geometry_normal": {"image": "image/normal_srgb"},
            },
            "kata_toon": {},
            "draw": {},
        }
    )
    values: dict[str, Value] = {
        "part/tri": tri,
        "material/cs": mat,
        "image/albedo_lin": linear_albedo,
        "image/rough_srgb": srgb_rough,
        "image/normal_srgb": srgb_normal,
    }

    # 1. glTF: linear albedo encodes to sRGB (~188); sRGB roughness decodes to linear (~55) with suspect warning.
    glb, glb_rep = kata.export_glb(values)
    glb_path = tmp_path / "cs.glb"
    glb_path.write_bytes(glb)
    back, _ = kata.io.external.read(glb_path)
    alb_out = back["image/albedo_lin"]
    assert isinstance(alb_out, Image)
    assert abs(int(alb_out.pixels[0, 0, 0]) - 188) <= 1
    packed_mr = back[next(k for k in back if k.startswith("image/packed_mr"))]
    assert isinstance(packed_mr, Image)
    assert abs(int(packed_mr.pixels[0, 0, 1]) - 55) <= 1
    norm_out = back["image/normal_srgb"]
    assert isinstance(norm_out, Image)
    assert norm_out.pixels[0, 0].tolist() == [128, 128, 255, 255]
    glb_suspects = [e["note"] for e in glb_rep["manifest"] if e["kind"] == "suspect"]
    assert any("roughness" in note and "sRGB" in note for note in glb_suspects)
    assert any("normal_srgb" in note and "sRGB" in note for note in glb_suspects)

    # 2. USD: linear albedo writes lin_rec709 / raw; sRGB roughness writes srgb_texture / sRGB with suspect warning.
    usdz_path = tmp_path / "cs.usdz"
    _, usd_rep = kata.export_usd(values, path=usdz_path)
    stage = Usd.Stage.Open(str(usdz_path))
    mtlx_alb = UsdShade.Shader(stage.GetPrimAtPath("/Character/Materials/cs/mtlx_img_base_color"))
    mtlx_rough = UsdShade.Shader(stage.GetPrimAtPath("/Character/Materials/cs/mtlx_img_specular_roughness"))
    prev_alb = UsdShade.Shader(stage.GetPrimAtPath("/Character/Materials/cs/preview_tex_diffuseColor"))
    prev_rough = UsdShade.Shader(stage.GetPrimAtPath("/Character/Materials/cs/preview_tex_roughness"))
    assert mtlx_alb.GetInput("file").GetAttr().GetColorSpace() == "lin_rec709"
    assert prev_alb.GetInput("sourceColorSpace").Get() == "raw"
    assert mtlx_rough.GetInput("file").GetAttr().GetColorSpace() == "srgb_texture"
    assert prev_rough.GetInput("sourceColorSpace").Get() == "sRGB"
    usd_suspects = [e["note"] for e in usd_rep["manifest"] if e["kind"] == "suspect"]
    assert any("specular_roughness" in note and "sRGB" in note for note in usd_suspects)
    assert any("geometry_normal" in note and "sRGB" in note for note in usd_suspects)

    # 3. MaterialX (.mtlx): linear albedo writes lin_rec709; sRGB roughness writes srgb_texture with suspect warning.
    docs, mtlx_rep = kata.export_mtlx(values)
    parsed, _ = materialx.from_mtlx(docs["cs"])
    assert parsed["open_pbr"]["base_color"]["colorspace"] == "lin_rec709"
    assert parsed["open_pbr"]["specular_roughness"]["colorspace"] == "srgb_texture"
    mtlx_suspects = [e["note"] for e in mtlx_rep["manifest"] if e["kind"] == "suspect"]
    assert any("specular_roughness" in note and "sRGB" in note for note in mtlx_suspects)
    assert any("geometry_normal" in note and "sRGB" in note for note in mtlx_suspects)


def test_export_validation_texcoord_gaps_missing_uv_channel_and_unbound_skin() -> None:
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2])
    uv0 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    # Non-contiguous TEXCOORD gap (uv + uv2, skipping uv1) is rejected instead of emitting invalid glTF.
    sparse_uv = tri.replace(corner={"uv": uv0, "uv2": uv0})
    with pytest.raises(ValueError, match="non-contiguous TEXCOORD"):
        kata.export_glb({"part/sparse": sparse_uv})

    # Material referencing texcoord=1 on a UV0-only primitive raises ValueError in GLB and VRM.
    img = Image(np.full((2, 2, 4), [200, 150, 100, 255], dtype=np.uint8), "srgb")
    uv0_tri = tri.replace(
        corner={"uv": uv0},
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/m",)},
    )
    bad_tc_mat = Data(
        {
            "open_pbr": {"base_color": {"image": "image/tex", "texcoord": 1}},
            "kata_toon": {},
            "draw": {},
        }
    )
    with pytest.raises(ValueError, match="TEXCOORD_1"):
        kata.export_glb({"part/tri": uv0_tri, "material/m": bad_tc_mat, "image/tex": img})

    vrm_vals = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": [0.8, 0.8, 0.8]},
            "kata_toon": {"shade_color": {"image": "image/albedo", "texcoord": 1}},
            "draw": {},
        }
    )
    with pytest.raises(ValueError, match="TEXCOORD_1"):
        kata.export_vrm(vrm_vals, meta=META)

    # Partial-painted skin with zero-weight rows or non-normalized rows is rejected cleanly.
    skeleton = _make_skeleton()
    unbound_skin = tri.replace(
        point={
            "skin_joint": np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint16),
            "skin_weight": np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], np.float32),
        },
        whole={"joints": list(skeleton.names)},
    )
    with pytest.raises(ValueError, match="zero total skin weight"):
        kata.export_glb({"skeleton": skeleton, "part/unbound": unbound_skin})

    unnorm_skin = tri.replace(
        point={
            "skin_joint": np.array([[0, 1, 0, 0]] * 3, dtype=np.uint16),
            "skin_weight": np.array([[0.3, 0.2, 0.0, 0.0]] * 3, dtype=np.float32),
        },
        whole={"joints": list(skeleton.names)},
    )
    with pytest.raises(ValueError, match="non-normalized skin weight"):
        kata.export_glb({"skeleton": skeleton, "part/unnorm": unnorm_skin})


def test_vrm1_mtoon_ranges_ssot_clamps_shading_shift_consistently() -> None:
    canonical = json.loads(VRM1_PROFILE.read_text())["mtoonRanges"]
    loaded = native.profile_mtoon_ranges("vrm1")
    assert set(loaded) == set(canonical)
    assert loaded["shadingShiftFactor"] == (-1.0, 1.0)

    for asked, expected in ((2.5, 1.0), (-2.5, -1.0)):
        values = _humanoid_values(
            material_data={
                "open_pbr": {"base_color": [0.8, 0.7, 0.6]},
                "kata_toon": {"shading_shift": asked},
                "draw": {},
            }
        )
        mapped, preview_rep = kata.map_for_export(values, "vrm1")
        vrm_bytes, vrm_rep = kata.export_vrm(values, meta=META)
        mat_preview = mapped["material/skin"]
        assert isinstance(mat_preview, Data)
        assert mat_preview.value["kata_toon"]["shading_shift"] == pytest.approx(expected)
        mtoon = _gltf_json(vrm_bytes)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
        assert mtoon["shadingShiftFactor"] == pytest.approx(expected)
        assert any("shadingShiftFactor" in w for w in preview_rep["warnings"])
        assert any("shadingShiftFactor" in w for w in vrm_rep["warnings"])


@pytest.mark.external
def test_export_glb_khr_materials_anisotropy_and_emissive_strength_validate(tmp_path: Path) -> None:
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        corner={
            "normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "tangent": np.tile([[1.0, 0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "uv": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        },
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/hair",)},
    )
    aniso_img = Image(np.full((2, 2, 4), [200, 0, 0, 255], dtype=np.uint8), "linear")

    # 1. Scalar anisotropy + HDR emissive preserve exact hue and emit standard KHR extensions.
    scalar_mat = Data(
        {
            "open_pbr": {
                "base_color": [0.2, 0.15, 0.3],
                "specular_roughness": 0.35,
                "specular_roughness_anisotropy": 0.75,
                "emission_color": [1.0, 0.5, 0.2],
                "emission_luminance": 5.0,
            },
            "kata_toon": {},
            "draw": {},
        }
    )
    glb_scalar, rep_scalar = kata.export_glb({"part/tri": tri, "material/hair": scalar_mat})
    assert not any("anisotropy" in loss for loss in rep_scalar["losses"]), rep_scalar["losses"]
    expected_aniso = float(materialx.translate_to_gltf_pbr(scalar_mat.value, name="hair")[0]["anisotropy_strength"])
    assert expected_aniso > 0.0
    root_s = _gltf_json(glb_scalar)
    assert {"KHR_materials_anisotropy", "KHR_materials_emissive_strength"} <= set(root_s["extensionsUsed"])
    mat_s = root_s["materials"][0]
    assert mat_s["extensions"]["KHR_materials_anisotropy"]["anisotropyStrength"] == pytest.approx(expected_aniso)
    assert mat_s["emissiveFactor"] == pytest.approx([1.0, 0.5, 0.2])
    assert mat_s["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] == pytest.approx(5.0)
    scalar_path = tmp_path / "aniso_emissive_scalar.glb"
    scalar_path.write_bytes(glb_scalar)
    val_s = _validate_vrm(scalar_path)
    assert val_s["issues"]["numErrors"] == 0
    assert val_s["issues"]["numWarnings"] == 0

    # external.read round-trips scalar KHR_materials_emissive_strength and KHR_materials_anisotropy cleanly.
    back_s, read_rep_s = kata.io.external.read(scalar_path)
    assert read_rep_s["losses"] == []
    assert "extras" not in mat_s
    mapped, _ = kata.map_for_export({"part/tri": tri, "material/hair": scalar_mat}, "gltf")
    for mat in (back_s["material/hair"], mapped["material/hair"]):
        assert isinstance(mat, Data)
        for key, expected in scalar_mat.value["open_pbr"].items():
            assert mat.value["open_pbr"][key] == pytest.approx(expected)

    # 2. Textured anisotropy writes linear anisotropyTexture (B=strength) and validates cleanly.
    tex_mat = Data(
        {
            "open_pbr": {
                "base_color": [0.2, 0.15, 0.3],
                "specular_roughness": 0.35,
                "specular_roughness_anisotropy": {"image": "image/aniso", "component": "r"},
            },
            "kata_toon": {},
            "draw": {},
        }
    )
    glb_tex, _ = kata.export_glb({"part/tri": tri, "material/hair": tex_mat, "image/aniso": aniso_img})
    root_t = _gltf_json(glb_tex)
    assert "KHR_materials_anisotropy" in root_t["extensionsUsed"]
    aniso_ext = root_t["materials"][0]["extensions"]["KHR_materials_anisotropy"]
    assert aniso_ext["anisotropyStrength"] == pytest.approx(1.0)
    assert "anisotropyTexture" in aniso_ext
    tex_path = tmp_path / "aniso_tex.glb"
    tex_path.write_bytes(glb_tex)
    val_t = _validate_vrm(tex_path)
    assert val_t["issues"]["numErrors"] == 0
    assert val_t["issues"]["numWarnings"] == 0


def test_external_read_roundtrips_khr_anisotropy_and_emissive_strength(tmp_path: Path) -> None:
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        corner={
            "normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "tangent": np.tile([[1.0, 0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "uv": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        },
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/hair",)},
    )
    aniso_img = Image(np.full((2, 2, 4), [200, 0, 0, 255], dtype=np.uint8), "linear")
    tex_mat = Data(
        {
            "open_pbr": {
                "base_color": [0.2, 0.15, 0.3],
                "specular_roughness": 0.35,
                "specular_roughness_anisotropy": {"image": "image/aniso", "component": "r"},
            },
            "kata_toon": {},
            "draw": {},
        }
    )
    glb_tex, _ = kata.export_glb({"part/tri": tri, "material/hair": tex_mat, "image/aniso": aniso_img})
    tex_path = tmp_path / "aniso_tex_rt.glb"
    tex_path.write_bytes(glb_tex)
    back_t, read_rep_t = kata.io.external.read(tex_path)
    read_mat_t = back_t["material/hair"]
    assert isinstance(read_mat_t, Data)
    aniso_read = read_mat_t.value["open_pbr"]["specular_roughness_anisotropy"]
    assert aniso_read["component"] == "b"
    assert "factor" not in aniso_read
    assert read_rep_t["losses"] == []
    stored = back_t[aniso_read["image"]]
    assert isinstance(stored, Image)
    assert stored.colorspace == "linear"
    np.testing.assert_array_equal(stored.pixels, np.full((2, 2, 4), [255, 128, 200, 255], dtype=np.uint8))

    # What was read writes the same extension and texels again.
    again_path = tmp_path / "aniso_tex_again.glb"
    again_path.write_bytes(kata.export_glb(back_t)[0])
    again, again_rep = kata.io.external.read(again_path)
    assert again_rep["losses"] == []
    read_again = again["material/hair"]
    assert isinstance(read_again, Data)
    stored_again = again[read_again.value["open_pbr"]["specular_roughness_anisotropy"]["image"]]
    assert isinstance(stored_again, Image)
    np.testing.assert_array_equal(stored_again.pixels, stored.pixels)

    # VRM export + external.read preserves HDR emissive strength and scalar anisotropy too.
    vrm_mat_data = {
        "open_pbr": {
            "base_color": [0.2, 0.15, 0.3],
            "specular_roughness": 0.35,
            "specular_roughness_anisotropy": 0.75,
            "emission_color": [1.0, 0.5, 0.2],
            "emission_luminance": 5.0,
        },
        "kata_toon": {"shade_color": [0.1, 0.1, 0.2]},
        "draw": {},
    }
    vrm_bytes, _ = kata.export_vrm(_humanoid_values(material_data=vrm_mat_data), meta=META)
    vrm_path = tmp_path / "aniso_emissive.vrm"
    vrm_path.write_bytes(vrm_bytes)
    back_vrm, read_rep_vrm = kata.io.external.read(vrm_path)
    assert not any("material/skin" in loss for loss in read_rep_vrm["losses"])
    read_vrm_mat = back_vrm["material/skin"]
    assert isinstance(read_vrm_mat, Data)
    assert read_vrm_mat.value["open_pbr"]["emission_luminance"] == pytest.approx(5.0)
    assert read_vrm_mat.value["open_pbr"]["emission_color"] == pytest.approx([1.0, 0.5, 0.2])
    assert read_vrm_mat.value["open_pbr"]["specular_roughness"] == pytest.approx(0.35)
    assert read_vrm_mat.value["open_pbr"]["specular_roughness_anisotropy"] == pytest.approx(0.75)


def _export_with_anisotropy_map(
    texel: list[int], open_pbr: dict[str, Any], *, component: str = "b", tmp_path: Path
) -> tuple[dict[str, Any], dict[str, Value]]:
    """Export a triangle whose material reads anisotropy from an RGBA map; return the report and the read-back."""
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        corner={
            "normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "uv": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        },
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/hair",)},
    )
    pixels = np.array([[[128, 255, 0, 255], [*texel, 255]]], dtype=np.uint8)
    binding = {"image": "image/aniso", "component": component, "factor": 0.64}
    values: dict[str, Value] = {
        "part/tri": tri,
        "image/aniso": Image(pixels, "linear"),
        "image/mr": Image(np.full((2, 2, 4), [0, 90, 30, 255], dtype=np.uint8), "linear"),
        "material/hair": Data({"open_pbr": {"specular_roughness_anisotropy": binding} | open_pbr}),
    }
    data, report = kata.export_glb(values)
    file = tmp_path / "aniso.glb"
    file.write_bytes(data)
    return report, kata.io.external.read(file)[0]


_TEXTURED_MR: dict[str, Any] = {
    "specular_roughness": {"image": "image/mr", "component": "g"},
    "base_metalness": {"image": "image/mr", "component": "b"},
}


@pytest.mark.parametrize("roughness", [{"specular_roughness": 0.35}, _TEXTURED_MR])
def test_gltf_anisotropy_map_round_trips_without_warnings(tmp_path: Path, roughness: dict[str, Any]) -> None:
    texel = [255, 127, 90]
    _, values = _export_with_anisotropy_map(texel, roughness, tmp_path=tmp_path)
    for _ in range(2):
        data, report = kata.export_glb(values)
        assert [line for line in report["losses"] if not line.startswith("part tri: point_ids")] == []
        assert report["warnings"] == []
        extension = _gltf_json(data)["materials"][0]["extensions"]["KHR_materials_anisotropy"]
        assert extension["anisotropyStrength"] == pytest.approx(0.64)
        file = tmp_path / "again.glb"
        file.write_bytes(data)
        values, read_report = kata.io.external.read(file)
        assert read_report == {"losses": [], "defaults": [], "warnings": []}
        material = values["material/hair"]
        assert isinstance(material, Data)
        binding = material.value["open_pbr"]["specular_roughness_anisotropy"]
        assert (binding["image"], binding["component"]) == ("image/aniso", "b")
        image = values["image/aniso"]
        assert isinstance(image, Image)
        assert image.pixels.tolist() == [[[128, 255, 0, 255], [*texel, 255]]]


@pytest.mark.parametrize(("texel", "component"), [([218, 218, 90], "b"), ([128, 255, 90], "b"), ([255, 128, 90], "r")])
def test_export_still_warns_about_anisotropy_maps_that_gltf_cannot_carry(
    tmp_path: Path, texel: list[int], component: str
) -> None:
    report, _ = _export_with_anisotropy_map(texel, {"specular_roughness": 0.35}, component=component, tmp_path=tmp_path)
    assert any("approximated textured anisotropy image/aniso" in line for line in report["warnings"])
    assert any("packed anisotropy_strength texture" in line for line in report["warnings"])


def test_export_validates_a_gltf_anisotropy_map_binding(tmp_path: Path) -> None:
    bad = {"image": "image/aniso", "component": "b", "nope": 1}
    with pytest.raises(ValueError, match="nope"):
        _export_with_anisotropy_map([255, 128, 90], {"specular_roughness_anisotropy": bad}, tmp_path=tmp_path)


@pytest.mark.parametrize("strength", [None, 0.0, 0.6])
def test_external_anisotropy_rotation_round_trip(tmp_path: Path, strength: float | None) -> None:
    gltf = _anisotropy_gltf([255, 128, 90])
    mat = gltf["materials"][0]
    mat["pbrMetallicRoughness"] = {"roughnessFactor": 0.4}
    fields = {"anisotropyRotation": -0.5} | ({} if strength is None else {"anisotropyStrength": strength})
    file = tmp_path / "aniso.gltf"
    for extension in (fields, fields | {"anisotropyTexture": {"index": 0}}):
        mat["extensions"]["KHR_materials_anisotropy"] = extension
        file.write_text(json.dumps(gltf))
        values, report = kata.io.external.read(file)
        assert not any("anisotropyRotation" in loss for loss in report["losses"])
        material = values["material/m"]
        assert isinstance(material, Data)
        scene = _humanoid_values(material_data=material.to_plain())
        scene["image/map"] = values["image/map"]
        for data, exported in (kata.export_glb(scene), kata.export_vrm(scene, meta=META)):
            aniso = _gltf_json(data)["materials"][0]["extensions"]["KHR_materials_anisotropy"]
            assert ("anisotropyTexture" in aniso) == ("anisotropyTexture" in extension)
            assert aniso["anisotropyRotation"] == pytest.approx(-0.5)
            assert aniso["anisotropyStrength"] == pytest.approx(strength or 0.0)
            assert not any("tangent" in line for line in exported["losses"])


def _anisotropy_gltf(texel: list[int], **fields: float) -> dict[str, Any]:
    def uri(kind: str, data: bytes) -> str:
        return f"data:{kind};base64,{base64.b64encode(data).decode()}"

    # The first texel points across the tangent, but has no strength.
    pixels = np.array([[[128, 255, 0, 255], [*texel, 255]]], dtype=np.uint8)
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4").tobytes()
    return {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_anisotropy"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "tri"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}
        ],
        "bufferViews": [{"buffer": 0, "byteLength": len(vertices)}],
        "buffers": [{"byteLength": len(vertices), "uri": uri("application/octet-stream", vertices)}],
        "images": [{"name": "map", "uri": uri("image/png", native.encode_image(pixels, "png"))}],
        "textures": [{"source": 0}],
        "materials": [
            {"name": "m", "extensions": {"KHR_materials_anisotropy": {"anisotropyTexture": {"index": 0}, **fields}}}
        ],
    }


@pytest.mark.parametrize(
    ("texel", "lossless"),
    [([255, 127, 90], True), ([0, 128, 90], True), ([218, 218, 90], False), ([128, 255, 90], False)],
)
def test_external_read_reports_only_anisotropy_directions_off_the_tangent(
    tmp_path: Path, texel: list[int], *, lossless: bool
) -> None:
    file = tmp_path / "aniso.gltf"
    file.write_text(json.dumps(_anisotropy_gltf(texel, anisotropyStrength=0.6)))
    values, report = kata.io.external.read(file)
    material = values["material/m"]
    assert isinstance(material, Data)
    binding = material.value["open_pbr"]["specular_roughness_anisotropy"]
    assert binding["component"] == "b"
    assert binding["factor"] == pytest.approx(0.6)
    image = values[binding["image"]]
    assert isinstance(image, Image)
    assert image.pixels[0, 1].tolist() == [*texel, 255]
    assert any("RG tangent direction" in loss for loss in report["losses"]) is not lossless


@pytest.mark.parametrize("fields", [{}, {"anisotropyStrength": 0.0}])
def test_external_read_loses_no_direction_from_an_anisotropy_map_without_strength(
    tmp_path: Path, fields: dict[str, float]
) -> None:
    file = tmp_path / "aniso.gltf"
    file.write_text(json.dumps(_anisotropy_gltf([128, 255, 90], **fields)))
    values, report = kata.io.external.read(file)
    material = values["material/m"]
    assert isinstance(material, Data)
    assert material.value["open_pbr"]["specular_roughness_anisotropy"]["factor"] == 0.0
    assert not any("anisotropy" in loss for loss in report["losses"])


def test_vrm_mtoon_textured_outline_color_logs_loss_and_preserves_factor() -> None:
    vals_factor = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": [0.8, 0.7, 0.6]},
            "kata_toon": {
                "outline": {
                    "mode": "hull",
                    "width": 2.0,
                    "unit": "world_mm",
                    "color": {"image": "image/albedo", "factor": [1.0, 0.0, 0.0]},
                }
            },
            "draw": {},
        }
    )
    vrm_f, rep_f = kata.export_vrm(vals_factor, meta=META)
    mtoon_f = _gltf_json(vrm_f)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon_f["outlineColorFactor"] == pytest.approx([1.0, 0.0, 0.0])
    assert any("kata_toon.outline.color" in loss for loss in rep_f["losses"])

    vals_default = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": [0.8, 0.7, 0.6]},
            "kata_toon": {
                "outline": {
                    "mode": "hull",
                    "width": 2.0,
                    "unit": "world_mm",
                    "color": {"image": "image/albedo"},
                }
            },
            "draw": {},
        }
    )
    vrm_d, rep_d = kata.export_vrm(vals_default, meta=META)
    mtoon_d = _gltf_json(vrm_d)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon_d["outlineColorFactor"] == pytest.approx([1.0, 1.0, 1.0])
    assert any("kata_toon.outline.color" in loss for loss in rep_d["losses"])


def test_bake_shading_normal_reorthogonalizes_tangent_without_collapse(tmp_path: Path) -> None:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    n_corners = len(face.corner["point"])
    # Original tangent is +X, while shading_normal is parallel (+X) on first half and tilted on second half.
    shading_n = np.tile([[1.0, 0.0, 0.0]], (n_corners, 1)).astype(np.float32)
    shading_n[n_corners // 2 :] = np.array([0.6, 0.0, 0.8], dtype=np.float32)
    tangents = np.tile([[1.0, 0.0, 0.0, -1.0]], (n_corners, 1)).astype(np.float32)
    values["part/head/face"] = face.replace(
        corner={
            "normal": np.tile([[0.0, 0.0, 1.0]], (n_corners, 1)).astype(np.float32),
            "shading_normal": shading_n,
            "tangent": tangents,
        }
    )

    glb_bytes, _ = kata.export_glb(values, shading_normals="bake_to_normal")
    root = _gltf_json(glb_bytes)
    attrs = root["meshes"][0]["primitives"][0]["attributes"]
    normals_out = _read_glb_accessor_vec(glb_bytes, attrs["NORMAL"])
    tangents_out = _read_glb_accessor_vec(glb_bytes, attrs["TANGENT"])
    t_xyz = tangents_out[:, :3]
    np.testing.assert_allclose(np.linalg.norm(t_xyz, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.einsum("ij,ij->i", normals_out, t_xyz), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(np.cross(normals_out, t_xyz), axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(tangents_out[:, 3], -1.0, atol=1e-6)

    glb_path = tmp_path / "orth_tangent.glb"
    glb_path.write_bytes(glb_bytes)
    val = _validate_vrm(glb_path)
    assert val["issues"]["numErrors"] == 0
    assert val["issues"]["numWarnings"] == 0


def test_material_split_binds_only_the_parts_a_morph_moves(tmp_path: Path) -> None:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    blink = np.zeros((4, 3), dtype=np.float32)
    blink[3, 1] = -0.01
    values["part/head/face"] = face.replace(
        point={"morph/blink": blink, "morph/still": np.zeros((4, 3), dtype=np.float32)},
        face={"material": np.array([0, 1], dtype=np.uint16)},
        whole={"materials": ("material/skin", "material/iris")},
    )
    values["material/iris"] = Data({"open_pbr": {"base_color": [0.1, 0.2, 0.6]}})
    binds = {
        "eye.blink": [{"part": "part/head/face", "morph": "blink", "weight": 1.0}],
        "happy": [{"part": "part/head/face", "morph": "still", "weight": 1.0}],
    }
    mapping = {"bones": BONES, "expressions": binds}
    vrm, report = kata.export_vrm(values, meta=META, mapping=mapping)
    root = _gltf_json(vrm)
    presets = root["extensions"]["VRMC_vrm"]["expressions"]["preset"]
    (bind,) = presets["blink"]["morphTargetBinds"]
    assert root["nodes"][bind["node"]]["name"] == "head.face.iris"
    assert "morphTargetBinds" not in presets["happy"]
    assert any(loss.startswith("expression happy: morph still moves no point") for loss in report["losses"])
    targets = {mesh["name"]: mesh.get("extras", {}).get("targetNames", []) for mesh in root["meshes"]}
    assert targets == {"head.face.skin": [], "head.face.iris": ["blink"]}

    file = tmp_path / "blink.vrm"
    file.write_bytes(vrm)
    _, read_report = kata.io.external.read(file)
    assert not any("moves no part" in loss for loss in read_report["losses"])

    # A name that no part has is still an error, not a silent omission.
    unknown = {"bones": BONES, "expressions": {"happy": [{"part": "part/head/face", "morph": "typo", "weight": 1.0}]}}
    with pytest.raises(ValueError, match="typo"):
        kata.export_vrm(values, meta=META, mapping=unknown)


def _with_eyes(values: dict[str, Value]) -> dict[str, Any]:
    joints = {**JOINTS, "eye.L": ("Eye.L", "head", [0.03, 0.08, 0.1]), "eye.R": ("Eye.R", "head", [-0.03, 0.08, 0.1])}
    skeleton = _make_skeleton(joints)
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    values["skeleton"] = skeleton
    values["part/head/face"] = face.replace(whole={"joints": skeleton.names})
    return {"bones": {**BONES, "eye.L": "Eye.L", "eye.R": "Eye.R"}}


@pytest.mark.external
def test_vrm_look_at_comes_from_eye_joints_or_gaze_expressions(tmp_path: Path) -> None:
    look_up = {"eye.look_up": [{"part": "part/head/face", "morph": "blink", "weight": 1.0}]}

    values = _humanoid_values()
    mapping = _with_eyes(values) | {"expressions": look_up}
    vrm, report = kata.export_vrm(values, meta=META, mapping=mapping)
    look_at = _gltf_json(vrm)["extensions"]["VRMC_vrm"]["lookAt"]
    assert look_at["type"] == "bone"
    assert look_at["offsetFromHeadBone"] == pytest.approx([0.0, 0.08, 0.1], abs=1e-6)
    assert look_at["rangeMapVerticalUp"] == {"inputMaxValue": 90.0, "outputScale": 10.0}
    assert not any("lookAt" in line for line in report["defaults"])
    file = tmp_path / "bone.vrm"
    file.write_bytes(vrm)
    assert _validate_vrm(file)["issues"]["numErrors"] == 0

    vrm, _ = kata.export_vrm(_humanoid_values(), meta=META, mapping={"bones": BONES, "expressions": look_up})
    look_at = _gltf_json(vrm)["extensions"]["VRMC_vrm"]["lookAt"]
    assert look_at["type"] == "expression"
    assert look_at["rangeMapHorizontalInner"] == {"inputMaxValue": 90.0, "outputScale": 1.0}
    file = tmp_path / "expression.vrm"
    file.write_bytes(vrm)
    assert _validate_vrm(file)["issues"]["numErrors"] == 0

    vrm, report = kata.export_vrm(_humanoid_values(), meta=META)
    assert "lookAt" not in _gltf_json(vrm)["extensions"]["VRMC_vrm"]
    assert any("not written" in line and "lookAt" in line for line in report["defaults"])


@pytest.mark.parametrize("mode", ["bone", "expression"])
def test_vrm_meta_and_look_at_round_trip(tmp_path: Path, mode: Literal["bone", "expression"]) -> None:
    values = _humanoid_values()
    mapping = _with_eyes(values)
    mapping["expressions"] = {"eye.look_up": [{"part": "part/head/face", "morph": "blink", "weight": 1.0}]}
    thumb = Image(np.full((2, 2, 4), [64, 128, 220, 255], dtype=np.uint8), "srgb")
    meta = {**META, "thumbnailImage": thumb, "version": "2.0"}
    ranges = {"horizontal": 20, "vertical": 15, "horizontal_inner": 18, "vertical_down": 12}
    scale = 11 if mode == "bone" else None
    vrm, _ = kata.export(
        values, "vrm1", meta=meta, mapping=mapping, look_at=mode, look_at_ranges=ranges, look_at_output_scale=scale
    )
    original = _gltf_json(vrm)["extensions"]["VRMC_vrm"]
    look = original["lookAt"]
    assert look["type"] == mode
    for direction, degrees in (
        ("HorizontalInner", 18),
        ("HorizontalOuter", 20),
        ("VerticalUp", 15),
        ("VerticalDown", 12),
    ):
        assert look[f"rangeMap{direction}"] == {"inputMaxValue": degrees, "outputScale": scale or 1}
    file = tmp_path / "avatar.vrm"
    file.write_bytes(vrm)
    back, report = kata.io.external.read(file)
    assert not any("VRMC_vrm meta" in line or "lookAt" in line for line in report["losses"])
    saved, gaze = back["meta"], back["look_at"]
    assert isinstance(saved, Data)
    assert isinstance(gaze, Data)
    assert gaze.to_plain() == look
    assert saved.to_plain() == {**original["meta"], "thumbnailImage": "image/thumbnail"}
    image = back[saved.value["thumbnailImage"]]
    assert isinstance(image, Image)
    np.testing.assert_array_equal(image.pixels, thumb.pixels)
    again, _ = kata.export_vrm(back, meta=saved.to_plain())
    result = _gltf_json(again)
    extension = result["extensions"]["VRMC_vrm"]
    assert extension["lookAt"] == look
    assert extension["meta"] == original["meta"]
    assert result["images"][extension["meta"]["thumbnailImage"]]["name"] == "thumbnail"
    override, _ = kata.export_vrm(back, meta=META, look_at_ranges=180)
    changed = _gltf_json(override)["extensions"]["VRMC_vrm"]["lookAt"]
    assert all(changed[key]["inputMaxValue"] == 180 for key in look if key.startswith("rangeMap"))
    partial, _ = kata.export_vrm(back, meta=META, look_at_ranges={"vertical_up": 25})
    updated = _gltf_json(partial)["extensions"]["VRMC_vrm"]["lookAt"]
    assert updated["rangeMapVerticalUp"] == {"inputMaxValue": 25, "outputScale": scale or 1}
    for direction in ("HorizontalInner", "HorizontalOuter", "VerticalDown"):
        assert updated[f"rangeMap{direction}"] == look[f"rangeMap{direction}"]
    empty, _ = kata.export_vrm(back, meta=META, look_at_ranges={})
    assert _gltf_json(empty)["extensions"]["VRMC_vrm"]["lookAt"] == look


@pytest.mark.external
def test_vrm_look_at_output_scale_sets_the_eye_turn_range(tmp_path: Path) -> None:
    values = _humanoid_values(material_data={"open_pbr": {"base_color": [0.8, 0.7, 0.6]}, "kata_toon": {}, "draw": {}})
    mapping = _with_eyes(values)
    vrm, _ = kata.export_vrm(values, meta=META, mapping=mapping, look_at_output_scale=25)
    assert kata.export(values, "vrm1", meta=META, mapping=mapping, look_at_output_scale=25)[0] == vrm
    look_at = _gltf_json(vrm)["extensions"]["VRMC_vrm"]["lookAt"]
    for name in ("HorizontalInner", "HorizontalOuter", "VerticalDown", "VerticalUp"):
        assert look_at[f"rangeMap{name}"] == {"inputMaxValue": 90.0, "outputScale": 25.0}
    file = tmp_path / "gaze.vrm"
    file.write_bytes(vrm)
    issues = _validate_vrm(file)["issues"]
    assert issues["numErrors"] == 0
    assert issues["numWarnings"] == 0


@pytest.mark.external
def test_vrm_carries_twist_chains_through_the_rest_pose(tmp_path: Path) -> None:
    values = _apose_arm_values()
    skeleton = values["skeleton"]
    assert isinstance(skeleton, Skeleton)
    values |= rig.twist_chain(skeleton, "LowerArm.L", "Hand.L")
    file = tmp_path / "twist.vrm"
    file.write_bytes(kata.export_vrm(values, meta=META)[0])
    issues = _validate_vrm(file)["issues"]
    assert issues["numErrors"] == 0
    assert issues["numWarnings"] == 0

    back = kata.io.external.read(file)[0]
    rest, drivers = back["skeleton"], back["drivers"]
    assert isinstance(rest, Skeleton)
    assert isinstance(drivers, Data)
    rows = [rest.names.index(name) for name in ("LowerArm.L", "Hand.L", *drivers.value)]
    before = rig.world_matrices(rest)[rows]
    line = before[1, :3, 3] - before[0, :3, 3]
    turns = {"Hand.L": {"axis": line.tolist(), "degrees": 90}}
    after = rig.world_matrices(rig.pose_skeleton(rest, turns=turns, drivers=drivers))[rows]
    turned = after[2:, :3, :3] @ np.linalg.inv(before[2:, :3, :3])
    degrees = np.degrees(np.arccos((np.trace(turned, axis1=1, axis2=2) - 1) / 2))
    np.testing.assert_allclose(degrees, [30, 60], atol=1e-3)


@pytest.mark.parametrize("scale", [0.0, -5.0, 90.5, float("nan"), float("inf")])
def test_vrm_look_at_output_scale_is_strict(scale: float) -> None:
    values = _humanoid_values()
    mapping = _with_eyes(values)
    with pytest.raises(ValueError, match="look_at_output_scale"):
        kata.export_vrm(values, meta=META, mapping=mapping, look_at_output_scale=scale)


@pytest.mark.parametrize("scale", [True, False, np.True_])
def test_vrm_look_at_output_scale_is_not_a_switch(*, scale: bool) -> None:
    values = _humanoid_values()
    mapping = _with_eyes(values)
    with pytest.raises(TypeError, match="look_at_output_scale"):
        kata.export_vrm(values, meta=META, mapping=mapping, look_at_output_scale=scale)


@pytest.mark.parametrize("eyes", [(), ("eye.L",), ("eye.R",)])
@pytest.mark.parametrize("gaze", [False, True])
def test_vrm_look_at_output_scale_needs_both_eye_joints(eyes: tuple[str, ...], *, gaze: bool) -> None:
    values = _humanoid_values()
    bones = _with_eyes(values)["bones"]
    mapping: dict[str, Any] = {"bones": BONES | {eye: bones[eye] for eye in eyes}}
    if gaze:
        mapping["expressions"] = {"eye.look_up": [{"part": "part/head/face", "morph": "blink", "weight": 1.0}]}
    with pytest.raises(ValueError, match="look_at_output_scale requires both eye joints in mapping"):
        kata.export_vrm(values, meta=META, mapping=mapping, look_at_output_scale=25.0)

    vrm, _ = kata.export_vrm(values, meta=META, mapping=mapping)
    look_at = _gltf_json(vrm)["extensions"]["VRMC_vrm"].get("lookAt")
    assert (look_at["type"] if look_at else None) == ("expression" if gaze else None)


def test_vrm_rest_bake_names_the_unskinned_parts_it_leaves() -> None:
    values = _apose_arm_values()
    values["part/accessory/ring"] = Geometry.polygons([[0.6, 1.3, 0], [0.7, 1.3, 0], [0.6, 1.4, 0]], [0, 1, 2])

    def left(values: dict[str, Value]) -> list[str]:
        _, report = kata.export_vrm(values, meta=META)
        return [e["note"] for e in report["manifest"] if e["kind"] == "suspect" and "unskinned" in e["note"]]

    (note,) = left(values)
    assert "accessory.ring" in note
    assert "body.arm" not in note
    assert left(_apose_arm_values()) == []
    assert left({**_humanoid_values(), "part/accessory/ring": values["part/accessory/ring"]}) == []


def test_vrm_keeps_pbr_shading_for_materials_without_kata_toon() -> None:
    draw = {"alpha_mode": "blend", "depth_write": False, "render_queue": -1}
    pbr = {"open_pbr": {"base_color": [0.9, 0.9, 1.0], "geometry_opacity": 0.3}, "draw": draw}
    vrm, report = kata.export_vrm(_humanoid_values(material_data=pbr), meta=META)
    root = _gltf_json(vrm)
    assert "VRMC_materials_mtoon" not in root["materials"][0].get("extensions", {})
    assert "VRMC_materials_mtoon" not in root["extensionsUsed"]
    for key in ("depth_write", "render_queue"):
        assert f"material skin: draw.{key} unsupported in VRM 1.0 without kata_toon" in report["losses"]

    toon = {**pbr, "kata_toon": {"shading_toony": 0.9}}
    vrm, _ = kata.export_vrm(_humanoid_values(material_data=toon), meta=META)
    mtoon = _gltf_json(vrm)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon["transparentWithZWrite"] is False
    assert mtoon["renderQueueOffsetNumber"] == -1


@pytest.mark.parametrize("toon", [{}, {"shading_toony": 0.9}])
def test_parallax_stays_behind_and_the_loss_is_told(toon: dict[str, Any]) -> None:
    pbr = {"open_pbr": {"base_color": [0.9, 0.9, 1.0]}, "draw": {"render_queue": -1}}
    data = {**pbr, "kata_toon": {**toon, "parallax": {"depth": 0.1}}}
    vrm, report = kata.export_vrm(_humanoid_values(material_data=data), meta=META)
    # On its own it does not turn a lit material into a toon one.
    assert ("VRMC_materials_mtoon" in _gltf_json(vrm)["materials"][0].get("extensions", {})) == bool(toon)
    (loss,) = [loss for loss in report["losses"] if "parallax" in loss]
    assert loss.startswith("material skin: kata_toon.parallax unsupported in VRM 1.0")
    _, report = kata.export_glb(_humanoid_values(material_data=data))
    assert any("kata_toon" in loss and "parallax" in loss for loss in report["losses"])
    _, report = kata.export_usd(_humanoid_values(material_data=data))
    assert any("parallax" in text and "flat" in text for text in (*report["losses"], *report.get("warnings", ())))


@pytest.mark.parametrize("materials", [("material/skin",), ("material/skin", "material/iris")])
def test_export_omits_morphs_that_move_no_point_with_or_without_a_split(materials: tuple[str, ...]) -> None:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    values["part/head/face"] = face.replace(
        point={"morph/still": np.zeros((4, 3), dtype=np.float32)},
        face={"material": np.arange(2, dtype=np.uint16) % len(materials)},
        whole={"materials": materials},
    )
    values["material/iris"] = Data({"open_pbr": {"base_color": [0.1, 0.2, 0.6]}})
    binds = {
        name: [{"part": "part/head/face", "morph": morph, "weight": 1.0}]
        for name, morph in (("eye.blink", "blink"), ("happy", "still"))
    }
    vrm, report = kata.export_vrm(values, meta=META, mapping={"bones": BONES, "expressions": binds})
    root = _gltf_json(vrm)
    assert len(root["meshes"]) == len(materials)
    for mesh in root["meshes"]:
        assert mesh["extras"]["targetNames"] == ["blink"]
        assert len(mesh["primitives"][0]["targets"]) == 1
    presets = root["extensions"]["VRMC_vrm"]["expressions"]["preset"]
    assert [bind["index"] for bind in presets["blink"]["morphTargetBinds"]] == [0] * len(materials)
    assert "morphTargetBinds" not in presets["happy"]
    assert "part head.face: morphs that move no point: still" in report["losses"]


def test_export_keeps_corner_columns_beside_face_columns_of_their_names(tmp_path: Path) -> None:
    square = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 0, 2, 3])
    uv = square.point["position"][square.corner["point"]][:, :2]
    texture = Image(np.full((1, 1, 4), 255, dtype=np.uint8), "srgb")
    base = {"open_pbr": {"base_color": {"image": "image/base", "texcoord": 1}}}
    sheet = square.replace(
        corner={
            "uv": uv,
            "uv1": uv * 0.5,
            "color": np.full((6, 4), 0.75, dtype=np.float32),
            "shading_normal": np.tile([0.0, 1.0, 0.0], (6, 1)).astype(np.float32),
        },
        face={
            "uv1": np.zeros((2, 2), dtype=np.float32),
            "color": np.zeros((2, 4), dtype=np.float32),
            "shading_normal": np.zeros((2, 3), dtype=np.float32),
        },
        whole={"materials": ("material/sheet",)},
    )
    values: dict[str, Value] = {"part/sheet": sheet, "material/sheet": Data(base), "image/base": texture}
    glb, report = kata.export_glb(values)
    written = _gltf_json(glb)["meshes"][0]["primitives"][0]["attributes"]
    assert written.keys() == {"POSITION", "NORMAL", "TEXCOORD_0", "TEXCOORD_1", "COLOR_0"}
    assert not any("@" in line for line in report["losses"])
    assert any("color (face), " in line and "uv1 (face)" in line for line in report["losses"])
    file = tmp_path / "sheet.glb"
    file.write_bytes(glb)
    back, _ = kata.io.external.read(file)
    (part,) = [value for value in back.values() if isinstance(value, Geometry)]
    np.testing.assert_allclose(part.corner["color"], 0.75)
    np.testing.assert_allclose(part.corner["uv1"], part.corner["uv"] * 0.5)
    np.testing.assert_allclose(part.corner["normal"], np.tile([0.0, 1.0, 0.0], (6, 1)))

    face_only = sheet.replace(corner={"uv1": None})
    with pytest.raises(ValueError, match="TEXCOORD_1"):
        kata.export_glb({**values, "part/sheet": face_only})


def test_export_glb_and_vrm_autocompute_smooth_normals_when_absent(tmp_path: Path) -> None:
    skeleton = _make_skeleton()
    chest_idx = skeleton.names.index("Spine")
    n_seg = 12
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    verts = [[0.15 * float(np.sin(a)), y, 0.15 * float(np.cos(a))] for y in (1.1, 1.3) for a in angles]
    quads = []
    uvs = []
    for s in range(n_seg):
        s_next = (s + 1) % n_seg
        quads.append([s, s_next, n_seg + s_next, n_seg + s])
        uvs.extend([[s / n_seg, 0.0], [(s + 1) / n_seg, 0.0], [(s + 1) / n_seg, 1.0], [s / n_seg, 1.0]])
    bust = Geometry.polygons(verts, quads, 4).replace(
        point={
            "skin_joint": np.tile([chest_idx, 0, 0, 0], (len(verts), 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (len(verts), 1)).astype(np.float32),
        },
        corner={"uv": np.asarray(uvs, dtype=np.float32)},
        face={"material": np.zeros(len(quads), dtype=np.uint16)},
        whole={"joints": list(skeleton.names), "materials": ("material/bust",)},
    )
    assert "normal" not in bust.corner
    values: dict[str, Value] = {
        "skeleton": skeleton,
        "part/body/bust": bust,
        "material/bust": Data({"open_pbr": {"base_color": [0.4, 0.5, 0.7]}, "kata_toon": {}, "draw": {}}),
        "mapping": Data({"bones": BONES, "expressions": {}}),
    }

    glb, glb_report = kata.export_glb(values)
    vrm, vrm_report = kata.export_vrm(values, meta=META)

    for label, blob, report in (("glb", glb, glb_report), ("vrm", vrm, vrm_report)):
        root = _gltf_json(blob)
        attrs = root["meshes"][0]["primitives"][0]["attributes"]
        assert "NORMAL" in attrs, label
        normals = _read_glb_accessor_vec(blob, attrs["NORMAL"])
        positions = _read_glb_accessor_vec(blob, attrs["POSITION"])
        assert np.isfinite(normals).all(), label
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)
        # Smooth radial cylinder normals match outward XZ directions across every vertex, including UV seam copies.
        radial = np.stack([positions[:, 0], np.zeros(len(positions)), positions[:, 2]], axis=1)
        radial /= np.linalg.norm(radial, axis=1, keepdims=True)
        np.testing.assert_allclose(normals, radial, atol=1e-4)
        assert any("computed smooth unit vertex normals" in d for d in report["defaults"]), label

    vrm_path = tmp_path / "smooth_bust.vrm"
    vrm_path.write_bytes(vrm)
    report_val = _validate_vrm(vrm_path)
    assert report_val["issues"]["numErrors"] == 0

    # Authored corner["normal"] is preserved without triggering auto-computation.
    authored = bust.replace(corner={"normal": np.tile([0.0, 1.0, 0.0], (len(uvs), 1)).astype(np.float32)})
    glb_authored, rep_authored = kata.export_glb({**values, "part/body/bust": authored})
    authored_normals = _read_glb_accessor_vec(
        glb_authored, _gltf_json(glb_authored)["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]
    )
    np.testing.assert_allclose(authored_normals, np.tile([0.0, 1.0, 0.0], (len(authored_normals), 1)), atol=1e-5)
    assert not any("computed smooth unit vertex normals" in d for d in rep_authored["defaults"])


def test_vrm_mtoon_non_black_rim_emits_fresnel_power_default(tmp_path: Path) -> None:
    # Non-black rim without explicit fresnel_power emits VRM 1.0 default 5.0 (Blender addon defaults omitted to 1.0).
    vals_default = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": {"image": "image/albedo"}},
            "kata_toon": {"rim": {"color": [0.85, 0.80, 1.0], "lift": 0.08}},
            "draw": {},
        }
    )
    vrm_default, _ = kata.export_vrm(vals_default, meta=META)
    mtoon_default = _gltf_json(vrm_default)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon_default["parametricRimColorFactor"] == pytest.approx([0.85, 0.80, 1.0])
    assert mtoon_default["parametricRimFresnelPowerFactor"] == pytest.approx(5.0)
    out = tmp_path / "rim_default.vrm"
    out.write_bytes(vrm_default)
    assert _validate_vrm(out)["issues"]["numErrors"] == 0

    # map_for_export preserves the explicit default 5.0 as well.
    mapped, _ = kata.map_for_export(vals_default, "vrm1")
    mat_preview = mapped["material/skin"]
    assert isinstance(mat_preview, Data)
    assert mat_preview.value["kata_toon"]["rim"]["fresnel_power"] == pytest.approx(5.0)

    # Textured rim without explicit fresnel_power also emits 5.0 alongside white rim factor.
    rim_img = Image(np.full((2, 2, 4), [200, 150, 255, 255], dtype=np.uint8), "srgb")
    vals_tex = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": {"image": "image/albedo"}},
            "kata_toon": {"rim": {"color": {"image": "image/rim"}}},
            "draw": {},
        }
    )
    vals_tex["image/rim"] = rim_img
    vrm_tex, _ = kata.export_vrm(vals_tex, meta=META)
    mtoon_tex = _gltf_json(vrm_tex)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon_tex["parametricRimColorFactor"] == pytest.approx([1.0, 1.0, 1.0])
    assert mtoon_tex["parametricRimFresnelPowerFactor"] == pytest.approx(5.0)

    # Explicit fresnel_power (including 0.0) is preserved verbatim.
    for explicit in (3.25, 0.0):
        vals_explicit = _humanoid_values(
            material_data={
                "open_pbr": {"base_color": {"image": "image/albedo"}},
                "kata_toon": {"rim": {"color": [0.85, 0.80, 1.0], "fresnel_power": explicit}},
                "draw": {},
            }
        )
        vrm_explicit, _ = kata.export_vrm(vals_explicit, meta=META)
        mtoon_explicit = _gltf_json(vrm_explicit)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
        assert mtoon_explicit["parametricRimFresnelPowerFactor"] == pytest.approx(explicit)

    # Black rim [0, 0, 0] does not unnecessarily emit parametricRimFresnelPowerFactor.
    vals_black = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": {"image": "image/albedo"}},
            "kata_toon": {"rim": {"color": [0.0, 0.0, 0.0]}},
            "draw": {},
        }
    )
    vrm_black, _ = kata.export_vrm(vals_black, meta=META)
    mtoon_black = _gltf_json(vrm_black)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert "parametricRimFresnelPowerFactor" not in mtoon_black


def test_pose_driver_in_drivers_slot_does_not_crash_glb_or_vrm_export(tmp_path: Path) -> None:
    values = _humanoid_values()
    pose_driver = Data(
        {
            "kind": "pose_driver",
            "driver_joints": ["UpperArm.L"],
            "driven_joints": ["LowerArm.L"],
            "morphs": [],
            "controls": [],
            "sample_names": ["s0"],
        },
        {"centers": np.zeros((1, 3), dtype=np.float64), "weights": np.zeros((1, 6), dtype=np.float64)},
    )
    values["drivers"] = pose_driver

    glb_bytes, glb_report = kata.export_glb(values)
    assert glb_bytes[:4] == b"glTF"
    assert any(
        entry["kind"] == "dropped" and "pose_driver" in entry["note"] and "export_usd" in entry["note"]
        for entry in glb_report["manifest"]
    )

    vrm_bytes, vrm_report = kata.export_vrm(values, meta=META, mapping={"bones": BONES, "expressions": {}})
    assert vrm_bytes[:4] == b"glTF"
    assert any(
        entry["kind"] == "dropped" and "pose_driver" in entry["note"] and "export_usd" in entry["note"]
        for entry in vrm_report["manifest"]
    )
    out = tmp_path / "with_pose_driver.vrm"
    out.write_bytes(vrm_bytes)
    assert _validate_vrm(out)["issues"]["numErrors"] == 0

    # Mixed driver mapping keeps valid VRM node constraints and drops only nested pose_driver entries.
    mixed = {
        "LowerArm.L": {"source": "UpperArm.L", "weight": 0.5, "roll": "X"},
        "psd_arm": pose_driver.to_plain(),
    }
    vrm_mixed, mixed_report = kata.export_vrm(
        values, meta=META, mapping={"bones": BONES, "expressions": {}}, drivers=mixed
    )
    root_mixed = _gltf_json(vrm_mixed)
    assert "VRMC_node_constraint" in root_mixed["extensionsUsed"]
    assert any(
        entry["kind"] == "dropped" and entry["subject"] == "driver psd_arm" for entry in mixed_report["manifest"]
    )


def test_vrm1_expressions_options_material_color_texture_transform_and_overrides(tmp_path: Path) -> None:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    values["part/head/face"] = face.replace(
        point={
            "morph/smile": np.tile([0.0, 0.01, 0.0], (4, 1)).astype(np.float32),
            "morph/relaxed": np.tile([0.0, 0.005, 0.0], (4, 1)).astype(np.float32),
        }
    )
    mapping = {
        "bones": BONES,
        "expressions": {
            "eye.blink": [{"part": "part/head/face", "morph": "blink", "weight": 1.0}],
            "happy": [{"part": "part/head/face", "morph": "smile", "weight": 1.0}],
            "relaxed": {
                "morphs": [{"part": "part/head/face", "morph": "relaxed", "weight": 1.0}],
                "override_blink": "none",
            },
            "fx.blush": {
                "material_colors": [
                    {"material": "material/skin", "type": "color", "target_value": [1.0, 0.6, 0.6, 1.0]}
                ],
                "is_binary": True,
                "override_mouth": "blend",
            },
            "eye.star": {
                "texture_transforms": [{"material": "skin", "scale": [0.5, 0.5], "offset": [0.5, 0.0]}],
                "is_binary": True,
            },
        },
    }
    vrm_bytes, report = kata.export_vrm(values, meta=META, mapping=mapping)
    out = tmp_path / "expr_options.vrm"
    out.write_bytes(vrm_bytes)
    assert _validate_vrm(out)["issues"]["numErrors"] == 0

    root = _gltf_json(vrm_bytes)
    exprs = root["extensions"]["VRMC_vrm"]["expressions"]
    assert exprs["preset"]["happy"]["overrideBlink"] == "block"
    assert any(
        e["kind"] == "defaulted" and e["subject"] == "expression happy" and "override_blink" in e["note"]
        for e in report["manifest"]
    )
    # Explicit override_blink="none" is respected.
    assert "overrideBlink" not in exprs["preset"]["relaxed"]
    blush = exprs["custom"]["fx.blush"]
    assert blush["isBinary"] is True
    assert blush["overrideMouth"] == "blend"
    assert blush["materialColorBinds"] == [
        {"material": 0, "type": "color", "targetValue": pytest.approx([1.0, 0.6, 0.6, 1.0])}
    ]
    star = exprs["custom"]["eye.star"]
    assert star["isBinary"] is True
    assert star["textureTransformBinds"] == [
        {"material": 0, "scale": pytest.approx([0.5, 0.5]), "offset": pytest.approx([0.5, 0.0])}
    ]

    # Round-trip back via kata.io.external.read with zero expression losses.
    back, read_report = kata.io.external.read(out)
    assert not any("VRMC_vrm expression" in loss for loss in read_report["losses"]), read_report["losses"]
    back_map = back["mapping"]
    assert isinstance(back_map, Data)
    back_exprs = back_map.to_plain()["expressions"]
    assert back_exprs["happy"]["override_blink"] == "block"
    assert isinstance(back_exprs["relaxed"], list)
    assert back_exprs["fx.blush"]["is_binary"] is True
    assert back_exprs["fx.blush"]["override_mouth"] == "blend"
    assert back_exprs["fx.blush"]["material_colors"] == [
        {"material": "skin", "type": "color", "target_value": pytest.approx([1.0, 0.6, 0.6, 1.0])}
    ]
    assert back_exprs["eye.star"]["texture_transforms"] == [
        {"material": "skin", "scale": pytest.approx([0.5, 0.5]), "offset": pytest.approx([0.5, 0.0])}
    ]


def test_vrm1_meta_thumbnail_image_embeds_and_validates(tmp_path: Path) -> None:
    values = _humanoid_values()
    thumb = Image(np.full((4, 4, 4), [64, 128, 220, 255], dtype=np.uint8), "srgb")
    values["image/thumb"] = thumb

    # 1. Slot path "image/<slot>" (image is unused by any material, must not be pruned).
    vrm_slot, report_slot = kata.export_vrm(
        values,
        meta={**META, "thumbnailImage": "image/thumb"},
        mapping={"bones": BONES, "expressions": {}},
    )
    root_slot = _gltf_json(vrm_slot)
    thumb_idx = root_slot["extensions"]["VRMC_vrm"]["meta"]["thumbnailImage"]
    assert isinstance(thumb_idx, int)
    assert 0 <= thumb_idx < len(root_slot["images"])
    assert root_slot["images"][thumb_idx]["name"] == "thumb"
    assert any(e["subject"] == "meta.thumbnailImage" for e in report_slot["manifest"])
    out_slot = tmp_path / "thumb_slot.vrm"
    out_slot.write_bytes(vrm_slot)
    assert _validate_vrm(out_slot)["issues"]["numErrors"] == 0

    # 2. Inline Image value in meta["thumbnailImage"].
    vrm_inline, _ = kata.export_vrm(
        _humanoid_values(),
        meta={**META, "thumbnailImage": thumb},
        mapping={"bones": BONES, "expressions": {}},
    )
    root_inline = _gltf_json(vrm_inline)
    inline_idx = root_inline["extensions"]["VRMC_vrm"]["meta"]["thumbnailImage"]
    assert isinstance(inline_idx, int)
    assert 0 <= inline_idx < len(root_inline["images"])
    out_inline = tmp_path / "thumb_inline.vrm"
    out_inline.write_bytes(vrm_inline)
    assert _validate_vrm(out_inline)["issues"]["numErrors"] == 0


def test_vrm1_aim_constraint_and_proximal_twist_export_roundtrip(tmp_path: Path) -> None:
    values = _humanoid_values()
    skel = values["skeleton"]
    assert isinstance(skel, Skeleton)
    twisted = rig.twist_chain(skel, "UpperArm.L", "LowerArm.L", count=2, mode="proximal")
    grown = twisted["skeleton"]
    drivers = twisted["drivers"]
    assert isinstance(grown, Skeleton)
    assert isinstance(drivers, Data)
    assert all(0.0 <= float(d["weight"]) <= 1.0 for d in drivers.value.values())
    values["skeleton"] = grown
    values["drivers"] = drivers

    vrm_bytes, _ = kata.export_vrm(values, meta=META, mapping={"bones": BONES, "expressions": {}})
    out = tmp_path / "proximal_twist.vrm"
    out.write_bytes(vrm_bytes)
    assert _validate_vrm(out)["issues"]["numErrors"] == 0

    root = _gltf_json(vrm_bytes)
    assert "VRMC_node_constraint" in root["extensionsUsed"]
    nodes_by_name = {n["name"]: n for n in root["nodes"]}
    swing_ext = nodes_by_name["twist.UpperArm.L.swing"]["extensions"]["VRMC_node_constraint"]
    assert swing_ext["constraint"]["aim"]["aimAxis"] == "PositiveX"
    assert swing_ext["constraint"]["aim"]["weight"] == pytest.approx(1.0)

    back, read_report = kata.io.external.read(out)
    assert not any("VRMC_node_constraint" in loss for loss in read_report["losses"])
    back_drivers = back["drivers"]
    assert isinstance(back_drivers, Data)
    assert back_drivers.value["twist.UpperArm.L.swing"]["aim"] == "PositiveX"
    assert back_drivers.value["twist.UpperArm.L.01"]["roll"] == "X"


def test_skin_on_driven_joints_follows_the_limb_in_plain_gltf(tmp_path: Path) -> None:
    values = _apose_arm_values()
    skeleton = values["skeleton"]
    assert isinstance(skeleton, Skeleton)
    values |= rig.twist_chain(skeleton, "UpperArm.L", "LowerArm.L", count=2, mode="proximal")
    grown = values["skeleton"]
    assert isinstance(grown, Skeleton)
    row = np.arange(4)
    names = ["twist.UpperArm.L.swing", "twist.UpperArm.L.frame", "twist.UpperArm.L.01", "twist.UpperArm.L.02"]
    at = rig.world_matrices(grown)[grown.names.index(names[3]), :3, 3]
    values["part/sleeve"] = Geometry.polygons(at + 0.02 * np.eye(4)[:, :3], [[0, 1, 2], [0, 2, 3]]).replace(
        point={"skin_joint": [[grown.names.index(names[i])] for i in row], "skin_weight": np.ones((4, 1))},
        whole={"joints": grown.names},
    )
    blob, report = kata.export_glb(values)
    told = {e["subject"]: e["note"] for e in report["manifest"] if e["subject"].startswith("driver ")}
    assert set(told) == {f"driver {name}" for name in names if not name.endswith("frame")}
    assert all("its skin now follows UpperArm.L" in note for note in told.values())
    file = tmp_path / "plain.glb"
    file.write_bytes(blob)
    back = kata.io.external.read(file)[0]
    rest, sleeve = back["skeleton"], back["part/sleeve"]
    assert isinstance(rest, Skeleton)
    assert isinstance(sleeve, Geometry)
    posed = skin.pose_skin(sleeve, rig.pose_skeleton(rest, turns={"UpperArm.L": {"z": 60}}))
    before, after = (
        rig.world_matrices(s)[rest.names.index("UpperArm.L")]
        for s in (rest, rig.pose_skeleton(rest, turns={"UpperArm.L": {"z": 60}}))
    )
    points = np.c_[sleeve.point["position"], np.ones(len(sleeve.point["id"]))]
    np.testing.assert_allclose(posed.point["position"], (points @ (after @ np.linalg.inv(before)).T)[:, :3], atol=1e-5)


def test_khr_texture_transform_roundtrips_glb_and_vrm(tmp_path: Path) -> None:
    tf_pbr = {"offset": [0.25, 0.5], "scale": [0.5, 0.5], "rotation": 0.25}
    tf_toon = {"offset": [0.1, 0.2], "scale": [2.0, 2.0]}
    values = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": {"image": "image/albedo", "transform": tf_pbr}},
            "kata_toon": {"shade_color": {"image": "image/albedo", "transform": tf_toon}},
            "draw": {},
        }
    )
    vrm_bytes, _ = kata.export_vrm(values, meta=META, mapping={"bones": BONES, "expressions": {}})
    out = tmp_path / "tex_transform.vrm"
    out.write_bytes(vrm_bytes)
    assert _validate_vrm(out)["issues"]["numErrors"] == 0

    root = _gltf_json(vrm_bytes)
    assert "KHR_texture_transform" in root["extensionsUsed"]
    mat = root["materials"][0]
    pbr_tf = mat["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]["KHR_texture_transform"]
    assert pbr_tf["offset"] == pytest.approx(tf_pbr["offset"])
    assert pbr_tf["scale"] == pytest.approx(tf_pbr["scale"])
    assert pbr_tf["rotation"] == pytest.approx(tf_pbr["rotation"])
    toon_tf = mat["extensions"]["VRMC_materials_mtoon"]["shadeMultiplyTexture"]["extensions"]["KHR_texture_transform"]
    assert toon_tf["offset"] == pytest.approx(tf_toon["offset"])
    assert toon_tf["scale"] == pytest.approx(tf_toon["scale"])

    back, read_report = kata.io.external.read(out)
    assert not any("texture.extensions" in loss for loss in read_report["losses"]), read_report["losses"]
    mat_back = back["material/skin"]
    assert isinstance(mat_back, Data)
    got_pbr_tf = mat_back.value["open_pbr"]["base_color"]["transform"]
    assert got_pbr_tf["offset"] == pytest.approx(tf_pbr["offset"])
    assert got_pbr_tf["scale"] == pytest.approx(tf_pbr["scale"])
    assert got_pbr_tf["rotation"] == pytest.approx(tf_pbr["rotation"])
    got_toon_tf = mat_back.value["kata_toon"]["shade_color"]["transform"]
    assert got_toon_tf["offset"] == pytest.approx(tf_toon["offset"])
    assert got_toon_tf["scale"] == pytest.approx(tf_toon["scale"])


def _run_three_vrm_probe(vrm_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    tools = TOOLS / "vrm-validator"
    if not (tools / "node_modules/@pixiv/three-vrm").is_dir():
        pytest.skip("run pixi run vrm-validator to install three-vrm")
    node = shutil.which("node")
    assert node is not None
    script = r"""
import { readFileSync } from "node:fs";
import { VRMLoaderPlugin } from "@pixiv/three-vrm";
import { Quaternion, Vector3 } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

globalThis.self = globalThis;
globalThis.createImageBitmap = async () => ({ width: 1, height: 1, close() {} });

const [file, rawCfg] = process.argv.slice(1);
const cfg = JSON.parse(rawCfg);
const loader = new GLTFLoader().register((parser) => new VRMLoaderPlugin(parser));
const bytes = readFileSync(file);
const asset = await loader.parseAsync(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length), "");
const vrm = asset.userData.vrm;
const gltfNodes = await asset.parser.getDependencies("node");
const byName = new Map();
(asset.parser.json.nodes || []).forEach((n, idx) => {
  if (n && n.name) byName.set(n.name, gltfNodes[idx]);
});
vrm.scene.updateMatrixWorld(true);

const worldState = (name) => {
  const obj = byName.get(name);
  if (!obj) throw new Error(`missing node ${name}`);
  const pos = new Vector3();
  const quat = new Quaternion();
  obj.getWorldPosition(pos);
  obj.getWorldQuaternion(quat);
  return { pos: pos.toArray(), quat: [quat.x, quat.y, quat.z, quat.w], localQ: obj.quaternion.toArray() };
};

const before = {};
for (const name of cfg.observe) before[name] = worldState(name);

vrm.update(1 / 60);
vrm.scene.updateMatrixWorld(true);
const afterRest = {};
for (const name of cfg.observe) afterRest[name] = worldState(name);

if (vrm.humanoid) vrm.humanoid.autoUpdateHumanBones = false;
const posed = {};
for (const [label, turns] of Object.entries(cfg.poses || {})) {
  // Restore rest local rotations for all turned nodes before each pose.
  for (const [jName, origQ] of Object.entries(cfg.restReset || {})) {
    const o = byName.get(jName);
    o.quaternion.set(origQ[0], origQ[1], origQ[2], origQ[3]);
  }
  for (const [jName, [ax, ay, az, deg]] of Object.entries(turns)) {
    const o = byName.get(jName);
    const axis = new Vector3(ax, ay, az).normalize();
    const delta = new Quaternion().setFromAxisAngle(axis, (deg * Math.PI) / 180);
    o.quaternion.multiply(delta).normalize();
  }
  vrm.update(1 / 60);
  vrm.scene.updateMatrixWorld(true);
  const snap = {};
  for (const name of cfg.observe) snap[name] = worldState(name);
  posed[label] = snap;
}

const exprOverrides = {};
if (vrm.expressionManager && cfg.expressions) {
  for (const name of cfg.expressions) {
    const expr = vrm.expressionManager.getExpression(name);
    exprOverrides[name] = expr
      ? { overrideBlink: expr.overrideBlink, overrideLookAt: expr.overrideLookAt, overrideMouth: expr.overrideMouth }
      : null;
  }
}

process.stdout.write(JSON.stringify({ before, afterRest, posed, exprOverrides }));
"""
    raw = subprocess.check_output(  # noqa: S603
        [node, "--input-type=module", "-e", script, str(vrm_path), json.dumps(payload)],
        cwd=str(tools),
        text=True,
    )
    result: dict[str, Any] = json.loads(raw)
    return result


def _quat_angle_deg(a: list[float] | NDArray[np.float64], b: list[float] | NDArray[np.float64]) -> float:
    qa = np.asarray(a, dtype=np.float64)
    qb = np.asarray(b, dtype=np.float64)
    qa = qa / np.linalg.norm(qa)
    qb = qb / np.linalg.norm(qb)
    dot = float(np.clip(abs(np.dot(qa, qb)), 0.0, 1.0))
    return float(np.rad2deg(2.0 * np.arccos(dot)))


def _mat_to_quat(rot: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    r = np.asarray(rot, dtype=np.float64)
    t = float(np.trace(r))
    if t > 0.0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
        return np.array(q)
    if r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
        return np.array(q)
    if r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
        return np.array(q)
    s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
    q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    return np.array(q)


def _assert_three_vrm_proximal_parity(
    vrm_path: Path,
    source_joint: str,
    prefix: str,
    poses: dict[str, tuple[list[float], float]],
) -> None:
    back, _ = kata.io.external.read(vrm_path)
    back_skel = back["skeleton"]
    back_drivers = back["drivers"]
    assert isinstance(back_skel, Skeleton)
    assert isinstance(back_drivers, Data)
    observed = [source_joint, f"{prefix}.swing", f"{prefix}.01", f"{prefix}.02", f"{prefix}.03"]
    orig_q = back_skel.joint["rotation"][back_skel.names.index(source_joint)].tolist()
    probe = _run_three_vrm_probe(
        vrm_path,
        {
            "observe": observed,
            "restReset": {source_joint: orig_q},
            "poses": {label: {source_joint: [*axis, deg]} for label, (axis, deg) in poses.items()},
        },
    )
    for jname in observed[1:]:
        assert _quat_angle_deg(probe["before"][jname]["quat"], probe["afterRest"][jname]["quat"]) < 0.01
        np.testing.assert_allclose(probe["before"][jname]["pos"], probe["afterRest"][jname]["pos"], atol=1e-5)
    for label, (axis, deg) in poses.items():
        turn = {"axis": axis, "degrees": deg}
        kata_posed = rig.pose_skeleton(back_skel, turns={source_joint: turn}, drivers=back_drivers, space="local")
        kw = rig.world_matrices(kata_posed)
        for jname in observed[1:]:
            kata_q = _mat_to_quat(kw[kata_posed.names.index(jname), :3, :3])
            assert _quat_angle_deg(kata_q, probe["posed"][label][jname]["quat"]) < 0.1


@pytest.mark.parametrize("bound_to", ["twist.UpperArm.L.02", "twist.UpperArm.L.frame"])
def test_vrm1_apose_to_tpose_proximal_twist_has_zero_rest_snap(tmp_path: Path, bound_to: str) -> None:
    values = _humanoid_values()
    base_skel = values["skeleton"]
    assert isinstance(base_skel, Skeleton)
    trans = base_skel.joint["translation"].copy()
    arm_len = float(np.linalg.norm(trans[base_skel.names.index("LowerArm.L")]))
    diag = arm_len / np.sqrt(2.0)
    trans[base_skel.names.index("LowerArm.L")] = [diag, -diag, 0.0]
    trans[base_skel.names.index("Hand.L")] = [diag, -diag, 0.0]
    a_skel = rig.pose_skeleton(Skeleton(base_skel.names, dict(base_skel.joint) | {"translation": trans}), bake=True)

    tw_arm = rig.twist_chain(a_skel, "UpperArm.L", "LowerArm.L", count=3, weights=[0.25, 0.5, 1.0], mode="proximal")
    arm_skel, arm_drivers = tw_arm["skeleton"], tw_arm["drivers"]
    assert isinstance(arm_skel, Skeleton)
    assert isinstance(arm_drivers, Data)
    tw2_idx = arm_skel.names.index("twist.UpperArm.L.02")
    tw2_pos = rig.world_matrices(arm_skel)[tw2_idx, :3, 3]
    tri_pts = np.vstack([tw2_pos, tw2_pos + np.array([0.02, 0.0, 0.0]), tw2_pos + np.array([0.0, 0.02, 0.0])])
    sleeve = Geometry.polygons(tri_pts, [0, 1, 2]).replace(
        point={
            "skin_joint": np.tile([arm_skel.names.index(bound_to), 0, 0, 0], (3, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)).astype(np.float32),
        },
        corner={"uv": np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)},
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"joints": list(arm_skel.names), "materials": ("material/skin",)},
    )
    values["skeleton"] = arm_skel
    values["drivers"] = arm_drivers
    values["part/sleeve"] = sleeve

    vrm_apose, report_apose = kata.export_vrm(values, meta=META, mapping={"bones": BONES, "expressions": {}})
    assert any("turned to the vrm1" in e["note"] for e in report_apose["manifest"])
    out_apose = tmp_path / "apose_proximal.vrm"
    out_apose.write_bytes(vrm_apose)
    assert _validate_vrm(out_apose)["issues"]["numErrors"] == 0

    back_a, _ = kata.io.external.read(out_apose)
    back_a_skel, back_sleeve = back_a["skeleton"], back_a["part/sleeve"]
    assert isinstance(back_a_skel, Skeleton)
    assert isinstance(back_sleeve, Geometry)
    back_worlds = rig.world_matrices(back_a_skel)
    upper_y = float(back_worlds[back_a_skel.names.index("UpperArm.L"), 1, 3])
    assert float(back_worlds[back_a_skel.names.index("twist.UpperArm.L.02"), 1, 3]) == pytest.approx(upper_y, abs=1e-4)
    assert float(back_sleeve.point["position"][0, 1]) == pytest.approx(upper_y, abs=1e-4)

    _assert_three_vrm_proximal_parity(
        out_apose,
        "UpperArm.L",
        "twist.UpperArm.L",
        {"roll_x_90": ([1.0, 0.0, 0.0], 90.0), "combo": ([1.0, 1.0, 0.5], 75.0)},
    )


def test_vrm1_angled_thigh_proximal_twist_matches_three_vrm(tmp_path: Path) -> None:
    thigh_values = _humanoid_values()
    t_skel = thigh_values["skeleton"]
    assert isinstance(t_skel, Skeleton)
    t_trans = t_skel.joint["translation"].copy()
    t_trans[t_skel.names.index("Shin.L")] = [0.20, -0.45, 0.0]
    t_skel = rig.pose_skeleton(Skeleton(t_skel.names, dict(t_skel.joint) | {"translation": t_trans}), bake=True)
    tw_leg = rig.twist_chain(t_skel, "Thigh.L", "Shin.L", count=3, weights=[0.25, 0.5, 1.0], mode="proximal")
    thigh_values["skeleton"] = tw_leg["skeleton"]
    thigh_values["drivers"] = tw_leg["drivers"]

    vrm_thigh, _ = kata.export_vrm(thigh_values, meta=META, mapping={"bones": BONES, "expressions": {}})
    out_thigh = tmp_path / "angled_thigh.vrm"
    out_thigh.write_bytes(vrm_thigh)
    assert _validate_vrm(out_thigh)["issues"]["numErrors"] == 0

    _assert_three_vrm_proximal_parity(
        out_thigh,
        "Thigh.L",
        "twist.Thigh.L",
        {
            "kick_x_90": ([1.0, 0.0, 0.0], 90.0),
            "twist_y_90": ([0.0, 1.0, 0.0], 90.0),
            "combo": ([1.0, 0.6, 0.4], 85.0),
        },
    )


def test_vrm1_explicit_override_look_at_none_preserved_when_morph_gaze_active(tmp_path: Path) -> None:
    values = _humanoid_values()
    face = values["part/head/face"]
    assert isinstance(face, Geometry)
    delta = np.tile([0.0, 0.01, 0.0], (4, 1)).astype(np.float32)
    values["part/head/face"] = face.replace(
        point={"morph/look_up": delta, "morph/look_down": -delta, "morph/blink_l": delta}
    )
    mapping = {
        "bones": BONES,
        "expressions": {
            "eye.look_up": [{"part": "part/head/face", "morph": "look_up", "weight": 1.0}],
            "eye.look_down": [{"part": "part/head/face", "morph": "look_down", "weight": 1.0}],
            "eye.blink": {
                "morphs": [{"part": "part/head/face", "morph": "blink", "weight": 1.0}],
                "override_look_at": "none",
            },
            "eye.blink.L": [{"part": "part/head/face", "morph": "blink_l", "weight": 1.0}],
        },
    }
    vrm_bytes, _ = kata.export_vrm(values, meta=META, mapping=mapping, look_at="expression")
    out = tmp_path / "override_look_at_none.vrm"
    out.write_bytes(vrm_bytes)
    assert _validate_vrm(out)["issues"]["numErrors"] == 0

    preset = _gltf_json(vrm_bytes)["extensions"]["VRMC_vrm"]["expressions"]["preset"]
    # Explicit override_look_at="none" on blink must not be overwritten to "blend".
    assert "overrideLookAt" not in preset["blink"]
    # Omitted override_look_at on blinkLeft still auto-defaults to "blend".
    assert preset["blinkLeft"]["overrideLookAt"] == "blend"

    back, _ = kata.io.external.read(out)
    back_map = back["mapping"]
    assert isinstance(back_map, Data)
    back_exprs = back_map.to_plain()["expressions"]
    assert isinstance(back_exprs["eye.blink"], list)
    assert back_exprs["eye.blink.L"]["override_look_at"] == "blend"

    probe = _run_three_vrm_probe(out, {"observe": [], "expressions": ["blink", "blinkLeft"]})
    assert probe["exprOverrides"]["blink"]["overrideLookAt"] == "none"
    assert probe["exprOverrides"]["blinkLeft"]["overrideLookAt"] == "blend"


def test_export_vrm_and_glb_round_trip_plane_collider_and_cone_hinge_limits(tmp_path: Path) -> None:
    values = _humanoid_values()
    skel = values["skeleton"]
    assert isinstance(skel, Skeleton)
    skel = rig.append_chains(
        skel,
        parent="Hips",
        chains=[[("Skirt.01", [0.1, 0.95, 0.1]), ("Skirt.02", [0.12, 0.75, 0.12]), ("Skirt.end", [0.14, 0.55, 0.14])]],
    )
    values["skeleton"] = skel
    plane_col = {
        "colliders": {
            "pelvis_plane": {
                "joint": "Hips",
                "shape": {"kind": "plane", "offset": [0.0, 0.0, 0.02], "normal": [0.0, 0.0, 1.0]},
            }
        },
        "collider_groups": {"pelvis": ["pelvis_plane"]},
    }
    sb, _ = rig.spring_bones(
        skel,
        chains={"skirt": ["Skirt.01", "Skirt.02", "Skirt.end"]},
        colliders=plane_col,
        center="Hips",
        limits=[{"kind": "cone", "angle": math.degrees(0.6)}, {"kind": "hinge", "angle": math.degrees(0.4)}],
    )
    values["spring_bones"] = sb

    vrm_bytes, _ = kata.export_vrm(values, meta=META)
    vrm_path = tmp_path / "extended_spring.vrm"
    vrm_path.write_bytes(vrm_bytes)

    root = _gltf_json(vrm_bytes)
    used = set(root["extensionsUsed"])
    assert {"VRMC_springBone", "VRMC_springBone_extended_collider", "VRMC_springBone_limit"} <= used
    col_json = root["extensions"]["VRMC_springBone"]["colliders"][0]
    assert col_json["shape"]["sphere"]["radius"] == 1000.0
    assert col_json["extensions"]["VRMC_springBone_extended_collider"]["shape"]["plane"]["normal"] == [0.0, 0.0, 1.0]
    joints_json = root["extensions"]["VRMC_springBone"]["springs"][0]["joints"]
    assert "cone" in joints_json[0]["extensions"]["VRMC_springBone_limit"]["limit"]
    assert "hinge" in joints_json[1]["extensions"]["VRMC_springBone_limit"]["limit"]
    assert "extensions" not in joints_json[2]

    back, read_report = kata.io.external.read(vrm_path)
    assert not any("VRMC_springBone" in loss or "dropped extensions" in loss for loss in read_report["losses"])
    back_sb = back["spring_bones"]
    assert isinstance(back_sb, Data)
    back_plain = back_sb.to_plain()
    assert back_plain["colliders"]["collider_0"]["shape"]["kind"] == "plane"
    assert back_plain["springs"][0]["joints"][0]["limit"]["kind"] == "cone"
    assert back_plain["springs"][0]["joints"][0]["limit"]["angle"] == pytest.approx(0.6, abs=1e-6)
    assert back_plain["springs"][0]["joints"][1]["limit"]["kind"] == "hinge"
    assert back_plain["springs"][0]["joints"][1]["limit"]["angle"] == pytest.approx(0.4, abs=1e-6)
    assert "limit" not in back_plain["springs"][0]["joints"][2]

    glb_bytes, _ = kata.export_glb(values)
    glb_path = tmp_path / "extended_spring.glb"
    glb_path.write_bytes(glb_bytes)
    glb_root = _gltf_json(glb_bytes)
    assert {"VRMC_springBone", "VRMC_springBone_extended_collider", "VRMC_springBone_limit"} <= set(
        glb_root["extensionsUsed"]
    )
    glb_back, glb_report = kata.io.external.read(glb_path)
    assert not any("VRMC_springBone" in loss or "dropped extensions" in loss for loss in glb_report["losses"])
    assert isinstance(glb_back["spring_bones"], Data)
    assert glb_back["spring_bones"].to_plain()["colliders"]["collider_0"]["shape"]["kind"] == "plane"

    assert _validate_vrm(vrm_path)["issues"]["numErrors"] == 0


def test_vrm_mtoon_reports_screen_space_rim_losses() -> None:
    rim = {
        "color": [0.85, 0.8, 1.0],
        "lighting_mix": 0.3,
        "fresnel_power": 6.0,
        "lift": 0.08,
        "depth_width_px": 2.5,
        "depth_threshold": 0.02,
    }
    values = _humanoid_values(
        material_data={
            "open_pbr": {"base_color": {"image": "image/albedo"}},
            "kata_toon": {"rim": rim},
            "draw": {},
        }
    )
    vrm, export_report = kata.export_vrm(values, meta=META)
    mtoon = _gltf_json(vrm)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon == {
        "parametricRimColorFactor": pytest.approx(rim["color"]),
        "rimLightingMixFactor": pytest.approx(rim["lighting_mix"]),
        "parametricRimFresnelPowerFactor": pytest.approx(rim["fresnel_power"]),
        "parametricRimLiftFactor": pytest.approx(rim["lift"]),
        "specVersion": "1.0",
    }
    preview, preview_report = kata.map_for_export(values, "vrm1")
    preview_material = preview["material/skin"]
    assert isinstance(preview_material, Data)
    assert preview_material.value["kata_toon"]["rim"] == {
        key: pytest.approx(rim[key]) for key in ("color", "lighting_mix", "fresnel_power", "lift")
    }
    for report in (export_report, preview_report):
        losses = {
            entry["note"]
            for entry in report["manifest"]
            if entry["kind"] == "dropped" and entry["subject"] == "material skin"
        }
        assert losses >= {
            "kata_toon.rim.depth_width_px unsupported in VRM 1.0 MToon",
            "kata_toon.rim.depth_threshold unsupported in VRM 1.0 MToon",
        }


@pytest.mark.parametrize("look_at", ["bone", pytest.param("auto", marks=pytest.mark.gpu)])
def test_face_rigs_round_trip_all_vrm_presets_and_expression_options(
    tmp_path: Path, look_at: Literal["bone", "auto"]
) -> None:
    bones = _bones()
    head = face_mask()
    head = _skinned(head.replace(point={"position": head.point["position"] + [0, 1.5, 0]}), bones)
    eyes, _ = face.eye_rig(head, bones)
    assert isinstance(eyes["face"], Geometry)
    assert isinstance(eyes["skeleton"], Skeleton)
    mouth, _ = face.mouth_rig(eyes["face"], eyes["skeleton"])
    assert isinstance(mouth["face"], Geometry)
    assert isinstance(mouth["skeleton"], Skeleton)
    brows, _ = face.brow_rig(mouth["face"], brows={"rest": [[0.02, 1.53], [0.04, 1.535], [0.052, 1.53]]})
    skin_mesh = brows["face"]
    assert isinstance(skin_mesh, Geometry)
    optics, _ = face.eye_layers(skin_mesh, mouth["skeleton"], roles=["iris"])
    cards, _ = layer.layer_strip(
        skin_mesh,
        strokes={"brow": {"on": "brow.L", "laid": True, "points": [[0, 0, 0, 0], [1, 0, 0, 0]], "width": 0.001}},
        mirror=True,
    )
    color = [1.0, 0.6, 0.6, 1.0]
    mixed, report = expression.expression_mix(
        [eyes["expressions"], mouth["expressions"], brows["expressions"]],
        compounds=True,
        options={
            "happy": {
                "override_blink": "block",
                "material_colors": [{"material": "material/skin", "type": "color", "target_value": color}],
            },
            "relaxed": {"override_blink": "none"},
            "angry": {"override_look_at": "blend", "is_binary": True, "override_mouth": "block"},
        },
    )
    assert not report["missing_compounds"]
    values: dict[str, Value] = {
        "skeleton": mouth["skeleton"],
        "head": skin_mesh.replace(
            face={"material": np.zeros(len(skin_mesh.face["id"]), dtype=np.uint16)},
            whole={"materials": ("material/skin",)},
        ),
        "brow": cards,
        "material/skin": Data({"open_pbr": {"base_color": [0.9, 0.8, 0.7]}}),
        "expression": mixed,
        **optics,
    }
    vrm, exported = kata.export_vrm(values, meta=META, look_at=look_at)
    assert not any("expression" in loss for loss in exported["losses"])
    presets = _gltf_json(vrm)["extensions"]["VRMC_vrm"]["expressions"]["preset"]
    assert set(presets) == set(json.loads(VRM1_PROFILE.read_text())["expressions"]["preset"])
    assert presets["neutral"] == {}
    assert all(pose["morphTargetBinds"] for key, pose in presets.items() if key != "neutral")
    assert all(0 <= bind["weight"] <= 1 for pose in presets.values() for bind in pose.get("morphTargetBinds", []))
    assert presets["happy"]["overrideBlink"] == "block"
    assert "overrideBlink" not in presets["relaxed"]
    assert presets["happy"]["materialColorBinds"][0]["targetValue"] == pytest.approx(color)
    out = tmp_path / "face.vrm"
    out.write_bytes(vrm)
    back, read_report = kata.io.external.read(out)
    assert not any("VRMC_vrm expression" in loss for loss in read_report["losses"]), read_report["losses"]
    mapping = back["mapping"]
    assert isinstance(mapping, Data)
    returned = mapping.to_plain()["expressions"]
    expected = {
        "eye.blink",
        "eye.blink.L",
        "eye.blink.R",
        "eye.look_up",
        "eye.look_down",
        "eye.look_left",
        "eye.look_right",
    }
    expected.update({"mouth.aa", "mouth.ih", "mouth.ou", "mouth.ee", "mouth.oh"})
    expected.update(native.protocol()["expressions"]["compounds"])
    assert expected <= returned.keys()
    happy = returned["happy"]
    assert happy["override_blink"] == "block"
    assert happy["material_colors"] == [{"material": "skin", "type": "color", "target_value": pytest.approx(color)}]
    assert len({b["part"] for b in happy["morphs"] if b["morph"] == "brow.up"}) == 2
    assert returned["angry"]["is_binary"] is True
    assert returned["angry"]["override_look_at"] == "blend"
    assert returned["angry"]["override_mouth"] == "block"


def test_expression_slot_material_only_pose_and_texture_transform(tmp_path: Path) -> None:
    values = _humanoid_values()
    table, _ = expression.expression_mix(
        binds={"fx.blush": {"morphs": []}},
        options={
            "fx.blush": {
                "is_binary": True,
                "texture_transforms": [{"material": "material/skin", "offset": [0.5, 0.0], "scale": [0.5, 1.0]}],
            }
        },
    )
    values["expression"] = table
    data, _ = kata.export_vrm(values, meta=META, mapping={"bones": BONES})
    path = tmp_path / "texture.vrm"
    path.write_bytes(data)
    back, report = kata.io.external.read(path)
    assert not any("VRMC_vrm expression" in loss for loss in report["losses"])
    mapping = back["mapping"]
    assert isinstance(mapping, Data)
    pose = mapping.to_plain()["expressions"]["fx.blush"]
    assert pose["is_binary"] is True
    assert pose["texture_transforms"] == [{"material": "skin", "offset": [0.5, 0.0], "scale": [0.5, 1.0]}]


def test_delivery_distinguishes_standard_eye_layers_and_alpha_modes() -> None:
    part = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    assert native.part_role("eye.cornea") == "eye"
    assert native.part_role("eye.L.cornea") == "eye"

    def twins(one: str, other: str, draw: dict[str, str | None] | None) -> bool:
        _, report = kata.export_glb(
            {
                one: part.replace(whole={"materials": ["a"]}),
                other: part.replace(whole={"materials": ["b"]}),
                "material/a": Data({"draw": {"alpha_mode": "opaque"}}),
                "material/b": Data({"draw": draw}),
            }
        )
        assert set(report["exported"].values()) == {one, other}
        return any("same space" in row["note"] for row in report["manifest"])

    assert not twins("eye/iris", "eye/cornea", {"alpha_mode": "opaque"})
    assert not twins("glass", "base", {"alpha_mode": "blend"})
    assert twins("copy", "base", {"alpha_mode": "opaque"})
    assert twins("copy", "base", None)
    assert twins("copy", "base", {"alpha_mode": None})


def test_pmx_opaque_material_imports_with_depth_write(tmp_path: Path) -> None:
    source = tmp_path / "opaque.pmx"
    source.write_bytes(_pmx_bytes())
    values, _ = kata.io.external.read(source)
    skin_material = values["material/skin"]
    assert isinstance(skin_material, Data)
    assert skin_material.value["draw"]["alpha_mode"] == "opaque"


@pytest.mark.parametrize(
    ("fmt", "kwargs", "expected"),
    [
        ("gltf", {"path": "out.glb"}, r"path: usd"),
        ("gltf", {"meta": META}, r"meta: vrm1"),
        ("gltf", {"image_files": {"image/a": "a.png"}}, r"image_files: mtlx, usd"),
        ("gltf", {"normals": "recompute"}, r"normals: vrm1"),
        ("gltf", {"normals": "transform"}, r"normals: vrm1"),
        ("gltf", {"look_at": "bone"}, r"look_at: vrm1"),
        ("gltf", {"look_at": "auto"}, r"look_at: vrm1"),
        ("gltf", {"look_at_output_scale": 15.0}, r"look_at_output_scale: vrm1"),
        ("gltf", {"look_at_ranges": 30.0}, r"look_at_ranges: vrm1"),
        ("gltf", {"first_person": {"part/a": "both"}}, r"first_person: vrm1"),
        ("gltf", {"include_non_deliver": True}, r"include_non_deliver: usd"),
        ("gltf", {"include_non_deliver": False}, r"include_non_deliver: usd"),
        ("gltf", {"look_at": "bone", "path": "out.glb"}, r"look_at: vrm1; path: usd"),
        ("vrm1", {"meta": META, "path": "out.vrm"}, r"path: usd"),
        ("vrm1", {"meta": META, "image_files": {"image/a": "a.png"}}, r"image_files: mtlx, usd"),
        ("vrm1", {"meta": META, "include_non_deliver": True}, r"include_non_deliver: usd"),
        ("mtlx", {"path": "out.mtlx"}, r"path: usd"),
        ("mtlx", {"meta": META}, r"meta: vrm1"),
        ("mtlx", {"mapping": {"bones": {}}}, r"mapping: gltf, vrm1, usd"),
        ("mtlx", {"drivers": {}}, r"drivers: gltf, vrm1, usd"),
        ("mtlx", {"spring_bones": {"springs": []}}, r"spring_bones: gltf, vrm1, usd"),
        ("mtlx", {"shading_normals": "keep"}, r"shading_normals: gltf, vrm1"),
        ("mtlx", {"normals": "recompute"}, r"normals: vrm1"),
        ("mtlx", {"look_at": "bone"}, r"look_at: vrm1"),
        ("mtlx", {"include_non_deliver": True}, r"include_non_deliver: usd"),
        ("usd", {"meta": META}, r"meta: vrm1"),
        ("usda", {"normals": "recompute"}, r"normals: vrm1"),
        ("usdc", {"shading_normals": "keep"}, r"shading_normals: gltf, vrm1"),
        ("usdz", {"look_at": "bone"}, r"look_at: vrm1"),
        ("usd", {"look_at_output_scale": 10.0}, r"look_at_output_scale: vrm1"),
        ("usd", {"look_at_ranges": 20.0}, r"look_at_ranges: vrm1"),
        ("usd", {"first_person": {"part/a": "both"}}, r"first_person: vrm1"),
    ],
)
def test_export_rejects_unsupported_format_options(
    fmt: Literal["gltf", "vrm1", "mtlx", "usd", "usda", "usdc", "usdz"],
    kwargs: dict[str, Any],
    expected: str,
) -> None:
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    with pytest.raises(ValueError, match=expected):
        kata.export({"part/tri": tri}, fmt, **kwargs)


def test_export_path_error_explains_writing_returned_output(tmp_path: Path) -> None:
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    out = tmp_path / "never_created.glb"
    options: dict[str, Any] = {"path": out}
    with pytest.raises(ValueError, match=r"path: usd.*Only USD.*the returned bytes") as glb_err:
        kata.export({"part/tri": tri}, "gltf", **options)
    assert "XML" not in str(glb_err.value)
    assert not out.exists()

    mtlx_out = tmp_path / "never_created.mtlx"
    mtlx_options: dict[str, Any] = {"path": mtlx_out}
    with pytest.raises(ValueError, match=r"path: usd.*Only USD.*XML document in the returned dict"):
        kata.export({"part/tri": tri}, "mtlx", **mtlx_options)
    assert not mtlx_out.exists()


def test_export_profile_path_rejects_unsupported_options(tmp_path: Path) -> None:
    values = _humanoid_values()
    out = tmp_path / "never_created.vrm"
    with_path: dict[str, Any] = {"meta": META, "path": out}
    with pytest.raises(ValueError, match=r"path: usd.*the returned bytes"):
        kata.export(values, VRM1_PROFILE, **with_path)
    assert not out.exists()
    with_deliver: dict[str, Any] = {"meta": META, "include_non_deliver": True}
    with pytest.raises(ValueError, match=r"include_non_deliver: usd"):
        kata.export(values, VRM1_PROFILE, **with_deliver)


def test_export_unknown_format_reports_format_before_options() -> None:
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    bad_fmt: Any = "fbx"
    options: dict[str, Any] = {"path": "out.fbx"}
    with pytest.raises(ValueError, match="unknown export format"):
        kata.export({"part/tri": tri}, bad_fmt, **options)
