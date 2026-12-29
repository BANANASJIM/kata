"""Reading external 3D files (glTF/GLB, VRM, FBX, PMX) into Kata values and loading them via a Library."""

from __future__ import annotations

import json
import struct
import zlib
from base64 import b64encode
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms.shading import material_set
from kata.algorithms.source import load
from kata.core import packing
from kata.core.value import Data, Geometry, Image, Skeleton
from kata.kernels import materialx

if TYPE_CHECKING:
    from pathlib import Path


def _png_rgba(r: int, g: int, b: int, a: int = 255) -> bytes:
    """A valid 1x1 RGBA PNG."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    raw = bytes([0, r, g, b, a])
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def _gltf_buffer(chunks: list[bytes]) -> tuple[str, list[dict[str, int]]]:
    blob = bytearray()
    views: list[dict[str, int]] = []
    for raw in chunks:
        pad = (-len(blob)) % 4
        blob.extend(b"\x00" * pad)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)})
        blob.extend(raw)
    return f"data:application/octet-stream;base64,{b64encode(bytes(blob)).decode()}", views


def _skinned_gltf(
    *,
    vrm: bool = False,
) -> dict[str, Any]:
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
    normals = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype="<f4")
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype="<f4")
    indices = np.array([0, 1, 2], dtype="<u4")
    joints = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype="<u2")
    weights = np.array([[0.7, 0.3, 0, 0], [1, 0, 0, 0], [0.5, 0.5, 0, 0]], dtype="<f4")
    morph_pos = np.array([[0, 0.1, 0], [0, 0.2, 0], [0, 0, 0]], dtype="<f4")
    morph_nrm = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype="<f4")
    ibms = np.stack([np.eye(4, dtype="<f4"), np.eye(4, dtype="<f4")])
    uri, views = _gltf_buffer(
        [
            positions.tobytes(),
            normals.tobytes(),
            uvs.tobytes(),
            indices.tobytes(),
            joints.tobytes(),
            weights.tobytes(),
            morph_pos.tobytes(),
            morph_nrm.tobytes(),
            ibms.tobytes(),
        ]
    )
    albedo = _png_rgba(200, 120, 80, 255)
    normal_map = _png_rgba(128, 128, 255, 255)
    material: dict[str, Any] = {
        "name": "skin",
        "pbrMetallicRoughness": {
            "baseColorFactor": [1, 1, 1, 1],
            "baseColorTexture": {"index": 0},
        },
        "normalTexture": {"index": 1},
    }
    if vrm:
        material["extensions"] = {
            "VRMC_materials_mtoon": {
                "specVersion": "1.0",
                "shadeColorFactor": [0.8, 0.7, 0.7],
            }
        }
    root_node: dict[str, Any] = {"name": "hips", "children": [1], "translation": [0, 1, 0]}
    child_node: dict[str, Any] = {"name": "spine", "translation": [0, 0.2, 0]}
    if vrm:
        child_node["extensions"] = {
            "VRMC_node_constraint": {
                "specVersion": "1.0",
                "constraint": {"rotation": {"source": 0, "weight": 0.5}},
            }
        }
    mesh_node: dict[str, Any] = {"name": "body", "mesh": 0, "skin": 0}
    doc: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": uri, "byteLength": sum(v["byteLength"] for v in views)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": 3, "type": "SCALAR"},
            {"bufferView": 4, "componentType": 5123, "count": 3, "type": "VEC4"},
            {"bufferView": 5, "componentType": 5126, "count": 3, "type": "VEC4"},
            {
                "bufferView": 6,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [0, 0.2, 0],
            },
            {"bufferView": 7, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 8, "componentType": 5126, "count": 2, "type": "MAT4"},
        ],
        "images": [
            {"name": "albedo", "uri": f"data:image/png;base64,{b64encode(albedo).decode()}"},
            {"name": "normal", "uri": f"data:image/png;base64,{b64encode(normal_map).decode()}"},
        ],
        "textures": [{"source": 0}, {"source": 1}],
        "materials": [material],
        "meshes": [
            {
                "name": "body",
                "extras": {"targetNames": ["smile"]},
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                            "JOINTS_0": 4,
                            "WEIGHTS_0": 5,
                        },
                        "indices": 3,
                        "material": 0,
                        "targets": [{"POSITION": 6, "NORMAL": 7}],
                    }
                ],
            }
        ],
        "skins": [{"joints": [0, 1], "inverseBindMatrices": 8}],
        "nodes": [root_node, child_node, mesh_node],
        "scenes": [{"nodes": [0, 2]}],
        "scene": 0,
        "cameras": [{"type": "perspective", "perspective": {"yfov": 0.7, "znear": 0.01}}],
    }
    if vrm:
        doc["extensionsUsed"] = ["VRMC_vrm", "VRMC_materials_mtoon", "VRMC_node_constraint"]
        doc["extensions"] = {
            "VRMC_vrm": {
                "specVersion": "1.0",
                "meta": {"name": "test"},
                "humanoid": {"humanBones": {"hips": {"node": 0}, "spine": {"node": 1}}},
                "expressions": {
                    "preset": {
                        "happy": {"morphTargetBinds": [{"node": 2, "index": 0, "weight": 1.0}]},
                    }
                },
            }
        }
    return doc


def _pmx_bytes() -> bytes:
    def text(value: str) -> bytes:
        raw = value.encode()
        return struct.pack("<i", len(raw)) + raw

    out = b"PMX " + struct.pack("<f", 2.0) + bytes([8, 1, 0, 1, 1, 1, 1, 1, 1])
    out += b"".join(text(name) for name in ["m", "", "", ""])
    vertices = [(0, 0, 0), (1, 0, 0), (0, 10, 0)]
    out += struct.pack("<i", len(vertices))
    for vertex in vertices:
        out += struct.pack("<3f3f2f", *vertex, 0, 0, -1, 0, 0) + bytes([0, 0]) + struct.pack("<f", 1)
    out += struct.pack("<i", 3) + bytes([0, 1, 2]) + struct.pack("<i", 0)
    out += (
        struct.pack("<i", 1) + text("skin") + text("") + struct.pack("<4f", 1, 1, 1, 1) + struct.pack("<7f", *[0] * 7)
    )
    out += bytes([0]) + struct.pack("<5f", *[0] * 5) + struct.pack("<bb", -1, -1) + bytes([0, 1, 0]) + text("")
    out += struct.pack("<i", 3)
    out += struct.pack("<i", 1) + text("root") + text("") + struct.pack("<3f", 0, 0, 0) + struct.pack("<b", -1)
    out += struct.pack("<i", 0) + struct.pack("<H", 0) + struct.pack("<3f", 0, 1, 0)
    return out + struct.pack("<iiii", 0, 0, 0, 0)


def _ascii_fbx() -> str:
    return """\
; FBX 7.4.0 project file
FBXHeaderExtension: {
    FBXHeaderVersion: 1003
    FBXVersion: 7400
}
GlobalSettings: {
    Version: 1000
    Properties70: {
        P: "UnitScaleFactor", "double", "Number", "", 100
    }
}
Objects: {
    Geometry: 100, "Geometry::tri", "Mesh" {
        Vertices: *9 { a: 0,0,0, 1,0,0, 0,1,0 }
        PolygonVertexIndex: *3 { a: 0,1,-3 }
        GeometryVersion: 124
    }
    Model: 200, "Model::tri", "Mesh" {
        Version: 232
        Properties70: {}
    }
    NodeAttribute: 300, "NodeAttribute::cam", "Camera" {}
    Model: 301, "Model::cam", "Camera" {
        Version: 232
        Properties70: {}
    }
}
Connections: {
    C: "OO", 100, 200
    C: "OO", 200, 0
    C: "OO", 300, 301
    C: "OO", 301, 0
}
"""


def test_read_gltf_values_and_colorspaces(tmp_path: Path) -> None:
    file = tmp_path / "model.gltf"
    file.write_text(json.dumps(_skinned_gltf()))
    values, report = kata.io.external.read(file)

    assert set(values) == {"part/body", "skeleton", "material/skin", "image/albedo", "image/normal"}
    assert set(report) == {"losses", "defaults", "warnings"}
    assert any("cameras" in note for note in report["losses"])
    assert any("morph normal deltas" in note for note in report["losses"])

    part = values["part/body"]
    assert isinstance(part, Geometry)
    assert part.point["position"].shape == (3, 3)
    assert part.corner["normal"].shape == (3, 3)
    assert part.corner["uv"].shape == (3, 2)
    assert "morph/smile" in part.point
    assert part.point["skin_joint"].shape == (3, 4)
    assert part.point["skin_weight"].shape == (3, 4)
    assert list(part.whole["joints"]) == ["hips", "spine"]
    assert list(part.whole["materials"]) == ["material/skin"]
    np.testing.assert_array_equal(part.face["material"], [0])

    skeleton = values["skeleton"]
    assert isinstance(skeleton, Skeleton)
    assert skeleton.names == ("hips", "spine")
    np.testing.assert_array_equal(skeleton.joint["parent"], [-1, 0])
    np.testing.assert_allclose(skeleton.joint["translation"], [[0.0, 1.0, 0.0], [0.0, 0.2, 0.0]])
    np.testing.assert_array_equal(skeleton.joint["inherit_scale"], [True, True])
    np.testing.assert_array_equal(skeleton.joint["follow"], [-1, -1])

    material = values["material/skin"]
    assert isinstance(material, Data)
    assert material.value["open_pbr"]["base_color"] == {"image": "image/albedo"}
    assert material.value["open_pbr"]["geometry_normal"] == {"image": "image/normal"}

    albedo, normal_map = values["image/albedo"], values["image/normal"]
    assert isinstance(albedo, Image)
    assert isinstance(normal_map, Image)
    assert (albedo.colorspace, normal_map.colorspace) == ("srgb", "linear")
    assert albedo.pixels.shape == (1, 1, 4)
    assert albedo.pixels.dtype == np.uint8
    np.testing.assert_array_equal(albedo.pixels[0, 0], [200, 120, 80, 255])
    np.testing.assert_array_equal(normal_map.pixels[0, 0], [128, 128, 255, 255])


def test_imported_values_enter_character_via_library_load(tmp_path: Path) -> None:
    file = tmp_path / "model.gltf"
    file.write_text(json.dumps(_skinned_gltf()))
    values, _ = kata.io.external.read(file)
    part, skeleton = values["part/body"], values["skeleton"]
    assert isinstance(part, Geometry)
    assert isinstance(skeleton, Skeleton)

    lib = kata.Library(tmp_path / "lib")
    stored_part = lib.add("external/body", part, kind="geometry", source=str(file), author="test", license="MIT")
    stored_skel = lib.add(
        "external/skeleton", skeleton, kind="skeleton", source=str(file), author="test", license="MIT"
    )
    character = kata.Character(lib).apply(load, "body", value=stored_part).apply(load, "skeleton", value=stored_skel)

    loaded = character["body"]
    assert isinstance(loaded, Geometry)
    np.testing.assert_array_equal(loaded.point["position"], part.point["position"])
    np.testing.assert_array_equal(loaded.point["morph/smile"], part.point["morph/smile"])
    assert list(loaded.whole["materials"]) == ["material/skin"]
    repacked = packing.to_geometry(packing.from_geometry(loaded), loaded.whole)
    np.testing.assert_array_equal(repacked.face["material"], loaded.face["material"])


def test_read_vrm_keeps_mapping_and_drivers(tmp_path: Path) -> None:
    file = tmp_path / "avatar.vrm"
    file.write_text(json.dumps(_skinned_gltf(vrm=True)))
    values, report = kata.io.external.read(file)

    assert "mapping" in values
    assert "drivers" in values
    mapping = values["mapping"]
    drivers = values["drivers"]
    assert isinstance(mapping, Data)
    assert isinstance(drivers, Data)
    assert mapping.value["bones"] == {"pelvis": "hips", "spine": "spine"}
    assert mapping.value["expressions"] == {"happy": ({"part": "body", "morph": "smile", "weight": 1.0},)}
    assert drivers.value == {"spine": {"source": "hips", "weight": 0.5}}
    material = values["material/skin"]
    assert isinstance(material, Data)
    assert "kata_toon" in material.value
    assert material.value["kata_toon"]["shade_color"] == pytest.approx((0.8, 0.7, 0.7))
    meta = values["meta"]
    assert isinstance(meta, Data)
    assert meta.value == {"name": "test"}
    assert not any("VRMC_vrm meta" in note for note in report["losses"])


@pytest.mark.parametrize("thumbnail", [-1, 2, "0", None])
def test_vrm_invalid_thumbnail_and_look_at_report_losses(thumbnail: object) -> None:
    doc = _skinned_gltf(vrm=True)
    extension = doc["extensions"]["VRMC_vrm"]
    extension["meta"]["thumbnailImage"] = thumbnail
    extension["lookAt"] = []
    values, report = kata.io.external.read_model(json.dumps(doc).encode())
    meta = values["meta"]
    assert isinstance(meta, Data)
    assert meta.value == {"name": "test"}
    assert "look_at" not in values
    for key in ("meta.thumbnailImage", "lookAt"):
        assert any(key in loss for loss in report["losses"])


def test_read_fbx(tmp_path: Path) -> None:
    file = tmp_path / "tri.fbx"
    file.write_text(_ascii_fbx())
    values, report = kata.io.external.read(file)

    assert set(values) == {"part/tri"}
    tri = values["part/tri"]
    assert isinstance(tri, Geometry)
    assert tri.point["position"].shape == (3, 3)
    assert tri.face["size"].tolist() == [3]
    assert any("FBX" in note for note in report["defaults"])
    assert any("cameras" in note for note in report["losses"])


def test_read_pmx_and_scale_option(tmp_path: Path) -> None:
    file = tmp_path / "model.pmx"
    file.write_bytes(_pmx_bytes())
    values, report = kata.io.external.read(file)
    assert set(values) == {"part/skin", "skeleton", "material/skin"}
    part = values["part/skin"]
    assert isinstance(part, Geometry)
    assert float(part.point["position"][:, 1].max()) == pytest.approx(0.8)
    assert any("1 MMD unit = 0.08 m" in note for note in report["defaults"])

    scaled, report = kata.io.external.read(file, mmd_unit_meters=0.1)
    scaled_part = scaled["part/skin"]
    assert isinstance(scaled_part, Geometry)
    assert float(scaled_part.point["position"][:, 1].max()) == pytest.approx(1.0)
    assert any("1 MMD unit = 0.1 m" in note for note in report["defaults"])


def test_read_errors_on_missing_or_unrecognized_file(tmp_path: Path) -> None:
    with pytest.raises(OSError, match=r"missing\.glb"):
        kata.io.external.read(tmp_path / "missing.glb")
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"not a 3d file")
    with pytest.raises(ValueError, match="unrecognized file"):
        kata.io.external.read(bad)


def test_read_corrupt_image_names_the_image(tmp_path: Path) -> None:
    corrupt_png = b"\x89PNG\r\n\x1a\ncorrupt"
    doc = {
        "asset": {"version": "2.0"},
        "images": [{"name": "broken", "uri": f"data:image/png;base64,{b64encode(corrupt_png).decode()}"}],
    }
    file = tmp_path / "broken.gltf"
    file.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='image "broken"'):
        kata.io.external.read(file)


def test_read_dual_colorspace_image_warns_and_defaults_to_srgb(tmp_path: Path) -> None:
    png = _png_rgba(128, 128, 255, 255)
    doc = {
        "asset": {"version": "2.0"},
        "images": [{"name": "shared", "uri": f"data:image/png;base64,{b64encode(png).decode()}"}],
        "textures": [{"source": 0}],
        "materials": [
            {
                "name": "m",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                "normalTexture": {"index": 0},
            }
        ],
    }
    file = tmp_path / "dual.gltf"
    file.write_text(json.dumps(doc))
    values, report = kata.io.external.read(file)
    shared = values["image/shared"]
    assert isinstance(shared, Image)
    assert shared.colorspace == "srgb"
    assert any("both sRGB and linear" in note for note in report["warnings"])


def test_read_ignores_kata_extras_and_keeps_empty_face_meshes(tmp_path: Path) -> None:
    positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="<f4")
    quad_indices = np.array([0, 1, 2, 0, 2, 3], dtype="<u4")
    short_indices = np.array([0, 1], dtype="<u4")
    uri, views = _gltf_buffer([positions.tobytes(), quad_indices.tobytes(), short_indices.tobytes()])
    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": uri, "byteLength": sum(v["byteLength"] for v in views)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5125, "count": 6, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5125, "count": 2, "type": "SCALAR"},
        ],
        "materials": [{"name": "mat"}],
        "meshes": [
            {"name": "quad", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]},
            {"name": "empty", "primitives": [{"attributes": {"POSITION": 0}, "indices": 2, "material": 0}]},
        ],
        "nodes": [
            {"name": "quad", "mesh": 0, "extras": {"kata": {"schema": 2, "path": "other", "polygon_sizes": [4]}}},
            {"name": "empty", "mesh": 1},
        ],
        "scenes": [{"nodes": [0, 1]}],
        "scene": 0,
    }
    doc["extras"] = {"kata": {"schema": 2}}
    file = tmp_path / "poly.gltf"
    file.write_text(json.dumps(doc))
    values, report = kata.io.external.read(file)
    assert "dropped file extras" in report["losses"]
    assert any("dropped extras of node" in note for note in report["losses"])

    quad = values["part/quad"]
    assert isinstance(quad, Geometry)
    assert quad.face["size"].tolist() == [3, 3]
    assert quad.corner["point"].tolist() == quad_indices.tolist()
    assert quad.face["material"].tolist() == [0, 0]

    empty = values["part/empty"]
    assert isinstance(empty, Geometry)
    assert empty.point["position"].shape == (4, 3)
    assert len(empty.face["size"]) == 0
    assert len(empty.corner["point"]) == 0
    assert len(empty.face["material"]) == 0


def test_imported_gltf_feeds_shading_and_export_pipelines(tmp_path: Path) -> None:
    file = tmp_path / "model.gltf"
    file.write_text(json.dumps(_skinned_gltf()))
    values, _ = kata.io.external.read(file)

    skin_mat = values["material/skin"]
    assert isinstance(skin_mat, Data)
    edited = material_set(skin_mat, open_pbr={"specular_roughness": 0.4})
    assert edited.value["open_pbr"]["base_color"] == {"image": "image/albedo"}
    assert edited.value["open_pbr"]["specular_roughness"] == 0.4

    updated = {**values, "material/skin": edited}
    glb_bytes, glb_report = kata.export_glb(updated)
    assert glb_bytes[:4] == b"glTF"
    assert isinstance(glb_report, dict)

    mtlx_docs, mtlx_report = kata.export_mtlx(updated)
    assert "skin" in mtlx_docs
    assert "open_pbr_surface" in mtlx_docs["skin"]
    assert isinstance(mtlx_report, dict)


@pytest.mark.gpu
def test_imported_gltf_renders_directly(tmp_path: Path) -> None:
    file = tmp_path / "model.gltf"
    doc = _skinned_gltf()
    doc["samplers"] = [{"wrapS": 33071}]
    doc["textures"][0]["sampler"] = 0
    file.write_text(json.dumps(doc))
    values, _ = kata.io.external.read(file)
    picture = kata.render(values, size=(64, 64))
    assert picture.images["color"].pixels.shape == (64, 64, 4)
    assert not picture.report.value.get("missing")


def test_imported_gltf_translates_pbr_alpha_and_emissive_and_reports_losses(tmp_path: Path) -> None:
    png = _png_rgba(128, 200, 64, 255)
    uri = f"data:image/png;base64,{b64encode(png).decode()}"
    doc = {
        "asset": {"version": "2.0"},
        "images": [{"name": "mr", "uri": uri}, {"name": "occ", "uri": uri}],
        "textures": [{"source": 0}, {"source": 1}],
        "materials": [
            {
                "name": "metal",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.5, 0.4, 0.3, 0.8],
                    "metallicRoughnessTexture": {"index": 0},
                    "roughnessFactor": 0.7,
                },
                "occlusionTexture": {"index": 1},
                "emissiveFactor": [0.5, 0.25, 0.0],
                "alphaMode": "BLEND",
                "doubleSided": True,
            }
        ],
    }
    file = tmp_path / "pbr.gltf"
    file.write_text(json.dumps(doc))
    values, report = kata.io.external.read(file)

    mat = values["material/metal"]
    assert isinstance(mat, Data)
    open_pbr = mat.value["open_pbr"]
    assert open_pbr["base_color"] == pytest.approx([0.5, 0.4, 0.3])
    assert open_pbr["geometry_opacity"] == pytest.approx(0.8)
    assert open_pbr["specular_roughness"] == {"image": "image/mr", "component": "g", "factor": pytest.approx(0.7)}
    assert open_pbr["base_metalness"] == {"image": "image/mr", "component": "b"}
    assert open_pbr["emission_luminance"] == pytest.approx(0.5)
    assert open_pbr["emission_color"] == pytest.approx([1.0, 0.5, 0.0])
    assert mat.value["draw"] == {"alpha_mode": "blend", "double_sided": True}
    assert any("occlusionTexture" in item for item in report["losses"])
    assert not any("roughnessFactor" in item for item in report["losses"])


def test_vrm_texture_channels_keep_sampler_and_scalar_width(tmp_path: Path) -> None:
    doc = _skinned_gltf(vrm=True)
    doc["samplers"] = [{"wrapS": 33071, "wrapT": 33648, "magFilter": 9728}]
    doc["textures"][0]["sampler"] = 0
    doc["materials"][0]["extensions"]["VRMC_materials_mtoon"].update(
        shadingShiftTexture={"index": 0, "scale": 0.4},
        outlineWidthMode="worldCoordinates",
        outlineWidthFactor=0.003,
        outlineWidthMultiplyTexture={"index": 0},
    )
    file = tmp_path / "textured.vrm"
    file.write_text(json.dumps(doc))
    values, report = kata.io.external.read(file)
    material = values["material/skin"]
    assert isinstance(material, Data)
    toon = material.value["kata_toon"]
    sampler = {"wrapS": "clamp_to_edge", "wrapT": "mirrored_repeat", "magFilter": "nearest"}
    binding = {"image": "image/albedo", "sampler": sampler}
    assert material.value["open_pbr"]["base_color"] == binding
    assert toon["shading_shift"] == {**binding, "scale": pytest.approx(0.4)}
    assert toon["outline"]["width"] == pytest.approx(3.0)
    assert toon["outline"]["width_texture"] == {**binding, "component": "g"}
    assert not any("sampler" in loss or "shadow_bias" in loss for loss in report["losses"])
    mapped, _ = kata.map_for_export(values, "vrm1")
    preview = mapped["material/skin"]
    assert isinstance(preview, Data)
    assert preview.value["open_pbr"]["base_color"]["sampler"] == sampler
    preview_toon = preview.value["kata_toon"]
    assert preview_toon["shading_shift"]["sampler"] == sampler
    assert preview_toon["outline"]["width_texture"]["sampler"] == sampler
    glb, _ = kata.export_glb(values)
    saved = tmp_path / "roundtrip.glb"
    saved.write_bytes(glb)
    restored, _ = kata.io.external.read(saved)
    skin = restored["material/skin"]
    assert isinstance(skin, Data)
    assert skin.value["open_pbr"]["base_color"]["sampler"] == sampler
    _, mtlx_report = kata.export_mtlx(values)
    assert any("base_color.sampler.wrapS" in loss for loss in mtlx_report["losses"])


def test_vrm_shading_shift_factor_preserved_with_texture_and_legacy_kata_toon_dropped(tmp_path: Path) -> None:
    doc = _skinned_gltf(vrm=True)
    doc["materials"][0]["extensions"]["VRMC_materials_mtoon"].update(
        shadingShiftFactor=-0.2,
        shadingShiftTexture={"index": 0, "scale": 0.4},
        shadingToonyFactor=0.85,
        giEqualizationFactor=0.5,
        matcapFactor=[0.9, 0.8, 0.7],
        parametricRimColorFactor=[0.2, 0.4, 0.6],
        rimLightingMixFactor=0.3,
        parametricRimFresnelPowerFactor=3.0,
        parametricRimLiftFactor=0.1,
        uvAnimationScrollXSpeedFactor=0.25,
        transparentWithZWrite=True,
        renderQueueOffsetNumber=2,
    )
    file = tmp_path / "mtoon_full.vrm"
    file.write_text(json.dumps(doc))
    values, _ = kata.io.external.read(file)
    mat = values["material/skin"]
    assert isinstance(mat, Data)
    toon = mat.value["kata_toon"]
    assert toon["shading_shift"] == {
        "image": "image/albedo",
        "scale": pytest.approx(0.4),
        "factor": pytest.approx(-0.2),
    }
    assert toon["shading_toony"] == pytest.approx(0.85)
    assert toon["gi_equalization"] == pytest.approx(0.5)
    assert toon["matcap"] == pytest.approx((0.9, 0.8, 0.7))
    assert toon["rim"]["color"] == pytest.approx((0.2, 0.4, 0.6))
    assert toon["uv_animation"]["scroll_x"] == pytest.approx(0.25)
    assert mat.value["draw"]["depth_write"] is True
    assert mat.value["draw"]["render_queue"] == 2

    # Legacy KATA_materials_toon extension opens cleanly and is listed as a dropped extension.
    legacy = _skinned_gltf(vrm=False)
    legacy["extensionsUsed"] = ["KATA_materials_toon"]
    legacy["materials"][0]["extensions"] = {"KATA_materials_toon": {"specVersion": "0.1", "channels": {}}}
    legacy_file = tmp_path / "legacy_toon.gltf"
    legacy_file.write_text(json.dumps(legacy))
    legacy_values, legacy_report = kata.io.external.read(legacy_file)
    assert "material/skin" in legacy_values
    assert any("KATA_materials_toon" in loss for loss in legacy_report["losses"])


def test_read_quad_fbx_preserves_quads_normals_uvs_and_skinning(tmp_path: Path) -> None:
    fbx_text = """\
; FBX 7.4.0 project file
FBXHeaderExtension: {
    FBXHeaderVersion: 1003
    FBXVersion: 7400
}
GlobalSettings: {
    Version: 1000
    Properties70: {
        P: "UnitScaleFactor", "double", "Number", "", 100
    }
}
Objects: {
    Geometry: 100, "Geometry::quad_mesh", "Mesh" {
        Vertices: *18 { a: 0,0,0, 1,0,0, 1,1,0, 0,1,0, 2,0,0, 2,1,0 }
        PolygonVertexIndex: *8 { a: 0,1,2,-4, 1,4,5,-3 }
        LayerElementNormal: 0 {
            Version: 101
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            Normals: *24 {
                a: 0,0,1, 0,0,1, 0,0,1, 0,0,1,
                   0,1,0, 0,1,0, 0,1,0, 0,1,0
            }
        }
        LayerElementUV: 0 {
            Version: 101
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "IndexToDirect"
            UV: *12 { a: 0,0, 0.5,0, 0.5,1, 0,1, 1,0, 1,1 }
            UVIndex: *8 { a: 0,1,2,3, 1,4,5,2 }
        }
        Layer: 0 {
            Version: 100
            LayerElement: { Type: "LayerElementNormal", TypedIndex: 0 }
            LayerElement: { Type: "LayerElementUV", TypedIndex: 0 }
        }
    }
    Model: 200, "Model::quad_mesh", "Mesh" {
        Version: 232
        Properties70: {}
    }
    NodeAttribute: 300, "NodeAttribute::root", "LimbNode" {}
    Model: 301, "Model::root", "LimbNode" {
        Version: 232
        Properties70: {}
    }
    Deformer: 400, "Deformer::skin", "Skin" {
        Version: 101
    }
    Deformer: 401, "SubDeformer::cluster", "Cluster" {
        Version: 100
        Indexes: *6 { a: 0,1,2,3,4,5 }
        Weights: *6 { a: 1,1,1,1,1,1 }
        Transform: *16 { a: 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 }
        TransformLink: *16 { a: 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 }
    }
}
Connections: {
    C: "OO", 100, 200
    C: "OO", 200, 0
    C: "OO", 300, 301
    C: "OO", 301, 0
    C: "OO", 400, 100
    C: "OO", 401, 400
    C: "OO", 301, 401
}
"""
    file = tmp_path / "quad.fbx"
    file.write_text(fbx_text)
    values, _ = kata.io.external.read(file)
    part = values["part/quad_mesh"]
    assert isinstance(part, Geometry)
    np.testing.assert_array_equal(part.face["size"], [4, 4])
    assert len(part.point["position"]) == 6
    assert len(part.corner["point"]) == 8
    np.testing.assert_allclose(part.corner["normal"][:4], np.tile([0.0, 0.0, 1.0], (4, 1)), atol=1e-5)
    np.testing.assert_allclose(part.corner["normal"][4:], np.tile([0.0, 1.0, 0.0], (4, 1)), atol=1e-5)
    np.testing.assert_allclose(part.corner["uv"][3], [0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(part.corner["uv"][5], [1.0, 1.0], atol=1e-5)
    np.testing.assert_array_equal(part.point["skin_joint"][:, 0], np.zeros(6, dtype=np.uint16))
    np.testing.assert_allclose(part.point["skin_weight"][:, 0], np.ones(6, dtype=np.float32), atol=1e-5)


def test_standalone_read_image_and_write_image(tmp_path: Path) -> None:
    # 8-bit RGBA PNG round-trip
    rgba8 = Image(np.array([[[10, 20, 30, 255], [40, 50, 60, 128]]], dtype=np.uint8), "srgb")
    png8_path = tmp_path / "nested" / "rgba8.png"
    kata.write_image(rgba8, png8_path)
    back8 = kata.read_image(png8_path, colorspace="srgb")
    assert back8.colorspace == "srgb"
    assert back8.pixels.dtype == np.uint8
    np.testing.assert_array_equal(back8.pixels, rgba8.pixels)

    # 16-bit grayscale PNG round-trip
    gray16 = Image(np.array([[0, 12345], [54321, 65535]], dtype=np.uint16), "linear")
    png16_path = tmp_path / "gray16.png"
    kata.io.write_image(gray16, png16_path)
    back16 = kata.io.read_image(png16_path, colorspace="linear")
    assert back16.colorspace == "linear"
    assert back16.pixels.dtype == np.uint16
    np.testing.assert_array_equal(back16.pixels, gray16.pixels)

    # Float32 linear -> 16-bit PNG quantization
    f32 = Image(np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32), "linear")
    png_f32_path = tmp_path / "float_map.png"
    kata.io.write_image(f32, png_f32_path)
    back_f32 = kata.io.read_image(png_f32_path, colorspace="linear")
    assert back_f32.pixels.dtype == np.uint16
    np.testing.assert_allclose(back_f32.pixels.astype(np.float32) / 65535.0, f32.pixels, atol=1e-4)

    # JPEG RGB round-trip and error guards
    rgb8 = Image(np.full((4, 4, 3), [200, 100, 50], dtype=np.uint8), "srgb")
    jpg_path = tmp_path / "rgb.jpg"
    kata.io.write_image(rgb8, jpg_path)
    back_jpg = kata.io.read_image(jpg_path)
    assert back_jpg.pixels.shape == (4, 4, 3)
    assert back_jpg.pixels.dtype == np.uint8

    with pytest.raises(ValueError, match="alpha"):
        kata.io.write_image(rgba8, tmp_path / "bad_alpha.jpg")
    with pytest.raises(ValueError, match="16-bit"):
        kata.io.write_image(gray16, tmp_path / "bad_u16.jpeg")
    with pytest.raises(ValueError, match="colorspace"):
        kata.io.read_image(png8_path, colorspace="lab")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported image extension"):
        kata.io.write_image(rgb8, tmp_path / "bad.webp")

    api_names = {entry["name"] for entry in kata.spec("api")["functions"]}
    assert {"kata.read_image", "kata.write_image"} <= api_names


def test_read_gltf_maps_tangent_texcoord1_and_color0_to_canonical_corner_attrs(tmp_path: Path) -> None:
    tri = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2],
        3,
    ).replace(
        corner={
            "normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "uv": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            "uv1": np.array([[0.25, 0.25], [0.75, 0.25], [0.25, 0.75]], dtype=np.float32),
            "tangent": np.tile([[1.0, 0.0, 0.0, -1.0]], (3, 1)).astype(np.float32),
            "color": np.tile([[0.8, 0.4, 0.2, 1.0]], (3, 1)).astype(np.float32),
        }
    )
    glb_bytes, _ = kata.export_glb({"part/tri": tri})
    glb_path = tmp_path / "attrs.glb"
    glb_path.write_bytes(glb_bytes)

    back, _ = kata.io.external.read(glb_path)
    part = back["part/tri"]
    assert isinstance(part, Geometry)
    assert {"normal", "uv", "uv1", "tangent", "color"} <= set(part.corner)
    assert not ({"TANGENT", "TEXCOORD_1", "COLOR_0"} & set(part.point))
    np.testing.assert_allclose(part.corner["tangent"], tri.corner["tangent"], atol=1e-5)
    np.testing.assert_allclose(part.corner["uv1"], tri.corner["uv1"], atol=1e-5)
    np.testing.assert_allclose(part.corner["color"], tri.corner["color"], atol=1e-5)

    usd_path = tmp_path / "roundtrip.usdz"
    _, usd_rep = kata.export_usd(back, path=usd_path)
    assert not any(
        "tangent" in loss.lower() or "uv1" in loss.lower() or "color" in loss.lower() for loss in usd_rep["losses"]
    )


def _quad_gltf_with_pbr(
    pbr: dict[str, Any],
    images: list[tuple[str, bytes]],
    *,
    emissive: dict[str, Any] | None = None,
) -> dict[str, Any]:
    positions = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype="<f4")
    normals = np.tile([[0, 0, 1]], (4, 1)).astype("<f4")
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype="<f4")
    indices = np.array([0, 1, 2, 0, 2, 3], dtype="<u4")
    uri, views = _gltf_buffer([positions.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes()])
    material: dict[str, Any] = {"name": "mat", "pbrMetallicRoughness": pbr, **(emissive or {})}
    return {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": uri, "byteLength": sum(v["byteLength"] for v in views)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": 6, "type": "SCALAR"},
        ],
        "images": [{"name": name, "uri": f"data:image/png;base64,{b64encode(png).decode()}"} for name, png in images],
        "textures": [{"source": i} for i in range(len(images))],
        "materials": [material],
        "meshes": [
            {
                "name": "quad",
                "primitives": [
                    {"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}
                ],
            }
        ],
        "nodes": [{"name": "quad", "mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }


def _scaled_pbr_gltf_doc() -> dict[str, Any]:
    white_png = _png_rgba(255, 255, 255, 255)
    mr_png = _png_rgba(0, 128, 255, 255)
    return _quad_gltf_with_pbr(
        {
            "baseColorFactor": [0.6, 0.4, 0.2, 1.0],
            "baseColorTexture": {"index": 0},
            "metallicRoughnessTexture": {"index": 1},
            "metallicFactor": 0.0,
            "roughnessFactor": 0.5,
        },
        [("albedo", white_png), ("mr", mr_png), ("emissive", white_png)],
        emissive={"emissiveTexture": {"index": 2}, "emissiveFactor": [0.5, 0.25, 0.0]},
    )


def test_read_gltf_pbr_factors_multiply_textures_and_omit_unit_factors(tmp_path: Path) -> None:
    path = tmp_path / "mr_factors.gltf"
    path.write_text(json.dumps(_scaled_pbr_gltf_doc()))
    values, report = kata.io.external.read(path)
    mat = values["material/mat"]
    assert isinstance(mat, Data)
    open_pbr = mat.value["open_pbr"]
    assert open_pbr["base_color"] == {"image": "image/albedo", "factor": pytest.approx([0.6, 0.4, 0.2])}
    assert open_pbr["specular_roughness"] == {"image": "image/mr", "component": "g", "factor": pytest.approx(0.5)}
    assert open_pbr["base_metalness"] == {"image": "image/mr", "component": "b", "factor": pytest.approx(0.0)}
    assert open_pbr["emission_color"] == {"image": "image/emissive", "factor": pytest.approx([1.0, 0.5, 0.0])}
    assert open_pbr["emission_luminance"] == pytest.approx(0.5)
    assert not any("Factor" in loss for loss in report["losses"])
    assert materialx.validate_open_pbr(open_pbr) == []
    assert material_set(mat).value["open_pbr"]["base_metalness"] == open_pbr["base_metalness"]

    # Unit factors (1.0) omit redundant factor keys and preserve raw texture channels.
    white_png = _png_rgba(255, 255, 255, 255)
    mr_png = _png_rgba(0, 128, 255, 255)
    unit_doc = _quad_gltf_with_pbr(
        {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "baseColorTexture": {"index": 0},
            "metallicRoughnessTexture": {"index": 1},
            "metallicFactor": 1.0,
            "roughnessFactor": 1.0,
        },
        [("albedo", white_png), ("mr", mr_png)],
    )
    unit_path = tmp_path / "mr_unit.gltf"
    unit_path.write_text(json.dumps(unit_doc))
    unit_values, _ = kata.io.external.read(unit_path)
    unit_mat = unit_values["material/mat"]
    assert isinstance(unit_mat, Data)
    assert unit_mat.value["open_pbr"]["base_color"] == {"image": "image/albedo"}
    assert unit_mat.value["open_pbr"]["specular_roughness"] == {"image": "image/mr", "component": "g"}
    assert unit_mat.value["open_pbr"]["base_metalness"] == {"image": "image/mr", "component": "b"}


def test_read_gltf_pbr_factors_roundtrip_across_mtlx_glb_preview_and_usd(tmp_path: Path) -> None:
    path = tmp_path / "mr_factors.gltf"
    path.write_text(json.dumps(_scaled_pbr_gltf_doc()))
    values, _ = kata.io.external.read(path)
    mat = values["material/mat"]
    assert isinstance(mat, Data)

    mtlx_docs, _ = kata.export_mtlx(values)
    parsed_mtlx, _ = materialx.from_mtlx(mtlx_docs["mat"])
    assert parsed_mtlx["open_pbr"]["base_metalness"] == pytest.approx(0.0)
    assert parsed_mtlx["open_pbr"]["specular_roughness"] == {
        "image": "image/mr",
        "component": "g",
        "factor": pytest.approx(0.5),
    }
    assert parsed_mtlx["open_pbr"]["base_color"]["factor"] == pytest.approx([0.6, 0.4, 0.2])

    gltf_pbr, _ = materialx.translate_to_gltf_pbr(mat.value)
    assert gltf_pbr["metallic"] == pytest.approx(0.0)
    assert gltf_pbr["roughness"]["factor"] == pytest.approx(0.5)
    assert gltf_pbr["base_color"]["factor"] == pytest.approx([0.6, 0.4, 0.2])

    mapped, _ = kata.map_for_export(values, "gltf")
    mapped_mat = mapped["material/mat"]
    assert isinstance(mapped_mat, Data)
    assert mapped_mat.value["open_pbr"]["base_metalness"] == pytest.approx(0.0)
    assert mapped_mat.value["open_pbr"]["specular_roughness"]["factor"] == pytest.approx(0.5)
    assert mapped_mat.value["open_pbr"]["base_color"]["factor"] == pytest.approx([0.6, 0.4, 0.2])

    glb_bytes, _ = kata.export_glb(values)
    glb_path = tmp_path / "roundtrip.glb"
    glb_path.write_bytes(glb_bytes)
    rt_values, _ = kata.io.external.read(glb_path)
    rt_mat = rt_values["material/mat"]
    assert isinstance(rt_mat, Data)
    assert rt_mat.value["open_pbr"]["base_metalness"]["factor"] == pytest.approx(0.0)
    assert rt_mat.value["open_pbr"]["specular_roughness"]["factor"] == pytest.approx(0.5)
    assert rt_mat.value["open_pbr"]["base_color"]["factor"] == pytest.approx([0.6, 0.4, 0.2])
    assert rt_mat.value["open_pbr"]["emission_color"]["factor"] == pytest.approx([1.0, 0.5, 0.0])
    assert rt_mat.value["open_pbr"]["emission_luminance"] == pytest.approx(0.5)

    usd_path = tmp_path / "roundtrip.usdz"
    kata.export_usd(values, path=usd_path)
    usd_values, _ = kata.io.external.read(usd_path)
    usd_mat = usd_values["material/mat"]
    assert isinstance(usd_mat, Data)
    assert usd_mat.value["open_pbr"]["base_metalness"]["factor"] == pytest.approx(0.0)
    assert usd_mat.value["open_pbr"]["specular_roughness"]["factor"] == pytest.approx(0.5)
    assert usd_mat.value["open_pbr"]["base_color"]["factor"] == pytest.approx([0.6, 0.4, 0.2])


@pytest.mark.gpu
def test_read_gltf_pbr_factors_render_effective_metalness_and_roughness(tmp_path: Path) -> None:
    mr_png = _png_rgba(0, 128, 255, 255)
    albedo_png = _png_rgba(255, 255, 255, 255)
    lighting = {
        "lights": [{"frame": "camera", "direction": [0.8, 0.4, 0.4], "color": [1.0, 1.0, 1.0], "intensity": 1.4}],
        "ambient": {"color": [1.0, 1.0, 1.0], "intensity": 0.35},
        "time": 0.0,
        "seed": 0,
    }
    look = {"shader": "pbr", "lighting": lighting, "msaa": False}

    def render_center(values: dict[str, Any]) -> np.ndarray:
        pic = kata.render(values, [0, 0], look=look, size=(32, 32))
        return pic.images["color"].pixels[16, 16, :3].astype(np.float32) / 255.0

    # metallicFactor=0.0 over B=255 and roughnessFactor=0.5 over G=128 -> dielectric (metal=0, rough~0.251).
    scaled_doc = _quad_gltf_with_pbr(
        {
            "baseColorFactor": [0.8, 0.4, 0.2, 1.0],
            "baseColorTexture": {"index": 0},
            "metallicRoughnessTexture": {"index": 1},
            "metallicFactor": 0.0,
            "roughnessFactor": 0.5,
        },
        [("albedo", albedo_png), ("mr", mr_png)],
    )
    scaled_path = tmp_path / "scaled.gltf"
    scaled_path.write_text(json.dumps(scaled_doc))
    scaled_vals, _ = kata.io.external.read(scaled_path)

    expected_rough = (128.0 / 255.0) * 0.5
    scalar_dielectric = {
        "part/quad": scaled_vals["part/quad"],
        "material/mat": Data(
            {
                "open_pbr": {
                    "base_color": [0.8, 0.4, 0.2],
                    "specular_roughness": expected_rough,
                    "base_metalness": 0.0,
                }
            }
        ),
    }
    rgb_scaled = render_center(scaled_vals)
    rgb_scalar_dielectric = render_center(scalar_dielectric)
    np.testing.assert_allclose(rgb_scaled, rgb_scalar_dielectric, atol=0.03)

    # metallicFactor=1.0, roughnessFactor=1.0 over the same G=128, B=255 texture -> full metal, rough~0.502.
    unit_doc = _quad_gltf_with_pbr(
        {
            "baseColorFactor": [0.8, 0.4, 0.2, 1.0],
            "baseColorTexture": {"index": 0},
            "metallicRoughnessTexture": {"index": 1},
            "metallicFactor": 1.0,
            "roughnessFactor": 1.0,
        },
        [("albedo", albedo_png), ("mr", mr_png)],
    )
    unit_path = tmp_path / "unit.gltf"
    unit_path.write_text(json.dumps(unit_doc))
    unit_vals, _ = kata.io.external.read(unit_path)

    scalar_metal = {
        "part/quad": unit_vals["part/quad"],
        "material/mat": Data(
            {
                "open_pbr": {
                    "base_color": [0.8, 0.4, 0.2],
                    "specular_roughness": 128.0 / 255.0,
                    "base_metalness": 1.0,
                }
            }
        ),
    }
    rgb_unit = render_center(unit_vals)
    rgb_scalar_metal = render_center(scalar_metal)
    np.testing.assert_allclose(rgb_unit, rgb_scalar_metal, atol=0.03)
    # Confirm dielectric (factor=0.0) and metallic (factor=1.0) renders are clearly distinct.
    assert float(np.linalg.norm(rgb_scaled - rgb_unit)) > 0.15


@pytest.mark.parametrize("mode", ["mask", "blend", "opaque"])
def test_textured_opacity_round_trips_only_where_the_alpha_mode_reads_it(tmp_path: Path, mode: str) -> None:
    lash = {"image": "image/lash", "texcoord": 0}
    values: dict[str, Any] = {
        "part/lash": Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
            corner={"uv": np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)},
            face={"material": np.zeros(1, dtype=np.uint16)},
            whole={"materials": ("material/lash",)},
        ),
        "material/lash": Data(
            {
                "open_pbr": {
                    "base_color": lash,
                    "geometry_opacity": {**lash, "component": "a", "factor": 0.5},
                },
                "draw": {"alpha_mode": mode},
            }
        ),
        "image/lash": Image(np.array([[[90, 40, 20, 64], [90, 40, 20, 255]]], dtype=np.uint8), "srgb"),
    }
    glb, _ = kata.export_glb(values)
    file = tmp_path / "lash.glb"
    file.write_bytes(glb)
    back, _ = kata.io.external.read(file)
    material = back["material/lash"]
    assert isinstance(material, Data)
    opacity = material.value["open_pbr"]["geometry_opacity"]
    if mode == "opaque":
        assert opacity == pytest.approx(0.5)
        return
    assert opacity == {"image": "image/lash", "component": "a", "factor": pytest.approx(0.5)}
    texture = back["image/lash"]
    assert isinstance(texture, Image)
    assert texture.pixels[0, :, 3].tolist() == [64, 255]


def test_unskinned_meshes_take_their_world_transform_and_joint_nodes_keep_theirs(tmp_path: Path) -> None:
    doc = _skinned_gltf()
    body = doc["meshes"][0]
    attributes = {key: body["primitives"][0]["attributes"][key] for key in ("POSITION", "NORMAL", "TEXCOORD_0")}
    rigid = {**body, "name": "rigid", "primitives": [{**body["primitives"][0], "attributes": attributes}]}
    doc["meshes"].append(rigid)
    hips, spine, _ = doc["nodes"]
    hips["mesh"] = 1
    spine["children"] = [3]
    turn = [0, 0, float(np.sqrt(0.5)), float(np.sqrt(0.5))]
    doc["nodes"] += [
        {"name": "eye", "mesh": 1},
        {"name": "prop_root", "rotation": turn, "translation": [5, 0, 0], "children": [5]},
        {"name": "prop", "mesh": 1, "scale": [-2, 2, 2]},
    ]
    doc["scenes"][0]["nodes"].append(4)
    file = tmp_path / "rigid.gltf"
    file.write_text(json.dumps(doc))
    values, report = kata.io.external.read(file)

    source_points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    for slot, height in (("part/hips", 1.0), ("part/eye", 1.2)):
        part = values[slot]
        assert isinstance(part, Geometry)
        np.testing.assert_allclose(part.point["position"], source_points + np.array([0, height, 0]), atol=1e-6)
        assert "skin_joint" not in part.point
    for node, joint in (("hips", "hips"), ("eye", "spine")):
        assert any(f'node "{node}" moves with joint {joint}' in loss for loss in report["losses"])

    # A mirrored node keeps outward faces: Rz(90) * diag(-2, 2, 2) sends x to -2y and y to -2x.
    prop = values["part/prop"]
    assert isinstance(prop, Geometry)
    np.testing.assert_allclose(prop.point["position"], [[5, 0, 0], [5, -2, 0], [3, 0, 0]], atol=1e-6)
    np.testing.assert_allclose(
        prop.point["morph/smile"], [[-0.2, 0.0, 0.0], [-0.4, 0.0, 0.0], [0.0, 0.0, 0.0]], atol=1e-6
    )
    a, b, c = prop.point["position"][prop.corner["point"]]
    face_normal = np.cross(b - a, c - a)
    np.testing.assert_allclose(prop.corner["normal"], np.tile(face_normal / np.linalg.norm(face_normal), (3, 1)))
    assert not any('"prop"' in loss for loss in report["losses"])


@pytest.mark.gpu
def test_textured_opacity_factor_scales_the_rendered_alpha() -> None:
    square = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]
    quad = Geometry.polygons(square, [0, 1, 2, 3], 4).replace(
        corner={"uv": np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)},
        whole={"materials": ("material/blush",)},
    )
    wall = Geometry.polygons([[2 * x, 2 * y, -0.3] for x, y, _ in square], [0, 1, 2, 3], 4)
    texture = {"image": "image/blush"}

    def pixel(color: list[float] | dict[str, Any], opacity: float | dict[str, Any]) -> list[int]:
        values = {
            "part/quad": quad,
            "part/wall": wall.replace(whole={"materials": ("material/wall",)}),
            "material/wall": Data({"open_pbr": {"base_color": [0.0, 0.0, 1.0]}}),
            "material/blush": Data(
                {"open_pbr": {"base_color": color, "geometry_opacity": opacity}, "draw": {"alpha_mode": "blend"}}
            ),
            "image/blush": Image(np.full((2, 2, 4), [255, 0, 0, 128], dtype=np.uint8), "srgb"),
        }
        picture = kata.render(values, [0, 0], look={"shader": "flat"}, size=(32, 32))
        rgba: list[int] = picture.images["color"].pixels[16, 16].tolist()
        return rgba

    textured = pixel(texture, {**texture, "component": "a", "factor": 0.5})
    np.testing.assert_allclose(textured, pixel([1.0, 0.0, 0.0], 0.5 * 128 / 255), atol=1)


def test_gltf_reads_normalized_u8_u16_colors_and_quantized_uv1(tmp_path: Path) -> None:
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
    uv0 = np.array([[0, 0], [1, 0], [0, 1]], dtype="<f4")
    # Blender 4/5 normalized U16 VEC4 COLOR_0, Unity normalized U8 VEC3 COLOR_1, quantized U16 VEC2 TEXCOORD_1.
    color0_u16 = np.array([[65535, 0, 32768, 65535], [0, 65535, 0, 32768], [32768, 32768, 65535, 65535]], dtype="<u2")
    color1_u8 = np.array([[255, 0, 128], [0, 255, 64], [128, 128, 255]], dtype="u1")
    uv1_u16 = np.array([[0, 65535], [32768, 32768], [65535, 0]], dtype="<u2")
    indices = np.array([0, 1, 2], dtype="<u4")
    uri, views = _gltf_buffer(
        [
            positions.tobytes(),
            uv0.tobytes(),
            color0_u16.tobytes(),
            color1_u8.tobytes(),
            uv1_u16.tobytes(),
            indices.tobytes(),
        ]
    )
    doc: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": uri, "byteLength": sum(v["byteLength"] for v in views)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "normalized": True, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5121, "normalized": True, "count": 3, "type": "VEC3"},
            {"bufferView": 4, "componentType": 5123, "normalized": True, "count": 3, "type": "VEC2"},
            {"bufferView": 5, "componentType": 5125, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [
            {
                "name": "face",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "TEXCOORD_0": 1,
                            "COLOR_0": 2,
                            "COLOR_1": 3,
                            "TEXCOORD_1": 4,
                        },
                        "indices": 5,
                    }
                ],
            }
        ],
        "nodes": [{"name": "face", "mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    file = tmp_path / "normalized_attrs.gltf"
    file.write_text(json.dumps(doc))
    values, report = kata.io.external.read(file)
    assert not any("dropped attribute" in loss for loss in report["losses"]), report["losses"]
    part = values["part/face"]
    assert isinstance(part, Geometry)
    np.testing.assert_allclose(part.corner["color"], color0_u16.astype(np.float32) / 65535.0, atol=1e-4)
    np.testing.assert_allclose(part.corner["color1"], color1_u8.astype(np.float32) / 255.0, atol=1e-3)
    np.testing.assert_allclose(part.corner["uv1"], uv1_u16.astype(np.float32) / 65535.0, atol=1e-4)

    # Round-trip color1 & uv1 through export_glb -> read_model.
    glb, _ = kata.export_glb({"part/face": part})
    rt_values, _ = kata.io.external.read_model(glb)
    rt_part = rt_values["part/face"]
    assert isinstance(rt_part, Geometry)
    np.testing.assert_allclose(rt_part.corner["color1"], part.corner["color1"], atol=1e-5)
    np.testing.assert_allclose(rt_part.corner["uv1"], part.corner["uv1"], atol=1e-5)


def test_fbx_preserves_multi_uv_colors_tangents_and_pbr_textures(tmp_path: Path) -> None:
    (tmp_path / "albedo.png").write_bytes(_png_rgba(200, 100, 50, 255))
    (tmp_path / "rough.png").write_bytes(_png_rgba(128, 128, 128, 255))
    (tmp_path / "metal.png").write_bytes(_png_rgba(64, 64, 64, 255))
    (tmp_path / "opacity.png").write_bytes(_png_rgba(180, 180, 180, 255))
    fbx_text = """\
; FBX 7.4.0 project file
FBXHeaderExtension: {
    FBXHeaderVersion: 1003
    FBXVersion: 7400
}
GlobalSettings: {
    Version: 1000
    Properties70: {
        P: "UnitScaleFactor", "double", "Number", "", 100
    }
}
Objects: {
    Geometry: 100, "Geometry::card", "Mesh" {
        Vertices: *9 { a: 0,0,0, 1,0,0, 0,1,0 }
        PolygonVertexIndex: *3 { a: 0,1,-3 }
        LayerElementNormal: 0 {
            Version: 101
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            Normals: *9 { a: 0,0,1, 0,0,1, 0,0,1 }
        }
        LayerElementTangent: 0 {
            Version: 101
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            Tangents: *9 { a: 1,0,0, 1,0,0, 1,0,0 }
        }
        LayerElementUV: 0 {
            Version: 101
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            UV: *6 { a: 0,0, 1,0, 0,1 }
        }
        LayerElementUV: 1 {
            Version: 101
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            UV: *6 { a: 0.25,0.25, 0.75,0.25, 0.25,0.75 }
        }
        LayerElementColor: 0 {
            Version: 101
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            Colors: *12 { a: 1,0,0,1, 0,1,0,0.5, 0,0,1,1 }
        }
        LayerElementMaterial: 0 {
            Version: 101
            MappingInformationType: "AllSame"
            ReferenceInformationType: "IndexToDirect"
            Materials: *1 { a: 0 }
        }
        Layer: 0 {
            Version: 100
            LayerElement: { Type: "LayerElementNormal", TypedIndex: 0 }
            LayerElement: { Type: "LayerElementTangent", TypedIndex: 0 }
            LayerElement: { Type: "LayerElementUV", TypedIndex: 0 }
            LayerElement: { Type: "LayerElementColor", TypedIndex: 0 }
            LayerElement: { Type: "LayerElementMaterial", TypedIndex: 0 }
        }
        Layer: 1 {
            Version: 100
            LayerElement: { Type: "LayerElementUV", TypedIndex: 1 }
        }
    }
    Model: 200, "Model::card", "Mesh" {
        Version: 232
        Properties70: {}
    }
    Material: 300, "Material::cloth", "" {
        Version: 102
        ShadingModel: "unknown"
        Properties70: {
            P: "3dsMax|ClassIDa", "int", "Integer", "", -804315648
            P: "3dsMax|ClassIDb", "int", "Integer", "", -1099438848
            P: "3dsMax|main|base_color", "Color", "", "A", 1,1,1
        }
    }
    Texture: 400, "Texture::albedo", "" {
        FileName: "albedo.png"
        RelativeFilename: "albedo.png"
    }
    Texture: 401, "Texture::rough", "" {
        FileName: "rough.png"
        RelativeFilename: "rough.png"
    }
    Texture: 402, "Texture::metal", "" {
        FileName: "metal.png"
        RelativeFilename: "metal.png"
    }
    Texture: 403, "Texture::opacity", "" {
        FileName: "opacity.png"
        RelativeFilename: "opacity.png"
    }
}
Connections: {
    C: "OO", 100, 200
    C: "OO", 200, 0
    C: "OO", 300, 200
    C: "OP", 400, 300, "3dsMax|main|base_color_map"
    C: "OP", 401, 300, "3dsMax|main|roughness_map"
    C: "OP", 402, 300, "3dsMax|main|metalness_map"
    C: "OP", 403, 300, "3dsMax|main|opacity_map"
}
"""
    file = tmp_path / "rich.fbx"
    file.write_text(fbx_text)
    values, report = kata.io.external.read(file)
    assert not any("UV sets beyond" in loss or "vertex color sets" in loss for loss in report["losses"])
    card = values["part/card"]
    assert isinstance(card, Geometry)
    np.testing.assert_allclose(card.corner["uv1"], [[0.25, 0.75], [0.75, 0.75], [0.25, 0.25]], atol=1e-5)
    np.testing.assert_allclose(
        card.corner["color"], [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.5], [0.0, 0.0, 1.0, 1.0]], atol=1e-5
    )
    np.testing.assert_allclose(card.corner["tangent"][:, :3], [[1, 0, 0]] * 3, atol=1e-5)
    mat = values["material/cloth"]
    assert isinstance(mat, Data)
    open_pbr = mat.value["open_pbr"]
    assert isinstance(open_pbr["specular_roughness"], Mapping)
    assert isinstance(open_pbr["base_metalness"], Mapping)
    assert isinstance(open_pbr["geometry_opacity"], Mapping)
    mr_img = values[open_pbr["specular_roughness"]["image"]]
    assert isinstance(mr_img, Image)
    assert int(mr_img.pixels[0, 0, 1]) == 128
    assert int(mr_img.pixels[0, 0, 2]) == 64
    albedo_img = values[open_pbr["geometry_opacity"]["image"]]
    assert isinstance(albedo_img, Image)
    assert int(albedo_img.pixels[0, 0, 3]) == 180


def _png_rgba_size(size: tuple[int, int], rgba: tuple[int, int, int, int]) -> bytes:
    width, height = size

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    row = bytes([0, *(list(rgba) * width)])
    idat = zlib.compress(row * height)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


@pytest.mark.parametrize(
    ("metal_prop", "expected_factor"),
    [("", 0.0), ('P: "3dsMax|main|metalness", "Number", "", "A", 0.35', 0.35)],
)
def test_fbx_mismatched_metalness_texture_preserves_non_metallic_or_scalar_fallback(
    tmp_path: Path, metal_prop: str, expected_factor: float
) -> None:
    (tmp_path / "albedo.png").write_bytes(_png_rgba_size((2, 2), (200, 100, 50, 255)))
    (tmp_path / "rough.png").write_bytes(_png_rgba_size((2, 2), (111, 111, 111, 255)))
    (tmp_path / "metal_big.png").write_bytes(_png_rgba_size((4, 4), (222, 222, 222, 255)))
    fbx_text = f"""\
; FBX 7.4.0 project file
FBXHeaderExtension: {{
    FBXHeaderVersion: 1003
    FBXVersion: 7400
}}
GlobalSettings: {{
    Version: 1000
    Properties70: {{
        P: "UnitScaleFactor", "double", "Number", "", 100
    }}
}}
Objects: {{
    Geometry: 100, "Geometry::card", "Mesh" {{
        Vertices: *9 {{ a: 0,0,0, 1,0,0, 0,1,0 }}
        PolygonVertexIndex: *3 {{ a: 0,1,-3 }}
        LayerElementMaterial: 0 {{
            Version: 101
            MappingInformationType: "AllSame"
            ReferenceInformationType: "IndexToDirect"
            Materials: *1 {{ a: 0 }}
        }}
        Layer: 0 {{
            Version: 100
            LayerElement: {{ Type: "LayerElementMaterial", TypedIndex: 0 }}
        }}
    }}
    Model: 200, "Model::card", "Mesh" {{
        Version: 232
        Properties70: {{}}
    }}
    Material: 300, "Material::cloth", "" {{
        Version: 102
        ShadingModel: "unknown"
        Properties70: {{
            P: "3dsMax|ClassIDa", "int", "Integer", "", -804315648
            P: "3dsMax|ClassIDb", "int", "Integer", "", -1099438848
            P: "3dsMax|main|base_color", "Color", "", "A", 1,1,1
            {metal_prop}
        }}
    }}
    Texture: 400, "Texture::albedo", "" {{
        FileName: "albedo.png"
        RelativeFilename: "albedo.png"
    }}
    Texture: 401, "Texture::rough", "" {{
        FileName: "rough.png"
        RelativeFilename: "rough.png"
    }}
    Texture: 402, "Texture::metal", "" {{
        FileName: "metal_big.png"
        RelativeFilename: "metal_big.png"
    }}
}}
Connections: {{
    C: "OO", 100, 200
    C: "OO", 200, 0
    C: "OO", 300, 200
    C: "OP", 400, 300, "3dsMax|main|base_color_map"
    C: "OP", 401, 300, "3dsMax|main|roughness_map"
    C: "OP", 402, 300, "3dsMax|main|metalness_map"
}}
"""
    file = tmp_path / "mismatch_metal.fbx"
    file.write_text(fbx_text)
    values, report = kata.io.external.read(file)
    assert any("dropped metalness texture" in loss for loss in report["losses"])
    mat = values["material/cloth"]
    assert isinstance(mat, Data)
    open_pbr = mat.value["open_pbr"]
    rough = open_pbr["specular_roughness"]
    metal = open_pbr["base_metalness"]
    assert isinstance(rough, Mapping)
    assert isinstance(metal, Mapping)
    mr_img = values[rough["image"]]
    assert isinstance(mr_img, Image)
    assert int(mr_img.pixels[0, 0, 1]) == 111
    eff_metal = (int(mr_img.pixels[0, 0, 2]) / 255.0) * float(metal.get("factor", 1.0))
    assert eff_metal == pytest.approx(expected_factor, abs=1e-4)


def test_pmx_preserves_extra_uvs_and_edge_scale_outline_width(tmp_path: Path) -> None:
    def pmx_text(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<i", len(b)) + b

    # PMX 2.0 header with utf8=1, extra_uvs=2, 1-byte indices.
    out = bytearray(b"PMX ")
    out += struct.pack("<fB8B", 2.0, 8, 1, 2, 1, 1, 1, 1, 1, 1)
    for field in ("Model", "Model", "", ""):
        out += pmx_text(field)
    # 3 vertices: pos(3f), normal(3f), uv0(2f), uv1(4f, z=w=0), uv2(4f, non-zero zw), BDEF1(bone=-1), edge_scale(f).
    verts = [
        ((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0), (0.1, 0.2, 0.0, 0.0), (1.0, 2.0, 3.0, 4.0), 0.5),
        ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0), (0.3, 0.4, 0.0, 0.0), (5.0, 6.0, 7.0, 8.0), 1.5),
        ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0), (0.5, 0.6, 0.0, 0.0), (9.0, 10.0, 11.0, 12.0), 0.0),
    ]
    out += struct.pack("<i", len(verts))
    for pos, nrm, uv0, uv1, uv2, edge_scale in verts:
        out += struct.pack("<3f3f2f4f4fBbf", *pos, *nrm, *uv0, *uv1, *uv2, 0, -1, edge_scale)
    # 1 triangle: 3 vertex indices (u8).
    out += struct.pack("<i3B", 3, 0, 1, 2)
    # 0 textures.
    out += struct.pack("<i", 0)
    # 1 material (3 indices).
    out += struct.pack("<i", 1)
    out += pmx_text("body") + pmx_text("body")
    out += struct.pack("<4f3ff3fB4ffbbBB", 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1, 0, 1)
    out += struct.pack("<B", 0) + pmx_text("") + struct.pack("<i", 3)
    # 0 bones, 0 morphs, 0 display frames, 0 rigid bodies, 0 joints.
    out += struct.pack("<5i", 0, 0, 0, 0, 0)

    file = tmp_path / "extra_uv.pmx"
    file.write_bytes(bytes(out))
    values, report = kata.io.external.read(file)
    assert not any("additional UV channels" in loss for loss in report["losses"])
    part = values["part/body"]
    assert isinstance(part, Geometry)
    assert part.corner["uv1"].shape == (3, 2)
    assert part.corner["uv2"].shape == (3, 4)
    np.testing.assert_allclose(part.point["outline_width"], [0.5, 1.5, 0.0], atol=1e-6)
