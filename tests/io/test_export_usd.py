"""Tests for OpenUSD export (`export_usd` and `kata.export(..., 'usd'|'usda'|'usdc'|'usdz')`)."""

from __future__ import annotations

import io
import json
import math
import struct
import zipfile
import zlib
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, UsdUtils

import kata
from kata.algorithms import shading, source
from kata.core.value import Data, Geometry, Image, Skeleton
from kata.kernels import materialx
from kata.kernels.usd import ScopeNamer, escape_identifier, topological_joint_order

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from kata.core.value import Value


def _decode_png(raw: bytes) -> tuple[int, int, int, int, NDArray[Any]]:
    """Decode an uncompressed-filter PNG written by `export_usd` and return `(w, h, bit_depth, color_type, pixels)`."""
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    width = height = bit_depth = color_type = 0
    idat_parts: list[bytes] = []
    while pos < len(raw):
        length = struct.unpack_from(">I", raw, pos)[0]
        ctype = raw[pos + 4 : pos + 8]
        payload = raw[pos + 8 : pos + 8 + length]
        crc = struct.unpack_from(">I", raw, pos + 8 + length)[0]
        assert crc == (zlib.crc32(ctype + payload) & 0xFFFFFFFF)
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            break
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    decompressed = zlib.decompress(b"".join(idat_parts))
    stride = 1 + width * channels * (bit_depth // 8)
    rows = np.frombuffer(decompressed, dtype=np.uint8).reshape(height, stride)
    assert np.all(rows[:, 0] == 0)
    pixel_bytes = np.ascontiguousarray(rows[:, 1:])
    dtype: Any = np.uint8 if bit_depth == 8 else ">u2"
    pixels = pixel_bytes.view(dtype).reshape(height, width, channels)
    return width, height, bit_depth, color_type, pixels


def _quat_to_rot_col(quat_xyzw: NDArray[np.float64]) -> NDArray[np.float64]:
    x, y, z, w = quat_xyzw / np.linalg.norm(quat_xyzw)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _matrix4d_to_numpy(mat: Gf.Matrix4d) -> NDArray[np.float64]:
    return np.array([[float(mat[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64)


def _assert_usdz_compliant(path: Path) -> None:
    checker_cls = getattr(UsdUtils, "ComplianceChecker", None)
    if checker_cls is not None:
        checker = checker_cls(arkit=False)
        checker.CheckCompliance(str(path))
        assert not checker.GetErrors(), checker.GetErrors()
        assert not checker.GetFailedChecks(), checker.GetFailedChecks()


def _build_mixed_polygon_fixture() -> tuple[dict[str, Value], dict[str, Any]]:
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.5, 0.5, 0.0],
            [2.0, 1.0, 0.0],
            [1.5, 1.2, 0.0],
        ],
        dtype=np.float32,
    )
    corners = np.array([0, 1, 2, 1, 4, 6, 3, 4, 5, 6, 7, 3], dtype=np.uint32)
    sizes = np.array([3, 4, 5], dtype=np.uint32)
    uv0 = np.linspace(0.0, 0.9, 24, dtype=np.float32).reshape(12, 2)
    uv1 = np.linspace(0.1, 0.8, 24, dtype=np.float32).reshape(12, 2)
    normals = np.tile([0.0, 0.0, 1.0], (12, 1)).astype(np.float32)
    tangents = np.tile([1.0, 0.0, 0.0], (12, 1)).astype(np.float32)
    flow = np.tile([0.5, -0.5], (12, 1)).astype(np.float32)
    rest = points + np.float32(0.1)
    outline_n = np.tile([0.0, 1.0, 0.0], (8, 1)).astype(np.float32)
    outline_w = np.linspace(0.5, 1.5, 8, dtype=np.float32)
    outline_z = np.linspace(-0.004, 0.006, 8, dtype=np.float32)
    corner_sharp = np.array([0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0], dtype=np.float32)

    geo = Geometry.polygons(points, corners, sizes, point_ids=np.arange(100, 108), face_ids=[10, 20, 30]).replace(
        point={
            "rest": rest,
            "outline_normal": outline_n,
            "outline_width": outline_w,
            "outline_z": outline_z,
            "corner_sharpness": corner_sharp,
            "morph/skin": np.zeros((8, 3), dtype=np.float32),
        },
        corner={"normal": normals, "uv": uv0, "uv1": uv1, "tangent": tangents, "flow": flow},
        face={
            "material": np.array([0, 1, 0], dtype=np.uint16),
            "region/skin": np.array([True, True, False]),
            "region/overlap": np.array([False, True, True]),
        },
        edge={
            "point": np.array([[0, 1], [1, 2]], dtype=np.uint32),
            "crease": np.array([1.5, 0.0], dtype=np.float32),
        },
        whole={"materials": ("material/skin", "material/cloth")},
    )
    values: dict[str, Value] = {
        "part/body/torso": geo,
        "material/skin": Data(
            {"open_pbr": {"base_color": [0.9, 0.7, 0.6]}, "kata_toon": {}, "draw": {"double_sided": True}}
        ),
        "material/cloth": Data({"open_pbr": {"base_color": [0.2, 0.3, 0.8]}, "kata_toon": {}, "draw": {}}),
    }
    expected: dict[str, Any] = {
        "corners": corners,
        "uv0": uv0,
        "uv1": uv1,
        "rest": rest,
        "tangents": tangents,
        "flow": flow,
        "outline_n": outline_n,
        "outline_w": outline_w,
        "outline_z": outline_z,
    }
    return values, expected


def _build_out_of_order_rig() -> tuple[dict[str, Value], dict[str, Any]]:
    names = ("hand.L", "pelvis", "upper_arm.L", "extra_0", "extra_1", "extra_2")
    parents = np.array([2, -1, 1, 1, 1, 1], dtype=np.int32)
    angle = math.pi / 3.0
    rot_q = np.array([0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0)], dtype=np.float64)
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (6, 1)).astype(np.float32)
    rotations[2] = rot_q.astype(np.float32)
    scales = np.ones((6, 3), dtype=np.float32)
    scales[2] = np.array([1.5, 2.0, 0.5], dtype=np.float32)
    translations = np.zeros((6, 3), dtype=np.float32)
    translations[1] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    translations[2] = np.array([0.2, 0.4, -0.1], dtype=np.float32)
    translations[0] = np.array([0.3, 0.0, 0.0], dtype=np.float32)

    inv_binds = np.tile(np.eye(4, dtype=np.float32), (6, 1, 1))
    col_bind = np.eye(4, dtype=np.float64)
    col_bind[:3, :3] = _quat_to_rot_col(rot_q) @ np.diag(scales[2].astype(np.float64))
    col_bind[:3, 3] = np.array([0.2, 1.4, -0.1], dtype=np.float64)
    inv_binds[2] = np.linalg.inv(col_bind).astype(np.float32)

    skeleton = Skeleton(
        names,
        {
            "parent": parents,
            "translation": translations,
            "rotation": rotations,
            "scale": scales,
            "inverse_bind": inv_binds,
            "inherit_scale": np.ones(6, dtype=bool),
            "follow": np.full(6, -1, dtype=np.int32),
        },
    )
    morph_delta = np.zeros((4, 3), dtype=np.float32)
    morph_delta[1] = [0.0, 0.05, 0.0]
    morph_delta[3] = [0.02, -0.01, 0.03]
    mesh_geo = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2, 3],
        4,
    ).replace(
        point={
            "skin_joint": np.tile([0, 1, 2, 3, 4, 5], (4, 1)).astype(np.uint16),
            "skin_weight": np.tile([0.3, 0.25, 0.15, 0.1, 0.1, 0.1], (4, 1)).astype(np.float32),
            "morph/smile": morph_delta,
        },
        whole={"joints": ["pelvis", "upper_arm.L", "hand.L", "extra_0", "extra_1", "extra_2"]},
    )
    expected: dict[str, Any] = {
        "names": names,
        "parents": parents,
        "rot_q": rot_q,
        "scales": scales,
        "translations": translations,
        "inv_binds": inv_binds,
        "morph_delta": morph_delta,
    }
    return {"skeleton": skeleton, "part/arm": mesh_geo}, expected


def _build_rich_material_fixture() -> tuple[dict[str, Value], dict[str, NDArray[Any]]]:
    quad = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4).replace(
        corner={
            "uv": np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32),
            "uv1": np.array([[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]], dtype=np.float32),
        },
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/hero",)},
    )
    albedo_u8 = np.array([[[220, 180, 160, 255], [100, 120, 140, 255]]], dtype=np.uint8)
    rough_u16 = np.array([[[1000, 32768, 60000, 65535]]], dtype=np.uint16)
    normal_f32 = np.array([[[0.5, 0.5, 1.0]]], dtype=np.float32)
    toon_f16 = np.array([[[0.25, 0.75, 1.25]]], dtype=np.float16)

    mat = Data(
        {
            "open_pbr": {
                "base_color": {
                    "image": "image/albedo",
                    "sampler": {"uaddressmode": "periodic", "vaddressmode": "clamp", "filtertype": "linear"},
                },
                "specular_roughness": {"image": "image/rough", "component": "g", "texcoord": 1},
                "base_metalness": 0.2,
                "geometry_normal": {"image": "image/normal", "scale": [0.8, 0.6]},
                "emission_color": [1.0, 0.5, 0.0],
                "emission_luminance": 2.0,
                "geometry_opacity": 0.9,
                "specular_ior": 1.45,
                "coat_weight": 0.5,
                "coat_roughness": 0.15,
            },
            "kata_toon": {
                "shade_color": {"image": "image/toon_shade"},
                "shading_toony": 0.85,
                "outline": {"mode": "hull", "width": 2.0, "unit": "world_mm"},
            },
            "draw": {
                "alpha_mode": "mask",
                "alpha_cutoff": 0.4,
                "blend_mode": "premultiplied",
                "double_sided": True,
                "render_queue": 5,
                "depth_write": False,
                "stencil": {"ref": 2, "compare": "equal"},
                "cast_shadow": [0, 1],
                "receive_shadow": {"layer": 0, "weight": 0.7},
            },
        }
    )
    values: dict[str, Value] = {
        "part/quad": quad,
        "material/hero": mat,
        "image/albedo": Image(albedo_u8, "srgb"),
        "image/rough": Image(rough_u16, "linear"),
        "image/normal": Image(normal_f32, "linear"),
        "image/toon_shade": Image(toon_f16, "srgb"),
    }
    return values, {"albedo_u8": albedo_u8, "rough_u16": rough_u16}


def _assert_mtlx_and_preview_shaders(stage: Usd.Stage) -> None:
    shade_mat = UsdShade.Material(stage.GetPrimAtPath("/Character/Materials/hero"))

    mtlx_src = shade_mat.GetSurfaceOutput("mtlx").GetConnectedSource()
    pbr_shader = UsdShade.Shader(mtlx_src[0].GetPrim())
    assert pbr_shader.GetIdAttr().Get() == "ND_open_pbr_surface_surfaceshader"
    assert pbr_shader.GetInput("base_metalness").Get() == pytest.approx(0.2)
    img_base = UsdShade.Shader(stage.GetPrimAtPath("/Character/Materials/hero/mtlx_img_base_color"))
    assert img_base.GetIdAttr().Get() == "ND_image_color3"
    assert img_base.GetInput("file").GetAttr().GetColorSpace() == "srgb_texture"
    assert img_base.GetInput("uaddressmode").Get() == "periodic"
    ext_rough = UsdShade.Shader(stage.GetPrimAtPath("/Character/Materials/hero/mtlx_ext_specular_roughness"))
    assert ext_rough.GetIdAttr().Get() == "ND_extract_color4"
    assert ext_rough.GetInput("index").Get() == 1
    uv1_mtlx = UsdShade.Shader(stage.GetPrimAtPath("/Character/Materials/hero/mtlx_uv_1"))
    assert uv1_mtlx.GetIdAttr().Get() == "ND_texcoord_vector2"
    assert uv1_mtlx.GetInput("index").Get() == 1
    nm_shader = UsdShade.Shader(stage.GetPrimAtPath("/Character/Materials/hero/mtlx_nm_geometry_normal"))
    assert nm_shader.GetIdAttr().Get() == "ND_normalmap_vector2"
    assert tuple(nm_shader.GetInput("scale").Get()) == pytest.approx((0.8, 0.6))

    prev_src = shade_mat.GetSurfaceOutput().GetConnectedSource()
    prev_shader = UsdShade.Shader(prev_src[0].GetPrim())
    assert prev_shader.GetIdAttr().Get() == "UsdPreviewSurface"
    assert prev_shader.GetInput("metallic").Get() == pytest.approx(0.2)
    assert prev_shader.GetInput("opacity").Get() == pytest.approx(0.9)
    assert prev_shader.GetInput("opacityThreshold").Get() == pytest.approx(0.4)
    assert prev_shader.GetInput("ior").Get() == pytest.approx(1.45)
    assert prev_shader.GetInput("clearcoat").Get() == pytest.approx(0.5)
    assert prev_shader.GetInput("clearcoatRoughness").Get() == pytest.approx(0.15)
    assert tuple(prev_shader.GetInput("emissiveColor").Get()) == pytest.approx((2.0, 1.0, 0.0))
    uv_reader = UsdShade.Shader(stage.GetPrimAtPath("/Character/Materials/hero/preview_uv_st1"))
    assert uv_reader.GetIdAttr().Get() == "UsdPrimvarReader_float2"
    assert uv_reader.GetInput("varname").Get() == "st1"
    assert uv_reader.GetInput("varname").GetTypeName() == Sdf.ValueTypeNames.String
    prev_norm = UsdShade.Shader(stage.GetPrimAtPath("/Character/Materials/hero/preview_tex_normal"))
    assert prev_norm.GetInput("scale").Get() == Gf.Vec4f(2.0, 2.0, 2.0, 1.0)
    assert prev_norm.GetInput("bias").Get() == Gf.Vec4f(-1.0, -1.0, -1.0, 0.0)
    assert prev_norm.GetInput("sourceColorSpace").Get() == "raw"


def _assert_kata_material_attrs(stage: Usd.Stage) -> None:
    mat_prim = stage.GetPrimAtPath("/Character/Materials/hero")
    assert mat_prim.GetAttribute("kata:draw:alpha_mode").Get() == "mask"
    assert mat_prim.GetAttribute("kata:draw:alpha_cutoff").Get() == pytest.approx(0.4)
    assert mat_prim.GetAttribute("kata:draw:blend_mode").Get() == "premultiplied"
    assert mat_prim.GetAttribute("kata:draw:double_sided").Get() is True
    assert mat_prim.GetAttribute("kata:draw:render_queue").Get() == 5
    assert mat_prim.GetAttribute("kata:draw:depth_write").Get() is False
    assert json.loads(mat_prim.GetAttribute("kata:draw:stencil").Get()) == {"compare": "equal", "ref": 2}
    assert json.loads(mat_prim.GetAttribute("kata:draw:cast_shadow").Get()) == [0, 1]
    assert json.loads(mat_prim.GetAttribute("kata:draw:receive_shadow").Get()) == {"layer": 0, "weight": 0.7}

    toon_file = mat_prim.GetAttribute("kata:toon:shade_color:file")
    assert toon_file.Get().path == "./textures/toon_shade.png"
    assert toon_file.GetColorSpace() == "srgb_texture"
    assert json.loads(mat_prim.GetAttribute("kata:toon:data").Get())["shading_toony"] == pytest.approx(0.85)


def test_prim_path_escaping_and_collision_determinism() -> None:
    assert escape_identifier("valid_Name_1") == "valid_Name_1"
    assert escape_identifier("") == "prim"
    assert escape_identifier("", fallback="mesh") == "mesh"
    assert escape_identifier("01_bone") == "_01_bone"
    assert escape_identifier("head/face.front-left side") == "head_face_front_left_side"
    assert escape_identifier("a@b") == "a_x40_b"
    assert escape_identifier("脸") == f"_u{ord('脸'):04X}_"
    assert escape_identifier("\U0001f600") == "_U0001F600_"

    variants = [
        ["a/b", "a.b", "a_b", "01", "_01", "脸"],
        ["脸", "_01", "01", "a_b", "a.b", "a/b"],
        ["a.b", "01", "a/b", "脸", "a_b", "_01"],
    ]
    maps = [ScopeNamer(names).mapping for names in variants]
    assert maps[0] == maps[1] == maps[2]
    assert maps[0]["a_b"] == "a_b"
    assert maps[0]["a.b"] == "a_b_2"
    assert maps[0]["a/b"] == "a_b_3"
    assert maps[0]["_01"] == "_01"
    assert maps[0]["01"] == "_01_2"
    assert maps[0]["脸"] == f"_u{ord('脸'):04X}_"

    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/01-材质",)},
    )
    values: dict[str, Value] = {
        "part/01.脸": tri,
        "material/01-材质": Data({"open_pbr": {"base_color": [0.9, 0.8, 0.7]}, "kata_toon": {}, "draw": {}}),
    }
    usda_bytes, _ = kata.export_usd(values, format="usda")
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().ImportFromString(usda_bytes.decode("utf-8"))
    geo_children = [p.GetName() for p in stage.GetPrimAtPath("/Character/Geometry").GetChildren()]
    mat_children = [p.GetName() for p in stage.GetPrimAtPath("/Character/Materials").GetChildren()]
    assert geo_children == [escape_identifier("01.脸")]
    assert mat_children == [escape_identifier("01-材质")]


def test_lossless_polygons_v_flipped_uvs_primvars_and_subsets(tmp_path: Path) -> None:
    values, exp = _build_mixed_polygon_fixture()
    out = tmp_path / "mesh.usda"
    _, report = kata.export(values, "usda", path=out)
    assert report["losses"] == []

    stage = Usd.Stage.Open(str(out))
    assert stage.GetDefaultPrim().GetPath() == "/Character"
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y
    assert UsdGeom.GetStageMetersPerUnit(stage) == pytest.approx(1.0)
    assert Usd.ModelAPI(stage.GetDefaultPrim()).GetKind() == Kind.Tokens.component

    mesh_prim = stage.GetPrimAtPath("/Character/Geometry/body_torso")
    mesh = UsdGeom.Mesh(mesh_prim)
    assert mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.none
    assert mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.rightHanded
    assert list(mesh.GetFaceVertexCountsAttr().Get()) == [3, 4, 5]
    assert list(mesh.GetFaceVertexIndicesAttr().Get()) == exp["corners"].tolist()
    assert mesh.GetDoubleSidedAttr().Get() is True
    assert mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying

    pv = UsdGeom.PrimvarsAPI(mesh)
    uv0, uv1 = exp["uv0"], exp["uv1"]
    assert np.allclose(np.asarray(pv.GetPrimvar("st").Get()), np.column_stack([uv0[:, 0], 1.0 - uv0[:, 1]]))
    assert np.allclose(np.asarray(pv.GetPrimvar("st1").Get()), np.column_stack([uv1[:, 0], 1.0 - uv1[:, 1]]))
    assert pv.GetPrimvar("st").GetInterpolation() == UsdGeom.Tokens.faceVarying
    assert list(pv.GetPrimvar("kata:pointId").Get()) == list(range(100, 108))
    assert list(pv.GetPrimvar("kata:faceId").Get()) == [10, 20, 30]
    assert np.allclose(np.asarray(pv.GetPrimvar("rest").Get()), exp["rest"])
    assert np.allclose(np.asarray(pv.GetPrimvar("tangents").Get()), exp["tangents"])
    assert np.allclose(np.asarray(pv.GetPrimvar("kata:flow").Get()), exp["flow"])
    assert np.allclose(np.asarray(pv.GetPrimvar("kata:outlineNormal").Get()), exp["outline_n"])
    assert np.allclose(np.asarray(pv.GetPrimvar("kata:outlineWidth").Get()), exp["outline_w"])
    assert np.allclose(np.asarray(pv.GetPrimvar("kata:outlineZ").Get()), exp["outline_z"])
    assert np.allclose(np.asarray(pv.GetPrimvar("displayColor").Get()), [[0.9, 0.7, 0.6]])
    assert list(mesh.GetCreaseIndicesAttr().Get()) == [0, 1]
    assert list(mesh.GetCreaseLengthsAttr().Get()) == [2]
    assert list(mesh.GetCreaseSharpnessesAttr().Get()) == pytest.approx([1.5])
    assert list(mesh.GetCornerIndicesAttr().Get()) == [1, 6]
    assert list(mesh.GetCornerSharpnessesAttr().Get()) == pytest.approx([2.0, 3.0])

    mat_subsets = UsdGeom.Subset.GetGeomSubsets(mesh, familyName="materialBind")
    reg_subsets = UsdGeom.Subset.GetGeomSubsets(mesh, familyName="kataRegion")
    assert len(mat_subsets) == 2
    assert len(reg_subsets) == 2
    assert UsdGeom.Subset.GetFamilyType(mesh, "kataRegion") == UsdGeom.Tokens.unrestricted
    reg_by_name = {
        s.GetPrim().GetAttribute("kata:regionName").Get(): list(s.GetIndicesAttr().Get()) for s in reg_subsets
    }
    assert reg_by_name == {"skin": [0, 1], "overlap": [1, 2]}
    child_names = [child.GetName() for child in mesh_prim.GetChildren()]
    assert len(child_names) == len(set(child_names)) == 5


def test_usdskel_toposort_row_vector_matrices_wide_skin_and_sparse_blendshapes(tmp_path: Path) -> None:
    values, exp = _build_out_of_order_rig()
    new_order, old_to_new = topological_joint_order(exp["parents"].tolist())
    assert [exp["names"][i] for i in new_order] == [
        "pelvis",
        "upper_arm.L",
        "hand.L",
        "extra_0",
        "extra_1",
        "extra_2",
    ]

    out = tmp_path / "rigged.usdc"
    data, report = kata.export_usd(values, path=out)
    assert data[:8] == b"PXR-USDC"
    assert any("topological order" in w for w in report["warnings"])

    stage = Usd.Stage.Open(str(out))
    assert stage.GetPrimAtPath("/Character").GetTypeName() == "SkelRoot"
    skel = UsdSkel.Skeleton(stage.GetPrimAtPath("/Character/Skeleton"))
    assert list(skel.GetJointsAttr().Get())[:3] == ["pelvis", "pelvis/upper_arm_L", "pelvis/upper_arm_L/hand_L"]
    assert list(skel.GetJointNamesAttr().Get())[:3] == ["pelvis", "upper_arm.L", "hand.L"]
    assert UsdSkel.Topology(skel.GetJointsAttr().Get()).Validate()[0]

    arm_idx = old_to_new[2]
    bind_row = _matrix4d_to_numpy(skel.GetBindTransformsAttr().Get()[arm_idx])
    rest_row = _matrix4d_to_numpy(skel.GetRestTransformsAttr().Get()[arm_idx])
    expected_bind_row = np.linalg.inv(exp["inv_binds"][2].astype(np.float64)).T
    assert np.allclose(bind_row, expected_bind_row, atol=1e-5)

    probe = np.array([0.7, -0.3, 0.4], dtype=np.float64)
    got_p = (np.array([*probe, 1.0]) @ rest_row)[:3]
    rot_scaled = _quat_to_rot_col(exp["rot_q"]) @ (exp["scales"][2].astype(np.float64) * probe)
    expected_p = rot_scaled + exp["translations"][2].astype(np.float64)
    assert np.allclose(got_p, expected_p, atol=1e-6)

    binding = UsdSkel.BindingAPI(stage.GetPrimAtPath("/Character/Geometry/arm"))
    assert binding.GetSkeletonRel().GetTargets() == ["/Character/Skeleton"]
    assert _matrix4d_to_numpy(binding.GetGeomBindTransformAttr().Get()) == pytest.approx(np.eye(4))
    ji_pv = binding.GetJointIndicesPrimvar()
    jw_pv = binding.GetJointWeightsPrimvar()
    assert ji_pv.GetElementSize() == 6
    assert jw_pv.GetElementSize() == 6
    assert list(ji_pv.Get())[:6] == [0, 1, 2, 3, 4, 5]
    assert list(jw_pv.Get())[:6] == pytest.approx([0.3, 0.25, 0.15, 0.1, 0.1, 0.1])

    assert list(binding.GetBlendShapesAttr().Get()) == ["smile"]
    bs = UsdSkel.BlendShape(stage.GetPrimAtPath(binding.GetBlendShapeTargetsRel().GetTargets()[0]))
    assert list(bs.GetPointIndicesAttr().Get()) == [1, 3]
    assert np.allclose(np.asarray(bs.GetOffsetsAttr().Get()), exp["morph_delta"][[1, 3]])

    rigged_usdz = tmp_path / "rigged.usdz"
    kata.export_usd(values, path=rigged_usdz)
    _assert_usdz_compliant(rigged_usdz)


def test_materials_open_pbr_preview_fallback_toon_usdz_and_png_bit_depths(tmp_path: Path) -> None:
    values, expected_px = _build_rich_material_fixture()
    usdz_path = tmp_path / "hero.usdz"
    usdz_bytes, report = kata.export_usd(values, path=usdz_path)
    assert usdz_path.read_bytes() == usdz_bytes
    assert any("quantized float32 to 16-bit PNG" in w for w in report["warnings"])
    assert any("quantized float16 to 16-bit PNG (clamped to [0, 1])" in w for w in report["warnings"])

    with zipfile.ZipFile(io.BytesIO(usdz_bytes)) as archive:
        entries = set(archive.namelist())
        assert "scene.usdc" in entries
        assert {
            "textures/albedo.png",
            "textures/rough.png",
            "textures/normal.png",
            "textures/toon_shade.png",
        } <= entries

        _, _, bd8, ct8, px8 = _decode_png(archive.read("textures/albedo.png"))
        assert (bd8, ct8) == (8, 6)
        assert np.array_equal(px8, expected_px["albedo_u8"])

        _, _, bd16, ct16, px16 = _decode_png(archive.read("textures/rough.png"))
        assert (bd16, ct16) == (16, 6)
        assert np.array_equal(px16.astype(np.uint16), expected_px["rough_u16"])

        _, _, bd_f16, ct_f16, px_f16 = _decode_png(archive.read("textures/toon_shade.png"))
        assert (bd_f16, ct_f16) == (16, 2)
        assert int(px_f16[0, 0, 2]) == 65535

    stage = Usd.Stage.Open(str(usdz_path))
    _assert_mtlx_and_preview_shaders(stage)
    _assert_kata_material_attrs(stage)
    _assert_usdz_compliant(usdz_path)


def test_formats_round_trip_compliance_deliver_skip_and_errors(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        corner={"uv": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)},
    )
    helper = Geometry.polygons([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]], [0, 1, 2]).replace(
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"deliver": False, "materials": ("material/helper",)},
    )
    tri_asset = lib.add("mesh/tri", tri, kind="geometry", source="test", author="test", license="MIT")
    helper_asset = lib.add("mesh/helper", helper, kind="geometry", source="test", author="test", license="MIT")
    tex_asset = lib.add(
        "tex/base",
        Image(np.array([[[200, 150, 100, 255]]], dtype=np.uint8), "srgb"),
        kind="image",
        source="test",
        author="test",
        license="MIT",
    )
    character = (
        kata.Character(lib)
        .apply(source.load, "part/tri", value=tri_asset)
        .apply(source.load, "part/cage", value=helper_asset)
        .apply(source.load, "image/base", value=tex_asset)
        .apply(shading.material_set, "material/base", open_pbr={"base_color": {"image": "image/base"}})
        .apply(shading.material_set, "material/helper", open_pbr={"base_color": [1.0, 0.0, 1.0]})
        .apply(shading.assign_material, "part/tri", material="material/base")
    )
    steps_before = character.steps

    usdz_mem, report_mem = kata.export_usd(character)
    assert character.steps == steps_before
    assert report_mem["skipped"] == ["part/cage"]
    assert zipfile.is_zipfile(io.BytesIO(usdz_mem))

    formats: tuple[Literal["usda", "usdc", "usd", "usdz"], ...] = ("usda", "usdc", "usd", "usdz")
    for ext in formats:
        target_dir = tmp_path / f"out_{ext}"
        target_file = target_dir / f"model.{ext}"
        exported, report = kata.export(character, ext, path=target_file)
        assert target_file.read_bytes() == exported
        assert report["skipped"] == ["part/cage"]
        if ext != "usdz":
            assert (target_dir / "textures" / "base.png").is_file()
        stage = Usd.Stage.Open(str(target_file))
        assert stage.GetPrimAtPath("/Character/Geometry/tri").IsValid()
        assert not stage.GetPrimAtPath("/Character/Geometry/cage").IsValid()
        assert not stage.GetPrimAtPath("/Character/Materials/helper").IsValid()

    _assert_usdz_compliant(tmp_path / "out_usdz" / "model.usdz")

    with pytest.raises(ValueError, match="disagrees"):
        kata.export_usd(character, path=tmp_path / "bad.usda", format="usdc")
    with pytest.raises(ValueError, match="cannot infer USD format"):
        kata.export_usd(character, path=tmp_path / "bad.glb")
    with pytest.raises(ValueError, match="missing material slot"):
        kata.export_usd({"part/tri": tri.replace(face={"material": [0]}, whole={"materials": ("material/nope",)})})
    missing_img_mat = Data({"open_pbr": {"base_color": {"image": "image/missing"}}, "kata_toon": {}, "draw": {}})
    with pytest.raises(ValueError, match="missing image slot"):
        kata.export_usd(
            {
                "part/tri": tri.replace(face={"material": [0]}, whole={"materials": ("material/m",)}),
                "material/m": missing_img_mat,
            }
        )
    bad_pbr_mat = Data({"open_pbr": {"not_a_real_input": 1.0}, "kata_toon": {}, "draw": {}})
    with pytest.raises(ValueError, match="unknown OpenPBR Surface input"):
        kata.export_usd(
            {
                "part/tri": tri.replace(face={"material": [0]}, whole={"materials": ("material/m",)}),
                "material/m": bad_pbr_mat,
            }
        )


def test_skin_validation_zero_weight_padding_incomplete_pairs_and_normalization(tmp_path: Path) -> None:
    skeleton = Skeleton(
        ("root", "child"),
        {
            "parent": np.array([-1, 0], dtype=np.int32),
            "translation": np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            "rotation": np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)).astype(np.float32),
            "scale": np.ones((2, 3), dtype=np.float32),
            "inverse_bind": np.tile(np.eye(4, dtype=np.float32), (2, 1, 1)),
            "inherit_scale": np.ones(2, dtype=bool),
            "follow": np.full(2, -1, dtype=np.int32),
        },
    )
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2])

    # Zero-weight out-of-range joint index (65535) is masked to 0; unnormalized rows normalize to 1.0;
    # zero-sum vertex records a suspect warning.
    padded = tri.replace(
        point={
            "skin_joint": np.array([[1, 65535], [0, 1], [65535, 65535]], dtype=np.uint16),
            "skin_weight": np.array([[2.0, 0.0], [1.0, 3.0], [0.0, 0.0]], dtype=np.float32),
        }
    )
    out = tmp_path / "padded.usda"
    _, report = kata.export_usd({"skeleton": skeleton, "part/padded": padded}, path=out)
    assert any("normalized skin_weight" in w for w in report["warnings"])
    assert any("zero total skin_weight" in w for w in report["warnings"])
    stage = Usd.Stage.Open(str(out))
    binding = UsdSkel.BindingAPI(stage.GetPrimAtPath("/Character/Geometry/padded"))
    assert list(binding.GetJointIndicesPrimvar().Get()) == [1, 0, 0, 1, 0, 0]
    assert list(binding.GetJointWeightsPrimvar().Get()) == pytest.approx([1.0, 0.0, 0.25, 0.75, 0.0, 0.0])

    # Incomplete skin pairs record explicit losses instead of being silently ignored.
    joints_only = tri.replace(point={"skin_joint": np.zeros((3, 2), dtype=np.uint16)})
    _, rep_jo = kata.export_usd({"skeleton": skeleton, "part/jo": joints_only}, format="usda")
    assert any("skin_joint omitted because matching skin_weight is absent" in loss for loss in rep_jo["losses"])

    weights_only = tri.replace(point={"skin_weight": np.ones((3, 2), dtype=np.float32)})
    _, rep_wo = kata.export_usd({"skeleton": skeleton, "part/wo": weights_only}, format="usda")
    assert any("skin_weight omitted because matching skin_joint is absent" in loss for loss in rep_wo["losses"])

    # Weighted out-of-range joint, negative weight, and non-finite weight all raise ValueError.
    bad_idx = tri.replace(
        point={
            "skin_joint": np.array([[9, 0], [0, 0], [0, 0]], dtype=np.uint16),
            "skin_weight": np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        }
    )
    with pytest.raises(ValueError, match="out of range"):
        kata.export_usd({"skeleton": skeleton, "part/bad": bad_idx}, format="usda")

    neg_w = tri.replace(
        point={
            "skin_joint": np.zeros((3, 2), dtype=np.uint16),
            "skin_weight": np.array([[-0.5, 1.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        }
    )
    with pytest.raises(ValueError, match="negative skin_weight"):
        kata.export_usd({"skeleton": skeleton, "part/neg": neg_w}, format="usda")

    nan_w = tri.replace(
        point={
            "skin_joint": np.zeros((3, 2), dtype=np.uint16),
            "skin_weight": np.array([[float("nan"), 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        }
    )
    with pytest.raises(ValueError, match="non-finite skin_weight"):
        kata.export_usd({"skeleton": skeleton, "part/nan": nan_w}, format="usda")


def test_textured_emission_luminance_preview_fallback_and_warning(tmp_path: Path) -> None:
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        corner={"uv": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)},
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/glow",)},
    )
    lum_img = Image(np.array([[[128, 128, 128, 255]]], dtype=np.uint8), "linear")

    # Constant emission_color + textured emission_luminance keeps constant emissiveColor in PreviewSurface.
    mat_const = Data(
        {
            "open_pbr": {
                "emission_color": [0.2, 0.6, 1.0],
                "emission_luminance": {"image": "image/lum"},
            },
            "kata_toon": {},
            "draw": {},
        }
    )
    out1 = tmp_path / "glow_const.usdz"
    _, rep1 = kata.export_usd(
        {"part/tri": tri, "material/glow": mat_const, "image/lum": lum_img},
        path=out1,
    )
    assert any("emission_luminance texture approximated" in w for w in rep1["warnings"])
    stage1 = Usd.Stage.Open(str(out1))
    prev1 = UsdShade.Shader(stage1.GetPrimAtPath("/Character/Materials/glow/PreviewSurface"))
    assert tuple(prev1.GetInput("emissiveColor").Get()) == pytest.approx((0.2, 0.6, 1.0))
    mtlx1 = UsdShade.Shader(stage1.GetPrimAtPath("/Character/Materials/glow/OpenPBRSurface"))
    assert mtlx1.GetInput("emission_luminance").HasConnectedSource()

    # Textured emission_luminance alone wires monochrome emissiveColor with sourceColorSpace="raw" (never sRGB).
    mat_lum_only = Data(
        {
            "open_pbr": {"emission_luminance": {"image": "image/lum"}},
            "kata_toon": {},
            "draw": {},
        }
    )
    out2 = tmp_path / "glow_lum_only.usdz"
    _, rep2 = kata.export_usd(
        {"part/tri": tri, "material/glow": mat_lum_only, "image/lum": lum_img},
        path=out2,
    )
    assert any("emission_luminance texture approximated" in w for w in rep2["warnings"])
    stage2 = Usd.Stage.Open(str(out2))
    prev_tex = UsdShade.Shader(stage2.GetPrimAtPath("/Character/Materials/glow/preview_tex_emissiveColor"))
    assert prev_tex.GetInput("sourceColorSpace").Get() == "raw"


def test_export_usd_empty_geometry_texture_slot_collision_and_zero_quat(tmp_path: Path) -> None:
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2]).replace(
        corner={"uv": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)},
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/a",)},
    )
    tri_b = tri.replace(whole={"materials": ("material/b",)})
    img_prefixed = Image(np.array([[[255, 0, 0, 255]]], dtype=np.uint8), "srgb")
    img_bare = Image(np.array([[[0, 0, 255, 255]]], dtype=np.uint8), "srgb")
    zero_quat_skel = Skeleton(
        ("root",),
        {
            "parent": np.array([-1], dtype=np.int32),
            "translation": np.array([[0.0, 0.5, 0.0]], dtype=np.float32),
            "rotation": np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            "scale": np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
            "inverse_bind": np.tile(np.eye(4, dtype=np.float32), (1, 1, 1)),
            "inherit_scale": np.ones(1, dtype=bool),
            "follow": np.full(1, -1, dtype=np.int32),
        },
    )
    values: dict[str, Value] = {
        "part/empty": Geometry(),
        "part/a": tri,
        "part/b": tri_b,
        "skeleton": zero_quat_skel,
        "material/a": Data({"open_pbr": {"base_color": {"image": "image/foo"}}, "kata_toon": {}, "draw": {}}),
        "material/b": Data({"open_pbr": {"base_color": {"image": "foo"}}, "kata_toon": {}, "draw": {}}),
        "image/foo": img_prefixed,
        "foo": img_bare,
    }
    usdz_path = tmp_path / "edge_cases.usdz"
    usdz_bytes, report = kata.export_usd(values, path=usdz_path)
    assert "part/empty" in report["skipped"]

    # Both "image/foo" and "foo" survive as distinct PNG files without overwriting each other.
    with zipfile.ZipFile(io.BytesIO(usdz_bytes)) as archive:
        tex_entries = sorted(name for name in archive.namelist() if name.startswith("textures/"))
        assert len(tex_entries) == 2
        decoded = [tuple(_decode_png(archive.read(name))[4][0, 0].tolist()) for name in tex_entries]
        assert set(decoded) == {(255, 0, 0, 255), (0, 0, 255, 255)}

    # Zero-norm quaternion falls back to identity rotation in UsdSkel restTransforms.
    stage = Usd.Stage.Open(str(usdz_path))
    assert not stage.GetPrimAtPath("/Character/Geometry/empty").IsValid()
    skel = UsdSkel.Skeleton(stage.GetPrimAtPath("/Character/Skeleton"))
    rest_mat = _matrix4d_to_numpy(skel.GetRestTransformsAttr().Get()[0])
    expected_rest = np.eye(4, dtype=np.float64)
    expected_rest[3, :3] = [0.0, 0.5, 0.0]
    assert np.allclose(rest_mat, expected_rest, atol=1e-6)


def _assert_roundtrip_body(
    back_body: Geometry,
    expected: dict[str, Any],
    shading_n: NDArray[np.float32],
    corner_col: NDArray[np.float32],
) -> None:
    np.testing.assert_array_equal(back_body.face["size"], [3, 4, 5])
    np.testing.assert_array_equal(back_body.corner["point"], expected["corners"])
    np.testing.assert_array_equal(back_body.point["id"], np.arange(100, 108, dtype=np.uint64))
    np.testing.assert_array_equal(back_body.face["id"], np.array([10, 20, 30], dtype=np.uint64))
    np.testing.assert_allclose(back_body.corner["uv"], expected["uv0"], atol=1e-6)
    np.testing.assert_allclose(back_body.corner["uv1"], expected["uv1"], atol=1e-6)
    np.testing.assert_allclose(back_body.corner["shading_normal"], shading_n, atol=1e-5)
    np.testing.assert_allclose(back_body.corner["color"], corner_col, atol=1e-5)
    np.testing.assert_allclose(back_body.corner["tangent"], expected["tangents"], atol=1e-5)
    np.testing.assert_allclose(back_body.corner["flow"], expected["flow"], atol=1e-6)
    np.testing.assert_allclose(back_body.point["rest"], expected["rest"], atol=1e-6)
    np.testing.assert_allclose(back_body.point["outline_normal"], expected["outline_n"], atol=1e-5)
    np.testing.assert_allclose(back_body.point["outline_width"], expected["outline_w"], atol=1e-6)
    np.testing.assert_allclose(back_body.point["outline_z"], expected["outline_z"], atol=1e-6)
    np.testing.assert_allclose(back_body.point["corner_sharpness"][[1, 6]], [2.0, 3.0], atol=1e-6)
    np.testing.assert_array_equal(back_body.edge["point"], [[0, 1]])
    np.testing.assert_allclose(back_body.edge["crease"], [1.5], atol=1e-6)
    np.testing.assert_array_equal(back_body.face["region/skin"], [True, True, False])
    np.testing.assert_array_equal(back_body.face["region/overlap"], [False, True, True])
    assert set(back_body.whole["materials"]) == {"material/skin", "material/cloth"}
    mats_by_face = [back_body.whole["materials"][int(i)] for i in back_body.face["material"]]
    assert mats_by_face == ["material/skin", "material/cloth", "material/skin"]


def _assert_roundtrip_rig_and_materials(back: dict[str, Value], rig_expected: dict[str, Any]) -> None:
    back_skel = back["skeleton"]
    assert isinstance(back_skel, Skeleton)
    assert set(back_skel.names) == set(rig_expected["names"])
    u_idx = back_skel.names.index("upper_arm.L")
    assert back_skel.names[int(back_skel.joint["parent"][u_idx])] == "pelvis"
    np.testing.assert_allclose(back_skel.joint["translation"][u_idx], rig_expected["translations"][2], atol=1e-5)
    np.testing.assert_allclose(back_skel.joint["scale"][u_idx], rig_expected["scales"][2], atol=1e-5)
    np.testing.assert_allclose(back_skel.joint["inverse_bind"][u_idx], rig_expected["inv_binds"][2], atol=1e-4)

    back_arm = back["part/arm"]
    assert isinstance(back_arm, Geometry)
    np.testing.assert_array_equal(back_arm.face["size"], [4])
    assert back_arm.point["skin_joint"].shape == (4, 6)
    np.testing.assert_allclose(back_arm.point["skin_weight"].sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(back_arm.point["morph/smile"], rig_expected["morph_delta"], atol=1e-6)

    # OpenPBR, kata_toon, draw, and textures (8-bit and 16-bit PNG files).
    back_hero_mat = back["material/hero"]
    assert isinstance(back_hero_mat, Data)
    open_pbr = back_hero_mat.value["open_pbr"]
    assert open_pbr["base_metalness"] == pytest.approx(0.2, abs=1e-5)
    assert open_pbr["specular_roughness"]["component"] == "g"
    assert open_pbr["specular_roughness"]["texcoord"] == 1
    assert open_pbr["geometry_normal"]["scale"] == pytest.approx((0.8, 0.6), abs=1e-5)
    assert back_hero_mat.value["kata_toon"]["shading_toony"] == pytest.approx(0.85)
    assert back_hero_mat.value["draw"]["alpha_mode"] == "mask"
    assert back_hero_mat.value["draw"]["double_sided"] is True

    albedo_img = back[open_pbr["base_color"]["image"]]
    rough_img = back[open_pbr["specular_roughness"]["image"]]
    assert isinstance(albedo_img, Image)
    assert isinstance(rough_img, Image)
    assert albedo_img.colorspace == "srgb"
    assert albedo_img.pixels.dtype == np.uint8
    assert rough_img.colorspace == "linear"
    assert rough_img.pixels.dtype == np.uint16


@pytest.mark.parametrize("ext", ["usdz", "usda", "usdc", "usd"])
def test_usd_roundtrip_preserves_geometry_rig_morphs_shading_normals_and_materials(
    tmp_path: Path, ext: Literal["usdz", "usda", "usdc", "usd"]
) -> None:
    poly_values, expected = _build_mixed_polygon_fixture()
    rig_values, rig_expected = _build_out_of_order_rig()
    mat_values, _ = _build_rich_material_fixture()

    body = poly_values["part/body/torso"]
    assert isinstance(body, Geometry)
    shading_n = np.tile([0.0, 0.6, 0.8], (len(body.corner["point"]), 1)).astype(np.float32)
    corner_col = np.tile([0.2, 0.4, 0.6, 0.9], (len(body.corner["point"]), 1)).astype(np.float32)
    body = body.replace(corner={"shading_normal": shading_n, "color": corner_col})

    combined: dict[str, Value] = {
        **poly_values,
        "part/body/torso": body,
        "skeleton": rig_values["skeleton"],
        "part/arm": rig_values["part/arm"],
        "part/hero_quad": mat_values["part/quad"] if "part/quad" in mat_values else mat_values["part/hero"],
        "material/hero": mat_values["material/hero"],
        "image/albedo": mat_values["image/albedo"],
        "image/rough": mat_values["image/rough"],
        "image/normal": mat_values["image/normal"],
        "image/toon_shade": mat_values["image/toon_shade"],
    }
    out_path = tmp_path / f"roundtrip.{ext}"
    _, export_rep = kata.export_usd(combined, path=out_path)
    assert not any("shading_normal" in loss for loss in export_rep["losses"])

    back, read_rep = kata.io.external.read(out_path)
    assert not read_rep["losses"], read_rep["losses"]

    back_body = back["part/body_torso"]
    assert isinstance(back_body, Geometry)
    _assert_roundtrip_body(back_body, expected, shading_n, corner_col)
    _assert_roundtrip_rig_and_materials(back, rig_expected)


def test_usd_export_reports_spring_bones_in_losses(tmp_path: Path) -> None:
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    values: dict[str, Value] = {
        "part/tri": tri,
        "spring_bones": Data({"springs": [{"name": "hair", "joints": []}]}),
    }
    _, report = kata.export_usd(values, path=tmp_path / "sb.usda")
    assert any("spring_bones" in loss for loss in report["losses"])


def _write_z_up_preview_stage(usda_path: Path) -> None:
    stage = Usd.Stage.CreateNew(str(usda_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)

    mesh = UsdGeom.Mesh.Define(stage, "/Scene/QuadMesh")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(100, 0, 0), Gf.Vec3f(100, 0, 200), Gf.Vec3f(0, 0, 200)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(0, -1, 0)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set([Gf.Vec2f(0.0, 0.2), Gf.Vec2f(1.0, 0.8)])
    pv.SetIndices([0, 1, 1, 0])

    mat = UsdShade.Material.Define(stage, "/Scene/PreviewMat")
    shader = UsdShade.Shader.Define(stage, "/Scene/PreviewMat/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.1)
    shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)

    uv_reader = UsdShade.Shader.Define(stage, "/Scene/PreviewMat/UV")
    uv_reader.CreateIdAttr("UsdPrimvarReader_float2")
    uv_reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")

    tex = UsdShade.Shader.Define(stage, "/Scene/PreviewMat/AlbedoTex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./albedo.png"))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    UsdGeom.Camera.Define(stage, "/Scene/MainCam")
    stage.GetRootLayer().Save()


def test_usd_read_z_up_cm_preview_surface_and_indexed_uvs(tmp_path: Path) -> None:
    tex_path = tmp_path / "albedo.png"
    kata.io.write_image(Image(np.full((2, 2, 3), [180, 90, 45], dtype=np.uint8), "srgb"), tex_path)
    usda_path = tmp_path / "external_dcc.usda"
    _write_z_up_preview_stage(usda_path)

    values, report = kata.io.external.read(usda_path)
    assert any("upAxis from Z to Y" in d for d in report["defaults"])
    assert any("metersPerUnit=0.01" in d for d in report["defaults"])
    assert any("UsdPreviewSurface" in d for d in report["defaults"])
    assert any("Camera" in loss for loss in report["losses"])

    part = values["part/QuadMesh"]
    assert isinstance(part, Geometry)
    np.testing.assert_array_equal(part.face["size"], [4])
    np.testing.assert_allclose(part.point["position"][2], [1.0, 2.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(part.corner["normal"][0], [0.0, 0.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(part.corner["uv"], [[0.0, 0.8], [1.0, 0.2], [1.0, 0.2], [0.0, 0.8]], atol=1e-6)

    mat_val = values["material/PreviewMat"]
    assert isinstance(mat_val, Data)
    assert mat_val.value["open_pbr"]["specular_roughness"] == pytest.approx(0.35)
    assert mat_val.value["open_pbr"]["base_metalness"] == pytest.approx(0.1)
    assert mat_val.value["draw"]["alpha_mode"] == "mask"
    img = values[mat_val.value["open_pbr"]["base_color"]["image"]]
    assert isinstance(img, Image)
    assert img.colorspace == "srgb"
    np.testing.assert_array_equal(img.pixels[0, 0], [180, 90, 45])


def test_usd_read_degenerate_face_with_uniform_normals_face_ids_and_varying_uvs(tmp_path: Path) -> None:
    usda = tmp_path / "degen.usda"
    stage = Usd.Stage.CreateNew(str(usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0), Gf.Vec3f(1, 1, 0)])
    # Face 0 is a degenerate 2-vertex line; face 1 is a valid triangle.
    mesh.CreateFaceVertexCountsAttr([2, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 0, 1, 2])
    mesh.CreateNormalsAttr([Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 0, 1)])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    pv_api = UsdGeom.PrimvarsAPI(mesh)
    pv_api.CreatePrimvar("kata:faceId", Sdf.ValueTypeNames.UInt64Array, UsdGeom.Tokens.uniform).Set([10, 20])
    pv_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying).Set(
        [Gf.Vec2f(0.0, 0.25), Gf.Vec2f(1.0, 0.25), Gf.Vec2f(0.0, 0.75), Gf.Vec2f(1.0, 0.75)]
    )
    stage.GetRootLayer().Save()

    values, report = kata.io.external.read(usda)
    assert any("degenerate face" in loss for loss in report["losses"])
    part = values["part/Mesh"]
    assert isinstance(part, Geometry)
    np.testing.assert_array_equal(part.face["size"], [3])
    np.testing.assert_array_equal(part.face["id"], [20])
    np.testing.assert_allclose(part.corner["normal"], np.tile([0.0, 0.0, 1.0], (3, 1)), atol=1e-5)
    np.testing.assert_allclose(part.corner["uv"], [[0.0, 0.75], [1.0, 0.75], [0.0, 0.25]], atol=1e-6)


def test_usd_read_rejects_negative_and_oob_topology(tmp_path: Path) -> None:
    usda = tmp_path / "bad_topo.usda"
    stage = Usd.Stage.CreateNew(str(usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    neg = UsdGeom.Mesh.Define(stage, "/NegCount")
    neg.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    neg.CreateFaceVertexCountsAttr([-1, 3])
    neg.CreateFaceVertexIndicesAttr([0, 1, 2])

    mismatch = UsdGeom.Mesh.Define(stage, "/MismatchSum")
    mismatch.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    mismatch.CreateFaceVertexCountsAttr([3])
    mismatch.CreateFaceVertexIndicesAttr([0, 1])

    oob = UsdGeom.Mesh.Define(stage, "/OobFace")
    oob.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    oob.CreateFaceVertexCountsAttr([3, 3, 3])
    oob.CreateFaceVertexIndicesAttr([0, 1, 2, -1, 0, 1, 0, 1, 99])
    stage.GetRootLayer().Save()

    values, report = kata.io.external.read(usda)
    assert "part/NegCount" not in values
    assert "part/MismatchSum" not in values
    assert any("negative faceVertexCounts" in loss for loss in report["losses"])
    assert any("faceVertexCounts sum" in loss for loss in report["losses"])
    assert any("out-of-range vertex indices" in loss for loss in report["losses"])
    part = values["part/OobFace"]
    assert isinstance(part, Geometry)
    np.testing.assert_array_equal(part.face["size"], [3])
    np.testing.assert_array_equal(part.corner["point"], [0, 1, 2])


def test_usd_read_skin_sanitizes_oob_unknown_override_and_unnormalized_weights(tmp_path: Path) -> None:
    usda = tmp_path / "skin_edges.usda"
    stage = Usd.Stage.CreateNew(str(usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdSkel.Root.Define(stage, "/Root")
    skel = UsdSkel.Skeleton.Define(stage, "/Root/Skel")
    skel.CreateJointsAttr(["pelvis", "pelvis/spine"])
    skel.CreateBindTransformsAttr([Gf.Matrix4d(1.0), Gf.Matrix4d(1.0)])
    skel.CreateRestTransformsAttr([Gf.Matrix4d(1.0), Gf.Matrix4d(1.0)])

    mesh = UsdGeom.Mesh.Define(stage, "/Root/Body")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
    binding.CreateSkeletonRel().SetTargets([skel.GetPath()])
    # Override includes an unknown joint token ("pelvis/missing") at local index 0, valid "pelvis/spine" at 1.
    binding.CreateJointsAttr(["pelvis/missing", "pelvis/spine"])
    binding.CreateJointIndicesPrimvar(constant=False, elementSize=2).Set([0, 1, 5, 1, 1, 1])
    binding.CreateJointWeightsPrimvar(constant=False, elementSize=2).Set([0.5, 0.25, 0.4, 0.2, 2.0, -0.5])
    assert root.GetPrim().IsValid()
    stage.GetRootLayer().Save()

    values, report = kata.io.external.read(usda)
    part = values["part/Body"]
    assert isinstance(part, Geometry)
    # Unknown override token & OOB local index zeroed (NOT bound to joint 0!), remaining valid joint 1 renormalized.
    np.testing.assert_array_equal(part.point["skin_joint"][:, 1], [1, 1, 0])
    np.testing.assert_allclose(part.point["skin_weight"].sum(axis=1), [1.0, 1.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(part.point["skin_weight"][0], [0.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(part.point["skin_weight"][1], [0.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(part.point["skin_weight"][2], [1.0, 0.0], atol=1e-5)
    assert any("negative skin weight" in loss for loss in report["losses"])
    assert any("unknown/OOB override joint" in loss for loss in report["losses"])
    assert any("renormalized skin weights" in loss for loss in report["losses"])


def test_usd_roundtrip_toon_list_texture_paths(tmp_path: Path) -> None:
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        corner={"uv": np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)},
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"materials": ("material/layered",)},
    )
    layer_img = Image(np.full((2, 2, 4), [30, 140, 210, 255], dtype=np.uint8), "srgb")
    values: dict[str, Value] = {
        "part/tri": tri,
        "material/layered": Data(
            {
                "open_pbr": {"base_color": [0.9, 0.8, 0.7]},
                "kata_toon": {"layers": [{"image": "image/layer0"}]},
                "draw": {},
            }
        ),
        "image/layer0": layer_img,
    }
    usdz_path = tmp_path / "toon_list.usdz"
    kata.export_usd(values, path=usdz_path)
    back, read_rep = kata.io.external.read(usdz_path)
    assert not read_rep["losses"], read_rep["losses"]
    mat = back["material/layered"]
    assert isinstance(mat, Data)
    slot = mat.value["kata_toon"]["layers"][0]["image"]
    restored = back[slot]
    assert isinstance(restored, Image)
    np.testing.assert_array_equal(restored.pixels, layer_img.pixels)


def test_usd_read_reports_material_morph_and_crease_losses(tmp_path: Path) -> None:
    usda = tmp_path / "losses.usda"
    stage = Usd.Stage.CreateNew(str(usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.CreateCreaseIndicesAttr([0, 1, 0, 99])
    mesh.CreateCreaseLengthsAttr([2, 2])
    mesh.CreateCreaseSharpnessesAttr([2.0, 3.0])

    # BlendShape with mismatched sparse length + another valid one with an inbetween.
    binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
    bs_bad = UsdSkel.BlendShape.Define(stage, "/Mesh/BadMorph")
    bs_bad.CreatePointIndicesAttr([0, 1])
    bs_bad.CreateOffsetsAttr([Gf.Vec3f(0, 0.1, 0)])
    bs_ib = UsdSkel.BlendShape.Define(stage, "/Mesh/InbetweenMorph")
    bs_ib.CreatePointIndicesAttr([0])
    bs_ib.CreateOffsetsAttr([Gf.Vec3f(0, 0.2, 0)])
    ib = bs_ib.CreateInbetween("half")
    ib.SetWeight(0.5)
    ib.SetOffsets([Gf.Vec3f(0, 0.1, 0)])
    binding.CreateBlendShapesAttr(["bad", "ib"])
    binding.CreateBlendShapeTargetsRel().SetTargets([bs_bad.GetPath(), bs_ib.GetPath()])

    # UsdPreviewSurface with unmapped occlusion/specularColor inputs.
    mat = UsdShade.Material.Define(stage, "/PreviewMat")
    shader = UsdShade.Shader.Define(stage, "/PreviewMat/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    shader.CreateInput("occlusion", Sdf.ValueTypeNames.Float).Set(0.5)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 1))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()

    values, report = kata.io.external.read(usda)
    losses = "\n".join(report["losses"])
    assert "crease edge(s) with out-of-range" in losses
    assert "skipped morph 'bad'" in losses
    assert "in-between blendshape" in losses
    assert "occlusion" in losses
    assert "specularColor" in losses
    part = values["part/Mesh"]
    assert isinstance(part, Geometry)
    np.testing.assert_array_equal(part.edge["point"], [[0, 1]])
    assert "morph/bad" not in part.point
    assert "morph/ib" in part.point


def test_usd_read_malformed_facevarying_after_degenerate_face_drop(tmp_path: Path) -> None:
    usda = tmp_path / "short_facevarying.usda"
    stage = Usd.Stage.CreateNew(str(usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    # First face is degenerate (2 vertices -> dropped); second face is a valid triangle.
    # Total raw corners = 5, corner_keep = [2, 3, 4].
    mesh.CreateFaceVertexCountsAttr([2, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 0, 1, 2])
    pv_api = UsdGeom.PrimvarsAPI(mesh)
    # Malformed short faceVarying primvar (only 2 entries instead of 5): must return None cleanly, not IndexError.
    uv_pv = pv_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    uv_pv.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0)])
    mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1), Gf.Vec3f(0, 0, 1)])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    stage.GetRootLayer().Save()

    values, report = kata.io.external.read(usda)
    part = values["part/Mesh"]
    assert isinstance(part, Geometry)
    assert len(part.face["size"]) == 1
    assert "uv" not in part.corner
    assert "normal" not in part.corner
    assert any("degenerate face(s)" in loss for loss in report["losses"])


def test_usd_read_malformed_toon_json_and_duplicate_kata_ids(tmp_path: Path) -> None:
    usda = tmp_path / "malformed_and_dup.usda"
    stage = Usd.Stage.CreateNew(str(usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 1, 0), Gf.Vec3f(0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    pv_api = UsdGeom.PrimvarsAPI(mesh)
    pv_api.CreatePrimvar("kata:pointId", Sdf.ValueTypeNames.UInt64Array, UsdGeom.Tokens.vertex).Set([7, 7, 8, 9])
    pv_api.CreatePrimvar("kata:faceId", Sdf.ValueTypeNames.UInt64Array, UsdGeom.Tokens.uniform).Set([42, 42])

    mat = UsdShade.Material.Define(stage, "/Mat")
    mat.GetPrim().CreateAttribute("kata:toon:data", Sdf.ValueTypeNames.String).Set("{not valid json")
    mat.GetPrim().CreateAttribute("kata:draw:stencil", Sdf.ValueTypeNames.String).Set("[bad")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()

    values, report = kata.io.external.read(usda)
    losses = "\n".join(report["losses"])
    assert "kata:toon:data" in losses
    assert "kata:draw:stencil" in losses
    assert "duplicate kata:pointId" in losses
    assert "duplicate kata:faceId" in losses

    part = values["part/Mesh"]
    assert isinstance(part, Geometry)
    assert len(np.unique(part.point["id"])) == len(part.point["id"])
    assert len(np.unique(part.face["id"])) == len(part.face["id"])


def test_export_usd_dispatch_records_explicit_mapping_drivers_and_spring_bones_losses() -> None:
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    _, report = kata.export(
        {"part/tri": tri},
        "usdz",
        mapping={"bones": {"hips": "Hips"}},
        drivers={"happy": {"mouth": 1.0}},
        spring_bones={"springs": []},
    )
    losses = "\n".join(report["losses"])
    assert "mapping" in losses
    assert "drivers" in losses
    assert "spring_bones" in losses


def test_export_and_read_usd_basis_curves_roundtrip_and_branching(tmp_path: Path) -> None:
    # Two chains plus a branch off point 1:
    # Chain A: 0 -> 1 -> 2, Branch A2: 1 -> 3, Chain B: 4 -> 5 -> 6.
    pts = np.array(
        [
            [0.0, 1.5, 0.0],
            [0.0, 1.4, 0.02],
            [0.0, 1.3, 0.05],
            [0.03, 1.32, 0.04],
            [0.1, 1.5, -0.05],
            [0.1, 1.4, -0.06],
            [0.1, 1.3, -0.08],
        ],
        dtype=np.float32,
    )
    edges = np.array([[0, 1], [1, 2], [1, 3], [4, 5], [5, 6]], dtype=np.uint32)
    point_ids = np.array([101, 102, 103, 104, 201, 202, 203], dtype=np.uint64)
    curve_width = np.array([0.02, 0.018, 0.008, 0.006, 0.022, 0.016, 0.005], dtype=np.float32)
    curve_thickness = np.array([0.004, 0.004, 0.002, 0.002, 0.005, 0.004, 0.002], dtype=np.float32)
    curve_twist = np.array([0.0, 0.1, 0.25, -0.15, 0.0, -0.1, -0.2], dtype=np.float32)
    raw_normals = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.1, 0.99],
            [0.0, 0.2, 0.98],
            [0.3, 0.1, 0.95],
            [0.0, 0.0, -1.0],
            [0.0, 0.1, -0.99],
            [0.0, 0.2, -0.98],
        ],
        dtype=np.float32,
    )
    curve_normal = (raw_normals / np.linalg.norm(raw_normals, axis=1, keepdims=True)).astype(np.float32)
    curve_structure = np.array([1, 1, 1, 1, 2, 2, 2], dtype=np.int32)
    curve_group = np.array([10, 10, 10, 11, 20, 20, 20], dtype=np.int32)
    curve_root_uv = np.array(
        [[0.2, 0.8], [0.2, 0.8], [0.2, 0.8], [0.2, 0.8], [0.7, 0.3], [0.7, 0.3], [0.7, 0.3]],
        dtype=np.float32,
    )
    reg_front = np.array([True, True, True, False, False], dtype=bool)
    reg_back = ~reg_front

    curves = Geometry(
        point={
            "id": point_ids,
            "position": pts,
            "curve_width": curve_width,
            "curve_thickness": curve_thickness,
            "curve_twist": curve_twist,
            "curve_normal": curve_normal,
            "curve_structure": curve_structure,
            "curve_group": curve_group,
            "curve_root_uv": curve_root_uv,
        },
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
        edge={"point": edges, "region/front": reg_front, "region/back": reg_back},
        whole={"materials": ("material/strand",)},
    )
    mat = Data({"open_pbr": {"base_color": [0.15, 0.1, 0.25]}, "kata_toon": {}, "draw": {}})
    values: dict[str, Value] = {"part/strands": curves, "material/strand": mat}

    for ext in ("usda", "usdz"):
        out_path = tmp_path / f"curves.{ext}"
        _, report = kata.export_usd(values, path=out_path)
        assert not report["losses"], f"unexpected losses on BasisCurves export: {report['losses']}"
        if ext == "usdz":
            _assert_usdz_compliant(out_path)

        stage = Usd.Stage.Open(str(out_path))
        prim = stage.GetPrimAtPath("/Character/Geometry/strands")
        assert prim.IsValid()
        assert prim.GetTypeName() == "BasisCurves"
        bc = UsdGeom.BasisCurves(prim)
        assert bc.GetTypeAttr().Get() == UsdGeom.Tokens.linear
        assert bc.GetWrapAttr().Get() == UsdGeom.Tokens.nonperiodic
        assert list(bc.GetCurveVertexCountsAttr().Get()) == [3, 2, 3]
        assert bc.GetWidthsInterpolation() == UsdGeom.Tokens.vertex

        reloaded, read_report = kata.io.external.read(out_path)
        assert not read_report["losses"], f"unexpected read losses: {read_report['losses']}"
        back = reloaded["part/strands"]
        assert isinstance(back, Geometry)
        assert len(back.face["size"]) == 0
        assert len(back.point["id"]) == len(point_ids)
        assert back.point["id"].tolist() == point_ids.tolist()
        np.testing.assert_allclose(back.point["position"], pts, atol=1e-5)
        np.testing.assert_allclose(back.point["curve_width"], curve_width, atol=1e-5)
        np.testing.assert_allclose(back.point["curve_thickness"], curve_thickness, atol=1e-5)
        np.testing.assert_allclose(back.point["curve_twist"], curve_twist, atol=1e-5)
        np.testing.assert_allclose(back.point["curve_normal"], curve_normal, atol=1e-5)
        np.testing.assert_array_equal(back.point["curve_structure"], curve_structure)
        np.testing.assert_array_equal(back.point["curve_group"], curve_group)
        np.testing.assert_allclose(back.point["curve_root_uv"], curve_root_uv, atol=1e-5)
        np.testing.assert_array_equal(back.edge["point"], edges)
        np.testing.assert_array_equal(back.edge["region/front"], reg_front)
        np.testing.assert_array_equal(back.edge["region/back"], reg_back)
        assert back.whole.get("materials") == ("material/strand",)


def test_usd_read_basis_curves_z_up_and_cm_scaling(tmp_path: Path) -> None:
    usda = tmp_path / "z_up_cm_curves.usda"
    stage = Usd.Stage.CreateNew(str(usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)

    bc = UsdGeom.BasisCurves.Define(stage, "/Curves")
    bc.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
    bc.CreateWrapAttr().Set(UsdGeom.Tokens.nonperiodic)
    bc.CreateCurveVertexCountsAttr().Set([2, 1])  # second curve is degenerate -> dropped
    bc.CreatePointsAttr().Set([Gf.Vec3f(0.0, 0.0, 100.0), Gf.Vec3f(0.0, 0.0, 200.0), Gf.Vec3f(5.0, 5.0, 5.0)])
    bc.CreateWidthsAttr().Set([2.0, 1.0, 1.0])
    bc.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    pv = UsdGeom.PrimvarsAPI(bc)
    pv.CreatePrimvar("curve_normal", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.vertex).Set(
        [Gf.Vec3f(0.0, 0.0, 1.0), Gf.Vec3f(0.0, 0.0, 1.0), Gf.Vec3f(0.0, 0.0, 1.0)]
    )
    stage.GetRootLayer().Save()

    values, report = kata.io.external.read(usda)
    assert any("degenerate curve" in loss for loss in report["losses"])
    back = values["part/Curves"]
    assert isinstance(back, Geometry)
    np.testing.assert_allclose(back.point["position"], [[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]], atol=1e-5)
    np.testing.assert_allclose(back.point["curve_width"], [0.02, 0.01], atol=1e-5)
    np.testing.assert_allclose(back.point["curve_normal"], [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-5)
    np.testing.assert_array_equal(back.edge["point"], [[0, 1]])


def test_usd_read_basis_curves_degenerate_with_skin(tmp_path: Path) -> None:
    # Non-branching BasisCurves with a dropped degenerate curve (count=1) + UsdSkel skinning.
    usda_skin = tmp_path / "curves_degen_skin.usda"
    stage = Usd.Stage.CreateNew(str(usda_skin))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdSkel.Root.Define(stage, "/Character")
    skel = UsdSkel.Skeleton.Define(stage, "/Character/Skeleton")
    skel.CreateJointsAttr().Set(["root", "root/tip"])
    skel.CreateBindTransformsAttr().Set([Gf.Matrix4d(1.0), Gf.Matrix4d(1.0)])
    skel.CreateRestTransformsAttr().Set([Gf.Matrix4d(1.0), Gf.Matrix4d(1.0)])

    bc = UsdGeom.BasisCurves.Define(stage, "/Character/Geometry/strands")
    bc.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
    bc.CreateWrapAttr().Set(UsdGeom.Tokens.nonperiodic)
    bc.CreateCurveVertexCountsAttr().Set([1, 3])
    bc.CreatePointsAttr().Set(
        [Gf.Vec3f(9.0, 9.0, 9.0), Gf.Vec3f(0.0, 1.0, 0.0), Gf.Vec3f(0.0, 0.9, 0.0), Gf.Vec3f(0.0, 0.8, 0.0)]
    )
    binding = UsdSkel.BindingAPI.Apply(bc.GetPrim())
    binding.CreateSkeletonRel().SetTargets([skel.GetPath()])
    binding.CreateJointIndicesPrimvar(constant=False, elementSize=2).Set([0, 1, 0, 1, 0, 1, 0, 1])
    binding.CreateJointWeightsPrimvar(constant=False, elementSize=2).Set([1.0, 0.0, 0.8, 0.2, 0.5, 0.5, 0.2, 0.8])
    stage.SetDefaultPrim(root.GetPrim())
    stage.GetRootLayer().Save()

    vals_skin, rep_skin = kata.io.external.read(usda_skin)
    assert any("degenerate curve" in loss for loss in rep_skin["losses"])
    back_skin = vals_skin["part/strands"]
    assert isinstance(back_skin, Geometry)
    assert len(back_skin.point["position"]) == 3
    assert len(back_skin.point["skin_joint"]) == 3
    np.testing.assert_allclose(back_skin.point["skin_weight"], [[0.8, 0.2], [0.5, 0.5], [0.2, 0.8]], atol=1e-5)


def test_usd_read_basis_curves_degenerate_with_branching_morphs(tmp_path: Path) -> None:
    # Branching BasisCurves with a dropped degenerate curve (count=1) + BlendShape morph.
    usda_morph = tmp_path / "curves_degen_branch_morph.usda"
    stage_m = Usd.Stage.CreateNew(str(usda_morph))
    UsdGeom.SetStageUpAxis(stage_m, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage_m, 1.0)
    root_m = UsdSkel.Root.Define(stage_m, "/Character")
    bc_m = UsdGeom.BasisCurves.Define(stage_m, "/Character/Geometry/branched")
    bc_m.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
    bc_m.CreateWrapAttr().Set(UsdGeom.Tokens.nonperiodic)
    bc_m.CreateCurveVertexCountsAttr().Set([1, 2, 2])
    bc_m.CreatePointsAttr().Set(
        [
            Gf.Vec3f(9.0, 9.0, 9.0),
            Gf.Vec3f(0.0, 1.0, 0.0),
            Gf.Vec3f(0.0, 0.9, 0.0),
            Gf.Vec3f(0.0, 1.0, 0.0),
            Gf.Vec3f(0.1, 0.9, 0.0),
        ]
    )
    pv_m = UsdGeom.PrimvarsAPI(bc_m)
    pv_m.CreatePrimvar("kata:pointId", Sdf.ValueTypeNames.UInt64Array, UsdGeom.Tokens.vertex).Set([99, 10, 11, 10, 12])
    bs = UsdSkel.BlendShape.Define(stage_m, "/Character/Geometry/branched/Smile")
    bs.CreatePointIndicesAttr().Set([0, 1, 2, 3, 4])
    bs.CreateOffsetsAttr().Set(
        [
            Gf.Vec3f(99.0, 0.0, 0.0),
            Gf.Vec3f(1.0, 0.0, 0.0),
            Gf.Vec3f(2.0, 0.0, 0.0),
            Gf.Vec3f(1.0, 0.0, 0.0),
            Gf.Vec3f(3.0, 0.0, 0.0),
        ]
    )
    bind_m = UsdSkel.BindingAPI.Apply(bc_m.GetPrim())
    bind_m.CreateBlendShapesAttr().Set(["Smile"])
    bind_m.CreateBlendShapeTargetsRel().SetTargets([bs.GetPath()])
    stage_m.SetDefaultPrim(root_m.GetPrim())
    stage_m.GetRootLayer().Save()

    vals_m, rep_m = kata.io.external.read(usda_morph)
    assert any("degenerate curve" in loss for loss in rep_m["losses"])
    back_m = vals_m["part/branched"]
    assert isinstance(back_m, Geometry)
    assert back_m.point["id"].tolist() == [10, 11, 12]
    np.testing.assert_allclose(back_m.point["morph/Smile"], [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])


def test_usd_export_include_non_deliver_warnings_and_edge_curve_attrs(tmp_path: Path) -> None:
    curves = Geometry(
        point={
            "id": np.array([10, 11, 12, 20, 21], dtype=np.uint64),
            "position": np.array(
                [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.5, 0.0]],
                dtype=np.float32,
            ),
            "curve_width": np.array([0.02, 0.015, 0.01, 0.02, 0.01], dtype=np.float32),
        },
        edge={
            "point": np.array([[0, 1], [1, 2], [3, 4]], dtype=np.uint32),
            "curve_group": np.array([1, 1, 2], dtype=np.int32),
            "curve_weight": np.array([0.25, 0.75, 0.5], dtype=np.float32),
            "custom_dropped": np.array([9, 8, 7], dtype=np.int32),
        },
        whole={"deliver": False},
    )

    # Default export skips deliver=False parts and warns explicitly (especially when exported stage is empty).
    _, rep_default = kata.export_usd({"part/guides": curves}, format="usda")
    assert rep_default["skipped"] == ["part/guides"]
    assert any("deliver" in w and "include_non_deliver=True" in w for w in rep_default["warnings"])
    assert any("no geometry" in w for w in rep_default["warnings"])

    # include_non_deliver=True exports the BasisCurves with edge["curve_*"] attributes and logs dropped columns.
    out_path = tmp_path / "guides.usda"
    _, rep_inc = kata.export_usd({"part/guides": curves}, path=out_path, include_non_deliver=True)
    assert rep_inc["skipped"] == []
    assert any("edge.custom_dropped omitted from USD" in loss for loss in rep_inc["losses"])
    assert not any("curve_group" in loss or "curve_weight" in loss for loss in rep_inc["losses"])

    stage = Usd.Stage.Open(str(out_path))
    prim = stage.GetPrimAtPath("/Character/Geometry/guides")
    assert prim.IsValid()
    assert prim.GetTypeName() == "BasisCurves"
    pv_api = UsdGeom.PrimvarsAPI(prim)
    # Constant-per-curve edge["curve_group"] also authors a uniform USD primvar for external DCCs.
    group_pv = pv_api.GetPrimvar("curve_group")
    assert group_pv
    assert group_pv.GetInterpolation() == UsdGeom.Tokens.uniform
    assert list(group_pv.Get()) == [1, 2]

    # Round-trip restores edge["curve_group"] and edge["curve_weight"] cleanly without duplicating onto point.
    reloaded, read_rep = kata.io.external.read(out_path)
    assert not read_rep["losses"], read_rep["losses"]
    back = reloaded["part/guides"]
    assert isinstance(back, Geometry)
    np.testing.assert_array_equal(back.edge["curve_group"], [1, 1, 2])
    np.testing.assert_allclose(back.edge["curve_weight"], [0.25, 0.75, 0.5], atol=1e-6)
    assert "curve_group" not in back.point

    # kata.export(..., "usda", include_non_deliver=True) forwards the option cleanly.
    _, rep_top = kata.export({"part/guides": curves}, "usda", include_non_deliver=True)
    assert rep_top["skipped"] == []


def test_usd_edge_seam_lossless_roundtrip_with_and_without_creases(tmp_path: Path) -> None:
    base = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
        [[0, 1, 2, 3], [1, 4, 5, 2]],
        4,
    )
    # Part A: seams only; Part B: seams + creases sharing one edge (1, 2).
    part_seam_only = base.replace(
        edge={
            "point": np.array([[1, 2], [0, 3]], dtype=np.uint32),
            "seam": np.array([True, False], dtype=bool),
        }
    )
    part_both = base.replace(
        edge={
            "point": np.array([[0, 1], [1, 2], [2, 5]], dtype=np.uint32),
            "crease": np.array([2.5, 1.5, 0.0], dtype=np.float32),
            "seam": np.array([False, True, True], dtype=bool),
        }
    )

    usda = tmp_path / "seams.usda"
    _, exp_rep = kata.export_usd({"part/a": part_seam_only, "part/b": part_both}, path=usda)
    assert not any("edge.seam" in loss for loss in exp_rep["losses"])

    reloaded, read_rep = kata.io.external.read(usda)
    assert not read_rep["losses"], read_rep["losses"]

    back_a = reloaded["part/a"]
    assert isinstance(back_a, Geometry)
    np.testing.assert_array_equal(back_a.edge["point"], [[1, 2]])
    np.testing.assert_array_equal(back_a.edge["seam"], [True])

    back_b = reloaded["part/b"]
    assert isinstance(back_b, Geometry)
    by_edge = {
        (min(int(u), int(v)), max(int(u), int(v))): (float(c), bool(s))
        for (u, v), c, s in zip(back_b.edge["point"], back_b.edge["crease"], back_b.edge["seam"], strict=True)
    }
    assert by_edge[(0, 1)][0] == pytest.approx(2.5)
    assert by_edge[(0, 1)][1] is False
    assert by_edge[(1, 2)][0] == pytest.approx(1.5)
    assert by_edge[(1, 2)][1] is True
    assert by_edge[(2, 5)][0] == pytest.approx(0.0)
    assert by_edge[(2, 5)][1] is True


def test_usd_curves_guide_attrs_and_deliver_flag_roundtrip(tmp_path: Path) -> None:
    # P2-1 & P2-5: BasisCurves round-trips curve_root_uv, guide_index, guide_weight, and whole["deliver"]=False.
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    root_uv = np.array([[0.25, 0.75], [0.25, 0.75], [0.25, 0.75]], dtype=np.float32)
    guide_index = np.array([3, 3, 3], dtype=np.int32)
    guide_weight = np.array([0.85, 0.85, 0.85], dtype=np.float32)
    curves = Geometry(
        point={
            "id": np.array([10, 11, 12], dtype=np.uint64),
            "position": pts,
            "curve_root_uv": root_uv,
            "guide_index": guide_index,
            "guide_weight": guide_weight,
        },
        edge={"point": np.array([[0, 1], [1, 2]], dtype=np.uint32)},
        whole={"deliver": False},
    )
    helper_mesh = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]).replace(whole={"deliver": False})
    usda = tmp_path / "guides_deliver.usda"
    _, exp_rep = kata.export_usd(
        {"part/guides": curves, "part/cage": helper_mesh},
        path=usda,
        include_non_deliver=True,
    )
    assert not exp_rep["losses"], exp_rep["losses"]

    reloaded, read_rep = kata.io.external.read(usda)
    assert not read_rep["losses"], read_rep["losses"]
    back_curves = reloaded["part/guides"]
    back_mesh = reloaded["part/cage"]
    assert isinstance(back_curves, Geometry)
    assert isinstance(back_mesh, Geometry)
    np.testing.assert_allclose(back_curves.point["curve_root_uv"], root_uv, atol=1e-6)
    np.testing.assert_array_equal(back_curves.point["guide_index"], guide_index)
    np.testing.assert_allclose(back_curves.point["guide_weight"], guide_weight, atol=1e-6)
    assert back_curves.whole.get("deliver") is False
    assert back_mesh.whole.get("deliver") is False


def _build_mtlx_mul_edge_stage(usda: Path, tex_a: Path, tex_b: Path) -> None:
    stage = Usd.Stage.CreateNew(str(usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    mat = UsdShade.Material.Define(stage, "/Materials/EdgeMat")
    shader = UsdShade.Shader.Define(stage, "/Materials/EdgeMat/OpenPBRSurface")
    shader.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
    mat.CreateSurfaceOutput("mtlx").ConnectToSource(shader.CreateOutput("out", Sdf.ValueTypeNames.Token))

    def img_out(name: str, id_str: str, path: Path, out_type: Sdf.ValueTypeName) -> UsdShade.Output:
        node = UsdShade.Shader.Define(stage, f"/Materials/EdgeMat/{name}")
        node.CreateIdAttr(id_str)
        node.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
        return node.CreateOutput("out", out_type)

    def mul_shader(name: str, id_str: str, out_type: Sdf.ValueTypeName) -> tuple[UsdShade.Shader, UsdShade.Output]:
        node = UsdShade.Shader.Define(stage, f"/Materials/EdgeMat/{name}")
        node.CreateIdAttr(id_str)
        return node, node.CreateOutput("out", out_type)

    # 1. Commutative float multiply: in1=0.5 (constant), in2=image (connected).
    mul_r, out_r = mul_shader("mul_r", "ND_multiply_float", Sdf.ValueTypeNames.Float)
    mul_r.CreateInput("in1", Sdf.ValueTypeNames.Float).Set(0.5)
    mul_r.CreateInput("in2", Sdf.ValueTypeNames.Float).ConnectToSource(
        img_out("img_r", "ND_image_float", tex_a, Sdf.ValueTypeNames.Float)
    )
    shader.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).ConnectToSource(out_r)

    # 2. ND_multiply_color3FA: broadcasts scalar 0.4 -> [0.4, 0.4, 0.4] for OpenPBR color3 validity.
    mul_bc, out_bc = mul_shader("mul_bc", "ND_multiply_color3FA", Sdf.ValueTypeNames.Color3f)
    mul_bc.CreateInput("in1", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        img_out("img_bc", "ND_image_color3", tex_a, Sdf.ValueTypeNames.Color3f)
    )
    mul_bc.CreateInput("in2", Sdf.ValueTypeNames.Float).Set(0.4)
    shader.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(out_bc)

    # 3. Identity multiply (factor=1.0) omits redundant "factor" key.
    mul_m, out_m = mul_shader("mul_m", "ND_multiply_float", Sdf.ValueTypeNames.Float)
    mul_m.CreateInput("in1", Sdf.ValueTypeNames.Float).ConnectToSource(
        img_out("img_m", "ND_image_float", tex_a, Sdf.ValueTypeNames.Float)
    )
    mul_m.CreateInput("in2", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("base_metalness", Sdf.ValueTypeNames.Float).ConnectToSource(out_m)

    # 4. Two-texture multiply is NOT silently dropped; reported as an unsupported MaterialX node loss.
    mul_em, out_em = mul_shader("mul_em", "ND_multiply_color3", Sdf.ValueTypeNames.Color3f)
    mul_em.CreateInput("in1", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        img_out("img_e1", "ND_image_color3", tex_a, Sdf.ValueTypeNames.Color3f)
    )
    mul_em.CreateInput("in2", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        img_out("img_e2", "ND_image_color3", tex_b, Sdf.ValueTypeNames.Color3f)
    )
    shader.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(out_em)

    # 5. Multiply on geometry_normal is rejected rather than attaching an invalid factor to normal inputs.
    mul_n, out_n = mul_shader("mul_n", "ND_multiply_vector3", Sdf.ValueTypeNames.Vector3f)
    mul_n.CreateInput("in1", Sdf.ValueTypeNames.Vector3f).ConnectToSource(
        img_out("img_n", "ND_image_vector3", tex_a, Sdf.ValueTypeNames.Vector3f)
    )
    mul_n.CreateInput("in2", Sdf.ValueTypeNames.Vector3f).Set(Gf.Vec3f(0.5, 0.5, 1.0))
    shader.CreateInput("geometry_normal", Sdf.ValueTypeNames.Vector3f).ConnectToSource(out_n)
    stage.GetRootLayer().Save()


def test_usd_read_mtlx_multiply_commutative_broadcast_two_texture_and_normal_guard(tmp_path: Path) -> None:
    tex_a = tmp_path / "a.png"
    tex_b = tmp_path / "b.png"
    kata.io.write_image(Image(np.full((2, 2, 4), [200, 128, 255, 255], dtype=np.uint8), "linear"), tex_a)
    kata.io.write_image(Image(np.full((2, 2, 4), [100, 100, 100, 255], dtype=np.uint8), "linear"), tex_b)
    usda = tmp_path / "mtlx_mul_edges.usda"
    _build_mtlx_mul_edge_stage(usda, tex_a, tex_b)

    values, report = kata.io.external.read(usda)
    mat_val = values["material/EdgeMat"]
    assert isinstance(mat_val, Data)
    open_pbr = mat_val.value["open_pbr"]

    assert open_pbr["specular_roughness"]["factor"] == pytest.approx(0.5)
    assert open_pbr["base_color"]["factor"] == pytest.approx([0.4, 0.4, 0.4])
    assert "factor" not in open_pbr["base_metalness"]
    assert "emission_color" not in open_pbr
    assert "geometry_normal" not in open_pbr
    assert materialx.validate_open_pbr(open_pbr) == []
    assert any("emission_color" in loss and "ND_multiply_color3" in loss for loss in report["losses"])
    assert any("geometry_normal" in loss and "ND_multiply_vector3" in loss for loss in report["losses"])


def test_usd_udim_row2_per_tile_v_flip_roundtrip(tmp_path: Path) -> None:
    # Four quads across UDIM 1001 ([0,1]^2), 1011 ([0,1]x[1,2]), 1012 ([1,2]x[1,2] full-tile boundary),
    # and 1021 ([0,1]x[2,3]). Per-tile V-flip keeps every USD st.y non-negative and round-trips exactly.
    pts = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [2, 0, 0],
            [3, 0, 0],
            [3, 1, 0],
            [2, 1, 0],
            [4, 0, 0],
            [5, 0, 0],
            [5, 1, 0],
            [4, 1, 0],
            [6, 0, 0],
            [7, 0, 0],
            [7, 1, 0],
            [6, 1, 0],
        ],
        dtype=np.float32,
    )
    uv = np.array(
        [
            [0.1, 0.2],
            [0.9, 0.2],
            [0.9, 0.8],
            [0.1, 0.8],
            [0.1, 1.2],
            [0.9, 1.2],
            [0.9, 1.8],
            [0.1, 1.8],
            [1.0, 1.0],
            [2.0, 1.0],
            [2.0, 2.0],
            [1.0, 2.0],
            [0.1, 2.25],
            [0.9, 2.25],
            [0.9, 2.75],
            [0.1, 2.75],
        ],
        dtype=np.float32,
    )
    quads = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
    geom = Geometry.polygons(pts, quads, 4).replace(corner={"uv": uv})
    usda_path = tmp_path / "udim_rows.usda"
    kata.export_usd({"part/udim": geom}, path=usda_path, format="usda")

    stage = Usd.Stage.Open(str(usda_path))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Character/Geometry/udim"))
    st = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get(), dtype=np.float32)
    assert float(st[:, 1].min()) >= 0.0
    expected_v = np.array(
        [
            0.8,
            0.8,
            0.2,
            0.2,
            1.8,
            1.8,
            1.2,
            1.2,
            2.0,
            2.0,
            1.0,
            1.0,
            2.75,
            2.75,
            2.25,
            2.25,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(st[:, 1], expected_v, atol=1e-6)

    reloaded, _ = kata.io.external.read(usda_path)
    back = reloaded["part/udim"]
    assert isinstance(back, Geometry)
    np.testing.assert_allclose(back.corner["uv"], uv, atol=1e-6)

    # Negative-V single-tile faces (e.g. [-0.8, -0.2] and [-1.0, 0.0]) and boundary-straddling faces
    # ([-0.2, 0.2]) also round-trip identically because flip_uv_v is an exact involution across all tiles.
    neg_uv = np.array(
        [
            [0.1, -0.8],
            [0.9, -0.8],
            [0.9, -0.2],
            [0.1, -0.2],
            [0.1, -1.0],
            [0.9, -1.0],
            [0.9, 0.0],
            [0.1, 0.0],
            [0.1, -0.2],
            [0.9, -0.2],
            [0.9, 0.2],
            [0.1, 0.2],
            [0.1, 1.3],
            [0.9, 1.3],
            [0.9, 1.7],
            [0.1, 1.7],
        ],
        dtype=np.float32,
    )
    neg_geom = Geometry.polygons(pts, quads, 4).replace(corner={"uv": neg_uv})
    neg_path = tmp_path / "neg_v_roundtrip.usda"
    kata.export_usd({"part/neg": neg_geom}, path=neg_path, format="usda")
    neg_back = kata.io.external.read(neg_path)[0]["part/neg"]
    assert isinstance(neg_back, Geometry)
    np.testing.assert_allclose(neg_back.corner["uv"], neg_uv, atol=1e-6)


def test_usd_basis_curves_extent_padded_by_half_max_width(tmp_path: Path) -> None:
    curves = Geometry(
        point={
            "id": np.array([0, 1, 2], dtype=np.uint64),
            "position": np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            "curve_width": np.array([0.04, 0.12, 0.02], dtype=np.float32),
        },
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
        edge={"point": np.array([[0, 1], [1, 2]], dtype=np.uint32)},
    )
    out = tmp_path / "wide_ribbon.usda"
    kata.export_usd({"part/hair_ribbon": curves}, path=out, format="usda")
    stage = Usd.Stage.Open(str(out))
    prim = UsdGeom.BasisCurves(stage.GetPrimAtPath("/Character/Geometry/hair_ribbon"))
    extent = np.asarray(prim.GetExtentAttr().Get(), dtype=np.float32)
    np.testing.assert_allclose(extent[0], [-0.06, -0.06, -0.06], atol=1e-6)
    np.testing.assert_allclose(extent[1], [0.06, 1.06, 0.06], atol=1e-6)


def test_usd_faces_outside_material_subsets_stay_unassigned_or_take_the_mesh_material(tmp_path: Path) -> None:
    points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
    geometry = Geometry.polygons(points, [0, 1, 2, 2, 1, 3]).replace(
        face={"material": np.array([1, 0], dtype=np.uint16)},
        whole={"materials": ("", "material/a")},
    )
    values: dict[str, Value] = {
        "part/sheet": geometry,
        "material/a": Data({"open_pbr": {"base_color": [1.0, 0.0, 0.0]}}),
        "material/b": Data({"open_pbr": {"base_color": [0.0, 0.0, 1.0]}}),
        "part/other": geometry.replace(
            face={"material": np.zeros(2, dtype=np.uint16)}, whole={"materials": ("material/b",)}
        ),
    }
    file = tmp_path / "partial.usda"
    kata.export_usd(values, path=file)

    def materials() -> list[str]:
        back, _ = kata.io.external.read(file)
        part = back["part/sheet"]
        assert isinstance(part, Geometry)
        return [part.whole["materials"][i] for i in part.face["material"]]

    assert materials() == ["material/a", ""]

    stage = Usd.Stage.Open(str(file))
    prims = list(stage.Traverse())
    (material_b,) = (prim for prim in prims if prim.IsA(UsdShade.Material) and prim.GetName() == "b")
    (sheet,) = (prim for prim in prims if prim.IsA(UsdGeom.Mesh) and "sheet" in str(prim.GetPath()))
    UsdShade.MaterialBindingAPI.Apply(sheet).Bind(UsdShade.Material(material_b))
    stage.Save()
    assert materials() == ["material/a", "material/b"]
