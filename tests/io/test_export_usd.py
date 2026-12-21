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
    corner_sharp = np.array([0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0], dtype=np.float32)

    geo = Geometry.polygons(points, corners, sizes, point_ids=np.arange(100, 108), face_ids=[10, 20, 30]).replace(
        point={
            "rest": rest,
            "outline_normal": outline_n,
            "outline_width": outline_w,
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
