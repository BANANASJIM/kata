"""Golden E2E contract test chaining Kata's full authoring, export, external round-trip, and render lifecycle."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import deform, shading, shape, source, texture, volume
from kata.core.value import Data, Geometry, Image, Skeleton, Value

TOOLS = Path(__file__).parents[2] / "tools"


def _add(lib: kata.Library, name: str, value: Value, kind: str) -> kata.Asset:
    return lib.add(name, value, kind=kind, source="synthetic", author="tests", license="MIT")


JOINTS: dict[str, tuple[str, str | None, list[float]]] = {
    "pelvis": ("Hips", None, [0.0, 1.0, 0.0]),
    "spine": ("Spine", "pelvis", [0.0, 0.2, 0.0]),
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
    "chain_a": ("ChainA", "head", [0.0, -0.05, -0.1]),
    "chain_b": ("ChainB", "chain_a", [0.0, -0.1, 0.0]),
}
HUMANOID_BONES = {bone: joint for bone, (joint, _, _) in JOINTS.items() if not bone.startswith("chain_")}


def _gltf_json(glb_bytes: bytes) -> dict[str, Any]:
    assert glb_bytes[:4] == b"glTF"
    (length,) = struct.unpack_from("<I", glb_bytes, 12)
    root: dict[str, Any] = json.loads(glb_bytes[20 : 20 + length])
    return root


def _validate_vrm(file: Path) -> None:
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


def _humanoid_skeleton() -> Skeleton:
    names = tuple(joint for joint, _, _ in JOINTS.values())
    parents = np.array(
        [-1 if parent is None else list(JOINTS).index(parent) for _, parent, _ in JOINTS.values()],
        dtype=np.int32,
    )
    offsets = np.array([offset for _, _, offset in JOINTS.values()], dtype=np.float32)
    world = offsets.copy()
    for idx, parent in enumerate(parents):
        if parent >= 0:
            world[idx] += world[parent]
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


def _quad_sphere(
    *,
    center: tuple[float, float, float] = (0.0, 1.65, 0.0),
    radius: float = 0.09,
    divs: int = 2,
    skeleton: Skeleton,
) -> Geometry:
    """Closed manifold quad sphere with custom non-sequential IDs, UVs, skin weights, and a morph."""
    verts: list[tuple[float, float, float]] = []
    vert_map: dict[tuple[int, int, int], int] = {}
    quads: list[list[int]] = []

    def _add_vert(gx: int, gy: int, gz: int) -> int:
        key = (gx, gy, gz)
        if key not in vert_map:
            vec = np.array([gx / divs, gy / divs, gz / divs], dtype=np.float64)
            vec = vec / np.linalg.norm(vec) * radius + np.array(center, dtype=np.float64)
            vert_map[key] = len(verts)
            verts.append((float(vec[0]), float(vec[1]), float(vec[2])))
        return vert_map[key]

    face_axes = (
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
        ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
        ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    )
    coords = range(-divs, divs, 2)
    for normal, u_axis, v_axis in face_axes:
        for u0 in coords:
            for v0 in coords:
                ring = [(u0, v0), (u0 + 2, v0), (u0 + 2, v0 + 2), (u0, v0 + 2)]
                quads.append(
                    [
                        _add_vert(
                            normal[0] * divs + u_axis[0] * u + v_axis[0] * v,
                            normal[1] * divs + u_axis[1] * u + v_axis[1] * v,
                            normal[2] * divs + u_axis[2] * u + v_axis[2] * v,
                        )
                        for u, v in ring
                    ]
                )

    positions = np.asarray(verts, dtype=np.float32)
    n_pts = len(positions)
    n_faces = len(quads)
    head_idx = skeleton.names.index("Head")

    corner_uvs = np.tile(np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float32), (n_faces, 1))
    morph_blink = np.zeros((n_pts, 3), dtype=np.float32)
    morph_blink[:, 1] = -0.005

    geom = Geometry.polygons(
        positions,
        quads,
        4,
        point_ids=np.arange(1000, 1000 + n_pts, dtype=np.uint64),
        face_ids=np.arange(5000, 5000 + n_faces, dtype=np.uint64),
    )
    return geom.replace(
        point={
            "skin_joint": np.tile([head_idx, 0, 0, 0], (n_pts, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (n_pts, 1)).astype(np.float32),
            "morph/blink": morph_blink,
        },
        corner={"uv": corner_uvs},
        whole={"joints": list(skeleton.names)},
    )


def _obstacle_box(center: tuple[float, float, float], half: tuple[float, float, float]) -> Geometry:
    cx, cy, cz = center
    hx, hy, hz = half
    positions = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float32,
    )
    quads = [
        [4, 5, 6, 7],
        [1, 0, 3, 2],
        [0, 4, 7, 3],
        [5, 1, 2, 6],
        [3, 7, 6, 2],
        [0, 1, 5, 4],
    ]
    return Geometry.polygons(positions, quads, 4).replace(whole={"deliver": False})


def _translation(dx: float, dy: float = 0.0, dz: float = 0.0) -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, dx],
        [0.0, 1.0, 0.0, dy],
        [0.0, 0.0, 1.0, dz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _build_base_character(lib: kata.Library) -> tuple[kata.Character, Geometry]:
    skeleton = _humanoid_skeleton()
    base_mesh = _quad_sphere(skeleton=skeleton)
    obstacle = _obstacle_box(center=(0.0, 1.65, -0.105), half=(0.06, 0.06, 0.03))
    mapping = Data(
        {
            "bones": HUMANOID_BONES,
            "expressions": {"eye.blink": [{"part": "part/body", "morph": "blink", "weight": 1.0}]},
        }
    )
    spring_bones = Data(
        {
            "colliders": {
                "head_sphere": {"joint": "Head", "shape": {"kind": "sphere", "offset": [0.0, 0.0, 0.0], "radius": 0.08}}
            },
            "collider_groups": {"body": ["head_sphere"]},
            "springs": [
                {
                    "name": "hair",
                    "joints": [
                        {"joint": "ChainA", "hit_radius": 0.02, "stiffness": 1.0, "drag_force": 0.4},
                        {"joint": "ChainB", "hit_radius": 0.02, "stiffness": 1.0, "drag_force": 0.4},
                    ],
                    "collider_groups": ["body"],
                    "center": "Hips",
                }
            ],
        }
    )
    init_albedo = Image(np.full((8, 8, 3), [220, 175, 160], dtype=np.uint8), "srgb")

    c = (
        kata.Character(lib)
        .apply(source.load, "part/body", id="load_body", value=_add(lib, "body", base_mesh, "geometry"))
        .apply(
            source.load,
            "part/obstacle",
            id="load_obstacle",
            value=_add(lib, "obstacle", obstacle, "geometry"),
        )
        .apply(source.load, "skeleton", id="load_skel", value=_add(lib, "skeleton", skeleton, "skeleton"))
        .apply(source.load, "mapping", id="load_mapping", value=_add(lib, "mapping", mapping, "data"))
        .apply(
            source.load,
            "spring_bones",
            id="load_spring",
            value=_add(lib, "spring_bones", spring_bones, "data"),
        )
        .apply(
            source.load,
            "image/albedo",
            id="load_albedo",
            value=_add(lib, "albedo", init_albedo, "image"),
        )
        .apply(
            shading.material_set,
            "material/shell",
            id="mat_shell",
            open_pbr={"base_color": {"image": "image/albedo"}, "specular_roughness": 0.55},
            kata_toon={"shade_color": [0.55, 0.45, 0.5], "shading_toony": 0.8},
            draw={"double_sided": True},
        )
        .apply(shading.assign_material, "part/body", id="assign_mat", material="material/shell")
        .apply(shape.transform, "part/body", id="upstream_tweak", matrix=_translation(0.0))
        .apply(volume.enclosing_cage, "helper/cage", id="build_cage", geometry="part/body", outer_margin_m=0.015)
    )
    assert c.receipt.reports["build_cage"]["watertight"] is True
    c = c.apply(volume.tet_mesh, "helper/volume", id="build_tet", geometry="helper/cage")
    assert c.receipt.reports["build_tet"]["rest_quality"]["inverted"] == []
    c = c.apply(
        deform.cage_bind,
        "helper/bind",
        id="bind_cage",
        geometry="part/body",
        cage="helper/cage",
        volume="helper/volume",
    )
    assert c.receipt.reports["bind_cage"]["method"] == "tet"
    c = c.apply(
        deform.resolve_clearance,
        "part/body",
        id="clearance",
        obstacles="part/obstacle",
        clearance_m=0.003,
        falloff_m=0.02,
    )
    assert c.receipt.reports["clearance"]["penetrating_before"] > 0
    assert c.receipt.reports["clearance"]["penetrating_after"] == 0
    c = c.apply(shading.transfer_proxy_normals, "part/body", id="proxy_normals", smooth_iters=4, write_outline=True)
    assert c.receipt.reports["proxy_normals"]["wrote_outline"] is True
    return c, base_mesh


def _verify_exports_and_usd_readback(c: kata.Character, base_mesh: Geometry, tmp_path: Path) -> Geometry:
    delivered = {k: v for k, v in c.values.items() if not k.startswith("helper/")}
    usdz_path = tmp_path / "character.usdz"
    usd_bytes, _ = kata.export_usd(delivered, path=usdz_path)
    assert usdz_path.is_file()
    assert usd_bytes[:2] == b"PK"

    glb_bytes, _ = kata.export_glb(delivered)
    glb_root = _gltf_json(glb_bytes)
    assert "VRMC_springBone" in glb_root["extensionsUsed"]
    assert len(glb_root["extensions"]["VRMC_springBone"]["springs"]) == 1

    vrm_bytes, _ = kata.export_vrm(
        delivered,
        meta={"name": "GoldenE2E", "authors": ["tests"], "version": "1.0"},
        normals="recompute",
    )
    vrm_root = _gltf_json(vrm_bytes)
    assert {"VRMC_vrm", "VRMC_materials_mtoon", "VRMC_springBone"} <= set(vrm_root["extensionsUsed"])
    vrm_path = tmp_path / "character.vrm"
    vrm_path.write_bytes(vrm_bytes)
    _validate_vrm(vrm_path)

    read_back, _ = kata.io.external.read(usdz_path)
    usd_body = read_back["part/body"]
    assert isinstance(usd_body, Geometry)
    assert np.all(usd_body.face["size"] == 4)
    np.testing.assert_array_equal(usd_body.point["id"], base_mesh.point["id"])
    np.testing.assert_array_equal(usd_body.face["id"], base_mesh.face["id"])
    assert "shading_normal" in usd_body.corner
    assert "morph/blink" in usd_body.point
    assert isinstance(read_back["skeleton"], Skeleton)
    assert "material/shell" in read_back
    assert "image/albedo" in read_back
    return usd_body


def _apply_external_dcc_edits(
    c: kata.Character, lib: kata.Library, usd_body: Geometry, tmp_path: Path
) -> tuple[kata.Character, Geometry, np.ndarray, np.ndarray]:
    pre_dcc = c["part/body"]
    assert isinstance(pre_dcc, Geometry)
    sculpt_shift = np.zeros_like(usd_body.point["position"])
    sculpt_shift[0] = np.array([0.0, 0.012, 0.008], dtype=np.float32)
    edited_uv = np.clip(usd_body.corner["uv"] * np.float32(0.5) + np.float32(0.25), 0.0, 1.0)
    dcc_stripped = Geometry.polygons(
        usd_body.point["position"] + sculpt_shift,
        usd_body.corner["point"],
        usd_body.face["size"],
    ).replace(corner={"uv": edited_uv})

    grad_u16 = np.zeros((16, 16, 3), dtype=np.uint16)
    grad_u16[:, :, 0] = np.linspace(12000, 62000, 16, dtype=np.uint16)[None, :]
    grad_u16[:, :, 1] = 36000
    grad_u16[:, :, 2] = 44000
    tex_path = tmp_path / "albedo_16bit.png"
    kata.write_image(Image(grad_u16, "srgb"), tex_path)
    albedo_16 = kata.read_image(tex_path, colorspace="srgb")
    assert albedo_16.pixels.dtype == np.uint16
    np.testing.assert_array_equal(albedo_16.pixels, grad_u16)

    captured = shape.capture_offset(pre_dcc, dcc_stripped)
    assert captured["ids"].tolist() == [int(pre_dcc.point["id"][0])]

    updated = (
        c.apply(
            source.load,
            "helper/dcc_uv",
            id="load_dcc_uv",
            value=_add(lib, "dcc_uv_mesh", dcc_stripped, "geometry"),
        )
        .apply(texture.apply_uv, "part/body", id="apply_dcc_uv", uv_source="helper/dcc_uv")
        .apply(shape.offset, "part/body", id="apply_dcc_sculpt", **captured)
        .apply(
            source.load,
            "image/albedo",
            id="load_albedo_16",
            value=_add(lib, "albedo_16", albedo_16, "image"),
        )
        .apply(shading.transfer_proxy_normals, "part/body", id="re_proxy_normals", smooth_iters=4, write_outline=True)
    )
    edited_body = updated["part/body"]
    assert isinstance(edited_body, Geometry)
    np.testing.assert_allclose(edited_body.corner["uv"], edited_uv, atol=1e-6)
    np.testing.assert_allclose(
        edited_body.point["position"][0], pre_dcc.point["position"][0] + sculpt_shift[0], atol=1e-5
    )
    return updated, pre_dcc, edited_uv, sculpt_shift


@pytest.mark.gpu
@pytest.mark.external
def test_golden_e2e_lifecycle_usd_glb_vrm_roundtrip_recompute_and_render(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    base_char, base_mesh = _build_base_character(lib)
    usd_body = _verify_exports_and_usd_readback(base_char, base_mesh, tmp_path)
    edited_char, pre_dcc, edited_uv, sculpt_shift = _apply_external_dcc_edits(base_char, lib, usd_body, tmp_path)

    edited_body = edited_char["part/body"]
    assert isinstance(edited_body, Geometry)

    save_dir = tmp_path / "saved_char"
    kata.save(edited_char, save_dir, cache="reachable")
    reloaded = kata.open(save_dir, lib)
    reloaded_body = reloaded["part/body"]
    assert isinstance(reloaded_body, Geometry)
    np.testing.assert_array_equal(reloaded_body.point["position"], edited_body.point["position"])

    revised = reloaded.revise("upstream_tweak", matrix=_translation(0.03))
    assert {"upstream_tweak", "apply_dcc_uv", "apply_dcc_sculpt"} <= set(revised.receipt.recomputed)
    assert not ({"load_skel", "load_albedo_16"} & set(revised.receipt.recomputed))

    revised_body = revised["part/body"]
    assert isinstance(revised_body, Geometry)
    assert np.all(revised_body.face["size"] == 4)
    np.testing.assert_array_equal(revised_body.point["id"], base_mesh.point["id"])
    np.testing.assert_allclose(revised_body.corner["uv"], edited_uv, atol=1e-6)
    expected_v0 = pre_dcc.point["position"][0] + np.array([0.03, 0.0, 0.0], dtype=np.float32) + sculpt_shift[0]
    np.testing.assert_allclose(revised_body.point["position"][0], expected_v0, atol=2e-3)

    render_values = {k: v for k, v in revised.values.items() if not k.startswith("helper/") and k != "part/obstacle"}
    pic_hybrid = kata.render(render_values, [25, 10], look={"shader": "hybrid"}, size=(96, 96))
    pic_zebra = kata.render(render_values, pic_hybrid.camera, look={"shader": "zebra"}, size=(96, 96))
    assert not pic_hybrid.report.value["losses"]
    for pic in (pic_hybrid, pic_zebra):
        assert pic.png[:8] == b"\x89PNG\r\n\x1a\n"
        assert not pic.report.value["missing"]
    np.testing.assert_array_equal(pic_hybrid.images["id"].pixels, pic_zebra.images["id"].pixels)
    hit_mask = pic_zebra.images["id"].pixels[:, :, 0] >= 0
    assert int(hit_mask.sum()) > 200
    luma = pic_zebra.images["color"].pixels[hit_mask, :3].mean(axis=1)
    assert float(luma.std()) > 35.0
