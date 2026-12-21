"""End-to-end contract for attaching an independent quad head to a headless all-quad body."""

from __future__ import annotations

import json
import shutil
import struct
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, rig, shading, skin, source
from kata.core.value import Data, Geometry, Skeleton

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from kata.core.value import Value

_SIDES = 8
_BODY_ID_BASE = (1 << 63) + 10_000
_HEAD_ID_BASE = (1 << 63) + 50_000
_SEAM_RING_IDX = 4
_WELD_TOL_M = 1e-5

_BODY_RINGS: tuple[tuple[float, float, float], ...] = (
    (0.90, 0.130, 0.00),
    (1.08, 0.100, 0.20),
    (1.28, 0.130, 0.45),
    (1.38, 0.065, 0.60),
    (1.45, 0.055, 0.70),
    (1.55, 0.055, 0.85),
)
_HEAD_RINGS: tuple[tuple[float, float, float], ...] = (
    (1.45, 0.055, 0.70),
    (1.52, 0.075, 0.78),
    (1.59, 0.085, 0.86),
    (1.65, 0.070, 0.94),
)

_BODY_JOINTS = ("pelvis", "spine", "chest", "neck", "head", "breast.L", "breast.R")
_HEAD_JOINTS = ("neck", "head", "jaw", "eye.L", "eye.R")
_BODY_RING_WEIGHTS: dict[int, dict[str, float]] = {
    0: {"pelvis": 1.0},
    1: {"spine": 0.6, "pelvis": 0.4},
    2: {"chest": 1.0},
    3: {"neck": 0.8, "chest": 0.2},
    _SEAM_RING_IDX: {"neck": 0.75, "head": 0.25},
    5: {"head": 1.0},
}

_TORSO_CHAIN: list[tuple[str, list[float]]] = [
    ("pelvis", [0.0, 0.90, 0.0]),
    ("spine", [0.0, 1.08, 0.0]),
    ("chest", [0.0, 1.28, 0.0]),
    ("neck", [0.0, 1.40, 0.0]),
    ("head", [0.0, 1.50, 0.0]),
]
_CHEST_CHAINS: list[list[tuple[str, list[float]]]] = [
    [("upper_arm.L", [0.18, 1.35, 0.0]), ("forearm.L", [0.38, 1.18, 0.0]), ("hand.L", [0.58, 1.01, 0.0])],
    [("upper_arm.R", [-0.18, 1.35, 0.0]), ("forearm.R", [-0.38, 1.18, 0.0]), ("hand.R", [-0.58, 1.01, 0.0])],
    [("breast.L", [0.07, 1.25, 0.09])],
    [("breast.R", [-0.07, 1.25, 0.09])],
]
_LEG_CHAINS: list[list[tuple[str, list[float]]]] = [
    [("thigh.L", [0.09, 0.85, 0.0]), ("shin.L", [0.09, 0.45, 0.0]), ("foot.L", [0.09, 0.06, 0.0])],
    [("thigh.R", [-0.09, 0.85, 0.0]), ("shin.R", [-0.09, 0.45, 0.0]), ("foot.R", [-0.09, 0.06, 0.0])],
]
_HEAD_CHAINS: list[list[tuple[str, list[float]]]] = [
    [("jaw", [0.0, 1.49, 0.04])],
    [("eye.L", [0.035, 1.59, 0.075])],
    [("eye.R", [-0.035, 1.59, 0.075])],
]
_HUMANOID_BONES: dict[str, str] = {
    name: name
    for name in (
        "pelvis",
        "spine",
        "chest",
        "neck",
        "head",
        "jaw",
        "eye.L",
        "eye.R",
        "upper_arm.L",
        "forearm.L",
        "hand.L",
        "upper_arm.R",
        "forearm.R",
        "hand.R",
        "thigh.L",
        "shin.L",
        "foot.L",
        "thigh.R",
        "shin.R",
        "foot.R",
    )
}
_VRM_META: dict[str, Any] = {"name": "HeadlessAttachment", "authors": ["tests"]}


def _cap_uv(point: NDArray[np.float64], radius: float) -> list[float]:
    return [0.5 + 0.25 * float(point[0]) / radius, 0.5 + 0.25 * float(point[2]) / radius]


def _cap_quads(
    ring_pts: list[NDArray[np.float64]],
    ring_start: int,
    center_idx: int,
    *,
    top: bool,
) -> tuple[list[list[int]], list[list[float]]]:
    radius = float(np.linalg.norm(ring_pts[0][[0, 2]]))
    quads: list[list[int]] = []
    uvs: list[list[float]] = []
    for sector in range(0, _SIDES, 2):
        local = [sector, (sector + 1) % _SIDES, (sector + 2) % _SIDES]
        ordered = local if top else list(reversed(local))
        quads.append([center_idx, *(ring_start + idx for idx in ordered)])
        uvs.extend([[0.5, 0.5], *(_cap_uv(ring_pts[idx], radius) for idx in ordered)])
    return quads, uvs


def _quad_shell(
    rings: tuple[tuple[float, float, float], ...],
    *,
    bottom_cap_y: float | None,
    top_cap_y: float | None,
    id_base: int,
) -> tuple[Geometry, int | None]:
    angles = np.linspace(0.0, 2.0 * np.pi, _SIDES, endpoint=False, dtype=np.float64)
    cos_a = np.where(np.abs(np.cos(angles)) < 1e-12, 0.0, np.cos(angles))
    sin_a = np.where(np.abs(np.sin(angles)) < 1e-12, 0.0, np.sin(angles))

    positions: list[NDArray[np.float64]] = [
        np.array([radius * cos_a[k], y, -radius * sin_a[k]], dtype=np.float64)
        for y, radius, _ in rings
        for k in range(_SIDES)
    ]
    faces: list[list[int]] = []
    uvs: list[list[float]] = []
    for r in range(len(rings) - 1):
        v0, v1 = rings[r][2], rings[r + 1][2]
        for k in range(_SIDES):
            nxt = (k + 1) % _SIDES
            faces.append([r * _SIDES + k, r * _SIDES + nxt, (r + 1) * _SIDES + nxt, (r + 1) * _SIDES + k])
            u0, u1 = k / _SIDES, (k + 1) / _SIDES
            uvs.extend([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])

    bottom_idx: int | None = None
    if bottom_cap_y is not None:
        bottom_idx = len(positions)
        positions.append(np.array([0.0, bottom_cap_y, 0.0], dtype=np.float64))
        cap_faces, cap_uvs = _cap_quads(positions[:_SIDES], 0, bottom_idx, top=False)
        faces.extend(cap_faces)
        uvs.extend(cap_uvs)
    if top_cap_y is not None:
        top_idx = len(positions)
        top_start = (len(rings) - 1) * _SIDES
        positions.append(np.array([0.0, top_cap_y, 0.0], dtype=np.float64))
        cap_faces, cap_uvs = _cap_quads(positions[top_start : top_start + _SIDES], top_start, top_idx, top=True)
        faces.extend(cap_faces)
        uvs.extend(cap_uvs)

    pos_arr = np.asarray(positions, dtype=np.float32)
    point_ids = np.uint64(id_base) + np.arange(len(positions), dtype=np.uint64)
    face_ids = np.uint64(id_base + 1000) + np.arange(len(faces), dtype=np.uint64)
    geom = Geometry.polygons(pos_arr, faces, 4, point_ids=point_ids, face_ids=face_ids).replace(
        corner={"uv": np.asarray(uvs, dtype=np.float32)}
    )
    return geom, bottom_idx


def _pack_skin(
    palette: tuple[str, ...],
    rows: list[dict[str, float]],
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    index = {name: idx for idx, name in enumerate(palette)}
    width = max(len(row) for row in rows)
    joints = np.zeros((len(rows), width), dtype=np.uint16)
    weights = np.zeros((len(rows), width), dtype=np.float32)
    for v_idx, row in enumerate(rows):
        for col, (name, weight) in enumerate(row.items()):
            joints[v_idx, col] = index[name]
            weights[v_idx, col] = weight
    return joints, weights


def _body_row_weights(ring: int, sector: int) -> dict[str, float]:
    if ring == 2 and sector in (5, 7):
        return {"chest": 0.7, "breast.L" if sector == 7 else "breast.R": 0.3}
    return _BODY_RING_WEIGHTS[ring]


def _build_body_with_stub() -> tuple[Geometry, list[int], int]:
    geom, bottom_idx = _quad_shell(
        _BODY_RINGS,
        bottom_cap_y=_BODY_RINGS[0][0],
        top_cap_y=_BODY_RINGS[-1][0],
        id_base=_BODY_ID_BASE,
    )
    assert bottom_idx is not None
    rows = [_body_row_weights(r, k) for r in range(len(_BODY_RINGS)) for k in range(_SIDES)]
    rows.extend([{"pelvis": 1.0}, {"head": 1.0}])
    joints, weights = _pack_skin(_BODY_JOINTS, rows)
    neck_band = np.zeros(len(geom.face["size"]), dtype=bool)
    neck_band[3 * _SIDES : 4 * _SIDES] = True
    body_full = geom.replace(
        point={"skin_joint": joints, "skin_weight": weights},
        face={"region/neck_band": neck_band},
        whole={"joints": _BODY_JOINTS},
    )
    seam_start = _SEAM_RING_IDX * _SIDES
    seam_ids = [int(pid) for pid in body_full.point["id"][seam_start : seam_start + _SIDES]]
    keep_id = int(body_full.point["id"][bottom_idx])
    return body_full, seam_ids, keep_id


def _head_row_weights(ring: int, sector: int) -> dict[str, float]:
    if ring == 0:
        return {"neck": 0.75, "head": 0.25}
    if ring == 1:
        return {"head": 0.65, "jaw": 0.25, "neck": 0.10} if sector in (5, 6, 7) else {"head": 0.85, "neck": 0.15}
    if ring == 2 and sector in (5, 7):
        return {"head": 0.8, "eye.L" if sector == 7 else "eye.R": 0.2}
    return {"head": 1.0}


def _build_independent_head() -> Geometry:
    geom, _ = _quad_shell(_HEAD_RINGS, bottom_cap_y=None, top_cap_y=_HEAD_RINGS[-1][0], id_base=_HEAD_ID_BASE)
    rows = [_head_row_weights(r, k) for r in range(len(_HEAD_RINGS)) for k in range(_SIDES)]
    rows.append({"head": 1.0})
    joints, weights = _pack_skin(_HEAD_JOINTS, rows)
    neck_band = np.zeros(len(geom.face["size"]), dtype=bool)
    neck_band[:_SIDES] = True
    return geom.replace(
        point={"skin_joint": joints, "skin_weight": weights},
        face={"region/neck_band": neck_band},
        whole={"joints": _HEAD_JOINTS},
    )


def _build_attachment_character(tmp_path: Path) -> tuple[kata.Character, kata.Library, Geometry]:
    lib = kata.Library(tmp_path / "lib")
    body_full, seam_ids, keep_id = _build_body_with_stub()
    head = _build_independent_head()
    assert len(mesh.boundary_loops(body_full)) == 0
    assert len(mesh.boundary_loops(head)) == 1

    body_asset = lib.add("part/body_full", body_full, kind="geometry", source="test", author="test", license="MIT")
    head_asset = lib.add("part/head", head, kind="geometry", source="test", author="test", license="MIT")

    character = kata.Character(lib).apply_steps(
        [
            (source.load, "part/body_full", {"id": "load_body", "value": body_asset}),
            (source.load, "part/head", {"id": "load_head", "value": head_asset}),
            (rig.append_chains, "skeleton", {"id": "rig_torso", "chains": [_TORSO_CHAIN]}),
            (
                rig.append_chains,
                "skeleton",
                {"id": "rig_chest", "skeleton": "skeleton", "parent": "chest", "chains": _CHEST_CHAINS},
            ),
            (
                rig.append_chains,
                "skeleton",
                {"id": "rig_legs", "skeleton": "skeleton", "parent": "pelvis", "chains": _LEG_CHAINS},
            ),
            (
                rig.append_chains,
                "skeleton",
                {"id": "rig_head", "skeleton": "skeleton", "parent": "head", "chains": _HEAD_CHAINS},
            ),
            (
                mesh.extract_faces,
                "part/body",
                {"id": "trim_neck", "geometry": "part/body_full", "seam": seam_ids, "keep_point": keep_id},
            ),
            (shading.recompute_normals, "part/body", {"id": "body_normals", "weld": True}),
            (shading.recompute_normals, "part/head", {"id": "head_normals", "weld": True}),
            (
                mesh.combine,
                "part/character",
                {
                    "id": "combine_head",
                    "weld_tolerance_m": _WELD_TOL_M,
                    "order": ["body", "head"],
                    "body": kata.Live("part/body"),
                    "head": kata.Live("part/head"),
                },
            ),
            (skin.extend_joints, "part/character", {"id": "extend_joints", "skeleton": "skeleton"}),
            (
                skin.smooth_weights,
                "part/character",
                {
                    "id": "smooth_neck",
                    "skeleton": "skeleton",
                    "region": "neck_band",
                    "iterations": 3,
                    "relax": 0.5,
                    "limit": 4,
                },
            ),
            (shading.recompute_normals, "part/character", {"id": "recompute_normals", "weld": True}),
            (
                shading.material_set,
                "material/skin",
                {
                    "id": "mat_skin",
                    "open_pbr": {"base_color": [0.92, 0.80, 0.72], "specular_roughness": 0.55},
                    "kata_toon": {"shade_color": [0.75, 0.58, 0.52], "shading_toony": 0.85},
                },
            ),
            (shading.assign_material, "part/character", {"id": "assign_skin", "material": "material/skin"}),
        ]
    )
    return character, lib, body_full


def _seam_vertex_rows(geometry: Geometry) -> NDArray[np.intp]:
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    corners = np.asarray(geometry.corner["point"], dtype=np.intp)
    body_pts = np.unique(corners[np.repeat(geometry.face["region/body"], sizes)])
    head_pts = np.unique(corners[np.repeat(geometry.face["region/head"], sizes)])
    return np.intersect1d(body_pts, head_pts)


def _max_seam_normal_diff(geometry: Geometry) -> float:
    seam_rows = _seam_vertex_rows(geometry)
    corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
    normals = np.asarray(geometry.corner["normal"], dtype=np.float64)
    worst = 0.0
    for row in seam_rows:
        incident = normals[corner_pts == row]
        diffs = np.linalg.norm(incident[:, None, :] - incident[None, :, :], axis=2)
        worst = max(worst, float(diffs.max()))
    return worst


def _dense_weights(geometry: Geometry, n_joints: int) -> NDArray[np.float64]:
    dense = np.zeros((len(geometry.point["position"]), n_joints), dtype=np.float64)
    joints = geometry.point["skin_joint"]
    weights = geometry.point["skin_weight"]
    for col in range(joints.shape[1]):
        np.add.at(dense, (np.arange(len(dense)), joints[:, col]), weights[:, col])
    return dense


def _neck_transition_jump(geometry: Geometry, n_joints: int) -> float:
    dense = _dense_weights(geometry, n_joints)
    seam_set = set(_seam_vertex_rows(geometry).tolist())
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    corners = np.asarray(geometry.corner["point"], dtype=np.intp)
    band_mask = np.asarray(geometry.face["region/neck_band"], dtype=bool)
    offset = 0
    max_jump = 0.0
    for size, in_band in zip(sizes, band_mask, strict=True):
        size_i = int(size)
        face = corners[offset : offset + size_i]
        offset += size_i
        if not in_band:
            continue
        for idx in range(size_i):
            u, v = int(face[idx]), int(face[(idx + 1) % size_i])
            if (u in seam_set) != (v in seam_set):
                max_jump = max(max_jump, float(np.abs(dense[u] - dense[v]).max()))
    return max_jump


def _assert_outside_neck_band_locked(before: Geometry, after: Geometry) -> None:
    sizes = np.asarray(before.face["size"], dtype=np.int64)
    band_mask = np.asarray(before.face["region/neck_band"], dtype=bool)
    band_pts = np.unique(before.corner["point"][np.repeat(band_mask, sizes)])
    outside = np.ones(len(before.point["id"]), dtype=bool)
    outside[band_pts] = False
    width = before.point["skin_weight"].shape[1]
    np.testing.assert_array_equal(after.point["skin_joint"][outside, :width], before.point["skin_joint"][outside])
    np.testing.assert_array_equal(after.point["skin_weight"][outside, :width], before.point["skin_weight"][outside])
    if after.point["skin_weight"].shape[1] > width:
        np.testing.assert_array_equal(after.point["skin_weight"][outside, width:], 0.0)


def _glb_inverse_binds(blob: bytes) -> NDArray[np.float32]:
    assert blob[:4] == b"glTF"
    (size,) = struct.unpack_from("<I", blob, 12)
    doc = json.loads(blob[20 : 20 + size])
    accessor = doc["accessors"][doc["skins"][0]["inverseBindMatrices"]]
    view = doc["bufferViews"][accessor["bufferView"]]
    offset = 28 + size + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    count = int(accessor["count"])
    raw = np.frombuffer(blob, dtype="<f4", count=count * 16, offset=offset).reshape(count, 16)
    return np.asarray(raw, dtype=np.float32)


def _export_values(character: kata.Character) -> dict[str, Value]:
    return {
        "skeleton": character["skeleton"],
        "part/character": character["part/character"],
        "material/skin": character["material/skin"],
        "mapping": Data({"bones": _HUMANOID_BONES}),
    }


def _assert_geometry_bit_equal(actual: Geometry, expected: Geometry) -> None:
    assert actual.whole["joints"] == expected.whole["joints"]
    np.testing.assert_array_equal(actual.point["id"], expected.point["id"])
    np.testing.assert_array_equal(actual.face["id"], expected.face["id"])
    np.testing.assert_array_equal(actual.face["size"], expected.face["size"])
    np.testing.assert_array_equal(actual.point["position"], expected.point["position"])
    np.testing.assert_array_equal(actual.corner["point"], expected.corner["point"])
    np.testing.assert_array_equal(actual.corner["normal"], expected.corner["normal"])
    np.testing.assert_array_equal(actual.point["skin_joint"], expected.point["skin_joint"])
    np.testing.assert_array_equal(actual.point["skin_weight"], expected.point["skin_weight"])


def test_headless_attachment_seam_weights_and_normals(tmp_path: Path) -> None:
    character, _, body_full = _build_attachment_character(tmp_path)
    skeleton = character["skeleton"]
    assert isinstance(skeleton, Skeleton)
    assert len(skeleton.names) == 22
    assert {"breast.L", "breast.R", "jaw", "eye.L", "eye.R"} <= set(skeleton.names)

    headless = character["part/body"]
    assert isinstance(headless, Geometry)
    assert headless.face["size"].tolist() == [4] * 36
    assert len(mesh.boundary_loops(headless)) == 1
    assert set(headless.point["id"].tolist()) <= set(body_full.point["id"].tolist())
    assert bool(np.all(headless.point["id"] >= np.uint64(_BODY_ID_BASE)))
    assert character.receipt.reports["trim_neck"]["boundary_edges"] == _SIDES

    combined_raw = character.at("combine_head")["part/character"]
    assert isinstance(combined_raw, Geometry)
    combine_report = character.receipt.reports["combine_head"]
    assert combine_report["welded_points"] == _SIDES
    assert combine_report["unmatched_boundary"] == {"body": 0, "head": 0}
    assert combine_report["warnings"] == [
        f"welded vertices had {_SIDES} differing value(s) in point['skin_joint']",
    ]
    assert len(mesh.boundary_loops(combined_raw)) == 0
    assert combined_raw.face["size"].tolist() == [4] * 64
    assert len(set(combined_raw.point["id"].tolist())) == 66
    assert len(_seam_vertex_rows(combined_raw)) == _SIDES
    assert _max_seam_normal_diff(combined_raw) > 0.3

    extended = character.at("extend_joints")["part/character"]
    smoothed = character.at("smooth_neck")["part/character"]
    final = character["part/character"]
    assert isinstance(extended, Geometry)
    assert isinstance(smoothed, Geometry)
    assert isinstance(final, Geometry)
    assert extended.whole["joints"] == skeleton.names
    assert character.receipt.reports["smooth_neck"]["max_weight_delta"] > 0.0
    assert _neck_transition_jump(smoothed, len(skeleton.names)) < _neck_transition_jump(extended, len(skeleton.names))
    _assert_outside_neck_band_locked(extended, smoothed)
    np.testing.assert_allclose(final.point["skin_weight"].sum(axis=1), 1.0, atol=1e-6)
    assert int((final.point["skin_weight"] > 0.0).sum(axis=1).max()) <= 4
    assert _max_seam_normal_diff(final) < 1e-6
    np.testing.assert_allclose(np.linalg.norm(final.corner["normal"], axis=1), 1.0, atol=1e-6)


def test_headless_attachment_glb_export_and_cold_replay(tmp_path: Path) -> None:
    character, lib, _ = _build_attachment_character(tmp_path)
    skeleton = character["skeleton"]
    final = character["part/character"]
    assert isinstance(skeleton, Skeleton)
    assert isinstance(final, Geometry)

    glb, _ = kata.export_glb(_export_values(character))
    affine_row = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32).view(np.uint32), (len(skeleton.names), 1))
    np.testing.assert_array_equal(_glb_inverse_binds(glb).view(np.uint32)[:, [3, 7, 11, 15]], affine_row)
    glb_path = tmp_path / "attached.glb"
    glb_path.write_bytes(glb)
    back, _ = kata.io.external.read(glb_path)
    back_char = back["part/character"]
    back_skel = back["skeleton"]
    assert isinstance(back_char, Geometry)
    assert isinstance(back_skel, Skeleton)
    assert back_skel.names == skeleton.names

    saved = tmp_path / "saved_character"
    kata.save(character, saved, cache="reachable")
    warm = kata.open(saved, lib)
    assert warm.plan(warm.recipe) == []
    warm_char = warm["part/character"]
    assert isinstance(warm_char, Geometry)
    _assert_geometry_bit_equal(warm_char, final)

    shutil.rmtree(saved / "cache")
    cold = kata.open(saved, lib)
    assert cold.plan(cold.recipe) == [step.id for step in cold.steps]
    cold_char = cold["part/character"]
    cold_skel = cold["skeleton"]
    assert isinstance(cold_char, Geometry)
    assert isinstance(cold_skel, Skeleton)
    _assert_geometry_bit_equal(cold_char, final)
    np.testing.assert_array_equal(cold_skel.joint["inverse_bind"], skeleton.joint["inverse_bind"])


@pytest.mark.gpu
def test_headless_attachment_posed_seam_continuity_and_vrm_export(tmp_path: Path) -> None:
    character, _, _ = _build_attachment_character(tmp_path)
    rest_mesh = character["part/character"]
    skeleton = character["skeleton"]
    assert isinstance(rest_mesh, Geometry)
    assert isinstance(skeleton, Skeleton)

    posed_char = character.apply_steps(
        [
            (
                rig.pose_skeleton,
                "skeleton",
                {
                    "id": "pose_neck_head",
                    "turns": {
                        "neck": {"axis": [0.0, 1.0, 0.0], "degrees": 25.0},
                        "head": {"axis": [1.0, 0.0, 0.0], "degrees": -15.0},
                        "jaw": {"axis": [1.0, 0.0, 0.0], "degrees": 12.0},
                    },
                },
            ),
            (skin.pose_skin, "part/character", {"id": "pose_character", "skeleton": "skeleton"}),
        ]
    )
    posed = posed_char["part/character"]
    assert isinstance(posed, Geometry)
    assert len(mesh.boundary_loops(posed)) == 0
    assert posed.face["size"].tolist() == [4] * 64
    np.testing.assert_array_equal(posed.point["id"], rest_mesh.point["id"])
    np.testing.assert_array_equal(posed.corner["point"], rest_mesh.corner["point"])
    displacement = np.linalg.norm(posed.point["position"] - rest_mesh.point["position"], axis=1)
    assert float(displacement.max()) > 0.02
    assert _max_seam_normal_diff(posed) < 1e-5
    np.testing.assert_allclose(np.linalg.norm(posed.corner["normal"], axis=1), 1.0, atol=1e-5)

    vrm, vrm_report = kata.export_vrm(_export_values(character), meta=_VRM_META, normals="recompute")
    assert any(
        entry["kind"] == "converted"
        and entry["subject"] == "rest pose normals"
        and "recomputed smooth unit vertex normals" in entry["note"]
        for entry in vrm_report["manifest"]
    )
    affine_row = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32).view(np.uint32), (len(skeleton.names), 1))
    np.testing.assert_array_equal(_glb_inverse_binds(vrm).view(np.uint32)[:, [3, 7, 11, 15]], affine_row)

    vrm_path = tmp_path / "attached.vrm"
    vrm_path.write_bytes(vrm)
    back, _ = kata.io.external.read(vrm_path)
    g_vrm = back["part/character"]
    assert isinstance(g_vrm, Geometry)
    expected_normals = shading.recompute_normals(g_vrm, weld=True).corner["normal"]
    np.testing.assert_allclose(g_vrm.corner["normal"], expected_normals, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(g_vrm.corner["normal"], axis=1), 1.0, atol=1e-5)
    back_mapping = back["mapping"]
    assert isinstance(back_mapping, Data)
    assert back_mapping.value["bones"] == _HUMANOID_BONES


def test_headless_attachment_usd_preserves_lossless_quads(tmp_path: Path) -> None:
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdSkel  # noqa: PLC0415

    character, _, _ = _build_attachment_character(tmp_path)
    final = character["part/character"]
    skeleton = character["skeleton"]
    assert isinstance(final, Geometry)
    assert isinstance(skeleton, Skeleton)

    usd_path = tmp_path / "attached.usdz"
    _, report = kata.export_usd(_export_values(character), path=usd_path)
    assert report["skipped"] == []

    stage = Usd.Stage.Open(str(usd_path))
    mesh_prim = UsdGeom.Mesh(stage.GetPrimAtPath("/Character/Geometry/character"))
    assert list(mesh_prim.GetFaceVertexCountsAttr().Get()) == [4] * 64
    primvars = UsdGeom.PrimvarsAPI(mesh_prim)
    assert list(primvars.GetPrimvar("kata:pointId").Get()) == final.point["id"].tolist()
    assert list(primvars.GetPrimvar("kata:faceId").Get()) == final.face["id"].tolist()
    normals = np.asarray(mesh_prim.GetNormalsAttr().Get(), dtype=np.float32)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)

    regions = {
        subset.GetPrim().GetAttribute("kata:regionName").Get()
        for subset in UsdGeom.Subset.GetGeomSubsets(mesh_prim, familyName="kataRegion")
    }
    assert {"body", "head", "neck_band"} <= regions

    skel_prim = UsdSkel.Skeleton(stage.GetPrimAtPath("/Character/Skeleton"))
    assert UsdSkel.Topology(skel_prim.GetJointsAttr().Get()).Validate()[0]
    assert set(skel_prim.GetJointNamesAttr().Get()) == set(skeleton.names)
