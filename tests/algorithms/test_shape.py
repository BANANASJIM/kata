"""Volume-preserving local mesh fairing (`shape.fair`) and recipe integration."""

from __future__ import annotations

import shutil
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import sculpt, shape, simulate, source
from kata.core import packing
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def _grid(side: int = 7, spacing: float = 0.1) -> kata.Geometry:
    pts = np.array(
        [[spacing * (i % side), spacing * (i // side), 0.0] for i in range(side * side)],
        dtype=np.float32,
    )
    tris: list[list[int]] = []
    for y in range(side - 1):
        for x in range(side - 1):
            a = y * side + x
            tris.extend([[a, a + 1, a + side + 1], [a, a + side + 1, a + side]])
    return kata.Geometry.polygons(
        pts,
        tris,
        3,
        point_ids=np.arange(10, 10 + side * side, dtype=np.uint64),
        face_ids=np.arange(100, 100 + len(tris), dtype=np.uint64),
    )


def _split_edge(
    u: int,
    v: int,
    verts: list[NDArray[np.float64]],
    midpoints: dict[tuple[int, int], int],
) -> int:
    key = (min(u, v), max(u, v))
    if key in midpoints:
        return midpoints[key]
    mid = verts[u] + verts[v]
    mid /= np.linalg.norm(mid)
    idx = len(verts)
    verts.append(mid)
    midpoints[key] = idx
    return idx


def _icosphere(subdivisions: int = 2) -> kata.Geometry:
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    verts: list[NDArray[np.float64]] = [
        v / np.linalg.norm(v)
        for v in (
            np.array(p, dtype=np.float64)
            for p in [
                [-1.0, phi, 0.0],
                [1.0, phi, 0.0],
                [-1.0, -phi, 0.0],
                [1.0, -phi, 0.0],
                [0.0, -1.0, phi],
                [0.0, 1.0, phi],
                [0.0, -1.0, -phi],
                [0.0, 1.0, -phi],
                [phi, 0.0, -1.0],
                [phi, 0.0, 1.0],
                [-phi, 0.0, -1.0],
                [-phi, 0.0, 1.0],
            ]
        )
    ]
    tris = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    for face in tris:
        a, b, c = verts[face[0]], verts[face[1]], verts[face[2]]
        if float(np.dot(a + b + c, np.cross(b - a, c - a))) < 0.0:
            face[1], face[2] = face[2], face[1]
    for _ in range(subdivisions):
        midpoints: dict[tuple[int, int], int] = {}
        next_tris: list[list[int]] = []
        for a_i, b_i, c_i in tris:
            ab = _split_edge(a_i, b_i, verts, midpoints)
            bc = _split_edge(b_i, c_i, verts, midpoints)
            ca = _split_edge(c_i, a_i, verts, midpoints)
            next_tris.extend([[a_i, ab, ca], [b_i, bc, ab], [c_i, ca, bc], [ab, bc, ca]])
        tris = next_tris
    pts = np.asarray(verts, dtype=np.float32)
    return kata.Geometry.polygons(
        pts,
        tris,
        3,
        point_ids=np.arange(1, 1 + len(pts), dtype=np.uint64),
        face_ids=np.arange(1, 1 + len(tris), dtype=np.uint64),
    )


def _seamed_grid() -> tuple[kata.Geometry, int, int]:
    side = 5
    base = _grid(side=side, spacing=0.1)
    pts = base.point["position"].tolist()
    base_tris = base.corner["point"].reshape(-1, 3).tolist()
    seam_dup: list[int] = []
    for y in range(side):
        orig = y * side + 2
        seam_dup.append(len(pts))
        pts.append(list(pts[orig]))
    tris: list[list[int]] = []
    for face in base_tris:
        if any(v % side > 2 for v in face):
            tris.append([seam_dup[v // side] if v % side == 2 else v for v in face])
        else:
            tris.append(face)
    arr = np.asarray(pts, dtype=np.float32)
    seam_orig = 2 * side + 2
    seam_copy = seam_dup[2]
    arr[seam_orig, 2] = 0.05
    arr[seam_copy, 2] = 0.05
    morph = np.tile(np.array([0.0, 0.0, 0.02], dtype=np.float32), (len(arr), 1))
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(tris) * 3, 1))
    geom = kata.Geometry.polygons(
        arr,
        tris,
        3,
        point_ids=np.arange(100, 100 + len(arr), dtype=np.uint64),
        face_ids=np.arange(200, 200 + len(tris), dtype=np.uint64),
    ).replace(point={"morph/lift": morph}, corner={"normal": normals})
    return geom, seam_orig, seam_copy


def test_fair_is_registered_in_catalog() -> None:
    catalog = kata.spec()
    assert "fair" in catalog["steps"]
    assert "fair" not in catalog["queries"]
    assert kata.spec("fair")["kind"] == "step"


def test_fair_with_ids_dict_weights_and_dense_weights() -> None:
    base = _grid(side=7, spacing=0.1)
    pos = base.point["position"].copy()
    center = 3 * 7 + 3
    other = 1 * 7 + 1
    pos[center, 2] = 0.05
    pos[other, 2] = 0.05
    bumped = base.replace(point={"position": pos})

    inner_rows = [y * 7 + x for y in range(2, 5) for x in range(2, 5)]
    inner_ids = [int(bumped.point["id"][r]) for r in inner_rows]

    out_ids, rep_ids = shape.fair(bumped, radius_m=0.25, ids=inner_ids, preserve_volume=0.0)
    assert rep_ids["active"] == 9
    assert rep_ids["moved"] > 0
    assert rep_ids["missing"] == []
    assert rep_ids["folds"]["inverted"] == 0
    assert 0.0 < out_ids.point["position"][center, 2] < 0.03
    assert out_ids.point["position"][other, 2] == pytest.approx(0.05)

    dense = np.zeros(len(bumped.point["id"]), dtype=np.float32)
    dense[inner_rows] = 1.0
    out_dense, rep_dense = shape.fair(bumped, radius_m=0.25, weights=dense, preserve_volume=0.0)
    np.testing.assert_array_equal(out_dense.point["position"], out_ids.point["position"])
    assert rep_dense["moved"] == rep_ids["moved"]

    sel = sculpt.soft_select(bumped, at=pos[center], extent=0.25)
    out_sel, rep_sel = shape.fair(bumped, radius_m=0.25, weights=sel, preserve_volume=0.6)
    assert 0.0 < out_sel.point["position"][center, 2] < 0.04
    assert out_sel.point["position"][other, 2] == pytest.approx(0.05)
    assert rep_sel["missing"] == []

    frozen_w = MappingProxyType({"ids": inner_ids, "weights": [1.0] * len(inner_ids)})
    out_frozen, _ = shape.fair(bumped, radius_m=0.25, weights=frozen_w, preserve_volume=0.0)
    np.testing.assert_array_equal(out_frozen.point["position"], out_ids.point["position"])


def test_fair_preserve_volume_vs_shrinkage_on_closed_sphere() -> None:
    sphere = _icosphere(subdivisions=2)
    _, rep_shrink = shape.fair(sphere, radius_m=0.25, preserve_volume=0.0, iterations=2)
    _, rep_keep = shape.fair(sphere, radius_m=0.25, preserve_volume=1.0, iterations=2)

    assert rep_shrink["volume_delta_rel"] is not None
    assert rep_keep["volume_delta_rel"] is not None
    assert rep_shrink["volume_delta_m3"] < 0.0
    assert rep_shrink["volume_delta_rel"] < -0.1
    assert abs(rep_keep["volume_delta_rel"]) < abs(rep_shrink["volume_delta_rel"]) * 0.25

    spiked_pos = sphere.point["position"].copy()
    spiked_pos[0] = spiked_pos[0] * 1.15
    spiked = sphere.replace(point={"position": spiked_pos})
    out_spiked, _ = shape.fair(spiked, radius_m=0.25, preserve_volume=1.0, iterations=2)
    assert float(np.linalg.norm(out_spiked.point["position"][0])) < 1.08


def test_fair_boundary_fixed_vs_free() -> None:
    base = _grid(side=5, spacing=0.1)
    pos = base.point["position"].copy()
    border_mid = 2
    pos[border_mid, 2] = 0.05
    bumped = base.replace(point={"position": pos})

    fixed_out, fixed_rep = shape.fair(bumped, radius_m=0.2, preserve_volume=0.0, boundary="fixed")
    assert fixed_rep["volume_delta_rel"] is None
    assert fixed_out.point["position"][border_mid, 2] == pytest.approx(0.05)

    free_out, _ = shape.fair(bumped, radius_m=0.2, preserve_volume=0.0, boundary="free")
    assert free_out.point["position"][border_mid, 2] < 0.045


def test_fair_preserves_uv_seams_morphs_normals_and_soft_rest() -> None:
    seamed, seam_orig, seam_copy = _seamed_grid()
    soft = simulate.soften(seamed, material={"kind": "membrane", "tension_n_m": 10.0, "area_n_m": 20.0})

    out, rep = shape.fair(soft, radius_m=0.2, preserve_volume=0.6)
    assert rep["moved"] > 0
    np.testing.assert_array_equal(out.point["position"][seam_orig], out.point["position"][seam_copy])
    assert out.point["position"][seam_orig, 2] < 0.04
    np.testing.assert_array_equal(out.point["id"], soft.point["id"])
    assert "morph/lift" in out.point
    assert "normal" in out.corner
    np.testing.assert_allclose(np.linalg.norm(out.corner["normal"], axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(out.point["rest"], out.point["position"])

    # Posed soft body updates rest back in rest coordinates.
    rot_z = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    posed = shape.transform(soft, matrix=rot_z)
    _, posed_rep = shape.fair(posed, radius_m=0.2, preserve_volume=0.6)
    assert posed_rep["rest_turned_from_pose"] is True

    # Pinning one side of a UV seam pins both copies via min canonical weight.
    w = np.ones(len(seamed.point["id"]), dtype=np.float32)
    w[seam_copy] = 0.0
    pinned_out, _ = shape.fair(seamed, radius_m=0.2, weights=w, preserve_volume=0.6)
    np.testing.assert_array_equal(pinned_out.point["position"][seam_orig], seamed.point["position"][seam_orig])
    np.testing.assert_array_equal(pinned_out.point["position"][seam_copy], seamed.point["position"][seam_copy])


def test_fair_missing_ids_warning_and_noop_cases() -> None:
    base = _grid(side=5, spacing=0.1)
    pos = base.point["position"].copy()
    pos[12, 2] = 0.05
    bumped = base.replace(point={"position": pos})
    center_id = int(bumped.point["id"][12])

    out_miss, rep_miss = shape.fair(bumped, radius_m=0.2, ids=[center_id, 99999])
    assert rep_miss["missing"] == [99999]
    assert rep_miss["moved"] == 1
    assert any("no longer exist" in w for w in rep_miss["warnings"])
    assert out_miss.point["position"][12, 2] < 0.05

    out_w_miss, rep_w_miss = shape.fair(
        bumped,
        radius_m=0.2,
        weights={"ids": [center_id, 88888], "weights": [1.0, 1.0]},
    )
    assert rep_w_miss["missing"] == [88888]
    assert any("no longer exist" in w for w in rep_w_miss["warnings"])
    assert out_w_miss.point["position"][12, 2] < 0.05

    zero_r, rep_zero_r = shape.fair(bumped, radius_m=0.0, ids=[center_id])
    assert zero_r is bumped
    assert rep_zero_r["moved"] == 0

    zero_it, rep_zero_it = shape.fair(bumped, radius_m=0.2, ids=[center_id], iterations=0)
    assert zero_it is bumped
    assert rep_zero_it["moved"] == 0

    empty_out, rep_empty = shape.fair(bumped, radius_m=0.2, ids=[99999])
    assert empty_out is bumped
    assert rep_empty["moved"] == 0
    assert rep_empty["missing"] == [99999]
    assert any("no free vertices" in w for w in rep_empty["warnings"])


def test_fair_invalid_arguments_raise(tmp_path: Path) -> None:
    grid = _grid(side=3, spacing=0.1)
    with pytest.raises(ValueError, match="not both"):
        shape.fair(grid, radius_m=0.1, ids=[10], weights=[1.0] * 9)
    with pytest.raises(ValueError, match="radius_m"):
        shape.fair(grid, radius_m=-0.1)
    with pytest.raises(ValueError, match="radius_m"):
        shape.fair(grid, radius_m=float("nan"))
    with pytest.raises(ValueError, match="radius_m"):
        shape.fair(grid, radius_m=True)
    with pytest.raises(ValueError, match="preserve_volume"):
        shape.fair(grid, radius_m=0.1, preserve_volume=1.5)
    with pytest.raises(ValueError, match="iterations"):
        shape.fair(grid, radius_m=0.1, iterations=-1)
    with pytest.raises(ValueError, match="iterations"):
        shape.fair(grid, radius_m=0.1, iterations=True)
    with pytest.raises(ValueError, match="boundary"):
        shape.fair(grid, radius_m=0.1, boundary="clamp")
    with pytest.raises(ValueError, match="transport"):
        shape.fair(grid, radius_m=0.1, transport="invalid")
    with pytest.raises(ValueError, match="weights"):
        shape.fair(grid, radius_m=0.1, weights=[1.5] + [0.0] * 8)
    with pytest.raises(ValueError, match="weights"):
        shape.fair(grid, radius_m=0.1, weights={"ids": [10], "weights": [-0.1]})
    with pytest.raises(ValueError, match="shape"):
        shape.fair(grid, radius_m=0.1, weights=[1.0, 0.5])
    with pytest.raises(ValueError, match="'ids' and 'weights'"):
        shape.fair(grid, radius_m=0.1, weights={"ids": [10]})
    with pytest.raises(ValueError, match="length"):
        shape.fair(grid, radius_m=0.1, weights={"ids": [10, 11], "weights": [1.0]})
    with pytest.raises(ValueError, match="non-negative integers"):
        shape.fair(grid, radius_m=0.1, ids=[-1])

    # Recipe-level Refused (wrong slot type) and Failed (invalid parameter inside Character.apply).
    lib = kata.Library(tmp_path / "lib")
    data_asset = lib.add("meta", kata.Data({"k": 1}), kind="data", **toy.ABOUT)
    geom_asset = lib.add("grid", grid, kind="geometry", **toy.ABOUT)
    c_data = kata.Character(lib).apply(source.load, "meta", id="load_data", value=data_asset)
    with pytest.raises(kata.Refused, match="Geometry"):
        c_data.apply(shape.fair, "meta", id="bad_type", radius_m=0.1)
    c_geom = kata.Character(lib).apply(source.load, "grid", id="load_grid", value=geom_asset)
    with pytest.raises(kata.Failed, match="radius_m") as exc_info:
        c_geom.apply(shape.fair, "grid", id="bad_param", radius_m=-0.2)
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_fair_character_apply_revise_and_receipt(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    base = _grid(side=7, spacing=0.1)
    pos = base.point["position"].copy()
    center = 3 * 7 + 3
    pos[center, 2] = 0.05
    bumped = base.replace(point={"position": pos})
    asset = lib.add("patch", bumped, kind="geometry", **toy.ABOUT)
    inner_ids = [int(bumped.point["id"][y * 7 + x]) for y in range(2, 5) for x in range(2, 5)]

    c1 = (
        kata.Character(lib)
        .apply(source.load, "patch", id="load", value=asset)
        .apply(shape.fair, "patch", id="smooth", radius_m=0.15, ids=inner_ids, preserve_volume=0.6)
    )
    assert c1.receipt.recomputed == ("smooth",)
    rep1 = c1.receipt.reports["smooth"]
    assert rep1["active"] == 9
    assert rep1["moved"] > 0
    assert rep1["solver_iters"] > 0
    mesh1 = c1["patch"]
    assert isinstance(mesh1, kata.Geometry)
    z1 = float(mesh1.point["position"][center, 2])
    assert 0.0 < z1 < 0.05

    c2 = c1.revise("smooth", radius_m=0.35, iterations=2)
    assert c2.receipt.recomputed == ("smooth",)
    mesh2 = c2["patch"]
    assert isinstance(mesh2, kata.Geometry)
    z2 = float(mesh2.point["position"][center, 2])
    assert 0.0 < z2 < z1

    c0 = c2.revise("smooth", radius_m=0.0)
    mesh0 = c0["patch"]
    assert isinstance(mesh0, kata.Geometry)
    np.testing.assert_array_equal(mesh0.point["position"], bumped.point["position"])

    saved = tmp_path / "saved"
    kata.save(c2, saved)
    reopened = kata.open(saved, lib)["patch"]
    assert isinstance(reopened, kata.Geometry)
    np.testing.assert_array_equal(reopened.point["position"], mesh2.point["position"])
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)["patch"]
    assert isinstance(rebuilt, kata.Geometry)
    np.testing.assert_allclose(rebuilt.point["position"], mesh2.point["position"], atol=1e-6)


def _quad_grid(side: int = 5, spacing: float = 0.1) -> kata.Geometry:
    pts = np.array(
        [[spacing * (i % side), spacing * (i // side), 0.0] for i in range(side * side)],
        dtype=np.float32,
    )
    quads = [
        [y * side + x, y * side + x + 1, (y + 1) * side + x + 1, (y + 1) * side + x]
        for y in range(side - 1)
        for x in range(side - 1)
    ]
    return kata.Geometry.polygons(
        pts,
        quads,
        4,
        point_ids=np.arange(10, 10 + side * side, dtype=np.uint64),
        face_ids=np.arange(100, 100 + len(quads), dtype=np.uint64),
    )


def test_fair_uniform_quad_uses_four_neighbors_and_respects_weights() -> None:
    base_q = _quad_grid(side=5, spacing=0.1)
    base_t = _grid(side=5, spacing=0.1)
    pos = base_q.point["position"].copy()
    center = 2 * 5 + 2
    diag = 5 + 1
    pos[center, 2] = 0.08
    pos[diag, 2] = 0.04
    quads = base_q.replace(point={"position": pos})
    tris = base_t.replace(point={"position": pos})

    out_q, rep_q = shape.fair(quads, mode="uniform", relax=0.5, iterations=1, preserve_volume=0.0)
    assert out_q.point["position"][center, 2] == pytest.approx(0.04, abs=1e-6)
    assert rep_q["solver_iters"] == 1
    assert rep_q["solver_residual"] == 0.0
    assert out_q.point["position"][0, 2] == pytest.approx(0.0)

    # Pre-triangulated grid includes the diagonal edge (6, 12), shifting the 1-ring mean above 0.
    out_t, _ = shape.fair(tris, mode="uniform", relax=0.5, iterations=1, preserve_volume=0.0)
    expected_tri_z = 0.08 + 0.5 * (0.04 / 6.0 - 0.08)
    assert out_t.point["position"][center, 2] == pytest.approx(expected_tri_z, abs=1e-6)
    assert out_t.point["position"][center, 2] > out_q.point["position"][center, 2] + 0.002

    # Weight masking protects a zero-weight apex and scales a partial weight.
    weights = np.zeros(len(quads.point["id"]), dtype=np.float32)
    pinned, rep_pin = shape.fair(quads, mode="uniform", relax=0.5, weights=weights, preserve_volume=0.0)
    assert pinned is quads
    assert rep_pin["moved"] == 0

    weights[center] = 0.25
    partial, rep_part = shape.fair(quads, mode="uniform", relax=0.5, weights=weights, preserve_volume=0.0)
    assert rep_part["active"] == 1
    assert rep_part["moved"] == 1
    assert partial.point["position"][center, 2] == pytest.approx(0.07, abs=1e-6)
    assert partial.point["position"][diag, 2] == pytest.approx(0.04, abs=1e-6)


def test_fair_uniform_boundary_and_volume_preservation() -> None:
    base = _quad_grid(side=5, spacing=0.1)
    pos = base.point["position"].copy()
    border_mid = 2
    pos[border_mid, 2] = 0.05
    bumped = base.replace(point={"position": pos})

    fixed_out, fixed_rep = shape.fair(
        bumped, mode="uniform", relax=0.5, iterations=1, preserve_volume=0.0, boundary="fixed"
    )
    assert fixed_rep["volume_delta_rel"] is None
    assert fixed_out.point["position"][border_mid, 2] == pytest.approx(0.05)

    free_out, _ = shape.fair(bumped, mode="uniform", relax=0.5, iterations=1, preserve_volume=0.0, boundary="free")
    assert free_out.point["position"][border_mid, 2] == pytest.approx(0.025, abs=1e-6)
    assert free_out.point["position"][border_mid, 1] == pytest.approx(0.05 / 3.0, abs=1e-6)

    sphere = _icosphere(subdivisions=2)
    _, rep_shrink = shape.fair(sphere, mode="uniform", relax=0.5, preserve_volume=0.0, iterations=2)
    _, rep_keep = shape.fair(sphere, mode="uniform", relax=0.5, preserve_volume=1.0, iterations=2)
    assert rep_shrink["volume_delta_rel"] is not None
    assert rep_keep["volume_delta_rel"] is not None
    assert rep_shrink["volume_delta_rel"] < -0.1
    assert abs(rep_keep["volume_delta_rel"]) < abs(rep_shrink["volume_delta_rel"]) * 0.25


def test_fair_uniform_high_relax_stays_stable() -> None:
    base = _quad_grid(side=5, spacing=0.1)
    pos = base.point["position"].copy()
    for y in range(1, 4):
        for x in range(1, 4):
            pos[y * 5 + x, 2] = 0.05 if (x + y) % 2 == 0 else -0.05
    checker = base.replace(point={"position": pos})

    sphere = _icosphere(subdivisions=2)
    spiked_pos = sphere.point["position"].copy()
    spiked_pos[0] = spiked_pos[0] * 1.15
    spiked = sphere.replace(point={"position": spiked_pos})

    for preserve_volume in (0.6, 1.0):
        grid_out, _ = shape.fair(checker, mode="uniform", relax=1.0, preserve_volume=preserve_volume, iterations=10)
        assert np.isfinite(grid_out.point["position"]).all()
        assert float(np.max(np.abs(grid_out.point["position"][:, 2]))) < 0.05

        sphere_out, _ = shape.fair(spiked, mode="uniform", relax=1.0, preserve_volume=preserve_volume, iterations=10)
        assert np.isfinite(sphere_out.point["position"]).all()
        assert float(np.linalg.norm(sphere_out.point["position"][0])) < 1.15


def test_fair_uniform_mixed_ngons_and_selections() -> None:
    # Pentagon [0, 1, 2, 3, 4] shares edge (0, 1) with quad [5, 6, 1, 0].
    # Raising vertex 3 exercises fan diagonal exclusion: (0, 3) is a triangulation diagonal, not a polygon edge.
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.3, 0.9, 0.0],
            [0.5, 1.5, 0.6],
            [-0.3, 0.9, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )
    mixed = kata.Geometry.polygons(
        pts,
        [0, 1, 2, 3, 4, 5, 6, 1, 0],
        [5, 4],
        point_ids=np.arange(100, 107, dtype=np.uint64),
        face_ids=np.array([1, 2], dtype=np.uint64),
    )

    out_all, _ = shape.fair(mixed, mode="uniform", relax=0.5, iterations=1, preserve_volume=0.0, boundary="free")
    assert out_all.point["position"][0, 2] == pytest.approx(0.0, abs=1e-6)
    assert out_all.point["position"][3, 2] == pytest.approx(0.3, abs=1e-6)

    out_ids, rep_ids = shape.fair(
        mixed, mode="uniform", relax=0.5, ids=[103], iterations=1, preserve_volume=0.0, boundary="free"
    )
    assert rep_ids["active"] == 1
    assert rep_ids["moved"] == 1
    assert out_ids.point["position"][3, 2] == pytest.approx(0.3, abs=1e-6)
    assert out_ids.point["position"][0, 2] == pytest.approx(0.0, abs=1e-6)

    out_dict, rep_dict = shape.fair(
        mixed,
        mode="uniform",
        relax=0.5,
        weights={"ids": [103], "weights": [0.5]},
        iterations=1,
        preserve_volume=0.0,
        boundary="free",
    )
    assert rep_dict["active"] == 1
    assert rep_dict["moved"] == 1
    assert out_dict.point["position"][3, 2] == pytest.approx(0.45, abs=1e-6)


def test_fair_uniform_validation_and_recipe_roundtrip(tmp_path: Path) -> None:
    quads = _quad_grid(side=5, spacing=0.1)
    with pytest.raises(ValueError, match="mode"):
        shape.fair(quads, mode="bicubic")
    with pytest.raises(ValueError, match="radius_m"):
        shape.fair(quads)
    with pytest.raises(ValueError, match="radius_m"):
        shape.fair(quads, mode="uniform", radius_m=0.1)
    with pytest.raises(ValueError, match="relax"):
        shape.fair(quads, mode="cotangent", radius_m=0.1, relax=0.5)
    for bad_relax in (-0.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="relax"):
            shape.fair(quads, mode="uniform", relax=bad_relax)

    noop, rep_noop = shape.fair(quads, mode="uniform", relax=0.0)
    assert noop is quads
    assert rep_noop["moved"] == 0

    pos = quads.point["position"].copy()
    center = 2 * 5 + 2
    pos[center, 2] = 0.08
    bumped = quads.replace(point={"position": pos})

    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("quads", bumped, kind="geometry", **toy.ABOUT)
    c_default = (
        kata.Character(lib)
        .apply(source.load, "quads", id="load", value=asset)
        .apply(shape.fair, "quads", id="relax_default", mode="uniform", iterations=1, preserve_volume=0.0)
    )
    m_default = c_default["quads"]
    assert isinstance(m_default, kata.Geometry)
    assert m_default.point["position"][center, 2] == pytest.approx(0.04, abs=1e-6)

    c1 = (
        kata.Character(lib)
        .apply(source.load, "quads", id="load", value=asset)
        .apply(shape.fair, "quads", id="relax", mode="uniform", relax=0.5, iterations=1, preserve_volume=0.0)
    )
    assert c1.receipt.recomputed == ("relax",)
    m1 = c1["quads"]
    assert isinstance(m1, kata.Geometry)
    assert m1.point["position"][center, 2] == pytest.approx(0.04, abs=1e-6)

    c2 = c1.revise("relax", relax=0.25)
    assert c2.receipt.recomputed == ("relax",)
    m2 = c2["quads"]
    assert isinstance(m2, kata.Geometry)
    assert m2.point["position"][center, 2] == pytest.approx(0.06, abs=1e-6)

    saved = tmp_path / "saved"
    kata.save(c2, saved)
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)["quads"]
    assert isinstance(rebuilt, kata.Geometry)
    np.testing.assert_allclose(rebuilt.point["position"], m2.point["position"], atol=1e-6)


def test_transform_updates_normals_morphs_and_optional_rest() -> None:
    normals = [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]
    geom = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        point={
            "rest": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "outline_normal": normals,
            "morph/lift": [[1, 0, 0]] * 3,
        },
        corner={"normal": normals, "shading_normal": normals},
    )
    # 90-deg Z rotation, non-uniform scale (2, 1, 1), and translation (1, 2, 3).
    matrix = [[0, -2, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]
    out = shape.transform(geom, matrix=matrix)
    expected_pos = [[1.0, 2.0, 3.0], [1.0, 3.0, 3.0], [-1.0, 2.0, 3.0]]
    expected_n = [[-1.0 / np.sqrt(5.0), 2.0 / np.sqrt(5.0), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    np.testing.assert_allclose(out.point["position"], expected_pos, atol=1e-6)
    np.testing.assert_allclose(out.point["morph/lift"], [[0.0, 1.0, 0.0]] * 3, atol=1e-6)
    for col in (out.corner["normal"], out.corner["shading_normal"], out.point["outline_normal"]):
        np.testing.assert_allclose(col, expected_n, atol=1e-6)
    # Default update_rest=False leaves rest untouched (pose semantics).
    np.testing.assert_array_equal(out.point["rest"], geom.point["rest"])

    out_rest = shape.transform(geom, matrix=matrix, update_rest=True)
    np.testing.assert_allclose(out_rest.point["rest"], expected_pos, atol=1e-6)


def test_place_transports_normals_and_morphs_and_preserves_rest() -> None:
    geom = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[10, 20, 30]).replace(
        point={
            "rest": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "outline_normal": [[0, 1, 0]] * 3,
            "morph/push": [[1, 0, 0]] * 3,
        },
        corner={
            "normal": [[0, 0, 1]] * 3,
            "shading_normal": [[1, 0, 0]] * 3,
        },
    )

    # Rigid 90-deg rotation around X: [x, y, z] -> [x, -z, y].
    rot_x = kata.Data(arrays={"id": [10, 20, 30], "position": [[0, 0, 0], [1, 0, 0], [0, 0, 1]]})
    placed_x, rep_x = shape.place(geom, rot_x)
    assert rep_x == {"moved": 3, "missing": []}
    np.testing.assert_allclose(placed_x.corner["normal"], [[0, -1, 0]] * 3, atol=1e-6)
    np.testing.assert_allclose(placed_x.corner["shading_normal"], [[1, 0, 0]] * 3, atol=1e-6)
    np.testing.assert_allclose(placed_x.point["outline_normal"], [[0, 0, 1]] * 3, atol=1e-6)
    np.testing.assert_allclose(placed_x.point["morph/push"], [[1, 0, 0]] * 3, atol=1e-6)
    np.testing.assert_array_equal(placed_x.point["rest"], geom.point["rest"])

    # In-plane 90-deg rotation around Z: [x, y, z] -> [-y, x, z].
    rot_z = kata.Data(arrays={"id": [10, 20, 30], "position": [[0, 0, 0], [0, 1, 0], [-1, 0, 0]]})
    placed_z, _ = shape.place(geom, rot_z)
    np.testing.assert_allclose(placed_z.corner["normal"], [[0, 0, 1]] * 3, atol=1e-6)
    np.testing.assert_allclose(placed_z.corner["shading_normal"], [[0, 1, 0]] * 3, atol=1e-6)
    np.testing.assert_allclose(placed_z.point["outline_normal"], [[-1, 0, 0]] * 3, atol=1e-6)
    np.testing.assert_allclose(placed_z.point["morph/push"], [[0, 1, 0]] * 3, atol=1e-6)
    np.testing.assert_array_equal(placed_z.point["rest"], geom.point["rest"])

    # Opting out via update_normals=False leaves normals and morphs untouched.
    raw, _ = shape.place(geom, rot_x, update_normals=False)
    np.testing.assert_array_equal(raw.corner["normal"], geom.corner["normal"])
    np.testing.assert_array_equal(raw.corner["shading_normal"], geom.corner["shading_normal"])
    np.testing.assert_array_equal(raw.point["outline_normal"], geom.point["outline_normal"])
    np.testing.assert_array_equal(raw.point["morph/push"], geom.point["morph/push"])
    np.testing.assert_array_equal(raw.point["rest"], geom.point["rest"])

    # Pure translation leaves normals and morphs bit-identical.
    shifted = kata.Data(arrays={"id": [10, 20, 30], "position": geom.point["position"] + [1.0, 2.0, 3.0]})
    placed_t, _ = shape.place(geom, shifted)
    np.testing.assert_array_equal(placed_t.corner["normal"], geom.corner["normal"])
    np.testing.assert_array_equal(placed_t.corner["shading_normal"], geom.corner["shading_normal"])
    np.testing.assert_array_equal(placed_t.point["outline_normal"], geom.point["outline_normal"])
    np.testing.assert_array_equal(placed_t.point["morph/push"], geom.point["morph/push"])


def test_transform_reflection_flips_winding_and_remaps_landmarks() -> None:
    # A quad in XY with outward +Z normals, distinct UVs per corner, and a landmark on fan triangle 0.
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
    geom = kata.Geometry.polygons(pos, [0, 1, 2, 3], 4, face_ids=[77]).replace(
        point={"outline_normal": normals, "morph/shift": [[1.0, 0.0, 0.0]] * 4},
        corner={"normal": normals, "shading_normal": normals, "uv": uv},
        whole={"landmarks": {"pin": {"face": 77, "triangle": 0, "barycentric": [0.2, 0.5, 0.3]}}},
    )
    mirror_x = [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    out = shape.transform(geom, matrix=mirror_x)

    # Geometric face normals on every fanned triangle must agree with transformed shading/outline/corner normals.
    tris = out.point["position"][packing.triangles(out)]
    for tri in tris:
        geo_n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        geo_n /= np.linalg.norm(geo_n)
        for col in (out.corner["normal"], out.corner["shading_normal"], out.point["outline_normal"]):
            assert float(np.dot(geo_n, col[0])) > 0.999

    # Corner 0 stays fixed; tail reverses so UVs travel with their vertices.
    np.testing.assert_array_equal(out.corner["point"], [0, 3, 2, 1])
    np.testing.assert_array_equal(out.corner["uv"], uv[[0, 3, 2, 1]])
    np.testing.assert_allclose(out.point["morph/shift"], [[-1.0, 0.0, 0.0]] * 4, atol=1e-6)

    # Landmark stays at the exact reflected physical point.
    old_tri = geom.point["position"][packing.triangles(geom)[0]]
    old_pt = np.asarray(geom.whole["landmarks"]["pin"]["barycentric"]) @ old_tri
    expected_pt = old_pt * [-1.0, 1.0, 1.0]
    lm = out.whole["landmarks"]["pin"]
    assert lm["triangle"] == 1
    new_tri = out.point["position"][packing.triangles(out)[lm["triangle"]]]
    actual_pt = np.asarray(lm["barycentric"]) @ new_tri
    np.testing.assert_allclose(actual_pt, expected_pt, atol=1e-6)


def test_fair_and_place_preserve_uint64_ids_straddling_int64_max() -> None:
    pids = [8251123092407151018, 17224402621524736311, 4344012266905410560, 12345678901234567890]
    quad = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.5], [0.0, 1.0, 0.0]],
        [0, 1, 2, 3],
        4,
        point_ids=np.array(pids, dtype=np.uint64),
    )
    out, rep = shape.fair(
        quad,
        mode="uniform",
        relax=0.5,
        ids=[17224402621524736311, 17224402621524736312],
        iterations=1,
        preserve_volume=0.0,
        boundary="free",
    )
    assert rep["active"] == 1
    assert rep["moved"] == 1
    assert rep["missing"] == [17224402621524736312]
    assert out.point["position"][1, 2] == pytest.approx(0.125, abs=1e-6)

    out_obj, rep_obj = shape.fair(
        quad,
        mode="uniform",
        relax=0.5,
        ids=np.array([17224402621524736311, 17224402621524736312], dtype=object),
        iterations=1,
        preserve_volume=0.0,
        boundary="free",
    )
    assert rep_obj["missing"] == [17224402621524736312]
    assert out_obj.point["position"][1, 2] == pytest.approx(0.125, abs=1e-6)

    bad_types = (
        [1.5],
        [True],
        [np.bool_(1)],
        "12",
        b"12",
        bytearray(b"12"),
        np.array([], dtype=np.float64),
        np.array([], dtype=bool),
    )
    for bad_type in bad_types:
        with pytest.raises(TypeError, match="ids must"):
            shape.fair(quad, mode="uniform", ids=bad_type)
    for bad_value in ([-1], [1 << 64]):
        with pytest.raises(ValueError, match="non-negative integers"):
            shape.fair(quad, mode="uniform", ids=bad_value)
    for bad_shape in (np.array(pids[0], dtype=np.uint64), np.array([pids[:2]], dtype=np.uint64)):
        with pytest.raises(ValueError, match="ids must"):
            shape.fair(quad, mode="uniform", ids=bad_shape)

    placed = kata.Data(
        arrays={
            "id": np.array([17224402621524736311, 17224402621524736312], dtype=np.uint64),
            "position": np.array([[2.0, 0.0, 0.0], [9.0, 9.0, 9.0]], dtype=np.float32),
        }
    )
    moved, place_rep = shape.place(quad, placed, update_normals=False)
    assert place_rep == {"moved": 1, "missing": [17224402621524736312]}
    np.testing.assert_allclose(moved.point["position"][1], [2.0, 0.0, 0.0])
