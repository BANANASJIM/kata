"""Volume-preserving local mesh fairing (`shape.fair`) and recipe integration."""

from __future__ import annotations

import re
import shutil
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, rig, sculpt, shape, simulate, skin, source, topology
from kata.core import packing, selection
from kata.core.value import Geometry
from kata.geometry.folds import check_folds
from tests.algorithms.face_fixtures import face_mask
from tests.algorithms.shape_fixtures import icosphere, quad_grid, seamed_grid, tri_grid
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path

    from kata.core.arguments import EulerTurn, Turn


def test_fair_is_registered_in_catalog() -> None:
    assert kata.spec("fair")["kind"] == "step"


def test_fair_with_ids_dict_weights_and_dense_weights() -> None:
    base = tri_grid(side=7, spacing=0.1)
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
    sphere = icosphere(subdivisions=2)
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
    base = tri_grid(side=5, spacing=0.1)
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
    seamed, seam_orig, seam_copy = seamed_grid()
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
    base = tri_grid(side=5, spacing=0.1)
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
    grid = tri_grid(side=3, spacing=0.1)
    with pytest.raises(ValueError, match="at most one"):
        shape.fair(grid, radius_m=0.1, ids=[10], weights=[1.0] * 9)
    with pytest.raises(ValueError, match="radius_m"):
        shape.fair(grid, radius_m=-0.1)
    with pytest.raises(ValueError, match="radius_m"):
        shape.fair(grid, radius_m=float("nan"))
    with pytest.raises(TypeError, match="radius_m"):
        shape.fair(grid, radius_m=True)
    with pytest.raises(ValueError, match="preserve_volume"):
        shape.fair(grid, radius_m=0.1, preserve_volume=1.5)
    with pytest.raises(ValueError, match="iterations"):
        shape.fair(grid, radius_m=0.1, iterations=-1)
    with pytest.raises(TypeError, match="iterations"):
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
    with pytest.raises(ValueError, match="needs 'weights'"):
        shape.fair(grid, radius_m=0.1, weights={"ids": [10]})
    with pytest.raises(ValueError, match="length"):
        shape.fair(grid, radius_m=0.1, weights={"ids": [10, 11], "weights": [1.0]})
    with pytest.raises(ValueError, match="non-negative integers"):
        shape.fair(grid, radius_m=0.1, ids=[-1])

    lib = kata.Library(tmp_path / "lib")
    data_asset = lib.add("meta", kata.Data({"k": 1}), kind="data", **toy.ABOUT)
    geom_asset = lib.add("grid", grid, kind="geometry", **toy.ABOUT)
    c_data = kata.Character(lib).apply(source.load, "meta", id="load_data", value=data_asset)
    with pytest.raises(kata.Refused, match="Geometry"):
        c_data.apply(shape.fair, "meta", id="bad_type", radius_m=0.1)
    c_geom = kata.Character(lib).apply(source.load, "grid", id="load_grid", value=geom_asset)
    with pytest.raises(kata.Refused, match=r"radius_m.*>= 0.*-0.2") as exc_info:
        c_geom.apply(shape.fair, "grid", id="bad_param", radius_m=-0.2)
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_fair_character_apply_revise_and_receipt(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    base = tri_grid(side=7, spacing=0.1)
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


def test_fair_uniform_quad_uses_four_neighbors_and_respects_weights() -> None:
    base_q = quad_grid(side=5, spacing=0.1)
    base_t = tri_grid(side=5, spacing=0.1)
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
    base = quad_grid(side=5, spacing=0.1)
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

    sphere = icosphere(subdivisions=2)
    _, rep_shrink = shape.fair(sphere, mode="uniform", relax=0.5, preserve_volume=0.0, iterations=2)
    _, rep_keep = shape.fair(sphere, mode="uniform", relax=0.5, preserve_volume=1.0, iterations=2)
    assert rep_shrink["volume_delta_rel"] is not None
    assert rep_keep["volume_delta_rel"] is not None
    assert rep_shrink["volume_delta_rel"] < -0.1
    assert abs(rep_keep["volume_delta_rel"]) < abs(rep_shrink["volume_delta_rel"]) * 0.25


def test_fair_uniform_high_relax_stays_stable() -> None:
    base = quad_grid(side=5, spacing=0.1)
    pos = base.point["position"].copy()
    for y in range(1, 4):
        for x in range(1, 4):
            pos[y * 5 + x, 2] = 0.05 if (x + y) % 2 == 0 else -0.05
    checker = base.replace(point={"position": pos})

    sphere = icosphere(subdivisions=2)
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
    quads = quad_grid(side=5, spacing=0.1)
    with pytest.raises(ValueError, match="mode"):
        shape.fair(quads, mode="bicubic")
    with pytest.raises(ValueError, match="radius_m"):
        shape.fair(quads, mode="uniform", radius_m=0.1)
    with pytest.raises(ValueError, match="relax"):
        shape.fair(quads, mode="cotangent", radius_m=0.1, relax=0.5)
    for bad_relax in (-0.1, 1.5, float("nan"), True):
        with pytest.raises(TypeError if isinstance(bad_relax, bool) else ValueError, match="relax"):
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
    assert rep_x == {"warnings": [], "moved": 3, "missing": []}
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
        b"12",
        bytearray(b"12"),
        np.array([], dtype=np.float64),
        np.array([], dtype=bool),
    )
    for bad_type in bad_types:
        with pytest.raises(TypeError, match="ids must"):
            shape.fair(quad, mode="uniform", ids=bad_type)
    with pytest.raises(ValueError, match="no line or landmark '12'"):
        shape.fair(quad, mode="uniform", ids="12")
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
    assert place_rep == {"warnings": [], "moved": 1, "missing": [17224402621524736312]}
    np.testing.assert_allclose(moved.point["position"][1], [2.0, 0.0, 0.0])


def _sym_quad_mesh(*, id_base: int = (1 << 63) + 10) -> kata.Geometry:
    pts = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 1.0, 0.25],
            [0.0, 1.0, 0.25],
            [1.0, 1.0, 0.25],
        ],
        dtype=np.float32,
    )
    pids = np.array([id_base + i for i in range(len(pts))], dtype=np.uint64)
    fids = np.array([id_base + 100, id_base + 101], dtype=np.uint64)
    return kata.Geometry.polygons(pts, [[0, 1, 4, 3], [1, 2, 5, 4]], 4, point_ids=pids, face_ids=fids)


def test_symmetrize_is_registered_in_catalog() -> None:
    assert kata.spec("symmetrize")["kind"] == "step"


def test_symmetrize_sources_and_blend() -> None:
    rest = _sym_quad_mesh()
    sym = mesh.symmetry_map(rest)

    # Large asymmetric deformation exceeding tolerance_m on paired AND midline points.
    deformed_pos = rest.point["position"].copy()
    deformed_pos[2] = np.array([1.25, 0.125, 0.5], dtype=np.float32)  # +X bottom
    deformed_pos[0] = np.array([-0.75, 0.0, 0.0], dtype=np.float32)  # -X bottom
    deformed_pos[1] = np.array([0.0625, 0.0, 0.0], dtype=np.float32)  # midline bottom drifted off x=0
    deformed = rest.replace(point={"position": deformed_pos})

    # source='average' moves both sides to mirrored midpoint and snaps midline to x=0.
    avg_out, avg_rep = shape.symmetrize(deformed, source="average", pairs=sym)
    assert avg_rep["paired"] == 2
    assert avg_rep["midline"] == 2
    assert avg_rep["unmatched"] == 0
    assert avg_rep["moved"] == 3
    assert avg_rep["residual_error_m"] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(avg_out.point["position"][2], [1.0, 0.0625, 0.25], atol=1e-6)
    np.testing.assert_allclose(avg_out.point["position"][0], [-1.0, 0.0625, 0.25], atol=1e-6)
    np.testing.assert_allclose(avg_out.point["position"][1], [0.0, 0.0, 0.0], atol=1e-6)

    # source='positive' keeps +X fixed and mirrors it onto -X.
    pos_out, pos_rep = shape.symmetrize(deformed, source="positive", pairs=sym)
    assert pos_rep["residual_error_m"] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_array_equal(pos_out.point["position"][2], deformed.point["position"][2])
    np.testing.assert_allclose(pos_out.point["position"][0], [-1.25, 0.125, 0.5], atol=1e-6)
    np.testing.assert_allclose(pos_out.point["position"][1, 0], 0.0, atol=1e-6)

    # source='negative' keeps -X fixed and mirrors it onto +X.
    neg_out, neg_rep = shape.symmetrize(deformed, source="negative", pairs=sym)
    assert neg_rep["residual_error_m"] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_array_equal(neg_out.point["position"][0], deformed.point["position"][0])
    np.testing.assert_allclose(neg_out.point["position"][2], [0.75, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(neg_out.point["position"][1, 0], 0.0, atol=1e-6)

    # Partial blend=0.5 halves residual; blend=0.0 is an exact no-op.
    half_out, half_rep = shape.symmetrize(deformed, source="positive", blend=0.5, pairs=sym)
    np.testing.assert_allclose(half_out.point["position"][0], [-1.0, 0.0625, 0.25], atol=1e-6)
    np.testing.assert_allclose(half_out.point["position"][1, 0], 0.03125, atol=1e-6)
    assert half_rep["residual_error_m"] > 0.0

    noop_out, noop_rep = shape.symmetrize(deformed, source="average", blend=0.0, pairs=sym)
    assert noop_out is deformed
    assert noop_rep["moved"] == 0
    assert noop_rep["max_delta_m"] == 0.0
    assert noop_rep["residual_error_m"] > 0.5


def test_symmetrize_axes_explicit_pairs_and_hard_corner_normals() -> None:
    rest = _sym_quad_mesh()
    sym = mesh.symmetry_map(rest)
    deformed_pos = rest.point["position"].copy()
    deformed_pos[2] = np.array([1.25, 0.125, 0.5], dtype=np.float32)
    deformed_pos[1] = np.array([0.0625, 0.0, 0.0], dtype=np.float32)
    deformed = rest.replace(point={"position": deformed_pos})

    # Explicit list of 1D ndarray rows (`list(sym["pairs"])`) is accepted identically to nested lists.
    raw_out, raw_rep = shape.symmetrize(deformed, source="positive", pairs=list(sym["pairs"]))
    assert raw_rep["paired"] == 2
    assert raw_rep["midline"] == 1
    assert raw_rep["unmatched"] == 1
    np.testing.assert_array_equal(raw_out.point["position"][1], deformed.point["position"][1])
    np.testing.assert_allclose(raw_out.point["position"][0], [-1.25, 0.125, 0.5], atol=1e-6)

    # Auto-matching (pairs=None) on non-zero center along axis='y' with slight drift inside tolerance_m.
    y_pts = rest.point["position"][:, [1, 0, 2]].copy()
    y_pts[:, 1] += np.float32(0.5)
    y_pts[0, 2] += np.float32(5e-5)
    y_pts[1, 1] += np.float32(5e-5)
    y_geom = rest.replace(point={"position": y_pts})
    y_out, y_rep = shape.symmetrize(y_geom, axis="y", center=0.5, source="average", tolerance_m=2e-4)
    assert y_rep["paired"] == 2
    assert y_rep["midline"] == 2
    assert y_rep["residual_error_m"] == pytest.approx(0.0, abs=1e-6)
    assert y_out.point["position"][1, 1] == pytest.approx(0.5, abs=1e-6)

    # Split/hard corner normals along a midline crease with reversed winding and shifted corner phase.
    # Face 0 (-X): [0, 1, 4, 3]; Face 1 (+X): [1, 2, 5, 4].
    hard_normals = np.array(
        [
            [0.0, 0.0, 1.0],  # face 0, v0 (mirrors v2 -> corner 5)
            [0.0, 0.0, 1.0],  # face 0, v1 midline (mirrors face 1 v1 -> corner 4)
            [0.0, 0.0, 1.0],  # face 0, v4 midline (mirrors face 1 v4 -> corner 7)
            [0.0, 0.0, 1.0],  # face 0, v3 (mirrors v5 -> corner 6)
            [0.6, 0.0, 0.8],  # face 1, v1 midline (+X crease)
            [0.8, 0.0, 0.6],  # face 1, v2 (+X outer)
            [0.6, 0.0, 0.8],  # face 1, v5
            [0.6, 0.0, 0.8],  # face 1, v4 midline (+X crease)
        ],
        dtype=np.float32,
    )
    ridge = rest.replace(corner={"normal": hard_normals})
    ridge_out, _ = shape.symmetrize(ridge, source="positive", pairs=sym)
    expected_normals = np.array(
        [
            [-0.8, 0.0, 0.6],
            [-0.6, 0.0, 0.8],
            [-0.6, 0.0, 0.8],
            [-0.6, 0.0, 0.8],
            [0.6, 0.0, 0.8],
            [0.8, 0.0, 0.6],
            [0.6, 0.0, 0.8],
            [0.6, 0.0, 0.8],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(ridge_out.corner["normal"], expected_normals, atol=1e-6)


def _attributed_sym_quad() -> tuple[kata.Geometry, dict[str, object]]:
    base = _sym_quad_mesh(id_base=10)
    sym = mesh.symmetry_map(base)
    n_pts = len(base.point["id"])
    n_corners = len(base.corner["point"])

    pos = base.point["position"].copy()
    pos[0] = np.array([-0.8, 0.0, 0.1], dtype=np.float32)
    pos[3] = np.array([-0.8, 1.0, 0.35], dtype=np.float32)
    pos[1] = np.array([0.05, 0.0, 0.0], dtype=np.float32)
    morph = np.array(
        [
            [-0.1, 0.2, 0.0],
            [0.08, 0.1, 0.0],
            [0.2, 0.4, 0.0],
            [-0.1, 0.2, 0.0],
            [0.0, 0.1, 0.0],
            [0.3, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    # Antiparallel pair (row 0 vs row 2) and axis-aligned midline normal (row 1) test zero-NaN normalization.
    pt_normals = np.array(
        [
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-0.6, 0.0, 0.8],
            [0.0, 0.0, 1.0],
            [0.6, 0.0, 0.8],
        ],
        dtype=np.float32,
    )
    corner_normals = pt_normals[base.corner["point"]].copy()
    uvs = np.linspace(0.0, 1.0, n_corners * 2, dtype=np.float32).reshape(n_corners, 2)
    geom = base.replace(
        point={
            "position": pos,
            "rest": pos.copy(),
            "morph/swell": morph,
            "normal": pt_normals,
            "outline_normal": pt_normals,
            "skin_joint": np.tile([[0, 1]], (n_pts, 1)).astype(np.uint16),
            "skin_weight": np.tile([[0.25, 0.75]], (n_pts, 1)).astype(np.float32),
        },
        corner={"normal": corner_normals, "shading_normal": corner_normals, "uv": uvs},
        face={"region/neg_quad": np.array([True, False], dtype=bool)},
        edge={
            "point": np.array([[0, 1], [1, 2]], dtype=np.uint32),
            "crease": np.array([1.5, 2.5], dtype=np.float32),
        },
        whole={"joints": ["pelvis", "spine"], "materials": ["material/skin"]},
    )
    return geom, sym


def test_symmetrize_masks_preserve_zero_weight_vertices_and_attributes() -> None:
    geom, sym = _attributed_sym_quad()

    # Mask only bottom row [0, 1, 2] via ids; top row [3, 4, 5] has w == 0 and must stay bit-for-bit identical.
    out_ids, rep_ids = shape.symmetrize(geom, source="positive", pairs=sym, ids=[10, 11, 12], update_rest=False)
    assert rep_ids["moved"] == 2
    unmasked_rows = [3, 4, 5]
    for col in ("position", "rest", "morph/swell", "normal", "outline_normal"):
        np.testing.assert_array_equal(out_ids.point[col][unmasked_rows], geom.point[col][unmasked_rows])
    np.testing.assert_array_equal(out_ids.point["rest"], geom.point["rest"])
    unmasked_c = np.isin(geom.corner["point"], unmasked_rows)
    for col in ("normal", "shading_normal"):
        np.testing.assert_array_equal(out_ids.corner[col][unmasked_c], geom.corner[col][unmasked_c])
        assert np.isfinite(out_ids.corner[col]).all()
        np.testing.assert_allclose(np.linalg.norm(out_ids.corner[col], axis=1), 1.0, atol=1e-5)
    for col in ("normal", "outline_normal"):
        assert np.isfinite(out_ids.point[col]).all()
        np.testing.assert_allclose(np.linalg.norm(out_ids.point[col], axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(out_ids.point["morph/swell"][0], [-0.2, 0.4, 0.0], atol=1e-6)
    np.testing.assert_allclose(out_ids.point["morph/swell"][1], [0.0, 0.1, 0.0], atol=1e-6)
    for col in ("id", "skin_joint", "skin_weight"):
        np.testing.assert_array_equal(out_ids.point[col], geom.point[col])
    np.testing.assert_array_equal(out_ids.face["id"], geom.face["id"])
    np.testing.assert_array_equal(out_ids.corner["uv"], geom.corner["uv"])
    np.testing.assert_array_equal(out_ids.edge["crease"], geom.edge["crease"])
    assert out_ids.whole == geom.whole

    # update_rest=True symmetrizes rest on active vertices while preserving w == 0 rest rows bit-for-bit.
    out_rest, _ = shape.symmetrize(geom, source="positive", pairs=sym, ids=[10, 11, 12], update_rest=True)
    np.testing.assert_allclose(out_rest.point["rest"][0], [-1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(out_rest.point["rest"][1], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_array_equal(out_rest.point["rest"][unmasked_rows], geom.point["rest"][unmasked_rows])


def test_symmetrize_region_and_weights_masks() -> None:
    geom, sym = _attributed_sym_quad()

    # region='neg_quad' activates rows {0, 1, 3, 4} and leaves {2, 5} bit-for-bit identical.
    out_reg, _ = shape.symmetrize(geom, source="average", pairs=sym, region="neg_quad", update_rest=True)
    for col in ("position", "rest", "morph/swell", "normal", "outline_normal"):
        np.testing.assert_array_equal(out_reg.point[col][[2, 5]], geom.point[col][[2, 5]])
    assert out_reg.point["position"][0, 0] == pytest.approx(-0.9, abs=1e-6)
    assert np.isfinite(out_reg.point["normal"]).all()
    np.testing.assert_allclose(np.linalg.norm(out_reg.point["normal"], axis=1), 1.0, atol=1e-5)
    assert np.isfinite(out_reg.corner["normal"]).all()
    np.testing.assert_allclose(np.linalg.norm(out_reg.corner["normal"], axis=1), 1.0, atol=1e-5)

    # Dense weights and MappingProxyType {ids, weights} agree bit-for-bit.
    dense_w = np.array([0.5, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    out_dense, _ = shape.symmetrize(geom, source="positive", pairs=sym, weights=dense_w)
    out_map, _ = shape.symmetrize(
        geom,
        source="positive",
        pairs=sym,
        weights=MappingProxyType({"ids": [10, 11], "weights": [0.5, 1.0]}),
    )
    for col in ("position", "morph/swell", "normal"):
        np.testing.assert_array_equal(out_dense.point[col], out_map.point[col])
    np.testing.assert_allclose(out_dense.point["position"][0], [-0.9, 0.0, 0.05], atol=1e-6)
    np.testing.assert_array_equal(out_dense.point["position"][[2, 3, 4, 5]], geom.point["position"][[2, 3, 4, 5]])


def test_symmetrize_invalid_scalar_and_mask_arguments() -> None:
    rest = _sym_quad_mesh()
    n_pts = len(rest.point["id"])
    pid0 = int(rest.point["id"][0])

    with pytest.raises(ValueError, match="axis"):
        shape.symmetrize(rest, axis="w")
    for bad_center in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="center"):
            shape.symmetrize(rest, center=bad_center)
    with pytest.raises(TypeError, match="center"):
        shape.symmetrize(rest, center=True)
    for bad_tol in (0.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="tolerance_m"):
            shape.symmetrize(rest, tolerance_m=bad_tol)
    with pytest.raises(TypeError, match="tolerance_m"):
        shape.symmetrize(rest, tolerance_m=True)
    with pytest.raises(ValueError, match="source"):
        shape.symmetrize(rest, source="left")
    for bad_blend in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="blend"):
            shape.symmetrize(rest, blend=bad_blend)
    with pytest.raises(TypeError, match="blend"):
        shape.symmetrize(rest, blend=True)
    with pytest.raises(TypeError, match="update_rest"):
        shape.symmetrize(rest, update_rest=1)

    with pytest.raises(ValueError, match="at most one"):
        shape.symmetrize(rest, ids=[pid0], weights=[1.0] * n_pts)
    with pytest.raises(ValueError, match="no region"):
        shape.symmetrize(rest, region="missing")
    with pytest.raises(ValueError, match="unknown ids"):
        shape.symmetrize(rest, ids=[999])
    with pytest.raises(ValueError, match="duplicate"):
        shape.symmetrize(rest, ids=[pid0, pid0])
    with pytest.raises(ValueError, match="unknown weights"):
        shape.symmetrize(rest, weights={"ids": [999], "weights": [1.0]})
    with pytest.raises(ValueError, match="duplicate"):
        shape.symmetrize(rest, weights={"ids": [pid0, pid0], "weights": [0.5, 1.0]})
    for bad_w in ([True] + [0.0] * (n_pts - 1), np.ones(n_pts, dtype=bool), "abc"):
        with pytest.raises(TypeError, match="weights must"):
            shape.symmetrize(rest, weights=bad_w)
    for bad_w_val in ([1.5] + [0.0] * (n_pts - 1), [-0.1] + [0.0] * (n_pts - 1), [1.0, 0.5], np.ones((2, 3))):
        with pytest.raises(ValueError, match="weights must"):
            shape.symmetrize(rest, weights=bad_w_val)


def test_symmetrize_invalid_pairs_arguments() -> None:
    rest = _sym_quad_mesh()
    sym = mesh.symmetry_map(rest)
    pid0 = int(rest.point["id"][0])

    with pytest.raises(ValueError, match="does not match axis"):
        shape.symmetrize(rest, axis="y", pairs=sym)
    with pytest.raises(ValueError, match="does not match center"):
        shape.symmetrize(rest, center=0.5, pairs=sym)
    with pytest.raises(ValueError, match="duplicate or self-paired"):
        shape.symmetrize(rest, pairs=[[pid0, pid0]])
    with pytest.raises(ValueError, match="unknown pairs"):
        shape.symmetrize(rest, pairs=[[pid0, 42]])
    with pytest.raises(ValueError, match="disjoint"):
        shape.symmetrize(rest, pairs={"pairs": sym["pairs"], "midline": [int(sym["pairs"][0, 0])]})
    with pytest.raises(ValueError, match="shape"):
        shape.symmetrize(rest, pairs=np.array([1, 2, 3], dtype=np.uint64))


def test_symmetrize_recipe_cold_replay(tmp_path: Path) -> None:
    rest = _sym_quad_mesh()
    sym = mesh.symmetry_map(rest)
    deformed_pos = rest.point["position"].copy()
    deformed_pos[0, 2] = 0.75
    deformed_pos[1, 0] = 0.05
    deformed = rest.replace(point={"position": deformed_pos})

    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("patch", deformed, kind="geometry", **toy.ABOUT)
    c1 = (
        kata.Character(lib)
        .apply(source.load, "patch", id="load", value=asset)
        .apply(shape.symmetrize, "patch", id="sym", source="positive", blend=1.0, pairs=sym)
    )
    assert c1.receipt.recomputed == ("sym",)
    rep1 = c1.receipt.reports["sym"]
    assert rep1["paired"] == 2
    assert rep1["midline"] == 2
    assert rep1["moved"] == 2
    assert rep1["residual_error_m"] == pytest.approx(0.0, abs=1e-6)
    m1 = c1["patch"]
    assert isinstance(m1, kata.Geometry)
    np.testing.assert_allclose(m1.point["position"][0], [-1.0, 0.0, 0.0], atol=1e-6)

    c2 = c1.revise("sym", blend=0.5)
    assert c2.receipt.recomputed == ("sym",)
    m2 = c2["patch"]
    assert isinstance(m2, kata.Geometry)
    np.testing.assert_allclose(m2.point["position"][0, 2], 0.375, atol=1e-6)

    saved = tmp_path / "saved"
    kata.save(c2, saved)
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)["patch"]
    assert isinstance(rebuilt, kata.Geometry)
    np.testing.assert_array_equal(rebuilt.point["position"], m2.point["position"])


def test_capture_offset_topology_fallback_when_external_dcc_strips_ids() -> None:
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    # Non-zero custom IDs that partially overlap default 0..3 ([2, 3] overlap!) to verify stripped-ID detection.
    base = kata.Geometry.polygons(pts, [0, 1, 2, 3], 4, point_ids=[2, 3, 4, 5], face_ids=[100])
    sculpted_pos = pts.copy()
    sculpted_pos[1] += np.array([0.02, -0.01, 0.05], dtype=np.float32)
    stripped_sculpt = kata.Geometry.polygons(sculpted_pos, [0, 1, 2, 3], 4)

    # Auto mode detects stripped sequential IDs on identical topology and maps into base's stable point ID 3.
    captured = shape.capture_offset(base, stripped_sculpt)
    assert captured["ids"].tolist() == [3]
    replayed, rep = shape.offset(base, **captured)
    assert rep["moved"] == 1
    np.testing.assert_allclose(replayed.point["position"], sculpted_pos, atol=1e-6)

    # Explicit match="topology" gives the same exact capture.
    captured_topo = shape.capture_offset(base, stripped_sculpt, match="topology")
    assert captured_topo["ids"].tolist() == [3]
    np.testing.assert_allclose(captured_topo["delta"], captured["delta"], atol=1e-6)

    # Explicit match="id" only matches overlapping IDs when requested.
    captured_id = shape.capture_offset(base, base.replace(point={"position": sculpted_pos}), match="id")
    assert captured_id["ids"].tolist() == [3]

    # Mismatched topology raises a clear P1 error.
    wrong_topo = kata.Geometry.polygons(sculpted_pos[:3], [0, 1, 2], 3)
    with pytest.raises(ValueError, match="point count differs"):
        shape.capture_offset(base, wrong_topo, match="topology")
    with pytest.raises(ValueError, match="identical topology"):
        shape.capture_offset(
            kata.Geometry.polygons(pts, [0, 1, 2, 3], 4, point_ids=[10, 11, 12, 13]),
            wrong_topo,
        )


def test_transform_rotates_tangents_flips_handedness_and_rejects_bad_inputs() -> None:
    tri = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2],
        3,
    ).replace(
        corner={
            "normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "tangent": np.tile([[1.0, 0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
        }
    )

    # 90-degree rotation around Y: +X -> -Z, +Z -> +X, handedness w=+1 preserved, dot(N, T.xyz) == 0.
    rot_y = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    rotated = shape.transform(tri, matrix=rot_y)
    n_rot = rotated.corner["normal"]
    t_rot = rotated.corner["tangent"]
    np.testing.assert_allclose(n_rot, np.tile([[1.0, 0.0, 0.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(t_rot[:, :3], np.tile([[0.0, 0.0, -1.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(t_rot[:, 3], 1.0, atol=1e-6)
    np.testing.assert_allclose(np.einsum("ij,ij->i", n_rot, t_rot[:, :3]), 0.0, atol=1e-6)

    # Reflection across X (det < 0): flips tangent w from +1 to -1 so w * (N x T) matches reflected bitangent +Y.
    refl_x = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
    reflected = shape.transform(tri, matrix=refl_x)
    n_ref = reflected.corner["normal"]
    t_ref = reflected.corner["tangent"]
    np.testing.assert_allclose(t_ref[:, :3], np.tile([[-1.0, 0.0, 0.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(t_ref[:, 3], -1.0, atol=1e-6)
    bitangent = t_ref[:, 3:4] * np.cross(n_ref, t_ref[:, :3])
    np.testing.assert_allclose(bitangent, np.tile([[0.0, 1.0, 0.0]], (3, 1)), atol=1e-6)

    # Non-finite and bool matrix entries and bool offset ids are rejected.
    bad_nan = np.eye(4, dtype=np.float32)
    bad_nan[0, 3] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        shape.transform(tri, matrix=bad_nan)
    bad_inf = np.eye(4, dtype=np.float32)
    bad_inf[1, 1] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        shape.transform(tri, matrix=bad_inf)
    with pytest.raises(TypeError, match="matrix"):
        shape.transform(tri, matrix=np.eye(4, dtype=bool))
    with pytest.raises(TypeError, match="ids must"):
        shape.offset(tri, ids=[True], delta=[[0.0, 0.0, 0.1]])


def _tagged_sheet() -> kata.Geometry:
    places = [[x, y, 0] for y in range(3) for x in range(3)]
    g = kata.Geometry.polygons(places, [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]], 4)
    g, _ = mesh.tag_region(g, "low", line=[0, 1, 2])
    g, _ = mesh.tag_region(g, "corner", faces=[0])
    marked: kata.Geometry = mesh.set_landmarks(g, points={"inside": [0.25, 1.5, 0]})[0]
    return marked


@pytest.mark.parametrize(
    ("pivot", "held"),
    [
        (None, [0, 0, 0]),
        ([2.0, 1.0, 5.0], [2, 1, 5]),
        ([0, 1, 0], [0, 1, 0]),
        ({"union": [0, 1, 2]}, [1, 0, 0]),
        ("*", [1, 1, 0]),
        ("low", [1, 0, 0]),
        ("corner", [0.5, 0.5, 0]),
        ("inside", [0.25, 1.5, 0]),
        ({"intersect": ["low", "corner"]}, [0.5, 0, 0]),
    ],
)
def test_a_turn_and_a_scale_leave_the_pivot_where_it_is(
    pivot: str | list[float] | selection.Selector | None, held: list[float]
) -> None:
    g = _tagged_sheet()
    moved = shape.transform(g, turn={"z": 90}, scale=2, pivot=pivot)
    x, y, z = (g.point["position"] - held).T
    np.testing.assert_allclose(moved.point["position"] - held, np.stack([-2 * y, 2 * x, 2 * z], axis=1), atol=1e-6)


def test_a_mesh_is_scaled_then_turned_then_moved() -> None:
    g = _tagged_sheet()
    at = g.point["position"].astype(float)
    parts = shape.transform(shape.transform(shape.transform(g, scale=[1, 2, 3]), turn={"x": 90}), move_m=[0, 0.5, 0])
    whole = shape.transform(g, move_m=[0, 0.5, 0], turn={"x": 90}, scale=[1, 2, 3])
    np.testing.assert_allclose(whole.point["position"], parts.point["position"], atol=1e-6)
    np.testing.assert_allclose(whole.point["position"][:, 2], 2 * at[:, 1], atol=1e-6)
    np.testing.assert_allclose(whole.point["position"][:, 1], 0.5, atol=1e-6)


def test_a_name_of_a_line_and_of_faces_says_what_to_write_instead() -> None:
    part, _ = mesh.tag_region(_tagged_sheet(), "low", faces=[3])
    with pytest.raises(ValueError, match="both a line") as told:
        shape.transform(part, scale=2, pivot="low")
    (line, faces) = re.findall(r"(\{.*?\}) *(?:\.|$)", str(told.value))
    names = {"topology": topology, "mesh": mesh, "part": part}
    for written, held in ((line, [1, 0, 0]), (faces, [1.5, 1.5, 0])):
        pivot = eval(written, names)  # noqa: S307
        out = shape.transform(part, scale=2, pivot=pivot).point["position"]
        np.testing.assert_allclose(out, 2 * part.point["position"] - held, atol=1e-6)


def test_the_center_of_a_mesh_without_points_is_refused() -> None:
    with pytest.raises(ValueError, match="has no points"):
        shape.transform(Geometry(point={"id": [], "position": np.empty((0, 3))}), scale=2, pivot="*")


@pytest.mark.parametrize(
    "turn", [{"x": 20, "y": -50, "z": 70}, {"axis": [1, 2, -1], "degrees": 40}, {"axis": "y", "degrees": 33}]
)
def test_a_mesh_turns_as_a_joint_does(turn: Turn | EulerTurn) -> None:
    g = _tagged_sheet()
    at = [0.2, 0.3, 0.4]
    skeleton = rig.append_chains(chains=[[("hinge", at), ("tip", [1, 0, 0])]])
    bound = skin.bind_rigid(g, skeleton, joint="hinge")
    posed = skin.pose_skin(bound, rig.pose_skeleton(skeleton, turns={"hinge": turn}))
    turned = shape.transform(g, turn=turn, pivot=at)
    np.testing.assert_allclose(turned.point["position"], posed.point["position"], atol=1e-6)


@pytest.mark.parametrize(
    ("given", "error", "match"),
    [
        ({}, ValueError, "give a matrix, or one or more of move_m, turn and scale"),
        ({"matrix": np.eye(4), "scale": 2}, ValueError, "give a matrix, or one or more"),
        ({"move_m": [1, 0, 0], "pivot": "*"}, ValueError, "pivot goes with turn or scale"),
        ({"matrix": np.eye(4), "pivot": "*"}, ValueError, "pivot goes with turn or scale"),
        ({"turn": {"yaw": 3}}, ValueError, "has no key 'yaw'. It takes axis, degrees or x, y, z"),
        ({"turn": 90}, TypeError, "is a mapping with axis, degrees or x, y, z, got 90"),
        ({"scale": 0}, ValueError, "scale"),
        ({"scale": [1, 2]}, ValueError, "3 components"),
        ({"move_m": [1, 2]}, ValueError, "3 components"),
        ({"scale": 2, "pivot": "lwo"}, ValueError, "pivot: no line, landmark, or face region 'lwo'.*low"),
        ({"scale": -1}, ValueError, "above 0, got -1.*mesh.mirror"),
        ({"scale": [1, -1, 1]}, ValueError, "above 0.*mesh.mirror"),
        (
            {"scale": 2, "pivot": [1, 2, 5]},
            ValueError,
            r"\[1\.0, 2\.0, 5\.0\] for the place.*\{\"union\": \[1, 2, 5\]\}",
        ),
        ({"scale": 2, "pivot": [1, 2, 5, 6]}, ValueError, r"\{\"union\": \[12, 15\]\} for point IDs"),
        ({"scale": 2, "pivot": [1, 2]}, ValueError, r"pivot takes a place \[x, y, z\]"),
    ],
)
def test_transform_says_what_it_takes(given: dict[str, Any], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        shape.transform(_tagged_sheet(), **given)


def test_transform_place_and_offset_update_all_registered_normals_and_tangents() -> None:
    tri = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2],
        3,
        point_ids=[10, 20, 30],
    )
    pt_n = np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32)
    pt_t = np.tile([[1.0, 0.0, 0.0, -1.0]], (3, 1)).astype(np.float32)
    c_t = np.tile([[1.0, 0.0, 0.0, 1.0]], (3, 1)).astype(np.float32)
    full = tri.replace(
        point={"normal": pt_n, "outline_normal": pt_n, "tangent": pt_t},
        corner={"normal": pt_n, "shading_normal": pt_n, "tangent": c_t},
    )

    # 1. shape.transform: 90-deg Y rotation maps +Z -> +X and +X -> -Z; reflection flips tangent w.
    rot_y = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    tr = shape.transform(full, matrix=rot_y)
    for col in (tr.point["normal"], tr.point["outline_normal"], tr.corner["normal"], tr.corner["shading_normal"]):
        np.testing.assert_allclose(col, np.tile([[1.0, 0.0, 0.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(tr.corner["tangent"][:, :3], np.tile([[0.0, 0.0, -1.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(tr.corner["tangent"][:, 3], 1.0, atol=1e-6)
    np.testing.assert_allclose(tr.point["tangent"][:, :3], np.tile([[0.0, 0.0, -1.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(tr.point["tangent"][:, 3], -1.0, atol=1e-6)

    # 2. shape.place: 90-deg Z rotation maps +X -> +Y and preserves tangent w.
    rot_z = kata.Data(arrays={"id": [10, 20, 30], "position": [[0, 0, 0], [0, 1, 0], [-1, 0, 0]]})
    placed, _ = shape.place(full, rot_z)
    np.testing.assert_allclose(placed.point["normal"], np.tile([[0.0, 0.0, 1.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(placed.corner["tangent"][:, :3], np.tile([[0.0, 1.0, 0.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(placed.corner["tangent"][:, 3], 1.0, atol=1e-6)
    np.testing.assert_allclose(placed.point["tangent"][:, :3], np.tile([[0.0, 1.0, 0.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(placed.point["tangent"][:, 3], -1.0, atol=1e-6)

    # 3. shape.offset WITHOUT corner["normal"]: must still transport point["normal"], shading_normal,
    #    outline_normal, corner["tangent"], and point["tangent"] when the triangle tilts 90 deg around Y.
    no_corner_n = tri.replace(
        point={"normal": pt_n, "outline_normal": pt_n, "tangent": pt_t},
        corner={"shading_normal": pt_n, "tangent": c_t},
    )
    # Tilt vertex 1 (id=20) from [1, 0, 0] to [0, 0, -1] (90-deg rotation around Y: +Z -> +X, +X -> -Z).
    tilted, _ = shape.offset(no_corner_n, ids=[20], delta=[[-1.0, 0.0, -1.0]], frame="world")
    for col in (tilted.point["normal"], tilted.point["outline_normal"], tilted.corner["shading_normal"]):
        np.testing.assert_allclose(col, np.tile([[1.0, 0.0, 0.0]], (3, 1)), atol=1e-5)
    np.testing.assert_allclose(tilted.corner["tangent"][:, :3], np.tile([[0.0, 0.0, -1.0]], (3, 1)), atol=1e-5)
    np.testing.assert_allclose(tilted.corner["tangent"][:, 3], 1.0, atol=1e-6)
    np.testing.assert_allclose(tilted.point["tangent"][:, :3], np.tile([[0.0, 0.0, -1.0]], (3, 1)), atol=1e-5)
    np.testing.assert_allclose(tilted.point["tangent"][:, 3], -1.0, atol=1e-6)


def test_capture_offset_surface_frame_handles_normal_parallel_lowest_id_edge() -> None:
    from kata.kernels import geometry as geom_kernel  # noqa: PLC0415

    # Vertex 0's area normal is parallel to edge 0 -> 1 ([1, 1, 0]); lowest-ID neighbor previously yielded a
    # rank-deficient frame where capturing (0, 1, 0) replayed as (1, 1, 0).
    v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [2.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [0, 3, 4], [0, 2, 3], [0, 4, 1]], dtype=np.uint32)
    base = kata.Geometry.polygons(v, tris, 3, point_ids=[0, 1, 2, 3, 4])

    frames = geom_kernel.surface_frames(v, tris, base.point["id"])
    for frame in frames:
        np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-12)
        assert float(np.linalg.det(frame)) == pytest.approx(1.0, abs=1e-12)

    moved_pos = v.copy()
    moved_pos[0] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    after = base.replace(point={"position": moved_pos})
    captured = shape.capture_offset(base, after)
    replayed, rep = shape.offset(base, **captured)
    assert rep["moved"] == 1
    np.testing.assert_allclose(replayed.point["position"][0], [0.0, 1.0, 0.0], atol=1e-6)
    # Also replay without world fallback to verify the surface-frame local coordinates themselves are exact.
    replayed_local, _ = shape.offset(base, ids=captured["ids"], delta=captured["delta"], frame="surface")
    np.testing.assert_allclose(replayed_local.point["position"][0], [0.0, 1.0, 0.0], atol=1e-6)


def _sheared_symmetric_quad_cage(*, rotate_corners: bool = False) -> kata.Geometry:
    nx, ny = 9, 7
    pts = np.zeros((nx * ny, 3), dtype=np.float32)
    for row in range(ny):
        yf = row * 0.015
        for col in range(nx):
            gx = col - (nx - 1) / 2.0
            pts[row * nx + col] = [
                gx * 0.012,
                yf + 0.010 * abs(gx),
                0.028 * (1.0 - 0.05 * gx * gx) - 0.004 * (row - 3.0) ** 2 + (0.006 if abs(gx) == 1.0 else 0.0),
            ]
    quads: list[list[int]] = []
    for row in range(ny - 1):
        for col in range(nx - 1):
            a = row * nx + col
            b = a + 1
            c = a + nx + 1
            d = a + nx
            # Reverse mirrored quads so fan diagonals flip across X=0.
            q = [d, c, b, a] if col < (nx - 1) // 2 else [a, b, c, d]
            if rotate_corners:
                q = q[1:] + q[:1]
            quads.append(q)
    return kata.Geometry.polygons(
        pts,
        quads,
        4,
        point_ids=np.arange(100, 100 + len(pts), dtype=np.uint64),
        face_ids=np.arange(500, 500 + len(quads), dtype=np.uint64),
    )


def _max_mirror_error(geom: kata.Geometry, mapping: dict[str, object]) -> tuple[float, float]:
    pos = geom.point["position"].astype(np.float64)
    id2row = {int(pid): idx for idx, pid in enumerate(geom.point["id"])}
    pairs = mapping["pairs"]
    midline = mapping["midline"]
    assert isinstance(pairs, np.ndarray)
    assert isinstance(midline, np.ndarray)
    max_pair = max(
        (
            float(
                np.linalg.norm(
                    pos[id2row[int(left)]]
                    - np.array([-pos[id2row[int(right)], 0], pos[id2row[int(right)], 1], pos[id2row[int(right)], 2]])
                )
            )
            for left, right in pairs
        ),
        default=0.0,
    )
    max_mid = max((abs(float(pos[id2row[int(mid)], 0])) for mid in midline), default=0.0)
    return max_pair, max_mid


def test_fair_cotangent_preserves_bilateral_symmetry_on_quad_cages_and_ngons() -> None:
    cage = _sheared_symmetric_quad_cage()
    cage_rot = _sheared_symmetric_quad_cage(rotate_corners=True)
    mapping = mesh.symmetry_map(cage)
    assert len(mapping["unmatched"]) == 0

    w_euc = sculpt.soft_select(cage, at=[0.0, 0.055, 0.015], extent=0.055, falloff=[0.2, 1.0], geodesic=False)
    w_geo = sculpt.soft_select(
        cage, at=[0.025, 0.055, 0.015], extent=0.045, falloff=[0.2, 1.0], geodesic=True, mirror=True
    )
    for weights in (None, w_euc, w_geo):
        out, rep = shape.fair(cage, radius_m=0.012, weights=weights, iterations=3, preserve_volume=0.28)
        assert rep["moved"] > 0
        pair_err, mid_err = _max_mirror_error(out, mapping)
        assert pair_err < 1e-6, f"quad cage mirror drift {pair_err}"
        assert mid_err < 1e-6, f"quad cage midline drift {mid_err}"

    # Cyclic rotation of quad corners must produce identical fairing output.
    out_base, _ = shape.fair(cage, radius_m=0.012, iterations=2, preserve_volume=0.3)
    out_rot, _ = shape.fair(cage_rot, radius_m=0.012, iterations=2, preserve_volume=0.3)
    np.testing.assert_allclose(out_base.point["position"], out_rot.point["position"], atol=1e-6)

    # Cyclic rotation of a pentagon must also produce identical cotangent fairing output.
    pent_pts = np.array(
        [
            [-0.1, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.14, 0.12, 0.01],
            [0.0, 0.21, 0.04],
            [-0.14, 0.12, 0.01],
        ],
        dtype=np.float32,
    )
    pent_a = kata.Geometry.polygons(pent_pts, [0, 1, 2, 3, 4], 5)
    pent_b = kata.Geometry.polygons(pent_pts, [2, 3, 4, 0, 1], 5)
    out_pa, _ = shape.fair(pent_a, radius_m=0.05, iterations=2, preserve_volume=0.0, boundary="free")
    out_pb, _ = shape.fair(pent_b, radius_m=0.05, iterations=2, preserve_volume=0.0, boundary="free")
    np.testing.assert_allclose(out_pa.point["position"], out_pb.point["position"], atol=1e-6)

    # Bilateral quad face with openings, all quads wound from the same corner (regression for drift on jaw fairing).
    head = face_mask()
    head_map = mesh.symmetry_map(head)
    assert len(head_map["unmatched"]) == 0
    jaw_w = sculpt.soft_select(
        head, at=[0, -0.07, 0.07], extent=0.065, shape=[1.25, 0.53, 0.88], falloff=[0.23, 1.0], geodesic=False
    )
    faired_head, head_rep = shape.fair(head, radius_m=0.004, weights=jaw_w, iterations=2, preserve_volume=0.28)
    assert head_rep["moved"] > 0
    head_pair_err, head_mid_err = _max_mirror_error(faired_head, head_map)
    assert head_pair_err < 1e-6, f"face fair mirror drift {head_pair_err}"
    assert head_mid_err < 1e-6, f"face fair midline drift {head_mid_err}"

    # Asymmetric mesh must stay asymmetric (no post-hoc symmetrization).
    asym_pos = cage.point["position"].copy()
    asym_pos[:, 2] = 0.0
    plus_x = 3 * 9 + 6
    minus_x = 3 * 9 + 2
    asym_pos[plus_x, 2] = 0.03
    asym = cage.replace(point={"position": asym_pos})
    asym_out, _ = shape.fair(asym, radius_m=0.02, iterations=2, preserve_volume=0.0)
    z_plus = float(asym_out.point["position"][plus_x, 2])
    z_minus = float(asym_out.point["position"][minus_x, 2])
    assert 0.002 < z_plus < 0.03
    assert z_plus > 10.0 * abs(z_minus)
    assert abs(z_minus) < 5e-4


def _patch(shift: float = 0.0) -> kata.Geometry:
    points = [[0, 0, 0], [1, 0, 0], [1, 1, shift], [0, 1, 0]]
    return kata.Geometry.polygons(points, range(4), 4, point_ids=[40, 30, 20, 10])


def test_morph_pairs_points_by_stable_id_and_keeps_the_others() -> None:
    rest = _patch().replace(point={"morph/old": np.ones((4, 3))})
    turned = kata.Geometry.polygons(
        [[0, 1, 0], [1, 1, 0.5], [1, 0, 0], [0, 0, 0]], range(4), 4, point_ids=range(10, 50, 10)
    )
    out, report = shape.morph(rest, **{"mouth.aa": turned, "mouth.ih": _patch(0.25)})
    np.testing.assert_allclose(out.point["morph/mouth.aa"], np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0.5], [0, 0, 0]]))
    np.testing.assert_allclose(out.point["morph/mouth.ih"][2], [0, 0, 0.25])
    np.testing.assert_array_equal(out.point["morph/old"], rest.point["morph/old"])
    np.testing.assert_array_equal(out.point["position"], rest.point["position"])
    assert report == {
        "warnings": [],
        "moved": {"mouth.aa": {"points": 1, "max_m": 0.5}, "mouth.ih": {"points": 1, "max_m": 0.25}},
    }


def test_morph_says_which_points_a_shape_lacks_and_what_looks_wrong() -> None:
    rest = _patch()
    other = kata.Geometry.polygons(rest.point["position"], range(4), 4, point_ids=[40, 30, 21, 11])
    with pytest.raises(
        ValueError, match=r"'aa' is not a shape of this geometry: it lacks 2 of its 4 points.*\[20, 10\]"
    ):
        shape.morph(rest, aa=other)
    with pytest.raises(ValueError, match="give the shapes"):
        shape.morph(rest)
    more = kata.Geometry.polygons([*rest.point["position"], [2, 2, 2]], range(4), 4, point_ids=[40, 30, 20, 10, 99])
    _, report = shape.morph(rest, aa=more)
    assert report["warnings"][0] == "aa: the shape has 1 points that the geometry has not, [99]"
    assert "moves nothing" in report["warnings"][1]


def test_one_step_keeps_many_shapes_and_follows_them(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path)
    asset = lib.add("patch", _patch(), **toy.ABOUT, kind="geometry")
    lift = np.eye(4)
    lift[2, 3] = 0.1
    c = (
        kata.Character(lib)
        .apply(source.load, "face", id="rest", value=asset)
        .apply(shape.transform, "shape/up", id="up", geometry=kata.At("face", "rest"), matrix=lift.tolist())
        .apply(shape.morph, "face", id="shapes", **{"brow.up": kata.At("shape/up", "up")})
    )
    face = c["face"]
    assert isinstance(face, kata.Geometry)
    np.testing.assert_allclose(face.point["morph/brow.up"][:, 2], 0.1)
    lift[2, 3] = 0.2
    face = c.revise("up", matrix=lift.tolist())["face"]
    assert isinstance(face, kata.Geometry)
    np.testing.assert_allclose(face.point["morph/brow.up"][:, 2], 0.2)


def test_morph_names_and_points_that_are_not_finite_are_told() -> None:
    rest = _patch()
    for name in ("", "morph/aa", "a\nb"):
        with pytest.raises(ValueError, match="morph name"):
            shape.morph(rest, **{name: _patch(0.5)})
    hole = rest.replace(point={"position": np.where(np.arange(4)[:, None] == 1, np.nan, rest.point["position"])})
    _, report = shape.morph(rest, aa=hole)
    assert report["warnings"] == ["aa: 1 points of the shape or the geometry are not finite, [30]"]


def test_fair_reaches_as_far_as_the_line_is_wide_on_both_sides() -> None:
    def tubes(scale: float) -> Geometry:
        turn, along = np.meshgrid(np.arange(12) * np.pi / 6, np.linspace(0, 1, 41))
        bump = 0.1 + 0.01 * np.cos(np.pi * np.arange(41))[:, None]
        left = np.stack([0.5 + bump * np.cos(turn), along, bump * np.sin(turn)], -1).reshape(-1, 3) * scale
        i = np.arange(40 * 12).reshape(40, 12)
        ring = np.roll(i, -1, 1)
        quads = np.stack([i, i + 12, ring + 12, ring], -1).reshape(-1, 4)
        g = Geometry.polygons(np.r_[left, left * [-1, 1, 1]], np.r_[quads, quads[:, ::-1] + len(left)].ravel(), 4)
        for side, first in (("L", 0), ("R", len(left))):
            ids = g.point["id"][first + 20 * 12 : first + 21 * 12].tolist()
            g, _ = mesh.tag_region(g, f"middle.{side}", line=[*ids, ids[0]])
        return g

    for scale in (1.0, 2.5):
        g = tubes(scale)
        out, _ = shape.fair(g, mode="uniform", ids="middle.L", reach_widths=1.5, mirror=True)
        moved = np.linalg.norm(out.point["position"] - g.point["position"], axis=1).reshape(2, 41, 12).max(2)
        np.testing.assert_allclose(moved[0], moved[1], atol=1e-6)
        away = abs(np.linspace(0, 1, 41) - 0.5)
        assert moved[0][away < 0.05].min() > 0.002 * scale
        assert moved[0][away > 0.33].max() < 1e-6, "a width is 0.2"
    one, _ = shape.fair(g, mode="uniform", ids="middle.L", reach_widths=1.5)
    half = len(g.point["id"]) // 2
    np.testing.assert_array_equal(one.point["position"][half:], g.point["position"][half:])
    with pytest.raises(ValueError, match="go with ids"):
        shape.fair(g, mode="uniform", reach_widths=1.0)


def test_a_row_beside_a_line_is_an_operand_of_a_selector() -> None:
    turn, up = np.meshgrid(np.arange(6) * np.pi / 3, np.arange(5.0))
    i = np.arange(24).reshape(4, 6)
    quads = np.stack([i, i + 6, np.roll(i, -1, 1) + 6, np.roll(i, -1, 1)], -1)
    g = Geometry.polygons(np.stack([np.cos(turn), up, np.sin(turn)], -1).reshape(-1, 3), quads.ravel(), 4)
    ids = g.point["id"].reshape(5, 6).tolist()
    for name, line in {"low": ids[1], "high": ids[4]}.items():
        g, _ = mesh.tag_region(g, name, line=[*line, line[0]])
    row = {"beside": "low", "rows": 2, "toward": "high"}
    found = selection.point_ids(g, {"union": ["low", row], "exclude": [ids[3][0]]})
    assert sorted(found) == sorted([*ids[1], *ids[3][1:]])


def test_a_triangle_that_turns_back_to_its_surroundings_is_no_fold() -> None:
    i = np.arange(20).reshape(4, 5)[:, :4].ravel()
    flat = np.array([[x, y, 0.0] for y in range(5) for x in range(5)])
    quads = np.stack([i, i + 1, i + 6, i + 5], -1)
    folded = flat.copy()
    folded[12] = [3.6, 2, 0.05]
    bad = Geometry.polygons(folded, quads.ravel(), 4)
    good = bad.replace(point={"position": flat})
    assert check_folds(good, bad, None)[1], "one that turns over is told"
    assert not check_folds(bad, good, None)[1]


@pytest.mark.parametrize("columns", [5, 1])
def test_a_sheet_folded_onto_itself_is_told_in_full(columns: int) -> None:
    n = 21
    i = np.arange((n - 1) * n).reshape(n - 1, n)[:, : n - 1].ravel()
    flat = np.array([[x, y, 0.0] for y in range(n) for x in range(n)])
    g = Geometry.polygons(flat, np.stack([i, i + 1, i + n + 1, i + n], -1).ravel(), 4)
    over = flat[:, 0] > n - 1 - columns
    folded = flat.copy()
    folded[over] = flat[over] * [-1, 1, 1] + [2 * (n - 1 - columns), 0, 0.3]
    bad = g.replace(point={"position": folded})
    report, warnings = check_folds(g, bad, None)
    assert report["inverted"] == columns * (n - 1) * 2
    assert warnings
    assert check_folds(g, g.replace(point={"position": flat * [-1, 1, 1]}), None)[0]["inverted"] == 2 * (n - 1) ** 2


def test_capture_offset_auto_rejects_mismatched_topology_with_overlapping_ids() -> None:
    g5 = quad_grid(side=5, spacing=0.05)
    g4 = quad_grid(side=4, spacing=0.05)
    with pytest.raises(ValueError, match=r"identical topology.*only if after preserved before's point IDs"):
        shape.capture_offset(g5, g4)

    pts4 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    quad_custom = kata.Geometry.polygons(pts4, [0, 1, 2, 3], 4, point_ids=[2, 3, 4, 5])
    tri_default = kata.Geometry.polygons(pts4[:3], [0, 1, 2], 3)
    with pytest.raises(ValueError, match="identical topology"):
        shape.capture_offset(quad_custom, tri_default)

    quad_seq = kata.Geometry.polygons(pts4, [0, 1, 2, 3], 4)
    tris_rev = kata.Geometry.polygons(
        pts4 + np.array([[0, 0, 0.1], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32),
        [[0, 2, 1], [0, 3, 2]],
        3,
    )
    with pytest.raises(ValueError, match="identical topology"):
        shape.capture_offset(quad_seq, tris_rev)

    # Identical topology with permuted point rows and preserved stable IDs still matches by ID.
    perm_pts = pts4[[3, 2, 1, 0]].copy()
    perm_pts[2, 2] = 0.05  # original row 1 (ID 3)
    permuted = kata.Geometry.polygons(perm_pts, [3, 2, 1, 0], 4, point_ids=[5, 4, 3, 2])
    captured = shape.capture_offset(quad_custom, permuted)
    assert captured["ids"].tolist() == [3]
    np.testing.assert_allclose(captured["world"][0], [0.0, 0.0, 0.05], atol=1e-6)

    # Explicit match="id" still allows partial overlapping IDs across different topologies.
    assert shape.capture_offset(quad_custom, tri_default, match="id")["ids"].tolist() == [2]

    # Curves compare edge topology (by ID when checking ID-based matching): stripped sequential IDs fall back to rows.
    curve_pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 1.0, 0.0]], dtype=np.float32)
    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.uint32)
    before_curve = kata.Geometry(
        point={"id": np.array([3, 2, 1, 0], dtype=np.uint64), "position": curve_pts},
        edge={"point": edges},
    )
    lifted = curve_pts.copy()
    lifted[0, 2] = 0.5
    after_stripped = kata.Geometry(
        point={"id": np.array([0, 1, 2, 3], dtype=np.uint64), "position": lifted},
        edge={"point": edges},
    )
    cap_curve = shape.capture_offset(before_curve, after_stripped)
    assert cap_curve["ids"].tolist() == [3]
    np.testing.assert_allclose(cap_curve["world"], [[0.0, 0.0, 0.5]], atol=1e-6)

    # Curve with genuinely permuted rows and preserved stable IDs matches by ID.
    perm_curve_pts = curve_pts[::-1].copy()
    perm_curve_pts[3, 2] = 0.5  # ID 3
    after_perm_curve = kata.Geometry(
        point={"id": np.array([0, 1, 2, 3], dtype=np.uint64), "position": perm_curve_pts},
        edge={"point": np.array([[3, 2], [2, 1], [1, 0]], dtype=np.uint32)},
    )
    cap_perm_curve = shape.capture_offset(before_curve, after_perm_curve)
    assert cap_perm_curve["ids"].tolist() == [3]
    np.testing.assert_allclose(cap_perm_curve["world"], [[0.0, 0.0, 0.5]], atol=1e-6)

    # Curves with different edges raise in auto mode.
    diff_edges = kata.Geometry(
        point={"id": np.array([3, 2, 1, 0], dtype=np.uint64), "position": lifted},
        edge={"point": np.array([[3, 1], [1, 0]], dtype=np.uint32)},
    )
    with pytest.raises(ValueError, match="edge count differs"):
        shape.capture_offset(before_curve, diff_edges)

    # Pure point clouds with the same ID set in a different order are ambiguous in auto mode.
    pc_before = kata.Geometry(
        point={"id": np.array([2, 0, 1], dtype=np.uint64), "position": np.eye(3, dtype=np.float32)}
    )
    pc_reordered = kata.Geometry(
        point={
            "id": np.array([0, 1, 2], dtype=np.uint64),
            "position": np.eye(3, dtype=np.float32) + np.array([[0, 0, 0.5], [0, 0, 0], [0, 0, 0]], dtype=np.float32),
        }
    )
    with pytest.raises(ValueError, match=r"point clouds.*match='id'.*match='topology'"):
        shape.capture_offset(pc_before, pc_reordered)
    pc_same_order = pc_before.replace(
        point={
            "position": pc_before.point["position"] + np.array([[0, 0, 0.5], [0, 0, 0], [0, 0, 0]], dtype=np.float32)
        }
    )
    assert shape.capture_offset(pc_before, pc_same_order)["ids"].tolist() == [2]


def test_symmetrize_warns_when_points_are_unmatched() -> None:
    pts = np.array([[x, y, 0.0] for y in (0.0, 0.1, 0.2) for x in (-0.1, 0.0, 0.1)], dtype=np.float32)
    quads = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
    patch = kata.Geometry.polygons(pts, quads, 4)

    asym_pos = pts.copy()
    asym_pos[2, 2] += 0.001
    asym = patch.replace(point={"position": asym_pos})
    _, asym_rep = shape.symmetrize(asym)
    assert asym_rep["unmatched"] == 2
    assert asym_rep["moved"] == 0
    assert any("unmatched" in w and "tolerance_m" in w for w in asym_rep["warnings"])

    # Masking to matched vertices does not warn even though whole-mesh unmatched stays 2.
    _, masked_ok = shape.symmetrize(asym, ids=[3, 5])
    assert masked_ok["unmatched"] == 2
    assert masked_ok["warnings"] == []

    # Masking over a mix of matched and unmatched vertices counts only selected unmatched vertices.
    _, masked_warn = shape.symmetrize(asym, ids=[2, 3, 5])
    assert masked_warn["unmatched"] == 2
    assert any("1 of 3 selected point(s)" in w for w in masked_warn["warnings"])

    # Zero blend is an explicit no-op and emits no warning.
    _, blend0 = shape.symmetrize(asym, blend=0.0)
    assert blend0["unmatched"] == 2
    assert blend0["warnings"] == []

    off_origin = patch.replace(point={"position": pts + np.array([0.35, 0.0, 0.0], dtype=np.float32)})
    _, off_rep = shape.symmetrize(off_origin)
    assert off_rep["unmatched"] == 9
    assert off_rep["moved"] == 0
    assert any("unmatched" in w and "center" in w for w in off_rep["warnings"])

    # Empty symmetry_map (e.g. off-center mesh with default center=0) advises setting center in mesh.symmetry_map.
    _, map_rep = shape.symmetrize(off_origin, pairs=mesh.symmetry_map(off_origin))
    assert map_rep["unmatched"] == 9
    assert any("center" in w and "symmetry_map" in w for w in map_rep["warnings"])


def test_transform_rejects_singular_matrices_with_or_without_normals() -> None:
    tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    tri_pt_n = tri.replace(point={"normal": np.tile([0, 0, 1], (3, 1)).astype(np.float32)})
    tri_c_n = tri.replace(corner={"normal": np.tile([0, 0, 1], (3, 1)).astype(np.float32)})
    for bad in (np.zeros((4, 4)), np.diag([1.0, 1.0, 0.0, 1.0])):
        for geom in (tri, tri_pt_n, tri_c_n):
            with pytest.raises(ValueError, match="singular"):
                shape.transform(geom, matrix=bad)

    # Small uniform scale remains invertible and valid.
    tiny = shape.transform(tri_pt_n, matrix=np.diag([1e-6, 1e-6, 1e-6, 1.0]))
    np.testing.assert_allclose(tiny.point["position"][1], [1e-6, 0.0, 0.0], atol=1e-12)


def test_place_validates_result_arrays_and_documents_data_arrays() -> None:
    tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    with pytest.raises(ValueError, match=r"result\.arrays.*'id'.*Data\.value"):
        shape.place(tri, kata.Data({"id": [0], "position": [[0, 0, 1]]}))
    with pytest.raises(ValueError, match=r"result\.arrays.*'position'"):
        shape.place(tri, kata.Data({}, arrays={"id": [0]}))
    with pytest.raises(ValueError, match=r"result\.arrays\['position'\] must have shape \(1, 3\)"):
        shape.place(tri, kata.Data({}, arrays={"id": [0], "position": [[0, 0, 1], [1, 0, 0]]}))
    with pytest.raises(TypeError, match=r"result\.arrays\['position'\].*real numeric dtype.*bool"):
        shape.place(tri, kata.Data({}, arrays={"id": [0], "position": np.array([[True, False, True]])}))
    with pytest.raises(TypeError, match=r"result\.arrays\['position'\].*real numeric dtype") as str_err:
        shape.place(tri, kata.Data({}, arrays={"id": [0], "position": np.array([["a", "b", "c"]])}))
    assert "not bool" not in str(str_err.value)
    with pytest.raises(TypeError, match=r"result\.arrays\['id'\]"):
        shape.place(tri, kata.Data({}, arrays={"id": [], "position": []}))
    assert "arrays" in kata.spec("place")["doc"]
    assert ">>>" in kata.spec("place")["doc"]


def test_fair_defaults_radius_and_accepts_region() -> None:
    base = quad_grid(side=5, spacing=0.1)
    pos = base.point["position"].copy()
    pos[12, 2] = 0.05
    fmask = np.zeros(len(base.face["size"]), dtype=bool)
    fmask[5] = True  # quad touching vertex 12
    fmask_r = fmask[::-1].copy()
    bumped = base.replace(
        point={"position": pos},
        face={"region/center": fmask, "region/patch.L": fmask, "region/patch.R": fmask_r},
    )

    # All-default cotangent fair succeeds using 1.5 * mean_edge_length.
    out, rep = shape.fair(bumped)
    assert rep["moved"] > 0
    assert out.point["position"][12, 2] < 0.05

    # region= selects a face region directly, matching the selector equivalent.
    out_reg, rep_reg = shape.fair(bumped, radius_m=0.1, region="center", preserve_volume=0.0)
    out_sel, _ = shape.fair(bumped, radius_m=0.1, ids={"union": ["center"]}, preserve_volume=0.0)
    assert rep_reg["moved"] > 0
    np.testing.assert_array_equal(out_reg.point["position"], out_sel.point["position"])

    # region= also works with reach_widths and mirror.
    out_reach, rep_reach = shape.fair(bumped, mode="uniform", region="center", reach_widths=1.0, preserve_volume=0.0)
    assert rep_reach["moved"] >= rep_reg["moved"]
    assert out_reach.point["position"][12, 2] < 0.05
    _, rep_mirror = shape.fair(bumped, mode="uniform", region="patch.L", mirror=True, preserve_volume=0.0)
    assert rep_mirror["active"] > rep_reg["active"]

    # Curves, point clouds, and collapsed faces warn instead of silently no-oping when default radius_m is 0.
    curve = kata.Geometry(
        point={
            "id": np.arange(4, dtype=np.uint64),
            "position": np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 1, 0]], dtype=np.float32),
        },
        edge={"point": np.array([[0, 1], [1, 2], [2, 3]], dtype=np.uint32)},
    )
    _, rep_curve = shape.fair(curve)
    assert rep_curve["moved"] == 0
    assert any("no faces" in w for w in rep_curve["warnings"])

    pc = kata.Geometry(point={"id": np.arange(3, dtype=np.uint64), "position": np.eye(3, dtype=np.float32)})
    _, rep_pc = shape.fair(pc)
    assert rep_pc["moved"] == 0
    assert any("no faces" in w for w in rep_pc["warnings"])

    collapsed = kata.Geometry.polygons([[0, 0, 0], [0, 0, 0], [0, 0, 0]], [0, 1, 2])
    _, rep_col = shape.fair(collapsed)
    assert rep_col["moved"] == 0
    assert any("radius_m" in w for w in rep_col["warnings"])

    with pytest.raises(ValueError, match="at most one"):
        shape.fair(bumped, radius_m=0.1, ids=[12], region="center")
