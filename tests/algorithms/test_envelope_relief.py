"""Tests for `deform.envelope_relief`: smooth-min, biharmonic filtering, multi-group layers, weights, and replay."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import deform, sculpt, source
from kata.core.algorithm import registered

if TYPE_CHECKING:
    from pathlib import Path


def _quad_grid(nx: int, ny: int, *, span: float = 0.08, z: float = 0.0, id_base: int = 100) -> kata.Geometry:
    xs = np.linspace(-span, span, nx)
    ys = np.linspace(-span, span, ny)
    positions = np.array([[x, y, z] for y in ys for x in xs], dtype=np.float32)
    quads = np.array(
        [
            [r * nx + c, r * nx + c + 1, (r + 1) * nx + c + 1, (r + 1) * nx + c]
            for r in range(ny - 1)
            for c in range(nx - 1)
        ],
        dtype=np.uint32,
    )
    pids = np.arange(id_base, id_base + len(positions), dtype=np.uint64)
    fids = np.arange(id_base + 10_000, id_base + 10_000 + len(quads), dtype=np.uint64)
    normals = np.tile([0.0, 0.0, 1.0], (len(quads) * 4, 1)).astype(np.float32)
    uvs = np.array(
        [[(c / (nx - 1)), (r / (ny - 1))] for r in range(ny) for c in range(nx)],
        dtype=np.float32,
    )[quads.reshape(-1)]
    return kata.Geometry.polygons(positions, quads, 4, point_ids=pids, face_ids=fids).replace(
        point={
            "rest": positions.copy(),
            "morph/lift": np.tile([0.0, 0.0, 0.008], (len(positions), 1)).astype(np.float32),
        },
        corner={"normal": normals, "uv": uvs},
        face={"region/left": np.array([positions[q[0], 0] < 0.0 for q in quads], dtype=bool)},
    )


def _closed_box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> kata.Geometry:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    quads = np.array(
        [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
        ],
        dtype=np.uint32,
    )
    return kata.Geometry.polygons(verts, quads, 4)


def test_envelope_relief_single_and_multi_obstacle_smooth_min_and_overlap_stability() -> None:
    sheet = _quad_grid(21, 21, span=0.08, z=0.0)
    bar_l = _closed_box((-0.04, -0.05, -0.03), (-0.002, 0.05, -0.001))
    bar_r = _closed_box((0.002, -0.05, -0.03), (0.04, 0.05, -0.001))

    out_hard, rep_hard = deform.envelope_relief(
        sheet,
        [bar_l, bar_r],
        blend_m=0.0,
        smooth_radius_m=0.004,
        preserve_silhouette=0.0,
        min_clearance_m=None,
    )
    out_smooth, rep_smooth = deform.envelope_relief(
        sheet,
        [bar_l, bar_r],
        blend_m=0.010,
        smooth_radius_m=0.004,
        preserve_silhouette=0.0,
        min_clearance_m=None,
    )
    assert rep_hard["groups_evaluated"] == 1
    assert rep_hard["obstacles_checked"] == 2
    assert rep_smooth["sampled_points"] > 0
    assert rep_smooth["moved_points"] > 0
    assert rep_smooth["solver_residual"] < 1e-8
    assert rep_smooth["folds"]["inverted"] == 0
    # Smooth-min fillet lifts the seam midpoint (x=0, y=0) above the hard-min seam.
    center = 10 * 21 + 10
    assert float(out_smooth.point["position"][center, 2]) > float(out_hard.point["position"][center, 2]) + 2e-4

    # Overlap-capped top-2 stability: 10 overlapping copies produce the exact same displacement as 2 copies.
    overlap_2 = [_closed_box((-0.025, -0.025, -0.03), (0.025, 0.025, -0.002)) for _ in range(2)]
    overlap_10 = [_closed_box((-0.025, -0.025, -0.03), (0.025, 0.025, -0.002)) for _ in range(10)]
    out_2, _ = deform.envelope_relief(sheet, overlap_2, blend_m=0.008, preserve_silhouette=0.0, min_clearance_m=None)
    out_10, rep_10 = deform.envelope_relief(
        sheet, overlap_10, blend_m=0.008, preserve_silhouette=0.0, min_clearance_m=None
    )
    assert rep_10["obstacles_checked"] == 10
    np.testing.assert_allclose(out_10.point["position"], out_2.point["position"], atol=1e-6)


def test_envelope_relief_per_group_layered_sharp_and_broad_radii() -> None:
    sheet = _quad_grid(25, 25, span=0.09, z=0.0)
    # Sharp ridge bar on the left (-X) and broad pad on the right (+X).
    sharp_bar = _closed_box((-0.055, -0.04, -0.03), (-0.040, 0.04, -0.001))
    broad_pad = _closed_box((0.020, -0.04, -0.03), (0.065, 0.04, -0.001))

    out_direct, rep_direct = deform.envelope_relief(
        sheet,
        groups=[
            {
                "obstacles": [sharp_bar],
                "thickness_m": 0.005,
                "reach_m": 0.020,
                "smooth_radius_m": 0.006,
                "preserve_silhouette": 0.0,
                "weight": 1.0,
            },
            {
                "obstacles": [broad_pad],
                "thickness_m": 0.006,
                "reach_m": 0.030,
                "smooth_radius_m": 0.028,
                "preserve_silhouette": 0.0,
                "weight": 1.0,
            },
        ],
        min_clearance_m=None,
    )
    # Passing obstacle references via **more_obstacles + string names yields bit-identical output.
    out_named, rep_named = deform.envelope_relief(
        sheet,
        groups=[
            {
                "obstacles": ["sharp"],
                "thickness_m": 0.005,
                "reach_m": 0.020,
                "smooth_radius_m": 0.006,
                "preserve_silhouette": 0.0,
                "weight": 1.0,
            },
            {
                "obstacles": ["broad"],
                "thickness_m": 0.006,
                "reach_m": 0.030,
                "smooth_radius_m": 0.028,
                "preserve_silhouette": 0.0,
                "weight": 1.0,
            },
        ],
        min_clearance_m=None,
        sharp=sharp_bar,
        broad=broad_pad,
    )
    assert rep_direct["groups_evaluated"] == 2
    assert rep_direct["obstacles_checked"] == 2
    assert rep_named == rep_direct
    np.testing.assert_array_equal(out_named.point["position"], out_direct.point["position"])

    # Central horizontal scanline (row=12): left ridge has higher local peak slope than right broad pad.
    row_z = out_direct.point["position"][12 * 25 : 13 * 25, 2].astype(np.float64)
    left_grad = float(np.abs(np.diff(row_z[:12])).max())
    right_grad = float(np.abs(np.diff(row_z[13:])).max())
    assert left_grad > right_grad * 1.4, f"left_grad={left_grad}, right_grad={right_grad}"


def test_envelope_relief_silhouette_bandpass_soft_select_weights_and_clearance_guard() -> None:
    sheet = _quad_grid(17, 17, span=0.08, z=0.0)
    bar = _closed_box((-0.02, -0.02, -0.04), (0.02, 0.02, 0.002))

    # 1. soft_select weights localize relief and freeze zero-weight vertices bit-for-bit.
    sel = sculpt.soft_select(sheet, at=[0.0, 0.0, 0.0], extent=0.035)
    out_w, rep_w = deform.envelope_relief(
        sheet,
        bar,
        weights=sel,
        max_outward_m=0.001,
        min_clearance_m=0.002,
        update_rest=False,
    )
    assert rep_w["clearance_clamped"] > 0
    assert rep_w["penetrating_after"] == 0
    # update_rest=False leaves point["rest"] bit-exact everywhere.
    np.testing.assert_array_equal(out_w.point["rest"], sheet.point["rest"])

    w_by_id = dict(zip(sel["ids"].tolist(), sel["weights"].tolist(), strict=True))
    zero_rows = [i for i, pid in enumerate(sheet.point["id"].tolist()) if w_by_id.get(int(pid), 0.0) == 0.0]
    assert len(zero_rows) > 40
    np.testing.assert_array_equal(out_w.point["position"][zero_rows], sheet.point["position"][zero_rows])
    np.testing.assert_array_equal(out_w.point["morph/lift"][zero_rows], sheet.point["morph/lift"][zero_rows])

    # 2. update_rest=True carries point["rest"] on moved vertices while keeping frozen vertices untouched.
    out_rest, _ = deform.envelope_relief(sheet, bar, weights=sel, min_clearance_m=0.002, update_rest=True)
    np.testing.assert_allclose(out_rest.point["rest"], out_rest.point["position"], atol=1e-6)
    np.testing.assert_array_equal(out_rest.point["rest"][zero_rows], sheet.point["rest"][zero_rows])

    # 3. preserve_silhouette=1.0 suppresses broad inflation vs 0.0 while retaining local ridge contrast.
    backing_slab = _closed_box((-0.12, -0.12, -0.04), (0.12, 0.12, -0.003))
    local_ridge = _closed_box((-0.015, -0.025, -0.04), (0.015, 0.025, -0.0005))
    out_no_sil, _ = deform.envelope_relief(
        sheet,
        [backing_slab, local_ridge],
        preserve_silhouette=0.0,
        smooth_radius_m=0.012,
        inward_scale=1.0,
        min_clearance_m=None,
    )
    out_sil, _ = deform.envelope_relief(
        sheet,
        [backing_slab, local_ridge],
        preserve_silhouette=1.0,
        smooth_radius_m=0.012,
        inward_scale=1.0,
        min_clearance_m=None,
    )
    mean_no_sil = float(out_no_sil.point["position"][:, 2].mean())
    mean_sil = float(out_sil.point["position"][:, 2].mean())
    assert mean_no_sil > 1e-3
    assert abs(mean_sil) < abs(mean_no_sil) * 0.1
    peak_sil = float(out_sil.point["position"][:, 2].max() - out_sil.point["position"][:, 2].min())
    assert peak_sil > 5e-4

    # 4. UV seam splitting does not tear shared vertices.
    deep_bar = _closed_box((-0.02, -0.02, -0.04), (0.02, 0.02, -0.001))
    out_plain, _ = deform.envelope_relief(
        sheet, deep_bar, preserve_silhouette=0.0, smooth_radius_m=0.012, min_clearance_m=None
    )
    seamed_uv = sheet.corner["uv"].copy()
    seamed_uv[len(seamed_uv) // 2 :] += 0.5
    seamed = sheet.replace(corner={"uv": seamed_uv})
    out_seamed, _ = deform.envelope_relief(
        seamed, deep_bar, preserve_silhouette=0.0, smooth_radius_m=0.012, min_clearance_m=None
    )
    np.testing.assert_array_equal(out_seamed.corner["uv"], seamed_uv)
    np.testing.assert_allclose(out_seamed.point["position"], out_plain.point["position"], atol=1e-6)


def test_layer_overrides_use_the_declared_relief_limits() -> None:
    sheet = _quad_grid(2, 2)
    group = registered("envelope_relief").spec["schemas"]["ReliefGroup"]
    assert group["bending_weight"]["range"] == "[0, 1]"
    with pytest.raises(ValueError, match=r"groups\[0\].bending_weight.*\[0, 1\].*1.5"):
        deform.envelope_relief(sheet, groups=[{"obstacles": "body", "bending_weight": 1.5}])


def test_envelope_relief_recipe_cold_replay_determinism_and_validation(tmp_path: Path) -> None:
    sheet = _quad_grid(11, 11, span=0.06, z=0.0)
    obs_a = _closed_box((-0.03, -0.03, -0.03), (-0.005, 0.03, -0.001))
    obs_b = _closed_box((0.005, -0.03, -0.03), (0.03, 0.03, -0.001))

    # Determinism across repeated direct calls.
    d1, r1 = deform.envelope_relief(sheet, [obs_a, obs_b], bending_weight=0.4)
    d2, r2 = deform.envelope_relief(sheet, [obs_a, obs_b], bending_weight=0.4)
    np.testing.assert_array_equal(d1.point["position"], d2.point["position"])
    assert r1 == r2

    # Character recipe cold replay for both flat **more_obstacles and layered groups.
    lib = kata.Library(tmp_path / "lib")
    s_a = lib.add("sheet", sheet, kind="geometry", source="test", author="test", license="MIT")
    oa_a = lib.add("obs_a", obs_a, kind="geometry", source="test", author="test", license="MIT")
    ob_a = lib.add("obs_b", obs_b, kind="geometry", source="test", author="test", license="MIT")

    ch = (
        kata.Character(lib)
        .apply(source.load, "sheet", value=s_a)
        .apply(source.load, "obs_a", value=oa_a)
        .apply(source.load, "obs_b", value=ob_a)
        .apply(
            deform.envelope_relief,
            "sheet_flat",
            id="relief_flat",
            geometry="sheet",
            obs_a="obs_a",
            obs_b="obs_b",
            bending_weight=0.4,
        )
        .apply(
            deform.envelope_relief,
            "sheet_grouped",
            id="relief_grouped",
            geometry="sheet",
            groups=[
                {"obstacles": ["obs_a"], "smooth_radius_m": 0.008, "thickness_m": 0.005},
                {"obstacles": ["obs_b"], "smooth_radius_m": 0.020, "thickness_m": 0.007},
            ],
            obs_a="obs_a",
            obs_b="obs_b",
        )
    )
    saved = tmp_path / "saved_relief"
    kata.save(ch, saved)
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)

    for slot in ("sheet_flat", "sheet_grouped"):
        orig, reb = ch[slot], rebuilt[slot]
        assert isinstance(orig, kata.Geometry)
        assert isinstance(reb, kata.Geometry)
        np.testing.assert_array_equal(reb.point["position"], orig.point["position"])
    flat_g = rebuilt["sheet_flat"]
    assert isinstance(flat_g, kata.Geometry)
    np.testing.assert_array_equal(flat_g.point["position"], d1.point["position"])

    # Validation errors.
    with pytest.raises(ValueError, match="at least one obstacle"):
        deform.envelope_relief(sheet)
    with pytest.raises(ValueError, match="not both"):
        deform.envelope_relief(sheet, obs_a, groups=[{"obstacles": [obs_b]}])
    with pytest.raises(ValueError, match="at least one group"):
        deform.envelope_relief(sheet, groups=[])
    with pytest.raises(ValueError, match="has no key 'bogus'"):
        deform.envelope_relief(sheet, groups=[{"obstacles": [obs_a], "bogus": 1.0}])
    with pytest.raises(ValueError, match="unknown obstacle"):
        deform.envelope_relief(sheet, groups=[{"obstacles": ["missing"]}], obs_a=obs_a)
    with pytest.raises(ValueError, match="unused obstacle"):
        deform.envelope_relief(sheet, groups=[{"obstacles": ["obs_a"]}], obs_a=obs_a, obs_b=obs_b)
    with pytest.raises(ValueError, match="reach_m"):
        deform.envelope_relief(sheet, obs_a, thickness_m=0.02, reach_m=0.01)
    with pytest.raises(ValueError, match="bending_weight"):
        deform.envelope_relief(sheet, obs_a, bending_weight=1.5)
    with pytest.raises(ValueError, match="preserve_silhouette"):
        deform.envelope_relief(sheet, obs_a, preserve_silhouette=-0.1)
    with pytest.raises(ValueError, match="silhouette_radius_m"):
        deform.envelope_relief(sheet, obs_a, smooth_radius_m=0.0, preserve_silhouette=1.0)
    with pytest.raises(ValueError, match="silhouette_radius_m"):
        deform.envelope_relief(
            sheet,
            groups=[{"obstacles": [obs_a], "smooth_radius_m": 0.0, "preserve_silhouette": 0.5}],
        )
    out_explicit_sil, rep_explicit_sil = deform.envelope_relief(
        sheet,
        obs_a,
        smooth_radius_m=0.0,
        preserve_silhouette=1.0,
        silhouette_radius_m=0.05,
        min_clearance_m=None,
    )
    assert rep_explicit_sil["groups_evaluated"] == 1
    assert np.isfinite(out_explicit_sil.point["position"]).all()
    with pytest.raises(TypeError, match="update_rest"):
        deform.envelope_relief(sheet, obs_a, update_rest="yes")
