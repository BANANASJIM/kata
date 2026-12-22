"""Tests for SPD screened biharmonic curve fairing, spline resampling, and curvature diagnostics."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from kata.algorithms import curve
from kata.core.value import Geometry

if TYPE_CHECKING:
    from collections.abc import Sequence


def _make_chain(  # noqa: PLR0913
    pts: np.ndarray | list[list[float]],
    *,
    width: np.ndarray | Sequence[float] | float = 0.03,
    thickness: np.ndarray | Sequence[float] | float = 0.008,
    twist: np.ndarray | Sequence[float] | float = 0.0,
    normal: list[float] | None = None,
    point_ids: list[int] | None = None,
    edge_regions: dict[str, list[bool] | np.ndarray] | None = None,
) -> Geometry:
    pos = np.asarray(pts, dtype=np.float32)
    n = len(pos)
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)
    w_arr = (
        np.full(n, width, dtype=np.float32) if isinstance(width, (int, float)) else np.asarray(width, dtype=np.float32)
    )
    th_arr = (
        np.full(n, thickness, dtype=np.float32)
        if isinstance(thickness, (int, float))
        else np.asarray(thickness, dtype=np.float32)
    )
    tw_arr = (
        np.full(n, twist, dtype=np.float32) if isinstance(twist, (int, float)) else np.asarray(twist, dtype=np.float32)
    )
    nrm_vec = np.array([0.0, 0.0, 1.0] if normal is None else normal, dtype=np.float32)
    edge_table: dict[str, object] = {"point": edges}
    if edge_regions:
        for name, mask in edge_regions.items():
            key = name if name.startswith("region/") else f"region/{name}"
            edge_table[key] = np.asarray(mask, dtype=bool)
    return Geometry.polygons(pos, [], point_ids=point_ids).replace(
        point={
            "curve_width": w_arr,
            "curve_thickness": th_arr,
            "curve_twist": tw_arr,
            "curve_normal": np.tile(nrm_vec, (n, 1)),
        },
        edge=edge_table,
        whole={"deliver": False},
    )


def _branched_kinked_tree() -> Geometry:
    pts = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.03, 0.85, 0.0],
            [-0.03, 0.7, 0.0],
            [0.02, 0.55, 0.0],
            [0.0, 0.4, 0.0],  # junction (index 4)
            [-0.08, 0.3, 0.02],
            [-0.05, 0.2, -0.02],
            [-0.14, 0.1, 0.02],
            [-0.18, 0.0, 0.0],
            [0.08, 0.3, -0.02],
            [0.05, 0.2, 0.02],
            [0.14, 0.1, -0.02],
            [0.18, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    edges = np.array(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 8],
            [4, 9],
            [9, 10],
            [10, 11],
            [11, 12],
        ],
        dtype=np.uint32,
    )
    return Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(len(pts), 0.03, dtype=np.float32),
            "curve_thickness": np.full(len(pts), 0.008, dtype=np.float32),
            "curve_twist": np.zeros(len(pts), dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(pts), 1)),
        },
        edge={
            "point": edges,
            "region/trunk": np.array([i < 4 for i in range(len(edges))], dtype=bool),
            "region/left": np.array([4 <= i < 8 for i in range(len(edges))], dtype=bool),
            "region/right": np.array([i >= 8 for i in range(len(edges))], dtype=bool),
        },
        whole={"deliver": False},
    )


def _ordered_chain_points(g: Geometry) -> np.ndarray:
    edges = np.asarray(g.edge["point"], dtype=np.int64)
    out_map = {int(u): int(v) for u, v in edges}
    in_set = {int(v) for _, v in edges}
    root = next(int(u) for u, _ in edges if int(u) not in in_set)
    order = [root]
    cur = root
    while cur in out_map:
        cur = out_map[cur]
        order.append(cur)
    return np.asarray(g.point["position"], dtype=np.float64)[order]


def _edge_lengths(g: Geometry) -> np.ndarray:
    pos = np.asarray(g.point["position"], dtype=np.float64)
    edges = np.asarray(g.edge["point"], dtype=np.int64)
    return np.linalg.norm(pos[edges[:, 1]] - pos[edges[:, 0]], axis=1)


def _assert_curve_ir_valid(g: Geometry) -> None:
    assert g.whole["deliver"] is False
    assert len(g.face["size"]) == 0
    assert len(g.edge["point"]) > 0
    n = len(g.point["position"])
    assert np.isfinite(g.point["position"]).all()
    for col in ("curve_width", "curve_thickness", "curve_twist"):
        assert g.point[col].shape == (n,)
        assert np.isfinite(g.point[col]).all()
    assert float(g.point["curve_width"].min()) >= 0.0
    assert float(g.point["curve_thickness"].min()) >= 0.0
    nrm = g.point["curve_normal"]
    assert nrm.shape == (n, 3)
    assert np.isfinite(nrm).all()
    np.testing.assert_allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-4)


def test_curve_curvature_analytic_circle_s_curve_kink_and_branches() -> None:
    # Exact discrete curvature on circles of different radii: kappa == 1 / R.
    for radius in (0.25, 0.8):
        n = 33
        pts = [
            [radius * math.cos(math.pi * i / (n - 1)), radius * math.sin(math.pi * i / (n - 1)), 0.0] for i in range(n)
        ]
        circle = _make_chain(pts)
        rep = curve.curve_curvature(circle)
        expected = 1.0 / radius
        assert rep["chain_count"] == 1
        assert rep["interior_points"] == n - 2
        assert rep["max_curvature"] == pytest.approx(expected, rel=1e-4)
        assert rep["mean_curvature"] == pytest.approx(expected, rel=1e-4)
        assert rep["curvature_variation"] < 5e-3
        assert rep["inflection_count"] == 0
        assert len(rep["chains"]) == 1
        assert rep["chains"][0]["mean_curvature"] == pytest.approx(expected, rel=1e-4)

    # Straight line has zero curvature and min_turn_cos == 1.0.
    line = _make_chain([[0.0, 1.0 - 0.1 * i, 0.0] for i in range(11)])
    line_rep = curve.curve_curvature(line)
    assert line_rep["max_curvature"] == pytest.approx(0.0, abs=1e-6)
    assert line_rep["min_turn_cos"] == pytest.approx(1.0, abs=1e-6)
    assert line_rep["inflection_count"] == 0
    assert line_rep["worst_kink_deg"] == pytest.approx(0.0, abs=1e-5)

    # Planar S-curve has exactly 1 inflection.
    s_pts = [[0.15 * math.sin(2.0 * math.pi * i / 40), 1.0 - i / 40.0, 0.0] for i in range(41)]
    s_rep = curve.curve_curvature(_make_chain(s_pts))
    assert s_rep["inflection_count"] == 1

    # Single 90-degree kink reports exact worst_point_id (stable ID) and worst_kink_deg with zero mutation.
    kink_pts = [[0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]]
    kink = _make_chain(kink_pts, point_ids=[100, 200, 300, 400, 500])
    before_pos = kink.point["position"].copy()
    kink_rep = curve.curve_curvature(kink)
    np.testing.assert_array_equal(kink.point["position"], before_pos)
    assert kink_rep["worst_point_id"] == 300
    assert kink_rep["worst_kink_deg"] == pytest.approx(90.0, abs=1e-2)
    assert kink_rep["min_turn_cos"] == pytest.approx(0.0, abs=1e-4)

    # Branched tree decomposes cleanly into 3 chains, ignoring the degree != 2 junction.
    tree = _branched_kinked_tree()
    tree_rep = curve.curve_curvature(tree)
    assert tree_rep["chain_count"] == 3
    assert len(tree_rep["chains"]) == 3
    assert sum(c["point_count"] - 2 for c in tree_rep["chains"]) == tree_rep["interior_points"]


def test_curve_fair_removes_kinks_preserves_length_and_transports_normals() -> None:
    n = 21
    pts = [
        [
            0.08 * math.sin(math.pi * i / (n - 1)) + (0.025 if i % 2 == 0 else -0.025) * (1 if 2 <= i <= n - 3 else 0),
            1.0 - i / (n - 1),
            0.0,
        ]
        for i in range(n)
    ]
    kinked = _make_chain(pts)

    faired, rep = curve.curve_fair(kinked, smooth=0.4, preserve_length=True, transport="rmf")
    _assert_curve_ir_valid(faired)
    assert rep["chains_faired"] == 1
    assert rep["max_displacement_m"] > 0.01
    assert rep["curvature_variation_after"] < 0.2 * rep["curvature_variation_before"]
    assert rep["max_curvature_after"] < 0.35 * rep["max_curvature_before"]
    assert rep["min_turn_cos_after"] > rep["min_turn_cos_before"]

    # Arc-length preservation strictly < 1% drift across all edges.
    orig_len = _edge_lengths(kinked)
    new_len = _edge_lengths(faired)
    rel_drift = float(np.max(np.abs(new_len - orig_len) / np.maximum(orig_len, 1e-9)))
    assert rel_drift < 0.01

    # Zero-smoothing is an exact no-op.
    noop, noop_rep = curve.curve_fair(kinked, smooth=0.0)
    assert noop_rep["chains_faired"] == 0
    assert noop_rep["max_displacement_m"] == 0.0
    np.testing.assert_allclose(noop.point["position"], kinked.point["position"], atol=1e-7)

    # transport="none" leaves input normals untouched; explicit biharmonic_weight works cleanly.
    none_nrm, _ = curve.curve_fair(
        kinked,
        smooth=0.0,
        laplacian_weight=0.0,
        biharmonic_weight=4.0,
        transport="none",
    )
    np.testing.assert_array_equal(none_nrm.point["curve_normal"], kinked.point["curve_normal"])


def test_curve_fair_pinning_roots_tips_junctions_and_tangents() -> None:
    n = 15
    pts = [[0.03 * (1 if i % 2 else -1) if 1 <= i <= n - 2 else 0.0, 1.0 - i / (n - 1), 0.0] for i in range(n)]
    # Give a tilted initial root tangent so tangent preservation is non-trivial.
    pts[1] = [0.04, 1.0 - 1.0 / (n - 1), 0.02]
    kinked = _make_chain(pts)

    # Pin both roots and tips on a curved arch with localized kinks.
    arch_pts = [
        [
            0.16 * math.sin(math.pi * i / (n - 1)) + (0.025 if i in (4, 8) else (-0.02 if i in (6, 10) else 0.0)),
            1.0 - i / (n - 1),
            0.0,
        ]
        for i in range(n)
    ]
    arch_kinked = _make_chain(arch_pts)
    both_pinned, rep_both = curve.curve_fair(
        arch_kinked, smooth=0.4, pin_roots=True, pin_tips=True, preserve_length=True
    )
    _assert_curve_ir_valid(both_pinned)
    np.testing.assert_allclose(both_pinned.point["position"][0], arch_kinked.point["position"][0], atol=1e-6)
    np.testing.assert_allclose(both_pinned.point["position"][-1], arch_kinked.point["position"][-1], atol=1e-6)
    assert rep_both["curvature_variation_after"] < 0.25 * rep_both["curvature_variation_before"]
    assert rep_both["max_curvature_after"] < 0.35 * rep_both["max_curvature_before"]

    # Pin tip only (root free).
    tip_only, _ = curve.curve_fair(kinked, smooth=0.5, pin_roots=False, pin_tips=True, preserve_length=True)
    np.testing.assert_allclose(tip_only.point["position"][-1], kinked.point["position"][-1], atol=1e-6)
    assert float(np.linalg.norm(tip_only.point["position"][0] - kinked.point["position"][0])) > 1e-3

    # pin_tangents=True with pin_roots=True preserves exact root position and initial root tangent.
    for keep_len in (True, False):
        tan_out, _ = curve.curve_fair(
            kinked,
            smooth=0.6,
            pin_roots=True,
            pin_tips=False,
            pin_tangents=True,
            preserve_length=keep_len,
        )
        np.testing.assert_allclose(tan_out.point["position"][0], kinked.point["position"][0], atol=1e-6)
        np.testing.assert_allclose(tan_out.point["position"][1], kinked.point["position"][1], atol=1e-6)
        orig_t0 = kinked.point["position"][1] - kinked.point["position"][0]
        new_t0 = tan_out.point["position"][1] - tan_out.point["position"][0]
        cos_t0 = float(np.dot(orig_t0, new_t0) / (np.linalg.norm(orig_t0) * np.linalg.norm(new_t0)))
        assert cos_t0 > 0.999999

    # pin_tangents=True with pin_roots=False preserves initial tangent direction even when root translates.
    free_tan, _ = curve.curve_fair(
        kinked,
        smooth=0.6,
        pin_roots=False,
        pin_tips=False,
        pin_tangents=True,
        preserve_length=False,
    )
    orig_t0 = kinked.point["position"][1] - kinked.point["position"][0]
    free_t0 = free_tan.point["position"][1] - free_tan.point["position"][0]
    cos_free = float(np.dot(orig_t0, free_t0) / (np.linalg.norm(orig_t0) * np.linalg.norm(free_t0)))
    assert cos_free > 0.999

    # Branched tree: pin_junctions=True locks junction exactly; pin_junctions=False moves it smoothly without tearing.
    tree = _branched_kinked_tree()
    pinned_tree, rep_pt = curve.curve_fair(tree, smooth=0.5, pin_junctions=True)
    _assert_curve_ir_valid(pinned_tree)
    assert rep_pt["chains_faired"] == 3
    np.testing.assert_allclose(pinned_tree.point["position"][4], tree.point["position"][4], atol=1e-6)
    assert {"region/trunk", "region/left", "region/right"} <= set(pinned_tree.edge.keys())

    free_tree, rep_ft = curve.curve_fair(tree, smooth=0.5, pin_junctions=False)
    _assert_curve_ir_valid(free_tree)
    assert rep_ft["chains_faired"] == 3
    assert rep_ft["curvature_variation_after"] < rep_ft["curvature_variation_before"]
    np.testing.assert_allclose(free_tree.point["position"][0], tree.point["position"][0], atol=1e-6)
    assert float(np.linalg.norm(free_tree.point["position"][4] - tree.point["position"][4])) > 1e-4


def test_curve_fair_partial_masking_and_stable_point_ids() -> None:
    n = 11
    pts = [[0.03 * (1 if i % 2 else -1) if 1 <= i <= n - 2 else 0.0, 1.0 - i / (n - 1), 0.0] for i in range(n)]
    custom_ids = [100 + 10 * i for i in range(n)]
    g = _make_chain(
        pts,
        point_ids=custom_ids,
        edge_regions={
            "upper": [i < 5 for i in range(n - 1)],
            "lower": [i >= 5 for i in range(n - 1)],
        },
    )

    # Mask by stable point IDs (only middle-to-lower points 150..190).
    by_ids, _ = curve.curve_fair(g, smooth=0.5, ids=custom_ids[5:10], preserve_length=False)
    assert by_ids.point["id"].tolist() == custom_ids
    np.testing.assert_allclose(by_ids.point["position"][:5], g.point["position"][:5], atol=1e-7)
    assert float(np.linalg.norm(by_ids.point["position"][5:10] - g.point["position"][5:10])) > 1e-3

    # Mask by edge region (both bare name and region/ prefix).
    by_reg, _ = curve.curve_fair(g, smooth=0.5, region="lower", preserve_length=False)
    by_reg_prefixed, _ = curve.curve_fair(g, smooth=0.5, region="region/lower", preserve_length=False)
    np.testing.assert_array_equal(by_reg.point["position"], by_reg_prefixed.point["position"])
    np.testing.assert_allclose(by_reg.point["position"][:5], g.point["position"][:5], atol=1e-7)
    assert float(np.linalg.norm(by_reg.point["position"][6:] - g.point["position"][6:])) > 1e-3

    # Dense weights array and {"ids": ..., "weights": ...} mapping agree identically.
    dense_w = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0], dtype=np.float64)
    by_dense, _ = curve.curve_fair(g, smooth=0.5, weights=dense_w, preserve_length=False)
    by_map, _ = curve.curve_fair(
        g,
        smooth=0.5,
        weights={"ids": custom_ids[4:10], "weights": dense_w[4:10].tolist()},
        preserve_length=False,
    )
    np.testing.assert_allclose(by_dense.point["position"], by_map.point["position"], atol=1e-6)
    np.testing.assert_allclose(by_dense.point["position"][:4], g.point["position"][:4], atol=1e-7)
    np.testing.assert_allclose(by_dense.point["position"][10], g.point["position"][10], atol=1e-7)


def test_curve_fair_attributes_smooth_and_nonnegative() -> None:
    n = 13
    pts = [[0.0, 1.0 - i / (n - 1), 0.0] for i in range(n)]
    # Spiky width & thickness including a sharp drop to 0.0 (tests non-negativity against biharmonic undershoot).
    widths = [0.05, 0.05, 0.01, 0.06, 0.0, 0.0, 0.05, 0.0, 0.04, 0.0, 0.03, 0.01, 0.02]
    thicknesses = [0.01, 0.0, 0.02, 0.0, 0.015, 0.0, 0.02, 0.0, 0.015, 0.0, 0.01, 0.0, 0.005]
    twists = [0.0, 0.8, -0.7, 0.9, -0.8, 0.7, -0.6, 0.5, -0.4, 0.3, -0.2, 0.1, 0.0]
    g = _make_chain(pts, width=widths, thickness=thicknesses, twist=twists)

    faired, _ = curve.curve_fair(g, smooth=0.5, pin_roots=True, pin_tips=True, fair_attributes=True)
    _assert_curve_ir_valid(faired)
    assert float(faired.point["curve_width"].min()) >= 0.0
    assert float(faired.point["curve_thickness"].min()) >= 0.0
    # Endpoints pinned.
    assert float(faired.point["curve_width"][0]) == pytest.approx(widths[0], abs=1e-6)
    assert float(faired.point["curve_width"][-1]) == pytest.approx(widths[-1], abs=1e-6)
    assert float(faired.point["curve_thickness"][0]) == pytest.approx(thicknesses[0], abs=1e-6)
    assert float(faired.point["curve_twist"][0]) == pytest.approx(twists[0], abs=1e-6)
    # Total variation drops significantly for all three attributes.
    for col in ("curve_width", "curve_thickness", "curve_twist"):
        tv_before = float(np.abs(np.diff(g.point[col])).sum())
        tv_after = float(np.abs(np.diff(faired.point[col])).sum())
        assert tv_after < 0.4 * tv_before

    # fair_attributes=False leaves attributes untouched.
    unfaired_attr, _ = curve.curve_fair(g, smooth=0.5, fair_attributes=False)
    for col in ("curve_width", "curve_thickness", "curve_twist"):
        np.testing.assert_array_equal(unfaired_attr.point[col], g.point[col])


def test_curve_resample_spline_interpolation_catmull_rom_and_cubic_bspline() -> None:
    # Coarse 5-point curved arc with non-uniform attributes.
    ctrl = [
        [0.0, 1.0, 0.0],
        [0.14, 0.76, 0.04],
        [0.2, 0.46, 0.01],
        [0.08, 0.18, -0.05],
        [-0.04, 0.0, -0.02],
    ]
    coarse = _make_chain(
        ctrl,
        width=[0.04, 0.035, 0.025, 0.015, 0.005],
        thickness=[0.01, 0.009, 0.007, 0.004, 0.002],
        twist=[0.0, 0.2, 0.5, 0.3, 0.1],
        edge_regions={"top": [True, True, False, False], "bottom": [False, False, True, True]},
    )

    lin, rep_lin = curve.curve_resample(coarse, count=33, curvature_weight=0.5, interpolation="linear")
    cr, rep_cr = curve.curve_resample(coarse, count=33, curvature_weight=0.5, interpolation="catmull_rom")
    bs, rep_bs = curve.curve_resample(coarse, count=33, curvature_weight=0.5, interpolation="cubic_bspline")

    for geom, rep, mode in ((lin, rep_lin, "linear"), (cr, rep_cr, "catmull_rom"), (bs, rep_bs, "cubic_bspline")):
        _assert_curve_ir_valid(geom)
        assert rep["output_points"] == 33
        assert rep["interpolation"] == mode
        # Exact endpoint preservation (root and tip in chain order).
        ordered = _ordered_chain_points(geom)
        np.testing.assert_allclose(ordered[0], coarse.point["position"][0], atol=1e-6)
        np.testing.assert_allclose(ordered[-1], coarse.point["position"][-1], atol=1e-6)
        assert {"region/top", "region/bottom"} <= set(geom.edge.keys())

    # Catmull-Rom interpolates every interior control point (nearest sample/edge passes right through it).
    cr_pts = _ordered_chain_points(cr)
    for p in ctrl[1:-1]:
        p_arr = np.array(p, dtype=np.float64)
        # Distance from p to polyline segments of cr.
        seg_starts = cr_pts[:-1]
        seg_vecs = cr_pts[1:] - seg_starts
        seg_len_sq = np.maximum(np.sum(seg_vecs * seg_vecs, axis=1), 1e-12)
        proj_t = np.clip(np.sum((p_arr - seg_starts) * seg_vecs, axis=1) / seg_len_sq, 0.0, 1.0)
        closest = seg_starts + seg_vecs * proj_t[:, None]
        min_dist = float(np.linalg.norm(closest - p_arr, axis=1).min())
        assert min_dist < 1e-3

    # Monotonic smoothness improvement: cubic_bspline < catmull_rom < linear in curvature variation.
    curv_lin = curve.curve_curvature(lin)
    curv_cr = curve.curve_curvature(cr)
    curv_bs = curve.curve_curvature(bs)
    assert curv_bs["curvature_variation"] < curv_cr["curvature_variation"] < curv_lin["curvature_variation"]
    assert curv_cr["min_turn_cos"] > curv_lin["min_turn_cos"]
    assert curv_bs["min_turn_cos"] > curv_lin["min_turn_cos"]

    # Branched tree junction preservation and zero-length segment safety under both spline modes.
    tree = _branched_kinked_tree()
    zero_len = _make_chain([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    three_pt = _make_chain([[0.0, 1.0, 0.0], [0.1, 0.5, 0.0], [0.0, 0.0, 0.0]])
    for mode in ("catmull_rom", "cubic_bspline"):
        res_tree, tree_rep = curve.curve_resample(tree, count=7, curvature_weight=0.5, interpolation=mode)
        _assert_curve_ir_valid(res_tree)
        assert tree_rep["segments"] == 3
        assert tree_rep["branches"] == 1
        out_deg = np.bincount(res_tree.edge["point"][:, 0], minlength=len(res_tree.point["position"]))
        junc = int(np.where(out_deg == 2)[0][0])
        np.testing.assert_allclose(res_tree.point["position"][junc], tree.point["position"][4], atol=1e-6)

        res_zero, _ = curve.curve_resample(zero_len, count=5, interpolation=mode)
        _assert_curve_ir_valid(res_zero)
        res_three, _ = curve.curve_resample(three_pt, count=9, interpolation=mode)
        _assert_curve_ir_valid(res_three)


def test_curve_resample_repeated_endpoints_and_nonuniform_edge_regions() -> None:
    # Repeated coincident points away from origin must not teleport dense B-spline samples to (0, 0, 0).
    for pts in (
        [[1.0, 2.0, 3.0]] * 4 + [[1.0, 1.0, 3.0]],
        [[1.0, 2.0, 3.0]] + [[1.0, 1.0, 3.0]] * 4,
    ):
        g = _make_chain(pts)
        for mode in ("catmull_rom", "cubic_bspline"):
            by_count, rep_c = curve.curve_resample(g, count=11, interpolation=mode)
            _assert_curve_ir_valid(by_count)
            assert rep_c["output_points"] == 11
            ordered = _ordered_chain_points(by_count)
            np.testing.assert_allclose(ordered[:, 0], 1.0, atol=1e-5)
            np.testing.assert_allclose(ordered[:, 2], 3.0, atol=1e-5)
            np.testing.assert_allclose(ordered[:, 1], np.linspace(2.0, 1.0, 11), atol=1e-3)

            by_step, rep_s = curve.curve_resample(g, step_m=0.1, interpolation=mode)
            _assert_curve_ir_valid(by_step)
            assert rep_s["output_points"] == 11
            ordered_s = _ordered_chain_points(by_step)
            np.testing.assert_allclose(ordered_s[:, 1], np.linspace(2.0, 1.0, 11), atol=1e-3)

    # Non-uniform edge lengths preserve narrow edge regions across all interpolation modes.
    narrow_pts = [[0.0, 1.0, 0.0], [0.0, 0.99, 0.0], [0.0, 0.66, 0.0], [0.0, 0.33, 0.0], [0.0, 0.0, 0.0]]
    narrow = _make_chain(narrow_pts, edge_regions={"root_cap": [True, False, False, False]})
    for mode in ("linear", "catmull_rom", "cubic_bspline"):
        res_narrow, _ = curve.curve_resample(narrow, count=101, interpolation=mode)
        assert "region/root_cap" in res_narrow.edge
        assert int(res_narrow.edge["region/root_cap"].sum()) == 1

    five_pct_pts = [[0.0, 1.0, 0.0], [0.0, 0.95, 0.0], [0.0, 0.65, 0.0], [0.0, 0.35, 0.0], [0.0, 0.0, 0.0]]
    five_pct = _make_chain(five_pct_pts, edge_regions={"root_cap": [True, False, False, False]})
    for mode in ("linear", "catmull_rom", "cubic_bspline"):
        res_five, _ = curve.curve_resample(five_pct, count=101, interpolation=mode)
        assert "region/root_cap" in res_five.edge
        assert int(res_five.edge["region/root_cap"].sum()) == 5


def test_curve_fair_and_resample_validation_errors() -> None:
    g = _make_chain([[0.0, 1.0 - 0.25 * i, 0.0] for i in range(5)], edge_regions={"main": [True] * 4})

    with pytest.raises(ValueError, match="smooth"):
        curve.curve_fair(g, smooth=-0.1)
    with pytest.raises(ValueError, match="laplacian_weight"):
        curve.curve_fair(g, laplacian_weight=-1.0)
    with pytest.raises(ValueError, match="biharmonic_weight"):
        curve.curve_fair(g, biharmonic_weight=-1.0)
    with pytest.raises(ValueError, match="transport"):
        curve.curve_fair(g, transport="invalid")
    with pytest.raises(ValueError, match="at most one"):
        curve.curve_fair(g, ids=[0, 1], region="main")
    with pytest.raises(ValueError, match="no edge region"):
        curve.curve_fair(g, region="missing")
    with pytest.raises(ValueError, match="unknown"):
        curve.curve_fair(g, ids=[999])
    with pytest.raises(ValueError, match="weights"):
        curve.curve_fair(g, weights=[0.5, 1.5, 0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="interpolation"):
        curve.curve_resample(g, count=5, interpolation="hermite")
