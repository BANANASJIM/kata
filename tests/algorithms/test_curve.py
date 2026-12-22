"""Tests for 3D curl-noise, Wang 2008 Bishop RMF resampling, and part-agnostic curve modifiers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kata.algorithms import curve
from kata.core.value import Geometry


def _straight_curve(  # noqa: PLR0913
    *,
    x: float = 0.0,
    z: float = 0.0,
    n: int = 11,
    width: float = 0.03,
    thickness: float = 0.008,
    region: str | None = None,
) -> Geometry:
    pts = np.array([[x, 1.0 - float(i) / (n - 1), z] for i in range(n)], dtype=np.float32)
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)
    edge_table: dict[str, object] = {"point": edges}
    if region is not None:
        edge_table[f"region/{region}"] = np.ones(len(edges), dtype=bool)
    return Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(n, width, dtype=np.float32),
            "curve_thickness": np.full(n, thickness, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
        },
        edge=edge_table,
        whole={"deliver": False},
    )


def _branched_tree_curve() -> Geometry:
    pts = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.75, 0.0],
            [0.0, 0.5, 0.0],
            [-0.08, 0.25, 0.01],
            [-0.14, 0.0, 0.02],
            [0.08, 0.25, 0.01],
            [0.14, 0.0, 0.02],
        ],
        dtype=np.float32,
    )
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]], dtype=np.uint32)
    return Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.array([0.05, 0.05, 0.05, 0.025, 0.012, 0.025, 0.012], dtype=np.float32),
            "curve_thickness": np.full(len(pts), 0.01, dtype=np.float32),
            "curve_twist": np.zeros(len(pts), dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(pts), 1)),
        },
        edge={
            "point": edges,
            "region/trunk": np.array([True, True, False, False, False, False], dtype=bool),
            "region/branch_l": np.array([False, False, True, True, False, False], dtype=bool),
            "region/branch_r": np.array([False, False, False, False, True, True], dtype=bool),
        },
        whole={"deliver": False},
    )


def _assert_curve_ir_valid(g: Geometry) -> None:
    assert g.whole["deliver"] is False
    assert len(g.face["size"]) == 0
    assert len(g.edge["point"]) > 0
    n = len(g.point["position"])
    assert np.isfinite(g.point["position"]).all()
    for col in ("curve_width", "curve_thickness", "curve_twist"):
        assert g.point[col].shape == (n,)
        assert np.isfinite(g.point[col]).all()
    nrm = g.point["curve_normal"]
    assert nrm.shape == (n, 3)
    assert np.isfinite(nrm).all()
    np.testing.assert_allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-4)


def test_curl_noise_3d_divergence_free_and_deterministic() -> None:
    pts = np.array(
        [[0.15, -0.22, 0.37], [-0.41, 0.19, -0.28], [0.63, 0.05, -0.51], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    a = curve.curl_noise_3d(pts, kind="perlin", seed=17, frequency=2.5, octaves=2)
    b = curve.curl_noise_3d(pts, kind="perlin", seed=17, frequency=2.5, octaves=2)
    c = curve.curl_noise_3d(pts, kind="perlin", seed=99, frequency=2.5, octaves=2)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    assert float(np.linalg.norm(a, axis=1).max()) > 0.1

    # Central finite-difference divergence check.
    h = 2e-3
    max_div = 0.0
    max_mag = float(np.linalg.norm(a, axis=1).max())
    dx = np.array([h, 0.0, 0.0], dtype=np.float32)
    dy = np.array([0.0, h, 0.0], dtype=np.float32)
    dz = np.array([0.0, 0.0, h], dtype=np.float32)
    for p in pts:
        probe = np.stack([p + dx, p - dx, p + dy, p - dy, p + dz, p - dz])
        v = curve.curl_noise_3d(probe, kind="perlin", seed=17, frequency=2.5, octaves=2).astype(np.float64)
        div = abs((v[0, 0] - v[1, 0]) / (2 * h) + (v[2, 1] - v[3, 1]) / (2 * h) + (v[4, 2] - v[5, 2]) / (2 * h))
        max_div = max(max_div, div)
    assert max_div < 0.03 * max(max_mag, 1.0)

    with pytest.raises(ValueError, match="finite"):
        curve.curl_noise_3d([[float("nan"), 0.0, 0.0]])


def test_curve_resample_rmf_and_curvature_adaptive_density() -> None:
    # Straight upper shaft (y in [0.5, 1.0]) + high-curvature lower S-wave (y in [0.0, 0.5]).
    pts: list[list[float]] = [[0.0, 1.0 - 0.5 * i / 10.0, 0.0] for i in range(11)]
    for i in range(1, 21):
        t = i / 20.0
        pts.append([0.14 * math.sin(2.0 * math.pi * t), 0.5 - 0.5 * t, 0.0])
    n = len(pts)
    g = Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.linspace(0.04, 0.01, n, dtype=np.float32),
            "curve_thickness": np.full(n, 0.01, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
        },
        edge={"point": np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)},
        whole={"deliver": False},
    )

    uniform, _ = curve.curve_resample(g, count=33, curvature_weight=0.0)
    adaptive, rep = curve.curve_resample(g, count=33, curvature_weight=2.5)
    _assert_curve_ir_valid(uniform)
    _assert_curve_ir_valid(adaptive)
    assert rep["output_points"] == 33

    # Bishop RMF must stay flip-free (+Z) across vertical S-wave inflections.
    assert bool((adaptive.point["curve_normal"][:, 2] > 0.99).all())

    # Adaptive resampling puts significantly more points in curved S-bend than straight upper shaft.
    straight_pts = int((adaptive.point["position"][:, 1] > 0.55).sum())
    bend_pts = int((adaptive.point["position"][:, 1] < 0.45).sum())
    assert bend_pts > straight_pts

    # Branch junctions and edge regions preserved cleanly.
    tree = _branched_tree_curve()
    res_tree, tree_rep = curve.curve_resample(tree, count=5, curvature_weight=0.5)
    _assert_curve_ir_valid(res_tree)
    assert tree_rep["segments"] == 3
    assert tree_rep["branches"] == 1
    out_deg = np.bincount(res_tree.edge["point"][:, 0], minlength=len(res_tree.point["position"]))
    assert int((out_deg == 2).sum()) == 1
    assert {"region/trunk", "region/branch_l", "region/branch_r"} <= set(res_tree.edge.keys())


def test_curve_field_deform_coherence_pinning_and_transport() -> None:
    # Two separate curves sharing identical coordinates at x=0 deform identically (Eulerian field coherence).
    c1 = _straight_curve(x=0.0, n=11, region="ribbon")
    c2 = _straight_curve(x=0.0, n=11, region="ribbon")
    d1, rep1 = curve.curve_field_deform(
        c1,
        wave_amplitude=0.04,
        wave_frequency=1.5,
        curl_amplitude=0.02,
        curl_frequency=3.0,
        curl_seed=5,
        vortex_angle_deg=25.0,
        gravity=0.05,
        preserve_length=True,
        transport="rmf",
    )
    d2, _ = curve.curve_field_deform(
        c2,
        wave_amplitude=0.04,
        wave_frequency=1.5,
        curl_amplitude=0.02,
        curl_frequency=3.0,
        curl_seed=5,
        vortex_angle_deg=25.0,
        gravity=0.05,
        preserve_length=True,
        transport="rmf",
    )
    _assert_curve_ir_valid(d1)
    assert rep1["max_displacement_m"] > 0.01
    np.testing.assert_allclose(d1.point["position"], d2.point["position"], atol=1e-6)
    # Root pinned at u = 0.
    np.testing.assert_allclose(d1.point["position"][0], c1.point["position"][0], atol=1e-6)
    # Edge lengths preserved.
    orig_lens = np.linalg.norm(np.diff(c1.point["position"], axis=0), axis=1)
    new_lens = np.linalg.norm(np.diff(d1.point["position"], axis=0), axis=1)
    np.testing.assert_allclose(new_lens, orig_lens, atol=1e-4)

    # transport="none" keeps curve_normal untouched.
    d_none, _ = curve.curve_field_deform(c1, wave_amplitude=0.08, transport="none")
    np.testing.assert_array_equal(d_none.point["curve_normal"], c1.point["curve_normal"])


def test_curve_helix_spiral_planar_and_taper() -> None:
    base = _straight_curve(n=33, region="tail")
    drill, rep = curve.curve_helix(base, radius_m=[0.01, 0.04, 0.02], turns=2.5, taper=0.5, outward_normal=True)
    _assert_curve_ir_valid(drill)
    assert rep["max_offset_m"] > 0.015
    # Root stays pinned.
    np.testing.assert_allclose(drill.point["position"][0], base.point["position"][0], atol=1e-6)
    # Circular helix moves in both X and Z.
    assert float(np.abs(drill.point["position"][:, 0]).max()) > 0.01
    assert float(np.abs(drill.point["position"][:, 2]).max()) > 0.01

    # Eccentricity = 1.0 produces a planar wave in X only (Z offset = 0).
    planar, _ = curve.curve_helix(base, radius_m=0.03, turns=2.0, eccentricity=1.0)
    assert float(np.abs(planar.point["position"][:, 0]).max()) > 0.01
    np.testing.assert_allclose(planar.point["position"][:, 2], 0.0, atol=1e-6)


def test_curve_braid_patterns_and_branch_rejection() -> None:
    spine = _straight_curve(n=15, width=0.04, region="braid_a")
    for pattern, expected_strands in [("three_strand", 3), ("fishtail", 4), ("french", 9)]:
        braid, rep = curve.curve_braid(spine, pattern=pattern, crossings=5.0, feed_pairs=3)
        _assert_curve_ir_valid(braid)
        assert rep["output_strands"] == expected_strands
        assert "region/braid_a" in braid.edge
        assert bool(braid.edge["region/braid_a"].all())
        # Strands weave in both X and Z.
        assert float(np.ptp(braid.point["position"][:, 0])) > 0.01
        assert float(np.ptp(braid.point["position"][:, 2])) > 0.005

    # Branched curves must be rejected explicitly.
    tree = _branched_tree_curve()
    with pytest.raises(ValueError, match="unbranched"):
        curve.curve_braid(tree, pattern="three_strand")


def test_curve_gather_cinch_clearance_and_flare() -> None:
    # Bundle of 6 curves arranged on a radius-0.12 circle hanging down along -Y.
    pts_list: list[list[float]] = []
    edges_list: list[list[int]] = []
    n_strands = 6
    n_pts = 11
    for k in range(n_strands):
        angle = 2.0 * math.pi * k / n_strands
        rx, rz = 0.12 * math.cos(angle), 0.12 * math.sin(angle)
        base = k * n_pts
        pts_list.extend([rx, 1.0 - float(i) / (n_pts - 1), rz] for i in range(n_pts))
        edges_list.extend([base + i, base + i + 1] for i in range(n_pts - 1))
    bundle = Geometry.polygons(pts_list, []).replace(
        point={
            "curve_width": np.full(len(pts_list), 0.02, dtype=np.float32),
            "curve_thickness": np.full(len(pts_list), 0.005, dtype=np.float32),
            "curve_twist": np.zeros(len(pts_list), dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(pts_list), 1)),
        },
        edge={"point": np.array(edges_list, dtype=np.uint32)},
        whole={"deliver": False},
    )

    gathered, rep = curve.curve_gather(
        bundle,
        center=[0.0, 0.65, 0.0],
        axis=[0.0, -1.0, 0.0],
        radius_m=0.015,
        gather_u=0.35,
        width_before=0.2,
        width_after=0.3,
        flare=0.04,
        min_clearance_m=0.02,
    )
    _assert_curve_ir_valid(gathered)
    assert rep["roots"] == n_strands
    assert rep["max_displacement_m"] > 0.05
    # Roots pinned at original radius 0.12.
    for k in range(n_strands):
        np.testing.assert_allclose(
            gathered.point["position"][k * n_pts], bundle.point["position"][k * n_pts], atol=1e-5
        )
    # Cinch waist is strictly narrower than roots while respecting anti-collapse radius.
    mid_pts = gathered.point["position"][3::n_pts]
    mid_r = np.hypot(mid_pts[:, 0], mid_pts[:, 2])
    assert float(mid_r.max()) < 0.08
    assert float(mid_r.min()) > 0.01


def test_curve_sub_strands_deterministic_and_include_parents() -> None:
    parent = _straight_curve(n=10, width=0.04, region="main")
    sub_a, rep_a = curve.curve_sub_strands(parent, count=3, seed=42, include_parents=False)
    sub_b, _ = curve.curve_sub_strands(parent, count=3, seed=42, include_parents=False)
    sub_c, _ = curve.curve_sub_strands(parent, count=3, seed=99, include_parents=False)
    _assert_curve_ir_valid(sub_a)
    assert rep_a["generated_strands"] == 3
    np.testing.assert_array_equal(sub_a.point["position"], sub_b.point["position"])
    assert not np.allclose(sub_a.point["position"], sub_c.point["position"])
    assert float(sub_a.point["curve_width"].max()) < float(parent.point["curve_width"].max())
    assert "region/main" in sub_a.edge

    merged, rep_m = curve.curve_sub_strands(parent, count=2, seed=7, include_parents=True)
    _assert_curve_ir_valid(merged)
    assert rep_m["generated_strands"] == 2
    assert len(merged.point["position"]) > len(parent.point["position"])


def test_curl_noise_3d_high_frequency_remains_divergence_free() -> None:
    freq = 120.0
    pts = np.array([[0.013, -0.021, 0.017], [-0.019, 0.011, -0.023]], dtype=np.float32)
    base = curve.curl_noise_3d(pts, kind="perlin", seed=11, frequency=freq, octaves=1)
    max_mag = float(np.linalg.norm(base, axis=1).max())
    assert max_mag > 0.1
    h = 2e-3 / freq
    dx = np.array([h, 0.0, 0.0], dtype=np.float32)
    dy = np.array([0.0, h, 0.0], dtype=np.float32)
    dz = np.array([0.0, 0.0, h], dtype=np.float32)
    max_div = 0.0
    for p in pts:
        probe = np.stack([p + dx, p - dx, p + dy, p - dy, p + dz, p - dz])
        v = curve.curl_noise_3d(probe, kind="perlin", seed=11, frequency=freq, octaves=1).astype(np.float64)
        div = abs((v[0, 0] - v[1, 0]) / (2 * h) + (v[2, 1] - v[3, 1]) / (2 * h) + (v[4, 2] - v[5, 2]) / (2 * h))
        max_div = max(max_div, div)
    assert max_div < 0.05 * max_mag * freq


def test_curve_resample_zero_length_and_per_edge_regions() -> None:
    # P0 #1: coincident points with count > 2 must not panic and must produce finite unit normals.
    zero_len = Geometry.polygons([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], []).replace(
        edge={"point": np.array([[0, 1]], dtype=np.uint32)},
        whole={"deliver": False},
    )
    out_zero, rep_zero = curve.curve_resample(zero_len, count=5)
    _assert_curve_ir_valid(out_zero)
    assert rep_zero["output_points"] == 5

    # P2 #10: distinct edge regions along one unbranched segment stay localized (no .any() smearing).
    two_seg = Geometry.polygons([[0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]], []).replace(
        edge={
            "point": np.array([[0, 1], [1, 2]], dtype=np.uint32),
            "region/top": np.array([True, False], dtype=bool),
            "region/bottom": np.array([False, True], dtype=bool),
        },
        whole={"deliver": False},
    )
    res_two, _ = curve.curve_resample(two_seg, count=9)
    assert res_two.edge["region/top"].tolist() == [True, True, True, True, False, False, False, False]
    assert res_two.edge["region/bottom"].tolist() == [False, False, False, False, True, True, True, True]


def test_curve_braid_collision_free_and_rejects_zero_length() -> None:
    spine = _straight_curve(n=17, width=0.04, region="braid_sep")
    for pattern, core_count in [("three_strand", 3), ("fishtail", 4), ("french", 3)]:
        braid, _ = curve.curve_braid(spine, pattern=pattern, crossings=4.0, samples=49)
        pos = braid.point["position"]
        # First `core_count` strands each have 49 consecutive points.
        strands = [pos[k * 49 : (k + 1) * 49] for k in range(core_count)]
        min_dist = float("inf")
        for i in range(core_count):
            for j in range(i + 1, core_count):
                # Check interior active braided region away from onset/tail taper.
                dists = np.linalg.norm(strands[i][10:39] - strands[j][10:39], axis=1)
                min_dist = min(min_dist, float(dists.min()))
        assert min_dist > 1e-3, f"{pattern} strands collided: min_dist={min_dist}"

    zero_spine = Geometry.polygons([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], []).replace(
        edge={"point": np.array([[0, 1]], dtype=np.uint32)},
        whole={"deliver": False},
    )
    with pytest.raises(ValueError, match="zero length"):
        curve.curve_braid(zero_spine, pattern="three_strand")


def test_curve_deform_gather_helix_sub_strands_edge_cases() -> None:
    # P2 #12: upfront vortex_falloff_m validation even when vortex_angle_deg == 0.
    base = _straight_curve(n=11)
    with pytest.raises(ValueError, match="vortex_falloff_m"):
        curve.curve_field_deform(base, vortex_angle_deg=0.0, vortex_falloff_m=-0.1)

    # P2 #12: missing curve_normal on a vertical curve initializes orthogonal to tangent (never parallel [0, 1, 0]).
    no_nrm = Geometry.polygons([[0.0, 1.0 - 0.1 * i, 0.0] for i in range(6)], []).replace(
        edge={"point": np.array([[i, i + 1] for i in range(5)], dtype=np.uint32)},
        whole={"deliver": False},
    )
    out_none, _ = curve.curve_field_deform(no_nrm, wave_amplitude=0.0, transport="none")
    assert float(np.abs(out_none.point["curve_normal"][:, 1]).max()) < 1e-4
    out_sub, _ = curve.curve_sub_strands(no_nrm, count=1, include_parents=True)
    assert float(np.abs(out_sub.point["curve_normal"][:6, 1]).max()) < 1e-4

    # P2 #13: zero-span start_u_range / end_u_range rejected explicitly.
    with pytest.raises(ValueError, match="positive span"):
        curve.curve_sub_strands(base, start_u_range=(1.0, 1.0), end_u_range=(1.0, 1.0))

    # P2 #14: pitch_m clamps helix angle progression at end_u.
    pitched, _ = curve.curve_helix(base, radius_m=0.03, pitch_m=0.25, start_u=0.0, end_u=0.5, ramp_u=0.05)
    # Points at u >= 0.5 (indices 5..10) must keep constant lateral (X, Z) offset equal to end_u.
    xz_tail = pitched.point["position"][5:, [0, 2]]
    np.testing.assert_allclose(xz_tail, np.broadcast_to(xz_tail[0], xz_tail.shape), atol=1e-5)

    # P2 #9: exact chord clearance & accurate post-restoration min_cinch_radius_m.
    n_strands = 6
    n_pts = 11
    pts_list: list[list[float]] = []
    edges_list: list[list[int]] = []
    for k in range(n_strands):
        angle = 2.0 * math.pi * k / n_strands
        rx, rz = 0.12 * math.cos(angle), 0.12 * math.sin(angle)
        base_idx = k * n_pts
        pts_list.extend([rx, 1.0 - float(i) / (n_pts - 1), rz] for i in range(n_pts))
        edges_list.extend([base_idx + i, base_idx + i + 1] for i in range(n_pts - 1))
    bundle = Geometry.polygons(pts_list, []).replace(
        edge={"point": np.array(edges_list, dtype=np.uint32)},
        whole={"deliver": False},
    )
    gathered, rep = curve.curve_gather(
        bundle,
        center=[0.0, 0.6, 0.0],
        axis=[0.0, -1.0, 0.0],
        radius_m=0.01,
        gather_u=0.4,
        min_clearance_m=0.02,
    )
    cinch_pts = gathered.point["position"][4::n_pts]
    actual_min_r = float(np.hypot(cinch_pts[:, 0], cinch_pts[:, 2]).min())
    assert actual_min_r >= 0.0195
    assert rep["min_cinch_radius_m"] == pytest.approx(actual_min_r, abs=2e-3)
