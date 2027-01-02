"""Tests for 3D curl-noise, Wang 2008 Bishop RMF resampling, and part-agnostic curve modifiers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

from kata.algorithms import curve, hair, surface
from kata.core.value import Geometry

if TYPE_CHECKING:
    from numpy.typing import NDArray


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

    def _eval(
        p: np.ndarray, *, seed: int, kind: Literal["perlin", "simplex", "cellular", "value"] | None
    ) -> np.ndarray:
        if kind is None:
            return curve.curl_noise_3d(p, seed=seed, frequency=2.5, octaves=2)
        return curve.curl_noise_3d(p, seed=seed, frequency=2.5, octaves=2, kind=kind)

    # Test default kind (no kind kwarg) as well as explicit "simplex".
    kinds: tuple[Literal["perlin", "simplex", "cellular", "value"] | None, ...] = (None, "simplex")
    for kind in kinds:
        a = _eval(pts, seed=17, kind=kind)
        b = _eval(pts, seed=17, kind=kind)
        c = _eval(pts, seed=99, kind=kind)
        np.testing.assert_array_equal(a, b)
        assert not np.allclose(a, c)
        assert float(np.linalg.norm(a, axis=1).max()) > 0.1

        # Continuity check: tiny 5e-6 shift must produce tiny change (no micro-steps).
        shifted = pts + np.array([5e-6, -3e-6, 4e-6], dtype=np.float32)
        a_shifted = _eval(shifted, seed=17, kind=kind)
        assert float(np.linalg.norm(a_shifted - a, axis=1).max()) < 2e-3

        # Central finite-difference divergence check.
        h = 1e-3
        max_div = 0.0
        dx = np.array([h, 0.0, 0.0], dtype=np.float32)
        dy = np.array([0.0, h, 0.0], dtype=np.float32)
        dz = np.array([0.0, 0.0, h], dtype=np.float32)
        for p in pts:
            probe = np.stack([p + dx, p - dx, p + dy, p - dy, p + dz, p - dz])
            v = _eval(probe, seed=17, kind=kind).astype(np.float64)
            div = abs((v[0, 0] - v[1, 0]) / (2 * h) + (v[2, 1] - v[3, 1]) / (2 * h) + (v[4, 2] - v[5, 2]) / (2 * h))
            max_div = max(max_div, div)
        assert max_div < 0.01

        # Unit RMS normalization check over a 3D grid.
        grid = np.stack(
            np.meshgrid(
                np.linspace(-1.0, 1.0, 10, dtype=np.float32),
                np.linspace(-1.0, 1.0, 10, dtype=np.float32),
                np.linspace(-1.0, 1.0, 10, dtype=np.float32),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        gv = _eval(grid, seed=17, kind=kind).astype(np.float64)
        rms = float(np.sqrt(np.mean(np.sum(gv * gv, axis=1))))
        assert 0.85 <= rms <= 1.15, f"expected unit RMS for kind={kind!r}, got {rms}"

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

    # P2 #14: pitch_m clamps helix angle progression at end_u (on adequately sampled spine).
    dense_base = _straight_curve(n=33)
    pitched, _ = curve.curve_helix(dense_base, radius_m=0.03, pitch_m=0.25, start_u=0.0, end_u=0.5, ramp_u=0.05)
    # Points at u >= 0.5 (indices 16..32) must keep constant lateral (X, Z) offset equal to end_u.
    xz_tail = pitched.point["position"][16:, [0, 2]]
    np.testing.assert_allclose(xz_tail, np.broadcast_to(xz_tail[0], xz_tail.shape), atol=1e-5)

    # B2: severely undersampled helix raises an actionable ValueError when auto_resample=False.
    with pytest.raises(ValueError, match="curve_resample"):
        curve.curve_helix(_straight_curve(n=12), radius_m=0.02, turns=10.0, auto_resample=False)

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


def _sphere_mesh(center: tuple[float, float, float] = (0.0, 0.0, 0.0), radius: float = 0.06) -> Geometry:
    cx, cy, cz = center
    rings, sectors = 12, 24
    pts: list[list[float]] = [[cx, cy + radius, cz]]
    for r in range(1, rings):
        theta = math.pi * r / rings
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(sectors):
            phi = 2.0 * math.pi * s / sectors
            pts.append([cx + radius * st * math.cos(phi), cy + radius * ct, cz + radius * st * math.sin(phi)])
    pts.append([cx, cy - radius, cz])
    south = len(pts) - 1
    tris: list[list[int]] = []
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([0, 1 + nxt, 1 + s])
    for r in range(1, rings - 1):
        row0 = 1 + (r - 1) * sectors
        row1 = 1 + r * sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            a, b, c, d = row0 + s, row0 + nxt, row1 + nxt, row1 + s
            tris.extend([[a, b, c], [a, c, d]])
    last_row = 1 + (rings - 2) * sectors
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([south, last_row + s, last_row + nxt])
    return Geometry.polygons(pts, tris)


def _box_mesh(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Geometry:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    pts = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]
    tris = [
        [0, 3, 2],
        [0, 2, 1],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ]
    return Geometry.polygons(pts, tris)


def test_curve_graph_attribute_carry_and_stable_point_ids() -> None:
    n = 7
    pts = np.array([[0.0, 1.0 - float(i) / (n - 1), 0.0] for i in range(n)], dtype=np.float32)
    custom_ids = [100 + 10 * i for i in range(n)]
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)
    pin = np.linspace(0.0, 1.0, n, dtype=np.float32)
    root_uv = np.tile(np.array([0.25, 0.75], dtype=np.float32), (n, 1))
    morph_delta = np.tile(np.array([0.01, -0.02, 0.03], dtype=np.float32), (n, 1))
    edge_stiff = np.linspace(0.2, 0.8, n - 1, dtype=np.float32)
    edge_tag = np.full(n - 1, 7, dtype=np.int32)

    g = Geometry.polygons(pts, [], point_ids=custom_ids).replace(
        point={
            "curve_width": np.full(n, 0.03, dtype=np.float32),
            "curve_thickness": np.full(n, 0.008, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
            "curve_pin": pin,
            "curve_root_uv": root_uv,
            "curve_structure": np.full(n, 42, dtype=np.int32),
            "curve_group": np.full(n, 5, dtype=np.int32),
            "morph/shift": morph_delta,
        },
        edge={
            "point": edges,
            "region/main": np.ones(n - 1, dtype=bool),
            "edge_stiffness": edge_stiff,
            "edge_tag": edge_tag,
        },
        whole={"deliver": False},
    )

    # Every topology-preserving curve op preserves exact stable point_ids, custom point/edge attrs, and morphs.
    preserved_outputs = [
        curve.curve_field_deform(g, wave_amplitude=0.02)[0],
        curve.curve_helix(g, radius_m=0.01, turns=1.0)[0],
        curve.curve_gather(g, center=[0.0, 0.5, 0.0], radius_m=0.01)[0],
        curve.curve_resolve_overlap(g, min_clearance_m=0.001)[0],
        curve.curve_fair(g, smooth=0.2)[0],
    ]
    for out in preserved_outputs:
        assert out.point["id"].tolist() == custom_ids
        np.testing.assert_allclose(out.point["curve_pin"], pin, atol=1e-6)
        np.testing.assert_allclose(out.point["curve_root_uv"], root_uv, atol=1e-6)
        np.testing.assert_array_equal(out.point["curve_structure"], np.full(n, 42, dtype=np.int32))
        np.testing.assert_array_equal(out.point["curve_group"], np.full(n, 5, dtype=np.int32))
        np.testing.assert_allclose(out.point["morph/shift"], morph_delta, atol=1e-6)
        np.testing.assert_allclose(out.edge["edge_stiffness"], edge_stiff, atol=1e-6)
        np.testing.assert_array_equal(out.edge["edge_tag"], edge_tag)
        assert bool(out.edge["region/main"].all())

    # Resampling interpolates continuous point attrs/morphs, keeps discrete attrs, and preserves endpoint point_ids.
    for mode in ("linear", "catmull_rom", "cubic_bspline"):
        res, _ = curve.curve_resample(g, count=13, interpolation=mode)
        assert len(res.point["id"]) == 13
        assert len(set(res.point["id"].tolist())) == 13
        assert {custom_ids[0], custom_ids[-1]} <= set(res.point["id"].tolist())
        assert float(res.point["curve_pin"].min()) >= -1e-5
        assert float(res.point["curve_pin"].max()) <= 1.0 + 1e-5
        np.testing.assert_allclose(res.point["curve_root_uv"], np.broadcast_to([0.25, 0.75], (13, 2)), atol=1e-5)
        np.testing.assert_allclose(res.point["morph/shift"], np.broadcast_to([0.01, -0.02, 0.03], (13, 3)), atol=1e-5)
        np.testing.assert_array_equal(res.point["curve_structure"], np.full(13, 42, dtype=np.int32))
        np.testing.assert_array_equal(res.edge["edge_tag"], np.full(12, 7, dtype=np.int32))

    # Spawning ops carry custom attrs & morphs too.
    sub, _ = curve.curve_sub_strands(g, count=2, seed=1)
    assert "morph/shift" in sub.point
    assert "edge_tag" in sub.edge
    np.testing.assert_allclose(
        sub.point["morph/shift"], np.broadcast_to([0.01, -0.02, 0.03], sub.point["morph/shift"].shape), atol=1e-5
    )

    bundled, _ = curve.curve_clump_bundle(g, flank_count=2, liner_count=1, detail_count=1, seed=2)
    assert "morph/shift" in bundled.point
    assert "edge_tag" in bundled.edge
    np.testing.assert_array_equal(
        bundled.point["curve_structure"], np.full(len(bundled.point["position"]), 42, dtype=np.int32)
    )


def test_curve_braid_zero_end_residual_curvature_clamp_feedins_and_new_patterns() -> None:
    spine = _straight_curve(n=17, width=0.04, thickness=0.016, region="weave")
    spine = spine.replace(
        point={
            "curve_structure": np.full(17, 9, dtype=np.int32),
            "curve_group": np.full(17, 7, dtype=np.int32),
        }
    )

    # All patterns: zero residual amplitude at end_u, strictly in_degree <= 1, thickness-aware clearance,
    # preserved input curve_group=7 & curve_structure=9, and distinct curve_member in 0..expected_strands-1.
    pattern_specs = [
        ("three_strand", 3, 3),
        ("dutch", 3, 3),
        ("fishtail", 4, 4),
        ("rope_twist", 2, 2),
        ("four_strand_flat", 4, 4),
        ("four_strand_round", 4, 4),
    ]
    for pattern, expected_strands, core_count in pattern_specs:
        braid, rep = curve.curve_braid(
            spine,
            pattern=pattern,
            crossings=4.0,
            start_u=0.05,
            end_u=0.90,
            samples=49,
            feed_pairs=0,
        )
        _assert_curve_ir_valid(braid)
        assert rep["output_strands"] == expected_strands
        assert rep["min_strand_clearance_m"] > 0.0, f"{pattern} strands penetrated: {rep}"
        assert {k for k in braid.edge if k.startswith("region/")} == {"region/weave"}
        # Strictly in_degree <= 1 across all vertices.
        in_deg = np.bincount(braid.edge["point"][:, 1], minlength=len(braid.point["position"]))
        assert int(in_deg.max()) <= 1
        # Inherited curve_structure=9 and preserved input curve_group=7 without clobbering.
        np.testing.assert_array_equal(
            braid.point["curve_structure"], np.full(len(braid.point["position"]), 9, dtype=np.int32)
        )
        np.testing.assert_array_equal(
            braid.point["curve_group"], np.full(len(braid.point["position"]), 7, dtype=np.int32)
        )
        assert set(np.unique(braid.point["curve_member"]).tolist()) == set(range(expected_strands))

        pos = braid.point["position"]
        strands = [pos[k * 49 : (k + 1) * 49] for k in range(core_count)]
        for s_pts in strands:
            tie = 0.8 * s_pts[43] + 0.2 * s_pts[44]
            np.testing.assert_allclose(tie, [0, 0.1, 0], atol=1e-6, err_msg=pattern)
            np.testing.assert_allclose(s_pts[44:, [0, 2]], 0, atol=1e-6, err_msg=pattern)
        # Strict non-zero separation in active interior across all strand pairs.
        min_dist = float("inf")
        for i in range(core_count):
            for j in range(i + 1, core_count):
                dists = np.linalg.norm(strands[i][10:36] - strands[j][10:36], axis=1)
                min_dist = min(min_dist, float(dists.min()))
        assert min_dist > 1e-3, f"{pattern} strands collided: min_dist={min_dist}"

    # French and Dutch feed-ins terminate cleanly inside the braid envelope (zero dangling tips).
    for pattern in ("french", "dutch"):
        fed, rep = curve.curve_braid(spine, pattern=pattern, crossings=5.0, samples=49, feed_pairs=3)
        _assert_curve_ir_valid(fed)
        assert rep["output_strands"] == 9
        pos = fed.point["position"]
        core_end = 3 * 49
        core_pts = pos[:core_end]
        # Walk each feed-in strand (curve_member 3..8) and check its tip sits inside the braid envelope.
        b_strands = fed.point["curve_member"]
        for sid in range(3, 9):
            f_pts = pos[b_strands == sid]
            tip = f_pts[-1]
            # Distance from feed-in tip to closest point on core strands must be small (seated inside envelope).
            nearest = float(np.linalg.norm(core_pts - tip, axis=1).min())
            assert nearest < 0.015, f"{pattern} feed-in {sid} dangled at distance {nearest}"


def test_curve_braid_sparse_spine_no_control_point_pinch() -> None:
    # A8: sparse 7-point circular arc (R=0.10m) must not pinch at original control vertices.
    sparse_n = 7
    r_arc = 0.10
    sparse_pts = [
        [r_arc * math.cos(math.pi * i / (sparse_n - 1)), r_arc * math.sin(math.pi * i / (sparse_n - 1)), 0.0]
        for i in range(sparse_n)
    ]
    sparse_arc = Geometry.polygons(sparse_pts, []).replace(
        point={
            "curve_width": np.full(sparse_n, 0.04, dtype=np.float32),
            "curve_thickness": np.full(sparse_n, 0.008, dtype=np.float32),
            "curve_twist": np.zeros(sparse_n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (sparse_n, 1)),
        },
        edge={"point": np.array([[i, i + 1] for i in range(sparse_n - 1)], dtype=np.uint32)},
        whole={"deliver": False},
    )
    sparse_braid, _ = curve.curve_braid(sparse_arc, pattern="three_strand", crossings=4.0, samples=60)
    sb_pos = sparse_braid.point["position"].astype(np.float64)
    s0, s1, s2 = sb_pos[0:60], sb_pos[60:120], sb_pos[120:180]
    # Check pair max-width span across interior stations: no control-point pinch dips.
    span_dists = np.maximum.reduce(
        [np.linalg.norm(s0 - s1, axis=1), np.linalg.norm(s1 - s2, axis=1), np.linalg.norm(s0 - s2, axis=1)]
    )[12:48]
    assert float(span_dists.min() / np.median(span_dists)) > 0.70, "sparse spine pinched at control points"

    # Curvature cusp clamp: tight circular arc with radius R=0.03m (kappa=33.3) and large requested width_m=0.06m.
    radius = 0.03
    arc_n = 33
    arc_pts = [
        [radius * math.cos(math.pi * i / (arc_n - 1)), radius * math.sin(math.pi * i / (arc_n - 1)), 0.0]
        for i in range(arc_n)
    ]
    tight_arc = Geometry.polygons(arc_pts, []).replace(
        point={
            "curve_width": np.full(arc_n, 0.04, dtype=np.float32),
            "curve_thickness": np.full(arc_n, 0.008, dtype=np.float32),
            "curve_twist": np.zeros(arc_n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (arc_n, 1)),
        },
        edge={"point": np.array([[i, i + 1] for i in range(arc_n - 1)], dtype=np.uint32)},
        whole={"deliver": False},
    )
    helix, _ = curve.curve_helix(tight_arc, turns=1, radius_m=2 * radius)
    offsets = np.linalg.norm(helix.point["position"] - tight_arc.point["position"], axis=1)
    assert 0.8 < offsets.max() / radius < 0.86
    curved_braid, _ = curve.curve_braid(
        tight_arc, pattern="three_strand", crossings=4.0, width_m=0.06, depth_m=0.02, samples=49
    )
    c_pos = curved_braid.point["position"].astype(np.float64)
    # Verify zero foldback along every strand (every consecutive segment dot with spine tangent > 0).
    for s_idx in range(3):
        s_pts = c_pos[s_idx * 49 : (s_idx + 1) * 49]
        for k in range(1, 48):
            theta = math.pi * k / 48.0
            spine_t = np.array([-math.sin(theta), math.cos(theta), 0.0])
            seg_dir = s_pts[k + 1] - s_pts[k]
            assert float(np.dot(seg_dir, spine_t)) > 0.0, f"cusp foldback on tight arc at strand {s_idx}, k={k}"


def test_curve_gather_world_plane_mixed_lengths_and_coupled_length_clearance() -> None:
    # Two long strands (y: 1.0 -> 0.2, length 0.8m) and two short strands (y: 0.7 -> 0.4, length 0.3m),
    # all passing through the same world-space cinch plane y = 0.55 at radius 0.12m.
    pts_list: list[list[float]] = []
    edges_list: list[list[int]] = []
    n_pts = 17
    specs = [
        (0.12, 0.0, 1.0, 0.2),
        (-0.12, 0.0, 1.0, 0.2),
        (0.0, 0.12, 0.7, 0.4),
        (0.0, -0.12, 0.7, 0.4),
    ]
    for idx, (rx, rz, y0, y1) in enumerate(specs):
        base = idx * n_pts
        for i in range(n_pts):
            t = i / (n_pts - 1)
            pts_list.append([rx, y0 + (y1 - y0) * t, rz])
        edges_list.extend([base + i, base + i + 1] for i in range(n_pts - 1))

    mixed = Geometry.polygons(pts_list, []).replace(
        edge={"point": np.array(edges_list, dtype=np.uint32)},
        whole={"deliver": False},
    )
    orig_pos = mixed.point["position"].astype(np.float64)
    edges_np = mixed.edge["point"].astype(np.int64)
    orig_lens = np.linalg.norm(orig_pos[edges_np[:, 1]] - orig_pos[edges_np[:, 0]], axis=1)

    gathered, rep = curve.curve_gather(
        mixed,
        center=[0.0, 0.55, 0.0],
        axis=[0.0, -1.0, 0.0],
        cinch_mode="plane",
        radius_m=0.015,
        width_before=0.12,
        width_after=0.15,
        min_clearance_m=0.02,
        preserve_length=True,
    )
    _assert_curve_ir_valid(gathered)
    assert rep["cinch_mode"] == "plane"
    assert rep["width_units"] == "m"
    np.testing.assert_allclose(rep["axis"], [0.0, -1.0, 0.0], atol=1e-6)
    pos = gathered.point["position"].astype(np.float64)

    # Every strand's vertex closest to y = 0.55 must cinch into the shared tie plane (< 0.035m radius, >= 0.014m).
    for idx in range(4):
        chain_pos = pos[idx * n_pts : (idx + 1) * n_pts]
        nearest_i = int(np.argmin(np.abs(chain_pos[:, 1] - 0.55)))
        r_tie = float(np.hypot(chain_pos[nearest_i, 0], chain_pos[nearest_i, 2]))
        assert 0.013 < r_tie < 0.035, f"strand {idx} missed world_plane cinch: r={r_tie}"

    # Coupled arc-length preservation holds strictly even with active min_clearance_m!
    new_lens = np.linalg.norm(pos[edges_np[:, 1]] - pos[edges_np[:, 0]], axis=1)
    max_rel_err = float(np.max(np.abs(new_lens - orig_lens) / np.maximum(orig_lens, 1e-9)))
    assert max_rel_err < 1e-4, f"preserve_length violated after clearance push: rel_err={max_rel_err}"


def test_curve_indent_by_collider_clearance_compression_bulge_and_length() -> None:
    backing = _box_mesh((-0.5, -0.5, -0.1), (0.5, 0.5, 0.0))
    presser = _box_mesh((-0.5, -0.08, 0.008), (0.5, 0.08, 0.025))

    n = 21
    pts = np.array([[0.0, 0.4 - 0.8 * i / (n - 1), 0.02] for i in range(n)], dtype=np.float32)
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)
    custom_ids = [500 + i for i in range(n)]
    g = Geometry.polygons(pts, [], point_ids=custom_ids).replace(
        point={
            "curve_width": np.full(n, 0.025, dtype=np.float32),
            "curve_thickness": np.full(n, 0.010, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
            "curve_structure": np.full(n, 3, dtype=np.int32),
        },
        edge={"point": edges, "region/strip": np.ones(n - 1, dtype=bool)},
        whole={"deliver": False},
    )

    out, rep = curve.curve_indent_by_collider(
        g,
        surface=backing,
        pressers=presser,
        min_surface_clearance_m=0.002,
        presser_clearance_m=0.0005,
        band_falloff_m=0.05,
        thickness_compress=0.6,
        shoulder_bulge=0.004,
        preserve_length=True,
    )
    _assert_curve_ir_valid(out)
    assert rep["indented_vertices"] >= 3
    assert rep["max_indent_m"] > 0.01
    assert rep["max_bulge_m"] > 0.002
    assert rep["min_surface_clearance_m"] >= 0.0019
    assert rep["min_thickness_ratio"] == pytest.approx(0.4, abs=0.05)

    pos = out.point["position"].astype(np.float64)
    # Contact band (middle vertex i=10 at y=0) indented below presser underside while clearing backing z>=0.002.
    assert 0.0019 <= float(pos[10, 2]) <= 0.0085
    # Thickness compressed under presser and untouched far away.
    assert float(out.point["curve_thickness"][10]) == pytest.approx(0.004, abs=5e-4)
    assert float(out.point["curve_thickness"][0]) == pytest.approx(0.010, abs=1e-4)
    # Shoulder bulge lifts vertices just outside presser band above original z=0.02.
    assert float(pos[:, 2].max()) > 0.022
    # Exact arc-length preservation and stable IDs/attrs carried through.
    orig_lens = np.linalg.norm(np.diff(pts.astype(np.float64), axis=0), axis=1)
    new_lens = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    assert float(np.max(np.abs(new_lens - orig_lens) / orig_lens)) < 1e-3
    assert out.point["id"].tolist() == custom_ids
    np.testing.assert_array_equal(out.point["curve_structure"], np.full(n, 3, dtype=np.int32))


def test_curve_wrap_surface_uniform_spacing_tuck_and_no_penetration() -> None:
    center = (0.1, 0.2, -0.05)
    radius = 0.06
    shell = _sphere_mesh(center=center, radius=radius)

    wrapped, rep = curve.curve_wrap_surface(
        shell,
        strands=8,
        turns=1.5,
        samples=32,
        clearance_m=0.002,
        width_m=0.018,
        thickness_m=0.005,
        tuck_depth_m=0.004,
        tuck_u=0.2,
    )
    _assert_curve_ir_valid(wrapped)
    assert rep["strands"] == 8
    assert rep["output_points"] == 8 * 32
    assert rep["output_edges"] == 8 * 31
    assert rep["min_surface_clearance_m"] >= 0.0019
    assert rep["min_inter_strand_distance_m"] > 0.005

    pos = wrapped.point["position"].astype(np.float64)
    c_arr = np.array(center, dtype=np.float64)
    radial_dists = np.linalg.norm(pos - c_arr, axis=1)
    # Strictly outside the target sphere (zero penetration).
    assert float(radial_dists.min()) >= radius + 0.0015

    # Tip tuck pulls tips inward by ~tuck_depth_m relative to the mid-body wrap while staying above clearance_m.
    mid_r = float(np.mean([radial_dists[k * 32 + 16] for k in range(8)]))
    tip_r = float(np.mean([radial_dists[k * 32 + 31] for k in range(8)]))
    assert mid_r - tip_r == pytest.approx(0.004, abs=0.0015)

    # Uniform angular spacing at start across the 8 strands.
    start_pts = pos[0::32] - c_arr
    angles = np.sort(np.arctan2(start_pts[:, 2], start_pts[:, 0]))
    diffs = np.diff(np.append(angles, angles[0] + 2.0 * math.pi))
    np.testing.assert_allclose(diffs, 2.0 * math.pi / 8.0, atol=1e-2)
    assert set(np.unique(wrapped.point["curve_group"]).tolist()) == set(range(8))
    np.testing.assert_array_equal(wrapped.point["curve_structure"], np.zeros(8 * 32, dtype=np.int32))


def test_p0_a4_curve_gather_zero_bundle_twist_and_p0_a3_smooth_sub_strands() -> None:
    # A4: 10 uniformly spaced strands at arbitrary phase (23 deg) gathered with min_clearance_m=0.002
    # must have 0 deg net bundle twist (not 114 deg!).
    n_strands = 10
    n_pts = 21
    phase0 = math.radians(23.0)
    pts_list: list[list[float]] = []
    edges_list: list[list[int]] = []
    for k in range(n_strands):
        ang = phase0 + 2.0 * math.pi * k / n_strands
        rx, rz = 0.08 * math.cos(ang), 0.08 * math.sin(ang)
        base = k * n_pts
        pts_list.extend([rx, 1.0 - 0.5 * i / (n_pts - 1), rz] for i in range(n_pts))
        edges_list.extend([base + i, base + i + 1] for i in range(n_pts - 1))
    bundle = Geometry.polygons(pts_list, []).replace(
        edge={"point": np.array(edges_list, dtype=np.uint32)},
        whole={"deliver": False},
    )
    gathered_zero, _ = curve.curve_gather(
        bundle,
        center=[0.0, 0.8, 0.0],
        axis=[0.0, -1.0, 0.0],
        radius_m=0.015,
        gather_u=0.4,
        min_clearance_m=0.0,
    )
    gathered, rep = curve.curve_gather(
        bundle,
        center=[0.0, 0.8, 0.0],
        axis=[0.0, -1.0, 0.0],
        radius_m=0.015,
        gather_u=0.4,
        min_clearance_m=0.002,
    )
    assert rep["width_units"] == "u"
    np.testing.assert_allclose(rep["axis"], [0.0, -1.0, 0.0], atol=1e-6)
    pos = gathered.point["position"].astype(np.float64)
    ang_deltas: list[float] = []
    for k in range(n_strands):
        root_p = pos[k * n_pts]
        cinch_p = pos[k * n_pts + 8]
        a0 = math.atan2(root_p[2], root_p[0])
        a1 = math.atan2(cinch_p[2], cinch_p[0])
        da = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
        ang_deltas.append(abs(math.degrees(da)))
    assert max(ang_deltas) < 1.0, f"curve_gather twisted bundle by up to {max(ang_deltas):.1f} deg"
    assert curve.curve_curvature(gathered)["worst_kink_deg"] == pytest.approx(
        curve.curve_curvature(gathered_zero)["worst_kink_deg"], abs=0.5
    )

    # A3: default curve_sub_strands produces smooth curves with displacement matching jitter_amplitude_m (not 4x!).
    parent = _straight_curve(n=25, width=0.04, thickness=0.008)
    sub, _ = curve.curve_sub_strands(parent, count=12, jitter_amplitude_m=0.008, seed=7)
    assert curve.curve_curvature(sub)["worst_kink_deg"] < 25.0


def test_p1_a6_zero_displacement_preserves_custom_normals_and_p2_1_indent_exit_cap() -> None:
    # A6: radial per-point normals from curve_helix must stay 0.0 deg unchanged under zero-displacement modifiers.
    helix, _ = curve.curve_helix(_straight_curve(n=33), radius_m=0.025, turns=2.0, outward_normal=True)
    orig_nrm = helix.point["curve_normal"].copy()
    for out in (
        curve.curve_field_deform(helix)[0],
        curve.curve_fair(helix, smooth=0.0)[0],
        curve.curve_resolve_overlap(helix, min_clearance_m=0.001)[0],
    ):
        dots = np.sum(out.point["curve_normal"] * orig_nrm, axis=1)
        assert float(dots.min()) > 0.999999, "zero-displacement modifier overwrote per-point curve_normal"

    # P2-1: curve_indent_by_collider with preserve_length=True keeps exit vertices outside presser.
    backing = _box_mesh((-0.5, -0.5, -0.1), (0.5, 0.5, 0.0))
    presser = _box_mesh((-0.5, -0.06, 0.006), (0.5, 0.06, 0.03))
    n = 31
    pts = np.array([[0.0, 0.3 - 0.6 * i / (n - 1), 0.028] for i in range(n)], dtype=np.float32)
    g = Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(n, 0.02, dtype=np.float32),
            "curve_thickness": np.full(n, 0.006, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
        },
        edge={"point": np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)},
        whole={"deliver": False},
    )
    indented, _ = curve.curve_indent_by_collider(
        g,
        surface=backing,
        pressers=presser,
        min_surface_clearance_m=0.001,
        presser_clearance_m=0.0005,
        thickness_compress=0.5,
        preserve_length=True,
    )
    ipos = indented.point["position"].astype(np.float64)
    # No vertex whose y lies inside the presser band [-0.06, 0.06] may sit inside presser z in [0.006, 0.03].
    in_band = np.abs(ipos[:, 1]) <= 0.059
    assert not bool(((ipos[in_band, 2] > 0.0065) & (ipos[in_band, 2] < 0.03)).any())


def test_curve_braid_assigns_fresh_structure_id_for_negative_sentinel() -> None:
    spine = _straight_curve(n=15, width=0.04, thickness=0.012)
    unassigned = spine.replace(point={"curve_structure": np.full(15, -1, dtype=np.int32)})
    braid, _ = curve.curve_braid(unassigned, pattern="three_strand", crossings=3.0, samples=33)
    np.testing.assert_array_equal(
        braid.point["curve_structure"], np.zeros(len(braid.point["position"]), dtype=np.int32)
    )


def test_curve_bundle_and_sub_strands_preserve_twist_once_and_rotating_normals() -> None:
    # 1. Parent with normal=[0, 0, 1] and twist=90 deg: children must keep untwisted normal + single twist.
    n = 17
    pts = [[0.0, 1.0 - 0.5 * i / (n - 1), 0.0] for i in range(n)]
    twisted_parent = Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(n, 0.04, dtype=np.float32),
            "curve_thickness": np.full(n, 0.006, dtype=np.float32),
            "curve_twist": np.full(n, math.pi * 0.5, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
        },
        edge={"point": np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)},
        whole={"deliver": False},
    )
    bundled, _ = curve.curve_clump_bundle(
        twisted_parent,
        flank_count=2,
        liner_count=1,
        detail_count=1,
        detail_curl_amplitude_m=0.0,
        flank_length_stagger=0.0,
        flank_phase_jitter=0.0,
        asymmetry=0.0,
    )
    b_nrm = bundled.point["curve_normal"]
    b_tw = bundled.point["curve_twist"]
    assert float(b_nrm[:, 2].min()) > 0.90, f"child curve_normal was double-twisted: {b_nrm[:, 2].min()}"
    np.testing.assert_allclose(b_tw, math.pi * 0.5, atol=1e-4)

    sub, _ = curve.curve_sub_strands(
        twisted_parent, count=2, jitter_amplitude_m=0.0, start_u_range=(0.0, 0.0), end_u_range=(1.0, 1.0)
    )
    assert float(sub.point["curve_normal"][:, 2].min()) > 0.90
    np.testing.assert_allclose(sub.point["curve_twist"], math.pi * 0.5, atol=1e-4)

    # 2. Rotating per-point curve_normal (0 -> 180 deg along shaft) must be tracked to the tip by child strands.
    rot_nrm = np.array(
        [[math.sin(math.pi * i / (n - 1)), 0.0, math.cos(math.pi * i / (n - 1))] for i in range(n)],
        dtype=np.float32,
    )
    rotating_parent = twisted_parent.replace(
        point={"curve_twist": np.zeros(n, dtype=np.float32), "curve_normal": rot_nrm}
    )
    rot_bundled, _ = curve.curve_clump_bundle(
        rotating_parent,
        flank_count=2,
        liner_count=1,
        detail_count=0,
        flank_length_stagger=0.0,
        flank_phase_jitter=0.0,
        asymmetry=0.0,
    )
    roles = rot_bundled.point["curve_bundle_role"]
    for role_code in (1, 2):
        role_nrm = rot_bundled.point["curve_normal"][roles == role_code]
        assert float(role_nrm[-1, 2]) < -0.85, f"role {role_code} tip discarded rotating normal: {role_nrm[-1]}"

    rot_sub, _ = curve.curve_sub_strands(
        rotating_parent, count=2, jitter_amplitude_m=0.0, start_u_range=(0.0, 0.0), end_u_range=(1.0, 1.0)
    )
    assert float(rot_sub.point["curve_normal"][n - 1, 2]) < -0.85


def _open_hemisphere_dome(rings: int = 8, sectors: int = 24, radius: float = 0.10) -> Geometry:
    dome_pts: list[list[float]] = [[0.0, radius, 0.0]]
    for r in range(1, rings + 1):
        phi = (math.pi * 0.5) * (r / rings)
        y = radius * math.cos(phi)
        rad = radius * math.sin(phi)
        dome_pts.extend(
            [rad * math.cos(2.0 * math.pi * s / sectors), y, rad * math.sin(2.0 * math.pi * s / sectors)]
            for s in range(sectors)
        )
    dome_tris: list[list[int]] = [[0, 1 + (s + 1) % sectors, 1 + s] for s in range(sectors)]
    for r in range(1, rings):
        row0 = 1 + (r - 1) * sectors
        row1 = 1 + r * sectors
        for s in range(sectors):
            s1 = (s + 1) % sectors
            dome_tris.extend([[row0 + s, row0 + s1, row1 + s1], [row0 + s, row1 + s1, row1 + s]])
    return Geometry.polygons(dome_pts, dome_tris)


def test_curve_indent_by_collider_respects_open_rim_without_hairpin_folds() -> None:
    # P1-4: Smooth strands draping below an open hemisphere dome under a headband presser must not
    # snap hanging tips onto the open rim or produce hairpin folds.
    radius = 0.10
    open_dome = _open_hemisphere_dome(rings=8, sectors=24, radius=radius)

    # Headband presser box pressing gently (~5 mm) into the front-upper dome band (y in [0.02, 0.05]).
    presser = _box_mesh((-0.14, 0.02, 0.106), (0.14, 0.05, 0.13))

    # Build 8 smooth strands starting on the upper dome and hanging well below the y = 0 open rim down to y = -0.18.
    n_pts = 24
    pts_list: list[list[float]] = []
    nrm_list: list[list[float]] = []
    edges_list: list[list[int]] = []
    for k in range(8):
        theta = -0.6 + 1.2 * k / 7.0
        base = len(pts_list)
        for i in range(n_pts):
            t = i / (n_pts - 1)
            if t <= 0.45:
                phi = 0.25 + (t / 0.45) * (math.pi * 0.5 - 0.25)
                r_off = radius + 0.014
                px = r_off * math.sin(phi) * math.sin(theta)
                py = r_off * math.cos(phi)
                pz = r_off * math.sin(phi) * math.cos(theta)
                nx, ny, nz = math.sin(phi) * math.sin(theta), math.cos(phi), math.sin(phi) * math.cos(theta)
            else:
                hang = (t - 0.45) / 0.55
                r_off = radius + 0.014
                px = r_off * math.sin(theta)
                py = -0.18 * hang
                pz = r_off * math.cos(theta)
                nx, ny, nz = math.sin(theta), 0.0, math.cos(theta)
            pts_list.append([px, py, pz])
            nrm_list.append([nx, ny, nz])
        edges_list.extend([base + i, base + i + 1] for i in range(n_pts - 1))

    strands = Geometry.polygons(pts_list, []).replace(
        point={
            "curve_width": np.full(len(pts_list), 0.018, dtype=np.float32),
            "curve_thickness": np.full(len(pts_list), 0.006, dtype=np.float32),
            "curve_twist": np.zeros(len(pts_list), dtype=np.float32),
            "curve_normal": np.asarray(nrm_list, dtype=np.float32),
        },
        edge={"point": np.asarray(edges_list, dtype=np.uint32)},
        whole={"deliver": False},
    )
    indented, rep = curve.curve_indent_by_collider(
        strands,
        surface=open_dome,
        pressers=presser,
        min_surface_clearance_m=0.0015,
        presser_clearance_m=0.0005,
        thickness_compress=0.45,
        preserve_length=True,
    )
    assert rep["indented_vertices"] > 0
    assert rep["min_surface_clearance_m"] >= 0.0015 - 1e-4
    curv = curve.curve_curvature(indented)
    assert curv["worst_kink_deg"] < 45.0, f"open-rim hairpin fold detected: {curv['worst_kink_deg']:.1f} deg"
    # Hanging tips well below the open rim (y < -0.12) must remain hanging below y = -0.10, never teleported to rim.
    orig_pos = strands.point["position"]
    new_pos = indented.point["position"]
    deep_hanging = orig_pos[:, 1] < -0.12
    assert bool((new_pos[deep_hanging, 1] < -0.10).all())
    assert float(np.linalg.norm(new_pos[deep_hanging] - orig_pos[deep_hanging], axis=1).max()) < 0.03


def test_curve_resolve_overlap_pinched_rigid_layer_yields_without_deadlock() -> None:
    # P2-4: Outer layer placed too close to backing surface to fit inner + outer + clearance below it.
    # Inner is pinned against backing surface, so outer must yield outward cleanly instead of deadlocking.
    backing = _box_mesh((-0.5, -0.5, -0.1), (0.5, 0.5, 0.0))
    n = 11
    ys = np.linspace(0.25, -0.25, n, dtype=np.float32)
    # Backing top is z=0. Thickness=0.006 (r=0.003), min_surface_clearance=0.002 -> inner floor z >= 0.005.
    # Outer sits at z=0.006 (leaving only 0.001m < r_in + r_out + clearance = 0.008m).
    in_pts = np.column_stack([np.zeros(n, dtype=np.float32), ys, np.full(n, 0.005, dtype=np.float32)])
    out_pts = np.column_stack([np.zeros(n, dtype=np.float32), ys, np.full(n, 0.006, dtype=np.float32)])
    pts = np.vstack([in_pts, out_pts])
    edges = np.asarray(
        [[i, i + 1] for i in range(n - 1)] + [[n + i, n + i + 1] for i in range(n - 1)],
        dtype=np.uint32,
    )
    e_inner = np.asarray([True] * (n - 1) + [False] * (n - 1), dtype=bool)
    curves = Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(2 * n, 0.02, dtype=np.float32),
            "curve_thickness": np.full(2 * n, 0.006, dtype=np.float32),
            "curve_twist": np.zeros(2 * n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (2 * n, 1)),
        },
        edge={"point": edges, "region/inner": e_inner, "region/outer": ~e_inner},
        whole={"deliver": False},
    )
    resolved, rep = curve.curve_resolve_overlap(
        curves,
        surface=backing,
        layer_order=["outer", "inner"],
        min_clearance_m=0.002,
        min_surface_clearance_m=0.002,
        radius_mode="anisotropic",
        iterations=40,
        pin_root=False,
    )
    assert rep["converged"] is True
    assert rep["overlaps_after"] == 0
    assert rep["min_surface_clearance_m"] >= 0.002 - 1e-4
    assert curve.curve_curvature(resolved)["worst_kink_deg"] < 45.0
    # Outer strand must have yielded outward (+Z) above inner strand.
    out_z = resolved.point["position"][n:, 2]
    in_z = resolved.point["position"][:n, 2]
    assert float(out_z.min()) > float(in_z.max()) + 0.007


def _closed_strand_tube_ring(
    *,
    n_strands: int = 8,
    r_inner: float = 0.115,
    r_outer: float = 0.123,
) -> Geometry:
    """Build a watertight multi-strand closed T1 hair mesh hovering outside a head sphere."""
    half_width, y_top, y_bot, n_rows = 0.014, 0.06, -0.10, 9
    pts: list[list[float]] = []
    tris: list[list[int]] = []
    for s in range(n_strands):
        theta = 2.0 * math.pi * s / n_strands
        nx, nz = math.cos(theta), math.sin(theta)
        tx, tz = -nz, nx
        base = len(pts)
        # 4-corner closed ring per row (outer-right, outer-left, inner-left, inner-right).
        for row in range(n_rows):
            t = row / (n_rows - 1)
            y = y_top + (y_bot - y_top) * t
            pts.extend(
                [
                    [r_outer * nx + half_width * tx, y, r_outer * nz + half_width * tz],
                    [r_outer * nx - half_width * tx, y, r_outer * nz - half_width * tz],
                    [r_inner * nx - half_width * tx, y, r_inner * nz - half_width * tz],
                    [r_inner * nx + half_width * tx, y, r_inner * nz + half_width * tz],
                ]
            )
        for row in range(n_rows - 1):
            r0 = base + row * 4
            r1 = base + (row + 1) * 4
            for k in range(4):
                kn = (k + 1) % 4
                tris.extend([[r0 + k, r0 + kn, r1 + kn], [r0 + k, r1 + kn, r1 + k]])
        # Cap top and bottom with outward winding.
        tris.extend([[base, base + 3, base + 2], [base, base + 2, base + 1]])
        last = base + (n_rows - 1) * 4
        tris.extend([[last, last + 1, last + 2], [last, last + 2, last + 3]])
    return Geometry.polygons(pts, tris)


def test_align_normal_multi_strand_closed_hair_preserves_corridor_roots_and_smoothness() -> None:
    head_r = 0.10
    head = _sphere_mesh((0.0, 0.0, 0.0), radius=head_r)
    t1_hair = _closed_strand_tube_ring(n_strands=8, r_inner=0.115, r_outer=0.123)

    # 6 smooth T2 curves starting at scalp (r=0.102) and running through the [0.102, 0.110] corridor.
    n_pts = 11
    pts_list: list[list[float]] = []
    edges_list: list[list[int]] = []
    for k in range(6):
        theta = 2.0 * math.pi * k / 6.0
        nx, nz = math.cos(theta), math.sin(theta)
        base = len(pts_list)
        for i in range(n_pts):
            t = i / (n_pts - 1)
            r = 0.102 + 0.007 * math.sin(math.pi * 0.5 * t)
            y = 0.04 - 0.10 * t
            pts_list.append([r * nx, y, r * nz])
        edges_list.extend([base + i, base + i + 1] for i in range(n_pts - 1))

    corridor_curves = Geometry.polygons(pts_list, []).replace(
        point={
            "curve_width": np.full(len(pts_list), 0.015, dtype=np.float32),
            "curve_thickness": np.full(len(pts_list), 0.004, dtype=np.float32),
            "curve_twist": np.zeros(len(pts_list), dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(pts_list), 1)),
        },
        edge={"point": np.asarray(edges_list, dtype=np.uint32)},
        whole={"deliver": False},
    )

    out, rep = curve.align_normal(
        corridor_curves,
        head,
        outer_shell=t1_hair,
        min_inner_clearance_m=0.002,
        max_outer_clearance_m=0.002,
    )
    _assert_curve_ir_valid(out)
    assert rep["outer_clamped"] == 0
    assert rep["mean_root_alignment_dot"] > 0.98
    pos = out.point["position"].astype(np.float64)
    orig = corridor_curves.point["position"].astype(np.float64)
    # Roots remain pinned on the scalp (never ripped outward into T1 hair tubes).
    roots = np.arange(0, len(pos), n_pts)
    np.testing.assert_allclose(pos[roots], orig[roots], atol=1e-6)
    # Every vertex stays inside the corridor between head (r=0.10) and T1 inner wall (r=0.115).
    cyl_r = np.hypot(pos[:, 0], pos[:, 2])
    assert float(cyl_r.max()) < 0.113
    assert curve.curve_curvature(out)["worst_kink_deg"] < 15.0

    # A genuine closed enclosing canopy hull (R=0.14 enclosing head R=0.10) still clamps piercing non-root vertices.
    canopy = _sphere_mesh((0.0, 0.0, 0.0), radius=0.14)
    pierce_pts = [[0.102 + 0.06 * (i / 6.0), 0.02 - 0.02 * (i / 6.0), 0.0] for i in range(7)]
    piercer = Geometry.polygons(pierce_pts, []).replace(
        edge={"point": np.array([[i, i + 1] for i in range(6)], dtype=np.uint32)},
        whole={"deliver": False},
    )
    clamped, clamped_rep = curve.align_normal(
        piercer,
        head,
        outer_shell=canopy,
        min_inner_clearance_m=0.002,
        max_outer_clearance_m=0.002,
    )
    assert clamped_rep["outer_clamped"] >= 1
    np.testing.assert_allclose(clamped.point["position"][0], piercer.point["position"][0], atol=1e-6)
    radii = np.linalg.norm(clamped.point["position"].astype(np.float64), axis=1)
    assert float(radii.max()) <= 0.14 - 0.0015


def test_curve_indent_by_collider_open_presser_above_curve_does_not_crush() -> None:
    backing = _box_mesh((-0.5, -0.5, -0.1), (0.5, 0.5, 0.0))
    # Outward-facing (+Z) open presser sheet hovering 30 mm above the curve at z = 0.05.
    open_high = Geometry.polygons(
        [[-0.5, -0.5, 0.05], [0.5, -0.5, 0.05], [0.5, 0.5, 0.05], [-0.5, 0.5, 0.05]],
        [[0, 1, 2], [0, 2, 3]],
    )
    n = 11
    pts = np.array([[0.0, 0.25 - 0.5 * i / (n - 1), 0.02] for i in range(n)], dtype=np.float32)
    g = Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(n, 0.02, dtype=np.float32),
            "curve_thickness": np.full(n, 0.006, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
        },
        edge={"point": np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)},
        whole={"deliver": False},
    )

    out, rep = curve.curve_indent_by_collider(g, surface=backing, pressers=open_high)
    assert rep["indented_vertices"] == 0
    np.testing.assert_allclose(out.point["position"], g.point["position"], atol=1e-5)
    np.testing.assert_allclose(out.point["curve_thickness"], g.point["curve_thickness"], atol=1e-5)

    # An open presser actually contacting below the curve (z = 0.01) still indents cleanly.
    open_low = Geometry.polygons(
        [[-0.5, -0.1, 0.01], [0.5, -0.1, 0.01], [0.5, 0.1, 0.01], [-0.5, 0.1, 0.01]],
        [[0, 1, 2], [0, 2, 3]],
    )
    out_low, rep_low = curve.curve_indent_by_collider(g, surface=backing, pressers=open_low)
    assert rep_low["indented_vertices"] >= 3
    assert float(out_low.point["position"][5, 2]) < 0.01


def test_curve_clump_rebinds_when_equal_size_clump_guides_are_reordered() -> None:
    def _chain(x: float, n: int = 6) -> list[list[float]]:
        return [[x, 1.0 - 0.1 * k, 0.0] for k in range(n)]

    n = 6
    # Two strands at x=-0.09 (stale guide_index=0) and x=+0.09 (stale guide_index=1).
    strands = Geometry.polygons(_chain(-0.09, n) + _chain(0.09, n), []).replace(
        point={
            "guide_index": np.array([0] * n + [1] * n, dtype=np.int32),
        },
        edge={
            "point": np.array(
                [[k, k + 1] for k in range(n - 1)] + [[n + k, n + k + 1] for k in range(n - 1)], np.uint32
            )
        },
        whole={"deliver": False},
    )
    # Swapped equal-size clump_guides: index 0 is now at x=+0.10, index 1 is at x=-0.10.
    swapped_guides = Geometry.polygons(_chain(0.10, n) + _chain(-0.10, n), []).replace(
        edge={
            "point": np.array(
                [[k, k + 1] for k in range(n - 1)] + [[n + k, n + k + 1] for k in range(n - 1)], np.uint32
            )
        },
        whole={"deliver": False},
    )

    out, rep = curve.clump(strands, clump_guides=swapped_guides, preserve_length=True)
    assert rep["used_guide_index"] is False
    pos = out.point["position"]
    # Left strand (-0.09) must clump toward -0.10 (index 1), right strand (+0.09) toward +0.10 (index 0).
    assert float(pos[n - 1, 0]) < -0.08
    assert float(pos[2 * n - 1, 0]) > 0.08
    assert int(out.point["guide_index"][0]) == 1
    assert int(out.point["guide_index"][n]) == 0

    # Partial swap (2 of 6 guides swapped) must also reject stale guide_index and never cross-bind.
    xs_6 = [-0.25, -0.15, -0.05, 0.05, 0.15, 0.25]
    strand_pts_6 = [p for x in xs_6 for p in _chain(x + 0.005, n)]
    strand_edges_6 = [[i * n + k, i * n + k + 1] for i in range(6) for k in range(n - 1)]
    guide_idx_6 = [i for i in range(6) for _ in range(n)]
    strands_6 = Geometry.polygons(strand_pts_6, []).replace(
        point={"guide_index": np.array(guide_idx_6, dtype=np.int32)},
        edge={"point": np.array(strand_edges_6, dtype=np.uint32)},
        whole={"deliver": False},
    )
    swapped_xs_6 = [xs_6[1], xs_6[0], xs_6[2], xs_6[3], xs_6[4], xs_6[5]]
    guide_pts_6 = [p for x in swapped_xs_6 for p in _chain(x, n)]
    guides_6 = Geometry.polygons(guide_pts_6, []).replace(
        edge={"point": np.array(strand_edges_6, dtype=np.uint32)},
        whole={"deliver": False},
    )
    out_6, rep_6 = curve.clump(strands_6, clump_guides=guides_6, preserve_length=True)
    assert rep_6["used_guide_index"] is False
    pos_6 = out_6.point["position"]
    for i, target_x in enumerate(xs_6):
        tip_x = float(pos_6[i * n + n - 1, 0])
        assert abs(tip_x - target_x) < 0.02, f"strand {i} cross-bound under partial swap: tip_x={tip_x} vs {target_x}"


def test_interpolate_guides_preserves_edge_regions_and_custom_point_edge_attrs() -> None:
    surf = Geometry.polygons([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], [[0, 2, 1], [0, 3, 2]])
    g0 = [[-0.2, 0.0, 0.0], [-0.2, 0.0, 0.1], [-0.2, 0.0, 0.2]]
    g1 = [[0.2, 0.0, 0.0], [0.2, 0.0, 0.1], [0.2, 0.0, 0.2]]
    guides = Geometry.polygons(g0 + g1, []).replace(
        point={
            "curve_structure": np.array([10, 10, 10, 20, 20, 20], dtype=np.int32),
            "curve_pin": np.array([0.0, 0.5, 1.0, 0.2, 0.6, 1.0], dtype=np.float32),
            "morph/shift": np.array(
                [[0.01, 0.0, 0.0]] * 3 + [[-0.01, 0.0, 0.0]] * 3,
                dtype=np.float32,
            ),
        },
        edge={
            "point": np.array([[0, 1], [1, 2], [3, 4], [4, 5]], dtype=np.uint32),
            "region/left": np.array([True, True, False, False], dtype=bool),
            "region/right": np.array([False, False, True, True], dtype=bool),
            "region/upper": np.array([True, False, True, False], dtype=bool),
            "edge_tag": np.array([101, 102, 201, 202], dtype=np.int32),
            "edge_stiffness": np.array([0.25, 0.75, 0.4, 0.8], dtype=np.float32),
        },
        whole={"deliver": False},
    )
    roots = Geometry(
        point={"id": [0, 1], "position": [[-0.18, 0.0, 0.0], [0.18, 0.0, 0.0]]},
        whole={"deliver": False},
    )

    out, rep = curve.interpolate_guides(guides, roots, surf, k=2)
    assert rep["output_curves"] == 2
    assert out.edge["region/left"].tolist() == [True, True, False, False]
    assert out.edge["region/right"].tolist() == [False, False, True, True]
    assert out.edge["region/upper"].tolist() == [True, False, True, False]
    assert out.edge["edge_tag"].tolist() == [101, 102, 201, 202]
    np.testing.assert_allclose(out.edge["edge_stiffness"], [0.25, 0.75, 0.4, 0.8], atol=1e-6)
    assert out.point["curve_structure"].tolist() == [10, 10, 10, 20, 20, 20]
    np.testing.assert_allclose(out.point["curve_pin"], [0.0, 0.5, 1.0, 0.2, 0.6, 1.0], atol=1e-5)
    np.testing.assert_allclose(out.point["morph/shift"][:3, 0], 0.01, atol=1e-6)
    np.testing.assert_allclose(out.point["morph/shift"][3:, 0], -0.01, atol=1e-6)


def test_braid_and_sub_strands_preserve_local_edge_regions_and_helix_rejects_coarse_edge() -> None:
    # 1. Spine with tip-only edge region must NOT smear across all braid or truncated sub-strand edges.
    n = 11
    pts = [[0.0, 1.0 - 0.1 * i, 0.0] for i in range(n)]
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)
    tip_mask = np.zeros(n - 1, dtype=bool)
    tip_mask[-2:] = True  # Only u in [0.8, 1.0]
    spine = Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(n, 0.02, dtype=np.float32),
            "curve_thickness": np.full(n, 0.004, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
        },
        edge={"point": edges, "region/tip": tip_mask},
        whole={"deliver": False},
    )

    braid, _ = curve.curve_braid(spine, pattern="three_strand", crossings=4.0, samples=31)
    braid_tip = braid.edge["region/tip"]
    assert 0 < int(braid_tip.sum()) < len(braid_tip) // 2, f"tip region smeared: {braid_tip.sum()}/{len(braid_tip)}"

    subs, _ = curve.curve_sub_strands(
        spine,
        count=3,
        start_u_range=(0.05, 0.10),
        end_u_range=(0.45, 0.55),
        include_parents=False,
        seed=5,
    )
    assert "region/tip" not in subs.edge or int(subs.edge["region/tip"].sum()) == 0, (
        "truncated sub-strand u<=0.55 must not inherit tip region u>=0.8"
    )

    # 2. Non-uniform spine with many tiny edges near root + one giant edge spanning 80% of length:
    # average edge count passes >= 6, yet the single coarse edge jumps > pi/3 (must raise ValueError).
    us = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 1.0]
    nu_pts = [[0.0, 1.0 - u, 0.0] for u in us]
    nu_edges = np.array([[i, i + 1] for i in range(len(us) - 1)], dtype=np.uint32)
    nu_curve = Geometry.polygons(nu_pts, []).replace(
        point={
            "curve_width": np.full(len(us), 0.02, dtype=np.float32),
            "curve_thickness": np.full(len(us), 0.005, dtype=np.float32),
            "curve_twist": np.zeros(len(us), dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(us), 1)),
        },
        edge={"point": nu_edges},
        whole={"deliver": False},
    )
    with pytest.raises(ValueError, match="phase jump"):
        curve.curve_helix(nu_curve, radius_m=0.02, turns=1.0, auto_resample=False)
    with pytest.raises(ValueError, match="phase jump"):
        curve.curve_helix(nu_curve, radius_m=0.02, pitch_m=0.8, auto_resample=False)


def test_curve_resample_max_turn_deg_u_turn_and_straight_run_budget() -> None:
    # 0.5m straight shaft ending in a tight 180-degree semicircular curl hook (radius 0.02m).
    pts: list[list[float]] = [[0.0, 0.52, 0.0], [0.0, 0.27, 0.0], [0.0, 0.02, 0.0]]
    r = 0.02
    for k in range(1, 7):
        ang = math.pi * k / 6.0
        pts.append([r * (1.0 - math.cos(ang)), 0.02 - r * math.sin(ang), 0.0])
    n = len(pts)
    hook = Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.linspace(0.015, 0.002, n, dtype=np.float32),
            "curve_thickness": np.full(n, 0.003, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
        },
        edge={"point": np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)},
        whole={"deliver": False},
    )

    # Pure max_turn_deg mode: tight 180-degree U-turn stays <= 12 deg/segment while straight shaft stays lean.
    for mode in ("catmull_rom", "cubic_bspline"):
        out, rep = curve.curve_resample(hook, max_turn_deg=12.0, interpolation=mode)
        _assert_curve_ir_valid(out)
        curv = curve.curve_curvature(out)
        assert curv["worst_kink_deg"] <= 12.05, f"{mode} exceeded max_turn_deg: {curv}"
        y = out.point["position"][:, 1]
        assert int((y > 0.15).sum()) <= 6, f"{mode} over-sampled straight shaft"
        assert int((y < 0.05).sum()) >= 12, f"{mode} under-sampled 180-deg U-turn"
        assert rep["output_points"] == len(out.point["position"])

    # Combining count + max_turn_deg enforces at least `count` samples AND bounds turn angle.
    combined, rep_c = curve.curve_resample(hook, count=10, max_turn_deg=15.0, interpolation="catmull_rom")
    assert rep_c["output_points"] >= 10
    assert curve.curve_curvature(combined)["worst_kink_deg"] <= 15.05

    # Combining step_m + max_turn_deg enforces both spatial spacing and turn-angle bound.
    stepped, _ = curve.curve_resample(hook, step_m=0.10, max_turn_deg=15.0, interpolation="catmull_rom")
    assert curve.curve_curvature(stepped)["worst_kink_deg"] <= 15.05
    e = stepped.edge["point"]
    seg_lens = np.linalg.norm(stepped.point["position"][e[:, 1]] - stepped.point["position"][e[:, 0]], axis=1)
    assert float(seg_lens.max()) <= 0.11

    for bad in (0.0, -10.0, 180.0, 220.0):
        with pytest.raises(ValueError, match="max_turn_deg"):
            curve.curve_resample(hook, max_turn_deg=bad, interpolation="catmull_rom")


def test_curve_resample_max_turn_deg_edge_cases() -> None:
    def _mk(pts: list[list[float]]) -> Geometry:
        n = len(pts)
        return Geometry.polygons(pts, []).replace(
            point={
                "curve_width": np.full(n, 0.01, dtype=np.float32),
                "curve_thickness": np.full(n, 0.003, dtype=np.float32),
                "curve_twist": np.zeros(n, dtype=np.float32),
                "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
            },
            edge={"point": np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)},
            whole={"deliver": False},
        )

    # P0 #1: large input (m >= 514) and high count (>= 1025) with max_turn_deg must not panic.
    dense_arc = _mk(
        [[0.2 * math.cos(math.pi * i / 599.0), 0.2 * math.sin(math.pi * i / 599.0), 0.0] for i in range(600)]
    )
    out_dense, _ = curve.curve_resample(dense_arc, count=1200, max_turn_deg=15.0, interpolation="catmull_rom")
    assert len(out_dense.point["position"]) >= 1200

    # P1 #2: linear mode preserves 90-degree corner exactly without slicing or placing stray samples on straight edges.
    corner = _mk([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    lin_pure, _ = curve.curve_resample(corner, max_turn_deg=30.0, interpolation="linear")
    edges = lin_pure.edge["point"]
    chain = [int(edges[0, 0]), *[int(e[1]) for e in edges]]
    np.testing.assert_allclose(
        lin_pure.point["position"][chain], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], atol=1e-5
    )
    lin_cnt, _ = curve.curve_resample(corner, count=4, max_turn_deg=30.0, interpolation="linear")
    dists = np.linalg.norm(lin_cnt.point["position"] - np.array([1.0, 0.0, 0.0]), axis=1)
    assert float(dists.min()) < 1e-5

    # P1 #3: 10-point 30-degree gentle arc with max_turn_deg=40 never collapses to a 2-point straight chord.
    arc_pts = [[math.sin((math.pi / 6.0) * i / 9.0), math.cos((math.pi / 6.0) * i / 9.0), 0.0] for i in range(10)]
    gentle_arc = _mk(arc_pts)
    for mode in ("linear", "catmull_rom", "cubic_bspline"):
        out_arc, _ = curve.curve_resample(gentle_arc, max_turn_deg=40.0, interpolation=mode)
        _assert_curve_ir_valid(out_arc)
        ae = out_arc.edge["point"]
        a_chain = [int(ae[0, 0]), *[int(e[1]) for e in ae]]
        pos = out_arc.point["position"][a_chain]
        assert len(pos) >= 4, f"{mode} collapsed 30-deg arc to {len(pos)} pts"
        # Midpoint must deviate clearly from the straight chord connecting endpoints.
        chord = pos[-1] - pos[0]
        chord /= float(np.linalg.norm(chord))
        rel = pos[1:-1] - pos[0]
        perp = np.linalg.norm(rel - np.outer(rel @ chord, chord), axis=1)
        assert float(perp.max()) > 0.015, f"{mode} flattened 30-deg arc onto chord"

    # P1 #4 & P2 #7: symmetric 180-deg hairpin with coincident apex and tiny max_turn_deg stay valid and bounded.
    hairpin = _mk([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
    out_hp, _ = curve.curve_resample(hairpin, max_turn_deg=20.0, interpolation="catmull_rom")
    assert len(out_hp.point["position"]) >= 8
    out_tiny, _ = curve.curve_resample(gentle_arc, max_turn_deg=0.01, interpolation="catmull_rom")
    assert len(out_tiny.point["position"]) <= 2048


def test_a_braid_is_as_wide_as_its_curve_and_closer_where_it_is_thinner() -> None:
    n = 41
    points = np.stack([np.zeros(n), np.linspace(0.6, 0, n), np.zeros(n)], axis=1)
    even, tapered = np.full(n, 0.03), np.linspace(0.03, 0.01, n)

    def braid(width: NDArray[Any], **options: Any) -> Geometry:  # noqa: ANN401
        spine = _straight_curve(n=n, width=0.03, thickness=0.01)
        spine = spine.replace(
            point={
                "position": points.astype(np.float32),
                "curve_width": width.astype(np.float32),
                "curve_thickness": (width / 3).astype(np.float32),
            }
        )
        woven: Geometry = curve.curve_braid(spine, taper=0.0, **options)[0]
        return woven

    def crossings(woven: Geometry) -> NDArray[Any]:
        """Heights at which the first two strands change sides, from the top down."""
        one, two = (woven.point["position"][woven.point["curve_member"] == k] for k in (0, 1))
        side = np.sign(one[:, 0] - two[:, 0])
        inside = (one[:, 1] < 0.55) & (one[:, 1] > 0.05)
        return np.asarray(one[1:, 1][(side[1:] != side[:-1]) & inside[1:]])

    spacing = -np.diff(crossings(braid(even)))
    np.testing.assert_allclose(spacing, spacing.mean(), rtol=0.2)
    assert spacing.mean() == pytest.approx(1.5 * 0.03, rel=0.1)
    closer = -np.diff(crossings(braid(tapered)))
    assert closer[-1] < 0.6 * closer[0]
    given = -np.diff(crossings(braid(tapered, crossings=20.0)))
    assert given[-1] < 0.6 * given[0]

    for width in (even, tapered):
        woven = braid(width)
        reach = np.abs(woven.point["position"][:, 0]) + woven.point["curve_width"] / 2
        for top in (0.4, 0.2):
            here = np.abs(woven.point["position"][:, 1] - top) < 0.05
            local = np.interp(top, points[::-1, 1], width[::-1])
            assert 2 * reach[here].max() == pytest.approx(1.15 * local, rel=0.2)

    # Without width_m, centerline weave amplitude scales with local curve_width; with width_m it stays constant.
    def center_ratio(woven: Geometry) -> float:
        pos = woven.point["position"]
        upper = np.abs(pos[np.abs(pos[:, 1] - 0.45) < 0.05, 0]).max()
        lower = np.abs(pos[np.abs(pos[:, 1] - 0.15) < 0.05, 0]).max()
        return float(lower / upper)

    assert center_ratio(braid(tapered)) == pytest.approx(0.015 / 0.025, rel=0.15)
    assert center_ratio(braid(tapered, width_m=0.02)) == pytest.approx(1.0, rel=0.1)


def test_curve_braid_width_m_overrides_total_width_pitch_and_strand_width() -> None:
    raw = Geometry(
        point={"id": list(range(6)), "position": [[0.0, 0.5 - 0.1 * i, 0.0] for i in range(6)]},
        edge={"point": [[i, i + 1] for i in range(5)]},
        whole={"deliver": False},
    )
    for pattern in ("three_strand", "french"):
        by_param, rep_param = curve.curve_braid(raw, pattern=pattern, width_m=0.05)
        by_attr, rep_attr = curve.curve_braid(
            raw.replace(point={"curve_width": np.full(6, 0.05, dtype=np.float32)}), pattern=pattern
        )
        assert rep_param["output_points"] == rep_attr["output_points"]
        np.testing.assert_allclose(by_param.point["position"], by_attr.point["position"], atol=1e-6)
        np.testing.assert_allclose(by_param.point["curve_width"], by_attr.point["curve_width"], atol=1e-6)

    # Large-scale 5m rope: width_m=0.5 scales crossing pitch identically to curve_width=0.5 (no 5937-pt blowup).
    rope = Geometry(
        point={"id": list(range(5)), "position": [[0.0, 5.0 - 1.25 * i, 0.0] for i in range(5)]},
        edge={"point": [[i, i + 1] for i in range(4)]},
        whole={"deliver": False},
    )
    _, rep_5m_param = curve.curve_braid(rope, width_m=0.5)
    _, rep_5m_attr = curve.curve_braid(rope.replace(point={"curve_width": np.full(5, 0.5, dtype=np.float32)}))
    assert rep_5m_param["output_points"] == rep_5m_attr["output_points"] < 400

    # Changing width_m on an authored guide rescales both crossing density and lateral span.
    authored = hair.hair_guides(guides={"b": {"points": [[0, 0.5, 0], [0, 0.25, 0], [0, 0, 0]], "width": 0.06}})
    narrow, rep_narrow = curve.curve_braid(authored, width_m=0.01)
    wide, rep_wide = curve.curve_braid(authored, width_m=0.05)
    assert rep_narrow["output_points"] > 2 * rep_wide["output_points"]
    assert float(np.ptp(narrow.point["position"][:, 0])) < 0.35 * float(np.ptp(wide.point["position"][:, 0]))

    # Narrow braids whose thickness is not reduced report negative clearance and emit an overlap warning.
    _, rep_thin_raw = curve.curve_braid(raw, width_m=0.005)
    assert rep_thin_raw["min_strand_clearance_m"] < 0.0
    assert any("overlap" in w for w in rep_thin_raw["warnings"])
    thin_guide = hair.hair_guides(guides={"b": {"points": [[0, 0.5, 0], [0, 0.25, 0], [0, 0, 0]], "width": 0.005}})
    _, rep_thin_guide = curve.curve_braid(thin_guide)
    assert rep_thin_guide["min_strand_clearance_m"] < 0.0
    assert any("overlap" in w for w in rep_thin_guide["warnings"])


def test_a_braid_along_a_strip_lies_below_its_surface() -> None:
    lines = {"a": [[-0.02, 0.4, 0], [-0.02, 0, 0]], "b": [[0.02, 0.4, 0], [0.02, 0, 0]]}
    sheet, _ = surface.surface_loft(lines, ["a", "b"], columns=8, rows=4)
    strips, _ = surface.surface_grid_curves(
        sheet, strips={"s": {"across": ["a", "b"], "root": 0}}, away_from=[0, 0, -1]
    )
    woven, _ = curve.curve_braid(strips)
    assert "curve_outside" not in woven.point
    z = woven.point["position"][:, 2]
    assert z.max() < 1e-3
    assert z.mean() == pytest.approx(-0.5 * strips.point["curve_thickness"].mean(), rel=0.2)


def test_curve_braid_narrowing_feedins_explicit_depth_and_zero_width() -> None:
    n = 41
    points = np.stack([np.zeros(n), np.linspace(0.6, 0, n), np.zeros(n)], axis=1).astype(np.float32)

    def make_spine(widths: NDArray[Any], thicknesses: NDArray[Any]) -> Geometry:
        return _straight_curve(n=n, width=0.03, thickness=0.008).replace(
            point={
                "position": points,
                "curve_width": widths.astype(np.float32),
                "curve_thickness": thicknesses.astype(np.float32),
            }
        )

    # French & Dutch feed-ins stay bounded when curve_width tapers all the way to 0.
    narrowing = make_spine(np.linspace(0.03, 0.0, n), np.linspace(0.01, 0.002, n))
    for pattern in ("french", "dutch"):
        woven, _ = curve.curve_braid(narrowing, pattern=pattern, crossings=6.0, feed_pairs=3)
        _assert_curve_ir_valid(woven)
        pos = woven.point["position"]
        assert float(np.abs(pos[:, 0]).max()) < 0.08
        assert float(np.abs(pos[:, 2]).max()) < 0.05

    # Explicit depth_m is not distorted by varying curve_width along the spine.
    varying = make_spine(np.linspace(0.04, 0.01, n), np.full(n, 0.006))
    explicit, _ = curve.curve_braid(varying, depth_m=0.008, taper=0.0)
    _assert_curve_ir_valid(explicit)
    pos = explicit.point["position"]
    for top in (0.45, 0.15):
        here = np.abs(pos[:, 1] - top) < 0.06
        assert float(np.abs(pos[here, 2]).max()) == pytest.approx(0.008, rel=0.1)

    # All-zero width spine produces finite non-collapsed weave coordinates instead of NaN.
    zero = make_spine(np.zeros(n), np.full(n, 0.004))
    woven_zero, _ = curve.curve_braid(zero, crossings=4.0)
    _assert_curve_ir_valid(woven_zero)
    assert float(np.ptp(woven_zero.point["position"][:, 1])) > 0.5
    assert float(np.abs(woven_zero.point["position"][:, 0]).max()) > 1e-3


@pytest.mark.parametrize("pattern", ["french", "dutch"])
@pytest.mark.parametrize(("samples", "start", "limit"), [(73, 0.05, 0.55), (4, 0.05, 0.10), (20, 0.45, 0.55)])
def test_braid_feeders_taper_and_land_inside_the_requested_interval(
    pattern: str, samples: int, start: float, limit: float
) -> None:
    spine = _straight_curve(n=21, width=0.036, thickness=0.010, region="braid")
    options = {"pattern": pattern, "crossings": 6.0, "width_m": 0.032, "samples": samples, "start_u": start}
    woven, report = curve.curve_braid(spine, **options, feed_pairs=3, feed_end_u=limit)
    _assert_curve_ir_valid(woven)
    assert report["output_strands"] == 9
    assert report["output_points"] - report["output_edges"] == report["output_strands"]
    assert woven.edge["region/braid"].all()
    members = woven.point["curve_member"]
    pos = woven.point["position"]
    core = pos[members < 3].reshape(3, samples, 3)
    alone, _ = curve.curve_braid(spine, **options, feed_pairs=0)
    np.testing.assert_array_equal(core.reshape(-1, 3), alone.point["position"])
    for sid in range(3, 9):
        mask = members == sid
        feeder = pos[mask]
        for name in ("curve_width", "curve_thickness"):
            sizes = woven.point[name][mask]
            assert 0.0 < sizes[0] < 0.4 * sizes.max()
        u = 1.0 - feeder[:, 1]
        assert u[0] >= start - 1e-6
        assert (np.diff(u) > 0).all()
        join = start + (limit - start) * (1 + (sid - 3) // 2) / 3
        assert u[-1] == pytest.approx(join, abs=1e-6)
        # The tip can land between two samples of the core.
        at = join * (samples - 1)
        i = int(at)
        targets = core[:, i] + (at - i) * (core[:, i + 1] - core[:, i])
        assert np.linalg.norm(targets - feeder[-1], axis=1).min() < 1e-6


@pytest.mark.parametrize("bad", [0.05, 0.02, 0.99, float("nan"), float("inf")])
def test_braid_rejects_cutoffs_outside_the_weave(bad: float) -> None:
    with pytest.raises(ValueError, match=r"feed_end_u|float"):
        curve.curve_braid(_straight_curve(), pattern="french", start_u=0.05, end_u=0.95, feed_end_u=bad)


@pytest.mark.parametrize("pattern", ["french", "dutch"])
@pytest.mark.parametrize("reverse", [False, True])
def test_feeder_roots_follow_the_side_of_the_hit_component(pattern: str, *, reverse: bool) -> None:
    spine = _straight_curve(z=0.01)
    spine = spine.replace(point={"curve_normal": -spine.point["curve_normal"]})
    box = _box_mesh((-0.2, -0.2, -0.2), (0.2, 1.2, 0.0))
    faces = box.corner["point"].reshape(-1, 3)
    if reverse:
        faces = faces[:, ::-1]
    positions = box.point["position"]
    shell = Geometry.polygons(positions, faces)
    sheet = [[0.35, -0.5, 0], [1.35, -0.5, 0], [0.35, 2.5, 0]]
    triangle = np.arange(3) + len(positions)

    def roots(guide: Geometry, surface_mesh: Geometry) -> NDArray[Any]:
        result, report = curve.curve_braid(guide, pattern=pattern, surface=surface_mesh, crossings=4.0)
        assert report["warnings"] == []
        return np.stack([result.point["position"][result.point["curve_member"] == i][0] for i in range(3, 9)])

    outside = roots(spine, shell)
    assert (outside[:, 2] > 0).all()
    assert (outside[:, 2] < 0.001).all()
    over_sheet = spine.replace(point={"position": spine.point["position"] + np.array([0.5, 0, 0], dtype=np.float32)})
    for triangles in (np.vstack([faces, triangle]), np.vstack([triangle, faces])):
        mixed = Geometry.polygons(np.vstack([positions, sheet]), triangles)
        np.testing.assert_allclose(roots(spine, mixed), outside, atol=1e-7)
        assert (roots(over_sheet, mixed)[:, 2] < 0).all()


def test_projecting_braid_feeders_onto_a_curved_surface_preserves_the_weave_and_landings() -> None:
    radius = 0.08
    dome = _sphere_mesh(center=(0.0, 0.5, 0.0), radius=radius)
    # Curved vertical spine resting just outside the +Z hemisphere of the sphere.
    angles = np.linspace(-0.35, 0.35, 11)
    arc_pts = np.stack(
        [np.zeros_like(angles), 0.5 - (radius + 0.012) * np.sin(angles), (radius + 0.012) * np.cos(angles)], axis=1
    ).astype(np.float32)
    arc_nrms = np.stack([np.zeros_like(angles), -np.sin(angles), np.cos(angles)], axis=1).astype(np.float32)
    arc_spine = _straight_curve(n=len(arc_pts)).replace(point={"position": arc_pts, "curve_normal": arc_nrms})
    flat_braid, _ = curve.curve_braid(
        arc_spine, pattern="french", crossings=4.0, width_m=0.028, feed_pairs=2, feed_end_u=0.65
    )
    surf_braid, surf_rep = curve.curve_braid(
        arc_spine, pattern="french", crossings=4.0, width_m=0.028, feed_pairs=2, feed_end_u=0.65, surface=dome
    )
    _assert_curve_ir_valid(surf_braid)
    assert surf_rep["seated"] is True
    assert surf_rep["max_surface_gap_m"] < 0.004
    center = np.array([0.0, 0.5, 0.0], dtype=np.float64)
    members = surf_braid.point["curve_member"]
    np.testing.assert_array_equal(members, flat_braid.point["curve_member"])
    flat, projected = flat_braid.point["position"], surf_braid.point["position"]
    # Core strands seat flush onto the curved dome instead of hovering at radius + 0.012.
    core_dists = np.linalg.norm(projected[members < 3] - center, axis=1)
    flat_core_dists = np.linalg.norm(flat[members < 3] - center, axis=1)
    assert float(core_dists.min()) >= radius - 1e-3
    assert float(core_dists.mean()) < float(flat_core_dists.mean()) - 0.005
    core_strands = projected[members < 3].reshape(3, -1, 3)
    for sid in range(3, 7):
        mask = members == sid
        tip = projected[mask][-1]
        # Feeder tips still land directly on the seated core weave segments.
        seg_a = core_strands[:, :-1].reshape(-1, 3)
        seg_b = core_strands[:, 1:].reshape(-1, 3)
        ab = seg_b - seg_a
        t_proj = np.clip(np.sum((tip - seg_a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-18), 0.0, 1.0)
        closest = seg_a + t_proj[:, None] * ab
        assert float(np.linalg.norm(closest - tip, axis=1).min()) < 1e-5
        distance = np.linalg.norm(projected[mask][0] - center)
        assert radius - 1e-3 < distance < radius + 1e-3
        assert abs(distance - radius) < 0.5 * abs(np.linalg.norm(flat[mask][0] - center) - radius)


@pytest.mark.parametrize("pattern", ["french", "dutch"])
@pytest.mark.parametrize("level", ["point", "edge"])
def test_unseated_feeder_roots_keep_their_positions_and_identify_their_members(pattern: str, level: str) -> None:
    def sheet(left: float, right: float) -> Geometry:
        return Geometry.polygons(
            [[left, -0.4, 0], [right, -0.4, 0], [right, 1.3, 0], [left, 1.3, 0]], [[0, 1, 2], [0, 2, 3]]
        )

    spine = _straight_curve(z=0.015)
    count = len(spine.point["id"]) if level == "point" else len(spine.edge["point"])
    spine = spine.replace(**{level: {"curve_structure": np.full(count, 42, dtype=np.int32)}})
    options = {"pattern": pattern, "crossings": 6.0, "width_m": 0.032, "feed_end_u": 0.5}
    free, report = curve.curve_braid(spine, **options)
    assert report["warnings"] == []
    for left, right in [(-0.01, 0.01), (-0.01, 0.4), (-0.4, 0.4)]:
        seated, report = curve.curve_braid(spine, surface=sheet(left, right), **options)
        missed = []
        for member in range(3, 9):
            mask = free.point["curve_member"] == member
            root = free.point["position"][mask][0]
            actual = seated.point["position"][mask][0]
            if left <= root[0] <= right:
                assert actual[2] == pytest.approx(0.5 * seated.point["curve_thickness"][mask][0])
            else:
                np.testing.assert_array_equal(actual, root)
                missed.append(member)
        assert len(report["warnings"]) == len(missed)
        for message, member in zip(report["warnings"], missed, strict=True):
            assert f"curve_structure 42, curve_member {member}" in message
            assert "unseated" in message
            assert "extend" in message
            assert "width_m" in message


@pytest.mark.parametrize("pattern", ["french", "dutch"])
@pytest.mark.parametrize(
    ("outline", "triangles"),
    [
        (
            [[-0.21, -0.4], [0.21, -0.4], [0.21, 0.7], [0.03, 0.7], [0.03, 1.2], [-0.21, 1.2]],
            [[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]],
        ),
        ([[0.01, 0.4], [0.21, 0.7], [0.03, 0.7], [0.01, 1.2]], [[0, 1, 2], [0, 2, 3]]),
    ],
)
def test_braid_respects_a_concave_rim_from_every_corner(
    pattern: str, outline: list[list[float]], triangles: list[list[int]]
) -> None:
    spine = _straight_curve(z=0.015)
    spine = spine.replace(point={"curve_normal": -spine.point["curve_normal"]})
    options = {"pattern": pattern, "crossings": 6.0, "width_m": 0.10, "feed_end_u": 0.5}
    points = [[x, y, 0.0] for x, y in outline]
    reference, expected = curve.curve_braid(spine, surface=Geometry.polygons(points, triangles), **options)
    assert any("curve_member 3 " in w for w in expected["warnings"])
    assert any("curve_member 5 " in w for w in expected["warnings"])
    for direction in (1, -1):
        for start in range(len(points)):
            order = np.roll(np.arange(len(points))[::direction], start)
            sheet = Geometry.polygons(points, order, len(points))
            actual, report = curve.curve_braid(spine, surface=sheet, **options)
            assert report["warnings"] == expected["warnings"]
            if start == 0:
                first = actual
                np.testing.assert_allclose(first.point["position"], reference.point["position"], atol=2e-7, rtol=0)
            else:
                np.testing.assert_array_equal(actual.point["position"], first.point["position"])
                np.testing.assert_array_equal(actual.point["curve_normal"], first.point["curve_normal"])


@pytest.mark.parametrize("pattern", ["french", "dutch"])
@pytest.mark.parametrize("angle", [0.0, 35.0])
def test_degenerate_triangles_cannot_capture_braid_roots_or_open_a_closed_box(pattern: str, angle: float) -> None:
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    spine = _straight_curve(z=0.015)
    spine = spine.replace(
        point={"position": spine.point["position"] @ rotation, "curve_normal": -spine.point["curve_normal"] @ rotation}
    )
    options = {"pattern": pattern, "crossings": 6.0, "width_m": 0.032, "feed_end_u": 0.5}
    box = _box_mesh((-0.3, -0.4, -0.15), (0.3, 1.3, 0.0))
    a, b = box.point["position"][:2]
    positions = box.point["position"] @ rotation
    reference, expected = curve.curve_braid(spine, surface=box.replace(point={"position": positions}), **options)
    for original in ([[0.065, 0.95, 0.015]] * 3, [a, (a + b) / 2, b]):
        triangle = np.asarray(original) @ rotation
        unusable = Geometry.polygons(triangle, [0, 1, 2])
        with pytest.raises(ValueError, match="nonzero area"):
            curve.curve_braid(spine, surface=unusable, **options)
        extra = len(positions) + np.arange(3)
        for corners in (np.r_[box.corner["point"], extra], np.r_[extra, box.corner["point"]]):
            surface_mesh = Geometry.polygons(np.vstack([positions, triangle]), corners)
            result, report = curve.curve_braid(spine, surface=surface_mesh, **options)
            assert report == expected
            np.testing.assert_array_equal(result.point["position"], reference.point["position"])


def test_self_crossing_braid_surface_names_the_polygon() -> None:
    bow = Geometry.polygons([[-1, 0, 0], [1, 1, 0], [-1, 1, 0], [1, 0, 0]], [0, 1, 2, 3], 4)
    with pytest.raises(ValueError, match=r"polygon 0.*(simple|cross)"):
        curve.curve_braid(_straight_curve(), pattern="french", surface=bow)


@pytest.mark.parametrize("delta", [1e-9, 2.5e-9, 1e-8])
def test_braid_feeders_keep_the_guide_side_over_a_tiny_interval(delta: float) -> None:
    spine = _straight_curve(z=0.01)
    spine = spine.replace(point={"curve_normal": -spine.point["curve_normal"]})
    sheet = Geometry.polygons([[-1, -1, 0], [1, -1, 0], [1, 2, 0], [-1, 2, 0]], [0, 1, 2, 3], 4)
    braid, report = curve.curve_braid(spine, pattern="dutch", surface=sheet, crossings=4.0, feed_end_u=0.05 + delta)
    assert report["warnings"] == []
    for member in range(3, 9):
        assert braid.point["position"][braid.point["curve_member"] == member][0, 2] < 0


@pytest.mark.parametrize("modifier", ["gather", "helix"])
def test_curve_selection_and_reflection(modifier: str) -> None:
    points = [[0.1 + i * 0.002, 1 - i * 0.02, 0.03] for i in range(21)]
    guides = hair.hair_guides(guides={"side.L": {"points": points, "normal": [0, 0, 1]}}, mirror=True)
    guides = guides.replace(point={"id": np.arange(100, 142, dtype=np.uint64)})
    original = guides.point["position"]
    left, right = (np.unique(guides.edge["point"][guides.edge[f"region/side.{side}"]]) for side in ("L", "R"))

    def modify(**selection: object) -> Geometry:
        result: Geometry
        if modifier == "helix":
            result, _ = curve.curve_helix(guides, phase_deg=17, spatial_phase=5, **selection)
        else:
            result, _ = curve.curve_gather(
                guides, center=[0.07, 0.8, 0], axis=[0.1, -1, 0], min_clearance_m=0.02, **selection
            )
        return result

    mirrored = modify(mirror=True)
    for column in ("position", "curve_normal"):
        values = mirrored.point[column]
        np.testing.assert_allclose(values[right], values[left] * [-1, 1, 1], atol=1e-6)
    assert np.max(np.abs(mirrored.point["position"][left] - original[left])) > 0.01
    for scoped in (modify(region="side.L"), modify(ids=guides.point["id"][left])):
        np.testing.assert_array_equal(scoped.point["position"][right], original[right])
        np.testing.assert_allclose(scoped.point["position"][left], mirrored.point["position"][left], atol=1e-6)
        np.testing.assert_array_equal(scoped.point["id"], guides.point["id"])
    with pytest.raises(ValueError, match="at most one"):
        modify(ids=[101], region="side.L")


def test_plane_cinch_ties_mixed_lengths_at_the_same_height() -> None:
    guides = hair.hair_guides(
        guides={
            "a": {"points": [[0.1, 1, 0], [0.1, 0.6, 0], [0.1, 0.2, 0]]},
            "b": {"points": [[-0.1, 0.7, 0], [-0.1, 0.6, 0], [-0.1, 0, 0]]},
        }
    )
    tied, _ = curve.curve_gather(
        guides,
        center=[0, 0.6, 0],
        axis=[0, -2, 0],
        cinch_mode="plane",
        radius_m=0,
        width_before=0.05,
        width_after=0.05,
        preserve_length=False,
    )
    np.testing.assert_allclose(tied.point["position"][[1, 4]], [[0, 0.6, 0]] * 2, atol=1e-6)


@pytest.mark.parametrize("roots", [(-0.002, 0.002), (0.04, 0.0401)])
def test_gather_clearance_and_rest_lengths_hold_together(roots: tuple[float, float]) -> None:
    guides = hair.hair_guides(
        guides={str(i): {"points": [[x, 1 - k * 0.01, 0] for k in range(101)]} for i, x in enumerate(roots)}
    )
    tied, _ = curve.curve_gather(
        guides,
        center=[0, 0.5, 0],
        axis=[0, -1, 0],
        radius_m=0,
        gather_u=0.5,
        min_clearance_m=0.04,
        preserve_length=True,
    )
    positions = tied.point["position"]
    assert np.linalg.norm(positions[50] - positions[151]) >= 0.04 - 1e-6
    edges = tied.edge["point"]
    lengths = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
    np.testing.assert_allclose(lengths, 0.01, atol=1e-6)
