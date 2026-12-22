"""Tests for multi-blade curve clump bundle expansion and layered curve overlap clearance."""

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
    thickness: float = 0.006,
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


def _collect_region_names(items: list[tuple[Geometry, str | None]]) -> list[str]:
    names = {k for g, _ in items for k in g.edge if k.startswith("region/")}
    names |= {f"region/{extra}" for _, extra in items if extra is not None}
    return sorted(names)


def _merge_curves(items: list[tuple[Geometry, str | None]]) -> Geometry:
    pts_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    th_list: list[np.ndarray] = []
    tw_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    edges_list: list[np.ndarray] = []
    region_masks: dict[str, list[np.ndarray]] = {k: [] for k in _collect_region_names(items)}
    offset = 0
    for g, extra_region in items:
        n = len(g.point["position"])
        e = len(g.edge["point"])
        pts_list.append(np.asarray(g.point["position"], dtype=np.float32))
        w_list.append(np.asarray(g.point["curve_width"], dtype=np.float32))
        th_list.append(np.asarray(g.point["curve_thickness"], dtype=np.float32))
        tw_list.append(np.asarray(g.point["curve_twist"], dtype=np.float32))
        nrm_list.append(np.asarray(g.point["curve_normal"], dtype=np.float32))
        edges_list.append(np.asarray(g.edge["point"], dtype=np.uint32) + offset)
        extra_key = None if extra_region is None else f"region/{extra_region}"
        for k, chunks in region_masks.items():
            if k == extra_key:
                chunks.append(np.ones(e, dtype=bool))
            elif k in g.edge:
                chunks.append(np.asarray(g.edge[k], dtype=bool))
            else:
                chunks.append(np.zeros(e, dtype=bool))
        offset += n

    edge_table: dict[str, object] = {"point": np.concatenate(edges_list, axis=0)}
    for k, chunks in region_masks.items():
        mask = np.concatenate(chunks, axis=0)
        if bool(mask.any()):
            edge_table[k] = mask

    return Geometry.polygons(np.concatenate(pts_list, axis=0), []).replace(
        point={
            "curve_width": np.concatenate(w_list, axis=0),
            "curve_thickness": np.concatenate(th_list, axis=0),
            "curve_twist": np.concatenate(tw_list, axis=0),
            "curve_normal": np.concatenate(nrm_list, axis=0),
        },
        edge=edge_table,
        whole={"deliver": False},
    )


def _edge_lengths(g: Geometry) -> np.ndarray:
    pos = np.asarray(g.point["position"], dtype=np.float64)
    edges = np.asarray(g.edge["point"], dtype=np.int64)
    return np.linalg.norm(pos[edges[:, 1]] - pos[edges[:, 0]], axis=1)


def _extract_chains_by_region(g: Geometry, region_key: str) -> list[np.ndarray]:
    edges = np.asarray(g.edge["point"], dtype=np.int64)
    mask = np.asarray(g.edge[region_key], dtype=bool)
    pos = np.asarray(g.point["position"], dtype=np.float64)
    sub_edges = edges[mask]
    out_map: dict[int, int] = {int(u): int(v) for u, v in sub_edges}
    in_set = {int(v) for _, v in sub_edges}
    roots = sorted(int(u) for u, _ in sub_edges if int(u) not in in_set)
    chains: list[np.ndarray] = []
    for r in roots:
        verts = [r]
        cur = r
        while cur in out_map:
            cur = out_map[cur]
            verts.append(cur)
        chains.append(pos[verts])
    return chains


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


def test_curve_clump_bundle_roles_regions_convergence_recession_and_wisps() -> None:
    # Single parent chain with distinct upper/lower edge regions so per-edge inheritance is verified.
    n = 11
    pts = np.array([[0.0, 1.0 - float(i) / (n - 1), 0.0] for i in range(n)], dtype=np.float32)
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)
    parent = Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(n, 0.04, dtype=np.float32),
            "curve_thickness": np.full(n, 0.008, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
        },
        edge={
            "point": edges,
            "region/upper": np.array([i < 5 for i in range(n - 1)], dtype=bool),
            "region/lower": np.array([i >= 5 for i in range(n - 1)], dtype=bool),
        },
        whole={"deliver": False},
    )

    out, rep = curve.curve_clump_bundle(
        parent,
        flank_count=2,
        flank_spread_scale=0.8,
        flank_width_scale=0.6,
        flank_length_stagger=0.18,
        flank_phase_jitter=0.2,
        flank_tip_splay=0.4,
        liner_count=1,
        liner_offset_m=0.01,
        wisp_count=2,
        wisp_curl_amplitude_m=0.012,
        wisp_curl_frequency=5.0,
        asymmetry=0.25,
        seed=13,
    )
    _assert_curve_ir_valid(out)
    assert rep["parent_segments"] == 1
    assert rep["lead_strands"] == 1
    assert rep["flank_strands"] == 2
    assert rep["liner_strands"] == 1
    assert rep["wisp_strands"] == 2

    # All four bundle regions and both parent regions are present and disjoint across bundle roles.
    role_keys = ["region/bundle_lead", "region/bundle_flank", "region/bundle_liner", "region/bundle_wisp"]
    assert set(role_keys) <= set(out.edge.keys())
    assert {"region/upper", "region/lower"} <= set(out.edge.keys())
    role_sum = sum(np.asarray(out.edge[k], dtype=np.int32) for k in role_keys)
    np.testing.assert_array_equal(role_sum, np.ones(len(out.edge["point"]), dtype=np.int32))
    # Parent upper/lower regions stay localized (not smeared to all True).
    assert not bool(out.edge["region/upper"].all())
    assert not bool(out.edge["region/lower"].all())

    # All flanking, liner, and wisp blades converge cleanly to parent root u = 0.
    root_pos = np.array([0.0, 1.0, 0.0])
    for role in role_keys:
        chains = _extract_chains_by_region(out, role)
        assert len(chains) >= 1
        for ch in chains:
            np.testing.assert_allclose(ch[0], root_pos, atol=1e-5)

    # Flanks fan laterally to both sides, splay wider at tips, and stagger length shorter than lead.
    flanks = _extract_chains_by_region(out, "region/bundle_flank")
    assert len(flanks) == 2
    mid_xs = [float(ch[len(ch) // 2, 0]) for ch in flanks]
    tip_xs = [float(ch[-1, 0]) for ch in flanks]
    assert min(mid_xs) < -0.01
    assert max(mid_xs) > 0.01
    assert abs(tip_xs[0]) > abs(mid_xs[0])
    assert abs(tip_xs[1]) > abs(mid_xs[1])
    # Length stagger keeps flanks ending above y = 0.0 (lead tip).
    assert all(float(ch[-1, 1]) > 0.02 for ch in flanks)

    # Recessed inner liner sits behind lead along -curve_normal (-Z) by liner_offset_m at mid-shaft.
    liners = _extract_chains_by_region(out, "region/bundle_liner")
    assert len(liners) == 1
    assert float(liners[0][len(liners[0]) // 2, 2]) == pytest.approx(-0.01, abs=1e-4)

    # Outer curl wisps displace from straight parent and carry finer widths.
    wisps = _extract_chains_by_region(out, "region/bundle_wisp")
    assert len(wisps) == 2
    assert any(float(np.linalg.norm(ch[-1, [0, 2]])) > 0.015 for ch in wisps)


def test_curve_clump_bundle_symmetry_asymmetry_seed_and_branched_tree() -> None:
    parent = _straight_curve(n=11, width=0.04, thickness=0.008)

    # Exact bilateral symmetry when asymmetry=0 and flank_phase_jitter=0.
    sym, _ = curve.curve_clump_bundle(
        parent,
        flank_count=2,
        flank_phase_jitter=0.0,
        asymmetry=0.0,
        liner_count=0,
        wisp_count=0,
        seed=5,
    )
    sym_flanks = _extract_chains_by_region(sym, "region/bundle_flank")
    assert len(sym_flanks) == 2
    np.testing.assert_allclose(sym_flanks[0][:, 0], -sym_flanks[1][:, 0], atol=1e-5)
    np.testing.assert_allclose(sym_flanks[0][:, 1:], sym_flanks[1][:, 1:], atol=1e-5)

    # Nonzero asymmetry reliably breaks bilateral symmetry.
    asym, _ = curve.curve_clump_bundle(
        parent,
        flank_count=2,
        flank_phase_jitter=0.0,
        asymmetry=0.8,
        liner_count=0,
        wisp_count=0,
        seed=5,
    )
    asym_flanks = _extract_chains_by_region(asym, "region/bundle_flank")
    assert float(np.abs(asym_flanks[0][:, 0] + asym_flanks[1][:, 0]).max()) > 2e-3

    # Deterministic across identical seeds and distinct across different seeds.
    a, _ = curve.curve_clump_bundle(parent, seed=42)
    b, _ = curve.curve_clump_bundle(parent, seed=42)
    c, _ = curve.curve_clump_bundle(parent, seed=99)
    np.testing.assert_array_equal(a.point["position"], b.point["position"])
    assert not np.allclose(a.point["position"], c.point["position"])

    # Branched directed tree expands every maximal segment while keeping lead junction intact.
    pts = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.7, 0.0],
            [0.0, 0.4, 0.0],
            [-0.1, 0.2, 0.0],
            [-0.16, 0.0, 0.0],
            [0.1, 0.2, 0.0],
            [0.16, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    tree = Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(len(pts), 0.03, dtype=np.float32),
            "curve_thickness": np.full(len(pts), 0.006, dtype=np.float32),
            "curve_twist": np.zeros(len(pts), dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(pts), 1)),
        },
        edge={"point": np.array([[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]], dtype=np.uint32)},
        whole={"deliver": False},
    )
    tree_out, tree_rep = curve.curve_clump_bundle(tree, flank_count=2, liner_count=1, wisp_count=1, seed=3)
    _assert_curve_ir_valid(tree_out)
    assert tree_rep["parent_segments"] == 3
    assert tree_rep["flank_strands"] == 6
    assert tree_rep["liner_strands"] == 3
    assert tree_rep["wisp_strands"] == 3

    # Validation errors.
    with pytest.raises(ValueError, match="bundle must enable"):
        curve.curve_clump_bundle(parent, include_lead=False, flank_count=0, liner_count=0, wisp_count=0)
    with pytest.raises(ValueError, match="flank_length_stagger"):
        curve.curve_clump_bundle(parent, flank_length_stagger=0.95)
    with pytest.raises(ValueError, match="asymmetry"):
        curve.curve_clump_bundle(parent, asymmetry=1.5)


def test_curve_resolve_overlap_same_layer_50_50_and_layer_priority() -> None:
    # Two parallel curves overlapping in Z (thickness=0.01 -> min_dist = 0.01 + 0.002 = 0.012 > gap 0.004).
    c_outer = _straight_curve(x=0.0, z=0.004, n=11, thickness=0.01, region="outer")
    c_inner = _straight_curve(x=0.0, z=0.0, n=11, thickness=0.01, region="inner")
    pair = _merge_curves([(c_outer, None), (c_inner, None)])

    # Same layer (no layer_order): symmetric 50/50 push away from midpoint z = 0.002.
    same, rep_same = curve.curve_resolve_overlap(pair, min_clearance_m=0.002, iterations=32)
    _assert_curve_ir_valid(same)
    assert rep_same["overlaps_before"] > 0
    assert rep_same["overlaps_after"] == 0
    assert rep_same["converged"] is True
    assert rep_same["max_push_m"] > 0.002
    pos_same = np.asarray(same.point["position"], dtype=np.float64)
    # Roots pinned exactly at u = 0.
    np.testing.assert_allclose(pos_same[0], pair.point["position"][0], atol=1e-6)
    np.testing.assert_allclose(pos_same[11], pair.point["position"][11], atol=1e-6)
    # Mid-shaft vertices displaced symmetrically by equal magnitude in opposite Z directions.
    dz_a = float(pos_same[5, 2] - pair.point["position"][5, 2])
    dz_b = float(pos_same[16, 2] - pair.point["position"][16, 2])
    assert dz_a > 0.003
    assert dz_b < -0.003
    assert dz_a == pytest.approx(-dz_b, abs=2e-4)

    # Layer priority: outer layer stays fixed, inner layer takes 100% of the push.
    layered, rep_lay = curve.curve_resolve_overlap(
        pair,
        min_clearance_m=0.002,
        layer_order=["outer", "inner"],
        iterations=32,
    )
    _assert_curve_ir_valid(layered)
    assert rep_lay["overlaps_after"] == 0
    assert rep_lay["converged"] is True
    pos_lay = np.asarray(layered.point["position"], dtype=np.float64)
    np.testing.assert_allclose(pos_lay[:11], pair.point["position"][:11], atol=1e-6)
    assert float(pos_lay[16, 2]) <= 0.004 - 0.012 + 2e-4

    # Arc length preserved strictly within 1%.
    orig_len = _edge_lengths(pair)
    new_len = _edge_lengths(layered)
    rel_drift = np.max(np.abs(new_len - orig_len) / np.maximum(orig_len, 1e-9))
    assert float(rel_drift) < 0.01

    # Coincident curves with layer priority push inner layer cleanly along -outer_normal (-Z).
    coinc = _merge_curves(
        [
            (_straight_curve(x=0.0, z=0.0, n=9, thickness=0.008), "top_layer"),
            (_straight_curve(x=0.0, z=0.0, n=9, thickness=0.008), "under_layer"),
        ]
    )
    resolved_coinc, rep_coinc = curve.curve_resolve_overlap(
        coinc,
        min_clearance_m=0.002,
        layer_order=["region/top_layer", "region/under_layer"],
        iterations=32,
    )
    assert rep_coinc["converged"] is True
    pos_c = np.asarray(resolved_coinc.point["position"], dtype=np.float64)
    np.testing.assert_allclose(pos_c[:9], coinc.point["position"][:9], atol=1e-6)
    assert float(pos_c[13, 2]) < -0.009


def test_curve_resolve_overlap_radius_modes_adjacent_skip_and_validation() -> None:
    # Two curves side-by-side in X separated by 0.016m, width=0.03, thickness=0.004.
    # In thickness mode (target = 0.004 + 0.001 = 0.005 < 0.016): zero overlaps.
    # In width or anisotropic mode (target = 0.03 + 0.001 = 0.031 > 0.016): overlaps detected and resolved.
    side_pair = _merge_curves(
        [
            (_straight_curve(x=-0.008, z=0.0, n=9, width=0.03, thickness=0.004), None),
            (_straight_curve(x=0.008, z=0.0, n=9, width=0.03, thickness=0.004), None),
        ]
    )
    _, rep_th = curve.curve_resolve_overlap(side_pair, min_clearance_m=0.001, radius_mode="thickness")
    assert rep_th["overlaps_before"] == 0
    assert rep_th["iterations"] == 0

    for mode in ("width", "anisotropic"):
        out_m, rep_m = curve.curve_resolve_overlap(side_pair, min_clearance_m=0.001, radius_mode=mode, iterations=32)
        _assert_curve_ir_valid(out_m)
        assert rep_m["overlaps_before"] > 0
        assert rep_m["overlaps_after"] == 0
        assert rep_m["converged"] is True

    # Single sharply curved chain has zero false positives on adjacent intra-chain segments.
    single = _straight_curve(n=15, width=0.03, thickness=0.02)
    _, rep_single = curve.curve_resolve_overlap(single, min_clearance_m=0.005, adjacent_skip=2)
    assert rep_single["overlaps_before"] == 0

    # Validation errors.
    with pytest.raises(ValueError, match="radius_mode"):
        curve.curve_resolve_overlap(side_pair, radius_mode="invalid")
    with pytest.raises(ValueError, match="iterations"):
        curve.curve_resolve_overlap(side_pair, iterations=0)
    with pytest.raises(ValueError, match="min_clearance_m"):
        curve.curve_resolve_overlap(side_pair, min_clearance_m=-0.01)
    with pytest.raises(ValueError, match="stiffness"):
        curve.curve_resolve_overlap(side_pair, stiffness=0.0)


def test_dense_200_plus_curve_bundle_and_layered_clearance_deterministic() -> None:
    # Build 50 guide chains arranged around a cylindrical crown arc -> expand via clump_bundle into 250 curves!
    guides: list[tuple[Geometry, str | None]] = []
    n_guides = 50
    for i in range(n_guides):
        theta = 2.0 * math.pi * i / n_guides
        r = 0.11 + 0.002 * (i % 3)
        x = r * math.cos(theta)
        z = r * math.sin(theta)
        g = _straight_curve(x=x, z=z, n=9, width=0.024, thickness=0.005)
        # Orient curve_normal radially outward from Y axis.
        outward = np.array([math.cos(theta), 0.0, math.sin(theta)], dtype=np.float32)
        g = g.replace(point={"curve_normal": np.tile(outward, (9, 1))})
        guides.append((g, "crown_ring"))

    merged_guides = _merge_curves(guides)
    bundled, b_rep = curve.curve_clump_bundle(
        merged_guides,
        flank_count=2,
        liner_count=1,
        wisp_count=1,
        liner_offset_m=0.004,
        wisp_curl_amplitude_m=0.006,
        seed=21,
    )
    total_strands = b_rep["lead_strands"] + b_rep["flank_strands"] + b_rep["liner_strands"] + b_rep["wisp_strands"]
    assert total_strands == 250
    _assert_curve_ir_valid(bundled)

    # Resolve overlaps across all 250 dense curves with layered priority (lead > flank > wisp > liner).
    resolved_a, rep_a = curve.curve_resolve_overlap(
        bundled,
        min_clearance_m=0.001,
        layer_order=["bundle_lead", "bundle_flank", "bundle_wisp", "bundle_liner"],
        radius_mode="thickness",
        iterations=24,
    )
    resolved_b, rep_b = curve.curve_resolve_overlap(
        bundled,
        min_clearance_m=0.001,
        layer_order=["bundle_lead", "bundle_flank", "bundle_wisp", "bundle_liner"],
        radius_mode="thickness",
        iterations=24,
    )
    _assert_curve_ir_valid(resolved_a)
    # Strict determinism across repeated runs.
    np.testing.assert_array_equal(resolved_a.point["position"], resolved_b.point["position"])
    assert rep_a == rep_b
    assert rep_a["overlaps_before"] > 0
    assert rep_a["overlaps_after"] < rep_a["overlaps_before"]
    assert rep_a["max_penetration_after_m"] < rep_a["max_penetration_before_m"]

    # Arc-length drift strictly < 1% across all 2000 edges.
    orig_len = _edge_lengths(bundled)
    new_len = _edge_lengths(resolved_a)
    max_rel_drift = float(np.max(np.abs(new_len - orig_len) / np.maximum(orig_len, 1e-9)))
    assert max_rel_drift < 0.01

    # Every root vertex (in-degree == 0) remains strictly pinned.
    edges = np.asarray(bundled.edge["point"], dtype=np.int64)
    in_deg = np.bincount(edges[:, 1], minlength=len(bundled.point["position"]))
    roots = np.where(in_deg == 0)[0]
    np.testing.assert_allclose(resolved_a.point["position"][roots], bundled.point["position"][roots], atol=1e-6)


def test_curve_clump_bundle_rebundle_tiers_negative_and_zero_length() -> None:
    parent = _straight_curve(n=9, width=0.04, thickness=0.008, region="guide")

    # Re-bundling an already-bundled curve keeps bundle role tags strictly disjoint while keeping parent regions.
    first, _ = curve.curve_clump_bundle(parent, flank_count=1, liner_count=1, wisp_count=1, seed=3)
    second, _ = curve.curve_clump_bundle(first, flank_count=1, liner_count=0, wisp_count=0, include_lead=True, seed=4)
    role_keys = [k for k in second.edge if k.startswith("region/bundle_")]
    role_sum = sum(np.asarray(second.edge[k], dtype=np.int32) for k in role_keys)
    np.testing.assert_array_equal(role_sum, np.ones(len(second.edge["point"]), dtype=np.int32))
    assert "region/guide" in second.edge
    assert bool(second.edge["region/guide"].all())

    # Multi-tier flanks (flank_count=6 -> 3 tiers) strictly narrow outer tiers relative to inner tiers.
    tiered, _ = curve.curve_clump_bundle(
        parent,
        flank_count=6,
        flank_width_scale=0.6,
        flank_phase_jitter=0.0,
        asymmetry=0.0,
        liner_count=0,
        wisp_count=0,
        include_lead=False,
        seed=1,
    )
    mid_widths = [float(tiered.point["curve_width"][k * 9 + 4]) for k in range(6)]
    assert mid_widths[0] == pytest.approx(mid_widths[1], abs=1e-6)
    assert mid_widths[2] == pytest.approx(mid_widths[3], abs=1e-6)
    assert mid_widths[4] == pytest.approx(mid_widths[5], abs=1e-6)
    assert mid_widths[0] > mid_widths[2] > mid_widths[4]

    # Negative curve_width and curve_thickness are rejected explicitly.
    neg_w = parent.replace(point={"curve_width": np.full(9, -0.02, dtype=np.float32)})
    neg_th = parent.replace(point={"curve_thickness": np.full(9, -0.006, dtype=np.float32)})
    with pytest.raises(ValueError, match="curve_width"):
        curve.curve_clump_bundle(neg_w)
    with pytest.raises(ValueError, match="curve_thickness"):
        curve.curve_clump_bundle(neg_th)
    with pytest.raises(ValueError, match="curve_width"):
        curve.curve_resolve_overlap(neg_w)
    with pytest.raises(ValueError, match="curve_thickness"):
        curve.curve_resolve_overlap(neg_th)

    # Zero-length segment: include_lead=True preserves lead cleanly; include_lead=False raises a clear error.
    zero_len = Geometry.polygons([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], []).replace(
        edge={"point": np.array([[0, 1]], dtype=np.uint32)},
        whole={"deliver": False},
    )
    lead_only, lead_rep = curve.curve_clump_bundle(zero_len, flank_count=2, include_lead=True)
    assert lead_rep["flank_strands"] == 0
    assert len(lead_only.edge["point"]) == 1
    with pytest.raises(ValueError, match="non-degenerate"):
        curve.curve_clump_bundle(zero_len, flank_count=2, include_lead=False)


def test_curve_resolve_overlap_respects_max_push_cap_with_preserve_length() -> None:
    # Inner chain sandwiched against two orthogonal outer rods so length projection would otherwise exceed max_push_m.
    rod_a = _straight_curve(x=0.0, z=0.002, n=9, thickness=0.012, region="outer")
    rod_b = _straight_curve(x=0.002, z=0.0, n=9, thickness=0.012, region="outer")
    inner = _straight_curve(x=0.0, z=0.0, n=9, thickness=0.012, region="inner")
    scene = _merge_curves([(rod_a, None), (rod_b, None), (inner, None)])

    limit = 0.005
    out, rep = curve.curve_resolve_overlap(
        scene,
        min_clearance_m=0.004,
        layer_order=["outer", "inner"],
        preserve_length=True,
        max_push_m=limit,
        iterations=24,
    )
    _assert_curve_ir_valid(out)
    assert rep["max_push_m"] <= limit + 1e-6
    actual_max = float(np.linalg.norm(out.point["position"] - scene.point["position"], axis=1).max())
    assert actual_max <= limit + 1e-6
    # Arc length still preserved strictly within 1%.
    orig_len = _edge_lengths(scene)
    new_len = _edge_lengths(out)
    assert float(np.max(np.abs(new_len - orig_len) / np.maximum(orig_len, 1e-9))) < 0.01
