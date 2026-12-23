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


def _extract_chains_by_role(g: Geometry, role_code: int) -> list[np.ndarray]:
    edges = np.asarray(g.edge["point"], dtype=np.int64)
    roles = np.asarray(g.point["curve_bundle_role"], dtype=np.int32)
    pos = np.asarray(g.point["position"], dtype=np.float64)
    sub_edges = edges[roles[edges[:, 0]] == role_code]
    out_map: dict[int, list[int]] = {}
    in_set: set[int] = set()
    for u, v in sub_edges.tolist():
        out_map.setdefault(u, []).append(v)
        in_set.add(v)
    roots = sorted({int(u) for u, _ in sub_edges if int(u) not in in_set})
    chains: list[np.ndarray] = []
    for r in roots:
        stack = [(r, [r])]
        while stack:
            cur, path = stack.pop()
            nxts = out_map.get(cur, [])
            if not nxts:
                chains.append(pos[path])
            else:
                stack.extend((nxt, [*path, nxt]) for nxt in reversed(nxts))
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


def test_curve_clump_bundle_roles_regions_convergence_recession_and_details() -> None:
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
        detail_count=2,
        detail_curl_amplitude_m=0.012,
        detail_curl_frequency=5.0,
        asymmetry=0.25,
        seed=13,
    )
    _assert_curve_ir_valid(out)
    assert rep["parent_paths"] == 1
    assert rep["lead_curves"] == 1
    assert rep["flank_curves"] == 2
    assert rep["liner_curves"] == 1
    assert rep["detail_curves"] == 2
    assert rep["role_codes"] == {"lead": 0, "flank": 1, "liner": 2, "detail": 3}

    # Bundle roles live in point["curve_bundle_role"] without polluting edge["region/*"].
    assert "curve_bundle_role" in out.point
    assert set(np.unique(out.point["curve_bundle_role"]).tolist()) == {0, 1, 2, 3}
    assert {k for k in out.edge if k.startswith("region/")} == {"region/upper", "region/lower"}
    # Parent upper/lower regions stay localized (not smeared to all True).
    assert not bool(out.edge["region/upper"].all())
    assert not bool(out.edge["region/lower"].all())

    # All flanking, liner, and detail curves converge cleanly to parent root u = 0.
    root_pos = np.array([0.0, 1.0, 0.0])
    for code in (0, 1, 2, 3):
        chains = _extract_chains_by_role(out, code)
        assert len(chains) >= 1
        for ch in chains:
            np.testing.assert_allclose(ch[0], root_pos, atol=1e-5)

    # Flanks fan laterally to both sides, splay wider at tips, and stagger length shorter than lead.
    flanks = _extract_chains_by_role(out, 1)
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
    liners = _extract_chains_by_role(out, 2)
    assert len(liners) == 1
    assert float(liners[0][len(liners[0]) // 2, 2]) == pytest.approx(-0.01, abs=1e-4)

    # Outer curl detail curves displace from straight parent and carry finer widths.
    details = _extract_chains_by_role(out, 3)
    assert len(details) == 2
    assert any(float(np.linalg.norm(ch[-1, [0, 2]])) > 0.015 for ch in details)


def test_curve_clump_bundle_symmetry_asymmetry_seed_and_branched_tree() -> None:
    parent = _straight_curve(n=11, width=0.04, thickness=0.008)

    # Exact bilateral symmetry when asymmetry=0 and flank_phase_jitter=0.
    sym, _ = curve.curve_clump_bundle(
        parent,
        flank_count=2,
        flank_phase_jitter=0.0,
        asymmetry=0.0,
        liner_count=0,
        detail_count=0,
        seed=5,
    )
    sym_flanks = _extract_chains_by_role(sym, 1)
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
        detail_count=0,
        seed=5,
    )
    asym_flanks = _extract_chains_by_role(asym, 1)
    assert float(np.abs(asym_flanks[0][:, 0] + asym_flanks[1][:, 0]).max()) > 2e-3

    # Deterministic across identical seeds and distinct across different seeds.
    a, _ = curve.curve_clump_bundle(parent, seed=42)
    b, _ = curve.curve_clump_bundle(parent, seed=42)
    c, _ = curve.curve_clump_bundle(parent, seed=99)
    np.testing.assert_array_equal(a.point["position"], b.point["position"])
    assert not np.allclose(a.point["position"], c.point["position"])

    # A11: Branched Y-tree traces continuous root-to-tip paths across the junction (zero mid-back trunk cutoffs).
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
    tree_out, tree_rep = curve.curve_clump_bundle(tree, flank_count=2, liner_count=1, detail_count=1, seed=3)
    _assert_curve_ir_valid(tree_out)
    assert tree_rep["parent_paths"] == 2
    assert tree_rep["flank_curves"] == 4
    assert tree_rep["liner_curves"] == 2
    assert tree_rep["detail_curves"] == 2
    # Every flank and liner starts at root (y=1.0) and extends well past the Y-junction (y=0.4) toward the tips.
    for role in (1, 2):
        for ch in _extract_chains_by_role(tree_out, role):
            assert float(ch[0, 1]) == pytest.approx(1.0, abs=1e-5)
            assert float(ch[-1, 1]) < 0.30, f"Y-tree bundle role {role} cut off at junction: y={ch[-1, 1]}"

    # Staggered flank/liner tips smoothly taper to match parent tip width (zero blunt ends).
    tapered_parent = parent.replace(
        point={
            "curve_width": np.array(
                [0.05, 0.05, 0.05, 0.048, 0.046, 0.044, 0.042, 0.04, 0.035, 0.02, 0.006], np.float32
            )
        }
    )
    tap_out, _ = curve.curve_clump_bundle(
        tapered_parent, flank_count=2, flank_length_stagger=0.25, liner_count=1, detail_count=0, seed=1
    )
    tap_roles = tap_out.point["curve_bundle_role"]
    tap_edges = tap_out.edge["point"]
    out_deg = np.bincount(tap_edges[:, 0], minlength=len(tap_out.point["position"]))
    for role in (1, 2):
        tips = np.where((tap_roles == role) & (out_deg == 0))[0]
        assert len(tips) > 0
        assert float(tap_out.point["curve_width"][tips].max()) <= 0.0065

    # A10: curve_clump_bundle honors curve_twist=90 deg (lateral flank offsets rotate from X into Z).
    twisted_parent = parent.replace(point={"curve_twist": np.full(11, 90.0, dtype=np.float32)})
    tw_out, _ = curve.curve_clump_bundle(
        twisted_parent, flank_count=2, flank_phase_jitter=0.0, asymmetry=0.0, liner_count=0, detail_count=0, seed=1
    )
    tw_flanks = _extract_chains_by_role(tw_out, 1)
    assert float(np.abs(tw_flanks[0][5, 2])) > 0.015
    assert float(np.abs(tw_flanks[0][5, 0])) < 0.005

    # Validation errors.
    with pytest.raises(ValueError, match="bundle must enable"):
        curve.curve_clump_bundle(parent, include_lead=False, flank_count=0, liner_count=0, detail_count=0)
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

    # Single dense thick curved strand has zero false self-collisions (P0-A1 arc-length tree adjacency).
    dense_straight = _straight_curve(n=41, width=0.05, thickness=0.025)
    _, rep_dense = curve.curve_resolve_overlap(dense_straight, min_clearance_m=0.001, radius_mode="anisotropic")
    assert rep_dense["overlaps_before"] == 0
    assert rep_dense["converged"] is True

    # A10: curve_twist=90 deg turns wide flat ribbons edge-on so side_pair no longer overlaps in anisotropic mode.
    twisted_pair = side_pair.replace(
        point={"curve_twist": np.full(len(side_pair.point["position"]), 90.0, dtype=np.float32)}
    )
    _, rep_tw = curve.curve_resolve_overlap(twisted_pair, min_clearance_m=0.001, radius_mode="anisotropic")
    assert rep_tw["overlaps_before"] == 0

    # Validation errors including unknown layer_order names (B2).
    with pytest.raises(ValueError, match="unknown region"):
        curve.curve_resolve_overlap(side_pair, layer_order=["hero_typo"])
    with pytest.raises(ValueError, match="transport"):
        curve.curve_resolve_overlap(side_pair, transport="invalid")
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
        detail_count=1,
        liner_offset_m=0.004,
        detail_curl_amplitude_m=0.006,
        seed=21,
    )
    total_curves = b_rep["lead_curves"] + b_rep["flank_curves"] + b_rep["liner_curves"] + b_rep["detail_curves"]
    assert total_curves == 250
    _assert_curve_ir_valid(bundled)

    # Resolve overlaps across all 250 dense curves via curve_bundle_role priority (lead > flank > detail > liner).
    resolved_a, rep_a = curve.curve_resolve_overlap(
        bundled,
        min_clearance_m=0.001,
        layer_attr="curve_bundle_role",
        layer_order=[0, 1, 3, 2],
        radius_mode="thickness",
        iterations=24,
    )
    resolved_b, rep_b = curve.curve_resolve_overlap(
        bundled,
        min_clearance_m=0.001,
        layer_attr="curve_bundle_role",
        layer_order=[0, 1, 3, 2],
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

    # Re-bundling an already-bundled curve keeps curve_bundle_role clean while preserving parent regions.
    first, _ = curve.curve_clump_bundle(parent, flank_count=1, liner_count=1, detail_count=1, seed=3)
    second, _ = curve.curve_clump_bundle(first, flank_count=1, liner_count=0, detail_count=0, include_lead=True, seed=4)
    assert not any(k.startswith("region/bundle_") for k in second.edge)
    assert set(np.unique(second.point["curve_bundle_role"]).tolist()) == {0, 1}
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
        detail_count=0,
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
    assert lead_rep["flank_curves"] == 0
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


def _sphere_surface(center: tuple[float, float, float], radius: float) -> Geometry:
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


def test_p0_a1_and_c1_multi_tier_wavy_scalp_overlap_zero_piercing_and_low_kink() -> None:
    # A1 dense curved single strand resampled to 8 mm (width 5 cm, thickness 2.5 cm) must stay kink-free.
    pts_curve = [
        [0.03 * math.sin(math.pi * i / 50.0), 0.4 * (1.0 - i / 50.0), 0.02 * math.sin(2.0 * math.pi * i / 50.0)]
        for i in range(51)
    ]
    dense_bent = Geometry.polygons(pts_curve, []).replace(
        point={
            "curve_width": np.full(51, 0.05, dtype=np.float32),
            "curve_thickness": np.full(51, 0.025, dtype=np.float32),
            "curve_twist": np.zeros(51, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (51, 1)),
        },
        edge={"point": np.array([[i, i + 1] for i in range(50)], dtype=np.uint32)},
        whole={"deliver": False},
    )
    kink_before = curve.curve_curvature(dense_bent)["worst_kink_deg"]
    resolved_single, rep_s = curve.curve_resolve_overlap(dense_bent, min_clearance_m=0.001, radius_mode="anisotropic")
    assert rep_s["overlaps_before"] == 0
    assert rep_s["converged"] is True
    assert curve.curve_curvature(resolved_single)["worst_kink_deg"] == pytest.approx(kink_before, abs=1e-4)

    # Multi-tier 24-strand wavy cascade over a scalp sphere (R=0.10m) with deliberate inner-tip piercing
    # through outer bellies: must converge with 0 mid/tip piercings, 0 scalp penetrations, and low kink angle.
    scalp_center = (0.0, 0.0, 0.0)
    scalp_r = 0.10
    scalp = _sphere_surface(scalp_center, scalp_r)
    n_pairs = 12
    n_pts = 17
    items: list[tuple[Geometry, str | None]] = []
    for k in range(n_pairs):
        theta = 2.0 * math.pi * k / n_pairs
        nx, nz = math.cos(theta), math.sin(theta)
        outward = np.array([nx, 0.0, nz], dtype=np.float32)

        # Outer hero ribbon standing cleanly off scalp at radial distance 0.130..0.138m.
        outer_pts = []
        inner_pts = []
        for i in range(n_pts):
            t = i / (n_pts - 1)
            y = 0.06 - 0.32 * t
            wave = 0.008 * math.sin(math.pi * t)
            r_out = 0.132 + wave
            # Inner strand starts tucked behind outer (r=0.114), then deliberately stabs THROUGH outer belly at tip!
            r_in = 0.114 + 0.022 * (t**2)
            outer_pts.append([r_out * nx, y, r_out * nz])
            inner_pts.append([r_in * nx, y, r_in * nz])

        for pts_k, reg, w, th in (
            (outer_pts, "outer", 0.036, 0.006),
            (inner_pts, "inner", 0.028, 0.005),
        ):
            edges_k = np.array([[i, i + 1] for i in range(n_pts - 1)], dtype=np.uint32)
            g_k = Geometry.polygons(pts_k, []).replace(
                point={
                    "curve_width": np.full(n_pts, w, dtype=np.float32),
                    "curve_thickness": np.full(n_pts, th, dtype=np.float32),
                    "curve_twist": np.zeros(n_pts, dtype=np.float32),
                    "curve_normal": np.tile(outward, (n_pts, 1)),
                },
                edge={"point": edges_k},
                whole={"deliver": False},
            )
            items.append((g_k, reg))

    cascade = _merge_curves(items)
    resolved, rep = curve.curve_resolve_overlap(
        cascade,
        surface=scalp,
        min_clearance_m=0.001,
        min_surface_clearance_m=0.002,
        layer_order=["outer", "inner"],
        radius_mode="anisotropic",
        root_fade_u=0.15,
        iterations=40,
    )
    _assert_curve_ir_valid(resolved)
    assert rep["overlaps_before"] > 0
    assert rep["overlaps_after"] == 0
    assert rep["converged"] is True
    assert rep["min_surface_clearance_m"] is not None
    assert rep["min_surface_clearance_m"] >= 0.0015

    # Verify zero inner tips remain poking outside outer ribbons AND zero scalp penetrations.
    pos = resolved.point["position"].astype(np.float64)
    for k in range(n_pairs):
        out_base = (2 * k) * n_pts
        in_base = (2 * k + 1) * n_pts
        out_tip = pos[out_base + n_pts - 1]
        in_tip = pos[in_base + n_pts - 1]
        r_out_tip = math.hypot(out_tip[0], out_tip[2])
        r_in_tip = math.hypot(in_tip[0], in_tip[2])
        assert r_in_tip < r_out_tip - 0.004, f"inner tip {k} still pierced outer belly: {r_in_tip} vs {r_out_tip}"
        # Check non-root vertices stay strictly outside scalp sphere + half-thickness + clearance.
        in_body = pos[in_base + 1 : in_base + n_pts]
        dists_to_scalp = np.linalg.norm(in_body, axis=1)
        assert float(dists_to_scalp.min()) >= scalp_r + 0.003

    assert curve.curve_curvature(resolved)["worst_kink_deg"] < 25.0


def test_curve_resolve_overlap_converged_false_when_surface_penetration_remains() -> None:
    sphere = _sphere_surface((0.0, 0.0, 0.0), 0.10)
    n_pts = 11
    pts = [[0.03, 0.05 - 0.10 * i / (n_pts - 1), 0.0] for i in range(n_pts)]
    inside = Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(n_pts, 0.02, dtype=np.float32),
            "curve_thickness": np.full(n_pts, 0.006, dtype=np.float32),
            "curve_twist": np.zeros(n_pts, dtype=np.float32),
            "curve_normal": np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (n_pts, 1)),
        },
        edge={"point": np.array([[i, i + 1] for i in range(n_pts - 1)], dtype=np.uint32)},
        whole={"deliver": False},
    )
    _, rep = curve.curve_resolve_overlap(
        inside,
        surface=sphere,
        min_clearance_m=0.001,
        min_surface_clearance_m=0.002,
        max_push_m=0.005,
        iterations=1,
    )
    assert rep["overlaps_after"] == 0
    assert rep["min_surface_clearance_m"] is not None
    assert rep["min_surface_clearance_m"] < 0.0
    assert rep["converged"] is False


def _closed_wavy_crescent_strands(
    x_centers: list[float],
    *,
    thickness: float = 0.008,
    wave_amp: float = 0.0,
    wave_cycles: float = 1.5,
) -> Geometry:
    """Build watertight closed crescent-section hair strands with outward (+Z) front and inward (-Z) back walls."""
    y_top, y_bot, n_rows, half_width = 0.30, 0.0, 19, 0.014
    pts: list[list[float]] = []
    tris: list[list[int]] = []
    # 6-point closed crescent loop in XZ (CCW looking from +Y -> outward normals on front +Z and back -Z).
    profile = [
        (half_width, 0.15 * thickness),
        (0.5 * half_width, 0.85 * thickness),
        (0.0, thickness),
        (-0.5 * half_width, 0.85 * thickness),
        (-half_width, 0.15 * thickness),
        (0.0, 0.0),
    ]
    m = len(profile)
    for cx in x_centers:
        base = len(pts)
        for row in range(n_rows):
            t = row / (n_rows - 1)
            y = y_top + (y_bot - y_top) * t
            z_wave = wave_amp * math.sin(2.0 * math.pi * wave_cycles * t)
            for dx, dz in profile:
                pts.append([cx + dx, y, z_wave + dz])
        for row in range(n_rows - 1):
            r0 = base + row * m
            r1 = base + (row + 1) * m
            for k in range(m):
                kn = (k + 1) % m
                tris.extend([[r0 + k, r0 + kn, r1 + kn], [r0 + k, r1 + kn, r1 + k]])
        # Cap top (y_top, normal +Y) and bottom (y_bot, normal -Y).
        tris.extend([base, base + k + 1, base + k] for k in range(1, m - 1))
        last = base + (n_rows - 1) * m
        tris.extend([last, last + k, last + k + 1] for k in range(1, m - 1))
    return Geometry.polygons(pts, tris)


def test_curve_resolve_overlap_flyaways_push_outward_on_closed_crescent_and_wavy_t1() -> None:
    # 1. Single closed crescent strand (back wall z=0.0, outer crest z=0.008).
    crescent = _closed_wavy_crescent_strands([0.0], thickness=0.008, wave_amp=0.0)
    n_pts = 13
    ys = np.linspace(0.28, 0.02, n_pts, dtype=np.float32)

    # Flyaway A penetrates past strand midline (z=0.0015, closer to back wall z=0.0 than outer z=0.008).
    # Flyaway B grazes 0.5mm behind the back wall (z=-0.0005).
    fly_a = Geometry.polygons(
        np.column_stack([np.full(n_pts, -0.003, np.float32), ys, np.full(n_pts, 0.0015, np.float32)]), []
    ).replace(
        point={
            "curve_width": np.full(n_pts, 0.004, dtype=np.float32),
            "curve_thickness": np.full(n_pts, 0.002, dtype=np.float32),
            "curve_twist": np.zeros(n_pts, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_pts, 1)),
        },
        edge={"point": np.array([[i, i + 1] for i in range(n_pts - 1)], dtype=np.uint32)},
        whole={"deliver": False},
    )
    fly_b = fly_a.replace(
        point={
            "position": np.column_stack([np.full(n_pts, 0.003, np.float32), ys, np.full(n_pts, -0.0005, np.float32)]),
        }
    )
    pair = _merge_curves([(fly_a, None), (fly_b, None)])
    resolved_single, rep_single = curve.curve_resolve_overlap(
        pair,
        surface=crescent,
        min_clearance_m=0.001,
        min_surface_clearance_m=0.002,
        radius_mode="anisotropic",
        pin_root=False,
        iterations=32,
    )
    _assert_curve_ir_valid(resolved_single)
    assert rep_single["converged"] is True
    pos_s = resolved_single.point["position"].astype(np.float64)
    # Every vertex must be pushed cleanly OUTSIDE the +Z outer crest, never snapped inward to z < 0.
    assert float(pos_s[:, 2].min()) > 0.008
    assert curve.curve_curvature(resolved_single)["worst_kink_deg"] < 35.0

    # 2. 6-strand wavy closed T1 mesh with non-convex overhangs and 6 T4 flyaways piercing crests.
    xs = [-0.075, -0.045, -0.015, 0.015, 0.045, 0.075]
    wavy_t1 = _closed_wavy_crescent_strands(xs, thickness=0.008, wave_amp=0.009, wave_cycles=1.5)
    t4_items: list[tuple[Geometry, str | None]] = []
    for cx in xs:
        pts_k = np.column_stack([np.full(n_pts, cx, np.float32), ys, np.full(n_pts, 0.004, np.float32)])
        g_k = Geometry.polygons(pts_k, []).replace(
            point={
                "curve_width": np.full(n_pts, 0.003, dtype=np.float32),
                "curve_thickness": np.full(n_pts, 0.0015, dtype=np.float32),
                "curve_twist": np.zeros(n_pts, dtype=np.float32),
                "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_pts, 1)),
            },
            edge={"point": np.array([[i, i + 1] for i in range(n_pts - 1)], dtype=np.uint32)},
            whole={"deliver": False},
        )
        t4_items.append((g_k, None))
    t4_bundle = _merge_curves(t4_items)
    resolved_wavy, rep_wavy = curve.curve_resolve_overlap(
        t4_bundle,
        surface=wavy_t1,
        min_clearance_m=0.001,
        min_surface_clearance_m=0.002,
        radius_mode="anisotropic",
        pin_root=False,
        iterations=40,
    )
    _assert_curve_ir_valid(resolved_wavy)
    assert rep_wavy["converged"] is True
    assert rep_wavy["min_surface_clearance_m"] is not None
    assert rep_wavy["min_surface_clearance_m"] >= 0.0018
    pos_w = resolved_wavy.point["position"].astype(np.float64)
    for idx in range(len(pos_w)):
        t_y = (0.30 - pos_w[idx, 1]) / 0.30
        crest_z = 0.009 * math.sin(2.0 * math.pi * 1.5 * t_y) + 0.008
        assert pos_w[idx, 2] >= crest_z + 0.0005, (
            f"T4 vertex {idx} snapped inward behind wavy T1 crest: z={pos_w[idx, 2]:.4f} vs crest={crest_z:.4f}"
        )
    assert curve.curve_curvature(resolved_wavy)["worst_kink_deg"] < 40.0
