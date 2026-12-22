"""Tests for directed-tree hair_guides, upgraded hair_cards, unified hair_sheet, and PR-H1/H3 integration."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import connect, curve, hair, rig, shading, shape, skin, surface
from kata.core import packing
from kata.core.value import Geometry, Skeleton
from kata.io.export import export_glb

if TYPE_CHECKING:
    from pathlib import Path

GUIDES = {
    "bang": {
        "points": [[0.0, 1.0, 0.0], [0.0, 0.5, 0.02], [0.0, 0.0, 0.01]],
        "width": [0.05, 0.04, 0.02],
        "thickness": 0.012,
    },
    "tail": {
        "points": [[0.15, 1.0, 0.0], [0.15, 0.6, 0.02], [0.15, 0.2, 0.01]],
        "width": 0.04,
        "thickness": 0.01,
        "twist": [0.0, 15.0, 30.0],
    },
}


def _manifold_audit(geometry: Geometry) -> tuple[int, int, int]:
    """Return `(open_boundary_edges, non_manifold_edges, inconsistent_orientation_edges)` on topological point IDs."""
    pids = geometry.point["id"][geometry.corner["point"]].tolist()
    sizes = geometry.face["size"].tolist()
    dir_counts: dict[tuple[int, int], int] = {}
    undir_counts: dict[tuple[int, int], int] = {}
    offset = 0
    for size in sizes:
        poly = pids[offset : offset + size]
        offset += size
        for i in range(size):
            a, b = poly[i], poly[(i + 1) % size]
            assert a != b, f"degenerate polygon edge on point_id {a}"
            dir_counts[(a, b)] = dir_counts.get((a, b), 0) + 1
            key = (a, b) if a < b else (b, a)
            undir_counts[key] = undir_counts.get(key, 0) + 1
    boundary = sum(1 for c in undir_counts.values() if c == 1)
    non_manifold = sum(1 for c in undir_counts.values() if c > 2)
    bad_orient = sum(1 for (a, b), c in dir_counts.items() if c != 1 or dir_counts.get((b, a), 0) != 1)
    return boundary, non_manifold, bad_orient


def _assert_shading_and_dual_uv(mesh: Geometry) -> None:
    n_corners = len(mesh.corner["point"])
    assert {"normal", "uv", "uv1", "tangent", "flow"} <= set(mesh.corner.keys())
    for col, width in [("normal", 3), ("uv", 2), ("uv1", 2), ("tangent", 4), ("flow", 2)]:
        arr = mesh.corner[col]
        assert arr.shape == (n_corners, width)
        assert np.isfinite(arr).all()
    np.testing.assert_allclose(np.linalg.norm(mesh.corner["normal"], axis=1), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(mesh.corner["tangent"][:, :3], axis=1), 1.0, atol=1e-4)
    assert set(np.unique(mesh.corner["tangent"][:, 3]).tolist()) <= {-1.0, 1.0}
    np.testing.assert_allclose(np.linalg.norm(mesh.corner["flow"], axis=1), 1.0, atol=1e-4)
    # UV0 and UV1 lie in [0, 1].
    assert float(mesh.corner["uv"].min()) >= -1e-5
    assert float(mesh.corner["uv"].max()) <= 1.0 + 1e-5
    assert float(mesh.corner["uv1"].min()) >= -1e-5
    assert float(mesh.corner["uv1"].max()) <= 1.0 + 1e-5


def _dome_geometry(rings: int = 10, sectors: int = 20, radius: float = 0.12) -> Geometry:
    pts: list[list[float]] = [[0.0, radius, 0.0]]
    for r in range(1, rings + 1):
        theta = (0.5 * math.pi) * r / rings
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(sectors):
            phi = 2.0 * math.pi * s / sectors
            pts.append([radius * st * math.cos(phi), radius * ct, radius * st * math.sin(phi)])
    tris: list[list[int]] = []
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([0, 1 + nxt, 1 + s])
    for r in range(1, rings):
        row0 = 1 + (r - 1) * sectors
        row1 = 1 + r * sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            a, b, c, d = row0 + s, row0 + nxt, row1 + nxt, row1 + s
            tris.extend([[a, b, c], [a, c, d]])
    return Geometry.polygons(pts, tris)


def test_guides_emit_unified_curve_ir_and_live_cards(tmp_path: Path) -> None:
    c = kata.Character(kata.Library(tmp_path)).apply(hair.hair_guides, "guides", guides=GUIDES)
    guides = c["guides"]
    assert isinstance(guides, Geometry)
    assert guides.whole["deliver"] is False
    # Zero legacy hair_guides table or hair_* point columns.
    assert "hair_guides" not in guides.whole
    for legacy in ("hair_width", "hair_thickness", "hair_twist"):
        assert legacy not in guides.point
    assert {"curve_width", "curve_thickness", "curve_twist", "curve_normal"} <= set(guides.point.keys())
    assert guides.edge["point"].tolist() == [[0, 1], [1, 2], [3, 4], [4, 5]]
    assert packing.from_geometry(guides)["indices"].shape == (0, 3)

    c = c.apply(hair.hair_cards, "cards", id="sweep", guides="guides", section="crescent", tip="welded_point")
    cards = c["cards"]
    assert isinstance(cards, Geometry)
    _assert_shading_and_dual_uv(cards)
    assert cards.face["region/bang"].any()
    assert cards.face["region/tail"].any()
    assert _manifold_audit(cards) == (0, 0, 0)

    moved = c.apply(shape.offset, "guides", ids=[2], delta=[0.0, 0.0, 0.1], frame="world")
    assert "sweep" in moved.receipt.recomputed
    after = moved["cards"]
    assert isinstance(after, Geometry)
    assert not np.array_equal(cards.point["position"], after.point["position"])


def test_all_cross_sections_tips_creases_and_dual_uv() -> None:
    g = hair.hair_guides(guides={"lock": GUIDES["bang"]})

    # Open flat section across all tips.
    for tip in ("welded_point", "quad_chisel", "blunt_cap"):
        flat_cards, rep = hair.hair_cards(g, section="flat", tip=tip)
        _assert_shading_and_dual_uv(flat_cards)
        assert rep["section"] == "flat"
        assert rep["inner_faces"] == 0
        _, non_manifold, _ = _manifold_audit(flat_cards)
        assert non_manifold == 0

    # All 4 closed anime cross-sections x all 3 tip modes must be watertight manifold with UV1 outer/inner split.
    for sec in ("crescent", "diamond", "m_ridge", "fluted_canopy"):
        for tip in ("welded_point", "quad_chisel", "blunt_cap"):
            cards, rep = hair.hair_cards(g, section=sec, tip=tip)
            _assert_shading_and_dual_uv(cards)
            assert rep["outer_faces"] > 0
            assert rep["inner_faces"] > 0
            assert _manifold_audit(cards) == (0, 0, 0), f"{sec}/{tip} not watertight manifold"
            if tip in ("quad_chisel", "blunt_cap"):
                assert bool((cards.face["size"] == 4).all()), f"{sec}/{tip} must be all-quad"
            # UV1 separates outer wall (u1 <= 0.5) and inner wall (u1 >= 0.5).
            u1 = cards.corner["uv1"][:, 0]
            assert bool((u1 < 0.49).any())
            assert bool((u1 > 0.51).any())

    # Crease-split ridge normals on diamond/m_ridge: shared topological point_id carries multiple distinct normals.
    m_cards, _ = hair.hair_cards(g, section="m_ridge", tip="quad_chisel")
    c_pts = m_cards.corner["point"]
    c_nrm = m_cards.corner["normal"]
    split_points = 0
    for pid in range(len(m_cards.point["position"])):
        nrms = c_nrm[c_pts == pid]
        if len(nrms) >= 2 and float(np.min(nrms @ nrms[0])) < 0.9:
            split_points += 1
    assert split_points > 0, "m_ridge must produce crisp crease-split corner normals on shared points"


@pytest.mark.parametrize("branches", [2, 3])
@pytest.mark.parametrize("section", ["crescent", "diamond", "m_ridge", "fluted_canopy"])
def test_manifold_y_splits_and_continuous_uv(branches: int, section: str) -> None:
    specs: dict[str, dict[str, object]] = {
        "trunk": {
            "points": [[0.0, 1.0, 0.0], [0.0, 0.75, 0.0], [0.0, 0.5, 0.0]],
            "width": 0.06,
            "thickness": 0.016,
        }
    }
    child_widths = [0.02, 0.04] if branches == 2 else [0.015, 0.03, 0.015]
    for idx, w in enumerate(child_widths):
        frac = 2.0 * idx / (branches - 1) - 1.0
        specs[f"child_{idx}"] = {
            "parent": "trunk",
            "branch_at": 2,
            "points": [[frac * 0.04, 0.25, 0.01], [frac * 0.08, 0.0, 0.02]],
            "width": w,
            "thickness": 0.01,
        }
    guides = hair.hair_guides(guides=specs)
    cards, rep = hair.hair_cards(guides, section=section, tip="welded_point")
    _assert_shading_and_dual_uv(cards)
    assert rep["splits"] == 1
    assert _manifold_audit(cards) == (0, 0, 0)

    # Check continuous UV0 partitioning proportional to child widths.
    face_sizes = cards.face["size"]
    face_starts = np.cumsum(np.concatenate(([0], face_sizes[:-1])))
    child_u_spans = []
    for idx in range(branches):
        mask = cards.face[f"region/child_{idx}"]
        assert bool(mask.any())
        corner_ids = np.concatenate(
            [np.arange(face_starts[fi], face_starts[fi] + face_sizes[fi]) for fi in np.flatnonzero(mask)]
        )
        u_vals = cards.corner["uv"][corner_ids, 0]
        child_u_spans.append((float(u_vals.min()), float(u_vals.max())))
    # Left-to-right non-overlapping continuous partitions matching width ratios.
    for left, right in itertools.pairwise(child_u_spans):
        assert abs(left[1] - right[0]) < 1e-4, f"UV discontinuity across Y-split: {child_u_spans}"
    if branches == 2:
        span0 = child_u_spans[0][1] - child_u_spans[0][0]
        span1 = child_u_spans[1][1] - child_u_spans[1][0]
        assert abs(span1 / span0 - 2.0) < 0.05


def test_unified_hair_sheet_from_edge_curve_rails() -> None:
    rails = hair.hair_guides(
        guides={
            "lock_l": {"points": [[-0.04, 1.0, 0.0], [-0.03, 0.5, 0.02], [-0.01, 0.0, 0.0]], "thickness": 0.012},
            "lock_r": {"points": [[0.04, 1.0, 0.0], [0.03, 0.5, 0.02], [0.01, 0.0, 0.0]], "thickness": 0.012},
        }
    )
    sheet, rep = hair.hair_sheet(rails, section="fluted_canopy", tip="quad_chisel", samples=6)
    _assert_shading_and_dual_uv(sheet)
    assert rep["pairs"] == 1
    assert _manifold_audit(sheet) == (0, 0, 0)
    assert bool((sheet.face["size"] == 4).all())


def test_short_guide_rejected() -> None:
    with pytest.raises(ValueError, match="two guide points"):
        hair.hair_guides(guides={"bang": {"points": [[0.0, 0.0, 0.0]], "width": 0.05}})


def test_guide_roots_follow_scalp_without_losing_edges() -> None:
    scalp = Geometry.polygons([[0, 0, 0], [2, 0, 0], [0, 2, 0]], [0, 1, 2])
    guides = hair.hair_guides(guides=GUIDES)
    binding = connect.bind(guides, scalp=scalp, connections=[{"id": "roots", "support": "scalp", "point_ids": [0, 3]}])
    shift = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    moved, _ = connect.follow(guides, binding, scalp=scalp.replace(point={"position": scalp.point["position"] + shift}))
    np.testing.assert_array_equal(moved.edge["point"], guides.edge["point"])
    np.testing.assert_allclose(moved.point["position"], guides.point["position"] + shift, atol=1e-5)
    cards, _ = hair.hair_cards(moved)
    before, _ = hair.hair_cards(guides)
    np.testing.assert_allclose(cards.point["position"], before.point["position"] + shift, atol=1e-5)


def test_end_to_end_pr_h1_h2_h3_pipeline_and_glb_export() -> None:
    dome = _dome_geometry(rings=10, sectors=20, radius=0.12)
    # PR-H1: trace surface-hugging guides on a real manifold scalp dome.
    roots = [[0.04, 0.11, 0.02], [-0.04, 0.11, 0.02], [0.0, 0.11, -0.04]]
    guides, _ = surface.surface_trace_guides(
        dome,
        roots=roots,
        field_constraints=[([0.0, 0.12, 0.0], [0.0, -0.5, -1.0])],
        length_m=0.16,
        step_m=0.02,
        lift_profile=[0.0, 0.004, 0.012],
        width_m=0.03,
        thickness_m=0.008,
    )
    # PR-H2: curvature-adaptive RMF resample + field deform + anime closed hair cards.
    resampled, _ = curve.curve_resample(guides, count=9, curvature_weight=1.5)
    styled, _ = curve.curve_field_deform(resampled, wave_amplitude=0.01, curl_amplitude=0.005, curl_seed=3)
    cards, card_rep = hair.hair_cards(styled, section="diamond", tip="welded_point")
    assert card_rep["strands"] == 3
    assert _manifold_audit(cards) == (0, 0, 0)
    _assert_shading_and_dual_uv(cards)

    # PR-H3: proxy normal/flow transfer + chain clustering + multi-chain skinning + GLB export.
    shaded, _ = shading.transfer_proxy_normals(
        cards,
        radial_center=[0.0, 0.0, 0.0],
        min_dot=-0.1,
        crease_angle_deg=55.0,
        transfer_flow=True,
    )
    assert "shading_normal" in shaded.corner
    skel = rig.append_chains(chains=[[("head", [0.0, 0.0, 0.0])]])
    skel_with_chains, rig_rep = rig.cluster_chains(
        styled, skel, parent="head", count=2, joints_per_chain=3, prefix="hair", symmetry_axis="x"
    )
    assert isinstance(skel_with_chains, Skeleton)
    assert len(rig_rep["chains"]) == 2
    skinned, skin_rep = skin.bind_chains(
        shaded, skel_with_chains, root_joint="head", chains=rig_rep["chains"], max_influences=4
    )
    assert skin_rep["bound_points"] == len(skinned.point["position"])
    np.testing.assert_allclose(skinned.point["skin_weight"].sum(axis=1), 1.0, atol=1e-5)

    glb_bytes, report = export_glb({"hair": skinned, "rig": skel_with_chains}, shading_normals="keep")
    assert len(glb_bytes) > 0
    assert "manifest" in report


def _signed_volume(geometry: Geometry) -> float:
    tris = packing.triangles(geometry)
    pos = geometry.point["position"].astype(np.float64)
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def _boundary_loop_count(geometry: Geometry) -> tuple[int, int]:
    """Return `(boundary_edge_count, connected_boundary_loop_count)` on topological point IDs."""
    pids = geometry.point["id"][geometry.corner["point"]].tolist()
    sizes = geometry.face["size"].tolist()
    undir: dict[tuple[int, int], int] = {}
    offset = 0
    for size in sizes:
        poly = pids[offset : offset + size]
        offset += size
        for i in range(size):
            a, b = poly[i], poly[(i + 1) % size]
            key = (a, b) if a < b else (b, a)
            undir[key] = undir.get(key, 0) + 1
    b_edges = [edge for edge, c in undir.items() if c == 1]
    adj: dict[int, list[int]] = {}
    for a, b in b_edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen: set[int] = set()
    loops = 0
    for node in adj:
        if node in seen:
            continue
        loops += 1
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adj[cur])
    return len(b_edges), loops


def test_open_section_y_split_has_zero_interior_holes() -> None:
    # P0 #2: open `flat` and custom 3-vert open Y-splits (2-way and 3-way) must form one single perimeter loop.
    for branches in (2, 3):
        specs: dict[str, dict[str, object]] = {
            "trunk": {"points": [[0.0, 1.0, 0.0], [0.0, 0.75, 0.0], [0.0, 0.5, 0.0]], "width": 0.06}
        }
        for idx in range(branches):
            frac = 2.0 * idx / (branches - 1) - 1.0
            specs[f"c{idx}"] = {
                "parent": "trunk",
                "branch_at": 2,
                "points": [[frac * 0.04, 0.25, 0.0], [frac * 0.08, 0.0, 0.0]],
                "width": 0.025,
            }
        g = hair.hair_guides(guides=specs)
        flat_cards, _ = hair.hair_cards(g, section="flat", tip="welded_point")
        _, non_manifold, _ = _manifold_audit(flat_cards)
        assert non_manifold == 0
        b_count, loops = _boundary_loop_count(flat_cards)
        assert loops == 1, f"flat K={branches} Y-split tore into {loops} boundary loops ({b_count} edges)"
        if branches == 2:
            assert b_count == 14

        custom_open, _ = hair.hair_cards(
            g,
            section="flat",
            custom_section=[[-1.0, 0.0], [0.0, 0.3], [1.0, 0.0]],
            custom_closed=False,
            tip="quad_chisel",
        )
        _, nm_custom, _ = _manifold_audit(custom_open)
        assert nm_custom == 0
        _, loops_custom = _boundary_loop_count(custom_open)
        assert loops_custom == 1


def test_cap_normals_outward_and_inner_wall_tangents_aligned() -> None:
    # P1 #4 + P1 #7: all closed sections (including concave fluted_canopy) have outward caps, positive volume,
    # and +dP/du-aligned tangents on both outer and inner walls.
    g = hair.hair_guides(
        guides={
            "strand": {
                "points": [[0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]],
                "width": 0.05,
                "thickness": 0.016,
            }
        }
    )
    for sec in ("crescent", "diamond", "m_ridge", "fluted_canopy"):
        cards, _ = hair.hair_cards(g, section=sec, tip="blunt_cap")
        assert _manifold_audit(cards) == (0, 0, 0)
        assert _signed_volume(cards) > 0.0

        pos = cards.point["position"].astype(np.float64)
        c_pts = cards.corner["point"]
        c_uv = cards.corner["uv"].astype(np.float64)
        c_tan = cards.corner["tangent"].astype(np.float64)
        sizes = cards.face["size"]
        offset = 0
        cap_count = 0
        checked_tangents = 0
        for size in sizes.tolist():
            idxs = np.arange(offset, offset + size)
            offset += size
            p = pos[c_pts[idxs]]
            uv = c_uv[idxs]
            # Check triangle areas and cap orientations for faces lying on root (y==1) or tip (y==0) planes.
            for k in range(1, size - 1):
                tri_n = np.cross(p[k] - p[0], p[k + 1] - p[0])
                area = float(np.linalg.norm(tri_n))
                assert area > 1e-10, f"{sec} emitted degenerate cap/strip triangle"
                unit_n = tri_n / area
                if float(np.max(np.abs(p[:, 1] - 1.0))) < 1e-4:
                    assert float(unit_n[1]) > 0.99, f"{sec} root cap triangle inverted: {unit_n}"
                    cap_count += 1
                elif float(np.max(np.abs(p[:, 1] - 0.0))) < 1e-4:
                    assert float(unit_n[1]) < -0.99, f"{sec} tip cap triangle inverted: {unit_n}"
                    cap_count += 1
                else:
                    # Non-cap strip face (outer or inner wall): verify dP/du aligns with corner tangent.xyz.
                    du1, dv1 = uv[k, 0] - uv[0, 0], uv[k, 1] - uv[0, 1]
                    du2, dv2 = uv[k + 1, 0] - uv[0, 0], uv[k + 1, 1] - uv[0, 1]
                    det = du1 * dv2 - du2 * dv1
                    if abs(det) > 1e-10:
                        dp_du = (dv2 * (p[k] - p[0]) - dv1 * (p[k + 1] - p[0])) / det
                        norm_dp = float(np.linalg.norm(dp_du))
                        if norm_dp > 1e-8:
                            dp_unit = dp_du / norm_dp
                            for ci in (idxs[0], idxs[k], idxs[k + 1]):
                                dot_t = float(np.dot(dp_unit, c_tan[ci, :3]))
                                assert dot_t > 0.5, f"{sec} tangent inverted against +dP/du: dot={dot_t}"
                                checked_tangents += 1
        assert cap_count >= 8
        assert checked_tangents > 0


def test_sharp_cowlick_child_bend_and_child_per_point_normals() -> None:
    # P1 #5 + P1 #8: >90-degree child bend keeps manifold positive volume without bowtie twist,
    # and child guides accept per-point `normal` arrays matching `len(pts)`.
    g = hair.hair_guides(
        guides={
            "trunk": {
                "points": [[0.0, 1.0, 0.0], [0.0, 0.7, 0.0], [0.0, 0.5, 0.0]],
                "width": 0.05,
                "thickness": 0.014,
            },
            "down_branch": {
                "parent": "trunk",
                "branch_at": 2,
                "points": [[-0.04, 0.3, 0.01], [-0.06, 0.1, 0.02]],
                "width": 0.025,
                "thickness": 0.01,
                "normal": [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            },
            "up_cowlick": {
                "parent": "trunk",
                "branch_at": 2,
                "points": [[0.05, 0.62, 0.02], [0.09, 0.78, 0.04]],
                "width": 0.025,
                "thickness": 0.01,
                "normal": [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            },
        }
    )
    cards, rep = hair.hair_cards(g, section="crescent", tip="blunt_cap")
    assert rep["splits"] == 1
    assert _manifold_audit(cards) == (0, 0, 0)
    assert _signed_volume(cards) > 0.0


def test_hair_sheet_reversed_rails_keep_positive_signed_volume() -> None:
    # P1 #6: passing right rail before left rail must still produce an outward-wound closed sheet.
    reversed_rails = hair.hair_guides(
        guides={
            "rail_a": {"points": [[0.04, 1.0, 0.0], [0.03, 0.5, 0.02], [0.02, 0.0, 0.0]], "thickness": 0.012},
            "rail_b": {"points": [[-0.04, 1.0, 0.0], [-0.03, 0.5, 0.02], [-0.02, 0.0, 0.0]], "thickness": 0.012},
        }
    )
    sheet, rep = hair.hair_sheet(reversed_rails, section="crescent", tip="blunt_cap", samples=6)
    assert rep["pairs"] == 1
    assert _manifold_audit(sheet) == (0, 0, 0)
    assert _signed_volume(sheet) > 0.0


def test_hair_cards_outer_inner_curve_u_strand_index_thickness_floor_uv_layouts_and_morphs() -> None:
    # Build 20 thin strands (length 0.25m, width 0.05m -> physical aspect 5:1) with a morph target.
    specs: dict[str, dict[str, object]] = {}
    for idx in range(20):
        x = (idx - 9.5) * 0.03
        specs[f"s{idx}"] = {
            "points": [[x, 0.25, 0.0], [x, 0.1875, 0.01], [x, 0.125, 0.015], [x, 0.0625, 0.01], [x, 0.0, 0.0]],
            "width": 0.05,
            "thickness": 0.001,
        }
    guides = hair.hair_guides(guides=specs)
    n_pts = len(guides.point["position"])
    morph_delta = np.tile(np.array([0.02, -0.01, 0.04], dtype=np.float32), (n_pts, 1))
    guides = guides.replace(point={"morph/wind": morph_delta})

    # Default atlas_rows layout vs single_row vs shared_slots.
    atlas, rep_atlas = hair.hair_cards(guides, section="crescent", tip="welded_point", uv_layout="atlas_rows")
    single, rep_single = hair.hair_cards(guides, section="crescent", tip="welded_point", uv_layout="single_row")
    shared, rep_shared = hair.hair_cards(
        guides, section="crescent", tip="welded_point", uv_layout="shared_slots", uv_slots=4
    )

    _assert_shading_and_dual_uv(atlas)
    _assert_shading_and_dual_uv(single)
    _assert_shading_and_dual_uv(shared)
    assert _manifold_audit(atlas) == (0, 0, 0)

    # face["region/outer"] & face["region/inner"] cleanly partition all faces and match report counts.
    outer = atlas.face["region/outer"]
    inner = atlas.face["region/inner"]
    assert int(outer.sum()) == rep_atlas["outer_faces"]
    assert int(inner.sum()) == rep_atlas["inner_faces"]
    assert bool(np.logical_xor(outer, inner).all())

    # point["curve_u"] spans [0, 1] and face["strand_index"] covers all 20 strands.
    curve_u = atlas.point["curve_u"]
    assert float(curve_u.min()) == pytest.approx(0.0, abs=1e-6)
    assert float(curve_u.max()) == pytest.approx(1.0, abs=1e-6)
    assert set(np.unique(atlas.face["strand_index"]).tolist()) == set(range(20))

    # morph/* propagated cleanly onto all swept card vertices.
    assert "morph/wind" in atlas.point
    np.testing.assert_allclose(
        atlas.point["morph/wind"],
        np.broadcast_to([0.02, -0.01, 0.04], atlas.point["morph/wind"].shape),
        atol=1e-6,
    )

    # UV layout metrics: atlas_rows & shared_slots provide wider 1K pixel strips than single_row.
    assert rep_atlas["min_uv_width_px_at_1k"] > rep_single["min_uv_width_px_at_1k"]
    assert rep_atlas["max_aspect_distortion"] < rep_single["max_aspect_distortion"]
    assert rep_shared["min_uv_width_px_at_1k"] >= 240.0

    # Configurable root_thickness_floor removes the hardcoded hw * 0.08 thickness cliff.
    thin_cards, _ = hair.hair_cards(guides, section="crescent", root_thickness_floor=0.0)
    thick_cards, _ = hair.hair_cards(guides, section="crescent", root_thickness_floor=0.12)
    thin_z_span = float(np.ptp(thin_cards.point["position"][:, 2]))
    thick_z_span = float(np.ptp(thick_cards.point["position"][:, 2]))
    assert thin_z_span < thick_z_span - 0.001

    # hair_sheet also emits region/outer, region/inner, curve_u, strand_index, and propagates morph/*.
    rails = hair.hair_guides(
        guides={
            "l": {"points": [[-0.03, 1.0, 0.0], [-0.02, 0.5, 0.0], [-0.01, 0.0, 0.0]], "thickness": 0.002},
            "r": {"points": [[0.03, 1.0, 0.0], [0.02, 0.5, 0.0], [0.01, 0.0, 0.0]], "thickness": 0.002},
        }
    )
    rails = rails.replace(point={"morph/wind": np.tile(np.array([0.0, 0.03, 0.0], dtype=np.float32), (6, 1))})
    lofted, loft_rep = hair.hair_sheet(rails, section="crescent", tip="quad_chisel", samples=5)
    assert int(lofted.face["region/outer"].sum()) == loft_rep["outer_faces"]
    assert int(lofted.face["region/inner"].sum()) == loft_rep["inner_faces"]
    assert float(lofted.point["curve_u"].min()) == pytest.approx(0.0, abs=1e-6)
    assert float(lofted.point["curve_u"].max()) == pytest.approx(1.0, abs=1e-6)
    assert set(np.unique(lofted.face["strand_index"]).tolist()) == {0}
    np.testing.assert_allclose(
        lofted.point["morph/wind"],
        np.broadcast_to([0.0, 0.03, 0.0], lofted.point["morph/wind"].shape),
        atol=1e-6,
    )
