"""Tests for directed-tree hair_guides, upgraded hair_cards, unified hair_sheet, and PR-H1/H3 integration."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import connect, curve, hair, rig, shading, shape, skin, source, surface, texture
from kata.core import packing
from kata.core.value import Data, Geometry, Image, Skeleton
from kata.io.export import export_glb
from tests.core import toy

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

SECTIONS: dict[str, dict[str, Any]] = {
    "flat": {"section": "flat"},
    "crescent": {"section": "crescent"},
    "diamond": {"section": "diamond"},
    "grooved": {"section": "crescent", "grooves": 1},
    "grooved twice": {"section": "crescent", "grooves": 2},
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

    moved = c.apply(shape.offset, "guides", ids=[int(guides.point["id"][2])], delta=[0.0, 0.0, 0.1], frame="world")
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
    for sec in ("crescent", "diamond", "grooved", "grooved twice"):
        for tip in ("welded_point", "quad_chisel", "blunt_cap"):
            cards, rep = hair.hair_cards(g, **SECTIONS[sec], tip=tip)
            _assert_shading_and_dual_uv(cards)
            assert rep["outer_faces"] > 0
            assert rep["inner_faces"] > 0
            assert _manifold_audit(cards) == (0, 0, 0), f"{sec}/{tip} not watertight manifold"
            if tip in ("quad_chisel", "blunt_cap") and "grooves" not in SECTIONS[sec]:
                assert bool((cards.face["size"] == 4).all()), f"{sec}/{tip} must be all-quad"
            # UV1 separates outer wall (u1 <= 0.5) and inner wall (u1 >= 0.5).
            u1 = cards.corner["uv1"][:, 0]
            assert bool((u1 < 0.49).any())
            assert bool((u1 > 0.51).any())

    # Crease-split ridge normals on diamond/grooved: shared topological point_id carries multiple distinct normals.
    m_cards, _ = hair.hair_cards(g, grooves=1, tip="quad_chisel")
    c_pts = m_cards.corner["point"]
    c_nrm = m_cards.corner["normal"]
    split_points = 0
    for pid in range(len(m_cards.point["position"])):
        nrms = c_nrm[c_pts == pid]
        if len(nrms) >= 2 and float(np.min(nrms @ nrms[0])) < 0.9:
            split_points += 1
    assert split_points > 0, "a grooved section must produce crisp crease-split corner normals on shared points"


@pytest.mark.parametrize("branches", [2, 3])
@pytest.mark.parametrize("section", ["crescent", "diamond", "grooved", "grooved twice"])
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
    cards, rep = hair.hair_cards(guides, **SECTIONS[section], tip="welded_point")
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
    sheet, rep = hair.hair_sheet(rails, section="diamond", tip="quad_chisel", samples=6)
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
    binding = connect.bind(
        guides,
        scalp=scalp,
        connections=[
            {"id": "roots", "support": "scalp", "point_ids": [int(guides.point["id"][0]), int(guides.point["id"][3])]}
        ],
    )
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
    rigged, _ = rig.cluster_chains(shaded, skel, parent="head", chains={"lock": {"count": 2, "joints": 3}})
    skel_with_chains = rigged["skeleton"]
    assert isinstance(skel_with_chains, Skeleton)
    table = rigged["chains"]
    assert isinstance(table, Data)
    assert list(table.value) == ["lock.L", "lock.R"]
    skinned, skin_rep = skin.bind_chains(shaded, skel_with_chains, chains=table)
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
            # The root edge, then both sides of 2 trunk rows and of 4 release and 2 guide rows per child.
            straight, _ = hair.hair_cards(g, section="flat", max_turn_deg=None)
            assert _boundary_loop_count(straight) == (1 + 2 * 2 + 2 * 2 * (4 + 2), 1)
            assert b_count > 1 + 2 * 2 + 2 * 2 * (4 + 2)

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
    # P1 #4 + P1 #7: all closed sections (including concave grooved ones) have outward caps, positive volume,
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
    for sec in ("crescent", "diamond", "grooved", "grooved twice"):
        cards, _ = hair.hair_cards(g, **SECTIONS[sec], tip="blunt_cap")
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
                                # Across the walls of a groove the tangent is that of the surface as a whole.
                                assert dot_t > (0 if "grooves" in SECTIONS[sec] else 0.5), (
                                    f"{sec} tangent inverted against +dP/du: dot={dot_t}"
                                )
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


def test_hair_cards_outer_inner_curve_u_curve_index_thickness_floor_uv_layouts_and_morphs() -> None:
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

    # point["curve_u"] spans [0, 1] and face["curve_index"] covers all 20 strands.
    curve_u = atlas.point["curve_u"]
    assert float(curve_u.min()) == pytest.approx(0.0, abs=1e-6)
    assert float(curve_u.max()) == pytest.approx(1.0, abs=1e-6)
    assert set(np.unique(atlas.face["curve_index"]).tolist()) == set(range(20))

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

    # hair_sheet also emits region/outer, region/inner, curve_u, curve_index, and propagates morph/*.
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
    assert set(np.unique(lofted.face["curve_index"]).tolist()) == {0}
    np.testing.assert_allclose(
        lofted.point["morph/wind"],
        np.broadcast_to([0.0, 0.03, 0.0], lofted.point["morph/wind"].shape),
        atol=1e-6,
    )


def test_p0_a2_p1_a5_b2_b10_hair_cards_normals_attrs_materials_and_validation() -> None:
    # B2: unknown key typo in hair_guides raises ValueError immediately.
    with pytest.raises(ValueError, match="width_typo"):
        hair.hair_guides(guides={"bang": {"points": [[0, 1, 0], [0, 0, 0]], "width_typo": 0.04}})

    # A5: hair_cards genuinely honors per-point curve_normal along mid-shaft (not just root!).
    n = 11
    pts = [[0.0, 1.0 - 0.1 * i, 0.0] for i in range(n)]
    flat_nrms = [[0.0, 0.0, 1.0] for _ in range(n)]
    rot_nrms = [[math.sin(math.pi * i / (n - 1)), 0.0, math.cos(math.pi * i / (n - 1))] for i in range(n)]
    g_flat = hair.hair_guides(guides={"s": {"points": pts, "width": 0.05, "thickness": 0.012, "normal": flat_nrms}})
    g_rot = hair.hair_guides(guides={"s": {"points": pts, "width": 0.05, "thickness": 0.012, "normal": rot_nrms}})
    c_flat, _ = hair.hair_cards(g_flat, section="crescent", tip="blunt_cap")
    c_rot, _ = hair.hair_cards(g_rot, section="crescent", tip="blunt_cap")
    assert float(np.linalg.norm(c_flat.point["position"] - c_rot.point["position"], axis=1).max()) > 0.01

    # Also verify curve_helix(outward_normal=True) vs False produces distinct hair_cards geometry.
    base_helix = hair.hair_guides(
        guides={"h": {"points": [[0.0, 1.0 - i / 32.0, 0.0] for i in range(33)], "width": 0.04}}
    )
    h_out, _ = curve.curve_helix(base_helix, radius_m=0.025, turns=2.0, outward_normal=True)
    h_rmf, _ = curve.curve_helix(base_helix, radius_m=0.025, turns=2.0, outward_normal=False)
    cards_out, _ = hair.hair_cards(h_out, section="crescent")
    cards_rmf, _ = hair.hair_cards(h_rmf, section="crescent")
    assert float(np.linalg.norm(cards_out.point["position"] - cards_rmf.point["position"], axis=1).max()) > 0.005

    # A2/B3: discrete curve integer attributes propagate onto face[...] and whole["materials"] is preserved.
    tagged = g_flat.replace(
        point={
            "curve_group": np.full(n, 4, dtype=np.int32),
            "curve_structure": np.full(n, 2, dtype=np.int32),
            "curve_bundle_role": np.full(n, 1, dtype=np.int32),
            "curve_member": np.full(n, 3, dtype=np.int32),
        },
        whole={"deliver": False, "materials": {"hair_mat": {"color": [0.1, 0.2, 0.3]}}},
    )
    swept, _ = hair.hair_cards(tagged, section="crescent", tip="welded_point")
    assert swept.whole.get("materials") == tagged.whole.get("materials")
    assert tuple(swept.whole["materials"]["hair_mat"]["color"]) == (0.1, 0.2, 0.3)
    assert "deliver" not in swept.whole
    for col, expected in (
        ("curve_group", 4),
        ("curve_structure", 2),
        ("curve_bundle_role", 1),
        ("curve_member", 3),
    ):
        assert col in swept.face
        assert set(np.unique(swept.face[col]).tolist()) == {expected}

    # Same propagation for hair_sheet.
    rails = hair.hair_guides(
        guides={
            "l": {"points": [[-0.03, 1.0, 0.0], [-0.02, 0.5, 0.0], [-0.01, 0.0, 0.0]], "thickness": 0.002},
            "r": {"points": [[0.03, 1.0, 0.0], [0.02, 0.5, 0.0], [0.01, 0.0, 0.0]], "thickness": 0.002},
        }
    ).replace(
        point={"curve_group": np.full(6, 5, dtype=np.int32), "curve_structure": np.full(6, 1, dtype=np.int32)},
        whole={"deliver": False, "materials": {"sheet_mat": {"roughness": 0.4}}},
    )
    sheet_out, _ = hair.hair_sheet(rails, section="crescent", tip="quad_chisel", samples=5)
    assert sheet_out.whole.get("materials") == rails.whole.get("materials")
    assert sheet_out.whole["materials"]["sheet_mat"]["roughness"] == 0.4
    assert set(np.unique(sheet_out.face["curve_group"]).tolist()) == {5}
    assert set(np.unique(sheet_out.face["curve_structure"]).tolist()) == {1}

    # B10: root_thickness_floor genuinely thickens the root (u=0) while letting the tip (u=1) stay razor-thin.
    thin_guide = hair.hair_guides(
        guides={"t": {"points": [[0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]], "width": 0.06, "thickness": 0.001}}
    )
    t_cards, _ = hair.hair_cards(thin_guide, section="crescent", tip="blunt_cap", root_thickness_floor=0.2)
    pos = t_cards.point["position"]
    root_z_span = float(np.ptp(pos[pos[:, 1] > 0.99, 2]))
    tip_z_span = float(np.ptp(pos[pos[:, 1] < 0.01, 2]))
    assert root_z_span > 3.0 * tip_z_span, (
        f"root_thickness_floor did not taper at tip: root={root_z_span}, tip={tip_z_span}"
    )


def _sphere_geometry(radius: float = 0.08, rings: int = 10, sectors: int = 20) -> Geometry:
    pts = [[0.0, radius, 0.0]]
    for r in range(1, rings):
        th = math.pi * r / rings
        for s in range(sectors):
            ph = 2.0 * math.pi * s / sectors
            pts.append(
                [radius * math.sin(th) * math.cos(ph), radius * math.cos(th), radius * math.sin(th) * math.sin(ph)]
            )
    pts.append([0.0, -radius, 0.0])
    south = len(pts) - 1
    tris = [[0, 1 + (s + 1) % sectors, 1 + s] for s in range(sectors)]
    for r in range(1, rings - 1):
        r0, r1 = 1 + (r - 1) * sectors, 1 + r * sectors
        for s in range(sectors):
            ns = (s + 1) % sectors
            tris.extend([[r0 + s, r0 + ns, r1 + ns], [r0 + s, r1 + ns, r1 + s]])
    last_r = 1 + (rings - 2) * sectors
    tris.extend([south, last_r + s, last_r + (s + 1) % sectors] for s in range(sectors))
    return Geometry.polygons(pts, tris)


def test_endfield_playbook_chained_curve_bundle_overlap_braid_gather_wrap_cards() -> None:
    # Full chained regression test exercising every P0/P1 fix together in one Endfield-style hair pipeline.
    scalp = _dome_geometry(rings=10, sectors=20, radius=0.10)

    # 1. Wrap 12mm-thick strands around a closed sphere shell and verify ZERO swept card penetration (A9).
    shell = _sphere_geometry(radius=0.08, rings=10, sectors=20)
    wrapped, wrap_rep = curve.curve_wrap_surface(
        shell, strands=6, turns=1.2, samples=32, clearance_m=0.002, thickness_m=0.012
    )
    assert wrap_rep["min_surface_clearance_m"] >= 0.0018
    wrap_cards, _ = hair.hair_cards(wrapped, section="crescent", tip="welded_point")
    assert float(np.linalg.norm(wrap_cards.point["position"], axis=1).min()) >= 0.08 - 1e-4

    # 2. Chained canopy guides -> spline resample -> bundle -> overlap(surface=scalp) -> cards with intact attrs.
    guide_specs: dict[str, dict[str, object]] = {}
    for idx in range(6):
        ang = -0.7 + 0.28 * idx
        nx, nz = math.sin(ang), math.cos(ang)
        guide_specs[f"lock_{idx}"] = {
            "points": [
                [0.11 * nx, 0.08, 0.11 * nz],
                [0.13 * nx, 0.02, 0.13 * nz],
                [0.14 * nx, -0.08, 0.14 * nz],
                [0.135 * nx, -0.20, 0.135 * nz],
            ],
            "width": [0.030, 0.028, 0.022, 0.008],
            "thickness": [0.008, 0.007, 0.005, 0.003],
            "normal": [nx, 0.0, nz],
        }
    guides = hair.hair_guides(guides=guide_specs)
    n_g = len(guides.point["position"])
    guides = guides.replace(
        point={
            "curve_group": np.repeat(np.arange(6, dtype=np.int32), 4),
            "curve_structure": np.full(n_g, 1, dtype=np.int32),
        },
        whole={"deliver": False, "materials": {"endfield_hair": {"color": [0.15, 0.15, 0.2]}}},
    )
    smooth_guides, _ = curve.curve_resample(guides, count=17, interpolation="catmull_rom")
    bundled, b_rep = curve.curve_clump_bundle(
        smooth_guides,
        flank_count=2,
        liner_count=1,
        liner_offset_m=0.008,
        detail_count=1,
        detail_curl_amplitude_m=0.006,
        seed=11,
    )
    assert not any(k.startswith("region/bundle_") for k in bundled.edge)
    assert b_rep["parent_paths"] == 6
    assert curve.curve_curvature(bundled)["worst_kink_deg"] < 30.0

    cleared, c_rep = curve.curve_resolve_overlap(
        bundled,
        surface=scalp,
        min_clearance_m=0.001,
        min_surface_clearance_m=0.002,
        layer_attr="curve_bundle_role",
        layer_order=[3, 0, 1, 2],
        radius_mode="anisotropic",
        root_pin_u=0.25,
        root_fade_u=0.25,
        iterations=32,
    )
    assert c_rep["min_surface_clearance_m"] is not None
    assert c_rep["min_surface_clearance_m"] >= 0.002
    assert curve.curve_curvature(cleared)["worst_kink_deg"] < 38.0

    # 3. Braid + gather on a side lock with intact curve_group and zero bundle twist.
    braid_spine = hair.hair_guides(
        guides={
            "side_braid": {
                "points": [[0.14, 0.05 - 0.05 * i, 0.0] for i in range(7)],
                "width": 0.036,
                "thickness": 0.012,
                "normal": [1.0, 0.0, 0.0],
            }
        }
    ).replace(point={"curve_group": np.full(7, 9, dtype=np.int32), "curve_structure": np.full(7, 2, dtype=np.int32)})
    braided, braid_rep = curve.curve_braid(braid_spine, pattern="three_strand", crossings=5.0, samples=49)
    assert braid_rep["min_strand_clearance_m"] > 0.0
    assert set(np.unique(braided.point["curve_group"]).tolist()) == {9}
    assert set(np.unique(braided.point["curve_member"]).tolist()) == {0, 1, 2}

    gathered_braid, g_rep = curve.curve_gather(
        braided, center=[0.14, -0.22, 0.0], axis=[0.0, -1.0, 0.0], radius_m=0.008, gather_u=0.9, min_clearance_m=0.002
    )
    assert g_rep["width_units"] == "u"

    # 4. Sweep to cards and verify watertight manifold, preserved materials, and intact face grouping attributes.
    cards, _ = hair.hair_cards(cleared, section="crescent", tip="welded_point")
    assert _manifold_audit(cards) == (0, 0, 0)
    assert cards.whole.get("materials") == guides.whole.get("materials")
    assert set(np.unique(cards.face["curve_group"]).tolist()) == set(range(6))
    assert set(np.unique(cards.face["curve_structure"]).tolist()) == {1}
    assert set(np.unique(cards.face["curve_bundle_role"]).tolist()) == {0, 1, 2, 3}

    braid_cards, _ = hair.hair_cards(gathered_braid, section="crescent", tip="welded_point")
    assert _manifold_audit(braid_cards) == (0, 0, 0)
    assert set(np.unique(braid_cards.face["curve_group"]).tolist()) == {9}
    assert set(np.unique(braid_cards.face["curve_structure"]).tolist()) == {2}
    assert set(np.unique(braid_cards.face["curve_member"]).tolist()) == {0, 1, 2}


def test_hair_cards_uv1_padded_atlas_rows_and_hair_sheet_layout_parity() -> None:
    # 48 strands: single-row UV1 would squeeze each strand to <= 10.6 px @ 1k with zero padding.
    # Padded atlas_rows UV1 keeps outer [0, 0.5] / inner [0.5, 1.0] separated, zero overlap, and >= 25 px @ 1k.
    specs = {
        f"s{idx:02d}": {
            "points": [[idx * 0.02, 0.4, 0.0], [idx * 0.02, 0.2, 0.01], [idx * 0.02, 0.0, 0.0]],
            "width": 0.04,
            "thickness": 0.01,
        }
        for idx in range(48)
    }
    guides = hair.hair_guides(guides=specs)
    cards, rep = hair.hair_cards(guides, section="crescent", tip="welded_point", uv_layout="shared_slots", uv_slots=6)
    assert rep["min_uv1_width_px_at_1k"] > 24.0

    # Inspect UV1 directly: zero overlap, outer/inner strictly separated by padding, and non-zero border margin.
    stats_uv1 = texture.uv_inspect(cards, uv_set="uv1", resolution=1024)
    assert stats_uv1["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)
    assert stats_uv1["mean_stack_depth"] == pytest.approx(1.0, abs=1e-2)
    assert stats_uv1["min_border_px"] > 1.0
    uv1 = cards.corner["uv1"]
    outer_faces = cards.face["region/outer"]
    sizes = cards.face["size"]
    corner_outer = np.repeat(outer_faces, sizes)
    assert float(uv1[corner_outer, 0].max()) < 0.5 - 1e-3
    assert float(uv1[~corner_outer, 0].min()) > 0.5 + 1e-3

    # hair_sheet shares compute_uv_slots for single_row / atlas_rows / shared_slots parity.
    rail_specs: dict[str, dict[str, object]] = {}
    for idx in range(16):
        x0 = idx * 0.06
        rail_specs[f"l{idx:02d}"] = {"points": [[x0 - 0.02, 0.4, 0.0], [x0 - 0.02, 0.2, 0.0], [x0 - 0.01, 0.0, 0.0]]}
        rail_specs[f"r{idx:02d}"] = {"points": [[x0 + 0.02, 0.4, 0.0], [x0 + 0.02, 0.2, 0.0], [x0 + 0.01, 0.0, 0.0]]}
    rails = hair.hair_guides(guides=rail_specs)
    pairs = [(2 * k, 2 * k + 1) for k in range(16)]
    sheet_single, rep_s = hair.hair_sheet(rails, pairs=pairs, uv_layout="single_row")
    sheet_atlas, rep_a = hair.hair_sheet(rails, pairs=pairs, uv_layout="atlas_rows")
    sheet_shared, rep_sh = hair.hair_sheet(rails, pairs=pairs, uv_layout="shared_slots", uv_slots=4)

    assert rep_s["uv_layout"] == "single_row"
    assert rep_a["uv_layout"] == "atlas_rows"
    assert rep_sh["uv_layout"] == "shared_slots"
    assert rep_a["min_uv_width_px_at_1k"] > rep_s["min_uv_width_px_at_1k"]
    assert rep_sh["min_uv_width_px_at_1k"] >= 240.0
    assert rep_a["min_uv1_width_px_at_1k"] > 40.0
    assert rep_sh["min_uv1_width_px_at_1k"] == pytest.approx(rep_a["min_uv1_width_px_at_1k"], rel=1e-6)
    for sh in (sheet_single, sheet_atlas, sheet_shared):
        sh_uv1 = texture.uv_inspect(sh, uv_set="uv1", resolution=1024)
        assert sh_uv1["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)
        assert sh_uv1["min_border_px"] > 1.0


def test_hair_cards_and_sheet_uv_winding_and_root_cap_non_degenerate() -> None:
    # P0 UV regression: both outer and inner walls, Y-splits, and root/tip caps must have strictly
    # positive 2D UV winding (0 flipped triangles), 0 zero-area UV triangles (finite stretch_l2 < 100),
    # and zero UV1 overlap across both hair_cards and hair_sheet.
    specs: dict[str, dict[str, object]] = {
        "trunk": {
            "points": [[0.0, 0.5, 0.0], [0.0, 0.35, 0.01], [0.0, 0.25, 0.01]],
            "width": 0.05,
            "thickness": 0.014,
        },
        "branch_l": {
            "parent": "trunk",
            "branch_at": 2,
            "points": [[-0.025, 0.12, 0.02], [-0.04, 0.0, 0.02]],
            "width": 0.025,
            "thickness": 0.008,
        },
        "branch_r": {
            "parent": "trunk",
            "branch_at": 2,
            "points": [[0.025, 0.12, 0.02], [0.04, 0.0, 0.02]],
            "width": 0.025,
            "thickness": 0.008,
        },
        "solo": {
            "points": [[0.12, 0.5, 0.0], [0.12, 0.25, 0.01], [0.12, 0.0, 0.0]],
            "width": 0.04,
            "thickness": 0.012,
        },
    }
    guides = hair.hair_guides(guides=specs)

    for sec in ("flat", "crescent", "diamond", "grooved", "grooved twice"):
        for tip in ("welded_point", "quad_chisel", "blunt_cap"):
            cards, _ = hair.hair_cards(
                guides,
                **SECTIONS[sec],
                tip=tip,
                cap_roots=True,
                uv_layout="atlas_rows",
            )
            for uv_set in ("uv", "uv1"):
                stats = texture.uv_inspect(cards, uv_set=uv_set, resolution=1024)
                assert stats["flipped_triangles"] == 0, f"{sec}/{tip}/{uv_set}: {stats}"
                assert math.isfinite(stats["stretch_l2"]), f"{sec}/{tip}/{uv_set}: stretch_l2={stats['stretch_l2']}"
                assert stats["stretch_l2"] < 100.0, f"{sec}/{tip}/{uv_set}: stretch_l2={stats['stretch_l2']}"
                assert math.isfinite(stats["stretch_linf"]), (
                    f"{sec}/{tip}/{uv_set}: stretch_linf={stats['stretch_linf']}"
                )
                assert stats["stretch_linf"] < 1e4, f"{sec}/{tip}/{uv_set}: stretch_linf={stats['stretch_linf']}"
                if uv_set == "uv1":
                    assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3), (
                        f"{sec}/{tip}/uv1 overlap={stats['overlap_fraction']}"
                    )

    rails = hair.hair_guides(
        guides={
            "l0": {"points": [[-0.03, 0.4, 0.0], [-0.02, 0.2, 0.01], [-0.01, 0.0, 0.0]], "thickness": 0.012},
            "r0": {"points": [[0.03, 0.4, 0.0], [0.02, 0.2, 0.01], [0.01, 0.0, 0.0]], "thickness": 0.012},
            "l1": {"points": [[0.07, 0.4, 0.0], [0.08, 0.2, 0.01], [0.09, 0.0, 0.0]], "thickness": 0.012},
            "r1": {"points": [[0.13, 0.4, 0.0], [0.12, 0.2, 0.01], [0.11, 0.0, 0.0]], "thickness": 0.012},
        }
    )
    for sec in ("flat", "crescent", "diamond"):
        for tip in ("welded_point", "quad_chisel", "blunt_cap"):
            sheet, _ = hair.hair_sheet(rails, **SECTIONS[sec], tip=tip, uv_layout="atlas_rows")
            for uv_set in ("uv", "uv1"):
                stats = texture.uv_inspect(sheet, uv_set=uv_set, resolution=1024)
                assert stats["flipped_triangles"] == 0, f"sheet {sec}/{tip}/{uv_set}: {stats}"
                assert math.isfinite(stats["stretch_l2"]), (
                    f"sheet {sec}/{tip}/{uv_set}: stretch_l2={stats['stretch_l2']}"
                )
                assert stats["stretch_l2"] < 100.0, f"sheet {sec}/{tip}/{uv_set}: stretch_l2={stats['stretch_l2']}"
                assert math.isfinite(stats["stretch_linf"]), (
                    f"sheet {sec}/{tip}/{uv_set}: stretch_linf={stats['stretch_linf']}"
                )
                assert stats["stretch_linf"] < 1e4, f"sheet {sec}/{tip}/{uv_set}: stretch_linf={stats['stretch_linf']}"
                if uv_set == "uv1":
                    assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3), (
                        f"sheet {sec}/{tip}/uv1 overlap={stats['overlap_fraction']}"
                    )


def _per_face_texel_density_skew(geometry: Geometry, uv_set: str = "uv") -> float:
    """Return `p95 / p05` texel density ratio across outer faces (sqrt(area_uv / area_3d))."""
    pos = geometry.point["position"].astype(np.float64)
    c_pts = geometry.corner["point"]
    c_uv = geometry.corner[uv_set].astype(np.float64)
    sizes = geometry.face["size"]
    outer = geometry.face["region/outer"]
    densities: list[float] = []
    offset = 0
    for fi, size in enumerate(sizes.tolist()):
        idxs = np.arange(offset, offset + size)
        offset += size
        if not bool(outer[fi]):
            continue
        p = pos[c_pts[idxs]]
        uv = c_uv[idxs]
        area3 = 0.0
        area2 = 0.0
        for k in range(1, size - 1):
            area3 += 0.5 * float(np.linalg.norm(np.cross(p[k] - p[0], p[k + 1] - p[0])))
            du1, dv1 = uv[k, 0] - uv[0, 0], uv[k, 1] - uv[0, 1]
            du2, dv2 = uv[k + 1, 0] - uv[0, 0], uv[k + 1, 1] - uv[0, 1]
            area2 += 0.5 * abs(du1 * dv2 - dv1 * du2)
        if area3 > 1e-10 and area2 > 1e-12:
            densities.append(math.sqrt(area2 / area3))
    arr = np.asarray(densities, dtype=np.float64)
    return float(np.percentile(arr, 95) / max(float(np.percentile(arr, 5)), 1e-12))


def test_area_proportional_atlas_rows_uv_density_balancing() -> None:
    # Mixed 10:1 length x 4:1 width hairstyle (40:1 surface area ratio, mimicking long back fall + tiny knots).
    specs: dict[str, dict[str, object]] = {}
    for idx in range(10):
        x = idx * 0.08
        specs[f"long_{idx:02d}"] = {
            "points": [[x, 0.60, 0.0], [x, 0.40, 0.01], [x, 0.20, 0.01], [x, 0.0, 0.0]],
            "width": 0.06,
            "thickness": 0.014,
        }
        specs[f"knot_{idx:02d}"] = {
            "points": [[x, 0.06, 0.05], [x, 0.04, 0.055], [x, 0.02, 0.055], [x, 0.0, 0.05]],
            "width": 0.015,
            "thickness": 0.005,
        }
    guides = hair.hair_guides(guides=specs)

    eq_cards, eq_rep = hair.hair_cards(guides, uv_layout="atlas_rows", uv_density="equal")
    area_cards, area_rep = hair.hair_cards(guides, uv_layout="atlas_rows", uv_density="area")
    assert eq_rep["uv_density"] == "equal"
    assert area_rep["uv_density"] == "area"

    skew_eq = _per_face_texel_density_skew(eq_cards, "uv")
    skew_area = _per_face_texel_density_skew(area_cards, "uv")
    skew_area_uv1 = _per_face_texel_density_skew(area_cards, "uv1")
    assert skew_eq > 4.0, f"expected high skew in equal mode, got {skew_eq:.2f}x"
    assert skew_area < 2.5, f"area mode failed to balance uv0 texel density: {skew_area:.2f}x"
    assert skew_area_uv1 < 2.5, f"area mode failed to balance uv1 texel density: {skew_area_uv1:.2f}x"

    for uv_set in ("uv", "uv1"):
        stats = texture.uv_inspect(area_cards, uv_set=uv_set, resolution=1024)
        assert stats["flipped_triangles"] == 0, f"{uv_set}: {stats}"
        assert math.isfinite(stats["stretch_l2"])
        if uv_set == "uv1":
            assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)
            assert area_rep["min_uv1_width_px_at_1k"] > 0.5

    # Ultra-thin flyaway (1000:1 area ratio) retains readable clamped minimum slot width without collapsing.
    fly_specs = {
        **{
            f"main_{i}": {
                "points": [[i * 0.07, 0.50, 0.0], [i * 0.07, 0.25, 0.01], [i * 0.07, 0.0, 0.0]],
                "width": 0.05,
                "thickness": 0.012,
            }
            for i in range(8)
        },
        "flyaway": {
            "points": [[0.7, 0.02, 0.0], [0.7, 0.01, 0.0], [0.7, 0.0, 0.0]],
            "width": 0.002,
            "thickness": 0.001,
        },
    }
    fly_cards, fly_rep = hair.hair_cards(hair.hair_guides(guides=fly_specs), uv_layout="atlas_rows", uv_density="area")
    assert fly_rep["min_uv_width_px_at_1k"] > 4.0
    assert fly_rep["min_uv1_width_px_at_1k"] > 2.0
    assert texture.uv_inspect(fly_cards, uv_set="uv", resolution=1024)["flipped_triangles"] == 0
    fly_uv1 = texture.uv_inspect(fly_cards, uv_set="uv1", resolution=1024)
    assert fly_uv1["flipped_triangles"] == 0
    assert fly_uv1["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)

    # hair_sheet parity: mixed 10:1 length x 4:1 width rail pairs (20 pairs across 2 rows) balance texel density.
    rail_specs: dict[str, dict[str, object]] = {}
    for idx in range(10):
        x = idx * 0.12
        rail_specs[f"a{idx:02d}_l"] = {"points": [[x - 0.03, 0.60, 0.0], [x - 0.03, 0.30, 0.0], [x - 0.03, 0.0, 0.0]]}
        rail_specs[f"a{idx:02d}_r"] = {"points": [[x + 0.03, 0.60, 0.0], [x + 0.03, 0.30, 0.0], [x + 0.03, 0.0, 0.0]]}
        rail_specs[f"b{idx:02d}_l"] = {
            "points": [[x - 0.0075, 0.06, 0.05], [x - 0.0075, 0.03, 0.05], [x - 0.0075, 0.0, 0.05]]
        }
        rail_specs[f"b{idx:02d}_r"] = {
            "points": [[x + 0.0075, 0.06, 0.05], [x + 0.0075, 0.03, 0.05], [x + 0.0075, 0.0, 0.05]]
        }
    rails = hair.hair_guides(guides=rail_specs)
    pairs = [(2 * k, 2 * k + 1) for k in range(20)]
    sheet_eq, _ = hair.hair_sheet(rails, pairs=pairs, uv_layout="atlas_rows", uv_density="equal")
    sheet_area, sheet_rep = hair.hair_sheet(rails, pairs=pairs, uv_layout="atlas_rows", uv_density="area")
    assert sheet_rep["uv_density"] == "area"
    assert _per_face_texel_density_skew(sheet_eq, "uv") > 6.0
    assert _per_face_texel_density_skew(sheet_area, "uv") < 2.5
    sh_uv1 = texture.uv_inspect(sheet_area, uv_set="uv1", resolution=1024)
    assert sh_uv1["flipped_triangles"] == 0
    assert sh_uv1["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("branches", [2, 3, 4])
@pytest.mark.parametrize("section", ["flat", "crescent", "diamond", "grooved", "grooved twice"])
def test_y_split_asymmetric_steps_zero_uv_flips_and_bounded_stretch(branches: int, section: str) -> None:
    # Regression for 3-way asymmetric-step uv0 crotch flip AND 2-way/3-way crotch stretch_l2 > 118 spike.
    specs: dict[str, dict[str, object]] = {
        "trunk": {
            "points": [[0.0, 1.0, 0.0], [0.0, 0.72, 0.01], [0.0, 0.50, 0.01]],
            "width": 0.06,
            "thickness": 0.016,
        }
    }
    step_y = [0.43, 0.16, 0.34, 0.24][:branches]
    widths = [0.014, 0.032, 0.018, 0.012][:branches]
    for idx in range(branches):
        frac = 2.0 * idx / (branches - 1) - 1.0
        specs[f"c{idx}"] = {
            "parent": "trunk",
            "branch_at": 2,
            "points": [[frac * 0.04, step_y[idx], 0.015], [frac * 0.08, 0.0, 0.02]],
            "width": widths[idx],
            "thickness": 0.009,
        }
    guides = hair.hair_guides(guides=specs)
    cards, rep = hair.hair_cards(guides, **SECTIONS[section], tip="welded_point", uv_layout="atlas_rows")
    assert rep["splits"] == 1
    if section == "flat":
        _, non_manifold, _ = _manifold_audit(cards)
        assert non_manifold == 0
    else:
        assert _manifold_audit(cards) == (0, 0, 0)
        assert _signed_volume(cards) > 0.0

    for uv_set in ("uv", "uv1"):
        stats = texture.uv_inspect(cards, uv_set=uv_set, resolution=1024)
        assert stats["flipped_triangles"] == 0, f"K={branches} {section} {uv_set}: {stats}"
        assert math.isfinite(stats["stretch_l2"]), f"K={branches} {section} {uv_set}: non-finite stretch"
        assert stats["stretch_l2"] < 5.0, f"K={branches} {section} {uv_set}: stretch_l2={stats['stretch_l2']:.2f}"
        if uv_set == "uv1":
            assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)


def _open_fan_guides() -> Geometry:
    fan_specs: dict[str, dict[str, object]] = {}
    for idx in range(5):
        x = (idx - 2) * 0.035
        fan_specs[f"lock_{idx}"] = {
            "points": [
                [x * 0.6, 0.40, 0.0],
                [x * 0.85, 0.28, 0.015],
                [x * 1.0, 0.14, 0.02],
                [x * 1.1, 0.0, 0.01],
            ],
            "width": [0.028, 0.030, 0.026, 0.012],
            "thickness": [0.012, 0.011, 0.009, 0.004],
            "normal": [0.0, 0.0, 1.0],
        }
    fan_guides = hair.hair_guides(guides=fan_specs)
    n_pts = len(fan_guides.point["position"])
    result = fan_guides.replace(
        point={
            "curve_group": np.repeat(np.arange(5, dtype=np.int32), 4),
            "curve_root_uv": np.tile(np.array([0.25, 0.75], dtype=np.float32), (n_pts, 1)),
            "morph/wind": np.tile(np.array([0.01, 0.0, 0.02], dtype=np.float32), (n_pts, 1)),
        },
        whole={"deliver": False, "materials": {"canopy_mat": {"color": [0.2, 0.1, 0.3]}}},
    )
    assert isinstance(result, Geometry)
    return result


def _assert_clean_uvs(mesh: Geometry, label: str, *, max_stretch_l2: float = 20.0) -> None:
    for uv_set in ("uv", "uv1"):
        stats = texture.uv_inspect(mesh, uv_set=uv_set, resolution=1024)
        assert stats["flipped_triangles"] == 0, f"{label} {uv_set}: {stats}"
        assert math.isfinite(stats["stretch_l2"]), f"{label} {uv_set}: non-finite stretch"
        assert stats["stretch_l2"] < max_stretch_l2, f"{label} {uv_set}: stretch_l2={stats['stretch_l2']}"
        if uv_set == "uv1":
            assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("sec", ["flat", "crescent", "diamond", "grooved", "grooved twice"])
@pytest.mark.parametrize("tip", ["welded_point", "quad_chisel", "blunt_cap"])
def test_hair_canopy_open_fan_all_sections_and_tips(sec: str, tip: str) -> None:
    fan_guides = _open_fan_guides()
    canopy, rep = hair.hair_canopy(fan_guides, split_u=0.32, wrap=False, flute_depth=0.25, **SECTIONS[sec], tip=tip)
    _assert_shading_and_dual_uv(canopy)
    assert rep["strands"] == 5
    assert rep["seams_welded"] == 4
    assert rep["wrap"] is False
    if sec == "flat":
        _, non_manifold, _ = _manifold_audit(canopy)
        assert non_manifold == 0
    else:
        assert _manifold_audit(canopy) == (0, 0, 0), f"canopy {sec}/{tip} not watertight manifold"
        assert _signed_volume(canopy) > 0.0
    _assert_clean_uvs(canopy, f"canopy {sec}/{tip}")


def test_hair_canopy_shared_seams_independent_locks_and_staggered_split() -> None:
    fan_guides = _open_fan_guides()
    cres, _ = hair.hair_canopy(fan_guides, split_u=0.32, wrap=False, flute_depth=0.25, section="crescent")
    assert cres.whole.get("materials") == fan_guides.whole.get("materials")
    assert "deliver" not in cres.whole
    assert set(np.unique(cres.face["curve_index"]).tolist()) == {0, 1, 2, 3, 4}
    assert set(np.unique(cres.face["curve_group"]).tolist()) == {0, 1, 2, 3, 4}
    assert "curve_root_uv" in cres.point
    assert "morph/wind" in cres.point
    np.testing.assert_allclose(
        cres.point["morph/wind"],
        np.broadcast_to([0.01, 0.0, 0.02], cres.point["morph/wind"].shape),
        atol=1e-6,
    )
    outer_faces = cres.face["region/outer"]
    sizes = cres.face["size"]
    corner_outer = np.repeat(outer_faces, sizes)
    assert float(cres.corner["uv1"][corner_outer, 0].max()) < 0.5 - 1e-3
    assert float(cres.corner["uv1"][~corner_outer, 0].min()) > 0.5 + 1e-3

    # Shared topological point IDs and smooth normals for u <= split_u vs independent locks for u > split_u.
    pids = cres.point["id"][cres.corner["point"]]
    c_u = cres.point["curve_u"][cres.corner["point"]]
    c_nrm = cres.corner["normal"]
    f_starts = np.cumsum(np.concatenate(([0], sizes[:-1])))
    strand_ids = cres.face["curve_index"]

    def _strand_pids_in_u(si: int, u_lo: float, u_hi: float) -> set[int]:
        out: set[int] = set()
        for fi in np.flatnonzero((strand_ids == si) & outer_faces):
            sl = slice(f_starts[fi], f_starts[fi] + sizes[fi])
            if float(c_u[sl].min()) >= u_lo and float(c_u[sl].max()) <= u_hi:
                out.update(int(p) for p in pids[sl])
        return out

    shared_upper = _strand_pids_in_u(1, 0.0, 0.33) & _strand_pids_in_u(2, 0.0, 0.33)
    assert len(shared_upper) >= 2, "adjacent canopy strands must share welded outer seam vertices for u <= split_u"
    for pid in shared_upper:
        nrms = c_nrm[(pids == pid) & corner_outer]
        if len(nrms) >= 2:
            assert float(np.min(nrms @ nrms[0])) > 0.999
    shared_lower = _strand_pids_in_u(1, 0.50, 1.01) & _strand_pids_in_u(2, 0.50, 1.01)
    assert len(shared_lower) == 0, "detached locks must be independent closed tubes for u > split_u"

    # flute_depth modulates outer seam relief; staggered split_u and reversed input stay watertight.
    flat_shell, _ = hair.hair_canopy(fan_guides, split_u=0.32, flute_depth=0.0, section="crescent")
    deep_flute, _ = hair.hair_canopy(fan_guides, split_u=0.32, flute_depth=0.6, section="crescent")
    assert not np.allclose(flat_shell.point["position"], deep_flute.point["position"])

    staggered, _ = hair.hair_canopy(fan_guides, split_u=[0.22, 0.36, 0.42, 0.36, 0.22], grooves=2)
    assert _manifold_audit(staggered) == (0, 0, 0)
    assert _signed_volume(staggered) > 0.0
    _assert_clean_uvs(staggered, "staggered canopy")

    rev_specs = {
        f"r{4 - i}": {
            "points": [
                [((i - 2) * 0.035) * 0.6, 0.40, 0.0],
                [((i - 2) * 0.035) * 0.85, 0.28, 0.015],
                [((i - 2) * 0.035) * 1.1, 0.0, 0.01],
            ],
            "width": 0.028,
            "thickness": 0.010,
            "normal": [0.0, 0.0, 1.0],
        }
        for i in range(4, -1, -1)
    }
    rev_canopy, _ = hair.hair_canopy(hair.hair_guides(guides=rev_specs), split_u=0.32, section="crescent")
    assert _manifold_audit(rev_canopy) == (0, 0, 0)
    assert _signed_volume(rev_canopy) > 0.0


def test_hair_canopy_wrapped_360_dome_and_late_y_splits() -> None:
    # Closed 360-degree crown dome (wrap=True) with 12 radial guides on a hemisphere.
    dome_specs: dict[str, dict[str, object]] = {}
    n_ring = 12
    for idx in range(n_ring):
        phi = 2.0 * math.pi * idx / n_ring
        cp, sp = math.cos(phi), math.sin(phi)
        pts = []
        nrms = []
        for step, theta in enumerate([0.15, 0.45, 0.85, 1.25, 1.55]):
            rad = 0.11 + 0.005 * step
            x, y, z = rad * math.sin(theta) * cp, rad * math.cos(theta), rad * math.sin(theta) * sp
            pts.append([x, y, z])
            nrms.append([math.sin(theta) * cp, math.cos(theta), math.sin(theta) * sp])
        dome_specs[f"ray_{idx:02d}"] = {
            "points": pts,
            "width": [0.020, 0.032, 0.036, 0.028, 0.012],
            "thickness": [0.010, 0.010, 0.009, 0.007, 0.004],
            "normal": nrms,
        }
    wrapped, wrap_rep = hair.hair_canopy(
        hair.hair_guides(guides=dome_specs), split_u=0.35, wrap=True, flute_depth=0.25, section="crescent"
    )
    _assert_shading_and_dual_uv(wrapped)
    assert wrap_rep["strands"] == n_ring
    assert wrap_rep["seams_welded"] == n_ring
    assert wrap_rep["wrap"] is True
    assert _manifold_audit(wrapped) == (0, 0, 0)
    assert _signed_volume(wrapped) > 0.0
    _assert_clean_uvs(wrapped, "wrap=True dome")

    # Late-u forked Y-splits (2-way and asymmetric 3-way) below split_u.
    fork_specs: dict[str, dict[str, object]] = {
        "g0": {
            "points": [[-0.04, 1.0, 0.0], [-0.04, 0.72, 0.01], [-0.04, 0.45, 0.01]],
            "width": 0.045,
            "thickness": 0.012,
        },
        "g0_a": {
            "parent": "g0",
            "branch_at": 2,
            "points": [[-0.06, 0.25, 0.02], [-0.07, 0.0, 0.02]],
            "width": 0.02,
            "thickness": 0.008,
        },
        "g0_b": {
            "parent": "g0",
            "branch_at": 2,
            "points": [[-0.02, 0.18, 0.02], [-0.015, 0.0, 0.02]],
            "width": 0.022,
            "thickness": 0.008,
        },
        "g1": {
            "points": [[0.04, 1.0, 0.0], [0.04, 0.72, 0.01], [0.04, 0.45, 0.01]],
            "width": 0.05,
            "thickness": 0.014,
        },
        "g1_l": {
            "parent": "g1",
            "branch_at": 2,
            "points": [[0.015, 0.35, 0.015], [0.01, 0.0, 0.02]],
            "width": 0.014,
            "thickness": 0.008,
        },
        "g1_m": {
            "parent": "g1",
            "branch_at": 2,
            "points": [[0.04, 0.15, 0.015], [0.04, 0.0, 0.02]],
            "width": 0.024,
            "thickness": 0.009,
        },
        "g1_r": {
            "parent": "g1",
            "branch_at": 2,
            "points": [[0.065, 0.28, 0.015], [0.075, 0.0, 0.02]],
            "width": 0.014,
            "thickness": 0.008,
        },
    }
    fork_canopy, fork_rep = hair.hair_canopy(
        hair.hair_guides(guides=fork_specs), split_u=0.28, grooves=2, tip="welded_point"
    )
    assert fork_rep["strands"] == 2
    assert fork_rep["seams_welded"] == 1
    assert fork_rep["splits"] == 2
    assert _manifold_audit(fork_canopy) == (0, 0, 0)
    assert _signed_volume(fork_canopy) > 0.0
    _assert_clean_uvs(fork_canopy, "fork canopy", max_stretch_l2=15.0)


def test_unequal_width_fork_uv1_no_inversion_and_ccw_custom_section() -> None:
    # 1. Extreme 80:1 unequal-width 2-way and 3-way forks must keep uv1 u0 < u1, 0 flips, and 0 overlap.
    for child_widths in ([0.08, 0.001], [0.001, 0.08], [0.08, 0.001, 0.08], [0.08, 0.06, 0.0008]):
        specs: dict[str, dict[str, object]] = {
            "trunk": {
                "points": [[0.0, 1.0, 0.0], [0.0, 0.72, 0.01], [0.0, 0.50, 0.01]],
                "width": 0.08,
                "thickness": 0.016,
            }
        }
        k = len(child_widths)
        for idx, cw in enumerate(child_widths):
            frac = 2.0 * idx / (k - 1) - 1.0
            specs[f"c{idx}"] = {
                "parent": "trunk",
                "branch_at": 2,
                "points": [[frac * 0.04, 0.25, 0.015], [frac * 0.07, 0.0, 0.02]],
                "width": cw,
                "thickness": 0.008,
            }
        cards, rep = hair.hair_cards(hair.hair_guides(guides=specs), section="crescent", tip="welded_point")
        assert rep["splits"] == 1
        assert _manifold_audit(cards) == (0, 0, 0)
        for uv_set in ("uv", "uv1"):
            stats = texture.uv_inspect(cards, uv_set=uv_set, resolution=1024)
            assert stats["flipped_triangles"] == 0, f"widths={child_widths} {uv_set}: {stats}"
            assert math.isfinite(stats["stretch_l2"])
            if uv_set == "uv1":
                assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)

    # 2. Both CCW and CW closed custom sections (including rotated start vertex and vertical-walled box)
    # must produce outward normals, positive signed volume, 0 flipped UVs, and 0 UV1 overlap.
    guides = hair.hair_guides(
        guides={
            "s": {"points": [[0.0, 1.0, 0.0], [0.0, 0.5, 0.01], [0.0, 0.0, 0.0]], "width": 0.05, "thickness": 0.016}
        }
    )
    ccw_crescent = [[-1.0, 0.0], [-0.4, -0.35], [0.4, -0.35], [1.0, 0.0], [0.45, 0.85], [-0.45, 0.85]]
    cw_crescent = list(reversed(ccw_crescent))
    ccw_rotated = ccw_crescent[2:] + ccw_crescent[:2]
    ccw_box = [[-1.0, -0.5], [1.0, -0.5], [1.0, 0.5], [-1.0, 0.5]]
    for label, poly in (
        ("ccw_crescent", ccw_crescent),
        ("cw_crescent", cw_crescent),
        ("ccw_rotated", ccw_rotated),
        ("ccw_box", ccw_box),
    ):
        cards, _ = hair.hair_cards(guides, custom_section=poly, custom_closed=True, tip="blunt_cap")
        assert _manifold_audit(cards) == (0, 0, 0), f"{label} not watertight"
        assert _signed_volume(cards) > 0.0, f"{label} inverted inside-out"
        for uv_set in ("uv", "uv1"):
            stats = texture.uv_inspect(cards, uv_set=uv_set, resolution=1024)
            assert stats["flipped_triangles"] == 0, f"{label} {uv_set}: {stats}"
            assert math.isfinite(stats["stretch_l2"])
            if uv_set == "uv1":
                assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)


def test_review_edge_cases_custom_section_validation_and_canopy_sliver_scaling_numpy() -> None:
    guides = hair.hair_guides(
        guides={"s": {"points": [[0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]], "width": 0.04, "thickness": 0.012}}
    )
    # 1. Duplicate adjacent vertices and self-intersecting closed polygons must be rejected.
    with pytest.raises(ValueError, match="duplicate or zero-length"):
        hair.hair_cards(guides, custom_section=[[-1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]], custom_closed=False)
    with pytest.raises(ValueError, match="duplicate or zero-length"):
        hair.hair_cards(
            guides,
            custom_section=[[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, -0.5]],
            custom_closed=True,
        )
    bowtie = [[-1.0, -1.0], [1.0, 2.0], [1.0, -0.5], [-1.0, 0.5]]
    figure8 = [[-1.0, -0.5], [1.0, 0.8], [1.0, -0.5], [0.0, 0.2], [-1.0, 0.8]]
    for bad_poly in (bowtie, figure8):
        with pytest.raises(ValueError, match="self-intersecting"):
            hair.hair_cards(guides, custom_section=bad_poly, custom_closed=True)

    # 2. Curve vertex at u = split_u + 1.2e-6 must not create a micro-sliver or stretch_l2 explosion.
    sliver_guides = hair.hair_guides(
        guides={
            f"g{i}": {
                "points": [
                    [(i - 1) * 0.04, 1.0, 0.0],
                    [(i - 1) * 0.04, 1.0 - (0.30 + 1.2e-6), 0.0],
                    [(i - 1) * 0.04, 0.5, 0.0],
                    [(i - 1) * 0.04, 0.0, 0.0],
                ],
                "width": 0.03,
                "thickness": 0.01,
            }
            for i in range(3)
        }
    )
    canopy_sliver, _ = hair.hair_canopy(sliver_guides, split_u=0.30, section="crescent")
    assert _manifold_audit(canopy_sliver) == (0, 0, 0)
    _assert_clean_uvs(canopy_sliver, "canopy near-split vertex", max_stretch_l2=10.0)

    # 3. custom_section with |x| > 1 (e.g. [-2, 2]) must normalize x in canopy without folding outer canopy faces.
    wide_custom = [[-2.0, 0.0], [-0.9, 0.85], [0.9, 0.85], [2.0, 0.0], [0.8, -0.35], [-0.8, -0.35]]
    wide_canopy, _ = hair.hair_canopy(_open_fan_guides(), split_u=0.32, custom_section=wide_custom, custom_closed=True)
    assert _manifold_audit(wide_canopy) == (0, 0, 0)
    assert _signed_volume(wide_canopy) > 0.0
    _assert_clean_uvs(wide_canopy, "canopy wide custom_section", max_stretch_l2=15.0)
    # Every welded canopy outer face (u <= split_u) on the front fan must point forward (+Z), confirming zero fold.
    c_u = wide_canopy.point["curve_u"][wide_canopy.corner["point"]]
    c_nrm = wide_canopy.corner["normal"]
    c_outer = np.repeat(wide_canopy.face["region/outer"], wide_canopy.face["size"])
    canopy_outer_nrms = c_nrm[c_outer & (c_u <= 0.321)]
    assert len(canopy_outer_nrms) > 0
    assert float(canopy_outer_nrms[:, 2].min()) > 0.5

    # 4. NumPy scalar split_u works cleanly, while bool is explicitly rejected.
    np_canopy, np_rep = hair.hair_canopy(_open_fan_guides(), split_u=np.float32(0.35), section="crescent")
    assert np_rep["strands"] == 5
    assert _manifold_audit(np_canopy) == (0, 0, 0)
    with pytest.raises(TypeError, match="bool"):
        hair.hair_canopy(_open_fan_guides(), split_u=True)


def test_hair_guides_stable_hash_point_ids_survive_guide_addition() -> None:
    guide_b = {"points": [[0.1, 1.0, 0.0], [0.1, 0.5, 0.0], [0.1, 0.0, 0.0]], "width": 0.03}
    guide_a = {"points": [[-0.1, 1.0, 0.0], [-0.1, 0.5, 0.0], [-0.1, 0.0, 0.0]], "width": 0.03}

    only_b = hair.hair_guides(guides={"b": guide_b})
    b_ids = only_b.point["id"].tolist()
    assert len(set(b_ids)) == 3

    # Adding guide "a" (alphabetically before "b") must keep "b"'s point IDs identical.
    with_a = hair.hair_guides(guides={"a": guide_a, "b": guide_b})
    b_mask = with_a.edge["region/b"]
    b_rows = sorted({int(v) for edge in with_a.edge["point"][b_mask] for v in edge})
    assert with_a.point["id"][b_rows].tolist() == b_ids

    # Downstream shape.offset targeting "b"'s tip ID still moves "b" (and leaves "a" untouched).
    a_mask = with_a.edge["region/a"]
    a_rows = sorted({int(v) for edge in with_a.edge["point"][a_mask] for v in edge})
    shifted, _ = shape.offset(with_a, ids=[b_ids[2]], delta=[0.0, 0.0, 0.25], frame="world")
    np.testing.assert_allclose(shifted.point["position"][a_rows], with_a.point["position"][a_rows], atol=1e-6)
    np.testing.assert_allclose(
        shifted.point["position"][b_rows[2]],
        with_a.point["position"][b_rows[2]] + np.array([0.0, 0.0, 0.25], dtype=np.float32),
        atol=1e-6,
    )


def test_hair_sheet_staggered_rails_preserve_exact_authored_endpoints() -> None:
    # Left rail staggered +0.05m ahead of right rail in Y (previously caused ~22.36mm endpoint drift).
    l_pts = [[-0.05, 1.05, 0.0], [-0.05, 0.55, 0.0], [-0.05, 0.05, 0.0]]
    r_pts = [[0.05, 1.00, 0.0], [0.05, 0.50, 0.0], [0.05, 0.00, 0.0]]
    rails = hair.hair_guides(
        guides={
            "left": {"points": l_pts, "thickness": 0.012, "normal": [0.0, 0.0, 1.0]},
            "right": {"points": r_pts, "thickness": 0.012, "normal": [0.0, 0.0, 1.0]},
        }
    )
    sheet, _ = hair.hair_sheet(rails, section="crescent", tip="blunt_cap", samples=3)
    assert _manifold_audit(sheet) == (0, 0, 0)
    assert _signed_volume(sheet) > 0.0
    pos = sheet.point["position"]
    for target in (*l_pts, *r_pts):
        min_dist = float(np.linalg.norm(pos - np.asarray(target, dtype=np.float32), axis=1).min())
        assert min_dist < 1e-5, f"authored rail endpoint {target} drifted by {min_dist * 1000:.2f} mm"


def test_hair_cards_local_edge_region_fidelity_does_not_smear_tip_region() -> None:
    g = hair.hair_guides(
        guides={
            "strand": {
                "points": [[0.0, 1.0, 0.0], [0.0, 0.75, 0.0], [0.0, 0.50, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.0]],
                "width": 0.04,
                "thickness": 0.01,
            }
        }
    )
    # Mark ONLY the last (tip) edge as region/tip.
    g = g.replace(edge={"region/tip": np.array([False, False, False, True], dtype=bool)})
    cards, _ = hair.hair_cards(g, section="crescent", tip="welded_point")
    assert "region/tip" in cards.face
    tip_mask = cards.face["region/tip"]
    assert bool(tip_mask.any())
    assert not bool(tip_mask.all()), "tip-only edge region must not smear across all faces of the strand"

    # Every face tagged region/tip must sit in the lower half (y <= 0.26); upper faces (y >= 0.5) must be untagged.
    pos = cards.point["position"]
    c_pts = cards.corner["point"]
    sizes = cards.face["size"]
    starts = np.cumsum(np.concatenate(([0], sizes[:-1])))
    for fi, is_tip in enumerate(tip_mask.tolist()):
        face_y = pos[c_pts[starts[fi] : starts[fi] + sizes[fi]], 1]
        if is_tip:
            assert float(face_y.max()) <= 0.26
        elif float(face_y.min()) >= 0.50:
            assert not is_tip


def _parted_crown_fixtures(n_right: int = 4, n_left: int = 4, seam_samples: int = 6) -> tuple[Geometry, Geometry]:
    """Curved parting line on a scalp dome with opposing right/left guide banks."""
    seam_pts = [
        [0.015 * math.sin(math.pi * t), 0.12 - 0.02 * (t - 0.5) ** 2, 0.08 - 0.16 * t]
        for t in np.linspace(0.0, 1.0, seam_samples)
    ]
    root_seam = hair.hair_guides(guides={"part": {"points": seam_pts, "normal": [0.0, 1.0, 0.0]}})

    specs: dict[str, dict[str, object]] = {}
    r_ts = [0.5] if n_right == 1 else np.linspace(0.08, 0.92, n_right).tolist()
    l_ts = [0.5] if n_left == 1 else np.linspace(0.08, 0.92, n_left).tolist()
    for idx, t in enumerate(r_ts):
        sx = 0.015 * math.sin(math.pi * t)
        sy = 0.12 - 0.02 * (t - 0.5) ** 2
        sz = 0.08 - 0.16 * t
        specs[f"r_{idx}"] = {
            "points": [
                [sx + 0.018, sy + 0.002, sz],
                [sx + 0.065, sy - 0.015, sz],
                [sx + 0.105, sy - 0.075, sz],
                [sx + 0.115, sy - 0.165, sz],
            ],
            "width": [0.032, 0.034, 0.028, 0.012],
            "thickness": [0.012, 0.011, 0.009, 0.004],
            "normal": [[0.2, 0.98, 0.0], [0.7, 0.71, 0.0], [0.95, 0.31, 0.0], [1.0, 0.0, 0.0]],
        }
    for idx, t in enumerate(l_ts):
        sx = 0.015 * math.sin(math.pi * t)
        sy = 0.12 - 0.02 * (t - 0.5) ** 2
        sz = 0.08 - 0.16 * t
        specs[f"l_{idx}"] = {
            "points": [
                [sx - 0.018, sy + 0.002, sz],
                [sx - 0.065, sy - 0.015, sz],
                [sx - 0.105, sy - 0.075, sz],
                [sx - 0.115, sy - 0.165, sz],
            ],
            "width": [0.032, 0.034, 0.028, 0.012],
            "thickness": [0.012, 0.011, 0.009, 0.004],
            "normal": [[-0.2, 0.98, 0.0], [-0.7, 0.71, 0.0], [-0.95, 0.31, 0.0], [-1.0, 0.0, 0.0]],
        }
    guides = hair.hair_guides(guides=specs)
    return guides, root_seam


def test_hair_canopy_parting_seam_crown_and_per_seam_longitudinal_flute_depth() -> None:
    # 1. Parted crown with wrap=True/False across equal, unequal, single-strand, and dense-seam cases.
    for n_r, n_l, wrap, seam_n in (
        (4, 4, True, 6),
        (4, 4, False, 6),
        (4, 3, True, 6),
        (3, 2, False, 6),
        (5, 3, True, 6),
        (1, 3, True, 6),
        (1, 1, True, 6),
        (4, 4, True, 25),
    ):
        guides, root_seam = _parted_crown_fixtures(n_r, n_l, seam_samples=seam_n)
        canopy, rep = hair.hair_canopy(
            guides,
            split_u=0.35,
            wrap=wrap,
            root_seam=root_seam,
            seam_depth_m=0.004,
            section="crescent",
            tip="welded_point",
        )
        _assert_shading_and_dual_uv(canopy)
        assert rep["parted"] is True
        assert rep["warnings"] == []
        assert rep["wrap"] is wrap
        assert rep["strands"] == n_r + n_l
        assert _manifold_audit(canopy) == (0, 0, 0), f"parted ({n_r},{n_l},wrap={wrap},seam={seam_n}) not watertight"
        assert _signed_volume(canopy) > 0.0
        _assert_clean_uvs(canopy, f"parted ({n_r},{n_l},wrap={wrap},seam={seam_n})", max_stretch_l2=35.0)

        # Verify recessed parting valley sits lower than the raised shoulder rings on both banks,
        # and shared outer parting vertices keep smooth continuous normals across both banks.
        pos = canopy.point["position"]
        c_u = canopy.point["curve_u"]
        c_outer = np.repeat(canopy.face["region/outer"], canopy.face["size"])
        c_pts = canopy.corner["point"]
        c_nrm = canopy.corner["normal"]
        part_pids = np.unique(c_pts[c_outer & (c_u[c_pts] == 0.0) & (np.abs(pos[c_pts, 0]) < 0.017)])
        assert len(part_pids) >= 4
        for pid in part_pids:
            nrms = c_nrm[(c_pts == pid) & c_outer]
            if len(nrms) >= 2:
                assert float(np.min(nrms @ nrms[0])) > 0.999

    # Explicit bank sequence and curve_group attribute name both work identically.
    guides_eq, seam_eq = _parted_crown_fixtures(3, 3)
    bank_seq = [0, 0, 0, 1, 1, 1]
    tagged_guides = guides_eq.replace(point={"curve_group": np.repeat(np.array(bank_seq, dtype=np.int32), 4)})
    c_explicit, _ = hair.hair_canopy(guides_eq, split_u=0.35, wrap=True, root_seam=seam_eq, bank=bank_seq)
    c_attr, _ = hair.hair_canopy(tagged_guides, split_u=0.35, wrap=True, root_seam=seam_eq, bank="curve_group")
    np.testing.assert_allclose(c_explicit.point["position"], c_attr.point["position"], atol=1e-6)

    # seam_depth_m modulates valley recess depth relative to shallow parting.
    shallow, _ = hair.hair_canopy(guides_eq, split_u=0.35, wrap=True, root_seam=seam_eq, seam_depth_m=0.0)
    deep, _ = hair.hair_canopy(guides_eq, split_u=0.35, wrap=True, root_seam=seam_eq, seam_depth_m=0.005)
    assert float(deep.point["position"][:, 1].min()) <= float(shallow.point["position"][:, 1].min()) + 1e-6
    assert not np.allclose(shallow.point["position"], deep.point["position"])


def test_hair_canopy_per_seam_and_longitudinal_flute_depth() -> None:
    # 1. Per-seam and longitudinal flute_depth modes on an open fan canopy.
    fan = _open_fan_guides()  # 5 strands -> 4 seams
    c_per_seam, _ = hair.hair_canopy(fan, split_u=0.35, flute_depth=[0.0, 0.55, 0.55, 0.0])
    c_ramp, _ = hair.hair_canopy(fan, split_u=0.35, flute_depth=(0.0, 0.5))
    c_map_ramp, _ = hair.hair_canopy(fan, split_u=0.35, flute_depth={"root": 0.0, "mid": 0.15, "split": 0.5})
    c_tuples, _ = hair.hair_canopy(
        fan,
        split_u=0.35,
        flute_depth=[(0.0, 0.0, 0.0), (0.0, 0.25, 0.6), (0.0, 0.25, 0.6), (0.0, 0.0, 0.1)],
    )
    c_sparse, _ = hair.hair_canopy(fan, split_u=0.35, flute_depth={1: (0.0, 0.6), 2: 0.4, "default": 0.0})
    for label, mesh in (
        ("per_seam", c_per_seam),
        ("ramp", c_ramp),
        ("map_ramp", c_map_ramp),
        ("tuples", c_tuples),
        ("sparse", c_sparse),
    ):
        assert _manifold_audit(mesh) == (0, 0, 0), f"flute {label} not watertight"
        assert _signed_volume(mesh) > 0.0
        _assert_clean_uvs(mesh, f"flute {label}")

    c_zero, _ = hair.hair_canopy(fan, split_u=0.35, flute_depth=0.0)
    assert not np.allclose(c_per_seam.point["position"], c_zero.point["position"])
    assert not np.allclose(c_ramp.point["position"], c_zero.point["position"])
    assert not np.allclose(c_tuples.point["position"], c_zero.point["position"])
    assert not np.allclose(c_sparse.point["position"], c_zero.point["position"])

    # 3. Tuple vs list disambiguation when len(profile) == n_seams (4 strands -> 3 seams) + bool rejection.
    four_specs = {
        f"s{i}": {
            "points": [
                [(i - 1.5) * 0.04, 0.40, 0.0],
                [(i - 1.5) * 0.04, 0.28, 0.015],
                [(i - 1.5) * 0.04, 0.14, 0.02],
                [(i - 1.5) * 0.04, 0.0, 0.01],
            ],
            "width": 0.03,
            "thickness": 0.012,
            "normal": [0.0, 0.0, 1.0],
        }
        for i in range(4)
    }
    four_guides = hair.hair_guides(guides=four_specs)
    c_tuple_3, _ = hair.hair_canopy(four_guides, split_u=0.45, flute_depth=(0.0, 0.3, 0.9))
    c_map_3, _ = hair.hair_canopy(four_guides, split_u=0.45, flute_depth={"root": 0.0, "mid": 0.3, "split": 0.9})
    c_list_3, _ = hair.hair_canopy(four_guides, split_u=0.45, flute_depth=[0.0, 0.3, 0.9])
    c_override_3, _ = hair.hair_canopy(four_guides, split_u=0.45, flute_depth={0: 0.0, 1: 0.3, 2: 0.9})
    np.testing.assert_allclose(c_tuple_3.point["position"], c_map_3.point["position"], atol=1e-6)
    np.testing.assert_allclose(c_list_3.point["position"], c_override_3.point["position"], atol=1e-6)
    assert not np.allclose(c_tuple_3.point["position"], c_list_3.point["position"])

    for bad_map in (
        {"root": True, "split": 0.4},
        {"root": 0.0, "mid": False, "split": 0.4},
        {"root": 0.0, "split": True},
    ):
        with pytest.raises(TypeError, match="real number"):
            hair.hair_canopy(four_guides, split_u=0.45, flute_depth=bad_map)


@pytest.mark.gpu
def test_hair_cards_opengl_normal_map_bitangent_and_anisotropy_match_derivative_basis(tmp_path: Path) -> None:
    # Verify OpenGL/glTF TBN convention (T=+dP/du, B=-dP/dv, tangent.w=+1, flow=[0,-1]):
    # (a) an OpenGL +G=up normal map tilts normals upward (+Y) matching derivative fallback basis(), and
    # (b) debug.anisotropy with shift=+0.8 matches identically with and without vertex corner["tangent"].
    g = hair.hair_guides(
        guides={
            "card": {
                "points": [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, -0.5, 0.0]],
                "width": 0.6,
                "thickness": 0.01,
                "normal": [0.0, 0.0, 1.0],
            }
        }
    )
    cards, _ = hair.hair_cards(g, section="flat", tip="blunt_cap", uv_layout="single_row")
    assert np.all(cards.corner["tangent"][:, 3] == 1.0)
    np.testing.assert_allclose(cards.corner["flow"], np.tile([0.0, -1.0], (len(cards.corner["flow"]), 1)), atol=1e-6)

    cards_no_tan = cards.replace(corner={"tangent": None})
    # OpenGL +G = up normal map: tangent-space normal tilted strongly toward +B (+Y in world).
    nrm_px = np.broadcast_to(np.array([128, 220, 220, 255], dtype=np.uint8), (8, 8, 4)).copy()
    nrm_img = Image(nrm_px, "linear")

    lib = kata.Library(tmp_path / "lib")
    with_tan_asset = lib.add("with_tan", cards, kind="geometry", **toy.ABOUT)
    no_tan_asset = lib.add("no_tan", cards_no_tan, kind="geometry", **toy.ABOUT)
    nrm_asset = lib.add("nrm_up", nrm_img, kind="image", **toy.ABOUT)

    def _build_char(part_asset: object, tag: str, *, with_normal_map: bool) -> kata.Character:
        open_pbr: dict[str, object] = {
            "base_color": [0.8, 0.8, 0.8],
            "specular_roughness": 0.9,
        }
        char = kata.Character(lib).apply(source.load, "hair", id=f"load_{tag}", value=part_asset)
        if with_normal_map:
            char = char.apply(source.load, "image/nrm", id=f"nrm_{tag}", value=nrm_asset)
            open_pbr["geometry_normal"] = {"image": "image/nrm", "scale": 1.0}
        return char.apply(shading.assign_material, "hair", id=f"assign_{tag}", material="material/hair").apply(
            shading.material_set,
            "material/hair",
            id=f"mat_{tag}",
            open_pbr=open_pbr,
            kata_toon={
                "specular_band": {
                    "strength": 1.0,
                    "width": 0.35,
                    "shift": 0.8,
                    "color": [1.0, 1.0, 1.0],
                    "sharpness": 0.8,
                }
            },
        )

    c_tan = _build_char(with_tan_asset, "tan", with_normal_map=True)
    c_deriv = _build_char(no_tan_asset, "deriv", with_normal_map=True)
    c_aniso_tan = _build_char(with_tan_asset, "aniso_tan", with_normal_map=False)
    c_aniso_deriv = _build_char(no_tan_asset, "aniso_deriv", with_normal_map=False)

    top_lighting = {
        "lights": [{"frame": "camera", "direction": [0.0, 1.0, 0.0], "color": [1.0, 1.0, 1.0], "intensity": 3.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    bot_lighting = {
        "lights": [{"frame": "camera", "direction": [0.0, -1.0, 0.0], "color": [1.0, 1.0, 1.0], "intensity": 3.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    aniso_lighting = {
        "lights": [{"frame": "camera", "direction": [0.0, 0.4, 0.9165], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    aniso_neg_lighting = {
        "lights": [{"frame": "camera", "direction": [0.0, -0.4, 0.9165], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }

    pic_top_tan = kata.render(c_tan, [0, 0], look={"shader": "pbr", "lighting": top_lighting}, size=(32, 32))
    pic_bot_tan = kata.render(c_tan, [0, 0], look={"shader": "pbr", "lighting": bot_lighting}, size=(32, 32))
    pic_top_deriv = kata.render(c_deriv, [0, 0], look={"shader": "pbr", "lighting": top_lighting}, size=(32, 32))
    pic_bot_deriv = kata.render(c_deriv, [0, 0], look={"shader": "pbr", "lighting": bot_lighting}, size=(32, 32))

    top_tan_lum = int(pic_top_tan.images["color"].pixels[16, 16, 0])
    bot_tan_lum = int(pic_bot_tan.images["color"].pixels[16, 16, 0])
    top_deriv_lum = int(pic_top_deriv.images["color"].pixels[16, 16, 0])
    bot_deriv_lum = int(pic_bot_deriv.images["color"].pixels[16, 16, 0])
    assert top_tan_lum > 150, f"OpenGL +G normal map not lit from top: top={top_tan_lum}, bot={bot_tan_lum}"
    assert bot_tan_lum < 10, f"OpenGL +G normal map wrongly lit from bottom: top={top_tan_lum}, bot={bot_tan_lum}"
    assert abs(top_tan_lum - top_deriv_lum) <= 3, f"vertex TBN ({top_tan_lum}) != derivative basis ({top_deriv_lum})"
    assert abs(bot_tan_lum - bot_deriv_lum) <= 3, f"vertex TBN ({bot_tan_lum}) != derivative basis ({bot_deriv_lum})"

    pic_aniso_tan = kata.render(
        c_aniso_tan, [0, 0], look={"shader": "debug.anisotropy", "lighting": aniso_lighting}, size=(32, 32)
    )
    pic_aniso_deriv = kata.render(
        c_aniso_deriv, [0, 0], look={"shader": "debug.anisotropy", "lighting": aniso_lighting}, size=(32, 32)
    )
    pic_aniso_neg_tan = kata.render(
        c_aniso_tan, [0, 0], look={"shader": "debug.anisotropy", "lighting": aniso_neg_lighting}, size=(32, 32)
    )
    pic_aniso_neg_deriv = kata.render(
        c_aniso_deriv, [0, 0], look={"shader": "debug.anisotropy", "lighting": aniso_neg_lighting}, size=(32, 32)
    )
    aniso_tan_lum = int(pic_aniso_tan.images["color"].pixels[16, 16, 0])
    aniso_deriv_lum = int(pic_aniso_deriv.images["color"].pixels[16, 16, 0])
    aniso_neg_tan_lum = int(pic_aniso_neg_tan.images["color"].pixels[16, 16, 0])
    aniso_neg_deriv_lum = int(pic_aniso_neg_deriv.images["color"].pixels[16, 16, 0])
    assert aniso_tan_lum > 200, f"expected bright shifted anisotropy lobe, got {aniso_tan_lum}"
    assert aniso_tan_lum > aniso_neg_tan_lum + 40, (
        f"expected asymmetric shift=+0.8 lobe (+0.4={aniso_tan_lum} vs -0.4={aniso_neg_tan_lum})"
    )
    assert abs(aniso_tan_lum - aniso_deriv_lum) <= 2, (
        f"anisotropy with tangent ({aniso_tan_lum}) != derivative basis ({aniso_deriv_lum})"
    )
    assert abs(aniso_neg_tan_lum - aniso_neg_deriv_lum) <= 2, (
        f"anisotropy neg with tangent ({aniso_neg_tan_lum}) != derivative basis ({aniso_neg_deriv_lum})"
    )


def _face_normals(pos: np.ndarray, cpts: np.ndarray, sizes: np.ndarray, starts: np.ndarray) -> np.ndarray:
    fn = np.zeros((len(sizes), 3), dtype=np.float64)
    for fi, size in enumerate(sizes.tolist()):
        ps = pos[cpts[starts[fi] : starts[fi] + size]]
        cross_sum = np.zeros(3, dtype=np.float64)
        for k in range(1, size - 1):
            cross_sum += np.cross(ps[k] - ps[0], ps[k + 1] - ps[0])
        norm = float(np.linalg.norm(cross_sum))
        fn[fi] = cross_sum / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
    return fn


def _outer_normal_splits(nrm: np.ndarray, cpts: np.ndarray, outer_corner: np.ndarray) -> int:
    by_p: dict[int, list[int]] = {}
    for ci, pi in enumerate(cpts.tolist()):
        if outer_corner[ci]:
            by_p.setdefault(pi, []).append(ci)
    return sum(1 for cis in by_p.values() if len(cis) > 1 and float(np.min(nrm[cis] @ nrm[cis[0]])) < 0.999)


def _outer_normal_splits_and_max_dihedral(mesh: Geometry) -> tuple[int, float]:
    pos = mesh.point["position"].astype(np.float64)
    nrm = mesh.corner["normal"].astype(np.float64)
    cpts = mesh.corner["point"]
    sizes = mesh.face["size"]
    outer = mesh.face["region/outer"].astype(bool)
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    splits = _outer_normal_splits(nrm, cpts, outer[face_of])

    starts = np.cumsum(np.concatenate(([0], sizes[:-1])))
    fn = _face_normals(pos, cpts, sizes, starts)
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, size in enumerate(sizes.tolist()):
        if not outer[fi]:
            continue
        cs = cpts[starts[fi] : starts[fi] + size].tolist()
        for k in range(size):
            a, b = cs[k], cs[(k + 1) % size]
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
    max_dih = max(
        (
            math.degrees(math.acos(float(np.clip(np.dot(fn[fs[0]], fn[fs[1]]), -1.0, 1.0))))
            for fs in edge_faces.values()
            if len(fs) == 2
        ),
        default=0.0,
    )
    return splits, max_dih


def test_hair_canopy_warns_when_bank_roots_sit_on_the_parting_seam() -> None:
    seam_z = np.linspace(-0.045, 0.045, 7)
    root_seam = hair.hair_guides(
        guides={"part": {"points": [[0.0, 0.1, z] for z in seam_z], "normal": [0.0, 1.0, 0.0]}}
    )

    def parted(right_m: float, left_m: float, seam_depth_m: float | None, lift_m: float = 0.0) -> list[str]:
        specs = {
            f"{name}{idx}": {
                "points": [
                    [sign * offset, 0.1 + lift_m, z],
                    [sign * (offset + 0.05), 0.085, z],
                    [sign * (offset + 0.08), 0.0, z],
                ],
                "width": 0.026,
                "thickness": 0.007,
                "normal": [[0.0, 1.0, 0.0], [sign * 0.7, 0.7, 0.0], [sign, 0.0, 0.0]],
            }
            for name, sign, offset in (("a_right", 1.0, right_m), ("b_left", -1.0, left_m))
            for idx, z in enumerate((-0.03, 0.0, 0.03))
        }
        _, report = hair.hair_canopy(
            hair.hair_guides(guides=specs), root_seam=root_seam, bank=[0, 0, 0, 1, 1, 1], seam_depth_m=seam_depth_m
        )
        warnings = report["warnings"]
        assert isinstance(warnings, list)
        return warnings

    (both,) = parted(0.0, 0.0, 0.004)
    assert "strands [0, 1, 2, 3, 4, 5]" in both
    assert "root_seam" in both
    # Height above the seam is not sideways clearance.
    assert len(parted(0.0, 0.0, 0.004, lift_m=0.003)) == 1
    (one_bank,) = parted(0.014, 0.0005, 0.004)
    assert "strands [3, 4, 5]" in one_bank
    # The needed width grows with the seam depth, from a 1 mm floor.
    assert parted(0.0015, 0.0015, 0.004) == []
    assert len(parted(0.0015, 0.0015, 0.008)) == 1
    assert parted(0.014, 0.014, 0.004) == []
    # Without a recess there is no slot to collapse into.
    assert parted(0.0, 0.0, 0.0) == []
    assert parted(0.0, 0.0, None) == []


def _radial_parted_crown_fixtures() -> tuple[Geometry, Geometry]:
    """360-degree parted dome crown whose two banks fan smoothly around front and back of `root_seam`."""
    seam_pts = [[0.0, 0.12 - 0.004 * (2.0 * t - 1.0) ** 2, 0.032 - 0.064 * t] for t in np.linspace(0.0, 1.0, 6)]
    root_seam = hair.hair_guides(guides={"part": {"points": seam_pts, "normal": [0.0, 1.0, 0.0]}})
    specs: dict[str, dict[str, object]] = {}
    angles_deg = [-70.0, -42.0, -14.0, 14.0, 42.0, 70.0]
    for side_name, sign in (("r", 1.0), ("l", -1.0)):
        for idx, deg in enumerate(angles_deg):
            ang = math.radians(deg)
            ca, sa = math.cos(ang), math.sin(ang)
            pts = []
            nrms = []
            for theta_deg in (8.0, 36.0, 68.0, 96.0):
                th = math.radians(theta_deg)
                rad = 0.115
                x = sign * (0.012 * math.cos(th) + rad * math.sin(th) * ca)
                y = 0.12 - rad * (1.0 - math.cos(th))
                z = -((0.028 * math.cos(th) + rad * math.sin(th)) * sa)
                pts.append([x, y, z])
                nrms.append([sign * math.sin(th) * ca, math.cos(th), -math.sin(th) * sa])
            specs[f"{side_name}_{idx}"] = {
                "points": pts,
                "width": [0.024, 0.032, 0.030, 0.012],
                "thickness": [0.010, 0.010, 0.008, 0.004],
                "normal": nrms,
            }
    return hair.hair_guides(guides=specs), root_seam


def test_hair_canopy_smooth_flutes_parted_shoulders_detachment_and_glb_continuity() -> None:
    guides, root_seam = _radial_parted_crown_fixtures()
    for sec in ("crescent", "diamond", "grooved twice"):
        canopy, rep = hair.hair_canopy(
            guides,
            split_u=0.35,
            wrap=True,
            root_seam=root_seam,
            seam_depth_m=0.003,
            flute_depth=(0.2, 0.55, 0.8),
            **SECTIONS[sec],
            tip="welded_point",
        )
        assert rep["parted"] is True
        assert _manifold_audit(canopy) == (0, 0, 0)
        assert _signed_volume(canopy) > 0.0
        _assert_clean_uvs(canopy, f"smooth parted {sec}", max_stretch_l2=35.0)
        outer_splits, max_dih = _outer_normal_splits_and_max_dihedral(canopy)
        if sec == "crescent":
            assert outer_splits == 0, f"{sec} canopy had {outer_splits} outer normal splits across crown/detachment"
            assert max_dih < 72.0, f"{sec} canopy had sharp outer dihedral spike {max_dih:.1f} deg"
        else:
            assert outer_splits > 0, f"{sec} canopy should preserve creased dorsal/groove normal splits"

    # Overlapping wide locks must detach cleanly without crotch inversion and export cleanly to GLB.
    wide_canopy, _ = hair.hair_canopy(
        guides.replace(point={"curve_width": guides.point["curve_width"] * np.float32(1.6)}),
        split_u=0.35,
        wrap=True,
        root_seam=root_seam,
        seam_depth_m=0.003,
        flute_depth=0.5,
        section="crescent",
    )
    assert _manifold_audit(wide_canopy) == (0, 0, 0)
    assert _signed_volume(wide_canopy) > 0.0
    w_splits, w_dih = _outer_normal_splits_and_max_dihedral(wide_canopy)
    assert w_splits == 0
    assert w_dih < 70.0, f"overlapping wide lock detachment inverted crotch: {w_dih:.1f} deg"

    glb_bytes, _ = export_glb({"crown": wide_canopy})
    assert len(glb_bytes) > 0
    # Smooth crescent outer arch must not double GLB vertices down the lock spine.
    packed = packing.from_geometry(wide_canopy)
    n_pos = len(wide_canopy.point["position"])
    assert len(packed["positions"]) < int(1.75 * n_pos)


def test_hair_cards_y_split_smooth_outer_normals_without_pinch() -> None:
    specs: dict[str, dict[str, object]] = {
        "trunk": {
            "points": [[0.0, 1.0, 0.0], [0.0, 0.72, 0.01], [0.0, 0.50, 0.01]],
            "width": 0.055,
            "thickness": 0.0065,
        },
        "left": {
            "parent": "trunk",
            "branch_at": 2,
            "points": [[-0.03, 0.30, 0.015], [-0.06, 0.08, 0.02]],
            "width": 0.026,
            "thickness": 0.006,
        },
        "right": {
            "parent": "trunk",
            "branch_at": 2,
            "points": [[0.03, 0.30, 0.015], [0.06, 0.08, 0.02]],
            "width": 0.026,
            "thickness": 0.006,
        },
    }
    guides = hair.hair_guides(guides=specs)
    for sec, dih_limit in (("crescent", 55.0), ("diamond", 55.0), ("grooved twice", 180.0)):
        cards, rep = hair.hair_cards(guides, **SECTIONS[sec], tip="welded_point")
        assert rep["splits"] == 1
        assert _manifold_audit(cards) == (0, 0, 0)
        assert _signed_volume(cards) > 0.0
        _assert_clean_uvs(cards, f"smooth y_split {sec}", max_stretch_l2=10.0)
        outer_splits, max_dih = _outer_normal_splits_and_max_dihedral(cards)
        if sec == "crescent":
            assert outer_splits == 0, f"{sec} Y-split produced {outer_splits} hard outer normal splits"
        else:
            assert outer_splits > 0, f"{sec} Y-split should preserve creased dorsal/groove normal splits"
        assert max_dih < dih_limit, f"{sec} Y-split produced sharp pinched knee dihedral {max_dih:.1f} deg"


def test_hair_canopy_parted_flat_wrap_guard_and_staggered_offcenter_detach() -> None:
    # P1 #6: 2-strand parted wrap=True with 2-vertex section='flat' is a degenerate 2-gon digon -> rejected cleanly,
    # whereas >=3 strands with flat wrap=True, 2-strand flat wrap=False, and 2-strand closed wrap=True are manifold.
    g2, seam2 = _parted_crown_fixtures(1, 1, seam_samples=4)
    with pytest.raises(ValueError, match="requires at least 3"):
        hair.hair_canopy(g2, root_seam=seam2, section="flat", wrap=True, split_u=0.4)

    flat_open, _ = hair.hair_canopy(g2, root_seam=seam2, section="flat", wrap=False, split_u=0.4)
    bnd_open, nm_open, bad_open = _manifold_audit(flat_open)
    assert nm_open == 0
    assert bad_open == bnd_open

    g3, seam3 = _parted_crown_fixtures(2, 1, seam_samples=4)
    flat_3, _ = hair.hair_canopy(g3, root_seam=seam3, section="flat", wrap=True, split_u=0.4)
    bnd_3, nm_3, bad_3 = _manifold_audit(flat_3)
    assert nm_3 == 0
    assert bad_3 == bnd_3

    g2_closed, _ = hair.hair_canopy(g2, root_seam=seam2, section="diamond", wrap=True, split_u=0.4)
    assert _manifold_audit(g2_closed) == (0, 0, 0)

    # P2 #9: staggered split_u on an off-center custom section eases smoothly without non-manifold edges.
    guides, root_seam = _radial_parted_crown_fixtures()
    staggered = [0.22 if i % 2 == 0 else 0.44 for i in range(12)]
    off_center = [[-0.5, 0.0], [0.1, 0.9], [1.3, 0.0], [0.2, -0.45]]
    stag_canopy, _ = hair.hair_canopy(
        guides,
        root_seam=root_seam,
        wrap=True,
        split_u=staggered,
        custom_section=off_center,
        custom_closed=True,
    )
    assert _manifold_audit(stag_canopy) == (0, 0, 0)
    assert _signed_volume(stag_canopy) > 0.0


def test_hair_shared_slots_mirror_pairing_and_uv_slot_attr() -> None:
    def _region_u0_span(mesh: Geometry, region_name: str) -> tuple[float, float]:
        mask = np.repeat(mesh.face[f"region/{region_name}"], mesh.face["size"])
        u = mesh.corner["uv"][mask, 0]
        return float(u.min()), float(u.max())

    # 1. Automatic .L/.R mirror pairing in hair_cards and hair_canopy under uv_layout="shared_slots".
    mirrored = hair.hair_guides(
        guides={
            "bang.L": {"points": [[0.03, 0.30, 0.02], [0.035, 0.15, 0.025], [0.03, 0.0, 0.02]], "width": 0.028},
            "side.L": {"points": [[0.08, 0.30, 0.0], [0.09, 0.15, 0.0], [0.085, 0.0, 0.0]], "width": 0.028},
            "ahoge": {"points": [[0.0, 0.32, 0.01], [0.0, 0.16, 0.02], [0.0, 0.02, 0.015]], "width": 0.02},
        },
        mirror=True,
    )
    cards, _ = hair.hair_cards(mirrored, uv_layout="shared_slots", uv_slots=8, uv_pad=0.01)
    bang_l = _region_u0_span(cards, "bang.L")
    bang_r = _region_u0_span(cards, "bang.R")
    side_l = _region_u0_span(cards, "side.L")
    side_r = _region_u0_span(cards, "side.R")
    ahoge = _region_u0_span(cards, "ahoge")
    assert bang_l == pytest.approx(bang_r, abs=1e-5)
    assert side_l == pytest.approx(side_r, abs=1e-5)
    assert abs(bang_l[0] - side_l[0]) > 0.1
    assert abs(bang_l[0] - ahoge[0]) > 0.1
    assert abs(side_l[0] - ahoge[0]) > 0.1
    # UV1 stays strictly non-overlapping on closed cards; flat shared cards have zero unintended UV0 overlap.
    assert texture.uv_inspect(cards, uv_set="uv1", resolution=1024)["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)
    flat_cards, _ = hair.hair_cards(mirrored, section="flat", uv_layout="shared_slots", uv_slots=8, uv_pad=0.01)
    flat_uv0 = texture.uv_inspect(flat_cards, uv_set="uv", resolution=1024)
    assert flat_uv0["stacked_overlap_fraction"] > 0.2
    assert flat_uv0["unintended_overlap_fraction"] == 0.0

    # hair_canopy preserves .L/.R shared UV0 slot assignment even after spatial strand reordering.
    canopy_guides = hair.hair_guides(
        guides={
            "bang.L": {"points": [[0.025, 0.30, 0.03], [0.025, 0.15, 0.035], [0.025, 0.0, 0.03]], "width": 0.025},
            "side.L": {"points": [[0.055, 0.30, 0.02], [0.055, 0.15, 0.025], [0.055, 0.0, 0.02]], "width": 0.025},
        },
        mirror=True,
    )
    canopy_mesh, _ = hair.hair_canopy(canopy_guides, split_u=0.35, uv_layout="shared_slots", uv_slots=8)
    assert _region_u0_span(canopy_mesh, "bang.L") == pytest.approx(_region_u0_span(canopy_mesh, "bang.R"), abs=1e-5)
    assert _region_u0_span(canopy_mesh, "side.L") == pytest.approx(_region_u0_span(canopy_mesh, "side.R"), abs=1e-5)
    assert abs(_region_u0_span(canopy_mesh, "bang.L")[0] - _region_u0_span(canopy_mesh, "side.L")[0]) > 0.2
    assert texture.uv_inspect(canopy_mesh, uv_set="uv1", resolution=1024)["overlap_fraction"] == pytest.approx(
        0.0, abs=1e-3
    )

    # 2. Explicit uv_slot_attr groups arbitrary strands across hair_cards, hair_canopy, and hair_sheet.
    n_pts = len(mirrored.point["position"])
    # 5 strands x 3 points each: group strands 0 & 2 into group 10, strands 1 & 3 into group 20, strand 4 into group 10.
    groups = np.zeros(n_pts, dtype=np.int32)
    for reg, gid in (("ahoge", 10), ("bang.L", 10), ("bang.R", 20), ("side.L", 20), ("side.R", 10)):
        verts = sorted({int(v) for e in mirrored.edge["point"][mirrored.edge[f"region/{reg}"]] for v in e})
        groups[verts] = gid
    tagged = mirrored.replace(point={"curve_group": groups})
    cards_attr, _ = hair.hair_cards(tagged, uv_layout="shared_slots", uv_slots=4, uv_slot_attr="curve_group")
    assert _region_u0_span(cards_attr, "ahoge") == pytest.approx(_region_u0_span(cards_attr, "bang.L"), abs=1e-5)
    assert _region_u0_span(cards_attr, "ahoge") == pytest.approx(_region_u0_span(cards_attr, "side.R"), abs=1e-5)
    assert _region_u0_span(cards_attr, "bang.R") == pytest.approx(_region_u0_span(cards_attr, "side.L"), abs=1e-5)
    assert abs(_region_u0_span(cards_attr, "ahoge")[0] - _region_u0_span(cards_attr, "bang.R")[0]) > 0.2
    assert texture.uv_inspect(cards_attr, uv_set="uv1", resolution=1024)["overlap_fraction"] == pytest.approx(
        0.0, abs=1e-3
    )

    # hair_sheet supports both .L/.R pairing and uv_slot_attr.
    rails = hair.hair_guides(
        guides={
            "lock_a_l": {"points": [[0.02, 0.4, 0.0], [0.02, 0.2, 0.0], [0.02, 0.0, 0.0]]},
            "lock_a_r": {"points": [[0.05, 0.4, 0.0], [0.05, 0.2, 0.0], [0.05, 0.0, 0.0]]},
            "lock_b_l": {"points": [[-0.05, 0.4, 0.0], [-0.05, 0.2, 0.0], [-0.05, 0.0, 0.0]]},
            "lock_b_r": {"points": [[-0.02, 0.4, 0.0], [-0.02, 0.2, 0.0], [-0.02, 0.0, 0.0]]},
            "lock_c_l": {"points": [[0.08, 0.4, 0.0], [0.08, 0.2, 0.0], [0.08, 0.0, 0.0]]},
            "lock_c_r": {"points": [[0.11, 0.4, 0.0], [0.11, 0.2, 0.0], [0.11, 0.0, 0.0]]},
        }
    )
    sheet_groups = np.zeros(len(rails.point["position"]), dtype=np.int32)
    for reg, gid in (
        ("lock_a_l", 1),
        ("lock_a_r", 1),
        ("lock_b_l", 1),
        ("lock_b_r", 1),
        ("lock_c_l", 2),
        ("lock_c_r", 2),
    ):
        verts = sorted({int(v) for e in rails.edge["point"][rails.edge[f"region/{reg}"]] for v in e})
        sheet_groups[verts] = gid
    rails_tagged = rails.replace(point={"curve_group": sheet_groups})
    sh, _ = hair.hair_sheet(
        rails_tagged, pairs=[(0, 1), (2, 3), (4, 5)], uv_layout="shared_slots", uv_slots=4, uv_slot_attr="curve_group"
    )
    assert _region_u0_span(sh, "lock_a_l") == pytest.approx(_region_u0_span(sh, "lock_b_l"), abs=1e-5)
    assert abs(_region_u0_span(sh, "lock_a_l")[0] - _region_u0_span(sh, "lock_c_l")[0]) > 0.2
    assert texture.uv_inspect(sh, uv_set="uv1", resolution=1024)["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)


def test_hair_shared_slots_uv_slot_attr_error_parity() -> None:
    guides = hair.hair_guides(
        guides={
            "bang.L": {"points": [[0.025, 0.30, 0.03], [0.025, 0.15, 0.035], [0.025, 0.0, 0.03]], "width": 0.025},
            "side.L": {"points": [[0.055, 0.30, 0.02], [0.055, 0.15, 0.025], [0.055, 0.0, 0.02]], "width": 0.025},
        },
        mirror=True,
    )
    guides_ci = guides.replace(point={"curve_index": np.arange(len(guides.point["position"]), dtype=np.int32)})
    rails = hair.hair_guides(
        guides={
            "lock_a_l": {"points": [[0.02, 0.4, 0.0], [0.02, 0.2, 0.0], [0.02, 0.0, 0.0]]},
            "lock_a_r": {"points": [[0.05, 0.4, 0.0], [0.05, 0.2, 0.0], [0.05, 0.0, 0.0]]},
        }
    )
    rails_ci = rails.replace(point={"curve_index": np.arange(len(rails.point["position"]), dtype=np.int32)})
    for bad_attr in ("missing_col", "id", "curve_index", "region/bang.L"):
        with pytest.raises(ValueError, match="uv_slot_attr"):
            hair.hair_cards(guides_ci, uv_layout="shared_slots", uv_slot_attr=bad_attr)
        with pytest.raises(ValueError, match="uv_slot_attr"):
            hair.hair_canopy(guides_ci, split_u=0.35, uv_layout="shared_slots", uv_slot_attr=bad_attr)
        with pytest.raises(ValueError, match="uv_slot_attr"):
            hair.hair_sheet(rails_ci, uv_layout="shared_slots", uv_slot_attr=bad_attr)
