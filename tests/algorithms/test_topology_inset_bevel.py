"""Tests for native all-quad topology.inset and topology.bevel operators."""

from __future__ import annotations

import math

import numpy as np
import pytest

import kata
from kata.algorithms import topology as topo


def _grid(n: int = 5) -> kata.Geometry:
    points = [[float(i % n), float(i // n), 0.0] for i in range(n * n)]
    faces = [[i, i + 1, i + n + 1, i + n] for i in range(n * (n - 1)) if i % n != n - 1]
    return kata.Geometry.polygons(
        points,
        faces,
        4,
        point_ids=np.arange(len(points), dtype=np.uint64) + 100,
        face_ids=np.arange(len(faces), dtype=np.uint64) + 700,
    )


def _tube(n: int = 8, rings: int = 5) -> kata.Geometry:
    angles = np.arange(n) * (2.0 * np.pi / n)
    points = [[float(np.cos(a)), float(np.sin(a)), float(z)] for z in range(rings) for a in angles]
    faces = [[i, j, j + n, i + n] for i in range((rings - 1) * n) for j in [i + 1 if i % n < n - 1 else i - (n - 1)]]
    return kata.Geometry.polygons(
        points,
        faces,
        4,
        point_ids=np.arange(rings * n, dtype=np.uint64) + 100,
        face_ids=np.arange((rings - 1) * n, dtype=np.uint64) + 700,
    )


def _assert_valid_all_quad(geom: kata.Geometry, report: dict[str, object]) -> None:
    after = report["after"]
    assert isinstance(after, dict)
    assert after["valid"] is True
    assert after["tri_count"] == 0
    assert after["ngon_count"] == 0
    assert after["non_manifold_edges"] == []
    assert after["flipped_faces"] == []
    assert np.all(geom.face["size"] == 4)
    assert after == topo.cage_topology(geom)


def test_inset_single_quad_and_multi_quad_patch() -> None:
    single = _grid(2)
    out, rep = topo.inset(single, faces=[700], thickness_m=0.2)
    _assert_valid_all_quad(out, rep)
    assert rep["after"]["quad_count"] == 5
    assert len(rep["inner_faces"]) == 1
    assert len(rep["border_faces"]) == 4
    assert len(rep["inner_vertices"]) == 4
    assert set(rep["inner_vertices"]) == set(rep["new_vertices"])

    id_to_pos = {int(pid): pos for pid, pos in zip(out.point["id"], out.point["position"], strict=True)}
    inner_pts = np.array([id_to_pos[int(pid)] for pid in rep["inner_vertices"]])
    np.testing.assert_allclose(inner_pts[:, 0].min(), 0.2, atol=1e-6)
    np.testing.assert_allclose(inner_pts[:, 0].max(), 0.8, atol=1e-6)
    np.testing.assert_allclose(inner_pts[:, 1].min(), 0.2, atol=1e-6)
    np.testing.assert_allclose(inner_pts[:, 1].max(), 0.8, atol=1e-6)

    # 2x2 interior patch in a 4x4 face grid (5x5 vertices): center vertex 112 keeps its stable ID.
    grid = _grid(5)
    patch = [705, 706, 709, 710]
    patched, prep = topo.inset(grid, faces=patch, thickness_m=0.2)
    _assert_valid_all_quad(patched, prep)
    assert prep["after"]["quad_count"] == 16 + 8
    assert len(prep["inner_faces"]) == 4
    assert len(prep["border_faces"]) == 8
    assert len(prep["inner_vertices"]) == 8
    assert 112 in set(map(int, patched.point["id"]))
    assert 112 not in set(prep["inner_vertices"])


def test_inset_l_shape_concave_miter() -> None:
    # 3x3 face grid (4x4 vertices); select L-shape of 3 faces sharing corner vertex 105 at (1, 1).
    grid = _grid(4)
    l_faces = [700, 701, 703]
    out, rep = topo.inset(grid, faces=l_faces, thickness_m=0.2)
    _assert_valid_all_quad(out, rep)
    assert rep["after"]["quad_count"] == 9 + 8
    assert len(rep["inner_faces"]) == 3
    assert len(rep["border_faces"]) == 8

    # The concave corner vertex at (1, 1) must miter evenly to (0.8, 0.8, 0.0).
    inner_pos = np.array(
        [out.point["position"][np.flatnonzero(out.point["id"] == pid)[0]] for pid in rep["inner_vertices"]]
    )
    dists = np.linalg.norm(inner_pos - np.array([0.8, 0.8, 0.0]), axis=1)
    assert dists.min() < 1e-5


def test_inset_checkerboard_bowtie_stays_manifold() -> None:
    grid = _grid(3)
    out, rep = topo.inset(grid, faces=[700, 703], thickness_m=0.2)
    _assert_valid_all_quad(out, rep)
    assert rep["after"]["quad_count"] == 4 + 8
    assert len(rep["inner_vertices"]) == 8
    # Center vertex 104 remains untouched and shared by the two unselected quads and four border quads.
    assert 104 in set(map(int, out.point["id"]))


def test_inset_open_boundary_true_vs_false_preserves_midline() -> None:
    grid = _grid(3)
    # Left column faces [700, 702] touch the x=0 open boundary along vertices (100, 103, 106).
    out_true, rep_true = topo.inset(grid, faces=[700, 702], thickness_m=0.2, boundary=True)
    _assert_valid_all_quad(out_true, rep_true)
    assert len(rep_true["border_faces"]) == 6

    out_false, rep_false = topo.inset(grid, faces=[700, 702], thickness_m=0.2, boundary=False)
    _assert_valid_all_quad(out_false, rep_false)
    assert len(rep_false["border_faces"]) == 2
    # All points originally on the x=0 midline stay bit-exact at x=0.0, with zero T-junctions.
    midline_x = [float(p[0]) for p in out_false.point["position"] if abs(p[0]) < 1e-3]
    assert len(midline_x) == 3
    assert all(x == 0.0 for x in midline_x)

    # Single face touching x=0 in the middle row of a 3x3 face grid (unselected faces above & below).
    grid4 = _grid(4)
    out_mid, rep_mid = topo.inset(grid4, faces=[703], thickness_m=0.2, boundary=False)
    _assert_valid_all_quad(out_mid, rep_mid)
    assert len(rep_mid["border_faces"]) == 3
    # Both x=0 rim vertices slid strictly along x=0 without leaving the plane.
    x0_pts = out_mid.point["position"][np.abs(out_mid.point["position"][:, 0]) < 1e-4]
    assert len(x0_pts) == 6
    assert np.all(x0_pts[:, 0] == 0.0)


def test_inset_pure_extrude_and_recessed_pocket() -> None:
    grid = _grid(4)
    # Pure normal extrude (thickness_m=0.0, depth_m=0.05) on center face 704.
    extruded, erep = topo.inset(grid, faces=[704], thickness_m=0.0, depth_m=0.05)
    _assert_valid_all_quad(extruded, erep)
    assert erep["after"]["quad_count"] == 9 + 4
    inner_z = [
        float(extruded.point["position"][np.flatnonzero(extruded.point["id"] == pid)[0], 2])
        for pid in erep["inner_vertices"]
    ]
    np.testing.assert_allclose(inner_z, 0.05, atol=1e-6)

    # Recessed pocket (thickness_m=0.15, depth_m=-0.05) on a 2x2 patch (with interior vertex 112).
    grid5 = _grid(5)
    pocket, prep = topo.inset(grid5, faces=[705, 706, 709, 710], thickness_m=0.15, depth_m=-0.05)
    _assert_valid_all_quad(pocket, prep)
    center_row = int(np.flatnonzero(pocket.point["id"] == 112)[0])
    np.testing.assert_allclose(pocket.point["position"][center_row], [2.0, 2.0, -0.05], atol=1e-6)


def test_inset_uv_seam_safety_and_clamping() -> None:
    # Each quad has its own [0, 1]^2 UV island (interior edges are UV seams).
    grid = _grid(3).replace(corner={"uv": np.tile([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], (4, 1))})
    # Single-face inset interpolates smoothly inside its own UV island.
    one, rep_one = topo.inset(grid, faces=[700], thickness_m=0.2)
    _assert_valid_all_quad(one, rep_one)
    assert np.all((one.corner["uv"] >= -1e-6) & (one.corner["uv"] <= 1.0 + 1e-6))

    # Cross-seam two-face inset never bleeds UVs across the seam between face 700 and 701.
    two, rep_two = topo.inset(grid, faces=[700, 701], thickness_m=0.2)
    _assert_valid_all_quad(two, rep_two)
    assert np.all((two.corner["uv"] >= -1e-6) & (two.corner["uv"] <= 1.0 + 1e-6))
    # Shared inner vertices along the seam retain exact 0.0 on right island and 1.0 on left island.
    uv_x = np.round(two.corner["uv"][:, 0], 4)
    assert 0.0 in uv_x
    assert 1.0 in uv_x

    # Huge thickness safely clamps without inverting the inner quad.
    clamped, crep = topo.inset(_grid(2), faces=[700], thickness_m=10.0)
    _assert_valid_all_quad(clamped, crep)
    inner_pts = np.array(
        [clamped.point["position"][np.flatnonzero(clamped.point["id"] == pid)[0]] for pid in crep["inner_vertices"]]
    )
    assert (inner_pts[:, 0].max() - inner_pts[:, 0].min()) > 0.05


def test_inset_validation_errors() -> None:
    grid = _grid(3)
    with pytest.raises(ValueError, match="at least one face"):
        topo.inset(grid, faces=[], thickness_m=0.1)
    with pytest.raises(ValueError, match="duplicate face"):
        topo.inset(grid, faces=[700, 700], thickness_m=0.1)
    with pytest.raises(ValueError, match="unknown face ID"):
        topo.inset(grid, faces=[9999], thickness_m=0.1)
    with pytest.raises(ValueError, match="thickness_m"):
        topo.inset(grid, faces=[700], thickness_m=-0.1)
    with pytest.raises(ValueError, match="thickness_m"):
        topo.inset(grid, faces=[700], thickness_m=math.nan)
    with pytest.raises(ValueError, match="depth_m"):
        topo.inset(grid, faces=[700], thickness_m=0.1, depth_m=math.inf)
    with pytest.raises(ValueError, match="non-zero"):
        topo.inset(grid, faces=[700], thickness_m=0.0, depth_m=0.0)


def test_bevel_closed_loop_and_trace_loop_roundtrip() -> None:
    tube = _tube(n=8, rings=5)
    traced = topo.trace_loop(tube, (108, 109), mode="loop")
    assert traced["closed"] is True
    assert len(traced["point_ids"]) == 8

    out1, rep1 = topo.bevel(tube, vertices=traced["point_ids"], width_m=0.2, closed=True, segments=1)
    _assert_valid_all_quad(out1, rep1)
    assert rep1["center_vertices"] == []
    assert len(rep1["flank_vertices"]) == 16
    assert len(rep1["bevel_faces"]) == 8
    assert rep1["after"]["quad_count"] == 32 + 8

    out2, rep2 = topo.bevel(tube, vertices=traced["point_ids"], width_m=0.2, closed=True, segments=2)
    _assert_valid_all_quad(out2, rep2)
    assert rep2["center_vertices"] == traced["point_ids"]
    assert len(rep2["flank_vertices"]) == 16
    assert len(rep2["bevel_faces"]) == 16
    assert rep2["after"]["quad_count"] == 32 + 16


def test_bevel_boundary_to_boundary_open_chain() -> None:
    grid = _grid(4)
    # Column x=1 from y=0 to y=3: point IDs 101, 105, 109, 113.
    traced = topo.trace_loop(grid, (101, 105), mode="loop")
    assert traced["closed"] is False
    assert traced["point_ids"] == [101, 105, 109, 113]

    out1, rep1 = topo.bevel(grid, vertices=traced["point_ids"], width_m=0.2, closed=False, segments=1)
    _assert_valid_all_quad(out1, rep1)
    assert rep1["center_vertices"] == []
    assert len(rep1["bevel_faces"]) == 3
    assert rep1["after"]["quad_count"] == 9 + 3

    out2, rep2 = topo.bevel(grid, vertices=traced["point_ids"], width_m=0.2, closed=False, segments=2)
    _assert_valid_all_quad(out2, rep2)
    assert rep2["center_vertices"] == traced["point_ids"]
    assert len(rep2["bevel_faces"]) == 6
    assert rep2["after"]["quad_count"] == 9 + 6


def test_bevel_open_interior_chain_all_quad_termination_and_segments1_rejection() -> None:
    grid = _grid(5)
    # Multi-edge open interior chain: (1,1)->(1,2)->(1,3) = [106, 111, 116].
    with pytest.raises(ValueError, match="segments=2"):
        topo.bevel(grid, vertices=[106, 111, 116], width_m=0.2, closed=False, segments=1)

    out2, rep2 = topo.bevel(grid, vertices=[106, 111, 116], width_m=0.2, closed=False, segments=2)
    _assert_valid_all_quad(out2, rep2)
    assert {106, 111, 116} <= set(rep2["center_vertices"])
    assert len(rep2["center_vertices"]) == 5  # 3 original + 2 kite cap centers
    assert rep2["after"]["quad_count"] == 16 + 8  # 4 strip quads + 4 kite cap quads

    # Single interior edge: [106, 111].
    out_one, rep_one = topo.bevel(grid, vertices=[106, 111], width_m=0.2, closed=False, segments=2)
    _assert_valid_all_quad(out_one, rep_one)
    assert rep_one["after"]["quad_count"] == 16 + 6

    # Half-open chain: boundary start 101 to interior end 111.
    out_half, rep_half = topo.bevel(grid, vertices=[101, 106, 111], width_m=0.2, closed=False, segments=2)
    _assert_valid_all_quad(out_half, rep_half)
    assert rep_half["after"]["quad_count"] == 16 + 6

    # Clamp safety on tight mesh: absurdly large width_m never inverts or breaks manifoldness.
    clamped, crep = topo.bevel(grid, vertices=[106, 111, 116], width_m=10.0, closed=False, segments=2)
    _assert_valid_all_quad(clamped, crep)


def test_bevel_closed_single_quad_loop_and_pole_chain() -> None:
    # Closed 4-edge loop around the center quad of a 4x4 vertex grid.
    grid = _grid(4)
    for segments in (1, 2):
        out, rep = topo.bevel(grid, vertices=[105, 106, 110, 109], width_m=0.2, closed=True, segments=segments)
        _assert_valid_all_quad(out, rep)
        assert len(rep["bevel_faces"]) == 4 * segments

    # Single boundary-to-boundary edge on a 2x1 quad strip.
    strip = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[10, 11, 12, 13, 14, 15],
        face_ids=[20, 21],
    )
    for segments in (1, 2):
        out, rep = topo.bevel(strip, vertices=[11, 14], width_m=0.2, closed=False, segments=segments)
        _assert_valid_all_quad(out, rep)
        assert rep["after"]["quad_count"] == 2 + segments

    # Create a 3-pole / 5-pole pair via reroute on a 7x7 grid and bevel through the 5-pole.
    grid7 = _grid(7)
    rotated, _ = topo.reroute(grid7, edge=(123, 124), to=116)
    poles = {p["point_id"]: p["valence"] for p in topo.cage_topology(rotated)["pole_sites"]}
    assert poles[116] == 5
    # Open interior chain passing through 5-pole 116 along the rerouted edge: 109 -> 116 -> 131.
    out_pole, rep_pole = topo.bevel(rotated, vertices=[109, 116, 131], width_m=0.15, closed=False, segments=2)
    _assert_valid_all_quad(out_pole, rep_pole)


def test_inset_curved_tube_patch_and_open_rim() -> None:
    tube = _tube(n=8, rings=5)
    # Inset a curved 2x2 patch on the cylinder wall with outward depth.
    out, rep = topo.inset(tube, faces=[708, 709, 716, 717], thickness_m=0.1, depth_m=0.05)
    _assert_valid_all_quad(out, rep)
    assert rep["after"]["quad_count"] == 32 + 8

    # Inset a patch touching the z=0 open rim with boundary=False: rim vertices remain at z=0.0.
    rim_out, rim_rep = topo.inset(tube, faces=[700, 701], thickness_m=0.1, depth_m=0.0, boundary=False)
    _assert_valid_all_quad(rim_out, rim_rep)
    z0 = rim_out.point["position"][np.abs(rim_out.point["position"][:, 2]) < 1e-4]
    assert np.all(z0[:, 2] == 0.0)


def test_bevel_validation_errors() -> None:
    grid = _grid(4)
    with pytest.raises(ValueError, match="width_m"):
        topo.bevel(grid, vertices=[101, 105, 109, 113], width_m=0.0)
    with pytest.raises(ValueError, match="width_m"):
        topo.bevel(grid, vertices=[101, 105, 109, 113], width_m=-0.1)
    with pytest.raises(ValueError, match="width_m"):
        topo.bevel(grid, vertices=[101, 105, 109, 113], width_m=math.nan)
    with pytest.raises(ValueError, match="segments"):
        topo.bevel(grid, vertices=[101, 105, 109, 113], width_m=0.1, segments=3)
    with pytest.raises(ValueError, match="interior edges"):
        topo.bevel(grid, vertices=[100, 101, 102], width_m=0.1, segments=1)
    with pytest.raises(ValueError, match="distinct vertices"):
        topo.bevel(grid, vertices=[101], width_m=0.1, segments=1)
    with pytest.raises(ValueError, match="unknown point ID"):
        topo.bevel(grid, vertices=[101, 9999], width_m=0.1, segments=1)
