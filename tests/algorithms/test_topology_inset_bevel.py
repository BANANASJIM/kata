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


def _cube() -> kata.Geometry:
    points = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
    faces = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    return kata.Geometry.polygons(
        points,
        faces,
        4,
        point_ids=np.arange(8, dtype=np.uint64) + 10,
        face_ids=np.arange(6, dtype=np.uint64) + 700,
    )


def _assert_positive_z_areas(geom: kata.Geometry, *, check_quad_corners: bool = True) -> None:
    pts = geom.point["position"]
    corners = geom.corner["point"]
    offset = 0
    for sz in geom.face["size"]:
        n = int(sz)
        poly = corners[offset : offset + n]
        offset += n
        for k in range(1, n - 1):
            p0, p1, p2 = pts[poly[0]], pts[poly[k]], pts[poly[k + 1]]
            area = 0.5 * float(np.cross(p1 - p0, p2 - p0)[2])
            assert area > 1e-6, f"non-positive fan triangle area {area}"
        if check_quad_corners and n == 4:
            for k in range(4):
                p0, p1, p2 = pts[poly[k]], pts[poly[(k + 1) % 4]], pts[poly[(k + 2) % 4]]
                area = 0.5 * float(np.cross(p1 - p0, p2 - p0)[2])
                assert area > 1e-6, f"non-positive quad corner triangle area {area}"


def test_inset_non_inversion_on_tapered_quad_triangle_and_l_shapes() -> None:
    # Tapered quad with narrow top edge under extreme thickness.
    tapered = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.6, 1.0, 0.0], [0.4, 1.0, 0.0]],
        [[0, 1, 2, 3]],
        4,
        point_ids=[10, 11, 12, 13],
        face_ids=[700],
    )
    out_taper, rep_taper = topo.inset(tapered, faces=[700], thickness_m=10.0)
    _assert_valid_all_quad(out_taper, rep_taper)
    _assert_positive_z_areas(out_taper)

    # Equilateral triangle (side=1.0) under extreme thickness.
    tri = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, math.sqrt(3.0) / 2.0, 0.0]],
        [[0, 1, 2]],
        3,
        point_ids=[10, 11, 12],
        face_ids=[700],
    )
    out_tri, rep_tri = topo.inset(tri, faces=[700], thickness_m=10.0)
    assert rep_tri["after"]["valid"] is True
    assert rep_tri["after"]["non_manifold_edges"] == []
    assert rep_tri["after"]["flipped_faces"] == []
    _assert_positive_z_areas(out_tri)

    # 3x3-minus-1 L-shape (8 faces) and 3-face L-shape under extreme thickness.
    grid4 = _grid(4)
    out_l8, rep_l8 = topo.inset(grid4, faces=[700, 701, 702, 703, 704, 705, 706, 707], thickness_m=10.0)
    _assert_valid_all_quad(out_l8, rep_l8)
    _assert_positive_z_areas(out_l8)

    out_l3, rep_l3 = topo.inset(grid4, faces=[700, 701, 703], thickness_m=10.0)
    _assert_valid_all_quad(out_l3, rep_l3)
    _assert_positive_z_areas(out_l3)


def test_inset_empty_rim_rejection_and_closed_extrude() -> None:
    cube = _cube()
    all_cube_faces = [700, 701, 702, 703, 704, 705]
    with pytest.raises(ValueError, match="no rim edges"):
        topo.inset(cube, faces=all_cube_faces, thickness_m=0.1, depth_m=0.0)

    # Non-zero depth on all faces of a closed mesh cleanly offsets the shell.
    offset_cube, rep_cube = topo.inset(cube, faces=all_cube_faces, thickness_m=0.0, depth_m=0.1)
    _assert_valid_all_quad(offset_cube, rep_cube)
    assert rep_cube["border_faces"] == []

    # Open mesh selecting all faces with boundary=False and depth_m=0.0 rejects cleanly.
    grid2 = _grid(2)
    with pytest.raises(ValueError, match="no rim edges"):
        topo.inset(grid2, faces=[700], thickness_m=0.1, depth_m=0.0, boundary=False)


def test_bevel_rejects_folding_open_interior_chains_and_allows_bend() -> None:
    grid5 = _grid(5)
    # 3-edge horseshoe around a single quad on 5x5 grid.
    with pytest.raises(ValueError, match="shoulder"):
        topo.bevel(grid5, vertices=[106, 111, 112, 107], width_m=0.2, closed=False, segments=2)

    # 3-edge open chain around 3 sides of a cube face.
    cube = _cube()
    with pytest.raises(ValueError, match="shoulder"):
        topo.bevel(cube, vertices=[10, 11, 12, 13], width_m=0.1, closed=False, segments=2)

    # 5-edge C-shape on 5x5 grid whose endpoints are shoulders of each other.
    with pytest.raises(ValueError, match="shoulder"):
        topo.bevel(grid5, vertices=[106, 111, 116, 117, 112, 107], width_m=0.2, closed=False, segments=2)

    # Valid 2-edge 90-degree interior bend still produces a valid all-quad manifold mesh.
    out_bend, rep_bend = topo.bevel(grid5, vertices=[106, 111, 112], width_m=0.2, closed=False, segments=2)
    _assert_valid_all_quad(out_bend, rep_bend)


def test_bevel_uv_seam_rejection_and_zero_bleed() -> None:
    # Two islands separated by a wide [0.2, 0.8] UV gutter along column x=1.
    grid3 = _grid(3)
    island_left = np.array([[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]], dtype=np.float32)
    island_right = np.array([[0.8, 0.8], [1.0, 0.8], [1.0, 1.0], [0.8, 1.0]], dtype=np.float32)
    uv = np.vstack([island_left, island_right, island_left, island_right])
    seamed = grid3.replace(corner={"uv": uv})

    out1, rep1 = topo.bevel(seamed, vertices=[101, 104, 107], width_m=0.2, closed=False, segments=1)
    _assert_valid_all_quad(out1, rep1)
    u1 = out1.corner["uv"][:, 0]
    assert not np.any((u1 > 0.2 + 1e-5) & (u1 < 0.8 - 1e-5))
    assert any("UV seam" in w for w in rep1.get("warnings", ()))

    out2, rep2 = topo.bevel(seamed, vertices=[101, 104, 107], width_m=0.2, closed=False, segments=2)
    _assert_valid_all_quad(out2, rep2)
    u = out2.corner["uv"][:, 0]
    assert not np.any((u > 0.2 + 1e-5) & (u < 0.8 - 1e-5))

    # 3-quad boundary fan meeting at boundary vertex 10 with a UV seam between quad 1 and quad 2.
    fan_pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.5, 0.8, 0.0],
        [0.5, 1.0, 0.0],
        [0.0, 1.6, 0.0],
        [-0.5, 1.0, 0.0],
        [-1.5, 0.8, 0.0],
        [-1.0, 0.0, 0.0],
    ]
    fan_faces = [[0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6, 7]]
    fan_uv = np.vstack([island_left, island_left, island_right])
    fan = kata.Geometry.polygons(
        fan_pts,
        fan_faces,
        4,
        point_ids=np.arange(8, dtype=np.uint64) + 10,
        face_ids=[700, 701, 702],
    ).replace(corner={"uv": fan_uv})
    # Bevel interior edge (10, 13) between quad 0 and quad 1: right sector has [quad 1, quad 2] spanning the UV seam.
    fan_out, fan_rep = topo.bevel(fan, vertices=[10, 13], width_m=0.15, closed=False, segments=2)
    _assert_valid_all_quad(fan_out, fan_rep)
    u_fan = fan_out.corner["uv"][:, 0]
    assert not np.any((u_fan > 0.2 + 1e-5) & (u_fan < 0.8 - 1e-5))

    # Interior 5-pole whose >=3-face sector spans a UV seam must not bleed into the gutter.
    grid7 = _grid(7)
    rotated, _ = topo.reroute(grid7, edge=(123, 124), to=116)
    n_faces = len(rotated.face["size"])
    rot_uv = np.vstack([island_left if i % 2 == 0 else island_right for i in range(n_faces)])
    seamed_pole = rotated.replace(corner={"uv": rot_uv})
    pole_out, pole_rep = topo.bevel(seamed_pole, vertices=[109, 116, 131], width_m=0.15, closed=False, segments=2)
    _assert_valid_all_quad(pole_out, pole_rep)
    u_pole = pole_out.corner["uv"][:, 0]
    assert not np.any((u_pole > 0.2 + 1e-5) & (u_pole < 0.8 - 1e-5))


def test_bevel_triangle_single_face_sector_positive_area_and_ngon_end_rejection() -> None:
    # Central equilateral triangle surrounded by 3 quads so its 3 edges are interior.
    r_in = 1.0
    r_out = 2.0
    angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    pts = [[r_in * math.cos(a), r_in * math.sin(a), 0.0] for a in angles] + [
        [r_out * math.cos(a), r_out * math.sin(a), 0.0] for a in angles
    ]
    # Face 0: central triangle [0, 1, 2]; faces 1..3: surrounding quads.
    corners = [0, 1, 2, 1, 0, 3, 4, 2, 1, 4, 5, 0, 2, 5, 3]
    tri_ring = kata.Geometry.polygons(
        pts,
        corners,
        [3, 4, 4, 4],
        point_ids=[10, 11, 12, 13, 14, 15],
        face_ids=[700, 701, 702, 703],
    )
    for segments in (1, 2):
        out, rep = topo.bevel(tri_ring, vertices=[10, 11, 12], width_m=0.25, closed=True, segments=segments)
        assert rep["after"]["valid"] is True
        assert rep["after"]["non_manifold_edges"] == []
        assert rep["after"]["flipped_faces"] == []
        assert rep["after"]["tri_count"] == 1
        assert rep["after"]["quad_count"] == 3 + 3 * segments
        _assert_positive_z_areas(out)

    # Interior bevel ending on a pentagon (5-gon) end face rejects cleanly.
    pent_pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.5, 0.8, 0.0],
        [0.5, 1.4, 0.0],
        [-0.5, 0.8, 0.0],
        [1.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [-1.2, 0.0, 0.0],
        [2.0, -1.0, 0.0],
        [2.2, 0.0, 0.0],
    ]
    # Vertex 0 and 1 are interior (closed fans); edge (0, 1) borders pentagon [0, 1, 2, 3, 4] and quad [1, 0, 6, 5].
    pent_corners = [
        0,
        1,
        2,
        3,
        4,
        1,
        0,
        6,
        5,
        0,
        4,
        8,
        7,
        0,
        7,
        6,
        1,
        5,
        9,
        10,
        1,
        10,
        2,
    ]
    pent_mesh = kata.Geometry.polygons(
        pent_pts,
        pent_corners,
        [5, 4, 4, 3, 4, 3],
        point_ids=np.arange(11, dtype=np.uint64) + 10,
        face_ids=np.arange(6, dtype=np.uint64) + 700,
    )
    with pytest.raises(ValueError, match="quad end faces"):
        topo.bevel(pent_mesh, vertices=[10, 11], width_m=0.1, closed=False, segments=2)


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


def test_bevel_and_inset_report_and_warn_on_clamping() -> None:
    grid = _grid(4)
    # Normal bevel reports zero clamping and finite max_width_m without warnings.
    _, ok_bevel = topo.bevel(grid, vertices=[101, 105, 109, 113], width_m=0.2, segments=1)
    assert ok_bevel["clamped_vertices"] == 0
    assert ok_bevel["max_width_m"] == pytest.approx(0.9, abs=1e-5)
    assert ok_bevel["warnings"] == []

    # Oversized bevel reports clamped_vertices, max_width_m, and an actionable warning.
    _, clamped_bevel = topo.bevel(grid, vertices=[101, 105, 109, 113], width_m=5.0, segments=1)
    assert clamped_bevel["clamped_vertices"] == 8
    assert clamped_bevel["max_width_m"] == pytest.approx(0.9, abs=1e-5)
    assert any("clamped" in w and "max unclamped width_m" in w for w in clamped_bevel["warnings"])

    # Interior segments=2 with small width hitting MIN_KITE_FRAC does not falsely warn.
    grid5 = _grid(5)
    _, kite_ok = topo.bevel(grid5, vertices=[106, 111, 116], width_m=0.05, segments=2)
    assert kite_ok["clamped_vertices"] == 0
    assert kite_ok["warnings"] == []

    # Normal inset reports zero clamping; oversized inset warns with clamped_vertices and max_thickness_m.
    single = _grid(2)
    _, ok_inset = topo.inset(single, faces=[700], thickness_m=0.2)
    assert ok_inset["clamped_vertices"] == 0
    assert ok_inset["max_thickness_m"] == pytest.approx(0.45, abs=1e-5)
    assert ok_inset["warnings"] == []

    _, clamped_inset = topo.inset(single, faces=[700], thickness_m=5.0)
    assert clamped_inset["clamped_vertices"] == 4
    assert clamped_inset["max_thickness_m"] == pytest.approx(0.45, abs=1e-5)
    assert any("clamped" in w and "max unclamped thickness_m" in w for w in clamped_inset["warnings"])

    # Pure normal extrude (thickness_m=0.0) has no clamping and max_thickness_m is None.
    _, ext_rep = topo.inset(grid, faces=[704], thickness_m=0.0, depth_m=0.1)
    assert ext_rep["clamped_vertices"] == 0
    assert ext_rep["max_thickness_m"] is None
    assert ext_rep["warnings"] == []
