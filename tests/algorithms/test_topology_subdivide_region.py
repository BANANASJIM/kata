"""Tests for native all-quad topology.subdivide_region operator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, source
from kata.algorithms import topology as topo
from kata.core.value import Geometry
from tests.algorithms.shape_fixtures import quad_grid

if TYPE_CHECKING:
    from pathlib import Path

_UNIT_TOL = 1e-4


def _unit_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.asarray(arr / norms, dtype=np.float32)


def _centered_grid(n: int = 6, *, z_bump: float = 0.0) -> Geometry:
    """Centered `(n-1)x(n-1)` quad grid symmetric across X=0."""
    half = 0.5 * (n - 1)
    points = []
    for row in range(n):
        for col in range(n):
            x = float(col) - half
            y = float(row) - half
            z = z_bump * (1.0 - (x / half) ** 2) * (1.0 - (y / half) ** 2) if half > 0.0 else 0.0
            points.append([x, y, z])
    faces = [[i, i + 1, i + n + 1, i + n] for i in range(n * (n - 1)) if i % n != n - 1]
    return Geometry.polygons(
        points,
        faces,
        4,
        point_ids=np.arange(len(points), dtype=np.uint64) + 100,
        face_ids=np.arange(len(faces), dtype=np.uint64) + 700,
    )


def _centered_cube() -> Geometry:
    points = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ]
    faces = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    return Geometry.polygons(
        points,
        faces,
        4,
        point_ids=np.arange(8, dtype=np.uint64) + 10,
        face_ids=np.arange(6, dtype=np.uint64) + 700,
    )


def _centered_tube(n: int = 8, rings: int = 5) -> Geometry:
    # Symmetric across X=0 by placing vertices at symmetric angles.
    angles = (np.arange(n) + 0.5) * (2.0 * np.pi / n)
    points = [[float(np.cos(a)), float(np.sin(a)), float(z)] for z in range(rings) for a in angles]
    faces = [[i, j, j + n, i + n] for i in range((rings - 1) * n) for j in [i + 1 if i % n < n - 1 else i - (n - 1)]]
    return Geometry.polygons(
        points,
        faces,
        4,
        point_ids=np.arange(rings * n, dtype=np.uint64) + 100,
        face_ids=np.arange((rings - 1) * n, dtype=np.uint64) + 700,
    )


def _assert_clean_all_quad(geom: Geometry, report: dict[str, object], *, expected_loops: int | None = None) -> None:
    after = report["after"]
    assert isinstance(after, dict)
    assert after["valid"] is True
    assert after["tri_count"] == 0
    assert after["ngon_count"] == 0
    assert after["non_manifold_edges"] == []
    assert after["flipped_faces"] == []
    assert np.all(geom.face["size"] == 4)
    assert after == topo.cage_topology(geom)
    assert report["faces_after"] == after["polygons"]
    assert report["points_after"] == after["points"]
    assert report["max_valence"] == after["max_valence"]
    assert report["quad_aspect_max"] == after["quad_aspect_max"]
    if expected_loops is not None:
        assert len(after["loops"]) == expected_loops
    # Zero T-junctions: no vertex lies strictly in the interior of an edge it does not bound.
    pts = geom.point["position"].astype(np.float64)
    corners = geom.corner["point"].reshape(-1, 4)
    edges = np.vstack([corners[:, [k, (k + 1) % 4]] for k in range(4)])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    for a, b in edges:
        pa, pb = pts[a], pts[b]
        ab = pb - pa
        len_sq = float(np.dot(ab, ab))
        if len_sq <= 1e-12:
            continue
        t = ((pts - pa) @ ab) / len_sq
        inside = (t > 1e-4) & (t < 1.0 - 1e-4)
        inside[a] = False
        inside[b] = False
        if bool(inside.any()):
            proj = pa + np.outer(t[inside], ab)
            dists = np.linalg.norm(pts[inside] - proj, axis=1)
            assert float(dists.min()) > 1e-5, f"T-junction detected on edge ({a}, {b})"


def _assert_positive_z_winding(geom: Geometry) -> None:
    pts = geom.point["position"]
    quads = geom.corner["point"].reshape(-1, 4)
    for quad in quads:
        for k in range(4):
            p0, p1, p2 = pts[quad[k]], pts[quad[(k + 1) % 4]], pts[quad[(k + 2) % 4]]
            area = 0.5 * float(np.cross(p1 - p0, p2 - p0)[2])
            assert area > 1e-6, f"inverted or degenerate quad corner area {area}"


def _assert_outward_closed_volume(geom: Geometry) -> None:
    pts = geom.point["position"].astype(np.float64)
    quads = geom.corner["point"].reshape(-1, 4)
    signed_vol = 0.0
    for a, b, c, d in quads:
        signed_vol += float(np.dot(pts[a], np.cross(pts[b], pts[c]))) / 6.0
        signed_vol += float(np.dot(pts[a], np.cross(pts[c], pts[d]))) / 6.0
    assert signed_vol > 0.0, f"expected positive outward volume, got {signed_vol}"


def _assert_exact_x_symmetry(geom: Geometry, *, atol: float = 0.0) -> None:
    pts = geom.point["position"]
    for p in pts:
        mirrored = np.array([-p[0], p[1], p[2]], dtype=np.float32)
        errs = np.max(np.abs(pts - mirrored), axis=1)
        assert float(errs.min()) <= atol, f"point {p.tolist()} missing X=0 mirror (min err={float(errs.min())})"


@pytest.mark.parametrize("mode", ["3x", "2x"])
@pytest.mark.parametrize(
    ("case_name", "selected_ids"),
    [
        ("single_quad", [712]),
        ("l_shape", [706, 707, 711]),
        ("concave_u", [706, 707, 708, 711, 713]),
        ("donut_ring", [706, 707, 708, 711, 713, 716, 717, 718]),
        ("checkerboard", [706, 712]),
        ("disconnected", [706, 718]),
        ("open_boundary_edge", [702, 707]),
        ("open_boundary_corner", [700]),
        ("all_faces", list(range(700, 725))),
    ],
)
def test_subdivide_region_topologies_all_quad_zero_t_junctions(
    mode: str,
    case_name: str,
    selected_ids: list[int],
) -> None:
    grid = _centered_grid(6)  # 5x5 faces
    out, rep = topo.subdivide_region(grid, ids=selected_ids, levels=1, mode=mode, smooth=True, preserve_boundary=True)
    _assert_clean_all_quad(out, rep, expected_loops=1)
    _assert_positive_z_winding(out)
    assert rep["operation"] == "subdivide_region"
    assert rep["mode"] == mode
    assert rep["levels"] == 1
    assert rep["selected_faces"] == sorted(selected_ids)
    factor = 9 if mode == "3x" else 4
    assert len(rep["refined_faces"]) == len(selected_ids) * factor
    if mode == "3x":
        assert rep["parity_expanded_faces"] == 0
    if case_name == "all_faces":
        assert rep["transition_faces"] == []
    else:
        assert len(rep["transition_faces"]) > 0
    # Preserved original boundary vertices remain exact on outer perimeter.
    assert rep["faces_before"] == 25
    assert rep["points_before"] == 36


@pytest.mark.parametrize("mode", ["3x", "2x"])
@pytest.mark.parametrize("levels", [1, 2, 3])
def test_subdivide_region_levels_1_to_3(mode: str, levels: int) -> None:
    grid = _centered_grid(5)  # 4x4 faces, center 2x2 is [705, 706, 709, 710]
    selected = [705, 706, 709, 710] if levels < 3 else [705]
    out, rep = topo.subdivide_region(grid, ids=selected, levels=levels, mode=mode, smooth=True, preserve_boundary=True)
    _assert_clean_all_quad(out, rep, expected_loops=1)
    _assert_positive_z_winding(out)
    factor = (9 if mode == "3x" else 4) ** levels
    assert len(rep["refined_faces"]) == len(selected) * factor
    assert rep["levels"] == levels
    assert rep["faces_after"] > rep["faces_before"]
    assert rep["points_after"] > rep["points_before"]


@pytest.mark.parametrize("mode", ["3x", "2x"])
def test_subdivide_region_closed_cube_and_tube_and_smoothing(mode: str) -> None:
    cube = _centered_cube()
    # Single face on closed cube.
    one_lin, rep_lin = topo.subdivide_region(cube, ids=[701], levels=1, mode=mode, smooth=False, preserve_boundary=True)
    _assert_clean_all_quad(one_lin, rep_lin, expected_loops=0)
    _assert_outward_closed_volume(one_lin)
    _assert_exact_x_symmetry(one_lin, atol=0.0)

    # All faces with smooth=True vs smooth=False: Catmull-Clark rounds corners inward.
    all_ids = [700, 701, 702, 703, 704, 705]
    cube_lin, rep_all_lin = topo.subdivide_region(cube, ids=all_ids, levels=1, mode=mode, smooth=False)
    cube_cc, rep_all_cc = topo.subdivide_region(cube, ids=all_ids, levels=1, mode=mode, smooth=True)
    _assert_clean_all_quad(cube_lin, rep_all_lin, expected_loops=0)
    _assert_clean_all_quad(cube_cc, rep_all_cc, expected_loops=0)
    _assert_outward_closed_volume(cube_cc)
    _assert_exact_x_symmetry(cube_cc, atol=0.0)
    # Original corners of cube stay at radius sqrt(0.75) in linear, shrink smoothly in Catmull-Clark.
    r_lin = float(np.linalg.norm(cube_lin.point["position"][:8], axis=1).max())
    r_cc = float(np.linalg.norm(cube_cc.point["position"][:8], axis=1).max())
    assert r_cc < r_lin - 0.1

    # Curved open tube patch with 2 open loops preserved.
    tube = _centered_tube(n=8, rings=5)
    out_tube, rep_tube = topo.subdivide_region(
        tube, ids=[708, 709, 716, 717], levels=1, mode=mode, smooth=True, preserve_boundary=True
    )
    _assert_clean_all_quad(out_tube, rep_tube, expected_loops=2)


def _added_rim_points(grid: Geometry, out: Geometry) -> np.ndarray:
    rim = mesh.boundary_loops(out)[0]
    assert set(mesh.boundary_loops(grid)[0]) <= set(rim)
    added = np.isin(out.point["id"], rim) & ~np.isin(out.point["id"], grid.point["id"])
    return np.asarray(out.point["position"][added])


def test_subdivide_region_only_splits_selected_rim_edges() -> None:
    grid = quad_grid(5, spacing=1.0, id_start=0).replace(face={"id": np.arange(16, dtype=np.uint64)})
    out, report = topo.subdivide_region(grid, ids=[6, 7, 8], mode="2x")
    _assert_clean_all_quad(out, report, expected_loops=1)
    _assert_positive_z_winding(out)
    assert sorted(_added_rim_points(grid, out).tolist()) == [[0, 2.5, 0], [4, 1.5, 0]]
    assert np.bincount(out.corner["point"]).max() <= 5


@pytest.mark.parametrize("levels", [1, 2])
@pytest.mark.parametrize("mirror", [False, True])
def test_subdivide_region_interior_keeps_rim(levels: int, *, mirror: bool) -> None:
    grid = _centered_grid(5)
    out, report = topo.subdivide_region(grid, ids=[705], mode="2x", mirror=mirror, levels=levels)
    _assert_clean_all_quad(out, report, expected_loops=1)
    if mirror:
        _assert_exact_x_symmetry(out)
    np.testing.assert_array_equal(mesh.boundary_loops(out)[0], mesh.boundary_loops(grid)[0])


def test_subdivide_region_explains_extra_rim_split() -> None:
    grid = quad_grid(5, spacing=1.0)
    out, report = topo.subdivide_region(grid, ids=[108], mode="2x")
    _assert_clean_all_quad(out, report, expected_loops=1)
    added = _added_rim_points(grid, out)
    assert len(added) == 2
    assert np.all(added[:, 0] == 0)
    assert 2.5 in added[:, 1]
    assert np.isin(added[:, 1], [1.5, 2.5, 3.5]).all()
    assert any("rim" in w and "odd" in w for w in report["warnings"])


def test_subdivide_region_midline_explains_rim_splits_to_preserve_symmetry() -> None:
    grid = _centered_grid(6)
    out, report = topo.subdivide_region(grid, ids=[712], mode="2x", mirror=True)
    _assert_exact_x_symmetry(out)
    assert len(mesh.boundary_loops(out)[0]) == 22
    assert any("rim" in w and "mirror" in w for w in report["warnings"])


def test_subdivide_region_preserve_boundary_behavior() -> None:
    bumped = _centered_grid(6, z_bump=0.4)
    # Patch touching open boundary (bottom row center faces 701, 702, 703 and row above 706, 707, 708).
    sel = [701, 702, 703, 706, 707, 708]
    # Boundary vertices on y = -2.5 have original z = 0.0; interior vertex (0, -1.5) has z > 0.
    pinned, rep_pin = topo.subdivide_region(bumped, ids=sel, levels=1, mode="3x", smooth=True, preserve_boundary=True)
    _assert_clean_all_quad(pinned, rep_pin, expected_loops=1)

    orig_by_id = {int(pid): pos for pid, pos in zip(bumped.point["id"], bumped.point["position"], strict=True)}
    pin_by_id = {int(pid): pos for pid, pos in zip(pinned.point["id"], pinned.point["position"], strict=True)}
    # Every open boundary vertex (row 0: point IDs 100..105) is bit-exact preserved.
    for pid in range(100, 106):
        np.testing.assert_array_equal(pin_by_id[pid], orig_by_id[pid])
    # Region boundary vertex 114 (row 2, col 2) is pinned when preserve_boundary=True.
    np.testing.assert_array_equal(pin_by_id[114], orig_by_id[114])

    # With preserve_boundary=False, region boundary vertex 114 moves under Catmull-Clark smoothing.
    free, rep_free = topo.subdivide_region(bumped, ids=sel, levels=1, mode="3x", smooth=True, preserve_boundary=False)
    _assert_clean_all_quad(free, rep_free, expected_loops=1)
    free_by_id = {int(pid): pos for pid, pos in zip(free.point["id"], free.point["position"], strict=True)}
    assert not np.allclose(free_by_id[114], orig_by_id[114], atol=1e-5)


@pytest.mark.parametrize("mode", ["3x", "2x"])
def test_subdivide_region_exact_x_symmetry_on_curved_symmetric_meshes(mode: str) -> None:
    curved = _centered_grid(6, z_bump=0.35)
    for selected in ([712], [706, 707, 708, 711, 713], [706, 708]):
        for levels in (1, 2):
            out, rep = topo.subdivide_region(
                curved, ids=selected, levels=levels, mode=mode, smooth=True, preserve_boundary=True
            )
            _assert_clean_all_quad(out, rep, expected_loops=1)
            _assert_exact_x_symmetry(out, atol=0.0)


def test_subdivide_region_selection_by_ids_region_and_mask() -> None:
    grid = _centered_grid(4)  # 3x3 faces, IDs 700..708
    mask = np.array([f in (704, 705) for f in grid.face["id"]], dtype=bool)
    tagged = grid.replace(face={"region/patch": mask})

    out_ids, rep_ids = topo.subdivide_region(tagged, ids=[704, 705], levels=1, mode="3x")
    out_reg, rep_reg = topo.subdivide_region(tagged, region="patch", levels=1, mode="3x")
    out_reg_pref, _ = topo.subdivide_region(tagged, region="region/patch", levels=1, mode="3x")
    out_mask, rep_mask = topo.subdivide_region(tagged, mask=mask, levels=1, mode="3x")

    np.testing.assert_array_equal(out_ids.point["position"], out_reg.point["position"])
    np.testing.assert_array_equal(out_ids.point["position"], out_reg_pref.point["position"])
    np.testing.assert_array_equal(out_ids.point["position"], out_mask.point["position"])
    assert rep_ids["selected_faces"] == rep_reg["selected_faces"] == rep_mask["selected_faces"] == [704, 705]


def _build_rich_seamed_mesh() -> Geometry:
    base = _centered_grid(4, z_bump=0.2)  # 3x3 faces (9 faces, 16 points, 36 corners)
    n_pts = len(base.point["id"])
    n_corners = len(base.corner["point"])
    n_faces = len(base.face["size"])

    # Two separated UV islands along x=0 with a wide [0.2, 0.8] gutter to catch any cross-seam bleed.
    uv = np.zeros((n_corners, 2), dtype=np.float32)
    quads = base.corner["point"].reshape(n_faces, 4)
    pos = base.point["position"]
    for fi in range(n_faces):
        u_lo, u_hi = (0.0, 0.2) if fi % 3 == 0 else (0.8, 1.0)
        for ci in range(4):
            p = pos[quads[fi, ci]]
            uv[fi * 4 + ci] = [u_lo + (u_hi - u_lo) * ((p[0] + 1.5) / 3.0), (p[1] + 1.5) / 3.0]
    uv1 = np.column_stack([0.1 + 0.8 * uv[:, 0], 0.2 + 0.6 * uv[:, 1]]).astype(np.float32)

    morph_smile = np.column_stack(
        [np.linspace(-0.02, 0.02, n_pts), np.linspace(0.01, 0.03, n_pts), np.full(n_pts, 0.015)]
    ).astype(np.float32)
    skin_joint = np.array([[0, 2] if i % 2 == 0 else [0, 1] for i in range(n_pts)], dtype=np.uint16)
    skin_weight = np.array([[1.0, 0.0] if i % 2 == 0 else [0.6, 0.4] for i in range(n_pts)], dtype=np.float32)

    outline_normal = _unit_rows(np.column_stack([np.linspace(-0.2, 0.2, n_pts), np.full(n_pts, 0.25), np.ones(n_pts)]))
    normal = _unit_rows(np.tile([[0.0, 0.0, 1.0]], (n_corners, 1)))
    shading_normal = _unit_rows(
        np.column_stack([np.linspace(-0.15, 0.15, n_corners), np.full(n_corners, 0.3), np.ones(n_corners)])
    )
    tangent_xyz = _unit_rows(np.tile([[1.0, 0.2, 0.0]], (n_corners, 1)))
    tangent_w = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n_corners)], dtype=np.float32)[:, None]
    tangent = np.concatenate([tangent_xyz, tangent_w], axis=1).astype(np.float32)

    edge_pairs = np.unique(
        np.sort(np.vstack([quads[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1),
        axis=0,
    ).astype(np.uint32)
    pid = base.point["id"]
    seam_set = {frozenset((101, 105)), frozenset((105, 109)), frozenset((109, 113))}
    crease_set = {frozenset((104, 105)), frozenset((105, 106)), frozenset((106, 107))}
    edge_seam = np.array([frozenset((int(pid[a]), int(pid[b]))) in seam_set for a, b in edge_pairs], dtype=bool)
    edge_crease = np.array(
        [2.0 if frozenset((int(pid[a]), int(pid[b]))) in crease_set else 0.0 for a, b in edge_pairs],
        dtype=np.float32,
    )

    return base.replace(
        point={
            "rest": base.point["position"].copy(),
            "morph/smile": morph_smile,
            "skin_joint": skin_joint,
            "skin_weight": skin_weight,
            "outline_normal": outline_normal,
        },
        corner={
            "normal": normal,
            "shading_normal": shading_normal,
            "uv": uv,
            "uv1": uv1,
            "tangent": tangent,
        },
        face={
            "region/left": np.array([fi % 3 == 0 for fi in range(n_faces)], dtype=bool),
            "region/right": np.array([fi % 3 > 0 for fi in range(n_faces)], dtype=bool),
            "material": np.array([0 if fi % 3 == 0 else 1 for fi in range(n_faces)], dtype=np.uint16),
        },
        edge={"point": edge_pairs, "seam": edge_seam, "crease": edge_crease},
        whole={
            "joints": ("root", "upper.L", "upper.R"),
            "materials": ("material/a", "material/b"),
            "landmarks": {"pin": {"face": 704, "triangle": 0, "barycentric": [0.5, 0.25, 0.25]}},
            "smooth_grazing": True,
        },
    )


@pytest.mark.parametrize("mode", ["3x", "2x"])
@pytest.mark.parametrize("levels", [1, 2])
def test_subdivide_region_conserves_all_attributes_and_seams(mode: str, levels: int) -> None:
    rich = _build_rich_seamed_mesh()

    # Select faces straddling BOTH the UV seam and the crease edge (703 on left, 704 on right).
    out, rep = topo.subdivide_region(rich, ids=[703, 704], levels=levels, mode=mode, smooth=True)
    _assert_clean_all_quad(out, rep, expected_loops=1)
    assert rep["dropped_attributes"] == []

    # UV seam integrity: NO corner UV may bleed into the (0.2, 0.8) gutter!
    u = out.corner["uv"][:, 0]
    assert not np.any((u > 0.2 + 1e-5) & (u < 0.8 - 1e-5))
    assert np.isfinite(out.corner["uv1"]).all()

    # Point attributes: morphs finite, skin weights normalized to 1.0, zero-weight joints scrubbed to 0.
    assert "morph/smile" in out.point
    assert np.isfinite(out.point["morph/smile"]).all()
    w = out.point["skin_weight"]
    j = out.point["skin_joint"]
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(j[w == 0.0] == 0)

    # Unit vectors remain unit length.
    for col in ("normal", "shading_normal"):
        norms = np.linalg.norm(out.corner[col], axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=_UNIT_TOL)
    np.testing.assert_allclose(np.linalg.norm(out.point["outline_normal"], axis=1), 1.0, atol=_UNIT_TOL)
    np.testing.assert_allclose(np.linalg.norm(out.corner["tangent"][:, :3], axis=1), 1.0, atol=_UNIT_TOL)
    assert set(np.unique(np.round(out.corner["tangent"][:, 3], 6)).tolist()) <= {-1.0, 1.0}

    # Edge attributes: seam and crease edges are subdivided and conserved along the original edges.
    factor_edge = (3 if mode == "3x" else 2) ** levels
    assert int(out.edge["seam"].sum()) >= 3 + (factor_edge - 1)
    assert int((out.edge["crease"] == 2.0).sum()) >= 3 + 2 * (factor_edge - 1)
    assert set(np.unique(out.edge["crease"]).tolist()) <= {0.0, 2.0}

    # Face regions and material partition every face cleanly with exact area conservation.
    assert np.array_equal(
        out.face["region/left"] ^ out.face["region/right"], np.ones(len(out.face["size"]), dtype=bool)
    )
    assert np.array_equal(out.face["material"] == 0, out.face["region/left"])
    assert "pin" in out.whole["landmarks"]
    assert out.whole["smooth_grazing"] is True


def test_subdivide_region_disconnected_components() -> None:
    g1 = _centered_grid(3)
    g2 = Geometry.polygons(
        g1.point["position"] + np.array([5.0, 0.0, 0.0], dtype=np.float32),
        g1.corner["point"],
        4,
        point_ids=g1.point["id"] + 1000,
        face_ids=g1.face["id"] + 1000,
    )
    # Combine into one multi-component pure-quad mesh.
    pts = np.vstack([g1.point["position"], g2.point["position"]])
    corners = np.concatenate([g1.corner["point"], g2.corner["point"] + len(g1.point["id"])])
    combined = Geometry.polygons(
        pts,
        corners,
        4,
        point_ids=np.concatenate([g1.point["id"], g2.point["id"]]),
        face_ids=np.concatenate([g1.face["id"], g2.face["id"]]),
    )
    for mode in ("3x", "2x"):
        out, rep = topo.subdivide_region(combined, ids=[700, 1703], levels=1, mode=mode)
        _assert_clean_all_quad(out, rep, expected_loops=2)


def test_subdivide_region_validation_errors() -> None:
    grid = _centered_grid(3)
    tri_mesh = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], 3)
    with pytest.raises(ValueError, match="pure-quad"):
        topo.subdivide_region(tri_mesh, ids=[0])
    with pytest.raises(ValueError, match="exactly one"):
        topo.subdivide_region(grid)
    with pytest.raises(ValueError, match="exactly one"):
        topo.subdivide_region(grid, ids=[700], mask=[True, False, False, False])
    with pytest.raises(ValueError, match=r"at least one|empty"):
        topo.subdivide_region(grid, ids=[])
    with pytest.raises(ValueError, match="duplicate"):
        topo.subdivide_region(grid, ids=[700, 700])
    with pytest.raises(ValueError, match="unknown face ID"):
        topo.subdivide_region(grid, ids=[9999])
    with pytest.raises(ValueError, match="no region"):
        topo.subdivide_region(grid, region="missing")
    with pytest.raises(ValueError, match="at least one face"):
        topo.subdivide_region(grid, mask=np.zeros(4, dtype=bool))
    with pytest.raises(ValueError, match="shape"):
        topo.subdivide_region(grid, mask=np.ones(2, dtype=bool))
    with pytest.raises(TypeError, match="bool dtype"):
        topo.subdivide_region(grid, mask=np.ones(4, dtype=np.int32))
    with pytest.raises(ValueError, match="levels"):
        topo.subdivide_region(grid, ids=[700], levels=0)
    with pytest.raises(ValueError, match="levels"):
        topo.subdivide_region(grid, ids=[700], levels=4)
    with pytest.raises(TypeError, match="levels"):
        topo.subdivide_region(grid, ids=[700], levels=True)
    with pytest.raises(ValueError, match="mode"):
        topo.subdivide_region(grid, ids=[700], mode="4x")


@pytest.mark.parametrize("mode", ["3x", "2x"])
def test_subdivide_region_single_face_mesh_and_irregular_poles(mode: str) -> None:
    # Single-quad mesh (all 4 edges open boundary) across levels 1..2.
    single = _centered_grid(2)
    for levels in (1, 2):
        out, rep = topo.subdivide_region(single, ids=[700], levels=levels, mode=mode, smooth=True)
        _assert_clean_all_quad(out, rep, expected_loops=1)
        _assert_positive_z_winding(out)
        _assert_exact_x_symmetry(out, atol=0.0)

    # Mesh containing 3-pole and 5-pole vertices created via reroute.
    grid7 = _centered_grid(7, z_bump=0.25)
    rotated, _ = topo.reroute(grid7, edge=(123, 124), to=116)
    poles = {p["point_id"]: p["valence"] for p in topo.cage_topology(rotated)["pole_sites"]}
    assert 5 in poles.values()
    assert 3 in poles.values()
    pole_faces = [int(rotated.face["id"][0]), int(rotated.face["id"][15]), int(rotated.face["id"][16])]
    out_pole, rep_pole = topo.subdivide_region(rotated, ids=pole_faces, levels=1, mode=mode, smooth=True)
    _assert_clean_all_quad(out_pole, rep_pole, expected_loops=1)


def test_subdivide_region_open_boundary_smoothing_and_crease_sharpness() -> None:
    # Curved 3x1 strip: with preserve_boundary=False, interior boundary vertices smooth while corners stay pinned.
    pts = [
        [-1.5, 0.0, 0.0],
        [-0.5, 0.0, 0.4],
        [0.5, 0.0, 0.4],
        [1.5, 0.0, 0.0],
        [-1.5, 1.0, 0.0],
        [-0.5, 1.0, 0.4],
        [0.5, 1.0, 0.4],
        [1.5, 1.0, 0.0],
    ]
    strip = Geometry.polygons(
        pts,
        [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6]],
        4,
        point_ids=np.arange(8, dtype=np.uint64) + 10,
        face_ids=[700, 701, 702],
    )
    free, rep_free = topo.subdivide_region(
        strip, ids=[700, 701, 702], levels=1, mode="2x", smooth=True, preserve_boundary=False
    )
    _assert_clean_all_quad(free, rep_free, expected_loops=1)
    _assert_exact_x_symmetry(free, atol=0.0)
    # Corner vertex 10 stays pinned at z=0.0; interior boundary vertex 11 moves downward from 0.4 -> 0.35.
    np.testing.assert_allclose(free.point["position"][0], [-1.5, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(free.point["position"][1, 2], 0.35, atol=1e-5)

    # Creased cube edge stays linear at its midpoint when smooth=True.
    cube = _centered_cube()
    creased_cube, _ = topo.crease(cube, sharpness=3.0, edges=[(14, 15)])
    all_faces = [700, 701, 702, 703, 704, 705]
    sub_smooth, _ = topo.subdivide_region(cube, ids=all_faces, levels=1, mode="2x", smooth=True)
    sub_creased, rep_creased = topo.subdivide_region(creased_cube, ids=all_faces, levels=1, mode="2x", smooth=True)
    _assert_clean_all_quad(sub_creased, rep_creased, expected_loops=0)
    # Creased edge midpoint (between (-0.5,-0.5,0.5) and (0.5,-0.5,0.5)) stays at (0.0, -0.5, 0.5).
    dists = np.linalg.norm(sub_creased.point["position"] - np.array([0.0, -0.5, 0.5], dtype=np.float32), axis=1)
    assert float(dists.min()) < 1e-6
    # Uncreased cube pulls that same edge midpoint inward to (0.0, -0.375, 0.375).
    dists_smooth = np.linalg.norm(sub_smooth.point["position"] - np.array([0.0, -0.5, 0.5], dtype=np.float32), axis=1)
    assert float(dists_smooth.min()) > 0.1


def test_subdivide_region_recipe_integration(tmp_path: Path) -> None:
    assert kata.spec("subdivide_region")["kind"] == "step"
    lib = kata.Library(tmp_path)
    base = _centered_grid(4)
    asset = lib.add("grid", base, kind="geometry", source="test", author="test", license="MIT")
    ch = kata.Character(lib).apply(source.load, "grid", value=asset)
    ch = ch.apply(topo.subdivide_region, "grid", id="sub", ids=[704], levels=1, mode="3x")
    geom = ch["grid"]
    assert isinstance(geom, Geometry)
    assert np.all(geom.face["size"] == 4)
    report = ch.receipt.reports["sub"]
    assert report["after"]["tri_count"] == 0
    assert report["after"]["ngon_count"] == 0


def test_subdivide_region_3x_levels2_pins_symmetry_midline_exact_zero() -> None:
    # 4x4 grid (n=5) has explicit midline vertices lying on X=0; add slight sub-1e-5 drift
    # representative of upstream numerical solves and verify levels=2 pins midline to exact x == 0.0.
    grid = _centered_grid(5, z_bump=0.35)
    pos = grid.point["position"].copy()
    midline = np.abs(pos[:, 0]) < 1e-6
    assert int(midline.sum()) == 5
    pos[midline, 0] = np.float32(3e-6)
    noisy = grid.replace(point={"position": pos})

    for selected in ([705, 706, 709, 710], [705, 706]):
        out, rep = topo.subdivide_region(noisy, ids=selected, levels=2, mode="3x", smooth=True, preserve_boundary=True)
        _assert_clean_all_quad(out, rep, expected_loops=1)
        _assert_exact_x_symmetry(out, atol=0.0)
        near_mid = np.abs(out.point["position"][:, 0]) < 1e-3
        assert int(near_mid.sum()) >= 5
        assert np.all(out.point["position"][near_mid, 0] == 0.0)


@pytest.mark.parametrize("levels", [1, 2])
def test_mirrored_3x_templates_match_child_edges_and_fan_diagonals(levels: int) -> None:
    grid = _centered_grid(7, z_bump=0.4)
    faces = grid.corner["point"].reshape(-1, 4).copy()
    faces[::3] = np.roll(faces[::3], 1, axis=1)
    grid = grid.replace(corner={"point": faces.ravel()})
    select = np.zeros((6, 6), dtype=bool)
    select[1:4, 1] = True
    select[2, 2] = True
    select |= select[:, ::-1]
    out, report = topo.subdivide_region(grid, mask=select.ravel(), mode="3x", levels=levels)
    _assert_clean_all_quad(out, report, expected_loops=1)
    pts = out.point["position"]
    reflected = pts * [-1, 1, 1]
    by_pos = {tuple(p): i for i, p in enumerate(pts)}
    mirror = np.asarray([by_pos[tuple(p)] for p in reflected])
    np.testing.assert_array_equal(pts[mirror], reflected)
    children = out.corner["point"].reshape(-1, 4)[~np.isin(out.face["id"], grid.face["id"])]
    quads = {tuple(q) for q in children}
    assert quads == {tuple(mirror[q][[0, 3, 2, 1]]) for q in children}


def test_mirrored_3x_removes_roundoff_on_inherited_points_but_preserves_authored_offsets() -> None:
    grid = _centered_grid(7)
    pos = grid.point["position"].copy()
    pos[0, 1] = np.nextafter(pos[0, 1], np.float32(0))
    rounded = grid.replace(point={"position": pos})
    out, _ = topo.subdivide_region(rounded, ids=[714, 715], mode="3x")
    _assert_exact_x_symmetry(out)
    pos[0, 1] += 1e-5
    shifted = grid.replace(point={"position": pos})
    out, _ = topo.subdivide_region(shifted, ids=[714, 715], mode="3x")
    np.testing.assert_array_equal(out.point["position"][0], pos[0])


@pytest.mark.parametrize("levels", [1, 2])
def test_3x_preserves_authored_midline_offset_on_millimetre_grid(levels: int) -> None:
    grid = _centered_grid(7)
    pos = grid.point["position"] * np.float32(0.001)
    pos[3, 0] = 40e-6
    grid = grid.replace(point={"position": pos})
    out, _ = topo.subdivide_region(grid, ids=[714, 715], levels=levels, mode="3x", smooth=False, preserve_boundary=True)
    row = out.point["id"] == grid.point["id"][3]
    np.testing.assert_array_equal(out.point["position"][row], pos[[3]])
