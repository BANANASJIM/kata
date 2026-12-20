"""Mesh algorithms (`weld`, `flip_caps`, `sheets`, `cap_holes`, `mirror`) and read-only mesh queries."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike

import kata
from kata.algorithms import mesh, shape
from kata.core import packing
from kata.kernels import native


def _dome(side: int = 5) -> tuple[np.ndarray, list[list[int]], list[int]]:
    xs = np.linspace(0, 0.1, side)
    points = np.array([[x, y, 0.2 * x * (0.1 - x) + 0.2 * y * (0.1 - y)] for y in xs for x in xs], dtype=np.float32)
    faces = []
    for j in range(side - 1):
        for i in range(side - 1):
            a, b, c, d = j * side + i, j * side + i + 1, (j + 1) * side + i + 1, (j + 1) * side + i
            faces += [[a, b, c], [a, c, d]]
    return points, faces, list(range(100, 100 + side * side))


def _split(
    points: np.ndarray, faces: list[list[int]], ids: list[int], which: int, new_id: int
) -> tuple[np.ndarray, list[list[int]], list[int]]:
    a, b, c = faces.pop(which)
    middle = len(points)
    points = np.vstack([points, points[[a, b, c]].mean(0)]).astype(np.float32)
    return points, [*faces, [a, b, middle], [b, c, middle], [c, a, middle]], [*ids, new_id]


def _strips() -> kata.Geometry:
    positions: list[list[int]] = []
    triangles = []
    for z, (left, right) in enumerate([(0, 2), (1, 3), (5, 7), (3, 4)]):
        i = len(positions)
        positions.extend([[left, -1, z], [right, -1, z], [right, 1, z], [left, 1, z]])
        triangles.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]])
    outer = np.zeros(8, dtype=bool)
    outer[[4, 5]] = True
    return kata.Geometry.polygons(positions, triangles, 3, face_ids=np.arange(8) + 10).replace(
        face={"region/outer": outer}
    )


def _by_ray(hits: dict[str, Any], key: str, rays: int) -> list[list[Any]]:
    return [hits[key][hits["ray"] == i].tolist() for i in range(rays)]


def _brute_force(points: np.ndarray, faces: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> list[float]:
    a, b, c = (points[faces[:, k]].astype(float) for k in range(3))
    ab, ac = b - a, c - a
    p = np.cross(direction, ac)
    det = np.einsum("ij,ij->i", ab, p)
    s = origin - a
    u = np.einsum("ij,ij->i", s, p) / det
    q = np.cross(s, ab)
    v = q @ direction / det
    t = np.einsum("ij,ij->i", ac, q) / det
    inside = (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0)
    return sorted(t[inside].tolist())


def test_only_geometry_modifying_ops_are_registered_algorithms() -> None:
    catalog = kata.spec()
    registered = set(catalog["steps"])
    queries = set(catalog["queries"])
    assert {"weld", "flip_caps", "sheets", "cap_holes", "mirror"} <= registered
    assert {
        "vertex_normals",
        "boundary_loops",
        "intersecting_faces",
        "intersecting_faces_diff",
        "ray_hits",
        "seam_check",
    } <= queries
    assert not (queries & registered)
    assert kata.spec("ray_hits")["kind"] == "query"
    assert kata.spec("weld")["kind"] == "step"


def test_weld_merges_equal_positions_keeps_corner_uvs_and_reports_point_diffs(tmp_path: Path) -> None:
    positions = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0]]
    corners = [0, 1, 2, 4, 5, 3]
    uv = np.array([[0, 0], [1, 0], [0, 1], [0.5, 1], [1, 0.5], [1, 1]], dtype=np.float32)
    g = kata.Geometry.polygons(positions, corners, 3, point_ids=[10, 11, 12, 13, 14, 15]).replace(
        point={"tag": np.array([1, 2, 3, 4, 9, 2], dtype=np.int32)},
        corner={"uv": uv},
        edge={"point": np.array([[0, 1], [4, 5]], dtype=np.uint32)},
    )
    welded, report = mesh.weld(g)
    assert packing.triangles(welded).tolist() == [[0, 1, 2], [2, 1, 3]]
    assert welded.point["id"].tolist() == [10, 11, 12, 13]
    np.testing.assert_array_equal(welded.corner["uv"], uv)
    assert welded.edge["point"].tolist() == [[0, 1], [2, 1]]
    assert report == {"vertices": [6, 4], "differing": {"id": 2, "tag": 1}, "degenerate_faces": 0}

    empty = kata.Geometry.polygons(np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), 3)
    welded_empty, empty_report = mesh.weld(empty)
    assert len(welded_empty.point["position"]) == 0
    assert empty_report == {"vertices": [0, 0], "differing": {}, "degenerate_faces": 0}

    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("quad", g, kind="geometry", source="test", author="test", license="MIT")
    c = kata.Character(lib).apply(kata.algorithms.source.load, "mesh", id="load", value=asset)
    c = c.apply(mesh.weld, "mesh", id="weld")
    assert c.receipt.reports["weld"] == report
    result = c["mesh"]
    assert isinstance(result, kata.Geometry)
    assert len(result.point["position"]) == 4


def test_vertex_normals_and_boundary_loops_smooth_across_seams() -> None:
    positions = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0]]
    g = kata.Geometry.polygons(positions, [0, 1, 2, 4, 5, 3], 3)
    assert np.array_equal(mesh.vertex_normals(g), [[0, 0, 1]] * 6)
    assert [loop.tolist() for loop in mesh.boundary_loops(g)] == [[0, 1, 3, 2]]
    with pytest.raises(ValueError, match="faces reference vertex 9"):
        native.vertex_normals(positions, [[0, 1, 9]])
    with pytest.raises(ValueError, match="faces reference vertex 9"):
        native.boundary_loops(positions, [[0, 1, 9]])


def test_flip_caps_opens_split_triangles_and_rejects_concave_and_non_triangles(tmp_path: Path) -> None:
    points, faces, ids = _split(*_dome(), 10, 200)
    g = kata.Geometry.polygons(points, faces, 3, point_ids=ids, face_ids=np.arange(len(faces)) + 50)
    opened, report = mesh.flip_caps(g)
    assert report["caps"] == [200]
    assert (report["kept"], report["finished"], report["hinge_faults"]) == ([], True, 0)
    [flip] = report["flips"]
    assert flip["cap"] == 200
    assert 200 in flip["added"]
    assert sorted(report["faces"]) == sorted(flip["faces"])
    np.testing.assert_array_equal(opened.point["id"], g.point["id"])
    np.testing.assert_array_equal(opened.point["position"], g.point["position"])
    np.testing.assert_array_equal(opened.face["id"], g.face["id"])
    unchanged = np.setdiff1d(np.arange(len(faces)), report["faces"])
    np.testing.assert_array_equal(packing.triangles(opened)[unchanged], packing.triangles(g)[unchanged])

    # Corner attributes on flipped faces follow their corner points; untouched faces stay as they were.
    per_point_uv = np.stack([g.point["position"][:, 0] * 10, g.point["position"][:, 1] * 10], axis=1).astype(np.float32)
    with_uv = g.replace(corner={"uv": per_point_uv[g.corner["point"]]})
    opened_uv, uv_report = mesh.flip_caps(with_uv)
    assert uv_report["finished"]
    np.testing.assert_array_equal(opened_uv.corner["uv"], per_point_uv[opened_uv.corner["point"]])

    # Cap 14 inside triangle 11-12-13 whose only interior flip makes a concave quad.
    concave = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 0.3, 0], [2, -0.1, 0]],
        [[0, 1, 3], [1, 2, 3], [2, 0, 3], [1, 0, 4]],
        3,
        point_ids=[11, 12, 13, 14, 15],
    )
    kept, kept_report = mesh.flip_caps(concave)
    assert (kept_report["flips"], kept_report["kept"], kept_report["finished"], kept_report["hinge_faults"]) == (
        [],
        [14],
        False,
        3,
    )
    np.testing.assert_array_equal(packing.triangles(kept), packing.triangles(concave))

    # When `rest` is present, flip_caps judges on `rest` (convex here) rather than `position` (concave).
    convex_rest = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 0.3, 0], [0.5, -0.5, 0]], dtype=np.float32)
    by_rest, rest_report = mesh.flip_caps(concave.replace(point={"rest": convex_rest}))
    assert (rest_report["kept"], rest_report["finished"], rest_report["hinge_faults"]) == ([], True, 0)
    assert [f["cap"] for f in rest_report["flips"]] == [14]
    np.testing.assert_array_equal(by_rest.point["position"], concave.point["position"])
    np.testing.assert_array_equal(by_rest.point["rest"], convex_rest)

    # Twice-split triangle beside the boundary opens in one call.
    pts, tri, pids = _split(*_dome(7), 10, 10010)
    pts, tri, pids = _split(pts, tri, pids, len(tri) - 3, 90010)
    twice, twice_report = mesh.flip_caps(kata.Geometry.polygons(pts, tri, 3, point_ids=pids))
    assert twice_report["caps"] == [90010]
    assert (twice_report["kept"], twice_report["finished"], twice_report["hinge_faults"]) == ([], True, 0)
    assert [f["cap"] for f in twice_report["flips"]] == [90010, 10010]
    assert len(packing.triangles(twice)) == len(tri)

    # Non-triangle geometry is refused.
    quad = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    with pytest.raises(ValueError, match="triangle"):
        mesh.flip_caps(quad)

    # Step integration with rest shape judging.
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("dome", g, kind="geometry", source="test", author="test", license="MIT")
    c = kata.Character(lib).apply(kata.algorithms.source.load, "film", id="load", value=asset)
    c = c.apply(mesh.flip_caps, "film", id="open")
    assert c.receipt.reports["open"]["finished"]


def test_sheets_builds_aligned_attributes_and_charts_and_runs_as_step(tmp_path: Path) -> None:
    rows = np.array([[[1, 1, 0], [1, 1, 0]], [[1, 0, 0], [2, 0, 0]]], dtype=np.float32)
    uv = np.array([[[0, 0], [1, 0]], [[0, 1], [1, 1]]], dtype=np.float32)
    g, report = mesh.sheets(
        {
            "a": {"rows": rows, "states": {"lift": rows + np.array([1, 0, 0])}, "uvs": uv, "mirror": True},
            "b": {"rows": rows, "flip": True},
        }
    )
    assert packing.triangles(g).shape == (2, 3)
    assert set(report["charts"]) == {"a", "b"}
    assert g.face["region/a"].tolist() == [True, False]
    assert g.face["region/b"].tolist() == [False, True]
    assert g.corner["uv"].shape == (6, 2)
    assert g.corner["normal"].shape == (6, 3)
    np.testing.assert_array_equal(g.corner["normal"][:3, 2], [1, 1, 1])
    np.testing.assert_array_equal(g.corner["normal"][3:, 2], [-1, -1, -1])
    assert len(g.point["id"]) == len(set(g.point["id"].tolist())) == 6
    np.testing.assert_array_equal(g.point["morph/lift"][:, 0], [-1] * 3 + [0] * 3)

    # Independent touching surfaces do not weld or average normals.
    pts = np.array([[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]], dtype=np.float32)
    pair, _ = mesh.sheets(
        {"front": {"rows": pts, "states": {"lift": pts + np.array([0, 0, 1])}}, "back": {"rows": pts, "flip": True}}
    )
    assert len(set(pair.point["id"].tolist())) == 8
    np.testing.assert_array_equal(pair.corner["normal"][:6, 2], [-1] * 6)
    np.testing.assert_array_equal(pair.corner["normal"][6:, 2], [1] * 6)

    # Slash-separated grid names are supported and become region/chart keys.
    slashed, slash_report = mesh.sheets({"sleeve/L": {"rows": pts}})
    assert "sleeve/L" in slash_report["charts"]
    assert "region/sleeve/L" in slashed.face

    # Closed ring merges seam points into unique point IDs while keeping distinct corner UVs,
    # so offset and place never tear the seam open.
    u, v = np.meshgrid(np.arange(8) * 2 * np.pi / 8, [1, 0])
    ring_rows = np.stack([np.sin(u), v, np.cos(u)], -1)
    ring, _ = mesh.sheets({"band": {"rows": ring_rows, "closed": True}})
    assert len(ring.point["id"]) == len(set(ring.point["id"].tolist())) == 16
    seam_corners = ring.corner["uv"][ring.corner["point"] == 0, 0]
    assert {round(float(x), 4) for x in seam_corners} == {0.0, 1.0}

    moved, off_rep = shape.offset(ring, ids=[ring.point["id"][0]], delta=[[0.0, 0.0, 0.2]], frame="surface")
    assert off_rep["moved"] == 1
    assert len(mesh.boundary_loops(moved)) == 2
    seam_moved_uv = moved.corner["uv"][moved.corner["point"] == 0, 0]
    assert {round(float(x), 4) for x in seam_moved_uv} == {0.0, 1.0}

    target_pos = ring.point["position"][0] + np.array([0.0, 0.0, 0.3], dtype=np.float32)
    placed, place_rep = shape.place(ring, kata.Data(arrays={"id": [ring.point["id"][0]], "position": [target_pos]}))
    assert place_rep == {"moved": 1, "missing": []}
    assert len(mesh.boundary_loops(placed)) == 2
    np.testing.assert_allclose(placed.point["position"][0], target_pos)

    with pytest.raises(ValueError, match="lift"):
        mesh.sheets({"a": {"rows": rows, "states": {"lift": rows[:, :1]}}})
    with pytest.raises(ValueError, match="uvs"):
        mesh.sheets({"a": {"rows": rows, "uvs": uv[:1]}})
    with pytest.raises(ValueError, match="empty"):
        mesh.sheets({"": {"rows": pts}})

    # Step + save/open round-trip with numpy arrays inside grids.
    lib = kata.Library(tmp_path / "lib")
    c = kata.Character(lib).apply(mesh.sheets, "patch", id="make", grids={"a": {"rows": pts}})
    kata.save(c, tmp_path / "saved")
    opened = kata.open(tmp_path / "saved", lib)
    out = opened["patch"]
    assert isinstance(out, kata.Geometry)
    np.testing.assert_array_equal(out.point["position"], c["patch"].point["position"])  # type: ignore[union-attr]


def test_shape_offset_and_place_handle_empty_mesh_bad_frame_and_zero_normal() -> None:
    empty = kata.Geometry.polygons(np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), 3)
    off_empty, off_rep = shape.offset(empty, ids=[1, 2], delta=[[0, 0, 1], [0, 0, 2]])
    assert len(off_empty.point["position"]) == 0
    assert (off_rep["moved"], off_rep["missing"]) == (0, [1, 2])

    pl_empty, pl_rep = shape.place(
        empty, kata.Data(arrays={"id": [1], "position": np.array([[1, 2, 3]], dtype=np.float32)})
    )
    assert len(pl_empty.point["position"]) == 0
    assert pl_rep == {"moved": 0, "missing": [1]}

    isolated = kata.Geometry(point={"id": [7], "position": np.array([[1.0, 2.0, 3.0]], dtype=np.float32)})
    moved, report = shape.offset(isolated, ids=[7], delta=[[0.1, 0.2, 0.3]], frame="surface")
    assert np.isfinite(moved.point["position"]).all()
    np.testing.assert_allclose(moved.point["position"][0], [1.1, 2.2, 3.3], atol=1e-6)
    assert any("zero surface normal" in w for w in report.get("warnings", ()))

    with pytest.raises(ValueError, match="unknown frame"):
        shape.offset(isolated, ids=[7], delta=[[0.1, 0.0, 0.0]], frame="local")


def test_intersecting_faces_checks_self_and_pair_and_separates_touching() -> None:
    flat = [[-1, 0, -1], [1, 0, -1], [0, 0, 1]]
    shallow = kata.Geometry.polygons(
        [*flat, [-0.5, -0.001, -0.2], [0.5, 0.001, -0.2], [0, 0.001, 0.3]], [0, 1, 2, 3, 4, 5]
    )
    assert mesh.intersecting_faces(shallow)["crossing"].tolist() == [[0, 1]]
    hits = mesh.intersecting_faces(shallow, touch=0.002)
    assert (hits["crossing"].tolist(), hits["touching"].tolist()) == ([], [[0, 1]])

    a = kata.Geometry.polygons([[0, 0, 0], [2, 0, -1], [2, 0, 1]], [0, 1, 2])
    b = kata.Geometry.polygons([[0, 0, 0], [1, -1, 0], [1, 1, 0]], [0, 1, 2])
    assert mesh.intersecting_faces(a, b, touch=0.01)["crossing"].tolist() == [[0, 0]]

    with pytest.raises(ValueError, match="together"):
        native.intersecting_faces(a.point["position"], packing.triangles(a), b.point["position"])
    with pytest.raises(ValueError, match="a_faces reference vertex 9"):
        native.intersecting_faces(a.point["position"], [[0, 1, 9]])


def test_ray_hits_nearest_all_hits_regions_and_degenerates() -> None:
    g = _strips()
    origins = np.array([[1.5, 0, 2], [1.5, 0, -1], [4.5, 0, 2], [0, -1, 0], [1, 0, 0], [1, 0, -1]])
    directions = [[0, 0, -3], [0, 0, 4], [0, 0, 1], [0, 0, -1], [1, 0, 0], [0, 0, -1]]
    hits = mesh.ray_hits(g, origins, directions)
    assert hits["ray"].tolist() == [0, 1, 3]
    assert hits["face"].tolist() == [3, 0, 0]
    assert hits["distance"].tolist() == [1, 1, 0]
    assert hits["normal"].tolist() == [[0, 0, 1]] * 3
    np.testing.assert_allclose(hits["point"], np.array([[1.5, 0, 1], [1.5, 0, 0], [0, -1, 0]]), atol=1e-7)
    assert hits["barycentric"][2].tolist() == [1, 0, 0]

    # Region mask and ordered subset tie-breaking on shared edge.
    pair_o, pair_d = [[6, 0, 3], [1, 0, 3]], [[0, 0, -1]] * 2
    by_region = mesh.ray_hits(g, pair_o, pair_d, region="outer", all_hits=True)
    assert by_region["face"].tolist() == [4, 5]
    ordered = native.ray_hits(g.point["position"], packing.triangles(g), pair_o, pair_d, subset=[5, 4], all_hits=True)
    assert ordered["face"].tolist() == [5, 4]
    assert ordered["distance"].tolist() == [1, 1]

    # Nearest vs all_hits ordering.
    o4 = [[1.5, 0, 2], [4.5, 0, 2], [1.5, 0, -1], [1.5, 0, 1]]
    d4 = [[0, 0, -3], [0, 0, 1], [0, 0, 4], [0, 0, -1]]
    every = mesh.ray_hits(g, o4, d4, all_hits=True)
    assert _by_ray(every, "distance", 4) == [[1, 2], [], [1, 2], [0, 1]]
    assert _by_ray(every, "face", 4) == [[3, 0], [], [0, 3], [3, 0]]
    nearest = mesh.ray_hits(g, o4, d4)
    first = np.flatnonzero(np.diff(every["ray"], prepend=-1))
    for key in ["ray", "face", "distance", "barycentric", "point", "normal"]:
        np.testing.assert_array_equal(nearest[key], every[key][first])

    # Deep stack of 513 triangles keeps every hit in distance order.
    heights = np.random.default_rng(7).permutation(513)
    stack_pts = np.tile([[0, 0, 0], [2, 0, 0], [0, 2, 0]], (len(heights), 1)).astype(np.float32)
    stack_pts[:, 2] = np.repeat(heights, 3)
    stack_faces = np.arange(len(stack_pts), dtype=np.uint32).reshape(-1, 3)
    stack_hits = native.ray_hits(stack_pts, stack_faces, [[0.5, 0.5, -1]], [[0, 0, 1]], all_hits=True)
    np.testing.assert_array_equal(stack_hits["face"], np.argsort(heights))

    # Flat and degenerate faces are never hit.
    degen = kata.Geometry.polygons(
        [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 1], [0, 2, 1], [2, 0, 1]],
        [[0, 1, 2], [3, 4, 5], [0, 0, 3]],
    )
    degen_hits = mesh.ray_hits(
        degen,
        np.array([[0, 0, 2], [1, 1, -1], [0, 0, 0.5], [-1, 0.5, 0]]),
        [[0, 0, -1], [0, 0, 1], [0, 1, 0], [1, 0, 0]],
    )
    assert degen_hits["ray"].tolist() == [0, 1]
    assert degen_hits["face"].tolist() == [1, 0]
    assert degen_hits["normal"].tolist() == [[0, 0, -1], [0, 0, 1]]

    # Empty rays and empty region.
    empty_region = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        face={"region/empty": np.array([False])}
    )
    assert mesh.ray_hits(empty_region, np.empty((0, 3)), np.empty((0, 3)))["ray"].tolist() == []
    assert mesh.ray_hits(empty_region, [[0, 0, 1]], [[0, 0, -1]], region="empty", all_hits=True)["ray"].tolist() == []


def test_ray_hits_random_soup_matches_brute_force() -> None:
    rng = np.random.default_rng(3)
    centres = rng.uniform(-1, 1, (400, 1, 3))
    points = (centres + rng.normal(0, 0.15, (400, 3, 3))).reshape(-1, 3).astype(np.float32)
    faces = np.arange(len(points), dtype=np.uint32).reshape(-1, 3)
    origins = rng.uniform(-1.5, 1.5, (300, 3)).astype(np.float32)
    directions = rng.normal(size=(300, 3)).astype(np.float32)
    every = native.ray_hits(points, faces, origins, directions, all_hits=True)
    units = directions / np.linalg.norm(directions.astype(float), axis=1, keepdims=True)
    for i in range(len(origins)):
        expected = _brute_force(points, faces, origins[i], units[i])
        np.testing.assert_allclose(every["distance"][every["ray"] == i], expected, rtol=1e-5, atol=1e-6)
    a, b, c = (points[faces[every["face"], k]] for k in range(3))
    w = every["barycentric"]
    np.testing.assert_allclose(w[:, :1] * a + w[:, 1:2] * b + w[:, 2:] * c, every["point"], atol=1e-5)
    np.testing.assert_allclose(
        origins[every["ray"]] + units[every["ray"]] * every["distance"][:, None], every["point"], atol=1e-5
    )


@pytest.mark.parametrize(
    ("origins", "directions", "region", "says"),
    [
        ([[0, 0, 0]], np.empty((0, 3)), None, "one direction per origin"),
        ([[0, 0, 0]], [[0, 0, 0]], None, "direction 0"),
        ([[np.nan, 0, 0]], [[0, 0, 1]], None, "origin 0"),
        ([[0, 0, 0]], [[0, 0, 1]], "missing", "no region missing"),
    ],
)
def test_ray_hits_invalid_inputs_explain_why(
    origins: ArrayLike, directions: ArrayLike, region: str | None, says: str
) -> None:
    with pytest.raises(ValueError, match=says):
        mesh.ray_hits(_strips(), origins, directions, region=region)


def _quad_sleeve(
    sides: int,
    y0: float,
    y1: float,
    *,
    phase: int = 0,
    id_base: int = 0,
) -> kata.Geometry:
    angles = np.array([2.0 * np.pi * ((k + phase) % sides) / sides for k in range(sides)], dtype=np.float32)
    xs, zs = np.cos(angles), -np.sin(angles)
    bottom = np.stack([xs, np.full(sides, y0, dtype=np.float32), zs], axis=1)
    top = np.stack([xs, np.full(sides, y1, dtype=np.float32), zs], axis=1)
    positions = np.vstack([bottom, top])
    faces = [[k, (k + 1) % sides, sides + (k + 1) % sides, sides + k] for k in range(sides)]
    uvs = []
    for k in range(sides):
        u0 = ((k + phase) % sides) / sides
        u1 = u0 + 1.0 / sides
        uvs.extend([[u0, y0], [u1, y0], [u1, y1], [u0, y1]])
    return kata.Geometry.polygons(
        positions,
        faces,
        4,
        point_ids=np.arange(id_base, id_base + 2 * sides, dtype=np.uint64),
        face_ids=np.arange(id_base, id_base + sides, dtype=np.uint64),
    ).replace(corner={"uv": np.array(uvs, dtype=np.float32)})


def _signed_volume(geometry: kata.Geometry) -> float:
    pos = geometry.point["position"].astype(np.float64)
    tris = packing.triangles(geometry)
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def _quad_plane(x_or_y: str, offset: float, *, span: float = 1.0) -> list[list[float]]:
    if x_or_y == "y":
        return [[-span, offset, -span], [span, offset, -span], [span, offset, span], [-span, offset, span]]
    return [[offset, -span, -span], [offset, span, -span], [offset, span, span], [offset, -span, span]]


def test_seam_check_compatible_phase_reversed_skin_and_subd() -> None:
    a = _quad_sleeve(6, 0.0, 1.0, phase=0, id_base=100).replace(
        point={
            "skin_joint": np.tile([[1, 2]], (12, 1)).astype(np.uint16),
            "skin_weight": np.tile([[0.4, 0.6]], (12, 1)).astype(np.float32),
        },
        whole={"joints": ["spine", "neck", "head"]},
    )
    b = _quad_sleeve(6, 1.0, 2.0, phase=2, id_base=200).replace(
        point={
            "skin_joint": np.tile([[0, 2]], (12, 1)).astype(np.uint16),
            "skin_weight": np.tile([[0.6, 0.4]], (12, 1)).astype(np.float32),
        },
        whole={"joints": ["head", "spine", "neck"]},
    )
    report = mesh.seam_check(a, b, check_subd=True)
    assert report["compatible"] is True
    assert report["counts"] == [6, 6]
    assert report["reversed_b"] is True
    assert report["position_gap_m"] < 1e-6
    assert report["normal_angle_deg"] < 1e-4
    assert report["uv_gap"] < 1e-6
    assert report["uv_oriented"] is True
    assert report["skin"] == {"max_weight_diff": pytest.approx(0.0, abs=1e-6), "missing_joints": [], "matched": True}
    assert report["welded_boundary_loops"] == 2
    assert report["seam_valences"] == [4] * 6
    assert report["subd_gap_m"] is not None
    assert report["subd_gap_m"] < 1e-5
    assert report["issues"] == []

    # Explicit reversed and shifted loop_b matches the exact same vertex correspondence.
    loop_a = report["matched_order"][0]
    loop_b = list(reversed(report["matched_order"][1]))
    explicit = mesh.seam_check(a, b, loop_a=loop_a, loop_b=loop_b[2:] + loop_b[:2])
    assert explicit["compatible"] is True
    assert explicit["matched_order"] == report["matched_order"]
    assert explicit["reversed_b"] is True

    # Subdivision check catches an unmatched crease meeting the seam.
    creased_a = a.replace(
        edge={"point": np.array([[0, 6]], dtype=np.uint32), "crease": np.array([2.0], dtype=np.float32)}
    )
    sharp_rep = mesh.seam_check(creased_a, b, check_subd=True)
    assert sharp_rep["compatible"] is False
    assert sharp_rep["subd_gap_m"] is not None
    assert sharp_rep["subd_gap_m"] > 1e-2


def test_seam_check_detects_mismatches_and_rejects_closed_meshes() -> None:
    a = _quad_sleeve(4, 0.0, 1.0, id_base=10)
    b = _quad_sleeve(4, 1.0, 2.0, id_base=50)

    # Position gap violation.
    gapped_b = b.replace(point={"position": b.point["position"] + np.array([0.0, 0.01, 0.0], dtype=np.float32)})
    gap_rep = mesh.seam_check(a, gapped_b)
    assert gap_rep["compatible"] is False
    assert gap_rep["position_gap_m"] == pytest.approx(0.01, abs=1e-6)
    assert any("position gap" in issue for issue in gap_rep["issues"])

    # Vertex count mismatch.
    count_rep = mesh.seam_check(a, _quad_sleeve(6, 1.0, 2.0, id_base=80))
    assert count_rep["compatible"] is False
    assert count_rep["counts"] == [4, 6]
    assert count_rep["matched_order"] == [[], []]
    assert any("count mismatch" in issue for issue in count_rep["issues"])

    # Mismatched UV orientation (u reversed on b).
    flipped_uv = b.corner["uv"].copy()
    flipped_uv[:, 0] = 1.0 - flipped_uv[:, 0]
    uv_rep = mesh.seam_check(a, b.replace(corner={"uv": flipped_uv}))
    assert uv_rep["compatible"] is False
    assert uv_rep["uv_oriented"] is False
    assert any("UV" in issue for issue in uv_rep["issues"])

    # Authored normal angle mismatch.
    norm_a = a.replace(corner={"normal": np.tile([[0.0, 1.0, 0.0]], (len(a.corner["point"]), 1)).astype(np.float32)})
    norm_b = b.replace(corner={"normal": np.tile([[0.0, -1.0, 0.0]], (len(b.corner["point"]), 1)).astype(np.float32)})
    norm_rep = mesh.seam_check(norm_a, norm_b)
    assert norm_rep["compatible"] is False
    assert norm_rep["normal_angle_deg"] == pytest.approx(180.0, abs=1e-3)
    assert any("normal angle" in issue for issue in norm_rep["issues"])

    # Missing skin joint / weight mismatch.
    skin_a = a.replace(
        point={"skin_joint": np.zeros((8, 1), dtype=np.uint16), "skin_weight": np.ones((8, 1), dtype=np.float32)},
        whole={"joints": ["neck"]},
    )
    skin_b = b.replace(
        point={"skin_joint": np.zeros((8, 1), dtype=np.uint16), "skin_weight": np.ones((8, 1), dtype=np.float32)},
        whole={"joints": ["chest"]},
    )
    skin_rep = mesh.seam_check(skin_a, skin_b)
    assert skin_rep["compatible"] is False
    assert skin_rep["skin"]["matched"] is False
    assert skin_rep["skin"]["missing_joints"] == ["chest", "neck"]

    # Inside-out reversed winding on b.
    inv_corners = b.corner["point"].reshape(-1, 4)[:, ::-1].reshape(-1)
    inv_uv = b.corner["uv"].reshape(-1, 4, 2)[:, ::-1, :].reshape(-1, 2)
    inv_b = b.replace(corner={"point": inv_corners, "uv": inv_uv})
    inv_rep = mesh.seam_check(a, inv_b)
    assert inv_rep["compatible"] is False
    assert any("reversed face winding" in issue for issue in inv_rep["issues"])

    # Non-open closed mesh rejection.
    closed_a, _ = mesh.cap_holes(a)
    with pytest.raises(ValueError, match="no open boundary loop"):
        mesh.seam_check(closed_a, b)
    with pytest.raises(ValueError, match="no open boundary loop"):
        mesh.seam_check(b, closed_a)


def test_seam_check_subd_corner_sharpness_tiny_uv_and_non_manifold() -> None:
    a = _quad_sleeve(6, 0.0, 1.0, id_base=100)
    b = _quad_sleeve(6, 1.0, 2.0, id_base=200)
    sharp_vals_a = np.zeros(len(a.point["position"]), dtype=np.float32)
    sharp_vals_a[6] = 2.0
    sharp_a = a.replace(point={"corner_sharpness": sharp_vals_a})
    unmatched = mesh.seam_check(sharp_a, b, check_subd=True)
    assert unmatched["compatible"] is False
    assert unmatched["subd_gap_m"] is not None
    assert unmatched["subd_gap_m"] > 1e-2
    assert any("subd" in issue for issue in unmatched["issues"])

    sharp_vals_b = np.zeros(len(b.point["position"]), dtype=np.float32)
    sharp_vals_b[0] = 2.0
    sharp_b = b.replace(point={"corner_sharpness": sharp_vals_b})
    matched = mesh.seam_check(sharp_a, sharp_b, check_subd=True)
    assert matched["compatible"] is True
    assert matched["subd_gap_m"] is not None
    assert matched["subd_gap_m"] < 1e-5

    small_a = _quad_sleeve(4, 0.0, 1.0, id_base=10)
    small_b = _quad_sleeve(4, 1.0, 2.0, id_base=50)
    tiny_a = small_a.replace(corner={"uv": (small_a.corner["uv"] * np.float32(2e-6)).astype(np.float32)})
    tiny_b = small_b.replace(corner={"uv": (small_b.corner["uv"] * np.float32(2e-6)).astype(np.float32)})
    tiny_rep = mesh.seam_check(tiny_a, tiny_b)
    assert tiny_rep["compatible"] is True
    assert tiny_rep["uv_oriented"] is True
    assert tiny_rep["uv_gap"] is not None
    assert tiny_rep["uv_gap"] < 1e-10

    rev_tiny_uv = tiny_b.corner["uv"].copy()
    rev_tiny_uv[:, 0] = np.float32(2e-6) - rev_tiny_uv[:, 0]
    rev_tiny_rep = mesh.seam_check(tiny_a, tiny_b.replace(corner={"uv": rev_tiny_uv}))
    assert rev_tiny_rep["compatible"] is False
    assert rev_tiny_rep["uv_oriented"] is False

    non_manifold = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0], [0.5, 0, 1]],
        [[0, 1, 2], [0, 1, 3], [0, 1, 4]],
        3,
    )
    with pytest.raises(ValueError, match="non-manifold edge"):
        mesh.seam_check(non_manifold, small_b)

    pinch = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
        [[0, 1, 2], [0, 3, 4]],
        3,
    )
    with pytest.raises(ValueError, match="non-manifold boundary vertex"):
        mesh.seam_check(pinch, small_b)

    iso_pos = np.vstack([small_a.point["position"], [[0.0, 1.0, 0.0]]]).astype(np.float32)
    iso_ids = np.concatenate([small_a.point["id"], np.array([99], dtype=np.uint64)])
    iso_a = small_a.replace(point={"id": iso_ids, "position": iso_pos})
    with pytest.raises(ValueError, match="no incident corners"):
        mesh.seam_check(iso_a, small_b, loop_a=[14, 15, 16, 99])


def test_intersecting_faces_diff_self_and_cross_with_quads() -> None:
    # Self-intersection over 4 quad faces (each triangulated into 2 tris).
    q_base = _quad_plane("y", 0.0, span=2.0)
    q_keep = _quad_plane("x", -0.5, span=1.0)
    q_hit_pos = _quad_plane("x", 0.5, span=1.0)
    q_clear = [[0.5, 2.0, -1.0], [0.5, 4.0, -1.0], [0.5, 4.0, 1.0], [0.5, 2.0, 1.0]]
    quad_corners = np.arange(16, dtype=np.uint32).reshape(4, 4)

    before_self = kata.Geometry.polygons(
        [*q_base, *q_keep, *q_hit_pos, *q_clear], quad_corners, 4, face_ids=[100, 200, 300, 400]
    )
    after_self = kata.Geometry.polygons(
        [*q_base, *q_keep, *q_clear, *q_hit_pos], quad_corners, 4, face_ids=[100, 200, 300, 400]
    )
    self_diff = mesh.intersecting_faces_diff(before_self, after_self)
    assert self_diff["crossing"] == {
        "introduced": [[100, 400]],
        "resolved": [[100, 300]],
        "inherited": [[100, 200]],
    }
    assert self_diff["touching"] == {"introduced": [], "resolved": [], "inherited": []}
    assert self_diff["introduced_face_ids"] == {"a": [100, 400]}

    # Cross-mesh diff with quads.
    mesh_a = kata.Geometry.polygons(q_base, [0, 1, 2, 3], 4, face_ids=[10])
    tri_quads = np.arange(12, dtype=np.uint32).reshape(3, 4)
    before_b = kata.Geometry.polygons([*q_keep, *q_hit_pos, *q_clear], tri_quads, 4, face_ids=[50, 60, 70])
    after_b = kata.Geometry.polygons([*q_keep, *q_clear, *q_hit_pos], tri_quads, 4, face_ids=[50, 60, 70])
    cross_diff = mesh.intersecting_faces_diff(mesh_a, mesh_a, before_b, after_b)
    assert cross_diff["crossing"] == {
        "introduced": [[10, 70]],
        "resolved": [[10, 60]],
        "inherited": [[10, 50]],
    }
    assert cross_diff["introduced_face_ids"] == {"a": [10], "b": [70]}

    # Touching-only introduction with touch threshold.
    flat = [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]]
    disjoint = kata.Geometry.polygons([*flat, [-0.5, 0.5, -0.2], [0.5, 0.5, -0.2], [0.0, 0.5, 0.3]], [0, 1, 2, 3, 4, 5])
    shallow = kata.Geometry.polygons(
        [*flat, [-0.5, -0.001, -0.2], [0.5, 0.001, -0.2], [0.0, 0.001, 0.3]], [0, 1, 2, 3, 4, 5]
    )
    touch_diff = mesh.intersecting_faces_diff(disjoint, shallow, touch=0.002)
    assert touch_diff["crossing"]["introduced"] == []
    assert touch_diff["touching"]["introduced"] == [[0, 1]]
    assert touch_diff["introduced_face_ids"] == {"a": [0, 1]}

    with pytest.raises(ValueError, match="before_b and after_b"):
        mesh.intersecting_faces_diff(mesh_a, mesh_a, before_b)


def test_intersecting_faces_diff_quad_crossing_excludes_touching() -> None:
    quad_a = kata.Geometry.polygons(
        [[-2.0, 0.0, -2.0], [2.0, 0.0, -2.0], [2.0, 0.0, 2.0], [-2.0, 0.0, 2.0]],
        [0, 1, 2, 3],
        4,
        face_ids=[10],
    )
    clear_pts = [[-1.0, 2.0, -1.0], [1.0, 2.0, -1.0], [1.0, 2.0, 1.0], [-1.0, 2.0, 1.0]]
    mixed_pts = [[-1.0, 0.5, -1.0], [1.0, -0.5, -1.0], [1.0, 0.5, 1.0], [-1.0, -0.001, 1.0]]
    clear_b = kata.Geometry.polygons(clear_pts, [0, 1, 2, 3], 4, face_ids=[20])
    mixed_b = kata.Geometry.polygons(mixed_pts, [0, 1, 2, 3], 4, face_ids=[20])

    raw = mesh.intersecting_faces(quad_a, mixed_b, touch=0.01)
    assert raw["crossing"].tolist() == [[0, 0]]
    assert raw["touching"].tolist() == [[1, 1]]

    cross_diff = mesh.intersecting_faces_diff(quad_a, quad_a, clear_b, mixed_b, touch=0.01)
    assert cross_diff["crossing"] == {"introduced": [[10, 20]], "resolved": [], "inherited": []}
    assert cross_diff["touching"] == {"introduced": [], "resolved": [], "inherited": []}
    assert cross_diff["introduced_face_ids"] == {"a": [10], "b": [20]}

    quad_corners = np.arange(8, dtype=np.uint32).reshape(2, 4)
    base_pts = quad_a.point["position"].tolist()
    before_self = kata.Geometry.polygons([*base_pts, *clear_pts], quad_corners, 4, face_ids=[10, 20])
    after_self = kata.Geometry.polygons([*base_pts, *mixed_pts], quad_corners, 4, face_ids=[10, 20])
    self_diff = mesh.intersecting_faces_diff(before_self, after_self, touch=0.01)
    assert self_diff["crossing"] == {"introduced": [[10, 20]], "resolved": [], "inherited": []}
    assert self_diff["touching"] == {"introduced": [], "resolved": [], "inherited": []}
    assert self_diff["introduced_face_ids"] == {"a": [10, 20]}


def test_cap_holes_closes_quad_cylinder_with_outward_winding_and_attrs(tmp_path: Path) -> None:
    cyl = _quad_sleeve(6, 0.0, 1.0, id_base=50)
    n_pts, n_corners = len(cyl.point["position"]), len(cyl.corner["point"])
    cyl = cyl.replace(
        point={
            "rest": cyl.point["position"].copy(),
            "morph/swell": np.full((n_pts, 3), 0.1, dtype=np.float32),
            "skin_joint": np.tile([[0, 1]], (n_pts, 1)).astype(np.uint16),
            "skin_weight": np.tile([[0.25, 0.75]], (n_pts, 1)).astype(np.float32),
        },
        corner={"normal": np.tile([[1.0, 0.0, 0.0]], (n_corners, 1)).astype(np.float32)},
        face={"region/wall": np.ones(6, dtype=bool)},
        whole={"joints": ["pelvis", "spine"]},
    )
    capped, report = mesh.cap_holes(cyl)
    assert report["loops"] == 2
    assert report["added_points"] == 2
    assert report["added_faces"] == 12
    assert len(report["cap_face_ids"]) == 12
    assert len(set(capped.point["id"].tolist())) == len(capped.point["id"]) == n_pts + 2
    assert len(set(capped.face["id"].tolist())) == len(capped.face["id"]) == 18
    assert report["cap_face_ids"] == capped.face["id"][6:].tolist()
    assert mesh.boundary_loops(capped) == []
    assert _signed_volume(capped) == pytest.approx(3.0 * np.sqrt(3.0) / 2.0, rel=1e-5)
    assert capped.face["region/cap"].tolist() == [False] * 6 + [True] * 12
    assert capped.face["region/wall"].tolist() == [True] * 6 + [False] * 12
    assert capped.whole["joints"] == ("pelvis", "spine")
    np.testing.assert_allclose(capped.point["skin_weight"][n_pts:].sum(axis=1), [1.0, 1.0], atol=1e-6)

    # New cap normals point +Y on the top cap and -Y on the bottom cap.
    cap_normals = capped.corner["normal"][n_corners:].reshape(12, 3, 3)[:, 0, :]
    ys = cap_normals[:, 1]
    assert int((ys > 0.99).sum()) == 6
    assert int((ys < -0.99).sum()) == 6

    # Already-closed mesh is a no-op.
    again, noop = mesh.cap_holes(capped)
    assert noop == {"loops": 0, "added_points": 0, "added_faces": 0, "cap_face_ids": []}
    assert again is capped

    # Custom region name and empty region validation.
    plugged, _ = mesh.cap_holes(cyl, region="plug")
    assert plugged.face["region/plug"].tolist() == [False] * 6 + [True] * 12
    with pytest.raises(ValueError, match="empty"):
        mesh.cap_holes(cyl, region="")

    # Step integration in a recipe.
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("cyl", cyl, kind="geometry", source="test", author="test", license="MIT")
    c = kata.Character(lib).apply(kata.algorithms.source.load, "tube", id="load", value=asset)
    c = c.apply(mesh.cap_holes, "tube", id="cap")
    assert c.receipt.reports["cap"] == report


def test_cap_holes_preserves_edges_region_zeroes_sharpness_and_rejects_bad_topology() -> None:
    cyl = _quad_sleeve(6, 0.0, 1.0, id_base=50)
    n_pts = len(cyl.point["position"])
    pre_cap_region = np.array([True, False, True, False, False, False], dtype=bool)
    edges = np.array([[0, 6], [1, 7]], dtype=np.uint32)
    creases = np.array([1.5, 2.5], dtype=np.float32)
    sharpness = np.full(n_pts, 3.0, dtype=np.float32)
    cyl = cyl.replace(
        point={"corner_sharpness": sharpness},
        face={"region/cap": pre_cap_region},
        edge={"point": edges, "crease": creases},
    )
    capped, report = mesh.cap_holes(cyl)
    assert report["added_points"] == 2
    assert report["added_faces"] == 12
    np.testing.assert_array_equal(capped.edge["point"], edges)
    np.testing.assert_array_equal(capped.edge["crease"], creases)
    assert capped.face["region/cap"].tolist() == [*pre_cap_region.tolist(), *([True] * 12)]
    np.testing.assert_array_equal(capped.point["corner_sharpness"][:n_pts], sharpness)
    np.testing.assert_array_equal(capped.point["corner_sharpness"][n_pts:], np.zeros(2, dtype=np.float32))

    non_manifold_edge = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0], [0.5, 0, 1]],
        [[0, 1, 2], [0, 1, 3], [0, 1, 4]],
        3,
    )
    with pytest.raises(ValueError, match="non-manifold edge"):
        mesh.cap_holes(non_manifold_edge)

    pinch = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
        [[0, 1, 2], [0, 3, 4]],
        3,
    )
    with pytest.raises(ValueError, match="non-manifold boundary vertex"):
        mesh.cap_holes(pinch)

    degen_size = kata.Geometry(
        point={"id": [0, 1, 2], "position": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]},
        corner={"point": [0, 1]},
        face={"id": [0], "size": [2]},
    )
    with pytest.raises(ValueError, match="degenerate face"):
        mesh.cap_holes(degen_size)

    degen_edge = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 1]], 3)
    with pytest.raises(ValueError, match="degenerate face edge"):
        mesh.cap_holes(degen_edge)


def test_mirror_reflects_attributes_reverses_winding_and_is_involution() -> None:
    open_cyl = _quad_sleeve(4, 0.0, 1.0, id_base=10)
    shifted = open_cyl.replace(point={"position": open_cyl.point["position"] + np.array([2.0, 0.0, 0.0], np.float32)})
    closed, _ = mesh.cap_holes(shifted)
    n_pts = len(closed.point["position"])
    n_corners = len(closed.corner["point"])
    rng = np.random.default_rng(11)
    pt_normals = rng.normal(size=(n_pts, 3)).astype(np.float32)
    pt_normals /= np.linalg.norm(pt_normals, axis=1, keepdims=True)
    corner_normals = pt_normals[closed.corner["point"]]
    joints = [
        "pelvis",
        "spine",
        "upper_arm.L",
        "upper_arm.R",
        "finger.L.thumb.01",
        "hip_l",
        "hip_r",
        "left_ear",
        "RightEye",
    ]
    g = closed.replace(
        point={
            "rest": closed.point["position"] * np.float32(0.5),
            "morph/a": np.tile([[0.25, -0.5, 0.75]], (n_pts, 1)).astype(np.float32),
            "normal": pt_normals,
        },
        corner={
            "normal": corner_normals,
            "uv": np.stack(
                [
                    np.linspace(0.0, 0.75, n_corners, dtype=np.float32),
                    np.linspace(0.1, 0.9, n_corners, dtype=np.float32),
                ],
                axis=1,
            ),
        },
        whole={"joints": joints},
    )

    vol_orig = _signed_volume(g)
    assert vol_orig > 1.5

    mirrored = mesh.mirror(g)
    np.testing.assert_array_equal(mirrored.point["position"][:, 0], -g.point["position"][:, 0])
    np.testing.assert_array_equal(mirrored.point["position"][:, 1:], g.point["position"][:, 1:])
    np.testing.assert_array_equal(mirrored.point["rest"][:, 0], -g.point["rest"][:, 0])
    np.testing.assert_array_equal(mirrored.point["morph/a"][:, 0], -g.point["morph/a"][:, 0])
    np.testing.assert_array_equal(mirrored.point["normal"][:, 0], -g.point["normal"][:, 0])
    np.testing.assert_array_equal(mirrored.point["id"], g.point["id"])
    np.testing.assert_array_equal(mirrored.face["id"], g.face["id"])
    np.testing.assert_array_equal(mirrored.face["size"], g.face["size"])
    assert _signed_volume(mirrored) == pytest.approx(vol_orig, rel=1e-5)
    assert mirrored.whole["joints"] == (
        "pelvis",
        "spine",
        "upper_arm.R",
        "upper_arm.L",
        "finger.R.thumb.01",
        "hip_r",
        "hip_l",
        "right_ear",
        "LeftEye",
    )

    # Double mirror is an exact identity across positions, winding, UVs, normals, morphs and joints.
    twice = mesh.mirror(mirrored)
    np.testing.assert_array_equal(twice.point["position"], g.point["position"])
    np.testing.assert_array_equal(twice.point["rest"], g.point["rest"])
    np.testing.assert_array_equal(twice.point["morph/a"], g.point["morph/a"])
    np.testing.assert_array_equal(twice.point["normal"], g.point["normal"])
    np.testing.assert_array_equal(twice.corner["point"], g.corner["point"])
    np.testing.assert_array_equal(twice.corner["normal"], g.corner["normal"])
    np.testing.assert_allclose(twice.corner["uv"], g.corner["uv"], atol=1e-6)
    assert twice.whole["joints"] == g.whole["joints"]

    # Toggle options and other axes.
    no_flip = mesh.mirror(g, flip_u=False, swap_sides=False)
    assert no_flip.whole["joints"] == g.whole["joints"]
    np.testing.assert_allclose(mesh.mirror(no_flip, flip_u=False, swap_sides=False).corner["uv"], g.corner["uv"])
    assert not np.allclose(no_flip.corner["uv"][:, 0], mirrored.corner["uv"][:, 0])

    for axis, col in (("y", 1), ("z", 2)):
        m_axis = mesh.mirror(g, axis=axis)
        np.testing.assert_array_equal(m_axis.point["position"][:, col], -g.point["position"][:, col])
        assert _signed_volume(m_axis) == pytest.approx(vol_orig, rel=1e-5)

    with pytest.raises(ValueError, match="axis"):
        mesh.mirror(g, axis="w")


def _landmark_world_pos(geometry: kata.Geometry, name: str) -> np.ndarray:
    anchor = geometry.whole["landmarks"][name]
    [tri_info] = packing.anchor_rows(geometry, [anchor])
    tri = packing.triangles(geometry)[tri_info["face"]]
    pts = geometry.point["position"][tri].astype(np.float64)
    weights = np.asarray(tri_info["barycentric"], dtype=np.float64)
    return np.asarray(weights @ pts, dtype=np.float64)


def test_mirror_edges_custom_corners_shading_and_swap_sides_edge_cases() -> None:
    open_cyl = _quad_sleeve(4, 0.0, 1.0, id_base=10)
    shifted = open_cyl.replace(point={"position": open_cyl.point["position"] + np.array([2.0, 0.0, 0.0], np.float32)})
    closed, _ = mesh.cap_holes(shifted)
    n_pts = len(closed.point["position"])
    n_corners = len(closed.corner["point"])
    rng = np.random.default_rng(19)
    outline_n = rng.normal(size=(n_pts, 3)).astype(np.float32)
    outline_n /= np.linalg.norm(outline_n, axis=1, keepdims=True)
    hair_hi = rng.normal(size=(n_corners, 3)).astype(np.float32)
    hair_hi /= np.linalg.norm(hair_hi, axis=1, keepdims=True)
    hair_flow = rng.normal(size=(n_corners, 2)).astype(np.float32)
    custom_tag = np.arange(n_corners, dtype=np.int32)
    edges = np.array([[0, 1], [1, 5]], dtype=np.uint32)
    creases = np.array([1.25, 2.75], dtype=np.float32)
    seams = np.array([True, False], dtype=bool)
    joints = [
        "clavicle",
        "upright",
        "cleft",
        "leftover",
        "copyright",
        "pelvis",
        "arm_Left01",
        "Left01",
        "arm-L",
        "L-arm",
        "arm-R-01",
    ]
    g = closed.replace(
        point={"outline_normal": outline_n},
        corner={"hair_highlight": hair_hi, "hair_flow": hair_flow, "custom_tag": custom_tag},
        edge={"point": edges, "crease": creases, "seam": seams},
        whole={"joints": joints},
    )

    mirrored = mesh.mirror(g)
    np.testing.assert_array_equal(mirrored.edge["point"], edges)
    np.testing.assert_array_equal(mirrored.edge["crease"], creases)
    np.testing.assert_array_equal(mirrored.edge["seam"], seams)
    assert mirrored.corner["custom_tag"][:4].tolist() == [0, 3, 2, 1]
    assert mirrored.corner["custom_tag"][16:19].tolist() == [16, 18, 17]
    np.testing.assert_array_equal(mirrored.point["outline_normal"][:, 0], -outline_n[:, 0])
    np.testing.assert_array_equal(mirrored.point["outline_normal"][:, 1:], outline_n[:, 1:])
    np.testing.assert_array_equal(mirrored.corner["hair_highlight"][:4, 0], -hair_hi[[0, 3, 2, 1], 0])
    np.testing.assert_array_equal(mirrored.corner["hair_highlight"][:4, 1:], hair_hi[[0, 3, 2, 1], 1:])
    np.testing.assert_array_equal(mirrored.corner["hair_flow"][:4, 0], -hair_flow[[0, 3, 2, 1], 0])
    np.testing.assert_array_equal(mirrored.corner["hair_flow"][:4, 1], hair_flow[[0, 3, 2, 1], 1])

    no_flip = mesh.mirror(g, flip_u=False)
    np.testing.assert_array_equal(no_flip.corner["hair_flow"][:4], hair_flow[[0, 3, 2, 1]])

    assert mirrored.whole["joints"] == (
        "clavicle",
        "upright",
        "cleft",
        "leftover",
        "copyright",
        "pelvis",
        "arm_Right01",
        "Right01",
        "arm-R",
        "R-arm",
        "arm-L-01",
    )

    twice = mesh.mirror(mirrored)
    np.testing.assert_array_equal(twice.point["outline_normal"], outline_n)
    np.testing.assert_array_equal(twice.corner["hair_highlight"], hair_hi)
    np.testing.assert_array_equal(twice.corner["hair_flow"], hair_flow)
    np.testing.assert_array_equal(twice.corner["custom_tag"], custom_tag)
    assert twice.whole["joints"] == g.whole["joints"]


def test_mirror_remaps_landmarks_across_triangles_quads_and_ngons() -> None:
    positions = np.array(
        [
            [1.0, 0.2, 0.3],
            [2.3, 0.5, -0.4],
            [1.4, 1.7, 0.8],
            [0.5, 2.0, -0.5],
            [1.8, 2.1, -0.2],
            [2.1, 3.4, 0.9],
            [0.7, 3.1, 1.2],
            [1.0, 4.0, 0.0],
            [2.2, 4.1, -0.6],
            [2.8, 5.0, 0.2],
            [2.0, 5.9, 1.1],
            [0.9, 5.2, 0.7],
        ],
        dtype=np.float32,
    )
    landmarks = {
        "nose": {"face": 100, "triangle": 0, "barycentric": [0.2, 0.3, 0.5]},
        "cheek.L": {"face": 200, "triangle": 0, "barycentric": [0.15, 0.55, 0.3]},
        "cheek.R": {"face": 200, "triangle": 1, "barycentric": [0.25, 0.35, 0.4]},
        "brow_Left01": {"face": 300, "triangle": 0, "barycentric": [0.1, 0.2, 0.7]},
        "temple-L": {"face": 300, "triangle": 1, "barycentric": [0.3, 0.45, 0.25]},
        "ear_l": {"face": 300, "triangle": 2, "barycentric": [0.5, 0.2, 0.3]},
    }
    g = kata.Geometry.polygons(
        positions,
        np.arange(12, dtype=np.uint32),
        [3, 4, 5],
        face_ids=[100, 200, 300],
    ).replace(whole={"landmarks": landmarks})

    expected_swap = {
        "nose": "nose",
        "cheek.L": "cheek.R",
        "cheek.R": "cheek.L",
        "brow_Left01": "brow_Right01",
        "temple-L": "temple-R",
        "ear_l": "ear_r",
    }
    for axis, col in (("x", 0), ("y", 1), ("z", 2)):
        mirrored = mesh.mirror(g, axis=axis)
        assert set(mirrored.whole["landmarks"]) == set(expected_swap.values())
        for orig_name, swapped_name in expected_swap.items():
            expected_pos = _landmark_world_pos(g, orig_name)
            expected_pos[col] = -expected_pos[col]
            np.testing.assert_allclose(_landmark_world_pos(mirrored, swapped_name), expected_pos, atol=1e-5)
        twice = mesh.mirror(mirrored, axis=axis)
        assert twice.whole["landmarks"] == g.whole["landmarks"]

    no_swap = mesh.mirror(g, swap_sides=False)
    assert set(no_swap.whole["landmarks"]) == set(landmarks)
    for name in landmarks:
        expected_pos = _landmark_world_pos(g, name)
        expected_pos[0] = -expected_pos[0]
        np.testing.assert_allclose(_landmark_world_pos(no_swap, name), expected_pos, atol=1e-5)
