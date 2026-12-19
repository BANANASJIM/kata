"""Mesh algorithms (`weld`, `flip_caps`, `sheets`) and read-only mesh queries."""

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
    assert {"weld", "flip_caps", "sheets"} <= registered
    assert {"vertex_normals", "boundary_loops", "intersecting_faces", "ray_hits"} <= queries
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
