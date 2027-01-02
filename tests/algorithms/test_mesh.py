"""Mesh algorithms (`weld`, `flip_caps`, `sheets`, `cap_holes`, `mirror`) and read-only mesh queries."""

import json
import math
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

import kata
from kata.algorithms import mesh, rig, shading, shape, skin, source, surface, topology
from kata.core import packing
from kata.core.algorithm import QUERIES, TABLE, registered
from kata.core.value import digest as value_digest
from kata.kernels import native
from kata.kernels.mesh import seam_curve
from tests.algorithms.shape_fixtures import quad_grid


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
    registered = {entry.id for entry in TABLE.values()}
    queries = QUERIES.keys()
    assert {
        "weld",
        "flip_caps",
        "sheets",
        "cap_holes",
        "mirror",
        "combine",
        "cull_faces",
        "extract_faces",
        "seam_sync",
        "tag_region",
    } <= registered
    assert {
        "vertex_normals",
        "boundary_loops",
        "intersecting_faces",
        "intersecting_pairs",
        "ray_hits",
        "seam_check",
        "symmetry_map",
    } <= queries
    assert not (queries & registered)
    assert kata.spec("ray_hits")["kind"] == "query"
    assert kata.spec("symmetry_map")["kind"] == "query"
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
    assert report == {
        "warnings": [],
        "vertices": [6, 4],
        "differing": {"id": 2, "tag": 1},
        "degenerate_faces": 0,
        "degenerate_face_ids": [],
    }

    empty = kata.Geometry.polygons(np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), 3)
    welded_empty, empty_report = mesh.weld(empty)
    assert len(welded_empty.point["position"]) == 0
    assert empty_report == {
        "warnings": [],
        "vertices": [0, 0],
        "differing": {},
        "degenerate_faces": 0,
        "degenerate_face_ids": [],
    }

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
    assert place_rep == {"warnings": [], "moved": 1, "missing": []}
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
    assert pl_rep == {"warnings": [], "moved": 0, "missing": [1]}

    isolated = kata.Geometry(point={"id": [7], "position": np.array([[1.0, 2.0, 3.0]], dtype=np.float32)})
    moved, report = shape.offset(isolated, ids=[7], delta=[[0.1, 0.2, 0.3]], frame="surface")
    assert np.isfinite(moved.point["position"]).all()
    np.testing.assert_allclose(moved.point["position"][0], [1.1, 2.2, 3.3], atol=1e-6)
    assert any("zero surface normal" in w for w in report.get("warnings", ()))

    with pytest.raises(ValueError, match=r"'frame'.*one of .*got 'local'"):
        shape.offset(isolated, ids=[7], delta=[[0.1, 0.0, 0.0]], frame="local")


def test_intersecting_faces_checks_self_and_pair_and_separates_touching() -> None:
    flat = [[-1, 0, -1], [1, 0, -1], [0, 0, 1]]
    shallow = kata.Geometry.polygons(
        [*flat, [-0.5, -0.001, -0.2], [0.5, 0.001, -0.2], [0, 0.001, 0.3]], [0, 1, 2, 3, 4, 5]
    )
    assert mesh.intersecting_faces(shallow)["crossing"].tolist() == [[0, 1]]
    # Pairs of IDs, the lesser one first, whatever way the mesh lists them.
    named = shallow.replace(face={"id": np.array([2**60, 4], dtype=np.uint64)})
    assert mesh.intersecting_faces(named)["crossing"].tolist() == [[4, 2**60]]
    hits = mesh.intersecting_faces(shallow, touch=0.002)
    assert (hits["crossing"].tolist(), hits["touching"].tolist()) == ([], [[0, 1]])

    a = kata.Geometry.polygons([[0, 0, 0], [2, 0, -1], [2, 0, 1]], [0, 1, 2])
    b = kata.Geometry.polygons([[0, 0, 0], [1, -1, 0], [1, 1, 0]], [0, 1, 2])
    assert mesh.intersecting_faces(a, b, touch=0.01)["crossing"].tolist() == [[0, 0]]

    with pytest.raises(ValueError, match="together"):
        native.intersecting_faces(a.point["position"], packing.triangles(a), b.point["position"])
    with pytest.raises(ValueError, match="a_faces reference vertex 9"):
        native.intersecting_faces(a.point["position"], [[0, 1, 9]])


def test_locate_names_each_patch_and_looks_at_it() -> None:
    # Two sheets a metre apart that face +X and do not hide each other, 6 by 6 faces of a centimetre, with long IDs.
    rows = [[y / 100, z / 100] for y in range(7) for z in range(7)]
    quads = [[r * 7 + c, r * 7 + c + 7, r * 7 + c + 8, r * 7 + c + 1] for r in range(6) for c in range(6)]
    points = [[0, y, z] for y, z in rows] + [[1, y + 1, z] for y, z in rows]
    faces = [*quads, *[[i + 49 for i in quad] for quad in quads]]
    ids = np.arange(72, dtype=np.uint64) + 2**60
    sheets = kata.Geometry.polygons(points, faces, 4, face_ids=ids)
    sheets, _ = mesh.tag_region(sheets, "palm", faces=ids[36:].tolist())
    for name, column in (("near", 3), ("far", 6)):
        sheets, _ = mesh.tag_region(sheets, name, line=[row * 7 + column for row in range(7)])
    asked = [int(ids[i]) for i in (36 + 14, 14, 15, 20, 5)]
    places = mesh.locate(sheets, asked)
    # Faces 14, 15 and 20 meet; 5 and 50 lie alone, and patches of one size come in the order of the mesh.
    assert [place["faces"] for place in places] == [ids[[14, 15, 20]].tolist(), [ids[5]], [ids[50]]]
    assert [place["regions"] for place in places] == [[], [], ["palm"]]
    assert places[0]["lines"] == pytest.approx({"near": 0, "far": 0.02}, abs=1e-7)
    assert places[1]["lines"] == pytest.approx({"far": 0, "near": 0.02}, abs=1e-7)
    assert places[0]["position"] == pytest.approx([0, 0.03, 0.03], abs=1e-7)
    assert places[0]["size_m"] == pytest.approx(np.hypot(0.02, 0.02), abs=1e-7)
    # Of the lines that pass, the one that has most of the patch comes first.
    crossed, _ = mesh.tag_region(sheets, "across", line=[2 * 7 + column for column in range(7)])
    crossed, _ = mesh.tag_region(crossed, "along", line=[row * 7 + 2 for row in range(7)])
    assert list(mesh.locate(crossed, ids[[8, 14, 20]].tolist())[0]["lines"]) == ["along", "near", "across"]
    camera = places[0]["camera"]
    assert camera["look_at"] == places[0]["position"]
    assert "near" not in camera
    assert (places[0]["shown"], places[0]["cut_away"]) == (pytest.approx(1), None)
    assert np.subtract(camera["position"], camera["look_at"]) == pytest.approx([camera["height"], 0, 0], abs=1e-6)
    assert mesh.locate(sheets, "palm")[0]["faces"] == ids[36:].tolist()
    assert mesh.locate(sheets, []) == []
    with pytest.raises(ValueError, match=r"no face has the ID \[14\]; give IDs of this geometry, not rows"):
        mesh.locate(sheets, [14, int(ids[14])])


@pytest.mark.gpu
def test_the_camera_of_a_place_shows_it() -> None:
    ball = surface.subd_evaluate(_closed_cube(), level=3)[0]
    asked = ball.face["id"][[17]]
    (place,) = mesh.locate(ball, asked)
    picture = kata.render({"ball": ball}, place["camera"], size=(64, 64))
    assert (picture.pick(32, 32) or {})["face"] == int(asked[0])


def _boxes(*boxes: tuple[float, float]) -> kata.Geometry:
    """Closed boxes one in another, by half their width and half their height; the inner ones face inward."""
    cube = _closed_cube()
    corners = cube.corner["point"].reshape(-1, 4).astype(np.int64)
    points = np.concatenate([cube.point["position"] * [w, h, w] for w, h in boxes])
    faces = np.concatenate([(corners if k == 0 else corners[:, ::-1]) + 8 * k for k in range(len(boxes))])
    return kata.Geometry.polygons(points, faces, 4)


@pytest.mark.gpu
def test_a_covered_place_is_shown_from_the_side_or_cut_open() -> None:
    # A wall stands before the front of a box, as wide as it.
    box, wall = _closed_cube(), [[-1, -1, 1.2], [1, -1, 1.2], [1, 1, 1.2], [-1, 1, 1.2]]
    covered = kata.Geometry.polygons(
        np.concatenate([box.point["position"], wall]), [*box.corner["point"].tolist(), 8, 9, 10, 11], 4
    )
    front = int(covered.face["id"][5])
    high = kata.Geometry.polygons(
        np.concatenate([box.point["position"], np.array(wall) + np.array([0, 0, 1.5])]),
        [*box.corner["point"].tolist(), 8, 9, 10, 11],
        4,
    )
    (place,) = mesh.locate(high, [front])
    assert place["cut_away"] is None
    toward = np.subtract(place["camera"]["position"], place["position"])
    # Past the wall, and no further to the side than it takes for half of the face to show: some 30 degrees, and up to a
    # step more between the ways that are tried.
    assert math.cos(math.radians(55)) < toward[2] / np.linalg.norm(toward) < math.cos(math.radians(20))
    assert 0.5 <= place["shown"] < 0.9
    picture = kata.render({"high": high}, place["camera"], size=(100, 100))
    assert front in {(picture.pick(x, y) or {"face": None})["face"] for x in range(20, 80, 5) for y in range(20, 80, 5)}

    # A sheet close behind another shows from its back alone, which is not the face that was asked for.
    sheets = kata.Geometry.polygons(np.concatenate([wall, np.array(wall) + np.array([0, 0, 0.05])]), range(8), 4)
    (place,) = mesh.locate(sheets, [int(sheets.face["id"][0])])
    assert place["cut_away"] is not None
    assert place["camera"]["position"][2] > place["position"][2]
    # Nothing outside sees the inside of a closed box.
    names = {"region/shell": np.arange(12) < 6, "region/lining": np.arange(12) >= 6}
    closed = _boxes((1, 1), (0.5, 0.5)).replace(face=names)
    inner = int(closed.face["id"][6 + 5])
    (place,) = mesh.locate(closed, [inner])
    assert place["regions"] == ["lining"]
    assert place["shown"] == pytest.approx(1)
    assert set(place["cut_away"]["regions"]) == {"shell", "lining"}
    picture = kata.render({"closed": closed}, place["camera"], size=(100, 100))
    assert (picture.pick(50, 50) or {})["face"] == inner


def test_a_face_half_covered_is_not_said_to_show_whole() -> None:
    corners = [
        [x, y, z] for z, right in ((0, 1), (0.01, -0.2)) for x, y in ((-1, -1), (right, -1), (right, 1), (-1, 1))
    ]
    pair = kata.Geometry.polygons(corners, range(8), 4)
    (place,) = mesh.locate(pair, [0])
    # The cover ends 0.8 of the way over a face 2 wide.
    assert place["shown"] == pytest.approx(0.6, abs=0.07)
    assert place["cut_away"] is None


def test_the_inside_of_a_closed_room_is_cut_through_its_middle() -> None:
    room = _boxes((1, 1), (0.5, 0.5))
    lining = room.face["id"][6:].tolist()
    (place,) = mesh.locate(room, lining)
    camera = place["camera"]
    distance = np.linalg.norm(np.subtract(camera["position"], camera["look_at"]))
    assert camera["near"] == pytest.approx(distance)
    # The far wall and the far halves of the others that face the viewer.
    assert 0.25 < place["shown"] <= 0.5
    assert place["cut_away"] is not None


def test_a_place_that_faces_every_way_has_a_camera_too() -> None:
    cube = _closed_cube()
    (place,) = mesh.locate(cube, cube.face["id"].tolist())
    assert np.isfinite(place["camera"]["position"]).all()
    # Three of the six sides show at once, from over a corner.
    assert place["shown"] == pytest.approx(0.5)
    assert place["cut_away"] is None


def _closed_cube() -> kata.Geometry:
    corners = [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return kata.Geometry.polygons(corners, faces, 4)


def test_ray_hits_nearest_all_hits_regions_and_degenerates() -> None:
    g = _strips()
    origins = np.array([[1.5, 0, 2], [1.5, 0, -1], [4.5, 0, 2], [0, -1, 0], [1, 0, 0], [1, 0, -1]])
    directions = [[0, 0, -3], [0, 0, 4], [0, 0, 1], [0, 0, -1], [1, 0, 0], [0, 0, -1]]
    hits = mesh.ray_hits(g, origins, directions)
    assert hits["ray"].tolist() == [0, 1, 3]
    assert hits["triangle_row"].tolist() == [3, 0, 0]
    assert hits["distance"].tolist() == [1, 1, 0]
    assert hits["normal"].tolist() == [[0, 0, 1]] * 3
    np.testing.assert_allclose(hits["point"], np.array([[1.5, 0, 1], [1.5, 0, 0], [0, -1, 0]]), atol=1e-7)
    assert hits["barycentric"][2].tolist() == [1, 0, 0]

    # Region mask and ordered subset tie-breaking on shared edge.
    pair_o, pair_d = [[6, 0, 3], [1, 0, 3]], [[0, 0, -1]] * 2
    by_region = mesh.ray_hits(g, pair_o, pair_d, region="outer", all_hits=True)
    assert by_region["triangle_row"].tolist() == [4, 5]
    ordered = native.ray_hits(g.point["position"], packing.triangles(g), pair_o, pair_d, subset=[5, 4], all_hits=True)
    assert ordered["triangle_row"].tolist() == [5, 4]
    assert ordered["distance"].tolist() == [1, 1]

    # Nearest vs all_hits ordering.
    o4 = [[1.5, 0, 2], [4.5, 0, 2], [1.5, 0, -1], [1.5, 0, 1]]
    d4 = [[0, 0, -3], [0, 0, 1], [0, 0, 4], [0, 0, -1]]
    every = mesh.ray_hits(g, o4, d4, all_hits=True)
    assert _by_ray(every, "distance", 4) == [[1, 2], [], [1, 2], [0, 1]]
    assert _by_ray(every, "triangle_row", 4) == [[3, 0], [], [0, 3], [3, 0]]
    nearest = mesh.ray_hits(g, o4, d4)
    first = np.flatnonzero(np.diff(every["ray"], prepend=-1))
    for key in ["ray", "triangle_row", "face_id", "distance", "barycentric", "point", "normal"]:
        np.testing.assert_array_equal(nearest[key], every[key][first])

    # Deep stack of 513 triangles keeps every hit in distance order.
    heights = np.random.default_rng(7).permutation(513)
    stack_pts = np.tile([[0, 0, 0], [2, 0, 0], [0, 2, 0]], (len(heights), 1)).astype(np.float32)
    stack_pts[:, 2] = np.repeat(heights, 3)
    stack_faces = np.arange(len(stack_pts), dtype=np.uint32).reshape(-1, 3)
    stack_hits = native.ray_hits(stack_pts, stack_faces, [[0.5, 0.5, -1]], [[0, 0, 1]], all_hits=True)
    np.testing.assert_array_equal(stack_hits["triangle_row"], np.argsort(heights))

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
    assert degen_hits["triangle_row"].tolist() == [1, 0]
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
    a, b, c = (points[faces[every["triangle_row"], k]] for k in range(3))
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
        ([[0, 0, 0]], [[0, 0, 1]], "missing", "no region 'missing'"),
    ],
)
def test_ray_hits_invalid_inputs_explain_why(
    origins: ArrayLike, directions: ArrayLike, region: str | None, says: str
) -> None:
    with pytest.raises(ValueError, match=says):
        mesh.ray_hits(_strips(), origins, directions, region=region)


def test_ray_hits_reject_incomplete_polygon_tables_even_on_a_miss() -> None:
    quad = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], range(4), 4)
    rays = [[2, 2, 1]], [[0, 0, -1]]
    for broken, column in (
        (kata.Geometry(), "point.position"),
        (kata.Geometry(point=quad.point), "corner.point"),
        (quad.replace(face={"id": None}), "face.id"),
        (quad.replace(face={"size": None}), "face.size"),
    ):
        with pytest.raises(ValueError, match=column):
            mesh.ray_hits(broken, *rays)
    empty = kata.Geometry.polygons(np.empty((0, 3)), [])
    assert not mesh.ray_hits(empty, *rays)["face_id"].size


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
        uvs.extend([[u0, -y0], [u1, -y0], [u1, -y1], [u0, -y1]])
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


def test_what_an_edit_introduced_goes_by_face_id() -> None:
    base = _quad_plane("y", 0.0, span=2.0)
    left, right = (_quad_plane("x", x, span=1.0) for x in (-0.5, 0.5))
    above = [[0.5, 2.0, -1.0], [0.5, 4.0, -1.0], [0.5, 4.0, 1.0], [0.5, 2.0, 1.0]]
    corners = np.arange(16, dtype=np.uint32).reshape(4, 4)
    before, after = (
        kata.Geometry.polygons([*base, *left, *third, *fourth], corners, 4, face_ids=[100, 200, 300, 400])
        for third, fourth in ((right, above), (above, right))
    )
    assert mesh.intersecting_faces(before)["crossing"].tolist() == [[100, 200], [100, 300]]
    assert topology.cage_topology(after, start=before)["changes"]["crossing"] == {
        "introduced": [[100, 400]],
        "resolved": [[100, 300]],
        "inherited": [[100, 200]],
    }


def test_a_pair_of_quads_that_crosses_is_not_among_those_that_touch() -> None:
    quad_a = kata.Geometry.polygons(
        [[-2.0, 0.0, -2.0], [2.0, 0.0, -2.0], [2.0, 0.0, 2.0], [-2.0, 0.0, 2.0]],
        [0, 1, 2, 3],
        4,
        face_ids=[10],
    )
    mixed = [[-1.0, 0.5, -1.0], [1.0, -0.5, -1.0], [1.0, 0.5, 1.0], [-1.0, -0.001, 1.0]]
    quad_b = kata.Geometry.polygons(mixed, [0, 1, 2, 3], 4, face_ids=[20])
    found = mesh.intersecting_faces(quad_a, quad_b, touch=0.01)
    # One pair of triangles crosses and another touches; both are of these two faces.
    assert found["crossing"].tolist() == [[10, 20]]
    assert found["touching"].tolist() == []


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
    assert noop == {"warnings": [], "loops": 0, "added_points": 0, "added_faces": 0, "cap_face_ids": []}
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

    mirrored = mesh.mirror(g)[0]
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
    twice = mesh.mirror(mirrored)[0]
    np.testing.assert_array_equal(twice.point["position"], g.point["position"])
    np.testing.assert_array_equal(twice.point["rest"], g.point["rest"])
    np.testing.assert_array_equal(twice.point["morph/a"], g.point["morph/a"])
    np.testing.assert_array_equal(twice.point["normal"], g.point["normal"])
    np.testing.assert_array_equal(twice.corner["point"], g.corner["point"])
    np.testing.assert_array_equal(twice.corner["normal"], g.corner["normal"])
    np.testing.assert_allclose(twice.corner["uv"], g.corner["uv"], atol=1e-6)
    assert twice.whole["joints"] == g.whole["joints"]

    # Toggle options and other axes.
    no_flip = mesh.mirror(g, uv_mode="keep", swap_sides=False)[0]
    assert no_flip.whole["joints"] == g.whole["joints"]
    np.testing.assert_allclose(mesh.mirror(no_flip, uv_mode="keep", swap_sides=False)[0].corner["uv"], g.corner["uv"])
    assert not np.allclose(no_flip.corner["uv"][:, 0], mirrored.corner["uv"][:, 0])

    offset_u = mesh.mirror(g, uv_mode="offset_u", swap_sides=False)[0]
    np.testing.assert_allclose(offset_u.corner["uv"][:, 0], no_flip.corner["uv"][:, 0] + 1.0, atol=1e-6)
    np.testing.assert_allclose(offset_u.corner["uv"][:, 1], no_flip.corner["uv"][:, 1], atol=1e-6)

    for axis, col in (("y", 1), ("z", 2)):
        m_axis = mesh.mirror(g, axis=axis)[0]
        np.testing.assert_array_equal(m_axis.point["position"][:, col], -g.point["position"][:, col])
        assert _signed_volume(m_axis) == pytest.approx(vol_orig, rel=1e-5)

    with pytest.raises(ValueError, match="axis"):
        mesh.mirror(g, axis="w")
    with pytest.raises(ValueError, match="uv_mode"):
        mesh.mirror(g, uv_mode="invalid")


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
    tangent = rng.normal(size=(n_corners, 3)).astype(np.float32)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    flow = rng.normal(size=(n_corners, 2)).astype(np.float32)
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
        corner={"tangent": tangent, "flow": flow, "custom_tag": custom_tag},
        edge={"point": edges, "crease": creases, "seam": seams},
        whole={"joints": joints},
    )

    mirrored = mesh.mirror(g)[0]
    np.testing.assert_array_equal(mirrored.edge["point"], edges)
    np.testing.assert_array_equal(mirrored.edge["crease"], creases)
    np.testing.assert_array_equal(mirrored.edge["seam"], seams)
    assert mirrored.corner["custom_tag"][:4].tolist() == [0, 3, 2, 1]
    assert mirrored.corner["custom_tag"][16:19].tolist() == [16, 18, 17]
    np.testing.assert_array_equal(mirrored.point["outline_normal"][:, 0], -outline_n[:, 0])
    np.testing.assert_array_equal(mirrored.point["outline_normal"][:, 1:], outline_n[:, 1:])
    # Under uv_mode="flip" (u' = 1 - u), T' = -M T keeps the mirrored axis and negates the other two.
    np.testing.assert_array_equal(mirrored.corner["tangent"][:4, 0], tangent[[0, 3, 2, 1], 0])
    np.testing.assert_array_equal(mirrored.corner["tangent"][:4, 1:], -tangent[[0, 3, 2, 1], 1:])
    np.testing.assert_array_equal(mirrored.corner["flow"][:4, 0], -flow[[0, 3, 2, 1], 0])
    np.testing.assert_array_equal(mirrored.corner["flow"][:4, 1], flow[[0, 3, 2, 1], 1])

    no_flip = mesh.mirror(g, uv_mode="keep")[0]
    np.testing.assert_array_equal(no_flip.corner["flow"][:4], flow[[0, 3, 2, 1]])
    np.testing.assert_array_equal(no_flip.corner["tangent"][:4, 0], -tangent[[0, 3, 2, 1], 0])
    np.testing.assert_array_equal(no_flip.corner["tangent"][:4, 1:], tangent[[0, 3, 2, 1], 1:])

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

    twice = mesh.mirror(mirrored)[0]
    np.testing.assert_array_equal(twice.point["outline_normal"], outline_n)
    np.testing.assert_array_equal(twice.corner["tangent"], tangent)
    np.testing.assert_array_equal(twice.corner["flow"], flow)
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
        mirrored = mesh.mirror(g, axis=axis)[0]
        assert set(mirrored.whole["landmarks"]) == set(expected_swap.values())
        for orig_name, swapped_name in expected_swap.items():
            expected_pos = _landmark_world_pos(g, orig_name)
            expected_pos[col] = -expected_pos[col]
            np.testing.assert_allclose(_landmark_world_pos(mirrored, swapped_name), expected_pos, atol=1e-5)
        twice = mesh.mirror(mirrored, axis=axis)[0]
        assert twice.whole["landmarks"] == g.whole["landmarks"]

    no_swap = mesh.mirror(g, swap_sides=False)[0]
    assert set(no_swap.whole["landmarks"]) == set(landmarks)
    for name in landmarks:
        expected_pos = _landmark_world_pos(g, name)
        expected_pos[0] = -expected_pos[0]
        np.testing.assert_allclose(_landmark_world_pos(no_swap, name), expected_pos, atol=1e-5)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("uv_mode", ["flip", "offset_u", "keep"])
def test_mirror_tangent_and_handedness_exact_across_uv_modes_and_axes(axis: str, uv_mode: str) -> None:
    from kata.kernels import normals as normals_kernel  # noqa: PLC0415

    # Build a tilted non-axis-aligned triangle with arbitrary non-trivial T, B, and N.
    origin = np.array([0.4, -0.2, 0.7], dtype=np.float64)
    u_vec = np.array([0.6, 0.5, -0.3], dtype=np.float64)
    v_vec = np.array([-0.2, 0.4, 0.8], dtype=np.float64)
    uvs = np.array([[0.15, 0.2], [0.85, 0.25], [0.25, 0.9]], dtype=np.float64)
    pts = np.array([origin + u * u_vec + v * v_vec for u, v in uvs], dtype=np.float32)

    def _analytic_tangent4(geom: kata.Geometry) -> np.ndarray:
        p64 = geom.point["position"].astype(np.float64)
        c_pts = geom.corner["point"].astype(np.intp)
        sizes = geom.face["size"].astype(np.int64)
        uv64 = geom.corner["uv"].astype(np.float64)
        e_u, e_v = normals_kernel.uv_corner_basis(p64, c_pts, sizes, uv64)
        tri = p64[c_pts]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        n = n / np.linalg.norm(n)
        n_rep = np.tile(n, (3, 1))
        t_orth = e_u - n_rep * np.einsum("ij,ij->i", e_u, n_rep)[:, None]
        t_orth = t_orth / np.linalg.norm(t_orth, axis=1, keepdims=True)
        w = np.where(np.einsum("ij,ij->i", np.cross(n_rep, t_orth), e_v) < 0.0, -1.0, 1.0)
        return np.column_stack([t_orth, w]).astype(np.float32)

    base = kata.Geometry.polygons(pts, [[0, 1, 2]], 3).replace(corner={"uv": uvs.astype(np.float32)})
    tan_true = _analytic_tangent4(base)
    pt_tan = np.zeros((3, 4), dtype=np.float32)
    pt_tan[base.corner["point"]] = tan_true
    base = base.replace(point={"tangent": pt_tan}, corner={"tangent": tan_true})

    mirrored = mesh.mirror(base, axis=axis, uv_mode=uv_mode)[0]
    expected = _analytic_tangent4(mirrored)
    got_corner = mirrored.corner["tangent"]
    dots = np.einsum("ij,ij->i", got_corner[:, :3].astype(np.float64), expected[:, :3].astype(np.float64))
    assert float(dots.min()) > 0.999
    np.testing.assert_array_equal(got_corner[:, 3], expected[:, 3])

    got_point = mirrored.point["tangent"][mirrored.corner["point"]]
    pt_dots = np.einsum("ij,ij->i", got_point[:, :3].astype(np.float64), expected[:, :3].astype(np.float64))
    assert float(pt_dots.min()) > 0.999
    np.testing.assert_array_equal(got_point[:, 3], expected[:, 3])

    if uv_mode in {"flip", "keep"}:
        twice = mesh.mirror(mirrored, axis=axis, uv_mode=uv_mode)[0]
        np.testing.assert_allclose(twice.corner["tangent"], base.corner["tangent"], atol=1e-6)
        np.testing.assert_allclose(twice.point["tangent"], base.point["tangent"], atol=1e-6)


def _open_quad_sleeve_rings(sides: int = 6, rings: int = 4, *, id_offset: int = 0) -> kata.Geometry:
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False, dtype=np.float32)
    xs, zs = np.cos(angles), -np.sin(angles)
    ring_pts = [np.stack([xs, np.full(sides, float(r), dtype=np.float32), zs], axis=1) for r in range(rings)]
    positions = np.vstack(ring_pts)
    quads = [
        [r * sides + k, r * sides + (k + 1) % sides, (r + 1) * sides + (k + 1) % sides, (r + 1) * sides + k]
        for r in range(rings - 1)
        for k in range(sides)
    ]
    n_pts = len(positions)
    n_faces = len(quads)
    base_pt_ids = np.array([id_offset + i for i in range(n_pts)], dtype=np.uint64)
    base_face_ids = np.array([id_offset + 1000 + i for i in range(n_faces)], dtype=np.uint64)
    return kata.Geometry.polygons(positions, quads, 4, point_ids=base_pt_ids, face_ids=base_face_ids)


def _closed_quad_tube(sides: int = 6, rings: int = 4, *, id_offset: int = 0) -> kata.Geometry:
    open_tube = _open_quad_sleeve_rings(sides=sides, rings=rings, id_offset=id_offset)
    closed, _ = mesh.cap_holes(open_tube)
    assert isinstance(closed, kata.Geometry)
    n_all_pts = len(closed.point["position"])
    n_all_corners = len(closed.corner["point"])
    return closed.replace(
        point={
            "rest": closed.point["position"] * np.float32(0.5),
            "morph/swell": np.stack(
                [
                    np.arange(n_all_pts, dtype=np.float32),
                    np.zeros(n_all_pts, dtype=np.float32),
                    np.ones(n_all_pts, dtype=np.float32),
                ],
                axis=1,
            ),
            "skin_joint": np.tile([[0, 1]], (n_all_pts, 1)).astype(np.uint16),
            "skin_weight": np.tile([[0.3, 0.7]], (n_all_pts, 1)).astype(np.float32),
        },
        corner={
            "uv": np.stack(
                [
                    np.linspace(0.0, 1.0, n_all_corners, dtype=np.float32),
                    np.linspace(1.0, 0.0, n_all_corners, dtype=np.float32),
                ],
                axis=1,
            ),
            "normal": np.tile([[0.0, 1.0, 0.0]], (n_all_corners, 1)).astype(np.float32),
        },
        edge={
            "point": np.array([[0, sides], [sides, 2 * sides], [2 * sides, 3 * sides]], dtype=np.uint32),
            "crease": np.array([1.0, 2.0, 3.0], dtype=np.float32),
            "seam": np.array([True, False, True], dtype=bool),
        },
        whole={"joints": ["pelvis", "spine"], "materials": ["material/body"]},
    )


def _quad_torus(major: int = 4, minor: int = 4) -> kata.Geometry:
    positions = []
    for i in range(major):
        phi = 2.0 * np.pi * i / major
        for j in range(minor):
            theta = 2.0 * np.pi * j / minor
            r = 2.0 + 0.5 * np.cos(theta)
            positions.append([r * np.cos(phi), 0.5 * np.sin(theta), r * np.sin(phi)])
    quads = [
        [
            i * minor + j,
            ((i + 1) % major) * minor + j,
            ((i + 1) % major) * minor + (j + 1) % minor,
            i * minor + (j + 1) % minor,
        ]
        for i in range(major)
        for j in range(minor)
    ]
    return kata.Geometry.polygons(np.array(positions, dtype=np.float32), quads, 4)


def test_extract_faces_by_uint64_ids_and_region_preserves_attributes() -> None:
    big_face_ids = np.array([8251123092407151018, 17224402621524736311, 4344012266905410560], dtype=np.uint64)
    big_point_ids = np.array(
        [
            9223372036854775809,
            9223372036854775810,
            9223372036854775811,
            9223372036854775812,
            9223372036854775813,
            9223372036854775814,
            9223372036854775815,
            9223372036854775816,
        ],
        dtype=np.uint64,
    )
    # Mixed polygon mesh: triangle [0,1,2], quad [1,3,4,2], pentagon [3,5,6,7,4].
    positions = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [2, 0, 0],
            [2, 1, 0],
            [3, 0, 0],
            [3.5, 0.5, 0],
            [3, 1, 0],
        ],
        dtype=np.float32,
    )
    g = kata.Geometry.polygons(
        positions,
        [0, 1, 2, 1, 3, 4, 2, 3, 5, 6, 7, 4],
        [3, 4, 5],
        point_ids=big_point_ids,
        face_ids=big_face_ids,
    ).replace(
        point={
            "morph/a": np.arange(24, dtype=np.float32).reshape(8, 3),
            "skin_joint": np.tile([[0, 1]], (8, 1)).astype(np.uint16),
            "skin_weight": np.tile([[0.4, 0.6]], (8, 1)).astype(np.float32),
        },
        corner={
            "uv": np.arange(24, dtype=np.float32).reshape(12, 2),
            "normal": np.tile([[0.0, 0.0, 1.0]], (12, 1)).astype(np.float32),
        },
        face={
            "region/front": np.array([True, True, False], dtype=bool),
            "region/empty": np.array([False, False, False], dtype=bool),
            "material": np.array([0, 1, 0], dtype=np.uint16),
        },
        edge={
            "point": np.array([[0, 1], [3, 4], [5, 6]], dtype=np.uint32),
            "crease": np.array([1.0, 2.5, 4.0], dtype=np.float32),
        },
        whole={
            "joints": ["root", "tip"],
            "materials": ["material/a", "material/b"],
            "landmarks": {
                "keep_lm": {"face": int(big_face_ids[1]), "triangle": 0, "barycentric": [0.2, 0.3, 0.5]},
                "drop_lm": {"face": int(big_face_ids[0]), "triangle": 0, "barycentric": [0.3, 0.3, 0.4]},
            },
        },
    )

    sub, rep = mesh.extract_faces(g, faces=[int(big_face_ids[1]), int(big_face_ids[2])])
    assert rep == {
        "warnings": [],
        "points": [8, 7],
        "faces": [3, 2],
        "removed_faces": 1,
        "boundary_edges": 7,
    }
    assert sub.face["id"].tolist() == [int(big_face_ids[1]), int(big_face_ids[2])]
    assert sub.face["size"].tolist() == [4, 5]
    assert sub.point["id"].tolist() == big_point_ids[1:].tolist()
    np.testing.assert_array_equal(sub.point["morph/a"], g.point["morph/a"][1:])
    np.testing.assert_array_equal(sub.point["skin_weight"], g.point["skin_weight"][1:])
    np.testing.assert_array_equal(sub.corner["uv"], g.corner["uv"][3:])
    np.testing.assert_array_equal(sub.corner["normal"], g.corner["normal"][3:])
    assert sub.face["material"].tolist() == [1, 0]
    # Edge [0, 1] dropped because point 0 was discarded; edges [3, 4] and [5, 6] remapped by -1.
    assert sub.edge["point"].tolist() == [[2, 3], [4, 5]]
    np.testing.assert_array_equal(sub.edge["crease"], np.array([2.5, 4.0], dtype=np.float32))
    assert sub.whole["joints"] == ("root", "tip")
    assert sub.whole["materials"] == ("material/a", "material/b")
    assert set(sub.whole["landmarks"]) == {"keep_lm"}

    by_reg, reg_rep = mesh.extract_faces(g, region="front")
    assert reg_rep == {
        "warnings": [],
        "points": [8, 5],
        "faces": [3, 2],
        "removed_faces": 1,
        "boundary_edges": 5,
    }
    assert by_reg.face["id"].tolist() == [int(big_face_ids[0]), int(big_face_ids[1])]
    assert by_reg.face["size"].tolist() == [3, 4]
    assert by_reg.edge["point"].tolist() == [[0, 1], [3, 4]]

    with pytest.raises(ValueError, match="no region 'missing'"):
        mesh.extract_faces(g, region="missing")
    with pytest.raises(ValueError, match="selects no faces"):
        mesh.extract_faces(g, region="empty")
    with pytest.raises(ValueError, match="unknown face IDs"):
        mesh.extract_faces(g, faces=[int(big_face_ids[1]) + 1])


def test_extract_faces_drops_dangling_edges_and_removed_landmarks() -> None:
    # Three triangles on 4 vertices: keeping faces [10, 20] keeps ALL 4 vertices, but edge (0, 3)
    # belonged only to discarded face 30 and must be dropped from out.edge.
    tri_mesh = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 1, 2], [1, 3, 2], [0, 2, 3]],
        3,
        face_ids=[10, 20, 30],
    ).replace(
        edge={
            "point": np.array([[0, 1], [0, 3], [1, 3]], dtype=np.uint32),
            "crease": np.array([1.0, 9.0, 2.0], dtype=np.float32),
        },
        whole={"landmarks": {"only_on_removed": {"face": 30, "triangle": 0, "barycentric": [0.2, 0.3, 0.5]}}},
    )
    sub, rep = mesh.extract_faces(tri_mesh, faces=[10, 20])
    assert rep == {
        "warnings": [],
        "points": [4, 4],
        "faces": [3, 2],
        "removed_faces": 1,
        "boundary_edges": 4,
    }
    assert sub.edge["point"].tolist() == [[0, 1], [1, 3]]
    np.testing.assert_array_equal(sub.edge["crease"], np.array([1.0, 2.0], dtype=np.float32))
    assert "landmarks" not in sub.whole

    # Seam extraction drops a chord edge (s0, s2) whose endpoints both survive on the seam but is not a face edge.
    tube = _closed_quad_tube(sides=6, rings=4)
    with_chord = tube.replace(
        edge={
            "point": np.array([[6, 8], [6, 12]], dtype=np.uint32),
            "crease": np.array([5.0, 2.0], dtype=np.float32),
            "seam": np.array([True, False], dtype=bool),
        }
    )
    seam_ring = with_chord.point["id"][6:12]
    upper, _ = mesh.extract_faces(with_chord, seam=seam_ring, keep_point=int(with_chord.point["id"][18]))
    assert len(upper.edge["point"]) == 1
    np.testing.assert_array_equal(upper.edge["crease"], np.array([2.0], dtype=np.float32))


def test_extract_faces_open_seam_between_rim_points() -> None:
    grid = quad_grid(3, id_start=0)
    left, report = mesh.extract_faces(grid, seam=[1, 4, 7], keep_point=0)
    assert left.point["id"].tolist() == [0, 1, 3, 4, 6, 7]
    assert left.face["id"].tolist() == [100, 102]
    assert report["boundary_edges"] == 6

    named, _ = mesh.tag_region(grid, "cut", line=[7, 4, 1])
    right, _ = mesh.extract_faces(named, seam="cut", keep_point=8)
    assert right.face["id"].tolist() == [101, 103]
    assert right.edge["region/cut"].sum() == 2


def test_extract_faces_open_seam_needs_two_rim_ends_and_two_sides() -> None:
    with pytest.raises(ValueError, match=r"open seam.*rim.*9"):
        mesh.extract_faces(quad_grid(4, id_start=0), seam=[1, 5, 9], keep_point=0)
    sleeve = _open_quad_sleeve_rings(sides=4, rings=3)
    with pytest.raises(ValueError, match="does not partition"):
        mesh.extract_faces(sleeve, seam=[0, 4, 8], keep_point=1)


def test_extract_faces_does_not_close_a_named_open_line_across_a_missing_segment() -> None:
    sleeve = _open_quad_sleeve_rings(sides=4, rings=3)
    named, _ = mesh.tag_region(sleeve, "arc", line=[4, 5, 6, 7])
    with pytest.raises(ValueError, match="open seam"):
        mesh.extract_faces(named, seam={"union": ["arc"]}, keep_point=0)


def test_extract_faces_single_cut_edge() -> None:
    strip, ids, faces = _two_quad_strip_uint64()
    left, _ = mesh.extract_faces(strip, seam=ids[1:3], keep_point=ids[0])
    np.testing.assert_array_equal(left.face["id"], faces[:1])


def test_extract_faces_by_seam_and_recipe_replay(tmp_path: Path) -> None:
    sides = 6
    id_base = (1 << 63) + 500
    tube = _closed_quad_tube(sides=sides, rings=4, id_offset=id_base)
    seam_ring = tube.point["id"][sides : 2 * sides]
    top_keep = int(tube.point["id"][3 * sides])
    bot_keep = int(tube.point["id"][0])

    upper, upper_rep = mesh.extract_faces(tube, seam=seam_ring, keep_point=top_keep)
    lower, lower_rep = mesh.extract_faces(tube, seam=seam_ring, keep_point=bot_keep)

    # Upper keeps 2 rings of quads (12) + 6 top cap tris = 18 faces; lower keeps 1 ring (6) + 6 bottom cap tris = 12.
    assert upper_rep == {
        "warnings": [],
        "points": [26, 19],
        "faces": [30, 18],
        "removed_faces": 12,
        "boundary_edges": sides,
    }
    assert lower_rep == {
        "warnings": [],
        "points": [26, 13],
        "faces": [30, 12],
        "removed_faces": 18,
        "boundary_edges": sides,
    }
    assert int((upper.face["size"] == 4).sum()) == 12
    assert int((upper.face["size"] == 3).sum()) == 6
    assert set(upper.face["id"].tolist()) | set(lower.face["id"].tolist()) == set(tube.face["id"].tolist())
    assert set(upper.face["id"].tolist()).isdisjoint(set(lower.face["id"].tolist()))
    assert upper.whole["joints"] == ("pelvis", "spine")
    assert upper.whole["materials"] == ("material/body",)
    assert len(upper.edge["point"]) == 2
    np.testing.assert_array_equal(upper.edge["crease"], np.array([2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(upper.edge["seam"], np.array([False, True], dtype=bool))

    orig_row = {int(pid): row for row, pid in enumerate(tube.point["id"])}
    for row, pid in enumerate(upper.point["id"]):
        src = orig_row[int(pid)]
        np.testing.assert_array_equal(upper.point["position"][row], tube.point["position"][src])
        np.testing.assert_array_equal(upper.point["morph/swell"][row], tube.point["morph/swell"][src])
        np.testing.assert_array_equal(upper.point["skin_weight"][row], tube.point["skin_weight"][src])

    # Open 3-ring sleeve cut along interior seam ring keeps top 2 rings with 2 open boundary loops (12 edges).
    open_sleeve = _open_quad_sleeve_rings(sides=6, rings=4, id_offset=100)
    open_top, open_rep = mesh.extract_faces(
        open_sleeve,
        seam=open_sleeve.point["id"][6:12],
        keep_point=int(open_sleeve.point["id"][18]),
    )
    assert open_rep == {
        "warnings": [],
        "points": [24, 18],
        "faces": [18, 12],
        "removed_faces": 6,
        "boundary_edges": 12,
    }
    assert len(open_top.face["size"]) == 12

    # Recipe cold replay.
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("part/tube", tube, kind="geometry", source="test", author="test", license="MIT")
    c = (
        kata.Character(lib)
        .apply(kata.algorithms.source.load, "part/tube", id="load", value=asset)
        .apply(mesh.extract_faces, "part/tube", id="extract", seam=seam_ring.tolist(), keep_point=top_keep)
    )
    assert c.receipt.reports["extract"] == upper_rep
    kata.save(c, tmp_path / "saved")
    replayed = kata.open(tmp_path / "saved", lib)
    out_replayed = replayed["part/tube"]
    assert isinstance(out_replayed, kata.Geometry)
    np.testing.assert_array_equal(out_replayed.face["id"], upper.face["id"])
    np.testing.assert_array_equal(out_replayed.point["id"], upper.point["id"])
    np.testing.assert_array_equal(out_replayed.corner["point"], upper.corner["point"])


def test_extract_faces_validation_errors() -> None:
    tube = _closed_quad_tube(sides=6, rings=4)
    seam_ring = tube.point["id"][6:12]
    top_keep = int(tube.point["id"][18])

    # Mode exclusivity and seam/keep_point input validation.
    with pytest.raises(ValueError, match="exactly one"):
        mesh.extract_faces(tube)
    with pytest.raises(ValueError, match="exactly one"):
        mesh.extract_faces(tube, faces=[int(tube.face["id"][0])], region="cap")
    with pytest.raises(ValueError, match="together"):
        mesh.extract_faces(tube, seam=seam_ring)
    with pytest.raises(ValueError, match="together"):
        mesh.extract_faces(tube, keep_point=top_keep)
    with pytest.raises(ValueError, match="at least two"):
        mesh.extract_faces(tube, seam=seam_ring[:1], keep_point=top_keep)
    with pytest.raises(ValueError, match="open seam"):
        mesh.extract_faces(tube, seam=seam_ring[:2], keep_point=top_keep)
    with pytest.raises(ValueError, match="duplicate"):
        mesh.extract_faces(tube, seam=[int(seam_ring[0]), int(seam_ring[1]), int(seam_ring[0])], keep_point=top_keep)
    with pytest.raises(ValueError, match="lies on the seam"):
        mesh.extract_faces(tube, seam=seam_ring, keep_point=int(seam_ring[0]))
    with pytest.raises(ValueError, match="does not exist in mesh"):
        mesh.extract_faces(tube, seam=[int(seam_ring[0]), int(seam_ring[2]), int(seam_ring[4])], keep_point=top_keep)
    with pytest.raises(TypeError, match="keep_point"):
        mesh.extract_faces(tube, seam=seam_ring, keep_point=True)
    with pytest.raises(ValueError, match="keep_point"):
        mesh.extract_faces(tube, seam=seam_ring, keep_point=-1)

    # Isolated keep_point not referenced by any face.
    iso_pos = np.vstack([tube.point["position"], [[5.0, 5.0, 5.0]]]).astype(np.float32)
    iso_ids = np.concatenate([tube.point["id"], np.array([9999], dtype=np.uint64)])
    iso_tube = kata.Geometry.polygons(
        iso_pos,
        tube.corner["point"],
        tube.face["size"],
        point_ids=iso_ids,
        face_ids=tube.face["id"],
    )
    with pytest.raises(ValueError, match="does not belong to any face"):
        mesh.extract_faces(iso_tube, seam=seam_ring, keep_point=9999)

    # Non-manifold seam edge (edge (0, 1) shared by 3 faces) is rejected.
    non_manifold = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0], [0.5, 0, 1], [0.5, 0.5, -1]],
        [[0, 1, 2], [1, 0, 3], [0, 1, 4], [1, 2, 5], [2, 0, 5]],
        3,
    )
    with pytest.raises(ValueError, match="non-manifold"):
        mesh.extract_faces(non_manifold, seam=[0, 1, 2], keep_point=5)

    # Non-separating meridian loop on a torus and boundary loop on an open sleeve fail partition check.
    with pytest.raises(ValueError, match="does not partition"):
        mesh.extract_faces(_quad_torus(4, 4), seam=[0, 1, 2, 3], keep_point=8)
    with pytest.raises(ValueError, match="does not partition"):
        mesh.extract_faces(_quad_sleeve(4, 0.0, 1.0, id_base=10), seam=[10, 11, 12, 13], keep_point=14)

    # Disconnected multi-component mesh with keep_point on a different component from seam.
    two_tets = kata.Geometry.polygons(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [5, 0, 0],
            [6, 0, 0],
            [5, 1, 0],
            [5, 0, 1],
        ],
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
            [4, 6, 5],
            [4, 5, 7],
            [5, 6, 7],
            [6, 4, 7],
        ],
        3,
    )
    with pytest.raises(ValueError, match="does not partition"):
        mesh.extract_faces(two_tets, seam=[0, 1, 2], keep_point=7)


def _two_quad_strip_uint64() -> tuple[kata.Geometry, np.ndarray, np.ndarray]:
    id_base = (1 << 63) + 777
    pids = np.arange(id_base, id_base + 6, dtype=np.uint64)
    fids = np.array([id_base + 100, id_base + 101], dtype=np.uint64)
    g = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]],
        [[0, 1, 2, 3], [1, 4, 5, 2]],
        4,
        point_ids=pids,
        face_ids=fids,
    ).replace(
        point={"morph/swell": np.ones((6, 3), dtype=np.float32)},
        corner={"uv": np.zeros((8, 2), dtype=np.float32)},
        face={"region/existing": np.array([False, True])},
        whole={"tag_keep": "preserved"},
    )
    return g, pids, fids


def test_tag_region_by_faces_and_points_uint64() -> None:
    g, pids, fids = _two_quad_strip_uint64()

    by_face, rep_f = mesh.tag_region(g, "left", faces=[int(fids[0])])
    assert rep_f == {"warnings": [], "region": "left", "faces": 1}
    assert by_face.face["region/left"].tolist() == [True, False]
    assert by_face.face["region/existing"].tolist() == [False, True]
    np.testing.assert_array_equal(by_face.point["id"], pids)
    np.testing.assert_array_equal(by_face.face["id"], fids)
    np.testing.assert_array_equal(by_face.point["morph/swell"], g.point["morph/swell"])
    assert by_face.whole["tag_keep"] == "preserved"

    unioned, rep_u = mesh.tag_region(by_face, "left", faces=[int(fids[1])], replace=False)
    assert rep_u == {"warnings": [], "region": "left", "faces": 2}
    assert unioned.face["region/left"].tolist() == [True, True]
    replaced, rep_r = mesh.tag_region(unioned, "left", faces=[int(fids[1])], replace=True)
    assert rep_r == {"warnings": [], "region": "left", "faces": 1}
    assert replaced.face["region/left"].tolist() == [False, True]

    any_pt, rep_any = mesh.tag_region(g, "shared", points=[int(pids[1])])
    assert rep_any == {"warnings": [], "region": "shared", "faces": 2}
    assert any_pt.face["region/shared"].tolist() == [True, True]

    all_pt, rep_all = mesh.tag_region(g, "strict_left", points=pids[:4], all_points=True)
    assert rep_all == {"warnings": [], "region": "strict_left", "faces": 1}
    assert all_pt.face["region/strict_left"].tolist() == [True, False]

    cleared, rep_empty = mesh.tag_region(by_face, "left", faces=[])
    assert rep_empty == {"warnings": [], "region": "left", "faces": 0}
    assert cleared.face["region/left"].tolist() == [False, False]

    slashed, _ = mesh.tag_region(g, "sleeve/L", faces=[int(fids[0])])
    assert slashed.face["region/sleeve/L"].tolist() == [True, False]


def test_tag_region_validation_and_cold_replay(tmp_path: Path) -> None:
    g, pids, fids = _two_quad_strip_uint64()

    with pytest.raises(ValueError, match="non-empty"):
        mesh.tag_region(g, "", faces=[int(fids[0])])
    with pytest.raises(ValueError, match="non-empty"):
        mesh.tag_region(g, "   ", faces=[int(fids[0])])
    with pytest.raises(ValueError, match="whitespace"):
        mesh.tag_region(g, " left ", faces=[int(fids[0])])
    with pytest.raises(ValueError, match="whitespace"):
        mesh.tag_region(g, " region/left", faces=[int(fids[0])])
    with pytest.raises(ValueError, match="prefix"):
        mesh.tag_region(g, "region/left", faces=[int(fids[0])])
    with pytest.raises(TypeError, match="str"):
        mesh.tag_region(g, 123, faces=[int(fids[0])])
    with pytest.raises(ValueError, match="exactly one"):
        mesh.tag_region(g, "bad")
    with pytest.raises(ValueError, match="exactly one"):
        mesh.tag_region(g, "bad", faces=[int(fids[0])], points=[int(pids[0])])
    with pytest.raises(ValueError, match="all_points"):
        mesh.tag_region(g, "bad", faces=[int(fids[0])], all_points=True)
    with pytest.raises(ValueError, match="unknown face IDs"):
        mesh.tag_region(g, "bad", faces=[int(fids[1]) + 1])
    with pytest.raises(ValueError, match="unknown point IDs"):
        mesh.tag_region(g, "bad", points=[int(pids[5]) + 1])

    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("part/strip", g, kind="geometry", source="test", author="test", license="MIT")
    ch = (
        kata.Character(lib)
        .apply(kata.algorithms.source.load, "part/strip", id="load", value=asset)
        .apply(mesh.tag_region, "part/strip", id="tag_f", name="torso", faces=[int(fids[0])])
    )
    assert ch.receipt.reports["tag_f"] == {"warnings": [], "region": "torso", "faces": 1}
    ch = ch.apply(mesh.tag_region, "part/strip", id="tag_p", name="belt", points=[int(pids[1]), int(pids[2])])
    assert ch.receipt.reports["tag_p"] == {"warnings": [], "region": "belt", "faces": 2}
    saved = tmp_path / "saved_tag"
    kata.save(ch, saved)
    shutil.rmtree(saved / "cache")
    replayed = kata.open(saved, lib)
    out = replayed["part/strip"]
    assert isinstance(out, kata.Geometry)
    assert out.face["region/torso"].tolist() == [True, False]
    assert out.face["region/belt"].tolist() == [True, True]


def test_intersecting_pairs_matches_single_pair_across_disjoint_touching_crossing_and_self() -> None:
    cross_a = kata.Geometry.polygons([[0, 0, 0], [2, 0, -1], [2, 0, 1]], [0, 1, 2])
    cross_b = kata.Geometry.polygons([[0, 0, 0], [1, -1, 0], [1, 1, 0]], [0, 1, 2])
    far_c = kata.Geometry.polygons([[10, 10, 10], [11, 10, 10], [10, 11, 10]], [0, 1, 2])
    shallow_self = kata.Geometry.polygons(
        [[-1, 0, -1], [1, 0, -1], [0, 0, 1], [-0.5, -0.001, -0.2], [0.5, 0.001, -0.2], [0, 0.001, 0.3]],
        [0, 1, 2, 3, 4, 5],
    )
    # Shallow cross between two separate meshes at x=4..6.
    touch_d = kata.Geometry.polygons([[4, 0, -1], [6, 0, -1], [5, 0, 1]], [0, 1, 2])
    touch_e = kata.Geometry.polygons([[4.5, -0.001, -0.2], [5.5, 0.001, -0.2], [5.0, 0.001, 0.3]], [0, 1, 2])
    empty_f = kata.Geometry.polygons(np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), 3)

    geoms = {
        "a": cross_a,
        "b": cross_b,
        "c": far_c,
        "d": touch_d,
        "e": touch_e,
        "f": empty_f,
        "s": shallow_self,
    }
    touch = 0.002

    # Default pairs=None checks all 7*6/2 = 21 unique unordered pairs in sorted order (no self-check).
    res = mesh.intersecting_pairs(geoms, touch=touch)
    assert res["checked"] == 21
    sorted_keys = sorted(geoms)
    expected_pairs = {}
    for i, ka in enumerate(sorted_keys):
        for kb in sorted_keys[i + 1 :]:
            single = mesh.intersecting_faces(geoms[ka], geoms[kb], touch=touch)
            if len(single["crossing"]) or len(single["touching"]):
                expected_pairs[(ka, kb)] = single
    assert list(res["pairs"]) == list(expected_pairs)
    for pair_key, single in expected_pairs.items():
        np.testing.assert_array_equal(res["pairs"][pair_key]["crossing"], single["crossing"])
        np.testing.assert_array_equal(res["pairs"][pair_key]["touching"], single["touching"])
    assert res["pairs"][("a", "b")]["crossing"].tolist() == [[0, 0]]
    assert res["pairs"][("d", "e")]["touching"].tolist() == [[0, 0]]
    assert res["pairs"][("d", "e")]["crossing"].tolist() == []
    assert res["crossing"] == sum(len(h["crossing"]) for h in res["pairs"].values())
    assert res["touching"] == sum(len(h["touching"]) for h in res["pairs"].values())

    # self_check=True includes (s, s) and matches single-mesh intersecting_faces(s).
    res_self = mesh.intersecting_pairs(geoms, self_check=True, touch=touch)
    assert res_self["checked"] == 21 + 7
    assert ("s", "s") in res_self["pairs"]
    single_s = mesh.intersecting_faces(shallow_self, touch=touch)
    np.testing.assert_array_equal(res_self["pairs"][("s", "s")]["crossing"], single_s["crossing"])
    np.testing.assert_array_equal(res_self["pairs"][("s", "s")]["touching"], single_s["touching"])

    # Explicit pairs including self-pair (s, s), disjoint pair (a, c), and duplicate pair deduplication.
    res_explicit = mesh.intersecting_pairs(
        geoms,
        pairs=[("b", "a"), ("a", "c"), ("s", "s"), ("b", "a")],
        touch=touch,
    )
    assert res_explicit["checked"] == 3
    assert list(res_explicit["pairs"]) == [("b", "a"), ("s", "s")]
    single_rev = mesh.intersecting_faces(cross_b, cross_a, touch=touch)
    np.testing.assert_array_equal(res_explicit["pairs"][("b", "a")]["crossing"], single_rev["crossing"])
    np.testing.assert_array_equal(res_explicit["pairs"][("b", "a")]["touching"], single_rev["touching"])

    # Empty input returns zero hits cleanly.
    assert mesh.intersecting_pairs({}) == {"pairs": {}, "checked": 0, "crossing": 0, "touching": 0}

    # Validation errors.
    with pytest.raises(ValueError, match="unknown geometry 'missing'"):
        mesh.intersecting_pairs(geoms, pairs=[("a", "missing")])
    with pytest.raises(TypeError, match="Geometry"):
        mesh.intersecting_pairs({"a": "not_a_geometry"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="out of range"):
        native.intersecting_pairs([(cross_a.point["position"], packing.triangles(cross_a))], [(0, 2)])


def test_intersecting_pairs_rejects_malformed_pair_entries() -> None:
    tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    geoms = {"a": tri, "b": tri}
    bad_pairs: tuple[Any, ...] = ("ab", b"ab", ("a",), ("a", "b", "a"))
    for bad_pair in bad_pairs:
        with pytest.raises(ValueError, match="2-tuple"):
            mesh.intersecting_pairs(geoms, pairs=[bad_pair])


def _symmetric_quad_patch(
    *,
    axis: str = "x",
    center: float = 0.0,
    id_base: int = 10,
) -> kata.Geometry:
    pts_x = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 1.0, 0.25],
            [0.0, 1.0, 0.25],
            [1.0, 1.0, 0.25],
        ],
        dtype=np.float32,
    )
    if axis == "y":
        pts = pts_x[:, [1, 0, 2]].copy()
    elif axis == "z":
        pts = pts_x[:, [2, 1, 0]].copy()
    else:
        pts = pts_x.copy()
    col = {"x": 0, "y": 1, "z": 2}[axis]
    pts[:, col] += np.float32(center)
    pids = np.array([id_base + i for i in range(len(pts))], dtype=np.uint64)
    return kata.Geometry.polygons(pts, [[0, 1, 4, 3], [1, 2, 5, 4]], 4, point_ids=pids)


def test_symmetry_map_quad_mesh_axes_center_and_uint64_ids() -> None:
    high_base = (1 << 63) + 100
    g = _symmetric_quad_patch(axis="x", center=0.0, id_base=high_base)
    sym = mesh.symmetry_map(g)
    assert sym["axis"] == "x"
    assert sym["center"] == 0.0
    assert sym["tolerance_m"] == 1e-4
    assert sym["pairs"].dtype == np.uint64
    assert sym["midline"].dtype == np.uint64
    assert sym["unmatched"].dtype == np.uint64
    assert sym["pairs"].tolist() == [[high_base + 2, high_base + 0], [high_base + 5, high_base + 3]]
    assert sym["midline"].tolist() == [high_base + 1, high_base + 4]
    assert sym["unmatched"].tolist() == []
    assert sym["max_error_m"] == 0.0
    assert sym["coverage"] == 1.0

    # Non-zero center and alternate axes ('y' and 'z').
    planes: tuple[tuple[Literal["x", "y", "z"], float], ...] = (("x", 0.5), ("y", -0.25), ("z", 1.25))
    for axis, center in planes:
        shifted = _symmetric_quad_patch(axis=axis, center=center, id_base=high_base)
        s = mesh.symmetry_map(shifted, axis=axis, center=center)
        assert s["axis"] == axis
        assert s["center"] == center
        assert s["pairs"].tolist() == [[high_base + 2, high_base + 0], [high_base + 5, high_base + 3]]
        assert s["midline"].tolist() == [high_base + 1, high_base + 4]
        assert s["unmatched"].tolist() == []
        assert s["max_error_m"] == pytest.approx(0.0, abs=1e-6)
        assert s["coverage"] == 1.0


def test_symmetry_map_unmatched_mutual_bijection_and_topological_tiebreak() -> None:
    # Extra asymmetric vertex lands in unmatched; coverage reflects matched + midline fraction.
    pts = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.4, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    g = kata.Geometry.polygons(pts, [0, 1, 2], 3, point_ids=[10, 20, 30, 40])
    sym = mesh.symmetry_map(g)
    assert sym["pairs"].tolist() == [[30, 10]]
    assert sym["midline"].tolist() == [20]
    assert sym["unmatched"].tolist() == [40]
    assert sym["coverage"] == pytest.approx(0.75)

    # Strict 1-to-1 mutual nearest neighbor: two positive candidates contending for one negative point.
    contend = kata.Geometry(
        point={
            "id": np.array([100, 200, 300], dtype=np.uint64),
            "position": np.array(
                [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2e-5, 0.0]],
                dtype=np.float32,
            ),
        }
    )
    c_sym = mesh.symmetry_map(contend, tolerance_m=1e-4)
    assert c_sym["pairs"].tolist() == [[200, 100]]
    assert c_sym["midline"].tolist() == []
    assert c_sym["unmatched"].tolist() == [300]
    assert c_sym["max_error_m"] == 0.0

    # Exact-position tie with coincident vertices resolved by polygon-edge topological consistency.
    # Positive coincident points 10 and 20 sit at (+1, 0, 0); negative 30 and 40 sit at (-1, 0, 0).
    # Edges connect 10->50 (+2, 1, 0) with 40->60 (-2, 1, 0), and 20->70 (+2, -1, 0) with 30->80 (-2, -1, 0).
    # Topological consistency must pair (10, 40) and (20, 30) rather than ID order (10, 30) and (20, 40).
    tie_pts = np.array(
        [
            [1.0, 0.0, 0.0],  # 0: id 10
            [1.0, 0.0, 0.0],  # 1: id 20
            [-1.0, 0.0, 0.0],  # 2: id 30
            [-1.0, 0.0, 0.0],  # 3: id 40
            [2.0, 1.0, 0.0],  # 4: id 50
            [-2.0, 1.0, 0.0],  # 5: id 60
            [2.0, -1.0, 0.0],  # 6: id 70
            [-2.0, -1.0, 0.0],  # 7: id 80
            [0.0, 2.0, 0.0],  # 8: id 90 (midline)
            [0.0, -2.0, 0.0],  # 9: id 91 (midline)
        ],
        dtype=np.float32,
    )
    tie_geom = kata.Geometry.polygons(
        tie_pts,
        [[0, 4, 8], [3, 8, 5], [1, 9, 6], [2, 7, 9]],
        3,
        point_ids=[10, 20, 30, 40, 50, 60, 70, 80, 90, 91],
    )
    tie_sym = mesh.symmetry_map(tie_geom)
    pair_map = {int(p): int(n) for p, n in tie_sym["pairs"].tolist()}
    assert pair_map[10] == 40
    assert pair_map[20] == 30
    assert pair_map[50] == 60
    assert pair_map[70] == 80
    assert tie_sym["midline"].tolist() == [90, 91]
    assert tie_sym["unmatched"].tolist() == []

    # Close mirror pair within tolerance_m stays paired (not midline), while a lone drifted vertex is midline.
    near_mid = kata.Geometry(
        point={
            "id": np.array([1, 2, 3], dtype=np.uint64),
            "position": np.array(
                [[5e-5, 0.0, 0.0], [-5e-5, 0.0, 0.0], [4e-5, 1.0, 0.0]],
                dtype=np.float32,
            ),
        }
    )
    nm_sym = mesh.symmetry_map(near_mid, tolerance_m=1e-4)
    assert nm_sym["pairs"].tolist() == [[1, 2]]
    assert nm_sym["midline"].tolist() == [3]
    assert nm_sym["unmatched"].tolist() == []


def test_symmetry_map_coincident_chains_shared_midline_and_strict_mutual() -> None:
    # Multi-hop coincident chains + sub-tolerance jitter + near-midline touching vertices disambiguate via topology.
    # Two rows of coincident upper/lower vertices: outer row at |x|=1 (1 hop from anchors), inner row at |x|=2 (2 hops),
    # and touching midline vertices at x=+/-1e-7. Negative IDs are reversed so ID order would pair upper with lower.
    chain_pts = np.array(
        [
            [3.0, 1.0, 0.0],  # 0: u_anchor_L (id 10)
            [-3.0, 1.0, 0.0],  # 1: u_anchor_R (id 11)
            [3.0, -1.0, 0.0],  # 2: l_anchor_L (id 12)
            [-3.0, -1.0, 0.0],  # 3: l_anchor_R (id 13)
            [2.0, 0.0, 0.0],  # 4: u_hop1_L (id 20)
            [2.0, 0.0, 1e-6],  # 5: l_hop1_L (id 21, slight jitter)
            [-2.0, 0.0, 0.0],  # 6: l_hop1_R (id 22, reversed order!)
            [-2.0, 0.0, 0.0],  # 7: u_hop1_R (id 23)
            [1.0, 0.0, 0.0],  # 8: u_hop2_L (id 30)
            [1.0, 0.0, 0.0],  # 9: l_hop2_L (id 31)
            [-1.0, 0.0, 0.0],  # 10: l_hop2_R (id 32, reversed order!)
            [-1.0, 0.0, 0.0],  # 11: u_hop2_R (id 33)
            [1e-7, 0.0, 0.0],  # 12: u_mid (id 40)
            [-1e-7, 0.0, 0.0],  # 13: l_mid (id 41)
            [0.0, 1.0, 0.0],  # 14: u_top_mid (id 50)
            [0.0, -1.0, 0.0],  # 15: l_bot_mid (id 51)
        ],
        dtype=np.float32,
    )
    chain_faces = [
        [0, 4, 8, 14],
        [14, 11, 7, 1],
        [14, 8, 12],
        [14, 12, 11],
        [2, 15, 9, 5],
        [15, 3, 6, 10],
        [15, 13, 9],
        [15, 10, 13],
    ]
    chain_geom = kata.Geometry.polygons(
        chain_pts,
        [v for face in chain_faces for v in face],
        [4, 4, 3, 3, 4, 4, 3, 3],
        point_ids=[10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 50, 51],
    )
    chain_sym = mesh.symmetry_map(chain_geom, tolerance_m=1e-4)
    chain_map = {int(p): int(n) for p, n in chain_sym["pairs"].tolist()}
    assert chain_map == {10: 11, 12: 13, 20: 23, 21: 22, 30: 33, 31: 32}
    assert chain_sym["midline"].tolist() == [40, 41, 50, 51]
    assert chain_sym["unmatched"].tolist() == []

    # Strict mutual-nearest contract: non-mutual candidate within tolerance_m stays unmatched without topo proof.
    asym4 = kata.Geometry(
        point={
            "id": np.array([1, 2, 3, 4], dtype=np.uint64),
            "position": np.array(
                [[1.0, 0.0, 0.0], [1.0, 0.009, 0.0], [-1.0, 0.0, 0.0], [-1.0, 0.004, 0.0]],
                dtype=np.float32,
            ),
        }
    )
    a4_sym = mesh.symmetry_map(asym4, tolerance_m=0.01)
    assert a4_sym["pairs"].tolist() == [[1, 3]]
    assert a4_sym["unmatched"].tolist() == [2, 4]

    # Coincident near-midline vertices sharing a common midline anchor (and no direct outer anchors) must defer until
    # their coincident rims resolve, then stay midline.
    shared_mid_pts = np.array(
        [
            [1e-7, 0.0, 0.0],  # 0: u_mid (id 10), neighbors={2, 3, 6}
            [-1e-7, 0.0, 0.0],  # 1: l_mid (id 11), neighbors={2, 4, 5}
            [0.0, 0.0, -0.01],  # 2: shared midline anchor (id 12)
            [0.01, 0.0, 0.0],  # 3: u_rim_L (id 20)
            [0.01, 0.0, 0.0],  # 4: l_rim_L (id 21)
            [-0.01, 0.0, 0.0],  # 5: l_rim_R (id 22, reversed)
            [-0.01, 0.0, 0.0],  # 6: u_rim_R (id 23)
            [0.01, 0.01, 0.0],  # 7: u_skin_L (id 30)
            [-0.01, 0.01, 0.0],  # 8: u_skin_R (id 31)
            [0.01, -0.01, 0.0],  # 9: l_skin_L (id 32)
            [-0.01, -0.01, 0.0],  # 10: l_skin_R (id 33)
            [0.02, 0.01, 0.0],  # 11: u_cheek_L (id 34)
            [-0.02, 0.01, 0.0],  # 12: u_cheek_R (id 35)
            [0.02, -0.01, 0.0],  # 13: l_cheek_L (id 36)
            [-0.02, -0.01, 0.0],  # 14: l_cheek_R (id 37)
        ],
        dtype=np.float32,
    )
    shared_mid_faces = [
        [2, 0, 3],
        [2, 6, 0],
        [3, 7, 11],
        [6, 12, 8],
        [2, 4, 1],
        [2, 1, 5],
        [4, 13, 9],
        [5, 10, 14],
    ]
    shared_mid_geom = kata.Geometry.polygons(
        shared_mid_pts,
        shared_mid_faces,
        3,
        point_ids=[10, 11, 12, 20, 21, 22, 23, 30, 31, 32, 33, 34, 35, 36, 37],
    )
    sm_sym = mesh.symmetry_map(shared_mid_geom, tolerance_m=1e-4)
    assert {int(p): int(n) for p, n in sm_sym["pairs"].tolist()} == {
        20: 23,
        21: 22,
        30: 31,
        32: 33,
        34: 35,
        36: 37,
    }
    assert sm_sym["midline"].tolist() == [10, 11, 12]
    assert sm_sym["unmatched"].tolist() == []

    # Flipped-ULP coincident vertices swapped by float32 rounding still disambiguate via topology.
    flip_pts = shared_mid_pts.copy()
    flip_pts[0, 0] = 0.0
    flip_pts[1, 0] = 0.0
    flip_pts[4, 2] = 1e-7
    flip_pts[6, 2] = 1e-7
    flip_sym = mesh.symmetry_map(shared_mid_geom.replace(point={"position": flip_pts}), tolerance_m=1e-4)
    assert {int(p): int(n) for p, n in flip_sym["pairs"].tolist()} == {
        20: 23,
        21: 22,
        30: 31,
        32: 33,
        34: 35,
        36: 37,
    }
    assert flip_sym["midline"].tolist() == [10, 11, 12]
    assert flip_sym["unmatched"].tolist() == []

    # Drifted midline vertex next to an isolated asymmetric outlier releases to midline; outlier stays unmatched.
    drift_pts = np.array(
        [
            [5e-5, 0.0, 0.0],  # 0: drifted midline (id 10)
            [-1.2e-4, 0.0, 0.0],  # 1: asymmetric outlier (id 11)
            [0.01, 0.0, 0.0],  # 2: wing L (id 20)
            [-0.01, 0.0, 0.0],  # 3: wing R (id 21)
            [0.0, 0.01, 0.0],  # 4: top mid (id 22)
        ],
        dtype=np.float32,
    )
    drift_geom = kata.Geometry.polygons(drift_pts, [[0, 2, 4], [0, 4, 3]], 3, point_ids=[10, 11, 20, 21, 22])
    drift_sym = mesh.symmetry_map(drift_geom, tolerance_m=1e-4)
    assert drift_sym["pairs"].tolist() == [[20, 21]]
    assert drift_sym["midline"].tolist() == [10, 22]
    assert drift_sym["unmatched"].tolist() == [11]

    # 2-hop crossed-ULP coincident chain with NO direct anchor on hop2 or midline (both sheets share midline anchor 60):
    # upper 10-20-30-40-33-23-11 (+50 on hop1, +60 shared), lower 12-21-31-41-32-22-13 (+51 on hop1, +60 shared).
    # Test both 1e-7 m float32 ULP swap (coincide_eps) and 2e-4 m swap at tol=5e-4 (fixed-point conflict demotion).
    for offset_m, tol_m in ((1e-7, 1e-4), (2e-4, 5e-4)):
        x_pts = np.array(
            [
                [3.0, 1.0, 0.0],  # 0: u_anchor_L (id 10)
                [-3.0, 1.0, 0.0],  # 1: u_anchor_R (id 11)
                [3.0, -1.0, 0.0],  # 2: l_anchor_L (id 12)
                [-3.0, -1.0, 0.0],  # 3: l_anchor_R (id 13)
                [2.0, 0.0, 0.0],  # 4: u_hop1_L (id 20)
                [2.0, 0.0, offset_m],  # 5: l_hop1_L (id 21)
                [-2.0, 0.0, 0.0],  # 6: l_hop1_R (id 22, nearest to u_hop1_L!)
                [-2.0, 0.0, offset_m],  # 7: u_hop1_R (id 23, nearest to l_hop1_L!)
                [1.0, 0.0, 0.0],  # 8: u_hop2_L (id 30)
                [1.0, 0.0, offset_m],  # 9: l_hop2_L (id 31)
                [-1.0, 0.0, 0.0],  # 10: l_hop2_R (id 32, nearest to u_hop2_L!)
                [-1.0, 0.0, offset_m],  # 11: u_hop2_R (id 33, nearest to l_hop2_L!)
                [1e-7, 0.0, 0.0],  # 12: u_mid (id 40)
                [-1e-7, 0.0, 0.0],  # 13: l_mid (id 41)
                [0.0, 1.0, 0.0],  # 14: u_top_mid (id 50)
                [0.0, -1.0, 0.0],  # 15: l_bot_mid (id 51)
                [0.0, 0.0, -1.0],  # 16: shared inner midline anchor (id 60)
            ],
            dtype=np.float32,
        )
        x_faces = [
            [0, 4, 14],
            [14, 7, 1],
            [4, 8, 16],
            [8, 12, 16],
            [16, 12, 11],
            [16, 11, 7],
            [2, 15, 5],
            [15, 3, 6],
            [5, 16, 9],
            [9, 16, 13],
            [16, 10, 13],
            [16, 6, 10],
        ]
        x_geom = kata.Geometry.polygons(
            x_pts,
            x_faces,
            3,
            point_ids=[10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 50, 51, 60],
        )
        x_sym = mesh.symmetry_map(x_geom, tolerance_m=tol_m)
        assert {int(p): int(n) for p, n in x_sym["pairs"].tolist()} == {
            10: 11,
            12: 13,
            20: 23,
            21: 22,
            30: 33,
            31: 32,
        }
        assert x_sym["midline"].tolist() == [40, 41, 50, 51, 60]
        assert x_sym["unmatched"].tolist() == []


def test_symmetry_map_empty_and_invalid_arguments() -> None:
    empty = kata.Geometry.polygons(np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), 3)
    sym = mesh.symmetry_map(empty)
    assert sym["pairs"].shape == (0, 2)
    assert sym["pairs"].dtype == np.uint64
    assert sym["midline"].shape == (0,)
    assert sym["unmatched"].shape == (0,)
    assert sym["max_error_m"] == 0.0
    assert sym["coverage"] == 1.0

    # Distant unmatched outlier does not distort grid indexing for the overlapping symmetric pair.
    outlier = kata.Geometry(
        point={
            "id": np.array([10, 20, 30], dtype=np.uint64),
            "position": np.array(
                [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1e12, 1e12, 1e12]],
                dtype=np.float32,
            ),
        }
    )
    out_sym = mesh.symmetry_map(outlier, tolerance_m=1e-4)
    assert out_sym["pairs"].tolist() == [[20, 10]]
    assert out_sym["unmatched"].tolist() == [30]

    # Non-finite positions are rejected.
    nan_geom = kata.Geometry(
        point={
            "id": np.array([1, 2], dtype=np.uint64),
            "position": np.array([[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        }
    )
    with pytest.raises(ValueError, match="finite"):
        mesh.symmetry_map(nan_geom)

    g = _symmetric_quad_patch()
    with pytest.raises(ValueError, match="axis"):
        mesh.symmetry_map(g, axis="w")  # type: ignore[arg-type]
    for bad_center in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="center"):
            mesh.symmetry_map(g, center=bad_center)
    with pytest.raises(TypeError, match="center"):
        mesh.symmetry_map(g, center=True)
    for bad_tol in (0.0, -1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tolerance_m"):
            mesh.symmetry_map(g, tolerance_m=bad_tol)
    with pytest.raises(TypeError, match="tolerance_m"):
        mesh.symmetry_map(g, tolerance_m=True)


def test_mirror_flips_tangent_handedness_and_combine_zeroes_unused_skin_and_rejects_bool() -> None:
    tri = kata.Geometry.polygons(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        [0, 1, 2],
        3,
    ).replace(
        corner={
            "normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "tangent": np.tile([[1.0, 0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
        }
    )
    mirrored_keep = mesh.mirror(tri, axis="x", uv_mode="keep")[0]
    n_mir = mirrored_keep.corner["normal"]
    t_mir = mirrored_keep.corner["tangent"]
    np.testing.assert_allclose(n_mir, np.tile([[0.0, 0.0, 1.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(t_mir[:, :3], np.tile([[-1.0, 0.0, 0.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(t_mir[:, 3], -1.0, atol=1e-6)
    # Reflected bitangent of +Y across X=0 is still +Y, matching w * (N x T).
    bitangent = t_mir[:, 3:4] * np.cross(n_mir, t_mir[:, :3])
    np.testing.assert_allclose(bitangent, np.tile([[0.0, 1.0, 0.0]], (3, 1)), atol=1e-6)

    # Under default uv_mode="flip" (u' = 1 - u), T' = -M T = +X and w' = +1, keeping bitangent +Y.
    mirrored_flip = mesh.mirror(tri, axis="x", uv_mode="flip")[0]
    tf = mirrored_flip.corner["tangent"]
    np.testing.assert_allclose(tf[:, :3], np.tile([[1.0, 0.0, 0.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(tf[:, 3], 1.0, atol=1e-6)
    bitangent_flip = tf[:, 3:4] * np.cross(mirrored_flip.corner["normal"], tf[:, :3])
    np.testing.assert_allclose(bitangent_flip, np.tile([[0.0, 1.0, 0.0]], (3, 1)), atol=1e-6)

    # mesh.combine rejects bool weld_tolerance_m and zeroes zero-weight skin_joint slots on remap.
    a = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        point={"skin_joint": [[0, 0]] * 3, "skin_weight": [[1.0, 0.0]] * 3},
        whole={"joints": ("a_root",)},
    )
    b = kata.Geometry.polygons([[2, 0, 0], [3, 0, 0], [2, 1, 0]], [0, 1, 2]).replace(
        point={"skin_joint": [[0, 0]] * 3, "skin_weight": [[1.0, 0.0]] * 3},
        whole={"joints": ("b_root",)},
    )
    with pytest.raises(TypeError, match="weld_tolerance_m"):
        mesh.combine(a=a, b=b, weld_tolerance_m=True)
    combined, _ = mesh.combine(a=a, b=b)
    assert combined.whole["joints"] == ("a_root", "b_root")
    # Part b remaps b_root -> 1 on weighted slot 0, while zero-weight slot 1 MUST stay 0 (not 1!).
    np.testing.assert_array_equal(combined.point["skin_joint"][3:], [[1, 0]] * 3)


def _half_torso_quad_mesh(*, cap_bottom: bool, segs_theta: int = 8, segs_y: int = 4) -> kata.Geometry:
    """Right-half cylindrical torso (`x >= 0`) with open neck and optional closed bottom cap."""
    thetas = np.linspace(0.0, np.pi, segs_theta + 1, dtype=np.float32)
    ys = np.linspace(0.0, 0.4, segs_y + 1, dtype=np.float32)
    radius = np.float32(0.15)
    positions: list[list[float]] = []
    for j, y in enumerate(ys):
        # Mild waist pinch so the midline is curved (non-collinear) for Catmull-Clark crease sensitivity.
        r = float(radius * (1.0 - 0.15 * np.sin(np.pi * j / segs_y)))
        for th in thetas:
            x = float(r * np.sin(th))
            if abs(x) < 1e-6:
                x = 0.0
            positions.append([x, float(y), float(r * np.cos(th))])
    stride = segs_theta + 1
    faces: list[list[int]] = []
    uvs: list[list[float]] = []
    for j in range(segs_y):
        v0, v1 = 1 - j / segs_y, 1 - (j + 1) / segs_y
        for i in range(segs_theta):
            u0, u1 = 0.5 + 0.5 * (i / segs_theta), 0.5 + 0.5 * ((i + 1) / segs_theta)
            a, b, c, d = j * stride + i, j * stride + i + 1, (j + 1) * stride + i + 1, (j + 1) * stride + i
            faces.append([a, b, c, d])
            uvs.extend([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
    if cap_bottom:
        # Close bottom with quads fanning from a midline point at (0, 0, 0) to keep 1 open neck + 1 midline chain.
        mid_bottom = len(positions)
        positions.append([0.0, 0.0, 0.0])
        for i in range(0, segs_theta, 2):
            faces.append([mid_bottom, i + 2, i + 1, i])
            uvs.extend(
                [
                    [0.5, 0.0],
                    [0.5 + 0.5 * float(np.sin(thetas[i + 2])), -0.1 * float(np.cos(thetas[i + 2]))],
                    [0.5 + 0.5 * float(np.sin(thetas[i + 1])), -0.1 * float(np.cos(thetas[i + 1]))],
                    [0.5 + 0.5 * float(np.sin(thetas[i])), -0.1 * float(np.cos(thetas[i]))],
                ]
            )
    n_pts = len(positions)
    return kata.Geometry.polygons(
        np.array(positions, dtype=np.float32),
        faces,
        4,
        point_ids=np.arange(1000, 1000 + n_pts, dtype=np.uint64),
        face_ids=np.arange(2000, 2000 + len(faces), dtype=np.uint64),
    ).replace(
        point={
            "skin_joint": np.zeros((n_pts, 1), dtype=np.uint16),
            "skin_weight": np.ones((n_pts, 1), dtype=np.float32),
        },
        corner={"uv": np.array(uvs, dtype=np.float32)},
        whole={"joints": ["spine"]},
    )


def _mirrored_vneck_half_panel(half_angle_deg: float, *, edge_len: float = 0.05) -> kata.Geometry:
    """Right-half flat quad chest panel (`x >= 0`) with a midline seam below a V-neck opening at `half_angle_deg`."""
    theta = np.deg2rad(half_angle_deg)
    dx = float(edge_len * np.sin(theta))
    dy = float(edge_len * np.cos(theta))
    outer_x = max(2.0 * edge_len, 3.0 * dx + edge_len)
    ys = [0.0, edge_len, 2.0 * edge_len, 2.0 * edge_len + dy, 2.0 * edge_len + 2.0 * dy]
    inner_xs = [0.0, 0.0, 0.0, dx, 2.0 * dx]
    positions = [[x, y, 0.0] for x, y in zip(inner_xs, ys, strict=True)] + [[outer_x, y, 0.0] for y in ys]
    n_rows = len(ys)
    faces = [[j, n_rows + j, n_rows + j + 1, j + 1] for j in range(n_rows - 1)]
    return kata.Geometry.polygons(
        np.array(positions, dtype=np.float32),
        faces,
        4,
        point_ids=np.arange(5000, 5000 + len(positions), dtype=np.uint64),
        face_ids=np.arange(6000, 6000 + len(faces), dtype=np.uint64),
    )


def test_seam_check_partial_chain_mirrored_open_neck_half_torso() -> None:
    # Variant 1: open neck + closed bottom -> 1 single boundary loop on each half, 1 shared midline chain.
    half_neck = _half_torso_quad_mesh(cap_bottom=True)
    mirrored_neck = mesh.mirror(half_neck, axis="x", uv_mode="flip")[0]

    # Default partial=False does NOT silently fall back; it fails full-loop matching and prints a partial=True hint.
    default_rep = mesh.seam_check(half_neck, mirrored_neck)
    assert default_rep["compatible"] is False
    assert default_rep["partial"] is False
    assert any("partial=True" in issue for issue in default_rep["issues"])

    rep_neck = mesh.seam_check(half_neck, mirrored_neck, check_subd=True, partial=True, expected_open_loops=1)
    assert rep_neck["compatible"] is True
    assert rep_neck["partial"] is True
    assert rep_neck["matched_chains"] == 1
    assert rep_neck["position_gap_m"] < 1e-6
    assert rep_neck["normal_angle_deg"] < 45.0
    assert rep_neck["uv_oriented"] is True
    assert rep_neck["skin"] is not None
    assert rep_neck["skin"]["matched"] is True
    assert rep_neck["welded_boundary_loops"] == 1
    assert rep_neck["subd_gap_m"] is not None
    assert rep_neck["subd_gap_m"] < 1e-5
    assert rep_neck["issues"] == []

    combined_neck, comb_rep = mesh.combine(weld_tolerance_m=1e-5, right=half_neck, left=mirrored_neck)
    assert len(mesh.boundary_loops(combined_neck)) == 1
    assert comb_rep["warnings"] == []

    # Variant 2: open neck + open waist -> 1 single boundary loop on each half, 2 disjoint midline chains.
    half_open = _half_torso_quad_mesh(cap_bottom=False)
    mirrored_open = mesh.mirror(half_open, axis="x", uv_mode="flip")[0]
    rep_open = mesh.seam_check(half_open, mirrored_open, check_subd=True, partial=True, expected_open_loops=2)
    assert rep_open["compatible"] is True
    assert rep_open["partial"] is True
    assert rep_open["matched_edges"] == 8
    assert rep_open["matched_chains"] == 2
    assert rep_open["counts"] == [10, 10]
    assert rep_open["position_gap_m"] < 1e-6
    assert rep_open["welded_boundary_loops"] == 2
    assert rep_open["subd_gap_m"] is not None
    assert rep_open["subd_gap_m"] < 1e-5
    assert rep_open["issues"] == []


def test_seam_check_partial_chain_defects_and_explicit_override() -> None:
    half_open = _half_torso_quad_mesh(cap_bottom=False)
    mirrored_open = mesh.mirror(half_open, axis="x", uv_mode="flip")[0]

    # Defect on partial chain (reversed face winding on mirrored half) is still caught.
    inv_corners = mirrored_open.corner["point"].reshape(-1, 4)[:, ::-1].reshape(-1)
    inv_uv = mirrored_open.corner["uv"].reshape(-1, 4, 2)[:, ::-1, :].reshape(-1, 2)
    inv_mirrored = mirrored_open.replace(corner={"point": inv_corners, "uv": inv_uv})
    inv_rep = mesh.seam_check(half_open, inv_mirrored, partial=True)
    assert inv_rep["compatible"] is False
    assert inv_rep["partial"] is True
    assert any("reversed face winding" in issue for issue in inv_rep["issues"])

    # Unmatched midline corner sharpness on a curved interior midline vertex is caught by partial-chain subd check.
    sharp_vals = np.zeros(len(half_open.point["position"]), dtype=np.float32)
    sharp_vals[18] = 2.5
    sharp = half_open.replace(point={"corner_sharpness": sharp_vals})
    sharp_rep = mesh.seam_check(sharp, mirrored_open, check_subd=True, partial=True)
    assert sharp_rep["compatible"] is False
    assert sharp_rep["partial"] is True
    assert sharp_rep["subd_gap_m"] is not None
    assert sharp_rep["subd_gap_m"] > 1e-4

    # Explicit loops run full-loop mode, and combining partial=True with explicit loops raises ValueError.
    full_loop = mesh.boundary_loops(half_open)[0]
    rows = packing.id_rows(half_open.point["id"], full_loop)
    explicit_ids_a = full_loop.tolist()
    explicit_ids_b = mirrored_open.point["id"][rows].tolist()
    explicit_rep = mesh.seam_check(half_open, mirrored_open, loop_a=explicit_ids_a, loop_b=explicit_ids_b)
    assert explicit_rep["compatible"] is False
    assert explicit_rep["partial"] is False
    assert explicit_rep["position_gap_m"] > 0.05
    with pytest.raises(ValueError, match="partial=True"):
        mesh.seam_check(half_open, mirrored_open, loop_a=explicit_ids_a, partial=True)
    with pytest.raises(ValueError, match="expected_open_loops"):
        mesh.seam_check(half_open, mirrored_open, partial=True, expected_open_loops=-1)
    with pytest.raises(TypeError, match="expected_open_loops"):
        mesh.seam_check(half_open, mirrored_open, partial=True, expected_open_loops=True)

    # Disjoint partial seam returns compatible=False with zero shared chains.
    shifted = mirrored_open.replace(
        point={"position": mirrored_open.point["position"] + np.array([-1.0, 0.0, 0.0], dtype=np.float32)}
    )
    empty_rep = mesh.seam_check(half_open, shifted, partial=True)
    assert empty_rep["compatible"] is False
    assert empty_rep["partial"] is True
    assert empty_rep["matched_edges"] == 0
    assert empty_rep["matched_chains"] == 0
    assert any("no shared partial boundary chains" in issue for issue in empty_rep["issues"])


def _subdivided_sleeve_9_from_8(sleeve_8: kata.Geometry) -> kata.Geometry:
    """Split quad face 0 of an 8-vertex quad sleeve vertically so the bottom loop has 9 vertices sharing 8 aligned."""
    pos = sleeve_8.point["position"].copy()
    bottom_mid = 0.5 * (pos[0] + pos[1])
    top_mid = 0.5 * (pos[8] + pos[9])
    new_pos = np.vstack([pos, [bottom_mid, top_mid]]).astype(np.float32)
    b_mid_row, t_mid_row = len(pos), len(pos) + 1
    old_faces = sleeve_8.corner["point"].reshape(-1, 4).tolist()
    # Replace face 0 ([0, 1, 9, 8]) with two quads sharing the inserted midline edge.
    faces = [[0, b_mid_row, t_mid_row, 8], [b_mid_row, 1, 9, t_mid_row], *old_faces[1:]]
    return kata.Geometry.polygons(
        new_pos,
        faces,
        4,
        point_ids=np.arange(500, 500 + len(new_pos), dtype=np.uint64),
        face_ids=np.arange(600, 600 + len(faces), dtype=np.uint64),
    )


def test_seam_check_full_loop_tears_and_count_mismatch_stay_strict() -> None:
    tol = 1e-5
    # Full-loop sleeves (partial=False default): single-vertex tears at 2*tol, 0.55*L, 0.7*L, 1.0*L
    # and 8-vs-9 count mismatch MUST ALL return compatible=False, partial=False.
    sleeve_a = _quad_sleeve(8, 0.0, 1.0, id_base=100)
    sleeve_b = _quad_sleeve(8, 1.0, 2.0, id_base=200)
    sleeve_edge_len = float(np.linalg.norm(sleeve_b.point["position"][1] - sleeve_b.point["position"][0]))
    for shift in (2.0 * tol, 0.55 * sleeve_edge_len, 0.7 * sleeve_edge_len, 1.0 * sleeve_edge_len):
        broken_pos = sleeve_b.point["position"].copy()
        broken_pos[0, 1] += np.float32(shift)
        sleeve_b_broken = sleeve_b.replace(point={"position": broken_pos})
        rep_tear = mesh.seam_check(sleeve_a, sleeve_b_broken, tolerance_m=tol, check_subd=True)
        assert rep_tear["compatible"] is False
        assert rep_tear["partial"] is False
        assert rep_tear["counts"] == [8, 8]
        assert rep_tear["position_gap_m"] == pytest.approx(shift, rel=1e-2)
        assert any("position gap" in issue for issue in rep_tear["issues"])

    # Full-loop expected_open_loops mismatch fails cleanly.
    rep_exp = mesh.seam_check(sleeve_a, sleeve_b, expected_open_loops=1)
    assert rep_exp["compatible"] is False
    assert rep_exp["partial"] is False
    assert rep_exp["welded_boundary_loops"] == 2
    assert any("welded boundary loops mismatch" in issue for issue in rep_exp["issues"])

    # 8-vertex sleeve vs 9-vertex sleeve sharing 8 aligned vertices (1 subdivided edge).
    sleeve_b_9 = _subdivided_sleeve_9_from_8(sleeve_b)
    rep_subdiv = mesh.seam_check(sleeve_a, sleeve_b_9, tolerance_m=tol, check_subd=True)
    assert rep_subdiv["compatible"] is False
    assert rep_subdiv["partial"] is False
    assert rep_subdiv["counts"] == [8, 9]
    assert any("vertex count mismatch: 8 vs 9" in issue for issue in rep_subdiv["issues"])


def test_seam_check_partial_midline_tears_bulged_tjunctions_vnecks_and_isolated() -> None:
    tol = 1e-5
    # 1. Partial-seam (partial=True, expected_open_loops=2): interior midline tear at 2*tol, 0.55*L, and 0.7*L.
    half_open = _half_torso_quad_mesh(cap_bottom=False)
    mirrored_open = mesh.mirror(half_open, axis="x", uv_mode="flip")[0]
    mid_edge_len = float(np.linalg.norm(mirrored_open.point["position"][18] - mirrored_open.point["position"][9]))
    for shift in (2.0 * tol, 0.55 * mid_edge_len, 0.7 * mid_edge_len):
        slit_pos = mirrored_open.point["position"].copy()
        slit_pos[18, 0] -= np.float32(shift)
        broken_mirror = mirrored_open.replace(point={"position": slit_pos})
        rep_slit = mesh.seam_check(
            half_open, broken_mirror, tolerance_m=tol, check_subd=True, partial=True, expected_open_loops=2
        )
        assert rep_slit["compatible"] is False
        assert rep_slit["partial"] is True
        assert rep_slit["welded_boundary_loops"] == 3
        assert rep_slit["matched_chains"] == 3
        assert any("welded boundary loops mismatch" in issue for issue in rep_slit["issues"])
        if shift == 2.0 * tol:
            assert any("crack" in issue for issue in rep_slit["issues"])

    # 2. Partial-seam flat and curved/bulged T-junctions (+0.0, +0.15*L, +0.4*L in +Z) caught by bridging-edge check.
    mir_pos = mirrored_open.point["position"].copy()
    mir_faces = mirrored_open.corner["point"].reshape(-1, 4).tolist()
    assert mir_faces[8] == [9, 18, 19, 10]
    for bulge_frac in (0.0, 0.15, 0.4):
        bulge = np.array([0.0, 0.0, bulge_frac * mid_edge_len], dtype=np.float32)
        mid_front = 0.5 * (mir_pos[9] + mir_pos[18]) + bulge
        mid_inner = 0.5 * (mir_pos[10] + mir_pos[19]) + bulge
        tj_pos = np.vstack([mir_pos, [mid_front, mid_inner]]).astype(np.float32)
        r_front, r_inner = len(mir_pos), len(mir_pos) + 1
        tj_faces = [*mir_faces[:8], [9, r_front, r_inner, 10], [r_front, 18, 19, r_inner], *mir_faces[9:]]
        mir_tj = kata.Geometry.polygons(
            tj_pos,
            tj_faces,
            4,
            point_ids=np.arange(3000, 3000 + len(tj_pos), dtype=np.uint64),
            face_ids=np.arange(4000, 4000 + len(tj_faces), dtype=np.uint64),
        )
        rep_tj = mesh.seam_check(half_open, mir_tj, tolerance_m=tol, check_subd=True, partial=True)
        assert rep_tj["compatible"] is False
        assert rep_tj["partial"] is True
        assert any("bridging matched seam vertices" in issue for issue in rep_tj["issues"])

    # 3. Clean mirrored V-necks (10 deg at tol=1e-5, and 1.5 cm anime-scale 15/20/25 deg at tol=5e-3): ZERO FP!
    for half_angle, edge_len, vneck_tol in (
        (10.0, 0.05, 1e-5),
        (10.0, 0.015, 1e-5),
        (15.0, 0.015, 5e-3),
        (20.0, 0.015, 5e-3),
        (25.0, 0.015, 5e-3),
    ):
        vneck_half = _mirrored_vneck_half_panel(half_angle, edge_len=edge_len)
        vneck_mir = mesh.mirror(vneck_half, axis="x")[0]
        rep_vneck = mesh.seam_check(vneck_half, vneck_mir, tolerance_m=vneck_tol, partial=True, expected_open_loops=1)
        assert rep_vneck["compatible"] is True
        assert rep_vneck["partial"] is True
        assert rep_vneck["matched_chains"] == 1
        assert rep_vneck["welded_boundary_loops"] == 1
        assert rep_vneck["issues"] == []


def test_seam_check_partial_isolated_touch_and_variable_density_half_torsos() -> None:
    tol = 1e-5
    # Isolated bottom vertex touch (dist=0) reports isolated vertex WITHOUT contradictory "min gap 0" crack.
    iso_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.05, 0.1, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.3, 0.0],
            [0.0, 0.4, 0.0],
            [0.15, 0.0, 0.0],
            [0.15, 0.1, 0.0],
            [0.15, 0.2, 0.0],
            [0.15, 0.3, 0.0],
            [0.15, 0.4, 0.0],
        ],
        dtype=np.float32,
    )
    iso_faces = [[j, 5 + j, 6 + j, j + 1] for j in range(4)]
    iso_half = kata.Geometry.polygons(iso_pos, iso_faces, 4)
    iso_mir = mesh.mirror(iso_half, axis="x")[0]
    rep_iso = mesh.seam_check(iso_half, iso_mir, tolerance_m=tol, partial=True)
    assert rep_iso["compatible"] is False
    assert rep_iso["partial"] is True
    assert any("isolated matched boundary vertices" in issue for issue in rep_iso["issues"])
    assert not any("crack" in issue or "min gap 0" in issue for issue in rep_iso["issues"])

    # Clean coarse and dense mirrored open-neck/open-waist half-torsos still pass without false positives.
    for segs_theta, segs_y in ((6, 2), (16, 4), (32, 2)):
        half_var = _half_torso_quad_mesh(cap_bottom=False, segs_theta=segs_theta, segs_y=segs_y)
        mir_var = mesh.mirror(half_var, axis="x", uv_mode="flip")[0]
        rep_var = mesh.seam_check(
            half_var, mir_var, tolerance_m=tol, check_subd=True, partial=True, expected_open_loops=2
        )
        assert rep_var["compatible"] is True
        assert rep_var["partial"] is True
        assert rep_var["issues"] == []


def test_seam_check_partial_chain_subd_handles_duplicate_point_id_seam_copy() -> None:
    half_open = _half_torso_quad_mesh(cap_bottom=False)
    mirrored_open = mesh.mirror(half_open, axis="x", uv_mode="flip")[0]

    # Prepend a duplicate point["id"] seam copy at row 0 (testing both row 0 and interior midline row 18).
    for dup_src in (0, 18):
        dup_point = {
            key: np.concatenate([arr[dup_src : dup_src + 1], arr], axis=0) for key, arr in half_open.point.items()
        }
        dup_corner = {
            **half_open.corner,
            "point": half_open.corner["point"] + np.uint32(1),
        }
        half_dup = kata.Geometry(
            point=dup_point,
            corner=dup_corner,
            face=half_open.face,
            edge=half_open.edge,
            whole=half_open.whole,
        )
        rep = mesh.seam_check(half_dup, mirrored_open, check_subd=True, partial=True, expected_open_loops=2)
        assert rep["compatible"] is True
        assert rep["partial"] is True
        assert rep["subd_gap_m"] is not None
        assert rep["subd_gap_m"] < 1e-5
        assert rep["issues"] == []

        # Verify subd check still detects an unmatched corner_sharpness on the shifted interior midline vertex.
        sharp = np.zeros(len(half_dup.point["position"]), dtype=np.float32)
        sharp[19] = 2.5
        if dup_src == 18:
            sharp[0] = 2.5
        sharp_rep = mesh.seam_check(
            half_dup.replace(point={"corner_sharpness": sharp}),
            mirrored_open,
            check_subd=True,
            partial=True,
        )
        assert sharp_rep["compatible"] is False
        assert sharp_rep["partial"] is True
        assert sharp_rep["subd_gap_m"] is not None
        assert sharp_rep["subd_gap_m"] > 1e-4


def test_intersecting_pairs_detail_diagnostics_and_capping() -> None:
    quad_a = kata.Geometry.polygons(
        [[-2.0, 0.0, -2.0], [2.0, 0.0, -2.0], [2.0, 0.0, 2.0], [-2.0, 0.0, 2.0]],
        [0, 1, 2, 3],
        4,
        face_ids=[101],
    )
    # Crosses quad_a deeply (penetration ~ 0.5 m) on quad face 201 and touches shallowly (~ 0.001 m) on quad face 202.
    quad_b = kata.Geometry.polygons(
        [
            [-1.0, -0.5, -1.0],
            [1.0, 0.5, -1.0],
            [1.0, 0.5, 0.0],
            [-1.0, -0.5, 0.0],
            [-0.5, -0.001, 0.2],
            [0.5, 0.001, 0.2],
            [0.5, 0.001, 0.8],
            [-0.5, -0.001, 0.8],
        ],
        [[0, 1, 2, 3], [4, 5, 6, 7]],
        4,
        face_ids=[201, 202],
    )
    touch_only = kata.Geometry.polygons(
        [[-0.5, -0.001, -0.5], [0.5, 0.001, -0.5], [0.0, 0.001, 0.5]],
        [0, 1, 2],
        3,
        face_ids=[301],
    )
    far = kata.Geometry.polygons([[10, 10, 10], [11, 10, 10], [10, 11, 10]], [0, 1, 2], 3, face_ids=[401])

    touch = 0.01
    res = mesh.intersecting_pairs({"a": quad_a, "b": quad_b, "c": touch_only, "d": far}, touch=touch, detail=True)
    assert res["units"] == "m"
    assert res["tolerance_m"] == pytest.approx(touch)
    assert ("a", "b") in res["pairs"]
    assert ("a", "c") in res["pairs"]
    assert ("a", "d") not in res["pairs"]

    ab = res["pairs"][("a", "b")]
    assert ab["classification"] == "crossing"
    assert ab["units"] == "m"
    assert ab["tolerance_m"] == pytest.approx(touch)
    assert ab["min_distance_m"] == 0.0
    assert ab["max_penetration_m"] > touch
    assert ab["face_pairs"] == [[101, 201], [101, 202]]
    assert ab["face_pairs_truncated"] is False
    assert ab["crossing"].tolist() == [[101, 201]]
    assert ab["touching"].tolist() == [[101, 202]]
    assert len(ab["triangle_pairs"]) == 4

    ac = res["pairs"][("a", "c")]
    assert ac["classification"] == "touching"
    assert ac["min_distance_m"] == 0.0
    assert 0.0 < ac["max_penetration_m"] <= touch
    assert ac["face_pairs"] == [[101, 301]]
    assert ac["face_pairs_truncated"] is False

    # Capping with max_pairs=1 keeps the deepest crossing face pair first and sets face_pairs_truncated=True.
    capped = mesh.intersecting_pairs({"a": quad_a, "b": quad_b}, touch=touch, detail=True, max_pairs=1)
    ab_capped = capped["pairs"][("a", "b")]
    assert ab_capped["face_pairs"] == [[101, 201]]
    assert len(ab_capped["triangle_pairs"]) == 1
    assert ab_capped["face_pairs_truncated"] is True

    # Empty input with detail=True reports default tolerance_m from assets/intersection.json.
    empty_detail = mesh.intersecting_pairs({}, detail=True)
    assert empty_detail["pairs"] == {}
    assert empty_detail["units"] == "m"
    assert empty_detail["tolerance_m"] == pytest.approx(1e-5)

    # Validation errors on max_pairs and touch.
    with pytest.raises(ValueError, match="max_pairs"):
        mesh.intersecting_pairs({"a": quad_a, "b": quad_b}, detail=True, max_pairs=-1)
    with pytest.raises(TypeError, match="max_pairs"):
        mesh.intersecting_pairs({"a": quad_a, "b": quad_b}, detail=True, max_pairs=True)
    with pytest.raises(ValueError, match="touch"):
        mesh.intersecting_pairs({"a": quad_a, "b": quad_b}, detail=True, touch=-0.01)
    with pytest.raises(ValueError, match="touch"):
        mesh.intersecting_pairs({"a": quad_a, "b": quad_b}, detail=True, touch=float("nan"))


def test_mirror_flips_numbered_uvs_and_swaps_region_sides() -> None:
    pts = np.array(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 0.0], [3.0, 0.0, 0.0], [3.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    quads = [[0, 1, 2, 3], [1, 4, 5, 2]]
    uv0 = np.array(
        [[0.1, 0.0], [0.4, 0.0], [0.4, 1.0], [0.1, 1.0], [0.4, 0.0], [0.7, 0.0], [0.7, 1.0], [0.4, 1.0]],
        dtype=np.float32,
    )
    uv1 = np.array(
        [[0.2, 0.1], [0.3, 0.1], [0.3, 0.9], [0.2, 0.9], [0.6, 0.2], [0.8, 0.2], [0.8, 0.8], [0.6, 0.8]],
        dtype=np.float32,
    )
    uv2 = (uv1 * 0.5).astype(np.float32)
    g = kata.Geometry.polygons(pts, quads, 4).replace(
        corner={"uv": uv0, "uv1": uv1, "uv2": uv2},
        face={
            "region/arm.L": np.array([True, False], dtype=bool),
            "region/side_L": np.array([True, False], dtype=bool),
            "region/side_R": np.array([False, True], dtype=bool),
            "region/center": np.array([True, True], dtype=bool),
        },
        edge={
            "point": np.array([[0, 1], [1, 4]], dtype=np.uint32),
            "region/seam.L": np.array([True, False], dtype=bool),
            "region/sleeve/L": np.array([False, True], dtype=bool),
            "region/shared": np.array([True, True], dtype=bool),
        },
    )

    mirrored = mesh.mirror(g, axis="x", uv_mode="flip", swap_sides=True)[0]
    order = [0, 3, 2, 1, 4, 7, 6, 5]
    for uv_key, orig in (("uv", uv0), ("uv1", uv1), ("uv2", uv2)):
        expected = orig[order].copy()
        expected[:, 0] = 1.0 - expected[:, 0]
        np.testing.assert_allclose(mirrored.corner[uv_key], expected, atol=1e-6)

    assert "region/arm.L" not in mirrored.face
    assert mirrored.face["region/arm.R"].tolist() == [True, False]
    assert mirrored.face["region/side_L"].tolist() == [False, True]
    assert mirrored.face["region/side_R"].tolist() == [True, False]
    assert mirrored.face["region/center"].tolist() == [True, True]

    assert "region/seam.L" not in mirrored.edge
    assert "region/sleeve/L" not in mirrored.edge
    assert mirrored.edge["region/seam.R"].tolist() == [True, False]
    assert mirrored.edge["region/sleeve/R"].tolist() == [False, True]
    assert mirrored.edge["region/shared"].tolist() == [True, True]

    # Double mirror is an exact identity on all UV sets and region tags.
    twice = mesh.mirror(mirrored, axis="x", uv_mode="flip", swap_sides=True)[0]
    for uv_key, orig in (("uv", uv0), ("uv1", uv1), ("uv2", uv2)):
        np.testing.assert_allclose(twice.corner[uv_key], orig, atol=1e-6)
    assert set(twice.face) == set(g.face)
    assert set(twice.edge) == set(g.edge)
    for key in g.face:
        np.testing.assert_array_equal(twice.face[key], g.face[key])
    for key in g.edge:
        np.testing.assert_array_equal(twice.edge[key], g.edge[key])

    # uv_mode="keep" and swap_sides=False preserve unflipped uv1/uv2 values and original region names.
    plain = mesh.mirror(g, axis="x", uv_mode="keep", swap_sides=False)[0]
    np.testing.assert_allclose(plain.corner["uv1"], uv1[order], atol=1e-6)
    np.testing.assert_allclose(plain.corner["uv2"], uv2[order], atol=1e-6)
    assert "region/arm.L" in plain.face
    assert "region/arm.R" not in plain.face
    assert "region/seam.L" in plain.edge
    assert "region/seam.R" not in plain.edge

    # uv_mode="offset_u" shifts every UV set by +1.0 along U into [1, 2].
    offset = mesh.mirror(g, axis="x", uv_mode="offset_u", swap_sides=False)[0]
    for uv_key, orig in (("uv", uv0), ("uv1", uv1), ("uv2", uv2)):
        expected = orig[order].copy()
        expected[:, 0] += 1.0
        np.testing.assert_allclose(offset.corner[uv_key], expected, atol=1e-6)


def _open_ring_tube(
    segs: int,
    y_levels: list[float],
    radii: list[float],
    *,
    phase_rad: float = 0.0,
    point_id_base: int = 1000,
) -> kata.Geometry:
    angles = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False) + phase_rad
    pts: list[list[float]] = []
    for y, r in zip(y_levels, radii, strict=True):
        pts.extend([r * np.cos(a), y, r * np.sin(a)] for a in angles)
    faces = []
    for ring in range(len(y_levels) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            a = ring * segs + s
            b = ring * segs + sn
            c = (ring + 1) * segs + sn
            d = (ring + 1) * segs + s
            faces.append([a, d, c, b])
    return kata.Geometry.polygons(
        np.asarray(pts, dtype=np.float32),
        faces,
        4,
        point_ids=list(range(point_id_base, point_id_base + len(pts))),
    )


def test_seam_sync_exact_parity_position_normals_outline_skin_rest_and_morphs() -> None:
    # Lower cylinder y in [0.0, 0.2] (radius 0.05) and upper cylinder y in [0.206, 0.5] (radius 0.054) with 12v seam.
    segs = 12
    source = _open_ring_tube(segs, [0.0, 0.1, 0.2], [0.05, 0.05, 0.05], point_id_base=100)
    target = _open_ring_tube(segs, [0.206, 0.30, 0.40, 0.50], [0.054, 0.052, 0.05, 0.05], point_id_base=500)

    # Give source and target distinct custom shading normals, outline normals, skin weights, rest, and a morph.
    src_n = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(source.corner["point"]), 1))
    tgt_n = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(target.corner["point"]), 1))
    src_out = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(source.point["position"]), 1))
    tgt_out = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(target.point["position"]), 1))

    n_src = len(source.point["position"])
    n_tgt = len(target.point["position"])
    source = source.replace(
        point={
            "outline_normal": src_out,
            "skin_joint": np.tile([0, 1, 0, 0], (n_src, 1)).astype(np.uint16),
            "skin_weight": np.tile([0.6, 0.4, 0.0, 0.0], (n_src, 1)).astype(np.float32),
        },
        corner={"normal": src_n, "shading_normal": src_n},
        whole={"joints": ("lower", "mid")},
    )
    morph_delta = np.tile(np.array([0.0, 0.02, 0.0], dtype=np.float32), (n_tgt, 1))
    target = target.replace(
        point={
            "rest": target.point["position"].copy(),
            "outline_normal": tgt_out,
            "skin_joint": np.tile([0, 0, 0, 0], (n_tgt, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (n_tgt, 1)).astype(np.float32),
            "morph/expr": morph_delta,
        },
        corner={"normal": tgt_n, "shading_normal": tgt_n},
        whole={"joints": ("upper",)},
    )

    synced, report = mesh.seam_sync(source, target, transition_rings=1, max_distance_m=0.02)
    assert report["matched_vertices"] == segs
    assert report["max_gap_before_m"] > 0.005
    assert report["max_gap_after_m"] == pytest.approx(0.0, abs=1e-6)
    assert report["max_normal_angle_before_deg"] == pytest.approx(90.0, abs=1e-3)
    assert report["max_normal_angle_after_deg"] == pytest.approx(0.0, abs=1e-3)
    assert report["skin_rows_synced"] == segs
    assert report["pinned_morphs"] == 1
    assert report["transition_vertices"] == segs

    # Non-destructive: topology and IDs preserved bit-for-bit.
    np.testing.assert_array_equal(synced.point["id"], target.point["id"])
    np.testing.assert_array_equal(synced.face["id"], target.face["id"])
    np.testing.assert_array_equal(synced.corner["point"], target.corner["point"])

    # Exact seam compatibility including skin and Catmull-Clark boundary.
    check = mesh.seam_check(source, synced, check_subd=True)
    assert check["compatible"] is True, check["issues"]
    assert check["position_gap_m"] == pytest.approx(0.0, abs=1e-5)
    assert check["normal_angle_deg"] == pytest.approx(0.0, abs=1e-3)
    assert check["skin"] is not None
    assert check["skin"]["max_weight_diff"] == pytest.approx(0.0, abs=1e-6)

    # Ring 0 matches source exactly; ring 1 blends halfway; rings 2+ stay untouched.
    ring0 = slice(0, segs)
    ring1 = slice(segs, 2 * segs)
    ring2 = slice(2 * segs, 3 * segs)
    np.testing.assert_allclose(synced.point["rest"][ring0], synced.point["position"][ring0], atol=1e-6)
    np.testing.assert_allclose(synced.point["morph/expr"][ring0], 0.0, atol=1e-6)
    np.testing.assert_allclose(synced.point["morph/expr"][ring1], 0.5 * morph_delta[ring1], atol=1e-6)
    np.testing.assert_allclose(synced.point["morph/expr"][ring2], morph_delta[ring2], atol=1e-6)
    np.testing.assert_allclose(synced.point["outline_normal"][ring0], np.tile([0.0, 1.0, 0.0], (segs, 1)), atol=1e-6)
    # Transition ring 1 outline normal rotates 45 deg between +Z and +Y.
    expected_ring1_outline = np.tile(np.array([0.0, np.sqrt(0.5), np.sqrt(0.5)], dtype=np.float32), (segs, 1))
    np.testing.assert_allclose(synced.point["outline_normal"][ring1], expected_ring1_outline, atol=1e-5)
    # Skin weight row sums stay strictly 1.0 across all rings.
    np.testing.assert_allclose(synced.point["skin_weight"].sum(axis=1), 1.0, atol=1e-6)
    # Unified joint palette appended source's joints while keeping target's first.
    assert synced.whole["joints"] == ("upper", "lower", "mid")


def test_seam_sync_subdivision_parity_30v_to_120v_matches_subd_limit_curve() -> None:
    # 30v coarse source and 120v fine target (4x = level-2 Catmull-Clark parity).
    coarse = _open_ring_tube(30, [0.0, 0.1, 0.2], [0.05, 0.05, 0.05], point_id_base=1000)
    fine = _open_ring_tube(120, [0.203, 0.25, 0.30], [0.052, 0.051, 0.05], phase_rad=0.17, point_id_base=5000)

    n_c, n_f = len(coarse.point["position"]), len(fine.point["position"])
    coarse = coarse.replace(
        point={
            "skin_joint": np.tile([0, 1, 0, 0], (n_c, 1)).astype(np.uint16),
            "skin_weight": np.tile([0.7, 0.3, 0.0, 0.0], (n_c, 1)).astype(np.float32),
        },
        whole={"joints": ("a", "b")},
    )
    fine = fine.replace(
        point={
            "skin_joint": np.tile([0, 0, 0, 0], (n_f, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (n_f, 1)).astype(np.float32),
        },
        whole={"joints": ("a", "b")},
    )

    synced, report = mesh.seam_sync(coarse, fine, transition_rings=1, max_distance_m=0.02)
    assert report["matched_vertices"] == 120
    assert report["source_loop_count"] == 30
    assert report["target_loop_count"] == 120
    assert report["max_gap_after_m"] == pytest.approx(0.0, abs=1e-6)
    assert report["max_normal_angle_after_deg"] == pytest.approx(0.0, abs=1e-2)
    assert report["skin_rows_synced"] == 120

    # Evaluate coarse at Catmull-Clark level 2 -> 120v boundary must match synced fine boundary to machine precision!
    subd_raw, _ = native.subd_evaluate(packing.from_geometry(coarse), 2, derivatives=False)
    coarse_subd = packing.to_geometry(subd_raw)
    subd_check = mesh.seam_check(coarse_subd, synced, check_subd=True, tolerance_m=1e-4)
    assert subd_check["position_gap_m"] is not None
    assert subd_check["position_gap_m"] < 1e-5
    assert subd_check["subd_gap_m"] is not None
    assert subd_check["subd_gap_m"] < 1e-5

    # Inverse parity (120v source -> 30v target) also aligns cleanly.
    inv_synced, inv_report = mesh.seam_sync(
        coarse_subd, _open_ring_tube(30, [0.203, 0.3], [0.05, 0.05]), max_distance_m=0.02
    )
    assert inv_report["matched_vertices"] == 30
    assert inv_report["max_gap_after_m"] == pytest.approx(0.0, abs=1e-6)
    assert len(inv_synced.point["position"]) == 60

    # Exceeding max_distance_m rejects cleanly.
    far = _open_ring_tube(30, [0.5, 0.6], [0.05, 0.05])
    with pytest.raises(ValueError, match="max_distance_m"):
        mesh.seam_sync(coarse, far, max_distance_m=0.02)


def test_boundary_loops_pass_directly_to_seam_check_and_seam_sync_on_cages_and_subd_meshes(tmp_path: Path) -> None:
    cage = _open_ring_tube(12, [0.0, 0.1, 0.2], [0.05, 0.05, 0.05], point_id_base=1000)
    upper = _open_ring_tube(12, [0.2, 0.3, 0.4], [0.05, 0.05, 0.05], point_id_base=5000)
    subd_mesh, _ = surface.subd_evaluate(upper, level=1)
    subd_ids = subd_mesh.point["id"]
    assert int(subd_ids.max()) > np.iinfo(np.uint32).max

    def rim(g: kata.Geometry, y: float) -> NDArray[np.uint64]:
        height = dict(zip(g.point["id"].tolist(), g.point["position"][:, 1].tolist(), strict=True))
        (loop,) = [ids for ids in mesh.boundary_loops(g) if height[int(ids[0])] == pytest.approx(y)]
        assert all(height[pid] == pytest.approx(y) for pid in loop.tolist())
        return loop

    for g in (cage, subd_mesh):
        for loop in mesh.boundary_loops(g):
            assert loop.dtype == np.uint64
            assert np.isin(loop, g.point["id"]).all()

    # The first loop of each mesh resolves, whichever rim it is.
    first = mesh.seam_check(
        cage, subd_mesh, loop_a=mesh.boundary_loops(cage)[0], loop_b=mesh.boundary_loops(subd_mesh)[0]
    )
    assert first["counts"] == [12, 24]

    loop_a, loop_b = rim(cage, 0.2), rim(subd_mesh, 0.2)
    synced, report = mesh.seam_sync(cage, subd_mesh, source_loop=loop_a, target_loop=loop_b)
    assert report["matched_vertices"] == 24
    explicit = mesh.seam_check(cage, synced, loop_a=loop_a, loop_b=loop_b, check_subd=True)
    assert explicit["compatible"] is True, explicit["issues"]
    assert explicit["position_gap_m"] < 1e-6
    assert explicit == mesh.seam_check(cage, synced, check_subd=True)

    # Subdivided source, and the same loops as recipe step parameters.
    back, report = mesh.seam_sync(subd_mesh, cage, source_loop=loop_b, target_loop=loop_a)
    assert report["matched_vertices"] == 12
    lib = kata.Library(tmp_path / "lib")
    c = kata.Character(lib)
    for name, g in (("cage", cage), ("subd", subd_mesh)):
        asset = lib.add(name, g, kind="geometry", source="test", author="test", license="MIT")
        c = c.apply(kata.algorithms.source.load, name, id=f"load_{name}", value=asset)
    c = c.apply(mesh.seam_sync, "cage", id="sync", source="subd", source_loop=loop_b, target_loop=loop_a)
    recorded = c["cage"]
    assert isinstance(recorded, kata.Geometry)
    np.testing.assert_array_equal(recorded.point["position"], back.point["position"])

    # Point rows are not IDs, and only integers are IDs.
    with pytest.raises(ValueError, match="unknown point ID 0 in loop_b"):
        mesh.seam_check(cage, subd_mesh, loop_a=loop_a, loop_b=range(24))
    with pytest.raises(TypeError, match="loop_b"):
        mesh.seam_check(cage, subd_mesh, loop_a=loop_a, loop_b=loop_b.astype(np.float64))


def _with_corner_sharpness(geometry: kata.Geometry, values: dict[int, float]) -> kata.Geometry:
    column = np.zeros(len(geometry.point["position"]), dtype=np.float32)
    for row, value in values.items():
        column[row] = value
    return geometry.replace(point={"corner_sharpness": column})


def _with_uniform_skin(geometry: kata.Geometry, weights: list[float]) -> kata.Geometry:
    n_pts = len(geometry.point["position"])
    return geometry.replace(
        point={
            "skin_joint": np.tile([0, 1], (n_pts, 1)).astype(np.uint16),
            "skin_weight": np.tile(weights, (n_pts, 1)).astype(np.float32),
        },
        whole={"joints": ("neck", "head")},
    )


@pytest.mark.parametrize("ratio", [2, 3, 4, 6])
def test_seam_check_accepts_seam_sync_at_integer_subdivision_parity(ratio: int) -> None:
    coarse = _with_uniform_skin(_open_ring_tube(30, [0.0, 0.1, 0.2], [0.05, 0.05, 0.05]), [0.7, 0.3])
    fine = _with_uniform_skin(
        _open_ring_tube(30 * ratio, [0.203, 0.25, 0.30], [0.052, 0.051, 0.05], phase_rad=0.17, point_id_base=5000),
        [1.0, 0.0],
    )
    synced, _ = mesh.seam_sync(coarse, fine)

    report = mesh.seam_check(coarse, synced, check_subd=True)
    assert report["compatible"] is True, report["issues"]
    assert report["counts"] == [30, 30 * ratio]
    assert report["position_gap_m"] < 1e-5
    assert report["subd_gap_m"] < 1e-5
    assert report["normal_angle_deg"] < 1e-2
    assert report["skin"]["max_weight_diff"] < 1e-6
    assert report["welded_boundary_loops"] == 2
    coarse_ids, fine_ids = report["matched_order"]
    pos_c = dict(zip(coarse.point["id"].tolist(), coarse.point["position"], strict=True))
    pos_f = dict(zip(synced.point["id"].tolist(), synced.point["position"], strict=True))
    for cid, fid in zip(coarse_ids, fine_ids[::ratio], strict=True):
        assert np.linalg.norm(pos_c[cid] - pos_f[fid]) < 5e-4

    swapped = mesh.seam_check(synced, coarse, check_subd=True)
    assert swapped["compatible"] is True, swapped["issues"]
    assert swapped["counts"] == [30 * ratio, 30]
    assert swapped["position_gap_m"] == report["position_gap_m"]


def test_seam_check_at_subdivision_parity_reports_each_defect() -> None:
    coarse = _with_uniform_skin(_open_ring_tube(30, [0.0, 0.1, 0.2], [0.05, 0.05, 0.05]), [0.7, 0.3])
    fine = _with_uniform_skin(_open_ring_tube(120, [0.203, 0.3], [0.05, 0.05], point_id_base=5000), [1.0, 0.0])
    synced, _ = mesh.seam_sync(coarse, fine)

    torn_pos = synced.point["position"].copy()
    torn_pos[1, 1] += np.float32(0.001)
    torn = mesh.seam_check(coarse, synced.replace(point={"position": torn_pos}), check_subd=True)
    assert torn["compatible"] is False
    assert torn["position_gap_m"] == pytest.approx(0.001, rel=1e-2)
    assert torn["subd_gap_m"] == pytest.approx(0.001, rel=1e-2)

    skin = mesh.seam_check(coarse, synced.replace(point={"skin_weight": fine.point["skin_weight"]}))
    assert skin["compatible"] is False
    assert skin["skin"]["max_weight_diff"] == pytest.approx(0.3, abs=1e-6)

    normals = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(synced.corner["point"]), 1))
    tilted = mesh.seam_check(coarse, synced.replace(corner={"normal": normals}))
    assert tilted["compatible"] is False
    assert tilted["normal_angle_deg"] == pytest.approx(90.0, abs=1e-2)

    inside_out = synced.corner["point"].reshape(-1, 4)[:, ::-1].reshape(-1)
    flipped = mesh.seam_check(coarse, synced.replace(corner={"point": inside_out}))
    assert any("reversed face winding" in issue for issue in flipped["issues"])

    loops = mesh.seam_check(coarse, synced, expected_open_loops=1)
    assert any("welded boundary loops mismatch" in issue for issue in loops["issues"])

    uneven = mesh.seam_check(coarse, _open_ring_tube(47, [0.2, 0.3], [0.05, 0.05]), check_subd=True)
    assert uneven["compatible"] is False
    assert any("vertex count mismatch: 30 vs 47" in issue for issue in uneven["issues"])
    assert uneven["subd_gap_m"] is None


@pytest.mark.parametrize(("segs", "residual"), [(30, 3.0), (60, 2.0), (120, 1.0), (240, 0.0)])
def test_seam_sync_carries_corner_sharpness_onto_the_seam(segs: int, residual: float) -> None:
    sharp_row, stale_row, interior_row = 60, 5, segs + 3
    source = _with_corner_sharpness(_open_ring_tube(30, [0.0, 0.1, 0.2], [0.05, 0.05, 0.05]), {sharp_row: 3.0})
    target = _with_corner_sharpness(
        _open_ring_tube(segs, [0.203, 0.25, 0.30], [0.05, 0.05, 0.05], point_id_base=5000),
        {stale_row: 2.0, interior_row: 1.5},
    )
    synced, report = mesh.seam_sync(source, target)

    expected = np.zeros(len(target.point["position"]), dtype=np.float32)
    expected[0] = residual
    expected[interior_row] = 1.5
    np.testing.assert_array_equal(synced.point["corner_sharpness"], expected)
    assert report["corner_sharpness_synced"] == (2 if residual else 1)
    check = mesh.seam_check(source, synced, check_subd=True)
    assert check["compatible"] is True, check["issues"]
    assert check["position_gap_m"] < 1e-5
    assert check["subd_gap_m"] < 1e-5

    # The sharp corner really bends the curve: the smooth curve misses it by more than the tolerance.
    smooth = mesh.seam_check(_with_corner_sharpness(source, {}), synced, check_subd=True)
    assert smooth["compatible"] is False
    assert smooth["subd_gap_m"] > 1e-5


def test_seam_sync_corner_sharpness_leaves_unsharpened_meshes_alone() -> None:
    source = _open_ring_tube(30, [0.0, 0.1], [0.05, 0.05])
    target = _open_ring_tube(30, [0.103, 0.2], [0.05, 0.05], point_id_base=5000)
    synced, report = mesh.seam_sync(source, target)
    assert "corner_sharpness" not in synced.point
    assert report["corner_sharpness_synced"] == 0

    sharp_target = _with_corner_sharpness(target, {5: 2.0})
    cleared, report = mesh.seam_sync(source, sharp_target)
    assert not cleared.point["corner_sharpness"].any()
    assert report["corner_sharpness_synced"] == 1
    kept, _ = mesh.seam_sync(source, sharp_target, sync_position=False)
    np.testing.assert_array_equal(kept.point["corner_sharpness"], sharp_target.point["corner_sharpness"])


@pytest.mark.parametrize("ratio", [2, 4, 8])
def test_seam_limit_curve_matches_subdivision_with_fractional_corners_and_creases(ratio: int) -> None:
    # Rows 24..35 are the top ring; the crease (13, 25) runs from the middle ring onto the seam.
    source = _with_corner_sharpness(
        _open_ring_tube(12, [0.0, 0.1, 0.2], [0.05, 0.05, 0.05]), {24: 0.4, 27: 1.7, 28: 3.0, 32: 1.0}
    ).replace(
        edge={"point": np.array([[13, 25], [30, 31]], dtype=np.uint32), "crease": np.array([2.3, 3.0], np.float32)}
    )
    synced, _ = mesh.seam_sync(source, _open_ring_tube(12 * ratio, [0.203, 0.3], [0.05, 0.05], point_id_base=5000))
    report = mesh.seam_check(source, synced, check_subd=True)
    assert report["compatible"] is True, report["issues"]
    assert report["subd_gap_m"] < 1e-7


def _with_crease(geometry: kata.Geometry, rows: tuple[int, int], sharpness: float) -> kata.Geometry:
    return geometry.replace(
        edge={"point": np.array([rows], dtype=np.uint32), "crease": np.array([sharpness], dtype=np.float32)}
    )


@pytest.mark.parametrize("sharpness", [10.0, float("inf")])
@pytest.mark.parametrize("ratio", [1, 2, 3, 4])
def test_seam_curve_passes_through_a_hard_corner_that_never_decays(sharpness: float, ratio: int) -> None:
    source = _with_corner_sharpness(_open_ring_tube(12, [0.0, 0.1], [0.05, 0.05]), {12: sharpness})
    target = _open_ring_tube(12 * ratio, [0.103, 0.2], [0.05, 0.05], point_id_base=5000)
    synced, _ = mesh.seam_sync(source, target)
    np.testing.assert_array_equal(synced.point["position"][0], source.point["position"][12])
    assert np.isfinite(synced.point["position"]).all()
    # 3 is no power of two, so that target keeps its own (absent) sharpness.
    assert synced.point.get("corner_sharpness", np.zeros(1))[0] == (0.0 if ratio == 3 else sharpness)
    report = mesh.seam_check(source, synced)
    assert report["compatible"] is True, report["issues"]

    # The subdivision kernel has no hard corners, and says so instead of measuring another surface.
    refused = mesh.seam_check(source, synced, check_subd=True)
    assert refused["subd_gap_m"] is None
    assert any("sharpness must be in 0..=3" in issue for issue in refused["issues"])


def test_limit_stencils_of_hard_corners_match_endless_refinement() -> None:
    count, depth = 7, 12
    points = np.random.default_rng(3).normal(size=(count, 3))
    hard = {0, 3, 4}
    fine = points
    for level in range(depth):
        prev, following = np.roll(fine, 1, axis=0), np.roll(fine, -1, axis=0)
        vertices = 0.75 * fine + 0.125 * (prev + following)
        for k in hard:
            vertices[k << level] = fine[k << level]
        fine = np.stack([vertices, 0.5 * (fine + following)], axis=1).reshape(-1, 3)

    params = np.arange(count * 8) / 8
    sharpness = np.array([np.inf if k in hard else 0.0 for k in range(count)])
    sharpness[4] = 10.0
    stencils = seam_curve.limit_stencils(range(count), sharpness, params)
    np.testing.assert_allclose(seam_curve.eval_stencils(points, stencils), fine[:: 2**depth // 8], atol=1e-6)
    assert [stencils[8 * k] for k in sorted(hard)] == [[(k, 1.0)] for k in sorted(hard)]
    for stencil in stencils:
        assert sum(weight for _, weight in stencil) == pytest.approx(1.0, abs=1e-12)
        assert all(weight > 0.0 for _, weight in stencil)

    # Hard and semi-sharp corners mix: refining for the semi-sharp one keeps the hard one in place.
    sharpness[1] = 2.5
    mixed = seam_curve.limit_stencils(range(count), sharpness, params)
    assert mixed[0] == [(0, 1.0)]


@pytest.mark.parametrize("sharpness", [float("nan"), -2.0, float("-inf")])
@pytest.mark.parametrize("segs", [12, 24])
def test_seam_functions_refuse_invalid_sharpness(sharpness: float, segs: int) -> None:
    smooth = _open_ring_tube(12, [0.0, 0.1], [0.05, 0.05])
    target = _open_ring_tube(segs, [0.103, 0.2], [0.05, 0.05], point_id_base=5000)
    corner = _with_corner_sharpness(smooth, {12: sharpness})
    with pytest.raises(ValueError, match="corner_sharpness must be 0 or greater"):
        mesh.seam_sync(corner, target)
    # Row 1 to 13 ends on the seam.
    with pytest.raises(ValueError, match="crease must be 0 or greater"):
        mesh.seam_sync(_with_crease(smooth, (1, 13), sharpness), target)
    with pytest.raises(ValueError, match="sharpness must be 0 or greater"):
        seam_curve.limit_stencils(range(4), np.array([0.0, sharpness, 0.0, 0.0]), np.arange(4.0))
    if segs != 12:
        with pytest.raises(ValueError, match="corner_sharpness must be 0 or greater"):
            mesh.seam_check(corner, target)


@pytest.mark.parametrize(("segs", "residual"), [(12, 3.0), (24, 2.0)])
def test_seam_sync_carries_a_crease_ending_on_the_seam_as_corner_sharpness(segs: int, residual: float) -> None:
    source = _with_crease(_open_ring_tube(12, [0.0, 0.1, 0.2], [0.05, 0.05, 0.05]), (13, 25), 3.0)
    target = _open_ring_tube(segs, [0.203, 0.25, 0.30], [0.05, 0.05, 0.05], point_id_base=5000)
    synced, report = mesh.seam_sync(source, target)
    assert np.flatnonzero(synced.point["corner_sharpness"]).tolist() == [segs // 12]
    assert synced.point["corner_sharpness"][segs // 12] == residual
    assert report["corner_sharpness_synced"] == 1
    check = mesh.seam_check(source, synced, check_subd=True)
    assert check["compatible"] is True, check["issues"]
    assert check["subd_gap_m"] < 1e-6


def test_seam_sync_keeps_target_sharpness_without_a_matching_subdivision_level() -> None:
    source = _with_corner_sharpness(_open_ring_tube(30, [0.0, 0.1, 0.2], [0.05, 0.05, 0.05]), {60: 3.0})
    target = _open_ring_tube(90, [0.203, 0.25, 0.30], [0.05, 0.05, 0.05], point_id_base=5000)
    synced, report = mesh.seam_sync(source, target)
    assert "corner_sharpness" not in synced.point
    assert report["corner_sharpness_synced"] == 0
    check = mesh.seam_check(source, synced, check_subd=True)
    assert check["compatible"] is True, check["issues"]

    own = _with_corner_sharpness(target, {5: 2.0})
    kept, _ = mesh.seam_sync(source, own)
    np.testing.assert_array_equal(kept.point["corner_sharpness"], own.point["corner_sharpness"])


def test_seam_check_at_parity_reports_seam_loops_that_subdivision_cannot_follow() -> None:
    fine = _open_ring_tube(24, [0.2, 0.3], [0.05, 0.05], point_id_base=5000)
    tube = _open_ring_tube(12, [0.0, 0.1, 0.2], [0.05, 0.05, 0.05], point_id_base=0)

    corners = np.concatenate([tube.corner["point"], np.arange(12), np.arange(24, 36)[::-1]])
    closed = kata.Geometry.polygons(tube.point["position"], corners, [4] * 24 + [12, 12])
    top = closed.point["id"][24:36].tolist()
    report = mesh.seam_check(closed, fine, loop_a=top, check_subd=True)
    assert report["compatible"] is False
    assert report["subd_gap_m"] is None
    assert "subd evaluated mesh has no open boundary loop" in report["issues"]

    report = mesh.seam_check(tube, fine, loop_a=list(range(24, 36, 2)), check_subd=True)
    assert report["compatible"] is False
    assert report["counts"] == [6, 24]
    assert report["subd_gap_m"] is None
    assert any("subd boundary loop count mismatch: 48 at level 2, expected 24" in issue for issue in report["issues"])

    report = mesh.seam_check(tube, fine, loop_a=list(range(12, 24)), check_subd=True)
    assert report["compatible"] is False
    assert report["subd_gap_m"] is None
    assert "seam loop vertices are not on one subd boundary loop" in report["issues"]


@pytest.mark.parametrize("segs", [6, 30])
def test_seam_check_at_odd_parity_measures_cage_vertices_not_midpoints(segs: int) -> None:
    coarse = _open_ring_tube(segs, [0.0, 0.1], [0.05, 0.05])
    # Every third fine vertex sits 0.3 of an edge past its cage vertex, nearer to the edge midpoint.
    params = (np.arange(segs)[:, None] + np.array([0.3, 1 / 3, 2 / 3])).ravel()
    seam = coarse.point["position"][segs:].astype(np.float64)
    curve = seam_curve.eval_stencils(seam, seam_curve.limit_stencils(range(segs), np.zeros(segs), params))
    fine = _open_ring_tube(3 * segs, [0.1, 0.2], [0.05, 0.05], point_id_base=5000)
    positions = fine.point["position"].copy()
    positions[: 3 * segs] = curve
    report = mesh.seam_check(coarse, fine.replace(point={"position": positions}), check_subd=True)

    vertices = seam_curve.eval_stencils(
        seam, seam_curve.limit_stencils(range(segs), np.zeros(segs), np.arange(segs, dtype=np.float64))
    )
    expected = np.linalg.norm(curve[::3] - vertices, axis=1).max()
    assert report["subd_gap_m"] == pytest.approx(expected, rel=1e-4)
    assert report["compatible"] is False


def test_seam_sync_widens_skin_columns_and_ignores_nan_unused_slots() -> None:
    segs = 8
    source_base = _open_ring_tube(segs, [0.0, 0.1], [0.05, 0.05], point_id_base=100)
    target_base = _open_ring_tube(segs, [0.1, 0.2], [0.05, 0.05], point_id_base=300)
    n_s = len(source_base.point["position"])
    n_t = len(target_base.point["position"])

    # 1. Source with 4 active joints -> Target with width-1 (2D and 1D) skin columns must widen to 4 without truncation.
    source_w4 = source_base.replace(
        point={
            "skin_joint": np.tile([0, 1, 2, 3], (n_s, 1)).astype(np.uint16),
            "skin_weight": np.tile([0.4, 0.3, 0.2, 0.1], (n_s, 1)).astype(np.float32),
        },
        whole={"joints": ("j0", "j1", "j2", "j3")},
    )
    target_w1_2d = target_base.replace(
        point={
            "skin_joint": np.zeros((n_t, 1), dtype=np.uint16),
            "skin_weight": np.ones((n_t, 1), dtype=np.float32),
        },
        whole={"joints": ("head",)},
    )
    synced_2d, _ = mesh.seam_sync(source_w4, target_w1_2d, transition_rings=0)
    assert synced_2d.point["skin_joint"].shape == (n_t, 4)
    assert synced_2d.point["skin_weight"].shape == (n_t, 4)
    check_2d = mesh.seam_check(source_w4, synced_2d)
    assert check_2d["skin"] is not None
    assert check_2d["skin"]["matched"] is True
    assert check_2d["skin"]["max_weight_diff"] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(synced_2d.point["skin_weight"].sum(axis=1), 1.0, atol=1e-6)

    target_w1_1d = target_base.replace(
        point={
            "skin_joint": np.zeros(n_t, dtype=np.uint16),
            "skin_weight": np.ones(n_t, dtype=np.float32),
        },
        whole={"joints": ("head",)},
    )
    synced_1d, _ = mesh.seam_sync(source_w4, target_w1_1d, transition_rings=0)
    assert synced_1d.point["skin_joint"].shape == (n_t, 4)
    check_1d = mesh.seam_check(source_w4, synced_1d)
    assert check_1d["skin"] is not None
    assert check_1d["skin"]["matched"] is True

    # 2. Source with 6 active joints (width 8, including a NaN unused slot with bad joint index) -> width-4 target.
    src_j8 = np.tile([0, 1, 2, 3, 4, 5, 99, 0], (n_s, 1)).astype(np.uint16)
    src_w8 = np.tile([0.25, 0.20, 0.18, 0.15, 0.12, 0.10, np.nan, 0.0], (n_s, 1)).astype(np.float32)
    source_w8 = source_base.replace(
        point={"skin_joint": src_j8, "skin_weight": src_w8},
        whole={"joints": ("j0", "j1", "j2", "j3", "j4", "j5")},
    )
    target_w4 = target_base.replace(
        point={
            "skin_joint": np.tile([0, 0, 0, 0], (n_t, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (n_t, 1)).astype(np.float32),
        },
        whole={"joints": ("head",)},
    )
    synced_w8, rep_w8 = mesh.seam_sync(source_w8, target_w4, transition_rings=0)
    assert rep_w8["skin_rows_synced"] == segs
    assert synced_w8.point["skin_joint"].shape == (n_t, 6)
    assert synced_w8.whole["joints"] == ("head", "j0", "j1", "j2", "j3", "j4", "j5")
    np.testing.assert_allclose(synced_w8.point["skin_weight"].sum(axis=1), 1.0, atol=1e-6)
    assert bool(np.isfinite(synced_w8.point["skin_weight"]).all())


def test_set_landmarks_tells_how_far_it_reached_and_refuses_what_is_no_place() -> None:
    g = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [9, 9, 9]], [[0, 1, 2, 3]], 4, point_ids=[10, 20, 30, 40, 50]
    ).replace(whole={"landmarks": {"old": {"face": 0, "triangle": 0, "barycentric": [1, 0, 0]}}})
    named, report = mesh.set_landmarks(g, points={"last": 40, "near": [0.75, 0.25, 0.125], "far": [1.0, 0.0, 5.0]})
    marks = named.whole["landmarks"]
    assert set(marks) == {"old", "last", "near", "far"}
    # Point 40 is the third corner of the second triangle of its quad.
    assert (marks["last"]["triangle"], marks["last"]["barycentric"]) == (1, (0.0, 0.0, 1.0))
    assert report["distance_m"] == pytest.approx({"near": 0.125, "far": 5.0})
    (line,) = report["warnings"]
    assert "landmark far is 5000.0 mm" in line
    second = mesh.set_landmarks(g, points={"a": 20})[0].whole["landmarks"]["a"]
    assert (second["triangle"], second["barycentric"]) == (0, (0.0, 1.0, 0.0))
    for wrong, told in {
        99: "landmark 'a': point 99 is not in this geometry",
        50: "landmark 'a': point 50 is on no face",
        (0.0, float("nan"), 0.0): "landmark 'a' needs a stable point ID or three finite coordinates",
        (0.0, 1.0): "landmark 'a' needs",
    }.items():
        with pytest.raises(ValueError, match=told):
            mesh.set_landmarks(g, points={"a": wrong})


def test_flip_faces_turns_winding_normals_and_landmarks_and_back() -> None:
    cube = kata.Geometry.polygons(
        [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)],
        [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]],
        4,
    )
    marks = {"tip": {"face": 0, "triangle": 1, "barycentric": [0.2, 0.3, 0.5]}}
    cube = shading.recompute_normals(cube).replace(
        corner={"uv": np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (6, 1)), "tangent": np.tile([1.0, 0, 0, 1], (24, 1))},
        point={"outline_normal": mesh.vertex_normals(cube)},
        whole={"landmarks": marks},
    )
    over, report = mesh.flip_faces(cube)
    assert report == {"warnings": [], "faces": 6}
    np.testing.assert_allclose(mesh.vertex_normals(over), -mesh.vertex_normals(cube), atol=1e-6)
    np.testing.assert_allclose(over.corner["normal"], shading.recompute_normals(over).corner["normal"], atol=1e-6)
    np.testing.assert_allclose(over.point["outline_normal"], -cube.point["outline_normal"])
    assert (over.corner["tangent"][:, 3] == -1).all()
    # Every corner keeps the texture coordinates of its point.
    uv = {(p, *c) for p, c in zip(cube.corner["point"].tolist(), cube.corner["uv"].tolist(), strict=True)}
    assert uv == {(p, *c) for p, c in zip(over.corner["point"].tolist(), over.corner["uv"].tolist(), strict=True)}

    def at(g: kata.Geometry) -> NDArray[Any]:
        mark = g.whole["landmarks"]["tip"]
        k = mark["triangle"]
        corners = g.point["position"][g.corner["point"][[0, k + 1, k + 2]]]
        return np.asarray(np.array(mark["barycentric"]) @ corners)

    np.testing.assert_allclose(at(over), at(cube), atol=1e-6)
    again, _ = mesh.flip_faces(over)
    for level in ("point", "corner"):
        for name, column in getattr(cube, level).items():
            np.testing.assert_allclose(getattr(again, level)[name], column, atol=1e-6)


def test_flip_faces_turns_a_named_piece_and_leaves_the_rest() -> None:
    sheet = kata.Geometry.polygons([[x, y, 0] for y in range(2) for x in range(3)], [[0, 1, 4, 3], [1, 2, 5, 4]], 4)
    sheet, _ = mesh.tag_region(shading.recompute_normals(sheet), "wrong", faces=[1])
    out, report = mesh.flip_faces(sheet, faces="wrong")
    assert report == {"warnings": [], "faces": 1}
    assert out.corner["point"].tolist() == [0, 1, 4, 3, 1, 4, 5, 2]
    assert out.corner["normal"][:, 2].tolist() == [1] * 4 + [-1] * 4


def test_flip_faces_turns_what_has_a_sign_at_points_of_turned_faces_only() -> None:
    sheet = kata.Geometry.polygons([[x, y, 0] for y in range(2) for x in range(4)], [[0, 1, 5, 4], [2, 3, 7, 6]], 4)
    up = np.tile(np.array([0, 0, 1], np.float32), (8, 1))
    sheet = sheet.replace(point={"normal": up, "mean_curvature": np.ones(8, np.float32)})
    out, _ = mesh.flip_faces(sheet, faces=[1])
    turned = [1, 1, -1, -1] * 2
    assert out.point["normal"][:, 2].tolist() == turned
    assert out.point["mean_curvature"].tolist() == turned
    # Points 1 and 5 are now shared with a face that did not turn, and have no side of their own.
    joined = kata.Geometry.polygons(sheet.point["position"], [[0, 1, 5, 4], [1, 2, 6, 5]], 4)
    out, _ = mesh.flip_faces(joined.replace(point={"normal": up}), faces=[1])
    assert out.point["normal"][:, 2].tolist() == [1, 1, -1, 1, 1, 1, -1, 1]
    with pytest.raises(ValueError, match="needs a geometry with faces"):
        mesh.flip_faces(kata.Geometry(point={"id": np.arange(2, dtype=np.uint64), "position": np.zeros((2, 3))}))


ARM = [("arm.L", [0.1, 0.0, 0.0]), ("hand.L", [0.4, 0.1, 0.0]), ("tip.L", [0.6, 0.1, 0.1])]


def _sleeve() -> tuple[kata.Geometry, kata.Skeleton, kata.Data]:
    chain = rig.twist_chain(rig.append_chains(chains=[ARM]), "arm.L", "hand.L")
    skeleton, drivers = chain["skeleton"], chain["drivers"]
    g = kata.Geometry.polygons(
        [[x, y, 0.1 * x] for x in (0.1, 0.3, 0.5) for y in (0, 0.1)], [0, 1, 3, 2, 2, 3, 5, 4], 4
    )
    skin = {"skin_joint": [[0, 1], [0, 2], [3, 1], [4, 1], [1, 2], [2, 1]], "skin_weight": [[0.75, 0.25]] * 6}
    g = g.replace(point={**skin, "morph/fist.L": np.eye(6, 3) * 0.02}, whole={"joints": skeleton.names})
    return g, skeleton, drivers


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_the_mirrored_part_skeleton_and_drivers_belong_together(axis: str) -> None:
    g, skeleton, drivers = _sleeve()
    right, right_rig, right_drivers = (mesh.mirror(value, axis=axis)[0] for value in (g, skeleton, drivers))
    assert right_rig.names == right.whole["joints"] == ("arm.R", "hand.R", "tip.R", "twist.arm.R.01", "twist.arm.R.02")
    turn = np.array([0.3, 0.8, -0.5])
    flip = np.where(np.arange(3) == "xyz".index(axis), 1.0, -1.0)
    posed = rig.pose_skeleton(skeleton, turns={"hand.L": {"axis": turn, "degrees": 70}}, drivers=drivers)
    ours = rig.pose_skeleton(right_rig, turns={"hand.R": {"axis": turn * flip, "degrees": 70}}, drivers=right_drivers)
    np.testing.assert_allclose(
        rig.world_matrices(mesh.mirror(posed, axis=axis)[0]), rig.world_matrices(ours), atol=1e-6
    )
    np.testing.assert_allclose(np.linalg.det(rig.world_matrices(ours)[:, :3, :3]), 1, atol=1e-5)
    moved = skin.pose_skin(right, ours, morphs={"fist.R": 1.0})
    wanted = mesh.mirror(skin.pose_skin(g, posed, morphs={"fist.L": 1.0}), axis=axis)[0]
    np.testing.assert_allclose(moved.point["position"], wanted.point["position"], atol=1e-6)
    assert np.abs(wanted.point["position"] - right.point["position"]).max() > 0.05
    for before, after in ((skeleton, right_rig), (drivers, right_drivers), (g, right)):
        back = mesh.mirror(after, axis=axis)[0]
        assert value_digest(back) == value_digest(before)


def test_mirror_can_leave_names_and_takes_no_other_data() -> None:
    g, skeleton, drivers = _sleeve()
    assert mesh.mirror(skeleton, swap_sides=False)[0].names == skeleton.names
    assert mesh.mirror(drivers, swap_sides=False)[0] is drivers
    assert "morph/fist.L" in mesh.mirror(g, swap_sides=False)[0].point
    assert [name for name in mesh.mirror(g)[0].point if name.startswith("morph/")] == ["morph/fist.R"]
    with pytest.raises(ValueError, match="pose one side and mirror"):
        mesh.mirror(kata.Data({"joints": {"hand.L": {"axis": [1, 0, 0], "degrees": 5}}}))
    with pytest.raises(ValueError, match=r"'axis'.*one of .*got 'w'"):
        mesh.mirror(skeleton, axis="w")


def test_mirrored_morphs_of_two_sides_change_places() -> None:
    g = kata.Geometry.polygons([[1, 0, 0], [2, 0, 0], [1, 1, 0]], [0, 1, 2]).replace(
        point={"morph/brow.L": [[1, 0, 0]] * 3, "morph/brow.R": [[0, 1, 0]] * 3}
    )
    out = mesh.mirror(g)[0]
    assert out.point["morph/brow.R"][0].tolist() == [-1, 0, 0]
    assert out.point["morph/brow.L"][0].tolist() == [0, 1, 0]


def test_mirror_says_how_many_names_changed_and_when_none_did() -> None:
    g, skeleton, drivers = _sleeve()
    assert [mesh.mirror(value)[1] for value in (g, skeleton, drivers)] == [
        {"warnings": [], "renamed": 6},
        {"warnings": [], "renamed": 5},
        {"warnings": [], "renamed": 2},
    ]
    assert mesh.mirror(g, swap_sides=False)[1] == {"warnings": [], "renamed": 0}
    assert mesh.mirror(g.replace(point={"morph/fist.L": None}, whole={"joints": None}))[1] == {
        "warnings": [],
        "renamed": 0,
    }


def test_mirror_tells_of_names_that_look_like_a_side_and_of_no_others() -> None:
    odd = ["handL", "arm:R", "lf_arm", "左手", "toe.L2"]
    plain = ["spine", "upright", "handedness", "bright.eye", "Lip", "rim", "chest"]
    skeleton = rig.append_chains(chains=[[(name, [0, y, 0]) for y, name in enumerate([*plain, *odd, "hand.L"])]])
    _, report = mesh.mirror(skeleton)
    assert report["renamed"] == 1
    assert str(odd) in report["warnings"][0]
    assert mesh.mirror(rig.prune_joints(skeleton, keep=plain))[1] == {"warnings": [], "renamed": 0}


@pytest.mark.parametrize(
    ("left", "right"),
    [("Bip001 L Hand", "Bip001 R Hand"), ("L Hand", "R Hand"), ("hand L", "hand R"), ("J_Bip_L_Hand", "J_Bip_R_Hand")],
)
def test_a_side_set_off_by_spaces_is_a_side(left: str, right: str) -> None:
    skeleton = rig.append_chains(chains=[[(left, [1, 0, 0])]])
    there = mesh.mirror(skeleton)[0]
    assert there.names == (right,)
    assert mesh.mirror(there)[0].names == (left,)


def _rhythm_boundary(heights: list[float]) -> kata.Geometry:
    positions = [[x, y, 0] for x, y in enumerate(heights)]
    positions += [[x, -2, 0] for x in range(len(heights))]
    n = len(heights)
    quads = [[i + n, i + n + 1, i + 1, i] for i in range(n - 1)]
    return kata.Geometry.polygons(positions, quads, 4, point_ids=np.arange(100, 100 + 2 * n))


def test_repetition_boundary_distinguishes_uniform_and_staggered_extrema() -> None:
    axes = ([0, 2, 0], [3, 0, 0])
    uniform = mesh.repetition_report(_rhythm_boundary([0, 2, 0, 2, 0, 2, 0]), axes=axes)["boundary"]
    staggered = mesh.repetition_report(_rhythm_boundary([0, 2, 0.5, 3, 0, 2, 0]), axes=axes)["boundary"]
    assert uniform["axes"] == [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    assert uniform["tips"]["spread"] == 0.0
    assert uniform["tips"]["pitches"] == [2.0, 2.0]
    assert uniform["notches"]["spread"] == 0.0
    assert staggered["tips"]["spread"] == 1.0
    assert staggered["notches"]["spread"] == 0.5
    assert [tip["point_ids"] for tip in staggered["tips"]["extrema"]] == [[101], [103], [105]]
    assert [tip["median_deviation"] for tip in staggered["tips"]["extrema"]] == [0.0, 1.0, 0.0]


def test_repetition_boundary_groups_full_plateaus_and_preserves_clipped_ids() -> None:
    g = _rhythm_boundary([0, 2, 2.01, 2.02, 0, 2, 2, 0])
    axes = ([0, 1, 0], [1, 0, 0])
    section = mesh.repetition_report(g, axes=axes, band=(0.5, 3.0), flat_eps=0.025)["boundary"]
    tips = section["tips"]["extrema"]
    assert [tip["point_ids"] for tip in tips] == [[101, 102, 103], [105, 106]]
    assert [tip["across_interval"] for tip in tips] == [[1.0, 3.0], [5.0, 6.0]]
    assert section["notches"]["along_range"] is None
    assert any(set(run["samples"][0]["point_ids"]) == {100, 101} for run in section["runs"])
    clipped = mesh.repetition_report(g, axes=axes, band=(0.5, 1.0))["boundary"]
    assert clipped["tips"]["extrema"] == []


def test_repetition_tracks_arc_sampling_and_asymmetric_mirror() -> None:
    g = kata.Geometry(
        point={
            "id": [90, 93, 94, 30, 31, 39],
            "position": [[-1, 0, 0], [-1, 0.5, 0], [-1, 2, 0], [2, 0, 0], [2, 1, 0], [2, 2, 0]],
            "curve_width": [0, 0.5, 2, 0, 0, 0],
        }
    )
    output = mesh.repetition_report(
        g, tracks={"left": [90, 93, 94], "right": [30, 31, 39]}, samples=5, mirror_plane=([1, 0, 0], 0.0)
    )["tracks"]
    left = output["tracks"]["left"]
    assert left["centers"] == [[-1.0, y, 0.0] for y in (0.0, 0.5, 1.0, 1.5, 2.0)]
    assert left["profiles"]["width"]["peak"] == {"value": 2.0, "stations": [1.0]}
    assert left["profiles"]["bow"]["values"] == [None] * 5
    assert left["profiles"]["support_gap"]["peak"] == {"value": None, "stations": []}
    assert left["profiles"]["turn_deg"]["values"] == [None, 0.0, 0.0, 0.0, None]
    assert left["profiles"]["turn_deg"]["peak"]["stations"] == [0.25, 0.5, 0.75]
    pair = output["pairs"][0]
    assert pair["mirror_rms_m"] == 1.0
    assert pair["profiles"]["width"]["raw_rms"] == pytest.approx(np.sqrt(1.5))
    assert pair["profiles"]["width"]["normalized_rms"] == pytest.approx(np.sqrt(1.5) / 2.0)
    assert pair["profiles"]["turn_deg"] == {"raw_rms": 0.0, "scale": 0.0, "normalized_rms": 0.0}
    assert pair["profiles"]["bow"]["raw_rms"] is None


def test_repetition_patch_width_bow_and_support_gap() -> None:
    g = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 1], [2, 0, 0], [0, 2, 0], [1, 2, 1], [2, 2, 0]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
    )
    g, _ = mesh.tag_region(g, "panel", faces=[0, 1])
    g, _ = mesh.tag_region(g, "panel/root", line=[0, 1, 2])
    support = kata.Geometry.polygons([[-1, -1, -1], [3, -1, -1], [3, 3, -1], [-1, 3, -1]], [[0, 1, 2, 3]], 4)
    result = mesh.repetition_report(
        g, tracks={"patch": "panel", "direct": [[0, 1, 2], [3, 4, 5]]}, support=support, samples=3
    )["tracks"]
    patch = result["tracks"]["patch"]
    assert patch["point_ids"] == [[0, 1, 2], [3, 4, 5]]
    assert patch["profiles"]["width"]["values"] == pytest.approx([2 * np.sqrt(2)] * 3)
    assert patch["profiles"]["bow"]["values"] == [1.0] * 3
    assert patch["profiles"]["support_gap"]["values"] == pytest.approx([1.0] * 3)
    assert result["pairs"][0]["profiles"]["width"]["normalized_rms"] == 0.0


def test_repetition_keeps_overlapping_boundary_runs_separate() -> None:
    g = _rhythm_boundary([0, 2, 0, 2, 0])
    vertices = g.point["position"]
    quads = g.corner["point"].reshape(-1, 4)
    doubled = kata.Geometry.polygons(
        np.concatenate([vertices, vertices + np.array([0.0, 0.0, 1.0])]),
        np.concatenate([quads, quads + len(vertices)]),
        4,
    )
    boundary = mesh.repetition_report(doubled, axes=([0, 1, 0], [1, 0, 0]))["boundary"]
    assert [len(run["tips"]) for run in boundary["runs"] if run["tips"]] == [2, 2]
    assert boundary["tips"]["pitches"] == [2.0, 2.0]


def test_repetition_inclusive_band_keeps_unclipped_extrema_and_serializes_numpy_scalars() -> None:
    axes = ([0, 1, 0], [1, 0, 0])
    even = _rhythm_boundary([0, 2, 0, 2, 0, 2, 0])
    bounds: Any = (np.float32(0.0), np.float32(2.0))
    eps_zero: Any = np.float32(0.0)
    exact = mesh.repetition_report(even, axes=axes, band=bounds, flat_eps=eps_zero)["boundary"]
    assert [tip["point_ids"] for tip in exact["tips"]["extrema"]] == [[101], [103], [105]]
    assert [notch["point_ids"] for notch in exact["notches"]["extrema"]] == [[102], [104]]

    mixed = _rhythm_boundary([0, 2, 0, 3, 0, 2, 0])
    clipped = mesh.repetition_report(mixed, axes=axes, band=(-0.5, 2.0))["boundary"]
    assert [tip["point_ids"] for tip in clipped["tips"]["extrema"]] == [[101], [105]]
    assert [notch["point_ids"] for notch in clipped["notches"]["extrema"]] == [[102], [104]]

    tracks_geom = kata.Geometry(
        point={
            "id": [1, 2, 3, 4],
            "position": np.array([[-1, 0, 0], [-1, 1, 0], [1, 0, 0], [1, 1, 0]], dtype=np.float32),
        }
    )
    band_f32: Any = (np.float32(0.0), np.float32(1.0))
    eps_f32: Any = np.float32(1e-4)
    report = mesh.repetition_report(
        tracks_geom,
        axes=axes,
        band=band_f32,
        flat_eps=eps_f32,
        tracks={"a": [1, 2], "b": [3, 4]},
        samples=3,
        mirror_plane=([1, 0, 0], tracks_geom.point["position"][0, 1]),
    )
    encoded = json.dumps(report)
    assert isinstance(encoded, str)


def test_mesh_domain_selectors_landmarks_extract_repetition_and_specs() -> None:
    # 1. set_landmarks: copy face-interior landmark, resolve single-point name & Selector, catch ambiguity.
    g = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        [[0, 1, 2], [0, 2, 3]],
        point_ids=[10, 20, 30, 40],
        face_ids=[1, 2],
    ).replace(
        face={"region/tri0": [True, False], "region/tri1": [False, True]},
        edge={
            "point": np.array([[0, 1], [1, 2], [2, 3]], dtype=np.uint32),
            "region/e0": [True, False, False],
            "region/e1": [False, True, False],
        },
        whole={"landmarks": {"mid": {"face": 1, "triangle": 0, "barycentric": [0.2, 0.3, 0.5]}}},
    )
    updated, _ = mesh.set_landmarks(
        g,
        points={
            "mid_copy": "mid",
            "corner": {"intersect": ["e0", "e1"]},
            "shared": {"intersect": ["tri0", "tri1"], "exclude": [10]},
        },
    )
    assert updated.whole["landmarks"]["mid_copy"] == updated.whole["landmarks"]["mid"]
    assert updated.whole["landmarks"]["corner"] == {"face": 1, "triangle": 0, "barycentric": (0.0, 1.0, 0.0)}
    assert updated.whole["landmarks"]["shared"] == {"face": 1, "triangle": 0, "barycentric": (0.0, 0.0, 1.0)}
    with pytest.raises(ValueError, match="resolved to 2 points, expected 1"):
        mesh.set_landmarks(g, points={"bad": "e0"})
    ambig = g.replace(whole={"landmarks": {"e0": {"face": 1, "triangle": 0, "barycentric": [1, 0, 0]}}})
    with pytest.raises(ValueError, match="both a landmark and a line"):
        mesh.set_landmarks(ambig, points={"x": "e0"})

    # 2. extract_faces: faces Selector, seam Selector, keep_point face region / Selector / empty error.
    ring_n = 4
    angles = np.linspace(0, 2 * np.pi, ring_n, endpoint=False)
    tube_pts = [[float(np.cos(a)), float(y), float(np.sin(a))] for y in (0.0, 1.0, 2.0) for a in angles]
    tube_quads = [
        [r * ring_n + c, r * ring_n + (c + 1) % ring_n, (r + 1) * ring_n + (c + 1) % ring_n, (r + 1) * ring_n + c]
        for r in range(2)
        for c in range(ring_n)
    ]
    tube = kata.Geometry.polygons(
        tube_pts, tube_quads, 4, point_ids=list(range(100, 112)), face_ids=list(range(10, 18))
    )
    tube = tube.replace(
        face={
            "region/lower": [True] * 4 + [False] * 4,
            "region/upper": [False] * 4 + [True] * 4,
        },
        edge={
            "point": np.array([[4, 5], [5, 6], [6, 7], [7, 4]], dtype=np.uint32),
            "region/seam_a": [True, True, False, False],
            "region/seam_b": [False, False, True, True],
        },
    )
    by_sel, _ = mesh.extract_faces(tube, faces={"exclude": ["lower"]})
    assert sorted(by_sel.face["id"].tolist()) == [14, 15, 16, 17]
    by_seam, _ = mesh.extract_faces(tube, seam={"union": ["seam_a", "seam_b"]}, keep_point="upper")
    assert sorted(by_seam.face["id"].tolist()) == [14, 15, 16, 17]
    by_kp_sel, _ = mesh.extract_faces(
        tube,
        seam={"union": ["seam_a", "seam_b"]},
        keep_point={"union": ["lower"], "exclude": ["seam_a", "seam_b"]},
    )
    assert sorted(by_kp_sel.face["id"].tolist()) == [10, 11, 12, 13]
    with pytest.raises(ValueError, match="selected no points"):
        mesh.extract_faces(
            tube,
            seam={"union": ["seam_a", "seam_b"]},
            keep_point={"intersect": ["seam_a", "upper"], "exclude": ["seam_a"]},
        )

    # 3. repetition_report: named edge region and edge Selector resolve as 1D track, quad patch still wins.
    strip = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[10, 20, 30, 40, 50, 60],
    )
    strip, _ = mesh.tag_region(strip, "part_a", line=[10, 20])
    strip, _ = mesh.tag_region(strip, "part_b", line=[20, 30])
    strip, _ = mesh.tag_region(strip, "full", line=[10, 20, 30])
    rep = mesh.repetition_report(
        strip,
        tracks={
            "direct": [10, 20, 30],
            "by_line": "full",
            "by_prefixed": "region/full",
            "by_sel": {"union": ["part_a", "part_b"]},
        },
        samples=3,
    )["tracks"]["tracks"]
    for key in ("by_line", "by_prefixed", "by_sel"):
        assert rep[key]["point_ids"] == rep["direct"]["point_ids"]
        assert rep[key]["centers"] == rep["direct"]["centers"]

    # Stripping 'region/' checks 'only_face' (not 'region/only_face') and detects grid+line collisions.
    strip_face = strip.replace(face={"region/only_face": [True, False]})
    with pytest.raises(ValueError, match="patch 'only_face' needs a face region and a root edge line"):
        mesh.repetition_report(strip_face, tracks={"bad": "region/only_face"})
    colliding, _ = mesh.tag_region(strip, "panel", faces=[0, 1])
    colliding, _ = mesh.tag_region(colliding, "panel/root", line=[10, 20, 30])
    colliding, _ = mesh.tag_region(colliding, "panel", line=[10, 40])
    with pytest.raises(ValueError, match=r"matches both a quad-grid patch and an edge line.*'union': \['panel'\]"):
        mesh.repetition_report(colliding, tracks={"x": "panel"})
    via_sel = mesh.repetition_report(colliding, tracks={"x": {"union": ["panel"]}}, samples=3)["tracks"]["tracks"]["x"]
    assert via_sel["point_ids"] == [10, 40]

    # 4. tag_region: border empty/invalid selector errors + points Selector with face region.
    with pytest.raises(ValueError, match="border: selector matched no edges"):
        mesh.tag_region(g, "empty_border", border={"union": ["e0"], "exclude": ["e0"]})
    with pytest.raises(ValueError, match="border"):
        mesh.tag_region(g, "bad_border", border=[[10, 20, 30]])
    tagged_pt_sel, pt_rep = mesh.tag_region(g, "from_tri0", points={"union": ["tri0"]})
    assert pt_rep["faces"] == 2
    assert tagged_pt_sel.face["region/from_tri0"].tolist() == [True, True]

    # 5. kata.spec exposes Selector across updated mesh steps & queries.
    for algo_id in (
        "flip_faces",
        "locate",
        "seam_check",
        "seam_sync",
        "stitch_seam",
        "extract_faces",
        "cull_faces",
        "tag_region",
        "set_landmarks",
        "repetition_report",
    ):
        assert "Selector" in registered(algo_id).spec["schemas"], algo_id


def test_crossing_locations_name_both_panels_and_sides_in_stable_face_order() -> None:
    a = kata.Geometry.polygons([[0, 0, 0], [2, 0, -1], [2, 0, 1]], [0, 1, 2], face_ids=[2**63 + 1])
    b = kata.Geometry.polygons([[0, 0, 0], [1, -1, 0], [1, 1, 0]], [0, 1, 2], face_ids=[33])
    parts = {
        "coat": a.replace(face={"region/cuff": [True], "region/lining": [True]}),
        "tab": b.replace(face={"region/flap": [True]}),
    }
    hit = mesh.intersecting_pairs(parts, detail=True)["pairs"]["coat", "tab"]
    assert hit["face_pairs"] == [[2**63 + 1, 33]]
    (pair,) = hit["locations"]
    assert pair[0] == {"regions": ["cuff", "lining"], "min_m": [0, 0, -1], "max_m": [2, 0, 1]}
    assert pair[1]["regions"] == ["flap"]
    assert mesh.intersecting_pairs(parts, detail=True, max_pairs=0)["pairs"]["coat", "tab"]["locations"] == []


def test_find_lines_tells_which_lines_go_round_a_place() -> None:
    points = [[x, y, z] for y in range(4) for x, z in ((0, 0), (2, 0), (2, 2), (0, 2))]
    faces = [
        [4 * y + k, 4 * y + (k + 1) % 4, 4 * y + 4 + (k + 1) % 4, 4 * y + 4 + k] for y in range(3) for k in range(4)
    ]
    g = kata.Geometry.polygons(points, faces, 4)
    for y in range(4):
        g, _ = mesh.tag_region(g, f"ring{y}.L", line=[4 * y + k for k in range(4)], closed=True)
    g, _ = mesh.tag_region(g, "seam", line=[0, 4, 8, 12])
    found = mesh.find_lines(g, near=[1, 2.1, 1], closed=True, limit=2)
    assert [line["name"] for line in found] == ["ring2.L", "ring3.L"]
    assert found[0] == {
        "name": "ring2.L",
        "closed": True,
        "middle": [1, 2, 1],
        "width_m": round(2 * 2**0.5, 4),
        "distance_m": 0.1,
    }
    assert mesh.find_lines(g, near="ring1.L")[0]["name"] == "ring1.L"
    assert [line["name"] for line in mesh.find_lines(g, closed=False)] == ["seam"]
    assert [line["name"] for line in mesh.find_lines(g, names="*.L")] == [f"ring{y}.L" for y in range(4)]


def _uv_seamed_tube(
    y0: float,
    y1: float,
    *,
    sides: int = 4,
    capped: bool = False,
    split_seam: bool = True,
) -> kata.Geometry:
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    r0 = np.column_stack([np.cos(ang), np.full(sides, y0), np.sin(ang)])
    r1 = np.column_stack([np.cos(ang), np.full(sides, y1), np.sin(ang)])
    if split_seam:
        stride = sides + 1
        pts = np.vstack([r0, r0[0:1], r1, r1[0:1]]).astype(np.float32)
        quads = [[i, i + stride, i + stride + 1, i + 1] for i in range(sides)]
    else:
        pts = np.vstack([r0, r1]).astype(np.float32)
        quads = [[i, i + sides, (i + 1) % sides + sides, (i + 1) % sides] for i in range(sides)]
    uv = [
        [u, v]
        for i in range(sides)
        for u, v in (
            (i / sides, 0.0),
            (i / sides, 1.0),
            ((i + 1) / sides, 1.0),
            ((i + 1) / sides, 0.0),
        )
    ]
    if capped:
        top_start = sides + 1 if split_seam else sides
        quads = [*quads, list(range(sides)), [top_start + (sides - 1 - k) for k in range(sides)]]
        uv.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] * 2)
    return kata.Geometry.polygons(pts, quads, 4).replace(corner={"uv": np.asarray(uv, dtype=np.float32)})


def test_uv_seamed_cap_sync_and_check() -> None:
    closed_cyl = _uv_seamed_tube(0.0, 1.0, capped=True)
    assert mesh.boundary_loops(closed_cyl) == []
    unchanged, closed_rep = mesh.cap_holes(closed_cyl)
    assert (closed_rep["loops"], closed_rep["added_faces"]) == (0, 0)
    assert unchanged is closed_cyl

    open_cyl = _uv_seamed_tube(0.0, 1.0)
    capped, open_rep = mesh.cap_holes(open_cyl)
    assert (open_rep["loops"], open_rep["added_points"], open_rep["added_faces"]) == (2, 2, 8)
    assert mesh.boundary_loops(capped) == []
    assert mesh.cap_holes(capped)[1]["loops"] == 0

    tube_a = _uv_seamed_tube(0.0, 1.0).replace(
        point={
            "rest": _uv_seamed_tube(0.0, 1.0).point["position"] + np.array([0.0, 0.0, 0.5], dtype=np.float32),
            "outline_normal": np.tile([0.0, 1.0, 0.0], (10, 1)).astype(np.float32),
            "skin_joint": np.zeros((10, 2), dtype=np.uint16),
            "skin_weight": np.tile([1.0, 0.0], (10, 1)).astype(np.float32),
            "corner_sharpness": np.array([0, 0, 0, 0, 0, 2.0, 0, 0, 0, 2.0], dtype=np.float32),
        },
        whole={"joints": ("root", "upper")},
    )
    tube_b = _uv_seamed_tube(1.005, 2.005).replace(
        point={
            "rest": _uv_seamed_tube(1.005, 2.005).point["position"] + np.array([0.0, 0.0, 0.5], dtype=np.float32),
            "morph/pull": np.full((10, 3), 0.1, dtype=np.float32),
            "outline_normal": np.tile([1.0, 0.0, 0.0], (10, 1)).astype(np.float32),
            "skin_joint": np.tile([1, 0], (10, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0], (10, 1)).astype(np.float32),
        },
        whole={"joints": ("root", "upper")},
    )
    la, lb = mesh.boundary_loops(tube_a)[1], mesh.boundary_loops(tube_b)[0]
    for synced, srep in (
        mesh.seam_sync(tube_a, tube_b, transition_rings=1),
        mesh.seam_sync(tube_a, tube_b, source_loop=la, target_loop=lb, transition_rings=1),
    ):
        assert srep["max_gap_after_m"] == pytest.approx(0.0, abs=1e-6)
        assert srep["warnings"] == []
        for u, v in ((0, 4), (5, 9)):
            for col in ("position", "rest", "morph/pull", "outline_normal", "skin_weight"):
                np.testing.assert_array_equal(synced.point[col][u], synced.point[col][v])
        assert synced.point["corner_sharpness"][0] == pytest.approx(2.0)
        assert synced.point["corner_sharpness"][4] == pytest.approx(2.0)
        c0 = synced.corner["normal"][synced.corner["point"] == 0]
        c4 = synced.corner["normal"][synced.corner["point"] == 4]
        np.testing.assert_allclose(c0[0], c4[0], atol=1e-6)

    synced_b, _ = mesh.seam_sync(tube_a, tube_b, transition_rings=1)
    for chk in (
        mesh.seam_check(tube_a, synced_b, check_subd=True),
        mesh.seam_check(tube_a, synced_b, loop_a=la, loop_b=lb, check_subd=True),
        mesh.seam_check(tube_a, synced_b, partial=True),
    ):
        assert chk["compatible"] is True, chk["issues"]
        assert chk["issues"] == []


def test_uv_seamed_stitch_and_combine() -> None:
    base_a = _uv_seamed_tube(0.0, 1.0)
    base_b = _uv_seamed_tube(1.005, 2.005)
    plain_a = _uv_seamed_tube(0.0, 1.0, split_seam=False)
    plain_b = _uv_seamed_tube(1.005, 2.005, split_seam=False)
    la, lb = mesh.boundary_loops(base_a)[1], mesh.boundary_loops(base_b)[0]
    for host_m, part_m, explicit in (
        (base_a, base_b, False),
        (base_a, base_b, True),
        (plain_a, base_b, False),
        (base_a, plain_b, False),
    ):
        kwargs: dict[str, Any] = {"align": "none"}
        if explicit:
            kwargs["host_loop"] = la
            kwargs["part_loop"] = lb
        out_map, st_rep = mesh.stitch_seam(host_m, part_m, **kwargs)
        assert st_rep["warnings"] == []
        assert st_rep["max_gap_after_m"] == pytest.approx(0.0, abs=1e-6)
        assert st_rep["welded_points"] == 5
        assert len(out_map["geometry"].point["id"]) == len(host_m.point["id"]) + len(part_m.point["id"]) - 5
        assert len(mesh.boundary_loops(out_map["geometry"])) == 2

    combined, comb_rep = mesh.combine(a=base_a, b=base_b, stitch="a")
    assert comb_rep["warnings"] == []
    assert comb_rep["welded_points"] == 5
    assert comb_rep["vertices"] == [20, 15]
    assert comb_rep["unmatched_boundary"] == {"a": 4, "b": 4}
    assert comb_rep["seams"][0]["issues"] == []
    assert len(mesh.boundary_loops(combined)) == 2
    rec_a, _ = mesh.extract_faces(combined, part="a")
    np.testing.assert_array_equal(rec_a.point["id"], base_a.point["id"])
    np.testing.assert_array_equal(rec_a.face["id"], base_a.face["id"])

    welded, w_rep = mesh.combine(a=base_a, b=_uv_seamed_tube(1.0, 2.0), weld_tolerance_m=1e-4)
    assert w_rep["warnings"] == []
    assert w_rep["welded_points"] == 5
    assert w_rep["vertices"] == [20, 15]
    assert w_rep["seams"][0]["issues"] == []
    assert w_rep["unmatched_boundary"] == {"a": 4, "b": 4}
    assert len(mesh.boundary_loops(welded)) == 2


def test_vertex_normals_quad_cube_symmetric_and_matches_recompute_normals() -> None:
    pts = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=np.float32,
    )
    quads = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [3, 0, 4, 7],
    ]
    cube = kata.Geometry.polygons(pts, quads, 4)
    vn = mesh.vertex_normals(cube)
    expected = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    np.testing.assert_allclose(vn, expected, atol=1e-6)

    recomp = shading.recompute_normals(cube, weld=True)
    np.testing.assert_allclose(recomp.corner["normal"], vn[cube.corner["point"]], atol=1e-6)

    # Duplicate-vertex seam copy and unreferenced vertex both behave cleanly.
    pts_extra = np.vstack([pts, pts[0], [5.0, 5.0, 5.0]]).astype(np.float32)
    quads_seam = [quads[0], *[[8 if v == 0 else v for v in q] for q in quads[1:]]]
    vn_extra = mesh.vertex_normals(kata.Geometry.polygons(pts_extra, quads_seam, 4))
    np.testing.assert_allclose(vn_extra[0], vn_extra[8], atol=1e-6)
    np.testing.assert_allclose(vn_extra[0], expected[0], atol=1e-6)
    np.testing.assert_array_equal(vn_extra[9], [0.0, 0.0, 0.0])


def test_faceless_curve_weld_tag_region_and_face_only_errors() -> None:
    curve = kata.Geometry(
        point={
            "id": np.array([10, 20, 30, 40], dtype=np.uint64),
            "position": np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32),
        },
        edge={"point": np.array([[0, 1], [2, 3]], dtype=np.uint32)},
    )
    welded, w_rep = mesh.weld(curve)
    assert w_rep["vertices"] == [4, 3]
    assert w_rep["degenerate_faces"] == 0
    assert welded.edge["point"].tolist() == [[0, 1], [1, 2]]
    assert welded.corner == {}
    assert welded.face == {}

    tagged, t_rep = mesh.tag_region(welded, "strand", line=[10, 20, 40])
    assert t_rep["edges"] == 2
    assert tagged.edge["region/strand"].tolist() == [True, True]
    assert mesh.find_lines(tagged)[0]["name"] == "strand"

    # Face-only operations reject faceless curves with clear ValueError instead of bare KeyError.
    no_id_curve = kata.Geometry(
        point={"position": np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)},
        edge={"point": np.array([[0, 1]], dtype=np.uint32)},
    )
    with pytest.raises(ValueError, match=r"point\['id'\]"):
        mesh.tag_region(no_id_curve, "bad", line=[0, 1])
    with pytest.raises(ValueError, match="faces"):
        mesh.tag_region(curve, "bad", faces=[0])
    with pytest.raises(ValueError, match="faces"):
        mesh.tag_region(curve, "bad", points=[10])
    for call in (
        lambda: mesh.boundary_loops(curve),
        lambda: mesh.flip_caps(curve),
        lambda: mesh.vertex_normals(curve),
        lambda: mesh.intersecting_faces(curve),
        lambda: mesh.intersecting_pairs({"c": curve}, self_check=True),
        lambda: mesh.set_landmarks(curve, points={"p": 10}),
        lambda: mesh.locate(curve, [0]),
        lambda: mesh.extract_faces(curve, faces=[0]),
        lambda: mesh.cap_holes(curve),
        lambda: mesh.seam_check(curve, curve),
        lambda: mesh.seam_sync(curve, curve),
        lambda: mesh.stitch_seam(curve, curve),
    ):
        with pytest.raises(ValueError, match="faces"):
            call()


def test_extract_faces_plane_splits_polygons_attributes_and_landmarks() -> None:
    # 2x2 quad grid on [0, 2] x [0, 2] with UVs, skin weights, morph, crease, named line, and 4 landmarks.
    pts = [[x, y, 0.0] for y in range(3) for x in range(3)]
    quads = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
    uv = [[pts[p][0] / 2.0, pts[p][1] / 2.0] for q in quads for p in q]
    g = kata.Geometry.polygons(pts, quads, 4, point_ids=range(10, 19), face_ids=[100, 101, 102, 103]).replace(
        point={
            "rest": np.asarray(pts, dtype=np.float32) + np.array([0.0, 0.0, 1.0], dtype=np.float32),
            "morph/lift": np.asarray([[0.0, 0.0, p[0]] for p in pts], dtype=np.float32),
            "skin_joint": np.tile([0, 1], (9, 1)).astype(np.uint16),
            "skin_weight": np.asarray([[1.0 - p[0] / 2.0, p[0] / 2.0] for p in pts], dtype=np.float32),
        },
        corner={"uv": np.asarray(uv, dtype=np.float32)},
        whole={"joints": ("left", "right")},
    )
    g, _ = mesh.tag_region(g, "horiz", line=[13, 14, 15])
    g, _ = mesh.set_landmarks(
        g,
        points={
            "kept_uncut": [1.5, 0.5, 0.0],
            "split_kept": [0.8, 0.5, 0.0],
            "split_discarded": [0.2, 0.5, 0.0],
            "discarded_face": [0.1, 1.5, 0.0],
        },
    )

    half, rep = mesh.extract_faces(g, plane={"origin": [0.5, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}, cut_line="rim")
    assert rep["split_faces"] == 2
    assert rep["removed_faces"] == 0
    assert rep["cut_edges"] == 2
    assert rep["warnings"] == []
    assert half.face["size"].tolist() == [4, 4, 4, 4]
    assert {101, 103} <= set(half.face["id"].tolist())
    assert int(half.edge["region/rim"].sum()) == 2
    assert int(half.edge["region/horiz"].sum()) == 2
    # Newly created cut points lie on x = 0.5 with exact linearly interpolated UV, morph, rest, and skin weights.
    new_mask = np.isin(half.point["id"], rep["new_vertices"])
    assert int(new_mask.sum()) == 3
    np.testing.assert_allclose(half.point["position"][new_mask, 0], 0.5, atol=1e-6)
    np.testing.assert_allclose(half.point["rest"][new_mask, 0], 0.5, atol=1e-6)
    np.testing.assert_allclose(half.point["morph/lift"][new_mask, 2], 0.5, atol=1e-6)
    np.testing.assert_allclose(half.point["skin_weight"][new_mask], [[0.75, 0.25]] * 3, atol=1e-6)
    cut_corners = new_mask[half.corner["point"]]
    np.testing.assert_allclose(half.corner["uv"][cut_corners, 0], 0.25, atol=1e-6)
    # Landmarks strictly on the discarded side (including on split faces) are dropped, never clamped to the rim.
    assert set(half.whole["landmarks"]) == {"kept_uncut", "split_kept"}

    # Cutting right along an existing grid line x = 1.0 needs zero splits and still tags cut_line.
    on_edge, edge_rep = mesh.extract_faces(
        g, plane={"origin": [1.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}, cut_line="c"
    )
    assert edge_rep["split_faces"] == 0
    assert edge_rep["removed_faces"] == 2
    assert edge_rep["cut_edges"] == 2
    assert int(on_edge.edge["region/c"].sum()) == 2
    assert on_edge.face["id"].tolist() == [101, 103]


def test_extract_faces_plane_concave_ngons_uv_seams_trace_and_errors(tmp_path: Path) -> None:
    # 1. Concave U-shape polygon splits cleanly into 2 separate quads (no bridge across the empty gap).
    u_pts = [[-3, -2, 0], [3, -2, 0], [3, 2, 0], [1, 2, 0], [1, -1, 0], [-1, -1, 0], [-1, 2, 0], [-3, 2, 0]]
    u_poly = kata.Geometry.polygons(u_pts, [list(range(8))], [8])
    u_top, u_rep = mesh.extract_faces(u_poly, plane={"origin": [0, 0, 0], "normal": [0, 1, 0]}, cut_line="cut")
    assert u_rep["faces"] == [1, 2]
    assert u_top.face["size"].tolist() == [4, 4]
    assert u_rep["cut_edges"] == 2
    assert len(mesh.pieces(u_top)) == 2

    # 2. Inverted-U arch splits cleanly into 1 non-self-intersecting 8-gon above y = 0.
    arch_pts = [[-3, -2, 0], [-1, -2, 0], [-1, 1, 0], [1, 1, 0], [1, -2, 0], [3, -2, 0], [3, 2, 0], [-3, 2, 0]]
    arch = kata.Geometry.polygons(arch_pts, [list(range(8))], [8])
    arch_top, a_rep = mesh.extract_faces(arch, plane={"origin": [0, 0, 0], "normal": [0, 1, 0]}, cut_line="cut")
    assert a_rep["faces"] == [1, 1]
    assert arch_top.face["size"].tolist() == [8]
    assert a_rep["cut_edges"] == 2

    # 3. Degenerate slot whose bottom edge runs on the cut plane splits into 2 clean quads.
    slot_pts = [[-5, -5, 0], [5, -5, 0], [5, 2, 0], [1, 2, 0], [1, 0, 0], [-1, 0, 0], [-1, 2, 0], [-5, 2, 0]]
    slot = kata.Geometry.polygons(slot_pts, [list(range(8))], [8])
    slot_top, sl_rep = mesh.extract_faces(slot, plane={"origin": [0, 0, 0], "normal": [0, 1, 0]})
    assert sl_rep["faces"] == [1, 2]
    assert slot_top.face["size"].tolist() == [4, 4]
    assert len(mesh.pieces(slot_top)) == 2

    # 4. UV-seamed tube keeps separate UV copies with bit-identical 3D cut positions.
    tube = _uv_seamed_tube(0.0, 1.0)
    upper, t_rep = mesh.extract_faces(tube, plane={"origin": [0, 0.5, 0], "normal": [0, 1, 0]}, cut_line="waist")
    assert t_rep["split_faces"] == 4
    assert len(mesh.boundary_loops(upper)) == 2
    new_pos = upper.point["position"][np.isin(upper.point["id"], t_rep["new_vertices"])]
    assert len(new_pos) == 5
    np.testing.assert_array_equal(new_pos[0], new_pos[-1])

    # 5. Character.trace resolves new cut points back to their source edge endpoints.
    lib = kata.Library(tmp_path)
    lib.add("src", arch, kind="geometry", source="test", author="test", license="MIT")
    char = (
        kata.Character(lib)
        .apply(source.load, "src", id="src", value=lib.get("src"))
        .apply(mesh.extract_faces, "top", id="cut", geometry="src", plane={"origin": [0, 0, 0], "normal": [0, 1, 0]})
    )
    cut_report = char.report("cut")
    assert cut_report is not None
    new_id = int(cut_report["new_vertices"][0])
    assert char.trace("top", [new_id]) == ["src", "cut"]

    # 6. All-kept warns, all-discarded raises, invalid plane/options raise.
    _, all_kept_rep = mesh.extract_faces(arch, plane={"origin": [0, -10, 0], "normal": [0, 1, 0]})
    assert any("did not cut" in w for w in all_kept_rep["warnings"])
    with pytest.raises(ValueError, match="no faces on the kept side"):
        mesh.extract_faces(arch, plane={"origin": [0, 10, 0], "normal": [0, 1, 0]})
    with pytest.raises(ValueError, match="cut_line applies only to plane"):
        mesh.extract_faces(arch, faces=[0], cut_line="x")
    with pytest.raises(ValueError, match="non-zero"):
        mesh.extract_faces(arch, plane={"origin": [0, 0, 0], "normal": [0, 0, 0]})
    bad_plane: Any = {"origin": [0, 0, 0], "normal": [0, 1, 0], "point": [0, 0, 0]}
    with pytest.raises(ValueError, match="unexpected key"):
        mesh.extract_faces(arch, plane=bad_plane)


def test_extract_faces_plane_saddle_quad_zero_area_and_micro_scale() -> None:
    def tri_area_sum(geom: kata.Geometry) -> float:
        pos = geom.point["position"].astype(np.float64)
        tris = packing.triangles(geom)
        p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
        return float(0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum())

    # 1. Non-planar saddle quads with alternating corner signs (+, -, +, -) and (-, +, -, +) split along Kata's fan.
    for pts in (
        [[0.0, 0.0, 0.02], [1.0, 0.0, -0.03], [1.0, 1.0, 0.04], [0.0, 1.0, -0.01]],
        [[0.0, 0.0, -0.01], [1.0, 0.0, 0.04], [1.0, 1.0, -0.03], [0.0, 1.0, 0.02]],
    ):
        saddle = kata.Geometry.polygons(pts, [[0, 1, 2, 3]], 4).replace(
            corner={"uv": np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)}
        )
        pos_half, pos_rep = mesh.extract_faces(saddle, plane={"origin": [0, 0, 0], "normal": [0, 0, 1]}, cut_line="c")
        neg_half, neg_rep = mesh.extract_faces(saddle, plane={"origin": [0, 0, 0], "normal": [0, 0, -1]}, cut_line="c")
        assert pos_rep["cut_edges"] == 2
        assert neg_rep["cut_edges"] == 2
        assert tri_area_sum(pos_half) + tri_area_sum(neg_half) == pytest.approx(tri_area_sum(saddle), rel=1e-5)

    # 2. Zero-area triangle and microscopic 1e-9 m concave polygon cut cleanly without scale-dependent errors.
    zero_tri = kata.Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [[0, 1, 2]])
    zt_cut, zt_rep = mesh.extract_faces(zero_tri, plane={"origin": [0.5, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]})
    assert zt_rep["split_faces"] == 1
    assert zt_cut.face["size"].tolist() == [4]

    scale = 1e-9
    u_pts = np.array(
        [[-3, -2, 0], [3, -2, 0], [3, 2, 0], [1, 2, 0], [1, -1, 0], [-1, -1, 0], [-1, 2, 0], [-3, 2, 0]],
        dtype=np.float32,
    ) * np.float32(scale)
    tiny_u = kata.Geometry.polygons(u_pts, [list(range(8))], [8])
    tiny_top, tiny_rep = mesh.extract_faces(tiny_u, plane={"origin": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0]})
    assert tiny_rep["faces"] == [1, 2]
    assert tiny_top.face["size"].tolist() == [4, 4]


def test_boundary_loops_splits_bowtie_vertices() -> None:
    pts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]
    bowtie = kata.Geometry.polygons(pts, [[0, 1, 2], [0, 3, 4]], point_ids=[10, 20, 30, 40, 50])
    loops = [loop.tolist() for loop in mesh.boundary_loops(bowtie)]
    assert loops == [[10, 20, 30], [10, 40, 50]]

    # 3-face non-manifold edge is still rejected rather than mispaired.
    nonmanifold = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]],
        [[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    assert mesh.boundary_loops(nonmanifold) == []

    # 3x3 quad grid with a double-sided fin [1, 5, k], [5, 1, k] on interior edge 1-5 preserves the outer rim.
    grid_pts = [[float(i % 4), float(i // 4), 0.0] for i in range(16)] + [[1.0, 0.5, 1.0]]
    grid_faces = [[r * 4 + c, r * 4 + c + 1, r * 4 + c + 5, r * 4 + c + 4] for r in range(3) for c in range(3)] + [
        [1, 5, 16],
        [5, 1, 16],
    ]
    grid_sizes = [4] * 9 + [3, 3]
    grid_fin = kata.Geometry.polygons(
        grid_pts,
        [v for face in grid_faces for v in face],
        grid_sizes,
        point_ids=[100 + i for i in range(17)],
    )
    assert [loop.tolist() for loop in mesh.boundary_loops(grid_fin)] == [
        [100, 101, 102, 103, 107, 111, 115, 114, 113, 112, 108, 104]
    ]


def test_flip_caps_handles_empty_and_rejects_unreferenced_or_nonmanifold() -> None:
    empty = kata.Geometry.polygons(np.empty((0, 3), dtype=np.float32), [])
    out, rep = mesh.flip_caps(empty)
    assert len(out.face["size"]) == 0
    assert rep == {
        "caps": [],
        "flips": [],
        "kept": [],
        "finished": True,
        "faces": [],
        "hinge_faults": 0,
        "warnings": [],
    }

    unref = kata.Geometry.polygons(
        [[0, 0, 0], [9, 9, 9], [1, 0, 0], [0, 1, 0]],
        [[0, 2, 3]],
        point_ids=[100, 200, 300, 400],
        face_ids=[700],
    )
    with pytest.raises(ValueError, match=r"point 200.*extract_faces"):
        mesh.flip_caps(unref)

    nonmanifold_edge = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]],
        [[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        point_ids=[10, 20, 30, 40, 50],
    )
    with pytest.raises(ValueError, match=r"non-manifold edge \(10, 20\).*extract_faces"):
        mesh.flip_caps(nonmanifold_edge)

    bad_winding = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]],
        [[0, 1, 2], [0, 1, 3]],
        point_ids=[10, 20, 30, 40],
    )
    with pytest.raises(ValueError, match=r"inconsistent winding.*\(10, 20\).*flip_faces"):
        mesh.flip_caps(bad_winding)

    bowtie = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
        [[0, 1, 2], [0, 3, 4]],
        point_ids=[99, 101, 102, 103, 104],
    )
    with pytest.raises(ValueError, match=r"non-manifold point 99.*extract_faces"):
        mesh.flip_caps(bowtie)


def test_sheets_replay_named_curves_in_both_directions(tmp_path: Path) -> None:
    paths = {"start": [[0, 0, 0], [0, 2, 0]], "end": [[1, 0, 0], [1, 2, 0]]}
    curves = [line["curve"] for line in surface.curve_fit(paths).values()]
    a, _ = mesh.sheets({"patch": {"rails": curves, "count": 3}})
    b, _ = mesh.sheets({"patch": {"sections": curves, "count": 3}})
    np.testing.assert_allclose(
        a.point["position"].reshape(3, 2, 3), b.point["position"].reshape(2, 3, 3).transpose(1, 0, 2)
    )
    assert len(a.face["id"]) == 4
    with pytest.raises(ValueError, match="just one"):
        mesh.sheets({"patch": {"rails": curves, "rows": list(paths.values()), "count": 3}})
    with pytest.raises(ValueError, match=r"patch.*count"):
        mesh.sheets({"patch": {"rails": curves, "count": 1}})

    # The same rails can wrap around a tapered tube at a different resolution.
    x = np.array([0.0, 0.03, 0.06])
    radius = np.array([0.01, 0.009, 0.004])
    sections = {
        f"rail{i}": np.column_stack([x, radius * np.cos(t), radius * np.sin(t)])
        for i, t in enumerate(np.arange(8) * np.pi / 4)
    }
    lines = [v["curve"] for v in surface.curve_fit(sections).values()]
    lib = kata.Library(tmp_path / "lib")
    grid = {"rails": lines, "closed": True, "count": 5}
    c = kata.Character(lib).apply(mesh.sheets, "part", id="draw", grids={"tube": grid})
    kata.save(c, tmp_path / "tube", cache="none")
    fresh = kata.open(tmp_path / "tube", lib)
    finer = fresh.revise("draw", grids={"tube": {**grid, "count": 9}})
    for item, count in ((fresh, 5), (finer, 9)):
        g = item["part"]
        assert isinstance(g, kata.Geometry)
        assert len(g.point["id"]) == count * len(lines)
        assert len(mesh.boundary_loops(g)) == 2


def test_sheets_closed_sections_infer_the_seam_and_reject_mixed_curves() -> None:
    a = np.arange(12) * np.pi / 6
    circle = np.column_stack((np.cos(a), np.sin(a), np.zeros_like(a)))
    bottom = surface.curve_fit(circle, "bottom", closed=True)
    top = surface.curve_fit(np.add(circle, [0, 0, 1]), "top", closed=True)["curve"]
    count: Any = np.int64(12)
    tube, _ = mesh.sheets({"wall": {"sections": [bottom, top], "count": count}})
    assert len(mesh.boundary_loops(tube)) == 2
    assert len(tube.face["id"]) == 2 * count
    sealed, _ = mesh.sheets({"wall": {"sections": [bottom, top], "count": 12, "cap_ends": True}})
    assert not mesh.boundary_loops(sealed)
    line = surface.curve_fit([[0, 0, 0], [1, 0, 0]], "line")
    with pytest.raises(ValueError, match=r"wall.*sections\[1\].*open"):
        mesh.sheets({"wall": {"sections": [bottom, line], "count": 12}})
    with pytest.raises(ValueError, match=r"wall.*rails\[0\].*sections"):
        mesh.sheets({"wall": {"rails": [bottom, top], "count": 12}})
    with pytest.raises(ValueError, match=r"wall.*closed"):
        mesh.sheets({"wall": {"sections": [bottom, top], "count": 12, "closed": False}})


def test_sheets_taper_and_reversed_rail_warning() -> None:
    upper = surface.curve_fit(np.array([[0, 0, 0], [0.5, 0.2, 0], [1, 0, 0]]), "upper")
    lower = surface.curve_fit(np.array([[0, 0, 0], [0.5, -0.2, 0], [1, 0, 0]]), "lower")
    patch, report = mesh.sheets({"leaf": {"rails": [lower, upper], "count": 11}})
    assert not report.get("warnings")
    assert len(patch.point["id"]) == 20
    assert len(mesh.boundary_loops(patch)) == 1
    assert not len(mesh.intersecting_faces(patch)["crossing"])
    back = surface.curve_fit([[1, 1, 0], [0, 1, 0]], "back")
    _, report = mesh.sheets({"leaf": {"rails": [lower, back], "count": 11}})
    assert "leaf" in report["warnings"][0]
    assert "rails[1]" in report["warnings"][0]


def test_sheets_sample_each_length_independently_and_identify_bad_input() -> None:
    short = surface.curve_fit([[0, 0, 0], [0, 1, 0]], "short")
    long = surface.curve_fit([[1, 0, 0], [1, 2, 0]], "long")
    g, _ = mesh.sheets({"pair": {"rails": [short, long], "count": 3}})
    np.testing.assert_allclose(g.point["position"].reshape(3, 2, 3)[1], np.array([[0, 0.5, 0], [1, 1, 0]]))
    with pytest.raises(ValueError, match=r"pair.*rails\[1\]"):
        mesh.sheets({"pair": {"rails": [short, {"order": ["a", "b"], "controls": {}}], "count": 3}})
    with pytest.raises(ValueError, match="sample count"):
        mesh.sheets({"pair": {"rails": [short, long]}})
    with pytest.raises(ValueError, match="lift"):
        mesh.sheets({"pair": {"rails": [short, long], "count": 4, "states": {"lift": np.zeros((3, 2, 3))}}})
