from typing import Any

import numpy as np
import pytest

import kata
from tests.test_surface_spans import strips

PLANE: dict[str, Any] = {"origin": [13, 0, 9], "normal": [0, 2, 0], "offsets_m": [1, -1, 0, 3, 1]}


def tubes() -> kata.Character:
    points: list[list[int]] = []
    faces = []
    for left, right in [(0, 3), (1, 2)]:
        first = len(points)
        points.extend([x, y, z] for y in [-1, 1] for x, z in [(left, 0), (left, 2), (right, 2), (right, 0)])
        for i in range(4):
            a = first + i
            b = first + (i + 1) % 4
            faces.extend([[a, b, b + 4], [a, b + 4, a + 4]])
    faces[8:] = [f[::-1] for f in faces[8:]]
    p = kata.Part(points, faces, regions={"partial": [9, 8, 11, 10]}, face_ids=np.arange(len(faces)) + 200)
    return kata.Character().with_part("skin", p)


def test_coincident_edges_on_separate_shells_stay_separate() -> None:
    model = tubes()
    original = kata.recipe(model, "skin")
    result = kata.surface_contours(model, "skin", PLANE)
    assert kata.recipe(model, "skin") == original
    assert result["device"]
    assert result["normal"] == [0, 1, 0]
    rows = result["rows"]
    assert [r["offset_m"] for r in rows] == PLANE["offsets_m"]
    assert rows[0] == rows[4]
    assert rows[1]["contours"] == rows[3]["contours"] == []
    for i, count in [(0, 4), (2, 8)]:
        outer, inner = rows[i]["contours"]
        assert outer["closed"]
        assert inner["closed"]
        assert [outer["signed_area_m2"], inner["signed_area_m2"]] == [6, -2]
        assert [outer["length_m"], inner["length_m"]] == [10, 6]
        for line in [inner, outer]:
            points = np.asarray(line["points_m"])
            assert len(points) == count
            assert np.all(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) > 0)
            for point, anchor in zip(points, line["anchors"], strict=True):
                p = model.part("skin")
                face = anchor["face"]
                np.testing.assert_allclose(point, anchor["barycentric"] @ p.positions[p.indices[face]])
                assert kata.address(model, "skin", anchor)["face_id"] == face + 200


def test_open_region_has_length_and_no_area() -> None:
    row = kata.surface_contours(tubes(), "skin", {**PLANE, "region": "partial"})["rows"][2]
    (line,) = row["contours"]
    assert not line["closed"]
    assert line["signed_area_m2"] is None
    assert line["length_m"] == 3
    assert len(line["points_m"]) == 5
    assert {a["face"] for a in line["anchors"]} == {8, 9, 10, 11}


def test_overlapping_projections_do_not_join_paths() -> None:
    rows = kata.surface_contours(strips(), "skin", PLANE)["rows"]
    assert [c["length_m"] for c in rows[2]["contours"]] == [2, 2, 2, 1]
    assert kata.surface_contours(strips(), "skin", {**PLANE, "offsets_m": []})["rows"] == []


def test_nonmanifold_edge_breaks_paths() -> None:
    points = [[0, -1, 0], [0, 1, 0], [1, -1, 0], [0, -1, 1], [-1, -1, 0]]
    model = kata.Character().with_part("skin", kata.Part(points, [[0, 1, 2], [1, 0, 3], [1, 0, 4]]))
    paths = kata.surface_contours(model, "skin", PLANE)["rows"][2]["contours"]
    assert [c["length_m"] for c in paths] == [0.5] * 3
    assert not any(c["closed"] for c in paths)


@pytest.mark.parametrize("change", [{"normal": [0, 0, 0]}, {"region": "unknown"}, {"axis": [1, 0, 0]}])
def test_invalid_contour_plane(change: dict[str, Any]) -> None:
    with pytest.raises(kata.KataError):
        kata.surface_contours(tubes(), "skin", {**PLANE, **change})


def test_isolated_tangent_and_coplanar_faces_are_empty() -> None:
    points = [[0, 0, 0], [1, -1, 0], [-1, -1, 1], [1, 0, 1], [1, 0, 0]]
    model = kata.Character().with_part("skin", kata.Part(points, [[0, 1, 2], [0, 3, 4]]))
    assert kata.surface_contours(model, "skin", PLANE)["rows"][2]["contours"] == []


def test_axes_measure_each_path_before_projection_overlap() -> None:
    model = tubes()
    result = kata.surface_contours(model, "skin", {**PLANE, "axes": [[3, 2, 0], [0, 0, -1]]})
    assert result["axes"] == [[1, 0, 0], [0, 0, -1]]
    assert result["rows"][0] == result["rows"][4]
    outer, inner = result["rows"][2]["contours"]
    assert [[p["at_m"] for p in span] for span in outer["spans"]] == [[-13, -10], [7, 9]]
    assert [[p["at_m"] for p in span] for span in inner["spans"]] == [[-12, -11], [7, 9]]
    for loop in outer, inner:
        for pair in loop["spans"]:
            for point in pair:
                assert point["anchor"] in loop["anchors"]
    with pytest.raises(kata.KataError):
        kata.surface_contours(model, "skin", {**PLANE, "axes": [[0, 1, 0]]})


def test_open_path_response_follows_the_crossing_edge() -> None:
    points = [[0, -1, 0], [2, 1, 0], [6, 1, 0]]
    model = kata.Character().with_part("skin", kata.Part(points, [[0, 1, 2]]))
    plane = {**PLANE, "axes": [[1, 0, 0]]}
    (path,) = kata.surface_contours(model, "skin", plane)["rows"][2]["contours"]
    (pair,) = path["spans"]
    assert [p["at_m"] for p in pair] == [-12, -10]
    assert [p["corner"] for p in pair] == [0, 2]
    motion = np.tile(np.eye(3, dtype=np.float32), (3, 1, 1))
    response, _ = kata.surface_response(model, "skin", pair, motion)
    np.testing.assert_allclose(response, [[1, -1, 0], [1, -3, 0]])
