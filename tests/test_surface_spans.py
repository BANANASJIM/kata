from typing import Any

import numpy as np
import pytest

import kata

PLANE: dict[str, Any] = {
    "origin": [1, 0, 0],
    "normal": [0, 2, 0],
    "axis": [4, 1, 0],
    "offsets_m": [1, -2, 0, -1, 1, 2],
}


def strips() -> kata.Character:
    positions: list[list[int]] = []
    triangles = []
    for z, (left, right) in enumerate([(0, 2), (1, 3), (5, 7), (3, 4)]):
        i = len(positions)
        positions.extend([[left, -1, z], [right, -1, z], [right, 1, z], [left, 1, z]])
        triangles.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]])
    part = kata.Part(positions, triangles, regions={"outer": [5, 4]}, face_ids=np.arange(8) + 10)
    return kata.Character().with_part("skin", part)


def test_overlapping_projections_and_unordered_offsets() -> None:
    original = strips()
    before = kata.recipe(original, "skin")
    measurement = kata.surface_spans(original, "skin", PLANE)
    assert measurement["device"]
    assert measurement["axis"] == [1, 0, 0]
    assert measurement["normal"] == [0, 1, 0]
    assert kata.recipe(original, "skin") == before
    rows = measurement["rows"]
    assert [row["offset_m"] for row in rows] == PLANE["offsets_m"]
    assert rows[0] == rows[4]
    for i in [1, 3, 5]:
        assert rows[i]["spans"] == []
    for i in [0, 2]:
        assert [[e["at_m"] for e in span] for span in rows[i]["spans"]] == [[-1, 3], [4, 6]]


def test_region_endpoints_address_the_original_triangles() -> None:
    model = strips()
    part = model.part("skin")
    measured = kata.surface_spans(model, "skin", {**PLANE, "offsets_m": [-0.25], "region": "outer"})
    (span,) = measured["rows"][0]["spans"]
    assert [p["at_m"] for p in span] == [4, 6]
    for p, face in zip(span, [5, 4], strict=True):
        anchor = p["anchor"]
        assert anchor["face"] == face
        assert kata.address(model, "skin", anchor)["face_id"] == 10 + face
        assert anchor["barycentric"][(p["corner"] + 2) % 3] == 0
        hit = anchor["barycentric"] @ part.positions[part.indices[face]]
        np.testing.assert_allclose(hit, [p["at_m"] + 1, -0.25, 2])


def test_tangent_and_coplanar_faces_do_not_fill_a_gap() -> None:
    part = kata.Part([[0, -1, 0], [1, -1, 0], [1, 0, 1], [2, 0, 0], [3, 0, 0]], [[0, 1, 2], [2, 3, 4]])
    model = kata.Character().with_part("skin", part)
    cases: list[list[float]] = [[], [0], [1.0]]
    for offsets in cases:
        rows = kata.surface_spans(model, "skin", {**PLANE, "offsets_m": offsets})["rows"]
        assert [row["spans"] for row in rows] == [[] for _ in offsets]


@pytest.mark.parametrize("change", [{"axis": [0, 1, 0]}, {"normal": [0, 0, 0]}, {"region": "missing"}])
def test_invalid_projected_section(change: dict[str, Any]) -> None:
    with pytest.raises(kata.KataError):
        kata.surface_spans(strips(), "skin", {**PLANE, **change})
