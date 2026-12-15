from typing import Any

import numpy as np
import pytest

import kata
from tests.test_tissue_drape import BAND, CONFIG, panel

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


def test_nested_intervals_keep_the_first_high_anchor_across_a_long_row() -> None:
    edges = [(0, 10), *[(1, 2)] * 1024, (3, 10), (9, 12), (11, 12), (16, 17)]
    points = [[x, y, z] for z, (a, b) in enumerate(edges) for x, y in ((a, 0), (b, 0), (a, -1))]
    triangles = np.arange(len(points)).reshape(-1, 3)
    skin = kata.Character().with_part("skin", kata.Part(points, triangles))
    rows = kata.surface_spans(skin, "skin", PLANE | {"offsets_m": [-0.5, 0]})["rows"]
    a, b = rows[1]["spans"]
    assert [(p["at_m"], p["anchor"]["face"]) for p in a] == [(-1, 0), (11, len(edges) - 3)]
    assert [p["at_m"] for p in b] == [15, 16]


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


def test_batch_preserves_projection_order_and_matches_individual_cuts() -> None:
    sample = strips()
    axes = [[1, 3, 1], [-1, 0, 0], [0, 0, 1], [1, 3, 1]]
    plane = {key: value for key, value in PLANE.items() if key != "axis"}
    result = kata.surface_spans(sample, "skin", plane | {"axes": axes})
    assert result["device"]
    for axis, profile in zip(axes, result["profiles"], strict=True):
        single = kata.surface_spans(sample, "skin", plane | {"axis": axis})
        assert result["normal"] == single["normal"]
        assert profile == {"axis": single["axis"], "rows": single["rows"]}
    empty = kata.surface_spans(sample, "skin", plane | {"axes": axes, "offsets_m": []})
    assert [p["rows"] for p in empty["profiles"]] == [[] for _ in axes]


def test_active_edge_response_includes_movement_along_the_cut() -> None:
    positions = np.array([[1.0, -1, 0], [4, -1, 2], [3, 1, 1]])
    velocity = np.array([[0.0, 1, 0], [1, 1, -1], [-0.5, 0, 1]])
    plane = PLANE | {"offsets_m": [0.25], "axis": [1, 9, 1]}

    def ends(step: float) -> list[dict[str, Any]]:
        part = kata.Part(positions + step * velocity, [[0, 1, 2]])
        c = kata.Character().with_part("skin", part)
        (span,) = kata.surface_spans(c, "skin", plane)["rows"][0]["spans"]
        return list(span)

    step = 1 / 1024
    for hit, plus, minus in zip(ends(0), ends(step), ends(-step), strict=True):
        anchor_velocity = hit["anchor"]["barycentric"] @ velocity
        predicted = hit["gradient"] @ anchor_velocity
        assert predicted == pytest.approx((plus["at_m"] - minus["at_m"]) / (2 * step))
        i = hit["corner"]
        assert abs(hit["gradient"] @ (positions[i] - positions[(i + 1) % 3])) < 1e-12


@pytest.mark.parametrize("axes", [[], [[0, 1, 0]], [[1, 0, 0], [0, 0, 0]]])
def test_invalid_axis_batch(axes: list[list[int]]) -> None:
    without_axis = {key: value for key, value in PLANE.items() if key != "axis"}
    with pytest.raises(kata.KataError):
        kata.surface_spans(strips(), "skin", without_axis | {"axes": axes})


def test_exactly_one_direction_input() -> None:
    without_axis = {key: value for key, value in PLANE.items() if key != "axis"}
    for bad in [without_axis, PLANE | {"axes": [[1, 0, 0]]}]:
        with pytest.raises(kata.KataError):
            kata.surface_spans(strips(), "skin", bad)


def test_anchor_gradient_predicts_a_support_revision() -> None:

    c = panel()
    basis, _ = kata.tissue_drape_basis(c, "skin", CONFIG, ["pad"])
    cut = {"origin": [0, 0, 0], "normal": [0, 1, 0], "axis": [0, 0, 1], "offsets_m": [0.002]}

    def top(lift: float) -> dict[str, Any]:
        bands = {"pad": {**BAND, "lift_m": lift}, "edge": BAND}
        edit = kata.tissue_drape(c, "skin", CONFIG | {"bands": bands})
        result = kata.surface_spans(edit, "skin", cut)
        (span,) = result["rows"][0]["spans"]
        return dict(span[1])

    start = float(CONFIG["bands"]["pad"]["lift_m"])
    peak = top(start)
    predicted, _ = kata.surface_response(c, "skin", [peak], basis[:, :, 1:])
    response = float(predicted[0, 0])
    assert response > 0
    delta = 0.001
    assert top(start + delta)["at_m"] == pytest.approx(peak["at_m"] + response * delta)
