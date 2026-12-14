import numpy as np
import pytest

import kata
from tests.test_surface_spans import strips


def test_visibility_is_per_sample_and_two_sided() -> None:
    model = strips()
    before = kata.recipe(model, "skin")
    weights = [[0.75, 0.125, 0.125], [0.25, 0.625, 0.125], [0.75, 0.125, 0.125]]
    views = {"directions": [[0, 0, 2], [0, 0, -1], [3, 0, 0.1], [0, 1, 0]], "min_abs_cos": 0.2}
    codes, report = kata.surface_visibility(model, "skin", [0, 0, 2], weights, views)
    assert report["device"]
    assert codes.dtype == np.uint32
    assert codes.shape == (4, 3)
    assert codes[:2].tolist() == [[0, 3, 0], [0, 0, 1]]
    assert np.all(codes[2:] == report["grazing"])
    assert kata.recipe(model, "skin") == before


def test_nearest_blocker_and_contact_offset_across_parts() -> None:
    model = strips()
    model = model.with_part("contact", kata.Part([[0, -1, 0], [2, -1, 0], [2, 1, 0]], [[0, 2, 1]]))
    model = model.with_part("cloth", kata.Part([[1, -1, 0.5], [2, -1, 0.5], [2, 1, 0.5]], [[0, 1, 2]]))
    views = {"directions": [[0, 0, 1], [0, 0, -2]], "occluders": ["contact", "cloth"]}
    weights = [[0.25, 0.625, 0.125]]
    touching, report = kata.surface_visibility(model, "skin", [0], weights, views)
    assert report["parts"] == [
        {"path": "skin", "first_code": 1, "triangles": 8},
        {"path": "contact", "first_code": 9, "triangles": 1},
        {"path": "cloth", "first_code": 10, "triangles": 1},
    ]
    assert touching.tolist() == [[9], [9]]
    separate, _ = kata.surface_visibility(model, "skin", [0], weights, {**views, "offset_m": 0.01})
    assert separate.tolist() == [[10], [0]]


def test_visibility_rejects_invalid_addresses_and_setup() -> None:
    model = strips()
    views = {"directions": [[0, 0, 1]]}
    weights = [[1, 0, 0]]
    for invalid in (
        {"occluders": ["skin"]},
        {"occluders": ["missing"]},
        {"directions": [[0, 0, 0]]},
        {"min_abs_cos": 2},
        {"offset_m": -1},
    ):
        with pytest.raises(kata.KataError):
            kata.surface_visibility(model, "skin", [0], weights, {**views, **invalid})
    for faces, rows in [([8], weights), ([1, 1], weights), ([0], [[0, 1, 1]])]:
        with pytest.raises(kata.KataError):
            kata.surface_visibility(model, "skin", faces, rows, views)
    with pytest.raises(kata.KataError):
        kata.surface_visibility(model, "skin", [[0]], weights, views)
    empty, _ = kata.surface_visibility(model, "skin", [1], weights, {"directions": []})
    assert empty.shape == (0, 1)
