import numpy as np
import pytest

import kata
from tests.test_surface_spans import strips


def test_ray_layers_distinguish_triangle_corners_from_xyz() -> None:
    model = strips()
    mesh = model.part("skin")
    before = kata.recipe(model, "skin")
    rays = {"origins_m": [[1.4, 0.1, 2]], "directions": [[0.1, 0.05, -1]], "all_hits": True}
    (hits,) = kata.surface_rays(model, "skin", rays)["hits"]
    assert len(hits) == 2
    fields = np.zeros((len(mesh.positions), 3, 4), dtype=np.float32)
    fields[:4, 2, 0] = 1
    fields[4, 2, 1] = 1
    fields[7, 2, 2] = 1
    fields[4:8, 0, 3] = 1
    response, report = kata.surface_response(model, "skin", hits, fields)
    assert report["device"]
    assert report["columns"] == 4
    assert report["samples"] == 2
    assert response.shape == (2, 4)
    np.testing.assert_array_equal(response[:, 3], 0)
    np.testing.assert_array_equal(response[[0, 1, 1], [0, 1, 2]], 0)
    initial = np.array([hit["distance_m"] for hit in hits])
    for i in range(4):
        step = 0.001
        moved = kata.Part(mesh.positions + fields[:, :, i] * step, mesh.indices)
        (after,) = kata.surface_rays(model.with_part("skin", moved), "skin", rays)["hits"]
        observed = np.array([hit["distance_m"] for hit in after]) - initial
        np.testing.assert_allclose(observed, response[:, i] * step, atol=2e-7)
    assert kata.recipe(model, "skin") == before


def test_response_rejects_wrong_topology_and_invalid_samples() -> None:
    model = strips()
    field = np.zeros((len(model.part("skin").positions), 3, 1), dtype=np.float32)
    hit = {"anchor": {"face": 1, "barycentric": [1, 0, 0]}, "gradient": [0, 0, 1]}
    for bad in (field[:-1], field[:, 0], field[:, :, :0]):
        with pytest.raises(kata.KataError):
            kata.surface_response(model, "skin", [hit], bad)
    for anchor in ({"face": 8, "barycentric": [1, 0, 0]}, {"face": 1, "barycentric": [1, 1, 0]}):
        with pytest.raises(kata.KataError):
            kata.surface_response(model, "skin", [{**hit, "anchor": anchor}], field)
    for shape in ((2, 3, 1), (1, 3, 2), (1, 1, 3)):
        with pytest.raises(kata.KataError, match="query_motions"):
            kata.surface_response(model, "skin", [hit], field, query_motions=np.zeros(shape, dtype="f"))


def test_moving_probes_measure_relative_gap_at_face_and_edge() -> None:
    mesh = kata.Part([[3, 3, 0], [0, 0, 0], [0, 1, 0], [1, 0, 0]], [[1, 3, 2]])
    model = kata.Character().with_part("skin", mesh)
    points = np.array([[0.25, 0.5, -1], [0.25, -0.5, 0]], dtype="f")
    fields = np.zeros((len(mesh.positions), 3, 2), dtype="f")
    fields[:, :, 0] = [3, -2, 1]
    fields[3, :, 1] = [0, 2, 4]
    probes = np.zeros((len(points), 3, 2), dtype="f")
    probes[:, :, 0] = fields[0, :, 0]
    probes[:, :, 1] = [[0, 0, 1.25], [0, -1, 0]]
    hits = kata.surface_nearest(model, "skin", points)["hits"]
    response, _ = kata.surface_response(model, "skin", hits, fields, query_motions=probes)
    np.testing.assert_allclose(response, [[0, -0.25], [0, 1.5]])
    step = 0.0001
    moved = kata.Part(mesh.positions + fields[:, :, 1] * step, mesh.indices)
    new_points = points + probes[:, :, 1] * step
    after = kata.surface_nearest(model.with_part("skin", moved), "skin", new_points)["hits"]
    observed = [y["distance_m"] - x["distance_m"] for x, y in zip(hits, after, strict=True)]
    np.testing.assert_allclose(observed, response[:, 1] * step, atol=1e-7)
