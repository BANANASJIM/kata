import numpy as np
import pytest

import kata


def test_nearest_address_and_response_at_faces_edges_and_corners() -> None:
    mesh = kata.Part([[0, 0, 0], [2, 0, 0], [0, 2, 0]], [[0, 1, 2]], face_ids=[71])
    c = kata.Character().with_part("skin", mesh)
    before = kata.recipe(c, "skin")
    probes = np.array([[0.5, 0.5, 1], [2, 2, -2], [0.5, -1, 0], [-3, -4, 0], [0, 1, 0]], dtype="f")
    result = kata.surface_nearest(c, "skin", probes)
    assert result["device"]
    hits = result["hits"]
    near = np.array([[0.5, 0.5, 0], [1, 1, 0], [0.5, 0, 0], [0, 0, 0], [0, 1, 0]])
    for hit, q in zip(hits, near, strict=True):
        assert kata.address(c, "skin", hit["anchor"])["face_id"] == 71
        assert hit["normal"] == [0, 0, 1]
        np.testing.assert_allclose(hit["anchor"]["barycentric"] @ mesh.positions, q)
    assert hits[-1]["gradient"] == [0, 0, 0]
    d = np.array([h["distance_m"] for h in hits])
    np.testing.assert_allclose(d, np.linalg.norm(near - probes, axis=1))
    response, _ = kata.surface_response(c, "skin", hits, np.tile(np.eye(3, dtype="f"), (3, 1, 1)))
    np.testing.assert_allclose(response * d[:, None], near - probes)
    assert kata.recipe(c, "skin") == before


def test_nearest_respects_region_order_and_skips_collapsed_triangles() -> None:
    p = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [1, 1, 1]]
    f = [[0, 1, 2], [2, 1, 0], [3, 3, 3]]
    c = kata.Character().with_part("skin", kata.Part(p, f, regions={"back": [1, 0], "point": [2]}))
    point = np.array([p[-1]], dtype="f")
    hit = kata.surface_nearest(c, "skin", point, region="back")["hits"][0]
    assert hit["normal"] == [0, 0, -1]
    assert hit["anchor"]["face"] == 1
    assert kata.surface_nearest(c, "skin", point)["hits"][0]["anchor"]["face"] == 0
    assert kata.surface_nearest(c, "skin", point, region="point")["hits"] == [None]
    assert kata.surface_nearest(c, "skin", point[:0])["hits"] == []
    with pytest.raises(kata.KataError, match="region"):
        kata.surface_nearest(c, "skin", point, region="missing")


def test_nearest_visits_siblings_in_a_padded_tree() -> None:
    n = 79
    origins = np.random.default_rng(9).permutation(n)
    xyz = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), (n, 1))
    xyz[:, 2] = np.repeat(origins, 3)
    c = kata.Character().with_part("skin", kata.Part(xyz, np.arange(n * 3).reshape(n, 3)))
    queries = np.full((n, 3), 0.25, dtype="f")
    queries[:, 2] += np.arange(n)
    hits = kata.surface_nearest(c, "skin", queries)["hits"]
    np.testing.assert_array_equal([h["anchor"]["face"] for h in hits], np.argsort(origins))
    assert all(h["distance_m"] == 0.25 for h in hits)
