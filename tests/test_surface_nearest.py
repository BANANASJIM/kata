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


def test_nearest_preserves_face_order_for_shuffled_layers_and_ties() -> None:
    n = 79
    origins = np.random.default_rng(9).permutation(n)
    xyz = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), (n, 1))
    xyz[:, 2] = np.repeat(origins, 3)
    c = kata.Character().with_part("skin", kata.Part(xyz, np.arange(n * 3).reshape(n, 3)))
    queries = np.full((n, 3), 0.25, dtype="f")
    queries[:, 2] += np.arange(n)
    midpoints = queries[:-1] + np.array([0, 0, 0.25], dtype="f")
    hits = kata.surface_nearest(c, "skin", np.vstack([queries, midpoints]))["hits"]
    order = np.argsort(origins)
    np.testing.assert_array_equal([h["anchor"]["face"] for h in hits[:n]], order)
    np.testing.assert_array_equal([h["anchor"]["face"] for h in hits[n:]], np.minimum(order[:-1], order[1:]))
    assert all(h["distance_m"] == 0.25 for h in hits[:n])
    assert all(h["distance_m"] == 0.5 for h in hits[n:])


def test_nearest_searches_beyond_an_opposing_sheet() -> None:
    layer = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype="f")
    mesh = kata.Part(np.vstack([layer, np.add(layer, [0, 0, 1])]), [[0, 2, 1], [3, 4, 5]], regions={"base": [0]})
    c = kata.Character().with_part("skin", mesh)
    probes = np.tile(np.array([0.5, 0.5, 0.25], dtype="f"), (3, 1))
    normals = np.array([[0, 0, 8], [0, 0, -2], [1, 0, 0]], dtype="f")
    hits = kata.surface_nearest(c, "skin", probes, normals=normals, min_cos=0.5)["hits"]
    assert hits[0]["anchor"]["face"] == 1
    assert hits[0]["distance_m"] == 0.75
    assert hits[1]["distance_m"] == 0.25
    assert hits[2] is None
    assert kata.surface_nearest(c, "skin", probes, normals=normals, min_cos=0.0)["hits"][2] == hits[1]
    selected = kata.surface_nearest(c, "skin", probes, region="base", normals=normals, min_cos=1.0)
    assert selected["hits"] == [None, hits[1], None]
    assert kata.surface_nearest(c, "skin", probes, normals=normals, min_cos=-1.0) == kata.surface_nearest(
        c, "skin", probes
    )
    response, _ = kata.surface_response(c, "skin", hits[:2], np.tile(np.eye(3, dtype="f"), (6, 1, 1)))
    np.testing.assert_array_equal(response, [[0, 0, 1], [0, 0, -1]])


def test_nearest_requires_one_valid_cone_per_query() -> None:
    probes = np.eye(3, dtype="f")
    c = kata.Character().with_part("skin", kata.Part(probes, [[0, 1, 2]]))
    for bad in (probes[:1], probes * 0, np.full_like(probes, np.nan)):
        with pytest.raises(kata.KataError, match="normal"):
            kata.surface_nearest(c, "skin", probes, normals=bad, min_cos=0.0)
    with pytest.raises(kata.KataError, match="min_cos"):
        kata.surface_nearest(c, "skin", probes, normals=probes, min_cos=1.1)
    with pytest.raises(kata.KataError, match="together"):
        kata.surface_nearest(c, "skin", probes, normals=probes)
    with pytest.raises(kata.KataError, match="together"):
        kata.surface_nearest(c, "skin", probes, min_cos=0.0)
