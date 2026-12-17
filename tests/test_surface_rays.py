from typing import Any

import numpy as np
import pytest

import kata


def strips() -> kata.Character:
    positions: list[list[int]] = []
    triangles = []
    for z, (left, right) in enumerate([(0, 2), (1, 3), (5, 7), (3, 4)]):
        i = len(positions)
        positions.extend([[left, -1, z], [right, -1, z], [right, 1, z], [left, 1, z]])
        triangles.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]])
    part = kata.Part(positions, triangles, regions={"outer": [5, 4]}, face_ids=np.arange(8) + 10)
    return kata.Character().with_part("skin", part)


def test_nearest_ray_uses_both_sides_and_preserves_misses() -> None:
    c = strips()
    before = kata.recipe(c, "skin")
    rays = {
        "origins_m": [[1.5, 0, 2], [1.5, 0, -1], [4.5, 0, 2], [0, -1, 0], [1, 0, 0], [1, 0, -1]],
        "directions": [[0, 0, -3], [0, 0, 4], [0, 0, 1], [0, 0, -1], [1, 0, 0], [0, 0, -1]],
    }
    result = kata.surface_rays(c, "skin", rays)
    assert result["device"]
    top, bottom, gap, vertex, coplanar, away = result["hits"]
    assert gap is coplanar is away is None
    assert top["distance_m"] == bottom["distance_m"] == 1
    assert top["normal"] == bottom["normal"] == [0, 0, 1]
    assert top["gradient"] == [0, 0, -1]
    assert bottom["gradient"] == [0, 0, 1]
    assert top["anchor"]["face"] == 3
    assert bottom["anchor"]["face"] == 0
    assert vertex["distance_m"] == 0
    assert vertex["anchor"] == {"face": 0, "barycentric": [1, 0, 0]}
    assert kata.recipe(c, "skin") == before


def test_ray_anchor_keeps_region_order_at_shared_edge() -> None:
    c = strips()
    rays = {"origins_m": [[6, 0, 3], [1, 0, 3]], "directions": [[0, 0, -1]] * 2, "region": "outer"}
    hit, miss = kata.surface_rays(c, "skin", rays)["hits"]
    assert miss is None
    assert hit["anchor"]["face"] == 5
    assert kata.address(c, "skin", hit["anchor"])["face_id"] == 15
    np.testing.assert_allclose(hit["anchor"]["barycentric"], [0.5, 0.5, 0])
    edge, empty = kata.surface_rays(c, "skin", {**rays, "all_hits": True})["hits"]
    assert empty == []
    assert edge[0] == hit
    assert [kata.address(c, "skin", h["anchor"])["face_id"] for h in edge] == [15, 14]


def test_ray_layers_preserve_gaps_and_reverse_depth_order() -> None:
    c = strips()
    rays = {
        "origins_m": [[1.5, 0, 2], [4.5, 0, 2], [1.5, 0, -1], [1.5, 0, 1]],
        "directions": [[0, 0, -3], [0, 0, 1], [0, 0, 4], [0, 0, -1]],
    }
    before = kata.recipe(c, "skin")
    nearest = kata.surface_rays(c, "skin", rays)["hits"]
    layers = kata.surface_rays(c, "skin", {**rays, "all_hits": True})["hits"]
    assert [[h["distance_m"] for h in ray] for ray in layers] == [[1, 2], [], [1, 2], [0, 1]]
    assert [[h["anchor"]["face"] for h in ray] for ray in layers] == [[3, 0], [], [0, 3], [3, 0]]
    assert [ray[0] if ray else None for ray in layers] == nearest
    assert kata.recipe(c, "skin") == before


def test_deep_stack_retains_every_triangle() -> None:
    heights = np.random.default_rng(7).permutation(513)
    points = np.tile([[0, 0, 0], [2, 0, 0], [0, 2, 0]], (len(heights), 1))
    points[:, 2] = np.repeat(heights, 3)
    c = kata.Character().with_part("stack", kata.Part(points, np.arange(len(points)).reshape(-1, 3)))
    rays = {"origins_m": [[0.5, 0.5, -1]], "directions": [[0, 0, 1]], "all_hits": True}
    (layers,) = kata.surface_rays(c, "stack", rays)["hits"]
    np.testing.assert_array_equal([hit["anchor"]["face"] for hit in layers], np.argsort(heights))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_oblique_ray_depth_response(axis: int) -> None:
    p = np.roll([[0.0, 0, 0], [1, 0, 1], [0, 1, 0]], axis, axis=1)
    velocity = np.roll([[0.0, 0, 1], [0.5, 1, 0], [-1.0, 1, 0]], axis, axis=1)
    origin = np.roll([0.0, 0.25, -0.75], axis)
    direction = np.roll([0.25, 0, 1], axis)

    def sample(step: float) -> dict[str, Any]:
        c = kata.Character().with_part("surface", kata.Part(p + step * velocity, [[0, 1, 2]]))
        rays = {"origins_m": [origin.tolist()], "directions": [direction.tolist()]}
        (hit,) = kata.surface_rays(c, "surface", rays)["hits"]
        return dict(hit)

    hit = sample(0)
    assert hit["distance_m"] == pytest.approx(np.linalg.norm(direction))
    weights = hit["anchor"]["barycentric"]
    np.testing.assert_allclose(weights, [0.5, 0.25, 0.25])
    step = 1 / 1024
    actual = (sample(step)["distance_m"] - sample(-step)["distance_m"]) / (2 * step)
    assert actual == pytest.approx(np.dot(hit["gradient"], weights @ velocity), rel=1e-5)


def test_empty_batch_and_empty_region() -> None:
    c = kata.Character().with_part(
        "skin",
        kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], regions={"empty": np.empty(0, dtype=np.int32)}),
    )
    assert kata.surface_rays(c, "skin", {"origins_m": [], "directions": []})["hits"] == []
    rays = {"origins_m": [[0, 0, 1]], "directions": [[0, 0, -1]], "region": "empty"}
    assert kata.surface_rays(c, "skin", rays)["hits"] == [None]
    assert kata.surface_rays(c, "skin", {**rays, "all_hits": True})["hits"] == [[]]


@pytest.mark.parametrize("change", [{"directions": []}, {"directions": [[0, 0, 0]]}, {"region": "missing"}])
def test_invalid_probes(change: dict[str, Any]) -> None:
    with pytest.raises(kata.KataError):
        kata.surface_rays(strips(), "skin", {"origins_m": [[0, 0, 0]], "directions": [[0, 0, 1]], **change})


def test_unbalanced_tree_keeps_the_last_triangle_and_skips_degenerate_faces() -> None:
    part = kata.Part(
        [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 1], [0, 2, 1], [2, 0, 1]],
        [[0, 1, 2], [3, 4, 5], [0, 0, 3]],
    )
    c = kata.Character().with_part("triangles", part)
    rays = {"origins_m": [[0, 0, 2], [1, 1, -1], [0, 0, 0.5]], "directions": [[0, 0, -1], [0, 0, 1], [0, 1, 0]]}
    first, second, miss = kata.surface_rays(c, "triangles", rays)["hits"]
    assert first["anchor"]["face"] == 1
    assert second["anchor"]["face"] == 0
    assert miss is None
