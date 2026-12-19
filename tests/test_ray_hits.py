from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.helpers import strips


def by_ray(hits: dict[str, Any], key: str, rays: int) -> list[list[Any]]:
    return [hits[key][hits["ray"] == i].tolist() for i in range(rays)]


def test_nearest_hit_from_either_side_and_misses_have_no_row() -> None:
    c = strips()
    before = kata.recipe(c, "skin")
    origins = np.array([[1.5, 0, 2], [1.5, 0, -1], [4.5, 0, 2], [0, -1, 0], [1, 0, 0], [1, 0, -1]])
    directions = [[0, 0, -3], [0, 0, 4], [0, 0, 1], [0, 0, -1], [1, 0, 0], [0, 0, -1]]
    hits = kata.ray_hits(c, "skin", origins, directions)
    assert hits["ray"].tolist() == [0, 1, 3]
    assert hits["face"].tolist() == [3, 0, 0]
    assert hits["distance"].tolist() == [1, 1, 0]
    assert hits["normal"].tolist() == [[0, 0, 1]] * 3
    np.testing.assert_allclose(hits["point"], np.array([[1.5, 0, 1], [1.5, 0, 0], [0, -1, 0]]), atol=1e-7)
    assert hits["barycentric"][2].tolist() == [1, 0, 0]
    assert kata.recipe(c, "skin") == before


def test_shared_edge_hits_every_face_in_region_order() -> None:
    c = strips()
    origins, directions = [[6, 0, 3], [1, 0, 3]], [[0, 0, -1]] * 2
    nearest = kata.ray_hits(c, "skin", origins, directions, region="outer")
    assert nearest["ray"].tolist() == [0]
    assert nearest["face"].tolist() == [5]
    assert kata.address(c, "skin", {"face": 5, "barycentric": nearest["barycentric"][0].tolist()})["face_id"] == 15
    np.testing.assert_allclose(nearest["barycentric"][0], [0.5, 0.5, 0])
    every = kata.ray_hits(c, "skin", origins, directions, region="outer", all_hits=True)
    assert every["face"].tolist() == [5, 4]
    assert every["distance"].tolist() == [1, 1]


def test_all_hits_go_nearest_first() -> None:
    c = strips()
    origins = [[1.5, 0, 2], [4.5, 0, 2], [1.5, 0, -1], [1.5, 0, 1]]
    directions = [[0, 0, -3], [0, 0, 1], [0, 0, 4], [0, 0, -1]]
    every = kata.ray_hits(c, "skin", origins, directions, all_hits=True)
    assert by_ray(every, "distance", 4) == [[1, 2], [], [1, 2], [0, 1]]
    assert by_ray(every, "face", 4) == [[3, 0], [], [0, 3], [3, 0]]
    nearest = kata.ray_hits(c, "skin", origins, directions)
    first = np.flatnonzero(np.diff(every["ray"], prepend=-1))
    for key in ["ray", "face", "distance", "barycentric", "point", "normal"]:
        np.testing.assert_array_equal(nearest[key], every[key][first])


def test_deep_stack_keeps_every_triangle() -> None:
    heights = np.random.default_rng(7).permutation(513)
    points = np.tile([[0, 0, 0], [2, 0, 0], [0, 2, 0]], (len(heights), 1)).astype(float)
    points[:, 2] = np.repeat(heights, 3)
    faces = np.arange(len(points)).reshape(-1, 3)
    every = kata.ray_hits(points, faces, [[0.5, 0.5, -1]], [[0, 0, 1]], all_hits=True)
    np.testing.assert_array_equal(every["face"], np.argsort(heights))


def triangle_soup(rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray]:
    centres = rng.uniform(-1, 1, (count, 1, 3))
    points = (centres + rng.normal(0, 0.15, (count, 3, 3))).reshape(-1, 3).astype(np.float32)
    return points, np.arange(len(points)).reshape(-1, 3)


def brute_force(points: np.ndarray, faces: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> list[float]:
    """Every distance along a unit direction where the ray crosses a face, by Moller-Trumbore in float64."""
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


def test_random_faces_match_an_independent_intersection() -> None:
    rng = np.random.default_rng(3)
    points, faces = triangle_soup(rng, 400)
    origins = rng.uniform(-1.5, 1.5, (300, 3)).astype(np.float32)
    directions = rng.normal(size=(300, 3)).astype(np.float32)
    every = kata.ray_hits(points, faces, origins, directions, all_hits=True)
    units = directions / np.linalg.norm(directions.astype(float), axis=1, keepdims=True)
    for i in range(len(origins)):
        expected = brute_force(points, faces, origins[i], units[i])
        np.testing.assert_allclose(every["distance"][every["ray"] == i], expected, rtol=1e-5, atol=1e-6)
    a, b, c = (points[faces[every["face"], k]] for k in range(3))
    w = every["barycentric"]
    np.testing.assert_allclose(w[:, :1] * a + w[:, 1:2] * b + w[:, 2:] * c, every["point"], atol=1e-5)
    np.testing.assert_allclose(
        origins[every["ray"]] + units[every["ray"]] * every["distance"][:, None], every["point"], atol=1e-5
    )


def test_posed_arrays_match_the_part() -> None:
    c = strips()
    part = c.part("skin")
    origins, directions = np.array([[1.5, 0, 2], [6, 0, 3]]), [[0, 0, -1]] * 2
    from_part = kata.ray_hits(c, "skin", origins, directions, all_hits=True)
    from_arrays = kata.ray_hits(part.positions, part.indices, origins, directions, all_hits=True)
    for key, value in from_part.items():
        np.testing.assert_array_equal(value, from_arrays[key])


def test_flat_and_degenerate_faces_are_never_hit() -> None:
    points = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 1], [0, 2, 1], [2, 0, 1]]
    faces = [[0, 1, 2], [3, 4, 5], [0, 0, 3]]
    origins = np.array([[0, 0, 2], [1, 1, -1], [0, 0, 0.5], [-1, 0.5, 0]])
    directions = [[0, 0, -1], [0, 0, 1], [0, 1, 0], [1, 0, 0]]
    hits = kata.ray_hits(points, faces, origins, directions)
    assert hits["ray"].tolist() == [0, 1]
    assert hits["face"].tolist() == [1, 0]
    assert hits["normal"].tolist() == [[0, 0, -1], [0, 0, 1]]


def test_no_rays_and_empty_region() -> None:
    c = kata.Character().with_part(
        "skin",
        kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], regions={"empty": np.empty(0, dtype=np.int32)}),
    )
    assert kata.ray_hits(c, "skin", np.empty((0, 3)), np.empty((0, 3)))["ray"].tolist() == []
    assert kata.ray_hits(c, "skin", [[0, 0, 1]], [[0, 0, -1]], region="empty", all_hits=True)["ray"].tolist() == []


@pytest.mark.parametrize(
    ("origins", "directions", "region", "says"),
    [
        ([[0, 0, 0]], np.empty((0, 3)), None, "one direction per origin"),
        ([[0, 0, 0]], [[0, 0, 0]], None, "direction 0"),
        ([[np.nan, 0, 0]], [[0, 0, 1]], None, "origin 0"),
        ([[0, 0, 0]], [[0, 0, 1]], "missing", "no region missing"),
    ],
)
def test_invalid_rays_say_what_to_change(origins: Any, directions: Any, region: str | None, says: str) -> None:  # noqa: ANN401
    with pytest.raises(kata.KataError, match=says):
        kata.ray_hits(strips(), "skin", origins, directions, region=region)
