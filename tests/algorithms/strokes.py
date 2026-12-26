"""Looking at strokes as a picture shows them."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from kata import Geometry
from kata.algorithms import mesh
from kata.core import packing
from kata.kernels.stroke import Surface


def in_state(g: Geometry, state: str | None) -> Geometry:
    return g.replace(point={"position": g.point["position"] + g.point[f"morph/{state}"]}) if state else g


def seen_uv(g: Geometry, xy: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """The UV that shows at some x and y from the front, and nan where nothing is."""
    hits = mesh.ray_hits(g, origins=np.c_[xy, np.ones(len(xy))], directions=[[0, 0, -1.0]] * len(xy))
    order = np.lexsort((hits["distance"], hits["ray"]))
    ray, first = np.unique(hits["ray"][order], return_index=True)
    rows = order[first]
    found = np.full((len(xy), 2), np.nan)
    corners = g.corner["uv"].reshape(-1, 3, 2)[hits["triangle_row"][rows]]
    found[ray] = np.einsum("nk,nkc->nc", hits["barycentric"][rows], corners)
    return found


def spans(g: Geometry, *, x: float, state: str | None = None, step: float = 2e-5) -> list[tuple[float, float]]:
    """Where a part covers the line at one x from the front, from below to above."""
    shown = in_state(g, state)
    y = np.arange(shown.point["position"][:, 1].min() - step, shown.point["position"][:, 1].max() + 2 * step, step)
    there = np.r_[False, ~np.isnan(seen_uv(shown, np.c_[np.full(len(y), x), y])[:, 0]), False]
    ends = np.flatnonzero(np.diff(there.astype(int)))
    return [(float(y[a]), float(y[b - 1])) for a, b in ends.reshape(-1, 2)]


def off_skin(g: Geometry, driver: Geometry, state: str | None = None) -> np.ndarray[Any, Any]:
    """How far the points of a part and the middles of its faces are from the skin."""
    part, skin = in_state(g, state), in_state(driver, state)
    points = part.point["position"].astype(float)
    both = np.r_[points, points[packing.triangles(part)].mean(axis=1)]
    at = skin.point["position"].astype(float)
    surface = Surface(at, packing.triangles(skin), {}, np.zeros_like(at))
    return np.asarray(np.linalg.norm(surface.nearest(both).read(at) - both, axis=1))


def longest_edge(g: Geometry, state: str | None = None) -> float:
    corners = in_state(g, state).point["position"][packing.triangles(g)]
    return float(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max())


def mixed(g: Geometry, weights: Mapping[str, float]) -> Geometry:
    """A part with several of its morphs on, those it has."""
    shifts = [part * g.point[f"morph/{name}"] for name, part in weights.items() if f"morph/{name}" in g.point]
    return g.replace(point={"position": g.point["position"] + np.sum(shifts, axis=0)}) if shifts else g


def covered(g: Geometry, driver: Geometry, weights: Mapping[str, float]) -> float:
    """How much of a part the skin hides from the front with some morphs on, 0 to 1."""
    part, skin = mixed(g, weights), mixed(driver, weights)
    corners = part.point["position"].astype(float)[packing.triangles(part)]
    spots = np.concatenate(
        [np.einsum("k,nkc->nc", w, corners) for w in ([1 / 3] * 3, [0.8, 0.1, 0.1], [0.1, 0.1, 0.8])]
    )
    hits = mesh.ray_hits(skin, origins=spots + np.array([0, 0, 1e-6]), directions=[[0, 0, 1.0]] * len(spots))
    return len(np.unique(hits["ray"])) / len(spots)
