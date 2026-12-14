"""Route a connected core for each muscle and flood outward through shared faces."""

import itertools
import json
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from examples.anatomy.bundles import adjacency, field, route
from examples.anatomy.specimen import Array, Config, Groups

ATLAS = {
    key: value
    for region in ("upper", "lower")
    for key, value in json.loads(Path(__file__).with_name(region + ".json").read_text()).items()
}
MATERIAL = json.loads(Path(__file__).with_name("tissue.json").read_text())


def guides(rows: Groups) -> dict[str, tuple[Array, float]]:
    return {
        name + suffix: (
            np.array([rows[key] + offsets for key, *offsets in unit["path"]]) * [sign, 1, 1],
            unit["radius_mm"],
        )
        for name, unit in ATLAS.items()
        for suffix, sign in [(".L", 1), (".R", -1)]
    }


def envelope(points: Array, path: Array, radius: float) -> Array:
    distance, _ = field(points, path)
    ends = np.minimum(np.linalg.norm(points - path[0], axis=1), np.linalg.norm(points - path[-1], axis=1))
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    t = np.clip(ends / (MATERIAL["taper"] * length), 0, 1)
    taper = MATERIAL["end_radius"]
    return np.asarray(distance / (radius * (taper + (1 - taper) * t * (2 - t))))


def core(points: Array, graph: csr_matrix, scores: Array, guide: Array) -> Array:
    # Avoid forcing a route through bone or crossing an earlier muscle core.
    _, groups = connected_components(graph, directed=False)
    dist = np.linalg.norm(points[:, None] - guide[[0, -1]], axis=2)
    errors = np.full((groups.max() + 1, 2), np.inf)
    np.minimum.at(errors, groups, dist)
    inside = np.flatnonzero(groups == errors.max(axis=1).argmin())
    ends = inside[dist[inside].argmin(axis=0)]
    if ends[0] == ends[1]:
        return np.array(ends[:1])
    links = np.column_stack(graph.nonzero())
    cost = np.linalg.norm(points[links[:, 0]] - points[links[:, 1]], axis=1)
    cost *= 1 + scores[links].mean(axis=1) ** 2
    return np.array(route(links, cost, *ends))


def flood(labels: Array, graph: csr_matrix, scores: dict[str, dict[int, float]]) -> None:
    queue = [(0.0, i, label) for i, label in enumerate(labels) if label in scores]
    visited = np.zeros(len(labels), dtype=bool)
    while queue:
        level, i, label = heappop(queue)
        if visited[i]:
            continue
        visited[i] = True
        labels[i] = label
        for j in graph.indices[graph.indptr[i] : graph.indptr[i + 1]]:
            if labels[j] == "support" and (s := scores[label].get(j)) is not None:
                heappush(queue, (max(level, s), j, label))


def neighborhood(tree: cKDTree, path: Array, radius: float) -> Array:
    # Restrict graph work to the movement corridor of the guide.
    width = radius + MATERIAL["corridor_mm"]
    samples = np.vstack(
        [np.linspace(a, b, int(np.ceil(np.linalg.norm(b - a) / width)) + 1) for a, b in itertools.pairwise(path)]
    )
    return np.unique(np.concatenate(tree.query_ball_point(samples, np.hypot(width, width / 2))).astype(int))


def grow(labels: Array, rows: Groups, xyz: Array, cells: Array, outer: Array) -> Config:
    points = xyz[cells].mean(axis=1)
    # A deep fat cell may carry a narrow tendon where the support core pinches out.
    available = (labels == "support") | (~outer & np.char.startswith(labels.astype(str), "fat."))
    edges, _, _ = adjacency(cells)
    edges = edges[available[edges].all(axis=1)]
    a, b = edges.T
    graph = csr_matrix((np.ones(len(a), bool), (a, b)), shape=(len(points),) * 2)
    graph = graph + graph.T
    tree = cKDTree(points)
    paths = guides(rows)
    scores = {}
    records = {}
    for name, (path, radius) in sorted(paths.items(), key=lambda item: item[1][1]):
        ids = neighborhood(tree, path, radius)
        side = points[ids, 0] > 0
        ids = ids[(side == name.endswith(".L")) & available[ids]]
        if not len(ids):
            msg = f"No interior tissue near {name}"
            raise ValueError(msg)
        score = envelope(points[ids], path, radius)
        eligible = score < 1
        scores[name] = dict(zip(ids[eligible].tolist(), score[eligible].tolist(), strict=True))
        local = graph[ids][:, ids]
        cost = score + (labels[ids] != "support") * MATERIAL["fat_cost"]
        chain = ids[core(points[ids], local, cost, path)]
        available[chain] = False
        detour, _ = field(points[chain], path)
        labels[chain] = name
        records[name] = {
            "guide_mm": path.tolist(),
            "core": chain,
            "max_deviation_mm": float(detour.max()),
            "end_errors_mm": np.linalg.norm(points[chain[[0, -1]]] - path[[0, -1]], axis=1).tolist(),
        }
    flood(labels, graph, scores)
    return records
