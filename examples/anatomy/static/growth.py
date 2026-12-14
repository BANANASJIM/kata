"""Route a connected core for each guide and flood through shared faces."""

from heapq import heappop, heappush

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from examples.anatomy.bundles import adjacency, field, route
from examples.anatomy.specimen import Array, Config, Groups


def core(points: Array, edges: Array, score: Array, guide: Array, volume: Array) -> Array:
    # A cavity or a previous core can separate the ends of a guide.
    allowed = np.flatnonzero(np.isfinite(score))
    index = np.full(len(score), -1)
    index[allowed] = np.arange(len(allowed))
    local = index[edges]
    links = edges[np.all(local >= 0, axis=1)]
    a, b = index[links].T
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(allowed),) * 2)
    _, groups = connected_components(graph, directed=False)
    mass = np.bincount(groups, weights=volume[allowed] * (score[allowed] < 1))
    inside = allowed[(groups == mass.argmax()) & (score[allowed] < 1)]
    ends = [inside[np.linalg.norm(points[inside] - pt, axis=1).argmin()] for pt in guide]
    if ends[0] == ends[1]:
        return np.array(ends[:1])
    cost = np.linalg.norm(points[links[:, 0]] - points[links[:, 1]], axis=1)
    cost *= 1 + score[links].mean(axis=1) ** 2
    return np.array(route(links, cost, *ends))


def flood(labels: Array, edges: Array, scores: Groups) -> None:
    neighbors: list[list[int]] = [[] for _ in labels]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    queue = [(0.0, i, label) for i, label in enumerate(labels) if label in scores]
    visited = np.zeros(len(labels), dtype=bool)
    while queue:
        level, i, label = heappop(queue)
        if visited[i]:
            continue
        visited[i] = True
        labels[i] = label
        for j in neighbors[i]:
            if labels[j] == "support" and (s := scores[label][j]) < 1:
                heappush(queue, (max(level, s), j, label))


def grow(labels: Array, rows: Groups, xyz: Array, cells: Array, guides: Config) -> Config:
    points = xyz[cells].mean(axis=1)
    volume = np.linalg.det(xyz[cells[:, 1:]] - xyz[cells[:, 0, None]]) / 6
    edges, _, _ = adjacency(cells)
    edges = edges[(labels[edges] == "support").all(axis=1)]
    scores = {}
    fibers = {}
    for name, (start, end, radius) in guides.items():
        path = np.array([rows[key] + offset for key, *offset in (start, end)])
        for suffix, sign in [(".L", 1), (".R", -1)]:
            key = name + suffix
            guide = path * [sign, 1, 1]
            distance, _ = field(points, guide)
            score = distance / radius
            score[(points[:, 0] * sign <= 0) | (labels != "support")] = np.inf
            if score.min() >= 1:
                msg = f"No interior tissue along {key}"
                raise ValueError(msg)
            labels[core(points, edges, score, guide, volume)] = key
            scores[key] = score
            fibers[key] = (guide[1] - guide[0]).tolist()
    flood(labels, edges, scores)
    return fibers
