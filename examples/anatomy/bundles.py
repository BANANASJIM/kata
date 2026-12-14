"""Route muscle cores through tissue, from one pinned boundary triangle to another."""

from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .specimen import DATA, Array, Config, Domain


def adjacency(cells: Array) -> tuple[Array, Array, Array]:
    faces = np.sort(cells[:, list(combinations(range(4), 3))].reshape(-1, 3))
    _, owners, counts = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
    internal = counts[owners] > 1
    order = np.argsort(owners)
    return order[internal[order]].reshape(-1, 2) // 4, faces[~internal], np.flatnonzero(~internal) // 4


def field(points: Array, guides: Array) -> tuple[Array, Array]:
    segments = np.diff(guides, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    tangents = segments / lengths[:, None]
    rays = points[:, None] - guides[:-1]
    along = np.clip((rays * tangents).sum(2), 0, lengths)
    distance = np.linalg.norm(rays - along[:, :, None] * tangents, axis=2)
    closest = distance.argmin(1)
    return distance.min(1), tangents[closest]


def attachment(domain: Domain, surfaces: tuple[Array, Array], bone: str, target: Array) -> tuple[Array, int]:
    boundary, owners = surfaces
    ids = np.flatnonzero(np.isin(boundary, domain.pins[bone]).all(1))
    faces = boundary[ids]
    centers = domain.nodes[faces].mean(1)
    index = ids[np.linalg.norm(centers - target, axis=1).argmin()]
    return boundary[index], int(owners[index])


def route(edges: Array, costs: Array, start: int, end: int) -> list[int]:
    lhs, rhs = edges.T
    graph = csr_matrix((costs, (lhs, rhs)), shape=(edges.max() + 1,) * 2)
    _, prev = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    path = [end]
    while path[-1] != start:
        predecessor = int(prev[path[-1]])
        if predecessor < 0:
            msg = "Blocked muscle route"
            raise ValueError(msg)
        path.append(predecessor)
    return path[::-1]


def bundles(domain: Domain, routes: Config) -> tuple[Array, Config, Config]:
    cells = domain.cells
    centers = domain.nodes[cells].mean(1)
    edges, boundary, owners = adjacency(cells)
    length = np.linalg.norm(centers[edges[:, 0]] - centers[edges[:, 1]], axis=1)
    core = np.full(len(cells), "", dtype=object)
    center, radii, pad = DATA["regions_mm"]["pad.chest"]
    scores = {"support": np.ones(len(cells)), "pad.chest": np.linalg.norm((centers - center) / radii, axis=1)}
    fibers = {"support": DATA["support_fiber"], "pad.chest": pad}
    records: Config = {}
    for name, paths in routes.items():
        scores[name] = np.full(len(cells), np.inf)
        fibers[name] = np.zeros_like(centers)
        occupied = core != ""
        records[name] = []
        available = ~occupied[owners]
        surfaces = boundary[available], owners[available]
        for origin, insertion, radius, guide in paths:
            a, start = attachment(domain, surfaces, origin, guide[0])
            b, end = attachment(domain, surfaces, insertion, guide[-1])
            guides = np.vstack((domain.nodes[a].mean(0), guide[1:-1], domain.nodes[b].mean(0)))
            distance, tangent = field(centers, guides)
            normalized = distance / radius
            cost = length * (1 + normalized[edges].mean(1) ** 2)
            cost[occupied[edges].any(1)] = np.inf
            path = route(edges, cost, start, end)
            core[path] = name
            records[name].append(
                {"origin": a.tolist(), "insertion": b.tolist(), "structures": [origin, insertion], "cells": path}
            )
            near = normalized < scores[name]
            scores[name][near] = normalized[near]
            fibers[name][near] = tangent[near]
    labels = np.array(list(scores))[np.argmin(list(scores.values()), axis=0)]
    labels[core != ""] = core[core != ""]
    for name in routes:
        fibers[name] = fibers[name][labels == name].tolist()
    return labels, fibers, records
