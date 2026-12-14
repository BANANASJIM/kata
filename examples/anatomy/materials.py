"""Assign each tet once. Split only interface nodes surrounded by released tissues."""

from collections import defaultdict
from collections.abc import Iterator
from itertools import combinations

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from .specimen import DATA, MM, Array, Config, Domain


def partition(points: Array, cells: Array) -> tuple[Array, Config]:
    centers = points[cells].mean(1)
    scores = {"support": np.ones(len(cells))}
    fibers = {"support": DATA["support_fiber"]}
    for name, (center, radii, fiber) in DATA["regions_mm"].items():
        scores[name] = np.linalg.norm((centers - center) / radii, axis=1)
        fibers[name] = fiber
    labels = np.array(list(scores))[np.argmin(list(scores.values()), axis=0)]
    return labels, fibers


def interfaces(cells: Array, labels: Array) -> Iterator[tuple[tuple[int, ...], str, str, Array]]:
    adj = {}
    for t, (cell, name) in enumerate(zip(cells, labels, strict=True)):
        for face in combinations(cell, 3):
            key = tuple(sorted(face))
            if key not in adj:
                adj[key] = t
                continue
            other = adj.pop(key)
            left, right = sorted((labels[other], name))
            if left != right:
                yield key, left, right, cell if name == right else cells[other]


def duplicates(
    count: int, cells: Array, labels: Array, protected: set[int], released: set[str]
) -> dict[tuple[int, str], int]:
    material = defaultdict(set)
    for tet, name in zip(cells, labels, strict=True):
        for node in tet:
            material[node].add(name)
    copies: dict[tuple[int, str], int] = {}
    for node, names in material.items():
        if node not in protected and names <= released:
            for name in sorted(names)[1:]:
                copies[node, name] = count + len(copies)
    return copies


def opens(normals: list[Array], margin: float) -> bool:
    # The shortest vector with unit projection on every face maximizes the
    # worst opening cosine. A reentrant fan may have no common outward ray.
    constraint = LinearConstraint(np.array(normals), 1, np.inf)
    fit = minimize(lambda v: v @ v, np.zeros(3), jac=lambda v: 2 * v, constraints=constraint)
    return bool(fit.success and np.linalg.norm(fit.x) * margin <= 1)


def opening_nodes(domain: Domain, labels: Array, copies: dict[tuple[int, str], int]) -> dict[tuple[int, str], int]:
    fans = defaultdict(list)
    for face, _, right, cell in interfaces(domain.cells, labels):
        active = [i for i in face if (i, right) in copies]
        if active:
            a, b, c = domain.nodes[list(face)]
            normal = np.cross(b - a, c - a)
            normal *= np.sign(normal @ (domain.nodes[cell].mean(0) - a)) / np.linalg.norm(normal)
            for i in active:
                fans[i, right].append(normal)
    keys = [key for key, fan in fans.items() if opens(fan, DATA["opening_cosine"])]
    return {key: len(domain.nodes) + i for i, key in enumerate(keys)}


def split(domain: Domain, labels: Array, released: set[str], *, guarded: bool) -> tuple[Array, Array, Config]:
    points, cells = domain.nodes, domain.cells
    protected = set(np.concatenate(list(domain.pins.values()))) | set(range(len(domain.skin.positions)))
    copies = duplicates(len(points), cells, labels, protected, released)
    if guarded:
        copies = opening_nodes(domain, labels, copies)
    nodes = np.vstack((points, points[[i for i, _ in copies]]))
    divided = cells.copy()
    patches: Config = {}
    for t, (cell, name) in enumerate(zip(cells, labels, strict=True)):
        divided[t] = [copies.get((i, name), i) for i in cell]
    settings = DATA["sliding"] if guarded else {"bond": DATA["fascia"]}
    for key, left, right, cell in interfaces(cells, labels):
        master = [copies.get((i, left), i) for i in key]
        slave = [copies.get((i, right), i) for i in key]
        if master == slave:
            continue
        a, b, c = points[list(key)]
        side = points[cell].mean(0) - a
        if np.cross(b - a, c - a) @ side < 0:
            master.reverse()
            slave.reverse()
        patch = patches.setdefault(f"{left}/{right}", {"faces": [], **settings})
        patch["faces"].append(np.array([master, slave]).tolist())
    return nodes, divided, patches


def tissues(
    domain: Domain,
    released: list[list[str]],
    assignment: tuple[Array, Config] | None,
    *,
    guarded: bool,
) -> tuple[Array, Array, Config]:
    labels, fibers = assignment or partition(domain.nodes, domain.cells)
    nodes, divided, patches = domain.nodes, domain.cells, {}
    for group in released:
        current = domain._replace(nodes=nodes, cells=divided)
        nodes, divided, faces = split(current, labels, set(group), guarded=guarded)
        patches.update(faces)
    blocks = {}
    for name, fiber in fibers.items():
        kind = "pad" if name.startswith("pad.") else "support" if name == "support" else "muscle"
        blocks[name] = {
            "cells": divided[labels == name].tolist(),
            "fiber": fiber,
            "stretch": 1,
            **DATA["materials"][kind],
        }
    return (
        nodes,
        divided,
        {
            "nodes": (nodes / MM).tolist(),
            "blocks": blocks,
            "patches": patches,
            "skin": DATA["skin"],
            "solver": DATA["solver"],
        },
    )
