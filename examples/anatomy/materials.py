"""Assign each tet once. Split only interface nodes surrounded by released tissues."""

from collections import defaultdict
from collections.abc import Iterator
from itertools import combinations

import numpy as np

from .specimen import DATA, MM, Array, Config, Groups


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


def split(
    points: Array, cells: Array, labels: Array, protected: set[int], released: set[str]
) -> tuple[Array, Array, Config]:
    copies = duplicates(len(points), cells, labels, protected, released)
    nodes = np.vstack((points, points[[i for i, _ in copies]]))
    divided = cells.copy()
    patches: Config = {}
    for t, (cell, name) in enumerate(zip(cells, labels, strict=True)):
        divided[t] = [copies.get((i, name), i) for i in cell]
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
        patch = patches.setdefault(f"{left}/{right}", {"faces": [], "bond": DATA["fascia"]})
        patch["faces"].append(np.array([master, slave]).tolist())
    return nodes, divided, patches


def tissues(
    points: Array, cells: Array, pins: Groups, controls: int, released: list[list[str]]
) -> tuple[Array, Array, Config]:
    labels, fibers = partition(points, cells)
    protected = set(np.concatenate(list(pins.values()))) | set(range(controls))
    nodes, divided, patches = points, cells, {}
    for group in released:
        nodes, divided, faces = split(nodes, divided, labels, protected, set(group))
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
