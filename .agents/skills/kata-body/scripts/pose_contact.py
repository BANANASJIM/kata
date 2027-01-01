"""Part walls that touch in a posed cage. Millimetres."""

from collections.abc import Callable

import numpy as np

import kata
from kata.algorithms import mesh
from pose_branches import FOOT, HAND, Array, moved, vertices


def touching(g: kata.Geometry, p: Array) -> Array:
    """Pairs of face rows that cross or touch with the points at `p`."""
    contacts = mesh.intersecting_faces(moved(g, p))
    pairs = np.concatenate([contacts["crossing"], contacts["touching"]], axis=0)
    index = {key: i for i, key in enumerate(g.face["id"])}
    return np.array([[index[a], index[b]] for a, b in pairs], int).reshape(-1, 2)


def digit_faces(g: kata.Geometry, name: str) -> Array:
    """The faces of one finger or toe with its nail."""
    shaft = ("finger_" if name in HAND else "") + name
    return np.asarray(g.face["region/" + shaft + ".L"] | g.face["region/nail_" + name + ".L"])


def separate(
    g: kata.Geometry, p: Array, guess: Array, project: Callable[[Array, Array], Array], *, hand: bool
) -> Array:
    """Move neighbouring digits apart, and give a rolled nail its own shape back, until nothing touches."""
    q = vertices(g)
    owner = np.full(len(q), -1)
    for j, name in enumerate(HAND if hand else FOOT):
        owner[digit_faces(g, name)] = j
    for _ in range(12):
        pairs = touching(g, p)
        if not len(pairs):
            break
        delta = np.zeros_like(p)
        for i, j in pairs:
            a, b = owner[i], owner[j]
            if a >= 0 and b >= 0 and a != b:
                sign = np.sign(a - b) * (-1 if hand else 1)
                delta[q[i], 0] = sign * 0.12
                delta[q[j], 0] = -sign * 0.12
            else:
                ids = np.unique(q[[i, j]])
                v = guess[ids] - p[ids]
                delta[ids] = (v - v.mean(0)) * 0.32
        p = project(p + delta, q)
    return p
