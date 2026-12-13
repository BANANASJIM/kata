"""Conforming triangle refinement for editable skinned parts."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

import kata

type Indices = NDArray[np.intp]
type Mask = NDArray[np.bool_]
type Matrix = NDArray[np.float64]
type Anchor = tuple[int, tuple[float, float, float]]

_INTERIOR = 2
_TOLERANCE = 1e-7


@dataclass
class _Split:
    edges: Indices
    triangles: Indices
    parents: Indices
    opposite: Indices
    incidence: Indices


def _split(tri: Indices, active: Mask) -> _Split:
    # Edge i is opposite corner i. Selecting both endpoints yields exactly
    # 0, 1 or 3 cuts per triangle. A shared edge gets one new vertex.
    pairs = np.stack((np.roll(tri, 1, axis=1), np.roll(tri, -1, axis=1)), axis=2)
    cuts = active[pairs].all(axis=2)
    edges, ids = np.unique(np.sort(pairs[cuts], axis=1), axis=0, return_inverse=True)
    ids = ids.ravel()
    mid = np.full_like(tri, -1)
    mid[cuts] = len(active) + ids
    full = cuts.all(axis=1)
    partial = cuts.any(axis=1) & ~full
    single, corner = np.nonzero(cuts & partial[:, None])
    i, j, k = (tri[single, (corner + s) % 3] for s in range(3))
    m = mid[single, corner]
    faces = [tri[~cuts.any(axis=1)], np.c_[i, j, m], np.c_[i, m, k], mid[full]]
    faces.extend(np.c_[tri[full, s], mid[full, (s + 2) % 3], mid[full, (s + 1) % 3]] for s in range(3))
    whole = np.flatnonzero(full)
    parents = np.concatenate([np.flatnonzero(~cuts.any(axis=1)), single, single, *([whole] * 4)])
    return _Split(edges, np.vstack(faces), parents, tri[cuts], ids)


def _anchors(part: kata.Part, split: _Split) -> dict[str, Anchor]:
    # Re-express each anchor in the child triangle's parameter domain.
    # This works for both vertex labels and points inside a triangle.
    out = {}
    n = len(part.positions)
    triangles = part.indices
    for key, (parent, bary) in part.landmarks.items():
        corners = triangles[parent]
        for child in np.flatnonzero(split.parents == parent):
            vertices = split.triangles[child]
            basis = (vertices[:, None] == corners).astype(float)
            new = vertices >= n
            ends = split.edges[vertices[new] - n]
            basis[new] = (ends[:, :, None] == corners).mean(axis=1)
            weights = np.linalg.solve(basis.T, bary)
            if weights.min() >= -_TOLERANCE:
                weights = np.maximum(weights, 0)
                a, b, c = weights / weights.sum()
                out[key] = (int(child), (float(a), float(b), float(c)))
                break
        else:
            msg = f"Check barycentric coordinates of landmark {key} on triangle {parent}"
            raise ValueError(msg)
    return out


def _loop(tri: Indices, split: _Split, active: Mask, smooth: float) -> tuple[Indices, Indices, Matrix]:
    """Loop stencils with the boundary rule only on complete selected arcs."""
    ends = split.edges
    count = np.bincount(split.incidence, minlength=len(ends))
    if (count > _INTERIOR).any():
        msg = "Selected edges must have one or two incident faces"
        raise ValueError(msg)
    n = len(active)
    degree = np.bincount(ends.ravel(), minlength=n)
    boundary = np.bincount(ends[count == 1].ravel(), minlength=n)
    # Lock old vertices with any unselected neighbor.
    fixed = np.unique(tri[~active[tri].all(axis=1)])
    moves = active & (degree > 0)
    moves[fixed] = False
    valence = np.maximum(degree, 1)
    beta = (5 / 8 - (3 / 8 + np.cos(math.tau / valence) / 4) ** 2) / valence
    old = ends.ravel()
    new = n + np.arange(len(ends))
    weight = np.where(boundary[old] == 0, beta[old], np.repeat(count == 1, 2) / 8)
    weight *= moves[old] * smooth
    across = ((count == _INTERIOR) & moves[ends].all(axis=1)) * (smooth / 8)
    rows = np.concatenate([np.arange(n), old, new.repeat(2), n + split.incidence])
    cols = np.concatenate([np.arange(n), ends[:, ::-1].ravel(), old, split.opposite])
    retain = 1 - np.bincount(old, weights=weight, minlength=n)
    values = np.concatenate([retain, weight, (0.5 - across).repeat(2), across[split.incidence]])
    return rows, cols, values[:, None]


def subdivide(part: kata.Part, vertices: ArrayLike | None = None, *, smooth: float = 1.0) -> kata.Part:
    """Split edges with both endpoints selected. Supply a boolean per vertex.

    Old vertex IDs survive. Omitted mask selects everything. Use smooth=0
    for exact piecewise linear refinement or 1 for Loop subdivision. Partial
    one-rings are pinned. UVs, attributes and authored normals use linear
    interpolation. Positions and expression displacements use the same
    stencils. Skin weights are blended by joint and packed to four influences.
    Triangle regions and barycentric landmarks follow the new connectivity.
    External face references must be refreshed by the caller.
    """
    n = len(part.positions)
    active = np.ones(n, dtype=bool) if vertices is None else np.asarray(vertices)
    if active.dtype != bool or active.shape != (n,) or not math.isfinite(smooth):
        msg = f"Provide a boolean mask of length {n} and finite smoothing strength"
        raise ValueError(msg)
    tri = part.indices.astype(np.intp)
    split = _split(tri, active)
    if not len(split.edges):
        return part
    rows, cols, weights = _loop(tri, split, active, smooth)

    def stencil(data: ArrayLike) -> Matrix:
        src = np.asarray(data, dtype=float)
        dst = np.zeros((n + len(split.edges), src.shape[1]))
        np.add.at(dst, rows, src[cols] * weights)
        return dst

    def linear(data: ArrayLike) -> Matrix:
        src = np.asarray(data, dtype=float)
        return np.concatenate((src, src[split.edges].mean(axis=1)))

    normals = part.normals
    if normals is not None:
        normals = linear(normals).astype(np.float32)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    joints, mass = part.joints, part.weights
    if joints is not None and mass is not None:
        ids, inverse = np.unique(joints, return_inverse=True)
        dense = np.zeros((n, len(ids)))
        np.add.at(dense, (np.arange(n)[:, None], inverse.reshape(joints.shape)), mass)
        packed, mass = kata.pack_weights(stencil(dense))
        joints = ids[packed]
    return part.replace(
        positions=stencil(part.positions),
        indices=split.triangles,
        normals=normals,
        uvs=None if part.uvs is None else linear(part.uvs),
        attributes={k: linear(v) for k, v in part.attributes.items()},
        morphs={
            k: kata.Morph(stencil(m.positions), None if m.normals is None else linear(m.normals))
            for k, m in part.morphs.items()
        },
        joints=joints,
        weights=mass,
        regions={k: np.flatnonzero(np.isin(split.parents, v)) for k, v in part.regions.items()},
        landmarks=_anchors(part, split),
        source={"op": "subdivide", "params": {"smooth": smooth, "selected": int(active.sum()), "input": part.source}},
    )
