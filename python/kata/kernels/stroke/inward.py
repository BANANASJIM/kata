"""How a piece of skin gets narrower without leaving the skin."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.stroke.line import Anchors

if TYPE_CHECKING:
    from numpy.typing import NDArray

type Array = NDArray[np.float64]
# How many triangles a point goes through on its way in at most, and when it is on a corner of one, in steps.
_THROUGH = 64
_ON = 1e-6
# An edge inside a piece is of two triangles.
_BOTH = 2


@dataclass(frozen=True)
class Inward:
    """The way of each point of a piece straight to the middle of the stroke, through the triangles it lies in.

    `share` falls from 1 at the point along the first axis, with the places the way has got to there. It ends early
    where the skin ends or folds over.
    """

    share: Array
    ids: NDArray[np.intp]
    weights: Array

    @classmethod
    def of(cls, flat: Array, triangles: NDArray[np.intp], rim: NDArray[np.intp]) -> Inward:
        """The ways over a piece laid out flat, by how far along and off the middle its points are.

        What lies on the edge of an opening that cuts the stroke through goes along that edge, and stays at the opening.
        """
        count = len(flat)
        corners = flat[triangles]
        turn = np.sign(_cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
        edge = np.roll(corners, -1, axis=1) - corners
        # Out of each triangle over each of its edges, for a way towards the middle from either side.
        out = np.stack([edge[..., 1], -edge[..., 0]], axis=2) * turn[:, None, None]
        out /= np.maximum(np.linalg.norm(out, axis=2, keepdims=True), np.finfo(float).tiny)
        beside = _neighbours(triangles)
        start = np.full((2, count), -1)
        for row, way in enumerate((1.0, -1.0)):
            leaves = -way * out[..., 1]
            for corner in range(3):
                # A way that leaves over neither edge at this corner goes into the triangle.
                into = (turn != 0) & (leaves[:, corner] <= _ON) & (leaves[:, corner - 1] <= _ON)
                start[row, triangles[into, corner]] = np.flatnonzero(into)
        off = np.abs(flat[:, 1])
        sign = np.where(flat[:, 1] < 0, -1.0, 1.0)
        side = (sign < 0).astype(int)
        at, inside = flat.copy(), start[side, np.arange(count)]
        inside[off <= _ON] = -1
        ids, weights = np.repeat(np.arange(count)[:, None], 3, axis=1), np.tile([1.0, 0.0, 0.0], (count, 1))
        found = [(np.ones(count), ids, weights)]
        for _ in range(_THROUGH):
            go = np.flatnonzero(inside >= 0)
            if not len(go):
                break
            t = inside[go]
            leaves = -sign[go, None] * out[t][..., 1]
            gap = np.einsum("nkc,nkc->nk", corners[t] - at[go, None], out[t])
            steps = np.where(leaves > _ON, np.maximum(gap, 0) / np.maximum(leaves, _ON), np.inf)
            over = steps.argmin(axis=1)
            left = np.abs(at[go, 1])
            step = np.minimum(steps[np.arange(len(go)), over], left)
            at[go, 1] -= sign[go] * step
            ids, weights = ids.copy(), weights.copy()
            ids[go], weights[go] = triangles[t], _barycentric(corners[t], at[go])
            share = np.divide(np.abs(at[:, 1]), off, out=np.ones(count), where=off > _ON)
            found.append((share, ids, weights))
            on = weights[go] > 1 - _ON
            arrived = ids[go, on.argmax(axis=1)]
            after = np.where(on.any(axis=1), start[side[go], arrived], beside[t, over])
            # Over a fold the next triangle lies on the side one comes from.
            same = (after >= 0) & (turn[after] == turn[t])
            done = left - step <= _ON
            inside[go] = np.where(done | ~same, -1, after)
        ways = cls(*(np.stack([one[k] for one in found]) for k in range(3)))
        return ways if not len(rim) else ways.but(cls.over(flat[:, 1], rim))

    @classmethod
    def over(cls, x: Array, rim: NDArray[np.intp]) -> Inward:
        """The ways along an edge of points this far off the middle, given as pairs of them."""
        count, off = len(x), np.abs(x)
        after = np.full((2, count), -1)
        for row, way in enumerate((1.0, -1.0)):
            value = way * x
            for a, b in (rim.T, rim.T[::-1]):
                nearer = value[b] < value[a]
                # Of two neighbours the one further in.
                order = np.argsort(-value[b[nearer]], kind="stable")
                after[row, a[nearer][order]] = b[nearer][order]
        side = (x < 0).astype(int)
        at = np.where(off > _ON, np.arange(count), -1)
        ids, weights = np.repeat(np.arange(count)[:, None], 3, axis=1), np.tile([1.0, 0.0, 0.0], (count, 1))
        found = [(np.ones(count), ids, weights)]
        for _ in range(_THROUGH):
            go = np.flatnonzero(at >= 0)
            go = go[after[side[go], at[go]] >= 0]
            if not len(go):
                break
            here, there = at[go], after[side[go], at[go]]
            sign = np.where(x[go] < 0, -1.0, 1.0)
            near, far = sign * x[here], sign * x[there]
            part = np.where(far < 0, near / np.maximum(near - far, _ON), 1.0)
            ids, weights = ids.copy(), weights.copy()
            ids[go] = np.stack([here, there, there], axis=1)
            weights[go] = np.stack([1 - part, part, np.zeros(len(go))], axis=1)
            share = found[-1][0].copy()
            share[go] = np.maximum(far, 0) / off[go]
            found.append((share, ids, weights))
            at = np.full(count, -1)
            at[go] = np.where(far > _ON, there, -1)
        return cls(*(np.stack([one[k] for one in found]) for k in range(3)))

    def but(self, other: Inward) -> Inward:
        """These ways, and the other ones where they reach the middle."""
        taken = other.share[-1] <= _ON
        size = max(len(self.share), len(other.share))
        own, theirs = (
            [np.concatenate([value, np.repeat(value[-1:], size - len(value), axis=0)]) for value in ways]
            for ways in ((self.share, self.ids, self.weights), (other.share, other.ids, other.weights))
        )
        return Inward(
            *(np.where(taken.reshape(1, -1, *[1] * (a.ndim - 2)), b, a) for a, b in zip(own, theirs, strict=True))
        )

    def at(self, share: Array) -> Anchors:
        """Where on the piece each point is when it has gone in so far, or as far as its way goes."""
        rows = np.arange(len(share))
        share = np.maximum(share, self.share.min(axis=0))
        after = np.minimum((self.share > share).sum(axis=0), len(self.share) - 1)
        before = np.maximum(after - 1, 0)
        near, far = self.share[before, rows], self.share[after, rows]
        part = np.divide(near - share, near - far, out=np.zeros(len(share)), where=near > far)[:, None]
        ids = np.concatenate([self.ids[before, rows], self.ids[after, rows]], axis=1)
        return Anchors(
            ids, np.concatenate([self.weights[before, rows] * (1 - part), self.weights[after, rows] * part], 1)
        )


def _cross(a: Array, b: Array) -> Array:
    return np.asarray(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])


def _barycentric(corners: Array, points: Array) -> Array:
    """Weights of the corners of flat triangles for a point in each."""
    a, b, c = (corners[:, k] - points for k in range(3))
    parts = np.maximum(
        np.stack([_cross(b, c), _cross(c, a), _cross(a, b)], axis=1) * np.sign(_cross(b - a, c - a))[:, None], 0
    )
    return np.asarray(parts / np.maximum(parts.sum(axis=1, keepdims=True), np.finfo(float).tiny))


def _neighbours(triangles: NDArray[np.intp]) -> NDArray[np.intp]:
    """The triangle over each edge of each triangle, or -1 where there is none or more than one."""
    edges = np.sort(np.stack([triangles, np.roll(triangles, -1, axis=1)], axis=2), axis=2).reshape(-1, 2)
    _, group, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(group.reshape(-1), kind="stable")
    first = np.flatnonzero(count[group.reshape(-1)[order]] == _BOTH)[::_BOTH]
    beside = np.full(len(edges), -1)
    one, other = order[first], order[first + 1]
    beside[one], beside[other] = other // 3, one // 3
    return beside.reshape(-1, 3)
