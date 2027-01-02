"""Recover longitudinal paths and transverse stations from triangulated strips."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.stroke.line import Array, read_at, share_along, unit

if TYPE_CHECKING:
    from numpy.typing import NDArray


# Deviation from a right angle and fold across a candidate diagonal, in radians.
_SKEW = np.deg2rad(75.0)
_MAX_FOLD = np.arccos(0.3)
_SHARP = np.deg2rad(70.0)
_CONE = np.deg2rad(200.0)
_MAX_TURN = np.deg2rad(50.0)
_MIN_RUN = 4
_PAIR = 2
_MIN_QUADS = 0.6
_MIN_TRACED_SHARE = 0.6
_PAIR_LENGTH = 0.8
_MIN_SPAN = 0.6
_MAX_AXIAL_SHARE = 0.5
_INSET = 0.002


def corner_angles(points: Array, tri: NDArray[Any]) -> Array:
    angles = np.zeros(len(points))
    for a, b, c in (np.roll(tri, i, axis=1).T for i in range(tri.shape[1])):
        v, w = points[b] - points[a], points[c] - points[a]
        np.add.at(angles, a, np.arctan2(np.linalg.norm(np.cross(v, w), axis=1), (v * w).sum(1)))
    return angles


def _pairs(p: Array, t: NDArray[Any], edges: NDArray[Any], opposite: NDArray[Any]) -> NDArray[Any]:
    a, b, c = p[t].transpose(1, 0, 2)
    normal = unit(np.cross(b - a, c - a))
    left, right = opposite.T
    fold = np.arccos(np.clip((normal[left] * normal[right]).sum(1), -1, 1))
    across = t[opposite].sum(2) - edges.sum(1)[:, None]
    points = p[np.column_stack([edges[:, 0], across[:, 0], edges[:, 1], across[:, 1]])]
    along = unit(np.roll(points, -1, axis=1) - points)
    skew = np.arcsin(np.clip(np.abs((along * np.roll(along, 1, axis=1)).sum(2)), 0, 1)).max(1)
    order = np.argsort(skew + fold / 2, kind="stable")
    used = np.zeros(len(t), bool)
    take = np.zeros(len(edges), bool)
    for i in order[(skew[order] < _SKEW) & (fold[order] < _MAX_FOLD)]:
        x, y = opposite[i]
        if not used[x] and not used[y]:
            used[x] = used[y] = take[i] = True
    return take


def graph(p: Array, t: NDArray[Any]) -> tuple[list[dict[int, set[int]]], list[int], float]:
    edges = np.sort(np.stack([t, np.roll(t, 1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    links, inv, count = np.unique(edges, axis=0, return_counts=True, return_inverse=True)
    order = np.argsort(inv.ravel(), kind="stable")
    start = np.cumsum(count) - count
    boundary = np.unique(links[count == 1])
    limit = np.full(len(p), _CONE)
    limit[boundary] = _SHARP
    tips = np.flatnonzero(corner_angles(p, t) < limit).tolist()
    # Two triangles incident to a sharp tip form a fan. Their shared edge is a
    # longitudinal crest, even when the two triangles happen to be nearly coplanar.
    internal = np.flatnonzero((count == _PAIR) & ~np.isin(links, tips).any(1))
    faces = order[start[internal, None] + [0, 1]] // 3
    take = _pairs(p, t, links[internal], faces)
    face_ids = np.arange(len(t))
    face_ids[faces[take, 1]] = faces[take, 0]
    skip = set(internal[take])
    adjacent: list[dict[int, set[int]]] = [{} for _ in p]
    for idx, (a, b) in enumerate(links.tolist()):
        if idx in skip:
            continue
        at = start[idx]
        shared = set(face_ids[order[at : at + count[idx]] // 3].tolist())
        adjacent[a][b] = adjacent[b][a] = shared
    return adjacent, tips, float(take.sum() * 2 / len(t))


def trace(p: Array, adj: list[dict[int, set[int]]], tip: int, nxt: int) -> list[int]:
    run = [tip, nxt]
    while True:
        a, b = run[-2:]
        prior = adj[a][b]
        valid = [v for v in adj[b] if v not in run]
        if not valid:
            return run
        ahead = [v for v in valid if not prior.intersection(adj[b][v])] or valid
        tangent = unit(p[b] - p[a])
        scores = unit(p[ahead] - p[b]) @ tangent
        best = int(np.argmax(scores))
        if scores[best] < np.cos(_MAX_TURN):
            return run
        run.append(ahead[best])


def _continued_section(vertices: list[int], adj: list[dict[int, set[int]]]) -> list[int]:
    """Follow both ends of a transverse run to the next rim, across opposite edges of quads."""
    if len(vertices) < _PAIR:
        return vertices
    for _ in range(2):
        while len(vertices) > 1:
            a, b = vertices[-2:]
            across = [v for v, e in adj[b].items() if v not in vertices and e.isdisjoint(adj[b][a])]
            if len(across) != 1 or any(len(held) == 1 for held in adj[b].values()):
                break
            vertices.append(across[0])
        vertices.reverse()
    return vertices


def _align(p: Array, adj: list[dict[int, set[int]]], spine: list[int], run: list[int]) -> Array:
    """Match rows across real quad edges. Only interpolate across gaps in the pairing."""
    if spine == run:
        return p[run]
    index = {v: i for i, v in enumerate(run)}
    here, there = [0], [0]
    for i, vertex in enumerate(spine[1:-1], start=1):
        options = [index[x] for x in adj[vertex] if x in index and there[-1] < index[x] < len(run) - 1]
        if options:
            here.append(i)
            there.append(min(options, key=lambda j: abs(j - i)))
    here.append(len(spine) - 1)
    there.append(len(run) - 1)
    u = share_along(p[spine])
    v = share_along(p[run])
    return read_at(p[run], v, np.interp(u, u[here], v[there]))


def _stations(p: Array, adj: list[dict[int, set[int]]], runs: list[list[int]], count: int) -> list[Array]:
    # Preserve the artist's stations where the two longitudinal paths run in step.
    spine = max(runs, key=lambda run: (len(run), sum(len(adj[v]) for v in run)))
    at = len(spine)
    aligned = len({len(r) for r in runs}) == 1
    values = [p[r] if aligned else _align(p, adj, spine, r) for r in runs]
    rings = np.stack(values, axis=1)
    if len(runs) == _PAIR:
        rings = np.stack([rings[:, 0], rings.mean(1), rings[:, 1]], axis=1)
    for k in range(1, at if aligned else 1):
        row = list(dict.fromkeys(r[k] for r in runs if k < len(r)))
        if len(row) == _PAIR and row[1] in adj[row[0]]:
            ring = _continued_section(row.copy(), adj)
            if len(ring) > _PAIR:
                # A third longitudinal line at a triangle tip can begin a station later.
                delta = p[ring[-1]] - p[ring[0]]
                if np.linalg.norm(delta) < 2.5 * np.linalg.norm(p[row[1]] - p[row[0]]):
                    rings[k] = p[ring][np.linspace(0, len(ring) - 1, rings.shape[1]).round().astype(int)]
    # Two paths can enter the same longitudinal edge at a pole. No cross section
    # survives there, even if both walks continue all the way to a root.
    opened = np.any(rings != rings[:, :1], axis=(1, 2))
    if np.count_nonzero(opened) < _MIN_RUN - 1:
        return []
    last = int(np.flatnonzero(opened)[-1])
    # A side branch can merge into one edge of a parent. Keep walking the common
    # upstream path, using a diminishing section instead of cutting off the root.
    if last < at - 2:
        narrow = rings[last] - rings[last].mean(0)
        rings[last + 1 :] += narrow * np.linspace(1, 0, at - last)[1:, None, None]
    mid = rings.mean(axis=1)
    lengths = share_along(mid)
    samples = read_at(rings, lengths, np.linspace(_INSET, 1 - _INSET, max(at * 3, count * 3)))
    return list(samples[::-1])


def _runs(p: Array, adj: list[dict[int, set[int]]], tip: int, direction: Array | None, span: float) -> list[list[int]]:
    trial = [trace(p, adj, tip, v) for v in adj[tip]]
    runs = []
    for line in trial:
        if len(line) < _MIN_RUN:
            continue
        length = np.linalg.norm(np.diff(p[line], axis=0), axis=1).sum()
        if length < span * 0.45:
            continue
        if direction is not None and (p[line[-1]] - p[tip]) @ direction < 0:
            continue
        runs.append(line)
    if runs:
        longest = max(map(len, runs))
        runs = [run for run in runs if len(run) >= _PAIR_LENGTH * longest]
    return runs


def sections(
    p: Array, t: NDArray[Any], count: int, direction: Array | None
) -> tuple[list[list[Array]], dict[str, Any]]:
    adj, tips, rate = graph(p, t)
    info: dict[str, Any] = {"quad_share": rate, "tips": len(tips), "runs": []}
    if rate < _MIN_QUADS or not tips:
        return [], info
    paths: dict[int, list[list[int]]] = {}
    joined = native.position_remap(p.astype(np.float32))
    span = np.linalg.norm(np.ptp(p, axis=0))
    for tip in tips:
        runs = _runs(p, adj, tip, direction, span)
        # A UV seam can duplicate a pointed end, leaving one half of a fan on each side.
        paths.setdefault(int(joined[tip]), []).extend(runs)
    cuts = []
    reached: set[int] = set()
    for runs in paths.values():
        if len(runs) < _PAIR:
            continue
        rows = _stations(p, adj, runs, count)
        if not rows or np.linalg.norm(rows[0].mean(0) - rows[-1].mean(0)) < span * _MIN_SPAN:
            continue
        # A high pairing rate alone is insufficient. When a walk jumps onto a
        # neighbour its supposed transverse edges run along the strip instead.
        sections = np.stack(rows)
        tangent = unit(np.gradient(sections.mean(axis=1), axis=0))
        chord = unit(np.linalg.svd(sections - sections.mean(axis=1, keepdims=True), full_matrices=False)[2][:, 0])
        if np.mean(np.abs((tangent * chord).sum(1))) > _MAX_AXIAL_SHARE:
            continue
        cuts.append(rows)
        reached.update(v for run in runs for v in run)
        info["runs"].append([len(v) for v in runs])
    # Short traces down the same flank can look regular while missing the other rim.
    info["traced_share"] = len(reached) / len(p)
    return (cuts if info["traced_share"] >= _MIN_TRACED_SHARE else []), info
