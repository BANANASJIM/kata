"""Opt-in checks on the same triangles before and after an edit. No judgement about intended overlap."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations_with_replacement, product

import numpy as np

from kata import legacy as kata
from kata.algorithms.skin import closest_points
from kata.kernels import native
from kata.value import Geometry

from .supports import Report, Rows, shells


@dataclass
class Shell:
    path: str
    representative: int
    faces: Rows
    rows: Rows
    triangles: Rows
    original: kata.Part
    candidate: kata.Part

    def mesh(self, *, after: bool) -> kata.Part:
        return self.candidate if after else self.original


def _pieces(before: kata.Character, after: kata.Character, path: str) -> Iterator[Shell]:
    old, new = before.part(path), after.part(path)
    if not np.array_equal(old.indices, new.indices) or not np.array_equal(
        old.point_ids[old.indices], new.point_ids[new.indices]
    ):
        msg = f"{path} has different triangles. Compare each topology separately."
        raise ValueError(msg)
    for representative, faces in shells(new):
        rows, inverse = np.unique(new.indices[faces].astype(np.intp), return_inverse=True)
        yield Shell(path, representative, faces, rows, inverse.reshape(-1, 3), old, new)


def _near(a: kata.Part, b: kata.Part) -> bool:
    if not len(a.indices) or not len(b.indices):
        return False
    x, y = a.positions, b.positions
    return bool((x.min(0) <= y.max(0)).all() and (y.min(0) <= x.max(0)).all())


def _pairs(
    before: kata.Character, after: kata.Character, path: str, neighbors: Iterable[str] | None
) -> Iterator[tuple[Shell, Shell]]:
    own = list(_pieces(before, after, path))
    yield from combinations_with_replacement(own, 2)
    for other in sorted(set(after.parts() if neighbors is None else neighbors) - {path}):
        if _near(before.part(path), before.part(other)) or _near(after.part(path), after.part(other)):
            yield from product(own, _pieces(before, after, other))


def _depth(a: Shell, b: Shell, *, after: bool) -> Report:
    """Test every source vertex against just this target shell. An open target has no inside."""
    source, target = a.mesh(after=after), b.mesh(after=after)
    hits = closest_points(Geometry.polygons(target.positions[b.rows], b.triangles), source.positions[a.rows])
    signed = hits["signed_distance"]
    result: Report = {"nearest_vertex_m": float(hits["distance"].min()), "inside": None}
    if not np.isfinite(signed).all():
        return result
    vertices = target.positions[b.rows].astype(float)
    x, y, z = (vertices - vertices.mean(axis=0))[b.triangles].transpose(1, 0, 2)
    if (np.cross(x, y) * z).sum() <= 0:
        return result
    count = int((signed < 0).sum())
    result.update(inside=count, all_inside=count == len(a.rows))
    if count:
        i = int(np.argmin(signed))
        result.update(
            depth_m=float(-signed[i]),
            point_id=int(source.point_ids[a.rows[i]]),
            at_m=source.positions[a.rows[i]].tolist(),
            face=int(b.faces[hits["triangle"][i]]),
            closest_m=hits["point"][i].tolist(),
        )
    return result


def _sample(a: Shell, b: Shell, *, after: bool) -> Report:
    x, y = a.mesh(after=after), b.mesh(after=after)
    if a is b:
        hits = native.intersecting_faces(x.positions[a.rows], a.triangles, touch=0)
        depth = {}
    else:
        hits = native.intersecting_faces(x.positions[a.rows], a.triangles, y.positions[b.rows], b.triangles, touch=0)
        depth = {"a_to_b": _depth(a, b, after=after), "b_to_a": _depth(b, a, after=after)}
    rows = hits["crossing"].reshape(-1, 2)
    pairs = np.column_stack((a.faces[rows[:, 0]], b.faces[rows[:, 1]]))
    if a is b:
        pairs.sort(axis=1)
    return {"crossing": sorted(pairs.tolist()), **depth}


def contacts(
    before: kata.Character, after: kata.Character, path: str, neighbors: Iterable[str] | None = None
) -> Iterator[Report]:
    """Return original triangle row pairs and signed probes for each local shell pair, including self-crossings."""
    for a, b in _pairs(before, after, path, neighbors):
        old, new = _sample(a, b, after=False), _sample(a, b, after=True)
        start, end = (set(map(tuple, sample["crossing"])) for sample in (old, new))
        yield {
            "a": (a.path, a.representative),
            "b": (b.path, b.representative),
            "before": old,
            "after": new,
            "added": sorted(end - start),
            "kept": sorted(end & start),
            "removed": sorted(start - end),
        }
