"""Inspect a candidate beside the original, in the same model frame and units."""

from collections import defaultdict
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata import legacy as kata
from kata.algorithms.skin import closest_points
from kata.value import Geometry

type Rows = NDArray[np.intp]
type Report = dict[str, Any]


def shells(part: kata.Part) -> Iterator[tuple[int, Rows]]:
    """Yield a representative stable ID and triangle rows. Weld seams by ID only."""
    neighbors: dict[int, list[int]] = defaultdict(list)
    triangles = part.point_ids[part.indices].tolist()
    for face, ids in enumerate(triangles):
        for point in ids:
            neighbors[point].append(face)
    while neighbors:
        stack = [next(iter(neighbors))]
        faces: set[int] = set()
        points = []
        while stack:
            vertex = stack.pop()
            if vertex in neighbors:
                points.append(vertex)
                for face in neighbors.pop(vertex):
                    if face not in faces:
                        faces.add(face)
                        stack.extend(triangles[face])
        yield min(points), np.array(sorted(faces), dtype=np.intp)


def _positions(part: kata.Part) -> dict[int, list[float]]:
    result: dict[int, list[float]] = {}
    rows = np.unique(part.indices)
    for key, xyz in zip(part.point_ids[rows].tolist(), part.positions[rows].tolist(), strict=True):
        if result.setdefault(key, xyz) != xyz:
            msg = f"Separated seam at {key}. Inspect individual rows."
            raise ValueError(msg)
    return result


def _attachment(c: kata.Character, link: Report, ids: list[int], distances: dict[int, float]) -> Report:
    result = {k: link[k] for k in ("support", "paused", "step")}
    result.update(point_ids=ids, peak_m=max(distances[i] for i in ids))
    if "id" in link:
        result["id"] = link["id"]
    use = set(ids)
    for key in ("lost", "suppressed", "fixed", "frozen"):
        if key in link:
            result[key] = sorted(use.intersection(link[key]))
    if "problem" in link:
        result["problem"] = link["problem"]
    if link.get("missing_support"):
        result["missing_support"] = True
    if "problem" in result or result.get("lost") or result.get("missing_support"):
        return result
    selection = [i for i, key in enumerate(link["point_ids"]) if key in use]
    positions = np.asarray(link["positions_m"])[selection]
    support = c.part(link["support"])
    hits = closest_points(Geometry.polygons(support.positions, support.indices), positions)
    signed = hits["signed_distance"]
    result["nearest_m"] = float(hits["distance"].min())
    result["min_signed_m"] = float(signed.min()) if np.isfinite(signed).all() else None
    return result


def motion(before: kata.Character, after: kata.Character, path: str) -> list[Report]:
    """Measure each strand and its current attachment patches, including stationary ones."""
    part = after.part(path)
    old, new = _positions(before.part(path)), _positions(part)
    if old.keys() != new.keys():
        msg = "Compare matching point IDs. Inspect replacement correspondence first."
        raise ValueError(msg)
    travel = np.linalg.norm(np.array(list(new.values())) - [old[i] for i in new], axis=1)
    distances = dict(zip(new, travel.tolist(), strict=True))
    trace = kata.connections(after, path, point_ids=list(new))
    reports = []
    for representative, faces in shells(part):
        ids = set(part.point_ids[part.indices[faces]].ravel().tolist())
        links = [
            _attachment(after, row, subset, distances)
            for row in trace["connections"] + trace.get("coverage", [])
            if (subset := [key for key in row["point_ids"] if key in ids])
        ]
        peak = max(sorted(ids), key=distances.__getitem__)
        reports.append(
            {"shell": representative, "count": len(ids), "peak_id": peak, "peak_m": distances[peak], "links": links}
        )
    return reports


def correspondence(
    original: kata.Character, path: str, replacement: kata.Part, proposed: dict[int, int]
) -> list[Report]:
    """Check proposed old-to-new driven IDs before reattaching. No implicit match by row, name or distance."""
    source = _positions(original.part(path))
    new = _positions(replacement)
    rows = []
    claims: dict[int, list[int]] = defaultdict(list)
    for patch in kata.connections(original, path, details=True)["connections"]:
        if patch["path"] != path:
            continue
        for i, old in enumerate(patch["point_ids"]):
            key = proposed.get(old)
            row = {"id": patch["id"], "support": patch["support"], "old": old, "new": key, "paused": patch["paused"]}
            if key in new:
                claims[key].append(old)
            else:
                row["missing"] = True
            if old not in source:
                row["unused"] = True
            elif key in new:
                row["move_m"] = float(np.linalg.norm(np.subtract(new[key], source[old])))
            if "problem" in patch:
                row["problem"] = patch["problem"]
            else:
                row["support_ids"] = patch["support_ids"][i]
                row["bary"] = patch["bary"][i]
            rows.append(row)
    _mark_conflicts(rows, claims)
    return rows


def _mark_conflicts(rows: list[Report], claims: dict[int, list[int]]) -> None:
    for row in rows:
        if len(group := claims.get(row["new"], [])) > 1:
            row["contested_by"] = group
