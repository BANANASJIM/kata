"""Pack evaluated polygon meshes for the intersection overlay."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any

from kata.core import packing
from kata.core.value import Geometry
from kata.kernels.native.mesh import intersection_segments

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_Pair = tuple[str, str]
_Faces = tuple[int, int]


def layer_intersections(values: Mapping[str, Any], slots: Sequence[str]) -> dict[str, Any]:
    """Find world-space contacts between selected slots and against the rest of the scene."""
    polygons = {
        slot: value for slot, value in values.items() if isinstance(value, Geometry) and len(value.face.get("size", ()))
    }
    names = sorted(polygons)
    chosen = set(slots)
    pairs = [(i, j) for i, j in combinations(range(len(names)), 2) if names[i] in chosen or names[j] in chosen]
    meshes = [(polygons[name].point["position"], packing.triangles(polygons[name])) for name in names]
    parents = [packing.triangle_faces(polygons[name]) for name in names]
    ids = [polygons[name].face["id"][parent] for name, parent in zip(names, parents, strict=True)]
    segments: set[tuple[_Pair, _Faces, tuple[float, ...], tuple[float, ...], str]] = set()
    coplanar: set[tuple[_Pair, _Faces]] = set()
    points: set[tuple[_Pair, _Faces]] = set()
    cross_length = 0.0
    for i, j, hits in intersection_segments(meshes, parents, pairs):
        pair = (names[i], names[j])
        cross_length += hits["cross_length"]
        for a, b in hits["coplanar"]:
            coplanar.add((pair, (int(ids[i][a]), int(ids[j][b]))))
        for a, b in hits["points"]:
            points.add((pair, (int(ids[i][a]), int(ids[j][b]))))
        for segment in hits["segments"]:
            a, b = segment["triangles"]
            faces = (int(ids[i][a]), int(ids[j][b]))
            if not (segment["coplanar"] and (pair, faces) in coplanar):
                segments.add((pair, faces, tuple(segment["p0"]), tuple(segment["p1"]), segment["kind"]))
    point_only = points - coplanar - {(pair, faces) for pair, faces, _, _, _ in segments}
    return {
        "segments": [
            {"slots": list(pair), "face_ids": list(faces), "p0": list(p0), "p1": list(p1), "kind": kind}
            for pair, faces, p0, p1, kind in sorted(segments)
        ],
        "cross_length": cross_length,
        "coplanar": [{"slots": list(pair), "face_ids": list(faces)} for pair, faces in sorted(coplanar)],
        "points": [{"slots": list(pair), "face_ids": list(faces)} for pair, faces in sorted(point_only)],
    }
