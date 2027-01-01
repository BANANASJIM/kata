"""Distances in the common frame, independent of how finely a view resolves a gap."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from kata.core import packing
from kata.core.value import Geometry
from kata.kernels import native
from kata.kernels.camera import positive_number
from kata.kernels.mesh.locate import region_names
from kata.sheets import sections
from kata.sheets.pictures import SETTINGS
from kata.view import clip, named, visible_geometry

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.sheets.pictures import Model

_RULES = SETTINGS["overlay"]
_PAIR = 2


def _together(parts: Mapping[str, Geometry]) -> Geometry:
    """Only the columns used for measuring. Parts need not agree on materials or skeletons."""
    if len(parts) == 1:
        return next(iter(parts.values()))
    positions = []
    corners = []
    sizes = []
    points = 0
    for g in parts.values():
        positions.append(g.point["position"])
        corners.append(g.corner["point"] + points)
        sizes.append(g.face["size"])
        points += len(g.point["id"])
    combined = Geometry.polygons(np.concatenate(positions), np.concatenate(corners), np.concatenate(sizes))
    regions = {}
    offset = 0
    for slot, g in parts.items():
        end = offset + len(g.face["id"])
        mask = np.zeros(len(combined.face["id"]), dtype=bool)
        mask[offset:end] = True
        regions["region/" + slot] = mask
        for name, values in g.face.items():
            if name.startswith("region/"):
                part = mask.copy()
                part[offset:end] = values
                regions["region/" + slot + ":" + name.removeprefix("region/")] = part
        offset = end
    return combined.replace(face=regions)


class Surface(NamedTuple):
    geometry: Geometry
    multipart: bool
    face_ids: NDArray[np.uint64]
    point_ids: NDArray[np.uint64]
    plane: NDArray[np.float32] | None
    positions: NDArray[np.float32]
    triangles: NDArray[np.uint32]
    faces: NDArray[np.intp]

    @classmethod
    def read(cls, name: str, model: Model, look: Mapping[str, Any]) -> Surface:
        shown = model.row.look(look)
        parts = {slot: part for slot, part in visible_geometry(model.values, shown) if packing.has_faces(part)}
        if not parts:
            message = f"overlay needs a visible polygon surface in {name!r}"
            raise ValueError(message)
        g = _together(parts)
        face_ids = np.concatenate([part.face["id"] for part in parts.values()])
        point_ids = np.concatenate([part.point["id"] for part in parts.values()])
        positions = model.row.placed(g.point["position"]).astype(np.float32, copy=False)
        plane = clip.plane(shown.get("clip"))
        if plane is not None:
            plane[3] = (plane[:3] @ model.row.origin + plane[3]) * model.row.scale
        return cls(
            g, len(parts) > 1, face_ids, point_ids, plane, positions, packing.triangles(g), packing.triangle_faces(g)
        )

    def samples(self, *, interior: bool) -> tuple[NDArray[np.float32], NDArray[np.intp], NDArray[np.intp]]:
        """Used vertices, plus three probes just inside each reference triangle to catch narrow folds."""
        used, first = np.unique(self.triangles, return_index=True)
        rows = used.astype(np.intp)
        triangles = first // self.triangles.shape[1]
        xyz = self.positions[rows]
        if interior:
            inset = _RULES["inset"]
            corners = self.positions[self.triangles]
            probes = [
                (1 - 2 * inset) * corners[:, i] + inset * (corners[:, i - 1] + corners[:, i - 2]) for i in range(3)
            ]
            xyz = np.concatenate([xyz, *probes])
            triangles = np.concatenate([triangles, np.tile(np.arange(len(corners)), len(probes))])
            rows = np.pad(rows, (0, len(xyz) - len(rows)), constant_values=-1)
        if self.plane is not None:
            keep = clip.distances(xyz, self.plane) >= 0
            xyz, rows, triangles = xyz[keep], rows[keep], triangles[keep]
        return xyz, rows, triangles

    def outside(self, at: NDArray[np.float32], hit: dict[str, NDArray[Any]]) -> NDArray[np.bool_]:
        """A projection beyond an open edge travels along the surface as well as towards it."""
        missing = np.isnan(hit["signed_distance"]) & (hit["distance"] > 0)
        index = np.flatnonzero(missing)
        if len(index):
            a, b, c = self.positions[self.triangles[hit["triangle"][index]]].transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            delta = at[index] - hit["point"][index]
            tangent = np.linalg.norm(np.cross(delta, normal), axis=1)
            roundoff = np.finfo(np.float32).eps * np.linalg.norm(normal, axis=1) * np.linalg.norm(at[index], axis=1)
            missing[index] = tangent > roundoff
        return missing


class _Gaps:
    """One projection for a direction, including all requested cross sections."""

    def __init__(self, source: Surface, target: Surface, planes: sections.Planes | None, *, reverse: bool) -> None:
        self.source, self.target = source, target
        self.at, self.rows, self.triangles = source.samples(interior=reverse)
        self.whole = np.arange(len(self.rows))
        if planes:
            self.cuts = planes.cut(source.positions, source.triangles)
            if source.plane is not None:
                outside = (clip.distances(self.cuts.points, source.plane) < 0).any(axis=2)
                self.cuts.status[outside] = "clipped"
            self.at = np.concatenate([self.at, self.cuts.points.reshape(-1, 3)])
            self.triangles = np.concatenate([self.triangles, self.cuts.triangles.ravel()])
            self.stations = np.arange(len(self.rows), len(self.at)).reshape(self.cuts.lengths.shape)
        mesh = {
            "positions": target.positions,
            "indices": target.triangles,
            "polygon_sizes": target.geometry.face["size"],
        }
        self.hit = native.closest_points(mesh, self.at, np.arange(len(target.triangles)))
        self.faces = target.faces[self.hit["triangle"]]
        self.missing = target.outside(self.at, self.hit)

    def summary(self, indices: NDArray[np.intp], tolerance: float | None) -> dict[str, Any]:
        missed = self.missing[indices]
        result = self.stats(indices[~missed], tolerance)
        if missed.any():
            result["uncovered"] = self.stats(indices[missed], None)
        return result

    def stats(self, chosen: NDArray[np.intp], tolerance: float | None) -> dict[str, Any]:
        if not len(chosen):
            return {"samples": 0, "max_m": None}
        distances = self.hit["distance"][chosen]
        peak = chosen[distances.argmax()]
        face = self.source.faces[self.triangles[peak]]
        result = {
            "samples": len(chosen),
            "p95_m": float(np.percentile(distances, 95)),
            "max_m": float(self.hit["distance"][peak]),
            "at": self.at[peak].tolist(),
            "nearest": self.hit["point"][peak].tolist(),
            "face_id": int(self.source.face_ids[face]),
            "nearest_face_id": int(self.target.face_ids[self.faces[peak]]),
            "regions": region_names(self.source.geometry.face, np.array([face])),
            "nearest_regions": region_names(self.target.geometry.face, np.array([self.faces[peak]])),
        }
        if peak < len(self.rows) and self.rows[peak] >= 0:
            result["point_id"] = int(self.source.point_ids[self.rows[peak]])
        if tolerance is not None:
            result["over"] = int(np.count_nonzero(distances > tolerance))
        return result


def _comparison(forward: dict[str, Any], reverse: dict[str, Any]) -> dict[str, Any]:
    directions = {"forward": forward, "reverse": reverse}
    measured = {key: side["max_m"] for key, side in directions.items() if side["samples"]}
    worst = max(measured, key=measured.__getitem__, default=None)
    return {**directions, "worst": worst, "max_m": measured[worst] if worst else None}


def _sections(
    planes: sections.Planes,
    forward: _Gaps,
    reverse: _Gaps,
    tolerance: float | None,
) -> dict[str, Any]:
    ref, result = reverse.cuts, forward.cuts
    report = {}
    over = []
    limit = _RULES["angle_limit_deg"]
    for i, name in enumerate(planes.branches):
        valid = (ref.status[i] == "") & (result.status[i] == "")
        excluded = []
        for j in np.flatnonzero(~valid).tolist():
            entry = {"index": int(j), "at": planes.origins[i, j, 0].tolist()}
            for key, side in (("reference", reverse), ("result", forward)):
                rows = side.source.faces[side.cuts.triangles[i, j]]
                entry[key] = side.cuts.details(i, j, side.source.face_ids[rows])
            excluded.append(entry)
        angle = sections.angle(ref, result, i, valid)
        if angle is not None and angle > limit:
            over.append(name)
        keep = valid[:, None] & ref.on_branch[i] & result.on_branch[i]
        gaps = _comparison(
            forward.summary(forward.stations[i][keep], tolerance),
            reverse.summary(reverse.stations[i][keep], tolerance),
        )
        report[name] = {"angle_deg": angle, "used": int(valid.sum()), "excluded": excluded, **gaps}
    return {"segments": report, "angle_limit_deg": limit, "over_angle": over}


def distances(
    reference: Surface,
    result: Surface,
    regions: Mapping[str, Any] | None,
    segments: Mapping[str, Any] | None,
    tolerance: float | None,
) -> dict[str, Any]:
    """Assign both directions to the result, so an unlabelled reference needs no segmentation."""
    planes = sections.Planes.read(segments) if segments else None
    forward = _Gaps(result, reference, planes, reverse=False)
    reverse = _Gaps(reference, result, planes, reverse=True)
    whole = _comparison(forward.summary(forward.whole, tolerance), reverse.summary(reverse.whole, tolerance))
    hit = reverse.hit
    corners = result.triangles[hit["triangle"], hit["barycentric"].argmax(axis=1)]
    groups = {}
    for name, points, mask in named.comparison_regions(result.geometry, regions, multipart=result.multipart):
        back = points[corners] if mask is None else mask[reverse.faces]
        groups[name] = _comparison(
            forward.summary(np.flatnonzero(points[forward.rows]), tolerance),
            reverse.summary(np.flatnonzero(back[reverse.whole]), tolerance),
        )
        if planes and name in planes.branches.values():
            if mask is None:
                message = f"segments need a face region for branch {name!r}"
                raise ValueError(message)
            for i, branch in enumerate(planes.branches.values()):
                if name == branch:
                    here = result.faces[forward.cuts.triangles[i]]
                    forward.cuts.restrict(i, mask[here])
                    reverse.cuts.restrict(i, back[reverse.stations[i]])
    report = {"whole": whole, "regions": groups, "tolerance_m": tolerance}
    if planes:
        if unknown := {b for b in planes.branches.values() if b is not None} - groups.keys():
            message = f"segments name unknown regions {sorted(unknown)}"
            raise ValueError(message)
        report.update(_sections(planes, forward, reverse, tolerance))
    return report


def warnings(report: Mapping[str, Any]) -> list[str]:
    notes = []
    tolerance = report["tolerance_m"]
    for direction, target in (("forward", "reference"), ("reverse", "result")):
        missed = report["whole"][direction].get("uncovered")
        if missed and (tolerance is None or missed["max_m"] > tolerance):
            notes.append(
                f"overlay: {direction} samples beyond the open rim of the {target} are uncovered "
                f"(up to {missed['max_m'] * 1000:.3g} mm) and excluded from max_m"
            )
    for name, segment in report.get("segments", {}).items():
        if segment["angle_deg"] is None:
            notes.append(f"overlay: could not measure the angle of segment {name!r}. Check its excluded sections")
    return notes


def compare(  # noqa: PLR0913
    models: Mapping[str, Model],
    look: Mapping[str, Any],
    overlay: tuple[str, str] | None,
    *,
    regions: Mapping[str, Any] | None,
    segments: Mapping[str, Any] | None,
    tolerance_m: float | None,
) -> dict[str, Any] | None:
    if overlay is None:
        if regions is not None or segments is not None or tolerance_m is not None:
            message = "regions, segments and tolerance_m need overlay=(reference, result)"
            raise ValueError(message)
        return None
    if not isinstance(overlay, tuple) or len(overlay) != _PAIR or len(set(overlay) & models.keys()) != _PAIR:
        message = f"overlay needs (reference, result), two different rows from {list(models)}"
        raise ValueError(message)
    for key, items in (("regions", regions), ("segments", segments)):
        if items is not None and (not isinstance(items, Mapping) or not all(isinstance(k, str) for k in items)):
            message = f"{key} needs a mapping with names as keys"
            raise TypeError(message)
    tolerance = None if tolerance_m is None else positive_number("tolerance_m", tolerance_m)
    reference, result = (Surface.read(name, models[name], look) for name in overlay)
    report = distances(reference, result, regions, segments, tolerance)
    return {"reference": overlay[0], "result": overlay[1], "cells": {}, **report}
