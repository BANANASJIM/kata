"""Seat the free rims of named strips on the lofts already below them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import packing
from kata.core.value import Geometry
from kata.kernels import curve_edit, native, sheet, strip_contacts
from kata.kernels.lift.views import mask_runs
from kata.kernels.rows import levels_for
from kata.kernels.strip_rays import Mesh
from kata.kernels.stroke.line import share_along

if TYPE_CHECKING:
    from collections.abc import Sequence

    from kata.kernels.stroke.line import Array


def _loft(points: Array) -> Mesh:
    rails = np.arange(points.shape[0] * points.shape[1]).reshape(points.shape[:2])
    edges = np.stack([rails[:, :-1], rails[:, 1:]], axis=-1).reshape(-1, 2)
    curves = Geometry(
        point={"position": points.reshape(-1, 3).astype(np.float32), "id": rails.ravel().astype(np.uint64)},
        edge={"point": edges.astype(np.uint32)},
    )
    tip = "welded_point" if np.array_equal(points[0, -1], points[1, -1]) else "blunt_cap"
    mesh, _ = native.hair_sheet(packing.lines(curves), {"pairs": [[0, 1, 2]], "tip": tip})
    return mesh["positions"], mesh["indices"]


type Pairs = list[tuple[str, str]]
type Supports = dict[tuple[str, str], Mesh]


def _order(strips: dict[str, Array], over: Sequence[tuple[str, str]]) -> dict[str, Pairs]:
    graph: dict[str, set[str]] = {}
    pairs: dict[str, set[tuple[str, str]]] = {}
    for given, other in over:
        name, side = given, "AB"
        if given not in strips and given.endswith(("/A", "/B")):
            name, side = given[:-2], given[-1]
        if name not in strips or other not in strips:
            message = f"Unknown pair {given!r} over {other!r}. Give [strip or rim, strip], e.g. from {list(strips)[:3]}"
            raise ValueError(message)
        graph.setdefault(name, set()).add(other)
        graph.setdefault(other, set())
        pairs.setdefault(name, set()).update((label, other) for label in side)
    return {name: sorted(pairs[name]) for name in levels_for(graph) if name in pairs}


def _moves(points: Array, below: Supports, shared: Array, clearance: float, tip: float) -> tuple[Array, dict[str, Any]]:
    shifts = np.zeros_like(points)
    edits = {}
    for side, label in enumerate("AB"):
        u = share_along(points[side])
        targets = [m for (s, _), m in below.items() if s == label]
        if not targets:
            continue
        gap = np.minimum.reduce([strip_contacts.rim_gap(points, side, m) for m in targets])
        move = strip_contacts.seat_rim(points, gap, u, clearance, tip)
        count = int(shared[side].sum())
        move[:count] = 0
        shifts[side] = move
        if count:
            shifts[side] *= curve_edit.release(u, count, 1, 0, 0)[:, None]
        if shifts[side].any():
            edits[label] = {"move_m": np.column_stack([u, move]).tolist()}
    return shifts, edits


def _gaps(name: str, points: Array, below: Supports, clearance: float) -> list[dict[str, Any]]:
    result = []
    for (label, other), mesh in below.items():
        side = "AB".index(label)
        u = share_along(points[side])
        gap = strip_contacts.rim_gap(points, side, mesh)
        for use in (np.isfinite(gap) & (gap > clearance), gap < 0):
            for i, j in mask_runs(use):
                peak = gap[i:j][np.abs(gap[i:j]).argmax()]
                result.append(
                    {
                        "rim": f"{name}/{label}",
                        "under": other,
                        "u": [float(u[i]), float(u[j - 1])],
                        "gap_m": float(peak),
                    }
                )
    return result


def seat(
    curves: Geometry, over: Sequence[tuple[str, str]], clearance: float, tip: float
) -> tuple[Geometry, dict[str, Any]]:
    strips = sheet.strip_rows(curves.edge)
    points = curves.point["position"].astype(float)
    common = sheet.shared_points(strips, len(points))
    columns = {}
    if "curve_uncut_offset" in curves.point:
        columns["curve_uncut_offset"] = curves.point["curve_uncut_offset"].copy()
    offsets = columns.get("curve_uncut_offset")
    ordered = _order(strips, over)
    meshes = {k: _loft(points[strips[k]]) for k in sorted({k for _, k in over})}
    contacts = [
        item
        for name, group in ordered.items()
        for item in _gaps(name, points[strips[name]], {key: meshes[key[1]] for key in group}, clearance)
    ]
    crossings = []
    edits = {}
    moved = {}
    warnings = []
    for name, group in ordered.items():
        rows = strips[name]
        original = points[rows]
        below = {key: meshes[key[1]] for key in group}
        shifts, plan = _moves(original, below, common[rows], clearance, tip)
        shift, extra = curve_edit.reshape(
            original, shifts, common[rows], None, None if offsets is None else offsets[rows]
        )
        try:
            meshes[name] = _loft(original + shift)
        except ValueError as error:
            warnings.append(f"{name} kept its original shape. {error}")
        else:
            points[rows] += shift
            if offsets is not None and extra is not None:
                offsets[rows] += extra
            for side, edit in plan.items():
                rim = f"{name}/{side}"
                edits[rim] = edit
                moved[rim] = float(np.linalg.norm(shift["AB".index(side)], axis=1).max())
        for issue in _gaps(name, points[rows], below, clearance):
            if issue["gap_m"] < 0:
                issue["depth_m"] = -issue.pop("gap_m")
                crossings.append(issue)
    return curves.replace(point={"position": points.astype(np.float32), **columns}), {
        "warnings": warnings,
        "edits": edits,
        "moved_m": moved,
        "contacts": sorted(contacts, key=lambda x: -abs(x["gap_m"])),
        "crossings": crossings,
    }


def finish(
    point: dict[str, Any], edge: dict[str, Any], report: dict[str, Any], clearance: float
) -> tuple[Geometry, dict[str, Any]]:
    guides = Geometry(point=point, edge=edge, whole={"deliver": False})
    if over := report.pop("over"):
        guides, report["layers"] = seat(guides, over, clearance, 1.0)
        report["warnings"].extend(report["layers"]["warnings"])
    return guides, report
