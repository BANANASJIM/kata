"""Seat the free rims of named strips on the lofts already below them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import packing
from kata.core.value import Geometry
from kata.kernels import curve_edit, native, sheet, strands, strip_contacts, strip_slits
from kata.kernels.lift.views import mask_runs
from kata.kernels.rows import levels_for
from kata.kernels.stroke.line import share_along

if TYPE_CHECKING:
    from collections.abc import Sequence

    from kata.kernels.strip_rays import Mesh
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


type Pair = tuple[str, str]
type Gaps = dict[Pair, Array]


def _order(selected: Gaps) -> dict[str, list[Pair]]:
    graph: dict[str, set[str]] = {}
    pairs: dict[str, list[Pair]] = {}
    for rim, other in selected:
        name = rim[:-2]
        graph.setdefault(name, set()).add(other)
        graph.setdefault(other, set())
        pairs.setdefault(name, []).append((rim, other))
    return {name: pairs[name] for name in levels_for(graph) if name in pairs}


def _gaps(pair: Pair, u: Array, gap: Array, seen: Array, clearance: float) -> list[dict[str, Any]]:
    rim, under = pair
    result = []
    for use in (np.isfinite(gap) & (gap > clearance), gap < 0):
        for i, j in mask_runs(use):
            peak = gap[i:j][np.abs(gap[i:j]).argmax()]
            result.append(
                {
                    "rim": rim,
                    "under": under,
                    "u": [float(u[i]), float(u[j - 1])],
                    "gap_m": float(peak),
                    "visible_m2": float(seen[i:j] @ np.abs(gap[i:j])),
                }
            )
    return result


def _survey(
    lines: dict[str, Array], meshes: dict[str, Mesh], over: Sequence[str | Pair], clearance: float, warnings: list[str]
) -> tuple[Gaps, list[dict[str, Any]], dict[str, strip_contacts.Contact]]:
    scan = strip_contacts.neighbours(lines, meshes)
    selected: Gaps = {}
    contacts = []
    for pair in over or list(scan):
        given, lower = (pair, None) if isinstance(pair, str) else pair
        rims = [given + "/A", given + "/B"] if given in lines else [given]
        if rims[0] not in scan or (lower is not None and lower not in lines):
            message = (
                f"Unknown pair {given!r} over {lower!r}. Give a rim or [strip or rim, strip] from {list(lines)[:3]}"
            )
            raise ValueError(message)
        found = False
        for rim in rims:
            points = lines[rim[:-2]]
            side = "AB".index(rim[-1])
            p = points[side]
            u = share_along(p)
            owner, gap = scan[rim]
            for other in [lower] if lower is not None else sorted(set(owner) - {""}):
                visible = owner == other
                values = (
                    strip_contacts.rim_gap(points, side, meshes[other])
                    if lower is not None
                    else np.where(visible, gap, np.inf)
                )
                span = np.linalg.norm(np.gradient(p, axis=0), axis=1) * visible
                for i, j in mask_runs(np.isfinite(values)):
                    peak = np.max(abs(values[i:j]))
                    if peak > strip_slits.MAX_GAP_M:
                        if over:
                            warnings.append(
                                f"{rim} over {other} at {u[i]:.2f}-{u[j - 1]:.2f} spans {peak * 1000:.1f} mm. "
                                "Left the entire run alone"
                            )
                        values[i:j] = np.inf
                if np.isfinite(values).any():
                    selected[rim, other] = np.isfinite(values)
                    contacts.extend(_gaps((rim, other), u, values, span, clearance))
                    found = True
        if over and not found:
            warnings.append(f"{given} has no contact with {lower or 'a visible support'}. Check the overlap and order")
    contacts.sort(key=lambda c: (-c["visible_m2"], -abs(c["gap_m"])))
    return selected if over else {}, contacts, scan


def _moves(points: Array, below: Gaps, shared: Array, clearance: float, tip: float) -> tuple[Array, dict[str, Any]]:
    shifts = np.zeros_like(points)
    edits = {}
    for side, label in enumerate("AB"):
        targets = [d for (rim, _), d in below.items() if rim.endswith("/" + label)]
        if not targets:
            continue
        u = share_along(points[side])
        move = strip_contacts.seat_rim(points, np.minimum.reduce(targets), u, clearance, tip)
        count = int(shared[side].sum())
        move[:count] = 0
        shifts[side] = move
        if count:
            shifts[side] *= curve_edit.release(u, count, 1, 0, 0)[:, None]
        if shifts[side].any():
            edits[label] = {"move_m": np.column_stack([u, move]).tolist()}
    return shifts, edits


def _guard(
    name: str, mesh: Mesh, lines: dict[str, Array], watch: dict[str, strip_contacts.Contact], clearance: float
) -> None:
    for rim, (owner, gap) in watch.items():
        near = (owner == name) & (gap >= 0) & (gap <= strip_slits.MAX_GAP_M)
        if not near.any():
            continue
        points = lines[rim[:-2]]
        side = "AB".index(rim[-1])
        after = strip_contacts.rim_gap(points, side, mesh)
        opened = near & (after > gap + max(clearance, strands.CONFIG["endpoint_tolerance_m"]))
        if opened.any():
            u = share_along(points[side])
            i, j = mask_runs(opened)[0]
            message = f"would open a larger gap under {rim} at {u[i]:.2f}-{u[j - 1]:.2f}"
            raise ValueError(message)


def seat(curves: Geometry, over: Sequence[str | Pair], clearance: float, tip: float) -> tuple[Geometry, dict[str, Any]]:
    strips = sheet.strip_rows(curves.edge)
    if not strips:
        message = "Give named strips with A, B and T lines, as from surface_trace_guides"
        raise ValueError(message)
    points = curves.point["position"].astype(float)
    lines = {k: points[rows] for k, rows in strips.items()}
    meshes = {k: _loft(line) for k, line in lines.items()}
    warnings: list[str] = []
    selected, contacts, scan = _survey(lines, meshes, over, clearance, warnings)
    ordered = _order(selected)
    common = sheet.shared_points(strips, len(points))
    columns = {}
    if "curve_uncut_offset" in curves.point:
        columns["curve_uncut_offset"] = curves.point["curve_uncut_offset"].copy()
    offsets = columns.get("curve_uncut_offset")
    edits = {}
    moved = {}
    crossings = []
    watch = scan.copy()
    for (rim, other), mask in selected.items():
        owner, gap = watch[rim]
        watch[rim] = strip_contacts.Contact(np.where(mask & (owner == other), "", owner), gap)
    for name, group in ordered.items():
        rows = strips[name]
        original = lines[name]
        below = {
            (r, k): np.where(selected[r, k], strip_contacts.rim_gap(original, "AB".index(r[-1]), meshes[k]), np.inf)
            for r, k in group
        }
        shifts, plan = _moves(original, below, common[rows], clearance, tip)
        shift, extra = curve_edit.reshape(
            original, shifts, common[rows], None, None if offsets is None else offsets[rows]
        )
        try:
            candidate = _loft(original + shift)
            _guard(name, candidate, lines, watch, clearance)
        except ValueError as error:
            warnings.append(f"{name} kept its original shape. {error}")
        else:
            meshes[name] = candidate
            points[rows] += shift
            if offsets is not None and extra is not None:
                offsets[rows] += extra
            for side, edit in plan.items():
                rim = f"{name}/{side}"
                edits[rim] = edit
                moved[rim] = float(np.linalg.norm(shift["AB".index(side)], axis=1).max())
        for rim, other in group:
            side = "AB".index(rim[-1])
            depth = -strip_contacts.rim_gap(points[rows], side, meshes[other])
            u = share_along(points[rows[side]])
            for i, j in mask_runs((depth > 0) & selected[rim, other]):
                crossings.append(
                    {
                        "rim": rim,
                        "under": other,
                        "u": [float(u[i]), float(u[j - 1])],
                        "depth_m": float(depth[i:j].max()),
                    }
                )
    return curves.replace(point={"position": points.astype(np.float32), **columns}), {
        "warnings": warnings,
        "edits": edits,
        "moved_m": moved,
        "contacts": contacts,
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
