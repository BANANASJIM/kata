"""Multi-view paired ray least squares with optional occluded single-view fallback."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.camera import MIN_TRIANGULATION_DEG
from kata.kernels.lift.single import MIN_GRAZING_DEG, surface_hits
from kata.kernels.lift.triangulation import (
    baseline_error,
    miss_report,
    prior_warnings,
    require_multiple_views,
    solve_ray_ls,
    station_geometry,
)
from kata.kernels.lift.views import (
    MAX_SIGMA_MM,
    VEC3,
    LiftDraft,
    ParsedView,
    PlaneSpec,
    SurfaceInput,
    arc_fractions,
    spans_from_mask,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_MIN_NEIGHBORS = 2


def _interpolate_3d_station(
    points: NDArray[np.float64], known_idx: NDArray[np.intp], target_k: int, *, closed: bool
) -> NDArray[np.float64]:
    count = len(points)
    if closed:
        ext_idx = np.concatenate((known_idx - count, known_idx, known_idx + count)).astype(np.float64)
        ext_pts = np.vstack((points[known_idx], points[known_idx], points[known_idx]))
        return np.array([np.interp(float(target_k), ext_idx, ext_pts[:, axis]) for axis in range(VEC3)])
    if target_k < known_idx[0]:
        i0, i1 = int(known_idx[0]), int(known_idx[1])
        return np.asarray(points[i0] + ((target_k - i0) / (i1 - i0)) * (points[i1] - points[i0]), dtype=np.float64)
    if target_k > known_idx[-1]:
        i0, i1 = int(known_idx[-2]), int(known_idx[-1])
        return np.asarray(points[i1] + ((target_k - i1) / (i1 - i0)) * (points[i1] - points[i0]), dtype=np.float64)
    idx_f = known_idx.astype(np.float64)
    return np.array([np.interp(float(target_k), idx_f, points[known_idx, axis]) for axis in range(VEC3)])


def _place_single_station(
    view: ParsedView,
    station: int,
    plane_spec: PlaneSpec | None,
    surface: SurfaceInput | None,
    offset_m: float,
) -> NDArray[np.float64] | None:
    origin, direction = view.origins[station], view.directions[station]
    if plane_spec is not None:
        denom = float(np.dot(direction, plane_spec.normal))
        if abs(denom) > math.sin(math.radians(MIN_GRAZING_DEG)):
            t_val = float(np.dot(plane_spec.origin - origin, plane_spec.normal)) / denom
            if view.plane.parallel or t_val > 0.0:
                return np.asarray(origin + t_val * direction, dtype=np.float64)
    if surface is not None:
        hit, points, normals = surface_hits(view, surface, origin[None, :], direction[None, :])
        if hit[0]:
            return np.asarray(points[0] + offset_m * normals[0], dtype=np.float64)
    return None


def _fill_single_view_stations(
    views: Sequence[ParsedView],
    points: NDArray[np.float64],
    single_info: list[tuple[int, int]],
    priors: tuple[PlaneSpec | None, SurfaceInput | None, float],
    *,
    closed: bool,
) -> list[str]:
    if not single_info:
        return []
    plane_spec, surface, offset_m = priors
    known = np.ones(len(points), dtype=bool)
    for k, _ in single_info:
        known[k] = False
    known_idx = np.flatnonzero(known)

    sources: dict[str, list[int]] = {}
    for k, v_idx in single_info:
        placed = _place_single_station(views[v_idx], k, plane_spec, surface, offset_m)
        if placed is not None:
            points[k] = placed
            sources.setdefault("plane" if plane_spec is not None else "surface", []).append(k)
            continue
        if len(known_idx) < _MIN_NEIGHBORS:
            message = "fewer than 2 stations are observed by >= 2 views and no plane/surface prior resolved depth"
            raise ValueError(message)
        guide = _interpolate_3d_station(points, known_idx, k, closed=closed)
        origin, direction = views[v_idx].origins[k], views[v_idx].directions[k]
        points[k] = origin + float(np.dot(guide - origin, direction)) * direction

        sources.setdefault("neighboring stations", []).append(k)
    return [
        f"station(s) {', '.join(map(str, indices))} observed by only 1 view, filled using {source}"
        for source, indices in sources.items()
    ]


def _triangulate_station(
    views: Sequence[ParsedView],
    k: int,
    angle: float,
    priors: tuple[PlaneSpec | None, SurfaceInput | None, float],
) -> NDArray[np.float64]:
    plane_spec, surface, offset_m = priors
    directions = np.array([v.directions[k] for v in views])
    if angle < MIN_TRIANGULATION_DEG:
        if surface is not None:
            for view in sorted(views, key=lambda v: -v.weight):
                hit = _place_single_station(view, k, None, surface, offset_m)
                if hit is not None:
                    return hit
            message = f"station {k} needs a depth prior but every ray missed the surface"
            raise ValueError(message)
        if plane_spec is None:
            raise baseline_error(angle)
        if np.max(np.abs(directions @ plane_spec.normal)) < math.sin(math.radians(MIN_GRAZING_DEG)):
            message = f"station {k} has a shallow baseline and only grazing rays to the plane"
            raise ValueError(message)
    origins = np.array([v.origins[k] for v in views])
    return solve_ray_ls(origins, directions, np.array([v.weight for v in views]), plane_spec)


def lift_paired(
    views: Sequence[ParsedView],
    *,
    plane_spec: PlaneSpec | None,
    surface: SurfaceInput | None,
    offset_m: float,
    closed: bool,
) -> LiftDraft:
    """Regime 4a: weighted multi-view ray least squares with optional `None` occluded stations."""
    require_multiple_views(views)
    counts = {len(v.points_2d) for v in views}
    if len(counts) != 1:
        message = (
            f"pairing='paired' requires every view to have the same point count, got {sorted(counts)}; "
            "use pairing='epipolar' for unequal point counts"
        )
        raise ValueError(message)
    n_pts = next(iter(counts))
    points = np.zeros((n_pts, VEC3), dtype=np.float64)
    misses = np.zeros(n_pts, dtype=np.float64)
    angles = np.full(n_pts, np.nan, dtype=np.float64)
    single_info: list[tuple[int, int]] = []
    priors = (plane_spec, surface, offset_m)

    for k in range(n_pts):
        obs_v = [idx for idx, v in enumerate(views) if v.valid[k]]
        if not obs_v:
            message = f"station {k} is occluded (None) in every view"
            raise ValueError(message)
        if len(obs_v) == 1:
            single_info.append((k, obs_v[0]))
            continue
        observed = [views[idx] for idx in obs_v]
        misses[k], angles[k] = station_geometry(observed, k)
        points[k] = _triangulate_station(observed, k, angles[k], priors)

    multi_mask = np.isfinite(angles)
    min_tri = float(angles[multi_mask].min()) if multi_mask.any() else None
    warnings = _fill_single_view_stations(views, points, single_info, priors, closed=closed)
    u_vals = arc_fractions(points, closed=closed)
    warnings.extend(prior_warnings(angles, u_vals, "surface" if surface is not None else "plane"))
    spans = spans_from_mask(~multi_mask, u_vals, np.zeros(n_pts), np.full(n_pts, MAX_SIGMA_MM), "single_view")
    epi = miss_report(misses[multi_mask], u_vals[multi_mask], warnings)
    return LiftDraft(points, None, None, None if min_tri is None else round(min_tri, 2), epi, spans, warnings)
