"""Final geometric diagnostics: reprojection (mm/px), epipolar ray miss, and epipolar tangency spans."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.camera import MIN_TRIANGULATION_DEG, MM_PER_M, closest_sight_lines
from kata.kernels.lift.triangulation import EPIPOLAR_WARN_MM, baseline_error, miss_report, pair_crosses
from kata.kernels.lift.views import (
    MIN_OPEN,
    RESAMPLE_COUNT,
    SINGULAR,
    LiftDraft,
    ParsedView,
    arc_fractions,
    catmull_rom_resample_2d,
    closest_on_segments_2d,
    project_canonical_2d,
    rays_from_canonical_2d,
    segment_fraction,
    spans_from_mask,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

EPIPOLAR_TANGENCY_DEG = 15.0
_JOINT_VIEWS = 3
_MIN_PERSP_REF_DIST = 1e-2
_MIN_SIN_CLAMP = 1e-3
_MIN_TRI_CLAMP_DEG = 0.1


def _curve_tangents(points: NDArray[np.float64], *, closed: bool) -> NDArray[np.float64]:
    if closed:
        tang = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    elif len(points) == MIN_OPEN:
        tang = np.repeat((points[1] - points[0])[None, :], MIN_OPEN, axis=0)
    else:
        tang = np.empty_like(points)
        tang[0] = points[1] - points[0]
        tang[-1] = points[-1] - points[-2]
        tang[1:-1] = points[2:] - points[:-2]
    return tang / np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), SINGULAR)


def _detect_epipolar_tangency(
    views: Sequence[ParsedView], points_3d: NDArray[np.float64], *, closed: bool
) -> tuple[list[dict[str, Any]], NDArray[np.float64]]:
    n_pts = len(points_3d)
    tangents = _curve_tangents(points_3d, closed=closed)
    best_epi_angle = np.zeros(n_pts, dtype=np.float64)
    best_tri = np.zeros(n_pts, dtype=np.float64)

    for cross in pair_crosses(views, points_3d):
        sin_tri = np.clip(np.linalg.norm(cross, axis=1), 0.0, 1.0)
        best_tri = np.maximum(best_tri, np.degrees(np.arcsin(sin_tri)))
        epi_n = cross / np.maximum(sin_tri[:, None], SINGULAR)
        sin_epi = np.clip(np.abs(np.einsum("ij,ij->i", tangents, epi_n)), 0.0, 1.0)
        epi_deg = np.where(sin_tri > SINGULAR, np.degrees(np.arcsin(sin_epi)), 0.0)
        best_epi_angle = np.maximum(best_epi_angle, epi_deg)

    u_vals = arc_fractions(points_3d, closed=closed)
    denom = np.sin(np.radians(best_epi_angle)) * np.sin(np.radians(np.maximum(best_tri, _MIN_TRI_CLAMP_DEG)))
    sigmas = min(v.sigma_2d_mm for v in views) / np.maximum(denom, _MIN_SIN_CLAMP)
    spans = spans_from_mask(best_epi_angle < EPIPOLAR_TANGENCY_DEG, u_vals, best_epi_angle, sigmas, "epipolar_tangency")
    return spans, best_tri


def _metric_reproj_distance_mm(
    view: ParsedView, points_3d: NDArray[np.float64], target_2d: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    obs_o, obs_d = rays_from_canonical_2d(view.plane, target_2d)
    delta = points_3d - obs_o
    along = np.einsum("ij,ij->i", delta, obs_d)
    err_mm = np.linalg.norm(delta - along[:, None] * obs_d, axis=1) * MM_PER_M
    if not view.has_size:
        return err_mm, None
    pred_px, _ = view.plane.pixels(points_3d)
    t_ref = np.zeros_like(along) if view.plane.parallel else np.maximum(along, _MIN_PERSP_REF_DIST)
    obs_px, _ = view.plane.pixels(obs_o + t_ref[:, None] * obs_d)
    return err_mm, np.linalg.norm(pred_px - obs_px, axis=1)


def _view_curve_reprojection(
    view: ParsedView,
    curve_dense: NDArray[np.float64],
    *,
    closed: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    poly, _ = catmull_rom_resample_2d(view.points_2d, RESAMPLE_COUNT, closed=closed)
    seg_a = poly if closed else poly[:-1]
    seg_b = np.roll(poly, -1, axis=0) if closed else poly[1:]
    proj, depth = project_canonical_2d(view.plane, curve_dense)
    _, _, closest_fwd, _ = closest_on_segments_2d(proj, seg_a, seg_b)
    matched_rays = rays_from_canonical_2d(view.plane, closest_fwd)
    mm_fwd, px_fwd = _metric_reproj_distance_mm(view, curve_dense, closest_fwd)

    p_a = proj if closed else proj[:-1]
    p_b = np.roll(proj, -1, axis=0) if closed else proj[1:]
    b_s, b_a, _, _ = closest_on_segments_2d(view.points_2d, p_a, p_b)
    b_next = (b_s + 1) % len(curve_dense) if closed else b_s + 1
    b_a = segment_fraction(b_a, depth[b_s], depth[b_next], parallel=view.plane.parallel)
    pts_b = (1.0 - b_a)[:, None] * curve_dense[b_s] + b_a[:, None] * curve_dense[b_next]
    mm_bwd, px_bwd = _metric_reproj_distance_mm(view, pts_b, view.points_2d)
    err_mm = np.concatenate((mm_fwd, mm_bwd))
    err_px = None if (px_fwd is None or px_bwd is None) else np.concatenate((px_fwd, px_bwd))
    return err_mm, err_px, matched_rays


def _epipolar_post_stats(
    views: Sequence[ParsedView],
    curve_dense: NDArray[np.float64],
    matched_rays: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
    *,
    closed: bool,
) -> tuple[dict[str, float] | None, NDArray[np.float64], list[dict[str, Any]], list[str]]:
    n_pts = len(curve_dense)
    misses = np.zeros(n_pts, dtype=np.float64)
    for i, first in enumerate(matched_rays):
        for second in matched_rays[i + 1 :]:
            _, gap, _ = closest_sight_lines(first, second)
            misses = np.maximum(misses, gap * MM_PER_M)
    warnings: list[str] = []
    epi_miss = miss_report(misses, arc_fractions(curve_dense, closed=closed), warnings)
    tang_spans, angles = _detect_epipolar_tangency(views, curve_dense, closed=closed)
    if tang_spans:
        u_text = ", ".join(f"[{s['u'][0]:.2f}, {s['u'][1]:.2f}]" for s in tang_spans)
        warnings.append(
            f"epipolar tangency near u={u_text}: curve runs nearly parallel to the epipolar plane; "
            "add an elevated/oblique view, pass plane/surface, or use pairing='paired'"
        )
    return epi_miss, angles, tang_spans, warnings


def _check_prior_coverage(
    draft: LiftDraft, angles: NDArray[np.float64], curve_dense: NDArray[np.float64], *, closed: bool
) -> None:
    weak = angles < MIN_TRIANGULATION_DEG
    if not weak.any():
        return
    if draft.prior_mask is None:
        raise baseline_error(float(angles.min()))
    u = arc_fractions(curve_dense, closed=closed)
    stations = arc_fractions(draft.points, closed=closed)
    supported = np.interp(u, stations, draft.prior_mask, period=1.0 if closed else None)
    if (supported[weak] == 0).any():
        message = "a shallow part of the fitted curve lacks depth support, split the curve or add another view"
        raise ValueError(message)


def finalize_diagnostics(
    views: Sequence[ParsedView],
    draft: LiftDraft,
    curves_eval: tuple[NDArray[np.float64], NDArray[np.float64] | None],
    *,
    closed: bool,
) -> tuple[dict[str, Any], dict[str, float] | None, float | None, list[dict[str, Any]], list[str]]:
    """Compute reprojection, epipolar miss, triangulation angle, and tangency spans on the fitted curve."""
    curve_dense, curve_stations = curves_eval
    per_view: list[dict[str, float]] = []
    all_mm: list[NDArray[np.float64]] = []
    all_px: list[NDArray[np.float64]] = []
    matched_rays: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []

    for view in views:
        if curve_stations is not None:
            if draft.kept_indices is not None:
                obs_2d, pts_eval = view.points_2d[draft.kept_indices], curve_stations
            else:
                obs_2d, pts_eval = view.points_2d[view.valid], curve_stations[view.valid]
            err_mm, err_px = _metric_reproj_distance_mm(view, pts_eval, obs_2d)
        else:
            err_mm, err_px, rays = _view_curve_reprojection(view, curve_dense, closed=closed)
            matched_rays.append(rays)

        all_mm.append(err_mm)
        entry: dict[str, float] = {"max": float(err_mm.max()), "rms": float(np.sqrt(np.mean(err_mm**2)))}
        if err_px is not None:
            all_px.append(err_px)
            entry["max_px"] = float(err_px.max())
            entry["rms_px"] = float(np.sqrt(np.mean(err_px**2)))
        per_view.append(entry)

    flat_mm = np.concatenate(all_mm)
    reproj: dict[str, Any] = {
        "max": float(flat_mm.max()),
        "rms": float(np.sqrt(np.mean(flat_mm**2))),
        "per_view": per_view,
    }
    if all(v.has_size for v in views) and all_px:
        flat_px = np.concatenate(all_px)
        reproj["max_px"] = float(flat_px.max())
        reproj["rms_px"] = float(np.sqrt(np.mean(flat_px**2)))

    warnings, spans = list(draft.warnings), list(draft.uncertain_spans)
    epi_miss, min_tri = draft.epipolar_miss_mm, draft.min_triangulation_deg
    if matched_rays and len(views) > 1:
        epi_miss, angles, tang_spans, epi_warnings = _epipolar_post_stats(
            views, curve_dense, matched_rays, closed=closed
        )
        _check_prior_coverage(draft, angles, curve_dense, closed=closed)
        min_tri = round(float(angles.min()), 2)
        spans.extend(tang_spans)
        warnings.extend(epi_warnings)
    if len(views) >= _JOINT_VIEWS and reproj["max"] > EPIPOLAR_WARN_MM:
        warnings.append(
            f"joint fit reprojection error reaches {reproj['max']:.2f} mm, check view alignment and correspondence"
        )
    return reproj, epi_miss, min_tri, spans, warnings
