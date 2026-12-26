"""Single-view lifting regimes: ray-plane, surface projection, and visible apparent-contour silhouettes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.lift.views import (
    MIN_CLOSED,
    MIN_OPEN,
    RESAMPLE_COUNT,
    SINGULAR,
    VEC3,
    LiftDraft,
    ParsedView,
    PlaneSpec,
    SurfaceInput,
    arc_fractions,
    catmull_rom_resample_2d,
    deduplicate_3d,
    ortho_shifted_origins,
    project_canonical_2d,
    rays_from_canonical_2d,
    segment_fraction,
    segment_projections_2d,
    spans_from_mask,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

MIN_GRAZING_DEG = 15.0
_SIL_SELF_REL_TOL = 1e-4
_SIL_SELF_MIN_TOL = 1e-5
_DEPTH_JUMP_RATIO = 5.0
_MIN_TAN_CLAMP = 1e-3


def lift_plane(view: ParsedView, plane_spec: PlaneSpec) -> LiftDraft:
    """Regime 1: exact ray-plane intersection from one view, refusing grazing angles < 15 deg."""
    denom = view.directions @ plane_spec.normal
    angles_deg = np.degrees(np.arcsin(np.clip(np.abs(denom), 0.0, 1.0)))
    min_angle = float(angles_deg.min())
    if min_angle < MIN_GRAZING_DEG:
        message = (
            f"view rays meet the plane at {min_angle:.1f} deg (< {MIN_GRAZING_DEG:g} deg grazing limit); "
            "lift from a view more perpendicular to the plane"
        )
        raise ValueError(message)
    t_vals = ((plane_spec.origin[None, :] - view.origins) @ plane_spec.normal) / denom
    if not view.plane.parallel and (t_vals <= 0.0).any():
        message = "perspective view ray intersects the target plane behind the camera"
        raise ValueError(message)
    points = view.origins + t_vals[:, None] * view.directions
    return LiftDraft(points, None, None, None, None, [], [])


def surface_hits(
    view: ParsedView, surface: SurfaceInput, origins: NDArray[np.float64], directions: NDArray[np.float64]
) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
    origins = ortho_shifted_origins(view.plane, origins, surface.positions)
    hits = surface.cast_rays(origins.astype(np.float32), directions.astype(np.float32))
    rays = hits["ray"]
    hit_mask = np.zeros(len(origins), dtype=bool)
    hit_points = np.zeros_like(origins)
    hit_normals = np.zeros_like(origins)
    hit_mask[rays] = True
    hit_points[rays] = hits["point"]
    hit_normals[rays] = hits["normal"]
    return hit_mask, hit_points, hit_normals


def lift_surface(view: ParsedView, surface: SurfaceInput, *, offset_m: float, closed: bool) -> LiftDraft:
    """Regime 2: project 1-view rays onto `surface` plus normal `offset_m`, reporting misses and grazing spans."""
    hit_mask, hit_points, hit_normals = surface_hits(view, surface, view.origins, view.directions)
    n_total = len(hit_mask)
    kept = np.flatnonzero(hit_mask)
    minimum = MIN_CLOSED if closed else MIN_OPEN
    if len(kept) < minimum:
        message = f"only {len(kept)} of {n_total} rays hit the surface (need at least {minimum})"
        raise ValueError(message)

    warnings: list[str] = []
    missed = np.flatnonzero(~hit_mask)
    if len(missed) > 0:
        listed = ", ".join(str(i) for i in missed.tolist())
        warnings.append(f"{len(missed)} of {n_total} samples missed the surface (indices {listed}) and were omitted")

    pts = hit_points[kept] + offset_m * hit_normals[kept]
    normals = hit_normals[kept]
    dirs = view.directions[kept]
    angles_deg = np.degrees(np.arcsin(np.clip(np.abs(np.einsum("ij,ij->i", dirs, normals)), 0.0, 1.0)))
    sigmas = view.sigma_2d_mm / np.maximum(np.tan(np.radians(angles_deg)), _MIN_TAN_CLAMP)
    u_vals = arc_fractions(pts, closed=closed)
    spans = spans_from_mask(angles_deg < MIN_GRAZING_DEG, u_vals, angles_deg, sigmas, "grazing_surface")
    if spans:
        warnings.append(
            f"grazing surface incidence (< {MIN_GRAZING_DEG:g} deg, min {float(angles_deg.min()):.1f} deg) "
            "increases depth uncertainty; lift those spans from a more frontal view"
        )
    toward_cam = np.where((np.einsum("ij,ij->i", normals, -dirs) >= 0.0)[:, None], normals, -normals)
    return LiftDraft(pts, None, toward_cam, None, None, spans, warnings, kept_indices=kept)


def _candidate_silhouette_edges(
    view: ParsedView, surface: SurfaceInput
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Find front/back transition edges and open boundary edges before visibility filtering."""
    empty_pts = np.empty((0, VEC3), dtype=np.float64)
    pos, tris, weld = surface.positions, surface.triangles, surface.weld
    if len(tris) == 0:
        return empty_pts, empty_pts

    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    face_n = np.cross(p1 - p0, p2 - p0)
    valid_face = np.linalg.norm(face_n, axis=1) > SINGULAR
    to_cam = (
        np.broadcast_to(-view.plane.center_ray, face_n.shape)
        if view.plane.parallel
        else (view.plane.eye[None, :] - (p0 + p1 + p2) / 3.0)
    )
    front = (np.einsum("ij,ij->i", face_n, to_cam) > 0.0) & valid_face
    back = (~front) & valid_face

    w_tris = weld[tris]
    edge_w = np.concatenate((w_tris[:, [0, 1]], w_tris[:, [1, 2]], w_tris[:, [2, 0]]), axis=0)
    orig = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]), axis=0)
    f_idx = np.tile(np.arange(len(tris), dtype=np.intp), VEC3)
    lo, hi = np.minimum(edge_w[:, 0], edge_w[:, 1]), np.maximum(edge_w[:, 0], edge_w[:, 1])
    keep = valid_face[f_idx] & (lo != hi)
    lo, hi, f_idx, orig = lo[keep], hi[keep], f_idx[keep], orig[keep]
    if len(lo) == 0:
        return empty_pts, empty_pts

    order = np.lexsort((hi, lo))
    lo, hi, f_idx, orig = lo[order], hi[order], f_idx[order], orig[order]
    starts = np.flatnonzero(np.concatenate(([True], (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1]))))
    counts = np.diff(np.append(starts, len(lo)))
    has_front = np.add.reduceat(front[f_idx].astype(np.int32), starts) > 0
    has_back = np.add.reduceat(back[f_idx].astype(np.int32), starts) > 0
    chosen = starts[(counts == 1) | (has_front & has_back)]
    return pos[orig[chosen, 0]], pos[orig[chosen, 1]]


def _visible_matches(
    view: ParsedView, surface: SurfaceInput, points: NDArray[np.float64], tolerance: float
) -> NDArray[np.bool_]:
    if view.plane.parallel:
        origins = ortho_shifted_origins(view.plane, points, surface.positions)
    else:
        origins = np.broadcast_to(view.plane.eye, points.shape)
    delta = points - origins
    distances = np.linalg.norm(delta, axis=1)
    hits = surface.cast_rays(origins.astype(np.float32), (delta / distances[:, None]).astype(np.float32))
    rays = hits["ray"]
    visible = np.ones(len(points), dtype=bool)
    visible[rays] = hits["distance"] >= distances[rays] - tolerance
    return visible


def _silhouette_matches(view: ParsedView, surface: SurfaceInput, target: NDArray[np.float64]) -> NDArray[np.float64]:
    seg_a, seg_b = _candidate_silhouette_edges(view, surface)
    a, depth_a = project_canonical_2d(view.plane, seg_a)
    b, depth_b = project_canonical_2d(view.plane, seg_b)
    if not view.plane.parallel:
        ahead = (depth_a > SINGULAR) & (depth_b > SINGULAR)
        seg_a, seg_b = seg_a[ahead], seg_b[ahead]
        a, b = a[ahead], b[ahead]
        depth_a, depth_b = depth_a[ahead], depth_b[ahead]

    fractions, distances = segment_projections_2d(target, a, b)
    order = np.argsort(distances, axis=1)
    tolerance = max(_SIL_SELF_REL_TOL * float(np.linalg.norm(np.ptp(surface.positions, axis=0))), _SIL_SELF_MIN_TOL)
    matches = np.empty((len(target), VEC3), dtype=np.float64)
    pending = np.arange(len(target))
    # A long edge can be visible at one station and occluded at another. Try farther
    # candidates in growing batches so the ray caster can share the mesh acceleration structure.
    start, end = 0, 1
    while start < len(a) and len(pending):
        edges = order[pending, start:end]
        alpha = fractions[pending[:, None], edges]
        beta = segment_fraction(alpha, depth_a[edges], depth_b[edges], parallel=view.plane.parallel)
        points = seg_a[edges] + beta[..., None] * (seg_b[edges] - seg_a[edges])
        visible = _visible_matches(view, surface, points.reshape(-1, VEC3), tolerance).reshape(edges.shape)
        found = visible.any(axis=1)
        matches[pending[found]] = points[found, visible[found].argmax(axis=1)]
        pending = pending[~found]
        start, end = end, end * 2
    if len(pending):
        message = "surface has no visible silhouette edges in this view"
        raise ValueError(message)
    return matches


def lift_silhouette(view: ParsedView, surface: SurfaceInput, *, closed: bool) -> LiftDraft:
    """Regime 3: pair 2D target contour to visible apparent-contour silhouette and return `(target, start)`."""
    target_2d, _ = catmull_rom_resample_2d(view.points_2d, max(RESAMPLE_COUNT, len(view.points_2d)), closed=closed)
    q_3d = _silhouette_matches(view, surface, target_2d)
    target_o, target_d = rays_from_canonical_2d(view.plane, target_2d)
    t_along = ((q_3d - target_o) @ view.plane.forward) / np.maximum(target_d @ view.plane.forward, SINGULAR)
    t_3d = target_o + t_along[:, None] * target_d

    start_clean = deduplicate_3d(q_3d, closed=closed)
    minimum = MIN_CLOSED if closed else MIN_OPEN
    if len(start_clean) < minimum:
        message = "target curve maps to too few distinct silhouette points; draw along the visible silhouette"
        raise ValueError(message)

    warnings: list[str] = []
    step_q = np.linalg.norm(np.diff(q_3d, axis=0), axis=1)
    step_t = np.maximum(np.linalg.norm(np.diff(t_3d, axis=0), axis=1), 1e-6)
    jumps = np.flatnonzero(step_q > _DEPTH_JUMP_RATIO * step_t)
    if len(jumps) > 0:
        u_jump = float(jumps[0]) / max(len(q_3d) - 1, 1)
        warnings.append(
            f"silhouette pairing jumped across a depth discontinuity near u={u_jump:.2f}; "
            "split the contour at occluded overlaps"
        )
    return LiftDraft(t_3d, start_clean, None, None, None, [], warnings)
