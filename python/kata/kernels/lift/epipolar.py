"""Multi-view epipolar dynamic programming and damped Gauss-Newton cubic B-spline refinement."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.camera import MIN_TRIANGULATION_DEG, closest_sight_lines
from kata.kernels.lift.single import lift_plane, surface_hits
from kata.kernels.lift.triangulation import (
    baseline_error,
    pair_crosses,
    prior_warnings,
    require_multiple_views,
    same_eye,
)
from kata.kernels.lift.views import (
    RESAMPLE_COUNT,
    SINGULAR,
    VEC2,
    VEC3,
    LiftDraft,
    ParsedView,
    PlaneSpec,
    SurfaceInput,
    arc_fractions,
    catmull_rom_resample_2d,
    closest_on_segments_2d,
    project_canonical_2d,
    ray_angle_deg,
    rays_from_canonical_2d,
    segment_fraction,
    transverse_axes,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from kata.kernels.camera import CameraPlane

_SPLINE_DEGREE = 3
_MIN_OPEN_CTRL = 6
_MIN_CLOSED_CTRL = 8
_MAX_SPLINE_CTRL = 20
_GN_MAX_ITERS = 15
_GN_LM_TRIES = 6
_GN_STEP_TOL = 1e-7
_GN_FAIR_WEIGHT = 1e-4
_GN_BACK_WEIGHT = 0.5
_GN_TANGENT_WEIGHT = 0.1
_GN_ANCHOR_WEIGHT = 2.0
_GN_PLANE_WEIGHT = 100.0
_REV_PREFER_RATIO = 0.85
_CYCLIC_CANDIDATES = 8
_CYCLIC_STRIDE = 8
_BEHIND_PENALTY_M = 1e3
_DP_TIE_SCALE = 1e-8
_DP_STEP_UP = 1
_DP_STEP_LEFT = 2


@dataclass(frozen=True)
class _DPSetup:
    views: Sequence[ParsedView]
    dense_2d: Sequence[NDArray[np.float64]]
    miss: NDArray[np.float64]
    midpoints: NDArray[np.float64]
    anchors: list[tuple[int, int]]
    tie_eps: float
    closed: bool


@dataclass(frozen=True)
class _GNContext:
    basis: NDArray[np.float64]
    d2_mat: NDArray[np.float64]
    views: Sequence[ParsedView]
    dense_2d: Sequence[NDArray[np.float64]]
    ref_scales: Sequence[float]
    anchor_rows: Sequence[tuple[int, NDArray[np.float64], NDArray[np.float64]]]
    plane_spec: PlaneSpec | None
    closed: bool


def _skew_matrix(
    rays_a: tuple[NDArray[np.float64], NDArray[np.float64]],
    rays_b: tuple[NDArray[np.float64], NDArray[np.float64]],
    *,
    persp_a: bool,
    persp_b: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    o_a, d_a = rays_a
    o_b, d_b = rays_b
    a, u, b, v = np.broadcast_arrays(o_a[:, None], d_a[:, None], o_b[None, :], d_b[None, :])
    midpoints, miss, angle = closest_sight_lines((a, u), (b, v))
    invalid = angle <= SINGULAR
    if persp_a:
        invalid |= ((midpoints - a) * u).sum(axis=-1) <= 0.0
    if persp_b:
        invalid |= ((midpoints - b) * v).sum(axis=-1) <= 0.0
    return np.where(invalid, miss + _BEHIND_PENALTY_M, miss), midpoints


def _dp_backtrack(step: NDArray[np.int8]) -> list[tuple[int, int]]:
    i, j = step.shape[0] - 1, step.shape[1] - 1
    path: list[tuple[int, int]] = []
    while i > 0 or j > 0:
        path.append((i, j))
        move = int(step[i, j])
        i -= int(move != _DP_STEP_LEFT)
        j -= int(move != _DP_STEP_UP)
    path.append((0, 0))
    path.reverse()
    return path


def _dp_block(cost_sq: NDArray[np.float64], tie_eps: float) -> tuple[float, list[tuple[int, int]]]:
    """Monotonic `(0, 0) -> (m - 1, n - 1)` DTW path with length-balanced diagonal weighting."""
    rows, cols = cost_sq.shape
    dp = np.full((rows, cols), np.inf, dtype=np.float64)
    step = np.zeros((rows, cols), dtype=np.int8)
    dp[0, 0] = 0.0
    dp[1:, 0] = np.cumsum(cost_sq[1:, 0] + tie_eps)
    step[1:, 0] = _DP_STEP_UP
    dp[0, 1:] = np.cumsum(cost_sq[0, 1:] + tie_eps)
    step[0, 1:] = _DP_STEP_LEFT
    for i in range(1, rows):
        c_row, prev = cost_sq[i], dp[i - 1]
        for j in range(1, cols):
            c_ij = c_row[j]
            d_diag = prev[j - 1] + 2.0 * c_ij
            d_up = prev[j] + c_ij + tie_eps
            d_left = dp[i, j - 1] + c_ij + tie_eps
            if d_diag <= d_up and d_diag <= d_left:
                dp[i, j] = d_diag
            elif d_up <= d_left:
                dp[i, j], step[i, j] = d_up, _DP_STEP_UP
            else:
                dp[i, j], step[i, j] = d_left, _DP_STEP_LEFT
    return float(dp[-1, -1]), _dp_backtrack(step)


def _dp_open_anchored(
    cost_sq: NDArray[np.float64], anchors: list[tuple[int, int]], tie_eps: float
) -> tuple[float, list[tuple[int, int]]] | None:
    rows, cols = cost_sq.shape
    waypoints = [(0, 0), *sorted(anchors), (rows - 1, cols - 1)]
    clean = [waypoints[0]]
    for pt in waypoints[1:]:
        if pt[0] < clean[-1][0] or pt[1] < clean[-1][1]:
            return None
        if pt != clean[-1]:
            clean.append(pt)
    total = 0.0
    full_path: list[tuple[int, int]] = []
    for (i0, j0), (i1, j1) in itertools.pairwise(clean):
        sub_cost, sub_path = _dp_block(cost_sq[i0 : i1 + 1, j0 : j1 + 1], tie_eps)
        total += sub_cost
        shifted = [(i0 + di, j0 + dj) for di, dj in sub_path]
        full_path.extend(shifted[1:] if full_path else shifted)
    return total, full_path


def _path_to_points(
    path: list[tuple[int, int]],
    midpoints: NDArray[np.float64],
    shifts: tuple[int, int],
    *,
    reverse_b: bool,
) -> NDArray[np.float64]:
    count = len(midpoints)
    shift_a, shift_b = shifts
    accum = np.zeros((count, VEC3), dtype=np.float64)
    hits = np.zeros(count, dtype=np.intp)
    for i_loc, j_loc in path:
        i_orig = (shift_a + i_loc) % count
        j_raw = (shift_b + j_loc) % count
        j_orig = (count - 1 - j_raw) if reverse_b else j_raw
        accum[i_orig] += midpoints[i_orig, j_orig]
        hits[i_orig] += 1
    return accum / np.maximum(hits[:, None], 1)


def _all_views_mse(
    pts_3d: NDArray[np.float64],
    views: Sequence[ParsedView],
    dense_2d: Sequence[NDArray[np.float64]],
    *,
    closed: bool,
) -> float:
    total = 0.0
    for view, poly in zip(views, dense_2d, strict=True):
        proj, depth = project_canonical_2d(view.plane, pts_3d)
        if not view.plane.parallel and (depth <= SINGULAR).any():
            return float("inf")
        seg_a = poly if closed else poly[:-1]
        seg_b = np.roll(poly, -1, axis=0) if closed else poly[1:]
        _, _, _, dist = closest_on_segments_2d(proj, seg_a, seg_b)
        scale = 1.0 if view.plane.parallel else float(np.median(depth))
        total += view.weight * float(np.mean((dist * scale) ** 2))
    return total


def _score_candidate(pts_3d: NDArray[np.float64], setup: _DPSetup, dp_cost: float) -> float:
    if len(setup.views) <= VEC2:
        return dp_cost
    return _all_views_mse(pts_3d, setup.views, setup.dense_2d, closed=setup.closed)


def _closed_shift_pairs(cost_sq: NDArray[np.float64], anchors: list[tuple[int, int]]) -> list[tuple[int, int]]:
    count = len(cost_sq)
    if anchors:
        return [anchors[0]]
    top = np.argsort(cost_sq[0])[:_CYCLIC_CANDIDATES].tolist()
    grid = list(range(0, count, _CYCLIC_STRIDE))
    return [(0, s) for s in sorted(set(top) | set(grid))]


def _wrap_cost(cost_sq: NDArray[np.float64], shift_a: int, shift_b: int) -> NDArray[np.float64]:
    count = len(cost_sq)
    rolled = np.roll(np.roll(cost_sq, -shift_a, axis=0), -shift_b, axis=1)
    wrapped = np.empty((count + 1, count + 1), dtype=np.float64)
    wrapped[:count, :count] = rolled
    wrapped[count, :count] = rolled[0]
    wrapped[:count, count] = rolled[:, 0]
    wrapped[count, count] = rolled[0, 0]
    return wrapped


def _dp_candidates(setup: _DPSetup, *, rev: bool) -> list[tuple[float, NDArray[np.float64]]]:
    count = len(setup.miss)
    cost_sq = (setup.miss[:, ::-1] if rev else setup.miss) ** 2
    pins = [(ia, (count - 1 - ib) if rev else ib) for ia, ib in setup.anchors]
    if not setup.closed:
        res = _dp_open_anchored(cost_sq, pins, setup.tie_eps)
        if res is None:
            return []
        pts = _path_to_points(res[1], setup.midpoints, (0, 0), reverse_b=rev)
        return [(_score_candidate(pts, setup, res[0]), pts)]

    found: list[tuple[float, NDArray[np.float64]]] = []
    for sa, sb in _closed_shift_pairs(cost_sq, pins):
        wrapped = _wrap_cost(cost_sq, sa, sb)
        pins_shifted = [((ia - sa) % count, (ib - sb) % count) for ia, ib in pins]
        res = _dp_open_anchored(wrapped, pins_shifted, setup.tie_eps)
        if res is None:
            continue
        pts = _path_to_points(res[1][:-1], setup.midpoints, (sa, sb), reverse_b=rev)
        found.append((_score_candidate(pts, setup, res[0]), pts))
    return found


@dataclass(frozen=True)
class _DPInput:
    views: Sequence[ParsedView]
    dense_2d: Sequence[NDArray[np.float64]]
    dense_rays: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]]
    vert_u: Sequence[NDArray[np.float64]]
    pair: tuple[int, int]
    closed: bool


def _solve_epipolar_dp(inp: _DPInput) -> NDArray[np.float64]:
    va, vb = inp.pair
    miss, mids = _skew_matrix(
        inp.dense_rays[va],
        inp.dense_rays[vb],
        persp_a=not inp.views[va].plane.parallel,
        persp_b=not inp.views[vb].plane.parallel,
    )
    count = len(miss)
    scale = max(float(np.linalg.norm(mids.max(axis=(0, 1)) - mids.min(axis=(0, 1)))), 1e-3)
    inv_a = {lbl: idx for idx, lbl in inp.views[va].anchors.items()}
    inv_b = {lbl: idx for idx, lbl in inp.views[vb].anchors.items()}
    denom = count if inp.closed else count - 1
    anchors = [
        (
            round(float(inp.vert_u[va][inv_a[lbl]]) * denom) % count,
            round(float(inp.vert_u[vb][inv_b[lbl]]) * denom) % count,
        )
        for lbl in sorted(inv_a.keys() & inv_b.keys())
    ]
    setup = _DPSetup(inp.views, inp.dense_2d, miss, mids, anchors, _DP_TIE_SCALE * (scale**2), inp.closed)

    fwd = _dp_candidates(setup, rev=False)
    rev = _dp_candidates(setup, rev=True)
    best_fwd = min(fwd, key=lambda item: item[0]) if fwd else None
    best_rev = min(rev, key=lambda item: item[0]) if rev else None
    if best_fwd is None and best_rev is None:
        message = "anchor constraints are inconsistent with monotonic curve correspondence"
        raise ValueError(message)
    if best_fwd is None:
        assert best_rev is not None  # noqa: S101
        return best_rev[1]
    if best_rev is not None and best_rev[0] < _REV_PREFER_RATIO * best_fwd[0]:
        return best_rev[1]
    return best_fwd[1]


def _bspline_basis(u_vals: NDArray[np.float64], n_ctrl: int, *, closed: bool) -> NDArray[np.float64]:
    """Uniform cubic B-spline evaluation matrix of shape `(len(u_vals), n_ctrl)`."""
    n_u = len(u_vals)
    if closed:
        basis = np.zeros((n_u, n_ctrl), dtype=np.float64)
        scaled = (u_vals % 1.0) * n_ctrl
        span = np.floor(scaled).astype(np.intp) % n_ctrl
        t = scaled - np.floor(scaled)
        rows = np.arange(n_u)
        basis[rows, (span - 1) % n_ctrl] += ((1.0 - t) ** 3) / 6.0
        basis[rows, span] += (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0
        basis[rows, (span + 1) % n_ctrl] += (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0
        basis[rows, (span + 2) % n_ctrl] += (t**3) / 6.0
        return basis

    knots = np.concatenate(([0.0, 0.0, 0.0], np.linspace(0.0, 1.0, n_ctrl - _SPLINE_DEGREE + 1), [1.0, 1.0, 1.0]))
    n_basis = len(knots) - 1
    n_cur = np.zeros((n_u, n_basis), dtype=np.float64)
    for i in range(n_basis):
        n_cur[(u_vals >= knots[i]) & (u_vals < knots[i + 1]), i] = 1.0
    n_cur[u_vals >= 1.0, n_ctrl - 1] = 1.0
    for deg in range(1, _SPLINE_DEGREE + 1):
        n_next = np.zeros((n_u, n_basis - deg), dtype=np.float64)
        for i in range(n_basis - deg):
            if (d1 := knots[i + deg] - knots[i]) > 0.0:
                n_next[:, i] += ((u_vals - knots[i]) / d1) * n_cur[:, i]
            if (d2 := knots[i + deg + 1] - knots[i + 1]) > 0.0:
                n_next[:, i] += ((knots[i + deg + 1] - u_vals) / d2) * n_cur[:, i + 1]
        n_cur = n_next
    return n_cur[:, :n_ctrl]


def _second_diff_matrix(n_ctrl: int, *, closed: bool) -> NDArray[np.float64]:
    rows = n_ctrl if closed else max(n_ctrl - 2, 0)
    mat = np.zeros((rows, n_ctrl), dtype=np.float64)
    for i in range(rows):
        if closed:
            mat[i, (i - 1) % n_ctrl], mat[i, i], mat[i, (i + 1) % n_ctrl] = 1.0, -2.0, 1.0
        else:
            mat[i, i], mat[i, i + 1], mat[i, i + 2] = 1.0, -2.0, 1.0
    return mat


def _proj_and_jacobian(
    plane: CameraPlane, points_3d: NDArray[np.float64], scale: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    proj, depth = project_canonical_2d(plane, points_3d)
    if plane.parallel:
        return proj, np.broadcast_to(transverse_axes(plane) * scale, (len(proj), VEC2, VEC3))
    jac = plane.view[:2, :3] - proj[:, :, None] * plane.forward
    return proj, jac * (scale / np.maximum(depth, SINGULAR))[:, None, None]


def _add_normal_eq(
    hess: NDArray[np.float64],
    grad: NDArray[np.float64],
    basis_rows: NDArray[np.float64],
    jac_2x3: NDArray[np.float64],
    resid_2: NDArray[np.float64],
) -> float:
    n_ctrl = basis_rows.shape[1]
    j_full = np.einsum("nk,ncd->ncdk", basis_rows, jac_2x3).transpose(0, 1, 3, 2).reshape(-1, n_ctrl * VEC3)
    r_flat = resid_2.reshape(-1)
    hess += j_full.T @ j_full
    grad += j_full.T @ r_flat
    return float(np.dot(r_flat, r_flat))


def _view_gn_terms(
    ctx: _GNContext,
    ctrl: NDArray[np.float64],
    pts: NDArray[np.float64],
    v_idx: int,
    accum: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> float:
    hess, grad = accum
    view, poly, scale = ctx.views[v_idx], ctx.dense_2d[v_idx], ctx.ref_scales[v_idx]
    w_sqrt = math.sqrt(view.weight)
    proj, jac = _proj_and_jacobian(view.plane, pts, scale)
    seg_a = poly if ctx.closed else poly[:-1]
    seg_b = np.roll(poly, -1, axis=0) if ctx.closed else poly[1:]
    best_s, alpha, closest, _ = closest_on_segments_2d(proj, seg_a, seg_b)

    edge = seg_b[best_s] - seg_a[best_s]
    tang = edge / np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), SINGULAR)
    norm = np.column_stack((-tang[:, 1], tang[:, 0]))
    diff_m = (proj - closest) * scale
    t_wt = np.full(len(pts), _GN_TANGENT_WEIGHT, dtype=np.float64)
    if not ctx.closed:
        t_wt[0] = t_wt[-1] = 1.0
        at_end = ((best_s == 0) & (alpha <= 0.0)) | ((best_s == len(seg_a) - 1) & (alpha >= 1.0))
        t_wt = np.where(at_end, 1.0, t_wt)

    r_fwd = w_sqrt * np.column_stack((np.einsum("ij,ij->i", diff_m, norm), t_wt * np.einsum("ij,ij->i", diff_m, tang)))
    j_fwd = np.empty_like(jac)
    j_fwd[:, 0, :] = w_sqrt * np.einsum("ij,ijk->ik", norm, jac)
    j_fwd[:, 1, :] = (w_sqrt * t_wt)[:, None] * np.einsum("ij,ijk->ik", tang, jac)
    cost = _add_normal_eq(hess, grad, ctx.basis, j_fwd, r_fwd)

    p_a = proj if ctx.closed else proj[:-1]
    p_b = np.roll(proj, -1, axis=0) if ctx.closed else proj[1:]
    b_s, b_a, _, _ = closest_on_segments_2d(view.points_2d, p_a, p_b)
    b_next = (b_s + 1) % len(pts) if ctx.closed else b_s + 1
    depth = (pts - view.plane.eye) @ view.plane.forward
    b_a = segment_fraction(b_a, depth[b_s], depth[b_next], parallel=view.plane.parallel)
    b_rows = (1.0 - b_a)[:, None] * ctx.basis[b_s] + b_a[:, None] * ctx.basis[b_next]
    proj_at, jac_at = _proj_and_jacobian(view.plane, b_rows @ ctrl, scale)
    w_back = w_sqrt * _GN_BACK_WEIGHT * math.sqrt(len(pts) / max(len(view.points_2d), 1))
    cost += _add_normal_eq(hess, grad, b_rows, w_back * jac_at, w_back * (proj_at - view.points_2d) * scale)

    for a_v, a_row, a_obs in ctx.anchor_rows:
        if a_v == v_idx:
            p_pin, j_pin = _proj_and_jacobian(view.plane, (a_row @ ctrl)[None, :], scale)
            w_pin = w_sqrt * _GN_ANCHOR_WEIGHT
            cost += _add_normal_eq(hess, grad, a_row[None, :], w_pin * j_pin, w_pin * (p_pin - a_obs[None, :]) * scale)
    return cost


def _gn_system(ctx: _GNContext, ctrl: NDArray[np.float64]) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    dim = len(ctrl) * VEC3
    hess = np.zeros((dim, dim), dtype=np.float64)
    grad = np.zeros(dim, dtype=np.float64)
    pts = ctx.basis @ ctrl
    cost = sum(_view_gn_terms(ctx, ctrl, pts, v_idx, (hess, grad)) for v_idx in range(len(ctx.views)))

    if len(ctx.d2_mat) > 0:
        d2_ctrl = ctx.d2_mat @ ctrl
        d2_gram = _GN_FAIR_WEIGHT * (ctx.d2_mat.T @ ctx.d2_mat)
        for axis in range(VEC3):
            sl = slice(axis, dim, VEC3)
            hess[sl, sl] += d2_gram
            grad[sl] += _GN_FAIR_WEIGHT * (ctx.d2_mat.T @ d2_ctrl[:, axis])
        cost += _GN_FAIR_WEIGHT * float(np.sum(d2_ctrl**2))

    if ctx.plane_spec is not None:
        dist_p = (pts - ctx.plane_spec.origin[None, :]) @ ctx.plane_spec.normal
        j_p = np.einsum("nk,d->nkd", ctx.basis, ctx.plane_spec.normal).reshape(len(pts), dim)
        hess += _GN_PLANE_WEIGHT * (j_p.T @ j_p)
        grad += _GN_PLANE_WEIGHT * (j_p.T @ dist_p)
        cost += _GN_PLANE_WEIGHT * float(np.dot(dist_p, dist_p))
    return cost, hess, grad


def _anchor_parameter(
    views: Sequence[ParsedView], entries: list[tuple[int, int]], points: NDArray[np.float64], *, closed: bool
) -> float:
    # Minimize squared distance to the label rays along each chord. Parallel rays can locate
    # a label on an already reconstructed curve even though they cannot triangulate it alone.
    start = points if closed else points[:-1]
    step = (np.roll(points, -1, axis=0) if closed else points[1:]) - start
    origins = np.array([views[v].origins[p] for v, p in entries])
    directions = np.array([views[v].directions[p] for v, p in entries])
    weights = np.sqrt([views[v].weight for v, _ in entries])[:, None, None]
    offset = weights * np.cross(start - origins[:, None], directions[:, None])
    slope = weights * np.cross(step, directions[:, None])
    denom = (slope**2).sum(axis=(0, 2))
    numerator = -(slope * offset).sum(axis=(0, 2))
    t = np.clip(np.divide(numerator, denom, out=np.zeros_like(numerator), where=denom > 0), 0, 1)
    error = ((offset + t[None, :, None] * slope) ** 2).sum(axis=(0, 2))
    idx = int(error.argmin())
    return float(idx + t[idx]) / len(step)


def _build_anchor_rows(
    views: Sequence[ParsedView],
    init_pts: NDArray[np.float64],
    n_ctrl: int,
    *,
    closed: bool,
) -> list[tuple[int, NDArray[np.float64], NDArray[np.float64]]]:
    by_label: dict[str, list[tuple[int, int]]] = {}
    for v_idx, view in enumerate(views):
        for p_idx, lbl in view.anchors.items():
            by_label.setdefault(lbl, []).append((v_idx, p_idx))
    rows: list[tuple[int, NDArray[np.float64], NDArray[np.float64]]] = []
    for entries in by_label.values():
        if len(entries) < VEC2:
            continue
        u_anchor = _anchor_parameter(views, entries, init_pts, closed=closed)
        basis_row = _bspline_basis(np.array([u_anchor]), n_ctrl, closed=closed)[0]
        rows.extend((v_idx, basis_row, views[v_idx].points_2d[p_idx]) for v_idx, p_idx in entries)
    return rows


def _lm_step(
    ctx: _GNContext,
    ctrl: NDArray[np.float64],
    state: tuple[float, NDArray[np.float64], NDArray[np.float64]],
    mu: float,
) -> tuple[NDArray[np.float64], tuple[float, NDArray[np.float64], NDArray[np.float64]], float, float | None]:
    cost, hess, grad = state
    diag = np.maximum(np.diag(hess), 1e-8)
    for _ in range(_GN_LM_TRIES):
        try:
            delta = -np.linalg.solve(hess + mu * np.diag(diag), grad)
        except np.linalg.LinAlgError:
            mu *= 10.0
            continue
        cand_ctrl = ctrl + delta.reshape(len(ctrl), VEC3)
        cand_state = _gn_system(ctx, cand_ctrl)
        if cand_state[0] < cost:
            return cand_ctrl, cand_state, max(mu * 0.3, 1e-9), float(np.max(np.abs(delta)))
        mu *= 5.0
    return ctrl, state, mu, None


def _refine_bspline_gn(
    init_pts: NDArray[np.float64],
    views: Sequence[ParsedView],
    dense_2d: Sequence[NDArray[np.float64]],
    plane_spec: PlaneSpec | None,
    *,
    closed: bool,
) -> NDArray[np.float64]:
    max_n = max(len(v.points_2d) for v in views)
    n_ctrl = min(max(_MIN_CLOSED_CTRL if closed else _MIN_OPEN_CTRL, max_n + 4), _MAX_SPLINE_CTRL)
    u_eval = np.linspace(0.0, 1.0, len(init_pts), endpoint=not closed)
    basis = _bspline_basis(u_eval, n_ctrl, closed=closed)
    d2_mat = _second_diff_matrix(n_ctrl, closed=closed)
    ctrl = np.linalg.solve(basis.T @ basis + 1e-3 * (d2_mat.T @ d2_mat) + SINGULAR * np.eye(n_ctrl), basis.T @ init_pts)
    ref_scales = [
        1.0 if v.plane.parallel else max(float(np.median((init_pts - v.plane.eye[None, :]) @ v.plane.forward)), 1e-3)
        for v in views
    ]
    anchor_rows = _build_anchor_rows(views, init_pts, n_ctrl, closed=closed)
    ctx = _GNContext(basis, d2_mat, views, dense_2d, ref_scales, anchor_rows, plane_spec, closed)

    mu = 1e-3
    state = _gn_system(ctx, ctrl)
    for _ in range(_GN_MAX_ITERS):
        ctrl, state, mu, step_norm = _lm_step(ctx, ctrl, state, mu)
        if step_norm is None or step_norm < _GN_STEP_TOL:
            break
    return basis @ ctrl


def _candidate_baseline_pairs(views: Sequence[ParsedView]) -> list[tuple[tuple[int, int], float]]:
    pairs: list[tuple[tuple[int, int], float]] = []
    for i in range(len(views)):
        di = views[i].directions[views[i].valid].mean(axis=0)
        di /= max(float(np.linalg.norm(di)), SINGULAR)
        for j in range(i + 1, len(views)):
            dj = views[j].directions[views[j].valid].mean(axis=0)
            dj /= max(float(np.linalg.norm(dj)), SINGULAR)
            angle = 0.0 if same_eye(views[i], views[j]) else float(ray_angle_deg(di, dj))
            pairs.append(((i, j), angle))
    pairs.sort(key=lambda item: item[1], reverse=True)
    return pairs


def _best_dp_init(base: _DPInput, candidates: Sequence[tuple[tuple[int, int], float]]) -> NDArray[np.float64]:
    valid_pairs = [pair for pair, ang in candidates if ang >= MIN_TRIANGULATION_DEG]
    chosen = valid_pairs[:VEC3]
    best_pts: NDArray[np.float64] | None = None
    best_err = float("inf")
    for pair in chosen:
        pts = _solve_epipolar_dp(_DPInput(base.views, base.dense_2d, base.dense_rays, base.vert_u, pair, base.closed))
        if len(chosen) == 1:
            return pts
        err = _all_views_mse(pts, base.views, base.dense_2d, closed=base.closed)
        if best_pts is None or err < best_err:
            best_err, best_pts = err, pts
    assert best_pts is not None  # noqa: S101
    return best_pts


def _surface_depth(
    primary: ParsedView, surface: SurfaceInput, coords: NDArray[np.float64], offset_m: float
) -> NDArray[np.float64]:
    origins, directions = rays_from_canonical_2d(primary.plane, coords)
    hit, points, normals = surface_hits(primary, surface, origins, directions)
    if not hit.all():
        message = f"{int((~hit).sum())} rays in a shallow span missed the surface, supply depth or another view"
        raise ValueError(message)
    return points + offset_m * normals


def _support_shallow_spans(
    views: Sequence[ParsedView],
    points: NDArray[np.float64],
    surface: SurfaceInput,
    offset_m: float,
    *,
    closed: bool,
) -> LiftDraft:
    sine = np.zeros(len(points))
    for cross in pair_crosses(views, points):
        sine = np.maximum(sine, np.linalg.norm(cross, axis=1))
    angles = np.degrees(np.arcsin(np.minimum(sine, 1.0)))
    weak = angles < MIN_TRIANGULATION_DEG
    if not weak.any():
        return LiftDraft(points, None, None, None, None, [], [])
    primary = max(views, key=lambda view: view.weight)
    projection, _ = project_canonical_2d(primary.plane, points[weak])
    poly, _ = catmull_rom_resample_2d(primary.points_2d, RESAMPLE_COUNT, closed=closed)
    a, b = (poly, np.roll(poly, -1, axis=0)) if closed else (poly[:-1], poly[1:])
    _, _, observed, _ = closest_on_segments_2d(projection, a, b)
    points[weak] = _surface_depth(primary, surface, observed, offset_m)
    warnings = prior_warnings(angles, arc_fractions(points, closed=closed), "surface")
    return LiftDraft(points, None, None, None, None, [], warnings, prior_mask=weak)


def lift_epipolar(
    views: Sequence[ParsedView],
    *,
    plane_spec: PlaneSpec | None,
    surface: SurfaceInput | None,
    offset_m: float,
    closed: bool,
) -> LiftDraft:
    """Regime 4b: dense resampling, monotonic 3D ray-miss DP, and damped Gauss-Newton B-spline refinement."""
    require_multiple_views(views)
    pairs = _candidate_baseline_pairs(views)
    best_baseline = pairs[0][1]
    if best_baseline < MIN_TRIANGULATION_DEG:
        primary = max(views, key=lambda view: view.weight)
        if plane_spec is not None:
            points = lift_plane(primary, plane_spec).points
        elif surface is not None:
            count = max(len(primary.points_2d), RESAMPLE_COUNT)
            poly, vertices = catmull_rom_resample_2d(primary.points_2d, count, closed=closed)
            dense_u = np.linspace(0.0, 1.0, count, endpoint=not closed)
            _, order = np.unique(np.concatenate((vertices, dense_u)), return_index=True)
            points = _surface_depth(primary, surface, np.vstack((primary.points_2d, poly))[order], offset_m)
        else:
            raise baseline_error(best_baseline)
        source = "plane" if plane_spec is not None else "surface"
        warning = f"shallow multi-view baseline ({best_baseline:.1f} deg), used {source} depth at u=[0, 1]"
        return LiftDraft(points, None, None, None, None, [], [warning], prior_mask=np.ones(len(points), dtype=bool))

    resampled = [catmull_rom_resample_2d(v.points_2d, RESAMPLE_COUNT, closed=closed) for v in views]
    dense_2d = [poly for poly, _ in resampled]
    vert_u = [vu for _, vu in resampled]
    dense_rays = [rays_from_canonical_2d(v.plane, poly) for v, poly in zip(views, dense_2d, strict=True)]

    init_pts = _best_dp_init(_DPInput(views, dense_2d, dense_rays, vert_u, pairs[0][0], closed), pairs)
    if plane_spec is not None:
        dist = (init_pts - plane_spec.origin[None, :]) @ plane_spec.normal
        init_pts = init_pts - dist[:, None] * plane_spec.normal[None, :]

    refined = _refine_bspline_gn(init_pts, views, dense_2d, plane_spec, closed=closed)
    if surface is not None:
        return _support_shallow_spans(views, refined, surface, offset_m, closed=closed)
    if plane_spec is not None:
        refined -= ((refined - plane_spec.origin) @ plane_spec.normal)[:, None] * plane_spec.normal
        return LiftDraft(refined, None, None, None, None, [], [], prior_mask=np.ones(len(refined), dtype=bool))
    return LiftDraft(refined, None, None, None, None, [], [])
