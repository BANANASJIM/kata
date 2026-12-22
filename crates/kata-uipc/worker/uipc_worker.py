"""Persistent CUDA worker executing kata-physics problems through pyuipc."""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

# Default one-sided shell radius r_shell (physical thickness h = 2 * r_shell = 1 mm) used when
# a shell has zero contact thickness or does not participate in contact.
DEFAULT_SHELL_RADIUS_M = 5e-4
MIN_SHELL_RADIUS_M = 1e-4
VIRTUAL_DENSITY_KG_M3 = 1000.0
DEFAULT_DT_S = 0.02
CONTACT_FREE_DT_S = 0.05
SETTLE_DISP_TOL_M = 1e-5
MIN_SETTLE_FRAMES = 4
MAX_NEWTON_CAP = 256
NEWTON_VEL_TOL_MIN = 1e-6
NEWTON_VEL_TOL_MAX = 1e-4
PCG_TOL_RATE = 1e-4
HARD_PIN_MIN_STRENGTH_RATE = 5e4
HARD_PIN_MIN_STIFFNESS_N_M = 1e6
MAX_STRENGTH_RATE = 1e8
AFFINE_TRANSFORM_STRENGTH = 1e6
RIGID_FIT_TOL_M = 1e-5
STITCH_SEPARATION_M = 1e-5
ANCHOR_POINT_RADIUS_M = 0.05
KINEMATIC_SHELL_MU = 1.0
KINEMATIC_SHELL_KAPPA = 2.0
MIN_RIGID_POINTS = 3
ZERO_EPS = 1e-12
NEAR_ZERO_EPS = 1e-6


@dataclass
class _AffineMotion:
    c0: np.ndarray
    c1: np.ndarray
    axis: np.ndarray
    angle: float
    stretch: np.ndarray | None = None

    def rotation(self, t: float) -> np.ndarray:
        theta = t * self.angle
        if abs(theta) < ZERO_EPS:
            return np.eye(3, dtype=np.float64)
        ax, ay, az = float(self.axis[0]), float(self.axis[1]), float(self.axis[2])
        skew = np.array([[0.0, -az, ay], [az, 0.0, -ax], [-ay, ax, 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + math.sin(theta) * skew + (1.0 - math.cos(theta)) * (skew @ skew)

    def linear(self, t: float) -> np.ndarray:
        rot = self.rotation(t)
        if self.stretch is None:
            return rot
        return rot @ ((1.0 - t) * np.eye(3, dtype=np.float64) + t * self.stretch)

    def transform(self, t: float) -> np.ndarray:
        lin = self.linear(t)
        ct = (1.0 - t) * self.c0 + t * self.c1
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = lin
        mat[:3, 3] = ct - lin @ self.c0
        return mat

    def points(self, start: np.ndarray, t: float) -> np.ndarray:
        lin = self.linear(t)
        ct = (1.0 - t) * self.c0 + t * self.c1
        return (start - self.c0) @ lin.T + ct


@dataclass
class _PinnedTrajectory:
    start: np.ndarray
    target: np.ndarray
    motion: _AffineMotion | None
    is_moving: bool

    def points(self, t: float) -> np.ndarray:
        if not self.is_moving or t <= 0.0:
            return self.start.copy()
        if t >= 1.0:
            return self.target.copy()
        if self.motion is not None:
            return self.motion.points(self.start, t)
        return (1.0 - t) * self.start + t * self.target

    def transform(self, t: float) -> np.ndarray | None:
        if not self.is_moving or t <= 0.0:
            return np.eye(4, dtype=np.float64)
        if self.motion is not None:
            return self.motion.transform(min(t, 1.0))
        return None


@dataclass
class _SpringTerm:
    indices: np.ndarray
    stiffness: np.ndarray
    hard: bool
    aim_fn: Callable[[float], np.ndarray]


@dataclass
class _SoftPinPlan:
    static_fixed: np.ndarray
    terms: list[_SpringTerm]
    constrained_indices: np.ndarray
    strength_ratio: np.ndarray

    @property
    def has_constraints(self) -> bool:
        return len(self.constrained_indices) > 0


@dataclass
class _BodyState:
    slot: Any
    rest_slot: Any
    rest_sc: Any
    fixed_mask: np.ndarray
    nodal_mass: np.ndarray
    static_positions: np.ndarray | None = None
    affine_start: np.ndarray | None = None

    def positions(self) -> np.ndarray:
        if self.static_positions is not None:
            return self.static_positions.copy()
        if self.affine_start is not None:
            from uipc import builtin, view  # noqa: PLC0415

            tr = view(self.slot.geometry().instances().find(builtin.transform)).reshape(4, 4)
            return self.affine_start @ tr[:3, :3].T + tr[:3, 3]
        return self.slot.geometry().positions().view().reshape(-1, 3).copy()


def _read_exact(stream: BinaryIO, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = stream.read(count - len(buf))
        if not chunk:
            if not buf:
                return b""
            msg = f"unexpected EOF after {len(buf)} of {count} bytes"
            raise EOFError(msg)
        buf.extend(chunk)
    return bytes(buf)


def _write_frame(stream: BinaryIO, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack("<I", len(data)))
    stream.write(data)
    stream.flush()


def _ensure_positive_tets(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    fixed = tets.astype(np.int32, copy=True)
    p0 = verts[fixed[:, 0]]
    det = np.linalg.det(np.stack([verts[fixed[:, 1]] - p0, verts[fixed[:, 2]] - p0, verts[fixed[:, 3]] - p0], axis=2))
    flip = det < 0.0
    if np.any(flip):
        fixed[flip, 2], fixed[flip, 3] = fixed[flip, 3].copy(), fixed[flip, 2].copy()
    return fixed


def _rotation_to_axis_angle(rot: np.ndarray) -> tuple[np.ndarray, float]:
    trace = float(np.trace(rot))
    cos_a = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    angle = math.acos(cos_a)
    if angle < ZERO_EPS:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.0
    if math.pi - angle < NEAR_ZERO_EPS:
        diag = np.maximum(0.5 * (np.diag(rot) + 1.0), 0.0)
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        for k in range(3):
            if k != idx and rot[idx, k] < 0.0:
                axis[k] = -axis[k]
        norm = float(np.linalg.norm(axis))
        return (axis / norm if norm > 0.0 else np.array([1.0, 0.0, 0.0])), angle
    axis = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]], dtype=np.float64)
    axis /= 2.0 * math.sin(angle)
    return axis, angle


def _fit_rigid(start: np.ndarray, target: np.ndarray) -> _AffineMotion | None:
    if len(start) < MIN_RIGID_POINTS:
        return None
    c0 = start.mean(axis=0)
    c1 = target.mean(axis=0)
    x = start - c0
    y = target - c1
    if float(np.sum(x * x)) < ZERO_EPS:
        return None
    u, _, vt = np.linalg.svd(x.T @ y)
    rot = vt.T @ u.T
    if float(np.linalg.det(rot)) < 0.0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    err = float(np.linalg.norm((x @ rot.T + c1) - target, axis=1).max())
    if err > RIGID_FIT_TOL_M:
        return None
    axis, angle = _rotation_to_axis_angle(rot)
    return _AffineMotion(c0=c0, c1=c1, axis=axis, angle=angle)


def _fit_affine(start: np.ndarray, target: np.ndarray) -> _AffineMotion | None:
    if len(start) == 0:
        return _AffineMotion(
            c0=np.zeros(3, dtype=np.float64),
            c1=np.zeros(3, dtype=np.float64),
            axis=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            angle=0.0,
        )
    delta = target - start
    if float(np.linalg.norm(delta - delta[0], axis=1).max()) <= RIGID_FIT_TOL_M:
        c0 = start.mean(axis=0)
        return _AffineMotion(
            c0=c0,
            c1=c0 + delta[0],
            axis=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            angle=0.0,
        )
    if len(start) < MIN_RIGID_POINTS + 1:
        return None
    design = np.hstack([start, np.ones((len(start), 1), dtype=np.float64)])
    coeffs, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    if float(np.linalg.norm((design @ coeffs) - target, axis=1).max()) > RIGID_FIT_TOL_M:
        return None
    lin = coeffs[:3, :].T
    # Polar-decompose A = R @ S so SLERP(R) * lerp(I, S) stays strictly orientation-preserving for all t in [0, 1].
    u, sigma, vt = np.linalg.svd(lin)
    rot = u @ vt
    if (
        float(np.linalg.det(lin)) <= NEAR_ZERO_EPS
        or float(sigma[-1]) <= NEAR_ZERO_EPS
        or float(np.linalg.det(rot)) < 0.0
    ):
        return None
    stretch = vt.T @ np.diag(sigma) @ vt
    axis, angle = _rotation_to_axis_angle(rot)
    c0 = start.mean(axis=0)
    c1 = c0 @ lin.T + coeffs[3, :]
    return _AffineMotion(c0=c0, c1=c1, axis=axis, angle=angle, stretch=stretch)


def _build_pinned_trajectory(body: dict[str, Any]) -> _PinnedTrajectory:
    start = np.asarray(body["start"], dtype=np.float64)
    target = np.asarray(body["target"], dtype=np.float64)
    is_moving = len(start) > 0 and float(np.abs(target - start).max()) > ZERO_EPS
    if not is_moving:
        return _PinnedTrajectory(start=start, target=target, motion=None, is_moving=False)
    motion = _fit_rigid(start, target)
    if motion is None:
        motion = _fit_affine(start, target)
    return _PinnedTrajectory(start=start, target=target, motion=motion, is_moving=True)


def _make_point_aim_fn(start: np.ndarray, target: np.ndarray) -> Callable[[float], np.ndarray]:
    if len(start) == 0 or float(np.abs(target - start).max()) <= ZERO_EPS:
        fixed = target.copy()
        return lambda _t: fixed
    rigid = _fit_rigid(start, target)
    if rigid is not None:
        return lambda t: rigid.points(start, t)
    return lambda t: (1.0 - t) * start + t * target


def _is_shell_body(body: dict[str, Any]) -> bool:
    return bool(body["kind"] == "Soft" and not body["tets"])


def _compute_d_hat(bodies: list[dict[str, Any]], pairs: list[list[int]], shell_indices: set[int]) -> float:
    if not pairs:
        return 1e-3
    used = {int(idx) for pair in pairs for idx in pair}
    positives = [float(bodies[i]["thickness_m"]) for i in used if float(bodies[i]["thickness_m"]) > 0.0]
    pair_sums = [
        float(bodies[int(a)]["thickness_m"]) + float(bodies[int(b)]["thickness_m"])
        for a, b in pairs
        if float(bodies[int(a)]["thickness_m"]) + float(bodies[int(b)]["thickness_m"]) > 0.0
    ]
    if not positives or not pair_sums:
        return 1e-3
    min_pos = min(positives)
    min_sum = min(pair_sums)
    if any(i in shell_indices for i in used):
        # Keep d_hat strictly below 2 * min_pos so shells retain a strictly positive radius r_shell,
        # while absorbing most of the barrier distance into d_hat so close starts stay sanity-check valid.
        r_min = min(0.25 * min_pos, MIN_SHELL_RADIUS_M)
        upper = min(min_sum - 2.0 * r_min, 2.0 * (min_pos - r_min))
        return float(min(max(upper, 1e-5), 4e-3))
    has_zero = any(float(bodies[i]["thickness_m"]) <= 0.0 for i in used)
    upper = min_sum if has_zero else min(min_sum, 2.0 * min_pos)
    return float(min(max(upper, 1e-5), 4e-3))


def _select_dt(problem: dict[str, Any]) -> float:
    return DEFAULT_DT_S if problem["pairs"] else CONTACT_FREE_DT_S


def _configure_scene(problem: dict[str, Any], d_hat: float, dt: float) -> dict[str, Any]:
    from uipc import Scene  # noqa: PLC0415

    cfg = Scene.default_config()
    cfg["dt"] = dt
    gx, gy, gz = (float(v) for v in problem["gravity"])
    cfg["gravity"] = [[gx], [gy], [gz]]

    pairs = problem["pairs"]
    contact_params = problem["contact"]
    cfg["contact"]["enable"] = 1 if pairs else 0
    cfg["contact"]["constitution"] = "ipc"
    cfg["contact"]["d_hat"] = d_hat
    cfg["contact"]["eps_velocity"] = max(float(contact_params["friction_stick_slide_threshold"]), 1e-4)

    tol_n = float(problem["tolerance_n"])
    vel_tol = min(max(0.1 * tol_n, NEWTON_VEL_TOL_MIN), NEWTON_VEL_TOL_MAX)
    cfg["linear_system"]["solver"] = "fused_pcg"
    cfg["linear_system"]["fem_preconditioner"] = "mas"
    cfg["linear_system"]["tol_rate"] = min(vel_tol, PCG_TOL_RATE)

    cfg["newton"]["max_iter"] = max(min(int(problem["iterations"]), MAX_NEWTON_CAP), 64)
    cfg["newton"]["velocity_tol"] = vel_tol
    cfg["sanity_check"]["enable"] = 1
    return cfg


def _tet_nodal_mass(body: dict[str, Any], tets: np.ndarray, n_verts: int) -> tuple[float, np.ndarray]:
    vol_density = float(body["volume_density"])
    rho = vol_density if vol_density > 0.0 else VIRTUAL_DENSITY_KG_M3
    nodal_mass = np.zeros(n_verts, dtype=np.float64)
    vols = np.asarray(body["volume"], dtype=np.float64)
    np.add.at(nodal_mass, tets, (rho * vols / 4.0)[:, None])
    return rho, nodal_mass


def _shell_nodal_mass(
    body: dict[str, Any], rest: np.ndarray, tris: np.ndarray, thickness_h: float
) -> tuple[float, np.ndarray]:
    surf_density = float(body["surface_density"])
    rho = (surf_density / thickness_h) if surf_density > 0.0 else VIRTUAL_DENSITY_KG_M3
    nodal_mass = np.zeros(len(rest), dtype=np.float64)
    e1 = rest[tris[:, 1]] - rest[tris[:, 0]]
    e2 = rest[tris[:, 2]] - rest[tris[:, 0]]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    np.add.at(nodal_mass, tris, (rho * thickness_h * areas / 3.0)[:, None])
    return rho, nodal_mass


def _pinned_attachment_aim_fn(
    start_a: np.ndarray,
    traj_b: _PinnedTrajectory,
    targets_b: np.ndarray,
    bary_b: np.ndarray | None,
) -> Callable[[float], np.ndarray]:
    def anchor_at(t: float) -> np.ndarray:
        pts_b = traj_b.points(t)
        if bary_b is None:
            return pts_b[targets_b]
        return np.einsum("ij,ijk->ik", bary_b, pts_b[targets_b])

    offset0 = start_a - anchor_at(0.0)
    if not traj_b.is_moving and float(np.abs(offset0).max()) <= ZERO_EPS:
        fixed = anchor_at(1.0)
        return lambda _t: fixed
    return lambda t: anchor_at(t) + (1.0 - t) * offset0


def _collect_pin_group_terms(
    body: dict[str, Any],
    start: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[_SpringTerm]]:
    n_verts = len(start)
    static_fixed = np.zeros(n_verts, dtype=bool)
    hard_pinned = np.zeros(n_verts, dtype=bool)
    pinned_any = np.zeros(n_verts, dtype=bool)
    terms: list[_SpringTerm] = []

    for group in body.get("pin_groups", []):
        pts = np.asarray(group.get("points", []), dtype=np.int64)
        if len(pts) == 0:
            continue
        pinned_any[pts] = True
        g_start = start[pts]
        raw_targets = group.get("targets", [])
        g_target = np.asarray(raw_targets, dtype=np.float64) if raw_targets else target[pts]
        tol = float(group["tolerance_m"])
        stiff = float(group["stiffness_n_m"])
        if tol <= 0.0:
            terms.append(
                _SpringTerm(
                    indices=pts,
                    stiffness=np.full(len(pts), stiff, dtype=np.float64),
                    hard=False,
                    aim_fn=_make_point_aim_fn(g_start, g_target),
                )
            )
            continue
        hard_pinned[pts] = True
        moved = np.abs(g_target - g_start).max(axis=1) > ZERO_EPS
        static_fixed[pts[~moved]] = True
        if np.any(moved):
            m_pts = pts[moved]
            k_eff = max(stiff, HARD_PIN_MIN_STIFFNESS_N_M)
            terms.append(
                _SpringTerm(
                    indices=m_pts,
                    stiffness=np.full(len(m_pts), k_eff, dtype=np.float64),
                    hard=True,
                    aim_fn=_make_point_aim_fn(g_start[moved], g_target[moved]),
                )
            )
    return static_fixed, hard_pinned, pinned_any, terms


def _compile_soft_pins(
    body: dict[str, Any],
    nodal_mass: np.ndarray,
    dt: float,
    extra_terms: list[_SpringTerm],
) -> _SoftPinPlan:
    start = np.asarray(body["start"], dtype=np.float64)
    target = np.asarray(body["target"], dtype=np.float64)
    n_verts = len(start)
    static_fixed, hard_pinned, pinned_any, terms = _collect_pin_group_terms(body, start, target)

    guide_k = float(body.get("guide_n_m", 0.0))
    if guide_k > 0.0:
        free = np.flatnonzero(~pinned_any)
        if len(free) > 0:
            terms.append(
                _SpringTerm(
                    indices=free,
                    stiffness=np.full(len(free), guide_k, dtype=np.float64),
                    hard=False,
                    aim_fn=_make_point_aim_fn(start[free], target[free]),
                )
            )

    prox_k = float(body.get("proximal_n_m", 0.0))
    if prox_k > 0.0:
        free = np.flatnonzero(~hard_pinned)
        if len(free) > 0:
            fixed_start = start[free].copy()
            terms.append(
                _SpringTerm(
                    indices=free,
                    stiffness=np.full(len(free), prox_k, dtype=np.float64),
                    hard=False,
                    aim_fn=lambda _t, s=fixed_start: s,
                )
            )

    terms.extend(extra_terms)

    k_total = np.zeros(n_verts, dtype=np.float64)
    hard_mask = np.zeros(n_verts, dtype=bool)
    for term in terms:
        np.add.at(k_total, term.indices, term.stiffness)
        if term.hard:
            hard_mask[term.indices] = True
    k_total[static_fixed] = 0.0
    constrained = np.flatnonzero(k_total > 0.0)
    strength_ratio = np.zeros(n_verts, dtype=np.float64)
    if len(constrained) > 0:
        mass = np.maximum(nodal_mass[constrained], ZERO_EPS)
        ratio = k_total[constrained] * (dt * dt) / mass
        ratio = np.where(hard_mask[constrained], np.maximum(ratio, HARD_PIN_MIN_STRENGTH_RATE), ratio)
        strength_ratio[constrained] = np.clip(ratio, NEAR_ZERO_EPS, MAX_STRENGTH_RATE)

    return _SoftPinPlan(
        static_fixed=static_fixed,
        terms=terms,
        constrained_indices=constrained,
        strength_ratio=strength_ratio,
    )


def _evaluate_pin_aim(plan: _SoftPinPlan, n_verts: int, t: float) -> np.ndarray:
    num = np.zeros((n_verts, 3), dtype=np.float64)
    den = np.zeros(n_verts, dtype=np.float64)
    for term in plan.terms:
        aim = term.aim_fn(t)
        np.add.at(num, term.indices, term.stiffness[:, None] * aim)
        np.add.at(den, term.indices, term.stiffness)
    out = np.zeros((n_verts, 3), dtype=np.float64)
    idx = plan.constrained_indices
    out[idx] = num[idx] / den[idx, None]
    return out


def _collect_nodal_loads(body: dict[str, Any], n_verts: int, static_fixed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    loads = np.zeros((n_verts, 3), dtype=np.float64)
    for raw_idx, force in body.get("loads", []):
        loads[int(raw_idx)] += np.asarray(force, dtype=np.float64)
    active = np.any(np.abs(loads) > ZERO_EPS, axis=1) & ~static_fixed
    return loads, np.flatnonzero(active)


def _apply_contact_subset(sc: object, body: dict[str, Any], contact_elem_id: int) -> None:
    contact_tris = body.get("contact_triangles", [])
    if not contact_tris:
        return
    from uipc import builtin, view  # noqa: PLC0415

    keep_tris: set[tuple[int, int, int]] = set()
    keep_edges: set[tuple[int, int]] = set()
    keep_verts: set[int] = set()
    for tri in contact_tris:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        s0, s1, s2 = sorted((a, b, c))
        keep_tris.add((s0, s1, s2))
        keep_edges.add((min(a, b), max(a, b)))
        keep_edges.add((min(b, c), max(b, c)))
        keep_edges.add((min(c, a), max(c, a)))
        keep_verts.update((a, b, c))

    tri_topo = sc.triangles().topo().view().reshape(-1, 3)  # type: ignore[attr-defined]
    edge_topo = sc.edges().topo().view().reshape(-1, 2)  # type: ignore[attr-defined]
    n_verts = int(sc.vertices().size())  # type: ignore[attr-defined]

    tri_surf = sc.triangles().find(builtin.is_surf)  # type: ignore[attr-defined]
    if tri_surf is not None:
        view(tri_surf)[:] = np.fromiter(
            (1 if tuple(sorted((int(u), int(v), int(w)))) in keep_tris else 0 for u, v, w in tri_topo),
            dtype=np.int32,
            count=len(tri_topo),
        )
    edge_surf = sc.edges().find(builtin.is_surf)  # type: ignore[attr-defined]
    if edge_surf is not None:
        view(edge_surf)[:] = np.fromiter(
            (1 if (min(int(u), int(v)), max(int(u), int(v))) in keep_edges else 0 for u, v in edge_topo),
            dtype=np.int32,
            count=len(edge_topo),
        )
    vert_mask = np.zeros(n_verts, dtype=np.int32)
    if keep_verts:
        vert_mask[list(keep_verts)] = 1
    vert_surf = sc.vertices().find(builtin.is_surf)  # type: ignore[attr-defined]
    if vert_surf is not None:
        view(vert_surf)[:] = vert_mask
    # Assign contact_element_id = 0 (default disabled model) on excluded vertices so libuipc's
    # SanityChecker and contact broadphase ignore non-contact regions touching another body.
    v_ce = sc.vertices().find(builtin.contact_element_id)  # type: ignore[attr-defined]
    if v_ce is None:
        v_ce = sc.vertices().create(builtin.contact_element_id, 0)  # type: ignore[attr-defined]
    view(v_ce)[:] = np.where(vert_mask != 0, int(contact_elem_id), 0).astype(np.int32)


class _SceneBuilder:
    def __init__(self, problem: dict[str, Any], dt: float, continuation_steps: int) -> None:
        from uipc import Scene, constitution  # noqa: PLC0415

        self.problem = problem
        self.dt = dt
        self.continuation_steps = continuation_steps
        bodies = problem["bodies"]
        pairs = problem["pairs"]
        self.contact_bodies = {int(idx) for pair in pairs for idx in pair}
        self.paired_with_zero = {int(a) for a, b in pairs if float(bodies[int(b)]["thickness_m"]) <= 0.0} | {
            int(b) for a, b in pairs if float(bodies[int(a)]["thickness_m"]) <= 0.0
        }
        self.pinned_trajs: dict[int, _PinnedTrajectory] = {
            i: _build_pinned_trajectory(b) for i, b in enumerate(bodies) if b["kind"] == "Pinned"
        }
        self.pinned_att_terms, self.stitch_specs = self._partition_attachments(bodies)
        self.soft_links, self.pinned_links = self._partition_links(bodies)
        shell_indices = {
            i
            for i, b in enumerate(bodies)
            if _is_shell_body(b)
            or (
                b["kind"] == "Pinned"
                and i in self.contact_bodies
                and (b["triangles"] or b["contact_triangles"])
                and not self._pinned_uses_affine(i, b)
            )
        }

        self.d_hat = _compute_d_hat(bodies, pairs, shell_indices)
        self.scene = Scene(_configure_scene(problem, self.d_hat, dt))
        self.abshell = constitution.AffineBodyShell()
        self.snh = constitution.StableNeoHookean()
        self.nhs = constitution.NeoHookeanShell()
        self.dsb = constitution.DiscreteShellBending()
        self.empty_fem = constitution.Empty()
        self.feef = constitution.FiniteElementExternalForce()
        self.spc = constitution.SoftPositionConstraint()
        self.stc = constitution.SoftTransformConstraint()
        self.svs = constitution.SoftVertexStitch()
        self.sves = constitution.SoftVertexEdgeStitch()
        self.svts = constitution.SoftVertexTriangleStitch()
        self._register_constitutions(bodies)
        self.contact_elems, self.self_collide = self._register_contacts(problem)

    def _pinned_uses_affine(self, body_idx: int, body: dict[str, Any]) -> bool:
        if not (body["triangles"] or body["contact_triangles"]):
            return False
        traj = self.pinned_trajs[body_idx]
        return (not traj.is_moving) or (traj.transform(1.0) is not None)

    def _partition_links(
        self, bodies: list[dict[str, Any]]
    ) -> tuple[
        dict[tuple[int, int], list[tuple[int, int, float, float]]],
        list[tuple[int, int, int, int, float, float]],
    ]:
        soft_links: dict[tuple[int, int], list[tuple[int, int, float, float]]] = {}
        pinned_links: list[tuple[int, int, int, int, float, float]] = []
        for link in self.problem.get("links", []):
            a, b = int(link["body_a"]), int(link["body_b"])
            na, nb = int(link["node_a"]), int(link["node_b"])
            kappa = float(link["stiffness_n_m"])
            rest_len = float(link["rest_m"])
            kind_a, kind_b = bodies[a]["kind"], bodies[b]["kind"]
            if kind_a == "Pinned" and kind_b == "Pinned":
                continue
            if kind_a == "Soft" and kind_b == "Soft":
                if a > b:
                    a, b, na, nb = b, a, nb, na
                soft_links.setdefault((a, b), []).append((na, nb, kappa, rest_len))
            elif kind_a == "Soft":
                pinned_links.append((a, na, b, nb, kappa, rest_len))
            else:
                pinned_links.append((b, nb, a, na, kappa, rest_len))
        return soft_links, pinned_links

    def _partition_attachments(
        self, bodies: list[dict[str, Any]]
    ) -> tuple[dict[int, list[_SpringTerm]], list[dict[str, Any]]]:
        pinned_terms: dict[int, list[_SpringTerm]] = {}
        stitches: list[dict[str, Any]] = []

        for att in self.problem.get("attachments", []):
            if not att["points_a"]:
                continue
            a, b = int(att["body_a"]), int(att["body_b"])
            kind = str(att["kind"])
            body_a, body_b = bodies[a], bodies[b]
            if body_a["kind"] == "Pinned" and body_b["kind"] == "Pinned":
                continue
            if kind == "PointPoint":
                if body_a["kind"] == "Soft" and body_b["kind"] == "Soft":
                    stitches.append(att)
                else:
                    soft_idx, pin_idx = (a, b) if body_a["kind"] == "Soft" else (b, a)
                    soft_pts = np.asarray(
                        att["points_a"] if body_a["kind"] == "Soft" else att["targets_b"], dtype=np.int64
                    )
                    pin_pts = np.asarray(
                        att["targets_b"] if body_a["kind"] == "Soft" else att["points_a"], dtype=np.int64
                    )
                    start_soft = np.asarray(bodies[soft_idx]["start"], dtype=np.float64)[soft_pts]
                    tol = float(att["tolerance_m"])
                    stiff = (
                        max(float(att["stiffness_n_m"]), HARD_PIN_MIN_STIFFNESS_N_M)
                        if tol > 0.0
                        else float(att["stiffness_n_m"])
                    )
                    pinned_terms.setdefault(soft_idx, []).append(
                        _SpringTerm(
                            indices=soft_pts,
                            stiffness=np.full(len(soft_pts), stiff, dtype=np.float64),
                            hard=tol > 0.0,
                            aim_fn=_pinned_attachment_aim_fn(start_soft, self.pinned_trajs[pin_idx], pin_pts, None),
                        )
                    )
                continue

            if body_a["kind"] == "Soft" and body_b["kind"] == "Pinned":
                arity = 2 if kind == "PointEdge" else 3
                pts_a = np.asarray(att["points_a"], dtype=np.int64)
                tgts_b = np.asarray(att["targets_b"], dtype=np.int64).reshape(len(pts_a), arity)
                bary_b = np.asarray(att["bary_b"], dtype=np.float64).reshape(len(pts_a), arity)
                start_a = np.asarray(body_a["start"], dtype=np.float64)[pts_a]
                tol = float(att["tolerance_m"])
                stiff = (
                    max(float(att["stiffness_n_m"]), HARD_PIN_MIN_STIFFNESS_N_M)
                    if tol > 0.0
                    else float(att["stiffness_n_m"])
                )
                pinned_terms.setdefault(a, []).append(
                    _SpringTerm(
                        indices=pts_a,
                        stiffness=np.full(len(pts_a), stiff, dtype=np.float64),
                        hard=tol > 0.0,
                        aim_fn=_pinned_attachment_aim_fn(start_a, self.pinned_trajs[b], tgts_b, bary_b),
                    )
                )
            else:
                stitches.append(att)

        return pinned_terms, stitches

    def _pinned_modes(self, bodies: list[dict[str, Any]]) -> tuple[bool, bool, bool]:
        has_affine = False
        has_stc = False
        has_kinematic_shell = False
        for i, body in enumerate(bodies):
            has_tris = bool(body["triangles"] or body["contact_triangles"])
            if body["kind"] != "Pinned" or i not in self.contact_bodies or not has_tris:
                continue
            if self._pinned_uses_affine(i, body):
                has_affine = True
                has_stc = has_stc or self.pinned_trajs[i].is_moving
            else:
                has_kinematic_shell = True
        return has_affine, has_stc, has_kinematic_shell

    def _register_constitutions(self, bodies: list[dict[str, Any]]) -> None:
        tab = self.scene.constitution_tabular()
        has_affine, has_stc, has_kinematic_shell = self._pinned_modes(bodies)
        stitch_kinds = {att["kind"] for att in self.stitch_specs}
        has_loads = any(
            b["kind"] == "Soft" and any(any(abs(float(v)) > ZERO_EPS for v in f) for _, f in b.get("loads", []))
            for b in bodies
        )
        has_links = bool(self.soft_links or self.pinned_links)
        for needed, const in (
            (has_affine, self.abshell),
            (has_stc, self.stc),
            (any(b["kind"] == "Soft" and b["tets"] for b in bodies), self.snh),
            (has_kinematic_shell or any(_is_shell_body(b) for b in bodies), self.nhs),
            (any(_is_shell_body(b) and float(b["bending_nm"]) > 0.0 for b in bodies), self.dsb),
            (bool(self.pinned_links), self.empty_fem),
            (has_loads, self.feef),
            (True, self.spc),
            ("PointPoint" in stitch_kinds or has_links, self.svs),
            ("PointEdge" in stitch_kinds, self.sves),
            ("PointTriangle" in stitch_kinds, self.svts),
        ):
            if needed:
                tab.insert(const)

    def _register_contacts(self, problem: dict[str, Any]) -> tuple[list[Any], set[int]]:
        bodies = problem["bodies"]
        pairs = problem["pairs"]
        pair_friction = problem["pair_friction"]
        kappa = float(min(max(float(problem["contact"]["min_stiffness"]), 1e6), 1e9))

        tab = self.scene.contact_tabular()
        tab.default_model(0.0, kappa, enable=False)
        elements = [tab.create(f"body_{i}") for i in range(len(bodies))]
        self_collide: set[int] = set()
        for idx, pair in enumerate(pairs):
            a, b = int(pair[0]), int(pair[1])
            mu_f = float(pair_friction[idx]) if idx < len(pair_friction) else 0.0
            tab.insert(elements[a], elements[b], mu_f, kappa, enable=True)
            if a == b:
                self_collide.add(a)
        return elements, self_collide

    def _contact_radius(self, body_idx: int, body: dict[str, Any]) -> float:
        thickness = float(body["thickness_m"])
        if thickness <= 0.0:
            return 0.0
        deduction = self.d_hat if body_idx in self.paired_with_zero else 0.5 * self.d_hat
        return max(thickness - deduction, 0.0)

    def _apply_contact(
        self,
        sc: object,
        body_idx: int,
        body: dict[str, Any],
        *,
        allow_self: bool,
        set_thickness: bool,
    ) -> None:
        from uipc import builtin, view  # noqa: PLC0415

        self.contact_elems[body_idx].apply_to(sc)
        _apply_contact_subset(sc, body, int(self.contact_elems[body_idx].id()))
        sc_attr = sc.meta().find(builtin.self_collision)  # type: ignore[attr-defined]
        if sc_attr is not None:
            view(sc_attr)[:] = 1 if (allow_self and body_idx in self.self_collide) else 0
        if set_thickness:
            th_attr = sc.vertices().find("thickness")  # type: ignore[attr-defined]
            if th_attr is not None:
                view(th_attr)[:] = self._contact_radius(body_idx, body)

    def _apply_nodal_loads(self, sc: object, loads: np.ndarray, loaded_idx: np.ndarray) -> None:
        from uipc import view  # noqa: PLC0415

        if len(loaded_idx) == 0:
            return
        self.feef.apply_to(sc, np.zeros((3, 1), dtype=np.float64), enable=False)
        view(sc.vertices().find("external_force/is_constrained"))[loaded_idx] = 1  # type: ignore[attr-defined]
        init_scale = 1.0 if self.continuation_steps <= 1 else 0.0
        view(sc.vertices().find("external_force"))[loaded_idx] = (  # type: ignore[attr-defined]
            init_scale * loads[loaded_idx]
        ).reshape(-1, 3, 1)

    def _attach_soft_animator(
        self,
        obj: object,
        plan: _SoftPinPlan,
        n_verts: int,
        loads: np.ndarray,
        loaded_idx: np.ndarray,
    ) -> None:
        from uipc import builtin, view  # noqa: PLC0415

        steps = self.continuation_steps
        has_pins = plan.has_constraints
        has_loads = len(loaded_idx) > 0
        constrained = plan.constrained_indices

        def animate(info: object) -> None:
            t = min(float(info.frame()) / float(steps), 1.0)  # type: ignore[attr-defined]
            geo = info.geo_slots()[0].geometry()  # type: ignore[attr-defined]
            if has_pins:
                ic = view(geo.vertices().find(builtin.is_constrained))
                ic[:] = 0
                ic[constrained] = 1
                aim = _evaluate_pin_aim(plan, n_verts, t)
                view(geo.vertices().find(builtin.aim_position))[constrained] = aim[constrained].reshape(-1, 3, 1)
            if has_loads:
                f_ic = view(geo.vertices().find("external_force/is_constrained"))
                f_ic[:] = 0
                f_ic[loaded_idx] = 1
                view(geo.vertices().find("external_force"))[loaded_idx] = (t * loads[loaded_idx]).reshape(-1, 3, 1)

        self.scene.animator().insert(obj, animate)

    def build_body(self, body_idx: int, body: dict[str, Any]) -> _BodyState:
        if body["kind"] == "Pinned":
            return self._build_pinned(body_idx, body)
        if body["tets"]:
            return self._build_tet(body_idx, body)
        return self._build_shell(body_idx, body)

    def _build_pinned(self, body_idx: int, body: dict[str, Any]) -> _BodyState:
        traj = self.pinned_trajs[body_idx]
        n_verts = len(traj.start)
        raw_tris = body["triangles"] or body["contact_triangles"]
        if body_idx not in self.contact_bodies or not raw_tris:
            return _BodyState(
                slot=None,
                rest_slot=None,
                rest_sc=None,
                fixed_mask=np.ones(n_verts, dtype=bool),
                nodal_mass=np.zeros(n_verts),
                static_positions=traj.target,
            )
        tris = np.asarray(raw_tris, dtype=np.int32)
        if self._pinned_uses_affine(body_idx, body):
            return self._build_pinned_affine(body_idx, body, traj, tris)
        return self._build_pinned_kinematic(body_idx, body, traj, tris)

    def _build_pinned_affine(
        self, body_idx: int, body: dict[str, Any], traj: _PinnedTrajectory, tris: np.ndarray
    ) -> _BodyState:
        from uipc import builtin, geometry, view  # noqa: PLC0415

        n_verts = len(traj.start)
        sc = geometry.trimesh(traj.start, tris)
        sc_rest = geometry.trimesh(traj.start, tris)
        for s in (sc, sc_rest):
            geometry.label_surface(s)
            self.abshell.apply_to(s, 1e8, 1000.0, DEFAULT_SHELL_RADIUS_M)
            if traj.is_moving:
                self.stc.apply_to(s, np.array([AFFINE_TRANSFORM_STRENGTH, AFFINE_TRANSFORM_STRENGTH]))
            else:
                view(s.instances().find(builtin.is_fixed))[:] = 1
            self._apply_contact(s, body_idx, body, allow_self=False, set_thickness=True)
        obj = self.scene.objects().create(f"pinned_{body_idx}")
        slot, rest_slot = obj.geometries().create(sc, sc_rest)
        if traj.is_moving:
            steps = self.continuation_steps

            def animate_affine(info: object, tr: _PinnedTrajectory = traj) -> None:
                t = min(float(info.frame()) / float(steps), 1.0)  # type: ignore[attr-defined]
                mat = tr.transform(t)
                if mat is None:
                    return
                geo = info.geo_slots()[0].geometry()  # type: ignore[attr-defined]
                view(geo.instances().find(builtin.is_constrained))[:] = 1
                view(geo.instances().find(builtin.aim_transform))[:] = mat.reshape(1, 4, 4)

            self.scene.animator().insert(obj, animate_affine)
        return _BodyState(
            slot=slot,
            rest_slot=rest_slot,
            rest_sc=sc_rest,
            fixed_mask=np.ones(n_verts, dtype=bool),
            nodal_mass=np.zeros(n_verts),
            affine_start=traj.start,
        )

    def _build_pinned_kinematic(
        self, body_idx: int, body: dict[str, Any], traj: _PinnedTrajectory, tris: np.ndarray
    ) -> _BodyState:
        from uipc import builtin, constitution, geometry, view  # noqa: PLC0415

        n_verts = len(traj.start)
        r_shell = max(self._contact_radius(body_idx, body), 1e-5)
        thickness_h = 2.0 * r_shell
        mod2d = constitution.ElasticModuli2D.lame(
            (KINEMATIC_SHELL_KAPPA - KINEMATIC_SHELL_MU) / thickness_h, KINEMATIC_SHELL_MU / thickness_h
        )
        _, nodal_mass = _shell_nodal_mass(body, traj.start, tris, thickness_h)
        mass = np.maximum(nodal_mass, ZERO_EPS)
        strength_ratio = np.clip(
            np.maximum(HARD_PIN_MIN_STIFFNESS_N_M * (self.dt * self.dt) / mass, HARD_PIN_MIN_STRENGTH_RATE),
            NEAR_ZERO_EPS,
            MAX_STRENGTH_RATE,
        )
        sc = geometry.trimesh(traj.start, tris)
        sc_rest = geometry.trimesh(traj.start, tris)
        for s in (sc, sc_rest):
            geometry.label_surface(s)
            self.nhs.apply_to(s, mod2d, VIRTUAL_DENSITY_KG_M3, r_shell)
            self.spc.apply_to(s, 100.0)
            view(s.vertices().find("strength_ratio"))[:] = strength_ratio
            self._apply_contact(s, body_idx, body, allow_self=False, set_thickness=False)
        obj = self.scene.objects().create(f"pinned_kin_{body_idx}")
        slot, rest_slot = obj.geometries().create(sc, sc_rest)
        steps = self.continuation_steps

        def animate_kin(info: object, tr: _PinnedTrajectory = traj) -> None:
            t = min(float(info.frame()) / float(steps), 1.0)  # type: ignore[attr-defined]
            geo = info.geo_slots()[0].geometry()  # type: ignore[attr-defined]
            view(geo.vertices().find(builtin.is_constrained))[:] = 1
            view(geo.vertices().find(builtin.aim_position))[:] = tr.points(t).reshape(-1, 3, 1)

        self.scene.animator().insert(obj, animate_kin)
        return _BodyState(
            slot=slot,
            rest_slot=rest_slot,
            rest_sc=sc_rest,
            fixed_mask=np.ones(n_verts, dtype=bool),
            nodal_mass=np.zeros(n_verts),
        )

    def _build_tet(self, body_idx: int, body: dict[str, Any]) -> _BodyState:
        from uipc import builtin, constitution, geometry, view  # noqa: PLC0415

        rest = np.asarray(body["rest"], dtype=np.float64)
        start = np.asarray(body["start"], dtype=np.float64)
        tets = _ensure_positive_tets(rest, np.asarray(body["tets"], dtype=np.int32))
        sc_start = geometry.tetmesh(start, tets)
        sc_rest = geometry.tetmesh(rest, tets)

        rho, nodal_mass = _tet_nodal_mass(body, tets, len(rest))
        plan = _compile_soft_pins(body, nodal_mass, self.dt, self.pinned_att_terms.get(body_idx, []))
        loads, loaded_idx = _collect_nodal_loads(body, len(rest), plan.static_fixed)
        cell_moduli = body.get("cell_moduli", [])
        mod_arr = np.asarray(cell_moduli, dtype=np.float64) if cell_moduli else None
        mu0, kappa0 = (
            (float(mod_arr[0, 0]), float(mod_arr[0, 1]))
            if mod_arr is not None
            else (float(body["solid_moduli"][0]), float(body["solid_moduli"][1]))
        )
        mod3d = constitution.ElasticModuli.lame(kappa0 - (2.0 / 3.0) * mu0, mu0)
        static_pinned = np.flatnonzero(plan.static_fixed)

        for sc in (sc_start, sc_rest):
            geometry.label_surface(sc)
            geometry.label_triangle_orient(sc)
            self.snh.apply_to(sc, mod3d, rho)
            if mod_arr is not None:
                # StableNeoHookean stores lambda_snh = lambda + mu = kappa + mu / 3.
                view(sc.tetrahedra().find("mu"))[:] = mod_arr[:, 0]
                view(sc.tetrahedra().find("lambda"))[:] = mod_arr[:, 1] + mod_arr[:, 0] / 3.0
            if plan.has_constraints:
                self.spc.apply_to(sc, 100.0)
                view(sc.vertices().find("strength_ratio"))[:] = plan.strength_ratio
            self._apply_nodal_loads(sc, loads, loaded_idx)
            self._apply_contact(sc, body_idx, body, allow_self=True, set_thickness=True)
            if len(static_pinned) > 0:
                view(sc.vertices().find(builtin.is_fixed))[static_pinned] = 1

        obj = self.scene.objects().create(f"solid_{body_idx}")
        slot, rest_slot = obj.geometries().create(sc_start, sc_rest)
        if plan.has_constraints or (len(loaded_idx) > 0 and self.continuation_steps > 1):
            self._attach_soft_animator(obj, plan, len(rest), loads, loaded_idx)
        return _BodyState(
            slot=slot,
            rest_slot=rest_slot,
            rest_sc=sc_rest,
            fixed_mask=plan.static_fixed,
            nodal_mass=nodal_mass,
        )

    def _build_shell(self, body_idx: int, body: dict[str, Any]) -> _BodyState:
        from uipc import builtin, constitution, geometry, view  # noqa: PLC0415

        rest = np.asarray(body["rest"], dtype=np.float64)
        start = np.asarray(body["start"], dtype=np.float64)
        tris = np.asarray(body["triangles"], dtype=np.int32)
        sc_start = geometry.trimesh(start, tris)
        sc_rest = geometry.trimesh(rest, tris)

        # NeoHookeanShell takes one-sided radius r_shell (physical thickness h = 2 * r_shell) and
        # reads vertices["thickness"] at solve time for membrane energy; never overwrite it after apply_to.
        if body_idx in self.contact_bodies and float(body["thickness_m"]) > 0.0:
            r_shell = max(self._contact_radius(body_idx, body), 1e-5)
        else:
            r_shell = DEFAULT_SHELL_RADIUS_M
        thickness_h = 2.0 * r_shell

        rho, nodal_mass = _shell_nodal_mass(body, rest, tris, thickness_h)
        plan = _compile_soft_pins(body, nodal_mass, self.dt, self.pinned_att_terms.get(body_idx, []))
        loads, loaded_idx = _collect_nodal_loads(body, len(rest), plan.static_fixed)
        mu_2d, kappa_2d = float(body["membrane_moduli"][0]), float(body["membrane_moduli"][1])
        mod2d = constitution.ElasticModuli2D.lame((kappa_2d - mu_2d) / thickness_h, mu_2d / thickness_h)
        bending = float(body["bending_nm"])
        static_pinned = np.flatnonzero(plan.static_fixed)

        for sc in (sc_start, sc_rest):
            geometry.label_surface(sc)
            self.nhs.apply_to(sc, mod2d, rho, r_shell)
            if bending > 0.0:
                self.dsb.apply_to(sc, bending)
            if plan.has_constraints:
                self.spc.apply_to(sc, 100.0)
                view(sc.vertices().find("strength_ratio"))[:] = plan.strength_ratio
            self._apply_nodal_loads(sc, loads, loaded_idx)
            self._apply_contact(sc, body_idx, body, allow_self=True, set_thickness=False)
            if len(static_pinned) > 0:
                view(sc.vertices().find(builtin.is_fixed))[static_pinned] = 1

        obj = self.scene.objects().create(f"shell_{body_idx}")
        slot, rest_slot = obj.geometries().create(sc_start, sc_rest)
        if plan.has_constraints or (len(loaded_idx) > 0 and self.continuation_steps > 1):
            self._attach_soft_animator(obj, plan, len(rest), loads, loaded_idx)
        return _BodyState(
            slot=slot,
            rest_slot=rest_slot,
            rest_sc=sc_rest,
            fixed_mask=plan.static_fixed,
            nodal_mass=nodal_mass,
        )

    def build_stitches(self, states: list[_BodyState]) -> None:
        edge_maps: dict[int, dict[tuple[int, int], int]] = {}
        tri_maps: dict[int, dict[tuple[int, int, int], int]] = {}

        for idx, att in enumerate(self.stitch_specs):
            a, b = int(att["body_a"]), int(att["body_b"])
            st_a, st_b = states[a], states[b]
            kind = str(att["kind"])
            pts_a = np.asarray(att["points_a"], dtype=np.int32)
            if kind == "PointPoint":
                tgts_b = np.asarray(att["targets_b"], dtype=np.int32)
                pairs = np.stack([pts_a, tgts_b], axis=1)
                stiff = float(att["stiffness_n_m"])
                if float(att["tolerance_m"]) > 0.0:
                    stiff = max(stiff, HARD_PIN_MIN_STIFFNESS_N_M)
                geo = self.svs.create_geometry((st_a.slot, st_b.slot), pairs, stiff, 0.0)
                self.scene.objects().create(f"stitch_pp_{idx}").geometries().create(geo)
            elif kind == "PointEdge":
                if b not in edge_maps:
                    edges = st_b.rest_sc.edges().topo().view().reshape(-1, 2)
                    edge_maps[b] = {(min(int(u), int(v)), max(int(u), int(v))): i for i, (u, v) in enumerate(edges)}
                emap = edge_maps[b]
                tgts_b = np.asarray(att["targets_b"], dtype=np.int32).reshape(-1, 2)
                e_ids = np.array([emap[(min(int(u), int(v)), max(int(u), int(v)))] for u, v in tgts_b], dtype=np.int32)
                pairs = np.stack([pts_a, e_ids], axis=1)
                geo = self.sves.create_geometry(
                    (st_a.slot, st_b.slot),
                    (st_a.rest_slot, st_b.rest_slot),
                    pairs,
                    min_separate_distance=STITCH_SEPARATION_M,
                )
                self.scene.objects().create(f"stitch_pe_{idx}").geometries().create(geo)
            else:
                if b not in tri_maps:
                    tris = st_b.rest_sc.triangles().topo().view().reshape(-1, 3)
                    tri_maps[b] = {tuple(sorted((int(u), int(v), int(w)))): i for i, (u, v, w) in enumerate(tris)}
                tmap = tri_maps[b]
                tgts_b = np.asarray(att["targets_b"], dtype=np.int32).reshape(-1, 3)
                t_ids = np.array([tmap[tuple(sorted((int(u), int(v), int(w))))] for u, v, w in tgts_b], dtype=np.int32)
                pairs = np.stack([pts_a, t_ids], axis=1)
                geo = self.svts.create_geometry(
                    (st_a.slot, st_b.slot),
                    (st_a.rest_slot, st_b.rest_slot),
                    pairs,
                    min_separate_distance=STITCH_SEPARATION_M,
                )
                self.scene.objects().create(f"stitch_pt_{idx}").geometries().create(geo)

    def _create_link_stitch(
        self,
        name: str,
        slot_a: object,
        slot_b: object,
        entries: list[tuple[int, int, float, float]],
    ) -> None:
        from uipc import view  # noqa: PLC0415

        pairs = np.array([(na, nb) for na, nb, _, _ in entries], dtype=np.int32)
        kappas = np.array([k for _, _, k, _ in entries], dtype=np.float64)
        rests = np.array([r for _, _, _, r in entries], dtype=np.float64)
        geo = self.svs.create_geometry((slot_a, slot_b), pairs, 1.0, 0.0)
        view(geo.instances().find("kappa"))[:] = kappas
        view(geo.instances().find("rest_length"))[:] = rests
        self.scene.objects().create(name).geometries().create(geo)

    def _attach_anchor_animator(
        self,
        obj: object,
        moving_idx: np.ndarray,
        moving_keys: list[tuple[int, int]],
    ) -> None:
        from uipc import builtin, view  # noqa: PLC0415

        steps = self.continuation_steps
        trajs = self.pinned_trajs

        def animate_anchors(info: object) -> None:
            t = min(float(info.frame()) / float(steps), 1.0)  # type: ignore[attr-defined]
            geo = info.geo_slots()[0].geometry()  # type: ignore[attr-defined]
            ic = view(geo.vertices().find(builtin.is_constrained))
            ic[:] = 0
            ic[moving_idx] = 1
            pts_cache: dict[int, np.ndarray] = {}
            aims = np.empty((len(moving_keys), 3), dtype=np.float64)
            for j, (pin_idx, pin_node) in enumerate(moving_keys):
                if pin_idx not in pts_cache:
                    pts_cache[pin_idx] = trajs[pin_idx].points(t)
                aims[j] = pts_cache[pin_idx][pin_node]
            view(geo.vertices().find(builtin.aim_position))[moving_idx] = aims.reshape(-1, 3, 1)

        self.scene.animator().insert(obj, animate_anchors)

    def _build_pinned_link_anchors(self) -> tuple[object, dict[tuple[int, int], int]]:
        from uipc import builtin, geometry, view  # noqa: PLC0415

        anchor_map: dict[tuple[int, int], int] = {}
        anchor_keys: list[tuple[int, int]] = []
        for _, _, pin_idx, pin_node, _, _ in self.pinned_links:
            key = (pin_idx, pin_node)
            if key not in anchor_map:
                anchor_map[key] = len(anchor_keys)
                anchor_keys.append(key)

        start_pts = np.array(
            [self.pinned_trajs[pin_idx].start[pin_node] for pin_idx, pin_node in anchor_keys],
            dtype=np.float64,
        )
        moving_mask = np.array(
            [
                self.pinned_trajs[pin_idx].is_moving
                and float(
                    np.abs(
                        self.pinned_trajs[pin_idx].target[pin_node] - self.pinned_trajs[pin_idx].start[pin_node]
                    ).max()
                )
                > ZERO_EPS
                for pin_idx, pin_node in anchor_keys
            ],
            dtype=bool,
        )
        static_idx = np.flatnonzero(~moving_mask)
        moving_idx = np.flatnonzero(moving_mask)

        pc = geometry.pointcloud(start_pts)
        pc_rest = geometry.pointcloud(start_pts)
        for s in (pc, pc_rest):
            self.empty_fem.apply_to(s, VIRTUAL_DENSITY_KG_M3, ANCHOR_POINT_RADIUS_M)
            sc_attr = s.meta().find(builtin.self_collision)
            if sc_attr is not None:
                view(sc_attr)[:] = 0
            if len(moving_idx) > 0:
                self.spc.apply_to(s, MAX_STRENGTH_RATE)
            if len(static_idx) > 0:
                view(s.vertices().find(builtin.is_fixed))[static_idx] = 1

        obj = self.scene.objects().create("pinned_link_anchors")
        anchor_slot, _ = obj.geometries().create(pc, pc_rest)
        if len(moving_idx) > 0:
            moving_keys = [anchor_keys[int(i)] for i in moving_idx]
            self._attach_anchor_animator(obj, moving_idx, moving_keys)
        return anchor_slot, anchor_map

    def build_links(self, states: list[_BodyState]) -> None:
        for idx, ((a, b), entries) in enumerate(self.soft_links.items()):
            self._create_link_stitch(f"cross_links_ss_{idx}", states[a].slot, states[b].slot, entries)
        if not self.pinned_links:
            return
        anchor_slot, anchor_map = self._build_pinned_link_anchors()
        by_soft: dict[int, list[tuple[int, int, float, float]]] = {}
        for soft_idx, soft_node, pin_idx, pin_node, kappa, rest_len in self.pinned_links:
            by_soft.setdefault(soft_idx, []).append((soft_node, anchor_map[(pin_idx, pin_node)], kappa, rest_len))
        for idx, (soft_idx, entries) in enumerate(by_soft.items()):
            self._create_link_stitch(f"cross_links_sp_{idx}", states[soft_idx].slot, anchor_slot, entries)


def _step_metrics(
    states: list[_BodyState],
    curr: list[np.ndarray],
    prev: list[np.ndarray],
    v_prev: list[np.ndarray],
    dt: float,
) -> tuple[float, float, float, list[np.ndarray]]:
    inv_dt = 1.0 / dt
    v_curr = [(c - p) * inv_dt for c, p in zip(curr, prev, strict=True)]
    max_disp = max(
        (float(np.linalg.norm(c - p, axis=1).max()) for c, p in zip(curr, prev, strict=True) if len(c) > 0),
        default=0.0,
    )
    worst = 0.0
    kinetic_energy = 0.0
    for st, vc, vp in zip(states, v_curr, v_prev, strict=True):
        free = ~st.fixed_mask
        if not np.any(free):
            continue
        mass = st.nodal_mass[free]
        if not np.any(mass > 0.0):
            continue
        # Exact BDF1 static equilibrium residual: -grad Phi(x_k) = M * (v_k - v_start_{k-1}) / dt.
        accel = (vc[free] - vp[free]) * inv_dt
        peak = float(np.linalg.norm(mass[:, None] * accel, axis=1).max())
        worst = max(worst, peak)
        kinetic_energy += 0.5 * float(np.sum(mass * np.sum(vc[free] ** 2, axis=1)))
    return max_disp, worst, kinetic_energy, v_curr


def _make_velocity_quencher(world: object) -> Callable[[], None] | None:
    from uipc import builtin, view  # noqa: PLC0415
    from uipc.core import FiniteElementStateAccessorFeature  # noqa: PLC0415

    fe_acc = world.features().find(FiniteElementStateAccessorFeature)  # type: ignore[attr-defined]
    if fe_acc is None or int(fe_acc.vertex_count()) <= 0:
        return None
    state_geo = fe_acc.create_geometry()
    vel_slot = state_geo.vertices().create(builtin.velocity, np.zeros((3, 1), dtype=np.float64))

    def quench() -> None:
        view(vel_slot)[:] = 0.0
        fe_acc.copy_from(state_geo)

    return quench


@dataclass(frozen=True)
class _SettleConfig:
    dt: float
    continuation_steps: int
    max_frames: int
    min_check_frame: int
    tol_n: float


def _run_settle_loop(
    world: object,
    states: list[_BodyState],
    cfg: _SettleConfig,
) -> tuple[bool, int, float, list[np.ndarray]]:
    quench_fem = _make_velocity_quencher(world)
    prev = [st.positions() for st in states]
    v_prev = [np.zeros_like(p) for p in prev]
    prev_ke = 0.0
    frames_run = 0
    converged = False
    residual_n = 0.0

    for frame in range(1, cfg.max_frames + 1):
        world.advance()  # type: ignore[attr-defined]
        world.retrieve()  # type: ignore[attr-defined]
        frames_run = frame
        curr = [st.positions() for st in states]
        if any(not np.all(np.isfinite(arr)) for arr in curr):
            msg = "uipc produced non-finite vertex positions"
            raise RuntimeError(msg)
        max_disp, residual_n, ke, v_curr = _step_metrics(states, curr, prev, v_prev, cfg.dt)
        prev = curr
        if frame >= cfg.min_check_frame and max_disp < SETTLE_DISP_TOL_M and residual_n <= cfg.tol_n:
            converged = True
            break

        # Kinetic damping (Cundall dynamic relaxation) after continuation completes:
        # quench FEM velocities once continuation finishes and at every kinetic-energy peak
        # so low-frequency modes settle rapidly without impeding monotonic fall or contact approach.
        quench_now = quench_fem is not None and (
            (cfg.continuation_steps > 1 and frame == cfg.continuation_steps)
            or (frame > cfg.continuation_steps and prev_ke > 0.0 and ke < prev_ke)
        )
        if quench_now and quench_fem is not None:
            quench_fem()
            v_prev = [np.zeros_like(v) for v in v_curr]
            prev_ke = 0.0
        else:
            v_prev = v_curr
            prev_ke = ke if frame >= cfg.continuation_steps else 0.0

    return converged, frames_run, residual_n, prev


def solve_problem(problem: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    from uipc import Engine, Logger, World  # noqa: PLC0415

    Logger.set_level(Logger.Level.Warn)
    t0 = time.perf_counter()

    dt = _select_dt(problem)
    continuation_steps = max(int(config.get("continuation_steps", 1)), 1)
    builder = _SceneBuilder(problem, dt, continuation_steps)
    states = [builder.build_body(i, body) for i, body in enumerate(problem["bodies"])]
    builder.build_stitches(states)
    builder.build_links(states)

    settle_budget = max(int(problem["iterations"]), 1)
    settle_cfg = _SettleConfig(
        dt=dt,
        continuation_steps=continuation_steps,
        max_frames=continuation_steps + settle_budget,
        min_check_frame=continuation_steps + min(MIN_SETTLE_FRAMES, settle_budget),
        tol_n=float(problem["tolerance_n"]),
    )

    with tempfile.TemporaryDirectory(prefix="kata-uipc-") as ws:
        world = World(Engine("cuda", ws))
        world.init(builder.scene)
        if not world.is_valid():
            details = [f"{m.name()}: {m.message()}" for m in world.sanity_checker().errors().values()]
            suffix = "; ".join(details) if details else "unknown sanity check failure"
            msg = f"uipc World failed SanityCheck: {suffix}"
            raise RuntimeError(msg)

        converged, frames_run, residual_n, positions = _run_settle_loop(world, states, settle_cfg)

    elapsed = time.perf_counter() - t0
    if not math.isfinite(residual_n):
        msg = f"uipc residual is non-finite: {residual_n}"
        raise RuntimeError(msg)
    return {
        "converged": converged,
        "newton_steps": frames_run,
        "retries": 0,
        "residual_n": residual_n,
        "seconds": elapsed,
        "positions": [arr.tolist() for arr in positions],
    }


def main() -> None:
    # Reserve the original stdout pipe for framed JSON replies and route C/CUDA stdout logs to stderr.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "wb", buffering=0)
    proto_in = sys.stdin.buffer

    while True:
        header = _read_exact(proto_in, 4)
        if not header:
            break
        (length,) = struct.unpack("<I", header)
        raw = _read_exact(proto_in, length)
        try:
            req = json.loads(raw.decode("utf-8"))
            reply = solve_problem(req["problem"], req.get("config", {}))
            _write_frame(proto_out, {"ok": True, "reply": reply})
        except Exception as exc:  # noqa: BLE001
            _write_frame(proto_out, {"ok": False, "error": str(exc)})


if __name__ == "__main__":
    main()
