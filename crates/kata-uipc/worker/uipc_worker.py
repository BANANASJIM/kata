"""Persistent CUDA worker executing kata-physics problems through pyuipc."""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import tempfile
import time
import zlib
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
HARD_PIN_MIN_STIFFNESS_N_M = 1e6
RIGID_FIT_TOL_M = 1e-5
ANCHOR_POINT_RADIUS_M = 0.05
MIN_RIGID_POINTS = 2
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
    aim: np.ndarray


@dataclass
class _SoftPinPlan:
    static_fixed: np.ndarray
    targets: np.ndarray
    constrained_indices: np.ndarray
    strength_ratio: np.ndarray

    @property
    def has_constraints(self) -> bool:
        return len(self.constrained_indices) > 0


@dataclass
class _BodyState:
    slot: Any
    fixed_mask: np.ndarray
    nodal_mass: np.ndarray
    static_positions: np.ndarray | None = None

    def positions(self) -> np.ndarray:
        if self.static_positions is not None:
            return self.static_positions.copy()
        return self.slot.geometry().positions().view().reshape(-1, 3).copy()

    def add_force(self, nodes: np.ndarray, force: np.ndarray) -> None:
        from uipc import view  # noqa: PLC0415

        if not self.fixed_mask.all():
            forces = view(self.slot.geometry().vertices().find("external_force")).reshape(-1, 3)
            np.add.at(forces, nodes, force)


@dataclass
class _BarycentricStitch:
    """Compliant augmented Lagrangian for g = x - sum(w_i y_i)."""

    a: int
    b: int
    points: np.ndarray
    targets: np.ndarray
    weights: np.ndarray
    stiffness: float
    implicit: float

    def _anchor(self, y: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ijk->ik", self.weights, y)

    def initialize(self, states: list[_BodyState]) -> None:
        y = states[self.b].positions()[self.targets]
        self.arms = y - self._anchor(y)[:, None]
        self.reaction = np.zeros((len(self.points), 3))
        # Native positive stitches also pull each support vertex towards
        # its centroid. Cancel that force without negative pair Hessians,
        # which CUDA projects independently before assembling the system.
        states[self.b].add_force(self.targets, self.implicit * self.weights[..., None] * self.arms)

    def update(self, states: list[_BodyState], positions: list[np.ndarray], residuals: dict[int, np.ndarray]) -> None:
        y = positions[self.b][self.targets]
        anchor = self._anchor(y)
        gap = positions[self.a][self.points] - anchor
        arms = y - anchor[:, None]
        lag = self.implicit * (arms - self.arms)
        # The solved force is p*g + reaction. At the fixed point it must
        # equal k*g. Accumulate the missing nodal forces before updating loads.
        error = (self.stiffness - self.implicit) * gap - self.reaction
        support_error = self.weights[..., None] * (error[:, None] + lag)
        np.add.at(residuals[self.a], self.points, -error)
        np.add.at(residuals[self.b], self.targets, support_error)
        delta = (self.implicit / self.stiffness) * error
        self.reaction += delta
        self.arms = arms
        states[self.a].add_force(self.points, -delta)
        states[self.b].add_force(self.targets, self.weights[..., None] * (delta[:, None] + lag))


FRAME_LIMIT = 512 * 1024 * 1024
VERSION = 1
U32 = struct.Struct("<I")
FRAME_HEADER = struct.Struct("<II")


def _read_exact(stream: BinaryIO, count: int) -> bytearray:
    buf = bytearray(count)
    remaining = memoryview(buf)
    while remaining:
        n = stream.readinto(remaining)
        if not n:
            msg = f"unexpected EOF after {count - len(remaining)} of {count} bytes"
            raise EOFError(msg)
        remaining = remaining[n:]
    return buf


def _read_frame(stream: BinaryIO) -> dict[str, Any] | None:
    first = stream.read(1)
    if not first:
        return None
    size = U32.unpack(first + _read_exact(stream, U32.size - 1))[0]
    if not FRAME_HEADER.size < size <= FRAME_LIMIT:
        msg = f"invalid frame length {size}"
        raise ValueError(msg)
    header_size, check = FRAME_HEADER.unpack(_read_exact(stream, FRAME_HEADER.size))
    if not 0 < header_size <= size - FRAME_HEADER.size:
        msg = f"invalid header length {header_size}"
        raise ValueError(msg)
    encoded = _read_exact(stream, header_size)
    data = _read_exact(stream, size - header_size - FRAME_HEADER.size)
    if zlib.adler32(data, zlib.adler32(encoded)) != check:
        msg = "corrupt uipc request checksum"
        raise ValueError(msg)
    request = json.loads(encoded.decode("utf-8"))
    if type(request["version"]) is not int or request["version"] != VERSION:
        msg = "unsupported uipc frame version"
        raise ValueError(msg)
    _unpack_arrays(request["problem"], data)
    return request


def _unpack_arrays(problem: dict[str, Any], data: bytearray) -> None:
    offset = 0

    def unpack(obj: dict[str, Any], name: str, dtype: str, width: int = 1) -> None:
        nonlocal offset
        desc = obj[name]
        count = desc["count"]
        if (
            type(count) is not int
            or count < 0
            or count % width
            or type(desc["offset"]) is not int
            or desc != {"offset": offset, "count": count, "dtype": dtype}
        ):
            msg = f"invalid array descriptor for {name}"
            raise ValueError(msg)
        values = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
        if dtype == "<f8" and not np.isfinite(values).all():
            msg = f"non-finite {name}"
            raise ValueError(msg)
        offset += values.nbytes
        obj[name] = values if width == 1 else values.reshape(-1, width)

    for body in problem["bodies"]:
        for group in body["pin_groups"]:
            unpack(group, "points", "<u4")
            unpack(group, "targets", "<f8", 3)
        unpack(body, "rest", "<f8", 3)
        unpack(body, "start", "<f8", 3)
        unpack(body, "target", "<f8", 3)
        unpack(body, "triangles", "<u4", 3)
        unpack(body, "contact_triangles", "<u4", 3)
        unpack(body, "tets", "<u4", 4)
        unpack(body, "volume", "<f8")
        unpack(body, "cell_moduli", "<f8", 2)
        unpack(body, "bending_scale", "<f8")
        unpack(body, "segments", "<u4", 2)
        unpack(body, "segment_params", "<f8", 2)
        unpack(body, "load_nodes", "<u4")
        unpack(body, "forces", "<f8", 3)
    for att in problem["attachments"]:
        unpack(att, "points_a", "<u4")
        unpack(att, "targets_b", "<u4")
        unpack(att, "bary_b", "<f8")
    unpack(problem, "links", "<u4", 4)
    unpack(problem, "link_params", "<f8", 2)
    unpack(problem, "pairs", "<u4", 2)
    unpack(problem, "pair_friction", "<f8")
    if offset != len(data):
        msg = "unexpected trailing uipc payload"
        raise ValueError(msg)


def _write_frame(stream: BinaryIO, reply: dict[str, Any] | None = None, *, error: str | None = None) -> None:
    header: dict[str, Any] = {"version": VERSION}
    buffers = []
    offset = 0
    if reply is None:
        header["error"] = error
    else:
        descriptors = []
        for points in reply["positions"]:
            array = np.ascontiguousarray(points, dtype="<f8")
            descriptors.append({"offset": offset, "count": array.size, "dtype": array.dtype.str})
            buffers.append(memoryview(array.reshape(-1)).cast("B"))
            offset += array.nbytes
        header["reply"] = {**reply, "positions": descriptors}
    encoded = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
    size = FRAME_HEADER.size + len(encoded) + offset
    if size > FRAME_LIMIT:
        msg = "uipc response exceeds frame limit"
        raise ValueError(msg)
    check = zlib.adler32(encoded)
    for buf in buffers:
        check = zlib.adler32(buf, check)
    stream.write(U32.pack(size) + FRAME_HEADER.pack(len(encoded), check) + encoded)
    stream.writelines(buffers)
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
    # Horn's symmetric eigenproblem. Project identity into the top eigenspace
    # to pick the shortest turn when two pins leave rotation about their axis free.
    cov = x.T @ y
    trace = np.trace(cov)
    skew = cov - cov.T
    horn = np.empty((4, 4))
    horn[0, 0] = trace
    horn[0, 1:] = horn[1:, 0] = (skew[1, 2], skew[2, 0], skew[0, 1])
    horn[1:, 1:] = cov + cov.T - trace * np.eye(3)
    vals, vecs = np.linalg.eigh(horn)
    basis = vecs[:, vals >= vals[-1] - ZERO_EPS * abs(vals[-1])]
    q = basis @ basis[0]
    norm = np.linalg.norm(q)
    q = q / norm if norm > ZERO_EPS else basis[:, -1]
    sine = np.linalg.norm(q[1:])
    axis = q[1:] / sine if sine > ZERO_EPS else np.zeros(3)
    angle = 2.0 * math.atan2(sine, max(float(q[0]), 0.0))
    motion = _AffineMotion(c0, c1, axis, angle)
    if np.linalg.norm(motion.points(start, 1.0) - target, axis=1).max() > RIGID_FIT_TOL_M:
        return None
    return motion


def _fit_affine(start: np.ndarray, target: np.ndarray) -> _AffineMotion | None:
    delta = target - start
    if float(np.linalg.norm(delta - delta[0], axis=1).max()) <= RIGID_FIT_TOL_M:
        c0 = start.mean(axis=0)
        return _AffineMotion(
            c0=c0,
            c1=c0 + delta[0],
            axis=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            angle=0.0,
        )
    if len(start) < start.shape[1] + 1:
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


def _interpolate(start: np.ndarray, target: np.ndarray, t: float) -> np.ndarray:
    if not len(start) or np.abs(target - start).max() <= ZERO_EPS:
        return target
    rigid = _fit_rigid(start, target)
    if rigid is not None:
        return rigid.points(start, t)
    return (1.0 - t) * start + t * target


def _is_shell_body(body: dict[str, Any]) -> bool:
    return bool(body["kind"] == "Soft" and not len(body["tets"]))


def _needs_overlay(body: dict[str, Any]) -> bool:
    return bool(len(body["tets"]) and (body["membrane_moduli"][0] or body["bending_nm"] or body["surface_density"]))


def _compute_d_hat(bodies: list[dict[str, Any]], pairs: list[list[int]], shell_indices: set[int]) -> float:
    if not len(pairs):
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
    return DEFAULT_DT_S if len(problem["pairs"]) else CONTACT_FREE_DT_S


def _configure_scene(problem: dict[str, Any], d_hat: float, dt: float) -> dict[str, Any]:
    from uipc import Scene  # noqa: PLC0415

    cfg = Scene.default_config()
    cfg["dt"] = dt
    gx, gy, gz = (float(v) for v in problem["gravity"])
    cfg["gravity"] = [[gx], [gy], [gz]]

    pairs = problem["pairs"]
    contact_params = problem["contact"]
    cfg["contact"]["enable"] = int(len(pairs) > 0)
    cfg["contact"]["constitution"] = "ipc"
    cfg["contact"]["d_hat"] = d_hat
    cfg["contact"]["eps_velocity"] = max(float(contact_params["friction_stick_slide_threshold"]), 1e-4)

    tol_n = float(problem["tolerance_n"])
    vel_tol = min(max(0.1 * tol_n, NEWTON_VEL_TOL_MIN), NEWTON_VEL_TOL_MAX)
    cfg["linear_system"]["solver"] = "fused_pcg"
    # MAS can translate fixed FEM nodes under inter-primitive forces in 1.0.1.
    cfg["linear_system"]["fem_preconditioner"] = "diag"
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


def _collect_pin_group_terms(
    body: dict[str, Any],
    start: np.ndarray,
    target: np.ndarray,
    pin_scale: float,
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
        g_target = np.asarray(raw_targets, dtype=np.float64) if len(raw_targets) else target[pts]
        tol = float(group["tolerance_m"])
        stiff = float(group["stiffness_n_m"])
        if tol <= 0.0:
            terms.append(
                _SpringTerm(
                    indices=pts,
                    stiffness=np.full(len(pts), stiff, dtype=np.float64),
                    aim=g_target,
                )
            )
            continue
        hard_pinned[pts] = True
        moved = np.abs(g_target - g_start).max(axis=1) > ZERO_EPS
        static_fixed[pts[~moved]] = True
        if np.any(moved):
            m_pts = pts[moved]
            k_eff = stiff * pin_scale
            terms.append(
                _SpringTerm(
                    indices=m_pts,
                    stiffness=np.full(len(m_pts), k_eff, dtype=np.float64),
                    aim=g_target[moved],
                )
            )
    return static_fixed, hard_pinned, pinned_any, terms


def _compile_soft_pins(
    body: dict[str, Any],
    nodal_mass: np.ndarray,
    dt: float,
    extra_terms: list[_SpringTerm],
    pin_scale: float,
) -> _SoftPinPlan:
    start = np.asarray(body["start"], dtype=np.float64)
    target = np.asarray(body["target"], dtype=np.float64)
    n_verts = len(start)
    static_fixed, hard_pinned, pinned_any, terms = _collect_pin_group_terms(body, start, target, pin_scale)

    guide_k = float(body.get("guide_n_m", 0.0))
    if guide_k > 0.0:
        free = np.flatnonzero(~pinned_any)
        if len(free) > 0:
            terms.append(
                _SpringTerm(
                    indices=free,
                    stiffness=np.full(len(free), guide_k, dtype=np.float64),
                    aim=target[free],
                )
            )

    prox_k = float(body.get("proximal_n_m", 0.0))
    if prox_k > 0.0:
        free = np.flatnonzero(~hard_pinned)
        if len(free) > 0:
            terms.append(
                _SpringTerm(
                    indices=free,
                    stiffness=np.full(len(free), prox_k, dtype=np.float64),
                    aim=start[free],
                )
            )

    terms.extend(extra_terms)

    k_total = np.zeros(n_verts, dtype=np.float64)
    aim = np.zeros_like(start)
    for term in terms:
        np.add.at(k_total, term.indices, term.stiffness)
        np.add.at(aim, term.indices, term.stiffness[:, None] * term.aim)
    constrained = np.flatnonzero((k_total > 0.0) & ~static_fixed)
    mass = nodal_mass[constrained]
    if np.any(mass <= 0):
        msg = "position constraints require positive FEM integration mass"
        raise ValueError(msg)
    # SoftPositionConstraint uses mass * strength_ratio in the incremental
    # potential. Preserve the entire spring coefficient, including retries.
    strength_ratio = np.zeros(n_verts, dtype=np.float64)
    strength_ratio[constrained] = k_total[constrained] * dt**2 / mass
    targets = aim[constrained] / k_total[constrained, None]
    if (
        not np.isfinite(strength_ratio).all()
        or not np.isfinite(targets).all()
        or np.any(strength_ratio[constrained] <= 0)
    ):
        msg = "unrepresentable position constraint"
        raise ValueError(msg)
    return _SoftPinPlan(static_fixed, targets, constrained, strength_ratio)


def _collect_nodal_loads(
    body: dict[str, Any], static_fixed: np.ndarray, *, reactions: bool
) -> tuple[np.ndarray, np.ndarray]:
    loads = np.zeros((len(static_fixed), 3), dtype=np.float64)
    np.add.at(loads, body["load_nodes"], body["forces"])
    active = ~static_fixed if reactions else np.any(np.abs(loads) > ZERO_EPS, axis=1) & ~static_fixed
    return loads, np.flatnonzero(active)


def _apply_contact_subset(sc: object, body: dict[str, Any], contact_elem_id: int) -> None:
    contact_tris = body.get("contact_triangles", [])
    if not len(contact_tris):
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
    def __init__(self, problem: dict[str, Any], dt: float, penalty: float, pin_scale: float) -> None:
        from uipc import Scene, constitution  # noqa: PLC0415

        self.problem = problem
        self.dt = dt
        self.penalty = penalty
        self.pin_scale = pin_scale
        bodies = problem["bodies"]
        pairs = problem["pairs"]
        self.contact_bodies = {int(idx) for pair in pairs for idx in pair}
        self.paired_with_zero = {int(a) for a, b in pairs if float(bodies[int(b)]["thickness_m"]) <= 0.0} | {
            int(b) for a, b in pairs if float(bodies[int(a)]["thickness_m"]) <= 0.0
        }
        # A moving contact surface has FEM degrees of freedom. Only a body
        # without a scene slot can be replaced by its prescribed targets.
        self.static_targets = {
            i: b["target"] for i, b in enumerate(bodies) if b["kind"] == "Pinned" and i not in self.contact_bodies
        }
        self.pinned_att_terms, self.stitch_specs = self._partition_attachments()
        self.barycentric: list[_BarycentricStitch] = []
        self.reaction_bodies = {
            att[key] for att in self.stitch_specs if len(att["bary_b"]) for key in ("body_a", "body_b")
        }
        self.live_links, self.pinned_links = self._partition_links()
        shell_indices = {i for i, b in enumerate(bodies) if not len(b["tets"])}
        self.d_hat = _compute_d_hat(bodies, pairs, shell_indices)
        self.scene = Scene(_configure_scene(problem, self.d_hat, dt))
        self.snh = constitution.StableNeoHookean()
        self.nhs = constitution.NeoHookeanShell()
        self.dsb = constitution.DiscreteShellBending()
        self.empty_fem = constitution.Empty()
        self.feef = constitution.FiniteElementExternalForce()
        self.spc = constitution.SoftPositionConstraint()
        self.svs = constitution.SoftVertexStitch()
        self.layers: list[tuple[int, _BodyState]] = []
        self._register_constitutions(bodies)
        self.contact_elems, self.self_collide = self._register_contacts(problem)

    def _partition_links(
        self,
    ) -> tuple[
        dict[tuple[int, int], list[tuple[int, int, float, float]]],
        list[tuple[int, int, int, int, float, float]],
    ]:
        live_links: dict[tuple[int, int], list[tuple[int, int, float, float]]] = {}
        pinned_links: list[tuple[int, int, int, int, float, float]] = []
        for nodes, params in zip(self.problem["links"], self.problem["link_params"], strict=True):
            a, na, b, nb = map(int, nodes)
            kappa, rest_len = map(float, params)
            if a in self.static_targets and b in self.static_targets:
                continue
            if a not in self.static_targets and b not in self.static_targets:
                if a > b:
                    a, b, na, nb = b, a, nb, na
                live_links.setdefault((a, b), []).append((na, nb, kappa, rest_len))
            elif a not in self.static_targets:
                pinned_links.append((a, na, b, nb, kappa, rest_len))
            else:
                pinned_links.append((b, nb, a, na, kappa, rest_len))
        return live_links, pinned_links

    def _partition_attachments(
        self,
    ) -> tuple[dict[int, list[_SpringTerm]], list[dict[str, Any]]]:
        pinned_terms: dict[int, list[_SpringTerm]] = {}
        stitches: list[dict[str, Any]] = []

        for att in self.problem.get("attachments", []):
            if not len(att["points_a"]):
                continue
            a, b = int(att["body_a"]), int(att["body_b"])
            if a in self.static_targets and b in self.static_targets:
                continue
            pts, targets = att["points_a"], att["targets_b"]
            if att["kind"] == "PointPoint" and a in self.static_targets:
                a, b, pts, targets = b, a, targets, pts
            if b not in self.static_targets:
                stitches.append(att)
                continue
            aim = self.static_targets[b][targets]
            if len(att["bary_b"]):
                weights = att["bary_b"].reshape(len(pts), -1)
                aim = np.einsum("ij,ijk->ik", weights, aim.reshape(len(pts), -1, 3))
            hard = att["tolerance_m"] > 0
            stiff = att["stiffness_n_m"]
            if hard:
                stiff = max(stiff, self.penalty)
            pinned_terms.setdefault(a, []).append(_SpringTerm(pts, np.full(len(pts), stiff), aim))

        return pinned_terms, stitches

    def _register_constitutions(self, bodies: list[dict[str, Any]]) -> None:
        tab = self.scene.constitution_tabular()
        has_segments = any(len(b["segments"]) for b in bodies)
        has_overlay = any(_needs_overlay(b) for b in bodies)
        has_loads = any(b["kind"] == "Soft" and len(b["forces"]) for b in bodies)
        has_links = bool(self.live_links or self.pinned_links)
        anchors = self.pinned_links or any(a["body_a"] in self.static_targets for a in self.stitch_specs)
        for needed, const in (
            (any(b["kind"] == "Soft" and len(b["tets"]) for b in bodies), self.snh),
            (any(b["membrane_moduli"][0] > 0 for b in bodies), self.nhs),
            (any(float(b["bending_nm"]) > 0.0 for b in bodies), self.dsb),
            (
                anchors
                or any(bodies[i]["kind"] == "Pinned" for i in self.contact_bodies)
                or any(_is_shell_body(b) and not b["membrane_moduli"][0] for b in bodies)
                or has_overlay,
                self.empty_fem,
            ),
            (has_loads or self.reaction_bodies, self.feef),
            (True, self.spc),
            (self.stitch_specs or has_links or has_segments or has_overlay, self.svs),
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

    def _apply_boundary_conditions(
        self, sc: object, plan: _SoftPinPlan, loads: np.ndarray, loaded_idx: np.ndarray
    ) -> None:
        from uipc import builtin, view  # noqa: PLC0415

        vertices = sc.vertices()  # type: ignore[attr-defined]
        if plan.has_constraints:
            self.spc.apply_to(sc, 100.0)
            view(vertices.find("strength_ratio"))[:] = plan.strength_ratio
        view(vertices.find(builtin.is_fixed))[plan.static_fixed] = 1
        if len(loaded_idx) == 0:
            return
        self.feef.apply_to(sc, np.zeros((3, 1), dtype=np.float64), enable=False)
        view(vertices.find("external_force/is_constrained"))[loaded_idx] = 1
        view(vertices.find("external_force"))[loaded_idx] = loads[loaded_idx].reshape(-1, 3, 1)

    def _attach_soft_animator(self, obj: object, plan: _SoftPinPlan) -> None:
        from uipc import builtin, view  # noqa: PLC0415

        constrained = plan.constrained_indices
        aim = plan.targets.reshape(-1, 3, 1)

        def animate(info: object) -> None:
            geo = info.geo_slots()[0].geometry()  # type: ignore[attr-defined]
            view(geo.vertices().find(builtin.is_constrained))[constrained] = 1
            view(geo.vertices().find(builtin.aim_position))[constrained] = aim

        self.scene.animator().insert(obj, animate)

    def build_body(self, body_idx: int, body: dict[str, Any]) -> _BodyState:
        if body["kind"] == "Pinned":
            return self._build_pinned(body_idx, body)
        if not len(body["tets"]):
            return self._build_shell(body_idx, body)
        solid = self._build_tet(body_idx, body)
        if _needs_overlay(body):
            # One base FEM constitution per complex. Tie a contact-free membrane
            # to the solid surface with native zero-length harmonic stitches.
            layer = self._build_shell(body_idx, self._surface_layer(body), overlay=True)
            self.layers.append((body_idx, layer))
            ids = np.arange(body["surface_points"], dtype=np.int32)
            geo = self.svs.create_geometry((solid.slot, layer.slot), np.column_stack((ids, ids)), self.penalty)
            self.scene.objects().create(f"surface_ties_{body_idx}").geometries().create(geo)
        return solid

    def _build_pinned(self, body_idx: int, body: dict[str, Any]) -> _BodyState:
        n_verts = len(body["start"])
        raw_tris = body["triangles"] if len(body["triangles"]) else body["contact_triangles"]
        if body_idx in self.static_targets:
            return _BodyState(
                slot=None,
                fixed_mask=np.ones(n_verts, dtype=bool),
                nodal_mass=np.zeros(n_verts),
                static_positions=body["target"],
            )
        # In 1.0.1 the affine CUDA reporter omits vertex thickness although
        # startup checks include it. FEM uses the same radii for both.
        return self._build_shell(body_idx, {**body, "triangles": raw_tris})

    def _set_mass(self, sc: object, mass: np.ndarray, density: float, isolated: np.ndarray | None = None) -> None:
        from uipc import builtin, view  # noqa: PLC0415

        vertices = sc.vertices()  # type: ignore[attr-defined]
        view(vertices.create("mass", 0.0))[:] = mass
        # The numerical inertia used by BDF1 must never create weight.
        if density == 0:
            vertices.create(builtin.gravity, np.zeros((3, 1)))
        elif isolated is not None and isolated.any():
            gravity = np.array(self.problem["gravity"], dtype=float).reshape(3, 1)
            view(vertices.create(builtin.gravity, gravity))[isolated] = 0.0

    def _build_tet(self, body_idx: int, body: dict[str, Any]) -> _BodyState:
        from uipc import constitution, geometry, view  # noqa: PLC0415

        rest = np.asarray(body["rest"], dtype=np.float64)
        start = np.asarray(body["start"], dtype=np.float64)
        tets = _ensure_positive_tets(rest, np.asarray(body["tets"], dtype=np.int32))
        sc_start = geometry.tetmesh(start, tets)
        sc_rest = geometry.tetmesh(rest, tets)

        rho, nodal_mass = _tet_nodal_mass(body, tets, len(rest))
        plan = _compile_soft_pins(body, nodal_mass, self.dt, self.pinned_att_terms.get(body_idx, []), self.pin_scale)
        loads, loaded_idx = _collect_nodal_loads(body, plan.static_fixed, reactions=body_idx in self.reaction_bodies)
        cell_moduli = body.get("cell_moduli", [])
        mod_arr = np.asarray(cell_moduli, dtype=np.float64) if len(cell_moduli) else None
        mu0, kappa0 = (
            (float(mod_arr[0, 0]), float(mod_arr[0, 1]))
            if mod_arr is not None
            else (float(body["solid_moduli"][0]), float(body["solid_moduli"][1]))
        )
        mod3d = constitution.ElasticModuli.lame(kappa0 - (2.0 / 3.0) * mu0, mu0)

        for sc in (sc_start, sc_rest):
            geometry.label_surface(sc)
            geometry.label_triangle_orient(sc)
            self.snh.apply_to(sc, mod3d, rho)
            self._set_mass(sc, nodal_mass, body["volume_density"])
            if mod_arr is not None:
                # StableNeoHookean stores lambda_snh = lambda + mu = kappa + mu / 3.
                view(sc.tetrahedra().find("mu"))[:] = mod_arr[:, 0]
                view(sc.tetrahedra().find("lambda"))[:] = mod_arr[:, 1] + mod_arr[:, 0] / 3.0
            self._apply_boundary_conditions(sc, plan, loads, loaded_idx)
            self._apply_contact(sc, body_idx, body, allow_self=True, set_thickness=True)

        obj = self.scene.objects().create(f"solid_{body_idx}")
        slot, _ = obj.geometries().create(sc_start, sc_rest)
        if plan.has_constraints:
            self._attach_soft_animator(obj, plan)
        return _BodyState(
            slot=slot,
            fixed_mask=plan.static_fixed,
            nodal_mass=nodal_mass,
        )

    @staticmethod
    def _surface_layer(body: dict[str, Any]) -> dict[str, Any]:
        n = body["surface_points"]
        return {
            **body,
            "pin_groups": [],
            "guide_n_m": 0.0,
            "proximal_n_m": 0.0,
            **{key: body[key][:n] for key in ("rest", "start", "target")},
            "load_nodes": body["load_nodes"][:0],
            "forces": body["forces"][:0],
        }

    def _build_shell(self, body_idx: int, body: dict[str, Any], *, overlay: bool = False) -> _BodyState:
        from uipc import constitution, geometry  # noqa: PLC0415

        rest, start = body["rest"], body["start"]
        tris = body["triangles"].astype(np.int32)
        if len(tris):
            sc_start = geometry.trimesh(start, tris)
            sc_rest = geometry.trimesh(rest, tris)
        else:
            edges = body["segments"].astype(np.int32)
            sc_start = geometry.linemesh(start, edges)
            sc_rest = geometry.linemesh(rest, edges)

        # NeoHookeanShell takes one-sided radius r_shell (physical thickness h = 2 * r_shell) and
        # reads vertices["thickness"] at solve time for membrane energy; never overwrite it after apply_to.
        if body_idx in self.contact_bodies and float(body["thickness_m"]) > 0.0:
            r_shell = max(self._contact_radius(body_idx, body), 1e-5)
        else:
            r_shell = DEFAULT_SHELL_RADIUS_M
        thickness_h = 2.0 * r_shell

        rho, nodal_mass = _shell_nodal_mass(body, rest, tris, thickness_h)
        # Cord nodes without area need inertia for relaxation only.
        isolated = nodal_mass == 0
        nodal_mass[isolated] = VIRTUAL_DENSITY_KG_M3 * thickness_h**3
        terms = [] if overlay else self.pinned_att_terms.get(body_idx, [])
        plan = _compile_soft_pins(body, nodal_mass, self.dt, terms, self.pin_scale)
        loads, loaded_idx = _collect_nodal_loads(
            body, plan.static_fixed, reactions=not overlay and body_idx in self.reaction_bodies
        )
        mu_2d, kappa_2d = float(body["membrane_moduli"][0]), float(body["membrane_moduli"][1])
        mod2d = constitution.ElasticModuli2D.lame((kappa_2d - mu_2d) / thickness_h, mu_2d / thickness_h)
        bending = float(body["bending_nm"])

        for sc in (sc_start, sc_rest):
            geometry.label_surface(sc)
            if mu_2d:
                self.nhs.apply_to(sc, mod2d, rho, r_shell)
            else:
                self.empty_fem.apply_to(sc, rho, r_shell)
            self._set_mass(sc, nodal_mass, body["surface_density"], isolated)
            if bending > 0:
                self._apply_bending(sc, bending, body["bending_scale"])
            self._apply_boundary_conditions(sc, plan, loads, loaded_idx)
            if not overlay and len(tris):
                self._apply_contact(
                    sc, body_idx, body, allow_self=body["kind"] == "Soft", set_thickness=body["kind"] == "Pinned"
                )

        obj = self.scene.objects().create(f"shell_{body_idx}")
        slot, _ = obj.geometries().create(sc_start, sc_rest)
        if plan.has_constraints:
            self._attach_soft_animator(obj, plan)
        return _BodyState(
            slot=slot,
            fixed_mask=plan.static_fixed,
            nodal_mass=nodal_mass,
        )

    def _apply_bending(self, sc: object, bending: float, scale: np.ndarray) -> None:
        from uipc import view  # noqa: PLC0415

        self.dsb.apply_to(sc, bending)
        if len(scale):
            edges = sc.edges()  # type: ignore[attr-defined]
            ends = edges.topo().view().reshape(-1, 2)
            view(edges.find("bending_stiffness"))[:] = bending * (0.5 * scale[ends]).sum(axis=1)

    def _support_stiffness(self, state: _BodyState, idx: int, targets: np.ndarray) -> float:
        support = self.problem["bodies"][idx]
        # A prescribed collider is restrained by its pins, not membrane elasticity.
        if support["kind"] == "Pinned":
            return self.pin_scale * min(group["stiffness_n_m"] for group in support["pin_groups"])
        inertia = float(state.nodal_mass[targets].max()) / self.dt**2
        return max(inertia, support["membrane_moduli"][0], support["guide_n_m"])

    def build_stitches(self, states: list[_BodyState]) -> None:
        for idx, body in enumerate(self.problem["bodies"]):
            if len(body["segments"]):
                # HookeanSpring infers rest length from the embedding. Distance
                # stitches use the supplied rest length and k in N/m exactly.
                params = body["segment_params"]
                slot = states[idx].slot
                self._springs(f"segments_{idx}", (slot, slot), body["segments"], params[:, 0], params[:, 1])

        for idx, att in enumerate(self.stitch_specs):
            a, b = att["body_a"], att["body_b"]
            pts = att["points_a"]
            k = att["stiffness_n_m"]
            if att["tolerance_m"] > 0:
                k = max(k, self.penalty)
            targets = att["targets_b"].reshape(len(pts), -1)
            weights = att["bary_b"].reshape(targets.shape) if len(att["bary_b"]) else np.ones_like(targets, dtype=float)
            if targets.shape[1] > 1:
                implicit = min(k, self._support_stiffness(states[b], b, targets))
                stitch = _BarycentricStitch(a, b, pts, targets, weights, k, implicit)
                stitch.initialize(states)
                self.barycentric.append(stitch)
                k = implicit
            pairs = np.column_stack((np.repeat(pts, targets.shape[1]), targets.ravel()))
            if a in self.static_targets:
                self.pinned_links.extend(
                    (b, int(y), a, int(x), float(stiff), 0.0)
                    for (x, y), stiff in zip(pairs, k * weights.ravel(), strict=True)
                )
            else:
                self._springs(f"attach_{idx}", (states[a].slot, states[b].slot), pairs, k * weights.ravel())

    def _springs(
        self,
        name: str,
        slots: tuple[Any, Any],
        pairs: np.ndarray,
        stiffness: np.ndarray,
        rest: np.ndarray | None = None,
    ) -> None:
        from uipc import view  # noqa: PLC0415

        geo = self.svs.create_geometry(slots, pairs.astype(np.int32), 1.0)
        view(geo.instances().find("kappa"))[:] = stiffness
        if rest is not None:
            view(geo.instances().find("rest_length"))[:] = rest
        self.scene.objects().create(name).geometries().create(geo)

    def _create_link_stitch(
        self,
        name: str,
        slot_a: object,
        slot_b: object,
        entries: list[tuple[int, int, float, float]],
    ) -> None:
        pairs = np.array([(na, nb) for na, nb, _, _ in entries], dtype=np.int32)
        params = np.array([(k, r) for _, _, k, r in entries])
        self._springs(name, (slot_a, slot_b), pairs, params[:, 0], params[:, 1])

    def _build_pinned_link_anchors(self) -> tuple[object, dict[tuple[int, int], int]]:
        from uipc import builtin, geometry, view  # noqa: PLC0415

        anchor_map: dict[tuple[int, int], int] = {}
        anchor_keys: list[tuple[int, int]] = []
        for _, _, pin_idx, pin_node, _, _ in self.pinned_links:
            key = (pin_idx, pin_node)
            if key not in anchor_map:
                anchor_map[key] = len(anchor_keys)
                anchor_keys.append(key)

        # Only the current equilibrium target matters for contact-free anchors.
        pts = np.array([self.static_targets[i][v] for i, v in anchor_keys])
        pc = geometry.pointcloud(pts)
        self.empty_fem.apply_to(pc, VIRTUAL_DENSITY_KG_M3, ANCHOR_POINT_RADIUS_M)
        view(pc.vertices().find(builtin.is_fixed))[:] = 1
        view(pc.meta().find(builtin.self_collision))[:] = 0
        obj = self.scene.objects().create("pinned_link_anchors")
        anchor_slot, _ = obj.geometries().create(pc, pc)
        return anchor_slot, anchor_map

    def build_links(self, states: list[_BodyState]) -> None:
        for idx, ((a, b), entries) in enumerate(self.live_links.items()):
            self._create_link_stitch(f"cross_links_ss_{idx}", states[a].slot, states[b].slot, entries)
        if not self.pinned_links:
            return
        anchor_slot, anchor_map = self._build_pinned_link_anchors()
        by_soft: dict[int, list[tuple[int, int, float, float]]] = {}
        for soft_idx, soft_node, pin_idx, pin_node, kappa, rest_len in self.pinned_links:
            by_soft.setdefault(soft_idx, []).append((soft_node, anchor_map[(pin_idx, pin_node)], kappa, rest_len))
        for idx, (soft_idx, entries) in enumerate(by_soft.items()):
            self._create_link_stitch(f"cross_links_sp_{idx}", states[soft_idx].slot, anchor_slot, entries)


def _update_stitches(states: list[_BodyState], curr: list[np.ndarray], stitches: list[_BarycentricStitch]) -> float:
    affected = {i for stitch in stitches for i in (stitch.a, stitch.b)}
    residuals = {i: np.zeros_like(curr[i]) for i in affected}
    for stitch in stitches:
        stitch.update(states, curr, residuals)
    return max(
        (float(np.linalg.norm(f[~states[i].fixed_mask], axis=1).max(initial=0.0)) for i, f in residuals.items()),
        default=0.0,
    )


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
    max_frames: int
    min_check_frame: int
    tol_n: float


def _run_settle_loop(
    world: object,
    states: list[_BodyState],
    cfg: _SettleConfig,
    stitches: list[_BarycentricStitch],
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
        if not world.is_valid():  # type: ignore[attr-defined]
            msg = "CUDA world invalid after advance"
            raise RuntimeError(msg)
        frames_run = frame
        curr = [st.positions() for st in states]
        if any(not np.all(np.isfinite(arr)) for arr in curr):
            msg = "uipc produced non-finite vertex positions"
            raise RuntimeError(msg)
        max_disp, residual_n, ke, v_curr = _step_metrics(states, curr, prev, v_prev, cfg.dt)
        # Bound the peak residual by the sum of the BDF1 and attachment force peaks.
        if stitches:
            residual_n += _update_stitches(states, curr, stitches)
        prev = curr
        if frame >= cfg.min_check_frame and max_disp < SETTLE_DISP_TOL_M and residual_n <= cfg.tol_n:
            converged = True
            break

        # Quench at kinetic energy peaks during dynamic relaxation.
        if quench_fem is not None and 0.0 < ke < prev_ke:
            quench_fem()
            v_prev = [np.zeros_like(v) for v in v_curr]
            prev_ke = 0.0
        else:
            v_prev = v_curr
            prev_ke = ke

    return converged, frames_run, residual_n, prev


def _constraint_ratio(problem: dict[str, Any], positions: list[np.ndarray]) -> float:
    worst = 0.0
    for body, solved in zip(problem["bodies"], positions, strict=True):
        for group in body["pin_groups"]:
            pts, tol = group["points"], group["tolerance_m"]
            if len(pts) and tol > 0:
                target = group["targets"] if len(group["targets"]) else body["target"][pts]
                gap = np.linalg.norm(solved[pts] - target, axis=1)
                worst = max(worst, float(gap.max()) / tol)
    for att in problem["attachments"]:
        pts, tol = att["points_a"], att["tolerance_m"]
        if not len(pts) or not tol:
            continue
        anchor = positions[att["body_b"]][att["targets_b"]]
        if len(att["bary_b"]):
            weights = att["bary_b"].reshape(len(pts), -1)
            anchor = np.einsum("ij,ijk->ik", weights, anchor.reshape(len(pts), -1, 3))
        gap = np.linalg.norm(positions[att["body_a"]][pts] - anchor, axis=1)
        worst = max(worst, float(gap.max()) / tol)
    return worst


def _attempt(problem: dict[str, Any], config: dict[str, Any], pin_scale: float) -> tuple[dict[str, Any], float]:
    from uipc import Engine, Logger, World  # noqa: PLC0415

    Logger.set_level(Logger.Level.Warn)
    dt = _select_dt(problem)
    penalty = pin_scale * max(config["pin_stiffness_n_m"], HARD_PIN_MIN_STIFFNESS_N_M)
    builder = _SceneBuilder(problem, dt, penalty, pin_scale)
    states = [builder.build_body(i, body) for i, body in enumerate(problem["bodies"])]
    builder.build_stitches(states)
    builder.build_links(states)

    settle_budget = max(int(problem["iterations"]), 1)
    settle_cfg = _SettleConfig(
        dt=dt,
        max_frames=1 + settle_budget,
        min_check_frame=1 + min(MIN_SETTLE_FRAMES, settle_budget),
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

        all_states = [*states, *(layer for _, layer in builder.layers)]
        converged, frames_run, residual_n, positions = _run_settle_loop(
            world, all_states, settle_cfg, builder.barycentric
        )
        ratio = _constraint_ratio(problem, positions[: len(states)])
        for (idx, _), layer in zip(builder.layers, positions[len(states) :], strict=True):
            gap = np.linalg.norm(positions[idx][: len(layer)] - layer, axis=1)
            ratio = max(ratio, float(gap.max()) / config["pin_tolerance_m"])

    if not math.isfinite(residual_n):
        msg = f"uipc residual is non-finite: {residual_n}"
        raise RuntimeError(msg)
    return {
        "converged": converged,
        "newton_steps": frames_run,
        "residual_n": residual_n,
        "positions": positions[: len(states)],
    }, ratio


def _equilibrium(problem: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    pin_scale = 1.0
    frames = retries = 0
    while True:
        result, ratio = _attempt(problem, config, pin_scale)
        frames += result["newton_steps"]
        if ratio <= 1 or not result["converged"] or retries + 1 >= config["attempts"]:
            return {
                **result,
                "converged": result["converged"] and ratio <= 1,
                "newton_steps": frames,
                "retries": retries,
            }
        pin_scale *= 2 * ratio
        retries += 1


def _pinned_trial(body: dict[str, Any], current: np.ndarray, t: float, config: dict[str, Any]) -> dict[str, Any]:
    target = body["target"].copy()
    unassigned = np.ones(len(current), dtype=bool)
    groups = []
    for group in body["pin_groups"]:
        points = group["points"]
        unassigned[points] = False
        if len(group["targets"]):
            target[points] = group["targets"]
        # Empty group targets refer to the body's interpolated target by point index.
        groups.append({**group, "targets": []})
    if unassigned.any():
        groups.append(
            {
                "points": np.flatnonzero(unassigned),
                "targets": [],
                "stiffness_n_m": config["pin_stiffness_n_m"],
                "tolerance_m": config["pin_tolerance_m"],
            }
        )
    if t < 1.0:
        target = _build_pinned_trajectory({**body, "target": target}).points(t)
    return {**body, "rest": current, "start": current, "target": target, "pin_groups": groups}


def _trial_body(body: dict[str, Any], current: np.ndarray, t: float, config: dict[str, Any]) -> dict[str, Any]:
    if body["kind"] == "Pinned":
        return _pinned_trial(body, current, t, config)
    if t == 1.0:
        return {**body, "start": current}
    start, target = body["start"], body["target"]
    groups = []
    for group in body["pin_groups"]:
        pts = group["points"]
        goal = group["targets"] if len(group["targets"]) else target[pts]
        groups.append({**group, "targets": _interpolate(start[pts], goal, t)})
    aim = _interpolate(start, target, t)
    return {**body, "start": current, "target": aim, "pin_groups": groups}


def solve_problem(problem: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    steps = config["continuation_steps"]
    bodies = problem["bodies"]
    current = [body["start"] for body in bodies]
    accepted = 0.0
    frames = splits = retries = 0
    for step in range(1, steps + 1):
        pending = [step / steps]
        while pending:
            t = pending.pop()
            # Rebuild from the last equilibrium so rejected velocities, contact
            # history and iterates cannot become the next warm start.
            trial = [_trial_body(b, x, t, config) for b, x in zip(bodies, current, strict=True)]
            result = _equilibrium({**problem, "bodies": trial}, config)
            frames += result["newton_steps"]
            retries += result["retries"]
            if not result["converged"] and splits < config["max_bisections"]:
                splits += 1
                pending.extend((t, (accepted + t) / 2))
                continue
            if not result["converged"] or t == 1.0:
                return {
                    **result,
                    "newton_steps": frames,
                    "bisections": splits,
                    "retries": retries,
                    "target_fraction": t,
                    "seconds": time.perf_counter() - started,
                }
            accepted = t
            current = result["positions"]
    msg = "continuation_steps must be positive"
    raise ValueError(msg)


def main() -> None:
    # Keep native CUDA logs off the protocol pipe. Buffered output handles short writes.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    with os.fdopen(proto_fd, "wb") as proto_out:
        while (req := _read_frame(sys.stdin.buffer)) is not None:
            try:
                reply = solve_problem(req["problem"], req["config"])
            except Exception as exc:  # noqa: BLE001
                _write_frame(proto_out, error=str(exc))
            else:
                _write_frame(proto_out, reply)
                del reply
            del req


if __name__ == "__main__":
    main()
