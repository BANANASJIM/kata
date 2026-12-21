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
from typing import Any, BinaryIO

import numpy as np

# Default one-sided shell radius r_shell (physical thickness h = 2 * r_shell = 1 mm) used when
# a shell has zero contact thickness or does not participate in contact.
DEFAULT_SHELL_RADIUS_M = 5e-4
MIN_SHELL_RADIUS_M = 1e-4
VIRTUAL_DENSITY_KG_M3 = 1000.0
DEFAULT_DT_S = 0.02
SETTLE_DISP_TOL_M = 1e-5
MIN_SETTLE_FRAMES = 4
MAX_FRAMES_CAP = 160
MAX_NEWTON_CAP = 256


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


def _pinned_indices(body: dict[str, Any]) -> np.ndarray:
    pts = [int(p) for group in body.get("pin_groups", []) for p in group.get("points", [])]
    if not pts:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.asarray(pts, dtype=np.int64))


def _is_shell_body(body: dict[str, Any]) -> bool:
    return bool(body["kind"] == "Soft" and not body["tets"])


def _compute_d_hat(bodies: list[dict[str, Any]], pairs: list[list[int]]) -> float:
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
    if any(_is_shell_body(bodies[i]) for i in used):
        # Keep d_hat strictly below 2 * min_pos so shells retain a strictly positive radius r_shell.
        return float(min(max(min(0.5 * min_pos, 0.5 * min_sum), 1e-5), 1e-3))
    has_zero = any(float(bodies[i]["thickness_m"]) <= 0.0 for i in used)
    upper = min_sum if has_zero else min(min_sum, 2.0 * min_pos)
    return float(min(max(upper, 1e-5), 4e-3))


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

    cfg["linear_system"]["solver"] = "fused_pcg"
    cfg["linear_system"]["fem_preconditioner"] = "mas"
    cfg["linear_system"]["tol_rate"] = 1e-3

    cfg["newton"]["max_iter"] = max(min(int(problem["iterations"]), MAX_NEWTON_CAP), 64)
    cfg["newton"]["velocity_tol"] = 1e-5
    cfg["sanity_check"]["enable"] = 1
    return cfg


class _SceneBuilder:
    def __init__(self, problem: dict[str, Any], dt: float) -> None:
        from uipc import Scene, constitution  # noqa: PLC0415

        bodies = problem["bodies"]
        pairs = problem["pairs"]
        self.contact_bodies = {int(idx) for pair in pairs for idx in pair}
        self.paired_with_zero = {int(a) for a, b in pairs if float(bodies[int(b)]["thickness_m"]) <= 0.0} | {
            int(b) for a, b in pairs if float(bodies[int(a)]["thickness_m"]) <= 0.0
        }
        self.d_hat = _compute_d_hat(bodies, pairs)
        self.scene = Scene(_configure_scene(problem, self.d_hat, dt))
        self.abshell = constitution.AffineBodyShell()
        self.snh = constitution.StableNeoHookean()
        self.nhs = constitution.NeoHookeanShell()
        self.dsb = constitution.DiscreteShellBending()
        self._register_constitutions(bodies)
        self.contact_elems, self.self_collide = self._register_contacts(problem)

    def _register_constitutions(self, bodies: list[dict[str, Any]]) -> None:
        tab = self.scene.constitution_tabular()
        if any(b["kind"] == "Pinned" and i in self.contact_bodies for i, b in enumerate(bodies)):
            tab.insert(self.abshell)
        if any(b["kind"] == "Soft" and b["tets"] for b in bodies):
            tab.insert(self.snh)
        if any(_is_shell_body(b) for b in bodies):
            tab.insert(self.nhs)
        if any(_is_shell_body(b) and float(b["bending_nm"]) > 0.0 for b in bodies):
            tab.insert(self.dsb)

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
        sc_attr = sc.meta().find(builtin.self_collision)  # type: ignore[attr-defined]
        if sc_attr is not None:
            view(sc_attr)[:] = 1 if (allow_self and body_idx in self.self_collide) else 0
        if set_thickness:
            th_attr = sc.vertices().find("thickness")  # type: ignore[attr-defined]
            if th_attr is not None:
                view(th_attr)[:] = self._contact_radius(body_idx, body)

    def build_body(self, body_idx: int, body: dict[str, Any]) -> _BodyState:
        if body["kind"] == "Pinned":
            return self._build_pinned(body_idx, body)
        if body["tets"]:
            return self._build_tet(body_idx, body)
        return self._build_shell(body_idx, body)

    def _build_pinned(self, body_idx: int, body: dict[str, Any]) -> _BodyState:
        from uipc import builtin, geometry, view  # noqa: PLC0415

        verts = np.asarray(body["start"], dtype=np.float64)
        if body_idx not in self.contact_bodies:
            # Passive pinned bodies outside contacts stay at their start pose without entering UIPC.
            return _BodyState(
                slot=None,
                fixed_mask=np.ones(len(verts), dtype=bool),
                nodal_mass=np.zeros(len(verts)),
                static_positions=verts,
            )
        tris = np.asarray(body["triangles"], dtype=np.int32)
        sc = geometry.trimesh(verts, tris)
        geometry.label_surface(sc)
        self.abshell.apply_to(sc, 1e8, 1000.0, DEFAULT_SHELL_RADIUS_M)
        view(sc.instances().find(builtin.is_fixed))[:] = 1
        self._apply_contact(sc, body_idx, body, allow_self=False, set_thickness=True)
        obj = self.scene.objects().create(f"pinned_{body_idx}")
        slot, _ = obj.geometries().create(sc)
        return _BodyState(slot=slot, fixed_mask=np.ones(len(verts), dtype=bool), nodal_mass=np.zeros(len(verts)))

    def _build_tet(self, body_idx: int, body: dict[str, Any]) -> _BodyState:
        from uipc import builtin, constitution, geometry, view  # noqa: PLC0415

        rest = np.asarray(body["rest"], dtype=np.float64)
        start = np.asarray(body["start"], dtype=np.float64)
        tets = _ensure_positive_tets(rest, np.asarray(body["tets"], dtype=np.int32))
        sc_start = geometry.tetmesh(start, tets)
        sc_rest = geometry.tetmesh(rest, tets)

        vol_density = float(body["volume_density"])
        rho = vol_density if vol_density > 0.0 else VIRTUAL_DENSITY_KG_M3
        cell_moduli = body.get("cell_moduli", [])
        mod_arr = np.asarray(cell_moduli, dtype=np.float64) if cell_moduli else None
        mu0, kappa0 = (
            (float(mod_arr[0, 0]), float(mod_arr[0, 1]))
            if mod_arr is not None
            else (float(body["solid_moduli"][0]), float(body["solid_moduli"][1]))
        )
        mod3d = constitution.ElasticModuli.lame(kappa0 - (2.0 / 3.0) * mu0, mu0)
        pinned = _pinned_indices(body)

        for sc in (sc_start, sc_rest):
            geometry.label_surface(sc)
            geometry.label_triangle_orient(sc)
            self.snh.apply_to(sc, mod3d, rho)
            if mod_arr is not None:
                # StableNeoHookean stores lambda_snh = lambda + mu = kappa + mu / 3.
                view(sc.tetrahedra().find("mu"))[:] = mod_arr[:, 0]
                view(sc.tetrahedra().find("lambda"))[:] = mod_arr[:, 1] + mod_arr[:, 0] / 3.0
            self._apply_contact(sc, body_idx, body, allow_self=True, set_thickness=True)
            if len(pinned) > 0:
                view(sc.vertices().find(builtin.is_fixed))[pinned] = 1

        obj = self.scene.objects().create(f"solid_{body_idx}")
        slot, _ = obj.geometries().create(sc_start, sc_rest)

        fixed_mask = np.zeros(len(rest), dtype=bool)
        if len(pinned) > 0:
            fixed_mask[pinned] = True
        nodal_mass = np.zeros(len(rest), dtype=np.float64)
        vols = np.asarray(body["volume"], dtype=np.float64)
        np.add.at(nodal_mass, tets, (rho * vols / 4.0)[:, None])
        return _BodyState(slot=slot, fixed_mask=fixed_mask, nodal_mass=nodal_mass)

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
            r_shell = max(self._contact_radius(body_idx, body), MIN_SHELL_RADIUS_M)
        else:
            r_shell = DEFAULT_SHELL_RADIUS_M
        thickness_h = 2.0 * r_shell

        surf_density = float(body["surface_density"])
        rho = (surf_density / thickness_h) if surf_density > 0.0 else VIRTUAL_DENSITY_KG_M3
        mu_2d, kappa_2d = float(body["membrane_moduli"][0]), float(body["membrane_moduli"][1])
        mod2d = constitution.ElasticModuli2D.lame((kappa_2d - mu_2d) / thickness_h, mu_2d / thickness_h)
        bending = float(body["bending_nm"])
        pinned = _pinned_indices(body)

        for sc in (sc_start, sc_rest):
            geometry.label_surface(sc)
            self.nhs.apply_to(sc, mod2d, rho, r_shell)
            if bending > 0.0:
                self.dsb.apply_to(sc, bending)
            self._apply_contact(sc, body_idx, body, allow_self=True, set_thickness=False)
            if len(pinned) > 0:
                view(sc.vertices().find(builtin.is_fixed))[pinned] = 1

        obj = self.scene.objects().create(f"shell_{body_idx}")
        slot, _ = obj.geometries().create(sc_start, sc_rest)

        fixed_mask = np.zeros(len(rest), dtype=bool)
        if len(pinned) > 0:
            fixed_mask[pinned] = True
        nodal_mass = np.zeros(len(rest), dtype=np.float64)
        e1 = rest[tris[:, 1]] - rest[tris[:, 0]]
        e2 = rest[tris[:, 2]] - rest[tris[:, 0]]
        areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        np.add.at(nodal_mass, tris, (rho * thickness_h * areas / 3.0)[:, None])
        return _BodyState(slot=slot, fixed_mask=fixed_mask, nodal_mass=nodal_mass)


def _estimate_residual_n(
    states: list[_BodyState],
    curr: list[np.ndarray],
    prev: list[np.ndarray],
    prev2: list[np.ndarray],
    dt: float,
) -> float:
    inv_dt2 = 1.0 / (dt * dt)
    worst = 0.0
    for st, c, p1, p2 in zip(states, curr, prev, prev2, strict=True):
        free = ~st.fixed_mask
        if not np.any(free) or not np.any(st.nodal_mass[free] > 0.0):
            continue
        accel = (c[free] - 2.0 * p1[free] + p2[free]) * inv_dt2
        peak = float(np.linalg.norm(st.nodal_mass[free, None] * accel, axis=1).max())
        worst = max(worst, peak)
    return worst


def solve_problem(problem: dict[str, Any]) -> dict[str, Any]:
    from uipc import Engine, Logger, World  # noqa: PLC0415

    Logger.set_level(Logger.Level.Warn)
    t0 = time.perf_counter()

    dt = DEFAULT_DT_S
    builder = _SceneBuilder(problem, dt)
    states = [builder.build_body(i, body) for i, body in enumerate(problem["bodies"])]
    max_frames = max(min(int(problem["iterations"]), MAX_FRAMES_CAP), 40)
    tol_n = float(problem["tolerance_n"])

    with tempfile.TemporaryDirectory(prefix="kata-uipc-") as ws:
        world = World(Engine("cuda", ws))
        world.init(builder.scene)
        if not world.is_valid():
            msg = "uipc World failed SanityCheck (initial geometry invalid, degenerate, or intersecting)"
            raise RuntimeError(msg)

        prev = [st.positions() for st in states]
        prev2 = [p.copy() for p in prev]
        frames_run = 0
        converged = False
        residual_n = 0.0

        for frame in range(1, max_frames + 1):
            world.advance()
            world.retrieve()
            frames_run = frame
            curr = [st.positions() for st in states]
            if any(not np.all(np.isfinite(arr)) for arr in curr):
                msg = "uipc produced non-finite vertex positions"
                raise RuntimeError(msg)
            max_disp = max(
                (float(np.linalg.norm(c - p, axis=1).max()) for c, p in zip(curr, prev, strict=True) if len(c) > 0),
                default=0.0,
            )
            residual_n = _estimate_residual_n(states, curr, prev, prev2, dt)
            prev2 = prev
            prev = curr
            if frame >= MIN_SETTLE_FRAMES and max_disp < SETTLE_DISP_TOL_M and residual_n <= tol_n:
                converged = True
                break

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
            "positions": [arr.tolist() for arr in prev],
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
            reply = solve_problem(req["problem"])
            _write_frame(proto_out, {"ok": True, "reply": reply})
        except Exception as exc:  # noqa: BLE001
            _write_frame(proto_out, {"ok": False, "error": str(exc)})


if __name__ == "__main__":
    main()
