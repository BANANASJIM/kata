"""Carry relief across a welded component using geodesic log charts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native, normals

from .logmap import (
    ComponentMesh,
    LogAnchor,
    LogDomain,
    SurfaceAnchor,
    automatic_component,
    dijkstra_transport,
    extract_connected_component,
    log_domain,
    lookup_log_point,
    sample_log_field,
    upwind_log_map,
)
from .relief import (
    RELIEF_ACTIVE_EPS,
    DirectReliefResult,
    ParsedRelief,
    ReliefMesh,
    evaluate_direct_relief,
    match_id_rows,
    relief_scale_ratios,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import ArrayLike, NDArray

    type DistanceSolver = Callable[[Mapping[str, Any], ArrayLike], NDArray[np.float64]]

_SHIFT_EPS = 1e-12
_PROJECTION_TOL = 1e-5


@dataclass(frozen=True)
class LogChart:
    """Log coordinates in a parallel-transported tangent basis."""

    domain: LogDomain
    distances: NDArray[np.float64]
    u: NDArray[np.float64]
    v: NDArray[np.float64]
    fallback: bool

    def travel(self, comp: ComponentMesh, dst: LogAnchor, warnings: list[str]) -> float:
        """Measure locally in the chart or use its distance solve beyond the cut locus."""
        corners = comp.triangles[dst.triangle]
        chord = float(np.linalg.norm(dst.point - comp.source.point))
        if dst.triangle in self.domain.rows:
            length = float(np.linalg.norm(dst.barycentric @ self.domain.xy[corners]))
        else:
            length = float(dst.barycentric @ self.distances[corners])
            warnings.append("anchor_to is outside the source chart. Estimated shift_m from surface distances")
        return max(chord, length)


@dataclass(frozen=True)
class ShiftQuery:
    """Surface anchors or a tangent displacement in target coordinates."""

    anchor_from: SurfaceAnchor | None
    anchor_to: SurfaceAnchor | None
    displacement: NDArray[np.float64] | None

    def projection_warnings(self, comp: ComponentMesh) -> list[str]:
        warnings: list[str] = []
        for label, requested, actual in (
            ("anchor_from", self.anchor_from, comp.source),
            ("anchor_to", self.anchor_to, comp.destination),
        ):
            if requested is None or actual is None or requested.vertex is not None or requested.face is not None:
                continue
            gap = np.linalg.norm(requested.point - actual.point)
            extent = np.linalg.norm(np.ptp(comp.positions[comp.triangles[actual.triangle]], axis=0))
            if gap > _PROJECTION_TOL * extent:
                warnings.append(f"{label} projected {gap:.6g} m to the nearest surface")
        return warnings


@dataclass(frozen=True)
class _ChartSolver:
    component: ComponentMesh
    normal: NDArray[np.float64]
    geodesic_distance: DistanceSolver

    def chart(self, anchor: LogAnchor, tangent: NDArray[np.float64]) -> LogChart:
        comp = self.component
        seed = anchor.seed_vertex
        point = comp.positions[seed].tolist()
        mesh = {"positions": comp.positions.astype(np.float32), "indices": comp.triangles.astype(np.uint32)}
        try:
            distances = self.geodesic_distance(mesh, [point])
            directions = native.vector_heat_field(mesh, [(point, tangent.tolist())]).astype(np.float64)
        except ValueError:
            distances, directions = dijkstra_transport(comp.positions, comp.triangles, self.normal, seed, tangent)
            fallback = True
        else:
            fallback = False
        u, v = normals.tangent_pair(self.normal, directions)
        xy = upwind_log_map(comp.positions, comp.triangles, self.normal, (distances, u), anchor)
        return LogChart(log_domain(comp, xy, anchor), distances, u, v, fallback)

    def resolve(
        self, displacement: NDArray[np.float64] | None, report: dict[str, Any]
    ) -> tuple[LogChart, LogChart] | None:
        comp = self.component
        src, dst = comp.source, comp.destination
        n = self.normal[src.seed_vertex]
        if dst is not None:
            direction = dst.point - src.point
        elif displacement is not None:
            direction = displacement - np.dot(displacement, n) * n
        else:
            message = "a shift requires a destination or displacement"
            raise ValueError(message)
        length = float(np.linalg.norm(direction))
        report.update(
            transport="geodesic", shift_m=0.0, anchor_from_m=src.point.tolist(), anchor_to_m=src.point.tolist()
        )
        if length <= _SHIFT_EPS:
            return None

        # Both charts use the same transported basis, so an anchor pair needs no extra distance solve for heading.
        tangent = normals.tangent_pair(n[None, :], direction[None, :])[0][0]
        source = self.chart(src, tangent)
        if dst is None:
            dst, clamped = lookup_log_point(source.domain, comp, np.array([length, 0.0]))
            if clamped:
                report["warnings"].append("target anchor ran past an open boundary and was clamped to the surface")

        report.update(shift_m=source.travel(comp, dst, report["warnings"]), anchor_to_m=dst.point.tolist())
        if dst.seed_vertex == src.seed_vertex:
            offset = dst.barycentric @ source.domain.xy[comp.triangles[dst.triangle]]
            domain = log_domain(comp, source.domain.xy - offset, dst)
            target = LogChart(domain, source.distances, source.u, source.v, source.fallback)
        else:
            target = self.chart(dst, source.u[dst.seed_vertex])
        if source.fallback or target.fallback:
            report["warnings"].append(
                "heat solve failed on the carrier surface (possibly non-manifold), used Dijkstra transport"
            )
        return source, target


def _transport_field(
    solver: _ChartSolver,
    charts: tuple[LogChart, LogChart],
    direct: DirectReliefResult,
    frame: str,
    scale_mode: str,
) -> NDArray[np.float64]:
    comp = solver.component
    source, target = charts
    # A selection can cover just one copy of a seam. Prefer that copy over an inactive representative.
    rows = comp.comp_to_orig.copy()
    active = np.flatnonzero((comp.orig_to_comp >= 0) & (np.linalg.norm(direct.local, axis=1) > RELIEF_ACTIVE_EPS))
    groups, first = np.unique(comp.orig_to_comp[active], return_index=True)
    rows[groups] = active[first]
    local = direct.local[rows]
    if frame == "tangent":
        basis = direct.target_frames.frames[rows, :2]
        tangent = np.einsum("ni,nij->nj", local[:, :2], basis)
        local[:, 0] = np.einsum("ij,ij->i", tangent, source.u)
        local[:, 1] = np.einsum("ij,ij->i", tangent, source.v)
    sampled, hit = sample_log_field(
        comp,
        source.domain,
        np.column_stack([local, direct.source_scale[rows]]),
        target.domain,
    )
    scale = relief_scale_ratios(sampled[hit, 3], direct.target_frames.local_scale[rows[hit]], scale_mode)
    if frame == "world":
        moved = sampled[hit, :3]
    else:
        moved = sampled[hit, 2:3] * solver.normal[hit]
        if frame == "tangent":
            moved += sampled[hit, 0:1] * target.u[hit] + sampled[hit, 1:2] * target.v[hit]

    on_surface = np.zeros_like(comp.positions)
    on_surface[hit] = moved * scale[:, None]
    deltas = direct.deltas.copy()
    replace = (comp.orig_to_comp >= 0) & hit[comp.orig_to_comp]
    deltas[replace] = on_surface[comp.orig_to_comp[replace]]
    return deltas


def evaluate_relief(
    mesh: ReliefMesh,
    relief: ParsedRelief,
    *,
    scale_mode: str,
    shift: ShiftQuery | None,
    geodesic_distance: DistanceSolver,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Match stable IDs, reconstruct the target frames and optionally shift the reconstructed field."""
    target, source, missing = match_id_rows(mesh.point_ids, relief.point_id)
    warnings: list[str] = []
    report: dict[str, Any] = {
        "matched": len(target),
        "missing": missing,
        "scale_mode": scale_mode,
        "max_twist_deg": 0.0,
        "fallback_frames": 0,
        "warnings": warnings,
    }
    if missing:
        warnings.append(f"{len(missing)} relief point(s) are missing from geometry, see report['missing']")
    if not len(target):
        if missing:
            warnings.append("no relief points matched geometry")
        return np.zeros_like(mesh.positions), report

    direct = evaluate_direct_relief(mesh, (target, source), relief, scale_mode=scale_mode)
    warnings.extend(direct.warnings)
    report.update(max_twist_deg=direct.max_twist_deg, fallback_frames=direct.fallback_frames)
    if shift is None:
        return direct.deltas, report

    seed = shift.anchor_from
    if seed is None:
        amplitudes = np.linalg.norm(direct.local, axis=1)
        if not np.any(amplitudes > RELIEF_ACTIVE_EPS):
            return direct.deltas, report
        comp = automatic_component(mesh.positions, mesh.triangles, amplitudes, warnings)
    else:
        comp = extract_connected_component(mesh.positions, mesh.triangles, seed, shift.anchor_to)
        warnings.extend(shift.projection_warnings(comp))
    normal = direct.target_frames.frames[comp.comp_to_orig, 2]
    solver = _ChartSolver(comp, normal, geodesic_distance)
    charts = solver.resolve(shift.displacement, report)
    if charts is None:
        return direct.deltas, report
    return _transport_field(solver, charts, direct, relief.frame, scale_mode), report
