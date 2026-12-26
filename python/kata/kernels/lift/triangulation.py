"""Geometry shared by indexed and epipolar correspondence."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.camera import MIN_TRIANGULATION_DEG, MM_PER_M, closest_sight_lines
from kata.kernels.lift.views import SINGULAR, VEC3, mask_runs

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from numpy.typing import NDArray

    from kata.kernels.lift.views import ParsedView, PlaneSpec

EPIPOLAR_WARN_MM = 2.0
_MIN_VIEWS = 2


def require_multiple_views(views: Sequence[ParsedView]) -> None:
    if len(views) < _MIN_VIEWS:
        message = "triangulation requires at least two views"
        raise ValueError(message)


def same_eye(first: ParsedView, second: ParsedView) -> bool:
    a, b = first.plane, second.plane
    return not (a.parallel or b.parallel) and float(np.linalg.norm(a.eye - b.eye)) <= SINGULAR


def baseline_error(angle: float) -> ValueError:
    message = (
        f"view baseline triangulation angle is {angle:.1f} deg "
        f"(< {MIN_TRIANGULATION_DEG:g} deg minimum without plane or surface prior), "
        "add a view from further around or pass plane/surface"
    )
    return ValueError(message)


def _rays_at(view: ParsedView, points: NDArray[np.float64]) -> NDArray[np.float64]:
    if view.plane.parallel:
        return np.broadcast_to(view.plane.center_ray, points.shape)
    vec = points - view.plane.eye
    return vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), SINGULAR)


def pair_crosses(views: Sequence[ParsedView], points: NDArray[np.float64]) -> Iterator[NDArray[np.float64]]:
    """Epipolar plane normals with length equal to the sine of each triangulation angle."""
    rays = [_rays_at(v, points) for v in views]
    for i, j in combinations(range(len(views)), 2):
        if not same_eye(views[i], views[j]):
            yield np.cross(rays[i], rays[j])


def prior_warnings(angles: NDArray[np.float64], u_vals: NDArray[np.float64], source: str) -> list[str]:
    return [
        f"shallow multi-view baseline ({angles[start:stop].min():.1f} deg), "
        f"used {source} depth at u=[{u_vals[start]:.4f}, {u_vals[stop - 1]:.4f}]"
        for start, stop in mask_runs(angles < MIN_TRIANGULATION_DEG)
    ]


def check_depth(views: Sequence[ParsedView], points: NDArray[np.float64]) -> None:
    for idx, view in enumerate(views):
        plane = view.plane
        visible = points if view.valid.all() else points[view.valid]
        if not plane.parallel and ((visible - plane.eye) @ plane.forward <= SINGULAR).any():
            message = f"lifted curve reaches or passes behind the camera in views[{idx}], check the correspondence"
            raise ValueError(message)


def solve_ray_ls(
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    weights: NDArray[np.float64],
    plane_spec: PlaneSpec | None,
) -> NDArray[np.float64]:
    """Weighted least squares on unit sight lines, with an optional exact plane constraint."""
    if weights.ndim != 1 or origins.shape != (len(weights), VEC3) or directions.shape != origins.shape:
        message = "ray origins, directions and weights must have matching counts"
        raise ValueError(message)
    proj = np.eye(VEC3) - np.einsum("ij,ik->ijk", directions, directions)
    a_mat = np.einsum("i,ijk->jk", weights, proj)
    b_vec = np.einsum("i,ijk,ik->j", weights, proj, origins)
    if plane_spec is not None:
        n = plane_spec.normal
        a_mat = np.block([[a_mat, n[:, None]], [n[None, :], np.zeros((1, 1))]])
        b_vec = np.append(b_vec, n @ plane_spec.origin)
    solution, _, rank, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    if rank < len(b_vec):
        message = "parallel rays do not determine depth, give a transverse plane or a view from further around"
        raise ValueError(message)
    return np.asarray(solution[:VEC3], dtype=np.float64)


def station_geometry(views: Sequence[ParsedView], k: int) -> tuple[float, float]:
    """Worst miss and widest usable angle at one station, excluding camera rotations about one eye."""
    worst = best = 0.0
    for a, b in combinations(views, 2):
        _, gap, angle = closest_sight_lines((a.origins[k], a.directions[k]), (b.origins[k], b.directions[k]))
        worst = max(worst, float(gap) * MM_PER_M)
        if not same_eye(a, b):
            best = max(best, float(angle))
    return worst, best


def miss_report(
    misses: NDArray[np.float64], u_vals: NDArray[np.float64], warnings: list[str]
) -> dict[str, float] | None:
    if not len(misses):
        return None
    worst = int(np.argmax(misses))
    maximum, u = float(misses[worst]), float(u_vals[worst])
    if maximum > EPIPOLAR_WARN_MM:
        warnings.append(
            f"epipolar ray miss reaches {maximum:.2f} mm near u={u:.2f}, views may be inconsistent or misaligned"
        )
    return {"max": maximum, "rms": float(np.sqrt(np.mean(misses**2))), "worst_u": round(u, 4)}
