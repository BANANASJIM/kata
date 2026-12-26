"""Pure-array occlusion detection and topological margin dilation for face culling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.mesh.topology import EPS, MANIFOLD_EDGE_FACES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_XYZ = 3
_MID_RING_RAYS = 4
_OUTER_RING_RAYS = 8
_SELF_BIAS_SCALE = 1e-5
_COVERAGE_TOL = 1e-12
_F32_DIST_TOL_SCALE = 4.0 * float(np.finfo(np.float32).eps)


@dataclass(frozen=True, slots=True)
class SurfaceData:
    """Plain arrays describing the candidate polygon mesh to be culled."""

    positions: NDArray[np.float32]
    triangles: NDArray[np.uint32]
    triangle_faces: NDArray[np.intp]
    corner_points: NDArray[np.intp]
    face_sizes: NDArray[np.intp]


@dataclass(frozen=True, slots=True)
class CoverSurface:
    """Plain arrays describing one cover geometry and its selected triangle indices."""

    positions: NDArray[np.float32]
    triangles: NDArray[np.uint32]
    polygon_sizes: NDArray[np.uint32]
    selected: NDArray[np.uint32]


@dataclass(frozen=True, slots=True)
class RayOptions:
    """Numeric parameters controlling outward raycast / hemisphere visibility testing."""

    clearance_m: float
    max_distance_m: float | None
    cone_deg: float
    two_sided: bool
    coverage: float = 1.0
    self_occlude: bool = False
    multi_ring: bool = False


@dataclass(frozen=True, slots=True)
class RayOcclusion:
    """Per-face occlusion mask and ray-hit diagnostics from outward raycasting."""

    occluded: NDArray[np.bool_]
    valid_hits: int
    front_only_hits: int
    beyond_range_hits: int


def _dist_tol(scale: float) -> float:
    return _F32_DIST_TOL_SCALE * max(1.0, abs(scale))


def face_centroids_and_normals(surface: SurfaceData) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute polygon centroids and unit area-weighted geometric normals `(F, 3)`."""
    face_starts = np.cumsum(surface.face_sizes, dtype=np.intp) - surface.face_sizes
    pos = np.asarray(surface.positions, dtype=np.float64)
    centroids = (np.add.reduceat(pos[surface.corner_points], face_starts, axis=0) / surface.face_sizes[:, None]).astype(
        np.float32
    )

    p0 = pos[surface.triangles[:, 0]]
    p1 = pos[surface.triangles[:, 1]]
    p2 = pos[surface.triangles[:, 2]]
    tri_cross = np.cross(p1 - p0, p2 - p0)
    sums = np.zeros((len(surface.face_sizes), _XYZ), dtype=np.float64)
    np.add.at(sums, surface.triangle_faces, tri_cross)
    lengths = np.linalg.norm(sums, axis=1)
    normals = np.zeros((len(surface.face_sizes), _XYZ), dtype=np.float32)
    valid = lengths > EPS
    normals[valid] = (sums[valid] / lengths[valid, None]).astype(np.float32)
    return centroids, normals


def _orthonormal_basis(normals: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Branchless Duff et al. (2017) orthonormal basis `(tangent, bitangent)` per unit normal."""
    sign = np.where(normals[:, 2] >= 0.0, 1.0, -1.0)
    a = -1.0 / (sign + normals[:, 2])
    b = normals[:, 0] * normals[:, 1] * a
    tangent = np.stack((1.0 + sign * normals[:, 0] * normals[:, 0] * a, sign * b, -sign * normals[:, 0]), axis=1)
    bitangent = np.stack((b, sign + normals[:, 1] * normals[:, 1] * a, -normals[:, 1]), axis=1)
    return tangent, bitangent


def _ring_directions(
    normals: NDArray[np.float64],
    tangent: NDArray[np.float64],
    bitangent: NDArray[np.float64],
    tilt_deg: float,
    count: int,
) -> NDArray[np.float64]:
    theta = math.radians(tilt_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    cos_a = np.cos(angles)[None, :, None]
    sin_a = np.sin(angles)[None, :, None]
    ring = cos_t * normals[:, None, :] + sin_t * (cos_a * tangent[:, None, :] + sin_a * bitangent[:, None, :])
    return np.asarray(ring / np.linalg.norm(ring, axis=2, keepdims=True), dtype=np.float64)


def _ray_directions(normals: NDArray[np.float64], cone_deg: float, *, multi_ring: bool) -> NDArray[np.float64]:
    """Build `(M, K, 3)` unit ray directions: central normal plus one or two deterministic rings."""
    if cone_deg <= 0.0:
        return normals[:, None, :]
    tangent, bitangent = _orthonormal_basis(normals)
    parts = [normals[:, None, :]]
    if multi_ring:
        parts.append(_ring_directions(normals, tangent, bitangent, 0.5 * cone_deg, _MID_RING_RAYS))
    parts.append(_ring_directions(normals, tangent, bitangent, cone_deg, _OUTER_RING_RAYS))
    return np.concatenate(parts, axis=1)


def merge_cover_triangles(covers: Sequence[CoverSurface]) -> tuple[NDArray[np.float32], NDArray[np.uint32]]:
    """Merge selected triangles of all cover surfaces into one `(positions, triangles)` pair."""
    pos_parts: list[NDArray[np.float32]] = []
    tri_parts: list[NDArray[np.uint32]] = []
    offset = 0
    for cov in covers:
        if len(cov.selected) == 0:
            continue
        pos_parts.append(cov.positions)
        tri_parts.append(cov.triangles[cov.selected] + np.uint32(offset))
        offset += len(cov.positions)
    if not tri_parts:
        return np.empty((0, _XYZ), dtype=np.float32), np.empty((0, _XYZ), dtype=np.uint32)
    return np.vstack(pos_parts), np.vstack(tri_parts)


def is_watertight_closed(positions: NDArray[np.float32], triangles: NDArray[np.uint32]) -> bool:
    """Whether `triangles` (after welding equal positions) form a closed 2-manifold surface."""
    if len(triangles) == 0:
        return False
    first = native.position_remap(positions)
    welded = first[triangles]
    edges = np.concatenate((welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]), axis=0)
    edges.sort(axis=1)
    if bool((edges[:, 0] == edges[:, 1]).any()):
        return False
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool((counts == MANIFOLD_EDGE_FACES).all())


def _face_mask_from_samples(
    sample_occluded: NDArray[np.bool_],
    surface: SurfaceData,
) -> NDArray[np.bool_]:
    n_points = len(surface.positions)
    vertex_occ = sample_occluded[:n_points]
    centroid_occ = sample_occluded[n_points:]
    face_starts = np.cumsum(surface.face_sizes, dtype=np.intp) - surface.face_sizes
    all_verts = np.logical_and.reduceat(vertex_occ[surface.corner_points], face_starts)
    return np.asarray(all_verts & centroid_occ, dtype=bool)


def _self_hit_distances(
    surface: SurfaceData,
    sample_pts_f64: NDArray[np.float64],
    unit_n: NDArray[np.float64],
    dirs_f64: NDArray[np.float64],
    options: RayOptions,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Cast self-occlusion rays against `surface` from a small outward bias along `unit_n`."""
    n_rays = len(dirs_f64)
    rays_per_sample = n_rays // len(unit_n)
    scale = np.maximum(1.0, np.abs(sample_pts_f64).max(axis=1))
    bias = _SELF_BIAS_SCALE * scale
    origins = np.repeat(sample_pts_f64 + bias[:, None] * unit_n, rays_per_sample, axis=0).astype(np.float32)
    hits = native.ray_hits(surface.positions, surface.triangles, origins, dirs_f64.astype(np.float32), all_hits=False)

    self_dist = np.full(n_rays, np.inf, dtype=np.float64)
    self_hit = np.zeros(n_rays, dtype=bool)
    hit_ray = hits["ray"]
    if len(hit_ray) == 0:
        return self_hit, self_dist

    base_n = np.repeat(unit_n, rays_per_sample, axis=0)
    cos_to_n = np.einsum("ij,ij->i", base_n[hit_ray], dirs_f64[hit_ray])
    ray_bias = np.repeat(bias, rays_per_sample)
    t_from_p = hits["distance"].astype(np.float64) + ray_bias[hit_ray] * cos_to_n
    if options.max_distance_m is None:
        within = np.ones(len(hit_ray), dtype=bool)
    else:
        within = t_from_p <= options.max_distance_m + _dist_tol(options.max_distance_m)
    valid_rays = hit_ray[within]
    self_hit[valid_rays] = True
    self_dist[valid_rays] = t_from_p[within]
    return self_hit, self_dist


def _active_samples(
    surface: SurfaceData,
) -> tuple[int, NDArray[np.intp], NDArray[np.float64], NDArray[np.float64]]:
    n_faces = len(surface.face_sizes)
    v_normals = native.vertex_normals(surface.positions, surface.triangles)
    centroids, f_normals = face_centroids_and_normals(surface)
    sample_pts = np.concatenate((surface.positions, centroids), axis=0)
    sample_nrm = np.concatenate((v_normals, f_normals), axis=0).astype(np.float64)

    used_pts = np.zeros(len(surface.positions), dtype=bool)
    used_pts[surface.corner_points] = True
    nrm_len = np.linalg.norm(sample_nrm, axis=1)
    active_mask = (
        np.concatenate((used_pts, np.ones(n_faces, dtype=bool)))
        & (nrm_len > EPS)
        & np.isfinite(sample_pts).all(axis=1)
        & np.isfinite(sample_nrm).all(axis=1)
    )
    active_idx = np.flatnonzero(active_mask)
    if len(active_idx) == 0:
        empty = np.empty((0, _XYZ), dtype=np.float64)
        return len(sample_pts), active_idx, empty, empty
    unit_n = sample_nrm[active_idx] / nrm_len[active_idx, None]
    return len(sample_pts), active_idx, sample_pts[active_idx].astype(np.float64), unit_n


def _classify_cover_hits(
    hits: dict[str, NDArray[Any]],
    base_n: NDArray[np.float64],
    dirs_f64: NDArray[np.float64],
    options: RayOptions,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], int, int, int]:
    hit_ray = hits["ray"]
    t_from_p = hits["distance"].astype(np.float64) + options.clearance_m * np.einsum(
        "ij,ij->i", base_n[hit_ray], dirs_f64[hit_ray]
    )
    within = (
        np.ones(len(hit_ray), dtype=bool)
        if options.max_distance_m is None
        else t_from_p <= options.max_distance_m + _dist_tol(options.max_distance_m)
    )
    back_hit = np.einsum("ij,ij->i", dirs_f64[hit_ray], hits["normal"].astype(np.float64)) > 0.0
    valid_hit = within if options.two_sided else (within & back_hit)
    cover_occ = np.zeros(len(dirs_f64), dtype=bool)
    cover_dist = np.full(len(dirs_f64), np.inf, dtype=np.float64)
    cover_occ[hit_ray[valid_hit]] = True
    cover_dist[hit_ray[valid_hit]] = t_from_p[valid_hit]
    beyond = ~within if options.two_sided else (~within & back_hit)
    return cover_occ, cover_dist, int(valid_hit.sum()), int((within & ~back_hit).sum()), int(beyond.sum())


def occluded_by_rays(
    surface: SurfaceData,
    covers: Sequence[CoverSurface],
    options: RayOptions,
) -> RayOcclusion:
    """Detect faces occluded behind `covers` by outward raycasting or hemisphere visibility."""
    n_faces = len(surface.face_sizes)
    cover_pos, cover_tris = merge_cover_triangles(covers)
    if len(cover_tris) == 0:
        return RayOcclusion(np.zeros(n_faces, dtype=bool), 0, 0, 0)

    n_samples, active_idx, active_pts_f64, unit_n = _active_samples(surface)
    if len(active_idx) == 0:
        return RayOcclusion(np.zeros(n_faces, dtype=bool), 0, 0, 0)

    ray_dirs = _ray_directions(unit_n, options.cone_deg, multi_ring=options.multi_ring)
    rays_per_sample = ray_dirs.shape[1]
    origins = np.repeat(active_pts_f64 + options.clearance_m * unit_n, rays_per_sample, axis=0).astype(np.float32)
    dirs_f64 = ray_dirs.reshape(-1, _XYZ)
    hits = native.ray_hits(cover_pos, cover_tris, origins, dirs_f64.astype(np.float32), all_hits=False)

    base_n = np.repeat(unit_n, rays_per_sample, axis=0)
    cover_occ, cover_dist, valid_hits, front_only, beyond_range = _classify_cover_hits(hits, base_n, dirs_f64, options)
    if options.self_occlude:
        self_hit, self_dist = _self_hit_distances(surface, active_pts_f64, unit_n, dirs_f64, options)
        blocked = cover_occ | self_hit
        hit_cover_first = cover_occ & (cover_dist <= self_dist)
    else:
        blocked = cover_occ
        hit_cover_first = cover_occ

    blocked_grid = blocked.reshape(len(active_idx), rays_per_sample)
    cover_first_grid = hit_cover_first.reshape(len(active_idx), rays_per_sample)
    sample_occ = np.zeros(n_samples, dtype=bool)
    sample_occ[active_idx] = (blocked_grid.mean(axis=1) >= options.coverage - _COVERAGE_TOL) & cover_first_grid.any(
        axis=1
    )
    return RayOcclusion(_face_mask_from_samples(sample_occ, surface), valid_hits, front_only, beyond_range)


def occluded_by_inside(
    surface: SurfaceData,
    covers: Sequence[CoverSurface],
    *,
    clearance_m: float,
) -> tuple[NDArray[np.bool_], bool]:
    """Detect faces strictly inside closed `covers` (`signed_distance <= -clearance_m`) and whether all covers close."""
    centroids, _ = face_centroids_and_normals(surface)
    sample_pts = np.concatenate((surface.positions, centroids), axis=0).astype(np.float32)
    sample_occ = np.zeros(len(sample_pts), dtype=bool)
    all_closed = True
    threshold = -clearance_m + _dist_tol(clearance_m)

    for cov in covers:
        if len(cov.selected) == 0:
            continue
        if not is_watertight_closed(cov.positions, cov.triangles[cov.selected]):
            all_closed = False
        mesh_dict: dict[str, Any] = {
            "positions": cov.positions,
            "indices": cov.triangles,
            "polygon_sizes": cov.polygon_sizes,
        }
        found = native.closest_points(mesh_dict, sample_pts, cov.selected)
        sd = found["signed_distance"].astype(np.float64)
        sample_occ |= np.isfinite(sd) & (sd <= threshold)

    return _face_mask_from_samples(sample_occ, surface), all_closed


def dilate_kept_faces(
    surface: SurfaceData,
    kept: NDArray[np.bool_],
    rings: int,
) -> NDArray[np.bool_]:
    """Expand `kept` by `rings` vertex-adjacent face rings (seeded strictly from kept faces, welded across UV seams)."""
    out = kept.copy()
    if rings <= 0 or out.all() or not out.any():
        return out
    first = native.position_remap(surface.positions)
    welded_corners = first[surface.corner_points]
    n_points = len(surface.positions)
    face_starts = np.cumsum(surface.face_sizes, dtype=np.intp) - surface.face_sizes
    for _ in range(rings):
        if out.all():
            break
        touched = np.zeros(n_points, dtype=bool)
        touched[welded_corners[np.repeat(out, surface.face_sizes)]] = True
        out = np.logical_or.reduceat(touched[welded_corners], face_starts)
    return np.asarray(out, dtype=bool)
