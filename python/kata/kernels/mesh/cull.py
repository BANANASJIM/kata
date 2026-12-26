"""Pure-array occlusion detection, topological margin dilation, and cull table execution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.mesh import extract as mesh_extract
from kata.kernels.mesh.topology import (
    EPS,
    MANIFOLD_EDGE_FACES,
    MeshTables,
    polygon_faces,
    surviving_edge_counts,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_XYZ = 3
_MID_RING_RAYS = 4
_OUTER_RING_RAYS = 8
_SELF_BIAS_SCALE = 1e-5
_COVERAGE_TOL = 1e-12
_CULL_MODES = frozenset({"visibility", "rays", "inside"})
_DEFAULT_VISIBILITY_CONE_DEG = 70.0
_MAX_CONE_DEG = 90.0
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
class RawCullParams:
    """Unvalidated caller parameters for `parse_cull_options`."""

    mode: str
    clearance_m: float
    max_distance_m: float | None
    cone_deg: float | None
    coverage: float
    two_sided: bool
    margin_rings: int
    tag_name: str | None = None


@dataclass(frozen=True, slots=True)
class CullOptions:
    """Validated options for executing a face-cull pass on plain mesh tables."""

    mode: str
    ray: RayOptions
    margin_rings: int
    tag_name: str | None = None


@dataclass(frozen=True, slots=True)
class RayOcclusion:
    """Per-face occlusion mask and ray-hit diagnostics from outward raycasting."""

    occluded: NDArray[np.bool_]
    valid_hits: int
    front_only_hits: int
    beyond_range_hits: int


def _dist_tol(scale: float) -> float:
    return _F32_DIST_TOL_SCALE * max(1.0, abs(scale))


def _parse_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(message)
    out = float(value)
    if not math.isfinite(out):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    return out


def _parse_ray_options(raw: RawCullParams, clear_val: float) -> RayOptions:
    max_dist: float | None = None
    if raw.max_distance_m is not None:
        max_dist = _parse_finite_float("max_distance_m", raw.max_distance_m)
        if max_dist < 0.0:
            message = f"max_distance_m must be >= 0.0, got {raw.max_distance_m!r}"
            raise ValueError(message)
    default_cone = _DEFAULT_VISIBILITY_CONE_DEG if raw.mode == "visibility" else 0.0
    cone_val = default_cone if raw.cone_deg is None else _parse_finite_float("cone_deg", raw.cone_deg)
    if not (0.0 <= cone_val < _MAX_CONE_DEG):
        message = f"cone_deg must be in [0, 90), got {raw.cone_deg!r}"
        raise ValueError(message)
    cov_val = _parse_finite_float("coverage", raw.coverage)
    if not (0.0 < cov_val <= 1.0):
        message = f"coverage must be in (0, 1], got {raw.coverage!r}"
        raise ValueError(message)
    if not isinstance(raw.two_sided, bool | np.bool_):
        message = f"two_sided must be a bool, got {type(raw.two_sided).__name__}"
        raise TypeError(message)
    if max_dist is not None and clear_val > max_dist:
        message = f"clearance_m ({clear_val:g}) must be <= max_distance_m ({max_dist:g}) in mode={raw.mode!r}"
        raise ValueError(message)
    return RayOptions(
        clearance_m=clear_val,
        max_distance_m=max_dist,
        cone_deg=cone_val,
        two_sided=bool(raw.two_sided),
        coverage=cov_val,
        self_occlude=(raw.mode == "visibility"),
        multi_ring=(raw.mode == "visibility"),
    )


def _validate_inside_options(raw: RawCullParams) -> None:
    if raw.max_distance_m is not None:
        message = "max_distance_m is only valid for mode='visibility' or mode='rays'"
        raise ValueError(message)
    if raw.cone_deg is not None and _parse_finite_float("cone_deg", raw.cone_deg) != 0.0:
        message = "cone_deg is only valid for mode='visibility' or mode='rays'"
        raise ValueError(message)
    if _parse_finite_float("coverage", raw.coverage) != 1.0:
        message = "coverage is only valid for mode='visibility' or mode='rays'"
        raise ValueError(message)
    if not isinstance(raw.two_sided, bool | np.bool_):
        message = f"two_sided must be a bool, got {type(raw.two_sided).__name__}"
        raise TypeError(message)
    if bool(raw.two_sided):
        message = "two_sided is only valid for mode='visibility' or mode='rays'"
        raise ValueError(message)


def parse_cull_options(raw: RawCullParams) -> CullOptions:
    """Validate numeric face-culling parameters and return a normalized `CullOptions`."""
    if raw.mode not in _CULL_MODES:
        message = f"unknown mode {raw.mode!r}; expected 'visibility', 'rays' or 'inside'"
        raise ValueError(message)
    clear_val = _parse_finite_float("clearance_m", raw.clearance_m)
    rings = raw.margin_rings
    if isinstance(rings, bool | np.bool_) or not isinstance(rings, int | np.integer) or rings < 0:
        message = f"margin_rings must be a non-negative integer, got {rings!r}"
        raise ValueError(message)
    if raw.mode != "inside":
        return CullOptions(
            mode=raw.mode,
            ray=_parse_ray_options(raw, clear_val),
            margin_rings=int(rings),
            tag_name=raw.tag_name,
        )
    _validate_inside_options(raw)
    return CullOptions(
        mode=raw.mode,
        ray=RayOptions(clear_val, None, 0.0, two_sided=False),
        margin_rings=int(rings),
        tag_name=raw.tag_name,
    )


def faces_touching_points(
    positions: NDArray[np.float32],
    corner_points: NDArray[np.intp],
    face_sizes: NDArray[np.intp],
    point_rows: NDArray[np.intp],
) -> NDArray[np.bool_]:
    """Boolean face mask selecting every face touching `point_rows` (welded across equal-position UV seams)."""
    n_faces = len(face_sizes)
    if n_faces == 0 or len(point_rows) == 0:
        return np.zeros(n_faces, dtype=bool)
    first = native.position_remap(positions)
    welded_corners = first[corner_points]
    pt_mask = np.zeros(len(positions), dtype=bool)
    pt_mask[first[point_rows]] = True
    starts = np.cumsum(face_sizes, dtype=np.intp) - face_sizes
    return np.asarray(np.logical_or.reduceat(pt_mask[welded_corners], starts), dtype=bool)


def triangle_centroids_and_normals(surface: SurfaceData) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute exact on-surface centroids and unit geometric normals `(T, 3)` for every fan triangle."""
    pos = np.asarray(surface.positions, dtype=np.float64)
    p0 = pos[surface.triangles[:, 0]]
    p1 = pos[surface.triangles[:, 1]]
    p2 = pos[surface.triangles[:, 2]]
    centroids = ((p0 + p1 + p2) / 3.0).astype(np.float32)

    tri_cross = np.cross(p1 - p0, p2 - p0)
    lengths = np.linalg.norm(tri_cross, axis=1)
    normals = np.zeros((len(surface.triangles), _XYZ), dtype=np.float32)
    valid = lengths > EPS
    normals[valid] = (tri_cross[valid] / lengths[valid, None]).astype(np.float32)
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
    """Whether `triangles` (after welding equal positions) form a closed, consistently outward-oriented 2-manifold."""
    if len(triangles) == 0:
        return False
    first = native.position_remap(positions)
    welded = first[triangles]
    directed = np.concatenate((welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]), axis=0)
    if bool((directed[:, 0] == directed[:, 1]).any()):
        return False
    undirected = np.sort(directed, axis=1)
    _, u_counts = np.unique(undirected, axis=0, return_counts=True)
    if not bool((u_counts == MANIFOLD_EDGE_FACES).all()):
        return False
    # Every undirected edge has incidence 2; requiring unique directed half-edges guarantees opposing orientation.
    if len(np.unique(directed, axis=0)) != len(directed):
        return False
    pos64 = np.asarray(positions, dtype=np.float64)
    p0, p1, p2 = pos64[welded[:, 0]], pos64[welded[:, 1]], pos64[welded[:, 2]]
    signed_vol6 = float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum())
    return signed_vol6 > EPS


def _face_mask_from_samples(
    sample_occluded: NDArray[np.bool_],
    surface: SurfaceData,
) -> NDArray[np.bool_]:
    n_points = len(surface.positions)
    vertex_occ = sample_occluded[:n_points]
    tri_occ = sample_occluded[n_points:]
    face_starts = np.cumsum(surface.face_sizes, dtype=np.intp) - surface.face_sizes
    all_verts = np.logical_and.reduceat(vertex_occ[surface.corner_points], face_starts)
    tri_counts = surface.face_sizes - 2
    tri_starts = np.cumsum(tri_counts, dtype=np.intp) - tri_counts
    all_tris = np.logical_and.reduceat(tri_occ, tri_starts)
    return np.asarray(all_verts & all_tris, dtype=bool)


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
    v_normals = native.vertex_normals(surface.positions, surface.triangles)
    tri_centroids, tri_normals = triangle_centroids_and_normals(surface)
    sample_pts = np.concatenate((surface.positions, tri_centroids), axis=0)
    sample_nrm = np.concatenate((v_normals, tri_normals), axis=0).astype(np.float64)

    used_pts = np.zeros(len(surface.positions), dtype=bool)
    used_pts[surface.corner_points] = True
    nrm_len = np.linalg.norm(sample_nrm, axis=1)
    active_mask = (
        np.concatenate((used_pts, np.ones(len(tri_centroids), dtype=bool)))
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
    dirs_f64: NDArray[np.float64],
    options: RayOptions,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], int, int, int]:
    hit_ray = hits["ray"]
    shift = min(0.0, options.clearance_m)
    t_from_p = hits["distance"].astype(np.float64) + shift
    above_min = (
        np.ones(len(hit_ray), dtype=bool)
        if options.clearance_m <= 0.0
        else t_from_p >= options.clearance_m - _dist_tol(options.clearance_m)
    )
    within_max = (
        np.ones(len(hit_ray), dtype=bool)
        if options.max_distance_m is None
        else t_from_p <= options.max_distance_m + _dist_tol(options.max_distance_m)
    )
    within = above_min & within_max
    back_hit = np.einsum("ij,ij->i", dirs_f64[hit_ray], hits["normal"].astype(np.float64)) > 0.0
    valid_hit = within if options.two_sided else (within & back_hit)
    cover_occ = np.zeros(len(dirs_f64), dtype=bool)
    cover_dist = np.full(len(dirs_f64), np.inf, dtype=np.float64)
    cover_occ[hit_ray[valid_hit]] = True
    cover_dist[hit_ray[valid_hit]] = t_from_p[valid_hit]
    beyond = ~within_max if options.two_sided else (~within_max & back_hit)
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
    dirs_f64 = ray_dirs.reshape(-1, _XYZ)
    base_pts = np.repeat(active_pts_f64, rays_per_sample, axis=0)
    # Keep cover rays on the exact same 3D line P + t*D: start at P for clearance_m >= 0, shift back along D if < 0.
    origins = (base_pts + options.clearance_m * dirs_f64 if options.clearance_m < 0.0 else base_pts).astype(np.float32)
    hits = native.ray_hits(cover_pos, cover_tris, origins, dirs_f64.astype(np.float32), all_hits=False)

    cover_occ, cover_dist, valid_hits, front_only, beyond_range = _classify_cover_hits(hits, dirs_f64, options)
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
    tri_centroids, _ = triangle_centroids_and_normals(surface)
    sample_pts = np.concatenate((surface.positions, tri_centroids), axis=0).astype(np.float32)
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


def _zero_culled_warning(
    options: CullOptions,
    raw_occluded: int,
    ray_result: RayOcclusion | None,
) -> str:
    if raw_occluded > 0:
        return (
            f"0 faces culled; all {raw_occluded} occluded face(s) were kept by protect or "
            f"margin_rings={options.margin_rings}"
        )
    if options.mode != "inside" and ray_result is not None:
        if not options.ray.two_sided and ray_result.valid_hits == 0 and ray_result.front_only_hits > 0:
            return (
                "0 faces culled; outward rays hit cover faces from the front side (0 back-face hits) — "
                "check cover winding with mesh.flip_faces or pass two_sided=True for double-walled covers"
            )
        if ray_result.valid_hits == 0 and ray_result.beyond_range_hits > 0 and options.ray.max_distance_m is not None:
            return (
                f"0 faces culled; cover was only hit beyond max_distance_m={options.ray.max_distance_m:g} m — "
                "increase max_distance_m or pass max_distance_m=None"
            )
        return (
            f"0 faces culled; cover did not occlude any faces at clearance_m={options.ray.clearance_m:g} m "
            "(check cover placement, normals, cone_deg, or max_distance_m)"
        )
    return (
        f"0 faces culled; no faces lay at signed_distance <= {-options.ray.clearance_m:g} m inside cover "
        "(check cover placement, outward winding, or clearance_m)"
    )


def _evaluate_occlusion(
    surface: SurfaceData,
    covers: Sequence[CoverSurface],
    options: CullOptions,
) -> tuple[NDArray[np.bool_], RayOcclusion | None, list[str]]:
    if not covers:
        return np.zeros(len(surface.face_sizes), dtype=bool), None, ["cover geometry has no faces; 0 faces culled"]
    if options.mode != "inside":
        ray_result = occluded_by_rays(surface, covers, options.ray)
        return ray_result.occluded, ray_result, []
    occluded, all_closed = occluded_by_inside(surface, covers, clearance_m=options.ray.clearance_m)
    warnings = (
        []
        if all_closed
        else [
            (
                "cover geometry is not watertight closed with outward winding; mode='inside' signed distance can be "
                "unreliable on open, inconsistently wound, or inward-facing shells (prefer mode='visibility' or "
                "mode='rays', close with mesh.cap_holes, or fix winding with mesh.flip_faces)"
            )
        ]
    )
    return occluded, None, warnings


def _boundary_edge_count(tables: MeshTables) -> int:
    counts = surviving_edge_counts(polygon_faces(tables.corner, tables.face))
    return sum(1 for count in counts.values() if count == 1)


def cull_tables(
    tables: MeshTables,
    surface: SurfaceData,
    covers: Sequence[CoverSurface],
    protected: NDArray[np.bool_],
    options: CullOptions,
) -> tuple[dict[str, Any] | None, NDArray[np.bool_], dict[str, Any]]:
    """Run occlusion culling on plain mesh tables, returning `(compacted_tables_or_None, removed_mask, report)`."""
    occluded, ray_result, warnings = _evaluate_occlusion(surface, covers, options)
    kept_initial = (~occluded) | protected
    keep_face = (
        dilate_kept_faces(surface, kept_initial, options.margin_rings)
        if options.margin_rings > 0 and covers
        else kept_initial
    )
    removed_mask = ~keep_face
    removed_faces = int(removed_mask.sum())
    total_faces = len(surface.face_sizes)
    kept_faces = total_faces - removed_faces
    if removed_faces == 0 and covers:
        warnings.append(_zero_culled_warning(options, int(occluded.sum()), ray_result))

    out_tables: dict[str, Any] | None = None
    if options.tag_name is not None or removed_faces == 0:
        n_pts = len(surface.positions)
        points_pair = [n_pts, n_pts]
        boundary_edges = _boundary_edge_count(tables)
        if options.tag_name is not None and kept_faces == 0:
            warnings.append(
                f"all {total_faces} face(s) were tagged in region {options.tag_name!r}; "
                "pass protect=... or adjust clearance_m/max_distance_m if part of the surface should remain"
            )
    else:
        out_tables, ext_report = mesh_extract.compact_extracted(tables, keep_face)
        points_pair = ext_report["points"]
        boundary_edges = ext_report["boundary_edges"]
        if kept_faces == 0:
            warnings.append(
                f"all {total_faces} face(s) were culled, leaving an empty geometry; "
                "pass protect=... or adjust clearance_m/max_distance_m if part of the surface should remain"
            )

    report: dict[str, Any] = {
        "points": points_pair,
        "faces": [total_faces, total_faces if options.tag_name is not None else kept_faces],
        "total_faces": total_faces,
        "kept_faces": kept_faces,
        "removed_faces": removed_faces,
        "occluded_faces": int(occluded.sum()),
        "removed_fraction": removed_faces / total_faces,
        "removed_face_ids": [int(fid) for fid in tables.face["id"][removed_mask].tolist()],
        "protected_faces": int(protected.sum()),
        "margin_kept_faces": int((keep_face & ~kept_initial).sum()),
        "boundary_edges": boundary_edges,
        "mode": options.mode,
        "warnings": warnings,
    }
    if options.tag_name is not None:
        report["tagged_region"] = options.tag_name
    return out_tables, removed_mask, report
