"""View/plane parsing, camera ray helpers, Catmull-Rom 2D resampling, and 2D segment queries."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.camera import MM_PER_M, CameraPlane, finite_vector, positive_number

if TYPE_CHECKING:
    from numpy.typing import NDArray

type RayCaster = Callable[[NDArray[np.float32], NDArray[np.float32]], Mapping[str, NDArray[Any]]]

RESAMPLE_COUNT = 64
VEC2 = 2
VEC3 = 3
MIN_OPEN = 2
MIN_CLOSED = 3
SINGULAR = 1e-12
DUP_EPS = 1e-9
RAY_PAD_M = 1.0
MAX_SIGMA_MM = 1000.0
_DEFAULT_MM_SIZE = (1000, 1000)
_DEFAULT_SIGMA_2D_MM = 1.0
_CATMULL_SUBDIV = 16
_VIEW_KEYS = frozenset({"camera", "mm", "px", "size", "weight", "anchors"})
_PLANE_AXES: dict[str, tuple[float, float, float]] = {
    "x=0": (1.0, 0.0, 0.0),
    "y=0": (0.0, 1.0, 0.0),
    "z=0": (0.0, 0.0, 1.0),
}


@dataclass(frozen=True)
class PlaneSpec:
    """Normalized 3D plane defined by a point and unit normal."""

    origin: NDArray[np.float64]
    normal: NDArray[np.float64]


@dataclass(frozen=True)
class ParsedView:
    """Validated 2D curve observation and camera rays for one view."""

    plane: CameraPlane
    has_size: bool
    weight: float
    points_2d: NDArray[np.float64]
    valid: NDArray[np.bool_]
    origins: NDArray[np.float64]
    directions: NDArray[np.float64]
    anchors: dict[int, str]
    sigma_2d_mm: float


@dataclass(frozen=True)
class SurfaceInput:
    """Plain-array triangle mesh and ray-hit callback for surface/silhouette lifting."""

    positions: NDArray[np.float64]
    triangles: NDArray[np.intp]
    weld: NDArray[np.intp]
    cast_rays: RayCaster


@dataclass(frozen=True)
class LiftDraft:
    """Pre-fit 3D lift result passed back to the surface algorithm wrapper."""

    points: NDArray[np.float64]
    start_points: NDArray[np.float64] | None
    ribbon_normals: NDArray[np.float64] | None
    min_triangulation_deg: float | None
    epipolar_miss_mm: dict[str, float] | None
    uncertain_spans: list[dict[str, Any]]
    warnings: list[str]
    kept_indices: NDArray[np.intp] | None = None
    prior_mask: NDArray[np.bool_] | None = None


def _parse_size(raw: Any, label: str) -> tuple[int, int]:
    if isinstance(raw, str | bytes) or not isinstance(raw, Sequence) or len(raw) != VEC2:
        message = f"{label} must be a (width, height) pair of positive integers, got {raw!r}"
        raise ValueError(message)
    dims: list[int] = []
    for axis, dim in enumerate(raw):
        if isinstance(dim, bool | np.bool_) or not isinstance(dim, int | np.integer) or int(dim) < 1:
            message = f"{label}[{axis}] must be a positive integer, got {dim!r}"
            raise ValueError(message)
        dims.append(int(dim))
    return (dims[0], dims[1])


def _parse_anchors(raw: Any, count: int, label: str) -> dict[int, str]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        message = f"{label} must map vertex index to label string, got {type(raw).__name__}"
        raise TypeError(message)
    anchors: dict[int, str] = {}
    for key, val in raw.items():
        if isinstance(key, bool | np.bool_) or not isinstance(key, int | np.integer):
            message = f"{label} keys must be integer indices, got {key!r}"
            raise TypeError(message)
        idx = int(key)
        if not (0 <= idx < count):
            message = f"{label} index {idx} out of range for {count} points"
            raise ValueError(message)
        if not isinstance(val, str) or not val:
            message = f"{label}[{idx}] must be a nonempty label string, got {val!r}"
            raise ValueError(message)
        if val in anchors.values():
            message = f"{label} repeats label {val!r}, which must identify a single point in this view"
            raise ValueError(message)
        anchors[idx] = val
    return anchors


def _check_distinct_2d(coords: NDArray[np.float64], valid: NDArray[np.bool_], label: str, *, closed: bool) -> None:
    if closed and valid[0] and valid[-1] and float(np.linalg.norm(coords[-1] - coords[0])) <= DUP_EPS:
        message = f"{label}: closed=True omits the closing duplicate point"
        raise ValueError(message)
    step_norms = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    if (step_norms <= DUP_EPS).any():
        bad = int(np.flatnonzero(step_norms <= DUP_EPS)[0])
        message = f"{label}: points {bad} and {bad + 1} coincide; give distinct adjacent points"
        raise ValueError(message)


def _parse_2d_sequence(
    raw: Any, label: str, *, allow_none: bool, closed: bool
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    if isinstance(raw, str | bytes) or not isinstance(raw, Sequence | np.ndarray):
        message = f"{label} must be a sequence of (x, y) pairs, got {type(raw).__name__}"
        raise TypeError(message)
    items = list(raw)
    minimum = MIN_CLOSED if closed else MIN_OPEN
    if len(items) < minimum:
        message = f"{label} requires at least {minimum} points, got {len(items)}"
        raise ValueError(message)
    coords = np.full((len(items), VEC2), np.nan, dtype=np.float64)
    valid = np.zeros(len(items), dtype=bool)
    for idx, entry in enumerate(items):
        if entry is None:
            if not allow_none:
                message = f"{label}[{idx}] is None; occluded None stations are only allowed with pairing='paired'"
                raise ValueError(message)
            continue
        pair = np.asarray(entry, dtype=np.float64)
        if pair.shape != (VEC2,) or not bool(np.isfinite(pair).all()):
            message = f"{label}[{idx}] must be a finite 2-element pair, got {entry!r}"
            raise ValueError(message)
        coords[idx] = pair
        valid[idx] = True
    if not valid.any():
        message = f"{label} contains no visible points, omit the view or supply observations"
        raise ValueError(message)
    _check_distinct_2d(coords, valid, label, closed=closed)
    return coords, valid


def canonical_2d_from_rays(
    plane: CameraPlane, origins: NDArray[np.float64], directions: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map camera rays to view-space metres (ortho) or normalized depth=1 plane coordinates (perspective)."""
    if plane.parallel:
        rel = origins - plane.eye
        return np.column_stack((rel @ plane.right, rel @ plane.up))
    denom = directions @ plane.forward
    if (denom <= SINGULAR).any():
        message = "perspective view ray points backward or parallel to the image plane"
        raise ValueError(message)
    return np.column_stack(((directions @ plane.right) / denom, (directions @ plane.up) / denom))


def rays_from_canonical_2d(
    plane: CameraPlane, coords_2d: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Map canonical 2D coordinates back to `(origins, unit_directions)` in world space."""
    if plane.parallel:
        origins = plane.eye + coords_2d[:, 0:1] * plane.right[None, :] + coords_2d[:, 1:2] * plane.up[None, :]
        return origins, np.broadcast_to(plane.center_ray, origins.shape)
    raw = coords_2d[:, 0:1] * plane.right[None, :] + coords_2d[:, 1:2] * plane.up[None, :] + plane.forward[None, :]
    directions = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    return np.broadcast_to(plane.eye, directions.shape).copy(), directions


def transverse_axes(plane: CameraPlane) -> NDArray[np.float64]:
    """Project along parallel rays onto the right/up plane through the eye, including oblique rays."""
    axes = plane.view[:2, :3]
    ray = plane.center_ray
    return np.asarray(axes - np.outer(axes @ ray, plane.forward) / (ray @ plane.forward), dtype=np.float64)


def project_canonical_2d(
    plane: CameraPlane, points_3d: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project 3D points into canonical 2D coordinates and forward depth."""
    rel = points_3d - plane.eye
    depth = rel @ plane.forward
    if plane.parallel:
        return rel @ transverse_axes(plane).T, depth
    return (rel @ plane.view[:2, :3].T) / np.maximum(depth[:, None], SINGULAR), depth


def segment_fraction(
    alpha: NDArray[np.float64], depth_a: NDArray[np.float64], depth_b: NDArray[np.float64], *, parallel: bool
) -> NDArray[np.float64]:
    """Convert an image segment fraction to the corresponding world segment fraction."""
    if parallel:
        return alpha
    return alpha * depth_a / np.maximum((1.0 - alpha) * depth_b + alpha * depth_a, SINGULAR)


def _sigma_2d_mm(plane: CameraPlane, *, has_size: bool) -> float:
    if not has_size:
        return _DEFAULT_SIGMA_2D_MM
    if plane.parallel:
        return float(plane.pixel_m(np.array([1.0]))[0]) * MM_PER_M
    if plane.look_at is not None:
        depth = max(float(np.dot(np.asarray(plane.look_at, dtype=np.float64) - plane.eye, plane.forward)), 1e-3)
        return float(plane.pixel_m(np.array([depth]))[0]) * MM_PER_M
    return float(plane.pixel_m(np.array([1.0]))[0]) * MM_PER_M


def parse_plane(plane: str | Mapping[str, Any] | None) -> PlaneSpec | None:
    """Parse `'x=0' | 'y=0' | 'z=0'` or `{'origin': ..., 'normal': ...}` into a normalized `PlaneSpec`."""
    if plane is None:
        return None
    if isinstance(plane, str):
        if plane not in _PLANE_AXES:
            allowed = ", ".join(repr(k) for k in sorted(_PLANE_AXES))
            message = f"unknown plane {plane!r}; expected one of {allowed} or {{'origin': ..., 'normal': ...}}"
            raise ValueError(message)
        return PlaneSpec(np.zeros(VEC3, dtype=np.float64), np.array(_PLANE_AXES[plane], dtype=np.float64))
    if not isinstance(plane, Mapping):
        message = f"plane must be 'x=0', 'y=0', 'z=0', or {{'origin', 'normal'}}, got {type(plane).__name__}"
        raise TypeError(message)
    if set(plane.keys()) != {"origin", "normal"}:
        message = f"plane mapping must contain exactly 'origin' and 'normal', got {sorted(plane)}"
        raise ValueError(message)
    origin = finite_vector("plane['origin']", plane["origin"], VEC3)
    normal = finite_vector("plane['normal']", plane["normal"], VEC3)
    length = float(np.linalg.norm(normal))
    if length <= SINGULAR:
        message = "plane['normal'] must be nonzero"
        raise ValueError(message)
    return PlaneSpec(origin, normal / length)


def _parse_single_view(entry: Any, idx: int, *, allow_none: bool, closed: bool) -> ParsedView:
    label = f"views[{idx}]"
    if not isinstance(entry, Mapping):
        message = f"{label} must be a mapping, got {type(entry).__name__}"
        raise TypeError(message)
    if unknown := sorted(set(entry) - _VIEW_KEYS):
        message = f"{label} has unknown key(s): {', '.join(unknown)}; expected {', '.join(sorted(_VIEW_KEYS))}"
        raise ValueError(message)
    if "camera" not in entry or not isinstance(entry["camera"], Mapping):
        message = f"{label} requires a 'camera' mapping"
        raise ValueError(message)
    has_mm, has_px = "mm" in entry, "px" in entry
    if has_mm == has_px:
        message = f"{label} must specify exactly one of 'mm' or 'px'"
        raise ValueError(message)
    has_size = "size" in entry and entry["size"] is not None
    if has_px and not has_size:
        message = f"{label} with 'px' requires 'size': (width, height)"
        raise ValueError(message)
    size = _parse_size(entry["size"], f"{label}['size']") if has_size else _DEFAULT_MM_SIZE
    plane = CameraPlane(entry["camera"], size)
    weight = positive_number(f"{label}['weight']", entry.get("weight", 1.0))
    key = "mm" if has_mm else "px"
    coords_raw, valid = _parse_2d_sequence(entry[key], f"{label}[{key!r}]", allow_none=allow_none, closed=closed)
    anchors = _parse_anchors(entry.get("anchors"), len(coords_raw), f"{label}['anchors']")
    origins = np.full((len(coords_raw), VEC3), np.nan, dtype=np.float64)
    directions = np.full((len(coords_raw), VEC3), np.nan, dtype=np.float64)
    points_2d = np.full((len(coords_raw), VEC2), np.nan, dtype=np.float64)
    obs_o, obs_d = plane.rays(coords_raw[valid], from_near=False) if has_mm else plane.pixel_rays(coords_raw[valid])
    origins[valid], directions[valid] = obs_o, obs_d
    points_2d[valid] = canonical_2d_from_rays(plane, obs_o, obs_d)
    sigma = _sigma_2d_mm(plane, has_size=has_size)
    return ParsedView(plane, has_size, weight, points_2d, valid, origins, directions, anchors, sigma)


def parse_views(views: Sequence[Mapping[str, Any]], *, allow_none: bool, closed: bool) -> list[ParsedView]:
    """Validate view entries and build `CameraPlane` rays and canonical 2D coordinates."""
    if not views:
        message = "views must be a nonempty sequence of view mappings"
        raise ValueError(message)
    parsed = [_parse_single_view(entry, idx, allow_none=allow_none, closed=closed) for idx, entry in enumerate(views)]
    scale = max(v.weight for v in parsed)
    return [replace(v, weight=v.weight / scale) for v in parsed]


def ortho_shifted_origins(
    plane: CameraPlane, origins: NDArray[np.float64], positions: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Pull orthographic ray origins behind the mesh bounds along `-forward` so no geometry sits behind `t = 0`."""
    if not plane.parallel or len(positions) == 0:
        return origins
    ahead = float((positions @ plane.forward).min()) - RAY_PAD_M
    shift = (ahead - (origins @ plane.forward)) / (plane.center_ray @ plane.forward)
    return np.asarray(origins + shift[:, None] * plane.center_ray, dtype=np.float64)


def ray_angle_deg(d0: NDArray[np.float64], d1: NDArray[np.float64]) -> NDArray[np.float64]:
    """Undirected angle in `[0, 90]` degrees between unit ray directions."""
    sin_a = np.clip(np.linalg.norm(np.cross(d0, d1), axis=-1), 0.0, 1.0)
    return np.asarray(np.degrees(np.arcsin(sin_a)), dtype=np.float64)


def arc_fractions(points: NDArray[np.float64], *, closed: bool) -> NDArray[np.float64]:
    """Normalized cumulative chord length in `[0, 1]` along an open or closed polyline."""
    if len(points) <= 1:
        return np.zeros(len(points), dtype=np.float64)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = float(lengths.sum()) + (float(np.linalg.norm(points[0] - points[-1])) if closed else 0.0)
    if total <= SINGULAR:
        return np.linspace(0.0, 1.0, len(points), endpoint=not closed)
    return np.concatenate(([0.0], np.cumsum(lengths))) / total


def deduplicate_3d(points: NDArray[np.float64], *, closed: bool) -> NDArray[np.float64]:
    """Drop consecutive near-identical 3D points (and closing duplicate when `closed=True`)."""
    if len(points) <= 1:
        return points
    span = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    tol = max(span * 1e-6, DUP_EPS)
    kept = [points[0]]
    for pt in points[1:]:
        if float(np.linalg.norm(pt - kept[-1])) > tol:
            kept.append(pt)
    if closed and len(kept) > 1 and float(np.linalg.norm(kept[-1] - kept[0])) <= tol:
        kept.pop()
    return np.asarray(kept, dtype=np.float64)


def mask_runs(mask: NDArray[np.bool_]) -> NDArray[np.intp]:
    """Half-open index intervals for the contiguous runs of true entries."""
    padded = np.concatenate(([False], mask, [False]))
    return np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)


def spans_from_mask(
    mask: NDArray[np.bool_],
    u_vals: NDArray[np.float64],
    angles: NDArray[np.float64],
    sigmas: NDArray[np.float64],
    reason: str,
) -> list[dict[str, Any]]:
    """Collapse a boolean mask into contiguous `uncertain_spans` entries."""
    spans: list[dict[str, Any]] = []
    for i0, stop in mask_runs(mask):
        i1 = stop - 1
        sl = slice(i0, stop)
        spans.append(
            {
                "u": [round(float(u_vals[i0]), 4), round(float(u_vals[i1]), 4)],
                "reason": reason,
                "angle_deg": round(float(np.min(angles[sl])), 2),
                "depth_sigma_mm": round(float(min(np.max(sigmas[sl]), MAX_SIGMA_MM)), 2),
            }
        )
    return spans


def catmull_rom_resample_2d(
    points: NDArray[np.float64], count: int, *, closed: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Resample a 2D polyline to `count` uniform arc-length samples via centripetal Catmull-Rom."""
    n_pts = len(points)
    if n_pts == MIN_OPEN and not closed:
        ts = np.linspace(0.0, 1.0, count)
        return points[0][None, :] + ts[:, None] * (points[1] - points[0])[None, :], np.array([0.0, 1.0])

    ext = (
        np.vstack((points[-1:], points, points[:2]))
        if closed
        else np.vstack((2.0 * points[0:1] - points[1:2], points, 2.0 * points[-1:] - points[-2:-1]))
    )
    n_spans = n_pts if closed else n_pts - 1
    pieces: list[NDArray[np.float64]] = []
    vert_rows = np.zeros(n_pts, dtype=np.intp)
    for idx in range(n_spans):
        vert_rows[idx] = idx * _CATMULL_SUBDIV
        pieces.append(_catmull_span(ext[idx], ext[idx + 1], ext[idx + 2], ext[idx + 3]))
    if not closed:
        vert_rows[-1] = n_spans * _CATMULL_SUBDIV
        pieces.append(points[-1:])
    fine = np.vstack(pieces)
    loop = np.vstack((fine, fine[:1])) if closed else fine
    cum = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))))
    total = float(cum[-1])
    if total <= SINGULAR:
        return np.repeat(points[:1], count, axis=0), np.linspace(0.0, 1.0, n_pts, endpoint=not closed)
    targets = np.linspace(0.0, total, count, endpoint=not closed)
    return np.column_stack((np.interp(targets, cum, loop[:, 0]), np.interp(targets, cum, loop[:, 1]))), (
        cum[vert_rows] / total
    )


def _catmull_span(
    p0: NDArray[np.float64], p1: NDArray[np.float64], p2: NDArray[np.float64], p3: NDArray[np.float64]
) -> NDArray[np.float64]:
    t1 = max(float(np.linalg.norm(p1 - p0)) ** 0.5, SINGULAR)
    t2 = t1 + max(float(np.linalg.norm(p2 - p1)) ** 0.5, SINGULAR)
    t3 = t2 + max(float(np.linalg.norm(p3 - p2)) ** 0.5, SINGULAR)
    t = np.linspace(t1, t2, _CATMULL_SUBDIV, endpoint=False)[:, None]
    a1 = ((t1 - t) * p0 + t * p1) / t1
    a2 = ((t2 - t) * p1 + (t - t1) * p2) / (t2 - t1)
    a3 = ((t3 - t) * p2 + (t - t2) * p3) / (t3 - t2)
    b1 = ((t2 - t) * a1 + t * a2) / t2
    b2 = ((t3 - t) * a2 + (t - t1) * a3) / (t3 - t1)
    return np.asarray(((t2 - t) * b1 + (t - t1) * b2) / (t2 - t1), dtype=np.float64)


def segment_projections_2d(
    queries: NDArray[np.float64], seg_a: NDArray[np.float64], seg_b: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Closest fractions and squared distances for each query and segment pair."""
    edge = seg_b - seg_a
    edge_sq = np.einsum("ij,ij->i", edge, edge)
    diff = queries[:, None, :] - seg_a[None, :, :]
    alpha_all = np.clip(np.einsum("ijk,jk->ij", diff, edge) / np.maximum(edge_sq[None, :], 1e-18), 0.0, 1.0)
    proj = seg_a[None, :, :] + alpha_all[:, :, None] * edge[None, :, :]
    delta = queries[:, None, :] - proj
    dist_sq = np.einsum("ijk,ijk->ij", delta, delta)
    return alpha_all, dist_sq


def closest_on_segments_2d(
    queries: NDArray[np.float64], seg_a: NDArray[np.float64], seg_b: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Closest point on 2D segments `(seg_a, seg_b)` for each query: `(seg_idx, alpha, closest, dist)`."""
    fractions, dist_sq = segment_projections_2d(queries, seg_a, seg_b)
    best = np.argmin(dist_sq, axis=1)
    rows = np.arange(len(queries))
    alpha = fractions[rows, best]
    closest = seg_a[best] + alpha[:, None] * (seg_b[best] - seg_a[best])
    return best, alpha, closest, np.sqrt(dist_sq[rows, best])
