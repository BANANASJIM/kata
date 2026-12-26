"""Soft selection, sculpt brushes, curve-guided strokes and partial point holds."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Required, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import curve_schema, packing, selection
from kata.core.algorithm import points_from, query, register
from kata.core.selection import finite_real
from kata.core.value import Data, Geometry
from kata.kernels import native
from kata.kernels.mesh.topology import welded_maximum

MORPH_PREFIX = "morph/"
_STROKE_BRUSHES = frozenset({"crease", "pinch", "inflate", "flatten", "smooth"})
_STROKE_DISTANCES = frozenset({"geodesic", "euclidean"})
_TRANSPORTS = frozenset({"surface", "vertex"})
_CURVE_NDIM = 2
_CURVE_MIN_POINTS = 2
_POINT_DIM = 3


def _landmark_anchor(geometry: Geometry, name: str) -> dict[str, Any]:
    landmarks = geometry.whole.get("landmarks", {})
    if name not in landmarks:
        message = f"no landmark {name}; landmarks: {sorted(landmarks)}"
        raise ValueError(message)
    entry = landmarks[name]
    if not isinstance(entry, Mapping) or not {"face", "triangle", "barycentric"} <= entry.keys():
        message = f"landmark {name!r} must be {{face, triangle, barycentric}}"
        raise ValueError(message)
    face_id = int(entry["face"])
    matches = np.flatnonzero(geometry.face["id"] == face_id)
    if len(matches) == 0:
        message = f"landmark {name!r} references missing face id {face_id}"
        raise ValueError(message)
    poly = int(matches[0])
    tri_counts = geometry.face["size"].astype(np.int64) - 2
    tri_k = int(entry["triangle"])
    if not (0 <= tri_k < int(tri_counts[poly])):
        message = f"landmark {name!r} triangle {tri_k} out of range for face id {face_id}"
        raise ValueError(message)
    tri_idx = int((np.cumsum(tri_counts) - tri_counts)[poly]) + tri_k
    return {"face": tri_idx, "barycentric": [float(v) for v in entry["barycentric"]]}


def _triangles(geometry: Geometry) -> NDArray[Any]:
    if "point" in geometry.corner and "size" in geometry.face and len(geometry.face["size"]) > 0:
        return packing.triangles(geometry)
    return np.empty((0, 3), dtype=np.uint32)


def _fold_mesh(geometry: Geometry) -> dict[str, Any]:
    return {
        "positions": geometry.point["position"],
        "indices": _triangles(geometry),
        "morphs": {
            name.removeprefix(MORPH_PREFIX): array
            for name, array in geometry.point.items()
            if name.startswith(MORPH_PREFIX)
        },
    }


def _face_id_triangles(geometry: Geometry, faces: Any) -> list[int]:
    face_rows, _ = selection.lookup_ids(
        geometry.face["id"],
        selection.face_ids(geometry, faces) if isinstance(faces, Mapping) else faces,
        name="faces",
        label="face",
        allow_missing=False,
    )
    if len(face_rows) == 0:
        return []
    face_mask = np.zeros(len(geometry.face["id"]), dtype=bool)
    face_mask[face_rows] = True
    return [int(tri) for tri in np.flatnonzero(face_mask[packing.triangle_faces(geometry)]).tolist()]


def _raw_select(  # noqa: PLR0913
    geometry: Geometry,
    *,
    at: Any = None,
    anchor: Mapping[str, Any] | None = None,
    landmark: str | None = None,
    region: str | None = None,
    faces: Any = None,
    extent: float | None = None,
    shape: Any = (1.0, 1.0, 1.0),
    axes: Any = None,
    falloff: Any = (0.0, 1.0),
    geodesic: bool = True,
    mirror: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    sources = sum(item is not None for item in (at, anchor, landmark, region, faces))
    if sources > 1:
        message = "select by at most one of at, anchor, landmark, region or faces"
        raise ValueError(message)
    resolved_anchor = _landmark_anchor(geometry, landmark) if landmark is not None else anchor
    if region is not None:
        resolved_faces: Any = selection.region_triangles(geometry, region).tolist()
    elif faces is not None:
        resolved_faces = _face_id_triangles(geometry, faces)
    else:
        resolved_faces = None

    spec: dict[str, Any] = {
        "shape": [float(v) for v in shape],
        "falloff": [float(v) for v in falloff],
        "geodesic": bool(geodesic),
        "mirror": bool(mirror),
    }
    if at is not None:
        spec["at"] = [float(v) for v in at]
    if resolved_anchor is not None:
        spec["anchor"] = {
            "face": int(resolved_anchor["face"]),
            "barycentric": [float(v) for v in resolved_anchor["barycentric"]],
        }
    if resolved_faces is not None:
        spec["faces"] = resolved_faces
    if extent is not None:
        spec["extent"] = finite_real(extent, "extent")
    if axes is not None:
        spec["axes"] = [[float(v) for v in row] for row in axes]

    return native.soft_select(packing.selection_mesh(geometry), spec)


def _contains_bool(value: Any) -> bool:
    if isinstance(value, bool | np.bool_):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype == np.dtype(bool) or (
            value.dtype == np.dtype(object) and any(_contains_bool(v) for v in value.ravel())
        )
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return any(_contains_bool(v) for v in value)
    return False


def _pin_weights(geometry: Geometry, pin: Any, *, respect_stiffness: bool) -> NDArray[np.float32]:
    count = len(geometry.point["id"])
    free = np.ones(count, dtype=np.float32)
    if respect_stiffness and "stiffness" in geometry.point:
        free -= welded_maximum(geometry.point["stiffness"], native.position_remap(geometry.point["position"]))
    if pin is None:
        return free
    if isinstance(pin, Mapping) and ("ids" in pin or "region" in pin):
        scale = finite_real(pin.get("scale", 1.0), "pin scale")
        if "region" in pin:
            region_w, _ = _raw_select(geometry, region=str(pin["region"]))
            free *= (1.0 - np.clip(region_w * scale, 0.0, 1.0)).astype(np.float32)
            return free
        raw_w = pin.get("weights")
        if isinstance(raw_w, str | bytes | bytearray) or (raw_w is not None and _contains_bool(raw_w)):
            message = "pin['weights'] must be numeric, not bool"
            raise TypeError(message)
        given, values = selection.point_ids_of(
            geometry, pin["ids"], 1.0 if raw_w is None else raw_w, label="pin['ids']", allow_face_regions=True
        )
        pin_ids = packing.parse_uint64_ids(given, name="pin['ids']")
        pin_w = (
            np.ones(len(pin_ids), dtype=np.float32)
            if raw_w is None
            else np.asarray(values, dtype=np.float32).reshape(len(pin_ids))
        )
    else:
        scale = 1.0
        pin_ids = packing.parse_uint64_ids(
            selection.point_ids(geometry, pin, label="pin", allow_face_regions=True), name="pin"
        )
        pin_w = np.ones(len(pin_ids), dtype=np.float32)
    rows_by_id = packing.rows_by_id(geometry.point["id"])
    for pid, w in zip(pin_ids, pin_w, strict=True):
        rows = rows_by_id.get(int(pid))
        if rows is not None:
            factor = 1.0 - float(np.clip(float(w) * scale, 0.0, 1.0))
            for row in rows:
                free[row] *= factor
    return free


class SurfaceAnchorSpec(TypedDict):
    """Triangle-index and barycentric coordinate anchor on a surface."""

    face: int
    barycentric: Sequence[float]


class PinSpec(TypedDict, total=False):
    """Structured protection pin specification for `soft_select`, `sculpt`, and `stroke`."""

    region: str
    ids: str | Sequence[int] | selection.Selector
    weights: Sequence[float]
    scale: float


class SoftSelectionSpec(TypedDict, total=False):
    """Live selection specification accepted by `sculpt(selection=...)`."""

    at: Sequence[float]
    anchor: SurfaceAnchorSpec
    landmark: str
    region: str
    faces: Sequence[int] | selection.Selector
    extent: float
    shape: Sequence[float]
    axes: Sequence[Sequence[float]]
    falloff: Sequence[float]
    geodesic: bool
    mirror: bool


class FrozenWeightsSpec(TypedDict, total=False):
    """Frozen per-point weights returned by `soft_select` and accepted by `sculpt(weights=...)`."""

    ids: Required[Sequence[int] | NDArray[np.uint64]]
    weights: Required[Sequence[float] | NDArray[np.float32]]
    mirror_share: Sequence[float] | NDArray[np.float32]


class SmoothBrushSpec(TypedDict):
    """Parameters for the `smooth` sculpt brush."""

    iterations: int
    strength: float


class FlattenBrushSpec(TypedDict, total=False):
    """Parameters for the `flatten` sculpt brush."""

    normal: Sequence[float] | None
    through: Sequence[float] | None


class PinchBrushSpec(TypedDict, total=False):
    """Parameters for the `pinch` sculpt brush."""

    strength: Required[float]
    toward: Sequence[float] | None


class CreaseBrushSpec(TypedDict, total=False):
    """Parameters for the `crease` sculpt brush."""

    depth_m: Required[float]
    pinch: float
    toward: Sequence[float] | None


class SculptBrushSpec(TypedDict, total=False):
    """Single-key brush variant dictionary for `sculpt(brush=...)`."""

    grab: Sequence[float]
    inflate: float
    smooth: SmoothBrushSpec
    flatten: FlattenBrushSpec
    pinch: PinchBrushSpec
    crease: CreaseBrushSpec


class FoldPolicySpec(TypedDict, total=False):
    """Optional fold-detection thresholds."""

    min_area_ratio: float
    squashed: float


@query(id="soft_select")
def soft_select(  # noqa: PLR0913
    geometry: Geometry,
    *,
    at: Sequence[float] | ArrayLike | None = None,
    anchor: SurfaceAnchorSpec | Mapping[str, Any] | None = None,
    landmark: str | None = None,
    region: str | None = None,
    faces: Sequence[int] | ArrayLike | selection.Selector | None = None,
    extent: float | None = None,
    shape: Sequence[float] | ArrayLike = (1.0, 1.0, 1.0),
    axes: Sequence[Sequence[float]] | ArrayLike | None = None,
    falloff: Sequence[float] | ArrayLike = (0.0, 1.0),
    geodesic: bool = True,
    mirror: bool = False,
    pin: PinSpec | selection.Selector | Sequence[int] | Mapping[str, Any] | None = None,
    respect_stiffness: bool = True,
) -> dict[str, Any]:
    """Compute soft-selection weights in `[0, 1]` on a geometry, keyed by stable point ID.

    Select by one of `at` (3D point), `anchor` (`{face, barycentric}`), `landmark` (name in `whole["landmarks"]`
    using `{face, triangle, barycentric}` by stable face ID), `region` (name of `face["region/<name>"]`), `faces`
    (stable `uint64` face IDs), or none for the whole geometry. Returns `{ids, weights, mirror_share}` for vertices
    with positive weight after `pin` protection; the result passes directly to `sculpt(..., weights=...)` to freeze
    the selection on those material points. Set `respect_stiffness=False` here to apply stiffness only at brush time.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[10, 11, 12])
    >>> soft_select(g, at=[0, 0, 0], extent=0.5)["ids"].tolist()
    [10]
    """
    weights, share = _raw_select(
        geometry,
        at=at,
        anchor=anchor,
        landmark=landmark,
        region=region,
        faces=faces,
        extent=extent,
        shape=shape,
        axes=axes,
        falloff=falloff,
        geodesic=geodesic,
        mirror=mirror,
    )
    return _selection_result(geometry, weights, pin, respect_stiffness=respect_stiffness, mirror_share=share)


def _selection_result(
    geometry: Geometry,
    weights: NDArray[np.float32],
    pin: Any,
    *,
    respect_stiffness: bool,
    **columns: NDArray[np.float32],
) -> dict[str, Any]:
    weights = weights * _pin_weights(geometry, pin, respect_stiffness=respect_stiffness)
    active = weights > 0.0
    return {
        "ids": geometry.point["id"][active],
        "weights": weights[active],
        **{name: column[active] for name, column in columns.items()},
    }


@query(id="proximity_weights")
def proximity_weights(  # noqa: PLR0913
    geometry: Geometry,
    *,
    near_m: float,
    far_m: float,
    against: Geometry | Sequence[Geometry] | None = None,
    exclude_hops: int = 3,
    facing: Literal["opposing", "any", "same"] | None = None,
    falloff: Literal["smoothstep", "cosine", "linear"] = "smoothstep",
    invert: bool = False,
    region: str | None = None,
    pin: PinSpec | selection.Selector | str | Sequence[int] | Mapping[str, Any] | None = None,
    respect_stiffness: bool = True,
) -> dict[str, Any]:
    """Select points by distance to another surface or to a nearby fold of the same mesh.

    The result contains stable point `ids`, positive `weights` and matching `distances_m`. Pass it to `weights=`
    in `sculpt.sculpt`, `shape.fair`, `deform.cage_deform`, `deform.resolve_clearance` or
    `shading.transfer_proxy_normals`. For `surface.subd_fair`, use the IDs as `settings["vertices"]`.

    By default, measure gaps between opposing walls of the same surface, such as adjacent fingers or a cloth fold.
    The search skips triangles touching points within `exclude_hops` polygon edges of the source point, welding
    coincident positions across seams. With `against`, search one or more other meshes without hop exclusion.

    The default `facing` is `"opposing"` for self-proximity and `"any"` with `against`. Use `"same"` for aligned
    normals. Opposing walls must face each other across the gap, which excludes the back of a thin shell.

    Weight is one through `near_m` and falls to zero at `far_m` along the chosen `falloff` curve. Equal limits
    give an inclusive cutoff. Use `invert=True` to select open areas, where a missing wall has infinite distance.
    As in `soft_select`, use `region`, `pin` and `respect_stiffness` to control protection.

    >>> from kata.core.value import Geometry
    >>> wall_a = [[0, 0, 0], [0, 0.01, 0], [0, 0.01, 0.01], [0, 0, 0.01]]
    >>> wall_b = [[0.002, 0, 0], [0.002, 0.01, 0], [0.002, 0.01, 0.01], [0.002, 0, 0.01]]
    >>> g = Geometry.polygons(wall_a + wall_b, [[0, 1, 2, 3], [4, 7, 6, 5]], 4)
    >>> w = proximity_weights(g, near_m=0.001, far_m=0.003)
    >>> len(w["ids"]), round(float(w["weights"][0]), 3), round(float(w["distances_m"][0]), 4)
    (8, 0.5, 0.002)
    """
    near = finite_real(near_m, "near_m")
    far = finite_real(far_m, "far_m")
    hops = _check_nonneg_int(exclude_hops, "exclude_hops")
    if not isinstance(invert, bool | np.bool_):
        message = f"invert must be a bool, got {type(invert).__name__}"
        raise TypeError(message)
    resolved_facing = ("opposing" if against is None else "any") if facing is None else facing

    targets = packing.proximity_targets(against, label="against")
    weights, distances = native.proximity_weights(
        packing.selection_mesh(geometry),
        near,
        far,
        targets=targets,
        exclude_hops=hops,
        facing=resolved_facing,
        falloff=falloff,
        invert=bool(invert),
    )
    if region is not None:
        weights = weights * selection.region_point_mask(geometry, region).astype(np.float32)
    return _selection_result(geometry, weights, pin, respect_stiffness=respect_stiffness, distances_m=distances)


def _check_nonneg_finite(weights: NDArray[np.float32], shares: NDArray[np.float32]) -> None:
    if not (
        np.isfinite(weights).all() and (weights >= 0.0).all() and np.isfinite(shares).all() and (shares >= 0.0).all()
    ):
        message = "weights and mirror_share must be finite and non-negative"
        raise ValueError(message)


def _resolve_weights(
    geometry: Geometry,
    chosen: Mapping[str, Any] | None,
    weights: Mapping[str, Any] | None,
    pin: Any,
    *,
    respect_stiffness: bool,
) -> tuple[NDArray[np.float32], NDArray[np.float32], list[int]]:
    if chosen is not None and weights is not None:
        message = "give selection or weights, not both"
        raise ValueError(message)
    if chosen and chosen.keys() & selection.Selector.__annotations__.keys():
        weights = {"ids": chosen, "weights": [1.0]}
    if weights is None:
        dense_w, dense_s = _raw_select(geometry, **(chosen or {}))
        missing: list[int] = []
    else:
        given, values = selection.point_ids_of(
            geometry, weights["ids"], weights["weights"], label="weights['ids']", allow_face_regions=True
        )
        ids = packing.parse_uint64_ids(given, name="weights['ids']")
        vals = np.asarray(values, dtype=np.float32).reshape(len(ids))
        raw_share = weights.get("mirror_share")
        if raw_share is None:
            shares = np.zeros(len(ids), dtype=np.float32)
        else:
            _, raw_share = selection.point_ids_of(
                geometry, weights["ids"], raw_share, label="weights['mirror_share']", allow_face_regions=True
            )
            shares = np.asarray(raw_share, dtype=np.float32).reshape(len(ids))
        _check_nonneg_finite(vals, shares)
        count = len(geometry.point["id"])
        dense_w = np.zeros(count, dtype=np.float32)
        dense_s = np.zeros(count, dtype=np.float32)
        rows_by_id = packing.rows_by_id(geometry.point["id"])
        missing = []
        for pid, w, s in zip(ids, vals, shares, strict=True):
            rows = rows_by_id.get(int(pid))
            if rows is None:
                missing.append(int(pid))
                continue
            for row in rows:
                dense_w[row] = float(w)
                dense_s[row] = float(s)
    dense_w = dense_w * _pin_weights(geometry, pin, respect_stiffness=respect_stiffness)
    _check_nonneg_finite(dense_w, dense_s)
    return dense_w, dense_s, missing


def _check_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        message = f"{name} must be an integer, got {type(value).__name__}"
        raise TypeError(message)
    out = int(value)
    if out < 0:
        message = f"{name} must be non-negative, got {out}"
        raise ValueError(message)
    return out


def _check_pair(value: Any, name: str) -> list[float]:
    if isinstance(value, str | bytes | bytearray) or _contains_bool(value):
        message = f"{name} must be a pair of real numbers"
        raise TypeError(message)
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (2,):
        message = f"{name} must have length 2, got shape {arr.shape}"
        raise ValueError(message)
    if not np.isfinite(arr).all():
        message = f"{name} values must be finite"
        raise ValueError(message)
    return [float(arr[0]), float(arr[1])]


def _check_curve(curve: Any) -> list[list[float]]:
    if isinstance(curve, str | bytes | bytearray) or _contains_bool(curve):
        message = "curve must be a sequence of finite 3D points"
        raise TypeError(message)
    arr = np.asarray(curve, dtype=np.float64)
    if arr.ndim != _CURVE_NDIM or arr.shape[1] != _POINT_DIM or arr.shape[0] < _CURVE_MIN_POINTS:
        message = f"curve must have shape (N, 3) with N >= 2, got {arr.shape}"
        raise ValueError(message)
    if not np.isfinite(arr).all():
        message = "curve points must be finite"
        raise ValueError(message)
    return [[float(x), float(y), float(z)] for x, y, z in arr]


def _apply_deltas(
    geometry: Geometry,
    deltas: NDArray[np.float32],
    *,
    transport: str,
    folds: FoldPolicySpec | Mapping[str, float] | None,
    warnings: list[str],
) -> tuple[Geometry, int, float, dict[str, Any], dict[str, Any]]:
    if transport not in _TRANSPORTS:
        message = f"unknown transport {transport!r}; use 'surface' or 'vertex'"
        raise ValueError(message)
    has_extra = (
        "rest" in geometry.point
        or "normal" in geometry.corner
        or any(name.startswith(MORPH_PREFIX) for name in geometry.point)
    )
    notes: dict[str, Any] = {}
    if not has_extra:
        out = geometry.replace(point={"position": geometry.point["position"] + deltas})
    else:
        mesh = packing.from_geometry(geometry)
        point_rows = packing.id_rows(geometry.point["id"], mesh["point_ids"])
        out_mesh, notes = native.displace_mesh(mesh, deltas[point_rows], transport=transport)
        out = packing.to_geometry(out_mesh, whole=geometry.whole)

    lengths = np.linalg.norm(
        out.point["position"].astype(np.float64) - geometry.point["position"].astype(np.float64), axis=1
    )
    moved = int((lengths > 0.0).sum())
    max_m = float(lengths.max()) if len(lengths) else 0.0
    opts = folds or {}
    fold_report = native.folds(
        _fold_mesh(geometry),
        _fold_mesh(out),
        min_area_ratio=opts.get("min_area_ratio"),
        squashed=opts.get("squashed"),
    )
    if fold_report["inverted"] + fold_report["collapsed"] > 0:
        layers = ", ".join(sorted(fold_report["faces"]))
        warnings.append(
            f"{fold_report['inverted']} inverted, {fold_report['collapsed']} collapsed triangles on {layers}; "
            "see folds.faces and folds.kinds"
        )
    return out, moved, max_m, fold_report, notes


@register(id="sculpt")
def sculpt(  # noqa: PLR0913
    geometry: Geometry,
    *,
    brush: SculptBrushSpec | Mapping[str, Any],
    selection: SoftSelectionSpec | selection.Selector | Mapping[str, Any] | None = None,
    weights: FrozenWeightsSpec | Mapping[str, Any] | None = None,
    scale: float = 1.0,
    pin: PinSpec | selection.Selector | Sequence[int] | Mapping[str, Any] | None = None,
    respect_stiffness: bool = True,
    transport: Literal["surface", "vertex"] = "surface",
    folds: FoldPolicySpec | Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Apply one sculpt brush (`grab`, `inflate`, `smooth`, `flatten`, `pinch`, or `crease`) over weighted vertices.

    Give either `weights` (from `soft_select`, frozen by stable point ID so upstream edits keep acting on the same
    material points) or `selection` (a soft selection or a set selector such as `{"exclude": ["rim"]}`, resolved
    on the current geometry). Omit both for the whole geometry. `pinch`
    (`{strength, toward?}`) pulls vertices tangentially toward `toward` or each mirror lobe's weighted centroid
    without overshooting. `crease` (`{depth_m, pinch?, toward?}`) combines normal indentation (`-normal * depth_m`,
    so positive `depth_m` carves an inward groove and negative raises an outward ridge) with tangential pinch. `pin`
    protects vertices from moving (IDs, selectors as in `shape.fair`, `{region, scale?}`, `{ids, weights?, scale?}`, or
    `soft_select` output). By default `point["stiffness"]` scales brush weights by one minus stiffness. Use
    `respect_stiffness=False` for weights that already include it. Transports morphs and normals, updates
    `rest` on soft bodies, and reports folded triangles.
    See also: `sculpt.stroke`, `shape.fair`, `surface.subd_fair`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> out, report = sculpt(g, brush={"grab": [0, 0, 0.25]})
    >>> out.point["position"][0].tolist(), report["moved"]
    ([0.0, 0.0, 0.25], 3)
    """
    scale = finite_real(scale, "sculpt scale")
    dense_w, dense_s, missing = _resolve_weights(geometry, selection, weights, pin, respect_stiffness=respect_stiffness)
    warnings: list[str] = []
    if missing:
        warnings.append(f"{len(missing)} selected point(s) no longer exist; see report['missing']")
    if scale == 0.0 or not (dense_w > 0.0).any():
        if scale != 0.0:
            warnings.append("sculpt selected no free vertices")
        report: dict[str, Any] = {"moved": 0, "max_m": 0.0, "missing": missing}
        if warnings:
            report["warnings"] = warnings
        return geometry, report

    deltas = native.sculpt_brush(packing.selection_mesh(geometry), dense_w, dense_s, brush, scale)
    out, moved, max_m, fold_report, notes = _apply_deltas(
        geometry, deltas, transport=transport, folds=folds, warnings=warnings
    )
    report = {"moved": moved, "max_m": max_m, "missing": missing, "folds": fold_report} | notes
    if warnings:
        report["warnings"] = warnings
    return out, report


def _build_stroke_spec(  # noqa: PLR0913
    *,
    curve: ArrayLike,
    brush: str,
    radius_m: float,
    depth_m: float,
    pinch: float,
    strength: float,
    iterations: int,
    falloff: Sequence[float],
    taper: Sequence[float],
    closed: bool,
    distance: str,
    mirror: bool,
    transport: str,
) -> dict[str, Any]:
    if brush not in _STROKE_BRUSHES:
        message = f"unknown stroke brush {brush!r}; expected one of {sorted(_STROKE_BRUSHES)}"
        raise ValueError(message)
    if distance not in _STROKE_DISTANCES:
        message = f"unknown distance mode {distance!r}; expected 'geodesic' or 'euclidean'"
        raise ValueError(message)
    if transport not in _TRANSPORTS:
        message = f"unknown transport {transport!r}; use 'surface' or 'vertex'"
        raise ValueError(message)
    if not isinstance(closed, bool | np.bool_):
        message = f"closed must be a bool, got {type(closed).__name__}"
        raise TypeError(message)
    if not isinstance(mirror, bool | np.bool_):
        message = f"mirror must be a bool, got {type(mirror).__name__}"
        raise TypeError(message)
    return {
        "curve": _check_curve(curve),
        "brush": brush,
        "radius_m": finite_real(radius_m, "radius_m"),
        "depth_m": finite_real(depth_m, "depth_m"),
        "pinch": finite_real(pinch, "pinch"),
        "strength": finite_real(strength, "strength"),
        "iterations": _check_nonneg_int(iterations, "iterations"),
        "falloff": _check_pair(falloff, "falloff"),
        "taper": _check_pair(taper, "taper"),
        "closed": bool(closed),
        "distance": distance,
        "mirror": bool(mirror),
    }


def _stroke_line(curve: ArrayLike | Data | Geometry, name: str | None, *, closed: bool) -> tuple[ArrayLike, bool]:
    if not isinstance(curve, Data | Geometry):
        if name is not None:
            message = "curve_name requires a curve set or named edge geometry"
            raise ValueError(message)
        return curve, closed
    curves = curve_schema.named_curves(curve)
    if name is None and len(curves) == 1:
        name = next(iter(curves))
    if name is None or name not in curves:
        message = f"choose curve_name from {sorted(curves)}, got {name!r}"
        raise ValueError(message)
    spec = curves[name]
    if "points" in spec:
        points = spec["points"]
        if len(points) > _CURVE_MIN_POINTS and points[0] == points[-1]:
            return points[:-1], True
        return points, closed
    path = spec["curve"]
    samples = native.curve_sample(path, None, None, None, None)["samples"]
    return [sample["point"] for sample in samples], closed or path.get("closed", False)


@register(id="stroke", point_sources=points_from("geometry"))
def stroke(  # noqa: PLR0913
    geometry: Geometry,
    *,
    curve: ArrayLike | Data | Geometry,
    curve_name: str | None = None,
    brush: Literal["crease", "pinch", "inflate", "flatten", "smooth"] = "crease",
    radius_m: float,
    depth_m: float = 0.0,
    pinch: float = 0.5,
    strength: float = 1.0,
    iterations: int = 1,
    falloff: Sequence[float] = (0.0, 1.0),
    taper: Sequence[float] = (0.0, 0.0),
    closed: bool = False,
    distance: Literal["geodesic", "euclidean"] = "geodesic",
    mirror: bool = False,
    region: str | None = None,
    pin: PinSpec | selection.Selector | Sequence[int] | Mapping[str, Any] | None = None,
    respect_stiffness: bool = True,
    transport: Literal["surface", "vertex"] = "surface",
    folds: FoldPolicySpec | Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Apply a curve-guided surface sculpt stroke with radius-bounded geodesic or Euclidean falloff.

    Give `curve` a polyline, a `surface.curve_set` or a Geometry with named edge lines. Use `curve_name` to
    choose a line when there is more than one. A points list is a polyline, a fitted curve is sampled along
    its arc, and loops stay closed. In a recipe, pass `curve=Live("guides")` to follow anchor changes.

    Projects `curve` onto `geometry` (restricted to `region` triangles when given) and evaluates one of five brushes:
    `crease` (inward groove for positive `depth_m`, outward ridge for negative, plus clamped tangential `pinch` toward
    the curve), `pinch` (pure clamped tangential pull), `inflate` (outward push along `+normal * depth_m`), `flatten`
    (toward each local projected curve point along its smooth surface normal), or `smooth` (`iterations` passes of
    normal-projected Laplacian smoothing). Defaults to `distance="geodesic"` so narrow gaps between facing sheets stay
    isolated; set `region` to act as both edit mask and geodesic propagation barrier. `taper` ramps open-curve
    endpoints smoothly from zero over `(start, end)` arc-length fractions in `[0, 0.5]`. `mirror=True` evaluates the
    X-reflected curve without doubling on `X=0`. Preserves topology, attributes, morphs, normals, and soft `rest`.
    By default `point["stiffness"]` reduces stroke weights. Set `respect_stiffness=False` to ignore it.
    See also: `sculpt.sculpt`, `shape.fair`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> out, report = stroke(g, curve=[[0, 0, 0], [0.5, 0, 0]], brush="crease", radius_m=0.6, depth_m=0.05, pinch=0.0)
    >>> bool(report["moved"] > 0 and out.point["position"][0, 2] < 0.0)
    True
    """
    line, closed = _stroke_line(curve, curve_name, closed=closed)
    spec = _build_stroke_spec(
        curve=line,
        brush=brush,
        radius_m=radius_m,
        depth_m=depth_m,
        pinch=pinch,
        strength=strength,
        iterations=iterations,
        falloff=falloff,
        taper=taper,
        closed=closed,
        distance=distance,
        mirror=mirror,
        transport=transport,
    )
    region_faces = None if region is None else selection.region_triangles(geometry, region)
    deltas, stats = native.sculpt_stroke(
        packing.selection_mesh(geometry),
        spec,
        _pin_weights(geometry, pin, respect_stiffness=respect_stiffness),
        region_faces=region_faces,
    )
    curve_length_m = float(stats["curve_length_m"])
    active_vertices = int(stats["active_vertices"])
    warnings: list[str] = []

    if not np.any(deltas):
        opts = folds or {}
        fold_report = native.folds(
            _fold_mesh(geometry),
            _fold_mesh(geometry),
            min_area_ratio=opts.get("min_area_ratio"),
            squashed=opts.get("squashed"),
        )
        warnings.append("stroke selected no free vertices" if active_vertices == 0 else "stroke moved no vertices")
        report: dict[str, Any] = {
            "moved": 0,
            "max_m": 0.0,
            "curve_length_m": curve_length_m,
            "active_vertices": active_vertices,
            "folds": fold_report,
            "warnings": warnings,
        }
        return geometry, report

    out, moved, max_m, fold_report, notes = _apply_deltas(
        geometry, deltas, transport=transport, folds=folds, warnings=warnings
    )
    if moved == 0:
        warnings.append("stroke moved no vertices")
    report = {
        "moved": moved,
        "max_m": max_m,
        "curve_length_m": curve_length_m,
        "active_vertices": active_vertices,
        "folds": fold_report,
    } | notes
    if warnings:
        report["warnings"] = warnings
    return out, report


def _seam_jump(
    geometry: Geometry,
    reference: Geometry,
    position: NDArray[Any],
    ref_rows: Mapping[int, list[int]],
    held_ids: set[int],
) -> float:
    tris = _triangles(geometry)
    if not held_ids or len(tris) == 0:
        return 0.0
    cur_ids = geometry.point["id"]
    tri_ids = cur_ids[tris]
    held_mask = np.isin(tri_ids, np.fromiter(held_ids, dtype=np.uint64, count=len(held_ids)))
    border = held_mask.any(axis=1) & (~held_mask).any(axis=1)
    if not border.any():
        return 0.0
    free_verts = np.unique(tris[border][~held_mask[border]])
    ref_pos = reference.point["position"].astype(np.float64)
    cur_pos = position.astype(np.float64)
    jumps = [
        float(np.linalg.norm(cur_pos[int(v)] - ref_pos[from_rows[0]]))
        for v in free_verts
        if (from_rows := ref_rows.get(int(cur_ids[int(v)]))) is not None
    ]
    return max(jumps, default=0.0)


def _wanted_ids(reference: Geometry, ids: Any, region: str | None) -> list[int]:
    if ids is None and region is None:
        message = "give ids or region to hold"
        raise ValueError(message)
    wanted: set[int] = set()
    if ids is not None:
        wanted.update(int(pid) for pid in packing.parse_uint64_ids(selection.point_ids(reference, ids), name="ids"))
    if region is not None:
        raw_w, _ = _raw_select(reference, region=region)
        wanted.update(int(pid) for pid in reference.point["id"][raw_w > 0.0])
    return sorted(wanted)


def _held_sources(
    arguments: Mapping[str, Any], _report: Mapping[str, Any], rows: Mapping[int, int]
) -> dict[str, set[int]]:
    wanted = _wanted_ids(arguments["reference"], arguments.get("ids"), arguments.get("region"))
    ids = set(rows.values())
    return {"geometry": ids, "reference": ids.intersection(wanted)}


@register(id="hold_points", point_sources=_held_sources)
def hold_points(
    geometry: Geometry,
    reference: Geometry,
    *,
    ids: Any = None,
    region: str | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Hold chosen points (and their `rest` coordinates, when present) where `reference` has them.

    Pass `reference=kata.At(slot, step_id)` in a recipe to freeze a subset of points at an earlier step while
    letting the rest of the geometry follow upstream changes. Reports `{requested, held, missing, seam_m}` under
    `frozen`, where `seam_m` is the largest displacement of any free vertex sharing a triangle with a held point.
    `ids` are stable point IDs or names of lines and landmarks.

    >>> from kata.core.value import Geometry
    >>> ref = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[10, 11, 12])
    >>> moved = ref.replace(point={"position": ref.point["position"] + [0, 0, 0.05]})
    >>> out, report = hold_points(moved, ref, ids=[10])
    >>> out.point["position"][0].tolist(), round(report["frozen"]["seam_m"], 4)
    ([0.0, 0.0, 0.0], 0.05)
    """
    wanted = _wanted_ids(reference, ids, region)
    cur_rows = packing.rows_by_id(geometry.point["id"])
    ref_rows = packing.rows_by_id(reference.point["id"])
    position = geometry.point["position"].copy()
    rest = geometry.point["rest"].copy() if "rest" in geometry.point and "rest" in reference.point else None

    held_ids: set[int] = set()
    missing: list[int] = []
    for pid in wanted:
        to_rows, from_rows = cur_rows.get(pid), ref_rows.get(pid)
        if to_rows is None or from_rows is None:
            missing.append(pid)
            continue
        src = from_rows[0]
        for row in to_rows:
            position[row] = reference.point["position"][src]
            if rest is not None:
                rest[row] = reference.point["rest"][src]
        held_ids.add(pid)

    seam_m = _seam_jump(geometry, reference, position, ref_rows, held_ids)
    point_changes: dict[str, Any] = {"position": position} | ({} if rest is None else {"rest": rest})
    report: dict[str, Any] = {
        "frozen": {
            "requested": len(wanted),
            "held": len(held_ids),
            "missing": missing,
            "seam_m": seam_m,
        }
    }
    if missing:
        report["warnings"] = [f"{len(missing)} frozen point(s) missing; see report['frozen']['missing']"]
    return geometry.replace(point=point_changes), report
