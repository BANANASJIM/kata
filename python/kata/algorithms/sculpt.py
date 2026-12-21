"""Soft selection, sculpt brushes and partial point holds."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata.core import packing, selection
from kata.core.algorithm import query, register
from kata.core.value import Geometry
from kata.kernels import native

MORPH_PREFIX = "morph/"
PIN_ATTR = "sculpt_pin"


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


def _selection_mesh(geometry: Geometry) -> dict[str, Any]:
    return {
        "positions": geometry.point["position"],
        "indices": _triangles(geometry),
        "point_ids": geometry.point["id"],
    }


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


def _check_real_float(value: Any, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(message)
    out = float(value)
    if not np.isfinite(out):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    return out


def _face_id_triangles(geometry: Geometry, faces: Any) -> list[int]:
    face_rows, _ = selection.lookup_ids(
        geometry.face["id"],
        faces,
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
        spec["extent"] = _check_real_float(extent, "extent")
    if axes is not None:
        spec["axes"] = [[float(v) for v in row] for row in axes]

    return native.soft_select(_selection_mesh(geometry), spec)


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


def _pin_weights(geometry: Geometry, pin: Any) -> NDArray[np.float32]:
    count = len(geometry.point["id"])
    free = np.ones(count, dtype=np.float32)
    if PIN_ATTR in geometry.point:
        attr = np.asarray(geometry.point[PIN_ATTR], dtype=np.float32).reshape(count)
        free *= 1.0 - np.clip(attr, 0.0, 1.0)
    if pin is None:
        return free
    if isinstance(pin, Mapping):
        scale = _check_real_float(pin.get("scale", 1.0), "pin scale")
        if "region" in pin:
            region_w, _ = _raw_select(geometry, region=str(pin["region"]))
            free *= (1.0 - np.clip(region_w * scale, 0.0, 1.0)).astype(np.float32)
            return free
        pin_ids = packing.parse_uint64_ids(pin["ids"], name="pin['ids']")
        raw_w = pin.get("weights")
        if raw_w is None:
            pin_w = np.ones(len(pin_ids), dtype=np.float32)
        else:
            if isinstance(raw_w, str | bytes | bytearray) or _contains_bool(raw_w):
                message = "pin['weights'] must be numeric, not bool"
                raise TypeError(message)
            pin_w = np.asarray(raw_w, dtype=np.float32).reshape(len(pin_ids))
    else:
        scale = 1.0
        pin_ids = packing.parse_uint64_ids(pin, name="pin")
        pin_w = np.ones(len(pin_ids), dtype=np.float32)
    rows_by_id = packing.rows_by_id(geometry.point["id"])
    for pid, w in zip(pin_ids, pin_w, strict=True):
        rows = rows_by_id.get(int(pid))
        if rows is not None:
            factor = 1.0 - float(np.clip(float(w) * scale, 0.0, 1.0))
            for row in rows:
                free[row] *= factor
    return free


@query(id="soft_select")
def soft_select(  # noqa: PLR0913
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
    pin: Any = None,
) -> dict[str, Any]:
    """Compute soft-selection weights in `[0, 1]` on a geometry, keyed by stable point ID.

    Select by one of `at` (3D point), `anchor` (`{face, barycentric}`), `landmark` (name in `whole["landmarks"]`
    using `{face, triangle, barycentric}` by stable face ID), `region` (name of `face["region/<name>"]`), `faces`
    (stable `uint64` face IDs), or none for the whole geometry. Returns `{ids, weights, mirror_share}` for vertices
    with positive weight after `pin` protection; the result passes directly to `sculpt(..., weights=...)` to freeze
    the selection on those material points.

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
    weights = weights * _pin_weights(geometry, pin)
    active = weights > 0.0
    return {
        "ids": geometry.point["id"][active].copy(),
        "weights": weights[active].astype(np.float32),
        "mirror_share": share[active].astype(np.float32),
    }


def _check_nonneg_finite(weights: NDArray[np.float32], shares: NDArray[np.float32]) -> None:
    if not (
        np.isfinite(weights).all() and (weights >= 0.0).all() and np.isfinite(shares).all() and (shares >= 0.0).all()
    ):
        message = "weights and mirror_share must be finite and non-negative"
        raise ValueError(message)


def _resolve_weights(
    geometry: Geometry,
    selection: Mapping[str, Any] | None,
    weights: Mapping[str, Any] | None,
    pin: Any,
) -> tuple[NDArray[np.float32], NDArray[np.float32], list[int]]:
    if selection is not None and weights is not None:
        message = "give selection or weights, not both"
        raise ValueError(message)
    if weights is None:
        dense_w, dense_s = _raw_select(geometry, **(dict(selection) if selection is not None else {}))
        missing: list[int] = []
    else:
        ids = packing.parse_uint64_ids(weights["ids"], name="weights['ids']")
        vals = np.asarray(weights["weights"], dtype=np.float32).reshape(len(ids))
        raw_share = weights.get("mirror_share")
        shares = (
            np.zeros(len(ids), dtype=np.float32)
            if raw_share is None
            else np.asarray(raw_share, dtype=np.float32).reshape(len(ids))
        )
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
    dense_w = dense_w * _pin_weights(geometry, pin)
    _check_nonneg_finite(dense_w, dense_s)
    return dense_w, dense_s, missing


@register(id="sculpt")
def sculpt(  # noqa: PLR0913
    geometry: Geometry,
    *,
    brush: Mapping[str, Any],
    selection: Mapping[str, Any] | None = None,
    weights: Mapping[str, Any] | None = None,
    scale: float = 1.0,
    pin: Any = None,
    transport: str = "surface",
    folds: Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Apply one sculpt brush (`grab`, `inflate`, `smooth`, or `flatten`) over weighted vertices.

    Give either `weights` (from `soft_select`, frozen by stable point ID so upstream edits keep acting on the same
    material points) or `selection` (recomputed on the current geometry; omit both for the whole geometry). `pin`
    protects vertices from moving (point IDs, `{region, scale?}`, `{ids, weights?, scale?}`, or `soft_select`
    output); `point["sculpt_pin"]`, when present, also protects vertices. Transports morphs and normals, updates
    `rest` on soft bodies, and reports folded triangles.
    See also: `shape.fair`, `surface.subd_fair`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> out, report = sculpt(g, brush={"grab": [0, 0, 0.25]})
    >>> out.point["position"][0].tolist(), report["moved"]
    ([0.0, 0.0, 0.25], 3)
    """
    scale = _check_real_float(scale, "sculpt scale")
    dense_w, dense_s, missing = _resolve_weights(geometry, selection, weights, pin)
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

    deltas = native.sculpt_brush(_selection_mesh(geometry), dense_w, dense_s, brush, scale)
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
    report = {"moved": moved, "max_m": max_m, "missing": missing, "folds": fold_report} | notes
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
        wanted.update(int(pid) for pid in packing.parse_uint64_ids(ids, name="ids"))
    if region is not None:
        raw_w, _ = _raw_select(reference, region=region)
        wanted.update(int(pid) for pid in reference.point["id"][raw_w > 0.0])
    return sorted(wanted)


@register(id="hold_points")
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
