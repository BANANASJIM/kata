"""Soft selection, sculpt brushes and partial point holds."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata import packing
from kata.algorithm import register
from kata.kernels import native
from kata.value import Geometry

MORPH_PREFIX = "morph/"
REGION_PREFIX = "region/"
PIN_ATTR = "sculpt_pin"


def _rows_by_id(ids: NDArray[Any]) -> dict[int, list[int]]:
    table: dict[int, list[int]] = {}
    for row, pid in enumerate(ids):
        table.setdefault(int(pid), []).append(row)
    return table


def _region_mask(geometry: Geometry, region: str) -> NDArray[np.bool_]:
    key = REGION_PREFIX + region
    if key not in geometry.face:
        known = sorted(name.removeprefix(REGION_PREFIX) for name in geometry.face if name.startswith(REGION_PREFIX))
        message = f"no region {region}; regions: {known}"
        raise ValueError(message)
    return np.asarray(geometry.face[key], dtype=bool)


def _region_triangles(geometry: Geometry, region: str) -> NDArray[np.uint32]:
    mask = _region_mask(geometry, region)
    return np.flatnonzero(np.repeat(mask, geometry.face["size"].astype(np.int64) - 2)).astype(np.uint32)


def _landmark_anchor(geometry: Geometry, name: str) -> dict[str, Any]:
    landmarks = geometry.whole.get("landmarks", {})
    if name not in landmarks:
        message = f"no landmark {name}; landmarks: {sorted(landmarks)}"
        raise ValueError(message)
    face, barycentric = landmarks[name]
    return {"face": int(face), "barycentric": [float(v) for v in barycentric]}


def _selection_mesh(geometry: Geometry) -> dict[str, Any]:
    return {
        "positions": geometry.point["position"],
        "indices": packing.triangles(geometry),
        "point_ids": geometry.point["id"],
    }


def _fold_mesh(geometry: Geometry) -> dict[str, Any]:
    return {
        "positions": geometry.point["position"],
        "indices": packing.triangles(geometry),
        "morphs": {
            name.removeprefix(MORPH_PREFIX): array
            for name, array in geometry.point.items()
            if name.startswith(MORPH_PREFIX)
        },
    }


def _pin_weights(geometry: Geometry, pin: Any) -> NDArray[np.float32]:
    count = len(geometry.point["id"])
    free = np.ones(count, dtype=np.float32)
    if PIN_ATTR in geometry.point:
        attr = np.asarray(geometry.point[PIN_ATTR], dtype=np.float32).reshape(count)
        free *= 1.0 - np.clip(attr, 0.0, 1.0)
    if pin is None:
        return free
    rows_by_id = _rows_by_id(geometry.point["id"])
    if isinstance(pin, dict):
        scale = float(pin.get("scale", 1.0))
        if not np.isfinite(scale):
            message = "pin scale must be finite"
            raise ValueError(message)
        if "region" in pin:
            # Share protection across coincident seams via the single-mesh selection kernel.
            selected = soft_select(geometry, region=str(pin["region"]))
            pin_ids, pin_w = selected["ids"], selected["weights"]
        else:
            pin_ids = np.asarray(pin["ids"], dtype=np.uint64).reshape(-1)
            raw_w = pin.get("weights")
            pin_w = (
                np.ones(len(pin_ids), dtype=np.float32)
                if raw_w is None
                else np.asarray(raw_w, dtype=np.float32).reshape(len(pin_ids))
            )
    else:
        scale = 1.0
        pin_ids = np.asarray(pin, dtype=np.uint64).reshape(-1)
        pin_w = np.ones(len(pin_ids), dtype=np.float32)
    for pid, w in zip(pin_ids, pin_w, strict=True):
        rows = rows_by_id.get(int(pid))
        if rows is not None:
            factor = 1.0 - float(np.clip(float(w) * scale, 0.0, 1.0))
            for row in rows:
                free[row] *= factor
    return free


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

    Select by one of `at` (3D point), `anchor` (`{face, barycentric}`), `landmark` (name in `whole["landmarks"]`),
    `region` (name of `face["region/<name>"]`), `faces` (triangle indices), or none for the whole geometry.
    Returns `{ids, weights, mirror_share}` for vertices with positive weight after `pin` protection; the result
    passes directly to `sculpt(..., weights=...)` to freeze the selection on those material points.
    """
    sources = sum(item is not None for item in (at, anchor, landmark, region, faces))
    if sources > 1:
        message = "select by at most one of at, anchor, landmark, region or faces"
        raise ValueError(message)
    resolved_anchor = _landmark_anchor(geometry, landmark) if landmark is not None else anchor
    if region is not None:
        resolved_faces: Any = _region_triangles(geometry, region).tolist()
    elif faces is not None:
        resolved_faces = [int(f) for f in np.asarray(faces).reshape(-1)]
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
        spec["extent"] = float(extent)
    if axes is not None:
        spec["axes"] = [[float(v) for v in row] for row in axes]

    weights, share = native.soft_select(_selection_mesh(geometry), spec)
    weights = weights * _pin_weights(geometry, pin)
    active = weights > 0.0
    return {
        "ids": geometry.point["id"][active].copy(),
        "weights": weights[active].astype(np.float32),
        "mirror_share": share[active].astype(np.float32),
    }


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
        weights = soft_select(geometry, **(dict(selection) if selection is not None else {}), pin=pin)
        pin = None
    ids = np.asarray(weights["ids"], dtype=np.uint64).reshape(-1)
    vals = np.asarray(weights["weights"], dtype=np.float32).reshape(len(ids))
    raw_share = weights.get("mirror_share")
    shares = (
        np.zeros(len(ids), dtype=np.float32)
        if raw_share is None
        else np.asarray(raw_share, dtype=np.float32).reshape(len(ids))
    )

    count = len(geometry.point["id"])
    dense_w = np.zeros(count, dtype=np.float32)
    dense_s = np.zeros(count, dtype=np.float32)
    rows_by_id = _rows_by_id(geometry.point["id"])
    missing: list[int] = []
    for pid, w, s in zip(ids, vals, shares, strict=True):
        rows = rows_by_id.get(int(pid))
        if rows is None:
            missing.append(int(pid))
            continue
        for row in rows:
            dense_w[row] = float(w)
            dense_s[row] = float(s)
    if pin is not None or PIN_ATTR in geometry.point:
        dense_w = dense_w * _pin_weights(geometry, pin)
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

    >>> from kata.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> out, report = sculpt(g, brush={"grab": [0, 0, 0.25]})
    >>> out.point["position"][0].tolist(), report["moved"]
    ([0.0, 0.0, 0.25], 3)
    """
    if not np.isfinite(scale):
        message = "give a finite sculpt scale"
        raise ValueError(message)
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
        point_ids = geometry.point["id"]
        order = np.argsort(point_ids)
        point_rows = order[np.searchsorted(point_ids, mesh["point_ids"], sorter=order)]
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
    if not held_ids:
        return 0.0
    cur_ids = geometry.point["id"]
    ref_pos = reference.point["position"].astype(np.float64)
    cur_pos = position.astype(np.float64)
    seam_m = 0.0
    for tri in packing.triangles(geometry):
        tri_ids = [int(cur_ids[int(v)]) for v in tri]
        if not any(pid in held_ids for pid in tri_ids):
            continue
        for v, pid in zip(tri, tri_ids, strict=True):
            if pid not in held_ids and (from_rows := ref_rows.get(pid)) is not None:
                seam_m = max(seam_m, float(np.linalg.norm(cur_pos[int(v)] - ref_pos[from_rows[0]])))
    return seam_m


def _wanted_ids(reference: Geometry, ids: Any, region: str | None) -> list[int]:
    if ids is None and region is None:
        message = "give ids or region to hold"
        raise ValueError(message)
    wanted: set[int] = set()
    if ids is not None:
        wanted.update(int(pid) for pid in np.asarray(ids, dtype=np.uint64).reshape(-1))
    if region is not None:
        selected = soft_select(reference, region=region)
        wanted.update(int(pid) for pid in selected["ids"])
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

    >>> from kata.value import Geometry
    >>> ref = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[10, 11, 12])
    >>> moved = ref.replace(point={"position": ref.point["position"] + [0, 0, 0.05]})
    >>> out, report = hold_points(moved, ref, ids=[10])
    >>> out.point["position"][0].tolist(), round(report["frozen"]["seam_m"], 4)
    ([0.0, 0.0, 0.0], 0.05)
    """
    wanted = _wanted_ids(reference, ids, region)
    cur_rows = _rows_by_id(geometry.point["id"])
    ref_rows = _rows_by_id(reference.point["id"])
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
