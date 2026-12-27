"""Solving for where soft bodies rest."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Required, TypedDict

import numpy as np
from numpy.typing import NDArray

from kata.core import packing, selection
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry, Skeleton, checked_int_array
from kata.kernels import native

MODULI = {"solid": ("soft_moduli_pa", "mu_pa", "kappa_pa"), "membrane": ("soft_moduli_n_m", "tension_n_m", "area_n_m")}
_BARY_ZERO_EPS = 1e-7
_BINDING_PARAM_KEYS = frozenset({"stiffness_n_m", "tolerance_m"})
_MIN_DIAG_EDGE_M = 5e-4
_DISP_EPS_M = 1e-9
_NDIM_2D = 2
_XYZ_COLS = 3
_MAX_DIRECT_BLAME = 16
_MAX_INDIRECT_BLAME = 8
_BLAME_PAIR_BUDGET = 1_000_000


@register(id="soften")
def soften(geometry: Geometry, *, material: Any, reset: bool = False) -> Geometry:
    """Make a geometry a soft body: store its material, and its shape now as the rest shape if it has none.

    `material` is `{"kind": "membrane", "tension_n_m": float, "area_n_m": float}` (2D in-plane shear and area moduli
    in N/m), `{"kind": "solid", "mu_pa": float, "kappa_pa": float}` (3D shear and bulk moduli in Pa; pair with
    `volumes=` and optional `surface_moduli_n_m` for composite solid+membrane shells in `soft_solve`), or
    `{"kind": "rigid"}`. `reset=True` takes the current positions as a new rest shape.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> "rest" in soften(g, material={"kind":"rigid"}).point
    False
    """
    native.soft_material(material)
    if material["kind"] == "rigid":
        return geometry.replace(point={"rest": None}, whole={"soft": material})
    rest = geometry.point["position"] if reset or "rest" not in geometry.point else geometry.point["rest"]
    return geometry.replace(point={"rest": rest}, whole={"soft": material})


def _body(geometry: Geometry) -> dict[str, Any]:
    # Soft bodies cannot carry seam copies; drop corner attributes so packing keeps one row per point.
    unsplit = geometry.replace(corner={name: None for name in geometry.corner if name != "point"})
    body = packing.from_geometry(unsplit)
    faces = packing.triangle_faces(unsplit)
    body["regions"] = {
        name.removeprefix("region/"): np.flatnonzero(values[faces]).astype(np.uint32)
        for name, values in unsplit.face.items()
        if name.startswith("region/")
    }
    body["attributes"] = {key: spec for key, spec in body["attributes"].items() if not key.startswith("region/")}
    soft = geometry.whole.get("soft", {"kind": "rigid"})
    if soft["kind"] != "rigid":
        name, first, second = MODULI[soft["kind"]]
        moduli = {"values": [[soft[first], soft[second]]], "level": "part"}
        body["attributes"][name] = moduli
    return body


@query(id="measure_rest")
def measure_rest(geometry: Geometry) -> dict[str, Any]:
    """Measure rest extent and closed volume in metres and cubic metres, or explain unmeasured volume.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> measure_rest(g)["extent_m"]
    [1.0, 1.0, 0.0]
    """
    return native.measure_rest(_body(geometry))


def _check_positions(rows: NDArray[Any], name: str, count: int | None = None) -> None:
    if rows.ndim != _NDIM_2D or rows.shape[1] != _XYZ_COLS or (count is not None and len(rows) != count):
        msg = f"{name} must have shape ({count if count is not None else 'N'}, 3), got {rows.shape}"
        raise ValueError(msg)
    if rows.dtype.kind not in "iuf" or not np.isfinite(rows).all():
        msg = f"{name} must be finite numeric positions"
        raise ValueError(msg)


def _geometry_points(geometry: Geometry, label: str) -> tuple[NDArray[np.uint64], NDArray[Any]]:
    if not isinstance(geometry, Geometry):
        msg = f"{label} must be a Geometry"
        raise TypeError(msg)
    if not {"id", "position"} <= geometry.point.keys():
        msg = f"{label} needs geometry point IDs and positions"
        raise ValueError(msg)
    ids = packing.parse_uint64_ids(geometry.point["id"], name=f"{label} point IDs")
    positions = geometry.point["position"]
    _check_positions(positions, f"{label}/position", len(ids))
    return ids, positions


def _state_arrays(state: Data, name: str, metadata: Any, prefix: str = "") -> dict[str, NDArray[Any]]:
    if not isinstance(metadata, Mapping) or not {"body", "rest_digest"} <= metadata.keys():
        msg = f"state {name!r} must be a Geometry or a soft_solve result Data with body and rest_digest"
        raise TypeError(msg)
    if metadata["rest_digest"] is not None and not isinstance(metadata["rest_digest"], str):
        msg = f"state {name!r} rest_digest must be a string or None"
        raise TypeError(msg)
    if metadata["body"] != name:
        msg = f"state {name!r} belongs to body {metadata['body']!r}"
        raise ValueError(msg)
    arrays = {}
    for key in ("position", "interior"):
        if f"{prefix}{key}" not in state.arrays:
            msg = f"state {name!r} is missing the {key} array"
            raise ValueError(msg)
        arrays[key] = state.arrays[f"{prefix}{key}"]
    count = None
    if f"{prefix}id" in state.arrays:
        label = f"state {name!r} point IDs"
        ids = checked_int_array(state.arrays[f"{prefix}id"], np.dtype(np.uint64), name=label)
        if ids.ndim != 1:
            msg = f"{label} must be one-dimensional"
            raise ValueError(msg)
        arrays["id"] = ids
        count = len(ids)
    _check_positions(arrays["position"], f"{name}/position", count)
    _check_positions(arrays["interior"], f"{name}/interior")
    return arrays


@register(id="soft_state")
def soft_state(**states: Data | Geometry) -> Data:
    """Bundle solve results or current geometry positions into one `start` for a later solve.

    Use each body's solve name. A geometry supplies surface points only, in the same stable ID
    order as the target. Use a solve result for a volume with interior nodes. For moving obstacles
    read the initial geometry here and the target geometry in `soft_solve`.

    >>> from kata.core.value import Geometry
    >>> sheet = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> soft_state(wall=sheet).arrays["wall/position"].shape
    (3, 3)
    """
    bodies: dict[str, Any] = {}
    arrays: dict[str, Any] = {}
    for name, state in states.items():
        if isinstance(state, Geometry):
            ids, positions = _geometry_points(state, f"state {name!r}")
            columns = {"id": ids, "position": positions, "interior": np.empty((0, 3), dtype=np.float64)}
            digest = native.soft_rest_digest(_body(state)) if "rest" in state.point else None
            bodies[name] = {"body": name, "rest_digest": digest}
        elif isinstance(state, Data):
            columns = _state_arrays(state, name, state.value)
            bodies[name] = state.value
        else:
            msg = f"state {name!r} must be a Geometry or a soft_solve result Data"
            raise TypeError(msg)
        arrays.update({f"{name}/{key}": column for key, column in columns.items()})
    return Data(value={"bodies": bodies}, arrays=arrays)


@register(id="soft_volumes")
def soft_volumes(**volumes: Data) -> Data:
    """Bundle named `Volume` `Data` values into one `volumes` input for `soft_solve`.

    Pass each solid body's volume (`tet_mesh`, `tet_volume`, or `tet_update`) under its body name.

    >>> from kata.core.value import Data
    >>> vol = Data(
    ...     value={"kind": "volume", "surface_count": 4, "interior_count": 0, "cell_count": 1},
    ...     arrays={"cells": [[0, 1, 2, 3]]},
    ... )
    >>> sorted(soft_volumes(pad=vol).arrays)
    ['pad/cells']
    """
    bodies: dict[str, Any] = {}
    arrays: dict[str, Any] = {}
    for name, vol in volumes.items():
        if not isinstance(vol, Data) or not isinstance(vol.value, Mapping) or vol.value.get("kind") != "volume":
            msg = f"volume {name!r} must be a Volume Data (kind='volume')"
            raise TypeError(msg)
        bodies[name] = dict(vol.value)
        for key, arr in vol.arrays.items():
            arrays[f"{name}/{key}"] = arr
    return Data(value={"kind": "volume_bundle", "bodies": bodies}, arrays=arrays)


def _validate_binding_params(stiffness_n_m: float, tolerance_m: float | None, label: str) -> tuple[float, float | None]:
    k = selection.finite_real(stiffness_n_m, f"{label}: stiffness_n_m")
    if k <= 0.0:
        msg = f"{label}: stiffness_n_m must be positive and finite, got {stiffness_n_m}"
        raise ValueError(msg)
    if tolerance_m is None:
        return k, None
    tol = selection.finite_real(tolerance_m, f"{label}: tolerance_m")
    if tol < 0.0:
        msg = f"{label}: tolerance_m must be nonnegative and finite, got {tolerance_m}"
        raise ValueError(msg)
    return k, tol


def _validate_body_group_overrides(
    body_name: str,
    groups: Mapping[str, Any] | None,
    known_ids: set[str],
) -> None:
    if not groups or body_name not in groups:
        return
    cfg = groups[body_name]
    if not isinstance(cfg, Mapping):
        msg = f"groups[{body_name!r}] must be a mapping"
        raise TypeError(msg)
    if any(key in _BINDING_PARAM_KEYS for key in cfg):
        unknown = set(cfg) - _BINDING_PARAM_KEYS
        if unknown:
            msg = f"groups[{body_name!r}] has unknown keys {sorted(unknown)}"
            raise ValueError(msg)
        return
    unknown_groups = set(cfg) - known_ids
    if unknown_groups:
        msg = (
            f"groups[{body_name!r}] references unknown connection id(s) "
            f"{sorted(unknown_groups)}; known: {sorted(known_ids)}"
        )
        raise ValueError(msg)


def _group_override(
    body_name: str,
    group_id: str,
    groups: Mapping[str, Any] | None,
    default_stiffness: float,
    default_tolerance: float | None,
) -> tuple[float, float | None]:
    if not groups or body_name not in groups:
        return default_stiffness, default_tolerance
    cfg = groups[body_name]
    if not isinstance(cfg, Mapping):
        msg = f"groups[{body_name!r}] must be a mapping"
        raise TypeError(msg)
    if any(key in _BINDING_PARAM_KEYS for key in cfg):
        unknown = set(cfg) - _BINDING_PARAM_KEYS
        if unknown:
            msg = f"groups[{body_name!r}] has unknown keys {sorted(unknown)}"
            raise ValueError(msg)
        chosen: Mapping[str, Any] = cfg
    else:
        raw = cfg.get(group_id, {})
        if not isinstance(raw, Mapping):
            msg = f"groups[{body_name!r}][{group_id!r}] must be a mapping"
            raise TypeError(msg)
        unknown = set(raw) - _BINDING_PARAM_KEYS
        if unknown:
            msg = f"groups[{body_name!r}][{group_id!r}] has unknown keys {sorted(unknown)}"
            raise ValueError(msg)
        chosen = raw
    return _validate_binding_params(
        chosen.get("stiffness_n_m", default_stiffness),
        chosen.get("tolerance_m", default_tolerance),
        f"{body_name}.{group_id}",
    )


def _classify_sample(driven_id: int, sample: Mapping[str, Any]) -> tuple[str, int, list[int], list[float], float]:
    bary = [float(w) for w in sample["anchor"]["barycentric"]]
    keys = [int(k) for k in sample["keys"]]
    active = [(key, w) for key, w in zip(keys, bary, strict=True) if w > _BARY_ZERO_EPS]
    if not active:
        best = max(range(3), key=lambda i: bary[i])
        active = [(keys[best], 1.0)]
    total = sum(w for _, w in active)
    norm_keys = [key for key, _ in active]
    norm_w = [w / total for _, w in active]
    dist = abs(float(sample.get("distance", 0.0)))
    if len(active) == 1:
        return "point_point", driven_id, norm_keys, [], dist
    if len(active) == 2:  # noqa: PLR2004
        return "point_edge", driven_id, norm_keys, norm_w, dist
    return "point_triangle", driven_id, norm_keys, norm_w, dist


def _slide_vector(reference: Mapping[str, Any], field: str, pid: int) -> NDArray[np.float64]:
    values = reference.get(field)
    label = f"slide point {pid} {field}"
    if not isinstance(values, (list, tuple)) or len(values) != _XYZ_COLS:
        msg = f"{label} needs three real numbers"
        raise ValueError(msg)
    return np.asarray([selection.finite_real(value, label) for value in values], dtype=np.float64)


def _slide_sample(pid: int, sample: Mapping[str, Any]) -> tuple[list[int], list[float], float]:
    if not isinstance(sample, Mapping):
        msg = f"slide point {pid} requires a surface sample"
        raise TypeError(msg)
    reference = sample.get("landed")
    if not isinstance(reference, Mapping):
        msg = f"slide point {pid} is missing its captured surface reference"
        raise TypeError(msg)
    offset = _slide_vector(reference, "offset", pid)
    normal = _slide_vector(reference, "normal", pid)
    if not np.isclose(np.linalg.norm(normal), 1.0):
        msg = f"slide point {pid} needs a unit normal"
        raise ValueError(msg)
    keys = packing.parse_uint64_ids(sample.get("keys"), name="slide support IDs")
    bary = _slide_vector(reference, "bary", pid)
    if (
        len(np.unique(keys)) != _XYZ_COLS
        or len(keys) != _XYZ_COLS
        or np.any(bary < -_BARY_ZERO_EPS)
        or not np.isclose(bary.sum(), 1.0)
    ):
        msg = f"slide point {pid} requires an oriented triangle and barycentric coordinates"
        raise ValueError(msg)
    return keys.tolist(), bary.tolist(), float(np.dot(offset, normal))


def _slide_weights(weight: Any, count: int) -> dict[int, float] | None:
    if not isinstance(weight, (list, tuple)):
        selection.validate_unit_float(weight, "slide weight")
        return None
    ids = []
    values = []
    for item in weight:
        match item:
            case [pid, share]:
                ids.append(pid)
                values.append(share)
            case _:
                msg = "each slide weight needs a point ID and a share"
                raise ValueError(msg)
    keys = packing.parse_uint64_ids(ids, name="slide weight IDs")
    if len(np.unique(keys)) != len(keys):
        msg = "slide weights contain duplicate point IDs"
        raise ValueError(msg)
    shares = selection.parse_unit_weights(values, count, name="slide weights")
    return dict(zip(keys.tolist(), shares.tolist(), strict=True))


def _slide_groups(
    body: str, conn: Mapping[str, Any], k: float, tol: float | None
) -> tuple[list[dict[str, Any]], int, float, None]:
    if body == conn["support"] or not conn["points"]:
        msg = "slide requires a distinct support and at least one driven point"
        raise ValueError(msg)
    weight = conn.get("weight", 1.0)
    shares = _slide_weights(weight, len(conn["points"]))
    groups: dict[float, dict[str, Any]] = {}
    seen: set[int] = set()
    peak = 0.0
    count = 0
    for row in conn["points"]:
        match row:
            case [point_id, sample]:
                pid = int(packing.parse_uint64_ids([point_id], name="slide point IDs")[0])
            case _:
                msg = "each slide row requires a point ID and a surface sample"
                raise ValueError(msg)
        if pid in seen:
            msg = f"slide connection contains duplicate point ID {pid}"
            raise ValueError(msg)
        seen.add(pid)
        keys, bary, gap = _slide_sample(pid, sample)
        if shares is not None and pid not in shares:
            msg = f"slide point {pid} needs a weight"
            raise ValueError(msg)
        share = shares[pid] if shares is not None else weight
        if share == 0:
            continue
        group = groups.setdefault(
            share,
            {
                "body": body,
                "support": conn["support"],
                "kind": "slide",
                "stiffness_n_m": k * share,
                "tolerance_m": tol,
                "points": [],
                "targets": [],
                "bary": [],
                "gaps_m": [],
            },
        )
        group["points"].append(pid)
        group["targets"].append(keys)
        group["bary"].append(bary)
        group["gaps_m"].append(gap)
        peak = max(peak, abs(gap))
        count += 1
    if shares is not None and seen != set(shares):
        missing = sorted(set(shares) - seen)
        msg = f"slide weights reference point IDs absent from samples: {missing}"
        raise ValueError(msg)
    return list(groups.values()), count, peak, None


def _connection_attachments(
    body_name: str,
    conn: Mapping[str, Any],
    groups: Mapping[str, Any] | None,
    base_k: float,
    base_tol: float | None,
) -> tuple[list[dict[str, Any]], int, float, str | None]:
    group_id = str(conn["id"])
    support = str(conn["support"])
    k, tol = _group_override(body_name, group_id, groups, base_k, base_tol)
    if conn.get("kind") == "slide":
        return _slide_groups(body_name, conn, k, tol)
    if conn.get("kind", "stick") not in ("stick", "pivot"):
        msg = f"{body_name}.{group_id}: unknown connection kind {conn['kind']!r}"
        raise ValueError(msg)
    buckets: dict[str, tuple[list[int], list[list[int]], list[list[float]]]] = {
        "point_point": ([], [], []),
        "point_edge": ([], [], []),
        "point_triangle": ([], [], []),
    }
    group_max_dist = 0.0
    count = 0
    for driven_id, sample in conn["points"]:
        kind, pid, targets, weights, dist = _classify_sample(int(driven_id), sample)
        pts, tgts, barys = buckets[kind]
        pts.append(pid)
        tgts.append(targets)
        if weights:
            barys.append(weights)
        group_max_dist = max(group_max_dist, dist)
        count += 1

    warning = (
        f"{body_name} ({group_id} -> {support}): bind distance {group_max_dist:.6g} m exceeds tolerance_m {tol:.6g} m"
        if tol is not None and tol > 0.0 and group_max_dist > tol
        else None
    )
    entries: list[dict[str, Any]] = []
    for kind, (pts, tgts, barys) in buckets.items():
        if not pts:
            continue
        entry: dict[str, Any] = {
            "body": body_name,
            "support": support,
            "kind": kind,
            "points": pts,
            "targets": tgts,
            "stiffness_n_m": k,
            "tolerance_m": tol,
        }
        if barys:
            entry["bary"] = barys
        entries.append(entry)
    return entries, count, group_max_dist, warning


def _binding_connections(data: Data, body: str) -> Sequence[Mapping[str, Any]]:
    if (
        not isinstance(data, Data)
        or not isinstance(data.value, Mapping)
        or not isinstance(data.value.get("connections"), (tuple, list))
    ):
        msg = f"binding {body!r} must be a connect.bind Data value with a connections list"
        raise TypeError(msg)
    connections: Sequence[Mapping[str, Any]] = data.value["connections"]
    for index, conn in enumerate(connections):
        if not isinstance(conn, Mapping) or not isinstance(conn.get("points"), (tuple, list)):
            msg = f"binding {body!r} connection {index} needs a points list"
            raise TypeError(msg)
        for field in ("id", "support"):
            name = conn.get(field)
            if not isinstance(name, str) or not name.strip():
                msg = f"binding {body!r} connection {index} requires a non-empty {field}"
                raise ValueError(msg)
    return connections


@register(id="soft_bindings")
def soft_bindings(
    *,
    stiffness_n_m: float = 1e6,
    tolerance_m: float | None = 1e-4,
    groups: Any = None,
    **bindings: Data,
) -> tuple[Data, dict[str, Any]]:
    """Bundle `connect.bind` outputs as fixed or sliding surface attachments for `soft_solve`.

    Pass each `connect.bind` `Data` under its driven body name. Barycentric anchors are classified into
    `point_point`, `point_edge`, and `point_triangle` attachment groups. A `slide` instead keeps its captured
    signed normal gap on the moving triangle surface. Its weight scales stiffness, with zero omitting the point.
    The foot walks across shared edges and extends the last plane beyond an open rim. Use consistently wound
    support faces. Near an edge the two incident faces share the reaction. A positive `tolerance_m` limits the
    transition width and checks the gap against the active face. Set it to `None` or `0.0` for soft elastic
    attachments without penalty hardening, or override per body / connection id via `groups`.

    >>> from kata.core.value import Data
    >>> sample = {"anchor": {"face": 0, "barycentric": [0.5, 0.5, 0.0]}, "keys": [10, 11, 12], "distance": 0.0}
    >>> b = Data(value={"connections": [{"id": "seam", "support": "base", "points": [[0, sample]]}]})
    >>> bundle, report = soft_bindings(shell=b)
    >>> bundle.value["attachments"][0]["kind"], report["count"]
    ('point_edge', 1)
    """
    base_k, base_tol = _validate_binding_params(stiffness_n_m, tolerance_m, "soft_bindings")
    if groups is not None:
        if not isinstance(groups, Mapping):
            msg = "groups must be a mapping from body name to override parameters"
            raise TypeError(msg)
        unknown_bodies = set(groups) - set(bindings)
        if unknown_bodies:
            msg = f"groups references unknown binding bodies: {sorted(unknown_bodies)}"
            raise ValueError(msg)

    attachments: list[dict[str, Any]] = []
    warnings: list[str] = []
    total_count = 0
    max_distance_m = 0.0

    for body_name, data in bindings.items():
        conns = _binding_connections(data, body_name)
        _validate_body_group_overrides(body_name, groups, {str(conn["id"]) for conn in conns})
        for conn in conns:
            entries, count, dist, warning = _connection_attachments(body_name, conn, groups, base_k, base_tol)
            attachments.extend(entries)
            total_count += count
            max_distance_m = max(max_distance_m, dist)
            if warning is not None:
                warnings.append(warning)

    report = {
        "groups": len(attachments),
        "count": total_count,
        "max_distance_m": max_distance_m,
        "warnings": warnings,
    }
    return Data(value={"attachments": attachments}), report


def _start_bodies(start: Data) -> Mapping[str, Any]:
    if not isinstance(start, Data) or not isinstance(start.value, Mapping):
        msg = "start must be one solve result or a bundle made with soft_state"
        raise TypeError(msg)
    if "bodies" in start.value:
        bodies = start.value["bodies"]
        if not isinstance(bodies, Mapping):
            msg = "start['bodies'] must map body names to solve results"
            raise TypeError(msg)
        return bodies
    name = start.value.get("body")
    if not isinstance(name, str):
        msg = "start must name a body or be a bundle made with soft_state"
        raise TypeError(msg)
    return {name: start.value}


def _start_payload(start: Data, meshes: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    payload = {}
    for name, metadata in _start_bodies(start).items():
        prefix = f"{name}/" if "bodies" in start.value else ""
        columns = _state_arrays(start, name, metadata, prefix)
        if name in meshes:
            expected = meshes[name]["point_ids"]
            if len(columns["position"]) != len(expected):
                msg = f"start {name!r}/position must have shape ({len(expected)}, 3)"
                raise ValueError(msg)
            if "id" in columns and not np.array_equal(columns["id"], expected):
                msg = f"start {name!r} point IDs must match the target in order"
                raise ValueError(msg)
        payload[name] = {
            "positions_m": columns["position"],
            "interior_m": columns["interior"],
            "rest_digest": metadata["rest_digest"],
        }
    return payload


def _bindings_payload(bindings: Data) -> list[dict[str, Any]]:
    if (
        not isinstance(bindings, Data)
        or not isinstance(bindings.value, Mapping)
        or not isinstance(bindings.value.get("attachments"), (list, tuple))
    ):
        msg = "bindings must be a Data bundle made with soft_bindings"
        raise TypeError(msg)
    return list(bindings.value["attachments"])


def _unpack_volume_bundle(volumes: Data, parts: Mapping[str, Geometry]) -> dict[str, Data]:
    if not isinstance(volumes, Data):
        msg = "volumes must be a Volume Data or a bundle made with soft_volumes"
        raise TypeError(msg)
    meta = volumes.value
    if not isinstance(meta, Mapping):
        msg = "volumes must be a Volume Data (kind='volume') or a soft_volumes bundle (kind='volume_bundle')"
        raise TypeError(msg)
    kind = meta.get("kind")
    if kind == "volume_bundle":
        out: dict[str, Data] = {}
        for name, body_meta in meta["bodies"].items():
            prefix = f"{name}/"
            body_arrays = {
                key.removeprefix(prefix): arr for key, arr in volumes.arrays.items() if key.startswith(prefix)
            }
            out[name] = Data(value=body_meta, arrays=body_arrays)
        return out
    if kind == "volume":
        solid_names = [name for name, part in parts.items() if part.whole.get("soft", {}).get("kind") == "solid"]
        if len(solid_names) != 1:
            msg = "unbundled volume requires exactly one solid body in parts; bundle multiple volumes with soft_volumes"
            raise ValueError(msg)
        return {solid_names[0]: volumes}
    msg = "volumes must be a Volume Data (kind='volume') or a soft_volumes bundle (kind='volume_bundle')"
    raise ValueError(msg)


def _volumes_payload(volumes: Data, parts: Mapping[str, Geometry]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    vol_map = _unpack_volume_bundle(volumes, parts)
    payload: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for name, vol_data in vol_map.items():
        if name not in parts:
            msg = f"volume provided for unknown part {name!r}"
            raise ValueError(msg)
        packed = packing.from_volume(vol_data, parts[name])
        if len(packed["interior_rest"]) > 0 and not packed["rest_surface_matches"]:
            warnings.append(
                f"{name}: rest surface drifted from volume rest_surface_digest; run tet_update before soft_solve"
            )
        entry: dict[str, Any] = {
            "cells": packed["cells"],
            "interior_rest": packed["interior_rest"],
            "interior_position": packed["interior_position"],
            "fiber": packed["fiber"],
            "stretch": packed["stretch"],
        }
        if packed["cell_moduli_pa"] is not None:
            entry["cell_moduli_pa"] = packed["cell_moduli_pa"]
        payload[name] = entry
    return payload, warnings


def _validate_soft_solve_inputs(
    bodies: Mapping[str, Any],
    gravity: Any,
    continuation_steps: int | Literal["auto"],
    backend: str,
) -> list[float]:
    for name, cfg in bodies.items():
        if isinstance(cfg, Mapping) and "volume" in cfg:
            msg = (
                f"bodies[{name!r}]['volume'] is removed; pass solid volumes via volumes= "
                "(tet_mesh, tet_volume, or soft_volumes)"
            )
            raise ValueError(msg)
    gravity_vec = [float(v) for v in gravity]
    if len(gravity_vec) != 3:  # noqa: PLR2004
        msg = f"gravity must be a 3-vector [gx, gy, gz]; got length {len(gravity_vec)}"
        raise ValueError(msg)
    if not (
        (isinstance(continuation_steps, str) and continuation_steps == "auto")
        or (type(continuation_steps) is int and continuation_steps > 0)
    ):
        msg = f"continuation_steps must be a positive integer or 'auto', got {continuation_steps!r}"
        raise ValueError(msg)
    if backend not in ("auto", "uipc", "stark"):
        msg = f"backend must be 'auto', 'uipc', or 'stark'; got {backend!r}"
        raise ValueError(msg)
    return gravity_vec


def _has_named_selection(raw: Any) -> bool:
    return isinstance(raw, str) or (
        isinstance(raw, Sequence)
        and not isinstance(raw, bytes | bytearray)
        and any(isinstance(item, str) for item in raw)
    )


def _as_target_table(raw_targets: Any) -> NDArray[Any] | None:
    if raw_targets is None or isinstance(raw_targets, str | bytes | bytearray | Mapping):
        return None
    if isinstance(raw_targets, Sequence | np.ndarray) and len(raw_targets) == 0:
        return None
    try:
        arr = np.asarray(raw_targets)
    except ValueError:
        return None
    return arr if arr.ndim == _NDIM_2D and arr.shape[1] == _XYZ_COLS else None


def _resolve_pin_points_and_targets(
    geometry: Geometry,
    raw_pts: Any,
    raw_targets: Any,
    n_int: int,
    label: str,
) -> tuple[Any, Any]:
    if not _has_named_selection(raw_pts):
        return raw_pts, raw_targets
    arr = _as_target_table(raw_targets)
    if arr is None:
        return selection.point_ids(geometry, raw_pts, label=label, allow_face_regions=True), raw_targets
    if n_int == 0:
        ids, expanded = selection.point_ids_of(geometry, raw_pts, arr, label=label, allow_face_regions=True)
        return ids, np.asarray(expanded, dtype=np.float64).tolist()
    ids = selection.point_ids(geometry, raw_pts, label=label, allow_face_regions=True)
    if len(arr) >= len(ids):
        selection.point_ids_of(geometry, raw_pts, arr[: len(ids)], label=label, allow_face_regions=True)
    return ids, raw_targets


def _pin_target_positions(
    parts: Mapping[str, Geometry], target: Mapping[str, Any], points: list[int], *, named: bool, label: str
) -> list[list[float]]:
    if set(target) != {"geometry", "points"} or not isinstance(target.get("geometry"), str):
        msg = f"{label}: give a target geometry input name and points"
        raise ValueError(msg)
    name = target["geometry"]
    if name not in parts:
        msg = f"{label}: missing target geometry {name!r}"
        raise ValueError(msg)
    geometry = parts[name]
    label = f"{label}: target {name!r}"
    table, positions = _geometry_points(geometry, label)
    ids = selection.point_ids(geometry, target["points"], label=label, allow_face_regions=True)
    rows, _ = selection.lookup_ids(table, ids, name=label, allow_empty=False, require_unique=True)
    # A selected ID can have seam copies outside the region. Its position must be independent of row order.
    chosen = table[rows]
    copies, selected = selection.match_ids(chosen, table)
    if len(copies) > len(rows):
        conflicts = np.any(positions[selected] != positions[rows[copies]], axis=1)
        if conflicts.any():
            pid = chosen[copies[conflicts][0]]
            msg = f"{label} has conflicting positions for point ID {pid}"
            raise ValueError(msg)
    if len(rows) != len(points):
        msg = f"{label}: {len(rows)} targets for {len(points)} points"
        raise ValueError(msg)
    if named or _has_named_selection(target["points"]):
        # Regions have no pairing order. Correspond by stable ID even when the two meshes store different rows.
        order, _ = selection.lookup_ids(chosen, points, name=label, label=f"{label} region point")
        rows = rows[order]
    targets: list[list[float]] = positions[rows].tolist()
    return targets


def _resolve_soft_pin(parts: Mapping[str, Geometry], name: str, pin: Any, label: str) -> Any:
    if not isinstance(pin, Mapping):
        return pin
    entry = dict(pin)
    part = parts[name]
    raw_pts = entry.get("points")
    if raw_pts is None:
        return entry
    raw_int = entry.get("interior")
    n_int = (
        len(raw_int)
        if isinstance(raw_int, Sequence | np.ndarray) and not isinstance(raw_int, str | bytes | bytearray)
        else 0
    )
    pts_label = f"{label}['points']"
    resolved_pts, resolved_targets = _resolve_pin_points_and_targets(
        part, raw_pts, entry.get("targets"), n_int, pts_label
    )
    rows, _ = selection.lookup_ids(part.point["id"], resolved_pts, name=pts_label, label="point", allow_empty=True)
    entry["points"] = [int(pid) for pid in part.point["id"][rows].tolist()]
    if isinstance(resolved_targets, Mapping):
        if n_int:
            msg = f"{label}: geometry targets require surface pins only"
            raise ValueError(msg)
        entry["targets"] = _pin_target_positions(
            parts, resolved_targets, entry["points"], named=_has_named_selection(raw_pts), label=label
        )
    elif "targets" in entry:
        entry["targets"] = resolved_targets
    return entry


def _resolve_contact_faces(part: Geometry, raw: Any, *, label: str) -> Any:
    if not _has_named_selection(raw):
        return raw
    items = [raw] if isinstance(raw, str) else list(raw)
    found: list[int] = []
    for item in items:
        if isinstance(item, str):
            tris = selection.region_triangles(part, item)
            if len(tris) == 0:
                msg = f"{label}: region {item!r} has no faces"
                raise ValueError(msg)
            found.extend(int(tri) for tri in tris.tolist())
        elif isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
            msg = f"{label} must contain integer triangle indices or region names, got {type(item).__name__}"
            raise TypeError(msg)
        else:
            found.append(int(item))
    return list(dict.fromkeys(found))


def _bending_regions(factors: Any) -> dict[str, float]:
    if not isinstance(factors, Mapping):
        msg = "bending_regions must map region names to multipliers"
        raise TypeError(msg)
    normalized: dict[str, float] = {}
    for key, factor in factors.items():
        if (
            not isinstance(key, str)
            or not (region := key.removeprefix(selection.REGION_PREFIX))
            or region in normalized
        ):
            msg = f"bending_regions requires unique nonempty region names, got {key!r}"
            raise ValueError(msg)
        scale = selection.finite_real(factor, f"bending_regions[{key!r}]")
        if scale < 0:
            msg = f"bending_regions[{key!r}] must be nonnegative"
            raise ValueError(msg)
        normalized[region] = scale
    return normalized


def _resolve_soft_body(parts: Mapping[str, Geometry], name: str, cfg: Mapping[str, Any]) -> dict[str, Any]:
    part = parts[name]
    _geometry_points(part, f"body {name!r}")
    resolved = dict(cfg)
    if "bending_regions" in resolved:
        resolved["bending_regions"] = _bending_regions(resolved["bending_regions"])
    if "fixed" in resolved and resolved["fixed"] is not None:
        label = f"bodies[{name!r}]['fixed']"
        fixed_ids = selection.point_ids(part, resolved["fixed"], label=label, allow_face_regions=True)
        rows, _ = selection.lookup_ids(part.point["id"], fixed_ids, name=label, label="point", allow_empty=True)
        resolved["fixed"] = [int(pid) for pid in part.point["id"][rows].tolist()]
    pins = resolved.get("pins")
    if isinstance(pins, Sequence) and not isinstance(pins, str | bytes | bytearray):
        resolved["pins"] = [
            _resolve_soft_pin(parts, name, pin, f"bodies[{name!r}]['pins'][{idx}]") for idx, pin in enumerate(pins)
        ]
    for face_key in ("contact_faces", "exclude_contact_faces"):
        if face_key in resolved and resolved[face_key] is not None:
            resolved[face_key] = _resolve_contact_faces(
                part, resolved[face_key], label=f"bodies[{name!r}][{face_key!r}]"
            )
    for reg_key in ("contact_regions", "exclude_contact_regions"):
        raw_regs = resolved.get(reg_key)
        if isinstance(raw_regs, Sequence) and not isinstance(raw_regs, str | bytes | bytearray):
            resolved[reg_key] = [
                item.removeprefix(selection.REGION_PREFIX) if isinstance(item, str) else item for item in raw_regs
            ]
    return resolved


def _resolve_soft_bodies(bodies: Mapping[str, Any], parts: Mapping[str, Geometry]) -> dict[str, Any]:
    return {name: _resolve_soft_body(parts, name, cfg) if name in parts else cfg for name, cfg in bodies.items()}


class SoftSurfaceModuliSpec(TypedDict):
    """2D composite membrane skin moduli in N/m for solid bodies."""

    tension_n_m: float
    area_n_m: float


class SoftPinTarget(TypedDict):
    """A named Geometry input and the stable IDs or region to use as pin targets."""

    geometry: str
    points: str | Sequence[int | str]


class SoftPinSpec(TypedDict, total=False):
    """One pin group on a soft body."""

    points: str | Sequence[int | str]
    interior: Sequence[int]
    targets: Sequence[Sequence[float]] | SoftPinTarget
    stiffness_n_m: Required[float]
    tolerance_m: float | None


class SoftTriRestSpec(TypedDict):
    """Explicit triangle rest metric entry."""

    dm_inv: Sequence[float]
    area: float


class SoftSegmentSpec(TypedDict, total=False):
    """Explicit 1D spring/cable segment entry."""

    a: Required[int | Mapping[str, int]]
    b: Required[int | Mapping[str, int]]
    rest_m: Required[float]
    stiffness_n_m: Required[float]
    tension_only: bool


class SoftHingeSpec(TypedDict):
    """Explicit discrete-shell bending hinge entry."""

    verts: Sequence[int]
    rest_angle: float
    edge_over_height: float
    stiffness: float


class SoftBodySpec(TypedDict, total=False):
    """Per-body configuration inside `soft_solve(bodies=...)`."""

    thickness_m: float
    fixed: str | Sequence[int | str]
    fixed_interior: Sequence[int]
    pins: Sequence[SoftPinSpec]
    surface_moduli_n_m: SoftSurfaceModuliSpec
    bending_nm: float
    bending_regions: Mapping[str, float]
    density_kg_m3: float
    density_kg_m2: float
    loads_n: Mapping[str, Sequence[float]]
    guide_n_m: float
    proximal_n_m: float
    fiber: Sequence[float] | Sequence[Sequence[float]]
    stretch: float
    cell_moduli_pa: Sequence[Sequence[float]]
    tri_rest: Sequence[SoftTriRestSpec]
    segments: Sequence[SoftSegmentSpec]
    hinges: Sequence[SoftHingeSpec]
    contact_faces: str | Sequence[int | str]
    exclude_contact_faces: str | Sequence[int | str]
    contact_regions: Sequence[str]
    exclude_contact_regions: Sequence[str]


@register(id="oriented_hinges")
def oriented_hinges(geometry: Geometry, *, bending_nm: float, body: SoftBodySpec | None = None) -> Data:
    """Build a soft body Data slot with signed dihedral hinges from the current geometry.

    Each interior triangle edge gives a `SoftHingeSpec` with stable point IDs, signed rest angle
    in radians, edge length divided by effective height, and stiffness in N*m. The two incident
    triangles must be consistently wound. Point `bending_scale` and optional `body["bending_regions"]`
    multiply `bending_nm` once. Zero stiffness omits the edge.

    Supply other body settings (pins, loads, etc.) in `body`. In a recipe read this result as
    `soft_solve(bodies={"sheet": kata.Live("folds")}, ...)`. Use the rest geometry as input to
    keep a fold when posing the sheet.

    >>> from kata.core.value import Geometry
    >>> sheet = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0],[0,-1,1]], [[0,1,2],[1,0,3]])
    >>> folds = oriented_hinges(sheet, bending_nm=0.001, body={"fixed": [0, 1]})
    >>> list(folds.value["hinges"][0]["verts"])
    [0, 1, 2, 3]
    """
    if not isinstance(geometry, Geometry):
        msg = "oriented_hinges requires a Geometry"
        raise TypeError(msg)
    if not {"id", "position"} <= geometry.point.keys() or "size" not in geometry.face:
        msg = "oriented_hinges requires a polygon surface with point IDs and positions"
        raise ValueError(msg)
    _check_positions(geometry.point["position"], "position", len(geometry.point["id"]))
    cfg = {} if body is None else _unwrap_mapping(body, "body")
    unknown = set(cfg) - (SoftBodySpec.__optional_keys__ - {"hinges", "bending_nm"})
    if unknown:
        msg = f"oriented_hinges: unsupported body settings {sorted(unknown)}"
        raise ValueError(msg)
    stiffness = selection.finite_real(bending_nm, "bending_nm")
    regions = _bending_regions(cfg.pop("bending_regions", {}))
    cfg["hinges"] = native.oriented_hinges(_body(geometry), stiffness, regions)
    return Data(value=cfg)


class SoftSeamSpec(TypedDict, total=False):
    """Seam coupling between two soft bodies."""

    bodies: Required[tuple[str, str] | Sequence[str]]
    pairs: Required[Sequence[Sequence[int]]]
    stiffness: float
    tolerance: float


class SoftAttachmentSpec(TypedDict, total=False):
    """Barycentric attachment group coupling a driven body to a support body."""

    body: Required[str]
    support: Required[str]
    kind: Required[Literal["point_point", "point_edge", "point_triangle", "slide"]]
    points: Required[Sequence[int | Mapping[str, int]]]
    targets: Required[Sequence[Sequence[int | Mapping[str, int]]]]
    bary: Sequence[Sequence[float]]
    gaps_m: Sequence[float]
    stiffness_n_m: float
    tolerance_m: float | None


class SoftLinkSpec(TypedDict, total=False):
    """1D spring or tension-only cable link between two bodies (or same body)."""

    bodies: Required[tuple[str, str] | Sequence[str]]
    a: Required[int | Mapping[str, int]]
    b: Required[int | Mapping[str, int]]
    rest_m: Required[float]
    stiffness_n_m: Required[float]
    tension_only: bool


class SoftSolverSpec(TypedDict, total=False):
    """Low-level solver tuning overrides for `soft_solve(solver=...)`."""

    near_m: float
    min_gap_m: float
    attempts: int
    halvings: int
    timeout_s: float
    pin_stiffness_n_m: float
    pin_tolerance_m: float | None
    step_reach_m: float
    min_contact_stiffness: float
    max_contact_stiffness: float
    friction_stick_slide_threshold: float
    triangle_point_enabled: bool
    edge_edge_enabled: bool


type SoftBodies = Mapping[str, SoftBodySpec | Mapping[str, Any] | Data]
type SoftSeams = Sequence[SoftSeamSpec | Mapping[str, Any]]
type SoftAttachments = Sequence[SoftAttachmentSpec | Mapping[str, Any]]
type SoftLinks = Sequence[SoftLinkSpec | Mapping[str, Any]]
type SoftSolver = SoftSolverSpec | Mapping[str, Any] | None


@register(id="soft_solve")
def soft_solve(  # noqa: PLR0913
    *,
    bodies: SoftBodies,
    iterations: int,
    tolerance_n: float,
    contacts: Sequence[tuple[str, str] | Sequence[str]] = (),
    audit_contacts: Sequence[tuple[str, str] | Sequence[str]] = (),
    cross_contact_mode: Literal["strict", "ignore_rest_overlap"] = "strict",
    pair_friction: Sequence[float] = (),
    seams: SoftSeams = (),
    attachments: SoftAttachments = (),
    links: SoftLinks = (),
    gravity: Sequence[float] = (0.0, 0.0, 0.0),
    solver: SoftSolver = None,
    backend: Literal["auto", "uipc", "stark"] = "auto",
    continuation_steps: int | Literal["auto"] = "auto",
    threads: int | None = None,
    start: Data | None = None,
    bindings: Data | None = None,
    volumes: Data | None = None,
    **parts: Geometry,
) -> tuple[dict[str, Data], dict[str, Any]]:
    """Balance soft bodies (solid, membrane, composite, and 1D cable layers) in quasi-static equilibrium with contact.

    Each part passed via `**parts` has its material `kind` (`solid` with `mu_pa`/`kappa_pa`, `membrane` with
    `tension_n_m`/`area_n_m`, or `rigid`) and `rest` set by `soften`. Solid bodies take their tetrahedral mesh via
    `volumes` (one `Volume` `Data` when `parts` has one solid, or a `soft_volumes` bundle for multiple solids).

    Pass a mapping or the body `Data` from `garment_prepare_soft` for each name. In a recipe use
    `bodies={"cloth": kata.Live("cloth_cfg"), "wall": {"thickness_m": 0.001}}` to keep the loads and rest
    metrics live. `kata.At("cloth_cfg", "prep")` reads them at a particular step. A part without soft
    material is a rigid obstacle even if it has rest positions. Only requested pins enter the drift report.

    Per-body schema (`bodies[name]`):
    - `thickness_m: float`: contact barrier offset in metres (**every body appearing in `contacts` — including solids
      and rigid bodies — requires `thickness_m > 0`**).
    - `fixed: [point_id, ...]`, `fixed_interior: [interior_idx, ...]`: hard-pinned surface point IDs or tet interior
      indices (soft bodies only for `fixed_interior`).
    - `pins: [{"points": [point_id, ...], "interior": [idx, ...], "targets": [[x, y, z], ...], "stiffness_n_m": float,
      "tolerance_m": float | None}, ...]`: per-group pins (`targets` optional, defaults to stored positions;
      `tolerance_m=0.0` or `None` is a pure soft elastic spring without penalty hardening; `tolerance_m > 0`
      hard-pins within tolerance). For surface pins use `targets={"geometry":"goal","points":"rim"}` with
      `goal=kata.Live("goal")` as another geometry input. A named region on either side pairs by matching
      stable point IDs. Two explicit ID lists pair in order. Give each target ID once. All copies of
      a selected ID must have the same position. The goal need not be a simulated body.
    - `surface_moduli_n_m: {"tension_n_m": float, "area_n_m": float}`: solids only; adds a 2D composite membrane skin
      over surface triangles (dict with both positive keys required).
    - `bending_nm: float` sets discrete-shell stiffness (N*m) about signed rest angles. Each interior edge
      multiplies it by the mean of `point["bending_scale"]` at its two endpoints (default 1, zero disables bending).
      Copies of the same stable point ID share the maximum scale. Welding also takes the maximum
      across merged points. Weld seam copies before solving.
      `bending_regions` maps face region names to dimensionless multipliers applied once per incident point.
      Overlapping regions multiply together with the point field. All scales must be finite and nonnegative.
      Spatial variation requires Stark. Explicit `hinges` replace implicit bending and keep their own stiffness.
    - `density_kg_m3: float` (volume density for solids), `density_kg_m2: float` (surface density for membranes or
      composite solids with `surface_moduli_n_m`).
    - `loads_n: {"<point_id>": [fx, fy, fz]}` (stringified point IDs, required for recipe step parameters; external
      forces in N), `guide_n_m: float` (toward stored targets), `proximal_n_m: float` (regularizes free nodes
      toward `start`).
    - Solid overrides: `fiber`, `stretch: float`, `cell_moduli_pa: [[mu_pa, kappa_pa], ...]`.
    - Explicit constitutive lists (e.g. from `garment_prepare_soft`): `tri_rest: [{"dm_inv": [f64; 4], "area": f64}]`,
      `segments: [{"a": NodeRef, "b": NodeRef, "rest_m": f64, "stiffness_n_m": f64, "tension_only": bool}]` (each
      endpoint is a stable `uint64` surface point ID or `{"interior": idx}`),
      `hinges: [{"verts": [u64; 4], "rest_angle": f64, "edge_over_height": f64, "stiffness": f64}]` (stable surface
      point IDs).
    - Contact filtering: `contact_faces`, `exclude_contact_faces`, `contact_regions`, `exclude_contact_regions`.

    Top-level coupling & solver settings:
    - `contacts: [[body_a, body_b], ...]` (self-contact via `[name, name]`; every listed body needs `thickness_m > 0`),
      `audit_contacts: [[body_a, body_b], ...]`, `pair_friction: [float, ...]` (empty or 1:1 length with `contacts`).
    - `seams: [{"bodies": [body_a, body_b], "pairs": [[id_a, id_b], ...], "stiffness": float, "tolerance": float}]`.
    - `cross_contact_mode="strict"` refuses initial contact overlap. `"ignore_rest_overlap"` exempts only
      cross-body triangle pairs overlapping both at rest and at the start (rigid reference = start).
      `geometry.inherited_rest_overlaps` lists their polygon IDs and remaining crossings. `issues` and
      `crossing_free` concern all other pairs. Self contact stays strict. Audit-only pairs exert no force.
    - `attachments: [{"body", "support", "kind": "point_point"|"point_edge"|"point_triangle"|"slide",
      "points": [NodeRef],
      "targets": [[NodeRef]], "bary": [[w]], "stiffness_n_m": float, "tolerance_m": float | None}]` (or pass a
      `soft_bindings` bundle via `bindings=`). A `slide` takes oriented support triangles, barycentric
      anchors and one signed distance in `gaps_m` per point. It leaves the tangent free and couples both bodies.
      `NodeRef` is a surface `uint64` point ID or `{"interior": idx}`.
    - `links: [{"bodies": [body_a, body_b], "a": NodeRef, "b": NodeRef, "rest_m": float, "stiffness_n_m": float,
      "tension_only": bool}]`: cross-body or same-body 1D springs/cables (pass `bodies=[name, name]` for same-body
      1D cables addressed by stable point IDs or `{"interior": idx}`).
    - `gravity: [gx, gy, gz]` in m/s^2, `start: Data` (from a prior solve or `soft_state`),
      `backend: "auto" | "uipc" | "stark" = "auto"` (explicit solver backend preference; enters the step
      fingerprint and solver report), `continuation_steps="auto"` estimates a ramp from boundary
      displacement and rotation. Stark bisects failed motion steps. A positive integer fixes the step count.
      `threads: int`, and optional `solver` overrides (`near_m`, `min_gap_m`, `attempts`, `halvings`, `timeout_s`,
      `pin_stiffness_n_m`, `pin_tolerance_m`, `step_reach_m`, `min_contact_stiffness`,
      `max_contact_stiffness`, `friction_stick_slide_threshold`, `triangle_point_enabled`, `edge_edge_enabled`).

    `solver["continuation_steps"]` reports the initial schedule. `progress["bisections"]` counts subdivisions
    and `progress["target_fraction"]` identifies the target used for the returned residual if a ramp stopped early.
    The geometry report gives stable polygon IDs for crossings and distance witnesses in the listed
    part order. Pass each ID to `mesh.locate` on that part. Active contact counts are triangle pairs.

    >>> from kata.core.value import Geometry
    >>> from kata.algorithms.simulate import soften
    >>> sheet = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> film = soften(sheet, material=dict(kind="membrane", tension_n_m=2, area_n_m=5))
    >>> posed_film = film.replace(point={"position": film.point["position"] + [0,0,.01]})
    >>> poses = {"bodies": {"film": {"fixed": [0, 1]}}, "iterations": 50, "tolerance_n": 1e-6}
    >>> first, _ = soft_solve(**poses, film=film)  # doctest: +SKIP
    >>> second, _ = soft_solve(**poses, film=posed_film, start=first["film"])  # doctest: +SKIP
    """
    if not isinstance(cross_contact_mode, str) or cross_contact_mode not in {"strict", "ignore_rest_overlap"}:
        msg = "cross_contact_mode must be 'strict' or 'ignore_rest_overlap'"
        raise ValueError(msg)
    if not isinstance(bodies, Mapping):
        msg = "bodies must map body names to settings"
        raise TypeError(msg)
    configs = {name: _unwrap_mapping(cfg, f"bodies[{name!r}]") for name, cfg in bodies.items()}
    gravity_vec = _validate_soft_solve_inputs(configs, gravity, continuation_steps, backend)
    resolved_bodies = _resolve_soft_bodies(configs, parts)
    all_attachments = list(attachments)
    if bindings is not None:
        all_attachments = _bindings_payload(bindings) + all_attachments
    settings: dict[str, Any] = {
        "bodies": resolved_bodies,
        "contacts": list(contacts),
        "audit_contacts": list(audit_contacts),
        "cross_contact_mode": cross_contact_mode,
        "pair_friction": list(pair_friction),
        "seams": list(seams),
        "attachments": all_attachments,
        "links": list(links),
        "gravity": gravity_vec,
        "iterations": iterations,
        "tolerance_n": tolerance_n,
        "backend": backend,
    }
    if solver is not None:
        settings["solver"] = dict(solver)
    if continuation_steps != "auto":
        settings["continuation_steps"] = continuation_steps
    meshes = {name: _body(part) for name, part in parts.items() if name in configs}
    if start is not None and (payload := _start_payload(start, meshes)):
        settings["start"] = payload
    native_volumes, volume_warnings = _volumes_payload(volumes, parts) if volumes is not None else ({}, [])
    solved = native.soft_solve(
        settings | ({} if threads is None else {"threads": threads}),
        meshes,
        volumes=native_volumes or None,
    )
    rested = {
        name: Data(
            value={"body": name, "polygon_topology_digest": packing.polygon_topology_digest(parts[name])}
            | {key: body[key] for key in ("volume_ratio", "peak_m", "rest_digest")},
            arrays={
                "interior": np.asarray(body["interior_m"], dtype=np.float64).reshape(-1, 3),
                "id": meshes[name]["point_ids"],
                "position": np.asarray(body["positions_m"], dtype=np.float32),
            },
        )
        for name, body in solved["bodies"].items()
    }
    report = {key: item for key, item in solved.items() if key != "bodies"}
    if volume_warnings:
        report["warnings"] = volume_warnings + list(report.get("warnings", ()))
    return rested, report


def _parse_target_xyz(raw: Any, expected_len: int, label: str) -> NDArray[np.float64]:
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    _check_positions(arr, label, expected_len)
    return arr


def _parse_id_target_mapping(
    geom_ids: NDArray[np.uint64],
    mapping: Mapping[Any, Any],
    name: str,
) -> tuple[NDArray[np.intp], NDArray[np.uint64], NDArray[np.float64]]:
    if not mapping:
        msg = f"{name} must not be empty"
        raise ValueError(msg)
    raw_ids: list[int] = []
    raw_xyz: list[Any] = []
    for key, xyz in mapping.items():
        if isinstance(key, bool | np.bool_):
            msg = f"{name} keys must be integer point IDs, not bool"
            raise TypeError(msg)
        if isinstance(key, str):
            try:
                pid = int(key)
            except ValueError as err:
                msg = f"{name} key {key!r} is not an integer point ID"
                raise ValueError(msg) from err
        elif isinstance(key, int | np.integer):
            pid = int(key)
        else:
            msg = f"{name} keys must be integer point IDs, got {type(key).__name__}"
            raise TypeError(msg)
        raw_ids.append(pid)
        raw_xyz.append(xyz)
    rows, _ = selection.lookup_ids(geom_ids, raw_ids, name=name, label="point", allow_empty=False, require_unique=True)
    return rows, geom_ids[rows], _parse_target_xyz(raw_xyz, len(rows), name)


def _parse_pin_group_seq(raw: Any, label: str) -> Sequence[Any] | NDArray[Any]:
    if raw is None:
        return ()
    if isinstance(raw, str | bytes | bytearray) or not isinstance(raw, Sequence | np.ndarray):
        msg = f"{label} must be a sequence"
        raise TypeError(msg)
    if isinstance(raw, np.ndarray) and raw.ndim != 1:
        msg = f"{label} must be 1D; got shape {raw.shape}"
        raise ValueError(msg)
    return raw


def _parse_pin_groups(
    geometry: Geometry,
    geom_ids: NDArray[np.uint64],
    geom_pos: NDArray[np.float64],
    groups: Sequence[Mapping[str, Any]],
) -> tuple[NDArray[np.intp], NDArray[np.uint64], NDArray[np.float64]]:
    all_ids: list[int] = []
    all_xyz: list[NDArray[np.float64]] = []
    for idx, group in enumerate(groups):
        if not isinstance(group, Mapping):
            msg = f"pins[{idx}] must be a mapping"
            raise TypeError(msg)
        int_seq = _parse_pin_group_seq(group.get("interior"), f"pins[{idx}]['interior']")
        raw_pts = group.get("points")
        raw_targets = group.get("targets")
        if raw_pts is None:
            pts_seq: Sequence[Any] | NDArray[Any] = ()
            resolved_targets = raw_targets
        elif _has_named_selection(raw_pts):
            pts_seq, resolved_targets = _resolve_pin_points_and_targets(
                geometry, raw_pts, raw_targets, len(int_seq), f"pins[{idx}]['points']"
            )
        else:
            pts_seq = _parse_pin_group_seq(raw_pts, f"pins[{idx}]['points']")
            resolved_targets = raw_targets
        n_pts = len(pts_seq)
        n_int = len(int_seq)
        if n_pts + n_int == 0:
            msg = f"pins[{idx}] must name at least one point or interior node"
            raise ValueError(msg)
        has_targets = resolved_targets is not None and not (
            isinstance(resolved_targets, Sequence | np.ndarray)
            and not isinstance(resolved_targets, str | bytes | bytearray)
            and len(resolved_targets) == 0
        )
        parsed_targets = (
            _parse_target_xyz(resolved_targets, n_pts + n_int, f"pins[{idx}]['targets']") if has_targets else None
        )
        if n_pts == 0:
            continue
        rows, _ = selection.lookup_ids(
            geom_ids,
            pts_seq,
            name=f"pins[{idx}]['points']",
            label="point",
            allow_empty=False,
        )
        all_ids.extend(int(v) for v in geom_ids[rows])
        all_xyz.append(geom_pos[rows] if parsed_targets is None else parsed_targets[:n_pts])
    if not all_ids:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.uint64), np.empty((0, 3), dtype=np.float64)
    rows, _ = selection.lookup_ids(
        geom_ids, all_ids, name="pins", label="point", allow_empty=False, require_unique=True
    )
    return rows, geom_ids[rows], np.ascontiguousarray(np.vstack(all_xyz), dtype=np.float64)


def _flatten_ndarray_diag_pins(geometry: Geometry, pins: NDArray[Any]) -> tuple[Any, bool]:
    if pins.ndim not in (1, _NDIM_2D):
        return pins, False
    flat_arr = pins.ravel() if pins.ndim == _NDIM_2D else pins
    if flat_arr.dtype.kind == "U":
        return selection.point_ids(geometry, flat_arr.tolist(), label="pins", allow_face_regions=True), True
    if flat_arr.dtype.kind == "O":
        items = flat_arr.tolist()
        if _has_named_selection(items):
            return selection.point_ids(geometry, items, label="pins", allow_face_regions=True), True
    return flat_arr, False


def _flatten_nested_diag_pins(pins: Sequence[Any]) -> list[Any]:
    flat: list[Any] = []
    for group in pins:
        if isinstance(group, str):
            flat.append(group)
        elif isinstance(group, np.ndarray):
            if group.ndim != 1:
                msg = f"pins group must be 1D, got shape {group.shape}"
                raise ValueError(msg)
            if group.dtype.kind == "S":
                msg = "pins groups must be names or sequences of point IDs/names, not bytes"
                raise TypeError(msg)
            flat.extend(group.tolist())
        elif isinstance(group, bytes | bytearray) or not isinstance(group, Sequence):
            msg = "pins groups must be names or sequences of point IDs/names"
            raise TypeError(msg)
        else:
            flat.extend(group)
    return flat


def _flatten_diag_pin_ids(geometry: Geometry, pins: Any) -> tuple[Any, bool]:
    if isinstance(pins, str):
        return selection.point_ids(geometry, pins, label="pins", allow_face_regions=True), True
    if isinstance(pins, bytes | bytearray) or not isinstance(pins, Sequence | np.ndarray):
        msg = "pins must be a name, sequence of point IDs/names, pin groups, or an id-to-target mapping"
        raise TypeError(msg)
    if isinstance(pins, np.ndarray):
        return _flatten_ndarray_diag_pins(geometry, pins)
    has_nested = any(
        isinstance(item, Sequence | np.ndarray) and not isinstance(item, str | bytes | bytearray) for item in pins
    )
    items = _flatten_nested_diag_pins(pins) if has_nested else pins
    if _has_named_selection(items):
        return selection.point_ids(geometry, items, label="pins", allow_face_regions=True), True
    return items, False


def _resolve_targets_for_pins(
    geom_pos: NDArray[np.float64],
    rows: NDArray[np.intp],
    pin_ids: NDArray[np.uint64],
    targets: Any,
    *,
    named_pins: bool = False,
) -> NDArray[np.float64]:
    if targets is None:
        return np.ascontiguousarray(geom_pos[rows], dtype=np.float64)
    if isinstance(targets, Mapping):
        ordered = []
        for pid in pin_ids.tolist():
            if pid in targets:
                ordered.append(targets[pid])
            elif str(pid) in targets:
                ordered.append(targets[str(pid)])
            else:
                msg = f"targets mapping is missing pin point ID {pid}"
                raise ValueError(msg)
        return _parse_target_xyz(ordered, len(rows), "targets")
    if named_pins and isinstance(targets, Sequence | np.ndarray) and not isinstance(targets, str | bytes | bytearray):
        arr = np.asarray(targets, dtype=np.float64)
        if arr.ndim == _NDIM_2D and arr.shape[1] == _XYZ_COLS and len(arr) > 0:
            if len(arr) != 1 and not (arr == arr[0]).all():
                msg = (
                    "pins: a name does not say in which order its points come, so give one target for all named pins, "
                    "a mapping by point ID, or list the point IDs in the order of targets"
                )
                raise ValueError(msg)
            if len(arr) not in (1, len(rows)):
                msg = f"targets: expected 1 target or {len(rows)} targets for named pins, got {len(arr)}"
                raise ValueError(msg)
            return _parse_target_xyz(np.broadcast_to(arr[0], (len(rows), _XYZ_COLS)), len(rows), "targets")
    return _parse_target_xyz(targets, len(rows), "targets")


def _is_pin_group_sequence(pins: Any) -> bool:
    return (
        isinstance(pins, Sequence)
        and not isinstance(pins, str | bytes | bytearray)
        and bool(pins)
        and isinstance(pins[0], Mapping)
    )


def _resolve_diag_pins(
    geometry: Geometry,
    geom_ids: NDArray[np.uint64],
    geom_pos: NDArray[np.float64],
    pins: Any,
    targets: Any,
) -> tuple[NDArray[np.intp], NDArray[np.uint64], NDArray[np.float64]]:
    if pins is None and targets is None:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.uint64), np.empty((0, 3), dtype=np.float64)
    if pins is None:
        if isinstance(targets, Mapping):
            return _parse_id_target_mapping(geom_ids, targets, "targets")
        msg = "targets array requires pins"
        raise ValueError(msg)
    if isinstance(pins, Mapping) or _is_pin_group_sequence(pins):
        if targets is not None:
            msg = "pass targets either inside pins or separately, not both"
            raise ValueError(msg)
        if isinstance(pins, Mapping):
            return _parse_id_target_mapping(geom_ids, pins, "pins")
        return _parse_pin_groups(geometry, geom_ids, geom_pos, pins)
    flat_pins, named_pins = _flatten_diag_pin_ids(geometry, pins)
    rows, _ = selection.lookup_ids(
        geom_ids,
        flat_pins,
        name="pins",
        label="point",
        allow_empty=False,
        require_unique=True,
    )
    pin_ids = geom_ids[rows]
    return rows, pin_ids, _resolve_targets_for_pins(geom_pos, rows, pin_ids, targets, named_pins=named_pins)


def _resolve_live_coords(
    geometry: Geometry,
    state: Data | None,
    packed_volume: dict[str, Any] | None,
) -> tuple[
    NDArray[np.uint64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64] | None,
]:
    geom_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    if len(np.unique(geom_ids)) != len(geom_ids):
        msg = "geometry has duplicate point IDs"
        raise ValueError(msg)
    rest_surf = np.ascontiguousarray(geometry.point.get("rest", geometry.point["position"]), dtype=np.float64)
    geom_pos = np.ascontiguousarray(geometry.point["position"], dtype=np.float64)
    if not bool(np.isfinite(rest_surf).all()) or not bool(np.isfinite(geom_pos).all()):
        msg = "geometry rest and position must be finite"
        raise ValueError(msg)
    if state is None:
        live_int = None if packed_volume is None else packed_volume["interior_position"]
        return geom_ids, rest_surf, geom_pos, geom_pos, live_int
    if not isinstance(state, Data) or "id" not in state.arrays or "position" not in state.arrays:
        msg = "state must be a soft_solve result Data containing 'id' and 'position' arrays"
        raise TypeError(msg)
    state_ids = np.asarray(state.arrays["id"], dtype=np.uint64)
    state_pos = _parse_target_xyz(state.arrays["position"], len(state_ids), "state['position']")
    if len(state_ids) != len(geom_ids) or not np.array_equal(np.sort(state_ids), np.sort(geom_ids)):
        msg = "state point IDs do not match geometry point IDs"
        raise ValueError(msg)
    perm = packing.id_rows(state_ids, geom_ids)
    live_surf = np.ascontiguousarray(state_pos[perm], dtype=np.float64)
    if packed_volume is None:
        return geom_ids, rest_surf, geom_pos, live_surf, None
    if "interior" not in state.arrays:
        msg = "state is missing 'interior' array required when volume is provided"
        raise ValueError(msg)
    live_int = np.ascontiguousarray(state.arrays["interior"], dtype=np.float64).reshape(-1, 3)
    if live_int.shape != packed_volume["interior_rest"].shape:
        exp_shape = packed_volume["interior_rest"].shape
        msg = f"state interior shape {live_int.shape} does not match volume interior_rest {exp_shape}"
        raise ValueError(msg)
    if not bool(np.isfinite(live_int).all()):
        msg = "state interior positions must be finite"
        raise ValueError(msg)
    return geom_ids, rest_surf, geom_pos, live_surf, live_int


def _surface_edge_ratio_stats(
    geometry: Geometry,
    rest_surf: NDArray[np.float64],
    live_surf: NDArray[np.float64],
) -> dict[str, Any]:
    empty = {
        "edge_count": 0,
        "edge_ratio_min": None,
        "edge_ratio_p01": None,
        "edge_ratio_p99": None,
        "edge_ratio_max": None,
    }
    if "point" not in geometry.corner or "size" not in geometry.face or len(geometry.face["size"]) == 0:
        return empty
    tris = np.ascontiguousarray(packing.triangles(geometry), dtype=np.intp)
    if len(tris) == 0:
        return empty
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    unique_edges = np.unique(np.sort(edges, axis=1), axis=0)
    rest_len = np.linalg.norm(rest_surf[unique_edges[:, 1]] - rest_surf[unique_edges[:, 0]], axis=1)
    keep = rest_len >= _MIN_DIAG_EDGE_M
    if not bool(keep.any()):
        return empty
    live_len = np.linalg.norm(live_surf[unique_edges[keep, 1]] - live_surf[unique_edges[keep, 0]], axis=1)
    ratios = live_len / rest_len[keep]
    return {
        "edge_count": len(ratios),
        "edge_ratio_min": float(np.min(ratios)),
        "edge_ratio_p01": float(np.percentile(ratios, 1.0)),
        "edge_ratio_p99": float(np.percentile(ratios, 99.0)),
        "edge_ratio_max": float(np.max(ratios)),
    }


def _nearest_distances_to_centroids(
    query_pts: NDArray[np.float64],
    centroids: NDArray[np.float64],
) -> NDArray[np.float64]:
    min_sq = np.full(len(query_pts), np.inf, dtype=np.float64)
    chunk = max(1, _BLAME_PAIR_BUDGET // max(1, len(centroids)))
    for start in range(0, len(query_pts), chunk):
        stop = min(start + chunk, len(query_pts))
        diff = query_pts[start:stop, None, :] - centroids[None, :, :]
        min_sq[start:stop] = np.min(np.einsum("ijk,ijk->ij", diff, diff), axis=1)
    return np.sqrt(min_sq)


def _blame_entries(  # noqa: PLR0913
    rows: NDArray[np.intp],
    geom_ids: NDArray[np.uint64],
    surf_inc: NDArray[np.int64],
    surf_disp: NDArray[np.float64],
    dists: NDArray[np.float64] | None,
    *,
    is_pin: bool,
    limit: int,
) -> tuple[list[dict[str, Any]], list[int]]:
    entries: list[dict[str, Any]] = []
    for idx, row in enumerate(rows.tolist()):
        entries.append(
            {
                "point_id": int(geom_ids[row]),
                "incident_inverted_cells": int(surf_inc[row]),
                "displacement_m": float(surf_disp[row]),
                "distance_m": 0.0 if dists is None else float(dists[idx]),
                "is_pin": is_pin,
            }
        )
    if dists is None:
        entries.sort(key=lambda e: (-e["incident_inverted_cells"], -e["displacement_m"], e["point_id"]))
    else:
        entries.sort(key=lambda e: (e["distance_m"], -e["displacement_m"], e["point_id"]))
    blamed = entries[:limit]
    return blamed, [int(e["point_id"]) for e in blamed]


def _inverted_pin_blame(  # noqa: PLR0913
    *,
    geom_ids: NDArray[np.uint64],
    rest_surf: NDArray[np.float64],
    live_surf: NDArray[np.float64],
    all_live: NDArray[np.float64],
    cells: NDArray[np.uint32],
    inverted_cells: Sequence[int],
    pin_rows: NDArray[np.intp],
) -> tuple[list[dict[str, Any]], list[int]]:
    if not inverted_cells:
        return [], []
    n_surf = len(geom_ids)
    inv_verts = cells[np.asarray(inverted_cells, dtype=np.intp)]
    surf_inc = np.zeros(n_surf, dtype=np.int64)
    flat_surf = inv_verts[inv_verts < n_surf]
    if len(flat_surf) > 0:
        np.add.at(surf_inc, flat_surf, 1)
    surf_disp = np.linalg.norm(live_surf - rest_surf, axis=1)
    inv_centroids = all_live[inv_verts].mean(axis=1)

    if len(pin_rows) > 0:
        direct = pin_rows[surf_inc[pin_rows] > 0]
        if len(direct) > 0:
            return _blame_entries(direct, geom_ids, surf_inc, surf_disp, None, is_pin=True, limit=_MAX_DIRECT_BLAME)
        moved_pins = pin_rows[surf_disp[pin_rows] > _DISP_EPS_M]
        pool = moved_pins if len(moved_pins) > 0 else pin_rows
        dists = _nearest_distances_to_centroids(live_surf[pool], inv_centroids)
        return _blame_entries(pool, geom_ids, surf_inc, surf_disp, dists, is_pin=True, limit=_MAX_INDIRECT_BLAME)

    moved_direct = np.flatnonzero((surf_inc > 0) & (surf_disp > _DISP_EPS_M))
    direct_rows = moved_direct if len(moved_direct) > 0 else np.flatnonzero(surf_inc > 0)
    if len(direct_rows) > 0:
        return _blame_entries(direct_rows, geom_ids, surf_inc, surf_disp, None, is_pin=False, limit=_MAX_DIRECT_BLAME)

    moved_all = np.flatnonzero(surf_disp > _DISP_EPS_M)
    pool = moved_all if len(moved_all) > 0 else np.arange(n_surf, dtype=np.intp)
    dists = _nearest_distances_to_centroids(live_surf[pool], inv_centroids)
    return _blame_entries(pool, geom_ids, surf_inc, surf_disp, dists, is_pin=False, limit=_MAX_INDIRECT_BLAME)


@query(id="soft_diagnostics")
def soft_diagnostics(  # noqa: PLR0913
    geometry: Geometry,
    *,
    volume: Data | None = None,
    state: Data | None = None,
    pins: Any = None,
    targets: Any = None,
    max_inverted_cells: int = 32,
) -> dict[str, Any]:
    """Compute volumetric deformation, surface edge ratio, anchor drift and inversion preflight diagnostics.

    Compares `geometry` rest coordinates against live positions (from `state` when supplied, or from
    `geometry.point["position"]` and `volume` interior positions otherwise). When `volume` is provided,
    reports rest/live volume ratio, Jacobian `det(F)` quantiles, signed-SVD principal stretches
    (`stretch_min`/`stretch_p05` over per-cell minimum stretch and `stretch_p95`/`stretch_max` over per-cell
    maximum stretch), radius ratios, inverted cells, blamed moved pins/surface vertices and an exact
    `safe_fraction` in `[0, 1]` where linear interpolation from rest has zero inversions.

    >>> from kata.algorithms.volume import tet_volume
    >>> from kata.core.value import Geometry
    >>> box = Geometry.polygons(
    ...     [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
    ...     [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    ... )
    >>> vol, _ = tet_volume(box, cells=[[0, 1, 2, 3]])
    >>> diag = soft_diagnostics(box, volume=vol)
    >>> diag["inverted_count"], round(diag["volume_ratio"], 6), diag["safe_fraction"]
    (0, 1.0, 1.0)
    """
    if (
        isinstance(max_inverted_cells, bool | np.bool_)
        or not isinstance(max_inverted_cells, int | np.integer)
        or max_inverted_cells < 0
    ):
        msg = f"max_inverted_cells must be a non-negative integer, got {max_inverted_cells!r}"
        raise ValueError(msg)
    cap_inv = int(max_inverted_cells)

    packed = None if volume is None else packing.from_volume(volume, geometry)
    geom_ids, rest_surf, geom_pos, live_surf, live_int = _resolve_live_coords(geometry, state, packed)
    pin_rows, pin_ids, target_xyz = _resolve_diag_pins(geometry, geom_ids, geom_pos, pins, targets)

    report: dict[str, Any] = _surface_edge_ratio_stats(geometry, rest_surf, live_surf)
    if len(pin_rows) > 0:
        drifts = np.linalg.norm(live_surf[pin_rows] - target_xyz, axis=1)
        worst = int(np.argmax(drifts))
        report.update(
            {
                "pin_count": len(pin_rows),
                "anchor_drift_max_m": float(drifts[worst]),
                "anchor_drift_p95_m": float(np.percentile(drifts, 95.0)),
                "worst_pin_id": int(pin_ids[worst]),
            }
        )
    else:
        report.update(
            {
                "pin_count": 0,
                "anchor_drift_max_m": None,
                "anchor_drift_p95_m": None,
                "worst_pin_id": None,
            }
        )

    if packed is None:
        report.update(
            {
                "cell_count": None,
                "rest_volume_m3": None,
                "live_volume_m3": None,
                "volume_ratio": None,
                "rest_inverted_count": None,
                "inverted_count": None,
                "inverted_cells": None,
                "j_min": None,
                "j_p05": None,
                "j_p95": None,
                "j_max": None,
                "min_radius_ratio": None,
                "stretch_min": None,
                "stretch_p05": None,
                "stretch_p95": None,
                "stretch_max": None,
                "blamed_pins": [],
                "blamed_pin_ids": [],
                "safe_fraction": None,
                "recommended_continuation_steps": None,
                "rest_surface_matches": None,
            }
        )
        return report

    int_rest = packed["interior_rest"]
    int_live = int_rest if live_int is None else live_int
    all_rest = np.vstack([rest_surf, int_rest]) if len(int_rest) else rest_surf
    all_live = np.vstack([live_surf, int_live]) if len(int_live) else live_surf
    cells = packed["cells"]
    tet_diag = native.tet_diagnostics(all_rest, all_live, cells)
    all_inv = tet_diag["inverted_cells"]
    blamed_pins, blamed_pin_ids = _inverted_pin_blame(
        geom_ids=geom_ids,
        rest_surf=rest_surf,
        live_surf=live_surf,
        all_live=all_live,
        cells=cells,
        inverted_cells=all_inv,
        pin_rows=pin_rows,
    )
    report.update(
        {
            "cell_count": int(tet_diag["cell_count"]),
            "rest_volume_m3": float(tet_diag["rest_volume_m3"]),
            "live_volume_m3": float(tet_diag["live_volume_m3"]),
            "volume_ratio": tet_diag["volume_ratio"],
            "rest_inverted_count": int(tet_diag["rest_inverted_count"]),
            "inverted_count": int(tet_diag["inverted_count"]),
            "inverted_cells": [int(c) for c in all_inv[:cap_inv]],
            "j_min": float(tet_diag["j_min"]),
            "j_p05": float(tet_diag["j_p05"]),
            "j_p95": float(tet_diag["j_p95"]),
            "j_max": float(tet_diag["j_max"]),
            "min_radius_ratio": {
                "rest": float(tet_diag["rest_min_radius_ratio"]),
                "live": float(tet_diag["live_min_radius_ratio"]),
            },
            "stretch_min": float(tet_diag["stretch_min"]),
            "stretch_p05": float(tet_diag["stretch_p05"]),
            "stretch_p95": float(tet_diag["stretch_p95"]),
            "stretch_max": float(tet_diag["stretch_max"]),
            "blamed_pins": blamed_pins,
            "blamed_pin_ids": blamed_pin_ids,
            "safe_fraction": float(tet_diag["safe_fraction"]),
            "recommended_continuation_steps": tet_diag["recommended_continuation_steps"],
            "rest_surface_matches": bool(packed["rest_surface_matches"]),
        }
    )
    return report


def _unwrap_mapping(raw: Data | Mapping[str, Any], label: str) -> dict[str, Any]:
    if isinstance(raw, Data):
        if not isinstance(raw.value, Mapping):
            msg = f"{label} Data must wrap a mapping"
            raise TypeError(msg)
        return dict(raw.to_plain())
    if isinstance(raw, Mapping):
        return dict(raw)
    msg = f"{label} must be a Data or mapping, got {type(raw).__name__}"
    raise TypeError(msg)


@register(id="spring_settle")
def spring_settle(
    skeleton: Skeleton,
    *,
    spring_bones: Data | Mapping[str, Any],
    dt: float = 1.0 / 60.0,
    max_steps: int = 240,
    tolerance_m: float = 1e-5,
) -> tuple[Skeleton, dict[str, Any]]:
    """Let the springs of a posed skeleton come to rest: how hair, ribbons or a skirt hang in a pose that is held.

    Turn the head or the body with `rig.pose_skeleton` first. `spring_bones` are those of `rig.spring_bones`, which are
    also what is exported. `spring_swing` shows the same while it still moves. See the result with
    `kata.render(kata.posed(character, skeleton), camera)`. `skin.strand_trial` measures what gets into the body.

    Keeps the length of every bone and gives the same result each time. The report has `converged`,
    `max_displacement_m`, `displacement_m` for each spring, and `collider_contacts`.

    >>> from kata.algorithms.rig import append_chains, spring_bones
    >>> s = append_chains(chains=[[("root", [0, 1, 0]), ("c0", [0, 1, 0]), ("c1", [0.1, 1, 0])]])
    >>> springs, _ = spring_bones(chains=[["c0", "c1"]], stiffness_force=0.0, gravity_power=1.0)
    >>> posed, report = spring_settle(s, spring_bones=springs)
    >>> report["converged"], report["chains"]
    (True, 1)
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        msg = f"max_steps must be an integer >= 1, got {max_steps!r}"
        raise ValueError(msg)
    spec = {"dt": float(dt), "max_steps": int(max_steps), "tolerance_m": float(tolerance_m)}
    settled, report = native.spring_settle(
        packing.from_skeleton(skeleton), _unwrap_mapping(spring_bones, "spring_bones"), spec
    )
    return _moved(skeleton, settled), report


def _moved(skeleton: Skeleton, rig: Mapping[str, Any]) -> Skeleton:
    return Skeleton(
        skeleton.names, dict(skeleton.joint) | {key: rig[field] for key, field in packing.JOINT_FIELDS.items()}
    )


@register(id="spring_swing")
def spring_swing(  # noqa: PLR0913
    start: Skeleton,
    end: Skeleton,
    *,
    spring_bones: Data | Mapping[str, Any],
    over_s: float = 0.3,
    at_s: float | None = None,
    dt: float = 1.0 / 60.0,
) -> tuple[Skeleton, dict[str, Any]]:
    """One moment of a motion with its springs swinging behind: hair in the middle of a quick turn of the head.

    The body goes from the pose `start` to `end` in `over_s` seconds, slow at both ends and by the shorter way.
    The skeleton returned is `at_s` seconds after the start: by default when the body stops, later while the hair
    still swings on. Look at a few of them, since what tears or cuts into the body on the way is not to be seen in the
    settled pose. The springs start at rest where `start` has them.

    The report has `lag_m`, how far each spring is from where it would be without swinging.

    >>> from kata.algorithms.rig import append_chains, pose_skeleton, spring_bones
    >>> s = append_chains(chains=[[("root", [0, 1, 0]), ("c0", [0, 1, 0]), ("c1", [0.1, 1, 0])]])
    >>> springs, _ = spring_bones(chains={"lock": ["c0", "c1"]})
    >>> turned = pose_skeleton(s, turns={"root": {"axis": [0, 1, 0], "degrees": 60}})
    >>> _, report = spring_swing(s, turned, spring_bones=springs, over_s=0.2)
    >>> report["lag_m"]["lock"] > 0.01
    True
    """
    spec = {"dt": float(dt), "over_s": float(over_s), "at_s": float(over_s if at_s is None else at_s)}
    swung, report = native.spring_swing(
        packing.from_skeleton(start),
        packing.from_skeleton(end),
        _unwrap_mapping(spring_bones, "spring_bones"),
        spec,
    )
    return _moved(end, swung), report
