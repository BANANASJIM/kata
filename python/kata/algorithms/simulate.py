"""Solving for where soft bodies rest."""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry
from kata.kernels import native

MODULI = {"solid": ("soft_moduli_pa", "mu_pa", "kappa_pa"), "membrane": ("soft_moduli_n_m", "tension_n_m", "area_n_m")}
_BARY_ZERO_EPS = 1e-7
_BINDING_PARAM_KEYS = frozenset({"stiffness_n_m", "tolerance_m"})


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


@register(id="soft_state")
def soft_state(**states: Data) -> Data:
    """Bundle named results from `soft_solve` into one `start` value for a later solve.

    Pass each result under its original body name. In a recipe each argument reads a result slot.
    The bundle keeps the body metadata in `value["bodies"]` and the position and interior arrays
    under each name.

    >>> from kata.core.value import Data
    >>> saved = Data(value={"body": "a", "rest_digest": None}, arrays={"position": [[0, 0, 0]], "interior": []})
    >>> sorted(soft_state(a=saved).arrays)
    ['a/interior', 'a/position']
    """
    bodies = {}
    arrays = {}
    for name, state in states.items():
        body = state.value["body"]
        if name != body:
            msg = f"state {name!r} belongs to body {body!r}"
            raise ValueError(msg)
        bodies[name] = state.value
        for key in ("position", "interior"):
            arrays[f"{name}/{key}"] = state.arrays[key]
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
    k = float(stiffness_n_m)
    if not math.isfinite(k) or k <= 0.0:
        msg = f"{label}: stiffness_n_m must be positive and finite, got {stiffness_n_m}"
        raise ValueError(msg)
    if tolerance_m is None:
        return k, None
    tol = float(tolerance_m)
    if not math.isfinite(tol) or tol < 0.0:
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


@register(id="soft_bindings")
def soft_bindings(
    *,
    stiffness_n_m: float = 1e6,
    tolerance_m: float | None = 1e-4,
    groups: Any = None,
    **bindings: Data,
) -> tuple[Data, dict[str, Any]]:
    """Bundle `connect.bind` outputs into a recipe-native attachment `Data` for `soft_solve`.

    Pass each `connect.bind` `Data` under its driven body name. Barycentric anchors are classified into
    `point_point`, `point_edge`, and `point_triangle` attachment groups. Set `tolerance_m=None` or `0.0` for soft
    elastic attachments without penalty hardening, or override per body / connection id via `groups`.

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
        if not isinstance(data, Data) or "connections" not in data.value:
            msg = f"binding {body_name!r} must be a connect.bind Data value"
            raise TypeError(msg)
        conns = data.value["connections"]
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


def _start_payload(start: Data) -> dict[str, dict[str, Any]]:
    if not isinstance(start, Data):
        msg = "start must be one solve result or a bundle made with soft_state"
        raise TypeError(msg)
    bundled = "bodies" in start.value
    bodies = start.value["bodies"] if bundled else {start.value["body"]: start.value}
    payload = {}
    for name, metadata in bodies.items():
        prefix = f"{name}/" if bundled else ""
        payload[name] = {
            "positions_m": start.arrays[f"{prefix}position"],
            "interior_m": start.arrays[f"{prefix}interior"],
            "rest_digest": metadata["rest_digest"],
        }
    return payload


def _bindings_payload(bindings: Data) -> list[dict[str, Any]]:
    if not isinstance(bindings, Data) or "attachments" not in bindings.value:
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


@register(id="soft_solve")
def soft_solve(  # noqa: PLR0913
    *,
    bodies: Any,
    iterations: int,
    tolerance_n: float,
    contacts: Any = (),
    audit_contacts: Any = (),
    pair_friction: Any = (),
    seams: Any = (),
    attachments: Any = (),
    links: Any = (),
    gravity: Any = (0.0, 0.0, 0.0),
    solver: Any = None,
    continuation_steps: int = 1,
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

    Per-body schema (`bodies[name]`):
    - `thickness_m: float`: contact barrier offset in metres (**every body appearing in `contacts` — including solids
      and rigid bodies — requires `thickness_m > 0`**).
    - `fixed: [point_id, ...]`, `fixed_interior: [interior_idx, ...]`: hard-pinned surface point IDs or tet interior
      indices (soft bodies only for `fixed_interior`).
    - `pins: [{"points": [point_id, ...], "interior": [idx, ...], "targets": [[x, y, z], ...], "stiffness_n_m": float,
      "tolerance_m": float | None}, ...]`: per-group pins (`targets` optional, defaults to stored positions;
      `tolerance_m=0.0` or `None` is a pure soft elastic spring without penalty hardening; `tolerance_m > 0`
      hard-pins within tolerance).
    - `surface_moduli_n_m: {"tension_n_m": float, "area_n_m": float}`: solids only; adds a 2D composite membrane skin
      over surface triangles (dict with both positive keys required).
    - `bending_nm: float`: discrete-shell bending stiffness (N*m) about rest fold angles.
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
    - `attachments: [{"body", "support", "kind": "point_point"|"point_edge"|"point_triangle", "points": [NodeRef],
      "targets": [[NodeRef]], "bary": [[w]], "stiffness_n_m": float, "tolerance_m": float | None}]` (or pass a
      `soft_bindings` bundle via `bindings=`). `NodeRef` is a surface `uint64` point ID or `{"interior": idx}`.
    - `links: [{"bodies": [body_a, body_b], "a": NodeRef, "b": NodeRef, "rest_m": float, "stiffness_n_m": float,
      "tension_only": bool}]`: cross-body or same-body 1D springs/cables (pass `bodies=[name, name]` for same-body
      1D cables addressed by stable point IDs or `{"interior": idx}`).
    - `gravity: [gx, gy, gz]` in m/s^2, `start: Data` (from a prior solve or `soft_state`),
      `continuation_steps: int = 1` (incremental ramp steps from `start` to `target` for kinematic pins and moving
      rigid obstacles without inverting tets on large displacements or rotations), `threads: int`, and optional
      `solver` overrides (`near_m`, `min_gap_m`, `attempts`, `halvings`, `timeout_s`, `pin_stiffness_n_m`,
      `pin_tolerance_m`, `step_reach_m`, `continuation_steps`, `min_contact_stiffness`, `max_contact_stiffness`,
      `friction_stick_slide_threshold`, `triangle_point_enabled`, `edge_edge_enabled`).

    >>> from kata.core.value import Geometry
    >>> from kata.algorithms.simulate import soften
    >>> sheet = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> film = soften(sheet, material=dict(kind="membrane", tension_n_m=2, area_n_m=5))
    >>> posed_film = film.replace(point={"position": film.point["position"] + [0,0,.01]})
    >>> poses = {"bodies": {"film": {"fixed": [0, 1]}}, "iterations": 50, "tolerance_n": 1e-6}
    >>> first, _ = soft_solve(**poses, film=film)  # doctest: +SKIP
    >>> second, _ = soft_solve(**poses, film=posed_film, start=first["film"])  # doctest: +SKIP
    """
    for name, cfg in bodies.items():
        if isinstance(cfg, Mapping) and "volume" in cfg:
            msg = (
                f"bodies[{name!r}]['volume'] is removed; pass solid volumes via volumes= "
                "(tet_mesh, tet_volume, or soft_volumes)"
            )
            raise ValueError(msg)
    all_attachments = list(attachments)
    if bindings is not None:
        all_attachments = _bindings_payload(bindings) + all_attachments
    gravity_vec = [float(v) for v in gravity]
    if len(gravity_vec) != 3:  # noqa: PLR2004
        msg = f"gravity must be a 3-vector [gx, gy, gz]; got length {len(gravity_vec)}"
        raise ValueError(msg)
    if isinstance(continuation_steps, bool) or not isinstance(continuation_steps, int) or continuation_steps < 1:
        msg = f"continuation_steps must be a positive integer, got {continuation_steps!r}"
        raise ValueError(msg)
    settings: dict[str, Any] = {
        "bodies": bodies,
        "contacts": list(contacts),
        "audit_contacts": list(audit_contacts),
        "pair_friction": list(pair_friction),
        "seams": list(seams),
        "attachments": all_attachments,
        "links": list(links),
        "gravity": gravity_vec,
        "iterations": iterations,
        "tolerance_n": tolerance_n,
    }
    if solver is not None:
        settings["solver"] = dict(solver)
    if continuation_steps != 1 or not (isinstance(solver, Mapping) and "continuation_steps" in solver):
        settings["continuation_steps"] = int(continuation_steps)
    if start is not None and (payload := _start_payload(start)):
        settings["start"] = payload
    meshes = {name: _body(part) for name, part in parts.items()}
    native_volumes, volume_warnings = _volumes_payload(volumes, parts) if volumes is not None else ({}, [])
    solved = native.soft_solve(
        settings | ({} if threads is None else {"threads": threads}),
        meshes,
        volumes=native_volumes or None,
    )
    rested = {
        name: Data(
            value={"body": name} | {key: body[key] for key in ("volume_ratio", "peak_m", "rest_digest")},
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
