"""Volumetric tetrahedral meshing, explicit volume construction, interior updates and quality queries."""

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from kata.core import packing, selection
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry
from kata.kernels import cage as cage_kernel
from kata.kernels import native, tet

_DIM = 3
_NDIM_2D = 2
_TET_VERTS = 4
_MODULI_COLS = 2
_FIBER_EPS = 1e-12
_ENCLOSE_MAX_EXPAND_ROUNDS = 6
_ENCLOSE_PAD_FRACTION = 0.25
_ON_INVERSION_MODES = frozenset({"remesh", "error", "warn"})
_TRANSFER_PAIR_BUDGET = 1_000_000


def _validate_positive(name: str, value: float) -> float:
    if isinstance(value, bool | np.bool_):
        msg = f"{name} must be a positive finite number, not bool"
        raise TypeError(msg)
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        msg = f"{name} must be positive and finite, got {value}"
        raise ValueError(msg)
    return val


def _validate_fiber(fiber: Any, n_cells: int | None) -> NDArray[np.float64]:
    arr = np.ascontiguousarray(fiber, dtype=np.float64)
    if arr.ndim == 1 and arr.shape == (_DIM,):
        if not bool(np.isfinite(arr).all()) or float(np.linalg.norm(arr)) <= _FIBER_EPS:
            msg = "fiber must be finite and nonzero"
            raise ValueError(msg)
        return arr
    if n_cells is not None and arr.ndim == 2 and arr.shape == (n_cells, _DIM):  # noqa: PLR2004
        norms = np.linalg.norm(arr, axis=1)
        if not bool(np.isfinite(arr).all()) or bool(np.any(norms <= _FIBER_EPS)):
            msg = "every per-cell fiber direction must be finite and nonzero"
            raise ValueError(msg)
        return arr
    expected = "(3,)" if n_cells is None else f"(3,) or ({n_cells}, 3)"
    msg = f"fiber must have shape {expected}; got {arr.shape}"
    raise ValueError(msg)


def _validate_cell_moduli(cell_moduli_pa: Any, n_cells: int) -> NDArray[np.float64] | None:
    if cell_moduli_pa is None:
        return None
    arr = np.ascontiguousarray(cell_moduli_pa, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (n_cells, _MODULI_COLS):  # noqa: PLR2004
        msg = f"cell_moduli_pa must have shape ({n_cells}, 2); got {arr.shape}"
        raise ValueError(msg)
    if not bool(np.isfinite(arr).all()) or bool(np.any(arr <= 0.0)):
        msg = "cell_moduli_pa entries must be positive and finite"
        raise ValueError(msg)
    return arr


def _canonical_tris(tris: NDArray[np.uint32]) -> NDArray[np.uint32]:
    arr = np.asarray(tris, dtype=np.uint32).reshape(-1, _DIM)
    if len(arr) == 0:
        return arr
    min_col = np.argmin(arr, axis=1)
    rows = np.arange(len(arr))
    rot = np.stack([arr[rows, min_col], arr[rows, (min_col + 1) % 3], arr[rows, (min_col + 2) % 3]], axis=1)
    order = np.lexsort((rot[:, 2], rot[:, 1], rot[:, 0]))
    return np.ascontiguousarray(rot[order], dtype=np.uint32)


def _check_surface_for_meshing(
    geometry: Geometry,
) -> tuple[NDArray[np.uint64], NDArray[np.float64], NDArray[np.float64], NDArray[np.uint32]]:
    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    if len(np.unique(point_ids)) != len(point_ids):
        msg = "geometry has duplicate point IDs; solid volumes require unique surface point IDs"
        raise ValueError(msg)
    rest_pos = np.ascontiguousarray(geometry.point.get("rest", geometry.point["position"]), dtype=np.float64)
    curr_pos = np.ascontiguousarray(geometry.point["position"], dtype=np.float64)
    if not bool(np.isfinite(rest_pos).all()) or not bool(np.isfinite(curr_pos).all()):
        msg = "geometry positions and rest must be finite"
        raise ValueError(msg)
    tris = np.ascontiguousarray(packing.triangles(geometry), dtype=np.uint32)
    if len(rest_pos) < _TET_VERTS or len(tris) < _TET_VERTS:
        msg = "tet_mesh requires a closed surface with at least 4 vertices and 4 triangles"
        raise ValueError(msg)
    if len(np.unique(tris)) != len(rest_pos):
        msg = (
            "geometry has isolated vertices not referenced by any face; "
            "compact active faces with mesh.extract_faces or wrap with volume.enclosing_cage"
        )
        raise ValueError(msg)
    hits = native.intersecting_faces(rest_pos.astype(np.float32), tris)["crossing"]
    if len(hits) > 0:
        msg = (
            f"surface has {len(hits)} self-intersecting triangle pair(s) (first {hits[0].tolist()}); "
            "inspect with mesh.intersecting_faces or wrap with volume.enclosing_cage"
        )
        raise ValueError(msg)
    return point_ids, rest_pos, curr_pos, tris


def _pack_volume_data(  # noqa: PLR0913
    *,
    point_ids: NDArray[np.uint64],
    tris: NDArray[np.uint32],
    surface_rest: NDArray[np.float64],
    surface_position: NDArray[np.float64],
    cells: NDArray[np.uint32],
    interior_rest: NDArray[np.float64],
    interior_position: NDArray[np.float64],
    fiber: NDArray[np.float64],
    stretch: float,
    mesher: Mapping[str, Any],
    cell_moduli_pa: NDArray[np.float64] | None = None,
) -> Data:
    arrays: dict[str, Any] = {
        "surface_point_id": point_ids,
        "surface_rest": surface_rest,
        "surface_position": surface_position,
        "cells": cells,
        "interior_rest": interior_rest,
        "interior_position": interior_position,
        "fiber": fiber,
    }
    if cell_moduli_pa is not None:
        arrays["cell_moduli_pa"] = cell_moduli_pa
    meta = {
        "kind": "volume",
        "surface_count": len(point_ids),
        "interior_count": len(interior_rest),
        "cell_count": len(cells),
        "surface_topology_digest": packing.surface_topology_digest(point_ids, tris),
        "rest_surface_digest": packing.surface_positions_digest(point_ids, surface_rest),
        "stretch": float(stretch),
        "mesher": dict(mesher),
    }
    return Data(value=meta, arrays=arrays)


def _stack_points(surface: NDArray[np.float64], interior: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.vstack([surface, interior]) if len(interior) else surface


def _transfer_cell_fields(  # noqa: PLR0913
    *,
    old_pts: NDArray[np.float64],
    old_cells: NDArray[np.uint32],
    new_pts: NDArray[np.float64],
    new_cells: NDArray[np.uint32],
    fiber: NDArray[np.float64],
    cell_moduli_pa: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    need_fiber = fiber.ndim == 2  # noqa: PLR2004
    if not need_fiber and cell_moduli_pa is None:
        return fiber, None
    old_c = old_pts[old_cells].mean(axis=1)
    new_c = new_pts[new_cells].mean(axis=1)
    nearest = np.empty(len(new_c), dtype=np.intp)
    chunk = max(1, _TRANSFER_PAIR_BUDGET // max(1, len(old_c)))
    for start in range(0, len(new_c), chunk):
        stop = min(start + chunk, len(new_c))
        diff = new_c[start:stop, None, :] - old_c[None, :, :]
        nearest[start:stop] = np.argmin(np.einsum("ijk,ijk->ij", diff, diff), axis=1)
    out_fiber = fiber
    if need_fiber:
        transferred = fiber[nearest]
        norms = np.linalg.norm(transferred, axis=1, keepdims=True)
        out_fiber = np.ascontiguousarray(transferred / np.maximum(norms, _FIBER_EPS), dtype=np.float64)
    out_moduli = None if cell_moduli_pa is None else np.ascontiguousarray(cell_moduli_pa[nearest], dtype=np.float64)
    return out_fiber, out_moduli


@register(id="tet_mesh")
def tet_mesh(  # noqa: PLR0913
    geometry: Geometry,
    *,
    max_edge_m: float | None = None,
    min_edge_m: float | None = None,
    size_factor: float = 1.0,
    optimize: bool = True,
    fiber: Any = (1.0, 0.0, 0.0),
    stretch: float = 1.0,
) -> tuple[Data, dict[str, Any]]:
    """Generate a boundary-conforming tetrahedral `Volume` `Data` inside a closed surface `geometry`.

    Accepts triangle or polygon (e.g. quad) closed manifold surfaces, including multi-shell solids with
    enclosed cavities, and rejects open, non-manifold, isolated-vertex or self-intersecting surfaces.
    When `geometry.point["position"]` differs from `geometry.point["rest"]`, interior node positions are
    updated automatically to match the posed surface.

    >>> from kata.core.value import Geometry
    >>> box = Geometry.polygons(
    ...     [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
    ...     [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    ... )
    >>> vol, report = tet_mesh(box)
    >>> vol.value["kind"], report["rest_quality"]["inverted"]
    ('volume', [])
    """
    max_e = None if max_edge_m is None else _validate_positive("max_edge_m", max_edge_m)
    min_e = None if min_edge_m is None else _validate_positive("min_edge_m", min_edge_m)
    if max_e is not None and min_e is not None and min_e > max_e:
        msg = f"min_edge_m ({min_e}) must be <= max_edge_m ({max_e})"
        raise ValueError(msg)
    factor = _validate_positive("size_factor", size_factor)
    stretch_val = _validate_positive("stretch", stretch)
    fiber_arr = _validate_fiber(fiber, None)
    point_ids, rest_pos, curr_pos, tris = _check_surface_for_meshing(geometry)

    meshed = tet.tetrahedralize(
        rest_pos,
        tris,
        max_edge_m=max_e,
        min_edge_m=min_e,
        size_factor=factor,
        optimize=optimize,
    )
    cells = np.ascontiguousarray(meshed["cells"], dtype=np.uint32)
    interior_rest = np.ascontiguousarray(meshed["interior"], dtype=np.float64).reshape(-1, _DIM)
    all_rest = _stack_points(rest_pos, interior_rest)
    rest_audit = native.tet_audit(all_rest, cells)
    if rest_audit["inverted"]:
        msg = f"mesher produced {len(rest_audit['inverted'])} inverted rest tetrahedron(s)"
        raise RuntimeError(msg)

    pose_stats: dict[str, Any] | None = None
    if not np.array_equal(curr_pos, rest_pos) and len(interior_rest) > 0:
        interior_position, pose_stats = native.tet_update(all_rest, cells, len(rest_pos), curr_pos, 32)
    else:
        interior_position = interior_rest.copy()

    mesher_meta = {
        **meshed["backend"],
        "max_edge_m": max_e,
        "min_edge_m": min_e,
        "size_factor": factor,
        "optimize": bool(optimize),
    }
    volume = _pack_volume_data(
        point_ids=point_ids,
        tris=tris,
        surface_rest=rest_pos,
        surface_position=curr_pos,
        cells=cells,
        interior_rest=interior_rest,
        interior_position=interior_position,
        fiber=fiber_arr,
        stretch=stretch_val,
        mesher=mesher_meta,
    )
    report = {
        "surface_count": len(rest_pos),
        "interior_count": len(interior_rest),
        "cell_count": len(cells),
        "rest_quality": rest_audit,
        "pose_update": pose_stats,
        "mesher": meshed["backend"],
    }
    return volume, report


def _parse_explicit_cells_and_interior(
    cells: Any,
    interior_rest: Any,
) -> tuple[NDArray[np.uint32], NDArray[np.float64]]:
    cells_arr = np.ascontiguousarray(cells)
    if (
        cells_arr.dtype.kind not in {"i", "u"}
        or cells_arr.ndim != 2  # noqa: PLR2004
        or cells_arr.shape[1] != _TET_VERTS
    ):
        msg = f"cells must be an integer array of shape (T, 4); got {cells_arr.shape} ({cells_arr.dtype})"
        raise ValueError(msg)
    if len(cells_arr) == 0 or int(cells_arr.min()) < 0:
        msg = "cells must be non-empty with nonnegative vertex indices"
        raise ValueError(msg)
    cells_u32 = np.ascontiguousarray(cells_arr, dtype=np.uint32)

    if interior_rest is None:
        return cells_u32, np.empty((0, _DIM), dtype=np.float64)
    int_rest = np.ascontiguousarray(interior_rest, dtype=np.float64)
    if int_rest.size == 0:
        return cells_u32, np.empty((0, _DIM), dtype=np.float64)
    if int_rest.ndim != 2 or int_rest.shape[1] != _DIM:  # noqa: PLR2004
        msg = f"interior_rest must have shape (M, 3); got {int_rest.shape}"
        raise ValueError(msg)
    if not bool(np.isfinite(int_rest).all()):
        msg = "interior_rest must be finite"
        raise ValueError(msg)
    return cells_u32, int_rest


def _resolve_explicit_interior_position(  # noqa: PLR0913
    *,
    all_rest: NDArray[np.float64],
    cells: NDArray[np.uint32],
    rest_pos: NDArray[np.float64],
    curr_pos: NDArray[np.float64],
    int_rest: NDArray[np.float64],
    interior_position: Any,
) -> NDArray[np.float64]:
    if interior_position is None:
        if len(int_rest) > 0 and not np.array_equal(curr_pos, rest_pos):
            int_pos, _ = native.tet_update(all_rest, cells, len(rest_pos), curr_pos, 32)
            return int_pos
        return int_rest.copy()
    int_pos = np.ascontiguousarray(interior_position, dtype=np.float64)
    if int_pos.size == 0:
        int_pos = np.empty((0, _DIM), dtype=np.float64)
    if int_pos.shape != int_rest.shape:
        msg = f"interior_position shape {int_pos.shape} must match interior_rest shape {int_rest.shape}"
        raise ValueError(msg)
    if not bool(np.isfinite(int_pos).all()):
        msg = "interior_position must be finite"
        raise ValueError(msg)
    return int_pos


@register(id="tet_volume")
def tet_volume(  # noqa: PLR0913
    geometry: Geometry,
    *,
    cells: Any,
    interior_rest: Any = None,
    interior_position: Any = None,
    fiber: Any = (1.0, 0.0, 0.0),
    stretch: float = 1.0,
    cell_moduli_pa: Any = None,
) -> tuple[Data, dict[str, Any]]:
    """Construct a validated `Volume` `Data` from explicit tetrahedral `cells` and optional interior nodes.

    Validates positive rest volume on every cell and exact oriented boundary conformance against
    `packing.triangles(geometry)`.

    >>> from kata.core.value import Geometry
    >>> box = Geometry.polygons(
    ...     [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
    ...     [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    ... )
    >>> vol, report = tet_volume(box, cells=[[0, 1, 2, 3]])
    >>> vol.value["kind"], report["cell_count"]
    ('volume', 1)
    """
    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    if len(np.unique(point_ids)) != len(point_ids):
        msg = "geometry has duplicate point IDs; solid volumes require unique surface point IDs"
        raise ValueError(msg)
    rest_pos = np.ascontiguousarray(geometry.point.get("rest", geometry.point["position"]), dtype=np.float64)
    curr_pos = np.ascontiguousarray(geometry.point["position"], dtype=np.float64)
    tris = np.ascontiguousarray(packing.triangles(geometry), dtype=np.uint32)

    cells_u32, int_rest = _parse_explicit_cells_and_interior(cells, interior_rest)
    stretch_val = _validate_positive("stretch", stretch)
    fiber_arr = _validate_fiber(fiber, len(cells_u32))
    moduli_arr = _validate_cell_moduli(cell_moduli_pa, len(cells_u32))

    all_rest = _stack_points(rest_pos, int_rest)
    rest_audit = native.tet_audit(all_rest, cells_u32)
    if rest_audit["inverted"]:
        msg = (
            f"cells contain {len(rest_audit['inverted'])} non-positive rest tetrahedron(s) "
            f"(first {rest_audit['inverted'][:8]})"
        )
        raise ValueError(msg)

    boundary = native.tet_boundary(cells_u32)
    if not np.array_equal(_canonical_tris(boundary), _canonical_tris(tris)):
        msg = "tet_volume cell boundary must match geometry triangles with outward orientation"
        raise ValueError(msg)

    int_pos = _resolve_explicit_interior_position(
        all_rest=all_rest,
        cells=cells_u32,
        rest_pos=rest_pos,
        curr_pos=curr_pos,
        int_rest=int_rest,
        interior_position=interior_position,
    )
    volume = _pack_volume_data(
        point_ids=point_ids,
        tris=tris,
        surface_rest=rest_pos,
        surface_position=curr_pos,
        cells=cells_u32,
        interior_rest=int_rest,
        interior_position=int_pos,
        fiber=fiber_arr,
        stretch=stretch_val,
        mesher={"name": "explicit"},
        cell_moduli_pa=moduli_arr,
    )
    report = {
        "surface_count": len(rest_pos),
        "interior_count": len(int_rest),
        "cell_count": len(cells_u32),
        "rest_quality": rest_audit,
    }
    return volume, report


def _remesh_rest(  # noqa: PLR0913
    *,
    new_rest: NDArray[np.float64],
    tris: NDArray[np.uint32],
    old_rest_pts: NDArray[np.float64],
    old_cells: NDArray[np.uint32],
    fiber: NDArray[np.float64],
    cell_moduli_pa: NDArray[np.float64] | None,
    mesher_cfg: Mapping[str, Any],
) -> tuple[
    NDArray[np.uint32],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64] | None,
    dict[str, Any],
    dict[str, Any],
]:
    hits = native.intersecting_faces(new_rest.astype(np.float32), tris)["crossing"]
    if len(hits) > 0:
        msg = (
            f"cannot remesh self-intersecting rest surface ({len(hits)} crossing triangle pair(s)); "
            "inspect with mesh.intersecting_faces or wrap with volume.enclosing_cage"
        )
        raise ValueError(msg)
    max_e = mesher_cfg.get("max_edge_m")
    min_e = mesher_cfg.get("min_edge_m")
    factor = float(mesher_cfg.get("size_factor", 1.0))
    opt = bool(mesher_cfg.get("optimize", True))
    meshed = tet.tetrahedralize(new_rest, tris, max_edge_m=max_e, min_edge_m=min_e, size_factor=factor, optimize=opt)
    new_cells = np.ascontiguousarray(meshed["cells"], dtype=np.uint32)
    new_int = np.ascontiguousarray(meshed["interior"], dtype=np.float64).reshape(-1, _DIM)
    new_all = _stack_points(new_rest, new_int)
    audit = native.tet_audit(new_all, new_cells)
    new_fiber, new_moduli = _transfer_cell_fields(
        old_pts=old_rest_pts,
        old_cells=old_cells,
        new_pts=new_all,
        new_cells=new_cells,
        fiber=fiber,
        cell_moduli_pa=cell_moduli_pa,
    )
    stats = {
        "stage": "remesh",
        "pcg_iters": 0,
        "untangle_iters": 0,
        "inverted": len(audit["inverted"]),
        "min_radius_ratio": audit["min_radius_ratio"],
        "max_shift_m": 0.0,
        "boundary_locked": True,
    }
    mesher_meta = {
        **meshed["backend"],
        "max_edge_m": max_e,
        "min_edge_m": min_e,
        "size_factor": factor,
        "optimize": opt,
    }
    return new_cells, new_int, new_fiber, new_moduli, stats, mesher_meta


def _noop_stats(inverted: int, min_radius_ratio: float) -> dict[str, Any]:
    return {
        "stage": "none",
        "pcg_iters": 0,
        "untangle_iters": 0,
        "inverted": inverted,
        "min_radius_ratio": min_radius_ratio,
        "max_shift_m": 0.0,
        "boundary_locked": True,
    }


def _update_rest_state(  # noqa: PLR0913
    *,
    old_surf_rest: NDArray[np.float64],
    new_rest: NDArray[np.float64],
    tris: NDArray[np.uint32],
    cells: NDArray[np.uint32],
    int_rest: NDArray[np.float64],
    fiber: NDArray[np.float64],
    cell_moduli: NDArray[np.float64] | None,
    mesher_meta: Mapping[str, Any],
    untangle_iters: int,
    on_inversion: str,
) -> tuple[
    NDArray[np.uint32],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64] | None,
    Mapping[str, Any],
    dict[str, Any],
    bool,
    list[str],
]:
    if np.array_equal(new_rest, old_surf_rest):
        audit = native.tet_audit(_stack_points(new_rest, int_rest), cells)
        return (
            cells,
            int_rest,
            fiber,
            cell_moduli,
            mesher_meta,
            _noop_stats(len(audit["inverted"]), audit["min_radius_ratio"]),
            False,
            [],
        )
    old_all_rest = _stack_points(old_surf_rest, int_rest)
    next_int, rest_stats = native.tet_update(old_all_rest, cells, len(new_rest), new_rest, untangle_iters)
    if rest_stats["inverted"] == 0:
        return cells, next_int, fiber, cell_moduli, mesher_meta, rest_stats, False, []
    if on_inversion == "error":
        msg = f"tet_update left {rest_stats['inverted']} inverted rest cell(s)"
        raise ValueError(msg)
    if on_inversion == "remesh":
        r_cells, r_int, r_fiber, r_mod, r_stats, r_meta = _remesh_rest(
            new_rest=new_rest,
            tris=tris,
            old_rest_pts=old_all_rest,
            old_cells=cells,
            fiber=fiber,
            cell_moduli_pa=cell_moduli,
            mesher_cfg=mesher_meta,
        )
        return r_cells, r_int, r_fiber, r_mod, r_meta, r_stats, True, []
    return (
        cells,
        next_int,
        fiber,
        cell_moduli,
        mesher_meta,
        rest_stats,
        False,
        [f"tet_update left {rest_stats['inverted']} inverted rest cell(s)"],
    )


def _update_pose_state(  # noqa: PLR0913
    *,
    new_rest: NDArray[np.float64],
    new_pos: NDArray[np.float64],
    cells: NDArray[np.uint32],
    int_rest: NDArray[np.float64],
    rest_stats: Mapping[str, Any],
    untangle_iters: int,
    on_inversion: str,
) -> tuple[NDArray[np.float64], dict[str, Any], list[str]]:
    if np.array_equal(new_pos, new_rest):
        return (
            int_rest.copy(),
            _noop_stats(int(rest_stats["inverted"]), float(rest_stats["min_radius_ratio"])),
            [],
        )
    if int(rest_stats["inverted"]) > 0:
        audit = native.tet_audit(_stack_points(new_pos, int_rest), cells)
        skipped_stats = {
            "stage": "skipped",
            "pcg_iters": 0,
            "untangle_iters": 0,
            "inverted": len(audit["inverted"]),
            "min_radius_ratio": audit["min_radius_ratio"],
            "max_shift_m": 0.0,
            "boundary_locked": True,
        }
        return (
            int_rest.copy(),
            skipped_stats,
            ["tet_update skipped pose interior solve because rest shape has inverted cell(s)"],
        )
    new_all_rest = _stack_points(new_rest, int_rest)
    int_pos, pose_stats = native.tet_update(new_all_rest, cells, len(new_rest), new_pos, untangle_iters)
    if pose_stats["inverted"] == 0:
        return int_pos, pose_stats, []
    if on_inversion == "error":
        msg = f"tet_update left {pose_stats['inverted']} inverted posed cell(s)"
        raise ValueError(msg)
    return int_pos, pose_stats, [f"tet_update left {pose_stats['inverted']} inverted posed cell(s)"]


@register(id="tet_update")
def tet_update(
    volume: Data,
    geometry: Geometry,
    *,
    untangle_iters: int = 32,
    on_inversion: Literal["remesh", "error", "warn"] = "remesh",
) -> tuple[Data, dict[str, Any]]:
    """Propagate surface rest and pose edits on `geometry` into a `Volume` `Data`'s interior nodes.

    Rest edits run Stage 1 (3D P1 FEM harmonic solve), Stage 2 (Garanzha-Kaporin barrier untangling if
    inverted), and optionally Stage 3 (`on_inversion='remesh'`) remesh + cell-field transfer. Pose
    edits always solve directly from the updated `(rest, interior_rest)` to `position` with zero drift.

    >>> from kata.algorithms.volume import tet_volume
    >>> from kata.core.value import Geometry
    >>> box = Geometry.polygons(
    ...     [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
    ...     [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    ... )
    >>> cells = [[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]]
    >>> vol, _ = tet_volume(box, cells=cells, interior_rest=[[0.025, 0.025, 0.025]])
    >>> scaled = box.replace(point={"position": box.point["position"] * 2.0})
    >>> updated, report = tet_update(vol, scaled)
    >>> report["rest"]["stage"], round(float(updated.arrays["interior_rest"][0, 0]), 4)
    ('harmonic', 0.05)
    """
    if on_inversion not in _ON_INVERSION_MODES:
        msg = f"unknown on_inversion {on_inversion!r}; expected 'remesh', 'error' or 'warn'"
        raise ValueError(msg)
    if untangle_iters < 0:
        msg = f"untangle_iters must be nonnegative, got {untangle_iters}"
        raise ValueError(msg)

    packed = packing.from_volume(volume, geometry)
    old_surf_rest = packed["surface_rest"]
    if old_surf_rest is None:
        msg = "volume Data is missing 'surface_rest' array required for tet_update"
        raise ValueError(msg)

    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    tris = np.ascontiguousarray(packing.triangles(geometry), dtype=np.uint32)
    new_rest = np.ascontiguousarray(geometry.point.get("rest", geometry.point["position"]), dtype=np.float64)
    new_pos = np.ascontiguousarray(geometry.point["position"], dtype=np.float64)

    cells, int_rest, fiber, cell_moduli, mesher_meta, rest_stats, remeshed, rest_warns = _update_rest_state(
        old_surf_rest=old_surf_rest,
        new_rest=new_rest,
        tris=tris,
        cells=packed["cells"],
        int_rest=packed["interior_rest"],
        fiber=packed["fiber"],
        cell_moduli=packed["cell_moduli_pa"],
        mesher_meta=dict(volume.value.get("mesher", {})),
        untangle_iters=untangle_iters,
        on_inversion=on_inversion,
    )
    int_pos, pose_stats, pose_warns = _update_pose_state(
        new_rest=new_rest,
        new_pos=new_pos,
        cells=cells,
        int_rest=int_rest,
        rest_stats=rest_stats,
        untangle_iters=untangle_iters,
        on_inversion=on_inversion,
    )
    updated = _pack_volume_data(
        point_ids=point_ids,
        tris=tris,
        surface_rest=new_rest,
        surface_position=new_pos,
        cells=cells,
        interior_rest=int_rest,
        interior_position=int_pos,
        fiber=fiber,
        stretch=packed["stretch"],
        mesher=mesher_meta,
        cell_moduli_pa=cell_moduli,
    )
    report = {
        "rest": rest_stats,
        "pose": pose_stats,
        "remeshed": remeshed,
        "warnings": rest_warns + pose_warns,
    }
    return updated, report


@query(id="tet_quality")
def tet_quality(volume: Data, geometry: Geometry | None = None) -> dict[str, Any]:
    """Audit rest and current-pose tetrahedral quality metrics for a `Volume` `Data`.

    When `geometry` is provided, checks topology conformance, aligns surface IDs, and reports whether
    `geometry`'s rest surface still matches the volume's stored `rest_surface_digest`.

    >>> from kata.algorithms.volume import tet_volume
    >>> from kata.core.value import Geometry
    >>> box = Geometry.polygons(
    ...     [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
    ...     [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    ... )
    >>> vol, _ = tet_volume(box, cells=[[0, 1, 2, 3]])
    >>> tet_quality(vol)["rest"]["inverted"]
    []
    """
    if not isinstance(volume, Data) or not isinstance(volume.value, Mapping) or volume.value.get("kind") != "volume":
        msg = "tet_quality requires a volume Data (kind='volume')"
        raise ValueError(msg)
    if geometry is not None:
        packed = packing.from_volume(volume, geometry)
        surf_rest = np.ascontiguousarray(geometry.point.get("rest", geometry.point["position"]), dtype=np.float64)
        surf_pos = np.ascontiguousarray(geometry.point["position"], dtype=np.float64)
        cells = packed["cells"]
        int_rest = packed["interior_rest"]
        int_pos = packed["interior_position"]
        rest_matches = bool(packed["rest_surface_matches"])
    else:
        if "surface_rest" not in volume.arrays or "surface_position" not in volume.arrays:
            msg = "volume Data is missing 'surface_rest' or 'surface_position'; pass geometry explicitly"
            raise ValueError(msg)
        surf_rest = np.ascontiguousarray(volume.arrays["surface_rest"], dtype=np.float64)
        surf_pos = np.ascontiguousarray(volume.arrays["surface_position"], dtype=np.float64)
        cells = np.ascontiguousarray(volume.arrays["cells"], dtype=np.uint32)
        int_rest = np.ascontiguousarray(volume.arrays["interior_rest"], dtype=np.float64).reshape(-1, _DIM)
        int_pos = np.ascontiguousarray(volume.arrays["interior_position"], dtype=np.float64).reshape(-1, _DIM)
        rest_matches = True

    return {
        "surface_count": len(surf_rest),
        "interior_count": len(int_rest),
        "cell_count": len(cells),
        "rest": native.tet_audit(_stack_points(surf_rest, int_rest), cells),
        "position": native.tet_audit(_stack_points(surf_pos, int_pos), cells),
        "rest_surface_matches": rest_matches,
    }


def _validate_modulus_pair(name: str, value: Any) -> tuple[float, float]:
    if isinstance(value, str | bytes | bytearray | Mapping):
        msg = f"{name} must be a 2-element sequence [mu_pa, kappa_pa]"
        raise TypeError(msg)
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or len(value) != _MODULI_COLS:
            msg = f"{name} must have length 2 [mu_pa, kappa_pa]; got shape {value.shape}"
            raise ValueError(msg)
        items: list[Any] = value.tolist()
    elif isinstance(value, Sequence):
        if len(value) != _MODULI_COLS:
            msg = f"{name} must have length 2 [mu_pa, kappa_pa]; got length {len(value)}"
            raise ValueError(msg)
        items = list(value)
    else:
        msg = f"{name} must be a 2-element sequence [mu_pa, kappa_pa]"
        raise TypeError(msg)
    return _validate_positive(f"{name}[0]", items[0]), _validate_positive(f"{name}[1]", items[1])


def _flatten_ndarray_pin_ids(geometry: Geometry, pins: NDArray[Any]) -> Any:
    if pins.ndim not in (1, _NDIM_2D):
        return pins
    flat_arr = pins.ravel() if pins.ndim == _NDIM_2D else pins
    if flat_arr.dtype.kind == "U":
        return selection.point_ids(geometry, flat_arr.tolist(), label="pins", allow_face_regions=True)
    if flat_arr.dtype.kind == "O":
        items = flat_arr.tolist()
        if any(isinstance(item, str) for item in items):
            return selection.point_ids(geometry, items, label="pins", allow_face_regions=True)
    return flat_arr


def _flatten_nested_pin_groups(pins: Sequence[Any]) -> list[Any]:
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
        elif isinstance(group, bytes | bytearray | Mapping) or not isinstance(group, Sequence):
            msg = "pins groups must be names or sequences of point IDs/names"
            raise TypeError(msg)
        else:
            flat.extend(group)
    return flat


def _flatten_pin_ids(geometry: Geometry, pins: Any) -> Any:
    if isinstance(pins, str):
        return selection.point_ids(geometry, pins, label="pins", allow_face_regions=True)
    if isinstance(pins, bool | np.bool_ | bytes | bytearray | Mapping):
        msg = "pins must be a non-empty name, sequence of point IDs/names, or groups of point IDs/names"
        raise TypeError(msg)
    if isinstance(pins, np.ndarray):
        return _flatten_ndarray_pin_ids(geometry, pins)
    if not isinstance(pins, Sequence):
        msg = "pins must be a non-empty name, sequence of point IDs/names, or groups of point IDs/names"
        raise TypeError(msg)
    has_nested = any(
        isinstance(item, Sequence | np.ndarray) and not isinstance(item, str | bytes | bytearray) for item in pins
    )
    items = _flatten_nested_pin_groups(pins) if has_nested else pins
    return selection.point_ids(geometry, items, label="pins", allow_face_regions=True)


@register(id="moduli_from_pins")
def moduli_from_pins(  # noqa: PLR0913
    volume: Data,
    geometry: Geometry,
    *,
    pins: Any,
    pin_moduli_pa: Sequence[float],
    core_moduli_pa: Sequence[float],
    transition_m: float,
) -> tuple[Data, dict[str, Any]]:
    """Assign spatially varying per-tetrahedron moduli transitioning smoothly from pinned boundary nodes.

    Computes shortest-path distance along tetrahedral mesh edges from `pins` (a flat sequence of surface
    point IDs or nested groups of surface point IDs), applies a C1 smoothstep ramp over `transition_m`
    metres, and linearly blends `[mu_pa, kappa_pa]` from `pin_moduli_pa` at pins to `core_moduli_pa` in
    the interior. Returns a new `Volume` `Data` carrying `cell_moduli_pa` plus summary statistics.

    >>> from kata.algorithms.volume import tet_volume
    >>> from kata.core.value import Geometry
    >>> box = Geometry.polygons(
    ...     [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
    ...     [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    ... )
    >>> vol, _ = tet_volume(box, cells=[[0, 1, 2, 3]])
    >>> graded, report = moduli_from_pins(
    ...     vol,
    ...     box,
    ...     pins=[0, 1, 2],
    ...     pin_moduli_pa=[10000.0, 30000.0],
    ...     core_moduli_pa=[2000.0, 6000.0],
    ...     transition_m=0.05,
    ... )
    >>> graded.arrays["cell_moduli_pa"].shape, report["pin_count"], report["pinned_tets"]
    ((1, 2), 3, 1)
    """
    pin_pair = _validate_modulus_pair("pin_moduli_pa", pin_moduli_pa)
    core_pair = _validate_modulus_pair("core_moduli_pa", core_moduli_pa)
    width_m = _validate_positive("transition_m", transition_m)

    packed = packing.from_volume(volume, geometry)
    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    pin_rows, _ = selection.lookup_ids(
        point_ids,
        _flatten_pin_ids(geometry, pins),
        name="pins",
        label="point",
        allow_empty=False,
    )
    unique_pin_rows = np.unique(pin_rows).astype(np.uint32)

    geom_rest = np.ascontiguousarray(geometry.point.get("rest", geometry.point["position"]), dtype=np.float64)
    geom_pos = np.ascontiguousarray(geometry.point["position"], dtype=np.float64)
    surf_rest = packed["surface_rest"] if packed["surface_rest"] is not None else geom_rest
    surf_pos = packed["surface_position"] if packed["surface_position"] is not None else geom_pos
    cells = packed["cells"]
    int_rest = packed["interior_rest"]
    int_pos = packed["interior_position"]
    all_rest = _stack_points(surf_rest, int_rest)

    cell_moduli, stats = native.tet_moduli_from_pins(
        all_rest,
        cells,
        unique_pin_rows,
        pin_moduli_pa=pin_pair,
        core_moduli_pa=core_pair,
        transition_m=width_m,
    )
    tris = np.ascontiguousarray(packing.triangles(geometry), dtype=np.uint32)
    out = _pack_volume_data(
        point_ids=point_ids,
        tris=tris,
        surface_rest=surf_rest,
        surface_position=surf_pos,
        cells=cells,
        interior_rest=int_rest,
        interior_position=int_pos,
        fiber=packed["fiber"],
        stretch=packed["stretch"],
        mesher=dict(volume.value.get("mesher", {})),
        cell_moduli_pa=np.ascontiguousarray(cell_moduli, dtype=np.float64),
    )
    return out, stats


def _select_by_region(
    geometry: Geometry,
    positions: NDArray[np.float64],
    all_tris: NDArray[np.uint32],
    tri_faces: NDArray[np.intp],
    region: str,
) -> tuple[NDArray[np.uint32], NDArray[np.float64]]:
    face_mask = selection.region_face_mask(geometry, region)
    if not bool(face_mask.any()):
        msg = f"region {region!r} selects no faces"
        raise ValueError(msg)
    sel_tris = all_tris[face_mask[tri_faces]]
    return sel_tris, positions[np.unique(sel_tris.ravel())]


def _select_by_faces(
    geometry: Geometry,
    positions: NDArray[np.float64],
    all_tris: NDArray[np.uint32],
    tri_faces: NDArray[np.intp],
    faces: str | Sequence[int] | NDArray[np.uint64],
) -> tuple[NDArray[np.uint32], NDArray[np.float64]]:
    wanted = selection.face_ids(geometry, faces)
    face_rows, _ = selection.lookup_ids(geometry.face["id"], wanted, name="faces", label="face", allow_empty=False)
    face_mask = np.zeros(len(geometry.face["size"]), dtype=bool)
    face_mask[face_rows] = True
    sel_tris = all_tris[face_mask[tri_faces]]
    return sel_tris, positions[np.unique(sel_tris.ravel())]


def _select_by_ids(
    geometry: Geometry,
    positions: NDArray[np.float64],
    all_tris: NDArray[np.uint32],
    tri_faces: NDArray[np.intp],
    ids: str | Sequence[int] | NDArray[np.uint64],
) -> tuple[NDArray[np.uint32], NDArray[np.float64]]:
    wanted = selection.point_ids(geometry, ids)
    point_rows, _ = selection.lookup_ids(geometry.point["id"], wanted, name="ids", label="point", allow_empty=False)
    point_mask = np.zeros(len(positions), dtype=bool)
    point_mask[point_rows] = True
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    face_mask = np.asarray(np.logical_or.reduceat(point_mask[geometry.corner["point"]], starts), dtype=bool)
    if not bool(face_mask.any()):
        msg = "selected ids do not belong to any face"
        raise ValueError(msg)
    sel_tris = all_tris[face_mask[tri_faces]]
    return sel_tris, positions[np.unique(point_rows)]


def _select_enclosing_surface(
    geometry: Geometry,
    *,
    ids: str | Sequence[int] | NDArray[np.uint64] | None,
    region: str | None,
    faces: str | Sequence[int] | NDArray[np.uint64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.uint32], NDArray[np.float64]]:
    if sum(item is not None for item in (ids, region, faces)) > 1:
        msg = "pass at most one of ids, region, and faces"
        raise ValueError(msg)
    if "point" not in geometry.corner or "size" not in geometry.face or len(geometry.face["size"]) == 0:
        msg = "enclosing_cage requires a geometry with at least one face"
        raise ValueError(msg)
    positions = np.ascontiguousarray(geometry.point["position"], dtype=np.float64)
    if not bool(np.isfinite(positions).all()):
        msg = "geometry positions must be finite"
        raise ValueError(msg)

    all_tris = np.ascontiguousarray(packing.triangles(geometry), dtype=np.uint32)
    tri_faces = packing.triangle_faces(geometry)
    if region is not None:
        sel_tris, target_pts = _select_by_region(geometry, positions, all_tris, tri_faces, region)
    elif faces is not None:
        sel_tris, target_pts = _select_by_faces(geometry, positions, all_tris, tri_faces, faces)
    elif ids is not None:
        sel_tris, target_pts = _select_by_ids(geometry, positions, all_tris, tri_faces, ids)
    else:
        sel_tris, target_pts = all_tris, positions[np.unique(all_tris.ravel())]
    return positions, sel_tris, target_pts


def _query_enclosure(
    shell_verts: NDArray[np.float64],
    shell_tris: NDArray[np.uint32],
    query_points: NDArray[np.float64],
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    mesh = {"positions": np.ascontiguousarray(shell_verts, dtype=np.float32), "indices": shell_tris}
    face_idx = np.arange(len(shell_tris), dtype=np.uint32)
    hits = native.closest_points(mesh, np.ascontiguousarray(query_points, dtype=np.float32).tolist(), face_idx.tolist())
    closest_tri = np.asarray(hits["triangle"], dtype=np.intp)
    signed = np.asarray(hits["signed_distance"], dtype=np.float64)
    return closest_tri, signed


def _build_component_cage(  # noqa: PLR0913
    comp_pos: NDArray[np.float64],
    comp_tris: NDArray[np.uint32],
    *,
    outer_m: float,
    inner_m: float,
    smooth_iters: int,
    target_edge: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.uint32]]:
    faired_v, shell_t, raw_v = cage_kernel.build_component_shell(
        comp_pos,
        comp_tris,
        outer_margin_m=outer_m,
        inner_margin_m=inner_m,
        smooth_iters=smooth_iters,
    )
    chosen_v = faired_v
    if smooth_iters > 0:
        faired_t = cage_kernel.ensure_outward_winding(faired_v, shell_t)
        faired_hits = native.intersecting_faces(np.ascontiguousarray(faired_v, dtype=np.float32), faired_t)["crossing"]
        faired_flipped = cage_kernel.signed_volume(faired_v, shell_t) <= 0.0
        if len(faired_hits) > 0 or faired_flipped:
            raw_t = cage_kernel.ensure_outward_winding(raw_v, shell_t)
            raw_hits = native.intersecting_faces(np.ascontiguousarray(raw_v, dtype=np.float32), raw_t)["crossing"]
            if len(raw_hits) == 0 and cage_kernel.signed_volume(raw_v, raw_t) > 0.0:
                chosen_v = raw_v
    shell_t = cage_kernel.ensure_outward_winding(chosen_v, shell_t)
    if target_edge is not None:
        chosen_v, shell_t = cage_kernel.refine_edges(chosen_v, shell_t, target_edge)
    min_pad = _ENCLOSE_PAD_FRACTION * min(outer_m, inner_m)
    for _ in range(_ENCLOSE_MAX_EXPAND_ROUNDS):
        closest_tri, signed = _query_enclosure(chosen_v, shell_t, comp_pos)
        chosen_v, changed = cage_kernel.expand_for_enclosure(chosen_v, shell_t, closest_tri, signed, min_pad)
        if not changed:
            break
    return chosen_v, shell_t


def _enclosing_receipt(
    cage_verts: NDArray[np.float64],
    cage_tris: NDArray[np.uint32],
    target_pts: NDArray[np.float64],
) -> dict[str, Any]:
    open_edges, nonmanifold_edges = cage_kernel.shell_edge_stats(cage_tris)
    watertight = open_edges == 0 and nonmanifold_edges == 0
    _, signed = _query_enclosure(cage_verts, cage_tris, target_pts)
    enclosed_points = int((np.isfinite(signed) & (signed < 0.0)).sum())
    total_selected = len(target_pts)
    coverage = float(enclosed_points / total_selected) if total_selected > 0 else 0.0
    clearances = -signed
    min_clearance = float(np.min(clearances)) if len(clearances) > 0 and bool(np.isfinite(clearances).all()) else 0.0

    warnings: list[str] = []
    if open_edges > 0:
        warnings.append(f"enclosing_cage shell has {open_edges} open edge(s)")
    if nonmanifold_edges > 0:
        warnings.append(f"enclosing_cage shell has {nonmanifold_edges} non-manifold edge(s)")
    if enclosed_points < total_selected:
        warnings.append(f"enclosing_cage enclosed {enclosed_points}/{total_selected} selected points")
    crossings = native.intersecting_faces(np.ascontiguousarray(cage_verts, dtype=np.float32), cage_tris)["crossing"]
    if len(crossings) > 0:
        warnings.append(f"enclosing_cage shell has {len(crossings)} self-intersecting triangle pair(s)")

    receipt: dict[str, Any] = {
        "points": len(cage_verts),
        "faces": len(cage_tris),
        "open_edges": open_edges,
        "enclosed_points": enclosed_points,
        "total_selected_points": total_selected,
        "coverage": coverage,
        "min_clearance_m": min_clearance,
        "watertight": watertight,
    }
    if warnings:
        receipt["warnings"] = warnings
    return receipt


@register(id="enclosing_cage")
def enclosing_cage(  # noqa: PLR0913
    geometry: Geometry,
    *,
    ids: str | Sequence[int] | NDArray[np.uint64] | None = None,
    region: str | None = None,
    faces: str | Sequence[int] | NDArray[np.uint64] | None = None,
    outer_margin_m: float = 0.008,
    inner_margin_m: float = 0.008,
    smooth_iters: int = 2,
    target_edge_m: float | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Construct a watertight outward-oriented enclosing surface shell around a geometry or sub-surface.

    Selects all faces or at most one of `ids`, `region`, or `faces`. Closed components are offset outward by
    `outer_margin_m`; open surface patches are thickened into watertight slabs (`+outer_margin_m` outer sheet,
    `-inner_margin_m` inner sheet, flared rims, and outward boundary stitch walls). Optionally applies light
    Taubin fairing (`smooth_iters`) and conformal edge refinement (`target_edge_m`) while verifying strict
    enclosure so the result can be passed directly into `tet_mesh` and `cage_bind`.

    >>> from kata.core.value import Geometry
    >>> patch = Geometry.polygons(
    ...     [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.0, 0.1, 0.0]],
    ...     [[0, 1, 2, 3]],
    ...     4,
    ... )
    >>> cage, report = enclosing_cage(patch, outer_margin_m=0.01, inner_margin_m=0.01)
    >>> report["watertight"], report["open_edges"], report["coverage"]
    (True, 0, 1.0)
    """
    outer_m = _validate_positive("outer_margin_m", outer_margin_m)
    inner_m = _validate_positive("inner_margin_m", inner_margin_m)
    if isinstance(smooth_iters, bool | np.bool_) or not isinstance(smooth_iters, int | np.integer) or smooth_iters < 0:
        msg = f"smooth_iters must be a non-negative integer, got {smooth_iters!r}"
        raise ValueError(msg)
    s_iters = int(smooth_iters)
    target_edge = None if target_edge_m is None else _validate_positive("target_edge_m", target_edge_m)

    positions, sel_tris, target_pts = _select_enclosing_surface(geometry, ids=ids, region=region, faces=faces)
    welded_pos, welded_tris = cage_kernel.weld_triangles(positions, sel_tris)
    components = cage_kernel.split_components(len(welded_pos), welded_tris)

    shell_vert_parts: list[NDArray[np.float64]] = []
    shell_tri_parts: list[NDArray[np.uint32]] = []
    vert_offset = 0
    for comp_verts, comp_tris in components:
        chosen_v, shell_t = _build_component_cage(
            welded_pos[comp_verts],
            comp_tris,
            outer_m=outer_m,
            inner_m=inner_m,
            smooth_iters=s_iters,
            target_edge=target_edge,
        )
        shell_vert_parts.append(chosen_v)
        shell_tri_parts.append(shell_t + np.uint32(vert_offset))
        vert_offset += len(chosen_v)

    cage_verts = np.ascontiguousarray(np.vstack(shell_vert_parts), dtype=np.float64)
    cage_tris = np.ascontiguousarray(np.vstack(shell_tri_parts), dtype=np.uint32)
    cage_geom = Geometry.polygons(
        np.ascontiguousarray(cage_verts, dtype=np.float32),
        cage_tris,
        _DIM,
        point_ids=np.arange(len(cage_verts), dtype=np.uint64),
        face_ids=np.arange(len(cage_tris), dtype=np.uint64),
    )
    return cage_geom, _enclosing_receipt(cage_verts, cage_tris, target_pts)
