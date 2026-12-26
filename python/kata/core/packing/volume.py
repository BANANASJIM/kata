"""Volumetric tetrahedral Data validation, digests, and surface-ID alignment."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core.packing.ids import id_rows, parse_uint64_ids
from kata.core.packing.topology import TRIANGLE_SIZE, triangles
from kata.core.value import Data, Geometry, checked_int_array

if TYPE_CHECKING:
    from numpy.typing import NDArray

_VOLUME_REQUIRED_ARRAYS = frozenset({"surface_point_id", "cells", "interior_rest", "interior_position", "fiber"})
_NDIM_2D = 2
_CELL_VERTS = 4
_COORD_DIM = 3
_MODULI_COLS = 2


def _require_table(raw: Any, name: str, width: int, dtype: Any) -> NDArray[Any]:
    if np.asarray(raw).dtype.kind not in "fiu":
        msg = f"volume {name} must be a numeric array"
        raise TypeError(msg)
    arr = np.ascontiguousarray(raw, dtype=dtype)
    if arr.ndim != _NDIM_2D or arr.shape[1] != width:
        msg = f"volume {name} must have shape (N, {width}); got {arr.shape}"
        raise ValueError(msg)
    return arr


def _optional_table(
    arrays: Mapping[str, Any],
    name: str,
    width: int,
    expected_rows: int,
    dtype: Any,
) -> NDArray[Any] | None:
    if name not in arrays:
        return None
    arr = _require_table(arrays[name], name, width, dtype)
    if len(arr) != expected_rows:
        msg = f"volume {name} has {len(arr)} rows; expected {expected_rows}"
        raise ValueError(msg)
    return arr


def surface_topology_digest(point_ids: NDArray[Any], tris: NDArray[Any]) -> str:
    """Canonical 16-hex SHA-256 digest of oriented surface triangles keyed by stable point IDs."""
    ids = parse_uint64_ids(point_ids, name="point_ids")
    tri_arr = checked_int_array(tris, np.dtype(np.uint32), name="triangles").reshape(-1, TRIANGLE_SIZE)
    if len(tri_arr) == 0:
        return hashlib.sha256(b"").hexdigest()[:16]
    tri_ids = ids[tri_arr]
    min_col = np.argmin(tri_ids, axis=1)
    rows = np.arange(len(tri_ids))
    canonical = np.stack(
        [tri_ids[rows, min_col], tri_ids[rows, (min_col + 1) % 3], tri_ids[rows, (min_col + 2) % 3]],
        axis=1,
    )
    order = np.lexsort((canonical[:, 2], canonical[:, 1], canonical[:, 0]))
    return hashlib.sha256(np.ascontiguousarray(canonical[order], dtype=np.uint64).tobytes()).hexdigest()[:16]


def surface_positions_digest(point_ids: NDArray[Any], positions: NDArray[Any]) -> str:
    """16-hex SHA-256 digest of float32 surface coordinates ordered by stable point ID."""
    ids = parse_uint64_ids(point_ids, name="point_ids")
    pos = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    order = np.argsort(ids)
    # Adding +0.0 canonicalizes IEEE-754 -0.0 to +0.0 without altering nonzero values.
    ordered_pos = np.ascontiguousarray(pos[order], dtype=np.float32) + np.float32(0.0)
    hasher = hashlib.sha256()
    hasher.update(np.ascontiguousarray(ids[order], dtype=np.uint64).tobytes())
    hasher.update(ordered_pos.tobytes())
    return hasher.hexdigest()[:16]


def _align_volume_arrays(
    vol_ids: NDArray[np.uint64],
    geom_ids: NDArray[np.uint64],
    cells: NDArray[np.uint32],
    surface_rest: NDArray[np.float64] | None,
    surface_position: NDArray[np.float64] | None,
) -> tuple[NDArray[np.uint32], NDArray[np.float64] | None, NDArray[np.float64] | None]:
    if np.array_equal(vol_ids, geom_ids):
        return cells, surface_rest, surface_position
    if len(vol_ids) != len(geom_ids) or not np.array_equal(np.sort(vol_ids), np.sort(geom_ids)):
        msg = "volume surface_point_id does not match geometry point IDs"
        raise ValueError(msg)
    n_surf = len(vol_ids)
    perm = id_rows(geom_ids, vol_ids).astype(np.uint32)
    aligned_cells = cells.copy()
    surf_mask = aligned_cells < n_surf
    aligned_cells[surf_mask] = perm[aligned_cells[surf_mask]]
    inv_perm = id_rows(vol_ids, geom_ids)
    aligned_rest = None if surface_rest is None else np.ascontiguousarray(surface_rest[inv_perm], dtype=np.float64)
    aligned_pos = (
        None if surface_position is None else np.ascontiguousarray(surface_position[inv_perm], dtype=np.float64)
    )
    return aligned_cells, aligned_rest, aligned_pos


def _validate_volume_header(volume: Data, geometry: Geometry) -> tuple[Mapping[str, Any], NDArray[np.uint64]]:
    if not isinstance(volume, Data):
        msg = f"expected a volume Data, got {type(volume).__name__}"
        raise TypeError(msg)
    meta = volume.value
    if not isinstance(meta, Mapping) or meta.get("kind") != "volume":
        msg = "expected a volume Data (kind='volume') from tet_mesh, tet_volume or tet_update"
        raise ValueError(msg)
    missing = _VOLUME_REQUIRED_ARRAYS - set(volume.arrays)
    if missing:
        msg = f"volume Data is missing required array(s): {sorted(missing)}"
        raise ValueError(msg)

    geom_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    if len(np.unique(geom_ids)) != len(geom_ids):
        msg = "geometry has duplicate point IDs; solid volumes require unique surface point IDs"
        raise ValueError(msg)
    expected_topo = meta.get("surface_topology_digest")
    if expected_topo is not None and surface_topology_digest(geom_ids, triangles(geometry)) != expected_topo:
        msg = "volume surface topology does not match geometry; rebuild with tet_mesh or tet_volume"
        raise ValueError(msg)
    return meta, geom_ids


def volume_cells(given: Any) -> NDArray[np.uint32]:
    """Validate tetrahedral indices before narrowing to the native cell table."""
    cells = checked_int_array(given, np.dtype(np.uint32), name="cells")
    return _require_table(cells, "cells", _CELL_VERTS, np.uint32)


def volume_connectivity(volume: Data) -> tuple[NDArray[np.uint64], NDArray[np.uint32]]:
    """Validate the surface IDs and cell indices even when no reference geometry is available."""
    vol_ids = checked_int_array(volume.arrays["surface_point_id"], np.dtype(np.uint64), name="surface_point_id")
    if vol_ids.ndim != 1:
        msg = f"volume surface_point_id must be 1D; got {vol_ids.shape}"
        raise ValueError(msg)
    return vol_ids, volume_cells(volume.arrays["cells"])


def from_volume(volume: Data, geometry: Geometry) -> dict[str, Any]:
    """Validate a `Volume` `Data` against `geometry` and return typed arrays aligned to `geometry.point`."""
    meta, geom_ids = _validate_volume_header(volume, geometry)
    vol_ids, raw_cells = volume_connectivity(volume)
    interior_rest = _require_table(volume.arrays["interior_rest"], "interior_rest", _COORD_DIM, np.float64)
    interior_position = _require_table(volume.arrays["interior_position"], "interior_position", _COORD_DIM, np.float64)
    if interior_position.shape != interior_rest.shape:
        msg = (
            f"volume interior_position shape {interior_position.shape} "
            f"does not match interior_rest shape {interior_rest.shape}"
        )
        raise ValueError(msg)
    total_nodes = len(vol_ids) + len(interior_rest)
    if len(raw_cells) > 0 and int(raw_cells.max()) >= total_nodes:
        msg = f"volume cell vertex index {int(raw_cells.max())} out of range for {total_nodes} nodes"
        raise ValueError(msg)
    raw_rest = _optional_table(volume.arrays, "surface_rest", _COORD_DIM, len(vol_ids), np.float64)
    raw_pos = _optional_table(volume.arrays, "surface_position", _COORD_DIM, len(vol_ids), np.float64)
    cell_moduli = _optional_table(volume.arrays, "cell_moduli_pa", _MODULI_COLS, len(raw_cells), np.float64)
    cells, surface_rest, surface_position = _align_volume_arrays(vol_ids, geom_ids, raw_cells, raw_rest, raw_pos)
    geom_rest = geometry.point.get("rest", geometry.point["position"])
    expected_rest_digest = meta.get("rest_surface_digest")
    rest_matches = (
        True if expected_rest_digest is None else surface_positions_digest(geom_ids, geom_rest) == expected_rest_digest
    )
    return {
        "cells": np.ascontiguousarray(cells, dtype=np.uint32),
        "interior_rest": interior_rest,
        "interior_position": interior_position,
        "fiber": np.ascontiguousarray(volume.arrays["fiber"], dtype=np.float64),
        "stretch": float(meta.get("stretch", 1.0)),
        "cell_moduli_pa": cell_moduli,
        "surface_rest": surface_rest,
        "surface_position": surface_position,
        "rest_surface_matches": rest_matches,
    }
