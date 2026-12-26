"""Multi-part shared UV atlas packing with semantic docks, density weights, pinning, symmetry, and UDIM tiles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.uv.inspect import islands_min_gap_and_overlaps
from kata.kernels.uv.islands import (
    AREA_EPS,
    IslandData,
    count_flipped,
    extract_uv_islands,
    tri_signed_areas_2d,
)
from kata.kernels.uv.pack import pack_islands_in_box, pack_symmetric_islands, rasterize_world_island

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

type PartMeshInput = tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.intp],
    NDArray[np.float64],
    Mapping[str, NDArray[np.bool_]],
]

_NORM_EPS = 1e-12
_BOX_OVERLAP_EPS = 1e-9
_UDIM_BASE = 1001
_UDIM_COLUMNS = 10
_BOX_LEN = 4
_PAIR_LEN = 2
_DOCK_GRID_CAP = 256
_SCALE_DIFF_EPS = 1e-6


@dataclass
class _AtlasIsland:
    part_name: str
    island_idx: int
    island: IslandData
    dock_key: str | None
    dock_box: tuple[float, float, float, float] | None
    weight: float
    pinned: bool
    tile: int


@dataclass(frozen=True, slots=True)
class _AtlasRules:
    docks: dict[str, tuple[float, float, float, float]]
    weights: dict[str, float]
    pinned: set[str]
    udim: dict[str, int]


def _udim_tile_offset(tile: int) -> tuple[float, float]:
    idx = tile - _UDIM_BASE
    return float(idx % _UDIM_COLUMNS), float(idx // _UDIM_COLUMNS)


def _validate_box(box: Sequence[float], label: str) -> tuple[float, float, float, float]:
    if len(box) != _BOX_LEN:
        message = f"{label} must have 4 values [u0, v0, u1, v1], got length {len(box)}"
        raise ValueError(message)
    u0, v0, u1, v1 = (float(x) for x in box)
    if not all(math.isfinite(x) for x in (u0, v0, u1, v1)):
        message = f"{label} values must be finite, got {box!r}"
        raise ValueError(message)
    if not (u0 < u1 and v0 < v1):
        message = f"{label} must satisfy u0 < u1 and v0 < v1, got {box!r}"
        raise ValueError(message)
    return (u0, v0, u1, v1)


def _parse_rules(
    docks: Mapping[str, Sequence[float]] | None,
    weights: Mapping[str, float] | None,
    pinned: Sequence[str],
    udim: Mapping[str, int] | None,
) -> _AtlasRules:
    norm_docks = {str(k): _validate_box(v, f"docks[{k!r}]") for k, v in (docks or {}).items()}
    norm_weights: dict[str, float] = {}
    for k, raw_w in (weights or {}).items():
        if isinstance(raw_w, bool | np.bool_) or not isinstance(raw_w, int | float | np.integer | np.floating):
            message = f"weights[{k!r}] must be a positive real number, got {raw_w!r}"
            raise TypeError(message)
        wf = float(raw_w)
        if not math.isfinite(wf) or wf <= 0.0:
            message = f"weights[{k!r}] must be finite and > 0, got {raw_w!r}"
            raise ValueError(message)
        norm_weights[str(k)] = wf

    pinned_set = {str(name) for name in pinned}
    udim_map: dict[str, int] = {}
    for k, raw_tile in (udim or {}).items():
        bad_tile = (
            isinstance(raw_tile, bool | np.bool_)
            or not isinstance(raw_tile, int | np.integer)
            or int(raw_tile) < _UDIM_BASE
        )
        if bad_tile:
            message = f"udim[{k!r}] must be an integer >= {_UDIM_BASE}, got {raw_tile!r}"
            raise ValueError(message)
        udim_map[str(k)] = int(raw_tile)
    return _AtlasRules(norm_docks, norm_weights, pinned_set, udim_map)


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return (
        (a[0] < b[2] - _BOX_OVERLAP_EPS)
        and (b[0] < a[2] - _BOX_OVERLAP_EPS)
        and (a[1] < b[3] - _BOX_OVERLAP_EPS)
        and (b[1] < a[3] - _BOX_OVERLAP_EPS)
    )


def _resolve_island_tags(
    part_name: str,
    isl: IslandData,
    part_regions: Mapping[str, NDArray[np.bool_]],
    rules: _AtlasRules,
) -> tuple[str | None, tuple[float, float, float, float] | None, float, bool, int]:
    matched = [r_name for r_name, r_mask in part_regions.items() if bool(r_mask[isl.faces].any())]
    dock_key = next((r for r in matched if r in rules.docks), part_name if part_name in rules.docks else None)
    dock_box = None if dock_key is None else rules.docks[dock_key]

    reg_weights = [rules.weights[r] for r in matched if r in rules.weights]
    weight = float(np.mean(reg_weights)) if reg_weights else rules.weights.get(part_name, 1.0)
    is_pinned = part_name in rules.pinned or any(r in rules.pinned for r in matched)
    tile = next((rules.udim[r] for r in matched if r in rules.udim), rules.udim.get(part_name, _UDIM_BASE))
    return dock_key, dock_box, weight, is_pinned, tile


def _rescale_unit_weighted(item: _AtlasIsland) -> None:
    """Normalize island UVs to 3D meters multiplied by `item.weight`."""
    isl = item.island
    a2 = float(np.abs(tri_signed_areas_2d(isl.uvs, isl.triangles)).sum())
    if a2 <= AREA_EPS or isl.area_3d <= AREA_EPS:
        return
    factor = math.sqrt(isl.area_3d / a2) * item.weight
    isl.uvs = (isl.uvs - isl.uvs.min(axis=0)) * factor
    isl.area_2d = float(np.maximum(tri_signed_areas_2d(isl.uvs, isl.triangles), 0.0).sum())


def _dock_inset(box: tuple[float, float, float, float], margin: float) -> tuple[float, float, float, float]:
    half = 0.5 * margin + (1e-5 if margin > 0.0 else 0.0)
    u0, v0, u1, v1 = box[0] + half, box[1] + half, box[2] - half, box[3] - half
    if u0 >= u1 or v0 >= v1:
        message = f"dock {box!r} is too small for margin {margin}"
        raise ValueError(message)
    return (u0, v0, u1, v1)


def _dock_max_scale(
    group: list[_AtlasIsland],
    inner_box: tuple[float, float, float, float],
    margin: float,
    grid_size: int,
) -> float:
    box_w, box_h = inner_box[2] - inner_box[0], inner_box[3] - inner_box[1]
    if len(group) == 1:
        ext = group[0].island.uvs.max(axis=0) - group[0].island.uvs.min(axis=0)
        return min(box_w / max(float(ext[0]), _NORM_EPS), box_h / max(float(ext[1]), _NORM_EPS))
    copies = [
        IslandData(
            item.island.positions,
            item.island.orig_points,
            item.island.polygons,
            item.island.triangles,
            item.island.uvs.copy(),
            item.island.faces,
            item.island.area_3d,
            item.island.area_2d,
        )
        for item in group
    ]
    return pack_islands_in_box(
        copies, inner_box, margin=margin, rotation="none", grid_size=min(grid_size, _DOCK_GRID_CAP), border_pad=0.0
    )


def _place_dock_at_scale(
    group: list[_AtlasIsland],
    inner_box: tuple[float, float, float, float],
    scale: float,
    margin: float,
    grid_size: int,
) -> None:
    if len(group) == 1:
        isl = group[0].island
        lo = isl.uvs.min(axis=0)
        ext = (isl.uvs.max(axis=0) - lo) * scale
        cx, cy = 0.5 * (inner_box[0] + inner_box[2]), 0.5 * (inner_box[1] + inner_box[3])
        isl.uvs = (isl.uvs - lo) * scale + np.array([cx - 0.5 * ext[0], cy - 0.5 * ext[1]], dtype=np.float64)
        isl.area_2d = float(np.maximum(tri_signed_areas_2d(isl.uvs, isl.triangles), 0.0).sum())
        return
    pack_islands_in_box(
        [item.island for item in group],
        inner_box,
        margin=margin,
        rotation="none",
        grid_size=min(grid_size, _DOCK_GRID_CAP),
        border_pad=0.0,
        max_scale=scale,
    )


def _pair_symmetric_name(name: str) -> tuple[str, str] | None:
    for sep in (".", "_"):
        if name.endswith(f"{sep}L"):
            return name[: -len(sep) - 1], "L"
        if name.endswith(f"{sep}R"):
            return name[: -len(sep) - 1], "R"
    return None


def _pack_free_symmetric(items: list[_AtlasIsland], *, margin: float, grid_size: int) -> None:
    by_base: dict[str, dict[str, list[_AtlasIsland]]] = {}
    center: list[IslandData] = []
    for it in items:
        parsed = _pair_symmetric_name(it.part_name)
        if parsed is None:
            u_mid = 0.5 * (float(it.island.uvs[:, 0].min()) + float(it.island.uvs[:, 0].max()))
            it.island.uvs = np.column_stack([it.island.uvs[:, 0] - u_mid, it.island.uvs[:, 1]])
            center.append(it.island)
        else:
            by_base.setdefault(parsed[0], {}).setdefault(parsed[1], []).append(it)

    left_isl: list[IslandData] = []
    right_isl: list[IslandData] = []
    unpaired: list[IslandData] = []
    for sides in by_base.values():
        ls, rs = sides.get("L", []), sides.get("R", [])
        if len(ls) == len(rs) and len(ls) > 0:
            for l_it, r_it in zip(ls, rs, strict=True):
                left_isl.append(l_it.island)
                lo_r, hi_r = r_it.island.uvs.min(axis=0), r_it.island.uvs.max(axis=0)
                r_it.island.uvs = np.column_stack([-(hi_r[0] - r_it.island.uvs[:, 0]), r_it.island.uvs[:, 1] - lo_r[1]])
                right_isl.append(r_it.island)
        else:
            unpaired.extend(it.island for it in (*ls, *rs))

    if center or left_isl:
        pack_symmetric_islands(
            center, left_isl, right_isl, unpaired, (0.0, 0.0, 1.0, 1.0), margin=margin, grid_size=grid_size
        )
    elif unpaired:
        pack_islands_in_box(unpaired, (0.0, 0.0, 1.0, 1.0), margin=margin, rotation="none", grid_size=grid_size)


def _validate_tile_docks(dock_boxes: Mapping[str, tuple[float, float, float, float]]) -> None:
    dock_names = sorted(dock_boxes)
    for i, na in enumerate(dock_names):
        for nb in dock_names[i + 1 :]:
            if _boxes_overlap(dock_boxes[na], dock_boxes[nb]):
                message = f"docks {na!r} and {nb!r} overlap within the same UDIM tile"
                raise ValueError(message)


def _place_docked_and_free(
    dock_groups: dict[str, list[_AtlasIsland]],
    inner_docks: dict[str, tuple[float, float, float, float]],
    free_items: list[_AtlasIsland],
    canvas: NDArray[np.bool_],
    *,
    margin: float,
) -> None:
    grid_size = int(canvas.shape[0])
    tile_bounds = (0.0, 0.0, 1.0, 1.0)
    pad_cells = math.ceil(margin * grid_size + 1e-4) if margin > 0.0 else 0
    s_cap = min(_dock_max_scale(g, inner_docks[k], margin, grid_size) for k, g in dock_groups.items())
    for k, group in dock_groups.items():
        _place_dock_at_scale(group, inner_docks[k], s_cap, margin, grid_size)
        for it in group:
            rasterize_world_island(canvas, it.island, tile_bounds, pad_cells)
    if not free_items:
        return
    free_scale = pack_islands_in_box(
        [it.island for it in free_items],
        tile_bounds,
        margin=margin,
        rotation="none",
        grid_size=grid_size,
        preoccupied=canvas,
    )
    if free_scale < s_cap - _SCALE_DIFF_EPS:
        ratio = free_scale / s_cap
        for k, group in dock_groups.items():
            center = np.array(
                [0.5 * (inner_docks[k][0] + inner_docks[k][2]), 0.5 * (inner_docks[k][1] + inner_docks[k][3])]
            )
            for it in group:
                it.island.uvs = center + (it.island.uvs - center) * ratio
                it.island.area_2d = float(
                    np.maximum(tri_signed_areas_2d(it.island.uvs, it.island.triangles), 0.0).sum()
                )


def _pack_single_tile(items: list[_AtlasIsland], *, margin: float, symmetric: bool, grid_size: int) -> None:
    pinned_items = [it for it in items if it.pinned]
    unpinned = [it for it in items if not it.pinned]
    if not unpinned:
        return
    for it in unpinned:
        _rescale_unit_weighted(it)

    dock_groups: dict[str, list[_AtlasIsland]] = {}
    dock_boxes: dict[str, tuple[float, float, float, float]] = {}
    free_items: list[_AtlasIsland] = []
    for it in unpinned:
        if it.dock_key is not None and it.dock_box is not None:
            dock_groups.setdefault(it.dock_key, []).append(it)
            dock_boxes[it.dock_key] = it.dock_box
        else:
            free_items.append(it)

    _validate_tile_docks(dock_boxes)
    tile_bounds = (0.0, 0.0, 1.0, 1.0)
    pad_cells = math.ceil(margin * grid_size + 1e-4) if margin > 0.0 else 0
    canvas = np.zeros((grid_size, grid_size), dtype=bool)
    for it in pinned_items:
        rasterize_world_island(canvas, it.island, tile_bounds, pad_cells)

    if dock_groups:
        inner_docks = {k: _dock_inset(box, margin) for k, box in dock_boxes.items()}
        _place_docked_and_free(dock_groups, inner_docks, free_items, canvas, margin=margin)
        return

    if symmetric and not pinned_items:
        _pack_free_symmetric(free_items, margin=margin, grid_size=grid_size)
        return
    pack_islands_in_box(
        [it.island for it in free_items],
        tile_bounds,
        margin=margin,
        rotation="none",
        grid_size=grid_size,
        preoccupied=canvas if pinned_items else None,
    )


def _fallback_border_gap(islands: list[IslandData]) -> float:
    gaps: list[float] = []
    for isl in islands:
        if len(isl.uvs) == 0:
            continue
        lo, hi = isl.uvs.min(axis=0), isl.uvs.max(axis=0)
        cu, cv = math.floor(float(lo[0])), math.floor(float(lo[1]))
        gaps.append(min(float(lo[0]) - cu, (cu + 1.0) - float(hi[0]), float(lo[1]) - cv, (cv + 1.0) - float(hi[1])))
    return max(0.0, min(gaps)) if gaps else 0.0


def _collect_atlas_outputs(
    part_corner_maps: dict[str, tuple[list[IslandData], list[tuple[int, int] | None]]],
    occupied_tiles: list[int],
    margin: float,
) -> tuple[dict[str, NDArray[np.float32]], dict[str, Any]]:
    out_uvs: dict[str, NDArray[np.float32]] = {}
    td_by_part: dict[str, float] = {}
    all_islands: list[IslandData] = []
    total_2d = 0.0
    flipped_total = 0

    for part_name, (islands, cmap) in part_corner_maps.items():
        part_a3, part_a2 = 0.0, 0.0
        for isl in islands:
            isl.uvs = isl.uvs.astype(np.float32).astype(np.float64)
            flipped_total += count_flipped(isl.uvs, isl.triangles)
            a2 = float(np.abs(tri_signed_areas_2d(isl.uvs, isl.triangles)).sum())
            isl.area_2d = a2
            part_a3 += isl.area_3d
            part_a2 += a2
            total_2d += a2
            all_islands.append(isl)
        td_by_part[part_name] = math.sqrt(part_a2 / part_a3) if part_a3 > AREA_EPS else 0.0
        corner_out = np.zeros((len(cmap), _PAIR_LEN), dtype=np.float32)
        for c_idx, entry in enumerate(cmap):
            if entry is not None:
                corner_out[c_idx] = islands[entry[0]].uvs[entry[1]].astype(np.float32)
        out_uvs[part_name] = corner_out

    min_gap, overlaps = islands_min_gap_and_overlaps(all_islands, same_tile_only=True)
    if min_gap is None:
        min_gap = _fallback_border_gap(all_islands)

    warnings: list[str] = []
    if overlaps > 0:
        warnings.append(f"{overlaps} island pair(s) overlap in packed atlas")
    if min_gap < margin - 1e-5:
        warnings.append(f"min_gap ({min_gap:.5f}) is below requested margin ({margin:.5f})")

    report: dict[str, Any] = {
        "islands": len(all_islands),
        "udim_tiles": occupied_tiles,
        "utilization": total_2d / float(max(len(occupied_tiles), 1)),
        "min_gap": float(min_gap),
        "texel_density_by_part": td_by_part,
        "overlaps": overlaps,
        "flipped_triangles": flipped_total,
        "warnings": warnings,
    }
    return out_uvs, report


def pack_atlas_parts(  # noqa: PLR0913
    part_meshes: Mapping[str, PartMeshInput],
    *,
    docks: Mapping[str, Sequence[float]] | None = None,
    weights: Mapping[str, float] | None = None,
    margin: float = 0.008,
    pinned: Sequence[str] = (),
    symmetric: bool = False,
    udim: Mapping[str, int] | None = None,
    grid_size: int = 512,
) -> tuple[dict[str, NDArray[np.float32]], dict[str, Any]]:
    """Pack multiple polygon meshes into a shared collision-free `[0, 1]^2` or UDIM atlas."""
    rules = _parse_rules(docks, weights, pinned, udim)
    atlas_items: list[_AtlasIsland] = []
    part_corner_maps: dict[str, tuple[list[IslandData], list[tuple[int, int] | None]]] = {}
    for part_name, (pos, sizes, corners, uvs, regions) in part_meshes.items():
        islands, cmap = extract_uv_islands(pos, sizes, corners, uvs)
        part_corner_maps[part_name] = (islands, cmap)
        for isl_idx, isl in enumerate(islands):
            dk, db, w, is_pin, tile = _resolve_island_tags(part_name, isl, regions, rules)
            atlas_items.append(_AtlasIsland(part_name, isl_idx, isl, dk, db, w, is_pin, tile))

    by_tile: dict[int, list[_AtlasIsland]] = {}
    for item in atlas_items:
        by_tile.setdefault(item.tile, []).append(item)

    for tile, tile_items in sorted(by_tile.items()):
        _pack_single_tile(tile_items, margin=margin, symmetric=symmetric, grid_size=grid_size)
        du, dv = _udim_tile_offset(tile)
        if du != 0.0 or dv != 0.0:
            shift = np.array([du, dv], dtype=np.float64)
            for item in tile_items:
                if item.pinned:
                    cur_col = math.floor(float(item.island.uvs[:, 0].min()))
                    cur_row = math.floor(float(item.island.uvs[:, 1].min()))
                    item.island.uvs = item.island.uvs + np.array([du - cur_col, dv - cur_row], dtype=np.float64)
                else:
                    item.island.uvs = item.island.uvs + shift

    return _collect_atlas_outputs(part_corner_maps, sorted(by_tile), margin)
