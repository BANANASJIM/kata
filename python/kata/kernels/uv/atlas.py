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
from kata.kernels.uv.overlap import has_self_overlap
from kata.kernels.uv.pack import PackItem, pack_islands_in_box

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.uv.pack import Box

type PartMeshInput = tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.intp],
    NDArray[np.float64],
    Mapping[str, NDArray[np.bool_]],
]

_BOX_OVERLAP_EPS = 1e-9
_UDIM_BASE = 1001
_UDIM_COLUMNS = 10
_BOX_LEN = 4
_PAIR_LEN = 2
_TILE = (0.0, 0.0, 1.0, 1.0)
_GAP_TOL = 1e-6


@dataclass
class _AtlasIsland:
    part_name: str
    island_idx: int
    island: IslandData
    dock_key: str | None
    dock_box: Box | None
    weight: float
    pinned: bool
    tile: int


@dataclass(frozen=True, slots=True)
class _AtlasRules:
    docks: dict[str, Box]
    weights: dict[str, float]
    pinned: set[str]
    udim: dict[str, int]


def _udim_tile_offset(tile: int) -> tuple[float, float]:
    idx = tile - _UDIM_BASE
    return float(idx % _UDIM_COLUMNS), float(idx // _UDIM_COLUMNS)


def _validate_box(box: Sequence[float], label: str) -> Box:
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
    if min(u0, v0) < 0 or max(u1, v1) > 1:
        message = f"{label} must be inside the unit tile, got {box!r}"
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


def _boxes_overlap(a: Box, b: Box) -> bool:
    return (
        (a[0] < b[2] - _BOX_OVERLAP_EPS)
        and (b[0] < a[2] - _BOX_OVERLAP_EPS)
        and (a[1] < b[3] - _BOX_OVERLAP_EPS)
        and (b[1] < a[3] - _BOX_OVERLAP_EPS)
    )


def _resolve_island_tags(
    part_name: str,
    index: int,
    isl: IslandData,
    part_regions: Mapping[str, NDArray[np.bool_]],
    rules: _AtlasRules,
) -> _AtlasIsland:
    matched = [r_name for r_name, r_mask in part_regions.items() if bool(r_mask[isl.faces].any())]
    docks = rules.docks.keys() & {part_name, *matched}
    tiles = {rules.udim[r] for r in matched if r in rules.udim}
    if len(docks) > 1 or len(tiles) > 1:
        message = f"conflicting docks {sorted(docks)} or tiles {sorted(tiles)} on {part_name!r}, split the UV island"
        raise ValueError(message)
    dock_key = next(iter(docks), None)
    dock_box = None if dock_key is None else rules.docks[dock_key]

    reg_weights = {r: rules.weights[r] for r in matched if r in rules.weights}
    if len(set(reg_weights.values())) > 1:
        message = f"conflicting region weights {reg_weights} on {part_name!r} island {index}, split the UV island"
        raise ValueError(message)
    weight = next(iter(reg_weights.values()), rules.weights.get(part_name, 1.0))
    is_pinned = part_name in rules.pinned or any(r in rules.pinned for r in matched)
    tile = next(iter(tiles), rules.udim.get(part_name))
    if is_pinned:
        tile = _normalize_pin(isl, part_name, tile, dock_box)
    return _AtlasIsland(part_name, index, isl, dock_key, dock_box, weight, is_pinned, tile or _UDIM_BASE)


def _normalize_pin(isl: IslandData, name: str, tile: int | None, dock: Box | None) -> int:
    origin = np.floor(isl.uvs.min(axis=0))
    isl.uvs -= origin
    if tile is None:
        col, row = map(int, origin)
        if not (0 <= col < _UDIM_COLUMNS and row >= 0):
            message = f"pinned part {name!r} lies outside the UDIM tile grid"
            raise ValueError(message)
        tile = _UDIM_BASE + row * _UDIM_COLUMNS + col
    if (isl.uvs > 1).any():
        message = f"pinned part {name!r} crosses a tile boundary"
        raise ValueError(message)
    if dock is not None and ((isl.uvs + _GAP_TOL < dock[:2]).any() or (isl.uvs - _GAP_TOL > dock[2:]).any()):
        message = f"pinned part {name!r} lies outside its dock"
        raise ValueError(message)
    return tile


def _rescale_unit_weighted(item: _AtlasIsland) -> None:
    """Normalize island UVs to 3D meters multiplied by `item.weight`."""
    isl = item.island
    if isl.area_3d <= AREA_EPS:
        message = f"part {item.part_name!r} island {item.island_idx} has zero 3D area"
        raise ValueError(message)
    factor = math.sqrt(isl.area_3d / isl.area_2d) * item.weight
    isl.uvs = (isl.uvs - isl.uvs.min(axis=0)) * factor
    isl.area_2d *= factor**2


def _pair_symmetric_name(name: str) -> tuple[str, str] | None:
    for sep in (".", "_"):
        if name.endswith(f"{sep}L"):
            return name[: -len(sep) - 1], "L"
        if name.endswith(f"{sep}R"):
            return name[: -len(sep) - 1], "R"
    return None


def _pair_item(left: _AtlasIsland, right: _AtlasIsland) -> PackItem:
    if left.pinned or right.pinned or left.tile != right.tile:
        message = f"symmetric pair {left.part_name!r}, {right.part_name!r} needs two movable islands in the same tile"
        raise ValueError(message)
    dock = left.dock_box
    if right.dock_box is not None:
        u0, v0, u1, v1 = right.dock_box
        x0, y0, x1, y1 = dock or _TILE
        dock = (max(x0, 1 - u1), max(y0, v0), min(x1, 1 - u0), min(y1, v1))
    return PackItem(left.island, dock=dock, partner=right.island)


def _packing_items(items: list[_AtlasIsland], *, symmetric: bool) -> dict[int, list[PackItem]]:
    by_base: dict[str, dict[str, list[_AtlasIsland]]] = {}
    jobs: dict[int, list[PackItem]] = {}
    for item in items:
        jobs.setdefault(item.tile, [])
        if not item.pinned:
            _rescale_unit_weighted(item)
        side = _pair_symmetric_name(item.part_name) if symmetric else None
        if side is not None:
            by_base.setdefault(side[0], {}).setdefault(side[1], []).append(item)
        elif not item.pinned:
            center = symmetric and item.dock_box is None
            if center:
                uv = item.island.uvs
                uv[:, 0] -= 0.5 * (uv[:, 0].min() + uv[:, 0].max())
            jobs[item.tile].append(PackItem(item.island, dock=item.dock_box, centered=center))

    for sides in by_base.values():
        _add_partners(jobs, sides.get("L", []), sides.get("R", []))
    return jobs


def _add_partners(jobs: dict[int, list[PackItem]], left: list[_AtlasIsland], right: list[_AtlasIsland]) -> None:
    count = min(len(left), len(right))
    for a, b in zip(left[:count], right[:count], strict=True):
        jobs[a.tile].append(_pair_item(a, b))
    for extra in (*left[count:], *right[count:]):
        if not extra.pinned:
            jobs[extra.tile].append(PackItem(extra.island, dock=extra.dock_box))


def _validate_tile_docks(dock_boxes: Mapping[str, Box]) -> None:
    dock_names = sorted(dock_boxes)
    for i, na in enumerate(dock_names):
        for nb in dock_names[i + 1 :]:
            if _boxes_overlap(dock_boxes[na], dock_boxes[nb]):
                message = f"docks {na!r} and {nb!r} overlap within the same UDIM tile"
                raise ValueError(message)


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
    if overlaps:
        message = f"{overlaps} island pair(s) overlap in packed atlas"
        raise ValueError(message)
    if min_gap is not None and min_gap < margin - _GAP_TOL:
        message = f"min_gap ({min_gap:.5f}) is below requested margin ({margin:.5f})"
        raise ValueError(message)
    if min_gap is None:
        min_gap = _fallback_border_gap(all_islands)

    report: dict[str, Any] = {
        "islands": len(all_islands),
        "udim_tiles": occupied_tiles,
        "utilization": total_2d / float(max(len(occupied_tiles), 1)),
        "min_gap": float(min_gap),
        "texel_density_by_part": td_by_part,
        "overlaps": overlaps,
        "flipped_triangles": flipped_total,
        "warnings": [],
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
            if isl.area_2d <= AREA_EPS:
                message = f"part {part_name!r} island {isl_idx} has zero UV area"
                raise ValueError(message)
            if has_self_overlap(isl.uvs, isl.triangles):
                message = f"part {part_name!r} island {isl_idx} overlaps itself, cut a UV seam before packing"
                raise ValueError(message)
            atlas_items.append(_resolve_island_tags(part_name, isl_idx, isl, regions, rules))

    by_tile: dict[int, list[_AtlasIsland]] = {}
    for item in atlas_items:
        by_tile.setdefault(item.tile, []).append(item)

    jobs = _packing_items(atlas_items, symmetric=symmetric)
    for tile, tile_items in sorted(by_tile.items()):
        _validate_tile_docks(
            {it.dock_key: it.dock_box for it in tile_items if it.dock_key is not None and it.dock_box is not None}
        )
        pins = [it.island for it in tile_items if it.pinned]
        pack_islands_in_box(jobs[tile], _TILE, margin=margin, grid_size=grid_size, pinned=pins)
        shift = _udim_tile_offset(tile)
        for item in tile_items:
            item.island.uvs += shift

    return _collect_atlas_outputs(part_corner_maps, sorted(by_tile), margin)
