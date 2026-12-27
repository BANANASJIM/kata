"""Rust `BitCanvas` UV box/atlas packing bridge for arbitrary sub-boxes, docks, pins, symmetry, and stacking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.native import texture as native_texture

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from kata.kernels.uv.islands import IslandData

type Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class PackItem:
    island: IslandData
    dock: Box | None = None
    centered: bool = False
    partner: IslandData | None = None
    stack_followers: tuple[tuple[IslandData, bool], ...] = ()


def _append_island(
    island: IslandData,
    uv_chunks: list[NDArray[np.float64]],
    tri_chunks: list[NDArray[np.uint32]],
    uv_cursor: int,
    tri_cursor: int,
) -> tuple[int, int, int, int]:
    uv = np.asarray(island.uvs, dtype=np.float64).reshape(-1, 2)
    tris = np.asarray(island.triangles, dtype=np.uint32).reshape(-1, 3)
    uv_chunks.append(uv)
    tri_chunks.append(tris)
    return uv_cursor, uv_cursor + len(uv), tri_cursor, tri_cursor + len(tris)


def pack_islands_in_box(  # noqa: PLR0913
    items: list[PackItem],
    bounds: Box,
    *,
    margin: float,
    grid_size: int,
    rotation: str = "none",
    pinned: Sequence[IslandData] = (),
    stack_offset_u: float = 0.0,
) -> None:
    """Pack movable islands into `bounds` via the unified Rust 64-bit `BitCanvas` packer."""
    if not items:
        return

    uv_chunks: list[NDArray[np.float64]] = []
    tri_chunks: list[NDArray[np.uint32]] = []
    uv_cursor = 0
    tri_cursor = 0

    item_specs: list[dict[str, Any]] = []
    movable_targets: list[tuple[IslandData, int, int]] = []

    for item in items:
        leader_idx = len(item_specs)
        uv_start, uv_end, tri_start, tri_end = _append_island(item.island, uv_chunks, tri_chunks, uv_cursor, tri_cursor)
        uv_cursor, tri_cursor = uv_end, tri_end
        leader_spec: dict[str, Any] = {
            "uv_start": uv_start,
            "uv_end": uv_end,
            "tri_start": tri_start,
            "tri_end": tri_end,
            "dock": None if item.dock is None else list(item.dock),
            "centered": bool(item.centered),
            "partner": None,
            "stack_leader": None,
            "flip_u": False,
        }
        item_specs.append(leader_spec)
        movable_targets.append((item.island, uv_start, uv_end))

        if item.partner is not None:
            partner_idx = len(item_specs)
            leader_spec["partner"] = partner_idx
            pus, pue, pts, pte = _append_island(item.partner, uv_chunks, tri_chunks, uv_cursor, tri_cursor)
            uv_cursor, tri_cursor = pue, pte
            item_specs.append(
                {
                    "uv_start": pus,
                    "uv_end": pue,
                    "tri_start": pts,
                    "tri_end": pte,
                    "dock": None,
                    "centered": False,
                    "partner": None,
                    "stack_leader": None,
                    "flip_u": False,
                }
            )
            movable_targets.append((item.partner, pus, pue))

        for follower, flip_u in item.stack_followers:
            fus, fue, fts, fte = _append_island(follower, uv_chunks, tri_chunks, uv_cursor, tri_cursor)
            uv_cursor, tri_cursor = fue, fte
            item_specs.append(
                {
                    "uv_start": fus,
                    "uv_end": fue,
                    "tri_start": fts,
                    "tri_end": fte,
                    "dock": None,
                    "centered": False,
                    "partner": None,
                    "stack_leader": leader_idx,
                    "flip_u": bool(flip_u),
                }
            )
            movable_targets.append((follower, fus, fue))

    pin_specs: list[dict[str, int]] = []
    for pin in pinned:
        uv_start, uv_end, tri_start, tri_end = _append_island(pin, uv_chunks, tri_chunks, uv_cursor, tri_cursor)
        uv_cursor, tri_cursor = uv_end, tri_end
        pin_specs.append({"uv_start": uv_start, "uv_end": uv_end, "tri_start": tri_start, "tri_end": tri_end})

    all_uvs = np.vstack(uv_chunks) if uv_chunks else np.empty((0, 2), dtype=np.float64)
    all_tris = np.vstack(tri_chunks) if tri_chunks else np.empty((0, 3), dtype=np.uint32)
    packed = native_texture.uv_pack_boxes(
        all_uvs,
        all_tris,
        item_specs,
        pins=pin_specs or None,
        bounds=list(bounds),
        margin=margin,
        rotation=rotation,
        grid_size=grid_size,
        stack_offset_u=stack_offset_u,
    )
    for island, uv_start, uv_end in movable_targets:
        island.uvs = packed[uv_start:uv_end].copy()
