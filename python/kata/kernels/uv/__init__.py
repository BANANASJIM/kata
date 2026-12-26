"""Pure-array UV kernels: hole capping, seam straightening, symmetric/dock/UDIM packing, inspection, and bleed."""

from kata.kernels.uv.atlas import pack_atlas_parts
from kata.kernels.uv.bleed import uv_bleed_seams
from kata.kernels.uv.inspect import (
    compute_min_island_gap,
    compute_seam_exposure,
    inspect_polygons,
    islands_min_gap_and_overlaps,
)
from kata.kernels.uv.islands import (
    AREA_EPS,
    IslandData,
    align_uvs_min_bbox,
    align_uvs_to_axis,
    cap_island_holes,
    compute_stretch_metrics,
    count_flipped,
    extract_topology_islands,
    extract_uv_islands,
    resolve_align_axis,
    tri_signed_areas_2d,
)
from kata.kernels.uv.straighten import straighten_island_uvs
from kata.kernels.uv.triangulate import fan_triangles, uv_corner_triangles
from kata.kernels.uv.unwrap import UnwrapOptions, unwrap_advanced

__all__ = [
    "AREA_EPS",
    "IslandData",
    "UnwrapOptions",
    "align_uvs_min_bbox",
    "align_uvs_to_axis",
    "cap_island_holes",
    "compute_min_island_gap",
    "compute_seam_exposure",
    "compute_stretch_metrics",
    "count_flipped",
    "extract_topology_islands",
    "extract_uv_islands",
    "fan_triangles",
    "inspect_polygons",
    "islands_min_gap_and_overlaps",
    "pack_atlas_parts",
    "resolve_align_axis",
    "straighten_island_uvs",
    "tri_signed_areas_2d",
    "unwrap_advanced",
    "uv_bleed_seams",
    "uv_corner_triangles",
]
