from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import ArrayLike, NDArray


def svg_raster(
    svg: str,
    width: int,
    height: int,
    *,
    background: Sequence[int] | None = None,
) -> NDArray[np.uint8]:
    """Rasterize an SVG string into straight-alpha RGBA8 `(height, width, 4)` pixels."""
    return _kata.kernel_svg_raster(svg, width, height, background=background)


def noise_2d(  # noqa: PLR0913
    width: int,
    height: int,
    *,
    kind: str = "simplex",
    seed: int = 0,
    frequency: float = 4.0,
    octaves: int = 1,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    scale: Sequence[float] = (1.0, 1.0),
    offset: Sequence[float] = (0.0, 0.0),
) -> NDArray[np.float32]:
    """Generate a `(height, width)` float32 procedural noise grid in `[0.0, 1.0]`."""
    return _kata.kernel_noise_2d(
        width,
        height,
        kind=kind,
        seed=seed,
        frequency=frequency,
        octaves=octaves,
        lacunarity=lacunarity,
        gain=gain,
        scale=scale,
        offset=offset,
    )


def uv_mask(uvs: ArrayLike, triangles: ArrayLike, width: int, height: int) -> NDArray[np.uint8]:
    """Rasterize UV triangles into a `(height, width)` uint8 mask (`0` outside, `255` inside)."""
    return _kata.kernel_uv_mask(uvs, triangles, width, height)


def uv_bleed(pixels: ArrayLike, mask: ArrayLike, *, radius: int = 16) -> NDArray[np.float32]:
    """Dilate masked pixels outward up to `radius` pixels via exact Voronoi nearest-pixel copy."""
    return _kata.kernel_uv_bleed(pixels, mask, radius=radius)


def uv_wireframe(  # noqa: PLR0913
    uvs: ArrayLike,
    edges: ArrayLike,
    width: int,
    height: int,
    *,
    line_color: Sequence[int] = (26, 26, 26, 255),
    background: Sequence[int] = (0, 0, 0, 0),
    fill_mask: ArrayLike | None = None,
    fill_color: Sequence[int] | None = None,
) -> NDArray[np.uint8]:
    """Render an anti-aliased UV wireframe over an optional island fill into RGBA8 `(height, width, 4)`."""
    return _kata.kernel_uv_wireframe(
        uvs,
        edges,
        width,
        height,
        line_color=line_color,
        background=background,
        fill_mask=fill_mask,
        fill_color=fill_color,
    )


def uv_bake_attribute(  # noqa: PLR0913
    uvs: ArrayLike,
    values: ArrayLike,
    triangles: ArrayLike,
    width: int,
    height: int,
    *,
    bleed_radius: int = 8,
    background: Sequence[float] | None = None,
) -> NDArray[np.float32]:
    """Rasterize per-corner float attributes across UV triangles with optional Voronoi seam dilation."""
    return _kata.kernel_uv_bake_attribute(
        uvs,
        values,
        triangles,
        width,
        height,
        bleed_radius=bleed_radius,
        background=background,
    )


def uv_bake_maps(  # noqa: PLR0913, PLR0917
    positions: ArrayLike,
    corner_points: ArrayLike,
    corner_uvs: ArrayLike,
    corner_triangles: ArrayLike,
    maps: Sequence[str],
    width: int,
    height: int,
    *,
    corner_normals: ArrayLike | None = None,
    corner_tangents: ArrayLike | None = None,
    high_positions: ArrayLike | None = None,
    high_triangles: ArrayLike | None = None,
    high_corner_normals: ArrayLike | None = None,
    occluder_positions: ArrayLike | None = None,
    occluder_triangles: ArrayLike | None = None,
    samples: int = 32,
    max_distance_m: float = 0.25,
    ray_distance_m: float = 0.05,
    cage_distance_m: float | None = None,
    bias_m: float | None = None,
    supersample: int = 1,
    bleed_px: int = 0,
    seed: int = 0,
) -> tuple[dict[str, NDArray[np.float32]], NDArray[np.uint8], dict[str, Any]]:
    """Bake texel-space high-to-low and geometric maps onto a low-poly mesh's primary UV tile."""
    return _kata.kernel_uv_bake_maps(
        positions,
        corner_points,
        corner_uvs,
        corner_triangles,
        list(maps),
        width,
        height,
        corner_normals=corner_normals,
        corner_tangents=corner_tangents,
        high_positions=high_positions,
        high_triangles=high_triangles,
        high_corner_normals=high_corner_normals,
        occluder_positions=occluder_positions,
        occluder_triangles=occluder_triangles,
        samples=samples,
        max_distance_m=max_distance_m,
        ray_distance_m=ray_distance_m,
        cage_distance_m=cage_distance_m,
        bias_m=bias_m,
        supersample=supersample,
        bleed_px=bleed_px,
        seed=seed,
    )


def bake_shadow_sdf(  # noqa: PLR0913, PLR0917
    positions: ArrayLike,
    corner_points: ArrayLike,
    corner_uvs: ArrayLike,
    corner_triangles: ArrayLike,
    width: int,
    height: int,
    angles_deg: Sequence[float],
    *,
    corner_normals: ArrayLike | None = None,
    use_geometric_normals: bool = False,
    corner_bias: ArrayLike | None = None,
    occluder_positions: ArrayLike | None = None,
    occluder_triangles: ArrayLike | None = None,
    keyframe_angles: Sequence[float] | None = None,
    keyframe_masks: ArrayLike | None = None,
    keyframe_mode: str = "replace",
    keyframe_blend: float = 1.0,
    elevation_deg: float = 0.0,
    frame_right: Sequence[float] | None = None,
    frame_up: Sequence[float] | None = None,
    frame_forward: Sequence[float] | None = None,
    self_shadow: bool = False,
    shadow_bias_m: float = 1e-3,
    smooth_sigma_px: float = 1.5,
    monotonic: str = "first_shadow",
    mirror_u: bool = True,
    bleed_px: int = 0,
) -> tuple[NDArray[np.float32], NDArray[np.uint8], dict[str, Any]]:
    """Bake a linear `[0, 1]` directional shadow threshold SDF map onto a mesh's primary UV tile."""
    return _kata.kernel_bake_shadow_sdf(
        positions,
        corner_points,
        corner_uvs,
        corner_triangles,
        width,
        height,
        list(angles_deg),
        corner_normals=corner_normals,
        use_geometric_normals=use_geometric_normals,
        corner_bias=corner_bias,
        occluder_positions=occluder_positions,
        occluder_triangles=occluder_triangles,
        keyframe_angles=None if keyframe_angles is None else list(keyframe_angles),
        keyframe_masks=keyframe_masks,
        keyframe_mode=keyframe_mode,
        keyframe_blend=keyframe_blend,
        elevation_deg=elevation_deg,
        frame_right=frame_right,
        frame_up=frame_up,
        frame_forward=frame_forward,
        self_shadow=self_shadow,
        shadow_bias_m=shadow_bias_m,
        smooth_sigma_px=smooth_sigma_px,
        monotonic=monotonic,
        mirror_u=mirror_u,
        bleed_px=bleed_px,
    )


def bake_threshold_map(
    masks: ArrayLike,
    thresholds: Sequence[float],
    *,
    monotonic: str = "first_shadow",
    uv_mask: ArrayLike | None = None,
    bleed_radius: int = 0,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Bake a linear `[0, 1]` exact-EDT monotonic threshold map from `(N, H, W)` binary sweep masks."""
    return _kata.kernel_bake_threshold_map(
        masks,
        list(thresholds),
        monotonic=monotonic,
        uv_mask=uv_mask,
        bleed_radius=bleed_radius,
    )


def uv_unwrap(  # noqa: PLR0913
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    *,
    seam_edges: ArrayLike | None = None,
    method: str = "slim",
    margin: float = 0.004,
    rotation: str = "cardinal",
    align: str = "min_bbox",
    equalize_scale: bool = True,
    iterations: int = 20,
    grid_size: int = 512,
    pack: bool = True,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Unwrap polygon corners into non-overlapping `[0, 1]^2` UVs and return `(uvs, report)`."""
    return _kata.kernel_uv_unwrap(
        positions,
        face_sizes,
        corners,
        seam_edges=seam_edges,
        method=method,
        margin=margin,
        rotation=rotation,
        align=align,
        equalize_scale=equalize_scale,
        iterations=iterations,
        grid_size=grid_size,
        pack=pack,
    )


def uv_pack(  # noqa: PLR0913
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    corner_uvs: ArrayLike,
    *,
    regions: Mapping[str, ArrayLike] | None = None,
    region_weights: Mapping[str, float] | None = None,
    margin: float = 0.004,
    rotation: str = "cardinal",
    align: str = "keep",
    target_texel_density: float | None = None,
    grid_size: int = 512,
    udim: bool = False,
    stack_mirrors: bool = False,
    stack_groups: Sequence[Sequence[str]] | None = None,
    stack_offset_u: float = 0.0,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Pack existing UV islands into `[0, 1]^2` or multi-tile UDIM layout and return `(uvs, report)`."""
    return _kata.kernel_uv_pack(
        positions,
        face_sizes,
        corners,
        corner_uvs,
        regions=regions,
        region_weights=region_weights,
        margin=margin,
        rotation=rotation,
        align=align,
        target_texel_density=target_texel_density,
        grid_size=grid_size,
        udim=udim,
        stack_mirrors=stack_mirrors,
        stack_groups=None if stack_groups is None else [list(g) for g in stack_groups],
        stack_offset_u=stack_offset_u,
    )


def uv_pack_boxes(  # noqa: PLR0913
    uvs: ArrayLike,
    triangles: ArrayLike,
    items: Sequence[Mapping[str, Any]],
    *,
    pins: Sequence[Mapping[str, Any]] | None = None,
    bounds: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
    margin: float = 0.004,
    rotation: str = "none",
    grid_size: int = 512,
    stack_offset_u: float = 0.0,
) -> NDArray[np.float64]:
    """Pack movable UV islands into `bounds` with docks, pins, symmetry, and stack groups via Rust `BitCanvas`."""
    return _kata.kernel_uv_pack_boxes(
        uvs,
        triangles,
        items,
        pins=pins,
        bounds=bounds,
        margin=margin,
        rotation=rotation,
        grid_size=grid_size,
        stack_offset_u=stack_offset_u,
    )


def uv_rectify(  # noqa: PLR0913
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    *,
    existing_uvs: ArrayLike | None = None,
    selected_faces: ArrayLike | None = None,
    seam_edges: ArrayLike | None = None,
    axis: str = "longest",
    spacing: str = "arc_length",
    preserve_aspect: bool = True,
    handle_tri_tips: bool = True,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Rectify quad strips/grids into axis-aligned UV rectangles and return `(uvs, report)`."""
    return _kata.kernel_uv_rectify(
        positions,
        face_sizes,
        corners,
        existing_uvs=existing_uvs,
        selected_faces=selected_faces,
        seam_edges=seam_edges,
        axis=axis,
        spacing=spacing,
        preserve_aspect=preserve_aspect,
        handle_tri_tips=handle_tri_tips,
    )


def uv_inspect(  # noqa: PLR0913
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    corner_uvs: ArrayLike,
    *,
    regions: Mapping[str, ArrayLike] | None = None,
    face_mask: ArrayLike | None = None,
    resolution: int = 2048,
) -> dict[str, Any]:
    """Compute quantitative UV inspection metrics for a corner UV channel."""
    return _kata.kernel_uv_inspect(
        positions,
        face_sizes,
        corners,
        corner_uvs,
        regions=regions,
        face_mask=face_mask,
        resolution=resolution,
    )
