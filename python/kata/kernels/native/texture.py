from __future__ import annotations

from typing import TYPE_CHECKING

from kata import _kata

if TYPE_CHECKING:
    from collections.abc import Sequence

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
