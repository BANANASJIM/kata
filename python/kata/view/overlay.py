"""Marks over a finished picture: a millimetre grid, the edges and point numbers of cages, and a colour scale."""

from __future__ import annotations

import textwrap
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from xml.sax.saxutils import escape

import numpy as np

from kata.core import packing
from kata.core.value import Image
from kata.kernels import native
from kata.kernels.camera import CameraPlane, resize_image, same_bundle_homography, warp_image
from kata.kernels.color import linear_to_srgb
from kata.view import clip, named, wire
from kata.view import lines as strokes
from kata.view.colorize import is_faceless_curves
from kata.view.plane import PicturePlane, first_hits

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from numpy.typing import NDArray

    from kata.core.value import Geometry
    from kata.view.colorize import Scale

CAGE_LEVEL = 2
_TEXT_PX = 12
_GLYPH_PX = 0.6 * _TEXT_PX
_LINE_PX = 1.35 * _TEXT_PX
_MARGIN_PX = 4
_MIN_NAME_PIXELS = 24
_ANCHOR_QUANTILES = (0.15, 0.85)
_NUMBER_OFFSET_PX = 3
# How far behind the surface under its pixel a mark may lie and still be on it, in pixels, facing and at a slant.
_ON_SURFACE_PX = 1.5
_GRAZING = 0.05
# How far off its own point a ray starts, in lengths of an edge, so that the faces round the point are not in its way.
_OWN_FACES = 1e-3
# How many parts that hide points of a cage are named.
_HIDERS = 3

_INTERSECTION_WIDTH_PX = 2
_INTERSECTION_COLORS = {"edge": "#ff8c00", "cross": "#e62828"}

_STYLE = f"""
text {{ font-size: {_TEXT_PX}px; paint-order: stroke; stroke: #fff; stroke-width: 3; stroke-linejoin: round }}
.right {{ fill: #b35900 }} .up {{ fill: #006d80 }} .caption {{ fill: #000 }}
path {{ stroke-width: 1 }}
path.right {{ fill: none; stroke: #e07000; stroke-opacity: 0.45 }}
path.up {{ fill: none; stroke: #0090a8; stroke-opacity: 0.45 }}
path.cage {{ fill: none; stroke: #14264d; stroke-opacity: 0.75 }}
path.point {{ fill: none; stroke-width: 3; stroke-linecap: round }}
"""
_STYLE += "".join(
    f"path.intersection-{kind} {{ fill: none; stroke: {color}; stroke-width: {_INTERSECTION_WIDTH_PX} }}"
    for kind, color in _INTERSECTION_COLORS.items()
)
# IDs that steps make up have up to 20 digits, too long to stand in a picture or to be read off one.
_SHORT_ID = 10**6
# The numbers of each cage in turn, so that two in one picture are told apart.
_CAGE_COLORS = ("#b0002a", "#0a4fb0", "#1a7a1a", "#7a1fa0")
_STYLE += "".join(
    f"text.cage{i} {{ fill: {color} }} path.cage{i} {{ stroke: {color} }}\n" for i, color in enumerate(_CAGE_COLORS)
)
_TRACE_COLORS = (*_CAGE_COLORS, "#bc5400", "#006e7e", "#a01d74", "#4743ba", "#618000", "#86441e")
_TRACE_PX = 2.5
_DOT_PX = 4
_ARROW_PX = 9
_STYLE += f"""
path.trace {{ fill: none; stroke-width: {_TRACE_PX}; stroke-linecap: round; stroke-linejoin: round }}
circle.start {{ stroke: white; stroke-width: 1.5 }}
polygon.arrow {{ stroke: white; stroke-width: 1; paint-order: stroke }}
"""
_STYLE += "".join(
    f"text.ink{i}, circle.ink{i}, polygon.ink{i} {{ fill: {color} }} path.ink{i} {{ stroke: {color} }}\n"
    for i, color in enumerate(_TRACE_COLORS)
)
_BAR_STEPS = 48
_BAR_STEP_PX = 3
_MAX_U8 = 255
_MAX_U8_F = 255.0
_MAX_U16_F = 65535.0
_NDIM_2D = 2
_NDIM_3D = 3
_LA_CHANNELS = 2
_RGB_CHANNELS = 3
_RGBA_CHANNELS = 4
_VALID_IMAGE_CHANNELS = frozenset({1, 2, 3, 4})
_VALID_COLORSPACES = frozenset({"srgb", "linear"})
BACKDROP_MODES = frozenset({"behind", "blend", "contour"})
_CONTOUR_OUTER_RGB = np.array([230, 40, 40], dtype=np.uint8)
_CONTOUR_INTER_RGB = np.array([255, 140, 0], dtype=np.uint8)
_CHARCOAL = (28, 28, 32)
_WHITE = (255, 255, 255)
_SILHOUETTE_A = (255, 0, 0)
_SILHOUETTE_B = (0, 255, 255)
_NORMAL_RAMP = np.array([_WHITE, (255, 176, 0), (220, 20, 60)])


def smooth_cage(slot: str, cage: Geometry) -> Geometry:
    """The surface a cage subdivides to; its first points are those of the cage, with their IDs."""
    if len(cage.face.get("size", ())) == 0:
        message = f"look['cage'] needs a part with faces, and {slot!r} has none"
        raise ValueError(message)
    corners = {name: None for name in cage.corner if name != "point"}
    mesh, _ = native.subd_evaluate(packing.from_geometry(cage.replace(corner=corners)), CAGE_LEVEL, derivatives=False)
    return packing.to_geometry(mesh)


def cage_edges(cage: Geometry, smooth: Geometry) -> NDArray[np.intp]:
    """The edges of the smooth surface that lie on edges of the cage: where faces of the cage meet or end."""
    quads = smooth.corner["point"].reshape(-1, 4).astype(np.int64)
    parents = np.repeat(np.arange(len(cage.face["size"])), cage.face["size"] * 4 ** (CAGE_LEVEL - 1))
    edges = np.sort(np.stack((quads, np.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2), axis=1)
    order = np.lexsort((edges[:, 0], edges[:, 1]))
    edges, parents = edges[order], np.repeat(parents, 4)[order]
    paired = (edges[1:] == edges[:-1]).all(axis=1)
    inner = np.append(paired & (parents[1:] == parents[:-1]), False)
    first = np.append(True, ~paired)
    kept: NDArray[np.intp] = edges[first & ~inner]
    return kept


def _curve_width(geometry: Geometry) -> float:
    drawn_as_curve = is_faceless_curves(geometry) and "curve_width" in geometry.point
    return float(geometry.point["curve_width"].max()) if drawn_as_curve else 0.0


def _under(
    pixels: NDArray[np.float64], drawn: Mapping[str, Any]
) -> tuple[NDArray[np.intp], NDArray[np.float32], NDArray[np.float32]]:
    """The part, depth and normal a picture shows at these positions in it; just outside an outline, those beside it.

    The part is -1, and the depth minus infinity, where nothing is near.
    """
    column, row = pixels.astype(np.intp).T
    around = np.pad(np.where(np.isfinite(drawn["depth"]), drawn["depth"], -np.inf), 1, constant_values=-np.inf)
    near = np.stack([around[row + down, column + across] for down in range(3) for across in range(3)])
    own = 4
    chosen = np.where(np.isfinite(near[own]), own, near.argmax(axis=0))
    depth = np.take_along_axis(near, chosen[None], axis=0)[0]
    found = np.isfinite(depth)
    row, column = np.where(found, row + chosen // 3 - 1, 0), np.where(found, column + chosen % 3 - 1, 0)
    return np.where(found, drawn["id"][row, column, 0], -1), depth, drawn["normal"][row, column]


def _turned_away(
    plane: PicturePlane,
    smooth: Geometry,
    inside: NDArray[np.intp],
    sides: Literal["front", "back"] | None,
    equation: NDArray[np.float32] | None,
) -> NDArray[np.bool_]:
    """Which of these points of a surface it does not show itself: another layer is before them, however near.

    With `sides`, faces turned the other way are not drawn. They hide nothing, and their points do not show.
    """
    points = smooth.point["position"].astype(np.float64)
    ray = plane.nearest(points) - points
    length = np.linalg.norm(ray, axis=1)
    ray /= length[:, None]
    quads = smooth.corner["point"].reshape(-1, 4)
    a, b, c, d = np.moveaxis(points[quads], 1, 0)
    drawn = np.ones(len(points), dtype=bool)
    if sides is not None:
        front = (np.cross(c - a, d - b) * ray[quads[:, 0]]).sum(axis=1) > 0
        drawn[:] = False
        drawn[quads[front == (sides == "front")]] = True
    clear = _OWN_FACES * float(np.median(np.linalg.norm(b - a, axis=1)))
    # These rays run to the viewer, so what turns its front to the picture turns its back to them.
    toward: dict[str | None, Literal["front", "back"] | None] = {None: None, "front": "back", "back": "front"}
    ray, start, length = ray[inside], (points + clear * ray)[inside], length[inside]
    covered: NDArray[np.bool_] = first_hits(smooth, start, ray, drawn=toward[sides], equation=equation) < length - clear
    return covered | ~drawn[inside]


def _seen(
    plane: PicturePlane, at: tuple[NDArray[np.float64], NDArray[np.float64]], drawn: Mapping[str, Any]
) -> tuple[NDArray[np.bool_], NDArray[np.intp]]:
    """Which points, at these pixels and depths in the picture, are on or before what it shows, and the part there."""
    pixels, depth = at
    part, shown, normal = _under(pixels, drawn)
    facing = np.abs(normal @ plane.forward).clip(_GRAZING, 1)
    slack = _ON_SURFACE_PX * plane.pixel_m(depth) * (1 + np.sqrt(1 - facing**2) / facing)
    # A curve drawn on the surface lies above it by up to its width, and is not in the way of a mark there.
    slack += np.array([*map(_curve_width, drawn["shown"]), 0.0])[part]
    return depth <= shown + slack, part


@dataclass(frozen=True)
class Backdrop:
    """Display-only backdrop image and compositing parameters."""

    pixels: NDArray[np.uint8]
    camera: Mapping[str, Any] | None = None
    mode: Literal["behind", "blend", "contour"] = "behind"
    opacity: float = 0.5


@dataclass(frozen=True)
class Marks:
    """What to mark: cages with their smooth surfaces, a grid, a scale; and which sides of faces the picture has."""

    cages: Mapping[str, tuple[Geometry, Geometry]]
    grid: bool
    scale: Scale | None
    drawn: Literal["front", "back"] | None
    wireframe: bool = False
    poles: bool = False
    names: Mapping[str, named.Labels] = field(default_factory=dict)
    """Original parts and the regions to label on each one."""
    backdrop: Backdrop | None = None
    clip: NDArray[np.float32] | None = None


def contour(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Foreground pixels with at least one of their four neighbours outside."""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return mask & ~interior


def silhouette_overlay(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> NDArray[np.uint8]:
    out = np.full((*a.shape, _RGB_CHANNELS), _CHARCOAL, dtype=np.uint8)
    out[a & ~b] = _SILHOUETTE_A
    out[b & ~a] = _SILHOUETTE_B
    out[a & b] = _WHITE
    return out


def normal_overlay(
    a: NDArray[Any], b: NDArray[Any], overlap: NDArray[np.bool_], max_angle_deg: float
) -> NDArray[np.uint8]:
    """Compare signed XYZ normals only where both pictures show a surface with a defined direction."""
    rows, cols = np.nonzero(overlap)
    first, second = a[rows, cols].astype(np.float64), b[rows, cols].astype(np.float64)
    squared_a, squared_b = np.vecdot(first, first), np.vecdot(second, second)
    valid = np.isfinite(squared_a) & np.isfinite(squared_b) & (squared_a > 0) & (squared_b > 0)
    # Normalize the dot directly so identical vectors stay white even at very small angle scales.
    dot = np.vecdot(first[valid], second[valid]) / np.sqrt(squared_a[valid] * squared_b[valid])
    degrees = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    scale = np.minimum(degrees, max_angle_deg) / max_angle_deg
    colors = np.column_stack([np.interp(scale, (0, 0.5, 1), channel) for channel in _NORMAL_RAMP.T])
    out = np.full((*overlap.shape, _RGB_CHANNELS), _CHARCOAL, dtype=np.uint8)
    out[rows[valid], cols[valid]] = np.rint(colors)
    return out


def blend_overlay(
    backdrop_rgb: NDArray[np.uint8],
    model_rgb: NDArray[np.uint8],
    foreground: NDArray[np.bool_],
    opacity: float,
) -> NDArray[np.uint8]:
    """Blend `model_rgb` over `backdrop_rgb` on `foreground` pixels; leave outside pixels untouched."""
    alpha = np.float32(opacity)
    mixed = np.rint(model_rgb.astype(np.float32) * alpha + backdrop_rgb.astype(np.float32) * (np.float32(1.0) - alpha))
    return np.ascontiguousarray(np.where(foreground[..., None], mixed.astype(np.uint8), backdrop_rgb))


def contour_overlay(
    backdrop_rgb: NDArray[np.uint8],
    model_rgb: NDArray[np.uint8],
    part_id: NDArray[np.int32],
    curve_parts: Sequence[bool],
) -> NDArray[np.uint8]:
    """Draw 2 px outer silhouettes (`#e62828`) and 1 px inter-part lines (`#ff8c00`), plus curve ribbons directly."""
    bg = part_id < 0
    if curve_parts:
        curve_lut = np.asarray(curve_parts, dtype=bool)
        curve_mask = (~bg) & curve_lut[np.maximum(part_id, 0)]
    else:
        curve_mask = np.zeros(part_id.shape, dtype=bool)
    surface = (~bg) & (~curve_mask)
    out = backdrop_rgb.copy()
    if surface.any():
        outer = np.zeros(part_id.shape, dtype=bool)
        h_outer = (surface[:, :-1] & bg[:, 1:]) | (bg[:, :-1] & surface[:, 1:])
        v_outer = (surface[:-1, :] & bg[1:, :]) | (bg[:-1, :] & surface[1:, :])
        outer[:, :-1] |= h_outer
        outer[:, 1:] |= h_outer
        outer[:-1, :] |= v_outer
        outer[1:, :] |= v_outer

        inter = np.zeros(part_id.shape, dtype=bool)
        inter[:, :-1] |= surface[:, :-1] & surface[:, 1:] & (part_id[:, :-1] != part_id[:, 1:])
        inter[:-1, :] |= surface[:-1, :] & surface[1:, :] & (part_id[:-1, :] != part_id[1:, :])

        if inter.any():
            out[inter] = _CONTOUR_INTER_RGB
        if outer.any():
            out[outer] = _CONTOUR_OUTER_RGB
    if curve_mask.any():
        out[curve_mask] = model_rgb[curve_mask]
    return np.ascontiguousarray(out)


def _channel_to_u8(arr: NDArray[Any], *, to_srgb: bool, name: str) -> NDArray[np.uint8]:
    if arr.dtype == np.uint8:
        if not to_srgb:
            return arr
        return np.rint(linear_to_srgb(arr.astype(np.float64) / _MAX_U8_F) * _MAX_U8_F).astype(np.uint8)
    if arr.dtype == np.uint16:
        unit = arr.astype(np.float64) / _MAX_U16_F
        encoded = linear_to_srgb(unit) if to_srgb else unit
        return np.rint(encoded * _MAX_U8_F).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        if not bool(np.isfinite(arr).all()):
            message = f"{name} contains non-finite pixel values"
            raise ValueError(message)
        unit = np.clip(arr.astype(np.float64), 0.0, 1.0)
        encoded = linear_to_srgb(unit) if to_srgb else unit
        return np.rint(encoded * _MAX_U8_F).astype(np.uint8)
    message = f"{name} has unsupported pixel dtype {arr.dtype}; expected uint8, uint16, or float"
    raise ValueError(message)


def _split_channels(arr: NDArray[Any], name: str) -> tuple[NDArray[Any], NDArray[Any] | None]:
    if arr.ndim == _NDIM_2D:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            message = f"{name} dimensions must be positive, got {arr.shape}"
            raise ValueError(message)
        return np.repeat(arr[:, :, None], _RGB_CHANNELS, axis=2), None
    if arr.ndim == _NDIM_3D and arr.shape[2] in _VALID_IMAGE_CHANNELS:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            message = f"{name} dimensions must be positive, got {arr.shape}"
            raise ValueError(message)
        channels = arr.shape[2]
        if channels == 1:
            return np.repeat(arr, _RGB_CHANNELS, axis=2), None
        if channels == _LA_CHANNELS:
            return np.repeat(arr[:, :, :1], _RGB_CHANNELS, axis=2), arr[:, :, 1]
        if channels == _RGB_CHANNELS:
            return arr, None
        return arr[:, :, :_RGB_CHANNELS], arr[:, :, _RGB_CHANNELS]
    message = f"{name} pixels must have shape (H, W) or (H, W, 1|2|3|4), got {arr.shape}"
    raise ValueError(message)


def pixels_to_rgba_u8(
    pixels: Any,
    colorspace: str = "srgb",
    *,
    encode_linear: bool = True,
    name: str = "image",
) -> NDArray[np.uint8]:
    """Normalize 1/2/3/4-channel `uint8`/`uint16`/float pixels into contiguous sRGB `uint8` RGBA.

    When `encode_linear` is True and `colorspace == "linear"`, applies IEC 61966-2-1 sRGB encoding to RGB channels
    while preserving straight alpha linearly.
    """
    if encode_linear and colorspace not in _VALID_COLORSPACES:
        message = f"{name} has unknown colorspace {colorspace!r}; expected 'srgb' or 'linear'"
        raise ValueError(message)
    arr = np.asarray(pixels)
    rgb_in, alpha_in = _split_channels(arr, name)
    to_srgb = encode_linear and colorspace == "linear"
    out = np.empty((*arr.shape[:2], _RGBA_CHANNELS), dtype=np.uint8)
    out[..., :_RGB_CHANNELS] = _channel_to_u8(rgb_in, to_srgb=to_srgb, name=name)
    out[..., _RGB_CHANNELS] = _MAX_U8 if alpha_in is None else _channel_to_u8(alpha_in, to_srgb=False, name=name)
    return out


def _flatten_alpha_over(pixels_rgba: NDArray[np.uint8], fill_rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    alpha_u8 = pixels_rgba[..., _RGB_CHANNELS]
    if bool((alpha_u8 == _MAX_U8).all()):
        return np.ascontiguousarray(pixels_rgba[..., :_RGB_CHANNELS])
    alpha = alpha_u8.astype(np.float32)[..., None] / np.float32(_MAX_U8_F)
    rgb = pixels_rgba[..., :_RGB_CHANNELS].astype(np.float32)
    bg = fill_rgb.astype(np.float32).reshape(1, 1, _RGB_CHANNELS)
    return np.ascontiguousarray(np.rint(rgb * alpha + bg * (np.float32(1.0) - alpha)).astype(np.uint8))


def _backdrop_for_frame(drawn: Mapping[str, Any], backdrop: Backdrop, size: tuple[int, int]) -> NDArray[np.uint8]:
    fill_rgb = np.rint(np.clip(drawn["look"]["background"], 0.0, 1.0) * _MAX_U8).astype(np.uint8)
    src_rgb = (
        _flatten_alpha_over(backdrop.pixels, fill_rgb)
        if backdrop.pixels.shape[2] == _RGBA_CHANNELS
        else backdrop.pixels
    )
    if backdrop.camera is None:
        return resize_image(src_rgb, size)
    ref_h, ref_w = src_rgb.shape[:2]
    ref_plane = CameraPlane(backdrop.camera, (ref_w, ref_h))
    dst_plane = CameraPlane(drawn["camera"], size)
    homography = same_bundle_homography(ref_plane, dst_plane)
    return warp_image(src_rgb, homography, size, fill=fill_rgb)


def _composite_backdrop(
    drawn: dict[str, Any], shown: Mapping[str, Geometry], backdrop: Backdrop, size: tuple[int, int]
) -> None:
    bg_rgb = _backdrop_for_frame(drawn, backdrop, size)
    part_id = drawn["id"][..., 0]
    fg = part_id >= 0
    curve_parts = [is_faceless_curves(shown[slot]) for slot in drawn["parts"]]
    for name in {"color", "present"} & drawn.keys():
        model_rgb = drawn[name][..., :3]
        if backdrop.mode == "behind":
            rgb = np.where(fg[..., None], model_rgb, bg_rgb)
        elif backdrop.mode == "blend":
            rgb = blend_overlay(bg_rgb, model_rgb, fg, backdrop.opacity)
        else:
            rgb = contour_overlay(bg_rgb, model_rgb, part_id, curve_parts)
        out = np.empty_like(drawn[name])
        out[..., :3] = rgb
        out[..., 3] = _MAX_U8
        drawn[name] = out


def _printable(text: str) -> str:
    return text.encode("ascii", "backslashreplace").decode()


class _Layer:
    """SVG marks of one image. Text keeps clear of the text that is there."""

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.marks: list[str] = []
        self.taken = np.zeros((height, width), dtype=bool)

    def lines(self, style: str, segments: NDArray[np.float64]) -> None:
        drawn = "".join(f"M{x:.1f} {y:.1f}L{u:.1f} {v:.1f}" for x, y, u, v in segments.reshape(-1, 4).tolist())
        self.marks.append(f'<path class="{style}" d="{drawn}"/>')

    def text(self, style: str, x: float, y: float, text: str, *, clearance: int | None = None) -> bool:
        """Write from this left end of its baseline. Require free space around the text if given."""
        text = _printable(text)
        end = x + len(text) * _GLYPH_PX
        pad = clearance or 0
        box = (
            slice(max(int(y) - _TEXT_PX - pad, 0), int(y) + 2 + pad),
            slice(max(int(x) - pad, 0), int(end) + 1 + pad),
        )
        if clearance is not None and (y < _TEXT_PX or end > self.width or self.taken[box].any()):
            return False
        self.taken[box] = True
        self.marks.append(f'<text class="{style}" x="{x:.1f}" y="{y:.1f}">{escape(text)}</text>')
        return True

    def bar(self, x: float, y: float, colors: Sequence[str]) -> None:
        self.marks += [
            f'<rect x="{x + i * _BAR_STEP_PX:.1f}" y="{y - _TEXT_PX + 2:.1f}" width="{_BAR_STEP_PX}.2" '
            f'height="{_TEXT_PX}" fill="{color}"/>'
            for i, color in enumerate(colors)
        ]

    def raster(self) -> NDArray[np.uint8]:
        """The marks as straight-alpha RGBA pixels."""
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}">'
            f"<style>{_STYLE}</style>{''.join(self.marks)}</svg>"
        )
        return native.svg_raster(svg, self.width, self.height)


def _over(pixels: NDArray[np.uint8], marks: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """The marks laid over an opaque 8-bit image."""
    alpha = marks[..., 3:] / np.float32(255)
    out = pixels.copy()
    out[..., :3] = np.rint(pixels[..., :3] * (1 - alpha) + marks[..., :3] * alpha)
    return out


def intersection_overlay(image: Image, camera: Mapping[str, Any], segments: Sequence[Mapping[str, Any]]) -> Image:
    """Draw frustum-clipped world-space segments above the finished display image."""
    if not segments:
        return image
    pixels = pixels_to_rgba_u8(image.pixels, image.colorspace, encode_linear=True, name="intersection background")
    height, width = pixels.shape[:2]
    plane = CameraPlane(camera, (width, height))
    marks = _Layer(width, height)
    for kind in _INTERSECTION_COLORS:
        endpoints = [(row["p0"], row["p1"]) for row in segments if row["kind"] == kind]
        if endpoints:
            _, visible = strokes.clipped(plane, np.asarray(endpoints, dtype=np.float64))
            projected, _ = plane.pixels(visible)
            marks.lines(f"intersection-{kind}", projected)
    return Image(_over(pixels, marks.raster()), "srgb")


def _draw_grid(marks: _Layer, plane: PicturePlane) -> str:
    to_mm = np.linalg.inv(np.c_[plane.to_pixels, [0, 0, 1]])[:, :2]
    ends = np.array([[x, y, 1] for x in (0, marks.width) for y in (0, marks.height)]) @ to_mm
    low, high = ends.min(axis=0), ends.max(axis=0)
    step = plane.grid_mm
    for axis, style in enumerate(("right", "up")):
        at = np.arange(np.ceil(low[axis] / step), np.floor(high[axis] / step) + 1) * step
        lines = np.ones((len(at), 2, 3))
        lines[..., axis] = at[:, None]
        lines[..., 1 - axis] = low[1 - axis], high[1 - axis]
        pixels = lines @ plane.to_pixels
        marks.lines(style, pixels)
        for value, (x, y) in zip(at.tolist(), pixels.min(axis=1).tolist(), strict=True):
            left, base = (x + 2, _TEXT_PX) if axis == 0 else (2, y - 2)
            marks.text(style, left, base, f"{value + 0:g}")
    note = f"mm: right is {plane.axis(plane.right)}, up is {plane.axis(plane.up)}"
    return note if plane.parallel else f"{note}, at the depth of look_at"


def _draw_cage(
    marks: _Layer, plane: PicturePlane, part: tuple[Geometry, Geometry], drawn: Mapping[str, Any], style: str
) -> str:
    """Draw the lines and numbers that fit, and say what became of the points in the picture."""
    cage, smooth = part
    pixels, depth = plane.pixels(smooth.point["position"])
    ahead = plane.parallel | (depth > 0)
    if drawn["clip"] is not None:
        ahead &= clip.distances(smooth.point["position"], drawn["clip"]) >= 0
    inside = np.flatnonzero(((pixels >= 0) & (pixels < plane.size)).all(axis=1) & ahead)
    shows, over = _seen(plane, (pixels[inside], depth[inside]), drawn)
    itself = _turned_away(plane, smooth, inside, drawn["sides"], drawn["clip"])
    shows &= ~itself
    seen, crossing = np.zeros((2, len(pixels)), dtype=bool)
    seen[inside[shows]] = True
    crossing[:] = ahead
    crossing[inside[~shows]] = False
    edges = cage_edges(cage, smooth)
    marks.lines("cage", pixels[edges[seen[edges].any(axis=1) & crossing[edges].all(axis=1)]])
    used = np.isin(inside, cage.corner["point"])
    rows = inside[used & shows]
    marks.lines(f"point {style}", np.repeat(pixels[rows], 2, axis=0))
    beside = pixels[rows] + [_NUMBER_OFFSET_PX, -_NUMBER_OFFSET_PX]
    names = [str(point) if point < _SHORT_ID else f"#{row}" for row, point in enumerate(cage.point["id"].tolist())]
    fit = [
        marks.text(style, x, y, names[row], clearance=0)
        for row, (x, y) in zip(rows.tolist(), beside.tolist(), strict=True)
    ]
    said = [f"{sum(fit)} of {used.sum()} points here numbered"]
    if not all(fit):
        said.append(f"{len(fit) - sum(fit)} without room, zoom in")
    if turned := (used & itself).sum():
        said.append(f"{turned} on unseen sides of the cage")
    hiders = [f"hidden by {slot}" for slot in drawn["parts"]] + ["over nothing drawn"]
    hidden = Counter(over[used & ~shows & ~itself].tolist())
    said += [f"{count} {hiders[index]}" for index, count in hidden.most_common(_HIDERS)]
    if more := sum(hidden.values()) - sum(count for _, count in hidden.most_common(_HIDERS)):
        said.append(f"{more} by others")
    return ", ".join(said)


def _anchors(at: NDArray[np.float64]) -> Iterator[tuple[float, float]]:
    """Snap the centroid and four off-centre targets to actual pixels, even on bent or split regions."""
    centre = at.mean(axis=0)

    def nearest(target: NDArray[np.float64]) -> tuple[float, float]:
        delta = at - target
        x, y = at[np.vecdot(delta, delta).argmin()]
        return x, y

    yield nearest(centre)
    for axis in np.argsort(-np.ptp(at, axis=0)):
        for value in np.quantile(at[:, axis], _ANCHOR_QUANTILES):
            target = centre.copy()
            target[axis] = value
            yield nearest(target)


def _place_name(marks: _Layer, style: str, name: str, at: NDArray[np.float64]) -> bool:
    width = len(_printable(name)) * _GLYPH_PX
    for x, y in _anchors(at):
        left = max(0, min(x - width / 2, marks.width - width))
        if y + _TEXT_PX / 3 + 2 <= marks.height and marks.text(style, left, y + _TEXT_PX / 3, name, clearance=0):
            return True
    return False


def _direction(marks: _Layer, style: str, edges: NDArray[np.float64], *, start: bool) -> None:
    if start:
        x, y = edges[0, 0]
        marks.marks.append(f'<circle class="start {style}" cx="{x:.1f}" cy="{y:.1f}" r="{_DOT_PX}"/>')
    a, b = edges[len(edges) * 2 // 3]
    direction = b - a
    length = float(np.linalg.norm(direction))
    if length > 0:
        along = direction * (_ARROW_PX / length)
        across = np.array([-along[1], along[0]]) / 2
        points = [a + along / 2, a - along / 2 + across, a - along / 2 - across]
        vertices = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        marks.marks.append(f'<polygon class="arrow {style}" points="{vertices}"/>')


def _label_line(marks: _Layer, style: str, name: str, at: NDArray[np.float64]) -> bool:
    width = len(_printable(name)) * _GLYPH_PX
    anchors = (at[0], at[-1], *_anchors(at))
    for gap in (_LINE_PX, 2 * _LINE_PX, 3 * _LINE_PX):
        for x, y in anchors:
            for dx, dy in ((-gap, 0), (gap, 0), (0, -gap), (0, gap)):
                left = x + dx - (width if dx < 0 else 0 if dx > 0 else width / 2)
                base = y + dy + _TEXT_PX / 3
                if left < _MARGIN_PX or base > marks.height - _MARGIN_PX:
                    continue
                xx, yy = x + dx, y + dy
                leader = np.s_[int(min(y, yy)) : int(max(y, yy)) + 1, int(min(x, xx)) : int(max(x, xx)) + 1]
                if marks.taken[leader].sum() > _DOT_PX:
                    continue
                if marks.text(style, left, base, name, clearance=_MARGIN_PX // 2):
                    marks.lines(style, np.array([[[x, y], [xx, yy]]]))
                    marks.taken[leader] = True
                    return True
    return False


def _draw_lines(
    marks: _Layer, requested: Marks, plane: PicturePlane, drawn: Mapping[str, Any]
) -> tuple[list[tuple[str, str]], dict[str, dict[str, str]]]:
    directions = []
    omitted: dict[str, dict[str, str]] = {}
    for slot, labels in requested.names.items():
        paths = labels.lines
        missed = labels.untraced.copy()
        omitted[slot] = missed
        if slot not in drawn["parts"] or not paths:
            missed.update(dict.fromkeys(paths, "hidden"))
            continue
        owner = drawn["parts"].index(slot)
        shown = drawn["shown"][owner]
        line, edges, depth, starts = strokes.samples(plane, labels, shown)
        centers = edges.mean(axis=1)
        centers = np.clip(centers, 0, np.nextafter(plane.size, 0))
        seen, part = _seen(plane, (centers, depth), drawn)
        visible = seen & (part == owner)
        if requested.clip is not None:
            visible &= clip.distances(plane.unproject(centers, depth), requested.clip) >= 0
        column, row = centers[visible].astype(np.intp).T
        reserved = marks.taken[row, column]
        marks.taken[row, column] = True
        traced = np.zeros(len(paths), dtype=bool)
        lengths = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
        sizes = np.bincount(line, weights=lengths * visible, minlength=len(paths))
        in_frame = np.bincount(line, minlength=len(paths))
        names = list(paths)
        for index in np.argsort(-sizes, kind="stable"):
            name = names[index]
            if not in_frame[index]:
                missed[name] = "out of frame" if shown.edge[f"region/{name}"].any() else "hidden"
                continue
            keep = visible & (line == index)
            if sizes[index] < 2 * _DOT_PX:
                missed[name] = "too short" if keep.any() else "occluded"
                continue
            style = f"ink{index % len(_TRACE_COLORS)}"
            if not _label_line(marks, style, name, centers[keep]):
                missed[name] = "no room"
                continue
            traced[index] = True
            segments = edges[keep]
            marks.lines(f"trace {style}", segments)
            directions.append((style, segments, bool(starts[keep].any())))
        # Leave room for face labels where lines did not fit.
        marks.taken[row, column] = reserved
        keep = traced[line[visible]]
        marks.taken[row[keep], column[keep]] = True
    for style, segments, start in directions:
        _direction(marks, style, segments, start=start)
    captions = [
        ("caption", text)
        for slot, labels in requested.names.items()
        for text in _line_captions(slot, labels, omitted[slot])
    ]
    return captions, {slot: reasons for slot, reasons in omitted.items() if reasons}


def _line_captions(slot: str, labels: named.Labels, missed: Mapping[str, str]) -> Iterator[str]:
    if len(labels.untraced) == 1:
        yield next(iter(labels.untraced.values()))
    elif labels.untraced:
        yield f"{slot}: cannot trace {len(labels.untraced)} edge regions. See report.unlabeled_lines."
    if count := len(labels.lines):
        written = len(labels.lines.keys() - missed.keys())
        noun = "line" if count == 1 else "lines"
        said = f"{slot}: {written} of {count} {noun} here. Dot at start, arrow follows trace_loop."
        if without_room := sum(reason == "no room" for reason in missed.values()):
            said += f" {without_room} without room, narrow names or zoom in."
        yield said


def _draw_names(
    marks: _Layer, requested: Marks, shown: Mapping[str, Geometry], drawn: Mapping[str, Any]
) -> list[tuple[str, str]]:
    """Prioritize visible area across all parts, independent of the slot order."""
    labels: list[tuple[str, str, NDArray[np.float64]]] = []
    counts: dict[str, tuple[str, int, int]] = {}
    for index, (slot, regions) in enumerate(requested.names.items(), start=len(requested.cages)):
        if slot not in drawn["parts"] or not regions.pieces:
            continue
        style = f"cage{index % len(_CAGE_COLORS)}"
        row, column = np.nonzero(drawn["id"][..., 0] == drawn["parts"].index(slot))
        names, on, every = named.names_at(shown[slot], drawn["id"][row, column, 1].astype(np.intp), regions)
        if not every:
            continue
        seen = np.bincount(on[on >= 0], minlength=len(names))
        eligible = np.flatnonzero(seen >= _MIN_NAME_PIXELS)
        counts[slot] = style, every, len(eligible)
        order = np.argsort(on, kind="stable")
        ends = np.cumsum(seen) + np.count_nonzero(on < 0)
        for piece in eligible:
            rows = order[ends[piece] - seen[piece] : ends[piece]]
            labels.append((slot, names[piece], np.column_stack((column[rows], row[rows])) + 0.5))

    written: Counter[str] = Counter()
    for slot, name, at in sorted(labels, key=lambda item: -len(item[2])):
        written[slot] += _place_name(marks, counts[slot][0], name, at)
    captions = []
    for slot, (style, every, eligible_count) in counts.items():
        said = f"{slot}: {written[slot]} of {every} names here"
        if missing := eligible_count - written[slot]:
            said += f", {missing} without room, zoom in or leave some out with only"
        captions.append((style, said))
    return captions


def _draw_scale(marks: _Layer, y: float, scale: Scale) -> str:
    left, right = f"{scale.attribute}: {scale.low:.4g}", f"{scale.high:.4g}; {scale.values}"
    start = _MARGIN_PX + (len(left) + 1) * _GLYPH_PX
    marks.text("caption", _MARGIN_PX, y, left)
    marks.bar(start, y, scale.colors(_BAR_STEPS))
    marks.text("caption", start + _BAR_STEPS * _BAR_STEP_PX + _GLYPH_PX, y, right)
    return f"{left} to {right}"


def _encode_png(
    drawn: dict[str, Any], captions: Sequence[tuple[str, str]], scale: Scale | None, width: int
) -> list[str]:
    lines = len(captions) + (scale is not None)
    image = drawn.get("present", drawn["color"])
    if lines == 0:
        drawn["png"] = native.encode_image(image, "png")
        return []
    strip = _Layer(width, round(lines * _LINE_PX) + 2 * _MARGIN_PX)
    feet = [_MARGIN_PX + _TEXT_PX - 2 + line * _LINE_PX for line in range(lines)]
    words = [_draw_scale(strip, feet.pop(0), scale)] if scale else []
    for y, (style, caption) in zip(feet, captions, strict=True):
        strip.text(style, _MARGIN_PX, y, caption)
    paper = np.full((strip.height, width, 4), 255, dtype=np.uint8)
    drawn["png"] = native.encode_image(np.concatenate([image, _over(paper, strip.raster())]), "png")
    return words


def mark(drawn: dict[str, Any], shown: Mapping[str, Geometry], marks: Marks) -> list[str]:
    """Mark the display channels of a render, and caption its PNG in a strip below. Returns the captions."""
    height, width = drawn["depth"].shape
    if marks.backdrop is not None:
        _composite_backdrop(drawn, shown, marks.backdrop, (width, height))
    plane = PicturePlane(drawn["camera"], (width, height))
    scene = drawn | {"shown": [shown[slot] for slot in drawn["parts"]], "sides": marks.drawn, "clip": marks.clip}
    if marks.wireframe or marks.poles:
        mesh = wire.raster(plane, scene["shown"], drawn["id"], wireframe=marks.wireframe, poles=marks.poles)
        for name in {"color", "present"} & drawn.keys():
            drawn[name] = _over(drawn[name], mesh)
    picture = _Layer(width, height)
    captions = [("caption", _draw_grid(picture, plane))] if marks.grid else []
    for index, (slot, part) in enumerate(marks.cages.items()):
        style = f"cage{index % len(_CAGE_COLORS)}"
        said = _draw_cage(picture, plane, part, scene, style)
        known = part[0].point["id"] < _SHORT_ID
        kinds = [f"numbers are point IDs of {slot}"] if known.any() else []
        kinds += [] if known.all() else [f'#n is the point {slot}.point["id"][n]']
        captions += [(style, "; ".join(kinds)), (style, said)]
    names, omitted = _draw_lines(picture, marks, plane, scene)
    if marks.names:
        drawn["report"]["unlabeled_lines"] = omitted
    names += _draw_names(picture, marks, shown, drawn)
    if picture.marks:
        over = picture.raster()
        for name in {"color", "present"} & drawn.keys():
            drawn[name] = _over(drawn[name], over)
    columns = max(1, int((width - 2 * _MARGIN_PX) / _GLYPH_PX))
    lines = [(style, line) for style, text in names for line in textwrap.wrap(_printable(text), columns)]
    scale = _encode_png(drawn, captions + lines, marks.scale, width)
    return scale + [text for _, text in captions + names]
