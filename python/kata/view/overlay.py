"""Marks over a finished picture: a millimetre grid, the edges and point numbers of cages, and a colour scale."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np

from kata.core import packing
from kata.kernels import native
from kata.view.colorize import is_faceless_curves
from kata.view.plane import PicturePlane

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.core.value import Geometry
    from kata.view.colorize import Scale

CAGE_LEVEL = 2
_TEXT_PX = 12
_GLYPH_PX = 0.6 * _TEXT_PX
_LINE_PX = 1.35 * _TEXT_PX
_MARGIN_PX = 4
_NUMBER_OFFSET_PX = 3
_GRID_PX = 40
_GRID_STEPS = (1, 2, 5, 10)
# How far behind the surface under its pixel a mark may lie and still be on it, in pixels, facing and at a slant.
_ON_SURFACE_PX = 1.5
_GRAZING = 0.05
# How many parts that hide points of a cage are named.
_HIDERS = 3

_STYLE = f"""
text {{ font-size: {_TEXT_PX}px; paint-order: stroke; stroke: #fff; stroke-width: 3; stroke-linejoin: round }}
.right {{ fill: #b35900 }} .up {{ fill: #006d80 }} .caption {{ fill: #000 }}
path {{ stroke-width: 1 }}
path.right {{ fill: none; stroke: #e07000; stroke-opacity: 0.45 }}
path.up {{ fill: none; stroke: #0090a8; stroke-opacity: 0.45 }}
path.cage {{ fill: none; stroke: #14264d; stroke-opacity: 0.75 }}
path.point {{ fill: none; stroke-width: 3; stroke-linecap: round }}
"""
# The numbers of each cage in turn, so that two in one picture are told apart.
_CAGE_COLORS = ("#b0002a", "#0a4fb0", "#1a7a1a", "#7a1fa0")
_STYLE += "".join(
    f"text.cage{i} {{ fill: {color} }} path.cage{i} {{ stroke: {color} }}\n" for i, color in enumerate(_CAGE_COLORS)
)
_BAR_STEPS = 48
_BAR_STEP_PX = 3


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


def _turn(corners: NDArray[np.float64]) -> NDArray[np.float64]:
    """Which way round polygons of pixel positions run, as a sign: two that show the same side have the same."""
    x, y = np.moveaxis(corners, -1, 0)
    turn: NDArray[np.float64] = np.sign((x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1))
    return turn


@dataclass(frozen=True)
class _Under:
    """What a picture shows under some pixel positions; just outside an outline, the surface beside it."""

    part: NDArray[np.intp]
    depth: NDArray[np.float32]
    facing: NDArray[np.float32]
    turn: NDArray[np.float64]


def _under(plane: PicturePlane, pixels: NDArray[np.float64], drawn: Mapping[str, Any]) -> _Under:
    """`pixels` lie in the picture. `part` is -1, and `depth` minus infinity, where nothing is near."""
    column, row = pixels.astype(np.intp).T
    around = np.pad(np.where(np.isfinite(drawn["depth"]), drawn["depth"], -np.inf), 1, constant_values=-np.inf)
    near = np.stack([around[row + down, column + across] for down in range(3) for across in range(3)])
    own = 4
    chosen = np.where(np.isfinite(near[own]), own, near.argmax(axis=0))
    depth = np.take_along_axis(near, chosen[None], axis=0)[0]
    row, column = row + chosen // 3 - 1, column + chosen % 3 - 1
    row, column = np.where(np.isfinite(depth), row, 0), np.where(np.isfinite(depth), column, 0)
    part, triangle = np.where(np.isfinite(depth)[:, None], drawn["id"][row, column], -1).T
    turn = np.zeros(len(pixels))
    for index, geometry in enumerate(drawn["shown"]):
        here = part == index
        # A curve faces every way.
        if here.any() and not is_faceless_curves(geometry):
            corners = geometry.point["position"][packing.triangles(geometry)[triangle[here]]]
            turn[here] = _turn(plane.pixels(corners)[0])
    facing = np.abs(drawn["normal"][row, column] @ plane.forward).clip(_GRAZING, 1)
    return _Under(part, depth, facing, turn)


def _seen(
    plane: PicturePlane,
    smooth: Geometry,
    placed: tuple[NDArray[np.float64], NDArray[np.float64]],
    inside: NDArray[np.intp],
    drawn: Mapping[str, Any],
) -> tuple[NDArray[np.bool_], NDArray[np.intp]]:
    """Of the points of a surface that lie in the picture, which are not behind something, and the part shown there."""
    pixels, depth = placed
    quads = smooth.corner["point"].reshape(-1, 4)
    turn = _turn(pixels[quads])
    ways = np.zeros((2, len(pixels)), dtype=bool)
    for way, sign in zip(ways, (1, -1), strict=True):
        way[quads[turn == sign]] = True
    under = _under(plane, pixels[inside], drawn)
    slack = _ON_SURFACE_PX * plane.pixel_m(depth[inside]) * (1 + np.sqrt(1 - under.facing**2) / under.facing)
    # A curve drawn on the surface lies above it by up to its width, and is not in the way of a mark there.
    slack += np.array([*map(_curve_width, drawn["shown"]), 0.0])[under.part]
    behind = depth[inside] - under.depth
    # Within the slack the far side of a thin part would pass for the near one, were it not turned away.
    same_side = (under.turn == 0) | np.where(under.turn > 0, *ways[:, inside])
    return (behind < -slack) & (under.part >= 0) | (np.abs(behind) <= slack) & same_side, under.part


class _Marks:
    """SVG marks of one picture. Text keeps clear of the text that is there."""

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.marks: list[str] = []
        self.taken = np.zeros((height, width), dtype=bool)

    def lines(self, style: str, segments: NDArray[np.float64]) -> None:
        drawn = "".join(f"M{x:.1f} {y:.1f}L{u:.1f} {v:.1f}" for x, y, u, v in segments.reshape(-1, 4).tolist())
        self.marks.append(f'<path class="{style}" d="{drawn}"/>')

    def text(self, style: str, x: float, y: float, text: str, *, needs_room: bool = False) -> bool:
        """Write from this left end of its baseline. With `needs_room`, only where it covers and cuts nothing."""
        text = text.encode("ascii", "backslashreplace").decode()  # what the font has
        end = x + len(text) * _GLYPH_PX
        box = (slice(max(int(y) - _TEXT_PX, 0), int(y) + 2), slice(max(int(x), 0), int(end) + 1))
        if needs_room and (y < _TEXT_PX or end > self.width or self.taken[box].any()):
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


def _draw_grid(marks: _Marks, plane: PicturePlane) -> str:
    to_mm = np.linalg.inv(np.c_[plane.to_pixels, [0, 0, 1]])[:, :2]
    ends = np.array([[x, y, 1] for x in (0, marks.width) for y in (0, marks.height)]) @ to_mm
    low, high = ends.min(axis=0), ends.max(axis=0)
    scale = np.linalg.norm(plane.to_pixels[:2], axis=1).min()
    tens = 10.0 ** np.floor(np.log10(_GRID_PX / scale))
    step = next(tens * k for k in _GRID_STEPS if tens * k * scale >= _GRID_PX)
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
    marks: _Marks, plane: PicturePlane, part: tuple[Geometry, Geometry], drawn: Mapping[str, Any], style: str
) -> str:
    """Draw the lines and numbers that fit, and say what became of the points in the picture."""
    cage, smooth = part
    pixels, depth = plane.pixels(smooth.point["position"])
    ahead = plane.parallel | (depth > 0)
    inside = np.flatnonzero(((pixels >= 0) & (pixels < plane.size)).all(axis=1) & ahead)
    shows, over = _seen(plane, smooth, (pixels, depth), inside, drawn)
    seen, crossing = np.zeros((2, len(pixels)), dtype=bool)
    seen[inside[shows]] = True
    crossing[:] = ahead
    crossing[inside[~shows]] = False
    edges = cage_edges(cage, smooth)
    marks.lines("cage", pixels[edges[seen[edges].any(axis=1) & crossing[edges].all(axis=1)]])
    used = np.isin(inside, cage.corner["point"])
    rows = inside[used & shows]
    marks.lines(f"point {style}", np.repeat(pixels[rows], 2, axis=0))
    # The nearest first: where two points meet in the picture, the number is that of the one in front.
    rows = rows[np.argsort(depth[rows], kind="stable")]
    beside = pixels[rows] + [_NUMBER_OFFSET_PX, -_NUMBER_OFFSET_PX]
    fit = [
        marks.text(style, x, y, str(row), needs_room=True)
        for row, (x, y) in zip(rows.tolist(), beside.tolist(), strict=True)
    ]
    said = [f"{sum(fit)} of {used.sum()} points here numbered"]
    if not all(fit):
        said.append(f"{len(fit) - sum(fit)} without room, zoom in")
    names = [f"hidden by {slot}" for slot in drawn["parts"]] + ["over nothing drawn"]
    hidden = Counter(over[used & ~shows].tolist())
    said += [f"{count} {names[index]}" for index, count in hidden.most_common(_HIDERS)]
    if more := sum(hidden.values()) - sum(count for _, count in hidden.most_common(_HIDERS)):
        said.append(f"{more} by others")
    return ", ".join(said)


def _draw_scale(marks: _Marks, y: float, scale: Scale) -> str:
    left, right = f"{scale.attribute}: {scale.low:.4g}", f"{scale.high:.4g}; {scale.values}"
    start = _MARGIN_PX + (len(left) + 1) * _GLYPH_PX
    marks.text("caption", _MARGIN_PX, y, left)
    marks.bar(start, y, scale.colors(_BAR_STEPS))
    marks.text("caption", start + _BAR_STEPS * _BAR_STEP_PX + _GLYPH_PX, y, right)
    return f"{left} to {right}"


def mark(
    drawn: dict[str, Any],
    shown: Mapping[str, Geometry],
    cages: Mapping[str, tuple[Geometry, Geometry]],
    *,
    grid: bool,
    scale: Scale | None,
) -> list[str]:
    """Mark the display channels of a render in place. Returns the captions, which say how to read the marks."""
    height, width = drawn["depth"].shape
    plane = PicturePlane(drawn["camera"], (width, height))
    marks = _Marks(width, height)
    lines = (scale is not None) + grid + 2 * len(cages)
    feet = [height - _MARGIN_PX - (lines - 1 - line) * _LINE_PX for line in range(lines)]
    marks.taken[max(int(feet[0] - _TEXT_PX), 0) :] = True
    captions = [_draw_scale(marks, feet[0], scale)] if scale else []
    styles = ["caption"] * (lines - 2 * len(cages))
    if grid:
        captions.append(_draw_grid(marks, plane))
    drawn["shown"] = [shown[slot] for slot in drawn["parts"]]
    for index, (slot, part) in enumerate(cages.items()):
        style = f"cage{index % len(_CAGE_COLORS)}"
        said = _draw_cage(marks, plane, part, drawn, style)
        captions += [f'number n is {slot}.point["id"][n]', said]
        styles += [style, style]
    for y, style, caption in list(zip(feet, styles, captions, strict=True))[scale is not None :]:
        marks.text(style, _MARGIN_PX, y, caption)
    over = marks.raster()
    alpha = over[..., 3:] / np.float32(255)
    for name in ("color", "present"):
        if name in drawn:
            pixels = drawn[name].copy()
            pixels[..., :3] = np.rint(pixels[..., :3] * (1 - alpha) + over[..., :3] * alpha)
            drawn[name] = pixels
            drawn["png"] = native.encode_image(pixels, "png")
    return captions
