"""Marks over a finished picture: a millimetre grid, the edges and point numbers of cages, and a colour scale."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from xml.sax.saxutils import escape

import numpy as np

from kata.core import packing
from kata.kernels import native
from kata.view.colorize import is_faceless_curves
from kata.view.named import names_at
from kata.view.plane import PicturePlane, first_hits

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
# How far behind the surface under its pixel a mark may lie and still be on it, in pixels, facing and at a slant.
_ON_SURFACE_PX = 1.5
_GRAZING = 0.05
# How far off its own point a ray starts, in lengths of an edge, so that the faces round the point are not in its way.
_OWN_FACES = 1e-3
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
# IDs that steps make up have up to 20 digits, too long to stand in a picture or to be read off one.
_SHORT_ID = 10**6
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
    plane: PicturePlane, smooth: Geometry, inside: NDArray[np.intp], sides: Literal["front", "back"] | None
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
    covered: NDArray[np.bool_] = first_hits(smooth, start, ray, drawn=toward[sides]) < length - clear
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
class Marks:
    """What to mark: cages with their smooth surfaces, a grid, a scale; and which sides of faces the picture has."""

    cages: Mapping[str, tuple[Geometry, Geometry]]
    grid: bool
    scale: Scale | None
    drawn: Literal["front", "back"] | None
    names: Mapping[str, Geometry] = field(default_factory=dict)
    """Parts whose named pieces are told, as they were before some of these were left out."""


class _Layer:
    """SVG marks of one image. Text keeps clear of the text that is there."""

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


def _over(pixels: NDArray[np.uint8], marks: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """The marks laid over an opaque 8-bit image."""
    alpha = marks[..., 3:] / np.float32(255)
    out = pixels.copy()
    out[..., :3] = np.rint(pixels[..., :3] * (1 - alpha) + marks[..., :3] * alpha)
    return out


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
    inside = np.flatnonzero(((pixels >= 0) & (pixels < plane.size)).all(axis=1) & ahead)
    shows, over = _seen(plane, (pixels[inside], depth[inside]), drawn)
    itself = _turned_away(plane, smooth, inside, drawn["sides"])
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
        marks.text(style, x, y, names[row], needs_room=True)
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


def _draw_names(
    marks: _Layer, part: tuple[Geometry, Geometry], index: int, drawn: Mapping[str, Any], style: str
) -> str:
    """Write on each named piece of a part what it is called, the largest first, and say how many had no room."""
    row, column = np.nonzero(drawn["id"][..., 0] == index)
    names, on, every = names_at(part[0], drawn["id"][row, column, 1].astype(np.intp), part[1])
    seen = np.bincount(on[on >= 0], minlength=len(names))
    written = 0
    for piece in np.argsort(-seen, kind="stable")[: np.count_nonzero(seen)].tolist():
        at = np.stack((column, row), axis=1)[on == piece].astype(np.float64)
        # The middle of a bent piece may lie beside it.
        x, y = at[np.linalg.norm(at - at.mean(axis=0), axis=1).argmin()]
        left = x - len(names[piece]) * _GLYPH_PX / 2
        written += marks.text(style, max(left, 0), y + _TEXT_PX / 3, names[piece], needs_room=True)
    shown = np.count_nonzero(seen)
    said = f"{written} of {every} names here"
    return said if written == shown else f"{said}, {shown - written} without room, zoom in or leave some out with only"


def _draw_scale(marks: _Layer, y: float, scale: Scale) -> str:
    left, right = f"{scale.attribute}: {scale.low:.4g}", f"{scale.high:.4g}; {scale.values}"
    start = _MARGIN_PX + (len(left) + 1) * _GLYPH_PX
    marks.text("caption", _MARGIN_PX, y, left)
    marks.bar(start, y, scale.colors(_BAR_STEPS))
    marks.text("caption", start + _BAR_STEPS * _BAR_STEP_PX + _GLYPH_PX, y, right)
    return f"{left} to {right}"


def mark(drawn: dict[str, Any], shown: Mapping[str, Geometry], marks: Marks) -> list[str]:
    """Mark the display channels of a render, and caption its PNG in a strip below. Returns the captions."""
    height, width = drawn["depth"].shape
    plane = PicturePlane(drawn["camera"], (width, height))
    scene = drawn | {"shown": [shown[slot] for slot in drawn["parts"]], "sides": marks.drawn}
    picture = _Layer(width, height)
    captions = [("caption", _draw_grid(picture, plane))] if marks.grid else []
    for index, (slot, part) in enumerate(marks.cages.items()):
        style = f"cage{index % len(_CAGE_COLORS)}"
        said = _draw_cage(picture, plane, part, scene, style)
        known = part[0].point["id"] < _SHORT_ID
        kinds = [f"numbers are point IDs of {slot}"] if known.any() else []
        kinds += [] if known.all() else [f'#n is the point {slot}.point["id"][n]']
        captions += [(style, "; ".join(kinds)), (style, said)]
    for index, (slot, whole) in enumerate(marks.names.items(), start=len(marks.cages)):
        if slot in drawn["parts"]:
            style = f"cage{index % len(_CAGE_COLORS)}"
            said = _draw_names(picture, (shown[slot], whole), drawn["parts"].index(slot), drawn, style)
            captions.append((style, f"{slot}: {said}"))
    if picture.marks:
        over = picture.raster()
        for name in {"color", "present"} & drawn.keys():
            drawn[name] = _over(drawn[name], over)

    lines = len(captions) + (marks.scale is not None)
    strip = _Layer(width, round(lines * _LINE_PX) + 2 * _MARGIN_PX)
    feet = [_MARGIN_PX + _TEXT_PX - 2 + line * _LINE_PX for line in range(lines)]
    words = [_draw_scale(strip, feet.pop(0), marks.scale)] if marks.scale else []
    for y, (style, caption) in zip(feet, captions, strict=True):
        strip.text(style, _MARGIN_PX, y, caption)
    paper = np.full((strip.height, width, 4), 255, dtype=np.uint8)
    image = drawn.get("present", drawn["color"])
    drawn["png"] = native.encode_image(np.concatenate([image, _over(paper, strip.raster())]), "png")
    return words + [caption for _, caption in captions]
