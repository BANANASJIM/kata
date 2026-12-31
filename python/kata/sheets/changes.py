"""Where two states of a model look different: the places in space, and the pictures that show each one closely.

A change is one that can be seen. The pictures before and after are compared, and what differs in several of them is
brought together where it lies in space, so that an ear is one place however many views show it.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.camera import CameraPlane


class Shot(NamedTuple):
    """One cached picture and the data to identify what each pixel shows."""

    color: NDArray[np.uint8]
    depth: NDArray[np.float32]
    ids: NDArray[np.int32]
    parts: Sequence[str]
    camera: Mapping[str, Any]
    selection: Mapping[str, Any]
    cached: bool

    @property
    def part(self) -> NDArray[np.int32]:
        return self.ids[..., 0]


class _Pixels(NamedTuple):
    """Every pixel that changed, over all views."""

    point: NDArray[np.float64]
    view: NDArray[np.intp]
    row: NDArray[np.intp]
    column: NDArray[np.intp]
    strength: NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class Place:
    """One place that changed, with its box in the picture of each view and how much of the change it shows."""

    part_of: Place | None
    """The change that is too wide to be seen closely and has this as one of its spots."""

    at: NDArray[np.float64]
    across_m: float
    amount: int
    boxes: Mapping[str, tuple[int, int, int, int]]
    amounts: Mapping[str, int]


class Closeup(NamedTuple):
    view: str
    window: tuple[float, float, float]
    """Left, top and side, in fractions of the picture."""


def strength(pair: tuple[Shot, Shot], seen: int) -> NDArray[np.int16]:
    """How far the colours are apart at each pixel, 0 where that cannot be seen."""
    apart = np.abs(pair[0].color.astype(np.int16) - pair[1].color).max(axis=-1)
    return np.where(apart < seen, 0, apart)


def _front(depths: Sequence[NDArray[np.float32]]) -> NDArray[Any]:
    """The nearest depth of all, also of the pixels beside: an outline has colour where no depth was taken."""
    near = np.pad(np.minimum.reduce(depths), 1, constant_values=np.inf)
    height, width = depths[0].shape
    around = itertools.product(range(3), repeat=2)
    nearest: NDArray[Any] = np.minimum.reduce([near[up : up + height, left : left + width] for up, left in around])
    return nearest


def _view_changes(
    pairs: Sequence[tuple[Shot, Shot]], seen: int
) -> tuple[NDArray[np.intp], NDArray[np.float32], NDArray[np.int16]] | None:
    """The strongest change at each pixel and depth of one view."""
    layers = []
    for pair in pairs:
        apart = strength(pair, seen)
        if not apart.any():
            continue
        depth = _front([shot.depth for shot in pair])
        pixel = np.flatnonzero((apart > 0) & np.isfinite(depth))
        if len(pixel):
            layers.append((pixel, depth.ravel()[pixel], apart.ravel()[pixel]))
    if not layers:
        return None
    if len(layers) == 1:
        return layers[0]

    pixel, depth, amount = (np.concatenate(values) for values in zip(*layers, strict=True))
    order = np.lexsort((depth, pixel))
    pixel, depth = pixel[order], depth[order]
    first = np.flatnonzero(np.r_[True, (pixel[1:] != pixel[:-1]) | (depth[1:] != depth[:-1])])
    return pixel[first], depth[first], np.maximum.reduceat(amount[order], first)


def _changed_pixels(
    views: Mapping[str, tuple[CameraPlane, Sequence[tuple[Shot, Shot]]]], seen: int
) -> tuple[_Pixels, float]:
    """The pixels that changed and how long a picture is where they are, in metres."""
    rows, lengths = [], []
    for number, (plane, pairs) in enumerate(views.values()):
        samples = _view_changes(pairs, seen)
        if samples is None:
            continue
        pixel, depth, amount = samples
        row, column = np.unravel_index(pixel, plane.size[::-1])
        far = depth.astype(np.float64)
        points = plane.unproject(np.stack((column, row), axis=1) + 0.5, far)
        rows.append((points, np.full(len(row), number), row, column, amount.astype(np.int64)))
        lengths.append(float(np.median(plane.pixel_m(far))) * max(plane.size))
    if not rows:
        return _Pixels(np.empty((0, 3)), *(np.empty(0, dtype=np.intp) for _ in range(4))), 0.0
    return _Pixels(*(np.concatenate(column) for column in zip(*rows, strict=True))), float(np.median(lengths))


def _apart(points: NDArray[np.float64], reach: float) -> list[NDArray[np.intp]]:
    """The rows of each group of points that has a gap of at least about `reach` around it."""
    cells, of_cell = np.unique(np.floor(points / reach).astype(np.int64), axis=0, return_inverse=True)
    number = {tuple(cell): row for row, cell in enumerate(cells.tolist())}
    steps = list(itertools.product((-1, 0, 1), repeat=3))
    group = np.full(len(cells), -1, dtype=np.intp)
    count = 0
    for first in range(len(cells)):
        if group[first] >= 0:
            continue
        group[first] = count
        todo = deque([first])
        while todo:
            x, y, z = cells[todo.popleft()].tolist()
            for right, up, toward in steps:
                beside = number.get((x + right, y + up, z + toward))
                if beside is not None and group[beside] < 0:
                    group[beside] = count
                    todo.append(beside)
        count += 1
    own = group[of_cell.reshape(-1)]
    return [np.flatnonzero(own == row) for row in range(count)]


def _cut(pixels: _Pixels, rows: NDArray[np.intp], length_m: float, rule: Any) -> list[NDArray[np.intp]]:
    """A change too wide to be seen closely, cut into neighbouring places round the spots with the most of it."""
    points = pixels.point[rows]
    cells, of_cell = np.unique(
        np.floor(points / (rule["reach"] * length_m)).astype(np.int64), axis=0, return_inverse=True
    )
    of_cell = of_cell.reshape(-1)
    amount = np.bincount(of_cell, weights=pixels.strength[rows])
    middle = np.stack([np.bincount(of_cell, weights=column) for column in points.T], axis=1)
    middle /= np.bincount(of_cell)[:, None]
    # What lies round a cell counts too, so that a spot is in the middle of its change.
    around = np.array([amount[(np.abs(cells - cell) <= 1).all(axis=1)].sum() for cell in cells])
    spots: list[NDArray[np.float64]] = []
    free = np.ones(len(cells), dtype=bool)
    while free.any():
        spot = middle[np.where(free, around, -1).argmax()]
        spots.append(spot)
        free &= np.linalg.norm(middle - spot, axis=1) > rule["widest"] * length_m / 2
    nearest = np.linalg.norm(points[:, None] - np.array(spots), axis=-1).argmin(axis=1)
    return [rows[nearest == spot] for spot in range(len(spots))]


def _box(at: NDArray[np.intp], weight: NDArray[np.int64], rule: Any) -> tuple[int, int]:
    """From where to where the change goes, without the little at its ends."""
    order = at.argsort()
    share = weight[order].cumsum() / weight.sum()
    ends = np.searchsorted(share, (rule["ends"], 1 - rule["ends"]))
    first, last = at[order[np.minimum(ends, len(at) - 1)]].tolist()
    return first, last + 1


def _place(
    pixels: _Pixels, rows: NDArray[np.intp], names: Sequence[str], rule: Any, part_of: Place | None = None
) -> Place:
    boxes, amounts = {}, {}
    for view in np.unique(pixels.view[rows]).tolist():
        own = rows[pixels.view[rows] == view]
        (left, right), (top, bottom) = (_box(at[own], pixels.strength[own], rule) for at in (pixels.column, pixels.row))
        boxes[names[view]] = (left, top, right, bottom)
        amounts[names[view]] = int(pixels.strength[own].sum())
    points = pixels.point[rows]
    across_m = float(np.ptp(points, axis=0).max())
    return Place(part_of, np.median(points, axis=0), across_m, sum(amounts.values()), boxes, amounts)


def places(
    views: Mapping[str, tuple[CameraPlane, Sequence[tuple[Shot, Shot]]]], rule: Mapping[str, Any]
) -> tuple[list[Place], int]:
    """The separate places that changed and then the spots of those too wide to be seen closely, each the greatest
    change first, and the amount of all change."""
    pixels, length_m = _changed_pixels(views, rule["seen"])
    names = list(views)
    apart: list[Place] = []
    spots: list[Place] = []
    for rows in _apart(pixels.point, rule["reach"] * length_m) if length_m else []:
        place = _place(pixels, rows, names, rule)
        if place.amount < rule["least_amount"]:
            continue
        apart.append(place)
        if place.across_m > rule["widest"] * length_m:
            spots += [_place(pixels, spot, names, rule, place) for spot in _cut(pixels, rows, length_m, rule)]
    ordered = [sorted(found, key=lambda place: -place.amount) for found in (apart, spots)]
    return [*ordered[0], *ordered[1]], int(pixels.strength.sum())


def _window(
    box: tuple[int, int, int, int], size: tuple[int, int], rule: Mapping[str, Any]
) -> tuple[float, float, float]:
    left, top, right, bottom = np.array(box) / [*size, *size]
    side = min(max(max(right - left, bottom - top) * rule["margin"], rule["closest"]), 1.0)
    x, y = np.clip(np.array([left + right - side, top + bottom - side]) / 2, 0, 1 - side)
    return round(float(x), 4), round(float(y), 4), round(float(side), 4)


def _shows(picture: Closeup, own: Closeup) -> bool:
    """Whether a picture shows what `own` is the best window of in the same view, and not much further away."""
    (left, top, side), (x, y, part) = picture.window, own.window
    middle = x + part / 2 - left, y + part / 2 - top
    return side <= 2 * part and all(part / 4 <= where <= side - part / 4 for where in middle)


def closeups(
    found: Sequence[Place], planes: Mapping[str, CameraPlane], rule: Mapping[str, Any]
) -> tuple[list[Closeup], list[tuple[Closeup, list[int]]]]:
    """The pictures to draw, and for each place the one that shows it best and the pictures it is in.

    Each place is in one picture before any gets a second, and a second one is from another side. A spot without room
    is in the picture of the whole change that it is part of.
    """
    drawn: list[Closeup] = []
    turned = np.cos(np.radians(rule["another_side_deg"]))
    ranked: list[list[Closeup]] = []
    for place in found:
        views = sorted(place.amounts, key=lambda view: -place.amounts[view])
        clear = [view for view in views if place.amounts[view] >= rule["least_share"] * place.amounts[views[0]]]
        ranked.append([Closeup(view, _window(place.boxes[view], planes[view].size, rule)) for view in clear])
    shown: list[list[int]] = []
    for place, own in zip(found, ranked, strict=True):
        there = [row for row, has in enumerate(drawn) for one in own if one.view == has.view and _shows(has, one)]
        if not there and len(drawn) < rule["most"]:
            there = [len(drawn)]
            drawn.append(own[0])
        if not there and place.part_of is not None:
            there = shown[found.index(place.part_of)][:1]
        shown.append(there)
    for turn in range(1, max(map(len, ranked), default=0)):
        for own, there in zip(ranked, shown, strict=True):
            sides = [planes[drawn[row].view].forward for row in there]
            other = [one for one in own if all(float(side @ planes[one.view].forward) <= turned for side in sides)]
            if there and other and turn < len(own) and len(drawn) < rule["most"]:
                there.append(len(drawn))
                drawn.append(other[0])
    return drawn, [(own[0], there) for own, there in zip(ranked, shown, strict=True)]
