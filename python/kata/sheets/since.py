"""The pictures that close in on what an edit changed, and what to tell of the changes they do not show."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core.value import Geometry, digest
from kata.sheets import changes
from kata.sheets.pictures import SETTINGS, Drawing, Model, read_model
from kata.view import camera_plane

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from kata.kernels.camera import CameraPlane

    type _Pairs = Sequence[tuple[Model, Model]]

_CHANGE = SETTINGS["change"]


def _closer(camera: Mapping[str, Any], window: tuple[float, float, float], shape: float) -> dict[str, Any]:
    left, top, width, height = camera.get("crop") or (0.0, 0.0, 1.0, 1.0)
    x, y, side = window
    return {"aspect": shape, **camera, "crop": [left + x * width, top + y * height, side * width, side * height]}


def _materials(values: Mapping[str, Any]) -> dict[str, Any]:
    return {slot: value for slot, value in values.items() if slot.startswith(("material/", "image/"))}


def _differ(before: Mapping[str, Any], now: Mapping[str, Any]) -> set[str]:
    return {
        slot
        for slot in before.keys() | now.keys()
        if before.get(slot) is not now.get(slot)
        and (slot not in before or slot not in now or digest(before[slot]) != digest(now[slot]))
    }


def _unseen(
    pairs: _Pairs, views: Mapping[str, dict[str, Any]], shots: Mapping[str, list[tuple[changes.Shot, changes.Shot]]],
    drawing: Drawing,
) -> list[str]:  # fmt: skip
    """The parts, materials and images that are not as they were, though no picture shows a difference."""
    unseen: set[str] = set()
    for row, (before, now) in enumerate(pairs):
        differ = _differ(before.values, now.values)
        amount: Counter[str] = Counter()
        drawn: set[str] = set()
        for name in views:
            pair = shots[name][row]
            apart = changes.strength(pair, _CHANGE["seen"])
            for shot in pair:
                drawn.update(shot.parts)
                for part in np.unique(shot.part[apart > 0]).tolist():
                    if part >= 0:
                        amount[shot.parts[part]] += int(apart[shot.part == part].sum())
        unseen |= {slot for slot in differ & drawn if amount[slot] < _CHANGE["least_amount"]}
        painted = {slot for slot in differ if slot in _materials(before.values) or slot in _materials(now.values)}
        if painted:
            as_before = {slot: value for slot, value in now.values.items() if slot not in painted}
            as_before |= {slot: value for slot, value in _materials(before.values).items() if slot in painted}
            old, new = read_model(as_before, now.row), read_model(now.values, now.row)
            if not any(
                changes.strength((drawing(old, view), drawing(new, view)), _CHANGE["seen"]).any()
                for view in views.values()
            ):
                unseen |= painted
    return sorted(unseen)


def _outside(pairs: _Pairs, shots: Sequence[Sequence[changes.Shot]], planes: Sequence[CameraPlane]) -> list[str]:
    """The drawn parts of which something moved, came or went where no view looks."""
    found: set[str] = set()
    for (before, now), pair in zip(pairs, shots, strict=True):
        old, new = before.values, now.values
        for slot in _differ(old, new) & {slot for shot in pair for slot in shot.parts}:
            held = [
                now.row.placed(part.point["position"])
                for part in (old.get(slot), new.get(slot))
                if isinstance(part, Geometry)
            ]
            points = np.concatenate(held or [np.empty((0, 3))])
            if len(held) == 2 and held[0].shape == held[1].shape:  # noqa: PLR2004
                moved = np.linalg.norm(held[0].astype(np.float64) - held[1], axis=1)
                points = held[1][moved > min(float(plane.pixel_m(np.ones(1))[0]) for plane in planes)]
            seen = np.zeros(len(points), dtype=bool)
            for plane in planes:
                pixels, depth = plane.pixels(points)
                seen |= ((pixels >= 0) & (pixels <= plane.size)).all(axis=1) & (
                    depth > 0 if not plane.parallel else True
                )
            if not seen.all():
                found.add(slot)
    return sorted(found)


def _tell_places(
    found: Sequence[changes.Place],
    of_place: Sequence[tuple[changes.Closeup, Sequence[int]]],
    names: Sequence[str],
    own: set[int],
    total: int,
) -> tuple[dict[str, Any], list[str]]:
    """The places by number, and a note on those without a picture. `own` are the numbers with one of their own."""
    told: dict[str, Any] = {}
    left = []
    for number, (place, (best, there)) in enumerate(zip(found, of_place, strict=True), 1):
        if place.part_of is not None and number not in own:
            whole = told[f"#{found.index(place.part_of) + 1}"]
            whole["more_spots"] = whole.get("more_spots", 0) + 1
            continue
        entry: dict[str, Any] = {
            "at": place.at.round(5).tolist(),
            "across_m": round(place.across_m, 5),
            "share_of_change": round(place.amount / total, 3),
            "pictures": [names[picture] for picture in there],
        }
        if place.part_of is not None:
            entry["part_of"] = f"#{found.index(place.part_of) + 1}"
        if not there:
            entry |= {"view": best.view, "window": [*best.window, best.window[-1]]}
            left.append(f"#{number} at {entry['at']} m, {entry['window']} of {best.view!r}")
        if there or len(left) <= _CHANGE["most"]:
            told[f"#{number}"] = entry
    notes = []
    if left:
        more = f", and {len(left) - _CHANGE['told']} more" if len(left) > _CHANGE["told"] else ""
        some = "; ".join(left[: _CHANGE["told"]])
        notes.append(
            f"{len(left)} more places changed and have no picture: {some}{more}. "
            f"report.value['changed'] has a camera for the first {min(len(left), _CHANGE['most'])}"
        )
    return told, notes


def _comparison(model: Model, view: Mapping[str, Any], drawing: Drawing) -> changes.Shot:
    """The change detector unprojects with the common camera, in the same units as the shared frame."""
    shot = drawing(model, view)
    return shot if model.row.scale == 1 else shot._replace(depth=shot.depth * model.row.scale)


def close_in(
    pairs: _Pairs, views: Mapping[str, dict[str, Any]], drawing: Drawing
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[str]]:
    """The pictures that close in on what changed between the models of each pair, the places, and what to tell."""
    planes = {name: camera_plane(view["camera"], drawing.size) for name, view in views.items()}
    shots = {
        name: [(_comparison(before, view, drawing), _comparison(now, view, drawing)) for before, now in pairs]
        for name, view in views.items()
    }
    found, total = changes.places({name: (planes[name], shots[name]) for name in views}, _CHANGE)
    drawn, of_place = changes.closeups(found, planes, _CHANGE)
    shape = drawing.size[0] / drawing.size[1]
    several = len({number for _, there in of_place for number in there}) > 1 and len(found) > 1
    first = [next(place for place, (_, there) in enumerate(of_place, 1) if row in there) for row in range(len(drawn))]
    names = [f"{one.view} #{place}" if several else one.view for one, place in zip(drawn, first, strict=True)]
    closer = {}
    for row in sorted(range(len(drawn)), key=lambda row: (first[row], [*views].index(drawn[row].view))):
        view = views[drawn[row].view]
        closer[names[row]] = {**view, "camera": _closer(view["camera"], drawn[row].window, shape)}
    told, notes = _tell_places(found, of_place, names, {*first}, total)
    for entry in told.values():
        if not entry["pictures"]:
            entry["camera"] = _closer(views[entry["view"]]["camera"], entry["window"][:3], shape)
    if wide := sorted({row["part_of"] for row in told.values() if "part_of" in row}):
        notes.append(
            f"{', '.join(wide)}: too wide to be seen closely in one picture, so it is shown whole, and then the spots "
            "with the most of it"
        )
    unseen = _unseen(pairs, views, shots, drawing)
    if unseen:
        notes.append(
            f"changed, but these pictures do not show it: {', '.join(unseen)}. It may be too small, covered, out "
            "of the views, or a colour or material, which clay does not show: look={'msaa': True} does"
        )
    if out := _outside(pairs, next(iter(shots.values())), [*planes.values()]):
        notes.append(f"these views do not cover all that changed: something of {', '.join(out)} lies outside of them")
    if not closer:
        notes.insert(0, "these views show no change, so they are drawn as they are")
    return closer, {"changed": told, "unseen": unseen}, notes
