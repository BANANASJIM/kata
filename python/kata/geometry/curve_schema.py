"""Validate named guides at both the authoring and consumption boundaries."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Required, TypedDict

import numpy as np

from kata.core import packing, selection
from kata.core.fields import no_key
from kata.core.value import Data, Geometry
from kata.kernels import native
from kata.kernels.camera import finite_number, positive_number

_MIN_LINE_POINTS = 2
_TOLERANCES = ("tolerance_m", "normal_tolerance_deg")
_SETTINGS = ("curve", "points", "start", "fold", "at", "normals", *_TOLERANCES)


class CurveSpec(TypedDict, total=False):
    """A smooth curve through named `controls` in the `order` they have, or a row of straight lines if `linear`."""

    order: Required[Sequence[str]]
    controls: Required[Mapping[str, Sequence[float]]]
    tangents: Sequence[Sequence[float]] | None
    closed: bool
    linear: bool


class CurveFit(TypedDict, total=False):
    """A line as `curve_fit` and `curve_trace` return it, with the places `t` of the points it was fitted to."""

    curve: Required[CurveSpec]
    t: Sequence[float]
    rms_m: float
    max_m: float
    worst: int
    warnings: Sequence[str]


class GuidePath(TypedDict, total=False):
    order: Required[Sequence[str]]
    controls: Required[Mapping[str, Sequence[float] | str]]
    tangents: Sequence[Sequence[float]]
    closed: bool
    linear: bool


def _xyz(point: Any, label: str) -> list[float]:
    if not isinstance(point, (list, tuple, np.ndarray)) or np.shape(point) != (3,):
        message = f"{label} needs a finite [x, y, z] position"
        raise ValueError(message)
    return [finite_number(label, x) for x in point]


def _named(values: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(values, Mapping):
        message = f"{label} must be a mapping"
        raise TypeError(message)
    for key in values:
        selection.check_name(key, label)
    return values


def _guide_path(raw: Any, position: Callable[[Any], list[float]], label: str) -> dict[str, Any]:
    path = dict(_named(raw, label))
    if unknown := path.keys() - GuidePath.__annotations__.keys():
        message = f"{label} {no_key(next(iter(unknown)), GuidePath.__annotations__)}"
        raise ValueError(message)
    order = path.get("order")
    if not isinstance(order, (tuple, list)) or not all(isinstance(key, str) for key in order):
        message = f"{label}.order must be a sequence of control names"
        raise TypeError(message)
    for flag in ("linear", "closed"):
        if flag in path and not isinstance(path[flag], bool):
            message = f"{label}.{flag} must be a bool"
            raise TypeError(message)
    controls = _named(path.get("controls"), f"{label}.controls")
    path["controls"] = {k: position(v) for k, v in controls.items()}
    if "tangents" in path:
        path["tangents"] = [_xyz(t, f"{label}.tangents") for t in path["tangents"]]
    native.curve_sample(path, None, None, [0.0], None)
    return path


def _check_spec(spec: Mapping[str, Any], label: str) -> None:
    if unknown := spec.keys() - set(_SETTINGS):
        message = f"{label} {no_key(next(iter(unknown)), _SETTINGS)}"
        raise ValueError(message)
    if ("curve" in spec) == ("points" in spec):
        message = f"{label} needs exactly one of 'curve' or 'points'"
        raise ValueError(message)


def _guide(name: str, raw: Mapping[str, Any], anchors: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    label = f"curves[{name!r}]"
    spec = dict(_named(raw, label))
    _check_spec(spec, label)

    def position(item: Any) -> list[float]:
        if not isinstance(item, str):
            return _xyz(item, label)
        if item not in anchors:
            message = f"{label} references unknown anchor {item!r}"
            raise ValueError(message)
        return list(anchors[item])

    if "points" in spec:
        points = spec["points"]
        if not isinstance(points, (list, tuple, np.ndarray)):
            message = f"{label}.points needs a sequence of positions or anchor names"
            raise TypeError(message)
        spec["points"] = [position(point) for point in points]
        path = native.curve_through(spec["points"])
    else:
        path = spec["curve"] = _guide_path(spec["curve"], position, label)
    if "start" in spec:
        spec["start"] = _guide_start(spec["start"], position, f"{label}.start")
    _guide_constraints(spec, path, label)
    return spec


def _guide_start(start: Any, position: Callable[[Any], list[float]], label: str) -> Any:
    if isinstance(start, Mapping):
        if selection.is_selector(start):
            selection.check_selector(start, label=label, edge_pairs=True)
            return start
        return _guide_path(start, position, label)
    if isinstance(start, str):
        selection.check_name(start.removeprefix(selection.REGION_PREFIX), label)
        return start
    if (
        isinstance(start, Sequence)
        and not isinstance(start, bytes | bytearray)
        and any(isinstance(item, str) for item in start)
    ):
        if not all(isinstance(item, str) for item in start):
            message = f"{label}: give names of lines or point IDs, not both, got {list(start)}"
            raise ValueError(message)
        for item in start:
            selection.check_name(item.removeprefix(selection.REGION_PREFIX), label)
        return list(start)
    ids = packing.parse_uint64_ids(start, name=label, allow_empty=False)
    if len(ids) < _MIN_LINE_POINTS:
        message = f"{label} needs at least two point IDs"
        raise ValueError(message)
    return ids.tolist()


def _check_guide_at(items: Mapping[str, Any], label: str) -> None:
    for ctrl, val in items.items():
        item_label = f"{label}.at[{ctrl!r}]"
        if isinstance(val, str):
            selection.check_name(val.removeprefix(selection.REGION_PREFIX), item_label)
        elif isinstance(val, Mapping):
            selection.check_selector(val, label=item_label)
        elif isinstance(val, int | np.integer) and not isinstance(val, bool | np.bool_):
            packing.parse_uint64_ids(val, name=item_label, allow_scalar=True)
        else:
            packing.parse_uint64_ids([val], name=item_label)


def _guide_constraints(spec: dict[str, Any], path: Mapping[str, Any], label: str) -> None:
    for key in ("at", "normals"):
        if key in spec:
            items = _named(spec[key], f"{label}.{key}")
            if missing := items.keys() - path["controls"].keys():
                message = f"{label}.{key} references unknown control {next(iter(missing))!r}"
                raise ValueError(message)
            if key == "normals":
                spec[key] = {k: _xyz(v, f"{label}.normals") for k, v in items.items()}
            else:
                _check_guide_at(items, label)
    if "fold" in spec and not isinstance(spec["fold"], bool):
        message = f"{label}.fold must be a bool"
        raise TypeError(message)


def resolve(
    curves: Mapping[str, Mapping[str, Any]], anchors: Mapping[str, Sequence[float]] | None = None
) -> dict[str, Any]:
    if not _named(curves, "curves"):
        message = "curves must contain at least one named curve"
        raise ValueError(message)
    given = {} if anchors is None else _named(anchors, "anchors")
    return {name: _guide(name, spec, given) for name, spec in curves.items()}


def polyline(points: Sequence[Sequence[float]], *, closed: bool) -> dict[str, Any]:
    controls = {str(i): point for i, point in enumerate(points)}
    return {"order": list(controls), "controls": controls, "closed": closed, "linear": True}


def named_curves(guides: Data | Geometry) -> Mapping[str, Any]:
    """Read a curve set or the unbranched lines of a geometry, one curve per named edge region."""
    if isinstance(guides, Data):
        if isinstance(guides.value, Mapping) and guides.value.keys() == {"curves"} and not guides.arrays:
            curves = resolve(guides.value["curves"])
            # Hand-built Data has not passed through curve_set's argument checks.
            for name, spec in curves.items():
                for key in _TOLERANCES:
                    if key in spec:
                        positive_number(f"curves[{name!r}].{key}", spec[key])
            return curves
        message = "expected curve_set Data containing named curves"
        raise ValueError(message)
    if not isinstance(guides, Geometry):
        message = "curves requires curve_set Data or a Geometry with named lines"
        raise TypeError(message)
    names = selection.region_names(guides.edge)
    if not names:
        message = "a curve geometry needs named lines in edge['region/*']"
        raise ValueError(message)
    found = {}
    for name in names:
        selection.check_name(name, "curve")
        points, closed = selection.region_edge_polyline(guides, name, label="curves")
        found[name] = {"curve": polyline(points.tolist(), closed=closed)}
    return found
