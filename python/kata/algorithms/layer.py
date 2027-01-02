"""Lashes, brows, eyeliner and trims drawn on a surface, and parts that sit on it."""

import itertools
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Required, TypedDict

import numpy as np
from numpy.typing import NDArray

from kata.core import packing, selection
from kata.core.algorithm import points_from, register
from kata.core.arguments import AT_LEAST_ZERO, Finite, NonNegative, Positive, Range, UnitInterval, Vec3, real
from kata.core.value import Data, Geometry
from kata.kernels import native
from kata.kernels import stroke as stroke_kernel
from kata.kernels.mesh import topology as mesh_topology

type Places = Sequence[Sequence[float]]
type Widths = float | Sequence[float]


class Stroke(TypedDict, total=False):
    """One stroke of `layer_strip`. Lengths are in metres."""

    points: Required[Places]
    on: str
    laid: bool
    state: str | Mapping[str, float]
    width: Annotated[Widths, AT_LEAST_ZERO] | None
    depth: Annotated[Widths, AT_LEAST_ZERO] | None
    rear_share: UnitInterval
    bevel: UnitInterval
    normals: Literal["skin", "geometry"]
    snap_boundary: bool
    under: UnitInterval
    lift_m: NonNegative
    poses: Mapping[str, Places]
    uv: Sequence[Finite] | None


SIDES = {"L": 1.0, "R": -1.0}
_PLACE = (2, 3, 4)
_BOX = 4
_INFLUENCES = 4
# A length this many times what a stroke is drawn on is one in other units.
_TOO_LONG = 10.0
# How much higher each stroke on the skin lies than the one before it, in metres, so that one covers the other.
_OVER = 2e-5
# Less of a stroke than this on the skin is told, as are more pieces than an opening makes, or a pose standing further.
_LANDED = 0.5
_PIECES = 2
_STANDS_OFF = 4e-3

type _Line = stroke_kernel.Drawn | stroke_kernel.Cut


def _profile(values: Any, what: str) -> NDArray[np.float64]:
    found = np.atleast_1d(np.asarray(values, dtype=float))
    if not len(found):
        message = f"{what} needs at least one value"
        raise ValueError(message)
    return found


def _places(rows: Any, what: str) -> NDArray[np.float64]:
    try:
        found = np.asarray(rows, dtype=float)
    except ValueError:
        found = np.empty(0)
    if found.ndim != len(("place", "number")) or found.shape[1] not in _PLACE or not np.isfinite(found).all():
        message = f"{what} needs rows that are all [x, y], all [x, y, z], or all [t, out, up, forward] on a curve"
        raise ValueError(message)
    if len(found) < len(("start", "end")):
        message = f"{what} needs at least two places"
        raise ValueError(message)
    if found.shape[1] == max(_PLACE) and not (found[:, 0].min() >= 0 and found[:, 0].max() <= 1):
        message = f"{what}: t in [t, out, up, forward] is how far along the curve, 0 to 1"
        raise ValueError(message)
    return found


def _curves(driver: Geometry) -> dict[str, list[dict[str, Any]]]:
    """The numbered landmarks of a driver in order, by the name they share, as triangle rows and weights."""
    found: dict[str, dict[int, Any]] = {}
    for name, anchor in driver.whole.get("landmarks", {}).items():
        stem, _, number = name.rpartition(".")
        if stem and number.isdigit():
            found.setdefault(stem, {})[int(number)] = anchor
    lines = {stem: [marks[i] for i in sorted(marks)] for stem, marks in found.items() if len(marks) > 1}
    rows = iter(packing.anchor_rows(driver, [mark for marks in lines.values() for mark in marks]))
    return {stem: [next(rows) for _ in marks] for stem, marks in lines.items()}


_DERIVED_COMPOUNDS: dict[str, tuple[tuple[str, float], ...]] = {
    "mouth.open_smile": (("mouth.open", 0.5), ("mouth.smile", 0.5)),
    "eye.half": (("eye.blink", 0.5), ("eye.blink_arc", 1.0)),
}
# Sample partial-blink + vertical-gaze mixes matching `eye_gaze`, resolving half-closure first so peak lift goes to arc.
_GAZE_BLINK_WEIGHTS = (0.5, 0.25, 0.75)
_VERTICAL_GAZE = ("eye.look_up", "eye.look_down")
_MIN_MIX_TERMS = 2
_MIN_TRIPLE_TERMS = 3
_MAX_WARNING_STATES = 4
_SHOWN_WARNING_STATES = 3


def _arc_pair(first: str, second: str) -> tuple[str, str] | None:
    """Normalize a `(blink, blink_arc)` pair in either order, or return None for non-arc pairs."""
    for suffix in ("", ".L", ".R"):
        pair = (f"eye.blink{suffix}", f"eye.blink_arc{suffix}")
        if {first, second} == set(pair):
            return pair
    return None


def _paired_blink_arc(weight: float, mode: str, states: Mapping[str, Any]) -> tuple[tuple[str, float], ...]:
    """Expand `eye.blink_arc` only for the unsided or per-side channels where `eye.blink` also exists."""
    if weight == 0.0:
        return ()
    if mode == "bilateral":
        if "eye.blink" in states:
            return (("eye.blink_arc", weight),) if "eye.blink_arc" in states else ()
        return tuple(
            (f"eye.blink_arc.{s}", weight)
            for s in SIDES
            if f"eye.blink.{s}" in states and f"eye.blink_arc.{s}" in states
        )
    if f"eye.blink.{mode}" in states:
        return ((f"eye.blink_arc.{mode}", weight),) if f"eye.blink_arc.{mode}" in states else ()
    if "eye.blink" in states and "eye.blink_arc" in states:
        return (("eye.blink_arc", weight),)
    return ()


def _expand_term(expr: str, weight: float, mode: str, states: Mapping[str, Any]) -> tuple[tuple[str, float], ...]:
    if weight == 0.0:
        return ()
    direct: tuple[tuple[str, float], ...] = ()
    if mode == "bilateral":
        if expr in states:
            direct = ((expr, weight),)
        else:
            direct = tuple((f"{expr}.{s}", weight) for s in SIDES if f"{expr}.{s}" in states)
    elif f"{expr}.{mode}" in states:
        direct = ((f"{expr}.{mode}", weight),)
    elif expr in states:
        direct = ((expr, weight),)
    if direct:
        return direct
    if expr == "eye.half":
        blink = _expand_term("eye.blink", weight * 0.5, mode, states)
        return (*blink, *_paired_blink_arc(weight, mode, states)) if blink else ()
    if expr in _DERIVED_COMPOUNDS:
        return tuple(
            term
            for sub, factor in _DERIVED_COMPOUNDS[expr]
            for term in _expand_term(sub, weight * factor, mode, states)
        )
    return ()


def _merge_terms(groups: Sequence[tuple[tuple[str, float], ...]]) -> tuple[tuple[str, float], ...]:
    merged: dict[str, float] = {}
    for group in groups:
        for name, weight in group:
            if weight > 0.0:
                merged[name] = merged.get(name, 0.0) + weight
    return tuple(sorted(merged.items()))


def _compound_mixes(
    compounds: Mapping[str, Mapping[str, float]],
    states: Mapping[str, NDArray[np.float64]],
    arc_sets: set[frozenset[str]],
) -> tuple[tuple[tuple[str, float], ...], ...]:
    mixes: list[tuple[tuple[str, float], ...]] = []
    for name in sorted(compounds):
        recipe = compounds[name]
        if not recipe:
            continue
        for mode in ("bilateral", *SIDES):
            groups = [
                terms
                for expr, weight in sorted(recipe.items())
                if (terms := _expand_term(expr, float(weight), mode, states))
            ]
            if len(groups) < _MIN_MIX_TERMS:
                continue
            candidates = [_merge_terms(groups)]
            if len(groups) >= _MIN_TRIPLE_TERMS:
                candidates.extend(_merge_terms(pair) for pair in itertools.combinations(groups, 2))
            mixes.extend(
                cand
                for cand in candidates
                if len(cand) >= _MIN_MIX_TERMS and frozenset(m for m, _ in cand) not in arc_sets
            )
    return tuple(dict.fromkeys(mixes))


def _blink_blend_mixes(
    brows: Sequence[str],
    states: Mapping[str, NDArray[np.float64]],
) -> list[tuple[tuple[str, float], ...]]:
    """VRM `override_blink: blend` mixes combining brow shapes with full and peak-arc blink."""
    mixes: list[tuple[tuple[str, float], ...]] = []
    for brow in sorted(brows):
        for mode in ("bilateral", *SIDES):
            blink = _expand_term("eye.blink", 1.0, mode, states)
            brow_terms = _expand_term(brow, 1.0, mode, states)
            if not blink or not brow_terms:
                continue
            mixes.append(_merge_terms((blink, brow_terms)))
            if arc := _paired_blink_arc(1.0, mode, states):
                half_blink = _expand_term("eye.blink", 0.5, mode, states)
                mixes.append(_merge_terms((half_blink, arc, brow_terms)))
    return mixes


def _gaze_blink_mixes(states: Mapping[str, NDArray[np.float64]]) -> list[tuple[tuple[str, float], ...]]:
    """Weighted `eye_gaze` partial-blink + vertical lid-follow mixes `(w, 4w(1-w), 1 - smoothstep(w))`."""
    mixes: list[tuple[tuple[str, float], ...]] = []
    for mode in ("bilateral", *SIDES):
        if not _expand_term("eye.blink", 1.0, mode, states):
            continue
        for gaze in _VERTICAL_GAZE:
            if not _expand_term(gaze, 1.0, mode, states):
                continue
            for w in _GAZE_BLINK_WEIGHTS:
                groups = [
                    _expand_term("eye.blink", w, mode, states),
                    _expand_term(gaze, 1.0 - w * w * (3.0 - 2.0 * w), mode, states),
                ]
                if arc_terms := _paired_blink_arc(4.0 * w * (1.0 - w), mode, states):
                    groups.append(arc_terms)
                mixes.append(_merge_terms(groups))
    return mixes


def _overlays(
    states: Mapping[str, NDArray[np.float64]],
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[tuple[str, float], ...], ...], tuple[tuple[str, str], ...]]:
    exprs = native.protocol()["expressions"]
    ordered = sorted(states)
    pairs: list[tuple[str, str]] = []
    for rule in exprs["overlays"]:
        prefixes, exclude = tuple(rule["prefixes"]), tuple(rule["exclude"])
        overlays = [state for state in ordered if state.startswith(prefixes)]
        pairs.extend((state, overlay) for state in ordered if not state.startswith(exclude) for overlay in overlays)
    arcs = [
        (blink, arc)
        for suffix in ("", *(f".{s}" for s in SIDES))
        if (blink := f"eye.blink{suffix}") in states and (arc := f"eye.blink_arc{suffix}") in states
    ]
    arc_sets = {frozenset(pair) for pair in arcs}
    compounds = _compound_mixes(exprs.get("compounds", {}), states, arc_sets)
    blink_blends = _blink_blend_mixes(exprs["blink_blend"], states)
    mixes = tuple(dict.fromkeys((*compounds, *blink_blends, *_gaze_blink_mixes(states))))
    return tuple(dict.fromkeys(pairs)), mixes, tuple(dict.fromkeys(arcs))


def _state_pairs(co_active: object) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    if isinstance(co_active, str | bytes | bytearray) or not isinstance(co_active, Sequence):
        message = "co_active must be a sequence of pairs of morph names"
        raise TypeError(message)
    pairs: list[tuple[str, str]] = []
    arcs: list[tuple[str, str]] = []
    for index, pair in enumerate(co_active):
        match pair:
            case [str() as first, str() as second]:
                if arc := _arc_pair(first, second):
                    arcs.append(arc)
                else:
                    pairs.append((first, second))
            case _:
                message = f"co_active[{index}] must be a pair of morph names, got {pair!r}"
                raise ValueError(message)
    return tuple(pairs), tuple(dict.fromkeys(arcs))


class _Desk:
    """Turns the strokes as written into strokes to draw, for one side."""

    def __init__(
        self,
        driver: Geometry,
        strokes: Mapping[str, Stroke],
        lift_m: float,
        spacing_m: float,
        co_active: Sequence[tuple[str, str]] | None,
    ) -> None:
        self.driver, self.strokes, self.spacing = driver, strokes, spacing_m
        states = {
            name.removeprefix(packing.MORPH): np.asarray(shift, dtype=float)
            for name, shift in driver.point.items()
            if name.startswith(packing.MORPH)
        }
        points = np.asarray(driver.point["position"], dtype=float)
        hinge = np.asarray(driver.point.get("hinge", np.zeros_like(points)), dtype=float)
        if co_active is None:
            pairs, mixes, arcs = _overlays(states)
        else:
            pairs, arcs = _state_pairs(co_active)
            mixes = ()
        shading = None
        if "shading_normal" in driver.corner:
            corners = packing.fan(np.arange(len(driver.corner["point"])), driver.face["size"])
            shading = driver.corner["shading_normal"][corners]
        self.surface = stroke_kernel.Surface(
            points,
            packing.triangles(driver),
            states,
            hinge,
            co_active=pairs,
            co_mixes=mixes,
            arc_pairs=arcs,
            shading=shading,
        )
        self.marks = _curves(driver)
        self.size = float(np.linalg.norm(np.ptp(points, axis=0)))
        self.lift = real(lift_m, "lift_m", Range(le=_TOO_LONG * self.size))
        self._made: dict[tuple[str, str], stroke_kernel.Stroke] = {}
        # The names poses were given by, for the states they became.
        self.poses: dict[tuple[str, str], dict[str, str]] = {}

    def _curve(self, name: str) -> stroke_kernel.Curve:
        if name in self.marks:
            points = self.surface.triangles[[row["face"] for row in self.marks[name]]]
            weights = np.array([row["barycentric"] for row in self.marks[name]], dtype=float)
            return stroke_kernel.Curve(self.surface, stroke_kernel.Anchors(points, weights))
        if f"region/{name}" in self.driver.edge:
            order, closed = selection.region_edge_chain(self.driver, name, label="on")
            points = np.repeat(np.array([*order, order[0]] if closed else order)[:, None], 3, axis=1)
            weights = np.tile([1.0, 0.0, 0.0], (len(points), 1))
            return stroke_kernel.Curve(self.surface, stroke_kernel.Anchors(points, weights))
        regions = [key.removeprefix("region/") for key in self.driver.edge if key.startswith("region/")]
        message = f"no curve or stroke {name!r}; curves here: {sorted([*self.marks, *regions])}"
        raise ValueError(message)

    def known(self) -> list[str]:
        """The states of the surface, each pair by the name both sides share."""
        ends = {f".{s}" for s in SIDES}
        return sorted({state[:-2] if state[-2:] in ends else state for state in self.surface.states})

    @staticmethod
    def on_skin(spec: Stroke) -> bool:
        """Whether a stroke lies on the skin all the way."""
        return spec.get("on") is None or bool(spec.get("laid"))

    def state(self, name: str, side: str, on: str) -> str | None:
        """The morph a pose is written to, or None when it is for the other eye, hand or hem."""
        if name in self.surface.states:
            return name if name[-2:] not in {f".{s}" for s in SIDES if s != side} or not side else None
        if side:
            return name if name.endswith(f".{side}") else f"{name}.{side}"
        sided = [f"{name}.{s}" for s in SIDES if f"{name}.{s}" in self.surface.states]
        ends = [s for s in SIDES if s in on.split(".")]
        if sided and not ends:
            message = f"the driver has {sided} and no {name!r}; name the one this stroke is on"
            raise ValueError(message)
        return f"{name}.{ends[0]}" if sided else name

    def stroke(self, name: str, side: str, chain: tuple[str, ...] = ()) -> stroke_kernel.Stroke:
        """A stroke ready to draw, with the curve or the stroke it hangs on."""
        if (name, side) not in self._made:
            self._made[name, side] = self._make(name, side, chain)
        return self._made[name, side]

    def _make(self, name: str, side: str, chain: tuple[str, ...]) -> stroke_kernel.Stroke:
        if name in chain:
            message = f"strokes hang on one another: {' on '.join((*chain, name))}"
            raise ValueError(message)
        spec = self.strokes[name]
        if unknown := spec.keys() - Stroke.__annotations__.keys():
            message = f"unknown keys {sorted(unknown)}; a stroke takes {sorted(Stroke.__annotations__)}"
            raise ValueError(message)
        on = spec.get("on")
        base: stroke_kernel.Curve | stroke_kernel.Stroke | None = None
        if on is not None:
            there = ".".join(side if part == "L" and side else part for part in on.split("."))
            base = self.stroke(on, side, (*chain, name)) if on != name and on in self.strokes else self._curve(there)
        named = {
            state: pose for pose in spec.get("poses", {}) if (state := self.state(pose, side, on or "")) is not None
        }
        self.poses[name, side] = named
        poses = {state: _places(spec["poses"][pose], f"pose {pose!r}") for state, pose in named.items()}
        places = _places(spec["points"], "points")
        if short := [pose for pose, rows in poses.items() if len(rows) != len(places)]:
            message = f"poses {short} need {len(places)} points, one for each at rest"
            raise ValueError(message)
        width, depth = self._thickness(spec, [places, *poses.values()])
        laid, drawn_in = self._ways(spec, base)
        if side and _wrong_side(places):
            message = (
                "with mirror a stroke is drawn on the left side and again on the right. The left eye of a character is "
                "on the right of its picture, where x is above 0"
            )
            raise ValueError(message)
        normals = spec.get("normals", "skin")
        if normals not in ("skin", "geometry"):
            message = "normals must be 'skin' or 'geometry'"
            raise ValueError(message)
        rear = spec.get("rear_share", 0.0)
        bevel = spec.get("bevel", 0.0)
        under = spec.get("under", 0.0)
        default_lift = (
            _OVER
            if isinstance(base, stroke_kernel.Stroke)
            else self.lift
            + _OVER * sum(self.on_skin(self.strokes[key]) for key in itertools.takewhile(name.__ne__, self.strokes))
        )
        lift = real(spec.get("lift_m", default_lift), "lift_m", Range(le=_TOO_LONG * self.size))
        return stroke_kernel.Stroke(
            self.surface,
            places,
            poses,
            width,
            depth,
            base,
            SIDES.get(side, 1.0),
            lift,
            self.spacing,
            laid,
            drawn_in,
            rear_share=rear,
            bevel=bevel,
            normals=normals,
            snap_boundary=spec.get("snap_boundary", True),
            under=under,
            side=side or None,
        )

    def _thickness(
        self, spec: Stroke, given: Sequence[NDArray[np.float64]]
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        """Width and depth, checked with every place for being in metres."""
        width, depth = (None if spec.get(key) is None else _profile(spec[key], key) for key in ("width", "depth"))
        if width is not None and not width.any():
            message = "width is 0 all along, so there is nothing to see"
            raise ValueError(message)
        lengths = [rows[:, 1:] for rows in given if rows.shape[1] == max(_PLACE)]
        lengths += [values for values in (width, depth) if values is not None]
        longest = max((float(abs(rows).max()) for rows in lengths), default=0.0)
        if longest > _TOO_LONG * self.size:
            message = f"a length of {longest:g} on a surface {self.size:.3g} across; lengths are in metres"
            raise ValueError(message)
        return width, depth

    def _ways(self, spec: Stroke, base: stroke_kernel.Curve | stroke_kernel.Stroke | None) -> tuple[bool, str]:
        """Whether a stroke is laid on the skin from a curve, and the shape of the skin its places are on."""
        laid, state = bool(spec.get("laid", False)), spec.get("state")
        if laid and not isinstance(base, stroke_kernel.Curve):
            message = "laid is for a stroke whose places are given from a curve: name it with 'on'"
            raise ValueError(message)
        if not state:
            return laid, stroke_kernel.REST
        if not self.on_skin(spec):
            message = "state is for a stroke that lies on the skin; one on a curve has poses"
            raise ValueError(message)
        name = f"drawn in {state}"
        self.surface.poses[name] = packing.in_state(self.driver, state)
        return laid, name


def _wrong_side(places: NDArray[np.float64]) -> bool:
    return places.shape[1] < max(_PLACE) and bool((places[:, 0] < 0).all())


def _skin(held: NDArray[np.float64], used: NDArray[Any]) -> dict[str, Any]:
    """The strongest of the driver's skin weights at each point."""
    order = np.argsort(-held, axis=1, kind="stable")[:, :_INFLUENCES]
    kept = np.take_along_axis(held, order, axis=1)
    pad = _INFLUENCES - kept.shape[1]
    kept = np.pad(kept / kept.sum(axis=1, keepdims=True), ((0, 0), (0, pad)))
    named = np.pad(used[order], ((0, 0), (0, pad)))
    return {"joints": np.where(kept > 0, named, 0).astype(np.uint16), "weights": kept.astype(np.float32)}


def _built(driver: Geometry, drawn: Mapping[str, _Line], boxes: Mapping[str, Any]) -> dict[str, Any]:
    """Every stroke in one kernel mesh, with a region for each and the skin weights of the driver where it lies."""
    grids = {name: one for name, one in drawn.items() if isinstance(one, stroke_kernel.Drawn)}
    built = native.sheets({name: one.sheet(boxes[name]) for name, one in grids.items()}) if grids else {"charts": {}}
    charts = built["charts"]
    parts = [mesh_topology.sheets_pack_dict(built)] if grids else []
    parts += [
        stroke_kernel.piece(name, one, boxes[name]) for name, one in drawn.items() if isinstance(one, stroke_kernel.Cut)
    ]
    mesh = stroke_kernel.joined(parts)
    if "skin_joint" not in driver.point:
        return mesh
    joints = np.asarray(driver.point["skin_joint"]).reshape(len(driver.point["id"]), -1)
    used, slot = np.unique(joints, return_inverse=True)
    dense = np.zeros((len(joints), len(used)))
    weights = np.asarray(driver.point["skin_weight"], dtype=float).reshape(joints.shape)
    np.add.at(dense, (np.arange(len(joints))[:, None], slot.reshape(joints.shape)), weights)
    rows = []
    for name in sorted(charts, key=lambda key: charts[key]["start"]):
        followed = grids[name].follow(dense)
        columns = [k % followed.shape[1] for k in range(charts[name]["columns"])]
        rows.append(followed[:, columns].reshape(-1, len(used)))
    rows += [one.follow(dense) for name, one in drawn.items() if name not in grids]
    return mesh | _skin(np.concatenate(rows), used)


def _told(desk: _Desk, name: str, sides: Sequence[str], drawn: Mapping[str, _Line]) -> dict[str, Any]:
    """A stroke as `strokes` takes it, with its places on the curve it is on, and its poses by the names given."""
    spec: dict[str, Any] = Data(dict(desk.strokes[name])).to_plain()
    if not drawn[_grid(name, sides[0])].relative:
        return spec
    poses: dict[str, Any] = {}
    for side in reversed(sides):
        rows = {state: places.round(5).tolist() for state, places in drawn[_grid(name, side)].relative.items()}
        poses |= {pose: rows[state] for state, pose in desk.poses[name, side].items()}
    return spec | {"points": rows[stroke_kernel.REST]} | ({"poses": poses} if poses else {})


def _grid(name: str, side: str) -> str:
    return f"{name}.{side}" if side else name


def _format_fold_details(states: Mapping[str, Mapping[str, int]]) -> str:
    items = list(states.items())
    if len(items) > _MAX_WARNING_STATES:
        top = sorted(items, key=lambda item: -(item[1]["crossings"] + item[1]["folded_triangles"]))[
            :_SHOWN_WARNING_STATES
        ]
        shown = ", ".join(
            f"{state} ({info['crossings']} crossings, {info['folded_triangles']} folded)" for state, info in top
        )
        return f"{shown}, and {len(items) - _SHOWN_WARNING_STATES} more"
    return ", ".join(
        f"{state} ({info['crossings']} crossings, {info['folded_triangles']} folded)" for state, info in items
    )


def _crossing_warnings(crossings: Mapping[str, Mapping[str, int]]) -> list[str]:
    found: list[str] = []
    for pair, states in crossings.items():
        first, second = pair.split(":", 1)
        items = list(states.items())
        if len(items) > _MAX_WARNING_STATES:
            top = sorted(items, key=lambda item: -item[1])[:_SHOWN_WARNING_STATES]
            shown = ", ".join(f"{state} ({count} crossings)" for state, count in top)
            details = f"{shown}, and {len(items) - _SHOWN_WARNING_STATES} more"
        else:
            details = ", ".join(f"{state} ({count} crossings)" for state, count in items)
        found.append(f"strokes {first!r} and {second!r} cross in {details}. Increase lift_m or adjust points/poses")
    return found


def _warnings(
    desk: _Desk,
    sides: Sequence[str],
    drawn: Mapping[str, _Line],
    folds: Mapping[str, Mapping[str, Mapping[str, int]]],
    crossings: Mapping[str, Mapping[str, int]],
) -> list[str]:
    """What would otherwise only show in a picture."""
    found = []
    for name in desk.strokes:
        one = drawn[_grid(name, sides[0])]
        if isinstance(one, stroke_kernel.Drawn) and (deep := stroke_kernel.hidden(desk.surface, one)):
            found.append(
                f"stroke {name!r} lies under the skin, up to {1000 * deep:.1f} mm deep, and does not show. Move its "
                "points forward, or give [x, y] and it lies on the skin"
            )
        if isinstance(one, stroke_kernel.Cut) and one.pieces > _PIECES:
            found.append(
                f"stroke {name!r} broke into {one.pieces} separate pieces, as around a fold or an ear; check a picture "
                "or split it into strokes"
            )
        if desk.on_skin(desk.strokes[name]) and one.landed < _LANDED:
            found.append(
                f"only {one.landed:.0%} of stroke {name!r} is on skin that is seen from where it faces; the rest is "
                "over an opening, beside the skin or behind other skin, as an ear"
            )
        if isinstance(one, stroke_kernel.Drawn):
            found += [
                f"stroke {name!r} stands up to {1000 * off:.0f} mm off the skin in "
                f"{desk.poses[name, sides[0]][pose]!r}, "
                "since the skin comes that far forward there in other states. Keep the pose further from the eye"
                for pose, off in one.off.items()
                if off > _STANDS_OFF
            ]
        if bad := folds.get(name):
            found.append(
                f"stroke {name!r} folds or self-crosses in {_format_fold_details(bad)}. "
                "Narrow the width or soften the bend"
            )
        strange = {pose for state, pose in desk.poses[name, sides[0]].items() if state not in desk.surface.states}
        if desk.on_skin(desk.strokes[name]):
            # One that slides over the skin has poses of its own. Only one of a kind the skin has can be a slip.
            families = {state.split(".")[0] for state in desk.known()}
            strange = {pose for pose in strange if pose.split(".")[0] in families}
        if strange and desk.surface.states:
            found.append(
                f"stroke {name!r} has poses {sorted(strange)} that the surface under it does not take, so it moves "
                f"alone in them. The surface takes {desk.known()}"
            )
    found.extend(_crossing_warnings(crossings))
    return found


def _order(strokes: Mapping[str, Stroke]) -> list[str]:
    """Dependency order (parent before child), preserving insertion order among independent strokes."""
    ordered: list[str] = []
    seen: set[str] = set()

    def visit(name: str, stack: set[str]) -> None:
        if name in seen or name in stack:
            return
        parent = strokes[name].get("on")
        if parent is not None and parent != name and parent in strokes:
            visit(parent, stack | {name})
        seen.add(name)
        ordered.append(name)

    for name in strokes:
        visit(name, set())
    return ordered


def _draw(desk: _Desk, sides: Sequence[str]) -> tuple[dict[str, _Line], dict[str, NDArray[np.float64] | None]]:
    """Every stroke on every side, cleared against earlier strokes, and the box its UVs go into."""
    drawn: dict[str, _Line] = {}
    boxes: dict[str, NDArray[np.float64] | None] = {}
    names = _order(desk.strokes)
    for side in sides:
        specs: list[tuple[str, stroke_kernel.Stroke]] = []
        for name in names:
            try:
                specs.append((name, desk.stroke(name, side)))
            except ValueError as error:
                message = f"stroke {name!r}: {error}"
                raise ValueError(message) from error
        # Finalize skin-laid Cut strokes before overhanging Drawn cards so lashes clear eyeliner, not vice versa.
        ordered = [item for item in specs if item[1].is_cut] + [item for item in specs if not item[1].is_cut]
        earlier: list[_Line] = []
        for name, stroke in ordered:
            uv = desk.strokes[name].get("uv")
            try:
                parent_name = desk.strokes[name].get("on")
                parent = (
                    drawn[_grid(parent_name, side)]
                    if parent_name is not None and parent_name != name and parent_name in desk.strokes
                    else None
                )
                built = stroke.build(parent)
                if earlier:
                    built = stroke_kernel.clear_strokes(built, earlier, desk.surface, _OVER, side=side or None)
                grid_name = _grid(name, side)
                drawn[grid_name] = built
                earlier.append(built)
                boxes[grid_name] = box = None if uv is None else _profile(uv, "uv")
                if box is not None and len(box) != _BOX:
                    message = "uv needs [u0, v0, u1, v1]"
                    raise ValueError(message)  # noqa: TRY301
            except ValueError as error:
                message = f"stroke {name!r}: {error}"
                raise ValueError(message) from error
    return drawn, boxes


def _audit_folds(
    strokes: Mapping[str, Stroke],
    sides: Sequence[str],
    drawn: Mapping[str, _Line],
    surface: stroke_kernel.Surface,
) -> tuple[dict[str, dict[str, dict[str, int]]], dict[str, dict[str, int]]]:
    """Per-stroke real self-fold and driver-overlap audits merged across mirrored sides."""
    per_grid_folds, per_grid_overlaps = stroke_kernel.audit_folds(drawn, surface)
    folds: dict[str, dict[str, dict[str, int]]] = {}
    overlaps: dict[str, dict[str, int]] = {}
    for name in strokes:
        merged_folds: dict[str, dict[str, int]] = {}
        merged_overlaps: dict[str, int] = {}
        for side in sides:
            grid = _grid(name, side)
            for state, counts in per_grid_folds.get(grid, {}).items():
                slot = merged_folds.setdefault(state, {"crossings": 0, "folded_triangles": 0})
                slot["crossings"] += counts["crossings"]
                slot["folded_triangles"] += counts["folded_triangles"]
            for state, count in per_grid_overlaps.get(grid, {}).items():
                merged_overlaps[state] = merged_overlaps.get(state, 0) + count
        if merged_folds:
            folds[name] = merged_folds
        if merged_overlaps:
            overlaps[name] = merged_overlaps
    return folds, overlaps


@register(id="layer_strip")
def layer_strip(  # noqa: PLR0913
    driver: Geometry,
    *,
    strokes: Mapping[str, Stroke],
    mirror: bool = False,
    co_active: Sequence[tuple[str, str]] | None = None,
    lift_m: NonNegative = 0.0003,
    spacing_m: Positive = 0.0008,
) -> tuple[Geometry, dict[str, Any]]:
    """Draw eyelashes, eyeliner, an eyelid crease, brows, lips or a trim as strokes on a surface.

    Each stroke takes the following keys. Only `points` is required. Lengths are in metres.

    - `points`: `[x, y, z]`, as `Picture.points_at` reads them off a picture, or `[x, y]` in front view, which takes the
      depth of the skin, or of the curve it is on where that is further forward. On a curve also
      `[t, out, up, forward]`: how far along it, 0 to 1, and how far off it. `report["strokes"]` is `strokes` with
      the places of those on a curve in this last form, which fits another face too: change a point and give it back.
    - `on`: what it hangs on: numbered landmarks such as `eye.L.upper`, which `eye_rig` names, an `edge["region/*"]`, or
      another stroke. Without it the stroke lies on the skin.
    - `laid`: True lays a stroke on the skin though its places are given from a curve. A crease 5 mm above the lid is
      `{"on": "eye.L.upper", "laid": True, "width": [0, .001, 0], "points": [[0, 0, .003, 0], [.5, 0, .005, 0],
      [1, 0, .004, 0]]}` on any face.
    - A stroke on the skin that crosses an open eye or the line between two lips is cut there, and each piece goes with
      its own side. `state` says in which state its places are, by name or by weights such as `{"eye.blink": 0.5}`: a
      scar over the eye drawn with `"state": "eye.blink"` is one line when the eye is shut.
    - `width`: one number, or several from start to end; `[0.003, 0]` runs out in a point. A stroke on a curve without a
      width fills from the curve out to its points, as the body of a lash does. One on the skin gets no wider where a
      state stretches the skin.
    - `depth` defaults to zero for a single open sheet. Positive values produce a watertight closed volume: finite
      ends are capped automatically and zero-depth ends pinch cleanly. A filling stroke thins from the curve to its
      edge; a pointed child tuft with scalar `depth` tapers smoothly to zero at its tip. `rear_share` is the fraction
      of depth behind the line, zero by default.
    - `bevel` (0 to 1, default 0) smoothly crowns thickness across the stroke width from full depth at the center to
      `1 - bevel` at the edges on laid, sliding, ribbon, and child strokes.
    - `normals` takes "skin" (the nearest skin shading normals, or smooth skin normals) or "geometry".
    - A stroke on another starts on the outer edge of a filling stroke or the nearer side of a band. Its width
      says how much edge it takes. `under` moves it back across a fraction of the parent (default zero).
      A stroke's own `lift_m` overrides the layer lift. Children default to 0.00002 m above their parent.
    - `snap_boundary` moves a front-view endpoint just inside an opening to the nearest rim within one spacing
      or half the maximum width, whichever is larger. Set it to False to reject missed endpoints.
    - `poses`: the same points in another state, for what turns over: `{"eye.blink": [...]}`, or for what moves by
      itself: `{"brow.angry": [...]}`. In every state without points the stroke goes with what it hangs on. One on the
      skin that has poses, as a brow, slides over it as a sheet of its own. It stays in front of what the lids do under
      it, for which it may stand a little off the skin, and is not cut at an opening.
    - `uv`: `[u0, v0, u1, v1]`, its place in an image, all of it unless given. `u` runs along the stroke and `v` across
      it. On a thick one `v` goes over the front to 0.5 and back behind it to 1; of a lash the front is the lower face,
      from the lid to the edge, and the back the upper one.

    `co_active` lists pairs of driver morph names to check together under sliding and hanging strokes. By default the
    expression protocol supplies overlay pairs, weighted compound mixes, quadratic `(eye.blink, eye.blink_arc)`
    arcs, `blink_blend` brow-blink mixes, and `eye_gaze` partial-blink + vertical-gaze mixes. Pass an empty list to
    check only single morphs.

    Of two strokes on the skin that cross, the later one lies on top. Give a part drawn over another a larger `lift_m`.

    `report["landed"]` has how much of each stroke has skin behind it, 0 to 1. The rest is over an opening, as the
    middle of a scar over an open eye, or behind other skin.
    `report["clearance_m"]` gives the largest extra forward correction per stroke.
    `report["self_folds"]` reports any stroke and state with residual self-crossings or folded triangles.
    `report["driver_overlaps"]` reports stroke-triangle crossings inherited from pre-existing overlapping triangles on
    the driver surface (such as closed lips), separate from real stroke folds.
    `report["stroke_crossings"]` reports any pair of strokes and state or mix with residual inter-stroke crossings.

    Makeup with an edge is a stroke; what fades out is painted with `texture.paint`.

    `mirror` draws the left side again on the right, with `eye.L.upper` read as `eye.R.upper`. The part has a region for
    each name up to its first dot, so `lash.1` and `lash.2` are both `lash`, and `lash.L`, `lash.R` when mirrored.
    Its morphs have the names of the driver's, so the same expressions move both. `report["expressions"]` has those the
    driver does not know, for `expression_mix(binds=...)`.

    See also: `eye_rig`, `mesh.sheets`, `layer_transfer`.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [0,1,2,3], 4)
    >>> strip, _ = layer_strip(g, strokes={"line": {"points": [[.2,.5],[.8,.5]], "width": [0,.1,0]}}, lift_m=.1)
    >>> strip.point["position"][:, 2].min().round(3), "region/line" in strip.face
    (np.float32(0.1), True)
    """
    if not strokes:
        message = "strokes is empty; give at least one by name"
        raise ValueError(message)
    desk = _Desk(driver, strokes, lift_m, spacing_m, co_active)
    sides = tuple(SIDES) if mirror else ("",)
    drawn, boxes = _draw(desk, sides)
    geometry = packing.to_geometry(_built(driver, drawn, boxes))
    stems: dict[str, set[str]] = {}
    for name, side in itertools.product(strokes, sides):
        stem = name.split(".")[0]
        for region in {stem, _grid(stem, side)}:
            stems.setdefault(region, set()).add(_grid(name, side))
    regions: dict[str, Any] = {f"region/{grid}": None for grid in drawn}
    regions |= {
        f"region/{stem}": np.any([geometry.face[f"region/{grid}"] for grid in grids], axis=0)
        for stem, grids in stems.items()
    }
    whole = {"joints": driver.whole["joints"]} if "joints" in driver.whole else {}
    fresh: dict[str, set[str]] = {}
    for morph in {state for one in drawn.values() for state in one.states} - desk.surface.states.keys():
        if morph:
            pose = morph[:-2] if mirror else morph
            fresh.setdefault(pose, set()).add(morph)
    folds, driver_overlaps = _audit_folds(strokes, sides, drawn, desk.surface)
    crossings = stroke_kernel.stroke_crossings(drawn, desk.surface)
    report: dict[str, Any] = {
        "strokes": {name: _told(desk, name, sides, drawn) for name in strokes},
        "landed": {name: round(min(drawn[_grid(name, side)].landed for side in sides), 4) for name in strokes},
        "clearance_m": {name: max(drawn[_grid(name, side)].clearance for side in sides) for name in strokes},
        "self_folds": folds,
        "driver_overlaps": driver_overlaps,
        "stroke_crossings": crossings,
        "expressions": {
            pose: {"morphs": [{"morph": morph, "weight": 1.0} for morph in sorted(morphs)]}
            for pose, morphs in sorted(fresh.items())
        },
    }
    if warnings := _warnings(desk, sides, drawn, folds, crossings):
        report["warnings"] = warnings
    return geometry.replace(face=regions, whole=whole), report


@register(id="layer_seat", point_sources=points_from("geometry"))
def layer_seat(  # noqa: PLR0913
    geometry: Geometry,
    driver: Geometry,
    *,
    axis: Vec3,
    clearance: Finite = 0.0,
    base: str | None = None,
    pins: Mapping[str, int] | None = None,
    tolerance: NonNegative = 0.0,
    region: str | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Set a hard part, such as a button, badge or hair clip, on a surface.

    Seat a rigid base region along the outward axis on a driver region.
    Pins map names to stable point IDs and constrain tilt.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> seated, report = layer_seat(g,g,axis=[0,0,1],clearance=1)
    >>> float(seated.point["position"][0,2])
    1.0
    """
    pin_rows = {}
    if pins:
        rows = packing.rows_by_id(geometry.point["id"])
        for name, point_id in pins.items():
            found = rows.get(point_id)
            if found is None:
                message = f"pin {name} references unknown point ID {point_id}"
                raise ValueError(message)
            pin_rows[name] = found[-1]
    settings = {"axis": axis, "clearance": clearance, "base": base, "pins": pin_rows, "tolerance": tolerance}
    positions, report = native.layer_seat(packing.surface(geometry), packing.surface(driver), settings, region)
    corner = {}
    if "normal" in geometry.corner:
        corner["normal"] = native.vertex_normals(positions, packing.triangles(geometry))[geometry.corner["point"]]
    return geometry.replace(point={"position": positions}, corner=corner), {"pins": report}


@register(id="layer_transfer", point_sources=points_from("geometry"))
def layer_transfer(  # noqa: PLR0913
    geometry: Geometry,
    driver: Geometry,
    *,
    anchors: Sequence[Mapping[str, Any]] | None = None,
    region: str | None = None,
    keep_skin: bool = False,
    morphs: Sequence[str] | None = None,
) -> Geometry:
    """Make a thin layer, such as lashes, brows or makeup, move with the skin below: copy weights and morphs from it.

    Take skin and morphs from a driver, at stable face anchors or at the nearest points of one of its regions.

    A layer then moves with the surface it lies on. For a motion of its own, keep its moved shape with `shape.morph`.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> driver = g.replace(point={"morph/lift": [[0,0,1]]*3})
    >>> layer_transfer(g,driver,morphs=["lift"]).point["morph/lift"][:, 2].tolist()
    [1.0, 1.0, 1.0]
    """
    if anchors is not None and region is not None:
        message = "anchors and region are mutually exclusive"
        raise ValueError(message)
    source = packing.surface(driver)
    if morphs is not None:
        missing = set(morphs) - source["morphs"].keys()
        if missing:
            message = f"unknown driver morphs {sorted(missing)}"
            raise ValueError(message)
        source["morphs"] = {k: source["morphs"][k] for k in morphs}
    rows = None if anchors is None else packing.anchor_rows(driver, anchors)
    mesh = native.layer_transfer(packing.surface(geometry), source, keep_skin=keep_skin, anchors=rows, region=region)
    changes = {packing.MORPH + k: v for k, v in mesh["morphs"].items()}
    whole: dict[str, Any] = {}
    if not keep_skin and mesh["joints"] is not None and mesh["weights"] is not None:
        changes.update(skin_joint=mesh["joints"], skin_weight=mesh["weights"])
        whole["joints"] = tuple(driver.whole["joints"]) if "joints" in driver.whole else None
    return geometry.replace(point=changes, whole=whole)
