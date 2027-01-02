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
from kata.kernels import camera as camera_kernel
from kata.kernels import native
from kata.kernels import stroke as stroke_kernel
from kata.kernels.mesh import seam_topology as mesh_seam_topology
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


_MIN_MIX_TERMS = 2
_ARC_PAIR_LEN = 2
_MAX_WARNING_STATES = 4
_SHOWN_WARNING_STATES = 3


def _parse_weighted_mix(item: Mapping[object, object], index: int) -> tuple[tuple[str, float], ...]:
    if len(item) < _MIN_MIX_TERMS:
        message = f"co_active[{index}] mapping must name at least 2 morphs, got {item!r}"
        raise ValueError(message)
    weighted: list[tuple[str, float]] = []
    for key, raw_w in sorted(item.items(), key=lambda pair: str(pair[0])):
        if not isinstance(key, str) or not key:
            message = f"co_active[{index}] keys must be non-empty morph names, got {key!r}"
            raise ValueError(message)
        w = real(raw_w, f"co_active[{index}][{key!r}]", Range(gt=0.0))
        weighted.append((key, w))
    return tuple(weighted)


def _parse_name_group(item: Sequence[object], index: int) -> tuple[str, ...]:
    if len(item) < _MIN_MIX_TERMS or not all(isinstance(name, str) and name for name in item):
        message = f"co_active[{index}] must be a sequence of at least 2 morph names, got {item!r}"
        raise ValueError(message)
    names = tuple(str(name) for name in item)
    if len(set(names)) != len(names):
        message = f"co_active[{index}] contains duplicate morph names: {item!r}"
        raise ValueError(message)
    return names


def _parse_co_active(
    co_active: object,
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[tuple[str, float], ...], ...]]:
    if co_active is None:
        return (), ()
    if isinstance(co_active, str | bytes | bytearray) or not isinstance(co_active, Sequence):
        message = "co_active must be a sequence of morph name groups or {morph: weight} mappings"
        raise TypeError(message)
    pairs: list[tuple[str, str]] = []
    mixes: list[tuple[tuple[str, float], ...]] = []
    for index, item in enumerate(co_active):
        if isinstance(item, Mapping):
            mixes.append(_parse_weighted_mix(item, index))
        elif isinstance(item, Sequence) and not isinstance(item, str | bytes | bytearray):
            names = _parse_name_group(item, index)
            if len(names) == _MIN_MIX_TERMS:
                pairs.append((names[0], names[1]))
            else:
                mixes.append(tuple(sorted((name, 1.0) for name in names)))
        else:
            message = (
                f"co_active[{index}] must be a sequence of >=2 morph names or a {{morph: weight}} mapping, got {item!r}"
            )
            raise TypeError(message)
    return tuple(dict.fromkeys(pairs)), tuple(dict.fromkeys(mixes))


def _parse_arcs(arcs: object) -> tuple[tuple[str, str], ...]:
    if arcs is None:
        return ()
    if isinstance(arcs, str | bytes | bytearray) or not isinstance(arcs, Sequence):
        message = "arcs must be a sequence of [linear, arc] morph name pairs"
        raise TypeError(message)
    parsed: list[tuple[str, str]] = []
    for index, pair in enumerate(arcs):
        if (
            isinstance(pair, str | bytes | bytearray)
            or not isinstance(pair, Sequence)
            or len(pair) != _ARC_PAIR_LEN
            or not all(isinstance(name, str) and name for name in pair)
            or pair[0] == pair[1]
        ):
            message = f"arcs[{index}] must be a pair of distinct morph names [linear, arc], got {pair!r}"
            raise ValueError(message)
        parsed.append((pair[0], pair[1]))
    return tuple(dict.fromkeys(parsed))


class _Desk:
    """Turns the strokes as written into strokes to draw, for one side."""

    def __init__(  # noqa: PLR0913
        self,
        driver: Geometry,
        strokes: Mapping[str, Stroke],
        lift_m: float,
        spacing_m: float,
        co_active: Sequence[Sequence[str] | Mapping[str, float]] | None,
        *,
        arcs: Sequence[Sequence[str]] | None = None,
        camera: Data | Mapping[str, Any] | Sequence[float] | None = None,
        mirror: bool = False,
        mirror_center: float | None = None,
    ) -> None:
        self.driver, self.strokes, self.spacing = driver, strokes, spacing_m
        if mirror_center is not None and not mirror:
            message = "mirror_center requires mirror=True"
            raise ValueError(message)
        raw_cam = camera.to_plain() if isinstance(camera, Data) else camera
        frame = camera_kernel.view_frame(raw_cam)
        if frame.eye is not None:
            message = (
                "layer_strip uses orthographic view projection and does not accept a perspective camera; "
                "pass an orthographic camera such as orbit_camera(..., height_m=...), [yaw, pitch], or [x, y, z], "
                "or pass 3D world [x, y, z] points"
            )
            raise ValueError(message)
        self.basis = frame.basis
        self.identity_rot = bool(np.array_equal(self.basis, np.eye(3)))
        raw_points = np.asarray(driver.point["position"], dtype=float)
        view_points = raw_points if self.identity_rot else raw_points @ self.basis.T
        if mirror:
            if mirror_center is not None:
                center = float(mirror_center)
            elif len(view_points) and float(view_points[:, 0].min()) < 0.0 < float(view_points[:, 0].max()):
                center = 0.0
            elif len(view_points):
                center = 0.5 * float(view_points[:, 0].min() + view_points[:, 0].max())
            else:
                center = 0.0
        else:
            center = 0.0
        self.origin = np.array([center, 0.0, 0.0], dtype=float)
        self.is_identity = self.identity_rot and center == 0.0
        points = view_points if center == 0.0 else view_points - self.origin
        states = {
            name.removeprefix(packing.MORPH): self._to_local_vec(np.asarray(shift, dtype=float))
            for name, shift in driver.point.items()
            if name.startswith(packing.MORPH)
        }
        hinge = self._to_local_vec(np.asarray(driver.point.get("hinge", np.zeros_like(raw_points)), dtype=float))
        self.explicit_co_active = co_active is not None or arcs is not None
        eff_co_active = driver.whole.get("co_active") if co_active is None else co_active
        eff_arcs = driver.whole.get("arcs") if arcs is None else arcs
        pairs, mixes = _parse_co_active(eff_co_active)
        arc_pairs = _parse_arcs(eff_arcs)
        shading = None
        if "shading_normal" in driver.corner:
            corners = packing.fan(np.arange(len(driver.corner["point"])), driver.face["size"])
            shading = self._to_local_vec(np.asarray(driver.corner["shading_normal"][corners], dtype=float))
        self.surface = stroke_kernel.Surface(
            points,
            packing.triangles(driver),
            states,
            hinge,
            co_active=pairs,
            co_mixes=mixes,
            arc_pairs=arc_pairs,
            shading=shading,
        )
        self.marks = _curves(driver)
        self.size = float(np.linalg.norm(np.ptp(points, axis=0)))
        self.lift = real(lift_m, "lift_m", Range(le=_TOO_LONG * self.size))
        self._made: dict[tuple[str, str], stroke_kernel.Stroke] = {}
        # The names poses were given by, for the states they became.
        self.poses: dict[tuple[str, str], dict[str, str]] = {}

    def _to_local_vec(self, vectors: NDArray[np.float64]) -> NDArray[np.float64]:
        return vectors if self.identity_rot else np.asarray(vectors @ self.basis.T, dtype=float)

    def _to_local_places(self, rows: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.is_identity or rows.shape[1] == max(_PLACE):
            return rows
        if rows.shape[1] == min(_PLACE):
            return rows if self.origin[0] == 0.0 else rows - self.origin[:2]
        return np.asarray(rows @ self.basis.T - self.origin, dtype=float)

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
            parts = on.split(".")
            there = ".".join(side if part in SIDES and side else part for part in parts)
            base = self.stroke(on, side, (*chain, name)) if on != name and on in self.strokes else self._curve(there)
        named = {
            state: pose for pose in spec.get("poses", {}) if (state := self.state(pose, side, on or "")) is not None
        }
        self.poses[name, side] = named
        poses = {
            state: self._to_local_places(_places(spec["poses"][pose], f"pose {pose!r}"))
            for state, pose in named.items()
        }
        places = self._to_local_places(_places(spec["points"], "points"))
        if short := [pose for pose, rows in poses.items() if len(rows) != len(places)]:
            message = f"poses {short} need {len(places)} points, one for each at rest"
            raise ValueError(message)
        width, depth = self._thickness(spec, [places, *poses.values()])
        laid, drawn_in = self._ways(spec, base)
        sign = 1.0 if not side or side == self._authored_side(name, places) else -1.0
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
            sign,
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

    def _authored_side(self, name: str, places: NDArray[np.float64]) -> str:
        """Which mirror side ('L' or 'R') the authored coordinates belong to."""
        cur: str | None = name
        seen: set[str] = set()
        while cur is not None and cur in self.strokes and cur not in seen:
            seen.add(cur)
            on = self.strokes[cur].get("on")
            if on is None:
                break
            if on in self.strokes:
                cur = on
                continue
            parts = on.split(".")
            if "R" in parts and "L" not in parts:
                return "R"
            if "L" in parts and "R" not in parts:
                return "L"
            break
        if places.shape[1] == max(_PLACE):
            return "L"
        x_dir = -1.0 if self.basis[0, 0] < 0.0 else 1.0
        return "R" if bool((x_dir * places[:, 0] < 0.0).all()) else "L"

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
        self.surface.poses[name] = self._to_local_vec(packing.in_state(self.driver, state))
        return laid, name


def _skin(held: NDArray[np.float64], used: NDArray[Any]) -> dict[str, Any]:
    """The strongest of the driver's skin weights at each point."""
    order = np.argsort(-held, axis=1, kind="stable")[:, :_INFLUENCES]
    kept = np.take_along_axis(held, order, axis=1)
    pad = _INFLUENCES - kept.shape[1]
    kept = np.pad(kept / kept.sum(axis=1, keepdims=True), ((0, 0), (0, pad)))
    named = np.pad(used[order], ((0, 0), (0, pad)))
    return {"joints": np.where(kept > 0, named, 0).astype(np.uint16), "weights": kept.astype(np.float32)}


def _built(desk: _Desk, drawn: Mapping[str, _Line], boxes: Mapping[str, Any]) -> dict[str, Any]:
    """Every stroke in one kernel mesh in world space, with a region for each and the driver's skin weights."""
    driver = desk.driver
    grids = {name: one for name, one in drawn.items() if isinstance(one, stroke_kernel.Drawn)}
    built = native.sheets({name: one.sheet(boxes[name]) for name, one in grids.items()}) if grids else {"charts": {}}
    charts = built["charts"]
    parts = [mesh_topology.sheets_pack_dict(built)] if grids else []
    parts += [
        stroke_kernel.piece(name, one, boxes[name]) for name, one in drawn.items() if isinstance(one, stroke_kernel.Cut)
    ]
    mesh = stroke_kernel.joined(parts)
    if not desk.is_identity:
        mesh["positions"] = ((mesh["positions"].astype(float) + desk.origin) @ desk.basis).astype(np.float32)
        if not desk.identity_rot:
            mesh["normals"] = (mesh["normals"].astype(float) @ desk.basis).astype(np.float32)
            mesh["morphs"] = {k: (v.astype(float) @ desk.basis).astype(np.float32) for k, v in mesh["morphs"].items()}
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


def _co_active_warnings(desk: _Desk, drawn: Mapping[str, _Line]) -> list[str]:
    available = set(desk.surface.states) | {state for one in drawn.values() for state in one.states if state}
    referenced = {
        *(name for pair in desk.surface.co_active for name in pair),
        *(name for mix in desk.surface.co_mixes for name, _ in mix),
        *(name for pair in desk.surface.arc_pairs for name in pair),
    }
    found: list[str] = []
    if referenced:
        if missing := sorted(referenced - available):
            found.append(
                f"co_active/arcs references morphs {missing} not present on the driver or strokes; "
                f"known morphs: {sorted(available)}"
            )
    elif (
        not desk.explicit_co_active
        and len(available) >= _MIN_MIX_TERMS
        and any(not desk.on_skin(spec) or bool(spec.get("poses")) for spec in desk.strokes.values())
    ):
        found.append(
            "driver has multiple morphs without a co_active/arcs table (pass co_active/arcs or store them in "
            "driver.whole); combined morph states were not checked (pass co_active=[] to silence)"
        )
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
        if isinstance(one, stroke_kernel.Cut) and (one.pieces > _PIECES or one.broken_at_fold):
            cause = "across an occluded fold or overhang" if one.broken_at_fold else "as around a fold or an ear"
            found.append(
                f"stroke {name!r} broke into {one.pieces} separate pieces, {cause}; check a picture "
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
                "since the skin comes that far forward there in other states. Keep the pose further from the moving "
                "region"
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
    found.extend(_co_active_warnings(desk, drawn))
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
    camera: Data | Mapping[str, Any] | Sequence[float] | None = None,
    mirror: bool = False,
    mirror_center: Finite | None = None,
    co_active: Sequence[Sequence[str] | Mapping[str, float]] | None = None,
    arcs: Sequence[Sequence[str]] | None = None,
    lift_m: NonNegative = 0.0003,
    spacing_m: Positive = 0.0008,
) -> tuple[Geometry, dict[str, Any]]:
    """Draw eyelashes, eyeliner, an eyelid crease, brows, lips or a trim as strokes on a surface from any camera view.

    Each stroke takes the following keys. Only `points` is required. Lengths are in metres.

    - `points`: `[x, y, z]` in world space (as `Picture.points_at` reads them off a picture), or `[u, v]` in the
      `camera` view projected from the world origin onto camera `(right, up)` (front `+Z` by default, matching
      `kata.render(..., camera=camera, look={"grid": True})`, so in a back `[180, 0]` view `right = -X` regardless of
      an `orbit_camera` target), which takes the depth of the surface or of the curve it hangs on where that is closer
      to the camera. On a curve also `[t, out, up, forward]` in the view frame: how far along it, 0 to 1, and how far
      off it. `report["strokes"]` is `strokes` with the places of those on a curve in this last form, which fits
      another mesh too.
    - `on`: what it hangs on: numbered landmarks such as `eye.L.upper`, an `edge["region/*"]`, or another stroke.
      Without it the stroke lies on the surface.
    - `laid`: True lays a stroke on the surface though its places are given from a curve. A crease 5 mm above a rim is
      `{"on": "rim.L", "laid": True, "width": [0, .001, 0], "points": [[0, 0, .003, 0], [.5, 0, .005, 0],
      [1, 0, .004, 0]]}`.
    - A stroke on the surface that crosses an opening or seam is cut there, and each piece goes with its own side.
      `state` says in which state its places are, by name or by weights such as `{"eye.blink": 0.5}`: a scar over a
      closed opening drawn with `"state": "eye.blink"` forms one line when closed.
    - `width`: one number, or several from start to end; `[0.003, 0]` runs out in a point. A stroke on a curve without a
      width fills from the curve out to its points, as the body of a lash does. One on the surface gets no wider where a
      state stretches the surface.
    - `depth` defaults to zero for a single open sheet. Positive values produce a watertight closed volume on hanging
      and child strokes (finite ends are capped automatically and zero-depth ends pinch cleanly), and offset the sheet
      outward on laid and sliding strokes. A filling stroke thins from the curve to its edge; a pointed child tuft with
      scalar `depth` tapers smoothly to zero at its tip. `rear_share` is the fraction of depth behind the line, zero by
      default.
    - `bevel` (0 to 1, default 0) smoothly crowns thickness across the stroke width from full depth at the center to
      `1 - bevel` at the edges on laid, sliding, ribbon, and child strokes.
    - `normals` takes "skin" (the nearest surface shading normals, or smooth surface normals) or "geometry".
    - A stroke on another starts on the outer edge of a filling stroke or the nearer side of a band. Its width
      says how much edge it takes. `under` moves it back across a fraction of the parent (default zero).
      A stroke's own `lift_m` overrides the layer lift. Children default to 0.00002 m above their parent.
    - `snap_boundary` moves a view-plane endpoint just inside an opening to the nearest rim within one spacing
      or half the maximum width, whichever is larger. Set it to False to reject missed endpoints.
    - `poses`: the same points in another state, for what turns over: `{"shut": [...]}`, or for what moves by itself:
      `{"brow.angry": [...]}`. In every state without points the stroke goes with what it hangs on. One on the surface
      that has poses slides over it as a sheet of its own. It stays in front of what moves under it, for which it may
      stand a little off the surface, and is not cut at an opening.
    - `uv`: `[u0, v0, u1, v1]`, its place in an image, all of it unless given. `u` runs along the stroke and `v` across
      it. On a thick one `v` goes over the front to 0.5 and back behind it to 1.

    `camera` sets the orthographic view plane for `[u, v]` coordinates, occlusion, and mirroring (`None` for front
    `+Z`, or `[yaw, pitch]` degrees, camera-from direction `[x, y, z]` such as `[0, 0, -1]` for back, orthographic
    `orbit_camera(..., height_m=...)`, or an orthographic `picture.camera`). Perspective cameras are rejected; use
    3D `[x, y, z]` points (such as from `picture.points_at`) instead.

    `co_active` lists morph combinations to clear and audit together under sliding (with `poses`) and hanging (with
    `on`) strokes. Each entry is either a sequence of 2 or more morph names at weight 1.0 (e.g. `["a", "b"]` or
    `["a", "b", "c"]`) or a `{morph: weight}` mapping (e.g.
    `{"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0, "brow.angry": 1.0}`). `arcs` lists `[linear, arc]` morph pairs whose
    quadratic path `w * linear + 4*w*(1-w) * arc` is cleared and audited for `w in [0, 1]`. When omitted (`None`),
    `layer_strip` reads `driver.whole["co_active"]` and `driver.whole["arcs"]` if present (populated automatically by
    `face.eye_rig`, `face.brow_rig`, `face.mouth_rig`, and `expression.expression_bind`). No morph names are
    special-cased in `layer_strip`; if a multi-morph driver carries no table and strokes use `on` or `poses`, a
    warning is emitted unless `co_active=[]` is passed explicitly. Unknown morph names in `co_active` or `arcs` are
    reported in `report["warnings"]`.

    Of two strokes on the surface that cross, the later one lies on top. Give a part drawn over another a larger
    `lift_m`.

    `report["landed"]` has how much of each stroke has surface behind it, 0 to 1.
    `report["clearance_m"]` gives the largest extra forward correction per stroke.
    `report["self_folds"]` reports any stroke and state with residual self-crossings or folded triangles.
    `report["driver_overlaps"]` reports stroke-triangle crossings inherited from pre-existing overlapping triangles on
    the driver surface (such as closed lips), separate from real stroke folds.
    `report["stroke_crossings"]` reports any pair of strokes and state or mix with residual inter-stroke crossings.
    `report["co_active_checked"]` is True when any `co_active` or `arcs` entries (from arguments or `driver.whole`)
    were checked.

    Makeup with an edge is a stroke; what fades out is painted with `texture.paint`.

    `mirror` draws both sides across `mirror_center` (defaulting to `0` when the mesh straddles `0` in the view,
    otherwise the mesh's horizontal centre in the view; passing `mirror_center` with `mirror=False` raises
    `ValueError`), working whether authored on the positive or negative side and mapping `.L`/`.R` curve names
    symmetrically. The part has a region for each name up to its first dot, so `lash.1` and `lash.2` are both `lash`,
    and `lash.L`, `lash.R` when mirrored. Its morphs have the names of the driver's, so the same expressions move both.
    `report["expressions"]` has those the driver does not know, for `expression_mix(binds=...)`.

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
    desk = _Desk(
        driver,
        strokes,
        lift_m,
        spacing_m,
        co_active,
        arcs=arcs,
        camera=camera,
        mirror=mirror,
        mirror_center=mirror_center,
    )
    sides = tuple(SIDES) if mirror else ("",)
    drawn, boxes = _draw(desk, sides)
    geometry = packing.to_geometry(_built(desk, drawn, boxes))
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
        "co_active_checked": bool(desk.surface.co_active or desk.surface.co_mixes or desk.surface.arc_pairs),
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

    Seat a rigid `geometry` along the outward `axis` onto `driver` (or onto `driver`'s face `region`), keeping
    `clearance` metres between the part's bottom (or its face region `base`) and the surface. Optional `pins` map
    names to stable point IDs on `geometry` that must land within `tolerance` metres of the surface; `report["pins"]`
    records each pin's final gap.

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
        corner["normal"] = mesh_seam_topology.smooth_vertex_normals(
            positions, geometry.corner["point"], geometry.face["size"]
        )[geometry.corner["point"]]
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
