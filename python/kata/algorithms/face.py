"""Eye, brow and mouth rigs, facial layers and measurements."""

import base64
import math
import zlib
from collections.abc import Collection, Mapping, Sequence
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from kata.core import packing, selection
from kata.core.algorithm import points_by_output, points_from, query, register
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native


def _parts(parts: Mapping[str, Geometry]) -> dict[str, Any]:
    if strange := sorted(name for name, part in parts.items() if not isinstance(part, Geometry)):
        message = f"no parameter {', '.join(strange)}. Any other name is a part of the eye and takes a Geometry"
        raise TypeError(message)
    return {name.removeprefix("part/"): packing.marked_mesh(g) for name, g in parts.items()}


type Line = Sequence[Sequence[float]]


class Lids(TypedDict, total=False):
    """A line for each lid where the two do not meet. A lid left out stays as it is."""

    upper: Line
    lower: Line


# The share of the width of an eye under which a morph is the same.
_SAME = 1e-3
# How often what was sculpted is weighed anew against how the whole face was moved.
_ROUNDS = 12


def _noted(face: Geometry, names: Sequence[str]) -> dict[str, Any]:
    """Some morphs of a face in a few letters, to tell later what was changed by hand."""
    if not names:
        return {"names": []}
    morphs = np.stack([face.point[packing.MORPH + name] for name in names], axis=1)
    rows = np.flatnonzero(np.any(morphs, axis=(1, 2)))
    # One that a larger face is measured in is larger, too.
    step = (float(np.abs(morphs).max(initial=0)) or 1.0) / float(np.iinfo(np.int16).max)
    steps = np.rint(morphs[rows] / step).astype(np.int16)
    raw = np.asarray(face.point["id"], dtype=np.uint64)[rows].tobytes() + steps.tobytes()
    data = base64.b64encode(zlib.compress(raw)).decode()
    return {"count": len(face.point["id"]), "names": list(names), "step": step, "data": data}


def _by_hand(
    face: Geometry, width: float, *, whole_key: str = "eyes", step_name: str = "eye_rig"
) -> tuple[dict[str, NDArray[Any]], str]:
    """How far the morphs of a face rig are from what it wrote where someone changed them, and why none can be told."""
    stored = face.whole.get(whole_key)
    if not stored:
        return {}, ""
    if (note := stored.get("made")) is None:
        return {}, "a build that did not note what it made"
    names = note["names"]
    if not names:
        return {}, ""
    raw = zlib.decompress(base64.b64decode(note["data"]))
    size = len(raw) // (np.dtype(np.uint64).itemsize + 3 * len(names) * np.dtype(np.int16).itemsize)
    ids = np.frombuffer(raw, dtype=np.uint64, count=size)
    steps = np.frombuffer(raw, dtype=np.int16, offset=ids.nbytes).reshape(size, len(names), 3)
    rows, found = selection.match_ids(face.point["id"], ids)
    if not found.all() or note["count"] != len(face.point["id"]):
        return {}, f"{step_name} before the points of the face were changed"
    there = [k for k, name in enumerate(names) if packing.MORPH + name in face.point]
    if not there:
        return {}, ""
    now = np.stack([np.asarray(face.point[packing.MORPH + names[k]], dtype=np.float64) for k in there])
    then = np.zeros_like(now)
    then[:, rows] = steps.transpose(1, 0, 2)[there] * note["step"]
    turn = _turned(then[:, rows], now[:, rows], note["step"])
    delta = now - then @ turn
    peak = np.linalg.norm(delta, axis=2).max(axis=1, initial=0)
    return {names[k]: delta[i] for i, k in enumerate(there) if peak[i] > _SAME * width}, ""


def _turned(then: NDArray[np.float64], now: NDArray[np.float64], least: float) -> NDArray[np.float64]:
    """How a face was turned and made larger, by its morphs, of which some may have been changed by hand as well."""
    before, after = then.reshape(-1, 3), now.reshape(-1, 3)
    weight = np.ones((len(before), 1))
    turn = np.eye(3)
    for _ in range(_ROUNDS):
        # What was sculpted is off by far and counts for little; the rest settles it.
        turn = np.linalg.lstsq(before * weight, after * weight, rcond=None)[0]
        off = np.linalg.norm(after - before @ turn, axis=1, keepdims=True)
        weight = 1 / np.sqrt(np.maximum(off, least))
    return np.asarray(turn)


def _eye_width(face: Geometry) -> float:
    ends = packing.anchor_rows(face, [face.whole["landmarks"][f"eye.L.{end}"] for end in ("inner", "outer")])
    corners = face.point["position"][packing.triangles(face)[[end["face"] for end in ends]]]
    inner, outer = np.einsum("nk,nkc->nc", [end["barycentric"] for end in ends], corners)
    return float(np.linalg.norm(outer - inner))


def _yaw_weights(side: str, radians: float) -> dict[str, float]:
    return {f"eye.yaw_sin.{side}": -math.sin(radians), f"eye.yaw_arc.{side}": 1.0 - math.cos(radians)}


@register(id="eye_rig", fields={"design": native.eye_design}, point_sources=points_from("face"))
def eye_rig(
    face: Geometry,
    skeleton: Skeleton | None = None,
    *,
    design: Mapping[str, Any] | None = None,
    lids: Mapping[str, Line | Lids | None] | None = None,
    joints: Mapping[str, str] | None = None,
    **supports: Geometry,
) -> tuple[dict[str, Geometry | Skeleton | Data], dict[str, Any]]:
    """Make the eyelids of a face blink, smile and follow the gaze, and give it joints for the eyes.

    The face needs an open eye on each side with the landmarks `eye.L.inner`, `eye.L.outer`, `eye.R.inner` and
    `eye.R.outer` on its rim (`mesh.set_landmarks`). Nothing else has to be given. A `skeleton` has `head` where the
    skull sits on the neck; without one, `head` is at the origin.

    `lids` says where the lid edges are in a state, by lines from the inner to the outer corner of the left eye: one
    line where the lids meet with blink clearance, or `{"upper": line, "lower": line}`. A point is `[x, y]` in
    metres in front view, and the tool finds the depth on the eye, or `[x, y, z]`, as `Picture.points_at` reads it. The
    right eye mirrors it, unless the name ends in `.L` or `.R`. Any name does. There are lines already for `eye.blink`,
    `eye.smile`, `eye.wink`, `eye.wide`, `eye.squint`, `eye.angry` and `eye.sad`. One of the same name replaces them and
    `None` leaves them out. `eye.half` is where the lids are halfway through a blink. `rest` is the shape of the open
    eye itself: `{"upper": line, "lower": line}` moves the rim and the skin around it there before anything else.

    `design` sets the size, depth and motion of the eye behind the lids. For a fixed white, `anatomy.iris_side_wrap`
    bends the edges of the iris toward the ball and `anatomy.yaw_track` keeps the flatter part visible in profile
    as the eye turns. Set it to zero for a rigid turn. `kata.spec("eye_rig")["parameters"]["design"]["fields"]`
    lists the defaults and units. The four named looks turn about fixed model axes. `eye_gaze` takes the shortest
    rotation to the target, so the roll at the iris rim can differ. With `gaze_mode="morph"` the fixed white
    and optics bind to the head and directional morphs slide the optics over the socket instead.

    For a blink the report gives `max_bidirectional_gap_m` from closed rim vertices to opposite chords and
    `closure_self_crossings` summed over the quarter steps in `blink_arc_self_crossings`, ending at the linear
    endpoint. These checks precede any reapplied hand edits. `clearance` samples signed lid clearance in metres
    over gaze and blink poses. Negative values put the eye in front of the lid.

    Returns `face`, `skeleton` and `expressions`, the table `eye_gaze` and `expression_mix` take. For a smile, give
    `eye_gaze` a `mix={"eye.smile": 1}`. An expression moves every part that has morphs of its names; in the slot
    `expression` the table is what `kata.export_vrm` writes. A bind with `lid` moves the lids of that eye. The face gets
    the lid edges as the curves `eye.L.upper`, `eye.L.lower` and so on, for `layer_strip` to hang lashes on, and keeps
    the design for `eye_layers`. The report has the `design` with every default and the `lids` of every state and of
    `rest`, in the form they are given in: read a line there, move its points and give it back.

    On a face that has eyes from this step already it makes everything again with what you change: the design keys and
    the lines you do not name stay. A new `rest` takes along an iris placed earlier; give its `iris_box` again to hold
    it. Changes made by hand to a morph of this step, such as a sculpted `eye.smile.L`, stay on top of what is made
    anew, until its line is drawn again; a warning names them. So do targets the face brought along itself.

    See also: `eye_layers` for the iris and white, `layer_strip` for lashes, eyeliner, crease and brow, `eye_gaze`.

    >>> from kata import Geometry
    >>> rim = [(-1, 0), (0, .5), (1, 0), (0, -.5)]
    >>> points = [[x + r*a, r*b, 0] for x in (.03, -.03) for r in (.01, .02) for a, b in rim]
    >>> quads = [[o+i, o+(i+1)%4, o+4+(i+1)%4, o+4+i] for o in (0, 8) for i in range(4)]
    >>> corners = {"eye.L.inner": 0, "eye.L.outer": 2, "eye.R.inner": 6, "eye.R.outer": 4}
    >>> marks = {name: dict(face=f, triangle=0, barycentric=[1, 0, 0]) for name, f in corners.items()}
    >>> g = Geometry.polygons(points, quads, 4).replace(whole={"landmarks": marks})
    >>> values, report = eye_rig(g, lids={"eye.blink": [[.02, 0], [.03, -.002], [.04, 0]]})
    >>> sorted(values), float(values["face"].point["morph/eye.blink.L"][1, 1].round(3))
    (['expressions', 'face', 'skeleton'], -0.007000000216066837)
    """

    known: dict[str, Any]
    mesh, rig, binds, report, known = native.eye_rig(
        packing.marked_mesh(face),
        packing.from_skeleton(skeleton) if skeleton else None,
        _remembered(face) if "eyes" in face.whole else None,
        design,
        lids or {},
        joints or {},
        _parts(supports),
    )
    result = packing.appended_skeleton(skeleton, rig)
    expressions: dict[str, Any] = {
        name: {
            "morphs": [
                {"morph": morph, "weight": weight} | ({"lid": morph[-1]} if morph in known["morphs"] else {})
                for morph, weight in rows
            ],
            "joints": {},
        }
        for name, rows in binds.items()
    }
    # The lids follow in full at this angle, so the expression turns the eyes by it and `eye_gaze` reads it back.
    degrees = report["design"]["turn_deg"]
    arrays: dict[str, Any] = {}
    if report["design"]["gaze_mode"] == "morph":
        arrays["turn_deg"] = np.array([degrees], dtype=np.float64)
        for direction in ("up", "down", "left", "right"):
            entry = expressions.setdefault(f"eye.look_{direction}", {"morphs": [], "joints": {}})
            for side in ("L", "R"):
                name = f"expression.eye.slide_{direction}.{side}"
                bind = {"morph": name, "weight": 1.0}
                entry["morphs"].append(bind)
                expressions[name] = {"morphs": [bind], "joints": {}}
    else:
        eyes = [(joints or {}).get(name, name) for name in ("eye.L", "eye.R")]
        for name, x in (("eye.look_up", -1.0), ("eye.look_down", 1.0)):
            expressions[name]["joints"] = {eye: {"axis": [x, 0.0, 0.0], "degrees": degrees} for eye in eyes}
        for name, y in (("eye.look_left", 1.0), ("eye.look_right", -1.0)):
            entry = expressions.setdefault(name, {"morphs": [], "joints": {}})
            entry["joints"] = {eye: {"axis": [0.0, y, 0.0], "degrees": degrees} for eye in eyes}
            entry["morphs"].extend(
                {"morph": morph, "weight": weight}
                for side in ("L", "R")
                for morph, weight in _yaw_weights(side, math.radians(y * degrees)).items()
                if morph in expressions
            )
    made = packing.marked_geometry(mesh, dict(face.whole) | {"joints": result.names})
    known["made"] = _noted(made, known["morphs"])
    known["told"] = report["lids"]
    changes, lost = _by_hand(face, _eye_width(face))
    # A line given back as the report had it is not a new one.
    given = Data(dict(lids or {})).to_plain()
    before = face.whole.get("eyes", {}).get("told", {})
    drawn = {name for name, line in given.items() if name not in before or line != Data(before[name]).to_plain()}
    dropped = sorted(name for name in changes if name in drawn or name[:-2] in drawn)
    kept = sorted(changes.keys() - dropped)
    told = []
    if lost:
        told.append(f"The eyes of this face are from {lost}, so what was changed by hand in their morphs is made anew.")
    if kept:
        told.append(f"{', '.join(kept)} were changed by hand; the changes stay on top. Draw a line anew to drop them.")
    if dropped:
        told.append(f"The new lines take the place of what was changed by hand in {', '.join(dropped)}.")
    if told:
        report["warnings"] = [*report.get("warnings", ()), *told]
    rows = selection.match_ids(face.point["id"], made.point["id"])[0] if kept else None
    columns = {
        key: made.point[key] + changes[name][rows] for name in kept if (key := packing.MORPH + name) in made.point
    }
    return {
        "face": made.replace(whole={"eyes": known}, point=columns),
        "skeleton": result,
        "expressions": Data(expressions, arrays),
    }, report


def _remembered(face: Geometry, key: str = "eyes") -> dict[str, Any]:
    """What the kernel needs from a previous face rig."""
    return {k: value for k, value in face.whole[key].items() if k not in {"made", "told"}}


@register(id="brow_rig", fields={"design": native.brow_design}, point_sources=points_from("face"))
def brow_rig(
    face: Geometry,
    *,
    design: Mapping[str, Any] | None = None,
    brows: Mapping[str, Line | None] | None = None,
    cheek_lift: bool = True,
) -> tuple[dict[str, Geometry | Data], dict[str, Any]]:
    """Move the brow ridges and cheeks while holding the eye rims still.

    Mark `brow.L.inner`, `brow.L.mid`, `brow.L.outer` and their right counterparts, or name open edge
    regions `brow.L` and `brow.R`. Alternatively give `brows={"rest": line}` from the inner end to the tail
    in metres. Points are [x, y] in front view or [x, y, z]. The left line mirrors across X. Use
    `rest.L` or `rest.R` for one side. Pass the report's `brows` and `design` back to edit them.
    The face remembers supplied curves and preserves sculpted changes to its morphs on rebuild.

    Use `layer_strip` with `on="brow.L"` and `laid=True` for a card that follows the skin. Cheek lifts
    need an outer eye corner and nose wing or tip. `cheek.squint` raises both sides together. For reduced
    controls, `report["controls"]` lists the effective scale and stable IDs of faces reversing at full motion.
    Combine the expressions with other rigs using `expression_mix`.

    >>> from kata import Geometry
    >>> pts = [[x, y, 0] for y in (0, .02) for x in (-.04, -.02, .02, .04)]
    >>> g = Geometry.polygons(pts, [[i,i+1,i+5,i+4] for i in range(3)], 4)
    >>> out, report = brow_rig(g, brows={"rest": [[.02, .02, 0], [.04, .02, 0]]}, cheek_lift=False)
    >>> len(out["expressions"].value), "region/brow.L" in out["face"].edge
    (15, True)
    """
    mesh, names, report, known = native.brow_rig(
        packing.marked_mesh(face),
        _remembered(face, "brows") if "brows" in face.whole else None,
        design,
        brows or {},
        cheek_lift=cheek_lift,
    )
    made = packing.marked_geometry(mesh, face.whole)
    known["made"] = _noted(made, known["morphs"])
    changes, lost = _by_hand(face, report["width_m"], whole_key="brows", step_name="brow_rig")
    kept = sorted(changes.keys() & set(names))
    dropped = sorted(changes.keys() - set(names))
    if lost:
        report.setdefault("warnings", []).append(f"The brows are from {lost}, so hand edits were rebuilt.")
    if kept:
        report.setdefault("warnings", []).append(f"{', '.join(kept)} were changed by hand. The changes stay on top.")
    if dropped:
        report.setdefault("warnings", []).append(f"Removed hand edits to disabled controls {', '.join(dropped)}.")
    rows = selection.match_ids(face.point["id"], made.point["id"])[0] if kept else None
    columns = {packing.MORPH + name: made.point[packing.MORPH + name] + changes[name][rows] for name in kept}
    poses = {name: {"morphs": [{"morph": name, "weight": 1.0}], "joints": {}} for name in names}
    return {"face": made.replace(whole={"brows": known}, point=columns), "expressions": Data(poses)}, report


_MOUTH_BOOL_DESIGN_KEYS = frozenset({"seal_rest"})
_MOUTH_MIN_LINE_POINTS = 2
_MOUTH_COORD_DIMS = (2, 3)
_MOUTH_CORNER_COUNT = 2


def _validate_str_mapping(mapping: Mapping[str, Any] | None, name: str) -> dict[str, str]:
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        message = f"{name} must be a mapping of string names, got {type(mapping).__name__}"
        raise TypeError(message)
    out: dict[str, str] = {}
    for k, v in mapping.items():
        if not isinstance(k, str) or not isinstance(v, str):
            message = f"{name} keys and values must be strings"
            raise TypeError(message)
        out[k] = v
    return out


def _validate_mouth_design(design: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if design is None:
        return None
    if not isinstance(design, Mapping):
        message = f"design must be a mapping of mouth dimensions, got {type(design).__name__}"
        raise TypeError(message)
    clean: dict[str, Any] = {}
    for key, value in design.items():
        if not isinstance(key, str):
            message = f"design keys must be strings, got {type(key).__name__}"
            raise TypeError(message)
        if key in _MOUTH_BOOL_DESIGN_KEYS:
            if not isinstance(value, bool | np.bool_):
                message = f"design[{key!r}] must be a bool, got {type(value).__name__}"
                raise TypeError(message)
            clean[key] = bool(value)
        else:
            if not _is_real_scalar(value):
                message = f"design[{key!r}] must be a finite real number, got {type(value).__name__}"
                raise TypeError(message)
            scalar = float(value)
            if not math.isfinite(scalar):
                message = f"design[{key!r}] must be finite, got {value!r}"
                raise ValueError(message)
            clean[key] = scalar
    return clean


def _validate_lip_point(name: str, pt: Any) -> list[float]:
    if isinstance(pt, str | bytes | bytearray) or not isinstance(pt, Sequence | np.ndarray):
        message = f"lips[{name!r}] points must be [x, y] or [x, y, z] sequences"
        raise TypeError(message)
    if len(pt) not in _MOUTH_COORD_DIMS:
        message = f"lips[{name!r}] points must have 2 or 3 coordinates"
        raise ValueError(message)
    coords: list[float] = []
    for coord in pt:
        if not _is_real_scalar(coord):
            message = f"lips[{name!r}] coordinates must be finite real numbers, got {type(coord).__name__}"
            raise TypeError(message)
        c = float(coord)
        if not math.isfinite(c):
            message = f"lips[{name!r}] coordinates must be finite"
            raise ValueError(message)
        coords.append(c)
    return coords


def _validate_lip_line(name: str, line: Any) -> list[list[float]]:
    if isinstance(line, str | bytes | bytearray) or not isinstance(line, Sequence | np.ndarray):
        message = f"lips[{name!r}] line must be a sequence of [x, y] or [x, y, z] points"
        raise TypeError(message)
    if len(line) < _MOUTH_MIN_LINE_POINTS:
        message = f"lips[{name!r}] line needs at least {_MOUTH_MIN_LINE_POINTS} points"
        raise ValueError(message)
    clean = [_validate_lip_point(name, pt) for pt in line]
    if len({len(pt) for pt in clean}) != 1:
        message = f"lips[{name!r}] points must all have the same coordinate count"
        raise ValueError(message)
    return clean


def _validate_mouth_lips(lips: Mapping[str, Any] | None) -> dict[str, Any]:
    if lips is None:
        return {}
    if not isinstance(lips, Mapping):
        message = f"lips must be a mapping of state names to lip lines, got {type(lips).__name__}"
        raise TypeError(message)
    clean: dict[str, Any] = {}
    for name, spec in lips.items():
        if not isinstance(name, str):
            message = f"lips state names must be strings, got {type(name).__name__}"
            raise TypeError(message)
        if spec is None:
            clean[name] = None
        elif isinstance(spec, Mapping):
            unknown = set(spec) - {"upper", "lower"}
            if unknown:
                message = f"lips[{name!r}] has unknown keys {sorted(unknown)}; expected 'upper' and/or 'lower'"
                raise ValueError(message)
            pair: dict[str, Any] = {}
            for side in ("upper", "lower"):
                if side in spec and spec[side] is not None:
                    pair[side] = _validate_lip_line(f"{name}.{side}", spec[side])
            clean[name] = pair
        else:
            clean[name] = _validate_lip_line(name, spec)
    return clean


def _validate_opening_corners(corners: Any) -> list[str]:
    if (
        isinstance(corners, str | bytes | bytearray)
        or not isinstance(corners, Sequence)
        or len(corners) != _MOUTH_CORNER_COUNT
        or not all(isinstance(c, str) for c in corners)
    ):
        message = "opening['corners'] must be a 2-element sequence of landmark names"
        raise TypeError(message)
    return [corners[0], corners[1]]


def _opening_names(key: str, value: Any) -> str | list[str]:
    if isinstance(value, str):
        return value
    if key in {"upper", "lower"}:
        if isinstance(value, list | tuple) and value and all(isinstance(n, str) for n in value):
            return list(value)
        message = f"opening[{key!r}] needs a region name or a non-empty list of region names"
        raise TypeError(message)
    message = f"opening[{key!r}] must be a region name string, got {type(value).__name__}"
    raise TypeError(message)


def _validate_mouth_opening(opening: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if opening is None:
        return None
    if not isinstance(opening, Mapping):
        message = f"opening must be a mapping, got {type(opening).__name__}"
        raise TypeError(message)
    allowed = {"upper", "lower", "edge_region", "cavity_region", "corners", "mirror"}
    if unknown := set(opening) - allowed:
        message = f"opening has unknown keys {sorted(unknown)}; expected subset of {sorted(allowed)}"
        raise ValueError(message)
    clean: dict[str, Any] = {}
    for key in ("upper", "lower", "edge_region", "cavity_region"):
        if (val := opening.get(key)) is not None:
            clean[key] = _opening_names(key, val)
    if (corners := opening.get("corners")) is not None:
        clean["corners"] = _validate_opening_corners(corners)
    if (mirror := opening.get("mirror")) is not None:
        if not isinstance(mirror, bool | np.bool_):
            message = f"opening['mirror'] must be a bool, got {type(mirror).__name__}"
            raise TypeError(message)
        clean["mirror"] = bool(mirror)
    return clean


def _validate_mouth_tessellation(tessellation: str | Mapping[str, Any] | None) -> str | dict[str, Any] | None:
    if tessellation is None or isinstance(tessellation, str):
        return tessellation
    if not isinstance(tessellation, Mapping):
        message = f"tessellation must be a preset name or mapping, got {type(tessellation).__name__}"
        raise TypeError(message)
    clean: dict[str, Any] = {}
    for key, value in tessellation.items():
        if not isinstance(key, str):
            message = f"tessellation keys must be strings, got {type(key).__name__}"
            raise TypeError(message)
        if key == "preset":
            if value is not None and not isinstance(value, str):
                message = "tessellation['preset'] must be a preset name string"
                raise TypeError(message)
            clean[key] = value
        else:
            if not isinstance(value, int | np.integer) or isinstance(value, bool | np.bool_):
                message = f"tessellation[{key!r}] must be an integer, got {type(value).__name__}"
                raise TypeError(message)
            clean[key] = int(value)
    return clean


def _mouth_width(face: Geometry) -> float:
    mouth = face.whole.get("mouth")
    if isinstance(mouth, Mapping) and isinstance(mouth.get("meta"), Mapping):
        width = mouth["meta"].get("width")
        if _is_real_scalar(width) and float(width) > 0.0:
            return float(width)
    return 0.03


def _mouth_mesh(face: Geometry) -> dict[str, Any]:
    # UV and normal splits must not turn a shared lip seam into two boundaries.
    topology = face.replace(corner={key: None for key in face.corner if key != "point"})
    return packing.marked_mesh(topology)


_ATTACHMENT_AABB_PAD_M = 1e-4
_DERIVED_MOUTH_EXPRESSIONS: dict[str, tuple[str, ...]] = {
    "mouth.open_smile": ("mouth.open", "mouth.smile"),
    "mouth.surprised": ("mouth.oh",),
}


def _drive_attachment(
    part: Geometry,
    rig: Skeleton,
    driver: Mapping[str, Any],
    pivot: Sequence[float],
    strip_morphs: Collection[str],
) -> Geometry:
    arm = part.point["position"] - np.asarray(pivot)
    columns: dict[str, Any] = {
        key: None
        for name in strip_morphs
        if (key := packing.MORPH + name) in part.point and name not in driver["rotations"]
    }
    columns.update({packing.MORPH + name: arm @ rotation - arm for name, rotation in driver["rotations"].items()})
    if "skin_joint" in part.point:
        return part.replace(point=columns)
    columns["skin_joint"] = np.full((len(arm), 1), driver["joint"], np.uint16)
    columns["skin_weight"] = np.ones((len(arm), 1), np.float32)
    return part.replace(point=columns, whole={"joints": rig.names})


def _mesh_positions(part: Geometry) -> NDArray[np.float32]:
    if "position" not in part.point:
        return np.empty((0, 3), dtype=np.float32)
    return np.ascontiguousarray(part.point["position"], dtype=np.float32)


def _mesh_triangles(part: Geometry) -> NDArray[np.uint32]:
    if not len(part.face.get("size", ())):
        return np.empty((0, 3), dtype=np.uint32)
    return np.ascontiguousarray(packing.triangles(part), dtype=np.uint32)


def _active_morph_recipe(
    part: Geometry, rows: Sequence[tuple[str, float]], scale: float
) -> tuple[tuple[str, float], ...]:
    totals: dict[str, float] = {}
    for morph_name, weight in rows:
        if packing.MORPH + morph_name not in part.point:
            continue
        effective = weight * scale
        if effective != 0.0:
            totals[morph_name] = totals.get(morph_name, 0.0) + effective
    return tuple(sorted((name, val) for name, val in totals.items() if val != 0.0))


def _pose_delta(
    part: Geometry, recipe: Sequence[tuple[str, float]], subset: NDArray[np.intp] | None = None
) -> NDArray[np.float32] | None:
    delta: NDArray[np.float32] | None = None
    for morph_name, weight in recipe:
        col = np.asarray(part.point[packing.MORPH + morph_name], dtype=np.float32)
        term = (col[subset] if subset is not None else col) * np.float32(weight)
        delta = term if delta is None else delta + term
    return delta


def _attachment_bounds(
    attachments: Mapping[str, Geometry],
    pose_rows: Sequence[Sequence[tuple[str, float]]],
    max_weight: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
    lo: NDArray[np.float32] | None = None
    hi: NDArray[np.float32] | None = None
    for part in attachments.values():
        pos = _mesh_positions(part)
        if not len(pos):
            continue
        max_abs = np.zeros_like(pos)
        for rows in pose_rows:
            recipe = _active_morph_recipe(part, rows, max_weight)
            delta = _pose_delta(part, recipe)
            if delta is not None:
                np.maximum(max_abs, np.abs(delta), out=max_abs)
        part_lo = (pos - max_abs).min(axis=0)
        part_hi = (pos + max_abs).max(axis=0)
        lo = part_lo if lo is None else np.minimum(lo, part_lo)
        hi = part_hi if hi is None else np.maximum(hi, part_hi)
    return None if lo is None or hi is None else (lo, hi)


def _extract_face_zone(
    face: Geometry,
    pose_rows: Sequence[Sequence[tuple[str, float]]],
    max_weight: float,
    bounds: tuple[NDArray[np.float32], NDArray[np.float32]] | None,
) -> tuple[NDArray[np.intp], NDArray[np.float32], NDArray[np.uint32]]:
    face_pos = _mesh_positions(face)
    face_tris = _mesh_triangles(face)
    if bounds is None or not len(face_pos) or not len(face_tris):
        return (
            np.empty(0, dtype=np.intp),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint32),
        )
    max_abs = np.zeros_like(face_pos)
    for rows in pose_rows:
        recipe = _active_morph_recipe(face, rows, max_weight)
        delta = _pose_delta(face, recipe)
        if delta is not None:
            np.maximum(max_abs, np.abs(delta), out=max_abs)
    att_lo, att_hi = bounds
    pad = np.float32(_ATTACHMENT_AABB_PAD_M)
    v_lo = face_pos - max_abs
    v_hi = face_pos + max_abs
    tri_lo = v_lo[face_tris].min(axis=1)
    tri_hi = v_hi[face_tris].max(axis=1)
    keep = np.all((tri_hi >= att_lo - pad) & (tri_lo <= att_hi + pad), axis=1)
    if not bool(keep.any()):
        return (
            np.empty(0, dtype=np.intp),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint32),
        )
    kept_tris = face_tris[keep]
    zone_verts, inverse = np.unique(kept_tris, return_inverse=True)
    zone_tris = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.uint32)
    zone_pos = np.ascontiguousarray(face_pos[zone_verts], dtype=np.float32)
    return zone_verts.astype(np.intp), zone_pos, zone_tris


def _attachment_clearance_warnings(pair_worst: Mapping[str, tuple[int, str, int, int]]) -> list[str]:
    warnings: list[str] = []
    for pair_key, (rest_count, worst_pose, max_count, hit_poses) in sorted(pair_worst.items()):
        left, right = pair_key.split(":", 1)
        subject = f"{left} self-intersection" if right == "self" else f"{left} vs {right}"
        if rest_count > 0 and worst_pose != "rest":
            detail = f"{rest_count} crossings at rest (worst {worst_pose}: {max_count} across {hit_poses} poses)"
        elif hit_poses > 1:
            detail = f"{max_count} crossings at {worst_pose} (across {hit_poses} poses)"
        else:
            detail = f"{max_count} crossings at {worst_pose}"
        warnings.append(f"attachment clearance: {subject} has {detail}")
    return warnings


def _summarize_attachments_clearance(
    pose_records: Sequence[tuple[str, float, Sequence[tuple[str, tuple[int, int]]]]],
    crossing_counts: Mapping[tuple[int, int], int],
) -> tuple[dict[str, Any], list[str]]:
    poses_report: dict[str, Any] = {}
    poses_checked: list[str] = []
    pair_worst: dict[str, tuple[int, str, int, int]] = {}
    total_crossings = 0
    for label, weight, specs in pose_records:
        poses_checked.append(label)
        pair_counts: dict[str, int] = {}
        pose_total = 0
        for pair_key, canonical in specs:
            count = crossing_counts.get(canonical, 0)
            pair_counts[pair_key] = count
            pose_total += count
            if count > 0:
                rest_c, worst_p, max_c, hit_poses = pair_worst.get(pair_key, (0, label, 0, 0))
                rest_c = count if label == "rest" else rest_c
                if count > max_c:
                    worst_p, max_c = label, count
                pair_worst[pair_key] = (rest_c, worst_p, max_c, hit_poses + 1)
        total_crossings += pose_total
        poses_report[label] = {"weight": weight, "total_crossings": pose_total, "pairs": pair_counts}
    clearance = {
        "total_crossings": total_crossings,
        "rest_crossings": poses_report["rest"]["total_crossings"],
        "poses_checked": poses_checked,
        "poses": poses_report,
    }
    return clearance, _attachment_clearance_warnings(pair_worst)


def _audit_attachments_clearance(
    face: Geometry,
    attachments: Mapping[str, Geometry],
    expressions: Mapping[str, Mapping[str, Any]],
    audit_weights: Sequence[float],
) -> tuple[dict[str, Any], list[str]]:
    roles = sorted(attachments)
    weights = [float(w) for w in audit_weights]
    max_weight = max((abs(w) for w in weights), default=1.0)
    expr_rows: list[tuple[str, tuple[tuple[str, float], ...]]] = [
        (
            name,
            tuple((str(row["morph"]), float(row["weight"])) for row in expressions[name]["morphs"] if row["weight"]),
        )
        for name in sorted(expressions)
    ]
    pose_rows = [rows for _, rows in expr_rows]
    bounds = _attachment_bounds(attachments, pose_rows, max_weight)
    zone_verts, zone_face_pos, zone_face_tris = _extract_face_zone(face, pose_rows, max_weight, bounds)

    base_meshes: dict[str, tuple[Geometry, NDArray[np.float32], NDArray[np.uint32], NDArray[np.intp] | None]] = {
        "face": (face, zone_face_pos, zone_face_tris, zone_verts),
        **{
            role: (attachments[role], _mesh_positions(attachments[role]), _mesh_triangles(attachments[role]), None)
            for role in roles
        },
    }
    meshes: list[tuple[NDArray[np.float32], NDArray[np.uint32]]] = []
    mesh_cache: dict[tuple[str, tuple[tuple[str, float], ...]], int] = {}

    def mesh_index(name: str, rows: Sequence[tuple[str, float]], scale: float) -> int:
        part, base_pos, tris, subset = base_meshes[name]
        recipe = _active_morph_recipe(part, rows, scale) if scale != 0.0 and len(base_pos) else ()
        key = (name, recipe)
        if key not in mesh_cache:
            delta = _pose_delta(part, recipe, subset) if recipe else None
            posed = np.ascontiguousarray(base_pos + delta, dtype=np.float32) if delta is not None else base_pos
            mesh_cache[key] = len(meshes)
            meshes.append((posed, tris))
        return mesh_cache[key]

    pair_defs: list[tuple[str, str, str]] = [
        *[(f"face:{role}", "face", role) for role in roles],
        *[(f"{role_a}:{role_b}", role_a, role_b) for idx, role_a in enumerate(roles) for role_b in roles[idx + 1 :]],
        *[(f"{role}:self", role, role) for role in roles],
    ]
    samples: list[tuple[str, float, tuple[tuple[str, float], ...]]] = [
        ("rest", 0.0, ()),
        *[
            (name if weight == 1.0 else f"{name}@{weight:g}", weight, rows)
            for name, rows in expr_rows
            for weight in weights
        ],
    ]

    unique_pairs: set[tuple[int, int]] = set()
    pose_records: list[tuple[str, float, list[tuple[str, tuple[int, int]]]]] = []
    for label, weight, rows in samples:
        indices = {name: mesh_index(name, rows, weight) for name in ("face", *roles)}
        specs: list[tuple[str, tuple[int, int]]] = []
        for pair_key, left, right in pair_defs:
            a, b = indices[left], indices[right]
            canonical = (a, b) if a <= b else (b, a)
            unique_pairs.add(canonical)
            specs.append((pair_key, canonical))
        pose_records.append((label, weight, specs))

    hits = native.intersecting_pairs(meshes, sorted(unique_pairs), touch=0.0) if unique_pairs else []
    crossing_counts = {(i, j): len(entry["crossing"]) for i, j, entry in hits}
    return _summarize_attachments_clearance(pose_records, crossing_counts)


def _drive_mouth_attachments(
    attachments: Mapping[str, Geometry] | None,
    result: Skeleton,
    drivers: Mapping[str, Any],
    pivot: Sequence[float],
    owned_mouth_morphs: Collection[str],
) -> dict[str, Geometry]:
    driven: dict[str, Geometry] = {}
    for role, part in (attachments or {}).items():
        if role not in drivers:
            message = f"unknown mouth attachment {role!r}, expected one of {sorted(drivers)}"
            raise ValueError(message)
        driven[role] = _drive_attachment(part, result, drivers[role], pivot, owned_mouth_morphs)
    return driven


def _prepare_mouth_source(
    face: Geometry, clean_lips: Mapping[str, Any], keep_existing: object
) -> tuple[Geometry, bool]:
    if not isinstance(keep_existing, bool | np.bool_):
        message = f"keep_existing must be a bool, got {type(keep_existing).__name__}"
        raise TypeError(message)
    keep = bool(keep_existing)
    if keep:
        return face, True
    drop_derived = {
        packing.MORPH + name: None
        for name in _DERIVED_MOUTH_EXPRESSIONS
        if name not in clean_lips and packing.MORPH + name in face.point
    }
    return (face.replace(point=drop_derived) if drop_derived else face), False


def _merge_kept_derived(report: dict[str, Any], made: Geometry, known_lips: Mapping[str, Any], *, keep: bool) -> None:
    if not keep:
        return
    kept_derived = [
        name for name in _DERIVED_MOUTH_EXPRESSIONS if name not in known_lips and packing.MORPH + name in made.point
    ]
    if kept_derived:
        report["kept"] = sorted({*report.get("kept", ()), *kept_derived})


@register(id="mouth_rig", fields={"design": native.mouth_design}, point_sources=points_by_output("attachments"))
def mouth_rig(  # noqa: PLR0913
    face: Geometry,
    skeleton: Skeleton | None = None,
    *,
    design: Mapping[str, Any] | None = None,
    lips: Mapping[str, Line | Lids | None] | None = None,
    opening: Mapping[str, Any] | None = None,
    attachments: Mapping[str, Geometry] | None = None,
    joints: Mapping[str, str] | None = None,
    keep_existing: bool = True,
) -> tuple[dict[str, Geometry | Skeleton | Data], dict[str, Any]]:
    """Seal the resting lip profile, tag mouth curves, and author VRM 1.0 viseme and expression morphs.

    Locates the mouth opening from explicit edge regions (`region/mouth.upper` and `region/mouth.lower`, or
    `region/mouth_rim`), an `opening` selector, or corner landmarks (`mouth.R`/`mouth.L` or
    `mouth.corner.R`/`mouth.corner.L`). Produces a sealed resting lip profile, preserves bilateral X=0 symmetry when
    present, tags `mouth.upper` and `mouth.lower` landmark curves and edge regions, records `whole["mouth"]` parametric
    metadata for `mouth_layers`, ensures a `jaw` joint on `skeleton`, and authors VRM 1.0 visemes (`mouth.aa`,
    `mouth.ih`, `mouth.ou`, `mouth.ee`, `mouth.oh`) plus `mouth.smile`, `mouth.frown`, and `mouth.open`.

    For a rolled-in mouth, use `opening={"cavity_region": "mouth_inside"}` to trace the shared seam.
    Corner landmarks also find a unique adjacent seam. Use a name or list of edge names for each of
    `opening["upper"]` and `opening["lower"]` to specify chains directly. Supply existing oral geometry in
    `attachments` by `mouth_layers` role to return those parts skinned and driven by matching morphs: the
    upper arch stays fixed on the head, while the lower arch and tongue follow the jaw pivot.

    With `keep_existing=True` (default), pre-authored visemes and derived mouth expressions already present on the input
    face are retained unless redrawn in `lips` and listed in `report["kept"]`, and re-running `mouth_rig` on a
    previously rigged face preserves hand-sculpted edits made to generated morphs unless redrawn in `lips`. Pass
    `keep_existing=False` to regenerate all default visemes and derived mouth expressions cleanly from the current face.

    See also: `mouth_layers` for the oral cavity, stylized dental arches, and tongue; `expression_mix`.

    >>> from kata import Geometry
    >>> rim = [(-1, 0), (0, .4), (1, 0), (0, -.4)]
    >>> pts = [[r*a, -.03 + r*b, .06] for r in (.015, .035) for a, b in rim]
    >>> quads = [[i, (i+1)%4, 4+(i+1)%4, 4+i] for i in range(4)]
    >>> marks = {"mouth.R": dict(face=0, triangle=0, barycentric=[1, 0, 0]),
    ...          "mouth.L": dict(face=2, triangle=0, barycentric=[1, 0, 0])}
    >>> g = Geometry.polygons(pts, quads, 4).replace(whole={"landmarks": marks})
    >>> out, report = mouth_rig(g)
    >>> sorted(out), report["measurements"]["rest_lip_crossings"]
    (['expressions', 'face', 'skeleton'], 0)
    """
    clean_design = _validate_mouth_design(design)
    clean_lips = _validate_mouth_lips(lips)
    clean_opening = _validate_mouth_opening(opening)
    clean_joints = _validate_str_mapping(joints, "joints")
    source_face, keep = _prepare_mouth_source(face, clean_lips, keep_existing)

    known: dict[str, Any]
    mesh, rig, binds, report, known = native.mouth_rig(
        _mouth_mesh(source_face),
        packing.from_skeleton(skeleton) if skeleton else None,
        _remembered(face, "mouth") if "mouth" in face.whole else None,
        clean_design,
        clean_lips,
        clean_opening,
        clean_joints,
        keep_existing=keep,
    )
    result = packing.appended_skeleton(skeleton, rig)
    expressions: dict[str, Any] = {
        name: {"morphs": [{"morph": morph, "weight": weight} for morph, weight in rows], "joints": {}}
        for name, rows in binds.items()
    }
    for name, sources in _DERIVED_MOUTH_EXPRESSIONS.items():
        if name not in expressions and name not in known["lips"] and all(source in expressions for source in sources):
            expressions[name] = {
                "morphs": [{"morph": source, "weight": 1.0 / len(sources)} for source in sources],
                "joints": {},
            }
    made = packing.marked_geometry(mesh, dict(face.whole) | {"joints": result.names})
    _merge_kept_derived(report, made, known["lips"], keep=keep)
    known_morphs = sorted(known.get("morphs", ()))
    known["made"] = _noted(made, known_morphs)
    known["told"] = report["lips"]

    changes, lost = _by_hand(face, _mouth_width(face), whole_key="mouth", step_name="mouth_rig") if keep else ({}, "")
    given = Data(dict(clean_lips)).to_plain()
    before = face.whole.get("mouth", {}).get("told", {})
    drawn = {name for name, line in given.items() if name not in before or line != Data(before[name]).to_plain()}
    dropped = sorted(name for name in changes if name in drawn)
    kept = sorted(changes.keys() - dropped)
    told = []
    if lost:
        told.append(f"The mouth of this face is from {lost}, so hand edits in its morphs were rebuilt.")
    if kept:
        told.append(f"{', '.join(kept)} were changed by hand; the changes stay on top. Redraw in lips to replace them.")
    if dropped:
        told.append(f"New lips lines replaced hand edits in {', '.join(dropped)}.")
    if told:
        report["warnings"] = [*report.get("warnings", ()), *told]

    rows = selection.match_ids(face.point["id"], made.point["id"])[0] if kept else None
    columns = {
        key: made.point[key] + changes[name][rows] for name in kept if (key := packing.MORPH + name) in made.point
    }
    drivers = report.pop("attachments")
    audit_weights = report.pop("audit_weights")
    owned_mouth_morphs = set(report.pop("owned_morphs")) | set(_DERIVED_MOUTH_EXPRESSIONS)
    driven = _drive_mouth_attachments(attachments, result, drivers, known["meta"]["jaw_pivot"], owned_mouth_morphs)
    restored_corner = {
        k: v for k, v in face.corner.items() if k != "point" and not (report["sealed"] and k == "normal")
    }
    rigged_face = made.replace(whole={"mouth": known}, point=columns, corner=restored_corner)
    if driven:
        clearance, clearance_warnings = _audit_attachments_clearance(rigged_face, driven, expressions, audit_weights)
        report["attachments_clearance"] = clearance
        if clearance_warnings:
            report["warnings"] = [*report.get("warnings", ()), *clearance_warnings]
    return {
        **driven,
        "face": rigged_face,
        "skeleton": result,
        "expressions": Data(expressions),
    }, report


@register(id="mouth_layers", fields={"design": native.mouth_design}, point_sources=points_from("face"))
def mouth_layers(  # noqa: PLR0913
    face: Geometry,
    skeleton: Skeleton,
    *,
    design: Mapping[str, Any] | None = None,
    roles: Sequence[str] | None = None,
    tessellation: str | Mapping[str, Any] | None = None,
    joints: Mapping[str, str] | None = None,
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """Build all-quad oral cavity, stylized upper/lower dental arches, and tongue anchored to `whole["mouth"]`.

    Generates clean quad-topology meshes with non-overlapping UVs, regions (`mouth.cavity`, `mouth.teeth_upper`,
    `mouth.teeth_lower`, `mouth.tongue`), skinning to `head` and `jaw`, and synchronized viseme morphs. Automatically
    adjusts and audits clearance and layer self-crossings at rest and at each quarter of a morph.
    In `report["clearance"]["poses"]`, intermediate poses use names like `mouth.aa@0.5`.

    >>> from kata import Geometry
    >>> from kata.algorithms.face import mouth_rig
    >>> rim = [(-1, 0), (0, .4), (1, 0), (0, -.4)]
    >>> pts = [[r*a, -.03 + r*b, .06] for r in (.015, .035) for a, b in rim]
    >>> quads = [[i, (i+1)%4, 4+(i+1)%4, 4+i] for i in range(4)]
    >>> marks = {"mouth.R": dict(face=0, triangle=0, barycentric=[1, 0, 0]),
    ...          "mouth.L": dict(face=2, triangle=0, barycentric=[1, 0, 0])}
    >>> g = Geometry.polygons(pts, quads, 4).replace(whole={"landmarks": marks})
    >>> rigged, _ = mouth_rig(g)
    >>> parts, report = mouth_layers(rigged["face"], rigged["skeleton"])
    >>> sorted(parts), report["clearance"]["total_crossings"]
    (['cavity', 'teeth_lower', 'teeth_upper', 'tongue'], 0)
    """
    if "mouth" not in face.whole:
        message = (
            "this face has no mouth rig yet. Give it to mouth_rig and build the layers on the face that comes back"
        )
        raise ValueError(message)
    clean_design = _validate_mouth_design(design)
    clean_joints = _validate_str_mapping(joints, "joints")
    clean_tess = _validate_mouth_tessellation(tessellation)
    clean_roles: list[str] | None = None
    if roles is not None:
        if isinstance(roles, str | bytes | bytearray) or not isinstance(roles, Sequence):
            message = f"roles must be a sequence of role names, got {type(roles).__name__}"
            raise TypeError(message)
        if not all(isinstance(r, str) for r in roles):
            message = "roles entries must be strings"
            raise TypeError(message)
        clean_roles = list(roles)

    sel = {"roles": clean_roles, "tessellation": clean_tess}
    meshes, report = native.mouth_layers(
        _mouth_mesh(face),
        packing.from_skeleton(skeleton),
        _remembered(face, "mouth"),
        clean_design,
        sel,
        clean_joints,
    )
    layers = {name: packing.marked_geometry(mesh, {"joints": skeleton.names}) for name, mesh in meshes.items()}
    return layers, report


@register(id="eye_layers", fields={"design": native.eye_design}, point_sources=points_from("face"))
def eye_layers(  # noqa: PLR0913
    face: Geometry,
    skeleton: Skeleton,
    *,
    design: Mapping[str, Any] | None = None,
    groups: Sequence[str] | None = None,
    roles: Sequence[str] | None = None,
    per_side: bool = False,
    backing: bool = False,
    tessellation: str | Mapping[str, Any] | None = None,
    joints: Mapping[str, str] | None = None,
    **supports: Geometry,
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """Build the eye behind the lids of a face from `eye_rig`: iris, pupil, highlight, cornea, white, inner lid, shadow.

    The face knows its design from `eye_rig`. `design` changes keys of it for these layers alone, such as `glints`; one
    the lids go by too is changed with `eye_rig`. Choose `roles` one by one, or the `groups`
    `optics` (iris, pupil, highlight, cornea) and `socket` (sclera, lid, lid_shadow). One picture of a whole iris goes
    on `iris` alone, in front view with its middle at the middle of the image and its radius 0.48 of it; its pattern
    moves with the view when the material has `"kata_toon": {"parallax": {"depth": 0.1}}`. `tessellation` is `coarse`,
    `standard`, `fine` or counts. Use `per_side=True` for separate `iris.L` and `iris.R` materials. Request the
    `backing` role or set `backing=True` for a recessed lining behind a fixed white. Set `lid_depth=0` to omit
    the inner wall. `layer_strip` draws the lashes, eyeliner, crease and brow.

    >>> from kata.algorithms.face import eye_rig
    >>> from kata import Geometry
    >>> rim = [(-1, 0), (0, .5), (1, 0), (0, -.5)]
    >>> points = [[x + r*a, r*b, 0] for x in (.03, -.03) for r in (.01, .02) for a, b in rim]
    >>> quads = [[o+i, o+(i+1)%4, o+4+(i+1)%4, o+4+i] for o in (0, 8) for i in range(4)]
    >>> corners = {"eye.L.inner": 0, "eye.L.outer": 2, "eye.R.inner": 6, "eye.R.outer": 4}
    >>> marks = {name: dict(face=f, triangle=0, barycentric=[1, 0, 0]) for name, f in corners.items()}
    >>> g = Geometry.polygons(points, quads, 4).replace(whole={"landmarks": marks})
    >>> rig, _ = eye_rig(g)
    >>> layers, _ = eye_layers(rig["face"], rig["skeleton"], roles=["iris"])
    >>> list(layers)
    ['iris']
    """
    if "eyes" not in face.whole:
        message = "this face has no eyes yet. Give it to eye_rig and build the layers on the face that comes back"
        raise ValueError(message)
    selection = {
        "groups": groups,
        "roles": roles,
        "tessellation": tessellation,
        "per_side": per_side,
        "backing": backing,
    }
    meshes, report = native.eye_layers(
        packing.marked_mesh(face),
        packing.from_skeleton(skeleton),
        _remembered(face),
        design,
        selection,
        joints or {},
        _parts(supports),
    )
    layers = {name: packing.marked_geometry(mesh, {"joints": skeleton.names}) for name, mesh in meshes.items()}
    layers.update({role: Geometry(whole={"deliver": False}) for role in report["empty"]})
    return layers, report


@query(id="face_measure")
def face_measure(  # noqa: PLR0913
    parts: Mapping[str, Geometry],
    *,
    rig: Mapping[str, Any],
    expressions: Data | None = None,
    skeleton: Skeleton | None = None,
    samples: Mapping[str, Mapping[str, float]] | None = None,
    strict: bool = False,
    measure_travel: bool = False,
    joints: Mapping[str, str] | None = None,
    pitch_deg: float = 15.0,
) -> dict[str, Any]:
    """Measure an explicit rig, optionally sampling expression closures and iris travel.

    >>> from kata import Geometry
    >>> marks = {"mouth.upper": dict(face=0, triangle=1, barycentric=[0, 0, 1]),
    ...          "mouth.lower": dict(face=0, triangle=0, barycentric=[0, 1, 0])}
    >>> g = Geometry.polygons([[-1,0,0],[0,-1,0],[1,0,0],[0,1,0]], [0,1,2,3], 4).replace(whole={"landmarks": marks})
    >>> rig = {"part":"head.face","features":{"mouth":{"marks":["mouth.upper","mouth.lower"]}},
    ...        "measured":["mouth"], "iterations":1, "closure":0.1}
    >>> face_measure({"head.face":g},rig=rig)["missing_features"]
    []
    """
    options = {"rig": rig, "samples": samples, "strict": strict, "pitch": pitch_deg if measure_travel else None}
    meshes = _parts({path: g for path, g in parts.items() if g.point})
    morphs = {path: mesh["morphs"] for path, mesh in meshes.items()}
    binds = packing.morph_bindings(expressions.value, morphs) if expressions else {}
    mapping = {"bones": joints or {}, "expressions": binds}
    if skeleton is None:
        if measure_travel:
            message = "iris travel requires a skeleton"
            raise ValueError(message)
        for mesh in meshes.values():
            mesh.pop("joints", None)
            mesh.pop("weights", None)
    return native.face_measure(meshes, packing.from_skeleton(skeleton) if skeleton else None, mapping, options)


def _unit(vector: NDArray[Any]) -> NDArray[Any]:
    arr = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(arr))
    if not np.isfinite(arr).all() or not math.isfinite(length) or length <= 0.0:
        message = "gaze needs a finite nonzero forward axis and a finite target distinct from the eye pivot"
        raise ValueError(message)
    return np.asarray(arr / length)


def _angles(vector: NDArray[Any]) -> tuple[float, float]:
    x, y, z = vector
    return float(np.arctan2(x, z)), float(np.arctan2(y, np.hypot(x, z)))


_EYE_PAIR = 2
_SYMMETRY_TOL_DEG = 1e-6
# Where the lids of a face from elsewhere follow in full.
_FOLLOW_DEG = 15.0
_UNILATERAL_FOLLOW_KEYS = frozenset(
    {
        "eye.look_up.L",
        "eye.look_up.R",
        "eye.look_down.L",
        "eye.look_down.R",
    }
)


def _is_real_scalar(value: Any) -> bool:
    return isinstance(value, int | float | np.integer | np.floating) and not isinstance(value, bool | np.bool_)


def _parse_blink(blink: Any) -> tuple[float, float, bool]:
    if _is_real_scalar(blink):
        value = float(blink)
        if not (math.isfinite(value) and 0.0 <= value <= 1.0):
            message = "blink must be in [0, 1]"
            raise ValueError(message)
        return value, value, True
    if (isinstance(blink, Sequence) and not isinstance(blink, (str, bytes)) and len(blink) == _EYE_PAIR) or (
        isinstance(blink, np.ndarray) and blink.ndim == 1 and len(blink) == _EYE_PAIR
    ):
        left, right = blink[0], blink[1]
        if not (_is_real_scalar(left) and _is_real_scalar(right)):
            message = "blink values must be numbers in [0, 1]"
            raise ValueError(message)
        left_f, right_f = float(left), float(right)
        if not (math.isfinite(left_f) and math.isfinite(right_f) and 0.0 <= left_f <= 1.0 and 0.0 <= right_f <= 1.0):
            message = "blink values must be in [0, 1]"
            raise ValueError(message)
        return left_f, right_f, False
    message = "blink must be a float in [0, 1] or a (left, right) pair"
    raise ValueError(message)


def _validate_gaze_params(
    yaw: float,
    pitch: float,
    blink: float | Sequence[float] | NDArray[Any],
    target: Sequence[float] | None,
    pitch_scale_deg: float,
) -> tuple[float, float, bool]:
    if not (_is_real_scalar(yaw) and _is_real_scalar(pitch) and math.isfinite(yaw) and math.isfinite(pitch)):
        message = "yaw and pitch must be finite"
        raise ValueError(message)
    if target is not None and (yaw or pitch):
        message = "choose either target or yaw and pitch"
        raise ValueError(message)
    if not (_is_real_scalar(pitch_scale_deg) and math.isfinite(pitch_scale_deg) and pitch_scale_deg > 0):
        message = "pitch_scale_deg must be finite and positive"
        raise ValueError(message)
    return _parse_blink(blink)


def _set_paired_follow(weights: dict[str, float], available: Mapping[str, Any], key: str, value: float) -> None:
    if key in available:
        weights[key] = value
    else:
        weights[f"{key}.L"] = weights[f"{key}.R"] = value


def _lid_follow_weights(  # noqa: PLR0913
    weights: dict[str, float],
    available: Mapping[str, Any],
    vertical: Mapping[str, float],
    blinks: Mapping[str, float],
    *,
    symmetric_blink: bool,
    pitch_scale_deg: float,
) -> None:
    if symmetric_blink and abs(vertical["L"] - vertical["R"]) <= _SYMMETRY_TOL_DEG:
        angle = 0.5 * (vertical["L"] + vertical["R"])
        follow = (1.0 - blinks["L"]) * abs(angle) / pitch_scale_deg
        if angle > 0:
            _set_paired_follow(weights, available, "eye.look_up", follow)
        else:
            _set_paired_follow(weights, available, "eye.look_down", follow)
        return
    if _UNILATERAL_FOLLOW_KEYS & available.keys():
        for side in ("L", "R"):
            angle = vertical[side]
            follow = (1.0 - blinks[side]) * abs(angle) / pitch_scale_deg
            if angle > 0:
                weights[f"eye.look_up.{side}"] = follow
            else:
                weights[f"eye.look_down.{side}"] = follow
        return
    # Fallback for bilateral-only expression tables that lack per-side lid-follow keys.
    angle = 0.5 * (vertical["L"] + vertical["R"])
    follow = (
        0.5 * ((1.0 - blinks["L"]) * abs(vertical["L"]) + (1.0 - blinks["R"]) * abs(vertical["R"])) / pitch_scale_deg
    )
    if angle > 0:
        weights["eye.look_up"] = follow
    else:
        weights["eye.look_down"] = follow


type Morphs = dict[tuple[str | None, str], float]


def _expand_gaze_morphs(
    active_expressions: Mapping[str, float],
    available: Mapping[str, Any],
    combined: Morphs,
) -> list[dict[str, Any]]:
    for name, weight in active_expressions.items():
        entry = available.get(name)
        if not isinstance(entry, Mapping):
            continue
        for bind in entry.get("morphs", ()):
            key = (bind.get("slot"), str(bind["morph"]))
            combined[key] = combined.get(key, 0.0) + float(weight) * float(bind["weight"])
    return [
        ({} if slot is None else {"slot": slot}) | {"morph": morph, "weight": weight}
        for (slot, morph), weight in combined.items()
        if weight
    ]


_GAZE_OWN = frozenset(
    {
        "eye.blink",
        "eye.blink_arc",
        "eye.yaw_sin",
        "eye.yaw_arc",
        "eye.look_up",
        "eye.look_down",
        "eye.look_left",
        "eye.look_right",
        "expression.eye.slide_up",
        "expression.eye.slide_down",
        "expression.eye.slide_left",
        "expression.eye.slide_right",
    }
)


def _mixed(
    mix: Mapping[str, float],
    available: Mapping[str, Any],
    blinks: Mapping[str, float],
    eyes: Mapping[str, str],
) -> tuple[dict[str, float], Morphs, dict[str, Any]]:
    """What the expressions beside the gaze weigh, their morphs, and the turns of their joints."""
    weights: dict[str, float] = {}
    morphs: Morphs = {}
    turns: dict[str, NDArray[Any]] = {}
    # By morph, so that the lids of an expression mixed from others are known too.
    lids = {
        bind["morph"]: bind["lid"] for entry in available.values() for bind in entry.get("morphs", ()) if "lid" in bind
    }
    for name, weight in mix.items():
        if name not in available:
            message = f"no expression {name!r}; expressions has {sorted(available)}"
            raise ValueError(message)
        if not (_is_real_scalar(weight) and math.isfinite(weight)):
            message = f"mix {name} needs a finite number"
            raise ValueError(message)
        joints = available[name].get("joints", {})
        if name.removesuffix(".L").removesuffix(".R") in _GAZE_OWN or joints.keys() & set(eyes.values()):
            message = f"{name} is what yaw, pitch and blink are for; mix takes the others"
            raise ValueError(message)
        # The lids leave an expression on the way into a blink, as they leave the gaze, and close on one line.
        shares = set()
        for bind in available[name].get("morphs", ()):
            share = 1 - blinks[lids[bind["morph"]]] if bind["morph"] in lids else 1.0
            shares.add(share)
            place = (bind.get("slot"), str(bind["morph"]))
            morphs[place] = morphs.get(place, 0.0) + share * float(weight) * float(bind["weight"])
        if len(shares) > 1 and {f"{name}.L", f"{name}.R"} <= available.keys():
            told = {f"{name}.{side}": 1 - blinks[side] for side in blinks}
        else:
            told = {name: max(shares, default=1.0)}
        for key, share in told.items():
            weights[key] = weights.get(key, 0.0) + share * float(weight)
        for joint, turn in joints.items():
            turns[joint] = turns.get(joint, np.zeros(3)) + _unit(turn["axis"]) * float(turn["degrees"]) * float(weight)
    sums = {joint: (vector, float(np.linalg.norm(vector))) for joint, vector in turns.items()}
    turned = {joint: {"axis": (v / size).tolist(), "degrees": size} for joint, (v, size) in sums.items() if size}
    return weights, morphs, turned


def _gaze_scale(expressions: Data | None, pitch_scale_deg: float | None) -> tuple[float, float | None]:
    available = expressions.value if expressions else {}
    morph_gaze = any(name.startswith("expression.eye.slide_") for name in available)
    if pitch_scale_deg is None:
        looks = available.get("eye.look_up", {}).get("joints", {}).values()
        morph_deg = (
            float(expressions.arrays["turn_deg"].reshape(-1)[0])
            if expressions is not None and "turn_deg" in expressions.arrays
            else _FOLLOW_DEG
        )
        pitch_scale_deg = max((float(turn["degrees"]) for turn in looks), default=morph_deg)
    return pitch_scale_deg, (pitch_scale_deg if morph_gaze else None)


@register(id="eye_gaze")
def eye_gaze(  # noqa: PLR0913
    skeleton: Skeleton,
    expressions: Data | None = None,
    *,
    yaw: float = 0.0,
    pitch: float = 0.0,
    blink: float | Sequence[float] = 0.0,
    mix: Mapping[str, float] | None = None,
    forward_axis: Sequence[float] = (0.0, 0.0, 1.0),
    target: Sequence[float] | None = None,
    joints: Mapping[str, str] | None = None,
    pitch_scale_deg: float | None = None,
) -> Data:
    """Turn the eyes by degrees or aim at a world point, blink, smile, and take the lids along.

    `expressions` is the table from `eye_rig`; without it only the joints turn. Pass the pose to `rig.pose_skeleton` and
    then to `skin.pose_skin` for every part, which moves each morph of the names in it. `blink` is one number or `(left,
    right)`. `mix` puts other expressions of the table on top, by name: `{"eye.smile": 1}`, or `"eye.smile.L"` for one
    eye. What `eye_rig` made of the lids gives way to a blink, whatever its name. The lids follow in full at
    `pitch_scale_deg`, which is what `eye_rig` was given as `turn_deg`. Follow fades smoothly as each lid
    closes. In morph mode the iris travels independently of the lids up to the fitted angle on each axis.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("eye.L",[1,0,0])],[("eye.R",[-1,0,0])]])
    >>> sorted(eye_gaze(s,yaw=10).value["joints"])
    ['eye.L', 'eye.R']
    >>> from kata import Data
    >>> table = Data({"eye.smile": {"morphs": [{"morph": "eye.smile.L", "weight": 1}], "joints": {}}})
    >>> eye_gaze(s, table, mix={"eye.smile": .5}).value["expressions"]["eye.smile"]
    0.5
    """
    available = expressions.value if expressions else {}
    pitch_scale_deg, turn_deg = _gaze_scale(expressions, pitch_scale_deg)
    blink_l, blink_r, symmetric_blink = _validate_gaze_params(yaw, pitch, blink, target, pitch_scale_deg)
    world = native.world_matrices(packing.from_skeleton(skeleton))
    turns = {}
    vertical: dict[str, float] = {}
    blinks = {"L": blink_l, "R": blink_r}
    weights: dict[str, float] = {
        "eye.blink_arc.L": 4.0 * blink_l * (1.0 - blink_l),
        "eye.blink_arc.R": 4.0 * blink_r * (1.0 - blink_r),
    }
    if symmetric_blink and "eye.blink" in available:
        weights["eye.blink"] = blink_l
    else:
        weights.update({f"eye.blink.{side}": value for side, value in blinks.items()})
    eyes = {side: (joints or {}).get(f"eye.{side}", f"eye.{side}") for side in ("L", "R")}
    for side, joint in eyes.items():
        rest = world[skeleton.names.index(joint)]
        forward = _unit(rest[:3, :3] @ np.asarray(forward_axis, float))
        azimuth, elevation = _angles(forward)
        if target is None:
            horizontal, tilt = np.radians([yaw, pitch])
            a, b = azimuth + horizontal, elevation + tilt
            aim = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
            vertical[side] = pitch
        else:
            aim = _unit(np.asarray(target, float) - rest[:3, 3])
            a, b = _angles(aim)
            horizontal = a - azimuth
            vertical[side] = float(np.degrees(b - elevation))
        if turn_deg is not None:
            x = "left" if horizontal > 0 else "right"
            y = "up" if vertical[side] > 0 else "down"
            weights[f"expression.eye.slide_{x}.{side}"] = min(abs(math.degrees(horizontal)) / turn_deg, 1.0)
            weights[f"expression.eye.slide_{y}.{side}"] = min(abs(vertical[side]) / turn_deg, 1.0)
            continue
        weights.update(_yaw_weights(side, horizontal))
        axis = np.cross(forward, aim)
        degrees = float(np.degrees(np.arctan2(np.linalg.norm(axis), np.dot(forward, aim))))
        if degrees:
            if not np.any(axis):
                axis = np.cross(forward, np.eye(3)[np.argmin(abs(forward))])
            turns[joint] = {"axis": _unit(axis).tolist(), "degrees": degrees}
    _lid_follow_weights(
        weights,
        available,
        vertical,
        {side: w * w * (3 - 2 * w) for side, w in blinks.items()},
        symmetric_blink=symmetric_blink and turn_deg is None,
        pitch_scale_deg=pitch_scale_deg,
    )
    mixed, moved, turned = _mixed(mix or {}, available, blinks, eyes)
    turns |= turned
    active_expressions = {k: v for k, v in weights.items() if v and k in available}
    morphs = _expand_gaze_morphs(active_expressions, available, moved)
    for name, weight in mixed.items():
        if weight:
            active_expressions[name] = active_expressions.get(name, 0.0) + weight
    return Data({"name": "gaze", "joints": turns, "expressions": active_expressions, "morphs": morphs})


def _recess(profile: Mapping[str, Any], contour: Mapping[str, Any]) -> dict[str, list[float]]:
    """How far each traced point lies behind the inner corner, in opening widths."""
    if unknown := profile.keys() - {"width_px", "rim_px"}:
        message = f"profile has no {', '.join(sorted(unknown))}. It takes width_px and rim_px"
        raise ValueError(message)
    width, rim = float(profile.get("width_px", 0)), profile.get("rim_px", {})
    if not (math.isfinite(width) and width > 0) or any(
        len(rim.get(side, ())) != len(contour[side]) for side in contour
    ):
        message = "profile needs a positive finite width_px and in rim_px one depth for each point of both lids"
        raise ValueError(message)
    depths = {side: np.asarray(rim[side], dtype=float) for side in contour}
    if any(not np.isfinite(rows).all() for rows in depths.values()):
        message = "rim_px depths must be finite"
        raise ValueError(message)
    if any(depths["upper"][i] != depths["lower"][i] for i in (0, -1)):
        message = "rim depths must agree at both corners"
        raise ValueError(message)
    return {side: ((rows - depths["upper"][0]) / width).tolist() for side, rows in depths.items()}


def _in_head(
    lids: Mapping[str, NDArray[Any]],
    corners: Sequence[Sequence[float]],
    recess: Mapping[str, Sequence[float]] | None,
) -> dict[str, Any]:
    """Traced lids as the `rest` line of `eye_rig`, with their corners where those of the eye are."""
    at = np.asarray(corners, dtype=float)
    count = 3 if recess else 2
    if at.ndim != _EYE_PAIR or len(at) != _EYE_PAIR or at.shape[1] < count or not np.isfinite(at).all():
        message = f"corners needs the inner and the outer corner in metres, each with {count} numbers or more"
        raise ValueError(message)
    ends = lids["upper"][[0, -1]]
    scale = (at[1, 0] - at[0, 0]) / (ends[1, 0] - ends[0, 0])
    size = np.array([scale, -abs(scale)])
    middle, there = ends.mean(axis=0), at[:, :2].mean(axis=0)
    width = abs(scale) * float(np.ptp(np.concatenate(list(lids.values()))[:, 0]))
    lines = {}
    for side, lid in lids.items():
        points = there + (lid - middle) * size
        if recess:
            points = np.c_[points, at[0, 2] - width * np.asarray(recess[side])]
        lines[side] = points.round(6).tolist()
    return {"rest" if at[:, 0].mean() > 0 else "rest.R": lines}


def _box(rect: Sequence[float], center: NDArray[Any], scale: NDArray[Any]) -> dict[str, Any]:
    lo, hi = np.asarray(rect, float).reshape(2, 2)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(hi > lo)):
        message = "expected a finite nonempty pixel box"
        raise ValueError(message)
    return {"center": (((lo + hi) / 2 - center) * scale).tolist(), "size": ((hi - lo) * abs(scale)).tolist()}


def _fit_glints(
    glints: Sequence[Mapping[str, Any]],
    design: Mapping[str, Any],
    origin: NDArray[Any],
    scale: NDArray[Any],
) -> list[dict[str, float]]:
    if not glints:
        return []
    if not {"iris_width", "iris_height"} <= design.keys():
        message = "fitting glints needs an iris size in the trace or prior"
        raise ValueError(message)
    diameter = np.array([design["iris_width"], design["iris_height"]], dtype=float)
    if not (np.isfinite(diameter).all() and np.all(diameter > 0)):
        message = "fitting glints needs positive finite iris_width and iris_height"
        raise ValueError(message)
    lights = []
    for glint in glints:
        x, y = 2 * (glint["center"] - origin) / diameter * np.array([np.sign(scale[0]), 1])
        rx, ry = glint["size"] / diameter
        lights.append({"x": float(x), "y": float(y), "rx": float(rx), "ry": float(ry)})
    return lights


def _optics(
    trace: dict[str, Any], patch: dict[str, Any], frame: dict[str, Any], prior: Mapping[str, Any], scale: NDArray[Any]
) -> None:
    source = "prior"
    for part in ("iris", "pupil"):
        if part in trace:
            source = part
            patch[f"{part}_width"], patch[f"{part}_height"] = trace[part]["size"]
            patch["iris_out"], patch["iris_up"] = trace[part]["center"]
    design = {**prior, **patch}
    if not {"iris_out", "iris_up"} <= design.keys():
        if trace.get("glints"):
            message = "fitting glints needs an iris center in the trace or prior"
            raise ValueError(message)
        if "glints" in trace:
            patch["glints"] = []
        return
    origin = np.array([design["iris_out"], design["iris_up"]], dtype=float)
    if not np.isfinite(origin).all():
        message = "iris center must be finite"
        raise ValueError(message)
    frame.update(center_source=source, iris_center_px=(frame["center_px"] + origin / scale).tolist())
    if "glints" in trace:
        patch["glints"] = _fit_glints(trace["glints"], design, origin, scale)


MIN_LID_POINTS = 3


def _contour(
    upper: Sequence[Sequence[float]], lower: Sequence[Sequence[float]]
) -> tuple[dict[str, Any], dict[str, Any], NDArray[Any], NDArray[Any]]:
    lids = {"upper": np.asarray(upper, float), "lower": np.asarray(lower, float)}
    points = np.concatenate(list(lids.values()))
    if any(len(lid) < MIN_LID_POINTS for lid in lids.values()) or not np.isfinite(points).all():
        message = "trace each lid with both corners and an interior point"
        raise ValueError(message)
    for i, corner in ((0, "inner"), (-1, "outer")):
        if not np.array_equal(lids["upper"][i], lids["lower"][i]):
            message = f"{corner} corner differs at {upper[i]} and {lower[i]}. Both lids must share their corners"
            raise ValueError(message)
    width = float(np.ptp(points[:, 0]))
    sign = np.sign(upper[-1][0] - upper[0][0])
    if not sign or not (math.isfinite(width) and width > 0):
        message = "eye corners need distinct finite horizontal coordinates"
        raise ValueError(message)
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    scale = np.array([sign, -1]) / width
    contour = {}
    parameters = {}
    area = {}
    for name, lid in lids.items():
        local = (lid - center) * scale
        distances = np.linalg.norm(np.diff(local, axis=0), axis=1)
        if not distances.all():
            message = "adjacent points on a lid must be distinct"
            raise ValueError(message)
        contour[name] = local.tolist()
        parameters[name] = (np.r_[0, distances.cumsum()] / distances.sum()).tolist()
        area[name] = np.trapezoid(local[:, 1], local[:, 0])
    if area["upper"] <= area["lower"]:
        message = "trace an open eye with the upper lid above the lower"
        raise ValueError(message)
    return contour, parameters, center, scale


@query(id="eye_fit")
def eye_fit(  # noqa: PLR0913
    upper: Sequence[Sequence[float]],
    lower: Sequence[Sequence[float]],
    *,
    iris: Sequence[float] | None = None,
    pupil: Sequence[float] | None = None,
    glints: Sequence[Sequence[float]] | None = None,
    profile: Mapping[str, Any] | None = None,
    corners: Sequence[Sequence[float]] | None = None,
    prior: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read an eye off a drawing: lids traced in pixels from the inner to the outer corner, and boxes around its parts.

    `trace` has them in opening widths. With `corners`, where the inner and the outer corner of that eye are in the head
    in metres, `lids` has the resting lids for `eye_rig`. With a design as `prior`, `design` is that one with what the
    drawing shows. `profile` gives the depth of the traced points from a side view, `{"width_px", "rim_px"}`: the width
    of the eye at that scale, and the pixels of each point of `{"upper", "lower"}` towards the back.

    >>> fit = eye_fit([[0,0],[5,-2],[10,0]], [[0,0],[5,2],[10,0]], corners=[[.02, .08], [.05, .08]])
    >>> fit["frame"]["side"], fit["lids"]["rest"]["upper"][1]
    ('L', [0.035, 0.086])
    """
    contour, parameters, center, scale = _contour(upper, lower)
    sign = np.sign(scale[0])
    width = 1 / abs(scale[0])
    recess = _recess(profile, contour) if profile else None
    trace: dict[str, Any] = {"contour": contour} | ({"recess": recess} if recess else {})
    for part, box in (("iris", iris), ("pupil", pupil)):
        if box is not None:
            trace[part] = _box(box, center, scale)
    if glints is not None:
        trace["glints"] = [_box(box, center, scale) for box in glints]
    frame = {"side": "L" if sign > 0 else "R", "center_px": center.tolist(), "width_px": width}
    out: dict[str, Any] = {"trace": trace, "t": parameters, "frame": frame}
    if corners is not None:
        out["lids"] = _in_head({"upper": np.asarray(upper, float), "lower": np.asarray(lower, float)}, corners, recess)
    if prior is not None:
        patch: dict[str, Any] = {}
        _optics(trace, patch, frame, prior, scale)
        out.update(design={**prior, **patch}, observed=sorted(patch), inherited=sorted(prior.keys() - patch.keys()))
    return out
