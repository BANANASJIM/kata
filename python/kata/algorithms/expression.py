"""Facial expressions as morphs: make, mix and check them."""

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from graphlib import TopologicalSorter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.arguments import Finite, NonNegativeInt, real
from kata.core.value import Data, Geometry
from kata.geometry.co_active import with_protocol_co_active
from kata.kernels import native

type Profile = Mapping[str, Mapping[str, Any]]
type Mixes = Mapping[str, Mapping[str, Finite]]


@register(id="expression_bind")
def expression_bind(
    geometry: Geometry, *, iterations: NonNegativeInt, controls: Profile
) -> tuple[Geometry, dict[str, Any]]:
    """Create facial expressions, such as a smile or anger, as morphs: from curves, regions and other morphs.

    Bake named controls from basis morphs, landmark curves and moved regions into `morph/expression.<name>`.

    To keep a shape you already have as a morph, use `shape.morph`.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2]).replace(point={"morph/up": [[0,0,1]]*3})
    >>> face, report = expression_bind(g,iterations=1,controls={"lift":{"basis":{"up":0.5}}})
    >>> "morph/expression.lift" in face.point
    True
    """
    deltas, residual = native.expression_bind(packing.surface(geometry), iterations, controls)
    return with_protocol_co_active(geometry.replace(point=deltas)), {"residual_m": residual}


def _check_pose(name: str, pose: Mapping[str, Any]) -> None:
    for idx, bind in enumerate(pose["morphs"]):
        if not isinstance(bind, Mapping):
            message = (
                f"expression {name!r} morphs[{idx}] must be a mapping with keys 'morph' and 'weight', "
                f"got {type(bind).__name__}"
            )
            raise TypeError(message)
        missing = [key for key in ("morph", "weight") if key not in bind]
        if missing:
            message = (
                f"expression {name!r} morphs[{idx}] is missing required key(s) {missing}; "
                "expected {'morph': str, 'weight': float, 'slot'?: str}"
            )
            raise ValueError(message)
        real(bind["weight"], f"expression {name} morph {bind['morph']} weight")
    for joint, turn in pose["joints"].items():
        if not isinstance(turn, Mapping):
            message = (
                f"expression {name!r} joint {joint!r} must be a mapping with keys 'axis' and 'degrees', "
                f"got {type(turn).__name__}"
            )
            raise TypeError(message)
        missing = [key for key in ("axis", "degrees") if key not in turn]
        if missing:
            message = (
                f"expression {name!r} joint {joint!r} is missing required key(s) {missing}; "
                "expected {'axis': [x, y, z], 'degrees': float}"
            )
            raise ValueError(message)
        real(turn["degrees"], f"expression {name} joint {joint} degrees")


def _blend(poses: Profile, weights: Mapping[str, float]) -> dict[str, Any]:
    morphs: dict[tuple[str | None, str], float] = defaultdict(float)
    rotations: dict[str, Any] = defaultdict(lambda: np.zeros(3))
    for name, weight in weights.items():
        pose = poses[name]
        real(weight, f"expression {name} mix weight")
        _check_pose(name, pose)
        for bind in pose["morphs"]:
            morphs[bind.get("slot"), bind["morph"]] += weight * bind["weight"]
        for joint, turn in pose["joints"].items():
            degrees = turn["degrees"] * weight
            if degrees == 0:
                continue
            axis = np.asarray(turn["axis"], dtype=float)
            length = np.linalg.norm(axis)
            if not (np.isfinite(length) and length > 0):
                message = f"expression {name} turns joint {joint} about {turn['axis']}; give a finite nonzero axis"
                raise ValueError(message)
            rotations[joint] += axis / length * degrees
    joints = {}
    for joint, vector in rotations.items():
        degrees = float(np.linalg.norm(vector))
        if degrees:
            joints[joint] = {"axis": (vector / degrees).tolist(), "degrees": degrees}
    binds = [({} if s is None else {"slot": s}) | {"morph": m, "weight": w} for (s, m), w in morphs.items()]
    return {"morphs": binds, "joints": joints}


def _validate_bind_pose(name: str, pose: Any) -> dict[str, Any]:
    if not isinstance(pose, Mapping):
        message = f"expression {name!r} bind must be a mapping with key 'morphs', got {type(pose).__name__}"
        raise TypeError(message)
    if "morphs" not in pose:
        message = (
            f"expression {name!r} bind is missing required key 'morphs'; "
            "expected {'morphs': [{'morph': str, 'weight': float, 'slot'?: str}, ...], 'joints'?: {...}}"
        )
        raise ValueError(message)
    morphs = pose["morphs"]
    if isinstance(morphs, str | bytes | bytearray) or not isinstance(morphs, Sequence):
        message = f"expression {name!r} 'morphs' must be a sequence of morph binds, got {type(morphs).__name__}"
        raise TypeError(message)
    joints = pose.get("joints", {})
    if not isinstance(joints, Mapping):
        message = f"expression {name!r} 'joints' must be a mapping, got {type(joints).__name__}"
        raise TypeError(message)
    normalized = {"morphs": morphs, "joints": joints}
    _check_pose(name, normalized)
    return normalized


_TURN_DEG_TOL = 1e-9


def _data_tables(expressions: Data | Sequence[Data] | None) -> list[Data]:
    if expressions is None:
        return []
    tables = [expressions] if isinstance(expressions, Data) else expressions
    if not isinstance(tables, Sequence) or isinstance(tables, str | bytes):
        message = "expressions must be a Data table or a sequence of Data tables"
        raise TypeError(message)
    result = []
    for index, table in enumerate(tables):
        if not isinstance(table, Data) or not isinstance(table.value, Mapping):
            message = f"expressions[{index}] must be a Data table of named poses"
            raise TypeError(message)
        result.append(table)
    return result


def _merge_turn_deg(tables: Sequence[Data]) -> dict[str, NDArray[np.float64]]:
    turn: float | None = None
    for index, table in enumerate(tables):
        if "turn_deg" not in table.arrays:
            continue
        arr = np.asarray(table.arrays["turn_deg"])
        if arr.dtype.kind not in "fiu" or arr.ndim > 1 or arr.size != 1:
            message = f"expressions[{index}].arrays['turn_deg'] must hold one positive finite number"
            raise ValueError(message)
        value = float(arr.reshape(-1)[0])
        if not (math.isfinite(value) and value > 0.0):
            message = f"expressions[{index}].arrays['turn_deg'] must hold one positive finite number"
            raise ValueError(message)
        if turn is None:
            turn = value
        elif not math.isclose(turn, value, rel_tol=0.0, abs_tol=_TURN_DEG_TOL):
            message = f"conflicting turn_deg values across expression tables ({turn} vs {value})"
            raise ValueError(message)
    return {"turn_deg": np.array([turn], dtype=np.float64)} if turn is not None else {}


def _expand(poses: dict[str, Any], mixes: Mixes, *, compounds: bool | Mixes) -> dict[str, list[str]]:
    if isinstance(compounds, bool):
        defaults = native.protocol()["expressions"]["compounds"] if compounds else {}
        optional = {name: row for name, row in defaults.items() if name not in poses}
    elif isinstance(compounds, Mapping):
        optional = dict(compounds)
    else:
        message = "compounds must be a bool or a mapping of weighted expressions"
        raise TypeError(message)
    recipes = optional | dict(mixes)
    missing = {}
    for name in TopologicalSorter(recipes).static_order():
        if name not in recipes:
            continue
        weights = recipes[name]
        absent = sorted(weights.keys() - poses.keys())
        if absent:
            if name in mixes:
                message = f"unknown expression {', '.join(absent)}"
                raise ValueError(message)
            missing[name] = absent
        else:
            poses[name] = _blend(poses, weights)
    return missing


@register(id="expression_mix")
def expression_mix(
    expressions: Data | Sequence[Data] | None = None,
    *,
    binds: Profile | None = None,
    mixes: Mixes | None = None,
    options: Mapping[str, Mapping[str, Any]] | None = None,
    compounds: bool | Mapping[str, Mapping[str, float]] = False,
) -> tuple[Data, dict[str, Any]]:
    """Combine morphs, visemes and joint turns into a named expression control, such as half a smile with a blink.

    Later tables replace earlier poses of the same name. Apply binds next, then expand mixes in dependency order.
    Binds contain morphs (morph, weight, optional slot) and optional joints (axis, degrees).
    A bind without a `slot` moves every geometry that has the morph. Joint contributions add as rotation vectors.

    `compounds=True` fills in missing protocol poses such as happy. A mapping supplies custom recipes.
    Explicit mixes take precedence. Unavailable ingredients appear in `report["missing_compounds"]`.
    Set VRM options by expression name after mixing. Use `override_blink`, `override_look_at`, `override_mouth`
    (none, blend or block), `is_binary`, `material_colors` or `texture_transforms`. Use an empty morph list
    for a material-only pose. Export the resulting Data in the `expression` slot.

    >>> poses, report = expression_mix(binds={"rest":{"morphs":[]}},mixes={"soft":{"rest":0.5}})
    >>> sorted(poses.value)
    ['rest', 'soft']
    """
    data_tables = _data_tables(expressions)
    tables = [table.value for table in data_tables]
    arrays = _merge_turn_deg(data_tables)
    poses = {name: pose for table in tables for name, pose in table.items()}
    for name, pose in (binds or {}).items():
        poses[name] = _validate_bind_pose(name, pose)
    missing = _expand(poses, mixes or {}, compounds=compounds)
    if options is not None:
        native.validate_expression_options(options)
        for name, settings in options.items():
            if name not in poses:
                message = f"options for unknown expression {name}"
                raise ValueError(message)
            poses[name] = {**poses[name], **settings}
    replaced = [
        dict(bind)
        for table in tables
        for name, old in table.items()
        for bind in old["morphs"]
        if bind not in poses[name]["morphs"]
    ]
    report: dict[str, Any] = {"replaced": replaced}
    if compounds is not False:
        report["missing_compounds"] = missing
    return Data(poses, arrays), report


def _motion(parts: Mapping[str, Geometry], pose: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
    deltas: dict[str, Any] = {}
    for bind in pose["morphs"]:
        column = packing.MORPH + bind["morph"]
        if "slot" in bind:
            slot = bind["slot"]
            if slot not in parts:
                message = f"unknown part slot {slot!r}; parts has {sorted(parts)}"
                raise ValueError(message)
            slots = [slot]
        else:
            slots = [slot for slot, g in parts.items() if column in g.point]
        if not slots:
            raise KeyError(column)
        for slot in slots:
            deltas[slot] = deltas.get(slot, 0) + parts[slot].point[column] * bind["weight"]
    moved = {}
    turns = {}
    for slot, delta in deltas.items():
        peak = float(np.linalg.norm(delta, axis=1).max(initial=0))
        if peak:
            moved[slot] = peak
            g = parts[slot]
            mesh = {"positions": g.point["position"], "indices": packing.triangles(g)}
            if faces := native.reversals(mesh, mesh["positions"] + delta):
                ids = g.face["id"][packing.triangle_faces(g)]
                earliest: dict[int, float] = {}
                for i, weight in faces:
                    face = int(ids[i])
                    earliest[face] = min(weight, earliest.get(face, weight))
                turns[slot] = [[face, weight] for face, weight in earliest.items()]
    return moved, turns


def _available_poses(parts: Mapping[str, Geometry], expressions: Data) -> Profile:
    poses = dict(expressions.value)
    for slot, g in parts.items():
        for key in g.point:
            if key.startswith(packing.MORPH):
                morph = key.removeprefix(packing.MORPH)
                if morph not in expressions.value:
                    poses.setdefault(morph, {"morphs": [], "joints": {}})["morphs"].append(
                        {"slot": slot, "morph": morph, "weight": 1.0}
                    )
    return poses


@query(id="expression_check")
def expression_check(
    parts: Mapping[str, Geometry], expressions: Data, *, standard: Mapping[str, Any], extra: Mixes | None = None
) -> dict[str, Any]:
    """Check whether blendshapes break the face: faces that flip over, and bad combinations.

    Audit morph motion against explicit grouped controls and compounds. Joint motion requires a rig and is excluded.
    Each reversed face appears once by stable ID, with the earliest weight at minimum projected triangle area.

    >>> from kata import Data
    >>> expression_check({},Data({}),standard={"controls":{"eyes":["blink"]}})["missing"]
    ['blink']
    """
    compounds = standard.get("compounds", {})
    controls = {name for group in standard.get("controls", {}).values() for name in group}
    poses = _available_poses(parts, expressions)
    names = controls | compounds.keys() | expressions.value.keys() | {k for row in compounds.values() for k in row}
    samples: dict[str, Mapping[str, float]] = {name: {name: 1.0} for name in names}
    samples.update(extra or {})
    missing = []
    stationary = []
    moved = {}
    turns = {}
    for name, weights in sorted(samples.items()):
        try:
            moved[name], faces = _motion(parts, _blend(poses, weights))
        except KeyError:
            missing.append(name)
            continue
        if faces:
            turns[name] = faces
        if not moved[name] and compounds.get(name) != {}:
            stationary.append(name)
    incomplete = {}
    for name, recipe in compounds.items():
        absent = [k for k in recipe if not moved.get(k) or moved[k].keys() - moved.get(name, {}).keys()]
        if absent:
            incomplete[name] = absent
    return {"missing": missing, "stationary": stationary, "incomplete": incomplete, "moved_m": moved, "reversed": turns}
