"""A symmetric, editable A-pose body. All construction dimensions use mm and angles use degrees.

Use generate() with no files, or layer sparse recipes. Inspect recipe(character) to
edit a form again. The body stops at the neck. Expression controls belong to the head.
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np

import kata

from ._cage import Cage, Faces, Points, Refine
from ._form import Form, axes, build

__all__ = ["Form", "build", "compose", "field", "frame", "generate", "neck", "recipe"]

_STANDARD = kata.default_standard()["body_surface"]
SKIN = _STANDARD["skin"]
VERSION = _STANDARD["template"]
type Recipe = dict[str, Any]


def compose(*layers: Mapping[str, Any]) -> Recipe:
    """Overlay form dimensions and local cage handles by name, last writer wins."""
    form: dict[str, float] = {}
    handles: dict[str, list[float]] = {}
    level = 1
    for layer in layers:
        if layer.get("template", VERSION) != VERSION:
            msg = f"Expected {VERSION}, refit this preset before composing"
            raise ValueError(msg)
        if unknown := layer.keys() - {"template", "form", "handles", "level"}:
            msg = f"Unknown body keys {sorted(unknown)}. Put dimensions under form and local edits under handles."
            raise ValueError(msg)
        form.update(layer.get("form", {}))
        handles.update(layer.get("handles", {}))
        level = layer.get("level", level)
    if not isinstance(level, int) or level < 0:
        msg = "Use level=0 for the cage or a positive integer for subdivision"
        raise ValueError(msg)
    dimensions = asdict(Form(**form))
    for name, value in dimensions.items():
        if not isinstance(value, (float, int)) or not np.isfinite(value):
            msg = f"Use a finite scalar for {name}"
            raise ValueError(msg)
    if (
        dimensions["breast_root"] == 0
        or dimensions["hip_span"] == 0
        or dimensions["trunk"] == 0
        or dimensions["shoulder_span"] == 0
    ):
        msg = "Section coordinates require nonzero breast_root, hip_span, trunk and shoulder_span"
        raise ValueError(msg)
    return {"template": VERSION, "form": dimensions, "handles": handles, "level": level}


def frame(name: str) -> Points:
    """Rows are unit axes. Limbs use distal, lateral/dorsal, anterior. Torso and feet use XYZ."""
    if name.startswith("leg."):
        along, out = axes("thigh.L")
    elif name.startswith(("arm.", "palm.", "web.", "index.", "middle.", "little.", "ring.", "thumb.")):
        along, out = axes("upper_arm.L")
    else:
        return np.eye(3)
    return np.stack([along, out, [0.0, 0.0, 1.0]])


def _edit(cage: Cage, handles: Mapping[str, Sequence[float]]) -> Points:
    points = np.array(cage.xyz)
    ids = {key: i for i, key in enumerate(cage.names)}
    frames: dict[str, Points] = {}
    for key, vector in handles.items():
        if key not in ids:
            msg = f"Unknown handle {key!r}. Inspect build(Form()).names for available rows and slots."
            raise ValueError(msg)
        if np.shape(vector) != (3,) or not np.isfinite(vector).all():
            msg = f"Expected three finite mm offsets at {key!r}"
            raise ValueError(msg)
        group = key.split(".")[0]
        if group not in frames:
            frames[group] = frame(key)
        points[ids[key]] += vector @ frames[group]
    if not np.allclose(points[cage.center, 0], 0):
        msg = "Midline handles are shared. Keep their lateral offset zero."
        raise ValueError(msg)
    return cage.mirror(points)


def _other(name: str) -> str:
    return name.replace(".L", ".R")


def _rig(cage: Cage, skin: kata.Part) -> kata.Skeleton:
    standard = kata.default_standard()["skeleton"]
    pivot = standard["clavicle_pivot"]
    joints = cage.joints.copy()
    socket, neck_base = joints["upper_arm.L"], joints["neck"]
    x = socket[0] * pivot["lateral_fraction"]
    y = neck_base[1] + pivot["drop_fraction"] * (socket[1] - neck_base[1])
    center = np.array([x, y, socket[2]]) / 1000
    plane = {"origin": center.tolist(), "normal": [1, 0, 0], "rays": [[0, 0, 1], [0, 0, -1]]}
    section = kata.surface_section(kata.Character().with_part(SKIN, skin), SKIN, plane)["radii"]
    if all(section):
        w = pivot["front_weight"]
        center[2] += w * section[0][0] - (1 - w) * section[1][0]
    joints["clavicle.L"] = center * 1000
    joints.update({_other(k): v * [-1, 1, 1] for k, v in joints.items() if ".L" in k})
    parents = {j["name"]: j["parent"] for j in standard["joints"] if j["name"] in joints}
    names = list(parents)
    origins = np.stack([joints[name] for name in names]) / 1000
    indices = np.array([names.index(parent) if parent else -1 for parent in parents.values()])
    translations = origins.copy()
    translations[indices >= 0] -= origins[indices[indices >= 0]]
    bind = np.tile(np.eye(4), (len(names), 1, 1))
    bind[:, :3, 3] = -origins
    return kata.Skeleton(
        names, indices, translations, np.tile([0, 0, 0, 1.0], (len(names), 1)), np.ones_like(origins), bind
    )


def _regions(dense: Points, names: list[str], faces: Faces) -> dict[str, Faces]:
    """Assign all triangles, including the neck below the inference area threshold."""
    groups = kata.default_standard()["regions"]
    support = np.stack(
        [dense[:, [names.index(n) for n in members if n in names]].sum(axis=1) for members in groups.values()], axis=1
    )
    part = support[faces].sum(axis=1).argmax(axis=1)
    return {name: np.flatnonzero(part == i) for i, name in enumerate(groups) if np.any(part == i)}


def _module(name: str, modules: Mapping[str, Any]) -> int:
    group, station, _ = name.split(".")
    matches = [
        (rule.get("from", 0), int(rule["id"]))
        for rule in modules.values()
        if group in rule.get("include", ())
        or (group in rule["rows"] and ("from" not in rule or int(station) >= rule["from"]))
    ]
    return max(matches)[1]


def _attributes(cage: Cage, steps: list[Refine]) -> Recipe:
    # A joining quad belongs to the outgoing section. Opposite modules share the same edge.
    modules = _STANDARD["modules"]
    faces = np.array([_module(cage.names[max(face)], modules) for face in cage.faces], dtype=np.int32)
    values = np.zeros((len(cage.xyz), 8))
    values[list(cage.chart), :4] = list(cage.chart.values())
    values[list(cage.digits), 4:] = list(cage.digits.values())
    values = np.vstack((values, values[cage.paired]))
    values[len(cage.xyz) :, 0] *= -1
    reference = cage.mirror(np.array(cage.xyz))
    for step in steps:
        values = step.apply(values)
        reference = step.apply(reference)
    columns = {
        "body.chart": values[:, :4],
        "body.digit": values[:, 4:],
        "body.rest": reference / 1000,
        "body.module": np.repeat(np.tile(faces, 2), 4 ** len(steps))[:, None],
    }
    specs = kata.default_standard()["attributes"]
    return {name: {"values": array, **specs[name]} for name, array in columns.items()}


def generate(*layers: Mapping[str, Any], level: int | None = None) -> kata.Character:
    """Rebuild an independent body. Pass level=0 to inspect the control cage."""
    params = compose(*layers, {} if level is None else {"level": level})
    cage = build(Form(**params["form"]))
    points = _edit(cage, params["handles"])
    quads = cage.quads
    steps = []
    for _ in range(params["level"]):
        step = Refine(quads)
        points = step.apply(points)
        quads = step.result
        steps.append(step)
    positions = (points / 1000).astype(np.float32)
    triangles = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    skin = kata.Part(
        positions,
        triangles,
        polygon_sizes=np.full(len(quads), 4),
        point_ids=np.arange(len(points)),
        normals=kata.vertex_normals(positions, triangles),
    )
    rig = _rig(cage, skin)
    names = rig.names
    dense = np.zeros((len(cage.xyz) + len(cage.paired), len(names)))
    for i, weights in enumerate(cage.skin):
        for joint, value in weights.items():
            dense[i, names.index(joint)] = value
    dense[len(cage.xyz) :] = dense[cage.paired][
        :, [names.index(n.replace(".R", ".L")) if ".R" in n else names.index(_other(n)) for n in names]
    ]
    for step in steps:
        dense = step.apply(dense)
    joints, values = kata.pack_weights(dense)
    skin = skin.replace(
        joints=joints,
        weights=values,
        regions=_regions(dense, names, triangles),
        attributes=_attributes(cage, steps),
        recipe={"op": "body", "params": params},
    )
    result = kata.Character().with_skeleton(rig, {SKIN: skin}).with_mapping({"bones": {n: n for n in names}})
    return kata.annotate(result, rest=False).value


def recipe(character: kata.Character) -> Recipe:
    """Recover the replayable construction recipe, including defaults, after native save/load."""
    source = character.part(SKIN).recipe
    if not isinstance(source, dict) or source["op"] != "body":
        msg = f"Expected a generated body. Inspect kata.recipe(character, {SKIN!r})['steps'] after edits."
        raise ValueError(msg)
    return compose(source["params"])


def field(character: kata.Character, control: str, *, delta: float = 1.0) -> Points:
    """Return the static response to a form change, in metres on this skin.

    The output can carry a local muscle mask or be inspected as a displacement.
    It contains no joint rotation or pose activation.
    """
    params = recipe(character)
    if control not in params["form"]:
        msg = f"Unknown control {control!r}. Inspect recipe(character)['form']."
        raise ValueError(msg)
    value = params["form"][control] + delta
    changed = generate(params, {"form": {control: value}})
    return changed.part(SKIN).positions.astype(float) - character.part(SKIN).positions


def neck(character: kata.Character) -> tuple[Points, Points]:
    """Return the open seam in metres starting at front, towards +X, and the neck frame to world."""
    skin = character.part(SKIN)
    (loop,) = kata.boundary_loops(skin.positions, skin.indices)
    rim = skin.positions[loop].astype(float)
    center = rim.mean(axis=0)
    rim = np.roll(rim, -int(np.argmax(rim[:, 2])), axis=0)
    if rim[1, 0] < rim[-1, 0]:
        rim = np.roll(rim[::-1], 1, axis=0)
    transform = np.eye(4)
    transform[:3, 3] = center
    return rim, transform
