"""A misspelt key of a nested argument is refused in the same words by every tool, wherever the argument is read."""

# ruff: noqa: ANN401, SLF001 - any value can be given, and the types of a tool are its own affair
from __future__ import annotations

import re
import typing
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pytest

from kata import Geometry
from kata.algorithms import anatomy, connect, expression, face, garment, mesh, rig, shading, simulate, surface
from kata.core import algorithm
from kata.core.fields import Record, Shape, find_wrong

if TYPE_CHECKING:
    from kata.core.algorithm import Algorithm, Query

TOOLS: dict[str, Algorithm | Query] = {
    **{name: tool for (name, _), tool in algorithm.TABLE.items() if tool.function.__module__.startswith("kata.")},
    **{name: tool for name, tool in algorithm.QUERIES.items() if tool.function.__module__.startswith("kata.")},
}


def inside(shape: Shape | None) -> Any:
    """Something that fits a field, with all that its records require."""
    if shape is None:
        return None
    if shape.records:
        return filled(shape.records[0])
    if shape.named:
        return {"any": inside(shape.named)}
    return [inside(place) for place in shape.places] or [inside(shape.items)]


def filled(record: Record) -> dict[str, Any]:
    return {name: inside(record.fields[name]) for name in sorted(record.required)}


type Around = Callable[[Any], Any]


def records_in(
    shape: Shape | None, place: str, around: Around, above: tuple[Record, ...] = ()
) -> Iterator[tuple[str, Record, Around]]:
    """Each record of a type once: where it is, and how to put one there."""
    if shape is None:
        return
    for record in shape.records:
        if record in above:
            continue
        yield place, record, around
        for name, field in record.fields.items():

            def beside(given: Any, record: Record = record, name: str = name) -> Any:
                return around({**filled(record), name: given})

            yield from records_in(field, f"{place}.{name}", beside, (*above, record))
    yield from records_in(shape.named, f"{place}.any", lambda given: around({"any": given}), above)
    yield from records_in(shape.items, f"{place}[0]", lambda given: around([given]), above)
    for index, inner in enumerate(shape.places):

        def among(given: Any, index: int = index) -> Any:
            return around([given if k == index else inside(other) for k, other in enumerate(shape.places)])

        yield from records_in(inner, f"{place}[{index}]", among, above)


TYPED = [
    pytest.param(tool, parameter, place, record, around, id=f"{name}-{place}")
    for name, tool in TOOLS.items()
    for parameter, shape in tool._shapes.items()
    for place, record, around in records_in(shape, parameter, lambda given: given)
]


@pytest.mark.parametrize(("tool", "parameter", "place", "record", "around"), TYPED)
def test_a_misspelt_key_is_named_with_the_one_that_was_meant(
    tool: Any, parameter: str, place: str, record: Record, around: Around
) -> None:
    right, *others = sorted(record.fields, key=len, reverse=True)
    wrong = f"{right}x"
    tells = rf"parameter '{re.escape(place)}' of '{tool.id}' has no key '{wrong}'; did you mean '{right}'\? It takes .+"
    with pytest.raises(ValueError, match=tells) as told:
        # Where names of the caller's own can stand beside the record, one right key says what is meant.
        tool.check_argument(parameter, around({**dict.fromkeys(others[:1]), **filled(record), wrong: None}))
    assert all(name in str(told.value) for name in record.fields)


@pytest.mark.parametrize(("tool", "parameter", "place", "record", "around"), TYPED)
def test_the_right_keys_pass(tool: Any, parameter: str, place: str, record: Record, around: Around) -> None:
    del place
    given = around({name: inside(field) for name, field in record.fields.items()})
    assert find_wrong(tool._shapes[parameter], given, parameter) is None


def loose_in(hint: Any, tool: Any, place: str, above: tuple[type, ...] = ()) -> Iterator[str]:
    """Where a type takes a mapping without saying which keys, and names no record that it could be."""
    branches = algorithm._flatten_hint(hint)
    records = [branch for branch in branches if typing.is_typeddict(branch)]
    for branch in branches:
        origin, args = typing.get_origin(branch), typing.get_args(branch)
        if branch in records:
            if branch not in above:
                for name, raw in algorithm._typeddict_hints(branch, tool.function.__globals__).items():
                    yield from loose_in(algorithm._field_type(raw), tool, f"{place}.{name}", (*above, branch))
        elif branch is Any or (origin in (Mapping, dict) and args[1] is Any):
            if not records:
                yield place
        elif origin in (Mapping, dict):
            yield from loose_in(args[1], tool, f"{place}.any", above)
        elif origin in (Sequence, list, tuple):
            for index, arg in enumerate(dict.fromkeys(args)):
                yield from loose_in(arg, tool, f"{place}[{index}]", above)


LOOSE = {
    (name, place)
    for name, tool in TOOLS.items()
    for parameter in tool.signature.parameters
    for place in loose_in(tool._type_hints.get(parameter), tool, parameter)
}

SHEET = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]], 4)
BONE = rig.append_chains(chains=[[("a", [0, 0, 0]), ("b", [0.3, 0, 0])]])
ROWS = [[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]]
PANELS = {"front": {"rows": ROWS, "rest": [1, 1]}}


def rims(centers: Sequence[float], height: float, corners: Mapping[str, int]) -> Geometry:
    """A ring of faces round each opening, with landmarks at the corners of given faces."""
    rim = [(-1, 0), (0, 0.4), (1, 0), (0, -0.4)]
    points = [[x + r * a, height + r * b, 0.06] for x in centers for r in (0.01, 0.02) for a, b in rim]
    quads = [
        [o + i, o + (i + 1) % 4, o + 4 + (i + 1) % 4, o + 4 + i]
        for o in range(0, 8 * len(centers), 8)
        for i in range(4)
    ]
    marks = {name: {"face": row, "triangle": 0, "barycentric": [1, 0, 0]} for name, row in corners.items()}
    return Geometry.polygons(points, quads, 4).replace(whole={"landmarks": marks})


def eyes(given: Mapping[str, Any]) -> None:
    corners = {"eye.L.inner": 0, "eye.L.outer": 2, "eye.R.inner": 6, "eye.R.outer": 4}
    made, _ = face.eye_rig(rims((0.03, -0.03), 0, corners))
    face.eye_layers(made["face"], made["skeleton"], roles=["iris"], **given)


def mouth(given: Mapping[str, Any]) -> None:
    made, _ = face.mouth_rig(rims((0,), -0.03, {"mouth.R": 0, "mouth.L": 2}))
    face.mouth_layers(made["face"], made["skeleton"], **given)


def follow(given: Mapping[str, Any]) -> None:
    bound = connect.bind(SHEET, base=SHEET, cover={"supports": ["base"], "reach_m": 1.0})
    connect.follow(SHEET, bound, base=SHEET, cover=given)


# The records that the native side reads: how each tool is given one, and a key it has.
NATIVE: dict[tuple[str, str], tuple[Callable[[Any], Any], str]] = {
    ("anatomy", "hints"): (
        lambda x: anatomy.anatomy({}, standard={"schema": 1, "targets": {}, "scale": "", "overlay": {}}, hints=x),
        "joints",
    ),
    ("anatomy", "standard"): (lambda x: anatomy.anatomy({}, standard=x), "schema"),
    ("bind", "cover.patches.any"): (
        lambda x: connect.bind(SHEET, base=SHEET, cover={"supports": ["base"], "reach_m": 1.0, "patches": {"any": x}}),
        "point_id",
    ),
    ("brow_rig", "design"): (
        lambda x: face.brow_rig(SHEET, brows={"rest": [[0.02, 0.02, 0], [0.04, 0.02, 0]]}, design=x),
        "cheek_lift",
    ),
    ("expression_bind", "controls.any"): (
        lambda x: expression.expression_bind(SHEET, iterations=1, controls={"any": x}),
        "basis",
    ),
    ("expression_mix", "options.any"): (
        lambda x: expression.expression_mix(binds={"any": {"morphs": []}}, options={"any": x}),
        "is_binary",
    ),
    ("eye_layers", "design"): (lambda x: eyes({"design": x}), "iris_depth"),
    ("eye_layers", "tessellation"): (lambda x: eyes({"tessellation": x}), "socket_rows"),
    ("eye_rig", "design"): (
        lambda x: face.eye_rig(rims((0.03, -0.03), 0, {"eye.L.inner": 0, "eye.L.outer": 2}), design=x),
        "iris_depth",
    ),
    ("face_measure", "rig"): (lambda x: face.face_measure({"head": SHEET}, rig=x), "features"),
    ("follow", "cover"): (follow, "patches"),
    ("garment_assemble", "pattern"): (lambda x: garment.garment_assemble(pattern=x), "panels"),
    ("garment_fold", "folds.any"): (
        lambda x: garment.garment_fold(garment.garment_assemble(pattern={"panels": PANELS})[0], folds={"any": x}),
        "panel",
    ),
    ("garment_measure", "contacts[0]"): (
        lambda x: garment.garment_measure(SHEET, contacts=[x], other=SHEET),
        "clearance",
    ),
    ("garment_measure", "pattern"): (lambda x: garment.garment_measure(SHEET, pattern=x), "panels"),
    ("garment_seam_anchors", "pattern"): (
        lambda x: garment.garment_seam_anchors(SHEET, pattern=x, seam="hem", at=[0.5]),
        "panels",
    ),
    ("joint_frames", "joints"): (lambda x: rig.joint_frames(joints={"any": x}), "pivot"),
    ("joint_frames", "targets[0]"): (lambda x: rig.joint_frames(BONE, targets=[x]), "middle"),
    ("joint_frames", "transforms"): (lambda x: rig.joint_frames(BONE, transforms={"a": x}), "rotation"),
    ("material_set", "draw"): (lambda x: shading.material_set(draw=x), "double_sided"),
    ("material_set", "kata_toon"): (lambda x: shading.material_set(kata_toon=x), "shading_toony"),
    ("material_set", "open_pbr"): (lambda x: shading.material_set(open_pbr=x), "base_color"),
    ("mouth_layers", "design"): (lambda x: mouth({"design": x}), "cavity_depth"),
    ("mouth_layers", "tessellation"): (lambda x: mouth({"tessellation": x}), "teeth_rows"),
    ("mouth_rig", "design"): (
        lambda x: face.mouth_rig(rims((0,), -0.03, {"mouth.R": 0, "mouth.L": 2}), design=x),
        "cavity_depth",
    ),
    ("rig_pose", "couplings"): (
        lambda x: rig.rig_pose(BONE, couplings={"any": x}, controls={"any": [0, 0]}),
        "shapes",
    ),
    ("sheets", "grids"): (lambda x: mesh.sheets({"any": x}), "normals"),
    ("soften", "material"): (lambda x: simulate.soften(SHEET, material={"kind": "membrane", **x}), "area_n_m"),
    ("surface_panels", "blend"): (
        lambda x: surface.surface_panels({"front": {"rows": ROWS}}, blend=x, body=SHEET, skeleton=BONE),
        "amount",
    ),
}
# What another tool made, given on as it is.
MADE = {
    ("bind_chains", "chains"),
    ("curve_lift", "views[0].camera"),
    ("expression_check", "standard"),
    ("eye_fit", "prior"),
    ("fit_colliders", "base"),
    ("fit_colliders", "clear"),
    ("helper_joints", "base"),
    ("limb_crossings", "drivers"),
    ("merge_drivers", "branch_drivers"),
    ("merge_drivers", "drivers"),
    ("panel_curves", "assembly"),
    ("pose_skeleton", "drivers"),
    ("reach_turns", "drivers"),
    ("spring_bones", "base"),
    ("spring_bones", "chains"),
    ("spring_bones", "colliders"),
    ("spring_settle", "spring_bones"),
    ("spring_swing", "spring_bones"),
    ("strand_trial", "chains"),
    ("strand_trial", "drivers"),
    ("strand_trial", "spring_bones"),
    ("turns_from", "drivers"),
    ("twist_chain", "base"),
}
# Points, rows of numbers, or values by a name that the caller has.
PLAIN = {
    ("assign_material", "faces"),
    ("bind", "connections[0].morphs"),
    ("curve_gather", "ids"),
    ("curve_helix", "ids"),
    ("garment_align", "pairs[0][0]"),
    ("hold_points", "ids"),
    ("moduli_from_pins", "pins"),
    ("offset", "delta"),
    ("offset", "ids"),
    ("offset", "world"),
    ("rig_pose", "controls"),
    ("set_stiffness", "ids"),
    ("soft_diagnostics", "targets"),
    ("tet_volume", "cell_moduli_pa"),
    ("tet_volume", "cells"),
    ("tet_volume", "fiber"),
    ("tet_volume", "interior_position"),
    ("tet_volume", "interior_rest"),
    ("transform", "matrix"),
}


@pytest.mark.parametrize(
    ("place", "give", "right"),
    [pytest.param(place, *how, id=f"{tool}-{place}") for (tool, place), how in NATIVE.items()],
)
def test_the_native_side_says_it_in_the_same_words(place: str, give: Callable[[Any], Any], right: str) -> None:
    wrong = f"{right}x"
    first = re.escape(re.split(r"[.\[]", place)[0])
    with pytest.raises(ValueError, match=rf"^{first}\S* has no key '{wrong}'; did you mean '{right}'\? It takes .+"):
        give({wrong: 1})


def test_every_record_has_a_type_or_is_listed_here() -> None:
    """A new parameter that takes a mapping says which keys it has, with a TypedDict, or why it cannot."""
    assert sorted(LOOSE) == sorted(NATIVE.keys() | MADE | PLAIN)
