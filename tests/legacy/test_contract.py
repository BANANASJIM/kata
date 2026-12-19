import ast
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from tools.dev import stubs

from kata import legacy as kata
from tests.legacy.synthetic import head_design

CATALOG = kata.spec()
OPS = [kata.spec(name) for name in CATALOG["ops"]]
NOD = {"name": "nod", "joints": {"spine": {"axis": [1, 0, 0], "degrees": 30}}}


def target(op: dict[str, Any]) -> Any:  # noqa: ANN401
    return getattr(kata.Character, op["name"]) if op.get("method") else getattr(kata, op["name"])


def test_the_catalog_is_one_line_per_op_and_names_every_exported_function() -> None:
    assert CATALOG["convention"]["up"] == "+Y"
    assert all("\n" not in line for line in CATALOG["ops"].values())
    exported = {name for name in kata.__all__ if not isinstance(getattr(kata, name), type)}
    assert exported - set(CATALOG["ops"]) == set()
    assert {code for op in OPS for code in op["errors"]} <= set(CATALOG["errors"])


@pytest.mark.parametrize("op", OPS, ids=[op["name"] for op in OPS])
def test_python_signatures_are_the_contract(op: dict[str, Any]) -> None:
    function = target(op)
    properties = op["input_schema"]["properties"]
    if not callable(function):
        assert properties == {}
        return
    parameters = [p for p in inspect.signature(function).parameters.values() if p.name != "self"]
    assert [p.name for p in parameters] == list(properties)
    for parameter in parameters:
        schema = properties[parameter.name]
        assert (parameter.default is inspect.Parameter.empty) == ("default" not in schema), parameter.name
        if "default" in schema:
            assert parameter.default == schema["default"], parameter.name
        keyword = parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert keyword == schema.get("keyword_only", False), parameter.name


@pytest.mark.parametrize("op", [op for op in OPS if not op.get("method")], ids=lambda op: op["name"])
def test_docstrings_come_from_the_contract(op: dict[str, Any]) -> None:
    doc = target(op).__doc__
    assert doc.startswith(op["signature"])
    for name, schema in op["input_schema"]["properties"].items():
        assert f"{name} (" in doc
        if "unit" in schema:
            assert schema["unit"] in doc


def test_stubs_are_generated_from_the_contract() -> None:
    assert stubs.current() == stubs.generated(), "run pixi run stubs"


@pytest.mark.parametrize("op", [op for op in OPS if "examples" in op], ids=lambda op: op["name"])
def test_examples_are_python_that_calls_the_op(op: dict[str, Any]) -> None:
    for example in op["examples"]:
        tree = ast.parse(example)
        calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
        called = {call.attr for call in calls if isinstance(call, ast.Attribute)}
        assert op["name"] in called


def test_spec_by_name_is_compact_and_a_typo_says_what_exists() -> None:
    deform = kata.spec("deform")
    assert deform["signature"].endswith("-> Edit")
    assert deform["input_schema"]["properties"]["displacements"]["unit"] == "m"
    with pytest.raises(kata.KataError) as caught:
        kata.spec("deforn")
    assert (caught.value.code, caught.value.target) == ("unknown_name", "deforn")
    assert "deform" in caught.value.expected


def test_an_edit_is_the_character_its_value_and_its_receipt(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    edit = kata.pose(character, NOD)
    assert isinstance(edit, kata.Character)
    assert edit.parts() == character.parts()
    posed, receipt = edit
    assert type(posed) is kata.Character
    assert (edit[0].parts(), edit[1].op, len(edit)) == (posed.parts(), "pose", 2)
    assert kata.diff(edit, posed).changed == []
    assert receipt.diff.changed == kata.diff(character, posed).changed
    assert receipt.defaults == ["mapping: the character's own"]
    assert receipt["diff"]["changed"] == receipt.diff.changed
    assert "skeleton (rotations" in receipt.summary()
    assert str(receipt) == receipt.summary()
    assert receipt == receipt.to_dict() == dict(receipt.items()) == dict(receipt)
    assert list(receipt) == list(receipt.keys())
    assert len(receipt) == len(receipt.to_dict())
    with pytest.raises(KeyError, match="receipt has no moved; keys: op, diff"):
        receipt["moved"]
    assert isinstance(receipt, Mapping)


def test_generated_parts_report_the_defaults_they_took(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    group = {"head": "head", "guides": {"lock": {"points": [[0, 1.7, 0.07], [0.01, 1.56, 0.11]], "width": 0.03}}}
    edit = kata.hair_cards(character, "hair.lock", group)
    assert edit.receipt.op == "hair_cards"
    assert "group.guides.lock.thickness: 0.0" in edit.receipt.defaults
    assert "hair.lock/positions" in edit.receipt.diff.created


def test_errors_are_data(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    with pytest.raises(kata.KataError, match=r"no part hair\.fringe; parts: body") as caught:
        character.part("hair.fringe")
    error = caught.value
    assert isinstance(error, ValueError)
    assert (error.code, error.target, error.expected) == ("unknown_part", "hair.fringe", character.parts())
    assert error.suggestion == "character.parts()"
    with pytest.raises(kata.KataError) as caught:
        character.part("hair")
    assert caught.value.suggestion == "did you mean hair.tail?"
    with pytest.raises(kata.KataError) as caught:
        kata.pose(character, {"name": 3})
    assert (caught.value.code, caught.value.target) == ("invalid_input", "pose.name")


def test_errors_point_to_the_relevant_input_and_inspection_call() -> None:
    with pytest.raises(kata.KataError) as caught:
        kata.Character().with_material("ink", {"pbrMetallicRoughness": {"baseColorFactor": [1, 0, "x", 1]}})
    assert caught.value.target == "material ink.pbrMetallicRoughness.baseColorFactor[2]"
    assert caught.value.suggestion == "kata.spec('with_material')"
    with pytest.raises(kata.KataError) as caught:
        kata.Character().part("hair/blue")
    assert caught.value.suggestion == "did you mean hair_blue?"
    with pytest.raises(kata.KataError) as caught:
        kata.head_surface(kata.Character(), "head.face", design=head_design({"controls": {"nose.tpi": 0.5}}))
    assert caught.value.suggestion == "kata.data('head_surface')"
    with pytest.raises(kata.KataError) as caught:
        kata.surface_loft(kata.Character(), "sheet", {"u": [0, 1]})
    assert caught.value.target == "patch"
    assert caught.value.suggestion == 'kata.spec("surface_loft")'


@pytest.mark.parametrize("op", ["pose", "bake_rest_pose"])
@pytest.mark.gpu
def test_pose_help_identifies_the_only_required_field(op: str, sample_glb: Path) -> None:
    help_text = kata.spec(op)["input_schema"]["properties"]["pose"]["description"]
    assert "Only name is required" in help_text
    character, _ = kata.load(sample_glb)
    apply = getattr(kata, op)
    apply(character, {"name": "rest"})
    with pytest.raises(ValueError, match="missing field `name`"):
        apply(character, {"joints": NOD["joints"]})


def test_data_lists_its_names_and_refuses_an_unknown_one() -> None:
    names = kata.data()
    assert set(names) == {
        "standard",
        "sources",
        "poses",
        "deform_controls",
        "head_surface",
        "head_presets",
        "eye_presets",
        "face_rig",
        "shading",
        "render",
    }
    assert all(isinstance(kata.data(name), dict) for name in names)
    with pytest.raises(kata.KataError) as caught:
        kata.data("pose")
    assert (caught.value.code, caught.value.target) == ("unknown_name", "pose")
