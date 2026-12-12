import inspect
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import kata


def unchanged(diff: kata.Diff) -> bool:
    return not (diff.created or diff.changed or diff.removed)


def test_agent_built_skinned_part_joins_a_loaded_model(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    assert character.skeleton is not None
    head = character.skeleton.names.index("head")
    ribbon = kata.Part(
        positions=np.array([[0, 1.6, 0], [0.1, 1.6, 0], [0, 1.7, 0.02]], dtype=np.float32),
        indices=[[0, 1, 2]],
        joints=[[head, 0, 0, 0]] * 3,
        weights=[[1, 0, 0, 0]] * 3,
        attributes={"_face_source": [[7.0]] * 3},
        morphs={"flutter": kata.Morph([[0, 0, 0.01]] * 3, normals=[[0, 0, 0]] * 3)},
        regions={"tip": [0]},
        landmarks={"knot": (0, (1 / 3, 1 / 3, 1 / 3))},
    )
    edited = character.with_part("hair.ribbon", ribbon)
    edited.save(tmp_path / "out.glb")
    reloaded, report = kata.load(tmp_path / "out.glb")
    assert (report.defaults, report.losses) == ([], [])
    assert unchanged(kata.diff(edited, reloaded))
    assert kata.diff(character, reloaded).created == [
        "hair.ribbon/attributes._face_source",
        "hair.ribbon/indices",
        "hair.ribbon/joints",
        "hair.ribbon/landmarks.knot",
        "hair.ribbon/morphs.flutter.normals",
        "hair.ribbon/morphs.flutter.positions",
        "hair.ribbon/positions",
        "hair.ribbon/regions.tip",
        "hair.ribbon/source",
        "hair.ribbon/weights",
    ]
    back = reloaded.part("hair.ribbon")
    assert back.positions.tobytes() == ribbon.positions.tobytes()
    assert back.landmarks == ribbon.landmarks
    assert back.source == {"op": "agent", "params": {}}


def test_values_are_read_only_and_edits_return_new_values(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    bangs = character.part("hair.bangs")
    with pytest.raises(ValueError, match="read-only"):
        bangs.positions[0, 0] = 1.0
    lifted = bangs.replace(positions=bangs.positions + np.array([0.0, 0.01, 0.0]), morphs=None)
    edited = character.with_part("hair.bangs", lifted)
    assert kata.diff(character, edited).changed == ["hair.bangs/positions"]
    assert kata.diff(character, edited).removed == ["hair.bangs/morphs.blink.positions"]
    assert unchanged(kata.diff(character, kata.load(sample_glb)[0]))
    assert list(character.part("hair.bangs").morphs) == ["blink"]


def test_skeleton_and_bind_poses_are_editable(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    skeleton = character.skeleton
    assert skeleton is not None
    taller = skeleton.replace(translations=skeleton.translations * 1.1, inverse_binds=skeleton.inverse_binds * 2)
    edited = character.with_skeleton(taller)
    assert kata.diff(character, edited).changed == ["skeleton/inverse_binds", "skeleton/translations"]
    with pytest.raises(ValueError, match="skeleton has 0 joints"):
        character.with_skeleton(None)
    unskinned = character.without_part("hair.bangs").without_part("hair.tail").without_part("body")
    assert unskinned.with_skeleton(None).skeleton is None


def edit_body(**changes: object) -> Callable[[kata.Character], object]:
    return lambda c: c.with_part("body", c.part("body").replace(**changes))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda c: c.part("hair.fringe"), "no part hair.fringe; parts: body, hair.bangs, hair.tail"),
        (lambda c: c.parts("hair..x"), "segment 1 is empty"),
        (edit_body(positions=[[0, 0]]), r"positions needs shape \(N, 3\); got \[1, 2\]"),
        (edit_body(normals=[[0, 0, 1]]), "normals has 1 rows; positions has 4"),
        (edit_body(indices=[[0, 1, -2]]), "indices has -2; uint32 holds 0..=4294967295"),
        (edit_body(joints=[[9, 0, 0, 0]] * 4), "skeleton has 3 joints"),
        (edit_body(colour=[]), "Part has no field colour; fields: positions"),
    ],
)
def test_structural_errors_say_what_is_valid(
    sample_glb: Path, call: Callable[[kata.Character], object], message: str
) -> None:
    character, _ = kata.load(sample_glb)
    with pytest.raises((ValueError, TypeError), match=message):
        call(character)


def test_spec_matches_python_signatures() -> None:
    spec = kata.spec()
    assert spec["convention"]["up"] == "+Y"
    for op in spec["ops"]:
        target = getattr(kata, op["name"], None) or getattr(kata.Character, op["name"])
        if not callable(target):
            assert op["params"] == [], op["name"]
            continue
        parameters = [p for p in inspect.signature(target).parameters.values() if p.name != "self"]
        assert [p.name for p in parameters] == [param["name"] for param in op["params"]], op["name"]
        defaults = [None if p.default is inspect.Parameter.empty else repr(p.default) for p in parameters]
        assert defaults == [param["default"] for param in op["params"]], op["name"]
