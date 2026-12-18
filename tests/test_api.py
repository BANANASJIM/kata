import csv
import io
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import kata
from tests.helpers import unchanged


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
        "hair.ribbon/recipe",
        "hair.ribbon/regions.tip",
        "hair.ribbon/weights",
    ]
    back = reloaded.part("hair.ribbon")
    assert back.positions.tobytes() == ribbon.positions.tobytes()
    assert back.landmarks == ribbon.landmarks
    assert back.recipe == [{"op": "agent", "params": {}}]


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


def test_nonfinite_normals_do_not_prevent_editing_other_fields() -> None:
    normals = np.full((3, 3), np.nan, dtype=np.float32)
    part = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], normals=normals)
    updated = part.replace(uvs=[[0, 0], [1, 0], [0, 1]])
    kept = kata.Character().with_part("sheet", updated).part("sheet")
    np.testing.assert_array_equal(kept.normals, normals)
    np.testing.assert_array_equal(kept.uvs, [[0, 0], [1, 0], [0, 1]])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_vertex_names_the_coordinate(value: float) -> None:
    positions = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    part = kata.Part(positions, [[0, 1, 2]])
    bad = part.positions.copy()
    bad[1, 2] = value
    with pytest.raises(ValueError, match=r"positions\[1\]\[2\].*finite"):
        part.replace(positions=bad)
    with pytest.raises(ValueError, match=r"morphs.bend.positions\[1\]\[2\].*finite"):
        kata.Part(positions, part.indices, morphs={"bend": kata.Morph(bad)})


def test_cli_refuses_two_stdins_and_formatted_pipes(sample_glb: Path, tmp_path: Path, binary: Path) -> None:
    def run(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run([binary, *args], input=b"", capture_output=True, check=False, cwd=tmp_path)  # noqa: S603

    done = run("model", "diff", "-", "-")
    assert (done.returncode, json.loads(done.stderr)["code"]) == (2, "usage")
    assert b"stdin holds only one" in done.stderr
    done = run("model", "convert", str(sample_glb), "-", "--format=csv")
    assert (done.returncode, done.stdout) == (2, b"")


@pytest.mark.parametrize(("name", "separator"), [("csv", ","), ("tsv", "\t")])
def test_cli_prints_a_list_as_a_table(
    sample_glb: Path, cli: Callable[..., subprocess.CompletedProcess[str]], name: str, separator: str
) -> None:
    records = json.loads(cli("parts", "list", sample_glb).stdout)
    done = cli("parts", "list", sample_glb, f"--format={name}")
    assert done.returncode == 0, done.stderr
    header, *rows = [line.split(separator) for line in done.stdout.splitlines()]
    assert header == ["path", "vertices", "faces", "skinned", "morphs"] == list(records[0])
    assert rows[0] == ["body", "4", "2", "true", "1"]
    assert [row[0] for row in rows] == [record["path"] for record in records]


@pytest.mark.parametrize(("name", "separator"), [("csv", ","), ("tsv", "\t")])
def test_cli_table_keeps_joint_names_and_arrays_in_one_field(
    sample_glb: Path, cli: Callable[..., subprocess.CompletedProcess[str]], name: str, separator: str
) -> None:
    character, _ = kata.load(sample_glb)
    skeleton = character.skeleton
    assert skeleton is not None
    joint = 'spine, "upper"\tleft\nend'
    character.with_skeleton(skeleton.replace(names=["hips", joint, "head"])).save(sample_glb)
    records = json.loads(cli("skeleton", "get", sample_glb).stdout)
    table = cli("skeleton", "get", sample_glb, f"--format={name}")
    rows = list(csv.DictReader(io.StringIO(table.stdout), delimiter=separator))
    assert rows[1]["name"] == rows[2]["parent"] == joint
    for row, record in zip(rows, records, strict=True):
        assert row.keys() == record.keys()
        for key in ("translation", "rotation", "scale", "inverse_bind"):
            assert json.loads(row[key]) == record[key]
