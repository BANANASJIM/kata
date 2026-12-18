"""Standing checks for caller steps: after Kata reruns them, a no-op revise of any step changes nothing, and
reopening the saved character in a fresh process without the code, with or without the cache, gives it back."""

import json
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

ROOT = Path(__file__).resolve().parent.parent


def plate(mm: float, **columns: Any) -> kata.Part:  # noqa: ANN401
    return kata.Part(
        [[0, 0, mm / 1000], [0.1, 0, mm / 1000], [0, 0.1, mm / 1000]], [[0, 1, 2]], point_ids=[1, 2, 3], **columns
    )


def height(part: kata.Part) -> float:
    return round(float(part.positions[0, 2]) * 1000, 4)


def lift(ch: kata.Character, path: str, mm: float) -> kata.Character:
    return kata.deform(ch, displacements={path: [[0, 0, mm / 1000]] * 3}).value


def rows(values: Any) -> Any:  # noqa: ANN401
    return None if values is None else np.round(np.asarray(values, dtype=float), 6).tolist()


def columns(part: kata.Part) -> dict[str, Any]:
    return {
        "positions": rows(part.positions),
        "indices": part.indices.tolist(),
        "point_ids": part.point_ids.tolist(),
        "uvs": rows(part.uvs),
        "joints": None if part.joints is None else part.joints.tolist(),
        "weights": rows(part.weights),
        "morphs": {name: rows(morph.positions) for name, morph in sorted(part.morphs.items())},
    }


def snapshot(ch: kata.Character) -> dict[str, Any]:
    """Each part's columns and what each of its steps handed on, the mapping, and the requests."""
    parts = {}
    for path in sorted(ch.parts()):
        steps = {}
        for step in kata.recipe(ch, path)["steps"]:
            try:
                steps[step["step"]] = rows(kata.stage(ch, path, step["step"], when="after").positions)
            except kata.KataError as error:
                steps[step["step"]] = str(error)
        parts[path] = {"columns": columns(ch.part(path)), "steps": steps}
    requests = sorted((job["path"], job["step"]) for job in kata.recipe(ch)["requests"])
    return {"parts": parts, "mapping": ch.mapping, "requests": requests}


def unchanged_by_noop_revises(ch: kata.Character) -> None:
    expected = snapshot(ch)
    for path in sorted(ch.parts()):
        for step in kata.recipe(ch, path)["steps"]:
            again = kata.revise(ch, path, step["step"]).value
            assert snapshot(again) == expected, f"a no-op revise of {path}:{step['step']} changed the character"


READ = """
import json, sys
from tests.test_agent_step_invariants import snapshot
import kata
print(json.dumps(snapshot(kata.load(sys.argv[1])[0])))
"""


def reopened_the_same(ch: kata.Character, tmp_path: Path) -> None:
    """Saved as GLB and as JSON with and without its cache, then read by a new process that has no code."""
    expected = json.loads(json.dumps(snapshot(ch)))
    ch.save(tmp_path / "c.glb")
    ch.save(tmp_path / "c.json")
    bare = tmp_path / "bare"
    bare.mkdir()
    shutil.copy(tmp_path / "c.json", bare / "c.json")
    for file in [tmp_path / "c.glb", tmp_path / "c.json", bare / "c.json"]:
        assert _read(file) == expected, f"{file.relative_to(tmp_path)} reopened differently"


def _read(file: Path) -> Any:  # noqa: ANN401
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", READ, str(file)], capture_output=True, text=True, check=False, cwd=ROOT
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def checked(ch: kata.Character, tmp_path: Path) -> None:
    unchanged_by_noop_revises(ch)
    reopened_the_same(ch, tmp_path)


def doubled(name: str, read: str = "a", uvs: bool = False) -> None:  # noqa: FBT001, FBT002
    def run(_part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        mm = height(reads[read])
        return plate(2 * mm, uvs=[[mm / 1000, 0.2]] * 3) if uvs else plate(2 * mm)

    kata.register_algorithm(name, 1, run)


def ordered_edits(tag: str) -> kata.Character:
    """B doubles A; B is lifted 3 mm, then A 5 mm, so Kata reruns B under B's later edit."""
    doubled(f"double-{tag}", uvs=True)
    a = kata.freeform(kata.Character(), "a", plate(10)).value
    b = kata.freeform(
        a, "b", plate(20, uvs=[[0.01, 0.2]] * 3), source={"name": f"double-{tag}", "version": 1, "reads": ["a"]}
    )
    return lift(lift(b.value, "b", 3), "a", 5)


def test_a_rerun_under_a_later_ordered_edit(tmp_path: Path) -> None:
    ch = ordered_edits("plain")
    part = ch.part("b")
    assert (height(kata.stage(ch, "b", "freeform#0", when="after")), height(part)) == (30, 33)
    checked(ch, tmp_path)


@pytest.mark.parametrize("freeze", [False, True])
def test_a_column_step_after_the_ordered_edit(freeze: bool, tmp_path: Path) -> None:  # noqa: FBT001
    ch = ordered_edits(f"paint-{freeze}")
    painted = kata.freeform(ch, "b", plate(33, uvs=[[0.5, 0.5]] * 3), step="paint", source={"writes": ["uvs"]}).value
    if freeze:
        painted = kata.revise(painted, "b", "paint", freeze=True).value
    moved = lift(painted, "a", 1)
    part = moved.part("b")
    assert part.uvs is not None
    assert float(part.uvs[0, 0]) == 0.5
    assert height(part) == (33 if freeze else 35)
    checked(moved, tmp_path)


def test_a_step_answered_by_hand_with_an_unrelated_edit(tmp_path: Path) -> None:
    kata.register_algorithm("twice-inv", 1, lambda _p, reads, _v: plate(2 * height(reads["a:freeform#0"])))

    def total(part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        assert part is not None
        return plate(height(part) + height(reads["b"]))

    kata.register_algorithm("sum-inv", 1, total)
    ch = kata.freeform(kata.Character(), "outer", plate(10)).value
    ch = kata.freeform(ch, "other", plate(1)).value
    ch = kata.freeform(ch, "a", plate(10), source={"name": "manual-inv", "version": 1, "reads": ["outer"]}).value
    ch = kata.freeform(
        ch, "b", plate(20), source={"name": "twice-inv", "version": 1, "reads": [{"part": "a", "step": "freeform#0"}]}
    ).value
    ch = kata.freeform(
        ch,
        "a",
        plate(30),
        step="sum",
        source={"name": "sum-inv", "version": 1, "reads": ["b"], "writes": ["positions"]},
    ).value
    ch = lift(ch, "other", 2)
    ch = lift(ch, "outer", 5)
    out = kata.freeform(ch, "a", plate(15)).value
    assert (height(out.part("a")), height(out.part("b")), kata.recipe(out)["requests"]) == (45, 30, [])
    checked(out, tmp_path)


def wave(mm: float, name: str = "wave") -> kata.Part:
    return plate(mm, morphs={name: kata.Morph(np.array([[0, 0, 0.001]] * 3, dtype=np.float32))})


def test_a_rerun_downstream_adds_a_morph(tmp_path: Path) -> None:
    kata.register_algorithm("waves-inv", 1, lambda _p, reads, _v: wave(2 * height(reads["a"])))
    a = kata.freeform(kata.Character(), "a", plate(10)).value
    b = kata.freeform(a, "b", plate(20), source={"name": "waves-inv", "version": 1, "reads": ["a"]}).value
    moved = lift(lift(b, "b", 3), "a", 5)
    assert list(moved.part("b").morphs) == ["wave"]
    assert [bind["part"] for bind in moved.mapping["expressions"]["wave"]] == ["b"]
    checked(moved, tmp_path)


def test_bindings_follow_the_finished_part(tmp_path: Path) -> None:
    calls: list[str] = []

    def shape(part: kata.Part | None, _reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        assert part is not None
        calls.append("shape")
        return wave(height(part))

    kata.register_algorithm("shape-inv", 1, shape)
    ch = kata.freeform(kata.Character(), "a", plate(10)).value
    ch = kata.freeform(
        ch, "a", wave(10), step="shape", source={"name": "shape-inv", "version": 1, "writes": ["morphs"]}
    ).value
    ch = kata.freeform(ch, "a", plate(10), step="last", source={"writes": ["morphs"]}).value
    assert "wave" not in ch.mapping.get("expressions", {})
    out = kata.freeform(ch, "a", plate(12)).value
    assert calls
    assert "wave" not in out.mapping.get("expressions", {})
    checked(out, tmp_path)
