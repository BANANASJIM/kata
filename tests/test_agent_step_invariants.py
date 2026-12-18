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
    if values is None:
        return None
    array = np.asarray(values)
    return (np.round(array.astype(float), 6) if np.issubdtype(array.dtype, np.floating) else array).tolist()


def columns(part: kata.Part) -> dict[str, Any]:
    named = ("positions", "normals", "uvs", "joints", "weights", "indices", "face_ids", "point_ids")
    found = {name: rows(getattr(part, name)) for name in named}
    found["morphs"] = {name: rows(morph.positions) for name, morph in sorted(part.morphs.items())}
    return found


def snapshot(ch: kata.Character) -> dict[str, Any]:
    """Each part's columns, what each of its steps found and handed on, the mapping, and the requests with
    what changed for them."""
    parts = {}
    for path in sorted(ch.parts()):
        steps: dict[str, Any] = {}
        for i, step in enumerate(kata.recipe(ch, path)["steps"]):
            for when in ["before", "after"] if i else ["after"]:
                try:
                    steps[f"{step['step']} {when}"] = columns(kata.stage(ch, path, step["step"], when=when))
                except kata.KataError as error:
                    steps[f"{step['step']} {when}"] = str(error)
        parts[path] = {"columns": columns(ch.part(path)), "steps": steps}
    requests = sorted(
        [job["path"], job["step"], json.dumps(job.get("changed"), sort_keys=True)]
        for job in kata.recipe(ch)["requests"]
    )
    found: dict[str, Any] = json.loads(json.dumps({"parts": parts, "mapping": ch.mapping, "requests": requests}))
    return found


def noop_revises(ch: kata.Character) -> list[str]:
    """The steps whose no-op revise changed the character."""
    expected = snapshot(ch)
    return [
        f"{path}:{step['step']}"
        for path in sorted(ch.parts())
        for step in kata.recipe(ch, path)["steps"]
        if snapshot(kata.revise(ch, path, step["step"]).value) != expected
    ]


READ = """
import json, sys
from tests.test_agent_step_invariants import noop_revises, snapshot
import kata
ch = kata.load(sys.argv[1])[0]
print(json.dumps({"snapshot": snapshot(ch), "revised": noop_revises(ch)}))
"""


def reopened_the_same(ch: kata.Character, tmp_path: Path, *, recipe: bool = True) -> None:
    """Saved as GLB and as JSON with and without its cache, then read by a new process that has no code, where a
    no-op revise of each step changes nothing either."""
    expected = snapshot(ch)
    ch.save(tmp_path / "c.glb")
    files = [tmp_path / "c.glb"]
    if recipe:
        ch.save(tmp_path / "c.json")
        bare = tmp_path / "bare"
        bare.mkdir()
        shutil.copy(tmp_path / "c.json", bare / "c.json")
        files += [tmp_path / "c.json", bare / "c.json"]
    for file in files:
        done = subprocess.run(  # noqa: S603
            [sys.executable, "-c", READ, str(file)], capture_output=True, text=True, check=False, cwd=ROOT
        )
        assert done.returncode == 0, done.stderr
        read = json.loads(done.stdout)
        name = file.relative_to(tmp_path)
        assert read["snapshot"] == expected, f"{name} reopened differently"
        assert read["revised"] == [], f"after reopening {name}, a no-op revise changed {read['revised']}"


def checked(ch: kata.Character, tmp_path: Path, *, recipe: bool = True) -> None:
    """`recipe=False` reopens only from GLB: a layer binding cannot be saved as a recipe file yet (it rebuilds
    without valid driver anchors, also on main)."""
    assert noop_revises(ch) == []
    reopened_the_same(ch, tmp_path, recipe=recipe)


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


UNSUPPORTED = (
    "automatic rerun with connections or timed edits is not supported yet; hand the result in with freeform(..., step=)"
)


def waits(ch: kata.Character) -> list[tuple[str, str, str]]:
    return [(job["path"], job["step"], job.get("why", "")) for job in kata.recipe(ch)["requests"]]


def first_of(part: str) -> dict[str, str]:
    return {"part": part, "step": "freeform#0"}


@pytest.mark.parametrize("via", ["hand", "deform"])
def test_a_reader_in_two_segments_runs_them_in_order(via: str, tmp_path: Path) -> None:
    tag = f"segments-{via}-"
    calls: list[tuple[Any, ...]] = []

    def reader(name: str, made: Any) -> None:  # noqa: ANN401
        def run(part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
            inputs = [height(next(iter(reads.values())))]
            if part is not None:
                inputs.insert(0, height(part))
            calls.append((name, *inputs))
            return plate(made(*inputs))

        kata.register_algorithm(tag + name, 1, run)

    ch = kata.freeform(kata.Character(), "outer", plate(10)).value
    ch = kata.freeform(ch, "a", plate(10), source={"name": tag + "copy", "version": 1, "reads": ["outer"]}).value
    ch = kata.freeform(ch, "b", plate(20), source={"name": tag + "twice", "version": 1, "reads": ["a"]}).value
    ch = kata.freeform(ch, "c", plate(30), source={"name": tag + "plus", "version": 1, "reads": [first_of("b")]}).value
    source = {"name": tag + "sum", "version": 1, "reads": ["c"], "writes": ["positions"]}
    ch = kata.freeform(ch, "b", plate(50), step="sum", source=source).value
    if via == "hand":
        ch = kata.freeform(ch, "outer", plate(15)).value
    else:
        reader("copy", lambda mm: mm)
    reader("twice", lambda mm: 2 * mm)
    reader("plus", lambda mm: mm + 10)
    reader("sum", lambda mine, mm: mine + mm)
    out = kata.freeform(ch, "a", plate(15)).value if via == "hand" else lift(ch, "outer", 5)
    expected = [("twice", 15), ("plus", 30), ("sum", 30, 40)]
    assert calls == ([] if via == "hand" else [("copy", 15)]) + expected
    assert [height(out.part(p)) for p in "abc"] == [15, 70, 40]
    assert kata.recipe(out)["requests"] == []
    checked(out, tmp_path)


@pytest.mark.parametrize("case", ["fails", "unchanged"])
def test_a_whole_part_reader_sees_only_the_finished_part(case: str, tmp_path: Path) -> None:
    tag = f"whole-{case}-"
    ch = kata.freeform(kata.Character(), "outer", plate(10)).value
    ch = kata.freeform(ch, "a", plate(10), source={"name": tag + "copy", "version": 1, "reads": ["outer"]}).value
    ch = kata.freeform(ch, "b", plate(20), source={"name": tag + "twice", "version": 1, "reads": [first_of("a")]}).value
    source = {"name": tag + "sum", "version": 1, "reads": ["b"], "writes": ["positions"]}
    ch = kata.freeform(ch, "a", plate(30), step="sum", source=source).value
    ch = kata.freeform(ch, "d", plate(31), source={"name": tag + "watch", "version": 1, "reads": ["a"]}).value
    ch = kata.freeform(ch, "outer", plate(15)).value
    seen: list[float] = []

    def watch(_part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append(height(reads["a"]))
        if seen[-1] > 40:
            message = "too large"
            raise RuntimeError(message)
        return plate(seen[-1] + 1)

    def total(part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        assert part is not None
        return plate(30 if case == "unchanged" else height(part) + height(reads["b"]))

    kata.register_algorithm(tag + "twice", 1, lambda _p, reads, _v: plate(2 * height(reads["a:freeform#0"])))
    kata.register_algorithm(tag + "sum", 1, total)
    kata.register_algorithm(tag + "watch", 1, watch)
    out = kata.freeform(ch, "a", plate(15)).value
    jobs = [(job["path"], job["step"]) for job in kata.recipe(out)["requests"]]
    if case == "fails":
        assert (seen, height(out.part("a")), height(out.part("d")), jobs) == ([45], 45, 31, [("d", "freeform#0")])
    else:
        assert (seen, height(out.part("a")), height(out.part("d")), jobs) == ([], 30, 31, [])
    checked(out, tmp_path)


def test_a_morph_unbound_on_the_support_stays_unbound_on_the_connected_part(tmp_path: Path) -> None:
    ch = kata.freeform(kata.Character(), "a", wave(10)).value.with_mapping({})
    ch = kata.freeform(ch, "other", wave(30)).value
    ch = kata.freeform(ch, "b", plate(20)).value
    out = kata.edit_connection(ch, "b", {"id": "link", "point_ids": [1, 2, 3], "support": "a", "morphs": True}).value
    assert all(bind["part"] != "b" for binds in out.mapping["expressions"].values() for bind in binds)
    posed = kata.pose(out, {"name": "pose", "expressions": {"wave": 1}}).value
    assert (height(posed.part("a")), height(posed.part("b"))) == (10, 20)
    checked(out, tmp_path)


def rig() -> kata.Character:
    return kata.append_chains(kata.Character(), None, [[("base", [0, 0, 0]), ("tip", [0, 0.1, 0])]])


def joint(part: kata.Part) -> int | None:
    return None if part.joints is None else int(part.joints[0, 0])


@pytest.mark.parametrize("via", ["deform", "hand", "noop"])
def test_skin_a_later_step_writes_stays_out_of_earlier_steps(via: str, tmp_path: Path) -> None:
    tag = f"later-skin-{via}-"
    seen: list[tuple[float, int | None]] = []

    def observe(_part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        first = reads["b:freeform#0"]
        seen.append((height(first), joint(first)))
        return plate(height(first) + (10 if joint(first) is not None else 0))

    ch = kata.freeform(rig(), "outer", plate(10)).value
    ch = kata.freeform(ch, "a", plate(10), source={"name": tag + "copy", "version": 1, "reads": ["outer"]}).value
    ch = kata.freeform(ch, "b", plate(20), source={"name": tag + "twice", "version": 1, "reads": ["a"]}).value
    bind = {"name": tag + "bind", "version": 1, "writes": ["joints", "weights"]}
    ch = kata.freeform(ch, "b", plate(20), step="bind", joint="tip", source=bind).value
    ch = kata.freeform(
        ch, "c", plate(20), source={"name": tag + "observe", "version": 1, "reads": [first_of("b")]}
    ).value
    assert joint(kata.stage(ch, "b", "freeform#0", when="after")) is None
    if via == "hand":
        ch = kata.freeform(ch, "outer", plate(15)).value
    else:
        kata.register_algorithm(tag + "copy", 1, lambda _p, reads, _v: plate(height(reads["outer"])))
    kata.register_algorithm(tag + "twice", 1, lambda _p, reads, _v: plate(2 * height(reads["a"])))
    kata.register_algorithm(tag + "bind", 1, lambda part, _r, _v: part or plate(0))
    kata.register_algorithm(tag + "observe", 1, observe)
    if via == "hand":
        out = kata.freeform(ch, "a", plate(15)).value
    elif via == "noop":
        out = kata.revise(ch, "outer", "freeform#0").value
    else:
        out = lift(ch, "outer", 5)
    mm = 20 if via == "noop" else 30
    assert joint(kata.stage(out, "b", "freeform#0", when="after")) is None
    assert (height(out.part("c")), joint(out.part("b")), kata.recipe(out)["requests"]) == (mm, 1, [])
    assert all(j is None for _, j in seen)
    checked(out, tmp_path)


@pytest.mark.parametrize("change", ["replace", "noop"])
def test_a_reader_behind_rewound_timed_edits_waits_with_the_reason(change: str, tmp_path: Path) -> None:
    tag = f"timed-{change}-"
    seen: list[float] = []

    def watch(_part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append(height(reads["a"]))
        if seen[-1] > 16 or seen[-1] == 10:
            message = "out of range"
            raise RuntimeError(message)
        return plate(seen[-1] + 1)

    kata.register_algorithm(tag + "make", 1, lambda _p, _r, params: plate(params["mm"]))
    kata.register_algorithm(tag + "watch", 1, watch)
    made = kata.freeform(
        kata.Character(), "a", plate(10), source={"name": tag + "make", "version": 1, "params": {"mm": 10}}
    )
    ch = lift(made.value, "a", 3)
    ch = kata.freeform(ch, "b", plate(14), source={"name": tag + "watch", "version": 1, "reads": ["a"]}).value
    # Revising A's first step rewinds A's later deform: B does not rerun in that replay; it keeps its sample.
    if change == "replace":
        out = kata.revise(ch, "a", "freeform#0", {"params": {"mm": 15}}).value
        expected: tuple[list[float], float, float, list[tuple[str, str, str]]] = (
            [],
            18,
            14,
            [("b", "freeform#0", UNSUPPORTED)],
        )
    else:
        out = kata.revise(ch, "a", "freeform#0").value
        expected = ([], 13, 14, [])
    assert (seen, height(out.part("a")), height(out.part("b")), waits(out)) == expected
    checked(out, tmp_path)
    assert seen == []


@pytest.mark.parametrize("read", ["none", "link", "whole"])
def test_a_reader_of_a_connected_part_waits_and_does_not_change_it(read: str, tmp_path: Path) -> None:
    seen: list[float] = []

    def twice(_part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append(height(next(iter(reads.values()))))
        return plate(2 * seen[-1])

    name = f"read-link-{read}"
    kata.register_algorithm(name, 1, twice)
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    ch = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    ch = lift(ch, "b", 3)
    if read != "none":
        reads = [{"part": "b", "step": "edit_connection#1"}] if read == "link" else ["b"]
        made = kata.freeform(ch, "c", plate(40), source={"name": name, "version": 1, "reads": reads})
        assert any(UNSUPPORTED in warning for warning in made.receipt["warnings"])
        ch = made.value
    out = lift(ch, "a", 5)
    linked = kata.stage(out, "b", "edit_connection#1", when="after")
    assert (seen, height(linked), height(out.part("b"))) == ([], 25, 28)
    assert rows(out.part("b").positions) == rows(plate(28).positions)
    if read != "none":
        assert (height(out.part("c")), waits(out)) == (40, [("c", "freeform#0", UNSUPPORTED)])
    checked(out, tmp_path)


def binds_of(ch: kata.Character, path: str) -> list[tuple[str, str, float]]:
    return sorted(
        (expression, bind["morph"], bind["weight"])
        for expression, binds in ch.mapping.get("expressions", {}).items()
        for bind in binds
        if bind["part"] == path
    )


@pytest.mark.parametrize("own", ["custom", "unbound"])
def test_inheriting_a_morph_of_the_same_name_keeps_the_part_s_own_binding(own: str, tmp_path: Path) -> None:
    ch = kata.freeform(kata.Character(), "a", wave(10)).value
    ch = kata.freeform(ch, "b", wave(20)).value
    local = [{"part": "b", "morph": "wave", "weight": 0.5}] if own == "custom" else []
    mapping = {"wave": [{"part": "a", "morph": "wave", "weight": 1.0}]}
    ch = ch.with_mapping({"expressions": {**mapping, **({"local": local} if local else {})}})
    mine = binds_of(ch, "b")
    on = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3], "morphs": True}).value
    assert set(mine) <= set(binds_of(on, "b"))
    off = kata.edit_connection(on, "b", {"id": "link", "morphs": False}).value
    assert binds_of(off, "b") == mine
    checked(off, tmp_path)


def test_a_reader_of_an_intermediate_step_changes_nothing_upstream() -> None:
    tag = "reader-neutral-"
    kata.register_algorithm(tag + "twice", 1, lambda _p, reads, _v: plate(2 * height(reads["a"])))
    kata.register_algorithm(tag + "bind", 1, lambda part, _r, _v: part or plate(0))
    kata.register_algorithm(tag + "observe", 1, lambda _p, reads, _v: plate(height(reads["b:freeform#0"])))

    def build(observed: bool) -> dict[str, Any]:  # noqa: FBT001
        ch = kata.freeform(rig(), "a", plate(10)).value
        ch = kata.freeform(ch, "b", plate(20), source={"name": tag + "twice", "version": 1, "reads": ["a"]}).value
        bind = {"name": tag + "bind", "version": 1, "writes": ["joints", "weights"]}
        ch = kata.freeform(ch, "b", plate(20), step="bind", joint="tip", source=bind).value
        if observed:
            source = {"name": tag + "observe", "version": 1, "reads": [first_of("b")]}
            ch = kata.freeform(ch, "c", plate(20), source=source).value
        moved = lift(ch, "a", 5)
        found: dict[str, Any] = snapshot(moved)["parts"]["b"]
        return found

    assert build(observed=True) == build(observed=False)


@pytest.mark.parametrize("read", ["whole", "last"])
def test_reading_a_part_whole_or_its_last_step_is_the_same(read: str) -> None:
    tag = f"same-read-{read}-"
    seen: list[float] = []

    def watch(_part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append(height(next(iter(reads.values()))))
        return plate(seen[-1] + 1)

    kata.register_algorithm(tag + "make", 1, lambda _p, _r, params: plate(params["mm"]))
    kata.register_algorithm(tag + "watch", 1, watch)
    made = kata.freeform(
        kata.Character(), "a", plate(10), source={"name": tag + "make", "version": 1, "params": {"mm": 10}}
    )
    ch = lift(made.value, "a", 3)
    reads = ["a"] if read == "whole" else [{"part": "a", "step": "deform#1"}]
    ch = kata.freeform(ch, "b", plate(14), source={"name": tag + "watch", "version": 1, "reads": reads}).value
    out = kata.revise(ch, "a", "freeform#0", {"params": {"mm": 15}}).value
    assert (seen, height(out.part("b")), waits(out)) == ([], 14, [("b", "freeform#0", UNSUPPORTED)])


def morphed(mm: float, wave_mm: float) -> kata.Part:
    if not wave_mm:
        return plate(mm)
    return plate(mm, morphs={"wave": kata.Morph(np.array([[0, 0, wave_mm / 1000]] * 3, dtype=np.float32))})


def test_a_no_op_revise_through_two_timed_edits_calls_nothing(tmp_path: Path) -> None:
    seen: list[float] = []

    def bind(_part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append(height(reads["a"]))
        return plate(height(reads["a"]) + 1)

    kata.register_algorithm("two-timed", 1, bind)
    ch = lift(lift(kata.freeform(rig(), "a", plate(10)).value, "a", 3), "a", 4)
    ch = kata.freeform(
        ch, "b", plate(18), joint="tip", source={"name": "two-timed", "version": 1, "reads": ["a"]}
    ).value
    out = kata.revise(ch, "a", "freeform#0").value
    assert (seen, height(out.part("b")), joint(out.part("b")), waits(out)) == ([], 18, 1, [])
    assert kata.recipe(out, "b")["steps"][0]["params"]["joint"] == "tip"
    checked(out, tmp_path)


def test_a_binding_whose_morph_is_gone_goes(tmp_path: Path) -> None:
    ch = kata.freeform(kata.Character(), "a", wave(10)).value
    ch = kata.freeform(ch, "b", wave(20)).value
    ch = ch.with_mapping(
        {
            "expressions": {
                "wave": [{"part": "a", "morph": "wave", "weight": 1.0}],
                "local": [{"part": "b", "morph": "wave", "weight": 0.5}],
            }
        }
    )
    out = kata.freeform(ch, "b", plate(20), step="strip", source={"writes": ["morphs"]}).value
    assert "wave" not in out.part("b").morphs
    assert binds_of(out, "b") == []
    checked(out, tmp_path)


def test_a_waiting_step_that_crosses_the_boundary_says_so_first() -> None:
    def fail(_part: kata.Part | None, _reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        message = "old reason"
        raise RuntimeError(message)

    kata.register_algorithm("crossing", 1, fail)
    ch = kata.freeform(kata.Character(), "a", plate(10)).value
    ch = kata.freeform(ch, "b", plate(20), source={"name": "crossing", "version": 1, "reads": ["a"]}).value
    ch = lift(ch, "a", 5)
    assert "old reason" in waits(ch)[0][2]
    kata.register_algorithm("crossing", 1, lambda _p, reads, _v: plate(2 * height(reads["a"])))
    ch = kata.freeform(ch, "other", plate(5)).value
    ch = kata.edit_connection(ch, "other", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    out = kata.freeform(ch, "z", plate(80)).value
    ((path, step, why),) = waits(out)
    assert (path, step) == ("b", "freeform#0")
    assert why.startswith(UNSUPPORTED)


def test_a_reader_of_a_waiting_part_waits_too(tmp_path: Path) -> None:
    seen: list[float] = []

    def plus(_part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append(height(reads["c"]))
        return plate(height(reads["c"]) + height(reads["x"]))

    kata.register_algorithm("wait-twice", 1, lambda _p, reads, _v: plate(2 * height(reads["b"])))
    kata.register_algorithm("wait-plus", 1, plus)
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    ch = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    ch = kata.freeform(ch, "x", plate(10)).value
    ch = kata.freeform(ch, "c", plate(40), source={"name": "wait-twice", "version": 1, "reads": ["b"]}).value
    ch = kata.freeform(ch, "d", plate(50), source={"name": "wait-plus", "version": 1, "reads": ["c", "x"]}).value
    out = lift(lift(ch, "a", 5), "x", 5)
    assert seen == []
    jobs = waits(out)
    assert [(path, step) for path, step, _ in jobs] == [("c", "freeform#0"), ("d", "freeform#0")]
    assert "c" in jobs[1][2]
    checked(out, tmp_path)


def test_saving_refuses_a_request_that_would_read_back_differently(tmp_path: Path) -> None:
    ch = kata.freeform(kata.Character(), "a", plate(10)).value
    ch = kata.freeform(ch, "b", plate(20), source={"name": "save-request", "version": 1, "reads": ["a"]}).value
    ch = lift(ch, "a", 5)
    assert "save-request" in waits(ch)[0][2]

    def fail(_part: kata.Part | None, _reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        message = "different reason"
        raise RuntimeError(message)

    kata.register_algorithm("save-request", 1, fail)
    with pytest.raises(kata.KataError, match="request"):
        ch.save(tmp_path / "differs.json")


@pytest.mark.parametrize("keep", [False, True])
def test_a_layer_binding_follows_the_driver_skin(keep: bool, tmp_path: Path) -> None:  # noqa: FBT001
    ch = kata.freeform(rig(), "a", plate(10), joint="base").value
    ch = kata.freeform(ch, "b", plate(20), joint="base").value
    ch = kata.layer_bind(ch, "b", {"driver": "a", "keep_skin": keep}).value
    out = kata.freeform(ch, "a", plate(10), joint="tip").value
    assert joint(out.part("b")) == (0 if keep else 1)
    again = kata.revise(out, "a", "freeform#0").value
    assert joint(again.part("b")) == joint(out.part("b"))
    checked(out, tmp_path, recipe=False)


def test_a_layer_along_landmark_curves_follows_the_driver_landmarks() -> None:
    marks = {"line.00": (0, (1.0, 0.0, 0.0)), "line.01": (0, (0.0, 1.0, 0.0)), "line.02": (0, (0.0, 0.0, 1.0))}
    ch = kata.freeform(kata.Character(), "a", plate(10, landmarks=marks)).value
    rows_of = [{"curve": "line", "offsets": [[0.0, i * 0.002, 0.001]], "v": i} for i in (0, 1)]
    ch = kata.layer_bind(ch, "b", {"driver": "a", "rows": rows_of}).value
    moved = {**marks, "line.00": (0, (0.75, 0.25, 0.0))}
    out = kata.freeform(ch, "a", plate(10, landmarks=moved)).value
    fresh = kata.layer_bind(out, "b", {"driver": "a", "rows": rows_of}).value
    assert rows(out.part("b").positions) == rows(fresh.part("b").positions)


MIXED = "steps after the first and built-in connections on the same part are not supported yet"


def linked_pair(kind: str = "edit") -> kata.Character:
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    return link_to(ch, kind)


def link_to(ch: kata.Character, kind: str, follower: str = "b", support: str = "a") -> kata.Character:
    if kind == "edit":
        return kata.edit_connection(ch, follower, {"support": support, "id": "link", "point_ids": [1, 2, 3]}).value
    if kind == "cover":
        return kata.body_cover(ch, follower, {"supports": [support], "reach_m": 0.03}).value
    return kata.layer_bind(ch, follower, {"driver": support}).value


def source_of(kind: str, tag: str) -> dict[str, Any] | None:
    """A step main does not have: an algorithm, a result handed in with the columns it writes, or one without source."""
    if kind == "named":
        return {"name": tag, "version": 1, "writes": ["uvs"]}
    return {"writes": ["uvs"]} if kind == "writes" else None


SOURCES = ["named", "writes", "none"]


@pytest.mark.parametrize("given", SOURCES)
@pytest.mark.parametrize("kind", ["edit", "cover", "layer"])
@pytest.mark.parametrize("side", ["follower", "support"])
def test_a_later_step_on_a_connected_part_is_refused(given: str, kind: str, side: str) -> None:
    ch = linked_pair(kind)
    path = "b" if side == "follower" else "a"
    with pytest.raises(kata.KataError, match=MIXED) as refused:
        kata.freeform(
            ch,
            path,
            ch.part(path).replace(uvs=[[0.01, 0.2]] * 3),
            step="paint",
            source=source_of(given, f"mixed-{kind}-{side}"),
        )
    assert "without source.name" not in str(refused.value)
    assert "freeform without step=" in str(refused.value)


def test_a_named_step_reading_another_part_on_a_connected_part_is_refused() -> None:
    ch = kata.freeform(linked_pair(), "other", plate(5)).value
    source = {"name": "mixed-reads", "version": 1, "reads": ["other"], "writes": ["uvs"]}
    with pytest.raises(kata.KataError, match=MIXED):
        kata.freeform(ch, "b", ch.part("b").replace(uvs=[[0.01, 0.2]] * 3), step="paint", source=source)


def with_later_step(path: str, given: str) -> kata.Character:
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    part = ch.part(path).replace(uvs=[[0.01, 0.2]] * 3)
    return kata.freeform(ch, path, part, step="paint", source=source_of(given, f"before-{path}-{given}")).value


@pytest.mark.parametrize("given", SOURCES)
@pytest.mark.parametrize(
    ("kind", "side"),
    [("edit", "follower"), ("edit", "support"), ("cover", "follower"), ("cover", "support"), ("layer", "support")],
)
def test_connecting_a_part_with_a_later_step_is_refused(given: str, kind: str, side: str) -> None:
    ch = with_later_step("b" if side == "follower" else "a", given)
    with pytest.raises(kata.KataError, match=MIXED):
        link_to(ch, kind)


@pytest.mark.parametrize("given", SOURCES)
def test_an_exact_preview_is_refused_where_the_op_is(given: str) -> None:
    ch = with_later_step("a", given)
    with pytest.raises(kata.KataError, match=MIXED):
        kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}, dry_run="exact")


def test_an_exact_preview_of_a_grouped_move_is_refused_where_the_op_is() -> None:
    ch = with_later_step("b", "named")
    with pytest.raises(kata.KataError, match=MIXED):
        kata.deform(ch, GROUP, dry_run="exact")
    with pytest.raises(kata.KataError, match=MIXED):
        kata.deform(ch, GROUP)


def test_moving_a_connection_onto_a_part_with_a_later_step_is_refused_in_preview_too() -> None:
    ch = kata.freeform(linked_pair(), "c", plate(30)).value
    ch = kata.freeform(ch, "c", plate(30, uvs=[[0.1, 0.2]] * 3), step="ink", source={"writes": ["uvs"]}).value
    change = {"support": "c", "id": "link", "point_ids": [1, 2, 3]}
    with pytest.raises(kata.KataError, match=MIXED):
        kata.edit_connection(ch, "b", change, dry_run="exact")
    with pytest.raises(kata.KataError, match=MIXED):
        kata.edit_connection(ch, "b", change)


@pytest.mark.parametrize("kind", ["edit", "cover", "layer"])
@pytest.mark.parametrize("direction", ["follower in", "support in"])
def test_a_part_put_in_from_another_character_cannot_mix_the_two(kind: str, direction: str) -> None:
    if direction == "follower in":
        stepped = with_later_step("a", "named")
        linked = linked_pair(kind)
        with pytest.raises(kata.KataError, match=MIXED):
            stepped.without_part("b").with_part("b", linked.part("b"))
    else:
        linked = linked_pair(kind)
        stepped = with_later_step("a", "writes")
        with pytest.raises(kata.KataError, match=MIXED):
            linked.with_part("a", stepped.part("a"))


def test_binding_a_part_as_a_layer_replaces_its_later_step() -> None:
    """layer_bind gives the follower a recipe of its own, as on main, so no later step stays beside it."""
    out = kata.layer_bind(with_later_step("b", "named"), "b", {"driver": "a"}).value
    assert [step["op"] for step in out.part("b").recipe] == ["layer_bind"]


def test_with_part_on_a_connected_part_records_mains_frozen_step() -> None:
    """A result put in with with_part on a connected part is kept as main keeps it: a frozen agent step."""
    ch = linked_pair()
    p = ch.part("b")
    grown = p.replace(
        positions=np.vstack([p.positions, [[0.1, 0.1, 0.02]]]), indices=[[0, 1, 2], [1, 3, 2]], point_ids=[1, 2, 3, 4]
    )
    out = ch.with_part("b", grown)
    ops = [step["op"] for step in kata.recipe(out, "b")["steps"]]
    assert ops[-1].startswith("agent"), ops
    assert not any(op.startswith("freeform") for op in ops[1:]), ops
    assert len(out.part("b").positions) == 4


def spliced(tmp_path: Path, *, cache: bool) -> Path:
    """A recipe file whose follower comes from another file, so its support holds a later step: only a file
    edited by hand, or written before this check, holds that."""
    stepped = with_later_step("a", "named")
    linked = linked_pair()
    stepped.save(tmp_path / "stepped.json")
    linked.save(tmp_path / "linked.json")
    file = json.loads((tmp_path / "stepped.json").read_text())
    file["parts"]["b"] = json.loads((tmp_path / "linked.json").read_text())["parts"]["b"]
    if not cache:
        file.pop("cache", None)
    (tmp_path / "stepped.json").write_text(json.dumps(file))
    return tmp_path / "stepped.json"


@pytest.mark.parametrize("cache", [True, False])
def test_a_recipe_file_that_mixes_the_two_is_refused(tmp_path: Path, *, cache: bool) -> None:
    with pytest.raises(kata.KataError, match=MIXED) as refused:
        kata.load(spliced(tmp_path, cache=cache))
    assert "Only builds before this check" in str(refused.value)


@pytest.mark.parametrize(("suffix", "waiting"), [("glb", False), ("glb", True), ("json", False)])
def test_an_earlier_freeform_step_says_its_result_no_longer_updates(
    tmp_path: Path, suffix: str, *, waiting: bool
) -> None:
    ch = kata.freeform(kata.Character(), "a", plate(10)).value
    ch = kata.freeform(
        ch, "b", plate(20), source={"name": f"retired-{suffix}-{waiting}", "version": 1, "reads": ["a"]}
    ).value
    if waiting:
        ch = lift(ch, "a", 5)
    file = tmp_path / f"old.{suffix}"
    ch.save(file)
    file.write_bytes(file.read_bytes().replace(b'"op":"freeform","version":2', b'"op":"freeform","version":1'))
    if suffix == "json":
        file.with_suffix(".cache.glb").unlink(missing_ok=True)
    _, report = kata.load(file)
    said = [w for w in report.warnings if w.startswith("b:freeform#0:")]
    assert len(said) == 1, report.warnings
    assert "no longer updates" in said[0]
    assert ("waiting for a new result" in said[0]) == waiting


def test_a_caller_step_reading_a_connected_part_waits() -> None:
    seen: list[float] = []

    def twice(_part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append(height(reads["b"]))
        return plate(2 * seen[-1])

    kata.register_algorithm("reads-linked", 1, twice)
    ch = kata.freeform(linked_pair(), "c", plate(40), source={"name": "reads-linked", "version": 1, "reads": ["b"]})
    assert any(UNSUPPORTED in warning for warning in ch.receipt["warnings"])
    out = lift(ch.value, "a", 5)
    assert (seen, height(out.part("c")), waits(out)) == ([], 40, [("c", "freeform#0", UNSUPPORTED)])


def test_a_second_binding_that_keeps_its_skin_cannot_take_a_caller_step() -> None:
    ch = kata.freeform(rig(), "a", plate(10), joint="base").value
    ch = kata.freeform(ch, "b", plate(20), joint="tip").value
    ch = kata.layer_bind(ch, "b", {"driver": "a"}).value
    ch = kata.layer_bind(ch, "b", {"driver": "a", "keep_skin": True}).value
    flipped = ch.part("b").replace(joints=[[1, 0, 0, 0]] * 3, weights=[[1, 0, 0, 0]] * 3)
    with pytest.raises(kata.KataError, match=MIXED):
        kata.freeform(
            ch, "b", flipped, step="skin", source={"name": "swap", "version": 1, "writes": ["joints", "weights"]}
        )


def test_supports_connected_to_each_other_cannot_take_a_caller_step() -> None:
    ch = linked_pair()
    ch = kata.freeform(ch, "c", plate(30)).value
    ch = kata.edit_connection(ch, "c", {"support": "b", "id": "link", "point_ids": [1, 2, 3]}).value
    with pytest.raises(kata.KataError, match=MIXED):
        kata.freeform(
            ch,
            "b",
            ch.part("b").replace(uvs=[[0.1, 0.2]] * 3),
            step="ink",
            source={"name": "ink", "version": 1, "writes": ["uvs"]},
        )


GROUP = {
    "parts": ["a", "b"],
    "joints": [],
    "terms": [{"at": {"point": [0, 0, 0]}, "extent": 1, "falloff": [1, 2], "move": [0, 0.01, 0]}],
}


def test_moving_a_part_with_a_caller_step_in_a_group_is_refused() -> None:
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    source = {"name": "before-group", "version": 1, "writes": ["uvs"]}
    ch = kata.freeform(ch, "b", ch.part("b").replace(uvs=[[0.01, 0.2]] * 3), step="paint", source=source).value
    with pytest.raises(kata.KataError, match=MIXED):
        kata.deform(ch, GROUP)


def test_a_part_moved_in_a_group_cannot_take_a_caller_step() -> None:
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    ch = kata.deform(ch, GROUP).value
    with pytest.raises(kata.KataError, match=MIXED):
        kata.freeform(
            ch,
            "b",
            ch.part("b").replace(uvs=[[0.1, 0.2]] * 3),
            step="ink",
            source={"name": "ink", "version": 1, "writes": ["uvs"]},
        )


def generator_scene(name: str, seen: list[float], reads: list[str]) -> kata.Character:
    def above(_part: kata.Part | None, inputs: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append(height(inputs["base"]) if inputs else 0)
        return plate(seen[-1] + 5)

    kata.register_algorithm(name, 1, above)
    ch = kata.freeform(kata.Character(), "base", plate(1)).value
    ch = kata.freeform(ch, "other", plate(30)).value
    return kata.freeform(ch, "gen", plate(6), source={"name": name, "version": 1, "reads": reads}).value


def test_a_generator_first_step_may_support_a_connection_and_waits_there() -> None:
    """Main's generator, the unnamed first step, keeps main's path with connections: Kata never reruns it there."""
    seen: list[float] = []
    ch = generator_scene("generator-support", seen, ["base"])
    ch = kata.edit_connection(ch, "other", {"support": "gen", "id": "link", "point_ids": [1, 2, 3]}).value
    out = lift(ch, "base", 2)
    assert seen == []
    assert ("gen", "freeform#0", UNSUPPORTED) in waits(out)


def test_a_generator_first_step_follows_a_surface_under_mains_rule() -> None:
    seen: list[float] = []
    reading = generator_scene("generator-reads", seen, ["base"])
    with pytest.raises(kata.KataError, match="detach"):
        kata.edit_connection(reading, "gen", {"support": "other", "id": "link", "point_ids": [1, 2, 3]})
    ch = generator_scene("generator-alone", seen, [])
    ch = kata.edit_connection(ch, "gen", {"support": "other", "id": "link", "point_ids": [1, 2, 3]}).value
    out = lift(ch, "other", 2)
    assert (seen, height(out.part("gen"))) == ([], 8)


@pytest.mark.parametrize("kind", ["edit", "cover", "layer"])
@pytest.mark.parametrize("direction", ["follower in", "support in"])
def test_with_skeleton_parts_cannot_mix_the_two(kind: str, direction: str) -> None:
    linked = linked_pair(kind)
    if direction == "follower in":
        with pytest.raises(kata.KataError, match=MIXED):
            with_later_step("a", "named").with_skeleton(None, parts={"b": linked.part("b")})
    else:
        with pytest.raises(kata.KataError, match=MIXED):
            linked.with_skeleton(None, parts={"a": with_later_step("a", "writes").part("a")})


def grown(ch: kata.Character, path: str) -> kata.Character:
    """with_part adds a point and a face: a result handed in that is not only points and columns."""
    p = ch.part(path)
    return ch.with_part(
        path,
        p.replace(
            positions=np.vstack([p.positions, [[0.1, 0.1, 0.02]]]),
            indices=[[0, 1, 2], [1, 3, 2]],
            point_ids=[1, 2, 3, 4],
        ),
    )


@pytest.mark.parametrize("how", ["link", "put in"])
def test_linking_keeps_the_name_another_part_reads(how: str, tmp_path: Path) -> None:
    ch = grown(kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value, "a")
    named = kata.recipe(ch, "a")["steps"][-1]["step"]
    ch = kata.freeform(
        ch, "other", plate(30), source={"name": f"reader-{how}", "version": 1, "reads": [{"part": "a", "step": named}]}
    ).value
    linked = link_to(ch, "edit") if how == "link" else ch.with_part("b", linked_pair().part("b"))
    steps = kata.recipe(linked, "a")["steps"]
    assert (steps[-1]["step"], steps[-1]["op"].split("@")[0]) == (named, "agent")
    assert waits(linked) == []
    answered = kata.freeform(linked, "other", plate(31)).value
    answered.save(tmp_path / "answered.json")
    reopened, _ = kata.load(tmp_path / "answered.json")
    assert height(reopened.part("other")) == 31


@pytest.mark.parametrize("how", ["link", "put in", "cover", "group"])
def test_linking_refuses_a_hand_in_that_keeps_a_sample(how: str) -> None:
    ch = grown(kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value, "a")
    step = kata.recipe(ch, "a")["steps"][-1]["step"]
    narrowed = kata.revise(ch, "a", step, {"writes": ["positions"]}).value
    assert len(narrowed.part("a").positions) == 3
    assert waits(narrowed)

    def connect() -> object:
        if how == "put in":
            return narrowed.with_part("b", linked_pair().part("b"))
        if how == "group":
            return kata.deform(narrowed, GROUP)
        return link_to(narrowed, "edit" if how == "link" else "cover")

    with pytest.raises(
        kata.KataError,
        match=r"waits, keeps a sample of its own or was revised.*only answers the request.*restore the input",
    ):
        connect()
    restored = kata.revise(narrowed, "a", step, {"writes": None}).value
    assert len(restored.part("a").positions) == 4


def read_by_name() -> kata.Character:
    """A with a with_part hand-in, and a reader of that step by name; nothing linked yet."""
    ch = grown(kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value, "a")
    named = kata.recipe(ch, "a")["steps"][-1]["step"]
    source = {"name": "reader-again", "version": 1, "reads": [{"part": "a", "step": named}]}
    return kata.freeform(ch, "other", plate(30), source=source).value


def answered_and_saved(ch: kata.Character, tmp_path: Path) -> None:
    answered = kata.freeform(ch, "other", plate(31)).value
    answered.save(tmp_path / "answered.json")
    assert height(kata.load(tmp_path / "answered.json")[0].part("other")) == 31


def test_a_with_part_hand_in_is_named_as_main_names_it() -> None:
    steps = kata.recipe(read_by_name(), "a")["steps"]
    assert steps[-1]["step"] == "agent#1"


@pytest.mark.parametrize("kind", ["edit", "cover"])
@pytest.mark.parametrize("how", ["with_part", "with_skeleton a", "with_skeleton a and reader"])
def test_putting_the_same_parts_back_twice_keeps_the_name_read(kind: str, how: str, tmp_path: Path) -> None:
    source = read_by_name()
    linked = link_to(source, kind)
    again = linked
    for _ in range(2):
        if how == "with_part":
            again = again.with_part("a", source.part("a"))
        elif how == "with_skeleton a":
            again = again.with_skeleton(None, parts={"a": source.part("a")})
        else:
            again = again.with_skeleton(None, parts={"a": source.part("a"), "other": source.part("other")})
        assert kata.recipe(again, "a")["steps"][-1]["step"] == "agent#1"
        answered_and_saved(again, tmp_path)


@pytest.mark.parametrize("target", ["linked", "plain a", "empty"])
def test_a_batch_with_its_reader_keeps_the_name_read(target: str, tmp_path: Path) -> None:
    source = link_to(read_by_name(), "edit")
    if target == "linked":
        base = linked_pair()
    elif target == "plain a":
        base = kata.freeform(kata.Character(), "a", plate(10)).value
    else:
        base = kata.Character()
    batch = {path: source.part(path) for path in ("a", "b", "other")}
    moved = base.with_skeleton(None, parts=batch)
    assert kata.recipe(moved, "a")["steps"][-1]["step"] == "agent#1"
    answered_and_saved(moved, tmp_path)
