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


def reopened_the_same(ch: kata.Character, tmp_path: Path) -> None:
    """Saved as GLB and as JSON with and without its cache, then read by a new process that has no code, where a
    no-op revise of each step changes nothing either."""
    expected = snapshot(ch)
    ch.save(tmp_path / "c.glb")
    ch.save(tmp_path / "c.json")
    bare = tmp_path / "bare"
    bare.mkdir()
    shutil.copy(tmp_path / "c.json", bare / "c.json")
    for file in [tmp_path / "c.glb", tmp_path / "c.json", bare / "c.json"]:
        done = subprocess.run(  # noqa: S603
            [sys.executable, "-c", READ, str(file)], capture_output=True, text=True, check=False, cwd=ROOT
        )
        assert done.returncode == 0, done.stderr
        read = json.loads(done.stdout)
        name = file.relative_to(tmp_path)
        assert read["snapshot"] == expected, f"{name} reopened differently"
        assert read["revised"] == [], f"after reopening {name}, a no-op revise changed {read['revised']}"


def checked(ch: kata.Character, tmp_path: Path) -> None:
    assert noop_revises(ch) == []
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


@pytest.mark.parametrize("mode", ["registered", "unregistered", "frozen"])
def test_a_step_after_a_connection_runs_on_what_the_connection_hands_on(mode: str, tmp_path: Path) -> None:
    name = f"uv-after-link-{mode}"
    seen: list[float] = []

    def mark(part: kata.Part | None, _reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        assert part is not None
        seen.append(height(part))
        return part.replace(uvs=[[height(part) / 1000, 0.2]] * 3)

    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    ch = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    ch = lift(ch, "b", 3)
    ch = kata.freeform(
        ch, "b", mark(ch.part("b"), {}, {}), step="uv", source={"name": name, "version": 1, "writes": ["uvs"]}
    ).value
    if mode == "frozen":
        ch = kata.revise(ch, "b", "uv", freeze=True).value
    seen.clear()
    if mode == "registered":
        kata.register_algorithm(name, 1, mark)
    out = lift(ch, "a", 5)
    part = out.part("b")
    assert part.uvs is not None
    u = round(float(part.uvs[0, 0]) * 1000, 4)
    jobs = [(job["path"], job["step"]) for job in kata.recipe(out)["requests"]]
    expected = {
        "registered": ([28], 28, 28, []),
        "unregistered": ([], 28, 23, [("b", "uv")]),
        "frozen": ([], 23, 23, []),
    }[mode]
    assert (seen, height(part), u, jobs) == expected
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
def test_a_whole_part_reader_waits_for_the_later_timed_edits(change: str, tmp_path: Path) -> None:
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
    if change == "replace":
        out = kata.revise(ch, "a", "freeform#0", {"params": {"mm": 15}}).value
        expected = ([18], 18, 14, [("b", "freeform#0")])
    else:
        out = kata.revise(ch, "a", "freeform#0").value
        expected = ([], 13, 14, [])
    jobs = [(job["path"], job["step"]) for job in kata.recipe(out)["requests"]]
    assert (seen, height(out.part("a")), height(out.part("b")), jobs) == expected
    seen.clear()
    checked(out, tmp_path)
    # A waiting step whose code is registered tries again on each replay, on the finished part only.
    assert set(seen) <= {18}


def test_a_read_of_a_connection_step_follows_the_connection(tmp_path: Path) -> None:
    seen: list[float] = []

    def twice(_part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append(height(reads["b:edit_connection#1"]))
        return plate(2 * seen[-1])

    kata.register_algorithm("read-link", 1, twice)
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    ch = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    ch = lift(ch, "b", 3)
    source = {"name": "read-link", "version": 1, "reads": [{"part": "b", "step": "edit_connection#1"}]}
    ch = kata.freeform(ch, "c", plate(40), source=source).value
    out = lift(ch, "a", 5)
    linked = kata.stage(out, "b", "edit_connection#1", when="after")
    assert (seen, height(linked), height(out.part("b")), height(out.part("c"))) == ([25], 25, 28, 50)
    assert kata.recipe(out)["requests"] == []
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
    assert (seen, height(out.part("b"))) == ([18], 19)
