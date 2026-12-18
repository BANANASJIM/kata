"""Standing checks for caller steps: after Kata reruns them, a no-op revise of any step changes nothing, and
reopening the saved character in a fresh process without the code, with or without the cache, gives it back."""

import hashlib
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


@pytest.mark.parametrize("mode", ["registered", "unregistered", "frozen"])
def test_a_step_after_a_connection_waits_and_keeps_its_columns(mode: str, tmp_path: Path) -> None:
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
    # A caller's step on a connected part never reruns by itself: it keeps its columns and waits.
    expected: tuple[list[float], float, float, list[tuple[str, str]]] = {
        "registered": ([], 28, 23, [("b", "uv")]),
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


def test_a_support_made_by_code_waits_and_a_hand_in_reaches_its_follower(tmp_path: Path) -> None:
    kata.register_algorithm("support-code", 1, lambda _p, reads, _v: morphed(height(reads["outer"]), 1))
    ch = kata.freeform(kata.Character(), "outer", plate(10)).value
    ch = kata.freeform(ch, "a", morphed(10, 1), source={"name": "support-code", "version": 1, "reads": ["outer"]}).value
    ch = kata.freeform(ch, "b", plate(20)).value
    link = {"support": "a", "id": "link", "point_ids": [1, 2, 3], "morphs": True}
    ch = lift(kata.edit_connection(ch, "b", link).value, "b", 3)
    moved = lift(ch, "outer", 5)
    assert (height(moved.part("a")), waits(moved)) == (10, [("a", "freeform#0", UNSUPPORTED)])
    out = kata.freeform(moved, "a", morphed(15, 2)).value
    played = kata.pose(out, {"name": "play", "expressions": {"wave": 1}}).value
    assert (height(out.part("b")), height(played.part("b")), waits(out)) == (28, 30, [])
    checked(out, tmp_path)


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


def test_a_frozen_step_after_a_connection_lets_the_connection_follow(tmp_path: Path) -> None:
    kata.register_algorithm("frozen-uv", 1, lambda part, _r, _v: part or plate(0))
    kata.register_algorithm("frozen-make", 1, lambda _p, _r, params: plate(params["mm"]))
    made = kata.freeform(
        kata.Character(), "a", plate(10), source={"name": "frozen-make", "version": 1, "params": {"mm": 10}}
    )
    ch = kata.freeform(made.value, "b", plate(20)).value
    ch = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    ch = lift(kata.freeform(ch, "other", plate(10)).value, "other", 2)
    source = {"name": "frozen-uv", "version": 1, "reads": ["other"], "writes": ["uvs"]}
    ch = kata.freeform(ch, "b", ch.part("b"), step="uv", source=source).value
    ch = kata.revise(ch, "b", "uv", freeze=True).value
    out = kata.freeform(ch, "a", plate(15), source={"name": "frozen-make", "version": 1, "params": {"mm": 15}}).value
    states = [kata.stage(out, "b", "edit_connection#1", when="after"), kata.stage(out, "b", "uv"), out.part("b")]
    assert [height(part) for part in states] == [25, 25, 20]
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
    ch = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3], "morphs": True}).value
    out = kata.freeform(ch, "b", plate(20), step="strip", source={"writes": ["morphs"]}).value
    assert "wave" not in out.part("b").morphs
    assert binds_of(out, "b") == []
    checked(out, tmp_path)


def test_a_connection_after_the_step_keeps_it_from_rerunning(tmp_path: Path) -> None:
    seen: list[float] = []

    def mark(part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        assert part is not None
        seen.append(height(reads["a"]))
        return part.replace(uvs=[[height(reads["a"]) / 1000, 0.2]] * 3)

    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    ch = kata.freeform(ch, "other", plate(5)).value
    source = {"name": "late-link", "version": 1, "reads": ["a"], "writes": ["uvs"]}
    ch = kata.freeform(ch, "b", mark(ch.part("b"), {"a": ch.part("a")}, {}), step="uv", source=source).value
    linked = kata.edit_connection(ch, "b", {"support": "other", "id": "link", "point_ids": [1, 2, 3]})
    seen.clear()
    kata.register_algorithm("late-link", 1, mark)
    out = lift(linked.value, "a", 5)
    part = out.part("b")
    assert part.uvs is not None
    assert (seen, round(float(part.uvs[0, 0]) * 1000, 4), waits(out)) == ([], 10, [("b", "uv", UNSUPPORTED)])
    checked(out, tmp_path)


def test_a_step_that_reads_its_own_part_keeps_its_joint_through_a_no_op_revise(tmp_path: Path) -> None:
    seen: list[float] = []

    def observe(part: kata.Part | None, _reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        assert part is not None
        seen.append(height(part))
        if height(part) < 23:
            return plate(height(part), joints=[[0, 1]] * 3, weights=[[0.8, 0.2]] * 3)
        return plate(height(part))

    ch = kata.freeform(kata.freeform(rig(), "a", plate(10)).value, "b", plate(20)).value
    ch = lift(kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value, "a", 3)
    source = {"name": "self-joint", "version": 1, "writes": ["joints", "weights"]}
    ch = kata.freeform(ch, "b", plate(23), step="observe", joint="tip", source=source).value
    kata.register_algorithm("self-joint", 1, observe)
    out = kata.revise(ch, "a", "freeform#0").value
    assert (seen, joint(out.part("b")), kata.recipe(out, "b")["steps"][-1]["params"]["joint"]) == ([], 1, "tip")
    ch.save(tmp_path / "saved.json")
    assert seen == []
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


def test_a_save_of_a_waiting_step_on_a_connected_part_runs_no_code(tmp_path: Path) -> None:
    seen: list[float] = []

    def mark(part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        assert part is not None
        seen.append(height(reads["a"]))
        return part.replace(uvs=[[height(reads["a"]) / 1000, 0.2]] * 3)

    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    ch = kata.freeform(ch, "other", plate(5)).value
    source = {"name": "saved-link", "version": 1, "reads": ["a"], "writes": ["uvs"]}
    ch = kata.freeform(ch, "b", mark(ch.part("b"), {"a": ch.part("a")}, {}), step="uv", source=source).value
    ch = kata.edit_connection(ch, "b", {"support": "other", "id": "link", "point_ids": [1, 2, 3]}).value
    seen.clear()
    kata.register_algorithm("saved-link", 1, mark)
    out = kata.freeform(ch, "a", plate(15)).value
    assert waits(out) == [("b", "uv", UNSUPPORTED)]
    out.save(tmp_path / "waiting.json")
    assert seen == []
    checked(out, tmp_path)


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


@pytest.mark.parametrize("names", [("b", "z"), ("z", "b")])
def test_two_level_connections_wait_and_keep_the_joint(names: tuple[str, str], tmp_path: Path) -> None:
    middle, last = names
    tag = f"levels-{middle}-"
    seen: list[str] = []

    def shape(part: kata.Part | None, _reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append("shape")
        return wave(height(part) if part else 0)

    def bind(part: kata.Part | None, _reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        seen.append("bind")
        return plate(height(part) if part else 0, joints=[[0, 1]] * 3, weights=[[0.8, 0.2]] * 3)

    kata.register_algorithm(tag + "shape", 1, shape)
    kata.register_algorithm(tag + "bind", 1, bind)
    ch = kata.freeform(rig(), "a", plate(10)).value
    ch = kata.freeform(kata.freeform(ch, middle, plate(20)).value, last, plate(30)).value
    ch = kata.edit_connection(ch, middle, {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    source = {"name": tag + "shape", "version": 1, "writes": ["morphs"]}
    ch = kata.freeform(ch, middle, wave(20), step="shape", source=source).value
    link = {"support": middle, "id": "link", "point_ids": [1, 2, 3], "morphs": True}
    ch = kata.edit_connection(ch, last, link).value
    source = {"name": tag + "bind", "version": 1, "writes": ["joints", "weights"]}
    ch = kata.freeform(ch, last, ch.part(last), step="bind", joint="tip", source=source).value
    seen.clear()
    out = lift(ch, "a", 3)
    assert seen == []
    assert (joint(out.part(last)), kata.recipe(out, last)["steps"][-1]["params"]["joint"]) == (1, "tip")
    assert {path for path, _, why in waits(out) if why == UNSUPPORTED} == {middle, last}
    checked(out, tmp_path)


def test_a_no_op_revise_leaves_a_built_in_follower_as_it_was(tmp_path: Path) -> None:
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    ch = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    source = {"name": "follower-mark", "version": 1, "writes": ["uvs"]}
    ch = kata.freeform(ch, "b", ch.part("b").replace(uvs=[[0.1, 0.2]] * 3), step="mark", source=source).value
    ch = kata.freeform(ch, "other", plate(30)).value
    ch = kata.edit_connection(ch, "other", {"support": "b", "id": "link", "point_ids": [1, 2, 3]}).value
    ch = kata.deform(ch, displacements={"other": [[0.003, 0, 0]] * 3}).value
    scale = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]])
    ch = kata.deform(ch, displacements={"a": scale}).value
    before = rows(ch.part("other").positions)
    out = kata.revise(ch, "a", "freeform#0").value
    assert rows(out.part("other").positions) == before
    checked(ch, tmp_path)


def test_freezing_a_step_after_a_connection_holds_what_it_showed(tmp_path: Path) -> None:
    ch = kata.freeform(kata.freeform(rig(), "a", plate(10)).value, "b", plate(20)).value
    ch = lift(kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value, "a", 3)
    source = {"name": "held-uv", "version": 1, "writes": ["uvs"]}
    ch = kata.freeform(ch, "b", ch.part("b").replace(uvs=[[0.023, 0.2]] * 3), step="uv", source=source).value
    shown = columns(ch.part("b"))
    held = kata.revise(ch, "b", "uv", freeze=True).value
    assert columns(held.part("b")) == columns(kata.stage(held, "b", "uv", when="after")) == shown
    moved = lift(held, "a", 5)
    assert columns(moved.part("b")) == shown
    checked(moved, tmp_path)


@pytest.mark.parametrize("side", ["follower", "support"])
def test_the_edit_that_connects_a_part_runs_none_of_its_waiting_code(side: str, tmp_path: Path) -> None:
    seen: list[float] = []

    def paint(part: kata.Part | None, _reads: Mapping[str, kata.Part], params: Mapping[str, Any]) -> kata.Part:
        assert part is not None
        seen.append(height(part))
        return part.replace(uvs=[[params["u"] / 1000, 0.2]] * 3)

    name = f"connect-{side}"
    ch = kata.freeform(kata.freeform(kata.Character(), "b", plate(20)).value, "other", plate(5)).value
    ch = lift(ch, "b", 3)
    source = {"name": name, "version": 1, "writes": ["uvs"], "params": {"u": 20}}
    ch = kata.freeform(ch, "b", ch.part("b").replace(uvs=[[0.02, 0.2]] * 3), step="paint", source=source).value
    ch = kata.revise(ch, "b", "paint", {"params": {"u": 25}}).value
    assert [(p, s) for p, s, _ in waits(ch)] == [("b", "paint")]
    kata.register_algorithm(name, 1, paint)
    follower, support = ("b", "other") if side == "follower" else ("other", "b")
    out = kata.edit_connection(ch, follower, {"support": support, "id": "link", "point_ids": [1, 2, 3]}).value
    after = kata.stage(out, "b", "paint", when="after")
    assert seen == []
    shown = out.part("b").uvs
    assert after.uvs is not None
    assert shown is not None
    assert round(float(after.uvs[0, 0]) * 1000, 4) == round(float(shown[0, 0]) * 1000, 4) == 20
    assert waits(out) == [("b", "paint", UNSUPPORTED)]
    checked(out, tmp_path)


@pytest.mark.parametrize("operation", ["install", "hand"])
def test_a_column_step_on_a_support_leaves_its_follower_in_place(operation: str, tmp_path: Path) -> None:
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    ch = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    ch = kata.deform(ch, displacements={"b": [[0.003, 0, 0]] * 3}).value
    source = {"name": f"support-uv-{operation}", "version": 1, "writes": ["uvs"], "params": {"k": 0}}
    if operation == "hand":
        ch = kata.freeform(ch, "a", ch.part("a").replace(uvs=[[0.01, 0.2]] * 3), step="uv", source=source).value
    ch = kata.deform(ch, displacements={"a": np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]])}).value
    before = rows(ch.part("b").positions)
    if operation == "install":
        out = kata.freeform(ch, "a", ch.part("a").replace(uvs=[[0.015, 0.2]] * 3), step="uv", source=source).value
    else:
        out = kata.freeform(ch, "a", kata.stage(ch, "a", "uv").replace(uvs=[[0.015, 0.2]] * 3), step="uv").value
    assert rows(out.part("a").positions) == rows(ch.part("a").positions)
    assert rows(out.part("b").positions) == before
    checked(out, tmp_path)


@pytest.mark.parametrize("freeze", [False, True])
def test_a_layer_binding_hands_a_later_step_its_own_columns(freeze: bool, tmp_path: Path) -> None:  # noqa: FBT001
    ch = kata.freeform(kata.Character(), "a", plate(10)).value
    ch = kata.freeform(ch, "b", plate(20, uvs=[[0.01, 0.2]] * 3)).value
    ch = kata.layer_bind(ch, "b", {"driver": "a"}).value
    found = kata.stage(ch, "b", "layer_bind#0", when="after").uvs
    assert found is not None
    painted = ch.part("b").replace(uvs=[[float(found[0, 0]) + 0.005, 0.2]] * 3)
    ch = kata.freeform(
        ch, "b", painted, step="paint", source={"name": "layer-paint", "version": 1, "writes": ["uvs"]}
    ).value
    if freeze:
        ch = kata.revise(ch, "b", "paint", freeze=True).value
    shown = (rows(kata.stage(ch, "b", "paint").uvs), rows(ch.part("b").uvs))
    out = kata.revise(ch, "a", "freeform#0").value
    assert (rows(kata.stage(out, "b", "paint").uvs), rows(out.part("b").uvs)) == shown
    assert waits(out) == []
    checked(out, tmp_path, recipe=False)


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


@pytest.mark.parametrize("motion", ["turn", "scale"])
def test_a_column_step_on_a_support_leaves_a_follower_with_a_reader_step_in_place(motion: str, tmp_path: Path) -> None:
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    ch = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    ch = kata.deform(ch, displacements={"b": [[0.003, 0, 0]] * 3}).value
    moves = [[0, 0, 0], [-0.1, 0.1, 0], [-0.1, -0.1, 0]] if motion == "turn" else [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]
    ch = kata.deform(ch, displacements={"a": np.array(moves)}).value
    carried = rows(ch.part("b").positions)
    source = {"name": f"reader-paint-{motion}", "version": 1, "reads": ["a"], "writes": ["uvs"]}
    painted = ch.part("b").replace(uvs=[[0.01, 0.2]] * 3)
    # B shows where its own timed edit was carried when A moved; running its steps again would not give that.
    with pytest.raises(kata.KataError, match="detach that connection"):
        kata.freeform(ch, "b", painted, step="paint", source=source)
    ch = kata.edit_connection(ch, "b", {"id": "link", "detach": True}).value
    assert rows(ch.part("b").positions) == carried
    ch = kata.freeform(ch, "b", painted, step="paint", source=source).value
    color = {"name": f"support-color-{motion}", "version": 1, "writes": ["uvs"]}
    out = kata.freeform(ch, "a", ch.part("a").replace(uvs=[[0.5, 0.5]] * 3), step="color", source=color).value
    assert rows(out.part("b").positions) == carried
    assert [(p, s) for p, s, _ in waits(out)] == [("b", "paint")]
    answered = kata.freeform(out, "b", kata.stage(out, "b", "paint").replace(uvs=[[0.02, 0.2]] * 3), step="paint").value
    assert rows(answered.part("b").positions) == carried
    assert waits(answered) == []
    checked(answered, tmp_path)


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


@pytest.mark.parametrize("kind", ["edit", "layer"])
def test_a_column_step_on_a_support_asks_nothing_of_a_follower_whose_input_is_unchanged(
    kind: str, tmp_path: Path
) -> None:
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "b", plate(20)).value
    if kind == "edit":
        ch = kata.edit_connection(ch, "b", {"support": "a", "id": "link", "point_ids": [1, 2, 3]}).value
    else:
        ch = kata.layer_bind(ch, "b", {"driver": "a"}).value
    source = {"name": f"self-paint-{kind}", "version": 1, "writes": ["uvs"]}
    ch = kata.freeform(ch, "b", ch.part("b").replace(uvs=[[0.01, 0.2]] * 3), step="paint", source=source).value
    ink = {"name": f"support-ink-{kind}", "version": 1, "writes": ["uvs"]}
    out = kata.freeform(ch, "a", ch.part("a").replace(uvs=[[0.02, 0.2]] * 3), step="ink", source=ink).value
    assert waits(out) == []
    assert rows(out.part("b").positions) == rows(ch.part("b").positions)
    checked(out, tmp_path, recipe=kind == "edit")


def decorated(value: int) -> kata.Part:
    tag = f"mark{value}"
    return plate(
        20,
        uvs=[[value / 1000, 0.2]] * 3,
        attributes={"shade": [[float(value)]] * 3},
        regions={tag: [0]},
        landmarks={tag: (0, (0.25, 0.25, 0.5))},
    )


def foil_index(folder: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    file = folder / "foil.glb"
    kata.Character().with_part("sheet", decorated(10)).save(file)
    row = {"id": "foil", "name": "foil", "kind": "asset", "license": "test", "version": 1, "path": file.name}
    row["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    (folder / "index.json").write_text(json.dumps({"resources": [row]}))
    monkeypatch.setenv("KATA_LOCAL_INDEX", str(folder / "index.json"))
    return file


def shade(part: kata.Part) -> float:
    return float(part.attributes["shade"][0][0])


@pytest.mark.parametrize("edited", [False, True])
def test_a_layer_binding_refers_to_the_asset_its_part_came_from(
    edited: bool,  # noqa: FBT001
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = tmp_path / "assets"
    folder.mkdir()
    file = foil_index(folder, monkeypatch)
    ch = kata.freeform(kata.Character(), "a", plate(10)).value
    ch = kata.asset(ch, "b", "foil", 1, source_path="sheet").value
    if edited:
        p = decorated(15)
        ch = ch.with_part("b", ch.part("b").replace(uvs=p.uvs, attributes=p.attributes, regions=p.regions))
    ch = kata.layer_bind(ch, "b", {"driver": "a"}).value
    carried = ch.part("b").recipe[0]["stash"]["carried"]
    assert carried["asset"]["asset_id"] == "foil"
    # Only the columns changed since the asset are kept in the step; the rest are read from the asset again.
    assert sorted(set(carried) - {"asset"}) == (["attributes", "regions", "uvs"] if edited else [])
    value = 15 if edited else 10
    out = kata.revise(ch, "a", "freeform#0").value
    assert (shade(out.part("b")), sorted(out.part("b").regions)) == (value, [f"mark{value}"])
    checked(out, tmp_path, recipe=False)
    kata.Character().with_part("sheet", decorated(30)).save(file)
    with pytest.raises(kata.KataError, match="foil"):
        kata.revise(out, "a", "freeform#0")


def test_a_layer_binding_that_keeps_its_skin_keeps_its_input(tmp_path: Path) -> None:
    ch = kata.freeform(rig(), "a", plate(10), joint="tip").value
    ch = kata.freeform(ch, "b", plate(20), joint="base").value
    ch = kata.layer_bind(ch, "b", {"driver": "a", "keep_skin": True}).value
    flipped = ch.part("b").replace(joints=[[1, 0, 0, 0]] * 3, weights=[[1, 0, 0, 0]] * 3)
    ch = kata.freeform(
        ch, "b", flipped, step="flip", source={"name": "flip", "version": 1, "writes": ["joints", "weights"]}
    ).value
    shown = (joint(kata.stage(ch, "b", "flip")), joint(ch.part("b")))
    assert shown == (0, 1)
    out = kata.revise(ch, "a", "freeform#0").value
    assert (joint(kata.stage(out, "b", "flip")), joint(out.part("b"))) == shown
    assert waits(out) == []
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


def test_a_column_step_on_one_of_two_supports_leaves_the_follower_in_place(tmp_path: Path) -> None:
    ch = kata.freeform(kata.freeform(kata.Character(), "a", plate(10)).value, "d", plate(10)).value
    ch = kata.freeform(ch, "b", plate(20)).value
    ch = kata.edit_connection(ch, "b", {"id": "left", "support": "a", "point_ids": [1, 2]}).value
    ch = kata.edit_connection(ch, "b", {"id": "right", "support": "d", "point_ids": [3]}).value
    ch = kata.deform(ch, displacements={"b": [[0.003, 0, 0]] * 3}).value
    turn = np.array([[0, 0, 0], [-0.1, 0.1, 0], [-0.1, -0.1, 0]])
    ch = kata.deform(ch, displacements={"a": turn, "d": turn}).value
    before = rows(ch.part("b").positions)
    ink = {"name": "one-support-ink", "version": 1, "writes": ["uvs"]}
    out = kata.freeform(ch, "a", ch.part("a").replace(uvs=[[0.02, 0.0]] * 3), step="ink", source=ink).value
    assert rows(out.part("b").positions) == before
    assert waits(out) == []
    checked(out, tmp_path)
