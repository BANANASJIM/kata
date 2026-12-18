"""A caller's algorithm as any step of a part: Kata runs registered code again, else asks and says why."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

import kata

BASE = "hair.cap"
BAND = "accessory.band"
TRIANGLE = np.array([[0, 0, 0.01], [0.01, 0, 0.01], [0, 0.01, 0.01]])


def flat(part: kata.Part | None, reads: Mapping[str, kata.Part], params: Mapping[str, Any]) -> kata.Part:
    """uvs from the part's own positions, scaled."""
    assert part is not None
    assert reads == {}
    return part.replace(uvs=part.positions[:, :2] * params["scale"])


def above(part: kata.Part | None, reads: Mapping[str, kata.Part], params: Mapping[str, Any]) -> kata.Part:
    """A band height above the cap."""
    assert part is None
    cap = reads[BASE]
    return kata.Part(cap.positions + np.array([0, 0, params["height"]]), cap.indices, point_ids=[30, 31, 32])


def broken(_part: kata.Part | None, _reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
    message = "no fit"
    raise ValueError(message)


def cap() -> kata.Character:
    return kata.Character().with_part(BASE, kata.Part(TRIANGLE, [[0, 1, 2]], point_ids=[10, 11, 12]))


def requests(ch: kata.Character) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = kata.recipe(ch)["requests"]
    return jobs


def lift(ch: kata.Character, dz: float) -> kata.Character:
    return kata.deform(ch, displacements={BASE: [[0, 0, dz]] * 3}).value


def test_a_step_after_others_owns_only_its_columns_and_runs_again() -> None:
    kata.register_algorithm("flat", 1, flat)
    moved = lift(cap(), 0.001)
    source = {"name": "flat", "version": 1, "params": {"scale": 10}, "writes": ["uvs"]}
    made = kata.freeform(moved, BASE, flat(moved.part(BASE), {}, {"scale": 10}), source=source, step="unwrap").value
    assert [s["step"] for s in kata.recipe(made, BASE)["steps"]][-1] == "unwrap"
    revised = kata.revise(made, BASE, "deform#1", {"displacements": {BASE: [[0.002, 0, 0.001]] * 3}}).value
    assert requests(revised) == []
    part = revised.part(BASE)
    np.testing.assert_allclose(part.positions[:, 0], TRIANGLE[:, 0] + 0.002)
    assert part.uvs is not None
    np.testing.assert_allclose(part.uvs, part.positions[:, :2] * 10)


def test_a_registered_algorithm_follows_what_it_reads() -> None:
    kata.register_algorithm("above", 1, above)
    ch = cap()
    source = {"name": "above", "version": 1, "reads": [BASE], "params": {"height": 0.003}}
    made = kata.freeform(ch, BAND, above(None, {BASE: ch.part(BASE)}, {"height": 0.003}), source=source).value
    moved = lift(made, 0.002)
    assert requests(moved) == []
    np.testing.assert_allclose(moved.part(BAND).positions[:, 2], moved.part(BASE).positions[:, 2] + 0.003)


def test_without_its_code_kata_asks_and_says_why() -> None:
    ch = cap()
    source = {"name": "unknown_band", "version": 3, "reads": [BASE], "params": {"height": 0.003}}
    made = kata.freeform(ch, BAND, above(None, {BASE: ch.part(BASE)}, {"height": 0.003}), source=source).value
    (job,) = requests(lift(made, 0.002))
    assert (job["path"], job["step"], job["name"], job["version"]) == (BAND, "freeform#0", "unknown_band", 3)
    assert "register_algorithm" in job["why"]
    kata.register_algorithm("unknown_band", 2, above)
    assert requests(lift(made, 0.002))[0]["version"] == 3


def test_an_error_in_the_code_keeps_the_step_waiting() -> None:
    kata.register_algorithm("broken", 1, broken)
    ch = cap()
    source = {"name": "broken", "version": 1, "reads": [BASE]}
    made = kata.freeform(ch, BAND, kata.Part(TRIANGLE, [[0, 1, 2]]), source=source).value
    moved = lift(made, 0.002)
    (job,) = requests(moved)
    assert "no fit" in job["why"]
    np.testing.assert_array_equal(moved.part(BAND).positions, made.part(BAND).positions)


def test_the_version_is_required_with_a_name() -> None:
    with pytest.raises(kata.KataError, match="version"):
        kata.freeform(cap(), BAND, kata.Part(TRIANGLE, [[0, 1, 2]]), source={"name": "above", "reads": [BASE]})


def test_stage_gives_a_part_before_and_after_a_step() -> None:
    moved = lift(cap(), 0.001)
    step = kata.recipe(moved, BASE)["steps"][-1]["step"]
    np.testing.assert_allclose(kata.stage(moved, BASE, step).positions, TRIANGLE)
    np.testing.assert_allclose(kata.stage(moved, BASE, step, when="after").positions[:, 2], TRIANGLE[:, 2] + 0.001)


def test_a_result_handed_in_by_hand_asks_when_what_it_found_changes() -> None:
    moved = lift(cap(), 0.001)
    part = moved.part(BASE)
    split = part.replace(
        positions=np.vstack([part.positions, [[0.01, 0.01, 0.011]]]),
        indices=[[0, 1, 2], [1, 3, 2]],
        point_ids=[10, 11, 12, 13],
    )
    handed = moved.with_part(BASE, split)
    last = kata.recipe(handed, BASE)["steps"][-1]
    assert last["op"] == "freeform@2"
    assert requests(handed) == []
    revised = kata.revise(handed, BASE, "deform#1", {"displacements": {BASE: [[0, 0, 0.004]] * 3}}).value
    (job,) = requests(revised)
    assert (job["step"], job["changed"]["input"]) == (last["step"], True)
    assert "by hand" in job["why"]


def height(part: kata.Part) -> float:
    return round(float(part.positions[0, 2]) * 1000, 4)


def plate(mm: float, **columns: Any) -> kata.Part:  # noqa: ANN401
    return kata.Part(
        [[0, 0, mm / 1000], [0.1, 0, mm / 1000], [0, 0.1, mm / 1000]], [[0, 1, 2]], point_ids=[1, 2, 3], **columns
    )


def plates() -> kata.Character:
    return kata.freeform(kata.Character(), "a", plate(10), source={"name": "start74", "version": 1}).value


@pytest.mark.parametrize("writes", [None, ["positions"]])
def test_a_later_step_runs_on_what_the_steps_before_it_left(writes: list[str] | None) -> None:
    seen = []

    def add(part: kata.Part | None, _reads: Mapping[str, kata.Part], params: Mapping[str, Any]) -> kata.Part:
        assert part is not None
        seen.append(height(part))
        return plate(height(part) + params["mm"])

    name = f"add-{writes}"
    source: dict[str, Any] = {"name": name, "version": 1, "params": {"mm": 2}}
    if writes:
        source["writes"] = writes
    made = kata.freeform(plates(), "a", plate(12), step="lift", source=source).value
    assert requests(made) == []
    assert height(kata.stage(made, "a", "lift")) == 10
    moved = kata.deform(made, displacements={"a": [[0, 0, 0.003]] * 3}).value
    kata.register_algorithm(name, 1, add)
    taller = kata.revise(moved, "a", "lift", {"params": {"mm": 4}})
    assert (seen, height(taller.part("a")), requests(taller.value)) == ([10], 17, [])


def test_a_step_keeps_its_columns_through_a_passing_topology_change() -> None:
    uv = np.array([[0.25, 0.1], [0.8, 0.1], [0.7, 0.1]], dtype=np.float32)
    made = kata.freeform(
        plates(), "a", plate(10, uvs=uv), step="unwrap", source={"name": "away", "version": 1, "writes": ["uvs"]}
    )
    quad = kata.Part(
        [[0, 0, 0.01], [0.1, 0, 0.01], [0, 0.1, 0.01], [0.1, 0.1, 0.01]], [[0, 1, 2], [1, 3, 2]], point_ids=[1, 2, 3, 4]
    )
    changed = kata.freeform(made.value, "a", quad).value
    assert [job["step"] for job in requests(changed)] == ["unwrap"]
    restored = kata.freeform(changed, "a", plate(10)).value
    assert requests(restored) == []
    np.testing.assert_array_equal(restored.part("a").uvs, uv)


def test_steps_of_parts_that_read_each_others_steps_run_in_order() -> None:
    kata.register_algorithm("double74", 1, lambda _p, reads, _v: plate(2 * height(reads["a:freeform#0"])))

    def total(part: kata.Part | None, reads: Mapping[str, kata.Part], _params: Mapping[str, Any]) -> kata.Part:
        assert part is not None
        return plate(height(part) + height(reads["b"]))

    kata.register_algorithm("sum74", 1, total)
    b = kata.freeform(
        plates(),
        "b",
        plate(20),
        source={"name": "double74", "version": 1, "reads": [{"part": "a", "step": "freeform#0"}]},
    )
    c = kata.freeform(
        b.value,
        "a",
        plate(30),
        step="sum",
        source={"name": "sum74", "version": 1, "reads": ["b"], "writes": ["positions"]},
    )
    out = kata.freeform(c.value, "a", plate(15))
    assert (height(out.part("a")), height(out.part("b")), requests(out.value)) == (45, 30, [])


def test_a_result_from_code_is_checked_like_one_handed_in() -> None:
    kata.register_algorithm("bad74", 1, lambda _p, _r, _v: plate(20, uvs=[[float("nan"), 0]] * 3))
    made = kata.freeform(kata.Character(), "a", plate(10), source={"name": "bad74", "version": 1}).value
    out = kata.revise(made, "a", "freeform#0", {"params": {"mm": 20}})
    (job,) = requests(out.value)
    assert height(out.part("a")) == 10
    assert "uvs" in job["why"]


def test_versions_keep_their_type_and_are_whole() -> None:
    kata.register_algorithm("typed74", 1, lambda _p, _r, _v: plate(20))
    kata.register_algorithm("typed74", "1", lambda _p, _r, _v: plate(50))
    for version, mm in [(1, 20), ("1", 50)]:
        made = kata.freeform(kata.Character(), "a", plate(10), source={"name": "typed74", "version": version}).value
        assert height(kata.revise(made, "a", "freeform#0", {"params": {"run": True}}).part("a")) == mm
    with pytest.raises(kata.KataError, match="version"):
        kata.register_algorithm("typed74", 1.5, lambda _p, _r, _v: plate(20))  # type: ignore[arg-type]
    with pytest.raises(kata.KataError, match="version"):
        kata.freeform(kata.Character(), "a", plate(10), source={"name": "typed74", "version": 1.5})


def test_writes_names_a_column_and_joint_binds_a_named_step() -> None:
    with pytest.raises(kata.KataError, match="writes"):
        kata.freeform(plates(), "a", plate(12), step="none", source={"writes": []})
    rig = kata.append_chains(kata.Character(), None, [[("head", [0, 0, 0])]])
    bound = kata.freeform(kata.freeform(rig, "a", plate(10)).value, "a", plate(10), step="bind", joint="head")
    assert bound.part("a").weights is not None
    assert requests(bound.value) == []
    with pytest.raises(kata.KataError, match="first step"):
        kata.stage(plates(), "a", "freeform#0")
