"""Regressions from the independent review of follow shares, inherited morphs and meets."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_connection_relations import held, lift, rows
from tests.test_muscle_shape import scene, shape
from tests.test_object_follow import assembly, field, plate
from tests.test_recipe_file import reopened

WAVE = np.tile([0, 0.01, 0], (4, 1))


def support() -> kata.Character:
    c = assembly()
    c = c.with_part("base", c.part("base").replace(morphs={"wave": kata.Morph(WAVE)}))
    return c.with_mapping({"expressions": {"play": [{"part": "base", "morph": "wave", "weight": 1.0}]}})


def link(c: kata.Character, **settings: Any) -> kata.Character:  # noqa: ANN401
    ids = c.part("end").point_ids.tolist()
    return kata.edit_connection(c, "end", {"id": "tab", "support": "base", "point_ids": ids, **settings}).value


def up(c: kata.Character, dy: float) -> kata.Character:
    return kata.deform(c, field(["base"], move=[0, dy, 0])).value


def note(edit: kata.Edit, step: str, meet: str) -> dict[str, Any]:
    found: dict[str, Any] = edit.receipt["replay"]["notes"][step]["meets"][meet]
    return found


@pytest.mark.parametrize("channel", ["rest", "morph"])
def test_per_point_shares_survive_replay_split_reorder_and_reopen(channel: str, tmp_path: Path) -> None:
    shares = [0, 0.25, 0.5, 1]
    settings = {"weight": shares} if channel == "rest" else {"morphs": {"wave": shares}}
    h = link(support(), **settings)
    moved = up(h, 0.02).part("end")
    found = (moved.positions[:, 1] - 0.005) / 0.02 if channel == "rest" else moved.morphs["wave"].positions[:, 1] / 0.01
    np.testing.assert_allclose(found, shares, atol=1e-6)
    ids = h.part("end").point_ids
    reordered = kata.edit_connection(h, "end", {"id": "tab", "support": "base", "point_ids": ids[::-1].tolist()})
    [row] = kata.connections(reordered.value, "end")["connections"]
    assert ("weight" in row) == (channel == "rest")
    assert ("morphs" in row) == (channel == "morph")
    split = kata.edit_connection(h, "end", {"id": "tab", "split": "middle", "point_ids": ids[1:3].tolist()}).value
    file = tmp_path / "split.glb"
    split.save(file)
    again = up(kata.load(file)[0], 0.02).part("end")
    np.testing.assert_allclose(again.positions, moved.positions, atol=1e-7)


@pytest.mark.parametrize(("rest", "morph"), [(1, 0.25), (0.25, 1), (1, 0), (0.25, 0.25)])
def test_a_morph_share_is_independent_of_the_static_share(rest: float, morph: float) -> None:
    h = link(support(), weight=rest, morphs={"wave": morph})
    moved = up(h, 0.02).part("end")
    np.testing.assert_allclose(moved.positions[:, 1], 0.005 + 0.02 * rest, atol=1e-7)
    np.testing.assert_allclose(moved.morphs["wave"].positions[:, 1], 0.01 * morph, atol=1e-7)


@pytest.mark.parametrize("stop", [{"morphs": False}, {"paused": True}, {"detach": True}])
def test_stopping_inheritance_drops_the_generated_bind(stop: dict[str, Any]) -> None:
    c = kata.edit_connection(link(support(), morphs=True), "end", {"id": "tab", **stop})
    assert all(b["part"] != "end" for b in c.mapping["expressions"]["play"])
    played = kata.evaluate(kata.pose(c, {"name": "trial", "expressions": {"play": 1}}))
    np.testing.assert_allclose(played["end"][:, 1], 0.005, atol=1e-7)


def test_an_author_bind_stays_and_a_morph_gained_upstream_plays() -> None:
    c = support()
    c = c.with_part("end", c.part("end").replace(morphs={"wave": kata.Morph(np.tile([0, 0, 0.003], (4, 1)))}))
    mapping = c.mapping
    mapping["expressions"]["play"].append({"part": "end", "morph": "wave", "weight": 0.5})
    stopped = kata.edit_connection(link(c.with_mapping(mapping), morphs=True), "end", {"id": "tab", "morphs": False})
    assert stopped.mapping == mapping
    np.testing.assert_allclose(stopped.part("end").morphs["wave"].positions[:, 2], 0.003, atol=1e-7)
    bare = kata.freeform(kata.Character(), "base", plate()).value.with_part("end", plate(y=0.005))
    gained = kata.freeform(link(bare, morphs=True), "base", plate().replace(morphs={"wave": kata.Morph(WAVE)}))
    np.testing.assert_allclose(gained.part("end").morphs["wave"].positions, WAVE, atol=1e-7)
    played = kata.evaluate(kata.pose(gained, {"name": "trial", "expressions": {"wave": 1}}))
    np.testing.assert_allclose(played["end"][:, 1], 0.015, atol=1e-7)


@pytest.mark.parametrize("policy", ["rigid", "translate"])
def test_a_meet_closes_after_rigid_placement(policy: str) -> None:
    c, a, b = held()
    m = kata.edit_connection(
        kata.set_follow(c, ["zip"], policy).value, "zip", {"id": "m", "meet": {"a": a, "b": b, "gap_m": 0.002}}
    )
    low, high = rows(m.value)
    np.testing.assert_allclose(high - low, 0.002, atol=1e-7)
    assert note(m, "zip:edit_connection#1", "m")["gap_error_m"] < 1e-6


@pytest.mark.parametrize("cover_first", [True, False])
def test_a_meet_closes_after_a_cover(*, cover_first: bool) -> None:
    c = assembly()
    ids = c.part("end").point_ids
    meet = {"id": "join", "meet": {"a": ids[:2].tolist(), "b": ids[[3, 2]].tolist(), "gap_m": 0.002}}
    settings = {"supports": ["base"], "reach_m": 0.03}
    if cover_first:
        m = kata.edit_connection(kata.body_cover(c, "end", settings).value, "end", meet).value
    else:
        m = kata.body_cover(kata.edit_connection(c, "end", meet).value, "end", settings).value
    for shape_ in (m, up(m, 0.01)):
        np.testing.assert_allclose(np.ptp(shape_.part("end").positions[:, 0]), 0.002, atol=1e-7)


def test_a_rigid_follow_turns_the_part_s_own_morphs() -> None:
    c = assembly()
    c = c.with_part("end", c.part("end").replace(morphs={"own": kata.Morph(WAVE)}))
    h = kata.set_follow(link(c), ["end"], "rigid").value
    turned = kata.deform(h, field(["base"], turn={"axis": [1, 0, 0], "degrees": 90})).part("end")
    np.testing.assert_allclose(turned.morphs["own"].positions, np.tile([0, 0, 0.01], (4, 1)), atol=1e-7)


def test_muscle_bindings_refuse_settings_they_cannot_apply() -> None:
    c = kata.muscle_shape(scene(), "muscle", shape()).value
    with pytest.raises(kata.KataError, match="does not take"):
        kata.edit_connection(c, "muscle", {"id": "insertion", "weight": 0.25})


def test_meet_coincident_points_and_other_sheets_are_not_mixed() -> None:
    points = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 10, 0], [10, 10, 0], [10, 0, 0]]) * 0.001
    part = kata.Part(points, [[0, 1, 2], [3, 5, 4]])
    ids = part.point_ids.tolist()
    m = kata.edit_connection(
        kata.Character().with_part("strip", part),
        "strip",
        {"id": "j", "meet": {"a": ids[:2], "b": ids[3:5], "fade_m": 0.02}},
    )
    assert np.isfinite(m.part("strip").positions).all()
    apart = np.array([[0, 0, 0], [10, 0, 0], [5, 4, 0], [0, 5, 0], [10, 5, 0], [5, 9, 0]]) * 0.001
    sheets = kata.Part(apart, [[0, 1, 2], [3, 4, 5]])
    ids = sheets.point_ids.tolist()
    still = kata.edit_connection(
        kata.Character().with_part("item", sheets),
        "item",
        {"id": "j", "meet": {"a": ids[:2], "b": ids[3:5], "at": 0, "fade_m": 0.02}},
    )
    np.testing.assert_allclose(still.part("item").positions[2], apart[2], atol=1e-9)


@pytest.mark.parametrize("swap", [False, True])
def test_the_gap_is_measured_on_both_lines(*, swap: bool) -> None:
    part = kata.Part(
        np.array([[-10, 0, 0], [10, 0, 0], [-10, 10, 0], [0, 20, 0], [10, 10, 0]]) * 0.001,
        [[0, 1, 3], [0, 3, 2], [1, 4, 3]],
    )
    ids = part.point_ids.tolist()
    a, b = (ids[2:], ids[:2]) if swap else (ids[:2], ids[2:])
    m = kata.edit_connection(kata.Character().with_part("zip", part), "zip", {"id": "j", "meet": {"a": a, "b": b}})
    x = m.part("zip").positions
    np.testing.assert_allclose(
        note(m, "zip:edit_connection#1", "j")["gap_error_m"], np.linalg.norm(x[3] - (x[0] + x[1]) / 2), atol=1e-8
    )


def test_a_fading_meet_rebuilds_from_the_recipe_alone_after_an_upstream_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c, a, b = held(assets=(tmp_path, monkeypatch))
    m = kata.edit_connection(c, "zip", {"id": "m", "meet": {"a": a, "b": b, "gap_m": 0.001, "fade_m": 0.015}}).value
    cold = reopened(m, tmp_path / "zip.json")
    np.testing.assert_array_equal(cold.part("zip").positions, m.part("zip").positions)
    np.testing.assert_array_equal(lift(cold, 0.004).part("zip").positions, lift(m, 0.004).part("zip").positions)


def test_names_are_shared_and_one_lost_meet_does_not_block_another() -> None:
    c, a, b = held()
    m = kata.edit_connection(c, "zip", {"id": "m", "meet": {"a": a, "b": b}}).value
    with pytest.raises(kata.KataError, match="already names"):
        kata.edit_connection(m, "zip", {"id": "m", "support": "base", "point_ids": [int(c.part("zip").point_ids[-1])]})
    with pytest.raises(kata.KataError, match="already names"):
        kata.edit_connection(m, "zip", {"id": "low", "split": "m", "point_ids": a[:2]})
    face = "head.face"
    h = kata.head_surface(kata.Character(), face, design={"ears": {}}).value
    for i in (1, 2):
        ids = h.part(face).point_ids[-8 * i :][:4].tolist()
        h = kata.edit_connection(h, face, {"id": f"edge{i}", "meet": {"a": ids[:2], "b": ids[2:]}}).value
    lost = kata.revise(h, face, "head_surface#0", {"design": {"ears": None}})
    assert sum("does not apply" in w for w in lost.receipt.warnings) == 2
    fixed = kata.edit_connection(lost, face, {"id": "edge1", "detach": True})
    assert [r["id"] for r in kata.connections(fixed, face)["relations"]] == ["edge2"]
