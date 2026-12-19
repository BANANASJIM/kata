"""Compare the visible vertices to world-space operations on the input arrays."""

from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_connections import reopen
from tests.legacy.test_object_follow import assembly, field, link, plate
from tests.legacy.test_object_replay import chain, segments


@pytest.mark.parametrize("case", ["outside", "single", "pinned", "two_terms", "hand", "plain"])
def test_support_moves_in_the_frame_of_the_later_step(tmp_path: Path, case: str) -> None:
    rng = np.random.default_rng(185)
    for i in range(8):
        c = assembly().with_part("ref", plate(0.2))
        support = "ref" if case in {"hand", "plain"} else "base"
        c = link(c, "end", "base")
        selected = ["end"] if case == "single" else ["end", "tip"]
        if case in {"pinned", "two_terms"}:
            selected.append("base")
        pivot = c.part(support).positions.mean(axis=0, dtype=float)
        angle = rng.uniform(-80, 80) if i % 2 else 0.0
        scale = rng.uniform(0.8, 1.4) if i % 2 == 0 else 1.0
        edit = field(
            selected, at={"center": support}, turn={"axis": [0, 0, 1], "degrees": angle}, scale=[scale - 1] * 3
        )
        if case == "pinned":
            edit["fixed"] = ["ref"]
        extra = np.zeros(3)
        if case == "two_terms":
            extra[2] = 0.003
            edit["terms"].extend(field(selected, move=extra.tolist())["terms"])
        a = np.deg2rad(angle)
        turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        expected = (c.part("end").positions - pivot) @ turn.T * scale + pivot + extra
        placed = kata.deform(c, edit)
        np.testing.assert_allclose(placed.part("end").positions, expected, atol=3e-7)
        delta = np.array([rng.uniform(-0.02, 0.02) for _ in range(3)])
        if case == "hand":
            ref = placed.part(support)
            result = placed.value.with_part(support, ref.replace(positions=ref.positions + delta))
        else:
            later = field([support], move=delta.tolist())
            if case == "plain":
                del later["joints"]
            result = kata.deform(placed, later).value
        if support == "base":
            expected += delta
        np.testing.assert_allclose(result.part("end").positions, expected, atol=5e-7)
        info = placed.receipt["selection"]
        driver = info.get("driver", "end")
        repeated = kata.revise(reopen(result, tmp_path), driver, info.get("step", "deform#2"), {})
        np.testing.assert_allclose(repeated.part("end").positions, expected, atol=5e-7)


@pytest.mark.parametrize("first", ["cover", "link"])
def test_attachments_capture_the_visible_gap(tmp_path: Path, first: str) -> None:
    rng = np.random.default_rng(270)
    for n in range(1, 5):
        c = assembly()
        ids = rng.choice(c.part("end").point_ids, size=n, replace=False).tolist()
        original = c.part("end").positions
        total = np.zeros(3)
        for op in (first, "link" if first == "cover" else "cover"):
            if op == "cover":
                c = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.06}).value
            else:
                c = kata.edit_connection(c, "end", {"id": "k", "support": "base", "point_ids": ids}).value
            np.testing.assert_allclose(c.part("end").positions, original + total, atol=4e-7)
            delta = np.array([rng.uniform(-0.01, 0.01) for _ in range(3)])
            c = kata.deform(reopen(c, tmp_path), field(["base"], move=delta.tolist())).value
            total += delta
            np.testing.assert_allclose(c.part("end").positions, original + total, atol=4e-7)
        relinked = kata.edit_connection(c, "end", {"id": "k", "support": "tip"})
        np.testing.assert_allclose(relinked.part("end").positions, original + total, atol=4e-7)


def test_layout_followers_keep_their_later_frame(tmp_path: Path) -> None:

    c = kata.body_proportion(chain(), "base", segments(), {"shift_m": {"root": [0.01, 0, 0]}})
    pivot = c.part("tip").positions.mean(axis=0, dtype=float)
    angle = -35
    turn = field(["end", "tip"], at={"center": "tip"}, turn={"axis": [1, 0, 0], "degrees": angle})
    later = kata.deform(c, turn)
    step = later.receipt["selection"]
    delta = np.array([0.005, 0, 0.003])
    moved = kata.deform(later, field(["base"], move=delta.tolist()))
    again = kata.revise(reopen(moved.value, tmp_path), step["driver"], step["step"], {})
    a = np.deg2rad(angle)
    matrix = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    for path in ["end", "tip"]:
        expected = (c.part(path).positions - pivot) @ matrix.T + pivot + delta
        for value in [moved, again]:
            np.testing.assert_allclose(value.part(path).positions, expected, atol=4e-7)


@pytest.mark.parametrize("change", ["remove", "replace", "reinstall"])
def test_change_support_after_two_fields(tmp_path: Path, change: str) -> None:

    c = chain().with_part("pivot", plate(0.1))
    c = link(c, "pivot", "base")
    first = kata.deform(c, field(["tip"], scale=[0.3] * 3, at={"center": "pivot"}))
    second = kata.deform(
        first, field(list(c.parts()), turn={"axis": [0, 0, 1], "degrees": -35}, at={"center": "pivot"})
    )
    source = reopen(second.value, tmp_path)
    if change == "replace":
        result = kata.freeform(
            source, "base", plate(0.002), replace=True, mapping=source.part("base").point_ids.tolist()
        ).value
    else:
        result = source.without_part("base")
        if change == "reinstall":
            base = source.part("base")
            result = result.with_part("base", kata.Part(base.positions, base.indices))
            for path in ["pivot", "end"]:
                result = kata.edit_connection(result, path, {"id": "base", "support": "base"}).value
        for p in result.parts():
            np.testing.assert_allclose(result.part(p).positions, source.part(p).positions, atol=4e-7)
    for candidate in [result, reopen(result, tmp_path)]:
        replay = kata.revise(candidate, "tip", "deform#2", {})
        for p in result.parts():
            np.testing.assert_allclose(replay.part(p).positions, result.part(p).positions, atol=4e-7)


@pytest.mark.parametrize("mode", ["rigid", "soft"])
def test_turn_carries_the_resized_shape(mode: str) -> None:
    c = kata.set_follow(chain(), ["end"], mode)
    scaled = kata.deform(c, field(["end", "tip"], scale=[0.2] * 3))
    turn = field(["base"], turn={"axis": [0, 0, 1], "degrees": 90})
    moved = kata.deform(scaled, turn)
    for path in ["end", "tip"]:
        x, y, z = scaled.part(path).positions.T
        np.testing.assert_allclose(moved.part(path).positions, np.column_stack((-y, x, z)), atol=4e-7)


@pytest.mark.parametrize("selected", [["end"], ["end", "tip"]])
def test_historical_pivot_can_be_a_follower_and_then_be_removed(tmp_path: Path, selected: list[str]) -> None:
    c = link(assembly(), "base", "end")
    placed = kata.deform(c, field(selected, at={"center": "base"}, scale=[0.2] * 3))
    expected = c.part("end").positions * 1.2
    moved = kata.deform(placed, field(["base"], move=[0.05, 0, 0]))
    missing = reopen(moved.value.without_part("base"), tmp_path)
    info = placed.receipt["selection"]
    again = kata.revise(missing, info.get("driver", "end"), info.get("step", "deform#1"), {})
    np.testing.assert_allclose(again.part("end").positions, expected, atol=4e-7)
