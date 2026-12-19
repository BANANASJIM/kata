"""A field reads its own start. An object receives a given motion once."""

from itertools import combinations, product
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.synthetic import eye_design, face
from tests.legacy.test_body_proportion import layout
from tests.legacy.test_connections import reopen
from tests.legacy.test_freeform_refresh import SOURCE
from tests.legacy.test_object_follow import assembly, field, link, plate


def move(c: kata.Character, paths: list[str], amount: float) -> kata.Character:
    return kata.deform(c, field(paths, move=[0, amount, 0])).value


def check_shift(start: kata.Character, end: kata.Character, path: str, dy: float) -> None:
    np.testing.assert_allclose(end.part(path).positions, start.part(path).positions + np.array([0, dy, 0]), atol=3e-7)


def chain() -> kata.Character:
    return link(link(assembly(), "end", "base"), "tip", "end")


def segments() -> dict[str, Any]:
    spec = layout()
    for segment, path in zip(spec["segments"], ["end", "base", "tip"], strict=True):
        segment["parts"] = [path]
    return spec


@pytest.mark.parametrize("with_layout", [False, True])
def test_every_pair_of_selections_on_a_chain(tmp_path: Path, *, with_layout: bool) -> None:
    paths = ["base", "end", "tip"]
    source = chain()
    if with_layout:
        source = kata.body_proportion(source, "base", segments()).value
    # For translations, the first selected ancestor determines the shift.
    choices = [list(group) for n in range(1, 4) for group in combinations(paths, n)]
    for first, second in product(choices, repeat=2):
        edit = kata.deform(source, field(first, move=[0, 0.01, 0]))
        result = move(edit.value, second, 0.02)
        for i, p in enumerate(paths):
            ancestors = set(paths[: i + 1])
            shift = (0.01 if ancestors.intersection(first) else 0) + (0.02 if ancestors.intersection(second) else 0)
            check_shift(source, result, p, shift)
        if len(first) > 1 and len(second) > 1:
            q = edit.receipt["selection"]
            again = kata.revise(reopen(result, tmp_path), q["driver"], q["step"], {})
            for p in paths:
                check_shift(result, again.value, p, 0)


@pytest.mark.parametrize("root", ["a", "z"])
@pytest.mark.parametrize("reverse", [True, False])
def test_earlier_pivot_uses_the_input_of_its_own_step(tmp_path: Path, root: str, *, reverse: bool) -> None:
    paths = [root, "b", "c"]
    source = kata.Character()
    for i, p in enumerate(paths):
        source = source.with_part(p, plate(0.03 * i))
    scale = field(paths[1:], at={"center": root}, scale=[0.2] * 3)

    def build(dy: float) -> tuple[kata.Character, dict[str, Any]]:
        start = source if reverse else kata.deform(source, scale).value
        edit = kata.deform(start, field(paths, move=[0, dy, 0]))
        return (kata.deform(edit, scale).value if reverse else edit.value), edit.receipt["selection"]

    both, q = build(0.02)
    for amount in [0.02, 0.03]:
        patch = {"field": {"terms": field(paths, move=[0, amount, 0])["terms"]}}
        revised = kata.revise(reopen(both, tmp_path), q["driver"], q["step"], patch)
        fresh, _ = build(amount)
        for p in paths:
            check_shift(fresh, revised.value, p, 0)


@pytest.mark.parametrize("motion", [{"scale": [0.05] * 3}, {"turn": {"axis": [1, 0, 0], "degrees": 30}}])
@pytest.mark.parametrize("with_layout", [True, False])
def test_later_motion_is_in_world_coordinates(tmp_path: Path, motion: dict[str, Any], *, with_layout: bool) -> None:
    start = kata.body_proportion(chain(), "base", segments()).value if with_layout else chain()
    first = kata.deform(start, field(["base", "end", "tip"], **motion))
    second = move(reopen(first.value, tmp_path), ["base", "end"], 0.005)
    for p in second.parts():
        check_shift(first.value, second, p, 0.005)


@pytest.mark.parametrize("attach_last", [True, False])
def test_leave_layout_with_a_later_shared_step(tmp_path: Path, *, attach_last: bool) -> None:
    source = assembly() if attach_last else link(assembly(), "end", "base")
    spec = segments()
    plan = kata.body_proportion(source, "base", spec, {"shift_m": {"root": [0.02, 0, 0]}}).value
    if attach_last:
        plan = link(plan, "end", "base")
    current = kata.deform(plan, field(["base", "end"], scale=[0.2] * 3)).value
    spec["segments"][0]["parts"] = []
    released = kata.body_proportion(reopen(current, tmp_path), "base", spec, regroup=True)
    check_shift(current, released.value, "end", 0)
    revised = kata.revise(released, "base", released.receipt["selection"]["step"], {})
    check_shift(current, revised.value, "end", 0)


@pytest.mark.parametrize("link_first", [True, False])
@pytest.mark.parametrize("support", ["base", "end"])
@pytest.mark.parametrize("mode", ["soft", "rigid", "translate"])
def test_partial_link_and_cover_start_from_one_mesh(
    tmp_path: Path, mode: str, support: str, *, link_first: bool
) -> None:
    c = link(assembly(), "end", "base")
    ids = c.part("tip").point_ids.tolist()[:2]
    for explicit in [link_first, not link_first]:
        if explicit:
            c = kata.edit_connection(c, "tip", {"id": "root", "support": "base", "point_ids": ids}).value
        else:
            c = kata.body_cover(c, "tip", {"supports": [support], "reach_m": 0.03}).value
    source = kata.set_follow(c, ["tip"], mode).value
    moved = kata.deform(reopen(source, tmp_path), field(["base"], move=[0, 0.02, 0]))
    check_shift(source, moved.value, "tip", 0.02)
    assert any("2 shared points" in warning for warning in moved.receipt.warnings)


def test_removed_support_does_not_reappear_through_an_intermediate(tmp_path: Path) -> None:
    moved = move(chain(), ["base", "tip"], 0.02)
    kept = reopen(moved.without_part("base"), tmp_path)
    check_shift(moved, move(kept, ["end"], 0.001), "tip", 0.001)
    group = kata.connections(kept, "tip")["groups"][0]
    patch = {"field": {"terms": field(["tip"], move=[0, 0.03, 0])["terms"]}}
    revised = kata.revise(kept, group["driver"], group["step"], patch)
    check_shift(moved, revised.value, "tip", 0.01)


def test_copied_members_and_replaced_driver() -> None:
    source = assembly()
    one = move(source, ["base", "end"], 0.02)
    two = move(source, ["base", "tip"], 0.05)
    mixed = one.with_part("tip", two.part("tip"))
    revised = kata.revise(mixed, "base", "deform#1", {"field": {"terms": field(["base"], move=[0, 0.021, 0])["terms"]}})
    check_shift(two, revised.value, "tip", 0)
    assert "end" not in mixed.with_part("base", plate()).without_part("end").parts()
    assert not kata.Character().with_part("end", one.part("end")).without_part("end").parts()


@pytest.mark.parametrize("control", [False, True])
def test_generated_layers_refill_after_reload(tmp_path: Path, *, control: bool) -> None:
    start = kata.eye_layers(face(), design=eye_design()).value
    scaled = kata.deform(start, {**field(list(start.parts()), scale=[0.05] * 3), "rigid": []})
    q = scaled.receipt["selection"]
    edited = kata.deform(scaled, controls={"eye_size": 0.1}).value if control else scaled.value
    revised = kata.revise(reopen(edited, tmp_path), q["driver"], q["step"], {})
    for p in start.parts():
        check_shift(edited, revised.value, p, 0)


def test_refresh_from_visible_support_absorbs_the_common_field() -> None:
    source = kata.freeform(assembly(), "cloth", plate(y=0.01), source={**SOURCE, "reads": ["base"]}).value
    grouped = move(source, ["base", "cloth"], 0.02)
    body = move(grouped, ["base"], 0.001)
    result = kata.freeform(body, "cloth", plate(y=0.031))
    check_shift(source, result.value, "cloth", 0.021)
    assert any("current inputs" in w for w in result.receipt.warnings)


def test_fixed_layer_and_unknown_part_are_input_errors() -> None:
    with pytest.raises(kata.KataError, match="no part"):
        kata.set_follow(assembly(), ["typo"], "rigid")
    c = kata.layer_bind(chain().with_part("liner", plate(0.5)), "liner", {"driver": "base"})
    with pytest.raises(kata.KataError, match="fixed"):
        kata.deform(c, {**field(["end", "liner"], move=[0, 0.02, 0]), "fixed": ["tip"]})


def test_unbound_cover_points_have_no_vote_in_a_rigid_fit() -> None:
    c = assembly().with_part("cap", plate(0.05, 0.005))
    bound = kata.body_cover(c, "cap", {"supports": ["base"], "reach_m": 0.01})
    assert bound.receipt["cover"]["bound"] == 2
    rigid = kata.set_follow(bound, ["cap"], "rigid").value
    check_shift(rigid, move(rigid, ["base"], 0.02), "cap", 0.02)


def test_fitted_part_shares_one_translation_with_its_input(tmp_path: Path) -> None:
    c = kata.Character()
    for p, y in [("base", 0), ("cloth", 0.1)]:
        m = plate(y=y)
        c = c.with_part(p, kata.Part(m.positions, m.indices, regions={"all": [0, 1]}))
    fit = {
        "body": {"part": "base"},
        "align": [[{"region": ["cloth", "all"]}, {"mix": [[{"region": ["base", "all"]}, 1]]}]],
        "solve": {"steps": 0},
    }
    start = kata.garment_fit(c, "cloth", fit).value
    group = kata.deform(start, field(["base", "cloth"], move=[0, 0.02, 0]))
    q = group.receipt["selection"]
    again = kata.revise(reopen(group.value, tmp_path), q["driver"], q["step"], {})
    check_shift(start, again.value, "cloth", 0.02)
    check_shift(start, move(again.value, ["base"], 0.001), "cloth", 0.021)


def test_selected_motion_and_stopped_connections_are_distinct() -> None:
    source = link(assembly(), "end", "base")
    paused = kata.edit_connection(source, "end", {"id": "base", "paused": True}).value
    frozen = kata.revise(source, "end", "edit_connection#1", {}, freeze=True).value
    for c, state in [(paused, "paused"), (frozen, "frozen"), (source.without_part("base"), "missing")]:
        result = kata.deform(c, field(["tip"], move=[0, 0.01, 0]))
        selection = result.receipt["selection"]
        assert selection["moved"] == ["tip"]
        assert selection["inactive"]["end"][0]["state"] == state
    still = kata.deform(source, field(["base", "end"], at={"point": [2, 2, 2]}, extent=0.01, move=[0, 0.01, 0]))
    assert still.receipt["selection"]["moved"] == []


@pytest.mark.parametrize(("a", "b"), [("base", "end"), ("end", "base")])
def test_link_direction_after_group_is_independent_of_owner(tmp_path: Path, a: str, b: str) -> None:
    group = move(assembly(), ["base", "end"], 0.02)
    connected = link(group, a, b)
    revised = kata.revise(reopen(connected, tmp_path), "base", "deform#1", {}).value
    check_shift(group, revised, a, 0)
    check_shift(group, move(revised, [b], 0.001), a, 0.001)


def test_pin_between_overlapping_groups_does_not_restore_an_earlier_move() -> None:
    start = chain().with_part("outer", plate(y=0.015))
    start = link(start, "outer", "tip")
    first = move(start, ["base", "end", "outer"], 0.02)
    second = kata.deform(first, {**field(["end", "tip"], move=[0, 0.003, 0]), "fixed": ["base"]})
    check_shift(start, second.value, "base", 0.02)
    for p in ["end", "tip", "outer"]:
        check_shift(start, second.value, p, 0.023)


def test_two_routes_measure_final_cover_error() -> None:
    c = link(link(assembly(), "end", "base"), "tip", "base")
    c = kata.body_cover(c, "tip", {"supports": ["end"], "reach_m": 0.03}).value
    c = kata.set_follow(c, ["tip"], "rigid").value
    group = move(c, ["base"], 0.02)
    competing = kata.deform(group, field(["end"], move=[0, 0.003, 0]))
    check_shift(group, competing.value, "tip", 0)
    notes = competing.receipt["replay"]["notes"]
    assert notes["tip:body_cover#2"]["miss_m"]["body_cover"] == pytest.approx(0.003, abs=1e-7)
    assert notes["tip:edit_connection#1"]["miss_m"]["base"] < 1e-7


def test_removed_intermediate_also_holds_inherited_motion(tmp_path: Path) -> None:
    source = chain().with_part("outer", plate(y=0.015))
    source = link(source, "outer", "tip")
    first = move(source, ["base", "outer"], 0.02)
    held = reopen(first.without_part("end"), tmp_path)
    check_shift(first, move(held, ["tip"], 0.001), "outer", 0.001)
    again = kata.revise(held, "base", "deform#1", {}).value
    check_shift(first, again, "outer", 0)
    check_shift(first, again, "tip", 0)


@pytest.mark.parametrize("link_first", [False, True])
def test_paused_cover_keeps_combined_placement_in_either_order(tmp_path: Path, *, link_first: bool) -> None:
    c = assembly()
    for explicit in [link_first, not link_first]:
        if explicit:
            c = link(c, "end", "base")
        else:
            c = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03}).value
    moved = move(c, ["base"], 0.02)
    held = reopen(moved, tmp_path).without_part("base")
    for mode in ["soft", "rigid"]:
        check_shift(moved, kata.set_follow(held, ["end"], mode).value, "end", 0)


def test_local_offset_after_removal_also_reaches_former_group_members(tmp_path: Path) -> None:
    source = link(chain().with_part("outer", plate(y=0.015)), "outer", "tip")
    first = move(source, ["base", "tip"], 0.005)
    second = move(first, list(source.parts()), 0.009)
    held = reopen(second.without_part("base"), tmp_path)
    group = kata.connections(held, "outer")["groups"][0]
    again = kata.revise(held, group["driver"], group["step"], {}).value
    for p in held.parts():
        check_shift(second, again, p, 0)
