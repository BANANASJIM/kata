"""Check edit order across operations that write geometry through different APIs."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_anatomy_chain import chain as anatomy_chain
from tests.test_anatomy_chain import local_fit
from tests.test_body_cover import sample
from tests.test_body_layers import patch
from tests.test_chest_profile import LEFT
from tests.test_connections import reopen
from tests.test_muscle_shape import scene, shape
from tests.test_object_follow import assembly, field, link, plate
from tests.test_object_replay import chain, segments


def same(a: kata.Character, b: kata.Character) -> None:
    for name in a.parts():
        np.testing.assert_allclose(a.part(name).positions, b.part(name).positions, atol=5e-7, err_msg=name)
        np.testing.assert_array_equal(a.part(name).point_ids, b.part(name).point_ids)


def refill(c: kata.Character, step: dict[str, Any], tmp_path: Path) -> None:
    for candidate in [c, reopen(c, tmp_path)]:
        same(c, kata.revise(candidate, step["driver"], step["step"], {}).value)


def turn(c: kata.Character, angle: float) -> tuple[kata.Character, dict[str, Any]]:
    spec = field(list(c.parts()), turn={"axis": [0, 0, 1], "degrees": angle})
    spec["terms"][0]["extent"] = 10
    result = kata.deform(c, spec)
    return result.value, result.receipt["selection"]


def test_layout_after_plain_driver_move(tmp_path: Path) -> None:
    spec = field(["base"], move=[0.001, 0, 0])
    del spec["joints"]
    c = kata.deform(assembly(), spec).value
    layout = kata.body_proportion(c, "base", segments())
    s = layout.receipt["selection"]
    refill(layout.value, s, tmp_path)
    controls = {"shift_m": {"root": [0, 0.005, 0]}}
    changed = kata.revise(layout, s["driver"], s["step"], {"controls": controls}).value
    same(changed, kata.body_proportion(c, "base", segments(), controls).value)
    refill(changed, {"driver": "base", "step": "deform#1"}, tmp_path)
    removed = changed.without_part("end")
    refill(removed, {"driver": "base", "step": "deform#1"}, tmp_path)


def test_cover_after_two_different_turns(tmp_path: Path) -> None:
    c = chain()
    for p, axis, angle in [("end", [1, 0, 0], 60), ("base", [0, 1, 0], 30)]:
        c = kata.deform(c, field([p], turn={"axis": axis, "degrees": angle})).value
    covered = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.3}).value
    same(c, covered)
    refill(covered, {"driver": "base", "step": "deform#1"}, tmp_path)


def test_sculpt_preceding_a_shared_step_is_part_of_its_input(tmp_path: Path) -> None:
    c = kata.sculpt(chain(), "base", "lift", {"grab": [0, 0.009, 0]}, {}).value
    moved = kata.deform(c, field(list(c.parts()), scale=[0.2] * 3))
    np.testing.assert_allclose(moved.part("end").positions, c.part("end").positions * 1.2, atol=1e-7)
    refill(moved.value, moved.receipt["selection"], tmp_path)


@pytest.mark.parametrize("op", ["profile", "shape"])
def test_shape_added_on_turned_supports_keeps_the_skin_gap(op: str, tmp_path: Path) -> None:
    c = scene()
    c = c.with_part("skin", kata.Part(patch(c), [[0, 1, 2]], point_ids=[11, 12, 13]))
    c = kata.body_cover(c, "skin", {"supports": ["muscle"], "reach_m": 0.05, "fat_m": 0.01}).value
    c, step = turn(c, 90)
    if op == "profile":
        profile = {
            "long_axis": [-1, 0, 0],
            "width_axis": [0, 1, 0],
            "fixed": [41, 42, 43, 44, 49, 50, 51, 52],
            "depth_scale": 1.3,
        }
        result = kata.muscle_profile(c, "muscle", profile).value
    else:
        result = kata.muscle_shape(c, "muscle", {**shape(), "width_axis": [0, 1, 0], "depth_scale": 1.3}).value
    tri = result.part("muscle").positions[[6, 10, 7]].astype(float)
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    np.testing.assert_allclose(
        (result.part("skin").positions - tri[0]) @ (normal / np.linalg.norm(normal)), 0.03, atol=1e-6
    )
    refill(result, step, tmp_path)


def change_input(c: kata.Character, op: str, amount: float, angle: float) -> kata.Character:
    if op == "sculpt":
        c = kata.sculpt(c, "skin", "push", {"grab": [0, amount, 0]}, {}).value
    elif op == "layout":
        spec = segments()
        for segment, p in zip(spec["segments"], ["muscle", "skin", "x"], strict=True):
            segment["parts"] = [p]
        c = kata.body_proportion(c, "skin", spec, {"shift_m": {"root": [0, amount, 0]}}).value
    elif op == "chest":
        c = kata.chest_profile(c, "skin", {"left": {**LEFT, "weights": {"lift": 0.5}}}).value
    elif op == "surface":
        c = kata.surface_offset(c, "skin", amount).value
    elif op == "anatomy":
        c = kata.anatomy_register(c, "bone", local_fit(anatomy_chain(0.2))).value
        owner = kata.recipe(c, "bone")["steps"][-1]["step"]
        c = kata.anatomy_follow(c, "skin", "bone", owner, values={"second.pivot.depth": 3}).value
    elif op == "replace":
        q = c.part("skin")
        new = kata.Part(q.positions + np.array([0, amount, 0]), q.indices)
        c = kata.freeform(c, "skin", new, replace=True, mapping=q.point_ids.tolist()).value
    else:
        c, _ = turn(c, angle)
        c = kata.set_follow(c, ["skin"], "rigid").value
    return c


@pytest.mark.parametrize("op", ["sculpt", "layout", "chest", "surface", "anatomy", "replace", "follow"])
def test_later_steps_keep_an_earlier_pivot(tmp_path: Path, op: str) -> None:
    rng = np.random.default_rng(892)
    for _ in range(3):
        c = sample().with_part("x", plate(0.2)).with_part("y", plate(0.3))
        if op == "anatomy":
            tri = kata.Part([[0.2, 0.3, 0], [0.2, 0.2, 0], [0.16, 0.3, 0]], [[0, 1, 2]], point_ids=[7, 4, 5])
            c = c.with_part("bone", tri).with_part("skin", tri)
        if op == "follow":
            c = kata.edit_connection(
                c, "skin", {"id": "edge", "support": "muscle", "point_ids": [10, 11, 12, 13, 14]}
            ).value
        angle = rng.uniform(20, 70)
        amount = rng.uniform(0.001, 0.007)
        source = c
        first = kata.deform(
            c, field(["x", "y"], at={"center": "skin"}, turn={"axis": [1, 0, 0], "degrees": angle}, scale=[0.3] * 3)
        )
        step = first.receipt["selection"]
        c = first.value
        c = change_input(c, op, amount, angle)
        if op not in {"replace", "follow"}:
            np.testing.assert_array_equal(c.part("y").positions, first.part("y").positions)
        refill(c, step, tmp_path)
        adjusted = field(
            ["x", "y"], at={"center": "skin"}, turn={"axis": [1, 0, 0], "degrees": angle / 2}, scale=[0.3] * 3
        )
        revised = kata.revise(c, step["driver"], step["step"], {"field": {"terms": adjusted["terms"]}})
        direct = kata.deform(source, adjusted)
        same(revised.value, change_input(direct.value, op, amount, angle))


def test_return_to_layout_then_revise(tmp_path: Path) -> None:
    plan = kata.body_proportion(assembly(), "base", segments())
    step = plan.receipt["selection"]["step"]

    def adjust(c: kata.Character) -> kata.Character:
        return kata.revise(c, "base", step, {"controls": {"shift_m": {"root": [0, 0.012, 0]}}}).value

    for name in ["base", "end", "tip"]:
        missing = reopen(plan.value.without_part(name), tmp_path)
        restored = missing.with_part(name, plan.part(name))
        same(adjust(plan.value), adjust(reopen(restored, tmp_path)))


@pytest.mark.parametrize("cover", [False, True])
def test_return_to_shared_edit_then_resume(tmp_path: Path, *, cover: bool) -> None:
    rng = np.random.default_rng(334)
    for i in range(8):
        c = assembly()
        c = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03}).value if cover else chain()
        paths = ["base", "end"] + (["tip"] if i % 2 else [])
        op = field(paths, turn={"axis": [0, 0, 1], "degrees": rng.uniform(-70, 70)}, scale=[rng.uniform(-0.2, 0.3)] * 3)
        moved = kata.deform(c, op)
        step = moved.receipt["selection"]
        cut = moved.value.without_part("base")
        if i % 3:
            cut = reopen(cut, tmp_path)
        returned = cut.with_part("base", moved.part("base"))
        resumed = kata.edit_connection(returned, "end", {"cover" if cover else "id": "base", "paused": False}).value
        same(moved.value, resumed)
        refill(resumed, step, tmp_path)
        change = field(paths, move=[0, rng.uniform(0.001, 0.007), 0])
        same(kata.deform(c, change).value, kata.revise(resumed, step["driver"], step["step"], {"field": change}).value)


def test_next_motion_after_losing_explicit_support(tmp_path: Path) -> None:
    c = assembly()
    c = kata.body_cover(c, "tip", {"supports": ["end"], "reach_m": 0.03}).value
    ids = c.part("tip").point_ids.tolist()
    c = kata.edit_connection(c, "tip", {"id": "a", "support": "base", "point_ids": ids[:1]}).value
    c = kata.deform(c, field(["base"], move=[0, 0.01, 0])).value
    cut = reopen(c.without_part("base"), tmp_path)
    later = kata.deform(cut, field(["end"], move=[0, 1e-6, 0]))
    np.testing.assert_allclose(later.part("tip").positions, c.part("tip").positions + np.array([0, 1e-6, 0]), atol=1e-7)


def grid(n: int, y: float, low: float, high: float) -> kata.Part:
    points = [[x, y, z] for x in np.linspace(low, high, n) for z in np.linspace(-0.04, 0.04, n)]
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            faces.extend([[a, a + 1, a + n + 1], [a, a + n + 1, a + n]])
    return kata.Part(points, faces)


def test_cover_after_capturing_another_patch(tmp_path: Path) -> None:
    c = kata.Character().with_part("left", grid(4, -0.002, -0.05, 0.05)).with_part("right", grid(4, 0, 0, 0.05))
    c = c.with_part("sheet", grid(5, 0.005, -0.045, 0.045))
    ids = c.part("sheet").point_ids.tolist()
    a = [ids[i] for i in [5, 10, 17]]
    b = [ids[i] for i in [2, 13, 18]]
    c = kata.edit_connection(c, "sheet", {"id": "a", "support": "left", "point_ids": a}).value
    c = kata.deform(c, field(["left"], move=[0, 0.003, 0.001])).value
    c = kata.edit_connection(c, "sheet", {"id": "b", "support": "right", "point_ids": b}).value
    c = kata.body_cover(c, "sheet", {"supports": ["left"], "reach_m": 0.03}).value
    for name in ("left", "right"):
        later = kata.deform(reopen(c, tmp_path), field([name], move=[0, 0.004, 0]))
        expected = [4 if (i in b) == (name == "right") else 0 for i in ids]
        np.testing.assert_allclose(
            (later.part("sheet").positions - c.part("sheet").positions)[:, 1] * 1000, expected, atol=1e-4
        )


def test_edit_a_sculpt_under_a_shared_turn(tmp_path: Path) -> None:
    def stack(lift: float) -> kata.Character:
        c = kata.sculpt(chain(), "end", "up", {"grab": [0, 0.005, 0]}, {}, scale=lift)
        turned, _ = turn(c.value, 45)
        return kata.sculpt(turned, "end", "out", {"grab": [0.002, 0, 0]}, {}).value

    c = reopen(stack(1), tmp_path)
    assert [row["name"] for row in kata.sculpt_layers(c, "end")] == ["up", "out"]
    same(stack(0.5), kata.sculpt(c, "end", "up", scale=0.5).value)


def test_mixed_tools_keep_turn_after_save(tmp_path: Path) -> None:
    for seed in range(24):
        rng = np.random.default_rng(seed)
        tools = rng.choice(["chest", "layout", "sculpt", "surface", "replace", "follow"], size=4, replace=False)
        c = sample().with_part("x", plate(0.2)).with_part("y", plate(0.3))
        c = kata.edit_connection(
            c, "skin", {"id": "edge", "support": "muscle", "point_ids": [10, 11, 12, 13, 14]}
        ).value
        c, step = turn(c, rng.uniform(15, 45))
        for tool in tools:
            c = change_input(c, tool, rng.uniform(0.001, 0.005), rng.uniform(-20, 20))
        refill(c, step, tmp_path)


@pytest.mark.parametrize(("support", "reader"), [("a", "b"), ("b", "a")])
def test_kept_arrays_after_scale_are_one_step(tmp_path: Path, support: str, reader: str) -> None:
    c = kata.Character().with_part(support, plate()).with_part(reader, plate(y=0.005))
    scaled = kata.deform(link(c, reader, support), field([support, reader], scale=[0.2] * 3))
    offsets = {p: [[0, 0.02, 0]] * len(scaled.part(p).positions) for p in (support, reader)}
    moved = kata.deform(scaled, displacements=offsets)
    assert len(moved.receipt["blocked"]) == 2
    refill(moved.value, scaled.receipt["selection"], tmp_path)


@pytest.mark.parametrize("cover", [False, True])
def test_resume_through_unselected_middle_part(tmp_path: Path, *, cover: bool) -> None:
    c = assembly()
    for support, reader in [("base", "end"), ("end", "tip")]:
        if cover:
            c = kata.body_cover(c, reader, {"supports": [support], "reach_m": 0.03}).value
        else:
            c = link(c, reader, support)
    moved = kata.deform(c, field(["base", "tip"], move=[0, 0.02, 0]))
    turned, _ = turn(moved.value, 30)
    cut = reopen(turned.without_part("base"), tmp_path)
    back = cut.with_part("base", turned.part("base"))
    resumed = kata.edit_connection(back, "end", {"cover" if cover else "id": "base", "paused": False}).value
    same(turned, resumed)
    refill(resumed, moved.receipt["selection"], tmp_path)


@pytest.mark.parametrize("pivot", ["base", "end"])
def test_return_with_scale_pivot_in_chain(tmp_path: Path, pivot: str) -> None:
    c = assembly().with_part("other", plate(0.18))
    c = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03}).value
    scaled = kata.deform(c, field(["base", "other"], at={"center": pivot}, scale=[0.3] * 3))
    cut = reopen(scaled.value.without_part("base"), tmp_path)
    back = cut.with_part("base", scaled.part("base"))
    resumed = kata.edit_connection(back, "end", {"cover": "base", "paused": False}).value
    same(scaled.value, resumed)
    refill(resumed, scaled.receipt["selection"], tmp_path)


def test_resuming_one_branch_leaves_the_other_paused(tmp_path: Path) -> None:
    c = link(link(assembly(), "end", "base"), "tip", "base")
    moved = kata.deform(c, field(["base"], move=[0, 0.02, 0])).value
    cut = reopen(moved.without_part("base"), tmp_path)
    back = cut.with_part("base", moved.part("base"))
    resumed = kata.edit_connection(back, "end", {"id": "base", "paused": False}).value
    same(moved, resumed)


@pytest.mark.parametrize("pause_cover", [True, False])
def test_pause_and_resume_mixed_attachments(tmp_path: Path, *, pause_cover: bool) -> None:
    rng = np.random.default_rng(832)
    for i in range(24):
        source = assembly()
        explicit = rng.choice(source.part("end").point_ids, size=rng.integers(1, 4), replace=False).tolist()

        def shift(tree: kata.Character, support: str, amount: float) -> kata.Character:
            return kata.deform(tree, displacements={support: [[0, amount, 0]] * 4}).value

        c = shift(source, "base", rng.uniform(-0.002, 0.002)) if i % 3 else source
        for attach in (i % 2, 1 - i % 2):
            if attach:
                c = kata.edit_connection(c, "end", {"id": "patch", "support": "tip", "point_ids": explicit}).value
            else:
                c = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03}).value
        key = {"cover": "base"} if pause_cover else {"id": "patch"}
        held, active = ("base", "tip") if pause_cover else ("tip", "base")
        moved = shift(c, held, rng.uniform(0.001, 0.006))
        if i % 4 < 2:
            moved = reopen(moved, tmp_path)
        paused = kata.edit_connection(moved, "end", {**key, "paused": True}).value
        same(moved, paused)
        paused = reopen(paused, tmp_path)
        delta = rng.uniform(0.001, 0.003)
        later = shift(paused, active, delta)
        dy = [(delta if not pause_cover or pid in explicit else 0) for pid in moved.part("end").point_ids]
        np.testing.assert_allclose(later.part("end").positions[:, 1] - moved.part("end").positions[:, 1], dy, atol=1e-7)
        while_paused = shift(later, held, delta)
        np.testing.assert_allclose(while_paused.part("end").positions, later.part("end").positions, atol=1e-7)
        resumed = kata.edit_connection(while_paused, "end", {**key, "paused": False}).value
        same(shift(shift(moved, active, delta), held, delta), resumed)


def test_pause_links_on_same_support_independently(tmp_path: Path) -> None:
    c = kata.body_cover(assembly(), "end", {"supports": ["base"], "reach_m": 0.03}).value
    for name, point in zip(("a", "b"), c.part("end").point_ids.tolist()[:2], strict=True):
        c = kata.edit_connection(c, "end", {"id": name, "support": "tip", "point_ids": [point]}).value
    moved = kata.deform(c, field(["tip"], move=[0, 0.01, 0])).value
    held = moved
    for name in ("a", "b"):
        held = kata.edit_connection(held, "end", {"id": name, "paused": True}).value
        same(moved, held)
    later = kata.deform(reopen(held, tmp_path), field(["tip"], move=[0, 0.002, 0])).value
    for first, second in (("a", "b"), ("b", "a")):
        one = kata.edit_connection(later, "end", {"id": first, "paused": False}).value
        dy = [0.002 if name == first else 0 for name in ("a", "b", "", "")]
        np.testing.assert_allclose(one.part("end").positions[:, 1] - moved.part("end").positions[:, 1], dy, atol=1e-7)
        both = kata.edit_connection(one, "end", {"id": second, "paused": False}).value
        same(kata.deform(moved, field(["tip"], move=[0, 0.002, 0])).value, both)


def test_two_sculpts_separated_by_an_edit_elsewhere(tmp_path: Path) -> None:
    first = kata.sculpt(assembly(), "tip", "lift", {"grab": [0, 0.002, 0]}, {})
    other = kata.deform(first, field(["base", "end"], move=[0, 0, 0.002]))
    second = kata.sculpt(other, "tip", "out", {"grab": [0, 0, 0.003]}, {})
    refill(second.value, other.receipt["selection"], tmp_path)
    fresh = kata.sculpt(assembly(), "tip", "lift", {"grab": [0, 0.001, 0]}, {})
    fresh = kata.deform(fresh, field(["base", "end"], move=[0, 0, 0.002]))
    expected = kata.sculpt(fresh, "tip", "out", {"grab": [0, 0, 0.003]}, {})
    loaded = reopen(second.value, tmp_path)
    steps = kata.recipe(loaded, "tip")["steps"]
    assert [s["replayable"] for s in steps if s["op"] == "sculpt@1"] == [True, True]
    same(kata.sculpt(loaded, "tip", "lift", scale=0.5).value, expected.value)


@pytest.mark.parametrize("motion", [{"turn": {"axis": [0, 0, 1], "degrees": 60}}, {"scale": [0.2] * 3}])
def test_kept_support_writes_after_a_follower_edit(tmp_path: Path, motion: dict[str, Any]) -> None:
    c = chain().with_part("other", plate(0.2))
    first = kata.deform(c, field(["end", "tip"], **motion))
    moved = kata.deform(first, displacements={p: [[0.01, 0, 0]] * 4 for p in ("base", "other")})
    for name in ("end", "tip"):
        np.testing.assert_allclose(
            moved.part(name).positions, first.part(name).positions + np.array([0.01, 0, 0]), atol=1e-7
        )
    refill(moved.value, first.receipt["selection"], tmp_path)


@pytest.mark.parametrize("save", [True, False])
@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize("attached", [True, False])
def test_layout_member_follows_leaver_once(tmp_path: Path, *, save: bool, rotate: bool, attached: bool) -> None:
    c = assembly().with_part("end", plate(0.1, 0.004))
    if attached:
        c = link(c, "end", "base")
    c = link(c, "tip", "end")
    spec = segments()
    plan = kata.body_proportion(c, "base", spec, {"shift_m": {"root": [0.01, 0, 0]}}).value
    if rotate:
        plan, _ = turn(plan, 30)
    spec["segments"][0]["parts"] = []
    out = kata.body_proportion(reopen(plan, tmp_path) if save else plan, "base", spec, regroup=True)
    same(plan, out.value)
    refill(out.value, out.receipt["selection"], tmp_path)
    later = kata.deform(out, field(["base"], move=[0, 0, 0.001]))
    refill(later.value, out.receipt["selection"], tmp_path)


def test_retained_support_writes_after_follower_sculpt(tmp_path: Path) -> None:
    c = kata.sculpt(chain(), "end", "lift", {"grab": [0, 0.002, 0]}, {}).value
    moved = kata.deform(c, displacements={p: [[0.01, 0, 0]] * 4 for p in ("base", "tip")})
    np.testing.assert_allclose(moved.part("end").positions, c.part("end").positions + np.array([0.01, 0, 0]), atol=1e-7)
    turned, step = turn(moved.value, 30)
    refill(turned, step, tmp_path)


def test_revise_new_step_on_former_layout_member(tmp_path: Path) -> None:
    spec = segments()
    layout = kata.body_proportion(chain(), "base", spec)
    scaled = kata.deform(layout, field(["base", "end"], scale=[0.2] * 3))
    spec["segments"][0]["parts"] = []
    out = kata.body_proportion(scaled, "base", spec, regroup=True).value
    moved = kata.deform(reopen(out, tmp_path), field(["end"], move=[0, 0, 0.001]))
    steps = [s["step"] for s in kata.recipe(moved, "end")["steps"]]
    assert len(steps) == len(set(steps))
    refill(moved.value, {"driver": "end", "step": steps[-1]}, tmp_path)


def test_arrays_elsewhere_keep_a_sculpted_follower_in_place(tmp_path: Path) -> None:
    c = kata.sculpt(chain().with_part("other", plate(0.2)), "end", "lift", {"grab": [0, 0.002, 0]}, {})
    moved = kata.deform(c, field(["base", "tip"], move=[0.01, 0, 0]))
    later = kata.deform(moved, displacements={p: [[0, 0, 0.004]] * 4 for p in ("tip", "other")})
    np.testing.assert_allclose(later.part("end").positions, moved.part("end").positions, atol=1e-7)
    refill(later.value, moved.receipt["selection"], tmp_path)
