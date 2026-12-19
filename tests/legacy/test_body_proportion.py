"""Joint edits drive a connected chain, including edits already authored above the skin."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_body_layers import layers, patch

if TYPE_CHECKING:
    from pathlib import Path

STEP = "body_proportion#1"


def layout() -> dict[str, Any]:
    return {
        "landmarks": {"root": [0, 0, 0], "end": [0, 2, 0], "tip": [0, 3, 0], "other": [0, -1, 0]},
        "segments": [
            {"name": "cap", "axis": ["end", "tip"], "side": [1, 0, 0], "kind": "rigid", "parts": ["upper"]},
            {"name": "bar", "axis": ["root", "end"], "side": [1, 0, 0], "kind": "long", "parts": ["lower"]},
            {"name": "branch", "axis": ["root", "other"], "side": [1, 0, 0], "kind": "rigid", "parts": ["spare"]},
        ],
        "ends": 0.125,
    }


def test_reopen_revise_one_bone_replays_the_chain_and_resets_exactly(tmp_path: Path) -> None:
    rest = layers()
    bound = kata.body_proportion(rest, "lower", layout())
    assert bound.receipt["proportion"]["joints_m"] == layout()["landmarks"]
    for path in rest.parts():
        np.testing.assert_array_equal(bound.part(path).positions, rest.part(path).positions)
    assert kata.recipe(bound, "upper")["steps"][-1]["reads"] == ["lower"]
    assert kata.recipe(bound, "upper")["steps"][-1]["params"] == {}
    bound.save(tmp_path / "linked.kata")
    opened, _ = kata.load(tmp_path / "linked.kata")
    change = {"controls": {"length_scale": {"bar": 1.125}}}
    plan = kata.revise(opened, "lower", STEP, change, dry_run=True)
    preview = kata.revise(opened, "lower", STEP, change, dry_run="exact")
    assert not kata.diff(plan, opened).changed
    assert not kata.diff(preview, opened).changed
    edited = kata.revise(opened, "lower", STEP, change)
    replay = edited.receipt["replay"]
    assert replay == preview.receipt["replay"]
    assert replay["rebuilt"] == plan.receipt["impact"]["would_rebuild"]
    assert replay["notes"][f"lower:{STEP}"]["lengths_m"]["bar"] == pytest.approx(2.25)
    np.testing.assert_array_equal(edited.part("lower").positions, rest.part("lower").positions)
    np.testing.assert_array_equal(edited.part("spare").positions, rest.part("spare").positions)
    np.testing.assert_array_equal(edited.part("upper").positions, rest.part("upper").positions + np.array([0, 0.25, 0]))
    np.testing.assert_array_equal(edited.part("muscle").positions[:4], rest.part("muscle").positions[:4])
    np.testing.assert_allclose(
        edited.part("muscle").positions[8:], rest.part("muscle").positions[8:] + np.array([0, 0.25, 0])
    )
    np.testing.assert_allclose(edited.part("skin").positions, patch(edited.value), atol=1e-6)
    reset = kata.revise(edited, "lower", STEP, {"controls": {"length_scale": {"bar": None}}})
    for path in rest.parts():
        np.testing.assert_array_equal(reset.part(path).positions, rest.part(path).positions)


def test_driver_can_be_a_child_and_local_edits_are_preserved(tmp_path: Path) -> None:
    ch = layers()
    full = kata.revise(ch, "muscle", "muscle_shape#1", {"shape": {"depth_scale": 1.08}})
    padded = kata.revise(full, "skin", "body_cover#1", {"settings": {"fat_m": 0.012}})
    linked = kata.body_proportion(padded, "upper", layout())
    skin = linked.part("skin")
    points = skin.positions.copy()
    points[0, 1] += 0.003
    manual = linked.value.with_part("skin", skin.replace(positions=points))
    manual.save(tmp_path / "manual.kata")
    opened, _ = kata.load(tmp_path / "manual.kata")
    moved = kata.revise(opened, "upper", STEP, {"controls": {"length_scale": {"bar": 1.125}}})
    assert moved.part("muscle").positions[6, 2] == pytest.approx(0.27)
    delta = moved.part("skin").positions - patch(moved.value, 0.032)
    np.testing.assert_allclose(delta[1:], 0, atol=1e-6)
    assert np.linalg.norm(delta[0]) == pytest.approx(0.003, abs=1e-6)
    assert moved.receipt["orphans"] == 0
    thin = kata.revise(moved, "muscle", "muscle_shape#1", {"shape": {"depth_scale": 0.9}})
    smooth = kata.revise(thin, "skin", "body_cover#1", {"settings": {"fat_m": 0.02}})
    for part in ("upper", "lower", "spare"):
        np.testing.assert_array_equal(smooth.part(part).positions, moved.part(part).positions)
    np.testing.assert_array_equal(smooth.part("muscle").positions, thin.part("muscle").positions)


@pytest.mark.parametrize("path", ["lower", "upper"])
@pytest.mark.parametrize("dry_run", [True, False, "exact"])
def test_cannot_freeze_one_member_of_a_connected_edit(path: str, *, dry_run: bool | str) -> None:
    ch = kata.body_proportion(layers(), "lower", layout())
    with pytest.raises(kata.KataError, match="Cannot freeze a body_proportion member"):
        kata.revise(ch, path, STEP, {}, freeze=True, dry_run=dry_run)
    with pytest.raises(kata.KataError, match="Cannot freeze a body_proportion member"):
        kata.revise(ch, path, STEP, {}, freeze={"ids": [0]}, dry_run=dry_run)


def test_twist_rotates_a_surface_while_the_axis_stays_fixed() -> None:
    ch = layers()
    spec = layout()
    spec["segments"][1]["twist"] = ["d1", "d0"]
    spec["landmarks"].update(d0=[0, 2, 0], d1=[1, 2, 0])
    bar = kata.Part([[1, 0, 0], [1, 2, 0], [0, 2, 1]], [[0, 1, 2]])
    ch = ch.with_part("shaft", bar)
    spec["segments"][1]["parts"] = ["shaft"]
    edit = kata.body_proportion(ch, "shaft", spec, {"targets_m": {"d1": [0, 2, -1]}})
    np.testing.assert_allclose(edit.part("shaft").positions, [[1, 0, 0], [0, 2, -1], [1, 2, 0]], atol=1e-6)
    assert edit.receipt["proportion"]["joints_m"]["end"] == [0, 2, 0]
    with pytest.raises(kata.KataError, match="twist landmarks"):
        kata.body_proportion(ch, "shaft", spec, {"targets_m": {"d1": [0, 3, 0]}})
    spec["landmarks"]["d1"] = [0, 3, 0]
    with pytest.raises(kata.KataError, match="twist landmarks"):
        kata.body_proportion(ch, "shaft", spec, {"targets_m": {"d1": [1, 2, 0]}})


def test_only_driver_settings_are_editable_and_membership_is_stable() -> None:
    ch = layers()
    spec = layout()
    with pytest.raises(kata.KataError, match="include driver"):
        kata.body_proportion(ch, "muscle", spec)
    bound = kata.body_proportion(ch, "lower", spec)
    with pytest.raises(kata.KataError, match="revise body_proportion controls on lower"):
        kata.revise(bound, "upper", STEP, {"controls": {"shift_m": {"root": [0, 1, 0]}}})
    with pytest.raises(kata.KataError, match="already has body_proportion"):
        kata.body_proportion(bound, "lower", spec)
    with pytest.raises(kata.KataError, match="rigid segment"):
        kata.revise(bound, "lower", STEP, {"controls": {"length_scale": {"cap": 1.25}}})
    spec["segments"].pop()
    with pytest.raises(kata.KataError, match="keep the original bone paths"):
        kata.revise(bound, "lower", STEP, {"layout": spec})


@pytest.mark.parametrize(
    ("axis", "side", "twist", "target", "message"),
    [
        ([1, 1, 0], [1, 1, 0], None, None, "side"),
        ([0, 1, 0], [1, 1, 0], None, [1, 1, 0], "side"),
        ([1, 1, 1], [1, 0, 0], [1, 1, 1], [1, 0, 0], "twist"),
        ([1, 3, 3], [1, 0, 0], [1, 0, 0], [1, 3, 3], "twist"),
    ],
)
def test_oblique_collinearity_rejected_in_either_frame(
    axis: list[int], side: list[int], twist: list[int] | None, target: list[int] | None, message: str
) -> None:
    ch = kata.Character().with_part("bone", kata.Part(np.eye(3), [[0, 1, 2]]))
    seg: dict[str, Any] = {
        "name": "axis",
        "axis": ["r", "e"],
        "side": side,
        "parts": ["bone"],
        "kind": "long" if target else "rigid",
    }
    marks = {"r": [0, 0, 0], "e": axis}
    if twist:
        marks["x"] = twist
        seg["twist"] = ["x", "r"]
    controls = {"targets_m": {"x" if twist else "e": target}} if target else {"shift_m": {"r": [0.01, 0, 0]}}
    spec = {"landmarks": marks, "segments": [seg], "ends": 0.1}
    with pytest.raises(kata.KataError, match=message):
        kata.body_proportion(ch, "bone", spec, controls)


def test_oblique_rigid_translation_preserves_area_and_orientation() -> None:
    ch = kata.Character().with_part("bone", kata.Part(np.eye(3), [[0, 1, 2]]))
    spec = {
        "landmarks": {"r": [0, 0, 0], "e": [1, 1, 0]},
        "segments": [{"name": "axis", "axis": ["r", "e"], "side": [0, 0, 1], "parts": ["bone"], "kind": "rigid"}],
        "ends": 0.1,
    }
    edit = kata.body_proportion(ch, "bone", spec, {"shift_m": {"r": [0.01, 0, 0]}})
    pts = edit.part("bone").positions
    np.testing.assert_allclose(pts, np.eye(3) + np.array([0.01, 0, 0]), atol=1e-7)
    np.testing.assert_allclose(np.cross(pts[1] - pts[0], pts[2] - pts[0]), np.ones(3))


@pytest.mark.parametrize("dry_run", [False, True, "exact"])
def test_same_name_replacement_and_rebinding_break_the_link(*, dry_run: bool | str) -> None:
    ch = layers()
    linked = kata.body_proportion(ch, "lower", layout()).value
    foreign = kata.body_proportion(ch, "spare", layout())
    for original in (ch, foreign.value):
        broken = linked.with_part("upper", original.part("upper"))
        with pytest.raises(kata.KataError, match=r"upper.*binding.*lower.*Restore"):
            kata.revise(broken, "lower", STEP, {"controls": {"length_scale": {"bar": 1.1}}}, dry_run=dry_run)


def test_replay_ignores_an_unchanged_branch_but_tracks_a_stationary_driver(tmp_path: Path) -> None:
    ch = layers()
    start = kata.body_proportion(ch, "spare", layout())
    assert start.receipt["replay"]["rebuilt"] == []
    start.save(tmp_path / "group.kata")
    opened, _ = kata.load(tmp_path / "group.kata")
    change = {"controls": {"length_scale": {"bar": 1.125}}}
    plan = kata.revise(opened, "spare", STEP, change, dry_run=True)
    preview = kata.revise(opened, "spare", STEP, change, dry_run="exact")
    longer = kata.revise(opened, "spare", STEP, change)
    actual = longer.receipt["replay"]
    assert actual == preview.receipt["replay"]
    assert actual["rebuilt"] == plan.receipt["impact"]["would_rebuild"]
    assert f"spare:{STEP}" not in actual["rebuilt"]
    assert f"upper:{STEP}" in actual["rebuilt"]
    assert actual["notes"][f"spare:{STEP}"]["joints_m"]["tip"] == [0, 3.25, 0]
    np.testing.assert_array_equal(longer.part("spare").positions, ch.part("spare").positions)
    np.testing.assert_array_equal(longer.part("upper").positions[:, 1], 2.25)
    np.testing.assert_allclose(longer.part("skin").positions, patch(longer.value), atol=1e-6)
    assert kata.revise(longer, "spare", STEP, change).receipt["replay"]["rebuilt"] == []
    longer.save(tmp_path / "longer.kata")
    reloaded, _ = kata.load(tmp_path / "longer.kata")
    back = kata.revise(reloaded, "spare", STEP, {"controls": None})
    for path in ch.parts():
        np.testing.assert_array_equal(back.part(path).positions, ch.part(path).positions)


def test_only_a_sibling_moves_and_the_drivers_readers_do_not_run() -> None:
    ch = layers()
    linked = kata.body_proportion(ch, "lower", layout())
    change = {"controls": {"targets_m": {"other": [0, 0, 1]}}}
    rotated = kata.revise(linked, "lower", STEP, change)
    assert rotated.receipt["replay"]["rebuilt"] == [f"spare:{STEP}"]
    for name in ("lower", "upper", "muscle", "skin"):
        np.testing.assert_array_equal(rotated.part(name).positions, ch.part(name).positions)
    assert not np.array_equal(rotated.part("spare").positions, ch.part("spare").positions)


def mounted_layout() -> dict[str, Any]:
    return {
        "landmarks": {"base": [0, 0, 0], "end": [0, 2, 0], "socket": [1, 2, 1], "tip": [2, 2, 1]},
        "segments": [
            {"name": "branch", "axis": ["socket", "tip"], "side": [0, 1, 0], "kind": "rigid", "parts": ["branch"]},
            {"name": "offset", "axis": ["end", "socket"], "side": [0, 1, 0], "kind": "rigid", "parts": []},
            {"name": "bar", "axis": ["base", "end"], "side": [0, 0, 1], "kind": "long", "parts": ["bar"]},
        ],
        "ends": 0.125,
        "mounts": {"socket": "bar"},
    }


def mounted_body() -> kata.Character:
    body = kata.Character().with_part("bar", kata.Part([[1, 0, 1], [2, 1, 1], [1, 2, 1]], [[0, 1, 2]]))
    return body.with_part("branch", kata.Part([[1, 2, 1], [2, 2, 1], [1, 3, 1]], [[0, 1, 2]]))


def test_sections_follow_rest_stations_and_carry_mounted_joints_across_reopen(tmp_path: Path) -> None:
    rest = mounted_body()
    base = kata.body_proportion(rest, "branch", mounted_layout())
    shape = {"controls": {"profiles": {"bar": {"width": [[0, 1.5], [0.5, 1], [1, 1]]}}}}
    plan = kata.revise(base, "branch", STEP, shape, dry_run=True)
    assert plan.receipt["impact"]["would_rebuild"] == [f"bar:{STEP}"]
    wide = kata.revise(base, "branch", STEP, shape)
    np.testing.assert_array_equal(wide.part("bar").positions, [[1.5, 0, 1], [2, 1, 1], [1, 2, 1]])
    np.testing.assert_array_equal(wide.part("branch").positions, rest.part("branch").positions)
    wide.save(tmp_path / "wide.kata")
    opened, _ = kata.load(tmp_path / "wide.kata")
    deep = kata.revise(opened, "branch", STEP, {"controls": {"profiles": {"bar": {"depth": 0.5}}}})
    tall = kata.revise(deep, "branch", STEP, {"controls": {"length_scale": {"bar": 1.25}}})
    np.testing.assert_array_equal(tall.part("bar").positions, [[1.5, 0, 0.5], [2, 1.25, 0.5], [1, 2.5, 0.5]])
    np.testing.assert_array_equal(
        tall.part("branch").positions, rest.part("branch").positions + np.array([0, 0.5, -0.5])
    )
    notes = tall.receipt["replay"]["notes"][f"branch:{STEP}"]
    assert notes["joints_m"]["socket"] == [1, 2.5, 0.5]
    assert notes["lengths_m"]["branch"] == pytest.approx(1)
    reset = kata.revise(tall, "branch", STEP, {"controls": {"profiles": None, "length_scale": None}})
    for name in ("bar", "branch"):
        np.testing.assert_array_equal(reset.part(name).positions, rest.part(name).positions)


def test_roll_rotates_both_caps_rigidly_and_moves_an_offset_joint() -> None:
    ch = mounted_body()
    layout_data = mounted_layout()
    rotated = kata.body_proportion(ch, "bar", layout_data, {"roll_deg": {"bar": 90, "branch": 90}})
    np.testing.assert_allclose(rotated.part("bar").positions, [[1, 0, -1], [1, 1, -2], [1, 2, -1]], atol=1e-6)
    np.testing.assert_allclose(rotated.part("branch").positions, [[1, 2, -1], [2, 2, -1], [1, 2, 0]], atol=1e-6)
    np.testing.assert_allclose(rotated.receipt["proportion"]["joints_m"]["socket"], [1, 2, -1], atol=1e-6)
    layout_data["landmarks"].update(d0=[0, 2, 0], d1=[1, 2, 0])
    layout_data["segments"][2]["twist"] = ["d1", "d0"]
    gradual = kata.body_proportion(ch, "bar", layout_data, {"targets_m": {"d1": [0, 2, -1]}})
    np.testing.assert_array_equal(gradual.part("bar").positions[0], ch.part("bar").positions[0])
    np.testing.assert_allclose(gradual.part("bar").positions[2], rotated.part("bar").positions[2], atol=1e-6)
    turn = kata.body_proportion(ch, "bar", layout_data, {"roll_deg": {"bar": 360}})
    np.testing.assert_array_equal(turn.part("bar").positions, ch.part("bar").positions)


@pytest.mark.parametrize(
    ("controls", "error"),
    [
        ({"roll_deg": {"missing": 90}}, "known segment"),
        ({"profiles": {"branch": {"width": 1.2}}}, "long segment"),
        ({"profiles": {"bar": {"depth": 0}}}, "positive scales"),
        ({"profiles": {"bar": {"width": [[0, 1], [0, 2]]}}}, "strictly increasing"),
        ({"profiles": {"bar": {"width": [[0, 1], [1.2, 1]]}}}, "stations"),
        ({"targets_m": {"socket": [2, 1, 0]}}, "mount socket"),
        ({"length_scale": {"offset": 1.1}}, "mount socket"),
    ],
)
def test_invalid_section_or_mount_overrides_fail(controls: dict[str, Any], error: str) -> None:
    with pytest.raises(kata.KataError, match=error):
        kata.body_proportion(mounted_body(), "bar", mounted_layout(), controls)


def test_long_bridge_between_mounts_uses_both_endpoints_and_keeps_length_control() -> None:
    ch = mounted_body()
    data = mounted_layout()
    data["mounts"]["tip"] = "bar"
    data["segments"][0]["kind"] = "long"
    wide = kata.body_proportion(ch, "branch", data, {"profiles": {"bar": {"width": 1.25}}})
    np.testing.assert_array_equal(wide.part("branch").positions, [[1.25, 2, 1], [2.5, 2, 1], [1.25, 3, 1]])
    long = kata.revise(wide, "branch", STEP, {"controls": {"length_scale": {"branch": 1.2}}})
    np.testing.assert_array_equal(long.part("branch").positions, [[1.25, 2, 1], [2.75, 2, 1], [1.25, 3, 1]])
    np.testing.assert_array_equal(long.part("bar").positions, wide.part("bar").positions)
    data["segments"][0]["kind"] = "rigid"
    with pytest.raises(kata.KataError, match="rigid segment"):
        kata.body_proportion(ch, "branch", data, {"profiles": {"bar": {"width": 1.25}}})


def test_local_profile_does_not_replay_a_stationary_part_on_the_same_segment(tmp_path: Path) -> None:
    data = mounted_layout()
    data["segments"][2]["parts"].append("upper")
    ch = mounted_body().with_part("upper", kata.Part(np.array([[1, 2, 1], [1, 2, 2], [0, 1.5, 0]]), [[0, 1, 2]]))
    base = kata.body_proportion(ch, "upper", data)
    base.save(tmp_path / "subsections.kata")
    opened, _ = kata.load(tmp_path / "subsections.kata")
    shape = {"controls": {"profiles": {"bar": {"width": [[0, 1.2], [0.5, 1], [1, 1]]}}}}
    edit = kata.revise(opened, "upper", STEP, shape)
    assert edit.receipt["replay"]["rebuilt"] == [f"bar:{STEP}"]
    np.testing.assert_array_equal(edit.part("upper").positions, ch.part("upper").positions)
    np.testing.assert_allclose(edit.part("bar").positions[0], [1.2, 0, 1])


@pytest.mark.parametrize("driver", ["lower", "spare"])
@pytest.mark.parametrize("bridge", [True, False])
@pytest.mark.parametrize("link_first", [True, False])
def test_linked_members_inherit_a_shared_shift_once(
    tmp_path: Path, driver: str, *, bridge: bool, link_first: bool
) -> None:
    rest = layers()
    ids = rest.part("upper").point_ids.tolist()
    support = "bridge" if bridge else "lower"
    if bridge:
        rest = rest.with_part("bridge", rest.part("upper"))
        rest = kata.edit_connection(rest, "bridge", {"id": "bar", "support": "lower", "point_ids": ids}).value
    link = {"id": "rim", "support": support, "point_ids": ids}
    before = kata.edit_connection(rest, "upper", link)
    if link_first:
        bound = kata.body_proportion(before, driver, layout())
    else:
        bound = kata.edit_connection(kata.body_proportion(rest, driver, layout()), "upper", link)
    controls = {"shift_m": {"root": [0.1, 0, 0]}}
    direct = kata.body_proportion(before, driver, layout(), controls)
    change = {"controls": controls}
    path = tmp_path / "shared.kata"
    bound.save(path)
    opened, _ = kata.load(path)
    preview = kata.revise(opened, driver, STEP, change, dry_run="exact")
    assert not kata.diff(preview, opened).changed
    edited = kata.revise(opened, driver, STEP, change)
    assert preview.receipt["replay"] == edited.receipt["replay"]
    for name in rest.parts():
        np.testing.assert_allclose(edited.part(name).positions, direct.part(name).positions, atol=1e-6)
        np.testing.assert_allclose(
            edited.part(name).positions, rest.part(name).positions + np.array([0.1, 0, 0]), atol=1e-6
        )
    edited.save(path)
    shifted, _ = kata.load(path)
    unchanged = kata.revise(shifted, driver, STEP, change)
    assert not unchanged.receipt["replay"]["rebuilt"]
    local = kata.deform(shifted, displacements={"lower": [[0, 0, 0.025]] * 3})
    np.testing.assert_allclose(
        local.part("upper").positions, rest.part("upper").positions + np.array([0.1, 0, 0.025]), atol=1e-6
    )
    np.testing.assert_array_equal(local.part("spare").positions, shifted.part("spare").positions)
    reset = kata.revise(local, driver, STEP, {"controls": None})
    np.testing.assert_allclose(
        reset.part("upper").positions, rest.part("upper").positions + np.array([0, 0, 0.025]), atol=1e-6
    )


def shifted_corner(*, bridge: bool = False) -> tuple[kata.Edit, dict[str, Any]]:
    rest = layers().without_part("skin").without_part("muscle")
    if bridge:
        rest = rest.with_part("bridge", rest.part("lower"))
        link = {"id": "rim", "support": "lower", "point_ids": rest.part("bridge").point_ids.tolist()}
        rest = kata.edit_connection(rest, "bridge", link).value
    shifted = kata.body_proportion(rest, "lower", layout(), {"shift_m": {"root": [0.1, 0, 0]}})
    link = {
        "id": "corner",
        "support": "bridge" if bridge else "lower",
        "point_ids": shifted.part("upper").point_ids[:1].tolist(),
        "support_ids": [shifted.part("lower").point_ids.tolist()],
        "bary": [[1, 0, 0]],
    }
    return shifted, link


def test_new_link_uses_the_current_position_of_a_shifted_group(tmp_path: Path) -> None:
    shifted, link = shifted_corner()
    edited = kata.edit_connection(shifted, "upper", link)
    np.testing.assert_allclose(edited.part("upper").positions[0], edited.part("lower").positions[0], atol=1e-6)
    path = tmp_path / "linked.kata"
    edited.save(path)
    opened, _ = kata.load(path)
    again = kata.revise(opened, "lower", STEP, {"controls": {"shift_m": {"root": [0.2, 0, 0]}}})
    np.testing.assert_allclose(again.part("upper").positions[0], again.part("lower").positions[0], atol=1e-6)
    assert not again.receipt["warnings"]


@pytest.mark.parametrize("angle", [10, 20, 50, 90])
@pytest.mark.parametrize("bridge", [True, False])
def test_roll_reports_an_unsatisfied_member_target_without_overriding_the_layout(
    tmp_path: Path, angle: int, *, bridge: bool
) -> None:
    shifted, link = shifted_corner(bridge=bridge)
    edited = kata.edit_connection(shifted, "upper", link)
    path = tmp_path / "on_surface.kata"
    edited.save(path)
    opened, _ = kata.load(path)
    change = {"controls": {"roll_deg": {"bar": angle}}}
    plan = kata.revise(opened, "lower", STEP, change, dry_run=True)
    preview = kata.revise(opened, "lower", STEP, change, dry_run="exact")
    turned = kata.revise(opened, "lower", STEP, change)
    np.testing.assert_array_equal(turned.part("upper").positions, opened.part("upper").positions)
    np.testing.assert_array_equal(turned.part("spare").positions, opened.part("spare").positions)
    assert not kata.diff(preview, opened).changed
    for result in (plan, preview, turned):
        warning = next(w for w in result.receipt["warnings"] if "corner" in w)
        assert all(k in warning for k in ("body_proportion", "upper:edit_connection", "lower", "target", "point"))
        if bridge:
            assert "bridge" in warning
            assert " mm" not in warning
        else:
            assert " mm" in warning
    assert preview.receipt["warnings"] == turned.receipt["warnings"]
    reset = kata.revise(turned, "lower", STEP, {"controls": {"roll_deg": None}})
    assert not reset.receipt["warnings"]
    padded = kata.edit_connection(shifted, "upper", link | {"keep_offset": True})
    paused = kata.edit_connection(opened, "upper", {"id": "corner", "paused": True})
    for body in (padded, paused):
        assert not kata.revise(body, "lower", STEP, change).receipt["warnings"]
