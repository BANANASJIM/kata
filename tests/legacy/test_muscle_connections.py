"""Edit one connection on existing two-ended and multi-patch muscle recipes."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_muscle_attach import pins
from tests.legacy.test_muscle_profile import PROFILE
from tests.legacy.test_muscle_shape import scene, shape
from tests.legacy.test_replay_local import reload


def linked(first: str) -> kata.Character:
    ch = scene()
    bone = ch.part("lower")
    ch = ch.with_part("spare", bone.replace(positions=bone.positions + np.array([0, 0.125, 0])))
    if first == "origin":
        return kata.muscle_shape(ch, "muscle", shape() | {"width_scale": 0.875}).value
    local = kata.muscle_profile(ch, "muscle", PROFILE | {"width_scale": 0.875})
    patches = pins("lower", 41, 42, 43, 44)["patches"] + pins("upper", 49, 50, 51, 52)["patches"]
    return kata.muscle_attach(local, "muscle", {"patches": patches}).value


def connections(ch: kata.Character) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in kata.connections(ch, "muscle", details=True)["connections"]}


def target(ch: kata.Character, name: str) -> dict[str, Any]:
    return {
        "id": name,
        "support": "spare",
        "support_ids": [ch.part("spare").point_ids.tolist()] * 2,
        "bary": [[0.375, 0.25, 0.375], [0.125, 0.5, 0.375]],
    }


@pytest.mark.parametrize("first", ["origin", "patch0"])
def test_split_keeps_support_samples_and_controls_after_motion(first: str, tmp_path: Path) -> None:
    body = linked(first)
    [row] = kata.connections(body, "lower")["connections"]
    assert row["path"] == "muscle"
    assert row["id"] == first
    assert row["count"] == 4
    assert not row["paused"]
    assert "point_ids" not in row
    shifted = kata.deform(body, displacements={"lower": [[0.1, 0.125, 0]] * 3})
    moved = reload(shifted, tmp_path)
    before = connections(moved)
    split = kata.edit_connection(moved, row["path"], {"id": first, "split": "front", "point_ids": [41, 42]})
    np.testing.assert_array_equal(split.part("muscle").positions, moved.part("muscle").positions)
    after = connections(split)
    assert after["front"]["point_ids"] == [41, 42]
    assert after[first]["point_ids"] == [43, 44]
    for key in ("support_ids", "bary", "faces", "positions_m", "targets_m"):
        assert after["front"][key] + after[first][key] == before[first][key]
    shape_step = kata.recipe(split, "muscle")["steps"][1]["step"]
    controls = {"shape" if first == "origin" else "profile": {"depth_scale": 0.75}}
    direct = kata.revise(moved, "muscle", shape_step, controls)
    revised = kata.revise(split, "muscle", shape_step, controls)
    np.testing.assert_array_equal(revised.part("muscle").positions, direct.part("muscle").positions)


@pytest.mark.parametrize("first", ["origin", "patch0"])
def test_move_one_patch_with_a_later_hand_edit_and_restore_only_that_patch(first: str, tmp_path: Path) -> None:
    body = linked(first)
    part = body.part("muscle")
    edited = part.positions.copy()
    edited[5, 0] += 0.03
    loaded = reload(body.with_part("muscle", part.replace(positions=edited)), tmp_path)
    split = kata.edit_connection(loaded, "muscle", {"id": first, "split": "front", "point_ids": [41, 42]})
    initial = connections(split)
    detached = kata.edit_connection(split, "muscle", {"id": "front", "detach": True})
    assert connections(detached) == {key: row for key, row in initial.items() if key != "front"}
    assert kata.connections(detached, "muscle")["detached"] == ["front"]
    change = target(body, "front")
    preview = kata.edit_connection(detached, "muscle", change, dry_run="exact")
    assert preview.receipt["mode"] == "exact"
    assert not kata.diff(detached, preview).changed
    moved = kata.edit_connection(detached, "muscle", change)
    assert preview.receipt["replay"] == moved.receipt["replay"]
    assert moved.receipt["orphans"] == 0
    assert moved.receipt["replay"]["rebuilt"][-1].startswith("muscle:edit#")
    rows = connections(moved)
    assert rows["front"]["source"] == "explicit"
    assert rows[first] == initial[first]
    xyz = moved.part("muscle").positions
    np.testing.assert_allclose(xyz[:2], [[-0.125, 0.125, -0.25], [0.375, 0.125, -0.25]], atol=1e-6)
    np.testing.assert_allclose(xyz[:2], rows["front"]["targets_m"], atol=1e-6)
    np.testing.assert_array_equal(xyz[[2, 3, 8, 9, 10, 11]], edited[[2, 3, 8, 9, 10, 11]])
    for bone in ("upper", "lower", "spare"):
        np.testing.assert_array_equal(moved.part(bone).positions, body.part(bone).positions)
    opened = reload(moved, tmp_path)
    lifted = kata.deform(opened, displacements={"spare": [[0, 0.25, 0]] * 3})
    np.testing.assert_allclose(lifted.part("muscle").positions[:2], xyz[:2] + np.array([0, 0.25, 0]), atol=1e-6)
    other = kata.edit_connection(lifted, "muscle", {"id": first, "support": "upper"})
    restored = kata.edit_connection(other, "muscle", {"id": "front", "restore": True})
    assert connections(restored)[first] == connections(other)[first]
    assert connections(restored)["front"] == initial["front"]
    reset = kata.edit_connection(restored, "muscle", {"id": first, "restore": True})
    np.testing.assert_allclose(reset.part("muscle").positions, edited, atol=1e-6)


@pytest.mark.parametrize("first", ["origin", "patch0"])
def test_pause_is_queryable_and_detach_all_survives_reopening(first: str, tmp_path: Path) -> None:
    linked_body = linked(first)
    body = kata.deform(linked_body, displacements={"lower": [[0, 0.125, 0]] * 3})
    paused = kata.edit_connection(body, "muscle", {"id": first, "paused": True})
    assert kata.connections(paused, "lower")["connections"][0]["paused"]
    assert not kata.recipe(paused, "lower")["read_by"]
    moved = kata.deform(reload(paused, tmp_path), displacements={"lower": [[0, 0.25, 0]] * 3})
    assert not moved.receipt["replay"]["rebuilt"]
    np.testing.assert_array_equal(moved.part("muscle").positions, body.part("muscle").positions)
    resumed = kata.edit_connection(moved, "muscle", {"id": first, "paused": False})
    np.testing.assert_allclose(resumed.part("muscle").positions[:4, 1], 0.375)
    released = kata.edit_connection(resumed, "muscle", {"detach": True})
    assert released.receipt["now"] == []
    file = tmp_path / "empty.kata"
    released.save(file)
    empty, _ = kata.load(file)
    assert not connections(empty)
    assert not kata.recipe(empty, "muscle")["steps"][-1]["reads"]
    np.testing.assert_array_equal(empty.part("muscle").positions, resumed.part("muscle").positions)
    still = kata.deform(empty, displacements={"upper": [[0, 0.125, 0]] * 3})
    assert not still.receipt["replay"]["rebuilt"]
    shape_step = kata.recipe(still, "muscle")["steps"][1]["step"]
    controls = {"shape" if first == "origin" else "profile": {"width_scale": 1.25}}
    wide = kata.revise(still, "muscle", shape_step, controls)
    assert wide.part("muscle").positions[5, 0] > empty.part("muscle").positions[5, 0]
    assert not connections(wide)
    new = kata.edit_connection(wide, "muscle", {"id": "side", "support": "spare", "point_ids": [45]})
    assert list(connections(new)) == ["side"]
    np.testing.assert_allclose(new.part("muscle").positions[4], wide.part("muscle").positions[4], atol=1e-6)
    followed = kata.deform(new, displacements={"spare": [[0, 0.125, 0]] * 3})
    expected = wide.part("muscle").positions[4] + np.array([0, 0.125, 0])
    np.testing.assert_allclose(followed.part("muscle").positions[4], expected, atol=1e-6)


def test_only_remaining_reader_follows_a_shared_tendon() -> None:
    ch = scene()
    ch = ch.with_part("second", ch.part("muscle")).with_part("tendon", ch.part("lower"))
    first = kata.muscle_attach(ch, "muscle", pins("tendon", 41))
    both = kata.muscle_attach(first, "second", pins("tendon", 41))
    readers = {row["path"]: row["id"] for row in kata.connections(both, "tendon")["connections"]}
    assert set(readers) == {"muscle", "second"}
    changed = kata.edit_connection(both, "second", {"id": readers["second"], "support": "upper"})
    assert kata.recipe(changed, "tendon")["read_by"] == ["muscle"]
    assert not any(path.startswith("muscle/") for path in changed.receipt["diff"]["changed"])
    moved = kata.deform(changed, displacements={"tendon": [[0, 0.25, 0]] * 3})
    np.testing.assert_array_equal(moved.part("second").positions, both.part("second").positions)
    np.testing.assert_allclose(moved.part("muscle").positions, both.part("muscle").positions + np.array([0, 0.25, 0]))


@pytest.mark.parametrize("first", ["origin", "patch0"])
def test_keep_offset_and_invalid_changes(first: str) -> None:
    ch = linked(first)
    change = target(ch, first) | {"point_ids": [41, 42], "keep_offset": True}
    changed = kata.edit_connection(ch, "muscle", change)
    np.testing.assert_allclose(changed.part("muscle").positions, ch.part("muscle").positions, atol=1e-6)
    assert connections(changed)[first]["point_ids"] == [41, 42]
    assert not kata.recipe(changed, "lower")["read_by"]
    with pytest.raises(kata.KataError, match="itself"):
        kata.edit_connection(changed, "muscle", {"id": first, "support": "muscle"})
    with pytest.raises(kata.KataError, match="triangle"):
        kata.edit_connection(changed, "muscle", change | {"support_ids": [[2, 2, 2]] * 2})
    with pytest.raises(kata.KataError, match="41"):
        kata.edit_connection(changed, "muscle", {"id": "new", "point_ids": [41], "support": "lower"})
    step = kata.recipe(changed, "muscle")["steps"][-1]["step"]
    with pytest.raises(kata.KataError, match="edit_connection"):
        kata.revise(changed, "muscle", step, {"connections": []})


def test_detached_belly_points_are_still_shapable(tmp_path: Path) -> None:
    empty = kata.edit_connection(linked("origin"), "muscle", {"detach": True})
    side = {"id": "middle", "support": "lower", "point_ids": [45, 46, 47, 48]}
    attached = kata.edit_connection(empty, "muscle", side)
    detached = kata.edit_connection(attached, "muscle", {"detach": True})
    reopened = reload(detached, tmp_path)
    width = {"shape": {"width_scale": 1.2}}
    wide = kata.revise(reopened, "muscle", "muscle_shape#1", width)
    np.testing.assert_allclose(wide.part("muscle").positions[4:8, 0], [-0.3, 0.3, 0.3, -0.3])


def test_invalid_selection_cannot_release_other_connections() -> None:
    ch = linked("origin")
    with pytest.raises(kata.KataError, match=r"id|null"):
        kata.edit_connection(ch, "muscle", {"id": None, "detach": True})
    with pytest.raises(kata.KataError, match="conflicting"):
        kata.edit_connection(ch, "muscle", {"id": "origin", "detach": True, "paused": True})
    with pytest.raises(kata.KataError, match="subset"):
        kata.edit_connection(ch, "muscle", {"id": "origin", "split": "other", "point_ids": [41, 49]})


def test_query_reports_changed_triangle_and_rebinding_rejects_cycles() -> None:
    ch = linked("origin")
    changed = ch.with_part("upper", kata.Part(ch.part("upper").positions, [[0, 2, 1]]))
    stale = connections(changed)
    assert "changed topology" in stale["insertion"]["problem"]
    assert "targets_m" not in stale["insertion"]
    assert "problem" not in stale["origin"]
    second = kata.muscle_attach(ch, "spare", pins("muscle", int(ch.part("spare").point_ids[0])))
    with pytest.raises(kata.KataError, match="cycle"):
        kata.edit_connection(second, "muscle", {"id": "origin", "support": "spare"})


@pytest.mark.parametrize("first", ["origin", "patch0"])
def test_specified_gap_rotates_with_the_support_after_reopening(first: str, tmp_path: Path) -> None:
    ch = linked(first)
    split = kata.edit_connection(ch, "muscle", {"id": first, "split": "front", "point_ids": [41, 42]})
    points = np.array([[-0.125, 0.127, -0.25], [0.376, 0.129, -0.252]])
    change = target(ch, "front") | {"positions_m": points.tolist()}
    attached = kata.edit_connection(split, "muscle", change)
    opened = reload(attached, tmp_path)
    record = connections(opened)["front"]
    np.testing.assert_allclose(record["positions_m"], points, atol=1e-6)
    feet = np.array([[-0.125, 0.125, -0.25], [0.375, 0.125, -0.25]])
    np.testing.assert_allclose(record["targets_m"], feet, atol=1e-6)
    rotation = np.array([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])
    shift = np.array([0.1, 0.125, 0.05])
    support = opened.part("spare").positions
    moved = kata.deform(opened, displacements={"spare": support @ rotation.T + shift - support})
    np.testing.assert_allclose(moved.part("muscle").positions[:2], points @ rotation.T + shift, atol=1e-6)
    np.testing.assert_allclose(connections(moved)["front"]["targets_m"], feet @ rotation.T + shift, atol=1e-6)
    with pytest.raises(kata.KataError, match="positions_m"):
        kata.edit_connection(split, "muscle", change | {"positions_m": points[:1].tolist()})
    with pytest.raises(kata.KataError, match="keep_offset"):
        kata.edit_connection(split, "muscle", change | {"keep_offset": True})


@pytest.mark.parametrize("first", ["origin", "patch0"])
def test_released_end_follows_remaining_support(first: str, tmp_path: Path) -> None:
    body = linked(first)
    released = kata.edit_connection(body, "muscle", {"id": first, "detach": True})
    shifted = kata.deform(reload(released, tmp_path), displacements={"upper": [[0, 0.125, 0]] * 3})
    np.testing.assert_allclose(
        shifted.part("muscle").positions, body.part("muscle").positions + np.array([0, 0.125, 0]), atol=1e-6
    )


@pytest.mark.parametrize("first", ["origin", "patch0"])
def test_remove_then_rebind_new_points_after_hand_edit(first: str, tmp_path: Path) -> None:
    moved = kata.deform(linked(first), displacements={"lower": [[0, 0.125, 0]] * 3})
    muscle = moved.part("muscle")
    xyz = muscle.positions.copy()
    xyz[5, 0] += 0.03
    edited = moved.value.with_part("muscle", muscle.replace(positions=xyz))
    missing = reload(edited.without_part("lower"), tmp_path)
    assert connections(missing)[first]["paused"]
    released = kata.edit_connection(missing, "muscle", {"detach": True})
    reopened = reload(released.value.without_part("upper"), tmp_path)
    np.testing.assert_allclose(reopened.part("muscle").positions, xyz, atol=1e-6)
    new = kata.edit_connection(reopened, "muscle", {"id": first, "support": "spare", "point_ids": [45, 46]})
    shifted = kata.deform(new, displacements={"spare": [[0, 0.125, 0]] * 3})
    np.testing.assert_allclose(shifted.part("muscle").positions, xyz + np.array([0, 0.125, 0]), atol=1e-6)


def test_release_on_plain_mesh_does_not_prevent_later_body_operations() -> None:
    body = scene()
    untouched = kata.edit_connection(body, "muscle", {"detach": True})
    assert not kata.diff(untouched, body).changed
    assert not untouched.receipt["replay"]["rebuilt"]
    bound = kata.edit_connection(body, "muscle", {"id": "base", "support": "lower", "point_ids": [41]})
    released = kata.edit_connection(bound, "muscle", {"detach": True})
    profiled = kata.muscle_profile(released, "muscle", PROFILE)
    attached = kata.muscle_attach(profiled, "muscle", pins("upper", 49))
    assert list(connections(attached)) == ["patch0"]
    shaped = kata.muscle_shape(released, "muscle", shape())
    assert set(connections(shaped)) == {"origin", "insertion"}
