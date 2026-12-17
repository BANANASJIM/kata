import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_body_layers import layers
from tests.test_body_proportion import layout
from tests.test_connections import reopen


def plate(x: float = 0, y: float = 0) -> kata.Part:
    return kata.Part(
        np.array([[-0.04, y, -0.04], [-0.04, y, 0.04], [0.04, y, 0.04], [0.04, y, -0.04]]) + np.array([x, 0, 0]),
        [[0, 1, 2], [0, 2, 3]],
    )


def assembly() -> kata.Character:
    return kata.Character().with_part("base", plate()).with_part("end", plate(y=0.005)).with_part("tip", plate(y=0.01))


def link(c: kata.Character, path: str, support: str) -> kata.Character:
    return kata.edit_connection(
        c, path, {"id": support, "support": support, "point_ids": c.part(path).point_ids.tolist()}
    ).value


def field(paths: list[str], **motion: object) -> dict[str, Any]:
    return {
        "parts": paths,
        "joints": [],
        "terms": [{"at": {"point": [0, 0, 0]}, "extent": 1, "falloff": [1, 2], **motion}],
    }


@pytest.mark.parametrize("link_first", [False, True])
def test_dual_support_moves_once_through_chain(tmp_path: Path, *, link_first: bool) -> None:
    c = assembly()
    if link_first:
        c = link(c, "end", "base")
    c = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03}).value
    if not link_first:
        c = link(c, "end", "base")
    c = link(c, "tip", "end")
    move = kata.deform(c, field(["base"], move=[0, 0.02, 0]))
    for path in ("end", "tip"):
        np.testing.assert_allclose(
            move.part(path).positions, c.part(path).positions + np.array([0, 0.02, 0]), atol=1e-7
        )
    assert kata.connections(c, "end")["coverage"] == kata.connections(c, "base")["coverage"]
    assert any("once" in w for w in move.receipt.warnings)
    manual = kata.deform(move, field(["end"], move=[0, 0.003, 0]))
    again = kata.revise(reopen(manual, tmp_path), "base", "deform#1", {"field": field(["base"], move=[0, 0.03, 0])})
    for path in ("end", "tip"):
        np.testing.assert_allclose(
            again.part(path).positions, c.part(path).positions + np.array([0, 0.033, 0]), atol=1e-7
        )


def test_keep_dimensions_during_follow_only(tmp_path: Path) -> None:
    c = link(assembly(), "end", "base")
    preview = kata.set_follow(c, ["end"], "rigid", dry_run="exact")
    assert not kata.diff(c, preview).changed
    rigid = reopen(kata.set_follow(c, ["end"], "rigid"), tmp_path)
    assert kata.connections(rigid, "end")["follow"]["mode"] == "rigid"
    wide = field(["base"], scale=[0.5, 0, 0])
    carried = kata.deform(rigid, wide)
    np.testing.assert_allclose(carried.part("end").positions, c.part("end").positions, atol=1e-7)
    assert carried.receipt["replay"]["notes"]["end:edit_connection#1"]["miss_m"]["base"] == pytest.approx(0.02)
    resized = kata.deform(carried, field(["end"], scale=[0.5, 0, 0]))
    assert np.ptp(resized.part("end").positions[:, 0]) == pytest.approx(0.12)
    soft = kata.set_follow(carried, ["end"], "soft")
    assert np.ptp(soft.part("end").positions[:, 0]) == pytest.approx(0.12)
    turned = kata.deform(rigid, field(["base"], turn={"axis": [0, 1, 0], "degrees": 90}))
    np.testing.assert_allclose(turned.part("end").positions[:, 0], c.part("end").positions[:, 2], atol=1e-7)


def test_cover_holds_only_lost_support(tmp_path: Path) -> None:
    c = assembly().with_part("other", plate(0.1))
    p = c.part("end")
    v = p.positions.copy()
    v[2:, 0] += 0.1
    c = c.with_part("end", p.replace(positions=v))
    b = kata.body_cover(c, "end", {"supports": ["base", "other"], "reach_m": 0.03})
    m = kata.deform(b, field(["base"], move=[0, 0.01, 0]))
    rest = reopen(m.value.without_part("base"), tmp_path)
    moved = kata.deform(rest, field(["other"], move=[0, 0.02, 0]))
    np.testing.assert_allclose(moved.part("end").positions[:2], v[:2] + np.array([0, 0.01, 0]), atol=1e-7)
    np.testing.assert_allclose(moved.part("end").positions[2:], v[2:] + np.array([0, 0.02, 0]), atol=1e-7)


def test_split_primary_and_equal_weight_patches() -> None:
    c = link(assembly(), "end", "base")
    ids = c.part("end").point_ids
    c = kata.edit_connection(c, "end", {"id": "base", "split": "single", "point_ids": [int(ids[0])]})
    c = kata.edit_connection(c, "end", {"id": "single", "support": "tip"})
    for primary, expected in [(None, 0.01), ("single", 0.02), ("base", 0.0)]:
        s = kata.set_follow(c, ["end"], "translate", primary=primary)
        moved = kata.deform(s, field(["tip"], move=[0, 0.02, 0]))
        np.testing.assert_allclose(
            moved.part("end").positions, c.part("end").positions + np.array([0, expected, 0]), atol=1e-7
        )
        errors = moved.receipt["replay"]["notes"]["end:edit_connection#1"]["miss_m"]
        assert errors == pytest.approx({"base": expected, "single": 0.02 - expected}, abs=1e-7)


def test_static_group_revision_moves_chain_once_and_keeps_later_edit(tmp_path: Path) -> None:
    c = link(link(assembly(), "end", "base"), "tip", "end")
    f = field(["base", "end"], move=[0, 0.02, 0])
    preview = kata.deform(c, f, dry_run="exact")
    group = kata.deform(c, f)
    assert not kata.diff(c, preview).changed
    info = group.receipt["selection"]
    assert preview.receipt["selection"] == info
    assert info["direct"] == ["base", "end"]
    assert info["followed"] == ["tip"]
    assert info["driver"] == "base"
    for path in c.parts():
        np.testing.assert_allclose(
            group.part(path).positions, c.part(path).positions + np.array([0, 0.02, 0]), atol=1e-7
        )
    edited = kata.deform(group, field(["end"], move=[0, 0.003, 0]))
    saved = reopen(edited, tmp_path)
    revised = kata.revise(saved, info["driver"], info["step"], {"field": field(["base", "end"], move=[0, 0.03, 0])})
    for path in c.parts():
        expected = 0.03 if path == "base" else 0.033
        np.testing.assert_allclose(
            revised.part(path).positions, c.part(path).positions + np.array([0, expected, 0]), atol=1e-7
        )
    assert revised.receipt["selection"] == info
    again = kata.revise(revised, info["driver"], info["step"], {})
    np.testing.assert_array_equal(again.part("tip").positions, revised.part("tip").positions)


def test_relative_center_and_step_local_pin(tmp_path: Path) -> None:
    c = link(link(assembly(), "end", "base"), "tip", "end")
    first = kata.deform(c, field(["base"], move=[0.02, 0, 0]))
    f = field(["end"], at={"center": "base"}, scale=[0.2, 0.2, 0.2])
    f["fixed"] = ["tip"]
    large = kata.deform(first, f)
    assert large.receipt["selection"]["fixed"] == ["tip"]
    np.testing.assert_array_equal(large.part("tip").positions, first.part("tip").positions)
    revised = kata.revise(reopen(large, tmp_path), "base", "deform#1", {"field": field(["base"], move=[0.032, 0, 0])})
    for path in c.parts():
        np.testing.assert_allclose(
            revised.part(path).positions, large.part(path).positions + np.array([0.012, 0, 0]), atol=1e-7
        )


def test_change_members_and_remove_driver(tmp_path: Path) -> None:

    spec = layout()
    c = kata.body_proportion(layers(), "lower", spec)
    extra = c.value.with_part("extra", plate())
    spec["segments"][-1]["parts"] = ["extra"]
    preview = kata.body_proportion(extra, "lower", spec, regroup=True, dry_run="exact")
    joined = kata.body_proportion(extra, "lower", spec, regroup=True)
    assert preview.receipt["selection"] == joined.receipt["selection"]
    assert set(joined.receipt["selection"]["direct"]) == {"lower", "upper", "extra"}
    assert not kata.diff(preview, extra).changed
    left = reopen(joined.value.without_part("lower"), tmp_path)
    [group] = kata.connections(left, "extra")["groups"]
    assert set(group["members"]) == {"extra", "upper"}
    moved = kata.revise(left, group["driver"], group["step"], {"controls": {"shift_m": {"root": [0.01, 0, 0]}}})
    for p in group["members"]:
        np.testing.assert_allclose(moved.part(p).positions, candidate(left, p, 0.01), atol=1e-6)
    np.testing.assert_array_equal(moved.part("spare").positions, left.part("spare").positions)


def candidate(c: kata.Character, path: str, x: float) -> np.ndarray[Any, Any]:
    return np.asarray(c.part(path).positions + np.array([x, 0, 0]))


def test_swap_middle_and_release(tmp_path: Path) -> None:
    c = link(link(assembly(), "end", "base"), "tip", "end")
    swap = kata.freeform(c, "end", plate(0.02, 0.005), replace=True, mapping=c.part("end").point_ids.tolist())
    np.testing.assert_allclose(swap.part("tip").positions, candidate(c, "tip", 0.02), atol=1e-7)
    moved = kata.deform(reopen(swap, tmp_path), field(["base"], move=[0.001, 0, 0]))
    np.testing.assert_allclose(moved.part("tip").positions, candidate(c, "tip", 0.021), atol=1e-7)
    free = kata.freeform(c, "end", plate(0.02, 0.005), replace=True)
    assert kata.connections(free, "tip")["connections"][0]["paused"]
    assert free.receipt["suspended"]
    still = kata.deform(free, field(["end"], move=[0.001, 0, 0]))
    np.testing.assert_array_equal(still.part("tip").positions, c.part("tip").positions)
    back = kata.edit_connection(still, "tip", {"id": "end", "support": "end"})
    again = kata.deform(back, field(["end"], move=[0.001, 0, 0]))
    np.testing.assert_allclose(again.part("tip").positions, candidate(c, "tip", 0.001), atol=1e-7)
    left = reopen(moved.value.without_part("end"), tmp_path)
    assert kata.connections(left, "tip")["connections"][0]["paused"]
    np.testing.assert_allclose(left.part("tip").positions, moved.part("tip").positions, atol=1e-7)


def test_group_survives_owner_removal_and_keeps_pivot(tmp_path: Path) -> None:
    c = assembly()
    edit = kata.deform(c, field(["base", "end", "tip"], at={"center": "base"}, scale=[0.2, 0, 0]))
    owner = edit.receipt["selection"]["driver"]
    assert owner == "base"
    remaining = reopen(edit.value.without_part(owner), tmp_path)
    [group] = kata.connections(remaining, "tip")["groups"]
    assert group["driver"] == "end"
    assert group["members"] == ["end", "tip"]
    replay = kata.revise(remaining, "end", group["step"], {})
    for p in remaining.parts():
        np.testing.assert_array_equal(replay.part(p).positions, edit.part(p).positions)
    edited = kata.revise(
        remaining, "end", group["step"], {"field": {"terms": field(["end", "tip"], scale=[0.1, 0, 0])["terms"]}}
    )
    for p in remaining.parts():
        np.testing.assert_allclose(edited.part(p).positions, c.part(p).positions * np.array([1.1, 1, 1]), atol=1e-7)


def test_cover_resume_and_retarget(tmp_path: Path) -> None:
    c = assembly()
    b = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03})
    m = kata.deform(b, field(["base"], move=[0, 0.01, 0]))
    paused = kata.edit_connection(m, "end", {"cover": "base", "paused": True})
    still = kata.deform(paused, field(["base"], move=[0, 0.02, 0]))
    np.testing.assert_array_equal(still.part("end").positions, m.part("end").positions)
    back = kata.edit_connection(reopen(still, tmp_path), "end", {"cover": "base", "paused": False})
    np.testing.assert_allclose(back.part("end").positions, c.part("end").positions + np.array([0, 0.03, 0]), atol=1e-7)
    lost = m.value.without_part("base").with_part("other", plate(y=0.02))
    moved = kata.edit_connection(lost, "end", {"cover": "base", "support": "other"})
    np.testing.assert_allclose(moved.part("end").positions, c.part("end").positions + np.array([0, 0.02, 0]), atol=1e-7)


def test_unscoped_group_does_not_grow_or_double_apply_on_swap(tmp_path: Path) -> None:
    c = link(assembly(), "end", "base")
    all_parts = field([], move=[0.02, 0, 0])
    del all_parts["parts"]
    moved = kata.deform(c, all_parts)
    group = moved.receipt["selection"]
    assert set(group["direct"]) == set(c.parts())
    extra = moved.value.with_part("late", plate())
    swap = kata.freeform(extra, "end", plate(0, 0.005), replace=True, mapping=c.part("end").point_ids.tolist())
    for path in c.parts():
        np.testing.assert_allclose(swap.part(path).positions, candidate(c, path, 0.02), atol=1e-7)
    replay = kata.revise(reopen(swap, tmp_path), group["driver"], group["step"], {})
    np.testing.assert_array_equal(replay.part("late").positions, plate().positions)
    np.testing.assert_allclose(replay.part("end").positions, candidate(c, "end", 0.02), atol=1e-7)


def test_swap_requires_verified_correspondence_and_replays_a_local_edit() -> None:
    c = link(assembly(), "end", "base")
    local = kata.deform(c, field(["end"], move=[0, 0, 0.003]))
    ids = c.part("end").point_ids.tolist()
    with pytest.raises(kata.KataError, match="oriented triangles"):
        kata.freeform(local, "end", plate(), replace=True, mapping=ids[::-1])
    swap = kata.freeform(local, "end", plate(0.02, 0.005), replace=True, mapping=ids)
    np.testing.assert_allclose(swap.part("end").positions, candidate(local.value, "end", 0.02), atol=1e-7)


def test_cli_exact_preview_keeps_output_untouched(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    c = assembly()
    c.save(tmp_path / "source.glb")
    output = tmp_path / "untouched.glb"
    output.write_bytes(b"keep")
    motion = field(["base", "end"], move=[0.01, 0, 0])
    preview = cli_json(
        "deform", "run", "source.glb", output.name, "--dry_run=exact", "--field=" + json.dumps(motion), cwd=tmp_path
    )
    assert preview["mode"] == "exact"
    assert preview["selection"]["direct"] == ["base", "end"]
    assert output.read_bytes() == b"keep"


def test_leaving_a_moved_layout_keeps_only_the_residual_over_each_support(tmp_path: Path) -> None:
    source = link(link(assembly(), "end", "base"), "tip", "end")
    spec = layout()
    for segment, path in zip(spec["segments"], ["end", "base", "tip"], strict=True):
        segment["parts"] = [path]
    params = {"shift_m": {"root": [0.02, 0, 0]}}
    moved = kata.body_proportion(source, "base", spec, params)
    for segment in spec["segments"]:
        if segment["parts"] != ["base"]:
            segment["parts"] = []
    released = kata.body_proportion(reopen(moved, tmp_path), "base", spec, regroup=True)
    for p in source.parts():
        np.testing.assert_allclose(released.part(p).positions, candidate(source, p, 0.02), atol=1e-7)
    info = released.receipt["selection"]
    again = kata.revise(
        reopen(released, tmp_path), info["driver"], info["step"], {"controls": {"shift_m": {"root": [0.03, 0, 0]}}}
    )
    for p in source.parts():
        np.testing.assert_allclose(again.part(p).positions, candidate(source, p, 0.03), atol=1e-7)
