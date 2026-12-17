from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

CONFIG: dict[str, Any] = {"supports": ["muscle"], "reach_m": 0.03, "fat_m": 0.004, "details": True}
PATCH = {"point_id": 10, "fade_m": [0.0, 0.02], "delta_m": 0.002}
XY = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 0]]) * 0.01
TRIS = [[0, 1, 2], [0, 2, 3], [5, 3, 4], [5, 4, 1]]


def sample() -> kata.Character:
    surface = kata.Part(XY + np.array([0, 0, 0.01]), TRIS, point_ids=[10, 11, 12, 13, 14, 10])
    support = kata.Part(XY, TRIS, point_ids=[20, 21, 22, 23, 24, 20])
    return kata.Character().with_part("skin", surface).with_part("muscle", support)


def test_replay_thickness_then_support_in_both_directions(tmp_path: Path) -> None:
    ch = sample()
    initial = kata.body_cover(ch, "skin", CONFIG)
    report = initial.receipt["cover"]
    assert report["bound"] == 5
    assert report["moved"] == 0
    assert not report["conflicts"]
    assert report["samples"][0]["gap_m"] == pytest.approx(0.01)
    assert report["samples"][0]["fat_m"] == pytest.approx(0.004)
    np.testing.assert_array_equal(initial.part("skin").positions, ch.part("skin").positions)
    step = kata.recipe(initial, "skin")["steps"][-1]["step"]
    edited = kata.revise(initial, "skin", step, {"settings": {"fat_m": 0.005, "patches": {"pad": PATCH}}})
    expected = np.array([13, 12, 12, 12, 12, 13]) * 0.001
    np.testing.assert_allclose(edited.part("skin").positions[:, 2], expected, atol=1e-8)
    np.testing.assert_array_equal(edited.part("muscle").positions, ch.part("muscle").positions)
    offsets = np.zeros_like(XY)
    offsets[:, 2] = 0.003
    lifted = kata.deform(edited, displacements={"muscle": offsets})
    np.testing.assert_allclose(lifted.part("skin").positions[:, 2], expected + 0.003, atol=1e-8)
    lifted.save(tmp_path / "covered.glb")
    saved = kata.load(tmp_path / "covered.glb")[0]
    driver = kata.recipe(saved, "muscle")["steps"][-1]["step"]
    lower = kata.revise(saved, "muscle", driver, {"displacements": {"muscle": (-offsets).tolist()}})
    np.testing.assert_allclose(lower.part("skin").positions[:, 2], expected - 0.003, atol=1e-8)
    reset = kata.revise(lower, "muscle", driver, {"displacements": {"muscle": (0 * offsets).tolist()}})
    np.testing.assert_array_equal(reset.part("skin").positions, edited.part("skin").positions)


def test_retired_step_under_a_cover_explains_how_to_move_both_parts(tmp_path: Path) -> None:
    file = tmp_path / "covered.glb"
    base = kata.deform(sample(), displacements={"skin": np.full_like(XY, 0.0001)})
    kata.body_cover(base, "skin", CONFIG).save(file)
    file.write_bytes(file.read_bytes().replace(b'"op":"deform"', b'"op":"former"', 1))
    old, _ = kata.load(file)
    offset = np.full_like(XY, 0.004)
    with pytest.raises(kata.KataError, match=r"skin:former#1.*deform both together"):
        kata.deform(old, displacements={"muscle": offset})
    moved = kata.deform(old, displacements={"skin": offset, "muscle": offset})
    for path in ("skin", "muscle"):
        np.testing.assert_allclose(moved.part(path).positions, old.part(path).positions + offset, atol=1e-8)


def test_pinned_conflict_and_softening_leave_fat_and_muscle_alone() -> None:
    ch = sample()
    config = {**CONFIG, "fixed": [11], "patches": {"pad": PATCH}}
    raw = kata.body_cover(ch, "skin", config)
    soft = kata.body_cover(ch, "skin", {**config, "smooth": 1})
    assert soft.receipt["cover"]["conflicts"] == [11]
    assert soft.part("skin").positions[1, 2] == pytest.approx(0.01)
    assert 0.01 < soft.part("skin").positions[0, 2] < raw.part("skin").positions[0, 2]
    for a, b in zip(soft.receipt["cover"]["samples"], raw.receipt["cover"]["samples"], strict=True):
        assert a["fat_m"] == b["fat_m"]
    np.testing.assert_array_equal(soft.part("muscle").positions, ch.part("muscle").positions)


def test_twist_carries_offset_at_a_boundary() -> None:
    ch = sample()
    xy = np.array([[0, 0, 0], [0.005, 0, 0], [0, 0.005, 0]])
    ch = ch.with_part("muscle", kata.Part(xy, [[0, 1, 2]]))
    edit = kata.body_cover(ch, "skin", CONFIG)
    turned = xy[:, [1, 0, 2]] * [-1, 1, 1]
    moved = kata.deform(edit, displacements={"muscle": turned - xy})
    np.testing.assert_allclose(moved.part("skin").positions[1], [0, 0.01, 0.01], atol=1e-8)


def test_binding_does_not_jump_to_a_different_support() -> None:
    ch = sample()
    flipped = kata.Part(XY + np.array([0, 0, 0.004]), np.array(TRIS)[:, ::-1])
    ch = ch.with_part("opposite", flipped)
    edit = kata.body_cover(ch, "skin", {**CONFIG, "supports": ["muscle", "opposite"], "point_ids": [10]})
    samples = edit.receipt["cover"]["samples"]
    assert len(samples) == 1
    assert samples[0]["support"] == "muscle"
    step = kata.recipe(edit, "skin")["steps"][-1]["step"]
    with pytest.raises(kata.KataError, match="binding"):
        kata.revise(edit, "skin", step, {"settings": {"supports": ["opposite", "muscle"]}})
    changed = edit.with_part("muscle", kata.Part(XY, np.array(TRIS)[:, ::-1], point_ids=[20, 21, 22, 23, 24, 20]))
    params = kata.recipe(edit, "skin")["steps"][-1]["params"]
    assert "binding" not in params["settings"]
    retry = kata.revise(changed, "skin", step, {"settings": {"fat_m": 0.005}})
    assert retry.receipt["replay"]["notes"][f"skin:{step}"]["lost"] == [10]
    np.testing.assert_array_equal(retry.part("skin").positions, ch.part("skin").positions)


def test_summary_and_bad_options() -> None:
    ch = sample()
    result = kata.body_cover(ch, "skin", {"supports": ["muscle"], "reach_m": 0.02})
    assert result.receipt["cover"]["samples"] == []
    assert result.receipt["cover"]["min_gap_m"] == pytest.approx(0.01)
    with pytest.raises(kata.KataError, match="fat_mm"):
        kata.body_cover(ch, "skin", {**CONFIG, "fat_mm": 0.01})
    with pytest.raises(kata.KataError, match="fade_m"):
        kata.body_cover(ch, "skin", {**CONFIG, "patches": {"bad": {**PATCH, "fade_m": [0.02, 0.01]}}})

    step = kata.recipe(result, "skin")["steps"][-1]["step"]
    with pytest.raises(kata.KataError, match="under settings"):
        kata.revise(result, "skin", step, {"fat_m": 0.002})


def test_fixed_point_conflicts_survive_exact_preview() -> None:
    base = kata.body_cover(sample(), "skin", CONFIG)
    step = kata.recipe(base, "skin")["steps"][-1]["step"]
    trial = kata.revise(base, "skin", step, {"settings": {"fixed": [10], "fat_m": 0.005}}, dry_run="exact")
    assert trial.receipt["replay"]["notes"][f"skin:{step}"]["conflicts"] == [10]
    assert any("cover conflicts" in warning for warning in trial.receipt["warnings"])
    assert trial.receipt["next"]["op"] == "recipe"
    np.testing.assert_array_equal(base.part("skin").positions, trial.part("skin").positions)


def test_binding_twice_is_rejected_even_with_frozen_step_and_hand_edit() -> None:
    base = kata.body_cover(sample(), "skin", CONFIG)
    step = kata.recipe(base, "skin")["steps"][-1]["step"]
    frozen = kata.revise(base, "skin", step, freeze=True)
    skin = frozen.part("skin")
    hand = frozen.with_part("skin", skin.replace(positions=skin.positions + np.float32(0.0001)))
    for ch in [base.value, frozen.value, hand]:
        with pytest.raises(kata.KataError, match=r"revise.*pre-bind"):
            kata.body_cover(ch, "skin", CONFIG)


def test_missing_input_names_the_reader_and_keeps_all_choices_as_data() -> None:
    covered = kata.body_cover(sample(), "skin", CONFIG)
    ch = covered.value.without_part("muscle")
    for i in range(40):
        ch = ch.with_part(f"sample_{i}", covered.part("muscle"))
    step = kata.recipe(ch, "skin")["steps"][-1]["step"]
    with pytest.raises(kata.KataError) as caught:
        kata.revise(ch, "skin", step, {})
    error = caught.value
    assert (error.code, error.target, error.expected) == ("unknown_part", "muscle", ch.parts())
    assert f"skin:{step}" in str(error)
    assert "no part muscle" in str(error)
    assert "character.parts()" in str(error)
    assert "sample_39" not in str(error)

    with pytest.raises(kata.KataError, match="muscle"):
        ch.with_part("muscle", covered.part("muscle")).part("zuscle")
