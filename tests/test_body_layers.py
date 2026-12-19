"""Exercise a bone, its muscle and a small patch of overlying skin together."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from kata import legacy as kata
from tests.test_muscle_shape import scene, shape

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def patch(ch: kata.Character, gap: float = 0.03) -> NDArray[np.float64]:
    # Interior barycentric points on the same material triangle at any pose.
    tri = ch.part("muscle").positions[[6, 10, 7]].astype(np.float64)
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    return (tri + tri.mean(axis=0)) / 2 + gap * normal / np.linalg.norm(normal)


def layers() -> kata.Character:
    ch = scene()
    ch = ch.with_part("spare", ch.part("lower"))
    ch = ch.with_part("skin", kata.Part(patch(ch), [[0, 1, 2]], point_ids=[11, 12, 13]))
    muscle = kata.muscle_shape(ch, "muscle", shape())
    cover = kata.body_cover(muscle, "skin", {"supports": ["muscle"], "reach_m": 0.05, "fat_m": 0.01})
    assert cover.receipt["cover"]["bound"] == 3
    return cover.value


def test_turn_bone_then_revise_after_reopening(tmp_path: Path) -> None:
    ch = layers()
    bone = ch.part("upper").positions
    rest = ch.part("muscle").positions
    turn = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
    first = kata.deform(ch, displacements={"upper": bone @ turn - bone})
    np.testing.assert_allclose(first.part("muscle").positions[8:], rest[8:] @ turn, atol=1e-6)
    np.testing.assert_allclose(first.part("skin").positions, patch(first.value), atol=1e-6)
    skin = first.part("skin")
    points = skin.positions.copy()
    points[0, 1] += 0.003
    edited = first.value.with_part("skin", skin.replace(positions=points))
    edited.save(tmp_path / "body.kata")
    reopened, _ = kata.load(tmp_path / "body.kata")
    step = kata.recipe(reopened, "upper")["steps"][-1]["step"]
    result = kata.revise(reopened, "upper", step, {"displacements": {"upper": (bone @ turn.T - bone).tolist()}})
    muscle = result.part("muscle").positions
    np.testing.assert_array_equal(muscle[:4], rest[:4])
    np.testing.assert_allclose(muscle[8:], rest[8:] @ turn.T, atol=1e-6)
    delta = result.part("skin").positions - patch(result.value)
    np.testing.assert_allclose(delta[1:], 0, atol=1e-6)
    assert np.linalg.norm(delta[0]) == pytest.approx(0.003, abs=1e-6)
    assert result.receipt["orphans"] == 0
    np.testing.assert_array_equal(result.part("spare").positions, ch.part("spare").positions)


def test_depth_and_cover_edits_compose() -> None:
    ch = layers()
    muscle = kata.recipe(ch, "muscle")["steps"][-1]["step"]
    skin = kata.recipe(ch, "skin")["steps"][-1]["step"]
    padded = kata.revise(ch, "skin", skin, {"settings": {"fat_m": 0.012}})
    full = kata.revise(padded, "muscle", muscle, {"shape": {"depth_scale": 1.08}})
    assert full.part("muscle").positions[6, 2] == pytest.approx(0.27)
    np.testing.assert_allclose(full.part("skin").positions, patch(full.value, 0.032), atol=1e-6)
    assert kata.recipe(full, "skin")["steps"][-1]["params"]["settings"]["fat_m"] == pytest.approx(0.012)


def test_deform_skips_noop_but_checks_changed_attachment() -> None:
    ch = layers()
    bone = ch.part("upper")
    changed = ch.with_part("upper", kata.Part(bone.positions, [[0, 2, 1]]))
    noop = kata.deform(changed, displacements={"upper": np.zeros_like(bone.positions)})
    assert noop.receipt["replay"]["rebuilt"] == []
    with pytest.raises(kata.KataError, match="changed topology"):
        kata.deform(changed, displacements={"upper": np.full_like(bone.positions, 0.01)})
    np.testing.assert_array_equal(changed.part("skin").positions, ch.part("skin").positions)


def test_cycle_back_to_root_rejected_but_two_direct_writes_are_allowed() -> None:
    ch = layers()
    with pytest.raises(kata.KataError, match="cycle"):
        kata.body_cover(ch, "upper", {"supports": ["skin"], "reach_m": 2})
    shifts = {name: np.full_like(ch.part(name).positions, 0.01) for name in ("upper", "skin")}
    direct = kata.deform(ch, displacements=shifts)
    step = kata.recipe(ch, "muscle")["steps"][-1]["step"]
    assert direct.receipt["replay"]["rebuilt"] == [f"muscle:{step}"]
    np.testing.assert_allclose(direct.part("skin").positions, ch.part("skin").positions + shifts["skin"])


@pytest.mark.parametrize("path", ["upper", "muscle"])
def test_sculpt_replays_readers_on_add_change_and_removal(path: str) -> None:
    ch = layers()
    shift = [0.001, 0, 0]
    moved = kata.sculpt(ch, path, "pull", {"grab": shift}, {})
    delta = np.broadcast_to(shift, ch.part(path).positions.shape).copy()
    direct = kata.deform(ch, displacements={path: delta})
    assert moved.receipt["replay"]["rebuilt"] == direct.receipt["replay"]["rebuilt"]
    assert not np.array_equal(moved.part("skin").positions, ch.part("skin").positions)
    for name in ("upper", "muscle", "skin"):
        np.testing.assert_allclose(moved.part(name).positions, direct.part(name).positions, atol=1e-6)
    half = kata.sculpt(moved, path, "pull", scale=0.5)
    np.testing.assert_allclose(half.part("skin").positions, patch(half.value), atol=1e-6)
    np.testing.assert_allclose(half.part(path).positions, ch.part(path).positions + delta * 0.5, atol=1e-6)
    removed = kata.sculpt(half, path, "pull", remove=True)
    for name in ("upper", "muscle", "skin", "spare"):
        np.testing.assert_allclose(removed.part(name).positions, ch.part(name).positions, atol=1e-6)
