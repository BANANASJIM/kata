import json
from pathlib import Path

import numpy as np
import pytest
from examples import eyes

import kata

FACE = "head.face"


def starting(*, painted: bool = False) -> kata.Character:
    if painted:
        return eyes.build(json.loads(Path(eyes.__file__).with_suffix(".json").read_text()))
    return kata.eye_layers(kata.head_surface(kata.Character(), FACE)).value


def posed(head: kata.Character, **weights: float) -> dict[str, np.ndarray]:
    return kata.evaluate(kata.pose(head, {"name": "check", "expressions": weights}))


def rows(pose: dict[str, np.ndarray]) -> np.ndarray:
    return pose["eye.lid"].reshape(2, 3, -1, 3)


@pytest.mark.parametrize("painted", [False, True])
def test_raised_seams_close_the_wall_and_move_only_the_chosen_side(*, painted: bool) -> None:
    head = starting(painted=painted)
    rest = rows(posed(head))
    n = rest.shape[2] // 2
    mid = n // 2
    shut = rows(posed(head, **{"eye.blink": 1}))
    both = rows(posed(head, **{"eye.smile": 1}))
    for i, side in enumerate("LR"):
        for name in ("eye.wink", "eye.smile"):
            face = posed(head, **{f"{name}.{side}": 1})
            lids = rows(face)
            np.testing.assert_allclose(lids[1 - i], rest[1 - i], atol=1e-7)
            np.testing.assert_allclose(lids[i, :, 1:n], lids[i, :, :n:-1], atol=1e-7)
            assert lids[i, 0, mid, 1] > lids[i, 0, [0, n], 1].max() > shut[i, 0, mid, 1]
            if name == "eye.smile":
                np.testing.assert_allclose(lids[i], both[i], atol=1e-7)
            else:
                assert lids[i, 0, mid, 1] < both[i, 0, mid, 1]
            lashes = f"eye.{side}.lashes" if painted else "eye.lashes"
            assert np.max(np.abs(face[lashes] - head.part(lashes).positions)) > 0.001
    neutral = rest[:, 0, mid, 1] - rest[:, 0, -mid, 1]
    for name, factor in [("eye.wide", 1.24), ("eye.squint", 0.52)]:
        lid = rows(posed(head, **{name: 1}))
        np.testing.assert_allclose(lid[:, 0, mid, 1] - lid[:, 0, -mid, 1], factor * neutral, atol=1e-7)


@pytest.mark.parametrize("painted", [False, True])
def test_brows_and_standard_mixes_survive_head_edit_and_reload(tmp_path: Path, *, painted: bool) -> None:
    c = starting(painted=painted)
    path = tmp_path / "eyes.glb"
    c.save(path)
    loaded, _ = kata.load(path)
    after = kata.revise(loaded, FACE, "head_surface#0", {"design": {"controls": {"eye.width": 46}}})
    assert after.receipt["orphans"] == 0
    assert not np.allclose(after.part("brow").positions, loaded.part("brow").positions)
    for head in (loaded, after.value):
        neutral = posed(head)
        for side, index in [("L", 0), ("R", 1)]:
            for key, sign in [("up", 1), ("down", -1), ("angry", -1), ("sad", 1)]:
                pose = posed(head, **{f"brow.{key}.{side}": 1})
                delta = np.split(pose["brow"] - neutral["brow"], 2)
                np.testing.assert_allclose(delta[1 - index], 0, atol=1e-7)
                assert sign * delta[index][0, 1] > 0
                np.testing.assert_allclose(pose["eye.lid"], neutral["eye.lid"], atol=1e-7)
        for key in ("happy", "surprised", "sad", "angry", "relaxed"):
            recipe = kata.default_standard()["expressions"]["compounds"][key]
            mix = {k: v for k, v in recipe.items() if k.startswith(("eye.", "brow."))}
            explicit = posed(head, **mix)
            face = posed(head, **{key: 1})
            for part in (FACE, "brow", "eye.lid", "eye.L.lashes" if painted else "eye.lashes"):
                np.testing.assert_allclose(face[part], explicit[part], atol=1e-7)
                assert np.ptp(face[part] - neutral[part]) > 0.0001
        for binds in head.mapping["expressions"].values():
            assert len(binds) == len({(b["part"], b["morph"]) for b in binds})


def test_adjusting_poses_does_not_change_the_rest_or_brows() -> None:
    base = starting()
    edited = kata.eye_rig(base, design={"lid_poses": {"smile": 0.2}})
    for part in base.parts():
        np.testing.assert_array_equal(base.part(part).positions, edited.part(part).positions)
    assert rows(posed(edited.value, happy=1))[0, 0, 18, 1] < rows(posed(base, happy=1))[0, 0, 18, 1]
    with pytest.raises(ValueError, match="eye_rig"):
        kata.eye_layers(base, groups=["ink"], design={"lid_poses": {"wide": [0, 0, 0]}})


def test_compounds_retract_the_moving_white_with_the_lids() -> None:
    head = kata.eye_rig(starting(), design={"anatomy": None}).value
    for compound, key in [("happy", "eye.smile"), ("relaxed", "eye.half")]:
        np.testing.assert_allclose(
            posed(head, **{compound: 1})["eye.sclera"], posed(head, **{key: 1})["eye.sclera"], atol=1e-7
        )
