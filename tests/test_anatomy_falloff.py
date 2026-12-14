from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_anatomy_register import POINTS, atlas, fit

RAMP = [[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]


def lift() -> dict[str, Any]:
    model = fit(POINTS)
    model["controls"] = {"up": [[i, [0, 1, 0]] for i in range(len(POINTS))]}
    model["falloff_m"] = RAMP
    return model


def test_falloff_agrees_on_joints_anchors_and_inverse_fit() -> None:
    model = lift()
    data = {"up": 0.4}
    mapped = kata.anatomy_register(atlas(), "bones", model, values=data)
    target = POINTS.copy()
    target[:, 1] += POINTS[:, 0] * 0.2
    np.testing.assert_allclose(mapped.part("bones").positions, target, atol=1e-6)
    np.testing.assert_allclose(kata.world_matrices(mapped.value)[:, :3, 3], target[:2], atol=1e-6)
    receipt = mapped.receipt["registration"]
    assert receipt["falloff_m"] == RAMP
    np.testing.assert_allclose(receipt["anchors_m"]["joint"], target[1], atol=1e-6)
    np.testing.assert_allclose(receipt["paths_m"]["flexor"], target[:2], atol=1e-6)
    np.testing.assert_allclose(receipt["residual_m"], [0.4, 0.2, 0.4, 0.4, 0.2], atol=1e-6)
    for compact in (False, True):
        trial = {**model, "support_m": 0.5} if compact else model
        basis, _ = kata.anatomy_basis(trial, POINTS, ["up"], values=data)
        np.testing.assert_allclose(basis[:, :, 0], target, atol=1e-6)
        np.testing.assert_allclose(basis[:, 1, 1], POINTS[:, 0] * 0.5, atol=1e-6)
        solved = kata.anatomy_estimate(trial, POINTS, target, {"up": 0.0001}, values={"up": 0.1})
        assert solved["values"]["up"] == pytest.approx(data["up"])


def test_gradient_of_blend_detects_fold_even_for_a_translation() -> None:
    model = fit(POINTS - [1.6, 0, 0])
    model["falloff_m"] = RAMP
    bones = kata.Character().with_part("bones", atlas().part("bones"))
    receipt = kata.anatomy_register(bones, "bones", model).receipt["registration"]
    assert receipt["min_determinant"] == pytest.approx(-0.2)
    assert receipt["folded_point_ids"] == [31, 1]


def test_follower_ramps_replace_inherit_and_clear_on_replay(tmp_path: Path) -> None:
    part = atlas().part("bones")
    tree = atlas().with_part("skin", part).with_part("shell", part)
    driver = kata.anatomy_register(tree, "bones", lift(), values={"up": 0.4})
    base = kata.recipe(driver, "bones")["steps"][-1]["step"]
    ramps = [*RAMP, [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]]]
    skin = kata.anatomy_follow(driver, "skin", "bones", base, falloff_m=ramps)
    link = kata.recipe(skin, "skin")["steps"][-1]["step"]
    both = kata.anatomy_follow(skin, "shell", "skin", link)
    assert both.receipt["registration"]["falloff_m"] == ramps
    both.save(tmp_path / "limits.glb")
    saved = kata.load(tmp_path / "limits.glb")[0]
    edited = kata.revise(saved, "bones", base, {"values": {"up": 0.8}})
    for path in ("skin", "shell"):
        delta = edited.part(path).positions - POINTS
        np.testing.assert_allclose(delta[:, 1], [0, 0.2, 0, 0, 0.4], atol=1e-6)
    clear = kata.revise(edited, "skin", link, {"falloff_m": []})
    np.testing.assert_allclose(clear.part("shell").positions, POINTS + np.array([0, 0.8, 0]), atol=1e-6)
    resumed = kata.revise(clear, "skin", link, {"falloff_m": None})
    np.testing.assert_allclose(resumed.part("shell").positions, resumed.part("bones").positions, atol=1e-6)


def test_rejects_zero_width_ramp() -> None:
    trial = {**lift(), "falloff_m": [[[1, 0, 0], [1, 0, 0]]]}
    with pytest.raises(kata.KataError, match="falloff_m"):
        kata.anatomy_basis(trial, POINTS, ["up"])
