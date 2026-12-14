from pathlib import Path

import numpy as np
import pytest

import kata
from tests.test_anatomy_register import POINTS, SHIFT, atlas, fit


def test_warp_revises_only_mesh_and_readers(tmp_path: Path) -> None:
    body = atlas()
    surface = body.part("bones")
    body = body.with_part("skin", surface).with_part("shell", surface)
    registered = kata.anatomy_register(body, "bones", fit(POINTS + SHIFT))
    frames = kata.world_matrices(registered.value)
    model = fit(POINTS)
    model["controls"] = {"spread": [[i, [1, 0, 0]] for i in (1, 4)]}
    edit = kata.anatomy_warp(registered, "skin", model, values={"spread": 0.25})
    assert edit.receipt["registration"]["min_determinant"] == pytest.approx(1.25)
    np.testing.assert_allclose(edit.part("skin").positions, POINTS * [1.25, 1, 1], atol=1e-6)
    np.testing.assert_array_equal(kata.world_matrices(edit.value), frames)
    name = kata.recipe(edit, "skin")["steps"][-1]["step"]
    child = kata.anatomy_follow(edit, "shell", "skin", name)
    child.save(tmp_path / "warp.glb")
    loaded = kata.load(tmp_path / "warp.glb")[0]
    changed = kata.revise(loaded, "skin", name, {"values": {"spread": 0.5}})
    np.testing.assert_array_equal(kata.world_matrices(changed.value), frames)
    np.testing.assert_array_equal(changed.part("bones").positions, registered.part("bones").positions)
    assert changed.value.skeleton is not None
    assert registered.value.skeleton is not None
    np.testing.assert_array_equal(changed.value.skeleton.inverse_binds, registered.value.skeleton.inverse_binds)
    for path in ("skin", "shell"):
        np.testing.assert_array_equal(changed.part(path).point_ids, surface.point_ids)
        np.testing.assert_allclose(changed.part(path).positions, POINTS * [1.5, 1, 1], atol=1e-6)
    trace = kata.anatomy_trace(changed, "skin", name)
    np.testing.assert_allclose(trace["anchors_m"]["tip"], [1.5, 1, 1])
    np.testing.assert_allclose(trace["paths_m"]["flexor"], POINTS[:2] * [1.5, 1, 1], atol=1e-6)


def test_warp_transports_registered_sites_without_rebinding() -> None:
    driver = kata.anatomy_register(atlas(), "bones", fit(POINTS + SHIFT))
    name = kata.recipe(driver, "bones")["steps"][-1]["step"]
    result = kata.anatomy_warp(driver, "bones", fit(POINTS + SHIFT))
    trace = kata.anatomy_trace(result, "bones", name)
    assert not trace["unmapped"]
    np.testing.assert_allclose(trace["anchors_m"]["joint"], POINTS[1] + 2 * SHIFT)
    np.testing.assert_array_equal(kata.world_matrices(result.value), kata.world_matrices(driver.value))
