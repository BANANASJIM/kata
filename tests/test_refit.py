import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.synthetic import triangle
from tests.test_rig import bound, skeleton


def test_refit_resolves_together_and_keeps_child_and_skin(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    tree = bound(sample()).with_mapping({"bones": {"clavicle.L": "spine"}})
    anchors: dict[str, dict[str, Any]] = {"hips": {"point": [1, 2, 3]}, "clavicle.L": {"joint": "hips"}}
    result = kata.rig_refit(tree, anchors)
    assert result.receipt["joints"]["spine"] == pytest.approx([0, -0.2, 0])
    np.testing.assert_allclose(
        kata.world_matrices(result)[:, :3, 3], np.array([[1, 2, 3], [0, 1, 0], [0, 1.6, 0]]), atol=2e-7
    )
    np.testing.assert_allclose(kata.evaluate(result)["body"], kata.evaluate(tree)["body"], atol=2e-7)
    np.testing.assert_array_equal(skeleton(result).rotations, skeleton(tree).rotations)
    tree.save(tmp_path / "in.glb")
    (tmp_path / "anchors.json").write_text(json.dumps(anchors))
    receipt = cli_json("skeleton", "refit", "in.glb", "out.glb", "--anchors=anchors.json", cwd=tmp_path)
    assert receipt["joints"] == result.receipt["joints"]
    np.testing.assert_array_equal(kata.world_matrices(kata.load(tmp_path / "out.glb")[0]), kata.world_matrices(result))
    with pytest.raises(kata.KataError, match="only one anchor"):
        kata.rig_refit(tree, anchors | {"spine": anchors["hips"]})
    with pytest.raises(kata.KataError, match="no bone or joint"):
        kata.rig_refit(tree, {"absent": anchors["hips"]})
    with pytest.raises(kata.KataError, match=r"anchor for spine.*sum"):
        kata.rig_refit(tree, {"spine": {"mix": [[anchors["hips"], 0.5]]}})


def test_landmark_anchor_puts_the_joint_back_after_reshaping() -> None:
    tree = triangle("body.skin").with_skeleton(skeleton(bound(sample())))
    anchor = {"mix": [[{"landmark": ["body.skin", key]}, 0.5] for key in ("c", "b")]}
    made = kata.rig_refit(tree, {"spine": anchor})
    np.testing.assert_allclose(kata.world_matrices(made)[1, :3, 3], [0.5, 0.5625, 0], atol=1e-7)
    moved = kata.rig_refit(made, {"spine": {"joint": "head"}})
    np.testing.assert_allclose(
        kata.world_matrices(kata.rig_refit(moved, {"spine": anchor})), kata.world_matrices(made), atol=2e-7
    )
    wide = moved.with_part(
        "body.skin", moved.part("body.skin").replace(positions=np.array([[0, 0, 0], [1.5, 0, 0], [0, 1.125, 0]]))
    )
    again = kata.rig_refit(wide, {"spine": anchor})
    np.testing.assert_allclose(kata.world_matrices(again)[1, :3, 3], [0.75, 0.5625, 0], atol=1e-7)
