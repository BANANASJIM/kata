import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.test_param import template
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


def test_param_refits_after_detail_fit_and_tune(tmp_path: Path) -> None:
    path = template(tmp_path)
    tree = kata.load(path)[0].with_skeleton(skeleton(bound(sample())))
    mesh = tree.part("body.skin")
    source = mesh.source
    assert source
    anchor = {"mix": [[{"landmark": ["body.skin", key]}, 0.5] for key in ("c", "b")]}
    source["params"]["joint_anchors"] = {"spine": anchor}
    tree.with_part("body.skin", mesh.replace(landmarks=mesh.landmarks | {"c": (0, (0, 0, 1))}, source=source)).save(
        path
    )
    assert kata.param_spec(path)["joint_anchors"]["spine"] == anchor
    made = kata.param_generate(path, {"width": 0.75})
    np.testing.assert_allclose(kata.world_matrices(made)[1, :3, 3], [0.75, 0.5625, 0], atol=1e-7)
    moved = kata.rig_refit(made, {"spine": {"joint": "head"}})
    fitted = kata.param_fit(moved, path)
    assert "spine" in fitted.receipt["joints"]
    np.testing.assert_allclose(kata.world_matrices(fitted), kata.world_matrices(made), atol=2e-7)
    fitted.save(tmp_path / "fit.glb")
    tuned = kata.param_tune(kata.load(tmp_path / "fit.glb")[0], path, delta={"width": 0.5})
    assert tuned.receipt["joints"]["spine"] == pytest.approx([0.25, 0, 0], abs=1e-7)
    np.testing.assert_allclose(kata.world_matrices(tuned)[1, :3, 3], [1, 0.5625, 0], atol=1e-7)
