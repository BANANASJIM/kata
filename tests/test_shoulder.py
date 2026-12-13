import os
from pathlib import Path

import numpy as np
import pytest
from examples.shoulder import SIDES, SKIN, share_swing, template

import kata


@pytest.mark.local_resource
@pytest.mark.parametrize("index", range(9))
def test_shoulder_template_keeps_seams_and_moves_the_socket(tmp_path: Path, index: int) -> None:
    root = Path(os.environ["KATA_PARAM"])
    inputs = [root / "body-standard.glb", *sorted((root.parent / "bases/v2").glob("*/base.glb"))]
    original = kata.load(inputs[index])[0]
    skin = original.part(SKIN)
    file = tmp_path / "template.glb"
    template(original).save(file)
    if index == 0:
        assert kata.param_spec(inputs[index])["controls"].items() <= kata.param_spec(file)["controls"].items()
    built = kata.param_generate(file)
    built.save(tmp_path / "base.glb")
    base = kata.load(tmp_path / "base.glb")[0]
    part = base.part(SKIN)
    np.testing.assert_array_equal(skin.indices, part.indices)
    ring = np.hstack(kata.boundary_loops(skin.positions, skin.indices))
    for key in ("positions", "normals", "joints", "weights"):
        np.testing.assert_array_equal(getattr(skin, key)[ring], getattr(part, key)[ring])
    np.testing.assert_allclose(kata.evaluate(base)[SKIN], part.positions, atol=1e-6)
    edit = kata.param_tune(base, file, delta={"girdle.spread": 0.02})
    for name in ("acromion", "socket"):
        before, after = edit.receipt.measures[f"girdle.{name}_span_m"]
        assert after > before
    for side, sign in SIDES.items():
        joint = original.mapping["bones"][f"upper_arm.{side}"]
        assert sign * edit.receipt["joints"][joint][0] > 0

    # Turn each upper arm from the A-pose straight toward +Z, in addition to the wide forward pose.
    angle = np.radians(40)
    reach = {
        f"upper_arm.{side}": {"axis": [-np.sin(angle), -sign * np.cos(angle), 0], "degrees": 90}
        for side, sign in SIDES.items()
    }
    poses = [
        p for p in kata.default_poses()["poses"] if p["name"] in {"rest", "arms_out", "arms_raised", "arms_forward"}
    ]
    for pose in [*poses, {"name": "reach", "bones": reach}]:
        straight = kata.pose(base, pose)
        assisted = kata.pose(base, share_swing(base, pose))
        for result in (straight, assisted):
            positions = kata.evaluate(result)[SKIN]
            assert len(kata.intersecting_faces(positions, part.indices)["crossing"]) == 0, pose["name"]
        assert base.skeleton
        for side in SIDES:
            arm = base.skeleton.names.index(base.mapping["bones"][f"upper_arm.{side}"])
            raw, shared = (kata.world_matrices(c)[arm] for c in (straight, assisted))
            np.testing.assert_allclose(raw[:3, :3], shared[:3, :3], atol=1e-6)
            if pose["name"] == "arms_raised":
                assert shared[1, 3] > raw[1, 3]
            if pose["name"] == "reach":
                assert shared[2, 3] > raw[2, 3]
