import os
from pathlib import Path

import numpy as np
import pytest
from examples.shoulder import SIDES, SKIN, aim_arms, origins, share_swing, template

import kata


def test_sheet_directions_are_optional_per_arm_and_do_not_add_roll() -> None:
    names = [f"{key}.{side}" for side in SIDES for key in ("clavicle", "upper_arm", "forearm")]
    skeleton = kata.Skeleton(
        names=names,
        parents=[-1, 0, 1, -1, 3, 4],
        translations=[[0, 0, 0], [1, 0, 0], [1, -1, 0], [0, 0, 0], [-1, 0, 0], [-1, -1, 0]],
        rotations=[[0, 0, 0, 1]] * 6,
        scales=[[1, 1, 1]] * 6,
        inverse_binds=[np.eye(4)] * 6,
    )
    body = kata.Character().with_skeleton(skeleton).with_mapping({"bones": {k: k for k in names}})
    for target in ([1, -1, 0], [-1, 1, 0], [0, 1, 1]):
        request = aim_arms(body, {"L": target})
        assert "upper_arm.R" not in request["bones"]
        posed = kata.pose(body, request)
        socket, elbow = origins(posed.value, "upper_arm.L", "forearm.L")
        np.testing.assert_allclose(elbow - socket, target, atol=1e-6)
    raised = {
        "bones": {
            "clavicle.L": {"axis": [0, 0, 1], "degrees": 25},
            "upper_arm.L": {"axis": [0, 0, 1], "degrees": 95},
        }
    }
    assert share_swing(body, raised) == raised
    with pytest.raises(ValueError, match="direction"):
        aim_arms(body, {"L": [0, 0, 0]})


def check_recipe(body: kata.Character, file: Path) -> None:
    recipe = kata.default_standard()["skeleton"]["clavicle_pivot"]
    anchors = kata.param_spec(file)["joint_anchors"]
    neck, left, right = origins(body, "neck", "upper_arm.L", "upper_arm.R")
    middle = (left + right) / 2
    for side, socket in zip(SIDES, (left, right), strict=True):
        key = f"clavicle.{side}"
        pivot = origins(body, key)[0]
        assert pivot[0] == pytest.approx(middle[0] + recipe["lateral_fraction"] * (socket[0] - middle[0]), abs=1e-6)
        assert pivot[1] == pytest.approx(neck[1] + recipe["drop_fraction"] * (socket[1] - neck[1]), abs=1e-6)
        assert anchors[key]["mix"][0][1] == pytest.approx(recipe["front_weight"])
    for angle in (90, 170):
        target = np.array([0.0, -np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        posed = kata.pose(body, aim_arms(body, {side: target.tolist() for side in SIDES}))
        socket, elbow = origins(posed.value, "upper_arm.L", "forearm.L")
        np.testing.assert_allclose((elbow - socket) / np.linalg.norm(elbow - socket), target, atol=1e-6)
        assert not len(kata.intersecting_faces(kata.evaluate(posed)[SKIN], body.part(SKIN).indices)["crossing"])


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
    check_recipe(base, file)
    part = base.part(SKIN)
    np.testing.assert_array_equal(skin.indices, part.indices)
    ring = np.hstack(kata.boundary_loops(skin.positions, skin.indices))
    for key in ("positions", "normals", "joints", "weights"):
        np.testing.assert_array_equal(getattr(skin, key)[ring], getattr(part, key)[ring])
    np.testing.assert_allclose(kata.evaluate(base)[SKIN], part.positions, atol=1e-6)
    radius = kata.param_tune(base, file, delta={"girdle.arm_radius": 0.01})
    assert "girdle.top_y_m.L" in radius.receipt.measures
    assert "girdle.socket_y_m.R" in radius.receipt.measures
    assert "girdle.neck_y_m" in radius.receipt.measures
    displacement = np.linalg.norm(radius.part(SKIN).positions - part.positions, axis=1)
    assert displacement.max() > 0
    assert not displacement[ring].any()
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
