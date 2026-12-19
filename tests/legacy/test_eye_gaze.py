import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.synthetic import eye_design, face, head_design, skeleton


@pytest.mark.parametrize("head_only", [False, True])
@pytest.mark.gpu
def test_unrigged_head_and_existing_head_acquire_mapped_eye_joints(*, head_only: bool) -> None:
    base = kata.head_surface(kata.Character(), "head.face", design=head_design()).value
    if head_only:
        base = base.with_skeleton(skeleton({"skull": (None, [0.0, 1.35, -0.02])})).with_mapping(
            {"bones": {"head": "skull"}}
        )
    built = kata.eye_layers(base, design={"anatomy": None, "toe_out": 7.0})
    rig = built.skeleton
    assert rig is not None
    assert rig.names == ["skull" if head_only else "head", "eye.L", "eye.R"]
    np.testing.assert_array_equal(rig.parents, [-1, 0, 0])
    rest = kata.world_matrices(built)
    np.testing.assert_allclose(rest @ rig.inverse_binds, np.tile(np.eye(4), (3, 1, 1)), atol=1e-6)
    assert kata.eye_gaze(built)["bones"] == {}
    np.testing.assert_allclose(np.degrees(np.arctan2(rest[1:, 0, 2], rest[1:, 2, 2])), [7, -7], atol=1e-5)

    target = rest[1:, :3, 3].mean(axis=0) + np.array([0.0, 0.06, 0.4])
    iris = built.part("eye.iris")
    for blink in (0.0, 0.25):
        aimed = kata.pose(built, kata.eye_gaze(built, target=target.tolist(), blink=blink))
        points = kata.evaluate(aimed)["eye.iris"]
        for side, center in zip(("L", "R"), rest[1:, :3, 3], strict=True):
            tri, bary = iris.landmarks[f"eye.{side}.iris.center"]
            pole = np.asarray(bary) @ points[iris.indices[tri]]
            ray = (target - center) / np.linalg.norm(target - center)
            assert (pole - center) @ ray > 0
            np.testing.assert_allclose(np.cross(pole - center, ray), 0, atol=1e-6)

    pose = kata.eye_gaze(built, yaw=10, pitch=-5)
    turned = kata.world_matrices(kata.pose(built, pose))
    np.testing.assert_allclose(np.degrees(np.arctan2(turned[1:, 0, 2], turned[1:, 2, 2])), [17, 3], atol=1e-5)
    np.testing.assert_allclose(np.degrees(np.arcsin(turned[1:, 1, 2])), [-5, -5], atol=1e-5)


@pytest.mark.gpu
def test_mapped_eye_pivots_preserve_skin_and_child_frames_under_a_turned_head() -> None:
    base = face()
    names = {"head": "skull", "eye.L": "left", "eye.R": "right"}
    head, left, right = kata.world_matrices(base)[:, :3, 3].tolist()
    rig = skeleton(
        {
            "skull": (None, head),
            "left": ("skull", left),
            "right": ("skull", right),
            "helper": ("left", [0.05, 1.41, 0.05]),
        }
    )
    relations = base.relations
    for row in relations["rigid_attachments"]:
        row["joint"] = names[row["joint"]]
    base = base.with_skeleton(rig).with_mapping(base.mapping | {"bones": names}).with_relations(relations)
    rotations = rig.rotations.copy()
    rotations[0] = [0.0, np.sin(0.1), 0.0, np.cos(0.1)]
    source = base.with_skeleton(rig.replace(rotations=rotations))
    before = kata.world_matrices(source)
    built = kata.eye_layers(source, design={"anatomy": None, "toe_out": 4.5})
    after = kata.world_matrices(built)
    assert built.skeleton is not None
    assert built.skeleton.names == rig.names
    np.testing.assert_allclose(after[[0, 3]], before[[0, 3]], atol=1e-6)
    np.testing.assert_allclose(after @ built.skeleton.inverse_binds, before @ rig.inverse_binds, atol=1e-6)

    target = [0.11, 1.52, 0.58]
    pose = kata.eye_gaze(built, target=target)
    assert set(pose["bones"]) == {"eye.L", "eye.R"}
    aimed = kata.world_matrices(kata.pose(built, pose))[1:3]
    expected = target - aimed[:, :3, 3]
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(aimed[:, :3, 2], expected, atol=1e-6)


def test_partial_blink_has_an_arc_and_scales_lid_follow() -> None:
    built = kata.eye_layers(face(), design=eye_design())
    up = kata.eye_gaze(built, pitch=10, blink=0.25)["expressions"]
    assert up == pytest.approx({"eye.blink": 0.25, "eye.blink_arc": 0.75, "eye.look_up": 0.5, "eye.lower_lift": 0.5})
    assert kata.eye_gaze(built, pitch=-15)["expressions"] == pytest.approx({"eye.look_down": 1.0})
    assert kata.eye_gaze(built, pitch=10, blink=1)["expressions"] == {"eye.blink": 1.0}


def test_gaze_rejects_ambiguous_inputs() -> None:
    built = kata.eye_layers(face(), design=eye_design())
    with pytest.raises(ValueError, match="forward_axis"):
        kata.eye_gaze(built, forward_axis=[0, 0, 0])
    with pytest.raises(ValueError, match="blink"):
        kata.eye_gaze(built, blink=1.01)
    with pytest.raises(ValueError, match="target"):
        kata.eye_gaze(built, yaw=1.0, target=(0.0, 1.2, 1.0))
    with pytest.raises(ValueError, match="pivot"):
        kata.eye_gaze(built, target=kata.world_matrices(built)[1, :3, 3].tolist())


def test_canonical_joint_names_also_work_without_a_mapping() -> None:
    base = face().with_mapping({})
    pose = kata.eye_gaze(base, yaw=5)
    assert set(pose["joints"]) == {"eye.L", "eye.R"}
    turned = kata.world_matrices(kata.pose(base, pose))
    np.testing.assert_allclose(np.degrees(np.arctan2(turned[1:, 0, 2], turned[1:, 2, 2])), [5, 5], atol=1e-5)


def test_nonuniform_parent_scale_cannot_silently_shear_the_rest_skin() -> None:
    base = face()
    rig = base.skeleton
    assert rig is not None
    scales = rig.scales.copy()
    scales[0] = [2.0, 1.0, 0.5]
    with pytest.raises(ValueError, match="shear"):
        kata.eye_layers(base.with_skeleton(rig.replace(scales=scales)), design={"anatomy": None, "toe_out": 7.0})


@pytest.mark.parametrize("yaw", [-15.0, 15.0])
@pytest.mark.gpu
def test_flatten_changes_iris_tilt_without_moving_the_gaze_pole(yaw: float) -> None:
    head = kata.head_surface(kata.Character(), "head.face", design=head_design())
    flat = 0.7
    built = kata.eye_layers(head, design={"anatomy": None, "ball_flatten": flat})
    spherical = kata.revise(built, "head.face", "eye_rig#1", {"design": {"ball_flatten": 1.0}})
    for model, ratio in ((built, flat), (spherical, 1.0)):
        gaze = kata.eye_gaze(model, yaw=yaw)
        if ratio == 1.0:
            assert gaze["expressions"] == {}
        turned = kata.evaluate(kata.pose(model, gaze))["eye.iris"]
        rigid = kata.evaluate(kata.pose(model, {**gaze, "expressions": {}}))["eye.iris"]
        for rest, actual, rotated in zip(
            np.split(model.part("eye.iris").positions, 2), np.split(turned, 2), np.split(rigid, 2), strict=True
        ):
            np.testing.assert_allclose(actual[0], rotated[0], atol=1e-7)
            delta = (rotated - rotated[0]) * ratio**2 + (rest - rest[0]) * (1 - ratio**2)
            np.testing.assert_allclose(actual - actual[0], delta, atol=1e-7)


def test_target_uses_each_eyes_own_azimuth() -> None:
    built = kata.eye_layers(face(), design={"anatomy": None, "toe_out": 5.0})
    rest = kata.world_matrices(built)[1:3]
    target = rest[:, :3, 3].mean(axis=0) + np.array([0.01, 0.0, 0.25])
    gaze = kata.eye_gaze(built, target=target.tolist())
    for side, frame in zip(("L", "R"), rest, strict=True):
        direction = target - frame[:3, 3]
        turn = np.arctan2(direction[0], direction[2]) - np.arctan2(frame[0, 2], frame[2, 2])
        assert gaze["expressions"][f"eye.yaw_sin.{side}"] == pytest.approx(-np.sin(turn))
        assert gaze["expressions"][f"eye.yaw_arc.{side}"] == pytest.approx(1 - np.cos(turn))


@pytest.mark.gpu
def test_local_sight_axis_on_eye_joints_with_z_pointing_down() -> None:
    base = kata.eye_layers(face(), design=eye_design()).value
    rig = base.skeleton
    assert rig is not None
    rotations = rig.rotations.copy()
    rotations[1:3] = [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]
    base = base.with_skeleton(rig.replace(rotations=rotations))
    rest = kata.world_matrices(base)[1:3]
    axis = [0.0, 2.0, 0.0]
    pose = kata.eye_gaze(base, yaw=10, pitch=5, forward_axis=axis)
    turned = kata.world_matrices(kata.pose(base, pose))[1:3]
    np.testing.assert_allclose(np.degrees(np.arctan2(turned[:, 0, 1], turned[:, 2, 1])), 10, atol=1e-5)
    np.testing.assert_allclose(np.degrees(np.arcsin(turned[:, 1, 1])), 5, atol=1e-5)
    target = rest[:, :3, 3].mean(axis=0) + np.array([0.0, 0.0, 0.4])
    aimed = kata.eye_gaze(base, target=target.tolist(), forward_axis=axis)
    directions = target - rest[:, :3, 3]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    np.testing.assert_allclose(kata.world_matrices(kata.pose(base, aimed))[1:3, :3, 1], directions, atol=1e-6)
    assert aimed["expressions"].get("eye.look_up", 0) == pytest.approx(0, abs=1e-5)
    assert aimed["expressions"].get("eye.look_down", 0) == pytest.approx(0, abs=1e-5)
