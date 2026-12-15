from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata

if TYPE_CHECKING:
    from numpy.typing import NDArray


def box(lo: list[float], hi: list[float], n: int = 6) -> kata.Part:
    """A closed, outward-wound box surface with n divisions per edge."""
    points: list[NDArray[np.float64]] = []
    faces: list[NDArray[np.int64]] = []
    grid = np.linspace(0.0, 1.0, n + 1)
    u, v = np.meshgrid(grid, grid, indexing="ij")
    k = n + 1
    quads = np.array(
        [[i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1] for i in range(n) for j in range(n)]
    )
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for side in (0.0, 1.0):
            p = np.zeros((u.size, 3))
            p[:, axis], p[:, a], p[:, b] = side, u.ravel(), v.ravel()
            tri = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
            faces.append((tri if side else tri[:, ::-1]) + sum(len(x) for x in points))
            points.append(p)
    span = np.asarray(hi) - np.asarray(lo)
    return kata.Part((np.asarray(lo) + np.concatenate(points) * span).astype(np.float32), np.concatenate(faces))


SKIN = "skin_body"
BODY = (
    kata.Character()
    .with_part("bone_upper", box([-0.05, 0.6, -0.05], [0.05, 1.0, 0.05]))
    .with_part("bone_lower", box([-0.05, 0.0, -0.05], [0.05, 0.4, 0.05]))
    .with_part("muscle_front.belly", box([0.05, 0.1, -0.02], [0.08, 0.9, 0.02], n=16))
    .with_part(SKIN, box([-0.5, -1.2, -0.5], [0.5, 1.5, 0.5]))
)
FIT = {
    "target_m": 0.02,
    "turn_deg": 10.0,
    "hinge_m": 5e-4,
    "stride": 1,
    "rounds": 2,
    "iterations": 40,
}
SOURCE = {"hip": [0.0, 1.0, 0.0], "knee": [0.0, 0.5, 0.0], "ankle": [0.0, 0.0, 0.0]}
JOINTS = {"hip": [0.0, 1.0, 0.0], "knee": [0.0, 0.25, 0.0], "ankle": [0.0, -0.5, 0.0]}
LIMITS = {"depth_m": 1e-3, "adjacent_m": 1e-3}
MUSCLE = "muscle_front.belly"


def layout(segments: tuple[str, ...] = ("thigh", "shin"), **muscle: Any) -> dict[str, Any]:  # noqa: ANN401
    leg = {"side": [0.0, 0.0, 1.0], "kind": "long"}
    return {
        "landmarks": SOURCE,
        "rules": {k: {"joint": k} for k in SOURCE},
        "segments": [
            {"name": "thigh", "axis": ["hip", "knee"], "parts": ["bone_upper"], **leg},
            {"name": "shin", "axis": ["knee", "ankle"], "parts": ["bone_lower"], **leg},
        ],
        "body": {"from": ["thigh"], "passes": 2},
        "ends": 0.2,
        "muscles": {MUSCLE: {"segments": list(segments), **muscle}},
        "falloff_m": 0.04,
        "touch_m": 0.001,
        "limit_m": 0.03,
        "fit": {"rigid": [], "chains": [], "clearance_m": {}, **FIT},
        "joint_m": 0.25,
    }


def test_long_bones_reach_the_joints_with_unscaled_ends() -> None:
    edit = kata.structure_align(BODY, layout(), JOINTS, SKIN)
    receipt = edit.receipt.extras
    assert np.isclose(receipt["body_size"], 1.5)
    shin = receipt["segments"]["shin"]
    assert np.isclose(shin["joint_to_joint"], 1.5)
    assert np.isclose(shin["shaft"], (0.75 - 2 * 0.1 * 1.5) / (0.5 - 2 * 0.1))
    lower = edit.value.part("bone_lower").positions
    np.testing.assert_allclose(lower[:, 1].min(), -0.5, atol=1e-6)
    np.testing.assert_allclose(np.ptp(lower[:, 0]), 0.1 * 1.5, atol=1e-6)
    assert sorted(receipt["ends"][MUSCLE]) == ["bone_lower", "bone_upper"]


def test_a_long_bone_too_short_for_its_ends_is_invalid() -> None:
    with pytest.raises(kata.KataError, match="long bone shin") as caught:
        kata.structure_align(BODY, layout(), {**JOINTS, "ankle": [0.0, 0.15, 0.0]}, SKIN)
    assert caught.value.code == "invalid_input"


def test_sliding_an_attachment_moves_the_muscle_and_keeps_it_on_the_bone() -> None:
    slide = layout(moves={"bone_upper": {"slide_m": 0.05}})
    still = kata.structure_align(BODY, layout(), JOINTS, SKIN).value.part(MUSCLE).positions
    edit = kata.structure_align(BODY, slide, JOINTS, SKIN)
    assert (edit.value.part(MUSCLE).positions[:, 1] != still[:, 1]).any()
    assert edit.receipt.extras["clamped"] == {MUSCLE: {"bone_upper": {"requested_m": 0.05, "applied_m": 0.03}}}
    belly = kata.structure_check(edit.value, BODY, slide, JOINTS, LIMITS, SKIN)["muscles"][MUSCLE]
    assert belly["drift_m"]["bone_upper"][2] < 2e-3
    assert belly["inside_bone"] == 0


def test_moves_address_an_end_by_bone_whatever_the_segment_order() -> None:
    moves = {"bone_upper": {"slide_m": 0.02}}
    ahead = kata.structure_align(BODY, layout(moves=moves), JOINTS, SKIN).value.part(MUSCLE).positions
    behind = (
        kata.structure_align(BODY, layout(("shin", "thigh"), moves=moves), JOINTS, SKIN).value.part(MUSCLE).positions
    )
    np.testing.assert_allclose(ahead, behind, atol=1e-6)


def test_moves_must_name_an_end() -> None:
    lone = layout(("thigh",), moves={"bone_lower": {"slide_m": 0.01}})
    with pytest.raises(ValueError, match="moves name bone_lower"):
        kata.structure_align(BODY, lone, JOINTS, SKIN)


def test_check_reports_volume_and_ends_against_the_segment_scales() -> None:
    aligned = kata.structure_align(BODY, layout(), JOINTS, SKIN).value
    belly = kata.structure_check(aligned, BODY, layout(), JOINTS, LIMITS, SKIN)["muscles"][MUSCLE]
    assert 0.5 < belly["volume_ratio"] < 1.5
    assert belly["outside_skin"] == 0
    assert not belly["same_bone"]


def test_bones_out_of_the_skin_are_reported() -> None:
    body = BODY.with_part(SKIN, box([-0.5, -0.2, -0.5], [0.5, 1.5, 0.5]))
    edit = kata.structure_align(body, layout(), JOINTS, SKIN)
    bones = edit.receipt.extras["bones"]
    assert bones["bone_upper"]["outside"] == 0
    assert bones["bone_upper"]["clearance_m"] > 0
    assert bones["bone_lower"]["outside"] > 0
    np.testing.assert_allclose(bones["bone_lower"]["clearance_m"], -0.3, atol=1e-6)
    assert kata.structure_check(edit.value, body, layout(), JOINTS, LIMITS, SKIN)["bones"] == bones


def test_joints_report_the_gap_between_bones_of_different_segments() -> None:
    joint = kata.structure_align(BODY, layout(), JOINTS, SKIN).receipt.extras["joints"]["bone_upper|bone_lower"]
    np.testing.assert_allclose(joint["gap_m"], [0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(joint["scale"], [1.5, 1.5])


def test_a_chain_keeps_its_first_joint_and_moves_the_rest_inside_the_skin() -> None:
    body = BODY.with_part(SKIN, box([-0.3, -0.8, -0.15], [0.3, 1.3, 0.15]))
    forward = {**JOINTS, "knee": [0.0, 0.25, 0.15]}
    before = kata.structure_align(body, layout(), forward, SKIN).receipt.extras["bones"]
    assert before["bone_upper"]["outside"] > 0
    spec = layout()
    spec["fit"] |= {"chains": [["thigh", "shin"]], "clearance_m": {"thigh": 0.01, "shin": 0.01}}
    extras = kata.structure_align(body, spec, forward, SKIN).receipt.extras
    assert extras["offsets_m"]["hip"] == 0
    assert extras["offsets_m"]["knee"] > 0.05
    for bone in extras["bones"].values():
        assert bone["outside"] == 0
        assert bone["clearance_m"] > 0.005


def test_a_rigid_segment_wider_than_the_skin_shrinks_uniformly_inside_it() -> None:
    hips = {"hip_r": [-0.1, 1.0, 0.0], "hip_l": [0.1, 1.0, 0.0]}
    body = (
        kata.Character()
        .with_part("bone_pelvis", box([-0.15, 0.9, -0.05], [0.15, 1.1, 0.05]))
        .with_part(SKIN, box([-0.12, 0.5, -0.2], [0.12, 1.5, 0.2]))
    )
    pelvis = {"name": "pelvis", "axis": ["hip_r", "hip_l"], "side": [0.0, 1.0, 0.0], "kind": "rigid"}
    spec = {
        **layout(),
        "landmarks": hips,
        "rules": {k: {"joint": k} for k in hips},
        "segments": [{**pelvis, "parts": ["bone_pelvis"]}],
        "body": {"from": ["pelvis"], "passes": 2},
        "muscles": {},
        "fit": {"rigid": ["pelvis"], "chains": [], "clearance_m": {"pelvis": 0.01}, **FIT},
    }
    edit = kata.structure_align(body, spec, hips, SKIN)
    placed = edit.value.part("bone_pelvis").positions
    scale = np.ptp(placed, axis=0) / [0.3, 0.2, 0.1]
    np.testing.assert_allclose(scale, scale[0], rtol=1e-3)
    assert np.abs(placed[:, 0]).max() < 0.1105
    assert edit.receipt.extras["bones"]["bone_pelvis"]["outside"] == 0
    assert edit.receipt.extras["offsets_m"]["hip_l"] > 0.005


def test_a_muscle_touching_one_bone_reports_the_same_bone_at_both_ends() -> None:
    lone = layout(("thigh",))
    aligned = kata.structure_align(BODY, lone, JOINTS, SKIN).value
    belly = kata.structure_check(aligned, BODY, lone, JOINTS, LIMITS, SKIN)["muscles"][MUSCLE]
    assert belly["same_bone"]
    assert belly["ends"] == ["bone_upper", "bone_upper"]
    with pytest.raises(ValueError, match="belly_scale needs two attachment bones"):
        kata.structure_align(BODY, layout(("thigh",), belly_scale=0.8), JOINTS, SKIN)


def test_alignment_is_not_replayable() -> None:
    aligned = kata.structure_align(BODY, layout(), JOINTS, SKIN).value
    step = kata.recipe(aligned, "bone_lower")["steps"][-1]
    assert step["params"] == {"path": "bone_lower"}
    params = {"path": "bone_lower", "joints": {**JOINTS, "ankle": [0.0, -1.0, 0.0]}}
    with pytest.raises(ValueError, match="replay"):
        kata.revise(aligned, "bone_lower", step["step"], params)


def test_belly_scale_keeps_the_attachments_and_the_length() -> None:
    named = layout(attachment_bones=["bone_lower", "bone_upper"])
    edit = kata.structure_align(
        BODY, layout(attachment_bones=["bone_lower", "bone_upper"], belly_scale=0.7), JOINTS, SKIN
    )
    assert sorted(edit.receipt.extras["ends"][MUSCLE]) == ["bone_lower", "bone_upper"]
    source = BODY.part(MUSCLE).positions
    baseline = kata.structure_align(BODY, named, JOINTS, SKIN).value.part(MUSCLE).positions
    shaped = edit.value.part(MUSCLE).positions
    contact = (source[:, 0] < 0.051) & (np.abs(source[:, 1] - 0.5) >= 0.11)
    np.testing.assert_allclose(shaped[contact], baseline[contact], atol=1e-6)
    middle = np.isclose(source[:, 1], 0.5)
    np.testing.assert_allclose(shaped[middle, 2], 0.7 * baseline[middle, 2], atol=1e-6)
    np.testing.assert_allclose(shaped[:, 1], baseline[:, 1], atol=1e-6)


@pytest.mark.parametrize(
    ("muscle", "message"),
    [
        ({"attachment_bones": ["bone_upper", "bone_missing"]}, "bone_missing is not a bone"),
        ({"attachment_bones": ["bone_upper", "bone_upper"]}, "names bone_upper twice"),
        ({"belly_scale": 0.0}, "belly_scale 0"),
    ],
)
def test_attachment_parameters_reject_invalid_values(muscle: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        kata.structure_align(BODY, layout(**muscle), JOINTS, SKIN)


def test_named_attachments_follow_their_segments_through_a_bend() -> None:
    joints = {**SOURCE, "ankle": [0.5, 0.5, 0.0]}
    spec = layout(attachment_bones=["bone_upper", "bone_lower"], belly_scale=0.85)
    edit = kata.structure_align(BODY, spec, joints, SKIN)
    report = kata.structure_check(edit.value, BODY, spec, joints, LIMITS, SKIN)["muscles"][MUSCLE]
    for bone in ("bone_upper", "bone_lower"):
        assert report["drift_m"][bone][2] < 1e-6


def test_belly_scale_follows_the_attachment_line_across_a_wide_belly() -> None:
    body = (
        kata.Character()
        .with_part("bone_upper", box([-0.05, 0.6, -0.05], [0.05, 1.0, 0.05]))
        .with_part("bone_lower", box([-0.05, 0.0, -0.05], [0.05, 0.4, 0.05]))
        .with_part("bone_side", box([0.8, 0.46, 0.05], [0.9, 0.54, 0.08]))
        .with_part(MUSCLE, box([-0.8, 0.1, 0.05], [0.8, 0.9, 0.08], n=16))
        .with_part(SKIN, BODY.part(SKIN))
    )
    spec = layout(attachment_bones=["bone_upper", "bone_lower"], belly_scale=0.5)
    spec["segments"][0]["parts"].append("bone_side")
    source = body.part(MUSCLE).positions
    shaped = kata.structure_align(body, spec, SOURCE, SKIN).value.part(MUSCLE).positions
    middle = np.isclose(source[:, 1], 0.5)
    np.testing.assert_allclose(shaped[middle, 1], 0.5, atol=1e-6)
    free = middle & (source[:, 0] < 0.0)
    np.testing.assert_allclose(shaped[free, 0], 0.5 * source[free, 0], atol=1e-6)
    third = middle & np.isclose(source[:, 0], 0.8)
    assert third.any()
    np.testing.assert_allclose(shaped[third], source[third], atol=1e-6)


def test_an_open_skin_is_invalid() -> None:
    skin = BODY.part(SKIN)
    body = BODY.with_part(SKIN, kata.Part(skin.positions, skin.indices[:-2]))
    with pytest.raises(kata.KataError, match="not closed") as caught:
        kata.structure_align(body, layout(), JOINTS, SKIN)
    assert caught.value.code == "invalid_input"
