from typing import TYPE_CHECKING, Any

import numpy as np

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


BODY = (
    kata.Character()
    .with_part("bone_upper", box([-0.05, 0.6, -0.05], [0.05, 1.0, 0.05]))
    .with_part("bone_lower", box([-0.05, 0.0, -0.05], [0.05, 0.4, 0.05]))
    .with_part("muscle_front.belly", box([0.05, 0.1, -0.02], [0.08, 0.9, 0.02], n=16))
)
SOURCE = {"hip": [0.0, 1.0, 0.0], "knee": [0.0, 0.5, 0.0], "ankle": [0.0, 0.0, 0.0]}
JOINTS = {"hip": [0.0, 1.0, 0.0], "knee": [0.0, 0.25, 0.0], "ankle": [0.0, -0.5, 0.0]}
LIMITS = {"depth_m": 1e-3, "adjacent_m": 1e-3}


def layout(**muscle: Any) -> dict[str, Any]:  # noqa: ANN401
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
        "muscles": {"muscle_front.belly": {"segments": ["thigh", "shin"], **muscle}},
        "falloff_m": 0.04,
        "touch_m": 0.001,
        "limit_m": 0.03,
    }


def test_long_bones_reach_the_joints_with_unscaled_ends() -> None:
    edit = kata.structure_align(BODY, layout(), JOINTS)
    receipt = edit.receipt.extras
    assert max(receipt["joint_error_m"].values()) < 1e-9
    assert np.isclose(receipt["body_size"], 1.5)
    shin = receipt["segments"]["shin"]
    assert np.isclose(shin["joint_to_joint"], 1.5)
    assert np.isclose(shin["shaft"], (0.75 - 2 * 0.1 * 1.5) / (0.5 - 2 * 0.1))
    lower = edit.value.part("bone_lower").positions
    np.testing.assert_allclose(lower[:, 1].min(), -0.5, atol=1e-6)
    np.testing.assert_allclose(np.ptp(lower[:, 0]), 0.1 * 1.5, atol=1e-6)
    assert receipt["ends"]["muscle_front.belly"] == {"origin": "bone_upper", "insertion": "bone_lower"}


def test_sliding_an_origin_moves_the_muscle_and_keeps_it_on_the_bone() -> None:
    slide = layout(origin={"slide_m": 0.05})
    still = kata.structure_align(BODY, layout(), JOINTS).value.part("muscle_front.belly").positions
    slid = kata.structure_align(BODY, slide, JOINTS).value
    assert (slid.part("muscle_front.belly").positions[:, 1] != still[:, 1]).any()
    belly = kata.structure_check(slid, BODY, slide, JOINTS, LIMITS)["muscles"]["muscle_front.belly"]
    assert belly["drift_m"]["bone_upper"][2] < 2e-3
    assert belly["inside_bone"] == 0


def test_check_reports_volume_and_skin_against_the_segment_scales() -> None:
    aligned = kata.structure_align(BODY, layout(), JOINTS).value
    report = kata.structure_check(aligned, BODY, layout(), JOINTS, LIMITS, skin="bone_upper")
    belly = report["muscles"]["muscle_front.belly"]
    assert 0.5 < belly["volume_ratio"] < 1.5
    assert belly["outside_skin"] > 0
    assert report["bones_outside_skin"]["bone_upper"] == 0


def test_revising_the_layout_replays_the_alignment() -> None:
    aligned = kata.structure_align(BODY, layout(), JOINTS).value
    step = kata.recipe(aligned, "bone_lower")["steps"][-1]
    params = {**step["params"], "joints": {**JOINTS, "ankle": [0.0, -1.0, 0.0]}}
    revised = kata.revise(aligned, "bone_lower", step["step"], params).value
    np.testing.assert_allclose(revised.part("bone_lower").positions[:, 1].min(), -1.0, atol=1e-6)
