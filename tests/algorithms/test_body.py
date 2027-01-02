"""Body layouts operate on named values."""

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import body, simulate, source
from kata.core.algorithm import registered
from kata.core.value import Geometry, Skeleton
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

POINTS = {"root": [0, 0, 0], "tip": [0, 1, 0]}
LAYOUT = {
    "landmarks": POINTS,
    "segments": [{"name": "bar", "axis": ["root", "tip"], "kind": "long", "side": [1, 0, 0], "parts": ["bone"]}],
    "ends": 0.2,
}
BONE = Geometry.polygons([[0, 0, 0], [0, 1, 0], [1, 0, 0]], [0, 1, 2])


def test_proportion_moves_named_joint_and_mesh() -> None:
    rig = Skeleton(
        ("tip",),
        {
            "parent": [-1],
            "translation": [[0, 1, 0]],
            "rotation": [[0, 0, 0, 1]],
            "scale": [[1, 1, 1]],
            "inverse_bind": np.eye(4)[None],
        },
    )
    result, _ = body.body_proportion(layout=LAYOUT, controls={"length_scale": {"bar": 2}}, bone=BONE, skeleton=rig)
    bone = result["bone"]
    moved = result["skeleton"]
    assert isinstance(bone, Geometry)
    assert isinstance(moved, Skeleton)
    np.testing.assert_allclose(moved.joint["translation"][0], [0, 2, 0])
    np.testing.assert_allclose(bone.point["position"][1], [0, 2, 0])


def test_alignment_fits_bone_inside_closed_skin(tmp_path: "Path") -> None:
    layout = LAYOUT | {
        "rules": {k: {"joint": k} for k in POINTS},
        "body": {"from": ["bar"], "passes": 2},
        "muscles": {},
        "falloff_m": 0.04,
        "touch_m": 0.001,
        "limit_m": 0.03,
        "joint_m": 0.25,
        "fit": {
            "rigid": [],
            "chains": [],
            "clearance_m": {},
            "target_m": 0.02,
            "turn_deg": 10,
            "hinge_m": 0.001,
            "stride": 1,
            "rounds": 2,
            "iterations": 40,
        },
    }
    with pytest.raises(ValueError, match="closed"):
        body.structure_align(BONE, layout=layout, joints=POINTS, bone=BONE)
    skin = Geometry.polygons(
        [[-1, -1, -1], [8, -1, -1], [-1, 8, -1], [-1, -1, 8]], [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    )
    moved, report = body.structure_align(skin, layout=layout, joints=POINTS | {"tip": [0, 2, 0]}, bone=BONE)
    np.testing.assert_allclose(moved["bone"].point["position"][1], [0, 2, 0])
    assert report["bones"]["bone"]["outside"] == 0

    lib = toy.library(tmp_path)
    c = kata.Character(lib).apply(
        source.load, "skin", id="load_skin", value=lib.add("s", skin, kind="geometry", **toy.ABOUT)
    )
    c = c.apply(source.load, "bone", id="load_bone", value=lib.add("b", BONE, kind="geometry", **toy.ABOUT))
    c = c.apply(toy.shift, "skin", delta=[0.01, 0, 0, 0], id="move_skin")
    c = c.apply(body.structure_align, {"bone": "out"}, skin="skin", bone="bone", joints=POINTS, layout=layout)
    assert c.trace("out", [0]) == ["load_bone", "structure_align"]


def test_proportion_requires_all_segment_parts() -> None:
    with pytest.raises(ValueError, match="missing part bone"):
        body.body_proportion(layout=LAYOUT, controls={})


def box(lo: list[float], hi: list[float], n: int = 6) -> Geometry:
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
    return Geometry.polygons((np.asarray(lo) + np.concatenate(points) * span).astype(np.float32), np.concatenate(faces))


PARTS = {
    "bone_upper": box([-0.05, 0.6, -0.05], [0.05, 1.0, 0.05]),
    "bone_lower": box([-0.05, 0.0, -0.05], [0.05, 0.4, 0.05]),
    "muscle_front.belly": box([0.05, 0.1, -0.02], [0.08, 0.9, 0.02], n=16),
}
SKIN = box([-0.5, -1.2, -0.5], [0.5, 1.5, 0.5])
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
    moved, report = body.structure_align(SKIN, layout=layout(), joints=JOINTS, **PARTS)
    assert np.isclose(report["body_size"], 1.5)
    shin = report["segments"]["shin"]
    assert np.isclose(shin["joint_to_joint"], 1.5)
    assert np.isclose(shin["shaft"], (0.75 - 2 * 0.1 * 1.5) / (0.5 - 2 * 0.1))
    lower = moved["bone_lower"].point["position"]
    np.testing.assert_allclose(lower[:, 1].min(), -0.5, atol=1e-6)
    np.testing.assert_allclose(np.ptp(lower[:, 0]), 0.1 * 1.5, atol=1e-6)
    assert sorted(report["ends"][MUSCLE]) == ["bone_lower", "bone_upper"]


def test_a_long_bone_too_short_for_its_ends_is_invalid() -> None:
    with pytest.raises(ValueError, match="long bone shin"):
        body.structure_align(SKIN, layout=layout(), joints={**JOINTS, "ankle": [0.0, 0.15, 0.0]}, **PARTS)


def test_sliding_an_attachment_moves_the_muscle_and_keeps_it_on_the_bone() -> None:
    slide = layout(moves={"bone_upper": {"slide_m": 0.05}})
    still = body.structure_align(SKIN, layout=layout(), joints=JOINTS, **PARTS)[0][MUSCLE].point["position"]
    moved, report = body.structure_align(SKIN, layout=slide, joints=JOINTS, **PARTS)
    assert (moved[MUSCLE].point["position"][:, 1] != still[:, 1]).any()
    assert report["clamped"] == {MUSCLE: {"bone_upper": {"requested_m": 0.05, "applied_m": 0.03}}}


def test_moves_address_an_end_by_bone_whatever_the_segment_order() -> None:
    moves = {"bone_upper": {"slide_m": 0.02}}
    ahead = body.structure_align(SKIN, layout=layout(moves=moves), joints=JOINTS, **PARTS)[0][MUSCLE].point["position"]
    behind = body.structure_align(SKIN, layout=layout(("shin", "thigh"), moves=moves), joints=JOINTS, **PARTS)[0][
        MUSCLE
    ].point["position"]
    np.testing.assert_allclose(ahead, behind, atol=1e-6)


def test_moves_must_name_an_end() -> None:
    lone = layout(("thigh",), moves={"bone_lower": {"slide_m": 0.01}})
    with pytest.raises(ValueError, match="moves name bone_lower"):
        body.structure_align(SKIN, layout=lone, joints=JOINTS, **PARTS)


def test_bones_out_of_the_skin_are_reported() -> None:
    skin = box([-0.5, -0.2, -0.5], [0.5, 1.5, 0.5])
    _, report = body.structure_align(skin, layout=layout(), joints=JOINTS, **PARTS)
    bones = report["bones"]
    assert bones["bone_upper"]["outside"] == 0
    assert bones["bone_upper"]["clearance_m"] > 0
    assert bones["bone_lower"]["outside"] > 0
    np.testing.assert_allclose(bones["bone_lower"]["clearance_m"], -0.3, atol=1e-6)


def test_joints_report_the_gap_between_bones_of_different_segments() -> None:
    joint = body.structure_align(SKIN, layout=layout(), joints=JOINTS, **PARTS)[1]["joints"]["bone_upper|bone_lower"]
    np.testing.assert_allclose(joint["gap_m"], [0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(joint["scale"], [1.5, 1.5])


def test_a_chain_keeps_its_first_joint_and_moves_the_rest_inside_the_skin() -> None:
    skin = box([-0.3, -0.8, -0.15], [0.3, 1.3, 0.15])
    forward = {**JOINTS, "knee": [0.0, 0.25, 0.15]}
    before = body.structure_align(skin, layout=layout(), joints=forward, **PARTS)[1]["bones"]
    assert before["bone_upper"]["outside"] > 0
    spec = layout()
    spec["fit"] |= {"chains": [["thigh", "shin"]], "clearance_m": {"thigh": 0.01, "shin": 0.01}}
    extras = body.structure_align(skin, layout=spec, joints=forward, **PARTS)[1]
    assert extras["offsets_m"]["hip"] == 0
    assert extras["offsets_m"]["knee"] > 0.05
    for bone in extras["bones"].values():
        assert bone["outside"] == 0
        assert bone["clearance_m"] > 0.005


def test_a_rigid_segment_wider_than_the_skin_shrinks_uniformly_inside_it() -> None:
    hips = {"hip_r": [-0.1, 1.0, 0.0], "hip_l": [0.1, 1.0, 0.0]}
    parts = {"bone_pelvis": box([-0.15, 0.9, -0.05], [0.15, 1.1, 0.05])}
    skin = box([-0.12, 0.5, -0.2], [0.12, 1.5, 0.2])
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
    moved, report = body.structure_align(skin, layout=spec, joints=hips, **parts)
    placed = moved["bone_pelvis"].point["position"]
    scale = np.ptp(placed, axis=0) / [0.3, 0.2, 0.1]
    np.testing.assert_allclose(scale, scale[0], rtol=1e-3)
    assert np.abs(placed[:, 0]).max() < 0.1105
    assert report["bones"]["bone_pelvis"]["outside"] == 0
    assert report["offsets_m"]["hip_l"] > 0.005


def test_belly_scale_needs_two_attachment_bones() -> None:
    with pytest.raises(ValueError, match="belly_scale needs two attachment bones"):
        body.structure_align(SKIN, layout=layout(("thigh",), belly_scale=0.8), joints=JOINTS, **PARTS)


def test_belly_scale_keeps_the_attachments_and_the_length() -> None:
    named = layout(attachment_bones=["bone_lower", "bone_upper"])
    moved, report = body.structure_align(
        SKIN, layout=layout(attachment_bones=["bone_lower", "bone_upper"], belly_scale=0.7), joints=JOINTS, **PARTS
    )
    assert sorted(report["ends"][MUSCLE]) == ["bone_lower", "bone_upper"]
    source = PARTS[MUSCLE].point["position"]
    baseline = body.structure_align(SKIN, layout=named, joints=JOINTS, **PARTS)[0][MUSCLE].point["position"]
    shaped = moved[MUSCLE].point["position"]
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
        body.structure_align(SKIN, layout=layout(**muscle), joints=JOINTS, **PARTS)


def test_belly_scale_follows_the_attachment_line_across_a_wide_belly() -> None:
    parts = {
        **PARTS,
        "bone_side": box([0.8, 0.46, 0.05], [0.9, 0.54, 0.08]),
        MUSCLE: box([-0.8, 0.1, 0.05], [0.8, 0.9, 0.08], n=16),
    }
    spec = layout(attachment_bones=["bone_upper", "bone_lower"], belly_scale=0.5)
    spec["segments"][0]["parts"].append("bone_side")
    source = parts[MUSCLE].point["position"]
    shaped = body.structure_align(SKIN, layout=spec, joints=SOURCE, **parts)[0][MUSCLE].point["position"]
    middle = np.isclose(source[:, 1], 0.5)
    np.testing.assert_allclose(shaped[middle, 1], 0.5, atol=1e-6)
    free = middle & (source[:, 0] < 0.0)
    np.testing.assert_allclose(shaped[free, 0], 0.5 * source[free, 0], atol=1e-6)
    third = middle & np.isclose(source[:, 0], 0.8)
    assert third.any()
    np.testing.assert_allclose(shaped[third], source[third], atol=1e-6)


STRIP = Geometry.polygons(
    [[x, y, 0] for y in (0, 1, 2) for x in (-1, 1)],
    [[0, 1, 3, 2], [2, 3, 5, 4]],
    4,
    point_ids=[10, 11, 12, 13, 14, 15],
)


@pytest.mark.parametrize("posed", [False, True])
def test_profile_updates_rest_in_its_own_frame(*, posed: bool) -> None:
    rest = STRIP.point["position"]
    rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) if posed else np.eye(3)
    mesh = STRIP.replace(point={"position": rest @ rotation, "rest": rest})
    shaped, report = body.muscle_profile(
        mesh,
        profile={
            "long_axis": rotation[1].tolist(),
            "width_axis": rotation[0].tolist(),
            "fixed": [],
            "width_scale": 2,
        },
    )
    expected = rest.copy()
    expected[2:4, 0] *= 2
    np.testing.assert_allclose(shaped.point["position"], expected @ rotation, atol=1e-6)
    np.testing.assert_allclose(shaped.point["rest"], expected, atol=1e-6)
    assert report.get("rest_turned_from_pose", False) is posed


def test_two_end_taper_uses_distance_along_bent_strip() -> None:
    rest = STRIP.point["position"].copy()
    rest[4:, 1:] = [1, 3]
    mesh = STRIP.replace(point={"position": rest, "rest": rest})
    shaped, _ = body.muscle_shape(
        mesh, origin_ids=[10, 11], insertion_ids=[14, 15], shape={"width_axis": [1, 0, 0], "guide_m": [1, 0, 0]}
    )
    expected = rest.copy()
    expected[2:4, 0] += 0.75
    np.testing.assert_allclose(shaped.point["position"], expected)
    np.testing.assert_allclose(shaped.point["rest"], expected)


@pytest.mark.parametrize(
    ("origin", "insertion", "message"),
    [
        ([], [14, 15], "origin_ids must not be empty"),
        ([10, 11], [], "insertion_ids must not be empty"),
        ([10, 11, 10], [14, 15], "duplicate point ID 10 in origin_ids"),
        ([10, 11], [14, 15, 14], "duplicate point ID 14 in insertion_ids"),
    ],
)
def test_shape_requires_distinct_points_at_each_end(origin: list[int], insertion: list[int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        body.muscle_shape(STRIP, origin_ids=origin, insertion_ids=insertion, shape={"width_axis": [1, 0, 0]})


@pytest.mark.parametrize("key", ["origin", "insertion"])
def test_shape_rejects_nested_endpoints(key: str) -> None:
    with pytest.raises(ValueError, match=f"has no key {key!r}"):
        body.muscle_shape(
            STRIP, origin_ids=[10, 11], insertion_ids=[14, 15], shape={"width_axis": [1, 0, 0], key: [12]}
        )


def test_shape_rejects_overflow_in_mesh_coordinates() -> None:
    with pytest.raises(ValueError, match="non-finite muscle displacement"):
        body.muscle_shape(
            STRIP, origin_ids=[10, 11], insertion_ids=[14, 15], shape={"width_axis": [1, 0, 0], "guide_m": [1e40, 0, 0]}
        )


def test_posed_shape_turns_displacement_back_into_rest_frame() -> None:
    rest = STRIP.point["position"]
    posed = rest @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    mesh = STRIP.replace(point={"position": posed, "rest": rest})
    shaped, report = body.muscle_shape(
        mesh, origin_ids=[10, 11], insertion_ids=[14, 15], shape={"width_axis": [0, 1, 0], "guide_m": [0, 0.5, 0]}
    )
    assert report["rest_turned_from_pose"] is True
    np.testing.assert_allclose(shaped.point["position"][2:4], posed[2:4] + np.array([0, 0.5, 0]))
    np.testing.assert_allclose(shaped.point["rest"][2:4], rest[2:4] + np.array([0.5, 0, 0]))


def test_shape_welds_uv_seam_and_updates_rest() -> None:
    uv = [[0, 0], [1, 0], [1, 0.4], [0, 0.4], [0, 0.6], [1, 0.6], [1, 1], [0, 1]]
    mesh = STRIP.replace(point={"rest": STRIP.point["position"]}, corner={"uv": uv})
    shaped, _ = body.muscle_shape(
        mesh, origin_ids=[10, 11], insertion_ids=[14, 15], shape={"width_axis": [1, 0, 0], "width_scale": 2}
    )
    expected = STRIP.point["position"].copy()
    expected[2:4, 0] *= 2
    np.testing.assert_allclose(shaped.point["position"], expected)
    np.testing.assert_allclose(shaped.point["rest"], expected)
    np.testing.assert_array_equal(shaped.corner["point"], mesh.corner["point"])
    np.testing.assert_array_equal(shaped.corner["uv"], mesh.corner["uv"])


def test_proportion_updates_soft_rest_and_measure_rest() -> None:
    soft = simulate.soften(
        box([0.0, 0.0, 0.0], [0.2, 1.0, 0.2], n=2),
        material={"kind": "solid", "mu_pa": 1e4, "kappa_pa": 1e5},
    )
    before = simulate.measure_rest(soft)
    result, _ = body.body_proportion(layout=LAYOUT, controls={"length_scale": {"bar": 2.0}}, bone=soft)
    proportioned = result["bone"]
    assert isinstance(proportioned, Geometry)
    np.testing.assert_array_equal(proportioned.point["rest"], proportioned.point["position"])
    assert proportioned.whole["soft"] == soft.whole["soft"]
    after = simulate.measure_rest(proportioned)
    assert before["volume_m3"] is not None
    assert after["volume_m3"] is not None
    assert after["extent_m"][1] == pytest.approx(2.0)
    assert after["volume_m3"] > before["volume_m3"]


@pytest.mark.solver
def test_proportion_rest_feeds_soft_solve_equilibrium() -> None:
    soft = simulate.soften(BONE, material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0})
    result, _ = body.body_proportion(layout=LAYOUT, controls={"length_scale": {"bar": 2.0}}, bone=soft)
    proportioned = result["bone"]
    assert isinstance(proportioned, Geometry)
    np.testing.assert_array_equal(proportioned.point["rest"], proportioned.point["position"])
    solved, report = simulate.soft_solve(
        bodies={"bone": {"fixed": [0, 2]}},
        iterations=50,
        tolerance_n=1e-6,
        bone=proportioned,
    )
    assert report["progress"]["converged"] is True
    np.testing.assert_allclose(solved["bone"].arrays["position"], proportioned.point["position"], atol=1e-6)


def test_muscle_profile_and_shape_named_selections() -> None:
    tagged = STRIP.replace(
        face={"region/bottom_cap": np.array([True, False]), "region/top_cap": np.array([False, True])},
        edge={
            "point": np.array([[0, 1], [4, 5]], dtype=np.uint32),
            "region/origin_line": np.array([True, False]),
            "region/insertion_line": np.array([False, True]),
        },
    )

    profile_named: dict[str, Any] = {
        "long_axis": [0, 1, 0],
        "width_axis": [1, 0, 0],
        "fixed": "origin_line",
        "width_scale": 2,
    }
    prof_named, rep_prof_named = body.muscle_profile(tagged, profile=profile_named)
    prof_ids, rep_prof_ids = body.muscle_profile(tagged, profile={**profile_named, "fixed": [10, 11]})
    assert profile_named["fixed"] == "origin_line"
    np.testing.assert_array_equal(prof_named.point["position"], prof_ids.point["position"])
    assert rep_prof_named == rep_prof_ids

    shape_cfg: dict[str, Any] = {"width_axis": [1, 0, 0], "guide_m": [0.5, 0, 0]}
    shaped_named, rep_named = body.muscle_shape(
        tagged, origin_ids="origin_line", insertion_ids="region/insertion_line", shape=shape_cfg
    )
    shaped_ids, rep_ids = body.muscle_shape(tagged, origin_ids=[10, 11], insertion_ids=[14, 15], shape=shape_cfg)
    assert "origin" not in shape_cfg
    assert "insertion" not in shape_cfg
    np.testing.assert_array_equal(shaped_named.point["position"], shaped_ids.point["position"])
    assert rep_named == rep_ids

    # Face regions are also accepted for muscle_profile fixed and muscle_shape origin/insertion.
    long_strip = Geometry.polygons(
        [[x, y, 0] for y in (0, 1, 2, 3) for x in (-1, 1)],
        [[0, 1, 3, 2], [2, 3, 5, 4], [4, 5, 7, 6]],
        4,
        point_ids=[10, 11, 12, 13, 14, 15, 16, 17],
    ).replace(
        face={
            "region/origin_cap": np.array([True, False, False]),
            "region/insertion_cap": np.array([False, False, True]),
        }
    )
    prof_face, _ = body.muscle_profile(long_strip, profile={**profile_named, "fixed": "origin_cap"})
    prof_face_ids, _ = body.muscle_profile(long_strip, profile={**profile_named, "fixed": [10, 11, 12, 13]})
    np.testing.assert_array_equal(prof_face.point["position"], prof_face_ids.point["position"])

    # Four-quad strip leaves an interior row between two face-region end caps for muscle_shape.
    five_row = Geometry.polygons(
        [[x, y, 0] for y in (0, 1, 2, 3, 4) for x in (-1, 1)],
        [[0, 1, 3, 2], [2, 3, 5, 4], [4, 5, 7, 6], [6, 7, 9, 8]],
        4,
        point_ids=[10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    ).replace(
        face={
            "region/origin_cap": np.array([True, False, False, False]),
            "region/insertion_cap": np.array([False, False, False, True]),
        }
    )
    cap_named, rep_cap_named = body.muscle_shape(
        five_row, origin_ids="origin_cap", insertion_ids="region/insertion_cap", shape=shape_cfg
    )
    cap_ids, rep_cap_ids = body.muscle_shape(
        five_row, origin_ids=[10, 11, 12, 13], insertion_ids=[16, 17, 18, 19], shape=shape_cfg
    )
    np.testing.assert_array_equal(cap_named.point["position"], cap_ids.point["position"])
    assert rep_cap_named == rep_cap_ids

    # Unknown ID reports geometry range and typo suggests close match.
    with pytest.raises(ValueError, match=r"unknown origin point ID\(s\): \[999\].*range \[10\.\.15\]"):
        body.muscle_shape(tagged, origin_ids=[999], insertion_ids="insertion_line", shape=shape_cfg)
    with pytest.raises(ValueError, match=r"did you mean 'origin_line'\?"):
        body.muscle_shape(tagged, origin_ids="origin_lin", insertion_ids="insertion_line", shape=shape_cfg)


def test_proportion_each_output_traces_its_own_input(tmp_path: "Path") -> None:
    lib = toy.library(tmp_path)
    asset = lib.add("base", BONE, kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(source.load, "A", value=asset, id="load_a")
    c = c.apply(source.load, "B", value=asset, id="load_b")
    segment = {"name": "bar", "axis": ["root", "tip"], "kind": "long", "side": [1, 0, 0], "parts": ["a", "b"]}
    c = c.apply(
        body.body_proportion,
        {"a": "long_a", "b": "long_b"},
        a="A",
        b="B",
        layout=LAYOUT | {"segments": [segment]},
        controls={"length_scale": {"bar": 2}},
    )
    assert c.trace("long_a", [1]) == ["load_a", "body_proportion"]
    assert c.trace("long_b", [1]) == ["load_b", "body_proportion"]


def _quad_tube(
    radii: list[float],
    ys: list[float],
    *,
    x_center: float = 0.0,
    segs: int = 8,
) -> Geometry:
    angles = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
    pts = [
        [x_center + radii[r] * float(np.cos(a)), y, radii[r] * float(np.sin(a))]
        for r, y in enumerate(ys)
        for a in angles
    ]
    quads = [
        [r * segs + c, r * segs + (c + 1) % segs, (r + 1) * segs + (c + 1) % segs, (r + 1) * segs + c]
        for r in range(len(ys) - 1)
        for c in range(segs)
    ]
    return Geometry.polygons(np.array(pts, dtype=np.float32), quads, 4)


def test_cuff_check_measures_loops_symmetry_and_reference_alignment() -> None:
    torso = _quad_tube([0.12, 0.08, 0.06], [0.0, 0.5, 1.0], segs=12)
    wrist_l = _quad_tube([0.04, 0.035], [0.6, 0.8], x_center=0.4, segs=8)
    wrist_r = _quad_tube([0.04, 0.035], [0.6, 0.8], x_center=-0.4, segs=8)
    # Use a single combined mesh with symmetric left/right loops and midline neck/base loops.
    from kata.algorithms import mesh  # noqa: PLC0415

    combined, _ = mesh.combine(torso=torso, wrist_l=wrist_l, wrist_r=wrist_r)
    report = body.cuff_check(combined)
    assert report["loop_count"] == 6
    assert len(report["cuffs"]) == 6
    # Midline cuffs report near-zero midline symmetry error and uniform edge lengths.
    neck_cuff = next(c for c in report["cuffs"].values() if abs(c["centroid_m"][1] - 1.0) < 1e-4)
    assert neck_cuff["vertex_count"] == 12
    assert neck_cuff["planarity_max_m"] < 1e-5
    assert neck_cuff["edge_length_m"]["ratio"] == pytest.approx(1.0, abs=1e-4)
    assert neck_cuff["midline_symmetry_error_m"] < 1e-5
    assert neck_cuff["adjacent_quad_fraction"] == pytest.approx(1.0)
    assert neck_cuff["adjacent_pole_count"] == 0
    # Bilateral pairs match left and right open loops across X=0.
    assert len(report["pairs"]) >= 2
    for pair in report["pairs"].values():
        assert pair["vertex_count_diff"] == 0
        assert pair["mirror_position_max_m"] < 1e-5

    # Cross-part mating alignment against a shifted head cuff.
    head = _quad_tube([0.06, 0.09], [1.005, 1.2], segs=12)
    align = body.cuff_check(torso, reference=head)
    neck_align = next(v for k, v in align["alignment"].items() if abs(align["cuffs"][k]["centroid_m"][1] - 1.0) < 1e-4)
    assert neck_align["vertex_count_diff"] == 0
    assert neck_align["centroid_offset_m"] == pytest.approx(0.005, abs=1e-5)
    assert neck_align["nearest_vertex_max_m"] == pytest.approx(0.005, abs=1e-5)
    assert neck_align["perimeter_ratio"] == pytest.approx(1.0, abs=1e-4)


def test_body_proportion_coupled_skin_mirror_and_pinned_cuffs(tmp_path: "Path") -> None:
    skin = _quad_tube([0.10, 0.10, 0.08, 0.06, 0.05], [0.0, 0.25, 0.5, 0.75, 1.0], segs=12)
    top_ring = list(range(4 * 12, 5 * 12))
    bot_ring = list(range(12))
    top_edges = [[top_ring[k], top_ring[(k + 1) % 12]] for k in range(12)]
    bot_edges = [[bot_ring[k], bot_ring[(k + 1) % 12]] for k in range(12)]
    skin = skin.replace(
        edge={
            "point": np.array(top_edges + bot_edges, dtype=np.uint32),
            "region/cuff_neck": np.array([True] * 12 + [False] * 12),
            "region/cuff_base": np.array([False] * 12 + [True] * 12),
        }
    )

    sym_layout = {
        "landmarks": {
            "pelvis": [0.0, 0.0, 0.0],
            "waist": [0.0, 0.5, 0.0],
            "neck": [0.0, 1.0, 0.0],
            "sh.L": [0.2, 0.8, 0.0],
            "sh.R": [-0.2, 0.8, 0.0],
            "el.L": [0.4, 0.6, 0.0],
            "el.R": [-0.4, 0.6, 0.0],
        },
        "segments": [
            {"name": "lower", "axis": ["pelvis", "waist"], "kind": "long", "side": [1, 0, 0], "parts": []},
            {"name": "upper", "axis": ["waist", "neck"], "kind": "long", "side": [1, 0, 0], "parts": []},
            {"name": "arm.L", "axis": ["sh.L", "el.L"], "kind": "long", "side": [0, 0, 1], "parts": []},
            {"name": "arm.R", "axis": ["sh.R", "el.R"], "kind": "long", "side": [0, 0, 1], "parts": []},
        ],
        "ends": 0.2,
    }
    # Edit only arm.L with mirror=True -> arm.R mirrors automatically, and neck cuff stays rigid (radius preserved).
    controls = {
        "length_scale": {"lower": 1.2, "arm.L": 1.3},
        "profiles": {"upper": {"width": 1.4, "depth": 1.4}},
    }
    result, report = body.body_proportion(
        layout=sym_layout,
        controls=controls,
        skin=skin,
        mirror=True,
        pinned_cuffs=["cuff_neck"],
        cuff_mode="rigid",
    )
    moved_skin = result["skin"]
    assert isinstance(moved_skin, Geometry)
    # Mirrored arm length matches arm.L.
    assert report["lengths_m"]["arm.L"] == pytest.approx(report["lengths_m"]["arm.R"], abs=1e-6)
    assert report["mirror"]["max_asymmetry_after_m"] < 1e-6
    assert "cuff_neck" in report["pinned_cuffs"]
    assert report["pinned_cuffs"]["cuff_neck"]["mode"] == "rigid"

    # Rigid cuff preserves exact original neck cuff perimeter and radius despite profile stretch on upper torso.
    before_cuff = body.cuff_check(skin, cuffs={"neck": "cuff_neck"})["cuffs"]["neck"]
    after_cuff = body.cuff_check(moved_skin, cuffs={"neck": "cuff_neck"})["cuffs"]["neck"]
    assert after_cuff["perimeter_m"] == pytest.approx(before_cuff["perimeter_m"], abs=1e-4)
    assert after_cuff["centroid_m"][1] > before_cuff["centroid_m"][1] + 0.05

    # Fixed cuff mode holds cuff vertices at their exact rest positions.
    fixed_res, _ = body.body_proportion(
        layout=sym_layout,
        controls={"length_scale": {"lower": 1.2}},
        skin=skin,
        pinned_cuffs={"base": "cuff_base"},
        cuff_mode="fixed",
    )
    fixed_skin = fixed_res["skin"]
    assert isinstance(fixed_skin, Geometry)
    np.testing.assert_allclose(fixed_skin.point["position"][bot_ring], skin.point["position"][bot_ring], atol=1e-6)

    # Verify point provenance traces skin output to skin input in a Character recipe.
    lib = toy.library(tmp_path)
    skin_asset = lib.add("skin", skin, kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(source.load, "skin_in", value=skin_asset, id="load_skin")
    c = c.apply(
        body.body_proportion,
        {"skin": "skin_out"},
        skin="skin_in",
        layout=sym_layout,
        controls={"length_scale": {"lower": 1.1}},
        mirror=True,
    )
    assert c.trace("skin_out", [0]) == ["load_skin", "body_proportion"]


@pytest.mark.parametrize(
    ("axis", "expected_normal"),
    [
        (0, np.array([1.0, 0.0, 0.0])),
        (1, np.array([0.0, 1.0, 0.0])),
        (2, np.array([0.0, 0.0, 1.0])),
    ],
)
def test_cuff_check_wavy_circular_cuffs_exact_plane_normal_all_axes(
    axis: int, expected_normal: "NDArray[np.float64]"
) -> None:
    segs = 16
    angles = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
    u_ax = (axis + 1) % 3
    v_ax = (axis + 2) % 3
    pts = []
    for s in (0.0, 0.2):
        for a in angles:
            p = [0.0, 0.0, 0.0]
            p[axis] = s + 0.005 * float(np.cos(2.0 * a))
            p[u_ax] = 0.06 * float(np.cos(a))
            p[v_ax] = 0.06 * float(np.sin(a))
            pts.append(p)
    quads = [[k, (k + 1) % segs, segs + (k + 1) % segs, segs + k] for k in range(segs)]
    tube = Geometry.polygons(np.array(pts, dtype=np.float32), quads, 4)
    report = body.cuff_check(tube)
    assert report["loop_count"] == 2
    for cuff in report["cuffs"].values():
        normal = np.asarray(cuff["plane_normal"], dtype=np.float64)
        angle_deg = float(np.rad2deg(np.arccos(np.clip(abs(np.dot(normal, expected_normal)), 0.0, 1.0))))
        assert angle_deg < 1.0
        assert cuff["planarity_max_m"] == pytest.approx(0.005, abs=1e-4)
        assert cuff["circularity_ratio"] == pytest.approx(1.0, abs=1e-3)


def test_body_proportion_uv_seam_mirror_no_tear_and_real_asymmetry() -> None:
    segs = 8
    angles = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
    pts = [
        [0.1 * float(np.cos(angles[k % segs])), y, 0.1 * float(np.sin(angles[k % segs]))]
        for y in (0.0, 0.5, 1.0)
        for k in range(segs + 1)
    ]
    stride = segs + 1
    quads = [
        [r * stride + k, r * stride + k + 1, (r + 1) * stride + k + 1, (r + 1) * stride + k]
        for r in range(2)
        for k in range(segs)
    ]
    uv_skin = Geometry.polygons(np.array(pts, dtype=np.float32), quads, 4)
    sym_layout = {
        "landmarks": {"bot": [0, 0, 0], "top": [0, 1, 0], "side_a": [0.2, 0.5, 0], "side_b": [0.4, 0.5, 0]},
        "segments": [
            {"name": "trunk", "axis": ["bot", "top"], "kind": "long", "side": [1, 0, 0], "parts": []},
            {"name": "lump", "axis": ["side_a", "side_b"], "kind": "long", "side": [0, 1, 0], "parts": []},
        ],
        "ends": 0.2,
    }
    res, rep = body.body_proportion(
        layout=sym_layout, controls={"shift_m": {"side_b": [0.2, 0.1, 0.0]}}, skin=uv_skin, mirror=True
    )
    out = res["skin"].point["position"]
    seam_gap = max(float(np.linalg.norm(out[r * stride] - out[r * stride + segs])) for r in range(3))
    assert seam_gap < 1e-6
    assert rep["mirror"]["max_asymmetry_before_m"] > 0.005
    assert rep["mirror"]["max_asymmetry_after_m"] < 1e-6
    # Verify actual vertex mirror symmetry across every raw point.
    for row in out:
        mirrored = np.array([-row[0], row[1], row[2]])
        assert float(np.linalg.norm(out - mirrored, axis=1).min()) < 1e-6


def test_body_proportion_pinned_cuffs_under_mirror() -> None:
    from kata.algorithms import mesh  # noqa: PLC0415

    arm_l = _quad_tube([0.05, 0.05, 0.05], [0.0, 0.5, 1.0], x_center=0.3, segs=8)
    arm_r = _quad_tube([0.05, 0.05, 0.05], [0.0, 0.5, 1.0], x_center=-0.3, segs=8)
    arms, _ = mesh.combine(arm_l=arm_l, arm_r=arm_r)
    pos = arms.point["position"]
    ids = arms.point["id"]
    l_top_mask = (pos[:, 0] > 0.0) & (pos[:, 1] > 0.99)
    r_top_mask = (pos[:, 0] < 0.0) & (pos[:, 1] > 0.99)
    l_top_ids = [int(pid) for pid in ids[l_top_mask].tolist()]
    r_top_ids = [int(pid) for pid in ids[r_top_mask].tolist()]
    arm_layout = {
        "landmarks": {
            "sh.L": [0.3, 0.0, 0.0],
            "wr.L": [0.3, 1.0, 0.0],
            "sh.R": [-0.3, 0.0, 0.0],
            "wr.R": [-0.3, 1.0, 0.0],
        },
        "segments": [
            {"name": "arm.L", "axis": ["sh.L", "wr.L"], "kind": "long", "side": [0, 0, 1], "parts": []},
            {"name": "arm.R", "axis": ["sh.R", "wr.R"], "kind": "long", "side": [0, 0, 1], "parts": []},
        ],
        "ends": 0.1,
    }
    controls = {"profiles": {"arm.L": {"width": 2.0, "depth": 2.0}}}

    # One-sided pinned cuff under mirror=True is cleanly rejected instead of silently drifting.
    with pytest.raises(ValueError, match="mirror=True requires matching mirrored pinned cuff"):
        body.body_proportion(
            layout=arm_layout,
            controls=controls,
            skin=arms,
            mirror=True,
            pinned_cuffs={"wrist_l": l_top_ids},
            cuff_mode="fixed",
        )

    # Symmetric bilateral fixed cuffs stay strictly at rest (0.0 m drift) and bilaterally symmetric.
    fixed_res, fixed_rep = body.body_proportion(
        layout=arm_layout,
        controls=controls,
        skin=arms,
        mirror=True,
        pinned_cuffs={"wrist_l": l_top_ids, "wrist_r": r_top_ids},
        cuff_mode="fixed",
    )
    fixed_out = fixed_res["skin"].point["position"]
    np.testing.assert_allclose(fixed_out[l_top_mask], pos[l_top_mask], atol=0.0)
    np.testing.assert_allclose(fixed_out[r_top_mask], pos[r_top_mask], atol=0.0)
    assert fixed_rep["mirror"]["max_asymmetry_after_m"] < 1e-6

    # Symmetric bilateral rigid cuffs preserve exact ring shape and bilateral symmetry.
    rigid_res, rigid_rep = body.body_proportion(
        layout=arm_layout,
        controls={**controls, "length_scale": {"arm.L": 1.2}},
        skin=arms,
        mirror=True,
        pinned_cuffs={"wrist_l": l_top_ids, "wrist_r": r_top_ids},
        cuff_mode="rigid",
    )
    rigid_out = rigid_res["skin"].point["position"]
    before_rad_l = np.linalg.norm(pos[l_top_mask] - pos[l_top_mask].mean(axis=0), axis=1)
    after_rad_l = np.linalg.norm(rigid_out[l_top_mask] - rigid_out[l_top_mask].mean(axis=0), axis=1)
    after_rad_r = np.linalg.norm(rigid_out[r_top_mask] - rigid_out[r_top_mask].mean(axis=0), axis=1)
    np.testing.assert_allclose(after_rad_l, before_rad_l, atol=1e-5)
    np.testing.assert_allclose(after_rad_r, before_rad_l, atol=1e-5)
    assert rigid_rep["mirror"]["max_asymmetry_after_m"] < 1e-6


def test_body_proportion_two_sided_profile_mirror_and_oob_skin_joints() -> None:
    from kata.algorithms import mesh  # noqa: PLC0415

    arm_l = _quad_tube([0.05, 0.05, 0.05], [0.0, 0.5, 1.0], x_center=0.3, segs=8)
    arm_r = _quad_tube([0.05, 0.05, 0.05], [0.0, 0.5, 1.0], x_center=-0.3, segs=8)
    arms, _ = mesh.combine(arm_l=arm_l, arm_r=arm_r)
    arm_layout = {
        "landmarks": {
            "sh.L": [0.3, 0.0, 0.0],
            "wr.L": [0.3, 1.0, 0.0],
            "sh.R": [-0.3, 0.0, 0.0],
            "wr.R": [-0.3, 1.0, 0.0],
        },
        "segments": [
            {"name": "arm.L", "axis": ["sh.L", "wr.L"], "kind": "long", "side": [0, 0, 1], "parts": []},
            {"name": "arm.R", "axis": ["sh.R", "wr.R"], "kind": "long", "side": [0, 0, 1], "parts": []},
        ],
        "ends": 0.1,
    }
    # Two-sided asymmetric profiles under mirror=True average to midpoint (width=1.3, depth=1.5).
    res_asym, _ = body.body_proportion(
        layout=arm_layout,
        controls={
            "profiles": {
                "arm.L": {"width": 1.6, "depth": 1.2},
                "arm.R": {"width": 1.0, "depth": 1.8},
            }
        },
        skin=arms,
        mirror=True,
    )
    res_mid, _ = body.body_proportion(
        layout=arm_layout,
        controls={
            "profiles": {
                "arm.L": {"width": 1.3, "depth": 1.5},
                "arm.R": {"width": 1.3, "depth": 1.5},
            }
        },
        skin=arms,
        mirror=True,
    )
    np.testing.assert_allclose(res_asym["skin"].point["position"], res_mid["skin"].point["position"], atol=1e-5)

    # Out-of-range skin joint index against skeleton raises ValueError instead of silently falling back.
    n_pts = len(arm_l.point["position"])
    bad_skin = arm_l.replace(
        point={
            "skin_joint": np.full((n_pts, 1), 99, dtype=np.uint16),
            "skin_weight": np.ones((n_pts, 1), dtype=np.float32),
        }
    )
    rig = Skeleton(
        ("sh.L", "wr.L"),
        {
            "parent": [-1, 0],
            "translation": [[0.3, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "rotation": [[0, 0, 0, 1], [0, 0, 0, 1]],
            "scale": [[1, 1, 1], [1, 1, 1]],
            "inverse_bind": np.broadcast_to(np.eye(4, dtype=np.float32), (2, 4, 4)).copy(),
        },
    )
    with pytest.raises(ValueError, match="out of range"):
        body.body_proportion(
            layout=arm_layout,
            controls={"length_scale": {"arm.L": 1.2}},
            skin=bad_skin,
            skeleton=rig,
        )


def test_cuff_check_skeleton_midline_distance_and_input_validation() -> None:
    # Torso-only mesh (y=0.5 bottom loop with +1e-6 X noise, y=1.3 neck loop) with full 5-cuff skeleton.
    torso = _quad_tube([0.12, 0.06], [0.5, 1.3], x_center=1e-6, segs=12)
    joint_pos = {
        "neck": [0.0, 1.3, 0.0],
        "hand.L": [0.5, 0.8, 0.0],
        "hand.R": [-0.5, 0.8, 0.0],
        "foot.L": [0.09, 0.1, 0.0],
        "foot.R": [-0.09, 0.1, 0.0],
    }
    names = tuple(joint_pos)
    skel = Skeleton(
        names,
        {
            "parent": np.full(len(names), -1, dtype=np.int32),
            "translation": np.array([joint_pos[n] for n in names], dtype=np.float32),
            "rotation": np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (len(names), 1)),
            "scale": np.ones((len(names), 3), dtype=np.float32),
            "inverse_bind": np.broadcast_to(np.eye(4, dtype=np.float32), (len(names), 4, 4)).copy(),
        },
    )
    rep = body.cuff_check(torso, skeleton=skel)
    assert "neck" in rep["cuffs"]
    assert "wrist.L" not in rep["cuffs"]
    assert "wrist.R" not in rep["cuffs"]
    assert "ankle.L" not in rep["cuffs"]
    assert "ankle.R" not in rep["cuffs"]
    assert "loop_0" in rep["cuffs"]

    # Invalid symmetry_axis raises ValueError (never raw KeyError).
    with pytest.raises(ValueError, match="symmetry_axis"):
        body.cuff_check(torso, symmetry_axis="w")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="symmetry_axis"):
        body.cuff_check(torso, symmetry_axis=0)  # type: ignore[arg-type]

    # Boolean point IDs are rejected in both cuff_check and body_proportion.
    with pytest.raises(TypeError, match="boolean"):
        body.cuff_check(torso, cuffs={"b": [True, False]})
    with pytest.raises(TypeError, match="boolean"):
        body.cuff_check(torso, cuffs={"b": np.array([True, False])})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="boolean"):
        body.body_proportion(layout=LAYOUT, controls={}, bone=BONE, skin=torso, pinned_cuffs={"bad": [True, False]})

    # Bare str/bytes in pinned_cuffs or cuffs raises TypeError instead of iterating characters.
    with pytest.raises(TypeError, match="pinned_cuffs"):
        body.body_proportion(layout=LAYOUT, controls={}, bone=BONE, skin=torso, pinned_cuffs="cuff_neck")
    with pytest.raises(TypeError, match="pinned_cuffs"):
        body.body_proportion(layout=LAYOUT, controls={}, bone=BONE, skin=torso, pinned_cuffs=b"cuff_neck")
    with pytest.raises(TypeError, match="cuffs"):
        body.cuff_check(torso, cuffs="cuff_neck")  # type: ignore[arg-type]


def test_body_selectors_and_unknown_cuff_id_errors() -> None:
    from kata.algorithms import mesh  # noqa: PLC0415

    # 1. muscle_profile & muscle_shape with Selector expressions.
    five_row = Geometry.polygons(
        [[x, y, 0] for y in (0, 1, 2, 3, 4) for x in (-1, 1)],
        [[0, 1, 3, 2], [2, 3, 5, 4], [4, 5, 7, 6], [6, 7, 9, 8]],
        4,
        point_ids=[10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    ).replace(
        face={
            "region/origin_cap": np.array([True, False, False, False]),
            "region/insertion_cap": np.array([False, False, False, True]),
        },
        edge={
            "point": np.array([[0, 1], [8, 9]], dtype=np.uint32),
            "region/origin_line": [True, False],
            "region/insertion_line": [False, True],
        },
    )
    prof_sel, _ = body.muscle_profile(
        five_row,
        profile={
            "long_axis": [0, 1, 0],
            "width_axis": [1, 0, 0],
            "fixed": {"union": ["origin_line", "insertion_line"]},
            "width_scale": 1.5,
        },
    )
    prof_exp, _ = body.muscle_profile(
        five_row,
        profile={"long_axis": [0, 1, 0], "width_axis": [1, 0, 0], "fixed": [10, 11, 18, 19], "width_scale": 1.5},
    )
    np.testing.assert_array_equal(prof_sel.point["position"], prof_exp.point["position"])

    shape_cfg = {"width_axis": [1, 0, 0], "guide_m": [0.5, 0, 0]}
    shaped_sel, _ = body.muscle_shape(
        five_row,
        origin_ids={"intersect": ["origin_cap", "origin_line"]},
        insertion_ids={"intersect": ["insertion_cap", "insertion_line"]},
        shape=shape_cfg,
    )
    shaped_exp, _ = body.muscle_shape(five_row, origin_ids=[10, 11], insertion_ids=[18, 19], shape=shape_cfg)
    np.testing.assert_array_equal(shaped_sel.point["position"], shaped_exp.point["position"])

    # 2. cuff_check with edge Selector on cuffs & reference_cuffs, plus unknown ID -> ValueError (not KeyError).
    torso = _quad_tube([0.10, 0.06], [0.0, 1.0], segs=8)
    top_ring = list(range(8, 16))
    edges = np.array([[top_ring[k], top_ring[(k + 1) % 8]] for k in range(8)], dtype=np.uint32)
    torso = torso.replace(
        edge={
            "point": edges,
            "region/neck_a": [True] * 4 + [False] * 4,
            "region/neck_b": [False] * 4 + [True] * 4,
        }
    )
    head = _quad_tube([0.06, 0.08], [1.01, 1.2], segs=8)
    bot_ring = list(range(8))
    h_edges = np.array([[bot_ring[k], bot_ring[(k + 1) % 8]] for k in range(8)], dtype=np.uint32)
    head = head.replace(
        edge={
            "point": h_edges,
            "region/base_a": [True] * 4 + [False] * 4,
            "region/base_b": [False] * 4 + [True] * 4,
        }
    )
    rep_sel = body.cuff_check(
        torso,
        cuffs={"neck": {"union": ["neck_a", "neck_b"]}},
        reference=head,
        reference_cuffs={"neck": {"union": ["base_a", "base_b"]}},
    )
    assert rep_sel["cuffs"]["neck"]["vertex_count"] == 8
    assert rep_sel["alignment"]["neck"]["centroid_offset_m"] == pytest.approx(0.01, abs=1e-5)

    with pytest.raises(ValueError, match="unknown cuff point ID"):
        body.cuff_check(torso, cuffs={"bad": [0, 1, 99999]})
    with pytest.raises(ValueError, match="not a bare Selector"):
        body.cuff_check(torso, cuffs={"union": ["neck_a", "neck_b"]})
    with pytest.raises(ValueError, match="not a bare Selector"):
        body.cuff_check(torso, reference=head, reference_cuffs={"exclude": ["base_a"]})

    # 3. body_proportion with Selector pinned_cuffs (including mirror=True) and unknown ID -> ValueError.
    arm_l = _quad_tube([0.05, 0.05, 0.05], [0.0, 0.5, 1.0], x_center=0.3, segs=8)
    arm_r = _quad_tube([0.05, 0.05, 0.05], [0.0, 0.5, 1.0], x_center=-0.3, segs=8)
    arms, _ = mesh.combine(arm_l=arm_l, arm_r=arm_r)
    pos = arms.point["position"]
    ids = arms.point["id"]
    l_top_ids = [int(pid) for pid in ids[(pos[:, 0] > 0.0) & (pos[:, 1] > 0.99)].tolist()]
    r_top_ids = [int(pid) for pid in ids[(pos[:, 0] < 0.0) & (pos[:, 1] > 0.99)].tolist()]
    arms, _ = mesh.tag_region(arms, "wrist_l", line=l_top_ids, closed=True)
    arms, _ = mesh.tag_region(arms, "wrist_r", line=r_top_ids, closed=True)
    arm_layout = {
        "landmarks": {
            "sh.L": [0.3, 0.0, 0.0],
            "wr.L": [0.3, 1.0, 0.0],
            "sh.R": [-0.3, 0.0, 0.0],
            "wr.R": [-0.3, 1.0, 0.0],
        },
        "segments": [
            {"name": "arm.L", "axis": ["sh.L", "wr.L"], "kind": "long", "side": [0, 0, 1], "parts": []},
            {"name": "arm.R", "axis": ["sh.R", "wr.R"], "kind": "long", "side": [0, 0, 1], "parts": []},
        ],
        "ends": 0.1,
    }
    res_sel, rep_prop = body.body_proportion(
        layout=arm_layout,
        controls={"profiles": {"arm.L": {"width": 1.8, "depth": 1.8}}},
        skin=arms,
        mirror=True,
        pinned_cuffs={"l": {"union": ["wrist_l"]}, "r": {"union": ["wrist_r"]}},
        cuff_mode="fixed",
    )
    assert rep_prop["mirror"]["max_asymmetry_after_m"] < 1e-6
    np.testing.assert_allclose(res_sel["skin"].point["position"][pos[:, 1] > 0.99], pos[pos[:, 1] > 0.99], atol=0.0)
    with pytest.raises(ValueError, match="unknown cuff point ID"):
        body.body_proportion(layout=arm_layout, controls={}, skin=arms, pinned_cuffs={"bad": [99999]})
    with pytest.raises(ValueError, match="not a bare Selector"):
        body.body_proportion(layout=arm_layout, controls={}, skin=arms, pinned_cuffs={"exclude": ["wrist_l"]})

    for algo_id in ("body_proportion", "cuff_check", "muscle_profile", "muscle_shape"):
        assert "Selector" in registered(algo_id).spec["schemas"], algo_id


def test_body_tools_expose_typeddict_schemas_and_muscle_shape_reports_moved() -> None:
    prop_schemas = registered("body_proportion").spec["schemas"]
    assert {"ProportionLayoutSpec", "BodySegmentSpec", "ProportionControlsSpec", "ProportionProfileSpec"} <= set(
        prop_schemas
    )
    assert {"width", "depth"} <= set(prop_schemas["ProportionProfileSpec"])

    align_schemas = registered("structure_align").spec["schemas"]
    assert {
        "StructureLayoutSpec",
        "BodySegmentSpec",
        "StructureRuleSpec",
        "StructureBodySpec",
        "StructureMuscleSpec",
        "StructureAttachmentMoveSpec",
        "StructureFitSpec",
    } <= set(align_schemas)
    assert {"from", "passes"} == set(align_schemas["StructureBodySpec"])
    assert align_schemas["StructureFitSpec"]["rounds"]["range"] == ">= 1"
    assert prop_schemas["ProportionLayoutSpec"]["ends"]["range"] == "[0, 0.5)"

    prof_schemas = registered("muscle_profile").spec["schemas"]
    assert {"MuscleProfileSpec", "MuscleSectionSpec"} <= set(prof_schemas)
    assert {"at", "width_scale", "depth_scale", "guide_m", "roll_deg"} == set(prof_schemas["MuscleSectionSpec"])

    shape_schemas = registered("muscle_shape").spec["schemas"]
    assert {"MuscleShapeSpec", "MuscleSectionSpec"} <= set(shape_schemas)

    _, moved_rep = body.muscle_shape(
        STRIP, origin_ids=[10, 11], insertion_ids=[14, 15], shape={"width_axis": [1, 0, 0], "guide_m": [0, 0, 1]}
    )
    assert moved_rep["moved"] == 2
    _, noop_rep = body.muscle_shape(STRIP, origin_ids=[10, 11], insertion_ids=[14, 15], shape={"width_axis": [1, 0, 0]})
    assert noop_rep["moved"] == 0
