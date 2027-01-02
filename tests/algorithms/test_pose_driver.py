from pathlib import Path
from typing import Literal

import numpy as np
import pytest

import kata
from kata.algorithms import rig, skin, source
from kata.core.arguments import EulerTurn, Turn
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import pose_driver


def _make_helper_rig() -> Skeleton:
    s: Skeleton = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0]), ("hinge", [1.0, 0.0, 0.0])]])
    s = rig.append_chains(s, parent="hinge", chains=[[("slide_helper", [1.0, 0.2, 0.0])]])
    out: Skeleton = rig.append_chains(s, parent="hinge", chains=[[("rot_helper", [1.0, -0.2, 0.0])]])
    return out


def _pose_with_helpers(
    rest: Skeleton,
    *,
    angle_deg: float,
    slide_y: float = 0.0,
    slide_rot_deg: float = 0.0,
    rot_only_deg: float = 0.0,
) -> Skeleton:
    posed = rig.pose_skeleton(rest, turns={"hinge": {"axis": [0.0, 0.0, 1.0], "degrees": angle_deg}})
    trans = np.asarray(posed.joint["translation"], dtype=np.float32).copy()
    rots = np.asarray(posed.joint["rotation"], dtype=np.float32).copy()
    i_slide = rest.names.index("slide_helper")
    i_rot = rest.names.index("rot_helper")
    trans[i_slide, 1] += np.float32(slide_y)
    half_s = np.radians(slide_rot_deg) * 0.5
    rots[i_slide] = np.array([0.0, 0.0, np.sin(half_s), np.cos(half_s)], dtype=np.float32)
    half_r = np.radians(rot_only_deg) * 0.5
    rots[i_rot] = np.array([np.sin(half_r), 0.0, 0.0, np.cos(half_r)], dtype=np.float32)
    return Skeleton(rest.names, dict(posed.joint) | {"translation": trans, "rotation": rots})


def _assert_rigid_world_matrices(skel: Skeleton) -> None:
    worlds = rig.world_matrices(skel).astype(np.float64)
    for mat in worlds:
        lin = mat[:3, :3]
        np.testing.assert_allclose(lin.T @ lin, np.eye(3), atol=1e-5)
        assert float(np.linalg.det(lin)) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("kernel", ["wendland", "thin_plate", "multiquadric"])
def test_pose_driver_kernels_exact_rest_smooth_interp_and_no_shear(
    kernel: Literal["wendland", "thin_plate", "multiquadric"],
) -> None:
    rest = _make_helper_rig()
    samples = {
        "bend30": _pose_with_helpers(rest, angle_deg=30.0, slide_y=0.01, slide_rot_deg=10.0, rot_only_deg=15.0),
        "bend60": _pose_with_helpers(rest, angle_deg=60.0, slide_y=0.02, slide_rot_deg=20.0, rot_only_deg=30.0),
        "bend90": _pose_with_helpers(rest, angle_deg=90.0, slide_y=0.03, slide_rot_deg=30.0, rot_only_deg=45.0),
    }
    driver, report = rig.fit_pose_driver(
        rest,
        driver_joints=["hinge"],
        driven_joints=["slide_helper", "rot_helper"],
        morphs=["bend30", "bend60", "bend90"],
        samples=samples,
        kernel=kernel,
        regularization=1e-4,
    )

    # Rest pose reproduces identically even with non-zero regularization.
    assert report["training_error"]["rest_translation_mm"] == 0.0
    assert report["training_error"]["rest_rotation_deg"] == 0.0
    assert report["training_error"]["rest_morph_delta"] == 0.0
    assert report["training_error"]["max_translation_mm"] < 0.2
    assert report["training_error"]["max_rotation_deg"] < 0.2
    # Interior LOO samples stay tightly bounded across all kernels (endpoints extrapolate for compact Wendland).
    for interior in ("bend30", "bend60"):
        assert report["loo_error"]["per_sample"][interior]["translation_mm"] < 5.0
        assert report["loo_error"]["per_sample"][interior]["rotation_deg"] < 8.0
    if kernel != "wendland":
        assert report["loo_error"]["max_translation_mm"] < 5.0
        assert report["loo_error"]["max_rotation_deg"] < 8.0

    # Exportability cleanly splits rotation-only vs translating driven joints.
    exp = report["exportability"]
    assert exp["rotation_only_joints"] == ["rot_helper"]
    assert exp["vrm_constraint_candidates"] == ["rot_helper"]
    assert exp["translating_joints"] == ["slide_helper"]
    assert exp["requires_runtime_psd"] is True
    assert exp["max_translation_mm_by_joint"]["slide_helper"] == pytest.approx(30.0, abs=0.1)
    assert exp["max_translation_mm_by_joint"]["rot_helper"] == pytest.approx(0.0, abs=1e-3)

    # Rest evaluation reproduces rest skeleton bit-for-bit in matrices with zero active morphs.
    rest_pose, rest_rep = rig.eval_pose_driver(rest, driver)
    assert rest_rep["extrapolating"] is False
    assert rest_rep["warnings"] == []
    assert list(rest_pose.value["morphs"]) == []
    rest_skel = rig.pose_skeleton(rest, pose=rest_pose)
    np.testing.assert_allclose(rig.world_matrices(rest_skel), rig.world_matrices(rest), atol=1e-6)

    # Unseen intermediate 55 deg lies inside convex hull and smoothly interpolates between 30 and 60 deg.
    mid_pose, mid_rep = rig.eval_pose_driver(rest, driver, turns={"hinge": {"axis": [0.0, 0.0, 1.0], "degrees": 55.0}})
    assert mid_rep["extrapolating"] is False
    assert mid_rep["warnings"] == []
    assert mid_rep["nearest_sample"] == "bend60"
    mid_skel = rig.pose_skeleton(rest, pose=mid_pose)
    _assert_rigid_world_matrices(mid_skel)

    # Slide helper translation at 55 deg is smoothly near 55/90 * 0.03 = 0.01833 m.
    i_slide = rest.names.index("slide_helper")
    dy = float(mid_skel.joint["translation"][i_slide, 1] - rest.joint["translation"][i_slide, 1])
    assert 0.015 < dy < 0.022
    # Unit quaternion normalization holds strictly.
    for q in mid_skel.joint["rotation"]:
        assert float(np.linalg.norm(q)) == pytest.approx(1.0, abs=1e-6)
    # Morph weights are clamped to [0, 1] by default and peak near bend60.
    mw = mid_rep["morph_weights"]
    assert all(0.0 <= v <= 1.0 for v in mw.values())
    assert mw["bend60"] > mw["bend30"]
    assert mw["bend60"] > mw["bend90"]

    # Extrapolation outside the training convex hull (130 deg) triggers hull warning.
    ext_pose, ext_rep = rig.eval_pose_driver(rest, driver, turns={"hinge": {"axis": [0.0, 0.0, 1.0], "degrees": 130.0}})
    assert ext_rep["extrapolating"] is True
    assert ext_rep["hull_distance"] == pytest.approx(np.radians(40.0), abs=1e-3)
    assert len(ext_rep["warnings"]) == 1
    assert "convex hull" in ext_rep["warnings"][0]
    _assert_rigid_world_matrices(rig.pose_skeleton(rest, pose=ext_pose))


def test_pose_driver_dual_track_scalar_controls_and_unclamped_morphs() -> None:
    rest = _make_helper_rig()
    # Two samples at the same angle (0 deg vs pressure=1, and 90 deg vs 90 deg + pressure=1).
    samples = {
        "bend45": _pose_with_helpers(rest, angle_deg=45.0, slide_y=0.015, rot_only_deg=20.0),
        "bend90": _pose_with_helpers(rest, angle_deg=90.0, slide_y=0.030, rot_only_deg=40.0),
        "press": _pose_with_helpers(rest, angle_deg=0.0, slide_y=-0.020, slide_rot_deg=-15.0),
        "bend90_press": _pose_with_helpers(rest, angle_deg=90.0, slide_y=0.010, slide_rot_deg=-15.0, rot_only_deg=40.0),
    }
    controls = {
        "bend45": {"pressure": 0.0},
        "bend90": {"pressure": 0.0},
        "press": {"pressure": 1.0},
        "bend90_press": {"pressure": 1.0},
    }
    morph_weights = {
        "bend45": {"bulge": 0.5, "flatten": 0.0},
        "bend90": {"bulge": 1.0, "flatten": 0.0},
        "press": {"bulge": 0.0, "flatten": 1.0},
        "bend90_press": {"bulge": 1.0, "flatten": 1.0},
    }
    driver, report = rig.fit_pose_driver(
        rest,
        driver_joints=["hinge"],
        driven_joints=["slide_helper", "rot_helper"],
        morphs=["bulge", "flatten"],
        samples=samples,
        scalar_controls=controls,
        morph_weights=morph_weights,
        kernel="thin_plate",
        regularization=0.0,
    )
    assert report["controls"] == ["pressure"]
    assert report["training_error"]["max_translation_mm"] < 1e-4
    assert report["training_error"]["max_rotation_deg"] < 1e-4
    assert report["training_error"]["max_morph_delta"] < 1e-6

    # Evaluate unseen combined (55 deg, pressure=0.6): inside convex hull of [0, 90] x [0, 1].
    combo_pose, combo_rep = rig.eval_pose_driver(
        rest,
        driver,
        turns={"hinge": {"axis": [0.0, 0.0, 1.0], "degrees": 55.0}},
        controls={"pressure": 0.6},
    )
    assert combo_rep["extrapolating"] is False
    assert combo_rep["morph_weights"]["bulge"] == pytest.approx(55.0 / 90.0, abs=0.08)
    assert combo_rep["morph_weights"]["flatten"] == pytest.approx(0.6, abs=0.08)
    # Pressure shifts slide_y downward relative to unloaded 55 deg.
    free_pose, _ = rig.eval_pose_driver(
        rest, driver, turns={"hinge": {"axis": [0.0, 0.0, 1.0], "degrees": 55.0}}, controls={"pressure": 0.0}
    )
    i_slide = rest.names.index("slide_helper")
    y_combo = rig.pose_skeleton(rest, pose=combo_pose).joint["translation"][i_slide, 1]
    y_free = rig.pose_skeleton(rest, pose=free_pose).joint["translation"][i_slide, 1]
    assert y_combo < y_free - 0.008

    # Unclamped morph option permits values > 1.0 under extrapolation.
    _, clamped_rep = rig.eval_pose_driver(rest, driver, controls={"pressure": 1.5}, clamp_morphs=True)
    _, unclamped_rep = rig.eval_pose_driver(rest, driver, controls={"pressure": 1.5}, clamp_morphs=False)
    assert clamped_rep["extrapolating"] is True
    assert clamped_rep["morph_weights"]["flatten"] == pytest.approx(1.0)
    assert unclamped_rep["morph_weights"]["flatten"] > 1.1


def test_pose_driver_multi_dof_and_input_modes_and_bake() -> None:
    rest = _make_helper_rig()
    # Multi-axis 3D rotations on a single ball joint.
    samples = {
        "pitch": _pose_with_helpers(rest, angle_deg=0.0, rot_only_deg=20.0),
        "yaw": rig.pose_skeleton(rest, turns={"hinge": {"axis": [0.0, 1.0, 0.0], "degrees": 60.0}}),
        "roll": rig.pose_skeleton(rest, turns={"hinge": {"axis": [0.0, 0.0, 1.0], "degrees": 60.0}}),
    }
    # Give pitch an actual X rotation so features are distinct.
    pitch_base = rig.pose_skeleton(rest, turns={"hinge": {"axis": [1.0, 0.0, 0.0], "degrees": 60.0}})
    i_rot = rest.names.index("rot_helper")
    p_rots = np.asarray(pitch_base.joint["rotation"], dtype=np.float32).copy()
    p_rots[i_rot] = np.array([0.0, np.sin(0.25), 0.0, np.cos(0.25)], dtype=np.float32)
    samples["pitch"] = Skeleton(rest.names, dict(pitch_base.joint) | {"rotation": p_rots})

    driver, report = rig.fit_pose_driver(
        rest,
        driver_joints=["hinge"],
        driven_joints=["rot_helper"],
        samples=samples,
        regularization=0.0,
    )
    assert report["exportability"]["requires_runtime_psd"] is False
    assert report["exportability"]["vrm_constraint_candidates"] == ["rot_helper"]

    # Evaluate using posed Skeleton, pose Data, and skin_sample Data inputs interchangeably.
    pose_from_skel, rep_skel = rig.eval_pose_driver(rest, driver, pose=samples["pitch"])
    pose_from_turns, _ = rig.eval_pose_driver(rest, driver, turns={"hinge": {"axis": [1.0, 0.0, 0.0], "degrees": 60.0}})
    assert rep_skel["nearest_sample"] == "pitch"
    assert rep_skel["nearest_distance"] < 1e-5
    skel_a = rig.pose_skeleton(rest, pose=pose_from_skel)
    skel_b = rig.pose_skeleton(rest, pose=pose_from_turns)
    np.testing.assert_allclose(rig.world_matrices(skel_a), rig.world_matrices(skel_b), atol=1e-5)

    # Bake through pose_skeleton yields exact identity world @ inverse_bind.
    baked = rig.pose_skeleton(rest, pose=pose_from_turns, bake=True)
    np.testing.assert_allclose(
        rig.world_matrices(baked) @ baked.joint["inverse_bind"],
        np.tile(np.eye(4), (len(rest.names), 1, 1)),
        atol=1e-5,
    )


def _make_symmetric_cubes() -> tuple[Geometry, Skeleton]:
    skel: Skeleton = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0])]])
    skel = rig.append_chains(
        skel,
        parent="root",
        chains=[[("segment.L", [0.4, 0.5, 0.0])], [("segment.R", [-0.4, 0.5, 0.0])]],
    )
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    pts: list[list[float]] = []
    quads: list[list[int]] = []
    face_left: list[bool] = []
    sj: list[list[int]] = []
    for side_idx, cx in ((1, 0.4), (2, -0.4)):
        base = len(pts)
        pts.extend([[cx + dx, 0.5 + dy, dz] for dx in (-0.08, 0.08) for dy in (-0.08, 0.08) for dz in (-0.08, 0.08)])
        sj.extend([[side_idx]] * 8)
        quads.extend([[base + a, base + b, base + c, base + d] for a, b, c, d in faces])
        face_left.extend([side_idx == 1] * len(faces))
    geom = Geometry.polygons(pts, quads, 4).replace(
        point={"skin_joint": np.asarray(sj, dtype=np.uint16), "skin_weight": np.ones((len(pts), 1), dtype=np.float32)},
        face={"region/left_side": face_left},
        whole={"joints": list(skel.names)},
    )
    return geom, skel


def test_propose_helpers_symmetric_midline_regional_and_no_hallucination() -> None:
    geom, skel = _make_symmetric_cubes()
    moved_both = geom.point["position"].copy()
    moved_both[:, 1] += 0.03
    sample_both = skin.skin_sample(geom.replace(point={"position": moved_both}), skel)
    ext_sym, rep_sym = rig.propose_helpers(
        geom, skel, max_helpers=4, min_error_m=0.005, symmetry_axis="x", s=sample_both
    )
    assert len(rep_sym["added"]) == 2
    by_name = {entry["name"]: entry for entry in rep_sym["added"]}
    assert set(by_name) == {"helper.segment.0.L", "helper.segment.0.R"}
    assert by_name["helper.segment.0.L"]["parent"] == "segment.L"
    assert by_name["helper.segment.0.R"]["parent"] == "segment.R"
    np.testing.assert_allclose(by_name["helper.segment.0.L"]["pivot"], [0.4, 0.5, 0.0], atol=1e-5)
    np.testing.assert_allclose(by_name["helper.segment.0.R"]["pivot"], [-0.4, 0.5, 0.0], atol=1e-5)

    # Re-running propose_helpers on the already-extended skeleton increments index without collision.
    ext_again, rep_again = rig.propose_helpers(
        skin.extend_joints(geom, ext_sym), ext_sym, max_helpers=4, min_error_m=0.005, symmetry_axis="x", s=sample_both
    )
    assert {e["name"] for e in rep_again["added"]} == {"helper.segment.1.L", "helper.segment.1.R"}
    assert len(ext_again.names) == len(ext_sym.names) + 2

    # Region scope restricts proposals strictly to left_side.
    _, rep_reg = rig.propose_helpers(
        geom, skel, max_helpers=4, min_error_m=0.005, symmetry_axis="x", region="left_side", s=sample_both
    )
    assert [e["name"] for e in rep_reg["added"]] == ["helper.segment.0.L"]

    # Error strictly below threshold adds zero helpers and returns skeleton unchanged.
    small = geom.point["position"].copy()
    small[:, 1] += 0.001
    sample_small = skin.skin_sample(geom.replace(point={"position": small}), skel)
    ext_none, rep_none = rig.propose_helpers(
        geom, skel, max_helpers=4, min_error_m=0.005, symmetry_axis="x", s=sample_small
    )
    assert rep_none["added"] == []
    assert ext_none.names == skel.names

    # Midline bulge on a strip with symmetry_axis="x" produces a single centered helper without .L/.R.
    mid_skel: Skeleton = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0])]])
    strip_xs = [-0.5, -0.05, 0.05, 0.5]
    mid_pts = [[x, y, 0.0] for y in (0.0, 0.1) for x in strip_xs]
    mid_quads = [[i, i + 1, i + 5, i + 4] for i in range(3)]
    mid_geo = skin.bind_rigid(Geometry.polygons(mid_pts, mid_quads, 4), mid_skel, joint="root")
    mid_pos = mid_geo.point["position"].copy()
    mid_pos[[1, 2, 5, 6], 2] += 0.02
    mid_moved = mid_geo.replace(point={"position": mid_pos})
    _, rep_mid = rig.propose_helpers(
        mid_geo, mid_skel, max_helpers=4, min_error_m=0.005, symmetry_axis="x", m=skin.skin_sample(mid_moved, mid_skel)
    )
    assert [e["name"] for e in rep_mid["added"]] == ["helper.root.0"]
    assert rep_mid["added"][0]["pivot"][0] == pytest.approx(0.0, abs=1e-7)


def test_bind_rigid_full_regional_and_refusals() -> None:
    skel: Skeleton = rig.append_chains(
        chains=[[("root", [0.0, 0.0, 0.0]), ("part_a", [1.0, 0.0, 0.0]), ("part_b", [2.0, 0.0, 0.0])]]
    )
    g = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
        [[0, 1, 2, 3], [1, 4, 5, 2]],
        4,
    ).replace(face={"region/right": [False, True], "region/all": [True, True], "region/empty": [False, False]})

    # Full-mesh rigid bind on unskinned mesh.
    full = skin.bind_rigid(g, skel, joint="part_a")
    assert full.whole["joints"] == skel.names
    np.testing.assert_array_equal(full.point["skin_joint"], np.full((6, 1), 1, dtype=np.uint16))
    np.testing.assert_array_equal(full.point["skin_weight"], np.ones((6, 1), dtype=np.float32))

    # Region-scoped bind overwrites only region vertices and preserves untouched vertices bit-for-bit.
    multi = full.replace(
        point={
            "skin_joint": np.tile([0, 1], (6, 1)).astype(np.uint16),
            "skin_weight": np.tile([0.37, 0.63], (6, 1)).astype(np.float32),
        }
    )
    partial = skin.bind_rigid(multi, skel, joint="part_b", region="right")
    assert partial.whole["joints"] == skel.names
    # Vertices 0 and 3 are outside region/right and remain bit-for-bit untouched.
    np.testing.assert_array_equal(partial.point["skin_joint"][[0, 3]], multi.point["skin_joint"][[0, 3]])
    np.testing.assert_array_equal(partial.point["skin_weight"][[0, 3]], multi.point["skin_weight"][[0, 3]])
    # Vertices 1, 2, 4, 5 are inside region/right -> 100% on part_b (index 2).
    np.testing.assert_array_equal(partial.point["skin_joint"][[1, 2, 4, 5]], [[2, 0]] * 4)
    np.testing.assert_array_equal(partial.point["skin_weight"][[1, 2, 4, 5]], [[1.0, 0.0]] * 4)

    # Full-covering region succeeds even on unskinned geometry.
    all_reg = skin.bind_rigid(g, skel, joint="root", region="all")
    np.testing.assert_array_equal(all_reg.point["skin_joint"], np.zeros((6, 1), dtype=np.uint16))

    # Refusals: unknown joint, partial unskinned region, empty region, palette mismatch.
    with pytest.raises(ValueError, match="unknown joint 'missing'"):
        skin.bind_rigid(g, skel, joint="missing")
    with pytest.raises(ValueError, match="unbound"):
        skin.bind_rigid(g, skel, joint="part_b", region="right")
    with pytest.raises(ValueError, match="no vertices"):
        skin.bind_rigid(full, skel, joint="part_b", region="empty")
    stale = full.replace(whole={"joints": ("stale",)})
    with pytest.raises(ValueError, match="different joint palette"):
        skin.bind_rigid(stale, skel, joint="part_b", region="right")


def test_pose_driver_validation_and_recipe_save_open_round_trip(tmp_path: Path) -> None:
    rest = _make_helper_rig()
    s1 = _pose_with_helpers(rest, angle_deg=45.0, slide_y=0.02)
    s2 = _pose_with_helpers(rest, angle_deg=45.0, slide_y=0.04)
    # Duplicate driver features without scalar_controls are rejected with guidance.
    with pytest.raises(ValueError, match="scalar_controls"):
        rig.fit_pose_driver(rest, driver_joints=["hinge"], driven_joints=["slide_helper"], samples={"a": s1, "b": s2})
    # Overlapping driver and driven joints are rejected.
    with pytest.raises(ValueError, match="disjoint"):
        rig.fit_pose_driver(rest, driver_joints=["hinge"], driven_joints=["hinge"], samples={"a": s1})
    # Unknown morph name is rejected.
    with pytest.raises(ValueError, match="morph"):
        rig.fit_pose_driver(rest, driver_joints=["hinge"], morphs=["nonexistent"], samples={"a": s1})

    # Full Character recipe DAG with save/open round-trip.
    lib = kata.Library(tmp_path / "lib")
    tri = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2])
    mesh_asset = lib.add("tri", tri, kind="geometry", source="test", author="test", license="MIT")
    c = kata.Character(lib)
    c = c.apply(source.load, "mesh", id="load", value=mesh_asset)
    c = c.apply(
        rig.append_chains,
        "rig",
        id="skel",
        chains=[[("root", [0.0, 0.0, 0.0]), ("hinge", [1.0, 0.0, 0.0]), ("helper", [1.0, 0.2, 0.0])]],
    )
    c = c.apply(skin.bind_rigid, "mesh", id="bind", skeleton="rig", joint="hinge")
    c = c.apply(
        rig.pose_skeleton,
        "sample_90",
        id="pose_90",
        skeleton="rig",
        turns={"hinge": {"axis": [0.0, 0.0, 1.0], "degrees": 90.0}},
    )
    c = c.apply(
        rig.fit_pose_driver,
        "driver",
        id="fit_drv",
        skeleton="rig",
        driver_joints=["hinge"],
        driven_joints=["helper"],
        bend90="sample_90",
    )
    c = c.apply(
        rig.eval_pose_driver,
        "eval_pose",
        id="eval_45",
        skeleton="rig",
        driver="driver",
        turns={"hinge": {"axis": [0.0, 0.0, 1.0], "degrees": 45.0}},
    )
    c = c.apply(rig.pose_skeleton, "posed_rig", id="apply_45", skeleton="rig", pose="eval_pose")

    save_dir = tmp_path / "char"
    kata.save(c, save_dir)
    reopened = kata.open(save_dir, lib)
    posed_orig = c["posed_rig"]
    posed_re = reopened["posed_rig"]
    assert isinstance(posed_orig, Skeleton)
    assert isinstance(posed_re, Skeleton)
    np.testing.assert_allclose(rig.world_matrices(posed_orig), rig.world_matrices(posed_re), atol=1e-6)


def test_pose_driver_edge_modes_composition_and_refusals() -> None:
    rest = _make_helper_rig()
    # Explicit rest sample is deduplicated cleanly; non-zero target at zero feature is refused.
    bent = _pose_with_helpers(rest, angle_deg=90.0, slide_y=0.02)
    drv_rest, rep_rest = rig.fit_pose_driver(
        rest, driver_joints=["hinge"], driven_joints=["slide_helper"], samples={"rest": rest, "bend": bent}
    )
    assert rep_rest["training_error"]["rest_translation_mm"] == 0.0
    bad_rest = _pose_with_helpers(rest, angle_deg=0.0, slide_y=0.02)
    with pytest.raises(ValueError, match="scalar_controls"):
        rig.fit_pose_driver(rest, driver_joints=["hinge"], driven_joints=["slide_helper"], samples={"bad": bad_rest})

    # Pure scalar-control driver (driver_joints=()) and morphs-only driver (driven_joints=()).
    drv_ctrl, _ = rig.fit_pose_driver(
        rest,
        driver_joints=(),
        driven_joints=["slide_helper"],
        samples={"press": bad_rest},
        scalar_controls={"press": {"pressure": 1.0}},
        regularization=0.0,
    )
    p_half, _ = rig.eval_pose_driver(rest, drv_ctrl, controls={"pressure": 0.5})
    assert rig.pose_skeleton(rest, pose=p_half).joint["translation"][2, 1] > rest.joint["translation"][2, 1] + 0.005

    drv_morph, rep_morph = rig.fit_pose_driver(
        rest, driver_joints=["hinge"], morphs=["bend"], samples={"bend": bent}, regularization=0.0
    )
    assert rep_morph["exportability"]["requires_runtime_psd"] is True
    p_m, r_m = rig.eval_pose_driver(rest, drv_morph, turns={"hinge": {"axis": [0.0, 0.0, 1.0], "degrees": 90.0}})
    assert r_m["morph_weights"]["bend"] == pytest.approx(1.0, abs=1e-5)
    assert p_m.value["morphs"][0]["morph"] == "bend"

    # Composition: combine pose_driver with twist_chain drivers in pose_skeleton and cascade two drivers.
    twist_out = rig.twist_chain(rest, "root", "hinge", count=1)
    tw_skel, tw_drivers = twist_out["skeleton"], twist_out["drivers"]
    assert isinstance(tw_skel, Skeleton)
    p_comb, _ = rig.eval_pose_driver(tw_skel, drv_rest, turns={"hinge": {"axis": [1.0, 0.0, 0.0], "degrees": 60.0}})
    posed_tw = rig.pose_skeleton(tw_skel, pose=p_comb, drivers=tw_drivers)
    _assert_rigid_world_matrices(posed_tw)
    # Cascade a second morph driver on top of p_comb.
    p_casc, _ = rig.eval_pose_driver(tw_skel, drv_morph, pose=p_comb)
    assert p_casc.value["transforms"] == p_comb.value["transforms"]

    # Refusals on eval_pose_driver and propose_helpers.
    with pytest.raises(ValueError, match="pose driver Data"):
        rig.eval_pose_driver(rest, Data({"kind": "other"}))
    with pytest.raises(ValueError, match="unknown control"):
        rig.eval_pose_driver(rest, drv_rest, controls={"missing": 1.0})
    with pytest.raises(ValueError, match="Choose turns or pose"):
        rig.eval_pose_driver(rest, drv_rest, turns={"hinge": {"axis": [0, 0, 1], "degrees": 10}}, pose=p_m)
    with pytest.raises(ValueError, match="driven joint"):
        rig.eval_pose_driver(rest, drv_rest, turns={"slide_helper": {"axis": [0, 0, 1], "degrees": 10}})
    bare = Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2])
    samp = skin.skin_sample(bare, rest)
    with pytest.raises(ValueError, match="skinned geometry"):
        rig.propose_helpers(bare, rest, s=samp)
    bound_bare = skin.bind_rigid(bare, rest, joint="root")
    with pytest.raises(ValueError, match="max_helpers"):
        rig.propose_helpers(bound_bare, rest, max_helpers=0, s=samp)
    with pytest.raises(ValueError, match="min_error_m"):
        rig.propose_helpers(bound_bare, rest, min_error_m=-0.01, s=samp)
    with pytest.raises(ValueError, match="symmetry_axis"):
        rig.propose_helpers(bound_bare, rest, symmetry_axis="w", s=samp)
    with pytest.raises(ValueError, match="at least one"):
        rig.propose_helpers(bound_bare, rest)


@pytest.mark.parametrize("space", ["model", "local"])
@pytest.mark.parametrize("turn", [{"axis": "x", "degrees": 48}, {"z": -22, "x": 48, "y": 14}])
def test_driver_replays_turns_and_helper_offsets_on_scaled_rest_frames(
    space: Literal["model", "local"],
    turn: Turn | EulerTurn,
) -> None:
    chain = rig.append_chains(
        chains=[[("root", [0, 0, 0]), ("hinge", [1, 0, 0]), ("helper", [1, 0.4, 0]), ("tip", [1, 0.7, 0])]]
    )
    tilted = rig.pose_skeleton(chain, turns={"root": {"z": 37}, "helper": {"y": -37}, "hinge": {"x": 19}})
    scales = [[1, 2, 1], [2, 1, 1], [1, 1, 1], [1, 1, 1]]
    rest = rig.pose_skeleton(Skeleton(chain.names, dict(tilted.joint) | {"scale": scales}), bake=True)
    turns: dict[str, Turn | EulerTurn] = {"hinge": turn, "root": {"x": 14}}
    primary = rig.pose_skeleton(rest, turns=turns, space=space)
    target = rig.pose_skeleton(primary, turns={"helper": {"z": 60}}, space="local")
    offsets = rest.joint["translation"].copy()
    offsets[2] += [0.012, -0.09, 0.04]
    target = Skeleton(rest.names, dict(target.joint) | {"translation": offsets})
    driver, _ = rig.fit_pose_driver(
        rest, driver_joints=["hinge"], driven_joints=["helper"], samples={"one": target}, regularization=0
    )
    result, report = rig.eval_pose_driver(rest, driver, turns=turns, space=space)
    assert report["nearest_distance"] == pytest.approx(0, abs=1e-6)
    assert report["nearest_sample"] == "one"
    transforms = result.value["transforms"]
    assert transforms["helper"]["local"] is True
    assert set(transforms["helper"]) == {"local", "rotation", "move"}
    for replay in (rig.pose_skeleton(rest, pose=result), rig.pose_skeleton(rest, transforms=transforms)):
        np.testing.assert_array_equal(replay.joint["scale"], scales)
        np.testing.assert_array_equal(replay.joint["inverse_bind"], rest.joint["inverse_bind"])
        np.testing.assert_allclose(replay.joint["translation"], offsets, atol=1e-6)
        np.testing.assert_allclose(rig.world_matrices(replay), rig.world_matrices(target), atol=2e-6)
    baked = rig.pose_skeleton(rest, pose=result, bake=True)
    np.testing.assert_allclose(
        rig.world_matrices(baked) @ baked.joint["inverse_bind"], np.tile(np.eye(4), (4, 1, 1)), atol=2e-6
    )


def test_local_moves_use_rest_axes_before_joint_rotation_and_follow_the_parent() -> None:
    rest = rig.pose_skeleton(_make_helper_rig(), turns={"slide_helper": {"z": 90}}, bake=True)
    sample = Data(
        {
            "transforms": {
                "hinge": {"rotation": [0, 0, 90]},
                "slide_helper": {"local": True, "move": [0.1, 0, 0], "rotation": [90, 0, 0]},
            },
            "morphs": [{"morph": "crease", "weight": 0.75}, {"morph": "keep", "weight": 0.1, "slot": "part"}],
        }
    )
    drv, _ = rig.fit_pose_driver(
        rest,
        driver_joints=["hinge"],
        driven_joints=["slide_helper"],
        morphs=["crease"],
        example=sample,
        regularization=0,
    )
    for pose in (sample, skin.skin_sample(Geometry.polygons([[0, 0, 0]], []), rig.pose_skeleton(rest, pose=sample))):
        out, report = rig.eval_pose_driver(rest, drv, pose=pose)
        assert report["morph_weights"]["crease"] == pytest.approx(0.75, abs=1e-6)
        if pose is sample:
            assert out.value["morphs"][0] == sample.value["morphs"][1]
        np.testing.assert_allclose(out.value["transforms"]["slide_helper"]["move"], [0.1, 0, 0], atol=1e-6)
        replay = rig.pose_skeleton(rest, pose=out)
        np.testing.assert_allclose(replay.joint["translation"][2], [0, 0.3, 0], atol=1e-6)
        np.testing.assert_allclose(rig.world_matrices(replay)[2, :3, 3], [0.7, 0, 0], atol=1e-6)
        np.testing.assert_allclose(rig.world_matrices(replay)[2, :3, 1], [0, 0, 1], atol=1e-6)


@pytest.mark.parametrize("kernel", ["wendland", "thin_plate", "multiquadric"])
def test_rest_only_and_single_sample(kernel: Literal["wendland", "thin_plate", "multiquadric"]) -> None:
    rest = _make_helper_rig()
    drv, rep = rig.fit_pose_driver(
        rest, driver_joints=["hinge"], driven_joints=["slide_helper"], kernel=kernel, a=rest, b=rest
    )
    assert rep["loo_error"]["per_sample"] == {}
    pose, report = rig.eval_pose_driver(rest, drv, turns={"hinge": {"y": 25}})
    assert report["extrapolating"]
    assert report["hull_distance"] == pytest.approx(np.radians(25))
    assert "slide_helper" not in pose.value["transforms"]
    target = _pose_with_helpers(rest, angle_deg=50, slide_y=0.04, slide_rot_deg=22)
    drv, rep = rig.fit_pose_driver(
        rest, driver_joints=["hinge"], driven_joints=["slide_helper"], kernel=kernel, regularization=0, a=target
    )
    assert rep["loo_error"]["per_sample"]["a"]["translation_mm"] == pytest.approx(40)
    pose, report = rig.eval_pose_driver(rest, drv, turns={"hinge": {"z": 50}})
    assert not report["extrapolating"]
    np.testing.assert_allclose(
        rig.world_matrices(rig.pose_skeleton(rest, pose=pose)), rig.world_matrices(target), atol=1e-6
    )
    neg = Skeleton(rest.names, dict(target.joint) | {"rotation": -target.joint["rotation"]})
    with pytest.raises(ValueError, match="identical driver features"):
        rig.fit_pose_driver(
            rest, driver_joints=["hinge"], driven_joints=["slide_helper"], kernel=kernel, a=target, b=neg
        )


def test_driver_invalid_controls_turns_and_scalars() -> None:
    rest = _make_helper_rig()
    driver, _ = rig.fit_pose_driver(rest, driver_joints=[], morphs=["a"], scalar_controls={"a": {"load": 1}}, a=rest)
    for bad in (True, np.bool_(0), np.nan, np.inf, "2"):
        error = ValueError if isinstance(bad, float) else TypeError
        for key in ("radius", "regularization"):
            with pytest.raises(error, match=key):
                rig.fit_pose_driver(rest, driver_joints=["hinge"], morphs=["a"], a=rest, **{key: bad})
        with pytest.raises(error, match="scalar_controls"):
            rig.fit_pose_driver(rest, driver_joints=[], morphs=["a"], scalar_controls={"a": {"load": bad}}, a=rest)
        with pytest.raises(error, match="morph_weights"):
            rig.fit_pose_driver(rest, driver_joints=["hinge"], morph_weights={"a": {"m": bad}}, a=rest)
        with pytest.raises(error, match="controls"):
            rig.eval_pose_driver(rest, driver, controls={"load": bad})
        with pytest.raises(ValueError, match="turns"):
            rig.eval_pose_driver(rest, driver, turns={"hinge": {"z": bad}})
    for bad_space in ("world", True):
        with pytest.raises(ValueError, match="space"):
            rig.eval_pose_driver(rest, driver, turns={}, space=bad_space)
    with pytest.raises(ValueError, match="applies to turns"):
        rig.eval_pose_driver(rest, driver, space="local", pose=rest)
    with pytest.raises(TypeError, match="clamp_morphs"):
        rig.eval_pose_driver(rest, driver, clamp_morphs=1)
    with pytest.raises(TypeError, match="clamp_morphs"):
        rig.fit_pose_driver(rest, driver_joints=["hinge"], morphs=["a"], a=rest, clamp_morphs=0)
    with pytest.raises(ValueError, match="scale"):
        rig.pose_skeleton(rest, pose=Data({"transforms": {"hinge": {"scale": 2}}}))
    with pytest.raises(ValueError, match="joint scale"):
        rig.eval_pose_driver(
            rest, driver, pose=Skeleton(rest.names, dict(rest.joint) | {"scale": 2 * rest.joint["scale"]})
        )
    with pytest.raises(ValueError, match="pose driver"):
        rig.eval_pose_driver(rest, Data({"kind": "pose_driver"}))


def test_rigid_bind_and_proposal_preserve_inputs_and_region_scope() -> None:
    geo, skel = _make_symmetric_cubes()
    old = {key: col.copy() for key, col in geo.point.items()}
    bound = skin.bind_rigid(geo, skel, joint="root", region="region/left_side")
    np.testing.assert_array_equal(bound.point["skin_joint"][:, 0], [0] * 8 + [2] * 8)
    np.testing.assert_array_equal(bound.point["skin_weight"].sum(axis=1), 1)
    sample = skin.skin_sample(geo.replace(point={"position": geo.point["position"] + [0, 0.04, 0]}), skel)
    matrices = sample.arrays["matrices"].copy()
    rev = Data(
        sample.value,
        dict(sample.arrays) | {"id": sample.arrays["id"][::-1], "position": sample.arrays["position"][::-1]},
    )
    ext, report = rig.propose_helpers(bound, skel, region="region/left_side", max_helpers=1, a=rev)
    assert report["vertices_over_threshold"] == 8
    assert report["added"][0]["parent"] == "root"
    assert ext.names[:-1] == skel.names
    np.testing.assert_array_equal(sample.arrays["matrices"], matrices)
    for key, col in old.items():
        np.testing.assert_array_equal(geo.point[key], col)
    for bad in (True, np.bool_(0)):
        with pytest.raises(TypeError, match="max_helpers"):
            rig.propose_helpers(bound, skel, max_helpers=bad, a=sample)
        with pytest.raises(TypeError, match="min_error_m"):
            rig.propose_helpers(bound, skel, min_error_m=bad, a=sample)
    with pytest.raises(ValueError, match="region"):
        skin.bind_rigid(geo, skel, joint="root", region="unknown")
    with pytest.raises(ValueError, match="point ID"):
        rig.propose_helpers(bound, skel, a=Data(sample.value, dict(sample.arrays) | {"id": sample.arrays["id"] + 1}))
    with pytest.raises(ValueError, match="id"):
        rig.propose_helpers(bound, skel, a=Data(sample.value, {k: v for k, v in sample.arrays.items() if k != "id"}))
    with pytest.raises(ValueError, match="matrices"):
        rig.propose_helpers(bound, skel, a=Data(sample.value, dict(sample.arrays) | {"matrices": matrices[:1]}))
    with pytest.raises(ValueError, match="zero total"):
        rig.propose_helpers(bound.replace(point={"skin_weight": np.zeros((16, 1))}), skel, a=sample)
    with pytest.raises(ValueError, match="zero total"):
        skin.bind_rigid(geo.replace(point={"skin_weight": np.zeros((16, 1))}), skel, joint="root", region="left_side")


def test_empty_rigid_bind_and_helper_proposal() -> None:
    rest = _make_helper_rig()
    empty = Geometry.polygons(np.empty((0, 3)), [])
    bound = skin.bind_rigid(empty, rest, joint="hinge")
    assert bound.point["skin_weight"].shape == bound.point["skin_joint"].shape == (0, 1)
    unchanged, report = rig.propose_helpers(bound, rest, a=skin.skin_sample(empty, rest))
    assert unchanged is rest
    assert report["added"] == []
    assert report["max_error_m"] == 0


def test_hull_distance_with_unequal_control_ranges() -> None:
    rest = Skeleton()
    driver, _ = rig.fit_pose_driver(
        rest,
        driver_joints=[],
        morphs=["a", "b"],
        samples={"a": rest, "b": rest},
        scalar_controls={"a": {"x": 1}, "b": {"y": 0.01}},
        kernel="thin_plate",
    )
    _, inside = rig.eval_pose_driver(rest, driver, controls={"x": 0.2, "y": 0.005})
    assert inside["hull_distance"] == pytest.approx(0, abs=1e-10)
    assert inside["warnings"] == []
    _, outside = rig.eval_pose_driver(rest, driver, controls={"x": 0.2, "y": 0.015})
    assert outside["hull_distance"] == pytest.approx(0.007 / np.hypot(1, 0.01))
    assert outside["extrapolating"]


def test_hull_boundary_step_preserves_interior_query() -> None:
    # The query is the convex combination (11*a + 5*c + 5*d) / 21.
    points = np.array([[1, 1, 0], [-1, 1, 1], [20, 1, -20], [1.1, -1.1, -1.09], [1.1, -1.1, -1.11]])
    query = -points[0]
    rest = Skeleton()
    samples = dict.fromkeys("abcd", rest)
    driver, _ = rig.fit_pose_driver(
        rest,
        driver_joints=[],
        morphs=list(samples),
        samples=samples,
        scalar_controls={
            name: dict(zip("xyz", point.tolist(), strict=True))
            for name, point in zip(samples, points[1:] + query, strict=True)
        },
        kernel="thin_plate",
    )
    _, report = rig.eval_pose_driver(rest, driver, controls=dict(zip("xyz", query.tolist(), strict=True)))
    assert report["hull_distance"] == 0.0
    assert report["extrapolating"] is False
    assert report["warnings"] == []


def test_hull_distance_after_projection_onto_a_boundary_in_four_dimensions() -> None:
    rng = np.random.default_rng(123)
    for _ in range(500):
        scale, length, spread, height = rng.uniform([1, 15, 0.01, 0], [1.5, 30, 0.9, 1])
        # The first triangle projects onto its opposite edge. The final hull contains (0, 0, 0, height).
        points = np.array(
            [
                [1, 1, 0, height],
                [-1, 1, 1, height],
                [length, 1, -length, height],
                [scale, -scale, -scale + spread, height],
                [scale, -scale, -scale - spread, height],
            ]
        )
        proximity = pose_driver.query_proximity(points - points[0], list("abcde"), -points[0])
        assert proximity.hull_distance == pytest.approx(height, abs=1e-12)


def test_small_hull_distance_survives_a_distant_vertex() -> None:
    centers = np.array([[0.0, 0.0], [1e10, 0.0]])
    proximity = pose_driver.query_proximity(centers, ["rest", "a"], np.array([1.0, 1e-7]))
    assert proximity.hull_distance == pytest.approx(1e-7)


def test_a_pose_names_no_joint_that_only_its_parents_move() -> None:
    """Rounding of far places must not count as a move: a helper joint may then no longer follow its driver."""
    chain = [(f"j{i}", [0.3 * i, 7 - 0.1 * i, 0.2 * i]) for i in range(12)]
    s = rig.append_chains(chains=[[("base", [0, 7, 0]), *chain[1:]]])
    raised = rig.pose_skeleton(s, turns={"j3": {"z": 60}})
    driver, _ = rig.fit_pose_driver(s, driver_joints=["j3"], morph_weights={"up": {"up": 1.0}}, up=raised)
    for degrees in np.linspace(3, 80, 12):
        pose, _ = rig.eval_pose_driver(s, driver, turns={"base": {"y": float(degrees)}, "j3": {"z": 20}})
        assert set(pose.value["transforms"]) == {"base", "j3"}


def test_a_character_poses_alike_with_its_pose_driver_in_any_slot() -> None:
    s = rig.append_chains(chains=[[("root", [0, 0, 0]), ("mid", [0, 1, 0]), ("low", [0, 2, 0]), ("tip", [0, 3, 0.1])]])
    raised = rig.pose_skeleton(s, turns={"mid": {"z": 60}})
    driver, _ = rig.fit_pose_driver(s, driver_joints=["mid"], morph_weights={"up": {"up": 1.0}}, up=raised)
    g = Geometry.polygons([[0, 1.5, 0], [0.1, 1.5, 0], [0, 1.6, 0]], [0, 1, 2]).replace(
        point={"skin_joint": [[1]] * 3, "skin_weight": [[1.0]] * 3, "morph/up": [[0, 0, 0.1]] * 3},
        whole={"joints": s.names},
    )
    shown = {}
    for slot in ("drivers", "shape/driver"):
        values = {"skeleton": s, "part": g, slot: driver}
        posed = kata.posed(values, turns={"mid": {"z": 60}})["part"]
        assert isinstance(posed, Geometry)
        shown[slot] = posed.point["position"]
        touch = {"at": [0.5, 1.5, 0], "pole": [1, 0, 0], "bends": [1, 0, 0]}
        turns, _ = kata.reach(values, {"tip": touch})
        assert set(turns) == {"mid", "low"}
        assert not skin.limb_crossings(g, s, drivers=driver)
    np.testing.assert_allclose(shown["drivers"], shown["shape/driver"])
    np.testing.assert_allclose(shown["drivers"][:, 2], 0.1, atol=1e-4)
    with pytest.raises(ValueError, match="give what eval_pose_driver makes of it as pose"):
        rig.pose_skeleton(s, turns={"mid": {"z": 60}}, drivers=driver)
