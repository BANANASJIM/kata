import numpy as np
import pytest

import kata
from kata.algorithms import rig, skin
from kata.core.value import Data, Geometry, Skeleton


def _hinged_tube(
    n_rings: int = 13,
    n_sides: int = 12,
    length: float = 2.0,
    radius: float = 0.2,
) -> tuple[Geometry, Skeleton]:
    """Build a generic hinged cylinder along +X with rest skeleton root -> upper -> lower."""
    xs = np.linspace(0.0, length, n_rings)
    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    pts = [[float(x), float(radius * np.cos(ang)), float(radius * np.sin(ang))] for x in xs for ang in angles]
    quads: list[list[int]] = []
    hinge_faces: list[bool] = []
    for r in range(n_rings - 1):
        mid_x = 0.5 * (xs[r] + xs[r + 1])
        is_hinge = 0.55 <= mid_x <= 1.45
        for s in range(n_sides):
            s_next = (s + 1) % n_sides
            a = r * n_sides + s
            b = (r + 1) * n_sides + s
            c = (r + 1) * n_sides + s_next
            d = r * n_sides + s_next
            quads.append([a, b, c, d])
            hinge_faces.append(is_hinge)
    skel: Skeleton = rig.append_chains(
        chains=[[("root", [0.0, 0.0, 0.0]), ("upper", [0.0, 0.0, 0.0]), ("lower", [1.0, 0.0, 0.0])]]
    )
    pos = np.asarray(pts, dtype=np.float64)
    # Smooth linear blend weights across the hinge at x = 1.0.
    t = np.clip((pos[:, 0] - 0.75) / 0.5, 0.0, 1.0)
    w_lower = t * t * (3.0 - 2.0 * t)
    w_upper = 1.0 - w_lower
    joints = np.tile([1, 2], (len(pos), 1)).astype(np.uint16)
    weights = np.stack([w_upper, w_lower], axis=1).astype(np.float32)
    geom = Geometry.polygons(pts, quads, 4).replace(
        point={"skin_joint": joints, "skin_weight": weights},
        face={"region/hinge": hinge_faces},
        whole={"joints": list(skel.names)},
    )
    return geom, skel


def _lbs_deform(geom: Geometry, rest_skel: Skeleton, posed_skel: Skeleton) -> np.ndarray:
    rel = (rig.world_matrices(posed_skel) @ rest_skel.joint["inverse_bind"]).astype(np.float64)
    j = geom.point["skin_joint"]
    w = geom.point["skin_weight"].astype(np.float64)
    pos = geom.point["position"].astype(np.float64)
    blended = np.einsum("vw,vwab->vab", w, rel[j])
    return np.asarray(np.einsum("vab,vb->va", blended[:, :3, :3], pos) + blended[:, :3, 3], dtype=np.float32)


def _bulge_sample(
    geom: Geometry,
    rest_skel: Skeleton,
    *,
    angle_deg: float,
    pressure: float = 0.0,
) -> Data:
    """Create a synthetic non-LBS target with an angle-driven +Y bulge and pressure-driven -Z flattening."""
    turns = {"lower": {"axis": [0.0, 0.0, 1.0], "degrees": angle_deg}} if angle_deg != 0.0 else {}
    posed = rig.pose_skeleton(rest_skel, turns=turns) if turns else rest_skel
    lbs_pos = _lbs_deform(geom, rest_skel, posed)
    rest_pos = geom.point["position"].astype(np.float64)
    # Localized Gaussian patch on the +Y crest of the hinge.
    dist_bulge = np.linalg.norm(rest_pos - np.array([1.0, 0.2, 0.0]), axis=1)
    bulge_mask = np.exp(-0.5 * (dist_bulge / 0.16) ** 2)
    # Angle-driven outward lift + nonlinear fine ridge residual.
    bend_factor = angle_deg / 90.0
    bulge_shift = (0.06 * bend_factor) * bulge_mask[:, None] * np.array([[0.0, 1.0, 0.0]])
    # Pressure-driven compression along -Z on the +Z side near the hinge.
    dist_press = np.linalg.norm(rest_pos - np.array([1.0, 0.0, 0.2]), axis=1)
    press_mask = np.exp(-0.5 * (dist_press / 0.18) ** 2)
    press_shift = (-0.04 * pressure) * press_mask[:, None] * np.array([[0.0, 0.0, 1.0]])
    target = (lbs_pos.astype(np.float64) + bulge_shift + press_shift).astype(np.float32)
    sample: Data = skin.skin_sample(geom.replace(point={"position": target}), posed, rest=rest_skel)
    return sample


def _build_closed_loop_driver(
    geom: Geometry,
    rest_skel: Skeleton,
) -> tuple[Skeleton, Geometry, Data, dict[str, object]]:
    raw_samples = {
        "bend30": _bulge_sample(geom, rest_skel, angle_deg=30.0, pressure=0.0),
        "bend60": _bulge_sample(geom, rest_skel, angle_deg=60.0, pressure=0.0),
        "bend90": _bulge_sample(geom, rest_skel, angle_deg=90.0, pressure=0.0),
        "press": _bulge_sample(geom, rest_skel, angle_deg=0.0, pressure=1.0),
        "bend90_press": _bulge_sample(geom, rest_skel, angle_deg=90.0, pressure=1.0),
    }
    ext_skel, prop_rep = rig.propose_helpers(
        geom, rest_skel, max_helpers=4, min_error_m=0.005, symmetry_axis=None, **raw_samples
    )
    assert len(prop_rep["added"]) >= 1
    assert prop_rep["max_error_m"] > 0.04
    helper_names = [entry["name"] for entry in prop_rep["added"]]
    assert any(
        np.linalg.norm(np.array(entry["pivot"]) - np.array([1.0, 0.2, 0.0])) < 0.25 for entry in prop_rep["added"]
    )
    ext_geom = skin.extend_joints(geom, ext_skel)
    fit_out, fit_rep = skin.fit_bone_transforms(ext_geom, ext_skel, joints=helper_names, **raw_samples)
    fitted_geom = fit_out["geometry"]
    assert isinstance(fitted_geom, Geometry)
    assert fit_rep["rmse_m"] < fit_rep["initial_rmse_m"] * 0.75
    fitted_samples: dict[str, Data] = {}
    for name in raw_samples:
        val = fit_out[name]
        assert isinstance(val, Data)
        fitted_samples[name] = val
    corrected_geom, corr_rep = skin.skin_correctives(fitted_geom, ext_skel, threshold_m=1e-4, **fitted_samples)
    assert set(corr_rep["morphs"]) == set(raw_samples)
    scalar_controls = {
        "bend30": {"pressure": 0.0},
        "bend60": {"pressure": 0.0},
        "bend90": {"pressure": 0.0},
        "press": {"pressure": 1.0},
        "bend90_press": {"pressure": 1.0},
    }
    driver, drv_rep = rig.fit_pose_driver(
        ext_skel,
        driver_joints=["lower"],
        driven_joints=helper_names,
        morphs=list(raw_samples),
        samples=fitted_samples,
        scalar_controls=scalar_controls,
        kernel="wendland",
        regularization=1e-4,
    )
    return ext_skel, corrected_geom, driver, drv_rep


@pytest.mark.gpu
def test_full_sim_to_rig_closed_loop_unseen_angle_and_pressure() -> None:
    geom, rest_skel = _hinged_tube()
    ext_skel, corrected_geom, driver, drv_rep = _build_closed_loop_driver(geom, rest_skel)
    train_err = drv_rep["training_error"]
    loo_err = drv_rep["loo_error"]
    assert isinstance(train_err, dict)
    assert isinstance(loo_err, dict)
    assert train_err["rest_translation_mm"] == 0.0
    assert train_err["rest_rotation_deg"] == 0.0
    assert train_err["rest_morph_delta"] == 0.0
    assert train_err["max_translation_mm"] < 0.5
    assert train_err["max_rotation_deg"] < 0.5
    assert np.isfinite(loo_err["max_translation_mm"])
    assert np.isfinite(loo_err["max_rotation_deg"])

    # Exact rest reproduction through pose_skeleton + pose_skin.
    rest_pose, rest_eval_rep = rig.eval_pose_driver(ext_skel, driver)
    assert rest_eval_rep["extrapolating"] is False
    rest_deformed = skin.pose_skin(corrected_geom, rig.pose_skeleton(ext_skel, pose=rest_pose), pose=rest_pose)
    np.testing.assert_allclose(rest_deformed.point["position"], corrected_geom.point["position"], atol=1e-6)

    # Evaluate at unseen intermediate angle (55 deg) and compare against analytic unseen ground truth.
    turn_55 = {"lower": {"axis": [0.0, 0.0, 1.0], "degrees": 55.0}}
    pose_55, rep_55 = rig.eval_pose_driver(ext_skel, driver, turns=turn_55, controls={"pressure": 0.0})
    assert rep_55["extrapolating"] is False
    assert rep_55["warnings"] == []
    skel_55 = rig.pose_skeleton(ext_skel, pose=pose_55)
    mesh_55 = skin.pose_skin(corrected_geom, skel_55, pose=pose_55)
    gt_55 = _bulge_sample(geom, rest_skel, angle_deg=55.0, pressure=0.0).arrays["position"]
    lbs_55 = _lbs_deform(geom, rest_skel, rig.pose_skeleton(rest_skel, turns=turn_55))
    driver_err_55 = float(np.sqrt(np.mean(np.sum((mesh_55.point["position"] - gt_55) ** 2, axis=1))))
    lbs_err_55 = float(np.sqrt(np.mean(np.sum((lbs_55 - gt_55) ** 2, axis=1))))
    assert driver_err_55 < lbs_err_55 * 0.5

    # Evaluate at unseen combined (55 deg, pressure=0.6) via kata.posed as well.
    pose_combo, rep_combo = rig.eval_pose_driver(ext_skel, driver, turns=turn_55, controls={"pressure": 0.6})
    assert rep_combo["extrapolating"] is False
    skel_combo = rig.pose_skeleton(ext_skel, pose=pose_combo)
    mesh_combo = kata.posed({"part/tube": corrected_geom, "skeleton": ext_skel}, skel_combo, pose=pose_combo)[
        "part/tube"
    ]
    assert isinstance(mesh_combo, Geometry)
    gt_combo = _bulge_sample(geom, rest_skel, angle_deg=55.0, pressure=0.6).arrays["position"]
    lbs_err_combo = float(np.sqrt(np.mean(np.sum((lbs_55 - gt_combo) ** 2, axis=1))))
    driver_err_combo = float(np.sqrt(np.mean(np.sum((mesh_combo.point["position"] - gt_combo) ** 2, axis=1))))
    assert driver_err_combo < lbs_err_combo * 0.6
    assert float(np.max(np.linalg.norm(mesh_combo.point["position"] - mesh_55.point["position"], axis=1))) > 0.01
