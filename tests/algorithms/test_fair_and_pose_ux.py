"""Tests for subd_fair local damping, subd_evaluate smooth normals, pose_skeleton local turns, and proximity_weights."""

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import rig, sculpt, shading, shape, skin, surface
from kata.core.algorithm import registered


def _assert_unfolded(cage: kata.Geometry, result: kata.Geometry) -> None:
    before_eval, _ = surface.subd_evaluate(cage, level=2)
    after_eval, _ = surface.subd_evaluate(result, level=2)
    for before, after in ((cage, result), (before_eval, after_eval)):
        quads = before.corner["point"].reshape(-1, 4)
        triangles = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        p0 = before.point["position"][triangles].astype(float)
        p1 = after.point["position"][triangles].astype(float)
        n0 = np.cross(p0[:, 1] - p0[:, 0], p0[:, 2] - p0[:, 0])
        n1 = np.cross(p1[:, 1] - p1[:, 0], p1[:, 2] - p1[:, 0])
        assert ((n0 * n1).sum(axis=1) > 0).all()


def _grid_with_tight_spot(side: int = 30) -> tuple[kata.Geometry, list[int]]:
    """Return a 900-vertex sinusoidal quad cage with one severely crowded vertex near the center."""
    rows: list[list[list[float]]] = []
    for y in range(side):
        row: list[list[float]] = []
        for x in range(side):
            fx = x * 0.01
            fy = y * 0.01
            fz = 0.0025 * math.sin(x * 1.3) * math.cos(y * 1.3)
            row.append([fx, fy, fz])
        rows.append(row)
    cage = surface.subd_cage(rows)
    pos = cage.point["position"].copy()
    tight = (side // 2) * side + (side // 2)
    pos[tight, 0] = pos[tight + 1, 0] - 0.0001
    pos[tight, 2] += 0.008
    cage = cage.replace(point={"position": pos})
    inside = [int(cage.point["id"][y * side + x]) for y in range(1, side - 1) for x in range(1, side - 1)]
    return cage, inside


def test_subd_fair_makes_real_progress_when_many_points_clamp_and_local_face_folds() -> None:
    cage, inside = _grid_with_tight_spot(30)
    assert len(inside) == 784
    result, report = surface.subd_fair(
        cage,
        settings={"vertices": inside, "fair": 5.0, "hinge": 0.0, "max_move_m": 0.00025},
        level=2,
    )
    e0, e1 = report["strip_energy_m2"]
    assert e1 < e0 * 0.85
    assert "held" not in report
    assert "max_move_m" not in report
    assert report["clamped_points"] > 400
    change = np.linalg.norm(result.point["position"].astype(float) - cage.point["position"], axis=1)
    assert report["max_moved_m"] == pytest.approx(change.max())
    assert report["mean_moved_m"] == pytest.approx(change.sum() / len(inside))
    assert report["max_moved_m"] <= 0.00025
    assert report["mean_moved_m"] > 0.00015
    assert report["step_fraction"] > 0.8

    _assert_unfolded(cage, result)


def test_subd_fair_local_fold_damping_does_not_starve_distant_vertices() -> None:
    side = 15
    rows = [
        [[float(x), float(y), 0.12 * math.sin(x * 0.9) * math.cos(y * 0.9)] for x in range(side)] for y in range(side)
    ]
    cage = surface.subd_cage(rows)
    pos = cage.point["position"].copy()
    center = (side // 2) * side + (side // 2)
    pos[center] = [pos[center + 1, 0] - 0.01, pos[center, 1], 0.2]
    cage = cage.replace(point={"position": pos})
    inside = [int(cage.point["id"][y * side + x]) for y in range(1, side - 1) for x in range(1, side - 1)]

    result, report = surface.subd_fair(
        cage,
        settings={"vertices": inside, "fair": 50.0, "hinge": 0.0, "max_move_m": 0.3},
        level=2,
    )
    e0, e1 = report["strip_energy_m2"]
    assert 0 < report["damped_points"] < 30
    assert report["step_fraction"] > 0.8
    assert e1 < e0 * 0.75
    assert f"locally damped {report['damped_points']} controls" in report["warnings"][0]

    _assert_unfolded(cage, result)


def _symmetric_bump() -> kata.Geometry:
    cage: kata.Geometry = surface.subd_cage(
        [[[x * 0.01, y * 0.01, 0.004 if (x, y) == (0, 1) else 0] for x in range(-4, 5)] for y in range(-4, 5)]
    )
    return cage


@pytest.mark.parametrize(("limit", "clamped"), [(0.01, False), (0.0003, True)])
def test_subd_fair_mirror_solves_across_the_midline_with_unmatched_diagonals(limit: float, *, clamped: bool) -> None:
    cage = _symmetric_bump()
    ids = cage.point["id"].reshape(9, 9)
    inside = ids[1:-1, 1:-1]
    settings: surface.SubdFairSettings = {
        "vertices": inside.ravel().tolist(),
        "fair": 3.0,
        "hinge": 0.04,
        "max_move_m": limit,
        "mirror": True,
    }
    smooth, report = surface.subd_fair(cage, settings=settings, level=1)
    p = smooth.point["position"].reshape(9, 9, 3)
    np.testing.assert_array_equal(p, p[:, ::-1] * [-1, 1, 1])
    assert p[5, 4, 2] < 0.004
    assert 0 < report["max_moved_m"] <= limit
    assert (report["clamped_points"] > 0) == clamped
    np.testing.assert_array_equal(p[:, 0], cage.point["position"].reshape(9, 9, 3)[:, 0])
    half, _ = surface.subd_fair(cage, settings={**settings, "vertices": inside[:, 3:].ravel().tolist()}, level=1)
    np.testing.assert_array_equal(half.point["position"], smooth.point["position"])


def test_subd_fair_mirror_shares_stiffness_and_protected_chains() -> None:
    cage = _symmetric_bump()
    ids = cage.point["id"].reshape(9, 9)
    stiffness = np.zeros((9, 9), dtype=np.float32)
    stiffness[5, 5], stiffness[4, 3] = 0.75, 1
    cage = cage.replace(point={"stiffness": stiffness.ravel()})
    settings: surface.SubdFairSettings = {
        "vertices": ids.ravel().tolist(),
        "keep": [ids[2:7, 7].tolist()],
        "fair": 3.0,
        "hinge": 0.04,
        "max_move_m": 0.01,
        "mirror": True,
    }
    smooth, report = surface.subd_fair(cage, settings=settings)
    before = cage.point["position"].reshape(9, 9, 3)
    after = smooth.point["position"].reshape(9, 9, 3)
    np.testing.assert_array_equal(after, after[:, ::-1] * [-1, 1, 1])
    np.testing.assert_array_equal(after[2:7, [1, 7]], before[2:7, [1, 7]])
    np.testing.assert_array_equal(after[4, [3, 5]], before[4, [3, 5]])
    assert report["structure_drift_m"] == 0
    pinned = np.floor(stiffness).ravel()
    full, _ = surface.subd_fair(cage.replace(point={"stiffness": pinned}), settings=settings)
    dz = full.point["position"].reshape(9, 9, 3)[5, 3, 2]
    assert dz != 0
    assert after[5, 3, 2] == pytest.approx(0.25 * dz)


def test_subd_fair_mirror_damps_both_members_of_a_pair_when_a_face_folds() -> None:
    x, y = np.meshgrid(np.arange(-7, 8), np.arange(-7, 8))
    grid = np.stack([x, y, 0.12 * np.cos(0.9 * x) * np.cos(0.9 * y)], axis=-1)
    grid[7, 4] = [-3.99, 0, 0.2]
    grid[7, 10] = [3.99, 0, 0.2]
    cage = surface.subd_cage(grid)
    inside = cage.point["id"].reshape(15, 15)[1:-1, 1:-1]
    smooth, report = surface.subd_fair(
        cage,
        settings={"vertices": inside.ravel().tolist(), "mirror": True, "fair": 50.0, "hinge": 0.0, "max_move_m": 0.3},
        level=2,
    )
    p = smooth.point["position"].reshape(15, 15, 3)
    np.testing.assert_array_equal(p, p[:, ::-1] * [-1, 1, 1])
    assert report["damped_points"] > 0
    _assert_unfolded(cage, smooth)


def test_subd_fair_mirror_requires_pairs_only_when_requested() -> None:
    cage = _symmetric_bump()
    position = cage.point["position"].copy()
    position[0, 2] += 0.002
    cage = cage.replace(point={"position": position})
    settings: surface.SubdFairSettings = {
        "vertices": cage.point["id"].tolist(),
        "fair": 1.0,
        "hinge": 0.04,
        "max_move_m": 0.01,
    }
    plain, _ = surface.subd_fair(cage, settings=settings)
    independent, _ = surface.subd_fair(cage, settings={**settings, "mirror": False})
    np.testing.assert_array_equal(plain.point["position"], independent.point["position"])
    with pytest.raises(ValueError, match="mirror needs a cage"):
        surface.subd_fair(cage, settings={**settings, "mirror": True})


def test_subd_evaluate_emits_clean_smooth_normals_matching_recompute_normals() -> None:
    # Non-uniform quad sizing (5:1 jump across a bevel) + UV seam: polygon-native angle-weighted normals stay unbiased.
    xs = [0.0, 0.05, 0.06, 0.07, 0.12]
    ys = [0.0, 0.04, 0.08, 0.12]
    rows = [[[x, y, 0.015 * math.sin(x * 25.0)] for x in xs] for y in ys]
    cage = surface.subd_cage(rows)
    n_corners = len(cage.corner["point"])
    uv = np.zeros((n_corners, 2), dtype=np.float32)
    for fi in range(len(cage.face["size"])):
        col = fi % (len(xs) - 1)
        for k in range(4):
            uv[fi * 4 + k] = [col * 0.25 + (0.5 if col >= 2 else 0.0), k * 0.25]
    cage = cage.replace(corner={"uv": uv})

    evaluated, _ = surface.subd_evaluate(cage, level=2)
    recomputed = shading.recompute_normals(evaluated)
    assert "normal" in evaluated.corner
    n_eval = evaluated.corner["normal"]
    n_rec = recomputed.corner["normal"]
    np.testing.assert_allclose(np.linalg.norm(n_eval, axis=1), 1.0, atol=1e-5)
    dots = np.clip((n_eval * n_rec).sum(axis=1), -1.0, 1.0)
    max_angle_deg = float(np.degrees(np.arccos(dots)).max())
    assert max_angle_deg < 0.05

    box_pts = [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]
    box_f = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]]
    cube = kata.Geometry.polygons(box_pts, [v for f in box_f for v in f], 4)
    ev_cube, _ = surface.subd_evaluate(cube, level=2)
    rec_cube = shading.recompute_normals(ev_cube)
    np.testing.assert_allclose(ev_cube.corner["normal"], rec_cube.corner["normal"], atol=1e-4)


@pytest.mark.gpu
def test_subd_evaluate_matcap_matches_recompute_normals_without_extra_step() -> None:
    xs = [0.0, 0.05, 0.06, 0.07, 0.12]
    ys = [0.0, 0.04, 0.08, 0.12]
    cage = surface.subd_cage([[[x, y, 0.02 * math.sin(x * 25.0)] for x in xs] for y in ys])
    evaluated, _ = surface.subd_evaluate(cage, level=2)
    recomputed = shading.recompute_normals(evaluated)
    cam = kata.orbit_camera([0.06, 0.06, 0.0], azimuth_deg=25, elevation_deg=20, height_m=0.2)
    for mode in ("shape", "stored"):
        pic_eval = kata.render({"g": evaluated}, cam, look={"shader": "matcap", "normals": mode}, size=(128, 128))
        pic_rec = kata.render({"g": recomputed}, cam, look={"shader": "matcap", "normals": mode}, size=(128, 128))
        diff = np.abs(pic_eval.images["color"].pixels.astype(float) - pic_rec.images["color"].pixels.astype(float))
        assert float(diff.max()) <= 1.0


def test_pose_skeleton_local_space_curls_tilted_finger_in_anatomical_plane() -> None:
    chain = [
        ("finger.01", [0.0, 0.0, 0.0]),
        ("finger.02", [0.0, 0.04, 0.0]),
        ("finger.03", [0.0, 0.07, 0.0]),
        ("finger.tip", [0.0, 0.095, 0.0]),
    ]
    base = rig.append_chains(chains=[chain])
    tilted = rig.pose_skeleton(base, turns={"finger.01": {"x": 25.0, "y": -40.0, "z": 35.0}}, bake=True)

    curled_euler = rig.pose_skeleton(
        tilted,
        turns={"finger.01": {"x": 40.0}, "finger.02": {"x": 55.0}, "finger.03": {"x": 35.0}},
        space="local",
    )
    curled_axis = rig.pose_skeleton(
        tilted,
        turns={
            "finger.01": {"axis": "x", "degrees": 40.0},
            "finger.02": {"axis": "X", "degrees": 55.0},
            "finger.03": {"axis": [1.0, 0.0, 0.0], "degrees": 35.0},
        },
        space="local",
    )
    np.testing.assert_allclose(rig.world_matrices(curled_euler), rig.world_matrices(curled_axis), atol=1e-6)

    curled_transforms = rig.pose_skeleton(
        tilted,
        transforms={
            "finger.01": {"rotation": {"axis": [1, 0, 0], "degrees": 40.0}, "local": True},
            "finger.02": {"rotation": {"axis": [1, 0, 0], "degrees": 55.0}, "local": True},
            "finger.03": {"rotation": {"axis": [1, 0, 0], "degrees": 35.0}, "local": True},
        },
    )
    np.testing.assert_allclose(rig.world_matrices(curled_euler), rig.world_matrices(curled_transforms), atol=1e-5)

    frames = rig.joint_frames(tilted)["joints"]
    x_axis = np.asarray(frames["finger.01"]["x"], dtype=np.float64)
    worlds = rig.world_matrices(curled_euler)
    origin = worlds[0, :3, 3].astype(np.float64)
    for j in range(1, 4):
        pos = worlds[j, :3, 3].astype(np.float64)
        assert abs(float(np.dot(pos - origin, x_axis))) < 1e-6

    rest_worlds = rig.world_matrices(tilted)
    for j in range(3):
        rest_len = float(np.linalg.norm(rest_worlds[j + 1, :3, 3] - rest_worlds[j, :3, 3]))
        curled_len = float(np.linalg.norm(worlds[j + 1, :3, 3] - worlds[j, :3, 3]))
        assert curled_len == pytest.approx(rest_len, abs=1e-6)
    assert float(np.linalg.norm(worlds[3, :3, 3] - origin)) == pytest.approx(0.0757, abs=1e-3)

    wrong_model = rig.pose_skeleton(
        tilted,
        turns={"finger.01": {"x": 40.0}, "finger.02": {"x": 55.0}, "finger.03": {"x": 35.0}},
        space="model",
    )
    tip_wrong = rig.world_matrices(wrong_model)[3, :3, 3].astype(np.float64)
    assert abs(float(np.dot(tip_wrong - origin, x_axis))) > 0.02


def test_pose_skeleton_local_multi_axis_euler_drivers_and_validation() -> None:
    s = rig.append_chains(chains=[[("root", [0, 0, 0]), ("mid", [0.1, 0.2, 0.0]), ("tip", [0.1, 0.4, 0.1])]])
    s = rig.pose_skeleton(s, turns={"root": {"axis": [1, 2, -1], "degrees": 37.0}}, bake=True)
    via_turns = rig.pose_skeleton(s, turns={"mid": {"x": -12.0, "y": 24.0, "z": -18.0}}, space="local")
    via_xform = rig.pose_skeleton(s, transforms={"mid": {"rotation": [-12.0, 24.0, -18.0], "local": True}})
    np.testing.assert_allclose(rig.world_matrices(via_turns), rig.world_matrices(via_xform), atol=1e-5)

    same = rig.pose_skeleton(s, turns={"mid": {"x": 0.0}}, space="local")
    np.testing.assert_allclose(rig.world_matrices(same), rig.world_matrices(s), atol=1e-6)

    arm = rig.append_chains(chains=[[("forearm", [0, 0, 0]), ("hand", [0, 0.3, 0])]])
    arm = rig.pose_skeleton(arm, turns={"forearm": {"x": 30.0, "z": -45.0}}, bake=True)
    tw = rig.twist_chain(arm, "forearm", "hand", count=2)
    arm_tw, drivers = tw["skeleton"], tw["drivers"]
    assert isinstance(arm_tw, kata.Skeleton)
    rolled = rig.pose_skeleton(arm_tw, turns={"hand": {"y": 90.0}}, space="local", drivers=drivers)
    # Twist joints rotate by 30 and 60 deg about the forearm's local Y axis.
    rest_w = rig.world_matrices(arm_tw)
    posed_w = rig.world_matrices(rolled)
    for idx, expected_deg in ((2, 30.0), (3, 60.0)):
        rel = posed_w[idx, :3, :3] @ rest_w[idx, :3, :3].T
        angle_deg = float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))))
        assert angle_deg == pytest.approx(expected_deg, abs=0.05)

    schemas = registered("pose_skeleton").spec["schemas"]
    assert set(schemas["Turn"]) == {"axis", "degrees"}
    assert set(schemas["EulerTurn"]) == {"x", "y", "z"}

    with pytest.raises(ValueError, match=r"'space'.*one of .*got 'world'"):
        rig.pose_skeleton(s, turns={"mid": {"x": 10}}, space="world")
    with pytest.raises(ValueError, match="space='local' applies to turns"):
        rig.pose_skeleton(s, transforms={"mid": {"move": [0, 0.1, 0]}}, space="local")
    for bad in ({}, {"w": 10}, {"x": True}, {"axis": "w", "degrees": 10}, {"axis": [1, 0, 0], "degrees": True}):
        bad_turns: dict[str, Any] = {"mid": bad}
        with pytest.raises(ValueError, match=r"turns\['mid'\]"):
            rig.pose_skeleton(s, turns=bad_turns, space="local")


def _two_adjacent_toes(gap_m: float = 0.001) -> kata.Geometry:
    """Two connected cylinders (toes) joined by a web bridge, with a narrow gap between inner walls."""
    rings = 8
    cols = 10
    radius = 0.006
    center_sep = 2.0 * radius + gap_m

    def tube(cx: float) -> tuple[np.ndarray, list[list[int]]]:
        pts: list[list[float]] = []
        quads: list[list[int]] = []
        for r in range(rings):
            z = r * 0.004
            for c in range(cols):
                theta = 2.0 * math.pi * c / cols
                pts.append([cx + radius * math.cos(theta), radius * math.sin(theta), z])
        for r in range(rings - 1):
            for c in range(cols):
                cn = (c + 1) % cols
                a, b = r * cols + c, r * cols + cn
                d, e = (r + 1) * cols + c, (r + 1) * cols + cn
                quads.append([a, b, e, d])
        return np.array(pts, dtype=np.float32), quads

    p1, q1 = tube(-center_sep * 0.5)
    p2, q2 = tube(center_sep * 0.5)
    off = len(p1)
    q2_shifted = [[v + off for v in q] for q in q2]
    pts = np.vstack([p1, p2])
    quads = q1 + q2_shifted + [[0, off + cols // 2, off + cols // 2 - 1, 1]]
    return kata.Geometry.polygons(pts, [v for q in quads for v in q], 4)


def test_proximity_weights_self_adjacent_toes_and_chains_into_fair_and_sculpt() -> None:
    toes = _two_adjacent_toes(gap_m=0.001)
    pw = sculpt.proximity_weights(toes, near_m=0.0015, far_m=0.004, exclude_hops=3)
    assert len(pw["ids"]) > 0
    assert len(pw["ids"]) == len(pw["weights"]) == len(pw["distances_m"])
    assert float(pw["weights"].min()) > 0.0
    assert float(pw["weights"].max()) == pytest.approx(1.0)

    # Inner opposing walls (|x| near 0.0005) have high weight; outer walls (|x| > 0.01) have weight 0.
    rows_by_id = {int(pid): row for row, pid in enumerate(toes.point["id"])}
    dense = np.zeros(len(toes.point["id"]), dtype=np.float32)
    for pid, w in zip(pw["ids"], pw["weights"], strict=True):
        dense[rows_by_id[int(pid)]] = float(w)
    pos = toes.point["position"]
    inner = (np.abs(pos[:, 0]) < 0.0015) & (pos[:, 2] >= 0.012)
    outer = np.abs(pos[:, 0]) > 0.010
    assert inner.any()
    assert outer.any()
    assert float(dense[inner].mean()) > 0.9
    assert float(dense[outer].max()) == 0.0

    inv = sculpt.proximity_weights(toes, near_m=0.0015, far_m=0.004, exclude_hops=3, invert=True)
    dense_inv = np.zeros(len(toes.point["id"]), dtype=np.float32)
    for pid, w in zip(inv["ids"], inv["weights"], strict=True):
        dense_inv[rows_by_id[int(pid)]] = float(w)
    assert float(dense_inv[inner].max()) < 0.1
    assert float(dense_inv[outer].min()) == pytest.approx(1.0)

    faired, fair_rep = shape.fair(toes, radius_m=0.005, weights=pw, preserve_volume=0.0)
    assert fair_rep["moved"] > 0
    np.testing.assert_array_equal(faired.point["position"][outer], toes.point["position"][outer])

    sculpted, sculpt_rep = sculpt.sculpt(toes, brush={"smooth": {"iterations": 2, "strength": 0.5}}, weights=pw)
    assert sculpt_rep["moved"] > 0
    np.testing.assert_array_equal(sculpted.point["position"][outer], toes.point["position"][outer])


def test_proximity_weights_against_part_falloffs_region_pin_and_validation() -> None:
    cloth = surface.subd_cage([[[0.0, y * 0.01, z * 0.01] for y in range(4)] for z in range(4)])
    body = surface.subd_cage([[[0.001 + 0.002 * y, y * 0.01, z * 0.01] for y in range(4)] for z in range(4)])

    w_smooth = sculpt.proximity_weights(cloth, near_m=0.001, far_m=0.005, against=body, falloff="smoothstep")
    w_cos = sculpt.proximity_weights(cloth, near_m=0.001, far_m=0.005, against=body, falloff="cosine")
    w_lin = sculpt.proximity_weights(cloth, near_m=0.001, far_m=0.005, against=body, falloff="linear")
    assert len(w_smooth["ids"]) == len(w_cos["ids"]) == len(w_lin["ids"]) > 0
    assert float(w_smooth["weights"].max()) == pytest.approx(1.0)
    assert float(w_cos["weights"].max()) == pytest.approx(1.0)
    assert float(w_lin["weights"].max()) == pytest.approx(1.0)

    w_seq = sculpt.proximity_weights(cloth, near_m=0.001, far_m=0.005, against=[body])
    np.testing.assert_array_equal(w_seq["ids"], w_smooth["ids"])
    np.testing.assert_allclose(w_seq["weights"], w_smooth["weights"])

    pinned_id = int(w_smooth["ids"][0])
    w_pin = sculpt.proximity_weights(cloth, near_m=0.001, far_m=0.005, against=body, pin=[pinned_id])
    assert pinned_id not in set(w_pin["ids"].tolist())

    cloth_reg = cloth.replace(face={"region/first": [i == 0 for i in range(len(cloth.face["size"]))]})
    w_reg = sculpt.proximity_weights(cloth_reg, near_m=0.001, far_m=0.005, against=body, region="first")
    assert 0 < len(w_reg["ids"]) <= 4

    dense_flat = surface.subd_cage([[[x * 0.0005, y * 0.0005, 0.0] for x in range(10)] for y in range(10)])
    assert len(sculpt.proximity_weights(dense_flat, near_m=0.001, far_m=0.005)["ids"]) == 0

    with pytest.raises(ValueError, match="near_m"):
        sculpt.proximity_weights(cloth, near_m=0.005, far_m=0.002)
    with pytest.raises(ValueError, match="falloff"):
        sculpt.proximity_weights(cloth, near_m=0.001, far_m=0.005, falloff="cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="facing"):
        sculpt.proximity_weights(cloth, near_m=0.001, far_m=0.005, facing="sideways")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="against"):
        sculpt.proximity_weights(cloth, near_m=0.001, far_m=0.005, against="not_a_geom")  # type: ignore[arg-type]


def test_skin_follows_local_finger_curl() -> None:
    chain = [
        ("f1", [0.0, 0.0, 0.0]),
        ("f2", [0.0, 0.03, 0.0]),
        ("f3", [0.0, 0.055, 0.0]),
        ("tip", [0.0, 0.075, 0.0]),
    ]
    base = rig.append_chains(chains=[chain])
    rings = 10
    cols = 8
    rows = [
        [
            [
                0.007 * math.cos(2 * math.pi * c / cols),
                r * 0.075 / (rings - 1),
                0.007 * math.sin(2 * math.pi * c / cols),
            ]
            for c in range(cols)
        ]
        for r in range(rings)
    ]
    finger = surface.subd_cage(rows, closed=True)
    ys = finger.point["position"][:, 1]
    j_idx = np.where(ys < 0.028, 0, np.where(ys < 0.052, 1, 2)).astype(np.uint16)
    finger = finger.replace(
        point={
            "skin_joint": j_idx[:, None],
            "skin_weight": np.ones((len(ys), 1), dtype=np.float32),
        },
        whole={"joints": base.names},
    )
    tilted_rig = rig.pose_skeleton(base, turns={"f1": {"x": 20.0, "y": -35.0, "z": 30.0}}, bake=True)
    tilted_mesh = rig.pose_rigid(finger, tilted_rig, joint="f1", rest=base)
    curled_rig = rig.pose_skeleton(
        tilted_rig,
        turns={"f1": {"x": 45.0}, "f2": {"x": 55.0}, "f3": {"x": 35.0}},
        space="local",
    )
    curled_mesh = skin.pose_skin(tilted_mesh, curled_rig, rest=tilted_rig)
    frames = rig.joint_frames(tilted_rig)["joints"]
    x_axis = np.asarray(frames["f1"]["x"], dtype=np.float64)
    origin = rig.world_matrices(tilted_rig)[0, :3, 3].astype(np.float64)
    tip_center = curled_mesh.point["position"][-cols:].mean(axis=0).astype(np.float64)
    assert abs(float(np.dot(tip_center - origin, x_axis))) < 1e-4
    assert float(np.linalg.norm(tip_center - tilted_mesh.point["position"][-cols:].mean(axis=0))) > 0.04


@pytest.mark.parametrize("cutoff", [0.001, 0.005])
def test_proximity_equal_limits_include_points_at_float32_cutoff(cutoff: float) -> None:
    sheet = surface.subd_cage([[[0.0, y, z] for y in range(2)] for z in range(2)])
    boundary = sheet.replace(point={"position": sheet.point["position"] + [cutoff, 0, 0]})
    beyond = sheet.replace(point={"position": sheet.point["position"] + [cutoff * 2, 0, 0]})
    hit = sculpt.proximity_weights(sheet, against=[beyond, boundary], near_m=cutoff, far_m=cutoff)
    np.testing.assert_array_equal(hit["ids"], sheet.point["id"])
    np.testing.assert_array_equal(hit["weights"], np.ones(4))
    np.testing.assert_array_equal(hit["distances_m"], np.full(4, cutoff, dtype=np.float32))
    missing = sculpt.proximity_weights(sheet, against=beyond, near_m=cutoff, far_m=cutoff, invert=True)
    np.testing.assert_array_equal(missing["weights"], np.ones(4))
    assert np.isposinf(missing["distances_m"]).all()


def test_proximity_welded_polygon_hops_and_region_pins() -> None:
    # The second face meets a split corner diagonally across the first quad, two polygon edges away.
    points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [1, 2, 0]]
    mesh = kata.Geometry.polygons(points, list(range(7)), [4, 3], point_ids=[14, 18, 20, 13, 90, 10, 11])
    mesh = mesh.replace(face={"region/first": [True, False]})
    near = sculpt.proximity_weights(
        mesh, facing="any", near_m=1.5, far_m=2, exclude_hops=1, region="region/first", pin={"ids": [14], "scale": 0.25}
    )
    np.testing.assert_array_equal(near["ids"], [14])
    np.testing.assert_allclose(near["distances_m"], [math.sqrt(2)])
    np.testing.assert_allclose(near["weights"], [0.75])
    far = sculpt.proximity_weights(mesh, facing="any", near_m=1.5, far_m=2, exclude_hops=2)
    assert not far["ids"].size


def test_pose_named_axis_in_transform_and_malformed_turn() -> None:
    s = rig.append_chains(chains=[[("root", [0, 0, 0]), ("tip", [1, 0, 0])]])
    turned = rig.pose_skeleton(s, transforms={"root": {"rotation": {"axis": "z", "degrees": 90}}})
    np.testing.assert_allclose(rig.world_matrices(turned)[1, :3, 3], [0, 1, 0], atol=1e-6)
    for axis in (np.array(1), [0, 0, 0], [0, float("inf"), 1], [0, 1, True]):
        with pytest.raises(ValueError, match=r"turns\['root'\]"):
            rig.pose_skeleton(s, turns={"root": {"axis": axis, "degrees": 30}})


def test_pose_skeleton_multi_axis_order_and_recipe_revision(tmp_path: Path) -> None:
    chain = [("root", [0, 0, 0]), ("middle", [0, 1, 0]), ("tip", [0, 2, 0])]
    c = kata.Character(kata.Library(tmp_path)).apply(rig.append_chains, "rig", chains=[chain])
    c = c.apply(rig.pose_skeleton, "rig", turns={"root": {"z": 90}}, bake=True)
    c = c.apply(rig.pose_skeleton, "rig", id="bend", turns={"middle": {"y": 90, "x": 90}}, space="local")
    local = c["rig"]
    assert isinstance(local, kata.Skeleton)
    # X then Y sends +Y to +X in the joint frame, which the baked root carries to +Y in the model.
    np.testing.assert_allclose(rig.world_matrices(local)[2, :3, 3], [-1, 1, 0], atol=1e-6)
    model = c.revise("bend", space="model")["rig"]
    assert isinstance(model, kata.Skeleton)
    np.testing.assert_allclose(rig.world_matrices(model)[2, :3, 3], [-1, 0, 1], atol=1e-6)


def test_proximity_uses_nearest_qualifying_surface_and_skips_empty_targets() -> None:
    sheet = surface.subd_cage([[[0, y, z] for y in range(2)] for z in range(2)])
    near = sheet.replace(point={"position": sheet.point["position"] + [0.001, 0, 0]})
    opposite = surface.subd_cage([[[0.003, y, z] for y in range(2)] for z in (1, 0)])
    facing: Literal["any", "same", "opposing"]
    for facing, gap in (("any", 0.001), ("same", 0.001), ("opposing", 0.003)):
        w = sculpt.proximity_weights(sheet, near_m=0, far_m=0.004, against=[near, opposite], facing=facing)
        np.testing.assert_allclose(w["distances_m"], np.full(4, gap))
    assert not sculpt.proximity_weights(sheet, near_m=0, far_m=1, against=[])["ids"].size
    for invalid in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="near_m"):
            sculpt.proximity_weights(sheet, near_m=invalid, far_m=1)
    with pytest.raises(ValueError, match="exclude_hops"):
        sculpt.proximity_weights(sheet, near_m=0, far_m=1, exclude_hops=-1)


def _l_outline() -> np.ndarray:
    return np.array([[0, 0, 0], [0.8, 0, 0], [0.8, 0.2, 0], [0.2, 0.2, 0], [0.2, 0.8, 0], [0, 0.8, 0]])


def _notched_wall() -> kata.Geometry:
    points = np.vstack((_l_outline(), [[0.8, 0.2, 0.4], [0.2, 0.2, 0.4]]))
    return kata.Geometry.polygons(points, [0, 1, 2, 3, 4, 5, 3, 2, 6, 7], [6, 4])


def test_reflex_corner_normal_selects_the_same_side_as_its_triangle_split() -> None:
    wall = _notched_wall()
    p = wall.point["position"][3]
    target = kata.Geometry.polygons(p + np.array([[-1, -0.6, 0.8], [1, -0.6, 0.8], [0, 0.6, -0.8]]), [[0, 1, 2]])
    split = kata.Geometry.polygons(
        wall.point["position"], [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 3, 2, 6, 7], [3, 3, 3, 3, 4]
    )
    for g in (split, wall):
        result = sculpt.proximity_weights(g, against=target, near_m=0.03, far_m=0.06, facing="same")
        assert g.point["id"][3] in result["ids"]


@pytest.mark.gpu
def test_reflex_corner_with_vertical_neighbor_shades_like_recomputed_normals() -> None:
    wall = shading.recompute_normals(_notched_wall())
    np.testing.assert_allclose(wall.corner["normal"][3], np.array([0, -1, 3]) / math.sqrt(10), atol=1e-6)
    camera = kata.orbit_camera([0.4, 0.4, 0.12], azimuth_deg=15, elevation_deg=-28, height_m=1.12)
    for shader in ("zebra", "matcap"):
        pictures = [
            kata.render({"wall": wall}, camera, look={"shader": shader, "normals": mode}, size=(300, 300))
            for mode in ("shape", "stored")
        ]
        np.testing.assert_allclose(pictures[0].images["color"].pixels, pictures[1].images["color"].pixels, atol=1)


def test_concave_notch_has_no_phantom_wall_for_any_first_corner() -> None:
    probe = kata.Geometry(
        point={"id": np.array([17], np.uint64), "position": np.array([[0.45, 0.35, 0.01]], np.float32)}
    )
    for start in range(6):
        corners = np.roll(np.arange(6), -start)
        wall = kata.Geometry.polygons(_l_outline(), corners, 6)
        hit = sculpt.proximity_weights(probe, against=wall, near_m=0.02, far_m=0.3)
        np.testing.assert_allclose(hit["distances_m"], [math.hypot(0.15, 0.01)], atol=1e-7)
        assert not sculpt.proximity_weights(probe, against=wall, near_m=0.02, far_m=0.05)["ids"].size
        combined = kata.Geometry.polygons(np.vstack((_l_outline(), probe.point["position"])), corners, 6)
        selected = sculpt.proximity_weights(combined, near_m=0.02, far_m=0.05, facing="any")
        assert combined.point["id"][-1] not in selected["ids"]


@pytest.mark.parametrize("width", [1, 2])
def test_proximity_rejects_crossed_walls(width: int) -> None:
    wall = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [width, 1, 0]], [0, 1, 2, 3], 4)
    with pytest.raises(ValueError, match="cannot triangulate proximity wall"):
        sculpt.proximity_weights(wall, near_m=0, far_m=0.1)


def test_opposing_requires_both_faces_at_vertex_hits_and_keeps_exact_contact() -> None:
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    src = kata.Geometry.polygons(points, [[0, 1, 2]])
    front = kata.Geometry.polygons([[-1, -1, 0.055], [0, 1, 0.055], [1, -1, 0.055]], [[0, 1, 2]])
    contact = kata.Geometry.polygons(points, [[0, 2, 1]])
    touch = sculpt.proximity_weights(src, against=contact, near_m=0, far_m=0.1, facing="opposing")
    np.testing.assert_array_equal(touch["weights"], np.ones(3))
    for x, z, slope in ((0.025, 0.02, 1), (0.025, -0.005, -1), (0.005, 0.02, 1)):
        d = np.array([x, 0, z])
        oblique = d + np.array([[0, 0, 0], [0.05, 0, slope * 0.05 * math.sqrt(3)], [0, -0.1, 0]])
        near = kata.Geometry.polygons(oblique, [[0, 1, 2]])
        combined = kata.Geometry.polygons(np.vstack((points, oblique)), [[0, 1, 2], [3, 4, 5]])
        for g, against in ((src, near), (combined, None)):
            hit = sculpt.proximity_weights(g, against=against, near_m=0, far_m=0.1, facing="opposing")
            assert (g.point["id"][0] in hit["ids"]) == (x == 0.005)
        for targets in ([near, front], [front, near]):
            hit = sculpt.proximity_weights(src, against=targets, near_m=0, far_m=0.1, facing="opposing")
            expected = math.hypot(x, z) if x == 0.005 else 0.055
            np.testing.assert_allclose(hit["distances_m"][hit["ids"] == src.point["id"][0]], [expected])


@pytest.mark.parametrize("gap", [0.0, 1e-9])
def test_opposing_interior_contact_and_small_positive_gap(gap: float) -> None:
    src = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    wall = kata.Geometry.polygons([[-5, -2, gap], [0, 5, gap], [7, -2, gap]], [[0, 1, 2]])
    hit = sculpt.proximity_weights(src, against=wall, near_m=0, far_m=0.1, facing="opposing")
    np.testing.assert_allclose(hit["distances_m"], np.full(3, gap), atol=0)


@pytest.mark.parametrize("degrees", [1e20, -1e20, 1e308])
def test_large_degrees_preserve_axis_and_euler_periodicity(degrees: float) -> None:
    skel = rig.append_chains(chains=[[("base", [0, 0, 0]), ("tip", [0, 1, 0])]])
    radians = math.radians(degrees % 360)
    expected = [0, math.cos(radians), math.sin(radians)]
    for turn in ({"x": degrees}, {"axis": "x", "degrees": degrees}, {"axis": [1, 0, 0], "degrees": degrees}):
        posed = rig.pose_skeleton(skel, turns={"base": turn})
        np.testing.assert_allclose(rig.world_matrices(posed)[1, :3, 3], expected, atol=1e-6)
