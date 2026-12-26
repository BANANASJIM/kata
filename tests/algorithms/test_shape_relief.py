"""Tests for `shape.capture_relief` and `shape.apply_relief`."""

from __future__ import annotations

import math
import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import sculpt, shape, simulate, source
from kata.core.value import Data, Geometry
from tests.algorithms.shape_fixtures import icosphere, quad_grid, rigid_matrix, seamed_grid, tri_grid

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _unit_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.asarray(arr / norms, dtype=np.float32)


def _rich_quad_patch() -> Geometry:
    base = quad_grid(side=5, spacing=0.05, id_start=500)
    n_pts = len(base.point["id"])
    corners = base.corner["point"]
    n_corners = len(corners)
    n_faces = len(base.face["size"])

    morph_smile = np.column_stack(
        [np.linspace(0.0, 0.01, n_pts), np.linspace(0.005, 0.015, n_pts), np.full(n_pts, 0.01)]
    ).astype(np.float32)
    skin_joint = np.tile(np.array([[0, 1]], dtype=np.uint16), (n_pts, 1))
    skin_weight = np.tile(np.array([[0.7, 0.3]], dtype=np.float32), (n_pts, 1))
    skin_joint[0] = [0, 0]
    skin_weight[0] = [1.0, 0.0]
    outline_normal = _unit_rows(np.column_stack([np.linspace(-0.2, 0.2, n_pts), np.full(n_pts, 0.1), np.ones(n_pts)]))

    uv_grid = np.column_stack([base.point["position"][:, 0] * 4.0, base.point["position"][:, 1] * 4.0]).astype(
        np.float32
    )
    uv = uv_grid[corners]
    uv1 = (0.1 + 0.8 * uv).astype(np.float32)
    color = np.tile(np.array([[0.4, 0.6, 0.8, 1.0]], dtype=np.float32), (n_corners, 1))
    c_normal = _unit_rows(np.tile([[0.0, 0.0, 1.0]], (n_corners, 1)))
    s_normal = _unit_rows(
        np.column_stack([np.linspace(-0.1, 0.1, n_corners), np.full(n_corners, 0.2), np.ones(n_corners)])
    )
    tangent_xyz = _unit_rows(np.tile([[1.0, 0.15, 0.0]], (n_corners, 1)))
    tangent_w = np.where(np.arange(n_corners) % 2 == 0, 1.0, -1.0).astype(np.float32)[:, None]
    tangent = np.concatenate([tangent_xyz, tangent_w], axis=1)

    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.uint32)
    return base.replace(
        point={
            "rest": base.point["position"].copy(),
            "morph/smile": morph_smile,
            "skin_joint": skin_joint,
            "skin_weight": skin_weight,
            "outline_normal": outline_normal,
        },
        corner={
            "normal": c_normal,
            "shading_normal": s_normal,
            "uv": uv,
            "uv1": uv1,
            "color": color,
            "tangent": tangent,
        },
        face={
            "region/left": np.arange(n_faces) < n_faces // 2,
            "region/right": np.arange(n_faces) >= n_faces // 2,
            "material": np.where(np.arange(n_faces) < n_faces // 2, 0, 1).astype(np.uint16),
        },
        edge={
            "point": edges,
            "crease": np.array([2.0, 2.0, 0.0, 0.0], dtype=np.float32),
            "seam": np.array([False, True, True, False], dtype=bool),
            "region/ridge": np.array([True, True, True, True], dtype=bool),
        },
        whole={
            "joints": ("root", "chest"),
            "materials": ("mat/skin", "mat/trim"),
            "landmarks": {
                "anchor.L": {"face": int(base.face["id"][0]), "triangle": 0, "barycentric": [0.5, 0.25, 0.25]}
            },
            "smooth_grazing": True,
        },
    )


def test_relief_steps_registered_in_catalog() -> None:
    catalog = kata.spec()
    assert "capture_relief" in catalog["steps"]
    assert "apply_relief" in catalog["steps"]
    assert kata.spec("capture_relief")["kind"] == "step"
    assert kata.spec("apply_relief")["kind"] == "step"
    assert "Data" in kata.spec("apply_relief")["inputs"]["relief"]["type"]


@pytest.mark.parametrize("builder", [tri_grid, quad_grid])
def test_exact_roundtrip_and_rigid_invariance(builder: Callable[[], Geometry]) -> None:
    base = builder()
    pos = base.point["position"].astype(np.float64).copy()
    center = pos.mean(axis=0)
    dist2 = np.sum((pos[:, :2] - center[:2]) ** 2, axis=1)
    bump = np.exp(-dist2 / (0.08**2))
    # Include both normal height and tangential ridge lean.
    detailed_pos = pos.copy()
    detailed_pos[:, 0] += 0.004 * bump
    detailed_pos[:, 1] -= 0.003 * bump
    detailed_pos[:, 2] += 0.015 * bump
    detailed = base.replace(point={"position": detailed_pos.astype(np.float32)})

    relief, cap_rep = shape.capture_relief(detailed, base=base)
    assert isinstance(relief, Data)
    assert relief.value["kind"] == "relief"
    assert cap_rep["vertices"] == len(pos)
    expected_max_mm = float(np.linalg.norm(detailed_pos - pos, axis=1).max()) * 1000.0
    assert cap_rep["max_mm"] == pytest.approx(expected_max_mm, rel=1e-4)
    assert cap_rep["rms_mm"] > 0.0

    rebuilt, app_rep = shape.apply_relief(base, relief)
    max_err = float(np.linalg.norm(rebuilt.point["position"] - detailed.point["position"], axis=1).max())
    assert max_err < 1e-6
    assert app_rep["missing"] == []
    assert app_rep["folds"]["inverted"] == 0
    assert app_rep["folds"]["collapsed"] == 0
    assert app_rep["max_twist_deg"] < 1e-5
    assert app_rep["warnings"] == []

    # Exact rigid SO(3) rotation + translation invariance (< 1e-6 m).
    mat = rigid_matrix()
    base_rot = shape.transform(base, matrix=mat)
    detailed_rot = shape.transform(detailed, matrix=mat)
    rebuilt_rot, rot_rep = shape.apply_relief(base_rot, relief)
    rot_err = float(np.linalg.norm(rebuilt_rot.point["position"] - detailed_rot.point["position"], axis=1).max())
    assert rot_err < 1e-6
    assert rot_rep["max_twist_deg"] < 1e-3
    assert rot_rep["warnings"] == []


def test_automatic_frequency_separation_and_volume_preservation() -> None:
    sphere = icosphere(subdivisions=3, radius=0.5)
    pos = sphere.point["position"].astype(np.float64).copy()
    pole_dist = np.linalg.norm(pos - np.array([0.0, 0.5, 0.0]), axis=1)
    bump = 0.025 * np.exp(-((pole_dist / 0.10) ** 2))
    radial = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    bumped = sphere.replace(point={"position": (pos + radial * bump[:, None]).astype(np.float32)})

    # Automatic frequency separation without explicit base.
    relief, cap_rep = shape.capture_relief(bumped, radius_m=0.08, smooth_iters=2, preserve_volume=1.0)
    relief_shrink, _ = shape.capture_relief(bumped, radius_m=0.08, smooth_iters=2, preserve_volume=0.0)
    assert cap_rep["source"] == "fair"
    assert cap_rep["radius_m"] == pytest.approx(0.08)
    assert cap_rep["smooth_iters"] == 2
    assert cap_rep["max_mm"] > 12.0

    # Volume-preserving unshrink suppresses macro shrinkage by >10x relative to plain implicit smoothing.
    far_mask = pos[:, 1] < -0.2
    far_keep_mm = float(np.linalg.norm(relief.arrays["local"][far_mask], axis=1).max()) * 1000.0
    far_shrink_mm = float(np.linalg.norm(relief_shrink.arrays["local"][far_mask], axis=1).max()) * 1000.0
    assert far_keep_mm < 4.0
    assert far_keep_mm < 0.1 * far_shrink_mm

    smooth_base, _ = shape.fair(bumped, radius_m=0.08, iterations=2, preserve_volume=1.0)
    rebuilt, _ = shape.apply_relief(smooth_base, relief)
    err = float(np.linalg.norm(rebuilt.point["position"] - bumped.point["position"], axis=1).max())
    assert err < 1e-5

    relief_auto, auto_rep = shape.capture_relief(bumped)
    assert auto_rep["radius_m"] > 0.0
    assert auto_rep["max_mm"] > 10.0
    assert relief_auto.value["radius_m"] == pytest.approx(auto_rep["radius_m"])


def test_nonrigid_bend_60deg_and_scale_1p3x_preserve_and_proportional() -> None:
    side = 25
    length = 0.6
    base = tri_grid(side=side, spacing=length / (side - 1))
    base_pos = base.point["position"].copy()
    base_pos[:, 1] -= length / 2
    base = base.replace(point={"position": base_pos})

    # Local Gaussian ridge + gentle tangential lean centered on the strip.
    u_coords = base_pos[:, 0].astype(np.float64)
    v_coords = base_pos[:, 1].astype(np.float64)
    bump = np.exp(-(((u_coords - length / 2.0) / 0.06) ** 2) - (v_coords / 0.05) ** 2)
    bump_h, bump_t = 0.014 * bump, 0.002 * bump
    detailed = base.replace(point={"position": base_pos + np.column_stack([bump_t, np.zeros_like(bump), bump_h])})

    relief, _ = shape.capture_relief(detailed, base=base)

    # Bend the strip 60 deg into a circular arc and scale 1.3x uniformly.
    scale = 1.3
    bend_rad = math.radians(60.0)
    arc_r = (length * scale) / bend_rad
    theta = (u_coords / length - 0.5) * bend_rad
    bent_pos = np.column_stack(
        [
            arc_r * np.sin(theta),
            v_coords * scale,
            arc_r * (np.cos(theta) - 1.0),
        ]
    ).astype(np.float32)
    bent_base = base.replace(point={"position": bent_pos})

    # scale_mode="preserve": relief amplitude stays at original physical height (~14 mm).
    out_pres, rep_pres = shape.apply_relief(bent_base, relief, scale_mode="preserve")
    assert rep_pres["folds"]["inverted"] == 0
    assert rep_pres["folds"]["collapsed"] == 0
    assert rep_pres["max_twist_deg"] < 5.0
    assert rep_pres["warnings"] == []

    center_row = len(base_pos) // 2
    delta_pres = out_pres.point["position"][center_row].astype(np.float64) - bent_pos[center_row].astype(np.float64)
    # Normal at theta=0 is +Z; tangent along strip is +X.
    assert delta_pres[2] == pytest.approx(0.014, abs=3e-4)
    assert delta_pres[0] == pytest.approx(0.002, abs=3e-4)

    off_row = center_row + side // 4
    theta_off = float(theta[off_row])
    expected_normal_off = np.array([math.sin(theta_off), 0.0, math.cos(theta_off)])
    delta_off = out_pres.point["position"][off_row].astype(np.float64) - bent_pos[off_row].astype(np.float64)
    assert float(np.dot(delta_off, expected_normal_off)) == pytest.approx(float(bump_h[off_row]), abs=3e-4)

    out_prop, rep_prop = shape.apply_relief(bent_base, relief, scale_mode="proportional")
    assert rep_prop["folds"]["inverted"] == 0
    assert rep_prop["folds"]["collapsed"] == 0
    delta_prop = out_prop.point["position"][center_row].astype(np.float64) - bent_pos[center_row].astype(np.float64)
    assert delta_prop[2] == pytest.approx(0.014 * scale, abs=4e-4)
    assert delta_prop[0] == pytest.approx(0.002 * scale, abs=4e-4)


def test_frame_modes_normal_and_world() -> None:
    base = tri_grid(side=7, spacing=0.05)
    pos = base.point["position"].astype(np.float64).copy()
    det = pos.copy()
    det[24] += np.array([0.008, -0.005, 0.012])
    detailed = base.replace(point={"position": det.astype(np.float32)})

    # frame="normal" drops tangential slide and keeps only normal height.
    rel_n, _ = shape.capture_relief(detailed, base=base, frame="normal")
    rebuilt_n, _ = shape.apply_relief(base, rel_n)
    delta_n = rebuilt_n.point["position"][24] - base.point["position"][24]
    np.testing.assert_allclose(delta_n, [0.0, 0.0, 0.012], atol=1e-6)

    # frame="world" keeps world-axis displacement unchanged even after rotating base 90 deg around Y.
    rel_w, _ = shape.capture_relief(detailed, base=base, frame="world")
    rot_y = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    base_rot = shape.transform(base, matrix=rot_y)
    rebuilt_w, _ = shape.apply_relief(base_rot, rel_w)
    delta_w = rebuilt_w.point["position"][24] - base_rot.point["position"][24]
    np.testing.assert_allclose(delta_w, [0.008, -0.005, 0.012], atol=1e-6)


def test_region_masking_and_weights() -> None:
    base = quad_grid(side=7, spacing=0.05)
    n_faces = len(base.face["size"])
    left_mask = np.array([(i % 6) < 3 for i in range(n_faces)], dtype=bool)
    base = base.replace(face={"region/left": left_mask, "region/right": ~left_mask})

    pos = base.point["position"].copy()
    pos[:, 2] += 0.01
    detailed = base.replace(point={"position": pos})

    # Region masking on capture_relief zeroes relief outside region.
    rel_left, _ = shape.capture_relief(detailed, base=base, region="left")
    applied_left, _ = shape.apply_relief(base, rel_left)
    right_only_rows = [y * 7 + x for y in range(7) for x in range(4, 7)]
    np.testing.assert_array_equal(
        applied_left.point["position"][right_only_rows], base.point["position"][right_only_rows]
    )
    assert float(applied_left.point["position"][0, 2]) == pytest.approx(0.01, abs=1e-6)

    # Full relief with soft_select weights + amplified/negative weight on apply_relief.
    rel_all, _ = shape.capture_relief(detailed, base=base)
    sel = sculpt.soft_select(base, at=base.point["position"][24], extent=0.12)
    out_soft, _ = shape.apply_relief(base, rel_all, weights=sel, weight=1.5)
    assert float(out_soft.point["position"][24, 2]) == pytest.approx(0.015, abs=1e-6)
    assert float(out_soft.point["position"][0, 2]) == pytest.approx(0.0, abs=1e-6)

    out_neg, _ = shape.apply_relief(base, rel_all, weight=-0.5)
    np.testing.assert_allclose(out_neg.point["position"][:, 2], -0.005, atol=1e-6)

    out_zero, rep_zero = shape.apply_relief(base, rel_all, weight=0.0)
    assert out_zero is base
    assert rep_zero["applied"] == 0
    assert rep_zero["warnings"] == []


def test_reordered_and_partially_missing_point_ids() -> None:
    base = quad_grid(side=7, spacing=0.05)
    detailed = base.replace(point={"position": base.point["position"] + np.array([0.0, 0.0, 0.01], dtype=np.float32)})
    rel_all, _ = shape.capture_relief(detailed, base=base)
    perm = np.arange(len(base.point["id"]))[::-1]
    inv_perm = np.argsort(perm)
    base_perm = Geometry.polygons(
        base.point["position"][perm],
        inv_perm[base.corner["point"]],
        base.face["size"],
        point_ids=base.point["id"][perm],
        face_ids=base.face["id"],
    )
    rel_perm, _ = shape.capture_relief(detailed, base=base_perm)
    rebuilt_perm, rep_perm = shape.apply_relief(base_perm, rel_perm)
    np.testing.assert_allclose(rebuilt_perm.point["position"], detailed.point["position"][perm], atol=1e-6)
    assert rep_perm["missing"] == []

    sub_quads = base.corner["point"].reshape(-1, 4)[:6]
    used_rows, inv_sub = np.unique(sub_quads, return_inverse=True)
    partial = Geometry.polygons(
        base.point["position"][used_rows],
        inv_sub,
        4,
        point_ids=base.point["id"][used_rows],
        face_ids=base.face["id"][:6],
    )
    out_part, rep_part = shape.apply_relief(partial, rel_all)
    assert rep_part["matched"] == len(used_rows)
    assert len(rep_part["missing"]) == len(base.point["id"]) - len(used_rows)
    assert any("missing" in w for w in rep_part["warnings"])
    np.testing.assert_allclose(out_part.point["position"][:, 2], 0.01, atol=1e-6)

    disjoint = quad_grid(side=3, spacing=0.05, id_start=9000)
    out_disjoint, rep_disjoint = shape.apply_relief(disjoint, rel_all)
    assert out_disjoint is disjoint
    assert rep_disjoint["matched"] == 0
    assert any("no relief points matched" in w for w in rep_disjoint["warnings"])


def test_preserves_attributes() -> None:
    rich = _rich_quad_patch()
    det_pos = rich.point["position"].copy()
    det_pos[12, 2] += 0.012
    detailed = rich.replace(point={"position": det_pos})
    relief, _ = shape.capture_relief(detailed, base=rich)

    soft_rich = simulate.soften(rich, material={"kind": "membrane", "tension_n_m": 10.0, "area_n_m": 20.0})
    out, rep = shape.apply_relief(soft_rich, relief)
    assert rep["applied"] == 1
    assert rep["folds"]["inverted"] == 0

    for key in ("rest", "morph/smile", "skin_joint", "skin_weight", "outline_normal"):
        assert key in out.point
        assert np.isfinite(out.point[key]).all()
    for key in ("normal", "shading_normal", "uv", "uv1", "color", "tangent"):
        assert key in out.corner
        assert np.isfinite(out.corner[key]).all()
    for key in ("region/left", "region/right", "material"):
        assert key in out.face
        np.testing.assert_array_equal(out.face[key], rich.face[key])
    for key in ("crease", "seam", "region/ridge"):
        assert key in out.edge
        np.testing.assert_array_equal(out.edge[key], rich.edge[key])
    assert out.whole["joints"] == rich.whole["joints"]
    assert out.whole["materials"] == rich.whole["materials"]
    assert out.whole["landmarks"] == rich.whole["landmarks"]
    assert out.whole["smooth_grazing"] is True

    np.testing.assert_allclose(np.linalg.norm(out.corner["normal"], axis=1), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(out.corner["shading_normal"], axis=1), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(out.point["outline_normal"], axis=1), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(out.corner["tangent"][:, :3], axis=1), 1.0, atol=1e-4)
    np.testing.assert_array_equal(out.corner["tangent"][:, 3], rich.corner["tangent"][:, 3])
    np.testing.assert_array_equal(out.point["skin_joint"][out.point["skin_weight"] == 0.0], 0)
    np.testing.assert_allclose(out.point["rest"], out.point["position"], atol=1e-6)


def test_faired_relief_keeps_split_seam_closed() -> None:
    seamed, seam_a, seam_b = seamed_grid()
    seamed_base, _ = shape.fair(seamed, radius_m=0.12, iterations=2, preserve_volume=1.0)
    rel_seam, _ = shape.capture_relief(seamed, radius_m=0.12, smooth_iters=2, preserve_volume=1.0)
    rebuilt_seam, _ = shape.apply_relief(seamed_base, rel_seam)
    np.testing.assert_allclose(
        rebuilt_seam.point["position"][seam_a], rebuilt_seam.point["position"][seam_b], atol=1e-6
    )


def test_warnings_for_folds_twist_fallback_and_zero_relief() -> None:
    base = tri_grid(side=5, spacing=0.1)
    _, rep_zero = shape.capture_relief(base, base=base)
    assert any("zero everywhere" in w for w in rep_zero["warnings"])

    det_pos = base.point["position"].copy()
    center = 12
    det_pos[center] += np.array([0.01, 0.005, 0.01], dtype=np.float32)
    detailed = base.replace(point={"position": det_pos})
    relief, _ = shape.capture_relief(detailed, base=base)

    sec_id = int(relief.arrays["sec_neighbor_id"][center])
    sec_row = int(np.flatnonzero(base.point["id"] == sec_id)[0])
    twisted_pos = base.point["position"].astype(np.float64).copy()
    rel_v = twisted_pos[sec_row] - twisted_pos[center]
    ang = math.radians(70.0)
    c_a, s_a = math.cos(ang), math.sin(ang)
    rot_z = np.array([[c_a, -s_a, 0.0], [s_a, c_a, 0.0], [0.0, 0.0, 1.0]])
    twisted_pos[sec_row] = twisted_pos[center] + rot_z @ rel_v
    twisted = base.replace(point={"position": twisted_pos.astype(np.float32)})
    _, rep_twist = shape.apply_relief(twisted, relief)
    assert rep_twist["max_twist_deg"] > 60.0
    assert any("twist" in w for w in rep_twist["warnings"])

    _, rep_fold = shape.apply_relief(base, relief, weight=20.0)
    assert rep_fold["folds"]["inverted"] > 0
    assert any("inverted" in w for w in rep_fold["warnings"])

    broken = Data(
        relief.to_plain(),
        {
            **relief.arrays,
            "ref_neighbor_id": np.full_like(relief.arrays["ref_neighbor_id"], 999999),
            "sec_neighbor_id": np.full_like(relief.arrays["sec_neighbor_id"], 999998),
        },
    )
    _, rep_fb = shape.apply_relief(base, broken)
    assert rep_fb["fallback_frames"] >= 1
    assert any("lost their reference edge" in w for w in rep_fb["warnings"])


def test_capture_and_apply_named_line() -> None:
    rich = _rich_quad_patch()
    det_rich = rich.replace(point={"position": rich.point["position"] + np.array([0.0, 0.0, 0.01], dtype=np.float32)})
    rel_line, rep_line = shape.capture_relief(det_rich, base=rich, ids="ridge")
    assert rep_line["active"] == 5
    out_line, rep_out = shape.apply_relief(rich, rel_line, ids="ridge")
    assert rep_out["applied"] == 5
    np.testing.assert_allclose(out_line.point["position"][:5, 2], 0.01, atol=1e-6)
    np.testing.assert_array_equal(out_line.point["position"][5:], rich.point["position"][5:])


def test_capture_relief_error_handling() -> None:
    base = tri_grid(side=4, spacing=0.1, id_start=100)
    pos_nan = base.point["position"].copy()
    pos_nan[0, 0] = np.nan
    nan_geom = Geometry(point={"id": base.point["id"], "position": pos_nan}, corner=base.corner, face=base.face)
    with pytest.raises(ValueError, match="finite"):
        shape.capture_relief(nan_geom, base=base)
    with pytest.raises(ValueError, match="finite"):
        shape.capture_relief(base, base=nan_geom)

    other_topo = quad_grid(side=4, spacing=0.1, id_start=100)
    with pytest.raises(ValueError, match="topology"):
        shape.capture_relief(base, base=other_topo)
    other_ids = tri_grid(side=4, spacing=0.1, id_start=5000)
    with pytest.raises(ValueError, match="missing"):
        shape.capture_relief(base, base=other_ids)

    with pytest.raises(ValueError, match="not both"):
        shape.capture_relief(base, base=base, radius_m=0.1)
    with pytest.raises(ValueError, match="not both"):
        shape.capture_relief(base, base=base, smooth_iters=1)

    with pytest.raises(ValueError, match="frame"):
        shape.capture_relief(base, base=base, frame="cylindrical")
    with pytest.raises(ValueError, match="radius_m"):
        shape.capture_relief(base, radius_m=-0.1)
    with pytest.raises(ValueError, match="smooth_iters"):
        shape.capture_relief(base, smooth_iters=-1)
    with pytest.raises(ValueError, match="preserve_volume"):
        shape.capture_relief(base, preserve_volume=1.5)
    with pytest.raises(ValueError, match="no region"):
        shape.capture_relief(base, base=base, region="nonexistent")

    cloud = Geometry(point={"id": np.arange(3, dtype=np.uint64), "position": np.zeros((3, 3), dtype=np.float32)})
    with pytest.raises(ValueError, match="faces"):
        shape.capture_relief(cloud)


def test_apply_relief_error_handling() -> None:
    base = tri_grid(side=4, spacing=0.1, id_start=100)
    pos_nan = base.point["position"].copy()
    pos_nan[0, 0] = np.nan
    nan_geom = Geometry(point={"id": base.point["id"], "position": pos_nan}, corner=base.corner, face=base.face)
    relief, _ = shape.capture_relief(base, base=base)

    with pytest.raises(ValueError, match="finite"):
        shape.apply_relief(nan_geom, relief)
    with pytest.raises(ValueError, match="finite"):
        shape.apply_relief(base, relief, weight=float("nan"))
    with pytest.raises(TypeError, match="weight"):
        shape.apply_relief(base, relief, weight=True)
    with pytest.raises(ValueError, match="scale_mode"):
        shape.apply_relief(base, relief, scale_mode="stretch")
    with pytest.raises(ValueError, match="no region"):
        shape.apply_relief(base, relief, region="missing_region")
    with pytest.raises(ValueError, match="not both"):
        shape.apply_relief(base, relief, anchor_from=100, anchor_to=101, displacement=[0.1, 0, 0])
    with pytest.raises(ValueError, match="anchor_from"):
        shape.apply_relief(base, relief, anchor_to=101)
    with pytest.raises(ValueError, match="requires"):
        shape.apply_relief(base, relief, anchor_from=100)
    with pytest.raises(ValueError, match="requires"):
        shape.apply_relief(base, relief, transport="geodesic")
    with pytest.raises(ValueError, match="unknown landmark"):
        shape.apply_relief(base, relief, anchor_from="nose_tip", displacement=[0.1, 0, 0])
    with pytest.raises(TypeError, match="Data"):
        shape.apply_relief(base, {"kind": "relief"})
    with pytest.raises(ValueError, match="kind='relief'"):
        shape.apply_relief(base, Data({"kind": "other"}))
    bad_local = relief.arrays["local"].copy()
    bad_local[0, 0] = np.nan
    bad_data = Data(relief.to_plain(), {**relief.arrays, "local": bad_local})
    with pytest.raises(ValueError, match="finite"):
        shape.apply_relief(base, bad_data)


def test_recipe_dag_and_cold_replay_determinism(tmp_path: Path) -> None:
    base = tri_grid(side=9, spacing=0.05)
    pos = base.point["position"].copy()
    pos[40, 2] += 0.016
    detailed = base.replace(point={"position": pos})

    lib = kata.Library(tmp_path / "lib")
    base_asset = lib.add("base_mesh", base, kind="geometry", source="test", author="test", license="CC0-1.0")
    det_asset = lib.add("detail_mesh", detailed, kind="geometry", source="test", author="test", license="CC0-1.0")

    c = (
        kata.Character(lib)
        .apply(source.load, "base", id="src_base", value=base_asset)
        .apply(source.load, "detail", id="src_detail", value=det_asset)
        .apply(
            shape.capture_relief,
            "relief",
            id="cap",
            geometry=kata.At("detail", "src_detail"),
            base=kata.At("base", "src_base"),
        )
        .apply(
            shape.transform,
            "base",
            id="rot",
            geometry=kata.At("base", "src_base"),
            matrix=rigid_matrix().tolist(),
        )
        .apply(
            shape.apply_relief,
            "out",
            id="apply",
            geometry=kata.At("base", "rot"),
            relief=kata.At("relief", "cap"),
        )
    )

    out_before = c["out"]
    assert isinstance(out_before, Geometry)
    save_path = tmp_path / "saved"
    kata.save(c, save_path)
    reopened = kata.open(save_path, lib)["out"]
    assert isinstance(reopened, Geometry)
    np.testing.assert_array_equal(reopened.point["position"], out_before.point["position"])
    assert kata.core.value.digest(reopened) == kata.core.value.digest(out_before)

    # Cold replay after deleting cache must match identically.
    shutil.rmtree(save_path / "cache")
    rebuilt = kata.open(save_path, lib)["out"]
    assert isinstance(rebuilt, Geometry)
    np.testing.assert_array_equal(rebuilt.point["position"], out_before.point["position"])
    assert kata.core.value.digest(rebuilt) == kata.core.value.digest(out_before)


def test_soft_capture_replays_the_weighted_fairing_once() -> None:
    mesh = tri_grid(side=5, spacing=0.05)
    pos = mesh.point["position"].copy()
    pos[12, 2] += 0.02
    detailed = mesh.replace(point={"position": pos})
    weights = np.linspace(0.0, 1.0, len(pos))
    smooth, _ = shape.fair(detailed, radius_m=0.08, weights=weights, iterations=2, preserve_volume=1.0)
    assert smooth.point["position"][12, 2] < pos[12, 2]
    relief, _ = shape.capture_relief(detailed, radius_m=0.08, weights=weights)
    replay, report = shape.apply_relief(smooth, relief)
    np.testing.assert_allclose(replay.point["position"], pos, atol=1e-7)
    assert report["warnings"] == []

    explicit, _ = shape.capture_relief(detailed, base=mesh, weights=weights)
    masked, _ = shape.apply_relief(mesh, explicit)
    assert masked.point["position"][12, 2] == pytest.approx(0.01)


def test_collinear_surface_cannot_carry_relief() -> None:
    base = Geometry.polygons([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])
    detailed = base.replace(point={"position": [[0, 0, 0], [1, 0, 0.01], [2, 0, 0]]})
    relief, capture = shape.capture_relief(detailed, base=base)
    assert any("zero surface normal" in warning for warning in capture["warnings"])
    replay, report = shape.apply_relief(base, relief)
    np.testing.assert_array_equal(replay.point["position"], detailed.point["position"])
    assert any("zero surface normal" in warning for warning in report["warnings"])
    with pytest.raises(ValueError, match="non-degenerate triangle"):
        shape.apply_relief(base, relief, anchor_from=0, anchor_to=1)


def test_empty_relief_is_an_identity_with_warnings_list() -> None:
    empty = Geometry(point={"id": np.empty(0, dtype=np.uint64), "position": np.empty((0, 3), dtype=np.float32)})
    relief, capture = shape.capture_relief(empty)
    assert capture["warnings"] == []
    out, report = shape.apply_relief(empty, relief)
    assert out is empty
    assert report["applied"] == report["matched"] == 0
    assert report["warnings"] == []


def test_split_stable_ids_preserve_one_match_per_target_point() -> None:
    mesh = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        [[0, 1, 2], [3, 4, 5]],
        point_ids=[10, 11, 12, 11, 13, 12],
    )
    pos = mesh.point["position"].copy()
    pos[[1, 3]] += [0.02, 0.01, 0.03]
    relief, _ = shape.capture_relief(mesh.replace(point={"position": pos}), base=mesh)
    replay, report = shape.apply_relief(mesh, relief)
    assert report["matched"] == len(pos)
    np.testing.assert_allclose(replay.point["position"], pos, atol=1e-7)


def test_rejects_incompatible_relief_payload() -> None:
    mesh = tri_grid(side=3)
    relief, _ = shape.capture_relief(mesh, base=mesh)
    incompatible = Data({**relief.value, "version": 0}, relief.arrays)
    with pytest.raises(ValueError, match="version"):
        shape.apply_relief(mesh, incompatible)
    bad_scale = Data(relief.value, {**relief.arrays, "local_scale": np.zeros(9)})
    with pytest.raises(ValueError, match="positive"):
        shape.apply_relief(mesh, bad_scale)
