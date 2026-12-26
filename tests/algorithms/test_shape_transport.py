"""Geodesic relief transport over flat, curved and disconnected surfaces."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kata.algorithms import shape
from kata.core.value import Geometry
from tests.algorithms.shape_fixtures import rigid_matrix, seamed_grid, tri_grid


def _cylinder_patch(
    n_theta: int = 25,
    n_y: int = 15,
    *,
    radius: float = 0.5,
    theta_span_deg: float = 120.0,
    height: float = 0.6,
) -> tuple[Geometry, np.ndarray, np.ndarray]:
    thetas = np.linspace(math.radians(-theta_span_deg / 2.0), math.radians(theta_span_deg / 2.0), n_theta)
    ys = np.linspace(-height / 2.0, height / 2.0, n_y)
    tt, yy = np.meshgrid(thetas, ys)
    t_flat = tt.ravel()
    y_flat = yy.ravel()
    pos = np.column_stack([radius * np.cos(t_flat), y_flat, radius * np.sin(t_flat)]).astype(np.float32)
    tris: list[list[int]] = []
    for j in range(n_y - 1):
        for i in range(n_theta - 1):
            a = j * n_theta + i
            # Orient outward radial normals: d/dy x d/dtheta points outward (+cos t, 0, +sin t).
            tris.extend([[a, a + n_theta, a + n_theta + 1], [a, a + n_theta + 1, a + 1]])
    geom = Geometry.polygons(
        pos,
        tris,
        3,
        point_ids=np.arange(1, 1 + len(pos), dtype=np.uint64),
        face_ids=np.arange(1, 1 + len(tris), dtype=np.uint64),
    )
    return geom, t_flat, y_flat


def _spherical_dome(rings: int = 10, sectors: int = 24, radius: float = 0.5) -> Geometry:
    pts: list[list[float]] = [[0.0, radius, 0.0]]
    for r in range(1, rings + 1):
        theta = (0.42 * math.pi) * r / rings
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(sectors):
            phi = 2.0 * math.pi * s / sectors
            pts.append([radius * st * math.cos(phi), radius * ct, radius * st * math.sin(phi)])
    tris: list[list[int]] = []
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([0, 1 + nxt, 1 + s])
    for r in range(1, rings):
        row0 = 1 + (r - 1) * sectors
        row1 = 1 + r * sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            tris.extend([[row0 + s, row0 + nxt, row1 + nxt], [row0 + s, row1 + nxt, row1 + s]])
    return Geometry.polygons(
        np.array(pts, dtype=np.float32),
        tris,
        3,
        point_ids=np.arange(10, 10 + len(pts), dtype=np.uint64),
        face_ids=np.arange(10, 10 + len(tris), dtype=np.uint64),
    )


def test_geodesic_carry_flat_anchor_landmark_and_displacement() -> None:
    base = tri_grid(side=17, spacing=0.05)
    pos = base.point["position"].astype(np.float64)
    src_xy = np.array([0.25, 0.40])
    dist2 = np.sum((pos[:, :2] - src_xy) ** 2, axis=1)
    bump = np.exp(-dist2 / (0.07**2))
    det = pos.copy()
    det[:, 0] += 0.004 * bump
    det[:, 2] += 0.018 * bump
    detailed = base.replace(point={"position": det.astype(np.float32)})
    relief, _ = shape.capture_relief(detailed, base=base)

    shifted, rep = shape.apply_relief(
        base,
        relief,
        anchor_from=[0.25, 0.40, 0.0],
        anchor_to=[0.55, 0.40, 0.0],
    )
    assert rep["transport"] == "geodesic"
    assert rep["shift_m"] == pytest.approx(0.30, abs=1e-4)
    assert rep["folds"]["inverted"] == 0

    src_row = 8 * 17 + 5
    dst_row = 8 * 17 + 11
    old_delta = shifted.point["position"][src_row] - base.point["position"][src_row]
    new_delta = shifted.point["position"][dst_row] - base.point["position"][dst_row]
    assert abs(float(old_delta[2])) < 1e-4
    assert float(new_delta[2]) == pytest.approx(0.018, abs=1e-4)
    assert float(new_delta[0]) == pytest.approx(0.004, abs=1e-4)

    src_id = int(base.point["id"][src_row])
    dst_id = int(base.point["id"][dst_row])
    shifted_id, _ = shape.apply_relief(base, relief, anchor_from=src_id, anchor_to=dst_id)
    np.testing.assert_allclose(shifted_id.point["position"], shifted.point["position"], atol=1e-6)

    shifted_disp, rep_disp = shape.apply_relief(base, relief, displacement=[0.30, 0.0, 0.0], transport="geodesic")
    assert rep_disp["shift_m"] == pytest.approx(0.30, abs=1e-3)
    new_delta_disp = shifted_disp.point["position"][dst_row] - base.point["position"][dst_row]
    assert float(new_delta_disp[2]) == pytest.approx(0.018, abs=5e-4)

    src_face = int(base.face["id"][2 * (8 * 16 + 5)])
    dst_face = int(base.face["id"][2 * (8 * 16 + 11)])
    marked = base.replace(
        whole={
            "landmarks": {
                "dimple_old": {"face": src_face, "triangle": 0, "barycentric": [1.0, 0.0, 0.0]},
                "dimple_new": {"face": dst_face, "triangle": 0, "barycentric": [1.0, 0.0, 0.0]},
            }
        }
    )
    shifted_lm, _ = shape.apply_relief(marked, relief, anchor_from="dimple_old", anchor_to="dimple_new")
    np.testing.assert_allclose(shifted_lm.point["position"], shifted.point["position"], atol=1e-6)

    zero_shifted, rep_zero = shape.apply_relief(base, relief, anchor_from=src_id, anchor_to=src_id)
    assert rep_zero["shift_m"] == pytest.approx(0.0)
    np.testing.assert_allclose(zero_shifted.point["position"], detailed.point["position"], atol=1e-6)


def test_fractional_carry_interpolates_between_vertices() -> None:
    base = tri_grid(side=17, spacing=0.05)
    src_row = 8 * 17 + 5
    pos = base.point["position"].copy()
    pos[src_row, 2] = 0.018
    relief, _ = shape.capture_relief(base.replace(point={"position": pos}), base=base)
    # Fractional half-edge shift (0.025 m) moves smoothly without snapping back to zero.
    half_shifted, rep_half = shape.apply_relief(
        base, relief, anchor_from=[0.25, 0.40, 0.0], anchor_to=[0.275, 0.40, 0.0]
    )
    assert rep_half["shift_m"] == pytest.approx(0.025, abs=1e-4)
    z_left = float(half_shifted.point["position"][src_row, 2])
    z_right = float(half_shifted.point["position"][src_row + 1, 2])
    assert z_left == pytest.approx(z_right, abs=5e-4)
    assert z_left == pytest.approx(0.009, abs=1e-6)


def test_geodesic_carry_curved_cylinder_60deg_parallel_transport() -> None:
    radius = 0.5
    base, thetas, ys = _cylinder_patch(n_theta=25, n_y=15, radius=radius, theta_span_deg=120.0, height=0.6)
    pos = base.point["position"].astype(np.float64)

    theta_from = math.radians(-20.0)
    theta_to = math.radians(40.0)
    arc_dist = np.hypot(radius * (thetas - theta_from), ys)
    bump = np.exp(-((arc_dist / 0.08) ** 2))

    radial = np.column_stack([np.cos(thetas), np.zeros_like(thetas), np.sin(thetas)])
    e_theta = np.column_stack([-np.sin(thetas), np.zeros_like(thetas), np.cos(thetas)])
    det = pos + (0.015 * bump)[:, None] * radial + (0.004 * bump)[:, None] * e_theta
    detailed = base.replace(point={"position": det.astype(np.float32)})
    relief, _ = shape.capture_relief(detailed, base=base)

    src_row = int(np.argmin(np.hypot(thetas - theta_from, ys)))
    dst_row = int(np.argmin(np.hypot(thetas - theta_to, ys)))
    shifted, rep = shape.apply_relief(
        base,
        relief,
        anchor_from=int(base.point["id"][src_row]),
        anchor_to=int(base.point["id"][dst_row]),
    )
    assert rep["transport"] == "geodesic"
    assert rep["folds"]["inverted"] == 0
    assert rep["folds"]["collapsed"] == 0
    expected_arc = radius * abs(theta_to - theta_from)
    assert rep["shift_m"] == pytest.approx(expected_arc, rel=0.04)

    delta_old = shifted.point["position"][src_row].astype(np.float64) - pos[src_row]
    delta_new = shifted.point["position"][dst_row].astype(np.float64) - pos[dst_row]
    assert float(np.linalg.norm(delta_old)) < 1e-3

    radial_dst = radial[dst_row]
    e_theta_dst = e_theta[dst_row]
    assert float(np.dot(delta_new, radial_dst)) == pytest.approx(0.015, abs=1.5e-3)
    assert float(np.dot(delta_new, e_theta_dst)) == pytest.approx(0.004, abs=1.5e-3)


def test_geodesic_carry_curved_dome_and_boundary_clamp() -> None:
    dome = _spherical_dome(rings=12, sectors=24, radius=0.5)
    pos = dome.point["position"].astype(np.float64)
    # Place a dimple off-apex at (r=3, s=0) and shift it around the dome to (r=5, s=6).
    src_row = 1 + 2 * 24 + 0
    dst_row = 1 + 4 * 24 + 6
    d_src = np.linalg.norm(pos - pos[src_row], axis=1)
    normals = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    dimpled = dome.replace(
        point={"position": (pos - normals * (0.012 * np.exp(-((d_src / 0.08) ** 2)))[:, None]).astype(np.float32)}
    )
    relief, _ = shape.capture_relief(dimpled, base=dome)

    shifted, rep = shape.apply_relief(
        dome,
        relief,
        anchor_from=int(dome.point["id"][src_row]),
        anchor_to=int(dome.point["id"][dst_row]),
    )
    assert rep["folds"]["inverted"] == 0
    delta_dst = shifted.point["position"][dst_row].astype(np.float64) - pos[dst_row]
    delta_src = shifted.point["position"][src_row].astype(np.float64) - pos[src_row]
    assert float(np.dot(delta_dst, normals[dst_row])) == pytest.approx(-0.012, abs=2e-3)
    assert abs(float(np.dot(delta_src, normals[src_row]))) < 1.5e-3

    _, rep_clamp = shape.apply_relief(
        dome, relief, anchor_from=int(dome.point["id"][src_row]), displacement=[2.0, 0.0, 0.0]
    )
    assert any("clamped" in w for w in rep_clamp["warnings"])


def test_geodesic_carry_nonmanifold_fallback() -> None:
    base = tri_grid(side=9, spacing=0.05)
    pos = base.point["position"].tolist()
    tris = base.corner["point"].reshape(-1, 3).tolist()
    # Attach a non-manifold fin sharing interior edge (40, 41) so geometry-central declines and Dijkstra runs.
    fin_idx = len(pos)
    pos.append([0.225, 0.20, 0.04])
    tris.append([40, 41, fin_idx])
    nm = Geometry.polygons(
        np.array(pos, dtype=np.float32),
        tris,
        3,
        point_ids=np.arange(1, 1 + len(pos), dtype=np.uint64),
    )
    det_pos = nm.point["position"].copy()
    det_pos[20, 2] += 0.012
    detailed = nm.replace(point={"position": det_pos})
    relief, _ = shape.capture_relief(detailed, base=nm)

    shifted, rep = shape.apply_relief(
        nm,
        relief,
        anchor_from=int(nm.point["id"][20]),
        anchor_to=int(nm.point["id"][24]),
    )
    assert any("non-manifold" in w for w in rep["warnings"])
    assert float(shifted.point["position"][24, 2]) > 0.008


def test_carry_on_a_rotated_surface() -> None:
    base = tri_grid(side=15, spacing=0.05)
    pos = base.point["position"].astype(np.float64)
    src_xy = np.array([0.20, 0.35])
    bump = np.exp(-np.sum((pos[:, :2] - src_xy) ** 2, axis=1) / (0.07**2))
    det = pos.copy()
    det[:, 2] += 0.015 * bump
    detailed = base.replace(point={"position": det.astype(np.float32)})
    relief, _ = shape.capture_relief(detailed, base=base)

    # Rotate base by arbitrary rigid transform and simultaneously shift the relief across the rotated surface.
    mat = rigid_matrix()
    base_rot = shape.transform(base, matrix=mat)
    src_row = 7 * 15 + 4
    dst_row = 7 * 15 + 10
    shifted_rot, rep = shape.apply_relief(
        base_rot,
        relief,
        anchor_from=int(base_rot.point["id"][src_row]),
        anchor_to=int(base_rot.point["id"][dst_row]),
    )
    assert rep["folds"]["inverted"] == 0
    rot_normal = mat[:3, :3] @ np.array([0.0, 0.0, 1.0])
    delta_dst = shifted_rot.point["position"][dst_row].astype(np.float64) - base_rot.point["position"][dst_row].astype(
        np.float64
    )
    delta_src = shifted_rot.point["position"][src_row].astype(np.float64) - base_rot.point["position"][src_row].astype(
        np.float64
    )
    assert float(np.dot(delta_dst, rot_normal)) == pytest.approx(0.015, abs=3e-4)
    assert abs(float(np.dot(delta_src, rot_normal))) < 2e-4


def test_rejects_anchors_on_disconnected_components() -> None:
    g1 = tri_grid(side=3, spacing=0.05, id_start=10)
    p2 = g1.point["position"] + np.array([2.0, 0.0, 0.0], dtype=np.float32)
    t2 = g1.corner["point"].reshape(-1, 3) + len(g1.point["id"])
    two = Geometry.polygons(
        np.vstack([g1.point["position"], p2]),
        np.vstack([g1.corner["point"].reshape(-1, 3), t2]),
        3,
        point_ids=np.arange(10, 10 + 2 * len(g1.point["id"]), dtype=np.uint64),
    )
    det_two = two.point["position"].copy()
    det_two[4, 2] += 0.01
    rel_two, _ = shape.capture_relief(two.replace(point={"position": det_two}), base=two)
    with pytest.raises(ValueError, match="disconnected"):
        shape.apply_relief(two, rel_two, anchor_from=14, anchor_to=23)


def test_geodesic_carry_from_one_selected_copy_of_a_seam() -> None:
    seamed, seam_a, seam_b = seamed_grid()
    flat = seamed.point["position"].copy()
    flat[:, 2] = 0
    base = Geometry.polygons(flat, seamed.corner["point"], point_ids=seamed.point["id"])
    ids = base.point["id"]
    relief, _ = shape.capture_relief(seamed, base=base, ids=[int(ids[seam_b])])
    shifted, report = shape.apply_relief(base, relief, anchor_from=int(ids[seam_b]), anchor_to=int(ids[seam_a + 1]))
    assert report["shift_m"] == pytest.approx(0.1)
    assert shifted.point["position"][seam_a + 1, 2] == pytest.approx(0.05, abs=1e-6)
    np.testing.assert_array_equal(shifted.point["position"][[seam_a, seam_b], 2], 0.0)
