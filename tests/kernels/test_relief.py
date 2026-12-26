"""Pure-array unit tests for `kata.kernels.shape.relief`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kata.kernels import normals as normal_kernel
from kata.kernels.shape import logmap as rt
from kata.kernels.shape import relief as rk


def _grid_arrays(side: int = 7, spacing: float = 0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, ys = np.meshgrid(np.arange(side) * spacing, np.arange(side) * spacing)
    pos = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(side * side)]).astype(np.float64)
    tris: list[list[int]] = []
    edges: list[list[int]] = []
    for y in range(side - 1):
        for x in range(side - 1):
            a = y * side + x
            b = a + 1
            c = a + side + 1
            d = a + side
            tris.extend([[a, b, c], [a, c, d]])
            edges.extend([[a, b], [b, c], [c, d], [d, a]])
    ids = np.arange(100, 100 + side * side, dtype=np.uint64)
    return pos, np.array(tris, dtype=np.int64), ids, np.array(edges, dtype=np.int64)


def _rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    kx, ky, kz = k
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * skew + (1.0 - math.cos(angle_rad)) * (skew @ skew)


def test_capture_and_target_frames_orthonormal_and_so3_covariant() -> None:
    pos, tris, ids, poly_edges = _grid_arrays(side=5, spacing=0.1)
    pos[:, 2] = 0.02 * np.sin(pos[:, 0] * math.pi * 2.0) * np.cos(pos[:, 1] * math.pi * 2.0)
    cap = rk.build_capture_frames(pos, tris, ids, polygon_edges=poly_edges)

    assert cap.frames.shape == (len(pos), 3, 3)
    assert bool(cap.valid_normal.all())
    assert bool(cap.ref_edges.has_ref.all())
    assert bool(cap.ref_edges.has_sec.all())
    for mat in cap.frames:
        np.testing.assert_allclose(mat @ mat.T, np.eye(3), atol=1e-12)
        assert float(np.linalg.det(mat)) == pytest.approx(1.0, abs=1e-12)

    rot = _rotation_matrix(np.array([1.0, -2.0, 0.5]), 1.23)
    shift = np.array([0.4, -0.7, 1.2])
    rot_pos = pos @ rot.T + shift
    tgt = rk.build_target_frames(rot_pos, tris, ids, cap.ref_edges, polygon_edges=poly_edges)

    expected_frames = np.einsum("nij,kj->nik", cap.frames, rot)
    np.testing.assert_allclose(tgt.frames, expected_frames, atol=1e-12)
    np.testing.assert_allclose(tgt.local_scale, cap.local_scale, atol=1e-12)
    assert float(tgt.twist_deg.max()) < 1e-10
    assert not bool(tgt.fallback_mask.any())


def test_encode_decode_roundtrip_all_frames_and_secondary_recovery() -> None:
    pos, tris, ids, poly_edges = _grid_arrays(side=5, spacing=0.1)
    cap = rk.build_capture_frames(pos, tris, ids, polygon_edges=poly_edges)
    rng = np.random.default_rng(7)
    detailed = pos + rng.normal(scale=0.005, size=pos.shape)

    for mode in ("tangent", "world"):
        loc = rk.encode_relief(detailed, pos, cap.frames, frame=mode)
        decoded = rk.decode_relief(loc, cap.frames, np.ones(len(pos)), frame=mode)
        np.testing.assert_allclose(pos + decoded, detailed, atol=1e-14)

    loc_n = rk.encode_relief(detailed, pos, cap.frames, frame="normal")
    assert np.all(loc_n[:, :2] == 0.0)
    dec_n = rk.decode_relief(loc_n, cap.frames, np.ones(len(pos)), frame="normal")
    expected_n = np.einsum("ij,ij->i", detailed - pos, cap.frames[:, 2, :])[:, None] * cap.frames[:, 2, :]
    np.testing.assert_allclose(dec_n, expected_n, atol=1e-14)

    # Removing primary neighbor falls back cleanly to secondary neighbor rotated by -sec_angle.
    broken_ref = rk.RefEdges(
        ref_neighbor_id=np.full_like(cap.ref_edges.ref_neighbor_id, 999999),
        has_ref=cap.ref_edges.has_ref,
        sec_neighbor_id=cap.ref_edges.sec_neighbor_id,
        has_sec=cap.ref_edges.has_sec,
        sec_angle=cap.ref_edges.sec_angle,
    )
    recovered = rk.build_target_frames(pos, tris, ids, broken_ref, polygon_edges=poly_edges)
    np.testing.assert_allclose(recovered.frames, cap.frames, atol=1e-12)
    assert not bool(recovered.fallback_mask.any())


def test_twist_detection_and_proportional_scale_ratios() -> None:
    pos, tris, ids, poly_edges = _grid_arrays(side=3, spacing=0.1)
    cap = rk.build_capture_frames(pos, tris, ids, polygon_edges=poly_edges)
    center = 4
    sec_id = int(cap.ref_edges.sec_neighbor_id[center])
    sec_row = int(np.flatnonzero(ids == sec_id)[0])

    # Rotate secondary neighbor by 60 deg around center normal to induce strong in-plane shear/twist.
    twisted_pos = pos.copy()
    rel = pos[sec_row] - pos[center]
    rot60 = _rotation_matrix(np.array([0.0, 0.0, 1.0]), math.radians(60.0))
    twisted_pos[sec_row] = pos[center] + rot60 @ rel
    tgt = rk.build_target_frames(twisted_pos, tris, ids, cap.ref_edges, polygon_edges=poly_edges)
    assert tgt.twist_deg[center] == pytest.approx(60.0, abs=1e-6)

    ratios_preserve = rk.relief_scale_ratios(cap.local_scale, cap.local_scale * 1.4, "preserve")
    ratios_prop = rk.relief_scale_ratios(cap.local_scale, cap.local_scale * 1.4, "proportional")
    np.testing.assert_allclose(ratios_preserve, 1.0, atol=1e-12)
    np.testing.assert_allclose(ratios_prop, 1.4, atol=1e-12)


def test_projection_welded_component_upwind_log_map_and_dijkstra_transport() -> None:
    pos, tris, _, _ = _grid_arrays(side=9, spacing=0.1)
    # Add a disconnected island at x + 5.0 so component extraction must isolate the main sheet.
    island_pos = pos[:4] + np.array([5.0, 0.0, 0.0])
    island_tris = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64) + len(pos)
    all_pos = np.vstack([pos, island_pos])
    all_tris = np.vstack([tris, island_tris])

    anchor_pt = np.array([0.43, 0.37, 0.05])
    comp = rt.extract_connected_component(all_pos, all_tris, rt.SurfaceAnchor(anchor_pt))
    assert len(comp.positions) == len(pos)
    np.testing.assert_allclose(comp.source.point, [0.43, 0.37, 0.0], atol=1e-12)

    normals, _ = rk.triangle_normals(comp.positions, comp.triangles)
    dists, raw_u = rt.dijkstra_transport(
        comp.positions, comp.triangles, normals, comp.source.seed_vertex, np.array([1.0, 0.0, 0.0])
    )
    u_field, _ = normal_kernel.tangent_pair(normals, raw_u)
    log_xy = rt.upwind_log_map(comp.positions, comp.triangles, normals, (dists, u_field), comp.source)

    expected = comp.positions[:, :2] - comp.source.point[:2]
    np.testing.assert_allclose(log_xy, expected, atol=1e-12)

    domain = rt.log_domain(comp, log_xy, comp.source)
    inside, clamped = rt.lookup_log_point(domain, comp, np.array([0.15, -0.10]))
    assert not clamped
    np.testing.assert_allclose(inside.point, [0.58, 0.27, 0.0], atol=1e-12)

    outside, clamped = rt.lookup_log_point(domain, comp, np.array([5.0, 0.0]))
    assert clamped
    assert outside.point[0] == pytest.approx(0.8, abs=1e-9)
