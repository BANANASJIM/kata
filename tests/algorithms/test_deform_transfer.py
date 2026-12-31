"""Tests for `deform.transfer_morphs` and `deform.rbf_warp`."""

from __future__ import annotations

import numpy as np
import pytest

import kata
from kata.algorithms import deform


def _curved_quad_grid(nx: int = 9, ny: int = 9, *, id_base: int = 100) -> kata.Geometry:
    xs = np.linspace(-0.5, 0.5, nx, dtype=np.float32)
    ys = np.linspace(-0.5, 0.5, ny, dtype=np.float32)
    pts = np.array(
        [[x, y, 0.12 * (1.0 - x * x - y * y)] for y in ys for x in xs],
        dtype=np.float32,
    )
    quads = np.array(
        [
            [r * nx + c, r * nx + c + 1, (r + 1) * nx + c + 1, (r + 1) * nx + c]
            for r in range(ny - 1)
            for c in range(nx - 1)
        ],
        dtype=np.uint32,
    )
    point_ids = np.arange(id_base, id_base + len(pts), dtype=np.uint64)
    face_ids = np.arange(id_base, id_base + len(quads), dtype=np.uint64)
    return kata.Geometry.polygons(pts, quads, 4, point_ids=point_ids, face_ids=face_ids)


def _bump_delta(positions: np.ndarray, *, amp: float = 0.08) -> np.ndarray:
    x = positions[:, 0]
    y = positions[:, 1]
    r2 = x * x + y * y
    mask = r2 < 0.16
    w = np.where(mask, (1.0 - np.minimum(r2 / 0.16, 1.0)) ** 2, 0.0)
    delta = np.zeros_like(positions, dtype=np.float32)
    delta[:, 0] = 0.25 * amp * w * x
    delta[:, 1] = 0.5 * amp * w
    delta[:, 2] = amp * w
    return delta


def _rotation_matrix(axis: list[float], deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    rad = np.radians(deg)
    c, s = np.cos(rad), np.sin(rad)
    kx, ky, kz = u
    k = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.asarray(np.eye(3, dtype=np.float64) * c + s * k + (1.0 - c) * np.outer(u, u), dtype=np.float64)


def _cube_landmarks() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )


def _two_joint_skeleton() -> kata.Skeleton:
    w0 = np.eye(4, dtype=np.float32)
    w1 = np.eye(4, dtype=np.float32)
    w1[1, 3] = 0.5
    return kata.Skeleton(
        ("root", "child"),
        {
            "parent": np.array([-1, 0], np.int32),
            "translation": np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]], np.float32),
            "rotation": np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], np.float32),
            "scale": np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], np.float32),
            "inverse_bind": np.stack([np.linalg.inv(w0), np.linalg.inv(w1)], axis=0),
        },
    )


# ---------------------------------------------------------------------------
# deform.transfer_morphs
# ---------------------------------------------------------------------------


def test_transfer_morphs_identity_and_preserves_target_attributes() -> None:
    base = _curved_quad_grid(9, 9)
    delta = _bump_delta(base.point["position"])
    src = base.replace(point={"morph/raise": delta})
    # Add UV seam and region on target to verify quad topology & attributes remain intact.
    n_corners = len(base.corner["point"])
    uv = np.zeros((n_corners, 2), dtype=np.float32)
    uv[:, 0] = np.linspace(0.0, 1.0, n_corners, dtype=np.float32)
    dst = base.replace(
        corner={"uv": uv},
        face={"region/patch": np.ones(len(base.face["id"]), dtype=bool)},
    )

    out, report = deform.transfer_morphs(src, dst)
    assert report["morph_count"] == 1
    assert report["morphs"] == ["raise"]
    assert report["degenerate_triangles"] == 0
    assert report["max_residual"] < 1e-8
    np.testing.assert_array_equal(out.point["position"], dst.point["position"])
    np.testing.assert_array_equal(out.face["size"], dst.face["size"])
    np.testing.assert_array_equal(out.corner["uv"], dst.corner["uv"])
    np.testing.assert_array_equal(out.face["region/patch"], dst.face["region/patch"])
    max_err = float(np.linalg.norm(out.point["morph/raise"] - delta, axis=1).max())
    assert max_err < 1e-5


def test_transfer_morphs_uniform_scale_and_rotation_equivariance() -> None:
    src = _curved_quad_grid(9, 9)
    delta = _bump_delta(src.point["position"], amp=0.06)
    src = src.replace(point={"morph/bulge": delta})

    rot = _rotation_matrix([0.2, 0.9, -0.4], 57.0)
    scale = 1.75
    shift = np.array([0.8, -1.2, 0.3], dtype=np.float64)
    dst_pos = ((src.point["position"].astype(np.float64) * scale) @ rot.T + shift).astype(np.float32)
    dst = src.replace(point={"position": dst_pos, "morph/bulge": None})

    out, report = deform.transfer_morphs(src, dst)
    assert report["max_residual"] < 1e-8
    expected = ((delta.astype(np.float64) * scale) @ rot.T).astype(np.float32)
    max_err = float(np.linalg.norm(out.point["morph/bulge"] - expected, axis=1).max())
    assert max_err < 1e-5


def test_transfer_morphs_anisotropic_stretch_and_64_morph_batch() -> None:
    src = _curved_quad_grid(7, 7)
    base_delta = _bump_delta(src.point["position"], amp=0.05)
    morph_cols = {f"morph/m{k:02d}": (base_delta * ((k + 1) / 64.0)).astype(np.float32) for k in range(64)}
    src = src.replace(point=morph_cols)

    # Anisotropically widen X and narrow Y while tapering lower half.
    p = src.point["position"].copy()
    taper = 1.0 + 0.35 * p[:, 1]
    p[:, 0] *= 1.35 * taper
    p[:, 1] *= 0.85
    p[:, 2] *= 1.15
    dst = _curved_quad_grid(7, 7).replace(point={"position": p})

    out, report = deform.transfer_morphs(src, dst)
    assert report["morph_count"] == 64
    assert len(report["morphs"]) == 64
    assert report["max_residual"] < 1e-8
    # Boundary vertices were static in source and must remain zero (no global drift).
    border = (np.abs(src.point["position"][:, 0]) > 0.45) | (np.abs(src.point["position"][:, 1]) > 0.45)
    assert float(np.abs(out.point["morph/m63"][border]).max()) == 0.0
    # Center peak moves outward along +Z and scales linearly across the 64-morph batch.
    center_idx = int(np.argmin(np.linalg.norm(src.point["position"][:, :2], axis=1)))
    assert out.point["morph/m63"][center_idx, 2] > 0.04
    np.testing.assert_allclose(out.point["morph/m00"] * 64.0, out.point["morph/m63"], atol=1e-4)


def _slit_strip_pair(cols: int = 5) -> tuple[kata.Geometry, kata.Geometry, list[int], list[list[int]], int]:
    src_pts = [[c * 0.1, 0.05 + r * 0.1, 0.0] for r in range(3) for c in range(cols)]
    dst_pts = [[c * 0.1, 0.12 + r * 0.1, 0.0] for r in range(3) for c in range(cols)]
    lo_base = len(src_pts)
    src_pts.extend([c * 0.1, -0.05 - r * 0.1, 0.0] for r in range(3) for c in range(cols))
    dst_pts.extend([c * 0.1, -0.12 - r * 0.1, 0.0] for r in range(3) for c in range(cols))
    quads = [
        [offset + r * cols + c, offset + r * cols + c + 1, offset + (r + 1) * cols + c + 1, offset + (r + 1) * cols + c]
        for offset in (0, lo_base)
        for r in range(2)
        for c in range(cols - 1)
    ]
    ids = np.arange(500, 500 + len(src_pts), dtype=np.uint64)
    close_d = np.zeros((len(src_pts), 3), dtype=np.float32)
    open_d = np.zeros((len(src_pts), 3), dtype=np.float32)
    for r in range(2):
        w = 1.0 - 0.5 * r
        close_d[r * cols : (r + 1) * cols, 1] = -0.05 * w
        close_d[lo_base + r * cols : lo_base + (r + 1) * cols, 1] = 0.05 * w
        open_d[r * cols : (r + 1) * cols, 1] = 0.03 * w
        open_d[lo_base + r * cols : lo_base + (r + 1) * cols, 1] = -0.03 * w

    src = kata.Geometry.polygons(src_pts, quads, 4, point_ids=ids).replace(
        point={"morph/close": close_d, "morph/open": open_d}
    )
    dst = kata.Geometry.polygons(dst_pts, quads, 4, point_ids=ids)
    anchors = [int(ids[2 * cols + c]) for c in range(cols)] + [int(ids[lo_base + 2 * cols + c]) for c in range(cols)]
    pairs = [[int(ids[c]), int(ids[lo_base + c])] for c in range(cols)]
    return src, dst, anchors, pairs, lo_base


def test_transfer_morphs_contact_pairs_and_subset_selection() -> None:
    cols = 5
    src, dst, anchors, pairs, lo_base = _slit_strip_pair(cols)

    out, report = deform.transfer_morphs(
        src,
        dst,
        morphs=["close", "open"],
        anchor_ids=anchors,
        contact_pairs=pairs,
    )
    assert report["max_contact_gap"] < 1e-5
    for c in range(cols):
        hi, lo = c, lo_base + c
        gap_close = float(
            np.linalg.norm(
                (dst.point["position"][hi] + out.point["morph/close"][hi])
                - (dst.point["position"][lo] + out.point["morph/close"][lo])
            )
        )
        gap_open = float(
            np.linalg.norm(
                (dst.point["position"][hi] + out.point["morph/open"][hi])
                - (dst.point["position"][lo] + out.point["morph/open"][lo])
            )
        )
        assert gap_close < 1e-5
        assert gap_open > 0.25

    # Subset morph selection transfers only requested morphs.
    sub_out, sub_report = deform.transfer_morphs(src, dst, morphs=["close"], anchor_ids=anchors)
    assert sub_report["morphs"] == ["close"]
    assert "morph/close" in sub_out.point
    assert "morph/open" not in sub_out.point


def test_transfer_morphs_validation_errors() -> None:
    g1 = _curved_quad_grid(4, 4)
    g2 = _curved_quad_grid(5, 5)
    with pytest.raises(ValueError, match="Put transfer_morphs before the steps that add or cut edges"):
        deform.transfer_morphs(g1, g2)
    with pytest.raises(ValueError, match="no morph"):
        deform.transfer_morphs(g1, g1, morphs=["missing"])
    with pytest.raises(ValueError, match="regularization"):
        deform.transfer_morphs(g1, g1, regularization=-1.0)
    # Faceless geometry must raise ValueError, not KeyError.
    cloud = kata.Geometry(
        point={"id": np.array([0, 1, 2], np.uint64), "position": np.zeros((3, 3), np.float32)},
    )
    with pytest.raises(ValueError, match="need the same points and faces"):
        deform.transfer_morphs(cloud, cloud)
    # Malformed contact_pairs must cite contact_pairs in its error message.
    with pytest.raises(ValueError, match="contact_pairs"):
        deform.transfer_morphs(g1, g1, contact_pairs=[[100, 101, 102]])
    with pytest.raises(TypeError, match="contact_pairs"):
        deform.transfer_morphs(g1, g1, contact_pairs="bad")


def test_transfer_morphs_contact_pair_edge_cases() -> None:
    # 1) Zero source rest gap must not snap parted target gap shut on unrelated morph.
    src_touch = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [-1, 0, 0], [0, -1, 0]],
        [[0, 1, 2], [3, 4, 5]],
    ).replace(
        point={"morph/tip": np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0.2], [0, 0, 0], [0, 0, 0], [0, 0, 0]], np.float32)}
    )
    dst_parted = kata.Geometry.polygons(
        [[0, 0.05, 0], [1, 0.05, 0], [0, 1.05, 0], [0, -0.05, 0], [-1, -0.05, 0], [0, -1.05, 0]],
        [[0, 1, 2], [3, 4, 5]],
    )
    out_parted, _ = deform.transfer_morphs(src_touch, dst_parted, anchor_ids=[1, 4], contact_pairs=[[0, 3]])
    p0 = dst_parted.point["position"][0] + out_parted.point["morph/tip"][0]
    p3 = dst_parted.point["position"][3] + out_parted.point["morph/tip"][3]
    assert float(np.linalg.norm(p0 - p3)) == pytest.approx(0.1, abs=1e-5)

    # 2) Two disconnected floating shells closing via contact_pairs, plus conflicting real-pinned anchors.
    src_shells = kata.Geometry.polygons(
        [[0, 0.05, 0], [1, 0.05, 0], [0.5, 0.55, 0], [0, -0.05, 0], [1, -0.05, 0], [0.5, -0.55, 0]],
        [[0, 1, 2], [3, 5, 4]],
    ).replace(
        point={
            "morph/close": np.array(
                [
                    [0, -0.05, 0.02],
                    [0, -0.05, 0.02],
                    [0, -0.05, 0.02],
                    [0, 0.05, 0.02],
                    [0, 0.05, 0.02],
                    [0, 0.05, 0.02],
                ],
                np.float32,
            )
        }
    )
    dst_shells = kata.Geometry.polygons(
        [[0, 0.12, 0], [1, 0.12, 0], [0.5, 0.62, 0], [0, -0.12, 0], [1, -0.12, 0], [0.5, -0.62, 0]],
        [[0, 1, 2], [3, 5, 4]],
    )
    out_shells, rep = deform.transfer_morphs(src_shells, dst_shells, contact_pairs=[[0, 3], [1, 4]])
    assert rep["max_contact_gap"] < 1e-5
    for hi, lo in ((0, 3), (1, 4)):
        gap = float(
            np.linalg.norm(
                (dst_shells.point["position"][hi] + out_shells.point["morph/close"][hi])
                - (dst_shells.point["position"][lo] + out_shells.point["morph/close"][lo])
            )
        )
        assert gap < 1e-5

    out_pinned, _ = deform.transfer_morphs(src_shells, dst_shells, anchor_ids=[0, 3], contact_pairs=[[0, 3], [1, 4]])
    np.testing.assert_array_equal(out_pinned.point["morph/close"][0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(out_pinned.point["morph/close"][3], [0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# deform.rbf_warp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["thin_plate", "biharmonic", "wendland"])
def test_rbf_warp_exact_affine_and_landmark_reproduction(kernel: str) -> None:
    src_pts = _cube_landmarks()
    rot = _rotation_matrix([0.4, 0.7, 0.5], 38.0)
    scale = np.diag([1.25, 0.9, 1.15])
    linear = rot @ scale
    shift = np.array([0.3, -0.2, 0.5], dtype=np.float64)
    dst_pts = src_pts @ linear.T + shift

    mesh = kata.Geometry.polygons(
        [[0.2, 0.3, 0.4], [0.7, 0.2, 0.5], [0.4, 0.8, 0.3], [0.3, 0.4, 0.8]],
        [[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]],
    )
    out, report = deform.rbf_warp(mesh, src_pts, dst_pts, kernel=kernel)
    assert report["kernel"] == kernel
    assert report["landmark_count"] == len(src_pts)
    assert report["max_landmark_error"] < 1e-10
    expected = (mesh.point["position"].astype(np.float64) @ linear.T + shift).astype(np.float32)
    np.testing.assert_allclose(out.point["position"], expected, atol=1e-5)


def test_rbf_warp_carries_morphs_rest_and_jacobian_normals_tangents() -> None:
    src_pts = _cube_landmarks()
    # 90 deg rotation around Z with 2x stretch along local X -> maps (x, y, z) to (-y, 2x, z).
    linear = np.array([[0.0, -1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dst_pts = src_pts @ linear.T

    base = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]],
        [[0, 1, 2]],
    )
    mesh = base.replace(
        point={
            "morph/shift": np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3]], np.float32),
            "rest": base.point["position"].copy(),
            "outline_normal": np.array([[1.0, 1.0, 0.0]] * 3, np.float32) / np.sqrt(2.0),
        },
        corner={
            "normal": np.array([[0.0, 0.0, 1.0]] * 3, np.float32),
            "shading_normal": np.array([[1.0, 1.0, 0.0]] * 3, np.float32) / np.sqrt(2.0),
            "tangent": np.array([[1.0, 0.0, 0.0, -1.0]] * 3, np.float32),
        },
    )

    out, _ = deform.rbf_warp(mesh, src_pts, dst_pts, carry_morphs=True, update_rest=True)
    expected_delta = (np.array([0.1, 0.2, 0.3]) @ linear.T).astype(np.float32)
    np.testing.assert_allclose(out.point["morph/shift"][0], expected_delta, atol=1e-5)
    np.testing.assert_allclose(out.point["rest"], out.point["position"], atol=1e-5)

    # Tangent (1, 0, 0) maps via J to (0, 1, 0), preserving w = -1.
    np.testing.assert_allclose(out.corner["tangent"][0, :3], [0.0, 1.0, 0.0], atol=1e-5)
    assert out.corner["tangent"][0, 3] == pytest.approx(-1.0, abs=1e-5)

    # Shading and outline normals transform via J^{-T}.
    expected_n = np.linalg.inv(linear).T @ np.array([1.0, 1.0, 0.0])
    expected_n = (expected_n / np.linalg.norm(expected_n)).astype(np.float32)
    np.testing.assert_allclose(out.corner["shading_normal"][0], expected_n, atol=1e-5)
    np.testing.assert_allclose(out.point["outline_normal"][0], expected_n, atol=1e-5)

    # carry_morphs=False and update_rest=False leave morphs and rest untouched.
    out_raw, _ = deform.rbf_warp(mesh, src_pts, dst_pts, carry_morphs=False, update_rest=False)
    np.testing.assert_array_equal(out_raw.point["morph/shift"], mesh.point["morph/shift"])
    np.testing.assert_array_equal(out_raw.point["rest"], mesh.point["rest"])


def test_rbf_warp_reflection_flips_tangent_w_handedness() -> None:
    src_pts = _cube_landmarks()
    refl = np.diag([-1.0, 1.0, 1.0])
    dst_pts = src_pts @ refl.T
    t_in = np.array([0.6, 0.8, 0.0], dtype=np.float64)
    n_in = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    b_in = np.cross(n_in, t_in) * 1.0

    mesh = kata.Geometry.polygons(
        [[0.1, 0.1, 0.1], [0.5, 0.1, 0.1], [0.1, 0.5, 0.1]],
        [[0, 1, 2]],
    ).replace(
        corner={
            "normal": np.array([[0.0, 0.0, 1.0]] * 3, np.float32),
            "tangent": np.array([[0.6, 0.8, 0.0, 1.0]] * 3, np.float32),
        }
    )
    out, _ = deform.rbf_warp(mesh, src_pts, dst_pts)
    n_out = out.corner["normal"][0].astype(np.float64)
    t_out = out.corner["tangent"][0, :3].astype(np.float64)
    w_out = float(out.corner["tangent"][0, 3])
    assert w_out == pytest.approx(-1.0, abs=1e-5)
    b_out = np.cross(n_out, t_out) * w_out
    b_expected = refl @ b_in
    b_expected /= np.linalg.norm(b_expected)
    np.testing.assert_allclose(b_out, b_expected, atol=1e-5)


def test_rbf_warp_skeleton_and_smoothing() -> None:
    src_pts = _cube_landmarks()
    dst_pts = src_pts.copy()
    dst_pts[:, 1] *= 1.2
    dst_pts += np.array([0.1, 0.05, -0.02])

    skel = _two_joint_skeleton()
    warped, report = deform.rbf_warp(skel, src_pts, dst_pts, kernel="biharmonic", smoothing=1e-3)
    assert isinstance(warped, kata.Skeleton)
    assert report["moved"] == 2
    assert report["kernel"] == "biharmonic"
    np.testing.assert_allclose(warped.joint["translation"][0], [0.1, 0.05, -0.02], atol=1e-4)
    np.testing.assert_allclose(warped.joint["translation"][1], [0.0, 0.6, 0.0], atol=1e-4)


def test_rbf_warp_rejects_degenerate_and_invalid_inputs() -> None:
    g = _curved_quad_grid(3, 3)
    src = _cube_landmarks()

    # Coincident source points.
    dup = src.copy()
    dup[4] = dup[0]
    with pytest.raises(ValueError, match="coincident"):
        deform.rbf_warp(g, dup, dup)

    # Fewer than 4 control points.
    with pytest.raises(ValueError, match="at least 4"):
        deform.rbf_warp(g, src[:3], src[:3])

    # Coplanar / rank-deficient control points.
    coplanar = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.5, 0]], dtype=np.float64)
    with pytest.raises(ValueError, match="rank-deficient"):
        deform.rbf_warp(g, coplanar, coplanar)

    # support_radius invalid on non-wendland kernel.
    with pytest.raises(ValueError, match="support_radius"):
        deform.rbf_warp(g, src, src, kernel="thin_plate", support_radius=1.0)

    # Unknown kernel.
    with pytest.raises(ValueError, match=r"'kernel'.*one of .*got 'gaussian'"):
        deform.rbf_warp(g, src, src, kernel="gaussian")
