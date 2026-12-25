"""Cross-algorithm attribute conservation property tests across geometry, topology, deform, rig, shading, and IO."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import deform, mesh, rig, shading, shape, skin, texture, topology, volume
from kata.core.value import Geometry, Skeleton, Value

if TYPE_CHECKING:
    from pathlib import Path

REQUIRED_POINT_ATTRS = frozenset({"morph/smile", "skin_joint", "skin_weight", "outline_normal"})
REQUIRED_CORNER_ATTRS = frozenset({"normal", "shading_normal", "uv", "uv1", "color", "tangent"})
_UNIT_TOL = 1e-4


def _unit_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.asarray(arr / norms, dtype=np.float32)


def _rich_skeleton() -> Skeleton:
    skel = rig.append_chains(
        chains=[
            [("root", [0.0, 0.0, 0.0]), ("upper.L", [0.2, 0.5, 0.0])],
            [("upper.R", [-0.2, 0.5, 0.0])],
        ]
    )
    assert isinstance(skel, Skeleton)
    return skel


def _rich_quad_mesh(*, x_shift: float = 0.0, id_offset: int = 100) -> Geometry:
    """All-quad 2x2 curved patch with every canonical point, corner, face, and whole attribute."""
    coords = []
    for row in range(3):
        for col in range(3):
            x = x_shift + 0.1 + 0.1 * col
            y = 0.1 * row
            z = 0.02 * (1.0 - abs(col - 1)) * (1.0 - abs(row - 1))
            coords.append([x, y, z])
    positions = np.array(coords, dtype=np.float32)
    quads = np.array(
        [
            [0, 1, 4, 3],
            [1, 2, 5, 4],
            [3, 4, 7, 6],
            [4, 5, 8, 7],
        ],
        dtype=np.uint32,
    )
    corners = quads.reshape(-1)
    n_pts = len(positions)
    n_corners = len(corners)

    point_ids = np.arange(id_offset, id_offset + n_pts, dtype=np.uint64)
    face_ids = np.arange(id_offset + 500, id_offset + 504, dtype=np.uint64)

    morph_smile = np.column_stack(
        [
            np.linspace(0.0, 0.02, n_pts),
            np.linspace(0.01, 0.03, n_pts),
            np.full(n_pts, 0.015),
        ]
    ).astype(np.float32)

    # Include explicit zero-weight slots alongside active multi-joint weights.
    skin_joint = np.array(
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [0, 1],
            [1, 2],
            [2, 0],
            [1, 0],
            [0, 2],
            [2, 0],
        ],
        dtype=np.uint16,
    )
    skin_weight = np.array(
        [
            [1.0, 0.0],
            [0.6, 0.4],
            [1.0, 0.0],
            [0.5, 0.5],
            [0.7, 0.3],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.4, 0.6],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )

    outline_normal = _unit_rows(
        np.column_stack(
            [
                np.linspace(-0.2, 0.2, n_pts),
                np.full(n_pts, 0.25),
                np.full(n_pts, 1.0),
            ]
        )
    )

    corner_normal = _unit_rows(np.tile([[0.0, 0.0, 1.0]], (n_corners, 1)))
    shading_normal = _unit_rows(
        np.column_stack(
            [
                np.linspace(-0.15, 0.15, n_corners),
                np.full(n_corners, 0.3),
                np.full(n_corners, 1.0),
            ]
        )
    )

    grid_uv = np.array([[col / 2.0, row / 2.0] for row in range(3) for col in range(3)], dtype=np.float32)
    uv = grid_uv[corners]
    uv1 = np.column_stack([0.1 + 0.8 * uv[:, 0], 0.2 + 0.6 * uv[:, 1]]).astype(np.float32)
    color = np.column_stack(
        [
            np.linspace(0.1, 0.9, n_corners),
            np.linspace(0.8, 0.2, n_corners),
            np.full(n_corners, 0.5),
            np.full(n_corners, 1.0),
        ]
    ).astype(np.float32)

    tangent_xyz = _unit_rows(np.tile([[1.0, 0.2, 0.0]], (n_corners, 1)))
    tangent_w = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n_corners)], dtype=np.float32)[:, None]
    tangent = np.concatenate([tangent_xyz, tangent_w], axis=1).astype(np.float32)

    return Geometry.polygons(positions, corners, 4, point_ids=point_ids, face_ids=face_ids).replace(
        point={
            "rest": positions.copy(),
            "morph/smile": morph_smile,
            "skin_joint": skin_joint,
            "skin_weight": skin_weight,
            "outline_normal": outline_normal,
        },
        corner={
            "normal": corner_normal,
            "shading_normal": shading_normal,
            "uv": uv,
            "uv1": uv1,
            "color": color,
            "tangent": tangent,
        },
        face={
            "region/front": np.array([True, True, False, False], dtype=bool),
            "region/back": np.array([False, False, True, True], dtype=bool),
            "material": np.array([0, 0, 1, 1], dtype=np.uint16),
        },
        whole={
            "joints": ("root", "upper.L", "upper.R"),
            "materials": ("material/skin", "material/trim"),
            "landmarks": {"pin.L": {"face": int(face_ids[0]), "triangle": 0, "barycentric": [0.5, 0.25, 0.25]}},
            "smooth_grazing": True,
        },
    )


def _assert_canonical_invariants(
    geom: Geometry,
    *,
    label: str,
    required_point: frozenset[str] = REQUIRED_POINT_ATTRS,
    required_corner: frozenset[str] = REQUIRED_CORNER_ATTRS,
) -> None:
    missing_point = required_point - set(geom.point)
    assert not missing_point, f"{label}: dropped point attribute(s): {sorted(missing_point)}"
    missing_corner = required_corner - set(geom.corner)
    assert not missing_corner, f"{label}: dropped corner attribute(s): {sorted(missing_corner)}"

    for name in required_point:
        assert np.isfinite(geom.point[name]).all(), f"{label}: non-finite point[{name!r}]"
    for name in required_corner:
        assert np.isfinite(geom.corner[name]).all(), f"{label}: non-finite corner[{name!r}]"

    # Tangents: finite unit xyz and valid +/-1 w.
    if "tangent" in geom.corner:
        tangent = np.asarray(geom.corner["tangent"], dtype=np.float64)
        assert tangent.ndim == 2, f"{label}: tangent ndim {tangent.ndim}"
        assert tangent.shape[1] == 4, f"{label}: tangent shape {tangent.shape}"
        t_norms = np.linalg.norm(tangent[:, :3], axis=1)
        np.testing.assert_allclose(t_norms, 1.0, atol=_UNIT_TOL, err_msg=f"{label}: tangent.xyz not unit")
        assert set(np.unique(np.round(tangent[:, 3], 6)).tolist()) <= {-1.0, 1.0}, (
            f"{label}: invalid tangent.w values {np.unique(tangent[:, 3])}"
        )

    # Normals: finite unit vectors.
    for elem, col in (("corner", "normal"), ("corner", "shading_normal"), ("point", "outline_normal")):
        table = geom.corner if elem == "corner" else geom.point
        if col in table:
            vecs = np.asarray(table[col], dtype=np.float64)
            norms = np.linalg.norm(vecs, axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=_UNIT_TOL, err_msg=f"{label}: {elem}[{col!r}] not unit")

    # Skin invariant: every zero skin_weight slot must carry skin_joint == 0.
    if "skin_joint" in geom.point and "skin_weight" in geom.point:
        joints = np.asarray(geom.point["skin_joint"])
        weights = np.asarray(geom.point["skin_weight"])
        zero_mask = weights == 0.0
        assert np.all(joints[zero_mask] == 0), (
            f"{label}: non-zero skin_joint at zero-weight entries: {joints[zero_mask].tolist()}"
        )


def _rot_y_90() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _mirror_x_mat() -> np.ndarray:
    return np.diag([-1.0, 1.0, 1.0, 1.0])


def _enclosing_tet_cage(target: Geometry) -> tuple[Geometry, kata.Data]:
    lo = target.point["position"].min(axis=0) - 0.1
    hi = target.point["position"].max(axis=0) + 0.1
    verts = np.array(
        [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [lo[0], hi[1], hi[2]],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 3, 1],
            [1, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 4],
            [1, 5, 4],
            [2, 3, 6],
            [3, 7, 6],
            [0, 4, 3],
            [3, 4, 7],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.uint32,
    )
    tets = [[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]]
    cage = Geometry.polygons(verts, tris, 3, point_ids=np.arange(1000, 1008, dtype=np.uint64))
    vol, _ = volume.tet_volume(cage, cells=tets)
    return cage, vol


def test_shape_transform_rotation_and_mirror_conserve_and_orient_attributes() -> None:
    base = _rich_quad_mesh()
    rot = _rot_y_90()
    rotated = shape.transform(base, matrix=rot)
    _assert_canonical_invariants(rotated, label="shape.transform(rot)")

    lin = rot[:3, :3]
    np.testing.assert_allclose(rotated.corner["normal"], base.corner["normal"] @ lin.T, atol=1e-5)
    np.testing.assert_allclose(rotated.corner["shading_normal"], base.corner["shading_normal"] @ lin.T, atol=1e-5)
    np.testing.assert_allclose(rotated.point["outline_normal"], base.point["outline_normal"] @ lin.T, atol=1e-5)
    np.testing.assert_allclose(rotated.corner["tangent"][:, :3], base.corner["tangent"][:, :3] @ lin.T, atol=1e-5)
    np.testing.assert_array_equal(rotated.corner["tangent"][:, 3], base.corner["tangent"][:, 3])
    np.testing.assert_allclose(rotated.point["morph/smile"], base.point["morph/smile"] @ lin.T, atol=1e-5)

    reflected = shape.transform(base, matrix=_mirror_x_mat())
    _assert_canonical_invariants(reflected, label="shape.transform(mirror)")
    # Negative determinant flips winding (corners 1 and 3 swap in each quad) and flips tangent handedness w.
    assert np.all(reflected.corner["shading_normal"][0, 0] == pytest.approx(-base.corner["shading_normal"][0, 0]))
    assert np.all(reflected.point["outline_normal"][:, 0] == pytest.approx(-base.point["outline_normal"][:, 0]))
    assert np.all(reflected.corner["tangent"][0, 3] == -base.corner["tangent"][0, 3])
    np.testing.assert_allclose(
        reflected.corner["tangent"][0, :3], base.corner["tangent"][0, :3] * [-1, 1, 1], atol=1e-5
    )


def test_mesh_mirror_combine_and_extract_faces_conserve_attributes() -> None:
    base = _rich_quad_mesh()

    # mesh.mirror reflects shading_normal, outline_normal, normal, and transforms tangent per uv_mode.
    mirrored = mesh.mirror(base, axis="x")[0]
    _assert_canonical_invariants(mirrored, label="mesh.mirror")
    assert mirrored.corner["shading_normal"][0, 0] == pytest.approx(-base.corner["shading_normal"][0, 0])
    assert mirrored.corner["shading_normal"][0, 1] == pytest.approx(base.corner["shading_normal"][0, 1])
    assert mirrored.corner["shading_normal"][0, 2] == pytest.approx(base.corner["shading_normal"][0, 2])
    assert mirrored.point["outline_normal"][0, 0] == pytest.approx(-base.point["outline_normal"][0, 0])
    # Under default uv_mode="flip" (u' = 1 - u), T' = -M T and handedness w' = +w.
    assert mirrored.corner["tangent"][0, 3] == base.corner["tangent"][0, 3]
    np.testing.assert_allclose(
        mirrored.corner["tangent"][0, :3], base.corner["tangent"][0, :3] * [1, -1, -1], atol=1e-5
    )
    assert mirrored.whole["joints"] == ("root", "upper.R", "upper.L")

    # Under uv_mode="keep" (u' = u), T' = +M T and handedness w' = -w.
    mirrored_keep = mesh.mirror(base, axis="x", uv_mode="keep")[0]
    assert mirrored_keep.corner["tangent"][0, 3] == -base.corner["tangent"][0, 3]
    np.testing.assert_allclose(
        mirrored_keep.corner["tangent"][0, :3], base.corner["tangent"][0, :3] * [-1, 1, 1], atol=1e-5
    )

    # mesh.combine preserves all canonical attributes across parts and scrubs zero-weight joints.
    other = _rich_quad_mesh(x_shift=0.5, id_offset=200)
    dirty_joints = other.point["skin_joint"].copy()
    dirty_joints[0, 1] = 2  # zero-weight slot with non-zero stale joint index
    other = other.replace(point={"skin_joint": dirty_joints})
    combined, _ = mesh.combine(left=base, right=other, weld_tolerance_m=None)
    _assert_canonical_invariants(combined, label="mesh.combine")

    # mesh.extract_faces preserves all canonical attributes on the extracted subset.
    extracted, _ = mesh.extract_faces(base, region="front")
    _assert_canonical_invariants(extracted, label="mesh.extract_faces")
    assert extracted.whole["smooth_grazing"] is True


def test_topology_crease_and_shape_fair_conserve_attributes() -> None:
    base = _rich_quad_mesh()
    # Include a dirty zero-weight skin_joint slot to prove transfer.apply scrubs it to 0.
    dirty_j = base.point["skin_joint"].copy()
    dirty_j[0, 1] = 2
    dirty_base = base.replace(point={"skin_joint": dirty_j})

    creased, report = topology.crease(dirty_base, sharpness=2.0, edges=[(100, 101)], vertices=[104])
    assert report["dropped_attributes"] == []
    _assert_canonical_invariants(creased, label="topology.crease")
    assert creased.whole["smooth_grazing"] is True

    inset_one, inset_rep = topology.inset(dirty_base, faces=[600], thickness_m=0.02, depth_m=0.005)
    assert inset_rep["dropped_attributes"] == []
    _assert_canonical_invariants(inset_one, label="topology.inset(single)")
    assert "rest" in inset_one.point
    assert "pin.L" in inset_one.whole["landmarks"]
    assert inset_one.whole["smooth_grazing"] is True

    inset_extrude, extrude_rep = topology.inset(dirty_base, faces=[600, 601], thickness_m=0.0, depth_m=0.01)
    assert extrude_rep["dropped_attributes"] == []
    _assert_canonical_invariants(inset_extrude, label="topology.inset(extrude)")

    bevel_s1, bev1_rep = topology.bevel(dirty_base, vertices=[101, 104, 107], width_m=0.02, segments=1)
    assert bev1_rep["dropped_attributes"] == []
    _assert_canonical_invariants(bevel_s1, label="topology.bevel(segments=1)")
    assert "rest" in bevel_s1.point
    assert "pin.L" in bevel_s1.whole["landmarks"]

    bevel_s2, bev2_rep = topology.bevel(dirty_base, vertices=[101, 104, 107], width_m=0.02, segments=2)
    assert bev2_rep["dropped_attributes"] == []
    _assert_canonical_invariants(bevel_s2, label="topology.bevel(segments=2)")
    assert "rest" in bevel_s2.point
    assert "pin.L" in bevel_s2.whole["landmarks"]

    # Subdivide via inset once so an interior-to-interior edge exists for testing segments=2 kite termination.
    inset_patch, _ = topology.inset(dirty_base, faces=[600, 601, 602, 603], thickness_m=0.02)
    center_idx = int(np.flatnonzero(inset_patch.point["id"] == 104)[0])
    adj_mask = np.any(inset_patch.edge["point"] == center_idx, axis=1)
    adj_pts = [
        int(inset_patch.point["id"][b if a == center_idx else a]) for a, b in inset_patch.edge["point"][adj_mask]
    ]
    bevel_kite, kite_rep = topology.bevel(
        inset_patch,
        vertices=[104, adj_pts[0]],
        width_m=0.01,
        segments=2,
    )
    assert kite_rep["dropped_attributes"] == []
    _assert_canonical_invariants(bevel_kite, label="topology.bevel(interior_kite)")

    faired_cot, _ = shape.fair(base, radius_m=0.05, ids=[104], preserve_volume=0.0)
    _assert_canonical_invariants(faired_cot, label="shape.fair(cotangent)")

    faired_uni, _ = shape.fair(base, mode="uniform", relax=0.5, ids=[104], preserve_volume=0.0)
    _assert_canonical_invariants(faired_uni, label="shape.fair(uniform)")


def test_deform_operators_conserve_and_rotate_attributes() -> None:
    base = _rich_quad_mesh()

    # deform.surface_conform onto a tilted plane rotates normal, shading_normal, outline_normal, and tangent.xyz.
    tilted_plane = Geometry.polygons(
        [[-1.0, -1.0, -0.3], [2.0, -1.0, 0.3], [2.0, 2.0, 0.3], [-1.0, 2.0, -0.3]],
        [[0, 1, 2, 3]],
        4,
    )
    conformed, _ = deform.surface_conform(base, tilted_plane, offset_m=0.01)
    _assert_canonical_invariants(conformed, label="deform.surface_conform")
    assert not np.allclose(conformed.corner["shading_normal"], base.corner["shading_normal"])
    assert not np.allclose(conformed.point["outline_normal"], base.point["outline_normal"])
    assert not np.allclose(conformed.corner["tangent"][:, :3], base.corner["tangent"][:, :3])
    np.testing.assert_array_equal(conformed.corner["tangent"][:, 3], base.corner["tangent"][:, 3])

    # deform.cage_deform with a rotated tet cage rotates normal, shading_normal, outline_normal, and tangent.xyz.
    cage, vol = _enclosing_tet_cage(base)
    binding, _ = deform.cage_bind(base, cage, volume=vol)
    rot_cage = shape.transform(cage, matrix=_rot_y_90())
    caged, _ = deform.cage_deform(base, binding, rot_cage)
    _assert_canonical_invariants(caged, label="deform.cage_deform")
    assert not np.allclose(caged.corner["shading_normal"], base.corner["shading_normal"])
    assert not np.allclose(caged.point["outline_normal"], base.point["outline_normal"])
    assert not np.allclose(caged.corner["tangent"][:, :3], base.corner["tangent"][:, :3])
    np.testing.assert_array_equal(caged.corner["tangent"][:, 3], base.corner["tangent"][:, 3])

    # deform.resolve_clearance against a slightly tilted obstacle preserves all attributes & keeps vectors unit.
    obstacle = Geometry.polygons(
        [[-1.0, -1.0, 0.04], [2.0, -1.0, 0.08], [2.0, 2.0, 0.08], [-1.0, 2.0, 0.04]],
        [[0, 1, 2, 3]],
        4,
    )
    cleared, _ = deform.resolve_clearance(base, obstacle, clearance_m=0.005, falloff_m=0.05)
    _assert_canonical_invariants(cleared, label="deform.resolve_clearance")

    # deform.envelope_relief over an underlying ridge obstacle preserves and transports all canonical attributes.
    ridge = Geometry.polygons(
        [
            [0.14, 0.05, -0.02],
            [0.26, 0.05, -0.02],
            [0.26, 0.15, -0.02],
            [0.14, 0.15, -0.02],
            [0.14, 0.05, 0.005],
            [0.26, 0.05, 0.005],
            [0.26, 0.15, 0.005],
            [0.14, 0.15, 0.005],
        ],
        [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [0, 4, 7, 3], [1, 2, 6, 5]],
        4,
    )
    relieved, _ = deform.envelope_relief(
        base,
        ridge,
        thickness_m=0.015,
        reach_m=0.05,
        smooth_radius_m=0.03,
        preserve_silhouette=0.0,
        max_outward_m=0.01,
    )
    _assert_canonical_invariants(relieved, label="deform.envelope_relief")
    assert not np.allclose(relieved.corner["shading_normal"], base.corner["shading_normal"])
    np.testing.assert_array_equal(relieved.corner["tangent"][:, 3], base.corner["tangent"][:, 3])

    # deform.surface_relax onto a tilted surface rotates normal, shading_normal, outline_normal, and tangent.xyz.
    for mode in ("laplacian", "equalize", "isotropic"):
        relaxed, _ = deform.surface_relax(base, tilted_plane, iterations=8, step=0.4, mode=mode, boundary="free")
        _assert_canonical_invariants(relaxed, label=f"deform.surface_relax[{mode}]")
        assert not np.allclose(relaxed.corner["shading_normal"], base.corner["shading_normal"])
        assert not np.allclose(relaxed.point["outline_normal"], base.point["outline_normal"])
        assert not np.allclose(relaxed.corner["tangent"][:, :3], base.corner["tangent"][:, :3])
        np.testing.assert_array_equal(relaxed.corner["tangent"][:, 3], base.corner["tangent"][:, 3])


def test_rig_and_shading_operators_conserve_and_rotate_attributes() -> None:
    base = _rich_quad_mesh()
    skel = _rich_skeleton()
    posed_skel = rig.pose_skeleton(
        skel,
        turns={
            "root": {"axis": [0.0, 1.0, 0.0], "degrees": 45.0},
            "upper.L": {"axis": [0.0, 0.0, 1.0], "degrees": 20.0},
        },
    )

    rigid_out = rig.pose_rigid(base, posed_skel, joint="root")
    _assert_canonical_invariants(rigid_out, label="rig.pose_rigid")
    assert not np.allclose(rigid_out.corner["shading_normal"], base.corner["shading_normal"])
    assert not np.allclose(rigid_out.point["outline_normal"], base.point["outline_normal"])
    assert not np.allclose(rigid_out.corner["tangent"][:, :3], base.corner["tangent"][:, :3])
    np.testing.assert_array_equal(rigid_out.corner["tangent"][:, 3], base.corner["tangent"][:, 3])

    for bake in (False, True):
        skinned = skin.pose_skin(base, posed_skel, morphs={"smile": 0.5}, bake=bake)
        _assert_canonical_invariants(skinned, label=f"skin.pose_skin(bake={bake})")
        assert not np.allclose(skinned.corner["shading_normal"], base.corner["shading_normal"])
        assert not np.allclose(skinned.point["outline_normal"], base.point["outline_normal"])
        assert not np.allclose(skinned.corner["tangent"][:, :3], base.corner["tangent"][:, :3])
        np.testing.assert_array_equal(skinned.corner["tangent"][:, 3], base.corner["tangent"][:, 3])

    proxied, _ = shading.transfer_proxy_normals(base, blend=0.8, smooth_iters=3, write_outline=True)
    _assert_canonical_invariants(proxied, label="shading.transfer_proxy_normals")
    np.testing.assert_array_equal(proxied.corner["tangent"], base.corner["tangent"])
    np.testing.assert_array_equal(proxied.corner["uv1"], base.corner["uv1"])
    np.testing.assert_array_equal(proxied.corner["color"], base.corner["color"])

    unwrapped, unwrap_rep = texture.uv_unwrap(base, method="slim", rotation="cardinal")
    assert unwrap_rep["flipped_triangles"] == 0
    _assert_canonical_invariants(
        unwrapped,
        label="texture.uv_unwrap",
        required_corner=REQUIRED_CORNER_ATTRS - {"tangent"},
    )
    assert "tangent" not in unwrapped.corner
    np.testing.assert_array_equal(unwrapped.point["position"], base.point["position"])
    np.testing.assert_array_equal(unwrapped.point["id"], base.point["id"])
    np.testing.assert_array_equal(unwrapped.face["id"], base.face["id"])
    np.testing.assert_array_equal(unwrapped.face["size"], base.face["size"])
    np.testing.assert_array_equal(unwrapped.point["morph/smile"], base.point["morph/smile"])
    np.testing.assert_array_equal(unwrapped.point["skin_joint"], base.point["skin_joint"])
    np.testing.assert_array_equal(unwrapped.point["skin_weight"], base.point["skin_weight"])
    np.testing.assert_array_equal(unwrapped.point["outline_normal"], base.point["outline_normal"])
    np.testing.assert_array_equal(unwrapped.corner["normal"], base.corner["normal"])
    np.testing.assert_array_equal(unwrapped.corner["shading_normal"], base.corner["shading_normal"])
    np.testing.assert_array_equal(unwrapped.corner["uv1"], base.corner["uv1"])
    np.testing.assert_array_equal(unwrapped.corner["color"], base.corner["color"])


def test_glb_and_usd_roundtrip_conserve_canonical_attributes(tmp_path: Path) -> None:
    base = _rich_quad_mesh()
    skel = _rich_skeleton()
    mat_skin = shading.material_set(open_pbr={"base_color": [0.9, 0.8, 0.7]})
    mat_trim = shading.material_set(open_pbr={"base_color": [0.2, 0.3, 0.4]})

    # Include a dirty zero-weight skin_joint slot to verify both USD and GLB scrub zero-weight joints to 0.
    dirty_j = base.point["skin_joint"].copy()
    dirty_j[0, 1] = 2
    # Use a single material so GLB does not split into sub-primitives during round-trip inspection.
    single_mat_mesh = base.replace(
        point={"skin_joint": dirty_j},
        face={"material": np.zeros(len(base.face["size"]), dtype=np.uint16)},
        whole={"materials": ("material/skin",)},
    )
    values: dict[str, Value] = {
        "skeleton": skel,
        "part/body": single_mat_mesh,
        "material/skin": mat_skin,
        "material/trim": mat_trim,
    }

    # USD round-trip preserves all canonical attributes including shading_normal, outline_normal, uv1, color, tangent.
    usd_path = tmp_path / "roundtrip.usda"
    kata.export_usd(values, path=usd_path)
    usd_read, _ = kata.io.external.read(usd_path)
    usd_geom = usd_read["part/body"]
    assert isinstance(usd_geom, Geometry)
    _assert_canonical_invariants(usd_geom, label="usd round-trip")

    # GLB round-trip preserves standard glTF vertex attributes (uv, uv1, color, tangent, normal, morphs, skin).
    glb_path = tmp_path / "roundtrip.glb"
    glb_bytes, _ = kata.export_glb(values)
    glb_path.write_bytes(glb_bytes)
    glb_read, _ = kata.io.external.read(glb_path)
    glb_geom = glb_read["part/body"]
    assert isinstance(glb_geom, Geometry)
    _assert_canonical_invariants(
        glb_geom,
        label="glb round-trip",
        required_point=frozenset({"morph/smile", "skin_joint", "skin_weight"}),
        required_corner=frozenset({"normal", "uv", "uv1", "color", "tangent"}),
    )
