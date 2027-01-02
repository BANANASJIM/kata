"""Tests for exact-boundary interior patch replacement in `topology.patch_replace`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, source, surface
from kata.algorithms import topology as topo
from kata.core import selection
from kata.kernels.mesh import patch_stitch as patch_stitch_kernel

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def _assert_bit_equal(actual: np.ndarray, expected: np.ndarray, *, label: str) -> None:
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    assert actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}"
    if np.issubdtype(actual.dtype, np.floating):
        bits = np.dtype(f"u{actual.dtype.itemsize}")
        np.testing.assert_array_equal(
            np.ascontiguousarray(actual).view(bits),
            np.ascontiguousarray(expected).view(bits),
            err_msg=f"{label}: float bits differ",
        )
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=f"{label}: values differ")


def _edge_map(geom: kata.Geometry) -> dict[frozenset[int], dict[str, Any]]:
    ids = geom.point["id"]
    pairs = ids[geom.edge["point"]].tolist()
    return {
        frozenset(pair): {k: geom.edge[k][idx] for k in geom.edge if k != "point"} for idx, pair in enumerate(pairs)
    }


def _rich_6x6_grid() -> kata.Geometry:
    """6x6 quad grid (7x7 points, 36 quads) with every canonical point, corner, face, edge and whole attribute."""
    n = 7
    pts = np.array([[float(x), float(y), 0.0] for y in range(n) for x in range(n)], dtype=np.float32)
    quads = np.array(
        [[y * n + x, y * n + x + 1, (y + 1) * n + x + 1, (y + 1) * n + x] for y in range(n - 1) for x in range(n - 1)],
        dtype=np.uint32,
    )
    point_ids = np.arange(100, 100 + len(pts), dtype=np.uint64)
    face_ids = np.arange(700, 700 + len(quads), dtype=np.uint64)
    g = kata.Geometry.polygons(pts, quads, 4, point_ids=point_ids, face_ids=face_ids)

    n_pts = len(pts)
    corners = g.corner["point"]
    n_corners = len(corners)
    uv = (pts[corners, :2] / 6.0).astype(np.float32)
    uv1 = np.column_stack([0.1 + 0.8 * uv[:, 0], 0.2 + 0.6 * uv[:, 1]]).astype(np.float32)

    morph_wave = np.column_stack([0.05 * pts[:, 0], -0.03 * pts[:, 1], 0.02 * pts[:, 0] + 0.01 * pts[:, 1]]).astype(
        np.float32
    )
    rest = (pts + np.array([0.0, 0.0, 0.05], dtype=np.float32)).astype(np.float32)
    w_right = np.clip(pts[:, 0] / 6.0, 0.0, 1.0).astype(np.float32)
    skin_joint = np.tile(np.array([[0, 1]], dtype=np.uint16), (n_pts, 1))
    skin_weight = np.column_stack([1.0 - w_right, w_right]).astype(np.float32)
    outline_normal = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n_pts, 1))
    corner_sharpness = np.zeros(n_pts, dtype=np.float32)
    corner_sharpness[[0, 6, 42, 48, 16, 32]] = 2.0

    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n_corners, 1))
    shading_normals = np.tile(np.array([[0.0, 0.1, 0.9949874]], dtype=np.float32), (n_corners, 1))
    tangent = np.tile(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n_corners, 1))
    c_color = np.column_stack([uv[:, 0], uv[:, 1], np.full(n_corners, 0.5), np.ones(n_corners)]).astype(np.float32)

    center_mask = np.zeros(len(quads), dtype=bool)
    for gy in (2, 3):
        for gx in (2, 3):
            center_mask[gy * 6 + gx] = True
    material = np.where(center_mask, 1, 0).astype(np.uint16)

    g = g.replace(
        point={
            "rest": rest,
            "morph/wave": morph_wave,
            "skin_joint": skin_joint,
            "skin_weight": skin_weight,
            "outline_normal": outline_normal,
            "corner_sharpness": corner_sharpness,
        },
        corner={
            "uv": uv,
            "uv1": uv1,
            "normal": normals,
            "shading_normal": shading_normals,
            "tangent": tangent,
            "color": c_color,
        },
        face={
            "region/center": center_mask,
            "region/outer": ~center_mask,
            "region/sheet": np.ones(len(quads), dtype=bool),
            "material": material,
        },
        whole={
            "joints": ("root", "tip"),
            "materials": ("material/base", "material/inlay"),
            "deliver": True,
            "smooth_grazing": True,
            "landmarks": {
                "outside_pin": {"face": 700, "triangle": 0, "barycentric": [0.5, 0.25, 0.25]},
                "center_pin": {"face": 714, "triangle": 0, "barycentric": [0.25, 0.5, 0.25]},
            },
        },
    )
    outer_top = [100 + 6 * 7 + x for x in range(7)]
    opening_rim = [116, 117, 118, 125, 132, 131, 130, 123]
    outside_rib = [101 + y * 7 for y in range(7)]
    g, _ = mesh.tag_region(g, "outer_top", line=outer_top)
    g, _ = mesh.tag_region(g, "opening_rim", line=opening_rim, closed=True)
    g, _ = mesh.tag_region(g, "outside_rib", line=outside_rib)
    g, _ = topo.crease(g, edges="outside_rib", sharpness=2.5)
    g, _ = topo.crease(g, edges=[(116, 117), (117, 118)], sharpness=1.5)
    seam = np.asarray(g.edge["region/outer_top"], dtype=bool).copy()
    result = g.replace(edge={"seam": seam})
    assert isinstance(result, kata.Geometry)
    return result


def _concentric_8_patch(
    *,
    rings: int = 1,
    z_peak: float = 0.0,
    origin: tuple[float, float] = (2.0, 2.0),
    size: float = 2.0,
    flip: bool = False,
) -> kata.Geometry:
    """All-quad patch with an 8-vertex square perimeter matching `[x0, x0+size] x [y0, y0+size]`."""
    cx, cy = origin[0] + 0.5 * size, origin[1] + 0.5 * size
    half = 0.5 * size
    offsets = [
        (-1.0, -1.0),
        (0.0, -1.0),
        (1.0, -1.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 0.0),
    ]
    pts: list[list[float]] = [[cx + dx * half, cy + dy * half, 0.0] for dx, dy in offsets]
    quads: list[list[int]] = []
    ring_indices: list[list[int]] = [list(range(8))]
    for r in range(1, rings + 1):
        scale = 1.0 - r / (rings + 1.5)
        z_val = z_peak * (r / (rings + 1))
        base = len(pts)
        for dx, dy in offsets:
            pts.append([cx + dx * half * scale, cy + dy * half * scale, z_val])
        cur = list(range(base, base + 8))
        prev = ring_indices[-1]
        for k in range(8):
            kn = (k + 1) % 8
            quads.append([prev[k], prev[kn], cur[kn], cur[k]])
        ring_indices.append(cur)
    inner = ring_indices[-1]
    mid = len(pts)
    pts.append([cx, cy, z_peak])
    quads.extend(
        [
            [inner[0], inner[1], mid, inner[7]],
            [inner[1], inner[2], inner[3], mid],
            [mid, inner[3], inner[4], inner[5]],
            [inner[7], mid, inner[5], inner[6]],
        ]
    )
    if flip:
        quads = [q[::-1] for q in quads]
    return kata.Geometry.polygons(pts, quads, 4)


def _assert_outside_bit_identical(before: kata.Geometry, after: kata.Geometry, removed_pt_id: int) -> None:
    keep_pt_mask = before.point["id"] != removed_pt_id
    n_kept_pts = int(keep_pt_mask.sum())
    for col, orig in before.point.items():
        _assert_bit_equal(after.point[col][:n_kept_pts], orig[keep_pt_mask], label=f"point.{col}")

    keep_face_mask = ~before.face["region/center"]
    n_kept_faces = int(keep_face_mask.sum())
    for col, orig in before.face.items():
        _assert_bit_equal(after.face[col][:n_kept_faces], orig[keep_face_mask], label=f"face.{col}")

    n_kept_corners = n_kept_faces * 4
    keep_corner_mask = np.repeat(keep_face_mask, 4)
    _assert_bit_equal(
        after.point["id"][after.corner["point"][:n_kept_corners]],
        before.point["id"][before.corner["point"][keep_corner_mask]],
        label="corner.point_ids",
    )
    for col in ("uv", "uv1", "normal", "shading_normal", "tangent", "color"):
        _assert_bit_equal(
            after.corner[col][:n_kept_corners], before.corner[col][keep_corner_mask], label=f"corner.{col}"
        )

    before_edges, after_edges = _edge_map(before), _edge_map(after)
    for key, vals in before_edges.items():
        if removed_pt_id in key:
            continue
        assert key in after_edges, f"missing surviving edge {sorted(key)}"
        for col, expected_val in vals.items():
            assert after_edges[key][col] == expected_val, f"edge {sorted(key)} {col} changed"


def test_minimal_6x6_grid_center_2x2_preserves_outside_bit_for_bit() -> None:
    grid = _rich_6x6_grid()
    patch = _concentric_8_patch(rings=1, z_peak=0.0)
    out, report = topo.patch_replace(grid, faces="center", patch=patch)

    assert (report["mode"], report["operation"], report["uv_mode"], report["dropped_attributes"]) == (
        "stitch",
        "patch_replace",
        "fit",
        [],
    )
    assert report["max_boundary_gap_m"] == pytest.approx(0.0, abs=1e-7)
    assert report["removed_vertices"] == [124]
    assert sorted(report["replaced_faces"]) == [714, 715, 720, 721]
    assert (len(report["new_vertices"]), len(report["new_faces"])) == (9, 12)
    assert report["warnings"] == []

    after = report["after"]
    assert (after["valid"], after["non_manifold_edges"], after["flipped_faces"]) == (True, [], [])
    assert (after["tri_count"], after["ngon_count"], after["polygons"]) == (0, 0, 44)
    assert after["loops"] == report["before"]["loops"]
    _assert_outside_bit_identical(grid, out, removed_pt_id=124)

    n_kept_pts, n_kept_faces, n_kept_corners = 48, 32, 32 * 4
    assert bool(out.face["region/center"][n_kept_faces:].all())
    assert bool(out.face["region/sheet"][n_kept_faces:].all())
    assert not bool(out.face["region/outer"][n_kept_faces:].any())
    assert (out.face["material"][n_kept_faces:] == 1).all()

    patch_corner_pts = out.corner["point"][n_kept_corners:]
    np.testing.assert_allclose(
        out.corner["uv"][n_kept_corners:], out.point["position"][patch_corner_pts, :2] / 6.0, atol=1e-5
    )
    for b_id in (116, 117, 118, 125, 132, 131, 130, 123):
        b_row = int(np.flatnonzero(out.point["id"] == b_id)[0])
        c_uvs = out.corner["uv"][out.corner["point"] == b_row]
        np.testing.assert_array_equal(c_uvs, np.broadcast_to(c_uvs[0], c_uvs.shape))

    int_pos = out.point["position"][n_kept_pts:]
    expected_morph = np.column_stack(
        [0.05 * int_pos[:, 0], -0.03 * int_pos[:, 1], 0.02 * int_pos[:, 0] + 0.01 * int_pos[:, 1]]
    )
    np.testing.assert_allclose(out.point["morph/wave"][n_kept_pts:], expected_morph, atol=1e-4)
    np.testing.assert_allclose(
        out.point["rest"][n_kept_pts:], int_pos + np.array([0.0, 0.0, 0.05], dtype=np.float32), atol=1e-5
    )
    np.testing.assert_allclose(out.point["skin_weight"][n_kept_pts:].sum(axis=1), 1.0, atol=1e-5)
    assert not bool(out.point["corner_sharpness"][n_kept_pts:].any())
    assert out.whole["landmarks"]["outside_pin"] == grid.whole["landmarks"]["outside_pin"]
    assert out.whole["landmarks"]["center_pin"]["face"] in set(report["new_faces"])
    assert sum(out.whole["landmarks"]["center_pin"]["barycentric"]) == pytest.approx(1.0, abs=1e-6)
    for col in ("normal", "shading_normal"):
        np.testing.assert_allclose(np.linalg.norm(out.corner[col], axis=1), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(out.corner["tangent"][:, :3], axis=1), 1.0, atol=1e-4)
    assert set(np.unique(out.corner["tangent"][:, 3]).tolist()) <= {-1.0, 1.0}


def test_complex_multi_ring_3d_patch_with_regions_lines_creases_morphs_and_uv_modes() -> None:
    grid = _rich_6x6_grid()
    patch = _concentric_8_patch(rings=3, z_peak=0.45)
    n_p_faces, n_p_pts = len(patch.face["id"]), len(patch.point["id"])
    patch, _ = mesh.tag_region(patch, "dome_outer", faces=list(range(16)))
    patch, _ = mesh.tag_region(patch, "dome_core", faces=list(range(16, n_p_faces)))
    patch, _ = mesh.tag_region(patch, "helix_ring", line=list(range(8, 16)), closed=True)
    patch, _ = mesh.tag_region(patch, "bowl_ring", line=list(range(16, 24)), closed=True)
    patch, _ = topo.crease(patch, edges="helix_ring", sharpness=2.0, vertices=[n_p_pts - 1])
    patch = patch.replace(
        point={"morph/dome_lift": np.tile(np.array([[0.0, 0.0, 0.1]], dtype=np.float32), (n_p_pts, 1))},
        edge={"seam": np.asarray(patch.edge["region/bowl_ring"], dtype=bool)},
    )

    out, report = topo.patch_replace(
        grid, faces="center", patch=patch, mode="stitch", uv="fit", point_id_start=3001, face_id_start=8001
    )
    assert report["after"]["valid"] is True
    assert report["new_vertices"] == list(range(3001, 3001 + (n_p_pts - 8)))
    assert report["new_faces"] == list(range(8001, 8001 + n_p_faces))
    assert (int(out.face["region/dome_outer"].sum()), int(out.face["region/dome_core"].sum())) == (16, n_p_faces - 16)
    assert bool(out.face["region/sheet"].all())
    assert len(selection.region_edge_chain(out, "helix_ring")[0]) == 8
    assert len(selection.region_edge_chain(out, "outside_rib")[0]) == 7
    assert int(out.edge["seam"].sum()) == 6 + 8
    tip_row = int(np.flatnonzero(out.point["id"] == 3001 + (n_p_pts - 9))[0])
    assert out.point["corner_sharpness"][tip_row] == pytest.approx(2.0)
    np.testing.assert_array_equal(out.point["morph/dome_lift"][:48], 0.0)
    np.testing.assert_allclose(
        out.point["morph/dome_lift"][48:],
        np.tile(np.array([[0.0, 0.0, 0.1]], dtype=np.float32), (n_p_pts - 8, 1)),
    )
    subd, _ = surface.subd_evaluate(out, level=1)
    assert len(subd.face["size"]) == len(out.face["size"]) * 4

    custom_uv = np.tile(np.array([[0.85, 0.85]], dtype=np.float32), (len(patch.corner["point"]), 1))
    patch_with_uv = patch.replace(corner={"uv": custom_uv, "uv1": custom_uv})
    auto_kept, rep_auto = topo.patch_replace(grid, faces="center", patch=patch_with_uv)
    assert rep_auto["uv_mode"] == "patch"
    np.testing.assert_array_equal(auto_kept.corner["uv"][32 * 4 :], custom_uv)
    forced_fit, rep_fit = topo.patch_replace(grid, faces="center", patch=patch_with_uv, uv="fit")
    assert rep_fit["uv_mode"] == "fit"
    assert float(forced_fit.corner["uv"][32 * 4 :].max()) < 0.7


def test_explicit_boundary_pairing_and_slightly_offset_patch() -> None:
    grid = _rich_6x6_grid()
    patch = _concentric_8_patch(rings=1, z_peak=0.2)
    shifted_pos = patch.point["position"].copy()
    shifted_pos[:8, 2] += 0.01
    shifted = patch.replace(point={"position": shifted_pos})
    cage_loop = [116, 117, 118, 125, 132, 131, 130, 123]
    pairs_list = list(zip(cage_loop, range(8), strict=True))

    out_list, rep_list = topo.patch_replace(grid, faces="center", patch=shifted, boundary=pairs_list)
    out_dict, _ = topo.patch_replace(grid, faces="center", patch=shifted, boundary=dict(pairs_list))
    assert rep_list["mode"] == "stitch"
    assert rep_list["max_boundary_gap_m"] == pytest.approx(0.01, abs=1e-6)
    assert rep_list["boundary_pairs"] == [[c, p] for c, p in pairs_list]
    np.testing.assert_array_equal(out_list.point["position"], out_dict.point["position"])
    np.testing.assert_array_equal(out_list.corner["point"], out_dict.corner["point"])
    b_rows = [int(np.flatnonzero(out_list.point["id"] == cid)[0]) for cid in cage_loop]
    np.testing.assert_array_equal(out_list.point["position"][b_rows, 2], 0.0)


def test_bilateral_composition_with_mesh_mirror_preserves_paired_ids() -> None:
    xs, ys = np.arange(-4, 5, dtype=np.float32), np.arange(0, 5, dtype=np.float32)
    pts = np.array([[float(x), float(y), 0.0] for y in ys for x in xs], dtype=np.float32)
    n_x = len(xs)
    quads = np.array(
        [[y * n_x + x, y * n_x + x + 1, (y + 1) * n_x + x + 1, (y + 1) * n_x + x] for y in range(4) for x in range(8)],
        dtype=np.uint32,
    )
    left_faces = [y * 8 + x for y in (1, 2) for x in (5, 6)]
    right_faces = [y * 8 + x for y in (1, 2) for x in (1, 2)]
    uv = np.column_stack([(pts[quads.ravel(), 0] + 4.0) / 8.0, pts[quads.ravel(), 1] / 4.0]).astype(np.float32)
    base = kata.Geometry.polygons(
        pts,
        quads,
        4,
        point_ids=np.arange(100, 100 + len(pts), dtype=np.uint64),
        face_ids=np.arange(500, 500 + len(quads), dtype=np.uint64),
    ).replace(corner={"uv": uv})
    base, _ = mesh.tag_region(base, "ear.L", faces=[500 + f for f in left_faces])
    base, _ = mesh.tag_region(base, "ear.R", faces=[500 + f for f in right_faces])

    patch_l = _concentric_8_patch(rings=2, z_peak=0.3, origin=(1.0, 1.0), size=2.0)
    patch_l, _ = mesh.tag_region(patch_l, "ear.L", faces=patch_l.face["id"].tolist())
    patch_l, _ = mesh.tag_region(patch_l, "ear_ridge.L", line=list(range(8, 16)), closed=True)
    patch_r, _ = mesh.mirror(patch_l)
    assert isinstance(patch_r, kata.Geometry)

    step1, rep_l = topo.patch_replace(
        base, faces="ear.L", patch=patch_l, mode="stitch", point_id_start=3001, face_id_start=8001
    )
    step2, rep_r = topo.patch_replace(
        step1, faces="ear.R", patch=patch_r, mode="stitch", point_id_start=103001, face_id_start=108001
    )
    assert rep_l["after"]["valid"] is True
    assert rep_r["after"]["valid"] is True
    assert rep_r["after"]["flipped_faces"] == []
    assert rep_r["after"]["non_manifold_edges"] == []
    assert [rid - lid for lid, rid in zip(rep_l["new_vertices"], rep_r["new_vertices"], strict=True)] == [100000] * len(
        rep_l["new_vertices"]
    )
    assert [rid - lid for lid, rid in zip(rep_l["new_faces"], rep_r["new_faces"], strict=True)] == [100000] * len(
        rep_l["new_faces"]
    )
    row_by_id = {int(pid): idx for idx, pid in enumerate(step2.point["id"].tolist())}
    for lid, rid in zip(rep_l["new_vertices"], rep_r["new_vertices"], strict=True):
        np.testing.assert_allclose(
            step2.point["position"][row_by_id[rid]],
            step2.point["position"][row_by_id[lid]] * [-1.0, 1.0, 1.0],
            atol=1e-6,
        )
    assert int(step2.face["region/ear.L"].sum()) == len(rep_l["new_faces"])
    assert int(step2.face["region/ear.R"].sum()) == len(rep_r["new_faces"])
    assert (int(step2.edge["region/ear_ridge.L"].sum()), int(step2.edge["region/ear_ridge.R"].sum())) == (8, 8)


def test_annular_multi_loop_and_zero_interior_patches() -> None:
    n = 8
    angles = np.arange(n) * (2 * np.pi / n)
    tube_pts = [[float(np.cos(a)), float(np.sin(a)), float(z)] for z in range(5) for a in angles]
    tube_faces = [
        [z * n + i, z * n + (i + 1) % n, (z + 1) * n + (i + 1) % n, (z + 1) * n + i] for z in range(4) for i in range(n)
    ]
    tube = kata.Geometry.polygons(
        tube_pts, tube_faces, 4, point_ids=np.arange(100, 100 + 5 * n), face_ids=np.arange(700, 700 + 4 * n)
    )
    band_pts = [[float(np.cos(a)), float(np.sin(a)), z] for z in (1.0, 1.5, 2.0) for a in angles]
    band_faces = [
        [r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i] for r in range(2) for i in range(n)
    ]
    _, ann_rep = topo.patch_replace(
        tube, faces=list(range(708, 716)), patch=kata.Geometry.polygons(band_pts, band_faces, 4)
    )
    assert ann_rep["mode"] == "stitch"
    assert ann_rep["after"]["valid"] is True
    assert len(ann_rep["after"]["loops"]) == 2
    assert ann_rep["after"]["polygons"] == 5 * n

    grid4 = kata.Geometry.polygons(
        [[x, y, 0.0] for y in range(4) for x in range(4)],
        [[y * 4 + x, y * 4 + x + 1, (y + 1) * 4 + x + 1, (y + 1) * 4 + x] for y in range(3) for x in range(3)],
        4,
    )
    two_tris = kata.Geometry.polygons([[1, 1, 0], [2, 1, 0], [2, 2, 0], [1, 2, 0]], [[0, 1, 2], [0, 2, 3]], 3)
    tri_out, tri_rep = topo.patch_replace(grid4, faces=[4], patch=two_tris)
    assert tri_rep["mode"] == "stitch"
    assert tri_rep["new_vertices"] == []
    assert tri_rep["after"]["valid"] is True
    assert (tri_rep["after"]["tri_count"], len(tri_out.point["id"])) == (2, 16)


def test_large_ids_quad_patch_repatch_and_recipe_roundtrip(tmp_path: Path) -> None:
    huge_ids = np.arange(100, 149, dtype=np.uint64)
    huge_ids[0] = np.uint64((1 << 64) - 2)
    grid_huge = _rich_6x6_grid().replace(point={"id": huge_ids})
    huge_out, huge_rep = topo.patch_replace(grid_huge, faces="center", patch=_concentric_8_patch(rings=1))
    assert huge_rep["after"]["valid"] is True
    assert len(np.unique(huge_out.point["id"])) == len(huge_out.point["id"])
    assert np.uint64((1 << 64) - 2) in huge_out.point["id"]

    sides = [
        [[2.0, 2.0, 0.0], [3.0, 2.0, 0.0], [4.0, 2.0, 0.0]],
        [[4.0, 2.0, 0.0], [4.0, 3.0, 0.0], [4.0, 4.0, 0.0]],
        [[4.0, 4.0, 0.0], [3.0, 4.0, 0.0], [2.0, 4.0, 0.0]],
        [[2.0, 4.0, 0.0], [2.0, 3.0, 0.0], [2.0, 2.0, 0.0]],
    ]
    qp, _ = topo.quad_patch(sides, region="center")
    qp_out, qp_rep = topo.patch_replace(_rich_6x6_grid(), faces="center", patch=qp)
    assert qp_rep["mode"] == "stitch"
    assert qp_rep["after"]["valid"] is True
    assert len(qp_out.face["id"]) == 32 + len(qp.face["id"])

    p1, p2 = _concentric_8_patch(rings=1, z_peak=0.1), _concentric_8_patch(rings=1, z_peak=0.25)
    first, _ = topo.patch_replace(_rich_6x6_grid(), faces="center", patch=p1, point_id_start=5000, face_id_start=9000)
    second, rep2 = topo.patch_replace(first, faces="center", patch=p2, point_id_start=5000, face_id_start=9000)
    assert (rep2["new_vertices"][0], rep2["new_faces"][0], rep2["after"]["valid"]) == (5000, 9000, True)
    assert len(second.point["id"]) == len(first.point["id"])

    lib = kata.Library(tmp_path)
    base_asset = lib.add("grid", _rich_6x6_grid(), kind="geometry", source="test", author="test", license="MIT")
    p1_asset = lib.add("p1", p1, kind="geometry", source="test", author="test", license="MIT")
    p2_asset = lib.add("p2", p2, kind="geometry", source="test", author="test", license="MIT")
    cage_loop = [116, 117, 118, 125, 132, 131, 130, 123]
    char = (
        kata.Character(lib)
        .apply(source.load, "head", value=base_asset)
        .apply(source.load, "patch", id="load_patch", value=p1_asset)
        .apply(
            topo.patch_replace,
            "head",
            id="stitch",
            faces="center",
            patch=kata.Live("patch"),
            boundary=[[c, i] for i, c in enumerate(cage_loop)],
            point_id_start=4000,
            face_id_start=8000,
        )
    )
    saved = tmp_path / "head.kata"
    kata.save(char, saved)
    reopened = kata.open(saved, lib)
    assert isinstance(reopened["head"], kata.Geometry)
    revised = reopened.revise("load_patch", value=p2_asset)
    assert revised.receipt.recomputed == ("load_patch", "stitch")
    assert revised.receipt.reports["stitch"]["new_vertices"] == char.receipt.reports["stitch"]["new_vertices"]


def test_patch_stitch_topology_and_winding_errors() -> None:
    grid = _rich_6x6_grid()
    good_patch = _concentric_8_patch(rings=1)

    wrong_count = kata.Geometry.polygons([[2, 2, 0], [4, 2, 0], [4, 4, 0], [2, 4, 0]], [[0, 1, 2, 3]], 4)
    with pytest.raises(ValueError, match="opening boundary loop has 8 vertices, but patch boundary loop has 4"):
        topo.patch_replace(grid, faces="center", patch=wrong_count, mode="stitch")

    annulus_pts = [
        [2, 2, 0],
        [4, 2, 0],
        [4, 4, 0],
        [2, 4, 0],
        [2.5, 2.5, 0],
        [3.5, 2.5, 0],
        [3.5, 3.5, 0],
        [2.5, 3.5, 0],
    ]
    annulus = kata.Geometry.polygons(annulus_pts, [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], 4)
    with pytest.raises(ValueError, match=r"opening has 1 boundary loop\(s\), but patch has 2"):
        topo.patch_replace(grid, faces="center", patch=annulus, mode="stitch")

    with pytest.raises(ValueError, match="disconnected"):
        topo.patch_replace(grid, faces=[707, 728], patch=good_patch, mode="stitch")
    with pytest.raises(ValueError, match="disconnected"):
        topo.patch_replace(grid, faces=[714, 721], patch=good_patch, mode="stitch")

    inverted = _concentric_8_patch(rings=1, flip=True)
    cage_loop = [116, 117, 118, 125, 132, 131, 130, 123]
    with pytest.raises(ValueError, match=r"winding is inverted.*flip_faces"):
        topo.patch_replace(grid, faces="center", patch=inverted)
    with pytest.raises(ValueError, match=r"winding is inverted.*flip_faces"):
        topo.patch_replace(grid, faces="center", patch=inverted, mode="stitch")
    with pytest.raises(ValueError, match=r"winding is inverted.*flip_faces"):
        topo.patch_replace(grid, faces="center", patch=inverted, boundary=list(zip(cage_loop, range(8), strict=True)))

    # Interior chord connecting two boundary vertices that already share an outside edge creates a non-manifold edge.
    ang = np.arange(3) * (2 * np.pi / 3)
    prism_pts = [[float(np.cos(a)), float(np.sin(a)), float(z)] for z in range(4) for a in ang]
    prism_faces = [
        [z * 3 + i, z * 3 + (i + 1) % 3, (z + 1) * 3 + (i + 1) % 3, (z + 1) * 3 + i] for z in range(3) for i in range(3)
    ]
    prism = kata.Geometry.polygons(prism_pts, prism_faces, 4, point_ids=np.arange(10, 22), face_ids=np.arange(50, 59))
    chord_pts = [prism_pts[i] for i in (3, 4, 5, 8, 7, 6)]
    chord_patch = kata.Geometry.polygons(chord_pts, [[0, 1, 2], [0, 2, 5], [2, 3, 5], [3, 4, 5]], 3)
    with pytest.raises(ValueError, match="non-manifold edge"):
        topo.patch_replace(prism, faces=[53, 54], patch=chord_patch, mode="stitch")

    with pytest.raises(ValueError, match="open outer boundary"):
        topo.patch_replace(grid, faces=[700], patch=wrong_count, mode="stitch")
    with pytest.raises(ValueError, match="remove the entire mesh"):
        topo.patch_replace(grid, faces=grid.face["id"].tolist(), patch=good_patch, mode="stitch")

    cube = kata.Geometry.polygons(
        [[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)],
        [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]],
        4,
    )
    with pytest.raises(ValueError, match="no open boundary"):
        topo.patch_replace(grid, faces="center", patch=cube, mode="stitch")
    extra_pts = np.vstack([good_patch.point["position"], [[9.0, 9.0, 9.0]]])
    with_orphan = kata.Geometry.polygons(extra_pts, good_patch.corner["point"].reshape(-1, 4), 4)
    with pytest.raises(ValueError, match="unreferenced"):
        topo.patch_replace(grid, faces="center", patch=with_orphan, mode="stitch")


def test_patch_stitch_uv_islands_skin_material_empty_edge_and_crossing_line() -> None:
    grid = _rich_6x6_grid()
    patch = _concentric_8_patch(rings=1)
    n_p_pts, n_p_faces = len(patch.point["id"]), len(patch.face["id"])

    # 1. Replaced region is its own UV island (closed border seam) + internal dart seam around vertex 124.
    island_uv = grid.corner["uv"].copy().reshape(36, 4, 2)
    center_rows = np.flatnonzero(grid.face["region/center"])
    island_uv[center_rows] = island_uv[center_rows] * 0.5 + np.array([0.5, 0.5], dtype=np.float32)
    # Add an internal dart split strictly at removed vertex 124 (corner 2 of face 714).
    island_uv[14, 2] += np.array([0.05, 0.0], dtype=np.float32)
    island_grid = grid.replace(corner={"uv": island_uv.reshape(-1, 2)})
    island_out, island_rep = topo.patch_replace(island_grid, faces="center", patch=patch, uv="fit")
    assert island_rep["uv_mode"] == "fit"
    _assert_bit_equal(
        island_out.corner["uv"][: 32 * 4],
        island_grid.corner["uv"][np.repeat(~grid.face["region/center"], 4)],
        label="outside_island_uv",
    )
    assert float(island_out.corner["uv"][32 * 4 :].min()) >= 0.65

    # 2. Patch with its own skin joints (reordered + extra joint) and extra material preserves outside bit-for-bit.
    rich_patch = patch.replace(
        point={
            "skin_joint": np.tile(np.array([[1, 0]], dtype=np.uint16), (n_p_pts, 1)),
            "skin_weight": np.tile(np.array([[0.75, 0.25]], dtype=np.float32), (n_p_pts, 1)),
        },
        face={"material": np.ones(n_p_faces, dtype=np.uint16)},
        whole={"joints": ("tip", "ear_bone"), "materials": ("material/base", "material/gold")},
    )
    merged, _ = topo.patch_replace(grid, faces="center", patch=rich_patch)
    assert merged.whole["joints"] == ("root", "tip", "ear_bone")
    assert merged.whole["materials"] == ("material/base", "material/inlay", "material/gold")
    _assert_bit_equal(
        merged.point["skin_joint"][:48], grid.point["skin_joint"][grid.point["id"] != 124], label="skin_j"
    )
    assert (merged.point["skin_joint"][48:, 0] == 2).all()
    assert (merged.face["material"][32:] == 2).all()

    # 3. Cage with empty edge table receives patch-authored edges; crossing cage line emits warning.
    bare_grid = grid.replace(edge=dict.fromkeys(grid.edge))
    lined_patch, _ = mesh.tag_region(patch, "inner_ring", line=list(range(8, 16)), closed=True)
    lined_patch, _ = topo.crease(lined_patch, edges="inner_ring", sharpness=1.5)
    bare_out, _ = topo.patch_replace(bare_grid, faces="center", patch=lined_patch)
    assert int(bare_out.edge["region/inner_ring"].sum()) == 8
    assert float(bare_out.edge["crease"].max()) == pytest.approx(1.5)

    crossed_grid, _ = mesh.tag_region(grid, "mid_cross", line=[103 + y * 7 for y in range(7)])
    _, crossed_rep = topo.patch_replace(crossed_grid, faces="center", patch=patch)
    assert any("mid_cross" in w for w in crossed_rep.get("warnings", ()))

    # 4. Landmark name accepted inside explicit boundary pairing.
    cage_loop = [116, 117, 118, 125, 132, 131, 130, 123]
    mark_grid = grid.replace(
        whole={"landmarks": {"sw_corner": {"face": 707, "triangle": 0, "barycentric": [0.0, 0.0, 1.0]}}}
    )
    lm_pairs: list[tuple[int | str, int]] = [("sw_corner", 0), *list(zip(cage_loop[1:], range(1, 8), strict=True))]
    _, lm_rep = topo.patch_replace(mark_grid, faces="center", patch=patch, boundary=lm_pairs)
    assert lm_rep["boundary_pairs"][0] == [116, 0]


def test_patch_stitch_boundary_errors() -> None:
    grid = _rich_6x6_grid()
    good_patch = _concentric_8_patch(rings=1)
    cage_loop = [116, 117, 118, 125, 132, 131, 130, 123]

    with pytest.raises(ValueError, match="must not be empty"):
        topo.patch_replace(grid, faces="center", patch=good_patch, boundary=[])
    with pytest.raises(ValueError, match="swap cage and patch"):
        topo.patch_replace(grid, faces="center", patch=good_patch, boundary=dict(zip(range(8), cage_loop, strict=True)))
    with pytest.raises(ValueError, match="duplicate cage point ID"):
        topo.patch_replace(
            grid,
            faces="center",
            patch=good_patch,
            boundary=[(116, 0), (116, 1), *list(zip(cage_loop[2:], range(2, 8), strict=True))],
        )
    with pytest.raises(ValueError, match="not on the opening boundary"):
        topo.patch_replace(
            grid,
            faces="center",
            patch=good_patch,
            boundary=[(100, 0), *list(zip(cage_loop[1:], range(1, 8), strict=True))],
        )
    with pytest.raises(ValueError, match="not on patch's open boundary"):
        topo.patch_replace(
            grid,
            faces="center",
            patch=good_patch,
            boundary=[(116, 8), *list(zip(cage_loop[1:], range(1, 8), strict=True))],
        )
    with pytest.raises(ValueError, match="incomplete"):
        topo.patch_replace(
            grid, faces="center", patch=good_patch, boundary=list(zip(cage_loop[:7], range(7), strict=True))
        )
    with pytest.raises(ValueError, match="boundary edge order"):
        topo.patch_replace(
            grid, faces="center", patch=good_patch, boundary=list(zip(cage_loop, [0, 2, 1, 3, 4, 5, 6, 7], strict=True))
        )
    circ_angles = (np.arange(8) + 0.5) * (2 * np.pi / 8)
    ambig_pos = good_patch.point["position"].copy()
    ambig_pos[:8] = np.column_stack([3.0 + np.cos(circ_angles), 3.0 + np.sin(circ_angles), np.full(8, 2.0)])
    with pytest.raises(ValueError, match="cannot uniquely align"):
        topo.patch_replace(grid, faces="center", patch=good_patch.replace(point={"position": ambig_pos}), mode="stitch")


def test_patch_stitch_id_uv_and_mode_errors() -> None:
    grid = _rich_6x6_grid()
    good_patch = _concentric_8_patch(rings=1)

    with pytest.raises(ValueError, match="collides with surviving"):
        topo.patch_replace(grid, faces="center", patch=good_patch, point_id_start=100)
    with pytest.raises(ValueError, match="collides with surviving"):
        topo.patch_replace(grid, faces="center", patch=good_patch, face_id_start=700)
    with pytest.raises(ValueError, match=r"point_id_start.*integer.*got -1"):
        topo.patch_replace(grid, faces="center", patch=good_patch, point_id_start=-1)
    with pytest.raises(ValueError, match="overflows uint64"):
        topo.patch_replace(grid, faces="center", patch=good_patch, point_id_start=(1 << 64) - 2)

    split_uv = grid.corner["uv"].copy().reshape(36, 4, 2)
    split_uv[14, :, 0] += 0.5
    seamed_grid = grid.replace(corner={"uv": split_uv.reshape(-1, 2)})
    with pytest.raises(ValueError, match="UV seam splits opening boundary"):
        topo.patch_replace(seamed_grid, faces="center", patch=good_patch, uv="fit")
    with pytest.raises(ValueError, match=r"requires corner\['uv'\] on cage"):
        topo.patch_replace(grid.replace(corner={"uv": None, "uv1": None}), faces="center", patch=good_patch, uv="fit")
    with pytest.raises(ValueError, match=r"requires corner\['uv'\] on patch"):
        topo.patch_replace(grid, faces="center", patch=good_patch, uv="patch")

    inset_patch = kata.Geometry.polygons([[2.4, 2.4, 0], [3.6, 2.4, 0], [3.6, 3.6, 0], [2.4, 3.6, 0]], range(4), 4)
    with pytest.raises(ValueError, match="only supported in stitch mode"):
        topo.patch_replace(grid, faces="center", patch=inset_patch, mode="bridge", point_id_start=5000)
    with pytest.raises(ValueError, match="cannot auto-stitch"):
        topo.patch_replace(grid, faces="center", patch=inset_patch, point_id_start=5000)
    bridged, bridge_rep = topo.patch_replace(grid, faces="center", patch=inset_patch, mode="bridge")
    assert bridge_rep["mode"] == "bridge"
    assert len(bridged.face["id"]) > 33


def test_bilateral_boundary_edge_attributes_symmetric_and_order_independent() -> None:
    xs, ys = np.arange(-4, 5, dtype=np.float32), np.arange(0, 5, dtype=np.float32)
    pts = np.array([[float(x), float(y), 0.0] for y in ys for x in xs], dtype=np.float32)
    n_x = len(xs)
    quads = np.array(
        [[y * n_x + x, y * n_x + x + 1, (y + 1) * n_x + x + 1, (y + 1) * n_x + x] for y in range(4) for x in range(8)],
        dtype=np.uint32,
    )
    left_faces = [y * 8 + x for y in (1, 2) for x in (5, 6)]
    right_faces = [y * 8 + x for y in (1, 2) for x in (1, 2)]
    base = kata.Geometry.polygons(
        pts,
        quads,
        4,
        point_ids=np.arange(100, 100 + len(pts), dtype=np.uint64),
        face_ids=np.arange(500, 500 + len(quads), dtype=np.uint64),
    )
    base, _ = mesh.tag_region(base, "ear.L", faces=[500 + f for f in left_faces])
    base, _ = mesh.tag_region(base, "ear.R", faces=[500 + f for f in right_faces])
    # Pre-populate unrelated crease and seam on cage so both columns already exist before stitching.
    base, _ = mesh.tag_region(base, "top_border", line=[100 + 4 * n_x + x for x in range(n_x)])
    base, _ = topo.crease(base, edges="top_border", sharpness=3.0)
    base = base.replace(edge={"seam": np.asarray(base.edge["region/top_border"], dtype=bool)})

    patch_l = _concentric_8_patch(rings=1, z_peak=0.3, origin=(1.0, 1.0), size=2.0)
    patch_l, _ = mesh.tag_region(patch_l, "ear_rim", line=list(range(8)), closed=True)
    patch_l, _ = mesh.tag_region(patch_l, "ear_ridge.L", line=list(range(8, 16)), closed=True)
    patch_l, _ = topo.crease(patch_l, edges="ear_rim", sharpness=1.5)
    patch_l = patch_l.replace(edge={"seam": np.asarray(patch_l.edge["region/ear_rim"], dtype=bool)})
    patch_r, _ = mesh.mirror(patch_l)
    assert isinstance(patch_r, kata.Geometry)

    # Order 1: ear.L then ear.R.
    lr1, _ = topo.patch_replace(
        base, faces="ear.L", patch=patch_l, mode="stitch", point_id_start=3001, face_id_start=8001
    )
    lr2, _ = topo.patch_replace(
        lr1, faces="ear.R", patch=patch_r, mode="stitch", point_id_start=103001, face_id_start=108001
    )
    # Order 2: ear.R then ear.L.
    rl1, _ = topo.patch_replace(
        base, faces="ear.R", patch=patch_r, mode="stitch", point_id_start=103001, face_id_start=108001
    )
    rl2, _ = topo.patch_replace(
        rl1, faces="ear.L", patch=patch_l, mode="stitch", point_id_start=3001, face_id_start=8001
    )

    for res in (lr2, rl2):
        assert int(res.edge["region/ear_rim"].sum()) == 16
        assert int((np.isclose(res.edge["crease"], 1.5)).sum()) == 16
        assert int((np.isclose(res.edge["crease"], 3.0)).sum()) == 8
        assert int(res.edge["seam"].sum()) == 8 + 16
        assert (int(res.edge["region/ear_ridge.L"].sum()), int(res.edge["region/ear_ridge.R"].sum())) == (8, 8)
    assert _edge_map(lr2) == _edge_map(rl2)

    # Stronger pre-existing cage crease on one boundary edge is preserved (max) while remaining 7 take patch crease.
    grid = _rich_6x6_grid()
    rim_patch = _concentric_8_patch(rings=1)
    rim_patch, _ = mesh.tag_region(rim_patch, "patch_rim", line=list(range(8)), closed=True)
    rim_patch, _ = topo.crease(rim_patch, edges="patch_rim", sharpness=1.0)
    rim_patch = rim_patch.replace(edge={"seam": np.asarray(rim_patch.edge["region/patch_rim"], dtype=bool)})
    rim_out, _ = topo.patch_replace(grid, faces="center", patch=rim_patch)
    edges = _edge_map(rim_out)
    assert edges[frozenset((116, 117))]["crease"] == pytest.approx(1.5)
    assert edges[frozenset((118, 125))]["crease"] == pytest.approx(1.0)
    assert edges[frozenset((116, 117))]["seam"] is np.True_
    assert edges[frozenset((118, 125))]["seam"] is np.True_


def test_material_validation_bounds_and_single_material_convention() -> None:
    grid = _rich_6x6_grid()
    patch = _concentric_8_patch(rings=1)
    n_p_faces = len(patch.face["id"])

    # 1. Cage has named whole['materials'], patch has unnamed face['material'].
    unnamed_patch = patch.replace(face={"material": np.zeros(n_p_faces, dtype=np.uint16)})
    with pytest.raises(
        ValueError, match=r"patch has unnamed face\['material'\] while cage defines whole\['materials'\]"
    ):
        topo.patch_replace(grid, faces="center", patch=unnamed_patch)

    # 2. Cage has unnamed face['material'], patch has named whole['materials'] (both with & without face['material']).
    unnamed_grid = grid.replace(whole={"materials": None})
    named_single_patch = patch.replace(whole={"materials": ("material/ear",)})
    named_multi_patch = patch.replace(
        face={"material": np.zeros(n_p_faces, dtype=np.uint16)},
        whole={"materials": ("material/ear",)},
    )
    msg_cage_unnamed = r"cage has unnamed face\['material'\] while patch defines whole\['materials'\]"
    with pytest.raises(ValueError, match=msg_cage_unnamed):
        topo.patch_replace(unnamed_grid, faces="center", patch=named_single_patch)
    with pytest.raises(ValueError, match=msg_cage_unnamed):
        topo.patch_replace(unnamed_grid, faces="center", patch=named_multi_patch)

    # 3. Out-of-range patch face['material'] raises ValueError (not raw IndexError).
    oob_hi = patch.replace(
        face={"material": np.full(n_p_faces, 5, dtype=np.uint16)},
        whole={"materials": ("material/a", "material/b")},
    )
    with pytest.raises(ValueError, match="out of range"):
        topo.patch_replace(grid, faces="center", patch=oob_hi)
    with pytest.raises(ValueError, match="material must be non-negative"):
        patch.replace(face={"material": np.full(n_p_faces, -1, dtype=np.int32)})

    # 4a. Single-material patch (whole['materials'] without face['material']) is honored onto multi-material cage.
    out_single, _ = topo.patch_replace(grid, faces="center", patch=named_single_patch)
    assert out_single.whole["materials"] == ("material/base", "material/inlay", "material/ear")
    assert (out_single.face["material"][32:] == 2).all()
    _assert_bit_equal(
        out_single.face["material"][:32],
        grid.face["material"][~grid.face["region/center"]],
        label="outside_material",
    )

    # 4b. Single-material cage (no face['material']) + different single-material patch synthesizes face['material'].
    single_cage = grid.replace(face={"material": None}, whole={"materials": ("material/base",)})
    out_both_single, _ = topo.patch_replace(single_cage, faces="center", patch=named_single_patch)
    assert out_both_single.whole["materials"] == ("material/base", "material/ear")
    assert (out_both_single.face["material"][:32] == 0).all()
    assert (out_both_single.face["material"][32:] == 1).all()

    # 4c. Multi-material patch without face['material'] is rejected.
    ambig_patch = patch.replace(whole={"materials": ("material/a", "material/b")})
    with pytest.raises(ValueError, match=r"without face\['material'\]"):
        topo.patch_replace(grid, faces="center", patch=ambig_patch)


def test_skin_palette_symmetry_and_half_skin_validation() -> None:
    grid = _rich_6x6_grid()
    patch = _concentric_8_patch(rings=1)
    n_p_pts = len(patch.point["id"])
    p_joints = np.zeros((n_p_pts, 2), dtype=np.uint16)
    p_weights = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (n_p_pts, 1))

    # Half-skin on cage (missing weight or missing joint).
    with pytest.raises(ValueError, match="cage must have both skin_joint and skin_weight"):
        topo.patch_replace(grid.replace(point={"skin_weight": None}), faces="center", patch=patch)
    with pytest.raises(ValueError, match="cage must have both skin_joint and skin_weight"):
        topo.patch_replace(grid.replace(point={"skin_joint": None}), faces="center", patch=patch)

    # Half-skin on patch (both on normal patch and 0-interior patch).
    with pytest.raises(ValueError, match="patch must have both skin_joint and skin_weight"):
        topo.patch_replace(grid, faces="center", patch=patch.replace(point={"skin_joint": p_joints}))
    with pytest.raises(ValueError, match="patch must have both skin_joint and skin_weight"):
        topo.patch_replace(grid, faces="center", patch=patch.replace(point={"skin_weight": p_weights}))

    # Mixing named and unnamed skin in either direction.
    unnamed_skin_patch = patch.replace(point={"skin_joint": p_joints, "skin_weight": p_weights})
    with pytest.raises(ValueError, match=r"patch has unnamed skin_joint while cage defines whole\['joints'\]"):
        topo.patch_replace(grid, faces="center", patch=unnamed_skin_patch)

    unnamed_skin_grid = grid.replace(whole={"joints": None})
    named_skin_patch = unnamed_skin_patch.replace(whole={"joints": ("ear_bone",)})
    with pytest.raises(ValueError, match=r"cage has unnamed skin_joint while patch defines whole\['joints'\]"):
        topo.patch_replace(unnamed_skin_grid, faces="center", patch=named_skin_patch)


def test_id_start_validation_on_zero_interior_and_boundary_endpoint_types() -> None:
    grid4 = kata.Geometry.polygons(
        [[x, y, 0.0] for y in range(4) for x in range(4)],
        [[y * 4 + x, y * 4 + x + 1, (y + 1) * 4 + x + 1, (y + 1) * 4 + x] for y in range(3) for x in range(3)],
        4,
    )
    two_tris = kata.Geometry.polygons([[1, 1, 0], [2, 1, 0], [2, 2, 0], [1, 2, 0]], [[0, 1, 2], [0, 2, 3]], 3)
    for bad_start in (-1, True, 1.5, 1 << 64):
        error = ValueError if type(bad_start) is int else TypeError
        with pytest.raises(error, match=r"point_id_start.*integer.*got"):
            topo.patch_replace(grid4, faces=[4], patch=two_tris, point_id_start=bad_start)
    with pytest.raises(TypeError, match="face_id_start"):
        topo.patch_replace(grid4, faces=[4], patch=two_tris, face_id_start=True)
    _, ok_rep = topo.patch_replace(grid4, faces=[4], patch=two_tris, point_id_start=5000, face_id_start=9000)
    assert (ok_rep["new_vertices"], ok_rep["new_faces"]) == ([], [9000, 9001])

    grid = _rich_6x6_grid()
    patch = _concentric_8_patch(rings=1)
    cage_loop = [116, 117, 118, 125, 132, 131, 130, 123]
    tail = list(zip(cage_loop[1:], range(1, 8), strict=True))
    np_true = np.array(1, dtype=bool)[()]
    for bad_pair in ((True, 0), (116, False), (116.0, 0), (116, 0.5), (np_true, 0), (116, np.float64(0.0))):
        with pytest.raises(TypeError, match=r"boundary .* endpoint"):
            topo.patch_replace(grid, faces="center", patch=patch, boundary=[bad_pair, *tail])


def test_column_shape_mismatch_errors() -> None:
    grid = _rich_6x6_grid()
    patch = _concentric_8_patch(rings=1)
    n_c, n_f = len(patch.corner["point"]), len(patch.face["id"])

    bad_tan = patch.replace(corner={"tangent": np.zeros((n_c, 3), np.float32)})
    with pytest.raises(ValueError, match=r"corner attribute 'tangent' shape mismatch"):
        topo.patch_replace(grid, faces="center", patch=bad_tan)
    bad_col = patch.replace(corner={"color": np.zeros((n_c, 3), np.float32)})
    with pytest.raises(ValueError, match=r"corner attribute 'color' shape mismatch"):
        topo.patch_replace(grid, faces="center", patch=bad_col)
    bad_uv = patch.replace(corner={name: np.zeros((n_c, 3), np.float32) for name in ("uv", "uv1")})
    with pytest.raises(ValueError, match=r"corner attribute 'uv' shape mismatch"):
        topo.patch_replace(grid, faces="center", patch=bad_uv, uv="patch")

    grid_cf = grid.replace(face={"custom_f": np.zeros((len(grid.face["id"]), 2), dtype=np.float32)})
    patch_cf = patch.replace(face={"custom_f": np.zeros((n_f, 3), dtype=np.float32)})
    with pytest.raises(ValueError, match=r"face attribute 'custom_f' shape mismatch"):
        topo.patch_replace(grid_cf, faces="center", patch=patch_cf)

    grid_ce = grid.replace(edge={"custom_e": np.zeros((len(grid.edge["point"]), 2), dtype=np.float32)})
    patch_ce, _ = mesh.tag_region(patch, "tmp_rim", line=list(range(8)), closed=True)
    patch_ce = patch_ce.replace(edge={"custom_e": np.zeros((len(patch_ce.edge["point"]), 3), dtype=np.float32)})
    with pytest.raises(ValueError, match=r"edge attribute 'custom_e' shape mismatch"):
        topo.patch_replace(grid_ce, faces="center", patch=patch_ce)


def test_uv_seam_split_detected_on_three_face_removed_fan() -> None:
    # Build a 3x3 grid whose center quad (id 4) is replaced by 3 triangles fanning out from boundary corner (1, 1)
    # plus 2 interior vertices so the middle triangle shares vertex (1, 1) without touching any boundary edge.
    base_pts = [[float(x), float(y), 0.0] for y in range(4) for x in range(4)]
    pts = np.array([*base_pts, [1.65, 1.35, 0.0], [1.35, 1.65, 0.0]], dtype=np.float32)  # rows 16, 17
    outer_quads = [
        [y * 4 + x, y * 4 + x + 1, (y + 1) * 4 + x + 1, (y + 1) * 4 + x]
        for y in range(3)
        for x in range(3)
        if not (x == 1 and y == 1)
    ]
    # Center square corners: 5=(1,1), 6=(2,1), 10=(2,2), 9=(1,2); interior: 16, 17.
    # Fan at boundary vertex 5: [5, 6, 16] (edge 5-6), [5, 16, 17] (MIDDLE, no boundary edge!), [5, 17, 9] (edge 9-5).
    inner_tris = [[5, 6, 16], [5, 16, 17], [5, 17, 9], [6, 10, 16], [10, 17, 16], [10, 9, 17]]
    corners = [v for poly in (*outer_quads, *inner_tris) for v in poly]
    sizes = [4] * len(outer_quads) + [3] * len(inner_tris)
    cage = kata.Geometry.polygons(pts, corners, sizes)
    uv = (pts[cage.corner["point"], :2] / 3.0).astype(np.float32)
    # Shift ONLY the middle triangle [5, 16, 17] (face index 8 + 1 = 9) to another UV island.
    mid_start = 8 * 4 + 3
    uv[mid_start : mid_start + 3, 0] += 0.5
    cage = cage.replace(corner={"uv": uv})

    replacement = kata.Geometry.polygons([[1, 1, 0], [2, 1, 0], [2, 2, 0], [1, 2, 0]], [[0, 1, 2, 3]], 4)
    with pytest.raises(ValueError, match=r"UV seam splits opening boundary at cage point ID 5"):
        topo.patch_replace(cage, faces=list(range(8, 14)), patch=replacement, uv="fit")


def test_minor_fixes_multiloop_tie_landmarks_dropped_attrs_and_lazy_harmonic(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Symmetric multi-hole permutation tie raises ambiguity error (outer loop & cyclic shifts are unique).
    pts9 = np.array([[float(x), float(y), 0.0] for y in range(7) for x in range(9)], dtype=np.float32)
    quads9 = np.array(
        [[y * 9 + x, y * 9 + x + 1, (y + 1) * 9 + x + 1, (y + 1) * 9 + x] for y in range(6) for x in range(8)],
        dtype=np.uint32,
    )
    sheet9 = kata.Geometry.polygons(pts9, quads9, 4)
    island_a, island_b = 3 * 8 + 3, 3 * 8 + 5
    removed = [y * 8 + x for y in (2, 3, 4) for x in range(2, 7) if (y * 8 + x) not in (island_a, island_b)] + [
        1 * 8 + 2
    ]
    p_quads = [quads9[f].tolist() for f in removed]
    used_rows = sorted({v for q in p_quads for v in q})
    remap = {old: idx for idx, old in enumerate(used_rows)}
    sub_pts = pts9[used_rows].copy()
    # Keep outer boundary exact (unique shift=0), and move the two inner 4-loops rigidly to (4.5, 2.5, 0.5) and
    # (4.5, 4.5, 0.5), equidistant from both cage holes (3.5, 3.5, 0) and (5.5, 3.5, 0).
    for old_v in set(quads9[island_a].tolist()):
        sub_pts[remap[old_v]] += np.array([1.0, -1.0, 0.5], dtype=np.float32)
    for old_v in set(quads9[island_b].tolist()):
        sub_pts[remap[old_v]] += np.array([-1.0, 1.0, 0.5], dtype=np.float32)
    sym_patch = kata.Geometry.polygons(sub_pts, [[remap[v] for v in q] for q in p_quads], 4)
    with pytest.raises(ValueError, match="cannot uniquely align"):
        topo.patch_replace(sheet9, faces=removed, patch=sym_patch, mode="stitch")

    # 2. Landmarks: patch overrides removed-face cage landmark, kept-face cage landmark stays immutable, stale raises.
    grid = _rich_6x6_grid()
    patch = _concentric_8_patch(rings=1)
    marked_patch = patch.replace(
        whole={
            "landmarks": {
                "center_pin": {"face": 5, "triangle": 0, "barycentric": [0.1, 0.2, 0.7]},
                "outside_pin": {"face": 0, "triangle": 0, "barycentric": [0.3, 0.3, 0.4]},
                "patch_only": {"face": 2, "triangle": 1, "barycentric": [0.2, 0.3, 0.5]},
            }
        }
    )
    lm_out, _ = topo.patch_replace(grid, faces="center", patch=marked_patch, face_id_start=8001)
    assert lm_out.whole["landmarks"]["outside_pin"] == grid.whole["landmarks"]["outside_pin"]
    assert lm_out.whole["landmarks"]["center_pin"] == {"face": 8006, "triangle": 0, "barycentric": (0.1, 0.2, 0.7)}
    assert lm_out.whole["landmarks"]["patch_only"] == {"face": 8003, "triangle": 1, "barycentric": (0.2, 0.3, 0.5)}

    stale_grid = grid.replace(
        whole={"landmarks": {"stale": {"face": 999999, "triangle": 0, "barycentric": [1.0, 0.0, 0.0]}}}
    )
    with pytest.raises(ValueError, match="cage landmark 'stale' references unknown face ID 999999"):
        topo.patch_replace(stale_grid, faces="center", patch=patch)

    # 3. Dropped patch-only attributes are reported in report['dropped_attributes'].
    bare_cage = kata.Geometry.polygons(
        grid.point["position"],
        grid.corner["point"],
        grid.face["size"],
        point_ids=grid.point["id"],
        face_ids=grid.face["id"],
    )
    n_p_pts, n_p_c, n_p_f = len(patch.point["id"]), len(patch.corner["point"]), len(patch.face["id"])
    loaded_patch = patch.replace(
        point={
            "custom_pt": np.ones(n_p_pts, dtype=np.float32),
            "skin_joint": np.zeros((n_p_pts, 2), dtype=np.uint16),
            "skin_weight": np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (n_p_pts, 1)),
        },
        corner={
            "uv": np.zeros((n_p_c, 2), dtype=np.float32),
            "normal": np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n_p_c, 1)),
        },
        face={"custom_face": np.ones(n_p_f, dtype=np.int32)},
        whole={"joints": ("ear",), "materials": ("material/ear",)},
    )
    _, drop_rep = topo.patch_replace(bare_cage, faces=[714, 715, 720, 721], patch=loaded_patch)
    assert drop_rep["dropped_attributes"] == [
        "corner.normal",
        "corner.uv",
        "face.custom_face",
        "point.custom_pt",
        "point.skin_joint",
        "point.skin_weight",
        "whole.joints",
        "whole.materials",
    ]

    # 4. Lazy harmonic solve: skipped completely when uv='patch' needs no interior interpolation, cached once otherwise.
    calls = 0
    orig_harmonic = patch_stitch_kernel.compute_harmonic_weights

    def _spy(
        positions: np.ndarray,
        faces: Sequence[Sequence[int]],
        boundary_rows: Sequence[int],
        interior_rows: Sequence[int],
    ) -> np.ndarray:
        nonlocal calls
        calls += 1
        return orig_harmonic(positions, faces, boundary_rows, interior_rows)

    monkeypatch.setattr(patch_stitch_kernel, "compute_harmonic_weights", _spy)
    uv_cage = bare_cage.replace(corner={"uv": grid.corner["uv"]})
    uv_patch = patch.replace(corner={"uv": np.zeros((n_p_c, 2), dtype=np.float32)})
    _, fast_rep = topo.patch_replace(uv_cage, faces=[714, 715, 720, 721], patch=uv_patch, uv="patch")
    assert fast_rep["uv_mode"] == "patch"
    assert calls == 0

    _, fit_rep = topo.patch_replace(grid, faces="center", patch=patch, uv="fit")
    assert fit_rep["uv_mode"] == "fit"
    assert calls == 1


def test_patch_replace_synthesizes_symmetric_quad_normals() -> None:
    pts = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=np.float32,
    )
    quads = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]]
    cube = kata.Geometry.polygons(pts, quads, 4)
    expected = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    cube = cube.replace(corner={"normal": expected[cube.corner["point"]]})
    patch = kata.Geometry.polygons(pts[[0, 3, 2, 1]], [[0, 1, 2, 3]], 4)
    stitched, rep = topo.patch_replace(cube, faces=[0], patch=patch, mode="stitch")
    assert rep["mode"] == "stitch"
    np.testing.assert_allclose(stitched.corner["normal"][-4:], expected[[0, 3, 2, 1]], atol=1e-6)
