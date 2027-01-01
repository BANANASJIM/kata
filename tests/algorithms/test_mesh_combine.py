"""Tests for `mesh.combine` (multi-part polygon assembly, seam welding, and attribute union)."""

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import hair, mesh, shape, source
from kata.core import packing


def _quad_tile(
    x0: float,
    y0: float,
    *,
    id_base: int = 0,
    u_span: tuple[float, float] = (0.0, 1.0),
) -> kata.Geometry:
    pts = np.array(
        [
            [x0, y0, 0.0],
            [x0 + 1.0, y0, 0.0],
            [x0 + 1.0, y0 + 1.0, 0.0],
            [x0, y0 + 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    u0, u1 = u_span
    uvs = np.array([[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]], dtype=np.float32)
    normals = np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32)
    return kata.Geometry.polygons(
        pts,
        [[0, 1, 2, 3]],
        4,
        point_ids=np.arange(id_base, id_base + 4, dtype=np.uint64),
        face_ids=np.array([id_base], dtype=np.uint64),
    ).replace(corner={"uv": uvs, "normal": normals})


def _quad_sleeve(sides: int, y0: float, y1: float, *, id_base: int = 0) -> kata.Geometry:
    angles = np.array([2.0 * np.pi * k / sides for k in range(sides)], dtype=np.float32)
    xs, zs = np.cos(angles), -np.sin(angles)
    bottom = np.stack([xs, np.full(sides, y0, dtype=np.float32), zs], axis=1)
    top = np.stack([xs, np.full(sides, y1, dtype=np.float32), zs], axis=1)
    positions = np.vstack([bottom, top])
    faces = [[k, (k + 1) % sides, sides + (k + 1) % sides, sides + k] for k in range(sides)]
    uvs = []
    for k in range(sides):
        u0 = k / sides
        u1 = (k + 1) / sides
        uvs.extend([[u0, -y0], [u1, -y0], [u1, -y1], [u0, -y1]])
    return kata.Geometry.polygons(
        positions,
        faces,
        4,
        point_ids=np.arange(id_base, id_base + 2 * sides, dtype=np.uint64),
        face_ids=np.arange(id_base, id_base + sides, dtype=np.uint64),
    ).replace(corner={"uv": np.array(uvs, dtype=np.float32)})


def test_combine_is_registered_and_validates_inputs() -> None:
    assert kata.spec("combine")["kind"] == "step"
    tile = _quad_tile(0.0, 0.0)
    with pytest.raises(ValueError, match="at least 2"):
        mesh.combine(only=tile)
    with pytest.raises(TypeError, match="Geometry"):
        mesh.combine(a=tile, b=kata.Data({"x": 1}))
    with pytest.raises(ValueError, match="weld_tolerance_m"):
        mesh.combine(weld_tolerance_m=-1e-4, a=tile, b=tile)
    with pytest.raises(ValueError, match="weld_tolerance_m"):
        mesh.combine(weld_tolerance_m=float("nan"), a=tile, b=tile)
    with pytest.raises(ValueError, match="order"):
        mesh.combine(order=["a"], a=tile, b=tile)
    with pytest.raises(ValueError, match="order"):
        mesh.combine(order=["a", "c"], a=tile, b=tile)


def test_combine_preserves_quads_welds_two_and_five_parts_and_never_welds_interior() -> None:
    # 2-part sleeve weld preserves quads and reduces boundary loops from 4 to 2.
    low = _quad_sleeve(6, 0.0, 1.0, id_base=10)
    high = _quad_sleeve(6, 1.0, 2.0, id_base=100)
    merged, report = mesh.combine(weld_tolerance_m=1e-5, check_subd=True, low=low, high=high)
    assert merged.face["size"].tolist() == [4] * 12
    assert report["vertices"] == [24, 18]
    assert report["faces"] == 12
    assert report["welded_points"] == 6
    assert report["max_weld_gap_m"] < 1e-6
    assert report["unmatched_boundary"] == {"low": 6, "high": 6}
    assert report["warnings"] == []
    assert len(report["seams"]) == 1
    assert report["seams"][0]["subd_gap_m"] is not None
    assert report["seams"][0]["subd_gap_m"] < 1e-5
    assert len(mesh.boundary_loops(merged)) == 2

    # 5-part cross assembly (center + 4 arms) welds 4 edges cleanly into one manifold patch.
    parts = {
        "center": _quad_tile(0.0, 0.0, id_base=0),
        "east": _quad_tile(1.0, 0.0, id_base=10),
        "west": _quad_tile(-1.0, 0.0, id_base=20),
        "north": _quad_tile(0.0, 1.0, id_base=30),
        "south": _quad_tile(0.0, -1.0, id_base=40),
    }
    parts = {name: tile.replace(corner={"uv": tile.corner["uv"] * [1, -1]}) for name, tile in parts.items()}
    cross, cross_rep = mesh.combine(weld_tolerance_m=1e-5, **parts)
    assert cross.face["size"].tolist() == [4] * 5
    assert cross_rep["vertices"] == [20, 12]
    assert cross_rep["welded_points"] == 8
    assert cross_rep["unmatched_boundary"]["center"] == 0
    assert cross_rep["warnings"] == []
    assert len(mesh.boundary_loops(cross)) == 1

    # Interior vertices are never welded even when coincident with another part's interior vertex.
    grid_pts = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [2, 1, 0],
            [0, 2, 0],
            [1, 2, 0],
            [2, 2, 0],
        ],
        dtype=np.float32,
    )
    grid_quads = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
    sheet_a = kata.Geometry.polygons(grid_pts, grid_quads, 4)
    # Shift sheet_b so only interior vertex 4 coincides at (1, 1, 0) while all boundary vertices are far away.
    sheet_b_pts = (grid_pts - [1, 1, 0]) * 2.0 + [1, 1, 0]
    sheet_b = kata.Geometry.polygons(sheet_b_pts, grid_quads, 4)
    _, int_rep = mesh.combine(weld_tolerance_m=1e-4, a=sheet_a, b=sheet_b)
    assert int_rep["welded_points"] == 0


def test_combine_says_when_the_seams_were_not_checked() -> None:
    flat = _quad_tile(0.0, 0.0)
    upright = kata.Geometry.polygons([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]], [[0, 1, 2, 3]], 4)
    checked = mesh.combine(weld_tolerance_m=1e-5, flat=flat, upright=upright)[1]
    assert checked["seams"][0]["normal_angle_deg"] == pytest.approx(90)
    assert any("seam flat<->upright" in line for line in checked["warnings"])
    unchecked = mesh.combine(weld_tolerance_m=1e-5, validate_seams=False, flat=flat, upright=upright)[1]
    assert unchecked["seams"] is None
    assert "1 welded seam(s) not checked: validate_seams is off" in unchecked["warnings"]
    assert not any("flat<->upright" in line for line in unchecked["warnings"])
    unwelded = mesh.combine(flat=flat, upright=upright)[1]
    assert unwelded["seams"] is None
    assert mesh.combine(weld_tolerance_m=1e-5, flat=flat, far=_quad_tile(5.0, 0.0, id_base=10))[1]["seams"] == []


def test_combine_mirror_centerline_open_chain_and_stable_id_invariance() -> None:
    half = _quad_tile(0.0, 0.0, id_base=50, u_span=(0.5, 1.0))
    half = half.replace(corner={"uv": half.corner["uv"] * [1, -1]})
    mirrored = mesh.mirror(half, axis="x", uv_mode="flip")[0]
    merged, report = mesh.combine(weld_tolerance_m=1e-5, left=half, right=mirrored)
    assert report["vertices"] == [8, 6]
    assert report["welded_points"] == 2
    assert report["unmatched_boundary"] == {"left": 2, "right": 2}
    assert len(set(merged.point["id"].tolist())) == 6
    assert len(set(merged.face["id"].tolist())) == 2
    assert len(report["seams"]) == 1
    assert report["seams"][0]["matched_edges"] == 1
    assert report["seams"][0]["uv_oriented"] is True
    assert report["warnings"] == []

    # Editing/remeshing part B never shifts part A's derived point or face IDs.
    subdivided_right = kata.Geometry.polygons(
        [[0, 0, 0], [-0.5, 0, 0], [-1, 0, 0], [-1, 1, 0], [-0.5, 1, 0], [0, 1, 0]],
        [[0, 5, 4, 1], [1, 4, 3, 2]],
        4,
        point_ids=[900, 901, 902, 903, 904, 905],
        face_ids=[900, 901],
    )
    merged2, _ = mesh.combine(weld_tolerance_m=1e-5, left=half, right=subdivided_right)
    np.testing.assert_array_equal(merged2.point["id"][:4], merged.point["id"][:4])
    assert int(merged2.face["id"][0]) == int(merged.face["id"][0])

    # Swapped kwarg order with order=None is bit-identical (sorted part names).
    fwd, fwd_rep = mesh.combine(weld_tolerance_m=1e-5, left=half, right=mirrored)
    rev, rev_rep = mesh.combine(weld_tolerance_m=1e-5, right=mirrored, left=half)
    assert fwd_rep == rev_rep
    np.testing.assert_array_equal(fwd.point["id"], rev.point["id"])
    np.testing.assert_array_equal(fwd.point["position"], rev.point["position"])
    np.testing.assert_array_equal(fwd.face["id"], rev.face["id"])
    np.testing.assert_array_equal(fwd.corner["point"], rev.corner["point"])

    # Changing `order` changes which part's derived ID wins on welded boundary vertices.
    swapped, _ = mesh.combine(weld_tolerance_m=1e-5, order=["right", "left"], left=half, right=mirrored)
    left_seam_ids = set(merged.point["id"][[0, 3]].tolist())
    swapped_seam_ids = set(swapped.point["id"][[0, 3]].tolist())
    assert left_seam_ids.isdisjoint(swapped_seam_ids)


def test_combine_preserves_per_corner_uv_hard_normals_and_fills_partials() -> None:
    left = _quad_tile(0.0, 0.0, u_span=(0.0, 0.4)).replace(
        point={"rest": np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)},
        corner={"normal": np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32)},
    )
    # Right tile has different UV island (u in [0.6, 1.0]) and hard normal tilted slightly, no `rest`.
    n_tilt = np.array([0.2, 0.0, np.sqrt(0.96)], dtype=np.float32)
    right = _quad_tile(1.0, 0.0, u_span=(0.6, 1.0)).replace(
        corner={"normal": np.tile(n_tilt, (4, 1)).astype(np.float32)},
    )
    merged, report = mesh.combine(weld_tolerance_m=1e-5, left=left, right=right)
    assert report["welded_points"] == 2
    assert len(merged.corner["uv"]) == 8
    np.testing.assert_allclose(merged.corner["uv"][:4], left.corner["uv"])
    np.testing.assert_allclose(merged.corner["uv"][4:], right.corner["uv"])
    np.testing.assert_allclose(merged.corner["normal"][:4], left.corner["normal"])
    np.testing.assert_allclose(merged.corner["normal"][4:], right.corner["normal"])
    assert "rest" in merged.point
    assert any("point['rest']" in w for w in report["warnings"])

    bare_right = kata.Geometry.polygons([[1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0]], [[0, 1, 2, 3]], 4)
    mixed, mixed_rep = mesh.combine(weld_tolerance_m=1e-5, left=left, right=bare_right)
    assert mixed.corner["normal"].shape == (8, 3)
    np.testing.assert_allclose(mixed.corner["normal"][4:], np.tile([0.0, 0.0, 1.0], (4, 1)), atol=1e-5)
    np.testing.assert_array_equal(mixed.corner["uv"][4:], np.zeros((4, 2), dtype=np.float32))
    assert any("corner['normal']" in w for w in mixed_rep["warnings"])
    assert not any("corner['uv']" in w for w in mixed_rep["warnings"])


def test_combine_keeps_all_uv_sets_without_warning_on_bare_parts() -> None:
    head = _quad_tile(0, 0)
    head = head.replace(corner={"uv1": head.corner["uv"] * 0.5})
    body = _quad_tile(2, 0)
    body = kata.Geometry(point=body.point, face=body.face, corner={k: v for k, v in body.corner.items() if k != "uv"})
    joined, report = mesh.combine(head=head, body=body, order=["head", "body"])
    assert report["warnings"] == []
    for name in ("uv", "uv1"):
        np.testing.assert_array_equal(joined.corner[name][:4], head.corner[name])
        np.testing.assert_array_equal(joined.corner[name][4:], 0)


def test_combine_unifies_morphs_materials_joints_and_validates_skin_bounds() -> None:
    a = _quad_tile(0.0, 0.0, id_base=10).replace(
        point={
            "morph/smile": np.full((4, 3), 0.01, dtype=np.float32),
            "skin_joint": np.array([[0], [1], [1], [0]], dtype=np.uint16),
            "skin_weight": np.ones((4, 1), dtype=np.float32),
        },
        whole={"joints": ["spine", "chest"], "materials": ["mat_a"]},
    )
    b = _quad_tile(1.0, 0.0, id_base=20).replace(
        point={
            "morph/smile": np.full((4, 3), 0.02, dtype=np.float32),
            "morph/blink": np.full((4, 3), 0.05, dtype=np.float32),
            "skin_joint": np.array([[0, 1], [1, 0], [1, 0], [0, 1]], dtype=np.uint16),
            "skin_weight": np.array([[0.8, 0.2], [0.5, 0.5], [0.5, 0.5], [0.8, 0.2]], dtype=np.float32),
        },
        face={"material": np.array([0], dtype=np.uint16)},
        whole={"joints": ["chest", "neck"], "materials": ["mat_b"]},
    )
    c = _quad_tile(2.0, 0.0, id_base=30)  # unskinned, unassigned material

    merged, report = mesh.combine(weld_tolerance_m=1e-5, a=a, b=b, c=c)
    assert merged.whole["joints"] == ("spine", "chest", "neck")
    assert report["joint_remap"] == {"a": [0, 1], "b": [1, 2]}
    assert merged.point["skin_joint"].shape == (8, 2)
    assert merged.point["skin_weight"].shape == (8, 2)
    assert any("no skin weights" in w for w in report["warnings"])

    assert merged.whole["materials"] == ("mat_a", "mat_b", "")
    assert merged.face["material"].tolist() == [0, 1, 2]
    assert report["material_remap"] == {"a": [0], "b": [1]}
    assert any("no material" in w for w in report["warnings"])

    assert "morph/blink" in merged.point
    assert "morph/smile" in merged.point
    assert report["differing"]["morph/smile"] >= 2

    # Out-of-range non-zero skin_joint raises ValueError.
    bad_skin = a.replace(point={"skin_joint": np.full((4, 1), 9, dtype=np.uint16)})
    with pytest.raises(ValueError, match="out of range"):
        mesh.combine(a=bad_skin, b=b)

    # Mixing named whole["joints"] with unnamed skin_joint raises ValueError.
    unnamed_skin = c.replace(
        point={
            "skin_joint": np.zeros((4, 1), dtype=np.uint16),
            "skin_weight": np.ones((4, 1), dtype=np.float32),
        }
    )
    with pytest.raises(ValueError, match="unnamed skin_joint"):
        mesh.combine(a=a, b=unnamed_skin)


def test_combine_edges_landmarks_regions_and_whole_metadata() -> None:
    a = _quad_tile(0.0, 0.0, id_base=10).replace(
        edge={
            "point": np.array([[1, 2], [0, 1]], dtype=np.uint32),
            "seam": np.array([False, True], dtype=bool),
            "crease": np.array([1.0, 0.5], dtype=np.float32),
            "tag": np.array([7, 8], dtype=np.int32),
        },
        whole={
            "landmarks": {"tip": {"face": 10, "triangle": 0, "barycentric": [0.5, 0.25, 0.25]}},
            "deliver": True,
            "soft": {"kind": "rigid"},
        },
    )
    b = _quad_tile(1.0, 0.0, id_base=20).replace(
        edge={
            "point": np.array([[3, 0], [1, 2]], dtype=np.uint32),
            "seam": np.array([True, False], dtype=bool),
            "crease": np.array([2.5, 0.0], dtype=np.float32),
            "tag": np.array([9, 3], dtype=np.int32),
        },
        whole={
            "landmarks": {"tip": {"face": 20, "triangle": 1, "barycentric": [0.25, 0.5, 0.25]}},
            "deliver": False,
            "soft": {"kind": "membrane", "tension_n_m": 2.0, "area_n_m": 5.0},
        },
    )
    merged, report = mesh.combine(weld_tolerance_m=1e-5, a=a, b=b)
    # Shared edge (1,2) in a == (3,0) in b deduplicated: seam OR -> True, crease max -> 2.5, tag earliest -> 7 + diff.
    assert len(merged.edge["point"]) == 3
    shared_row = next(i for i, pair in enumerate(merged.edge["point"].tolist()) if pair == [1, 2])
    assert bool(merged.edge["seam"][shared_row]) is True
    assert float(merged.edge["crease"][shared_row]) == pytest.approx(2.5)
    assert int(merged.edge["tag"][shared_row]) == 7
    assert report["differing"]["edge/tag"] == 1

    # Colliding landmarks prefixed and remapped to combined face IDs.
    marks = merged.whole["landmarks"]
    assert set(marks) == {"a.tip", "b.tip"}
    assert marks["a.tip"]["face"] == int(merged.face["id"][0])
    assert marks["b.tip"]["face"] == int(merged.face["id"][1])
    assert len(packing.anchor_rows(merged, marks.values())) == 2

    # Region part tags added. Delivery belongs to each input alone.
    assert merged.face["region/a"].tolist() == [True, False]
    assert merged.face["region/b"].tolist() == [False, True]
    assert "deliver" not in merged.whole
    assert "soft" not in merged.whole
    assert not any("deliver" in w for w in report["warnings"])
    assert any("whole['soft']" in w for w in report["warnings"])

    # Identical soft metadata is preserved.
    b_same_soft = b.replace(whole={"soft": {"kind": "rigid"}})
    same_soft_merged, _ = mesh.combine(weld_tolerance_m=1e-5, a=a, b=b_same_soft)
    assert same_soft_merged.whole["soft"]["kind"] == "rigid"

    # Existing region/{part_name} raises ValueError when tag_parts=True, allowed when tag_parts=False.
    conflict = a.replace(face={"region/a": np.array([True])})
    with pytest.raises(ValueError, match="region/a"):
        mesh.combine(a=conflict, b=b)
    untagged, _ = mesh.combine(tag_parts=False, a=conflict, b=b)
    assert untagged.face["region/a"].tolist() == [True, False]


def test_combine_seam_warnings_and_recipe_integration(tmp_path: Path) -> None:
    a = _quad_tile(0.0, 0.0, id_base=10)
    # Flip winding of b to trigger reversed winding warning on the welded seam.
    b = _quad_tile(1.0, 0.0, id_base=20)
    flipped_b = b.replace(
        corner={
            "point": b.corner["point"][::-1],
            "uv": b.corner["uv"][::-1],
            "normal": -b.corner["normal"][::-1],
        }
    )
    _, bad_rep = mesh.combine(weld_tolerance_m=1e-5, a=a, b=flipped_b)
    assert any("normal angle" in w for w in bad_rep["warnings"])
    assert any("reversed face winding" in w for w in bad_rep["warnings"])

    # Non-mutual NN ambiguity warning: b has two boundary vertices within tolerance of one vertex in a.
    pinched_b = kata.Geometry.polygons(
        [[1.0, 0.0, 0.0], [1.0, 0.005, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        [0, 2, 3, 1, 1, 3, 4],
        [4, 3],
    )
    _, ambig_rep = mesh.combine(weld_tolerance_m=0.01, a=a, b=pinched_b)
    assert any("non-mutual" in w for w in ambig_rep["warnings"])

    # Recipe integration with At/Live + order + save/reopen roundtrip.
    lib = kata.Library(tmp_path / "lib")
    asset_a = lib.add("left", a, kind="geometry", source="test", author="test", license="MIT")
    asset_b = lib.add("right", b, kind="geometry", source="test", author="test", license="MIT")
    ch = (
        kata.Character(lib)
        .apply(source.load, "left", id="load.left", value=asset_a)
        .apply(source.load, "right", id="load.right", value=asset_b)
        .apply(
            mesh.combine,
            "merged",
            id="combine",
            weld_tolerance_m=1e-5,
            order=["left", "right"],
            left=kata.Live("left"),
            right=kata.At("right", "load.right"),
        )
    )
    merged = ch["merged"]
    assert isinstance(merged, kata.Geometry)
    assert len(merged.point["position"]) == 6

    # Editing live `left` triggers recompute of `combine`.
    ch2 = ch.apply(shape.offset, "left", id="nudge", ids=[a.point["id"][0]], delta=[[0.0, 0.0, 0.05]])
    assert "combine" in ch2.receipt.recomputed

    saved = tmp_path / "saved"
    kata.save(ch2, saved)
    shutil.rmtree(saved / "cache")
    reopened = kata.open(saved, lib)
    again = reopened["merged"]
    expected = ch2["merged"]
    assert isinstance(again, kata.Geometry)
    assert isinstance(expected, kata.Geometry)
    np.testing.assert_array_equal(again.point["position"], expected.point["position"])


def test_combine_preserves_directed_curve_trees_and_attributes() -> None:
    from kata.algorithms import curve, rig  # noqa: PLC0415

    # Descending-index directed branched tree: root=4 -> 2 -> (1 -> 3, 0).
    pts_a = np.array(
        [
            [-0.08, 0.5, 0.0],
            [0.08, 0.5, 0.0],
            [0.0, 0.75, 0.0],
            [0.12, 0.25, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    edges_a = np.array([[4, 2], [2, 1], [2, 0], [1, 3]], dtype=np.uint32)
    tree_a = kata.Geometry.polygons(pts_a, []).replace(
        point={
            "curve_width": np.full(len(pts_a), 0.02, dtype=np.float32),
            "curve_thickness": np.full(len(pts_a), 0.005, dtype=np.float32),
            "curve_twist": np.zeros(len(pts_a), dtype=np.float32),
            "curve_normal": np.tile([0.0, 0.0, 1.0], (len(pts_a), 1)).astype(np.float32),
        },
        edge={"point": edges_a, "region/front": np.ones(len(edges_a), dtype=bool)},
        whole={"deliver": False},
    )

    # Second curve constructed as bare faceless Geometry(point=..., edge=...) with descending indices 2->1->0.
    pts_b = np.array(
        [
            [0.3, 0.4, 0.0],
            [0.3, 0.7, 0.0],
            [0.3, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    edges_b = np.array([[2, 1], [1, 0]], dtype=np.uint32)
    tree_b = kata.Geometry(
        point={
            "id": np.arange(3, dtype=np.uint64),
            "position": pts_b,
            "curve_width": np.full(len(pts_b), 0.015, dtype=np.float32),
            "curve_thickness": np.full(len(pts_b), 0.004, dtype=np.float32),
            "curve_twist": np.zeros(len(pts_b), dtype=np.float32),
            "curve_normal": np.tile([0.0, 0.0, 1.0], (len(pts_b), 1)).astype(np.float32),
        },
        edge={"point": edges_b, "region/back": np.ones(len(edges_b), dtype=bool)},
        whole={"deliver": False},
    )

    combined, _ = mesh.combine(order=["a", "b"], tag_parts=False, a=tree_a, b=tree_b)
    assert combined.whole["deliver"] is False
    expected_edges = np.array([[4, 2], [2, 1], [2, 0], [1, 3], [7, 6], [6, 5]], dtype=np.uint32)
    np.testing.assert_array_equal(combined.edge["point"], expected_edges)
    assert combined.edge["region/front"].tolist() == [True, True, True, True, False, False]
    assert combined.edge["region/back"].tolist() == [False, False, False, False, True, True]

    # Downstream directed-tree consumers (curve_resample and cluster_chains) accept the combined tree cleanly.
    resampled, _ = curve.curve_resample(combined, count=5)
    assert len(resampled.edge["point"]) > 0
    skel = rig.append_chains(chains=[[("root", [0.0, 1.0, 0.0])]])
    _, cl_rep = rig.cluster_chains(
        combined, skel, parent="root", chains={"fringe": {"strands": "front"}, "tail": {"strands": "back"}}
    )
    assert {name: row["strands"] for name, row in cl_rep["chains"].items()} == {
        "fringe": ["front"],
        "tail": ["back"],
    }


def test_combine_offsets_colliding_discrete_group_ids_and_preserves_minus_one_sentinel() -> None:
    def _curve_part(x_off: float, groups: list[int], structs: list[int] | None) -> kata.Geometry:
        pts = np.array(
            [[x_off, 1.0 - 0.1 * i, 0.0] for i in range(len(groups))],
            dtype=np.float32,
        )
        edges = np.array([[i, i + 1] for i in range(0, len(groups) - 1, 2)], dtype=np.uint32)
        pt_cols: dict[str, Any] = {
            "id": np.arange(len(groups), dtype=np.uint64),
            "position": pts,
        }
        edge_cols: dict[str, Any] = {"point": edges}
        if structs is not None:
            pt_cols["curve_group"] = np.array(groups, dtype=np.int32)
            pt_cols["curve_structure"] = np.array(structs, dtype=np.int32)
            edge_cols["curve_group"] = np.array(groups[::2], dtype=np.int32)
        return kata.Geometry(point=pt_cols, edge=edge_cols, whole={"deliver": False})

    # 1. Left & right braids both start at curve_structure=0 and curve_group={0, 1}: combine offsets them disjointly.
    braid_l = _curve_part(-0.1, [0, 0, 1, 1], [0, 0, 0, 0])
    braid_r = _curve_part(0.1, [0, 0, 1, 1], [0, 0, 0, 0])
    both, _ = mesh.combine(order=["left", "right"], left=braid_l, right=braid_r)
    assert both.point["curve_structure"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert both.point["curve_group"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    # Point and edge columns share the exact same per-part offset.
    assert both.edge["curve_group"].tolist() == [0, 1, 2, 3]

    # 2. Part lacking curve_structure/curve_group gets -1 sentinel (never zero-filled into structure 0!).
    bangs = _curve_part(0.0, [0, 0], None)
    mixed, _ = mesh.combine(order=["bangs", "braid"], bangs=bangs, braid=braid_l)
    assert mixed.point["curve_structure"].tolist() == [-1, -1, 0, 0, 0, 0]
    assert mixed.point["curve_group"].tolist() == [-1, -1, 0, 0, 1, 1]
    assert mixed.edge["curve_group"].tolist() == [-1, 0, 1]

    # 3. Distinct user-assigned IDs with no collision stay untouched.
    part_a = _curve_part(-0.2, [10, 10], [10, 10])
    part_b = _curve_part(0.2, [20, 20], [20, 20])
    disjoint, _ = mesh.combine(order=["a", "b"], a=part_a, b=part_b)
    assert disjoint.point["curve_structure"].tolist() == [10, 10, 20, 20]
    assert disjoint.point["curve_group"].tolist() == [10, 10, 20, 20]

    # 4. curve_member and curve_bundle_role fill -1 when absent, and are NOT offset when both parts carry them.
    braid_a = braid_l.replace(
        point={
            "curve_member": np.array([0, 0, 1, 1], dtype=np.int32),
            "curve_bundle_role": np.array([0, 1, 2, 1], dtype=np.int32),
        },
        edge={
            "curve_member": np.array([0, 1], dtype=np.int32),
            "curve_bundle_role": np.array([0, 2], dtype=np.int32),
        },
    )
    braid_b = braid_r.replace(
        point={
            "curve_member": np.array([0, 0, 1, 1], dtype=np.int32),
            "curve_bundle_role": np.array([0, 1, 2, 1], dtype=np.int32),
        },
        edge={
            "curve_member": np.array([0, 1], dtype=np.int32),
            "curve_bundle_role": np.array([0, 2], dtype=np.int32),
        },
    )
    braid_and_bangs, _ = mesh.combine(order=["bangs", "braid"], bangs=bangs, braid=braid_a)
    assert braid_and_bangs.point["curve_member"].tolist() == [-1, -1, 0, 0, 1, 1]
    assert braid_and_bangs.point["curve_bundle_role"].tolist() == [-1, -1, 0, 1, 2, 1]
    assert braid_and_bangs.edge["curve_member"].tolist() == [-1, 0, 1]
    assert braid_and_bangs.edge["curve_bundle_role"].tolist() == [-1, 0, 2]

    two_braids, _ = mesh.combine(order=["left", "right"], left=braid_a, right=braid_b)
    assert two_braids.point["curve_structure"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert two_braids.point["curve_member"].tolist() == [0, 0, 1, 1, 0, 0, 1, 1]
    assert two_braids.point["curve_bundle_role"].tolist() == [0, 1, 2, 1, 0, 1, 2, 1]
    assert two_braids.edge["curve_member"].tolist() == [0, 1, 0, 1]
    assert two_braids.edge["curve_bundle_role"].tolist() == [0, 2, 0, 2]


def test_combine_faceless_curves_tags_edge_regions_for_layer_order() -> None:
    # P2-3: mesh.combine(..., tag_parts=True) on faceless edge curves writes edge["region/<part>"]
    # so combined curve tiers feed directly into curve_resolve_overlap(layer_order=[...]).
    from kata.algorithms import curve  # noqa: PLC0415

    n = 5
    ys = np.linspace(0.4, 0.0, n, dtype=np.float32)

    def _tier(z: float) -> kata.Geometry:
        pts = np.column_stack([np.zeros(n, dtype=np.float32), ys, np.full(n, z, dtype=np.float32)])
        return kata.Geometry.polygons(pts, []).replace(
            point={
                "curve_width": np.full(n, 0.02, dtype=np.float32),
                "curve_thickness": np.full(n, 0.006, dtype=np.float32),
                "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
            },
            edge={"point": np.asarray([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)},
            whole={"deliver": False},
        )

    combined, _ = mesh.combine(outer=_tier(0.01), inner=_tier(0.009), tag_parts=True)
    assert "region/outer" in combined.edge
    assert "region/inner" in combined.edge
    assert int(combined.edge["region/outer"].sum()) == n - 1
    assert int(combined.edge["region/inner"].sum()) == n - 1
    assert not bool((combined.edge["region/outer"] & combined.edge["region/inner"]).any())

    resolved, rep = curve.curve_resolve_overlap(
        combined,
        layer_order=["outer", "inner"],
        min_clearance_m=0.002,
        pin_root=False,
    )
    assert rep["converged"] is True
    assert rep["overlaps_after"] == 0
    assert len(resolved.edge["point"]) == 2 * (n - 1)


def test_combine_mixed_shading_normals_tangents_outline_ao_and_skin_never_zero_fills() -> None:
    from kata.algorithms import rig, skin  # noqa: PLC0415

    part_a = _quad_tile(0.0, 0.0, id_base=10).replace(
        point={
            "outline_normal": np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32),
            "ao": np.full(4, 0.5, dtype=np.float32),
            "skin_joint": np.zeros((4, 2), dtype=np.uint16),
            "skin_weight": np.tile([0.7, 0.3], (4, 1)).astype(np.float32),
        },
        corner={
            "shading_normal": np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32),
            "tangent": np.tile([1.0, 0.0, 0.0, 1.0], (4, 1)).astype(np.float32),
        },
        whole={"joints": ["root", "tip"]},
    )
    # Part B has UV + normal, but lacks shading_normal, tangent, outline_normal, ao, and skin weights.
    part_b = _quad_tile(2.0, 0.0, id_base=20)
    # Part C is bare (no UV, no normal, none of the mixed attributes).
    part_c = kata.Geometry.polygons(
        [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 1.0, 0.0], [4.0, 1.0, 0.0]],
        [[0, 1, 2, 3]],
        4,
        point_ids=[30, 31, 32, 33],
        face_ids=[30],
    )

    merged, report = mesh.combine(order=["a", "b", "c"], a=part_a, b=part_b, c=part_c)

    # shading_normal & outline_normal fall back to unit geometric normals, never [0, 0, 0].
    np.testing.assert_allclose(np.linalg.norm(merged.corner["shading_normal"], axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(merged.corner["shading_normal"][4:], np.tile([0.0, 0.0, 1.0], (8, 1)), atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(merged.point["outline_normal"], axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(merged.point["outline_normal"][4:], np.tile([0.0, 0.0, 1.0], (8, 1)), atol=1e-5)

    # ao falls back to 1.0 (unoccluded), never 0.0.
    np.testing.assert_allclose(merged.point["ao"][:4], 0.5, atol=1e-6)
    np.testing.assert_allclose(merged.point["ao"][4:], 1.0, atol=1e-6)

    # tangent synthesizes UV tangents for B and clean unit tangents for bare C, never [0, 0, 0, 0].
    tan = merged.corner["tangent"]
    assert tan.shape == (12, 4)
    np.testing.assert_allclose(np.linalg.norm(tan[:, :3], axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.abs(tan[:, 3]), 1.0, atol=1e-6)
    np.testing.assert_allclose(tan[4:8, :3], np.tile([1.0, 0.0, 0.0], (4, 1)), atol=1e-5)
    np.testing.assert_allclose(tan[4:8, 3], 1.0, atol=1e-6)
    np.testing.assert_allclose(tan[8:, :3], np.tile([1.0, 0.0, 0.0], (4, 1)), atol=1e-5)
    np.testing.assert_allclose(tan[8:, 3], 1.0, atol=1e-6)

    # Unskinned parts bind to joint 0 with weight 1.0 so pose_skin never collapses them to the origin.
    np.testing.assert_allclose(merged.point["skin_weight"].sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(merged.point["skin_joint"][4:, 0], 0)
    np.testing.assert_allclose(merged.point["skin_weight"][4:, 0], 1.0, atol=1e-6)
    skel = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0]), ("tip", [0.0, 1.0, 0.0])]])
    posed = skin.pose_skin(merged, skel)
    np.testing.assert_allclose(posed.point["position"], merged.point["position"], atol=1e-5)

    for token in ("shading_normal", "outline_normal", "point['ao']", "corner['tangent']", "no skin weights"):
        assert any(token in w for w in report["warnings"]), (token, report["warnings"])


def test_opposite_curve_edges_keep_their_own_rows() -> None:
    line = kata.Geometry.polygons([[0, 0, 0], [0, 1, 0]], []).replace(
        edge={"point": [[1, 0], [0, 1]], "curve_member": [4, 9]}
    )
    combined, _ = mesh.combine(a=line, b=line)
    assert combined.edge["point"].tolist() == [[1, 0], [0, 1], [3, 2], [2, 3]]
    assert combined.edge["curve_member"].tolist() == [4, 9, 4, 9]


@pytest.mark.parametrize("tag_parts", [True, False])
@pytest.mark.parametrize("cards", [True, False])
def test_inherited_tag_cannot_hide_an_authored_region(*, tag_parts: bool, cards: bool) -> None:
    def part(name: str) -> kata.Geometry:
        guide = hair.hair_guides(guides={name: {"points": [[0, 1, 0], [0, 0, 0]]}})
        result: kata.Geometry = hair.hair_cards(guide)[0] if cards else guide
        return result

    group, _ = mesh.combine(tail_piece=part("tail0"), top=part("cap"))
    with pytest.raises(ValueError, match="tail_piece"):
        mesh.combine(first=group, second=part("tail_piece"), tag_parts=tag_parts)


def test_weld_disjoint_uv_islands_check_each_side_and_keep_shared_edge_diagnostics() -> None:
    left, right = _quad_tile(0, 0), _quad_tile(1, 0, id_base=50)
    left = left.replace(corner={"uv": left.corner["uv"] * [1, -1]})
    rotated = right.replace(corner={"uv": [3, 1] - left.corner["uv"]})
    _, report = mesh.combine(weld_tolerance_m=1e-5, validate_seams=True, left=left, right=rotated)
    assert report["warnings"] == []
    seam = report["seams"][0]
    assert seam["uv_classification"] == "disjoint_uv_islands"
    assert seam["uv_oriented"]
    assert seam["uv_gap"] > 1
    partial = mesh.seam_check(left, rotated, partial=True)
    assert partial["compatible"]
    assert partial["uv_classification"] == "disjoint_uv_islands"

    for a, b in [(left, rotated), (rotated, left)]:
        bad = b.corner["uv"].copy()
        bad[:, 1] *= -1
        _, flipped = mesh.combine(weld_tolerance_m=1e-5, a=a, b=b.replace(corner={"uv": bad}))
        assert any("flipped" in warning for warning in flipped["warnings"])
        assert not any("orientation disagrees" in warning for warning in flipped["warnings"])

    # A very short shared UV edge is reversed while both faces still have positive winding.
    small = left.replace(corner={"uv": left.corner["uv"] * [1, 1e-6]})
    reversed_uv = right.replace(corner={"uv": [1, -1e-6] - small.corner["uv"]})
    _, shared = mesh.combine(weld_tolerance_m=1e-5, a=small, b=reversed_uv)
    assert shared["seams"][0]["uv_classification"] == "shared_uv_island"
    assert any("UV orientation disagrees along seam" in warning for warning in shared["warnings"])

    marked = small.replace(edge={"point": [[2, 1]], "seam": [True]})
    _, cut = mesh.combine(weld_tolerance_m=1e-5, a=marked, b=reversed_uv)
    assert cut["warnings"] == []
    assert cut["seams"][0]["uv_classification"] == "disjoint_uv_islands"
