"""Sculpt brushes, soft selection, surface-frame hand offsets, topology fallbacks, orphans and partial holds."""

from __future__ import annotations

import shutil
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import connect, sculpt, shape, simulate, source
from kata.core import packing
from kata.kernels import geometry as geom_kernel
from kata.kernels import native
from tests.core import toy

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import ArrayLike


def _patch() -> kata.Geometry:
    # Unused twin row 0, a split seam across rows (2,4) and (3,6), and a nearby disconnected triangle (7,8,9).
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.01],
            [1.0, 0.0, 0.01],
            [0.0, 1.0, 0.01],
        ],
        dtype=np.float32,
    )
    tris = [[1, 2, 3], [6, 4, 5], [7, 8, 9]]
    pids = np.arange(100, 110, dtype=np.uint64)
    fids = np.arange(200, 203, dtype=np.uint64)
    near = np.array([True, False, False], dtype=bool)
    morph = np.tile(np.array([0.1, 0.0, 0.0], dtype=np.float32), (len(points), 1))
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (9, 1))
    return kata.Geometry.polygons(points, tris, 3, point_ids=pids, face_ids=fids).replace(
        point={"morph/slide": morph},
        corner={"normal": normals},
        face={"region/near": near},
        whole={"landmarks": {"tip": {"face": 200, "triangle": 0, "barycentric": [1.0, 0.0, 0.0]}}},
    )


def _grid(side: int = 3, *, point_ids: ArrayLike | None = None, face_ids: ArrayLike | None = None) -> kata.Geometry:
    pts = np.array([[0.1 * (i % side), 0.1 * (i // side), 0.0] for i in range(side * side)], dtype=np.float32)
    tris = []
    for y in range(side - 1):
        for x in range(side - 1):
            a = y * side + x
            tris.extend([[a, a + 1, a + side + 1], [a, a + side + 1, a + side]])
    return kata.Geometry.polygons(
        pts,
        tris,
        3,
        point_ids=np.arange(10, 10 + side * side, dtype=np.uint64) if point_ids is None else point_ids,
        face_ids=np.arange(100, 100 + len(tris), dtype=np.uint64) if face_ids is None else face_ids,
    )


def _dense_weights(geometry: kata.Geometry, selected: dict[str, Any]) -> np.ndarray:
    out = np.zeros(len(geometry.point["id"]), dtype=np.float32)
    rows = {int(pid): row for row, pid in enumerate(geometry.point["id"])}
    for pid, w in zip(selected["ids"], selected["weights"], strict=True):
        out[rows[int(pid)]] = float(w)
    return out


def _tetra() -> kata.Geometry:
    corners = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    tris = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    return kata.Geometry.polygons(corners, tris, 3, point_ids=[10, 11, 12, 13], face_ids=[20, 21, 22, 23])


def test_registration_splits_steps_from_read_only_queries() -> None:
    assert {kata.spec(name)["kind"] for name in ("sculpt", "stroke", "hold_points", "offset")} == {"step"}
    assert {kata.spec(name)["kind"] for name in ("soft_select", "capture_offset")} == {"query"}
    assert kata.spec("stroke")["kind"] == "step"
    assert kata.spec("sculpt.stroke")["id"] == "stroke"


def test_soft_select_handles_seams_islands_mirror_and_pin() -> None:
    g = _patch()
    sel = sculpt.soft_select(g, region="near", extent=2.0)
    np.testing.assert_allclose(_dense_weights(g, sel), [0, 1, 1, 1, 1, 0.5, 1, 0, 0, 0])

    # Pin protects region/near vertices, supports scale and attribute-based persistent pin.
    locked = sculpt.soft_select(g, region="near", extent=2.0, pin={"region": "near"})
    np.testing.assert_allclose(_dense_weights(g, locked), [0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0])
    half_locked = sculpt.soft_select(g, region="near", extent=2.0, pin={"region": "near", "scale": 0.5})
    np.testing.assert_allclose(_dense_weights(g, half_locked)[1:7], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

    pin_attr = np.zeros(len(g.point["id"]), dtype=np.float32)
    pin_attr[[1, 2, 3, 4, 6]] = 1.0
    attr_locked = sculpt.soft_select(g.replace(point={"stiffness": pin_attr}), region="near", extent=2.0)
    np.testing.assert_allclose(_dense_weights(g, attr_locked), [0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0])

    # Geodesic selection stays on the picked island; straight-line distance reaches across.
    anchor = {"face": 2, "barycentric": [0.7, 0.2, 0.1]}
    iso = _dense_weights(g, sculpt.soft_select(g, anchor=anchor, extent=2.0))
    assert not iso[:7].any()
    assert iso[7] > iso[8] > 0
    through = _dense_weights(g, sculpt.soft_select(g, anchor=anchor, extent=2.0, geodesic=False))
    assert through[1] > 0

    # Mirrored geodesic hit stays on the reflected surface rather than a nearer hidden sheet.
    front = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    hidden = np.array([[-1.25, 0.25, -0.01], [-1.4, 0.25, -0.01], [-1.25, 0.4, -0.01]], dtype=np.float32)
    sheets = kata.Geometry.polygons(np.vstack([front, front * [-1, 1, 1], hidden]), [[0, 1, 2], [3, 5, 4], [6, 8, 7]])
    mirrored = _dense_weights(
        sheets,
        sculpt.soft_select(sheets, anchor={"face": 0, "barycentric": [0.5, 0.25, 0.25]}, extent=1.0, mirror=True),
    )
    assert (mirrored[:3] > 0).all()
    np.testing.assert_array_equal(mirrored[:3], mirrored[3:6])
    assert not mirrored[6:].any()

    # Invalid inputs explain why.
    with pytest.raises(ValueError, match="unknown face ID"):
        sculpt.soft_select(g, faces=[99])
    with pytest.raises(ValueError, match="barycentric"):
        sculpt.soft_select(g, anchor={"face": 12, "barycentric": [1, 0, 0]}, extent=0.1)
    with pytest.raises(ValueError, match="ordered"):
        sculpt.soft_select(g, at=[0, 0, 0], extent=1.0, falloff=[1.0, 0.0])


def test_sculpt_brushes_mirror_pin_and_folds() -> None:
    # Grab with pin protection.
    g = _patch()
    sel = sculpt.soft_select(g, region="near", extent=2.0)
    pin_sel = sculpt.soft_select(g, faces=[200])
    lifted, report = sculpt.sculpt(g, brush={"grab": [0, 0, 0.125]}, weights=sel, pin=pin_sel)
    assert report["moved"] == 1
    assert report["max_m"] == pytest.approx(0.0625)
    assert lifted.point["position"][5, 2] == pytest.approx(0.0625)
    assert lifted.point["position"][1, 2] == 0.0

    # Inflate along geometric normals.
    puffed, puff_report = sculpt.sculpt(g, brush={"inflate": 0.025}, selection={"faces": [202]})
    assert puff_report["moved"] == 3
    np.testing.assert_allclose(puffed.point["position"][7:, 2], 0.035, atol=1e-6)

    # Mirror grab blends overlaps across X=0.
    sym = kata.Geometry.polygons([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        whole={"landmarks": {"right": {"face": 0, "triangle": 0, "barycentric": [0.0, 1.0, 0.0]}}}
    )
    moved_sym, _ = sculpt.sculpt(
        sym,
        brush={"grab": [0.125, 0, 0.125]},
        selection={"landmark": "right", "extent": 1.5, "falloff": [1.0, 1.1], "mirror": True},
    )
    np.testing.assert_allclose(
        moved_sym.point["position"] - sym.point["position"],
        [[-0.125, 0, 0.125], [0.125, 0, 0.125], [0, 0, 0.125]],
        atol=1e-6,
    )

    # Smooth and flatten reduce a central bump and leave distant vertices untouched.
    bump = _grid(5)
    pos = bump.point["position"].copy()
    pos[12, 2] = 0.05
    bump = bump.replace(point={"position": pos})
    sel_bump = sculpt.soft_select(bump, at=pos[12], extent=0.15)
    w_bump = _dense_weights(bump, sel_bump)
    smoothed, smooth_rep = sculpt.sculpt(bump, brush={"smooth": {"iterations": 5, "strength": 0.5}}, weights=sel_bump)
    flattened, flat_rep = sculpt.sculpt(bump, brush={"flatten": {}}, weights=sel_bump)
    assert 0.0 < smoothed.point["position"][12, 2] < 0.05
    assert 0.0 < flattened.point["position"][12, 2] < 0.05
    for out, rep in [(smoothed, smooth_rep), (flattened, flat_rep)]:
        assert rep["folds"]["inverted"] == 0
        np.testing.assert_array_equal(out.point["position"][w_bump == 0], bump.point["position"][w_bump == 0])

    # Empty selection warns without moving; large fold reports inverted triangles and warns.
    blank, blank_rep = sculpt.sculpt(g, brush={"grab": [0, 0, 0.1]}, selection={"at": [0, 0, 2], "extent": 0.1})
    assert blank is g
    assert blank_rep["moved"] == 0
    assert blank_rep["warnings"]

    folded, fold_rep = sculpt.sculpt(g, brush={"grab": [2, 0, 0]}, selection={"landmark": "tip", "extent": 0.1})
    assert folded.point["position"][1, 0] == pytest.approx(2.0)
    assert fold_rep["folds"]["inverted"] > 0
    assert any("inverted" in w for w in fold_rep["warnings"])


def test_sculpt_moves_soft_rest_and_detects_morph_folds() -> None:
    # Soft body at rest updates `rest` with `position`.
    soft = simulate.soften(_tetra(), material={"kind": "solid", "mu_pa": 800.0, "kappa_pa": 2400.0})
    pushed, rep = sculpt.sculpt(soft, brush={"inflate": 0.05}, selection={})
    np.testing.assert_array_equal(pushed.point["rest"], pushed.point["position"])
    assert "rest_turned_from_pose" not in rep

    # Soft body posed by 90 deg about Z turns a +Y sculpt back into +X in rest coordinates.
    rot_z = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    posed = shape.transform(soft, matrix=rot_z)
    edited, posed_rep = sculpt.sculpt(posed, brush={"grab": [0, 0.1, 0]}, selection={})
    assert posed_rep["rest_turned_from_pose"] is True
    np.testing.assert_allclose(edited.point["rest"] - soft.point["rest"], np.tile([0.1, 0, 0], (4, 1)), atol=1e-5)

    # Fold on a morph target is caught even when rest stays uninverted (area > squashed threshold before edit).
    tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        point={"morph/lift": np.array([[0, 0, 0], [0, 0, 0], [0, -0.7, 0]], dtype=np.float32)}
    )
    # Vertex transport keeps morph delta fixed while moving vertex 2 down in Y, inverting the morph triangle.
    _, m_rep = sculpt.sculpt(
        tri,
        brush={"grab": [0, -0.4, 0]},
        selection={"at": [0, 1, 0], "extent": 0.2},
        transport="vertex",
    )
    assert m_rep["folds"]["inverted"] == 1
    assert "lift" in m_rep["folds"]["faces"]


@pytest.mark.parametrize(
    ("element", "name", "width"),
    [
        ("corner", "normal", 3),
        ("corner", "shading_normal", 3),
        ("corner", "tangent", 4),
        ("point", "normal", 3),
        ("point", "outline_normal", 3),
        ("point", "curve_normal", 3),
        ("point", "tangent", 4),
        ("point", "morph/a", 3),
    ],
)
def test_a_direction_alone_turns_the_same_under_sculpt_and_offset(element: str, name: str, width: int) -> None:
    grid = _grid(5)
    count = len(grid.point["id"] if element == "point" else grid.corner["point"])
    column = np.tile(np.array([0.6, 0.0, 0.8, -1.0], dtype=np.float32)[:width], (count, 1))
    given = grid.replace(**{element: {name: column}})
    soft = {"at": [0.2, 0.2, 0.0], "extent": 0.15}
    sculpted, _ = sculpt.sculpt(given, brush={"grab": [0.0, 0.0, 0.1]}, selection=soft)
    shift = sculpted.point["position"] - given.point["position"]
    moved, _ = shape.offset(given, ids=given.point["id"], delta=shift, frame="world", transport="surface")
    turned = getattr(sculpted, element)[name]
    if name != "morph/a":
        assert not np.allclose(turned, column, atol=1e-2)
    np.testing.assert_allclose(turned, getattr(moved, element)[name], atol=1e-6)


@pytest.mark.parametrize("columns", [{}, {"corner": {"normal": np.tile([[0.0, 0.0, 1.0]], (32 * 3, 1))}}])
def test_a_local_edit_leaves_the_centre_of_a_hinge_in_place(columns: dict[str, Any]) -> None:
    centre = np.array([0.2, 0.2, -0.3])
    grid = _grid(5)
    hinge = centre - grid.point["position"]
    hinge[:10] = 0.0
    given = grid.replace(point={"hinge": hinge}, **columns)
    soft = {"at": [0.2, 0.2, 0.0], "extent": 0.25}
    sculpted, _ = sculpt.sculpt(given, brush={"grab": [0.02, 0.0, 0.1]}, selection=soft)
    stroked, _ = sculpt.stroke(given, curve=[[0.0, 0.2, 0.0], [0.4, 0.2, 0.0]], radius_m=0.25, depth_m=0.05)
    shift = sculpted.point["position"] - given.point["position"]
    offset, _ = shape.offset(given, ids=given.point["id"], delta=shift, frame="world")
    faired, _ = shape.fair(sculpted, radius_m=0.1, boundary="free")
    held, _ = sculpt.hold_points(sculpted, given, ids=[22])
    for out in (sculpted, stroked, offset, faired, held):
        assert not np.allclose(out.point["position"][10:], given.point["position"][10:], atol=1e-3)
        np.testing.assert_allclose(out.point["position"][10:] + out.point["hinge"][10:], [centre] * 15, atol=1e-6)
        np.testing.assert_array_equal(out.point["hinge"][:10], 0.0)


@pytest.mark.parametrize("edit", ["offset", "place"])
def test_directions_on_a_line_turn_with_it(edit: str) -> None:
    turn = np.array([[0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]])
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    normal, tangent = np.array([[0.0, 0.6, 0.8]] * 3), np.array([[1.0, 0.0, 0.0]] * 3)
    line = kata.Geometry(
        point={
            "id": [0, 1, 2],
            "position": points,
            "curve_normal": normal,
            "tangent": np.column_stack([tangent, [-1.0] * 3]),
            "morph/a": normal * 0.1,
        },
        edge={"point": [[0, 1], [1, 2]]},
    )
    if edit == "offset":
        out, _ = shape.offset(line, ids=[0, 1, 2], delta=points @ turn.T - points, frame="world")
    else:
        out, _ = shape.place(line, kata.Data({}, {"id": np.arange(3, dtype=np.uint64), "position": points @ turn.T}))
    np.testing.assert_allclose(out.point["position"], points @ turn.T, atol=1e-6)
    np.testing.assert_allclose(out.point["curve_normal"], normal @ turn.T, atol=1e-6)
    np.testing.assert_allclose(out.point["tangent"], np.column_stack([tangent @ turn.T, [-1.0] * 3]), atol=1e-6)
    np.testing.assert_allclose(out.point["morph/a"], normal @ turn.T * 0.1, atol=1e-6)


def test_sculpt_keeps_rows_that_share_an_id() -> None:
    grid = _grid()
    ids = np.array([0, 0, *range(2, len(grid.point["id"]))], dtype=np.uint64)
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(grid.corner["point"]), 1))
    out, _ = sculpt.sculpt(grid.replace(point={"id": ids}, corner={"normal": normals}), brush={"grab": [0.0, 0.0, 0.1]})
    np.testing.assert_allclose(out.point["position"], grid.point["position"] + [[0.0, 0.0, 0.1]], atol=1e-6)
    np.testing.assert_array_equal(out.point["id"], ids)


def test_sculpt_moves_a_weighted_loose_point_whether_or_not_the_mesh_has_normals() -> None:
    plain = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.5, 0.5, 0]], [0, 1, 2])
    for given in (plain, plain.replace(corner={"normal": [[0, 0, 1]] * 3})):
        out, _ = sculpt.sculpt(given, brush={"grab": [0, 0, 0.5]}, weights={"ids": [3], "weights": [1.0]})
        assert out.point["position"][:, 2].tolist() == [0.0, 0.0, 0.0, 0.5]


def test_offset_turns_with_surface_frame_falls_back_to_polygon_and_recovers_orphans() -> None:
    base = _grid(3)
    moved_pos = base.point["position"].copy()
    moved_pos[4] += np.array([0.01, 0.0, 0.005], dtype=np.float32)
    hand = base.replace(point={"position": moved_pos})
    captured = shape.capture_offset(base, hand)
    assert captured["ids"].tolist() == [14]

    # Exact replay on unchanged base reproduces hand edit.
    replayed, rep0 = shape.offset(base, **captured)
    np.testing.assert_allclose(replayed.point["position"], moved_pos, atol=1e-7)
    assert (rep0["moved"], rep0["missing"], rep0["orphans"]) == (1, [], [])

    # Rotate 90 degrees about Z (in-plane rotation about the surface normal): the tangent delta MUST turn with it.
    rot_z = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    turned = shape.transform(base, matrix=rot_z)
    on_turned, rep1 = shape.offset(turned, **captured)
    expected = turned.point["position"][4] + np.array([0.0, 0.01, 0.005], dtype=np.float32)
    np.testing.assert_allclose(on_turned.point["position"][4], expected, atol=1e-6)
    assert rep1["moved"] == 1

    # Topology change: center point ID 14 is replaced by 99, while its polygon face IDs remain -> polygon fallback.
    renamed_pids = base.point["id"].copy()
    renamed_pids[4] = 99
    relabeled = _grid(3, point_ids=renamed_pids, face_ids=base.face["id"])
    carried, rep2 = shape.offset(relabeled, **captured)
    assert rep2["transported"] == [{"id": 14, "to": [99]}]
    assert rep2["orphans"] == []
    np.testing.assert_allclose(
        carried.point["position"][4], relabeled.point["position"][4] + np.array([0.01, 0.0, 0.005]), atol=1e-6
    )

    # Polygon fallback after a 90-degree in-plane rotation preserves full 3D tangent + normal direction.
    turned_relabeled = shape.transform(relabeled, matrix=rot_z)
    carried_turned, rep2b = shape.offset(turned_relabeled, **captured)
    assert rep2b["transported"] == [{"id": 14, "to": [99]}]
    assert rep2b["orphans"] == []
    np.testing.assert_allclose(
        carried_turned.point["position"][4],
        turned_relabeled.point["position"][4] + np.array([0.0, 0.01, 0.005]),
        atol=1e-6,
    )

    # Both point ID and polygon face IDs gone -> orphan in report + warning, mesh left untouched.
    lost_grid = _grid(3, point_ids=renamed_pids, face_ids=base.face["id"] + 1000)
    untouched, rep3 = shape.offset(lost_grid, **captured)
    assert untouched is lost_grid
    assert len(rep3["orphans"]) == 1
    assert rep3["orphans"][0]["id"] == 14
    assert rep3["orphans"][0]["reason"] == "point and polygon gone"
    assert rep3["missing"] == [14]
    assert any("orphan" in w for w in rep3["warnings"])

    # Restore original topology -> orphan clears and edit comes back identically.
    restored, rep4 = shape.offset(base, **captured)
    assert rep4["orphans"] == []
    np.testing.assert_allclose(restored.point["position"], moved_pos, atol=1e-7)


def test_hold_points_freezes_subset_across_upstream_edits_and_reports_seam(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    base = simulate.soften(_grid(3), material={"kind": "membrane", "tension_n_m": 10.0, "area_n_m": 20.0})
    region_mask = np.zeros(len(base.face["size"]), dtype=bool)
    region_mask[0] = True
    base = base.replace(face={"region/corner": region_mask})
    asset = lib.add("plate", base, kind="geometry", **toy.ABOUT)

    c = kata.Character(lib).apply(source.load, "plate", id="load", value=asset)
    c = c.apply(sculpt.sculpt, "plate", id="lift", brush={"grab": [0, 0, 0.01]})
    c = c.apply(sculpt.sculpt, "plate", id="extra", brush={"grab": [0, 0, 0.0]})
    c = c.apply(sculpt.hold_points, "plate", id="lock", reference=kata.At("plate", "lift"), ids=[10])
    # Revise extra from 0 to +0.04: point 10 stays at lift's z=0.01 (position and rest), neighbors move to z=0.05.
    revised = c.revise("extra", brush={"grab": [0, 0, 0.04]})
    plate = revised["plate"]
    assert isinstance(plate, kata.Geometry)
    assert plate.point["position"][0, 2] == pytest.approx(0.01)
    assert plate.point["rest"][0, 2] == pytest.approx(0.01)
    assert plate.point["position"][8, 2] == pytest.approx(0.05)
    assert plate.point["rest"][8, 2] == pytest.approx(0.05)
    frozen = revised.receipt.reports["lock"]["frozen"]
    assert (frozen["requested"], frozen["held"], frozen["missing"]) == (1, 1, [])
    assert frozen["seam_m"] == pytest.approx(0.04, abs=1e-6)

    # Removing the hold step lets all points follow the upstream edit.
    thawed = revised.remove("lock")["plate"]
    assert isinstance(thawed, kata.Geometry)
    assert thawed.point["position"][0, 2] == pytest.approx(0.05)

    # Region-based hold freezes every vertex of the region against an earlier step (`load` at z=0).
    by_region = c.apply(
        sculpt.hold_points, "plate", id="lock_region", reference=kata.At("plate", "load"), region="corner"
    )
    by_region = by_region.revise("lift", brush={"grab": [0, 0, 0.04]})
    reg_plate = by_region["plate"]
    assert isinstance(reg_plate, kata.Geometry)
    assert reg_plate.point["position"][[0, 1, 4], 2].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert reg_plate.point["position"][8, 2] == pytest.approx(0.04)

    _, miss_rep = sculpt.hold_points(base, base, ids=[10, 9999])
    assert miss_rep["frozen"]["missing"] == [9999]
    assert miss_rep["warnings"]


def test_end_to_end_sculpt_offset_and_hold_survive_support_revision_and_rebuild(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    bone = lib.add("bone", _grid(2), kind="geometry", **toy.ABOUT)
    skin_geom = _grid(3).replace(
        point={"position": _grid(3).point["position"] + np.array([0, 0, 0.01], dtype=np.float32)}
    )
    skin = lib.add("skin", skin_geom, kind="geometry", **toy.ABOUT)

    c = (
        kata.Character(lib)
        .apply(source.load, "bone", id="bone", value=bone)
        .apply(source.load, "skin", id="skin", value=skin)
        .apply(connect.bind, "bind/skin", id="bind", driven="skin", bone="bone")
        .apply(connect.follow, "skin", id="follow", binding=kata.At("bind/skin", "bind"), bone="bone")
    )
    # Frozen soft-selection sculpt + captured hand offset + partial point hold, zero orchestration changes.
    current_skin = c["skin"]
    assert isinstance(current_skin, kata.Geometry)
    sel = sculpt.soft_select(current_skin, at=[0.1, 0.1, 0.01], extent=0.05)
    c = c.apply(sculpt.sculpt, "skin", id="bulge", brush={"inflate": 0.005}, weights=sel)

    after_bulge = c["skin"]
    assert isinstance(after_bulge, kata.Geometry)
    nudged = after_bulge.point["position"].copy()
    nudged[8] += np.array([0.002, 0.0, 0.003], dtype=np.float32)
    captured = shape.capture_offset(after_bulge, after_bulge.replace(point={"position": nudged}))
    c = c.apply(shape.offset, "skin", id="hand", **captured)
    c = c.apply(sculpt.hold_points, "skin", id="pin_corner", reference=kata.At("skin", "hand"), ids=[10])

    # Rotate the bone 90 degrees about Z; skin follows, sculpt and hand offset turn with it, corner 10 stays pinned.
    rot_z = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    moved = c.apply(shape.transform, "bone", id="turn", matrix=rot_z)
    assert moved.receipt.recomputed == ("turn", "follow", "bulge", "hand", "pin_corner")
    out = moved["skin"]
    assert isinstance(out, kata.Geometry)
    np.testing.assert_allclose(out.point["position"][0], c["skin"].point["position"][0], atol=1e-6)  # type: ignore[union-attr]
    # Center point (row 4) got +0.005 along Z from bulge; corner 8 got turned hand offset [0, +0.002, +0.003].
    assert out.point["position"][4, 2] == pytest.approx(0.015, abs=1e-5)
    assert out.point["position"][8, 2] == pytest.approx(0.013, abs=1e-5)

    # Native save, open with cache, and cold rebuild without cache give identical geometry.
    saved = tmp_path / "saved"
    kata.save(moved, saved)
    opened = kata.open(saved, lib)
    np.testing.assert_array_equal(opened["skin"].point["position"], out.point["position"])  # type: ignore[union-attr]
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)
    np.testing.assert_allclose(rebuilt["skin"].point["position"], out.point["position"], atol=1e-6)  # type: ignore[union-attr]
    assert packing.triangles(rebuilt["skin"]).shape == packing.triangles(out).shape  # type: ignore[arg-type]


def test_coincident_unselected_pinned_and_unreferenced_stay_still() -> None:
    # Plain mesh (`has_extra=False`): row 0 is unreferenced at the same xyz as row 1; rows 2 and 4 coincide on a seam.
    plain = kata.Geometry.polygons(
        _patch().point["position"],
        [[1, 2, 3], [6, 4, 5], [7, 8, 9]],
        3,
        point_ids=_patch().point["id"],
        face_ids=_patch().face["id"],
    )
    active_ids = {"ids": [101, 102, 103], "weights": [1.0, 1.0, 1.0]}
    for brush in (
        {"grab": [0.0, 0.0, 0.1]},
        {"inflate": 0.05},
        {"smooth": {"iterations": 3, "strength": 0.5}},
        {"flatten": {"through": [0.0, 0.0, 0.2], "normal": [0.0, 0.0, 1.0]}},
    ):
        moved, _ = sculpt.sculpt(plain, brush=brush, weights=active_ids)
        # Unreferenced twin row 0 and unselected seam twin row 4 must stay exactly at their original positions.
        np.testing.assert_array_equal(moved.point["position"][0], plain.point["position"][0])
        np.testing.assert_array_equal(moved.point["position"][4], plain.point["position"][4])

    # Coincident seam pair (row 2 = id 102, row 4 = id 104): pin 102 while moving 104 -> 102 stays still.
    seam_moved, _ = sculpt.sculpt(
        plain,
        brush={"grab": [0.0, 0.0, 0.2]},
        weights={"ids": [102, 104], "weights": [1.0, 1.0]},
        pin=[102],
    )
    np.testing.assert_array_equal(seam_moved.point["position"][2], plain.point["position"][2])
    assert seam_moved.point["position"][4, 2] == pytest.approx(0.2)


def test_stiffness_combinations_landmarks_and_validation() -> None:
    base = _patch()
    half_pin = np.full(len(base.point["id"]), 0.5, dtype=np.float32)
    pinned = base.replace(point={"stiffness": half_pin})

    # `selection` mode applies `1 - stiffness` once (0.5, NOT 0.25).
    moved_sel, _ = sculpt.sculpt(pinned, brush={"grab": [0.0, 0.0, 1.0]}, selection={"region": "near"})
    assert moved_sel.point["position"][1, 2] == pytest.approx(0.5)

    # `pin={"region": ...}` is NOT weakened by `stiffness = 0.5`: region/near vertices stay completely fixed.
    locked, _ = sculpt.sculpt(
        pinned,
        brush={"grab": [0.0, 0.0, 1.0]},
        selection={"faces": [200, 201]},
        pin=MappingProxyType({"region": "near", "scale": 1.0}),
    )
    np.testing.assert_array_equal(locked.point["position"][[1, 2, 3, 4, 6], 2], 0.0)
    assert locked.point["position"][5, 2] == pytest.approx(0.5)

    # `hold_points(..., region=...)` still freezes vertices even when `stiffness == 1.0`.
    full_pin = base.replace(point={"stiffness": np.ones(len(base.point["id"]), dtype=np.float32)})
    shifted = full_pin.replace(point={"position": full_pin.point["position"] + np.array([0.0, 0.0, 0.3], np.float32)})
    held, hold_rep = sculpt.hold_points(shifted, full_pin, region="near")
    assert hold_rep["frozen"]["held"] == 5
    np.testing.assert_array_equal(held.point["position"][[1, 2, 3, 4, 6], 2], 0.0)
    assert held.point["position"][5, 2] == pytest.approx(0.3)

    # Quad landmark with `triangle=1` resolves by stable face ID; invalid landmark entries raise.
    quad = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 2, 3]],
        [4],
        point_ids=[10, 11, 12, 13],
        face_ids=[500],
    ).replace(whole={"landmarks": {"corner": {"face": 500, "triangle": 1, "barycentric": [0.0, 1.0, 0.0]}}})
    q_sel = sculpt.soft_select(quad, landmark="corner", extent=0.1)
    assert q_sel["ids"].tolist() == [12]

    with pytest.raises(ValueError, match="missing face id"):
        sculpt.soft_select(
            quad.replace(whole={"landmarks": {"bad": {"face": 999, "triangle": 0, "barycentric": [1, 0, 0]}}}),
            landmark="bad",
        )
    with pytest.raises(ValueError, match="out of range"):
        sculpt.soft_select(
            quad.replace(whole={"landmarks": {"bad": {"face": 500, "triangle": 2, "barycentric": [1, 0, 0]}}}),
            landmark="bad",
        )
    with pytest.raises(ValueError, match="face, triangle, barycentric"):
        sculpt.soft_select(quad.replace(whole={"landmarks": {"bad": (0, [1, 0, 0])}}), landmark="bad")

    # Negative / NaN weights and mirror_share are rejected even when masked to zero by pin or all <= 0.
    for bad in (
        {"ids": [101], "weights": [-0.5]},
        {"ids": [101], "weights": [float("nan")]},
        {"ids": [101], "weights": [0.0], "mirror_share": [-0.1]},
    ):
        with pytest.raises(ValueError, match="non-negative"):
            sculpt.sculpt(base, brush={"grab": [0.0, 0.0, 0.1]}, weights=bad, pin=[101])
    with pytest.raises(ValueError, match="non-negative"):
        native.sculpt_brush(
            {"positions": base.point["position"], "indices": packing.triangles(base)},
            np.zeros(len(base.point["id"]), dtype=np.float32),
            np.full(len(base.point["id"]), -0.1, dtype=np.float32),
            {"grab": [0.0, 0.0, 0.1]},
            1.0,
        )


def test_offset_fallback_edited_corner_isolated_points_and_validation() -> None:
    # Fallback does not overwrite a corner that is already directly edited (`target_id in edited_ids`).
    tri = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2],
        point_ids=[10, 11, 12],
        face_ids=[200],
    )
    out, rep = shape.offset(
        tri,
        ids=[10, 99],
        delta=[[0.0, 0.0, 0.1], [0.0, 0.0, 0.5]],
        frame="world",
        anchors={
            "face_ids": [200, 200],
            "triangles": [0, 0],
            "barycentric": [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
        },
    )
    assert rep["transported"] == [{"id": 99, "to": [11]}]
    assert out.point["position"][0, 2] == pytest.approx(0.1)
    assert out.point["position"][1, 2] == pytest.approx(0.25)

    # Isolated point: `point_anchors` leaves barycentric all-zero; removing the point makes it an orphan (never face 0).
    plain_iso = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [5.0, 5.0, 0.0]],
        [[0, 1, 2]],
        3,
        point_ids=[10, 11, 12, 50],
        face_ids=[200],
    )
    extra_iso = plain_iso.replace(
        point={
            "rest": plain_iso.point["position"].copy(),
            "morph/slide": np.zeros_like(plain_iso.point["position"]),
        },
        corner={"normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (3, 1))},
    )
    moved_iso_pos = plain_iso.point["position"].copy()
    moved_iso_pos[3] += np.array([0.1, 0.2, 0.3], dtype=np.float32)
    cap_iso = shape.capture_offset(plain_iso, plain_iso.replace(point={"position": moved_iso_pos}))
    np.testing.assert_array_equal(cap_iso["anchors"]["barycentric"], [[0.0, 0.0, 0.0]])

    plain_applied, _ = shape.offset(plain_iso, **cap_iso)
    extra_applied, _ = shape.offset(extra_iso, **cap_iso)
    np.testing.assert_allclose(plain_applied.point["position"], moved_iso_pos, atol=1e-6)
    np.testing.assert_allclose(extra_applied.point["position"], moved_iso_pos, atol=1e-6)
    np.testing.assert_allclose(extra_applied.point["rest"][3], moved_iso_pos[3], atol=1e-6)

    without_iso = kata.Geometry.polygons(
        plain_iso.point["position"][:3], [[0, 1, 2]], 3, point_ids=[10, 11, 12], face_ids=[200]
    )
    orphan_out, orphan_rep = shape.offset(without_iso, **cap_iso)
    assert orphan_out is without_iso
    assert orphan_rep["transported"] == []
    assert [o["id"] for o in orphan_rep["orphans"]] == [50]

    # Zero-face mesh (point cloud) with and without morph/rest behaves identically and never crashes Projector.
    cloud_plain = kata.Geometry(
        point={"id": np.array([1, 2], dtype=np.uint64), "position": np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)},
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
    )
    cloud_extra = cloud_plain.replace(
        point={
            "rest": cloud_plain.point["position"].copy(),
            "morph/m": np.zeros((2, 3), dtype=np.float32),
        }
    )
    c0, _ = shape.offset(cloud_plain, ids=[1], delta=[0.1, 0.2, 0.3], frame="world")
    c1, _ = shape.offset(cloud_extra, ids=[1], delta=[0.1, 0.2, 0.3], frame="world")
    np.testing.assert_allclose(c0.point["position"][0], [0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(c1.point["position"], c0.point["position"], atol=1e-6)
    np.testing.assert_allclose(c1.point["rest"][0], [0.1, 0.2, 0.3], atol=1e-6)

    # Validation: anchor array length mismatch and non-finite deltas (including 0-face / has_extra=False).
    with pytest.raises(ValueError, match="anchors"):
        shape.offset(
            tri,
            ids=[10, 11],
            delta=[[0, 0, 1], [0, 0, 1]],
            anchors={"face_ids": [200], "triangles": [0], "barycentric": [[1, 0, 0]]},
        )
    with pytest.raises(ValueError, match="finite"):
        shape.offset(tri, ids=[10], delta=[float("nan"), 0.0, 0.0], frame="world")
    with pytest.raises(ValueError, match="finite"):
        shape.offset(tri, ids=[999], delta=[float("nan"), 0.0, 0.0], frame="world")
    with pytest.raises(ValueError, match="finite"):
        shape.offset(cloud_plain, ids=[1], delta=[float("inf"), 0.0, 0.0], frame="world")

    # Frozen `Data.value` (`MappingProxyType` / `tuple`) passes directly into sculpt and offset parameters.
    frozen_brush = kata.Data({"grab": [0.0, 0.0, 0.25]}).value
    frozen_sel = kata.Data({"landmark": "tip", "extent": 0.1}).value
    lifted_frozen, _ = sculpt.sculpt(_patch(), brush=frozen_brush, selection=frozen_sel)
    assert lifted_frozen.point["position"][1, 2] == pytest.approx(0.25)


def test_geometry_kernel_edge_cases() -> None:
    # Empty mesh.
    empty_frames = geom_kernel.surface_frames(np.empty((0, 3)), np.empty((0, 3)), np.empty(0, dtype=np.uint64))
    assert empty_frames.shape == (0, 3, 3)
    ef, et, eb = geom_kernel.point_anchors(np.empty((0, 3)), np.empty(0), np.empty(0), 0)
    assert (ef.shape, et.shape, eb.shape) == ((0,), (0,), (0, 3))

    # Isolated points (0 faces) get identity frames and all-zero barycentrics.
    iso_pos = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    iso_frames = geom_kernel.surface_frames(iso_pos, np.empty((0, 3)), np.array([10, 20], dtype=np.uint64))
    np.testing.assert_allclose(iso_frames, np.broadcast_to(np.eye(3), (2, 3, 3)))
    _, _, iso_bary = geom_kernel.point_anchors(np.empty((0, 3)), np.empty(0), np.empty(0), 2)
    assert not iso_bary.any()

    # Degenerate zero-area triangle still yields finite right-handed orthonormal frames.
    degen = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    d_frames = geom_kernel.surface_frames(degen, np.array([[0, 1, 2]]), np.array([1, 2, 3], dtype=np.uint64))
    t_frame = geom_kernel.triangle_frame(degen)
    for frame in (*d_frames, t_frame):
        assert np.isfinite(frame).all()
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(frame) == pytest.approx(1.0)

    # Quad + pentagon polygon anchors produce exact `(face_id, tri_in_poly, barycentric)` mappings.
    poly_tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [4, 7, 8]])
    af, at, ab = geom_kernel.point_anchors(poly_tris, [4, 5], [100, 200], 10)
    assert (af[3], at[3], ab[3].tolist()) == (100, 1, [0.0, 0.0, 1.0])
    assert (af[8], at[8], ab[8].tolist()) == (200, 2, [0.0, 0.0, 1.0])
    assert not ab[9].any()  # isolated point row 9

    # UV seam split rows sharing a `point_id` get identical orthonormal frames oriented by lowest neighbor `point_id`.
    seam_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    seam_tris = np.array([[0, 1, 2], [2, 3, 4]])
    seam_ids = np.array([10, 20, 30, 20, 40], dtype=np.uint64)
    seam_frames = geom_kernel.surface_frames(seam_pos, seam_tris, seam_ids)
    np.testing.assert_allclose(seam_frames[1], seam_frames[3], atol=1e-12)
    # Lowest neighbor ID of point 20 is point 10 at [0,0,0], so tangent points along [-1, 0, 0].
    np.testing.assert_allclose(seam_frames[1, 0], [-1.0, 0.0, 0.0], atol=1e-12)


def test_soft_select_resolves_uint64_quad_face_ids_and_rejects_bools() -> None:
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    high_face_ids = np.array([(1 << 63) + 17, (1 << 63) + 99], dtype=np.uint64)
    quads = kata.Geometry.polygons(
        pts,
        [[0, 1, 2, 3], [1, 4, 5, 2]],
        4,
        point_ids=np.arange(10, 16, dtype=np.uint64),
        face_ids=high_face_ids,
    )

    sel = sculpt.soft_select(quads, faces=[int(high_face_ids[1])])
    np.testing.assert_allclose(_dense_weights(quads, sel), [0.0, 1.0, 1.0, 0.0, 1.0, 1.0])

    sel_obj = sculpt.soft_select(quads, faces=np.array([int(high_face_ids[0])], dtype=object))
    np.testing.assert_allclose(_dense_weights(quads, sel_obj), [1.0, 1.0, 1.0, 1.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="unknown face ID"):
        sculpt.soft_select(quads, faces=[(1 << 63) + 555])

    bad_types = (
        [True],
        [np.bool_(1)],
        [1.5],
        "12",
        b"12",
        bytearray(b"12"),
        np.array([], dtype=np.float64),
        np.array([], dtype=bool),
    )
    for bad_type in bad_types:
        with pytest.raises(TypeError, match="faces must"):
            sculpt.soft_select(quads, faces=bad_type)

    for bad_value in ([-1], [1 << 64], np.array(0, dtype=np.uint64), np.array([[0, 1]], dtype=np.uint64)):
        with pytest.raises(ValueError, match="faces must"):
            sculpt.soft_select(quads, faces=bad_value)

    with pytest.raises(TypeError, match="extent"):
        sculpt.soft_select(quads, at=[0, 0, 0], extent=True)
    with pytest.raises(TypeError, match="pin"):
        sculpt.soft_select(quads, faces=[int(high_face_ids[0])], pin=[True])
    with pytest.raises(TypeError, match="scale"):
        sculpt.soft_select(quads, faces=[int(high_face_ids[0])], pin={"ids": [10], "scale": True})
    with pytest.raises(TypeError, match="weights"):
        sculpt.soft_select(quads, faces=[int(high_face_ids[0])], pin={"ids": [10, 11], "weights": [True, 0.5]})
    with pytest.raises(TypeError, match="ids must"):
        sculpt.hold_points(quads, quads, ids=[True])


def _area_normals(geometry: kata.Geometry) -> np.ndarray:
    pos = geometry.point["position"].astype(np.float64)
    tris = packing.triangles(geometry)
    sums = np.zeros_like(pos)
    cross = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    for col in range(3):
        np.add.at(sums, tris[:, col], cross)
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    return np.asarray(sums / np.where(norms > 0.0, norms, 1.0), dtype=np.float32)


def _plane_mesh(  # noqa: PLR0913
    nx: int,
    ny: int,
    *,
    step: float = 0.005,
    z: float = 0.0,
    x0: float = 0.0,
    y0: float = 0.0,
    quads: bool = False,
    symmetric: bool = False,
    z_fn: Callable[[float, float], float] | None = None,
) -> kata.Geometry:
    pts = []
    for y in range(ny):
        for x in range(nx):
            px = x0 + x * step
            py = y0 + y * step
            pz = float(z_fn(px, py)) if z_fn is not None else z
            pts.append([px, py, pz])
    pos = np.array(pts, dtype=np.float32)
    if quads:
        faces = [
            [y * nx + x, y * nx + x + 1, (y + 1) * nx + x + 1, (y + 1) * nx + x]
            for y in range(ny - 1)
            for x in range(nx - 1)
        ]
        return kata.Geometry.polygons(
            pos,
            faces,
            4,
            point_ids=np.arange(1000, 1000 + len(pos), dtype=np.uint64),
            face_ids=np.arange(2000, 2000 + len(faces), dtype=np.uint64),
        )
    tris = []
    for y in range(ny - 1):
        for x in range(nx - 1):
            a = y * nx + x
            if symmetric and 2 * x + 1 < nx - 1:
                tris.extend([[a, a + 1, a + nx], [a + 1, a + nx + 1, a + nx]])
            else:
                tris.extend([[a, a + 1, a + nx + 1], [a, a + nx + 1, a + nx]])
    return kata.Geometry.polygons(
        pos,
        tris,
        3,
        point_ids=np.arange(1000, 1000 + len(pos), dtype=np.uint64),
        face_ids=np.arange(2000, 2000 + len(tris), dtype=np.uint64),
    )


def test_pinch_and_crease_brushes_including_mirrored_lobes() -> None:
    # Curved patch z = -0.5 * x^2: pinch moves strictly tangentially and clamps against overshoot.
    curved = _plane_mesh(5, 5, step=0.1, x0=-0.2, y0=-0.2, z_fn=lambda x, _y: -0.5 * x * x)
    pinched, rep = sculpt.sculpt(curved, brush={"pinch": {"strength": 1.8, "toward": [0.0, 0.0, 0.0]}})
    assert rep["moved"] > 0
    deltas = pinched.point["position"] - curved.point["position"]
    v_normals = _area_normals(curved)
    for i in range(len(deltas)):
        assert abs(float(np.dot(deltas[i], v_normals[i]))) < 1e-5
        to_t = -curved.point["position"][i]
        proj = to_t - v_normals[i] * float(np.dot(to_t, v_normals[i]))
        np.testing.assert_allclose(deltas[i], proj, atol=1e-5)

    # Two symmetric off-center patches at x = +0.5 and x = -0.5: mirrored selection pinches each lobe to its own center.
    right_pts = np.array(
        [[0.4, 0.0, 0.0], [0.6, 0.0, 0.0], [0.6, 0.2, 0.0], [0.4, 0.2, 0.0], [0.5, 0.1, 0.0]], dtype=np.float32
    )
    left_pts = right_pts * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
    pts = np.vstack([right_pts, left_pts])
    tris = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [5, 9, 6], [6, 9, 7], [7, 9, 8], [8, 9, 5]]
    two_lobes = kata.Geometry.polygons(pts, tris, 3)

    sel = sculpt.soft_select(two_lobes, at=[0.5, 0.1, 0.0], extent=0.3, mirror=True)
    creased, c_rep = sculpt.sculpt(two_lobes, brush={"crease": {"depth_m": 0.02, "pinch": 0.5}}, weights=sel)
    assert c_rep["moved"] == len(pts)
    cd = creased.point["position"] - two_lobes.point["position"]
    # Positive depth_m indents inward (-Z); right outer/inner vertices pull toward x=+0.5, NOT x=0.
    assert cd[4, 2] == pytest.approx(-0.02, abs=1e-6)
    assert cd[9, 2] == pytest.approx(-0.02, abs=1e-6)
    assert cd[0, 0] > 0.0  # x=0.4 pulls right toward +0.5
    assert cd[1, 0] < 0.0  # x=0.6 pulls left toward +0.5
    assert cd[5, 0] < 0.0  # x=-0.4 pulls left toward -0.5
    assert cd[6, 0] > 0.0  # x=-0.6 pulls right toward -0.5
    np.testing.assert_allclose(cd[5:, 0], -cd[:5, 0], atol=1e-6)
    np.testing.assert_allclose(cd[5:, 1:], cd[:5, 1:], atol=1e-6)

    # Explicit `toward` mirrors across X=0 for the mirrored lobe; negative depth_m raises an outward ridge (+Z).
    ridge, _ = sculpt.sculpt(
        two_lobes,
        brush={"crease": {"depth_m": -0.015, "pinch": 0.5, "toward": [0.55, 0.1, 0.0]}},
        weights=sel,
    )
    rd = ridge.point["position"] - two_lobes.point["position"]
    assert rd[4, 2] == pytest.approx(0.015, abs=1e-6)
    assert rd[4, 0] > 0.0  # center at +0.5 pulls toward +0.55
    assert rd[9, 0] < 0.0  # mirrored center at -0.5 pulls toward -0.55

    # Centerline symmetric patch (share == 0.5 everywhere): stays symmetric on X=0.
    center = _plane_mesh(5, 5, step=0.1, x0=-0.2, y0=-0.2)
    sym_sel = sculpt.soft_select(center, at=[0.0, 0.0, 0.0], extent=0.25, mirror=True)
    pinched_center, _ = sculpt.sculpt(center, brush={"pinch": {"strength": 0.5}}, weights=sym_sel)
    assert abs(float(pinched_center.point["position"][12, 0])) < 1e-6

    # Invalid brush parameters are rejected.
    with pytest.raises(ValueError, match=r"finite|JSON|NaN"):
        sculpt.sculpt(center, brush={"pinch": {"strength": float("nan")}})
    with pytest.raises(ValueError, match=r"finite|JSON|Infinity"):
        sculpt.sculpt(center, brush={"crease": {"depth_m": float("inf"), "pinch": 0.5}})


def test_stroke_two_sheet_narrow_gap_geodesic_vs_euclidean() -> None:
    # Two parallel sheets 2 mm apart, radius_m = 10 mm.
    s1 = _plane_mesh(11, 11, step=0.005, z=0.0, x0=-0.025, y0=0.0)
    s2 = _plane_mesh(11, 11, step=0.005, z=0.002, x0=-0.025, y0=0.0)
    n1 = len(s1.point["position"])
    pos = np.vstack([s1.point["position"], s2.point["position"]])
    tris = np.vstack([packing.triangles(s1), packing.triangles(s2) + n1])
    two_sheets = kata.Geometry.polygons(pos, tris, 3)

    curve = [[0.0, 0.01, 0.0], [0.0, 0.04, 0.0]]
    # Default distance is "geodesic": facing sheet at z=2 mm has exact 0.0 movement.
    geo_out, geo_rep = sculpt.stroke(two_sheets, curve=curve, brush="crease", radius_m=0.010, depth_m=0.003, pinch=0.4)
    geo_delta = geo_out.point["position"] - two_sheets.point["position"]
    assert geo_rep["moved"] > 0
    assert geo_rep["curve_length_m"] == pytest.approx(0.03, abs=1e-5)
    assert np.min(geo_delta[:n1, 2]) < -0.002
    np.testing.assert_array_equal(geo_delta[n1:], 0.0)

    # Explicit distance="euclidean": 2 mm gap < 10 mm radius, so facing sheet DOES move.
    euc_out, euc_rep = sculpt.stroke(
        two_sheets,
        curve=curve,
        brush="crease",
        radius_m=0.010,
        depth_m=0.003,
        pinch=0.4,
        distance="euclidean",
    )
    euc_delta = euc_out.point["position"] - two_sheets.point["position"]
    assert euc_rep["moved"] > geo_rep["moved"]
    assert np.min(euc_delta[n1:, 2]) < -0.001


def test_stroke_tapered_furrow_closed_loop_and_mirror_symmetry() -> None:
    grid = _plane_mesh(21, 21, step=0.005, z=0.0, x0=-0.05, y0=-0.05, symmetric=True)

    # Tapered furrow profile: smooth 0 at both endpoints, peak depth in the middle.
    tapered, rep = sculpt.stroke(
        grid,
        curve=[[0.0, -0.04, 0.0], [0.0, 0.04, 0.0]],
        brush="crease",
        radius_m=0.015,
        depth_m=0.004,
        pinch=0.3,
        taper=(0.25, 0.25),
    )
    td = tapered.point["position"] - grid.point["position"]
    assert rep["curve_length_m"] == pytest.approx(0.08, abs=1e-5)
    # Row y=-0.04 (index 2*21+10), middle y=0.0 (10*21+10), end y=+0.04 (18*21+10).
    assert abs(float(td[2 * 21 + 10, 2])) < 1e-6
    assert abs(float(td[18 * 21 + 10, 2])) < 1e-6
    assert td[10 * 21 + 10, 2] == pytest.approx(-0.004, abs=1e-5)
    # Quarter-way (y=-0.03 -> s=0.125) is strictly between 0 and peak.
    assert -0.004 < float(td[4 * 21 + 10, 2]) < 0.0

    # Closed loop stroke: square ring around origin produces uniform groove on all 4 sides including closing segment.
    loop_curve = [[-0.02, -0.02, 0.0], [0.02, -0.02, 0.0], [0.02, 0.02, 0.0], [-0.02, 0.02, 0.0]]
    looped, loop_rep = sculpt.stroke(
        grid, curve=loop_curve, brush="crease", radius_m=0.012, depth_m=0.003, pinch=0.2, closed=True
    )
    ld = looped.point["position"] - grid.point["position"]
    assert loop_rep["curve_length_m"] == pytest.approx(0.16, abs=1e-5)
    # Midpoints of all 4 edges: (0,-0.02), (0.02,0), (0,0.02), (-0.02,0).
    for gx, gy in [(10, 6), (14, 10), (10, 14), (6, 10)]:
        assert ld[gy * 21 + gx, 2] == pytest.approx(-0.003, abs=1e-5)

    # Mirror symmetry: off-center curve produces full-depth symmetric grooves on both sides.
    off_curve = [[0.025, -0.02, 0.0], [0.025, 0.02, 0.0]]
    sym_out, _ = sculpt.stroke(
        grid, curve=off_curve, brush="crease", radius_m=0.012, depth_m=0.004, pinch=0.4, mirror=True
    )
    sd = sym_out.point["position"] - grid.point["position"]
    # x=+0.025 (col 15) and x=-0.025 (col 5) at y=0 (row 10) both reach exact -0.004 depth.
    assert sd[10 * 21 + 15, 2] == pytest.approx(-0.004, abs=1e-5)
    assert sd[10 * 21 + 5, 2] == pytest.approx(-0.004, abs=1e-5)
    # Full bilateral symmetry across every grid vertex.
    for gy in range(21):
        for gx in range(21):
            a = sd[gy * 21 + gx]
            b = sd[gy * 21 + (20 - gx)]
            np.testing.assert_allclose(a, [-b[0], b[1], b[2]], atol=1e-6)

    # Centerline curve on X=0 with mirror=True does NOT double depth.
    center_curve = [[0.0, -0.02, 0.0], [0.0, 0.02, 0.0]]
    one_side, _ = sculpt.stroke(
        grid, curve=center_curve, brush="crease", radius_m=0.015, depth_m=0.004, pinch=0.4, mirror=False
    )
    mirrored_center, _ = sculpt.stroke(
        grid, curve=center_curve, brush="crease", radius_m=0.015, depth_m=0.004, pinch=0.4, mirror=True
    )
    np.testing.assert_allclose(mirrored_center.point["position"], one_side.point["position"], atol=1e-6)


def test_stroke_region_barrier_and_pin_protection() -> None:
    # Build an 11x5 grid; mask `region/strips` to left strip (x < 0.03) and right strip (x > 0.05), excluding middle.
    grid = _plane_mesh(11, 5, step=0.01, z=0.0, x0=0.0, y0=0.0)
    tris = packing.triangles(grid)
    pos = grid.point["position"]
    centroids_x = pos[tris].mean(axis=1)[:, 0]
    left_mask = centroids_x < 0.03
    strips_mask = (centroids_x < 0.03) | (centroids_x > 0.05)
    mesh = grid.replace(face={"region/left": left_mask, "region/strips": strips_mask})

    # Stroke near the region/left boundary: vertices strictly outside region/left have zero movement.
    out_left, _ = sculpt.stroke(
        mesh,
        curve=[[0.02, 0.01, 0.0], [0.02, 0.03, 0.0]],
        brush="crease",
        radius_m=0.05,
        depth_m=0.005,
        region="left",
    )
    delta_left = out_left.point["position"] - pos
    outside_left = pos[:, 0] > 0.0301
    np.testing.assert_array_equal(delta_left[outside_left], 0.0)
    assert np.min(delta_left[~outside_left, 2]) < -0.003

    # Region geodesic barrier: radius_m=0.08 easily crosses the 0.02 m gap in Euclidean space,
    # but geodesic propagation cannot cross the excluded middle strip to reach the right strip.
    out_strips, _ = sculpt.stroke(
        mesh,
        curve=[[0.01, 0.01, 0.0], [0.01, 0.03, 0.0]],
        brush="crease",
        radius_m=0.08,
        depth_m=0.005,
        region="strips",
        distance="geodesic",
    )
    delta_strips = out_strips.point["position"] - pos
    right_strip = pos[:, 0] > 0.0501
    np.testing.assert_array_equal(delta_strips[right_strip], 0.0)
    assert np.min(delta_strips[pos[:, 0] < 0.0299, 2]) < -0.003

    # Pin protection: explicit point IDs, region pin, and persistent `point["stiffness"]`.
    pinned_ids = [int(mesh.point["id"][2 * 11 + 1]), int(mesh.point["id"][2 * 11 + 2])]
    pin_attr = np.zeros(len(pos), dtype=np.float32)
    pin_attr[2 * 11 + 3] = 1.0
    pin_attr[2 * 11 + 4] = 0.5
    pinned_mesh = mesh.replace(point={"stiffness": pin_attr})

    out_pin, _ = sculpt.stroke(
        pinned_mesh,
        curve=[[0.0, 0.02, 0.0], [0.06, 0.02, 0.0]],
        brush="crease",
        radius_m=0.02,
        depth_m=0.004,
        pinch=0.0,
        pin=pinned_ids,
    )
    dp = out_pin.point["position"] - pos
    np.testing.assert_array_equal(dp[2 * 11 + 1], 0.0)
    np.testing.assert_array_equal(dp[2 * 11 + 2], 0.0)
    np.testing.assert_array_equal(dp[2 * 11 + 3], 0.0)
    assert dp[2 * 11 + 4, 2] == pytest.approx(-0.002, abs=1e-5)
    assert dp[2 * 11 + 5, 2] == pytest.approx(-0.004, abs=1e-5)


def test_stroke_all_five_brushes_folds_and_warnings() -> None:
    curved = _plane_mesh(11, 11, step=0.01, x0=-0.05, y0=-0.05, z_fn=lambda x, _y: -2.0 * x * x)
    curve = [[0.0, -0.03, 0.0], [0.0, 0.03, 0.0]]

    # 1. Crease: inward groove for positive depth_m, outward ridge for negative, clamped pinch.
    groove, g_rep = sculpt.stroke(curved, curve=curve, brush="crease", radius_m=0.03, depth_m=0.004, pinch=2.0)
    assert g_rep["moved"] > 0
    assert groove.point["position"][5 * 11 + 5, 2] == pytest.approx(-0.004, abs=1e-5)
    # On a flat mesh with pinch=2.0, off-center vertices pull to the curve without crossing x < 0.
    flat_check = _plane_mesh(11, 11, step=0.01, x0=-0.05, y0=-0.05)
    flat_groove, _ = sculpt.stroke(flat_check, curve=curve, brush="crease", radius_m=0.03, depth_m=0.004, pinch=2.0)
    assert float(flat_groove.point["position"][5 * 11 + 6, 0]) >= -1e-6
    assert float(flat_groove.point["position"][5 * 11 + 4, 0]) <= 1e-6

    ridge, _ = sculpt.stroke(curved, curve=curve, brush="crease", radius_m=0.03, depth_m=-0.004, pinch=0.0)
    assert ridge.point["position"][5 * 11 + 5, 2] == pytest.approx(0.004, abs=1e-5)

    # 2. Pinch: purely tangential pull toward curve, never crosses curve.
    pinched, p_rep = sculpt.stroke(curved, curve=curve, brush="pinch", radius_m=0.03, pinch=1.5)
    assert p_rep["moved"] > 0
    pd = pinched.point["position"] - curved.point["position"]
    v_normals = _area_normals(curved)
    for i in range(len(pd)):
        assert abs(float(np.dot(pd[i], v_normals[i]))) < 1e-5
    assert 0.0 <= float(pinched.point["position"][5 * 11 + 6, 0]) < 0.01

    # 3. Inflate: pushes outward along +normal.
    inflated, i_rep = sculpt.stroke(curved, curve=curve, brush="inflate", radius_m=0.03, depth_m=0.005)
    assert i_rep["moved"] > 0
    assert inflated.point["position"][5 * 11 + 5, 2] == pytest.approx(0.005, abs=1e-5)

    # 4. Flatten: flattens off-curve curved ridge points toward the local curve tangent plane (z=0).
    flattened, f_rep = sculpt.stroke(curved, curve=curve, brush="flatten", radius_m=0.03, strength=1.0)
    assert f_rep["moved"] > 0
    # At x=+0.01, initial z = -0.0002; flattening toward z=0 lifts it closer to 0.
    assert float(flattened.point["position"][5 * 11 + 6, 2]) > float(curved.point["position"][5 * 11 + 6, 2])

    # 5. Smooth: reduces a central bump along the curve while leaving distant corners untouched.
    flat = _plane_mesh(9, 9, step=0.01, x0=-0.04, y0=-0.04)
    bumped_pos = flat.point["position"].copy()
    bumped_pos[4 * 9 + 4, 2] = 0.015
    bumped = flat.replace(point={"position": bumped_pos})
    smoothed, s_rep = sculpt.stroke(
        bumped,
        curve=[[0.0, -0.02, 0.0], [0.0, 0.02, 0.0]],
        brush="smooth",
        radius_m=0.02,
        strength=0.5,
        iterations=6,
    )
    assert s_rep["moved"] > 0
    assert 0.0 < float(smoothed.point["position"][4 * 9 + 4, 2]) < 0.015
    np.testing.assert_array_equal(smoothed.point["position"][0], bumped.point["position"][0])

    # Fold detection & warning when a strong pinch collapses adjacent triangles onto the curve.
    flat_small = _plane_mesh(5, 5, step=0.01, x0=-0.02, y0=-0.02)
    _, fold_rep = sculpt.stroke(
        flat_small,
        curve=[[0.0, -0.01, 0.0], [0.0, 0.01, 0.0]],
        brush="crease",
        radius_m=0.015,
        depth_m=0.0,
        pinch=5.0,
        strength=1.0,
    )
    assert fold_rep["folds"]["collapsed"] + fold_rep["folds"]["inverted"] > 0
    assert fold_rep["warnings"]

    # Zero-movement warning when strength == 0 or inflate depth_m == 0.
    still, still_rep = sculpt.stroke(
        flat_small, curve=[[0.0, -0.01, 0.0], [0.0, 0.01, 0.0]], brush="inflate", radius_m=0.02, depth_m=0.0
    )
    assert still is flat_small
    assert still_rep["moved"] == 0
    assert still_rep["warnings"]


def test_stroke_attribute_conservation_and_recipe_replay(tmp_path: Path) -> None:
    quads = _plane_mesh(7, 7, step=0.01, x0=-0.03, y0=-0.03, quads=True)
    n_pts = len(quads.point["position"])
    n_corners = len(quads.corner["point"])
    n_faces = len(quads.face["size"])
    uvs = np.column_stack([np.linspace(0.0, 1.0, n_corners), np.linspace(1.0, 0.0, n_corners)]).astype(np.float32)
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_corners, 1))
    morph = np.tile(np.array([0.0, 0.0, 0.002], dtype=np.float32), (n_pts, 1))
    skin_j = np.zeros((n_pts, 2), dtype=np.uint16)
    skin_w = np.tile(np.array([1.0, 0.0], dtype=np.float32), (n_pts, 1))
    region = np.ones(n_faces, dtype=bool)
    rich = quads.replace(
        point={"morph/lift": morph, "skin_joint": skin_j, "skin_weight": skin_w},
        corner={"uv": uvs, "normal": normals},
        face={"region/patch": region},
        whole={"tag": "keep"},
    )
    soft = simulate.soften(rich, material={"kind": "solid", "mu_pa": 800.0, "kappa_pa": 2400.0})
    rot_z = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    posed = shape.transform(soft, matrix=rot_z)

    out, rep = sculpt.stroke(
        posed,
        curve=[[0.0, -0.02, 0.0], [0.0, 0.02, 0.0]],
        brush="crease",
        radius_m=0.02,
        depth_m=0.004,
        pinch=0.3,
        taper=(0.2, 0.2),
    )
    assert rep["moved"] > 0
    assert rep["rest_turned_from_pose"] is True
    # Topology (all quads), stable IDs, UVs, regions, skin weights, morphs, corner normals, whole metadata preserved.
    np.testing.assert_array_equal(out.face["size"], quads.face["size"])
    np.testing.assert_array_equal(out.point["id"], quads.point["id"])
    np.testing.assert_array_equal(out.face["id"], quads.face["id"])
    np.testing.assert_array_equal(out.corner["uv"], uvs)
    np.testing.assert_array_equal(out.face["region/patch"], region)
    np.testing.assert_array_equal(out.point["skin_joint"], skin_j)
    np.testing.assert_array_equal(out.point["skin_weight"], skin_w)
    assert "morph/lift" in out.point
    assert "normal" in out.corner
    assert out.whole["tag"] == "keep"
    # Posed rest coordinates moved by the inverse-rotated stroke delta.
    assert np.linalg.norm(out.point["rest"] - soft.point["rest"]) > 1e-3

    # Recipe replay determinism across save/open and cold cache rebuild.
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("sheet", rich, kind="geometry", **toy.ABOUT)
    c = (
        kata.Character(lib)
        .apply(source.load, "sheet", id="load", value=asset)
        .apply(
            sculpt.stroke,
            "sheet",
            id="furrow",
            curve=[[0.0, -0.02, 0.0], [0.0, 0.02, 0.0]],
            brush="crease",
            radius_m=0.02,
            depth_m=0.004,
            pinch=0.3,
            taper=(0.2, 0.2),
            mirror=True,
        )
    )
    expected = c["sheet"]
    assert isinstance(expected, kata.Geometry)
    saved = tmp_path / "saved"
    kata.save(c, saved)
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)["sheet"]
    assert isinstance(rebuilt, kata.Geometry)
    np.testing.assert_array_equal(rebuilt.point["position"], expected.point["position"])
    np.testing.assert_array_equal(rebuilt.face["size"], expected.face["size"])


def test_stroke_validation() -> None:
    g = _plane_mesh(5, 5, step=0.01)
    line = [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]]

    with pytest.raises(ValueError, match=r"'brush'.*one of .*got 'grab'"):
        sculpt.stroke(g, curve=line, brush="grab", radius_m=0.01)
    with pytest.raises(ValueError, match=r"'distance'.*one of .*got 'manhattan'"):
        sculpt.stroke(g, curve=line, radius_m=0.01, distance="manhattan")
    with pytest.raises(ValueError, match=r"'transport'.*one of .*got 'magic'"):
        sculpt.stroke(g, curve=line, radius_m=0.01, transport="magic")
    with pytest.raises(ValueError, match="shape"):
        sculpt.stroke(g, curve=[[0.0, 0.0, 0.0]], radius_m=0.01)
    with pytest.raises(ValueError, match="positive total length"):
        sculpt.stroke(g, curve=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], radius_m=0.01)
    with pytest.raises(ValueError, match="finite"):
        sculpt.stroke(g, curve=[[0.0, 0.0, float("nan")], [0.01, 0.0, 0.0]], radius_m=0.01)
    with pytest.raises(TypeError, match="curve"):
        sculpt.stroke(g, curve=[[True, 0.0, 0.0], [0.01, 0.0, 0.0]], radius_m=0.01)
    with pytest.raises(ValueError, match=r"radius_m.*> 0"):
        sculpt.stroke(g, curve=line, radius_m=0.0)
    with pytest.raises(ValueError, match="falloff"):
        sculpt.stroke(g, curve=line, radius_m=0.01, falloff=(0.8, 0.2))
    with pytest.raises(ValueError, match="taper"):
        sculpt.stroke(g, curve=line, radius_m=0.01, taper=(0.6, 0.0))
    with pytest.raises(ValueError, match=r"iterations.*>= 0"):
        sculpt.stroke(g, curve=line, radius_m=0.01, iterations=-1)
    with pytest.raises(TypeError, match="iterations"):
        sculpt.stroke(g, curve=line, radius_m=0.01, iterations=True)
    with pytest.raises(TypeError, match="closed"):
        sculpt.stroke(g, curve=line, radius_m=0.01, closed=1)
    with pytest.raises(TypeError, match="mirror"):
        sculpt.stroke(g, curve=line, radius_m=0.01, mirror=1)
    with pytest.raises(ValueError, match="no region"):
        sculpt.stroke(g, curve=line, radius_m=0.01, region="missing")
    with pytest.raises(ValueError, match=r"split the curve|increase radius_m"):
        sculpt.stroke(g, curve=[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], radius_m=0.001, depth_m=0.001)


def test_stroke_region_seam_welding_and_off_region_boundary_guard() -> None:
    # Split seam twins (2,4) and (3,6) on `_patch()` with region="near" stay welded; unused row 0 and row 5 stay 0.
    patch = _patch()
    for distance in ("geodesic", "euclidean"):
        out, rep = sculpt.stroke(
            patch,
            curve=[[0.1, 0.1, 0.0], [0.5, 0.5, 0.0]],
            brush="crease",
            radius_m=1.5,
            depth_m=0.05,
            pinch=0.2,
            region="near",
            distance=distance,
        )
        assert rep["moved"] > 0
        delta = out.point["position"] - patch.point["position"]
        np.testing.assert_allclose(delta[2], delta[4], atol=1e-6)
        np.testing.assert_allclose(delta[3], delta[6], atol=1e-6)
        np.testing.assert_array_equal(delta[0], 0.0)
        np.testing.assert_array_equal(delta[5], 0.0)
        assert float(delta[2, 2]) < -1e-3
        assert float(delta[3, 2]) < -1e-3

    # Bilateral mesh x in [-0.05, 0.05], one-sided region="left" (x >= 0), mirror=True -> zero phantom trench at x=0.
    grid = _plane_mesh(21, 9, step=0.005, z=0.0, x0=-0.05, y0=0.0)
    tris = packing.triangles(grid)
    pos = grid.point["position"]
    cx = pos[tris].mean(axis=1)[:, 0]
    mesh = grid.replace(face={"region/left": cx >= 0.0, "region/strip": (cx >= 0.0) & (cx <= 0.03)})

    for distance in ("geodesic", "euclidean"):
        out_m, _ = sculpt.stroke(
            mesh,
            curve=[[0.02, 0.01, 0.0], [0.02, 0.03, 0.0]],
            brush="crease",
            radius_m=0.01,
            depth_m=0.004,
            pinch=0.3,
            region="left",
            mirror=True,
            distance=distance,
        )
        dm = out_m.point["position"] - pos
        np.testing.assert_array_equal(dm[np.abs(pos[:, 0]) < 1e-6], 0.0)
        assert dm[4 * 21 + 14, 2] == pytest.approx(-0.004, abs=1e-5)

        # Off-region curve at x=0.08 with region="strip" ending at x=0.03 -> moved == 0.
        out_off, rep_off = sculpt.stroke(
            mesh,
            curve=[[0.08, 0.01, 0.0], [0.08, 0.03, 0.0]],
            brush="crease",
            radius_m=0.01,
            depth_m=0.004,
            region="strip",
            distance=distance,
        )
        assert out_off is mesh
        assert rep_off["moved"] == 0


def test_stroke_smooth_mirror_pin_euclidean_jump_and_empty_targets() -> None:
    # Smooth brush with mirror=True and pin: both symmetric bumps smooth down except pinned vertex.
    flat = _plane_mesh(13, 7, step=0.01, x0=-0.06, y0=-0.03, symmetric=True)
    pos = flat.point["position"].copy()
    right_peak = 3 * 13 + 9  # x = +0.03, y = 0.0
    left_peak = 3 * 13 + 3  # x = -0.03, y = 0.0
    pos[right_peak, 2] = 0.015
    pos[left_peak, 2] = 0.015
    bumped = flat.replace(point={"position": pos})

    both, rep_both = sculpt.stroke(
        bumped,
        curve=[[0.03, -0.02, 0.0], [0.03, 0.02, 0.0]],
        brush="smooth",
        radius_m=0.02,
        strength=0.5,
        iterations=6,
        mirror=True,
    )
    assert rep_both["moved"] > 0
    assert 0.0 < float(both.point["position"][right_peak, 2]) < 0.015
    assert both.point["position"][left_peak, 2] == pytest.approx(both.point["position"][right_peak, 2], abs=1e-6)

    pinned_left, _ = sculpt.stroke(
        bumped,
        curve=[[0.03, -0.02, 0.0], [0.03, 0.02, 0.0]],
        brush="smooth",
        radius_m=0.02,
        strength=0.5,
        iterations=6,
        mirror=True,
        pin=[int(bumped.point["id"][left_peak])],
    )
    assert pinned_left.point["position"][left_peak, 2] == pytest.approx(0.015, abs=1e-6)
    assert float(pinned_left.point["position"][right_peak, 2]) < 0.015

    # Euclidean max_jump guard prevents phantom bridge across a gap onto a sheet behind the gap.
    left_s = _plane_mesh(7, 5, step=0.005, z=0.0, x0=-0.045, y0=0.0)
    right_s = _plane_mesh(7, 5, step=0.005, z=0.0, x0=0.015, y0=0.0)
    mid_s = _plane_mesh(3, 5, step=0.005, z=0.006, x0=-0.005, y0=0.0)
    n_left = len(left_s.point["position"])
    n_mid_start = n_left + len(right_s.point["position"])
    tri_pos = np.vstack([left_s.point["position"], right_s.point["position"], mid_s.point["position"]])
    tri_idx = np.vstack(
        [
            packing.triangles(left_s),
            packing.triangles(right_s) + n_left,
            packing.triangles(mid_s) + n_mid_start,
        ]
    )
    gapped = kata.Geometry.polygons(tri_pos, tri_idx, 3)
    out_gap, _ = sculpt.stroke(
        gapped,
        curve=[[-0.03, 0.01, -0.02], [0.03, 0.01, -0.02]],
        brush="crease",
        radius_m=0.008,
        depth_m=0.004,
        pinch=0.0,
        distance="euclidean",
    )
    d_gap = out_gap.point["position"] - tri_pos
    assert np.min(d_gap[:n_left, 2]) < -0.001
    assert np.min(d_gap[n_left:n_mid_start, 2]) < -0.001
    np.testing.assert_array_equal(d_gap[n_mid_start:], 0.0)

    # Empty region and 0-triangle point cloud return untouched geometry with warning.
    empty_reg = flat.replace(face={"region/none": np.zeros(len(flat.face["size"]), dtype=bool)})
    out_empty_reg, rep_empty_reg = sculpt.stroke(
        empty_reg,
        curve=[[0.0, -0.01, 0.0], [0.0, 0.01, 0.0]],
        brush="crease",
        radius_m=0.01,
        depth_m=0.004,
        region="none",
    )
    assert out_empty_reg is empty_reg
    assert rep_empty_reg["moved"] == 0
    assert rep_empty_reg["active_vertices"] == 0
    assert rep_empty_reg["warnings"]

    cloud = kata.Geometry(
        point={"id": np.array([1, 2], dtype=np.uint64), "position": np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)},
        corner={"point": np.empty(0, dtype=np.uint32)},
        face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
    )
    out_cloud, rep_cloud = sculpt.stroke(
        cloud,
        curve=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        brush="crease",
        radius_m=0.2,
        depth_m=0.01,
    )
    assert out_cloud is cloud
    assert rep_cloud["moved"] == 0
    assert rep_cloud["active_vertices"] == 0
    assert rep_cloud["warnings"]


def _assert_bilateral_weights(sel: dict[str, Any], nx: int, ny: int) -> None:
    w_map = {int(pid): float(w) for pid, w in zip(sel["ids"], sel["weights"], strict=True)}
    assert len(w_map) > 0
    for row in range(ny):
        for col in range(nx // 2):
            pid_l = row * nx + col + 1
            pid_r = row * nx + (nx - 1 - col) + 1
            assert w_map.get(pid_l, 0.0) == pytest.approx(w_map.get(pid_r, 0.0), abs=1e-6)


def test_soft_select_geodesic_preserves_bilateral_symmetry_on_quad_cage() -> None:
    # Even-column (6x5) curved sheared quad cage: no midline vertex and reversed -X quad winding.
    nx, ny = 6, 5
    pts = np.zeros((nx * ny, 3), dtype=np.float32)
    for row in range(ny):
        yf = row * 0.015
        for col in range(nx):
            gx = col - 2.5
            pts[row * nx + col] = [
                gx * 0.012,
                yf + 0.010 * abs(gx),
                0.02 * (1.0 - 0.06 * gx * gx) - 0.004 * (row - 2.0) ** 2,
            ]
    quads = [
        [row * nx + col + nx, row * nx + col + nx + 1, row * nx + col + 1, row * nx + col]
        if col < nx // 2
        else [row * nx + col, row * nx + col + 1, row * nx + col + nx + 1, row * nx + col + nx]
        for row in range(ny - 1)
        for col in range(nx - 1)
    ]
    cage = kata.Geometry.polygons(pts, quads, 4, point_ids=np.arange(1, nx * ny + 1, dtype=np.uint64))

    for at, extent, mirror in (
        ([0.0, 0.04, 0.015], 0.045, False),
        ([0.02, 0.04, 0.015], 0.035, True),
    ):
        _assert_bilateral_weights(sculpt.soft_select(cage, at=at, extent=extent, geodesic=True, mirror=mirror), nx, ny)

    # Anchor-seeded mirrored geodesic selection on flipped-winding quads must also stay symmetric.
    pos_quad_idx = 2 * (nx - 1) + 4
    for local_tri in (0, 1):
        sel = sculpt.soft_select(
            cage,
            anchor={"face": pos_quad_idx * 2 + local_tri, "barycentric": [0.25, 0.45, 0.30]},
            extent=0.045,
            geodesic=True,
            mirror=True,
        )
        _assert_bilateral_weights(sel, nx, ny)


def test_stroke_truncates_curve_name_error_and_suggests_close_matches() -> None:
    tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    n_lines = 234
    pts = np.array([[i * 0.01, 0.0, 0.0] for i in range(n_lines + 1)], dtype=np.float32)
    edges = np.array([[i, i + 1] for i in range(n_lines)], dtype=np.uint32)
    edge_cols: dict[str, Any] = {"point": edges}
    for i in range(n_lines):
        mask = np.zeros(n_lines, dtype=bool)
        mask[i] = True
        edge_cols[f"region/line_{i:03d}.L"] = mask
    many_lines = kata.Geometry(point={"id": np.arange(n_lines + 1, dtype=np.uint64), "position": pts}, edge=edge_cols)

    with pytest.raises(ValueError, match=r"curve_name.*234 total.*did you mean.*line_042\.L") as caught:
        sculpt.stroke(tri, curve=many_lines, curve_name="line_042.R", radius_m=0.1)
    assert len(str(caught.value)) < 400
    assert "?;" not in str(caught.value)

    with pytest.raises(ValueError, match=r"curve_name.*234 total") as missing:
        sculpt.stroke(tri, curve=many_lines, radius_m=0.1)
    assert len(str(missing.value)) < 400
