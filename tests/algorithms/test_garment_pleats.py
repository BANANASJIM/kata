"""Counter-rotating pleats on a twisted, flared sheet."""

from typing import Any

import numpy as np
import pytest

from kata import Data, Geometry
from kata.algorithms import garment, mesh
from kata.core import packing


def _pattern(steps: int, twist: float = 0.3) -> dict[str, Any]:
    panels = {}
    angle = np.pi / 2
    for name, start in [("a", 0.0), ("b", angle)]:
        rows = []
        for t in np.linspace(0, 1, 5):
            radius = 0.12 + 0.08 * t
            rows.append(
                [
                    [radius * np.sin(u), 0.38 * (1 - t), radius * np.cos(u)]
                    for u in np.linspace(start, start + angle, 9) + twist * t
                ]
            )
        panels[name] = {
            "rows": rows,
            "rest": [[[0, 0], [0.12 * angle * 2.35, 0]], [[0, 0.38], [0.2 * angle * 2.35, 0.38]]],
            "resolution": [7, 3 * steps + 1],
            "pleat": {"kind": "knife", "count": 3, "spacing": 0.003, "reverse": name == "b", "press": 0.02},
        }
    return {
        "panels": panels,
        "interfaces": {
            "left": {"edges": [{"panel": "a", "edge": "right"}]},
            "right": {"edges": [{"panel": "b", "edge": "left"}]},
            "hem": {"edges": [{"panel": "a", "edge": "bottom"}], "machine": {"pitch": 0.01, "tension": 10}},
        },
        "seams": {"join": ["left", "right"]},
    }


@pytest.mark.parametrize("steps", [5, 10])
def test_mirrored_pleats_clear_at_both_resolutions(steps: int) -> None:
    pattern = _pattern(steps)
    sheet, report = garment.garment_assemble(pattern=pattern)
    assert not mesh.intersecting_faces(sheet)["crossing"].size
    assert not report["warnings"]
    assert all(a == b for a, b in report["seams"]["join"])
    fabric = Data(
        {"stretch_n_m": [100, 140], "shear_n_m": 30, "bend_nm": 0.001, "density_kg_m2": 0.2, "thickness_m": 0.001}
    )
    parts, _ = garment.garment_prepare_soft(sheet, fabric)
    assert len(parts["body"].value["tri_rest"]) == len(sheet.face["id"])


def test_fold_shading_splits_corners_but_keeps_one_station() -> None:
    sheet, report = garment.garment_assemble(pattern=_pattern(5, 0))
    line = report["construction"]["a"]["creases"][0]
    pid = report["panel_point_ids"]["a"][line[2]]
    corners = sheet.point["id"][sheet.corner["point"]] == pid
    normals = np.unique(sheet.corner["normal"][corners], axis=0)
    assert len(normals) == 2
    assert normals[0] @ normals[1] < -0.9
    assert np.count_nonzero(sheet.point["id"] == pid) == 1


@pytest.mark.parametrize("steps", [5, 10])
def test_lining_fits_inside_narrowing_returns(steps: int) -> None:
    sheet, _ = garment.garment_assemble(pattern=_pattern(steps, 0))
    assert not mesh.intersecting_faces(sheet)["crossing"].size
    shell = garment.garment_shell(sheet, thickness_m=0.001)
    assert not mesh.intersecting_faces(shell)["crossing"].size
    assert garment.garment_measure(shell)["self_crossings"] == 0
    outer, inner = np.split(shell.point["position"], 2)
    np.testing.assert_array_equal(outer, sheet.point["position"])
    thickness = np.linalg.norm(outer - inner, axis=1)
    assert thickness.min() > 0
    assert np.median(thickness) == pytest.approx(0.001, abs=1e-7)
    tri = packing.triangles(shell)
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert np.all(counts == 2)


def test_lining_and_rim_inherit_attributes_at_the_source_edge() -> None:
    sheet, _ = garment.garment_assemble(pattern=_pattern(5, 0))
    n = len(sheet.point["id"])
    count = len(sheet.face["id"])
    sheet = sheet.replace(
        point={
            "skin_joint": np.tile([0, 1], (n, 1)),
            "skin_weight": np.tile([0.25, 0.75], (n, 1)),
            "morph/lift": sheet.point["position"] * 0.01,
        },
        face={"material": np.arange(count), "region/trim": np.arange(count) % 2 == 0},
    )
    shell = garment.garment_shell(sheet, thickness_m=0.001)
    for key in ("skin_joint", "skin_weight", "morph/lift", "rest"):
        np.testing.assert_array_equal(shell.point[key], np.concatenate([sheet.point[key]] * 2))
    np.testing.assert_array_equal(shell.corner["normal"][: 3 * count], sheet.corner["normal"])
    np.testing.assert_array_equal(shell.edge["seam"], np.tile(sheet.edge["seam"], 2))
    seams = shell.edge["point"].reshape(2, -1, 2)
    np.testing.assert_array_equal(np.sort(seams[0], axis=1), np.sort(seams[1] - n, axis=1))
    for key in ("material", "region/trim", "region/a", "region/b"):
        np.testing.assert_array_equal(shell.face[key][: 2 * count], np.tile(sheet.face[key], 2))
        source = shell.face["material"][2 * count :]
        np.testing.assert_array_equal(shell.face[key][2 * count :], sheet.face[key][source])
    outer = packing.triangles(sheet)
    for rim, parent in zip(packing.triangles(shell)[2 * count :], source, strict=True):
        assert set(rim % n) < set(outer[parent])


@pytest.mark.parametrize(("width", "reason"), [(0.1, "too short"), (1.0, "too long")])
def test_knife_capacity_names_the_cut_and_interval(width: float, reason: str) -> None:
    pattern = _pattern(5)
    pattern["panels"]["b"]["rest"] = [width, 0.38]
    with pytest.raises(
        ValueError, match=rf"panel b: row 0, repeat 0.*{reason}.*pitch=.*available=.*span\(0\)=.*span\(pitch\)="
    ):
        garment.garment_assemble(pattern=pattern)


def test_assembly_warns_about_crossing_panels_by_face_id() -> None:
    a = {"rows": [[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]], "rest": [1, 1]}
    b = {"rows": [[[0.3, 1, 1], [0.3, 1, -1]], [[0.3, 0, 1], [0.3, 0, -1]]], "rest": [2, 1]}
    sheet, report = garment.garment_assemble(pattern={"panels": {"a": a, "b": b}})
    (warning,) = report["warnings"]
    assert "self-crossings" in warning
    first = garment.garment_measure(sheet)["first_self"]
    assert all(str(face) in warning for face in first)
    assert mesh.locate(sheet, first)


def test_panel_metrics_follow_authored_faces_and_flat_cut() -> None:
    pattern = _pattern(5, 0)
    sheet, _ = garment.garment_assemble(pattern=pattern)
    ids = np.arange(len(sheet.face["id"]), dtype=np.uint64) + 2**63
    sheet = sheet.replace(face={"id": ids})
    report = garment.garment_measure(sheet, pattern=pattern)
    panel = report["panels"]["a"]
    strain = panel["strain"]
    assert strain["face_id"] == panel["worst"]["face_id"]
    assert set(panel["worst_edge"]["ends"]) <= set(sheet.point["id"])
    values = np.array(report["face_strain"])
    assert values[sheet.face["region/a"]].max() == pytest.approx(strain["max"])
    assert values[ids == strain["face_id"]].item() == pytest.approx(strain["max"])
    for faces in (panel["stack"]["worst"], report["interfaces"]["hem"]["threads"][0]["worst"]):
        assert set(faces) <= set(ids[sheet.face["region/a"]])
        assert mesh.locate(sheet, faces)


def test_polygon_strain_and_selected_collider_use_uint64_ids() -> None:
    ids = [2**63 + 1, 2**63 + 3]
    body = Geometry.polygons(
        [[x, y, 0] for y in (0, 1) for x in range(3)],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        face_ids=ids,
    ).replace(face={"region/target": [False, True]})
    sheet = Geometry.polygons([[1.1, 0.6, -1], [1.3, 0.7, 1], [1.1, 0.8, 1]], [0, 1, 2], face_ids=[2**63 + 5])
    (contact,) = garment.garment_measure(
        sheet, contacts=[{"part": "body", "side": "normal", "region": "target"}], body=body
    )["contacts"]
    assert contact["first"] == [2**63 + 5, ids[1]]
    assert contact["worst"]["other_face_id"] == ids[1]
    assert mesh.locate(body, [contact["worst"]["other_face_id"]])
    moved = body.point["position"].copy()
    moved[5, 0] += 1
    report = garment.garment_measure(body.replace(point={"position": moved}), body)
    assert report["strain"]["face_id"] == ids[1]
    assert report["face_strain"] == pytest.approx([0, 1])


@pytest.mark.parametrize("steps", [7, 8, 12, 13])
@pytest.mark.parametrize("twist", [0.0, 0.3])
@pytest.mark.parametrize("reverse", [False, True])
def test_partial_refinement_keeps_all_return_layers_aligned(steps: int, twist: float, *, reverse: bool) -> None:
    pattern = _pattern(steps, twist)
    for name, panel in pattern["panels"].items():
        panel["pleat"]["reverse"] = (name == "a") == reverse
    sheet, report = garment.garment_assemble(pattern=pattern)
    assert not mesh.intersecting_faces(sheet)["crossing"].size
    assert not report["warnings"]
    assert len(report["panel_point_ids"]["a"]) == 7 * (3 * steps + 1)
    shell = garment.garment_shell(sheet, thickness_m=0.001)
    assert garment.garment_measure(shell)["self_crossings"] == 0


def _checked_shell(sheet: Geometry, depth: float) -> Geometry:
    assert not mesh.intersecting_faces(sheet, touch=0)["crossing"].size
    triangles = packing.triangles(sheet)
    marked = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    marked = np.unique(np.sort(marked, axis=1), axis=0)
    sheet = sheet.replace(
        point={"morph/shift": sheet.point["position"] * 0.01},
        face={"material": np.arange(len(sheet.face["id"])), "region/stripe": np.arange(len(sheet.face["id"])) % 2 == 0},
        edge={"point": marked, "seam": np.ones(len(marked), bool)},
    )
    shell: Geometry = garment.garment_shell(sheet, thickness_m=depth)
    for source, output in [(sheet.point, shell.point), (sheet.face, shell.face), (sheet.corner, shell.corner)]:
        for key, column in source.items():
            np.testing.assert_array_equal(output[key][: len(column)], column)
    assert not mesh.intersecting_faces(shell, touch=0)["crossing"].size
    faces = packing.triangles(shell)
    xyz = shell.point["position"]
    a, b, c = xyz[faces].transpose(1, 0, 2)
    assert np.all(np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0)
    assert len(np.unique(xyz, axis=0)) == len(xyz)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    directed = {tuple(edge) for edge in edges}
    assert len(directed) == len(edges)
    assert all((j, i) in directed for i, j in directed)
    assert np.all(shell.edge["seam"])
    assert all(tuple(pair) in directed for pair in shell.edge["point"])
    assert len(shell.edge["point"]) == 2 * len(marked)
    for ids in (shell.point["id"], shell.face["id"]):
        assert ids.dtype == np.uint64
        assert len(np.unique(ids)) == len(ids)
    np.testing.assert_array_equal(shell.face["region/stripe"], sheet.face["region/stripe"][shell.face["material"]])
    return shell


def _check_lining_quads(sheet: Geometry, shell: Geometry) -> None:
    count = len(sheet.face["id"])
    pairs = packing.triangles(shell)[2 * count : 4 * count].reshape(-1, 2, 3)
    intact = np.array([len(set(first) & set(second)) == 2 for first, second in pairs])
    parents = np.repeat(np.arange(count), np.where(intact, 1, 2))
    wall = slice(count, count + len(parents))
    np.testing.assert_array_equal(shell.face["size"][wall], np.where(intact[parents], 4, 3))
    np.testing.assert_array_equal(shell.face["material"][wall], parents)
    assert shell.face["region/lining"][wall].all()
    assert not shell.face["region/rim"][wall].any()


@pytest.mark.parametrize("ys", [(50, 75, 100), (0, 25, 50)])
@pytest.mark.parametrize("depth", [0.0001, 0.001])
def test_folded_quads_keep_only_intact_lining_fans(ys: tuple[int, int, int], depth: float) -> None:
    points = [[x / 1000, y / 1000, z / 1000] for y in ys for x, z in [(-30, 0), (0, 0), (-30, -3)]]
    cells = [[j, j + 1, j + 4, j + 3] for j in (0, 1, 3, 4)]
    sheet = Geometry.polygons(points, cells, 4, face_ids=[2**63 + j for j in range(4)])
    shell = _checked_shell(sheet, depth)
    _check_lining_quads(sheet, shell)
    assert garment.garment_measure(shell)["self_crossings"] == 0


@pytest.mark.parametrize("quads", [False, True])
@pytest.mark.parametrize(
    ("steps", "twist", "intervals"), [(5, 0.31, None), (7, 0.31, None), (9, 0.3, [7, 9, 11]), (7, 0.5, None)]
)
@pytest.mark.parametrize("depth", [0.0001, 0.001])
def test_twisted_fold_lining_keeps_outer_surface_and_closes_the_fold(
    steps: int, twist: float, intervals: list[int] | None, depth: float, *, quads: bool
) -> None:
    pattern = _pattern(steps, twist)
    if intervals:
        for panel in pattern["panels"].values():
            panel["pleat"]["intervals"] = intervals
    sheet, report = garment.garment_assemble(pattern=pattern)
    assert not report["warnings"]
    if quads:
        # Fan from the shared diagonal without changing either triangle's winding.
        pairs = packing.triangles(sheet).reshape(-1, 2, 3)
        cells = np.column_stack((pairs[:, 0, [2, 0, 1]], pairs[:, 1, 2]))
        regions = {key: values[::2] for key, values in sheet.face.items() if key.startswith("region/")}
        sheet = Geometry.polygons(
            sheet.point["position"], cells, 4, point_ids=sheet.point["id"], face_ids=sheet.face["id"][::2]
        ).replace(face=regions)
    shell = _checked_shell(sheet, depth)
    if quads:
        _check_lining_quads(sheet, shell)
    assert garment.garment_measure(shell, pattern=pattern)["self_crossings"] == 0
