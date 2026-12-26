"""Polygon identity and material coordinates survive sewing and lining."""

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import garment, mesh


@pytest.mark.parametrize("depth", [0.0, 0.002])
def test_shell_keeps_polygon_ids_on_their_own_corners(depth: float) -> None:
    sheet = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]],
        [[0, 1, 2, 3], [1, 4, 5, 2]],
        4,
        face_ids=[123, 987],
    ).replace(
        face={"material": [7, 11], "region/r": [False, True]},
        corner={"uv": np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (2, 1))},
    )
    shell = garment.garment_shell(sheet, thickness_m=depth)
    (right,) = mesh.locate(shell, [987])
    np.testing.assert_allclose(right["position"], [1.5, 0.5, 0])
    for key, column in sheet.face.items():
        np.testing.assert_array_equal(shell.face[key][:2], column)
    for key, column in sheet.corner.items():
        np.testing.assert_array_equal(shell.corner[key][:8], column)
    if depth:
        np.testing.assert_array_equal(shell.face["size"][2:4], [4, 4])
        np.testing.assert_array_equal(shell.face["material"][2:4], [7, 11])
        np.testing.assert_array_equal(shell.face["region/r"][2:4], [False, True])
        np.testing.assert_array_equal(shell.face["region/lining"].nonzero()[0], [2, 3])
        assert shell.face["region/rim"].sum() == 12
        assert not mesh.intersecting_faces(shell)["crossing"].size
        assert len(np.unique(shell.face["id"])) == len(shell.face["id"])


@pytest.mark.parametrize("weld", [False, True])
def test_closed_panel_uses_both_material_banks(*, weld: bool) -> None:
    ring = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
    rows = [[[x, y, z] for x, z in ring] for y in [1, 0]]
    pattern = {
        "panels": {"tube": {"rows": rows, "rest": [4, 1]}},
        "interfaces": {side: {"edges": [{"panel": "tube", "edge": side}]} for side in ["left", "right"]},
        "seams": {"close": ["left", "right"]},
    }
    sheet, _ = garment.garment_assemble(pattern=pattern, weld_seams=weld)
    report = garment.garment_measure(sheet, pattern=pattern)
    panel = report["panels"]["tube"]
    assert panel["area_m2"] == pytest.approx(4)
    np.testing.assert_allclose(report["face_strain"], 0, atol=1e-12)
    assert panel["strain"]["max"] == pytest.approx(0)
    assert panel["worst_edge"]["elastic"] == pytest.approx(0)
    assert panel["worst"]["face_id"] in sheet.face["id"]


@pytest.mark.parametrize("corners", [[1, 0, 2, 3], [2, 3, 1, 0]])
def test_pattern_strain_is_maximum_over_the_fan(corners: list[int]) -> None:
    pattern = {"panels": {"p": {"rows": [[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]], "rest": [1, 1]}}}
    sheet, _ = garment.garment_assemble(pattern=pattern)
    positions = sheet.point["position"].copy()
    positions[0, 0] -= 1
    quad = Geometry.polygons(positions, corners, 4, point_ids=sheet.point["id"], face_ids=[2**63 + 1]).replace(
        face={"region/p": [True]}
    )
    report = garment.garment_measure(quad, pattern=pattern)
    peak = report["panels"]["p"]["strain"]
    assert peak["face_id"] == 2**63 + 1
    assert peak["max"] == pytest.approx(1.288245611)
    assert report["face_strain"] == pytest.approx([peak["max"]])


def test_shell_refuses_degenerate_faces_and_nonmanifold_edges() -> None:
    flat = Geometry.polygons([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [0, 1, 2], face_ids=[987])
    with pytest.raises(ValueError, match=r"degenerate.*987"):
        garment.garment_shell(flat, thickness_m=0.002)
    triple = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 2, 0]],
        [[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        face_ids=[987, 654, 321],
    )
    with pytest.raises(ValueError, match=r"non-manifold.*321"):
        garment.garment_shell(triple, thickness_m=0.002)


def test_return_can_be_measured_from_either_cell_diagonal() -> None:
    cut = {
        "rows": [[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]],
        "resolution": [2, 6],
        "rest": [2, 1],
        "pleat": {"kind": "knife", "count": 1, "spacing": 0.01},
    }
    pattern = {"panels": {"p": cut}}
    sheet, _ = garment.garment_assemble(pattern=pattern)
    cells = [[i + 1, i, i + 6, i + 7] for i in range(5)]
    quads = Geometry.polygons(sheet.point["position"], cells, 4, point_ids=sheet.point["id"]).replace(
        face={"region/p": [True] * len(cells)}
    )
    report = garment.garment_measure(quads, pattern=pattern)
    assert report["panels"]["p"]["area_m2"] == pytest.approx(2)
    np.testing.assert_allclose(report["face_strain"], 0, atol=1e-5)
