"""Kernel mesh packing keeps every element's columns, including names several elements share."""

import numpy as np

import kata
from kata.algorithms import curve, surface
from kata.core import packing
from kata.core.value import Geometry
from kata.kernels import native

SQUARE = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]


def _shared_names() -> Geometry:
    return Geometry.polygons(SQUARE, [0, 1, 2, 0, 2, 3]).replace(
        point={"color": np.full((4, 3), 0.25, dtype=np.float32), "curve_group": np.arange(4, dtype=np.int32)},
        corner={"color": np.full((6, 4), 0.75, dtype=np.float32)},
        face={"curve_group": np.array([7, 8], dtype=np.int32), "region/lip": np.array([True, False])},
        edge={
            "point": np.array([[0, 1], [2, 1]], dtype=np.uint32),
            "curve_group": np.array([5, 6], dtype=np.int32),
            "region/lip": np.array([False, True]),
        },
    )


def _assert_same_columns(actual: Geometry, expected: Geometry) -> None:
    for element in ("point", "corner", "face", "edge"):
        columns = getattr(expected, element)
        held = getattr(actual, element)
        assert held.keys() >= columns.keys(), element
        for name, column in columns.items():
            np.testing.assert_array_equal(held[name], column, err_msg=f"{element}.{name}")


def test_same_named_columns_survive_packing_and_a_kernel() -> None:
    geometry = _shared_names()
    _assert_same_columns(packing.to_geometry(packing.from_geometry(geometry)), geometry)
    mesh = native.pose_skin(packing.from_geometry(geometry), [], {}, bake=False)
    _assert_same_columns(packing.to_geometry(mesh), geometry)


def test_export_writes_the_corner_color_and_reports_the_point_color() -> None:
    _, report = kata.export_glb({"part/sheet": _shared_names()})
    assert any("color@point" in loss for loss in report["losses"])
    assert not any("color@corner" in loss for loss in report["losses"])


def test_curve_kernels_keep_point_and_edge_columns_of_one_name() -> None:
    line = Geometry.polygons([[0, 0, 0], [0, 1, 0], [0, 2, 0]], []).replace(
        point={"curve_group": np.array([3, 3, 4], dtype=np.int32)},
        edge={
            "point": np.array([[0, 1], [1, 2]], dtype=np.uint32),
            "curve_group": np.array([1, 2], dtype=np.int32),
        },
    )
    curled, _ = curve.curve_field_deform(line, wave_amplitude=0.1)
    assert curled.point["curve_group"].tolist() == [3, 3, 4]
    assert curled.edge["curve_group"].tolist() == [1, 2]


def test_scatter_reads_the_face_region_when_an_edge_region_shares_its_name() -> None:
    roots, _ = surface.scatter_points(_shared_names(), count=16, region_attr="lip", seed=1)
    assert set(np.unique(roots.point["region"])) <= {0, 1}
