"""Kernel mesh packing keeps every element's columns, including names several elements share."""

from unittest.mock import Mock

import numpy as np
import pytest

import kata
from kata.algorithms import curve, surface
from kata.core import packing
from kata.core.packing.mesh import _add_column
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


@pytest.mark.parametrize(("name", "maximum"), [("stiffness", 1), ("bending_scale", 20)])
def test_unpack_reduces_all_copies_before_selecting_representative_rows(name: str, maximum: int) -> None:
    split = Geometry.polygons([SQUARE[i] for i in [0, 1, 2, 0, 2, 3]], range(6), point_ids=[0, 1, 2, 0, 2, 3])
    packed = packing.from_geometry(split)
    for pair in ([0, maximum], [maximum, 0]):
        values = np.array([pair[0], 0, pair[1], pair[1], pair[0], 0], dtype=np.float32)
        packed["attributes"][name] = {"level": "point", "values": values[:, None]}
        out = packing.to_geometry(packed)
        np.testing.assert_array_equal(out.point[name], [maximum, 0, maximum, 0])
        values[3] = -1
        with pytest.raises(ValueError, match=name):
            packing.to_geometry(packed)


def test_same_named_columns_survive_packing_and_a_kernel() -> None:
    geometry = _shared_names()
    _assert_same_columns(packing.to_geometry(packing.from_geometry(geometry)), geometry)
    mesh = native.pose_skin(packing.from_geometry(geometry), [], {}, bake=False)
    _assert_same_columns(packing.to_geometry(mesh), geometry)


def test_an_edge_that_a_column_does_not_list_has_nothing_in_it() -> None:
    mesh = packing.from_geometry(_shared_names())
    lines, groups = mesh["attributes"]["region/lip@edge"], mesh["attributes"]["curve_group@edge"]
    mesh["attributes"]["region/lip@edge"] = {**lines, "values": lines["values"][1:], "edges": lines["edges"][1:]}
    mesh["attributes"]["curve_group@edge"] = {**groups, "values": groups["values"][:1], "edges": groups["edges"][:1]}
    edge = packing.to_geometry(mesh).edge
    assert edge["curve_group"].tolist() == [5, -1]
    assert edge["region/lip"].tolist() == [False, True]


def test_export_writes_the_corner_color_and_reports_the_point_color() -> None:
    _, report = kata.export_glb({"part/sheet": _shared_names()})
    (loss,) = [loss for loss in report["losses"] if "color" in loss]
    assert "color (point)" in loss
    assert "color (corner)" not in loss
    assert not any("@" in line for line in report["losses"])


def test_the_first_element_holds_the_bare_name_and_repeats_replace_their_own() -> None:
    assert packing.from_geometry(_shared_names())["attributes"]["color"]["level"] == "point"
    columns: dict[str, dict[str, object]] = {}
    for element, value in (("point", 1), ("point", 2), ("corner", 3), ("corner", 4), ("point", 5)):
        _add_column(columns, "color", {"level": element, "values": value})
    assert {key: spec["values"] for key, spec in columns.items()} == {"color": 5, "color@corner": 4}


def test_a_crease_beside_a_face_column_of_its_name_still_sharpens() -> None:
    edge = {"point": np.array([[0, 1]], dtype=np.uint32), "crease": np.array([1.0], dtype=np.float32)}
    creased = Geometry.polygons(SQUARE, [[0, 1, 2, 3]], 4).replace(edge=edge)
    shared = creased.replace(face={"crease": np.array([0.5], dtype=np.float32)})
    plain, _ = surface.subd_evaluate(creased, level=1)
    beside, _ = surface.subd_evaluate(shared, level=1)
    np.testing.assert_array_equal(beside.point["position"], plain.point["position"])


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


def test_many_named_lines_cost_one_look_at_the_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    grid = Geometry.polygons(
        [[i % 5, i // 5, 0] for i in range(25)],
        [[i, i + 1, i + 6, i + 5] for i in range(20) if i % 5 != 4],
        4,
    )
    pairs = np.array([[i, i + 1] for i in range(24) if i % 5 != 4] + [[i, i + 5] for i in range(20)], np.uint32)
    lines = {f"region/{k}": np.arange(len(pairs)) == k for k in range(len(pairs))}
    named = grid.replace(edge={"point": pairs, **lines})
    look = Mock(wraps=packing.id_rows)
    monkeypatch.setattr("kata.core.packing.mesh.id_rows", look)
    counts, views = [], []
    for part in (grid.replace(edge={"point": pairs, "region/0": lines["region/0"]}), named):
        packed = packing.from_geometry(part)["attributes"]
        lists = {id(spec["edges"]) for name, spec in packed.items() if name.startswith("region/")}
        look.reset_mock()
        views.append(surface.subd_evaluate(part, level=2)[0])
        counts.append((len(lists), look.call_count))
    assert counts[0] == counts[1]
    np.testing.assert_array_equal(views[0].edge["region/0"], views[1].edge["region/0"])
    # Each edge became four, and each name is on those of its own.
    names = np.stack([views[1].edge[name] for name in lines])
    np.testing.assert_array_equal(names.sum(axis=1), 4)
    assert names.sum(axis=0).max() == 1
    x, y = views[1].point["position"][views[1].edge["point"][views[1].edge["region/0"]]].reshape(-1, 3)[:, :2].T
    assert x.max() < 1.1
    assert y.max() < 0.3
