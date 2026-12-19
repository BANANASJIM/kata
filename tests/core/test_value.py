"""Standard attributes and round-trip packing between Kata values and native kernels."""

import numpy as np
import pytest

from kata import _kata, packing, standard, value
from kata.algorithms import connect, shape, simulate
from kata.kernels import native
from kata.value import Geometry, Skeleton


def _rich_geometry() -> Geometry:
    """A quad and a triangle sharing a seam edge, with an unused point and every registered attribute."""
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.5, 0.0],
            [5.0, 5.0, 5.0],
        ],
        dtype=np.float32,
    )
    point_ids = np.array([50, 10, 40, 20, 30, 99], dtype=np.uint64)
    corners = np.array([0, 1, 2, 3, 1, 4, 2], dtype=np.uint32)
    uvs = np.array(
        [
            [0.0, 0.0],
            [0.5, 0.0],
            [0.5, 1.0],
            [0.0, 1.0],
            [0.6, 0.0],
            [1.0, 0.5],
            [0.6, 1.0],
        ],
        dtype=np.float32,
    )
    normals = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    # Edges stored with smaller stable point ID first, matching native edge canonicalization.
    edges = np.array([[1, 2], [1, 0]], dtype=np.uint32)
    return Geometry(
        point={
            "id": point_ids,
            "position": positions,
            "rest": positions * 0.9,
            "morph/smile": np.array(
                [[0, 0, 0], [0, 0.1, 0], [0, 0.2, 0], [0, 0, 0], [0, 0.05, 0], [0, 0, 0]],
                dtype=np.float32,
            ),
            "skin_joint": np.array([[0, 1], [0, 1], [1, 0], [0, 0], [1, 1], [0, 0]], dtype=np.uint16),
            "skin_weight": np.array([[0.7, 0.3], [0.5, 0.5], [0.8, 0.2], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
            "custom": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32),
        },
        corner={
            "point": corners,
            "uv": uvs,
            "normal": normals,
            "tint": np.arange(21, dtype=np.float32).reshape(7, 3),
        },
        face={
            "id": np.array([700, 701], dtype=np.uint64),
            "size": np.array([4, 3], dtype=np.uint32),
            "region/front": np.array([True, False]),
            "region/side": np.array([False, True]),
            "material": np.array([0, 1], dtype=np.uint16),
        },
        edge={
            "point": edges,
            "crease": np.array([0.75, 0.0], dtype=np.float32),
            "seam": np.array([True, False]),
        },
        whole={
            "joints": ["root", "tip"],
            "materials": ["skin", "cloth"],
            "landmarks": {"pin": {"face": 700, "triangle": 0, "barycentric": [0.5, 0.25, 0.25]}},
            "deliver": True,
            "soft": {"kind": "rigid"},
        },
    )


def test_standard_attribute_lookup() -> None:
    assert standard.attribute(standard.GEOMETRY["point"], "position")["type"] == "float32"
    assert standard.attribute(standard.GEOMETRY["point"], "morph/smile")["transfer"] == "linear"
    assert standard.attribute(standard.GEOMETRY["face"], "region/head")["type"] == "bool"
    assert standard.attribute(standard.GEOMETRY["point"], "morph") == {}
    assert standard.attribute(standard.GEOMETRY["face"], "region") == {}
    assert standard.attribute(standard.GEOMETRY["point"], "unknown") == {}


def test_geometry_round_trips_all_attributes_across_native_part() -> None:
    original = _rich_geometry()
    part = native._part(packing.from_geometry(original))  # noqa: SLF001
    # Points 1 and 2 split at the seam, so 6 points become 8 native vertices.
    assert len(part.positions) == 8
    assert part.attribute_specs["region/front"]["type"] == "i32"
    assert part.attribute_specs["region/front"]["carry"] == "majority"
    assert part.attribute_specs["seam"]["type"] == "i32"
    assert part.attribute_specs["crease"]["carry"] == "edge_split"
    assert part.attribute_specs["rest"]["carry"] == "linear"

    rebuilt = packing.to_geometry(native._mesh(part), original.whole)  # noqa: SLF001
    for element in standard.ELEMENTS:
        before, after = getattr(original, element), getattr(rebuilt, element)
        assert after.keys() == before.keys()
        for name, expected in before.items():
            assert after[name].dtype == expected.dtype
            assert np.array_equal(after[name], expected), f"{element}/{name}"
    assert dict(rebuilt.whole) == dict(original.whole)
    assert value.digest(rebuilt) == value.digest(original)


def test_triangle_part_without_polygon_sizes_converts_to_geometry() -> None:
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    indices = np.array([[0, 1, 2]], dtype=np.uint32)
    part = _kata.Part(positions, indices)
    assert part.polygon_sizes is None
    geometry = packing.to_geometry(native._mesh(part))  # noqa: SLF001
    assert np.array_equal(geometry.face["size"], np.array([3], dtype=np.uint32))
    assert np.array_equal(geometry.corner["point"], np.array([0, 1, 2], dtype=np.uint32))
    assert np.array_equal(geometry.point["position"], positions)


def test_empty_geometry_packs_and_unpacks() -> None:
    empty = Geometry(
        point={"id": np.empty(0, np.uint64), "position": np.empty((0, 3), np.float32)},
        corner={"point": np.empty(0, np.uint32), "uv": np.empty((0, 2), np.float32)},
        face={"id": np.empty(0, np.uint64), "size": np.empty(0, np.uint32)},
    )
    packed = packing.from_geometry(empty)
    assert packed["indices"].dtype == np.uint32
    rebuilt = packing.to_geometry(native._mesh(native._part(packed)))  # noqa: SLF001
    assert len(rebuilt.point["id"]) == 0
    assert rebuilt.corner["uv"].shape == (0, 2)


def test_edge_attributes_with_different_edge_sets_and_orders_unify() -> None:
    part = native._part(  # noqa: SLF001
        {
            "positions": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            "indices": np.array([[0, 1, 2]], dtype=np.uint32),
            "point_ids": np.array([50, 10, 40], dtype=np.uint64),
            "face_ids": np.array([700], dtype=np.uint64),
            "attributes": {
                "crease": {
                    "values": np.array([0.75], dtype=np.float32),
                    "level": "edge",
                    "carry": "edge_split",
                    "edges": np.array([[10, 40]], dtype=np.uint64),
                },
                "seam": {
                    "values": np.array([True, False]),
                    "level": "edge",
                    "carry": "edge_split",
                    "edges": np.array([[10, 50], [10, 40]], dtype=np.uint64),
                },
            },
        }
    )
    geometry = packing.to_geometry(native._mesh(part))  # noqa: SLF001
    edge_ids = [tuple(int(x) for x in pair) for pair in geometry.point["id"][geometry.edge["point"]]]
    by_edge = {
        pair: (float(c), bool(s))
        for pair, c, s in zip(edge_ids, geometry.edge["crease"], geometry.edge["seam"], strict=True)
    }
    assert by_edge == {(10, 40): (0.75, False), (10, 50): (0.0, True)}

    # Unsorted / reversed edge rows from a kernel mesh are canonicalized and deduplicated.
    reversed_edges = packing.to_geometry(
        {
            "positions": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            "indices": np.array([[0, 1, 2]], dtype=np.uint32),
            "point_ids": np.array([50, 10, 40], dtype=np.uint64),
            "face_ids": np.array([700], dtype=np.uint64),
            "attributes": {
                "crease": {
                    "values": np.array([0.5], dtype=np.float32),
                    "level": "edge",
                    "edges": np.array([[40, 10]], np.uint64),
                },
                "seam": {"values": np.array([True]), "level": "edge", "edges": np.array([[10, 40]], np.uint64)},
            },
        }
    )
    assert len(reversed_edges.edge["point"]) == 1
    assert float(reversed_edges.edge["crease"][0]) == pytest.approx(0.5)
    assert bool(reversed_edges.edge["seam"][0]) is True


def test_triangle_faces_maps_each_fanned_triangle_to_its_polygon_row() -> None:
    geom = _rich_geometry()
    assert packing.triangle_faces(geom).tolist() == [0, 0, 1]


def test_part_level_attributes_are_skipped_by_to_geometry() -> None:
    part = native._part(  # noqa: SLF001
        {
            "positions": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            "indices": np.array([[0, 1, 2]], dtype=np.uint32),
            "point_ids": np.array([10, 20, 30], dtype=np.uint64),
            "attributes": {"soft_moduli_n_m": {"values": [[20.0, 40.0]], "level": "part"}},
        }
    )
    geometry = packing.to_geometry(native._mesh(part))  # noqa: SLF001
    for element in standard.ELEMENTS:
        assert "soft_moduli_n_m" not in getattr(geometry, element)


def test_follow_inherits_support_morphs_across_uv_seam() -> None:
    support = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.0, 0.1, 0.0]],
        [0, 1, 2, 3],
        4,
    ).replace(point={"morph/lift": np.array([[0.0, 0.0, 0.02]] * 4, dtype=np.float32)})
    driven = Geometry.polygons(
        [[0.0, 0.0, 0.01], [0.05, 0.0, 0.01], [0.1, 0.0, 0.01], [0.0, 0.1, 0.01], [0.05, 0.1, 0.01], [0.1, 0.1, 0.01]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[10, 11, 12, 13, 14, 15],
    ).replace(
        corner={"uv": [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0], [0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]]},
        whole={"deliver": True},
    )
    binding = connect.bind(
        driven,
        connections=[{"id": "attach", "support": "base", "point_ids": [10, 11, 12, 13, 14, 15], "morphs": True}],
        base=support,
    )
    moved, _ = connect.follow(driven, binding, base=support)
    assert "morph/lift" in moved.point
    assert moved.point["morph/lift"].shape == (6, 3)
    assert moved.point["morph/lift"] == pytest.approx(np.tile([0.0, 0.0, 0.02], (6, 1)), abs=1e-4)
    assert np.array_equal(moved.corner["uv"], driven.corner["uv"])
    assert dict(moved.whole) == {"deliver": True}


def test_soft_solve_returns_unique_points_for_seam_split_geometry() -> None:
    sheet = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.05, 0.0], [0.05, 0.05, 0.0], [0.1, 0.05, 0.0]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[100, 101, 102, 103, 104, 105],
    ).replace(
        corner={"uv": [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0], [0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]]},
    )
    assert len(packing.from_geometry(sheet)["positions"]) == 8
    soft = simulate.soften(sheet, material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0})
    results, _ = simulate.soft_solve(
        bodies={"sheet": {"fixed": [100, 102, 103, 105]}},
        iterations=50,
        tolerance_n=1e-6,
        sheet=soft,
    )
    result = results["sheet"]
    assert np.array_equal(result.arrays["id"], sheet.point["id"])
    assert result.arrays["position"].shape == (6, 3)
    assert result.arrays["position"].dtype == np.float32
    placed, report = shape.place(soft, result)
    assert report == {"moved": 6, "missing": []}
    assert np.array_equal(placed.corner["uv"], sheet.corner["uv"])


def test_skeleton_round_trips_across_native_skeleton() -> None:
    binds = np.stack([np.eye(4, dtype=np.float32) for _ in range(4)])
    binds[1, 1, 3] = -0.1
    binds[2, 0, 3] = -0.2
    binds[3, 0, 3] = 0.2
    skeleton = Skeleton(
        ("pelvis", "spine", "arm.L", "arm.R"),
        {
            "parent": [-1, 0, 1, 1],
            "translation": [[0.0, 0.9, 0.0], [0.0, 0.1, 0.0], [0.2, 0.3, 0.0], [-0.2, 0.3, 0.0]],
            "rotation": [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.1, 0.995], [0.0, 0.0, -0.1, 0.995]],
            "scale": [[1.0, 1.0, 1.0], [1.0, 1.05, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
            "inherit_scale": [True, False, True, True],
            "follow": [-1, -1, -1, 2],
            "inverse_bind": binds,
        },
    )
    native_rig = native._skeleton(packing.from_skeleton(skeleton))  # noqa: SLF001
    rebuilt = packing.to_skeleton(native._rig(native_rig))  # noqa: SLF001
    assert rebuilt.names == skeleton.names
    for name in ("parent", "translation", "rotation", "scale", "inverse_bind"):
        assert rebuilt.joint[name].dtype == skeleton.joint[name].dtype
        assert np.array_equal(rebuilt.joint[name], skeleton.joint[name]), name
    assert np.array_equal(rebuilt.joint["inherit_scale"], np.ones(4, dtype=bool))
    assert np.array_equal(rebuilt.joint["follow"], np.full(4, -1, dtype=np.int32))
    again = packing.to_skeleton(native._rig(native._skeleton(packing.from_skeleton(rebuilt))))  # noqa: SLF001
    assert value.digest(again) == value.digest(rebuilt)
