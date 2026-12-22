"""Standard attributes and round-trip packing between Kata values and native kernels."""

import dataclasses
import gc
import weakref
from pathlib import Path

import numpy as np
import pytest

from kata import _kata
from kata.algorithms.skin import pose_skin
from kata.core import packing, standard, value
from kata.core.value import Geometry, Skeleton
from kata.kernels.native import conversion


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
    part = conversion._part(packing.from_geometry(original))  # noqa: SLF001
    # Points 1 and 2 split at the seam, so 6 points become 8 native vertices.
    assert len(part.positions) == 8
    assert part.attribute_specs["region/front"]["type"] == "i32"
    assert part.attribute_specs["region/front"]["carry"] == "majority"
    assert part.attribute_specs["seam"]["type"] == "i32"
    assert part.attribute_specs["crease"]["carry"] == "edge_split"
    assert part.attribute_specs["rest"]["carry"] == "linear"

    rebuilt = packing.to_geometry(conversion._mesh(part), original.whole)  # noqa: SLF001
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
    geometry = packing.to_geometry(conversion._mesh(part))  # noqa: SLF001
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
    rebuilt = packing.to_geometry(conversion._mesh(conversion._part(packed)))  # noqa: SLF001
    assert len(rebuilt.point["id"]) == 0
    assert rebuilt.corner["uv"].shape == (0, 2)


def test_edge_attributes_with_different_edge_sets_and_orders_unify() -> None:
    part = conversion._part(  # noqa: SLF001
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
    geometry = packing.to_geometry(conversion._mesh(part))  # noqa: SLF001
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
    part = conversion._part(  # noqa: SLF001
        {
            "positions": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            "indices": np.array([[0, 1, 2]], dtype=np.uint32),
            "point_ids": np.array([10, 20, 30], dtype=np.uint64),
            "attributes": {"soft_moduli_n_m": {"values": [[20.0, 40.0]], "level": "part"}},
        }
    )
    geometry = packing.to_geometry(conversion._mesh(part))  # noqa: SLF001
    for element in standard.ELEMENTS:
        assert "soft_moduli_n_m" not in getattr(geometry, element)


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
    packed = packing.from_skeleton(skeleton)
    assert "inherit_scales" in packed
    assert "follows" in packed
    native_rig = conversion._skeleton(packed)  # noqa: SLF001
    rebuilt = packing.to_skeleton(conversion._rig(native_rig))  # noqa: SLF001
    assert rebuilt.names == skeleton.names
    for name in ("parent", "translation", "rotation", "scale", "inherit_scale", "follow", "inverse_bind"):
        assert rebuilt.joint[name].dtype == skeleton.joint[name].dtype
        assert np.array_equal(rebuilt.joint[name], skeleton.joint[name]), name
    assert value.digest(rebuilt) == value.digest(skeleton)
    again = packing.to_skeleton(conversion._rig(conversion._skeleton(packing.from_skeleton(rebuilt))))  # noqa: SLF001
    assert value.digest(again) == value.digest(rebuilt)

    # Omitting optional fields still defaults inherit_scale to True and follow to -1.
    bare_dict = {k: v for k, v in packed.items() if k not in ("inherit_scales", "follows")}
    bare = packing.to_skeleton(conversion._rig(conversion._skeleton(bare_dict)))  # noqa: SLF001
    assert np.array_equal(bare.joint["inherit_scale"], np.ones(4, dtype=bool))
    assert np.array_equal(bare.joint["follow"], np.full(4, -1, dtype=np.int32))


@pytest.mark.parametrize("mode", ["no_corner_attrs", "seamless", "seamed"])
def test_unordered_ids_round_trip_across_packing_modes(mode: str) -> None:
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    point_ids = np.array([900, 10, 400, 77], dtype=np.uint64)
    face_ids = np.array([5000, 12], dtype=np.uint64)
    corners = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    geom = Geometry(
        point={"id": point_ids, "position": positions},
        corner={"point": corners},
        face={"id": face_ids, "size": np.array([3, 3], dtype=np.uint32)},
    )
    if mode == "seamless":
        geom = geom.replace(
            corner={
                "uv": np.array(
                    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                    dtype=np.float32,
                )
            }
        )
    elif mode == "seamed":
        geom = geom.replace(
            corner={
                "uv": np.array(
                    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.25, 0.0], [0.75, 1.0], [0.0, 1.0]],
                    dtype=np.float32,
                )
            }
        )
    packed = packing.from_geometry(geom)
    assert packed["indices"].flags.writeable is False
    rebuilt_direct = packing.to_geometry(packed, geom.whole)
    rebuilt_native = packing.to_geometry(conversion._mesh(conversion._part(packed)), geom.whole)  # noqa: SLF001
    for rebuilt in (rebuilt_direct, rebuilt_native):
        assert np.array_equal(rebuilt.point["id"], point_ids)
        assert np.array_equal(rebuilt.face["id"], face_ids)
        assert value.digest(rebuilt) == value.digest(geom)


def test_to_geometry_merges_ordered_duplicate_and_interleaved_point_ids() -> None:
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    # Non-decreasing with duplicates.
    sorted_dups = packing.to_geometry(
        {
            "positions": positions[:4],
            "indices": np.array([[0, 1, 2], [0, 3, 2]], dtype=np.uint32),
            "point_ids": np.array([10, 20, 20, 30], dtype=np.uint64),
            "face_ids": np.array([1, 2], dtype=np.uint64),
        }
    )
    assert sorted_dups.point["id"].tolist() == [10, 20, 30]
    assert sorted_dups.corner["point"].tolist() == [0, 1, 1, 0, 2, 1]

    # Interleaved unordered duplicates.
    interleaved = packing.to_geometry(
        {
            "positions": positions,
            "indices": np.array([[0, 1, 2], [4, 3, 2]], dtype=np.uint32),
            "point_ids": np.array([40, 10, 20, 10, 40], dtype=np.uint64),
            "face_ids": np.array([9, 3], dtype=np.uint64),
        }
    )
    assert interleaved.point["id"].tolist() == [40, 10, 20]
    assert interleaved.corner["point"].tolist() == [0, 1, 2, 0, 1, 2]


def test_isolated_points_and_zero_face_point_cloud_round_trip() -> None:
    # Isolated points at start (0), middle (3), and end (6).
    positions = np.arange(21, dtype=np.float32).reshape(7, 3)
    point_ids = np.array([70, 10, 20, 80, 40, 50, 90], dtype=np.uint64)
    corners = np.array([1, 2, 4, 2, 5, 4], dtype=np.uint32)
    uvs_seamless = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]],
        dtype=np.float32,
    )
    uvs_seamed = uvs_seamless.copy()
    uvs_seamed[3] = [0.9, 0.1]

    for uvs in (uvs_seamless, uvs_seamed):
        geom = Geometry(
            point={"id": point_ids, "position": positions},
            corner={"point": corners, "uv": uvs},
            face={"id": np.array([300, 100], dtype=np.uint64), "size": np.array([3, 3], dtype=np.uint32)},
        )
        packed = packing.from_geometry(geom)
        unused_rows = np.isin(packed["point_ids"], [70, 80, 90])
        assert np.all(packed["uvs"][unused_rows] == 0.0)
        rebuilt = packing.to_geometry(conversion._mesh(conversion._part(packed)))  # noqa: SLF001
        assert value.digest(rebuilt) == value.digest(geom)

    # Zero-face point cloud with non-empty points and empty (0, 2) UV column.
    cloud = Geometry(
        point={
            "id": np.array([30, 10, 20], dtype=np.uint64),
            "position": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        },
        corner={"point": np.empty(0, dtype=np.uint32), "uv": np.empty((0, 2), dtype=np.float32)},
        face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
    )
    packed_cloud = packing.from_geometry(cloud)
    assert packed_cloud["indices"].shape == (0, 3)
    assert packed_cloud["indices"].dtype == np.uint32
    assert packed_cloud["uvs"].shape == (3, 2)
    assert np.all(packed_cloud["uvs"] == 0.0)
    rebuilt_cloud = packing.to_geometry(packed_cloud)
    assert value.digest(rebuilt_cloud) == value.digest(cloud)


def test_float_bitwise_splitting_and_nan_merging() -> None:
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    # Point 0 has +0.0 vs -0.0 (must split); point 1 has identical-bit NaN (must merge).
    uvs = np.array(
        [[0.0, 1.0], [np.nan, 2.0], [0.5, 0.5], [-0.0, 1.0], [np.nan, 2.0], [0.8, 0.8]],
        dtype=np.float32,
    )
    geom = Geometry(
        point={"id": np.array([10, 20, 30, 40], dtype=np.uint64), "position": positions},
        corner={"point": np.array([0, 1, 2, 0, 1, 3], dtype=np.uint32), "uv": uvs},
        face={"id": np.array([1, 2], dtype=np.uint64), "size": np.array([3, 3], dtype=np.uint32)},
    )
    packed = packing.from_geometry(geom)
    # 4 points + 1 split at point 0 = 5 vertices; point 1 NaNs merge.
    assert len(packed["positions"]) == 5
    rebuilt = packing.to_geometry(packed)
    assert not bool(np.signbit(rebuilt.corner["uv"][0, 0]))
    assert bool(np.signbit(rebuilt.corner["uv"][3, 0]))
    assert np.isnan(rebuilt.corner["uv"][1, 0])
    assert np.isnan(rebuilt.corner["uv"][4, 0])
    assert value.digest(rebuilt) == value.digest(geom)


def test_mixed_corner_dtypes_and_dimensions_round_trip() -> None:
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    corners = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    geom = Geometry(
        point={"id": np.array([4, 2, 8, 6], dtype=np.uint64), "position": positions},
        corner={
            "point": corners,
            "flag": np.array([True, False, True, False, True, False], dtype=bool),
            "pair_u16": np.array([[1, 2], [3, 4], [5, 6], [1, 2], [5, 7], [8, 9]], dtype=np.uint16),
            "weight_f64": np.array([0.1, 0.2, 0.3, 0.1, 0.3, 0.4], dtype=np.float64),
            "mat2": np.arange(24, dtype=np.float32).reshape(6, 2, 2),
        },
        face={"id": np.array([10, 20], dtype=np.uint64), "size": np.array([3, 3], dtype=np.uint32)},
    )
    packed = packing.from_geometry(geom)
    # Both shared points 0 and 2 differ across faces -> 4 + 2 = 6 vertices.
    assert len(packed["positions"]) == 6
    rebuilt = packing.to_geometry(packed)
    for name, expected in geom.corner.items():
        assert rebuilt.corner[name].dtype == expected.dtype
        assert rebuilt.corner[name].shape == expected.shape
        assert np.array_equal(rebuilt.corner[name], expected)
    assert value.digest(rebuilt) == value.digest(geom)


def test_all_split_hard_normals_and_mixed_polygons_round_trip() -> None:
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 2.0, 0.0],
        ],
        dtype=np.float32,
    )
    # Triangle (3), quad (4), pentagon (5) = 12 corners, 1 + 2 + 3 = 6 triangles; every point appears >= 2 times.
    corners = np.array([0, 1, 2, 0, 2, 3, 4, 4, 3, 1, 0, 2], dtype=np.uint32)
    # Distinct normal per corner forces 100% of points to split at every corner.
    normals = np.arange(36, dtype=np.float32).reshape(12, 3)
    geom = Geometry(
        point={"id": np.array([100, 200, 300, 400, 500], dtype=np.uint64), "position": positions},
        corner={"point": corners, "normal": normals},
        face={"id": np.array([11, 22, 33], dtype=np.uint64), "size": np.array([3, 4, 5], dtype=np.uint32)},
    )
    packed = packing.from_geometry(geom)
    assert len(packed["positions"]) == 12
    assert packed["indices"].shape == (6, 3)
    rebuilt = packing.to_geometry(conversion._mesh(conversion._part(packed)))  # noqa: SLF001
    assert value.digest(rebuilt) == value.digest(geom)


def _pack_ephemeral_geometry() -> weakref.ref[Geometry]:
    ephemeral = _rich_geometry()
    packed = packing.from_geometry(ephemeral)
    assert packed["indices"].flags.writeable is False
    return weakref.ref(ephemeral)


def test_pack_plan_cache_safety_replace_pack_and_gc() -> None:
    geom = _rich_geometry()
    skeleton = Skeleton(
        ("root", "tip"),
        {
            "parent": [-1, 0],
            "translation": [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "rotation": [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            "scale": [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
            "inherit_scale": [True, True],
            "follow": [-1, -1],
            "inverse_bind": np.stack([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)]),
        },
    )

    first_pack = packing.from_geometry(geom)
    assert first_pack["indices"].flags.writeable is False

    posed_a = pose_skin(geom, skeleton, morphs={"smile": 0.5})
    posed_b = pose_skin(geom, skeleton, morphs={"smile": 0.5})
    assert value.digest(posed_a) == value.digest(posed_b)

    marked = packing.marked_mesh(geom)
    marked["attributes"]["injected"] = {"values": np.zeros(1), "level": "face"}
    marked["positions"] = np.zeros_like(marked["positions"])
    second_pack = packing.from_geometry(geom)
    assert "injected" not in second_pack["attributes"]
    assert np.array_equal(second_pack["positions"], first_pack["positions"])
    assert "injected" not in packing.marked_mesh(geom)["attributes"]

    shifted = geom.replace(point={"position": geom.point["position"] + 2.0})
    shifted_pack = packing.from_geometry(shifted)
    assert np.allclose(shifted_pack["positions"], first_pack["positions"] + 2.0)

    assert [field.name for field in dataclasses.fields(geom)] == ["point", "corner", "face", "edge", "whole"]
    meta, arrays = value.pack(geom)
    unpacked = value.unpack(meta, arrays)
    assert isinstance(unpacked, Geometry)
    assert value.digest(unpacked) == value.digest(geom)
    assert np.array_equal(packing.from_geometry(unpacked)["positions"], first_pack["positions"])

    ref = _pack_ephemeral_geometry()
    gc.collect()
    assert ref() is None


def test_points_differ_large_uint64_ids_and_nan_equality() -> None:
    small = 1
    big_a = (1 << 63) + 1
    big_b = (1 << 63) + 2
    big_max = (1 << 64) - 1
    ids = np.array([small, big_a, big_b, big_max], dtype=np.uint64)
    pos_before = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [np.nan, 2.0, 0.0]], dtype=np.float32)
    pos_after = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [9.0, 0.0, 0.0], [np.nan, 2.0, 0.0]], dtype=np.float32)
    before = Geometry(point={"id": ids, "position": pos_before})
    after = Geometry(point={"id": ids, "position": pos_after})

    # Large uint64 IDs > 2^63 stay exact, including mixed-range tuples (< 2^63 and > 2^63 together).
    assert not value.points_differ(before, after, (big_a,))
    assert value.points_differ(before, after, (big_b,))
    assert not value.points_differ(before, after, (small, big_a))
    assert value.points_differ(before, after, (small, big_b))
    # Matching NaNs on float point attributes do not report a spurious diff.
    assert not value.points_differ(before, after, (big_max,))
    # Out-of-range ints and bools are ignored without raising OverflowError.
    assert not value.points_differ(before, after, (-1, 1 << 64, True))


def test_value_rejects_object_dtype_and_plain_ndarrays_and_roundtrips_pipe_keys(tmp_path: Path) -> None:
    from kata.core.store import Store, array_digest  # noqa: PLC0415

    obj_arr = np.array([{"a": 1}], dtype=object)
    with pytest.raises(TypeError, match="object dtype"):
        value.Data(arrays={"bad": obj_arr})
    with pytest.raises(TypeError, match="object dtype"):
        Geometry(point={"id": [0], "bad": obj_arr})
    with pytest.raises(TypeError, match="object-dtype"):
        Store().intern(obj_arr)
    with pytest.raises(TypeError, match="object-dtype"):
        array_digest(obj_arr)

    # Plain data converts np.generic scalars via .item() and rejects raw np.ndarray.
    scalar_data = value.Data({"f": np.float32(1.5), "i": np.int64(7), "b": np.bool_(1)})
    assert type(scalar_data.value["f"]) is float
    assert type(scalar_data.value["i"]) is int
    assert type(scalar_data.value["b"]) is bool
    assert len(value.digest(scalar_data)) == 64

    with pytest.raises(TypeError, match="NumPy arrays"):
        value.Data({"nested": [np.array([1, 2, 3])]})
    with pytest.raises(TypeError, match="NumPy arrays"):
        Geometry(whole={"arr": np.zeros(3)})

    # Keys containing "|" round-trip cleanly through value.save / value.load.
    piped = value.Data({"ok": 1}, {"a|b|c": np.array([1.0, 2.0], dtype=np.float32)})
    archive = tmp_path / "piped.npz"
    value.save(archive, {"": piped, "slot": piped}, extra={"tag": "v1"})
    loaded, extra = value.load(archive)
    assert extra == {"tag": "v1"}
    for key in ("", "slot"):
        loaded_item = loaded[key]
        assert isinstance(loaded_item, value.Data)
        np.testing.assert_array_equal(loaded_item.arrays["a|b|c"], piped.arrays["a|b|c"])


def test_polygons_rejects_non_finite_and_freeze_plain_rejects_bytes_sets_and_nan(tmp_path: Path) -> None:
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="finite"):
            Geometry.polygons([[bad, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2])

    for bad_plain in ({1, 2}, frozenset({1, 2}), b"abc", bytearray(b"abc"), memoryview(b"abc")):
        with pytest.raises(TypeError, match="not allowed in plain data"):
            value.Data(bad_plain)
        with pytest.raises(TypeError, match="not allowed in plain data"):
            Geometry(whole={"bad": bad_plain})

    nan_data = value.Data({"x": float("nan")})
    with pytest.raises(ValueError, match="JSON compliant"):
        value.digest(nan_data)
    with pytest.raises(ValueError, match="JSON compliant"):
        value.save(tmp_path / "nan.npz", {"d": nan_data})


def test_hybrid_face_edge_packing_bool_attributes_and_id_rows() -> None:
    # 1. Hybrid geometry with BOTH faces and explicit directed edge["point"] (no other edge attrs) round-trips intact.
    hybrid = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 2, 3]],
        4,
        point_ids=[40, 10, 30, 20],
    ).replace(edge={"point": np.array([[3, 1], [1, 0]], dtype=np.uint32)})
    part = conversion._part(packing.from_geometry(hybrid))  # noqa: SLF001
    assert part.point_ids.flags.writeable is False
    assert part.face_ids.flags.writeable is False
    rebuilt = packing.to_geometry(conversion._mesh(part), hybrid.whole)  # noqa: SLF001
    assert "point" in rebuilt.edge
    np.testing.assert_array_equal(rebuilt.edge["point"], hybrid.edge["point"])
    assert value.digest(rebuilt) == value.digest(hybrid)

    # 2. Custom bool attributes passed directly to _kata.Part stay i32/majority and are never coerced to f32.
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    indices = np.array([[0, 1, 2]], dtype=np.uint32)
    flags = np.array([True, False, True], dtype=bool)
    direct_part = _kata.Part(
        positions,
        indices,
        attributes={
            "custom_dict_bool": {"values": flags, "level": "point"},
            "custom_bare_bool": flags,
        },
    )
    for col in ("custom_dict_bool", "custom_bare_bool"):
        assert direct_part.attribute_specs[col]["type"] == "i32"
        assert direct_part.attribute_specs[col]["carry"] == "majority"
        np.testing.assert_array_equal(direct_part.attributes[col], [[1], [0], [1]])

    # 3. Fortran-contiguous and transposed views keep exact logical row-major layout in _kata.Part.
    c_pos = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    f_pos = np.asfortranarray(c_pos)
    t_pos = c_pos.T.copy().T
    c_idx = np.array([[0, 1, 2]], dtype=np.uint32)
    f_idx = np.asfortranarray(c_idx)
    assert f_pos.flags.f_contiguous
    assert not f_pos.flags.c_contiguous
    assert t_pos.flags.f_contiguous
    assert not t_pos.flags.c_contiguous
    for pos_in, idx_in in ((f_pos, f_idx), (t_pos, c_idx)):
        part_view = _kata.Part(pos_in, idx_in)
        np.testing.assert_array_equal(part_view.positions, c_pos)
        np.testing.assert_array_equal(part_view.indices, c_idx)

    # 4. packing.id_rows identity fast-path, unsorted guard, sorted non-identity, and missing-ID validation.
    ident = np.arange(5, dtype=np.uint64)
    np.testing.assert_array_equal(packing.id_rows(ident, np.array([4, 0, 2], dtype=np.uint64)), [4, 0, 2])
    with pytest.raises(ValueError, match="not found"):
        packing.id_rows(ident, np.array([0, 5], dtype=np.uint64))
    # Unsorted array with ids[0]==0 and ids[-1]==n-1 must NOT take identity shortcut.
    tricky = np.array([0, 3, 1, 2, 4], dtype=np.uint64)
    np.testing.assert_array_equal(packing.id_rows(tricky, np.array([3, 1, 2], dtype=np.uint64)), [1, 2, 3])
    # Sorted non-identity array and missing ID error.
    sorted_non_id = np.array([10, 20, 40, 80], dtype=np.uint64)
    np.testing.assert_array_equal(packing.id_rows(sorted_non_id, np.array([80, 10], dtype=np.uint64)), [3, 0])
    with pytest.raises(ValueError, match="not found"):
        packing.id_rows(sorted_non_id, np.array([10, 30], dtype=np.uint64))


def test_receipt_bytewise_shortcut_and_compressed_save(tmp_path: Path) -> None:
    import zipfile  # noqa: PLC0415

    from kata.core import receipt  # noqa: PLC0415

    # receipt.compare bytewise shortcut handles identical fresh arrays, -0.0/+0.0, NaNs, and real diffs.
    arr_a = np.array([[0.0, np.nan, 1.0], [2.0, 3.0, 4.0]], dtype=np.float32)
    arr_b = arr_a.copy()
    arr_neg_zero = arr_a.copy()
    arr_neg_zero[0, 0] = -0.0
    arr_diff = arr_a.copy()
    arr_diff[1, 2] = 4.5
    g_a = Geometry(point={"id": [0, 1], "position": arr_a})
    g_b = Geometry(point={"id": [0, 1], "position": arr_b})
    g_nz = Geometry(point={"id": [0, 1], "position": arr_neg_zero})
    g_diff = Geometry(point={"id": [0, 1], "position": arr_diff})
    assert receipt.compare({"m": g_a}, {"m": g_b}).changed == {}
    assert receipt.compare({"m": g_a}, {"m": g_nz}).changed == {}
    diff_rep = receipt.compare({"m": g_a}, {"m": g_diff}).changed["m"]
    assert diff_rep["point/position"]["rows"] == 1
    assert diff_rep["point/position"]["largest"] == pytest.approx(0.5)
    obj_a = np.array([{"a": 1}], dtype=object)
    obj_b = np.array([{"a": 1}], dtype=object)
    assert receipt._same_bytes(obj_a, obj_b) is False  # noqa: SLF001

    # Exporting a polygon mesh carrying edge["point"] does not report a spurious "attributes: point" loss.
    import kata  # noqa: PLC0415

    edged_mesh = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 2]],
    ).replace(edge={"point": np.array([[0, 1]], dtype=np.uint32), "seam": np.array([True], dtype=bool)})
    _, glb_rep = kata.export_glb({"part/tri": edged_mesh})
    assert not any("attributes: point" in loss or ", point" in loss for loss in glb_rep["losses"]), glb_rep["losses"]

    # value.save writes compressed ZIP_DEFLATED .npz archives that round-trip bit-identically.
    mask = np.zeros(8192, dtype=bool)
    mask[::128] = True
    big = value.Data({"tag": "sparse"}, {"mask": mask, "ids": np.arange(8192, dtype=np.uint64)})
    out_npz = tmp_path / "compressed.npz"
    value.save(out_npz, {"d": big}, extra={"k": 1})
    with zipfile.ZipFile(out_npz, "r") as zf:
        assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in zf.infolist())
    assert out_npz.stat().st_size < (mask.nbytes + 8192 * 8) // 2
    loaded, extra = value.load(out_npz)
    assert extra == {"k": 1}
    assert value.digest(loaded["d"]) == value.digest(big)


def test_data_to_plain_and_from_skeleton_actionable_error() -> None:
    d = value.Data({"nested": {"items": [1, 2, {"flag": True}]}})
    plain = d.to_plain()
    assert type(plain) is dict
    assert type(plain["nested"]["items"]) is list
    plain["nested"]["items"].append(3)
    # Mutating plain copy leaves immutable Data untouched.
    assert len(d.value["nested"]["items"]) == 3

    incomplete = Skeleton(("root",), {"parent": [-1]})
    with pytest.raises(ValueError, match=r"missing required joint column.*inverse_bind"):
        packing.from_skeleton(incomplete)
