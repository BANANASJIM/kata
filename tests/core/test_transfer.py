from typing import Any

import numpy as np
import pytest

from kata import Geometry
from kata.core import packing, standard, transfer
from kata.kernels.native import conversion


def _quad() -> Geometry:
    return Geometry.polygons(
        [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], range(4), 4, point_ids=[30, 10, 40, 20], face_ids=[900]
    )


def _split() -> dict[str, Any]:
    return {
        "positions": [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0.5, 0, 0], [0.5, 2, 0]],
        "point_ids": [30, 10, 40, 20, 51, 52],
        "point_sources": {
            "offsets": [0, 1, 2, 3, 4, 6, 8],
            "indices": [0, 1, 2, 3, 0, 1, 3, 2],
            "weights": [1, 1, 1, 1, 0.75, 0.25, 0.75, 0.25],
        },
        "point_origins": [[30], [10], [40], [20], [30, 10], [20, 40]],
        "corner_points": [0, 4, 5, 3, 4, 1, 2, 5],
        "corner_sources": {
            "offsets": [0, 1, 3, 5, 6, 8, 9, 10, 12],
            "indices": [0, 0, 1, 3, 2, 3, 0, 1, 1, 2, 3, 2],
            "weights": [1, 0.75, 0.25, 0.75, 0.25, 1, 0.75, 0.25, 1, 1, 0.75, 0.25],
        },
        "face_sizes": [4, 4],
        "face_ids": [901, 902],
        "face_parents": [[0], [0]],
        "new_region": None,
    }


def test_interpolation_normalization_and_face_inheritance() -> None:
    g = _quad()
    normals = [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]]
    attrs = {
        "rest": g.point["position"],
        "morph/raise": 2 * g.point["position"],
        "outline_normal": normals,
        "stiffness": [0, 1, 0, 1],
        "bending_scale": [1, 3, 1, 3],
        "outline_width": [0, 4, 8, 12],
    }
    g = g.replace(
        point=attrs,
        corner={"normal": normals, "uv": g.point["position"][:, :2] / 2},
        face={"material": [2], "region/a": [True]},
    )
    q, dropped = transfer.apply(g, _split())
    assert not dropped
    np.testing.assert_array_equal(q.point["rest"], q.point["position"])
    np.testing.assert_array_equal(q.point["morph/raise"], 2 * q.point["position"])
    np.testing.assert_allclose(q.point["outline_normal"][4], np.array([3, 1, 0]) / np.sqrt(10))
    np.testing.assert_allclose(q.corner["normal"][1], q.point["outline_normal"][4])
    assert not q.corner["normal"][2].any()
    np.testing.assert_array_equal(q.corner["uv"][[1, 4]], [[0.25, 0], [0.25, 0]])
    assert q.point["bending_scale"][4] == 1.5
    assert q.point["stiffness"][4] == 0.25
    assert q.point["outline_width"][4] == 1
    assert q.face["material"].tolist() == [2, 2]
    assert q.face["region/a"].all()


def test_linear_stencils_normalize_convex_rows_and_preserve_extrapolation() -> None:
    g = _quad().replace(point={"bending_scale": [0, 1, 1, 0]})
    stencil = _split()
    stencil["point_sources"]["weights"][-4:] = [0.25, 0.5, -1, 2]
    refined, _ = transfer.apply(g, stencil)
    np.testing.assert_array_equal(refined.point["bending_scale"][4:], np.array([2 / 3, 2], dtype=np.float32))


def test_uv_sources_are_independent_of_point_sources() -> None:
    g = _quad().replace(corner={"uv": [[0, 0], [1, 0], [1, 1], [0, 1]]})
    stencil = _split()
    stencil["corner_sources"]["indices"][6:8] = [3, 2]
    q, _ = transfer.apply(g, stencil)
    np.testing.assert_array_equal(q.corner["uv"][[1, 4]], [[0.25, 0], [0.25, 1]])


def test_joint_aggregation_retains_strongest_influences_and_normalizes() -> None:
    g = _quad().replace(
        point={"skin_joint": [[1, 2], [1, 3], [0, 1], [0, 1]], "skin_weight": [[0.6, 0.4], [0.2, 0.8], [0, 0], [0, 0]]}
    )
    q, _ = transfer.apply(g, _split())
    assert q.point["skin_joint"][4].tolist() == [1, 2]
    np.testing.assert_allclose(q.point["skin_weight"][4], [0.625, 0.375])
    assert not q.point["skin_weight"][5].any()


def test_edge_origins_and_surviving_ids() -> None:
    g = _quad().replace(
        point={"corner_sharpness": [1, 2, 3, 4]},
        edge={"point": [[1, 0], [2, 1]], "seam": [True, False], "crease": [2, 3]},
    )
    q, _ = transfer.apply(g, _split())
    values = {frozenset(pair): v for pair, v in zip(q.edge["point"], q.edge["crease"], strict=True)}
    assert values[frozenset([0, 4])] == values[frozenset([1, 4])] == 2
    assert values[frozenset([1, 2])] == 3
    assert values[frozenset([4, 5])] == 0
    assert q.edge["seam"].sum() == 2
    assert q.point["corner_sharpness"].tolist() == [1, 2, 3, 4, 0, 0]
    part = conversion._part(packing.from_geometry(q))  # noqa: SLF001
    rebuilt = packing.to_geometry(conversion._mesh(part))  # noqa: SLF001
    np.testing.assert_array_equal(rebuilt.point["corner_sharpness"], q.point["corner_sharpness"])


def test_weighted_votes_nearest_and_reporting(monkeypatch: pytest.MonkeyPatch) -> None:
    table = standard.GEOMETRY["point"]
    for rule in ("nearest", "majority", "drop"):
        monkeypatch.setitem(table, rule, {"type": "int32", "transfer": rule})
    g = _quad().replace(
        point={"nearest": [1, 2, 2, 3], "majority": [1, 2, 2, 3], "drop": [0] * 4, "custom": [1] * 4},
        whole={"other": True},
    )
    stencil = _split()
    stencil["point_sources"] = {
        "offsets": [0, 1, 2, 3, 4, 7, 8],
        "indices": [0, 1, 2, 3, 0, 1, 2, 3],
        "weights": [1, 1, 1, 1, 0.4, 0.3, 0.3, 1],
    }
    q, dropped = transfer.apply(g, stencil)
    assert q.point["nearest"][4] == 1
    assert q.point["majority"][4] == 2
    assert dropped == ["point.custom", "point.drop", "whole.other"]
    assert "drop" not in q.point
    assert "custom" not in q.point


def test_landmark_projection_onto_child_triangles() -> None:
    anchor = {"face": 900, "triangle": 0, "barycentric": [0.45, 0.2, 0.35]}
    attrs = {"joints": ["root"], "materials": ["a"], "soft": {"kind": "rigid"}, "deliver": True}
    g = _quad().replace(whole={**attrs, "landmarks": {"pin": anchor}})
    q, _ = transfer.apply(g, _split())
    for name in attrs:
        assert q.whole[name] == g.whole[name]
    pin = q.whole["landmarks"]["pin"]
    assert pin["face"] == 902
    assert pin["triangle"] == 0
    np.testing.assert_allclose(pin["barycentric"] @ q.point["position"][[4, 1, 2]], [1.1, 0.7, 0])


def test_projection_skips_a_collapsed_child_edge() -> None:
    g = _quad().replace(whole={"landmarks": {"pin": {"face": 900, "triangle": 0, "barycentric": [0, 1, 0]}}})
    stencil = _split()
    stencil["positions"][4] = [0, 0, 0]
    stencil["positions"][5] = [0.5, 0, 0]
    with np.errstate(invalid="raise", divide="raise"):
        q, _ = transfer.apply(g, stencil)
    pin = q.whole["landmarks"]["pin"]
    assert pin["face"] == 902
    assert sum(pin["barycentric"]) == pytest.approx(1)
