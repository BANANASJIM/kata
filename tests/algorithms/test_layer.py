"""Surface layers on polygonal drivers."""

import numpy as np
import pytest

from kata import Data, Geometry
from kata.algorithms.layer import layer_seat, layer_strip, layer_transfer


def _quad() -> Geometry:
    return Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4, point_ids=[10, 11, 12, 13], face_ids=[91]
    ).replace(face={"region/top": [True]})


def test_strip_round_trips_fan_anchors_and_inherits_skin() -> None:
    marks = {f"rim.{i}": {"face": 91, "triangle": 1, "barycentric": b} for i, b in enumerate([[0, 1, 0], [0, 0, 1]])}
    driver = _quad().replace(
        whole={"landmarks": marks},
        point={
            "morph/a": np.eye(4, 3),
            "skin_joint": np.tile([2, 0, 0, 0], (4, 1)),
            "skin_weight": np.tile([1.0, 0, 0, 0], (4, 1)),
        },
    )
    strip, report = layer_strip(driver, rows=[{"curve": "rim", "v": v, "offsets": [[0, 0, v]]} for v in (0, 1)])
    assert report["anchors"] == list(marks.values()) * 2
    layer = layer_transfer(strip, driver, anchors=Data(report["anchors"]).value, responses={"blink": [[0, 0, 1]]})
    np.testing.assert_allclose(layer.point["morph/a"], np.eye(4, 3)[[2, 3, 2, 3]])
    np.testing.assert_allclose(layer.point["morph/response.blink"][:, 2], 1)
    np.testing.assert_array_equal(layer.point["skin_joint"][:, 0], 2)
    assert "uv" in layer.corner
    np.testing.assert_allclose(np.linalg.norm(strip.corner["normal"], axis=1), 1)


def test_seating_and_nearest_transfer() -> None:
    driver = _quad().replace(point={"morph/lift": np.ones((4, 3))})
    trim, report = layer_seat(
        _quad(), driver, axis=[0, 0, 1], region="top", base="top", clearance=0.2, pins={"tip": 10}
    )
    assert not report["pins"]["tip"]["floating"]
    np.testing.assert_allclose(trim.point["position"][:, 2], 0.2)
    moved = layer_transfer(trim, driver, region="top", morphs=["lift"])
    np.testing.assert_allclose(moved.point["morph/lift"], 1)
    assert "morph/lift" not in layer_transfer(trim, driver, morphs=[]).point
    with pytest.raises(ValueError, match="axis"):
        layer_seat(trim, driver, axis=[0, 0, 0])
    with pytest.raises(ValueError, match="anchor"):
        layer_transfer(trim, driver, anchors=[])


def test_keep_skin_preserves_local_data_and_rejects_response_collisions() -> None:
    trim = _quad().replace(
        point={
            "skin_joint": np.tile([3, 0, 0, 0], (4, 1)),
            "skin_weight": np.tile([1.0, 0, 0, 0], (4, 1)),
            "morph/local": np.ones((4, 3)),
        }
    )
    driver = _quad().replace(point={"morph/response.up": np.ones((4, 3))})
    layer = layer_transfer(trim, driver, keep_skin=True)
    np.testing.assert_array_equal(layer.point["skin_joint"], trim.point["skin_joint"])
    np.testing.assert_array_equal(layer.point["morph/local"], trim.point["morph/local"])
    with pytest.raises(ValueError, match="conflicts"):
        layer_transfer(trim, driver, responses={"up": [[0, 0, 1]]})


def test_three_pins_tilt_trim_to_match_sloped_driver() -> None:
    driver = _quad().replace(point={"position": [[-1, -1, -0.5], [2, -1, 1], [2, 2, 1], [-1, 2, -0.5]]})
    trim, report = layer_seat(
        _quad(), driver, axis=[0, 0, 1], pins={"left": 10, "right": 11, "top": 13}, tolerance=1e-6
    )
    x, _, z = trim.point["position"].T
    np.testing.assert_allclose(z, x / 2, atol=1e-6)
    assert not any(pin["floating"] for pin in report["pins"].values())
    with pytest.raises(ValueError, match="unknown point ID 0"):
        layer_seat(_quad(), driver, axis=[0, 0, 1], pins={"left": 0})


def test_transfer_rejects_anchors_with_region() -> None:
    with pytest.raises(ValueError, match="anchors and region"):
        layer_transfer(_quad(), _quad(), anchors=[], region="top")
