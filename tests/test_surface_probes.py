import numpy as np
import pytest

import kata


def test_probe_order_discounts_repeat_measurements() -> None:
    c = np.array([[1, 0], [1, 0], [0, 1], [0, 0]], dtype="f")
    targets = np.eye(2, dtype="f")
    result = kata.surface_probe_order(c, targets, np.ones(4, dtype="f"), 8)
    assert result["device"]
    assert result["prior_m2"] == 2
    assert [p["row"] for p in result["picks"]] == [0, 2, 1]
    np.testing.assert_allclose([p["reduction_m2"] for p in result["picks"]], [0.5, 0.5, 1 / 6])


def test_an_indirect_measurement_becomes_useful_after_a_joint_one() -> None:
    c = np.array([[1, 1], [1, 0], [0, 1]], dtype="f")
    target = np.array([[1, 0]], dtype="f")
    noise = np.array([1, 3, 1], dtype="f")
    result = kata.surface_probe_order(c, target, noise, 3)
    assert [p["row"] for p in result["picks"]] == [0, 2, 1]
    np.testing.assert_allclose([p["reduction_m2"] for p in result["picks"]], [1 / 3, 1 / 15, 3 / 80])
    assert kata.surface_probe_order(c, target, noise, 1)["picks"] == result["picks"][:1]
    assert kata.surface_probe_order(c, target, noise, 0)["picks"] == []
    assert kata.surface_probe_order(c[:0], target, noise[:0], 1)["picks"] == []


def test_probe_order_validates_noise_and_control_columns() -> None:
    c = np.eye(2, dtype="f")
    noise = np.ones(2, dtype="f")
    with pytest.raises(kata.KataError, match="noise"):
        kata.surface_probe_order(c, c, noise * 0, 1)
    with pytest.raises(kata.KataError, match="noise"):
        kata.surface_probe_order(c, c, noise[:1], 1)
    with pytest.raises(kata.KataError, match="targets"):
        kata.surface_probe_order(c, c[:, :1], noise, 1)
    with pytest.raises(kata.KataError, match="finite"):
        kata.surface_probe_order(c, np.full_like(c, np.nan), noise, 1)
