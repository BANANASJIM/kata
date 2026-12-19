"""Connect algorithm tests over Kata values."""

import numpy as np
import pytest

from kata.algorithms import connect
from kata.core.value import Geometry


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


BASE = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
SKIN = Geometry.polygons([[0.1, 0.1, 0.02], [0.6, 0.1, 0.02], [0.1, 0.6, 0.02]], [0, 1, 2], point_ids=[10, 11, 12])


def test_fixed_point_stays_while_attached_points_follow() -> None:
    binding = connect.bind(
        SKIN, base=BASE, policy={"fixed": [12]}, connections=[{"id": "patch", "support": "base", "point_ids": [10, 11]}]
    )
    moved, _ = connect.follow(SKIN, binding, base=BASE.replace(point={"position": BASE.point["position"] + [0, 0, 1]}))
    np.testing.assert_allclose(moved.point["position"][:, 2], [1.02, 1.02, 0.02])


def test_cover_uses_captured_thickness_and_reports_conflicts() -> None:
    binding = connect.bind(SKIN, base=BASE, cover={"supports": ["base"], "reach_m": 0.1, "fat_m": 0.01})
    assert not binding.value["connections"]
    moved, report = connect.follow(SKIN, binding, base=BASE, cover={"fat_m": 0.04, "fixed": [12], "details": True})
    np.testing.assert_allclose(moved.point["position"][:, 2], [0.05, 0.05, 0.02])
    assert report["cover"]["conflicts"] == [12]
    assert "conflicts" in report["warnings"][0]
    unchanged, _ = connect.follow(SKIN, binding, base=BASE)
    np.testing.assert_allclose(unchanged.point["position"], SKIN.point["position"])


def test_cover_out_of_reach_warns() -> None:
    binding = connect.bind(SKIN, base=BASE, cover={"supports": ["base"], "reach_m": 0.001})
    _, report = connect.follow(SKIN, binding, base=BASE)
    assert report["cover"]["bound"] == 0
    assert "No eligible" in report["warnings"][0]


def test_cover_patch_can_be_smoothed_without_rebinding() -> None:
    binding = connect.bind(SKIN, base=BASE, cover={"supports": ["base"], "reach_m": 0.1})
    patch = {"point_id": 10, "delta_m": 0.03, "fade_m": [0, 0.1]}
    moved, report = connect.follow(
        SKIN, binding, base=BASE, cover={"patches": {"pad": patch}, "smooth": 1, "details": True}
    )
    np.testing.assert_allclose(moved.point["position"][:, 2], [0.03] * 3)
    assert len(report["cover"]["samples"]) == 3
    with pytest.raises(ValueError, match="reach_m"):
        connect.follow(SKIN, binding, base=BASE, cover={"reach_m": 2})


def test_fixed_morph_excludes_static_support_translation() -> None:
    base = BASE.replace(point={"morph/lift": [[0, 0, 0.1]] * 3})
    binding = connect.bind(
        SKIN,
        base=base,
        policy={"fixed": [12]},
        connections=[{"id": "patch", "support": "base", "point_ids": [10, 11], "morphs": True}],
    )
    translated = base.replace(point={"position": base.point["position"] + [0, 0, 1]})
    moved, _ = connect.follow(SKIN, binding, base=translated)
    np.testing.assert_allclose(moved.point["morph/lift"], [[0, 0, 0.1], [0, 0, 0.1], [0, 0, 0.0]], atol=1e-6)


@pytest.mark.parametrize(
    ("mode", "fixed", "message"),
    [
        ("translate", [12], "soft mode"),
        ("rigid", [12], "soft mode"),
        ("soft", [13], "no point ID 13"),
        ("soft", [12, 12], "repeated fixed point ID 12"),
        ("soft", [11], "active connection"),
    ],
)
def test_bind_rejects_invalid_fixed_points(mode: str, fixed: list[int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        connect.bind(
            SKIN,
            base=BASE,
            policy={"mode": mode, "fixed": fixed},
            connections=[{"id": "patch", "support": "base", "point_ids": [10, 11]}],
        )


def test_policy_pins_take_precedence_over_cover() -> None:
    binding = connect.bind(SKIN, base=BASE, policy={"fixed": [12]}, cover={"supports": ["base"], "reach_m": 0.1})
    moved, _ = connect.follow(SKIN, binding, base=BASE, cover={"fat_m": 0.03})
    np.testing.assert_allclose(moved.point["position"][:, 2], [0.05, 0.05, 0.02])
