"""Compare shared, copied and changed immutable columns."""

import hashlib
from unittest.mock import patch

import numpy as np

from kata.core import packing, receipt, value
from kata.core.buffer import _Slot
from kata.kernels.native import conversion


def test_compare_shared_and_native_copies_skip_repeated_scans() -> None:
    g = value.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    g = g.replace(point={"rest": g.point["position"].copy()})
    shared = g.replace(whole={"deliver": True})
    result = conversion._mesh(conversion._part(packing.from_geometry(g)))  # noqa: SLF001
    copied = packing.to_geometry(result)
    before = {"v": g}
    original_digest = value.digest(g)
    with patch("hashlib.sha256", wraps=hashlib.sha256) as digest:
        assert receipt.compare(before, before).changed == {}
        assert receipt.compare(before, {"v": shared}).changed == {"v": {"data": True}}
        assert not digest.called
        assert receipt.compare(before, {"v": copied}).changed == {}
        scans = digest.call_count
        assert scans > 0
        with patch.object(_Slot, "view", side_effect=AssertionError("unnecessary array view")):
            assert receipt.compare(before, {"v": copied}).changed == {}
        assert digest.call_count == scans
    assert value.digest(g) == value.digest(copied) == original_digest


def test_fast_path_matches_elementwise_receipt() -> None:
    data = np.arange(300_000, dtype=np.float32).reshape(-1, 3)
    points = value.Geometry(point={"position": data, "rest": data})
    changed = data.copy()
    changed[-1, 1] += 5
    changed[0, 2] -= 1
    a = value.Data("old", {"x": np.array([0.0, np.nan]), "y": np.array(0), "z": np.ones(2)})
    b = value.Data("new", {"x": np.array([-0.0, np.nan]), "y": np.array(1), "w": np.ones(2)})
    before: dict[str, value.Value] = {"g": points, "d": a, "i": value.Image(data), "s": value.Skeleton(("a",))}
    after: dict[str, value.Value] = {
        "g": points.replace(point={"position": changed, "rest": data.copy()}),
        "d": b,
        "i": value.Image(data.copy()),
        "s": value.Skeleton(("b",)),
    }
    with patch.object(_Slot, "same_content", return_value=False):
        expected = receipt.compare(before, after)
    assert expected.changed["g"] == {"point/position": {"rows": 2, "largest": 5.0}}
    assert "x" not in expected.changed["d"]
    assert receipt.compare(before, after) == receipt.compare(before, after) == expected
