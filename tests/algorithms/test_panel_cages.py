"""From flat panels to a subdivided garment."""

import numpy as np
import pytest

from kata.algorithms import surface
from kata.core import packing


def test_open_slit_and_shared_uv_seam() -> None:
    left = [[[x, y, 0] for x in (-1.0, 0.0)] for y in (0.0, 1.0, 2.0)]
    right = [[[x, y, 0] for x in (1.0, 0.0)] for y in (2.0, 1.0, 0.0)]
    g, report = surface.surface_panels(
        {"a": {"rows": left}, "b": {"rows": right}},
        seams=[[{"panel": "a", "edge": "right", "range": (0, 1)}, {"panel": "b", "edge": "right", "range": (2, 1)}]],
        quads=True,
    )
    a, b = [np.array(report["charts"][name]["point_ids"], dtype=np.uint64) for name in ("a", "b")]
    assert len(g.point["id"]) == 10
    assert a[2, 1] != b[0, 1]
    np.testing.assert_array_equal(a[:2, 1], b[:0:-1, 1])
    np.testing.assert_array_equal(g.face["size"], [4] * 4)
    np.testing.assert_array_equal(g.face["region/a"], [True, True, False, False])
    rows = packing.id_rows(g.point["id"], a[:1, 1])
    uv = g.corner["uv"][g.corner["point"] == rows[0]]
    assert len(np.unique(uv, axis=0)) == 2
    assert len(surface.subd_evaluate(g, level=1)[0].face["id"]) == 16


def test_quad_panel_rejects_lining_and_collapsed_tips() -> None:
    rows = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]]
    with pytest.raises(ValueError, match="nondegenerate"):
        surface.surface_panels({"a": {"rows": rows}}, quads=True)
    with pytest.raises(ValueError, match="surface_shell"):
        surface.surface_panels({"a": {"rows": rows}}, quads=True, thickness=0.02)
