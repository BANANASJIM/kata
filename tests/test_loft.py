import numpy as np
import pytest

import kata


def test_cubic_loft_uses_the_reported_stencil_and_stable_ids() -> None:
    u, v = [0, 1, 3], [0, 2, 4, 6]
    poles = [[[x, y, x * y] for x in u] for y in v]
    patch = {"u": u, "v": v, "columns": [0, 0.5, 1, 3], "rows": [0, 3, 6], "poles": poles}
    part = "sheet"
    base = kata.surface_loft(kata.Character(), part, patch)
    p = base.part(part)
    stencil = kata.surface_basis(u, v, [[0.5, 3]])[0]
    assert sum(w for _, w in stencil) == pytest.approx(1)
    np.testing.assert_allclose(p.positions[5], sum(np.asarray(poles).reshape(-1, 3)[i] * w for i, w in stencil))
    assert p.point_ids is not None
    assert p.face_ids is not None
    denser = kata.revise(base, part, "surface_loft#0", {"patch": {"columns": [0, 0.5, 1, 2, 3]}}).part(part)
    assert denser.point_ids is not None
    assert denser.face_ids is not None
    np.testing.assert_array_equal(p.point_ids[4:], denser.point_ids[[5, 6, 7, 9, 10, 11, 12, 14]])
    np.testing.assert_array_equal(p.face_ids[:2], denser.face_ids[:2])
    assert p.face_ids[2] not in denser.face_ids


def test_periodic_loft() -> None:
    rows = kata.surface_basis(4, [0, 1], [[-0.25, 0.5], [0.75, 0.5]])
    assert rows[0] == rows[1]
    poles = [[[1, y, 0], [0, y, -1], [-1, y, 0], [0, y, 1]] for y in [0, 1]]
    patch = {"u": 4, "v": [0, 1], "columns": [0, 0.25, 0.5, 0.75], "rows": [0, 1], "poles": poles}
    tube = kata.surface_loft(kata.Character(), "tube", patch).part("tube")
    np.testing.assert_array_equal(tube.polygon_sizes, [4] * 4)
    np.testing.assert_allclose(tube.positions[0], [2 / 3, 0, 0])
    with pytest.raises(kata.KataError, match="turn"):
        kata.surface_loft(kata.Character(), "tube", patch | {"columns": [0, 0.5, 1]})
    with pytest.raises(kata.KataError, match="increasing"):
        kata.surface_basis([0, 0], [0, 1], [])
