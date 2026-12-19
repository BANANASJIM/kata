import numpy as np
import pytest

from kata import legacy as kata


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


def test_ruled_loft_interpolates_each_span_in_its_own_parameter() -> None:
    sections = {"base": 0, "fold": 0.25, "top": 1}
    curves = {
        name: {"linear": True, "order": ["a", "b"], "controls": {"a": [0, y, z], "b": [1, y, z]}}
        for (name, y), z in zip(sections.items(), [0, 1, 0], strict=True)
    }
    patch = {
        "sections": sections,
        "curves": curves,
        "columns": [0, 1],
        "rows": [0, 0.125, 0.25, 0.625, 1],
        "ruled": True,
    }
    part = kata.surface_loft(kata.Character(), "sheet", patch).part("sheet")
    np.testing.assert_allclose(part.positions[::2, 2], [0, 0.5, 1, 0.5, 0])


def test_relief_chart_support_and_closing_span() -> None:
    axis = [0, 1]
    support = [1, 2, -1, 0, 1, 2]
    rows = kata.surface_basis(axis, axis, [[1.5, 0], [2, 0], [0, -1]], support=support)
    assert [sum(w for _, w in row) for row in rows] == [0.5, 0, 0]
    with pytest.raises(kata.KataError, match="support"):
        kata.surface_basis(3, axis, [], support=support)

    curve = {"order": list("abc"), "controls": {"a": [0, 0, 0], "b": [1, 0, 0], "c": [1, 1, 0]}, "linear": True}
    ridge = {"curve": curve, "sigma": 0.5}
    loop = ridge | {"curve": curve | {"closed": True}}
    fields = {"edge": ridge, "loop": loop, "spot": {"point": [1, 0, 1, 1], "mirror": True}}
    weights = kata.surface_relief(fields, [[0.5, 0.5], [-1, 0], [1, 0]])
    assert weights["edge"][0] == pytest.approx(np.exp(-0.5))
    assert weights["loop"][0] == 1
    assert weights["spot"][1:] == pytest.approx([1, 1])
    with pytest.raises(kata.KataError, match="positive"):
        kata.surface_relief({"bad": ridge | {"sigma": 0}}, [])
    with pytest.raises(kata.KataError, match="positive"):
        kata.surface_relief({"bad": {"point": [1, 0, -1, 1]}}, [])
