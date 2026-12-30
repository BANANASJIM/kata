"""Laying a cage with narrow rows on a reference, led by a few of its lines."""

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import kata
from kata.algorithms import mesh, surface


def _sheet(deg: float) -> kata.Geometry:
    """A sheet that ends in three narrow rows, turned down by an angle, as a lip or a lid has them."""
    narrow = 0.0005 * np.arange(1, 4)[:, None] * [np.cos(np.radians(deg)), -np.sin(np.radians(deg))] + [0.03, 0]
    rows = np.concatenate([[[0.01 * k, 0] for k in range(4)], narrow])
    cage: kata.Geometry = surface.subd_cage([[[0.01 * i, y, z] for i in range(7)] for y, z in rows])
    return cage


@pytest.mark.parametrize("laid", [True, False])
@pytest.mark.parametrize("pinned", [True, False])
def test_narrow_rows_roll_over_to_their_curves(*, laid: bool, pinned: bool) -> None:
    start, rolled = _sheet(0), _sheet(140)
    ids = start.point["id"].reshape(7, 7)
    goals = surface.subd_evaluate(rolled, level=2)[0]
    places = goals.point["position"][:49].reshape(7, 7, 3)
    curves = {
        name: {"points": places[row].tolist(), "start": ids[row], "tolerance_m": 5e-5}
        for name, row in (("seam", 3), ("rim", 6))
    }
    settings: dict[str, Any] = {"backend": "cpu", "curves": curves}
    if pinned:
        # A point that stays where it is, far from the rows, must not hold them.
        settings["points"] = {int(ids[0, 3]): places[0, 3].tolist()}
    _, report = surface.subd_fit(start, goals if laid else None, settings=settings)
    assert max(curve["max_m"] for curve in report["curves"].values()) < 5e-5
    assert report["folded_face_ids"] == []


def _plane(z: float, bump: float = 0.0, *, width: int = 9) -> kata.Geometry:
    rows = [[[0.01 * x, 0.01 * y, z + bump * (-1) ** (x + y)] for x in range(width)] for y in range(9)]
    plane: kata.Geometry = surface.subd_cage(rows)
    return plane


def test_region_fair_alone_smooths_beside_a_target() -> None:
    cage, rough = _plane(0), _plane(0, 0.001)
    even_out = {"regions": {"unmarked": {"fair": 1.0}}}

    def lay(target: kata.Geometry | None, settings: dict[str, Any]) -> tuple[NDArray[Any], dict[str, Any]]:
        fitted, report = surface.subd_fit(cage, target, settings=settings)
        return fitted.point["position"], report

    plain, _ = lay(rough, {})
    even, _ = lay(rough, even_out)
    assert np.ptp(even[:, 2]) < 0.7 * np.ptp(plain[:, 2])
    # A region that keeps more of its form leaves the others as smooth as without it.
    half = cage.replace(face={"region/keep": np.arange(64) < 32})
    kept = surface.subd_fit(half, rough, settings={"backend": "cpu", "regions": {"keep": {"fair": 0.01}}})[0]
    keep, others = np.ptp(kept.point["position"][:27, 2]), np.ptp(kept.point["position"][54:, 2])
    assert others < 0.7 * keep
    # Curves alone are as smooth as their stages say, whatever a region multiplies.
    arch = {"points": [[0, 0.04, 0], [0.04, 0.04, 0.01], [0.08, 0.04, 0]], "start": cage.point["id"][36:45]}
    line = {"curves": {"arch": arch}}
    drawn, _ = lay(None, line)
    ruled, report = lay(None, line | even_out)
    np.testing.assert_array_equal(ruled, drawn)
    assert any("fair of unmarked does nothing" in word for word in report["warnings"])


@pytest.mark.parametrize("freed", [True, False])
def test_a_region_fair_leaves_the_shape_that_no_target_holds(*, freed: bool) -> None:
    # A bump that is freed, or for which the target has nothing, beside a flat part that is laid on it.
    cage = surface.subd_cage(
        [
            [[0.01 * x, 0.01 * y, 0.006 * np.exp(-((x - 11) ** 2 + (y - 4) ** 2) / 4)] for x in range(17)]
            for y in range(9)
        ]
    )
    across = np.tile(np.arange(16), 8)
    cage = cage.replace(face={"region/flat": across < 3, "region/bump": across >= 6})
    target = _plane(-0.0005, width=17 if freed else 6)
    regions: dict[str, Any] = {"flat": {"fair": 0.2}} | ({"bump": {"weight": 0.0}} if freed else {})
    laid, _ = surface.subd_fit(cage, target, settings={"backend": "cpu", "regions": regions})
    assert np.ptp(laid.point["position"][:, 2]) > 0.95 * np.ptp(cage.point["position"][:, 2])


def test_a_rule_for_unmarked_faces_that_are_not_there_does_nothing_and_is_named() -> None:
    cage, rough = _plane(0).replace(face={"region/all": np.ones(64, bool)}), _plane(0, 0.001)
    plain, _ = surface.subd_fit(cage, rough, settings={"backend": "cpu"})
    settings = {"backend": "cpu", "regions": {"unmarked": {"fair": 1.0}}}
    laid, report = surface.subd_fit(cage, rough, settings=settings)
    np.testing.assert_array_equal(laid.point["position"], plain.point["position"])
    assert any("rule for unmarked does nothing" in word for word in report["warnings"])


def test_a_region_goes_to_the_unmarked_part_of_a_target() -> None:
    target, _ = mesh.combine(near=_plane(0.001), far=_plane(-0.002))
    target = target.replace(face={"region/far": None, "region/near": target.face["region/near"]})
    settings = {"backend": "cpu", "regions": {"unmarked": {"target": "unmarked"}}}
    laid, _ = surface.subd_fit(_plane(0), target, settings=settings)
    np.testing.assert_allclose(laid.point["position"][:, 2], -0.002, atol=1e-5)
    with pytest.raises(ValueError, match="none is unmarked"):
        surface.subd_fit(_plane(0), target.replace(face={"region/far": ~target.face["region/near"]}), settings=settings)
