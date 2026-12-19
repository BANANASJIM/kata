import numpy as np
import pytest
from examples.sections import profile_at

from kata import legacy as kata
from tests.legacy.test_muscle_profile import PROFILE
from tests.legacy.test_muscle_shape import scene, shape


def test_same_height_on_two_shells_and_a_reversed_axis() -> None:
    m = scene().part("muscle")
    points = np.vstack([m.positions, m.positions * 0.5 + [10, 0, 0]])
    triangles = np.vstack([m.indices, m.indices + len(m.positions)])
    c = kata.Character().with_part("pair", kata.Part(points, triangles))
    edited = kata.muscle_profile(c, "pair", PROFILE | {"long_axis": [0, -2, 0]})
    first, second = profile_at(edited, "pair", height_m=0.5)
    assert first["at"] == pytest.approx(0.75)
    assert second["span"] == pytest.approx((0.5, 0.5))
    assert first["shell"] != second["shell"]
    assert not profile_at(edited, "pair", height_m=3)
    [hit] = profile_at(edited, "pair", pick=(len(m.indices) + 4, [0.0, 1.0, 0.0]))
    assert hit == second
    result = kata.revise(edited, "pair", hit["step"], {"profile": {"sections": [{"at": hit["at"], "width_scale": 2}]}})
    assert result.part("pair").positions[16, 0] == pytest.approx(9.75)


def test_oblique_section_spans_a_range_and_pick_has_one_coordinate() -> None:
    c = kata.muscle_profile(scene(), "muscle", PROFILE | {"long_axis": [1, 1, 0]})
    [band] = profile_at(c, "muscle", height_m=1)
    assert band["span"] == pytest.approx((0.4, 0.6))
    [pick] = profile_at(c, "muscle", pick=(4, [0.25, 0.5, 0.25]))
    assert pick["at"] == pytest.approx((0.5 + 0.125) / 2.5)
    with pytest.raises(ValueError, match="surface distances"):
        profile_at(kata.muscle_shape(scene(), "muscle", shape()), "muscle", height_m=1)
