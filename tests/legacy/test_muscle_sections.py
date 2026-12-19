from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_body_layers import patch
from tests.legacy.test_connections import reopen
from tests.legacy.test_muscle_profile import PROFILE
from tests.legacy.test_muscle_shape import scene, shape

MID = {"at": 0.5, "width_scale": 2, "depth_scale": 0.5, "roll_deg": 90, "guide_m": [0.1, 0, 0.2]}


@pytest.mark.parametrize("bound", [True, False])
def test_scaling_then_roll_then_offset_and_clear(*, bound: bool) -> None:
    c = scene()
    controls = {"width_scale": 1.25, "sections": [MID]}
    if bound:
        made = kata.muscle_shape(c, "muscle", shape() | controls)
    else:
        made = kata.muscle_profile(c, "muscle", PROFILE | controls)
    xyz = c.part("muscle").positions.copy()
    x, z = xyz[4:8, 0].copy(), xyz[4:8, 2].copy()
    xyz[4:8, 0] = 0.1 + z * 0.5
    xyz[4:8, 2] = 0.2 - x * 1.25 * 2
    np.testing.assert_allclose(made.part("muscle").positions, xyz, atol=1e-6)
    step = kata.recipe(made, "muscle")["steps"][-1]
    key = "shape" if bound else "profile"
    assert step["params"][key]["sections"] == [MID]
    reset = kata.revise(made, "muscle", step["step"], {key: {"sections": [], "width_scale": None}})
    np.testing.assert_array_equal(reset.part("muscle").positions, c.part("muscle").positions)


def test_cross_section_interpolation_on_a_bent_strip_with_protected_points() -> None:
    t = np.arange(9) / 8
    points = np.array([[x + v * (1 - v), v, 0] for v in t for x in (-0.1, 0.1)])
    triangles = [[i, i + 1, i + 2] for i in range(len(points) - 2)]
    strip = kata.Part(points, triangles)
    c = kata.Character().with_part("strip", strip)
    sections = [{"at": 0.25, "width_scale": 2.0}, {"at": 0.5}, {"at": 0.75, "guide_m": [0, 0, 0.1]}]
    profile = PROFILE | {"fixed": [int(strip.point_ids[12])], "sections": sections}
    made = kata.muscle_profile(c, "strip", profile)
    expected = points.copy()
    expected[2:8, 0] += [-0.05, 0.05, -0.1, 0.1, -0.05, 0.05]
    expected[10:16, 2] += [0.05, 0.05, 0, 0.1, 0.05, 0.05]
    np.testing.assert_allclose(made.part("strip").positions, expected, atol=1e-7)
    resolved = made.receipt["profile"]["sections"]
    assert resolved[1] == {"at": 0.5, "width_scale": 1, "depth_scale": 1, "guide_m": [0, 0, 0], "roll_deg": 0}


def test_revise_after_reload_moves_cover_and_keeps_hand_edit(tmp_path: Path) -> None:
    c = scene()
    c = c.with_part("skin", kata.Part(patch(c), [[0, 1, 2]]))
    skin = kata.body_cover(c, "skin", {"supports": ["muscle"], "reach_m": 0.05})
    made = kata.muscle_shape(skin, "muscle", shape())
    key = kata.recipe(made, "muscle")["steps"][-1]["step"]
    change = {"shape": {"sections": [{"at": 0.5, "guide_m": [0.025, 0, 0]}]}}
    plain = kata.revise(made, "muscle", key, change)
    assert not np.array_equal(plain.part("skin").positions, made.part("skin").positions)
    part = made.part("muscle")
    xyz = part.positions.copy()
    xyz[5, 0] += 0.01
    hand = made.value.with_part("muscle", part.replace(positions=xyz))
    original = reopen(hand, tmp_path)
    trial = kata.revise(original, "muscle", key, change, dry_run="exact")
    modified = kata.revise(original, "muscle", key, change)
    assert trial.receipt["replay"] == modified.receipt["replay"]
    assert not kata.diff(original, trial).changed
    # The local edit rotates with the surface frame.
    delta = modified.part("muscle").positions[5] - plain.part("muscle").positions[5]
    assert np.linalg.norm(delta) == pytest.approx(0.01, abs=1e-7)
    assert delta[0] > 0
    again = kata.revise(modified, "muscle", key, change)
    for path in ("skin", "muscle"):
        np.testing.assert_array_equal(again.part(path).positions, modified.part(path).positions)
    moved = kata.deform(modified, displacements={"upper": [[0, 0.25, 0]] * 3})
    result = moved.part("muscle").positions
    np.testing.assert_array_equal(result[:4], xyz[:4])
    np.testing.assert_allclose(result[8:], xyz[8:] + np.array([0, 0.25, 0]), atol=1e-6)
    control = kata.deform(plain, displacements={"upper": [[0, 0.25, 0]] * 3})
    delta = result[5] - control.part("muscle").positions[5]
    assert np.linalg.norm(delta) == pytest.approx(0.01, abs=1e-7)
    assert delta[0] > 0


@pytest.mark.parametrize(
    "sections",
    [
        [{"at": 0}],
        [{"at": 1}],
        [{"at": 0.5}, {"at": 0.5}],
        [{"at": 0.5}, {"at": 0.2}],
        [{"at": 0.5, "depth_scale": -1}],
        [{"at": 0.2, "width_scale": 0}],
        [{"at": 0.5, "roll": 2}],
    ],
)
def test_invalid_stations_explain_the_input(sections: list[dict[str, Any]]) -> None:
    with pytest.raises(kata.KataError, match=r"sections|roll"):
        kata.muscle_profile(scene(), "muscle", PROFILE | {"sections": sections})
