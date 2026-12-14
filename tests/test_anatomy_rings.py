from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

RING: dict[str, Any] = {
    "center_m": [0, 0, 0],
    "side_m": [0, 0.012, 0],
    "depth_m": [0, 0, -0.008],
    "sides": 4,
    "controls": {"span": [0, 0, 0.5, 0], "pad": [0, 0.5, 0, 0.5]},
}
POINTS = np.array([[0, 0, 0], [0, 0.012, 0], [0, 0, -0.008], [0, -0.012, 0], [0, 0, 0.008]], dtype=float)
FIT = {"rings": [RING], "support_m": 0.03, "probe_m": 0.0001}


def test_ring_axes_change_span_and_one_sided_depth_independently() -> None:
    response, info = kata.anatomy_basis(FIT, POINTS, ["span", "pad"])
    assert info["cuda"]["device"]
    np.testing.assert_allclose(response[:, :, 0], POINTS, atol=1e-7)
    mm = response[:, :, 1:] * 1000
    np.testing.assert_allclose(mm[:, 1, 0], [0, 0.5, 0, -0.5, 0], atol=1e-5)
    np.testing.assert_allclose(mm[:, 2, 1], [-0.5, -0.5, -1, -0.5, 0], atol=1e-5)
    np.testing.assert_allclose(mm[:, 0], 0, atol=1e-5)
    np.testing.assert_allclose(mm[:, 2, 0], 0, atol=1e-5)
    np.testing.assert_allclose(mm[:, 1, 1], 0, atol=1e-5)


def test_ring_coefficients_fit_and_replay_on_following_surfaces(tmp_path: Path) -> None:
    part = kata.Part(POINTS, [[0, 1, 2], [0, 3, 4]])
    c = kata.Character().with_part("frame", part).with_part("skin", part).with_part("nail", part)
    fit = {**FIT, "pairs": [{"source": [1, 0, 0], "target": [1, 0, 0]}], "controls": {"span": [[0, [0.001, 0, 0]]]}}
    desired = np.array(POINTS)
    desired[[1, 3], 1] *= 0.75
    solve = kata.anatomy_estimate(fit, POINTS, desired, {"span": 1e-6})
    assert solve["values"]["span"] == pytest.approx(-6, abs=1e-3)
    driver = kata.anatomy_register(c, "frame", fit)
    step = kata.recipe(driver, "frame")["steps"][-1]["step"]
    skin = kata.anatomy_follow(driver, "skin", "frame", step, values={"span": solve["values"]["span"]})
    layer = kata.recipe(skin, "skin")["steps"][-1]["step"]
    both = kata.anatomy_follow(skin, "nail", "skin", layer)
    file = tmp_path / "rings.glb"
    both.save(file)
    loaded = kata.load(file)[0]
    np.testing.assert_allclose(loaded.part("nail").positions, desired, atol=1e-7)
    revised = kata.revise(loaded, "frame", step, {"values": {"pad": 2, "span": 1}})
    np.testing.assert_allclose(revised.part("skin").positions, revised.part("nail").positions, atol=1e-7)
    np.testing.assert_allclose(revised.part("skin").positions[2], [0, 0, -0.01], atol=1e-7)
    np.testing.assert_allclose(revised.part("frame").positions[1], [0, 0.0125, -0.001], atol=1e-7)
    assert kata.recipe(revised, "frame")["steps"][-1]["params"]["fit"]["rings"] == [RING]


@pytest.mark.parametrize("bad", [{"side_m": [0, 0, 1]}, {"depth_m": [0, 0, 0]}, {"sides": 2}])
def test_ring_requires_a_plane_and_a_rim(bad: dict[str, Any]) -> None:
    with pytest.raises(kata.KataError, match="ring"):
        kata.anatomy_basis({**FIT, "rings": [{**RING, **bad}]}, POINTS, [])


def test_profiles_use_the_loft_basis_and_the_actual_radius_direction() -> None:
    gains = [3.0, 0.0, -1.0, 0.0]
    ring = {**RING, "sides": 8, "radial_mm": {"rim": gains, "span": [1.0, 1.0, 1.0]}}
    turns = np.arange(ring["sides"]) / ring["sides"]
    angles = turns * (2 * np.pi)
    rim = np.column_stack((np.cos(angles), np.sin(angles))) @ np.array([ring["side_m"], ring["depth_m"]])
    points = np.vstack([[0, 0, 0], rim])
    fit = {**FIT, "rings": [ring]}
    response, report = kata.anatomy_basis(fit, points, ["rim", "span"])
    assert report["cuda"]["device"]
    rows = kata.surface_basis(len(gains), [0.0, 1.0], [[float(t), 0.0] for t in turns])
    weight = np.array([sum(gains[i] * w for i, w in row) for row in rows])
    radial = rim / np.linalg.norm(rim, axis=1)[:, None]
    combined = radial.copy()
    combined[:, 1] += 0.5 * np.cos(angles)
    np.testing.assert_allclose(response[0, :, 1:], 0, atol=1e-8)
    np.testing.assert_allclose(response[1:, :, 1] * 1000, radial * weight[:, None], atol=1e-5)
    np.testing.assert_allclose(response[1:, :, 2] * 1000, combined, atol=1e-5)


def test_radial_profile_round_trip_and_independent_skin_gain(tmp_path: Path) -> None:
    part = kata.Part(POINTS, [[0, 1, 2], [0, 3, 4]])
    c = kata.Character().with_part("frame", part).with_part("skin", part)
    ring = {**RING, "radial_mm": {"ridge": [0, 3, 0, 0]}}
    fit = {**FIT, "rings": [ring, {**ring, "center_m": [0.08, 0, 0]}]}
    bone = kata.anatomy_register(c, "frame", fit)
    step = kata.recipe(bone, "frame")["steps"][-1]["step"]
    skin = kata.anatomy_follow(bone, "skin", "frame", step, values={"ridge": 1})
    file = tmp_path / "profile.glb"
    skin.save(file)
    loaded = kata.load(file)[0]
    assert kata.recipe(loaded, "frame")["steps"][-1]["params"]["fit"]["rings"] == fit["rings"]
    changed = kata.revise(loaded, "frame", step, {"values": {"ridge": -1}})
    diff = np.array([[0, 0, 0], [0, 0.5, 0], [0, 0, -2], [0, -0.5, 0], [0, 0, 0]]) * 0.001
    np.testing.assert_allclose(changed.part("frame").positions, POINTS - diff, atol=1e-7)
    np.testing.assert_allclose(changed.part("skin").positions, POINTS + diff, atol=1e-7)
    estimate = kata.anatomy_estimate(fit, POINTS, POINTS + diff, {"ridge": 1e-6})
    assert estimate["values"]["ridge"] == pytest.approx(1, abs=1e-4)


def test_profile_needs_three_poles() -> None:
    with pytest.raises(kata.KataError, match="radial_mm"):
        kata.anatomy_basis({**FIT, "rings": [{**RING, "radial_mm": {"pad": [1, 0]}}]}, POINTS, [])
