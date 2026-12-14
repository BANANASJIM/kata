from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

POINTS = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 1], [1, 1, 0]], float)


def articulated() -> dict[str, Any]:
    return {
        "pairs": [{"source": p, "target": p} for p in POINTS.tolist()],
        "probe_m": 0.001,
        "support_m": 1.25,
        "turns": [
            {"name": "bend", "axis": [2, 0, 0], "pivot_m": [0, 0, 1], "weights": [[2, 1], [3, 0.5]]},
            {"name": "sweep", "axis": [0, 1, 0], "pivot_m": [0, 0, 0], "weights": [[i, 1] for i in range(4)]},
        ],
        "controls": {"lift": [[i, [0, 1, 0]] for i in range(len(POINTS))]},
    }


def test_distal_turn_precedes_parent_and_world_translation() -> None:
    values = {"sweep": np.pi / 2, "bend": np.pi / 2, "lift": 1}
    rows, report = kata.anatomy_basis(articulated(), POINTS, ["bend", "sweep", "lift"], values=values)
    assert report["cuda"]["device"]
    assert report["values"] == values
    half = np.sqrt(0.5)
    expected = [[0, 1, 0], [1, 1, 0], [1, 0, 0], [1 + half, 1 + half, 0], [1, 2, 0]]
    np.testing.assert_allclose(rows[:, :, 0], expected, atol=1e-6)
    np.testing.assert_allclose(rows[2, :, 1:], [[-1, 0, 0], [0, 0, 1], [0, -1, 0]], atol=1e-6)


def test_shared_turn_tangent_matches_off_site_registration() -> None:
    fit = articulated()
    fit["turns"][1]["name"] = "bend"
    fit["controls"]["bend"] = [[2, [0, 0.1, 0]]]
    points = POINTS + np.array([0.1, 0.03, 0.04])
    rows, _ = kata.anatomy_basis(fit, points, ["bend"], values={"bend": -0.2})
    part = kata.Part(points, [[0, 1, 3], [2, 3, 4]])
    base = kata.Character().with_part("piece", part)

    def at(angle: float) -> np.ndarray[Any, Any]:
        return kata.anatomy_register(base, "piece", fit, values={"bend": angle}).part("piece").positions

    np.testing.assert_allclose(rows[:, :, 0], at(-0.2), atol=1e-6)
    np.testing.assert_allclose(rows[:, :, 1], (at(-0.199) - at(-0.201)) / 0.002, atol=1e-4)


def test_turn_estimation_replays_with_followers_and_trace(tmp_path: Path) -> None:
    fit = articulated()
    fit["anchors"] = {"tip": POINTS[2].tolist()}
    values = {"bend": 0.4, "sweep": -0.3}
    target = kata.anatomy_basis(fit, POINTS, [], values=values)[0][:, :, 0]
    estimate: dict[str, float] = {}
    for _ in range(3):
        step = kata.anatomy_estimate(fit, POINTS, target, {"sweep": 0.01, "bend": 0.01}, values=estimate)
        assert step["linearized"]
        estimate = step["values"]
    assert estimate == pytest.approx({**values, "lift": 0}, abs=1e-5)
    part = kata.Part(POINTS, [[0, 1, 3], [2, 3, 4]])
    body = kata.Character().with_part("bone", part).with_part("skin", part)
    registered = kata.anatomy_register(body, "bone", fit)
    key = kata.recipe(registered, "bone")["steps"][-1]["step"]
    linked = kata.anatomy_follow(registered, "skin", "bone", key)
    file = tmp_path / "angles.glb"
    linked.save(file)
    revised = kata.revise(kata.load(file)[0], "bone", key, {"values": estimate})
    for name in ("skin", "bone"):
        np.testing.assert_allclose(revised.part(name).positions, target, atol=1e-5)
    tip = kata.anatomy_trace(revised, "bone", key)["anchors_m"]["tip"]
    np.testing.assert_allclose(tip, target[2], atol=1e-5)


def test_undefined_turns_are_rejected() -> None:
    trial = articulated()
    trial["turns"][0]["weights"] = [[len(POINTS), 1]]
    with pytest.raises(kata.KataError, match="missing pair"):
        kata.anatomy_basis(trial, POINTS, [])
    trial["turns"][0]["axis"] = [0, 0, 0]
    with pytest.raises(kata.KataError, match="nonzero axis"):
        kata.anatomy_basis(trial, POINTS, [])


def test_jacobian_tangent_for_nested_turns() -> None:
    points = POINTS + np.array([0.14, 0.06, 0.01])
    fit = articulated()
    values = {"bend": -0.3, "sweep": 0.5}
    jac, _ = kata.anatomy_jacobian(fit, points, ["bend"], values=values)
    samples = [
        kata.anatomy_jacobian(fit, points, [], values={**values, "bend": angle})[0][..., 0]
        for angle in (-0.299, -0.301)
    ]
    np.testing.assert_allclose(jac[..., 1], (samples[0] - samples[1]) / 0.002, atol=0.0001)
