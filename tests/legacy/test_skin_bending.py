from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import humanoid

pytestmark = pytest.mark.gpu

PART = "head.face"


def fold(degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    return np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -np.cos(a), -np.sin(a)], [1, 0, 0]])


def test_fold_report_across_a_seam_and_the_angle_cut() -> None:
    rest = fold(179)
    part = kata.Part(
        rest,
        [[0, 1, 2], [3, 4, 0]],
        point_ids=[8, 9, 10, 11, 9],
        regions={"one": [0]},
    )
    c = kata.Character().with_part("skin", part)
    bends = kata.skin_report(c, "skin", fold(-179), rest)["bends"]
    assert bends["edge_point_ids"] == [[8, 9]]
    assert bends["faces"] == [[0, 1]]
    assert bends["reference_deg"] == pytest.approx([179])
    assert bends["delta_deg"] == pytest.approx([2], abs=1e-4)
    assert bends["p95_abs_deg"] == pytest.approx(2, abs=1e-4)
    assert kata.skin_report(c, "skin", rest, rest, "one")["bends"]["faces"] == []
    flat = rest.copy()
    flat[3] = flat[0]
    bad = kata.skin_report(c, "skin", flat, rest)["bends"]
    assert bad["delta_deg"] == [None]
    assert bad["p95_abs_deg"] is None


def test_importance_weights_only_the_specified_samples_and_points() -> None:
    c = humanoid()
    p = {"name": "turn", "joints": {"Head": {"axis": [0, 0, 1], "degrees": 45}}}
    rest = c.part(PART).positions
    moved = kata.evaluate(kata.pose(c, p))[PART]
    a = {"pose": p, "positions": rest.tolist()}
    b = {"pose": p, "positions": moved.tolist(), "importance": [3, 1, 1, 1]}
    fit = kata.skin_fit(c, PART, [a, b], ["Head", "Hips"], 0)
    expected = (rest + moved) / 2
    expected[0] = 0.25 * rest[0] + 0.75 * moved[0]
    np.testing.assert_allclose(kata.evaluate(kata.pose(fit, p))[PART], expected, atol=1e-6)
    for invalid in [[1], [1, 1, 0, 1]]:
        with pytest.raises(ValueError, match="importance"):
            kata.skin_fit(c, PART, [{**a, "importance": invalid}], ["Head"], 0)
    with pytest.raises(ValueError, match="importance"):
        kata.skin_correctives(c, PART, [b])


def test_fitting_preserves_a_solved_fold_and_replays(tmp_path: Path) -> None:
    c = humanoid()
    p = {"name": "turn", "joints": {"Head": {"axis": [1, 0, 0], "degrees": 40}}}
    rest = c.part(PART).positions
    moved = kata.evaluate(kata.pose(c, p))[PART]
    target = (rest + moved) / 2
    target[1] += moved[1] - rest[1]
    samples = [{"pose": p, "positions": target.tolist(), "importance": [1, 2, 1, 1]}]
    spec = {"length_m": 0.001, "ceiling_m": 0.01, "target": 0.5, "ratio": [0.9, 2], "passes": [6], "seed": ["Head"]}
    names = ["Head", "Hips"]
    base = kata.skin_fit(c, PART, samples, names, 0, strain=spec)
    bending = {"length_m": 0.1, "normal_weight": 2}
    fit = kata.skin_fit(c, PART, samples, names, 0, strain={**spec, "bending": bending})
    path = tmp_path / "skin.glb"
    fit.value.save(path)
    saved, _ = kata.load(path)
    step = kata.recipe(saved, PART)["steps"][-1]
    replay = kata.revise(saved, PART, step["step"], {"limit": 2}).value
    actual_weights, expected_weights = replay.part(PART).weights, fit.part(PART).weights
    assert actual_weights is not None
    assert expected_weights is not None
    np.testing.assert_allclose(actual_weights, expected_weights, atol=1e-5)

    def error(ch: kata.Character) -> float:
        x = kata.evaluate(kata.pose(ch, p))[PART]
        return float(kata.skin_report(ch, PART, x, target)["bends"]["p95_abs_deg"])

    assert error(replay) < error(base.value)
    with pytest.raises(ValueError, match="subset"):
        kata.skin_fit(c, PART, samples, names, 0, strain={**spec, "seed": ["Spine"]})
    with pytest.raises(ValueError, match="bending"):
        kata.skin_fit(c, PART, samples, names, 0, strain={**spec, "bending": {**bending, "length_m": 0}})
