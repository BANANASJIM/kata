"""A pole turns a hinge around its reach axis without reversing its fold."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_connections import parts, reopen


def test_pole_sweep_keeps_the_signed_fold_and_explicit_normal_can_reverse_it(tmp_path: Path) -> None:
    joints: dict[str, Any] = {
        "base": {"pivot": [0, 0, 0]},
        "middle": {"parent": "base", "pivot": [0, 1, 0]},
        "tip": {"parent": "middle", "pivot": [0, 2, 0.25]},
    }
    target: dict[str, Any] = {"middle": "middle", "end": "tip", "at": [0, 1.25, 0], "pole": [0, 0, -1]}

    def fold(sol: dict[str, Any]) -> float:
        assert sol["errors_m"]["tip"] < 1e-6
        base, mid = (np.array(sol["matrices"][name])[:3, :3] for name in ("base", "middle"))
        lower = base.T @ mid @ [0, 1, 0.25]
        return float(lower[2])

    first = kata.joint_pose(parts(), joints, objects={"base": ["tile"]}, targets=[target])
    assert not first.receipt.warnings
    g = first.receipt["selection"]
    saved = reopen(first.value, tmp_path)
    for angle in np.linspace(0, 2 * np.pi, 25):
        target["pole"] = [np.sin(angle), 0, np.cos(angle)]
        solved = kata.joint_frames(parts(), joints, targets=[target])["solution"]
        assert fold(solved) > 0
        assert np.dot(solved["positions_m"]["middle"], target["pole"]) > 0
        changed = kata.revise(saved, g["driver"], g["step"], {"targets": [target]})
        sol = changed.receipt["replay"]["notes"][f"{g['driver']}:{g['step']}"]["solution"]
        assert fold(sol) > 0
    target["normal"] = [-1, 0, 0]
    assert fold(kata.joint_frames(parts(), joints, targets=[target])["solution"]) < 0


@pytest.mark.parametrize("offset", [-0.06, 0.06])
def test_nearly_straight_hinges_keep_their_input_bend_on_both_sides(tmp_path: Path, offset: float) -> None:
    joints: dict[str, Any] = {
        "base": {"pivot": [0, 0, 0]},
        "middle": {"parent": "base", "pivot": [0, 0, 1], "x": [0, 1, 0], "y": [0, 0, 1]},
        "tip": {"parent": "middle", "pivot": [offset, 0, 2]},
    }
    target: dict[str, Any] = {"middle": "middle", "end": "tip", "at": [0, 0, 1.4], "pole": [-1, 0, 0]}

    def fold(sol: dict[str, Any]) -> float:
        assert sol["errors_m"]["tip"] < 1e-6
        a, b = (np.array(sol["matrices"][name])[:3, :3] for name in ("base", "middle"))
        lower = a.T @ b @ [offset, 0, 1]
        return float(lower[0] * offset)

    solution = kata.joint_frames(parts(), joints, targets=[target])["solution"]
    assert fold(solution) > 0
    assert "normal" in solution["warnings"][0]
    first = kata.joint_pose(parts(), joints, objects={"base": ["tile"]}, targets=[target])
    assert first.receipt.warnings == solution["warnings"]
    g = first.receipt["selection"]
    target["pole"] = [1, 0, 0]
    revised = kata.revise(reopen(first.value, tmp_path), g["driver"], g["step"], {"targets": [target]})
    assert any("middle" in w and "normal" in w for w in revised.receipt.warnings)
    after = revised.receipt["replay"]["notes"][f"{g['driver']}:{g['step']}"]["solution"]
    assert fold(after) > 0
    target["normal"] = [0, -np.sign(offset), 0]
    explicit = kata.joint_pose(parts(), joints, objects={"base": ["tile"]}, targets=[target])
    assert not explicit.receipt.warnings
    assert fold(explicit.receipt["solution"]) < 0
