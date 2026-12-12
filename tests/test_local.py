import os
from pathlib import Path

import pytest

import kata


@pytest.mark.local_resource
def test_local_glb_round_trips_bit_identically(tmp_path: Path) -> None:
    character, report = kata.load(os.environ["KATA_LOCAL_GLB"])
    print(report)  # noqa: T201
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    character.save(first)
    again, again_report = kata.load(first)
    assert (again_report.defaults, again_report.losses) == ([], [])
    diff = kata.diff(character, again)
    assert (diff.created, diff.changed, diff.removed) == ([], [], [])
    again.save(second)
    assert first.read_bytes() == second.read_bytes()
