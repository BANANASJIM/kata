"""An algorithm asset: an agent's code kept in the local index, which Kata checks by hash and runs again."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

BASE = "hair.cap"
BAND = "accessory.band"
TRIANGLE = np.array([[0, 0, 0.01], [0.01, 0, 0.01], [0, 0.01, 0.01]])
CODE = """
import numpy as np
import kata

def run(part, reads, params):
    cap = reads["hair.cap"]
    return kata.Part(cap.positions + np.array([0, 0, params["height"]]), cap.indices, point_ids=[30, 31, 32])
"""


def register(folder: Path, monkeypatch: pytest.MonkeyPatch, code: str = CODE, **entry: Any) -> Path:  # noqa: ANN401
    """An index with the band algorithm as asset test/band version 1."""
    file = folder / "band.py"
    file.write_text(code)
    row = {
        "name": "band",
        "kind": "algorithm",
        "path": file.name,
        "id": "test/band",
        "version": 1,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "license": "test",
        **entry,
    }
    index = folder / "index.json"
    index.write_text(json.dumps({"resources": [row]}))
    monkeypatch.setenv("KATA_LOCAL_INDEX", str(index))
    return index


def made(source: dict[str, Any]) -> kata.Edit:
    ch = kata.Character().with_part(BASE, kata.Part(TRIANGLE, [[0, 1, 2]], point_ids=[10, 11, 12]))
    band = kata.Part(TRIANGLE + np.array([0, 0, 0.003]), [[0, 1, 2]], point_ids=[30, 31, 32])
    return kata.freeform(ch, BAND, band, source={"reads": [BASE], "params": {"height": 0.003}, **source})


def lift(ch: kata.Character) -> kata.Character:
    return kata.deform(ch, displacements={BASE: [[0, 0, 0.002]] * 3}).value


def requests(ch: kata.Character) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = kata.recipe(ch)["requests"]
    return jobs


def test_kata_runs_an_algorithm_asset_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    register(tmp_path, monkeypatch)
    edit = made({"asset": "test/band"})
    pinned = kata.recipe(edit.value, BAND)["steps"][0]["params"]
    assert (pinned["version"], pinned["sha256"]) == (1, edit.receipt["algorithm"]["sha256"])
    assert edit.receipt["algorithm"]["license"] == "test"
    moved = lift(edit.value)
    assert requests(moved) == []
    np.testing.assert_allclose(moved.part(BAND).positions[:, 2], moved.part(BASE).positions[:, 2] + 0.003)


def test_a_missing_asset_keeps_the_step_waiting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = register(tmp_path, monkeypatch)
    edit = made({"asset": "test/band", "version": 1})
    index.write_text(json.dumps({"resources": []}))
    (job,) = requests(lift(edit.value))
    assert "test/band" in job["why"]
    assert "local index" in job["why"]


def test_changed_content_is_not_run_under_the_same_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    register(tmp_path, monkeypatch)
    edit = made({"asset": "test/band", "version": 1})
    register(tmp_path, monkeypatch, code=CODE + "\n# changed\n")
    (job,) = requests(lift(edit.value))
    assert "SHA-256" in job["why"]


def test_a_missing_package_says_which(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    register(tmp_path, monkeypatch, requires={"kata-no-such-package": "1.0"})
    edit = made({"asset": "test/band"})
    (job,) = requests(lift(edit.value))
    assert "kata-no-such-package 1.0" in job["why"]
    register(tmp_path, monkeypatch, requires={"numpy": "0.0.1"})
    (job,) = requests(lift(made({"asset": "test/band"}).value))
    assert "numpy 0.0.1" in job["why"]


def test_an_asset_not_in_the_index_cannot_be_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    register(tmp_path, monkeypatch)
    with pytest.raises(kata.KataError, match="test/other"):
        made({"asset": "test/other"})
    with pytest.raises(kata.KataError, match="name"):
        made({"asset": "test/band", "name": "band", "version": 1})
