"""An algorithm asset: an agent's code kept in the local index, which Kata checks by hash and runs again."""

import hashlib
import json
import sys
from importlib.metadata import version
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


def test_the_checked_bytes_run_and_no_bytecode_is_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataclass = "from dataclasses import dataclass\n\n@dataclass\nclass Offset:\n    z: float\n\n"
    code = "from __future__ import annotations\n" + CODE.replace("def run(", dataclass + "def run(")
    register(tmp_path, monkeypatch, code=code)
    moved = lift(made({"asset": "test/band"}).value)
    assert requests(moved) == []
    assert not (tmp_path / "__pycache__").exists()


def test_revise_to_a_new_version_pins_and_runs_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = register(tmp_path, monkeypatch)
    edit = made({"asset": "test/band", "version": 1})
    second = tmp_path / "band2.py"
    second.write_text(CODE.replace('params["height"]', '2 * params["height"]'))
    rows = json.loads(index.read_text())["resources"]
    rows.append(
        {**rows[0], "version": 2, "path": second.name, "sha256": hashlib.sha256(second.read_bytes()).hexdigest()}
    )
    index.write_text(json.dumps({"resources": rows}))
    upgraded = kata.revise(edit.value, BAND, "freeform#0", {"version": 2})
    step = kata.recipe(upgraded.value, BAND)["steps"][0]["params"]
    assert (step["version"], step["sha256"]) == (2, rows[1]["sha256"])
    assert requests(upgraded.value) == []
    np.testing.assert_allclose(upgraded.part(BAND).positions[:, 2], upgraded.part(BASE).positions[:, 2] + 0.006)


def test_a_rerun_and_a_request_name_the_pinned_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = register(tmp_path, monkeypatch)
    edit = made({"asset": "test/band"})
    moved = kata.deform(edit.value, displacements={BASE: [[0, 0, 0.002]] * 3})
    note = moved.receipt["replay"]["notes"][f"{BAND}:freeform#0"]["ran"]
    assert (note["sha256"], note["license"]) == (edit.receipt["algorithm"]["sha256"], "test")
    index.write_text(json.dumps({"resources": []}))
    (job,) = requests(lift(edit.value))
    assert job["sha256"] == edit.receipt["algorithm"]["sha256"]


def test_the_packages_are_pinned_with_the_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    numpy = {"numpy": version("numpy")}
    register(tmp_path, monkeypatch, requires=numpy)
    edit = made({"asset": "test/band"})
    assert kata.recipe(edit.value, BAND)["steps"][0]["params"]["requires"] == numpy
    moved = kata.deform(edit.value, displacements={BASE: [[0, 0, 0.002]] * 3})
    assert moved.receipt["replay"]["notes"][f"{BAND}:freeform#0"]["ran"]["requires"] == numpy
    register(tmp_path, monkeypatch, requires={})
    (job,) = requests(lift(edit.value))
    assert "requires" in job["why"]
    assert "another version" in job["why"]
    assert job["requires"] == numpy


def test_a_failed_import_leaves_no_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    register(tmp_path, monkeypatch, code=CODE + "\nraise ImportError('top level')\n")
    (job,) = requests(lift(made({"asset": "test/band"}).value))
    assert "top level" in job["why"]
    sha = hashlib.sha256((tmp_path / "band.py").read_bytes()).hexdigest()
    assert f"kata_algorithm_{sha[:16]}" not in sys.modules


MIXED = "steps after the first and built-in connections on the same part are not supported yet"


def test_an_asset_step_cannot_support_a_connection_by_any_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(tmp_path, monkeypatch)
    edit = made({"asset": "test/band"})
    other = kata.Part(TRIANGLE + np.array([0, 0, 0.01]), [[0, 1, 2]], point_ids=[40, 41, 42])
    ch = edit.value.with_part("other", other)
    link = {"support": BAND, "id": "link", "point_ids": [40, 41, 42]}
    with pytest.raises(kata.KataError, match=MIXED):
        kata.edit_connection(ch, "other", link, dry_run="exact")
    with pytest.raises(kata.KataError, match=MIXED):
        kata.edit_connection(ch, "other", link)
    plain = kata.Character().with_part(BASE, kata.Part(TRIANGLE, [[0, 1, 2]], point_ids=[10, 11, 12]))
    plain = plain.with_part(BAND, kata.Part(TRIANGLE + np.array([0, 0, 0.003]), [[0, 1, 2]], point_ids=[30, 31, 32]))
    linked = kata.edit_connection(plain.with_part("other", other), "other", link).value
    with pytest.raises(kata.KataError, match=MIXED):
        ch.with_part("other", linked.part("other"))
