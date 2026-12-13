import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import kata

INDEX = {
    "resources": [
        {
            "name": "toy-head",
            "kind": "param_template",
            "path": "head.glb",
            "description": "a synthetic head template",
            "provenance": "synthetic",
        },
        {"name": "toy-lib", "kind": "component_library", "path": "lib/missing"},
    ]
}


@pytest.fixture
def index(tmp_path: Path) -> Path:
    (tmp_path / "head.glb").write_bytes(b"")
    file = tmp_path / "index.json"
    file.write_text(json.dumps(INDEX))
    return file


def test_resources_lists_by_kind_with_absolute_paths(index: Path) -> None:
    everything = kata.resources(index=index)
    assert everything["kinds"] == ["component_library", "param_template"]
    head, library = everything["resources"]
    assert head == {
        "name": "toy-head",
        "kind": "param_template",
        "path": str(index.parent / "head.glb"),
        "description": "a synthetic head template",
        "provenance": "synthetic",
        "exists": True,
    }
    assert (library["exists"], library["description"]) == (False, "")
    assert [r["name"] for r in kata.resources("param_template", index=index)["resources"]] == ["toy-head"]


def test_resources_reads_the_environment_index(index: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KATA_LOCAL_INDEX", str(index))
    assert kata.resources()["index"] == str(index)
    monkeypatch.delenv("KATA_LOCAL_INDEX")
    with pytest.raises(kata.KataError) as error:
        kata.resources()
    assert error.value.code == "invalid_input"


def test_resources_names_the_kinds_on_a_typo(index: Path) -> None:
    with pytest.raises(kata.KataError) as error:
        kata.resources("param_templat", index=index)
    assert error.value.code == "unknown_name"


def test_cli_resources_matches_python(index: Path, cli_json: Callable[..., Any]) -> None:
    listed = cli_json("resources", "--kind=component_library", f"--index={index}")
    assert listed == kata.resources("component_library", index=index)
