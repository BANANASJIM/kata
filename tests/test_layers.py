import re
from pathlib import Path
from typing import Any

import pytest

LAYERS = {
    "kata-model": 0,
    "kata-lib": 1,
    "kata-kernel": 1,
    "kata-view": 1,
    "kata-hair": 2,
    "kata-garment": 2,
    "kata-face": 2,
    "kata-anatomy": 2,
    "kata-param": 2,
    "kata-check": 2,
    "kata-conform": 2,
    "kata-export": 2,
    "kata-rig": 2,
    "kata-annotate": 2,
    "kata-record": 2,
    "kata-ops": 3,
    "kata-py": 4,
    "kata-cli": 4,
}


def test_crates_depend_only_on_lower_layers(cargo_metadata: dict[str, Any]) -> None:
    packages = cargo_metadata["packages"]
    assert sorted(package["name"] for package in packages) == sorted(LAYERS)
    for package in packages:
        for dependency in package["dependencies"]:
            if dependency["name"] in LAYERS:
                assert LAYERS[dependency["name"]] < LAYERS[package["name"]], (package["name"], dependency["name"])


OPS = Path(__file__).parents[1] / "crates" / "kata-ops" / "src"
DOMAINS = sorted(path.name for path in (OPS / "domain").iterdir() if path.is_dir())


def _named(source: str) -> set[str]:
    """Top-level names a file reaches through `crate::`, including those inside `use crate::{...}`."""
    names = set(re.findall(r"crate::(?:domain::)?(\w+)", source))
    for start in (match.end() for match in re.finditer(r"use crate::(?:domain::)?\{", source)):
        depth, end = 1, start
        while depth:
            depth += {"{": 1, "}": -1}.get(source[end], 0)
            end += 1
        group = source[start : end - 1]
        names.update(re.findall(r"(?:^|,)\s*(\w+)", re.sub(r"\{[^{}]*\}", "", group)))
    return names


@pytest.mark.parametrize("domain", DOMAINS)
def test_a_domain_reaches_no_other_domain(domain: str) -> None:
    for file in (OPS / "domain" / domain).rglob("*.rs"):
        others = _named(file.read_text()) & (set(DOMAINS) - {domain})
        assert not others, (str(file.relative_to(OPS)), sorted(others))


def test_core_reaches_no_domain() -> None:
    for file in (OPS / "core").rglob("*.rs"):
        source = file.read_text()
        assert "crate::domain" not in source, file
        assert not _named(source) & set(DOMAINS), (str(file.relative_to(OPS)), sorted(_named(source) & set(DOMAINS)))
