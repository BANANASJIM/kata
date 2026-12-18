import re
from pathlib import Path
from typing import Any

import pytest

LAYERS = {
    "kata-model": 0,
    "kata-gpu": 0,
    "kata-lib": 1,
    "kata-kernel": 1,
    "kata-view": 1,
    "kata-stark": 1,
    "kata-geodesic": 1,
    "kata-connections": 2,
    "kata-hair": 3,
    "kata-garment": 3,
    "kata-face": 3,
    "kata-anatomy": 3,
    "kata-export": 3,
    "kata-rig": 3,
    "kata-annotate": 3,
    "kata-record": 3,
    "kata-ops": 4,
    "kata-py": 5,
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


# Hair and garments register what is special about them, so shared code never needs their names.
# Entries only leave this list.
NAMED = {
    "core/annotate.rs": ["spring.hair or extra", "hair.front"],  # roles `annotate` can give
    "core/contact.rs": ["garment and surface ops", "kata_garment::fit"],  # contact type both domains measure with
    "core/diff.rs": ["hair.bangs/positions"],  # example path
    "core/render.rs": ["HAIR_HIGHLIGHT"],  # standard column the shader reads
    "core/spec.rs": ["hair.bangs.L"],  # example path
    "domain/view/camera.rs": ["hair.*"],  # example path
    "domain/view/mod.rs": ["hair.*"],  # example path
}


def test_shared_code_names_no_hair_or_garment() -> None:
    found = set()
    for place in ("core", "domain/history", "domain/view"):
        for file in (OPS / place).rglob("*.rs"):
            source, name = file.read_text(), str(file.relative_to(OPS))
            for known in NAMED.get(name, []):
                assert known in source, f"remove {known} from NAMED[{name}]"
                source = source.replace(known, "")
            found |= {
                (name, line.strip()) for line in source.splitlines() if re.search("hair|garment", line, re.IGNORECASE)
            }
    assert not found
