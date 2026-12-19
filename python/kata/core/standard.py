"""Kata's protocol data: the attribute table and its version.

A column's entry gives its type, its width (the shape of one row, none for any) and its transfer rule. `morph/*`
stands for every column named `morph/<name>`.
"""

import json
from importlib import resources
from typing import Any

_DATA: dict[str, Any] = json.loads(resources.files(__package__).joinpath("standard.json").read_text())

VERSION: int = _DATA["version"]
GEOMETRY: dict[str, dict[str, dict[str, Any]]] = _DATA["geometry"]
ELEMENTS: tuple[str, ...] = ("point", "corner", "face", "edge")
JOINT: dict[str, dict[str, Any]] = _DATA["skeleton"]["joint"]


def attribute(table: dict[str, dict[str, Any]], name: str) -> dict[str, Any]:
    """The entry of a column in a table, by its name or its family; empty when it is not registered."""
    if name in table:
        return table[name]
    prefix, slash, _ = name.partition("/")
    return table.get(f"{prefix}/*", {}) if slash else {}
