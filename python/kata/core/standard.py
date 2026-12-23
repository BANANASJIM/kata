"""The attribute table, and the versions a recipe records: the table's own and the delivery protocol's.

A column's entry gives its type, its width (the shape of one row, none for any) and its transfer rule. `morph/*`
stands for every column named `morph/<name>`.
"""

import json
from importlib import resources
from pathlib import Path
from typing import Any

_DATA: dict[str, Any] = json.loads(resources.files(__package__).joinpath("attributes.json").read_text(encoding="utf-8"))
_PROTOCOL: dict[str, Any] = json.loads(
    (Path(__file__).resolve().parents[3] / "assets" / "protocol.json").read_text(encoding="utf-8")
)

ATTRIBUTES_VERSION: int = _DATA["version"]
PROTOCOL_VERSION: int = _PROTOCOL["version"]
GEOMETRY: dict[str, dict[str, dict[str, Any]]] = _DATA["geometry"]
ELEMENTS: tuple[str, ...] = ("point", "corner", "face", "edge")
JOINT: dict[str, dict[str, Any]] = _DATA["skeleton"]["joint"]


_UV_PREFIX = "uv"


def attribute(table: dict[str, dict[str, Any]], name: str) -> dict[str, Any]:
    """The entry of a column in a table, by its name or its family; empty when it is not registered."""
    if name in table:
        return table[name]
    suffix = name.removeprefix(_UV_PREFIX)
    if name.startswith(_UV_PREFIX) and suffix and suffix.isascii() and suffix.isdigit() and "uv" in table:
        return table["uv"]
    prefix, slash, _ = name.partition("/")
    return table.get(f"{prefix}/*", {}) if slash else {}
