"""The attribute table, and the versions a recipe records: the table's own and the delivery protocol's.

A column's entry gives its type, its width (the shape of one row, none for any) and its transfer rule. `morph/*`
stands for every column named `morph/<name>`. Every edit of a mesh takes a column along by these, as they apply:

- `default` says that an element has none, such as -1 for no group: `combine` fills it in without a word, and
  `patch_replace` keeps such a column that only the patch has. `fill` is a stand-in where nobody knows the value, such
  as 1 for occlusion that was never baked: `combine` warns of it, and `patch_replace` drops the column. An entry has
  one of them or neither, which is 0. Both are numbers, 0 for false, as the native table reads `default` as a float.
- `unit`: blended rows are unit vectors again. `seam`: `max` keeps the largest value where elements become one.
- `transform` (`normal`, `tangent`) or `space` (`position`, `vector`): what the column is in XYZ, and so how it moves,
  turns and mirrors. `sided`: it follows the outer side of the faces, so it changes sign when they turn over.
- `merge`: `offset` for numbers that count in one part and move on when parts join.
"""

import json
from importlib import resources
from typing import Any

_DATA: dict[str, Any] = json.loads(resources.files(__package__).joinpath("attributes.json").read_text(encoding="utf-8"))

ATTRIBUTES_VERSION: int = _DATA["version"]
SLOT_NAMESPACES: tuple[str, ...] = tuple(_DATA["slot_namespaces"])
# Mirrors `version` in `assets/protocol.json`; kept in sync by `tests/architecture/test_schema_sync.py`.
PROTOCOL_VERSION: int = 1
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
