"""Kata's protocol data: the attribute table and its version."""

import json
from importlib import resources
from typing import Any

_DATA: dict[str, Any] = json.loads(resources.files(__package__).joinpath("standard.json").read_text())

VERSION: int = _DATA["version"]
ATTRIBUTES: dict[str, dict[str, dict[str, Any]]] = _DATA["attributes"]
ELEMENTS: tuple[str, ...] = tuple(ATTRIBUTES)
