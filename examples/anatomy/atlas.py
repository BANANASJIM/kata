"""Index the neutral trunk and limbs by exact Z-Anatomy object name before any fitting."""

import json
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import TypedDict


class Profile(TypedDict):
    collections: dict[str, str]
    exclude: list[str]
    sides: list[str]
    segments: dict[str, list[str]]


def profile() -> Profile:
    data: Profile = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    return data


def segments(spec: Profile) -> dict[str, list[str]]:
    result = {}
    for key, names in spec["segments"].items():
        for side in spec["sides"] if "{side}" in key else [""]:
            result[key.format(side=side)] = [name.format(side=side) for name in names]
    return result


def inventory(spec: Profile, memberships: Mapping[str, AbstractSet[str]]) -> dict[str, list[str]]:
    """Require each mapped bone in the skeletal collection, even if a source export dropped it."""
    layers = {
        key: sorted(name for name, groups in memberships.items() if group in groups and name not in spec["exclude"])
        for key, group in spec["collections"].items()
    }
    expected = [name for names in segments(spec).values() for name in names]
    if len(expected) != len(set(expected)):
        msg = "A skeletal object belongs to more than one segment"
        raise ValueError(msg)
    missing = sorted(set(expected).difference(layers["skeleton"]))
    if missing:
        msg = f"Missing skeletal objects: {', '.join(missing)}"
        raise ValueError(msg)
    for name, entries in layers.items():
        if not entries:
            msg = f"Empty atlas layer: {name}"
            raise ValueError(msg)
    return layers
