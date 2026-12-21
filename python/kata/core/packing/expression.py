"""Slot-based expression pose <-> per-part native morph binding conversions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping


def morph_bindings(poses: Mapping[str, Any]) -> dict[str, Any]:
    """Convert slot-based expression poses to per-part native morph bindings."""
    return {
        name: [
            {"part": bind["slot"].removeprefix("part/"), "morph": bind["morph"], "weight": bind["weight"]}
            for bind in pose["morphs"]
        ]
        for name, pose in poses.items()
    }


def expression_poses(bindings: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    """Convert per-part native morph bindings to slot-based expression poses."""
    return {
        name: {
            "morphs": [
                {"slot": prefix + bind["part"], "morph": bind["morph"], "weight": bind["weight"]} for bind in binds
            ],
            "joints": {},
        }
        for name, binds in bindings.items()
    }
