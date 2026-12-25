"""Expression poses, whose binds name a slot or go for every geometry with the morph, and native morph bindings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping


def morph_bindings(poses: Mapping[str, Any], parts: Mapping[str, Collection[str]]) -> dict[str, Any]:
    """Per-part native bindings of expression poses. `parts` names the morphs of each part."""

    def rows(bind: Mapping[str, Any]) -> list[dict[str, Any]]:
        slot = bind.get("slot")
        targets = (
            [slot.removeprefix("part/")]
            if slot is not None
            else [part for part, morphs in parts.items() if bind["morph"] in morphs]
        )
        return [{"part": part, "morph": bind["morph"], "weight": bind["weight"]} for part in targets]

    return {name: [row for bind in pose["morphs"] for row in rows(bind)] for name, pose in poses.items()}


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
