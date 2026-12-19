from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata import _kata
from kata.kernels.native.conversion import _mesh, _optional_skeleton, _rig

if TYPE_CHECKING:
    from collections.abc import Mapping


def _hair_mesh(part: _kata.Part) -> dict[str, Any]:
    mesh = _mesh(part)
    attributes = {
        name.removeprefix("_").lower(): {"level": "corner", "values": spec["values"]}
        for name, spec in mesh["attributes"].items()
    }
    for name, faces in part.regions.items():
        mask = np.zeros(len(mesh["indices"]), dtype=bool)
        mask[faces] = True
        attributes[f"region/{name}"] = {"level": "face", "values": mask}
    mesh["attributes"] = attributes
    return mesh


def hair_cards(
    group: Mapping[str, Any], rig: Mapping[str, Any] | None, chain_prefix: str
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    part, updated = _kata.kernel_hair_cards(group, _optional_skeleton(rig), chain_prefix)
    return _hair_mesh(part), _rig(updated) if updated is not None else None


def _style(fields: dict[str, Any]) -> dict[str, Any]:
    for name in ("material", "layer", "head", "fan"):
        del fields[name]
    return fields


def hair_style_resolve(style: Mapping[str, Any]) -> dict[str, Any]:
    return _style(_kata.kernel_hair_style_resolve(style))


def hair_style_edit(style: Mapping[str, Any], batch: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    updated, requested = _kata.kernel_hair_style_edit(style, batch)
    return _style(updated), requested


def hair_sheet_build(style: Mapping[str, Any], rig: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_hair_sheet_build(style, _optional_skeleton(rig))
    return _hair_mesh(part), report
