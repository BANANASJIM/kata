from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata import _kata
from kata.kernels.native.conversion import Mesh, _mesh, _part

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _panels(part: Any) -> dict[str, Any]:
    mesh = _mesh(part)
    for name, faces in part.regions.items():
        mask = np.zeros(len(mesh["indices"]), dtype=bool)
        mask[faces] = True
        mesh["attributes"][f"region/{name}"] = {"values": mask, "level": "face"}
    return mesh


def garment_assemble(pattern: Mapping[str, Any], *, weld_seams: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_garment_assemble(pattern, weld_seams)
    return _panels(part), report


def garment_prepare(
    pattern: Mapping[str, Any], ids: list[int], triangles: list[list[int]], moduli: Mapping[str, Any]
) -> dict[str, Any]:
    return _kata.kernel_garment_prepare(pattern, ids, triangles, moduli)


def garment_align(mesh: Mesh, pairs: Sequence[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_garment_align(_part(mesh), pairs)
    return _mesh(part), report


def garment_fold(mesh: Mesh, folds: Mapping[str, Any], pinned: Sequence[int]) -> dict[str, Any]:
    return _mesh(_kata.kernel_garment_fold(_part(mesh), folds, pinned))


def garment_shell(mesh: Mesh, thickness_m: float) -> dict[str, Any]:
    return _panels(_kata.kernel_garment_shell(_part(mesh), thickness_m))


def garment_measure(
    mesh: Mesh,
    rest: Mesh,
    pattern: Mapping[str, Any] | None,
    contacts: Sequence[Mapping[str, Any]],
    colliders: Mapping[str, Mesh],
) -> dict[str, Any]:
    return _kata.kernel_garment_measure(
        _part(mesh), _part(rest), pattern, contacts, {k: _part(v) for k, v in colliders.items()}
    )


def garment_seam_anchors(
    mesh: Mesh, pattern: Mapping[str, Any], seam: str, at: Sequence[float]
) -> list[dict[str, Any]]:
    return _kata.kernel_garment_seam_anchors(_part(mesh), pattern, seam, at)
