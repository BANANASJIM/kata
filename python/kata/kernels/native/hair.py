from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata
from kata.kernels.native.conversion import Mesh, _mesh, _part

if TYPE_CHECKING:
    from collections.abc import Mapping


def hair_cards(
    curves: Mesh, spec: Mapping[str, Any], *, body: Mesh | None = None, cover: Mesh | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_hair_cards(
        _part(curves),
        spec,
        body=None if body is None else _part(body),
        cover=None if cover is None else _part(cover),
    )
    return _mesh(part), report


def hair_canopy(
    curves: Mesh, spec: Mapping[str, Any], *, root_seam: Mesh | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_hair_canopy(
        _part(curves), spec, root_seam=None if root_seam is None else _part(root_seam)
    )
    return _mesh(part), report


def hair_sheet(rails: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_hair_sheet(_part(rails), spec)
    return _mesh(part), report
