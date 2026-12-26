from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata import _kata
from kata.kernels.native.conversion import Mesh, _mesh, _part

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray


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


def strand_thickness(widths: NDArray[Any], shares: NDArray[Any]) -> NDArray[np.float32]:
    """The usual thickness of a strand at places with these widths and shares of its length."""
    return np.asarray(_kata.kernel_strand_thickness(widths.tolist(), shares.tolist()), dtype=np.float32)


def hair_canopy(
    curves: Mesh,
    spec: Mapping[str, Any],
    *,
    root_seam: Mesh | None = None,
    body: Mesh | None = None,
    cover: Mesh | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_hair_canopy(
        _part(curves),
        spec,
        root_seam=None if root_seam is None else _part(root_seam),
        body=None if body is None else _part(body),
        cover=None if cover is None else _part(cover),
    )
    return _mesh(part), report


def hair_sheet(rails: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_hair_sheet(_part(rails), spec)
    return _mesh(part), report
