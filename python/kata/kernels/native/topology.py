from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata

if TYPE_CHECKING:
    from collections.abc import Mapping

    from kata.kernels.native.conversion import Mesh


def subdivide_region(cage: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Locally subdivide selected pure-quad faces with all-quad transition templates."""
    return _kata.kernel_subdivide_region(cage, spec)


def edge_slide(cage: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Slide a chain or loop of cage vertices along adjacent transverse edges."""
    return _kata.kernel_edge_slide(cage, spec)
