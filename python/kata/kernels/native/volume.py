"""Native tetrahedral mesh audit, boundary extraction, diagnostics and interior update kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray


def tet_audit(points: ArrayLike, cells: ArrayLike) -> dict[str, Any]:
    """Audit signed volume, inversions, radius ratios, dihedral angles and edge lengths."""
    return _kata.kernel_tet_audit(points, cells)


def tet_boundary(cells: ArrayLike) -> NDArray[np.uint32]:
    """Outward-oriented boundary triangles of a tetrahedral mesh, cancelling internal faces."""
    return _kata.kernel_tet_boundary(cells)


def tet_diagnostics(rest_points: ArrayLike, live_points: ArrayLike, cells: ArrayLike) -> dict[str, Any]:
    """Compute volume, Jacobian, signed-SVD stretch and safe-continuation diagnostics across tet cells."""
    return _kata.kernel_tet_diagnostics(rest_points, live_points, cells)


def tet_update(
    old_points: ArrayLike,
    cells: ArrayLike,
    n_surface: int,
    new_surface: ArrayLike,
    untangle_iters: int = 32,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Update free interior nodes `n_surface..N` to follow `new_surface` via FEM harmonic + untangling."""
    return _kata.kernel_tet_update(old_points, cells, n_surface, new_surface, untangle_iters)
