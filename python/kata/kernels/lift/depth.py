"""Forward depth of the exact fitted cubic over spans seen by a camera."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial import Polynomial

from kata.kernels.lift.views import SINGULAR

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from kata.kernels.lift.views import ParsedView


def _crosses_eye(a: float, b: float, da: float, db: float) -> bool:
    if min(a, b) <= SINGULAR:
        return True
    # A positive Bezier control hull certifies the whole span. Otherwise check the exact extrema.
    if min(a + da / 3, b - db / 3) > SINGULAR:
        return False
    delta = b - a
    depth = Polynomial([a, da, 3 * delta - 2 * da - db, da + db - 2 * delta])
    return any(
        root.imag == 0 and 0 < root.real < 1 and depth(root.real) <= SINGULAR
        for root in np.asarray(depth.deriv().roots(), dtype=np.complex128)
    )


def check_fitted_depth(
    views: Sequence[ParsedView],
    station_t: NDArray[np.float64],
    knots: NDArray[np.float64],
    points: NDArray[np.float64],
    derivatives: NDArray[np.float64],
) -> None:
    """Check cubic Hermite pieces split at control knots and visibility transitions."""
    for idx, view in enumerate(views):
        plane = view.plane
        if plane.parallel:
            continue
        depth = (points - plane.eye) @ plane.forward
        slope = derivatives @ plane.forward
        visible = np.ones(len(knots) - 1, dtype=bool)
        if not view.valid.all():
            left = np.searchsorted(station_t, knots[:-1], side="right") - 1
            visible = view.valid[left] & view.valid[(left + 1) % len(view.valid)]
            if (depth[np.searchsorted(knots, station_t[view.valid])] <= SINGULAR).any():
                message = f"fitted station reaches or passes behind the camera in views[{idx}]"
                raise ValueError(message)
        for i in np.flatnonzero(visible):
            width = knots[i + 1] - knots[i]
            if _crosses_eye(depth[i], depth[i + 1], slope[i] * width, slope[i + 1] * width):
                message = (
                    f"fitted curve reaches or passes behind the camera in views[{idx}] "
                    f"between t={knots[i]:.5g} and t={knots[i + 1]:.5g}, add points or split the curve"
                )
                raise ValueError(message)
