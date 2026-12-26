"""Pure-NumPy multi-view 2D-to-3D curve lifting, silhouette pairing, and geometric diagnostics."""

from kata.kernels.lift.depth import check_fitted_depth
from kata.kernels.lift.diagnostics import finalize_diagnostics
from kata.kernels.lift.epipolar import lift_epipolar
from kata.kernels.lift.paired import lift_paired
from kata.kernels.lift.single import lift_plane, lift_silhouette, lift_surface
from kata.kernels.lift.triangulation import check_depth
from kata.kernels.lift.views import (
    RESAMPLE_COUNT,
    LiftDraft,
    ParsedView,
    PlaneSpec,
    SurfaceInput,
    deduplicate_3d,
    parse_plane,
    parse_views,
)

__all__ = [
    "RESAMPLE_COUNT",
    "LiftDraft",
    "ParsedView",
    "PlaneSpec",
    "SurfaceInput",
    "check_depth",
    "check_fitted_depth",
    "deduplicate_3d",
    "finalize_diagnostics",
    "lift_epipolar",
    "lift_paired",
    "lift_plane",
    "lift_silhouette",
    "lift_surface",
    "parse_plane",
    "parse_views",
]
