"""Triangles that an edit of a Geometry turned over or squashed."""

from collections.abc import Mapping
from typing import Any

from kata.core import packing
from kata.core.value import Geometry
from kata.kernels import native


def _mesh(geometry: Geometry) -> dict[str, Any]:
    return {
        "positions": geometry.point["position"],
        "indices": packing.triangles_if_any(geometry),
        "morphs": {
            name.removeprefix(packing.MORPH): array
            for name, array in geometry.point.items()
            if name.startswith(packing.MORPH)
        },
    }


def check_folds(
    before: Geometry, after: Geometry, policy: Mapping[str, Any] | None
) -> tuple[dict[str, Any], list[str]]:
    """Compare two shapes of one topology, at rest and in each morph. `policy` sets `min_area_ratio` and `squashed`."""
    opts = policy or {}
    folds = native.folds(
        _mesh(before),
        _mesh(after),
        min_area_ratio=opts.get("min_area_ratio"),
        squashed=opts.get("squashed"),
    )
    warnings: list[str] = []
    if folds["inverted"] + folds["collapsed"] > 0:
        layers = ", ".join(sorted(folds["faces"]))
        warnings.append(
            f"{folds['inverted']} inverted, {folds['collapsed']} collapsed triangles on {layers}; "
            "see folds.faces and folds.kinds"
        )
    return folds, warnings
