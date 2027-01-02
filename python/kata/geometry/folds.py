"""Triangles that an edit of a Geometry turned over or squashed."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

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


def _against_its_surroundings(shape: dict[str, Any], layer: str, faces: list[int]) -> NDArray[np.bool_]:
    """Whether each of these triangles faces away from the surface around it, at rest or in a morph."""
    places = np.asarray(shape["positions"], dtype=np.float64)
    if layer in shape["morphs"]:
        places = places + shape["morphs"][layer]
    corners = np.asarray(shape["indices"]).reshape(-1, 3)
    at = places[corners]
    normals = np.cross(at[:, 1] - at[:, 0], at[:, 2] - at[:, 0])
    around = np.zeros_like(places)
    for corner in corners.T:
        np.add.at(around, corner, normals)
    others = around[corners[faces]].sum(axis=1) - 3 * normals[faces]
    return np.asarray((normals[faces] * others).sum(axis=1) < 0)


def check_folds(
    before: Geometry, after: Geometry, policy: Mapping[str, Any] | None
) -> tuple[dict[str, Any], list[str]]:
    """Compare two shapes of one topology, at rest and in each morph. `policy` sets `min_area_ratio` and `squashed`.

    A triangle that was folded against the surface around it and now lies flat in it was mended, and does not count.
    """
    opts = policy or {}
    old, new = _mesh(before), _mesh(after)
    folds = native.folds(old, new, min_area_ratio=opts.get("min_area_ratio"), squashed=opts.get("squashed"))
    for layer, faces in list(folds["faces"].items()):
        kinds = folds["kinds"][layer]
        turned = np.array([kind == "inverted" for kind in kinds])
        mended = turned & _against_its_surroundings(old, layer, faces) & ~_against_its_surroundings(new, layer, faces)
        folds["inverted"] -= int(mended.sum())
        folds["faces"][layer] = [face for face, out in zip(faces, mended, strict=True) if not out]
        folds["kinds"][layer] = [kind for kind, out in zip(kinds, mended, strict=True) if not out]
        if not folds["faces"][layer]:
            del folds["faces"][layer], folds["kinds"][layer]
    warnings: list[str] = []
    if folds["inverted"] + folds["collapsed"] > 0:
        layers = ", ".join(sorted(folds["faces"]))
        warnings.append(
            f"{folds['inverted']} inverted, {folds['collapsed']} collapsed triangles on {layers}; "
            "see folds.faces and folds.kinds"
        )
    return folds, warnings
