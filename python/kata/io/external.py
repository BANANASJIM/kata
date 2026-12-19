"""Reading external 3D formats (glTF/GLB, VRM, FBX, PMX) as Kata values and a loss report.

External files produce plain values, not a Character. To bring them into a character, add them to a Library and
load them with a `load` step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata import packing
from kata.kernels import native
from kata.value import Data, Geometry, Image

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from kata.value import Value


def _geometry(mesh: Mapping[str, Any], material: str | None, joints: list[str] | None) -> Geometry:
    whole: dict[str, Any] = {}
    if joints is not None and mesh.get("joints") is not None:
        whole["joints"] = joints
    if material is not None:
        whole["materials"] = [material]
    geometry = packing.to_geometry(mesh, whole)
    if material is not None and "material" not in geometry.face:
        geometry = geometry.replace(face={"material": np.zeros(len(geometry.face["size"]), dtype=np.uint16)})
    return geometry


def read(file: str | Path, *, mmd_unit_meters: float | None = None) -> tuple[dict[str, Value], dict[str, list[str]]]:
    """Read an external file into `{name: Value}` and `{"losses", "defaults", "warnings"}`.

    Keys are prefixed by kind: `part/<path>` (Geometry), `skeleton` (Skeleton), `material/<name>` (Data),
    `image/<name>` (Image), plus `mapping` and `drivers` (Data) when present.
    """
    raw = native.import_file(file, mmd_unit_meters=mmd_unit_meters)
    values: dict[str, Value] = {}
    skeleton = None if raw["skeleton"] is None else packing.to_skeleton(raw["skeleton"])
    joints = None if skeleton is None else list(skeleton.names)
    if skeleton is not None:
        values["skeleton"] = skeleton
    values |= {f"part/{name}": _geometry(mesh, mat, joints) for name, (mesh, mat) in raw["parts"].items()}
    values |= {f"material/{name}": Data(material) for name, material in raw["materials"].items()}
    values |= {f"image/{name}": Image(pixels, space) for name, (pixels, space) in raw["images"].items()}
    for key in ("mapping", "drivers"):
        if raw[key] is not None:
            values[key] = Data(raw[key])
    return values, raw["report"]
