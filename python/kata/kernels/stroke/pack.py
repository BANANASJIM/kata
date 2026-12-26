"""Pieces of skin and grids of points as one kernel mesh."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh.topology import mix64_array
from kata.kernels.stroke.line import REST

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.stroke.cut import Cut


def piece(name: str, cut: Cut, box: NDArray[np.float64] | None) -> dict[str, Any]:
    """A piece of the skin as a kernel mesh, its UVs inside a box when one is given."""
    low, high = (np.zeros(2), np.ones(2)) if box is None else (box[:2], box[2:])
    seed = np.uint64(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))
    points, faces = len(cut.uv), len(cut.triangles)
    ids = mix64_array(seed ^ np.arange(points + faces, dtype=np.uint64))
    rest = cut.states[REST]
    return {
        "positions": rest.astype(np.float32),
        "indices": cut.triangles.astype(np.uint32),
        "point_ids": ids[:points],
        "face_ids": ids[points:],
        "uvs": (low + cut.uv * (high - low)).astype(np.float32),
        "normals": cut.normals.astype(np.float32),
        "morphs": {state: (at - rest).astype(np.float32) for state, at in cut.states.items() if state},
        "attributes": {f"region/{name}": {"values": np.ones(faces, dtype=bool), "level": "face"}},
    }


def joined(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Kernel meshes as one, still where one of them has no such morph or region."""
    starts = np.cumsum([0, *(len(part["positions"]) for part in parts)])
    mesh: dict[str, Any] = {
        key: np.concatenate([part[key] for part in parts])
        for key in ("positions", "point_ids", "face_ids", "uvs", "normals")
    }
    mesh["indices"] = np.concatenate([part["indices"] + start for part, start in zip(parts, starts, strict=False)])

    names = {key: sorted({name for part in parts for name in part[key]}) for key in ("morphs", "attributes")}
    mesh["morphs"] = {
        name: np.concatenate([part["morphs"].get(name, np.zeros_like(part["positions"])) for part in parts])
        for name in names["morphs"]
    }
    mesh["attributes"] = {
        name: {
            "values": np.concatenate(
                [
                    part["attributes"].get(name, {"values": np.zeros(len(part["face_ids"]), dtype=bool)})["values"]
                    for part in parts
                ]
            ),
            "level": "face",
        }
        for name in names["attributes"]
    }
    return mesh
