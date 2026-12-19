"""A two-layer skirt over a swinging leg, with a reproducible triangle cache."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata import legacy as kata

type Points = NDArray[np.float32]
type Faces = NDArray[np.int32]


def sleeve(rows: int, columns: int, length: float, top: float, bottom: float) -> tuple[Points, Faces]:
    angle = np.arange(columns) * (2 * np.pi / columns)
    radius = np.linspace(top, bottom, rows)[:, None]
    height = np.linspace(0, -length, rows)[:, None]
    points = np.stack(np.broadcast_arrays(radius * np.sin(angle), height, radius * np.cos(angle)), axis=-1)
    rings = np.arange(rows * columns, dtype=np.int32).reshape(rows, columns)
    left = rings[:-1].flatten()
    right = np.roll(rings[:-1], -1, axis=1).flatten()
    faces = np.vstack(
        [np.stack([left, left + columns, right], 1), np.stack([right, left + columns, right + columns], 1)]
    )
    return points.reshape(-1, 3).astype(np.float32), faces


def swing() -> tuple[Points, Faces]:
    leg, faces = sleeve(9, 12, 0.42, 0.047, 0.033)
    angle = np.deg2rad(30 * np.sin(np.linspace(0, np.pi, 25)) ** 2)
    track = np.repeat(leg[None], len(angle), axis=0)
    cosine, sine = np.cos(angle[:, None]), np.sin(angle[:, None])
    track[:, :, 0] += 0.031
    track[:, :, 1] = cosine * leg[:, 1] + sine * leg[:, 2]
    track[:, :, 2] = -sine * leg[:, 1] + cosine * leg[:, 2]
    return track, faces


def bake(backend: str) -> tuple[Points, Faces, Points, Faces, dict[str, Any]]:
    inner, triangles = sleeve(9, 20, 0.32, 0.105, 0.16)
    outer, _ = sleeve(9, 20, 0.32, 0.117, 0.172)
    cloth = np.vstack([inner, outer])
    faces = np.vstack([triangles, triangles + len(inner)])
    body, surface = swing()
    settings = {
        "backend": backend,
        "fps": 30,
        "substeps": 4,
        "projection_passes": 8,
        "pins": np.flatnonzero(cloth[:, 1] == 0).tolist(),
        "clearance": 0.006,
        "self_gap": 0.004,
        "guide": 45,
        "cache_substeps": True,
    }
    track, report = kata.cloth_motion(cloth, faces, body, surface, settings)
    return track, faces, body, surface, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="output .npz with cloth substeps and body keyframes")
    parser.add_argument("--backend", choices=["auto", "gpu", "cpu"], default="auto")
    args = parser.parse_args()
    cache, cloth_faces, keyframes, body_faces, receipt = bake(args.backend)
    np.savez(args.file, cloth=cache, faces=cloth_faces, body=keyframes, body_faces=body_faces)
    print(json.dumps(receipt, indent=2))  # noqa: T201
