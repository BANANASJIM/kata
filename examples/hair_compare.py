"""Compare two aligned rest shapes. Keep the same world frame across design revisions."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

import kata

type Angle = tuple[float, float]


def surface(character: kata.Character, paths: Sequence[str]) -> kata.Part:
    """Pool the selected triangles before sampling so small parts get their share by area."""
    if not paths:
        msg = "Give at least one hair part"
        raise ValueError(msg)
    positions, faces = [], []
    start = 0
    for path in paths:
        part = character.part(path)
        positions.append(part.positions)
        faces.append(part.indices + start)
        start += len(part.positions)
    return kata.Part(np.vstack(positions), np.vstack(faces))


def distances(source: kata.Part, target: kata.Part, samples: int = 48000) -> NDArray[np.float32]:
    """Area-weighted point-to-triangle distances in meters. Swap arguments for the other direction."""
    rng = np.random.default_rng(411)
    a, b, c = source.positions[source.indices].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1).astype(float)
    if not area.sum():
        msg = "Sample a surface with nonzero triangle area"
        raise ValueError(msg)
    i = rng.choice(len(a), samples, p=area / area.sum())
    uv = rng.random((samples, 2), dtype=np.float32)
    outside = uv.sum(axis=1) > 1
    uv[outside] = 1 - uv[outside]
    points = a[i] + (b[i] - a[i]) * uv[:, :1] + (c[i] - a[i]) * uv[:, 1:]
    return kata.closest_points(target.positions, target.indices, points)["distance"]


def sphere(count: int = 144) -> list[Angle]:
    """Fibonacci directions plus level, raised, lowered and polar views, in degrees."""
    views = [(i * 137.50776405 % 360, float(np.rad2deg(np.arcsin(1 - (2 * i + 1) / count)))) for i in range(count)]
    views.extend((yaw, pitch) for pitch in (0, 45, -45) for yaw in range(0, 360, 45))
    return [*views, (0, 90), (0, -90)]


def compare(
    reference: kata.Part,
    candidate: kata.Part,
    center: Sequence[float],
    radius: float,
    views: Sequence[Angle],
) -> list[dict[str, float | None]]:
    """Silhouette IoU and mean absolute visible depth difference in meters on shared pixels."""
    pair = [kata.Character().with_part("hair", part) for part in (reference, candidate)]
    for part in (reference, candidate):
        extent = np.linalg.norm(part.positions - center, axis=1).max()
        if extent >= radius:
            msg = f"To avoid cropping, use a common radius greater than {extent:.6g} m"
            raise ValueError(msg)

    def render(c: kata.Character, yaw: float, pitch: float) -> tuple[NDArray[np.bool_], NDArray[np.float32]]:
        x, y = np.sin(np.radians([yaw, pitch]))
        u, v = np.cos(np.radians([yaw, pitch]))
        recipe = {
            "direction": [x * v, y, u * v],
            "up": [-x * y, v, -u * y],
            "target": {"point": {"at": list(center), "radius": radius}},
            "projection": "orthographic",
            "margin": 0,
            "near": 0.01,
            "shading": "clay",
        }
        image = kata.render(c, recipe, size=(320, 320), channels=["id", "depth"])
        return image.channels["id"][:, :, 0] >= 0, image.channels["depth"]

    rows = []
    for yaw, pitch in views:
        (a, front), (b, other) = (render(c, yaw, pitch) for c in pair)
        shared, union = a & b, a | b
        rows.append(
            {
                "yaw": yaw,
                "pitch": pitch,
                "iou": float(shared.sum() / union.sum()) if union.any() else None,
                "depth": float(np.abs(front[shared] - other[shared]).mean()) if shared.any() else None,
            }
        )
    return rows
