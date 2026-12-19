"""An algorithm as an agent would write it: one file, one function, published to a Library by the slice test."""

import numpy as np

from kata.core.value import Geometry


def keep_clear(geometry: Geometry, other: Geometry, *, gap_m: float) -> tuple[Geometry, dict[str, int]]:
    """Push each point nearer than `gap_m` to a point of `other` straight away from it, out to the gap."""
    position = geometry.point["position"].astype(np.float64)
    away = position[:, None] - other.point["position"][None].astype(np.float64)
    nearest = (away**2).sum(axis=2).argmin(axis=1)
    away = away[np.arange(len(position)), nearest]
    distance = np.linalg.norm(away, axis=1)
    near = (distance < gap_m) & (distance > 0)
    position[near] += away[near] / distance[near, None] * (gap_m - distance[near, None])
    return geometry.replace(point={"position": position}), {"pushed": int(near.sum())}
