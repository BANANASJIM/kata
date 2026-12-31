"""A display cut in model space. Only framing needs the intersections of the edges."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.camera import finite_vector

if TYPE_CHECKING:
    from numpy.typing import NDArray


def plane(given: Any) -> NDArray[np.float32] | None:
    if given is None:
        return None
    if not isinstance(given, Mapping) or given.keys() != {"origin", "normal"}:
        message = "clip needs a plane with origin and normal. The normal points to the side to keep"
        raise ValueError(message)
    origin = finite_vector("clip.origin", given["origin"], 3)
    normal = finite_vector("clip.normal", given["normal"], 3)
    length = np.max(np.abs(normal))
    if not length:
        message = "clip.normal must be nonzero and point to the side to keep"
        raise ValueError(message)
    normal = normal / length
    # Round once for both the renderer and framing. A vertex on the plane must stay on it in both.
    return np.append(normal, -normal @ origin).astype(np.float32)


def distances(points: NDArray[Any], equation: NDArray[np.float32]) -> NDArray[np.float64]:
    """Snap cancellation at the plane to zero as in the vertex shader and automatic framing."""
    d = points @ equation[:3] + equation[3]
    roundoff = np.finfo(np.float32).eps * (np.abs(points) @ np.abs(equation[:3]) + abs(equation[3]))
    return np.asarray(np.where(np.abs(d) <= roundoff, 0, d), dtype=np.float64)
