"""What about a drawn stroke would go unseen: that it lies under the skin, or that an opening tears it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.native.mesh import ray_hits
from kata.kernels.stroke.line import REST, XYZ, Surface, dot

if TYPE_CHECKING:
    from kata.kernels.stroke.draw import Drawn

# How far under the skin still counts as on it, in metres.
_ON = 1e-5
# How many times its even steps a stroke may be apart before it is torn. Skin that stretches stays well below.
_TORN = 6.0


def hidden(surface: Surface, drawn: Drawn) -> float:
    """How deep under the skin a stroke that lies there whole is at its deepest, or 0."""
    points = drawn.states[REST].reshape(-1, XYZ)
    skin = surface.nearest(points)
    normal = skin.read(surface.normals(REST))
    deep = dot(skin.read(surface.positions) - points, normal)[:, 0]
    if deep.min() <= _ON:
        return 0.0
    # Beside an open edge the skin next to a point says nothing. It is covered only where there is skin over it.
    hits = ray_hits(surface.positions.astype(np.float32), surface.triangles, points, normal)
    over = np.full(len(points), np.inf)
    np.minimum.at(over, hits["ray"], hits["distance"])
    return float(deep.max()) if bool(np.all(over <= 2 * deep + _ON)) else 0.0


def torn(drawn: Drawn) -> tuple[str, float] | None:
    """The state in which rows of a stroke on the skin are furthest apart, and how far, when that is a tear."""
    steps = {name: np.linalg.norm(np.diff(grid, axis=0), axis=2).max() for name, grid in drawn.states.items()}
    even = float(np.median(np.linalg.norm(np.diff(drawn.states[REST], axis=0), axis=2)))
    # The stroke at rest says more than any state it is torn in as well.
    worst = REST if steps[REST] > _TORN * even else max(steps, key=lambda name: steps[name])
    return (worst, float(steps[worst])) if steps[worst] > _TORN * even else None
