"""How much of the turn of a limb the cloth around it takes, by the way the limb goes and by where the cloth hangs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

# Places round a limb in degrees from its front, outwards, so that the other limb is at about -50.
PLACES = (-146.0, -100.0, -53.0, -34.0, 0.0, 90.0, 135.0)
# A way the limb goes: the turn forward and the turn outward in degrees. Then the shares at PLACES. They are rounded
# from the skirts of about 35 finished game characters by two studios, where each chain was posed by hand.
WAYS: dict[str, tuple[float, float, tuple[float, ...]]] = {
    "forward": (45.0, 0.0, (0.02, 0.0, 0.0, 0.6, 0.77, 0.27, 0.09)),
    "up": (90.0, 0.0, (0.01, 0.0, 0.07, 0.78, 0.88, 0.28, 0.05)),
    "high": (120.0, 0.0, (0.1, 0.02, 0.1, 0.8, 0.96, 0.62, 0.28)),
    "out": (0.0, 45.0, (0.03, 0.0, 0.0, 0.03, 0.34, 0.58, 0.26)),
    "far_out": (0.0, 90.0, (0.06, 0.0, 0.0, 0.0, 0.3, 0.61, 0.33)),
    "up_and_out": (80.0, 45.0, (0.02, 0.0, 0.0, 0.45, 0.8, 0.5, 0.15)),
    "back": (-45.0, 0.0, (0.43, 0.2, 0.0, 0.0, 0.1, 0.23, 0.52)),
    "in": (0.0, -30.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
}
# What a file can hold is one share for all ways. Sitting and a raised knee show most.
ONE_WAY = "up"


def shares(way: Sequence[float], around: float) -> float:
    """The share at a place round the limb, between those of the table."""
    return float(np.interp(around, PLACES, way, period=360.0))


def turn(forward: float, outward: float, side: float) -> NDArray[np.float64]:
    """The turn of a limb that hangs down: its axis, as long as its degrees. `side` is 1 on the left, else -1."""
    return np.array([-forward, 0.0, side * outward])


def table(ways: Mapping[str, Sequence[float]] | None) -> dict[str, tuple[float, float, tuple[float, ...]]]:
    """The ways with the shares that were given in place of the usual ones."""
    out = dict(WAYS)
    for name, given in (ways or {}).items():
        if name not in WAYS:
            message = f"ways has no {name!r}; the limb goes {list(WAYS)}"
            raise ValueError(message)
        if len(given) != len(PLACES):
            message = f"ways[{name!r}] takes a share for each of the places {list(PLACES)} degrees round the limb"
            raise ValueError(message)
        out[name] = (*WAYS[name][:2], tuple(float(share) for share in given))
    return out
