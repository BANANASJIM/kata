"""Hair guides for tests and their largest turn."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.algorithms import curve, hair

if TYPE_CHECKING:
    from collections.abc import Callable

    from kata.core.value import Geometry


def fork(lateral: tuple[float, ...], bend_deg: float, twist_deg: float) -> Geometry:
    """Bend a trunk by `bend_deg`, twist it by `twist_deg`, then split it along the twisted width."""

    def heading(deg: float) -> np.ndarray:
        return np.array([0.0, -math.cos(math.radians(deg)), math.sin(math.radians(deg))])

    def outward(deg: float) -> np.ndarray:
        return np.array([0.0, math.sin(math.radians(deg)), math.cos(math.radians(deg))])

    position = np.array([0.0, 0.30, 0.0])
    lean = np.array([0.0, 0.0, 0.004 / 3.0])
    trunk, normals = [position], [outward(0.0)]
    for i in range(3):
        deg = bend_deg * i / 2.0
        position = position + (heading(deg) * 0.06 + lean)
        trunk.append(position)
        normals.append(outward(deg))
    specs: dict[str, Any] = {
        "trunk": {
            "points": trunk,
            "normal": normals,
            "width": 0.05,
            "thickness": 0.00852,
            "twist": [twist_deg * i / 3.0 for i in range(4)],
        }
    }
    down, normal, turn = heading(bend_deg), outward(bend_deg), math.radians(twist_deg)
    side = np.array([1.0, 0.0, 0.0])
    across = side * math.cos(turn) + normal * math.sin(turn)
    out = normal * math.cos(turn) - side * math.sin(turn)
    for index, x in enumerate(lateral):
        specs[f"child{index}"] = {
            "parent": "trunk",
            "branch_at": 3,
            "points": [
                position + (across * (x * spread) + down * drop + out * lift)
                for spread, drop, lift in ((0.25, 0.030, 0.002), (0.70, 0.075, 0.004), (1.0, 0.120, 0.006))
            ],
            "normal": normal,
            "width": 0.026,
            "thickness": 0.0071,
            "twist": twist_deg,
        }
    guides: Geometry = hair.hair_guides(guides=specs)
    return guides


_GUIDES: dict[str, Callable[[], Geometry]] = {
    "fork": lambda: fork((-0.04, 0.04), 0.0, 0.0),
    "threefold": lambda: fork((-0.04, 0.0, 0.04), 30.0, 40.0),
}
NAMES = tuple(_GUIDES)


def sweep(name: str) -> tuple[Geometry, Geometry, dict[str, Any]]:
    """Return `(guides, swept hair, report)` of one fixture."""
    guides = _GUIDES[name]()
    return guides, *hair.hair_cards(guides)


def max_turn_deg(guides: Geometry) -> float:
    _, report = curve.curve_fair(guides)
    return math.degrees(math.acos(report["min_turn_cos_before"]))
