"""Synthetic hair fixtures F1 to F7; `crates/kata-hair/tests/fixtures.rs` builds the same ones."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.algorithms import hair

if TYPE_CHECKING:
    from collections.abc import Callable

    from kata.core.value import Geometry

RADIUS = 0.09
BANK_AZIMUTHS = (18.0, 54.0, 90.0, 126.0, 162.0)
OPEN_AZIMUTHS = (30.0, 60.0, 90.0, 120.0, 150.0)
ARCHED_SECTION = [
    [-1.0, 0.40],
    [-0.8, 0.62],
    [-0.42, 0.94],
    [0.0, 1.0],
    [0.42, 0.94],
    [0.8, 0.62],
    [1.0, 0.4],
    [0.0, -0.62],
]
UP = np.array([0.0, 1.0, 0.0])


def scalp_guide(azimuth_deg: float, side: float, root_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Follow the scalp sphere from `root_deg` to 95 degrees, then hang straight down."""
    azimuth = math.radians(azimuth_deg)
    outward = np.array([side * math.sin(azimuth), 0.0, -math.cos(azimuth)])
    thetas = [math.radians(root_deg + (95.0 - root_deg) * i / 11.0) for i in range(12)]
    radial = [UP * math.cos(theta) + outward * math.sin(theta) for theta in thetas]
    points = [r * RADIUS for r in radial]
    points += [points[11] - UP * (0.02 * i) for i in range(1, 9)]
    return np.array(points), np.array(radial + [outward] * 8)


def banks(azimuths: tuple[float, ...], root_deg: float, *, thick: str = "") -> Geometry:
    """Build two mirrored banks of scalp guides; `thick` names one strand with doubled thickness."""
    specs = {}
    for side_name, side in (("l", -1.0), ("r", 1.0)):
        for index, azimuth in enumerate(azimuths):
            name = f"{side_name}{index}"
            points, normals = scalp_guide(azimuth, side, root_deg)
            thickness = 0.01704 if name == thick else 0.00852
            specs[name] = {"points": points, "normal": normals, "width": 0.05, "thickness": thickness}
    guides: Geometry = hair.hair_guides(guides=specs)
    return guides


def seam(half: float) -> Geometry:
    points = [[0.0, RADIUS, -half + 2.0 * half * i / 4.0] for i in range(5)]
    guides: Geometry = hair.hair_guides(guides={"part": {"points": points, "normal": UP}})
    return guides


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


def _parted(guides: Geometry, part: Geometry, overrides: dict[str, Any]) -> tuple[Geometry, dict[str, Any]]:
    settings: dict[str, Any] = {
        "root_seam": part,
        "seam_depth_m": 0.0022,
        "split_u": 0.35,
        "wrap": True,
        "flute_depth": {"root": 0.30, "mid": 0.35, "split": 0.34},
        **overrides,
    }
    swept: tuple[Geometry, dict[str, Any]] = hair.hair_canopy(guides, **settings)
    return swept


_STAGGERED = [0.5, 0.392, 0.346, 0.346, 0.016] * 2
_PARTED: dict[str, tuple[Callable[[], Geometry], float, dict[str, Any]]] = {
    "f1": (lambda: banks(BANK_AZIMUTHS, 12.0), 0.02, {}),
    "f2": (lambda: banks(BANK_AZIMUTHS, 20.0), 0.01, {}),
    "f3": (lambda: banks(BANK_AZIMUTHS, 20.0), 0.02, {"split_u": _STAGGERED}),
    "f4": (lambda: banks(OPEN_AZIMUTHS, 20.0), 0.02, {"wrap": False}),
    "f7": (lambda: banks(BANK_AZIMUTHS, 12.0, thick="r2"), 0.02, {}),
    "f1_arched": (lambda: banks(BANK_AZIMUTHS, 12.0), 0.02, {"custom_section": ARCHED_SECTION}),
}
_FORKED: dict[str, Callable[[], Geometry]] = {
    "f5": lambda: fork((-0.04, 0.04), 0.0, 0.0),
    "f6": lambda: fork((-0.04, 0.0, 0.04), 30.0, 40.0),
}
NAMES = (*_PARTED, *_FORKED)


def sweep(name: str) -> tuple[Geometry, Geometry, dict[str, Any]]:
    """Return `(guides, swept hair, report)` of one fixture."""
    if name in _FORKED:
        guides = _FORKED[name]()
        return guides, *hair.hair_cards(guides)
    build, half, overrides = _PARTED[name]
    guides = build()
    return guides, *_parted(guides, seam(half), overrides)
