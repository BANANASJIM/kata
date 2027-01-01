"""What the scripts of several skills use."""

from collections.abc import Iterable, Mapping
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

import kata

BASE = Path(__file__).resolve().parents[4] / "library"  # the models that come with Kata
Array = np.ndarray
Triple = tuple[float, float, float] | np.ndarray


def ease(t: ArrayLike) -> Array:
    """0 below 0, 1 above 1, and a soft way between."""
    u = np.clip(np.asarray(t, float), 0, 1)
    return np.asarray(u * u * (3 - 2 * u))


def near(x: Array, at: Triple, reach: Triple) -> Array:
    """How much each place belongs to the neighbourhood of `at`: 1 there, fading over `reach`, one for each axis."""
    return np.asarray(np.exp(-(((x - np.array(at)) / reach) ** 2).sum(1))[:, None])


def unit(v: ArrayLike) -> Array:
    """The same directions with length 1."""
    a = np.asarray(v, float)
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    if (length < 1e-9).any():
        message = "Two places are the same, so there is no direction between them"
        raise ValueError(message)
    return np.asarray(a / length)


def distances(p: Array) -> Array:
    """The length of a line up to each of its points."""
    return np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def known(name: str, names: Iterable[str], what: str) -> str:
    """`name`, or an error that lists the nearest of the names there are."""
    have = sorted(names)
    if name in have:
        return name
    close = get_close_matches(name, have, n=5, cutoff=0.3) or have[:5]
    rest = f" and {len(have) - len(close)} more" if len(have) > len(close) else ""
    message = (
        f"No {what} {name!r}. There are {', '.join(close)}{rest}" if have else f"No {what} {name!r}: there are none"
    )
    raise ValueError(message)


def geometry(c: kata.Character | Mapping[str, Any], slot: str) -> kata.Geometry:
    """The mesh in a slot of a character, or of what `kata.posed` makes of one."""
    values = c.values if isinstance(c, kata.Character) else c
    value = values[known(slot, values, "slot")]
    if not isinstance(value, kata.Geometry):
        message = f"{slot} holds no mesh"
        raise TypeError(message)
    return value


def bare_triangles(g: kata.Geometry) -> kata.Geometry:
    """A mesh of quads as triangles without names, lines or IDs of its own: what a model from elsewhere looks like."""
    quads = np.asarray(g.corner["point"]).reshape(-1, 4)
    return kata.Geometry.polygons(g.point["position"], quads[:, [0, 1, 2, 0, 2, 3]].ravel(), 3)
