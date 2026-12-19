"""Locate section controls on a neutral muscle_profile input in model space."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from kata import legacy as kata

from .supports import Report, Rows, shells


def _slice(y: NDArray[np.float64], triangles: Rows, t: NDArray[np.float64], height: float) -> NDArray[np.float64]:
    a = triangles.ravel()
    b = np.roll(triangles, -1, axis=1).ravel()
    crossing = (y[a] < height) & (height < y[b]) | (y[b] < height) & (height < y[a])
    lo, hi = a[crossing], b[crossing]
    u = (height - y[lo]) / (y[hi] - y[lo])
    return np.concatenate((t[a[y[a] == height]], t[lo] + u * (t[hi] - t[lo])))


def _profile(body: kata.Character, path: str) -> Report:
    steps: list[Report] = kata.recipe(body, path)["steps"]
    profiles = [s for s in steps if s["op"].split("@")[0] == "muscle_profile"]
    if len(profiles) != 1:
        msg = "Select a part with one muscle_profile. A muscle_shape uses surface distances."
        raise ValueError(msg)
    return profiles[0]


def profile_at(
    body: kata.Character,
    path: str,
    *,
    height_m: float | None = None,
    pick: tuple[int, Sequence[float]] | None = None,
) -> list[Report]:
    """Give each shell's midpoint and span of at values for a Y cut or one (triangle row, bary) pick."""
    if (height_m is None) == (pick is None):
        msg = "Supply either height_m or a (face, bary) pick on the profile mesh."
        raise ValueError(msg)
    step = _profile(body, path)
    part = body.part(path)
    points = part.positions.astype(float)
    projection = points @ step["params"]["profile"]["long_axis"]
    results = []
    for shell, faces in shells(part):
        if pick is not None and pick[0] not in faces:
            continue
        triangles = part.indices[faces].astype(np.intp)
        along = projection[triangles]
        if np.ptp(along) == 0:
            continue
        t = (projection - along.min()) / np.ptp(along)
        if height_m is not None:
            values = _slice(points[:, 1], triangles, t, height_m)
        elif pick is not None:
            face, weights = pick
            values = np.array([t[part.indices[face]] @ weights])
        if values.size:
            low, high = float(values.min()), float(values.max())
            results.append({"step": step["step"], "shell": shell, "at": (low + high) / 2, "span": (low, high)})
    return results
