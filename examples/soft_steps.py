"""One way an agent can walk soft parts through a large motion with soft_solve.

The stepping policy is the agent's: where to split the motion, how to react to a failed step, which pins to keep.
This example halves a failed step until it passes or gets too small. `pose(t)` returns the character posed a
fraction `t` of the way (for example with kata.joint_pose), so soft_solve pulls the fixed points there.
"""

from collections.abc import Callable
from typing import Any

from kata import legacy as kata

# The smallest step, as a share of the whole motion, this walk tries before giving up.
SMALLEST = 1.0 / 64


def passed(result: dict[str, Any], reach_m: float) -> bool:
    progress, geometry = result["progress"], result["geometry"]
    misses = [r["max_m"] for r in progress["reached"].values()]
    flipped = any(cells for cells in geometry["inverted_cells"].values())
    return progress["converged"] and not flipped and geometry["crossing_free"] and max(misses, default=0.0) <= reach_m


def attempt(
    character: kata.Character, settings: dict[str, Any], start: dict[str, Any] | None, reach_m: float
) -> dict[str, Any] | None:
    """One step from `start`, or `None` when it failed a check or Stark stopped."""
    request = settings if start is None else settings | {"start": start}
    try:
        result = kata.soft_solve(character, request)
    except kata.KataError as error:
        if error.code != "solver_failed":
            raise
        return None
    return result if passed(result, reach_m) else None


def walk(
    pose: Callable[[float], kata.Character],
    settings: dict[str, Any],
    stops: list[float],
    *,
    start: dict[str, Any] | None = None,
    reach_m: float = 1.0e-6,
) -> list[tuple[float, dict[str, Any]]]:
    """Solve at each stop in turn, each from the last good result; return every accepted (fraction, result).

    The walk starts from `start` (a previous result's bodies), or else from a solve at the rest pose, `pose(0)`.
    """
    done: list[tuple[float, dict[str, Any]]] = []
    if start is None:
        rest = attempt(pose(0.0), settings, None, reach_m)
        if rest is None:
            message = "the rest pose does not solve; fix it before walking"
            raise RuntimeError(message)
        start = rest["bodies"]
        done.append((0.0, rest))
    at = 0.0
    for stop in stops:
        while at < stop:
            step = stop - at
            result = attempt(pose(at + step), settings, start, reach_m)
            while result is None:
                step /= 2
                if step < SMALLEST:
                    message = f"no step from {at} toward {stop} passed"
                    raise RuntimeError(message)
                result = attempt(pose(at + step), settings, start, reach_m)
            at += step
            start = result["bodies"]
            done.append((at, result))
    return done
