"""Fair and inspect the lines running across a fitted boundary."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh.patch_stitch import compute_harmonic_weights
from kata.kernels.mesh.seam import MAX_NORMAL_ANGLE_DEG
from kata.kernels.mesh.seam_sync import RingBand, bfs_transition_rings, ring_falloff

if TYPE_CHECKING:
    from numpy.typing import NDArray


_PASSES = 16
_TRANSITION_RINGS = 6
# Share of the width of an opening at which a gap gets a warning. A gap wider than the opening is refused.
_WIDE_GAP = 0.25


def check_gap(gap: float, rim: NDArray[np.float64]) -> list[str]:
    """Closing a gap stretches both surfaces, so one that is large for its opening means a misplaced part."""
    width = 2 * float(np.linalg.norm(rim - rim.mean(axis=0), axis=1).mean())
    message = f"the rims are {gap * 1000:.1f} mm apart at an opening {width * 1000:.1f} mm wide"
    if gap > width:
        message += ". Move the part onto its opening first"
        raise ValueError(message)
    return [f"{message}, and both sides were stretched to meet. Check the placement"] if gap > _WIDE_GAP * width else []


def band(faces: list[list[int]], loop: list[int], openings: list[list[int]] | None = None) -> RingBand:
    """Include one fixed row for the last tangent, also on short pieces."""
    rows = bfs_transition_rings(faces, loop, _TRANSITION_RINGS + 1)
    if openings and len(openings) > 1 and len(rows.rings) > 1:
        # Keep a fixed row between fits, even if the other opening has yet to be fitted.
        others = {v for rim in openings for v in rim}.difference(loop)
        nearby = bfs_transition_rings(faces, sorted(others), _TRANSITION_RINGS + 1)
        distance = {v: i for i, ring in enumerate(nearby.rings) for v in ring}
        active = set(loop)
        ways = Counter(u for parents in rows.prev_neighbors.values() for u in parents)
        fixed = []
        for i, ring in enumerate(rows.rings[1:], 1):
            inside = []
            for v in ring:
                parents = [u for u in rows.prev_neighbors[v] if u in active]
                if not parents or v in others:
                    # A rim point with another way out stays a branch.
                    rows.prev_neighbors[v] = [u for u in parents if ways[u] > 1]
                    continue
                rows.prev_neighbors[v] = parents
                if i == len(rows.rings) - 1 or distance.get(v, i + 2) <= i + 1:
                    fixed.append(v)
                else:
                    inside.append(v)
            active.update(inside)
            rows.rings[i] = inside
        rows.rings[-1] = fixed
    return RingBand(rows.rings, rows.prev_neighbors, max(0, len(rows.rings) - 2))


def fit(
    xyz: NDArray[np.float64], faces: list[list[int]], band: RingBand, target: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Spread displacements in the local strip by edge length and angle, even across changes of density."""
    moved = xyz.copy()
    seam = band.seam_rows
    moved[seam] = target
    inside = [v for ring in band.rings[1:-1] for v in ring]
    if inside and not np.array_equal(target, xyz[seam]):
        pinned = [*seam, *band.rings[-1]]
        local = pinned + inside
        index = {v: i for i, v in enumerate(local)}
        cells = [[index[v] for v in f] for f in faces if all(v in index for v in f)]
        weights = compute_harmonic_weights(xyz[local], cells, range(len(pinned)), range(len(pinned), len(local)))
        moved[inside] += weights[:, : len(seam)] @ (target - xyz[seam])
    return moved


def _steps(band: RingBand, offset: int) -> dict[int, list[int]]:
    steps: dict[int, list[int]] = {}
    for v, parents in band.prev_neighbors.items():
        for u in parents:
            steps.setdefault(u + offset, []).append(v + offset)
    return steps


def smooth(
    positions: tuple[NDArray[np.float64], NDArray[np.float64]],
    bands: tuple[RingBand, RingBand],
    limit: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    """Relax along the strips by at most `limit`, with the outer rows fixed to preserve the cross section."""
    host, part = bands
    offset = len(positions[0])
    xyz = np.concatenate(positions)
    seam = np.asarray(host.seam_rows)
    other = np.asarray(part.seam_rows) + offset

    # Stop at branches. The average of a fan can pull a pole into a neighboring face.
    left, right = _steps(host, 0), _steps(part, offset)
    lines = [(left.get(a, []), a, right.get(b, []), 0) for a, b in zip(seam.tolist(), other.tolist(), strict=True)]
    for band, steps, start, side in ((host, left, 0, -1), (part, right, offset, 1)):
        for depth, ring in enumerate(band.rings[1:-1], 1):
            lines.extend(
                (
                    [i + start for i in band.prev_neighbors[row]],
                    row + start,
                    steps.get(row + start, []),
                    side * depth,
                )
                for row in ring
            )
    lines = [line for line in lines if len(line[0]) == len(line[2]) == 1]
    if not lines:
        return xyz[:offset], xyz[offset:], {"max_turn_before": None, "max_turn": None, "sharp_turns": []}
    prev, rows, following, rings = zip(*lines, strict=True)
    mid = np.asarray(rows)
    weights = np.asarray([ring_falloff(abs(r), _TRANSITION_RINGS) for r in rings])[:, None]

    before = np.asarray(prev).ravel()
    after = np.asarray(following).ravel()
    first = np.linalg.norm(xyz[mid] - xyz[before], axis=1, keepdims=True)
    last = np.linalg.norm(xyz[mid] - xyz[after], axis=1, keepdims=True)
    along = np.divide(first, first + last, out=np.zeros_like(first), where=first + last > 0)

    def angles() -> NDArray[np.float64]:
        a = xyz[mid] - xyz[before]
        b = xyz[after] - xyz[mid]
        return np.asarray(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1))))

    def turn(turns: NDArray[np.float64], i: int) -> dict[str, Any]:
        return {"ring": rings[i], "row": rows[i] - (offset if rings[i] > 0 else 0), "turn_deg": float(turns[i])}

    initial = angles()
    fitted = xyz.copy()
    for _ in range(_PASSES):
        target = xyz[before] + along * (xyz[after] - xyz[before])
        xyz[mid] += weights * (target - xyz[mid]) / 2
        xyz[other] = xyz[seam]
    shift = xyz - fitted
    furthest = float(np.linalg.norm(shift, axis=1).max())
    if furthest > limit:
        xyz = fitted + shift * (limit / furthest)
    turns = angles()
    return (
        xyz[:offset],
        xyz[offset:],
        {
            "max_turn_before": turn(initial, int(initial.argmax())),
            "max_turn": turn(turns, int(turns.argmax())),
            "sharp_turns": [turn(turns, int(i)) for i in np.flatnonzero(turns > MAX_NORMAL_ANGLE_DEG)],
        },
    )
