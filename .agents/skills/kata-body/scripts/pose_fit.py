"""Carry a start hand or foot onto a reference: first near it, then onto its surface. Millimetres."""

from typing import Any

import numpy as np

import kata
from kata.algorithms import surface
from pose_branches import Array, Sections, line, moved, prepose, vertices, xyz
from pose_contact import separate
from pose_inspect import inspect_fit, inspect_reference, measured

SINE = 0.105  # least sine of a corner
SIDE = 0.105  # least side of a quad, mm


def prepare_corners(p: Array, q: Array, iterations: int = 16) -> Array:
    """Open corners that are flat or turned in, and lengthen sides that are too short."""
    p = p.copy()
    for _ in range(iterations):
        v = p[q]
        u = np.roll(v, -1, axis=1) - v
        w = np.roll(v, 1, axis=1) - v
        n = np.cross(u, w)
        mid = n.mean(1)
        mid /= np.maximum(1e-12, np.linalg.norm(mid, axis=1, keepdims=True))
        sine = np.einsum("ijk,ik->ij", n, mid)
        length = np.linalg.norm(u, axis=2)
        short = SINE * length * np.roll(length, 1, axis=1) - sine
        a, b = np.nonzero(short > 1e-6)
        r, s = np.where(length < SIDE)
        if len(a) + len(r) == 0:
            break
        ahead = np.cross(w[a, b], mid[a])
        behind = np.cross(mid[a], u[a, b])
        own = -ahead - behind
        scale = short[a, b] / np.maximum(1e-8, (ahead * ahead + behind * behind + own * own).sum(1))
        for k, way in ((0, own), (1, ahead), (-1, behind)):
            np.add.at(p, q[a, (b + k) % 4], way * np.minimum(scale, 0.38)[:, None] * 0.87)
        pad = 0.48 * u[r, s] * (0.108 / np.maximum(length[r, s], 1e-8) - 1)[:, None]
        np.add.at(p, q[r, s], -pad)
        np.add.at(p, q[r, (s + 1) % 4], pad)
    return p


def pull(guess: kata.Geometry, goal: Sections, *, hand: bool) -> tuple[kata.Geometry, dict[str, Any]]:
    """Lay the cage on the reference, each digit on its own part of it. The cuff stays level."""
    rules: dict[str, Any] = {k[7:]: {"fair": 0.04} for k in guess.face if k.startswith("region/")}
    for n in goal.names:
        rules[("finger_" if hand else "") + n + ".L"] = {"target": n, "fair": 0.02}
        rules["nail_" + n + ".L"] = {"target": n, "fair": 0.015}
    laid, report = surface.subd_fit(
        guess,
        goal.target(),
        settings={"regions": rules, "backend": "cpu", "size": 1.0},
        boundary_locks={"hand_cuff.L" if hand else "foot_cuff.L": "planar"},
    )
    return laid, report


def _leave_out_overlaps(target: kata.Geometry, source: dict[str, Any], goal: Sections, *, hand: bool) -> None:
    """Drop faces where two digits of the reference share a place. A nail may cut its own finger."""
    row = {int(key): i for i, key in enumerate(target.face["id"])}
    label = goal.label[vertices(target)].max(axis=1)
    faces: set[int] = set()
    digits: set[int] = set()
    for a, b in source["overlap_pairs"]:
        i, j = int(label[row[a]]), int(label[row[b]])
        digits.update((i, j))
        if i != j or not hand:
            faces.update((a, b))
    goal.exclude = sorted(faces)
    source["overlap_digits"] = [goal.names[j] for j in sorted(digits) if j >= 0]
    source["excluded_faces"] = goal.exclude


class PreflightError(ValueError):
    """The reference or the first placement is not fit for a pull. What was found is in `report`."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def prepare_fit(
    cage: kata.Geometry, reference: kata.Geometry, *, hand: bool
) -> tuple[kata.Geometry, Sections, dict[str, Any]]:
    """The start brought near, the digits of the reference, and a report. Refuses before the slow part."""
    target, states = measured(reference)
    source = inspect_reference(target)
    source["states"] = states
    report: dict[str, Any] = {"reference": source}
    if source["components"] != 1:
        message = (
            f"Expected one connected skin, found {source['components']} pieces. Weld seams and select a continuous "
            "palm or sole. A detached glove needs independent coverage."
        )
        raise PreflightError(message, report)
    try:
        goal = Sections(target, hand)
        if source["crossing_pairs"]:
            _leave_out_overlaps(target, source, goal, hand=hand)
        first = prepose(cage, goal, hand)
    except ValueError as e:
        raise PreflightError(str(e), report) from e
    report["branches"] = {
        n: {"web_mm": float(a), "end_mm": float(b)} for n, a, b in zip(goal.names, goal.level, goal.end, strict=True)
    }
    report["cuff_y_mm"] = goal.cuff_y_mm
    if hand:
        report["missing_length_mm"] = max(0.0, goal.cuff_y_mm - float(xyz(cage)[line(cage, "hand_cuff"), 1].mean()))
    else:
        report["heel"], report["missing_length_mm"] = goal.heel, goal.shortage
    p = prepare_corners(xyz(first), vertices(cage))
    guess = moved(first, separate(first, p, xyz(cage), prepare_corners, hand=hand))
    report["prepose"] = inspect_fit(guess)
    if not report["prepose"]["clean"]:
        message = "Unsafe prepose. See report['prepose'] for face IDs and try a start with a closer pose."
        raise PreflightError(message, report)
    return guess, goal, report
