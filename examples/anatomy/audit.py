"""Measure one trajectory against the independent shell on the same material samples."""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import kata

from .specimen import DATA, MM, Array, Config, boundary


def trajectory(directory: Path) -> list[Config]:
    rows: list[Config] = json.loads((directory / "log.json").read_text())
    return rows


def humerus(nodes: Array, moved: Array, axis: Array) -> float:
    u, _, vt = np.linalg.svd((nodes - nodes.mean(0)).T @ (moved - moved.mean(0)))
    direction = axis @ u @ vt
    return float(np.degrees(np.arctan2(direction[0], -direction[1])))


def offsets(data: Array) -> Config:
    gap, slip = data.reshape(-1, 2).T * MM
    return {"gap_mm": [float(gap.min()), float(gap.max())], "max_slip_mm": float(slip.max())}


def audit(directory: Path, reference: Path) -> list[Config]:
    rows = trajectory(directory)
    oracle = trajectory(reference)
    # Adaptive substeps can differ. Repeated angles belong to successive passes.
    samples = defaultdict(deque)
    for entry in oracle:
        samples[entry["angle"]].append(entry["step"] + ".npz")
    rest = np.load(directory / "rest.npz")
    other = np.load(reference / "rest.npz")
    distance, order = cKDTree(other["ref"]).query(rest["ref"])
    np.testing.assert_allclose(distance, 0, atol=np.finfo(np.float32).eps)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(other["ref"])))
    lo, hi = DATA["axilla"]["roi_xy_mm"]
    xy = rest["ref"][:, :2] * MM
    region = np.all((xy > lo) & (xy < hi), axis=1)
    arm = np.unique(rest["upper_arm.L"])
    bones = np.vstack([rest[name] for name in DATA["solids_mm"]])
    outer = boundary(rest["cells"])
    faces = np.vstack((rest["faces"], bones + len(order)))
    initial = np.load(directory / "0.npz")["p"]
    patches = json.loads((directory / "system.json").read_text())["patches"]
    results = []
    for row in rows:
        file = row["step"] + ".npz"
        with np.load(directory / file) as frame:
            p, x = frame["p"], frame["state"]
            matches = samples[row["angle"]]
            difference = None
            if matches:
                difference = np.linalg.norm(p - np.load(reference / matches.popleft())["p"][order], axis=1) * MM
            crossing = kata.intersecting_faces(np.vstack((p, x)), faces)["crossing"]
            results.append(
                {
                    "step": row["step"],
                    "angle": row["angle"],
                    "measured_deg": humerus(rest["nodes"][arm], x[arm], rest["axis"]),
                    "crossings_with_bones": crossing.tolist(),
                    "tissue_crossings": kata.intersecting_faces(x, outer)["crossing"].tolist(),
                    "max_from_initial_mm": float(np.linalg.norm(p - initial, axis=1).max() * MM),
                    "axilla_p95_mm": None if difference is None else float(np.percentile(difference[region], 95)),
                    "max_mm": None if difference is None else float(difference.max()),
                    "active_pairs": int(np.count_nonzero(frame["gaps"] < 0)),
                    "patches": {name: offsets(frame[name]) for name in patches},
                }
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    options = parser.parse_args()
    report = audit(options.directory, options.reference)
    (options.directory / "audit.json").write_text(json.dumps(report, indent=2))
