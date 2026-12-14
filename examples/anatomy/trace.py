"""Trace the material paths of the shoulder through the solved tetrahedra."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from .audit import trajectory
from .specimen import MM, Array, Config


def portals(cells: Array, path: Config) -> Array:
    corridor = cells[path["cells"]]
    faces = [path["origin"]]
    for left, right in pairwise(corridor):
        faces.append(np.intersect1d(left, right).tolist())
    faces.append(path["insertion"])
    # Each segment lies inside a single positive cell by convexity.
    for cell, (a, b) in zip(corridor, pairwise(faces), strict=True):
        if set(a) | set(b) != set(cell):
            msg = f"Invalid passage in {cell}"
            raise ValueError(msg)
    return np.array(faces)


def paths(directory: Path) -> dict[str, Array]:
    routes = json.loads((directory / "bundles.json").read_text())
    rest = np.load(directory / "rest.npz")
    cells = rest["cells"]
    blocks = json.loads((directory / "system.json").read_text())["blocks"]
    owners = {tuple(t): name for name, block in blocks.items() for t in block["cells"]}
    if set(owners) != set(map(tuple, cells)) or sum(len(b["cells"]) for b in blocks.values()) != len(cells):
        msg = "Missing or duplicate material assignment"
        raise ValueError(msg)
    result = {}
    for name, records in routes.items():
        for i, path in enumerate(records):
            if any(owners[tuple(cell)] != name for cell in cells[path["cells"]]):
                msg = f"Route outside {name}"
                raise ValueError(msg)
            faces = portals(cells, path)
            for face, bone in zip(faces[[0, -1]], path["structures"], strict=True):
                if not set(face) <= set(rest[bone].ravel()):
                    msg = f"Missing attachment on {bone}"
                    raise ValueError(msg)
            result[f"{name}.{i}"] = faces
    return result


def trace(directory: Path) -> list[Config]:
    routes = paths(directory)
    rows = []
    for row in trajectory(directory):
        state = np.load(directory / (row["step"] + ".npz"))["state"] * MM
        lengths = {}
        for name, faces in routes.items():
            centers = state[faces].mean(1)
            lengths[name] = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum())
        rows.append(
            {
                "step": row["step"],
                "angle": row["angle"],
                "valid": row["converged"] and row["geometry"]["valid"] and row["j"][0] > 0,
                "lengths_mm": lengths,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    options = parser.parse_args()
    (options.directory / "trace.json").write_text(json.dumps(trace(options.directory), indent=2))
