"""Build closed, separate bone proxies in the section frame."""

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

import kata
from examples.anatomy.specimen import MM, Array, Config, Groups
from kata import body

DESIGN = json.loads(Path(__file__).with_name("body.json").read_text())


def centers(base: Config, skin: kata.Part) -> Groups:
    cage = body.build(body.Form(**base["form"]))
    points = body.generate(base, level=0).part(body.SKIN).positions.astype(float) * MM
    # Surface layers can fan the toes out beyond the unloaded construction frame.
    toe = np.array([name.startswith("toe") for name in cage.names])
    points[: len(toe)][toe] = skin.positions[: len(toe)][toe] * MM
    rows: dict[str, list[Array]] = {}
    for name, point in zip(cage.names, points[: len(cage.names)], strict=True):
        row = name.rsplit(".", 1)[0]
        rows.setdefault(row, []).append(point)
        if name.startswith("torso.") and point[0]:
            rows[row].append(point * [-1, 1, 1])
    return {name: np.mean(row, axis=0) for name, row in rows.items()}


def solid(path: Array, width: float, depth: float) -> tuple[Array, Array]:
    axis = path[-1] - path[0]
    # Keep the wide axis of the girdle in the frontal plane and that of the feet transverse.
    up = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    if width != depth:
        up = np.cross(axis, [0, 0, 1] if abs(axis[1]) > abs(axis[2]) else [0, 1, 0])
    up /= np.linalg.norm(up)
    side = np.cross(axis, up) / np.linalg.norm(axis)
    count, sides = DESIGN["station_count"], DESIGN["sides"]
    theta = np.arange(sides) * (2 * np.pi / sides)
    ring = width * np.outer(np.cos(theta), up) + depth * np.outer(np.sin(theta), side)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    count = max(count, int(np.ceil(length[-1] / DESIGN["long_spacing_mm"])) + 1)
    samples = np.linspace(0, length[-1], count)
    stations = np.array([np.interp(samples, length, v) for v in path.T]).T
    points = (stations[:, None] + ring).reshape(-1, 3)
    ids = np.arange(len(points)).reshape(count, sides)
    nxt = np.roll(ids, -1, axis=1)
    strip = np.stack([ids[:-1], nxt[:-1], nxt[1:], ids[1:]], axis=2).reshape(-1, 4)
    caps = np.array([[row[0], a, b] for row in [ids[0, ::-1], ids[-1]] for a, b in itertools.pairwise(row[1:])])
    return points, np.vstack((caps, strip[:, [0, 1, 2]], strip[:, [0, 2, 3]]))


def profiles(rows: Groups) -> dict[str, tuple[Array, Array]]:
    def place(entry: list[Any]) -> Array:
        return np.asarray(rows[entry[0]] + entry[1:])

    bones = {name: solid(np.array(list(map(place, path))), w, d) for name, (*path, w, d) in DESIGN["axial"].items()}
    paired = {
        name: solid(np.array(list(map(place, path))), w, d) for name, (*path, w, d) in DESIGN["bilateral"].items()
    }
    for name, (offset, fraction, radius) in DESIGN["metatarsals"].items():
        root, tip = rows["foot.0"] + offset, rows[f"{name}.0"]
        paired[f"metatarsal.{name}"] = solid(np.array([root, root + fraction * (tip - root)]), radius, radius)
    for groups, stations, radii in DESIGN["phalanges"]:
        for name in groups:
            joints = [rows[f"{name}.{station}"] for station in stations]
            for i, ((a, b), radius) in enumerate(zip(itertools.pairwise(joints), radii, strict=True)):
                margin = DESIGN["joint_inset"] * (b - a)
                paired[f"{name}.{i}"] = solid(np.array([a + margin, b - margin]), radius, radius)
    for name, (xyz, faces) in paired.items():
        bones[name + ".L"] = xyz, faces
        bones[name + ".R"] = xyz * [-1, 1, 1], faces[:, ::-1]
    return bones
