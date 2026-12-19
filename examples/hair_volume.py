"""Fit and measure editable sheets in iris-to-chin units. All quantiles are caller data."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from kata import legacy as kata

type Data = dict[str, Any]

# Absolute azimuth interval and elevation in the polar sampling protocol, in degrees.
SECTORS = {"topR": (0, 180, 87), "frontR": (0, 36, 30), "sideR": (65, 105, 0), "rearR": (135, 180, 0)}
WIDTH_DEPTH = 4.0


@dataclass
class Frame:
    origin: np.ndarray
    unit: float
    bind: np.ndarray
    head: str | None = None

    @classmethod
    def on(cls, c: kata.Character) -> "Frame":
        if not c.parts():
            return cls(np.zeros(3), 1.0, np.eye(4))
        rig = c.skeleton
        if rig is None:
            msg = "Use a mapped head joint or supply a Frame in world space"
            raise ValueError(msg)
        head = c.mapping["bones"]["head"]
        bind = rig.inverse_binds[rig.names.index(head)]

        def points(name: str) -> np.ndarray:
            return np.asarray(c.part(name).positions @ bind[:3, :3].T + bind[:3, 3])

        eyes = points("eye.pair.iris")
        y = (eyes[:, 1].min() + eyes[:, 1].max()) / 2
        face = points("head.face")
        e = float(y - face[:, 1].min())
        x = (eyes[:, 0].min() + eyes[:, 0].max()) / 2
        return cls(np.array([x, y, eyes[:, 2].max() - e]), e, bind, head)


def measure(c: kata.Character, path: str, frame: Frame) -> dict[str, float]:
    """Match the polar sampling of the reference population. Misses contribute no radius."""
    b = frame.bind
    inv = np.linalg.inv(b)
    origin = inv[:3, :3] @ frame.origin + inv[:3, 3]

    def cut(y: float, normal: np.ndarray, rays: np.ndarray) -> Data:
        return kata.surface_section(
            c,
            path,
            {
                "origin": (origin + inv[:3, 1] * y * frame.unit).tolist(),
                "normal": (b[:3, :3].T @ normal).tolist(),
                "rays": (rays @ inv[:3, :3].T).tolist(),
            },
        )

    hits: dict[str, list[float]] = {}
    for angle in range(-177, 0, 6):
        a = np.radians(angle)
        queries = [
            (key, azimuth, elevation)
            for azimuth in (angle, angle + 180)
            for key, (start, stop, elevation) in SECTORS.items()
            if start <= abs(azimuth) < stop
        ]
        az, el = np.radians([(t, h) for _, t, h in queries]).T
        rays = np.column_stack((np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)))
        samples = cut(0, np.array([np.cos(a), 0, -np.sin(a)]), rays)
        for (key, _, _), distances in zip(queries, samples["radii"], strict=True):
            if distances and distances[-1] > 0.3 * frame.unit:
                hits.setdefault(key, []).append(distances[-1] / frame.unit)
    values = {k: float(np.median(v)) for k, v in hits.items()}
    points = c.part(path).positions
    values["lowest"] = float(-((points - origin) @ b[1, :3]).min() / frame.unit)
    spans = cut(-WIDTH_DEPTH, np.array([0, 1, 0]), np.empty((0, 3)))["segments"]
    if spans:
        xs = np.array([s["points"] for s in spans]) @ b[0, :3]
        values[f"width-{WIDTH_DEPTH}"] = float(np.ptp(xs) / frame.unit)
    return values


def hints(values: dict[str, float], stats: Data) -> Data:
    out = {}
    for key, value in values.items():
        if key in stats:
            low, _, median, _, high = stats[key]["q"]
            out[key] = {
                "measured": value,
                "median": median,
                "interval": [low, high],
                "outside": value < low or value > high,
            }
    return out


def fit(c: kata.Character, path: str, frame: Frame, targets: dict[str, float]) -> kata.Edit:
    """One proportional correction. Preserve the panel IDs for further edits."""
    actual = measure(c, path, frame)
    factors = {k: targets[k] / v for k, v in actual.items() if k in targets and v}

    def warp(point: list[float]) -> list[float]:
        x, y, z = (point - frame.origin) / frame.unit
        fall = np.clip(-y / WIDTH_DEPTH, 0.0, 1.0)
        x *= (1 - fall) * factors.get("sideR", 1.0) + fall * factors.get(f"width-{WIDTH_DEPTH}", 1.0)
        z *= 1 + (1 - fall) * (factors.get("frontR" if z > 0 else "rearR", 1.0) - 1)
        y *= factors.get("topR" if y >= 0 else "lowest", 1.0)
        return list(frame.origin + np.array([x, y, z]) * frame.unit)

    steps = c.part(path).recipe
    source = steps[-1] if steps else None
    if not source or source["op"] != "hair_layout":
        msg = "Fit an editable hair_layout before baking"
        raise ValueError(msg)
    style = source["params"]["style"]
    locks = style["locks"]
    center = np.array(style["scalp"]["center"])
    radii = np.array(style["scalp"]["radii"])
    for lock in locks.values():
        for name in ("left", "right"):
            rail = lock[name]
            # An accent can be rooted halfway down a mass. Move its root with the fall.
            offset = warp((center + radii * rail[0]).tolist()) - center
            rail[0] = np.divide(offset, radii, out=np.asarray(rail[0], dtype=float), where=radii != 0).tolist()
            rail[1:] = list(map(warp, rail[1:]))
        lock["tip"] = warp(lock["tip"])
    return kata.hair_edit(c, path, {"relayout": {"locks": locks}})
