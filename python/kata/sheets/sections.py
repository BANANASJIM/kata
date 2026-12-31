"""Paired radial sections. Keep a plane only when both rings stay on the intended branch."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from kata.kernels import native
from kata.kernels.camera import finite_vector
from kata.kernels.geometry import ring_directions
from kata.sheets.pictures import SETTINGS

if TYPE_CHECKING:
    from numpy.typing import NDArray

_RULES = SETTINGS["overlay"]


class Planes(NamedTuple):
    origins: NDArray[np.float64]
    rays: NDArray[np.float64]
    branches: dict[str, str | None]

    @classmethod
    def read(cls, segments: Mapping[str, Any]) -> Planes:
        ends = []
        branches = {}
        for name, spec in segments.items():
            branch, pair = None, spec
            if isinstance(spec, Mapping):
                if set(spec) != {"along", "region"} or not isinstance(spec["region"], str):
                    message = f"segments[{name!r}] needs along and region"
                    raise ValueError(message)
                branch, pair = spec["region"], spec["along"]
            if np.shape(pair) != (2, 3):
                message = f"segments[{name!r}] needs two XYZ points"
                raise ValueError(message)
            a, b = (finite_vector(f"segments[{name!r}]", point, 3) for point in pair)
            if np.array_equal(a, b):
                message = f"segments[{name!r}] needs distinct endpoints"
                raise ValueError(message)
            ends.append([a, b])
            branches[name] = branch
        start, end = np.asarray(ends).transpose(1, 0, 2)
        along = end - start
        normals = along / np.linalg.norm(along, axis=1, keepdims=True)
        # Keep a ray in the horizontal or frontal plane, whichever is better conditioned.
        up = np.eye(3)[1 + np.abs(normals[:, 1:]).argmin(axis=1)]
        tangent = np.cross(normals, up)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        directions = ring_directions(normals, tangent, np.cross(normals, tangent), 90, _RULES["rays"])
        centers = np.linspace(start, end, _RULES["sections"], axis=1)
        origins, rays = np.broadcast_arrays(centers[:, :, None], directions[:, None])
        return cls(origins, rays, branches)

    def cut(self, positions: NDArray[np.float32], triangles: NDArray[np.uint32]) -> Cuts:
        hits = native.ray_hits(positions, triangles, self.origins.reshape(-1, 3), self.rays.reshape(-1, 3))
        lengths = np.full(self.rays.shape[:-1], np.inf)
        lengths.flat[hits["ray"]] = hits["distance"]
        rows = np.zeros(lengths.shape, np.intp)
        rows.flat[hits["ray"]] = hits["triangle_row"]
        offsets = self.rays * np.where(np.isfinite(lengths), lengths, 0)[..., None]
        following = np.roll(offsets, 1, axis=-2)
        weights = np.linalg.norm(np.cross(offsets, following), axis=-1, keepdims=True)
        area = weights.sum(axis=-2)
        status = np.full(area.shape[:-1], "", dtype=object)
        status[area[..., 0] == 0] = "zero area"
        status[lengths.max(axis=-1) >= _RULES["max_radius_ratio"] * np.median(lengths, axis=-1)] = "long ray"
        status[~np.isfinite(lengths).all(axis=-1)] = "open"
        centers = self.origins[:, :, 0] + ((offsets + following) * weights).sum(axis=-2) / (
            3 * np.where(area > 0, area, 1)
        )
        return Cuts(centers, status, lengths, rows, (self.origins + offsets).astype(np.float32), np.isfinite(lengths))


class Cuts(NamedTuple):
    centers: NDArray[np.float64]
    status: NDArray[np.object_]
    lengths: NDArray[np.float64]
    triangles: NDArray[np.intp]
    points: NDArray[np.float32]
    on_branch: NDArray[np.bool_]

    def restrict(self, i: int, inside: NDArray[np.bool_]) -> None:
        self.on_branch[i] &= inside
        outside = self.on_branch[i].mean(axis=1) < _RULES["min_branch_fraction"]
        self.status[i, outside & (self.status[i] == "")] = "off branch"

    def details(self, i: int, j: int, face_ids: NDArray[np.uint64]) -> dict[str, Any]:
        lengths = self.lengths[i, j]
        return {
            "reason": self.status[i, j] or None,
            "lengths_m": [float(d) if np.isfinite(d) else None for d in lengths],
            "face_ids": [int(f) if np.isfinite(d) else None for f, d in zip(face_ids, lengths, strict=True)],
        }


def angle(first: Cuts, second: Cuts, i: int, valid: NDArray[np.bool_]) -> float | None:
    """Fit a line against station index, keeping the original spacing across discarded sections."""
    if valid.mean() < _RULES["min_section_fraction"]:
        return None
    t = np.flatnonzero(valid)
    u, v = ((t - t.mean()) @ cuts.centers[i, valid] for cuts in (first, second))
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)))
