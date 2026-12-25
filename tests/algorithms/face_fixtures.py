"""A synthetic face mask for tests that need eye and mouth openings."""

import numpy as np

from kata.core.value import Geometry

COLUMNS, ROWS = 48, 44
RADII = np.array([0.075, 0.07, 0.08])
NOSE = 0.012
CHIN_DROP, CHIN_REACH = 0.03, 0.018
# First and last column, then first and last row, of the cells each opening removes.
OPENINGS = {"eye.R": (11, 19, 22, 26), "eye.L": (29, 37, 22, 26), "mouth": (20, 28, 14, 16)}
# Landmark names of the two corners, from the first column to the last.
CORNERS = {"eye.R": ("outer", "inner"), "eye.L": ("inner", "outer"), "mouth": ("R", "L")}


def face_mask() -> Geometry:
    """An all-quad mask, mirrored about x = 0, with open eyes and mouth, a nose, a chin and named landmarks."""
    grid = np.stack(np.meshgrid(np.arange(COLUMNS + 1.0), np.arange(ROWS + 1.0)), axis=-1)
    cells = {(i, j) for j in range(ROWS) for i in range(COLUMNS)}
    lids = {}
    for name, (first, last, low, high) in OPENINGS.items():
        cells -= {(i, j) for j in range(low, high) for i in range(first, last)}
        center, half = np.array([first + last, low + high]) / 2, np.array([last - first, high - low]) / 2
        edge = [
            (i, j)
            for j in range(low, high + 1)
            for i in range(first, last + 1)
            if i in {first, last} or j in {low, high}
        ]
        for i, j in edge:
            out = (grid[j, i] - center) / half
            grid[j, i] = center + half * out / np.linalg.norm(out)
        for lid, side in (("upper", 1), ("lower", -1)):
            along = [(i, j) for i, j in edge if side * (j - center[1]) >= 0]
            lids[name, lid] = sorted(along, key=lambda at: float(grid[at[1], at[0], 0]))

    u, v = np.moveaxis(2 * grid / [COLUMNS, ROWS] - 1, -1, 0)
    lon, lat = np.radians(85) * u, np.radians(85) * v
    nose = np.exp(-((u / 0.08) ** 2) - ((v + 0.15) / 0.1) ** 2)
    chin = np.exp(-((u / 0.5) ** 2) - ((v + 0.55) / 0.12) ** 2)
    ball = np.stack([np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)], axis=-1) * RADII
    positions = ball + np.stack([0 * u, -CHIN_DROP * chin, NOSE * nose + CHIN_REACH * chin], axis=-1)

    def row(at: tuple[int, int]) -> int:
        return at[1] * (COLUMNS + 1) + at[0]

    order = sorted(cells)
    quads = [[row(at) for at in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))] for i, j in order]
    points, corners = np.unique(quads, return_inverse=True)
    # Sparse face IDs tell an anchor that names a face from one that counts rows.
    face_ids = 3 * np.arange(len(quads), dtype=np.uint64) + 7
    landmarks = {}

    def mark(name: str, at: tuple[int, int]) -> None:
        face, corner = next((face, quad.index(row(at))) for face, quad in enumerate(quads) if row(at) in quad)
        triangle = int(corner == 3)
        weights = np.eye(3)[corner - triangle].tolist()
        landmarks[name] = {"face": int(face_ids[face]), "triangle": triangle, "barycentric": weights}

    for (name, lid), stations in lids.items():
        for corner, at in zip(CORNERS[name], (stations[0], stations[-1]), strict=True):
            mark(f"{name}.{corner}", at)
        for k, at in enumerate(stations if CORNERS[name][0] != "outer" else reversed(stations)):
            mark(f"{name}.{lid}.{k:02}", at)
    mark("nose.tip", (COLUMNS // 2, 19))
    snout = np.array([abs(i + 0.5 - COLUMNS / 2) < 3 and 16 <= j < 22 for i, j in order])
    return Geometry.polygons(
        positions.reshape(-1, 3)[points].astype(np.float32),
        corners.reshape(-1),
        4,
        point_ids=points.astype(np.uint64),
        face_ids=face_ids,
    ).replace(face={"region/nose": snout, "region/skin": ~snout}, whole={"landmarks": landmarks})
