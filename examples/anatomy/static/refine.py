"""Assign local TetGen volume targets on the initial constrained fill."""

import json
from pathlib import Path

import numpy as np
from meshpy import tet
from scipy.spatial import cKDTree

import kata
from examples.anatomy.bundles import field
from examples.anatomy.specimen import DATA, MM, Array, Groups

from .growth import MATERIAL, guides

SIZE = json.loads(Path(__file__).with_name("refinement.json").read_text())


def borders(points: Array, rows: Groups) -> Array:
    # A muscle can end at its own envelope or against a neighbouring belly.
    band = float(SIZE["border_band_radii"])
    tree = cKDTree(points)
    first = np.full(len(points), np.inf)
    second = first.copy()
    for path, radius in guides(rows).values():
        span = (1 + band) * radius
        mid = (path.max(0) + path.min(0)) / 2
        ids = tree.query_ball_point(mid, np.linalg.norm(path - mid, axis=1).max() + span)
        local = np.asarray(ids, dtype=int)[(np.abs(points[ids] - mid) <= np.ptp(path, axis=0) / 2 + span).all(1)]
        distance, _ = field(points[local], path)
        score = distance / radius
        second[local] = np.minimum(second[local], np.maximum(first[local], score))
        first[local] = np.minimum(first[local], score)
    return (first <= 1 + band) & ((first >= 1 - band) | (second <= first + band))


def targets(mesh: tet.MeshInfo, part: kata.Part, rows: Groups) -> Array:
    xyz = np.asarray(mesh.points)
    points = xyz[np.asarray(mesh.elements)].mean(1)
    closest = kata.closest_points(part.positions * MM, part.indices, points)
    modules = kata.default_standard()["body_surface"]["modules"]
    region = part.attributes["body.module"][closest["face"] // 2, 0]
    spacing = np.empty(len(points))
    skin = np.zeros(len(points), dtype=bool)
    for name, edge in SIZE["edge_mm"].items():
        select = region == modules[name]["id"]
        spacing[select] = edge
        skin[select] = closest["distance"][select] <= MATERIAL["depth_mm"][name]
    bones = np.asarray(mesh.faces)[np.asarray(mesh.face_markers) > 1]
    bone = kata.closest_points(xyz, bones, points)["distance"] <= spacing
    spacing[skin | bone | borders(points, rows)] *= SIZE["feature_scale"]
    return spacing


def refine(mesh: tet.MeshInfo, part: kata.Part, rows: Groups, level: int) -> tet.MeshInfo:
    # Preserve the outer cuff and every rigid marker while inserting interior Steiner nodes.
    spacing = targets(mesh, part, rows) * SIZE["level_scale"] ** (level - 1)
    volume = spacing**3 / (6 * np.sqrt(2))
    mesh.set_element_constraints(dict(enumerate(volume)))
    return tet.build(mesh, options=tet.Options(DATA["meshing"].replace("p", "r")), volume_constraints=True)
