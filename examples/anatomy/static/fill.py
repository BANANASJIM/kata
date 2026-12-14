"""Fill the capped skin around the rigid cavities."""

import numpy as np
from meshpy import tet

import kata
from examples.anatomy.specimen import DATA, MM, Array, Groups, boundary

from .bones import DESIGN, profiles
from .refine import refine


def domain(part: kata.Part, rows: Groups, volume: float, refinement: int) -> tuple[Array, Array, Groups, Groups]:
    points = part.positions.astype(float) * MM
    (rim,) = kata.boundary_loops(part.positions, part.indices)
    nodes = np.vstack((points, points[rim].mean(0)))
    caps = np.column_stack((rim, np.roll(rim, 1), np.full_like(rim, len(points))))
    outer = np.vstack((part.indices, caps))
    pins = {"neck": np.r_[rim, len(points)]}
    solids = {}
    holes = []
    for name, (xyz, tri) in profiles(rows).items():
        rings = xyz.reshape(-1, DESIGN["sides"], 3)
        holes.append(rings[len(rings) // 2].mean(0))
        solids[name] = tri + len(nodes)
        nodes = np.vstack((nodes, xyz))
    faces = np.vstack([outer, *solids.values()])
    markers = np.repeat(np.arange(1, len(solids) + 2), [len(outer), *map(len, solids.values())])
    hits = kata.intersecting_faces(nodes, faces)["crossing"]
    if len(hits):
        labels = np.array(["skin", *solids])[markers - 1]
        msg = f"Intersecting boundaries: {np.unique(labels[hits], axis=0)}"
        raise ValueError(msg)
    info = tet.MeshInfo()
    info.set_facets(faces.tolist(), markers.tolist())
    info.set_holes(holes)
    info.set_points(nodes)
    mesh = tet.build(info, options=tet.Options(DATA["meshing"]), max_volume=volume)
    if refinement:
        mesh = refine(mesh, part, rows, refinement)
    cells = np.asarray(mesh.elements)
    xyz = np.asarray(mesh.points)
    np.testing.assert_array_equal(xyz[: len(nodes)], nodes)
    sides = np.asarray(mesh.faces)
    owner = np.asarray(mesh.face_markers)
    np.testing.assert_array_equal(boundary(cells), np.unique(np.sort(sides), axis=0))
    for index, name in enumerate(solids, start=2):
        solids[name] = sides[owner == index]
        pins[name] = np.unique(solids[name])
        if not len(pins[name]):
            msg = f"Lost cavity {name}"
            raise ValueError(msg)
    return xyz, cells, pins, solids
