"""Build a small, capped material domain from the original Kata section cage."""

import json
from itertools import combinations
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from meshpy import tet
from scipy.spatial import ConvexHull

import kata
from kata import Part, body

DATA = json.loads(Path(__file__).with_name("shoulder.json").read_text())
MM = 1000


type Array = np.ndarray
type Groups = dict[str, Array]
type Config = dict[str, Any]


class Domain(NamedTuple):
    skin: Part
    nodes: Array
    cells: Array
    pins: Groups
    bones: Groups
    axis: Array
    head: Array
    origin: Array


def surface(cut: int) -> tuple[Array, Array, list[str], Array, Array, Array]:
    construction = body.build(body.Form())
    head = construction.joints["upper_arm.L"]
    origin = head * [0, 1, 1]
    axis = construction.joints["forearm.L"] - head
    axis /= np.linalg.norm(axis)
    names = construction.names
    selected = {
        i: name
        for i, name in enumerate(names)
        if (name.startswith("torso.") and int(name.split(".")[1]) >= cut)
        or (name.startswith("arm.") and int(name.split(".")[1]) <= DATA["elbow_cut"])
    }
    lookup = {key: i for i, key in enumerate(selected)}
    quads = np.array([[lookup[i] for i in f] for f in construction.faces if selected.keys() >= set(f)])
    xyz = np.array(construction.xyz)[list(selected)] - origin
    return xyz, quads, list(selected.values()), head - origin, axis, origin


def skin_part(points: Array, quads: Array) -> Part:
    return Part(points / MM, quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), polygon_sizes=np.full(len(quads), 4))


def caps(points: Array, names: list[str], cut: int) -> tuple[list[Array], list[list[int]], Groups]:
    def ring(prefix: str) -> list[int]:
        return [i for i, name in enumerate(names) if name.startswith(prefix + ".")]

    waist = ring(f"torso.{cut}")
    neck = ring(next(n for n in reversed(names) if n.startswith("torso.")).rsplit(".", 1)[0])
    elbow = ring(f"arm.{DATA['elbow_cut']}")
    mid = np.where(points[:, 0] == 0)[0].tolist()
    faces: list[list[int]] = []
    centers: list[Array] = []
    for loop in [waist, neck, elbow]:
        center = len(points) + len(centers)
        centers.append(points[loop].mean(0))
        faces.extend([center, i, j] for i, j in zip(loop, loop[1:] + loop[:1], strict=True))
    # The medial section is mildly concave near the neck.
    for row in range(0, len(mid) - 2, 2):
        a, b, c, d = mid[row : row + 4]
        faces.extend([[a, b, c], [c, b, d]])
    return (
        centers,
        faces,
        {
            "section": np.unique(mid + waist + neck + [len(points), len(points) + 1]),
            "elbow": np.array([*elbow, len(points) + 2]),
        },
    )


def rings(name: str, profile: list[list[float]], head: Array, axis: Array) -> Array:
    theta = np.arange(DATA["solid_sides"]) * 2 * np.pi / DATA["solid_sides"]
    up = np.cross([0, 0, 1], axis)
    if name == "upper_arm.L":
        return np.vstack(
            [
                head + axis * d + r * (np.outer(np.cos(theta), up) + np.outer(np.sin(theta), [0, 0, 1]))
                for d, r in profile
            ]
        )
    basis = [0, 1, 0] if name == "clavicle.L" else [1, 0, 0]
    return np.vstack(
        [
            [x, y, z] + r * np.outer(np.cos(theta), basis) + s * np.outer(np.sin(theta), [0, 0, 1])
            for x, y, z, r, s in profile
        ]
    )


def mesh_domain(cut: int) -> Domain:
    points, quads, names, head, axis, origin = surface(cut)
    skin = skin_part(points, quads)
    centers, faces, pins = caps(points, names, cut)
    faces.extend(skin.indices.tolist())
    nodes = np.vstack((points, centers))
    holes = []
    solids = {}
    for name, profile in DATA["solids_mm"].items():
        cloud = rings(name, profile, head, axis)
        hull = ConvexHull(cloud)
        ids = np.unique(hull.simplices)
        triangles = np.searchsorted(ids, hull.simplices) + len(nodes)
        pins[name] = np.arange(len(nodes), len(nodes) + len(ids))
        faces.extend(triangles.tolist())
        a, b, c = cloud[hull.simplices].transpose(1, 0, 2)
        reverse = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
        triangles[reverse] = triangles[reverse, ::-1]
        solids[name] = triangles
        nodes = np.vstack((nodes, cloud[ids]))
        holes.append(cloud[ids].mean(0))
    xyz, cells = fill(nodes, faces, holes, pins)
    return Domain(skin, xyz, cells, pins, solids, axis, head, origin)


def fill(nodes: Array, faces: list[list[int]], holes: list[Array], pins: Groups) -> tuple[Array, Array]:
    info = tet.MeshInfo()
    info.set_facets(faces)
    info.set_holes(holes)
    info.set_points(nodes)
    initial = tet.build(info, options=tet.Options(DATA["meshing"]))
    initial_points = np.array(initial.points)
    boundary = np.array(initial.faces)
    grid = (
        np.mgrid[tuple(slice(lo, hi, DATA["grid_mm"]) for lo, hi in zip(nodes.min(0), nodes.max(0), strict=True))]
        .reshape(3, -1)
        .T
    )
    dist = kata.closest_points(initial_points, boundary[:, ::-1], grid)["signed_distance"]
    nodes = np.vstack((nodes, grid[dist < -DATA["clearance_mm"]]))
    labels = np.full(len(nodes), -1)
    for index, group in enumerate([["section", "rib_wall"], ["scapula.L"], ["clavicle.L"], ["upper_arm.L", "elbow"]]):
        for name in group:
            labels[pins[name]] = index
    while True:
        info.set_points(nodes)
        domain = tet.build(info, options=tet.Options(DATA["meshing"]), max_volume=DATA["max_cell_mm3"])
        # Leave free tissue between prescribed surfaces with different rigid motions.
        cells = np.array(domain.elements)
        edges = np.unique(np.sort(cells[:, list(combinations(range(4), 2))].reshape(-1, 2)), axis=0)
        edges = edges[edges[:, 1] < len(labels)]
        lhs, rhs = labels[edges].T
        pairs = edges[(lhs >= 0) & (rhs >= 0) & (lhs != rhs)]
        if not len(pairs):
            break
        nodes = np.vstack((nodes, nodes[pairs].mean(1)))
    xyz = np.array(domain.points)
    np.testing.assert_array_equal(xyz[: len(nodes)], nodes)
    return xyz, cells
