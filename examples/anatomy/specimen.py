"""Build a small, capped material domain from a quad cage of the left torso and upper arm."""

import json
from itertools import combinations
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from meshpy import tet
from scipy.spatial import ConvexHull

import kata
from kata import Part

DATA = json.loads(Path(__file__).with_name("shoulder.json").read_text())
CAGE = json.loads(Path(__file__).with_name("cage.json").read_text())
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
    head = np.array(CAGE["head"])
    origin = head * [0, 1, 1]
    axis = np.array(CAGE["elbow"]) - head
    axis /= np.linalg.norm(axis)
    points = [(f"{row}.{i}", p) for row, ring in CAGE["rows_mm"].items() for i, p in enumerate(ring)]
    selected = {
        i: name for i, (name, _) in enumerate(points) if name.startswith("arm.") or int(name.split(".")[1]) >= cut
    }
    lookup = {key: i for i, key in enumerate(selected)}
    quads = np.array([[lookup[i] for i in f] for f in CAGE["quads"] if selected.keys() >= set(f)])
    xyz = np.array([points[i][1] for i in selected]) - origin
    return xyz, quads, list(selected.values()), head - origin, axis, origin


def skin_part(points: Array, quads: Array) -> Part:
    return Part(points / MM, quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), polygon_sizes=np.full(len(quads), 4))


def caps(points: Array, names: list[str], cut: int) -> tuple[list[Array], list[list[int]], Groups]:
    def ring(prefix: str) -> list[int]:
        return [i for i, name in enumerate(names) if name.startswith(prefix + ".")]

    waist = ring(f"torso.{cut}")
    neck = ring(next(n for n in reversed(names) if n.startswith("torso.")).rsplit(".", 1)[0])
    elbow = ring(next(n for n in reversed(names) if n.startswith("arm.")).rsplit(".", 1)[0])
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


def solid(
    name: str, profile: list[list[float]], head: Array, axis: Array, atlas: Config
) -> tuple[Array, Array, Array, Array]:
    if name in atlas:
        mesh = atlas[name]
        triangles = np.asarray(mesh["faces"])
        return np.asarray(mesh["points_mm"]), triangles, triangles, np.asarray(mesh["inside_mm"])
    cloud = rings(name, profile, head, axis)
    hull = ConvexHull(cloud)
    ids = np.unique(hull.simplices)
    triangles = np.searchsorted(ids, hull.simplices)
    a, b, c = cloud[hull.simplices].transpose(1, 0, 2)
    reverse = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    oriented = triangles.copy()
    oriented[reverse] = oriented[reverse, ::-1]
    return cloud[ids], triangles, oriented, cloud[ids].mean(0)


def mesh_domain(cut: int, atlas: Config | None = None) -> Domain:
    points, quads, names, head, axis, origin = surface(cut)
    skin = skin_part(points, quads)
    centers, faces, pins = caps(points, names, cut)
    faces.extend(skin.indices.tolist())
    nodes = np.vstack((points, centers))
    holes = []
    solids = {}
    for name, profile in DATA["solids_mm"].items():
        cloud, triangles, oriented, seed = solid(name, profile, head, axis, atlas or {})
        pins[name] = np.arange(len(nodes), len(nodes) + len(cloud))
        faces.extend((triangles + len(nodes)).tolist())
        solids[name] = oriented + len(nodes)
        nodes = np.vstack((nodes, cloud))
        holes.append(seed)
    if len(kata.intersecting_faces(nodes, np.array(faces))["crossing"]):
        msg = "Intersecting skin or solids"
        raise ValueError(msg)
    xyz, cells = fill(nodes, faces, holes, pins)
    # With no facet subdivision, loss of a cap or a cavity changes this set.
    np.testing.assert_array_equal(boundary(cells), np.unique(np.sort(faces), axis=0))
    return Domain(skin, xyz, cells, pins, solids, axis, head, origin)


def boundary(cells: Array) -> Array:
    faces = cells[:, list(combinations(range(4), 3))].reshape(-1, 3)
    keys, counts = np.unique(np.sort(faces), return_counts=True, axis=0)
    return np.asarray(keys[counts == 1])


def fill(nodes: Array, faces: list[list[int]], holes: list[Array], pins: Groups) -> tuple[Array, Array]:
    info = tet.MeshInfo()
    info.set_facets(faces)
    info.set_holes(holes)
    info.set_points(nodes)
    initial = tet.build(info, options=tet.Options(DATA["meshing"]))
    initial_points = np.array(initial.points)
    boundary = np.array(initial.faces)
    if not boundary.size:
        msg = "TetGen returned an empty boundary. Check the caps and interior seeds."
        raise ValueError(msg)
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
