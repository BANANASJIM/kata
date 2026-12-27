"""Compare reported folds with signed areas on flat meshes and with known rigid motions."""

from itertools import permutations, product
from typing import Any

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import deform, surface
from kata.core import packing
from tests.algorithms.test_surface_cage import _cage, _patch

TRANSPORTS = ("surface", "vertex", "none")


def _hinge(height: float, scale: float, tilt: float = 0.0) -> Geometry:
    z = height * np.tan(np.deg2rad(tilt))
    points = np.array([[-0.05, 0, 0], [0.05, 0, 0], [0, 0.04, 0], [0, -height, z]]) * scale
    return Geometry.polygons(points, [[0, 1, 2], [1, 0, 3]])


def _refine(g: Geometry) -> Geometry:
    faces = packing.triangles(g)
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2)
    unique, rows = np.unique(np.sort(edges.reshape(-1, 2), axis=1), axis=0, return_inverse=True)
    xyz = g.point["position"]
    a, b, c = faces.T
    ab, bc, ca = rows.reshape(-1, 3).T + len(xyz)
    children = np.stack(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)), axis=2)
    return Geometry.polygons(np.vstack((xyz, xyz[unique].mean(axis=1))), children.transpose(1, 2, 0).reshape(-1, 3))


def _signed_area(g: Geometry) -> np.ndarray[Any, Any]:
    xyz = g.point["position"][packing.triangles(g)].astype(float)
    return np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, 2]


@pytest.mark.parametrize("height", [0.04, 0.041, 0.06, 0.08])
@pytest.mark.parametrize("transport", TRANSPORTS)
def test_complete_fold_reports_only_the_reversed_face(height: float, transport: str) -> None:
    for scale in (0.1, 1.0, 4.0):
        cage = _hinge(height, scale)
        target = cage.replace(point={"morph/up": np.tile([0, 0, 0.0005 * scale], (4, 1))})
        binding, _ = deform.cage_bind(target, cage, method="surface")
        for offset in (-0.01, 0.0, 0.01):
            xyz = cage.point["position"].copy()
            xyz[3] = np.array([offset, 0.02, 0.0]) * scale
            moved, report = deform.cage_deform(
                target, binding, cage.replace(point={"position": xyz}), transport=transport
            )
            np.testing.assert_allclose(_signed_area(moved), np.array([0.004, -0.002]) * scale**2, rtol=1e-6)
            assert report["folds"]["faces"] == {"rest": [1], "up": [1]}
            assert report["folds"]["inverted"] == 2
            assert report["warnings"]


@pytest.mark.parametrize("height", [0.04, 0.041, 0.08])
@pytest.mark.parametrize("transport", TRANSPORTS)
def test_all_refined_children_follow_the_fold(height: float, transport: str) -> None:
    cage = _hinge(height, 1.0)
    xyz = cage.point["position"].copy()
    xyz[3] = [0.01, 0.02, 0.0]
    target = cage
    for count in (1, 4, 16):
        binding, _ = deform.cage_bind(target, cage, method="surface")
        out, report = deform.cage_deform(target, binding, cage.replace(point={"position": xyz}), transport=transport)
        reversed_faces = np.flatnonzero(_signed_area(out) < 0).tolist()
        assert reversed_faces == list(range(count, 2 * count))
        assert report["folds"]["faces"] == {"rest": reversed_faces}
        assert report["folds"]["inverted"] == count
        target = _refine(target)


def _rotation(direction: np.ndarray[Any, Any], degrees: float) -> np.ndarray[Any, Any]:
    x, y, z = direction / np.linalg.norm(direction)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.deg2rad(degrees)
    return np.asarray(np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew))


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_proper_rotations_keep_winding(transport: str) -> None:
    cage, fine = _cage(), _patch()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    axes = ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -2, 3], [-0.26, -0.7, 0], [1, 1, -1])
    shift = np.array([0.2, -0.1, 0.07])
    for axis, degrees in product(axes, (0.0, 46.0, 89.0, 91.0, 135.0, 179.999, 180.0, 180.001, 240.0, 335.0)):
        rotation = _rotation(np.asarray(axis, dtype=float), degrees)
        posed = cage.replace(point={"position": cage.point["position"] @ rotation.T + shift})
        out, report = deform.cage_deform(fine, binding, posed, transport=transport)
        assert report["folds"]["faces"] == {}
        np.testing.assert_allclose(
            out.point["position"], fine.point["position"] @ rotation.T + shift, rtol=0, atol=1e-6
        )


def test_weighted_shear_and_collapse_match_signed_areas() -> None:
    cage, fine = _cage(), _patch()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    shifts = ([0.06, 0, 0], [0.08, 0.005, 0], [0.08, 0.04, 0], [-0.09, -0.07, 0], [0, 0.03, 0])
    weights = ([1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [1, 0.5, 0, 0, 0.3, 0])
    for shift, blend, mode in product(shifts, weights, TRANSPORTS):
        moved = cage.replace(point={"position": cage.point["position"] + shift})
        out, report = deform.cage_deform(fine, binding, moved, weights=blend, transport=mode)
        ratio = _signed_area(out) / _signed_area(fine)
        assert report["folds"]["inverted"] == 2 * np.count_nonzero(ratio < -1e-5)
        assert report["folds"]["collapsed"] == 2 * np.count_nonzero(np.abs(ratio) <= 1e-5)


@pytest.mark.parametrize("size", [3, 4, 6])
def test_grid_edit_matches_signed_areas(size: int) -> None:
    cage = surface.subd_cage([[[0.02 * x, 0.02 * y, 0.0] for x in range(size)] for y in range(size)])
    binding, _ = deform.cage_bind(cage, cage, method="surface")
    for dx, dy in [(1.2, 0.1), (2.2, 0.0), (-1.3, 0.0), (0.65, 0.65), (0.0, -1.25)]:
        xyz = cage.point["position"].copy()
        xyz[size + 1] += [0.02 * dx, 0.02 * dy, 0]
        out, report = deform.cage_deform(cage, binding, cage.replace(point={"position": xyz}))
        assert report["folds"]["faces"].get("rest", []) == np.flatnonzero(_signed_area(out) < 0).tolist()


@pytest.mark.parametrize("tilt", [-5.0, -3.0, -1.0, 1.0, 3.0, 5.0])
@pytest.mark.parametrize("transport", TRANSPORTS)
def test_tilted_flap_folding_flat_detects_every_child(tilt: float, transport: str) -> None:
    rot = _rotation(np.array([1.0, -2.0, 3.0]), 133.0)
    for scale, height in product((0.1, 1.0, 4.0), (0.041, 0.06, 0.08)):
        cage = _hinge(height, scale, tilt)
        xyz = cage.point["position"].copy()
        xyz[3] = np.array([0.01, 0.02, 0]) * scale
        turned = xyz @ rot.T + np.array([0.02, -0.1, 0.125]) * scale
        target = cage
        for count in (1, 4, 16):
            bind, _ = deform.cage_bind(target, cage, method="surface")
            for positions in (xyz, turned):
                _, report = deform.cage_deform(
                    target, bind, cage.replace(point={"position": positions}), transport=transport
                )
                assert report["folds"]["faces"] == {"rest": list(range(count, 2 * count))}
            target = _refine(target)


@pytest.mark.parametrize("degrees", [160.0, 170.0, 179.98, 179.99, 179.999])
def test_open_rigid_hinge_is_clear_in_every_pose(degrees: float) -> None:
    cage = _hinge(0.06, 1.0)
    binding, _ = deform.cage_bind(cage, cage, method="surface")
    xyz = cage.point["position"].copy()
    theta = np.deg2rad(degrees)
    xyz[3] = [0, -0.06 * np.cos(theta), -0.06 * np.sin(theta)]
    for dz, angle in product((0.0, 0.125, -0.1), (0.0, 53.0, 120.0, 180.0)):
        posed = xyz @ _rotation(np.array([1.0, 2.0, 3.0]), angle).T + np.array([0.0, 0.0, dz])
        _, report = deform.cage_deform(cage, binding, cage.replace(point={"position": posed}))
        assert report["folds"]["faces"] == {}
        assert not report["warnings"]


@pytest.mark.parametrize("stretch", [0.04, 0.045])
def test_flat_rigid_flap_on_a_single_neighbour_is_ambiguous(stretch: float) -> None:
    cage = _hinge(0.041, 1.0)
    binding, _ = deform.cage_bind(cage, cage, method="surface")
    xyz = cage.point["position"].copy()
    xyz[2, 1] = stretch
    xyz[3] = [0, 0.041, 0]
    for angle in (0.0, 160.0, 180.0):
        posed = xyz @ _rotation(np.array([1.0, 1.0, -1.0]), angle).T + np.array([0.1, 0.2, -0.125])
        _, report = deform.cage_deform(cage, binding, cage.replace(point={"position": posed}))
        assert report["folds"]["faces"] == {"rest": [0, 1]}
        assert report["folds"]["kinds"] == {"rest": ["ambiguous", "ambiguous"]}
        assert "ambiguous" in report["warnings"][0]


@pytest.mark.parametrize("case", ["disconnected", "stretch", "shear"])
def test_winding_partitions_are_local_and_order_independent(case: str) -> None:
    h = 0.041 if case == "stretch" else 0.06
    base = _hinge(h, 1.0, 1.0 if case == "disconnected" else 0.0)
    if case == "disconnected":
        faces = [[0, 1, 2], [1, 0, 3], [4, 5, 6], [5, 4, 7]]
        extra = base.point["position"] + np.array([0.2, 0, 0])
    else:
        faces = [[0, 1, 2], [1, 0, 3], [2, 1, 4], [0, 2, 5]]
        extra = np.array([[0.055, 0.04, 0], [-0.055, 0.04, 0]])
    rest = np.vstack([base.point["position"], extra])
    xyz = rest.copy()
    xyz[3] = [0, h, 0] if case == "stretch" else [0.006, 0.02, 0]
    if case == "disconnected":
        xyz[4:] = extra @ _rotation(np.array([1.0, 0, 0]), 180.0).T
    else:
        xyz[[2, 4, 5], 1] = 0.045 if case == "stretch" else 0.064
    xyz = xyz @ _rotation(np.array([0.3, -1.0, 0.2]), 175.0).T + np.array([0.4, -0.1, 0.2])
    for order in permutations(range(4)):
        cage = Geometry.polygons(rest, [faces[i] for i in order])
        binding, _ = deform.cage_bind(cage, cage, method="surface")
        _, report = deform.cage_deform(cage, binding, cage.replace(point={"position": xyz}))
        if case == "stretch":
            assert report["folds"]["faces"] == {"rest": [0, 1, 2, 3]}
            assert report["folds"]["kinds"] == {"rest": ["ambiguous"] * 4}
        else:
            assert report["folds"]["faces"] == {"rest": [order.index(1)]}


def test_small_moving_flap_can_have_more_triangles_than_its_support() -> None:
    for tilt in (1.0, 3.0, 5.0):
        cage = _hinge(0.06, 1.0, tilt)
        points = cage.point["position"]
        fine = Geometry.polygons(
            np.vstack([points, points[[0, 1, 3]].mean(axis=0)]), [[0, 1, 2], [1, 0, 4], [0, 3, 4], [3, 1, 4]]
        )
        binding, _ = deform.cage_bind(fine, cage, method="surface")
        moved = points.copy()
        moved[3] = [0.01, 0.02, 0]
        _, report = deform.cage_deform(fine, binding, cage.replace(point={"position": moved}))
        assert report["folds"]["faces"] == {"rest": [1, 2, 3]}


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_rigid_curved_patches_including_exact_half_turns(transport: str) -> None:
    rng = np.random.default_rng(51)
    for bend in (-0.9, -0.3, 0.3, 0.9):
        angles = np.linspace(-bend, bend, 6)
        cage = surface.subd_cage([[[0.1 * np.sin(a), y, 0.1 * np.cos(a)] for a in angles] for y in (-0.04, 0.0, 0.04)])
        binding, _ = deform.cage_bind(cage, cage, method="surface")
        for _ in range(12):
            direction = rng.normal(size=3)
            for angle in (180.0, rng.uniform(-180, 180)):
                rotation = _rotation(direction, angle)
                xyz = cage.point["position"] @ rotation.T + rng.uniform(-0.5, 0.5, 3)
                out, report = deform.cage_deform(
                    cage, binding, cage.replace(point={"position": xyz}), transport=transport
                )
                assert not report["folds"]["faces"]
                np.testing.assert_allclose(out.point["position"], xyz, rtol=0, atol=1e-6)


def test_refined_sheared_flap_stays_reversed_under_proper_rotations() -> None:
    cage = _hinge(0.06, 1.0)
    xyz = cage.point["position"].copy()
    xyz[2, 1] = 0.064
    xyz[3] = [0.006, 0.02, 0]
    target = cage
    rng = np.random.default_rng(43)
    for count in (1, 4, 16):
        binding, _ = deform.cage_bind(target, cage, method="surface")
        for _ in range(50):
            rotation = _rotation(rng.normal(size=3), rng.uniform(-180, 180))
            posed = xyz @ rotation.T + rng.uniform(-0.3, 0.3, size=3)
            _, report = deform.cage_deform(target, binding, cage.replace(point={"position": posed}))
            assert report["folds"]["faces"] == {"rest": list(range(count, 2 * count))}
        target = _refine(target)


@pytest.mark.parametrize("tilt", [1.0, 3.0, 5.0])
def test_three_triangle_flap_selection_is_tessellation_independent(tilt: float) -> None:
    z = 0.041 * np.tan(np.deg2rad(tilt))
    points = np.array(
        [[-0.05, 0, 0], [0.05, 0, 0], [0, 0.04, 0], [0, -0.041, z], [-0.055, -0.041, z], [0.055, -0.041, z]]
    )
    faces = [[0, 1, 2], [1, 0, 3], [3, 0, 4], [1, 3, 5]]
    moved = points.copy()
    moved[3:] = [[0.01, 0.02, 0], [-0.045, 0.02, 0], [0.065, 0.02, 0]]
    rng = np.random.default_rng(100 + int(tilt))
    poses = [moved] + [
        moved @ _rotation(rng.normal(size=3), rng.uniform(-180, 180)).T + rng.uniform(-0.5, 0.5, 3) for _ in range(12)
    ]
    for order in permutations(range(4)):
        cage = Geometry.polygons(points, [faces[i] for i in order])
        binding, _ = deform.cage_bind(cage, cage, method="surface")
        expected = sorted(order.index(k) for k in (1, 2, 3))
        for pose in poses:
            _, report = deform.cage_deform(cage, binding, cage.replace(point={"position": pose}))
            assert report["folds"]["faces"] == {"rest": expected}
            assert report["folds"]["kinds"] == {"rest": ["inverted"] * 3}
    base = Geometry.polygons(points, faces)
    target = base
    for count in (1, 4, 16):
        binding, _ = deform.cage_bind(target, base, method="surface")
        _, report = deform.cage_deform(target, binding, base.replace(point={"position": poses[-1]}))
        assert report["folds"]["faces"] == {"rest": list(range(count, 4 * count))}
        target = _refine(target)
    # Splitting the stationary support at its centroid (and splitting one child again) must not change the verdict.
    c0 = points[[0, 1, 2]].mean(axis=0)
    split1 = Geometry.polygons(
        np.vstack([points, c0]), [[0, 1, 6], [1, 2, 6], [2, 0, 6], [1, 0, 3], [3, 0, 4], [1, 3, 5]]
    )
    b1, _ = deform.cage_bind(split1, split1, method="surface")
    _, r1 = deform.cage_deform(split1, b1, split1.replace(point={"position": np.vstack([moved, c0])}))
    assert r1["folds"]["faces"] == {"rest": [3, 4, 5]}
    c1 = split1.point["position"][[0, 1, 6]].mean(axis=0)
    split2 = Geometry.polygons(
        np.vstack([split1.point["position"], c1]),
        [[0, 1, 7], [1, 6, 7], [6, 0, 7], [1, 2, 6], [2, 0, 6], [1, 0, 3], [3, 0, 4], [1, 3, 5]],
    )
    b2, _ = deform.cage_bind(split2, split2, method="surface")
    _, r2 = deform.cage_deform(split2, b2, split2.replace(point={"position": np.vstack([moved, c0, c1])}))
    assert r2["folds"]["faces"] == {"rest": [5, 6, 7]}


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_weighted_translation_reversing_whole_connected_patch_is_reported(transport: str) -> None:
    quad = Geometry.polygons([[0, 0, 0], [0.1, 0, 0], [0.1, 0.05, 0], [0, 0.05, 0]], [[0, 1, 2], [0, 2, 3]])
    binding, _ = deform.cage_bind(quad, quad, method="surface")
    for dy, expected_faces, expected_kinds in (
        (-0.02, {}, {}),
        (-0.05, {"rest": [0, 1]}, {"rest": ["collapsed", "collapsed"]}),
        (-0.08, {"rest": [0, 1]}, {"rest": ["inverted", "inverted"]}),
    ):
        moved = quad.replace(point={"position": quad.point["position"] + [0, dy, 0]})
        _, report = deform.cage_deform(quad, binding, moved, weights=[0, 0, 1, 1], transport=transport)
        assert report["folds"]["faces"] == expected_faces
        assert report["folds"]["kinds"] == expected_kinds
        assert bool(report["warnings"]) == bool(expected_faces)
    for nx, ny in ((2, 2), (3, 2), (4, 3)):
        grid = surface.subd_cage([[[0.02 * x, 0.02 * y, 0.0] for x in range(nx)] for y in range(ny)])
        pos = grid.point["position"]
        ymax = float(pos[:, 1].max())
        weights = (pos[:, 1] / ymax).tolist()
        tris = packing.triangles(grid)
        both = Geometry.polygons(
            np.vstack([pos, pos + np.array([1.0, 0.0, 0.0])]), np.vstack([tris, tris + len(pos)])
        ).replace(face={"region/move": [True] * len(tris) + [False] * len(tris)})
        b_full, _ = deform.cage_bind(grid, grid, method="surface")
        b_loc, _ = deform.cage_bind(both, grid, method="surface", region="move")
        for target, bound, blend in ((grid, b_full, weights), (both, b_loc, weights + [0.0] * len(pos))):
            for dy in (-0.5 * ymax, -1.6 * ymax):
                posed = grid.replace(point={"position": pos + np.array([0.0, dy, 0.0])})
                out, report = deform.cage_deform(target, bound, posed, weights=blend, transport=transport)
                reversed_faces = np.flatnonzero(_signed_area(out) < 0).tolist()
                assert report["folds"]["faces"] == ({"rest": reversed_faces} if reversed_faces else {})
                assert bool(report["warnings"]) == bool(reversed_faces)


def test_small_folded_and_tied_patches_survive_character_height_translation() -> None:
    rng = np.random.default_rng(77)
    for tilt, tip, axis, angle, expected_faces, expected_kinds in (
        (1.0, [0.001, 0.002, 0.0], [1, 1, 0], 91.0, {"rest": [1]}, {"rest": ["inverted"]}),
        (0.0, [0.0, 0.006, 0.0], [1, 0, 0], 31.0, {"rest": [0, 1]}, {"rest": ["ambiguous", "ambiguous"]}),
    ):
        cage = _hinge(0.06, 0.1, tilt)
        binding, _ = deform.cage_bind(cage, cage, method="surface")
        moved = cage.point["position"].copy()
        moved[3] = tip
        rot = _rotation(np.asarray(axis, dtype=float), angle)
        for y in (0.0, 1.6, 10.0):
            posed = moved @ rot.T + [0.0, y, 0.0]
            _, report = deform.cage_deform(cage, binding, cage.replace(point={"position": posed}))
            assert report["folds"]["faces"] == expected_faces
            assert report["folds"]["kinds"] == expected_kinds
    # Translated open hinges (179.98 deg at 100 mm and 10 mm) stay clear across refinements.
    for scale in (1.0, 0.1):
        cage = _hinge(0.06, scale, 0.0)
        moved = cage.point["position"].copy()
        theta = np.deg2rad(179.98)
        moved[3] = np.array([0.0, -0.06 * np.cos(theta), -0.06 * np.sin(theta)]) * scale
        target = cage
        for _ in range(3):
            binding, _ = deform.cage_bind(target, cage, method="surface")
            for _ in range(15):
                rot = _rotation(rng.normal(size=3), rng.uniform(-180, 180))
                posed = moved @ rot.T + [0.0, 1.6, 0.0]
                _, report = deform.cage_deform(target, binding, cage.replace(point={"position": posed}))
                assert report["folds"]["faces"] == {}
                assert not report["warnings"]
            target = _refine(target)


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_weighted_translation_inversions_on_tapered_box_and_bent_corner(transport: str) -> None:
    # Closed 4.3 deg tapered box (12 tris and refined 48 tris) pushed inside-out.
    pts = (
        np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0.075, 0.075, 1],
                [0.925, 0.075, 1],
                [0.925, 0.925, 1],
                [0.075, 0.925, 1],
            ],
            dtype=float,
        )
        * 0.1
    )
    tris = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ]
    box = Geometry.polygons(pts, tris)
    b_box, _ = deform.cage_bind(box, box, method="surface")
    pushed = box.replace(point={"position": pts + np.array([0.0, 0.0, -0.2])})
    _, r_box = deform.cage_deform(box, b_box, pushed, weights=[0, 0, 0, 0, 1, 1, 1, 1], transport=transport)
    assert r_box["folds"]["faces"] == {"rest": list(range(4, 12))}
    assert r_box["folds"]["kinds"] == {"rest": ["inverted"] * 8}
    assert r_box["warnings"]
    box48 = _refine(box)
    b_box48, _ = deform.cage_bind(box48, box, method="surface")
    w48 = (box48.point["position"][:, 2] / 0.1).tolist()
    _, r_box48 = deform.cage_deform(box48, b_box48, pushed, weights=w48, transport=transport)
    assert r_box48["folds"]["faces"] == {"rest": list(range(16, 48))}
    assert r_box48["warnings"]
    rng = np.random.default_rng(19)
    for _ in range(10):
        rot = _rotation(rng.normal(size=3), rng.uniform(-180, 180))
        posed = box.replace(point={"position": pts @ rot.T + rng.uniform(-0.5, 0.5, 3)})
        _, r_rigid = deform.cage_deform(box, b_box, posed, transport=transport)
        assert r_rigid["folds"]["faces"] == {}
        assert not r_rigid["warnings"]

    # Bent corner (89..150 deg): flat quad flips 180 deg while bent neighbor stays fixed.
    for deg in (89.0, 91.0, 95.0, 110.0, 130.0, 150.0):
        th = np.deg2rad(deg)
        p_c = np.array(
            [
                [0, 0, 0],
                [0.1, 0, 0],
                [0.1, 0.05, 0],
                [0, 0.05, 0],
                [0, -0.05 * np.cos(th), 0.05 * np.sin(th)],
                [0.1, -0.05 * np.cos(th), 0.05 * np.sin(th)],
            ]
        )
        corner = Geometry.polygons(p_c, [[0, 1, 2], [0, 2, 3], [1, 0, 4], [1, 4, 5]])
        b_c, _ = deform.cage_bind(corner, corner, method="surface")
        _, r_c = deform.cage_deform(
            corner,
            b_c,
            corner.replace(point={"position": p_c + np.array([0.0, -0.08, 0.0])}),
            weights=[0, 0, 1, 1, 0, 0],
            transport=transport,
        )
        assert r_c["folds"]["faces"] == {"rest": [0, 1]}
        assert r_c["folds"]["kinds"] == {"rest": ["inverted", "inverted"]}
        assert r_c["warnings"]


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_weighted_translation_inversions_on_curved_arc_and_hemisphere_dome(transport: str) -> None:
    def _opposing_faces(before_geom: Geometry, after_geom: Geometry) -> list[int]:
        faces = packing.triangles(before_geom)
        p0 = before_geom.point["position"][faces].astype(float)
        p1 = after_geom.point["position"][faces].astype(float)
        n0 = np.cross(p0[:, 1] - p0[:, 0], p0[:, 2] - p0[:, 0])
        n1 = np.cross(p1[:, 1] - p1[:, 0], p1[:, 2] - p1[:, 0])
        return np.flatnonzero(np.einsum("ij,ij->i", n0, n1) < 0).tolist()

    for max_deg in (60.0, 90.0, 120.0):
        angs = np.linspace(0, np.deg2rad(max_deg), 5)
        p_a = np.array([[x, 0.05 * np.sin(a), 0.05 * (1 - np.cos(a))] for a in angs for x in (0, 0.1)])
        t_a = [tri for s in range(4) for tri in ([2 * s, 2 * s + 1, 2 * s + 3], [2 * s, 2 * s + 3, 2 * s + 2])]
        arc = Geometry.polygons(p_a, t_a)
        b_a, _ = deform.cage_bind(arc, arc, method="surface")
        ymax = float(p_a[:, 1].max())
        out_a, r_a = deform.cage_deform(
            arc,
            b_a,
            arc.replace(point={"position": p_a + np.array([0.0, -2.0 * ymax, 0.0])}),
            weights=p_a[:, 1] / ymax,
            transport=transport,
        )
        expected = _opposing_faces(arc, out_a)
        assert expected
        assert r_a["folds"]["faces"] == {"rest": expected}
        assert r_a["warnings"]

    lons = np.linspace(0, np.pi, 9)
    lats = np.linspace(0.15, np.pi / 2, 5)
    p_d = np.array(
        [
            [0.05 * np.sin(la) * np.cos(lo), 0.05 * np.sin(la) * np.sin(lo), 0.05 * np.cos(la)]
            for la in lats
            for lo in lons
        ]
    )
    t_d = [
        tri
        for i in range(4)
        for j in range(8)
        for tri in (
            [i * 9 + j, (i + 1) * 9 + j, (i + 1) * 9 + j + 1],
            [i * 9 + j, (i + 1) * 9 + j + 1, i * 9 + j + 1],
        )
    ]
    dome = Geometry.polygons(p_d, t_d)
    b_d, _ = deform.cage_bind(dome, dome, method="surface")
    ymax_d = float(p_d[:, 1].max())
    out_d, r_d = deform.cage_deform(
        dome,
        b_d,
        dome.replace(point={"position": p_d + np.array([0.0, -2.0 * ymax_d, 0.0])}),
        weights=p_d[:, 1] / ymax_d,
        transport=transport,
    )
    expected_d = _opposing_faces(dome, out_d)
    assert len(expected_d) == 48
    assert r_d["folds"]["faces"] == {"rest": expected_d}
    assert r_d["warnings"]


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_frozen_and_slightly_compressed_support_not_blamed_over_larger_flap(transport: str) -> None:
    # A1. Frozen weight=0 support vs compressed 3-triangle moving flap flipped 180 deg.
    z = 0.041 * np.tan(np.deg2rad(1.0))
    pf = np.array([[-0.05, 0, 0], [0.05, 0, 0], [0, 0.04, 0], [0, -0.041, z], [-0.055, -0.041, z], [0.055, -0.041, z]])
    g = Geometry.polygons(pf, [[0, 1, 2], [1, 0, 3], [3, 0, 4], [1, 3, 5]])
    bf, _ = deform.cage_bind(g, g, method="surface")
    pm_comp = pf.copy()
    pm_comp[3:] = [[0, 0.02, 0], [-0.055, 0.02, 0], [0.055, 0.02, 0]]
    _, rf_comp = deform.cage_deform(
        g, bf, g.replace(point={"position": pm_comp}), weights=[0, 0, 0, 1, 1, 1], transport=transport
    )
    assert rf_comp["folds"]["faces"] == {"rest": [1, 2, 3]}
    assert rf_comp["folds"]["kinds"] == {"rest": ["inverted"] * 3}

    # A2. Isometric frozen weight=0 support vs moving flap stays monotonically ambiguous
    #     across all support/flap area ratios and never blames the frozen support alone.
    pm_iso = pf.copy()
    pm_iso[3:] = [[0, 0.041, 0], [-0.055, 0.041, 0], [0.055, 0.041, 0]]
    _, rf_iso = deform.cage_deform(
        g, bf, g.replace(point={"position": pm_iso}), weights=[0, 0, 0, 1, 1, 1], transport=transport
    )
    assert rf_iso["folds"]["faces"] == {"rest": [0, 1, 2, 3]}
    assert rf_iso["folds"]["kinds"] == {"rest": ["ambiguous"] * 4}
    for ratio in (0.50, 1.00, 1.50, 1.90, 2.00, 2.25):
        h_flap = 0.04 / ratio
        p2 = np.array([[-0.05, 0, 0], [0.05, 0, 0], [0, 0.04, 0], [0, -h_flap, 0.0]])
        g2 = Geometry.polygons(p2, [[0, 1, 2], [1, 0, 3]])
        b2, _ = deform.cage_bind(g2, g2, method="surface")
        m2 = p2.copy()
        m2[3] = [0, h_flap, 0]
        _, r2 = deform.cage_deform(
            g2, b2, g2.replace(point={"position": m2}), weights=[0, 0, 0, 1], transport=transport
        )
        assert r2["folds"]["faces"] == {"rest": [0, 1]}
        assert r2["folds"]["kinds"] == {"rest": ["ambiguous", "ambiguous"]}

    # B. Intact support compressed 0.05% vs 2.25x moving flap compressed 50% (base and refined).
    p3 = np.array([[-0.05, 0, 0], [0.05, 0, 0], [0, 0.04, 0], [0, -0.18, 0.001]])
    g3 = Geometry.polygons(p3, [[0, 1, 2], [1, 0, 3]])
    m3 = p3.copy()
    m3[2] = [0, 0.03998, 0]
    m3[3] = [0, 0.09, 0]
    target = g3
    for count in (1, 4):
        b3, _ = deform.cage_bind(target, g3, method="surface")
        _, r3 = deform.cage_deform(target, b3, g3.replace(point={"position": m3}), transport=transport)
        assert r3["folds"]["faces"] == {"rest": list(range(count, 2 * count))}
        assert r3["folds"]["kinds"] == {"rest": ["inverted"] * count}
        target = _refine(target)


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_distant_smooth_bend_cannot_silence_arc_inversion(transport: str) -> None:
    # Open curved strip: 60-deg arc reflected y'=-y + smoothly bent tangent extension (60..180 deg).
    n_arc, n_ext, ds = 4, 8, 0.02
    angs = np.linspace(0, np.deg2rad(60), n_arc + 1)
    p_rest_list = [[x, 0.05 * np.sin(t), 0.05 * (1 - np.cos(t))] for t in angs for x in (0.0, 0.1)]
    t60 = np.deg2rad(60)
    p_end = np.array([0.0, 0.05 * np.sin(t60), 0.05 * (1 - np.cos(t60))])
    tang = np.array([0.0, np.cos(t60), np.sin(t60)])
    for k in range(1, n_ext + 1):
        base = p_end + tang * (k * ds)
        p_rest_list.extend([[0.0, base[1], base[2]], [0.1, base[1], base[2]]])
    p_rest = np.array(p_rest_list, float)
    tris = [tri for s in range(n_arc + n_ext) for tri in ([2 * s, 2 * s + 1, 2 * s + 3], [2 * s, 2 * s + 3, 2 * s + 2])]
    ymax = float(p_rest[2 * n_arc, 1])
    w_arc = [p_rest[2 * s, 1] / ymax if s <= n_arc else 1.0 for s in range(n_arc + n_ext + 1) for _ in range(2)]
    strip = Geometry.polygons(p_rest, tris)
    b_strip, _ = deform.cage_bind(strip, strip, method="surface")
    for bend in (60.0, 90.0, 120.0, 150.0, 180.0):
        p_def = p_rest.copy()
        for s in range(n_arc + 1):
            p_def[2 * s, 1] -= 2 * ymax
            p_def[2 * s + 1, 1] -= 2 * ymax
        cur = p_def[2 * n_arc].copy()
        cur_t = tang.copy()
        r_step = _rotation(np.array([1.0, 0.0, 0.0]), bend / n_ext)
        for k in range(1, n_ext + 1):
            cur_t = r_step @ cur_t
            cur = cur + cur_t * ds
            p_def[2 * (n_arc + k)] = [0.0, cur[1], cur[2]]
            p_def[2 * (n_arc + k) + 1] = [0.1, cur[1], cur[2]]
        _, rep = deform.cage_deform(
            strip, b_strip, strip.replace(point={"position": p_def}), weights=w_arc, transport=transport
        )
        assert rep["folds"]["faces"] == {"rest": [0, 1, 2, 3, 4, 5]}
        assert rep["folds"]["kinds"] == {"rest": ["inverted"] * 6}
        assert rep["warnings"]


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_distant_twisted_or_bent_chimney_cannot_silence_tapered_box_inversion(transport: str) -> None:
    # Closed manifold tapered box pushed inside-out + smoothly Z-twisted or X-bent top chimney.
    r0, r1, r2 = 0.05, 0.044, 0.015
    rings_r = [
        np.array([[-r0, -r0, 0], [r0, -r0, 0], [r0, r0, 0], [-r0, r0, 0]]),
        np.array([[-r1, -r1, 0.08], [r1, -r1, 0.08], [r1, r1, 0.08], [-r1, r1, 0.08]]),
        np.array([[-r2, -r2, 0.081], [r2, -r2, 0.081], [r2, r2, 0.081], [-r2, r2, 0.081]]),
        *[
            np.array(
                [
                    [-r2, -r2, 0.081 + k * 0.015],
                    [r2, -r2, 0.081 + k * 0.015],
                    [r2, r2, 0.081 + k * 0.015],
                    [-r2, r2, 0.081 + k * 0.015],
                ]
            )
            for k in range(1, 7)
        ],
    ]
    pts_r = np.vstack(rings_r)
    tris_c = [[0, 2, 1], [0, 3, 2]]
    for k in range(len(rings_r) - 1):
        b0, b1 = 4 * k, 4 * (k + 1)
        for s in range(4):
            s2 = (s + 1) % 4
            tris_c.extend([[b0 + s, b0 + s2, b1 + s2], [b0 + s, b1 + s2, b1 + s]])
    bt = 4 * (len(rings_r) - 1)
    tris_c.extend([[bt, bt + 1, bt + 2], [bt, bt + 2, bt + 3]])
    box_c = Geometry.polygons(pts_r, tris_c)
    b_box, _ = deform.cage_bind(box_c, box_c, method="surface")
    sq = np.array([[-r2, -r2, 0], [r2, -r2, 0], [r2, r2, 0], [-r2, r2, 0]])
    drop = np.array([0.0, 0.0, -0.16])
    w_box = [0.0] * 4 + [1.0] * (len(pts_r) - 4)
    for axis, degs in (([0.0, 0.0, 1.0], (120.0, 150.0, 180.0)), ([1.0, 0.0, 0.0], (90.0, 120.0, 180.0))):
        for deg in degs:
            rings_d = [r + drop for r in rings_r[:3]]
            center = np.array([0.0, 0.0, 0.081 - 0.16])
            r_acc = np.eye(3)
            r_step = _rotation(np.asarray(axis, dtype=float), deg / 6.0)
            for _ in range(6):
                r_acc = r_step @ r_acc
                center = center + r_acc @ [0.0, 0.0, 0.015]
                rings_d.append((sq @ r_acc.T) + center)
            _, rep_c = deform.cage_deform(
                box_c, b_box, box_c.replace(point={"position": np.vstack(rings_d)}), weights=w_box, transport=transport
            )
            assert rep_c["folds"]["faces"] == {"rest": list(range(2, 10))}
            assert rep_c["folds"]["kinds"] == {"rest": ["inverted"] * 8}
            assert rep_c["warnings"]


def test_unweighted_isometric_folds_are_tessellation_and_pose_invariant() -> None:
    # 1. Adding an edge loop at 0.15 * H on unweighted isometric 1.50x / 2.25x / 3.00x folds
    #    must preserve identical ambiguous verdicts.
    th = np.deg2rad(1.0)
    for ratio in (1.50, 2.25, 3.00):
        h = 0.02 * ratio
        p_u = np.array(
            [
                [-0.05, 0, 0],
                [0.05, 0, 0],
                [0, 0.04, 0],
                [-0.05, -h * np.cos(th), h * np.sin(th)],
                [0.05, -h * np.cos(th), h * np.sin(th)],
            ]
        )
        m_u = p_u.copy()
        m_u[3] = [-0.05, h, 0]
        m_u[4] = [0.05, h, 0]
        g_u = Geometry.polygons(p_u, [[0, 1, 2], [1, 0, 3], [1, 3, 4]])
        b_u, _ = deform.cage_bind(g_u, g_u, method="surface")
        _, r_u = deform.cage_deform(g_u, b_u, g_u.replace(point={"position": m_u}))
        assert r_u["folds"]["faces"] == {"rest": [0, 1, 2]}
        assert r_u["folds"]["kinds"] == {"rest": ["ambiguous"] * 3}

        h1 = 0.15 * h
        p_s = np.array(
            [
                [-0.05, 0, 0],
                [0.05, 0, 0],
                [0, 0.04, 0],
                [-0.05, -h1 * np.cos(th), h1 * np.sin(th)],
                [0.05, -h1 * np.cos(th), h1 * np.sin(th)],
                [-0.05, -h * np.cos(th), h * np.sin(th)],
                [0.05, -h * np.cos(th), h * np.sin(th)],
            ]
        )
        m_s = p_s.copy()
        m_s[3] = [-0.05, h1, 0]
        m_s[4] = [0.05, h1, 0]
        m_s[5] = [-0.05, h, 0]
        m_s[6] = [0.05, h, 0]
        g_s = Geometry.polygons(p_s, [[0, 1, 2], [1, 0, 3], [1, 3, 4], [4, 3, 5], [4, 5, 6]])
        b_s, _ = deform.cage_bind(g_s, g_s, method="surface")
        _, r_s = deform.cage_deform(g_s, b_s, g_s.replace(point={"position": m_s}))
        assert r_s["folds"]["faces"] == {"rest": [0, 1, 2, 3, 4]}
        assert r_s["folds"]["kinds"] == {"rest": ["ambiguous"] * 5}

    # 2. Symmetric 1:1 flat unweighted fold stays ambiguous across 30 random proper rigid poses.
    rng = np.random.default_rng(123)
    p11 = np.array([[-0.05, 0, 0], [0.05, 0, 0], [0, 0.04, 0], [0, -0.04, 0]], dtype=float)
    m11 = p11.copy()
    m11[3] = [0, 0.04, 0]
    g11 = Geometry.polygons(p11, [[0, 1, 2], [1, 0, 3]])
    b11, _ = deform.cage_bind(g11, g11, method="surface")
    for _ in range(30):
        rot = _rotation(rng.normal(size=3), rng.uniform(-180, 180))
        shift = rng.uniform(-0.5, 0.5, size=3)
        _, r11 = deform.cage_deform(g11, b11, g11.replace(point={"position": m11 @ rot.T + shift}))
        assert r11["folds"]["faces"] == {"rest": [0, 1]}
        assert r11["folds"]["kinds"] == {"rest": ["ambiguous", "ambiguous"]}


def test_refined_curved_open_hinges_stay_clear() -> None:
    # Refined curved open hinges (150..179.5 deg across 3 refinement levels) stay clear.
    n_s = 3
    a_r = np.linspace(0, np.deg2rad(20), n_s + 1)
    p_a = [[x, 0.05 * np.sin(t), 0.05 * (1 - np.cos(t))] for t in a_r for x in (-0.05, 0.05)]
    p_b = [[x, -0.05 * np.sin(t), 0.05 * (1 - np.cos(t))] for t in a_r[1:] for x in (-0.05, 0.05)]
    pts_h = np.array(p_a + p_b, dtype=float)
    tris_h = [tri for s in range(n_s) for tri in ([2 * s, 2 * s + 1, 2 * s + 3], [2 * s, 2 * s + 3, 2 * s + 2])]
    prev0, prev1 = 0, 1
    for s in range(n_s):
        c0 = 2 * (n_s + 1 + s)
        c1 = c0 + 1
        tris_h.extend([[prev1, prev0, c0], [prev1, c0, c1]])
        prev0, prev1 = c0, c1
    curved = Geometry.polygons(pts_h, tris_h)
    for deg in (150.0, 165.0, 179.5):
        moved_h = pts_h.copy()
        moved_h[2 * (n_s + 1) :] = moved_h[2 * (n_s + 1) :] @ _rotation(np.array([1.0, 0.0, 0.0]), -deg).T
        target = curved
        for _ in range(3):
            bh, _ = deform.cage_bind(target, curved, method="surface")
            _, rh = deform.cage_deform(target, bh, curved.replace(point={"position": moved_h}))
            assert rh["folds"]["faces"] == {}
            assert not rh["warnings"]
            target = _refine(target)
