"""Every step that moves points turns the directions stored on them, and keeps smooth surfaces smooth."""

import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from kata import Data, Geometry
from kata.algorithms import connect, deform, mesh, rig, sculpt, shape, skin, surface, volume

type Array = NDArray[Any]
type Step = Callable[[Geometry], Geometry]
_N = 9
_SEAM, _EDGE = 4, 2  # columns of points
_CENTRE = np.array([0.55, 0.5, -0.2])


def _at(column: int) -> Array:
    return np.arange(_N) * _N + column


def _sheet() -> Geometry:
    """A flat sheet, smooth across its UV seam. Its normals have a hard edge that its shading normals smooth over."""
    points = np.array([[i, j, 0] for j in range(_N) for i in range(_N)], np.float32) / (_N - 1)
    faces = np.array([[a, a + 1, a + _N + 1, a + _N] for j in range(_N - 1) for a in range(j * _N, j * _N + _N - 1)])
    corner = faces.ravel()
    column = np.repeat(np.arange(len(faces)) % (_N - 1), 4)
    uv = points[corner][:, :2] + np.where(column >= _SEAM, 2, 0)[:, None]
    normal = np.tile(np.array([0, 0, 1], np.float32), (len(corner), 1))
    hard = np.isin(corner, _at(_EDGE))
    normal[hard] = np.where(column[hard, None] >= _EDGE, [0.6, 0, 0.8], [-0.6, 0, 0.8])
    return Geometry.polygons(points, faces, 4).replace(
        point={"hinge": _CENTRE - points, "tangent": np.tile(np.array([1, 0, 0, 1], np.float32), (len(points), 1))},
        corner={
            "uv": uv,
            "normal": normal,
            "shading_normal": np.tile(np.array([0, 0, 1], np.float32), (len(corner), 1)),
            "tangent": np.tile(np.array([1, 0, 0, 1], np.float32), (len(corner), 1)),
        },
    )


def _box(low: list[float], high: list[float]) -> Geometry:
    points = [[x, y, z] for z in (low[2], high[2]) for y in (low[1], high[1]) for x in (low[0], high[0])]
    quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    return Geometry.polygons(points, quads, 4)


def _hill(points: Array) -> Array:
    off = np.linalg.norm(points[:, :2] - [0.62, 0.45], axis=1)
    return np.column_stack((np.zeros((len(points), 2)), 0.15 * np.exp(-((off / 0.2) ** 2))))


_BUMP = _box([0.55, 0.3, -0.1], [0.9, 0.6, 0.05])


def _relax(g: Geometry) -> Geometry:
    target = g.replace(point={"position": g.point["position"] + _hill(g.point["position"])}, corner={"uv": None})
    out: Geometry = deform.surface_relax(g, target, iterations=2, boundary="fix")[0]
    return out


def _cage(g: Geometry) -> Geometry:
    cage = _box([-0.5, -0.5, -0.5], [1.5, 1.5, 0.5])
    binding, _ = deform.cage_bind(g, cage)
    moved = cage.point["position"] + [0, 0, 0.3]
    out: Geometry = deform.cage_deform(g, binding, cage.replace(point={"position": moved}))[0]
    return out


def _pull() -> Data:
    term = {"at": {"point": [0.7, 0.4, 0]}, "extent": 0.3, "falloff": [0.2, 2.0], "move": [0, 0, 0.2]}
    out: Data = deform.deform_field(terms=[term])[0]
    return out


def _warp(g: Geometry) -> Geometry:
    source = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (-0.5, 0.5)] + [[0.6, 0.4, 0]], float)
    target = source.copy()
    target[-1, 2] += 0.2
    out: Geometry = deform.rbf_warp(g, source, target)[0]
    return out


def _patch(g: Geometry) -> Geometry:
    grid = g.point["id"].reshape(_N, _N).tolist()
    out: Geometry = deform.patch_sculpt(
        g, patch=grid, window=(0, 0.4, 0.6, 1), radii=(0.4, 0.3), height=0.2, twist_deg=20
    )[0]
    return out


# Edits of the surface alone. What it turns about is not part of it and stays.
_LOCAL: dict[str, Step] = {
    "sculpt": lambda g: sculpt.sculpt(
        g, brush={"grab": [0, 0, 0.15]}, selection={"at": [0.62, 0.5, 0], "extent": 0.25}
    )[0],
    "offset": lambda g: shape.offset(
        g, ids=g.point["id"].tolist(), delta=_hill(g.point["position"]).tolist(), frame="world"
    )[0],
    "displace": lambda g: deform.displace(g, delta=_hill(g.point["position"]))[0],
    "patch_sculpt": _patch,
    "surface_conform": lambda g: deform.surface_conform(
        g, _box([-1, -1, -0.2], [2, 2, 0.1]), points=[31, 32, 33], falloff_m=0.4
    )[0],
    "resolve_clearance": lambda g: deform.resolve_clearance(g, _BUMP, falloff_m=0.3)[0],
    "surface_relax": _relax,
    "envelope_relief": lambda g: deform.envelope_relief(
        g, _BUMP, thickness_m=0.1, reach_m=0.2, smooth_radius_m=0.1, max_outward_m=None, preserve_silhouette=0
    )[0],
    "clearance": lambda g: surface.clearance(g, _BUMP, clearance_m=0.02)[0],
}
# Motions of the space around the surface, which take that place along.
_FIELD: dict[str, Step] = {
    "deform": lambda g: deform.deform(g, _pull())[0],
    "deform_residual": lambda g: deform.deform_residual(g, g, g, _pull())[0],
    "rbf_warp": _warp,
    "cage_deform": _cage,
}


def _spread(g: Geometry, name: str, points: Array) -> float:
    """Largest angle between the corners of one of these points, in degrees."""
    worst = 0.0
    for point in points:
        rows = g.corner[name][g.corner["point"] == point].astype(np.float64)
        worst = max(worst, float(np.degrees(np.arccos(np.clip((rows @ rows.T).min(), -1, 1)))))
    return worst


def _moved(step: Step, sheet: Geometry) -> Geometry:
    out = step(sheet)
    assert np.abs(out.point["position"] - sheet.point["position"]).max() > 0.01
    return out


@pytest.mark.parametrize("step", (_LOCAL | _FIELD).values(), ids=_LOCAL | _FIELD)
def test_a_step_keeps_seams_smooth_and_hard_edges_hard(step: Step) -> None:
    out = _moved(step, _sheet())
    for name in ("normal", "shading_normal"):
        assert _spread(out, name, _at(_SEAM)) < 0.1
    # The two normals of a point can differ in which of its corners agree.
    assert _spread(out, "shading_normal", _at(_EDGE)) < 0.1
    corners, before = _sheet().corner["point"], _sheet().corner["normal"]
    for point in _at(_EDGE)[1:-1]:
        assert _spread(out, "normal", np.array([point])) > 45
        left = (corners == point) & (before[:, 0] < 0)
        assert np.ptp(out.corner["normal"][left], axis=0).max() < 1e-3


@pytest.mark.parametrize("step", _LOCAL.values(), ids=_LOCAL)
def test_a_local_step_leaves_the_centre_of_a_hinge(step: Step) -> None:
    sheet = _sheet()
    hinge = sheet.point["hinge"].copy()
    hinge[:40] = 0
    out = _moved(step, sheet.replace(point={"hinge": hinge}))
    np.testing.assert_array_equal(out.point["hinge"][:40], 0)
    np.testing.assert_allclose((out.point["position"] + out.point["hinge"])[40:], [_CENTRE] * 41, atol=1e-6)


@pytest.mark.parametrize("name", _FIELD)
def test_a_motion_of_space_takes_the_centre_of_a_hinge_along(name: str) -> None:
    out = _moved(_FIELD[name], _sheet())
    centres = out.point["position"] + out.point["hinge"]
    probe = Geometry.polygons(_CENTRE + 0.01 * np.eye(3)[[2, 0, 1]] - [0, 0, 0.01], [0, 1, 2])
    np.testing.assert_allclose(centres, [_FIELD[name](probe).point["position"][0]] * _N**2, atol=1e-5)
    assert not np.allclose(centres, _CENTRE, atol=0.01)


def test_tangents_turn_in_the_plane_of_the_surface() -> None:
    sheet = _sheet()
    turn = np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]])
    delta = sheet.point["position"] @ turn.T - sheet.point["position"]
    displaced, _ = deform.displace(sheet, delta=delta)
    offset, _ = shape.offset(sheet, ids=sheet.point["id"], delta=delta, frame="world")
    for out in (displaced, offset):
        for columns in (out.point, out.corner):
            expected = [[0.8, 0.6, 0, 1]] * len(columns["tangent"])
            np.testing.assert_allclose(columns["tangent"], expected, atol=1e-5)


_QUARTER = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # 90 degrees about Y


def test_harmonic_pose_turns_every_direction() -> None:
    sheet = _sheet()
    count, corners = _N**2, len(sheet.corner["point"])
    sheet = sheet.replace(
        point={
            "morph/a": np.tile(np.array([0.2, 0, 0.1], np.float32), (count, 1)),
            "normal": np.tile(np.array([0, 0, 1], np.float32), (count, 1)),
            "outline_normal": np.tile(np.array([0.6, 0, 0.8], np.float32), (count, 1)),
        },
        corner={"tangent": np.tile(np.array([0.6, 0.8, 0, -1], np.float32), (corners, 1))},
    )
    posed, _ = deform.harmonic_pose(sheet, {"all": {"ids": sheet.point["id"], "turn": {"y": 90}}})
    for element in ("point", "corner"):
        for name, given in getattr(sheet, element).items():
            if given.dtype.kind != "f" or name == "uv":
                continue
            out = getattr(posed, element)[name]
            np.testing.assert_allclose(out[:, :3], given[:, :3] @ _QUARTER.T, atol=1e-6, err_msg=name)
            np.testing.assert_array_equal(out[:, 3:], given[:, 3:])
    np.testing.assert_allclose(posed.point["position"] + posed.point["hinge"], [_QUARTER @ _CENTRE] * count, atol=1e-6)


def test_stitch_seam_turns_the_hinges_of_an_aligned_part() -> None:
    angles = np.linspace(0, 2 * np.pi, 9)[:-1]
    ring = np.column_stack((np.cos(angles), 0.7 * np.sin(angles)))
    points = np.array([[x, y, z] for z in (0.0, 1.0) for x, y in ring])
    quads = [[i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i] for i in range(8)]
    host = Geometry.polygons(points - [0, 0, 1], quads, 4)
    centre = np.array([0.1, 0.2, 0.5])
    given = Geometry.polygons(points, quads, 4).replace(point={"hinge": centre - points})
    away = shape.transform(given, matrix=np.block([[_QUARTER, np.array([[3], [0], [0]])], [np.zeros((1, 3)), 1]]))
    out, report = mesh.stitch_seam(
        host, away, host_loop=list(range(8, 16)), part_loop=list(range(8)), align="rigid", mode="keep_split"
    )
    matrix = np.array(report["transform"])
    place = matrix[:3, :3] @ (away.point["position"] + away.point["hinge"])[0] + matrix[:3, 3]
    part = out["part"]
    np.testing.assert_allclose(part.point["position"] + part.point["hinge"], [place] * 16, atol=1e-5)
    assert not np.allclose(part.point["hinge"], away.point["hinge"], atol=0.1)


def test_rigid_follow_turns_hinges_with_the_support() -> None:
    sheet = _sheet()
    host = Geometry.polygons(sheet.point["position"], sheet.corner["point"].reshape(-1, 4), 4)
    binding = connect.bind(sheet, host=host, policy={"mode": "rigid"})
    turned = host.replace(point={"position": host.point["position"] @ _QUARTER.T})
    out, _ = connect.follow(sheet, binding, host=turned)
    np.testing.assert_allclose(out.point["position"] + out.point["hinge"], [_QUARTER @ _CENTRE] * _N**2, atol=1e-5)


@pytest.mark.gpu
def test_pose_skin_turns_hinges_with_the_joint() -> None:
    sheet, joints = _sheet(), rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0])]])
    sheet = sheet.replace(
        point={"skin_joint": np.zeros((_N**2, 1), np.uint16), "skin_weight": np.ones((_N**2, 1), np.float32)},
        whole={"joints": joints.names},
    )
    out = skin.pose_skin(sheet, rig.pose_skeleton(joints, turns={"root": {"y": 90}}))
    np.testing.assert_allclose(out.point["position"] + out.point["hinge"], [_QUARTER @ _CENTRE] * _N**2, atol=1e-5)


def _card() -> Geometry:
    """A thin card with two UV islands on each side. All of it is shaded by one round shape."""
    front = _sheet().corner["point"].reshape(-1, 4)
    points = _sheet().point["position"] + [0, 0, 0.05] * np.sin(7 * _sheet().point["position"])[:, :1]
    corner = np.concatenate((front, front[:, ::-1])).ravel()
    round_shape = points[corner] - [0.4, 0.5, -0.6]
    round_shape /= np.linalg.norm(round_shape, axis=1, keepdims=True)
    side = np.where(np.arange(len(corner)) < len(corner) // 2, 1, -1)[:, None]
    tangent = np.cross([0.0, 1.0, 0.0], round_shape)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    left = points[corner][:, :1] < 0.5
    return Geometry.polygons(points, corner.reshape(-1, 4), 4).replace(
        point={"outline_normal": np.tile([0.6, 0, 0.8], (len(points), 1)), "hinge": _CENTRE - points},
        corner={
            "uv": points[corner][:, :2] + 2 * side + np.where(left, 5, 0),
            "normal": side * [0.0, 0.0, 1.0],
            "shading_normal": round_shape,
            "tangent": np.column_stack((tangent, np.ones(len(corner)))),
        },
    )


@pytest.mark.parametrize("step", ["displace", "offset", "place", "follow", "cage_deform"])
def test_a_thin_card_with_its_own_shading_turns_as_one(step: str) -> None:
    card = _card().replace(point={"morph/a": np.tile([0.1, 0.2, 0.3], (_N**2, 1))})
    axis = np.array([[0, -0.5, 2], [0.5, 0, -1], [-2, 1, 0]]) / np.sqrt(5.25)
    turn = np.eye(3) + np.sin(0.9) * axis + (1 - np.cos(0.9)) * axis @ axis
    points = card.point["position"]
    if step == "displace":
        out = deform.displace(card, delta=points @ turn.T - points)[0]
    elif step == "offset":
        out = shape.offset(card, ids=card.point["id"], delta=points @ turn.T - points, frame="world")[0]
    elif step == "place":
        out = shape.place(card, Data({}, arrays={"id": card.point["id"], "position": points @ turn.T}))[0]
    elif step == "follow":
        host = Geometry.polygons(points, card.corner["point"].reshape(-1, 4), 4)
        moved = host.replace(point={"position": points @ turn.T})
        out = connect.follow(card, connect.bind(card, host=host), host=moved)[0]
    else:
        cage = _box([-0.5, -0.5, -0.5], [1.5, 1.5, 0.5])
        moved = cage.replace(point={"position": cage.point["position"] @ turn.T})
        out = deform.cage_deform(card, deform.cage_bind(card, cage)[0], moved)[0]
    np.testing.assert_allclose(out.point["position"], points @ turn.T, atol=2e-6)
    for element, name in (
        ("point", "outline_normal"),
        ("corner", "normal"),
        ("corner", "shading_normal"),
        ("corner", "tangent"),
    ):
        given, got = getattr(card, element)[name], getattr(out, element)[name]
        np.testing.assert_allclose(got[:, :3], given[:, :3] @ turn.T, atol=2e-5, err_msg=name)
    # A local edit leaves the centre, and the others are poses.
    if step not in ("displace", "offset"):
        np.testing.assert_allclose(out.point["hinge"], card.point["hinge"] @ turn.T, atol=1e-5)
        np.testing.assert_allclose(out.point["morph/a"], card.point["morph/a"] @ turn.T, atol=1e-5)


@pytest.mark.parametrize("apart", [1e-7, 1e-4, 1e-2])
def test_almost_equal_normals_do_not_open_a_crease(apart: float) -> None:
    sheet = _sheet()
    normal = np.where((sheet.corner["uv"][:, :1] > 1), [apart, 0, 1], [0, 0, 1])
    sheet = sheet.replace(corner={"normal": normal})
    assert _spread(_LOCAL["displace"](sheet), "normal", _at(_SEAM)) < np.degrees(apart) + 0.05


@pytest.mark.parametrize("bent", [30.0, 120.0])
@pytest.mark.parametrize("fold", [20.0, 90.0])
def test_the_sides_of_a_hard_fold_follow_their_faces(fold: float, bent: float) -> None:
    def folded(degrees: float) -> tuple[Array, Array]:
        flat, half = _sheet().point["position"].astype(float), np.radians(degrees / 2)
        off = flat[:, 0] - 0.5
        points = np.column_stack((off * np.cos(half), flat[:, 1], -np.abs(off) * np.sin(half)))
        right = np.repeat(np.arange((_N - 1) ** 2) % (_N - 1) >= _SEAM, 4)
        return points, np.where(right[:, None], [np.sin(half), 0, np.cos(half)], [-np.sin(half), 0, np.cos(half)])

    (points, normal), (moved, wanted) = folded(fold), folded(bent)
    sheet = _sheet().replace(point={"position": points}, corner={"normal": normal, "shading_normal": None})
    out, _ = deform.displace(sheet, delta=moved - points)
    np.testing.assert_allclose(out.corner["normal"], wanted, atol=1e-3)


_SMALL_TURN = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
_MAPS = {
    "turned": _SMALL_TURN,
    "bigger": 1.4 * np.eye(3),
    "taller": np.diag([1, 1.4, 1]),
    "turned and bigger": 1.4 * _SMALL_TURN,
}


_CAGED = [*itertools.product(("mvc", "green", "tet"), _MAPS), ("surface", "turned")]


@pytest.mark.parametrize(("method", "map_name"), _CAGED)
def test_a_cage_takes_morphs_and_hinges_where_it_takes_their_places(method: str, map_name: str) -> None:
    given = _MAPS[map_name]
    points = _sheet().point["position"] + _hill(_sheet().point["position"])
    cage, cells = _box([-0.5, -0.5, -0.5], [1.5, 1.5, 0.5]), None
    if method == "tet":
        corners = [[-2, -2, -2], [6, -2, -2], [-2, 6, -2], [-2, -2, 6]]
        cage = Geometry.polygons(corners, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        cells = volume.tet_volume(cage, cells=[[0, 1, 2, 3]])[0]
    slide = _hill(points)[:, [1, 2, 0]]
    lift = _hill(points)
    sheet = _sheet().replace(
        point={"position": points, "morph/slide": slide, "morph/lift": lift, "hinge": _CENTRE - points}
    )
    moved = cage.replace(point={"position": cage.point["position"] @ given.T})

    def deformed(shape_of: Geometry) -> Geometry:
        out: Geometry = deform.cage_deform(
            shape_of, deform.cage_bind(shape_of, cage, volume=cells, method=method)[0], moved
        )[0]
        return out

    out = deformed(sheet)
    faces = sheet.corner["point"].reshape(-1, 4)
    for name, delta in (("slide", slide), ("lift", lift)):
        wanted = deformed(Geometry.polygons(points + delta, faces, 4)).point["position"]
        np.testing.assert_allclose(out.point["position"] + out.point[f"morph/{name}"], wanted, atol=1e-5)
    probe = Geometry.polygons(_CENTRE + 0.01 * np.eye(3), [0, 1, 2])
    place = deformed(probe.replace(point={"position": probe.point["position"] - [[0.01, 0, 0]]})).point["position"][0]
    np.testing.assert_allclose(out.point["position"] + out.point["hinge"], [place] * _N**2, atol=1e-5)


@pytest.mark.parametrize("map_name", ["bigger", "turned and bigger"])
def test_a_soft_follower_takes_morphs_and_hinges_along_with_its_support(map_name: str) -> None:
    given = _MAPS[map_name]
    points = _sheet().point["position"] + _hill(_sheet().point["position"])
    morph = np.tile([0.05, 0.1, 0.2], (_N**2, 1))
    sheet = _sheet().replace(point={"position": points, "morph/a": morph, "hinge": _CENTRE - points})
    host = Geometry.polygons(points, sheet.corner["point"].reshape(-1, 4), 4)
    moved = host.replace(point={"position": points @ given.T})
    out, _ = connect.follow(sheet, connect.bind(sheet, host=host), host=moved)
    np.testing.assert_allclose(out.point["morph/a"], morph @ given.T, atol=1e-5)
    np.testing.assert_allclose(out.point["position"] + out.point["hinge"], [given @ _CENTRE] * _N**2, atol=1e-5)


def _length(rows: Array) -> float:
    return float(np.linalg.norm(rows, axis=1).max())


def test_a_mesh_moved_after_it_was_bound_keeps_its_morphs() -> None:
    cage = _box([-0.5, -0.5, -0.5], [1.5, 1.5, 0.5])
    sheet = _sheet().replace(point={"morph/a": _hill(_sheet().point["position"])})
    away = sheet.replace(point={"position": sheet.point["position"] + [0, 0, 0.05]})
    for method in ("mvc", "green"):
        binding, _ = deform.cage_bind(sheet, cage, method=method)
        out, _ = deform.cage_deform(away, binding, cage)
        np.testing.assert_allclose(out.point["morph/a"], sheet.point["morph/a"], atol=1e-6)
        np.testing.assert_allclose(out.point["hinge"], sheet.point["hinge"], atol=1e-6)


def test_a_morph_does_not_change_over_to_another_layer_of_the_cage() -> None:
    front = _sheet().point["position"]
    faces = _sheet().corner["point"].reshape(-1, 4)
    points = np.concatenate((front, front - [0, 0, 0.02]))
    cage = Geometry.polygons(points, np.concatenate((faces, faces + _N**2)), 4)
    morph = np.tile([0, 0, -0.02], (_N**2, 1))  # as far as the layer behind
    cloth = Geometry.polygons(points[: _N**2] + np.array([0, 0, 0.004]), faces, 4).replace(
        point={"morph/in": morph, "hinge": morph}
    )
    slid = points.copy()
    slid[_N**2 :] += [0.15, 0, -0.1]
    out, _ = deform.cage_deform(
        cloth, deform.cage_bind(cloth, cage, method="surface")[0], cage.replace(point={"position": slid})
    )
    np.testing.assert_allclose(out.point["morph/in"], morph, atol=1e-6)
    np.testing.assert_allclose(out.point["hinge"], morph, atol=1e-6)


@pytest.mark.parametrize("n", [17, 33, 65])
def test_a_morph_on_an_opening_mouth_keeps_its_shape_on_any_mesh(n: int) -> None:
    # A sheet with a slit from corner to corner of a mouth. The points along it are there twice, but for its ends.
    x, y = (rows.ravel() for rows in np.meshgrid(np.linspace(-0.5, 0.5, n), np.linspace(-0.5, 0.5, n)))
    points = np.column_stack((x, y, -0.4 * x**2))
    faces = np.array([[a, a + 1, a + n + 1, a + n] for j in range(n - 1) for a in range(j * n, j * n + n - 1)])
    right = np.arange(len(faces)) % (n - 1) >= (n - 1) // 2
    faces[right] = np.roll(faces[right], -1, axis=1)  # so that the triangles mirror as well
    lips = np.flatnonzero((y == 0) & (np.abs(x) < 0.25))
    twins = np.arange(n * n)
    twins[lips] = n * n + np.arange(len(lips))
    upper = np.arange(len(faces)) >= len(faces) // 2
    faces[upper] = twins[faces[upper]]
    points = np.concatenate((points, points[lips] + [[0, 0.002, 0]]))
    above = np.concatenate((y > 0, np.ones(len(lips), dtype=bool)))
    x, y = points[:, 0], points[:, 1]
    # The jaw opens fully below the lips and not above them. The skin beside the corners blends.
    along = np.maximum(np.sqrt(np.clip(1 - (x / 0.25) ** 2, 0, 1)), np.clip(np.abs(y) / 0.3, 0, 1))
    weight = 0.5 + np.where(above, -0.5, 0.5) * along
    turned = points @ np.array([[1, 0, 0], [0, 0.95, 0.3122], [0, -0.3122, 0.95]]) - [0, 0.1, 0]
    opened = points + weight[:, None] * (turned - points)
    morph = (above * np.exp(-(x**2 + y**2) / 0.12**2))[:, None] * [0, -0.05, -0.02]
    host = Geometry.polygons(points, faces, 4)
    face = host.replace(point={"morph/press": morph})
    out, _ = connect.follow(face, connect.bind(face, host=host), host=host.replace(point={"position": opened}))
    np.testing.assert_allclose(out.point["position"], opened, atol=1e-5)
    pressed = out.point["morph/press"].astype(float)
    edges = np.concatenate([faces[:, [k, (k + 1) % 4]] for k in range(4)])
    assert _length(pressed) < 1.1 * _length(morph)
    assert _length(np.diff(pressed[edges], axis=1)[:, 0]) < 1.1 * _length(np.diff(morph[edges], axis=1)[:, 0])
    order = np.lexsort((above, y.round(6), x.round(6)))
    other = np.lexsort((above, y.round(6), -x.round(6)))
    np.testing.assert_allclose(pressed[order], pressed[other] * [-1, 1, 1], atol=1e-6)


def test_a_morph_turns_with_each_of_the_shells_it_pushes() -> None:
    points, faces = _sheet().point["position"] + _hill(_sheet().point["position"]), _sheet().corner["point"]
    both = np.concatenate((points, points + np.array([3, 0, 0])))
    morph = np.tile([0.05, 0.1, 0.2], (len(both), 1)) * np.exp(-((both[:, 1:2] - 0.5) ** 2) / 0.05)
    host = Geometry.polygons(both, np.concatenate((faces, faces + _N**2)).reshape(-1, 4), 4)
    parts = host.replace(point={"morph/a": morph})
    turned = np.concatenate((both[: _N**2] @ _QUARTER.T, 1.4 * both[_N**2 :] @ _SMALL_TURN.T))
    out, _ = connect.follow(parts, connect.bind(parts, host=host), host=host.replace(point={"position": turned}))
    wanted = np.concatenate((morph[: _N**2] @ _QUARTER.T, 1.4 * morph[_N**2 :] @ _SMALL_TURN.T))
    np.testing.assert_allclose(out.point["morph/a"], wanted, atol=1e-5)


def test_a_morph_on_both_arms_turns_with_the_one_that_rises() -> None:
    # A strip from hand to hand. The morph makes both arms fatter and leaves the chest between them alone.
    n = 41
    x, y = (rows.ravel() for rows in np.meshgrid(np.linspace(-1, 1, n), np.linspace(-0.1, 0.1, 5)))
    points = np.column_stack((x, y, 0.05 * np.cos(10 * y)))
    faces = np.array([[a, a + 1, a + n + 1, a + n] for j in range(4) for a in range(j * n, j * n + n - 1)])
    morph = np.where(np.abs(x) > 0.5, np.sin(4 * np.abs(x)), 0)[:, None] * [0, 0.02, 0.05]
    host = Geometry.polygons(points, faces, 4)
    body = host.replace(point={"morph/fatter": morph})
    shoulder, left = np.array([0.4, 0, 0]), x > 0.4
    raised = np.where(left[:, None], (points - shoulder) @ _QUARTER.T + shoulder, points)
    out, _ = connect.follow(body, connect.bind(body, host=host), host=host.replace(point={"position": raised}))
    wanted = np.where(left[:, None], morph @ _QUARTER.T, morph)
    np.testing.assert_allclose(out.point["morph/fatter"], wanted, atol=1e-5)


def test_a_centre_goes_with_its_own_points_and_not_with_what_is_nearest() -> None:
    points, faces = _sheet().point["position"].astype(float), _sheet().corner["point"].reshape(-1, 4)
    centre = np.array([0.8, 0.5, 0.05])
    lids = points[:, 0] < 0.3
    face = Geometry.polygons(points, faces, 4).replace(point={"hinge": np.where(lids[:, None], centre - points, 0)})
    host = Geometry.polygons(points, faces, 4)
    moved = points + (points[:, :1] > 0.5) * [0, 0, 0.3]
    out, _ = connect.follow(face, connect.bind(face, host=host), host=host.replace(point={"position": moved}))
    np.testing.assert_allclose((out.point["position"] + out.point["hinge"])[lids], [centre] * lids.sum(), atol=1e-6)


def test_a_morph_on_a_pleat_does_not_change_over_to_the_next_one() -> None:
    fold = np.arange(_N) % 2
    shut = np.column_stack((0.012 * fold + 0.004 * np.arange(_N), 0.05 * fold))
    opened = np.column_stack((0.04 * np.arange(_N), 0.02 * fold))
    faces = _sheet().corner["point"].reshape(-1, 4)

    def cloth(profile: Array) -> Array:
        return np.array([[x, 0.1 * j, z] for j in range(_N) for x, z in profile])

    morph = np.tile([0.012, 0, 0], (_N**2, 1))
    given = Geometry.polygons(cloth(shut), faces, 4).replace(point={"morph/a": morph})
    host = Geometry.polygons(cloth(shut), faces, 4)
    binding, _ = deform.cage_bind(given, host, method="surface")
    out, _ = deform.cage_deform(given, binding, host.replace(point={"position": cloth(opened)}))
    np.testing.assert_allclose(_length(out.point["morph/a"]), 0.012, atol=1e-6)
