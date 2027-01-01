"""Laying a cage with narrow rows on a reference, led by a few of its lines."""

import itertools
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import kata
from kata.algorithms import mesh, surface


def _sheet(deg: float) -> kata.Geometry:
    """A sheet that ends in three narrow rows, turned down by an angle, as a lip or a lid has them."""
    narrow = 0.0005 * np.arange(1, 4)[:, None] * [np.cos(np.radians(deg)), -np.sin(np.radians(deg))] + [0.03, 0]
    rows = np.concatenate([[[0.01 * k, 0] for k in range(4)], narrow])
    cage: kata.Geometry = surface.subd_cage([[[0.01 * i, y, z] for i in range(7)] for y, z in rows])
    return cage


@pytest.mark.parametrize("laid", [True, False])
@pytest.mark.parametrize("pinned", [True, False])
def test_narrow_rows_roll_over_to_their_curves(*, laid: bool, pinned: bool) -> None:
    start, rolled = _sheet(0), _sheet(140)
    ids = start.point["id"].reshape(7, 7)
    goals = surface.subd_evaluate(rolled, level=2)[0]
    places = goals.point["position"][:49].reshape(7, 7, 3)
    curves = {
        name: {"points": places[row].tolist(), "start": ids[row], "tolerance_m": 5e-5}
        for name, row in (("seam", 3), ("rim", 6))
    }
    settings: dict[str, Any] = {"backend": "cpu", "curves": curves}
    if pinned:
        # A point that stays where it is, far from the rows, must not hold them.
        settings["points"] = {int(ids[0, 3]): places[0, 3].tolist()}
    _, report = surface.subd_fit(start, goals if laid else None, settings=settings)
    assert max(curve["max_m"] for curve in report["curves"].values()) < 5e-5
    assert report["folded_face_ids"] == []


def test_a_local_pull_keeps_the_inside_of_a_fold_behind_the_rim() -> None:
    cage = _sheet(140)
    faces = cage.corner["point"].reshape(-1, 4)
    cage = cage.replace(face={"region/inside": (cage.point["position"][faces, 2] < 0).all(axis=1)})
    start, _ = surface.subd_evaluate(cage, level=2)
    rim = start.point["position"][:49].reshape(7, 7, 3)[3]
    guide = {"start": cage.point["id"].reshape(7, 7)[3], "points": np.add(rim, [0, -0.003, 0]), "tolerance_m": 5e-5}
    pulled, report = surface.subd_fit(cage, settings={"curves": {"rim": guide}, "reach_m": 0.015})
    assert report["curves"]["rim"]["max_m"] < guide["tolerance_m"]
    np.testing.assert_array_equal(pulled.point["position"][:7], cage.point["position"][:7])

    # Look down over the rim at the centre of every face on the inside.
    skin, _ = surface.subd_evaluate(pulled, level=2)
    inside = skin.face["region/inside"]
    quads = skin.corner["point"].reshape(-1, 4)[inside]
    centres = skin.point["position"][quads].mean(axis=1)
    rays = np.tile([0, -0.5, -1], (len(centres), 1))
    hits = mesh.ray_hits(skin, centres - 0.01 * rays, rays)
    assert len(hits["ray"]) == len(centres) > 0
    assert not np.isin(hits["face_id"], skin.face["id"][inside]).any()


def _plane(z: float, bump: float = 0.0, *, width: int = 9) -> kata.Geometry:
    rows = [[[0.01 * x, 0.01 * y, z + bump * (-1) ** (x + y)] for x in range(width)] for y in range(9)]
    plane: kata.Geometry = surface.subd_cage(rows)
    return plane


def test_region_fair_alone_smooths_beside_a_target() -> None:
    cage, rough = _plane(0), _plane(0, 0.001)
    even_out = {"regions": {"unmarked": {"fair": 1.0}}}

    def lay(target: kata.Geometry | None, settings: dict[str, Any]) -> tuple[NDArray[Any], dict[str, Any]]:
        fitted, report = surface.subd_fit(cage, target, settings=settings)
        return fitted.point["position"], report

    plain, _ = lay(rough, {})
    even, _ = lay(rough, even_out)
    assert np.ptp(even[:, 2]) < 0.7 * np.ptp(plain[:, 2])
    # A region that keeps more of its form leaves the others as smooth as without it.
    half = cage.replace(face={"region/keep": np.arange(64) < 32})
    kept = surface.subd_fit(half, rough, settings={"backend": "cpu", "regions": {"keep": {"fair": 0.01}}})[0]
    keep, others = np.ptp(kept.point["position"][:27, 2]), np.ptp(kept.point["position"][54:, 2])
    assert others < 0.7 * keep
    # Curves alone are as smooth as their stages say, whatever a region multiplies.
    arch = {"points": [[0, 0.04, 0], [0.04, 0.04, 0.01], [0.08, 0.04, 0]], "start": cage.point["id"][36:45]}
    line = {"curves": {"arch": arch}}
    drawn, _ = lay(None, line)
    ruled, report = lay(None, line | even_out)
    np.testing.assert_array_equal(ruled, drawn)
    assert any("fair of unmarked does nothing" in word for word in report["warnings"])


@pytest.mark.parametrize("freed", [True, False])
def test_a_region_fair_leaves_the_shape_that_no_target_holds(*, freed: bool) -> None:
    # A bump that is freed, or for which the target has nothing, beside a flat part that is laid on it.
    cage = surface.subd_cage(
        [
            [[0.01 * x, 0.01 * y, 0.006 * np.exp(-((x - 11) ** 2 + (y - 4) ** 2) / 4)] for x in range(17)]
            for y in range(9)
        ]
    )
    across = np.tile(np.arange(16), 8)
    cage = cage.replace(face={"region/flat": across < 3, "region/bump": across >= 6})
    target = _plane(-0.0005, width=17 if freed else 6)
    regions: dict[str, Any] = {"flat": {"fair": 0.2}} | ({"bump": {"weight": 0.0}} if freed else {})
    laid, _ = surface.subd_fit(cage, target, settings={"backend": "cpu", "regions": regions})
    assert np.ptp(laid.point["position"][:, 2]) > 0.95 * np.ptp(cage.point["position"][:, 2])


def test_a_rule_for_unmarked_faces_that_are_not_there_does_nothing_and_is_named() -> None:
    cage, rough = _plane(0).replace(face={"region/all": np.ones(64, bool)}), _plane(0, 0.001)
    plain, _ = surface.subd_fit(cage, rough, settings={"backend": "cpu"})
    settings = {"backend": "cpu", "regions": {"unmarked": {"fair": 1.0}}}
    laid, report = surface.subd_fit(cage, rough, settings=settings)
    np.testing.assert_array_equal(laid.point["position"], plain.point["position"])
    assert any("rule for unmarked does nothing" in word for word in report["warnings"])


def test_a_region_goes_to_the_unmarked_part_of_a_target() -> None:
    target, _ = mesh.combine(near=_plane(0.001), far=_plane(-0.002))
    target = target.replace(face={"region/far": None, "region/near": target.face["region/near"]})
    settings = {"backend": "cpu", "regions": {"unmarked": {"target": "unmarked"}}}
    laid, _ = surface.subd_fit(_plane(0), target, settings=settings)
    np.testing.assert_allclose(laid.point["position"][:, 2], -0.002, atol=1e-5)
    with pytest.raises(ValueError, match="none is unmarked"):
        surface.subd_fit(_plane(0), target.replace(face={"region/far": ~target.face["region/near"]}), settings=settings)


def _dome(x: NDArray[Any], y: NDArray[Any]) -> NDArray[Any]:
    points: NDArray[Any] = np.stack(np.broadcast_arrays(x, y, np.sqrt(0.01 - x * x - y * y)), axis=-1)
    return points


def _turned(laid: kata.Geometry, level: int) -> tuple[NDArray[Any], NDArray[Any]]:
    """The middle of each quad of a surface around the origin, and by how many degrees it turns from a ball there."""
    view, _ = surface.subd_evaluate(laid, level=level)
    quads = view.point["position"].astype(float)[view.corner["point"].reshape(-1, 4)]
    normals = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    middle: NDArray[Any] = quads.mean(axis=1)
    cosine = (normals * middle).sum(axis=1) / np.linalg.norm(normals, axis=1) / np.linalg.norm(middle, axis=1)
    return middle, np.degrees(np.arccos(np.minimum(cosine, 1)))


def _pulled_wide(settings: dict[str, Any]) -> float:
    """The most that a surface turns from the smooth dome it lies on, where a curve pulled narrow rows apart."""
    across, along = np.array([-45, -35, -20, -3, 0, 3, 20, 35, 45]) / 1000, np.linspace(-0.04, 0.04, 9)
    start = surface.subd_cage(_dome(across[None, :], along[:, None]))
    ids = start.point["id"].reshape(9, 9)
    # A line of the narrow band goes far to the side, and slants.
    goals = {0: np.full(9, -0.045), 3: -0.02 - 0.2 * along, 8: np.full(9, 0.045)}
    curves = {str(k): {"points": _dome(x, along).tolist(), "start": ids[:, k]} for k, x in goals.items()}
    wide = np.linspace(-0.06, 0.06, 61)
    target, _ = surface.subd_evaluate(surface.subd_cage(_dome(wide[None, :], wide[:, None])), level=1)
    laid, _ = surface.subd_fit(start, target, settings={"backend": "cpu", "curves": curves, **settings})
    middle, turned = _turned(laid, 3)
    inside = (np.abs(middle[:, 0]) < 0.035) & (np.abs(middle[:, 1]) < 0.03)
    return float(turned[inside].max())


def test_narrow_rows_pulled_wide_lie_smoothly_on_a_smooth_target() -> None:
    stage = {"level": 2, "iterations": 40}
    for settings in ({}, {"regions": {"unmarked": {"fair": 1.0}}}, {"stages": [stage]}):
        assert _pulled_wide(settings) < 1.5
    # Who says no fairing gets none.
    assert _pulled_wide({"stages": [stage | {"fair": 0}]}) > 2


@pytest.mark.parametrize("setting", [{"regions": {"unmarked": {"fair": 1.0}}}, {"stages": [{"fair": 0.003}]}])
def test_narrow_rows_that_no_target_holds_stay_narrow(setting: dict[str, Any]) -> None:
    along = np.array([-80, -70, -60, -52, -48, -40, -30, -20, -10, 0, 10, 20, 30, 40]) / 1000

    def wave(rows: NDArray[Any]) -> kata.Geometry:
        sheet: kata.Geometry = surface.subd_cage(
            [[[x, y, 0.01 * np.cos(30 * y)] for x in np.linspace(-0.04, 0.04, 9)] for y in rows]
        )
        return sheet

    target, _ = surface.subd_evaluate(wave(np.linspace(0, 0.04, 9)), level=2)
    laid, _ = surface.subd_fit(wave(along), target, settings={"backend": "cpu", **setting})
    np.testing.assert_allclose(laid.point["position"].reshape(14, 9, 3)[:, 4, 1], along, atol=1e-3)


@pytest.mark.parametrize("width", [0.002, 0.012, 0.02])
@pytest.mark.parametrize("walls", [2, 1])
def test_what_lies_between_two_walls_goes_with_the_faces_beside_it(width: float, walls: int) -> None:
    def strip(z: float, across: float) -> kata.Geometry:
        sides = np.linspace(-across / 2, across / 2, 9)
        sheet: kata.Geometry = surface.subd_cage([[[x, y, z] for x in sides] for y in np.linspace(-0.04, 0.04, 9)])
        return sheet

    # Two narrow strips, one over the other, or one over a wall as wide as the cage.
    target, _ = mesh.combine(low=strip(-0.0025, width if walls == 2 else 0.08), high=strip(0.0015, width))
    cage = strip(0, 0.08)
    laid, report = surface.subd_fit(cage, target, settings={"backend": "cpu"})
    height = laid.point["position"][:, 2]
    assert np.ptp(height) < 2e-4
    assert min(abs(height[0] - 0.0015), abs(height[0] + 0.0025)) < 2e-4
    conflict = report["wall_conflicts"]
    assert conflict["count"] > 0
    assert conflict["between"] == 0
    chosen = target.face["region/high" if height[0] > 0 else "region/low"]
    assert set(conflict["chosen_face_ids"]) <= set(target.face["id"][chosen].tolist())
    assert any("two nearby target walls compete" in warning for warning in report["warnings"])


def test_a_speck_of_another_wall_does_not_hold_the_surface_around_it() -> None:
    near = np.linspace(-0.001, 0.001, 3)
    speck = surface.subd_cage([[[0.04 + x, 0.04 + y, 0.0015] for x in near] for y in near])
    target, _ = mesh.combine(wall=_plane(-0.0025), speck=speck)
    laid, report = surface.subd_fit(_plane(0), target, settings={"backend": "cpu"})
    np.testing.assert_allclose(laid.point["position"][:, 2], -0.0025, atol=1e-4)
    # The report has it, but nobody has to look.
    assert report["wall_conflicts"]["count"] > 0
    assert report["warnings"] == []


@pytest.mark.parametrize("rule", [{}, {"regions": {"unmarked": {"fair": 1.0}}}, {"stages": [{"fair": 0.1}]}])
def test_a_curved_cage_between_two_walls_stays_whole(rule: dict[str, Any]) -> None:
    sides = np.linspace(-0.04, 0.04, 9)

    def bump(z: float) -> kata.Geometry:
        cage: kata.Geometry = surface.subd_cage(
            [[[x, y, z + 0.012 * np.exp(-(x * x + y * y) / 0.015**2)] for x in sides] for y in sides]
        )
        return cage

    low, high = (surface.subd_evaluate(bump(z), level=3)[0] for z in (-0.0025, 0.0015))
    target, _ = mesh.combine(low=low, high=high)
    cage = bump(0)
    laid, report = surface.subd_fit(cage, target, settings={"backend": "cpu", "details": True, **rule})
    np.testing.assert_allclose(laid.point["position"], cage.point["position"], atol=1e-6)
    conflict = report["wall_conflicts"]
    assert conflict["between"] == conflict["count"] > 0
    assert "chosen_face_ids" not in conflict
    assert any("they stay in between" in warning for warning in report["warnings"])


def _ball(n: int, narrow: float = 1) -> kata.Geometry:
    """A cube of n by n faces on each side, blown up to a ball. Below 1 its rows get narrower towards the corners."""
    side = np.stack(np.meshgrid(range(n), range(n), indexing="ij"), axis=-1).reshape(-1, 1, 2)
    quads = side + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    corners = []
    for axis, far in itertools.product(range(3), (False, True)):
        face = np.insert(quads if far else quads[:, ::-1], 0, n if far else 0, axis=2)
        corners.append(np.roll(face, axis, axis=2))
    points, rows = np.unique(np.concatenate(corners).reshape(-1, 3), axis=0, return_inverse=True)
    sides = 2 * points / n - 1
    places = np.tan(np.pi / 4 * np.sign(sides) * np.abs(sides) ** narrow)
    places *= 0.1 / np.linalg.norm(places, axis=1)[:, None]
    return kata.Geometry.polygons(places, rows.ravel().tolist(), 4)


@pytest.mark.parametrize("fair", [1.0, 3.0])
def test_a_point_with_three_edges_lies_smoothly_on_a_smooth_target(fair: float) -> None:
    rule = {"regions": {"unmarked": {"fair": fair}}}
    laid, _ = surface.subd_fit(_ball(16, 0.8), _ball(48), settings={"backend": "cpu", **rule})
    middle, turned = _turned(laid, 3)
    corner = np.linalg.norm(np.abs(middle) - 0.1 / np.sqrt(3), axis=1) < 0.015
    assert turned[corner].max() < 0.25


def _slab(size: tuple[float, float, float], columns: int, rows: int, z: float = 0) -> kata.Geometry:
    """A flat tube in millimetres, open at both ends in y: its front looks along +z and its back along -z."""
    width, height, thick = size
    x = np.linspace(-width / 2, width / 2, columns)
    ring = np.concatenate([np.c_[x, np.full(columns, thick / 2)], np.c_[x[::-1], np.full(columns, -thick / 2)]])
    slab: kata.Geometry = surface.subd_cage(
        [[[a / 1e3, y / 1e3, (b + z) / 1e3] for a, b in ring] for y in np.linspace(-height / 2, height / 2, rows)],
        closed=True,
    )
    return slab


@pytest.mark.parametrize("off", [0, 2, 4, 10])
def test_each_side_of_a_cage_goes_to_its_own_side_of_a_thin_plate(off: float) -> None:
    """From 4 mm on both sides of the cage lie before the plate, so for its back the front of the plate is nearer."""
    columns, rows = 9, 9
    cage = _slab((28, 38, 5), columns, rows, off)
    laid, report = surface.subd_fit(cage, _slab((30, 40, 2), 31, 21), settings={"backend": "cpu"})
    skin = surface.subd_evaluate(laid, level=2)[0].point["position"][: len(laid.point["id"])]
    z = skin.reshape(rows, 2 * columns, 3)[1:-1, :, 2] * 1e3
    np.testing.assert_allclose(z[:, 1 : columns - 1], 1, atol=0.25)
    np.testing.assert_allclose(z[:, columns + 1 : -1], -1, atol=0.25)
    assert report["folded_face_ids"] == []


def test_a_curve_that_slips_to_the_other_side_of_a_thin_plate_lets_go_there() -> None:
    columns, rows = 9, 13
    cage, plate = _slab((30, 40, 3), columns, rows), _slab((30, 40, 2), 31, 21)
    ids = cage.point["id"].reshape(rows, 2 * columns)
    front, back = ids[:, columns - 1], ids[:, columns]

    def edge(side: Callable[[float], float]) -> list[list[float]]:
        return [[0.015, y / 1e3, side(y) / 1e3] for y in np.linspace(-20, 20, 41)]

    slipped = edge(lambda y: 1 if y < 5 else -1 if y > 8 else 1 - 2 * (y - 5) / 3)
    curves = {"front": {"points": slipped, "start": front}, "back": {"points": edge(lambda _: -1), "start": back}}
    settings = {"backend": "cpu", "curves": curves, "tolerance_m": 1e-4}
    laid, report = surface.subd_fit(cage, plate, settings=settings)
    measured = surface.subd_measure(laid, plate, start=cage, settings=settings)
    assert any("slip to the wall" in word for word in measured["warnings"])
    for column in ("fit", "turn"):
        assert not measured["drawing"]["front"].point[column].any()
    skin = surface.subd_evaluate(laid, level=2)[0].point["position"][: len(laid.point["id"])].reshape(rows, -1, 3) * 1e3
    assert skin[:, columns - 1, 2].min() > 0.3
    (word,) = [word for word in report["warnings"] if "slip to the wall" in word]
    assert "front from" in word
    assert "in unmarked" in word
    assert not any("lie off the target" in word for word in report["warnings"])
    assert report["curves"]["front"]["max_m"] < 5e-4
    assert "give that stretch as a curve of its own" in word
    # Where most of it lies there it is followed, and the report asks whether that is meant.
    curves["front"]["points"] = edge(lambda y: 1 if y < -8 else -1)
    _, report = surface.subd_fit(cage, plate, settings={"backend": "cpu", "curves": curves, "tolerance_m": 1e-4})
    (word,) = [word for word in report["warnings"] if "half the length" in word]
    assert "front" in word
    assert "faces away" in word


@pytest.mark.parametrize(
    "rows",
    [
        np.linspace(-20, 20, 13),
        np.r_[np.linspace(-20, -3, 9), 3, 9, 15, 20],
        np.r_[-20, -14, -8, -2, np.linspace(3, 20, 9)],
    ],
)
@pytest.mark.parametrize(("turn", "left_out"), [(-5, False), (5, True)])
def test_how_much_of_a_curve_slips_is_told_by_its_length(rows: NDArray[Any], turn: float, *, left_out: bool) -> None:
    """Not by the rows of the cage, which may be closer on either half."""
    cage = _slab((30, 40, 3), 9, len(rows))
    points = cage.point["position"].reshape(len(rows), -1, 3).copy()
    points[..., 1] = np.array(rows)[:, None] / 1e3
    cage = cage.replace(point={"position": points.reshape(-1, 3)})
    ids = cage.point["id"].reshape(len(rows), -1)
    y = np.linspace(-20, 20, 81)
    front = np.c_[np.full(81, 15), y, np.interp(y, [turn - 1.5, turn + 1.5], [1, -1])] / 1e3
    curves = {"front": {"points": front.tolist(), "start": ids[:, 8]}}
    settings = {"backend": "cpu", "curves": curves, "tolerance_m": 1e-4}
    _, report = surface.subd_fit(cage, _slab((30, 40, 2), 31, 21), settings=settings)
    assert any("slip to the wall" in word for word in report["warnings"]) == left_out
    assert any("half the length" in word for word in report["warnings"]) != left_out


def _flap(degrees: float) -> tuple[NDArray[Any], NDArray[Any]]:
    """The ways along and out of a flap that stands off a wall by an angle, in y and z."""
    along = np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])
    return along, np.array([-along[1], along[0]])


def _along_x(section: list[Any], columns: int, half: float = 20) -> kata.Geometry:
    sheet: kata.Geometry = surface.subd_cage(
        [[[x / 1e3, y / 1e3, z / 1e3] for x in np.linspace(-half, half, columns)] for y, z in section]
    )
    return sheet


@pytest.mark.parametrize("mirror", [False, True])
def test_a_narrow_groove_stays_open_in_the_cage_and_on_the_surface(*, mirror: bool) -> None:
    """A single sheet turns back on itself. The target narrows the gap from 9 mm to 0.2 mm."""

    def groove(half_gap: float, spacing: int) -> kata.Geometry:
        wall = [(half_gap + max(z - 12, 0) / 2, z) for z in range(0, 31, spacing)]
        profile = [(-y, z) for y, z in reversed(wall)] + [(0, -2)] + wall
        return _along_x(profile, 3, half=15)

    start, target = groove(4.5, 5), groove(0.1, 2)
    settings = {"backend": "cpu", "mirror": mirror, "regions": {"unmarked": {"fair": 0.21}}}
    laid, report = surface.subd_fit(start, target, settings=settings)
    assert report["cage_crossings"] == []
    assert report["crossings"] == []
    assert report["folded_face_ids"] == []
    y = laid.point["position"].reshape(15, 3, 3)[:, :, 1]
    assert (y[8:] > y[6::-1]).all()
    skin = surface.subd_evaluate(laid, level=2)[0]
    for sign in (-1, 1):
        hit = mesh.ray_hits(skin, [[0, 0, 0.006]], [[0, sign, 0]])
        assert len(hit["point"]) == 1
        assert 0.00005 < sign * hit["point"][0, 1] < 0.00015


@pytest.mark.parametrize("whole", [False, True])
def test_the_target_lets_go_where_its_pieces_pass_through_each_other(*, whole: bool) -> None:
    """In a small part, as the groove behind an ear of a game that is a piece of its own. Not of a whole flap."""
    along, out = _flap(50)
    flap = [along * k + out * 2 for k in (2, 6, 10)] + [along * 12 + out] + [along * k for k in (10, 7, 4)]
    before, behind = [(y, 0) for y in np.linspace(-80, -3, 20)], [(y, 0) for y in np.linspace(9, 80, 20)]
    cage = _along_x([*before, *flap, (3.2, 0.2), (5, 0), *behind], 13)
    along, out = _flap(8)
    piece = _along_x([along * k + out * 2 for k in (-3, 4, 8, 12)] + [along * k for k in (12, 8, 4, -3)], 21)
    points = piece.point["position"].copy()
    points[:, 2] -= 0.0025 * np.exp(-((points[:, 0] / (0.02 if whole else 0.005)) ** 2))
    target, _ = mesh.combine(wall=_along_x([(-90, 0), (90, 0)], 2, 24), flap=piece.replace(point={"position": points}))
    _, report = surface.subd_fit(cage, target, settings={"backend": "cpu"})
    let_go = [word for word in report["warnings"] if "pieces of the target pass through each other" in word]
    assert len(let_go) == (not whole)
    assert (report["crossings"] == []) == (not whole)
    if not whole:
        assert re.search(r"let go of \d+ faces of unmarked near \(", let_go[0])


def test_pieces_that_pass_through_each_other_elsewhere_change_nothing() -> None:
    """Two layers of cloth lie 5 mm apart here and cross far away."""

    def layer(z: float, width: float, columns: int, lean: float = 0) -> kata.Geometry:
        x = np.linspace(-width / 2, width / 2, columns)
        rows = [[[a / 1e3, y / 1e3, (z + lean * max(a - 40, 0)) / 1e3] for a in x] for y in np.linspace(-15, 15, 5)]
        sheet: kata.Geometry = surface.subd_cage(rows)
        return sheet

    inner = {"backend": "cpu"}
    target, _ = mesh.combine(inner=layer(0, 120, 25), outer=layer(5, 120, 25, -1))
    laid, report = surface.subd_fit(layer(-1.5, 60, 9), target, settings=inner)
    np.testing.assert_allclose(laid.point["position"][:, 2], 0, atol=1e-5)
    assert report["regions"]["unmarked"].get("beside", 0) == 0


@pytest.mark.parametrize("tolerance", [None, 1e-4])
@pytest.mark.parametrize(("thickness", "depth"), [(0.4, 0), (0.6, 0), (1, 0.35), (2.4, 0.25), (0.4, 0.65)])
def test_a_curve_can_slip_between_walls_closer_than_a_cage_row(
    thickness: float, depth: float, tolerance: float | None
) -> None:
    cage = _slab((30, 40, max(1.2, thickness * 1.3)), 9, 13)
    plate = _slab((30, 40, thickness), 31, 21)
    y = np.linspace(-20, 20, 41)
    z = np.interp(y, [5, 8], [thickness / 2, thickness * (depth - 0.5)])
    front = np.c_[np.full_like(y, 15), y, z] / 1e3
    ids = cage.point["id"].reshape(13, -1)
    curves = {"front": {"points": front.tolist(), "start": ids[:, 8]}}
    settings: dict[str, Any] = {"backend": "cpu", "curves": curves}
    if tolerance is not None:
        settings["tolerance_m"] = tolerance
    laid, report = surface.subd_fit(cage, plate, settings=settings)
    assert any("slip to the wall" in word for word in report["warnings"]) == (depth < 0.5)
    skin = surface.subd_evaluate(laid, level=2)[0].point["position"][: ids.size].reshape(13, -1, 3)
    assert skin[:, 8, 2].min() > 0


def test_an_isolated_dip_inside_both_wall_tolerances_keeps_the_guide() -> None:
    cage = _slab((30, 40, 1.2), 9, 13)
    plate = _slab((30, 40, 0.25), 31, 21)
    y = np.linspace(-20, 20, 41)
    z = np.full_like(y, 0.125)
    z[12] = -0.1
    front = np.c_[np.full_like(y, 15), y, z] / 1e3
    curves = {"front": {"points": front.tolist(), "start": cage.point["id"].reshape(13, -1)[:, 8]}}
    _, report = surface.subd_fit(cage, plate, settings={"backend": "cpu", "curves": curves})
    assert not any("slip to the wall" in word for word in report["warnings"])
