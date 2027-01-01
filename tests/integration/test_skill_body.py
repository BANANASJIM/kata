"""The parts of the kata-body skill that the example does not reach: legs under clothes, and a fit that went wrong."""

from dataclasses import dataclass

import numpy as np
import pytest

import kata
from body_arch import neutral_arch, widths
from body_demo import WRIST, someone_else
from body_legs import calf_prior, fair_boundary, leg_pressure, lower_leg, thigh_band
from body_place import center, place
from body_solve import solve
from body_trim import detect_trim
from kata.algorithms import skin, surface
from part_fit import body_library
from pose_branches import moved, vertices, xyz
from pose_inspect import inspect_fit, safe_change
from take_ref import reference

Array = np.ndarray


def leg(bulge: float) -> Array:
    """A calf of 31 rings with 16 points each, 420 mm from ankle to knee."""
    t = np.linspace(0, 1, 31)
    turn = np.arange(16) * np.pi / 8
    radius = (31 + bulge * np.sin(t * np.pi) ** 2)[:, None]
    height = np.broadcast_to(120 + 420 * t[:, None], (31, 16))
    return np.stack([90 + radius * np.cos(turn), height, radius * np.sin(turn)], axis=2).reshape(-1, 3)


def test_loose_trousers_do_not_widen_the_calf() -> None:
    start, wide = leg(10), leg(28)
    ankle = np.arange(16)
    knee = ankle + 30 * 16
    station = lower_leg(wide, knee, ankle)
    assert leg_pressure(np.array([3.0, -2.0, 4.0]), np.array([0.4, 0.6, 1.2])).tolist() == [0, -2, 4]
    hidden = calf_prior(wide, start, knee, ankle, np.zeros(len(wide), bool))
    joints = np.r_[knee, ankle]
    np.testing.assert_allclose(hidden[joints], wide[joints])
    middle = np.isclose(station, 0.5)
    assert np.ptp(hidden[middle, 0]) < 87 < np.ptp(wide[middle, 0])
    seen = station > 0.47
    np.testing.assert_allclose(calf_prior(wide, start, knee, ankle, seen)[seen], wide[seen])


def test_a_hem_leaves_no_step_on_the_thigh() -> None:
    y, z = (a.ravel() for a in np.meshgrid(np.arange(550.0, 1121.0, 5), np.arange(-50.0, 51.0, 5)))
    p = np.stack([125 + 0.04 * y + 4 * (y > 900), y, z], axis=1)
    knee = np.flatnonzero(y == 550)
    band = thigh_band(p, 900.0, knee, y <= 900)
    assert (band[(y > 865) & (y < 935)] > 0.8).all()
    assert not band[(y < 750) | (y > 1050)].any()
    assert not thigh_band(p, 900.0, knee, np.ones(len(p), bool)).any()
    n = np.broadcast_to([1.0, 0.0, 0.0], p.shape)
    fair = fair_boundary(p, n, band, 40.0)
    cut = (z == 0) & (abs(y - 900) < 60)
    assert abs(np.diff(fair[cut, 0], n=2)).max() < 0.2
    other_side = fair_boundary(np.vstack([p, p - [1, 0, 0]]), np.vstack([n, -n]), np.tile(band, 2), 40.0)
    np.testing.assert_allclose(other_side[: len(p)], fair, atol=1e-7)


def gap(half_widths: list[float]) -> tuple[Array, Array]:
    """The inner wall of a left thigh as a strip, 10 mm from row to row, from the top of the gap at 900 mm."""
    y = 900 - np.arange(len(half_widths)) * 10
    p = np.stack([np.repeat(half_widths, 2), np.repeat(y, 2), np.tile([-10.0, 10.0], len(y))], axis=1)
    row = np.arange(0, len(p) - 2, 2)
    return p, np.column_stack([row, row + 2, row + 3, row + 1])


def test_a_gap_swollen_by_shorts_becomes_narrow_again() -> None:
    p, q = gap([0, 11, 15, 15, 13, 12, 10, 10, 11, 13])
    both = np.vstack([p, p * [-1, 1, 1], [78, 877, -31]])
    out = neutral_arch(both, p, q, 900, 560, 1400, measured=np.ones(len(both), bool))
    np.testing.assert_array_equal(out[:, 1:], both[:, 1:])
    np.testing.assert_array_equal(out[-1], both[-1])
    np.testing.assert_allclose(out[: len(p)] * [-1, 1, 1], out[len(p) : -1])
    assert widths(p, q, np.array([880, 830]))[0] == 15
    assert widths(out, q, np.array([880, 830]))[0] < 8


@pytest.mark.parametrize(
    "fine", [[0, 5, 7, 8, 9, 10, 11, 12, 14, 18], [0, 10, 14, 16, 19, 23, 26, 28, 31, 33], [0, 6, 9, 10]]
)
def test_a_good_or_open_gap_stays(fine: list[float]) -> None:
    p, q = gap(fine)
    np.testing.assert_array_equal(neutral_arch(p, p, q, 900, 560, 1400), p)


def test_a_strap_on_the_back_is_clothes() -> None:
    x, y = np.meshgrid(np.arange(-60, 61, 2), np.arange(900, 1271, 10))
    p = np.stack([x, y, np.where(abs(x) < 5, -44.0, -40.0)], axis=-1).reshape(-1, 3)
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.column_stack([i, i + x.shape[1], i + x.shape[1] + 1, i + 1])
    back = kata.Geometry.polygons(p * 0.001, faces.ravel(), 4)
    state = np.full(len(faces), 2, np.uint8)
    state[:3] = [0, 1, 1]
    ref = reference({"part/back": back}, {0: None}, classify=lambda _: state)
    revised, count = detect_trim(ref, 1400)
    assert 0 < count < len(state)
    assert (revised.mesh.face["state"] <= state).all()


def test_a_folded_fit_goes_back_to_a_clean_one() -> None:
    grid = surface.subd_cage([[[x * 0.01, y * 0.01, 0.003 * x * y] for x in range(5)] for y in range(4)])
    p = grid.point["position"].copy()
    p[6] = p[5] * 0.85 + p[0] * 0.15
    bad = grid.replace(point={"position": p})
    assert not inspect_fit(bad)["clean"]
    mended, report = safe_change(grid, bad)
    assert report["local_steps"] or report["reverted"]
    assert inspect_fit(mended)["clean"]
    with pytest.raises(ValueError, match="safe at both levels"):
        safe_change(bad, bad, attempts=0)


@dataclass
class Someone:
    """A bare body to follow, and what a fit needs beside it."""

    skin: kata.Geometry
    start: kata.Geometry
    hand: kata.Geometry
    marks: dict[str, Array]

    def fit(self, parts: dict[str, kata.Geometry]) -> Array:
        """Our torso and limbs on `parts`: the skin, and clothes if there are any. Points of the cage in mm."""
        ref = reference(parts, {"part/skin": None}, limit=dict.fromkeys(set(parts) - {"part/skin"}))
        placed = place(self.start, ref.mesh, self.marks)
        return xyz(solve(placed, ref, self.start, self.marks, self.hand, thickness=1.65)[0])


@pytest.fixture(scope="module")
def someone(tmp_path_factory: pytest.TempPathFactory) -> Someone:
    library = body_library(tmp_path_factory.mktemp("library"))
    model, known = someone_else(library)
    hand = library.get("hand.neutral").content
    frame = reference(model, {0: None}, wrist=WRIST)
    hand = moved(hand, frame.world(hand.point["position"]) * 1000)
    marks = {
        "wrist": center(hand, "hand_cuff.L"),
        "ankle": model["joints"]["ankle"] * 1000,
        "neck": np.array(known["neck"]) * 1000,
        "arch": np.array([0, known["arch"] * 1000, 0]),
    }
    return Someone(model["part/skin"], library.get("body.neutral").content, hand, marks)


def test_chest_and_leg_gap_stay_plain_whatever_the_reference_shows(someone: Someone) -> None:
    p = xyz(someone.skin)
    neck, arch = someone.marks["neck"][1], someone.marks["arch"][1]
    chest = p[np.argmax(np.where((abs(p[:, 0] - 60) < 15) & (p[:, 1] > 0.8 * neck), p[:, 2], -1e9))]
    between = p[np.argmax(np.where((abs(p[:, 0]) < 8) & (abs(p[:, 1] - arch - 25) < 20), p[:, 2], -1e9))]
    bumped = p.copy()
    for at in (chest, chest * [-1, 1, 1], between):
        bumped[:, 2] += 9 * np.exp(-(np.linalg.norm(p - at, axis=1) ** 2) / 12**2) * (p[:, 2] > at[2] - 40)
    assert np.linalg.norm(bumped - p, axis=1).max() > 8
    with_bumps = someone.fit({"part/skin": moved(someone.skin, bumped)})
    assert np.linalg.norm(with_bumps - someone.fit({"part/skin": someone.skin}), axis=1).max() < 1


def test_a_body_under_clothes_keeps_its_shape(someone: Someone) -> None:
    p = xyz(someone.skin)
    faces = vertices(someone.skin)
    n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
    out = np.stack([np.bincount(faces.ravel(), np.repeat(a, 3), minlength=len(p)) for a in n.T], 1)
    out /= np.linalg.norm(out, axis=1)[:, None]
    middle = p[faces].mean(1)
    x, y, arch = abs(middle[:, 0]), middle[:, 1], someone.marks["arch"][1]
    shorts = (y > arch - 130) & (y < arch + 110) & (x < 200)
    top = (y > arch + 260) & (y < arch + 470) & (x < 200)
    hidden = shorts | top | ((y > 230) & (y < 480))

    def part(places: Array, chosen: Array) -> kata.Geometry:
        used, corners = np.unique(chosen, return_inverse=True)
        return kata.Geometry.polygons(places[used] * 0.001, corners.ravel(), 3)

    fitted = someone.fit({"part/skin": part(p, faces[~hidden]), "part/clothes": part(p + 9 * out, faces[hidden])})
    off = skin.closest_points(someone.skin, fitted * 0.001)["distance"] * 1000
    assert np.percentile(off, 50) < 0.5
    assert np.percentile(off, 95) < 8
    assert off.max() < 15
