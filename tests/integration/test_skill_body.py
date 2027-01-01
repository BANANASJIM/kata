"""The parts of the kata-body skill that the example does not reach: legs under clothes, and a fit that went wrong."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from body_arch import neutral_arch, widths
from body_clothed import place_clothed
from body_demo import ANKLE, CUFF, WRIST
from body_legs import calf_prior, fair_boundary, lower_leg, thigh_band
from body_match import fit_body
from body_place import center, marks_of, place
from body_solve import solve
from body_surface import clearance, unevenness, without_rims
from body_trim import detect_trim
from kata.algorithms import mesh, skin, surface
from part_fit import body_library
from pose_branches import moved, vertices, xyz
from pose_inspect import inspect_fit, safe_change
from take_ref import bare_triangles, ease, geometry, reference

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


def test_faces_that_cross_keep_their_ids() -> None:
    """Welded faces have large IDs. Rounded ones would be found nowhere, and the whole fit would be taken back."""
    p = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.2, -1], [0.5, 0.8, -1], [0.5, 0.8, 1], [0.5, 0.2, 1]]
    )
    ids = [7, 2**64 - 3]
    crossed = kata.Geometry.polygons(p * 0.01, np.arange(8), 4, face_ids=ids)
    assert sorted(inspect_fit(crossed)["control"]["crossing"][0]) == ids


def longer_fingers(p: Array) -> Array:
    """Longer fingers, bent a little more towards the palm."""
    beyond = np.maximum(0, p[:, 1] - 70)
    return np.asarray(p * [0.96, 1, 1] + np.stack([0 * beyond, 0.08 * beyond, -(beyond**2) / 900], 1))


def longer_legs(p: Array) -> Array:
    """Longer legs, a narrower waist and a different stance from the side."""
    x, y, _ = p.T
    waist = 0.12 * np.exp(-(((y - 1040) / 80) ** 2)) * ease((180 - abs(x)) / 40)
    sway = 8 * np.sin((y - 200) / 1200 * np.pi)
    return np.stack([x * (1 - waist), y + 110 * ease(y / 760), p[:, 2] + sway], 1)


def someone_else(library: kata.Library) -> tuple[dict[str, Any], dict[str, Any]]:
    """The neutral body with other proportions, as a model with joints, and where its neck and its leg gap are."""
    body, hand, foot = (library.get(f"{k}.neutral").content for k in ("body", "hand", "foot"))
    marks = marks_of(body)
    wrist, ankle = marks["wrist"], marks["ankle"]
    along = wrist - center(body, "elbow.L")
    along /= np.linalg.norm(along)
    thumb = np.cross(along, np.cross([0.0, 0.0, 1.0], along))
    axes = np.stack([thumb, along, np.cross(thumb, along)])
    origin = wrist + CUFF * along

    def in_world(p: Array) -> Array:
        return np.asarray(longer_fingers(p) @ axes + origin)

    cuff = center(foot, "foot_cuff.L")
    stand = (xyz(foot) - cuff * [1, 0, 1]) * [0.94, ankle[1] / cuff[1], 1] + ankle * [1, 0, 1]
    parts = {"body": body, "hand.L": moved(hand, in_world(xyz(hand))), "foot.L": moved(foot, stand)}
    whole, _ = mesh.combine(stitch="body", mirror=True, order=list(parts), **parts)
    smooth, _ = surface.subd_evaluate(whole, level=1)
    skin = bare_triangles(moved(smooth, longer_legs(xyz(smooth))))

    roots = {k: in_world(center(hand, f"{k}_root.L")[None])[0] for k in WRIST[1:]}
    joints = {"wrist": origin, **roots, "ankle": ankle, "toe": ankle + np.array([0, -80, 110])}
    joints |= {k: center(body, f"{k}.L") for k in ("elbow", "knee")}
    joints = {k: longer_legs(p[None])[0] / 1000 for k, p in joints.items()}
    neck, arch = (longer_legs(marks[k][None])[0] / 1000 for k in ("neck", "arch"))
    return {"part/skin": skin, "joints": joints}, {"neck": tuple(neck), "arch": float(arch[1])}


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
        if len(parts) > 1:
            placed = place_clothed(self.start, ref, self.marks, 1.65)
        else:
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
        **{k: model["joints"][k] * 1000 for k in ("elbow", "knee")},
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


def outwards(p: Array, faces: Array) -> Array:
    """The direction out of the surface at each point."""
    n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
    out = np.stack([np.bincount(faces.ravel(), np.repeat(a, 3), minlength=len(p)) for a in n.T], 1)
    return np.asarray(out / np.linalg.norm(out, axis=1)[:, None])


def part(places: Array, chosen: Array) -> kata.Geometry:
    used, corners = np.unique(chosen, return_inverse=True)
    return kata.Geometry.polygons(places[used] * 0.001, corners.ravel(), 3)


def test_a_body_under_clothes_keeps_its_shape(someone: Someone) -> None:
    p = xyz(someone.skin)
    faces = vertices(someone.skin)
    middle = p[faces].mean(1)
    x, y, arch = abs(middle[:, 0]), middle[:, 1], someone.marks["arch"][1]
    shorts = (y > arch - 130) & (y < arch + 110) & (x < 200)
    top = (y > arch + 260) & (y < arch + 470) & (x < 200)
    hidden = shorts | top | ((y > 230) & (y < 480))
    shell = p + 9 * outwards(p, faces)
    fitted = someone.fit({"part/skin": part(p, faces[~hidden]), "part/clothes": part(shell, faces[hidden])})
    off = skin.closest_points(someone.skin, fitted * 0.001)["distance"] * 1000
    assert np.percentile(off, 50) < 0.5
    assert np.percentile(off, 95) < 8
    assert off.max() < 15


def test_a_slim_dressed_body_gets_neither_lumps_nor_the_line_of_a_band(someone: Someone) -> None:
    """Little skin to follow, much slimmer than the start, and a band that cuts into one thigh."""
    faces = vertices(someone.skin)
    whole = xyz(someone.skin)
    neck, arch, wrist = (someone.marks[k] for k in ("neck", "arch", "wrist"))
    slim = Someone(someone.skin, someone.start, someone.hand, someone.marks)
    thin = 7 * np.clip((wrist[0] - 40 - abs(whole[:, 0])) / 60, 0, 1) * np.clip((whole[:, 1] - 250) / 100, 0, 1)
    thin *= np.clip((neck[1] - 30 - whole[:, 1]) / 60, 0, 1)
    p = whole - thin[:, None] * outwards(whole, faces)
    slim.skin = moved(someone.skin, p)
    at = arch[1] - 110
    squeezed = p - 5 * (np.exp(-(((p[:, 1] - at) / 16) ** 2)) * (p[:, 0] > 0))[:, None] * outwards(p, faces)
    middle = p[faces].mean(1)
    x, y = middle[:, 0], middle[:, 1]
    dress = (abs(x) < 130) & (y > arch[1] - 30) & (y < neck[1] - 90)
    band = (abs(y - at) < 12) & (x > 0)
    tights = (y < at - 60) & (y > 230)
    hidden = dress | band | tights
    shell = p + np.where(p[:, 1:2] > at + 20, 6, 2) * outwards(p, faces)
    fitted = slim.fit({"part/skin": part(squeezed, faces[~hidden]), "part/clothes": part(shell, faces[hidden])})
    off = skin.closest_points(slim.skin, fitted * 0.001)["distance"] * 1000
    assert np.percentile(off, 95) < 8
    cage = moved(someone.start, fitted)
    for joint in ("elbow", "knee"):
        assert np.linalg.norm(center(cage, f"{joint}.L") - someone.marks[joint]) < 12
    quads = vertices(cage)
    assert unevenness(fitted, xyz(someone.start), quads, np.ones(len(fitted), bool))["even"]
    thigh = (abs(fitted[:, 1] - at) < 45) & (fitted[:, 0] > 0) & (abs(fitted[:, 0]) < 200)
    assert off[thigh].max() < 1.5


def test_skin_that_ends_halfway_under_a_jacket_leaves_no_ridge(someone: Someone) -> None:
    """The ribs at the back of the sides are wider than those of the start. Above, the model has only the jacket."""
    faces, whole = vertices(someone.skin), xyz(someone.skin)
    top, out = someone.marks["neck"][1], outwards(whole, faces)
    cut = 0.82 * top
    x, y, z = abs(whole[:, 0]), whole[:, 1], whole[:, 2]
    sideways = np.clip((out[:, 0] * np.sign(whole[:, 0]) - 0.55) / 0.25, 0, 1) * np.clip((130 - x) / 15, 0, 1)
    wider = 18 * np.exp(-(((y - cut) / 60) ** 2)) * sideways * (z < 10)
    p = whole + wider[:, None] * out
    middle = p[faces].mean(1)
    trunk = (abs(middle[:, 0]) < 135) & (middle[:, 1] > 0.74 * top)
    bare = ~trunk | (middle[:, 1] < cut)
    jacket = p + 6 * outwards(p, faces)
    fitted = someone.fit({"part/skin": part(p, faces[bare]), "part/clothes": part(jacket, faces[trunk])})
    chest = (fitted[:, 1] > 0.7 * top) & (abs(fitted[:, 0]) < 140)
    told = unevenness(fitted, xyz(someone.start), vertices(someone.start), chest)
    assert told["even"], told


def test_a_lump_in_a_clean_surface_is_told(someone: Someone) -> None:
    p, quads = xyz(someone.start), vertices(someone.start)
    everywhere = np.ones(len(p), bool)
    assert unevenness(p * [0.9, 1.05, 0.9], p, quads, everywhere)["even"]
    back = p[np.argmin(np.where((abs(p[:, 0]) < 40) & (abs(p[:, 1] - 1100) < 20), p[:, 2], 1e9))]
    lump = p + 25 * np.exp(-(((p - back) ** 2).sum(1)) / 30**2)[:, None] * [0, 0, -1]
    assert inspect_fit(moved(someone.start, lump))["clean"]
    told = unevenness(lump, p, quads, everywhere)
    assert not told["even"]
    assert np.linalg.norm(np.array(told["bulge_at_mm"]) - back) < 40
    assert unevenness(lump, p, quads, p[:, 2] > 0)["even"]


def test_a_hem_presses_on_nothing() -> None:
    grid = surface.subd_cage([[[x, y, 0] for x in range(6)] for y in range(5)])
    assert len(without_rims(grid).face["id"]) == 3 * 2
    strap = without_rims(surface.subd_cage([[[x, y, 0] for x in range(6)] for y in range(2)]))
    assert np.isnan(clearance(strap, np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]))).all()


def test_a_dressed_body_from_start_to_recipe(tmp_path: Path) -> None:
    """Gloves and shoes hide hands and feet, so those keep their neutral pose and take no time."""
    library = body_library(tmp_path / "library")
    model, known = someone_else(library)
    p, faces = xyz(model["part/skin"]), vertices(model["part/skin"])
    height = p[faces].mean(1)[:, 1] / known["neck"][1] / 1000
    dress = (height > 0.5) & (height < 0.9) & (abs(p[faces].mean(1)[:, 0]) < 140)
    model |= {"part/skin": part(p, faces[~dress]), "part/clothes": part(p + 5 * outwards(p, faces), faces[dress])}
    settings: dict[str, Any] = known | {
        "hand": ("hand.neutral", reference(model, limit={"part/skin": None}, wrist=WRIST)),
        "foot": ("foot.neutral", reference(model, limit={"part/skin": None}, ankle=ANKLE)),
    }
    ref = reference(model, {"part/skin": None}, limit={"part/clothes": None})
    with pytest.raises(ValueError, match="elbow and knee"):
        fit_body(ref, library, **settings)
    body, report = fit_body(ref, library, **settings, elbow="elbow", knee="knee")
    checks = report["surface_checks"]
    assert report["clean"]
    assert checks["hidden_shape"]["even"]
    assert not checks["rollback"]["reverted"]
    assert max(checks["elbow_off_mm"], checks["knee_off_mm"]) < 10
    seen = report["regions"]["measured"]
    off = skin.closest_points(model["part/skin"], xyz(geometry(body, "body/skin"))[seen] * 0.001)["distance"] * 1000
    assert np.percentile(off, 95) < 2
