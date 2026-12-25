"""Every shape that once turned a layer of strips inside out, and which side is its outer one.

Whatever tells the outer side has to pass all of them.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import mesh, surface

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import NDArray

    Points = NDArray[np.float64]
    Lines = dict[str, Any]
    Wanted = Callable[[Points], Points]

MIDDLE = np.array([0.0, 0.1, -0.03])
SKULL = np.array([0.092, 0.112, 0.092])


def ellipsoid(middle: Sequence[float], radii: Sequence[float], *, down_to: float = math.pi) -> Geometry:
    """An ellipsoid, open below the polar angle `down_to`."""
    rows, columns = 24, 32
    polar = np.linspace(0.02, down_to, rows)
    turns = np.arange(columns) * 2 * np.pi / columns
    points = [
        np.add(middle, np.multiply(radii, [math.sin(t) * math.sin(a), math.cos(t), math.sin(t) * math.cos(a)]))
        for t in polar
        for a in turns
    ]
    quads = [
        [r * columns + c, (r + 1) * columns + c, (r + 1) * columns + (c + 1) % columns, r * columns + (c + 1) % columns]
        for r in range(rows - 1)
        for c in range(columns)
    ]
    return Geometry.polygons(points, np.ravel(quads), 4)


@functools.cache
def head() -> Geometry:
    """A head without a neck."""
    return ellipsoid(MIDDLE.tolist(), SKULL.tolist(), down_to=2.6)


@functools.cache
def figure() -> Geometry:
    parts = {
        "head": head(),
        "neck": ellipsoid((0, -0.03, -0.035), (0.045, 0.09, 0.045)),
        "trunk": ellipsoid((0, -0.4, -0.03), (0.16, 0.33, 0.1)),
        "left": ellipsoid((0.17, -0.35, -0.03), (0.04, 0.27, 0.045)),
        "right": ellipsoid((-0.17, -0.35, -0.03), (0.04, 0.27, 0.045)),
    }
    whole: Geometry = mesh.combine(**parts, tag_parts=False)[0]
    return whole


def on_head(turn: float, down: float, larger: float = 1.08) -> list[float]:
    """A place on the head, by its angle from the front and from the top in radians, a little off the skin."""
    way = [math.sin(down) * math.sin(turn), math.cos(down), math.sin(down) * math.cos(turn)]
    return [float(x) for x in MIDDLE + larger * SKULL * way]


def fan(start: float, end: float, count: int, line: Callable[[float], list[list[float]]]) -> Lines:
    return {f"l{k}": line(math.radians(a)) for k, a in enumerate(np.linspace(start, end, count))}


def back(  # noqa: PLR0913
    start: float, end: float, *, count: int = 9, top: float = 0.35, larger: float = 1.08, flare: float = 1
) -> Lines:
    """Hair from the crown down over the head and far below it."""

    def line(turn: float) -> list[list[float]]:
        on = [on_head(turn, t, larger) for t in (top, 0.7, 1.1, 1.5)]
        x, _, z = on[-1]
        out = [1 + flare * 0.3 * k for k in (1, 2, 3)]
        return on + [[x * w, y, -0.03 + (z + 0.03) * w] for w, y in zip(out, (-0.05, -0.2, -0.4), strict=True)]

    return fan(start, end, count, line)


def on_skin(start: float, end: float, *, above: float = 0, count: int = 7) -> Lines:
    """Lines on the skin itself, or `above` it."""
    larger = 1 + above / 0.092
    return fan(start, end, count, lambda turn: [on_head(turn, t, larger) for t in (0.1, 0.5, 0.9, 1.3)])


def fringe(arc: float, *, flick: float = 0, dip: float = 0) -> Lines:
    def line(turn: float) -> list[list[float]]:
        points = [on_head(turn, t, 1.05) for t in (0.3, 0.7, 1.1, 1.35)]
        points[-1] = [points[-1][0] * (1 + flick), points[-1][1], points[-1][2] * (1 + flick)]
        return [[x, y, z - dip * math.exp(-((math.degrees(turn) / 12) ** 2))] for x, y, z in points]

    return fan(-arc / 2, arc / 2, 13, line)


def plan(
    path: Iterable[Sequence[float]], heights: Sequence[float] = (0.12, 0.02, -0.1, -0.25), count: int = 14
) -> Lines:
    """A section seen from above, hung down."""
    points = np.array(list(path), dtype=float)
    reached = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    even = np.linspace(0, reached[-1], count)
    section = np.stack([np.interp(even, reached, points[:, k]) for k in (0, 1)], axis=1)
    return {f"l{k}": [[x, y, z] for y in heights] for k, (x, z) in enumerate(section.tolist())}


def arc(x: float, z: float, radius: float, start: float, end: float) -> list[list[float]]:
    turns = np.radians(np.linspace(start, end, 12))
    return [[x + radius * math.sin(a), z + radius * math.cos(a)] for a in turns]


def tube(path: Sequence[Sequence[float]], radii: Sequence[float]) -> Lines:
    """Closed rings along a path."""
    along = np.gradient(np.array(path, dtype=float), axis=0)
    rings: Lines = {}
    for k, (middle, way, radius) in enumerate(zip(path, along, radii, strict=True)):
        side = np.array([1.0, 0, 0])
        up = np.cross(side, way / np.linalg.norm(way))
        turns = np.arange(8) * np.pi / 4
        points = {
            str(i): (np.add(middle, radius * (math.sin(a) * side + math.cos(a) * up))).tolist()
            for i, a in enumerate(turns)
        }
        rings[f"r{k}"] = {"order": list(points), "controls": points, "closed": True}
    return rings


def wound(start: float, end: float, *, bottom: tuple[float, float], bent_back: bool) -> Lines:
    """Hair round the head whose lower end is a tighter arc, on the same side or bent the other way."""

    def line(share: float) -> list[list[float]]:
        points = []
        for y, low in ((0.13, 0), (0.05, 0.3), (-0.05, 0.6), (-0.2, 0.85), (-0.4, 1)):
            upper, lower = share * math.radians(start), share * math.radians(end)
            a = [0.1 * math.sin(upper), 0.1 - 0.1 * math.cos(upper)]
            b = [bottom[0] * math.sin(lower), (bottom[0] - bottom[0] * math.cos(lower)) * (-1 if bent_back else 1)]
            points.append([a[0] * (1 - low) + b[0] * low, y, -0.135 + a[1] * (1 - low) + b[1] * low])
        return points

    return {f"l{k}": line(share) for k, share in enumerate(np.linspace(-0.5, 0.5, 9))}


def around(points: Points) -> Points:
    out: Points = (points - MIDDLE) * [1, 0, 1]
    return out


def from_head(points: Points) -> Points:
    out: Points = points - MIDDLE
    return out


def way(x: float, y: float, z: float) -> Wanted:
    return lambda points: np.broadcast_to(np.array([x, y, z], dtype=float), points.shape)


def from_axis(x: float, z: float) -> Wanted:
    return lambda points: (points - [x, 0, z]) * [1, 0, 1]


def from_bent_axis(x: float, z: float) -> Wanted:
    """Away from the middle of a tail that goes out from the head and down."""

    def wanted(points: Points) -> Points:
        depth = np.interp(points[:, 1], [-0.28, -0.12, 0.12, 0.155], [z - 0.03, z - 0.02, z - 0.03, z])
        out: Points = points - np.stack([np.full(len(points), x), points[:, 1], depth], axis=1)
        return out

    return wanted


BACK, FRONT, LEFT, UP = way(0, 0, -1), way(0, 0, 1), way(1, 0, 0), way(0, 1, 0)


class Case(NamedTuple):
    name: str
    lines: Lines
    wanted: Wanted
    # What the hair hangs on: a head alone tells enough, or it takes the whole figure.
    alone: bool = True
    # Whether it may say that it guesses.
    unclear: bool = False


CASES = [
    *(
        Case(f"back, {span} degrees round", back(180 - span / 2, 180 + span / 2), around)
        for span in (60, 140, 146, 220, 320)
    ),
    *(
        Case(f"whorl, {span} degrees round", back(180 - span / 2, 180 + span / 2, top=0.02), around)
        for span in (90, 200, 300)
    ),
    *(Case(f"flaring by {flare}", back(80, 280, flare=flare), around) for flare in (-1.2, -0.8, 3)),
    *(Case(f"side, {larger} times the head", back(60, 120, larger=larger), around) for larger in (1.0, 1.08, 1.2)),
    Case("bob", {name: line[:5] for name, line in back(110, 250).items()}, around),
    *(Case(f"fringe, {span} degrees round", fringe(span), from_head) for span in (40, 90, 160, 200)),
    Case("fringe that flicks out", fringe(130, flick=0.35), from_head),
    *(Case(f"fringe with a parting {dip} deep", fringe(130, dip=dip), from_head) for dip in (0.01, 0.03, 0.05)),
    *(
        Case(
            f"on the skin, {above * 1000:g} mm above, {span[0]} to {span[1]}, {count} lines",
            on_skin(*span, above=above, count=count),
            from_head,
        )
        for above in (0.004, 0, -0.001, -0.006, -0.015)
        for span in ((110, 250), (60, 120), (-60, 60), (70, 290))
        for count in (3, 7)
    ),
    Case(
        "swept from ear to ear",
        fan(
            -90,
            90,
            7,
            lambda a: [
                [0.1 * math.sin(a), 0.1 + 0.118 * math.cos(a) * f, z]
                for z, f in ((0.05, 0.8), (0, 1), (-0.05, 1), (-0.1, 0.85), (-0.13, 0.6))
            ],
        ),
        from_head,
    ),
    Case(
        "lines that run level round the head",
        {
            f"l{k}": [on_head(math.radians(a), t) for a in np.linspace(10, 170, 7)]
            for k, t in enumerate(np.linspace(0.4, 1.9, 6))
        },
        from_head,
    ),
    *(
        Case(
            f"flat behind, one edge turned out by {turn}",
            plan([[-0.06, -0.135], [-0.02, -0.135], *arc(0.02, -0.155, 0.02, 0, turn)]),
            BACK,
            unclear=turn > 120,
        )
        for turn in (60, 120, 170)
    ),
    *(
        Case(
            f"flat behind, both edges turned out by {turn}",
            plan(
                [*([-x, z] for x, z in reversed(arc(0.03, -0.155, 0.02, 0, turn))), *arc(0.03, -0.155, 0.02, 0, turn)],
                count=15,
            ),
            BACK,
            unclear=turn > 80,
        )
        for turn in (45, 75, 90)
    ),
    *(
        Case(
            f"waves {high * 1000:g} mm high, {waves} of them",
            plan(
                (
                    [x, -0.145 - high * math.sin(waves * 2 * math.pi * (x + 0.07) / 0.14)]
                    for x in np.linspace(-0.07, 0.07, 40)
                ),
                count=17,
            ),
            BACK,
        )
        for high in (0.005, 0.02)
        for waves in (1, 1.5, 2.5)
    ),
    Case("a tie at the end", wound(60, 340, bottom=(0.03, 0), bent_back=False), BACK),
    Case("an end that bends the other way", wound(60, 160, bottom=(0.06, 0), bent_back=True), BACK, unclear=True),
    Case("an end that winds the other way", wound(60, 340, bottom=(0.05, 0), bent_back=True), BACK, unclear=True),
    *(
        Case(
            f"tail {name}",
            tube(
                [[x, 0.15, z + 0.03], [x, 0.155, z], [x, 0.12, z - 0.03], [x, -0.12, z - 0.02], [x, -0.28, z - 0.03]],
                (0.012, 0.026, 0.036, 0.036, 0.016),
            ),
            from_bent_axis(x, z),
        )
        for name, x, z in (("behind", 0, -0.14), ("further behind", 0, -0.2), ("beside", 0.13, -0.03))
    ),
    *(
        Case(
            f"half a tail, {span} round, towards {name}",
            plan(arc(0, -0.15, 0.035, face - span / 2, face + span / 2), heights=(0.1, 0, -0.1, -0.4), count=9),
            from_axis(0, -0.15),
            unclear=span < 300 and face == 0,
        )
        for span in (240, 300, 340)
        for name, face in (("the head", 0), ("the side", 90), ("the back", 180))
    ),
    Case(
        "half a tail that shows its hollow",
        plan(arc(0, -0.16, 0.03, -55, 55), heights=(0.15, 0.1, 0.05), count=7),
        BACK,
        unclear=True,
    ),
    Case(
        "cap",
        {f"l{k}": [[-0.08, 0.18, z], [0, 0.23, z], [0.08, 0.18, z]] for k, z in enumerate((0.03, -0.02, -0.07))},
        UP,
    ),
    Case(
        "curtain that swings out behind",
        {f"l{k}": [[x, 0.1, -0.14], [x, -0.05, -0.13], [x, -0.2, -0.2]] for k, x in enumerate((-0.06, 0, 0.06))},
        BACK,
    ),
    Case("side lock", {f"l{k}": [[0.1, y, z] for y in (0.1, 0, -0.1)] for k, z in enumerate((0.06, 0.03, 0))}, LEFT),
    Case(
        "strand before the chest",
        {f"l{k}": [[x, -0.02, 0.09], [x, -0.2, 0.1], [x, -0.4, 0.12]] for k, x in enumerate((0.03, 0.05, 0.07))},
        FRONT,
        alone=False,
    ),
    Case(
        "strand over the shoulder",
        {
            f"l{k}": [
                [0.1 + d * 0.4, 0.08, d - 0.02],
                [0.11 + d * 0.4, 0, d],
                [0.12 + d, -0.06, 0.05],
                [0.09 + d, -0.13, 0.11],
                [0.08 + d, -0.3, 0.13],
            ]
            for k, d in enumerate((-0.025, 0, 0.025))
        },
        lambda points: np.where(points[:, 1:2] < -0.09, [[0.0, 0, 1]], [[1.0, 0, 0]]),
        alone=False,
    ),
    Case(
        "skirt", tube([[0, -0.45, -0.03], [0, -0.6, -0.03], [0, -0.9, -0.03]], (0.17, 0.24, 0.35)), around, alone=False
    ),
    Case(
        "wrap round the hips",
        fan(
            -120,
            120,
            13,
            lambda a: [
                [r * math.sin(a), y, -0.03 + r * math.cos(a)] for r, y in ((0.17, -0.45), (0.2, -0.6), (0.23, -0.75))
            ],
        ),
        around,
        alone=False,
    ),
    Case(
        "shawl",
        fan(
            0,
            360,
            17,
            lambda a: [
                [r * 1.5 * math.sin(a), y, -0.03 + r * math.cos(a)]
                for r, y in ((0.06, -0.06), (0.11, -0.1), (0.15, -0.2), (0.16, -0.3))
            ],
        ),
        lambda points: points - [0, -0.3, -0.03],
        alone=False,
    ),
]


def hung(lines: Lines) -> Geometry:
    out: Geometry = surface.surface_loft(lines, list(lines), columns=16, rows=4)[0]
    return out


def turned_out(case: Case, body: Geometry | None, *, lift_m: float = 0) -> tuple[float, dict[str, Any]]:
    """How far the strips look where they should, from -1 to 1."""
    curves, report = surface.surface_grid_curves(hung(case.lines), strips=4, body=body, lift_m=lift_m)
    at, normal = (curves.point[key].astype(float) for key in ("position", "curve_normal"))
    wanted = case.wanted(at)
    wanted = wanted / (np.linalg.norm(wanted, axis=1)[:, None] + 1e-12)
    return float(np.sum(normal * wanted, axis=1).mean()), report


def layer_over(larger: float, opening: float, *, long: bool = False) -> Geometry:
    """A single sheet round the figure, open in front by twice `opening` degrees: a hood, or a cloak if `long`."""
    lines = back(opening, 360 - opening, count=17, top=0.02, larger=larger)
    if long:
        lines = {name: line[3:] for name, line in lines.items()}
    sheet = hung(lines)
    return Geometry.polygons(sheet.point["position"], sheet.corner["point"], sheet.face["size"])


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@pytest.mark.parametrize("backward", [False, True])
def test_strips_face_out(case: Case, *, backward: bool) -> None:
    if backward and "tail" not in case.name and case.name != "skirt":
        case = case._replace(lines=dict(reversed(case.lines.items())))
    for body in (head(), figure()) if case.alone else (figure(),):
        out, report = turned_out(case, body)
        guessed = any("guess" in warning for warning in report["warnings"])
        assert case.unclear or not guessed
        assert out > 0 or guessed


CLOTHES = {
    "tight hood": layer_over(1.12, 40),
    "wide hood": layer_over(1.4, 70),
    "open hood": layer_over(1.25, 110),
    "cloak": layer_over(1.3, 80, long=True),
    "wide cloak": layer_over(1.7, 60, long=True),
}


@pytest.mark.parametrize("over", CLOTHES.values(), ids=list(CLOTHES))
def test_what_lies_over_the_hair_does_not_turn_it(over: Geometry) -> None:
    dressed, _ = mesh.combine(figure=figure(), over=over, tag_parts=False)
    names = {"back, 140 degrees round", "side, 1.08 times the head", "bob", "fringe, 90 degrees round", "side lock"}
    under = [case for case in CASES if case.name in names]
    assert len(under) == len(names)
    for case in under:
        out, report = turned_out(case, dressed)
        assert out > 0, case.name
        assert report["warnings"] == [], case.name


@pytest.mark.parametrize(
    "case", [case for case in CASES if case.name.startswith("on the skin")], ids=lambda case: case.name
)
def test_lifting_a_layer_off_the_skin_takes_it_out_of_the_body(case: Case) -> None:
    _, flat = turned_out(case, head())
    _, lifted = turned_out(case, head(), lift_m=0.01)
    assert lifted["outer"]["from_body_m"] > flat["outer"]["from_body_m"] + 0.005
    assert flat["outer"]["away_from_body"] > 0.5


def test_the_report_says_where_a_layer_faces() -> None:
    def outer(name: str, body: Geometry | None) -> dict[str, Any]:
        case = next(case for case in CASES if case.name == name)
        found: dict[str, Any] = turned_out(case, body)[1]["outer"]
        return found

    assert outer("curtain that swings out behind", figure())["faces"] == "back"
    assert outer("side lock", figure())["faces"] == "left"
    assert outer("cap", figure())["faces"] == "up"
    assert outer("tail behind", figure())["faces"] == "all round"
    assert outer("fringe, 40 degrees round", figure())["faces"].startswith("front")
    assert set(outer("side lock", None)) == {"faces"}
    # 1.08 times a head that is 92 mm deep there, up to the ear.
    near = outer("fringe, 90 degrees round", figure())
    assert near["from_body_m"] == pytest.approx(0.0045, abs=0.0015)
    assert near["away_from_body"] > 0.9
    # Whichever way its lines run.
    backward = next(case for case in CASES if case.name == "side lock")
    backward = backward._replace(lines=dict(reversed(backward.lines.items())))
    _, report = turned_out(backward, figure())
    assert report["outer"]["faces"] == "left"
    assert report["outer"]["away_from_body"] == pytest.approx(outer("side lock", figure())["away_from_body"], rel=1e-4)


def test_a_point_settles_the_outer_side() -> None:
    hollow = next(case for case in CASES if case.name == "half a tail that shows its hollow")
    for body in (None, head()):
        for point, side in (([0, 0.1, -0.16], 1), ([0, 0.1, -0.03], -1)):
            curves, report = surface.surface_grid_curves(hung(hollow.lines), strips=4, body=body, away_from=point)
            assert np.sign(curves.point["curve_normal"][:, 2]).mean() == side
            assert report["outer"]["faces"] == ("front" if side > 0 else "back")
            if body is None or side < 0:
                assert report["warnings"] == []
            else:
                assert "the strips face the body, front, as `away_from` says" in report["warnings"][0]
    # Behind the hair instead of in the head, or in millimetres.
    long = next(case for case in CASES if case.name == "back, 140 degrees round")
    for behind in ([0, 0.1, -0.5], [0, 100.0, -500.0]):
        _, report = surface.surface_grid_curves(hung(long.lines), strips=4, body=head(), away_from=behind)
        assert "or not be in metres" in report["warnings"][0]
    _, report = surface.surface_grid_curves(hung(hollow.lines), strips=4, away_from=[5, 0.1, -0.14])
    assert "`away_from` lies beside the layer" in report["warnings"][0]
    with pytest.raises(ValueError, match="away_from: no effect without `strips`"):
        surface.surface_grid_curves(hung(hollow.lines), away_from=[0, 0, 0])
