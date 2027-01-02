"""Named strips of a surface, and the cards swept along them."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import hair, mesh, surface

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import ArrayLike, NDArray

    from kata import Geometry

RADIUS, HEIGHT = 0.1, 0.2


def arc_lines(angles: tuple[float, ...] = (-60, -30, 0, 30, 60)) -> dict[str, list[list[float]]]:
    """Vertical lines on a cylinder, top to bottom, named by their angle from +z."""
    return {
        str(deg): [
            [RADIUS * math.sin(math.radians(deg)), HEIGHT * (1 - k / 4), RADIUS * math.cos(math.radians(deg))]
            for k in range(5)
        ]
        for deg in angles
    }


def arc_shell(*, columns: int = 4, rows: int = 6, angles: tuple[float, ...] = (-60, -30, 0, 30, 60)) -> Geometry:
    lines = arc_lines(angles)
    shell: Geometry = surface.surface_loft(lines, list(lines), columns=columns, rows=rows)[0]
    return shell


def geometry(c: kata.Character, slot: str) -> Geometry:
    found = c[slot]
    assert isinstance(found, kata.Geometry)
    return found


def radial(points: NDArray[Any]) -> NDArray[Any]:
    out: NDArray[Any] = points * [1, 0, 1] / np.linalg.norm(points[:, [0, 2]], axis=1)[:, None]
    return out


def curve_points(curves: Geometry, name: str) -> NDArray[Any]:
    """Rows of one strip, root to tip."""
    edges = curves.edge["point"][curves.edge[f"region/{name}"]]
    rows: NDArray[Any] = np.r_[edges[0, 0], edges[:, 1]]
    return rows


def rims(curves: Geometry, name: str) -> tuple[NDArray[Any], NDArray[Any]]:
    """Left and right rim of a strip as seen from outside with its root on top."""
    rows = curve_points(curves, name)
    at, normal = (curves.point[key][rows].astype(float) for key in ("position", "curve_normal"))
    along = np.gradient(at, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    twist = np.radians(curves.point["curve_twist"][rows])[:, None]
    right = np.cross(normal, along) * np.cos(twist) + normal * np.sin(twist)
    half = curves.point["curve_width"][rows, None] / 2
    return at - right * half, at + right * half


def natural_thickness(width: ArrayLike) -> NDArray[Any]:
    """What mature game hair measures: 6 mm at 10 mm, 14 at 30, 30 at 80."""
    return 0.22 * np.asarray(width, dtype=float) ** 0.8


def fullness(share: ArrayLike) -> NDArray[Any]:
    """How thick a lock is along its length, as a share of its thickness: thin at the root, blade-like at the tip."""
    t = np.asarray(share, dtype=float)
    rise, fall = (np.clip(x, 0, 1) for x in (t / 0.4, (t - 0.5) / 0.5))
    smooth = [x * x * (3 - 2 * x) for x in (rise, fall)]
    return (0.25 + 0.75 * smooth[0]) * (1 - 0.6 * smooth[1])


def test_a_strip_lies_on_the_surface_with_its_width_and_faces_out() -> None:
    curves, report = surface.surface_grid_curves(
        arc_shell(), strips={"lock": {"across": [1, 2], "tip": [2, 0.8], "root": 0}}
    )
    at = curves.point["position"]
    assert report["lines"] == ["-60", "-30", "0", "30", "60"]
    np.testing.assert_allclose(np.linalg.norm(at[:, [0, 2]], axis=1), RADIUS, atol=3e-4)
    np.testing.assert_allclose(np.einsum("ij,ij->i", curves.point["curve_normal"], radial(at)), 1, atol=2e-3)
    # From the middle of the strip's own lines straight down to the third line, 80 % of the way.
    angle = np.degrees(np.arctan2(at[:, 0], at[:, 2]))
    assert angle[0] == pytest.approx(-15, abs=0.2)
    assert angle[-1] == pytest.approx(0, abs=0.2)
    assert at[0, 1] == pytest.approx(HEIGHT, abs=1e-6)
    assert at[-1, 1] == pytest.approx(0.2 * HEIGHT, abs=1e-5)
    slope = np.diff(angle) / -np.diff(at[:, 1])
    assert np.all(np.diff(slope) > 0), "the strip bends more and more towards its tip"
    chord = 2 * RADIUS * math.sin(math.radians(15))
    assert curves.point["curve_width"][0] == pytest.approx(chord, rel=0.01)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(at, axis=0), axis=1))]
    full = natural_thickness(curves.point["curve_width"]) * fullness(along / along[-1])
    np.testing.assert_allclose(curves.point["curve_thickness"], full, rtol=0.03)
    assert report["warnings"] == []


def test_strips_do_not_depend_on_the_grid_or_the_order_of_the_sections() -> None:
    strips: Any = {"lock": {"across": [1.2, 2.1], "tip": [2.6, 0.9], "curl_deg": 40}}
    fine, _ = surface.surface_grid_curves(arc_shell(), strips=strips)
    coarse, _ = surface.surface_grid_curves(arc_shell(columns=3, rows=3), strips=strips)
    smooth, report = surface.surface_grid_curves(surface.subd_evaluate(arc_shell(), level=1)[0], strips=strips)
    assert report["lines"] == ["-60", "-30", "0", "30", "60"]
    lines = arc_lines()
    uneven, _ = surface.surface_grid_curves(
        surface.surface_loft(
            lines, list(lines), columns=[0, 0.05, 0.1, 0.2, 0.45, 1], rows=[0, 0.25, 0.3, 0.5, 0.55, 0.6, 0.75, 1]
        )[0],
        strips=strips,
    )
    for other in (coarse, smooth, uneven):
        np.testing.assert_allclose(other.point["position"], fine.point["position"], atol=6e-4)

    # The other way round the faces of the surface point inward. The strips do not.
    back = arc_shell(angles=(60, 30, 0, -30, -60))
    assert np.mean(np.sum(back.corner["normal"] * radial(back.point["position"][back.corner["point"]]), axis=1)) < 0
    flipped, _ = surface.surface_grid_curves(
        back, strips={"lock": {**strips["lock"], "across": [1.9, 2.8], "tip": [1.4, 0.9]}}
    )
    np.testing.assert_allclose(flipped.point["position"], fine.point["position"], atol=1e-5)
    np.testing.assert_allclose(flipped.point["curve_normal"], fine.point["curve_normal"], atol=1e-4)


@pytest.mark.parametrize("angles", [(-60, -30, 0, 30, 60), (60, 30, 0, -30, -60)])
def test_overlapping_strips_lie_like_tiles_with_the_middle_on_top(angles: tuple[float, ...]) -> None:
    shell = arc_shell(angles=angles)
    strips: Any = {f"s{k}": {"across": [k * 0.8 - 0.1, k * 0.8 + 0.9]} for k in range(5)}
    curves, _ = surface.surface_grid_curves(shell, strips=strips, tilt_deg=10)
    row = 10

    def height(name: str, *, towards_middle: bool) -> float:
        left, right = rims(curves, name)
        inner = np.linalg.norm(left[row, [0, 2]]), np.linalg.norm(right[row, [0, 2]])
        nearer = int(abs(right[row, 0]) < abs(left[row, 0]))
        return float(inner[nearer if towards_middle else 1 - nearer])

    for outer, inner in (("s0", "s1"), ("s1", "s2"), ("s4", "s3"), ("s3", "s2")):
        assert height(inner, towards_middle=False) > height(outer, towards_middle=True) + 1e-3
    assert np.all(curves.point["curve_twist"][curve_points(curves, "s2")] == 0)

    twist = curves.point["curve_twist"][curve_points(curves, "s0")]
    assert abs(twist[0]) < 0.5, "locks share one parting, so the lean grows below it"
    assert abs(twist[-1]) == pytest.approx(10, abs=1e-3)

    apart, _ = surface.surface_grid_curves(shell, strips=5, tilt_deg=10)
    assert np.all(apart.point["curve_twist"] == 0), "strips side by side stay flush"


def test_strips_go_on_past_the_seam_of_a_closed_surface() -> None:
    skirt, _ = surface.surface_loft(
        {"waist": ring(0.1, 1), "hem": ring(0.2, 0.7)}, ["waist", "hem"], columns=32, rows=6
    )
    pleats: Any = {f"p{k}": {"across": [k / 8, (k + 1.5) / 8]} for k in range(8)}
    curves, report = surface.surface_grid_curves(skirt, strips=pleats)
    assert report["warnings"] == []
    assert report["lines"] == ["seam"]
    at = curves.point["position"].reshape(8, -1, 3)
    np.testing.assert_allclose(at[:, -1, 1], 0.7, atol=1e-5)
    quarter = np.array(
        [
            [math.cos(math.pi / 4), 0, math.sin(math.pi / 4)],
            [0, 1, 0],
            [-math.sin(math.pi / 4), 0, math.cos(math.pi / 4)],
        ]
    )
    np.testing.assert_allclose(at[1:], at[:-1] @ quarter.T, atol=2e-3)
    width = curves.point["curve_width"].reshape(8, -1)
    np.testing.assert_allclose(width[1:], width[:-1], rtol=0.02)
    # Each pleat lies on the one that follows, whichever way the rings run round.
    ahead, behind = rims(curves, "p1")
    assert np.linalg.norm(behind[-1, [0, 2]]) > np.linalg.norm(ahead[-1, [0, 2]]) + 0.01
    backward = [{**r, "order": [r["order"][0], *reversed(r["order"][1:])]} for r in (ring(0.1, 1), ring(0.2, 0.7))]
    other, _ = surface.surface_loft(
        dict(zip(("waist", "hem"), backward, strict=True)), ["waist", "hem"], columns=32, rows=6
    )
    mirrored, _ = surface.surface_grid_curves(other, strips=pleats)
    np.testing.assert_allclose(mirrored.point["position"] * [-1, 1, 1], curves.point["position"], atol=1e-5)
    np.testing.assert_allclose(mirrored.point["curve_twist"], -curves.point["curve_twist"], atol=1e-3)


def side_panel(flick: float, *, backward: bool = False) -> Geometry:
    """Hang a flat panel beside the head that hugs the jaw and swings out by `flick` metres at its end."""

    def line(z: float) -> list[list[float]]:
        swing = [0.09 + 0.3 * flick, -0.01], [0.1 + flick, -0.03]
        return [[x, y, z] for x, y in ([0.098, 0.1], [0.09, 0.05], [0.082, 0.02], *swing)]

    lines = {name: line(z) for name, z in (("front", 0.03), ("middle", 0.0), ("rear", -0.03))}
    order = list(reversed(lines)) if backward else list(lines)
    panel: Geometry = surface.surface_loft(lines, order, columns=16, rows=4)[0]
    return panel


@pytest.mark.parametrize("flick", [0.0, 0.01, 0.03, 0.05])
@pytest.mark.parametrize("backward", [False, True])
def test_a_flat_panel_faces_away_from_the_body(flick: float, *, backward: bool) -> None:
    head = ball(0.07, (0, 0.08, 0))
    strips: Any = {"lock": {"across": ["front", "rear"][:: -1 if backward else 1]}}
    curves, report = surface.surface_grid_curves(side_panel(flick, backward=backward), strips=strips, body=head)
    assert report["warnings"] == []
    assert curves.point["curve_normal"][:, 0].min() > 0.2


def test_without_a_body_a_flat_panel_asks_for_it_and_does_not_turn_over_while_it_is_edited() -> None:
    sides = []
    for flick in (0.0, 0.01, 0.03, 0.05):
        curves, report = surface.surface_grid_curves(side_panel(flick), strips={"lock": {"across": [0, 2]}})
        assert len(report["warnings"]) == 1
        assert "outer side is a guess" in report["warnings"][0]
        assert "Give `body`" in report["warnings"][0]
        sides.append(np.sign(curves.point["curve_normal"][:, 0]))
    np.testing.assert_array_equal(sides, np.ones_like(sides))


@pytest.mark.parametrize("arc", [360, 340, 200])
@pytest.mark.parametrize("facing", [0, 90, 180])
def test_a_tail_beside_the_body_faces_away_from_its_own_middle(arc: int, facing: int) -> None:
    """Its near side faces the body, which must not turn it inside out."""
    head, middle, radius = ball(0.1, (0, 0, 0)), np.array([0, 0, -0.13]), 0.035
    lines: dict[str, Any]
    if arc == 360:
        lines = {}
        for y in (0.1, 0, -0.1, -0.3):
            lines[f"at {y}"] = ring(radius, y)
            lines[f"at {y}"]["controls"] = {
                name: (np.array(at) + middle).tolist() for name, at in lines[f"at {y}"]["controls"].items()
            }
    else:
        lines = {
            str(k): [
                np.add(middle, [radius * math.sin(a), y, radius * math.cos(a)]).tolist() for y in (0.1, 0, -0.1, -0.3)
            ]
            for k, a in enumerate(np.radians(np.linspace(facing - arc / 2, facing + arc / 2, 7)))
        }
    tail, _ = surface.surface_loft(lines, list(lines), columns=16, rows=4)
    for body in (head, None):
        curves, report = surface.surface_grid_curves(tail, strips=4, body=body)
        # Little more than half a tail shows its inside about as well as its outside.
        if arc != 200 or body is None:
            assert report["warnings"] == []
        outward = radial(curves.point["position"] - middle)
        assert np.sum(curves.point["curve_normal"] * outward, axis=1).min() > 0.9


def hung(lines: dict[str, Any]) -> Geometry:
    out: Geometry = surface.surface_loft(lines, list(lines), columns=16, rows=4)[0]
    return out


@pytest.mark.parametrize("arc", [40, 110])
def test_a_surface_that_shows_its_hollow_side_faces_that_way(arc: int) -> None:
    # The hollow side of these arcs looks to -z, away from the head.
    bent = np.radians(np.linspace(-arc / 2, arc / 2, 7))
    panel = hung(
        {
            str(k): [[0.03 * math.sin(a), y, 0.03 * math.cos(a) - 0.14] for y in (0.05, 0, -0.05)]
            for k, a in enumerate(bent)
        }
    )
    strips: Any = {"lock": {"across": [2, 4]}}
    curves, report = surface.surface_grid_curves(panel, strips=strips, body=ball(0.1, (0, 0, 0)))
    assert curves.point["curve_normal"][:, 2].max() < -0.9
    assert report["warnings"] == []
    curves, report = surface.surface_grid_curves(panel, strips=strips)
    assert curves.point["curve_normal"][:, 2].min() > 0.9
    assert report["warnings"] == []


@pytest.mark.parametrize("sides", [1, 2])
def test_hair_flat_on_the_head_stays_turned_out_however_far_its_edges_curl(sides: int) -> None:
    """Its edges turn out into a gutter, past the point where the whole surface bends the other way."""
    for turn in range(10, 170 // sides + 6, 10):
        bends = np.radians(np.linspace(0, turn, 5)[1:])
        edge = [[0.04 + 0.02 * math.sin(a), -0.125 + 0.02 * math.cos(a)] for a in bends]
        flat = [[x, -0.105] for x in (-0.04, 0, 0.04)]
        section = [*([[-x, z] for x, z in reversed(edge)] if sides > 1 else []), *flat, *edge]
        middle = 4 * (sides - 1) + 1
        panel = hung({str(k): [[x, y, z] for y in (0.05, 0, -0.05)] for k, (x, z) in enumerate(section)})
        strips: Any = {"lock": {"across": [middle - 0.5, middle + 0.5]}}
        curves, report = surface.surface_grid_curves(panel, strips=strips, body=ball(0.1, (0, 0, 0)))
        assert curves.point["curve_normal"][:, 2].max() < -0.9, turn
        assert turn > 150 or report["warnings"] == [], turn


def test_a_side_that_the_body_does_not_tell_is_a_guess() -> None:
    # Half a tail that bulges towards the head, and a panel that hangs right below it.
    half = np.radians(np.linspace(-90, 90, 7))
    tail = hung(
        {
            str(k): [[0.03 * math.sin(a), y, 0.03 * math.cos(a) - 0.14] for y in (0.05, -0.05)]
            for k, a in enumerate(half)
        }
    )
    strand = hung({str(x): [[x, y, 0.005] for y in (-0.3, -0.5)] for x in (0.03, 0, -0.03)})
    for shape in (tail, strand):
        curves, report = surface.surface_grid_curves(shape, strips=1, body=ball(0.1, (0, 0, 0)))
        assert len(report["warnings"]) == 1
        assert f"the outer side is a guess, {report['outer']['faces']}: " in report["warnings"][0]
        assert "`away_from`" in report["warnings"][0]
    assert curves.point["curve_normal"][:, 2].min() > 0.9


def test_the_part_of_a_surface_near_the_body_tells_its_outer_side() -> None:
    """Hair lies on the head, and its long end flicks out and up, so that its outer side looks back at the head."""
    path = [[0.1, 0.1], [0.101, 0], [0.12, -0.15], [0.25, -0.25], [0.4, -0.2], [0.55, -0.05], [0.7, 0.1]]
    sweep = hung({name: [[x, y, z] for x, y in path] for name, z in (("front", 0.03), ("middle", 0), ("rear", -0.03))})
    curves, report = surface.surface_grid_curves(
        sweep, strips={"lock": {"across": ["front", "rear"]}}, body=ball(0.1, (0, 0, 0))
    )
    assert report["warnings"] == []
    assert curves.point["curve_normal"][0, 0] > 0.9
    assert curves.point["curve_normal"][-1, 0] < -0.5


def test_a_slightly_bent_surface_tells_its_outer_side_whichever_way_its_lines_run() -> None:
    for angles in ((-20, 0, 20), (20, 0, -20)):
        curves, report = surface.surface_grid_curves(arc_shell(angles=angles), strips={"lock": {"across": [0, 2]}})
        assert report["warnings"] == []
        assert np.sum(curves.point["curve_normal"] * radial(curves.point["position"]), axis=1).min() > 0.9


def ring(radius: float, y: float) -> dict[str, Any]:
    points = {str(k): [radius * math.sin(k * math.pi / 4), y, radius * math.cos(k * math.pi / 4)] for k in range(8)}
    return {"order": list(points), "controls": points, "closed": True}


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("turned", [False, True])
def test_subdividing_a_closed_surface_keeps_the_numbers_of_its_lines(level: int, *, turned: bool) -> None:
    curves: dict[str, Any] = {"waist": ring(0.1, 1), "hem": ring(0.2, 0.7)}
    if turned:
        for curve in curves.values():
            curve["order"] = [curve["order"][0], *reversed(curve["order"][1:])]
    guides = {name: k / 4 for k, name in enumerate(("front", "one", "back", "three"))}
    for name, at in guides.items():
        ends = [np.array(surface.curve_sample(curves[k], t=[at])["samples"][0]["point"]) for k in ("waist", "hem")]
        curves[name] = [(ends[0] + (ends[1] - ends[0]) * share).tolist() for share in (0, 0.5, 1)]
    skirt, _ = surface.surface_loft(curves, ["waist", "hem"], columns=2, rows=4, guides=guides)
    strips: Any = {"pleat": {"across": ["one", "back"]}, "seam": {"across": [["three", 0.5], ["three", 1.5]]}}
    before, first = surface.surface_grid_curves(skirt, strips=strips)
    after, second = surface.surface_grid_curves(surface.subd_evaluate(skirt, level=level)[0], strips=strips)
    assert first["lines"] == second["lines"] == list(guides)
    angles = [np.unwrap(np.arctan2(c.point["position"][:, 0], c.point["position"][:, 2])) for c in (before, after)]
    np.testing.assert_allclose(np.cos(angles[1] - angles[0]), 1, atol=1e-3)


def test_curves_come_in_the_order_in_which_the_strips_lie() -> None:
    """A canopy sews neighboring curves together, so `s10` must not follow `s1`."""
    strips: Any = {f"s{k}": {"across": [k / 3 - 1 / 3, k / 3]} for k in range(1, 13)}
    strips = {name: strips[name] for name in sorted(strips, reverse=True)}
    curves, _ = surface.surface_grid_curves(arc_shell(), strips=strips)
    angles = np.degrees(np.arctan2(curves.point["position"][::17, 0], curves.point["position"][::17, 2]))
    np.testing.assert_allclose(np.diff(angles), 10, atol=0.5)


def test_the_order_of_strips_goes_on_past_the_seam() -> None:
    skirt, _ = surface.surface_loft({"a": ring(0.1, 1), "b": ring(0.1, 0)}, ["a", "b"], columns=32, rows=6)
    spans = {"first": [0.05, 0.15], "second": [0.45, 0.55], "last": [-0.15, -0.05], "again": [1.2, 1.3]}
    curves, _ = surface.surface_grid_curves(skirt, strips={name: {"across": span} for name, span in spans.items()})
    rows = {name: int(curve_points(curves, name)[0]) for name in spans}
    assert sorted(rows, key=lambda name: rows[name]) == ["first", "again", "second", "last"]


def test_a_name_that_two_lines_bear_is_refused() -> None:
    shell = arc_shell()
    shell = shell.replace(edge={"region/0": shell.edge["region/0"] | shell.edge["region/30"], "region/30": None})
    assert surface.surface_grid_curves(shell, strips={"lock": {"across": [2, 3]}})[1]["lines"].count("0") == 2
    with pytest.raises(ValueError, match='two lines are named "0"; use a line number'):
        surface.surface_grid_curves(shell, strips={"lock": {"across": ["0", "60"]}})


def test_places_by_name_stay_when_a_line_is_added() -> None:
    named: Any = {"lock": {"across": ["-30", ["0", 0.5]], "tip": [["0", 0.2], 0.9]}}
    numbered: Any = {"lock": {"across": [1, 2.5], "tip": [2.2, 0.9]}}
    before, _ = surface.surface_grid_curves(arc_shell(), strips=named)
    same, _ = surface.surface_grid_curves(arc_shell(), strips=numbered)
    np.testing.assert_array_equal(before.point["position"], same.point["position"])
    more = arc_shell(angles=(-60, -45, -30, 0, 30, 60))
    after, report = surface.surface_grid_curves(more, strips=named)
    assert report["lines"][1] == "-45"
    np.testing.assert_allclose(after.point["position"], before.point["position"], atol=5e-4)
    with pytest.raises(ValueError, match='strip lock: no line is named "ear"; the lines are -60, -45, -30'):
        surface.surface_grid_curves(more, strips={"lock": {"across": ["ear", "0"]}})
    with pytest.raises(ValueError, match="a place is a line number, the name of a line, or a name and an offset"):
        surface.surface_grid_curves(more, strips={"lock": {"across": [["0", 1, 2], "0"]}})


def test_a_list_of_angles_curls_out_and_back() -> None:
    def pitch(curl: float | list[float] | str, start: float = 0.4) -> NDArray[Any]:
        strip: Any = {"across": [1, 3], "curl_deg": curl, "bend_from": start}
        curves, _ = surface.surface_grid_curves(arc_shell(), strips={"lock": strip}, steps=65)
        step = np.diff(curves.point["position"], axis=0)
        angles: NDArray[Any] = np.degrees(np.arctan2(step[:, 2], -step[:, 1]))
        return angles

    np.testing.assert_allclose(pitch([60]), pitch(60), atol=1e-3)
    both = pitch([60, -30])
    assert both.max() == pytest.approx(60, abs=1)
    assert both[-1] == pytest.approx(-30, abs=4)
    assert 20 < np.argmax(both) < 60
    assert both[: np.argmax(both)].min() == pytest.approx(0, abs=0.5), "it starts along the surface"
    late = pitch(60, start=0.8)
    assert late[-1] == pytest.approx(60, abs=6)
    assert np.count_nonzero(np.abs(late) < 0.5) > 25
    assert np.abs(np.diff(pitch([90, 0], start=0.5))).max() < 6, "stations gather where the strip curls"
    with pytest.raises(ValueError, match=r"bend_from.*finite real number in"):
        pitch(60, start=1.0)
    with pytest.raises(TypeError, match=r"curl_deg.*finite real number"):
        pitch("out")


def test_bend_from_keeps_a_strip_straight_down_to_its_hook() -> None:
    strip: Any = {"across": [1, 2], "tip": [3, 1], "root": 0, "bend_from": 0.7}
    curves, _ = surface.surface_grid_curves(arc_shell(), strips={"lock": strip}, steps=65)
    at = curves.point["position"]
    angle, share = np.degrees(np.arctan2(at[:, 0], at[:, 2])), 1 - at[:, 1] / HEIGHT
    np.testing.assert_allclose(angle, -15 + 45 * (np.maximum(0, share - 0.7) / 0.3) ** 2, atol=0.4)


def test_settings_without_effect_are_refused() -> None:
    shell = arc_shell()
    strips: Any = {"lock": {"across": [1, 2]}}
    for given in ({"lift_m": 0.01}, {"tilt_deg": 0.0}, {"body": shell}):
        with pytest.raises(ValueError, match=f"{next(iter(given))}: no effect without `strips`"):
            surface.surface_grid_curves(shell, **given)
    with pytest.raises(ValueError, match="spacing_m, field: no effect with `strips`"):
        surface.surface_grid_curves(shell, strips=strips, spacing_m=0.01, field=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="taper_from has no effect"):
        hair.hair_cards(lock(width=0.03), tip="blunt_cap", taper_from=0.8)


def test_a_loft_names_lines_it_cannot_mark_and_lines_drawn_backward() -> None:
    lines = arc_lines()
    _, sound = surface.surface_loft(lines, list(lines), columns=np.int64(4), rows=2)
    assert sound["warnings"] == []
    _, missed = surface.surface_loft(lines, list(lines), columns=4, rows=[0, 0.25, 0.6, 0.75, 1])
    assert len(missed["warnings"]) == 1
    assert missed["warnings"][0].startswith("section 0 at 0.5 is not one of the rows")
    lines["30"] = lines["30"][::-1]
    _, crossed = surface.surface_loft(lines, list(lines), columns=4, rows=2)
    assert len(crossed["warnings"]) == 1
    assert crossed["warnings"][0].startswith("section 30 runs the other way")
    with pytest.raises(ValueError, match="at least 2 sections"):
        surface.surface_loft(lines, ["0"], columns=4, rows=2)
    for wrong, error in ((True, TypeError), (4.0, TypeError), (0, ValueError)):
        with pytest.raises(error, match=r"columns.*integer"):
            surface.surface_loft(lines, list(lines), columns=wrong, rows=2)


def test_a_surface_that_was_not_lofted_counts_from_left_to_right_below_its_highest_edge() -> None:
    rows = [[[RADIUS * math.sin(a), y, RADIUS * math.cos(a)] for a in np.linspace(-1, 1, 9)] for y in (0.2, 0.1, 0)]
    left: Any = {"lock": {"across": [0, 0.2]}}
    # Seen from +z, x grows to the right, whichever way the rows were typed in.
    for typed in (rows, [row[::-1] for row in rows]):
        curves, report = surface.surface_grid_curves(surface.subd_cage(typed), strips=left)
        assert report["lines"] == ["border", "border"]
        assert curves.point["position"][:, 0].max() < 0
        assert curves.point["position"][0, 1] > 0.2
        upward, _ = surface.surface_grid_curves(surface.subd_cage(typed), strips=left, root_point=[0, 0, 0.1])
        assert upward.point["position"][0, 1] < 0
        assert upward.point["position"][:, 0].min() > 0


@pytest.mark.parametrize("curl", [60.0, -120.0])
def test_curl_turns_the_tip_by_that_angle_and_keeps_the_length(curl: float) -> None:
    straight, before = surface.surface_grid_curves(arc_shell(), strips={"lock": {"across": [1, 3]}})
    curled, after = surface.surface_grid_curves(arc_shell(), strips={"lock": {"across": [1, 3], "curl_deg": curl}})
    assert after["strips"]["lock"]["length_m"] == pytest.approx(before["strips"]["lock"]["length_m"], rel=1e-3)
    at = curled.point["position"]
    assert straight.point["position"][0] == pytest.approx(at[0], abs=1e-6)
    np.testing.assert_allclose(at[:, 2][at[:, 1] > 0.62 * HEIGHT], RADIUS, atol=2e-4)
    end = at[-1] - at[-2]
    # On this side the surface faces +z, so an outward turn starts from -y towards +z.
    assert math.degrees(math.atan2(end[2], -end[1])) == pytest.approx(curl, abs=8)
    assert np.sum(curled.point["curve_normal"][-1] * end) == pytest.approx(0, abs=2e-3)


def test_layers_lift_off_the_surface_below_the_root_edge() -> None:
    curves, _ = surface.surface_grid_curves(
        arc_shell(),
        strips={"a": {"across": [0.5, 1.5], "root": 0}, "b": {"across": [2.5, 3.5], "root": 0, "lift_m": 0.002}},
        lift_m=-0.01,
    )
    out = {
        name: np.linalg.norm(curves.point["position"][curve_points(curves, name)][:, [0, 2]], axis=1) for name in "ab"
    }
    np.testing.assert_allclose([out["a"][0], out["b"][0]], RADIUS, atol=1e-4)
    np.testing.assert_allclose(out["a"][5:], RADIUS - 0.010, atol=2e-4)
    np.testing.assert_allclose(out["b"][5:], RADIUS - 0.008, atol=2e-4)


def test_a_strip_that_runs_aslant_is_as_wide_as_it_is_seen() -> None:
    lines = {str(x): [[x, 0.2, 0], [x, 0, 0]] for x in (0.0, 0.1, 0.2, 0.3)}
    sheet, _ = surface.surface_loft(lines, list(lines), columns=8, rows=4)
    curves, _ = surface.surface_grid_curves(
        sheet, strips={"lock": {"across": [0, 1], "tip": [2.5, 1], "root": 0}}, steps=65
    )
    at, width = curves.point["position"].astype(float), curves.point["curve_width"]
    step = np.diff(at, axis=0)
    down = -step[:, 1] / np.linalg.norm(step, axis=1)
    np.testing.assert_allclose((width[1:] + width[:-1]) / 2, 0.1 * down, rtol=0.02)


def test_a_strip_that_starts_on_the_surface_comes_out_from_under_its_neighbors() -> None:
    curves, _ = surface.surface_grid_curves(arc_shell(), strips={"lock": {"across": [1, 2], "root": 0.4}})
    at = curves.point["position"]
    out = np.linalg.norm(at[:, [0, 2]], axis=1) - RADIUS
    assert at[0, 1] == pytest.approx(0.6 * HEIGHT, abs=1e-4)
    assert out[0] == pytest.approx(-curves.point["curve_thickness"][0], abs=5e-4)
    np.testing.assert_allclose(out[at[:, 1] < 0.44 * HEIGHT], 0, atol=3e-4)


def test_two_banks_that_touch_along_a_parting_stay_apart_and_close_it() -> None:
    left = {f"{z}.L": [[0, 0.2, z], [0.06, 0.18, z], [0.1, 0.1, z], [0.1, 0, z]] for z in (0.05, 0.0, -0.05)}
    right = {f"{z}.R": [[-x, y, z] for x, y, _ in left[f"{z}.L"]] for z in (-0.05, 0.0, 0.05)}
    lines = left | right
    shell, _ = surface.surface_loft(lines, list(lines), columns=12, rows=4)
    curves, report = surface.surface_grid_curves(
        shell, strips={"l": {"across": [0.5, 1.5]}, "r": {"across": [3.5, 4.5]}}
    )
    assert report["warnings"] == []
    roots = [curves.point["position"][curve_points(curves, name)[0]] for name in ("l", "r")]
    # The default is a length, not a share: long hair must not reach further across than short hair.
    assert roots[0][0] == pytest.approx(-0.002, abs=2e-4)
    assert roots[1][0] == pytest.approx(0.002, abs=2e-4)


def test_strips_follow_a_changed_line_and_keep_their_point_ids(tmp_path: Path) -> None:
    lines = arc_lines()
    strips = {"far": {"across": [3, 4]}, "near": {"across": [0, 1]}}
    c = (
        kata.Character(kata.Library(tmp_path))
        .apply(surface.surface_loft, "shell", id="shell", curves=lines, sections=list(lines), columns=4, rows=4)
        .apply(surface.surface_grid_curves, "lines", surface=kata.Live("shell"), strips=strips)
        .apply(hair.hair_cards, "hair", guides=kata.Live("lines"))
    )
    wide = lines | {"-60": [[x * 1.5, y, z * 1.5] for x, y, z in lines["-60"]]}
    d = c.revise("shell", curves=wide)
    before, after = geometry(c, "lines"), geometry(d, "lines")
    np.testing.assert_array_equal(after.point["id"], before.point["id"])
    moved = np.linalg.norm(after.point["position"] - before.point["position"], axis=1)
    assert moved[curve_points(before, "far")].max() < 1e-6
    assert moved[curve_points(before, "near")].min() > 0.01
    assert geometry(d, "hair").face["region/near"].any()

    more = geometry(c.revise("surface_grid_curves", strips=strips | {"a": {"across": [1, 2]}}), "lines")
    assert set(before.point["id"].tolist()) < set(more.point["id"].tolist())


@pytest.mark.parametrize(
    ("strip", "message"),
    [
        ({"across": [2, 1]}, "strip lock: `across` runs from a lower to a higher line"),
        (
            {"across": [5, 6]},
            r"strip lock: `across` 5 to 6 lies beside the surface, whose lines run from 0 \(-60\) to 4",
        ),
        ({"across": [1, 2], "tip": [1, -0.5]}, "strip lock: its tip at length -0.5 must lie below its root"),
        ({"across": [1, 2], "tipp": [1, 1]}, "has no key 'tipp'; did you mean 'tip'\\? It takes across, tip"),
        ({"tip": [1, 1]}, "'lock' gives no `across`"),
    ],
)
def test_wrong_strips_are_refused_by_name(strip: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        surface.surface_grid_curves(arc_shell(), strips={"lock": strip})


def test_lines_that_coincide_are_refused() -> None:
    lines = arc_lines()
    lines["-30"] = lines["-60"]
    shell, _ = surface.surface_loft(lines, list(lines), columns=4, rows=1)
    with pytest.raises(ValueError, match="neighboring lines lie apart"):
        surface.surface_grid_curves(shell, strips={"lock": {"across": [1, 2]}})


def test_strips_that_are_narrow_pinch_or_turn_over_are_named() -> None:
    crossing = arc_lines((-60, 0, 60))
    for k in (3, 4):  # the middle line crosses the last one
        crossing["0"][k] = [
            RADIUS * math.sin(math.radians(95)),
            HEIGHT * (1 - k / 4),
            RADIUS * math.cos(math.radians(95)),
        ]
    folded, _ = surface.surface_loft(crossing, list(crossing), columns=4, rows=4)
    _, report = surface.surface_grid_curves(folded, strips={"ok": {"across": [0, 0.8]}, "bad": {"across": [1.2, 1.9]}})
    assert [w for w in report["warnings"] if "strip bad turns over at 0." in w]
    assert not [w for w in report["warnings"] if "strip ok" in w]

    waist = arc_lines((-10, 10))
    for name, line in waist.items():
        line[2][0] *= 0.02
        waist[name] = line
    pinched, _ = surface.surface_loft(waist, list(waist), columns=16, rows=4)
    _, report = surface.surface_grid_curves(
        pinched, strips={"lock": {"across": [0, 1]}, "hair": {"across": [0.5, 0.505]}}
    )
    assert [w for w in report["warnings"] if "strip lock pinches to 0." in w]
    assert [w for w in report["warnings"] if "strip hair is at most 0." in w]

    # A tube that bends round and round never shows its inner side, however far its outer side has drifted.
    turns = np.linspace(0, 3 * math.pi, 25)
    axis = np.stack([0.05 * np.sin(turns), -0.02 * turns, 0.05 * np.cos(turns)], axis=1)
    along = np.gradient(axis, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    side = np.cross(along, [0, 1, 0])
    side /= np.linalg.norm(side, axis=1)[:, None]
    over = np.cross(along, side)
    angles = np.linspace(0, 1.8 * math.pi, 7)
    coil = {str(k): (axis + 0.01 * (math.cos(a) * side + math.sin(a) * over)).tolist() for k, a in enumerate(angles)}
    spring, _ = surface.surface_loft(coil, list(coil), columns=48, rows=3)
    assert surface.surface_grid_curves(spring, strips=6)[1]["warnings"] == []

    # Lines that meet in a point at an end are gathered there on purpose.
    whorl = {k: [[0, 0.22, 0], *line] for k, line in arc_lines().items()}
    tuft, _ = surface.surface_loft(whorl, list(whorl), columns=12, rows=4)
    assert surface.surface_grid_curves(tuft, strips=6)[1]["warnings"] == []


def ring_sizes(card: Geometry, name: str = "lock") -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Length share, width along x and height along z of every section ring of a card that hangs down facing +z."""
    face = card.face[f"region/{name}"]
    corners = np.repeat(face, card.face["size"])
    points = np.unique(card.corner["point"][corners])
    u, at = card.point["curve_u"][points], card.point["position"][points]
    rings = np.unique(u)
    extent = np.array([np.ptp(at[u == value], axis=0) for value in rings])
    return rings, extent[:, 0], extent[:, 2]


def lock(**spec: object) -> Geometry:
    points = [[0, 0.2, 0], [0, 0.1, 0], [0, 0, 0]]
    guides: Geometry = hair.hair_guides(guides={"lock": {"points": points, "normal": [0, 0, 1], **spec}})
    return guides


def test_one_width_makes_a_lock_that_narrows_to_its_tip() -> None:
    card, report = hair.hair_cards(lock(width=0.03))
    u, width, height = ring_sizes(card)
    np.testing.assert_allclose(width[u <= 0.5], 0.03, rtol=1e-4)
    np.testing.assert_allclose(height[u <= 0.5], (natural_thickness(0.03) * fullness(u))[u <= 0.5], rtol=1e-3)
    lower = u >= 0.5
    np.testing.assert_allclose(width[lower][:-1], 0.03 * (1 - (2 * u[lower][:-1] - 1) ** 2), rtol=1e-3)
    assert width[-1] == 0
    assert np.count_nonzero(lower) >= 5
    assert report["warnings"] == []


@pytest.mark.parametrize(("section", "grooves"), [("crescent", 0), ("diamond", 0), ("crescent", 2)])
def test_thickness_is_the_height_of_the_card(section: Literal["crescent", "diamond"], grooves: int) -> None:
    card, _ = hair.hair_cards(lock(width=0.03, thickness=0.008), section=section, grooves=grooves)
    _, width, height = ring_sizes(card)
    assert width[0] == pytest.approx(0.03, rel=1e-4)
    assert height[0] == pytest.approx(0.008, rel=1e-4)


@pytest.mark.parametrize("last", [0.002, 0.009, 0.02])
def test_widths_given_point_by_point_are_kept(last: float) -> None:
    given = {0.0: 0.02, 0.5: 0.03, 0.75: 0.022, 1.0: last}
    points = [[0, 0.2 * (1 - u), 0] for u in given]
    guides = lock(points=points, width=list(given.values()), thickness=0.006)
    u, width, _ = ring_sizes(hair.hair_cards(guides)[0])
    for share, value in list(given.items())[:-1]:
        assert width[np.argmin(abs(u - share))] == pytest.approx(value, rel=1e-4)
    asked, narrowed, _ = ring_sizes(hair.hair_cards(guides, tip_width=0.0)[0])
    assert narrowed[np.argmin(abs(asked - 0.75))] == pytest.approx(0.75 * 0.022, rel=1e-3)


def test_a_blunt_end_keeps_the_share_it_is_given() -> None:
    for tip_width, left in ((None, 0.03), (0.6, 0.018)):
        u, width, _ = ring_sizes(hair.hair_cards(lock(width=0.03), tip="blunt_cap", tip_width=tip_width)[0])
        assert u[-1] == 1
        assert width[-1] == pytest.approx(left, rel=1e-4)
    with pytest.raises(ValueError, match="tip_width"):
        hair.hair_cards(lock(width=0.03), tip_width=1.5)


def test_a_strip_of_a_surface_narrows_although_its_width_varies() -> None:
    lines = {k: [[x * (1 + i / 4), 0.2 * (1 - i / 4), 0] for i in range(5)] for k, x in (("a", -0.01), ("b", 0.01))}
    sheet, _ = surface.surface_loft(lines, ["a", "b"], columns=8, rows=2)
    curves, _ = surface.surface_grid_curves(sheet, strips={"lock": {"across": [0, 1], "root": 0}})
    u, width, _ = ring_sizes(hair.hair_cards(curves)[0])
    np.testing.assert_allclose(width, 0.02 * (1 + u) * (1 - np.maximum(0, 2 * u - 1) ** 2), atol=3e-4)


def test_taper_from_says_where_a_lock_starts_to_narrow() -> None:
    for start in (0.1, 0.85):
        u, width, height = ring_sizes(hair.hair_cards(lock(width=0.03, thickness=0.0075), taper_from=start)[0])
        below = np.maximum(0, (u - start) / (1 - start))
        np.testing.assert_allclose(width[:-1], (0.03 * (1 - below**2))[:-1], rtol=1e-3)
        np.testing.assert_allclose(height[:-1], 0.25 * width[:-1], rtol=1e-3)
        assert np.count_nonzero(u > start) >= 4
    with pytest.raises(ValueError, match=r"'taper_from' of .* must be a finite real number in"):
        hair.hair_cards(lock(width=0.03), taper_from=1.0)


def test_the_locks_of_a_canopy_keep_their_width_above_the_split() -> None:
    guides = hair.hair_guides(
        guides={
            name: {"points": [[x, 0.2 * (1 - i / 10), 0] for i in range(11)], "normal": [0, 0, 1], "width": 0.02}
            for name, x in (("a", -0.01), ("b", 0.01))
        }
    )
    canopy, _ = hair.hair_canopy(guides, split_u=0.8, release_aspect=0.2, flute_depth=0.0)
    at, u = canopy.point["position"], canopy.point["curve_u"]
    spread = np.array([np.ptp(at[np.abs(u - value) < 1e-4, 0]) for value in np.unique(u.round(4))])
    np.testing.assert_allclose(spread[np.unique(u.round(4)) < 0.79], 0.04, rtol=1e-3)


def test_the_child_of_a_fork_starts_with_its_own_width() -> None:
    trunk = {"points": [[0, 0.3, 0], [0, 0.2, 0], [0, 0.15, 0]], "normal": [0, 0, 1], "width": 0.06}
    child = {"parent": "trunk", "branch_at": 2, "normal": [0, 0, 1], "width": 0.02}
    points = {"left": -1, "right": 1}
    guides = hair.hair_guides(
        guides={
            "trunk": trunk,
            **{
                k: {**child, "points": [[s * 0.03, 0.1, 0], [s * 0.05, 0.05, 0.02], [s * 0.05, 0, 0]]}
                for k, s in points.items()
            },
        }
    )
    card, _ = hair.hair_cards(guides, section="flat", tip_width=1.0)
    corners = np.repeat(card.face["region/left"], card.face["size"])
    rows = np.unique(card.corner["point"][corners])
    u, at = card.point["curve_u"][rows], card.point["position"][rows]
    free = np.unique(u)[np.unique(u) > 0.7]
    spans = [np.ptp(at[np.abs(u - value) < 1e-6], axis=0) for value in free[:-1]]
    np.testing.assert_allclose([np.linalg.norm(span) for span in spans], 0.02, rtol=0.02)


def test_many_close_points_do_not_multiply_the_rings() -> None:
    shaky = np.array([[0, 0.2 * (1 - i / 199), 0] for i in range(200)])
    shaky += np.random.default_rng(0).normal(0, 2e-4, shaky.shape)
    card, _ = hair.hair_cards(lock(points=shaky, width=0.03))
    assert len(np.unique(card.point["curve_u"])) < 220


def test_every_strip_may_narrow_in_its_own_way() -> None:
    strips: Any = {
        "plain": {"across": [0, 1]},
        "late": {"across": [1, 2], "taper_from": 0.8},
        "wide": {"across": [2, 3], "tip_width": 1},
        "early": {"across": [3, 4], "taper_from": 0.2, "tip_width": 0.4},
    }
    curves, _ = surface.surface_grid_curves(arc_shell(), strips=strips)

    def share(card: Geometry, strand: int, at: float) -> float:
        """Width of a card at a share of its length, next to that near its root."""
        own = np.unique(card.corner["point"][np.repeat(card.face["curve_index"] == strand, card.face["size"])])
        u, place = card.point["curve_u"][own], card.point["position"][own]
        widths = {float(v): float(np.ptp(place[u == v], axis=0).max()) for v in np.unique(u)}
        rows = sorted(widths)
        return float(np.interp(at, rows, [widths[v] for v in rows])) / widths[rows[1]]

    for options, plain in (({}, 0.5), ({"taper_from": 0.6}, 0.6), ({"tip_width": 0.7}, None)):
        card, report = hair.hair_cards(curves, **options)
        assert report["warnings"] == []
        assert share(card, 1, 0.8) == pytest.approx(1, abs=0.05)
        assert share(card, 1, 0.97) < (0.8 if plain is None else 0.4)
        assert share(card, 2, 0.97) == pytest.approx(1, abs=0.02)
        assert share(card, 3, 0.6) == pytest.approx(1 - 0.6 * 0.5**2, abs=0.03)
        assert share(card, 3, 0.97) == pytest.approx(1 - 0.6 * (0.77 / 0.8) ** 2, abs=0.04)
        if plain is not None:
            assert share(card, 0, plain) == pytest.approx(1, abs=0.05)
            assert share(card, 0, plain + 0.2) < 0.9
    canopy, _ = hair.hair_canopy(curves, split_u=0.3)
    assert share(canopy, 1, 0.8) > share(canopy, 0, 0.8) + 0.2


def test_a_guide_says_how_its_own_tip_narrows() -> None:
    line = [[0, 0.2, 0], [0, 0.1, 0], [0, 0, 0]]
    given: Any = {"points": line, "width": [0.02, 0.02, 0.01], "taper_from": 0.7}
    other: Any = {"points": np.add(np.array(line), [0.1, 0, 0]), "width": [0.02, 0.02, 0.01]}
    guides = hair.hair_guides(guides={"own": given, "plain": other})
    card, _ = hair.hair_cards(guides)
    beside = card.point["position"][:, 0] > 0.05
    for own, width in ((~beside, 0.0045), (beside, 0.0105)):
        low = own & (np.abs(card.point["curve_u"] - 0.95) < 0.03)
        assert np.ptp(card.point["position"][low, 0]) == pytest.approx(width, rel=0.4) if low.any() else own is beside
    for key, share in (("taper_from", 1.0), ("tip_width", 1.5), ("taper_from", -0.1)):
        with pytest.raises(ValueError, match=rf"own.{key} must be a finite real number in"):
            hair.hair_guides(guides={"own": given | {key: share}})
        with pytest.raises(ValueError, match=f"lock.*{key}.*finite real number in"):
            surface.surface_grid_curves(arc_shell(), strips={"lock": {"across": [0, 1], key: share}})
    strip: Any = {"lock": {"across": [0, 1], "taper_from": 0.3}}
    with pytest.raises(ValueError, match="strand lock gives `taper_from`, but its tip keeps its whole width"):
        hair.hair_cards(surface.surface_grid_curves(arc_shell(), strips=strip)[0], tip="blunt_cap")


def end_width(card: Geometry, name: str = "lock") -> tuple[float, float]:
    """Width of the last ring, and of the one before the end is closed, as shares of the widest."""
    _, width, _ = ring_sizes(card, name)
    return float(width[-1] / width.max()), float(width[-2] / width.max())


def test_an_end_is_flat_where_some_of_the_width_is_left() -> None:
    given: dict[str, Any] = {"points": [[0, 0.2, 0], [0, 0.1, 0], [0, 0, 0]], "normal": [0, 0, 1]}
    even, uneven = {**given, "width": 0.03}, {**given, "width": [0.02, 0.03, 0.025]}
    for shape, left in ((even, 0.5), (uneven, 0.5 * 25 / 30)):
        # Said for the layer or by the lock itself.
        layer = hair.hair_cards(hair.hair_guides(guides={"lock": shape}), tip_width=0.5)[0]
        own = hair.hair_cards(hair.hair_guides(guides={"lock": {**shape, "tip_width": 0.5}}))[0]
        for card in (layer, own):
            assert end_width(card)[0] == pytest.approx(left, abs=0.02)
        np.testing.assert_allclose(own.point["position"], layer.point["position"], atol=1e-7)
    assert end_width(hair.hair_cards(lock(width=0.03))[0])[0] == 0
    drawn_together = end_width(hair.hair_cards(lock(width=0.03), tip="welded_point", tip_width=0.5)[0])
    assert drawn_together[0] == 0
    assert drawn_together[1] > 0.5


def test_flat_and_pointed_ends_in_one_layer() -> None:
    own = lock(width=0.03, tip_width=0.5)
    own = own.replace(edge={"region/own": own.edge["region/lock"]})
    strips: Any = {"flat": {"across": [0, 1]}, "point": {"across": [2, 3], "tip_width": 0, "taper_from": 0.3}}
    curves, _ = surface.surface_grid_curves(arc_shell(), strips=strips)
    mixed, report = hair.hair_cards(curves, tip="blunt_cap")
    assert report["diagnostics"]["open_boundary_edges"] == 0
    assert report["diagnostics"]["nonmanifold_edges"] == 0
    assert end_width(mixed, "flat")[0] > 0.9
    assert end_width(mixed, "point")[0] == 0
    # The faces that close an end have a place of their own in the second UV set, away from the inner wall.
    for name, card in (("flat", mixed), ("own", hair.hair_cards(own, section="crescent")[0])):
        corners = np.cumsum(card.face["size"])[:-1]
        ends = np.array([(u == 1).all() for u in np.split(card.point["curve_u"][card.corner["point"]], corners)])
        within = card.face[f"region/{name}"] & ~card.face["region/outer"]
        rows = [
            np.vstack([uv for uv, held in zip(np.split(card.corner["uv1"], corners), mask, strict=True) if held])[:, 1]
            for mask in (within & ends, within & ~ends)
        ]
        assert min(rows[0]) >= max(rows[1]) - 1e-6 or max(rows[0]) <= min(rows[1]) + 1e-6
    chiseled = hair.hair_cards(curves, tip="quad_chisel")[0]
    assert end_width(chiseled, "point")[0] == 0
    assert 0 < end_width(chiseled, "flat")[0] < 0.3
    canopy = hair.hair_canopy(curves, tip="blunt_cap")[0]
    assert end_width(canopy, "point")[0] == 0
    left = [ring_sizes(card, "flat")[1][-1] for card in (canopy, mixed)]
    assert left[0] == pytest.approx(left[1], rel=0.02)


def test_strands_that_say_nothing_of_their_tip_still_say_nothing_beside_others() -> None:
    def cut(strips: Any) -> Geometry:  # noqa: ANN401
        curves: Geometry = surface.surface_grid_curves(arc_shell(), strips=strips)[0]
        return curves

    plain, own = {"plain": {"across": [0, 1]}}, {"own": {"across": [2, 3], "taper_from": 0.8, "tip_width": 0.5}}
    alone = {name: ring_sizes(hair.hair_cards(cut(given))[0], name) for name, given in (("plain", plain), ("own", own))}
    joined, _ = mesh.combine(a=cut(own), b=cut(plain))
    for curves in (cut({**plain, **own}), joined):
        card, _ = hair.hair_cards(curves)
        for name, sizes in alone.items():
            for one, other in zip(ring_sizes(card, name), sizes, strict=True):
                np.testing.assert_allclose(one, other, atol=1e-6)


def test_a_canopy_names_a_curl_that_is_too_tight() -> None:
    strips: Any = {f"s{k}": {"across": [k, k + 1], "curl_deg": 720 * (k == 1)} for k in range(4)}
    curves, _ = surface.surface_grid_curves(arc_shell(), strips=strips)
    (line,) = hair.hair_canopy(curves)[1]["warnings"]
    assert line.startswith("strand s1 turns 5")


def test_an_edge_that_dips_into_the_body_is_named() -> None:
    skin = [[0.0, 0.055 * math.cos(t), 0.055 * math.sin(t)] for t in np.linspace(0.3, 2.4, 9)]
    normal = [[0, y / 0.055, z / 0.055] for _, y, z in skin]
    lying: Any = {"points": skin, "normal": normal, "width": 0.04, "thickness": 0.002}
    guides = hair.hair_guides(guides={"flat": lying, "tilted": lying | {"twist": 35}, "other": lying | {"twist": -35}})
    found = sorted(hair.hair_cards(guides, body=ball(0.05, (0, 0, 0)))[1]["warnings"])
    assert [line.split(" mm")[0].rsplit(" ", 1)[0] for line in found] == [
        "strand other dips an edge",
        "strand tilted dips an edge",
    ]


def test_a_curl_too_tight_for_its_width_is_named() -> None:
    def warnings(curl: float, max_turn_deg: float | None = 10.0) -> list[str]:
        strip: Any = {"across": [1.5, 2.5], "curl_deg": curl}
        curves, _ = surface.surface_grid_curves(arc_shell(), strips={"lock": strip})
        found: list[str] = hair.hair_cards(curves, max_turn_deg=max_turn_deg)[1]["warnings"]
        return found

    assert warnings(180) == []
    assert len(tight := warnings(720)) == 1
    assert tight[0].startswith("strand lock turns 5")
    assert "bends too tightly for its width" in tight[0]
    assert warnings(720, max_turn_deg=None) == []


def test_a_card_runs_smoothly_through_the_guide_points() -> None:
    points = np.array([[0, 0.2, 0], [0.02, 0.13, 0.02], [-0.01, 0.06, 0], [0.03, 0, 0.01]])
    guides = lock(points=points, width=0.01)
    _, given = hair.hair_cards(guides, max_turn_deg=None)
    card, smooth = hair.hair_cards(guides, section="flat")
    assert given["diagnostics"]["max_segment_turn_deg"]["value"] > 30
    assert smooth["diagnostics"]["max_segment_turn_deg"]["value"] <= 10
    at = card.point["position"].astype(float)
    u = card.point["curve_u"]
    middles = np.array([at[u == value].mean(axis=0) for value in np.unique(u)])
    for point in points[:-1]:
        assert np.linalg.norm(middles - point, axis=1).min() < 1e-6


def ball(radius: float, center: tuple[float, float, float]) -> Geometry:
    n = 24
    rings = [
        [
            [radius * math.sin(t) * math.sin(p), radius * math.cos(t), radius * math.sin(t) * math.cos(p)]
            for p in np.arange(n) * -2 * math.pi / n
        ]
        for t in np.linspace(0.05, math.pi - 0.05, n)
    ]
    cage: Geometry = surface.subd_cage(rings, closed=True)
    return cage.replace(point={"position": cage.point["position"] + np.asarray(center, np.float32)})


def test_warnings_name_folded_and_buried_strands_but_not_crossing_ones() -> None:
    head = ball(0.05, (0, 0, 0))
    skin = [[0.0, 0.05 * math.cos(t), 0.05 * math.sin(t)] for t in np.linspace(0.3, 2.4, 9)]
    over, under = ([[x, y * k, z * k] for x, y, z in skin] for k in (1.15, 0.9))
    rooted = [under[0], *over[1:]]  # its root sits in the scalp, which is where a root belongs
    diving = [*over[:6], *under[6:]]
    hairpin = [[0.1, 0.2, 0], [0.1, 0.12, 0], [0.103, 0.115, 0], [0.106, 0.12, 0], [0.106, 0.2, 0]]
    normal = [[0, y / 0.05, z / 0.05] for _, y, z in skin]
    guides = hair.hair_guides(
        guides={
            "rooted": {"points": rooted, "normal": normal, "width": 0.01, "thickness": 0.002},
            "crossing": {
                "points": [[x + 0.02 * (i - 4) / 4, y, z] for i, (x, y, z) in enumerate(over)],
                "normal": normal,
                "width": 0.01,
            },
            "diving": {"points": diving, "normal": normal, "width": 0.01, "thickness": 0.002},
            "hairpin": {"points": hairpin, "normal": [0, 0, 1], "width": 0.03},
        }
    )
    _, alone = hair.hair_cards(guides)
    assert len(alone["warnings"]) == 1
    assert alone["warnings"][0].startswith("strand hairpin folds over itself at 0.")
    _, report = hair.hair_cards(guides, body=head)
    found = sorted(report["warnings"])
    assert len(found) == 2
    assert found[0].startswith("strand diving goes 5.")
    assert "strand hairpin" in found[1]


def test_a_long_card_is_held_against_the_body_between_its_rings() -> None:
    for top in (0.15, 0.3, 0.45):
        points = [[0, top, 0.03], [0, top - 0.8, 0.03]]
        through = hair.hair_guides(guides={"long": {"points": points, "normal": [0, 0, 1], "width": 0.02}})
        report = hair.hair_cards(through, body=ball(0.05, (0, 0, 0)))[1]
        assert len(report["warnings"]) == 1
        assert report["warnings"][0].startswith("strand long goes 1")
    inside = hair.hair_guides(guides={"lost": {"points": [[0, 0.03, 0], [0, -0.03, 0]], "width": 0.005}})
    report = hair.hair_cards(inside, body=ball(0.05, (0, 0, 0)))[1]
    assert report["warnings"] == ["strand lost lies inside the body over its whole length"]


def test_many_strands_in_the_skin_are_told_in_one_line() -> None:
    def lock(turn: float, depth: float) -> dict[str, Any]:
        out = np.array([math.sin(turn), 0, math.cos(turn)])
        down = [(0.04, 1.2), (0.02, 1.2), (0, 1.2), (-0.01, 1 - depth), (-0.02, 1 - depth)]
        points = [0.05 * larger * out + [0, y, 0] for y, larger in down]
        return {"points": points, "normal": out.tolist(), "width": 0.004}

    def found(count: int) -> list[str]:
        locks = {f"l{k:02}": lock(k * 0.4, 0.1 + 0.02 * (k == 1)) for k in range(count)}
        report = hair.hair_cards(hair.hair_guides(guides=locks), body=ball(0.05, (0, 0, 0)))[1]
        warnings: list[str] = report["warnings"]
        return warnings

    assert len(found(3)) == 3
    (told,) = found(14)
    assert told.startswith("14 strands (l00, l01, l02")
    assert "l11 and 2 more) go into the body, strand l01 the furthest: " in told


def strip_width(curves: Geometry, name: str) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Length share, width and thickness along a strip."""
    rows = curve_points(curves, name)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curves.point["position"][rows], axis=0), axis=1))]
    return along / along[-1], curves.point["curve_width"][rows], curves.point["curve_thickness"][rows]


def test_a_strip_says_how_wide_and_thick_it_is_along_its_length() -> None:
    lines = {"a": [[-0.02, 0.2, 0], [-0.02, 0, 0]], "b": [[0.02, 0.2, 0], [0.02, 0, 0]]}
    sheet, _ = surface.surface_loft(lines, ["a", "b"], columns=8, rows=4)
    across: Any = {"across": ["a", "b"], "root": 0}
    strips: Any = {
        "plain": across,
        "half": {**across, "width": 0.5},
        "full": {**across, "width": [0.5, 1, 1.5, 0.4]},
        "thick": {**across, "thickness": 0.6},
        "blade": {**across, "thickness": [0.2, 0.5, 0.1]},
    }
    curves, report = surface.surface_grid_curves(sheet, strips=strips, tilt_deg=0, steps=61)
    u, plain, natural = strip_width(curves, "plain")
    np.testing.assert_allclose(plain, 0.04, rtol=1e-3)
    np.testing.assert_allclose(natural, natural_thickness(0.04) * fullness(u), rtol=1e-3)
    np.testing.assert_allclose(strip_width(curves, "half")[1], 0.02, rtol=1e-3)
    _, full, _ = strip_width(curves, "full")
    np.testing.assert_allclose(np.interp([0, 1 / 3, 2 / 3, 1], u, full), [0.02, 0.04, 0.06, 0.016], rtol=2e-3)
    assert full.max() < 0.0601, "it never runs past what was given"
    assert (np.diff(full[u < 0.66]) > 0).all()
    np.testing.assert_allclose(strip_width(curves, "thick")[2], 0.6 * 0.04 * fullness(u), rtol=2e-3)
    np.testing.assert_allclose(np.interp([0, 0.5, 1], u, strip_width(curves, "blade")[2]), [0.008, 0.02, 0.004], 2e-3)
    assert report["strips"]["full"]["width_m"] == pytest.approx(0.06, rel=1e-2)
    whole, _ = surface.surface_grid_curves(sheet, strips={"x": across}, tilt_deg=0, steps=61, thickness=0.6)
    np.testing.assert_allclose(strip_width(whole, "x")[2], strip_width(curves, "thick")[2], rtol=1e-6)


def test_a_list_of_widths_says_itself_what_is_left_at_the_tip() -> None:
    strips: Any = {
        "flat": {"across": [0, 1], "width": [0.6, 1, 0.5]},
        "point": {"across": [2, 3], "width": [0.6, 1, 0]},
        "plain": {"across": [1, 2], "width": 0.8},
    }
    curves, _ = surface.surface_grid_curves(arc_shell(), strips=strips)
    cards, report = hair.hair_cards(curves, max_turn_deg=5)
    assert report["diagnostics"]["open_boundary_edges"] == 0
    assert end_width(cards, "flat")[0] == pytest.approx(0.5, abs=0.06)
    assert end_width(cards, "point")[0] == 0
    assert end_width(cards, "plain")[0] == 0
    # A width list ending at 0 is not tapered a second time, even under layer-level tip settings.
    for extra in ({}, {"tip": "blunt_cap"}, {"tip_width": 0.5}):
        swept, rep = hair.hair_cards(curves, max_turn_deg=5, **extra)
        assert rep["diagnostics"]["open_boundary_edges"] == 0
        u, width, _ = ring_sizes(swept, "point")
        assert width[-1] == 0
        assert float(np.interp(0.75, u, width)) / width.max() == pytest.approx(0.625, abs=0.03)


@pytest.mark.parametrize("key", ["width", "thickness"])
@pytest.mark.parametrize("given", [0, -1, [1], [0, 0], [1, -0.5]])
def test_widths_that_are_none_are_refused_by_their_name(key: str, given: object) -> None:
    strips: Any = {"lock": {"across": [0, 1], key: given}}
    with pytest.raises(ValueError, match=f"lock.*{key}.*(>= 0|above 0)"):
        surface.surface_grid_curves(arc_shell(), strips=strips)


def reach(cards: Geometry) -> tuple[float, float]:
    """How near to the axis of the shell cards come halfway down, and how far from it."""
    away = np.linalg.norm(cards.point["position"][abs(cards.point["curve_u"] - 0.5) < 0.1][:, [0, 2]], axis=1)
    return float(away.min()), float(away.max())


def test_the_surface_is_the_outside_of_the_cards() -> None:
    strips: Any = {"strip": {"across": [1.9, 2.1], "root": 0, "tip_width": 1}}
    for lift in (0, 0.01):
        curves, _ = surface.surface_grid_curves(arc_shell(), strips=strips, lift_m=lift, tilt_deg=0)
        thick = curves.point["curve_thickness"].max()
        inner, outer = reach(hair.hair_cards(curves)[0])
        assert outer == pytest.approx(RADIUS + lift, abs=1e-3)
        assert inner == pytest.approx(RADIUS + lift - thick, abs=1.5e-3)
        # A flat section has no thickness to sink by.
        assert reach(hair.hair_cards(curves, section="flat")[0])[1] == pytest.approx(RADIUS + lift, abs=1e-3)
    # What lies beside it and came from no surface keeps its guide in the middle.
    beside = lock(width=0.02, thickness=0.01)
    joined, _ = mesh.combine(a=curves, b=beside)
    own = hair.hair_cards(joined)[0]
    rows = np.unique(own.corner["point"][np.repeat(own.face["region/lock"], own.face["size"])])
    z = own.point["position"][rows, 2]
    assert (z.min(), z.max()) == pytest.approx((-0.005, 0.005), abs=2e-4)


def test_quad_chisel_tip_stays_flush_with_the_outer_surface() -> None:
    lines = {"a": [[-0.02, 0.2, 0], [-0.02, 0, 0]], "b": [[0.02, 0.2, 0], [0.02, 0, 0]]}
    sheet, _ = surface.surface_loft(lines, ["a", "b"], columns=8, rows=4)
    curves, _ = surface.surface_grid_curves(
        sheet, strips={"s": {"across": ["a", "b"], "root": 0}}, tilt_deg=0, away_from=[0, 0, -1]
    )
    cards, report = hair.hair_cards(curves, tip="quad_chisel")
    assert report["diagnostics"]["open_boundary_edges"] == 0
    outer = np.unique(cards.corner["point"][np.repeat(cards.face["region/outer"], cards.face["size"])])
    tip = outer[np.abs(cards.point["curve_u"][outer] - 1.0) < 1e-4]
    assert cards.point["position"][tip, 2].max() == pytest.approx(0.0, abs=2e-4)


def test_negative_guide_width_names_width_instead_of_thickness() -> None:
    with pytest.raises(ValueError, match=r"bad\.width must be nonnegative"):
        hair.hair_guides(guides={"bad": {"points": [[0, 0.2, 0], [0, 0, 0]], "width": -0.02}})


def test_grooves_open_towards_the_tip() -> None:
    def dips(grooves: int, u: float) -> NDArray[Any]:
        """Depths of the hollows in the outside of a card at a share of its length."""
        guides = lock(width=0.04, thickness=0.012, points=[[0, 0.2 * (1 - k / 10), 0] for k in range(11)])
        card, report = hair.hair_cards(guides, tip="blunt_cap", grooves=grooves)
        assert report["diagnostics"]["open_boundary_edges"] == 0
        assert report["diagnostics"]["nonmanifold_edges"] == 0
        outer = np.unique(card.corner["point"][np.repeat(card.face["region/outer"], card.face["size"])])
        at = card.point["position"][outer][np.abs(card.point["curve_u"][outer] - u) < 1e-4]
        z = at[np.argsort(at[:, 0]), 2]
        middle = z[1:-1]
        lower = (middle < z[:-2]) & (middle < z[2:])
        return np.asarray(np.minimum(z[:-2], z[2:])[lower] - middle[lower])

    for grooves in range(5):
        assert len(dips(grooves, 0.8)) == grooves
        assert (dips(grooves, 0.8) > 0.003).all()
        assert (dips(grooves, 0) < 0.001).all()
    for section, grooves in (("diamond", 1), ("crescent", 5)):
        with pytest.raises(ValueError, match=r"at most 4|must be an integer in .0, 4"):
            hair.hair_cards(lock(width=0.03), section=section, grooves=grooves)


def test_grooves_stay_open_across_a_fork_and_a_canopy_release() -> None:
    def dips(card: Geometry, u: float, region: str | None = None) -> NDArray[Any]:
        faces = card.face["region/outer"] & (True if region is None else card.face[f"region/{region}"])
        outer = np.unique(card.corner["point"][np.repeat(faces, card.face["size"])])
        at = card.point["position"][outer][np.abs(card.point["curve_u"][outer] - u) < 1e-4]
        z = at[np.argsort(at[:, 0]), 2]
        middle = z[1:-1]
        lower = (middle < z[:-2]) & (middle < z[2:])
        return np.asarray(np.minimum(z[:-2], z[2:])[lower] - middle[lower])

    trunk = {
        "points": [[0, 0.3, 0], [0, 0.225, 0], [0, 0.15, 0]],
        "normal": [0, 0, 1],
        "width": 0.06,
        "thickness": 0.014,
    }
    child = {"parent": "trunk", "branch_at": 2, "normal": [0, 0, 1], "width": 0.03, "thickness": 0.014}
    forked = hair.hair_guides(
        guides={
            "trunk": trunk,
            "left": {**child, "points": [[-0.025, 0.075, 0], [-0.03, 0.0, 0]]},
            "right": {**child, "points": [[0.025, 0.075, 0], [0.03, 0.0, 0]]},
        }
    )
    cards, report = hair.hair_cards(forked, tip="blunt_cap", grooves=2)
    assert report["diagnostics"]["open_boundary_edges"] == 0
    assert report["diagnostics"]["nonmanifold_edges"] == 0
    fork = report["forks"][0]
    junction_dips = dips(cards, fork["junction_u"])
    assert len(junction_dips) == 2
    assert (junction_dips > 0.002).all()
    release_dips = dips(cards, fork["release_end_u"], "left")
    assert len(release_dips) == 2
    assert (release_dips > 0.003).all()

    pair = hair.hair_guides(
        guides={
            name: {
                "points": [[x, 0.2 * (1 - k / 10), 0] for k in range(11)],
                "normal": [0, 0, 1],
                "width": 0.04,
                "thickness": 0.014,
            }
            for name, x in (("a", -0.02), ("b", 0.02))
        }
    )
    canopy, canopy_report = hair.hair_canopy(pair, split_u=0.5, tip="blunt_cap", grooves=2)
    assert canopy_report["diagnostics"]["open_boundary_edges"] == 0
    seam_end = canopy_report["seams"][0]["release_end_u"]
    canopy_dips = dips(canopy, seam_end, "a")
    assert len(canopy_dips) == 2
    assert (canopy_dips > 0.003).all()


@pytest.mark.parametrize("grooves", [3, 4])
def test_grooves_keep_monotonic_uv_and_zero_inverted_faces(grooves: int) -> None:
    def assert_outer_uv_monotonic(card: Geometry, u: float, region: str | None = None) -> None:
        faces = card.face["region/outer"] & (True if region is None else card.face[f"region/{region}"])
        mask = np.repeat(faces, card.face["size"])
        pts = card.corner["point"][mask]
        uv = card.corner["uv"][mask]
        at_u = np.abs(card.point["curve_u"][pts] - u) < 1e-4
        order = np.argsort(card.point["position"][pts[at_u], 0])
        u_vals = uv[at_u, 0][order]
        assert np.all(np.diff(u_vals) >= -1e-6)

    single, rep = hair.hair_cards(
        lock(width=0.04, thickness=0.014, points=[[0, 0.2 * (1 - k / 10), 0] for k in range(11)]),
        tip="blunt_cap",
        grooves=grooves,
    )
    assert all(zone["inverted_faces"] == 0 for zone in rep["diagnostics"]["zones"])
    assert_outer_uv_monotonic(single, 0.8)

    trunk = {
        "points": [[0, 0.3, 0], [0, 0.225, 0], [0, 0.15, 0]],
        "normal": [0, 0, 1],
        "width": 0.06,
        "thickness": 0.014,
    }
    child = {"parent": "trunk", "branch_at": 2, "normal": [0, 0, 1], "width": 0.03, "thickness": 0.014}
    forked = hair.hair_guides(
        guides={
            "trunk": trunk,
            "left": {**child, "points": [[-0.025, 0.075, 0], [-0.03, 0.0, 0]]},
            "right": {**child, "points": [[0.025, 0.075, 0], [0.03, 0.0, 0]]},
        }
    )
    _, fork_rep = hair.hair_cards(forked, tip="blunt_cap", grooves=grooves)
    assert fork_rep["diagnostics"]["open_boundary_edges"] == 0
    assert fork_rep["diagnostics"]["nonmanifold_edges"] == 0
    assert all(zone["inverted_faces"] == 0 for zone in fork_rep["diagnostics"]["zones"])

    pair = hair.hair_guides(
        guides={
            name: {
                "points": [[x, 0.2 * (1 - k / 10), 0] for k in range(11)],
                "normal": [0, 0, 1],
                "width": 0.04,
                "thickness": 0.014,
            }
            for name, x in (("a", -0.02), ("b", 0.02))
        }
    )
    canopy, canopy_rep = hair.hair_canopy(pair, split_u=0.5, tip="blunt_cap", grooves=grooves)
    assert all(zone["inverted_faces"] == 0 for zone in canopy_rep["diagnostics"]["zones"])
    assert_outer_uv_monotonic(canopy, 0.8, "a")
