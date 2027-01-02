"""Hair written for one side, ends with an outline, and layers that come out through one another."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import hair, mesh, rig, skin, surface
from tests.algorithms.test_strips import arc_shell, curve_points, geometry

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from kata import Geometry

FLIP = np.array([-1.0, 1.0, 1.0])
LINES: dict[str, Any] = {
    "ear.L": [[0.1, 0.2, 0], [0.1, 0.1, 0], [0.12, 0, 0]],
    "side.L": [[0.07, 0.2, -0.07], [0.07, 0.1, -0.08], [0.08, 0, -0.09]],
    "back": [[0, 0.2, -0.1], [0, 0.1, -0.11], [0, 0, -0.12]],
}
LOCKS: dict[str, Any] = {
    "a.L": {
        "across": ["ear.L", ["side.L", 0.2]],
        "tip": [["ear.L", 0.1], 1],
        "curl_deg": 20,
        "cut": [[0, 1], [0.3, 0.8], [1, 0.9]],
    },
    "b.L": {"across": ["side.L", ["back", -0.2]]},
    "m": {"across": [["back", -0.3], ["back", 0.3]]},
}


def cape() -> Geometry:
    shell: Geometry = surface.surface_loft(LINES, list(LINES), columns=8, rows=4, mirror=True)[0]
    return shell


def strips(shell: Geometry, locks: dict[str, Any]) -> Geometry:
    curves: Geometry = surface.surface_grid_curves(shell, strips=locks, mirror=True)[0]
    return curves


def line(curves: Geometry, name: str) -> NDArray[Any]:
    at: NDArray[Any] = curves.point["position"][curve_points(curves, name)]
    return at


def vertices(cards: Geometry, name: str) -> NDArray[Any]:
    corners = np.repeat(cards.face[f"region/{name}"], cards.face["size"])
    at: NDArray[Any] = cards.point["position"][np.unique(cards.corner["point"][corners])]
    return at


def same_points(one: NDArray[Any], other: NDArray[Any], atol: float) -> bool:
    away = np.linalg.norm(one[:, None] - other[None], axis=2)
    return bool(max(away.min(axis=0).max(), away.min(axis=1).max()) < atol)


def test_one_side_is_written_and_the_other_is_its_mirror_image() -> None:
    curves, report = surface.surface_grid_curves(cape(), strips=LOCKS, mirror=True)
    assert report["lines"] == ["ear.L", "side.L", "back", "side.R", "ear.R"]
    assert set(report["strips"]) == {"a.L", "a.R", "b.L", "b.R", "m"}
    cards, report = hair.hair_cards(curves, tip="blunt_cap")
    assert report["warnings"] == []
    for name in ("a", "b"):
        np.testing.assert_allclose(line(curves, f"{name}.L") * FLIP, line(curves, f"{name}.R"), atol=2e-6)
        assert same_points(vertices(cards, f"{name}.L") * FLIP, vertices(cards, f"{name}.R"), atol=1e-4), (
            "the end is cut the same way seen from the other side"
        )


def test_the_other_side_differs_only_where_it_says_so_and_follows_in_the_rest() -> None:
    def ends(locks: dict[str, Any]) -> dict[str, NDArray[Any]]:
        curves = strips(cape(), locks)
        return {
            name.removeprefix("region/"): line(curves, name.removeprefix("region/"))
            for name in curves.edge
            if name.startswith("region/")
        }

    wild = {**LOCKS, "b.R": {"curl_deg": 40}, "a.R": None}
    before = ends(wild)
    assert set(before) == {"a.L", "b.L", "b.R", "m"}
    away = np.linalg.norm(before["b.L"] * FLIP - before["b.R"], axis=1)
    assert away[0] < 1e-6
    assert away[-1] > 0.01

    moved = {**wild, "b.L": {"across": ["side.L", ["back", -0.2]], "tip": ["side.L", 0.8]}}
    after = ends(moved)
    # The right one keeps its own curl and takes the new tip.
    assert np.linalg.norm(after["b.R"][-1] - before["b.R"][-1]) > 0.02
    own = ends({**LOCKS, "b.L": {**moved["b.L"], "curl_deg": 40}})
    np.testing.assert_allclose(after["b.R"], own["b.R"], atol=1e-6)


def test_the_other_side_follows_in_all_it_does_not_say_even_when_it_moves() -> None:
    right = {"across": [["back", 0.4], ["ear.R", -0.3]], "tip": None}
    curves, report = surface.surface_grid_curves(cape(), strips={**LOCKS, "a.R": right}, mirror=True)
    whole = {**LOCKS["a.L"], "across": right["across"], "cut": [[0, 0.9], [0.7, 0.8], [1, 1]]}
    del whole["tip"]
    alone, _ = surface.surface_grid_curves(cape(), strips={"x": whole})
    np.testing.assert_allclose(line(curves, "a.R"), line(alone, "x"), atol=1e-6)
    np.testing.assert_allclose(
        curves.point["curve_cut"][curve_points(curves, "a.R")], alone.point["curve_cut"], atol=1e-6
    )
    assert report["sides"] == {"mirrored": ["b.R"], "own": {"a.R": ["across", "tip"]}, "left_out": []}


def test_the_tip_moves_along_where_only_the_place_is_another() -> None:
    """The tip of `a.L` lies 0.25 beside its middle, and so does that of the lock it is on the other side."""
    moved: Any = {"across": [["back", 0.4], ["ear.R", -0.3]]}
    curves, report = surface.surface_grid_curves(cape(), strips={**LOCKS, "a.R": moved}, mirror=True)
    usual, _ = surface.surface_grid_curves(cape(), strips=LOCKS, mirror=True)

    def sideways(made: Geometry, name: str) -> float:
        at = line(made, name)
        turn = np.arctan2(at[:, 0], at[:, 2] + 0.02)
        return float(turn[-1] - turn[0])

    assert line(curves, "a.R")[0] != pytest.approx(line(usual, "a.R")[0], abs=5e-3)
    assert sideways(curves, "a.R") == pytest.approx(sideways(usual, "a.R"), abs=0.12)
    assert report["sides"]["own"] == {"a.R": ["across"]}
    # A tip of its own stays where it is put.
    own: Any = {**moved, "tip": ["ear.R", 0.9]}
    there, _ = surface.surface_grid_curves(cape(), strips={**LOCKS, "a.R": own}, mirror=True)
    alone, _ = surface.surface_grid_curves(cape(), strips={"x": {**LOCKS["a.L"], **own}})
    np.testing.assert_allclose(line(there, "a.R")[-1], line(alone, "x")[-1], atol=1e-4)


def test_none_gives_back_the_usual_value() -> None:
    curves = strips(cape(), {**LOCKS, "a.R": {"cut": None, "curl_deg": None}})
    assert not curves.point["curve_cut"][curve_points(curves, "a.R")].any()
    plain = strips(cape(), {"a.L": {key: LOCKS["a.L"][key] for key in ("across", "tip")}})
    np.testing.assert_allclose(line(curves, "a.R"), line(plain, "a.R"), atol=1e-6)


def test_the_left_side_follows_if_only_the_right_one_is_drawn() -> None:
    locks = {"b.R": {"across": [["back", 0.2], "side.R"], "curl_deg": 30}, "b.L": {"curl_deg": 10}}
    curves, report = surface.surface_grid_curves(cape(), strips=locks, mirror=True)
    assert line(curves, "b.L")[0] == pytest.approx(line(curves, "b.R")[0] * FLIP, abs=1e-6)
    assert report["sides"]["own"] == {"b.L": ["curl_deg"]}


def test_a_line_of_the_other_side_may_differ_in_a_point() -> None:
    """The right line follows the left one but for its lowest point."""
    changed = {**LINES, "ear.R": {"controls": {"2": [-0.2, 0, 0]}}}
    moved = {**LINES, "ear.L": [[0.09, 0.2, 0], [0.09, 0.1, 0], [0.11, 0, 0]], "ear.R": changed["ear.R"]}
    for lines in (changed, moved):
        shell, report = surface.surface_loft(lines, list(LINES), columns=8, rows=4, mirror=True)
        assert report["sides"] == {"mirrored": ["side.R"], "own": {"ear.R": ["controls"]}, "left_out": []}
        left, right = (
            shell.point["position"][np.unique(shell.edge["point"][shell.edge[f"region/{name}"]])]
            for name in ("ear.L", "ear.R")
        )
        top, foot = left[left[:, 1].argmax()], right[right[:, 1].argmin()]
        assert right[right[:, 1].argmax()] == pytest.approx(top * FLIP, abs=1e-5)
        assert foot[0] == pytest.approx(-0.2, abs=1e-5)
    redrawn = {**LINES, "ear.R": [[-0.1, 0.2, 0], [-0.1, 0.1, 0], [-0.1, 0, 0]]}
    _, report = surface.surface_loft(redrawn, list(LINES), columns=8, rows=4, mirror=True)
    assert report["sides"]["own"] == {"ear.R": ["all points"]}
    wrong = {**LINES, "ear.R": {"controls": {"5": [-0.2, 0, 0]}}}
    with pytest.raises(ValueError, match=r"line ear\.R has no point '5'; its points are 0, 1, 2"):
        surface.surface_loft(wrong, list(LINES), columns=8, rows=4, mirror=True)
    with pytest.raises(ValueError, match=r"curves\.ear\.R needs 'controls'"):
        surface.surface_loft({**LINES, "ear.R": {"controls": None}}, list(LINES), columns=8, rows=4, mirror=True)
    half, report = surface.surface_loft({**LINES, "ear.R": None}, list(LINES), columns=8, rows=4, mirror=True)
    assert report["sides"]["left_out"] == ["ear.R"]
    assert "region/ear.R" not in half.edge
    assert "region/side.R" in half.edge


@pytest.mark.parametrize(
    ("locks", "message"),
    [
        ({"b.L": LOCKS["b.L"], "bb.R": None}, "'bb.R' is None.*no 'bb.L'.*did you mean 'b.R'"),
        ({"b.L": LOCKS["b.L"], "bb.R": {"curl_deg": 3}}, "'bb.R' gives no `across`.*did you mean 'b.R'"),
        ({"bL": LOCKS["b.L"]}, "cannot tell the side of 'bL'; write it like"),
        ({"b.L": {"across": ["ear.L", "side.L", "back"]}}, "strip b.L: `across` takes two places"),
        ({"b.L": {"across": "ear.L"}}, "strip b.L: `across` takes two places"),
        (
            {"b.L": {"across": ["ear.L", "side.L"], "cut": [[1, 0.8]]}},
            r"b\.L: `cut` takes 2 to 6 corners.*not \[\[1, 0.8\]\]",
        ),
        ({"b.L": {"across": ["side.L", "ear.L"]}}, "strip b.R: .*'b.R' is the mirror image of 'b.L'|strip b.L: "),
    ],
)
def test_what_cannot_be_mirrored_is_named_by_what_was_written(locks: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        strips(cape(), locks)


def test_a_flat_cut_names_the_strip_and_the_first_invalid_corner() -> None:
    with pytest.raises(TypeError, match=r"b\.L.*cut\[0\].*sequence of 2 components.*got 1"):
        strips(cape(), {"b.L": {"across": ["ear.L", "side.L"], "cut": [1, 0.8]}})


def test_places_in_the_wrong_order_are_told_in_the_right_one() -> None:
    locks: Any = {**LOCKS, "a.R": {"across": ["ear.R", "side.R"]}}
    with pytest.raises(ValueError, match=r"strip a\.R: .*write \[\"side\.R\", \"ear\.R\"\]") as caught:
        strips(cape(), locks)
    assert "ear.L, side.L, back, side.R, ear.R" in str(caught.value)


def test_an_error_in_a_mirror_image_says_whose_it_is() -> None:
    lines = {"ear": LINES["ear.L"], "side": LINES["side.L"], "back": LINES["back"]}
    shell, _ = surface.surface_loft(lines, list(lines), columns=8, rows=4)
    with pytest.raises(ValueError, match=r"a\.R.*\('a\.R' is the mirror image of 'a\.L'\)"):
        strips(shell, {"a.L": {"across": ["ear", "side"]}})
    with pytest.raises(ValueError, match=r"'b\.R' gives no `across`; with mirror=True it would follow 'b\.L'"):
        surface.surface_grid_curves(shell, strips={"b.L": {"across": ["ear", "side"]}, "b.R": {"curl_deg": 3}})
    with pytest.raises(ValueError, match=r"no name says a side"):
        surface.surface_loft(lines, list(lines), columns=8, rows=4, mirror=True)
    with pytest.raises(ValueError, match=r"'ear\.L' and its opposite are there, 'side\.R' is not"):
        surface.surface_loft(LINES, ["ear.L", "side.L", "back", "ear.R"], columns=8, rows=4, mirror=True)


def test_what_would_lie_on_itself_is_named() -> None:
    over = {"x.L": {"across": [["back", -0.4], ["back", 0.3]]}, "y.L": {"across": [["side.L", 0.5], ["back", 0.1]]}}
    _, report = surface.surface_grid_curves(cape(), strips=over, mirror=True)
    (warning,) = report["warnings"]
    assert warning.startswith("strip x.R lies on x.L")
    beside = {"m": LOCKS["m"], "q": {"across": ["ear.L", "side.L"]}, "p": {"across": ["side.L", ["back", -0.1]]}}
    _, report = surface.surface_grid_curves(cape(), strips=beside, mirror=True)
    (warning,) = report["warnings"]
    assert "as q.L does: q, p. If one is meant for one side only, name it q.L and give" in warning
    assert report["sides"]["mirrored"] == []
    middle: Any = {"g.L": {"points": [[0, 0.2, 0], [0.002, 0, 0]], "width": 0.02}}
    with pytest.raises(ValueError, match=r"'g\.R' would lie on 'g\.L'"):
        hair.hair_guides(guides=middle, mirror=True)


def test_the_other_side_lies_on_its_own_surface() -> None:
    wide = [[x * -1.3, y, z] for x, y, z in LINES["ear.L"]]
    lines = {**LINES, "ear.R": wide}
    shell, _ = surface.surface_loft(lines, list(LINES), columns=8, rows=4, mirror=True)
    curves = strips(shell, LOCKS)
    assert line(curves, "a.R")[0, 0] < line(curves, "a.L")[0, 0] * -1 - 0.005


def test_a_step_keeps_the_ids_of_the_other_side_when_one_lock_changes(tmp_path: Path) -> None:
    c = kata.Character(kata.Library(tmp_path)).apply(
        surface.surface_loft, "shell", curves=LINES, sections=list(LINES), columns=8, rows=4, mirror=True, id="shell"
    )
    c = c.apply(surface.surface_grid_curves, "lines", surface=kata.Live("shell"), strips=LOCKS, mirror=True, id="lines")
    c = c.apply(hair.hair_cards, "cards", guides=kata.Live("lines"), id="cards")
    d = c.revise("lines", strips={**LOCKS, "b.R": {"curl_deg": 40}})
    before, after = geometry(c, "lines"), geometry(d, "lines")
    np.testing.assert_array_equal(before.point["id"], after.point["id"])
    np.testing.assert_array_equal(line(before, "b.L"), line(after, "b.L"))
    assert np.linalg.norm(line(before, "b.R")[-1] - line(after, "b.R")[-1]) > 0.01


@pytest.mark.parametrize(
    ("locks", "message"),
    [
        ({"q": {"curl_deg": 3}}, "'q' gives no `across`"),
        ({"q.L": {"curl_deg": 3}}, "'q.L' gives no `across`, and there is no 'q.R' that it could follow$"),
        ({"q.L": {"across": [0, 1]}}, "q.L.*number"),
    ],
)
def test_a_lock_without_another_side_to_come_from_is_named(locks: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        strips(cape(), locks)


def test_guides_written_for_one_side() -> None:
    guides: Any = {
        "g.L": {
            "points": [[0.05, 0.2, 0], [0.06, 0.1, 0.01], [0.05, 0, 0.03]],
            "width": 0.03,
            "normal": [0, 0, 1],
            "twist": 20,
            "cut": [[0, 1], [1, 0.8]],
        }
    }
    curves = hair.hair_guides(guides=guides, mirror=True)
    cards, _ = hair.hair_cards(curves, tip="blunt_cap")
    assert same_points(vertices(cards, "g.L") * FLIP, vertices(cards, "g.R"), atol=1e-5)
    turned, _ = mesh.mirror(hair.hair_guides(guides=guides))
    assert same_points(vertices(hair.hair_cards(turned, tip="blunt_cap")[0], "g.R"), vertices(cards, "g.R"), atol=1e-5)
    away: Any = {"points": [[-0.07, 0.2, 0], [-0.08, 0, 0.03]]}
    moved = hair.hair_guides(guides={**guides, "g.R": away}, mirror=True)
    rows = curve_points(moved, "g.R")
    assert moved.point["curve_width"][rows] == pytest.approx(0.03)
    assert moved.point["curve_twist"][rows] == pytest.approx(-20)
    other = hair.hair_guides(guides={**guides, "g.R": {"width": 0.02}}, mirror=True)
    assert other.point["curve_width"][curve_points(other, "g.R")].max() == pytest.approx(0.02)
    np.testing.assert_allclose(line(other, "g.R"), line(curves, "g.R"))
    assert "region/g.R" not in hair.hair_guides(guides={**guides, "g.R": None}, mirror=True).edge


def test_a_guide_that_branches_and_leans_is_mirrored_whole() -> None:
    lean = [0.6, 0, 0.8]
    guides: Any = {
        "g.L": {"points": [[0.05, 0.2, 0], [0.06, 0.1, 0.01]], "width": 0.03, "normal": lean, "cut": None},
        "tip.L": {"points": [[0.07, 0, 0]], "parent": "g.L", "normal": lean, "width": 0.02},
    }
    both = hair.hair_guides(guides=guides, mirror=True)
    for name in ("g", "tip"):
        left, right = curve_points(both, f"{name}.L"), curve_points(both, f"{name}.R")
        for column in ("position", "curve_normal"):
            np.testing.assert_allclose(both.point[column][left] * FLIP, both.point[column][right], atol=1e-6)
    with pytest.raises(ValueError, match=r"tip\.R.*'tip\.R' is the mirror image of 'tip\.L'"):
        hair.hair_guides(guides={**guides, "g.R": None}, mirror=True)


def closed(cards: Geometry) -> bool:
    corner, size = cards.corner["point"], cards.face["size"]
    ends = np.cumsum(size)
    after = np.arange(len(corner)) + 1
    after[ends - 1] = ends - size
    sides = np.column_stack([corner, corner[after]])
    each, count = np.unique(sides, axis=0, return_counts=True)
    return bool((count == 1).all() and {tuple(s) for s in each} == {tuple(s) for s in each[:, ::-1]})


CUTS: dict[str, list[list[float]]] = {
    "aslant": [[0, 1], [1, 0.8]],
    "hollow": [[0, 1], [0.5, 0.82], [1, 0.97]],
    "three": [[0, 0.95], [0.22, 0.75], [0.5, 1], [0.72, 0.8], [1, 0.92]],
    # The columns of the section have to come from far.
    "beside": [[0, 1], [0.49, 0.8], [0.66, 1], [0.84, 0.82], [1, 0.95]],
}


@pytest.mark.parametrize("cut", CUTS.values(), ids=list(CUTS))
@pytest.mark.parametrize("lines", [(-60, -30, 0, 30, 60), (60, 30, 0, -30, -60)], ids=["outward", "inward"])
def test_an_end_follows_its_outline_from_left_to_right_whichever_way_the_lines_run(
    cut: list[list[float]], lines: tuple[float, ...]
) -> None:
    curves, _ = surface.surface_grid_curves(arc_shell(angles=lines), strips={"lock": {"across": [1, 3], "cut": cut}})
    cards, report = hair.hair_cards(curves, tip="blunt_cap")
    assert closed(cards)
    assert report["diagnostics"]["nonmanifold_edges"] == 0
    assert all(zone["inverted_faces"] == 0 for zone in report["diagnostics"]["zones"])
    outer = np.repeat(cards.face["region/outer"], cards.face["size"])
    at = cards.point["position"][np.unique(cards.corner["point"][outer])].astype(float)
    # The lock is a flat card, 0.1 m wide, over a sixth of a cylinder. Seen from outside, +x is on the right.
    side = at[:, 0] / 0.1 + 0.5
    reached = 1 - at[:, 1] / 0.2
    for across, along in cut:
        assert np.hypot(side - across, reached - along).min() < 0.02, f"a corner at {across} of its width"
        assert reached[np.abs(side - across) < 0.05].max() < along + 0.04
    # A look through each hollow meets nothing, not even the faces that close the end.
    for across, along in cut[1:-1]:
        if along < 0.9:
            for down, meets in ((along + 0.05, False), (along - 0.05, True)):
                eye = [(across - 0.5) * 0.1, 0.2 * (1 - down), 0.5]
                hits = mesh.ray_hits(cards, [eye], [[0, 0, -1]])
                assert bool(len(hits["point"])) == meets


@pytest.mark.parametrize(("section", "grooves"), [("crescent", 0), ("diamond", 0), ("crescent", 1), ("crescent", 3)])
def test_hollows_are_open_right_through_whatever_the_section(section: Any, grooves: int) -> None:  # noqa: ANN401
    for cut in CUTS.values():
        guides: Any = {"k": {"points": [[0, 0.2, 0], [0, 0.1, 0], [0, 0, 0]], "width": 0.03, "normal": [0, 0, 1]}}
        guides["k"]["cut"] = cut
        cards, _ = hair.hair_cards(hair.hair_guides(guides=guides), section=section, grooves=grooves)
        assert closed(cards)
        for (across, along), (before, _), (after, _) in zip(cut[1:-1], cut, cut[2:], strict=False):
            if along < 0.9:
                assert before < across < after
                eyes = [[(across - 0.5) * 0.03, 0.2 * (1 - along - down), 0.5] for down in (0.02, 0.05, 0.1)]
                assert len(mesh.ray_hits(cards, eyes, [[0, 0, -1]] * 3)["point"]) == 0


def test_a_cut_end_hangs_on_the_chain_of_its_own_lock() -> None:
    def lock(x: float, cut: list[list[float]] | None) -> dict[str, Any]:
        points = [[x, 0.2, 0], [x * 1.2, 0.1, 0.01], [x * 1.2, 0, 0.02]]
        end: dict[str, Any] = {"tip_width": 1} if cut is None else {"cut": cut}
        return {"points": points, "width": 0.03, "normal": [0, 0, 1], **end}

    skeleton = rig.append_chains(chains=[[("head", [0, 0.25, 0])]])
    for cut in (None, *CUTS.values()):
        guides: Any = {"a.L": lock(0.03, cut), "b.L": lock(0.065, cut)}
        cards, _ = hair.hair_cards(hair.hair_guides(guides=guides, mirror=True))
        made, report = rig.cluster_chains(cards, skeleton, parent="head", chains={"side": {"strands": "*", "count": 2}})
        held = {side: sorted(row["strands"]) for side, row in report["chains"].items()}
        assert held == {"side.L": ["a.L", "b.L"], "side.R": ["a.R", "b.R"]}
        bound, _ = skin.bind_chains(cards, made["skeleton"], chains=made["chains"])
        names = np.array(made["skeleton"].names)
        for side, other in ((".L", ".R"), (".R", ".L")):
            faces = cards.face[f"region/a{side}"] | cards.face[f"region/b{side}"]
            points = np.unique(cards.corner["point"][np.repeat(faces, cards.face["size"])])
            on_other = np.char.find(names, other) >= 0
            astray = on_other[bound.point["skin_joint"][points]] * bound.point["skin_weight"][points]
            assert astray.sum(axis=1).max() < 1e-6, (cut, side)


def test_the_shapes_of_a_cut_end_move_with_it() -> None:
    guides = hair.hair_guides(
        guides={"k": {"points": [[0, 0.2, 0], [0, 0.1, 0], [0, 0, 0]], "width": 0.03, "cut": CUTS["hollow"]}}
    )
    # Sways the more, the lower a point lies.
    sway = np.zeros_like(guides.point["position"])
    sway[:, 0] = 0.1 * (0.2 - guides.point["position"][:, 1])
    cards, _ = hair.hair_cards(guides.replace(point={"morph/sway": sway}))
    moved = cards.point["morph/sway"][:, 0]
    np.testing.assert_allclose(moved, 0.1 * (0.2 - cards.point["position"][:, 1]), atol=2e-4)


def test_a_cut_keeps_the_width_of_the_lock_and_a_plain_end_stays_as_it_was() -> None:
    def width(strip: dict[str, Any]) -> float:
        curves, _ = surface.surface_grid_curves(arc_shell(), strips={"lock": {"across": [1, 3], **strip}})
        cards, _ = hair.hair_cards(curves, tip="blunt_cap")
        low = cards.point["position"][:, 1] < 0.015
        return float(np.ptp(cards.point["position"][low, 0]))

    assert width({"cut": [[0, 1], [1, 0.95]]}) > 0.08
    assert width({"cut": [[0, 1], [1, 0.95]], "tip_width": 0.3}) < 0.07


@pytest.mark.parametrize(
    ("cut", "message"),
    [
        ([[0, 1]], "cut"),
        ([[0.1, 1], [1, 1]], "cut"),
        ([[0, 1], [0.5, 1], [0.4, 1], [1, 1]], "cut"),
        ([[0, 1], [1, 1.2]], "cut"),
        ([[0, 1], [1, 0]], "cut"),
    ],
)
def test_an_outline_that_is_none_is_refused_with_the_name_of_the_lock(cut: list[list[float]], message: str) -> None:
    with pytest.raises(ValueError, match=rf"lock.*{message}"):
        surface.surface_grid_curves(arc_shell(), strips={"lock": {"across": [1, 3], "cut": cut}})
    with pytest.raises(ValueError, match=rf"lock.*{message}"):
        hair.hair_guides(guides={"lock": {"points": [[0, 0.1, 0], [0, 0, 0]], "width": 0.02, "cut": cut}})


def test_a_cut_is_named_as_the_reason_why_nothing_narrows() -> None:
    guide: Any = {"points": [[0, 0.2, 0], [0, 0, 0]], "width": 0.03, "taper_from": 0.8, "cut": [[0, 1], [1, 0.9]]}
    with pytest.raises(ValueError, match="its `cut` goes across the whole width; give it a `tip_width` below 1"):
        hair.hair_cards(hair.hair_guides(guides={"k": guide}))


def test_an_outline_with_more_corners_than_the_section_has_points_names_the_lock() -> None:
    cut = [[0, 1], [0.2, 0.9], [0.4, 1], [0.6, 0.9], [0.8, 1], [1, 0.9]]
    curves, _ = surface.surface_grid_curves(arc_shell(), strips={"lock": {"across": [1, 3], "cut": cut}})
    with pytest.raises(ValueError, match=r"strand lock: .*6 corners.*crescent.*5 points"):
        hair.hair_cards(curves)


def test_a_canopy_cuts_the_ends_of_its_locks() -> None:
    guides: Any = {
        f"g{k}": {
            "points": [[0.03 * k, 0.2, 0], [0.03 * k, 0.1, 0.02], [0.03 * k, 0, 0.03]],
            "width": 0.03,
            "normal": [0, 0, 1],
            **({"cut": [[0, 1], [1, 0.7]]} if k == 1 else {}),
        }
        for k in range(3)
    }
    cards, _ = hair.hair_canopy(hair.hair_guides(guides=guides), tip="blunt_cap")
    at = vertices(cards, "g1")
    left, right = (at[np.abs(at[:, 0] - x) < 0.004, 1].min() for x in (0.018, 0.042))
    assert left == pytest.approx(0, abs=0.01)
    assert right == pytest.approx(0.06, abs=0.015)


def test_a_strand_without_a_cut_stays_whole_beside_one_that_has_it() -> None:
    def cut(strips: Any) -> Geometry:  # noqa: ANN401
        curves: Geometry = surface.surface_grid_curves(arc_shell(), strips=strips)[0]
        return curves

    plain = cut({"plain": {"across": [0, 1]}})
    joined, _ = mesh.combine(a=cut({"cut": {"across": [2, 3], "cut": [[0, 1], [1, 0.8]]}}), b=plain)
    beside = vertices(hair.hair_cards(joined)[0], "plain")
    assert same_points(beside, vertices(hair.hair_cards(plain)[0], "plain"), atol=1e-6)


def layers(bulge: float, *, root: float = 0, cover: bool = True, count: int = 1) -> dict[str, Any]:
    """Locks under two others, pushed out by `bulge` in the middle of their length and by `root` at their root."""
    over, _ = surface.surface_grid_curves(
        arc_shell(), strips={"left": {"across": [0, 2]}, "right": {"across": [2, 4]}}, lift_m=0.01
    )
    shield, _ = hair.hair_cards(over, tip="blunt_cap")
    shield = shield.replace(face={"region/hair": np.ones(len(shield.face["size"]), dtype=bool)})
    ups = [(0.2, root), (0.15, root), (0.1, bulge), (0.05, 0), (0, 0)]

    def lock(turn: float) -> dict[str, Any]:
        out = np.array([math.sin(turn), 0, math.cos(turn)])
        points = [(0.1 + more) * out + [0, y, 0] for y, more in ups]
        return {"points": points, "width": 0.01, "normal": out.tolist()}

    under = hair.hair_guides(guides={f"u{7 + k}": lock(math.radians(-30 + 4 * k)) for k in range(count)})
    report: dict[str, Any] = hair.hair_cards(under, cover=shield if cover else None)[1]
    return report


def test_a_lock_that_comes_out_through_the_layer_over_it_is_named_with_the_one_it_comes_through() -> None:
    assert layers(0)["warnings"] == []
    assert layers(0)["cover"] == {"strands": 1, "under": 1, "outside": 0}
    assert layers(0.04, cover=False)["warnings"] == []
    assert "cover" not in layers(0.04, cover=False)
    (warning,) = layers(0.04)["warnings"]
    assert warning.startswith("strand u7 lies outside left of the cover from 0.")
    start, end = (float(word) for word in warning.split("from ")[1].split(" of its")[0].split(" to "))
    assert 0.25 < start < 0.5 < end < 0.75
    height = float(warning.split("up to ")[1].removesuffix(" mm"))
    assert 15 < height < 35
    # Lying on it is not coming through it.
    first = next(found for bulge in np.arange(0.005, 0.03, 0.0002) if (found := layers(bulge)["warnings"]))
    assert 1 <= float(first[0].split("up to ")[1].removesuffix(" mm")) < 1.6


def test_a_lock_that_lies_outside_from_its_root_on_is_named_too() -> None:
    (warning,) = layers(0.025, root=0.025)["warnings"]
    assert warning.startswith("strand u7 lies outside left of the cover from 0.00 to 0.")
    assert layers(0.025, root=0.025)["cover"] == {"strands": 1, "under": 1, "outside": 1}


def test_many_locks_outside_are_told_in_one_line() -> None:
    report = layers(0.04, count=5)
    (warning,) = report["warnings"]
    assert warning.startswith("5 strands (u10, u11, u7, u8, u9) lie outside the cover, strand ")
    assert report["cover"]["outside"] == 5


def test_a_cover_that_is_nowhere_near_says_so() -> None:
    line = {"points": [[0, 0.2, 0], [0, 0, 0]], "width": 0.02, "normal": [0, 0, 1]}
    far = {**line, "points": [[1, 0.2, 0], [1, 0, 0]]}
    cards, other = (hair.hair_guides(guides={"a": each}) for each in (line, far))
    report = hair.hair_cards(cards, cover=hair.hair_cards(other)[0])[1]
    assert report["cover"] == {"strands": 1, "under": 0, "outside": 0}
    assert "tells nothing about them" in report["warnings"][0]


def test_an_edge_that_shows_is_named_where_the_middle_lies_well() -> None:
    def under(x: float) -> dict[str, Any]:
        over = {"points": [[0, 0.2, 0.012], [0, 0, 0.012]], "width": 0.04, "thickness": 0.006, "normal": [0, 0, 1]}
        beside = {**over, "points": [[0.06, 0.2, 0.005], [0.06, 0, 0.005]]}
        shield, _ = hair.hair_cards(hair.hair_guides(guides={"e": over, "f": beside}), tip="blunt_cap")
        shield = shield.replace(face={"region/hair": np.ones(len(shield.face["size"]), dtype=bool)})
        # It leans outwards to that side, over the lock beside.
        low: Any = {"points": [[x, 0.2, 0.008], [x, 0, 0.008]], "width": 0.05, "thickness": 0.002}
        lock = hair.hair_guides(guides={"u": {**low, "normal": [0, 0, 1], "twist": 10.0}})
        report: dict[str, Any] = hair.hair_cards(lock, tip="blunt_cap", cover=shield)[1]
        return report

    assert under(0)["warnings"] == []
    assert under(0)["cover"] == {"strands": 1, "under": 1, "outside": 0}
    (warning,) = under(0.018)["warnings"]
    assert warning.startswith("strand u has an edge outside f of the cover from 0.")
    assert under(0.018)["cover"] == {"strands": 1, "under": 1, "outside": 1}


def test_a_layer_that_faces_the_other_way_is_no_cover() -> None:
    """The back of a thin tail does not lie over its front."""
    back = {"points": [[0, 0.2, -0.01], [0, 0, -0.01]], "width": 0.04, "normal": [0, 0, -1]}
    front = {"points": [[0, 0.2, 0.01], [0, 0, 0.01]], "width": 0.02, "normal": [0, 0, 1]}
    shield, _ = hair.hair_cards(hair.hair_guides(guides={"back": back}), tip="blunt_cap")
    report = hair.hair_cards(hair.hair_guides(guides={"front": front}), cover=shield)[1]
    assert report["cover"] == {"strands": 1, "under": 0, "outside": 0}
    turned = hair.hair_guides(guides={"front": {**front, "normal": [0, 0, -1]}})
    assert hair.hair_cards(turned, cover=shield)[1]["cover"]["under"] == 1


def test_a_lock_that_passes_beside_the_layer_over_it_is_not_named() -> None:
    over = hair.hair_guides(
        guides={"e": {"points": [[0, 0.2, 0.02], [0, 0.1, 0.02], [0, 0, 0.02]], "width": 0.03, "normal": [0, 0, 1]}}
    )
    shield, _ = hair.hair_cards(over, tip="blunt_cap")
    past = [[0, 0.2, 0], [0.005, 0.15, 0], [0.04, 0.1, 0], [0.04, 0.05, 0.04], [0.04, 0, 0.04]]
    under = hair.hair_guides(guides={"u": {"points": past, "width": 0.01, "normal": [0, 0, 1]}})
    assert hair.hair_cards(under, cover=shield)[1]["warnings"] == []


def test_both_sides_of_a_tube_and_a_strip_over_its_seam() -> None:
    def around(radius: float, y: float) -> dict[str, Any]:
        """A ring that starts behind and runs round by +x."""
        turns = np.arange(8) * np.pi / 4
        # Its points are poles, and the curve runs inside them.
        radius *= 6 / (4 + 2 * np.cos(np.pi / 4))
        points = {str(k): [radius * np.sin(t), y, -radius * np.cos(t)] for k, t in enumerate(turns)}
        return {"order": list(points), "controls": points, "closed": True}

    tube, _ = surface.surface_loft(
        {
            "top": around(0.1, 0.2),
            "hem": around(0.1, 0),
            "ear.L": [[0.1, 0.2, 0], [0.1, 0, 0]],
            "front": [[0, 0.2, 0.1], [0, 0, 0.1]],
        },
        ["top", "hem"],
        guides={"ear.L": 0.25, "front": 0.5},
        columns=8,
        rows=4,
        mirror=True,
    )
    curves, report = surface.surface_grid_curves(
        tube, strips={"side.L": {"across": ["ear.L", "front"]}, "nape": {"across": ["ear.R", "ear.L"]}}, mirror=True
    )
    assert [name for name in report["lines"] if name != "seam"] == ["ear.L", "front", "ear.R"]
    np.testing.assert_allclose(line(curves, "side.L") * FLIP, line(curves, "side.R"), atol=2e-4)
    assert line(curves, "side.L")[:, 0].min() > 0.05
    # Every line has a number for each turn, and the tip goes to the nearest one.
    far, _ = surface.surface_grid_curves(tube, strips={"x": {"across": ["ear.R", ["ear.R", 0.9]], "tip": ["ear.L", 1]}})
    assert line(far, "x")[-1] == pytest.approx([0.1, 0, 0], abs=2e-3)
    assert line(far, "x")[:, 2].max() < 0.01, "round the back, not over the front"
    np.testing.assert_allclose(line(curves, "nape")[:, [0, 2]], [[0, -0.1]] * len(line(curves, "nape")), atol=5e-3)


def test_mirrored_across_override_on_closed_tube_keeps_tip_across_seam() -> None:
    def around(radius: float, y: float) -> dict[str, Any]:
        turns = np.arange(8) * np.pi / 4
        radius *= 6 / (4 + 2 * np.cos(np.pi / 4))
        points = {str(k): [radius * np.sin(t), y, -radius * np.cos(t)] for k, t in enumerate(turns)}
        return {"order": list(points), "controls": points, "closed": True}

    top, hem = around(0.1, 0.2), around(0.1, 0)
    guides = {"back": 0.0, "a.L": 1 / 6, "b.L": 2 / 6, "front": 0.5}
    curves: dict[str, Any] = {"top": top, "hem": hem}
    for name, at in guides.items():
        curves[name] = [surface.curve_sample(ring, t=[at])["samples"][0]["point"] for ring in (top, hem)]
    tube, _ = surface.surface_loft(curves, ["top", "hem"], guides=guides, columns=8, rows=4, mirror=True)
    # s.L spans across the periodic seam (5.6 -> 1.0), so its mirrored tip_from crosses the seam too.
    # Overriding only s.R["across"] must preserve the mirrored tip offset instead of flipping 180 degrees.
    base_locks: Any = {"s.L": {"across": [["a.R", 0.6], "a.L"], "tip": [["a.L", 0.2], 1.0]}}
    overridden: Any = {**base_locks, "s.R": {"across": ["b.R", "a.R"]}}
    usual, _ = surface.surface_grid_curves(tube, strips=base_locks, mirror=True)
    moved, _ = surface.surface_grid_curves(tube, strips=overridden, mirror=True)

    def angular_shift(curves: Geometry, name: str) -> float:
        at = line(curves, name)
        a0 = math.atan2(float(at[0, 0]), float(-at[0, 2]))
        a1 = math.atan2(float(at[-1, 0]), float(-at[-1, 2]))
        return ((a1 - a0 + math.pi) % (2 * math.pi)) - math.pi

    assert angular_shift(moved, "s.R") == pytest.approx(angular_shift(usual, "s.R"), abs=0.02)
    assert line(moved, "s.R")[-1, 0] < 0, "tip must stay on the -x side, not flip 180 deg across the cylinder"


def test_cover_tests_both_rims_as_well_as_a_protruding_middle() -> None:
    guides = hair.hair_guides(
        guides={"strip": {"points": [[0, 0.2, 0], [0, 0, 0]], "width": 0.04, "normal": [0, 0, 1], "thickness": 0.002}}
    )
    points = [
        [x + dx, y, -0.006]
        for x in (-0.02, 0, 0.02)
        for dx, y in ((-0.007, -0.1), (0.007, -0.1), (0.007, 0.3), (-0.007, 0.3))
    ]
    cover = kata.Geometry.polygons(points, np.arange(12), 4).replace(
        face={f"region/{name}": np.arange(3) == i for i, name in enumerate(("left", "center", "right"))}
    )
    _, report = hair.hair_cards(guides, tip="blunt_cap", cover=cover)
    assert report["cover"] == {"strands": 1, "under": 0, "outside": 1}
    for side in ("left", "right"):
        assert any(f"edge outside {side} of the cover" in line for line in report["warnings"])
    assert any("lies outside center of the cover" in line for line in report["warnings"])


def test_canopy_clearance_uses_swept_geometry_without_changing_it() -> None:
    guides = hair.hair_guides(
        guides={
            name: {"points": [[x, 0.2, 0], [x, 0, 0]], "width": 0.04, "normal": [0, 0, 1]}
            for name, x in (("first", -0.02), ("second", 0.02))
        }
    )
    wall = kata.Geometry.polygons([[-1, -1, 0.01], [1, -1, 0.01], [1, 1, 0.01], [-1, 1, 0.01]], [0, 1, 2, 3], 4)
    cover = wall.replace(point={"position": wall.point["position"] - [0, 0, 0.02]})
    bare, _ = hair.hair_canopy(guides)
    checked, report = hair.hair_canopy(guides, body=wall, cover=cover)
    np.testing.assert_array_equal(checked.point["position"], bare.point["position"])
    assert report["cover"] == {"strands": 2, "under": 0, "outside": 2}
    for name in ("first", "second"):
        assert any(name in line and "inside the body" in line for line in report["warnings"])
        assert any(name in line and "outside the cover" in line for line in report["warnings"])
