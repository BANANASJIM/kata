import itertools
from pathlib import Path

import numpy as np
import pytest

import kata
from tests.test_connections import reopen
from tests.test_muscle_shape import scene, shape
from tests.test_object_follow import assembly, field


def connect(c: kata.Character, kind: str, rows: list[int] | None = None, name: str = "base") -> kata.Character:
    ids = c.part("end").point_ids
    chosen = (ids if rows is None else ids[rows]).tolist()
    return kata.edit_connection(c, "end", {"id": name, "support": "base", "point_ids": chosen, "kind": kind}).value


def turn(c: kata.Character) -> kata.Character:
    return kata.deform(c, field(["base"], turn={"axis": [0, 1, 0], "degrees": 90})).value


def test_one_pivot_place_keeps_the_orientation_and_two_turn_the_part(tmp_path: Path) -> None:
    c = reopen(kata.set_follow(connect(assembly(), "pivot", [0]), ["end"], "rigid").value, tmp_path)
    [row] = kata.connections(c, "end")["connections"]
    assert row["kind"] == "pivot"
    start = c.part("end").positions
    turned = turn(c).part("end").positions
    np.testing.assert_allclose(turned - turned[0], start - start[0], atol=1e-7)
    moved = kata.deform(c, field(["base"], move=[0.01, 0.02, 0]))
    np.testing.assert_allclose(moved.part("end").positions, start + np.array([0.01, 0.02, 0]), atol=1e-7)
    two = kata.set_follow(connect(connect(assembly(), "pivot", [0], "a"), "pivot", [2], "b"), ["end"], "rigid").value
    both = turn(two)
    wanted = both.part("base").positions + np.array([0, 0.005, 0])
    np.testing.assert_allclose(both.part("end").positions[[0, 2]], wanted[[0, 2]], atol=1e-6)


def strip(cross: list[tuple[float, float]], half: float = 0.01) -> kata.Part:
    """A strip across y in [-half, half] through the given (x, z) points."""
    points = [[x, y, z] for x, z in cross for y in (-half, half)]
    faces = []
    for i in range(0, len(points) - 2, 2):
        faces += [[i, i + 2, i + 3], [i, i + 3, i + 1]]
    return kata.Part(np.array(points), faces)


def pair(surface: kata.Part, x: float = 0.02, z: float = 0) -> kata.Character:
    tip = kata.Part(np.array([[x, -0.003, z], [x + 0.002, 0, z], [x, 0.003, z]]), [[0, 1, 2]])
    return kata.Character().with_part("base", surface).with_part("end", tip)


def test_a_rigid_slide_lands_on_the_surface_it_now_meets() -> None:
    ramp = pair(strip([(0, 0), (0.04, 0), (0.08, 0.04), (0.12, 0.04)]))
    c = kata.set_follow(connect(ramp, "slide", [0], "joint"), ["end"], "rigid").value
    moved = kata.deform(c, field(["base"], move=[-0.04, 0, 0]))
    x, _, z = moved.part("end").positions[0]
    assert abs(x - z) / np.sqrt(2) < 1e-6
    assert moved.receipt["replay"]["notes"]["end:edit_connection#1"]["miss_m"]["joint"] < 1e-6


def test_a_slide_stays_on_its_side_of_a_near_fold_and_reports_the_rival() -> None:
    xs = np.arange(5) * 0.01
    fold = strip([(u, 0) for u in xs] + [(u, -0.01) for u in xs[::-1]], 0.005)
    c = connect(pair(fold, 0.011, -0.004), "slide", None, "joint")
    up = np.zeros_like(c.part("base").positions)
    up[:10, 2] = 0.005
    moved = kata.deform(c, displacements={"base": up})
    np.testing.assert_allclose(moved.part("end").positions[:, 2], 0.001, atol=1e-6)
    notes = moved.receipt["replay"]["notes"]["end:edit_connection#1"]
    assert notes["slide_rivals"]
    assert any("nearer surface" in w for w in moved.receipt.warnings)


def test_binding_or_pausing_a_slide_does_not_move_it() -> None:
    corner = pair(strip([(-0.05, 0), (0, 0), (0, -0.05)]), 0.005, 0.005)
    bound = connect(corner, "slide", [0], "joint")
    np.testing.assert_allclose(bound.part("end").positions, corner.part("end").positions, atol=1e-9)
    flat = connect(pair(strip([(-0.1, 0), (0.1, 0)]), z=0.003), "slide", None, "joint")
    base = flat.part("base")
    slid = kata.freeform(
        flat,
        "base",
        base.replace(positions=base.positions + np.array([0.02, 0, 0])),
        replace=True,
        mapping=base.point_ids.tolist(),
    ).value
    np.testing.assert_allclose(slid.part("end").positions, flat.part("end").positions, atol=1e-7)
    paused = kata.edit_connection(slid, "end", {"id": "joint", "paused": True}).value
    np.testing.assert_allclose(paused.part("end").positions, slid.part("end").positions, atol=1e-7)


def test_muscle_bindings_refuse_a_kind() -> None:
    c = kata.muscle_shape(scene(), "muscle", shape()).value
    with pytest.raises(kata.KataError, match="does not take"):
        kata.edit_connection(c, "muscle", {"id": "origin", "kind": "slide"})


def test_slide_follows_the_surface_but_not_along_it() -> None:
    wide = kata.Part(np.array([[-0.1, 0, -0.1], [-0.1, 0, 0.1], [0.1, 0, 0.1], [0.1, 0, -0.1]]), [[0, 1, 2], [0, 2, 3]])
    c = connect(assembly().with_part("base", wide), "slide")
    along = kata.deform(c, field(["base"], move=[0.01, 0, 0.01]))
    np.testing.assert_allclose(along.part("end").positions, c.part("end").positions, atol=1e-6)
    away = kata.deform(c, field(["base"], move=[0, 0.003, 0]))
    np.testing.assert_allclose(away.part("end").positions, c.part("end").positions + np.array([0, 0.003, 0]), atol=1e-6)
    stuck = kata.edit_connection(c, "end", {"id": "base", "kind": "stick"})
    carried = kata.deform(stuck.value, field(["base"], move=[0.01, 0, 0]))
    np.testing.assert_allclose(
        carried.part("end").positions, c.part("end").positions + np.array([0.01, 0, 0]), atol=1e-6
    )
    assert "kind" not in kata.connections(stuck.value, "end")["connections"][0]


def follow(c: kata.Character, policy: str) -> kata.Character:
    return kata.set_follow(c, ["end"], policy).value


def lift(c: kata.Character, move: list[float]) -> kata.Character:
    return kata.deform(c, field(["base"], move=move)).value


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
def test_a_slide_does_not_cross_a_shared_fold_edge(policy: str) -> None:
    crease = pair(strip([(0, 0), (0.04, 0), (0, -0.01)], 0.005), 0.02, -0.001)
    c = follow(connect(crease, "slide", None, "joint"), policy)
    moved = lift(c, [0, 0, 0.003])
    np.testing.assert_allclose(moved.part("end").positions[:, 2], c.part("end").positions[:, 2] + 0.003, atol=1e-6)


@pytest.mark.parametrize("policy", ["soft", "rigid"])
def test_a_slide_crosses_a_fan_of_faces_like_a_single_face(policy: str) -> None:
    angles = np.arange(8) * np.pi / 4 - np.pi / 8
    rim = [[0.05 * np.cos(t), 0.05 * np.sin(t), 0] for t in angles]
    octagon = kata.Part(np.array([[0, 0, 0], *rim]), [[0, i + 1, (i + 1) % 8 + 1] for i in range(8)])
    c = follow(connect(pair(octagon, 0.012, 0.003), "slide", [0], "joint"), policy)
    moved = lift(c, [0.025, 0, 0])
    np.testing.assert_allclose(moved.part("end").positions[0], c.part("end").positions[0], atol=1e-6)


def test_switching_to_slide_keeps_where_the_point_is() -> None:
    flat = pair(strip([(-0.1, 0), (0.1, 0)]), z=0.003)
    raised = lift(connect(flat, "stick", [0], "joint"), [0, 0, 0.01])
    switched = kata.edit_connection(raised, "end", {"id": "joint", "kind": "slide"}).value
    np.testing.assert_allclose(switched.part("end").positions, raised.part("end").positions, atol=1e-7)
    again = kata.edit_connection(switched, "end", {"id": "joint", "kind": "slide"}).value
    np.testing.assert_allclose(again.part("end").positions, raised.part("end").positions, atol=1e-7)
    np.testing.assert_allclose(lift(again, [0, 0, 0.002]).part("end").positions[0, 2], 0.015, atol=1e-6)


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
def test_a_slide_follows_its_share(policy: str) -> None:
    flat = pair(strip([(-0.1, 0), (0.1, 0)]), z=0.003)
    ids = flat.part("end").point_ids[[0]].tolist()
    change = {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide", "weight": 0.25}
    c = follow(kata.edit_connection(flat, "end", change).value, policy)
    np.testing.assert_allclose(lift(c, [0, 0, 0.01]).part("end").positions[0, 2], 0.003 + 0.0025, atol=1e-6)


def test_a_slide_stays_put_when_its_support_moves_in_plane_even_past_its_edge() -> None:
    c = connect(assembly(), "slide", None, "joint")
    moved = kata.deform(c, field(["base"], move=[0.01, 0, 0]))
    np.testing.assert_allclose(moved.part("end").positions, c.part("end").positions, atol=1e-6)
    beyond = moved.receipt["replay"]["notes"]["end:edit_connection#1"]["slide_beyond"]
    ids = c.part("end").point_ids
    assert sorted(beyond) == sorted(ids[c.part("end").positions[:, 0] < -0.03].tolist())


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
def test_a_slide_along_an_edge_passes_through_an_inner_vertex(policy: str) -> None:
    corners = [[0, 0, 0], [0.0625, 0, 0], [0, 0.0625, 0], [-0.0625, 0, 0], [0, -0.0625, 0]]
    diamond = kata.Part(np.array(corners), [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])
    tip = kata.Part(np.array([[0.015625, 0, 0], [0.019, -0.004, 0], [0.019, 0.004, 0]]), [[0, 1, 2]])
    c = follow(
        connect(kata.Character().with_part("base", diamond).with_part("end", tip), "slide", [0], "joint"), policy
    )
    moved = lift(c, [0.03125, 0, 0])
    np.testing.assert_allclose(moved.part("end").positions[0], c.part("end").positions[0], atol=1e-6)


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
@pytest.mark.parametrize(("share", "move"), [(1.0, [0.015, 0, 0]), (0.25, [0, 0, 0.01])])
def test_switching_to_slide_after_a_follow_keeps_the_point_and_its_share(
    policy: str, share: float, move: list[float]
) -> None:
    flat = pair(strip([(-0.1, 0), (0.1, 0)]), z=0.003)
    ids = flat.part("end").point_ids[[0]].tolist()
    change = {"id": "joint", "support": "base", "point_ids": ids, "weight": share}
    followed = lift(follow(kata.edit_connection(flat, "end", change).value, policy), move)
    switched = kata.edit_connection(followed, "end", {"id": "joint", "kind": "slide"}).value
    np.testing.assert_allclose(switched.part("end").positions, followed.part("end").positions, atol=1e-6)
    later = lift(switched, [0, 0, 0.002]).part("end").positions[0]
    np.testing.assert_allclose(later, followed.part("end").positions[0] + [0, 0, share * 0.002], atol=1e-6)


def test_binding_a_slide_far_from_the_origin_does_not_move_it() -> None:
    bend = strip([(0, 0), (0.05, 0), (0.06, -0.05)])
    bend = bend.replace(positions=bend.positions + np.array([0, 1.2, 0]))
    tip = kata.Part(np.array([[0.055, 1.192, 0.003], [0.057, 1.2, 0.003], [0.055, 1.208, 0.003]]), [[0, 1, 2]])
    c = kata.Character().with_part("base", bend).with_part("end", tip)
    bound = connect(c, "slide", [0], "joint")
    np.testing.assert_allclose(bound.part("end").positions, c.part("end").positions, atol=1e-9)


@pytest.mark.parametrize("policy", ["rigid", "translate"])
def test_a_rigid_fit_meets_a_slide_and_a_stick_that_agree(policy: str) -> None:
    # Moving the part by (30, 0, 10) mm puts the sliding point on the slope z = x - 40 mm and the
    # stuck point on its moved support; along the slope it is free.
    ramp = strip([(0, 0), (0.04, 0), (0.08, 0.04), (0.12, 0.04)])
    pin = strip([(-0.1, 0), (0.1, 0)])
    c = pair(ramp).with_part("pin", pin)
    c = connect(c, "slide", [0], "joint")
    ids = c.part("end").point_ids[[1]].tolist()
    c = kata.edit_connection(c, "end", {"id": "goal", "support": "pin", "point_ids": ids}).value
    c = follow(c, policy)
    moved = kata.deform(c, field(["pin"], move=[0.03, 0, 0.01]))
    x, _, z = moved.part("end").positions[0]
    assert abs(x - 0.04 - z) < 1e-6
    np.testing.assert_allclose(moved.part("end").positions[1] - c.part("end").positions[1], [0.03, 0, 0.01], atol=1e-6)
    notes = moved.receipt["replay"]["notes"]["end:edit_connection#1"]
    assert max(notes["miss_m"].values()) < 1e-6


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
def test_a_fold_is_reported_only_where_the_point_ends_on_it(policy: str) -> None:
    c = follow(connect(pair(strip([(0, 0), (0.04, 0), (0.02, -0.02)]), 0.02, 0), "slide", [0], "joint"), policy)
    moved = kata.deform(c, field(["base"], move=[-0.03, 0, 0]))
    x, _, z = moved.part("end").positions[0]
    notes = moved.receipt["replay"]["notes"]["end:edit_connection#1"]
    assert bool(notes.get("slide_folds")) == bool(z < -1e-6 and abs(z - x + 0.01) < 1e-6)


def test_a_rigid_fit_reports_why_it_stopped() -> None:
    c = follow(connect(pair(strip([(-0.1, 0), (0.1, 0)]), z=0.003), "slide", [0], "joint"), "rigid")
    moved = kata.deform(c, field(["base"], move=[0, 0, 0.01]))
    stop = moved.receipt["replay"]["notes"]["end:edit_connection#1"]["rigid_fit"]
    assert stop["stop"] == "settled"
    assert stop["rounds"] >= 2


def test_a_slide_on_a_support_that_is_not_manifold_holds_and_says_why() -> None:
    # Three faces share the edge along y.
    points = [[0, -0.01, 0], [0, 0.01, 0], [0.05, 0, 0], [-0.05, 0, 0], [0, 0, 0.05]]
    fin = kata.Part(np.array(points), [[0, 1, 2], [1, 0, 3], [0, 1, 4]])
    c = connect(pair(fin, 0.02, 0.002), "slide", [0], "joint")
    moved = kata.deform(c, field(["base"], move=[0.01, 0, 0]))
    np.testing.assert_allclose(moved.part("end").positions, c.part("end").positions, atol=1e-7)
    assert any("base cannot be traced" in w for w in moved.receipt.warnings)


def flat_pair() -> kata.Character:
    return pair(strip([(-0.1, 0), (0.1, 0)]), z=0.003)


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
def test_switching_to_slide_beside_another_connection_keeps_the_point(policy: str) -> None:
    c = connect(connect(flat_pair(), "stick", [0], "joint"), "stick", [1], "other")
    moved = lift(follow(c, policy), [0.015, 0, 0])
    switched = kata.edit_connection(moved, "end", {"id": "joint", "kind": "slide"}).value
    np.testing.assert_allclose(switched.part("end").positions, moved.part("end").positions, atol=1e-6)


def shelf() -> kata.Character:
    # A ramp from (40, 0) to (80, 40) mm, then a plateau; a stick on a separate plane steers the part.
    c = pair(strip([(0, 0), (0.04, 0), (0.08, 0.04), (0.16, 0.04)])).with_part("pin", strip([(-0.1, 0), (0.1, 0)]))
    c = connect(c, "slide", [0], "joint")
    ids = c.part("end").point_ids[[1]].tolist()
    return kata.edit_connection(c, "end", {"id": "goal", "support": "pin", "point_ids": ids}).value


@pytest.mark.parametrize("policy", ["rigid", "translate"])
def test_a_rigid_slide_is_measured_against_the_face_under_it(policy: str) -> None:
    c = kata.set_follow(shelf(), ["end"], policy, primary="goal").value
    on = kata.deform(c, field(["pin"], move=[0.07, 0, 0.04]))
    np.testing.assert_allclose(on.part("end").positions[0], [0.09, -0.003, 0.04], atol=1e-7)
    assert on.receipt["replay"]["notes"]["end:edit_connection#1"]["miss_m"]["joint"] < 1e-6
    above = kata.deform(c, field(["pin"], move=[0.07, 0, 0.05]))
    np.testing.assert_allclose(
        above.receipt["replay"]["notes"]["end:edit_connection#1"]["miss_m"]["joint"], 0.01, atol=1e-6
    )
    # Fitting both goals: the stick is met and the slide sits on the plateau.
    start = follow(shelf(), policy)
    both = kata.deform(start, field(["pin"], move=[0.07, 0, 0.04]))
    moved = both.part("end").positions[1] - start.part("end").positions[1]
    np.testing.assert_allclose(moved, [0.07, 0, 0.04], atol=1e-6)
    np.testing.assert_allclose(both.part("end").positions[0, 2], 0.04, atol=1e-6)
    assert max(both.receipt["replay"]["notes"]["end:edit_connection#1"]["miss_m"].values()) < 1e-6


def sheets(*, second: bool) -> kata.Character:
    first = [[0, -0.016, 0], [0.032, -0.016, 0], [0.032, 0.016, 0], [0, 0.016, 0]]
    wall = [[0.064, -0.016, -0.016], [0.064, 0.016, -0.016], [0.064, 0.016, 0.016], [0.064, -0.016, 0.016]]
    faces = [[0, 1, 2], [0, 2, 3]] + ([[4, 5, 6], [4, 6, 7]] if second else [])
    return pair(kata.Part(np.array(first + (wall if second else [])), faces), 0.016, 0.004)


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
def test_past_its_edge_a_slide_never_lands_on_a_separate_sheet(policy: str) -> None:
    moved = [
        lift(follow(connect(sheets(second=second), "slide", [0], "joint"), policy), [-0.048, 0, 0])
        for second in (True, False)
    ]
    np.testing.assert_allclose(moved[0].part("end").positions, moved[1].part("end").positions, atol=1e-7)


def test_past_its_edge_a_slide_keeps_the_direction_it_arrived_in() -> None:
    # Three sides of a box: +x turns to +z at the first crease, +y to +x at the second.
    def bent(end: float) -> kata.Character:
        points = [[0, -0.03, 0], [0.04, -0.03, 0], [0.04, 0.03, 0], [0, 0.03, 0], [0.04, -0.03, 0.04]]
        points += [[0.04, 0.03, 0.04], [end, 0.03, 0], [end, 0.03, 0.04]]
        faces = [[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2], [2, 5, 7], [2, 7, 6]]
        c = connect(pair(kata.Part(np.array(points), faces)), "slide", [0], "joint")
        return kata.deform(c, field(["base"], move=[-0.05, -0.053, 0]))

    long, short = bent(0.075), bent(0.05)
    np.testing.assert_allclose(long.part("end").positions[0], [0.01, -0.023, 0.03], atol=1e-7)
    np.testing.assert_allclose(short.part("end").positions[0], long.part("end").positions[0], atol=1e-7)


def test_a_fold_is_named_in_the_direction_it_is_crossed() -> None:
    folded = strip([(0, 0), (0.04, 0), (0.02, -0.02)])
    there = kata.deform(connect(pair(folded, 0.03, 0), "slide", [0], "joint"), field(["base"], move=[-0.02, 0, 0]))
    back = connect(pair(folded, 0.03, -0.01), "slide", [0], "joint")
    back = kata.deform(back, field(["base"], move=[-0.015, 0, -0.015]))
    fold = [m.receipt["replay"]["notes"]["end:edit_connection#1"]["slide_folds"][0] for m in (there, back)]
    assert (fold[0]["from_face"], fold[0]["to_face"]) == (fold[1]["to_face"], fold[1]["from_face"])


def test_a_slide_refuses_to_inherit_morphs() -> None:
    ids = assembly().part("end").point_ids.tolist()
    change = {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide", "morphs": True}
    with pytest.raises(kata.KataError, match="does not inherit"):
        kata.edit_connection(assembly(), "end", change)
    c = connect(assembly(), "stick", None, "joint")
    c = kata.edit_connection(c, "end", {"id": "joint", "morphs": True}).value
    with pytest.raises(kata.KataError, match="does not inherit"):
        kata.edit_connection(c, "end", {"id": "joint", "kind": "slide"})


def test_a_slide_says_when_it_removes_another_drivers_motion() -> None:
    c = kata.layer_bind(assembly(), "end", {"driver": "tip"}).value
    c = connect(c, "slide", None, "joint")
    lifted = kata.deform(c, field(["tip"], move=[0, 0.01, 0]))
    np.testing.assert_allclose(lifted.part("end").positions, c.part("end").positions, atol=1e-6)
    [row] = lifted.receipt["replay"]["notes"]["end:edit_connection#1"]["slide_cancelled"]
    assert (row["connection"], row["count"], row["from_earlier_steps"]) == ("joint", 4, True)
    np.testing.assert_allclose(row["max_m"], 0.01, atol=1e-6)
    assert any("connection joint slides on base" in w for w in lifted.receipt.warnings)
    along = kata.deform(c, field(["tip"], move=[0.01, 0, 0]))
    assert "slide_cancelled" not in along.receipt["replay"]["notes"]["end:edit_connection#1"]


def crest(policy: str, primary: str | None) -> tuple[kata.Character, kata.Edit]:
    # A support bending down over a convex crest at x = 40 mm; a stick on a plane steers the part.
    mm = 0.001
    bend = kata.Part(
        np.array([[x, y, z] for x, z in [(0, 0), (40, 0), (70, -40)] for y in (-50, 50)]) * mm,
        [[0, 2, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3]],
    )
    tip = kata.Part(np.array([[20, -3, 10], [22, 0, 10], [20, 3, 10]]) * mm, [[0, 1, 2]])
    c = kata.Character().with_part("base", bend).with_part("end", tip)
    c = c.with_part("pin", strip([(0, 0), (0.1, 0)], 0.05))
    c = connect(c, "slide", [0], "joint")
    ids = c.part("end").point_ids[[1]].tolist()
    c = kata.edit_connection(c, "end", {"id": "goal", "support": "pin", "point_ids": ids}).value
    c = kata.set_follow(c, ["end"], policy, **({"primary": primary} if primary else {})).value
    return c, kata.deform(c, field(["pin"], move=[0.022, 0, 0.004]))


@pytest.mark.parametrize("policy", ["rigid", "translate"])
@pytest.mark.parametrize("primary", [None, "goal"])
def test_a_rigid_slide_over_a_convex_crest_is_measured_from_the_crest(policy: str, primary: str | None) -> None:
    _, moved = crest(policy, primary)
    x, _, z = moved.part("end").positions[0] * 1000
    # Past the crest the nearest support point is the crest itself when both feet are off their faces.
    on_top = np.hypot(x - min(x, 40), z) if x <= 40 or 3 * (x - 40) >= 4 * z else np.hypot(x - 40, z)
    off_slope = abs(4 * (x - 40) + 3 * z) / 5 if 3 * (x - 40) >= 4 * z else on_top
    distance = min(on_top, off_slope)
    notes = moved.receipt["replay"]["notes"]["end:edit_connection#1"]
    assert not notes.get("slide_beyond")
    # The goals cannot both be met; whatever the fit gives up, the miss says.
    assert abs(distance - 10) <= notes["miss_m"]["joint"] * 1000 + 0.001


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
@pytest.mark.parametrize(("share", "move"), [(1.0, [0.01, 0, 0]), (0.0, [0.007, 0.01, 0]), (0.25, [0.007, 0.01, 0])])
def test_a_slide_keeps_a_layers_motion_along_its_support(policy: str, share: float, move: list[float]) -> None:
    c = kata.layer_bind(assembly(), "end", {"driver": "tip"}).value
    ids = c.part("end").point_ids.tolist()
    change = {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide", "weight": share}
    c = follow(kata.edit_connection(c, "end", change).value, policy)
    moved = kata.deform(c, field(["tip"], move=move))
    wanted = np.array(move) * [1, 1 - share, 1]
    # A plate the size of the support stays on it only along x; it is wide enough here.
    np.testing.assert_allclose(
        moved.part("end").positions - c.part("end").positions, np.tile(wanted, (4, 1)), atol=1e-6
    )


@pytest.mark.parametrize("policy", ["rigid", "translate"])
@pytest.mark.parametrize(("primary", "removed"), [("goal", 0.0), ("joint", 0.01), (None, None)])
def test_a_rigid_fit_reports_only_the_motion_its_slide_removed(
    policy: str, primary: str | None, removed: float | None
) -> None:
    c = flat_pair().with_part("pin", strip([(-0.1, 0), (0.1, 0)]))
    c = connect(c, "slide", [0], "joint")
    ids = c.part("end").point_ids[[1]].tolist()
    c = kata.edit_connection(c, "end", {"id": "goal", "support": "pin", "point_ids": ids}).value
    c = kata.set_follow(c, ["end"], policy, **({"primary": primary} if primary else {})).value
    moved = kata.deform(c, field(["pin"], move=[0, 0, 0.01]))
    lifted = moved.part("end").positions[0, 2] - c.part("end").positions[0, 2]
    rows = moved.receipt["replay"]["notes"]["end:edit_connection#1"].get("slide_cancelled", [])
    expected = 0.01 - lifted if removed is None else removed
    if expected < 1e-6:
        assert not rows
        assert not any("slide_cancelled" in w for w in moved.receipt.warnings)
    else:
        [row] = rows
        np.testing.assert_allclose(row["max_m"], expected, atol=1e-7)
        assert row["from_other_connections"]
        assert not row["from_earlier_steps"]


def test_after_a_switch_another_connections_motion_is_not_called_an_earlier_step() -> None:
    c = flat_pair().with_part("pin", strip([(-0.1, 0), (0.1, 0)]))
    c = connect(connect(c, "stick", [0], "joint"), "stick", [1], "goal")
    c = kata.edit_connection(c, "end", {"id": "goal", "support": "pin"}).value
    raised = kata.deform(kata.deform(c, field(["base"], move=[0, 0, 0.01])), field(["pin"], move=[0, 0, 0.01]))
    switched = kata.edit_connection(raised, "end", {"id": "joint", "kind": "slide"}).value
    np.testing.assert_allclose(switched.part("end").positions, raised.part("end").positions, atol=1e-6)
    moved = kata.deform(switched, field(["pin"], move=[0, 0, 0.006]))
    [row] = moved.receipt["replay"]["notes"]["end:edit_connection#1"]["slide_cancelled"]
    np.testing.assert_allclose(row["max_m"], 0.006, atol=1e-7)
    assert row["from_other_connections"]
    assert not row["from_earlier_steps"]


def fork(*, bridge: bool, cuts: int) -> kata.Part:
    """A U-shaped plate in mm: a right arm at z = 0, a left arm at z = 9, joined only far away."""
    points: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []

    def at(p: tuple[float, float, float]) -> int:
        if p not in points:
            points.append(p)
        return points.index(p)

    def quad(x: tuple[float, float], y: tuple[float, float], z: tuple[float, float]) -> None:
        a, b, c, d = (at(p) for p in [(x[0], y[0], z[0]), (x[1], y[0], z[1]), (x[1], y[1], z[1]), (x[0], y[1], z[0])])
        faces.extend([[a, b, c], [a, c, d]])

    rows = [*np.linspace(-20, 15, cuts + 1), 20.0]
    for ya, yb in itertools.pairwise(rows):
        for xa, xb, z in [(0.0, 40.0, 0.0), (-40.0, -3.0, 9.0)]:
            xs = np.linspace(xa, xb, cuts + 1)
            for left, right in itertools.pairwise(xs):
                quad((float(left), float(right)), (float(ya), float(yb)), (z, z))
    if bridge:
        quad((-3.0, 0.0), (15.0, 20.0), (9.0, 0.0))
    return kata.Part(np.array(points) * 0.001, faces)


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
@pytest.mark.parametrize(("bridge", "cuts"), [(True, 1), (True, 10), (False, 1)])
def test_a_slide_stays_on_its_arm_of_a_u_shaped_support(policy: str, *, bridge: bool, cuts: int) -> None:
    tip = kata.Part(np.array([[20, -3, 10], [22, 0, 10], [20, 3, 10]]) * 0.001, [[0, 1, 2]])
    c = kata.Character().with_part("base", fork(bridge=bridge, cuts=cuts)).with_part("end", tip)
    c = follow(connect(c, "slide", [0], "joint"), policy)
    moved = kata.deform(c, field(["base"], move=[0.014, 0, 0]))
    np.testing.assert_allclose(moved.part("end").positions[0, 2], 0.01, atol=1e-7)
    assert not moved.receipt["replay"]["notes"]["end:edit_connection#1"].get("slide_beyond")


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
@pytest.mark.parametrize("share", [1.0, 0.25])
def test_a_slide_alone_removes_nothing(policy: str, share: float) -> None:
    ids = flat_pair().part("end").point_ids[[0]].tolist()
    change = {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide", "weight": share}
    c = follow(kata.edit_connection(flat_pair(), "end", change).value, policy)
    moved = kata.deform(c, field(["base"], move=[0, 0, 0.01]))
    assert "slide_cancelled" not in moved.receipt["replay"]["notes"]["end:edit_connection#1"]
    assert not any("slide_cancelled" in w for w in moved.receipt.warnings)


@pytest.mark.parametrize("policy", ["rigid", "translate"])
def test_with_a_primary_an_unused_slide_removes_nothing(policy: str) -> None:
    c = flat_pair().with_part("up", strip([(-0.1, 0), (0.1, 0)])).with_part("idle", strip([(-0.1, 0), (0.1, 0)]))
    c = connect(c, "slide", [0], "joint")
    ids = c.part("end").point_ids
    c = kata.edit_connection(c, "end", {"id": "goal", "support": "up", "point_ids": ids[[1]].tolist()}).value
    c = kata.edit_connection(c, "end", {"id": "other", "support": "idle", "point_ids": ids[[2]].tolist()}).value
    c = kata.set_follow(c, ["end"], policy, primary="goal").value
    moved = kata.deform(c, field(["up"], move=[0, 0, 0.01]))
    assert "slide_cancelled" not in moved.receipt["replay"]["notes"]["end:edit_connection#1"]


@pytest.mark.parametrize("policy", ["soft", "rigid", "translate"])
def test_a_slide_exactly_on_the_outer_edge_is_not_beyond_it(policy: str) -> None:
    c = follow(
        connect(pair(strip([(0, 0), (0.03125, 0)], 0.015625), 0.03125, 0.00390625), "slide", [0], "joint"), policy
    )
    moved = kata.deform(c, field(["base"], move=[0, 0, 0.00390625]))
    assert not moved.receipt["replay"]["notes"]["end:edit_connection#1"].get("slide_beyond")


def two_plates() -> kata.Character:
    return flat_pair().with_part("pin", strip([(-0.1, 0), (0.1, 0)]))


@pytest.mark.parametrize("policy", ["rigid", "translate"])
def test_after_a_switch_another_connection_moving_back_is_reported(policy: str) -> None:
    c = connect(connect(two_plates(), "stick", [0], "joint"), "stick", [1], "goal")
    c = follow(kata.edit_connection(c, "end", {"id": "goal", "support": "pin"}).value, policy)
    raised = kata.deform(kata.deform(c, field(["base"], move=[0, 0, 0.01])), field(["pin"], move=[0, 0, 0.01]))
    switched = kata.edit_connection(raised, "end", {"id": "joint", "kind": "slide"}).value
    back = kata.deform(switched, field(["pin"], move=[0, 0, -0.01]))
    alone = kata.set_follow(switched, ["end"], policy, primary="goal").value
    wanted = kata.deform(alone, field(["pin"], move=[0, 0, -0.01])).part("end").positions[0, 2]
    removed = back.part("end").positions[0, 2] - wanted
    [row] = back.receipt["replay"]["notes"]["end:edit_connection#1"]["slide_cancelled"]
    np.testing.assert_allclose(row["max_m"], abs(removed), atol=1e-6)
    assert row["from_other_connections"]


@pytest.mark.parametrize("policy", ["rigid", "translate"])
def test_a_slide_left_out_of_the_fit_removes_nothing(policy: str) -> None:
    c = connect(two_plates(), "slide", [0], "held")
    ids = c.part("end").point_ids
    c = kata.edit_connection(
        c, "end", {"id": "passenger", "support": "pin", "point_ids": ids[[1]].tolist(), "kind": "slide"}
    ).value
    c = kata.edit_connection(c, "end", {"id": "goal", "support": "pin", "point_ids": ids[[2]].tolist()}).value
    c = kata.set_follow(c, ["end"], policy, primary="held").value
    moved = kata.deform(c, field(["pin"], move=[0, 0, 0.01]))
    rows = moved.receipt["replay"]["notes"]["end:edit_connection#1"].get("slide_cancelled", [])
    assert all(row["connection"] != "passenger" for row in rows)


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize(
    ("primary", "own", "both", "removed"),
    [("joint", 0, 0.004, 0.004), (None, 0, 0.004, 0.004 / 3), ("joint", 0.01, 0, 0.0)],
)
def test_a_switch_beside_offset_supports_reports_what_the_fit_removed(
    primary: str | None, own: float, both: float, removed: float, *, late: bool
) -> None:
    # Three points on three plates; the other two plates are 3 mm apart when the first link switches.
    c = flat_pair().with_part("left", strip([(-0.1, 0), (0.1, 0)])).with_part("right", strip([(-0.1, 0), (0.1, 0)]))
    ids = c.part("end").point_ids
    for i, (name, plate) in enumerate([("joint", "base"), ("one", "left"), ("two", "right")]):
        c = kata.edit_connection(c, "end", {"id": name, "support": plate, "point_ids": ids[[i]].tolist()}).value
    follow_mode = {"primary": primary} if primary else {}
    if not late:
        c = kata.set_follow(c, ["end"], "translate", **follow_mode).value
    c = kata.deform(kata.deform(c, field(["left"], move=[0, 0, 0.003])), field(["right"], move=[0, 0, -0.003])).value
    c = kata.edit_connection(c, "end", {"id": "joint", "kind": "slide"}).value
    if late:
        # The follow is set only after the switch; main reports these amounts in both orders.
        c = kata.set_follow(c, ["end"], "translate", **follow_mode).value
    if own:
        c = kata.deform(c, field(["base"], move=[0, 0, own]))
    else:
        c = kata.deform(kata.deform(c, field(["left"], move=[0, 0, both])), field(["right"], move=[0, 0, both]))
    rows = c.receipt["replay"]["notes"]["end:edit_connection#1"].get("slide_cancelled", [])
    if removed == 0:
        assert not rows
    else:
        [row] = rows
        np.testing.assert_allclose(row["max_m"], removed, atol=1e-6)


@pytest.mark.parametrize("policy", ["rigid", "translate"])
@pytest.mark.parametrize(("again", "since"), [({"kind": "slide"}, 0.011), ({"support": "base"}, 0.001)])
def test_asking_for_slide_again_keeps_the_reference_and_a_rebind_makes_a_new_one(
    policy: str, again: dict[str, str], since: float
) -> None:
    c = connect(connect(two_plates(), "stick", [0], "joint"), "stick", [1], "goal")
    c = kata.edit_connection(c, "end", {"id": "goal", "support": "pin"}).value
    c = kata.set_follow(c, ["end"], policy, primary="joint").value
    c = kata.edit_connection(c, "end", {"id": "joint", "kind": "slide"}).value
    c = kata.deform(c, field(["pin"], move=[0, 0, 0.01])).value
    change = {"id": "joint", **again}
    if "support" in again:
        change["point_ids"] = c.part("end").point_ids[[0]].tolist()
    c = kata.edit_connection(c, "end", change).value
    moved = kata.deform(c, field(["pin"], move=[0, 0, 0.001]))
    [row] = moved.receipt["replay"]["notes"]["end:edit_connection#1"]["slide_cancelled"]
    np.testing.assert_allclose(row["max_m"], since, atol=1e-6)


@pytest.mark.parametrize("policy", ["rigid", "translate"])
@pytest.mark.parametrize("again", [{"id": "goal", "weight": 1.0}, {"id": "joint", "kind": "slide"}])
def test_an_edit_that_makes_no_new_slide_reference_keeps_the_record(policy: str, again: dict[str, object]) -> None:
    # Bound to slide first and the follow set after: main reports 11 mm after either edit.
    c = connect(two_plates(), "slide", [0], "joint")
    ids = c.part("end").point_ids
    c = kata.edit_connection(c, "end", {"id": "goal", "support": "pin", "point_ids": ids[[1]].tolist()}).value
    c = kata.set_follow(c, ["end"], policy, primary="joint").value
    c = kata.deform(c, field(["pin"], move=[0, 0, 0.01])).value
    c = kata.edit_connection(c, "end", again).value
    moved = kata.deform(c, field(["pin"], move=[0, 0, 0.001]))
    [row] = moved.receipt["replay"]["notes"]["end:edit_connection#1"]["slide_cancelled"]
    np.testing.assert_allclose(row["max_m"], 0.011, atol=1e-6)
