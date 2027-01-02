"""Hair from finished cards to springs: chains by the names of strands, weights ring by ring, and what springs do."""

from __future__ import annotations

import json
import math
import struct
import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import curve, hair, mesh, rig, simulate, skin, source, surface, texture
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import strands
from kata.kernels.spring import clearances

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

LENGTH = 0.4
Y = [0.0, 1.0, 0.0]


def head() -> Skeleton:
    out: Skeleton = rig.append_chains(chains=[[("neck", [0, 0, 0]), ("head", [0, 0.1, 0])]])
    return out


def cards(**at: tuple[float, float]) -> Geometry:
    """Straight locks 6 cm wide that hang from y = 0.5 at these x and z."""
    guides = {
        name: {"points": [[x, 0.5 - LENGTH * k / 16, z] for k in range(17)], "width": 0.06, "normal": [0, 0, 1]}
        for name, (x, z) in at.items()
    }
    out: Geometry = hair.hair_cards(hair.hair_guides(guides=guides))[0]
    return out


LOCKS = {
    "tail0.L": (0.2, 0.0),
    "tail1.L": (0.23, 0.0),
    "tail0.R": (-0.2, 0.0),
    "tail1.R": (-0.23, 0.0),
    "cap": (0, 0.1),
}


def rigged(geometry: Geometry, chains: dict[str, Any]) -> tuple[Skeleton, Data, dict[str, Any]]:
    out, report = rig.cluster_chains(geometry, head(), parent="head", chains=chains)
    skeleton, table = out["skeleton"], out["chains"]
    assert isinstance(skeleton, Skeleton)
    assert isinstance(table, Data)
    return skeleton, table, report


def pivot(skeleton: Skeleton, joint: str) -> NDArray[Any]:
    out: NDArray[Any] = rig.world_matrices(skeleton)[skeleton.names.index(joint)][:3, 3].astype(float)
    return out


def at_points(values: dict[str, Any], slot: str) -> NDArray[Any]:
    out: NDArray[Any] = values[slot].point["position"]
    return out


def turned(skeleton: Skeleton, degrees: float, axis: list[float] | None = None) -> Skeleton:
    out: Skeleton = rig.pose_skeleton(skeleton, turns={"head": {"axis": axis or Y, "degrees": degrees}})
    return out


def weight_of(geometry: Geometry, joints: list[str]) -> NDArray[Any]:
    rows = [geometry.whole["joints"].index(name) for name in joints]
    share = np.where(np.isin(geometry.point["skin_joint"], rows), geometry.point["skin_weight"], 0)
    out: NDArray[Any] = share.sum(axis=1)
    return out


def points_of(geometry: Geometry, strand: str) -> NDArray[Any]:
    corners = np.repeat(geometry.face[f"region/{strand}"], geometry.face["size"])
    out: NDArray[Any] = np.unique(geometry.corner["point"][corners])
    return out


def test_finished_cards_are_rigged_by_the_names_of_their_strands() -> None:
    locks = cards(**LOCKS)
    skeleton, table, report = rigged(
        locks, {"tail.L": {"strands": "tail*.L"}, "tail.R": {"strands": ["tail0.R", "tail1.R"], "joints": 3}}
    )
    assert report["still"] == ["cap"]
    left, right = report["chains"]["tail.L"], report["chains"]["tail.R"]
    assert (left["strands"], left["side"]) == (["tail0.L", "tail1.L"], "L")
    assert (right["strands"], right["side"]) == (["tail0.R", "tail1.R"], "R")
    assert left["farthest_m"] == pytest.approx(0.015, abs=1e-3)
    assert report["warnings"] == []
    assert report["chains"]["tail.L"]["length_m"] == pytest.approx(LENGTH, rel=0.01)
    assert table.value["tail.R"]["joints"] == tuple(f"spring.hair.tail.R.{k}" for k in ("01", "02", "03", "end"))
    # A chain runs through the middle of its strands, root to tip.
    np.testing.assert_allclose(pivot(skeleton, "spring.hair.tail.L.01"), [0.215, 0.5, 0], atol=2e-3)
    np.testing.assert_allclose(pivot(skeleton, "spring.hair.tail.L.05"), [0.215, 0.1, 0], atol=2e-3)

    bound, told = skin.bind_chains(locks, skeleton, chains=table)
    assert told["still"] == ["cap"]
    assert weight_of(bound, ["head"])[points_of(bound, "cap")].min() == 1
    for side in "LR":
        others = [name for name in skeleton.names if name.startswith(f"spring.hair.tail.{'R' if side == 'L' else 'L'}")]
        assert weight_of(bound, others)[points_of(bound, f"tail0.{side}")].max() == 0
    # The same chains come out of the curves the cards were swept along.
    guides = {name: {"points": [[x, 0.5, z], [x, 0.1, z]], "width": 0.06} for name, (x, z) in LOCKS.items()}
    from_curves, _, _ = rigged(hair.hair_guides(guides=guides), {"tail.L": {"strands": "tail*.L"}})
    np.testing.assert_allclose(
        pivot(from_curves, "spring.hair.tail.L.03"), pivot(skeleton, "spring.hair.tail.L.03"), atol=2e-3
    )


def test_a_chain_starts_where_it_is_told_and_above_it_strands_stay() -> None:
    locks = cards(**LOCKS)
    skeleton, table, _ = rigged(locks, {"tail": {"strands": "tail*", "count": 2, "start": 0.5}})
    assert list(table.value) == ["tail.L", "tail.R"]
    assert pivot(skeleton, "spring.hair.tail.L.01")[1] == pytest.approx(0.3, abs=2e-3)
    bound, _ = skin.bind_chains(locks, skeleton, chains=table)
    stays = weight_of(bound, ["head"])
    height = locks.point["position"][:, 1]
    assert stays[height > 0.35].min() > 0.95
    assert stays[(height < 0.2) & (np.abs(locks.point["position"][:, 0]) > 0.1)].max() < 0.05


def test_what_cluster_chains_cannot_do_is_said_with_the_names_there_are() -> None:
    locks = cards(**LOCKS)
    for chains, message in (
        ({}, "say what moves"),
        ({"a": {"strands": "tale0.L"}}, "did you mean 'tail0.L'"),
        ({"a": {"strands": "tail*"}, "b": {"strands": "tail0.L"}}, r"both move \['tail0.L'\]"),
        ({"a": {}, "b": {}}, "only one of"),
        ({"a": {"strand": "cap"}}, "unknown keys"),
    ):
        with pytest.raises(ValueError, match=message):
            rigged(locks, chains)
    # One entry takes what the others leave.
    _, _, report = rigged(locks, {"rest": {}, "cap": {"strands": "cap"}})
    assert (len(report["chains"]["rest"]["strands"]), report["still"]) == (4, [])


def test_a_lock_belongs_to_the_side_it_hangs_on_though_its_root_crosses_the_parting() -> None:
    def lock(root: float, tip: float) -> dict[str, Any]:
        points = [[root + (tip - root) * k / 16, 0.5 - LENGTH * k / 16, 0] for k in range(17)]
        return {"points": points, "width": 0.04, "normal": [0, 0, 1]}

    guides = {"a.L": lock(-0.0015, 0.2), "b.L": lock(0.05, 0.25), "a.R": lock(0.0015, -0.2), "b.R": lock(-0.05, -0.25)}
    hair_, _ = hair.hair_cards(hair.hair_guides(guides=guides))
    skeleton, table, report = rigged(hair_, {"h": {"count": 2}})
    for side, sign in (("L", 1), ("R", -1)):
        assert report["chains"][f"h.{side}"]["strands"] == [f"a.{side}", f"b.{side}"]
        assert all(sign * pivot(skeleton, joint)[0] > 0.02 for joint in table.value[f"h.{side}"]["joints"])


def test_a_chain_between_two_bunches_is_told_and_one_inside_a_bunch_is_not() -> None:
    # Mirrored cards that keep their names: `s*` means both sides.
    left = cards(s0=(0.1, 0), s1=(0.13, 0))
    both, _ = mesh.combine(l=left, r=cards(s0=(-0.1, 0), s1=(-0.13, 0)))
    _, _, report = rigged(both, {"side": {"strands": "s*"}})
    row = report["chains"]["side"]
    assert (row["strands"], row["side"]) == (["s0", "s1"], "both")
    assert row["farthest_m"] == pytest.approx(0.13, abs=1e-3)
    (told,) = report["warnings"]
    assert told.startswith("side hangs between strands that lie apart, 76 mm from the nearest: s0 s1 | s0 s1, 151 mm")
    assert rigged(both, {"side": {"strands": "s*", "count": 2}})[2]["warnings"] == []
    # A fringe across the forehead, and a tail that is hollow.
    fringe = cards(**{f"f{k}": (0.05 * k - 0.1, 0.1) for k in range(5)})
    assert rigged(fringe, {"f": {}})[2]["warnings"] == []
    thin, _ = hair.hair_cards(
        hair.hair_guides(
            guides={
                f"t{k}": {
                    "points": [[0.08 * math.sin(a), 0.5 - 0.02 * i, 0.08 * math.cos(a)] for i in range(9)],
                    "width": 0.02,
                }
                for k, a in enumerate(np.linspace(0, math.tau, 7)[:-1])
            }
        )
    )
    assert rigged(thin, {"t": {}})[2]["warnings"] == []
    round_ = [(0.06 * math.sin(a), 0.06 * math.cos(a)) for a in np.linspace(0, 2 * math.pi, 8)[:-1]]
    assert rigged(cards(**{f"t{k}": at for k, at in enumerate(round_)}), {"t": {}})[2]["warnings"] == []


def test_more_chains_than_strands_and_strands_of_a_canopy_are_counted_right() -> None:
    guides = {
        name: {"points": [[x, 0.5 - 0.05 * k, 0] for k in range(9)], "width": 0.04, "normal": [0, 0, 1]}
        for name, x in (("a", 0.05), ("b", 0.09), ("c", 0.13))
    }
    canopy, _ = hair.hair_canopy(hair.hair_guides(guides=guides), split_u=0.35)
    _, _, report = rigged(canopy, {"h": {"count": 5}})
    # The strand in the middle is grown into both others, and its two walls are still one strand.
    assert sorted(row["strands"] for row in report["chains"].values()) == [["a"], ["b"], ["c"]]
    assert report["warnings"] == ["h has 3 chains and not 5: that is all its strands give"]


def test_a_card_keeps_its_section_while_it_swings() -> None:
    # Two chains side by side: weighed point by point, the two edges of a card follow different ones.
    locks = cards(a=(0.02, 0), b=(0.05, 0), c=(0.08, 0))
    skeleton, table, _ = rigged(locks, {"sheet": {"count": 2}})
    springs, _ = rig.spring_bones(skeleton, chains=table)
    pose, _ = simulate.spring_swing(turned(skeleton, -60), turned(skeleton, 60), spring_bones=springs, over_s=0.25)
    made = strands.lines(
        locks.point["position"],
        locks.point["curve_u"],
        locks.corner["point"],
        locks.face["size"],
        strand=locks.face["curve_index"],
        regions={},
    )
    assert len(made.position) == len({(round(x, 4), round(y, 4)) for x, y, _ in made.position.tolist()})
    pairs = np.array([[i, j] for r in range(len(made.position)) for i, j in [np.flatnonzero(made.ring == r)[[0, -1]]]])

    def stretch(geometry: Geometry) -> float:
        width = [
            np.linalg.norm(np.subtract(*g.point["position"][pairs.T].astype(float)), axis=1) for g in (locks, geometry)
        ]
        wide = width[0] > 0.01
        return float(np.abs(width[1][wide] / width[0][wide] - 1).max())

    bound, _ = skin.bind_chains(locks, skeleton, chains=table)
    plain, _ = skin.bind_chains(locks.replace(point={"curve_u": None}), skeleton, chains=table)
    assert stretch(skin.pose_skin(plain, pose)) > 0.1
    assert stretch(skin.pose_skin(bound, pose)) < 0.04
    # All points of a ring have the same weights to the last bit.
    for column in ("skin_joint", "skin_weight"):
        rows = bound.point[column]
        assert all(len(np.unique(rows[made.ring == ring], axis=0)) == 1 for ring in range(len(made.position)))


def test_strands_with_too_few_rings_to_bend_are_named() -> None:
    straight = {name: {"points": [[x, 0.5, 0], [x, 0.1, 0]], "width": 0.03} for name, x in (("a", 0.1), ("b", 0.2))}
    straight["b"]["points"] = [[0.2, 0.5 - 0.025 * k, 0] for k in range(17)]
    locks, _ = hair.hair_cards(hair.hair_guides(guides=straight))
    skeleton, table, _ = rigged(locks, {"both": {"count": 2}})
    _, report = skin.bind_chains(locks, skeleton, chains=table)
    (told,) = report["warnings"]
    assert told.startswith("too few rings to bend with their bones: a;")
    skeleton, table, _ = rigged(locks, {"b": {"strands": "b"}})
    assert skin.bind_chains(locks, skeleton, chains=table)[1]["warnings"] == []


def test_a_chain_that_begins_too_near_the_tips_is_told() -> None:
    locks = cards(a=(0.1, 0), b=(0.2, 0))
    chains = {"late": {"strands": "a", "start": 0.95, "joints": 2}, "early": {"strands": "b", "joints": 2}}
    skeleton, table, _ = rigged(locks, chains)
    _, report = skin.bind_chains(locks, skeleton, chains=table)
    held = [line for line in report["warnings"] if "too near" in line or "so near" in line]
    assert len(held) == 1
    assert held[0].startswith("the chain begins so near the tips of a that they stay with head;")


def test_the_wrong_table_and_a_mesh_without_names_are_told_what_to_do() -> None:
    locks = cards(a=(0.1, 0))
    skeleton, table, report = rigged(locks, {"a": {"strands": "a"}})
    for wrong in (skin.bind_chains, rig.spring_bones):
        with pytest.raises(ValueError, match="its report only tells about them"):
            wrong(
                locks if wrong is skin.bind_chains else skeleton,
                *([skeleton] * (wrong is skin.bind_chains)),
                chains=report["chains"],
            )
    plain = Geometry.polygons(locks.point["position"][:3], [0, 1, 2])
    with pytest.raises(ValueError, match="leave `strands` out in rig"):
        skin.bind_chains(plain, skeleton, chains=table)
    rows = {"a": table.value["a"], "b": {**table.value["a"], "parent": "neck"}}
    with pytest.raises(ValueError, match=r"root_joint is needed, as the chains hang below \['head', 'neck'\]"):
        skin.bind_chains(locks, skeleton, chains=rows)


def test_strands_grown_together_are_weighed_apart_when_they_are_bound() -> None:
    # Two strips that share a row of points. As one wide strand all points of a height would get the same weights.
    x, rows = (0.05, 0.1, 0.15), 9
    points = [[at, 0.5 - 0.05 * k, 0] for k in range(rows) for at in x]
    quads = [[3 * k + s, 3 * k + s + 1, 3 * k + s + 4, 3 * k + s + 3] for k in range(rows - 1) for s in (0, 1)]
    sheet = Geometry.polygons(points, np.array(quads), 4).replace(
        point={"curve_u": np.repeat(np.linspace(0, 1, rows), 3).astype(np.float32)},
        face={"curve_index": np.tile([0, 1], rows - 1).astype(np.int32)}
        | {f"region/{n}": np.tile([n == "a", n == "b"], rows - 1) for n in "ab"},
    )
    skeleton, table, _ = rigged(sheet, {"a": {"strands": "a"}, "b": {"strands": "b"}})
    bound, _ = skin.bind_chains(
        sheet,
        skeleton,
        chains={k: list(v["joints"]) for k, v in table.value.items()},
        root_joint="head",
        falloff_m=0.02,
    )
    ours = weight_of(bound, list(table.value["a"]["joints"])).reshape(rows, 3)[-1]
    assert ours[0] - ours[2] > 0.6


def test_hit_radii_reach_as_far_as_the_cards_do() -> None:
    # A wide card edge on to a ball: its edge comes 3 cm nearer than its middle.
    locks = cards(a=(0.2, 0))
    skeleton, table, _ = rigged(locks, {"a": {"strands": "a"}})
    bound, _ = skin.bind_chains(locks, skeleton, chains=table)
    shape = {"kind": "sphere", "offset": [0, 0.1, 0], "radius": 0.05}
    ball = Data({"colliders": {"ball": {"joint": "head", "shape": shape}}, "collider_groups": {"body": ["ball"]}})

    def radii(strands: Geometry | None = None) -> list[float]:
        springs, _ = rig.spring_bones(skeleton, chains=table, colliders=ball, strands=strands)
        return [row["hit_radius"] for row in springs.value["springs"][0]["joints"]]

    assert radii() == [0.02] * 6
    assert radii(strands=bound)[2] == pytest.approx(0.03, abs=2e-3)
    sheet = cards(**{f"a{k}": (0.2 + 0.05 * k, 0) for k in range(5)})
    skeleton, table, _ = rigged(sheet, {"a": {}})
    bound, _ = skin.bind_chains(sheet, skeleton, chains=table)
    assert radii(strands=bound)[2] == 0.06, "a wide sheet does not float a hand's breadth off the body"
    # What lies further down the strand is not on its side, though the ball is under the tip.
    below = {"kind": "sphere", "offset": [0.2, -0.3, 0], "radius": 0.05}
    under = Data({"colliders": {"ball": {"joint": "head", "shape": below}}, "collider_groups": {"body": ["ball"]}})
    alone = cards(a=(0.2, 0))
    skeleton, table, _ = rigged(alone, {"a": {}})
    bound, _ = skin.bind_chains(alone, skeleton, chains=table)
    springs, _ = rig.spring_bones(skeleton, chains=table, colliders=under, strands=bound)
    assert springs.value["springs"][0]["joints"][1]["hit_radius"] == pytest.approx(0.02)
    # A joint that is scaled scales its collider.
    worlds = {"head": np.diag([2.0, 2.0, 2.0, 1.0])}
    gap, way = clearances(worlds, ball.value["colliders"], np.array([1.0, 0.2, 0.0]))["ball"]
    assert gap == pytest.approx(0.9)
    np.testing.assert_allclose(way, [-1, 0, 0], atol=1e-12)


def test_a_trial_names_the_strands_that_get_into_the_body_and_the_pose() -> None:
    locks = cards(back=(0, -0.1), side=(0.4, 0))
    skeleton, table, _ = rigged(locks, {"back": {"strands": "back"}, "side": {"strands": "side"}})
    bound, _ = skin.bind_chains(locks, skeleton, chains=table)
    spheres = {
        name: {"joint": "neck", "shape": {"kind": "sphere", "offset": [x, 0, 0], "radius": 0.01}}
        for name, x in (("far", 3.0), ("near", 0.8))
    }
    colliders = Data({"colliders": spheres, "collider_groups": {"all": list(spheres)}})
    springs, _ = rig.spring_bones(skeleton, chains=table, colliders=colliders)
    # A flat back just in front of the hair, which hangs from the neck.
    wall = [[x, y, -0.05] for x, y in ((-1, -1), (-1, 0.45), (1, 0.45), (1, -1))]
    trunk = Geometry.polygons(wall, [0, 1, 2, 3], 4).replace(
        point={"skin_joint": np.zeros((4, 1), np.uint16), "skin_weight": np.ones((4, 1), np.float32)},
        whole={"joints": ("neck",)},
    )
    away = trunk.replace(point={"position": trunk.point["position"] + [4, 0, 0]})
    trunk, _ = mesh.combine(wall=trunk, away=away)
    depth, report = skin.strand_trial(bound, skeleton, spring_bones=springs, chains=table, trunk=trunk)
    worst = report["inside"]["back"]
    assert (worst["part"], worst["pose"]) == ("trunk", "down")
    assert (worst["region"], worst["joint"], worst["collider"]) == ("wall", "neck", "near")
    x, y, z = worst["at"]
    assert abs(x) < 0.04
    assert -1 < y < 0.45
    assert z + 0.05 == pytest.approx(worst["depth_m"], abs=1e-6)
    assert depth.value["down"][worst["when"]]["trunk"]["back"] == worst["depth_m"] > 0.02
    up = [parts["trunk"].get("back", 0) for parts in depth.value.get("up", {}).values()]
    assert max(up, default=0) < 0.6 * worst["depth_m"]
    (told,) = report["warnings"]
    assert f"back {1000 * worst['depth_m']:.0f} mm into trunk (down, {worst['when']})" in told

    # What lies in the body as it was modelled does not count, and a pose of one's own takes the place of the others.
    _, still = skin.strand_trial(bound, skeleton, spring_bones=springs, chains=table, poses={"held": {}}, trunk=trunk)
    assert still == {"inside": {}, "warnings": []}
    with pytest.raises(ValueError, match="needs the parts of the body"):
        skin.strand_trial(bound, skeleton, spring_bones=springs, chains=table)
    lists = {name: list(row["joints"]) for name, row in table.value.items()}
    with pytest.raises(ValueError, match="poses are needed"):
        skin.strand_trial(bound, skeleton, spring_bones=springs, chains=lists, trunk=trunk)


def test_a_trial_lets_the_springs_come_to_rest_and_names_parts_that_cannot_move() -> None:
    # A lock that sticks out over a table and sinks through it slowly, long after the body has stopped.
    guides = {"lock": {"points": [[0.1 + 0.025 * k, 0.3, 0] for k in range(17)], "width": 0.03}}
    lock, _ = hair.hair_cards(hair.hair_guides(guides=guides))
    skeleton, table, _ = rigged(lock, {"lock": {}})
    bound, _ = skin.bind_chains(lock, skeleton, chains=table)
    springs, _ = rig.spring_bones(skeleton, chains=table, gravity_power=0.4, stiffness_force=0.2, drag_force=0.9)
    top = Geometry.polygons([[-1, 0.27, 1], [1, 0.27, 1], [1, 0.27, -1], [-1, 0.27, -1]], [0, 1, 2, 3], 4)
    under = top.point["position"] - np.array([0, 1, 0], np.float32)
    table_top = Geometry.polygons(np.r_[top.point["position"], under], [[0, 1, 2, 3], [7, 6, 5, 4]], 4)
    held: dict[str, Any] = {"held": {}}
    depth, report = skin.strand_trial(
        bound, skeleton, spring_bones=springs, chains=table, poses=held, over_s=0.05, table=table_top
    )
    stops = depth.value["held"].get("as it stops", {}).get("table", {}).get("lock", 0.0)
    assert report["inside"]["lock"]["when"] == "at rest"
    assert report["inside"]["lock"]["depth_m"] > max(0.1, 10 * stops)
    assert "no weights, so they stand still in every pose: table;" in report["warnings"][1]


def test_springs_keep_the_modelled_shape_at_rest_or_say_why_not() -> None:
    # A lock that sticks out to the side, where gravity bends it, close to a ball.
    side = {"lock": {"points": [[0.1 + 0.05 * k, 0.3, 0] for k in range(5)], "width": 0.03}}
    skeleton, table, _ = rigged(
        hair.hair_guides(guides=side),
        {
            "lock": {},
        },
    )
    ball = Data(
        {
            "colliders": {
                "ball": {"joint": "head", "shape": {"kind": "sphere", "offset": [0.15, 0.1, 0], "radius": 0.09}}
            },
            "collider_groups": {"body": ["ball"]},
        }
    )
    springs, report = rig.spring_bones(skeleton, chains=table, colliders=ball)
    assert report["rest_shift_m"]["lock"] == pytest.approx(0, abs=1e-6)
    assert report["warnings"] == []
    radii = [row["hit_radius"] for row in springs.value["springs"][0]["joints"]]
    # The second joint hangs 1 cm over the ball and gets no more than that, the others get the usual 2 cm.
    assert radii[0] == pytest.approx(0.01, abs=1e-4)
    assert radii[3] == pytest.approx(0.02)

    _, sinks = rig.spring_bones(skeleton, chains=table, gravity_power=0.5)
    assert sinks["rest_shift_m"]["lock"] > 0.05
    assert [line.split(":")[0] for line in sinks["warnings"]] == ["gravity pulls these out of shape at rest"]
    assert f"lock {1000 * sinks['rest_shift_m']['lock']:.0f} mm" in sinks["warnings"][0]

    _, pushed = rig.spring_bones(skeleton, chains=table, colliders=ball, hit_radius=0.04)
    assert pushed["rest_shift_m"]["lock"] > 0.01
    assert "off ball" in pushed["warnings"][0]


def test_colliders_leave_the_strands_room() -> None:
    tips = [[0, 0.2, 0], [0.1, 0.1, 0], [-0.1, 0.1, 0], [0, 0.1, 0.1], [0, 0.1, -0.1], [0, 0, 0]]
    skull = Geometry.polygons(tips, [0, 1, 2, 3, 4, 5])
    everywhere = {"head": [0, 1, 2, 3, 4, 5]}
    locks = cards(a=(0.08, 0))
    skeleton, table, _ = rigged(locks, {"a": {"strands": "a"}})
    full, _ = rig.fit_colliders(skull, skeleton, joints=everywhere, kind="sphere")
    room, report = rig.fit_colliders(skull, skeleton, joints=everywhere, kind="sphere", clear=table)
    assert report["cleared"] == {"head_col": full.value["colliders"]["head_col"]["shape"]["radius"]}
    assert report["per_collider"]["head_col"]["radius_m"] == room.value["colliders"]["head_col"]["shape"]["radius"]
    worlds = dict(zip(skeleton.names, rig.world_matrices(skeleton), strict=True))
    gaps = [
        clearances(worlds, room.value["colliders"], pivot(skeleton, joint))["head_col"][0]
        for joint in table.value["a"]["joints"][1:]
    ]
    assert min(gaps) == pytest.approx(0.005, abs=1e-6), "margin_m is left to the nearest joint"
    _, before = rig.spring_bones(skeleton, chains=table, colliders=full, hit_radius=0.0)
    _, after = rig.spring_bones(skeleton, chains=table, colliders=room, hit_radius=0.0)
    assert before["rest_shift_m"]["a"] > 0.005
    assert after["rest_shift_m"]["a"] == pytest.approx(0, abs=1e-6)
    both, _ = rig.fit_colliders(skull, skeleton, joints={"neck": [0, 1, 2]}, base=room)
    assert set(both.value["colliders"]) == {"head_col", "neck_col"}
    # A second collider of one joint stands beside the first and does not take its place.
    again, _ = rig.fit_colliders(skull, skeleton, joints=everywhere, base=both)
    assert again.value["colliders"]["head_col"] == both.value["colliders"]["head_col"]
    assert set(again.value["collider_groups"]["default"]) == {"head_col", "neck_col", "head_col.2"}


def test_a_collider_that_gives_way_too_far_is_told() -> None:
    ball = [[0.1 * a, 0.1 + 0.1 * b, 0.1 * c] for a, b, c in np.vstack([np.eye(3), -np.eye(3)]).tolist()]
    skull = Geometry.polygons(ball, [0, 1, 2, 3, 4, 5])
    everywhere = {"head": list(range(6))}
    near, _, _ = rigged(cards(a=(0.04, 0)), {"a": {}})
    chains = {"a": [name for name in near.names if ".a." in name]}
    _, report = rig.fit_colliders(skull, near, joints=everywhere, kind="sphere", clear=chains)
    assert "went from 105 to 35 mm to clear spring.hair.a.05" in report["warnings"][0]
    through, _, _ = rigged(cards(a=(0.0, 0)), {"a": {}})
    out, report = rig.fit_colliders(skull, through, joints=everywhere, kind="sphere", clear=chains)
    assert out.value["colliders"] == {}
    assert out.value["collider_groups"] == {"default": ()}
    assert report["warnings"] == ["head_col is left out: spring.hair.a.05 hangs in the middle of it"]


def test_without_a_choice_colliders_stand_where_the_strands_can_get() -> None:
    joints = {"head": 0.1, "hip": 0.25, "foot": -0.9, "finger": 0.18}
    base = rig.append_chains(chains=[[(name, [0, y, 0])] for name, y in joints.items()])
    out, _ = rig.cluster_chains(cards(a=(0.12, 0)), base, parent="head", chains={"a": {}})
    skeleton, table = out["skeleton"], out["chains"]
    assert isinstance(skeleton, Skeleton)
    points, owner = [], []
    for name, y in joints.items():
        size = 0.005 if name == "finger" else 0.05
        points += [[size * a, y + size * b, size * c] for a, b, c in np.vstack([np.eye(3), -np.eye(3)]).tolist()]
        owner += [[skeleton.names.index(name)]] * 6
    body = Geometry.polygons(points, np.arange(24).reshape(-1, 3)).replace(
        point={"skin_joint": np.array(owner, np.uint16), "skin_weight": np.ones((24, 1), np.float32)},
        whole={"joints": skeleton.names},
    )
    found, report = rig.fit_colliders(body, skeleton, clear=table)
    assert set(found.value["colliders"]) == set(report["per_collider"]) == {"head_col", "hip_col"}
    everything, _ = rig.fit_colliders(body, skeleton)
    assert len(everything.value["colliders"]) == 4

    # Short hair gets to none. What was there before stays, and the character is still made.
    short = {"f": {"points": [[0, 1.0 - 0.01 * k, 0.1] for k in range(9)], "width": 0.03, "normal": [0, 0, 1]}}
    fringe, _ = hair.hair_cards(hair.hair_guides(guides=short))
    out, _ = rig.cluster_chains(fringe, base, parent="head", chains={"f": {}})
    away, table = out["skeleton"], out["chains"]
    assert isinstance(away, Skeleton)
    for given, kept in ((None, {"colliders": {}, "collider_groups": {}}), (found, found.value)):
        same, report = rig.fit_colliders(body, away, clear=table, base=given)
        assert same.value == kept
        assert report["note"] == "the chains do not reach this body, so no collider is added"
        assert rig.spring_bones(away, chains=table, colliders=same)[1]["warnings"] == []


def test_numbers_of_springs_go_by_the_names_of_chains() -> None:
    skeleton, table, _ = rigged(cards(**LOCKS), {"tail.L": {"strands": "tail*.L"}, "cap": {"strands": "cap"}})
    springs, _ = rig.spring_bones(
        skeleton, chains=table, stiffness_force={"tail*": (0.8, 0.4)}, drag_force={"cap": 0.7}
    )
    by_name = {row["name"]: row["joints"] for row in springs.value["springs"]}
    assert [round(row["stiffness"], 2) for row in by_name["tail.L"]] == [0.8, 0.7, 0.6, 0.5, 0.4, 0.4]
    assert {row["stiffness"] for row in by_name["cap"]} == {1.0}
    assert ({row["drag_force"] for row in by_name["cap"]}, by_name["tail.L"][0]["drag_force"]) == ({0.7}, 0.4)
    with pytest.raises(ValueError, match="no chain is named 'tial"):
        rig.spring_bones(skeleton, chains=table, gravity_power={"tial*": 1.0})


def test_a_swing_is_seen_on_the_way_and_ends_where_it_settles() -> None:
    locks = cards(**LOCKS)
    skeleton, table, _ = rigged(locks, {"tail.L": {"strands": "tail*.L"}})
    springs, _ = rig.spring_bones(skeleton, chains=table)
    end, tip = turned(skeleton, 80), "spring.hair.tail.L.end"
    stiff = pivot(end, tip)
    lag = {}
    for at in (0.0, 0.1, 0.2, 4.0):
        pose, report = simulate.spring_swing(skeleton, end, spring_bones=springs, over_s=0.2, at_s=at)
        lag[at] = report["lag_m"]["tail.L"]
        if at == 0.2:
            assert np.linalg.norm(pivot(pose, tip) - stiff) == pytest.approx(lag[at], abs=1e-5)
            stop, _ = simulate.spring_swing(skeleton, end, spring_bones=springs, over_s=0.2)
            np.testing.assert_array_equal(stop.joint["rotation"], pose.joint["rotation"])
    assert lag[0.0] == pytest.approx(0, abs=1e-6)
    assert lag[0.1] > 0.02
    assert lag[0.2] > 0.05
    assert lag[4.0] < 1e-3
    settled, _ = simulate.spring_settle(end, spring_bones=springs)
    np.testing.assert_allclose(pivot(settled, tip), stiff, atol=1e-3)
    with pytest.raises(ValueError, match="the same joints"):
        simulate.spring_swing(head(), end, spring_bones=springs)


def test_posed_moves_what_has_weights_and_the_morphs_of_a_pose() -> None:
    locks = cards(cap=(0, 0.1))
    skeleton, table, _ = rigged(locks, {"cap": {"strands": "cap"}})
    bound, _ = skin.bind_chains(locks, skeleton, chains=table)
    shift = np.zeros_like(locks.point["position"])
    shift[:, 2] = 0.01
    parts: dict[str, Any] = {
        "guide": locks.replace(whole={"deliver": False}),
        "hair": bound.replace(point={"morph/puff": shift}),
        "loose": locks,
        "lash": locks.replace(point={"morph/puff": shift}),
        "material/hair": Data({"open_pbr": {}}),
        "skeleton": skeleton,
    }
    with pytest.warns(kata.StepWarning, match="no weights, so they stay where they are: loose, lash;"):
        half = kata.posed(parts, turned(skeleton, 180))
    np.testing.assert_allclose(at_points(half, "hair")[:, [0, 2]], -locks.point["position"][:, [0, 2]], atol=1e-5)
    assert half["loose"] is locks
    assert half.keys() == parts.keys()
    assert half["material/hair"] is parts["material/hair"]
    with pytest.warns(kata.StepWarning):
        puffed = kata.posed(parts, skeleton, pose=Data({"morphs": [{"morph": "puff", "weight": 1.0}]}))
    for slot in ("hair", "lash"):
        np.testing.assert_allclose(at_points(puffed, slot), locks.point["position"] + shift, atol=1e-6)


def test_the_rig_follows_when_a_strand_is_added_or_moved(tmp_path: Path) -> None:
    library = kata.Library(tmp_path)
    made = library.add("head", head(), kind="geometry", source="test", author="test", license="MIT")

    def lock(x: float) -> dict[str, Any]:
        return {"points": [[x, 0.5 - 0.05 * k, 0] for k in range(9)], "width": 0.06}

    guides = {"a0": lock(0.1), "top": lock(0.0)}
    live = kata.Live
    c = kata.Character(library).apply(source.load, "bones", id="bones", value=made)
    c = c.apply(hair.hair_guides, "lines", id="lines", guides=guides).apply(
        hair.hair_cards, "cards", id="cards", guides=live("lines")
    )
    chains = {"a": {"strands": "a*"}}
    c = c.apply(
        rig.cluster_chains,
        {"skeleton": "skeleton", "chains": "chains"},
        id="chains",
        curves=live("cards"),
        skeleton=live("bones"),
        parent="head",
        chains=chains,
    )
    c = c.apply(skin.bind_chains, "hair", id="weights", geometry=live("cards"), skeleton="skeleton", chains="chains")
    c = c.apply(rig.spring_bones, "spring_bones", id="springs", skeleton="skeleton", chains="chains")
    more = c.revise("lines", guides={**guides, "a1": lock(0.3)})
    assert (c.report("weights") or {})["still"] == ["top"]
    assert [(each.report("chains") or {})["chains"]["a"]["strands"] for each in (c, more)] == [["a0"], ["a0", "a1"]]
    skeleton, bound = more["skeleton"], more["hair"]
    assert isinstance(skeleton, Skeleton)
    assert isinstance(bound, Geometry)
    assert pivot(skeleton, "spring.hair.a.01")[0] == pytest.approx(0.2, abs=2e-3)
    assert weight_of(bound, ["head"])[points_of(bound, "a1")].min() < 0.05
    # No loose cards or guide lines at rest on top of the moving hair.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        posed = kata.posed(more, skeleton)
        assert {name for name, part in posed.items() if isinstance(part, Geometry)} == {"hair"}
    marked = more.apply(mesh.set_deliver, "cards", deliver=False)
    assert isinstance(marked["hair"], Geometry)
    assert "deliver" not in marked["hair"].whole
    assert "hair" in kata.posed(marked, skeleton)
    assert "hair" in kata.export_glb(marked.values)[1]["exported"]
    # The springs that leave in the file are those of the slot.
    _, report = kata.export_glb(more)
    note = next(
        row["note"] for row in report["manifest"] if row["subject"] == "spring_bones" and row["kind"] == "converted"
    )
    assert "1 springs, 5 active spring joints" in note


def test_a_morph_that_moves_little_takes_little_room_and_comes_back_whole(tmp_path: Path) -> None:
    sheet = Geometry.polygons(
        [[x, y, 0] for y in range(40) for x in range(40)],
        np.array(
            [[y * 40 + x, y * 40 + x + 1, y * 40 + x + 41, y * 40 + x + 40] for y in range(39) for x in range(39)]
        ),
        4,
    )
    offsets = {name: np.zeros((1600, 3), np.float32) for name in ("blink", "all")}
    offsets["blink"][100:110] = [0.0, -0.1, 0.02]
    offsets["blink"][105] = [0.0, -2e-6, 0.0]  # However little a point moves, it is listed.
    offsets["all"][:] = [0.1, 0, 0]
    part = sheet.replace(point={f"morph/{name}": row for name, row in offsets.items()})
    data, _ = kata.export_glb({"part/face": part})
    size = struct.unpack("<I", data[12:16])[0]
    root = json.loads(data[20 : 20 + size])
    targets = [root["accessors"][row["POSITION"]] for row in root["meshes"][0]["primitives"][0]["targets"]]
    names = root["meshes"][0]["extras"]["targetNames"]
    kept = {name: row.get("sparse", {}).get("count") for name, row in zip(names, targets, strict=True)}
    assert kept == {"blink": 10, "all": None}
    low = targets[names.index("blink")]["min"]
    assert low == pytest.approx([0, -0.1, 0])
    (tmp_path / "face.glb").write_bytes(data)
    values, report = kata.io.external.read(tmp_path / "face.glb")
    assert report["losses"] == []
    back = values["part/face"]
    assert isinstance(back, Geometry)
    order = np.lexsort(back.point["position"].T)
    for name, row in offsets.items():
        expected = row[np.lexsort(sheet.point["position"].T)]
        np.testing.assert_array_equal(back.point[f"morph/{name}"][order], expected)


def test_an_export_tells_a_row_of_landmarks_in_one_word() -> None:
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    mark = {"face": 0, "triangle": 0, "barycentric": [1, 0, 0]}
    marks = {f"eye.L.upper.{k:02}": mark for k in range(40)} | {"nose.tip": mark}
    _, report = kata.export_glb(
        {"part/face": tri.replace(whole={"landmarks": marks}), "part/other": mesh.mirror(tri)[0]}
    )
    assert [line for line in report["losses"] if "landmarks" in line] == [
        "part face: landmarks: eye.L.upper.* (40), nose.tip"
    ]


def test_rings_are_found_on_forks_and_where_strands_are_grown_together() -> None:
    # A trunk of three rings of two points that parts into two arms.
    place = np.array([0, 0, 0.5, 0.5, 1, 1, 1, 1], np.float32)
    faces = np.array([0, 1, 3, 2, 2, 3, 5, 4, 2, 3, 7, 6])
    x = (0, 1, 0, 1, -2, -1, 2, 3)
    position = np.array([[at, -u, 0] for u, at in zip(place, x, strict=True)], np.float32)
    arm = {"arm": np.array([False, True, False])}
    noise = np.arange(8, dtype=np.float32) * 1e-7
    made = strands.lines(position, place + noise, faces, np.full(3, 4), strand=np.zeros(3), regions=arm)
    assert sorted(made.position[:, 0].tolist()) == [-1.5, 0.5, 0.5, 2.5]
    assert {tuple(made.position[row][:, 0].tolist()) for row in made.edge} == {(0.5, 0.5), (0.5, -1.5), (0.5, 2.5)}
    assert made.position[made.edge[made.region["arm"]]][0, 1, 0] == -1.5
    at, links, rings = strands.sections(made, position)
    assert rings.tolist() == made.ring.tolist()
    assert at[:, 0].tolist() == [0.5, 0.5, 0.5, 0.5, -1.5, -1.5, 2.5, 2.5]
    assert len(links) == 3 * 4

    # Two strands side by side that share a row of points: each has a line of its own, and that row stands for itself.
    sheet = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, -1, 0], [1, -1, 0], [2, -1, 0]], np.float32)
    grown = strands.lines(
        sheet, -sheet[:, 1], np.array([0, 1, 4, 3, 1, 2, 5, 4]), np.full(2, 4), strand=np.arange(2), regions={}
    )
    assert sorted(grown.position[:, 0].tolist()) == [0.5, 0.5, 1.5, 1.5]
    at, _, rings = strands.sections(grown, sheet)
    assert at[:, 0].tolist() == [0.5, 1, 1.5, 0.5, 1, 1.5]
    assert len(np.unique(rings)) == len(sheet)


def test_the_crown_of_a_canopy_is_not_taken_for_one_wide_strand() -> None:
    angles = np.linspace(-1.2, 1.2, 6)
    guides = {
        f"s{k}": {"points": [[0.12 * math.sin(a), 0.5 - 0.04 * i, 0.12 * math.cos(a)] for i in range(9)], "width": 0.05}
        for k, a in enumerate(angles)
    }
    canopy, _ = hair.hair_canopy(hair.hair_guides(guides=guides), split_u=0.4)
    chains = {f"s{k}": {"strands": f"s{k}"} for k in range(6)}
    skeleton, table, _ = rigged(canopy, chains)
    for k, a in enumerate(angles):
        root = pivot(skeleton, f"spring.hair.s{k}.01")
        assert math.atan2(root[0], root[2]) == pytest.approx(a, abs=0.1)
    bound, _ = skin.bind_chains(canopy, skeleton, chains=table)
    tips = canopy.point["position"][:, 1] < 0.25
    for k in range(6):
        own = np.setdiff1d(points_of(bound, f"s{k}"), np.flatnonzero(~tips))
        assert weight_of(bound, list(table.value[f"s{k}"]["joints"]))[own].min() > 0.99


def test_part_tags_do_not_move_unmatched_strands_even_after_another_combine() -> None:
    group, _ = mesh.combine(tail_piece=cards(tail0=(0.1, 0), cap=(0.12, 0)), other=cards(still=(0.2, 0)))
    joined, _ = mesh.combine(tail_all=group, last=cards(end=(0, 0.1)))
    skeleton, table, report = rigged(joined, {"swing": {"strands": "tail*"}})
    assert report["chains"]["swing"]["strands"] == ["tail0"]
    assert set(report["still"]) == {"cap", "still", "end"}
    assert "tail_piece" in report["warnings"][0]
    bound, told = skin.bind_chains(joined, skeleton, chains=table)
    assert set(told["still"]) == set(report["still"])
    np.testing.assert_array_equal(weight_of(bound, ["head"])[points_of(joined, "cap")], 1)


def test_short_members_do_not_shorten_a_woven_structure() -> None:
    spine = hair.hair_guides(
        guides={"weave": {"points": [[0, 0.5, 0], [0, 0.3, 0], [0, 0.1, 0]], "width": 0.04, "normal": [0, 0, 1]}}
    )
    woven, _ = curve.curve_braid(spine, pattern="french", crossings=5, samples=49, feed_pairs=3, feed_end_u=0.65)
    for geometry in [woven, hair.hair_cards(woven)[0]]:
        skeleton, table, report = rigged(geometry, {"all": {"strands": "weave"}})
        assert report["chains"]["all"]["strands"] == ["weave"]
        assert report["chains"]["all"]["curve_count"] == 9
        assert len(table.value["all"]["structures"]) == 1
        tip = pivot(skeleton, table.value["all"]["joints"][-2])
        np.testing.assert_allclose(tip, [0, 0.1, 0], atol=0.002)


@pytest.mark.parametrize("isolate_by", ["region", "structure"])
def test_isolation_keeps_sibling_chains_off_each_others_strands(isolate_by: str) -> None:
    locks = cards(a=(0.1, 0), b=(0.11, 0))
    locks = locks.replace(face={"curve_structure": np.where(locks.face["region/a"], 9, 17)})
    skeleton, table, report = rigged(locks, {"both": {"count": 2}})
    blended, _ = skin.bind_chains(locks, skeleton, chains=table, falloff_m=0.2)
    isolated, _ = skin.bind_chains(locks, skeleton, chains=table, isolate_by=isolate_by, falloff_m=0.2)
    for chain, row in report["chains"].items():
        other = "b" if row["strands"] == ["a"] else "a"
        points = points_of(locks, other)
        joints = list(table.value[chain]["joints"])
        assert weight_of(blended, joints)[points].max() > 0.1
        assert weight_of(isolated, joints)[points].max() == 0


def test_what_belongs_to_no_structure_leaves_the_points_of_a_named_line_alone() -> None:
    def of(geometry: Geometry) -> list[int]:
        return list(strands.structures(geometry.point, geometry.corner, geometry.face, geometry.edge))

    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], dtype=np.float32)
    quads = Geometry.polygons(points, [0, 1, 2, 3, 1, 4, 5, 2], [4, 4])
    line = np.array([[0, 1], [1, 4]], dtype=np.uint32)
    named = quads.replace(edge={"point": line, "curve_structure": np.zeros(2, dtype=np.int32)})
    expected = [0, 0, -1, -1, 0, -1]
    assert of(named) == expected
    ids = named.point["id"]
    seamed, _ = texture.uv_unwrap(named, seams=[[1, 2]])
    tagged, _ = mesh.tag_region(named, "side", line=[int(ids[1]), int(ids[2])])
    for more in (seamed, tagged):
        assert -1 in more.edge["curve_structure"]
        assert of(more) == expected
    assert of(quads.replace(face={"curve_structure": np.array([0, -1], dtype=np.int32)})) == [0, 0, 0, 0, -1, -1]


def test_truncation_keeps_mirror_pairs_and_warns_about_lost_weight() -> None:
    locks = cards(**{"s.L": (0.02, 0), "s.R": (-0.02, 0), "mid": (0, 0)})
    skeleton, table, _ = rigged(locks, {"all": {"count": 3, "joints": 4}})
    bound, report = skin.bind_chains(locks, skeleton, chains=table, falloff_m=0.2)
    assert report["max_dropped_weight"] > 0.10
    assert any("dropped" in warning and "falloff_m" in warning for warning in report["warnings"])
    middle = points_of(locks, "mid")
    left, right = (table.value[f"all.{side}"]["joints"] for side in ("L", "R"))
    assert weight_of(bound, list(left))[middle].max() > 0.1
    for a, b in zip(left, right, strict=True):
        np.testing.assert_allclose(weight_of(bound, [a])[middle], weight_of(bound, [b])[middle], atol=1e-6)


def test_it_finds_the_hair_that_hangs_free_and_leaves_the_rest() -> None:
    turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rings = [
        [[0.1 * np.sin(b) * np.cos(a), 0.1 * np.cos(b), 0.1 * np.sin(b) * np.sin(a)] for a in turn]
        for b in np.linspace(0.05, 3.09, 14)
    ]
    skull = surface.subd_cage(rings, closed=True)
    place = rig.append_chains(chains=[[("neck", [0, -0.1, 0]), ("head", [0, 0, 0])]])

    def over(angle: float) -> list[float]:
        return [0.11 * float(np.sin(angle)), 0.11 * float(np.cos(angle)), 0.0]

    down = [[0, -0.08 * k, -0.13] for k in range(6)]
    guides = {
        "cap": [over(a) for a in np.linspace(0, 1.4, 9)],
        "tail": [[0, 0.06, -0.085], [0, 0.07, -0.12], *down],
        "tail2": [[0.01, 0.06, -0.085], [0.01, 0.07, -0.12], *([x + 0.01, y, z] for x, y, z in down)],
        "tuft": [[0, -0.41, -0.13], [0, -0.5, -0.13], [0, -0.6, -0.13]],
        "lock.L": [over(1.4), [0.115, -0.1, 0], [0.12, -0.2, 0], [0.12, -0.3, 0]],
    }
    locks = hair.hair_guides(guides={n: {"points": p, "width": 0.02} for n, p in guides.items()})
    out, report = rig.cluster_chains(locks, place, parent="head", on=skull)
    assert report["still"] == ["cap"]
    assert {name: row["strands"] for name, row in report["chains"].items()} == {
        "tail": ["tail", "tail2", "tuft"],
        "lock.L": ["lock.L"],
    }
    skeleton, table = out["skeleton"], out["chains"]
    assert isinstance(skeleton, Skeleton)
    assert isinstance(table, Data)
    assert pivot(skeleton, table.value["tail"]["joints"][-1])[1] < -0.55, "the tail goes on into its tuft"
    bound, _ = skin.bind_chains(hair.hair_cards(locks)[0], skeleton, chains=table)
    assert weight_of(bound, ["head"])[points_of(bound, "cap")].min() == 1
    with pytest.raises(ValueError, match="give chains, or on"):
        rig.cluster_chains(locks, place, parent="head")
    short, report = rig.cluster_chains(
        hair.hair_guides(guides={"cap": {"points": guides["cap"]}}), place, parent="head", on=skull
    )
    assert report["warnings"] == ["no strand hangs free of head, so none swings"]
    cap, report = skin.bind_chains(locks, place, chains=short["chains"], root_joint="head")
    assert weight_of(cap, ["head"]).min() == 1
    assert rig.fit_colliders(skin.bind_rigid(skull, place, joint="head"), place, clear=short["chains"])[1]["note"]


def test_left_and_right_never_swing_as_one_and_names_stay_apart() -> None:
    skull = surface.subd_cage(
        [
            [[0.1 * np.sin(b) * np.cos(a), 0.1 * np.cos(b), 0.1 * np.sin(b) * np.sin(a)] for a in np.arange(24) / 3.82]
            for b in np.linspace(0.05, 3.09, 14)
        ],
        closed=True,
    )
    place = rig.append_chains(chains=[[("hips", [0, -0.5, 0]), ("head", [0, 0, 0])]])

    def down(x: float) -> dict[str, Any]:
        return {"points": [[x, 0.03, -0.09], *([x, -0.05 * k, -0.13] for k in range(8))], "width": 0.02}

    def chosen(names: dict[str, float], axis: Literal["x"] | None = "x") -> dict[str, list[str]]:
        locks = hair.hair_guides(guides={name: down(x) for name, x in names.items()})
        report = rig.cluster_chains(locks, place, parent="head", on=skull, symmetry_axis=axis)[1]
        return {name: row["strands"] for name, row in report["chains"].items()}

    twins = {"tail.L": 0.02, "tail.R": -0.02, "tail.L/thin": 0.03}
    assert sorted(chosen(twins).values()) == [["tail.L", "tail.L/thin"], ["tail.R"]]
    assert len(chosen({"a": 0.02, "b": -0.02})) == 2, "one is the mirror image of the other"
    assert len(chosen({"a": 0.02, "b": -0.02}, axis=None)) == 1
    assert set(chosen({"side/a": 0.13, "side/b": -0.13})) == {"side.a", "side.b"}

    tail = hair.hair_guides(guides={"tail": down(0)})
    first, _ = rig.cluster_chains(tail, place, parent="hips", chains={"tail": {"strands": "tail"}})
    bones = first["skeleton"]
    assert isinstance(bones, Skeleton)
    assert "spring.cloth.tail.01" in bones.names
    for how in ({"on": skull}, {"chains": {"tail": {"strands": "tail"}}}):
        second, report = rig.cluster_chains(tail, bones, parent="head", **how)
        assert list(report["chains"]) == ["tail.2"]
        assert isinstance(second["skeleton"], Skeleton)
        assert "spring.hair.tail.2.01" in second["skeleton"].names
    _, report = rig.spring_bones(bones, chains=first["chains"], center="hips")
    assert "never makes them swing" in report["warnings"][0]
