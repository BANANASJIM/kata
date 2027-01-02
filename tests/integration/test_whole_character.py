"""`rig.character` puts a head on a body and makes both move, and `rig.on_head` takes along what sits on the head."""

import json
import warnings
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import face, hair, mesh, rig, simulate, skin, surface
from rig_demo import Turns
from whole import LOOK_DOWN, LOOK_LEFT, LOOK_UP, in_pose, whole

LIBRARY = Path(__file__).parents[2] / "library"
PAIRS = [("body.start", "hair.start_changli"), ("body.start_feixiao", "head.start_nelly")]
Made = Callable[[str, str], kata.Character]


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Made:
    """Whole characters, with a cache of their own: what they hold is more than stays in memory from step to step."""
    library, folder = kata.Library(LIBRARY), tmp_path_factory.mktemp("cache")

    @cache
    def make(body: str, head: str) -> kata.Character:
        c = kata.Character(library, cache=folder).use(library.get(body), id="body")
        return whole(c.use(library.get(head), id="head"))

    return make


def places(part: object) -> np.ndarray:
    assert isinstance(part, kata.Geometry)
    return np.asarray(part.point["position"], float)


def placed(c: kata.Character) -> tuple[np.ndarray, np.ndarray]:
    """How the head went to the neck: a matrix and a shift."""
    told = c.report("rig/place")
    assert told is not None
    return told["scale"] * np.array(told["rotation"]), np.array(told["translation"])


def turned(c: kata.Character, turns: Turns) -> np.ndarray:
    """The matrix by which the head joint moves from its rest."""
    held = c["skeleton"]
    assert isinstance(held, kata.Skeleton)
    at = held.names.index("head")
    posed = rig.pose_skeleton(held, turns=turns, drivers=c["drivers"])
    return np.asarray(rig.world_matrices(posed)[at] @ np.linalg.inv(rig.world_matrices(held)[at]), float)


@pytest.mark.parametrize(("body", "head"), PAIRS)
def test_the_head_closes_the_neck_and_still_looks_ahead(made: Made, body: str, head: str) -> None:
    c = made(body, head)
    cage = c["body/cage"]
    assert isinstance(cage, kata.Geometry)
    assert sorted(len(rim) for rim in mesh.boundary_loops(cage)) == [24, 24], "only the eyes are open"
    seam = c.report("rig/join")
    assert seam is not None
    assert seam["seams"][0]["sharp_turns"] == []
    matrix, shift = placed(c)
    np.testing.assert_allclose(matrix, np.eye(3) * matrix[0, 0], atol=1e-3)
    assert 0.9 < matrix[0, 0] < 1.15
    assert abs(shift[0]) < 1e-6
    assert len(mesh.symmetry_map(cage)["unmatched"]) == 0


@pytest.mark.parametrize(("body", "head"), PAIRS)
def test_all_that_is_on_the_head_turns_with_it_and_the_shoulders_stay(made: Made, body: str, head: str) -> None:
    c = made(body, head)
    rest = in_pose(c, {})
    assert {"start/seed", "start/cage", "head/placed", "head/skin"}.isdisjoint(rest)
    assert {"start/teeth_upper", "start/tongue"} <= rest.keys()
    for turns in (LOOK_DOWN, LOOK_LEFT):
        posed, matrix = in_pose(c, turns, springs="off"), turned(c, turns)
        for slot in rest.keys() - {"body/skin"}:
            there = places(rest[slot]) @ matrix[:3, :3].T + matrix[:3, 3]
            np.testing.assert_allclose(places(posed[slot]), there, atol=1e-5)
        before, after = places(rest["body/skin"]), places(posed["body/skin"])
        face = rest["body/skin"].face["region/forehead"] | rest["body/skin"].face["region/chin"]
        rows = np.unique(rest["body/skin"].corner["point"].reshape(-1, 4)[face])
        np.testing.assert_allclose(after[rows], before[rows] @ matrix[:3, :3].T + matrix[:3, 3], atol=1e-5)
        low = before[:, 1] < before[rows, 1].min() - 0.2
        np.testing.assert_allclose(after[low], before[low], atol=1e-6)


def test_the_head_bends_between_the_chin_and_the_nape(made: Made) -> None:
    c = made(*PAIRS[0])
    body = c["body/skin"]
    assert isinstance(body, kata.Geometry)
    names = body.whole["joints"]
    share = (body.point["skin_weight"] * (body.point["skin_joint"] == names.index("head"))).sum(axis=1)
    np.testing.assert_allclose(body.point["skin_weight"].sum(axis=1), 1, atol=1e-5)
    for line, least, most in (("neck", 0, 0.01), ("nape.L", 0.4, 1), ("jawline.L", 0.9, 1)):
        rows = np.unique(body.edge["point"][body.edge[f"region/{line}"]])
        assert least <= share[rows].min() <= share[rows].max() <= most, line
    held = c["skeleton"]
    assert isinstance(held, kata.Skeleton)
    joint = rig.world_matrices(held)[[held.names.index("head")], :3, 3]
    assert skin.closest_points(body, joint)["signed_distance"][0] < -0.02


def test_hair_stays_as_it_lay_on_the_head(made: Made) -> None:
    c = made(*PAIRS[0])
    library = kata.Library(LIBRARY)
    alone = kata.Character(library).use(library.get("hair.start_changli"), id="hair")
    matrix, shift = placed(c)
    for layer in ("inner", "middle", "outer", "fine"):
        there = places(alone[f"hair/{layer}"]) @ matrix.T + shift
        np.testing.assert_allclose(places(c[f"hair/{layer}"]), there, atol=1e-5)


def strip(x: float, top: float, length: float) -> dict[str, Any]:
    """A lock behind the head that hangs straight down."""
    return {"points": [[x, top - length * k / 6, -0.12 - 0.02 * k / 6] for k in range(7)], "width": 0.02}


def with_lock(c: kata.Character, slot: str, **guides: dict[str, Any]) -> kata.Character:
    c = c.apply(hair.hair_guides, f"{slot}/lines", id=f"{slot}_lines", guides=guides)
    return c.apply(hair.hair_cards, slot, id=slot, guides=kata.At(f"{slot}/lines"))


def chains_of(c: kata.Character) -> list[str]:
    table = c["spring_bones"]
    assert isinstance(table, kata.Data)
    return [spring["name"] for spring in table.to_plain()["springs"]]


def test_locks_swing_whether_they_come_alone_or_later(made: Made) -> None:
    c = whole(with_lock(made(*PAIRS[1]), "first", **{"side/left": strip(0.05, 0.12, 0.4)}))
    assert chains_of(c) == ["side.left"]
    c = whole(with_lock(c, "second", lock=strip(-0.05, 0.12, 0.4)))
    assert chains_of(c) == ["side.left", "lock"]
    c = whole(with_lock(with_lock(c, "third", tail=strip(-0.035, 0.12, 0.5)), "fourth", lock=strip(0.035, 0.12, 0.5)))
    assert set(chains_of(c)) == {"side.left", "lock", "tail", "lock.2"}
    shown = in_pose(c, {})
    assert {"first", "second", "hair/all"} <= shown.keys()
    assert {"third", "fourth"}.isdisjoint(shown)


def test_a_braid_on_the_chest_stays_there_as_the_head_goes_down(made: Made) -> None:
    line = [[0.075, 0.04, -0.045], [0.085, 0, -0.03], [0.08, -0.1, 0.03], [0.07, -0.2, 0.07], [0.065, -0.3, 0.1]]
    braid = {"points": line, "width": 0.02}
    c = whole(with_lock(made(*PAIRS[1]), "braid", braid=braid))
    assert chains_of(c) == ["braid"]
    parts = in_pose(c, LOOK_DOWN)
    low = places(parts["braid"])[places(c["braid"])[:, 1].argsort()[:20]]
    assert np.median(low[:, 2]) > 0.03, "the end does not go behind the shoulder"


def test_a_part_that_comes_later_is_missed_and_goes_along_after_another_call(made: Made) -> None:
    c = made(*PAIRS[1])
    wide = np.linspace(-0.1, 0.1, 330)
    hat = [[[x, 0.25, z] for x in wide] for z in wide]  # with more points than the rows of the head count to
    c = c.apply(surface.subd_cage, "hat", id="hat", rows=hat)
    with pytest.warns(kata.StepWarning, match=r"no joint moves hat: .* call whole\(\) again"):
        in_pose(c, {})
    c = whole(c)
    with warnings.catch_warnings():
        warnings.simplefilter("error", kata.StepWarning)
        parts = in_pose(c, {})
    matrix, shift = placed(c)
    there = np.array(hat).reshape(-1, 3) @ matrix.T + shift
    np.testing.assert_allclose(places(parts["hat"]), there, atol=1e-5)


def test_eyes_are_made_on_the_whole_body_and_turn_with_the_head(made: Made) -> None:
    c = made(*PAIRS[1])
    writes = {"face": "body/skin", "skeleton": "skeleton", "expressions": "expression"}
    c = c.apply(face.eye_rig, writes, id="eyes", face=kata.At("body/skin"), skeleton=kata.At("skeleton"))
    on = {"face": kata.Live("body/skin"), "skeleton": kata.Live("skeleton")}
    c = c.apply(face.eye_layers, {"iris": "eye/iris"}, id="iris", roles=["iris"], **on)
    rest, posed, matrix = in_pose(c, {}), in_pose(c, LOOK_LEFT), turned(c, LOOK_LEFT)
    there = places(rest["eye/iris"]) @ matrix[:3, :3].T + matrix[:3, 3]
    np.testing.assert_allclose(places(posed["eye/iris"]), there, atol=1e-5)
    held = c["skeleton"]
    assert isinstance(held, kata.Skeleton)
    assert {"eye.L", "eye.R", "hand.L"} <= set(held.names)


def test_what_cannot_be_made_whole_is_told() -> None:
    library = kata.Library(LIBRARY)
    body = kata.Character(library).use(library.get("body.start"), id="body")
    with pytest.raises(ValueError, match=r"needs a head of Kata in the slot start/cage"):
        whole(body)
    ball = [[[np.sin(a) * r, 1.6 + r, np.cos(a) * r] for a in np.linspace(0, 6, 12)] for r in (0.05, 0.1, 0.12)]
    with pytest.raises(ValueError, match=r"needs a head of Kata in the slot start/cage"):
        whole(body.apply(surface.subd_cage, "start/cage", id="ball", rows=ball))
    rigged = body.use(library.get("rig.body"), id="moves").use(library.get("head.start_nelly"), id="head")
    with pytest.raises(ValueError, match=r"there is a skeleton already"):
        whole(rigged)


def test_long_hair_swings_and_stays_out_of_the_body(made: Made) -> None:
    c = made(*PAIRS[0])
    assert "hair/outer" not in in_pose(c, {}), "the layers are one part now"
    still, swung = (in_pose(c, LOOK_UP, springs=how) for how in ("off", "rest"))
    deep = [
        -np.nanmin(skin.closest_points(parts["body/skin"], places(parts["hair/all"]))["signed_distance"])
        for parts in (still, swung)
    ]
    assert deep[0] > 0.05, "a stiff ponytail goes through the back"
    assert deep[1] < 0.015
    rest = in_pose(c, {})
    np.testing.assert_allclose(places(rest["hair/all"]), places(c["hair/all"]), atol=1e-4)
    bones = c["skeleton"]
    assert isinstance(bones, kata.Skeleton)
    ahead = np.array(bones.joint["translation"])
    ahead[bones.joint["parent"] < 0] += [0, 0, 1.3]
    there = kata.Skeleton(bones.names, dict(bones.joint) | {"translation": ahead})
    walked, _ = simulate.spring_swing(bones, there, spring_bones=c["spring_bones"], over_s=1, at_s=0.5)
    before, after = (rig.world_matrices(held)[:, :3, 3] for held in (bones, walked))
    far = np.linalg.norm((after - after[0]) - (before - before[0]), axis=1)
    assert far.max() < 0.01, "a walk alone does not blow the hair back"
    chains = c["hair/all/chains"]
    assert isinstance(chains, kata.Data)
    tail = next(row for name, row in chains.value.items() if "tailBase/A" in row["strands"])
    held = in_pose(c, {tail["joints"][0]: {"x": 30}})
    assert np.abs(places(held["hair/all"]) - places(rest["hair/all"])).max() > 0.2, "a chain stays as it is turned"
    soft = c.revise("hair/all/swing", stiffness=[1, 0.5])
    springs = soft["spring_bones"]
    assert isinstance(springs, kata.Data)
    assert springs.value["springs"][0]["joints"][0]["stiffness"] == 1
    blob, _ = kata.export_vrm(c, meta={"name": "Whole", "authors": ["tests"]})
    table = c["spring_bones"]
    assert isinstance(table, kata.Data)
    made_there = json.loads(blob[20 : 20 + int.from_bytes(blob[12:16], "little")])["extensions"]["VRMC_springBone"]
    for key in ("springs", "colliders"):
        assert len(made_there[key]) == len(table.value[key])


@pytest.mark.parametrize("kind", ["vrm", "glb"])
def test_a_whole_character_moves_its_head_after_an_export(made: Made, tmp_path: Path, kind: str) -> None:
    c = made(*PAIRS[1])
    about = {"name": "Whole", "authors": ["tests"]}
    blob, report = kata.export_vrm(c, meta=about) if kind == "vrm" else kata.export_glb(c)
    parts = {"body/skin", "start/teeth_lower", "start/teeth_upper", "start/tongue", "skeleton"}
    assert set(report["exported"].values()) == parts
    rest = c["skeleton"]
    assert isinstance(rest, kata.Skeleton)
    file = tmp_path / f"whole.{kind}"
    file.write_bytes(blob)
    back = kata.posed(kata.io.external.read(file)[0], turns=LOOK_LEFT, rest=rest)
    read = back["part/body.skin"]
    assert isinstance(read, kata.Geometry)
    mine = places(in_pose(c, LOOK_LEFT)["body/skin"])
    above = mine[mine[:, 1] > turned(c, {})[1, 3] + 1.42]
    assert skin.closest_points(read, above)["distance"].max() < 1e-4
