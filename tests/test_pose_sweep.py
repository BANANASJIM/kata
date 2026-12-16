"""Scenes whose gaps, covers and crossings are known exactly, checked over combined states."""

import json
import signal
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import PNG_MAGIC

FRONT = kata.camera(position=[0, 0, 1], look_at=[0, 0, 0], height=0.2)
PIXELS = [400, 400]


def sheet(half: float, depth: float = 0.0, *, window: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A square grid of 1 cm cells facing +Z, open in the middle when window is given."""
    line = np.linspace(-half, half, round(half * 200) + 1)
    x, y = np.meshgrid(line, line)
    points = np.stack([x, y, np.full_like(x, depth)], -1).reshape(-1, 3)
    rows = np.arange(len(points)).reshape(x.shape)
    a, b, c, d = rows[:-1, :-1].ravel(), rows[:-1, 1:].ravel(), rows[1:, 1:].ravel(), rows[1:, :-1].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return points, faces[np.abs(points[faces].mean(1)).max(1) > window]


def moving(points: np.ndarray, faces: np.ndarray, name: str, shift: list[float], **more: Any) -> kata.Part:  # noqa: ANN401
    return kata.Part(points, faces, morphs={name: kata.Morph(np.tile(shift, (len(points), 1)))}, **more)


def window() -> kata.Character:
    """A wall with a 4 cm window, closed by a 6 cm cover 1 cm behind that slides 4 cm to the right."""
    cover = moving(*sheet(0.03, -0.01), "slide", [0.04, 0, 0])
    return kata.Character().with_part("wall", kata.Part(*sheet(0.1, window=0.02))).with_part("cover", cover)


def slid(*weights: float) -> list[dict[str, Any]]:
    return [{"name": f"slid {w:g}", "morphs": [{"part": "cover", "morph": "slide", "weight": w}]} for w in weights]


def sweep(character: kata.Character, *axes: list[dict[str, Any]], **more: Any) -> dict[str, Any]:  # noqa: ANN401
    png, report = kata.pose_sweep(character, list(axes), **{"views": [FRONT], "size": PIXELS, **more})
    assert png.startswith(PNG_MAGIC)
    return report


def test_a_gap_is_found_only_in_the_combined_states_that_open_it() -> None:
    # Half a slide leaves a strip 1 cm by 4 cm. A quarter on either axis is still closed, both together are not.
    report = sweep(window(), slid(0, 0.25), [{**pose, "name": f"more {pose['name']}"} for pose in slid(0, 0.25)])
    [hole] = report["hole"]
    assert (hole["poses"], hole["in"], report["states"]) == ([["slid 0.25"], ["more slid 0.25"]], 1, 4)
    assert hole["area_mm2"] == pytest.approx(400, rel=0.05)
    assert (hole["parts"], hole["from"], hole["ends"]) == (["cover", "wall"], "geometry", 1)
    worst = hole["worst"]
    assert worst["at"] == pytest.approx([-0.015, 0, 0], abs=1e-3)
    assert [(layer["part"], layer["behind_mm"]) for layer in worst["layers"]] == [("wall", 0), ("cover", 10)]
    assert not report["pierce"]


def test_the_space_beside_round_shapes_does_not_end_at_their_edge() -> None:
    turn = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    u, v = np.meshgrid(turn, turn)
    ring = (0.05 + 0.02 * np.cos(v)) * np.array([np.cos(u), np.sin(u)])
    points = np.stack([*ring, 0.02 * np.sin(v)], -1).reshape(-1, 3)
    rows = np.arange(48 * 48).reshape(48, 48)
    a, b, c, d = (np.roll(rows, shift, (0, 1)).ravel() for shift in [(0, 0), (0, -1), (-1, -1), (-1, 0)])
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    both = window().with_part("ring", kata.Part(points + np.array([0.2, 0, 0]), faces))
    strip, beside = sweep(both, slid(0.5), views=[[0, 0]])["hole"]
    assert (strip["ends"], beside["parts"], beside["ends"]) == (1, ["ring"], 0)
    assert beside["area_mm2"] > strip["area_mm2"]


def torn() -> kata.Character:
    """The wall with one more cell missing, beside a corner of the window. One face lies on the edge of both gaps."""
    wall = window().part("wall")
    middle = wall.positions[wall.indices].mean(1)[:, :2]
    cell = np.abs(middle - 0.025).max(1) < 0.005
    return kata.Character().with_part("wall", wall.replace(indices=wall.indices[~cell]))


def test_a_small_gap_beside_a_large_one_stays_its_own() -> None:
    poses, views = [{"name": "rest"}, {"name": "same"}], [FRONT, [0, 20], [20, 0]]
    sound = window().without_part("cover")
    [large] = sweep(sound, poses, views=views)["hole"]
    small, also_large = sorted(sweep(torn(), poses, views=views)["hole"], key=lambda hole: hole["area_mm2"])
    assert (small["area_mm2"], large["area_mm2"]) == (pytest.approx(100, rel=0.05), pytest.approx(1600, rel=0.05))
    assert [(hole["in"], len(hole["views"])) for hole in (small, also_large)] == [(2, 3), (2, 3)]
    assert small["ends_px"] == pytest.approx(80, abs=4)

    report = sweep(torn(), poses, views=views, intended=[large["mark"]])
    assert ([hole["mark"] for hole in report["hole"]], report["intended"]) == ([small["mark"]], {"hole": 1})
    assert sweep(sound, poses, views=views, intended=[{**large["mark"], "ends_px": large["ends_px"] - 10}])["hole"]


def test_marks_hold_through_an_edit_elsewhere_with_the_views_of_their_report() -> None:
    def beside(reach: float) -> kata.Character:
        points, faces = sheet(0.02)
        return torn().with_part("far", kata.Part(points + np.array([reach, 0.0031, 0]), faces))

    first = sweep(beside(0.2), [{"name": "rest"}], views=[[0, 0]], size=[90, 90])
    marks = {"intended": [hole["mark"] for hole in first["hole"]], "size": [90, 90]}
    again = sweep(beside(0.2137), [{"name": "rest"}], views=list(first["views"].values()), **marks)
    assert (again["hole"], again["intended"]) == ([], {"hole": 2})


def test_a_small_gap_is_not_taken_for_a_large_one_of_another_state() -> None:
    """Each state opens one of the two gaps, and a lid lies over the other."""
    character = torn()
    for name, half, middle in (("window", 0.02, 0), ("tear", 0.005, 0.025)):
        points, faces = sheet(half, -0.01)
        points = points + np.array([middle, middle, 0])
        # Gone means shrunk to a point behind the wall.
        lid = kata.Part(points, faces, morphs={"go": kata.Morph(np.array([0.06, 0, -0.01]) - points)})
        character = character.with_part(f"lid.{name}", lid)
    poses = [{"name": n, "morphs": [{"part": f"lid.{n}", "morph": "go", "weight": 1}]} for n in ("window", "tear")]
    holes = sweep(character, poses)["hole"]
    assert sorted((hole["poses"], round(hole["area_mm2"], -2)) for hole in holes) == [
        ([["tear"]], 100),
        ([["window"]], 1600),
    ]


def test_a_gap_that_a_state_widens_shows_both_ways() -> None:
    """A slit of 8 cm whose lids leave only its middle open. The narrow gap lies on the edge of the wide one."""
    points, faces = sheet(0.1)
    x, y = np.abs(points[faces].mean(1)[:, :2] - [0.005, 0.005]).T
    character = kata.Character().with_part("wall", kata.Part(points, faces[~((x < 0.005) & (y < 0.045))]))
    for name, side in (("above", 1), ("below", -1)):
        corners, quads = sheet(0.02, -0.001)
        corners = corners + np.array([0.005, 0.005 + side * 0.025, 0])
        lid = kata.Part(corners, quads, morphs={"go": kata.Morph(np.array([0.06, 0, -0.01]) - corners)})
        character = character.with_part(f"lid.{name}", lid)
    binds = [{"part": f"lid.{name}", "morph": "go", "weight": 1} for name in ("above", "below")]
    holes = sweep(character, [{"name": "shut"}, {"name": "open", "morphs": binds}])["hole"]
    assert sorted((hole["area_mm2"], hole["poses"]) for hole in holes) == [
        (pytest.approx(100, rel=0.05), [["shut"]]),
        (pytest.approx(900, rel=0.05), [["open"]]),
    ]


def test_two_gaps_in_one_picture_are_two() -> None:
    """Slits 8 cm long and 1 cm wide, 1 cm apart."""
    points, faces = sheet(0.1)
    x, y = np.abs(points[faces].mean(1)[:, :2] - [0.005, 0]).T
    slits = kata.Part(points, faces[~((np.abs(x - 0.01) < 0.005) & (y < 0.04))])
    holes = sweep(kata.Character().with_part("wall", slits), [{"name": "rest"}], views=[FRONT, [10, 0]])["hole"]
    assert [(hole["area_mm2"], len(hole["views"])) for hole in holes] == [(pytest.approx(800, rel=0.05), 2)] * 2


@pytest.mark.parametrize(("mode", "source", "cut"), [("MASK", "texture", [True]), ("OPAQUE", None, [])])
def test_transparency_is_told_from_missing_geometry(mode: str, source: str | None, cut: list[bool]) -> None:
    character = window()
    clear = {"alphaMode": mode, "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 0]}}
    character = character.with_material("clear", clear)
    character = character.with_part("cover", character.part("cover").replace(material="clear"))
    holes = sweep(character, slid(0))["hole"]
    assert [hole["from"] for hole in holes] == ([source] if source else [])
    assert [layer["cut"] for hole in holes for layer in hole["worst"]["layers"] if "cut" in layer] == cut


def test_parts_that_show_or_hide_against_expectation() -> None:
    character = window().with_part("core", kata.Part(*sheet(0.03, -0.03), regions={"left": [0, 18]}))
    ask: dict[str, Any] = {"expect": [{"part": "core", "show": "covered", "when": ["slid 0.5"]}]}
    report = sweep(character, slid(0, 0.5, 1), **ask)
    [exposed] = report["exposed"]
    assert (exposed["parts"], exposed["poses"]) == (["core"], [["slid 0.5"]])
    assert exposed["area_mm2"] == pytest.approx(400, rel=0.05)
    assert not report["hole"]

    ask = {"expect": [{"part": "core", "show": "seen"}], "top": 0}
    hidden = {item["parts"][1]: item for item in sweep(character, slid(0, 1), **ask)["hidden"]}
    assert hidden["wall"]["share"] == pytest.approx(5 / 9, abs=0.02)
    assert (hidden["cover"]["share"], hidden["cover"]["worst"]["state"]) == (pytest.approx(4 / 9, abs=0.02), ["slid 0"])

    ask = {"expect": [{"part": "left", "show": "covered"}]}
    assert not sweep(character, slid(1), **ask)["exposed"]
    with pytest.raises(kata.KataError, match="names no part or region"):
        sweep(character, slid(1), expect=[{"part": "lid", "show": "covered"}])
    with pytest.raises(kata.KataError, match="names the pose shut"):
        sweep(character, slid(1), expect=[{"part": "core", "show": "covered", "when": ["shut"]}])


def box(half: float) -> tuple[np.ndarray, np.ndarray]:
    corners = np.array([[x, y, z] for z in (-half, half) for y in (-half, half) for x in (-half, half)])
    quads = [[4, 5, 7, 6], [1, 0, 2, 3], [5, 1, 3, 7], [0, 4, 6, 2], [6, 7, 3, 2], [0, 1, 5, 4]]
    return corners, np.array([tri for a, b, c, d in quads for tri in ([a, b, c], [a, c, d])])


def poked() -> tuple[kata.Character, list[dict[str, Any]]]:
    """A 2 cm box under a cloth, 5 mm clear of it, then 3 mm through it, and a peg that always stands in the cloth."""
    points, faces = box(0.01)
    rising = moving(points + np.array([0.003, 0.004, -0.015]), faces, "rise", [0, 0, 0.008])
    character = kata.Character().with_part("cloth", kata.Part(*sheet(0.1))).with_part("box", rising)
    character = character.with_part("peg", kata.Part(points + np.array([0.063, 0.004, 0.004]), faces))
    return character, [
        {"name": n, "morphs": [{"part": "box", "morph": "rise", "weight": w}]} for n, w in (("low", 0), ("high", 1))
    ]


def test_a_crossing_has_its_depth_and_intended_ones_stay_silent() -> None:
    character, poses = poked()
    report = sweep(character, poses)
    found = {tuple(item["parts"]): item for item in report["pierce"]}
    assert found.keys() == {("box", "cloth"), ("cloth", "peg")}
    box_item, peg = found["box", "cloth"], found["cloth", "peg"]
    assert (box_item["poses"], peg["poses"], peg["in"]) == ([["high"]], ["all"], 2)
    assert (box_item["depth_mm"], peg["depth_mm"]) == (pytest.approx(3, abs=0.01), pytest.approx(6, abs=0.01))
    assert box_item["worst"]["at"][2] == pytest.approx(0.003, abs=1e-5)

    def left(character: kata.Character, **more: Any) -> tuple[list[list[str]], dict[str, int]]:  # noqa: ANN401
        report = sweep(character, poses, **more)
        return [item["parts"] for item in report["pierce"]], report["intended"]

    only_box = ([["box", "cloth"]], {"pierce": 1})
    assert left(character, intended=[{"parts": ["cloth", "peg"]}]) == only_box
    assert left(character, intended=[peg["mark"]]) == only_box
    assert left(character.with_relations({"allowed_contacts": [{"a": "peg", "b": "cloth"}]})) == only_box
    assert left(character, intended=[{"kind": "hole", "parts": ["cloth", "peg"]}])[1] == {}
    assert left(character, parts=["box"]) == ([["box", "cloth"]], {})


def test_a_mark_holds_only_as_far_as_the_finding_went() -> None:
    character, _ = poked()
    poses = [
        {"name": f"up {w:g}", "morphs": [{"part": "box", "morph": "rise", "weight": w}]} for w in (0.75, 0.875, 1.25)
    ]
    [shallow] = sweep(character, poses[:2], parts=["box"])["pierce"]
    assert shallow["mark"]["up_to"] == pytest.approx(2, abs=0.01)
    again = sweep(character, poses[:2], parts=["box"], intended=[shallow["mark"]])
    assert (again["pierce"], again["intended"]) == ([], {"pierce": 1})
    [deep] = sweep(character, poses, parts=["box"], intended=[shallow["mark"]])["pierce"]
    assert (deep["depth_mm"], deep["in"]) == (pytest.approx(5, abs=0.01), 3)

    seen = {"expect": [{"part": "box", "show": "seen"}]}
    [hidden] = sweep(character, [{"name": "low"}], **seen)["hidden"]
    assert (hidden["share"], hidden["parts"]) == (1, ["box", "cloth"])
    assert not sweep(character, [{"name": "low"}], **seen, intended=[hidden["mark"]])["hidden"]
    with pytest.raises(kata.KataError, match="needs parts, or the mark"):
        sweep(character, poses, intended=[{"kind": "pierce"}])


@pytest.mark.parametrize("cells", [1, 20])
def test_two_crossings_of_one_pair_are_two(cells: int) -> None:
    line = np.linspace(-0.1, 0.1, cells + 1)
    points = np.array([[x, y, 0] for y in line for x in line])
    rows = np.arange(len(points)).reshape(cells + 1, -1)
    a, b, c, d = rows[:-1, :-1].ravel(), rows[:-1, 1:].ravel(), rows[1:, 1:].ravel(), rows[1:, :-1].ravel()
    cloth = kata.Part(points, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]))
    corners, faces = box(0.01)
    posts = [corners + np.array([0.063, -0.044, 0.004]), corners + np.array([0.023, -0.064, 0.007])]
    both = kata.Part(np.concatenate(posts), np.concatenate([faces, faces + len(corners)]))
    character = kata.Character().with_part("cloth", cloth).with_part("posts", both)
    deep, shallow = sweep(character, [{"name": "rest"}])["pierce"]
    assert [item["worst"]["at"][0] for item in (deep, shallow)] == [pytest.approx(x, abs=0.011) for x in (0.063, 0.023)]
    [left] = sweep(character, [{"name": "rest"}], intended=[deep["mark"]])["pierce"]
    assert left["mark"] == shallow["mark"]


def test_crossings_keep_to_the_sphere_and_touch_and_unseen_ones_come_last() -> None:
    character, poses = poked()
    near = sweep(character, poses, at=[0.063, 0.004, 0], radius=0.03)
    assert [item["parts"] for item in near["pierce"]] == [["cloth", "peg"]]
    assert [item["parts"] for item in sweep(character, poses, touch=0.004)["pierce"]] == [["cloth", "peg"]]
    # A screen hides the deeper crossing, so the shallow one that shows leads.
    points, faces = sheet(0.02, 0.05)
    screen = kata.Part(points + np.array([0.063, 0.004, 0]), faces)
    order = [item["parts"] for item in sweep(character.with_part("screen", screen), poses)["pierce"]]
    assert order == [["box", "cloth"], ["cloth", "peg"]]


def test_what_cannot_be_swept_is_refused_and_small_pictures_are_not() -> None:
    character, poses = poked()
    refused: list[tuple[dict[str, Any], str]] = [
        ({"parts": []}, "at least one pattern"),
        ({"views": []}, "at least one view"),
        ({"at": [0, 0, 0], "radius": 0}, "radius above 0"),
        ({"at": [0, 0, 0], "radius": -1}, "radius above 0"),
    ]
    for more, message in refused:
        with pytest.raises(kata.KataError, match=message):
            sweep(character, poses, **more)
    for size in ([1, 1], [50, 30]):
        assert sweep(character, poses, size=size)["pierce"]
    many = [[{"name": str(i)} for i in range(1000)]] * 9
    with pytest.raises(kata.KataError, match="split the states"):
        kata.pose_sweep(character, many)
    with pytest.raises(kata.KataError, match="pose bent names joints"):
        sweep(character, poses, [{"name": "bent", "joints": {"knee": {"axis": [1, 0, 0], "degrees": 9}}}])
    with pytest.raises(kata.KataError, match="on several axes"):
        sweep(character, poses, poses, expect=[{"part": "box", "show": "covered", "when": ["low"]}])


def test_the_report_names_the_sides_nobody_looked_at() -> None:
    poses = slid(0)
    report = kata.pose_sweep(window(), [poses])[1]
    assert report["not_seen_from"] == ["back", "above", "below"]
    assert ["outline" in report["unchecked"][0], "edge on edge" in report["unchecked"][-1]] == [True, True]
    around = [[yaw, 0] for yaw in (0, 90, 180, 270)] + [[0, 90], [0, -90]]
    assert sweep(window(), poses, views=around)["not_seen_from"] == []


@pytest.mark.parametrize("more", [{}, {"at": [0, 0, 0], "radius": 0.1}])
def test_an_interrupt_stops_a_long_sweep(more: dict[str, Any]) -> None:
    poses = [{"name": str(i)} for i in range(2000)]
    timer = threading.Timer(0.5, signal.raise_signal, [signal.SIGINT])
    timer.start()
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        kata.pose_sweep(window(), [poses], size=PIXELS, **more)
    # Left alone it draws 10,000 pictures. Python also raises once such a call returns.
    assert time.monotonic() - start < 20


def test_the_back_of_a_face_shows_and_culled_ones_come_first() -> None:
    character = window()
    for name in ("wall", "cover"):
        part = character.part(name)
        character = character.with_material(name, {"doubleSided": name == "wall"}).with_part(
            name, part.replace(indices=part.indices[:, ::-1], material=name)
        )
    inside = sweep(character, slid(0))["inside"]
    assert [(item["parts"], item["double_sided"]) for item in inside] == [(["cover"], False), (["wall"], True)]


def test_a_spot_tells_its_layers_in_every_state() -> None:
    character, poses = window(), slid(0, 0.5, 1)
    report = sweep(character, poses, views=[[0, 0]])
    worst = report["hole"][0]["worst"]
    view = report["views"][worst["view"]]
    spot = [round(value) for value in kata.render(character, view, size=PIXELS).project([[-0.015, 0.001, 0]])[0][:2]]
    asked = kata.pose_sweep_at(character, [poses], view, [*spot, 1, 1], size=PIXELS)
    stacks = {tuple(stack["states"]): stack["layers"] for stack in asked["stacks"]}
    assert stacks.keys() == {("slid 0",), ("slid 0.5", "slid 1")}
    assert [(layer["part"], layer["side"]) for layer in stacks["slid 0",]] == [("cover", "front")]
    assert stacks["slid 0.5", "slid 1"] == []
    area = kata.pose_sweep_at(character, [poses[:1]], view, [0, 0, *PIXELS], size=PIXELS)["stacks"]
    assert [layer["part"] for layer in area[0]["layers"]] == ["wall"]
    assert sum(stack["share"][0] for stack in area) == pytest.approx(1, abs=0.01)


def test_a_close_view_keeps_what_stands_in_front_of_it() -> None:
    character = window().with_part("screen", kata.Part(*sheet(0.1, 0.5)))
    close_up = kata.frame(character, at=[-0.015, 0, 0], radius=0.02)
    assert close_up.height is not None
    for view in (close_up, close_up.replace(height=close_up.height / 2)):
        close = sweep(character, slid(0.5), views=[view])
        assert (close["hole"], close["inside"]) == ([], [])
    assert sweep(window(), slid(0.5), views=[kata.frame(window(), at=[-0.015, 0, 0], radius=0.03)])["hole"]


def test_cameras_stay_and_angles_frame_every_state() -> None:
    character, poses = window(), slid(0, 0.5)
    posed = [kata.pose(character, pose) for pose in poses]
    [hole] = sweep(character, poses)["hole"]
    mirrored = FRONT.replace(projection=FRONT.projection * [[-1], [1], [1], [1]])
    for camera in (FRONT.replace(offset=[0.2, 0]), mirrored, FRONT.to_dict(), kata.render(character, FRONT)):
        for near in ({}, {"at": [0.05, 0, 0], "radius": 0.01}):
            report = sweep(character, poses, views=[camera], **near)
            [same] = report["hole"]
            assert (same["ends"], same["area_mm2"]) == (1, pytest.approx(hole["area_mm2"], rel=0.02))
            assert same["worst"]["at"] == pytest.approx(hole["worst"]["at"], abs=1e-3)
            assert report["not_seen_from"] == ["back", "left", "right", "above", "below"]
            assert sweep(character, poses, views=list(report["views"].values()), **near)["hole"] == [same]

    report = sweep(character, poses, views=[[30, 20], FRONT], size=[300, 200])
    framed = kata.frame(posed, [30, 20], aspect=1.5)
    np.testing.assert_allclose(report["views"]["view 0"]["view"], framed.view, atol=1e-9)
    np.testing.assert_allclose(report["views"]["view 0"]["projection"], framed.projection, atol=1e-9)


def test_states_need_distinct_poses_on_every_axis() -> None:
    for axes, message in (([[]], "at least one pose"), ([slid(1, 1)], "appears twice")):
        with pytest.raises(kata.KataError, match=message):
            kata.pose_sweep(window(), axes)


def test_the_cli_sweeps_a_file(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    window().save(tmp_path / "in.glb")
    states, view = f"--states={json.dumps([slid(0.5)])}", json.dumps(FRONT.to_dict())
    report = cli_json("check", "sweep", "in.glb", "out.png", states, f"--views=[{view}]", cwd=tmp_path)
    assert report["hole"][0]["parts"] == ["cover", "wall"]
    assert (tmp_path / "out.png").read_bytes().startswith(PNG_MAGIC)
    spot = cli_json("check", "spot", "in.glb", states, f"--camera={view}", "--rect=[0,0,1,1]", cwd=tmp_path)
    assert [layer["part"] for layer in spot["stacks"][0]["layers"]] == ["wall"]
