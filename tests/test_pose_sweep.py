"""Scenes whose gaps, covers and crossings are known exactly, checked over combined states."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import PNG_MAGIC

FRONT = {"direction": [0, 0], "margin": 0}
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
    strip, beside = sweep(both, slid(0.5))["hole"]
    assert (strip["ends"], beside["parts"], beside["ends"]) == (1, ["ring"], 0)
    assert beside["area_mm2"] > strip["area_mm2"]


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
    report = sweep(character, poses, views=["front"])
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
    for view in ("front", [0, 0], {"base": "front", "zoom": 2}):
        close = sweep(character, slid(0.5), views=[view], at=[-0.015, 0, 0], radius=0.02)
        assert (close["hole"], close["inside"]) == ([], [])
    assert sweep(window(), slid(0.5), at=[-0.015, 0, 0], radius=0.03)["hole"]


def test_states_need_distinct_poses_on_every_axis() -> None:
    for axes, message in (([[]], "at least one pose"), ([slid(1, 1)], "appears twice")):
        with pytest.raises(kata.KataError, match=message):
            kata.pose_sweep(window(), axes)


def test_the_cli_sweeps_a_file(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    window().save(tmp_path / "in.glb")
    states, view = f"--states={json.dumps([slid(0.5)])}", json.dumps(FRONT)
    report = cli_json("check", "sweep", "in.glb", "out.png", states, f"--views=[{view}]", cwd=tmp_path)
    assert report["hole"][0]["parts"] == ["cover", "wall"]
    assert (tmp_path / "out.png").read_bytes().startswith(PNG_MAGIC)
    spot = cli_json("check", "spot", "in.glb", states, f"--view={view}", "--rect=[0,0,1,1]", cwd=tmp_path)
    assert [layer["part"] for layer in spot["stacks"][0]["layers"]] == ["wall"]
