"""Every review says what its cameras leave out, and takes hiding and light from a recipe."""

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.synthetic import eye_design, head_design
from tests.legacy.test_camera import boxes

pytestmark = pytest.mark.gpu

type Review = Callable[..., tuple[object, dict[str, Any]]]

SIZE = (48, 48)
REVIEWS: dict[str, Review] = {
    "review": lambda ch, ref, cam, **how: kata.review(ch, ref, views=[cam], size=SIZE, **how),
    "relief": lambda ch, _, cam, **how: kata.review(ch, views=[cam], size=SIZE, **how),
    "hair": lambda ch, ref, cam, **how: kata.hair_review(ch, "veil", ref, views=[cam], size=SIZE, **how),
}
OTHERS: dict[str, Review] = {
    "panels": lambda ch, ref, cam: kata.review(ch, ref, views=[cam], size=SIZE, panels=["color"]),
    "compare": lambda ch, ref, cam: (None, kata.compare(ch, ref, plan={"views": [cam], "size": SIZE})),
    "preview": lambda ch, ref, cam: kata.preview(kata.render(ref, cam, size=SIZE), ch),
}


DRAWS: dict[str, Callable[..., bytes]] = {
    "hair": lambda ch, shading: kata.hair_review(
        ch, "head.face", views=[[0, 0]], size=SIZE, recipe={"shading": shading}
    )[0],
    "review": lambda ch, shading: kata.review(
        ch, ch, plan={"views": [[0, 0]], "size": SIZE, "shading": shading}, panels=["color", "clay"]
    )[0],
}


@pytest.fixture(scope="module")
def head() -> kata.Character:
    character = kata.eye_layers(
        kata.head_surface(kata.Character(), "head.face", design=head_design()), design=eye_design()
    ).value
    return character.with_part("veil", boxes(veil=([-0.02, 1.4, 0.2], [0.02, 1.6, 0.21])).part("veil"))


@pytest.mark.parametrize("name", [*REVIEWS, *OTHERS])
def test_a_review_whose_camera_sees_nothing_says_so(head: kata.Character, name: str) -> None:
    look = (REVIEWS | OTHERS)[name]
    _, report = look(head, head, kata.frame(head))
    assert report["warnings"] == []
    _, report = look(head, head, kata.camera(position=[0, 1.5, 3], look_at=[0, 1.5, 9]))
    assert "shows nothing" in report["warnings"][0]


@pytest.mark.parametrize("name", ["review", "relief", "hair"])
def test_a_review_hides_parts(head: kata.Character, name: str) -> None:
    hidden = "head.face" if name == "hair" else "veil"
    veil = head.part("veil")
    moved = head.with_part("veil", veil.replace(positions=np.add(veil.positions, [0, 0, 0.002])))
    camera = kata.frame(head)
    how: dict[str, Any] = {"features": {"veil": ["veil"]}} if name == "review" else {}
    shown = REVIEWS[name](moved, head, camera, **how)
    left = REVIEWS[name](moved, head, camera, recipe={"hide": [hidden]}, **how)
    bare = REVIEWS[name](moved.without_part(hidden), head.without_part(hidden), camera, **how)
    assert json.dumps(left[1]) == json.dumps(bare[1])
    assert left[0] == bare[0]
    assert left != shown


def test_a_hair_review_takes_a_light(head: kata.Character) -> None:
    light = {"frame": "camera", "direction": [1, 0, 0], "color": [1, 0, 0], "intensity": 1}
    lit = {"lighting": {"lights": [light], "ambient": {"color": [0, 0, 0], "intensity": 0}, "time": 0, "seed": 0}}
    camera = kata.frame(head)
    assert REVIEWS["hair"](head, head, camera, recipe=lit)[0] != REVIEWS["hair"](head, head, camera)[0]


def test_a_comparison_by_panels_needs_no_plan(head: kata.Character) -> None:
    views: list[Any] = [[0, 0], kata.frame(head, [40, 0]), [90, 0]]
    sheet, report = kata.review(head, head, views=views, size=SIZE, panels=["color", "depth_delta"])
    assert [row["view"] for row in report["views"]] == [0, 1, 2]
    assert report["plan"]["size"] == list(SIZE)
    again = kata.review(head, head, plan=report["plan"], rows=[0, 1, 2], panels=["color", "depth_delta"])
    assert again[0] == sheet
    with pytest.raises(kata.KataError, match=r"plan\.parts"):
        kata.review(head, head, views=views, panels=["color"], recipe={"hide": ["veil"]})


def test_a_plan_says_what_lies_behind_its_camera_or_before_near() -> None:
    reference = boxes(a=([-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]))
    longer = boxes(a=([-0.1, -0.1, -0.1], [0.1, 0.1, 3.1]))
    for near, position, past in ((0.01, 2, 1.1), (2, 4, 1.1)):
        camera = kata.camera(position=[0, 0, position], look_at=[0, 0, 0], near=near)
        plan = {"views": [camera], "size": SIZE, "regions": {"all": {"select": ["a"]}}, "parts": ["*"]}
        (first, *_) = kata.compare(longer, reference, plan=plan)["warnings"]
        assert f"candidate reaches up to {past * 1000:.1f} mm outside" in first
        assert kata.compare(reference, reference, plan=plan)["warnings"] == []


def test_a_picture_has_every_channel_by_name(head: kata.Character) -> None:
    picture = kata.render(head, size=SIZE)
    for name in ("color", "linear", "depth", "position", "normal", "id", "present"):
        asked = kata.render(head, size=SIZE, channels=[name]).channels[name]
        np.testing.assert_array_equal(getattr(picture, name), asked)
    assert picture.color is picture.channels["color"]


@pytest.mark.parametrize("name", DRAWS)
def test_a_picture_takes_an_agents_program_as_render_does(head: kata.Character, name: str) -> None:
    draw = DRAWS[name]
    mine = kata.data("shading")["programs"]["flat"]
    assert draw(head, mine) == draw(head, "flat") != draw(head, "hybrid")
    with pytest.raises(kata.KataError, match="missing field `source`"):
        draw(head, {"manifest": mine["manifest"]})


@pytest.mark.parametrize(
    ("views", "message"),
    [({"views": [[0, -91]]}, "between -90 and 90"), ({"steps": 0}, "at least one yaw step")],
)
def test_review_rings_say_what_is_wrong(head: kata.Character, views: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        kata.review(head, head, plan={"views": views, "size": SIZE})
