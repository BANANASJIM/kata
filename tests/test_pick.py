from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import window


def patch() -> kata.Character:
    tri = kata.Part(
        np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0.2]]), [[0, 1, 2]], morphs={"slide": kata.Morph([[0.2, 0, 0]] * 3)}
    )
    return kata.Character().with_part("front", tri).with_part("back", tri.replace(positions=tri.positions - [0, 0, 1]))


@pytest.mark.parametrize("projection", ["orthographic", {"perspective": {"fov": 40}}])
def test_pick_uses_the_drawn_triangle_and_window_even_with_only_color(projection: str | dict[str, Any]) -> None:
    ch = patch()
    pose = {"name": "slide", "morphs": [{"part": "front", "morph": "slide", "weight": 1}]}
    recipe = {"base": "front", "projection": projection}
    whole = kata.render(ch, recipe, pose=pose, size=(192, 144))
    image = kata.render(ch, window(whole, 55, 32, 96, 90), pose=pose, size=(96, 90), channels=["color"])
    assert set(image.channels) == {"color"}
    xy = (42, 38)
    picked = kata.pick(image, [xy], rect=(40, 36, 4, 4))
    [hit] = picked["hits"]
    assert hit["path"] == "front"
    assert picked["faces"] == {"front": [0]}
    front = ch.part("front")
    assert hit["face_id"] == front.face_ids[0]
    assert hit["point_ids"] == front.point_ids[front.indices[0]].tolist()
    anchor = hit["anchor"]
    posed = kata.pose(ch, pose).part("front")
    point = anchor["barycentric"] @ posed.positions[posed.indices[anchor["face"]]]
    np.testing.assert_allclose(point, hit["point"], atol=1e-5)
    np.testing.assert_allclose(image.project([point])[0, :2], np.add(xy, 0.5), atol=1e-3)


def test_region_contains_only_visible_faces_and_cli_matches(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    ch = patch()
    image = kata.render(ch, "front", size=(64, 64))
    pick = kata.pick(image, [(0, 0), (32, 32)], rect=(0, 0, 64, 64))
    assert pick["hits"][0] is None
    assert pick["faces"] == {"front": [0]}
    with pytest.raises(kata.KataError, match="outside"):
        kata.pick(image, [(64, 0)])
    with pytest.raises(kata.KataError, match="rect"):
        kata.pick(image, rect=(0, 1, 64, 64))
    ch.save(tmp_path / "patch.glb")
    result = cli_json(
        "view",
        "render",
        "patch.glb",
        "view.png",
        "--recipe=front",
        "--size=[64,64]",
        "--pixels=[[0,0],[32,32]]",
        "--rect=[0,0,64,64]",
        cwd=tmp_path,
    )
    assert result["pick"] == pick
