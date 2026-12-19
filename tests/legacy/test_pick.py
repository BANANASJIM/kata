import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import fit, window

pytestmark = pytest.mark.gpu


def patch() -> kata.Character:
    tri = kata.Part(
        np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0.2]]), [[0, 1, 2]], morphs={"slide": kata.Morph([[0.2, 0, 0]] * 3)}
    )
    return kata.Character().with_part("front", tri).with_part("back", tri.replace(positions=tri.positions - [0, 0, 1]))


@pytest.mark.parametrize("fov", [None, 40])
def test_pick_uses_the_drawn_triangle_and_window_even_with_only_color(fov: float | None) -> None:
    ch = patch()
    pose = {"name": "slide", "morphs": [{"part": "front", "morph": "slide", "weight": 1}]}
    camera = fit(kata.pose(ch, pose), aspect=192 / 144, fov=fov)
    whole = kata.render(ch, camera, pose=pose, size=(192, 144))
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


def test_region_contains_only_visible_faces() -> None:
    ch = patch()
    image = kata.render(ch, [0, 0], size=(64, 64))
    pick = kata.pick(image, [(0, 0), (32, 32)], rect=(0, 0, 64, 64))
    assert pick["hits"][0] is None
    assert pick["faces"] == {"front": [0]}
    with pytest.raises(kata.KataError, match="outside"):
        kata.pick(image, [(64, 0)])
    with pytest.raises(kata.KataError, match="rect"):
        kata.pick(image, rect=(0, 1, 64, 64))
