from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import PNG_MAGIC

pytestmark = pytest.mark.gpu

SIZE = (64, 48)


def views(character: kata.Character) -> list[kata.Render]:
    return [kata.render(character, side, size=SIZE) for side in ([0, 0], [90, 0], [180, 0])]


def test_each_picture_keeps_its_pixels_and_leads_back_to_its_render(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    pictures = views(character)
    image, layout = kata.sheet(pictures, columns=2)
    assert image.dtype == np.uint8
    assert image.shape == (2 * SIZE[1], 2 * SIZE[0], 3)
    assert (layout["size"], layout["columns"], layout["rows"]) == ([2 * SIZE[0], 2 * SIZE[1]], 2, 2)
    for picture, cell in zip(pictures, layout["cells"], strict=True):
        x, y, w, h = cell["rect"]
        np.testing.assert_array_equal(image[y : y + h, x : x + w], picture.color[..., :3])
        assert cell["camera"] == picture.summary["camera"]
    assert layout["cells"][2]["rect"] == [0, SIZE[1], *SIZE]
    x, y, _, _ = layout["cells"][2]["rect"]
    row, column = np.argwhere(pictures[2].id[..., 0] >= 0)[0]
    np.testing.assert_array_equal(image[y + row, x + column], pictures[2].color[row, column, :3])
    point = kata.pick(pictures[2], [(int(column), int(row))])["hits"][0]["point"]
    assert np.isfinite(point).all()


def test_columns_default_to_a_square_and_the_default_is_named(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    image, layout = kata.sheet(views(character))
    assert image.shape[:2] == (2 * SIZE[1], 2 * SIZE[0])
    assert layout["defaults"] == ["columns: 2 (derived from 3 pictures)"]


def test_pictures_of_different_sizes_share_a_row_as_tall_as_the_tallest(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    small = kata.render(character, size=(32, 32))
    image, layout = kata.sheet([small, views(character)[0]], columns=2)
    assert image.shape == (SIZE[1], 32 + SIZE[0], 3)
    assert [cell["rect"] for cell in layout["cells"]] == [[0, 0, 32, 32], [32, 0, *SIZE]]
    background = np.unique(image[32:, :32].reshape(-1, 3), axis=0)
    assert len(background) == 1


def test_arrays_go_in_as_display_or_linear_values(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    picture = views(character)[0]
    image, layout = kata.sheet([picture.color, picture.color[..., :3], np.full((4, 4, 3), 0.5, np.float32)])
    np.testing.assert_array_equal(image[: SIZE[1], : SIZE[0]], picture.color[..., :3])
    np.testing.assert_array_equal(image[: SIZE[1], SIZE[0] :], picture.color[..., :3])
    assert (image[SIZE[1] : SIZE[1] + 4, :4] == 188).all()  # sRGB code of linear 0.5
    assert layout["cells"][0]["camera"] is None
    again, _ = kata.sheet([image])
    np.testing.assert_array_equal(again, image)


def test_channels_draw_renders_and_labels_are_written_over_their_corner(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    picture = views(character)[0]
    ids, _ = kata.sheet([picture], channel="id")
    parts = np.unique(picture.id[..., 0][picture.id[..., 0] >= 0])
    assert 1 < len(np.unique(ids.reshape(-1, 3), axis=0)) <= len(parts) + 1
    labeled, layout = kata.sheet([picture, picture], labels=["front", ""], out=tmp_path / "s.png")
    assert (tmp_path / "s.png").read_bytes().startswith(PNG_MAGIC)
    assert [cell["label"] for cell in layout["cells"]] == ["front", ""]
    left, right = labeled[:, : SIZE[0]], labeled[:, SIZE[0] :]
    assert not np.array_equal(left[:12], right[:12])
    np.testing.assert_array_equal(right, picture.color[..., :3])


def test_a_render_that_shows_nothing_is_warned_about(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    away = kata.frame(character, at=[0, 100, 0], radius=0.1)
    _, layout = kata.sheet([kata.render(character, away, size=SIZE)])
    assert len(layout["warnings"]) == 1
    assert layout["warnings"][0].startswith("picture 0: ")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"labels": ["one"]}, "one per picture"),
        ({"columns": 0}, "columns must be positive"),
        ({"out": "s.jpg"}, ".png"),
    ],
)
def test_bad_layouts_say_what_to_do(tmp_path: Path, kwargs: dict[str, Any], message: str) -> None:
    blank = np.zeros((4, 4, 3), np.uint8)
    if "out" in kwargs:
        kwargs["out"] = tmp_path / kwargs["out"]
    with pytest.raises(ValueError, match=message):
        kata.sheet([blank, blank], **kwargs)


@pytest.mark.parametrize("kind", ["int64", "int16", "uint16", "bool"])
def test_images_of_other_types_are_refused_with_what_to_give(kind: str) -> None:
    with pytest.raises(ValueError, match=f"is {kind}; give uint8 display values"):
        kata.sheet([np.zeros((4, 4, 3), kind)])
    with pytest.raises(ValueError, match="is int64"):
        kata.sheet([[[[0, 0, 0]] * 4] * 4])
