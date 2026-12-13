from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import BONES, META, humanoid, unchanged


def fan(loops: list[list[int]]) -> list[list[int]]:
    return [[loop[0], loop[k], loop[k + 1]] for loop in loops for k in range(1, len(loop) - 1)]


def cage() -> kata.Part:
    columns, rows = 4, 3
    grid = [[x / 3, y / 2, 0.0] for y in range(rows) for x in range(columns)]
    positions = np.array(grid + [grid[y * columns + 2] for y in range(rows)], dtype=np.float32)

    def at(x: int, y: int) -> int:
        return y * columns + x

    def copy(y: int) -> int:
        return columns * rows + y

    loops = [[at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)] for y in range(rows - 1) for x in range(2)]
    loops.append([copy(0), at(3, 0), at(3, 1), at(3, 2), copy(2), copy(1)])
    uvs = [[x / 3, y / 2] for x, y, _ in grid] + [[0.8, y / 2] for y in range(rows)]
    return kata.Part(
        positions,
        fan(loops),
        polygon_sizes=[len(loop) for loop in loops],
        point_ids=list(range(columns * rows)) + [at(2, y) for y in range(rows)],
        uvs=uvs,
        morphs={"lift": kata.Morph(np.c_[np.zeros((len(positions), 2)), positions[:, :1]])},
        regions={"strip": [8, 9, 10, 11]},
        landmarks={"corner": (0, (1.0, 0.0, 0.0))},
    )


def test_a_quad_cage_round_trips_bit_identically(tmp_path: Path) -> None:
    part = cage()
    assert part.polygon_sizes is not None
    assert part.polygon_sizes.tolist() == [4, 4, 4, 4, 6]
    assert np.split(part.polygon_corners, np.cumsum(part.polygon_sizes)[:-1])[4].tolist() == [12, 3, 7, 11, 14, 13]
    character = kata.Character().with_part("head.face", part)
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    character.save(first)
    again, report = kata.load(first)
    assert (report.defaults, report.losses) == ([], [])
    assert unchanged(kata.diff(character, again))
    assert again.part("head.face").point_ids.tolist() == part.point_ids.tolist()  # type: ignore[union-attr]
    again.save(second)
    assert first.read_bytes() == second.read_bytes()


def test_triangle_parts_are_their_own_polygons() -> None:
    face = humanoid().part("head.face")
    assert (face.polygon_sizes, face.point_ids) == (None, None)
    assert face.polygon_corners.tolist() == face.indices.ravel().tolist()


def test_export_triangulates_and_lists_the_loss() -> None:
    character = humanoid()
    face = character.part("head.face").replace(indices=fan([[0, 1, 3, 2]]), polygon_sizes=[4], point_ids=[0, 1, 2, 3])
    _, receipt = kata.export(character.with_part("head.face", face), "vrm1", {"bones": BONES}, META)
    notes = [entry["note"] for entry in receipt["manifest"] if entry["subject"] == "part head.face"]
    (note,) = notes
    assert note.split("; ")[2:] == [
        "polygon_sizes: 1 polygons (1 with over 3 corners) written as their 2 triangles",
        "point_ids (which vertices are seam copies of one point)",
    ]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"indices": [[0, 1, 2], [2, 1, 3]], "polygon_sizes": [4]}, r"polygon 0 fans from corner 0: .* \[0, 2\]"),
        ({"polygon_sizes": [3, 3, 3]}, "covers 3 triangles"),
        ({"point_ids": [0, 1]}, "point_ids has 2 rows"),
    ],
)
def test_inconsistent_polygons_say_what_is_valid(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        humanoid().part("head.face").replace(**changes)
