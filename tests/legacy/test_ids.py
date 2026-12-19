from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import BONES, META, humanoid, unchanged


def test_ids_derive_from_row_and_polygon_numbers_until_given() -> None:
    face, again = humanoid().part("head.face"), humanoid().part("head.face")
    assert face.point_ids.dtype == np.uint64
    assert len(set(face.point_ids.tolist())) == len(face.positions)
    assert len(set(face.face_ids.tolist())) == len(face.indices)
    assert face.point_ids.tolist() == again.point_ids.tolist()
    assert face.face_ids.tolist() == again.face_ids.tolist()
    moved = face.replace(positions=face.positions + 0.01)
    assert moved.point_ids.tolist() == face.point_ids.tolist()


def test_given_ids_round_trip_and_survive_edits_that_keep_counts(tmp_path: Path) -> None:
    character = humanoid()
    face = character.part("head.face")
    ids = face.replace(point_ids=np.array([2**64 - 1, 7, 7, 0], np.uint64), face_ids=np.array([5, 2**63], np.uint64))
    edited = character.with_part("head.face", ids)
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    edited.save(first)
    again, report = kata.load(first)
    assert (report.defaults, report.losses) == ([], [])
    assert unchanged(kata.diff(edited, again))
    assert again.part("head.face").point_ids.tolist() == [2**64 - 1, 7, 7, 0]
    again.save(second)
    assert first.read_bytes() == second.read_bytes()
    assert ids.replace(uvs=None).face_ids.tolist() == [5, 2**63]
    columns: dict[str, Any] = {
        "uvs": None,
        "joints": None,
        "weights": None,
        "morphs": {},
        "attributes": {},
        "regions": {},
    }
    grown = ids.replace(positions=[[0, 0, 0]] * 3, indices=[[0, 1, 2]], **columns)
    assert grown.point_ids.tolist() == kata.Part([[0, 0, 0]] * 3, [[0, 1, 2]]).point_ids.tolist()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"face_ids": [1]}, "face_ids has 1 rows; there are 2 polygons"),
        ({"face_ids": [3, 3]}, "face_ids has 3 twice"),
        ({"point_ids": [1, 2]}, "point_ids has 2 rows"),
    ],
)
def test_inconsistent_ids_say_what_is_valid(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        humanoid().part("head.face").replace(**changes)


def test_export_lists_the_ids_it_drops() -> None:
    character = humanoid()
    face = character.part("head.face").replace(face_ids=[1, 2])
    _, receipt = kata.export(character.with_part("head.face", face), "vrm1", {"bones": BONES}, META)
    [note] = [entry["note"] for entry in receipt["manifest"] if entry["subject"] == "part head.face"]
    assert note.endswith("face_ids (polygon IDs)")
