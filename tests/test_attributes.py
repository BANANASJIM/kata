from pathlib import Path

import numpy as np
import pytest

import kata
from tests.helpers import BONES, META, humanoid, unchanged


def typed() -> kata.Part:
    return (
        humanoid()
        .part("head.face")
        .replace(
            attributes={
                "_face_source": [[1.0]] * 4,
                "material_id": {"values": np.array([[3], [-7]], np.int32), "level": "face"},
                "crease": {"values": [[0.5]], "level": "edge", "carry": "edge_split", "edges": [[1, 2]]},
                "style": {"values": [[0.25, 4.0]], "level": "part", "carry": "recompute"},
                "uv_corner": {"values": [[0.1, 0.2]] * 4, "level": "corner", "carry": "linear_in_island"},
            }
        )
    )


def test_attributes_keep_level_carry_and_type_through_a_native_save(tmp_path: Path) -> None:
    part = typed()
    specs = part.attribute_specs
    assert specs["material_id"] | {"edges": None} == {
        "level": "face",
        "carry": "majority",
        "type": "i32",
        "width": 1,
        "edges": None,
    }
    assert specs["_face_source"]["level"] == "point"
    assert specs["_face_source"]["carry"] == "linear"
    assert part.attributes["material_id"].dtype == np.int32
    assert specs["crease"]["edges"].tolist() == [[1, 2]]
    character = humanoid().with_part("head.face", part)
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    character.save(first)
    again, report = kata.load(first)
    assert (report.defaults, report.losses) == ([], [])
    assert unchanged(kata.diff(character, again))
    again.save(second)
    assert first.read_bytes() == second.read_bytes()
    changed = part.replace(attributes={"crease": {"values": [[0.5]], "level": "edge", "edges": [[1, 2]]}})
    assert "head.face/attributes.crease" in kata.diff(character, humanoid().with_part("head.face", changed)).changed


def test_export_writes_vertex_floats_and_lists_the_rest() -> None:
    character = humanoid().with_part("head.face", typed())
    _, receipt = kata.export(character, "vrm1", {"bones": BONES}, META)
    [note] = [entry["note"] for entry in receipt["manifest"] if entry["subject"] == "part head.face"]
    assert note.startswith("attributes: _face_source, crease, material_id, style, uv_corner; regions: scalp")


@pytest.mark.parametrize(
    ("attribute", "message"),
    [
        ({"values": [[1]] * 3, "level": "face"}, "Face-level with 3 rows; there are 2 polygons"),
        ({"values": np.array([[1]] * 4, np.int32), "carry": "linear"}, "holds i32 with carry Linear"),
        ({"values": [[1.0]], "level": "edge"}, "edge attributes give edges"),
        ({"values": [[1.0]] * 4, "carry": "sideways"}, "carry"),
    ],
)
def test_inconsistent_attributes_say_what_is_valid(attribute: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        humanoid().part("head.face").replace(attributes={"a": attribute})
