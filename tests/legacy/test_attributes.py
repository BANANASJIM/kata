from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import BONES, META, humanoid, unchanged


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


def quads() -> kata.Part:
    """Two quads with stable IDs, skin weights and columns on points and polygons."""
    return kata.Part(
        [[x, y, 0.0] for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)],
        [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]],
        polygon_sizes=[4, 4],
        point_ids=np.arange(10, 16),
        joints=[[0, 0, 0, 0]] * 6,
        weights=[[1.0, 0.0, 0.0, 0.0]] * 6,
        regions={"left": [0, 1]},
        attributes={
            "chart": {"values": np.arange(24.0).reshape(6, 4), "level": "point", "carry": "linear"},
            "module": {"values": np.array([[1], [2]], np.int32), "level": "face", "carry": "majority"},
        },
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


def test_reading_and_replacing_attributes_is_lossless() -> None:
    for source in (typed(), quads()):
        path = "head.face"
        ch = humanoid().with_part(path, source)
        part = ch.part(path)
        rows = part.attributes
        direct = part.replace(attributes=rows)
        assert unchanged(kata.diff(ch, ch.with_part(path, direct)))
        described = part.replace(
            attributes={name: spec | {"values": rows[name]} for name, spec in part.attribute_specs.items()}
        )
        assert unchanged(kata.diff(ch, ch.with_part(path, described)))


def test_replacing_scalar_values_keeps_their_schema_and_new_masks_default_to_float() -> None:
    part = typed()
    attrs = part.attributes
    attrs["material_id"] = np.array([8, 9], dtype=np.int32)
    attrs["crease"] = np.array([0.75], dtype=np.float32)
    attrs["mask"] = np.arange(4, dtype=np.int32)
    changed = part.replace(attributes=attrs)
    assert changed.attribute_specs["material_id"] == part.attribute_specs["material_id"]
    np.testing.assert_array_equal(changed.attributes["material_id"], [[8], [9]])
    np.testing.assert_array_equal(changed.attribute_specs["crease"]["edges"], [[1, 2]])
    assert changed.attribute_specs["crease"]["carry"] == "edge_split"
    assert changed.attributes["mask"].dtype == np.float32
    assert changed.attributes["mask"].shape == (4, 1)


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
