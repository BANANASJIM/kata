import json
from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata


def scene(folder: Path, *, count: int = 3, view: int = 0) -> Path:
    """A triangle with two targets. Only one vertex moves, in the second target."""
    xyz = np.eye(3, dtype="<f4")
    (folder / "data.bin").write_bytes(xyz.tobytes() + bytes([1, 0, 0, 0]) + xyz[1].tobytes())
    vec = {"componentType": 5126, "type": "VEC3", "count": 3, "min": [0, 0, 0]}
    sparse = {"count": 1, "indices": {"bufferView": 1, "componentType": 5121}, "values": {"bufferView": 2}}
    primitive = {"attributes": {"POSITION": 0, "NORMAL": 0}, "targets": [{"POSITION": 1, "NORMAL": 1}, {"POSITION": 2}]}
    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": "data.bin", "byteLength": 52}],
        "bufferViews": [
            {"buffer": 0, "byteLength": 36},
            {"buffer": 0, "byteLength": 1, "byteOffset": 36},
            {"buffer": 0, "byteLength": 12, "byteOffset": 40},
        ],
        "accessors": [
            {**vec, "max": [1, 1, 1], "bufferView": view},
            {**vec, "max": [0, 0, 0], "count": count},
            {**vec, "max": [0, 1, 0], "sparse": sparse},
        ],
        "meshes": [{"primitives": [primitive], "extras": {"targetNames": ["still", "move"]}}],
        "nodes": [{"name": "lid", "mesh": 0}],
    }
    file = folder / "morphs.gltf"
    file.write_text(json.dumps(doc))
    return file


def test_implicit_zero_and_sparse_morphs_keep_their_slots(tmp_path: Path) -> None:
    character, report = kata.load(scene(tmp_path))
    assert not any("no POSITION" in note for note in report.defaults)
    copy = tmp_path / "copy.glb"
    character.save(copy)
    for model in (character, kata.load(copy)[0]):
        targets = model.part("lid").morphs
        assert list(targets) == ["still", "move"]
        np.testing.assert_array_equal(targets["still"].positions, np.zeros((3, 3)))
        np.testing.assert_array_equal(targets["still"].normals, np.zeros((3, 3)))
        np.testing.assert_array_equal(targets["move"].positions, np.diag([0, 1, 0]))
        assert targets["move"].normals is None


def test_implicit_zero_does_not_hide_invalid_views_or_wrong_counts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"accessors\[0\].bufferView"):
        kata.load(scene(tmp_path, view=99))
    with pytest.raises(ValueError, match="expected 3 VEC3"):
        kata.load(scene(tmp_path, count=4))


def test_zero_target_cannot_have_a_byte_offset(tmp_path: Path) -> None:
    file = scene(tmp_path)
    doc = json.loads(file.read_text())
    doc["accessors"][1]["byteOffset"] = 4
    file.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="bufferView"):
        kata.load(file)
