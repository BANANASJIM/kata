"""VRM first-person visibility follows the exported nodes of each selected mesh slot."""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import TYPE_CHECKING, Any, cast

import pytest

import kata
from kata import Data, Geometry
from kata.algorithms import shading
from tests.io.test_export import META, TOOLS, _gltf_json, _humanoid_values, _validate_vrm

if TYPE_CHECKING:
    from pathlib import Path

    from kata.io.export import FirstPersonType


def _annotated() -> bytes:
    values = _humanoid_values(material_data={"open_pbr": {"base_color": [0.8, 0.8, 0.8]}})
    item = values["part/head/face"]
    assert isinstance(item, Geometry)
    values["part/head/face"] = shading.outline_normals(
        item.replace(face={"material": [0, 1]}, whole={"materials": ["material/skin", "material/trim"]}),
        z_offsets=[-0.001, 0.0, 0.001, 0.002],
    )
    values["material/trim"] = Data({})
    modes: dict[str, FirstPersonType] = {
        "part/head/face": "thirdPersonOnly",
        "part/head/face/trim": "both",
        "part/extra": "firstPersonOnly",
        "plain": "auto",
    }
    for slot in ("part/head/face/trim", "part/extra", "plain"):
        values[slot] = item.replace(point={"morph/blink": None})
    data, report = kata.export(values, "vrm1", meta=META, first_person=modes)
    assert not any("firstPerson" in line for line in report["defaults"])
    return data


def test_first_person_exact_slots_split_nodes_and_name_collision() -> None:
    data = _annotated()
    root = _gltf_json(data)
    annotations = root["extensions"]["VRMC_vrm"]["firstPerson"]["meshAnnotations"]
    expected = {
        "head.face.skin": "thirdPersonOnly",
        "head.face.trim_2": "thirdPersonOnly",
        "head.face.trim": "both",
        "extra": "firstPersonOnly",
        "plain": "auto",
    }
    nodes = {i: node["name"] for i, node in enumerate(root["nodes"]) if "mesh" in node}
    assert len(annotations) == len(expected)
    assert {nodes[a["node"]]: a["type"] for a in annotations} == expected
    back, report = kata.io.external.read_model(data)
    assert not report["warnings"]
    assert not any("firstPerson" in loss for loss in report["losses"])
    modes = back["first_person"]
    assert isinstance(modes, Data)
    assert modes.to_plain() == {f"part/{name}": mode for name, mode in expected.items()}
    again, _ = kata.export_vrm(back, meta=META)
    assert _gltf_json(again)["extensions"]["VRMC_vrm"]["firstPerson"]["meshAnnotations"] == annotations
    cleared, _ = kata.export_vrm(back, meta=META, first_person={})
    assert "firstPerson" not in _gltf_json(cleared)["extensions"]["VRMC_vrm"]
    for _, other in (kata.export_glb(back), kata.export_usd(back)):
        assert any("first_person" in loss for loss in other["losses"])
    assert {key.removeprefix("part/") for key in back if key.startswith("part/")} == set(expected)


def test_first_person_omitted_for_empty_mapping_and_unlisted_parts() -> None:
    values = _humanoid_values()
    plain, _ = kata.export_vrm(values, meta=META)
    assert "firstPerson" not in _gltf_json(plain)["extensions"]["VRMC_vrm"]
    assert kata.export_vrm(values, meta=META, first_person={})[0] == plain
    values["part/other"] = values["part/head/face"]
    data, _ = kata.export_vrm(values, meta=META, first_person={"part/other": "both"})
    root = _gltf_json(data)
    node = next(i for i, node in enumerate(root["nodes"]) if node["name"] == "other")
    assert root["extensions"]["VRMC_vrm"]["firstPerson"] == {"meshAnnotations": [{"node": node, "type": "both"}]}


@pytest.mark.parametrize(
    ("bad", "error", "detail"),
    [
        (False, TypeError, "firstPersonOnly"),
        ({True: "auto"}, TypeError, "part/head/face"),
        ({1: "both"}, TypeError, "part/head/face"),
        ({"part/head/face": False}, TypeError, "thirdPersonOnly"),
        ({"part/head/face": "Auto"}, ValueError, "auto.*both.*thirdPersonOnly.*firstPersonOnly"),
        ({"part/cage": "both"}, ValueError, "part/head/face"),
        ({"guide": "both"}, ValueError, "part/head/face"),
        ({"head.face": "both"}, ValueError, "part/head/face"),
        ({"skeleton": "auto"}, ValueError, "part/head/face"),
        ({"missing": "auto"}, ValueError, "part/head/face"),
    ],
)
def test_first_person_refuses_invalid_modes_and_unexported_slots(
    bad: object, error: type[Exception], detail: str
) -> None:
    values = _humanoid_values(include_helper=True)
    values["guide"] = Geometry(point={"position": [[0.0, 0.0, 0.0]]})
    with pytest.raises(error, match=f"first_person.*{detail}"):
        kata.export_vrm(values, meta=META, first_person=cast("Any", bad))


@pytest.mark.external
def test_first_person_validates_and_loads_in_three_vrm(tmp_path: Path) -> None:
    data = _annotated()
    file = tmp_path / "visibility.vrm"
    file.write_bytes(data)
    issues = _validate_vrm(file)["issues"]
    assert issues["numErrors"] == issues["numWarnings"] == 0, issues
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(  # noqa: S603
        [node, str(TOOLS / "vrm-validator" / "first-person.mjs"), str(file)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert not result.stderr, result.stderr
    annotations = _gltf_json(data)["extensions"]["VRMC_vrm"]["firstPerson"]["meshAnnotations"]
    assert json.loads(result.stdout) == sorted(annotations, key=lambda item: item["node"])
