import json
import os
import shutil
import struct
from pathlib import Path
from typing import Any

import pytest

import kata
from tests.test_export import TOOLS, run, validate


@pytest.mark.local_resource
def test_local_glb_round_trips_bit_identically(tmp_path: Path) -> None:
    character, report = kata.load(os.environ["KATA_LOCAL_GLB"])
    print(report)  # noqa: T201
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    character.save(first)
    again, again_report = kata.load(first)
    assert (again_report.defaults, again_report.losses) == ([], [])
    diff = kata.diff(character, again)
    assert (diff.created, diff.changed, diff.removed) == ([], [], [])
    again.save(second)
    assert first.read_bytes() == second.read_bytes()


@pytest.mark.local_resource
def test_local_glb_exports_to_vrm_that_validates_and_imports_in_blender(tmp_path: Path) -> None:
    data = Path(__file__).parent / "data"
    character, _ = kata.load(os.environ["KATA_LOCAL_GLB"])
    skin = next(name for name in character.materials if name.endswith("skin"))
    toon = {"shadeColorFactor": [0.8, 0.6, 0.6], "outlineWidthMode": "worldCoordinates", "outlineWidthFactor": 0.002}
    character = character.with_material(skin, {**character.materials[skin], "mtoon": toon})
    mapping = json.loads((data / "perlica-mapping.json").read_text())
    vrm, manifest = kata.export(character, "vrm1", mapping, json.loads((data / "perlica-meta.json").read_text()))
    print(json.dumps(manifest, indent=1))  # noqa: T201
    file = tmp_path / "perlica.vrm"
    file.write_bytes(vrm)
    validate(file)
    blender = run(
        [
            shutil.which("blender") or "blender",
            "-b",
            "--python",
            str(TOOLS / "blender" / "import_vrm.py"),
            "--",
            str(file),
        ]
    )
    assert blender.returncode == 0, blender.stderr
    report = json.loads(
        next(line for line in blender.stdout.splitlines() if line.startswith("KATA_REPORT")).split(" ", 1)[1]
    )
    print(json.dumps({**report, "humanoid": len(report["humanoid"])}))  # noqa: T201
    assert report["result"] == ["FINISHED"]
    assert (report["armatures"], report["bones"], report["mtoon"]) == (1, 79, 1)
    assert report["humanoid"] == mapping["bones"]


def gltf_json(file: Path) -> dict[str, Any]:
    data = file.read_bytes()
    (length,) = struct.unpack_from("<I", data, 12)
    root: dict[str, Any] = json.loads(data[20 : 20 + length])
    return root


def vrm_humanoid(root: dict[str, Any]) -> dict[str, str]:
    nodes = root["nodes"]
    extensions = root["extensions"]
    if "VRMC_vrm" in extensions:
        bones = extensions["VRMC_vrm"]["humanoid"]["humanBones"]
        return {bone: nodes[entry["node"]]["name"] for bone, entry in bones.items()}
    renamed = {"ThumbProximal": "ThumbMetacarpal", "ThumbIntermediate": "ThumbProximal"}
    mapping = {}
    for entry in extensions["VRM"]["humanoid"]["humanBones"]:
        bone = entry["bone"]
        for old, new in renamed.items():
            bone = bone.replace(old, new)
        mapping[bone] = nodes[entry["node"]]["name"]
    return mapping


VRM_FILES = sorted(Path(os.environ["KATA_LOCAL_VRM_DIR"]).glob("*.vrm")) if "KATA_LOCAL_VRM_DIR" in os.environ else []


@pytest.mark.local_resource
@pytest.mark.parametrize("file", VRM_FILES, ids=[file.stem for file in VRM_FILES])
def test_local_vrm_loads_round_trips_and_exports(file: Path, tmp_path: Path) -> None:
    character, report = kata.load(file)
    assert character.skeleton is not None
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    character.save(first)
    again, again_report = kata.load(first)
    assert (again_report.defaults, again_report.losses) == ([], [])
    diff = kata.diff(character, again)
    assert (diff.created, diff.changed, diff.removed) == ([], [], [])
    again.save(second)
    assert first.read_bytes() == second.read_bytes()
    root = gltf_json(file)
    vrm, manifest = kata.export(
        character, "vrm1", {"bones": vrm_humanoid(root)}, {"name": file.stem, "authors": ["tests"]}
    )
    faces_back = any(entry["note"].startswith("the character faces -Z") for entry in manifest)
    assert faces_back == ("VRM" in root["extensions"]), "VRM 0.x files face -Z"
    (tmp_path / "out.vrm").write_bytes(vrm)
    validate(tmp_path / "out.vrm")
    print(file.stem, len(report.defaults), "defaults", len(report.losses), "losses")  # noqa: T201
