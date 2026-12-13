import json
import os
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np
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


ANIME_REFS = Path(os.environ["KATA_ANIME_REFS"]) if "KATA_ANIME_REFS" in os.environ else None


def character_files(root: Path) -> dict[str, Path]:
    """The largest PMX under each top-level folder: the character, not its weapons and props."""
    largest: dict[str, Path] = {}
    for file in root.rglob("*.pmx"):
        folder = file.relative_to(root).parts[0]
        if folder not in largest or file.stat().st_size > largest[folder].stat().st_size:
            largest[folder] = file
    return dict(sorted(largest.items()))


PMX_GAMES = ("genshin", "hsr", "wuwa")
PMX_FILES = (
    {f"{game}/{folder}": file for game in PMX_GAMES for folder, file in character_files(ANIME_REFS / game).items()}
    if ANIME_REFS
    else {}
)
NOT_HUMAN_SCALE = {
    "genshin/鳍游龙",
    "hsr/星穹铁道—昔涟5",
    "hsr/星穹铁道—白厄3",
    "hsr/星穹铁道—银狼LV.999",
    "wuwa/鸣潮_BOSS_无冠者(190cm)",
}
ARM_PAIRS = [("左腕", "右腕"), ("Character1_LeftArm", "Character1_RightArm")]
FBX_FILES = sorted(ANIME_REFS.rglob("*.fbx")) if ANIME_REFS else []
HUMAN_HEIGHT = (1.0, 2.5)


def check_imported_character(file: Path, tmp_path: Path, *, character_expected: bool, human_scale: bool = True) -> None:
    character, report = kata.load(file)
    print(file.name, json.dumps({"defaults": report.defaults, "losses": report.losses}, ensure_ascii=False, indent=1))  # noqa: T201
    parts = [character.part(path) for path in character.parts()]
    skeleton = character.skeleton
    if character_expected or (skeleton is not None and any(part.joints is not None for part in parts)):
        assert skeleton is not None
        assert len(skeleton.names) > 0
        heights = np.concatenate([part.positions[:, 1] for part in parts])
        if human_scale:
            assert HUMAN_HEIGHT[0] < heights.max() - heights.min() < HUMAN_HEIGHT[1]
        names = list(skeleton.names)
        worlds = kata.world_matrices(character)
        arms = [
            (names.index(left), names.index(right)) for left, right in ARM_PAIRS if left in names and right in names
        ]
        assert arms or not (character_expected and human_scale), (
            "no left and right arm joints to check the side against"
        )
        for left, right in arms:
            assert worlds[left][0, 3] > worlds[right][0, 3], "the character's left arm is at +X"
        for path, positions in kata.evaluate(character).items():
            assert np.allclose(positions, character.part(path).positions, atol=1e-4), path
        load = np.zeros(len(skeleton.names))
        for part in parts:
            if part.joints is not None and part.weights is not None:
                assert np.allclose(part.weights.sum(axis=1), 1, atol=1e-4)
                np.add.at(load, part.joints.ravel(), part.weights.ravel())
        joint = skeleton.names[int(load.argmax())]
        nod = {"name": "nod", "joints": {joint: {"axis": [1, 0, 0], "degrees": 30}}}
        rest, posed = kata.evaluate(character), kata.evaluate(kata.pose(character, nod))
        assert any(not np.allclose(rest[path], posed[path]) for path in rest)
    glb = tmp_path / "again.glb"
    character.save(glb)
    again, _ = kata.load(glb)
    diff = kata.diff(character, again)
    assert (diff.created, diff.changed, diff.removed) == ([], [], [])


@pytest.mark.local_resource
@pytest.mark.parametrize("name", list(PMX_FILES))
def test_local_pmx_loads_poses_and_round_trips(name: str, tmp_path: Path) -> None:
    check_imported_character(
        PMX_FILES[name], tmp_path, character_expected=True, human_scale=name not in NOT_HUMAN_SCALE
    )


@pytest.mark.local_resource
@pytest.mark.parametrize("file", FBX_FILES, ids=[file.stem for file in FBX_FILES])
def test_local_fbx_loads_poses_and_round_trips(file: Path, tmp_path: Path) -> None:
    check_imported_character(file, tmp_path, character_expected=False)
