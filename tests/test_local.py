import json
import os
import shutil
from pathlib import Path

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
