"""Check complete sessions after the writer flushes at process exit."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

ROOT = Path(__file__).parents[2]
SCHEMA = jsonschema.Draft202012Validator(json.loads((ROOT / "protocol/event.schema.json").read_text()))
PREPARE = """
import kata
from kata.algorithms import source, shape
from pathlib import Path
lib = kata.Library("library")
g = kata.Geometry.polygons([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
ref = lib.add("triangle", g, kind="geometry", source="test", author="test", license="MIT")
c = kata.Character(lib).apply(source.load, "body/mesh", value=ref)
"""


def session(folder: Path, script: str, *, active: bool = True) -> dict[str, list[dict[str, Any]]]:
    root = folder / "record"
    if active:
        (root / "v1").mkdir(parents=True)
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", PREPARE + script],
        cwd=folder,
        env={**os.environ, "KATA_RECORD_ROOT": str(root), "KATA_RECORD_SESSION": "one"},
        check=True,
        timeout=60,
    )
    result: dict[str, list[dict[str, Any]]] = {}
    for file in root.glob("v1/*/events/*.jsonl"):
        for line in file.read_text().splitlines():
            event = json.loads(line)
            SCHEMA.validate(event)
            result.setdefault(event["type"], []).append(event["data"])
    return result


def test_inactive(tmp_path: Path) -> None:
    assert not session(tmp_path, "kata.note('hello')", active=False)
    assert not (tmp_path / "record").exists()


def test_save_open_and_notes(tmp_path: Path) -> None:
    events = session(
        tmp_path,
        r"""
folder = Path.cwd() / "private" / "model"
folder.parent.mkdir()
kata.save(c, folder)
kata.open(folder, lib)
image = folder.parent / "view.png"
image.write_bytes(b"\x89PNG\r\n\x1a\n")
kata.note("review", detail="details", images=[image], ask=True)
kata.note("finished", done=True)
""",
    )
    assert "private" not in json.dumps(events)
    assert [item["op"] for item in events["op.started"]] == ["apply", "save", "open"]
    _, saved, opened = events["op.ended"]
    assert saved["model"] == opened["output"]
    ask, done = events["note"]
    assert ask["state"] == "ask"
    assert ask["detail"] == "details"
    assert done["state"] == "done"
    assert list(tmp_path.glob(f"record/v1/*/images/{ask['images'][0]}"))


def test_final_frame(tmp_path: Path) -> None:
    events = session(
        tmp_path,
        """
for i in range(100):
    matrix = [[1,0,0,i],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    c = c.revise("step", matrix=matrix) if i else c.apply(shape.transform, "body/mesh", id="step", matrix=matrix)
kata.note("last")
""",
    )
    assert len(events["op.started"]) == len(events["op.ended"]) == 101
    last = events["op.ended"][-1]["output"]
    assert last == events["note"][0]["model"]
    assert list(tmp_path.glob(f"record/v1/*/models/{last}.gltf"))


def test_listener_failure_isolated(tmp_path: Path) -> None:
    events = session(
        tmp_path,
        """
def broken(kind, payload):
    raise RuntimeError("listener")
unsubscribe = kata.events.subscribe(broken)
c = c.freeze("load")
try:
    c.apply(shape.transform, "body/mesh", matrix=[])
except kata.Failed:
    pass
else:
    raise AssertionError
unsubscribe()
""",
    )
    assert len(events["op.ended"]) == 3
    assert "error" in events["op.ended"][-1]


@pytest.mark.gpu
def test_render(tmp_path: Path) -> None:
    events = session(tmp_path, 'Path("expected.png").write_bytes(kata.render(c.values, size=(64,64)).png)')
    image = events["op.ended"][-1]["image"]
    (file,) = tmp_path.glob(f"record/v1/*/images/{image}")
    assert file.read_bytes() == (tmp_path / "expected.png").read_bytes()
