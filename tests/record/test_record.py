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


SHIFT = """
import kata

CALLS = []

@kata.algorithm.register(id="test.shift")
def shift(geometry: kata.Geometry, *, delta: float) -> kata.Geometry:
    CALLS.append(delta)
    return geometry.replace(point={"position": geometry.point["position"] + delta})
"""


def parts(folder: Path, version: str) -> list[str]:
    (file,) = folder.glob(f"record/v1/*/models/{version}.gltf")
    return [node["extras"]["kata"]["path"] for node in json.loads(file.read_text()).get("nodes", []) if "mesh" in node]


def test_recording_runs_no_step_for_values_nobody_read(tmp_path: Path) -> None:
    (tmp_path / "shifts.py").write_text(SHIFT)
    events = session(
        tmp_path,
        """
from shifts import CALLS, shift
c = c.apply(shift, "body/mesh", id="draw", delta=1).apply(shift, "fit", id="fit", geometry="body/mesh", delta=2)
kata.save(c, "model", cache="none")
CALLS.clear()
old = kata.open("model", lib, cache=False)
kata.note("opened")
kata.save(old, "copy")
assert CALLS == []
new = old.revise("draw", delta=3)
assert CALLS == [3, 2]
new.revise("fit", delta=4)
assert CALLS == [3, 2, 4]
""",
    )
    ops = [item["op"] for item in events["op.started"]]
    assert ops == ["apply", "apply", "apply", "save", "open", "save", "revise", "revise"]
    slots = ["body/mesh", "fit"]
    assert [item["args"].get("uncomputed") for item in events["op.started"]] == [None] * 4 + [slots] * 3 + [None]
    assert "inputs" not in events["op.started"][-2]
    assert [item.get("changed") for item in events["op.ended"][-2:]] == [slots, ["fit"]]


def test_a_note_never_shows_the_model_opened_before_the_newest(tmp_path: Path) -> None:
    (tmp_path / "shifts.py").write_text(SHIFT)
    events = session(
        tmp_path,
        """
from shifts import CALLS, shift
kata.save(c, "first")
kata.save(c.apply(shift, "fit", id="fit", geometry="body/mesh", delta=2), "second", cache="none")
kata.open("first", lib)
kata.note("first")
second = kata.open("second", lib, cache=False)
kata.note("second, not computed")
CALLS.clear()
second.values
assert CALLS == [2]
kata.note("second", ask=True)
second = kata.open("second", lib, cache=False)
newer = second.revise("fit", delta=3)
second.values
kata.note("newer")
""",
    )
    shown = [note["model"] for note in events["note"]]
    assert [parts(tmp_path, version) for version in shown] == [["body.mesh"], [], *[["body.mesh", "fit"]] * 2]
    assert shown[3] == events["op.ended"][-1]["output"] != shown[2]
    assert [item["op"] for item in events["op.started"]][-4:] == ["open", "evaluate", "open", "revise"]


@pytest.mark.gpu
def test_a_sheet_is_one_call_on_all_its_models(tmp_path: Path) -> None:
    events = session(tmp_path, "kata.sheet({'whole': c, 'part': g}, {'front': (0, 0), 'side': (30, 0)}, size=(64, 64))")
    assert [item["op"] for item in events["op.started"]] == ["apply", "sheet"]
    started, ended = events["op.started"][1], events["op.ended"][1]
    assert len(started["inputs"]) == 2
    assert started["args"] == {"views": ["front", "side"], "size": [64, 64], "drawn": 4, "cached": 0}
    assert ended["image"]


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
unsubscribe = kata.core.events.subscribe(broken)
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


def test_distinct_paths_and_non_mesh_slots(tmp_path: Path) -> None:
    events = session(
        tmp_path,
        """
for slot in ("body.mesh", "/left-hand/side view", "---"):
    c = c.apply(source.load, slot, value=ref)
points = kata.Geometry.polygons([[0, 0, 0]], [])
broken = g.replace(corner={"point": [0, 1, 9]})
for name, value in (("points", points), ("broken", broken)):
    asset = lib.add(name, value, kind="geometry", source="test", author="test", license="MIT")
    c = c.apply(source.load, name, value=asset)
kata.note("complete")
""",
    )
    assert len(events["op.ended"]) == 6
    version = events["note"][0]["model"]
    (file,) = tmp_path.glob(f"record/v1/*/models/{version}.gltf")
    nodes = json.loads(file.read_text())["nodes"]
    paths = {node["extras"]["kata"]["path"] for node in nodes if "mesh" in node}
    assert paths == {"body.mesh", "body.mesh_2", "left_hand.side_view", "part"}


def test_lazy_values_fail_inside_listener(tmp_path: Path) -> None:
    events = session(
        tmp_path,
        """
from unittest.mock import patch, PropertyMock
with patch.object(kata.Character, "values", new_callable=PropertyMock, side_effect=ValueError("unavailable")):
    kata.save(c, "model")
    opened = kata.open("model", lib)
assert "body/mesh" in opened.values
""",
    )
    assert [item["op"] for item in events["op.started"]] == ["apply", "save", "open"]
    assert len(events["op.ended"]) == 3


def test_interrupt_closes_call(tmp_path: Path) -> None:
    events = session(
        tmp_path,
        """
from unittest.mock import patch
with patch.object(kata.Character, "_evaluate", side_effect=KeyboardInterrupt("stop")):
    try:
        c.changed(c.recipe)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError
""",
    )
    assert events["op.ended"][-1]["error"] == "stop"


def test_concurrent_calls_and_repeat_subscription(tmp_path: Path) -> None:
    events = session(
        tmp_path,
        """
from concurrent.futures import ThreadPoolExecutor
seen = []
unsubscribe = kata.core.events.subscribe(lambda kind, payload: seen.append(kind))
unsubscribe()
unsubscribe()
def work(i):
    kata.record.install()
    kata.save(c, f"model{i}")
    c.changed(c.recipe)
with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(work, range(16)))
assert not seen
""",
    )
    starts = events["op.started"]
    ends = events["op.ended"]
    assert len(starts) == len(ends) == 33
    assert {item["call"] for item in starts} == {item["call"] for item in ends}


def test_image_errors_name_file(tmp_path: Path) -> None:
    session(
        tmp_path,
        """
image = Path("broken.png")
for expected in (OSError, ValueError):
    try:
        kata.note("image", images=[image])
    except expected as error:
        assert image.name in str(error)
    else:
        raise AssertionError
    image.write_bytes(b"invalid")
""",
    )


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_only_parent_records_after_fork(tmp_path: Path) -> None:
    events = session(
        tmp_path,
        """
import os
from kata.kernels import native
pid = os.fork()
if pid == 0:
    assert not native.record_active()
    kata.note("child")
    raise SystemExit
assert os.waitpid(pid, 0)[1] == 0
kata.note("parent", done=True)
""",
    )
    assert [note["state"] for note in events["note"]] == ["done"]
