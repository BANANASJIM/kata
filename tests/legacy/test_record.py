"""What Kata writes for a viewer, checked against the shared schema. Each case runs in its own process, as agents do."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

SCHEMA = json.loads((Path(__file__).parents[2] / "protocol" / "event.schema.json").read_text())
PREPARE = """
from kata import legacy as kata
from tests.legacy.conftest import sample
def lift(character, path, y):
    part = character.part(path)
    return character.with_part(path, part.replace(positions=part.positions + [0, y, 0]))
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "record" / "v1").mkdir(parents=True)
    return tmp_path / "record"


def run(root: Path, code: str, **env: str) -> None:
    given = {"KATA_RECORD_ROOT": str(root), "KATA_RECORD_SESSION": "one", **env}
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", PREPARE + code],
        cwd=Path(__file__).parents[2],
        env={**os.environ, **given},
        check=True,
        timeout=60,
    )


def events(root: Path) -> list[dict[str, Any]]:
    found = [json.loads(line) for file in root.glob("v1/*/events/*.jsonl") for line in file.read_text().splitlines()]
    kinds = {"started": "started", "op.started": "opStarted", "op.ended": "opEnded", "note": "note"}
    for event in found:
        jsonschema.validate(event, SCHEMA)
        # Readers take unknown fields; the writer has none.
        assert set(event["data"]) <= set(SCHEMA["$defs"][kinds[event["type"]]]["properties"])
    return sorted(found, key=lambda event: event["time"])


def of(root: Path, kind: str) -> list[dict[str, Any]]:
    return [event["data"] for event in events(root) if event["type"] == kind]


def models(root: Path) -> dict[str, dict[str, Any]]:
    found = {path.stem: json.loads(path.read_text()) for path in root.glob("v1/*/models/*.gltf")}
    for manifest in found.values():
        # A model with no geometry has no buffers; the writer records one when it reaches the empty first input in time.
        for buffer in manifest.get("buffers", []):
            (file,) = root.glob(f"v1/*/data/{Path(buffer['uri']).name}")
            assert file.stat().st_size == buffer["byteLength"]
    return found


def test_nothing_is_written_until_a_viewer_made_the_directory(tmp_path: Path) -> None:
    run(tmp_path / "absent", "lift(sample(), 'body', 0.1); kata.note('hello')")
    assert list(tmp_path.iterdir()) == []


def test_a_note_holds_the_model_as_it_was(root: Path) -> None:
    run(root, "up = lift(sample(), 'body', 0.1); kata.note('raised', detail='by 10 cm'); lift(up, 'hair.tail', 0.2)")
    (note,) = of(root, "note")
    outputs = [call["output"] for call in of(root, "op.ended") if "output" in call]
    assert note["model"] == outputs[-2] != outputs[-1]
    first, second = (models(root)[version] for version in outputs[-2:])
    shared = {buffer["uri"] for buffer in first["buffers"]} & {buffer["uri"] for buffer in second["buffers"]}
    assert len(shared) == len(second["buffers"]) - 1
    assert "recipe" not in json.dumps(second)


def test_a_dry_run_and_an_unchanged_result_make_no_new_version(root: Path) -> None:
    run(
        root,
        """
start = kata.data("head_presets")["heads/start"]["design"]
cage = kata.head_surface(kata.Character(), "head.face", design=start).value
change = ("head.face", "head_surface#0", {"design": {"controls": {"nose.tip": 1}}})
kata.note("cage")
kata.revise(cage, *change, dry_run="exact")
kata.revise(cage, *change)
""",
    )
    cage, dry, real = of(root, "op.ended")
    assert dry["dry"]
    assert dry["output"] == cage["output"] != real["output"]
    assert real["changed"] == ["head.face"]
    assert of(root, "op.started")[2]["args"]["params"] == {"design": {"controls": {"nose.tip": 1}}}


def test_a_failed_call_says_why_without_private_paths(root: Path) -> None:
    run(
        root,
        """
from pathlib import Path
try:
    kata.load(Path.home() / "missing" / "model.glb")
except OSError:
    pass
""",
    )
    (failed,) = of(root, "op.ended")
    assert failed["error"].startswith("model.glb: ")
    assert str(Path.home()) not in json.dumps(events(root))


def test_a_saved_model_is_recognised_by_the_next_process(root: Path, tmp_path: Path) -> None:
    file = str(tmp_path / "out.glb")
    run(root, f"lift(sample(), 'body', 0.1).save({file!r})")
    run(root, f"kata.load({file!r})")
    saved = next(call for call in of(root, "op.ended") if "model" in call)
    assert of(root, "op.ended")[-1]["output"] == saved["model"]
    assert len(list(root.glob("v1/*/events/*.jsonl"))) == 2


def test_private_names_stay_out(root: Path, tmp_path: Path) -> None:
    (tmp_path / "hidden").mkdir()
    run(
        root,
        f"""
import os
os.chdir(os.path.expanduser("~"))
for file in ["/usr/share/hidden/x.glb", {str(tmp_path / "hidden" / "y.glb")!r}]:
    try:
        kata.load(file)
    except OSError:
        pass
""",
    )
    text = json.dumps(events(root))
    assert "hidden" not in text
    assert json.dumps(Path.home().name) not in text
    assert [call["args"]["file"] for call in of(root, "op.started")] == ["x.glb", "y.glb"]


def test_a_fast_script_keeps_every_call_and_its_last_model(root: Path) -> None:
    run(root, "head = sample()\nfor _ in range(300):\n    head = lift(head, 'body', 0.001)\nkata.note('there')")
    ended = of(root, "op.ended")
    assert len(ended) == len(of(root, "op.started"))
    assert all(("output" in call) != call.get("unseen", False) for call in ended)
    (note,) = of(root, "note")
    assert note["model"] == ended[-1]["output"] in models(root)


@pytest.mark.gpu
def test_pictures_are_recorded_however_they_are_returned(root: Path) -> None:
    run(
        root,
        """
head = sample()
kata.render(head, [0, 0], size=[64, 64])
kata.review(head, views=[[0, 0]], size=[64, 64])
""",
    )
    names = {call["op"]: call["call"] for call in of(root, "op.started")}
    pictured = {call["call"] for call in of(root, "op.ended") if "image" in call}
    assert pictured == {names[op] for op in ("render", "review")}


def test_one_bad_file_does_not_end_recording(root: Path) -> None:
    (root / "v1" / "stray").write_text("")
    (root / "v1" / "cut" / "data").mkdir(parents=True)
    run(root, "head = sample(); kata.note('first'); lift(head, 'body', 0.1); kata.note('second')")
    assert [note["text"] for note in of(root, "note")] == ["first", "second"]


def test_a_reference_does_not_stand_in_for_the_work(root: Path, tmp_path: Path) -> None:
    file = str(tmp_path / "reference.glb")
    run(tmp_path / "absent", f"lift(sample(), 'body', 0.5).save({file!r})")
    run(
        root,
        f"""
kata.load({file!r})
kata.note("from this")
lift(sample(), "body", 0.1)
kata.load({file!r})
kata.note("to this")
""",
    )
    start, end = (note["model"] for note in of(root, "note"))
    outputs = [call.get("output") for call in of(root, "op.ended")]
    assert start == outputs[0] == outputs[-1]
    assert end == outputs[-2] != start


def test_a_note_shows_the_newest_work_of_any_process(root: Path) -> None:
    run(root, "lift(sample(), 'body', 0.1)")
    run(root, "lift(sample(), 'body', 0.2)")
    run(root, "kata.note('seen from outside')")
    (note,) = of(root, "note")
    assert note["model"] == of(root, "op.ended")[-1]["output"]


def test_threads_record_every_call(root: Path) -> None:
    run(
        root,
        """
from concurrent.futures import ThreadPoolExecutor
head = sample()
with ThreadPoolExecutor() as pool:
    list(pool.map(lambda y: lift(head, "body", y), [0.1, 0.2, 0.3]))
""",
    )
    began, ended = of(root, "op.started"), of(root, "op.ended")
    assert sorted(call["call"] for call in began) == sorted(call["call"] for call in ended)
    assert "output" in ended[-1]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_records_nothing_and_exits(root: Path) -> None:
    run(
        root,
        """
import os, sys
head = sample()
lift(head, "body", 0.1)
if os.fork() == 0:
    lift(head, "body", 0.9)
    sys.exit()
assert os.wait()[1] == 0
kata.note("parent")
""",
    )
    assert len(list(root.glob("v1/*/events/*.jsonl"))) == 1
    assert len(of(root, "note")) == 1


def test_a_note_takes_images_and_marks(root: Path, tmp_path: Path) -> None:
    image = tmp_path / "view.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    run(root, f"kata.note('which?', images=[{str(image)!r}], ask=True); kata.note('finished', done=True)")
    asked, done = of(root, "note")
    assert asked["state"] == "ask"
    assert done["state"] == "done"
    assert len(list(root.glob(f"v1/*/images/{asked['images'][0]}"))) == 1
