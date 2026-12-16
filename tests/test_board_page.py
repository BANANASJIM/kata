"""The viewer's server and its folding of events, on records made by hand: it must work without Kata."""

import http.client
import json
import shutil
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kata_board.server import serve

BOARD = Path(__file__).parents[1] / "board"

A, B, C = ("a" * 64, "b" * 64, "c" * 64)
SESSION = "0" * 32


def event(kind: str, time: int, **data: object) -> dict[str, Any]:
    return {"type": kind, "time": time, "data": data}


def derive(*events: dict[str, Any], others: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    """The task, with `picture` for the one shown live and `pictures` for each step."""
    batch = [{"session": "s", "writer": name, "events": list(given)} for name, given in (("w", events), ("v", others))]
    script = f"""
import {{ append, derive, pictured }} from {json.dumps((BOARD / "kata_board/web/fold.js").as_uri())};
const sessions = new Map();
for (const one of {json.dumps(batch)}) append(sessions, [one]);
const task = derive("s", sessions.get("s"));
task.picture = pictured(task, null);
task.pictures = task.steps.map((step) => pictured(task, step));
console.log(JSON.stringify(task));
"""
    node = shutil.which("node")
    assert node
    done = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)  # noqa: S603
    task: dict[str, Any] = json.loads(done.stdout)
    return task


START = event("started", 1, producer="kata/0", agent="codex", label="chest")


def test_calls_gather_under_the_note_that_follows_them() -> None:
    task = derive(
        START,
        event("op.started", 2, call=0, op="deform", inputs=[A]),
        event("op.ended", 3, call=0, output=B, changed=["body"]),
        event("note", 4, text="thinner", model=B),
        event("op.started", 5, call=1, op="deform", inputs=[B]),
        event("op.ended", 6, call=1, output=C, changed=["hair"]),
    )
    (step,) = task["steps"]
    assert [call["op"] for call in step["calls"]] == ["deform"]
    assert step["model"] == B
    assert (task["model"], task["changed"], len(task["open"])) == (C, ["hair"], 1)


def test_calls_that_only_read_are_left_out() -> None:
    task = derive(
        START,
        event("op.started", 2, call=0, op="recipe", inputs=[A]),
        event("op.ended", 3, call=0),
        event("op.started", 4, call=1, op="deform", inputs=[A]),
        event("op.ended", 5, call=1, error="unknown part"),
    )
    assert [call["op"] for call in task["open"]] == ["deform"]


def test_a_result_nobody_saw_still_counts_as_work() -> None:
    task = derive(
        START,
        event("op.started", 2, call=0, op="deform"),
        event("op.ended", 3, call=0, unseen=True, changed=["body"]),
        event("note", 4, text="faster than the viewer"),
    )
    assert [call["op"] for call in task["steps"][0]["calls"]] == ["deform"]
    assert task["steps"][0]["model"] is None


def test_a_question_waits_until_the_next_note() -> None:
    asked = [START, event("note", 2, text="A or B?", state="ask")]
    working = event("op.started", 3, call=0, op="deform")
    assert derive(*asked)["state"] == "asking"
    assert derive(*asked, working)["state"] == "asking"
    assert derive(*asked, event("note", 4, text="taking A"))["state"] == "working"


def test_only_new_work_reopens_a_finished_task() -> None:
    done = [START, event("note", 2, text="finished", state="done"), event("op.started", 3, call=0, op="deform")]
    assert derive(*done)["state"] == "done"
    assert derive(*done, event("op.ended", 4, call=0))["state"] == "done"
    assert derive(*done, event("op.ended", 4, call=0, output=A))["state"] == "working"


def test_tries_and_references_do_not_take_the_screen() -> None:
    task = derive(
        START,
        event("op.started", 2, call=0, op="deform"),
        event("op.ended", 3, call=0, output=A),
        event("op.started", 4, call=1, op="load"),
        event("op.ended", 5, call=1, output=B),
        event("op.started", 6, call=2, op="revise"),
        event("op.ended", 7, call=2, output=C, dry=True),
    )
    assert task["model"] == A


def test_saves_stand_in_for_missing_notes_and_open_calls_stay_open() -> None:
    task = derive(
        START,
        event("op.started", 2, call=0, op="save", args={"file": "body.glb"}),
        event("op.ended", 3, call=0, output=A, model=A),
        event("op.started", 4, call=1, op="garment_drape"),
        event("something.new", 5, anything=1),
    )
    (step,) = task["steps"]
    assert step["text"] == "body.glb"
    # A step from a save has every field the page reads from a note.
    assert {"detail": "", "images": [], "asks": False, "before": None}.items() <= step.items()
    assert [call["op"] for call in task["running"]] == ["garment_drape"]


def test_each_save_holds_only_the_calls_before_it() -> None:
    work = []
    for index, output in enumerate((A, B, C)):
        work += [
            event("op.started", index, call=2 * index, op="deform"),
            event("op.ended", index, call=2 * index, output=output, changed=["body"]),
            event("op.started", index, call=2 * index + 1, op="save", args={"file": "x"}),
            event("op.ended", index, call=2 * index + 1, output=output, model=output),
        ]
    steps = derive(START, *work)["steps"]
    assert [[call["op"] for call in step["calls"]] for step in steps] == [["deform", "save"]] * 3
    assert [step["before"] for step in steps] == [None, A, B]
    assert [step["changed"] for step in steps] == [["body"]] * 3


def test_a_clock_set_back_keeps_each_writer_in_order() -> None:
    task = derive(
        START,
        event("op.started", 9, call=0, op="deform"),
        event("op.ended", 5, call=0, output=A),
    )
    assert (task["model"], task["running"]) == (A, [])


def test_writers_keep_their_calls_apart() -> None:
    task = derive(
        START,
        event("op.started", 2, call=0, op="deform"),
        event("op.ended", 5, call=0, output=A, changed=["body"]),
        others=(
            START,
            event("op.started", 3, call=0, op="hair"),
            event("op.ended", 4, call=0, output=B, changed=["hair"]),
        ),
    )
    assert [(call["op"], call["changed"]) for call in task["open"]] == [("deform", ["body"]), ("hair", ["hair"])]
    assert task["model"] == A


def test_a_step_keeps_its_identity_when_an_earlier_one_arrives() -> None:
    late = (START, event("note", 2, text="from another process"))
    before = derive(START, event("note", 3, text="seen"))["steps"]
    after = derive(START, event("note", 3, text="seen"), others=late)["steps"]
    assert [step["text"] for step in after] == ["from another process", "seen"]
    assert after[1]["id"] == before[0]["id"]


def test_the_newest_picture_stays_in_view_after_a_note() -> None:
    first, second = (f"{letter * 64}.png" for letter in "de")
    task = derive(
        START,
        event("op.started", 2, call=0, op="review"),
        event("op.ended", 3, call=0, image=first),
        event("note", 4, text="looked"),
        event("op.started", 5, call=1, op="deform"),
        event("op.ended", 6, call=1, output=A),
        event("note", 7, text="mine", images=[second]),
        event("op.started", 8, call=2, op="review"),
    )
    assert task["pictures"] == [first, None]
    assert task["picture"] is None
    live = derive(
        START,
        event("op.started", 2, call=0, op="review"),
        event("op.ended", 3, call=0, image=first),
        event("note", 4, text="looked"),
        event("op.started", 5, call=1, op="deform"),
    )
    assert live["picture"] == first


@pytest.fixture
def port(tmp_path: Path) -> Iterator[int]:
    server = serve(tmp_path, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port
    server.shutdown()
    server.server_close()


def get(port: int, path: str, host: str = "localhost") -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request("GET", path, headers={"Host": host})
    answer = connection.getresponse()
    return answer.status, answer.read()


def test_the_server_gives_the_page_and_record_files_only(port: int, tmp_path: Path) -> None:
    data = tmp_path / "v1" / SESSION / "data"
    data.mkdir(parents=True)
    (data / f"{A}.bin").write_bytes(b"part")
    (tmp_path / "secret").write_text("no")
    assert b"<canvas" in get(port, "/")[1]
    assert get(port, f"/record/{SESSION}/data/{A}.bin") == (200, b"part")
    for path in ("/../server.py", f"/record/{SESSION}/data/../../../secret", "/record/secret", "/missing.js"):
        assert get(port, path)[0] == 404
    for host in ("evil.example", "[::1"):
        assert get(port, "/", host=host)[0] == 403


def test_a_damaged_line_hides_nothing_else(port: int, tmp_path: Path) -> None:
    folder = tmp_path / "v1" / SESSION / "events"
    folder.mkdir(parents=True)
    damaged = ["{broken", "[]", '{"type": "note"}', json.dumps(START)]
    (folder / "w.jsonl").write_text("\n".join(damaged) + "\n")
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request("GET", "/events", headers={"Host": "localhost"})
    line = connection.getresponse().readline()
    assert json.loads(line[6:])[0]["events"] == [START]
    connection.close()


def test_the_stream_follows_whole_lines(port: int, tmp_path: Path) -> None:
    folder = tmp_path / "v1" / SESSION / "events"
    folder.mkdir(parents=True)
    log = folder / "w.jsonl"
    log.write_text(json.dumps(START) + "\n" + '{"type": "no')
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request("GET", "/events", headers={"Host": "localhost"})
    stream = connection.getresponse()

    def batch() -> list[dict[str, Any]]:
        while not (line := stream.readline()).startswith(b"data: "):
            pass
        found: list[dict[str, Any]] = json.loads(line[6:])
        return found

    assert batch() == [{"session": SESSION, "writer": "w", "events": [START]}]
    with log.open("a") as file:
        file.write('te", "time": 2, "data": {"text": "x"}}\n')
    assert batch()[0]["events"] == [event("note", 2, text="x")]
    connection.close()
