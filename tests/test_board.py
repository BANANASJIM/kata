import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from kata.board import cli, herdr, server, store


@pytest.fixture(autouse=True)
def board_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(store.ROOT_ENV, str(tmp_path / "board"))
    monkeypatch.delenv(store.SESSION_ENV, raising=False)
    monkeypatch.delenv("KATA_BOARD_MODEL", raising=False)
    return tmp_path


def test_report_merges_fields(board_root: Path) -> None:
    image = board_root / "a.png"
    image.write_bytes(b"png")
    session = store.report(task="Build head", agent="a1", step="blockout", image=image, metrics={"verts": "10"})
    store.report(id=session.name, step="uv", status="waiting", decision="pick eyes", metrics={"tris": "5"})
    [status] = store.sessions()
    assert status["task"] == "Build head"
    assert status["step"] == "uv"
    assert status["status"] == "waiting"
    assert status["metrics"] == {"verts": "10", "tris": "5"}
    assert status["decision"] == "pick eyes"
    assert (session / status["image"]).read_bytes() == b"png"
    assert not list(session.glob(".tmp-*"))


def test_cli_report_and_bad_status() -> None:
    assert cli.main(["report", "--task", "T", "--metric", "k=v", "--status", "done"]) == 0
    assert store.sessions()[0]["metrics"] == {"k": "v"}
    with pytest.raises(ValueError, match="status"):
        store.report(task="T", status="bogus")


def test_server_serves_only_referenced_files(board_root: Path) -> None:
    model = board_root / "m.glb"
    model.write_bytes(b"glb")
    secret = board_root / "secret.txt"
    secret.write_text("x")
    sid = store.report(task="T", model=model).name
    client = TestClient(server.app)
    assert client.get(f"/file/{sid}/model").content == b"glb"
    assert client.get("/api/sessions").json()[0]["id"] == sid
    for bad in (f"/file/{sid}/image", "/file/nope/model", "/viewer/%2e%2e/store.py", f"/file/{sid}/secret.txt"):
        assert client.get(bad).status_code == 404


def test_history_preserves_each_render(board_root: Path) -> None:
    image = board_root / "front.png"
    image.write_bytes(b"one")
    session = store.report(task="Head", step="Blockout", image=image)
    image.write_bytes(b"two")
    store.report(id=session.name, step="Smooth", image=image)
    store.report(id=session.name, status="done")
    [s] = store.sessions()
    first, second, last = s["history"]
    assert first["updated"] == s["started"]
    assert last["updated"] == s["updated"]
    assert first["step"] == "Blockout"
    assert second["step"] == "Smooth"
    assert "image" not in last
    client = TestClient(server.app)
    assert client.get(f"/file/head/{first['image']}").content == b"one"
    assert client.get("/file/head/image").content == b"two"


def test_herdr_panes() -> None:
    agent = {
        "pane_id": "w4:p1",
        "name": "astra",
        "agent": "codex",
        "agent_status": "working",
        "cwd": "/work/kata",
        "terminal_title_stripped": "Build",
        "terminal_title": "◐ Build",
    }
    output = json.dumps({"result": {"agents": [agent]}})
    panes = herdr.parse(output, {})
    pane = panes["w4:p1"]
    assert (pane["agent"], pane["kind"], pane["step"], pane["status"]) == ("astra", "codex", "Build", "running")
    pane["updated"] = "earlier"
    assert herdr.parse(output, panes) == panes
    idle = herdr.parse(output.replace("working", "idle"), panes)["w4:p1"]
    assert idle["status"] == "idle"
    assert idle["started"] == pane["started"]
    assert idle["updated"] != pane["updated"]


def _python(code: str, **env: str) -> None:
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, **env})  # noqa: S603


def test_offline_checkpoints_and_exit_flush(board_root: Path) -> None:
    code = """
import kata
from tests.synthetic import face
from kata.board import report
c = face()
kata.snapshot(c, 'head')
m = c.part('head.face')
p = m.positions.copy()
p[0, 0] += 0.001
changed = c.with_part('head.face', m.replace(positions=p))
kata.snapshot(changed, 'head')
changed.save('OUTPUT')
kata.export(c, 'gltf')
""".replace("OUTPUT", (board_root / "saved.glb").as_posix())
    _python(code)
    assert not store.sessions()
    _python(code, KATA_BOARD_SESSION="first")
    [session] = store.sessions()
    assert server.tracks("first") == {"head": [1], "saved": [1], "model": [1]}
    assert [e["step"] for e in session["history"]] == ["snapshot", "save", "export"]
    client = TestClient(server.app)
    assert client.get("/revision/first/head/1").content == (board_root / "saved.glb").read_bytes()
    assert client.get("/revision/first/head/2").status_code == 404
    _python(code, KATA_BOARD_SESSION="first")
    assert store.sessions() == [session]


def test_recipe_checkpoints_and_reports() -> None:
    _python("""
import kata, os
from tests.test_recipe import edited, INK
from kata.board import report
c, _ = edited()
os.environ["KATA_BOARD_SESSION"] = "recipe"
kata.revise(c, INK, "edit#1", freeze=True, dry_run="exact")
os.environ["KATA_BOARD_MODEL"] = "frozen"
kata.revise(c, INK, "edit#1", freeze=True)
os.environ["KATA_BOARD_MODEL"] = "checked"
kata.verify(c, c, {})
report(task="Lids", agent="Astra", status="done", step="Ready")
""")
    [session] = store.sessions()
    assert session["step"] == "Ready"
    assert session["status"] == "done"
    assert session["history"][-1]["step"] == "Ready"
    assert server.tracks("recipe") == {"frozen": [1], "checked": [1]}
    assert {e["step"] for e in session["history"]} == {"Ready", "revise", "verify.pass"}


def test_cli_retention_and_displacement(
    board_root: Path, cli_json: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _python(
        """
import kata, os
from tests.synthetic import face
c = face()
kata.snapshot(c, "head", keep=True)
m = c.part("head.face")
for i in range(1, 22):
    p = m.positions.copy()
    p[0, 0] += i * 0.001
    del os.environ["KATA_BOARD_SESSION"]
    c.with_part("head.face", m.replace(positions=p)).save(os.path.join(os.environ["OUT"], f"{i}.glb"))
    os.environ["KATA_BOARD_SESSION"] = "retention"
""",
        KATA_BOARD_SESSION="retention",
        OUT=str(board_root),
    )
    monkeypatch.setenv(store.SESSION_ENV, "retention")
    for i in range(1, 22):
        cli_json("model", "convert", board_root / f"{i}.glb", board_root / "head.glb")
    assert server.tracks("retention")["head"] == [1, *range(3, 23)]
    [s] = store.sessions()
    assert len(s["history"]) == 22
    changes = s["history"][-1]["changes"]
    assert changes["max_mm"] == pytest.approx(1, abs=0.001)
    assert changes["layers"] == ["head.face"]
    assert changes["p95_mm"] <= changes["max_mm"]
