import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from kata.board import cli, server, store


@pytest.fixture(autouse=True)
def board_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(store.ROOT_ENV, str(tmp_path / "board"))
    monkeypatch.delenv(store.SESSION_ENV, raising=False)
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
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    try:
        assert urllib.request.urlopen(f"{base}/file/{sid}/model").read() == b"glb"  # noqa: S310
        assert json.load(urllib.request.urlopen(f"{base}/api/sessions"))[0]["id"] == sid  # noqa: S310
        assert b"<html" in urllib.request.urlopen(f"{base}/").read()  # noqa: S310
        for bad in (f"/file/{sid}/image", "/file/nope/model", "/../../etc/passwd", "/%2e%2e/%2e%2e/etc/passwd"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad)  # noqa: S310
    finally:
        httpd.shutdown()
