"""Tests for the read-only `kata_board` server, event follower, and CLI."""

from __future__ import annotations

import errno
import http.client
import json
import runpy
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jsonschema
import pytest

from kata_board import server as board_server

if TYPE_CHECKING:
    from collections.abc import Iterator
    from http.server import ThreadingHTTPServer

_SCHEMA_PATH = Path(__file__).parents[2] / "protocol" / "event.schema.json"
_SESSION = "a" * 32
_MODEL_HASH = "b" * 64
_DATA_HASH = "c" * 64
_IMAGE_HASH = "d" * 64


@contextmanager
def _running_server(root: Path) -> Iterator[int]:
    httpd = board_server.serve(root, 0)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield int(httpd.server_port)
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)


def _get(port: int, path: str, *, host: str | None = None) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        headers = {"Host": host} if host is not None else {}
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, body
    finally:
        conn.close()


def _read_next_sse_data(resp: http.client.HTTPResponse, *, max_lines: int = 500) -> list[dict[str, Any]]:
    for _ in range(max_lines):
        raw = resp.readline()
        if not raw:
            message = "SSE stream ended before yielding a data event"
            raise AssertionError(message)
        if raw.startswith(b"data: "):
            parsed: list[dict[str, Any]] = json.loads(raw.removeprefix(b"data: ").decode("utf-8"))
            return parsed
    message = f"No SSE data event received within {max_lines} lines"
    raise AssertionError(message)


def test_board_serves_events_and_recorded_model(tmp_path: Path) -> None:
    session = "a" * 32
    run = tmp_path / board_server.LAYOUT / session
    (run / "events").mkdir(parents=True)
    events = [{"data": {"text": text}} for text in ("first", "last")]
    lines = [json.dumps(events[0]), "{broken", json.dumps(events[1])]
    (run / "events" / "writer.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    model = f"models/{'b' * 64}.gltf"
    (run / "models").mkdir()
    content = b'{"asset":{"version":"2.0"}}'
    (run / model).write_bytes(content)

    with board_server.serve(tmp_path, 0) as board:
        thread = threading.Thread(target=board.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        client = http.client.HTTPConnection("127.0.0.1", board.server_port, timeout=5)
        try:
            client.request("GET", f"/record/{session}/{model}")
            with client.getresponse() as response:
                assert response.read() == content
                assert response.getheader("Content-Type") == "model/gltf+json"
            client.request("GET", "/events")
            with client.getresponse() as response:
                assert response.getheader("Content-Type") == "text/event-stream"
                batch = json.loads(response.readline().removeprefix(b"data: "))
                assert batch == [{"session": session, "writer": "writer", "events": events}]
        finally:
            client.close()
            board.shutdown()
            thread.join()


def test_default_root_parse_and_local_host_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "custom-records"
    monkeypatch.setenv("KATA_RECORD_ROOT", str(custom))
    assert board_server.default_root() == custom

    monkeypatch.delenv("KATA_RECORD_ROOT", raising=False)
    assert board_server.default_root() == Path(board_server.DEFAULT_ROOT).expanduser()

    valid = {"type": "note", "time": 1_700_000_000_000, "data": {"text": "ready"}}
    assert board_server.parse(json.dumps(valid).encode("utf-8")) == valid
    for bad in (b"", b"{broken", b"[]", b'"text"', b'{"type": "note"}', b'{"data": [1, 2]}'):
        assert board_server.parse(bad) is None

    for ok_host in ("localhost", "localhost:8730", "127.0.0.1", "127.0.0.1:9999"):
        assert board_server.local(ok_host) is True
    for bad_host in ("", "example.com", "127.0.0.2", "0.0.0.0:8730", "localhost.evil.com", "[invalid"):
        assert board_server.local(bad_host) is False


def test_follow_streams_complete_events_and_skips_partial_or_corrupt_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(board_server, "POLL_SECONDS", 0.0)
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))

    events_dir = tmp_path / _SESSION / "events"
    events_dir.mkdir(parents=True)
    log_file = events_dir / "writer1.jsonl"

    ev_started = {"type": "started", "time": 1000, "data": {"producer": "kata", "agent": "codex", "label": "work"}}
    ev_op_start = {"type": "op.started", "time": 1010, "data": {"call": 0, "op": "apply", "args": {"slot": "body"}}}
    ev_op_end = {"type": "op.ended", "time": 1020, "data": {"call": 0, "output": _MODEL_HASH, "changed": ["body"]}}
    ev_note = {"type": "note", "time": 1030, "data": {"text": "checkpoint", "model": _MODEL_HASH, "state": "done"}}
    for event in (ev_started, ev_op_start, ev_op_end, ev_note):
        jsonschema.validate(event, schema)

    lines = [json.dumps(ev_started), "{corrupt", json.dumps(ev_op_start), json.dumps(ev_op_end)]
    log_file.write_text("\n".join(lines) + "\n" + json.dumps(ev_note), encoding="utf-8")

    stream = board_server.follow(tmp_path)
    first = next(stream)
    assert first == [{"session": _SESSION, "writer": "writer1", "events": [ev_started, ev_op_start, ev_op_end]}]
    assert next(stream) == []

    # Completing the trailing newline unlocks the pending note, and a second session is picked up automatically.
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    other_session = "f" * 32
    other_events = tmp_path / other_session / "events"
    other_events.mkdir(parents=True)
    other_started = {"type": "started", "time": 1040, "data": {"producer": "kata"}}
    jsonschema.validate(other_started, schema)
    (other_events / "writer2.jsonl").write_text(json.dumps(other_started) + "\n", encoding="utf-8")

    third = next(stream)
    assert third == [
        {"session": _SESSION, "writer": "writer1", "events": [ev_note]},
        {"session": other_session, "writer": "writer2", "events": [other_started]},
    ]


def test_serve_static_assets_host_gate_and_path_traversal_rejection(tmp_path: Path) -> None:
    with _running_server(tmp_path) as port:
        assert (tmp_path / board_server.LAYOUT).is_dir()

        status, headers, body = _get(port, "/")
        assert status == HTTPStatus.OK
        assert headers["content-type"] == "text/html"
        assert headers["cache-control"] == "no-cache"
        assert headers["x-content-type-options"] == "nosniff"
        assert body == (board_server.WEB / "index.html").read_bytes()

        js_status, js_headers, js_body = _get(port, "/app.js")
        assert js_status == HTTPStatus.OK
        assert js_headers["content-type"] == "text/javascript"
        assert js_body == (board_server.WEB / "app.js").read_bytes()

        css_status, css_headers, _ = _get(port, "/style.css?v=1")
        assert css_status == HTTPStatus.OK
        assert css_headers["content-type"] == "text/css"

        # Non-local or malformed Host headers are rejected with 403 Forbidden.
        for bad_host in ("evil.example.com", f"192.168.1.5:{port}", "[invalid"):
            for target in ("/", "/events", f"/record/{_SESSION}/models/{_MODEL_HASH}.gltf"):
                bad_status, _, _ = _get(port, target, host=bad_host)
                assert bad_status == HTTPStatus.FORBIDDEN

        # Missing assets, directory traversal, invalid hashes, and raw event logs are all rejected with 404.
        for blocked in (
            "/missing.js",
            "/../server.py",
            "/../../pyproject.toml",
            f"/record/{_SESSION}/events/writer1.jsonl",
            f"/record/short/models/{_MODEL_HASH}.gltf",
            f"/record/{_SESSION}/models/{_MODEL_HASH}.txt",
            f"/record/{_SESSION}/models/../../secret.txt",
        ):
            blocked_status, _, _ = _get(port, blocked)
            assert blocked_status == HTTPStatus.NOT_FOUND


def test_serve_record_files_with_immutable_cache_headers(tmp_path: Path) -> None:
    session_root = tmp_path / board_server.LAYOUT / _SESSION
    for folder in ("models", "data", "images"):
        (session_root / folder).mkdir(parents=True)

    gltf_bytes = b'{"asset":{"version":"2.0"}}'
    bin_bytes = b"\x00\x01\x02\x03"
    png_bytes = b"\x89PNG\r\n\x1a\n"
    (session_root / "models" / f"{_MODEL_HASH}.gltf").write_bytes(gltf_bytes)
    (session_root / "data" / f"{_DATA_HASH}.bin").write_bytes(bin_bytes)
    (session_root / "images" / f"{_IMAGE_HASH}.png").write_bytes(png_bytes)

    with _running_server(tmp_path) as port:
        expected = [
            (f"/record/{_SESSION}/models/{_MODEL_HASH}.gltf", "model/gltf+json", gltf_bytes),
            (f"/record/{_SESSION}/data/{_DATA_HASH}.bin", "application/octet-stream", bin_bytes),
            (f"/record/{_SESSION}/images/{_IMAGE_HASH}.png", "image/png", png_bytes),
        ]
        for path, content_type, payload in expected:
            status, headers, body = _get(port, path)
            assert status == HTTPStatus.OK
            assert headers["content-type"] == content_type
            assert headers["cache-control"] == "max-age=31536000, immutable"
            assert headers["x-content-type-options"] == "nosniff"
            assert body == payload

        missing_status, _, _ = _get(port, f"/record/{_SESSION}/models/{'0' * 64}.gltf")
        assert missing_status == HTTPStatus.NOT_FOUND


def test_events_sse_sends_initial_batch_and_live_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(board_server, "POLL_SECONDS", 0.02)

    with _running_server(tmp_path) as port:
        # Empty record root still delivers an immediate empty JSON array.
        conn_empty = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            conn_empty.request("GET", "/events")
            resp_empty = conn_empty.getresponse()
            assert resp_empty.status == HTTPStatus.OK
            assert resp_empty.getheader("Content-Type") == "text/event-stream"
            assert resp_empty.getheader("Cache-Control") == "no-store"
            assert resp_empty.getheader("Connection") == "close"
            assert _read_next_sse_data(resp_empty) == []
        finally:
            conn_empty.close()

        # Populated session streams existing events immediately and then pushes newly appended events.
        events_dir = tmp_path / board_server.LAYOUT / _SESSION / "events"
        events_dir.mkdir(parents=True)
        log_file = events_dir / "w1.jsonl"
        first_event = {"type": "started", "time": 2000, "data": {"producer": "kata"}}
        second_event = {"type": "note", "time": 2010, "data": {"text": "attached head"}}
        log_file.write_text(json.dumps(first_event) + "\n", encoding="utf-8")

        conn_live = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            conn_live.request("GET", "/events")
            resp_live = conn_live.getresponse()
            assert resp_live.status == HTTPStatus.OK
            expected_first = [{"session": _SESSION, "writer": "w1", "events": [first_event]}]
            expected_second = [{"session": _SESSION, "writer": "w1", "events": [second_event]}]
            assert _read_next_sse_data(resp_live) == expected_first
            with log_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(second_event) + "\n")
            assert _read_next_sse_data(resp_live) == expected_second
        finally:
            conn_live.close()


def test_main_cli_reports_missing_frontend_deps_and_bind_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_web = tmp_path / "web"
    fake_web.mkdir()
    monkeypatch.setattr(board_server, "WEB", fake_web)
    monkeypatch.setattr(sys, "argv", ["kata-watch", "--root", str(tmp_path / "rec"), "--port", "0"])

    with pytest.raises(SystemExit) as missing_exc:
        runpy.run_module("kata_board", run_name="__main__")
    assert missing_exc.value.code == 2
    assert "board-deps" in capsys.readouterr().err

    three_js = fake_web / "node_modules" / "three" / "build" / "three.module.js"
    three_js.parent.mkdir(parents=True)
    three_js.write_text("", encoding="utf-8")

    def fail_serve(_root: Path, _port: int) -> ThreadingHTTPServer:
        raise OSError(errno.EADDRINUSE, "Address already in use")

    monkeypatch.setattr(board_server, "serve", fail_serve)
    with pytest.raises(SystemExit) as busy_exc:
        board_server.main()
    assert busy_exc.value.code == 2
    assert "--port" in capsys.readouterr().err


def test_a_call_on_values_never_computed_is_shown_without_a_model() -> None:
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    args = {"folder": "model", "uncomputed": ["body", "fit"]}
    events = [
        {"type": "op.started", "time": 1000, "data": {"call": 0, "op": "open", "args": args}},
        {"type": "op.ended", "time": 1010, "data": {"call": 0}},
    ]
    for event in events:
        jsonschema.validate(event, schema)
    script = f"""
import {{ derive, explain }} from {json.dumps((board_server.WEB / "fold.js").as_uri())};
const task = derive("one", new Map([["writer", {json.dumps(events)}]]));
console.log(JSON.stringify({{ model: task.model, said: task.open.map((call) => explain(call).values) }}));
"""
    node = shutil.which("node")
    assert node
    done = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script], check=True, capture_output=True, text=True, timeout=60
    )
    assert json.loads(done.stdout) == {"model": None, "said": ["folder model  uncomputed body, fit"]}
