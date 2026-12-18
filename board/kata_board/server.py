"""Serves the page, the record's files, and new events as they are written."""

import argparse
import json
import mimetypes
import os
import re
import time
from collections.abc import Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

LAYOUT = "v1"
DEFAULT_ROOT = "~/.local/share/kata-record"
PORT = 8730
POLL_SECONDS = 0.3
WEB = (Path(__file__).parent / "web").resolve()
RECORD = re.compile(
    r"/record/([0-9a-f]{32})/(models/[0-9a-f]{64}\.gltf|data/[0-9a-f]{64}\.bin|images/[0-9a-f]{64}\.\w+)"
)
LOCAL = {"localhost", "127.0.0.1"}
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("model/gltf+json", ".gltf")


def default_root() -> Path:
    return Path(os.environ.get("KATA_RECORD_ROOT") or DEFAULT_ROOT).expanduser()


def parse(line: bytes) -> dict[str, Any] | None:
    """An event, or None for a line that is not one: a damaged record must not hide the others."""
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event if isinstance(event, dict) and isinstance(event.get("data"), dict) else None


def local(host: str) -> bool:
    try:
        return urlsplit(f"//{host}").hostname in LOCAL
    except ValueError:
        return False


def follow(root: Path) -> Iterator[list[dict[str, Any]]]:
    """What each poll finds: whole new events per writer, starting with everything already there."""
    read: dict[Path, int] = {}
    while True:
        found = []
        for path in sorted(root.glob("*/events/*.jsonl")):
            start = read.get(path, 0)
            with path.open("rb") as file:
                file.seek(start)
                text = file.read()
            whole = text.rfind(b"\n") + 1
            if whole:
                read[path] = start + whole
                events = [event for line in text[:whole].splitlines() if (event := parse(line))]
                found.append({"session": path.parts[-3], "writer": path.stem, "events": events})
        yield found
        time.sleep(POLL_SECONDS)


class Handler(BaseHTTPRequestHandler):
    root: Path
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        if not local(self.headers.get("Host", "")):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        path = urlsplit(self.path).path
        if path == "/events":
            self.stream()
        elif match := RECORD.fullmatch(path):
            self.file(self.root / match[1] / match[2], "max-age=31536000, immutable")
        else:
            file = (WEB / path.lstrip("/")).resolve()
            inside = file.is_relative_to(WEB)
            self.file(file / "index.html" if inside and file == WEB else file if inside else None, "no-cache")

    def file(self, path: Path | None, cache: str) -> None:
        if path is None or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        for index, found in enumerate(follow(self.root)):
            # The first batch always goes out, so the page can tell an empty record from a slow one.
            data = json.dumps(found, ensure_ascii=False) if found or not index else ""
            self.wfile.write(f"data: {data}\n\n".encode() if data else b":\n\n")
            self.wfile.flush()

    def handle(self) -> None:
        try:
            super().handle()
        except ConnectionError:
            self.close_connection = True

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Stay quiet: the page shows what matters."""


def serve(root: Path, port: int) -> ThreadingHTTPServer:
    """A bound server. Creating the record directory is what turns recording on for this machine."""
    sessions = root / LAYOUT
    sessions.mkdir(parents=True, exist_ok=True, mode=0o700)
    server = ThreadingHTTPServer(("127.0.0.1", port), type("Bound", (Handler,), {"root": sessions}))
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(prog="kata-watch", description="Watch what agents do with Kata.")
    parser.add_argument("--root", type=Path, default=default_root(), help="record directory (default: %(default)s)")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if not (WEB / "node_modules" / "three" / "build" / "three.module.js").is_file():
        parser.error("three.js is not installed: run `pixi run board-deps` first")
    try:
        server = serve(args.root, args.port)
    except OSError as cause:
        parser.error(f"port {args.port}: {cause.strerror}; another board may be running, or pass --port")
    print(f"http://localhost:{server.server_port}", flush=True)  # noqa: T201
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
