"""Read-only HTTP server: the board page, session JSON, and the files each status.json references."""

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from kata.board import store

STATIC = Path(__file__).parent / "static"
LOCALHOST = "127.0.0.1"


def _referenced(sid: str, kind: str) -> Path | None:
    """Only the image/model named by the session's status.json is ever served."""
    found = next((s for s in store.sessions() if s["id"] == sid), None)
    if found is None or kind not in ("image", "model") or kind not in found:
        return None
    path = Path(found[kind])
    return path if kind == "model" else store.root() / "sessions" / sid / path.name


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path | None) -> None:
        if path is None or not path.is_file():
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
            return
        ctype = "model/gltf-binary" if path.suffix == ".glb" else mimetypes.guess_type(path.name)[0]
        self._send(path.read_bytes(), ctype or "application/octet-stream")

    def do_GET(self) -> None:
        parts = [unquote(p) for p in urlparse(self.path).path.split("/") if p]
        if parts == ["api", "sessions"]:
            self._send(json.dumps(store.sessions()).encode(), "application/json")
        elif len(parts) == 3 and parts[0] == "file":  # noqa: PLR2004
            self._file(_referenced(parts[1], parts[2]))
        else:
            target = (STATIC / "/".join(parts or ["index.html"])).resolve()
            self._file(target if target.is_relative_to(STATIC) else None)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


def serve() -> None:
    httpd = ThreadingHTTPServer((LOCALHOST, 0), Handler)
    print(f"http://{LOCALHOST}:{httpd.server_port}/", flush=True)  # noqa: T201
    httpd.serve_forever()
