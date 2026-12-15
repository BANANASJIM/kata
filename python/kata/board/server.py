"""Local board, shared read-only Herdr poll and session files."""

import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
from nicegui import app, run, ui
from nicegui.native import find_open_port

from kata.board import herdr, store
from kata.board.history import Session

__all__ = ["STATIC", "app", "serve", "sessions"]

STATIC = Path(__file__).parent / "static"
app.add_static_files("/viewer", STATIC)
panes: dict[str, Session] | None = {}


async def sync() -> None:
    global panes  # noqa: PLW0603
    panes = await run.io_bound(herdr.poll, panes or {})


@app.get("/api/sessions")
def sessions() -> list[Session]:
    reports = {s["id"]: s for s in store.sessions()}
    for sid, pane in (panes or {}).items():
        reports.setdefault(sid, pane.copy())
    for s in reports.values():
        s.setdefault("started", s["updated"])
        s["tracks"] = tracks(s["id"])
        if "model" in s:
            try:
                stat = Path(s["model"]).stat()
            except FileNotFoundError:
                continue
            s["revision"] = stat.st_mtime_ns
            s["updated"] = max(s["updated"], datetime.fromtimestamp(stat.st_mtime, UTC).isoformat())
    return sorted(reports.values(), key=lambda s: (bool(s.get("decision")), s["updated"]), reverse=True)


def tracks(sid: str) -> dict[str, list[int]]:
    result = {}
    for pointer in (store.root() / "sessions" / sid / "revisions").glob("*/latest"):
        latest = json.loads(pointer.read_bytes())["revision"]
        revisions = [int(p.stem) for p in pointer.parent.glob("*.glb") if p.stem.isdecimal()]
        result[pointer.parent.name] = sorted(n for n in revisions if n <= latest)
    return result


@app.get("/revision/{sid}/{track}/{number}")
def revision(sid: str, track: str, number: int) -> FileResponse:
    if sid in {".", ".."} or Path(sid).name != sid or number not in tracks(sid).get(track, []):
        raise HTTPException(404)
    return FileResponse(store.root() / "sessions" / sid / "revisions" / track / f"{number:04}.glb")


@app.get("/file/{sid}/{kind}")
def file(sid: str, kind: str) -> FileResponse:
    session = next((s for s in store.sessions() if s["id"] == sid), None)
    if session:
        if kind == "model" and "model" in session:
            path = Path(session["model"])
        elif kind == "image" and "image" in session:
            path = store.root() / "sessions" / sid / Path(session["image"]).name
        elif any(entry.get("image") == kind for entry in session.get("history", [])):
            path = store.root() / "sessions" / sid / kind
        else:
            raise HTTPException(404)
        if path.is_file():
            return FileResponse(path)
    raise HTTPException(404)


def serve(*, discover: bool = False) -> None:
    from kata.board.page import board  # noqa: PLC0415

    if discover:
        app.timer(herdr.POLL_SECONDS, sync)
    ui.page("/")(board)
    ui.run(host="127.0.0.1", port=find_open_port(), title="Kata · 开发看板", dark=True, reload=False, show=False)
