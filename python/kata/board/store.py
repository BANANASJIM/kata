"""Session directories under the board root: `status.json` plus render history."""

import json
import os
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from kata.board import history

ROOT_ENV = "KATA_BOARD_ROOT"
SESSION_ENV = "KATA_BOARD_SESSION"
DEFAULT_ROOT = "~/.local/share/kata-board"
STATUSES = ("running", "waiting", "done")


def root() -> Path:
    return Path(os.environ.get(ROOT_ENV, DEFAULT_ROOT)).expanduser()


def _atomic(path: Path, write: Any) -> None:  # noqa: ANN401
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "wb") as handle:
        write(handle)
    Path(tmp).replace(path)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "session"


def report(  # noqa: PLR0913
    *,
    id: str | None = None,  # noqa: A002
    agent: str | None = None,
    task: str | None = None,
    status: str | None = None,
    step: str | None = None,
    image: str | Path | None = None,
    model: str | Path | None = None,
    metrics: dict[str, str] | None = None,
    decision: str | None = None,
) -> Path:
    """Create or update a session. Omitted fields keep their previous value; `decision=""` clears it."""
    if status is not None and status not in STATUSES:
        msg = f"status must be one of {STATUSES}"
        raise ValueError(msg)
    sid = id or os.environ.get(SESSION_ENV) or _slug(task or "")
    if Path(sid).name != sid or sid in {".", ".."}:
        msg = "session id must be a single directory name"
        raise ValueError(msg)
    session = root() / "sessions" / sid
    session.mkdir(parents=True, exist_ok=True)
    fields = {"agent": agent, "task": task, "status": status, "step": step, "decision": decision}
    with history.writer(session):
        path = session / history.STATUS_FILE
        current: history.Session = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"status": "running"}
        )
        current.update({k: v for k, v in fields.items() if v is not None}, id=sid)
        if model is not None:
            current.pop("track", None)
            current["model"] = str(Path(model).expanduser().resolve())
        if metrics:
            current["metrics"] = {**current.get("metrics", {}), **metrics}
        _record(session, current, image)
    return session


def _record(session: Path, current: history.Session, image: str | Path | None) -> None:
    timestamp = datetime.now(UTC)
    current["reported_at"] = timestamp.timestamp()
    now = timestamp.isoformat()
    current.setdefault("started", current.get("updated", now))
    current["updated"] = now
    entry: history.Session = {key: current[key] for key in ("updated", "status", "step", "decision") if key in current}
    if image is not None:
        source = Path(image).expanduser()
        name = f"render-{uuid4().hex}{source.suffix.lower()}"
        with source.open("rb") as stream:
            _atomic(session / name, lambda handle: shutil.copyfileobj(stream, handle))
        current["image"] = entry["image"] = name
        entry["label"] = source.name
    history.append(session, entry)
    data = json.dumps(current, ensure_ascii=False, indent=2).encode()
    _atomic(session / history.STATUS_FILE, lambda handle: handle.write(data))


def sessions() -> list[dict[str, Any]]:
    """All sessions, newest update first."""
    found = [history.read(p) for p in (root() / "sessions").glob(f"*/{history.STATUS_FILE}")]
    return sorted(found, key=lambda s: s.get("updated", ""), reverse=True)
