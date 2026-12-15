"""Session directories under the board root: `status.json` plus the latest render image."""

import json
import os
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_ENV = "KATA_BOARD_ROOT"
SESSION_ENV = "KATA_BOARD_SESSION"
DEFAULT_ROOT = "~/.local/share/kata-board"
STATUSES = ("running", "waiting", "done")
STATUS_FILE = "status.json"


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
    session = root() / "sessions" / sid
    session.mkdir(parents=True, exist_ok=True)
    path = session / STATUS_FILE
    current: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {"status": "running"}
    new = {"agent": agent, "task": task, "status": status, "step": step, "decision": decision}
    current.update({k: v for k, v in new.items() if v is not None}, id=sid)
    if model is not None:
        current["model"] = str(Path(model).expanduser().resolve())
    if metrics:
        current["metrics"] = {**current.get("metrics", {}), **metrics}
    if image is not None:
        source = Path(image).expanduser()
        name = f"render{source.suffix.lower()}"
        _atomic(session / name, lambda handle: shutil.copyfileobj(source.open("rb"), handle))
        current["image"] = name
    current["updated"] = datetime.now(UTC).isoformat(timespec="seconds")
    _atomic(path, lambda handle: handle.write(json.dumps(current, ensure_ascii=False, indent=2).encode()))
    return session


def sessions() -> list[dict[str, Any]]:
    """All sessions, newest update first."""
    found = [json.loads(p.read_text()) for p in (root() / "sessions").glob(f"*/{STATUS_FILE}")]
    return sorted(found, key=lambda s: s.get("updated", ""), reverse=True)
