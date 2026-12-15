"""Append-only reports and native checkpoints share a session lock."""

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

type Session = dict[str, Any]
LOG = "history.jsonl"
STATUS_FILE = "status.json"


@contextmanager
def writer(session: Path) -> Iterator[None]:
    with (session / ".lock").open("a+b") as lock:
        if sys.platform == "win32":
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def append(session: Path, entry: Session) -> None:
    with (session / LOG).open("ab") as log:
        log.write((json.dumps(entry, ensure_ascii=False) + "\n").encode())


def _normalize(entry: Session) -> Session:
    for field in ("started", "updated"):
        if isinstance(entry.get(field), (float, int)):
            entry[field] = datetime.fromtimestamp(entry[field], UTC).isoformat()
    return entry


def read(path: Path) -> Session:
    status = _normalize(json.loads(path.read_text(encoding="utf-8")))
    log = path.parent / LOG
    if log.exists():
        with log.open("rb") as lines:
            status.setdefault("history", []).extend(
                _normalize(json.loads(line)) for line in lines if line.endswith(b"\n")
            )
        status["history"].sort(key=lambda e: e["updated"])
    return status
