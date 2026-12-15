"""Read-only pane snapshots. Herdr provides no wall-clock timestamps."""

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from kata.board.history import Session

POLL_SECONDS = 3


def parse(output: str, previous: dict[str, Session]) -> dict[str, Session]:
    now = datetime.now(UTC).isoformat()
    panes = {}
    for agent in json.loads(output)["result"]["agents"]:
        sid = agent["pane_id"]
        old = previous.get(sid, {})
        cwd = agent["cwd"]
        pane = {
            "id": sid,
            "agent": agent.get("name") or sid,
            "kind": agent["agent"],
            "task": Path(cwd).name or cwd,
            "cwd": cwd,
            "step": agent.get("terminal_title_stripped") or agent.get("terminal_title"),
            "status": "running" if agent["agent_status"] == "working" else "idle",
            "started": old.get("started", now),
            "updated": old.get("updated", now),
        }
        if pane != old:
            pane["updated"] = now
        panes[sid] = pane
    return panes


def poll(previous: dict[str, Session]) -> dict[str, Session] | None:
    executable = shutil.which("herdr")
    if not executable:
        return None
    try:
        output = subprocess.check_output(  # noqa: S603
            [executable, "agent", "list"], timeout=POLL_SECONDS, stderr=subprocess.DEVNULL
        )
        return parse(output.decode(), previous)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, KeyError):
        return None
