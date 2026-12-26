from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

_VERIFIED = [""]


def _is_writable_dir(path: str | None) -> bool:
    if not path or not Path(path).is_dir():
        return False
    try:
        with tempfile.TemporaryFile(dir=path):
            return True
    except OSError:
        return False


def _cleanup_runtime_dir(path: str, owner_pid: int) -> None:
    if os.getpid() == owner_pid:
        shutil.rmtree(path, ignore_errors=True)


def ensure_runtime_dir() -> None:
    """Ensure Linux `XDG_RUNTIME_DIR` points to a writable directory before Vulkan/Mesa initialization."""
    if sys.platform != "linux":
        return
    current = os.environ.get("XDG_RUNTIME_DIR")
    if current and current == _VERIFIED[0] and Path(current).is_dir():
        return
    if _is_writable_dir(current):
        _VERIFIED[0] = current or ""
        return
    try:
        runtime_dir = tempfile.mkdtemp(prefix="kata-xdg-runtime-")
    except OSError:
        return
    atexit.register(_cleanup_runtime_dir, runtime_dir, os.getpid())
    os.environ["XDG_RUNTIME_DIR"] = runtime_dir
    _VERIFIED[0] = runtime_dir
