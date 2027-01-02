"""The one place in Python that knows the operating system: where files go and how they get there.

Starting a program, or telling one system from another, belongs here as well. `crates/kata-system` is the same for Rust.
"""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import IO, TYPE_CHECKING

import platformdirs

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_VERIFIED = [""]


def cache_dir() -> Path:
    """Where Kata keeps what it can make again."""
    return platformdirs.user_cache_path("kata", appauthor=False, opinion=False)


@contextmanager
def temporary_folder() -> Iterator[Path]:
    """Give a new folder, removed at the end."""
    # Windows keeps a file that is still open. That error would hide the one that left it open.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        yield Path(folder)


def put(folder: Path, write: Callable[[IO[bytes]], object], name: str | Callable[[Path], str]) -> Path:
    """Write a file under a temporary name first, so that a reader sees all of it or none.

    `name` may instead be made from what was written. A file of that name is then the same file.
    """
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".", suffix=".tmp", delete=False) as handle:
        written = Path(handle.name)
        try:
            write(handle)
            handle.close()
            place = folder / (name if isinstance(name, str) else name(written))
            try:
                written.replace(place)
            except PermissionError:  # Windows does not replace a file that someone reads.
                if isinstance(name, str) or not place.exists():
                    raise
                os.utime(place)
                written.unlink()
        except BaseException:
            handle.close()
            written.unlink(missing_ok=True)
            raise
    return place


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
