"""The native format: a folder holding the recipe as text and an atomic content-addressed store beside or shared."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import zipfile
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Collection, Iterable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import value
from kata.core.recipe import Recipe, Step, Use, format_json
from kata.core.store import (
    DEFAULT_CACHE_MAX_BYTES,
    Entry,
    LruCache,
    Store,
    entry_bytes,
    file_digest,
    verify_array,
    verify_file,
)
from kata.core.store import refs as store_refs

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

RECIPE = "recipe.json"
ARRAYS = "arrays"
BLOBS = "blobs"
KEPT = "kept"
CACHE = "cache"
_STAMP_HASH_LEN = 16
_SHA256_LEN = 64
_HEX_CHARS = frozenset("0123456789abcdef")
_DEFAULT_GC_MIN_AGE = 3600.0
DEFAULT_DISK_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_DISK_WRITE_MIN_SECONDS = 0.03
_DEFAULT_DISK_PRUNE_GRACE_SECONDS = 60.0
_DEFAULT_DISK_STAMP_MAX_AGE_SECONDS = 7 * 24 * 3600.0
_DISK_PRUNE_INTERVAL = 32
_DISK_PRUNE_TARGET_RATIO = 0.8
_CACHE_DISABLED_VALUES = frozenset({"0", "none", "false", "off", ""})
_SOURCE_SUFFIXES = frozenset({".py", ".json"})
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resolve_cache_dir(*, cache: str | Path | bool | None = "auto") -> Path | None:
    """Resolve `cache` ('auto', folder path, False, or None) to a disk cache directory or None."""
    if cache is False or cache is None:
        return None
    if isinstance(cache, bool):
        message = f"cache must be 'auto', a folder path, False, or None; got {cache!r}"
        raise TypeError(message)
    if cache == "auto":
        env = os.environ.get("KATA_CACHE")
        if env is not None:
            text = env.strip()
            if text.lower() in _CACHE_DISABLED_VALUES:
                return None
            return Path(text).expanduser()
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
        return base / "kata"
    if isinstance(cache, (str, Path)):
        text = str(cache).strip()
        if not text:
            message = "cache path cannot be empty; pass 'auto', a folder path, False, or None"
            raise ValueError(message)
        return Path(cache).expanduser()
    message = f"cache must be 'auto', a folder path, False, or None; got {type(cache).__name__}"
    raise TypeError(message)


def _is_safe_key(key: str) -> bool:
    return bool(key) and "/" not in key and "\\" not in key and key not in (".", "..")


def _native_ext_digest() -> str | None:
    mod = sys.modules.get("kata._kata")
    if mod is not None:
        origin = getattr(mod, "__file__", None)
        if origin is None:
            spec = getattr(mod, "__spec__", None)
            origin = None if spec is None else spec.origin
    else:
        spec = importlib.util.find_spec("kata._kata")
        origin = None if spec is None else spec.origin
    if not origin:
        return None
    path = Path(origin)
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _python_source_digest(root: Path | None = None) -> str:
    base = _PACKAGE_ROOT if root is None else root
    files = [path for path in base.rglob("*") if path.suffix in _SOURCE_SUFFIXES and path.is_file()]
    files.sort(key=lambda path: path.relative_to(base).as_posix())
    hasher = hashlib.sha256()
    for path in files:
        rel = path.relative_to(base).as_posix().encode("utf-8")
        data = path.read_bytes()
        hasher.update(rel)
        hasher.update(b"\0")
        hasher.update(str(len(data)).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(data)
    return hasher.hexdigest()


@functools.cache
def _native_stamp() -> str:
    """Package version paired with native extension and Python source digests so code edits invalidate old caches."""
    version = metadata.version("kata")
    ext_digest = _native_ext_digest()
    py_digest = _python_source_digest()
    combined = hashlib.sha256(f"ext={ext_digest or ''}\npy={py_digest}".encode()).hexdigest()
    return f"{version}+{combined}"


def _stamp_hash(stamp: str | None = None) -> str:
    raw = _native_stamp() if stamp is None else stamp
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:_STAMP_HASH_LEN]


def _parse_sha256(text: str, source: Path) -> str:
    sha = text.strip()
    if len(sha) != _SHA256_LEN or not all(ch in _HEX_CHARS for ch in sha):
        message = f"corrupt store ref {source.name}: expected {_SHA256_LEN}-character hex SHA-256"
        raise ValueError(message)
    return sha


def _read_ref(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as err:
        message = f"corrupt store ref {path.name}: {err}"
        raise ValueError(message) from err
    return _parse_sha256(text, path)


def _touch(path: Path) -> bool:
    """Refresh mtime to protect an existing file from concurrent GC; return False if missing."""
    try:
        os.utime(path, None)
    except FileNotFoundError:
        return False
    return True


def _write_atomic_text(path: Path, text: str) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
        tmp_path.replace(path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _publish_array(arrays_dir: Path, sha: str, array: NDArray[Any]) -> None:
    dest = arrays_dir / f"{sha}.npy"
    if _touch(dest):
        return
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{sha[:12]}.",
            suffix=".tmp",
            dir=arrays_dir,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            np.save(handle, array)
            handle.flush()
        tmp_path.replace(dest)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _copy_blob_atomic(source: Path, dest: Path) -> None:
    if _touch(dest):
        return
    tmp_path: Path | None = None
    try:
        with (
            source.open("rb") as src,
            tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".blob.",
                suffix=".tmp",
                dir=dest.parent,
                delete=False,
            ) as dst,
        ):
            tmp_path = Path(dst.name)
            shutil.copyfileobj(src, dst)
            dst.flush()
        tmp_path.replace(dest)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _write_blob_atomic(blobs_dir: Path, entry: Entry) -> str:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".blob.",
            suffix=".tmp",
            dir=blobs_dir,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            value.save(handle, entry.outputs, entry.report)
            handle.flush()
        blob_sha = file_digest(tmp_path)
        dest = blobs_dir / f"{blob_sha}.npz"
        try:
            tmp_path.replace(dest)
        except PermissionError:
            if not _touch(dest):
                raise
            tmp_path.unlink(missing_ok=True)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return blob_sha


def _publish_ref(refs_dir: Path, fingerprint: str, blob_sha: str) -> None:
    dest = refs_dir / f"{fingerprint}.ref"
    try:
        if dest.read_text(encoding="utf-8") == blob_sha and _touch(dest):
            return
    except OSError:
        pass
    _write_atomic_text(dest, blob_sha)


class _LazyCache(MutableMapping[str, Entry]):
    """On-demand disk cache with bounded LRU in-memory residency and verified disk reload."""

    def __init__(
        self,
        refs: dict[str, tuple[str, Path]],
        loaded: Mapping[str, Entry] | None = None,
        *,
        max_bytes: int | None = DEFAULT_CACHE_MAX_BYTES,
        max_entries: int | None = None,
        strict: bool = True,
    ) -> None:
        self._max_bytes = max_bytes
        self._max_entries = max_entries
        self._strict = strict
        self._loaded: OrderedDict[str, tuple[Entry, int]] = OrderedDict()
        self._total_bytes = 0
        self._refs: dict[str, tuple[str, Path]] = dict(refs)
        if loaded is not None:
            for key, entry in loaded.items():
                self._put_loaded(key, entry)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def _put_loaded(self, key: str, entry: Entry) -> None:
        size = entry_bytes(entry)
        if key in self._loaded:
            _, old_size = self._loaded[key]
            self._total_bytes -= old_size
        self._loaded[key] = (entry, size)
        self._loaded.move_to_end(key)
        self._total_bytes += size
        self._evict_clean(keep=key)

    def _evict_clean(self, *, keep: str) -> None:
        if (self._max_bytes is None or self._total_bytes <= self._max_bytes) and (
            self._max_entries is None or len(self._loaded) <= self._max_entries
        ):
            return
        # Only evict disk-backed entries so unsaved in-memory entries are never silently dropped.
        evictable = [k for k in self._loaded if k != keep and k in self._refs]
        for victim in evictable:
            if (self._max_bytes is None or self._total_bytes <= self._max_bytes) and (
                self._max_entries is None or len(self._loaded) <= self._max_entries
            ):
                break
            _, evicted_size = self._loaded.pop(victim)
            self._total_bytes -= evicted_size

    @classmethod
    def from_folder(
        cls,
        refs_dir: Path,
        blobs_dir: Path,
        *,
        max_bytes: int | None = DEFAULT_CACHE_MAX_BYTES,
        max_entries: int | None = None,
    ) -> _LazyCache:
        if not refs_dir.is_dir():
            return cls({}, max_bytes=max_bytes, max_entries=max_entries)
        refs: dict[str, tuple[str, Path]] = {}
        for ref_file in refs_dir.glob("*.ref"):
            try:
                blob_sha = _read_ref(ref_file)
            except FileNotFoundError:
                continue
            refs[ref_file.stem] = (blob_sha, blobs_dir / f"{blob_sha}.npz")
        return cls(refs, max_bytes=max_bytes, max_entries=max_entries)

    def _live_ref_keys(self) -> tuple[str, ...]:
        live: list[str] = []
        stale: list[str] = []
        for key, (_, blob_path) in self._refs.items():
            if key in self._loaded:
                continue
            if blob_path.exists():
                live.append(key)
            else:
                stale.append(key)
        for key in stale:
            del self._refs[key]
        return tuple(live)

    def __contains__(self, key: object) -> bool:
        if key in self._loaded:
            return True
        if not isinstance(key, str):
            return False
        item = self._refs.get(key)
        if item is None:
            return False
        if item[1].exists():
            return True
        del self._refs[key]
        return False

    def __getitem__(self, key: str) -> Entry:
        if key in self._loaded:
            entry, _ = self._loaded[key]
            self._loaded.move_to_end(key)
            return entry
        item = self._refs.get(key)
        if item is None:
            raise KeyError(key)
        blob_sha, blob_path = item
        try:
            verify_file(blob_path, blob_sha)
            entry = Entry(*value.load(blob_path))
        except FileNotFoundError as err:
            self._refs.pop(key, None)
            raise KeyError(key) from err
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as err:
            if self._strict:
                raise
            self._refs.pop(key, None)
            raise KeyError(key) from err
        self._put_loaded(key, entry)
        return entry

    def __setitem__(self, key: str, item: Entry) -> None:
        self._refs.pop(key, None)
        self._put_loaded(key, item)

    def __delitem__(self, key: str) -> None:
        removed_loaded = key in self._loaded
        if removed_loaded:
            _, old_size = self._loaded.pop(key)
            self._total_bytes -= old_size
        ref = self._refs.pop(key, None)
        if not removed_loaded and (ref is None or not ref[1].exists()):
            raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(tuple(self._loaded) + self._live_ref_keys())

    def __len__(self) -> int:
        return len(self._loaded) + len(self._live_ref_keys())

    def source_blob(self, key: str) -> tuple[str, Path] | None:
        """Disk `(sha256, path)` for `key` if backed on disk and verified against its SHA-256 digest."""
        item = self._refs.get(key)
        if item is None:
            return None
        blob_sha, blob_path = item
        try:
            verify_file(blob_path, blob_sha)
        except FileNotFoundError:
            self._refs.pop(key, None)
            return None
        except (OSError, ValueError):
            if self._strict:
                raise
            self._refs.pop(key, None)
            return None
        return blob_sha, blob_path

    def subset(self, keys: Collection[str]) -> _LazyCache:
        """A lazy view restricted to `keys`, without loading unread files."""
        wanted = set(keys)
        live_refs = {k: v for k, v in self._refs.items() if k in wanted and (k in self._loaded or v[1].exists())}
        loaded = {k: entry for k, (entry, _) in self._loaded.items() if k in wanted}
        return _LazyCache(
            live_refs,
            loaded,
            max_bytes=self._max_bytes,
            max_entries=self._max_entries,
            strict=self._strict,
        )


def read_kept(root: Path, names: Collection[str]) -> dict[str, Entry]:
    """The kept values under these names that the folder holds, each checked by SHA-256."""
    kept: dict[str, Entry] = {}
    for name in sorted(names):
        with contextlib.suppress(FileNotFoundError):
            blob_sha = _read_ref(root / KEPT / f"{name}.ref")
            blob = root / BLOBS / f"{blob_sha}.npz"
            verify_file(blob, blob_sha)
            kept[name] = Entry(*value.load(blob))
    return kept


class DiskCache(MutableMapping[str, Entry]):
    """Persistent content-addressed disk cache backed by `<root>/blobs/` and `<root>/cache/<stamp>/`.

    Uses O(1) direct `<fp>.ref` lookups (no startup scan), a bounded RAM LRU, atomic write-through only for steps
    that ran at least `min_write_seconds` (30 ms default), and lazy soft-cap disk pruning. Strictly cache-only:
    never touches `arrays/` or `kept/`, and corrupt or missing disk files degrade to cache misses.
    """

    def __init__(  # noqa: PLR0913
        self,
        root: str | Path,
        *,
        max_ram_bytes: int | None = DEFAULT_CACHE_MAX_BYTES,
        max_ram_entries: int | None = None,
        max_disk_bytes: int | None = DEFAULT_DISK_CACHE_MAX_BYTES,
        min_write_seconds: float = DEFAULT_DISK_WRITE_MIN_SECONDS,
        prune_grace_seconds: float = _DEFAULT_DISK_PRUNE_GRACE_SECONDS,
        stamp_max_age_seconds: float = _DEFAULT_DISK_STAMP_MAX_AGE_SECONDS,
    ) -> None:
        self._root = Path(root)
        self._ram = LruCache(max_bytes=max_ram_bytes, max_entries=max_ram_entries)
        self._max_disk_bytes = max_disk_bytes
        self._min_write_seconds = min_write_seconds
        self._prune_grace_seconds = prune_grace_seconds
        self._stamp_max_age_seconds = stamp_max_age_seconds
        self._disk_backed: set[str] = set()
        self._writes = 0
        self._written_bytes = 0
        self._lock = threading.RLock()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def _blobs_dir(self) -> Path:
        return self._root / BLOBS

    @property
    def _refs_dir(self) -> Path:
        return self._root / CACHE / _stamp_hash()

    def _lookup_disk(self, key: str) -> tuple[str, Path] | None:
        if not _is_safe_key(key):
            return None
        ref_path = self._refs_dir / f"{key}.ref"
        try:
            blob_sha = _read_ref(ref_path)
        except (OSError, ValueError):
            return None
        blob_path = self._blobs_dir / f"{blob_sha}.npz"
        if not blob_path.is_file():
            return None
        return blob_sha, blob_path

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        with self._lock:
            if key in self._ram:
                return True
        return self._lookup_disk(key) is not None

    def __getitem__(self, key: str) -> Entry:
        with self._lock:
            if key in self._ram:
                return self._ram[key]
        found = self._lookup_disk(key)
        if found is None:
            raise KeyError(key)
        blob_sha, blob_path = found
        try:
            verify_file(blob_path, blob_sha)
            entry = Entry(*value.load(blob_path))
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as err:
            raise KeyError(key) from err
        with contextlib.suppress(OSError):
            _touch(self._refs_dir / f"{key}.ref")
            _touch(blob_path)
        with self._lock:
            self._ram[key] = entry
            self._disk_backed.add(key)
        return entry

    def record(self, key: str, item: Entry, elapsed_s: float | None = None) -> None:
        """Store `item` in RAM LRU and write through atomically to disk when `elapsed_s` meets the threshold."""
        with self._lock:
            self._ram[key] = item
            if elapsed_s is not None and elapsed_s < self._min_write_seconds:
                self._disk_backed.discard(key)
                return
        if not _is_safe_key(key):
            return
        blobs_dir = self._blobs_dir
        refs_dir = self._refs_dir
        try:
            blobs_dir.mkdir(parents=True, exist_ok=True)
            refs_dir.mkdir(parents=True, exist_ok=True)
            blob_sha = _write_blob_atomic(blobs_dir, item)
            _publish_ref(refs_dir, key, blob_sha)
            blob_size = (blobs_dir / f"{blob_sha}.npz").stat().st_size
        except (OSError, TypeError, ValueError):
            return
        should_prune = False
        with self._lock:
            self._disk_backed.add(key)
            self._writes += 1
            self._written_bytes += blob_size
            if self._max_disk_bytes is not None and (
                self._writes % _DISK_PRUNE_INTERVAL == 0 or self._written_bytes >= max(1, self._max_disk_bytes // 2)
            ):
                self._written_bytes = 0
                should_prune = True
        if should_prune:
            self._prune_disk()

    def __setitem__(self, key: str, item: Entry) -> None:
        self.record(key, item, elapsed_s=None)

    def __delitem__(self, key: str) -> None:
        removed = False
        with self._lock:
            if key in self._ram:
                del self._ram[key]
                removed = True
            self._disk_backed.discard(key)
        if _is_safe_key(key):
            ref_path = self._refs_dir / f"{key}.ref"
            try:
                ref_path.unlink()
                removed = True
            except FileNotFoundError:
                pass
        if not removed:
            raise KeyError(key)

    def _disk_keys(self) -> list[str]:
        refs_dir = self._refs_dir
        if not refs_dir.is_dir():
            return []
        return [ref_file.stem for ref_file in refs_dir.glob("*.ref") if self._lookup_disk(ref_file.stem) is not None]

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            ram_keys = list(self._ram)
        seen = set(ram_keys)
        return iter([*ram_keys, *(key for key in self._disk_keys() if key not in seen)])

    def __len__(self) -> int:
        with self._lock:
            ram_keys = set(self._ram)
        return len(ram_keys | set(self._disk_keys()))

    def source_blob(self, key: str) -> tuple[str, Path] | None:
        """Verified `(sha256, path)` for a disk-backed cache entry, or None."""
        with self._lock:
            if key in self._ram and key not in self._disk_backed:
                return None
        found = self._lookup_disk(key)
        if found is None:
            return None
        blob_sha, blob_path = found
        try:
            verify_file(blob_path, blob_sha)
        except (OSError, ValueError):
            return None
        return blob_sha, blob_path

    def subset(self, keys: Collection[str]) -> _LazyCache:
        """A lazy view restricted to `keys`, without decoding unread disk blobs."""
        refs: dict[str, tuple[str, Path]] = {}
        loaded: dict[str, Entry] = {}
        with self._lock:
            for key in keys:
                if key in self._ram:
                    loaded[key] = self._ram[key]
                    if key in self._disk_backed and (disk := self._lookup_disk(key)) is not None:
                        refs[key] = disk
                elif (disk := self._lookup_disk(key)) is not None:
                    refs[key] = disk
        return _LazyCache(
            refs,
            loaded,
            max_bytes=self._ram.max_bytes,
            max_entries=self._ram.max_entries,
            strict=False,
        )

    @staticmethod
    def _blob_sizes(blobs_dir: Path) -> tuple[dict[str, int], int]:
        sizes: dict[str, int] = {}
        total = 0
        for blob_file in blobs_dir.glob("*.npz"):
            with contextlib.suppress(OSError):
                size = blob_file.stat().st_size
                sizes[blob_file.stem] = size
                total += size
        return sizes, total

    def _prune_disk(self) -> None:
        """Lazily prune expired stamps, oldest refs over the soft byte cap, and unreferenced blobs."""
        if self._max_disk_bytes is None:
            return
        with contextlib.suppress(OSError):
            now = time.time()
            grace = self._prune_grace_seconds
            cutoff = now - grace
            stats = _GcStats()
            cache_dir = self._root / CACHE
            blobs_dir = self._blobs_dir
            current = _stamp_hash()
            _sweep_tmp(cache_dir / current, cutoff, grace, stats)
            _sweep_tmp(blobs_dir, cutoff, grace, stats)
            if not blobs_dir.is_dir():
                return
            blob_sizes, total_bytes = self._blob_sizes(blobs_dir)
            if total_bytes > self._max_disk_bytes:
                _prune_cache(cache_dir, None, cutoff, grace, stats)
                _prune_blobs(blobs_dir, _referenced_blobs(self._root), cutoff, grace, stats)
                blob_sizes, total_bytes = self._blob_sizes(blobs_dir)
                if total_bytes > self._max_disk_bytes:
                    self._evict_oldest_refs(cache_dir, current, blob_sizes, total_bytes, cutoff)
            else:
                stamp_age = max(grace, self._stamp_max_age_seconds)
                _prune_cache(cache_dir, None, now - stamp_age, stamp_age, stats)
            _prune_blobs(blobs_dir, _referenced_blobs(self._root), cutoff, grace, stats)

    @staticmethod
    def _scan_cache_refs(cache_dir: Path, current: str) -> tuple[dict[str, int], list[tuple[float, Path, str]]]:
        ref_counts: dict[str, int] = {}
        current_refs: list[tuple[float, Path, str]] = []
        if not cache_dir.is_dir():
            return ref_counts, current_refs
        for stamp_dir in cache_dir.iterdir():
            if not stamp_dir.is_dir():
                continue
            for ref_file in stamp_dir.glob("*.ref"):
                try:
                    blob_sha = _read_ref(ref_file)
                    mtime = ref_file.stat().st_mtime
                except (OSError, ValueError):
                    continue
                ref_counts[blob_sha] = ref_counts.get(blob_sha, 0) + 1
                if stamp_dir.name == current:
                    current_refs.append((mtime, ref_file, blob_sha))
        current_refs.sort(key=lambda item: item[0])
        return ref_counts, current_refs

    def _evict_oldest_refs(
        self,
        cache_dir: Path,
        current: str,
        blob_sizes: Mapping[str, int],
        total_bytes: int,
        cutoff: float,
    ) -> None:
        if self._max_disk_bytes is None:
            return
        grace = self._prune_grace_seconds
        target = int(self._max_disk_bytes * _DISK_PRUNE_TARGET_RATIO)
        ref_counts, current_refs = self._scan_cache_refs(cache_dir, current)
        remaining = total_bytes
        for mtime, ref_file, blob_sha in current_refs:
            if remaining <= target:
                break
            if grace > 0.0 and mtime > cutoff:
                continue
            try:
                ref_file.unlink()
            except FileNotFoundError:
                continue
            with self._lock:
                self._disk_backed.discard(ref_file.stem)
            ref_counts[blob_sha] = ref_counts.get(blob_sha, 1) - 1
            if ref_counts[blob_sha] <= 0:
                remaining -= blob_sizes.get(blob_sha, 0)


class _LayeredCache(MutableMapping[str, Entry]):
    """Read-through cache over `primary` then `secondary`, writing new entries to `secondary` when writable."""

    def __init__(
        self,
        primary: MutableMapping[str, Entry],
        secondary: MutableMapping[str, Entry],
        *,
        writable: bool = True,
    ) -> None:
        self._primary = primary
        self._secondary = secondary
        self._writable = writable

    def __contains__(self, key: object) -> bool:
        return key in self._primary or key in self._secondary

    def __getitem__(self, key: str) -> Entry:
        try:
            return self._primary[key]
        except KeyError:
            return self._secondary[key]

    def record(self, key: str, item: Entry, elapsed_s: float | None = None) -> None:
        if not self._writable:
            message = "cannot write to a read-only layered cache"
            raise TypeError(message)
        rec = getattr(self._secondary, "record", None)
        if callable(rec):
            rec(key, item, elapsed_s)
        else:
            self._secondary[key] = item
        if key in self._primary and self._primary is not self._secondary:
            with contextlib.suppress(KeyError):
                del self._primary[key]

    def __setitem__(self, key: str, item: Entry) -> None:
        self.record(key, item, elapsed_s=None)

    def __delitem__(self, key: str) -> None:
        if not self._writable:
            message = "cannot delete from a read-only layered cache"
            raise TypeError(message)
        removed = False
        for layer in (self._primary, self._secondary):
            if key in layer:
                del layer[key]
                removed = True
        if not removed:
            raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        seen = set(self._primary)
        return iter([*seen, *(key for key in self._secondary if key not in seen)])

    def __len__(self) -> int:
        return len(set(self._primary) | set(self._secondary))

    def source_blob(self, key: str) -> tuple[str, Path] | None:
        for layer in (self._primary, self._secondary):
            getter = getattr(layer, "source_blob", None)
            if callable(getter):
                found: tuple[str, Path] | None = getter(key)
                if found is not None:
                    return found
        return None

    def subset(self, keys: Collection[str]) -> MutableMapping[str, Entry]:
        primary_sub = filter_cache(self._primary, keys)
        secondary_sub = filter_cache(self._secondary, keys)
        if not primary_sub:
            return secondary_sub
        if not secondary_sub:
            return primary_sub
        return _LayeredCache(primary_sub, secondary_sub, writable=False)


def layer_cache(
    primary: MutableMapping[str, Entry],
    secondary: MutableMapping[str, Entry],
) -> MutableMapping[str, Entry]:
    """Read `primary` then `secondary`, writing new entries into `secondary`."""
    return _LayeredCache(primary, secondary, writable=True)


def read_only_cache(
    primary: MutableMapping[str, Entry],
    secondary: MutableMapping[str, Entry],
) -> MutableMapping[str, Entry]:
    """Read-only layered view over `primary` then `secondary`."""
    return _LayeredCache(primary, secondary, writable=False)


def filter_cache(cache: MutableMapping[str, Entry], keys: Collection[str]) -> MutableMapping[str, Entry]:
    """Restrict a cache mapping to `keys` without forcing lazy disk entries to load."""
    subset = getattr(cache, "subset", None)
    if callable(subset):
        result: MutableMapping[str, Entry] = subset(keys)
        return result
    wanted = set(keys)
    filtered = {k: v for k, v in cache.items() if k in wanted}
    if isinstance(cache, LruCache):
        return LruCache(filtered, max_bytes=cache.max_bytes, max_entries=cache.max_entries)
    return filtered


def _write_one_entry(refs_dir: Path, blobs_dir: Path, entries: Mapping[str, Entry], fingerprint: str) -> None:
    getter = getattr(entries, "source_blob", None)
    source: tuple[str, Path] | None = getter(fingerprint) if callable(getter) else None
    if source is not None:
        blob_sha, source_path = source
        try:
            _copy_blob_atomic(source_path, blobs_dir / f"{blob_sha}.npz")
        except FileNotFoundError:
            return
    else:
        try:
            entry = entries[fingerprint]
        except KeyError:
            if isinstance(entries, (_LazyCache, DiskCache, _LayeredCache)):
                return
            raise
        blob_sha = _write_blob_atomic(blobs_dir, entry)
    _publish_ref(refs_dir, fingerprint, blob_sha)


def _write_entries(refs_dir: Path, blobs_dir: Path, entries: Mapping[str, Entry]) -> None:
    if not entries:
        return
    blobs_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)
    for fingerprint in entries:
        _write_one_entry(refs_dir, blobs_dir, entries, fingerprint)


def filter_arrays(arrays: Mapping[str, NDArray[Any]], recipe: Recipe) -> dict[str, NDArray[Any]]:
    """Restrict store arrays to digests referenced by `recipe`."""
    wanted = set(_recipe_array_refs(recipe))
    return {sha: array for sha, array in arrays.items() if sha in wanted}


def _recipe_array_refs(recipe: Recipe) -> list[str]:
    targets: list[Any] = []
    for item in recipe.entries:
        targets.append(item.parameters)
        if isinstance(item, Use):
            targets.append(item.changes)
    return store_refs(targets)


def _load_array(file: Path) -> NDArray[Any]:
    array: NDArray[Any] = np.load(file, allow_pickle=False)
    verify_array(file.stem, array)
    if array.flags.writeable:
        array.flags.writeable = False
    return array


def write(folder: Path, recipe: Recipe, store: Store, *, store_dir: Path | None = None) -> None:
    """Save a character atomically. Publishes arrays, blobs, and refs strictly before `recipe.json`."""
    recipe_text = format_json(recipe.to_json())
    root = folder if store_dir is None else store_dir
    folder.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    live_arrays = filter_arrays(store.arrays, recipe)
    if live_arrays:
        arrays_dir = root / ARRAYS
        arrays_dir.mkdir(exist_ok=True)
        for sha, array in live_arrays.items():
            _publish_array(arrays_dir, sha, array)
    blobs_dir = root / BLOBS
    _write_entries(root / KEPT, blobs_dir, store.kept)
    _write_entries(root / CACHE / _stamp_hash(), blobs_dir, store.cache)
    _write_atomic_text(folder / RECIPE, recipe_text)


def read(folder: Path, *, store_dir: Path | None = None) -> tuple[Recipe, Store]:
    """Open a saved character, but for its kept values. Cache entries of another Kata build stamp are left unread."""
    root = folder if store_dir is None else store_dir
    recipe = Recipe.from_json(json.loads((folder / RECIPE).read_text(encoding="utf-8")))
    arrays_dir = root / ARRAYS
    arrays: dict[str, NDArray[Any]] = {}
    if arrays_dir.is_dir():
        for sha in _recipe_array_refs(recipe):
            file = arrays_dir / f"{sha}.npy"
            if file.is_file():
                arrays[sha] = _load_array(file)
    return recipe, Store(arrays, cache=_LazyCache.from_folder(root / CACHE / _stamp_hash(), root / BLOBS))


class _StepGraph:
    """Fingerprint reachability over a `Step`-only recipe, matching `Evaluation.reachable_fingerprints`."""

    def __init__(self, steps: tuple[Step, ...]) -> None:
        self.steps = steps
        self.index = {step.id: idx for idx, step in enumerate(steps)}
        self.writers: dict[str, list[int]] = {}
        self.live_sensitive: list[bool] = []
        self.first_live_writer: dict[str, int] = {}
        for idx, step in enumerate(steps):
            for slot in step.writes.values():
                self.writers.setdefault(slot, []).append(idx)
            has_seq_live = any(kind == "live" for entries in step.sequences.values() for kind, _ in entries)
            sensitive = (
                False
                if step.freeze
                else bool(step.live)
                or has_seq_live
                or any(slot in self.first_live_writer for slot in step.previous.values())
            )
            self.live_sensitive.append(sensitive)
            if sensitive:
                for slot in step.writes.values():
                    self.first_live_writer.setdefault(slot, idx)
        self._memo: dict[tuple[int, int], tuple[str, tuple[tuple[int, int], ...]]] = {}

    def _writer(self, slot: str, cut: int) -> int | None:
        writers = self.writers.get(slot, [])
        count = bisect_right(writers, cut)
        return writers[count - 1] if count else None

    def _resolve_read(self, slot: str, cut: int, horizon: int) -> tuple[int, int, str] | None:
        writer = self._writer(slot, cut)
        if writer is None:
            return None
        first_live = self.first_live_writer.get(slot)
        seen = horizon if first_live is not None and first_live <= writer else writer
        step_horizon = seen if self.live_sensitive[writer] else writer
        output = next(name for name, path in self.steps[writer].writes.items() if path == slot)
        return writer, step_horizon, output

    def _wanted_reads(self, idx: int, horizon: int) -> dict[str, tuple[str, int, int]] | None:
        step = self.steps[idx]
        wanted: dict[str, tuple[str, int, int]] = {
            name: (slot, idx - 1, horizon) for name, slot in step.previous.items()
        }
        for name, (slot, at) in step.at.items():
            if at is not None and at not in self.index:
                return None
            cut = idx - 1 if at is None else self.index[at]
            wanted[name] = (slot, cut, cut)
        wanted |= {name: (slot, horizon, horizon) for name, slot in step.live.items()}
        for name, entries in step.sequences.items():
            for pos, (kind, target) in enumerate(entries):
                rkey = f"{name}[{pos}]"
                if kind == "at":
                    slot, at = target
                    if at is not None and at not in self.index:
                        return None
                    cut = idx - 1 if at is None else self.index[at]
                    wanted[rkey] = (slot, cut, cut)
                elif kind == "live":
                    wanted[rkey] = (target, horizon, horizon)
        return wanted

    def _compute_reads(
        self,
        wanted: Mapping[str, tuple[str, int, int]],
        active: set[tuple[int, int]],
    ) -> tuple[dict[str, str], tuple[tuple[int, int], ...]] | None:
        reads_fp: dict[str, str] = {}
        children: list[tuple[int, int]] = []
        for name, (slot, cut, seen) in wanted.items():
            resolved = self._resolve_read(slot, cut, seen)
            if resolved is None:
                return None
            child_idx, child_horizon, output = resolved
            child_key = (child_idx, child_horizon)
            child_fp = self._fingerprint(child_key, active)
            if child_fp is None:
                return None
            reads_fp[name] = f"{child_fp}:{output}"
            children.append(child_key)
        return reads_fp, tuple(children)

    def _fingerprint(self, key: tuple[int, int], active: set[tuple[int, int]]) -> str | None:
        if key in self._memo:
            return self._memo[key][0]
        idx, horizon = key
        step = self.steps[idx]
        if step.freeze:
            self._memo[key] = (step.freeze, ())
            return step.freeze
        if key in active or (wanted := self._wanted_reads(idx, horizon)) is None:
            return None
        active.add(key)
        try:
            computed = self._compute_reads(wanted, active)
        finally:
            active.discard(key)
        if computed is None:
            return None
        reads_fp, children = computed
        described: list[Any] = [step.algorithm, step.version, step.sha256, step.parameters, reads_fp]
        if step.sequences:
            described.append(
                {
                    name: [
                        target if kind == "asset" else f"{name}[{pos}]" for pos, (kind, target) in enumerate(entries)
                    ]
                    for name, entries in step.sequences.items()
                }
            )
        fp = hashlib.sha256(json.dumps(described, sort_keys=True).encode()).hexdigest()
        self._memo[key] = (fp, children)
        return fp

    def reachable(self) -> set[str] | None:
        last = len(self.steps) - 1
        todo: list[tuple[int, int]] = []
        for slot in self.writers:
            resolved = self._resolve_read(slot, last, last)
            if resolved is None:
                return None
            root_key = (resolved[0], resolved[1])
            if self._fingerprint(root_key, set()) is None:
                return None
            todo.append(root_key)
        seen: set[tuple[int, int]] = set()
        fps: set[str] = set()
        while todo:
            node = todo.pop()
            if node in seen:
                continue
            seen.add(node)
            fp, children = self._memo[node]
            fps.add(fp)
            todo.extend(children)
        return fps


def _root_steps(
    recipe: Recipe, root: Path, expand_recipe: Callable[[Recipe], tuple[Step, ...]] | None
) -> tuple[Step, ...]:
    if expand_recipe is not None:
        return expand_recipe(recipe)
    if any(isinstance(item, Use) for item in recipe.entries):
        message = f"gc root {root} contains shared-recipe Use entries; pass library=... to expand them"
        raise ValueError(message)
    return tuple(item for item in recipe.entries if isinstance(item, Step))


@dataclass
class _GcStats:
    removed_cache_refs: int = 0
    removed_kept_refs: int = 0
    removed_blobs: int = 0
    removed_arrays: int = 0
    removed_stamps: int = 0
    freed_bytes: int = 0
    skipped_recent: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "removed_cache_refs": self.removed_cache_refs,
            "removed_kept_refs": self.removed_kept_refs,
            "removed_blobs": self.removed_blobs,
            "removed_arrays": self.removed_arrays,
            "removed_stamps": self.removed_stamps,
            "freed_bytes": self.freed_bytes,
            "skipped_recent": self.skipped_recent,
        }


def _resolve_gc_roots(
    store_root: Path,
    roots: Iterable[str | Path] | None,
    *,
    require_roots: bool,
) -> list[Path] | None:
    if roots is not None:
        if isinstance(roots, (str, Path)):
            message = "roots must be an iterable of character folder paths, not a single path"
            raise TypeError(message)
        resolved = [Path(root) for root in roots]
        for root in resolved:
            if not (root / RECIPE).is_file():
                message = f"gc root {root} does not contain {RECIPE}"
                raise ValueError(message)
        return resolved
    if (store_root / RECIPE).is_file():
        return [store_root]
    if require_roots:
        message = "include_arrays and include_kept require explicit roots covering all characters sharing this store"
        raise ValueError(message)
    return None


def _scan_gc_roots(
    root_paths: list[Path] | None,
    *,
    expand_recipe: Callable[[Recipe], tuple[Step, ...]] | None = None,
) -> tuple[set[str] | None, set[str], set[str]]:
    """The fingerprints, frozen values and large parameters in use; the fingerprints are None when not known."""
    live_arrays: set[str] = set()
    live_kept: set[str] = set()
    if root_paths is None:
        return None, live_kept, live_arrays
    live_fps: set[str] | None = set()
    for root in root_paths:
        recipe = Recipe.from_json(json.loads((root / RECIPE).read_text(encoding="utf-8")))
        live_arrays.update(_recipe_array_refs(recipe))
        steps = _root_steps(recipe, root, expand_recipe)
        live_kept.update(step.freeze for step in steps if step.freeze)
        fps = _StepGraph(steps).reachable()
        live_fps = None if live_fps is None or fps is None else live_fps | fps
    return live_fps, live_kept, live_arrays


def _try_remove_file(path: Path, cutoff: float, min_age_seconds: float, stats: _GcStats) -> bool:
    try:
        st = path.stat()
    except FileNotFoundError:
        return False
    if min_age_seconds > 0.0 and st.st_mtime > cutoff:
        stats.skipped_recent += 1
        return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    stats.freed_bytes += st.st_size
    return True


def _sweep_tmp(directory: Path, cutoff: float, min_age_seconds: float, stats: _GcStats) -> None:
    if not directory.is_dir():
        return
    try:
        items = list(directory.iterdir())
    except FileNotFoundError:
        return
    for item in items:
        if item.is_file() and item.suffix == ".tmp":
            _try_remove_file(item, cutoff, min_age_seconds, stats)


def _try_rmdir_stale_stamp(
    stamp_dir: Path,
    dir_mtime: float,
    cutoff: float,
    min_age_seconds: float,
    stats: _GcStats,
) -> None:
    try:
        if any(stamp_dir.iterdir()):
            return
    except FileNotFoundError:
        return
    if min_age_seconds > 0.0 and dir_mtime > cutoff:
        stats.skipped_recent += 1
        return
    try:
        stamp_dir.rmdir()
    except OSError:
        return
    stats.removed_stamps += 1


def _prune_stale_stamp(stamp_dir: Path, cutoff: float, min_age_seconds: float, stats: _GcStats) -> None:
    try:
        dir_mtime = stamp_dir.stat().st_mtime
        items = list(stamp_dir.iterdir())
    except FileNotFoundError:
        return
    for item in items:
        if not item.is_file():
            continue
        if item.suffix == ".ref":
            if _try_remove_file(item, cutoff, min_age_seconds, stats):
                stats.removed_cache_refs += 1
        elif item.suffix == ".tmp":
            _try_remove_file(item, cutoff, min_age_seconds, stats)
    _try_rmdir_stale_stamp(stamp_dir, dir_mtime, cutoff, min_age_seconds, stats)


def _prune_cache(
    cache_dir: Path,
    live_fps: set[str] | None,
    cutoff: float,
    min_age_seconds: float,
    stats: _GcStats,
) -> None:
    if not cache_dir.is_dir():
        return
    current = _stamp_hash()
    for stamp_dir in sorted(cache_dir.iterdir()):
        if not stamp_dir.is_dir():
            continue
        if stamp_dir.name != current:
            _prune_stale_stamp(stamp_dir, cutoff, min_age_seconds, stats)
        else:
            _sweep_tmp(stamp_dir, cutoff, min_age_seconds, stats)
            if live_fps is not None:
                for ref_file in stamp_dir.glob("*.ref"):
                    if ref_file.stem not in live_fps and _try_remove_file(ref_file, cutoff, min_age_seconds, stats):
                        stats.removed_cache_refs += 1


def _prune_kept(
    kept_dir: Path,
    live_kept: set[str],
    cutoff: float,
    min_age_seconds: float,
    stats: _GcStats,
) -> None:
    for ref_file in kept_dir.glob("*.ref"):
        if ref_file.stem not in live_kept and _try_remove_file(ref_file, cutoff, min_age_seconds, stats):
            stats.removed_kept_refs += 1


def _referenced_blobs(store_root: Path) -> set[str]:
    live: set[str] = set()
    ref_dirs: list[Path] = []
    kept_dir = store_root / KEPT
    if kept_dir.is_dir():
        ref_dirs.append(kept_dir)
    cache_dir = store_root / CACHE
    if cache_dir.is_dir():
        ref_dirs.extend(p for p in cache_dir.iterdir() if p.is_dir())
    for directory in ref_dirs:
        for ref_file in directory.glob("*.ref"):
            try:
                live.add(_read_ref(ref_file))
            except (FileNotFoundError, ValueError):
                continue
    return live


def _prune_blobs(
    blobs_dir: Path,
    live_blobs: set[str],
    cutoff: float,
    min_age_seconds: float,
    stats: _GcStats,
) -> None:
    if not blobs_dir.is_dir():
        return
    for blob_file in blobs_dir.glob("*.npz"):
        if blob_file.stem not in live_blobs and _try_remove_file(blob_file, cutoff, min_age_seconds, stats):
            stats.removed_blobs += 1


def _prune_arrays(
    arrays_dir: Path,
    live_arrays: set[str],
    cutoff: float,
    min_age_seconds: float,
    stats: _GcStats,
) -> None:
    for arr_file in arrays_dir.glob("*.npy"):
        if arr_file.stem not in live_arrays and _try_remove_file(arr_file, cutoff, min_age_seconds, stats):
            stats.removed_arrays += 1


def gc(  # noqa: PLR0913
    store_or_folder: str | Path,
    *,
    roots: Iterable[str | Path] | None = None,
    min_age_seconds: float = _DEFAULT_GC_MIN_AGE,
    include_arrays: bool = False,
    include_kept: bool = False,
    expand_recipe: Callable[[Recipe], tuple[Step, ...]] | None = None,
) -> dict[str, int]:
    """Collect unreferenced cache refs, expired build stamps, and orphaned blobs/arrays safely."""
    if isinstance(min_age_seconds, bool) or not isinstance(min_age_seconds, (int, float)):
        message = f"min_age_seconds must be a finite non-negative number, got {min_age_seconds!r}"
        raise TypeError(message)
    if not math.isfinite(min_age_seconds) or min_age_seconds < 0.0:
        message = f"min_age_seconds must be a finite non-negative number, got {min_age_seconds!r}"
        raise ValueError(message)
    store_root = Path(store_or_folder)
    root_paths = _resolve_gc_roots(store_root, roots, require_roots=include_arrays or include_kept)
    live_fps, live_kept, live_arrays = _scan_gc_roots(root_paths, expand_recipe=expand_recipe)
    cutoff = time.time() - min_age_seconds
    stats = _GcStats()
    _prune_cache(store_root / CACHE, live_fps, cutoff, min_age_seconds, stats)
    _sweep_tmp(store_root / KEPT, cutoff, min_age_seconds, stats)
    if include_kept:
        _prune_kept(store_root / KEPT, live_kept, cutoff, min_age_seconds, stats)
    live_blobs = _referenced_blobs(store_root)
    _sweep_tmp(store_root / BLOBS, cutoff, min_age_seconds, stats)
    _prune_blobs(store_root / BLOBS, live_blobs, cutoff, min_age_seconds, stats)
    _sweep_tmp(store_root / ARRAYS, cutoff, min_age_seconds, stats)
    if include_arrays:
        _prune_arrays(store_root / ARRAYS, live_arrays, cutoff, min_age_seconds, stats)
    return stats.to_dict()
