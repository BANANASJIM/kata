"""The native format: a folder holding the recipe as text and an atomic content-addressed store beside or shared."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import time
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
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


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
    files = [path for path in base.rglob("*.py") if path.is_file()]
    standard_json = base / "core" / "standard.json"
    if standard_json.is_file():
        files.append(standard_json)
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
    ) -> None:
        self._max_bytes = max_bytes
        self._max_entries = max_entries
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
        return blob_sha, blob_path

    def subset(self, keys: Collection[str]) -> _LazyCache:
        """A lazy view restricted to `keys`, without loading unread files."""
        wanted = set(keys)
        live_refs = {k: v for k, v in self._refs.items() if k in wanted and (k in self._loaded or v[1].exists())}
        loaded = {k: entry for k, (entry, _) in self._loaded.items() if k in wanted}
        return _LazyCache(live_refs, loaded, max_bytes=self._max_bytes, max_entries=self._max_entries)


class _LazyKept(MutableMapping[str, Entry]):
    """On-demand reader for `kept/` that touches only requested fingerprints without scanning unrelated refs."""

    def __init__(self, refs_dir: Path, blobs_dir: Path) -> None:
        self._refs_dir = refs_dir
        self._blobs_dir = blobs_dir
        self._loaded: dict[str, Entry] = {}

    def _ref_path(self, key: str) -> Path | None:
        if not key or "/" in key or "\\" in key or key in (".", ".."):
            return None
        return self._refs_dir / f"{key}.ref"

    def _load_one(self, key: str) -> Entry:
        ref_file = self._ref_path(key)
        if ref_file is None:
            raise KeyError(key)
        try:
            blob_sha = _read_ref(ref_file)
        except FileNotFoundError as err:
            raise KeyError(key) from err
        blob_file = self._blobs_dir / f"{blob_sha}.npz"
        try:
            verify_file(blob_file, blob_sha)
            entry = Entry(*value.load(blob_file))
        except FileNotFoundError as err:
            message = f"missing store blob {blob_file.name} referenced by {ref_file.name}"
            raise ValueError(message) from err
        self._loaded[key] = entry
        return entry

    def __contains__(self, key: object) -> bool:
        if key in self._loaded:
            return True
        if not isinstance(key, str):
            return False
        ref_file = self._ref_path(key)
        if ref_file is None:
            return False
        try:
            blob_sha = _read_ref(ref_file)
        except FileNotFoundError:
            return False
        return (self._blobs_dir / f"{blob_sha}.npz").is_file()

    def __getitem__(self, key: str) -> Entry:
        if key in self._loaded:
            return self._loaded[key]
        return self._load_one(key)

    def __setitem__(self, key: str, item: Entry) -> None:
        self._loaded[key] = item

    def __delitem__(self, key: str) -> None:
        if key in self._loaded:
            del self._loaded[key]
            return
        raise KeyError(key)

    def _disk_keys(self) -> tuple[str, ...]:
        if not self._refs_dir.is_dir():
            return ()
        return tuple(p.stem for p in sorted(self._refs_dir.glob("*.ref")) if p.stem not in self._loaded)

    def __iter__(self) -> Iterator[str]:
        return iter(tuple(self._loaded) + self._disk_keys())

    def __len__(self) -> int:
        return len(self._loaded) + len(self._disk_keys())


def _load_kept_entry(kept: Mapping[str, Entry], fingerprint: str, *, is_required: bool) -> Entry | None:
    if is_required:
        try:
            return kept[fingerprint]
        except KeyError as err:
            message = f"missing store kept ref {fingerprint}.ref referenced by frozen step"
            raise ValueError(message) from err
    if fingerprint not in kept:
        return None
    try:
        return kept[fingerprint]
    except KeyError:
        return None


def materialize_kept(
    kept: Mapping[str, Entry],
    fingerprints: Collection[str],
    *,
    required: Collection[str] = (),
) -> dict[str, Entry]:
    """Load and SHA-256-verify only the kept entries belonging to this character into a plain dict."""
    required_set = set(required)
    out: dict[str, Entry] = {}
    for fp in sorted(set(fingerprints) | required_set):
        entry = _load_kept_entry(kept, fp, is_required=fp in required_set)
        if entry is not None:
            out[fp] = entry
    return out


def filter_cache(cache: MutableMapping[str, Entry], keys: Collection[str]) -> MutableMapping[str, Entry]:
    """Restrict a cache mapping to `keys` without forcing lazy disk entries to load."""
    if isinstance(cache, _LazyCache):
        return cache.subset(keys)
    wanted = set(keys)
    filtered = {k: v for k, v in cache.items() if k in wanted}
    if isinstance(cache, LruCache):
        return LruCache(filtered, max_bytes=cache.max_bytes, max_entries=cache.max_entries)
    return filtered


def _write_one_entry(refs_dir: Path, blobs_dir: Path, entries: Mapping[str, Entry], fingerprint: str) -> None:
    source = entries.source_blob(fingerprint) if isinstance(entries, _LazyCache) else None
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
            if isinstance(entries, _LazyCache):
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
    """Open a saved character. Cache entries written under another Kata build stamp are left unread."""
    root = folder if store_dir is None else store_dir
    recipe = Recipe.from_json(json.loads((folder / RECIPE).read_text(encoding="utf-8")))
    arrays_dir = root / ARRAYS
    arrays: dict[str, NDArray[Any]] = {}
    if arrays_dir.is_dir():
        for sha in _recipe_array_refs(recipe):
            file = arrays_dir / f"{sha}.npy"
            if file.is_file():
                arrays[sha] = _load_array(file)
    blobs_dir = root / BLOBS
    kept: MutableMapping[str, Entry] = _LazyKept(root / KEPT, blobs_dir)
    cache: MutableMapping[str, Entry] = _LazyCache.from_folder(root / CACHE / _stamp_hash(), blobs_dir)
    return recipe, Store(arrays, kept, cache)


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
        fps.update(step.freeze for step in self.steps if step.freeze)
        return fps


def _recipe_reachable_fingerprints(
    recipe: Recipe,
    *,
    root: Path | None = None,
    expand_recipe: Callable[[Recipe], tuple[Step, ...]] | None = None,
) -> set[str] | None:
    has_use = any(isinstance(item, Use) for item in recipe.entries)
    if has_use and expand_recipe is None:
        loc = f"gc root {root}" if root is not None else "recipe"
        message = f"{loc} contains shared-recipe Use entries; pass library=... to expand them"
        raise ValueError(message)
    steps = (
        expand_recipe(recipe)
        if expand_recipe is not None
        else tuple(item for item in recipe.entries if isinstance(item, Step))
    )
    return _StepGraph(steps).reachable()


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
) -> tuple[set[str] | None, set[str] | None]:
    if root_paths is None:
        return None, None
    live_arrays: set[str] = set()
    live_fps: set[str] | None = set()
    for root in root_paths:
        recipe = Recipe.from_json(json.loads((root / RECIPE).read_text(encoding="utf-8")))
        live_arrays.update(_recipe_array_refs(recipe))
        if live_fps is not None:
            fps = _recipe_reachable_fingerprints(recipe, root=root, expand_recipe=expand_recipe)
            if fps is None:
                live_fps = None
            else:
                live_fps.update(fps)
    return live_fps, live_arrays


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
    live_fps: set[str] | None,
    cutoff: float,
    min_age_seconds: float,
    stats: _GcStats,
) -> None:
    if live_fps is None or not kept_dir.is_dir():
        return
    for ref_file in kept_dir.glob("*.ref"):
        if ref_file.stem not in live_fps and _try_remove_file(ref_file, cutoff, min_age_seconds, stats):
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
    live_arrays: set[str] | None,
    cutoff: float,
    min_age_seconds: float,
    stats: _GcStats,
) -> None:
    if live_arrays is None or not arrays_dir.is_dir():
        return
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
    live_fps, live_arrays = _scan_gc_roots(root_paths, expand_recipe=expand_recipe)
    cutoff = time.time() - min_age_seconds
    stats = _GcStats()
    _prune_cache(store_root / CACHE, live_fps, cutoff, min_age_seconds, stats)
    _sweep_tmp(store_root / KEPT, cutoff, min_age_seconds, stats)
    if include_kept:
        _prune_kept(store_root / KEPT, live_fps, cutoff, min_age_seconds, stats)
    live_blobs = _referenced_blobs(store_root)
    _sweep_tmp(store_root / BLOBS, cutoff, min_age_seconds, stats)
    _prune_blobs(store_root / BLOBS, live_blobs, cutoff, min_age_seconds, stats)
    _sweep_tmp(store_root / ARRAYS, cutoff, min_age_seconds, stats)
    if include_arrays:
        _prune_arrays(store_root / ARRAYS, live_arrays, cutoff, min_age_seconds, stats)
    return stats.to_dict()
