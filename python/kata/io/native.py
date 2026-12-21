"""The native format: a folder holding the recipe as text and the store beside it."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from collections.abc import Collection, Iterator, Mapping, MutableMapping
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import value
from kata.core.recipe import Recipe
from kata.core.store import Entry, Store, file_digest, verify_array, verify_file

if TYPE_CHECKING:
    from numpy.typing import NDArray

RECIPE = "recipe.json"
STAMP = "written-by"
DIGESTS = "digests.json"


@functools.cache
def _native_stamp() -> str:
    """Package version paired with the loaded native extension digest so kernel rebuilds invalidate old caches."""
    version = metadata.version("kata")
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
        return version
    path = Path(origin)
    if not path.is_file():
        return version
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return f"{version}+{digest}"


def _read_digests(folder: Path) -> dict[str, str] | None:
    manifest = folder / DIGESTS
    if not manifest.is_file():
        return None
    try:
        raw = json.loads(manifest.read_text())
    except (OSError, json.JSONDecodeError) as err:
        message = f"corrupt store digest manifest {manifest}: {err}"
        raise ValueError(message) from err
    if not isinstance(raw, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw.items()):
        message = f"corrupt store digest manifest {manifest}: expected mapping of str to str"
        raise ValueError(message)
    return dict(raw)


class _LazyCache(MutableMapping[str, Entry]):
    """On-demand disk cache that verifies SHA-256 digests and loads `.npz` entries only when accessed."""

    def __init__(
        self,
        files: dict[str, Path],
        digests: Mapping[str, str],
        loaded: dict[str, Entry] | None = None,
    ) -> None:
        self._loaded: dict[str, Entry] = {} if loaded is None else dict(loaded)
        self._files: dict[str, Path] = {k: v for k, v in files.items() if k not in self._loaded}
        self._digests: dict[str, str] = dict(digests)

    @classmethod
    def from_folder(cls, folder: Path) -> _LazyCache | None:
        digests = _read_digests(folder)
        if digests is None:
            return None
        return cls({file.stem: file for file in folder.glob("*.npz")}, digests)

    def _live_files(self) -> tuple[str, ...]:
        live: list[str] = []
        stale: list[str] = []
        for key, file in self._files.items():
            if file.exists():
                live.append(key)
            else:
                stale.append(key)
        for key in stale:
            del self._files[key]
        return tuple(live)

    def _verify_blob(self, key: str, file: Path) -> None:
        expected = self._digests.get(key)
        if expected is None:
            message = f"missing SHA-256 digest for store blob {file.name}"
            raise ValueError(message)
        verify_file(file, expected)

    def __contains__(self, key: object) -> bool:
        if key in self._loaded:
            return True
        if not isinstance(key, str):
            return False
        file = self._files.get(key)
        if file is None:
            return False
        if file.exists():
            return True
        del self._files[key]
        return False

    def __getitem__(self, key: str) -> Entry:
        if key in self._loaded:
            return self._loaded[key]
        file = self._files.get(key)
        if file is None or not file.exists():
            self._files.pop(key, None)
            raise KeyError(key)
        self._verify_blob(key, file)
        entry = Entry(*value.load(file))
        self._loaded[key] = entry
        del self._files[key]
        return entry

    def __setitem__(self, key: str, item: Entry) -> None:
        self._files.pop(key, None)
        self._digests.pop(key, None)
        self._loaded[key] = item

    def __delitem__(self, key: str) -> None:
        self._digests.pop(key, None)
        if key in self._loaded:
            del self._loaded[key]
        elif key in self._files:
            file = self._files.pop(key)
            if not file.exists():
                raise KeyError(key)
        else:
            raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(tuple(self._loaded) + self._live_files())

    def __len__(self) -> int:
        return len(self._loaded) + len(self._live_files())

    def source_file(self, key: str) -> Path | None:
        """Unread `.npz` path for `key` if still on disk and verified against its SHA-256 digest."""
        file = self._files.get(key)
        if file is None:
            return None
        if file.exists():
            self._verify_blob(key, file)
            return file
        del self._files[key]
        return None

    def subset(self, keys: Collection[str]) -> _LazyCache:
        """A lazy view restricted to `keys`, without loading unread files."""
        wanted = set(keys)
        return _LazyCache(
            {k: self._files[k] for k in self._live_files() if k in wanted},
            {k: v for k, v in self._digests.items() if k in wanted},
            {k: v for k, v in self._loaded.items() if k in wanted},
        )


def filter_cache(cache: MutableMapping[str, Entry], keys: Collection[str]) -> MutableMapping[str, Entry]:
    """Restrict a cache mapping to `keys` without forcing lazy disk entries to load."""
    if isinstance(cache, _LazyCache):
        return cache.subset(keys)
    wanted = set(keys)
    return {k: v for k, v in cache.items() if k in wanted}


def _write_digests(folder: Path, digests: Mapping[str, str]) -> None:
    payload = json.dumps(digests, sort_keys=True, indent=1, allow_nan=False)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{DIGESTS}.",
            suffix=".tmp",
            dir=folder,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
        tmp_path.replace(folder / DIGESTS)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _write(folder: Path, entries: Mapping[str, Entry], *, prune: bool = False, overwrite: bool = False) -> None:
    folder.mkdir(exist_ok=True)
    digests = {} if overwrite else (_read_digests(folder) or {})
    kept_stems: set[str] = set()
    for fingerprint in entries:
        kept_stems.add(fingerprint)
        file = folder / f"{fingerprint}.npz"
        if overwrite or not file.exists() or fingerprint not in digests:
            source = entries.source_file(fingerprint) if isinstance(entries, _LazyCache) else None
            if source is not None:
                if not (file.exists() and source.samefile(file)):
                    shutil.copyfile(source, file)
            else:
                entry = entries[fingerprint]
                value.save(file, entry.outputs, entry.report)
            digests[fingerprint] = file_digest(file)
    if prune:
        for existing in folder.glob("*.npz"):
            if existing.stem not in kept_stems:
                existing.unlink()
        digests = {k: v for k, v in digests.items() if k in kept_stems}
    _write_digests(folder, digests)


def _read(folder: Path) -> dict[str, Entry]:
    npz_files = sorted(folder.glob("*.npz"))
    if not npz_files:
        return {}
    digests = _read_digests(folder)
    if digests is None:
        message = f"missing SHA-256 digest manifest in {folder}"
        raise ValueError(message)
    out: dict[str, Entry] = {}
    for file in npz_files:
        expected = digests.get(file.stem)
        if expected is None:
            message = f"missing SHA-256 digest for store blob {file.name}"
            raise ValueError(message)
        verify_file(file, expected)
        out[file.stem] = Entry(*value.load(file))
    return out


def write(folder: Path, recipe: Recipe, store: Store) -> None:
    """Save a character. The cache is written too, marked with the Kata version and native binary digest."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RECIPE).write_text(json.dumps(recipe.to_json(), indent=1, allow_nan=False))
    (folder / "arrays").mkdir(exist_ok=True)
    for sha, array in store.arrays.items():
        file = folder / "arrays" / f"{sha}.npy"
        if not file.exists():
            np.save(file, array)
    _write(folder / "kept", store.kept)
    cache_dir = folder / "cache"
    stamp_file = cache_dir / STAMP
    current_stamp = _native_stamp()
    stale = not (stamp_file.exists() and stamp_file.read_text() == current_stamp and (cache_dir / DIGESTS).is_file())
    _write(cache_dir, store.cache, prune=True, overwrite=stale)
    stamp_file.write_text(current_stamp)


def _load_array(file: Path) -> NDArray[Any]:
    array: NDArray[Any] = np.load(file, allow_pickle=False)
    verify_array(file.stem, array)
    if array.flags.writeable:
        array.flags.writeable = False
    return array


def read(folder: Path) -> tuple[Recipe, Store]:
    """Open a saved character. A cache written by another Kata build is left unread, so its steps run again."""
    recipe = Recipe.from_json(json.loads((folder / RECIPE).read_text()))
    arrays = {file.stem: _load_array(file) for file in (folder / "arrays").glob("*.npy")}
    cache_dir = folder / "cache"
    stamp = cache_dir / STAMP
    current = stamp.exists() and stamp.read_text() == _native_stamp()
    lazy = _LazyCache.from_folder(cache_dir) if current else None
    cache: MutableMapping[str, Entry] = {} if lazy is None else lazy
    return recipe, Store(arrays, _read(folder / "kept"), cache)
