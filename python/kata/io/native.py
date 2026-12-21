"""The native format: a folder holding the recipe as text and the store beside it."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import shutil
import sys
from collections.abc import Collection, Iterator, Mapping, MutableMapping
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import value
from kata.core.recipe import Recipe
from kata.core.store import Entry, Store

if TYPE_CHECKING:
    from numpy.typing import NDArray

RECIPE = "recipe.json"
STAMP = "written-by"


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


class _LazyCache(MutableMapping[str, Entry]):
    """On-demand disk cache that loads `.npz` entries only when accessed and keeps them in memory thereafter."""

    def __init__(self, files: dict[str, Path], loaded: dict[str, Entry] | None = None) -> None:
        self._loaded: dict[str, Entry] = {} if loaded is None else dict(loaded)
        self._files: dict[str, Path] = {k: v for k, v in files.items() if k not in self._loaded}

    @classmethod
    def from_folder(cls, folder: Path) -> _LazyCache:
        return cls({file.stem: file for file in folder.glob("*.npz")})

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
        entry = Entry(*value.load(file))
        self._loaded[key] = entry
        del self._files[key]
        return entry

    def __setitem__(self, key: str, item: Entry) -> None:
        self._files.pop(key, None)
        self._loaded[key] = item

    def __delitem__(self, key: str) -> None:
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
        """Unread `.npz` path for `key` if still on disk and not yet loaded."""
        file = self._files.get(key)
        if file is None:
            return None
        if file.exists():
            return file
        del self._files[key]
        return None

    def subset(self, keys: Collection[str]) -> _LazyCache:
        """A lazy view restricted to `keys`, without loading unread files."""
        wanted = set(keys)
        return _LazyCache(
            {k: self._files[k] for k in self._live_files() if k in wanted},
            {k: v for k, v in self._loaded.items() if k in wanted},
        )


def filter_cache(cache: MutableMapping[str, Entry], keys: Collection[str]) -> MutableMapping[str, Entry]:
    """Restrict a cache mapping to `keys` without forcing lazy disk entries to load."""
    if isinstance(cache, _LazyCache):
        return cache.subset(keys)
    wanted = set(keys)
    return {k: v for k, v in cache.items() if k in wanted}


def _write(folder: Path, entries: Mapping[str, Entry], *, prune: bool = False, overwrite: bool = False) -> None:
    folder.mkdir(exist_ok=True)
    kept_stems: set[str] = set()
    for fingerprint in entries:
        kept_stems.add(fingerprint)
        file = folder / f"{fingerprint}.npz"
        if overwrite or not file.exists():
            source = entries.source_file(fingerprint) if isinstance(entries, _LazyCache) else None
            if source is not None:
                if not (file.exists() and source.samefile(file)):
                    shutil.copyfile(source, file)
            else:
                entry = entries[fingerprint]
                value.save(file, entry.outputs, entry.report)
    if prune:
        for existing in folder.glob("*.npz"):
            if existing.stem not in kept_stems:
                existing.unlink()


def _read(folder: Path) -> dict[str, Entry]:
    return {file.stem: Entry(*value.load(file)) for file in folder.glob("*.npz")}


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
    stale = not (stamp_file.exists() and stamp_file.read_text() == current_stamp)
    _write(cache_dir, store.cache, prune=True, overwrite=stale)
    stamp_file.write_text(current_stamp)


def _load_array(file: Path) -> NDArray[Any]:
    array: NDArray[Any] = np.load(file, allow_pickle=False)
    if array.flags.writeable:
        array.flags.writeable = False
    return array


def read(folder: Path) -> tuple[Recipe, Store]:
    """Open a saved character. A cache written by another Kata build is left unread, so its steps run again."""
    recipe = Recipe.from_json(json.loads((folder / RECIPE).read_text()))
    arrays = {file.stem: _load_array(file) for file in (folder / "arrays").glob("*.npy")}
    stamp = folder / "cache" / STAMP
    current = stamp.exists() and stamp.read_text() == _native_stamp()
    cache: MutableMapping[str, Entry] = _LazyCache.from_folder(folder / "cache") if current else {}
    return recipe, Store(arrays, _read(folder / "kept"), cache)
