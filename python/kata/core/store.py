"""What a character keeps beside its recipe, by content check: large parameters, kept values and the cache."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import value

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from kata.core.value import Value

MARK = "store"


def array_digest(array: NDArray[Any]) -> str:
    """The content check of one array: SHA-256 over its dtype, shape and bytes."""
    if array.dtype.hasobject:
        message = "object-dtype NumPy arrays cannot be hashed"
        raise TypeError(message)
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(f"{contiguous.dtype.str}:{contiguous.shape}".encode() + contiguous.tobytes()).hexdigest()


def file_digest(path: Path) -> str:
    """The content check of one file on disk: SHA-256 over its raw bytes."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_file(path: Path, expected: str) -> None:
    """Verify a blob file on disk matches its recorded SHA-256 content digest."""
    actual = file_digest(path)
    if actual != expected:
        message = f"corrupt store blob {path.name}: expected SHA-256 {expected}, got {actual}"
        raise ValueError(message)


def verify_array(expected: str, array: NDArray[Any]) -> None:
    """Verify a deserialized store array matches its expected SHA-256 content digest."""
    actual = array_digest(array)
    if actual != expected:
        message = f"corrupt store array {expected}: expected SHA-256 {expected}, got {actual}"
        raise ValueError(message)


def entry_digest(entry: Entry) -> str:
    """The content check of one store entry: SHA-256 over its output values and report."""
    hasher = hashlib.sha256()
    for name in sorted(entry.outputs):
        hasher.update(f"{name}:{value.digest(entry.outputs[name])}\n".encode())
    hasher.update(json.dumps(entry.report, sort_keys=True, allow_nan=False).encode())
    return hasher.hexdigest()


def is_ref(item: Any) -> bool:
    """A check for whether `item` is a store array reference produced by `Store.intern`."""
    return isinstance(item, Mapping) and item.keys() == {MARK} and isinstance(item[MARK], str)


def refs(parameter: Any) -> list[str]:
    """The store array digests nested inside a parameter, deduplicated in encounter order."""
    if is_ref(parameter):
        return [str(parameter[MARK])]
    items = (
        parameter.values()
        if isinstance(parameter, Mapping)
        else parameter
        if isinstance(parameter, (list, tuple))
        else ()
    )
    return list(dict.fromkeys(sha for item in items for sha in refs(item)))


@dataclass(frozen=True)
class Entry:
    """What one run of a step gave: a value per output name, and the algorithm's report."""

    outputs: Mapping[str, Value]
    report: Any = None


@dataclass
class Store:
    """Entries are only ever added, under the check of their own content, so characters can share one store.

    `arrays` are large parameters by SHA-256; `kept` (frozen and handed-back results) and `cache` hold entries by
    fingerprint. Only the cache may be dropped.
    """

    arrays: dict[str, NDArray[Any]] = field(default_factory=dict)
    kept: dict[str, Entry] = field(default_factory=dict)
    cache: MutableMapping[str, Entry] = field(default_factory=dict)

    def has_entry(self, fingerprint: str) -> bool:
        return fingerprint in self.kept or fingerprint in self.cache

    def entry(self, fingerprint: str) -> Entry | None:
        return self.kept.get(fingerprint) or self.cache.get(fingerprint)

    def intern(self, parameter: Any) -> Any:
        """The parameter as JSON can hold it: each array moves into the store and leaves its check behind."""
        if isinstance(parameter, np.ndarray):
            if parameter.dtype.hasobject:
                message = "object-dtype NumPy arrays cannot be stored in Store"
                raise TypeError(message)
            array = np.ascontiguousarray(parameter)
            if array.flags.writeable:
                array = array.copy()
                array.flags.writeable = False
            sha = array_digest(array)
            self.arrays[sha] = array
            return {MARK: sha}
        if isinstance(parameter, np.generic):
            return parameter.item()
        if isinstance(parameter, Mapping):
            out: dict[str, Any] = {}
            for key, item in parameter.items():
                if not isinstance(key, str):
                    message = f"parameter mapping keys must be str, got {type(key).__name__} ({key!r})"
                    raise TypeError(message)
                out[key] = self.intern(item)
            return out
        if isinstance(parameter, (list, tuple)):
            return [self.intern(item) for item in parameter]
        return parameter

    def missing(self, parameter: Any, *, extra: Mapping[str, NDArray[Any]] | None = None) -> list[str]:
        """The store array digests in `parameter` that neither this store nor `extra` holds."""
        extra_arrays = extra or {}
        return [sha for sha in refs(parameter) if sha not in self.arrays and sha not in extra_arrays]

    def resolve(self, parameter: Any, *, extra: Mapping[str, NDArray[Any]] | None = None) -> Any:
        if isinstance(parameter, Mapping):
            if is_ref(parameter):
                sha = parameter[MARK]
                if sha in self.arrays:
                    return self.arrays[sha]
                if extra is not None and sha in extra:
                    return extra[sha]
                raise KeyError(sha)
            return {key: self.resolve(item, extra=extra) for key, item in parameter.items()}
        if isinstance(parameter, (list, tuple)):
            return [self.resolve(item, extra=extra) for item in parameter]
        return parameter
