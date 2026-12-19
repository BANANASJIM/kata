"""What a character keeps beside its recipe, by content check: large parameters, kept values and the cache."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.core.value import Value

MARK = "store"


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
    cache: dict[str, Entry] = field(default_factory=dict)

    def entry(self, fingerprint: str) -> Entry | None:
        return self.kept.get(fingerprint) or self.cache.get(fingerprint)

    def intern(self, parameter: Any) -> Any:
        """The parameter as JSON can hold it: each array moves into the store and leaves its check behind."""
        if isinstance(parameter, np.ndarray):
            array = np.ascontiguousarray(parameter)
            if array.flags.writeable:
                array = array.copy()
                array.flags.writeable = False
            sha = hashlib.sha256(f"{array.dtype.str}:{array.shape}".encode() + array.tobytes()).hexdigest()
            self.arrays[sha] = array
            return {MARK: sha}
        if isinstance(parameter, np.generic):
            return parameter.item()
        if isinstance(parameter, Mapping):
            return {key: self.intern(item) for key, item in parameter.items()}
        if isinstance(parameter, (list, tuple)):
            return [self.intern(item) for item in parameter]
        return parameter

    def resolve(self, parameter: Any) -> Any:
        if isinstance(parameter, Mapping):
            if parameter.keys() == {MARK}:
                return self.arrays[parameter[MARK]]
            return {key: self.resolve(item) for key, item in parameter.items()}
        if isinstance(parameter, (list, tuple)):
            return [self.resolve(item) for item in parameter]
        return parameter
