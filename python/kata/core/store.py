"""What a character keeps beside its recipe, by content check: large parameters, kept values and the cache."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import value
from kata.core.buffer import _ArrayTable, _Slot, check_storage_dtype, plain_scalar, snapshot

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Set as AbstractSet
    from pathlib import Path

    from numpy.typing import NDArray

    from kata.core.value import Value

    type CacheFactory = Callable[[CacheSetting], MutableMapping[str, Entry]]

type CacheSetting = str | Path | bool | None

MARK = "store"
AS = "as"
AS_LIST = "list"
ESCAPE = "$literal"
_REF_KEYS = frozenset({MARK})
_LIST_REF_KEYS = frozenset({MARK, AS})
_ESCAPE_KEYS = frozenset({ESCAPE})
_SHA256_LEN = 64
_HEX_CHARS = frozenset("0123456789abcdef")
LIST_OFFLOAD_MIN = 64
DEFAULT_CACHE_MAX_BYTES = 512 * 1024 * 1024
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1
_FLOAT64_EXACT_INT_MAX = 1 << 53
KEPT_FORMAT = "kata.kept.v2"


def _scan_numeric(items: Iterable[Any]) -> tuple[bool, int | None, int | None] | None:
    has_float = False
    lo: int | None = None
    hi: int | None = None
    for item in items:
        if isinstance(item, (bool, np.bool_)):
            return None
        if value.is_int_element(item):
            num = int(item)
            lo = num if lo is None or num < lo else lo
            hi = num if hi is None or num > hi else hi
        elif isinstance(item, (float, np.floating)):
            if not math.isfinite(float(item)):
                return None
            has_float = True
        else:
            return None
    return has_float, lo, hi


def _numeric_dtype(*, has_float: bool, lo: int | None, hi: int | None) -> Any | None:
    if has_float:
        exact = lo is None or hi is None or (lo >= -_FLOAT64_EXACT_INT_MAX and hi <= _FLOAT64_EXACT_INT_MAX)
        return np.float64 if exact else None
    if lo is None or hi is None:
        return None
    if lo >= _INT64_MIN and hi <= _INT64_MAX:
        return np.int64
    return np.uint64 if lo >= 0 and hi <= _UINT64_MAX else None


def _numeric_items(seq: list[Any] | tuple[Any, ...]) -> Iterable[Any] | None:
    if not seq:
        return None
    first = seq[0]
    if isinstance(first, (list, tuple)):
        cols = len(first)
        if cols == 0 or len(seq) * cols < LIST_OFFLOAD_MIN:
            return None
        if any(not isinstance(row, (list, tuple)) or len(row) != cols for row in seq):
            return None
        return (item for row in seq for item in row)
    return seq if len(seq) >= LIST_OFFLOAD_MIN else None


def _numeric_array(seq: list[Any] | tuple[Any, ...]) -> NDArray[Any] | None:
    items = _numeric_items(seq)
    if items is None:
        return None
    scanned = _scan_numeric(items)
    if scanned is None:
        return None
    has_float, lo, hi = scanned
    dtype = _numeric_dtype(has_float=has_float, lo=lo, hi=hi)
    return None if dtype is None else np.ascontiguousarray(np.asarray(seq, dtype=dtype))


def array_digest(array: NDArray[Any]) -> str:
    """The content check of one array: SHA-256 over its dtype, shape and bytes."""
    check_storage_dtype(array.dtype)
    if array.dtype.hasobject:
        message = "object-dtype NumPy arrays cannot be hashed"
        raise TypeError(message)
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(f"{contiguous.dtype.str}:{contiguous.shape}".encode() + contiguous.tobytes()).hexdigest()


def verify_file(path: Path, expected: str) -> None:
    """Verify a blob file on disk matches its recorded SHA-256 content digest."""
    actual = value.file_digest(path)
    if actual != expected:
        message = f"corrupt store blob {path.name}: expected SHA-256 {expected}, got {actual}"
        raise ValueError(message)


def verify_array(expected: str, array: NDArray[Any]) -> None:
    """Verify a deserialized store array matches its expected SHA-256 content digest."""
    actual = array_digest(array)
    if actual != expected:
        message = f"corrupt store array {expected}: expected SHA-256 {expected}, got {actual}"
        raise ValueError(message)


def _is_sha256(text: str) -> bool:
    return len(text) == _SHA256_LEN and all(ch in _HEX_CHARS for ch in text)


def _is_escaped(item: Any) -> bool:
    return isinstance(item, Mapping) and item.keys() == _ESCAPE_KEYS and isinstance(item[ESCAPE], Mapping)


def is_ref(item: Any) -> bool:
    """A check for whether `item` is a store array reference produced by `Store.intern`."""
    if not isinstance(item, Mapping) or MARK not in item or not isinstance(item[MARK], str):
        return False
    if not _is_sha256(item[MARK]):
        return False
    keys = item.keys()
    return keys == _REF_KEYS or (keys == _LIST_REF_KEYS and item[AS] == AS_LIST)


def refs(parameter: Any) -> list[str]:
    """The store array digests nested inside a parameter, deduplicated in encounter order."""
    if isinstance(parameter, (float, int, str)):
        return []
    if is_ref(parameter):
        return [str(parameter[MARK])]
    if _is_escaped(parameter):
        inner = parameter[ESCAPE]
        return list(dict.fromkeys(sha for item in inner.values() for sha in refs(item)))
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
    warnings: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))
        object.__setattr__(self, "report", value.freeze_report(self.report))
        object.__setattr__(self, "warnings", value.report_warnings(self.report))


def entry_bytes(entry: Entry) -> int:
    """Approximate in-memory byte footprint of an `Entry`'s arrays."""
    return max(sum(value.nbytes(item) for item in entry.outputs.values()), 1)


def pack_kept(entry: Entry) -> value.Data:
    """Pack a frozen step's `Entry(outputs, report)` into a standard `Data` value."""
    outputs_meta, packed_arrays = value.pack_named(entry.outputs)
    payload = {"format": KEPT_FORMAT, "outputs": outputs_meta, "report": entry.report}
    return value.Data(payload, packed_arrays)


def kept_outputs(plain: Any) -> dict[str, Any]:
    """Validate a companion's output descriptions even when only its header is needed."""
    if not isinstance(plain, dict) or plain.get("format") != KEPT_FORMAT:
        found = plain.get("format") if isinstance(plain, dict) else type(plain).__name__
        message = f"expected {KEPT_FORMAT!r} payload, got {found!r}"
        raise ValueError(message)
    outputs_meta = plain.get("outputs")
    if not isinstance(outputs_meta, dict):
        message = "kept payload is missing 'outputs' mapping"
        raise TypeError(message)
    for out_name, meta in outputs_meta.items():
        if not isinstance(meta, dict) or not isinstance(meta.get("kind"), str) or meta["kind"] not in value.KINDS:
            message = f"kept output {out_name!r} has invalid value metadata"
            raise ValueError(message)
    return outputs_meta


def unpack_kept(data: value.Data) -> Entry:
    """Unpack a `Data` value produced by `pack_kept` back into an `Entry`."""
    plain = data.to_plain()
    return Entry(value.unpack_named(kept_outputs(plain), data.arrays), plain.get("report"))


def cache_limit(name: str, limit: int | None) -> int | None:
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        message = f"{name} must be a positive integer or None"
        raise ValueError(message)
    return limit


class LruCache(MutableMapping[str, Entry]):
    """Least-recently-used step results. A limit of None disables that limit.

    Charge each result for its array storage, at least one byte. Results larger than the
    budget go straight to the caller without displacing smaller cached entries.
    """

    def __init__(
        self,
        items: Mapping[str, Entry] | None = None,
        *,
        max_bytes: int | None = DEFAULT_CACHE_MAX_BYTES,
        max_entries: int | None = None,
    ) -> None:
        self._max_bytes = cache_limit("max_bytes", max_bytes)
        self._max_entries = cache_limit("max_entries", max_entries)
        self._entries: OrderedDict[str, tuple[Entry, int]] = OrderedDict()
        self._total_bytes = 0
        if items is not None:
            for key, item in items.items():
                self[key] = item

    @property
    def max_bytes(self) -> int | None:
        return self._max_bytes

    @property
    def max_entries(self) -> int | None:
        return self._max_entries

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def _evict(self) -> None:
        while (self._max_bytes is not None and self._total_bytes > self._max_bytes) or (
            self._max_entries is not None and len(self._entries) > self._max_entries
        ):
            _, (_, evicted_size) = self._entries.popitem(last=False)
            self._total_bytes -= evicted_size

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __getitem__(self, key: str) -> Entry:
        entry, _ = self._entries[key]
        self._entries.move_to_end(key)
        return entry

    def __setitem__(self, key: str, item: Entry) -> None:
        size = entry_bytes(item)
        if key in self._entries:
            del self[key]
        if self._max_bytes is not None and size > self._max_bytes:
            return
        self._entries[key] = (item, size)
        self._total_bytes += size
        self._evict()

    def __delitem__(self, key: str) -> None:
        _, old_size = self._entries.pop(key)
        self._total_bytes -= old_size

    def __iter__(self) -> Iterator[str]:
        return iter(tuple(self._entries))

    def __len__(self) -> int:
        return len(self._entries)


_DEFAULT_CACHE_FACTORY: CacheFactory | None = None


def set_default_cache_factory(factory: CacheFactory | None) -> None:
    """Register the process-level cache factory used by `make_cache`."""
    global _DEFAULT_CACHE_FACTORY  # noqa: PLW0603
    _DEFAULT_CACHE_FACTORY = factory


def make_cache(cache: CacheSetting = "auto") -> MutableMapping[str, Entry]:
    """Create a cache mapping according to `cache` ('auto', path, False, or None)."""
    if cache is False or cache is None:
        return LruCache()
    if _DEFAULT_CACHE_FACTORY is not None:
        return _DEFAULT_CACHE_FACTORY(cache)
    return LruCache()


@dataclass
class Store:
    """Entries are only ever added, under the check of their own content, so characters can share one store.

    `arrays` are large parameters by SHA-256; `kept` holds the values of frozen steps by the content check their
    `freeze` records; `cache` holds what Kata computed, by fingerprint. Only the cache may be dropped: it never changes
    a result. `warnings` remembers what each computed result warned of after its entry left the cache. `computed`
    tracks fingerprints executed in this store rather than reused from a pre-existing cache.

    Pass `cache=LruCache(max_bytes=budget)` to bound resident result arrays. Large parameters and frozen
    values live outside this budget.
    """

    arrays: Mapping[str, NDArray[Any]] = field(default_factory=dict)
    _slots: dict[str, _Slot] = field(init=False, repr=False)
    kept: dict[str, Entry] = field(default_factory=dict)
    cache: MutableMapping[str, Entry] = field(default_factory=LruCache)
    warnings: dict[tuple[str, frozenset[str]], tuple[str, ...]] = field(default_factory=dict)
    computed: dict[str, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._slots = {name: snapshot(array) for name, array in self.arrays.items()}
        self.arrays = _ArrayTable(MappingProxyType(self._slots))

    def remember(self, fingerprint: str, entry: Entry) -> frozenset[str]:
        """A warning outlives eviction, so keep its output names with it."""
        names = frozenset(entry.outputs)
        self.warnings[fingerprint, names] = entry.warnings
        return names

    def put(self, fingerprint: str, entry: Entry, *, elapsed_s: float | None = None) -> Entry:
        names, warnings = frozenset(entry.outputs), entry.warnings
        record = getattr(self.cache, "record", None)
        if callable(record):
            record(fingerprint, entry, elapsed_s)
        else:
            self.cache[fingerprint] = entry
        self.warnings[fingerprint, names] = warnings
        self.computed[fingerprint] = names
        return entry

    def cached(self, fingerprint: str, outputs: AbstractSet[str]) -> Entry | None:
        """Only a matching result can supply outputs or warnings."""
        entry = self.cache.get(fingerprint)
        if entry is None or entry.outputs.keys() != outputs:
            return None
        return entry

    def has_cached(self, fingerprint: str, outputs: AbstractSet[str]) -> bool:
        """Check output names for planning without materializing disk-backed values."""
        source = getattr(self.cache, "source_blob", None)
        if callable(source) and (blob := source(fingerprint)) is not None:
            try:
                return value.metadata(blob[1]).keys() == outputs
            except FileNotFoundError:
                return False
        return self.cached(fingerprint, outputs) is not None

    def _put_array(self, array: NDArray[Any]) -> str:
        slot = snapshot(np.atleast_1d(array))
        sha = array_digest(slot.view())
        self._slots[sha] = slot
        return sha

    def intern(self, parameter: Any) -> Any:
        """The parameter as JSON can hold it: arrays and large numeric lists move into the store by digest."""
        if isinstance(parameter, np.ndarray):
            if parameter.dtype.hasobject:
                message = "object-dtype NumPy arrays cannot be stored in Store"
                raise TypeError(message)
            return {MARK: self._put_array(parameter)}
        if isinstance(parameter, np.generic):
            return plain_scalar(parameter)
        if isinstance(parameter, Mapping):
            out: dict[str, Any] = {}
            for key, item in parameter.items():
                if not isinstance(key, str):
                    message = f"parameter mapping keys must be str, got {type(key).__name__} ({key!r})"
                    raise TypeError(message)
                out[key] = self.intern(item)
            if is_ref(out) or _is_escaped(out):
                return {ESCAPE: out}
            return out
        if isinstance(parameter, (list, tuple)):
            array = _numeric_array(parameter)
            return (
                {MARK: self._put_array(array), AS: AS_LIST}
                if array is not None
                else [self.intern(item) for item in parameter]
            )
        return parameter

    def missing(self, parameter: Any, *, extra: Mapping[str, NDArray[Any]] | None = None) -> list[str]:
        """The store array digests in `parameter` that neither this store nor `extra` holds."""
        extra_arrays = extra or {}
        return [sha for sha in refs(parameter) if sha not in self.arrays and sha not in extra_arrays]

    def resolve(self, parameter: Any, *, extra: Mapping[str, NDArray[Any]] | None = None) -> Any:
        if isinstance(parameter, Mapping):
            if _is_escaped(parameter):
                return {key: self.resolve(item, extra=extra) for key, item in parameter[ESCAPE].items()}
            if is_ref(parameter):
                sha = parameter[MARK]
                if sha in self.arrays:
                    found = self.arrays[sha]
                elif extra is not None and sha in extra:
                    found = extra[sha]
                else:
                    raise KeyError(sha)
                return found.tolist() if parameter.get(AS) == AS_LIST else np.asarray(found)
            return {key: self.resolve(item, extra=extra) for key, item in parameter.items()}
        if isinstance(parameter, (list, tuple)):
            return [self.resolve(item, extra=extra) for item in parameter]
        return parameter
