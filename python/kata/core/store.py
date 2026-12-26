"""What a character keeps beside its recipe, by content check: large parameters, kept values and the cache."""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import value

if TYPE_CHECKING:
    from collections.abc import Callable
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
KEPT_FORMAT = "kata.kept.v1"


def _scan_numeric(items: Iterable[Any]) -> tuple[bool, int | None, int | None] | None:
    has_float = False
    lo: int | None = None
    hi: int | None = None
    for item in items:
        if isinstance(item, (bool, np.bool_)):
            return None
        if isinstance(item, (int, np.integer)):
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

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(self.report.get("warnings", ())) if isinstance(self.report, dict) else ()


def entry_bytes(entry: Entry) -> int:
    """Approximate in-memory byte footprint of an `Entry`'s arrays."""
    return max(sum(value.nbytes(item) for item in entry.outputs.values()), 1)


def pack_kept(entry: Entry) -> value.Data:
    """Pack a frozen step's `Entry(outputs, report)` into a standard `Data` value."""
    outputs_meta: dict[str, Any] = {}
    packed_arrays: dict[str, NDArray[Any]] = {}
    for out_name in sorted(entry.outputs):
        if "|" in out_name:
            message = f"kept output name {out_name!r} cannot contain '|'"
            raise ValueError(message)
        meta, arrays = value.pack(entry.outputs[out_name])
        outputs_meta[out_name] = meta
        for arr_name, arr in sorted(arrays.items()):
            packed_arrays[f"{out_name}|{arr_name}"] = arr
    report = json.loads(json.dumps(entry.report, allow_nan=False))
    payload = {"format": KEPT_FORMAT, "outputs": outputs_meta, "report": report}
    return value.Data(payload, packed_arrays)


def unpack_kept(data: value.Data) -> Entry:
    """Unpack a `Data` value produced by `pack_kept` back into an `Entry`."""
    plain = data.to_plain()
    if not isinstance(plain, dict) or plain.get("format") != KEPT_FORMAT:
        found = plain.get("format") if isinstance(plain, dict) else type(plain).__name__
        message = f"expected {KEPT_FORMAT!r} payload, got {found!r}"
        raise ValueError(message)
    outputs_meta = plain.get("outputs")
    if not isinstance(outputs_meta, dict):
        message = "kept payload is missing 'outputs' mapping"
        raise TypeError(message)
    per_output: dict[str, dict[str, NDArray[Any]]] = {name: {} for name in outputs_meta}
    for key, arr in data.arrays.items():
        out_name, sep, arr_name = key.partition("|")
        if not sep or out_name not in per_output:
            message = f"unexpected kept array key {key!r}"
            raise ValueError(message)
        per_output[out_name][arr_name] = arr
    outputs: dict[str, Value] = {}
    for out_name, meta in outputs_meta.items():
        if not isinstance(meta, dict) or "kind" not in meta or meta["kind"] not in value.KINDS:
            message = f"kept output {out_name!r} has invalid value metadata"
            raise ValueError(message)
        outputs[out_name] = value.unpack(meta, per_output[out_name])
    return Entry(outputs, plain.get("report"))


class LruCache(MutableMapping[str, Entry]):
    """Bounded least-recently-used in-memory entry cache with byte and entry limits."""

    def __init__(
        self,
        items: Mapping[str, Entry] | None = None,
        *,
        max_bytes: int | None = DEFAULT_CACHE_MAX_BYTES,
        max_entries: int | None = None,
    ) -> None:
        self._max_bytes = max_bytes
        self._max_entries = max_entries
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
        while len(self._entries) > 1 and (
            (self._max_bytes is not None and self._total_bytes > self._max_bytes)
            or (self._max_entries is not None and len(self._entries) > self._max_entries)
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
            _, old_size = self._entries[key]
            self._total_bytes -= old_size
        self._entries[key] = (item, size)
        self._entries.move_to_end(key)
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
    """

    arrays: dict[str, NDArray[Any]] = field(default_factory=dict)
    kept: dict[str, Entry] = field(default_factory=dict)
    cache: MutableMapping[str, Entry] = field(default_factory=LruCache)
    warnings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    computed: set[str] = field(default_factory=set)

    def put(self, fingerprint: str, entry: Entry, *, elapsed_s: float | None = None) -> Entry:
        record = getattr(self.cache, "record", None)
        if callable(record):
            record(fingerprint, entry, elapsed_s)
        else:
            self.cache[fingerprint] = entry
        self.warnings[fingerprint] = entry.warnings
        self.computed.add(fingerprint)
        return entry

    def warned(self, fingerprint: str) -> tuple[str, ...] | None:
        """What the computed result under a fingerprint warned of; None when that is not known here."""
        if fingerprint not in self.warnings and (entry := self.cache.get(fingerprint)) is not None:
            self.warnings[fingerprint] = entry.warnings
        return self.warnings.get(fingerprint)

    def _put_array(self, array: NDArray[Any], *, copy_if_writeable: bool = True) -> str:
        contiguous = np.ascontiguousarray(array)
        owns_fresh = contiguous is not array and contiguous.base is None and contiguous.flags.owndata
        if not owns_fresh and (
            contiguous.base is not None
            or not contiguous.flags.owndata
            or (copy_if_writeable and contiguous.flags.writeable)
        ):
            contiguous = contiguous.copy()
        if contiguous.flags.writeable:
            contiguous.flags.writeable = False
        sha = array_digest(contiguous)
        self.arrays[sha] = contiguous
        return sha

    def intern(self, parameter: Any) -> Any:
        """The parameter as JSON can hold it: arrays and large numeric lists move into the store by digest."""
        if isinstance(parameter, np.ndarray):
            if parameter.dtype.hasobject:
                message = "object-dtype NumPy arrays cannot be stored in Store"
                raise TypeError(message)
            return {MARK: self._put_array(parameter)}
        if isinstance(parameter, np.generic):
            return parameter.item()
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
                {MARK: self._put_array(array, copy_if_writeable=False), AS: AS_LIST}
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
                return found.tolist() if parameter.get(AS) == AS_LIST else found
            return {key: self.resolve(item, extra=extra) for key, item in parameter.items()}
        if isinstance(parameter, (list, tuple)):
            return [self.resolve(item, extra=extra) for item in parameter]
        return parameter
