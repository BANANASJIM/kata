"""Immutable NumPy storage shared by values, recipe parameters and the store."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Never, override

import numpy as np
from numpy.typing import NDArray


class _Buffer(np.ndarray[tuple[int, ...], np.dtype[Any]]):
    """Bytes prevent writes, but NumPy also permits in-place edits to the array descriptor."""

    __slots__ = ()

    @override
    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"shape", "dtype", "strides"}:
            message = f"cannot change {name} on an immutable array"
            raise ValueError(message)
        super().__setattr__(name, value)

    @override
    def resize(self, *_shape: Any, **_kwargs: Any) -> Never:
        message = "cannot resize an immutable array"
        raise ValueError(message)

    @override
    def setflags(self, write: bool | None = None, align: bool | None = None, uic: bool | None = None) -> None:
        if write:
            message = "cannot set WRITEABLE on an immutable array"
            raise ValueError(message)
        super().setflags(write=write, align=align, uic=uic)

    @override
    def copy(self, order: Any = "C") -> Any:
        return np.asarray(self).copy(order)

    @override
    def __array_wrap__(self, array: NDArray[Any], context: Any = None, return_scalar: bool = False, /) -> Any:
        result = np.asarray(array)
        return result[()] if return_scalar else result


def check_storage_dtype(dtype: np.dtype[Any], *, path: str = "$") -> None:
    # NumPy represents records, subarrays and raw voids as |V<size>, omitting the field layout.
    if dtype.kind == "V":
        message = f"{path}: structured and void dtypes cannot be stored; use separate named arrays"
        raise TypeError(message)


def plain_scalar(item: np.generic, *, path: str = "$") -> Any:
    check_storage_dtype(item.dtype, path=path)
    # At nanosecond precision .item() discards time units and returns an ordinary integer.
    if item.dtype.kind in ("m", "M"):
        message = f"{path}: convert {item.dtype} to an explicit number or string before storing plain data"
        raise TypeError(message)
    return item.item()


def arrays_equal(left: object, right: object) -> bool:
    return (
        isinstance(left, np.ndarray)
        and isinstance(right, np.ndarray)
        and left.dtype == right.dtype
        and left.shape == right.shape
        and np.array_equal(left, right)
    )


@dataclass(frozen=True, slots=True, eq=False)
class _Slot:
    data: bytes = field(repr=False)
    shape: tuple[int, ...]
    dtype: np.dtype[Any]
    _digest: bytes | None = field(init=False, default=None, repr=False)

    def _content_digest(self) -> bytes:
        digest = self._digest
        if digest is None:
            digest = hashlib.sha256(self.data).digest()
            object.__setattr__(self, "_digest", digest)
        return digest

    def same_content(self, other: _Slot) -> bool:
        """Only shortcut dtypes whose identical bytes imply equality in a receipt."""
        return (
            self.dtype == other.dtype
            and self.shape == other.shape
            and self.dtype.kind in "biufUS"
            and (self.data is other.data or self._content_digest() == other._content_digest())
        )

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        return self is other or (isinstance(other, _Slot) and arrays_equal(self.view(), other.view()))

    def view(self) -> NDArray[Any]:
        # A caller can bypass subclass overrides with ndarray.resize or replace the entire pickle state.
        return np.ndarray(self.shape, dtype=self.dtype, buffer=self.data).view(_Buffer)


def snapshot(array: NDArray[Any]) -> _Slot:
    """Own the bytes and metadata independently of any exposed NumPy descriptor."""
    check_storage_dtype(array.dtype)
    if array.dtype.hasobject:
        message = "object dtype cannot be stored in an immutable array"
        raise TypeError(message)
    if isinstance(array, _Buffer) and isinstance(array.base, np.ndarray):
        data = array.base.base
        if isinstance(data, bytes) and array.flags.c_contiguous and array.nbytes == len(data):
            return _Slot(data, array.shape, array.dtype)
    return _Slot(array.tobytes(), array.shape, array.dtype)


@dataclass(frozen=True, slots=True, eq=False)
class _ArrayTable(Mapping[str, NDArray[Any]]):
    slots: Mapping[str, _Slot]

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _ArrayTable):
            return self is other or self.slots == other.slots
        return (
            isinstance(other, Mapping)
            and self.keys() == other.keys()
            and all(arrays_equal(self[name], other[name]) for name in self)
        )

    def __getitem__(self, name: str) -> NDArray[Any]:
        return self.slots[name].view()

    def __iter__(self) -> Iterator[str]:
        return iter(self.slots)

    def __len__(self) -> int:
        return len(self.slots)

    def __contains__(self, name: object) -> bool:
        return name in self.slots
