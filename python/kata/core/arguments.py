"""Scalar constraints shared by registered functions and the structured data they parse."""

from __future__ import annotations

import math
import reprlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Never, TypedDict, get_args

import numpy as np


@dataclass(frozen=True, kw_only=True)
class Range:
    """Bounds for an Annotated int or finite float. A missing endpoint is unbounded."""

    ge: float | None = None
    gt: float | None = None
    le: float | None = None
    lt: float | None = None
    whole: bool = False

    def __repr__(self) -> str:
        args = ", ".join(f"{key}={val}" for key, val in vars(self).items() if val is not None and val is not False)
        return f"Range({args})"

    @property
    def _ends(self) -> tuple[float | None, float | None]:
        return self.ge if self.ge is not None else self.gt, self.le if self.le is not None else self.lt

    def validate(self, *, integer: bool) -> None:
        if (self.ge is not None and self.gt is not None) or (self.le is not None and self.lt is not None):
            message = f"conflicting bounds in {self!r}"
            raise ValueError(message)
        low, high = self._ends
        if any(
            v is not None and (isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v))
            for v in (low, high)
        ):
            message = f"bounds must be finite numbers in {self!r}"
            raise ValueError(message)
        if low is None or high is None:
            return
        if integer or self.whole:
            low = math.ceil(low) if self.ge is not None else math.floor(low) + 1
            high = math.floor(high) if self.le is not None else math.ceil(high) - 1
            empty = low > high
        else:
            empty = low > high or (low == high and (self.gt is not None or self.lt is not None))
        if empty:
            message = f"no permitted values in {self!r}"
            raise ValueError(message)

    def __contains__(self, value: float) -> bool:
        return (
            (not self.whole or value.is_integer())
            and (self.ge is None or value >= self.ge)
            and (self.gt is None or value > self.gt)
            and (self.le is None or value <= self.le)
            and (self.lt is None or value < self.lt)
        )

    def interval(self) -> str:
        low, high = self._ends
        if low is not None and high is not None:
            left = "[" if self.ge is not None else "("
            right = "]" if self.le is not None else ")"
            return f"{left}{low}, {high}{right}"
        if low is not None:
            return f"{'>=' if self.ge is not None else '>'} {low}"
        if high is not None:
            return f"{'<=' if self.le is not None else '<'} {high}"
        return ""

    def __str__(self) -> str:
        return f"integer-valued {self.interval()}".strip() if self.whole else self.interval()


ABOVE_ZERO = Range(gt=0)
AT_LEAST_ZERO = Range(ge=0)
UNIT = Range(ge=0, le=1)

Finite = Annotated[float, Range()]


@dataclass(frozen=True)
class Length:
    """Fixed number of entries in a sequence that callers can also pass as a list."""

    count: int


Vec3 = Annotated[Sequence[Finite], Length(3)]
Positive = Annotated[float, ABOVE_ZERO]
NonNegative = Annotated[float, AT_LEAST_ZERO]
UnitInterval = Annotated[float, UNIT]
Int32 = Annotated[int, Range(ge=np.iinfo(np.int32).min, le=np.iinfo(np.int32).max)]
UInt64 = Annotated[int, Range(ge=0, le=np.iinfo(np.uint64).max)]
PositiveInt = Annotated[int, Range(ge=1)]
NonNegativeInt = Annotated[int, AT_LEAST_ZERO]


type AxisName = Literal["x", "y", "z"]


class Turn(TypedDict):
    """A turn about an axis (`[x, y, z]` or `"x"`, `"y"`, `"z"`) in degrees."""

    axis: Sequence[float] | AxisName
    degrees: float


class EulerTurn(TypedDict, total=False):
    """Angles in degrees about `x`, `y`, `z` (`R_z * R_y * R_x`, X then Y then Z). Give one or more."""

    x: float
    y: float
    z: float


class Plane(TypedDict):
    """A plane by a point on it and its normal."""

    origin: Sequence[float]
    normal: Sequence[float]


def _wrong(name: str, expected: str, given: Any, *, wrong_type: bool = False) -> Never:
    message = f"{name} must be {expected}, got {reprlib.repr(given)}"
    if wrong_type:
        message += f" ({type(given).__name__})"
        raise TypeError(message)
    raise ValueError(message)


@dataclass(frozen=True)
class Constraint:
    kind: type = object
    bounds: Range | None = None
    options: tuple[Any, ...] = ()
    optional: bool = False
    size: int | None = None
    fields: Mapping[str, Constraint] | None = None
    items: Constraint | None = None
    values: Constraint | None = None
    preserve_number: bool = False
    alternatives: tuple[type, ...] = ()

    @classmethod
    def literal(cls, *hints: Any, optional: bool = False) -> Constraint:
        # Literal distinguishes True from 1, including across unions of aliases.
        choices = dict.fromkeys((type(item), item) for hint in hints for item in get_args(hint))
        return cls(options=tuple(item for _, item in choices), optional=optional)

    @property
    def expected(self) -> str:
        labels = []
        if self.kind is not object:
            label = {int: "an integer", float: "a finite real number", bool: "a bool"}[self.kind]
            if self.bounds and self.bounds.whole and self.kind is float:
                label = "an integer-valued finite real number"
            if self.bounds and (interval := self.bounds.interval()):
                label += f" in {interval}" if interval.startswith(("[", "(")) else f" {interval}"
            labels.append(label)
        if self.fields:
            labels.append("a mapping")
        if self.items:
            if self.size is not None:
                labels.append(f"a sequence of {self.size} components, each {self.items.expected}")
            else:
                labels.append(
                    "a sequence of such numbers"
                    if labels
                    else f"a sequence with each item matching {self.items.expected}"
                )
        if self.values:
            labels.append(
                "a mapping of such numbers" if labels else f"a mapping with each value matching {self.values.expected}"
            )
        labels.extend(kind.__name__ for kind in self.alternatives)
        if self.options:
            choices = [*self.options, None] if self.optional else list(self.options)
            labels.append(f"one of {choices}")
        elif self.optional:
            labels.append("None")
        return " or ".join(labels)

    def check(self, name: str, given: Any, *, owner: str = "") -> Any:
        if given is None and self.optional:
            return None
        if isinstance(given, Mapping):
            if self.fields:
                # Records can be echoed in reports. Preserve their original numbers and containers.
                for key, rule in self.fields.items():
                    if key in given:
                        rule.check(f"{name}.{key}", given[key], owner=owner)
                return given
            if self.values:
                return {
                    key: self.values.check(f"{name}[{reprlib.repr(key)}]", item, owner=owner)
                    for key, item in given.items()
                }
        if self.items and (
            (isinstance(given, Sequence) and not isinstance(given, str | bytes | bytearray))
            or (isinstance(given, np.ndarray) and given.ndim)
        ):
            if self.size is not None and len(given) != self.size:
                label = f"parameter {name!r} of {owner!r}" if owner else name
                message = f"{label} must have {self.size} components, got {len(given)} in {reprlib.repr(given)}"
                raise ValueError(message)
            items = [self.items.check(f"{name}[{i}]", item, owner=owner) for i, item in enumerate(given)]
            return tuple(items) if isinstance(given, tuple) else items
        if self.alternatives and isinstance(given, self.alternatives):
            return given
        label = f"parameter {name!r} of {owner!r}" if owner else name
        return self._single(label, given)

    def _single(self, name: str, given: Any) -> Any:
        scalar = isinstance(given, np.generic) or (isinstance(given, np.ndarray) and given.ndim == 0)
        value = given.item() if scalar and given.dtype.kind in "iufbU" else given
        if self.options:
            if any(type(value) is type(opt) and value == opt for opt in self.options):
                return value
            if self.kind is object or isinstance(value, str):
                _wrong(name, self.expected, given)
        if self.kind is object:
            _wrong(name, self.expected, given, wrong_type=True)
        return self._scalar(name, given, value)

    def _scalar(self, name: str, given: Any, value: Any) -> Any:
        if self.kind is bool:
            if not isinstance(value, bool):
                _wrong(name, self.expected, given, wrong_type=True)
            return value
        if isinstance(value, bool) or not isinstance(value, int if self.kind is int else (int, float, np.floating)):
            _wrong(name, self.expected, given, wrong_type=True)
        try:
            value = int(value) if self.preserve_number and isinstance(value, int) else self.kind(value)
        except OverflowError:
            _wrong(name, self.expected, given)
        if (isinstance(value, float) and not math.isfinite(value)) or (self.bounds and value not in self.bounds):
            _wrong(name, self.expected, given)
        return given if self.preserve_number else value


def real(value: Any, name: str, bounds: Range | None = None) -> float:
    return float(Constraint(float, bounds).check(name, value))


def reals(values: Any, name: str, bounds: Range | None = None) -> list[float]:
    """One scalar or a sequence, with the offending index in any error."""
    if np.isscalar(values):
        return [real(values, name, bounds)]
    rule = Constraint(float, bounds)
    return [rule.check(f"{name}[{i}]", value) for i, value in enumerate(values)]


def integer(value: Any, name: str, bounds: Range | None = None) -> int:
    return int(Constraint(int, bounds).check(name, value))
