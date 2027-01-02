"""Whether the keys of a nested argument are those that its type has, told in the same words for every parameter."""

from __future__ import annotations

import difflib
import reprlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(eq=False)
class Record:
    """A mapping with a key for each field of its type. `fields` has what each holds, None where no records are."""

    fields: dict[str, Shape | None] = field(default_factory=dict)
    required: frozenset[str] = frozenset()


@dataclass(eq=False)
class Shape:
    """Where a type has records: the type itself, one of them, or what it holds by name, in a row or at each place."""

    records: list[Record] = field(default_factory=list)
    named: Shape | None = None
    # A mapping from names to what has no records is allowed besides the records.
    names: bool = False
    items: Shape | None = None
    places: tuple[Shape | None, ...] = ()
    # Something that is no mapping can be given in place of a record.
    others: bool = False


class Wrong(NamedTuple):
    place: str
    text: str
    # How well the keys of the mapping fit the record otherwise, to tell which of several was meant.
    fits: float = 0
    # The key of the record that is not there, if that is what is wrong.
    missing: str = ""
    error: type[Exception] = ValueError


def no_key(key: str, known: Iterable[str]) -> str:
    """What to say of a key that is none of those known."""
    names = list(known)
    close = difflib.get_close_matches(key, names, n=1)
    hint = f"; did you mean {close[0]!r}?" if close else "."
    return f"has no key {key!r}{hint} It takes {', '.join(names)}"


def find_wrong(shape: Shape | None, given: Any, place: str) -> Wrong | None:
    """The first mapping in an argument whose keys no record of its type has, or that lacks one."""
    if shape is None:
        return None
    if isinstance(given, Mapping):
        return _in_mapping(shape, given, place)
    if shape.records and not shape.others and given is not None:
        return Wrong(place, f"is a mapping with {_choices(shape.records)}, got {reprlib.repr(given)}", error=TypeError)
    if isinstance(given, Sequence) and not isinstance(given, str | bytes | bytearray):
        places = shape.places if len(shape.places) == len(given) else (shape.items,) * len(given)
        for index, (inner, item) in enumerate(zip(places, given, strict=True)):
            if wrong := find_wrong(inner, item, f"{place}[{index}]"):
                return wrong
    return None


def _in_mapping(shape: Shape, given: Mapping[Any, Any], place: str) -> Wrong | None:
    found = []
    for record in shape.records:
        wrong = _in_record(record, given, place)
        if wrong is None:
            return None
        found.append(wrong)
    # Names that the caller chose. A mapping that has a key of a record was meant to be that.
    if not any(given.keys() & record.fields.keys() for record in shape.records):
        if shape.names:
            return None
        if shape.named is not None:
            pairs = ((f"{place}.{name}", item) for name, item in given.items())
            return next((wrong for at, item in pairs if (wrong := find_wrong(shape.named, item, at))), None)
    return _closest(shape.records, found, given, place) if found else None


def _closest(records: Sequence[Record], found: Sequence[Wrong], given: Mapping[Any, Any], place: str) -> Wrong:
    """What is wrong with the record that was most likely meant, or with those that are equally likely."""
    best = max(wrong.fits for wrong in found)
    meant = [(wrong, record) for wrong, record in zip(found, records, strict=True) if wrong.fits == best]
    wrong, text = meant[0][0], meant[0][0].text
    if wrong.place != place:
        return wrong
    if len(meant) > 1:
        told = text.partition(" It takes ")[0]
        if all(wrong.missing for wrong, _ in meant):
            told = f"needs {' or '.join(repr(wrong.missing) for wrong, _ in meant)}."
        text = f"{told} It takes {_choices([record for _, record in meant])}"
    inner = (key for key, item in given.items() if any(_is_record(record, item) for record in records))
    if not best and (key := next(inner, None)) is not None:
        text += f". Give only what {key!r} has"
    return wrong._replace(text=text)


def _choices(records: Iterable[Record]) -> str:
    return " or ".join(", ".join(record.fields) for record in records)


def _is_record(record: Record, given: Any) -> bool:
    return isinstance(given, Mapping) and bool(given) and _in_record(record, given, "") is None


def _in_record(record: Record, given: Mapping[Any, Any], place: str) -> Wrong | None:
    fits = len(given.keys() & record.fields.keys())
    for key in given:
        if key not in record.fields:
            words = no_key(str(key), record.fields)
            return Wrong(place, words, fits + ("did you mean" in words) / 2)
    if missing := sorted(record.required - given.keys()):
        return Wrong(place, f"needs {missing[0]!r}. It takes {', '.join(record.fields)}", fits, missing[0])
    for key, item in given.items():
        if wrong := find_wrong(record.fields[key], item, f"{place}.{key}"):
            return wrong._replace(fits=fits + 1)
    return None
