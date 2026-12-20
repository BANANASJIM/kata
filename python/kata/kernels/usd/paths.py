from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

_SEPARATORS = frozenset({"/", ".", "-", " "})
_MAX_LATIN1 = 0xFF
_MAX_BMP = 0xFFFF


def is_valid_identifier(name: str) -> bool:
    """Whether `name` is already a valid OpenUSD Sdf identifier (`[A-Za-z_][A-Za-z0-9_]*`)."""
    if not name:
        return False
    first = name[0]
    if first != "_" and not (first.isascii() and first.isalpha()):
        return False
    return all(ch == "_" or (ch.isascii() and ch.isalnum()) for ch in name)


def escape_identifier(raw: str, *, fallback: str = "prim") -> str:
    """Escape an arbitrary string into a valid OpenUSD identifier."""
    if not raw:
        return fallback
    parts: list[str] = []
    for ch in raw:
        if ch == "_" or (ch.isascii() and ch.isalnum()):
            parts.append(ch)
        elif ch in _SEPARATORS:
            parts.append("_")
        else:
            code = ord(ch)
            if code <= _MAX_LATIN1:
                parts.append(f"_x{code:02X}_")
            elif code <= _MAX_BMP:
                parts.append(f"_u{code:04X}_")
            else:
                parts.append(f"_U{code:08X}_")
    result = "".join(parts)
    if not result:
        return fallback
    if result[0].isdigit():
        return f"_{result}"
    return result


class ScopeNamer:
    """Deterministic two-pass per-scope USD identifier namer independent of insertion order."""

    def __init__(
        self,
        names: Iterable[str] = (),
        *,
        fallback: str = "prim",
        reserved: Iterable[str] = (),
    ) -> None:
        self._fallback = fallback
        self._taken: set[str] = set(reserved)
        self._mapping: dict[str, str] = {}
        if names:
            self.assign(names)

    def assign(self, names: Iterable[str]) -> dict[str, str]:
        """Assign collision-free USD identifiers to a collection of raw names in two deterministic passes."""
        unique = sorted(set(names))
        assigned = self.assign_keyed((raw, raw) for raw in unique)
        self._mapping.update(assigned)
        return assigned

    def assign_keyed[K](self, items: Iterable[tuple[K, str]]) -> dict[K, str]:
        """Assign collision-free USD identifiers to `(key, raw_name)` pairs in two deterministic passes."""
        ordered = sorted(items, key=lambda pair: (pair[1], str(pair[0])))
        result: dict[K, str] = {}

        # Pass 1: reserve already-valid identifiers verbatim.
        for key, raw in ordered:
            if is_valid_identifier(raw) and raw not in self._taken:
                result[key] = raw
                self._taken.add(raw)

        # Pass 2: escape remaining names and resolve collisions with _2, _3, ... suffixes.
        for key, raw in ordered:
            if key in result:
                continue
            base = escape_identifier(raw, fallback=self._fallback)
            candidate = base
            suffix = 2
            while candidate in self._taken:
                candidate = f"{base}_{suffix}"
                suffix += 1
            result[key] = candidate
            self._taken.add(candidate)

        return result

    def __getitem__(self, raw: str) -> str:
        return self._mapping[raw]

    def get(self, raw: str, default: str | None = None) -> str | None:
        return self._mapping.get(raw, default)

    @property
    def mapping(self) -> dict[str, str]:
        return dict(self._mapping)
