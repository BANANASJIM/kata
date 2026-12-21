"""The recipe as data: ordered steps and uses, and the edits that give a new recipe."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any

from kata.core.error import Refused

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(frozen=True)
class Step:
    """One call of an algorithm.

    `writes` maps each output name to a slot. Data inputs are read three ways, each by parameter name:
    `previous` is a written slot as it was just before this step; `at` is [slot, step id], the slot as it was
    after that step, or just before this one when the step id is None; `live` is a slot as it is now.
    `freeze` holds a fingerprint whose kept value stands in for this step.
    """

    id: str
    algorithm: str
    version: int
    sha256: str
    writes: dict[str, str]
    parameters: dict[str, Any] = field(default_factory=dict)
    previous: dict[str, str] = field(default_factory=dict)
    at: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    live: dict[str, str] = field(default_factory=dict)
    freeze: str | None = None
    note: Any = None


@dataclass(frozen=True)
class Use:
    """A shared recipe brought in whole: one version of a recipe asset, expanded into steps before evaluating.

    `outer` points the shared recipe's outer slots at paths out here; its other slots get `prefix`.
    `changes` edit the shared recipe by its own step ids before it expands: each is {"revise": id, "parameters":
    {...}}, {"remove": id}, {"replace": id, "step": {...}} or {"add": {...}, "after": id}.
    """

    id: str
    recipe: str
    version: int
    sha256: str
    parameters: dict[str, Any] = field(default_factory=dict)
    prefix: str = ""
    outer: dict[str, str] = field(default_factory=dict)
    changes: tuple[dict[str, Any], ...] = ()


type Entry = Step | Use


def entry(data: dict[str, Any]) -> Entry:
    if "recipe" in data:
        return Use(**{**data, "changes": tuple(data.get("changes", ()))})
    return Step(**{**data, "at": {name: tuple(read) for name, read in data.get("at", {}).items()}})


@dataclass(frozen=True)
class Recipe:
    """The ordered sequence of steps and shared-recipe uses that defines a character build."""

    standard: int
    entries: tuple[Entry, ...] = ()

    def _index(self, id: str) -> int:
        for index, item in enumerate(self.entries):
            if item.id == id:
                return index
        message = f"no entry {id!r} in the recipe; it has {[item.id for item in self.entries]}"
        raise Refused(message)

    def get(self, id: str) -> Entry:
        return self.entries[self._index(id)]

    def append(self, item: Entry) -> Recipe:
        if any(other.id == item.id for other in self.entries):
            message = f"the recipe already has an entry {item.id!r}; give this one another id"
            raise Refused(message)
        return replace(self, entries=(*self.entries, item))

    def extend(self, items: Iterable[Entry]) -> Recipe:
        """The recipe with `items` appended in order."""
        added = tuple(items)
        if not added:
            return self
        seen = {other.id for other in self.entries}
        for item in added:
            if item.id in seen:
                message = f"the recipe already has an entry {item.id!r}; give this one another id"
                raise Refused(message)
            seen.add(item.id)
        return replace(self, entries=(*self.entries, *added))

    def revise(self, id: str, **fields: Any) -> Recipe:
        """The entry with some fields replaced."""
        index = self._index(id)
        return replace(
            self, entries=(*self.entries[:index], replace(self.entries[index], **fields), *self.entries[index + 1 :])
        )

    def remove(self, id: str) -> Recipe:
        index = self._index(id)
        return replace(self, entries=self.entries[:index] + self.entries[index + 1 :])

    def move(self, id: str, *, before: str | None = None) -> Recipe:
        """The entry moved to just before another, or to the end."""
        item, rest = self.get(id), self.remove(id)
        index = len(rest.entries) if before is None else rest._index(before)  # noqa: SLF001
        return replace(self, entries=(*rest.entries[:index], item, *rest.entries[index:]))

    def truncate(self, id: str) -> Recipe:
        """The recipe keeping entries up to and including `id`."""
        return replace(self, entries=self.entries[: self._index(id) + 1])

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Recipe:
        return cls(data["standard"], tuple(entry(item) for item in data["entries"]))
