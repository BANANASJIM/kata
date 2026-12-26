"""The recipe as data: ordered steps and uses, and the edits that give a new recipe."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from kata.core.error import Refused

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


@dataclass(frozen=True)
class Step:
    """One call of an algorithm.

    `writes` maps each output name to a slot. Data inputs are read three ways, each by parameter name:
    `previous` is a written slot as it was just before this step; `at` is [slot, step id], the slot as it was
    after that step, or just before this one when the step id is None; `live` is a slot as it is now.
    `freeze` is the content check of the kept value that stands in for this step.
    """

    id: str
    algorithm: str
    version: int = 1
    sha256: str = ""
    writes: dict[str, str] = field(default_factory=dict)
    origin: Literal["builtin", "library"] = "builtin"
    parameters: dict[str, Any] = field(default_factory=dict)
    previous: dict[str, str] = field(default_factory=dict)
    at: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    live: dict[str, str] = field(default_factory=dict)
    sequences: dict[str, tuple[tuple[str, Any], ...]] = field(default_factory=dict)
    freeze: str | None = None
    note: Any = None
    source: tuple[str, ...] = field(default=(), compare=False)

    def wanted_reads(self, index: Mapping[str, int], horizon: int) -> dict[str, tuple[str, int, int]]:
        """Each input's slot, read position and live horizon, including grouped reads."""
        prior = index[self.id] - 1
        wanted = {name: (slot, prior, horizon) for name, slot in self.previous.items()}
        for name, (slot, at) in self.at.items():
            cut = prior if at is None else index[at]
            wanted[name] = (slot, cut, cut)
        wanted |= {name: (slot, horizon, horizon) for name, slot in self.live.items()}
        for name, entries in self.sequences.items():
            for pos, (kind, target) in enumerate(entries):
                rkey = f"{name}[{pos}]"
                if kind == "at":
                    slot, at = target
                    cut = prior if at is None else index[at]
                    wanted[rkey] = (slot, cut, cut)
                elif kind == "live":
                    wanted[rkey] = (target, horizon, horizon)
        return wanted

    def latest_reads(self, index: Mapping[str, int]) -> dict[str, tuple[int, str]]:
        """The latest read of each slot. A historical reference must not displace a more recent edit."""
        latest: dict[str, tuple[int, str]] = {}
        for name, (slot, cut, _) in self.wanted_reads(index, len(index) - 1).items():
            if slot not in latest or (cut, name) > latest[slot]:
                latest[slot] = cut, name
        return latest

    def edits(self, index: Mapping[str, int]) -> dict[str, str]:
        """Which outputs edit an input in its own slot."""
        inputs = self.latest_reads(index)
        return {out: inputs[slot][1] for out, slot in self.writes.items() if slot in inputs}

    def fingerprint(self, code: str, reads: Mapping[str, str], index: Mapping[str, int]) -> tuple[str, str]:
        """The cache key and the exact text it describes, shared by evaluation and cache collection."""
        described: list[Any] = [
            self.origin,
            self.algorithm,
            self.version,
            code,
            sorted(self.writes),
            self.parameters,
            self.edits(index),
            reads,
        ]
        if self.sequences:
            described.append(
                {
                    name: [
                        target if kind == "asset" else f"{name}[{pos}]" for pos, (kind, target) in enumerate(entries)
                    ]
                    for name, entries in self.sequences.items()
                }
            )
        text = json.dumps(described, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest(), text


@dataclass(frozen=True)
class Use:
    """A shared recipe brought in whole: one version of a recipe asset, expanded into steps before evaluating.

    `outer` points the shared recipe's outer slots at paths out here; its other slots get `prefix`.
    `changes` edit the shared recipe by its own step ids before it expands: each is {"revise": id, "parameters":
    {...}}, {"remove": id}, {"replace": id, "step": {...}}, {"add": {...}, "after": id} or {"freeze": id, "kept":
    name, "note": note}, which sets the `freeze`, and the `note` when it has one, of a step at any depth once all is
    expanded.
    """

    id: str
    recipe: str
    version: int = 1
    sha256: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    prefix: str = ""
    outer: dict[str, str] = field(default_factory=dict)
    changes: tuple[dict[str, Any], ...] = ()
    source: tuple[str, ...] = field(default=(), compare=False)


type Entry = Step | Use


def _sequence_from_json(items: Iterable[Mapping[str, Any]]) -> tuple[tuple[str, Any], ...]:
    out: list[tuple[str, Any]] = []
    for item in items:
        if "at" in item:
            out.append(("at", (item["at"][0], item["at"][1])))
        elif "live" in item:
            out.append(("live", item["live"]))
        else:
            out.append(("asset", deepcopy(dict(item["asset"]))))
    return tuple(out)


def _sequence_to_json(items: tuple[tuple[str, Any], ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for kind, item in items:
        if kind == "at":
            out.append({"at": [item[0], item[1]]})
        elif kind == "live":
            out.append({"live": item})
        else:
            out.append({"asset": deepcopy(item)})
    return out


def _source_from_json(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        return (raw,)
    if not isinstance(raw, (list, tuple)):
        message = f"recipe entry 'source' must be a list of strings, got {type(raw).__name__}"
        raise Refused(message)
    return tuple(str(item) for item in raw)


def entry(data: Mapping[str, Any], *, algorithms: Mapping[str, str] | None = None) -> Entry:
    if "recipe" in data:
        return Use(
            id=data["id"],
            recipe=data["recipe"],
            version=data.get("version", 1),
            sha256=data.get("sha256", ""),
            parameters=deepcopy(dict(data.get("parameters", {}))),
            prefix=data.get("prefix", ""),
            outer=dict(data.get("outer", {})),
            changes=tuple(deepcopy(dict(change)) for change in data.get("changes", ())),
            source=_source_from_json(data.get("source")),
        )
    origin = data.get("origin", "builtin")
    if origin not in ("builtin", "library"):
        message = f"step {data['id']!r} has invalid origin {origin!r}, expected 'builtin' or 'library'"
        raise Refused(message)
    version = data.get("version", 1)
    key = f"{data['algorithm']}@{version}"
    sha256 = data["sha256"] if "sha256" in data else (algorithms or {}).get(key, "")
    return Step(
        id=data["id"],
        algorithm=data["algorithm"],
        origin=origin,
        version=version,
        sha256=sha256,
        writes=dict(data.get("writes", {})),
        parameters=deepcopy(dict(data.get("parameters", {}))),
        previous=dict(data.get("previous", {})),
        at={name: (read[0], read[1]) for name, read in data.get("at", {}).items()},
        live=dict(data.get("live", {})),
        sequences={name: _sequence_from_json(items) for name, items in data.get("sequences", {}).items()},
        freeze=data.get("freeze"),
        note=deepcopy(data.get("note")),
        source=_source_from_json(data.get("source")),
    )


def frozen_notes(steps: Iterable[Step]) -> dict[str, Any]:
    """Each active freeze in expansion order, including those without a note."""
    return {step.id: step.note for step in steps if step.freeze}


def local_freezes(entries: Iterable[Entry]) -> dict[str, str]:
    """Frozen steps supplied by this recipe, including explicit edits inside its uses."""
    found: dict[str, str] = {}
    for item in entries:
        if isinstance(item, Step):
            if item.freeze:
                found[item.id] = item.freeze
            continue
        found.update(_use_freezes(item))
    return found


def _use_freezes(item: Use) -> dict[str, str]:
    inserted: dict[str, Entry] = {}
    overrides: dict[str, str | None] = {}
    for change in item.changes:
        if "freeze" in change:
            overrides[change["freeze"]] = change["kept"]
        elif "remove" in change:
            inserted.pop(change["remove"], None)
        elif "add" in change or "replace" in change:
            if "replace" in change:
                inserted.pop(change["replace"], None)
            added = entry(change["step"] if "replace" in change else change["add"])
            inserted[added.id] = added
    local = local_freezes(inserted.values())
    return {f"{item.id}/{name}": sha for name, sha in (local | overrides).items() if sha}


def _strip_entry_source(entry_dict: dict[str, Any]) -> None:
    entry_dict.pop("source", None)
    nested = entry_dict.get("changes")
    if isinstance(nested, list):
        for nested_change in nested:
            if isinstance(nested_change, dict):
                for key in ("add", "step"):
                    if isinstance(nested_change.get(key), dict):
                        _strip_entry_source(nested_change[key])


def _change_to_json(change: Mapping[str, Any], *, include_source: bool) -> dict[str, Any]:
    copied = deepcopy(dict(change))
    if not include_source:
        for key in ("add", "step"):
            if isinstance(copied.get(key), dict):
                _strip_entry_source(copied[key])
    return copied


def _use_to_json(item: Use, *, include_source: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"id": item.id, "recipe": item.recipe}
    if item.version != 1:
        out["version"] = item.version
    if item.sha256:
        out["sha256"] = item.sha256
    if item.parameters:
        out["parameters"] = deepcopy(item.parameters)
    if item.prefix:
        out["prefix"] = item.prefix
    if item.outer:
        out["outer"] = dict(item.outer)
    if item.changes:
        out["changes"] = [_change_to_json(change, include_source=include_source) for change in item.changes]
    if include_source and item.source:
        out["source"] = list(item.source)
    return out


def _step_to_json(item: Step, algorithms: Mapping[str, str], *, include_source: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"id": item.id, "algorithm": item.algorithm}
    if item.origin != "builtin":
        out["origin"] = item.origin
    if item.version != 1:
        out["version"] = item.version
    key = f"{item.algorithm}@{item.version}"
    if item.sha256 != algorithms.get(key, ""):
        out["sha256"] = item.sha256
    out["writes"] = dict(item.writes)
    optional: tuple[tuple[str, Any], ...] = (
        ("parameters", deepcopy(item.parameters) if item.parameters else None),
        ("previous", dict(item.previous) if item.previous else None),
        ("at", {name: [slot, step_id] for name, (slot, step_id) in item.at.items()} if item.at else None),
        ("live", dict(item.live) if item.live else None),
        (
            "sequences",
            {name: _sequence_to_json(items) for name, items in item.sequences.items()} if item.sequences else None,
        ),
        ("freeze", item.freeze),
        ("note", deepcopy(item.note) if item.note is not None else None),
        ("source", list(item.source) if include_source and item.source else None),
    )
    out.update({name: val for name, val in optional if val is not None})
    return out


def _entry_to_json(item: Entry, algorithms: Mapping[str, str], *, include_source: bool = True) -> dict[str, Any]:
    return (
        _use_to_json(item, include_source=include_source)
        if isinstance(item, Use)
        else _step_to_json(item, algorithms, include_source=include_source)
    )


def format_json(data: Mapping[str, Any]) -> str:
    """Serialize a recipe mapping as compact JSON with one entry per line."""
    entries = data.get("entries")
    if not isinstance(entries, (list, tuple)) or not entries:
        return json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
    meta = {key: item for key, item in data.items() if key != "entries"}
    prefix = json.dumps(meta, separators=(",", ":"), allow_nan=False)[:-1]
    sep = "," if meta else ""
    lines = ",\n".join(json.dumps(item, separators=(",", ":"), allow_nan=False) for item in entries)
    return f'{prefix}{sep}"entries":[\n{lines}\n]}}\n'


@dataclass(frozen=True)
class Recipe:
    """The ordered sequence of steps and shared-recipe uses that defines a character build.

    `attributes` and `protocol` are the versions of the attribute table and the delivery protocol it was written for.
    """

    attributes: int
    protocol: int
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
        """The entry with some fields replaced.

        Moving a step or a use to another `version` takes the `sha256` of that version as well.
        """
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

    def to_json(self, *, include_source: bool = True) -> dict[str, Any]:
        seen: dict[str, str] = {}
        for item in self.entries:
            if isinstance(item, Step) and item.sha256:
                seen.setdefault(f"{item.algorithm}@{item.version}", item.sha256)
        algorithms = dict(sorted(seen.items()))
        out: dict[str, Any] = {"attributes": self.attributes, "protocol": self.protocol}
        if algorithms:
            out["algorithms"] = algorithms
        out["entries"] = [_entry_to_json(item, algorithms, include_source=include_source) for item in self.entries]
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Recipe:
        algorithms = data.get("algorithms")
        entries = tuple(entry(item, algorithms=algorithms) for item in data["entries"])
        return cls(data["attributes"], data["protocol"], entries)
