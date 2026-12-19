"""The Library: versioned assets on disk, found by id and version and checked by content."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from kata.core import value
from kata.core.error import Refused

MARK = "asset"
REF_KEYS = frozenset({MARK, "version", "sha256"})
FILES = {"value": "content.npz", "recipe": "content.json", "code": "content.txt"}


def is_ref(item: Any) -> bool:
    """Whether `item` is an asset reference produced by `Asset.ref`."""
    return (
        isinstance(item, Mapping)
        and item.keys() == REF_KEYS
        and isinstance(item[MARK], str)
        and isinstance(item["version"], int)
        and not isinstance(item["version"], bool)
        and isinstance(item["sha256"], str)
    )


def refs(parameter: Any) -> list[dict[str, Any]]:
    """Every asset reference nested inside a parameter."""
    if is_ref(parameter):
        return [dict(parameter)]
    if isinstance(parameter, Mapping):
        return [found for item in parameter.values() for found in refs(item)]
    if isinstance(parameter, (list, tuple)):
        return [found for item in parameter for found in refs(item)]
    return []


@dataclass(frozen=True)
class Asset:
    """One version of one asset. `content` is a value, a recipe (plain data) or code (text), as `form` says."""

    id: str
    version: int
    kind: str
    form: str
    sha256: str
    source: str
    author: str
    license: str
    public: bool = False
    uses: tuple[tuple[str, int], ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)
    content: Any = field(default=None, compare=False, repr=False)

    @property
    def ref(self) -> dict[str, Any]:
        """How a step parameter names this asset."""
        return {MARK: self.id, "version": self.version, "sha256": self.sha256}


def _form(content: Any) -> str:
    if isinstance(content, str):
        return "code"
    return "recipe" if isinstance(content, dict) else "value"


def _digest(form: str, content: Any) -> str:
    if form == "value":
        return value.digest(content)
    text = content if form == "code" else json.dumps(content, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True, init=False)
class Library:
    """Assets under the folders the agent names, searched in order. Versions are only ever added, to the first."""

    roots: tuple[Path, ...]

    def __init__(self, root: str | Path, *more: str | Path) -> None:
        object.__setattr__(self, "roots", tuple(Path(folder) for folder in (root, *more)))

    def versions(self, id: str) -> list[int]:
        """The versions of `id` across every folder."""
        folders = [root / id for root in self.roots if (root / id).is_dir()]
        return sorted({int(path.name) for folder in folders for path in folder.iterdir() if path.name.isdigit()})

    def add(  # noqa: PLR0913
        self,
        id: str,
        content: Any,
        *,
        kind: str,
        source: str,
        author: str,
        license: str,
        public: bool = False,
        uses: tuple[tuple[str, int], ...] = (),
        extra: Mapping[str, Any] | None = None,
    ) -> Asset:
        """Store content as the next version of `id`."""
        form = _form(content)
        asset = Asset(
            id,
            max(self.versions(id), default=0) + 1,
            kind,
            form,
            _digest(form, content),
            source,
            author,
            license,
            public,
            uses,
            extra or {},
            content,
        )
        folder = self.roots[0] / id / str(asset.version)
        folder.mkdir(parents=True)
        if form == "value":
            value.save(folder / FILES[form], {"": content})
        else:
            (folder / FILES[form]).write_text(content if form == "code" else json.dumps(content, indent=1))
        described = {key: item for key, item in asdict(replace(asset, content=None)).items() if key != "content"}
        (folder / "asset.json").write_text(json.dumps(described, indent=1))
        return asset

    def get(self, id: str, version: int | None = None) -> Asset:
        """One version of an asset, the latest when none is named, from the first folder that holds it.

        Its content must match its recorded check, and every folder that holds it must record the same check.
        """
        versions = self.versions(id)
        version = versions[-1] if version is None and versions else version
        if version not in versions:
            message = f"asset {id} version {version} is not in the Library at {self.roots}; it has versions {versions}"
            raise Refused(message)
        folders = [root / id / str(version) for root in self.roots if (root / id / str(version)).is_dir()]
        found = [json.loads((folder / "asset.json").read_text()) for folder in folders]
        if len({described["sha256"] for described in found}) > 1:
            message = f"asset {id} version {version} has different content in {folders}"
            raise Refused(message)
        folder, described = folders[0], found[0]
        form = described["form"]
        if form == "value":
            content: Any = value.load(folder / FILES[form])[0][""]
        else:
            text = (folder / FILES[form]).read_text()
            content = text if form == "code" else json.loads(text)
        if _digest(form, content) != described["sha256"]:
            message = f"asset {id} version {version} at {folder} no longer matches its recorded sha256"
            raise Refused(message)
        described["uses"] = tuple(tuple(use) for use in described["uses"])
        return Asset(**described, content=content)

    def missing(self, parameter: Any) -> list[tuple[str, int]]:
        """The id and version of each asset the parameter names that the Library does not hold."""
        if is_ref(parameter):
            named = (parameter[MARK], parameter["version"])
            return [] if named[1] in self.versions(named[0]) else [named]
        items = (
            parameter.values()
            if isinstance(parameter, Mapping)
            else parameter
            if isinstance(parameter, (list, tuple))
            else ()
        )
        return list(dict.fromkeys(named for item in items for named in self.missing(item)))

    def resolve(self, parameter: Any) -> Any:
        """The parameter with each asset reference replaced by that asset's content."""
        if isinstance(parameter, Mapping):
            if is_ref(parameter):
                loaded = self.get(parameter[MARK], parameter["version"])
                if loaded.sha256 != parameter["sha256"]:
                    message = (
                        f"asset {loaded.id} version {loaded.version} has sha256 {loaded.sha256}, "
                        f"not {parameter['sha256']} recorded in the recipe"
                    )
                    raise Refused(message)
                return loaded.content
            return {key: self.resolve(item) for key, item in parameter.items()}
        if isinstance(parameter, (list, tuple)):
            return [self.resolve(item) for item in parameter]
        return parameter
