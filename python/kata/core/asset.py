"""The Library: versioned assets on disk, found by id and version and checked by content."""

from __future__ import annotations

import copy
import errno
import functools
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from kata.core import code, value
from kata.core.error import Refused

MARK = "asset"
REF_KEYS = frozenset({MARK, "version", "sha256"})
FILES = {"value": "content.npz", "recipe": "content.json", "code": "content.txt", "text": "content.txt"}
_DIGEST_CACHE_SIZE = 4096
type _FileSig = tuple[int, int, int, int, int]
type _DiskSig = tuple[tuple[Path, ...], tuple[_FileSig, ...], _FileSig]


def _file_sig(path: Path) -> _FileSig | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@functools.lru_cache(maxsize=_DIGEST_CACHE_SIZE)
def _inspect_value(path: Path, _sig: _FileSig) -> tuple[str, dict[str, Any]]:
    return value.file_digest(path), value.metadata(path)[""]


@functools.lru_cache(maxsize=_DIGEST_CACHE_SIZE)
def _recorded(described: Path, _sig: _FileSig) -> tuple[str, str]:
    try:
        meta = json.loads(described.read_text())
        return str(meta["sha256"]), str(meta["form"])
    except (OSError, ValueError, KeyError, TypeError):
        return "", ""


def _disk_sig(folders: tuple[Path, ...], form: str) -> _DiskSig | None:
    if form == "code":
        return None  # Verify every sibling before reusing compiled code.
    meta_sigs: list[_FileSig] = []
    for folder in folders:
        sig = _file_sig(folder / "asset.json")
        if sig is None:
            return None
        meta_sigs.append(sig)
    content_sig = _file_sig(folders[0] / FILES[form])
    if content_sig is None:
        return None
    return (folders, tuple(meta_sigs), content_sig)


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
    """One version of one asset. `content` is a value, recipe, text or code bundle, as `form` says."""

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
    archive_sha256: str | None = field(default=None, compare=False, repr=False)

    def checked_code(self) -> code.Code:
        """Check the source and execution metadata before consulting any compiled module cache."""
        if not isinstance(self.content, code.Code) or _digest("code", self.content, extra=self.extra) != self.sha256:
            message = f"algorithm {self.id} version {self.version} no longer matches its recorded sha256"
            raise Refused(message)
        return self.content

    @property
    def ref(self) -> dict[str, Any]:
        """How a step parameter names this asset."""
        return {MARK: self.id, "version": self.version, "sha256": self.sha256}


def _checked_archive(info: Asset, folder: Path) -> tuple[str, dict[str, Any]]:
    """The value digest identifies the input. The archive digest also covers unread arrays."""
    path = folder / FILES[info.form]
    label = f"asset {info.id} version {info.version} at {folder}"
    sig = _file_sig(path)
    if sig is None:
        message = f"{label} is missing its content file"
        raise Refused(message)
    try:
        digest, meta = _inspect_value(path, sig)
    except value.ARCHIVE_ERRORS as err:
        message = f"{label} is corrupt or unreadable: {err}"
        raise Refused(message) from err
    if digest != info.archive_sha256:
        message = f"{label} is corrupt or unreadable (archive sha256 mismatch). Rebuild this asset"
        raise Refused(message)
    return digest, meta


def _form(content: Any) -> str:
    if isinstance(content, code.Code):
        return "code"
    if isinstance(content, str):
        return "text"
    return "recipe" if isinstance(content, dict) else "value"


def _check_code_metadata(extra: Mapping[str, Any], kind: str, label: str) -> None:
    if kind != "algorithm":
        message = f"{label} can only store bundled code with kind='algorithm'"
        raise Refused(message)
    if not isinstance(extra.get("entry"), str):
        message = f"{label} requires a string extra.entry"
        raise Refused(message)
    if "point_sources" in extra:
        name = extra["point_sources"]
        if not isinstance(name, str) or not name.isidentifier():
            message = f"{label} requires a function name for extra.point_sources"
            raise Refused(message)
    live = extra.get("live", [])
    if not isinstance(live, list) or not all(isinstance(name, str) for name in live):
        message = f"{label} requires a list of strings for extra.live"
        raise Refused(message)
    slots = extra.get("slot_parameters", {})
    if not isinstance(slots, dict) or not all(key is None or isinstance(key, str) for key in slots.values()):
        message = f"{label} requires a mapping to strings or null for extra.slot_parameters"
        raise Refused(message)


def _digest(form: str, content: Any, *, extra: Mapping[str, Any] | None = None) -> str:
    if form == "value":
        return value.digest(content)
    if form == "code":
        extra = extra or {}
        content = {
            "content": content.source,
            "modules": dict(content.modules),
            "entry": extra.get("entry"),
            "point_sources": extra.get("point_sources"),
            "live": sorted(extra.get("live", ())),
            "slot_parameters": extra.get("slot_parameters", {}),
        }
    text = json.dumps(content, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _format_recipe(content: Mapping[str, Any]) -> str:
    entries = content.get("entries")
    if not isinstance(entries, (list, tuple)) or not entries:
        return json.dumps(content, separators=(",", ":"), allow_nan=False) + "\n"
    meta = {key: item for key, item in content.items() if key != "entries"}
    prefix = json.dumps(meta, separators=(",", ":"), allow_nan=False)[:-1]
    sep = "," if meta else ""
    lines = ",\n".join(json.dumps(item, separators=(",", ":"), allow_nan=False) for item in entries)
    return f'{prefix}{sep}"entries":[\n{lines}\n]}}\n'


def _stage_content(folder: Path, form: str, content: Any) -> str:
    if form == "value":
        value.save(folder / FILES[form], {"": content})
        return ""
    if form == "code":
        (folder / FILES[form]).write_bytes(content.source.encode())
        for name, source in content.modules:
            (folder / name).write_bytes(source.encode())
        return ""
    if form == "text":
        (folder / FILES[form]).write_bytes(content.encode())
        return ""
    recipe_text = _format_recipe(content)
    (folder / FILES[form]).write_text(recipe_text, encoding="utf-8")
    return recipe_text


@dataclass(frozen=True, init=False)
class Library:
    """Assets under the folders the agent names, searched in order. Versions are only ever added, to the first."""

    roots: tuple[Path, ...]
    _cache: dict[tuple[str, int], tuple[_DiskSig, Asset]] = field(init=False, repr=False, compare=False, hash=False)

    def __init__(self, root: str | Path, *more: str | Path) -> None:
        object.__setattr__(self, "roots", tuple(Path(folder) for folder in (root, *more)))
        object.__setattr__(self, "_cache", {})

    def versions(self, id: str) -> list[int]:
        """The versions of `id` across every folder."""
        folders = [root / id for root in self.roots if (root / id).is_dir()]
        return sorted({int(path.name) for folder in folders for path in folder.iterdir() if path.name.isdigit()})

    def _publish_dir(self, tmp_dir: Path, id_dir: Path, template: Asset) -> tuple[Asset, Path]:
        while True:
            version = max(self.versions(template.id), default=0) + 1
            published = replace(template, version=version)
            described = {
                key: item for key, item in asdict(replace(published, content=None)).items() if key != "content"
            }
            (tmp_dir / "asset.json").write_text(json.dumps(described, indent=1, allow_nan=False), encoding="utf-8")
            folder = id_dir / str(version)
            try:
                tmp_dir.rename(folder)
            except OSError as err:
                if err.errno not in (errno.ENOTEMPTY, errno.EEXIST) and not (
                    err.errno == errno.EACCES and folder.exists()
                ):
                    raise
            else:
                return published, folder

    def _find_matching_version(self, template: Asset) -> Asset | None:
        for version in reversed(self.versions(template.id)):
            existing = self.get(template.id, version)
            if (
                existing.kind == template.kind
                and existing.form == template.form
                and existing.sha256 == template.sha256
                and existing.source == template.source
                and existing.author == template.author
                and existing.license == template.license
                and existing.public == template.public
                and existing.uses == template.uses
                and existing.extra == template.extra
            ):
                return existing
        return None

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
        """Store content as the next version of `id` (requires keyword-only `kind`, `source`, `author`, `license`).

        If an existing version of `id` already matches the content digest and metadata, returns that existing
        `Asset` without creating a duplicate version.

        `content` may be a Kata value (`Geometry`, `Skeleton`, `Image`, `Data`), a recipe `dict`, or text.
        For `kind="algorithm"`, a `str` supplies the source. Optional `public`, `uses`, and `extra` record provenance
        and dependencies.
        """
        if kind == "algorithm" and isinstance(content, str):
            content = code.Code(content)
        form = _form(content)
        normalized_extra: dict[str, Any] = json.loads(json.dumps(dict(extra or {}), allow_nan=False))
        if form == "code":
            _check_code_metadata(normalized_extra, kind, f"asset {id}")
        normalized_uses = tuple((str(ref_id), int(ref_ver)) for ref_id, ref_ver in uses)
        template = Asset(
            id,
            0,
            kind,
            form,
            _digest(form, content, extra=normalized_extra),
            source,
            author,
            license,
            public,
            normalized_uses,
            normalized_extra,
            content,
        )
        existing = self._find_matching_version(template)
        if existing is not None:
            return existing
        id_dir = self.roots[0] / id
        id_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = id_dir / f".tmp.{os.getpid()}.{uuid.uuid4().hex}"
        tmp_dir.mkdir()
        try:
            recipe_text = _stage_content(tmp_dir, form, content)
            if form == "value":
                template = replace(template, archive_sha256=value.file_digest(tmp_dir / FILES[form]))
            asset, folder = self._publish_dir(tmp_dir, id_dir, template)
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        sig = _disk_sig((folder,), form)
        if sig is not None:
            cached_content = json.loads(recipe_text) if form == "recipe" else content
            cached = replace(asset, extra=copy.deepcopy(dict(asset.extra)), content=cached_content)
            self._cache[id, asset.version] = (sig, cached)
        return asset

    def _resolve_folders(self, id: str, version: int | None) -> tuple[int, tuple[Path, ...]]:
        if version is None:
            versions = self.versions(id)
            if not versions:
                message = f"asset {id} version None is not in the Library at {self.roots}; it has versions []"
                raise Refused(message)
            version = versions[-1]
        valid = isinstance(version, int) and not isinstance(version, bool) and version >= 0
        folders = (
            tuple(root / id / str(version) for root in self.roots if (root / id / str(version)).is_dir())
            if valid
            else ()
        )
        if not folders:
            if valid:
                self._cache.pop((id, version), None)
            versions = self.versions(id)
            message = f"asset {id} version {version} is not in the Library at {self.roots}; it has versions {versions}"
            raise Refused(message)
        return version, folders

    def _read_meta(self, id: str, version: int, folders: tuple[Path, ...]) -> Asset:
        try:
            found = [json.loads((folder / "asset.json").read_text()) for folder in folders]
        except (OSError, ValueError) as err:
            message = f"asset {id} version {version} metadata at {folders[0]} is unreadable: {err}"
            raise Refused(message) from err
        if any(not isinstance(item, dict) or not isinstance(item.get("uses"), list) for item in found):
            message = f"asset {id} version {version} metadata at {folders[0]} is invalid"
            raise Refused(message)
        try:
            digests = {item["sha256"] for item in found}
            described = found[0]
            described["uses"] = tuple((name, number) for name, number in described["uses"])
            info = Asset(**described, content=None)
        except (KeyError, TypeError, ValueError) as err:
            message = f"asset {id} version {version} metadata at {folders[0]} is invalid: {err}"
            raise Refused(message) from err
        if info.id != id or info.version != version or not isinstance(info.extra, dict):
            message = f"asset {id} version {version} metadata at {folders[0]} is invalid"
            raise Refused(message)
        if not isinstance(info.form, str) or info.form not in FILES:
            message = f"asset {id} version {version} at {folders[0]} has unknown form {info.form!r}"
            raise Refused(message)
        if info.form == "code":
            _check_code_metadata(info.extra, info.kind, f"asset {id} version {version}")
        if len(digests) > 1:
            message = f"asset {id} version {version} has different content in {list(folders)}"
            raise Refused(message)
        return info

    def inspect_value(self, id: str, version: int) -> tuple[Asset, str, dict[str, Any]]:
        """Asset and archive metadata with the digest of the stored bytes, without loading arrays."""
        resolved, folders = self._resolve_folders(id, version)
        info = self._read_meta(id, resolved, folders)
        if info.form != "value":
            message = f"asset {id} version {resolved} is not a value"
            raise Refused(message)
        digest, meta = _checked_archive(info, folders[0])
        return info, digest, copy.deepcopy(meta)

    def _load_asset(self, id: str, version: int, folders: tuple[Path, ...]) -> Asset:
        info = self._read_meta(id, version, folders)
        folder, form = folders[0], info.form
        try:
            if form == "value":
                _checked_archive(info, folder)
                content: Any = value.load(folder / FILES[form])[0][""]
            elif form == "code":
                content = code.read(folder / FILES[form])
            elif form == "text":
                content = (folder / FILES[form]).read_bytes().decode("utf-8")
            else:
                content = json.loads((folder / FILES[form]).read_text())
        except value.ARCHIVE_ERRORS as err:
            message = f"asset {id} version {version} at {folder} is corrupt or unreadable: {err}"
            raise Refused(message) from err
        if _digest(form, content, extra=info.extra) != info.sha256:
            message = f"asset {id} version {version} at {folder} no longer matches its recorded sha256"
            raise Refused(message)
        return replace(info, content=content)

    def get(self, id: str, version: int | None = None) -> Asset:
        """One version of an asset, the latest when none is named, from the first folder that holds it.

        Its content must match its recorded check, and every folder that holds it must record the same check.
        """
        resolved, folders = self._resolve_folders(id, version)
        key = (id, resolved)
        cached = self._cache.get(key)
        if cached is not None:
            sig, cached_asset = cached
            if _disk_sig(folders, cached_asset.form) == sig:
                extra_copy = copy.deepcopy(dict(cached_asset.extra))
                if cached_asset.form == "recipe":
                    return replace(cached_asset, extra=extra_copy, content=copy.deepcopy(cached_asset.content))
                return replace(cached_asset, extra=extra_copy)
            self._cache.pop(key, None)
        loaded = self._load_asset(id, resolved, folders)
        fresh_sig = _disk_sig(folders, loaded.form)
        if fresh_sig is not None:
            stored = replace(
                loaded,
                extra=copy.deepcopy(dict(loaded.extra)),
                content=copy.deepcopy(loaded.content) if loaded.form == "recipe" else loaded.content,
            )
            self._cache[key] = (fresh_sig, stored)
        return loaded

    def lacking(self, parameter: Any) -> str:
        """Which assets the parameter names that the Library cannot give, and how to supply them; "" for none."""
        absent: dict[str, None] = {}
        other: dict[str, None] = {}
        for ref in refs(parameter):
            files = [root / ref[MARK] / str(ref["version"]) / "asset.json" for root in self.roots]
            recorded = [_recorded(file, sig) for file in files if (sig := _file_sig(file))]
            if {sha for sha, _ in recorded} != {ref["sha256"]}:
                (other if recorded else absent)[f"asset {ref[MARK]} version {ref['version']}"] = None
            elif recorded[0][1] == "value":
                self.inspect_value(ref[MARK], ref["version"])
        told = []
        if absent:
            told.append(f"the Library lacks {', '.join(absent)}; add a folder that holds it to the Library")
        if other:
            named = ", ".join(other)
            told.append(
                f"the Library holds other content as {named} than the recipe records; "
                "use the folder the recipe was made with instead"
            )
        return "; ".join(told)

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
