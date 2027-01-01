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
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from kata.core import code, value
from kata.core.error import Refused

MARK = "asset"
REF_KEYS = frozenset({MARK, "version", "sha256"})
# In a reference: what the slots that the content names are called where the reference stands.
NAMES = "names"
FILES = {"value": "content.npz", "recipe": "content.json", "code": "content.txt", "text": "content.txt"}
DEFAULT_CACHE_MAX_BYTES = 512 * 1024 * 1024
_DIGEST_CACHE_SIZE = 4096
_ASCII_CTRL_MAX = 32
_ASCII_DEL = 127
_MIN_ASSET_REL_PARTS = 2
type _FileSig = tuple[int, int, int, int, int]
type _DiskSig = tuple[tuple[Path, ...], tuple[_FileSig, ...], _FileSig]


def _file_sig(path: Path) -> _FileSig | None:
    try:
        st = value.fs_path(path).stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@functools.lru_cache(maxsize=_DIGEST_CACHE_SIZE)
def _inspect_value(path: Path, _sig: _FileSig) -> tuple[str, dict[str, Any]]:
    return value.file_digest(path), value.metadata(path)[""]


@functools.lru_cache(maxsize=_DIGEST_CACHE_SIZE)
def _named_slots(path: Path, sig: _FileSig) -> frozenset[str]:
    return value.named_slots(_inspect_value(path, sig)[1])


@functools.lru_cache(maxsize=_DIGEST_CACHE_SIZE)
def _recorded(described: Path, _sig: _FileSig) -> tuple[str, str]:
    try:
        meta = json.loads(value.fs_path(described).read_text(encoding="utf-8"))
        return str(meta["sha256"]), str(meta["form"])
    except (OSError, ValueError, KeyError, TypeError):
        return "", ""


@functools.lru_cache(maxsize=_DIGEST_CACHE_SIZE)
def _recorded_kind_form(described: Path, _sig: _FileSig) -> tuple[str, str]:
    try:
        meta = json.loads(value.fs_path(described).read_text(encoding="utf-8"))
        return str(meta["kind"]), str(meta["form"])
    except (OSError, ValueError, KeyError, TypeError):
        return "", ""


def _is_ascii_digits(text: str) -> bool:
    return bool(text) and text.isascii() and text.isdigit()


def _validate_asset_id(id: str) -> None:
    if not isinstance(id, str) or not id:
        message = f"asset id must be a non-empty string, got {id!r}"
        raise Refused(message)
    if (
        id.startswith("/")
        or id.endswith("/")
        or "\\" in id
        or Path(id).is_absolute()
        or any(ord(ch) < _ASCII_CTRL_MAX or ord(ch) == _ASCII_DEL or ch.isspace() for ch in id)
    ):
        message = (
            f"invalid asset id {id!r}: use a relative '/'-separated path without whitespace, "
            "backslashes, or control chars"
        )
        raise Refused(message)
    for part in id.split("/"):
        if not part or part in {".", ".."} or part.startswith(".tmp."):
            message = f"invalid asset id {id!r}: segment {part!r} is not allowed"
            raise Refused(message)
        if _is_ascii_digits(part):
            message = f"invalid asset id {id!r}: numeric segment {part!r} would collide with version directories"
            raise Refused(message)


def _is_valid_asset_id(id: str) -> bool:
    try:
        _validate_asset_id(id)
    except Refused:
        return False
    return True


def _asset_bytes(asset: Asset) -> int:
    if asset.form == "value" and isinstance(asset.content, (value.Geometry, value.Skeleton, value.Image, value.Data)):
        return max(value.nbytes(asset.content), 1)
    if asset.form == "text" and isinstance(asset.content, str):
        return max(len(asset.content.encode("utf-8")), 1)
    if asset.form == "recipe":
        return max(len(json.dumps(asset.content, separators=(",", ":"), allow_nan=False).encode("utf-8")), 1)
    return 1


class _AssetCache:
    """Byte-bounded LRU cache for loaded Library assets."""

    def __init__(self, max_bytes: int | None) -> None:
        if max_bytes is not None and (isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0):
            message = "max_cache_bytes must be a positive integer or None"
            raise ValueError(message)
        self.max_bytes = max_bytes
        self._entries: OrderedDict[tuple[str, int], tuple[_DiskSig, Asset, int]] = OrderedDict()
        self.total_bytes = 0

    def get(self, key: tuple[str, int]) -> tuple[_DiskSig, Asset] | None:
        found = self._entries.get(key)
        if found is None:
            return None
        self._entries.move_to_end(key)
        return found[0], found[1]

    def put(self, key: tuple[str, int], sig: _DiskSig, item: Asset) -> None:
        size = _asset_bytes(item)
        self.pop(key)
        if self.max_bytes is not None and size > self.max_bytes:
            return
        self._entries[key] = (sig, item, size)
        self.total_bytes += size
        while self.max_bytes is not None and self.total_bytes > self.max_bytes and self._entries:
            _, (_, _, evicted) = self._entries.popitem(last=False)
            self.total_bytes -= evicted

    def pop(self, key: tuple[str, int]) -> None:
        removed = self._entries.pop(key, None)
        if removed is not None:
            self.total_bytes -= removed[2]

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries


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
        and item.keys() - {NAMES} == REF_KEYS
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
    dest = value.fs_path(folder)
    if form == "value":
        value.save(dest / FILES[form], {"": content})
        return ""
    if form == "code":
        (dest / FILES[form]).write_bytes(content.source.encode())
        for name, source in content.modules:
            (dest / name).write_bytes(source.encode())
        return ""
    if form == "text":
        (dest / FILES[form]).write_bytes(content.encode())
        return ""
    recipe_text = _format_recipe(content)
    (dest / FILES[form]).write_text(recipe_text, encoding="utf-8")
    return recipe_text


@dataclass(frozen=True, init=False)
class Library:
    """Open folders of reusable assets: presets, shared recipes, algorithms, textures. New versions go to the first."""

    roots: tuple[Path, ...]
    _cache: _AssetCache = field(init=False, repr=False, compare=False, hash=False)

    def __init__(
        self,
        root: str | Path,
        *more: str | Path,
        max_cache_bytes: int | None = DEFAULT_CACHE_MAX_BYTES,
    ) -> None:
        object.__setattr__(self, "roots", tuple(Path(folder) for folder in (root, *more)))
        object.__setattr__(self, "_cache", _AssetCache(max_cache_bytes))

    @property
    def max_cache_bytes(self) -> int | None:
        """Maximum byte footprint retained in the in-memory asset cache, or None when unbounded."""
        return self._cache.max_bytes

    @property
    def cache_bytes(self) -> int:
        """Current byte footprint of assets held in the in-memory asset cache."""
        return self._cache.total_bytes

    def _scan_latest_versions(self) -> dict[str, int]:
        found: dict[str, int] = {}
        for root in self.roots:
            fs_root = value.fs_path(root)
            if not fs_root.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(fs_root):
                dirnames[:] = [name for name in dirnames if not name.startswith(".tmp.")]
                if "asset.json" not in filenames:
                    continue
                rel = Path(dirpath).relative_to(fs_root).parts
                if len(rel) < _MIN_ASSET_REL_PARTS or not _is_ascii_digits(rel[-1]):
                    continue
                asset_id = "/".join(rel[:-1])
                if not _is_valid_asset_id(asset_id):
                    continue
                version = int(rel[-1])
                if version > found.get(asset_id, -1):
                    found[asset_id] = version
                dirnames.clear()
        return found

    def _matches_filter(self, asset_id: str, latest: int, *, kind: str | None, form: str | None) -> bool:
        latest_name = str(latest)
        for root in self.roots:
            meta_path = root / asset_id / latest_name / "asset.json"
            sig = _file_sig(meta_path)
            if sig is None:
                continue
            rec_kind, rec_form = _recorded_kind_form(meta_path, sig)
            return (kind is None or rec_kind == kind) and (form is None or rec_form == form)
        return False

    def ids(self, *, kind: str | None = None, form: str | None = None) -> list[str]:
        """List which assets are stored in a Library, optionally of one `kind` or `form`."""
        if kind is not None and not isinstance(kind, str):
            message = f"kind must be a str or None, got {type(kind).__name__}"
            raise Refused(message)
        if form is not None and (not isinstance(form, str) or form not in FILES):
            message = f"unknown asset form {form!r}; expected one of {sorted(FILES)}"
            raise Refused(message)
        found = self._scan_latest_versions()
        if kind is None and form is None:
            return sorted(found)
        return [
            asset_id
            for asset_id in sorted(found)
            if self._matches_filter(asset_id, found[asset_id], kind=kind, form=form)
        ]

    def versions(self, id: str) -> list[int]:
        """List which versions of an asset or preset there are, across every folder."""
        if not _is_valid_asset_id(id):
            return []
        folders = [value.fs_path(root / id) for root in self.roots if value.fs_path(root / id).is_dir()]
        return sorted(
            {int(path.name) for folder in folders for path in folder.iterdir() if _is_ascii_digits(path.name)}
        )

    def _publish_dir(self, tmp_dir: Path, id_dir: Path, template: Asset) -> tuple[Asset, Path]:
        fs_tmp = value.fs_path(tmp_dir)
        while True:
            version = max(self.versions(template.id), default=0) + 1
            published = replace(template, version=version)
            described = {
                key: item for key, item in asdict(replace(published, content=None)).items() if key != "content"
            }
            (fs_tmp / "asset.json").write_text(json.dumps(described, indent=1, allow_nan=False), encoding="utf-8")
            folder = id_dir / str(version)
            fs_folder = value.fs_path(folder)
            try:
                fs_tmp.rename(fs_folder)
            except OSError as err:
                if err.errno not in (errno.ENOTEMPTY, errno.EEXIST) and not (
                    err.errno == errno.EACCES and fs_folder.exists()
                ):
                    raise
            else:
                return published, folder

    def _find_matching_version(self, template: Asset) -> Asset | None:
        for version in reversed(self.versions(template.id)):
            try:
                _, folders = self._resolve_folders(template.id, version)
                info = self._read_meta(template.id, version, folders)
            except Refused:
                continue
            if (
                info.kind == template.kind
                and info.form == template.form
                and info.sha256 == template.sha256
                and info.source == template.source
                and info.author == template.author
                and info.license == template.license
                and info.public == template.public
                and info.uses == template.uses
                and info.extra == template.extra
            ):
                return self.get(template.id, version)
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
        """Store a new version of an asset in a Library (needs `kind`, `source`, `author`, `license`).

        If an existing version of `id` already matches the content digest and metadata, returns that existing
        `Asset` without creating a duplicate version.

        `content` may be a Kata value (`Geometry`, `Skeleton`, `Image`, `Data`), a recipe `dict`, or text.
        For `kind="algorithm"`, a `str` supplies the source. Optional `public`, `uses`, and `extra` record provenance
        and dependencies.
        """
        _validate_asset_id(id)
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
        fs_id_dir = value.fs_path(id_dir)
        fs_id_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = fs_id_dir / f".tmp.{os.getpid()}.{uuid.uuid4().hex}"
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
            self._cache.put((id, asset.version), sig, cached)
        return asset

    def _resolve_folders(self, id: str, version: int | None) -> tuple[int, tuple[Path, ...]]:
        _validate_asset_id(id)
        if version is None:
            versions = self.versions(id)
            if not versions:
                message = f"asset {id} version None is not in the Library at {self.roots}; it has versions []"
                raise Refused(message)
            version = versions[-1]
        valid = isinstance(version, int) and not isinstance(version, bool) and version >= 0
        folders = (
            tuple(root / id / str(version) for root in self.roots if value.fs_path(root / id / str(version)).is_dir())
            if valid
            else ()
        )
        if not folders:
            if valid:
                self._cache.pop((id, version))
            versions = self.versions(id)
            message = f"asset {id} version {version} is not in the Library at {self.roots}; it has versions {versions}"
            raise Refused(message)
        return version, folders

    def _read_meta(self, id: str, version: int, folders: tuple[Path, ...]) -> Asset:
        try:
            found = [json.loads(value.fs_path(folder / "asset.json").read_text(encoding="utf-8")) for folder in folders]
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

    def named_slots(self, ref: Mapping[str, Any]) -> frozenset[str]:
        """The material and image slots that an asset's content names; none when the Library cannot give it."""
        if self.lacking(ref):
            return frozenset()
        _, folders = self._resolve_folders(ref[MARK], ref["version"])
        path = folders[0] / FILES["value"]
        sig = _file_sig(path)
        return frozenset() if sig is None else _named_slots(path, sig)

    def _load_asset(self, id: str, version: int, folders: tuple[Path, ...]) -> Asset:
        info = self._read_meta(id, version, folders)
        folder, form = folders[0], info.form
        fs_file = value.fs_path(folder / FILES[form])
        try:
            if form == "value":
                _checked_archive(info, folder)
                content: Any = value.load(fs_file)[0][""]
            elif form == "code":
                content = code.read(fs_file)
            elif form == "text":
                content = fs_file.read_bytes().decode("utf-8")
            else:
                content = json.loads(fs_file.read_text(encoding="utf-8"))
        except value.ARCHIVE_ERRORS as err:
            message = f"asset {id} version {version} at {folder} is corrupt or unreadable: {err}"
            raise Refused(message) from err
        if _digest(form, content, extra=info.extra) != info.sha256:
            message = f"asset {id} version {version} at {folder} no longer matches its recorded sha256"
            raise Refused(message)
        return replace(info, content=content)

    def get(self, id: str, version: int | None = None) -> Asset:
        """Fetch an asset by its id: the latest version when none is named, from the first folder that has it.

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
            self._cache.pop(key)
        loaded = self._load_asset(id, resolved, folders)
        fresh_sig = _disk_sig(folders, loaded.form)
        if fresh_sig is not None:
            stored = replace(
                loaded,
                extra=copy.deepcopy(dict(loaded.extra)),
                content=copy.deepcopy(loaded.content) if loaded.form == "recipe" else loaded.content,
            )
            self._cache.put(key, fresh_sig, stored)
        return loaded

    def lacking(self, parameter: Any) -> str:
        """Which assets the parameter names that the Library cannot give, and how to supply them; "" for none."""
        absent: dict[str, None] = {}
        other: dict[str, None] = {}
        for ref in refs(parameter):
            _validate_asset_id(ref[MARK])
            version = ref["version"]
            if not isinstance(version, int) or isinstance(version, bool) or version <= 0:
                message = f"invalid asset version {version!r} for asset {ref[MARK]!r}"
                raise Refused(message)
            files = [root / ref[MARK] / str(version) / "asset.json" for root in self.roots]
            recorded = [_recorded(file, sig) for file in files if (sig := _file_sig(file))]
            if {sha for sha, _ in recorded} != {ref["sha256"]}:
                (other if recorded else absent)[f"asset {ref[MARK]} version {version}"] = None
            elif recorded[0][1] == "value":
                self.inspect_value(ref[MARK], version)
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
        """The parameter with each asset reference replaced by that asset's content, under the names it gives."""
        if isinstance(parameter, Mapping):
            if is_ref(parameter):
                loaded = self.get(parameter[MARK], parameter["version"])
                if loaded.sha256 != parameter["sha256"]:
                    message = (
                        f"asset {loaded.id} version {loaded.version} has sha256 {loaded.sha256}, "
                        f"not {parameter['sha256']} recorded in the recipe"
                    )
                    raise Refused(message)
                names = parameter.get(NAMES)
                return value.rename_slots(loaded.content, names) if names else loaded.content
            return {key: self.resolve(item) for key, item in parameter.items()}
        if isinstance(parameter, (list, tuple)):
            return [self.resolve(item) for item in parameter]
        return parameter
