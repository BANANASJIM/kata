"""Kata: a library an agent calls to build anime character models.

A character is a recipe: ordered steps, each a call of an algorithm that writes a slot. `Character(library)`
starts one, `apply` appends a step, and every change returns a new character with a receipt. `spec()` lists the
algorithms; each is also a plain function.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

from kata import algorithms, io, record
from kata.core import algorithm, events
from kata.core.algorithm import QUERIES, TABLE, Algorithm
from kata.core.asset import Asset, Library
from kata.core.character import At, Character, Live
from kata.core.error import Failed, Refused
from kata.core.receipt import Receipt
from kata.core.value import Data, Geometry, Image, Skeleton
from kata.io import export as io_export
from kata.io import native
from kata.record import note
from kata.view import Picture, render

if TYPE_CHECKING:
    from collections.abc import Mapping

    from kata.core.value import Value

record.install()

__all__ = [
    "Algorithm",
    "Asset",
    "At",
    "Character",
    "Data",
    "Failed",
    "Geometry",
    "Image",
    "Library",
    "Live",
    "Picture",
    "Receipt",
    "Refused",
    "Skeleton",
    "algorithm",
    "algorithms",
    "export",
    "export_glb",
    "export_mtlx",
    "export_usd",
    "export_vrm",
    "io",
    "map_for_export",
    "note",
    "open",
    "render",
    "save",
    "spec",
]


def _check_version(version: int | None) -> None:
    if version is not None and (not isinstance(version, int) or isinstance(version, bool) or version < 1):
        message = f"version must be a positive integer, got {version!r}"
        raise Refused(message)


def _spec_asset(asset: Asset, version: int | None) -> dict[str, Any]:
    if version is not None and version != asset.version:
        message = f"asset {asset.id!r} is version {asset.version}, not {version}"
        raise Refused(message)
    if asset.form == "recipe":
        return {"id": asset.id, "version": asset.version} | {
            key: asset.content.get(key, {}) for key in ("parameters", "outer")
        }
    if asset.kind == "algorithm" and asset.form == "code":
        return algorithm.from_asset(asset).spec
    message = (
        f"asset {asset.id} version {asset.version} has kind {asset.kind!r} and form {asset.form!r}, "
        "not a recipe or algorithm asset; pass an algorithm id, query id, Algorithm, or a recipe/algorithm Asset"
    )
    raise Refused(message)


def _spec_id(id: str, version: int | None, library: Library | None) -> dict[str, Any]:
    if versions := sorted(number for name, number in TABLE if name == id):
        chosen = versions[-1] if version is None else version
        if chosen not in versions:
            message = f"algorithm {id!r} has no version {chosen}; available versions: {versions}"
            raise Refused(message)
        return TABLE[id, chosen].spec
    if id in QUERIES:
        if version is not None:
            message = f"query {id!r} is not versioned; omit version"
            raise Refused(message)
        return QUERIES[id].spec
    if library is not None and (lib_versions := library.versions(id)):
        chosen = lib_versions[-1] if version is None else version
        if chosen not in lib_versions:
            message = f"asset {id!r} has no version {chosen}; available versions: {lib_versions}"
            raise Refused(message)
        return _spec_asset(library.get(id, chosen), None)
    message = f"unknown algorithm or query {id!r}; call kata.spec() to list built-ins or pass library=..."
    raise Refused(message)


def spec(
    id: str | Algorithm | Asset | None = None,
    version: int | None = None,
    *,
    library: Library | None = None,
) -> Any:
    """The spec of one step algorithm, read-only query or shared recipe, or all built-in step and query ids.

    Pass `library` to look up an algorithm or shared recipe asset by id in a Library, or pass an `Algorithm` or
    `Asset` directly.
    """
    _check_version(version)
    if isinstance(id, Algorithm):
        if version is not None and version != id.version:
            message = f"algorithm {id.id!r} is version {id.version}, not {version}"
            raise Refused(message)
        return id.spec
    if isinstance(id, Asset):
        return _spec_asset(id, version)
    if id is None:
        if version is not None:
            message = "pass an algorithm id when naming a version"
            raise Refused(message)
        return {"steps": sorted({name for name, _ in TABLE}), "queries": sorted(QUERIES)}
    if isinstance(id, str):
        return _spec_id(id, version, library)
    message = f"expected an algorithm id, query id, Algorithm, Asset or None, got {type(id).__name__}"
    raise Refused(message)


def save(
    character: Character,
    folder: str | Path,
    *,
    cache: Literal["reachable", "all", "none"] = "reachable",
) -> None:
    """Write a character in the native format: its recipe and its store.

    `cache` controls which cached step entries are persisted:
    - `"reachable"` (default): only entries reachable from the character's current recipe evaluation;
    - `"all"`: every entry currently in `character.store.cache`;
    - `"none"`: an empty cache.
    """
    if cache not in ("reachable", "all", "none"):
        message = f"unknown cache mode {cache!r}; expected 'reachable', 'all', or 'none'"
        raise ValueError(message)
    character._require_editable("save")  # noqa: SLF001
    if cache == "all":
        store = character.store
    elif cache == "none":
        store = replace(character.store, cache={})
    else:
        reachable = character._evaluation.reachable_fingerprints()  # noqa: SLF001
        store = replace(character.store, cache=native.filter_cache(character.store.cache, reachable))
    native.write(Path(folder), character.recipe, store)
    if events.has_listeners():
        events.emit("native.saved", {"folder": Path(folder).name, "character": character})


def open(folder: str | Path, library: Library) -> Character:
    """Read a character saved by `save`. Steps whose fingerprint the saved cache holds do not run again."""
    recipe, store = native.read(Path(folder))
    character = Character(library, recipe, store)
    if events.has_listeners():
        events.emit("native.opened", {"folder": Path(folder).name, "character": character})
    return character


def _values(target: Character | Mapping[str, Value]) -> Mapping[str, Value]:
    return target.values if isinstance(target, Character) else target


def export_glb(
    target: Character | Mapping[str, Value],
    *,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Export a character or value mapping to standard metallic-roughness GLB bytes and a loss report."""
    return io_export.export_glb(_values(target), mapping=mapping, drivers=drivers, spring_bones=spring_bones)


def export_vrm(  # noqa: PLR0913
    target: Character | Mapping[str, Value],
    *,
    meta: Mapping[str, Any],
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    profile: str | Path = "vrm1",
    normals: Literal["transform", "recompute"] = "transform",
) -> tuple[bytes, dict[str, Any]]:
    """Export a character or value mapping to VRM 1.0 bytes and a loss report."""
    return io_export.export_vrm(
        _values(target),
        meta=meta,
        mapping=mapping,
        drivers=drivers,
        spring_bones=spring_bones,
        profile=profile,
        normals=normals,
    )


def export_mtlx(
    target: Character | Mapping[str, Value],
    *,
    image_files: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Export materials from a character or value mapping to standard `open_pbr_surface` `.mtlx` XML."""
    return io_export.export_mtlx(_values(target), image_files=image_files)


def export_usd(
    target: Character | Mapping[str, Value],
    *,
    path: str | Path | None = None,
    format: Literal["usd", "usda", "usdc", "usdz"] | None = None,  # noqa: A002
    image_files: Mapping[str, str] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Export a character or value mapping to OpenUSD (`.usdz`, `.usda`, `.usdc`, or `.usd`) bytes and a report."""
    return io_export.export_usd(_values(target), path=path, format=format, image_files=image_files)


def map_for_export(
    target: Character | Mapping[str, Value],
    format: Literal["gltf", "vrm1"],  # noqa: A002
) -> tuple[dict[str, Value], dict[str, Any]]:
    """Translate `material/*` and `image/*` to target format approximations for preview via `kata.render`."""
    return io_export.map_for_export(_values(target), format)


@overload
def export(
    target: Character | Mapping[str, Value],
    format: Literal["gltf"],
    *,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    image_files: Mapping[str, str] | None = None,
    path: str | Path | None = None,
) -> tuple[bytes, dict[str, Any]]: ...


@overload
def export(
    target: Character | Mapping[str, Value],
    format: Literal["vrm1"] | Path,
    *,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    image_files: Mapping[str, str] | None = None,
    path: str | Path | None = None,
    normals: Literal["transform", "recompute"] = "transform",
) -> tuple[bytes, dict[str, Any]]: ...


@overload
def export(
    target: Character | Mapping[str, Value],
    format: Literal["mtlx"],
    *,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    image_files: Mapping[str, str] | None = None,
    path: str | Path | None = None,
) -> tuple[dict[str, str], dict[str, Any]]: ...


@overload
def export(
    target: Character | Mapping[str, Value],
    format: Literal["usd", "usda", "usdc", "usdz"],
    *,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    image_files: Mapping[str, str] | None = None,
    path: str | Path | None = None,
) -> tuple[bytes, dict[str, Any]]: ...


def export(  # noqa: PLR0913
    target: Character | Mapping[str, Value],
    format: Literal["gltf", "vrm1", "mtlx", "usd", "usda", "usdc", "usdz"] | Path,  # noqa: A002
    *,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    image_files: Mapping[str, str] | None = None,
    path: str | Path | None = None,
    normals: Literal["transform", "recompute"] = "transform",
) -> tuple[bytes, dict[str, Any]] | tuple[dict[str, str], dict[str, Any]]:
    """Export a character or value mapping to `'gltf'`, `'vrm1'` (or a profile `Path`), `'mtlx'`, or USD."""
    values = _values(target)
    if format == "vrm1" or isinstance(format, Path):
        return io_export.export_vrm(
            values,
            meta=meta or {},
            mapping=mapping,
            drivers=drivers,
            spring_bones=spring_bones,
            profile=format,
            normals=normals,
        )
    if format == "gltf":
        return io_export.export_glb(values, mapping=mapping, drivers=drivers, spring_bones=spring_bones)
    if format == "mtlx":
        return io_export.export_mtlx(values, image_files=image_files)
    if format in ("usd", "usda", "usdc", "usdz"):
        return io_export.export_usd(values, path=path, format=format, image_files=image_files)
    message = (
        f"unknown export format {format!r}; "
        "expected 'gltf', 'vrm1', 'mtlx', 'usd', 'usda', 'usdc', 'usdz', or a profile Path"
    )
    raise ValueError(message)
