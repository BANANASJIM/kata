"""Kata: a library an agent calls to build anime character models.

A character is a recipe: ordered steps, each a call of an algorithm that writes a slot. `Character(library)`
starts one, `apply` appends a step, and every change returns a new character with a receipt. `spec()` lists the
algorithms; each is also a plain function.
"""

from __future__ import annotations

import ast as _ast
import functools as _functools
import importlib as _importlib
import importlib.util as _importlib_util
import inspect as _inspect
import json as _json
import re as _re
import sys as _sys
import typing as _typing
import warnings as _warnings
import zipfile as _zipfile
from collections import abc as _abc
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

from kata import algorithms, io, record
from kata import inspect as _inspect_mod
from kata import search as _search
from kata.core import algorithm, evaluate, events, receipt
from kata.core import store as _store
from kata.core.algorithm import QUERIES, TABLE, Algorithm
from kata.core.asset import Asset, Library
from kata.core.character import At, Character, Live
from kata.core.character import tell as _tell
from kata.core.error import Failed, Refused, StepWarning
from kata.core.receipt import Receipt
from kata.core.recipe import Recipe, Step, Use, frozen_notes, local_freezes
from kata.core.store import refs as _store_refs
from kata.core.value import Data, Geometry, Image, Skeleton
from kata.inspect import (
    CompareMode,
    ImageCameraMode,
    OverlayMode,
    compare_images,
    compare_metrics,
    frame_camera,
    image_camera,
    orbit_camera,
    render_orbit,
    study_layers,
)
from kata.io import export as io_export
from kata.io import native
from kata.io.image import read_image, write_image
from kata.kernels import native as native_kernels
from kata.kernels import pose_driver
from kata.kernels.mesh import mirror as mesh_mirror
from kata.record import note
from kata.sheets import Sheet, sheet
from kata.view import Picture, render

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, MutableMapping

    from kata.core.algorithm import Query
    from kata.core.value import Value

record.install()


def _resolve_cache_dir(*, cache: str | Path | bool | None) -> Path | None:
    try:
        return native.resolve_cache_dir(cache=cache)
    except (TypeError, ValueError) as err:
        raise Refused(str(err)) from err


def _default_cache_factory(cache: _store.CacheSetting) -> MutableMapping[str, _store.Entry]:
    cache_dir = _resolve_cache_dir(cache=cache)
    return _store.LruCache() if cache_dir is None else native.DiskCache(cache_dir)


_store.set_default_cache_factory(_default_cache_factory)

__all__ = [
    "Algorithm",
    "Asset",
    "At",
    "Character",
    "CompareMode",
    "Data",
    "Failed",
    "Geometry",
    "Image",
    "ImageCameraMode",
    "Library",
    "Live",
    "OverlayMode",
    "Picture",
    "Receipt",
    "Refused",
    "Sheet",
    "Skeleton",
    "StepWarning",
    "algorithm",
    "algorithms",
    "compare",
    "compare_images",
    "compare_metrics",
    "export",
    "export_glb",
    "export_mtlx",
    "export_usd",
    "export_vrm",
    "frame_camera",
    "gc",
    "image_camera",
    "io",
    "map_for_export",
    "note",
    "open",
    "orbit_camera",
    "posed",
    "reach",
    "read_image",
    "render",
    "render_orbit",
    "save",
    "sheet",
    "spec",
    "study_layers",
    "write_image",
]


def _check_version(version: int | None) -> None:
    if version is not None and (not isinstance(version, int) or isinstance(version, bool) or version < 1):
        message = f"version must be a positive integer, got {version!r}"
        raise Refused(message)


def _recipe_frozen(content: Mapping[str, Any], library: Library | None) -> dict[str, Any]:
    if library is not None:
        return frozen_notes(evaluate.inside(content, library))
    if "frozen" in content:
        return dict(content["frozen"])
    if any("recipe" in item for item in content["entries"]):
        message = "pass library=... to inspect nested freezes in a recipe without a frozen step summary"
        raise Refused(message)
    return {item["id"]: item.get("note") for item in content["entries"] if item.get("freeze")}


# A parameter that takes more letters than this to write, such as drawn curves, is only named.
_SHOWN_LETTERS = 2000


def _recipe_step(item: Mapping[str, Any]) -> dict[str, Any]:
    """What a step of a shared recipe does and with which parameters. Large ones are only named."""
    given = item.get("parameters", {})
    shown = {name: value for name, value in given.items() if not _store_refs(value)}
    shown = {name: value for name, value in shown.items() if len(_json.dumps(value)) <= _SHOWN_LETTERS}
    about = {"note": item.get("note"), "parameters": shown, "large": sorted(given.keys() - shown.keys())}
    out = {"id": item["id"], "does": item.get("algorithm", item.get("recipe"))}
    return out | {key: value for key, value in about.items() if value}


def _spec_asset(asset: Asset, version: int | None, library: Library | None = None) -> dict[str, Any]:
    if version is not None and version != asset.version:
        message = f"asset {asset.id!r} is version {asset.version}, not {version}"
        raise Refused(message)
    if asset.form == "recipe":
        frozen = _recipe_frozen(asset.content, library)
        out: dict[str, Any] = {
            "id": asset.id,
            "version": asset.version,
            "parameters": asset.content.get("parameters", {}),
            "outer": asset.content.get("outer", {}),
            "frozen": list(frozen),
            "steps": [_recipe_step(item) for item in asset.content["entries"]],
        }
        if notes := {name: note for name, note in frozen.items() if note is not None}:
            out["frozen_notes"] = notes
        return out
    if asset.kind == "algorithm" and asset.form == "code":
        return algorithm.from_asset(asset).spec
    message = (
        f"asset {asset.id} version {asset.version} has kind {asset.kind!r} and form {asset.form!r}, "
        "not a recipe or algorithm asset; pass an algorithm id, query id, Algorithm, or a recipe/algorithm Asset"
    )
    raise Refused(message)


_CHARACTER_API_METHODS: tuple[str, ...] = (
    "step",
    "apply",
    "apply_steps",
    "revise",
    "parameters",
    "replace",
    "insert",
    "remove",
    "move",
    "at",
    "changed",
    "report",
    "reports",
    "warnings",
    "earlier_warnings",
    "trace",
    "trace_details",
    "to_dot",
    "plan",
    "freeze",
    "unfreeze",
    "share",
    "use",
    "writers",
    "attributes",
    "steps",
    "sources",
    "values",
    "pending",
    "parts",
    "made_into",
    "making",
    "connections",
)


def _api_doc_target(obj: Any) -> Any:
    if isinstance(obj, property):
        return obj.fget if obj.fget is not None else obj
    if isinstance(obj, _functools.cached_property):
        return obj.func
    return obj


def _api_entry(name: str, obj: Any, *, drop_self: bool = False, full: bool = False) -> dict[str, Any]:
    if isinstance(obj, (property, _functools.cached_property)):
        getter = obj.fget if isinstance(obj, property) else obj.func
        sig = _inspect.signature(getter) if getter is not None else _inspect.Signature()
        ret = algorithm.format_annotation(sig.return_annotation)
        prop_name = getter.__name__ if getter is not None else name.rsplit(".", 1)[-1]
        doc_target = _api_doc_target(obj)
        entry: dict[str, Any] = {
            "name": name,
            "signature": f"@property {prop_name} -> {ret}" if ret else f"@property {prop_name}",
            "summary": algorithm.doc_summary(doc_target),
        }
        if full:
            entry["doc"] = _inspect.getdoc(doc_target)
            entry["returns"] = ret
        return entry
    sig = _inspect.signature(obj)
    if drop_self and "self" in sig.parameters:
        sig = sig.replace(parameters=[param for key, param in sig.parameters.items() if key != "self"])
    entry = {
        "name": name,
        "signature": f"{obj.__name__}{sig}",
        "summary": algorithm.doc_summary(obj),
    }
    if full:
        entry["doc"] = _inspect.getdoc(obj)
        entry["returns"] = obj.__name__ if _inspect.isclass(obj) else algorithm.format_annotation(sig.return_annotation)
    return entry


def _top_level_api() -> tuple[tuple[str, Any], ...]:
    return (
        ("kata.save", save),
        ("kata.open", open),
        ("kata.gc", gc),
        ("kata.compare", compare),
        ("kata.render", render),
        ("kata.sheet", sheet),
        ("kata.orbit_camera", orbit_camera),
        ("kata.frame_camera", frame_camera),
        ("kata.image_camera", image_camera),
        ("kata.compare_images", compare_images),
        ("kata.compare_metrics", compare_metrics),
        ("kata.inspect.contact_sheet", _inspect_mod.contact_sheet),
        ("kata.study_layers", study_layers),
        ("kata.render_orbit", render_orbit),
        ("kata.export", export),
        ("kata.export_glb", export_glb),
        ("kata.export_vrm", export_vrm),
        ("kata.export_mtlx", export_mtlx),
        ("kata.export_usd", export_usd),
        ("kata.map_for_export", map_for_export),
        ("kata.posed", posed),
        ("kata.reach", reach),
        ("kata.spec", spec),
        ("kata.note", note),
        ("kata.read_image", read_image),
        ("kata.write_image", write_image),
        ("kata.io.external.read", io.external.read),
        ("kata.algorithm.register", algorithm.register),
        ("kata.algorithm.query", algorithm.query),
        ("kata.algorithm.publish", algorithm.publish),
    )


def _core_type_api() -> tuple[tuple[str, Any, bool], ...]:
    return (
        ("kata.Character", Character, False),
        ("kata.Library", Library, False),
        ("Library.add", Library.add, True),
        ("Library.get", Library.get, True),
        ("Library.ids", Library.ids, True),
        ("Library.versions", Library.versions, True),
        ("kata.Geometry", Geometry, False),
        ("Geometry.polygons", Geometry.polygons, False),
        ("Geometry.replace", Geometry.replace, True),
        ("kata.Skeleton", Skeleton, False),
        ("kata.Image", Image, False),
        ("kata.Data", Data, False),
        ("Data.to_plain", Data.to_plain, True),
        ("kata.Picture", Picture, False),
        ("Picture.save", Picture.save, True),
        ("Picture.pick", Picture.pick, True),
        ("Picture.points_at", Picture.points_at, True),
        ("Picture.parts_at", Picture.parts_at, True),
        ("kata.Sheet", Sheet, False),
        ("Sheet.save", Sheet.save, True),
        ("Sheet.pick", Sheet.pick, True),
        ("Sheet.mask", Sheet.mask, True),
        ("kata.Receipt", Receipt, False),
        ("kata.At", At, False),
        ("kata.Live", Live, False),
        ("kata.core.recipe.Recipe", Recipe, False),
        ("Recipe.replace", Recipe.replace, True),
        ("Recipe.insert", Recipe.insert, True),
        ("kata.core.recipe.Step", Step, False),
        ("kata.core.recipe.Use", Use, False),
    )


def _all_api_targets() -> list[tuple[str, Any, bool]]:
    targets: list[tuple[str, Any, bool]] = [(name, obj, False) for name, obj in _top_level_api()]
    targets.extend(_core_type_api())
    targets.extend((f"Character.{name}", getattr(Character, name), True) for name in _CHARACTER_API_METHODS)
    return targets


def _spec_api() -> dict[str, list[dict[str, Any]]]:
    return {
        "functions": [_api_entry(name, obj) for name, obj in _top_level_api()],
        "types": [_api_entry(name, obj, drop_self=drop_self) for name, obj, drop_self in _core_type_api()],
        "character": [
            _api_entry(f"Character.{name}", getattr(Character, name), drop_self=True) for name in _CHARACTER_API_METHODS
        ],
    }


def _resolve_input_type(input_type: str | None) -> type | None:
    if input_type is None:
        return None
    if not isinstance(input_type, str):
        message = f"input_type must be a str or None, got {type(input_type).__name__}"
        raise Refused(message)
    by_name = {cls.__name__.lower(): cls for cls in algorithm.VALUES}
    found = by_name.get(input_type.lower())
    if found is None:
        allowed = sorted(cls.__name__ for cls in algorithm.VALUES)
        message = f"unknown input_type {input_type!r}; expected one of {allowed}"
        raise Refused(message)
    return found


def _latest_algorithms() -> list[Algorithm]:
    latest: dict[str, Algorithm] = {}
    for (name, version), entry in TABLE.items():
        current = latest.get(name)
        if current is None or version > current.version:
            latest[name] = entry
    return [latest[name] for name in sorted(latest)]


def _module_matches(mod: str, module_filter: str | None) -> bool:
    return module_filter is None or mod == module_filter or mod.rsplit(".", 1)[-1] == module_filter


def _known_modules(*, include_api: bool) -> tuple[set[str], list[str]]:
    full_mods: set[str] = set()
    short_alg_mods: set[str] = set()
    mods = [entry.function.__module__ for entry in TABLE.values()] + [
        entry.function.__module__ for entry in QUERIES.values()
    ]
    for mod in mods:
        full_mods.add(mod)
        short = mod.rsplit(".", 1)[-1]
        full_mods.add(short)
        if mod.startswith("kata.algorithms."):
            short_alg_mods.add(short)
    if include_api:
        for _, obj, _ in _all_api_targets():
            mod = getattr(_api_doc_target(obj), "__module__", "")
            if mod:
                full_mods.add(mod)
                full_mods.add(mod.rsplit(".", 1)[-1])
    return full_mods, sorted(short_alg_mods)


def _entry_matches(entry: Algorithm | Query, *, module: str | None, value_cls: type | None) -> bool:
    return _module_matches(entry.function.__module__, module) and (value_cls is None or value_cls in entry.input_types)


def _catalog(*, module: str | None = None, value_cls: type | None = None) -> dict[str, Algorithm | Query]:
    """The built-in steps and queries by the name that calls them, as `hair.hair_cards`."""
    entries: list[Algorithm | Query] = [*_latest_algorithms(), *(QUERIES[name] for name in sorted(QUERIES))]
    return {
        f"{entry.function.__module__.rsplit('.', 1)[-1]}.{entry.id}": entry
        for entry in entries
        if _entry_matches(entry, module=module, value_cls=value_cls)
    }


def _search_entry(name: str, target: Any, types: Mapping[str, str]) -> _search.Entry:
    """What is searched, with what the types of its parameters say of themselves.

    The name of another tool in a summary says nothing of this one, so it is left out.
    """
    tools = {id for id, _ in TABLE} | QUERIES.keys()
    summary = _re.sub(r"`(\w+)`", lambda found: "" if found[1] in tools else found[0], algorithm.doc_summary(target))
    return _search.Entry(
        name.rpartition(".")[2], summary, "\n\n".join([_inspect.getdoc(target) or "", *types.values()])
    )


def _validate_catalog_filters(*, module: str | None, search: str | None) -> None:
    if module is not None and not isinstance(module, str):
        message = f"module must be a str or None, got {type(module).__name__}"
        raise Refused(message)
    if search is not None and not isinstance(search, str):
        message = f"search must be a str or None, got {type(search).__name__}"
        raise Refused(message)
    if search is not None and not _search.wanted(search):
        message = (
            f"search reads English words, and {search!r} has none that say what you want; "
            'use a few, as kata.spec(search="insert an edge loop")'
        )
        raise Refused(message)
    if module is not None:
        known, alg_modules = _known_modules(include_api=search is not None)
        if module not in known:
            hint = "material algorithms live in 'shading'; " if module == "material" else ""
            message = f"unknown module {module!r}; {hint}valid modules: {alg_modules}"
            raise Refused(message)


def _spec_overview() -> dict[str, Any]:
    modules: dict[str, dict[str, Any]] = {}
    for name, entry in sorted(_catalog().items()):
        about = algorithm.doc_summary(_sys.modules[entry.function.__module__])
        modules.setdefault(name.removesuffix(f".{entry.id}"), {"about": about, "tools": []})["tools"].append(entry.id)
    return {
        "next": (
            "kata.spec(search='what you want to do') finds a tool, kata.spec(module='hair') lists one module, "
            "kata.spec('hair.hair_cards') explains one tool, kata.spec('api') lists Character, Library and the rest."
        ),
        "modules": modules,
        "api": [name for name, _, _ in _all_api_targets()],
    }


def _spec_listing(*, module: str | None, input_type: str | None) -> dict[str, list[dict[str, str]]]:
    _validate_catalog_filters(module=module, search=None)
    listed = _catalog(module=module, value_cls=_resolve_input_type(input_type))
    return {
        kind: [{"name": name, "summary": entry.summary} for name, entry in listed.items() if isinstance(entry, cls)]
        for kind, cls in (("steps", Algorithm), ("queries", algorithm.Query))
    }


def _spec_search(question: str, *, module: str | None = None, input_type: str | None = None) -> dict[str, Any]:
    _validate_catalog_filters(module=module, search=question)
    value_cls = _resolve_input_type(input_type)
    catalog = _catalog(module=module, value_cls=value_cls)
    targets = {name: entry.function for name, entry in catalog.items()}
    types = {name: entry.spec.get("type_docs", {}) for name, entry in catalog.items()}
    if value_cls is None:
        api = {name: _api_doc_target(obj) for name, obj, _ in _all_api_targets()}
        targets |= {name: obj for name, obj in api.items() if _module_matches(getattr(obj, "__module__", ""), module)}
    found = _search.rank(
        question, {name: _search_entry(name, target, types.get(name, {})) for name, target in targets.items()}
    )
    told = [
        {"name": name, "summary": algorithm.doc_summary(targets[name])} | ({"match": match} if match else {})
        for name, match in found.best.items()
    ]
    unknown_words = ", ".join(repr(word) for word in found.unknown)
    result: dict[str, Any]
    if found.absent:
        result = {
            "found": [],
            "absent": found.absent,
            "nearest": told,
            "next": "Kata leaves out what `absent` says. If you meant something else, see `nearest` or use other words",
        }
    elif found.answered:
        name = told[0]["name"]
        note_unknown = f". No tool knows {unknown_words}" if unknown_words else ""
        result = {
            "found": told,
            "next": (
                f"kata.spec({name!r}) explains it, kata.spec({name!r}, search='...') finds a part of its text"
                f"{note_unknown}"
            ),
        }
    else:
        lead = f"No tool knows {unknown_words}" if unknown_words else "No tool has most of these words"
        result = {
            "found": [],
            "nearest": told,
            "next": (
                f"{lead}, which does not mean that there is none. Look at `nearest`, search again in other words, "
                "or see kata.spec() for all modules"
            ),
        }
    if found.unknown:
        result["unknown"] = found.unknown
    return result


def _spec_catalog(*, module: str | None, search: str | None, input_type: str | None, summary: bool) -> dict[str, Any]:
    if search is not None:
        return _spec_search(search, module=module, input_type=input_type)
    if summary or module is not None or input_type is not None:
        return _spec_listing(module=module, input_type=input_type)
    return _spec_overview()


def _spec_part(
    id: str | Algorithm | Asset, version: int | None, library: Library | None, question: str
) -> dict[str, Any]:
    full = _spec_one(id, version, library)
    if not full.get("doc"):
        message = f"{id!r} has no docstring to search; call kata.spec({id!r})"
        raise Refused(message)
    name = full.get("id") or full["name"]
    types = [f"{kind}: {about}" for kind, about in full.get("type_docs", {}).items()]
    return {
        "name": name,
        "signature": full["signature"],
        "found": _search.closest_passages(question, "\n\n".join([full["doc"], *types])),
        "next": f"kata.spec({name!r}) has the start of the text and the parameters",
    }


def _api_aliases(canonical: str) -> set[str]:
    if not canonical.startswith("kata."):
        return {canonical, f"kata.{canonical}"}
    parts = canonical.split(".")
    return {".".join(parts[i:]) for i in range(len(parts))}


def _spec_api_item(id: str, version: int | None) -> dict[str, Any] | None:
    targets = _all_api_targets()
    matches = [target for target in targets if target[0] == id]
    if not matches:
        matches = [target for target in targets if id in _api_aliases(target[0])]
    if len(matches) != 1:
        return None
    canonical, obj, drop_self = matches[0]
    if version is not None:
        message = f"API entry {id!r} is not versioned; omit version"
        raise Refused(message)
    return _api_entry(canonical, obj, drop_self=drop_self, full=True)


def _spec_builtin(id: str, version: int | None, versions: list[int]) -> dict[str, Any]:
    chosen = versions[-1] if version is None else version
    if chosen not in versions:
        message = f"algorithm {id!r} has no version {chosen}, available versions: {versions}"
        raise Refused(message)
    return TABLE[id, chosen].spec


def _spec_qualified(id: str, version: int | None) -> dict[str, Any] | None:
    if "." not in id:
        return None
    mod_part, attr_part = id.rsplit(".", 1)
    matched_step_ids = sorted(
        {
            entry.id
            for entry in TABLE.values()
            if _module_matches(entry.function.__module__, mod_part) and attr_part in (entry.function.__name__, entry.id)
        }
    )
    if len(matched_step_ids) == 1:
        step_id = matched_step_ids[0]
        versions = sorted(number for name, number in TABLE if name == step_id)
        return _spec_builtin(step_id, version, versions)
    for q_entry in QUERIES.values():
        if _module_matches(q_entry.function.__module__, mod_part) and attr_part in (
            q_entry.function.__name__,
            q_entry.id,
        ):
            if version is not None:
                message = f"query {q_entry.id!r} is not versioned; omit version"
                raise Refused(message)
            return q_entry.spec
    return None


def _spec_library_id(id: str, version: int | None, library: Library | None) -> dict[str, Any] | None:
    if library is None or not (lib_versions := library.versions(id)):
        return None
    chosen = lib_versions[-1] if version is None else version
    if chosen not in lib_versions:
        message = f"asset {id!r} has no version {chosen}; available versions: {lib_versions}"
        raise Refused(message)
    return _spec_asset(library.get(id, chosen), None, library)


def _spec_standard() -> dict[str, Any]:
    protocol = native_kernels.protocol()
    return {
        "parts": {
            role: [f"{role.replace('.', '/')}/{slot}" for slot in kind.get("slots", ())] or [role.replace(".", "/")]
            for role, kind in protocol["parts"].items()
        },
        "sided_parts": [role for role, kind in protocol["parts"].items() if kind.get("sided")],
        "part_path": protocol["part_path"],
        "joints": [row["name"] for row in protocol["skeleton"]["joints"]],
        "joint_namespaces": [row["prefix"] for row in protocol["skeleton"]["namespaces"]],
        "expressions": protocol["expressions"]["controls"],
        "compounds": protocol["expressions"]["compounds"],
        "landmarks": native_kernels.landmark_names(),
    }


def _spec_id(id: str, version: int | None, library: Library | None) -> dict[str, Any]:
    if page := {"api": _spec_api, "standard": _spec_standard}.get(id):
        if version is not None:
            message = f"spec({id!r}) is not versioned; omit version"
            raise Refused(message)
        return page()
    if versions := sorted(number for name, number in TABLE if name == id):
        if library is not None and library.versions(id):
            message = (
                f"{id!r} names both a built-in algorithm and a Library asset. "
                f"Pass the Algorithm object or library.get({id!r}) to spec."
            )
            raise Refused(message)
        return _spec_builtin(id, version, versions)
    if id in QUERIES:
        if version is not None:
            message = f"query {id!r} is not versioned; omit version"
            raise Refused(message)
        return QUERIES[id].spec
    named = _spec_api_item(id, version) or _spec_qualified(id, version) or _spec_library_id(id, version, library)
    if named:
        return named
    if fields := _spec_type(id, version):
        return fields
    return _spec_by_words(id, version, library)


class _SourceAlias:
    """A PEP 695 type alias read from module AST when declared under `if TYPE_CHECKING:` or referencing it."""

    def __init__(self, module: str, name: str, expr: str) -> None:
        self.module = module
        self.name = name
        self.expr = expr


def _is_type_checking_guard(test: _ast.expr) -> bool:
    return (isinstance(test, _ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, _ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


@_functools.cache
def _module_ast(mod_name: str) -> _ast.Module | None:
    mod = _sys.modules.get(mod_name)
    origin = getattr(mod, "__file__", None) if mod is not None else None
    if not origin or not (mod_name == "kata" or mod_name.startswith("kata.")):
        return None
    return _ast.parse(Path(origin).read_text(encoding="utf-8"))


@_functools.cache
def _source_type_alias(mod_name: str, alias_name: str) -> str | None:
    tree = _module_ast(mod_name)
    if tree is None:
        return None
    for node in _ast.walk(tree):
        if isinstance(node, _ast.TypeAlias) and node.name.id == alias_name:
            return algorithm.short_names(_ast.unparse(node.value))
    return None


def _import_type_checking_stmt(stmt: _ast.stmt, mod_name: str, package: str, found: dict[str, Any]) -> None:
    if isinstance(stmt, _ast.Import):
        for alias in stmt.names:
            found[alias.asname or alias.name.split(".", 1)[0]] = _importlib.import_module(alias.name)
    elif isinstance(stmt, _ast.ImportFrom):
        target_name = _importlib_util.resolve_name("." * stmt.level + (stmt.module or ""), package)
        target_mod = _importlib.import_module(target_name)
        for alias in stmt.names:
            key = alias.asname or alias.name
            if hasattr(target_mod, alias.name):
                found[key] = getattr(target_mod, alias.name)
            elif (nested := _module_type_checking(target_mod.__name__).get(alias.name)) is not None:
                found[key] = nested
    elif isinstance(stmt, _ast.TypeAlias):
        found[stmt.name.id] = _SourceAlias(mod_name, stmt.name.id, algorithm.short_names(_ast.unparse(stmt.value)))


@_functools.cache
def _module_type_checking(mod_name: str) -> dict[str, Any]:
    """Imports and type aliases declared inside `if TYPE_CHECKING:` blocks of a loaded Kata module."""
    tree = _module_ast(mod_name)
    mod = _sys.modules.get(mod_name)
    if tree is None or mod is None:
        return {}
    package = getattr(mod, "__package__", "") or mod_name
    found: dict[str, Any] = {}
    for stmt in tree.body:
        if isinstance(stmt, _ast.If) and _is_type_checking_guard(stmt.test):
            for item in stmt.body:
                _import_type_checking_stmt(item, mod_name, package, found)
    return found


def _resolve_ast_ref(node: _ast.AST, ns: Mapping[str, Any]) -> tuple[str, Any, str] | None:
    if isinstance(node, _ast.Name):
        if node.id in ns:
            val = ns[node.id]
            return node.id, val, getattr(val, "__module__", "")
        return None
    if isinstance(node, _ast.Attribute):
        parent = _resolve_ast_ref(node.value, ns)
        if parent is None:
            return None
        owner = parent[1]
        if hasattr(owner, node.attr):
            owner_mod = getattr(owner, "__name__", "") or getattr(owner, "__module__", "")
            return node.attr, getattr(owner, node.attr), owner_mod
    return None


def _describe_api_type(val: Any, owner_mod: str) -> tuple[object, dict[str, Any]] | None:
    described: tuple[object, dict[str, Any]] | None = None
    if isinstance(val, _SourceAlias):
        described = ((val.module, val.name), {"type": val.expr})
    elif _typing.is_typeddict(val):
        described = (val, algorithm.describe_typeddict(val, globalns=_module_type_checking(val.__module__)))
    elif isinstance(val, _typing.TypeAliasType) and algorithm._expandable_alias(val):  # noqa: SLF001
        try:
            described = (val, algorithm.describe_type_alias(val))
        except NameError:
            if expr := _source_type_alias(val.__module__, val.__name__):
                described = (val, {"type": expr})
    elif owner_mod.startswith("kata.") and _typing.get_origin(val) is Literal:
        described = (
            (owner_mod, val),
            {"type": algorithm.format_annotation(val), "options": list(_typing.get_args(val))},
        )
    return described


def _signature_type_refs(target: Any) -> list[tuple[str, Any, str]]:
    mod_name = getattr(target, "__module__", "")
    mod = _sys.modules.get(mod_name)
    runtime_ns = getattr(target, "__globals__", None) or (vars(mod) if mod is not None else {})
    ns = {**_module_type_checking(mod_name), **runtime_ns}
    try:
        sig = _inspect.signature(target)
    except (ValueError, TypeError):
        return []
    annotations = [param.annotation for param in sig.parameters.values() if param.annotation is not param.empty]
    if sig.return_annotation is not sig.empty:
        annotations.append(sig.return_annotation)
    refs: list[tuple[str, Any, str]] = []
    for ann in annotations:
        if isinstance(ann, str):
            refs.extend(
                resolved
                for node in _ast.walk(_ast.parse(ann, mode="eval"))
                if isinstance(node, _ast.Name | _ast.Attribute) and (resolved := _resolve_ast_ref(node, ns))
            )
        else:
            found: dict[str, list[_typing.TypeAliasType]] = {}
            algorithm.collect_type_aliases(ann, found, set(), globalns=ns)
            for alias_name, aliases in found.items():
                refs.extend((alias_name, alias, alias.__module__ or "") for alias in aliases)
            if _typing.is_typeddict(ann):
                refs.append((ann.__name__, ann, ann.__module__))
    return refs


@_functools.cache
def _api_types() -> dict[str, dict[object, tuple[dict[str, Any], list[str]]]]:
    """Cached TypedDicts and type aliases referenced directly in top-level API signatures."""
    by_name: dict[str, dict[object, tuple[dict[str, Any], list[str]]]] = {}
    for api_name, obj, _ in _all_api_targets():
        seen_keys: set[tuple[str, object]] = set()
        for ref_name, val, owner_mod in _signature_type_refs(_api_doc_target(obj)):
            described = _describe_api_type(val, owner_mod)
            if described is None:
                continue
            key, info = described
            if (ref_name, key) in seen_keys:
                continue
            seen_keys.add((ref_name, key))
            bucket = by_name.setdefault(ref_name, {})
            if key not in bucket:
                bucket[key] = (info, [api_name])
            else:
                bucket[key][1].append(api_name)
    return by_name


def _spec_type_alias(name: str) -> dict[str, Any] | None:
    """The expanded type of a type alias or API type used by built-in tools or top-level API, such as `Chain`."""
    entries: dict[object, tuple[dict[str, Any], list[str]]] = {}
    for tool, entry in sorted(_catalog().items()):
        found: dict[str, list[_typing.TypeAliasType]] = {}
        seen: set[object] = set()
        globalns = getattr(entry.function, "__globals__", None)
        for hint in entry._type_hints.values():  # noqa: SLF001
            algorithm.collect_type_aliases(hint, found, seen, globalns=globalns)
        for alias in found.get(name, ()):
            if alias not in entries:
                entries[alias] = (algorithm.describe_type_alias(alias), [tool])
            else:
                entries[alias][1].append(tool)
    for key, (info, api_names) in _api_types().get(name, {}).items():
        if key not in entries:
            entries[key] = (info, list(api_names))
        else:
            entries[key][1].extend(api_names)
    if not entries:
        return None
    if len(entries) == 1:
        info, used_by = next(iter(entries.values()))
        return {"name": name, "kind": "type", **info, "used_by": used_by}
    definitions = [{**info, "used_by": used_by} for info, used_by in entries.values()]
    return {"name": name, "kind": "type", "definitions": definitions}


def _spec_type(name: str, version: int | None = None) -> dict[str, Any] | None:
    """The fields of a mapping or definition of a type alias that built-in tools take, such as `SubdStageSpec`."""
    using = {tool: entry.spec["schemas"] for tool, entry in _catalog().items() if name in entry.spec.get("schemas", {})}
    if not using:
        alias_spec = _spec_type_alias(name)
        if alias_spec and version is not None:
            message = f"type {name!r} is not versioned; omit version"
            raise Refused(message)
        return alias_spec
    if version is not None:
        message = f"type {name!r} is not versioned; omit version"
        raise Refused(message)
    about = next(iter(_catalog()[tool].spec.get("type_docs", {}).get(name) for tool in using))
    said = {"doc": about} if about else {}
    return {"name": name, "kind": "type", **said, "fields": next(iter(using.values()))[name], "used_by": list(using)}


def _spec_by_words(id: str, version: int | None, library: Library | None) -> dict[str, Any]:
    """What plain words find. A name that nothing has is refused, with what comes close."""
    names = {name for name, _ in TABLE} | QUERIES.keys() | {name for name, _, _ in _all_api_targets()}
    close = _search.suggestions(id, names | set(library.ids() if library else ()))
    message = f"nothing is named {id!r}.{close}"
    if "/" in id and library is None:
        message += " It looks like the id of a Library asset: pass library=..."
        raise Refused(message)
    result = _spec_search(id) if _search.wanted(id) else {"found": [], "nearest": []}
    if result["found"] and version is None and library is None and "_" not in id and "." not in id:
        return result
    near = "".join(f"\n  {entry['name']}: {entry['summary']}" for entry in (result["found"] or result["nearest"])[:3])
    message += " kata.spec(search='what you want to do') finds a tool by words." + (
        f" Nearest by the words in it:{near}" if near else ""
    )
    raise Refused(message)


def _spec_one(id: str | Algorithm | Asset, version: int | None, library: Library | None) -> dict[str, Any]:
    if isinstance(id, Algorithm):
        if version is not None and version != id.version:
            message = f"algorithm {id.id!r} is version {id.version}, not {version}"
            raise Refused(message)
        return id.spec
    if isinstance(id, Asset):
        return _spec_asset(id, version, library)
    if isinstance(id, str):
        return _spec_id(id, version, library)
    message = f"expected an algorithm id, query id, Algorithm, Asset or None, got {type(id).__name__}"
    raise Refused(message)


# A longer docstring is cut at the end of a sentence or list item.
_DOC_LETTERS = 3000
_ABBREV_END = _re.compile(r"\b(?:e\.g|i\.e)\.$")
_CODE_LINE = _re.compile(r"^(?:>>>|\.\.\.| {4})")


def _cut_doc(doc: str, limit: int) -> str:
    """Cut a long docstring at a clean boundary, without leaving a dangling colon, abbreviation or half-example."""
    cuts = {
        match.start() + (1 if match[0].startswith(".") else 0)
        for match in _re.finditer(r"\n\n|\n- |\.\n|\. ", doc[:limit])
    }
    for pos in sorted(cuts, reverse=True):
        kept = doc[:pos].rstrip()
        if not kept or kept.endswith(":") or _ABBREV_END.search(kept):
            continue
        rest_line = doc[pos:].lstrip("\n").partition("\n")[0]
        last_line = kept.rpartition("\n")[2]
        if last_line.startswith((">>>", "...")) or (
            _CODE_LINE.match(last_line) and ((pos < len(doc) and doc[pos] != "\n") or _CODE_LINE.match(rest_line))
        ):
            continue
        return kept
    return doc[:limit].rstrip()


def _brief(full: dict[str, Any]) -> dict[str, Any]:
    """A spec without what can be asked for by itself: the end of a long docstring, and the types inside of types."""
    out = dict(full)
    name = full.get("id") or full.get("name")
    doc = full.get("doc") or ""
    if len(doc) > _DOC_LETTERS:
        kept = _cut_doc(doc, _DOC_LETTERS)
        out["doc"] = kept
        rest = doc[len(kept) :]
        params = (*full.get("inputs", ()), *full.get("parameters", ()))
        unsaid = [param for param in params if f"`{param}" not in kept]
        defined_later = [
            param for param in params if _re.search(rf"(?m)^`{param}`\s+|`{param}`(?:(?!\n\n)[^.])*:\s*\n\s*-", rest)
        ]
        later = (
            [param for param in unsaid if f"`{param}" in rest] + defined_later + _re.findall(r"(?m)^\s*- `(\w+)", rest)
        )
        about = f" about {', '.join(dict.fromkeys(later))} and more" if later else ""
        out["more"] = (
            f"{len(rest)} more letters{about}: kata.spec({name!r}, search='...') finds the part about something, "
            "help() on the function prints all"
        )
    if "schemas" in full and full.get("module", "").startswith("kata.algorithms."):
        schemas = full["schemas"]
        fields = " ".join(field["type"] for schema in schemas.values() for field in schema.values())
        inner = [name for name in schemas if _re.search(rf"\b{name}\b", fields)]
        out["schemas"] = {name: schema for name, schema in schemas.items() if name not in inner}
        out["type_docs"] = {name: about for name, about in full.get("type_docs", {}).items() if name not in inner}
        if inner:
            out["types"] = f"{', '.join(inner)}: kata.spec({inner[0]!r}) explains one and lists its fields"
    return out


def spec(  # noqa: PLR0913
    id: str | Algorithm | Asset | None = None,
    version: int | None = None,
    *,
    library: Library | None = None,
    module: str | None = None,
    search: str | None = None,
    input_type: str | None = None,
    summary: bool = False,
) -> Any:
    """Find a tool for what you want to do, list all that are available, or explain one: parameters, ranges, docstring.

    To find and list:
    - `kata.spec(search="push clothes out of the skin")`: a few English words. Under `found` up to 6 tools, best first,
      each with its `summary` and, where the summary does not tell, the `match` in its text. `unknown` has the words
      that nothing here uses, with the nearest it does. If none clearly matches, `found` is empty and `nearest` has
      those that share words with it: that does not mean that there is no tool. `absent` says what Kata leaves out.
      `module` and `input_type` narrow the search.
    - `kata.spec()`: every module with what it is about and the names of its tools.
    - `kata.spec(module="hair")`, `kata.spec(input_type="Skeleton")`, `kata.spec(summary=True)`: the steps and queries
      of a module, those that take a type of value, or all, each with its summary.

    To explain one, `id` is a step or query (`"recompute_normals"` or `"shading.recompute_normals"`), an API name
    (`"export_vrm"`, `"external.read"`, `"Library.add"`, `"Geometry.polygons"`, `"Character.apply"`, `"register"`),
    `"api"`, or an `Algorithm`/`Asset` (pass `library=` to look up Library assets by id). Words that name nothing are
    searched for. `kata.spec("subd_fit", search="mirror")` gives only the parts of a long docstring about something.

    A step or query lists declared numeric ranges and Literal choices under `parameters`, in `range` and `options`.
    A range applies to every number, including sequence items and mapping values. Square brackets include an
    endpoint and parentheses exclude it. Checked floats must be finite. `schemas` has the fields of a mapping
    that a parameter takes, `types` names those inside of it, and naming a type or alias (`kata.spec("SubdStageSpec")`,
    `kata.spec("Chain")`, `kata.spec("Rotation")`) explains it.
    A long docstring ends early, and `more` says so. `registered(id).spec` in `kata.core.algorithm` has everything.

    `kata.spec("standard")` lists the standard names: the part slots (`head/face`, `eye/iris`), joints, expressions and
    landmarks a finished character uses. Export reads parts, joints and morphs by them without a mapping.
    """
    _check_version(version)
    if not isinstance(summary, bool):
        message = f"summary must be a bool, got {type(summary).__name__}"
        raise Refused(message)
    if id is not None and (summary or module is not None or input_type is not None):
        message = "module, input_type, and summary filters can only be used when id is None"
        raise Refused(message)
    if id is None:
        if version is not None:
            message = "pass an algorithm id when naming a version"
            raise Refused(message)
        return _spec_catalog(module=module, search=search, input_type=input_type, summary=summary)
    if search is not None:
        return _spec_part(id, version, library, search)
    return _brief(_spec_one(id, version, library))


def _cached_step_count(character: Character, *, exclude: Collection[str] = ()) -> int:
    evaluation = character._evaluation  # noqa: SLF001
    return len(
        {
            step_id
            for step_id, fp in evaluation.reachable
            if step_id not in exclude and evaluation.was_cached(step_id, fp)
        }
    )


def _save_summary_receipt(character: Character, *, first_save: bool = False, note: str = "") -> Receipt:
    evaluation = character._evaluation  # noqa: SLF001
    created = tuple(sorted(evaluation.finals)) if first_save else ()
    recomputed = tuple(
        dict.fromkeys(step_id for step_id, fp in evaluation.reachable if evaluation.was_computed(step_id, fp))
    )
    cached = _cached_step_count(character, exclude=set(recomputed))
    pending = tuple(evaluation.pending)
    known_warnings: list[str] = []
    for step_id, fp in evaluation.reachable:
        step_warns = evaluation.warned(step_id, fp, read_cache=False)
        if step_warns:
            known_warnings.extend(f"{step_id}: {line}" for line in step_warns)
    for step_id, why in evaluation.pending.items():
        known_warnings.append(f"{step_id}: {why}")
    warns = tuple(dict.fromkeys(known_warnings))
    return Receipt(
        created=created,
        recomputed=recomputed,
        pending=pending,
        warnings=warns,
        warnings_added=warns if first_save else (),
        warnings_unsure=warns if not first_save else (),
        cached=cached,
        sources=character.sources,
        note=note,
    )


def _preload_previous_finals(prev_eval: evaluate.Evaluation) -> bool:
    for read in prev_eval.finals.values():
        root = (read.step, read.horizon)
        if root in prev_eval._entries:  # noqa: SLF001
            continue
        mark = prev_eval._marks["step", read.step, read.horizon]  # noqa: SLF001
        entry = prev_eval._lookup_entry(read.step, mark.fingerprint)  # noqa: SLF001
        if entry is None:
            return False
        prev_eval._entries[root] = entry  # noqa: SLF001
    return True


def _diff_previous_save(character: Character, folder: Path, store_root: Path) -> Receipt:
    if not (folder / native.RECIPE).is_file():
        return _save_summary_receipt(character, first_save=True)
    not_cached = "slot diff skipped: prior saved build is not cached for this Kata version"
    unreadable = "slot diff skipped: prior saved build could not be opened without recomputing"
    pending_mismatch = "slot diff skipped: prior saved build has pending steps under the current Library"
    try:
        prev_recipe, prev_store = native.read(folder, store_dir=store_root)
        prev_store.cache = native.read_only_cache(prev_store.cache, character.store.cache)
        prev = Character(character.library, prev_recipe, prev_store)
        prev_eval = prev._evaluation  # noqa: SLF001
        evaluation = character._evaluation  # noqa: SLF001
        if any(evaluation.pending.get(step_id) != why for step_id, why in prev_eval.pending.items()):
            return _save_summary_receipt(character, note=pending_mismatch)
        if prev_eval.plan() or not _preload_previous_finals(prev_eval):
            return _save_summary_receipt(character, note=not_cached)
        if (
            prev.recipe == character.recipe
            and prev_eval.reachable == evaluation.reachable
            and "values" not in character.__dict__
        ):
            return Receipt(
                pending=tuple(evaluation.pending),
                cached=_cached_step_count(character),
                sources=character.sources,
            )
        _ = character.values
        ran = {
            step_id: evaluation.result(node).report
            for (step_id, fp), node in evaluation.reachable.items()
            if (step_id, fp) not in prev_eval.reachable and evaluation.was_computed(step_id, fp)
        }
        return character._receipt_since(prev, ran, cached=_cached_step_count(character, exclude=set(ran)))  # noqa: SLF001
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        EOFError,
        KeyError,
        _zipfile.BadZipFile,
        _json.JSONDecodeError,
        Refused,
        Failed,
    ):
        return _save_summary_receipt(character, note=unreadable)


def save(
    character: Character,
    folder: str | Path,
    *,
    cache: Literal["reachable", "all", "none"] = "reachable",
    store: str | Path | None = None,
) -> Receipt:
    """Save a character to disk, in a folder, and tell what changed since it was last saved there.

    Write a character atomically in the native format and return a `Receipt` summarizing the build or diff.

    When `folder` already contains a saved `recipe.json` whose prior outputs are cached for this Kata version,
    returns a slot-level diff `Receipt` against that prior build without running any old algorithms; otherwise
    returns a build summary `Receipt` with a note explaining why the slot diff was skipped.

    `cache` controls which cached step entries are persisted:
    - `"reachable"` (default): only entries reachable from the character's current recipe evaluation;
    - `"all"`: every entry currently in `character.store.cache`;
    - `"none"`: an empty cache.

    The folder can be opened elsewhere, also without its cache: `open` then runs the steps again. What it does not hold
    are the assets of the Library. To take a character to another machine, take the Library folder with it. Without
    that, a shared recipe (`Character.use`) is refused, and a step that reads an asset or has its code in the Library
    stays pending unless `Character.freeze` has stored its value, which the folder does hold.

    When `store` is given, `recipe.json` is written to `folder` while `arrays/`, `blobs/`, `kept/`, and `cache/`
    are written additively to `store`, allowing multiple characters to share one content-addressed store. It has to go
    along with the folder.
    """
    if cache not in ("reachable", "all", "none"):
        message = f"unknown cache mode {cache!r}; expected 'reachable', 'all', or 'none'"
        raise ValueError(message)
    character._require_editable("save")  # noqa: SLF001
    folder_path = Path(folder)
    store_path = folder_path if store is None else Path(store)
    evaluation = character._evaluation  # noqa: SLF001
    save_receipt = _diff_previous_save(character, folder_path, store_path)
    if cache == "all":
        scoped_cache = character.store.cache
    elif cache == "none":
        scoped_cache = {}
    else:
        scoped_cache = native.filter_cache(character.store.cache, evaluation.reachable_fingerprints())
    store_obj = replace(character.store, cache=scoped_cache)
    native.write(folder_path, character.recipe, store_obj, store_dir=None if store is None else Path(store))
    if events.has_listeners():
        events.emit("native.saved", {"folder": folder_path.name, "character": character})
    return save_receipt


def open(
    folder: str | Path,
    library: Library,
    *,
    store: str | Path | None = None,
    cache: str | Path | bool | None = "auto",
) -> Character:
    """Load a saved character. Cached steps do not run again.

    Read a character saved by `save` (from `store` when shared). Cached steps do not run again.

    `cache` layers a persistent disk cache (`"auto"`, a folder path, or `False`/`None` to use only the saved
    folder's cache). Steps that are pending here are told as a `StepWarning`, with how to go on. Refused when a
    large parameter or a kept value the recipe rests on is not in the folder, or a shared recipe not in the Library.
    """
    cache_dir = _resolve_cache_dir(cache=cache)
    root = Path(folder if store is None else store)
    try:
        recipe, loaded_store = native.read(Path(folder), store_dir=root)
    except native.KeptArchiveError as err:
        raise Refused(str(err)) from err
    if cache_dir is not None:
        loaded_store.cache = native.layer_cache(loaded_store.cache, native.DiskCache(cache_dir))
    character = Character(library, recipe, loaded_store)
    pending = character._evaluation.pending  # noqa: SLF001
    _tell(
        "the character has pending steps",
        receipt.outline_warnings([f"{id}: {why}" for id, why in pending.items()], character.sources),
    )
    if events.has_listeners():
        events.emit("native.opened", {"folder": Path(folder).name, "character": character})
    return character


def gc(  # noqa: PLR0913
    store_or_folder: str | Path,
    *,
    roots: Iterable[str | Path] | None = None,
    library: Library | None = None,
    min_age_seconds: float = 3600.0,
    include_arrays: bool = False,
    include_kept: bool = False,
) -> dict[str, int]:
    """Free disk space: delete cached results that no saved character needs.

    Collect unreferenced cache refs, expired build stamps, and orphaned blobs in a native store.

    By default (`include_arrays=False, include_kept=False`), only prunes `cache/` and unreferenced `blobs/*.npz`
    while respecting the `min_age_seconds` grace window on file mtimes so concurrent writers never race with GC.
    Pass `include_arrays=True` or `include_kept=True` with `roots` covering every character folder sharing the
    store (optional for a self-contained character folder containing `recipe.json`) to prune unreferenced arrays
    or kept entries as well. Pass `library` for shared-recipe `Use` entries. Without it, GC preserves current cache
    references when a root depends on assets or published code whose availability can affect the result.
    """

    def reachable_fingerprints(recipe: Recipe, root: Path) -> tuple[set[str] | None, set[str]]:
        if library is None and any(isinstance(item, Use) for item in recipe.entries):
            message = f"gc root {root} contains shared-recipe Use entries, pass library=... to expand them"
            raise ValueError(message)
        return evaluate.reachable_fingerprints_for_gc(recipe, library), set(local_freezes(recipe.entries).values())

    return native.gc(
        store_or_folder,
        roots=roots,
        min_age_seconds=min_age_seconds,
        include_arrays=include_arrays,
        include_kept=include_kept,
        reachable_fingerprints=reachable_fingerprints,
    )


def compare(
    before: Character | Mapping[str, Value],
    after: Character | Mapping[str, Value],
) -> Receipt:
    """Tell what changed between two versions of a character, or because of an edit: slots, attributes, warnings.

    Compare two characters (or value mappings) and return a `Receipt` of slot and attribute differences.

    Between two characters it also tells the warnings one has and the other has not, as `warnings_added` and
    `warnings_removed`. A mapping has no steps, so nothing is known of its warnings.

    >>> import tempfile
    >>> import kata
    >>> from kata.algorithms.shape import transform
    >>> from kata.algorithms.source import load
    >>> with tempfile.TemporaryDirectory() as root:
    ...     lib = kata.Library(root)
    ...     tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    ...     mesh = lib.add("tri", tri, kind="geometry", source="test", author="test", license="MIT")
    ...     a = kata.Character(lib).apply(load, "m", value=mesh)
    ...     b = a.apply(transform, "m", matrix=[[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    ...     r = kata.compare(a, b)
    ...     (r.created, r.removed, sorted(r.changed))
    ((), (), ['m'])
    """
    if isinstance(before, Character) and isinstance(after, Character):
        # Reading them works out what neither store remembers, so none is missed.
        _ = before.warnings, after.warnings
        was, now = before._evaluation, after._evaluation  # noqa: SLF001
        ran: dict[str, Any] = {}
        for (step_id, fp), node in now.reachable.items():
            if (step_id, fp) not in was.reachable and now.was_computed(step_id, fp):
                ran[step_id] = now.result(node).report
        cached = _cached_step_count(after, exclude=set(ran))
        return after._receipt_since(before, ran, cached=cached)  # noqa: SLF001
    return receipt.compare(_values(before), _values(after))


def _values(target: Character | Mapping[str, Value]) -> Mapping[str, Value]:
    return target.values if isinstance(target, Character) else target


def _origin(target: Character | Mapping[str, Value]) -> io_export.Origin:
    return (
        io_export.Origin(target.made_into, target.pending, target.making)
        if isinstance(target, Character)
        else io_export.NO_ORIGIN
    )


def export_glb(
    target: Character | Mapping[str, Value],
    *,
    mapping: Data | Mapping[str, Any] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    spring_bones: Data | Mapping[str, Any] | None = None,
    shading_normals: Literal["bake_to_normal", "keep"] = "bake_to_normal",
) -> tuple[bytes, dict[str, Any]]:
    """Export a character as GLB (glTF) for Blender, Unity, Godot or the web, with a report of what was lost.

    Export a character or value mapping to standard metallic-roughness GLB bytes and a loss report.

    A part of a character stays only when the file would miss nothing: it is bare (no material, weights or morphs) and
    another part was made from it, or it was copied in place into a slot that is still the same part, with its faces,
    materials, weights and morph values. A standard part name (`kata.spec("standard")`) keeps a bare one in. A left side
    and the right one mirrored from it leave together, and so do a part and its copies in other places. Everything else
    leaves, and a part others were made from is warned of, as it may be a step on the way. `mesh.set_deliver` settles
    any of it. The skeleton is the slot `skeleton`, or else the finished one; a posed skeleton and a part posed
    by it are only looks. A value mapping exports every part in it whose `whole["deliver"]` is not False.
    `report["exported"]` says what the file holds and from which slot, `report["skipped"]` why each other part stayed.

    `mapping`, `drivers`, and `spring_bones` (`VRMC_springBone` 1.0) default to matching `Data` slots in `target`
    (such as those returned by `kata.io.external.read`) when not passed explicitly.
    - `mapping`: `{"bones": {kata_joint: skeleton_joint}, "expressions": {kata_expr: [{"part", "morph", "weight"}]}}`
      using **Kata canonical names** (`pelvis`, `upper_arm.L`, `thigh.L`, `eye.blink`), NOT VRM camelCase.
    - `drivers`: `{driven_joint: {"source": source_joint, "weight": float, "roll": "X"|"Y"|"Z"|None}}`.
    - `spring_bones`: `{"colliders": {name: {"joint": str, "shape": {"kind": "sphere", "offset": [x,y,z],
      "radius": float} | {"kind": "capsule", "offset": [x,y,z], "radius": float, "tail": [x,y,z]}}},
      "collider_groups": {group: [collider_name, ...]}, "springs": [{"name": str|None, "joints": [{"joint": str,
      "hit_radius": float, "stiffness": float, "gravity_power": float, "gravity_dir": [x,y,z], "drag_force": float}],
      "collider_groups": [group, ...], "center": joint|None}]}`.
    - `shading_normals`: `"bake_to_normal"` (default, writes `corner["shading_normal"]` into glTF `NORMAL`) or
      `"keep"` (keeps geometric `NORMAL` and exports `shading_normal` as custom `_SHADING_NORMAL`). Custom
      `_OUTLINE_NORMAL`, `_OUTLINE_WIDTH`, `_OUTLINE_Z`, and `_FLOW` (`VEC2`) attributes are exported when present.

    Returns `(glb_bytes, report)`; `report` has `losses`, `defaults`, `warnings`, `exported`, `skipped` and `manifest`.
    """
    return io_export.export_glb(
        _values(target),
        origin=_origin(target),
        mapping=mapping,
        drivers=drivers,
        spring_bones=spring_bones,
        shading_normals=shading_normals,
    )


def export_vrm(  # noqa: PLR0913
    target: Character | Mapping[str, Value],
    *,
    meta: Mapping[str, Any],
    mapping: Data | Mapping[str, Any] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    spring_bones: Data | Mapping[str, Any] | None = None,
    profile: str | Path = "vrm1",
    normals: Literal["transform", "recompute"] = "transform",
    shading_normals: Literal["bake_to_normal", "keep"] = "bake_to_normal",
    look_at: Literal["auto", "expression", "bone"] = "auto",
    look_at_output_scale: float | None = None,
    look_at_ranges: float | Mapping[str, float] | None = None,
    first_person: Mapping[str, io_export.FirstPersonType] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Export a character as VRM 1.0 for VTuber and VR apps, with a report of what was lost.

    Export a character or value mapping to VRM 1.0 bytes (direct MToon + humanoid validation) and a loss report.
    VRChat reads no VRM files: its avatars are built in Unity, from this file with a converter or from `export_glb`.

    Which parts and skeleton leave is as in `export_glb`. Standard names need no `mapping`: without `bones` in it each
    joint named by the Kata standard is that bone. Without `expressions` each morph named by a standard expression
    (`eye.blink`, `mouth.aa`) is bound to it on every part that has it, the slot `expression` adds those made of
    several morphs (`{name: {"morphs": [{"morph", "weight"}]}}`, as `eye_rig` gives them), and compounds
    such as `happy` follow when all they are made of is there. The report names the morphs nothing drives.

    `meta` requires `name` (str) and `authors` (list[str]); `version` is optional and `licenseUrl` defaults to
    `https://vrm.dev/licenses/1.0/`. `mapping`, `drivers`, and `spring_bones` default to matching `Data` slots in
    `target` (such as from `kata.io.external.read`):
    - `mapping`: `{"bones": {kata_joint: skeleton_joint}, "expressions": {kata_expr: [{"part", "morph", "weight"}]}}`.
      Keys MUST use **Kata canonical bone names** (`pelvis`, `spine`, `chest`, `head`, `upper_arm.L`, `forearm.L`,
      `hand.L`, `thigh.L`, `shin.L`, `foot.L`) and canonical expression names (`eye.blink`, `mouth.aa`, `happy`),
      NOT VRM camelCase names (`hips`, `leftUpperArm`, `blink`).
    - `drivers`: `{driven_joint: {"source": source_joint, "weight": float, "roll": "X"|"Y"|"Z"|None}}`.
    - `spring_bones` (`VRMC_springBone` 1.0): `{"colliders": {name: {"joint": str, "shape": {"kind": "sphere",
      "offset": [x,y,z], "radius": float} | {"kind": "capsule", "offset": [x,y,z], "radius": float, "tail": [x,y,z]}}},
      "collider_groups": {group: [collider_name, ...]}, "springs": [{"name": str|None, "joints": [{"joint": str,
      "hit_radius": float, "stiffness": float, "gravity_power": float, "gravity_dir": [x,y,z], "drag_force": float}],
      "collider_groups": [group, ...], "center": joint|None}]}` (strict descendant chains, exclusive across springs).

    `normals` is `"transform"` (preserve authored normals) or `"recompute"` (regenerate smooth unit normals).
    `shading_normals` is `"bake_to_normal"` (default, writes rest-rotated `corner["shading_normal"]` into glTF `NORMAL`)
    or `"keep"` (keeps geometric `NORMAL` and exports rest-rotated `shading_normal` as custom `_SHADING_NORMAL`).
    Custom `_OUTLINE_NORMAL`, `_OUTLINE_WIDTH`, `_OUTLINE_Z`, and `_FLOW` (`VEC2`) attributes are exported when present.
    `first_person` maps exported mesh slot names to `"auto"`, `"both"`, `"thirdPersonOnly"` or `"firstPersonOnly"`.
    Each material of a split slot gets the same mode. Unlisted slots receive no annotation. By default this uses
    the `first_person` Data slot from a VRM import. Pass an empty mapping to omit all annotations.
    `look_at="auto"` bakes gaze into expressions when an `eye.look_*` turn has a matching exported morph bind.
    Otherwise it uses the mapped eye bones, or existing gaze morphs when the pair is missing. `"expression"`
    bakes each turn with its morphs so lids follow the gaze. The eye nodes remain in the skin, outside the humanoid
    mapping. A gaze entry in `mapping["expressions"]` can supply `{"joints": turns, "morphs": binds}` or just
    binds to use the turns of the same name from `expression`.
    `"bone"` needs both eye bones. An explicit `look_at_output_scale` selects bones in `"auto"` and conflicts
    with `"expression"`. It sets the eye turn in degrees at maximum input (above 0 through 90, default 10 in vrm1).
    `look_at_ranges` sets input angles in degrees (above 0 through 180). Pass one number or a mapping with
    `horizontal`, `vertical` or individual directions (`horizontal_inner`, `horizontal_outer`, `vertical_up`,
    `vertical_down`). Individual directions take precedence. Unspecified angles use expression turns or the profile.
    By default a VRM import supplies the gaze mode, origin and range maps from the `look_at` Data slot.
    Returns `(vrm_bytes, report)` with keys `losses`, `defaults`, `warnings`, `exported`, `skipped`, `manifest`.
    """
    return io_export.export_vrm(
        _values(target),
        origin=_origin(target),
        meta=meta,
        mapping=mapping,
        drivers=drivers,
        spring_bones=spring_bones,
        profile=profile,
        normals=normals,
        shading_normals=shading_normals,
        look_at=look_at,
        look_at_output_scale=look_at_output_scale,
        look_at_ranges=look_at_ranges,
        first_person=first_person,
    )


def export_mtlx(
    target: Character | Mapping[str, Value],
    *,
    image_files: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Export the materials of a character as MaterialX (`.mtlx`).

    Export materials from a character or value mapping to standard `open_pbr_surface` `.mtlx` XML.
    """
    return io_export.export_mtlx(_values(target), origin=_origin(target), image_files=image_files)


def export_usd(  # noqa: PLR0913
    target: Character | Mapping[str, Value],
    *,
    path: str | Path | None = None,
    format: Literal["usd", "usda", "usdc", "usdz"] | None = None,  # noqa: A002
    image_files: Mapping[str, str] | None = None,
    mapping: Data | Mapping[str, Any] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    spring_bones: Data | Mapping[str, Any] | None = None,
    include_non_deliver: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Export a character as OpenUSD (`.usdz`, `.usda`, `.usdc`, `.usd`), for Blender, Houdini or Omniverse.

    Export a character or value mapping to OpenUSD (`.usdz`, `.usda`, `.usdc`, or `.usd`) bytes and a report.

    `format` is inferred from `path`'s suffix or defaults to `"usdz"` when `path` is None; when `path` is given,
    writes the stage (plus companion textures for non-USDZ formats) to disk as well as returning the bytes.
    Preserves quads, edge/corner creases, `kata:*` primvars, `UsdSkel`, and MaterialX `open_pbr_surface`.
    The Skeleton prim stores non-default scale inheritance and follow links, plus `mapping`, `drivers`, and every
    `pose_driver` slot (including fitted pose driver arrays) as custom `kata:*` attributes. Explicit arguments override
    the `mapping` and `drivers` slots.
    `spring_bones` is recorded as omitted in `report["losses"]` when supplied.
    Kata reads this data back. Other USD consumers need their own support to evaluate it.
    Faceless edge-curve geometries (`len(face["size"]) == 0` with `edge["point"]`) export as linear
    `UsdGeom.BasisCurves` with `widths`, `curve_normal`, `point["curve_*"]` vertex primvars, `edge["curve_*"]`
    attributes, and `edge["region/*"]` masks. Which parts and skeleton leave is as in `export_glb`;
    `include_non_deliver=True` exports every part, also those left out otherwise.
    Returns `(usd_bytes, report)` with keys `losses`, `defaults`, `warnings`, `exported`, `skipped`, `manifest`.
    """
    return io_export.export_usd(
        _values(target),
        origin=_origin(target),
        path=path,
        format=format,
        image_files=image_files,
        mapping=mapping,
        drivers=drivers,
        spring_bones=spring_bones,
        include_non_deliver=include_non_deliver,
    )


def map_for_export(
    target: Character | Mapping[str, Value],
    format: Literal["gltf", "vrm1"],  # noqa: A002
    *,
    look_at: Literal["auto", "expression", "bone"] = "auto",
) -> tuple[dict[str, Value], dict[str, Any]]:
    """Preview an export with `kata.render`: the parts, skeleton and materials as the file would hold them.

    VRM previews read the in-memory export, including its T-pose, material splits and spring checks. Split parts
    use `part/<exported name>`. The report maps each name to its source slot. Preview also works before all
    required humanoid bones and publication metadata are present. `look_at` selects gaze as in `export_vrm`.
    """
    return io_export.map_for_export(_values(target), format, origin=_origin(target), look_at=look_at)


def _own_rig(values: Mapping[str, Value]) -> Skeleton:
    rigs = {slot: held for slot, held in values.items() if isinstance(held, Skeleton)}
    if not rigs:
        message = (
            "turns need a skeleton, and there is none. For a body of Kata use library.get('rig.body'), for another "
            "mesh see kata.spec('rig.append_chains')"
        )
        raise Refused(message)
    if len(rigs) > 1 and "skeleton" not in rigs:
        message = f"there are several skeletons: {sorted(rigs)}; write the one to pose to the slot 'skeleton'"
        raise Refused(message)
    return rigs.get("skeleton") or next(iter(rigs.values()))


def _own_drivers(values: Mapping[str, Value]) -> Data | None:
    """The joints that follow others. The slot can hold a pose driver instead, which `_own_pose` asks by itself."""
    held = values.get("drivers")
    if not isinstance(held, Data) or not isinstance(held.value, _abc.Mapping):
        return None
    rules = pose_driver.joint_rules(held.to_plain())
    return Data(rules) if rules else None


def _own_pose(
    values: Mapping[str, Value], turns: Mapping[str, Any], space: Literal["model", "local"]
) -> tuple[Skeleton, Data | None]:
    """A character's skeleton with these turns and what its drivers make of them, and the morphs that go with it."""
    own = _own_rig(values)
    drivers = _own_drivers(values)
    rig = algorithms.rig
    pose: Data | None = None
    for held in values.values():
        if isinstance(held, Data) and isinstance(held.value, _abc.Mapping) and held.value.get("kind") == "pose_driver":
            given = {"turns": turns, "space": space} if pose is None else {"pose": pose}
            pose, _ = rig.eval_pose_driver(own, held, **given)
    if pose is None:
        return rig.pose_skeleton(own, turns=turns, space=space, drivers=drivers), None
    return rig.pose_skeleton(own, pose=pose, drivers=drivers), pose


def _hanging(
    values: Mapping[str, Value], posed: Skeleton, turns: Mapping[str, Any], springs: str | Mapping[str, float]
) -> Skeleton:
    """A posed skeleton with its springs at rest, or in the middle of the move to that pose."""
    held = values.get("spring_bones")
    if springs == "off" or not isinstance(held, Data) or not isinstance(held.value, _abc.Mapping):
        return posed
    table = held.to_plain()
    table["springs"] = [
        row for row in table.get("springs", ()) if not any(entry["joint"] in turns for entry in row["joints"])
    ]
    if not table["springs"]:
        return posed
    hung: Skeleton
    if isinstance(springs, str):
        hung, _ = algorithms.simulate.spring_settle(posed, spring_bones=table)
    else:
        hung, _ = algorithms.simulate.spring_swing(_own_rig(values), posed, spring_bones=table, **springs)
    return hung


def reach(
    target: Character | Mapping[str, Value],
    reaches: Mapping[str, Any],
    *,
    turns: Mapping[str, Any] | None = None,
    mirror: bool = False,
    on: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Put the hands or feet of a character on a place, such as hands on hips: get the turns to give to `kata.posed`.

        hips = {"hand.L": {"at": "waist.L", "toward": [1, 0, 0], "touch": "palm.L", "pole": [1, 0, -1]}}
        turns, report = kata.reach(c, hips, mirror=True)
        picture = kata.render(kata.posed(c, turns=turns, mirror=False))

    `reaches` gives for each hand or foot where it goes, a `Touch`: `kata.spec("Touch")` tells what it takes. `turns` is
    the rest of the pose, as for `kata.posed`, and comes back with those of the limbs added. Change any of them before
    you pose. `on` is the slot of the skin whose lines and regions the places name, which is found if only one part is
    skinned. See `rig.reach_turns` for the report, and `skin.limb_crossings` for what passes into the body.
    """
    values = _values(target)
    rigs = _own_rig(values)
    skins = {
        slot: part
        for slot, part in values.items()
        if isinstance(part, Geometry) and "skin_joint" in part.point and part.whole.get("deliver", True)
    }
    if isinstance(target, Character):
        skins = {
            slot: part for slot, part in skins.items() if slot in io_export.pose_parts(values, _origin(target), rigs)
        }
    if on is None and len(skins) != 1:
        message = f"give on, the slot of the skin that the places are on, one of {sorted(skins)}"
        raise Refused(message)
    skin = skins.get(next(iter(skins)) if on is None else on)
    if skin is None:
        message = f"on={on!r} is no skinned part; there are {sorted(skins)}"
        raise Refused(message)
    found: tuple[dict[str, Any], dict[str, Any]] = algorithms.rig.reach_turns(
        rigs, skin, reaches=reaches, turns=turns, drivers=_own_drivers(values), mirror=mirror
    )
    return found


def posed(  # noqa: PLR0913
    target: Character | Mapping[str, Value],
    skeleton: Skeleton | None = None,
    *,
    turns: Mapping[str, Any] | None = None,
    space: Literal["model", "local"] = "model",
    pose: Data | None = None,
    mirror: bool = False,
    rest: Skeleton | None = None,
    springs: Literal["rest", "off"] | Mapping[str, float] = "rest",
) -> dict[str, Value]:
    """Show a skinned character in a pose, for `kata.render`: every part with weights moves with the skeleton.

        picture = kata.render(kata.posed(c, turns={"upper_arm.L": {"z": 60}, "shin.L": {"x": 90}}, mirror=True))

    `turns`, `space` and `mirror`, for both sides alike, are those of `rig.pose_skeleton`. They move
    the skeleton in the slot `skeleton`, with the twist and helper joints of the slot `drivers`, and every pose driver
    from `rig.fit_pose_driver` adds its corrective shapes. `kata.reach` gives the turns that put a hand on a place.

    Hair and cloth with springs in the slot `spring_bones` hang as they come to rest in the pose. Give
    `springs={"over_s": 0.25}` to see them as the body stops after moving there from its rest in a quarter of a second,
    with `"at_s": 0.4` a little later, and `"off"` for no springs. A chain that `turns` name stays as it was turned.

    Turns count from the pose in which the skeleton rests. A VRM file rests in a T whatever you exported. For turns made
    for the original, give its skeleton as `rest`: `kata.posed(kata.io.external.read("body.vrm")[0], turns=turns,
    rest=c["skeleton"])`.

    For any other pose, give a `skeleton` that is posed already: the character's own one as `rig.pose_skeleton`,
    `simulate.spring_settle` or `simulate.spring_swing` returns it. `pose`, from `rig.eval_pose_driver`, `face.eye_gaze`
    or `rig.rig_pose`, also moves the morphs it names. A binding with a slot applies only there.

    A Character omits hidden parts, intermediate meshes and saved poses. The skeleton's bind pose identifies samples
    even when the character holds several rigs. Use `mesh.set_deliver(deliver=True)` to keep one, or pass
    `dict(c.values)` to pose every slot. Materials and images stay as they are. So do parts without weights, and a
    `StepWarning` names them.

    >>> import kata
    >>> from kata.algorithms import rig, simulate, skin
    >>> chain = [("head", [0, 1, 0]), ("a", [0, 1, 0]), ("b", [0.2, 1, 0])]
    >>> springs = {"lock": ["a", "b"]}
    >>> sk = rig.append_chains(chains=[chain])
    >>> lock = kata.Geometry.polygons([[0, 1, 0], [0.2, 1, 0], [0.2, 1, 0.1]], [0, 1, 2])
    >>> parts = {"hair": skin.bind_chains(lock, sk, chains=springs, root_joint="head")[0], "skeleton": sk}
    >>> turned = rig.pose_skeleton(sk, turns={"head": {"axis": [0, 0, 1], "degrees": -90}})
    >>> held, _ = simulate.spring_settle(turned, spring_bones=rig.spring_bones(sk, chains=springs)[0])
    >>> float(kata.posed(parts, held)["hair"].point["position"][1, 1].round(2))
    0.800000011920929
    >>> float(kata.posed(parts, turns={"head": {"z": -90}})["hair"].point["position"][1, 1].round(2))
    0.800000011920929
    """
    values = _values(target)
    if (skeleton is None) == (turns is None) or (turns is not None and pose is not None):
        message = "give turns, or a posed skeleton with an optional pose"
        raise Refused(message)
    if mirror and (turns is None or space != "model"):
        message = "mirror takes turns about model axes; give those, or write out both sides"
        raise Refused(message)
    if rest is not None and (turns is None or space != "model"):
        message = "rest goes with turns about model axes"
        raise Refused(message)
    if skeleton is None:
        turns = mesh_mirror.turns_of_both_sides(turns or {}) if mirror else turns or {}
        if rest is not None:
            turns = algorithms.rig.turns_from(rest, _own_rig(values), turns=turns, drivers=_own_drivers(values))
        skeleton, pose = _own_pose(values, turns, space)
        skeleton = _hanging(values, skeleton, turns, springs)
    moves_morphs = pose is not None and bool(pose.value.get("morphs"))

    def move(slot: str, value: Value) -> Value:
        if not isinstance(value, Geometry) or not (moves_morphs or "skin_joint" in value.point):
            return value
        out: Geometry = algorithms.skin.pose_skin(value, skeleton, pose=pose, part=slot)
        return out

    if isinstance(target, Character):
        values = io_export.pose_parts(values, _origin(target), skeleton)
    if left := [
        slot
        for slot, value in values.items()
        if isinstance(value, Geometry)
        and len(value.face.get("size", ()))
        and "skin_joint" not in value.point
        and value.whole.get("deliver", True)
    ]:
        message = f"no weights, so they stay where they are: {', '.join(left)}; skin.transfer_weights gives them some"
        _warnings.warn(message, StepWarning, stacklevel=2)
    return {slot: move(slot, value) for slot, value in values.items()}


_EXPORT_HANDLERS: dict[str, Any] = {
    "gltf": io_export.export_glb,
    "vrm1": io_export.export_vrm,
    "mtlx": io_export.export_mtlx,
    "usd": io_export.export_usd,
}
_EXPORT_INTERNAL = frozenset({"values", "origin", "profile", "format"})


def _export_options(handler: Any) -> frozenset[str]:
    return frozenset(
        name
        for name in _inspect.signature(handler).parameters
        if not name.startswith("_") and name not in _EXPORT_INTERNAL
    )


def _export_dispatch(
    target: Character | Mapping[str, Value],
    format_name: str | Path,
    kind: str,
    given: Mapping[str, Any],
    **extra: Any,
) -> tuple[bytes, dict[str, Any]] | tuple[dict[str, str], dict[str, Any]]:
    options = {fmt: _export_options(fn) for fmt, fn in _EXPORT_HANDLERS.items()}
    allowed = options[kind]
    passed = {name: val for name, val in given.items() if val is not None}
    if bad := sorted(passed.keys() - allowed):
        accepted = "; ".join(
            f"{name}: {', '.join(fmt for fmt, names in options.items() if name in names)}" for name in bad
        )
        if "path" in bad:
            target_out = "each XML document in the returned dict" if kind == "mtlx" else "the returned bytes"
            hint = f" Only USD exports write to path; write {target_out} directly."
        else:
            hint = ""
        message = (
            f"option(s) {', '.join(bad)} are not supported for {format_name!r} export "
            f"(accepted by: {accepted}; {kind} supports: {', '.join(sorted(allowed))}).{hint}"
        )
        raise ValueError(message)
    result: tuple[bytes, dict[str, Any]] | tuple[dict[str, str], dict[str, Any]] = _EXPORT_HANDLERS[kind](
        _values(target), origin=_origin(target), **extra, **passed
    )
    return result


@overload
def export(
    target: Character | Mapping[str, Value],
    format: Literal["gltf"],
    *,
    mapping: Data | Mapping[str, Any] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    spring_bones: Data | Mapping[str, Any] | None = None,
    shading_normals: Literal["bake_to_normal", "keep"] = "bake_to_normal",
) -> tuple[bytes, dict[str, Any]]: ...


@overload
def export(
    target: Character | Mapping[str, Value],
    format: Literal["vrm1"] | Path,
    *,
    mapping: Data | Mapping[str, Any] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    spring_bones: Data | Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    normals: Literal["transform", "recompute"] = "transform",
    shading_normals: Literal["bake_to_normal", "keep"] = "bake_to_normal",
    look_at: Literal["auto", "expression", "bone"] = "auto",
    look_at_output_scale: float | None = None,
    look_at_ranges: float | Mapping[str, float] | None = None,
    first_person: Mapping[str, io_export.FirstPersonType] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...


@overload
def export(
    target: Character | Mapping[str, Value],
    format: Literal["mtlx"],
    *,
    image_files: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]: ...


@overload
def export(
    target: Character | Mapping[str, Value],
    format: Literal["usd", "usda", "usdc", "usdz"],
    *,
    mapping: Data | Mapping[str, Any] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    spring_bones: Data | Mapping[str, Any] | None = None,
    image_files: Mapping[str, str] | None = None,
    path: str | Path | None = None,
    include_non_deliver: bool = False,
) -> tuple[bytes, dict[str, Any]]: ...


def export(  # noqa: PLR0913
    target: Character | Mapping[str, Value],
    format: Literal["gltf", "vrm1", "mtlx", "usd", "usda", "usdc", "usdz"] | Path,  # noqa: A002
    *,
    mapping: Data | Mapping[str, Any] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    spring_bones: Data | Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    image_files: Mapping[str, str] | None = None,
    path: str | Path | None = None,
    normals: Literal["transform", "recompute"] | None = None,
    shading_normals: Literal["bake_to_normal", "keep"] | None = None,
    look_at: Literal["auto", "expression", "bone"] | None = None,
    look_at_output_scale: float | None = None,
    look_at_ranges: float | Mapping[str, float] | None = None,
    first_person: Mapping[str, io_export.FirstPersonType] | None = None,
    include_non_deliver: bool | None = None,
) -> tuple[bytes, dict[str, Any]] | tuple[dict[str, str], dict[str, Any]]:
    """Export a character to a file for a game engine, Blender or a VRM app: glTF, VRM, USD or MaterialX.

    Dispatches to `export_glb` (`'gltf'`), `export_vrm` (`'vrm1'` or a VRM profile JSON `Path`), `export_mtlx`
    (`'mtlx'`), or `export_usd` (`'usd'`, `'usda'`, `'usdc'`, `'usdz'`). Only options accepted by the chosen format
    may be passed (`None` leaves that format's own default). Only USD formats write to `path`; glTF/VRM return bytes
    and MaterialX returns `{name: xml}`.
    """
    given = {
        "mapping": mapping,
        "drivers": drivers,
        "spring_bones": spring_bones,
        "meta": meta,
        "image_files": image_files,
        "path": path,
        "normals": normals,
        "shading_normals": shading_normals,
        "look_at": look_at,
        "look_at_output_scale": look_at_output_scale,
        "look_at_ranges": look_at_ranges,
        "first_person": first_person,
        "include_non_deliver": include_non_deliver,
    }
    if format == "vrm1" or isinstance(format, Path):
        return _export_dispatch(target, format, "vrm1", given | {"meta": meta or {}}, profile=format)
    if format == "gltf":
        return _export_dispatch(target, format, "gltf", given)
    if format == "mtlx":
        return _export_dispatch(target, format, "mtlx", given)
    if format in ("usd", "usda", "usdc", "usdz"):
        return _export_dispatch(target, format, "usd", given, format=format)
    message = (
        f"unknown export format {format!r}; "
        "expected 'gltf', 'vrm1', 'mtlx', 'usd', 'usda', 'usdc', 'usdz', or a profile Path"
    )
    raise ValueError(message)
