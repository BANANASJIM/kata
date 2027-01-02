"""What an algorithm is to Kata: a function of values and parameters; built-ins live in TABLE, agent ones in Library."""

from __future__ import annotations

import functools
import hashlib
import inspect
import re
import sys
import types
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from kata.core import code, value
from kata.core.arguments import Constraint, Length, Range

if TYPE_CHECKING:
    from kata.core.asset import Asset, Library


class PointRows(dict[int, int]):
    """Selected row indices and stable IDs for one named algorithm output."""

    def __init__(self, output: str, pairs: Iterable[tuple[int, int]]) -> None:
        super().__init__(pairs)
        self.output = output


type PointSources = Annotated[
    Callable[[Mapping[str, Any], Mapping[str, Any], PointRows], Mapping[str, set[int]]],
    "Maps each output row in `PointRows` to the input point IDs that made it, for `Character.trace`.",
]

TABLE: dict[tuple[str, int], Algorithm] = {}
QUERIES: dict[str, Query] = {}
_LOADED: dict[tuple[str, str, int], Algorithm] = {}
VALUES = tuple(value.KINDS.values())


def _expand_alias(
    hint: Any, seen: frozenset[typing.TypeAliasType] = frozenset(), *, only_expandable: bool = True
) -> tuple[Any, frozenset[typing.TypeAliasType]]:
    """Bind generic aliases before inspecting the annotations inside them."""
    while (
        isinstance(origin := typing.get_origin(hint), typing.TypeAliasType)
        and (not only_expandable or _expandable_alias(origin))
        and origin not in seen
    ):
        seen = seen | {origin}
        body = origin.__value__
        args = dict(zip(origin.__type_params__, typing.get_args(hint), strict=True))
        if isinstance(body, typing.TypeVar):
            hint = args[body]
        elif params := getattr(body, "__parameters__", ()):
            hint = body[tuple(args[t] for t in params)]
        else:
            hint = body
    return hint, seen


def _plain(hint: Any) -> Any:
    if typing.get_origin(hint) is not typing.Annotated:
        return hint
    base, *extra = typing.get_args(hint)
    lengths = [item.count for item in extra if isinstance(item, Length)]
    if not lengths:
        return _plain(_expand_alias(base)[0])
    count = lengths[0]
    if typing.get_origin(base) is not Sequence or not typing.get_args(base):
        message = "Length needs a Sequence with an item type"
        raise TypeError(message)
    if len(lengths) != 1 or type(count) is not int or count < 1:
        message = "Length needs a single positive integer count"
        raise TypeError(message)
    return types.GenericAlias(tuple, typing.get_args(base) * count)


def _flatten_hint(hint: Any, seen: frozenset[typing.TypeAliasType] = frozenset()) -> tuple[Any, ...]:
    return tuple(branch for branch, _ in _union_branches(hint, seen, only_expandable=False))


_SEQUENCE_ORIGINS = (Sequence, Iterable, list, tuple)


def _sequence_value_types(hint: Any) -> tuple[type, ...]:
    found: list[type] = []
    for branch in _flatten_hint(hint):
        origin = typing.get_origin(branch)
        if origin is None or origin in (str, bytes, bytearray, Mapping) or origin not in _SEQUENCE_ORIGINS:
            continue
        args = typing.get_args(branch)
        if not args:
            continue
        elem_hint = args[0]
        for elem in _flatten_hint(elem_hint):
            if elem in VALUES and elem not in found:
                found.append(elem)
    return tuple(found)


@functools.cache
def _expandable_alias(alias: typing.TypeAliasType) -> bool:
    """Expand Kata and caller type aliases, keeping external library aliases such as ArrayLike/NDArray intact."""
    mod_name = getattr(alias, "__module__", "")
    if mod_name == "kata" or mod_name.startswith("kata."):
        return True
    top = mod_name.split(".", 1)[0]
    if top in sys.stdlib_module_names or top in sys.builtin_module_names:
        return False
    mod = sys.modules.get(mod_name)
    origin = getattr(mod, "__file__", None) if mod is not None else None
    return origin is None or ("site-packages" not in Path(origin).parts and "dist-packages" not in Path(origin).parts)


def _union_branches(
    hint: Any, seen: frozenset[typing.TypeAliasType], *, only_expandable: bool = True
) -> Iterable[tuple[Any, frozenset[typing.TypeAliasType]]]:
    if typing.get_origin(hint) is typing.Annotated:
        yield from _union_branches(_plain(hint), seen, only_expandable=only_expandable)
        return
    if (
        isinstance(origin := typing.get_origin(hint), typing.TypeAliasType)
        and (not only_expandable or _expandable_alias(origin))
        and origin not in seen
    ):
        expanded, next_seen = _expand_alias(hint, seen, only_expandable=only_expandable)
        yield from _union_branches(expanded, next_seen, only_expandable=only_expandable)
        return
    if isinstance(hint, typing.TypeAliasType) and (not only_expandable or _expandable_alias(hint)) and hint not in seen:
        yield from _union_branches(hint.__value__, seen | {hint}, only_expandable=only_expandable)
        return
    if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union:
        for arg in typing.get_args(hint):
            yield from _union_branches(arg, seen, only_expandable=only_expandable)
        return
    yield hint, seen


def _parameter_branches(hint: Any) -> tuple[str, ...]:
    found: list[str] = []
    for branch, seen in _union_branches(hint, frozenset()):
        if branch is types.NoneType or branch in VALUES or _sequence_value_types(branch):
            continue
        label = _format_hint(branch, seen)
        if label and label not in found:
            found.append(label)
    return tuple(found)


def _direct_value_types(hint: Any) -> tuple[type, ...]:
    return tuple(dict.fromkeys(kind for kind in _flatten_hint(hint) if kind in VALUES))


def _limits(hint: Any, seen: frozenset[typing.TypeAliasType] = frozenset()) -> Iterable[Range | Length]:
    hint, seen = _expand_alias(hint, seen)
    if isinstance(hint, typing.TypeAliasType):
        if _expandable_alias(hint) and hint not in seen:
            yield from _limits(hint.__value__, seen | {hint})
        return
    args = typing.get_args(hint)
    if typing.get_origin(hint) is typing.Annotated:
        base, *metadata = args
        for item in metadata:
            if item is Range:
                message = "Range needs an instance, such as Range(gt=0)"
                raise TypeError(message)
            if item is Length:
                message = "Length needs an instance, such as Length(3)"
                raise TypeError(message)
            if isinstance(item, Range | Length):
                yield item
        args = (base,)
    for arg in args:
        yield from _limits(arg, seen)


def _sequence_size(branch: Any) -> int | None:
    if typing.get_origin(branch) is not tuple:
        return None
    args = typing.get_args(branch)
    if not all(t == args[0] for t in args):
        message = f"Range needs a homogeneous fixed tuple, got {format_annotation(branch)}"
        raise TypeError(message)
    return len(args)


def _bounded(branches: list[Any], bounds: Range) -> Constraint:
    numbers: set[type] = set()
    items: list[Any] = []
    values: list[Any] = []
    literals: list[Any] = []
    size = None
    for branch in branches:
        origin = typing.get_origin(branch)
        args = typing.get_args(branch)
        if branch in (int, float):
            numbers.add(branch)
        elif origin in (Sequence, list, tuple) and args:
            if items and size != _sequence_size(branch):
                message = "Range cannot mix sequence lengths"
                raise TypeError(message)
            size = _sequence_size(branch)
            items.extend(_flatten_hint(args[0]))
        elif origin in (Mapping, dict) and args and not list(_limits(args[0])):
            values.extend(_flatten_hint(args[1]))
        elif origin is typing.Literal and all(isinstance(x, str) for x in args):
            literals.append(branch)
        else:
            message = f"Range or Length cannot check {format_annotation(branch)}"
            raise TypeError(message)
    if not (numbers or items or values):
        message = "Range needs a numeric type"
        raise TypeError(message)
    kind = float if float in numbers else int if int in numbers else object
    if numbers:
        bounds.validate(integer=kind is int)
    return Constraint(
        kind,
        bounds,
        options=Constraint.literal(*literals).options,
        size=size,
        items=_bounded(items, bounds) if items else None,
        values=_bounded(values, bounds) if values else None,
        preserve_number=int in numbers and float in numbers,
    )


def _constraint(hint: Any, param: inspect.Parameter | None = None) -> Constraint | None:
    branches = _flatten_hint(hint)
    required = [branch for branch in branches if branch is not types.NoneType]
    optional = types.NoneType in branches
    limits = tuple(_limits(hint))
    variadic = param is not None and param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL)
    if limits:
        ranges = {limit for limit in limits if isinstance(limit, Range)}
        if variadic:
            message = "Range or Length requires a named parameter"
            raise TypeError(message)
        if len(ranges) > 1:
            message = "declare just one Range for all numbers of a parameter"
            raise TypeError(message)
        return replace(_bounded(required, ranges.pop() if ranges else Range()), optional=optional)
    if variadic:
        return None
    optional = optional or (param is not None and param.default is None)
    if required and all(typing.get_origin(branch) is typing.Literal for branch in required):
        return Constraint.literal(*required, optional=optional)
    if required == [bool]:
        return Constraint(bool, optional=optional)
    return None


def _type_hint_globals(hint: Any, fallback: dict[str, Any] | None) -> dict[str, Any] | None:
    mod_name = getattr(hint, "__module__", "")
    if (mod := sys.modules.get(mod_name)) is not None:
        return vars(mod)
    if fallback is not None:
        builtins_ns = fallback.get("__builtins__")
        importer = builtins_ns.get("__import__") if isinstance(builtins_ns, Mapping) else None
        loaded = getattr(importer, "loaded", None)
        if isinstance(loaded, Mapping):
            for sibling in loaded.values():
                if isinstance(sibling, types.ModuleType) and sibling.__name__ == mod_name:
                    return vars(sibling)
    return fallback


def _typeddict_lineage(hint: type) -> list[type]:
    order: list[type] = []
    seen: set[type] = set()

    def visit(cur: type) -> None:
        if cur in seen or not typing.is_typeddict(cur):
            return
        seen.add(cur)
        for base in getattr(cur, "__orig_bases__", ()):
            origin = typing.get_origin(base) or base
            if isinstance(origin, type) and typing.is_typeddict(origin):
                visit(origin)
        for base in reversed(getattr(cur, "__mro__", ())):
            if base is not cur and typing.is_typeddict(base):
                visit(base)
        order.append(cur)

    visit(hint)
    return order


def _typeddict_hints(hint: type, fallback: dict[str, Any] | None) -> dict[str, Any]:
    lineage = _typeddict_lineage(hint)
    if len(lineage) <= 1:
        return typing.get_type_hints(
            hint, globalns=_type_hint_globals(hint, fallback), localns=fallback, include_extras=True
        )
    resolved: dict[str, Any] = {}
    raw_seen: dict[str, Any] = {}
    for cls in lineage:
        ann = getattr(cls, "__annotations__", None)
        if not isinstance(ann, Mapping):
            continue
        own = {
            name: raw
            for name, raw in ann.items()
            if name not in raw_seen or (raw_seen[name] is not raw and raw_seen[name] != raw)
        }
        if own:
            holder = types.SimpleNamespace(__annotations__=own)
            resolved.update(
                typing.get_type_hints(
                    holder, globalns=_type_hint_globals(cls, fallback), localns=fallback, include_extras=True
                )
            )
            raw_seen.update(own)
    return resolved


def _field_type(hint: Any) -> Any:
    if typing.get_origin(hint) in (typing.Required, typing.NotRequired):
        return typing.get_args(hint)[0]
    return hint


type _Records = dict[type, dict[str, Constraint]]


def _record_rule(hint: type, globalns: dict[str, Any], parents: _Records) -> Constraint | None:
    if hint in parents:
        # Refer to the same field table even when the recursive field comes first.
        return Constraint(fields=parents[hint]) if _has_limits(hint, globalns, set()) else None
    fields: dict[str, Constraint] = {}
    parents = parents | {hint: fields}
    for name, raw in _typeddict_hints(hint, globalns).items():
        field_type = _field_type(raw)
        try:
            rule = _constraint(field_type) if list(_limits(field_type)) else _field_rules(field_type, globalns, parents)
        except (TypeError, ValueError) as error:
            message = f"{hint.__name__}.{name}: {error}"
            raise type(error)(message) from error
        if rule:
            fields[name] = rule
    return Constraint(fields=fields) if fields else None


def _has_limits(hint: Any, globalns: dict[str, Any], seen: set[type]) -> bool:
    """A cycle of plain records, such as a Selector, needs no argument checker."""
    for branch in _flatten_hint(hint):
        children: Iterable[Any]
        if typing.is_typeddict(branch):
            if branch in seen:
                continue
            seen.add(branch)
            children = _typeddict_hints(branch, globalns).values()
        else:
            children = typing.get_args(branch)
        if any(any(_limits(child)) or _has_limits(child, globalns, seen) for child in children):
            return True
    return False


def _record_branch(
    branch: Any,
    globalns: dict[str, Any],
    parents: _Records,
    seen_aliases: frozenset[typing.TypeAliasType],
) -> Constraint | None:
    if typing.is_typeddict(branch):
        return _record_rule(branch, globalns, parents)
    origin = typing.get_origin(branch)
    for index, arg in enumerate(typing.get_args(branch)):
        nested = _field_rules(arg, globalns, parents, seen_aliases)
        if nested is None:
            continue
        if origin in (Sequence, list):
            return Constraint(items=nested)
        if origin in (Mapping, dict) and index == 1:
            return Constraint(values=nested)
        message = f"Range in a TypedDict inside {format_annotation(branch)} is unsupported"
        raise TypeError(message)
    return None


def _alternative_kind(branch: Any) -> type | None:
    kind = typing.get_origin(branch) or branch
    if isinstance(kind, typing.TypeAliasType):
        return None
    if typing.is_typeddict(kind):
        return Mapping
    if kind is Any:
        return object
    return kind if isinstance(kind, type) else None


def _field_rules(
    hint: Any,
    globalns: dict[str, Any],
    parents: _Records | None = None,
    seen_aliases: frozenset[typing.TypeAliasType] = frozenset(),
) -> Constraint | None:
    rule = None
    literals = []
    others = []
    optional = False
    for branch, branch_seen in _union_branches(hint, seen_aliases, only_expandable=False):
        if branch is types.NoneType:
            optional = True
        elif typing.get_origin(branch) is typing.Literal:
            literals.append(branch)
        elif not isinstance(branch, typing.TypeAliasType) and (
            checked := _record_branch(branch, globalns, parents or {}, branch_seen)
        ):
            if rule is not None:
                message = "Range in multiple TypedDict alternatives is ambiguous"
                raise TypeError(message)
            rule = checked
        elif kind := _alternative_kind(branch):
            others.append(kind)
    if rule is None:
        return None
    return replace(
        rule,
        options=Constraint.literal(*literals).options,
        optional=optional,
        alternatives=tuple(others),
    )


def _describe_rule(entry: dict[str, Any], rule: Constraint) -> None:
    if rule.options:
        entry["options"] = list(rule.options)
    if rule.bounds is not None:
        interval = str(rule.bounds)
        if interval or rule.kind is not int:
            entry["range"] = interval or "finite"


def _collect_typeddict_fields(
    hint: Any,
    schemas: dict[str, dict[str, Any]],
    seen: set[object],
    docs: dict[str, str],
    globalns: dict[str, Any] | None,
) -> None:
    required_keys: frozenset[str] = getattr(hint, "__required_keys__", frozenset())
    fields: dict[str, Any] = {}
    for field_name, raw in _typeddict_hints(hint, globalns).items():
        field_type = _field_type(raw)
        entry: dict[str, Any] = {
            "type": format_annotation(field_type),
            "required": typing.get_origin(raw) is typing.Required
            or (typing.get_origin(raw) is not typing.NotRequired and field_name in required_keys),
        }
        if rule := _constraint(field_type):
            _describe_rule(entry, rule)
        fields[field_name] = entry
        _collect_typeddict_schemas(field_type, schemas, seen, docs, globalns=globalns)
    schemas[hint.__name__] = fields
    if hint.__doc__:
        docs[hint.__name__] = inspect.cleandoc(hint.__doc__)


def _collect_typeddict_schemas(
    hint: Any,
    schemas: dict[str, dict[str, Any]],
    seen: set[object],
    docs: dict[str, str],
    *,
    globalns: dict[str, Any] | None = None,
) -> None:
    if hint is None:
        return
    origin = typing.get_origin(hint)
    if isinstance(origin, typing.TypeAliasType):
        if _expandable_alias(origin) and origin not in seen:
            alias_seen = frozenset(item for item in seen if isinstance(item, typing.TypeAliasType))
            expanded, next_seen = _expand_alias(hint, alias_seen)
            seen.update(next_seen)
            _collect_typeddict_schemas(expanded, schemas, seen, docs, globalns=globalns)
        for arg in typing.get_args(hint):
            _collect_typeddict_schemas(arg, schemas, seen, docs, globalns=globalns)
        return
    if isinstance(hint, typing.TypeAliasType):
        if _expandable_alias(hint) and hint not in seen:
            seen.add(hint)
            _collect_typeddict_schemas(hint.__value__, schemas, seen, docs, globalns=globalns)
        return
    if typing.is_typeddict(hint):
        if hint not in seen:
            seen.add(hint)
            _collect_typeddict_fields(hint, schemas, seen, docs, globalns)
        return
    for arg in typing.get_args(hint):
        _collect_typeddict_schemas(arg, schemas, seen, docs, globalns=globalns)


def _parameter_specs(
    signature: inspect.Signature,
    hints: Mapping[str, Any],
    constraints: Mapping[str, Constraint],
    *,
    exclude: Iterable[str] = (),
    globalns: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """What a spec says of each parameter, and the types that they take: `schemas` with the fields, `type_docs`."""
    excluded = set(exclude)
    params: dict[str, dict[str, Any]] = {}
    schemas: dict[str, dict[str, Any]] = {}
    docs: dict[str, str] = {}
    seen: set[object] = set()
    for name, parameter in signature.parameters.items():
        if name in excluded:
            continue
        hint = hints.get(name, parameter.annotation)
        entry: dict[str, Any] = {"type": format_annotation(hint)}
        if parameter.default is not parameter.empty:
            entry["default"] = parameter.default
        if rule := constraints.get(name):
            _describe_rule(entry, rule)
        _collect_typeddict_schemas(hint, schemas, seen, docs, globalns=globalns)
        params[name] = entry
    types = {"schemas": dict(sorted(schemas.items())), "type_docs": docs}
    return params, {key: found for key, found in types.items() if found}


def _collect_value_types(hint: Any, seen: frozenset[typing.TypeAliasType] = frozenset()) -> tuple[type, ...]:
    hint, seen = _expand_alias(hint, seen)
    hint = _plain(hint)
    if isinstance(hint, typing.TypeAliasType):
        if not _expandable_alias(hint) or hint in seen:
            return ()
        return _collect_value_types(hint.__value__, seen | {hint})
    if hint in VALUES:
        return (hint,)
    args = typing.get_args(hint)
    if args:
        return tuple(dict.fromkeys(kind for arg in args for kind in _collect_value_types(arg, seen)))
    return ()


def registered(id: str) -> Algorithm | Query:
    """A built-in query, or the latest version of a built-in step. Its `spec` has all that `kata.spec` shortens."""
    return QUERIES.get(id) or TABLE[max(key for key in TABLE if key[0] == id)]


def doc_summary(function: object) -> str:
    """First non-empty line of an object's docstring, or an empty string."""
    doc = inspect.getdoc(function) or ""
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _record_alias(
    alias: typing.TypeAliasType,
    aliases: dict[str, list[typing.TypeAliasType]],
    seen: set[object],
    globalns: dict[str, Any] | None,
) -> None:
    if not _expandable_alias(alias):
        return
    try:
        body = alias.__value__
    except NameError:
        return
    found = aliases.setdefault(alias.__name__, [])
    if alias not in found:
        found.append(alias)
    if alias not in seen:
        seen.add(alias)
        collect_type_aliases(body, aliases, seen, globalns=globalns)


def collect_type_aliases(
    hint: Any,
    aliases: dict[str, list[typing.TypeAliasType]],
    seen: set[object],
    *,
    globalns: dict[str, Any] | None = None,
) -> None:
    """Collect Kata and caller `TypeAliasType` definitions reachable from `hint`, including inside TypedDict fields."""
    if hint is None:
        return
    origin = typing.get_origin(hint)
    if isinstance(origin, typing.TypeAliasType):
        _record_alias(origin, aliases, seen, globalns)
        for arg in typing.get_args(hint):
            collect_type_aliases(arg, aliases, seen, globalns=globalns)
        return
    if isinstance(hint, typing.TypeAliasType):
        _record_alias(hint, aliases, seen, globalns)
        return
    if typing.is_typeddict(hint):
        if hint in seen:
            return
        seen.add(hint)
        for raw in _typeddict_hints(hint, globalns).values():
            collect_type_aliases(_field_type(raw), aliases, seen, globalns=globalns)
        return
    for arg in typing.get_args(hint):
        collect_type_aliases(arg, aliases, seen, globalns=globalns)


def _alias_doc(body: Any) -> str | None:
    if typing.get_origin(body) is typing.Annotated:
        docs = [item for item in typing.get_args(body)[1:] if isinstance(item, str)]
        if docs:
            return inspect.cleandoc(" ".join(docs))
    return None


def describe_typeddict(cls: type, *, globalns: dict[str, Any] | None = None) -> dict[str, Any]:
    """Describe a `TypedDict` with its `doc` and `fields` for `kata.spec(<TypeName>)`."""
    schemas: dict[str, dict[str, Any]] = {}
    docs: dict[str, str] = {}
    _collect_typeddict_fields(cls, schemas, {cls}, docs, globalns)
    out: dict[str, Any] = {}
    if doc := docs.get(cls.__name__):
        out["doc"] = doc
    out["fields"] = schemas[cls.__name__]
    return out


def describe_type_alias(alias: typing.TypeAliasType) -> dict[str, Any]:
    """Expand a `TypeAliasType` and include any doc, constraints, or `TypedDict` schemas it references."""
    body = alias.__value__
    schemas: dict[str, dict[str, Any]] = {}
    docs: dict[str, str] = {}
    _collect_typeddict_schemas(body, schemas, {alias}, docs, globalns=_type_hint_globals(alias, None))
    out: dict[str, Any] = {}
    if doc := _alias_doc(body):
        out["doc"] = doc
    out["type"] = format_annotation(alias)
    if alias.__type_params__:
        out["type_params"] = [param.__name__ for param in alias.__type_params__]
    elif rule := _constraint(body):
        _describe_rule(out, rule)
    if schemas:
        out["schemas"] = dict(sorted(schemas.items()))
    if docs:
        out["type_docs"] = docs
    return out


def _format_union(hint: Any, seen: frozenset[typing.TypeAliasType]) -> str:
    labels = list(dict.fromkeys(_format_hint(branch, bseen) for branch, bseen in _union_branches(hint, seen)))
    if "None" in labels:
        labels = [label for label in labels if label != "None"] + ["None"]
    return " | ".join(labels)


def _format_origin(hint: Any, origin: Any, seen: frozenset[typing.TypeAliasType]) -> str:
    if origin is typing.Annotated:
        base, *extra = typing.get_args(hint)
        target = _plain(hint) if any(isinstance(item, Length) for item in extra) else base
        result = _format_hint(target, seen)
    elif isinstance(origin, typing.TypeAliasType):
        if _expandable_alias(origin) and origin not in seen:
            expanded, next_seen = _expand_alias(hint, seen)
            result = _format_hint(expanded, next_seen)
        else:
            joined = ", ".join(_format_hint(arg, seen) for arg in typing.get_args(hint))
            result = f"{origin.__name__}[{joined}]"
    elif origin is typing.Union:
        result = _format_union(hint, seen)
    elif origin is typing.Literal:
        result = short_names(inspect.formatannotation(hint))
    elif args := typing.get_args(hint):
        name = origin.__qualname__ if isinstance(origin, type) else short_names(inspect.formatannotation(origin))
        result = f"{name}[{', '.join(_format_hint(arg, seen) for arg in args)}]"
    else:
        result = short_names(inspect.formatannotation(hint))
    return result


def _format_hint(hint: Any, seen: frozenset[typing.TypeAliasType] = frozenset()) -> str:
    if hint is inspect.Signature.empty:
        result = ""
    elif isinstance(hint, str):
        result = short_names(hint)
    elif hint is types.NoneType or hint is None:
        result = "None"
    elif hint is Ellipsis:
        result = "..."
    elif isinstance(hint, list):
        result = f"[{', '.join(_format_hint(item, seen) for item in hint)}]"
    elif isinstance(hint, typing.TypeAliasType):
        result = (
            _format_hint(hint.__value__, seen | {hint})
            if _expandable_alias(hint) and hint not in seen
            else hint.__name__
        )
    elif isinstance(hint, types.UnionType):
        result = _format_union(hint, seen)
    elif (origin := typing.get_origin(hint)) is not None:
        result = _format_origin(hint, origin, seen)
    else:
        result = hint.__qualname__ if isinstance(hint, type) else short_names(inspect.formatannotation(hint))
    return result


def format_annotation(annotation: Any) -> str:
    """Format a callable parameter or return annotation as a readable string, expanding Kata/caller type aliases."""
    return _format_hint(annotation)


def short_names(text: str) -> str:
    """A type or signature without the modules of its classes, as `Geometry` for `kata.core.value.Geometry`."""
    return re.sub(r"\b(?:[a-z_]\w*\.)+(?=[A-Z])", "", text)


_format_annotation = format_annotation


def _public_result(result: Any) -> Any:
    if isinstance(result, tuple) and _is_result_pair(result):
        return result[0], value.public_report(result[1])
    return result


def _is_result_pair(given: Any) -> bool:
    match given:
        case (first, Mapping()):
            return isinstance(first, (*VALUES, Mapping))
    return False


def _var_keyword(signature: inspect.Signature) -> str | None:
    return next(
        (key for key, parameter in signature.parameters.items() if parameter.kind is parameter.VAR_KEYWORD),
        None,
    )


def _accepts_keyword(signature: inspect.Signature, name: str) -> bool:
    if _var_keyword(signature) is not None:
        return True
    parameter = signature.parameters.get(name)
    if parameter is None:
        return False
    return parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_POSITIONAL)


def _valid_keywords(signature: inspect.Signature) -> list[str]:
    return sorted(
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind
        not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )
    )


def _check_keywords(signature: inspect.Signature, label: str, kwargs: Mapping[str, Any]) -> None:
    if not kwargs:
        return
    unknown = [name for name in kwargs if not _accepts_keyword(signature, name)]
    if unknown:
        valid = _valid_keywords(signature)
        suffix = f"; valid parameters: {', '.join(valid)}" if valid else ""
        message = f"{label}() got an unexpected keyword argument {unknown[0]!r}{suffix}"
        raise TypeError(message)


class InvalidSignatureError(ValueError):
    """A published function cannot be registered with this build."""


class _Registered:
    id: str
    function: Callable[..., Any]

    @cached_property
    def signature(self) -> inspect.Signature:
        """Cached signature of the underlying function."""
        return inspect.signature(self.function)

    @cached_property
    def _shown_signature(self) -> str:
        """The signature as one reads it. Ranges are listed with the parameters."""
        plain = typing.get_type_hints(self.function)
        params = [
            param.replace(annotation=plain.get(name, param.empty)) for name, param in self.signature.parameters.items()
        ]
        shown = self.signature.replace(
            parameters=params, return_annotation=plain.get("return", inspect.Signature.empty)
        )
        return short_names(f"{self.function.__name__}{shown}")

    @cached_property
    def _type_hints(self) -> dict[str, Any]:
        return typing.get_type_hints(self.function, include_extras=True)

    @cached_property
    def summary(self) -> str:
        """First non-empty docstring line of the registered function."""
        return doc_summary(self.function)

    @cached_property
    def input_types(self) -> frozenset[type]:
        """Value types accepted by any parameter of the registered function."""
        hints = self._type_hints
        return frozenset(kind for name in self.signature.parameters for kind in _collect_value_types(hints.get(name)))

    def __post_init__(self) -> None:
        for name, rule in self._constraints.items():
            param = self.signature.parameters[name]
            if param.default is not param.empty:
                rule.check(f"default for parameter {name!r} of {self.id!r}", param.default)

    @cached_property
    def _constraints(self) -> dict[str, Constraint]:
        rules = {}
        for name, param in self.signature.parameters.items():
            try:
                hint = self._type_hints.get(name)
                rule = _constraint(hint, param) or _field_rules(hint, self.function.__globals__)
            except (TypeError, ValueError) as error:
                message = f"parameter {name!r} of {self.id!r}: {error}"
                raise type(error)(message) from error
            if rule and param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                message = f"parameter {name!r} of {self.id!r}: Range on a TypedDict needs a named parameter"
                raise TypeError(message)
            if rule:
                rules[name] = rule
        return rules

    def check_argument(self, name: str, given: Any) -> Any:
        if rule := self._constraints.get(name):
            return rule.check(name, given, owner=self.id)
        return given

    def invoke(self, /, *args: Any, **kwargs: Any) -> Any:
        try:
            bound = self.signature.bind_partial(*args, **kwargs)
        except TypeError as error:
            message = f"{self.id}() {error}"
            raise TypeError(message) from error
        missing = [
            name
            for name, param in self.signature.parameters.items()
            if param.default is param.empty
            and param.kind not in (param.VAR_KEYWORD, param.VAR_POSITIONAL)
            and name not in bound.arguments
        ]
        if missing:
            message = f"{self.id}() missing required arguments: {', '.join(missing)}"
            raise TypeError(message)
        for name, given in bound.arguments.items():
            bound.arguments[name] = self.check_argument(name, given)
        return self.function(*bound.args, **bound.kwargs)


@dataclass(frozen=True)
class Query(_Registered):
    """A read-only query function: discoverable through `kata.spec()`, not runnable as a recipe step."""

    id: str
    function: Callable[..., Any]

    @property
    def spec(self) -> dict[str, Any]:
        signature = self.signature
        params, types = _parameter_specs(
            signature, self._type_hints, self._constraints, globalns=getattr(self.function, "__globals__", None)
        )
        out: dict[str, Any] = {
            "id": self.id,
            "kind": "query",
            "module": self.function.__module__,
            "summary": self.summary,
            "signature": self._shown_signature,
            "returns": _format_annotation(self._type_hints.get("return", signature.return_annotation)),
            "doc": inspect.getdoc(self.function),
            "parameters": params,
        }
        return out | types


@dataclass(frozen=True)
class Algorithm(_Registered):
    """A registered function. Parameters annotated with a value type are data inputs; the rest are JSON parameters.

    It returns a value, a mapping of output names to values, or either with a report in a
    pair. Reports hold plain data. Arrays in direct reports become lists in receipts.
    Inputs named in `live` are read live unless a step says otherwise.
    """

    id: str
    version: int
    function: Callable[..., Any]
    sha256: str
    live: frozenset[str] = frozenset()
    parallel: bool = False
    # What each key of a mapping parameter means, its unit and its default, read when `spec` is asked.
    fields: Mapping[str, Callable[[], Mapping[str, Any]]] = field(default_factory=dict)
    origin: Literal["builtin", "library"] = "builtin"
    slot_parameters: Mapping[str, str | None] = field(default_factory=dict)
    point_sources: PointSources | None = None

    def __post_init__(self) -> None:
        try:
            super().__post_init__()
        except (NameError, TypeError, ValueError) as error:
            if self.origin != "library":
                raise
            raise InvalidSignatureError(str(error)) from error
        # What `help` and `inspect` read. The signature leads the text because `help` prints none for an object.
        function = self.function
        doc = f"{function.__name__}{self.signature}\n\n{inspect.getdoc(function) or ''}"
        self.__dict__.update(__doc__=doc, __module__=function.__module__, __wrapped__=function)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        _check_keywords(self.signature, self.id, kwargs)
        arguments = dict(zip(self.signature.parameters, args, strict=False)) | kwargs
        for name, given in arguments.items():
            places = {repr(name): given} if self.takes(name) else {}
            if name in self.mapping_inputs and isinstance(given, Mapping):
                places |= {f"{name}[{key!r}]": item for key, item in given.items()}
            for place, item in places.items():
                if _is_result_pair(item):
                    message = (
                        f"{self.id}: {place} is a pair, the result of a step and its report; give its first item, as "
                        "in `result, report = step(...)`"
                    )
                    raise TypeError(message)
        return _public_result(self.slot_results(self.invoke(*args, **kwargs), arguments, {}))

    def slot_results(self, result: Any, arguments: Mapping[str, Any], edits: Mapping[str, str]) -> Any:
        """Match direct and grouped values to the input names used by the recipe."""
        inputs = dict(arguments)
        for name, given in arguments.items():
            if name in self.mapping_inputs and isinstance(given, Mapping):
                inputs.update({f"{name}[{key}]": item for key, item in given.items()})
            elif name in self.sequence_inputs and isinstance(given, list | tuple):
                inputs.update({f"{name}[{i}]": item for i, item in enumerate(given)})
        outputs = result[0] if isinstance(result, tuple) else result
        if isinstance(outputs, dict):
            outputs = {
                name: value.for_slot(item, inputs, inputs[edits[name]] if name in edits else None)
                for name, item in outputs.items()
            }
        else:
            previous = inputs[next(iter(edits.values()))] if edits else None
            outputs = value.for_slot(outputs, inputs, previous)
        return (outputs, result[1]) if isinstance(result, tuple) else outputs

    def __repr__(self) -> str:
        return f"<step algorithm {self.id!r} version {self.version}>"

    @cached_property
    def _var_keyword(self) -> str | None:
        return _var_keyword(self.signature)

    @cached_property
    def direct_inputs(self) -> dict[str, tuple[type, ...]]:
        """Each data input accepting a single Value directly, mapped to its allowed Value types."""
        hints = self._type_hints
        found = {}
        for name in self.signature.parameters:
            kinds = _direct_value_types(hints.get(name))
            if kinds:
                found[name] = kinds
        return found

    @cached_property
    def mapping_inputs(self) -> dict[str, tuple[type, ...]]:
        """String-keyed parameters whose individual entries can read values."""
        found = {}
        for name in self.signature.parameters:
            for branch in _flatten_hint(self._type_hints.get(name)):
                if (
                    typing.get_origin(branch) in (Mapping, dict)
                    and (args := typing.get_args(branch))
                    and _plain(args[0]) is str
                    and (kinds := _direct_value_types(args[1]))
                ):
                    found[name] = kinds
        return found

    @cached_property
    def sequence_inputs(self) -> dict[str, tuple[type, ...]]:
        """Each data input accepting a Sequence of Values, mapped to its allowed element Value types."""
        hints = self._type_hints
        found = {}
        for name in self.signature.parameters:
            kinds = _sequence_value_types(hints.get(name))
            if kinds:
                found[name] = kinds
        return found

    @cached_property
    def inputs(self) -> dict[str, tuple[type, ...]]:
        """Each data input and the value types it takes. A `**name` input takes any number of values, each by a name."""
        found: dict[str, tuple[type, ...]] = {}
        for name in self.signature.parameters:
            kinds = tuple(dict.fromkeys((*self.direct_inputs.get(name, ()), *self.sequence_inputs.get(name, ()))))
            if kinds:
                found[name] = kinds
        return found

    def _parameter_name(self, name: str) -> str:
        if name in self.signature.parameters:
            return name
        return self._var_keyword if self._var_keyword is not None else name

    def takes(self, name: str) -> tuple[tuple[type, ...], bool] | None:
        """For an argument that is a data input: the value types it takes and whether it reads live by default."""
        key = self._parameter_name(name)
        kinds = self.inputs.get(key)
        return (kinds, key in self.live) if kinds else None

    def takes_direct(self, name: str) -> tuple[type, ...] | None:
        """Value types accepted directly (non-sequence) for `name`, or None."""
        key = self._parameter_name(name)
        return self.direct_inputs.get(key)

    def takes_sequence(self, name: str) -> tuple[type, ...] | None:
        """Element Value types accepted as a sequence for `name`, or None."""
        key = self._parameter_name(name)
        return self.sequence_inputs.get(key)

    def accepts_keyword(self, name: str) -> bool:
        """Whether `name` is an accepted keyword argument of this algorithm."""
        return _accepts_keyword(self.signature, name)

    def valid_keywords(self) -> list[str]:
        """Sorted list of explicit keyword parameter names accepted by this algorithm."""
        return _valid_keywords(self.signature)

    def allows_none(self, name: str) -> bool:
        """Whether a parameter accepts None (by annotation or default)."""
        key = self._parameter_name(name)
        parameter = self.signature.parameters.get(key)
        if parameter is None:
            return False
        if parameter.default is None:
            return True
        return types.NoneType in _flatten_hint(self._type_hints.get(key))

    def accepts_parameter(self, name: str) -> bool:
        """Whether a hybrid `Value | plain` input parameter also accepts a non-Value parameter branch."""
        key = self._parameter_name(name)
        hint = self._type_hints.get(key)
        if hint is None:
            return False
        for branch in _flatten_hint(hint):
            if branch is types.NoneType or branch in VALUES:
                continue
            if _sequence_value_types(branch):
                continue
            return True
        return False

    @property
    def spec(self) -> dict[str, Any]:
        """Everything an agent needs to call it, read from the function itself."""
        signature = self.signature
        inputs = self.inputs
        params, types = _parameter_specs(
            signature,
            self._type_hints,
            self._constraints,
            exclude=inputs,
            globalns=getattr(self.function, "__globals__", None),
        )
        for name, read in self.fields.items():
            params[name]["fields"] = dict(read())
        out: dict[str, Any] = {
            "id": self.id,
            "kind": "step",
            "version": self.version,
            "module": self.function.__module__,
            "summary": self.summary,
            "signature": self._shown_signature,
            "returns": _format_annotation(self._type_hints.get("return", signature.return_annotation)),
            "doc": inspect.getdoc(self.function),
            "inputs": {
                name: {"type": [kind.__name__ for kind in kinds], "read": "live" if name in self.live else "at"}
                | ({"sequence": True} if name in self.sequence_inputs else {})
                | (
                    {"parameter_types": list(param_types)}
                    if (param_types := _parameter_branches(self._type_hints.get(name)))
                    else {}
                )
                | (
                    {}
                    if signature.parameters[name].default is inspect.Parameter.empty
                    else {"optional": True, "default": signature.parameters[name].default}
                )
                for name, kinds in inputs.items()
            },
            "parameters": params,
        }
        for name, kinds in self.mapping_inputs.items():
            entry = params[name] if name in params else out["inputs"][name]
            entry["value_types"] = [kind.__name__ for kind in kinds]
        return out | types


def points_from(name: str) -> PointSources:
    """Preserve stable IDs from one input. Guides, targets and other auxiliary inputs have independent ID spaces."""

    def sources(
        _arguments: Mapping[str, Any], _report: Mapping[str, Any], rows: Mapping[int, int]
    ) -> dict[str, set[int]]:
        return {name: set(rows.values())}

    return sources


def points_by_output(group: str | None = None) -> PointSources:
    """Pair each named output with its own input, supplied by keyword or in a keyed group."""

    def sources(arguments: Mapping[str, Any], _report: Mapping[str, Any], rows: PointRows) -> dict[str, set[int]]:
        name = rows.output
        if group is not None and name in (arguments.get(group) or {}):
            name = f"{group}[{name}]"
        return {name: set(rows.values())}

    return sources


def register[F: Callable[..., Any]](  # noqa: PLR0913
    *,
    id: str,
    version: int = 1,
    live: tuple[str, ...] = (),
    parallel: bool = False,
    fields: Mapping[str, Callable[[], Mapping[str, Any]]] | None = None,
    slot_parameters: Mapping[str, str | None] | None = None,
    point_sources: PointSources | None = None,
) -> Callable[[F], Algorithm]:
    """Add a tool to Kata itself: register a function as a built-in step algorithm under an id and version.

    `fields` gives, for a parameter that is a mapping, what reads the default, unit and meaning of its keys.
    `slot_parameters` names parameters that refer to slots. Use None for a path or list of paths, or a key
    whose string values name slots inside nested data.
    For derived IDs, `point_sources(arguments, report, output_rows)` returns the contributing stable point
    IDs by input name. `output_rows` maps selected row indices to stable IDs and `output_rows.output` names the
    output. Use `points_by_output()` when each output preserves IDs from the input of the same name. Source
    lookup runs only during tracing. By default, the same IDs are followed through Geometry inputs.
    """

    def registered(function: F) -> Algorithm:
        code = hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
        made = TABLE[id, version] = Algorithm(
            id,
            version,
            function,
            code,
            frozenset(live),
            parallel=parallel,
            fields=fields or {},
            slot_parameters=types.MappingProxyType(dict(slot_parameters or {})),
            point_sources=point_sources,
        )
        return made

    return registered


def query[F: Callable[..., Any]](*, id: str) -> Callable[[F], F]:
    """Add a read-only function, such as your own measurement, to the catalog, so that `kata.spec()` finds it."""

    def registered(function: F) -> F:
        meta = QUERIES[id] = Query(id, function)

        @functools.wraps(function)
        def checked(*args: Any, **kwargs: Any) -> Any:
            _check_keywords(meta.signature, id, kwargs)
            return _public_result(meta.invoke(*args, **kwargs))

        return typing.cast("F", checked)

    return registered


def publish(  # noqa: PLR0913
    library: Library,
    function: Callable[..., Any],
    *,
    id: str,
    live: tuple[str, ...] = (),
    slot_parameters: Mapping[str, str | None] | None = None,
    point_sources: PointSources | None = None,
    modules: Sequence[str | Path] = (),
    **about: Any,
) -> Algorithm:
    """Add your own custom algorithm as a step, and share it: store the function and its modules in a Library.

    Give the function a file of its own. List its sibling files in `modules`, e.g. `modules=["helper.py"]`.
    Paths are relative to the function's directory or absolute within it. Include transitive helpers too.
    Both `import helper` and `from .helper import name` read the published version at replay time.
    Helpers can import each other. Keep shared definitions in a helper since the entry script has no import name.
    Choose helper names distinct from `kata` and the Python standard library.
    `slot_parameters` and `point_sources` work as in `register`. Define the source lookup in the same file.
    `about` is the asset's source, author and license.
    """
    try:
        source_file = inspect.getsourcefile(function)
    except TypeError:
        source_file = None
    path = Path(source_file) if source_file else None
    if path is None or not path.is_file():
        name = getattr(function, "__qualname__", getattr(function, "__name__", repr(function)))
        message = f"cannot publish {name!r}: published algorithms must be defined in a real Python source file"
        raise ValueError(message)
    bundle = code.bundle(path, modules, id)
    extra: dict[str, Any] = {"entry": function.__name__, "live": sorted(live)}
    if point_sources is not None:
        name = getattr(point_sources, "__name__", "")
        if not callable(point_sources) or function.__globals__.get(name) is not point_sources:
            message = "point_sources must be a named function in the published algorithm's file"
            raise ValueError(message)
        extra["point_sources"] = name
    if slot_parameters:
        extra["slot_parameters"] = dict(slot_parameters)
    return from_asset(library.add(id, bundle, kind="algorithm", extra=extra, **about))


def from_asset(asset: Asset) -> Algorithm:
    """Load an algorithm from a Library code asset, caching compiled modules by content SHA-256."""
    bundle = asset.checked_code()
    key = (asset.sha256, asset.id, asset.version)
    if key in _LOADED:
        return _LOADED[key]
    entry = asset.extra["entry"]
    live = frozenset(asset.extra.get("live", ()))
    slots = dict(asset.extra.get("slot_parameters", {}))
    sources = asset.extra.get("point_sources", "")
    module = code.load(bundle)
    lookup = module.__dict__.get(sources)
    if sources and not callable(lookup):
        message = f"algorithm {asset.id!r} version {asset.version} has no callable point_sources {sources!r}"
        raise ValueError(message)
    made = _LOADED[key] = Algorithm(
        asset.id,
        asset.version,
        module.__dict__[entry],
        asset.sha256,
        live=live,
        origin="library",
        slot_parameters=types.MappingProxyType(slots),
        point_sources=lookup,
    )
    return made


def find(
    id: str,
    version: int,
    library: Library | None,
    sha256: str = "",
    *,
    origin: Literal["builtin", "library"] = "builtin",
) -> Algorithm | None:
    """Resolve built-ins at their current code and Library steps at their recorded content."""
    if origin == "builtin":
        return TABLE.get((id, version))
    if library is None or version not in library.versions(id):
        return None
    if sha256 and library.lacking({"asset": id, "version": version, "sha256": sha256}):
        return None
    found = library.get(id, version)
    return from_asset(found) if found.kind == "algorithm" and found.form == "code" else None
