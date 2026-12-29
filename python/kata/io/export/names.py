"""The bones and expressions of a VRM, read off the names of joints and morphs.

A standard name stands for itself. An `expression` value adds expressions put together from several morphs, and the
protocol's compounds (`happy`) follow once every expression they are made of is there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata.core.value import Data
from kata.io.export.common import _manifest_entry, _thaw
from kata.io.export.geometry import _CollectedParts, _remap_bind, _remap_mapping, _remap_material_binds
from kata.kernels import native

if TYPE_CHECKING:
    from collections.abc import Mapping

    from kata.core.value import Skeleton

type Binds = list[dict[str, Any]]
_NAMED = 8
_BLINK_NAMES = frozenset({"eye.blink", "eye.blink.L", "eye.blink.R"})
_EYE_CLOSING_NAMES = frozenset(
    {"happy", "relaxed", "eye.smile", "eye.smile.L", "eye.smile.R", "eye.wink.L", "eye.wink.R"}
)
_EXPRESSION_OPTION_KEYS = frozenset(
    {
        "morphs",
        "morphTargetBinds",
        "material_colors",
        "materialColorBinds",
        "texture_transforms",
        "textureTransformBinds",
        "is_binary",
        "isBinary",
        "override_blink",
        "overrideBlink",
        "override_look_at",
        "overrideLookAt",
        "override_mouth",
        "overrideMouth",
    }
)


def _bind(parts: Mapping[str, Mapping[str, Any]], morph: str, weight: float) -> Binds:
    """One morph wherever it is: a part that has it moves with the others, as in `skin.pose_skin`."""
    return [{"part": path, "morph": morph, "weight": weight} for path, part in parts.items() if morph in part["morphs"]]


def _named(controls: list[str], parts: Mapping[str, Mapping[str, Any]], told: list[str]) -> dict[str, Binds]:
    sides = list(native.protocol()["skeleton"]["sides"])
    morphs = {morph for part in parts.values() for morph in part["morphs"]}
    found: dict[str, Binds] = {}
    for name in controls:
        halves = [f"{name}.{side}" for side in sides]
        there = [morph for morph in halves if morph in morphs]
        if name in morphs or len(there) == len(halves):
            found[name] = _bind(parts, name, 1.0)
            has = {row["part"] for row in found[name]}
            rest = {path: part for path, part in parts.items() if path not in has}
            found[name] += [row for morph in there for row in _bind(rest, morph, 1.0)]
        elif there:
            told.append(f"{name} is left out, as only {there[0]} was made")
    return found


def _pose_binds(rows: list[dict[str, Any]], collected: _CollectedParts) -> Binds:
    """A part a row names moves by that row; every other part that has the morph moves by the first row of it."""
    binds: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        named = {bind["part"] for bind in _remap_bind({"part": row.get("slot")}, collected)}
        for bind in _bind(collected.parts, row["morph"], float(row["weight"])):
            key = (bind["part"], bind["morph"])
            if bind["part"] in named or key not in binds:
                binds[key] = bind
    return list(binds.values())


def _table(held: Any) -> dict[str, Any]:
    if held is None:
        return {}
    table = _thaw(held.value) if isinstance(held, Data) else None
    if not isinstance(table, dict) or not all(isinstance(pose, dict) and "morphs" in pose for pose in table.values()):
        message = (
            'the slot expression needs {name: {"morphs": [{"morph", "weight"}, ...], "joints": {...}}}; from '
            "face.eye_rig take its table of expressions alone, not the whole report"
        )
        raise ValueError(message)
    return table


def _internal_morph_filters(protocol: Mapping[str, Any]) -> tuple[frozenset[str], tuple[str, ...]]:
    internal = protocol["internal_morphs"]
    return frozenset(internal["names"]), tuple(f"{prefix}." for prefix in internal["prefixes"])


def _composed(
    table: dict[str, Any], collected: _CollectedParts, turns: dict[str, Any], told: list[str]
) -> dict[str, Any]:
    found: dict[str, Any] = {}
    internal_names, internal_prefixes = _internal_morph_filters(native.protocol())
    for name in [name for name in table if name not in internal_names and not name.startswith(internal_prefixes)]:
        binds = _pose_binds(table[name]["morphs"], collected)
        if lost := {row["morph"] for row in table[name]["morphs"]} - {bind["morph"] for bind in binds}:
            told.append(f"{name} lacks {', '.join(sorted(lost))}, which no exported part has")
        if table[name].get("joints") and name not in turns:
            told.append(f"the joint turns of {name} are left out")
        options = {
            k: v for k, v in table[name].items() if k in _EXPRESSION_OPTION_KEYS - {"morphs", "morphTargetBinds"}
        }
        for key in ("material_colors", "materialColorBinds", "texture_transforms", "textureTransformBinds"):
            if key in options:
                options[key] = _remap_material_binds(options[key])
        if options:
            found[name] = {"morphs": binds, **options}
        elif binds or name == "neutral":
            found[name] = binds
    return found


def _compounds(
    expressions: Mapping[str, Any], parts: Mapping[str, Mapping[str, Any]], told: list[str]
) -> dict[str, Binds]:
    found: dict[str, Binds] = {}
    for name, recipe in native.protocol()["expressions"]["compounds"].items():
        if name in expressions:
            continue
        if binds := _bind(parts, name, 1.0):
            found[name] = binds
        elif recipe and not (lacking := [control for control in recipe if control not in expressions]):
            sums: dict[tuple[str, str], float] = {}
            for control, share in recipe.items():
                for row in _morph_rows(expressions[control]):
                    key = (row["part"], row["morph"])
                    sums[key] = min(1.0, sums.get(key, 0.0) + share * row["weight"])
            found[name] = [{"part": part, "morph": morph, "weight": weight} for (part, morph), weight in sums.items()]
        elif recipe and len(lacking) < len(recipe):
            told.append(f"{name} is left out, as it also needs {', '.join(lacking)}")
    return found


def _morph_rows(entry: Any) -> list[dict[str, Any]]:
    if isinstance(entry, list):
        return entry
    if isinstance(entry, dict):
        rows = entry.get("morphs") or entry.get("morphTargetBinds") or []
        return rows if isinstance(rows, list) else []
    return []


def _tell_idle(expressions: Mapping[str, Any], parts: Mapping[str, Mapping[str, Any]], manifest: list[Any]) -> None:
    """Name the morphs the file holds and nothing drives."""
    protocol = native.protocol()
    internal_names, spoken = _internal_morph_filters(protocol)
    known = {row["morph"] for entry in expressions.values() for row in _morph_rows(entry)} | internal_names
    sides = tuple(f".{side}" for side in protocol["skeleton"]["sides"])
    idle = sorted(
        {
            morph
            for part in parts.values()
            for morph in part["morphs"]
            if morph not in known
            and not morph.startswith(spoken)
            and not (morph.endswith(sides) and morph.rsplit(".", 1)[0] in known)
        }
    )
    if idle:
        more = f" and {len(idle) - _NAMED} more" if len(idle) > _NAMED else ""
        note = f"no expression drives {', '.join(idle[:_NAMED])}{more}; use the names kata.spec('standard') lists"
        _manifest_entry(manifest, "suspect", "morphs", f"{note}, or bind them in mapping['expressions']")


def _explicit(expressions: Any, gaze: set[str], turns: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(expressions, dict):
        message = "mapping.expressions must be a mapping of names to binds"
        raise TypeError(message)
    explicit = dict(expressions)
    for name, pose in explicit.items():
        if not isinstance(pose, dict):
            continue
        if name in gaze and "joints" in pose:
            rest = {k: v for k, v in pose.items() if k != "joints"}
            if "morphs" not in rest or not set(rest) <= _EXPRESSION_OPTION_KEYS:
                message = f"mapping.expressions[{name!r}] needs 'morphs' and 'joints'"
                raise ValueError(message)
            if not isinstance(rest["morphs"], list) or not isinstance(pose["joints"], dict):
                message = f"mapping.expressions[{name!r}] needs a list of morphs and a mapping of joints"
                raise TypeError(message)
            turns[name] = pose["joints"]
            explicit[name] = rest["morphs"] if set(rest) == {"morphs"} else rest
        elif name in gaze and not (set(pose) & (_EXPRESSION_OPTION_KEYS - {"morphs"})):
            message = f"mapping.expressions[{name!r}] needs 'morphs' and 'joints'"
            raise ValueError(message)
    return explicit


def _default_eye_closing_overrides(expressions: dict[str, Any], manifest: list[dict[str, Any]]) -> dict[str, Any]:
    if not (_BLINK_NAMES & expressions.keys()):
        return expressions
    updated = dict(expressions)
    for name, entry in expressions.items():
        if name not in _EYE_CLOSING_NAMES:
            continue
        if isinstance(entry, list):
            updated[name] = {"morphs": entry, "override_blink": "block"}
        elif isinstance(entry, dict):
            if "override_blink" in entry or "overrideBlink" in entry:
                continue
            updated[name] = {**entry, "override_blink": "block"}
        else:
            continue
        _manifest_entry(
            manifest,
            "defaulted",
            f"expression {name}",
            "override_blink='block' to prevent blink colliding with eye-closing expression",
        )
    return updated


def standard_mapping(
    mapping: Mapping[str, Any] | None,
    held: Any,
    skeleton: Skeleton | None,
    collected: _CollectedParts,
    manifest: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve missing sections by standard names and keep the gaze turns alongside the morph binds."""
    protocol, parts = native.protocol(), collected.parts
    given = dict(mapping or {})
    if "bones" not in given:
        joints = set() if skeleton is None else set(skeleton.names)
        given["bones"] = {row["name"]: row["name"] for row in protocol["skeleton"]["joints"] if row["name"] in joints}
        note = f"{len(given['bones'])} joints with standard names are the bones of those names"
        _manifest_entry(manifest, "defaulted", "mapping.bones", note)
    table = _table(held)
    controls = [name for names in protocol["expressions"]["controls"].values() for name in names]
    gaze = {name for name in controls if name.startswith("eye.look_")}
    turns = {name: pose["joints"] for name, pose in table.items() if name in gaze and pose.get("joints")}
    if "expressions" in given:
        explicit = _explicit(given["expressions"], gaze, turns)
        turns = {name: joints for name, joints in turns.items() if name in explicit and joints}
        given["expressions"] = explicit
        given = _remap_mapping(given, collected, manifest) or {}
    else:
        told: list[str] = []
        found = _named(controls, parts, told) | _composed(table, collected, turns, told)
        given["expressions"] = _default_eye_closing_overrides(
            _compounds(found, parts, told) | found,
            manifest,
        )
        named = ", ".join(given["expressions"]) or "none"
        _manifest_entry(manifest, "defaulted", "mapping.expressions", f"from names: {named}")
        for line in told:
            _manifest_entry(manifest, "defaulted", "mapping.expressions", line)
        _tell_idle(given["expressions"], parts, manifest)
    if "expressions" in given and isinstance(given["expressions"], dict) and "expressions" in (mapping or {}):
        given["expressions"] = _default_eye_closing_overrides(given["expressions"], manifest)
    return given, turns
