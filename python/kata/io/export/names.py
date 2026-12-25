"""The bones and expressions of a VRM, read off the names of joints and morphs.

A standard name stands for itself. An `expression` value adds expressions put together from several morphs, and the
protocol's compounds (`happy`) follow once every expression they are made of is there.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from kata.core.value import Data
from kata.io.export.common import _manifest_entry, _thaw
from kata.kernels import native

if TYPE_CHECKING:
    from kata.core.value import Skeleton

type Binds = list[dict[str, Any]]
_NAMED = 8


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


def _composed(held: Any, parts: Mapping[str, Mapping[str, Any]], told: list[str]) -> dict[str, Binds]:
    internal = native.protocol()["internal_morphs"]
    found: dict[str, Binds] = {}
    for name, pose in _thaw(held.value).items() if isinstance(held, Data) and isinstance(held.value, Mapping) else ():
        if name in internal["names"]:
            continue
        weights = {row["morph"]: float(row["weight"]) for row in pose["morphs"]}
        binds = [row for morph, weight in weights.items() for row in _bind(parts, morph, weight)]
        if lost := [morph for morph in weights if not any(row["morph"] == morph for row in binds)]:
            told.append(f"{name} lacks {', '.join(lost)}, which no exported part has")
        if pose.get("joints"):
            told.append(f"the joint turns of {name} are left out")
        if binds:
            found[name] = binds
    return found


def _compounds(
    expressions: Mapping[str, Binds], parts: Mapping[str, Mapping[str, Any]], told: list[str]
) -> dict[str, Binds]:
    found: dict[str, Binds] = {}
    for name, recipe in native.protocol()["expressions"]["compounds"].items():
        if binds := _bind(parts, name, 1.0):
            found[name] = binds
        elif recipe and not (lacking := [control for control in recipe if control not in expressions]):
            sums: dict[tuple[str, str], float] = {}
            for control, share in recipe.items():
                for row in expressions[control]:
                    key = (row["part"], row["morph"])
                    sums[key] = min(1.0, sums.get(key, 0.0) + share * row["weight"])
            found[name] = [{"part": part, "morph": morph, "weight": weight} for (part, morph), weight in sums.items()]
        elif recipe and len(lacking) < len(recipe):
            told.append(f"{name} is left out, as it also needs {', '.join(lacking)}")
    return found


def _tell_idle(expressions: Mapping[str, Binds], parts: Mapping[str, Mapping[str, Any]], manifest: list[Any]) -> None:
    """Name the morphs the file holds and nothing drives."""
    protocol = native.protocol()
    known = {row["morph"] for rows in expressions.values() for row in rows} | set(protocol["internal_morphs"]["names"])
    spoken = tuple(f"{prefix}." for prefix in protocol["internal_morphs"]["prefixes"])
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


def standard_mapping(
    mapping: Mapping[str, Any] | None,
    held: Any,
    skeleton: Skeleton | None,
    parts: Mapping[str, Mapping[str, Any]],
    manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    """The mapping with each section it leaves out filled by standard names; `held` is the `expression` value."""
    protocol = native.protocol()
    given = dict(mapping or {})
    if "bones" not in given:
        joints = set() if skeleton is None else set(skeleton.names)
        given["bones"] = {row["name"]: row["name"] for row in protocol["skeleton"]["joints"] if row["name"] in joints}
        note = f"{len(given['bones'])} joints with standard names are the bones of those names"
        _manifest_entry(manifest, "defaulted", "mapping.bones", note)
    if "expressions" not in given:
        told: list[str] = []
        controls = [name for names in protocol["expressions"]["controls"].values() for name in names]
        found = _named(controls, parts, told) | _composed(held, parts, told)
        given["expressions"] = _compounds(found, parts, told) | found
        named = ", ".join(given["expressions"]) or "none"
        _manifest_entry(manifest, "defaulted", "mapping.expressions", f"from names: {named}")
        for line in told:
            _manifest_entry(manifest, "defaulted", "mapping.expressions", line)
        _tell_idle(given["expressions"], parts, manifest)
    return given
