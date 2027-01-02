"""Protocol-derived co-active morph combinations and quadratic arcs for facial drivers."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from kata.core import packing
from kata.kernels import native

if TYPE_CHECKING:
    from kata.core.value import Geometry

_SIDES = ("L", "R")
_DERIVED_COMPOUNDS: dict[str, tuple[tuple[str, float], ...]] = {
    "mouth.open_smile": (("mouth.open", 0.5), ("mouth.smile", 0.5)),
    "eye.half": (("eye.blink", 0.5), ("eye.blink_arc", 1.0)),
}
# Sample partial-blink + vertical-gaze mixes matching `eye_gaze`, resolving half-closure first so peak lift goes to arc.
_GAZE_BLINK_WEIGHTS = (0.5, 0.25, 0.75)
_VERTICAL_GAZE = ("eye.look_up", "eye.look_down")
_MIN_MIX_TERMS = 2
_MIN_TRIPLE_TERMS = 3


def _paired_blink_arc(weight: float, mode: str, states: set[str]) -> tuple[tuple[str, float], ...]:
    if weight == 0.0:
        return ()
    if mode == "bilateral":
        if "eye.blink" in states:
            return (("eye.blink_arc", weight),) if "eye.blink_arc" in states else ()
        return tuple(
            (f"eye.blink_arc.{s}", weight)
            for s in _SIDES
            if f"eye.blink.{s}" in states and f"eye.blink_arc.{s}" in states
        )
    if f"eye.blink.{mode}" in states:
        return ((f"eye.blink_arc.{mode}", weight),) if f"eye.blink_arc.{mode}" in states else ()
    if "eye.blink" in states and "eye.blink_arc" in states:
        return (("eye.blink_arc", weight),)
    return ()


def _expand_term(expr: str, weight: float, mode: str, states: set[str]) -> tuple[tuple[str, float], ...]:
    if weight == 0.0:
        return ()
    direct: tuple[tuple[str, float], ...] = ()
    if mode == "bilateral":
        if expr in states:
            direct = ((expr, weight),)
        else:
            direct = tuple((f"{expr}.{s}", weight) for s in _SIDES if f"{expr}.{s}" in states)
    elif f"{expr}.{mode}" in states:
        direct = ((f"{expr}.{mode}", weight),)
    elif expr in states:
        direct = ((expr, weight),)
    if direct:
        return direct
    if expr == "eye.half":
        blink = _expand_term("eye.blink", weight * 0.5, mode, states)
        return (*blink, *_paired_blink_arc(weight, mode, states)) if blink else ()
    if expr in _DERIVED_COMPOUNDS:
        return tuple(
            term
            for sub, factor in _DERIVED_COMPOUNDS[expr]
            for term in _expand_term(sub, weight * factor, mode, states)
        )
    return ()


def _merge_terms(groups: Sequence[tuple[tuple[str, float], ...]]) -> tuple[tuple[str, float], ...]:
    merged: dict[str, float] = {}
    for group in groups:
        for name, weight in group:
            if weight > 0.0:
                merged[name] = merged.get(name, 0.0) + weight
    return tuple(sorted(merged.items()))


def _compound_mixes(
    compounds: Mapping[str, Mapping[str, float]],
    states: set[str],
    arc_sets: set[frozenset[str]],
) -> list[tuple[tuple[str, float], ...]]:
    mixes: list[tuple[tuple[str, float], ...]] = []
    for name in sorted(compounds):
        recipe = compounds[name]
        if not recipe:
            continue
        for mode in ("bilateral", *_SIDES):
            groups = [
                terms
                for expr, weight in sorted(recipe.items())
                if (terms := _expand_term(expr, float(weight), mode, states))
            ]
            if len(groups) < _MIN_MIX_TERMS:
                continue
            candidates = [_merge_terms(groups)]
            if len(groups) >= _MIN_TRIPLE_TERMS:
                candidates.extend(_merge_terms(pair) for pair in itertools.combinations(groups, 2))
            mixes.extend(
                cand
                for cand in candidates
                if len(cand) >= _MIN_MIX_TERMS and frozenset(m for m, _ in cand) not in arc_sets
            )
    return mixes


def _blink_blend_mixes(brows: Sequence[str], states: set[str]) -> list[tuple[tuple[str, float], ...]]:
    mixes: list[tuple[tuple[str, float], ...]] = []
    for brow in sorted(brows):
        for mode in ("bilateral", *_SIDES):
            blink = _expand_term("eye.blink", 1.0, mode, states)
            brow_terms = _expand_term(brow, 1.0, mode, states)
            if not blink or not brow_terms:
                continue
            mixes.append(_merge_terms((blink, brow_terms)))
            if arc := _paired_blink_arc(1.0, mode, states):
                half_blink = _expand_term("eye.blink", 0.5, mode, states)
                mixes.append(_merge_terms((half_blink, arc, brow_terms)))
    return mixes


def _gaze_blink_mixes(states: set[str]) -> list[tuple[tuple[str, float], ...]]:
    mixes: list[tuple[tuple[str, float], ...]] = []
    for mode in ("bilateral", *_SIDES):
        if not _expand_term("eye.blink", 1.0, mode, states):
            continue
        for gaze in _VERTICAL_GAZE:
            if not _expand_term(gaze, 1.0, mode, states):
                continue
            for w in _GAZE_BLINK_WEIGHTS:
                groups = [
                    _expand_term("eye.blink", w, mode, states),
                    _expand_term(gaze, 1.0 - w * w * (3.0 - 2.0 * w), mode, states),
                ]
                if arc_terms := _paired_blink_arc(4.0 * w * (1.0 - w), mode, states):
                    groups.append(arc_terms)
                mixes.append(_merge_terms(groups))
    return mixes


def _dedupe_entries(entries: Sequence[Any]) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for item in entries:
        if isinstance(item, Mapping):
            key: Any = ("map", tuple(sorted((str(k), float(v)) for k, v in item.items())))
            plain: Any = {str(k): float(v) for k, v in sorted(item.items())}
        else:
            vals = [str(v) for v in item]
            key = ("seq", tuple(vals))
            plain = vals
        if key not in seen:
            seen.add(key)
            out.append(plain)
    return out


def protocol_co_active(geometry: Geometry) -> dict[str, Any]:
    """Compute protocol-derived `whole['co_active']` and `whole['arcs']` for morphs on `geometry`.

    Merges with any existing `whole['co_active']` and `whole['arcs']` on `geometry`. Returns only non-empty keys.
    """
    states = {key.removeprefix(packing.MORPH) for key in geometry.point if key.startswith(packing.MORPH)}
    exprs = native.protocol()["expressions"]
    ordered = sorted(states)
    pairs: list[list[str]] = []
    for rule in exprs["overlays"]:
        prefixes, exclude = tuple(rule["prefixes"]), tuple(rule["exclude"])
        overlays = [state for state in ordered if state.startswith(prefixes)]
        pairs.extend([state, overlay] for state in ordered if not state.startswith(exclude) for overlay in overlays)
    arcs: list[list[str]] = [
        [blink, arc]
        for suffix in ("", *(f".{s}" for s in _SIDES))
        if (blink := f"eye.blink{suffix}") in states and (arc := f"eye.blink_arc{suffix}") in states
    ]
    arc_sets = {frozenset(pair) for pair in arcs}
    mixes = [
        dict(mix)
        for mix in (
            *_compound_mixes(exprs.get("compounds", {}), states, arc_sets),
            *_blink_blend_mixes(exprs["blink_blend"], states),
            *_gaze_blink_mixes(states),
        )
    ]
    existing_co = list(geometry.whole.get("co_active", ()))
    existing_arcs = list(geometry.whole.get("arcs", ()))
    merged_co = _dedupe_entries([*existing_co, *pairs, *mixes])
    merged_arcs = _dedupe_entries([*existing_arcs, *arcs])
    out: dict[str, Any] = {}
    if merged_co:
        out["co_active"] = merged_co
    if merged_arcs:
        out["arcs"] = merged_arcs
    return out


def with_protocol_co_active(geometry: Geometry) -> Geometry:
    """Return `geometry` with protocol-derived `whole['co_active']` / `whole['arcs']` attached when non-empty."""
    tables = protocol_co_active(geometry)
    return geometry.replace(whole=tables) if tables else geometry
