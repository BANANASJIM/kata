"""The named pieces of a part, its `region/*` columns: drawing only some, and which one is where in a picture."""

from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import packing, selection
from kata.core.value import Geometry
from kata.kernels import strands
from kata.kernels.mesh import extract, topology
from kata.view.colorize import is_faceless_curves

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from numpy.typing import NDArray

_PREFIX = selection.REGION_PREFIX
# Between the pattern of a part and that of a piece of it, in `only`, `hide` and `names`.
_OF = ":"


def matches_slot(pattern: str, text: str) -> bool:
    # The native slot grammar gives only '*' a wildcard meaning.
    pattern = pattern.replace("[", "[[]").replace("?", "[?]")
    prefixes = [text[:i] for i, ch in enumerate(text) if ch in (".", "/")]
    prefixes.append(text)
    return any(fnmatch.fnmatchcase(prefix, pattern) for prefix in prefixes)


def slots_of(key: str, patterns: Sequence[str], geometries: Mapping[str, Geometry]) -> list[str]:
    for pattern in patterns:
        if not any(matches_slot(pattern, slot) for slot in geometries):
            message = f"look[{key!r}] {pattern!r} matches no geometry; geometry slots: {', '.join(sorted(geometries))}"
            raise ValueError(message)
    return [slot for slot in geometries if any(matches_slot(pattern, slot) for pattern in patterns)]


def _pieces(geometry: Geometry) -> dict[str, NDArray[np.bool_]]:
    """The faces of each named region, or for curves the edges."""
    table = geometry.edge if is_faceless_curves(geometry) else geometry.face
    return {
        name.removeprefix(_PREFIX): np.asarray(mask, dtype=bool)
        for name, mask in table.items()
        if name.startswith(_PREFIX)
    }


def comparison_regions(
    geometry: Geometry, regions: Mapping[str, Any] | None, *, multipart: bool = False
) -> Iterator[tuple[str, NDArray[np.bool_], NDArray[np.bool_] | None]]:
    """Point and optional face masks. Keep face membership exact at a boundary shared by two regions."""
    pieces = _pieces(geometry)
    groups = {key: key for key in pieces} if regions is None else regions
    for name, given in groups.items():
        label = f"regions[{name!r}]"
        names = [given] if isinstance(given, str) else given
        if isinstance(names, Sequence) and names and all(isinstance(key, str) and key in pieces for key in names):
            faces = np.logical_or.reduce([pieces[key] for key in names])
            points = np.zeros(len(geometry.point["id"]), dtype=bool)
            points[geometry.corner["point"][np.repeat(faces, geometry.face["size"])]] = True
            yield name, points, faces
        elif isinstance(given, np.ndarray) and given.dtype == bool:
            if given.shape != geometry.point["id"].shape:
                message = f"{label} needs one boolean per result point"
                raise ValueError(message)
            yield name, given, None
        else:
            if multipart:
                msg = (
                    f"{label} needs slot names, slot:region names or a boolean mask. "
                    f"Choose from {list(pieces)} or set look['only'] to one slot for local IDs"
                )
                raise ValueError(msg)
            ids = selection.point_ids(geometry, given, label=label, allow_face_regions=True)
            rows, _ = selection.lookup_ids(geometry.point["id"], ids, name=label)
            points = np.zeros(len(geometry.point["id"]), dtype=bool)
            points[rows] = True
            yield name, points, None


@dataclass(frozen=True)
class Labels:
    """The original part, its regions to label by area, and its directed lines."""

    whole: Geometry
    pieces: set[str]
    lines: dict[str, list[int]]
    untraced: dict[str, str]


def _labels(slot: str, geometry: Geometry, selected: set[str]) -> Labels:
    paths: dict[str, list[int]] = {}
    untraced = {}
    for name in selection.region_names(geometry.edge):
        if name not in selected:
            continue
        try:
            points, closed = selection.region_edge_chain(
                geometry, selection.REGION_PREFIX + name, label=f"{slot} line skipped"
            )
        except ValueError as error:
            untraced[name] = str(error)
            continue
        paths[name] = [*points, points[0]] if closed else points
    return Labels(geometry, selected.difference(paths), paths, untraced)


def _regions(geometry: Geometry) -> set[str]:
    return set(selection.region_names(geometry.face)) | set(selection.region_names(geometry.edge))


def labels(patterns: Sequence[str], geometries: Mapping[str, Geometry]) -> dict[str, Labels]:
    """Select labels independently of which polygons the picture shows."""
    available: dict[str, set[str]] = {}
    selected: dict[str, set[str]] = {}
    for pattern in patterns:
        part, sep, piece = pattern.partition(_OF)
        slots = slots_of("names", [part], geometries)
        found = False
        for slot in slots:
            if slot not in available:
                available[slot] = _regions(geometries[slot])
            names = available[slot]
            if sep:
                names = set(fnmatch.filter(names, piece))
                if not names:
                    continue
            selected.setdefault(slot, set()).update(names)
            found = True
        if not found:
            raise ValueError(_unknown("names", pattern, piece, {k: geometries[k] for k in slots}, geometries))
    return {slot: _labels(slot, g, selected[slot]) for slot, g in geometries.items() if slot in selected}


def _keep(geometry: Geometry, kept: NDArray[np.bool_]) -> Geometry:
    if is_faceless_curves(geometry):
        return Geometry(
            point=geometry.point,
            edge={name: np.asarray(rows)[kept] for name, rows in geometry.edge.items()},
            whole=geometry.whole,
        )
    tables = topology.MeshTables(geometry.point, geometry.corner, geometry.face, geometry.edge, geometry.whole)
    return Geometry(**extract.compact_extracted(tables, kept)[0])


def _asked(key: str, patterns: Iterable[str], geometries: Mapping[str, Geometry]) -> dict[str, NDArray[np.bool_]]:
    """For each part of which `patterns` name pieces, the faces or edges of these."""
    asked: dict[str, NDArray[np.bool_]] = {}
    for pattern in patterns:
        part, _, piece = pattern.partition(_OF)
        slots = {slot: geometry for slot, geometry in geometries.items() if matches_slot(part, slot)}
        found = {
            slot: masks
            for slot, geometry in slots.items()
            if (masks := [mask for name, mask in _pieces(geometry).items() if fnmatch.fnmatchcase(name, piece)])
        }
        if not found:
            raise ValueError(_unknown(key, pattern, piece, slots, geometries))
        for slot, masks in found.items():
            asked[slot] = np.logical_or.reduce([*masks, *([asked[slot]] if slot in asked else [])])
    return asked


def picked(geometries: Mapping[str, Geometry], look: Mapping[str, Any]) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """The parts with only the pieces that `only` and `hide` ask for, and the look with what is left for whole parts.

    `"hair/back:lock.*"` is about the regions `lock.*` of the part `hair/back`.
    """
    only: set[str] | None = None
    kept: dict[str, NDArray[np.bool_]] = {}
    rest = dict(look)
    for key in ("only", "hide"):
        patterns = look.get(key)
        if not patterns or not any(_OF in str(pattern) for pattern in patterns):
            continue
        whole = [pattern for pattern in patterns if _OF not in pattern]
        whole_slots = set(slots_of(key, whole, geometries))
        asked = _asked(key, [pattern for pattern in patterns if _OF in pattern], geometries)
        for slot, mask in asked.items():
            if slot not in whole_slots:
                selected = mask if key == "only" else ~mask
                kept[slot] = kept[slot] & selected if slot in kept else selected
        del rest[key]
        if key == "only":
            # Passing resolved names back as patterns would also select descendants and expand literal stars.
            only = whole_slots | asked.keys()
        elif whole:
            rest[key] = whole
    out = {
        slot: _keep(part, kept[slot]) if slot in kept else part
        for slot, part in geometries.items()
        if only is None or slot in only
    }
    return out, rest


def _unknown(key: str, pattern: str, piece: str, slots: Mapping[str, Geometry], every: Iterable[str]) -> str:
    if not slots:
        return f"look[{key!r}] {pattern!r}: no such part; parts: {', '.join(sorted(every))}"
    names = sorted({name for g in slots.values() for name in (_regions(g) if key == "names" else _pieces(g))})
    hint = selection.did_you_mean(piece, names) or f"; it has {', '.join(names) or 'none'}"
    return f"look[{key!r}] {pattern!r}: {', '.join(slots)} has no region {piece!r}{hint}"


def names_at(
    geometry: Geometry, primitives: NDArray[np.intp], requested: Labels
) -> tuple[list[str], NDArray[np.intp], int]:
    """The names of the pieces, which one each triangle or edge of a curve is on, -1 for none, and how many there are.

    Of pieces that hold one another it is the smallest in `whole`, the part before some were left out. The two walls of
    a card are not named.
    """
    pieces = {
        name: mask for name, mask in _pieces(geometry).items() if name in requested.pieces and name not in strands.SIDES
    }
    sizes = {name: int(mask.sum()) for name, mask in _pieces(requested.whole).items()}
    rows = primitives if is_faceless_curves(geometry) else packing.triangle_faces(geometry)[primitives]
    names = sorted(pieces, key=lambda name: -sizes[name])
    own = np.full(len(next(iter(pieces.values()), ())), -1, dtype=np.intp)
    for row, name in enumerate(names):
        own[pieces[name]] = row
    return names, own[rows] if names else np.full(len(rows), -1, dtype=np.intp), len(np.unique(own[own >= 0]))
