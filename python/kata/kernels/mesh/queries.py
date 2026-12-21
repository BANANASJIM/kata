"""Pure-data helpers for batched mesh intersection, ray-hit subset, and face-pair diff queries."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

_PAIR_ARITY = 2


def _explicit_pair_indices(
    names: Sequence[str],
    index_by_name: Mapping[str, int],
    pairs: Sequence[tuple[str, str]],
) -> tuple[list[tuple[int, int]], set[tuple[int, int]]]:
    resolved: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for entry in pairs:
        if isinstance(entry, str | bytes) or len(entry) != _PAIR_ARITY:
            message = f"each pair must be a 2-tuple of geometry names; got {entry!r}"
            raise ValueError(message)
        a_name, b_name = entry
        for name in (a_name, b_name):
            if name not in index_by_name:
                message = f"unknown geometry {name!r}; available: {list(names)}"
                raise ValueError(message)
        key = (index_by_name[a_name], index_by_name[b_name])
        if key not in seen:
            seen.add(key)
            resolved.append(key)
    return resolved, seen


def resolve_intersecting_pair_indices(
    names: Sequence[str],
    pairs: Sequence[tuple[str, str]] | None,
    *,
    self_check: bool,
) -> list[tuple[int, int]]:
    """Resolve explicit or all-pairs geometry name combinations into deduplicated index pairs."""
    index_by_name = {name: idx for idx, name in enumerate(names)}
    if pairs is None:
        resolved: list[tuple[int, int]] = []
        for i in range(len(names)):
            if self_check:
                resolved.append((i, i))
            resolved.extend((i, j) for j in range(i + 1, len(names)))
        return resolved
    resolved, seen = _explicit_pair_indices(names, index_by_name, pairs)
    if self_check:
        resolved.extend((i, i) for i in range(len(names)) if (i, i) not in seen)
    return resolved


def aggregate_pair_hits(
    names: Sequence[str],
    raw_hits: Sequence[tuple[int, int, dict[str, NDArray[np.uint32]]]],
    checked: int,
) -> dict[str, Any]:
    """Assemble named pair-hit mapping and total crossing/touching counts from native hits."""
    hits_by_pair: dict[tuple[str, str], dict[str, NDArray[np.uint32]]] = {}
    total_crossing = 0
    total_touching = 0
    for i, j, hits in raw_hits:
        hits_by_pair[(names[i], names[j])] = hits
        total_crossing += len(hits["crossing"])
        total_touching += len(hits["touching"])
    return {
        "pairs": hits_by_pair,
        "checked": checked,
        "crossing": total_crossing,
        "touching": total_touching,
    }


def _ranked_conflict_pairs(
    hits: Mapping[str, Any],
    ids_a: NDArray[Any],
    ids_b: NDArray[Any],
    *,
    self_mode: bool,
    max_pairs: int,
) -> tuple[list[list[int]], list[list[int]], bool]:
    tri_records: list[tuple[int, float, int, int]] = []
    face_best: dict[tuple[int, int], tuple[int, float]] = {}
    for is_crossing, rows_key, depths_key in (
        (1, "crossing", "crossing_depths_m"),
        (0, "touching", "touching_depths_m"),
    ):
        rows = hits[rows_key]
        depths = hits[depths_key]
        for idx in range(len(rows)):
            t0, t1 = int(rows[idx, 0]), int(rows[idx, 1])
            depth_m = float(depths[idx])
            tri_records.append((is_crossing, depth_m, t0, t1))
            f0, f1 = int(ids_a[t0]), int(ids_b[t1])
            fkey = (min(f0, f1), max(f0, f1)) if self_mode else (f0, f1)
            prev = face_best.get(fkey)
            score = (is_crossing, depth_m)
            if prev is None or score > prev:
                face_best[fkey] = score

    tri_records.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    triangle_pairs = [[t0, t1] for _, _, t0, t1 in tri_records[:max_pairs]]

    sorted_faces = sorted(face_best.items(), key=lambda item: (-item[1][0], -item[1][1], item[0][0], item[0][1]))
    face_pairs = [[fa, fb] for (fa, fb), _ in sorted_faces[:max_pairs]]
    return face_pairs, triangle_pairs, len(sorted_faces) > len(face_pairs)


def aggregate_detailed_pair_hits(  # noqa: PLR0913
    names: Sequence[str],
    raw_hits: Sequence[tuple[int, int, dict[str, Any]]],
    tri_face_ids: Mapping[int, NDArray[Any]],
    checked: int,
    *,
    tolerance_m: float,
    max_pairs: int,
) -> dict[str, Any]:
    """Assemble enriched per-pair contact diagnostics with classification, penetration, and sample face IDs."""
    hits_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    total_crossing = 0
    total_touching = 0
    for i, j, hits in raw_hits:
        crossing = hits["crossing"]
        touching = hits["touching"]
        total_crossing += len(crossing)
        total_touching += len(touching)
        face_pairs, triangle_pairs, truncated = _ranked_conflict_pairs(
            hits,
            tri_face_ids[i],
            tri_face_ids[j],
            self_mode=i == j,
            max_pairs=max_pairs,
        )
        hits_by_pair[(names[i], names[j])] = {
            "crossing": crossing,
            "touching": touching,
            "classification": "crossing" if len(crossing) > 0 else "touching",
            "units": "m",
            "tolerance_m": tolerance_m,
            "min_distance_m": 0.0,
            "max_penetration_m": float(hits["max_penetration_m"]),
            "face_pairs": face_pairs,
            "triangle_pairs": triangle_pairs,
            "face_pairs_truncated": truncated,
        }
    return {
        "pairs": hits_by_pair,
        "checked": checked,
        "crossing": total_crossing,
        "touching": total_touching,
        "units": "m",
        "tolerance_m": tolerance_m,
    }


def region_triangle_subset(
    face: Mapping[str, Any],
    tri_faces: NDArray[np.intp],
    region: str,
) -> NDArray[np.uint32]:
    """Triangle row indices belonging to `face['region/<region>']`."""
    key = f"region/{region}"
    if key not in face:
        known = sorted(name.removeprefix("region/") for name in face if name.startswith("region/"))
        message = f"no region {region}; regions: {known}"
        raise ValueError(message)
    return np.flatnonzero(face[key][tri_faces]).astype(np.uint32)


def face_pair_sets(
    raw: Mapping[str, NDArray[np.uint32]],
    ids_a: NDArray[Any],
    ids_b: NDArray[Any],
    *,
    self_mode: bool,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Map raw triangle hit rows to canonicalized, crossing-disjoint polygon face-ID pair sets."""

    def to_set(rows: NDArray[np.uint32]) -> set[tuple[int, int]]:
        pairs: set[tuple[int, int]] = set()
        for t0, t1 in rows:
            f0, f1 = int(ids_a[int(t0)]), int(ids_b[int(t1)])
            pairs.add((min(f0, f1), max(f0, f1)) if self_mode else (f0, f1))
        return pairs

    crossing = to_set(raw["crossing"])
    touching = to_set(raw["touching"]) - crossing
    return crossing, touching


def _diff_pairs(before: set[tuple[int, int]], after: set[tuple[int, int]]) -> dict[str, list[list[int]]]:
    return {
        "introduced": [[a, b] for a, b in sorted(after - before)],
        "resolved": [[a, b] for a, b in sorted(before - after)],
        "inherited": [[a, b] for a, b in sorted(before & after)],
    }


def diff_face_pair_sets(
    before: tuple[set[tuple[int, int]], set[tuple[int, int]]],
    after: tuple[set[tuple[int, int]], set[tuple[int, int]]],
    *,
    self_mode: bool,
) -> dict[str, Any]:
    """Partition before/after crossing and touching face-ID pairs into introduced, resolved, and inherited."""
    before_crossing, before_touching = before
    after_crossing, after_touching = after
    crossing = _diff_pairs(before_crossing, after_crossing)
    touching = _diff_pairs(before_touching, after_touching)
    introduced_pairs = crossing["introduced"] + touching["introduced"]
    if self_mode:
        introduced_ids: dict[str, list[int]] = {"a": sorted({fid for pair in introduced_pairs for fid in pair})}
    else:
        introduced_ids = {
            "a": sorted({pair[0] for pair in introduced_pairs}),
            "b": sorted({pair[1] for pair in introduced_pairs}),
        }
    return {
        "crossing": crossing,
        "touching": touching,
        "introduced_face_ids": introduced_ids,
    }
