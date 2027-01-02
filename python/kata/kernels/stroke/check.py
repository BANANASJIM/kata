"""What about a drawn stroke would go unseen, fold over itself, or cross another stroke."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.native.mesh import intersecting_pairs, ray_hits
from kata.kernels.stroke.cut import Cut
from kata.kernels.stroke.guard import (
    ARC_WEIGHTS,
    CLOSURE_WEIGHTS,
    active_mixes,
    grid_triangles,
    sheet_folded_triangles,
)
from kata.kernels.stroke.line import REST, XYZ, Surface, dot

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.stroke.draw import Drawn

type Array = NDArray[np.float64]
type _Recipe = tuple[tuple[str, float], ...]

# How far under the skin still counts as on it, in metres.
_ON = 1e-5
_MIN_PAIR = 2


def hidden(surface: Surface, drawn: Drawn) -> float:
    """How deep under the skin a stroke that lies there whole is at its deepest, or 0."""
    points = drawn.states[REST].reshape(-1, XYZ)
    skin = surface.nearest(points)
    normal = skin.read(surface.normals(REST))
    deep = dot(skin.read(surface.positions) - points, normal)[:, 0]
    if deep.min() <= _ON:
        return 0.0
    # Beside an open edge the skin next to a point says nothing. It is covered only where there is skin over it.
    hits = ray_hits(surface.positions.astype(np.float32), surface.triangles, points, normal)
    over = np.full(len(points), np.inf)
    np.minimum.at(over, hits["ray"], hits["distance"])
    return float(deep.max()) if bool(np.all(over <= 2 * deep + _ON)) else 0.0


def stroke_triangles(line: Drawn | Cut) -> NDArray[np.uint32]:
    """Triangle indices over the flat vertex array of a `Drawn` or `Cut` stroke."""
    if isinstance(line, Cut):
        return np.asarray(line.triangles, dtype=np.uint32)
    return grid_triangles(line.states, closed=line.front is None)


def _mix_label(recipe: _Recipe) -> str:
    return "+".join(name if weight == 1.0 else f"{name}@{weight:g}" for name, weight in recipe)


def _audit_samples(surface: Surface, all_states: list[str]) -> list[tuple[str, _Recipe]]:
    """Checked rest, single-state closure, arc, and co-active mix recipes in deterministic order."""
    samples: list[tuple[str, _Recipe]] = [("rest", ())]
    seen: set[_Recipe] = {()}

    def add(label: str, recipe: _Recipe) -> None:
        if recipe not in seen:
            seen.add(recipe)
            samples.append((label, recipe))

    for name in all_states:
        for w in CLOSURE_WEIGHTS:
            add(name if w == 1.0 else f"{name}@{w:g}", ((name, w),))
    active_set = set(all_states)
    for linear, arc in surface.arc_pairs:
        if linear in active_set and arc in active_set:
            for w in ARC_WEIGHTS:
                recipe = tuple(sorted(((linear, w), (arc, 4.0 * w * (1.0 - w)))))
                add(_mix_label(recipe), recipe)
    for mix in active_mixes(surface, active_set):
        add(_mix_label(mix), mix)
    return samples


def _posed_points(line: Drawn | Cut, recipe: _Recipe) -> Array:
    if not recipe:
        return line.states[REST]
    if len(recipe) == 1 and recipe[0][1] == 1.0:
        return line.states[recipe[0][0]]
    rest = line.states[REST]
    pts = rest.copy()
    for m, w in recipe:
        pts += w * (line.states[m] - rest)
    return pts


def _line_samples(line: Drawn | Cut, surface: Surface | None) -> list[tuple[str, _Recipe]]:
    rest = line.states[REST]
    moving = sorted(s for s in line.states if s != REST and not np.array_equal(line.states[s], rest))
    if surface is not None:
        return _audit_samples(surface, moving)
    return [
        ("rest", ()),
        *((name if w == 1.0 else f"{name}@{w:g}", ((name, w),)) for name in moving for w in CLOSURE_WEIGHTS),
    ]


def _posed_surface_points(surface: Surface, recipe: _Recipe) -> Array:
    if not recipe:
        return surface.positions
    if len(recipe) == 1 and recipe[0][1] == 1.0:
        return surface.at(recipe[0][0])
    pts = surface.positions.copy()
    for m, w in recipe:
        if m in surface.states:
            pts += w * (surface.at(m) - surface.positions)
    return pts


def _driver_crossing_pairs(
    surface: Surface,
    recipe: _Recipe,
    driver_tris: NDArray[np.intp],
    cache: dict[tuple[_Recipe, bytes], set[tuple[int, int]]],
) -> set[tuple[int, int]]:
    """Driver triangle pairs among `driver_tris` that already cross on `surface` in `recipe`."""
    unique_tris = np.unique(driver_tris)
    if len(unique_tris) < _MIN_PAIR:
        return set()
    key = (recipe, unique_tris.tobytes())
    if key in cache:
        return cache[key]
    sub_corners = surface.triangles[unique_tris]
    used_verts, remapped = np.unique(sub_corners, return_inverse=True)
    pts = _posed_surface_points(surface, recipe)[used_verts]
    sub_tris = remapped.reshape(-1, XYZ).astype(np.uint32)
    hits = intersecting_pairs([(np.ascontiguousarray(pts, dtype=np.float32), sub_tris)], [(0, 0)], touch=0.0)
    found: set[tuple[int, int]] = set()
    for _, _, entry in hits:
        for a, b in entry["crossing"]:
            da, db = int(unique_tris[a]), int(unique_tris[b])
            found.add((da, db) if da < db else (db, da))
    cache[key] = found
    return found


def _classify_crossings(
    pairs: NDArray[np.uint32] | None,
    line: Drawn | Cut,
    surface: Surface | None,
    recipe: _Recipe,
    cache: dict[tuple[_Recipe, bytes], set[tuple[int, int]]],
) -> tuple[int, int]:
    """Split crossing pairs into real stroke crossings and overlaps inherited from crossing driver triangles."""
    if pairs is None or not len(pairs):
        return 0, 0
    if surface is None or not isinstance(line, Cut) or line.driver_triangles is None:
        return len(pairs), 0
    di = line.driver_triangles[pairs[:, 0]]
    dj = line.driver_triangles[pairs[:, 1]]
    driver_hits = _driver_crossing_pairs(surface, recipe, np.concatenate([di, dj]), cache)
    if not driver_hits:
        return len(pairs), 0
    inherited = sum(
        1
        for a, b in zip(di.tolist(), dj.tolist(), strict=True)
        if a != b and ((a, b) if a < b else (b, a)) in driver_hits
    )
    return len(pairs) - inherited, inherited


def _audit_lines(
    items: Sequence[tuple[str, Drawn | Cut]],
    surface: Surface | None,
) -> tuple[dict[str, dict[str, dict[str, int]]], dict[str, dict[str, int]]]:
    meshes: list[tuple[NDArray[np.float32], NDArray[np.uint32]]] = []
    records: list[tuple[str, str, Drawn | Cut, _Recipe, int, int]] = []
    for name, line in items:
        tris = stroke_triangles(line)
        if not len(tris):
            continue
        closed = not isinstance(line, Cut) and line.front is None
        for label, recipe in _line_samples(line, surface):
            pts = _posed_points(line, recipe)
            folded = 0 if isinstance(line, Cut) else sheet_folded_triangles(pts, closed=closed)
            mesh_idx = len(meshes)
            meshes.append((np.ascontiguousarray(pts.reshape(-1, XYZ), dtype=np.float32), tris))
            records.append((name, label, line, recipe, mesh_idx, folded))
    if not meshes:
        return {}, {}
    hits = intersecting_pairs(meshes, [(k, k) for k in range(len(meshes))], touch=0.0)
    crossing_pairs = {i: entry["crossing"] for i, _, entry in hits}
    folds: dict[str, dict[str, dict[str, int]]] = {}
    overlaps: dict[str, dict[str, int]] = {}
    driver_cache: dict[tuple[_Recipe, bytes], set[tuple[int, int]]] = {}
    for name, label, line, recipe, mesh_idx, folded in records:
        real, inherited = _classify_crossings(crossing_pairs.get(mesh_idx), line, surface, recipe, driver_cache)
        if real or folded:
            folds.setdefault(name, {})[label] = {"crossings": real, "folded_triangles": folded}
        if inherited:
            overlaps.setdefault(name, {})[label] = inherited
    return folds, overlaps


def self_folds(line: Drawn | Cut, surface: Surface | None = None) -> dict[str, dict[str, int]]:
    """Audit rest, single-state closure, and active arc/mix poses of a stroke for self-crossings and folds."""
    return _audit_lines([("", line)], surface)[0].get("", {})


def audit_folds(
    drawn: Mapping[str, Drawn | Cut],
    surface: Surface | None = None,
) -> tuple[dict[str, dict[str, dict[str, int]]], dict[str, dict[str, int]]]:
    """Batch-audit all strokes for real self-folds and driver-inherited boundary overlaps in one parallel BVH pass."""
    return _audit_lines(list(drawn.items()), surface)


def _posed_bounds(
    line: Drawn | Cut,
    recipe: _Recipe,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    flat = np.ascontiguousarray(_posed_points(line, recipe).reshape(-1, XYZ), dtype=np.float32)
    return flat, flat.min(axis=0), flat.max(axis=0)


type _StrokeItem = tuple[str, Drawn | Cut, NDArray[np.uint32]]
type _CrossingRecord = tuple[str, str, tuple[int, int]]


def _collect_crossing_pairs(
    items: list[_StrokeItem],
    surface: Surface,
) -> tuple[list[tuple[NDArray[np.float32], NDArray[np.uint32]]], set[tuple[int, int]], list[_CrossingRecord]]:
    pose_cache: dict[tuple[int, _Recipe], tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]] = {}
    mesh_index: dict[tuple[int, _Recipe], int] = {}
    meshes: list[tuple[NDArray[np.float32], NDArray[np.uint32]]] = []
    sample_cache: dict[frozenset[str], list[tuple[str, _Recipe]]] = {}

    def posed_entry(idx: int, recipe: _Recipe) -> tuple[tuple[int, _Recipe], NDArray[np.float32], NDArray[np.float32]]:
        line = items[idx][1]
        effective = tuple((m, w) for m, w in recipe if m in line.states)
        key = (idx, effective)
        if key not in pose_cache:
            pose_cache[key] = _posed_bounds(line, effective)
        _, lo, hi = pose_cache[key]
        return key, lo, hi

    def register_mesh(key: tuple[int, _Recipe]) -> int:
        if key not in mesh_index:
            mesh_index[key] = len(meshes)
            meshes.append((pose_cache[key][0], items[key[0]][2]))
        return mesh_index[key]

    unique_pairs: set[tuple[int, int]] = set()
    records: list[_CrossingRecord] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = sorted((items[i][0], items[j][0]))
            pair_key = f"{a}:{b}"
            pair_states = frozenset((set(items[i][1].states) | set(items[j][1].states)) - {REST})
            samples = sample_cache.get(pair_states)
            if samples is None:
                samples = _audit_samples(surface, sorted(pair_states))
                sample_cache[pair_states] = samples
            for label, recipe in samples:
                key_i, lo_i, hi_i = posed_entry(i, recipe)
                key_j, lo_j, hi_j = posed_entry(j, recipe)
                if bool((hi_i < lo_j).any() or (hi_j < lo_i).any()):
                    continue
                mi, mj = register_mesh(key_i), register_mesh(key_j)
                canonical = (min(mi, mj), max(mi, mj))
                unique_pairs.add(canonical)
                records.append((pair_key, label, canonical))
    return meshes, unique_pairs, records


def stroke_crossings(
    drawn: Mapping[str, Drawn | Cut],
    surface: Surface,
) -> dict[str, dict[str, int]]:
    """Audit all distinct stroke pairs for residual inter-stroke crossings across rest, poses, arcs, and mixes."""
    items = [(name, line, tris) for name, line in drawn.items() if len(tris := stroke_triangles(line))]
    if len(items) < _MIN_PAIR:
        return {}
    meshes, unique_pairs, records = _collect_crossing_pairs(items, surface)
    if not unique_pairs:
        return {}
    hits = intersecting_pairs(meshes, sorted(unique_pairs), touch=0.0)
    counts = {(i, j): count for i, j, entry in hits if (count := len(entry["crossing"])) > 0}
    if not counts:
        return {}
    found: dict[str, dict[str, int]] = {}
    for pair_key, label, canonical in records:
        if hit_count := counts.get(canonical):
            found.setdefault(pair_key, {})[label] = hit_count
    return {pair_key: found[pair_key] for pair_key in sorted(found)}
