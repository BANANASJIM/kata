"""Pure-array open-boundary loop bridging with all-quad 3-to-1 transitions away from boundary rims."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh import seam as mesh_seam
from kata.kernels.mesh import topology as mesh_topology
from kata.kernels.topology import bridge_attrs
from kata.kernels.topology.bridge_uv import bridge_uvs, other_uvs

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.combine import SkinRemapFn
    from kata.kernels.mesh.topology import MeshTables

_QUAD = 4
_TRI = mesh_topology.TRIANGLE
_EPS = mesh_topology.EPS
_FAIR_ITERS = 5
_FAIR_DAMP = 0.5
_MIN_BUF_ROWS = 2


@dataclass(frozen=True, slots=True)
class BridgeOptions:
    """Options controlling open-boundary loop bridging."""

    remap_skin_joints: SkinRemapFn
    explicit_loops: tuple[Callable[[], list[int]] | None, Callable[[], list[int]] | None] = (None, None)
    rows: int = 2
    all_quad: bool = True


def _validate_options(opts: BridgeOptions) -> None:
    if isinstance(opts.rows, bool) or not isinstance(opts.rows, int) or opts.rows < 1:
        message = f"rows must be an integer >= 1, got {opts.rows!r}"
        raise ValueError(message)
    if not isinstance(opts.all_quad, bool):
        message = f"all_quad must be a bool, got {opts.all_quad!r}"
        raise TypeError(message)


def _closest_distinct_pair(pos: NDArray[Any], loops: Sequence[list[int]]) -> tuple[list[int], list[int]]:
    if len(loops) < _MIN_BUF_ROWS:
        message = f"geometry has {len(loops)} open boundary loop(s); need at least 2 to bridge"
        raise ValueError(message)
    best_dist = math.inf
    pair = (loops[0], loops[1])
    for i in range(len(loops)):
        for j in range(i + 1, len(loops)):
            dist = mesh_seam.loop_proximity(pos, loops[i], pos, loops[j])
            if dist < best_dist:
                best_dist = dist
                pair = (loops[i], loops[j])
    return pair


def _closest_disjoint_loop(
    pos: NDArray[Any],
    given: list[int],
    open_loops: Sequence[list[int]],
    label: str,
) -> list[int]:
    used = set(given)
    others = [loop for loop in open_loops if not (set(loop) & used)]
    if not others:
        message = f"no disjoint second open boundary loop found to bridge with {label}"
        raise ValueError(message)
    return min(others, key=lambda loop: mesh_seam.loop_proximity(pos, given, pos, loop))


def _select_single_mesh_loops(
    tables: MeshTables,
    faces: Sequence[Sequence[int]],
    resolve_a: Callable[[], list[int]] | None,
    resolve_b: Callable[[], list[int]] | None,
) -> tuple[list[int], list[int]]:
    pos = tables.point["position"]
    open_loops = mesh_topology.polygon_boundary_loops(faces) if (resolve_a is None or resolve_b is None) else []
    if resolve_a is None and resolve_b is None:
        raw_a, raw_b = _closest_distinct_pair(pos, open_loops)
    elif resolve_a is not None and resolve_b is None:
        raw_a = resolve_a()
        raw_b = _closest_disjoint_loop(pos, raw_a, open_loops, "loop_a")
    elif resolve_a is None and resolve_b is not None:
        raw_b = resolve_b()
        raw_a = _closest_disjoint_loop(pos, raw_b, open_loops, "loop_b")
    else:
        raw_a = resolve_a() if resolve_a is not None else []
        raw_b = resolve_b() if resolve_b is not None else []
        if set(raw_a) & set(raw_b):
            message = "loop_a and loop_b must be vertex-disjoint open boundary loops"
            raise ValueError(message)

    return mesh_topology.oriented_rims((tables, faces, raw_a), (tables, faces, raw_b), fit=False)


def _select_two_mesh_loops(
    tables_a: MeshTables,
    tables_b: MeshTables,
    resolve_a: Callable[[], list[int]] | None,
    resolve_b: Callable[[], list[int]] | None,
) -> tuple[list[int], list[int]]:
    faces_a = mesh_topology.polygon_faces(tables_a.corner, tables_a.face)
    faces_b = mesh_topology.polygon_faces(tables_b.corner, tables_b.face)
    open_a = mesh_topology.polygon_boundary_loops(faces_a) if resolve_a is None else []
    open_b = mesh_topology.polygon_boundary_loops(faces_b) if resolve_b is None else []
    if resolve_a is None and not open_a:
        message = "geometry a has no open boundary loop"
        raise ValueError(message)
    if resolve_b is None and not open_b:
        message = "geometry b has no open boundary loop"
        raise ValueError(message)
    cands_a = [resolve_a()] if resolve_a is not None else open_a
    cands_b = [resolve_b()] if resolve_b is not None else open_b
    raw_a, raw_b = mesh_seam.closest_loop_pair(tables_a.point["position"], cands_a, tables_b.point["position"], cands_b)
    return mesh_topology.oriented_rims((tables_a, faces_a, raw_a), (tables_b, faces_b, raw_b), fit=False)


def _plan_ring_counts(short_edges: int, long_edges: int, rows: int) -> list[int]:
    """Ring vertex counts from `short_edges` to `long_edges`, placing 3-to-1 steps away from rims when `rows >= 2`."""
    if short_edges == long_edges:
        return [short_edges] * (rows + 1)
    reduction = [short_edges]
    cur = short_edges
    while cur < long_edges:
        step_t = min((long_edges - cur) // 2, cur // 2)
        cur += 2 * step_t
        reduction.append(cur)

    counts = [short_edges, *reduction] if rows >= _MIN_BUF_ROWS else list(reduction)
    add_long = True
    while len(counts) - 1 < rows:
        if add_long:
            counts.append(long_edges)
        else:
            counts.insert(0, short_edges)
        add_long = not add_long
    return counts


def _non_adjacent_slots(length: int, count: int, offset: int) -> list[bool]:
    slots = [False] * length
    for j in range(count):
        slots[(offset + (j * length) // count) % length] = True
    return slots


def _forward_short_params(short_len: int, layer_slots: Sequence[Sequence[bool]]) -> list[list[float]]:
    sl = float(short_len)
    params: list[list[float]] = [[float(i) for i in range(short_len)]]
    for slots in layer_slots:
        prev = params[-1]
        n = len(prev)
        nxt: list[float] = []
        for i, is_trans in enumerate(slots):
            p0 = prev[i]
            p1 = prev[i + 1] if i + 1 < n else prev[0] + sl
            span = (p1 - p0) if p1 >= p0 else (p1 + sl - p0)
            nxt.append(p0)
            if is_trans:
                nxt.append((p0 + span / 3.0) % sl)
                nxt.append((p0 + 2.0 * span / 3.0) % sl)
        params.append(nxt)
    return params


def _sample_poly_index(ring: Sequence[int], param: float) -> list[tuple[int, float]]:
    n = len(ring)
    wrapped = param % n
    idx = math.floor(wrapped) % n
    frac = max(0.0, min(1.0, wrapped - math.floor(wrapped)))
    nxt = (idx + 1) % n
    return [(ring[idx], 1.0 - frac), (ring[nxt], frac)]


def _eval_poly(pos: NDArray[np.float64], ring: Sequence[int], param: float) -> NDArray[np.float64]:
    (i0, w0), (i1, w1) = _sample_poly_index(ring, param)
    return np.asarray(w0 * pos[i0] + w1 * pos[i1], dtype=np.float64)


def _best_shift_for_params(
    pos: NDArray[np.float64],
    short: Sequence[int],
    long_ring: Sequence[int],
    top_params: Sequence[float],
) -> tuple[int, float]:
    n_long = len(long_ring)
    short_pts = np.stack([_eval_poly(pos, short, p) for p in top_params], axis=0)
    long_pts = pos[list(long_ring)]
    best_shift = 0
    best_cost = math.inf
    for shift in range(n_long):
        rolled = np.roll(long_pts, -shift, axis=0)
        cost = float(np.sum((short_pts - rolled) ** 2))
        if cost < best_cost:
            best_cost = cost
            best_shift = shift
    return best_shift, best_cost


def _optimize_closed_layers(
    pos: NDArray[np.float64],
    short: Sequence[int],
    long_ring: Sequence[int],
    counts: Sequence[int],
) -> tuple[list[list[bool]], list[list[float]], int]:
    layers = len(counts) - 1
    layer_slots: list[list[bool]] = [
        _non_adjacent_slots(counts[r], (counts[r + 1] - counts[r]) // 2, r % 2) for r in range(layers)
    ]
    s_params = _forward_short_params(len(short), layer_slots)
    best_shift, best_cost = _best_shift_for_params(pos, short, long_ring, s_params[-1])

    for _ in range(2):
        improved = False
        for r in range(layers):
            t_count = (counts[r + 1] - counts[r]) // 2
            if t_count == 0:
                continue
            best_layer = list(layer_slots[r])
            for cand_off in range(counts[r]):
                layer_slots[r] = _non_adjacent_slots(counts[r], t_count, cand_off)
                cand_params = _forward_short_params(len(short), layer_slots)
                shift, cost = _best_shift_for_params(pos, short, long_ring, cand_params[-1])
                if cost + 1e-9 < best_cost:
                    best_cost = cost
                    best_shift = shift
                    best_layer = list(layer_slots[r])
                    s_params = cand_params
                    improved = True
            layer_slots[r] = best_layer
        if not improved:
            break
    return layer_slots, s_params, best_shift


def _invert_top_param(sp: float, top_params: Sequence[float], short_len: int) -> float:
    """Map monotonic parameter `sp` in `[0, short_len)` to matching fractional index along `long`."""
    n_long = len(top_params)
    sl = float(short_len)
    base = top_params[0]
    unwrapped = [base]
    for p in top_params[1:]:
        val = p
        while val < unwrapped[-1] - 1e-9:
            val += sl
        unwrapped.append(val)
    unwrapped.append(base + sl)

    target = sp
    while target < base - 1e-9:
        target += sl
    while target >= base + sl:
        target -= sl

    for idx in range(n_long):
        a, b = unwrapped[idx], unwrapped[idx + 1]
        if a - 1e-9 <= target <= b + 1e-9:
            span = b - a
            frac = max(0.0, min(1.0, (target - a) / span)) if span > _EPS else 0.0
            return (idx + frac) % n_long
    return 0.0


def _merge_sources(
    terms: Sequence[tuple[int, float]],
    known_sources: Mapping[int, list[tuple[int, float]]],
) -> list[tuple[int, float]]:
    accum: dict[int, float] = {}
    for idx, weight in terms:
        if weight <= 0.0:
            continue
        if idx in known_sources:
            for orig, w_orig in known_sources[idx]:
                accum[orig] = accum.get(orig, 0.0) + weight * w_orig
        else:
            accum[idx] = accum.get(idx, 0.0) + weight
    total = sum(accum.values())
    if total <= 0.0:
        return []
    return [(k, v / total) for k, v in sorted(accum.items())]


def _build_all_quad_bridge(
    pos_f64: NDArray[np.float64],
    loop_a: Sequence[int],
    loop_b: Sequence[int],
    rows: int,
) -> tuple[list[NDArray[np.float64]], list[list[tuple[int, float]]], list[list[int]], int]:
    """Generate interior vertices, flattened source weights, and all-quad faces connecting `loop_a` and `loop_b`."""
    n_orig = len(pos_f64)
    a_is_long = len(loop_a) > len(loop_b)
    short, long_ring = (loop_b, loop_a) if a_is_long else (loop_a, loop_b)
    counts = _plan_ring_counts(len(short), len(long_ring), rows)
    layer_slots, s_params, best_shift = _optimize_closed_layers(pos_f64, short, long_ring, counts)
    aligned_long = list(long_ring[best_shift:]) + list(long_ring[:best_shift])

    new_positions: list[NDArray[np.float64]] = []
    new_sources: list[list[tuple[int, float]]] = []
    known_sources: dict[int, list[tuple[int, float]]] = {}

    def add_vertex(terms: Sequence[tuple[int, float]]) -> int:
        v_idx = n_orig + len(new_positions)
        srcs = _merge_sources(terms, known_sources)
        p = np.zeros(3, dtype=np.float64)
        for orig_i, w in srcs:
            p += w * pos_f64[orig_i]
        new_positions.append(p)
        new_sources.append(srcs)
        known_sources[v_idx] = srcs
        return v_idx

    layers = len(counts) - 1
    rings: list[list[int]] = [list(short)]
    for r in range(1, layers):
        alpha = r / layers
        ring: list[int] = []
        for sp in s_params[r]:
            lp = _invert_top_param(sp, s_params[-1], len(short))
            s_terms = [(idx, (1.0 - alpha) * w) for idx, w in _sample_poly_index(short, sp)]
            l_terms = [(idx, alpha * w) for idx, w in _sample_poly_index(aligned_long, lp)]
            ring.append(add_vertex([*s_terms, *l_terms]))
        rings.append(ring)
    rings.append(aligned_long)

    faces = _quad_faces(rings, layer_slots, add_vertex, reverse=a_is_long)
    return new_positions, new_sources, faces, layers


def _quad_faces(
    rings: Sequence[Sequence[int]],
    layer_slots: Sequence[Sequence[bool]],
    add_vertex: Callable[[Sequence[tuple[int, float]]], int],
    *,
    reverse: bool,
) -> list[list[int]]:
    faces: list[list[int]] = []
    for r, slots in enumerate(layer_slots):
        ring_s, ring_l = rings[r], rings[r + 1]
        ns, nl = len(ring_s), len(ring_l)
        li = 0
        for si, is_trans in enumerate(slots):
            vr, vs = ring_s[si], ring_s[(si + 1) % ns]
            if is_trans:
                vp, vu = ring_l[li % nl], ring_l[(li + 1) % nl]
                vv, vq = ring_l[(li + 2) % nl], ring_l[(li + 3) % nl]
                m0 = add_vertex([(vu, 0.5), (vr, 1.0 / 3.0), (vs, 1.0 / 6.0)])
                m1 = add_vertex([(vv, 0.5), (vs, 1.0 / 3.0), (vr, 1.0 / 6.0)])
                quads = [[vr, vp, vu, m0], [m0, vu, vv, m1], [m1, vv, vq, vs], [vs, vr, m0, m1]]
                if reverse:
                    quads = [list(reversed(q)) for q in quads]
                faces.extend(quads)
                li += 3
            else:
                vp, vq = ring_l[li % nl], ring_l[(li + 1) % nl]
                faces.append([vq, vp, vr, vs] if reverse else [vs, vr, vp, vq])
                li += 1
    return faces


def _dp_stitch_rings(
    all_pos: NDArray[np.float64],
    ring_a: Sequence[int],
    ring_b: Sequence[int],
) -> list[list[int]]:
    na, nb = len(ring_a), len(ring_b)
    dp = np.full((na + 1, nb + 1), math.inf, dtype=np.float64)
    prev: dict[tuple[int, int], tuple[int, int]] = {}
    dp[0, 0] = 0.0
    steps = ((1, 1), (1, 0)) if na > nb else ((1, 1), (0, 1))
    for i in range(na + 1):
        for j in range(nb + 1):
            for di, dj in steps:
                if i < di or j < dj:
                    continue
                cand = dp[i - di, j - dj] + float(np.sum((all_pos[ring_a[i % na]] - all_pos[ring_b[j % nb]]) ** 2))
                if cand < dp[i, j]:
                    dp[i, j] = cand
                    prev[i, j] = (i - di, j - dj)

    faces: list[list[int]] = []
    i, j = na, nb
    while i > 0 or j > 0:
        pi, pj = prev[i, j]
        a0, a1 = ring_a[pi % na], ring_a[i % na]
        b0, b1 = ring_b[pj % nb], ring_b[j % nb]
        if i != pi and j != pj:
            faces.append([a1, a0, b0, b1])
        elif i != pi:
            faces.append([a1, a0, b0])
        else:
            faces.append([a0, b0, b1])
        i, j = pi, pj
    return faces


def _build_dp_bridge(
    pos_f64: NDArray[np.float64],
    loop_a: Sequence[int],
    loop_b: Sequence[int],
    rows: int,
) -> tuple[list[NDArray[np.float64]], list[list[tuple[int, float]]], list[list[int]], int]:
    """Minimum-cost quad+triangle bridge for odd-sum counts when `all_quad=False`."""
    n_orig = len(pos_f64)
    na, nb = len(loop_a), len(loop_b)
    best_shift = min(
        range(nb),
        key=lambda shift: sum(
            float(np.sum((pos_f64[loop_a[k]] - pos_f64[loop_b[(round(k * nb / na) + shift) % nb]]) ** 2))
            for k in range(na)
        ),
    )
    aligned_b = list(loop_b[best_shift:]) + list(loop_b[:best_shift])

    new_positions: list[NDArray[np.float64]] = []
    new_sources: list[list[tuple[int, float]]] = []
    rings: list[list[int]] = [list(loop_a)]
    for r in range(1, rows):
        alpha = r / rows
        ring: list[int] = []
        for k in range(na):
            b_terms = [(idx, alpha * w) for idx, w in _sample_poly_index(aligned_b, k * nb / na)]
            srcs = _merge_sources([(loop_a[k], 1.0 - alpha), *b_terms], {})
            p = sum((w * pos_f64[i] for i, w in srcs), np.zeros(3, dtype=np.float64))
            ring.append(n_orig + len(new_positions))
            new_positions.append(p)
            new_sources.append(srcs)
        rings.append(ring)

    faces = [
        [rings[r][(k + 1) % na], rings[r][k], rings[r + 1][k], rings[r + 1][(k + 1) % na]]
        for r in range(rows - 1)
        for k in range(na)
    ]
    all_pos = np.vstack([pos_f64, *new_positions]) if new_positions else pos_f64
    faces.extend(_dp_stitch_rings(all_pos, rings[-1], aligned_b))
    return new_positions, new_sources, faces, rows


def _relax_interior_vertices(
    pos_orig: NDArray[np.float64],
    new_positions: list[NDArray[np.float64]],
    bridge_faces: Sequence[Sequence[int]],
) -> NDArray[np.float64]:
    """Run gentle umbrella Laplacian fairing strictly on new interior bridge vertices (rims pinned)."""
    n_orig = len(pos_orig)
    n_new = len(new_positions)
    if n_new == 0:
        return np.empty((0, 3), dtype=np.float64)
    adj = mesh_topology.polygon_adjacency(bridge_faces)
    all_pos = np.vstack([pos_orig, np.stack(new_positions, axis=0)])
    for _ in range(_FAIR_ITERS):
        updated = all_pos[n_orig:].copy()
        for k in range(n_new):
            nbrs = adj[n_orig + k]
            if nbrs:
                mean_p = all_pos[list(nbrs)].mean(axis=0)
                updated[k] = (1.0 - _FAIR_DAMP) * all_pos[n_orig + k] + _FAIR_DAMP * mean_p
        all_pos[n_orig:] = updated
    return all_pos[n_orig:]


def _check_strip(tables: MeshTables, positions: NDArray[Any], faces: Sequence[Sequence[int]]) -> None:
    old = mesh_topology.polygon_faces(tables.corner, tables.face)
    existing = mesh_topology.combined_edge_dirs(old)
    for edge, added in mesh_topology.combined_edge_dirs(faces).items():
        incident = [*existing.get(edge, ()), *added]
        if len(incident) != mesh_topology.MANIFOLD_EDGE_FACES or incident[0] == incident[1]:
            message = f"bridge would create a non-manifold edge at point rows {edge}. Choose disjoint facing rims"
            raise ValueError(message)
    triangles = [(face[0], face[k], face[k + 1]) for face in faces for k in range(1, len(face) - 1)]
    a, b, c = positions[np.asarray(triangles)].astype(np.float64).transpose(1, 0, 2)
    u, v = b - a, c - a
    areas = np.linalg.norm(np.cross(u, v), axis=1)
    if np.any(areas <= _EPS * np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)):
        message = "bridge would create a zero-area triangle. Separate the rims or weld coincident points"
        raise ValueError(message)


def bridge_loops_tables(
    tables_a: MeshTables,
    tables_b: MeshTables | None,
    opts: BridgeOptions,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Connect two open boundary loops on one or two polygon meshes with a manifold quad/polygon strip."""
    _validate_options(opts)
    resolve_a, resolve_b = opts.explicit_loops

    warnings: list[str] = []
    if tables_b is None:
        base_tables = tables_a
        faces = mesh_topology.polygon_faces(base_tables.corner, base_tables.face)
        loop_a, loop_b = _select_single_mesh_loops(base_tables, faces, resolve_a, resolve_b)
    else:
        loop_a, raw_loop_b = _select_two_mesh_loops(tables_a, tables_b, resolve_a, resolve_b)
        base_tables, offset_b, combine_warns = bridge_attrs.combine_unwelded(tables_a, tables_b, opts.remap_skin_joints)
        warnings.extend(combine_warns)
        loop_b = [row + offset_b for row in raw_loop_b]

    n_a, n_b = len(loop_a), len(loop_b)
    if opts.all_quad and (n_a + n_b) % 2 != 0:
        diff = abs(n_a - n_b)
        message = (
            f"all_quad bridge_loops requires an even sum of loop edge counts, got {n_a} and {n_b} "
            f"(difference {diff}, sum {n_a + n_b} is odd); add or remove 1 edge with topology.resample or "
            "topology.ring_insert, or pass all_quad=False"
        )
        raise ValueError(message)

    pos_f64 = np.asarray(base_tables.point["position"], dtype=np.float64)
    if set(map(tuple, pos_f64[loop_a])).intersection(map(tuple, pos_f64[loop_b])):
        message = "bridge rims contain coincident points. Use mesh.stitch_seam with mode='weld' or separate the rims"
        raise ValueError(message)
    if opts.all_quad or (n_a + n_b) % 2 == 0:
        raw_new_pos, new_sources, bridge_faces, actual_rows = _build_all_quad_bridge(pos_f64, loop_a, loop_b, opts.rows)
    else:
        raw_new_pos, new_sources, bridge_faces, actual_rows = _build_dp_bridge(pos_f64, loop_a, loop_b, opts.rows)

    new_pos = _relax_interior_vertices(pos_f64, raw_new_pos, bridge_faces)
    point, new_point_ids = bridge_attrs.bridge_point_columns(base_tables, new_pos, new_sources)
    uvs: dict[str, NDArray[Any]] = {}
    if "uv" in base_tables.corner:
        bridge_faces, uvs["uv"] = bridge_uvs(base_tables, point["position"], bridge_faces)
    _check_strip(base_tables, point["position"], bridge_faces)
    others, unjoined = other_uvs(base_tables, point["position"], bridge_faces)
    warnings.extend(
        f"the cuts of corner[{name!r}] do not meet across this bridge, so it is averaged from the rims there; "
        f"add a row (rows={opts.rows + 1}) or unwrap it again"
        for name in unjoined
    )
    corner = bridge_attrs.bridge_corner_columns(base_tables, point, bridge_faces, uvs | others, new_sources)
    face, new_face_ids = bridge_attrs.bridge_face_columns(base_tables, bridge_faces, set(loop_a))

    quad_count = sum(1 for f in bridge_faces if len(f) == _QUAD)
    tri_count = sum(1 for f in bridge_faces if len(f) == _TRI)
    out_tables = {
        "point": point,
        "corner": corner,
        "face": face,
        "edge": dict(base_tables.edge),
        "whole": dict(base_tables.whole),
    }
    report: dict[str, Any] = {
        "counts": [n_a, n_b],
        "rows": actual_rows,
        "all_quad": opts.all_quad,
        "added_points": len(new_point_ids),
        "added_faces": len(new_face_ids),
        "quad_count": quad_count,
        "tri_count": tri_count,
        "bridge_point_ids": new_point_ids,
        "bridge_face_ids": new_face_ids,
        "warnings": warnings,
    }
    return out_tables, report
