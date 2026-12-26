"""Geometric helper placement from clustered skinning residuals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.skin.fitting import lbs_vertex_errors

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

SYMMETRY_AXES: dict[str, int] = {"x": 0, "y": 1, "z": 2}

_SEP_BBOX_FRACTION = 0.2
_MIN_SEP_M = 1e-4
_MIDLINE_BBOX_FRACTION = 0.01
_MIDLINE_MIN_M = 0.005
_SAME_FOLDED_TOL = 1e-4
_PAIR_SIZE = 2


@dataclass(frozen=True, slots=True)
class HelperProposal:
    """Proposed helper joint location, dominant parent, and error statistics."""

    name: str
    parent: str
    pivot: tuple[float, float, float]
    peak_error_m: float
    vertex_count: int


@dataclass(frozen=True, slots=True)
class HelperClusterInputs:
    """Pure-array mesh, skinning, skeleton, and sample inputs for geometric helper proposal."""

    rest_pos: NDArray[np.float64]
    skin_joint: NDArray[np.uint16]
    skin_weight: NDArray[np.float32]
    joint_names: tuple[str, ...]
    sample_names: tuple[str, ...]
    frames_mats: NDArray[np.float64]
    frames_pos: NDArray[np.float64]
    edges: tuple[NDArray[np.intp], NDArray[np.intp]]
    region_mask: NDArray[np.bool_] | None


@dataclass(frozen=True, slots=True)
class _EmitState:
    rest_pos: NDArray[np.float64]
    skin_joint: NDArray[np.uint16]
    skin_weight: NDArray[np.float32]
    joint_names: tuple[str, ...]
    vertex_error: NDArray[np.float64]
    edges: tuple[NDArray[np.intp], NDArray[np.intp]]
    sym_axis: int | None
    midline_tol: float
    taken: set[str]
    counters: dict[str, int]


def _high_components(
    n_pts: int, high: NDArray[np.intp], edges: tuple[NDArray[np.intp], NDArray[np.intp]]
) -> list[list[int]]:
    edge_u, edge_v = edges
    if len(edge_u) == 0 or len(high) == 0:
        return []
    local_of = np.full(n_pts, -1, dtype=np.intp)
    local_of[high] = np.arange(len(high), dtype=np.intp)
    lu, lv = local_of[edge_u], local_of[edge_v]
    keep = (lu >= 0) & (lv >= 0)
    adj: list[list[int]] = [[] for _ in range(len(high))]
    for a, b in zip(lu[keep].tolist(), lv[keep].tolist(), strict=True):
        adj[a].append(b)
        adj[b].append(a)
    visited = np.zeros(len(high), dtype=bool)
    comps: list[list[int]] = []
    for start in range(len(high)):
        if visited[start]:
            continue
        stack, comp = [start], []
        visited[start] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        comps.append(comp)
    return comps


def _weighted_centroid(positions: NDArray[np.float64], errors: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.average(positions, axis=0, weights=errors**2), dtype=np.float64)


def _seed_clusters(
    p_work: NDArray[np.float64],
    e_high: NDArray[np.float64],
    comps: Sequence[Sequence[int]],
    *,
    max_seeds: int,
    min_sep: float,
) -> NDArray[np.float64]:
    seeds: list[NDArray[np.float64]] = []
    if comps:
        ranked = sorted(comps, key=lambda comp: float(e_high[list(comp)].max()), reverse=True)
        for comp in ranked:
            if len(seeds) >= max_seeds:
                break
            idx = np.asarray(comp, dtype=np.intp)
            center = _weighted_centroid(p_work[idx], e_high[idx])
            if not seeds or float(np.min(np.linalg.norm(np.stack(seeds, axis=0) - center, axis=1))) > _SAME_FOLDED_TOL:
                seeds.append(center)
    else:
        seeds.append(p_work[int(np.argmax(e_high))].copy())
    while len(seeds) < max_seeds:
        d_min = np.min(np.linalg.norm(p_work[:, None, :] - np.stack(seeds, axis=0)[None, :, :], axis=2), axis=1)
        eligible = np.flatnonzero(d_min >= min_sep)
        if len(eligible) == 0:
            break
        seeds.append(p_work[int(eligible[int(np.argmax(d_min[eligible] * e_high[eligible]))])].copy())
    return np.stack(seeds, axis=0)


def _dominant_parent(state: _EmitState, verts: NDArray[np.intp]) -> str:
    scores = np.zeros(len(state.joint_names), dtype=np.float64)
    v_w = (state.vertex_error[verts] ** 2)[:, None] * state.skin_weight[verts].astype(np.float64)
    np.add.at(scores, state.skin_joint[verts], v_w)
    return state.joint_names[int(np.argmax(scores))]


def _strip_side_suffix(name: str) -> str:
    return name[:-2] if name.endswith((".L", ".R")) else name


def _helper_names(state: _EmitState, base: str, *suffixes: str) -> tuple[str, ...]:
    k = state.counters.get(base, 0)
    while True:
        names = tuple(f"helper.{base}.{k}{suffix}" for suffix in suffixes)
        if state.taken.isdisjoint(names):
            state.counters[base] = k + 1
            state.taken.update(names)
            return names
        k += 1


def _make_proposal(state: _EmitState, verts: NDArray[np.intp], pivot: NDArray[np.float64], name: str) -> HelperProposal:
    return HelperProposal(
        name=name,
        parent=_dominant_parent(state, verts),
        pivot=(float(pivot[0]), float(pivot[1]), float(pivot[2])),
        peak_error_m=float(state.vertex_error[verts].max()),
        vertex_count=len(verts),
    )


def _cluster_crosses_plane(state: _EmitState, verts: NDArray[np.intp], sym_axis: int) -> bool:
    if float(np.min(np.abs(state.rest_pos[verts, sym_axis]))) <= state.midline_tol:
        return True
    edge_u, edge_v = state.edges
    if len(edge_u) == 0:
        return False
    in_cluster = np.zeros(len(state.rest_pos), dtype=bool)
    in_cluster[verts] = True
    both = in_cluster[edge_u] & in_cluster[edge_v]
    if not bool(both.any()):
        return False
    return bool((state.rest_pos[edge_u[both], sym_axis] * state.rest_pos[edge_v[both], sym_axis] <= 0.0).any())


def _emit_cluster_proposals(state: _EmitState, verts: NDArray[np.intp], remaining: int) -> list[HelperProposal]:
    pos, err = state.rest_pos[verts], state.vertex_error[verts]
    if state.sym_axis is None:
        name = _helper_names(state, _dominant_parent(state, verts), "")[0]
        return [_make_proposal(state, verts, _weighted_centroid(pos, err), name)]
    ax = state.sym_axis
    c_raw = _weighted_centroid(pos, err)
    folded = pos.copy()
    folded[:, ax] = np.abs(folded[:, ax])
    c_fold = _weighted_centroid(folded, err)
    is_midline = float(c_fold[ax]) <= state.midline_tol or (
        abs(float(c_raw[ax])) <= state.midline_tol and _cluster_crosses_plane(state, verts, ax)
    )
    if is_midline:
        pivot = c_raw.copy()
        if bool((pos[:, ax] > 0.0).any()) and bool((pos[:, ax] < 0.0).any()):
            pivot[ax] = 0.0
        return [_make_proposal(state, verts, pivot, _helper_names(state, _dominant_parent(state, verts), "")[0])]
    pos_verts, neg_verts = verts[pos[:, ax] > 0.0], verts[pos[:, ax] <= 0.0]
    if len(pos_verts) > 0 and len(neg_verts) > 0 and remaining >= _PAIR_SIZE:
        left_name, right_name = _helper_names(state, _strip_side_suffix(_dominant_parent(state, pos_verts)), ".L", ".R")
        c_neg = c_fold.copy()
        c_neg[ax] = -c_neg[ax]
        return [
            _make_proposal(state, pos_verts, c_fold, left_name),
            _make_proposal(state, neg_verts, c_neg, right_name),
        ]
    pick_pos = len(neg_verts) == 0 or (
        len(pos_verts) > 0 and float(state.vertex_error[pos_verts].max()) >= float(state.vertex_error[neg_verts].max())
    )
    chosen = pos_verts if pick_pos else neg_verts
    pivot = _weighted_centroid(state.rest_pos[chosen], state.vertex_error[chosen])
    side = "L" if float(pivot[ax]) > 0.0 else "R"
    name = _helper_names(state, _strip_side_suffix(_dominant_parent(state, chosen)), f".{side}")[0]
    return [_make_proposal(state, chosen, pivot, name)]


def propose_helper_clusters(
    inputs: HelperClusterInputs,
    *,
    max_helpers: int,
    min_error_m: float,
    symmetry_axis: str | None,
) -> tuple[list[HelperProposal], dict[str, Any]]:
    """Evaluate LBS error across samples and cluster peaks into parented helper joint proposals."""
    sym_axis = None if symmetry_axis is None else SYMMETRY_AXES[symmetry_axis]
    skin = (inputs.skin_joint, inputs.skin_weight)
    errs = np.stack(
        [
            lbs_vertex_errors(inputs.rest_pos, skin, matrices, positions)
            for matrices, positions in zip(inputs.frames_mats, inputs.frames_pos, strict=True)
        ]
    )
    if inputs.region_mask is not None:
        errs = np.where(inputs.region_mask[None, :], errs, 0.0)
    per_sample_max = {
        name: float(errs[k].max()) if errs.shape[1] else 0.0 for k, name in enumerate(inputs.sample_names)
    }
    vertex_error = errs.max(axis=0)
    high = np.flatnonzero(vertex_error > min_error_m)
    summary: dict[str, Any] = {
        "max_error_m": float(vertex_error.max()) if len(vertex_error) else 0.0,
        "vertices_over_threshold": len(high),
        "per_sample_max_error_m": per_sample_max,
    }
    if len(high) == 0:
        return [], summary
    bbox_diag = float(np.linalg.norm(np.ptp(inputs.rest_pos, axis=0)))
    p_work = inputs.rest_pos[high].copy()
    if sym_axis is not None:
        p_work[:, sym_axis] = np.abs(p_work[:, sym_axis])
    comps = _high_components(len(inputs.rest_pos), high, inputs.edges)
    seeds = _seed_clusters(
        p_work,
        vertex_error[high],
        comps,
        max_seeds=max_helpers,
        min_sep=max(_SEP_BBOX_FRACTION * bbox_diag, _MIN_SEP_M),
    )
    assign = np.argmin(np.linalg.norm(p_work[:, None, :] - seeds[None, :, :], axis=2), axis=1)
    clusters = [high[assign == s] for s in range(len(seeds)) if bool((assign == s).any())]
    clusters.sort(key=lambda verts: float(vertex_error[verts].max()), reverse=True)
    state = _EmitState(
        inputs.rest_pos,
        inputs.skin_joint,
        inputs.skin_weight,
        inputs.joint_names,
        vertex_error,
        inputs.edges,
        sym_axis,
        max(_MIDLINE_BBOX_FRACTION * bbox_diag, _MIDLINE_MIN_M),
        set(inputs.joint_names),
        {},
    )
    proposals: list[HelperProposal] = []
    for verts in clusters:
        if (remaining := max_helpers - len(proposals)) <= 0:
            break
        proposals.extend(_emit_cluster_proposals(state, verts, remaining))
    return proposals, summary
