"""Pure-array band-restricted normal and skin-weight synchronization for seam stitching."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import normals
from kata.kernels.mesh import seam_curve as mesh_seam_curve
from kata.kernels.mesh import seam_sync as mesh_seam_sync
from kata.kernels.mesh.seam_topology import (
    SeamTopology,
    build_seam_topology,
    seam_authored_normals,
    seam_smooth_normals,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.seam import SeamMesh
    from kata.kernels.mesh.seam_curve import Stencil
    from kata.kernels.mesh.seam_sync import RingBand


def merge_change_dicts(
    base: dict[str, dict[str, Any]],
    extra: Mapping[str, Mapping[str, Any]],
) -> None:
    """Merge per-element attribute change dictionaries into `base` in place."""
    for level, cols in extra.items():
        if cols:
            base.setdefault(level, {}).update(cols)


def _combine_seam_normals(
    host_n: NDArray[np.float64],
    part_n: NDArray[np.float64],
    normal_mode: str,
) -> NDArray[np.float64]:
    if normal_mode == "host":
        return host_n
    if normal_mode == "part":
        return part_n
    out, valid = normals.safe_normalize(host_n + part_n)
    out[~valid] = host_n[~valid]
    return out


def _geom_vnorm(mesh: SeamMesh, pos: NDArray[np.float64], topo: SeamTopology) -> NDArray[np.float64]:
    return seam_smooth_normals(pos, mesh.corner["point"], mesh.face["size"], topo.first)


def _corner_vnorm(
    mesh: SeamMesh,
    channel: NDArray[Any],
    fallback: NDArray[np.float64],
    topo: SeamTopology,
) -> NDArray[np.float64]:
    return seam_authored_normals(
        np.asarray(channel, dtype=np.float64), mesh.corner["point"], topo.first, fallback=fallback
    )


def _sync_optional_normal_channels(  # noqa: PLR0913
    meshes: tuple[SeamMesh, SeamMesh],
    topos: tuple[SeamTopology, SeamTopology],
    geom_pair: tuple[NDArray[np.float64], NDArray[np.float64]],
    base_cn: tuple[NDArray[np.float32], NDArray[np.float32]],
    bands: tuple[RingBand, RingBand],
    *,
    normal_mode: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    host, part = meshes
    topo_h, topo_p = topos
    geom_h, geom_p = geom_pair
    base_cn_h, base_cn_p = base_cn
    band_h, band_p = bands
    h_up: dict[str, dict[str, Any]] = {"corner": {}, "point": {}}
    p_up: dict[str, dict[str, Any]] = {"corner": {}, "point": {}}

    if "shading_normal" in host.corner or "shading_normal" in part.corner:
        sh_h = (
            np.asarray(host.corner["shading_normal"], dtype=np.float32)
            if "shading_normal" in host.corner
            else base_cn_h
        )
        sh_p = (
            np.asarray(part.corner["shading_normal"], dtype=np.float32)
            if "shading_normal" in part.corner
            else base_cn_p
        )
        vn_h = _corner_vnorm(host, sh_h, geom_h, topo_h)
        vn_p = _corner_vnorm(part, sh_p, geom_p, topo_p)
        ref_sh = _combine_seam_normals(vn_h[band_h.seam_rows], vn_p[band_p.seam_rows], normal_mode)
        if normal_mode != "host" or "shading_normal" not in host.corner:
            h_up["corner"]["shading_normal"] = (
                sh_h
                if normal_mode == "host"
                else mesh_seam_sync.sync_corner_normal_channel(
                    sh_h, host.corner["point"], len(geom_h), ref_sh, band_h, first=topo_h.first
                )
            )
        if normal_mode != "part" or "shading_normal" not in part.corner:
            p_up["corner"]["shading_normal"] = (
                sh_p
                if normal_mode == "part"
                else mesh_seam_sync.sync_corner_normal_channel(
                    sh_p, part.corner["point"], len(geom_p), ref_sh, band_p, first=topo_p.first
                )
            )

    if "outline_normal" in host.point or "outline_normal" in part.point:
        ol_h = (
            np.asarray(host.point["outline_normal"], dtype=np.float32)
            if "outline_normal" in host.point
            else geom_h.astype(np.float32)
        )
        ol_p = (
            np.asarray(part.point["outline_normal"], dtype=np.float32)
            if "outline_normal" in part.point
            else geom_p.astype(np.float32)
        )
        ref_ol = _combine_seam_normals(
            mesh_seam_sync.normalize_rows(ol_h.astype(np.float64))[band_h.seam_rows],
            mesh_seam_sync.normalize_rows(ol_p.astype(np.float64))[band_p.seam_rows],
            normal_mode,
        )
        if normal_mode != "host" or "outline_normal" not in host.point:
            h_up["point"]["outline_normal"] = (
                ol_h
                if normal_mode == "host"
                else mesh_seam_sync.sync_point_normal_channel(ol_h, ref_ol, band_h, topo=topo_h)
            )
        if normal_mode != "part" or "outline_normal" not in part.point:
            p_up["point"]["outline_normal"] = (
                ol_p
                if normal_mode == "part"
                else mesh_seam_sync.sync_point_normal_channel(ol_p, ref_ol, band_p, topo=topo_p)
            )

    return h_up, p_up


def sync_normals_1to1(  # noqa: PLR0913
    host: SeamMesh,
    part: SeamMesh,
    pos_pair: tuple[NDArray[np.float64], NDArray[np.float64]],
    bands: tuple[RingBand, RingBand],
    normal_mode: str,
    *,
    topos: tuple[SeamTopology, SeamTopology] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], float, float]:
    """Unify `normal`, optional `shading_normal`, and optional `outline_normal` strictly within `bands`."""
    pos_h, pos_p = pos_pair
    band_h, band_p = bands
    topo_h, topo_p = topos if topos is not None else (build_seam_topology(host), build_seam_topology(part))
    geom_h, geom_p = _geom_vnorm(host, pos_h, topo_h), _geom_vnorm(part, pos_p, topo_p)
    base_cn_h = (
        np.asarray(host.corner["normal"], dtype=np.float32)
        if "normal" in host.corner
        else geom_h[host.corner["point"]].astype(np.float32)
    )
    base_cn_p = (
        np.asarray(part.corner["normal"], dtype=np.float32)
        if "normal" in part.corner
        else geom_p[part.corner["point"]].astype(np.float32)
    )
    vn_h = _corner_vnorm(host, base_cn_h, geom_h, topo_h)
    vn_p = _corner_vnorm(part, base_cn_p, geom_p, topo_p)
    angle_before = mesh_seam_sync.max_normal_angle_deg(vn_h[band_h.seam_rows], vn_p, band_p.seam_rows)

    ref_n = _combine_seam_normals(vn_h[band_h.seam_rows], vn_p[band_p.seam_rows], normal_mode)
    host_changes: dict[str, dict[str, Any]] = {"corner": {}, "point": {}}
    part_changes: dict[str, dict[str, Any]] = {"corner": {}, "point": {}}

    cn_h = (
        base_cn_h
        if normal_mode == "host"
        else mesh_seam_sync.sync_corner_normal_channel(
            base_cn_h, host.corner["point"], len(pos_h), ref_n, band_h, first=topo_h.first
        )
    )
    if normal_mode != "host" or "normal" not in host.corner:
        host_changes["corner"]["normal"] = cn_h

    cn_p = (
        base_cn_p
        if normal_mode == "part"
        else mesh_seam_sync.sync_corner_normal_channel(
            base_cn_p, part.corner["point"], len(pos_p), ref_n, band_p, first=topo_p.first
        )
    )
    if normal_mode != "part" or "normal" not in part.corner:
        part_changes["corner"]["normal"] = cn_p

    vn_h_after = _corner_vnorm(host, cn_h, geom_h, topo_h)
    vn_p_after = _corner_vnorm(part, cn_p, geom_p, topo_p)
    angle_after = mesh_seam_sync.max_normal_angle_deg(vn_h_after[band_h.seam_rows], vn_p_after, band_p.seam_rows)

    opt_h, opt_p = _sync_optional_normal_channels(
        (host, part), (topo_h, topo_p), (geom_h, geom_p), (base_cn_h, base_cn_p), bands, normal_mode=normal_mode
    )
    merge_change_dicts(host_changes, opt_h)
    merge_change_dicts(part_changes, opt_p)
    return (
        {k: v for k, v in host_changes.items() if v},
        {k: v for k, v in part_changes.items() if v},
        angle_before,
        angle_after,
    )


def sync_normals_stenciled(  # noqa: PLR0913
    source: SeamMesh,
    target: SeamMesh,
    pos_pair: tuple[NDArray[np.float64], NDArray[np.float64]],
    stencils: Sequence[Stencil],
    band_t: RingBand,
    *,
    topos: tuple[SeamTopology, SeamTopology] | None = None,
) -> tuple[dict[str, dict[str, Any]], float, float]:
    """Adopt stencil-evaluated source normals onto `target` strictly inside `band_t`."""
    pos_s, pos_t = pos_pair
    topo_s, topo_t = topos if topos is not None else (build_seam_topology(source), build_seam_topology(target))
    geom_s, geom_t = _geom_vnorm(source, pos_s, topo_s), _geom_vnorm(target, pos_t, topo_t)
    base_cn_s = (
        np.asarray(source.corner["normal"], dtype=np.float32)
        if "normal" in source.corner
        else geom_s[source.corner["point"]].astype(np.float32)
    )
    base_cn_t = (
        np.asarray(target.corner["normal"], dtype=np.float32)
        if "normal" in target.corner
        else geom_t[target.corner["point"]].astype(np.float32)
    )
    vn_s = _corner_vnorm(source, base_cn_s, geom_s, topo_s)
    vn_t = _corner_vnorm(target, base_cn_t, geom_t, topo_t)
    ref_n = mesh_seam_curve.eval_unit_stencils(vn_s, stencils)
    angle_before = mesh_seam_sync.max_normal_angle_deg(ref_n, vn_t, band_t.seam_rows)

    cn_t = mesh_seam_sync.sync_corner_normal_channel(
        base_cn_t, target.corner["point"], len(pos_t), ref_n, band_t, first=topo_t.first
    )
    vn_t_after = _corner_vnorm(target, cn_t, geom_t, topo_t)
    angle_after = mesh_seam_sync.max_normal_angle_deg(ref_n, vn_t_after, band_t.seam_rows)

    changes: dict[str, dict[str, Any]] = {"corner": {"normal": cn_t}, "point": {}}
    if "shading_normal" in source.corner or "shading_normal" in target.corner:
        sh_s = (
            _corner_vnorm(source, source.corner["shading_normal"], geom_s, topo_s)
            if "shading_normal" in source.corner
            else vn_s
        )
        base_sh_t = (
            np.asarray(target.corner["shading_normal"], dtype=np.float32)
            if "shading_normal" in target.corner
            else base_cn_t
        )
        changes["corner"]["shading_normal"] = mesh_seam_sync.sync_corner_normal_channel(
            base_sh_t,
            target.corner["point"],
            len(pos_t),
            mesh_seam_curve.eval_unit_stencils(sh_s, stencils),
            band_t,
            first=topo_t.first,
        )
    if "outline_normal" in source.point or "outline_normal" in target.point:
        ol_s = (
            mesh_seam_sync.normalize_rows(np.asarray(source.point["outline_normal"], dtype=np.float64))
            if "outline_normal" in source.point
            else vn_s
        )
        base_ol_t = (
            np.asarray(target.point["outline_normal"], dtype=np.float32)
            if "outline_normal" in target.point
            else geom_t.astype(np.float32)
        )
        changes["point"]["outline_normal"] = mesh_seam_sync.sync_point_normal_channel(
            base_ol_t, mesh_seam_curve.eval_unit_stencils(ol_s, stencils), band_t, topo=topo_t
        )
    return {k: v for k, v in changes.items() if v}, angle_before, angle_after


def _as_2d_skin(mesh: SeamMesh) -> tuple[NDArray[np.uint16], NDArray[np.float32], bool]:
    j = np.asarray(mesh.point["skin_joint"], dtype=np.uint16)
    w = np.asarray(mesh.point["skin_weight"], dtype=np.float32)
    was_1d = j.ndim == 1
    return (j[:, None].copy() if was_1d else j.copy()), (w[:, None].copy() if was_1d else w.copy()), was_1d


def _pad_skin(
    j: NDArray[np.uint16], w: NDArray[np.float32], width: int
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    pad = width - j.shape[1]
    if pad <= 0:
        return j, w
    return (
        np.pad(j, ((0, 0), (0, pad)), mode="constant", constant_values=0),
        np.pad(w, ((0, 0), (0, pad)), mode="constant", constant_values=0.0),
    )


def _unify_palettes(
    host: SeamMesh,
    part: SeamMesh,
    part_j: NDArray[np.uint16],
    part_w: NDArray[np.float32],
) -> tuple[tuple[str, ...] | None, NDArray[np.uint16]]:
    h_has, p_has = "joints" in host.whole, "joints" in part.whole
    if h_has != p_has:
        message = "skin synchronization requires both host and part to define whole['joints'], or neither"
        raise ValueError(message)
    if not h_has:
        return None, part_j
    unified = [str(name) for name in host.whole["joints"]]
    index = {name: i for i, name in enumerate(unified)}
    part_names = [str(name) for name in part.whole["joints"]]
    lut = np.zeros(len(part_names), dtype=np.uint16)
    for local_i, name in enumerate(part_names):
        if name not in index:
            index[name] = len(unified)
            unified.append(name)
        lut[local_i] = index[name]
    weighted = part_w > 0.0
    if bool(((part_j >= len(part_names)) & weighted).any()):
        message = f"part skin_joint index out of range for {len(part_names)} joints"
        raise ValueError(message)
    remapped = np.where(weighted, lut[np.minimum(part_j, max(len(part_names) - 1, 0))], np.uint16(0)).astype(np.uint16)
    return tuple(unified), remapped


def _seam_skin_targets(
    host_pair: tuple[NDArray[np.uint16], NDArray[np.float32]],
    part_pair: tuple[NDArray[np.uint16], NDArray[np.float32]],
    bands: tuple[RingBand, RingBand],
    skin_mode: str,
) -> list[dict[int, float]]:
    host_j, host_w = host_pair
    part_j, part_w = part_pair
    band_h, band_p = bands
    targets: list[dict[int, float]] = []
    for rh, rp in zip(band_h.seam_rows, band_p.seam_rows, strict=True):
        mh = mesh_seam_sync.row_skin_dict(host_j, host_w, rh)
        mp = mesh_seam_sync.row_skin_dict(part_j, part_w, rp)
        if skin_mode == "host":
            targets.append(mh)
        elif skin_mode == "part":
            targets.append(mp)
        else:
            targets.append({j: 0.5 * mh.get(j, 0.0) + 0.5 * mp.get(j, 0.0) for j in mh.keys() | mp.keys()})
    return targets


def _apply_seam_skin_rows(  # noqa: PLR0913
    host_pair: tuple[NDArray[np.uint16], NDArray[np.float32]],
    part_pair: tuple[NDArray[np.uint16], NDArray[np.float32]],
    bands: tuple[RingBand, RingBand],
    targets: Sequence[dict[int, float]],
    skin_mode: str,
    *,
    topos: tuple[SeamTopology, SeamTopology],
) -> tuple[dict[int, dict[int, float]], dict[int, dict[int, float]]]:
    host_j, host_w = host_pair
    part_j, part_w = part_pair
    band_h, band_p = bands
    topo_h, topo_p = topos
    width = int(host_j.shape[1])
    deltas_h: dict[int, dict[int, float]] = {}
    deltas_p: dict[int, dict[int, float]] = {}
    for rh, rp, active in zip(band_h.seam_rows, band_p.seam_rows, targets, strict=True):
        if skin_mode == "host":
            j_arr, w_arr = host_j[rh].copy(), host_w[rh].copy()
            packed_map = mesh_seam_sync.row_skin_dict(host_j, host_w, rh)
        elif skin_mode == "part":
            j_arr, w_arr = part_j[rp].copy(), part_w[rp].copy()
            packed_map = mesh_seam_sync.row_skin_dict(part_j, part_w, rp)
        else:
            j_list, w_list = mesh_seam_sync.pack_skin_dict(active, width)
            if sum(w_list) <= 0.0:
                continue
            j_arr, w_arr = np.asarray(j_list, dtype=np.uint16), np.asarray(w_list, dtype=np.float32)
            packed_map = {j: w for j, w in zip(j_list, w_list, strict=True) if w > 0.0}
        if skin_mode != "host":
            old_h = mesh_seam_sync.row_skin_dict(host_j, host_w, rh)
            deltas_h[rh] = {j: packed_map.get(j, 0.0) - old_h.get(j, 0.0) for j in packed_map.keys() | old_h.keys()}
            for m in topo_h.group(rh):
                host_j[m], host_w[m] = j_arr, w_arr
        if skin_mode != "part":
            old_p = mesh_seam_sync.row_skin_dict(part_j, part_w, rp)
            deltas_p[rp] = {j: packed_map.get(j, 0.0) - old_p.get(j, 0.0) for j in packed_map.keys() | old_p.keys()}
            for m in topo_p.group(rp):
                part_j[m], part_w[m] = j_arr, w_arr
    return deltas_h, deltas_p


def sync_skin_1to1(
    host: SeamMesh,
    part: SeamMesh,
    bands: tuple[RingBand, RingBand],
    skin_mode: str,
    topos: tuple[SeamTopology, SeamTopology] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], bool, list[str]]:
    """Synchronize normalized `(skin_joint, skin_weight)` rows across 1:1 seam boundaries with unified joint palette."""
    has_h = "skin_joint" in host.point and "skin_weight" in host.point
    has_p = "skin_joint" in part.point and "skin_weight" in part.point
    if not has_h and not has_p:
        return {}, {}, False, []
    if has_h != has_p:
        present, missing = ("host", "part") if has_h else ("part", "host")
        warn = f"only {present} is skinned ({missing} has no skin_joint/skin_weight); seam skin weights were not synced"
        return {}, {}, False, [warn]

    band_h, band_p = bands
    topo_h, topo_p = topos if topos is not None else (build_seam_topology(host), build_seam_topology(part))
    host_j, host_w, h_1d = _as_2d_skin(host)
    part_j, part_w, p_1d = _as_2d_skin(part)
    unified_joints, part_j = _unify_palettes(host, part, part_j, part_w)
    targets = _seam_skin_targets((host_j, host_w), (part_j, part_w), bands, skin_mode)
    width = max(int(host_j.shape[1]), int(part_j.shape[1]), max((len(t) for t in targets), default=0), 1)
    host_j, host_w = _pad_skin(host_j, host_w, width)
    part_j, part_w = _pad_skin(part_j, part_w, width)
    deltas_h, deltas_p = _apply_seam_skin_rows(
        (host_j, host_w), (part_j, part_w), bands, targets, skin_mode, topos=(topo_h, topo_p)
    )
    if deltas_h:
        mesh_seam_sync.blend_skin_transition_rings(host_j, host_w, deltas_h, band_h, width, topo=topo_h)
    if deltas_p:
        mesh_seam_sync.blend_skin_transition_rings(part_j, part_w, deltas_p, band_p, width, topo=topo_p)

    host_changes: dict[str, dict[str, Any]] = {
        "point": {
            "skin_joint": host_j[:, 0] if h_1d and width == 1 else host_j,
            "skin_weight": host_w[:, 0] if h_1d and width == 1 else host_w,
        }
    }
    part_changes: dict[str, dict[str, Any]] = {
        "point": {
            "skin_joint": part_j[:, 0] if p_1d and width == 1 else part_j,
            "skin_weight": part_w[:, 0] if p_1d and width == 1 else part_w,
        }
    }
    if unified_joints is not None:
        host_changes["whole"] = {"joints": unified_joints}
        part_changes["whole"] = {"joints": unified_joints}
    return host_changes, part_changes, True, []
