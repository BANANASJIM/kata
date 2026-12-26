"""Tests for whole-character seam stitching (`mesh.stitch_seam`, `topology.bridge_loops`, `rig.attach_joints`)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, rig, skin, topology
from kata.core.value import Data, Geometry, Skeleton

if TYPE_CHECKING:
    from pathlib import Path


def _elliptical_tube(  # noqa: PLR0913
    segs: int,
    y_levels: list[float],
    rx: float = 0.06,
    rz: float = 0.04,
    *,
    phase_rad: float = 0.0,
    point_id_base: int = 100,
    face_id_base: int = 1000,
    with_uv: bool = False,
    flip_u: bool = False,
) -> Geometry:
    angles = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False) + phase_rad
    pts: list[list[float]] = []
    for y in y_levels:
        pts.extend([rx * math.cos(float(a)), y, rz * math.sin(float(a))] for a in angles)
    faces: list[list[int]] = []
    uvs: list[list[float]] = []
    n_rings = len(y_levels)
    for ring in range(n_rings - 1):
        v0 = ring / max(n_rings - 1, 1)
        v1 = (ring + 1) / max(n_rings - 1, 1)
        for s in range(segs):
            sn = (s + 1) % segs
            a = ring * segs + s
            b = ring * segs + sn
            c = (ring + 1) * segs + sn
            d = (ring + 1) * segs + s
            faces.append([a, d, c, b])
            if with_uv:
                u0 = s / segs
                u1 = (s + 1) / segs
                if flip_u:
                    u0, u1 = 1.0 - u0, 1.0 - u1
                uvs.extend([[u0, v0], [u0, v1], [u1, v1], [u1, v0]])
    geom = Geometry.polygons(
        np.asarray(pts, dtype=np.float32),
        faces,
        4,
        point_ids=list(range(point_id_base, point_id_base + len(pts))),
        face_ids=list(range(face_id_base, face_id_base + len(faces))),
    )
    if with_uv:
        geom = geom.replace(corner={"uv": np.asarray(uvs, dtype=np.float32)})
    return geom


def _make_similarity_matrix(
    axis: list[float],
    degrees: float,
    translation: list[float],
    scale: float = 1.0,
) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    kx, ky, kz = ax
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    rot = np.eye(3) + s * skew + (1.0 - c) * (skew @ skew)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = scale * rot
    mat[:3, 3] = np.asarray(translation, dtype=np.float64)
    return mat


def _apply_matrix_to_geom(geom: Geometry, mat: np.ndarray) -> Geometry:
    linear = mat[:3, :3]
    trans = mat[:3, 3]
    n_mat = np.linalg.inv(linear).T
    pt: dict[str, object] = {
        "position": (geom.point["position"].astype(np.float64) @ linear.T + trans).astype(np.float32)
    }
    if "rest" in geom.point:
        pt["rest"] = (geom.point["rest"].astype(np.float64) @ linear.T + trans).astype(np.float32)
    for k, v in geom.point.items():
        if k.startswith("morph/"):
            pt[k] = (v.astype(np.float64) @ linear.T).astype(np.float32)
    if "outline_normal" in geom.point:
        on = geom.point["outline_normal"].astype(np.float64) @ n_mat.T
        on /= np.linalg.norm(on, axis=1, keepdims=True)
        pt["outline_normal"] = on.astype(np.float32)
    cn: dict[str, object] = {}
    for k in ("normal", "shading_normal"):
        if k in geom.corner:
            arr = geom.corner[k].astype(np.float64) @ n_mat.T
            arr /= np.linalg.norm(arr, axis=1, keepdims=True)
            cn[k] = arr.astype(np.float32)
    return geom.replace(point=pt, corner=cn)


def _assert_outward_radial_winding(geom: Geometry, face_indices: list[int]) -> None:
    pos = geom.point["position"].astype(np.float64)
    corners = geom.corner["point"]
    sizes = geom.face["size"]
    starts = np.cumsum(sizes, dtype=np.intp) - sizes.astype(np.intp)
    for f_idx in face_indices:
        s = int(starts[f_idx])
        sz = int(sizes[f_idx])
        verts = corners[s : s + sz]
        p = pos[verts]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        centroid = p.mean(axis=0)
        radial = np.array([centroid[0], 0.0, centroid[2]], dtype=np.float64)
        assert float(np.dot(normal, radial)) > 0.0, f"face {f_idx} normal points inward"


@pytest.mark.parametrize(
    ("align_mode", "applied_scale"),
    [("rigid", 1.0), ("similarity", 1.25)],
)
def test_stitch_seam_weld_recovers_exact_transform_and_welds_manifold(
    align_mode: Literal["rigid", "similarity"],
    applied_scale: float,
) -> None:
    segs = 16
    host = _elliptical_tube(segs, [0.0, 0.1, 0.2, 0.3], point_id_base=100, face_id_base=1000)
    part_base = _elliptical_tube(segs, [0.3, 0.4, 0.5, 0.6], point_id_base=500, face_id_base=2000)
    morph_base = np.tile(np.array([0.01, 0.0, 0.0], dtype=np.float32), (len(part_base.point["position"]), 1))
    part_base = part_base.replace(point={"rest": part_base.point["position"].copy(), "morph/puff": morph_base})

    distort = _make_similarity_matrix([0.2, 1.0, -0.3], 32.0, [0.15, 0.22, -0.09], scale=applied_scale)
    part = _apply_matrix_to_geom(part_base, distort)
    expected_inv = np.linalg.inv(distort)

    out, report = mesh.stitch_seam(
        host,
        part,
        align=align_mode,
        mode="weld",
        balance=0.0,
        normal_mode="average",
        transition_rings=2,
    )
    assert set(out) == {"geometry"}
    welded = out["geometry"]
    fitted = np.asarray(report["transform"], dtype=np.float64)
    assert fitted.shape == (4, 4)
    np.testing.assert_allclose(fitted, expected_inv, atol=1e-4)
    assert report["scale"] == pytest.approx(1.0 / applied_scale, rel=1e-4)
    assert report["welded_points"] == segs
    assert report["max_gap_after_align_m"] < 1e-5
    assert report["max_gap_after_m"] < 1e-6
    assert report["max_normal_angle_after_deg"] < 1e-3

    topo = topology.cage_topology(welded)
    assert topo["valid"] is True
    assert topo["non_manifold_edges"] == []
    assert topo["flipped_faces"] == []
    assert topo["tri_count"] == 0
    assert topo["ngon_count"] == 0
    assert len(topo["loops"]) == 2
    assert len(welded.point["position"]) == len(host.point["position"]) + len(part.point["position"]) - segs
    assert set(host.point["id"].tolist()).issubset(set(welded.point["id"].tolist()))
    assert set(host.face["id"].tolist()).issubset(set(welded.face["id"].tolist()))

    part_mask = ~np.isin(welded.point["id"], host.point["id"])
    np.testing.assert_allclose(welded.point["morph/puff"][part_mask], morph_base[segs:], atol=1e-4)


def test_stitch_seam_keep_split_balance_and_interior_custom_shading_normal_bit_exact() -> None:
    segs = 12
    host = _elliptical_tube(segs, [0.0, 0.1, 0.2, 0.3, 0.4], point_id_base=100, face_id_base=1000)
    part = _elliptical_tube(segs, [0.41, 0.5, 0.6, 0.7, 0.8], point_id_base=500, face_id_base=2000)

    rng = np.random.default_rng(7)
    host_sh = rng.normal(size=(len(host.corner["point"]), 3)).astype(np.float32)
    host_sh /= np.linalg.norm(host_sh, axis=1, keepdims=True)
    part_sh = rng.normal(size=(len(part.corner["point"]), 3)).astype(np.float32)
    part_sh /= np.linalg.norm(part_sh, axis=1, keepdims=True)
    host_ol = rng.normal(size=(len(host.point["position"]), 3)).astype(np.float32)
    host_ol /= np.linalg.norm(host_ol, axis=1, keepdims=True)
    part_ol = rng.normal(size=(len(part.point["position"]), 3)).astype(np.float32)
    part_ol /= np.linalg.norm(part_ol, axis=1, keepdims=True)

    host = host.replace(point={"outline_normal": host_ol}, corner={"shading_normal": host_sh})
    part = part.replace(point={"outline_normal": part_ol}, corner={"shading_normal": part_sh})

    out, report = mesh.stitch_seam(
        host,
        part,
        align="none",
        mode="keep_split",
        balance=0.5,
        normal_mode="average",
        transition_rings=2,
    )
    assert set(out) == {"host", "part"}
    sh_host, sh_part = out["host"], out["part"]
    assert report["welded_points"] == 0
    assert report["max_gap_after_m"] < 1e-6
    assert report["max_normal_angle_after_deg"] < 1e-3

    host_seam = slice(4 * segs, 5 * segs)
    part_seam = slice(0, segs)
    np.testing.assert_allclose(sh_host.point["position"][host_seam, 1], 0.405, atol=1e-6)
    np.testing.assert_allclose(sh_part.point["position"][part_seam, 1], 0.405, atol=1e-6)

    host_outside_pts = set(range(2 * segs))
    part_outside_pts = set(range(3 * segs, 5 * segs))
    host_outside_corners = np.isin(host.corner["point"], list(host_outside_pts))
    part_outside_corners = np.isin(part.corner["point"], list(part_outside_pts))

    assert np.array_equal(sh_host.corner["shading_normal"][host_outside_corners], host_sh[host_outside_corners])
    assert np.array_equal(sh_part.corner["shading_normal"][part_outside_corners], part_sh[part_outside_corners])
    assert np.array_equal(sh_host.point["outline_normal"][: 2 * segs], host_ol[: 2 * segs])
    assert np.array_equal(sh_part.point["outline_normal"][3 * segs :], part_ol[3 * segs :])

    out_weld, _ = mesh.stitch_seam(
        host, part, align="none", mode="weld", balance=0.0, normal_mode="average", transition_rings=2
    )
    welded = out_weld["geometry"]
    n_hc = len(host.corner["point"])
    assert np.array_equal(welded.corner["shading_normal"][:n_hc][host_outside_corners], host_sh[host_outside_corners])
    assert np.array_equal(welded.corner["shading_normal"][n_hc:][part_outside_corners], part_sh[part_outside_corners])


def test_stitch_seam_uses_geometric_normals_for_missing_directions_only_in_band() -> None:
    segs = 8
    host = _elliptical_tube(segs, [0, 0.1, 0.2])
    part = _elliptical_tube(segs, [0.2, 0.3, 0.4], point_id_base=500)
    invalid = np.zeros((len(host.corner["point"]), 3), dtype=np.float32)
    out, _ = mesh.stitch_seam(
        host.replace(corner={"normal": invalid}),
        part.replace(corner={"normal": invalid}),
        mode="keep_split",
        align="none",
        transition_rings=0,
    )
    for side, start in (("host", 2 * segs), ("part", 0)):
        corner = out[side].corner
        seam = np.isin(corner["point"], np.arange(start, start + segs))
        np.testing.assert_allclose(np.linalg.norm(corner["normal"][seam], axis=1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(corner["normal"][~seam], invalid[~seam])


def test_stitch_seam_skin_weight_parity_zero_crack_and_one_sided_warning() -> None:
    segs = 12
    host = _elliptical_tube(segs, [0.0, 0.1, 0.2, 0.3], point_id_base=100)
    part = _elliptical_tube(segs, [0.3, 0.4, 0.5, 0.6], point_id_base=500)
    nh, np_ = len(host.point["position"]), len(part.point["position"])

    host_sk = host.replace(
        point={
            "skin_joint": np.tile([0, 1, 0, 0], (nh, 1)).astype(np.uint16),
            "skin_weight": np.tile([0.4, 0.6, 0.0, 0.0], (nh, 1)).astype(np.float32),
        },
        whole={"joints": ("spine", "neck")},
    )
    part_sk = part.replace(
        point={
            "skin_joint": np.tile([0, 1, 0, 0], (np_, 1)).astype(np.uint16),
            "skin_weight": np.tile([0.8, 0.2, 0.0, 0.0], (np_, 1)).astype(np.float32),
        },
        whole={"joints": ("head", "neck")},
    )

    out, report = mesh.stitch_seam(
        host_sk, part_sk, align="none", mode="keep_split", skin_mode="blend", transition_rings=1
    )
    assert report["skin_synced"] is True
    assert not report["warnings"]
    sh, sp = out["host"], out["part"]
    assert sh.whole["joints"] == sp.whole["joints"] == ("spine", "neck", "head")

    h_seam_rows = list(range(3 * segs, 4 * segs))
    p_seam_rows = list(range(segs))
    assert np.array_equal(sh.point["skin_joint"][h_seam_rows], sp.point["skin_joint"][p_seam_rows])
    assert np.array_equal(sh.point["skin_weight"][h_seam_rows], sp.point["skin_weight"][p_seam_rows])

    skel = rig.append_chains(chains=[[("spine", [0, 0, 0]), ("neck", [0, 0.25, 0]), ("head", [0, 0.4, 0])]])
    posed = rig.pose_skeleton(
        skel,
        turns={"neck": {"axis": [1, 0, 0], "degrees": 25}, "head": {"axis": [0, 0, 1], "degrees": 35}},
    )
    posed_h = skin.pose_skin(sh, posed, rest=skel)
    posed_p = skin.pose_skin(sp, posed, rest=skel)
    np.testing.assert_allclose(
        posed_h.point["position"][h_seam_rows], posed_p.point["position"][p_seam_rows], atol=1e-6
    )

    _, warn_rep = mesh.stitch_seam(host_sk, part, align="none", mode="keep_split")
    assert warn_rep["skin_synced"] is False
    assert any("only host is skinned" in w for w in warn_rep["warnings"])


def test_stitch_seam_uv_orientation_sync_and_subd_parity() -> None:
    segs = 12
    host = _elliptical_tube(segs, [0.0, 0.1, 0.2], with_uv=True, flip_u=False, point_id_base=100)
    part = _elliptical_tube(segs, [0.2, 0.3, 0.4], with_uv=True, flip_u=True, point_id_base=500)

    out, rep = mesh.stitch_seam(host, part, align="none", mode="keep_split", sync_uv_orientation=True)
    assert rep["uv_oriented_before"] is False
    assert rep["uv_oriented_after"] is True
    assert rep["uv_synced"] is True
    chk = mesh.seam_check(out["host"], out["part"])
    assert chk["uv_oriented"] is True

    _, rep_nosync = mesh.stitch_seam(host, part, align="none", mode="keep_split", sync_uv_orientation=False)
    assert rep_nosync["uv_synced"] is False
    assert any("UV" in w for w in rep_nosync["warnings"])

    fine = _elliptical_tube(24, [0.22, 0.32, 0.42], point_id_base=900)
    split_subd, rep_subd = mesh.stitch_seam(
        host, fine, align="rigid", mode="keep_split", check_subd=True, transition_rings=1
    )
    assert rep_subd["matched_vertices"] == 24
    assert rep_subd["subd_gap_m"] is not None
    assert rep_subd["subd_gap_m"] < 1e-4
    assert split_subd["host"].point["position"].shape == host.point["position"].shape

    with pytest.raises(ValueError, match="equal boundary loop counts"):
        mesh.stitch_seam(host, fine, mode="weld")


@pytest.mark.parametrize(
    ("na", "nb", "rows"),
    [
        (16, 16, 2),
        (24, 20, 2),
        (20, 16, 2),
        (16, 20, 2),
        (24, 20, 3),
        (8, 24, 2),
    ],
)
def test_bridge_loops_even_sum_all_quad_manifold_and_pole_free_rims(na: int, nb: int, rows: int) -> None:
    low = _elliptical_tube(na, [0.0, 0.1, 0.2], rx=0.06, rz=0.05, point_id_base=100, face_id_base=1000)
    high = _elliptical_tube(nb, [0.35, 0.45, 0.55], rx=0.055, rz=0.045, point_id_base=500, face_id_base=2000)
    low, _ = mesh.tag_region(low, "lower", faces=low.face["id"].tolist())
    high, _ = mesh.tag_region(high, "upper", faces=high.face["id"].tolist())
    low_rim_ids = low.point["id"][2 * na : 3 * na].tolist()
    low, _ = mesh.tag_region(low, "low_rim", line=low_rim_ids, closed=True)

    bridged, rep = topology.bridge_loops(low, high, rows=rows, all_quad=True)
    after = rep["after"]
    assert after["valid"] is True
    assert after["non_manifold_edges"] == []
    assert after["flipped_faces"] == []
    assert after["tri_count"] == 0
    assert after["ngon_count"] == 0
    assert after["max_valence"] <= 5
    assert len(after["loops"]) == 2
    assert rep["tri_count"] == 0
    assert rep["quad_count"] == rep["added_faces"] > 0

    orig_faces = len(low.face["size"]) + len(high.face["size"])
    _assert_outward_radial_winding(bridged, list(range(orig_faces, len(bridged.face["size"]))))

    if rows >= 2:
        rim_ids = set(low_rim_ids) | set(high.point["id"][:nb].tolist())
        pole_ids = {int(site["point_id"]) for site in after["pole_sites"]}
        assert not (rim_ids & pole_ids), f"poles landed on boundary rims: {rim_ids & pole_ids}"

    assert set(low.point["id"].tolist()).issubset(set(bridged.point["id"].tolist()))
    assert set(high.point["id"].tolist()).issubset(set(bridged.point["id"].tolist()))
    assert set(low.face["id"].tolist()).issubset(set(bridged.face["id"].tolist()))
    assert set(high.face["id"].tolist()).issubset(set(bridged.face["id"].tolist()))
    assert int(bridged.face["region/lower"].sum()) == len(low.face["size"])
    assert int(bridged.face["region/upper"].sum()) == len(high.face["size"])
    assert int(bridged.edge["region/low_rim"].sum()) == na


def test_bridge_loops_single_geometry_and_odd_sum_refusal() -> None:
    # Make each tube taller (0.3 m) than the gap between them (0.1 m) so auto-detect bridges across the gap.
    low = _elliptical_tube(20, [0.0, 0.15, 0.3], point_id_base=100, face_id_base=1000)
    high = _elliptical_tube(16, [0.4, 0.55, 0.7], point_id_base=500, face_id_base=2000)
    combined, _ = mesh.combine(low=low, high=high, tag_parts=False)

    _, rep = topology.bridge_loops(combined, rows=2, all_quad=True)
    assert rep["counts"] in ([20, 16], [16, 20])
    assert rep["after"]["valid"] is True
    assert rep["after"]["tri_count"] == 0
    assert rep["after"]["ngon_count"] == 0
    assert len(rep["after"]["loops"]) == 2

    odd_low = _elliptical_tube(21, [0.0, 0.1], point_id_base=100)
    even_high = _elliptical_tube(20, [0.25, 0.35], point_id_base=500)
    with pytest.raises(ValueError, match=r"21.*20.*difference 1"):
        topology.bridge_loops(odd_low, even_high, all_quad=True)

    mixed, mixed_rep = topology.bridge_loops(odd_low, even_high, rows=2, all_quad=False)
    assert mixed_rep["after"]["valid"] is True
    assert mixed_rep["after"]["non_manifold_edges"] == []
    assert mixed_rep["after"]["flipped_faces"] == []
    assert mixed_rep["tri_count"] == 1
    assert len(mixed.face["size"]) == len(odd_low.face["size"]) + len(even_high.face["size"]) + mixed_rep["added_faces"]


def test_end_to_end_stitch_seam_and_attach_joints_siblings_transform_and_drivers() -> None:
    segs = 12
    body_mesh = _elliptical_tube(segs, [0.0, 0.15, 0.3], rx=0.04, rz=0.03, point_id_base=100)
    body_base_rig = rig.append_chains(
        chains=[[("upper_arm.L", [0, -0.3, 0]), ("forearm.L", [0, 0.0, 0]), ("hand.L", [0, 0.3, 0])]]
    )
    body_tw = rig.twist_chain(body_base_rig, "upper_arm.L", "forearm.L", count=1)
    body_rig = body_tw["skeleton"]
    body_drivers = body_tw["drivers"]
    assert isinstance(body_rig, Skeleton)
    assert isinstance(body_drivers, Data)

    hand_mesh_aligned = _elliptical_tube(segs, [0.3, 0.45, 0.6], rx=0.04, rz=0.03, point_id_base=500)
    hand_base_rig = rig.append_chains(
        chains=[[("forearm.L", [0, 0.0, 0]), ("hand.L", [0, 0.3, 0]), ("finger.L.01", [0, 0.55, 0])]]
    )
    tw = rig.twist_chain(hand_base_rig, "forearm.L", "hand.L", count=2)
    hand_rig_aligned = tw["skeleton"]
    hand_drivers = tw["drivers"]
    assert isinstance(hand_rig_aligned, Skeleton)
    assert isinstance(hand_drivers, Data)

    misplace = _make_similarity_matrix([1.0, 0.5, -0.2], 28.0, [0.25, -0.1, 0.18], scale=1.2)
    hand_mesh = _apply_matrix_to_geom(hand_mesh_aligned, misplace)
    hand_rig_misplaced, _ = rig.attach_joints(Skeleton(), hand_rig_aligned, joint=None, transform=misplace)
    assert isinstance(hand_rig_misplaced, Skeleton)

    stitched_out, stitch_rep = mesh.stitch_seam(body_mesh, hand_mesh, align="similarity", mode="weld")
    stitched_mesh = stitched_out["geometry"]
    assert stitch_rep["welded_points"] == segs
    assert stitch_rep["max_gap_after_m"] < 1e-6

    whole_rig, attach_rep = rig.attach_joints(
        body_rig,
        hand_rig_misplaced,
        joint="hand.L",
        include_siblings=["twist.forearm.L.*"],
        transform=stitch_rep["transform"],
    )
    merged_drivers, driver_rep = rig.merge_drivers(whole_rig, hand_drivers, drivers=body_drivers)
    assert isinstance(whole_rig, Skeleton)
    assert isinstance(merged_drivers, Data)

    assert set(attach_rep["siblings_added"]) == {"twist.forearm.L.01", "twist.forearm.L.02"}
    assert set(driver_rep["drivers_added"]) == {"twist.forearm.L.01", "twist.forearm.L.02"}
    assert set(merged_drivers.value) == {"twist.upper_arm.L.01", "twist.forearm.L.01", "twist.forearm.L.02"}

    idx = {n: i for i, n in enumerate(whole_rig.names)}
    worlds = rig.world_matrices(whole_rig)
    np.testing.assert_allclose(worlds[idx["finger.L.01"], :3, 3], [0.0, 0.55, 0.0], atol=1e-4)
    np.testing.assert_allclose(worlds[idx["twist.forearm.L.01"], :3, 3], [0.0, 0.1, 0.0], atol=1e-4)
    np.testing.assert_allclose(worlds[idx["twist.forearm.L.02"], :3, 3], [0.0, 0.2, 0.0], atol=1e-4)
    np.testing.assert_allclose(
        worlds @ whole_rig.joint["inverse_bind"], np.tile(np.eye(4), (len(whole_rig.names), 1, 1)), atol=1e-4
    )

    posed = rig.pose_skeleton(
        whole_rig,
        turns={"hand.L": {"axis": [0, 1, 0], "degrees": 90}},
        drivers=merged_drivers,
    )
    posed_w = rig.world_matrices(posed)
    rot_tw1 = posed_w[idx["twist.forearm.L.01"], :3, :3] @ np.linalg.inv(worlds[idx["twist.forearm.L.01"], :3, :3])
    rot_tw2 = posed_w[idx["twist.forearm.L.02"], :3, :3] @ np.linalg.inv(worlds[idx["twist.forearm.L.02"], :3, :3])
    ang1 = math.degrees(math.acos(np.clip(0.5 * (np.trace(rot_tw1) - 1.0), -1.0, 1.0)))
    ang2 = math.degrees(math.acos(np.clip(0.5 * (np.trace(rot_tw2) - 1.0), -1.0, 1.0)))
    assert ang1 == pytest.approx(30.0, abs=1e-2)
    assert ang2 == pytest.approx(60.0, abs=1e-2)
    assert topology.cage_topology(stitched_mesh)["valid"] is True


def test_stitch_seam_and_bridge_loops_work_inside_character_recipe(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    low = _elliptical_tube(16, [0.0, 0.1], point_id_base=100)
    high = _elliptical_tube(12, [0.25, 0.35], point_id_base=500)
    a_low = lib.add("low", low, kind="geometry", source="test", author="test", license="MIT")
    a_high = lib.add("high", high, kind="geometry", source="test", author="test", license="MIT")

    c = (
        kata.Character(lib)
        .apply(kata.algorithms.source.load, "low", value=a_low)
        .apply(kata.algorithms.source.load, "high", value=a_high)
        .apply(topology.bridge_loops, "bridged", a="low", b="high", rows=2, all_quad=True)
    )
    bridged = c["bridged"]
    assert isinstance(bridged, Geometry)
    assert topology.cage_topology(bridged)["valid"] is True
    assert topology.cage_topology(bridged)["tri_count"] == 0


def test_stitch_seam_named_lines_upside_down_part_chained_welds_and_modes() -> None:
    segs = 12
    torso = _elliptical_tube(segs, [0.0, 0.1, 0.2], point_id_base=100, face_id_base=1000)
    neck_piece = _elliptical_tube(segs, [0.2, 0.3, 0.4], point_id_base=500, face_id_base=2000)
    head_piece = _elliptical_tube(segs, [0.4, 0.5, 0.6], point_id_base=900, face_id_base=3000)

    torso, _ = mesh.tag_region(torso, "torso_top", line=torso.point["id"][2 * segs : 3 * segs].tolist(), closed=True)
    neck_piece, _ = mesh.tag_region(neck_piece, "neck_bot", line=neck_piece.point["id"][:segs].tolist(), closed=True)

    upside_down = _make_similarity_matrix([1.0, 0.0, 0.0], 180.0, [0.2, 0.8, 0.1], scale=1.0)
    neck_flipped = _apply_matrix_to_geom(neck_piece, upside_down)

    step1_out, rep1 = mesh.stitch_seam(
        torso,
        neck_flipped,
        host_loop="torso_top",
        part_loop="neck_bot",
        align="rigid",
        mode="weld",
    )
    mid = step1_out["geometry"]
    assert rep1["max_gap_after_align_m"] < 1e-5
    assert topology.cage_topology(mid)["valid"] is True
    assert topology.cage_topology(mid)["flipped_faces"] == []
    assert float(mid.point["position"][:, 1].max()) == pytest.approx(0.4, abs=1e-4)

    step2_out, rep2 = mesh.stitch_seam(mid, head_piece, align="rigid", mode="weld")
    full = step2_out["geometry"]
    assert rep2["welded_points"] == segs
    assert topology.cage_topology(full)["valid"] is True
    assert float(full.point["position"][:, 1].max()) == pytest.approx(0.6, abs=1e-4)

    nh = len(torso.point["position"])
    np_ = len(neck_piece.point["position"])
    h_norm = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(torso.corner["point"]), 1))
    p_norm = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(neck_piece.corner["point"]), 1))
    t_attr = torso.replace(
        corner={"normal": h_norm},
        point={
            "skin_joint": np.zeros((nh, 2), dtype=np.uint16),
            "skin_weight": np.tile([1.0, 0.0], (nh, 1)).astype(np.float32),
        },
        whole={"joints": ("a", "b")},
    )
    n_attr = neck_piece.replace(
        corner={"normal": p_norm},
        point={
            "skin_joint": np.ones((np_, 2), dtype=np.uint16),
            "skin_weight": np.tile([1.0, 0.0], (np_, 1)).astype(np.float32),
        },
        whole={"joints": ("a", "b")},
    )
    out_host, _ = mesh.stitch_seam(
        t_attr, n_attr, align="none", mode="keep_split", normal_mode="host", skin_mode="host"
    )
    assert np.array_equal(out_host["host"].corner["normal"], h_norm)
    assert np.array_equal(out_host["host"].point["skin_weight"], t_attr.point["skin_weight"])
    assert np.array_equal(out_host["part"].point["skin_joint"][:segs], out_host["host"].point["skin_joint"][2 * segs :])

    out_part, _ = mesh.stitch_seam(
        t_attr, n_attr, align="none", mode="keep_split", normal_mode="part", skin_mode="part"
    )
    assert np.array_equal(out_part["part"].corner["normal"], p_norm)
    assert np.array_equal(out_part["part"].point["skin_weight"], n_attr.point["skin_weight"])
    assert np.array_equal(out_part["host"].point["skin_joint"][2 * segs :], out_part["part"].point["skin_joint"][:segs])


def test_stitch_seam_subd_parity_fine_host_to_coarse_part() -> None:
    fine_host = _elliptical_tube(24, [0.0, 0.1, 0.2], point_id_base=100)
    coarse_part = _elliptical_tube(12, [0.22, 0.32, 0.42], point_id_base=500)
    out, rep = mesh.stitch_seam(fine_host, coarse_part, align="rigid", mode="keep_split", check_subd=True)
    assert rep["matched_vertices"] == 24
    assert rep["subd_gap_m"] is not None
    assert rep["subd_gap_m"] < 1e-4
    assert len(out["host"].point["position"]) == len(fine_host.point["position"])
    assert len(out["part"].point["position"]) == len(coarse_part.point["position"])


def test_bridge_loops_attributes_explicit_single_mesh_and_validation() -> None:
    low = _elliptical_tube(16, [0.0, 0.1], with_uv=True, point_id_base=100, face_id_base=1000)
    high = _elliptical_tube(12, [0.25, 0.35], with_uv=True, point_id_base=500, face_id_base=2000)
    nl, nh = len(low.point["position"]), len(high.point["position"])
    low = low.replace(
        point={
            "rest": low.point["position"].copy(),
            "skin_joint": np.zeros((nl, 2), dtype=np.uint16),
            "skin_weight": np.tile([1.0, 0.0], (nl, 1)).astype(np.float32),
        },
        corner={"normal": mesh.vertex_normals(low)[low.corner["point"]], "uv": low.corner["uv"] * [1, 0.3]},
        face={"material": np.zeros(len(low.face["size"]), dtype=np.uint16)},
        whole={"joints": ("a", "b"), "materials": ("skin",)},
    )
    high = high.replace(
        point={
            "rest": high.point["position"].copy(),
            "skin_joint": np.ones((nh, 2), dtype=np.uint16),
            "skin_weight": np.tile([1.0, 0.0], (nh, 1)).astype(np.float32),
        },
        corner={
            "normal": mesh.vertex_normals(high)[high.corner["point"]],
            "uv": high.corner["uv"] * [1, 0.3] + [0, 0.7],
        },
        face={"material": np.zeros(len(high.face["size"]), dtype=np.uint16)},
        whole={"joints": ("a", "b"), "materials": ("skin",)},
    )

    bridged, rep = topology.bridge_loops(low, high, rows=2, all_quad=True)
    assert rep["after"]["valid"] is True
    assert rep["after"]["tri_count"] == 0
    np.testing.assert_allclose(bridged.point["skin_weight"].sum(axis=1), 1.0, atol=1e-6)
    assert np.isfinite(bridged.corner["uv"]).all()
    assert np.isfinite(bridged.corner["normal"]).all()
    assert np.all(bridged.face["material"] == 0)

    single_open = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    with pytest.raises(ValueError, match="need at least 2"):
        topology.bridge_loops(single_open)
    with pytest.raises(ValueError, match="rows must be an integer >= 1"):
        topology.bridge_loops(low, high, rows=0)
