"""Tests for generic VRM 1.0 collider fitting, deterministic spring settling, and proxy-curtain bake."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import deform, mesh, rig, shading, simulate, skin, surface, volume
from kata.core.value import Data, Geometry, Skeleton

if TYPE_CHECKING:
    from kata.core.value import Value

TOOLS = Path(__file__).parents[2] / "tools"


def settle(
    skeleton: Skeleton, *, max_steps: int = 240, tolerance_m: float = 1e-5, **springs: object
) -> tuple[Skeleton, dict[str, Any]]:
    """The springs of these chains at rest."""
    made, _ = rig.spring_bones(**springs)
    out: tuple[Skeleton, dict[str, Any]] = simulate.spring_settle(
        skeleton, spring_bones=made, max_steps=max_steps, tolerance_m=tolerance_m
    )
    return out


HUMANOID_JOINTS: dict[str, tuple[str, str | None, list[float]]] = {
    "pelvis": ("Hips", None, [0.0, 1.0, 0.0]),
    "spine": ("Spine", "pelvis", [0.0, 0.2, 0.0]),
    "head": ("Head", "spine", [0.0, 0.4, 0.0]),
    "upper_arm.L": ("UpperArm.L", "spine", [0.2, 0.3, 0.0]),
    "forearm.L": ("LowerArm.L", "upper_arm.L", [0.3, 0.0, 0.0]),
    "hand.L": ("Hand.L", "forearm.L", [0.3, 0.0, 0.0]),
    "upper_arm.R": ("UpperArm.R", "spine", [-0.2, 0.3, 0.0]),
    "forearm.R": ("LowerArm.R", "upper_arm.R", [-0.3, 0.0, 0.0]),
    "hand.R": ("Hand.R", "forearm.R", [-0.3, 0.0, 0.0]),
    "thigh.L": ("Thigh.L", "pelvis", [0.1, -0.05, 0.0]),
    "shin.L": ("Shin.L", "thigh.L", [0.0, -0.45, 0.0]),
    "foot.L": ("Foot.L", "shin.L", [0.0, -0.45, 0.0]),
    "thigh.R": ("Thigh.R", "pelvis", [-0.1, -0.05, 0.0]),
    "shin.R": ("Shin.R", "thigh.R", [0.0, -0.45, 0.0]),
    "foot.R": ("Foot.R", "shin.R", [0.0, -0.45, 0.0]),
}
HUMANOID_BONES = {bone: joint for bone, (joint, _, _) in HUMANOID_JOINTS.items()}
META = {"name": "SpringColliderSynth", "authors": ["tests"]}


def _make_humanoid_skeleton() -> Skeleton:
    names = tuple(joint for joint, _, _ in HUMANOID_JOINTS.values())
    parents = np.array(
        [-1 if parent is None else list(HUMANOID_JOINTS).index(parent) for _, parent, _ in HUMANOID_JOINTS.values()],
        dtype=np.int32,
    )
    offsets = np.array([offset for _, _, offset in HUMANOID_JOINTS.values()], dtype=np.float32)
    world = offsets.copy()
    for i, p in enumerate(parents):
        if p >= 0:
            world[i] += world[p]
    binds = np.tile(np.eye(4, dtype=np.float32), (len(names), 1, 1))
    binds[:, :3, 3] = -world
    count = len(names)
    return Skeleton(
        names,
        {
            "parent": parents,
            "translation": offsets,
            "rotation": np.tile([0.0, 0.0, 0.0, 1.0], (count, 1)).astype(np.float32),
            "scale": np.ones((count, 3), dtype=np.float32),
            "inverse_bind": binds,
            "inherit_scale": np.ones(count, dtype=bool),
            "follow": np.full(count, -1, dtype=np.int32),
        },
    )


def _sphere_mesh(center: tuple[float, float, float], radius: float, rings: int = 8, sectors: int = 12) -> Geometry:
    cx, cy, cz = center
    pts: list[list[float]] = [[cx, cy + radius, cz]]
    for r in range(1, rings):
        theta = math.pi * r / rings
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(sectors):
            phi = 2.0 * math.pi * s / sectors
            pts.append([cx + radius * st * math.cos(phi), cy + radius * ct, cz + radius * st * math.sin(phi)])
    south = len(pts)
    pts.append([cx, cy - radius, cz])
    tris: list[list[int]] = []
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([0, 1 + nxt, 1 + s])
    for r in range(1, rings - 1):
        row0 = 1 + (r - 1) * sectors
        row1 = 1 + r * sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            a, b, c, d = row0 + s, row0 + nxt, row1 + nxt, row1 + s
            tris.extend([[a, b, c], [a, c, d]])
    last_row = 1 + (rings - 2) * sectors
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([last_row + s, last_row + nxt, south])
    return Geometry.polygons(pts, tris)


def _cylinder_mesh(
    center: tuple[float, float, float],
    radius: float,
    height: float,
    sectors: int = 12,
    rings: int = 6,
) -> Geometry:
    cx, cy, cz = center
    pts: list[list[float]] = []
    for r in range(rings + 1):
        y = cy - 0.5 * height + height * r / rings
        for s in range(sectors):
            phi = 2.0 * math.pi * s / sectors
            pts.append([cx + radius * math.cos(phi), y, cz + radius * math.sin(phi)])
    tris: list[list[int]] = []
    for r in range(rings):
        row0 = r * sectors
        row1 = (r + 1) * sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            a, b, c, d = row0 + s, row0 + nxt, row1 + nxt, row1 + s
            tris.extend([[a, b, c], [a, c, d]])
    return Geometry.polygons(pts, tris)


def _validate_vrm(file: Path) -> None:
    if not (TOOLS / "vrm-validator" / "node_modules" / "vrm-validator").is_dir():
        pytest.skip("vrm-validator not installed")
    node = shutil.which("node")
    assert node is not None
    res = subprocess.run(  # noqa: S603
        [node, str(TOOLS / "vrm-validator" / "validate.mjs"), str(file)],
        capture_output=True,
        text=True,
        check=False,
    )
    report: dict[str, Any] = json.loads(res.stdout)
    assert res.returncode == 0, [m for m in report["issues"]["messages"] if m["severity"] == 0]


def _gltf_json(glb_bytes: bytes) -> dict[str, Any]:
    (length,) = struct.unpack_from("<I", glb_bytes, 12)
    root: dict[str, Any] = json.loads(glb_bytes[20 : 20 + length])
    return root


def _dist_to_segment(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    len2 = float(np.dot(ab, ab))
    if len2 <= 1e-18:
        return float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / len2))
    return float(np.linalg.norm(pt - (a + ab * t)))


def test_fit_colliders_sphere_capsule_auto_rotated_and_multi_collider() -> None:
    skel = _make_humanoid_skeleton()
    # Rotate Head by 45 deg around Y to verify exact inverse joint-local transform.
    skel = rig.pose_skeleton(skel, turns={"Head": {"axis": [0.0, 1.0, 0.0], "degrees": 45.0}})

    # Build a combined mesh with two tagged face regions: round upper bulb around Head (0, 1.65, 0)
    # and elongated cylinder around Spine (0, 1.35, 0).
    sph = _sphere_mesh((0.0, 1.65, 0.02), 0.10)
    cyl = _cylinder_mesh((0.0, 1.35, 0.0), 0.08, 0.32)
    n_sph_pts = len(sph.point["position"])
    n_sph_faces = len(sph.face["size"])
    pts = np.vstack([sph.point["position"], cyl.point["position"]])
    tris = np.vstack([sph.corner["point"].reshape(-1, 3), cyl.corner["point"].reshape(-1, 3) + n_sph_pts])
    n_tot_faces = len(tris)
    reg_head = np.zeros(n_tot_faces, dtype=bool)
    reg_head[:n_sph_faces] = True
    reg_torso = ~reg_head
    geom = Geometry.polygons(pts, tris).replace(face={"region/upper": reg_head, "region/mid": reg_torso})

    margin = 0.006
    cols_data, report = rig.fit_colliders(
        geom,
        skel,
        regions={"Head": "upper", "Spine": "mid"},
        kind="auto",
        margin_m=margin,
        groups={"body": ["Head", "Spine"]},
    )
    assert isinstance(cols_data, Data)
    assert report["collider_count"] == 2
    assert report["sphere_count"] == 1
    assert report["capsule_count"] == 1
    assert set(cols_data.value["collider_groups"]["body"]) == {"Head_col", "Spine_col"}

    # Verify world-space enclosure of every vertex in both regions!
    worlds = rig.world_matrices(skel).astype(np.float64)
    head_w = worlds[skel.names.index("Head")]
    head_shape = cols_data.value["colliders"]["Head_col"]["shape"]
    assert head_shape["kind"] == "sphere"
    c_world = head_w[:3, :3] @ np.array(head_shape["offset"], dtype=np.float64) + head_w[:3, 3]
    r_head = float(head_shape["radius"])
    assert r_head == pytest.approx(0.10 + margin, abs=0.005)
    sph_dists = np.linalg.norm(sph.point["position"].astype(np.float64) - c_world, axis=1)
    assert float(sph_dists.max()) <= r_head + 1e-4

    spine_w = worlds[skel.names.index("Spine")]
    spine_shape = cols_data.value["colliders"]["Spine_col"]["shape"]
    assert spine_shape["kind"] == "capsule"
    a_w = spine_w[:3, :3] @ np.array(spine_shape["offset"], dtype=np.float64) + spine_w[:3, 3]
    b_w = spine_w[:3, :3] @ np.array(spine_shape["tail"], dtype=np.float64) + spine_w[:3, 3]
    r_spine = float(spine_shape["radius"])
    for p in cyl.point["position"].astype(np.float64):
        assert _dist_to_segment(p, a_w, b_w) <= r_spine + 1e-4

    # Explicit point-ID mapping + forced sphere mode + multi-collider splitting on an L-shaped point cloud.
    bent_pts = np.vstack(
        [
            _cylinder_mesh((0.0, 1.30, 0.0), 0.05, 0.25).point["position"],
            _cylinder_mesh((0.18, 1.42, 0.0), 0.05, 0.25).point["position"],
        ]
    )
    bent_tris = np.array([[0, 1, 2]], dtype=np.uint32)
    bent_geom = Geometry.polygons(bent_pts, bent_tris)
    multi_data, multi_rep = rig.fit_colliders(
        bent_geom,
        skel,
        joints={"Spine": bent_geom.point["id"].tolist()},
        kind="sphere",
        margin_m=0.004,
        max_colliders_per_joint=2,
    )
    assert multi_rep["collider_count"] == 2
    assert len(multi_data.value["colliders"]) == 2


def test_spring_settle_determinism_gravity_and_collider_clearance() -> None:
    # Horizontal 3-segment chain along +X under root at (0, 1.0, 0).
    skel = rig.append_chains(
        chains=[
            [
                ("root", [0.0, 1.0, 0.0]),
                ("c0", [0.0, 1.0, 0.0]),
                ("c1", [0.1, 1.0, 0.0]),
                ("c2", [0.2, 1.0, 0.0]),
                ("c_leaf", [0.3, 1.0, 0.0]),
            ]
        ]
    )

    # 1. Pure gravity equilibrium + strict bit-for-bit determinism.
    settled_a, rep_a = settle(
        skel,
        chains={"strand": ["c0", "c1", "c2", "c_leaf"]},
        stiffness_force=0.0,
        drag_force=0.5,
        gravity_power=1.0,
        max_steps=400,
        tolerance_m=1e-6,
    )
    settled_b, rep_b = settle(
        skel,
        chains={"strand": ["c0", "c1", "c2", "c_leaf"]},
        stiffness_force=0.0,
        drag_force=0.5,
        gravity_power=1.0,
        max_steps=400,
        tolerance_m=1e-6,
    )
    assert rep_a["converged"] is True
    assert rep_a["iterations"] == rep_b["iterations"]
    assert rep_a["max_bone_length_error_m"] < 1e-6
    np.testing.assert_array_equal(settled_a.joint["rotation"], settled_b.joint["rotation"])
    np.testing.assert_array_equal(settled_a.joint["translation"], skel.joint["translation"])

    worlds_g = rig.world_matrices(settled_a)[:, :3, 3]
    tip_g = worlds_g[settled_a.names.index("c_leaf")]
    np.testing.assert_allclose(tip_g, [0.0, 0.7, 0.0], atol=2e-3)

    # 2. Collider fitted via rig.fit_colliders deflects the chain with exact clearance.
    blocker = _sphere_mesh((0.05, 0.85, 0.0), 0.11)
    cols_data, _ = rig.fit_colliders(blocker, skel, joints=["root"], kind="sphere", margin_m=0.005)
    hit_r = 0.02
    settled_c, rep_c = settle(
        skel,
        chains=[["c0", "c1", "c2", "c_leaf"]],
        colliders=cols_data,
        stiffness_force=0.2,
        drag_force=0.5,
        gravity_power=1.0,
        hit_radius=hit_r,
        max_steps=400,
        tolerance_m=1e-6,
    )
    assert rep_c["converged"] is True
    assert rep_c["total_contact_resolutions"] > 0
    assert rep_c["max_bone_length_error_m"] < 1e-6

    worlds_c = rig.world_matrices(settled_c)[:, :3, 3].astype(np.float64)
    col_shape = cols_data.value["colliders"]["root_col"]["shape"]
    root_pos = worlds_c[settled_c.names.index("root")]
    col_center = root_pos + np.array(col_shape["offset"], dtype=np.float64)
    min_allowed = float(col_shape["radius"]) + hit_r
    for jname in ("c1", "c2", "c_leaf"):
        p = worlds_c[settled_c.names.index(jname)]
        assert float(np.linalg.norm(p - col_center)) >= min_allowed - 5e-4


def _build_proxy_curtain_and_strands() -> tuple[Geometry, Data, Geometry, Geometry]:
    nx, ny = 4, 4
    rows = [
        [[-0.10 + 0.20 * col / nx, 1.60 - 0.30 * row / ny, -0.14] for col in range(nx + 1)] for row in range(ny + 1)
    ]
    curtain_quad = surface.subd_cage(rows)
    cage_geom, _ = surface.surface_shell(curtain_quad, thickness_m=0.025)
    cage_vol, _ = volume.tet_mesh(cage_geom)

    guides, _ = surface.surface_grid_curves(curtain_quad, strips=4, steps=5)
    cage_z_mid = float(cage_geom.point["position"][:, 2].mean())
    guides = guides.replace(
        point={
            "position": np.column_stack(
                [
                    guides.point["position"][:, 0],
                    guides.point["position"][:, 1],
                    np.full(len(guides.point["position"]), cage_z_mid, dtype=np.float32),
                ]
            )
        }
    )

    g_pos = guides.point["position"].astype(np.float64)
    card_pts: list[list[float]] = []
    card_tris: list[list[int]] = []
    for c in range(4):
        base = len(card_pts)
        for s in range(5):
            p = g_pos[c * 5 + s]
            card_pts.append([float(p[0] - 0.015), float(p[1]), float(p[2])])
            card_pts.append([float(p[0] + 0.015), float(p[1]), float(p[2])])
        for s in range(4):
            a, b, c_i, d = base + 2 * s, base + 2 * s + 1, base + 2 * (s + 1) + 1, base + 2 * (s + 1)
            card_tris.extend([[a, b, c_i], [a, c_i, d]])
    return cage_geom, cage_vol, guides, Geometry.polygons(card_pts, card_tris)


def _build_body_proxy_mesh(skel_chains: Skeleton) -> Geometry:
    body_head = _sphere_mesh((0.0, 1.60, 0.0), 0.10)
    body_torso = _cylinder_mesh((0.0, 1.30, 0.0), 0.10, 0.30)
    n_bh = len(body_head.point["position"])
    n_bh_f = len(body_head.face["size"])
    body_pts = np.vstack([body_head.point["position"], body_torso.point["position"]])
    body_tris = np.vstack([body_head.corner["point"].reshape(-1, 3), body_torso.corner["point"].reshape(-1, 3) + n_bh])
    head_mask = np.zeros(len(body_tris), dtype=bool)
    head_mask[:n_bh_f] = True
    return Geometry.polygons(body_pts, body_tris).replace(
        point={
            "skin_joint": np.tile([skel_chains.names.index("Head"), 0, 0, 0], (len(body_pts), 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (len(body_pts), 1)).astype(np.float32),
        },
        face={
            "region/head_proxy": head_mask,
            "region/torso_proxy": ~head_mask,
            "material": np.zeros(len(body_tris), dtype=np.uint16),
        },
        whole={"joints": list(skel_chains.names), "materials": ("material/base",)},
    )


def _build_spring_bones_data(fitted_cols: Data, chains: dict[str, list[str]]) -> Data:
    return Data(
        {
            "colliders": dict(fitted_cols.value["colliders"]),
            "collider_groups": dict(fitted_cols.value["collider_groups"]),
            "springs": [
                {
                    "name": cname,
                    "joints": [
                        {
                            "joint": jname,
                            "hit_radius": 0.02,
                            "stiffness": 1.0,
                            "gravity_power": 0.3,
                            "gravity_dir": [0.0, -1.0, 0.0],
                            "drag_force": 0.4,
                        }
                        for jname in jnames
                    ],
                    "collider_groups": ["body"],
                    "center": "Hips",
                }
                for cname, jnames in chains.items()
            ],
        }
    )


@pytest.mark.solver
def test_proxy_curtain_soft_solve_cage_deform_bake_and_vrm_export(tmp_path: Path) -> None:
    """End-to-end bake loop: soft_solve (Stark CPU) -> cage_deform -> cluster_chains + bind_chains ->
    fit_bone_transforms -> fit_colliders -> export_vrm (passing vrm-validator).
    """
    base_skel = _make_humanoid_skeleton()
    cage_geom, cage_vol, guides, strands_mesh = _build_proxy_curtain_and_strands()
    binding, _ = deform.cage_bind(strands_mesh, cage_geom, volume=cage_vol)

    soft_cage = simulate.soften(cage_geom, material={"kind": "solid", "mu_pa": 8000.0, "kappa_pa": 25000.0})
    top_y = float(cage_geom.point["position"][:, 1].max())
    top_ids = [
        int(pid)
        for pid, pos in zip(cage_geom.point["id"], cage_geom.point["position"], strict=True)
        if float(pos[1]) >= top_y - 1e-4
    ]
    solved, sim_rep = simulate.soft_solve(
        bodies={"curtain": {"fixed": top_ids, "density_kg_m3": 300.0}},
        gravity=[0.0, -9.81, -6.0],
        iterations=120,
        tolerance_n=1e-3,
        backend="stark",
        threads=1,
        volumes=cage_vol,
        curtain=soft_cage,
    )
    assert sim_rep["solver"]["name"] == "stark"
    assert sim_rep["progress"]["converged"] is True
    sim_cage_pos = solved["curtain"].arrays["position"]
    assert float(np.linalg.norm(sim_cage_pos - cage_geom.point["position"], axis=1).max()) > 0.005

    deformed_strands, _ = deform.cage_deform(strands_mesh, binding, cage_geom.replace(point={"position": sim_cage_pos}))
    max_strand_move = float(
        np.linalg.norm(deformed_strands.point["position"] - strands_mesh.point["position"], axis=1).max()
    )
    assert max_strand_move > 0.004

    rigged, _ = rig.cluster_chains(
        guides, base_skel, parent="Head", chains={"strand": {"count": 2, "joints": 4}}, prefix="spring"
    )
    skel_chains, table = rigged["skeleton"], rigged["chains"]
    assert isinstance(skel_chains, Skeleton)
    assert isinstance(table, Data)
    chains = {name: list(row["joints"]) for name, row in table.value.items()}
    skinned_strands, bind_rep = skin.bind_chains(
        strands_mesh,
        skel_chains,
        chains=chains,
        root_joint="Head",
        falloff_m=0.06,
        root_blend_m=0.02,
    )
    assert bind_rep["bound_points"] == len(strands_mesh.point["position"])

    active_chain_joints = [j for chain in chains.values() for j in chain[:-1]]
    baked_out, fit_rep = skin.fit_bone_transforms(
        skinned_strands,
        skel_chains,
        joints=active_chain_joints,
        fit_weights=False,
        iterations=25,
        sim=skin.skin_sample(deformed_strands, skel_chains),
    )
    assert fit_rep["rmse_m"] < max_strand_move * 0.6
    baked_sample = baked_out["sim"]
    assert isinstance(baked_sample, Data)
    reconstructed = skin.pose_skin(skinned_strands, rig.pose_skeleton(skel_chains, sample=baked_sample))
    recon_err = float(
        np.linalg.norm(reconstructed.point["position"] - deformed_strands.point["position"], axis=1).mean()
    )
    assert recon_err < max_strand_move * 0.5

    body_mesh = _build_body_proxy_mesh(skel_chains)
    fitted_cols, col_rep = rig.fit_colliders(
        body_mesh,
        skel_chains,
        regions={"Head": "head_proxy", "Spine": "torso_proxy"},
        kind="auto",
        margin_m=0.005,
        groups={"body": ["Head", "Spine"]},
    )
    assert col_rep["collider_count"] == 2
    full_sb = _build_spring_bones_data(fitted_cols, chains)

    settled_vrm_skel, settle_rep = simulate.spring_settle(skel_chains, spring_bones=full_sb)
    assert settle_rep["converged"] is True
    assert settle_rep["chains"] == 2
    assert settled_vrm_skel.names == skel_chains.names

    values: dict[str, Value] = {
        "skeleton": skel_chains,
        "part/body": body_mesh,
        "part/strands": skinned_strands.replace(
            face={"material": np.zeros(len(skinned_strands.face["size"]), dtype=np.uint16)},
            whole={"materials": ("material/base",)},
        ),
        "material/base": shading.material_set(open_pbr={"base_color": [0.7, 0.6, 0.8]}),
        "mapping": Data({"bones": HUMANOID_BONES}),
        "spring_bones": full_sb,
    }
    vrm_bytes, vrm_rep = kata.export_vrm(values, meta=META)
    assert any(e["subject"] == "spring_bones" and e["kind"] == "converted" for e in vrm_rep["manifest"])
    root = _gltf_json(vrm_bytes)
    assert "VRMC_springBone" in root["extensionsUsed"]
    assert len(root["extensions"]["VRMC_springBone"]["colliders"]) == 2
    assert len(root["extensions"]["VRMC_springBone"]["springs"]) == 2

    vrm_path = tmp_path / "baked_strands.vrm"
    vrm_path.write_bytes(vrm_bytes)
    _validate_vrm(vrm_path)


def test_fit_colliders_collinear_auto_capsule_and_min_weight_zero_guard() -> None:
    skel = rig.append_chains(chains=[[("root", [0.0, 1.0, 0.0]), ("child", [0.0, 1.2, 0.0])]])

    # 1. Strictly collinear 1D points must select a tight capsule in kind="auto", not a bloated sphere.
    collinear_pts = np.array([[0.0, 0.9 + 0.1 * i, 0.0] for i in range(5)], dtype=np.float32)
    collinear_geom = Geometry.polygons(collinear_pts, [[0, 1, 2]])
    cols, rep = rig.fit_colliders(collinear_geom, skel, joints={"root": [0, 1, 2, 3, 4]}, kind="auto", margin_m=0.01)
    assert rep["capsule_count"] == 1
    assert rep["sphere_count"] == 0
    shape = cols.value["colliders"]["root_col"]["shape"]
    assert shape["kind"] == "capsule"
    assert float(shape["radius"]) == pytest.approx(0.01, abs=1e-4)

    # 2. min_weight=0.0 must never assign unused zero-weight skin slots (skin_joint == 0) to joint 0.
    sph = _sphere_mesh((0.0, 1.25, 0.0), 0.05)
    n_pts = len(sph.point["position"])
    skinned = sph.replace(
        point={
            "skin_joint": np.tile([1, 0, 0, 0], (n_pts, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (n_pts, 1)).astype(np.float32),
        },
        whole={"joints": list(skel.names)},
    )
    cols_skin, rep_skin = rig.fit_colliders(skinned, skel, joints=None, min_weight=0.0, margin_m=0.005)
    assert rep_skin["joints_fitted"] == ["child"]
    assert "root_col" not in cols_skin.value["colliders"]
    assert "child_col" in cols_skin.value["colliders"]


def test_spring_settle_skipped_intermediate_joint_exclusivity_and_low_max_steps() -> None:
    # Build hierarchy: root -> a -> mid (rotated 45 deg around Z) -> b -> c, plus side branch off mid.
    base = rig.append_chains(
        chains=[
            [
                ("root", [0.0, 1.0, 0.0]),
                ("a", [0.0, 1.0, 0.0]),
                ("mid", [0.05, 1.0, 0.0]),
                ("b", [0.10, 1.0, 0.0]),
                ("c", [0.20, 1.0, 0.0]),
            ],
        ]
    )
    base = rig.append_chains(base, parent="mid", chains=[[("side", [0.05, 1.0, 0.1])]])
    posed_mid = rig.pose_skeleton(base, turns={"mid": {"axis": [0.0, 0.0, 1.0], "degrees": 45.0}})
    mid_idx = posed_mid.names.index("mid")
    mid_rot_before = posed_mid.joint["rotation"][mid_idx].copy()

    # 1. Chain skipping rotated intermediate joint `mid`: settles cleanly downward and preserves `mid` rotation.
    settled, rep = settle(
        posed_mid,
        chains=[["a", "b", "c"]],
        stiffness_force=0.0,
        drag_force=0.5,
        gravity_power=1.0,
        max_steps=400,
        tolerance_m=1e-6,
    )
    assert rep["converged"] is True
    np.testing.assert_array_equal(settled.joint["rotation"][mid_idx], mid_rot_before)
    worlds = rig.world_matrices(settled)[:, :3, 3]
    a_pos = worlds[settled.names.index("a")]
    b_pos = worlds[settled.names.index("b")]
    c_pos = worlds[settled.names.index("c")]
    # Both `a -> b` and `b -> c` must hang straight down along -Y under pure gravity.
    np.testing.assert_allclose(b_pos[:1], a_pos[:1], atol=2e-3)
    np.testing.assert_allclose(c_pos[:1], a_pos[:1], atol=2e-3)
    assert float(b_pos[1]) < float(a_pos[1]) - 0.09
    assert float(c_pos[1]) < float(b_pos[1]) - 0.09

    # 2. Overlapping skipped intermediate joint claimed by two springs must be rejected.
    with pytest.raises(ValueError, match="already claimed"):
        settle(posed_mid, chains=[["a", "b", "c"], ["mid", "side"]])

    # 3. max_steps < 8 on an already-equilibrated vertical chain must converge cleanly without warning.
    vertical = rig.append_chains(chains=[[("root", [0.0, 1.0, 0.0]), ("v0", [0.0, 1.0, 0.0]), ("v1", [0.0, 0.9, 0.0])]])
    _, short_rep = settle(
        vertical,
        chains=[["v0", "v1"]],
        stiffness_force=1.0,
        gravity_power=0.0,
        max_steps=3,
        tolerance_m=1e-5,
    )
    assert short_rep["converged"] is True
    assert short_rep["warnings"] == []

    # 4. Terminal tail joint parameter validation matches non-tail joints.
    bad_sb = {
        "colliders": {},
        "collider_groups": {},
        "springs": [
            {
                "name": "bad_tail",
                "joints": [
                    {
                        "joint": "v0",
                        "hit_radius": 0.01,
                        "stiffness": 1.0,
                        "gravity_power": 0.0,
                        "gravity_dir": [0, -1, 0],
                        "drag_force": 0.5,
                    },
                    {
                        "joint": "v1",
                        "hit_radius": -0.01,
                        "stiffness": 1.0,
                        "gravity_power": 0.0,
                        "gravity_dir": [0, -1, 0],
                        "drag_force": 0.5,
                    },
                ],
                "collider_groups": [],
                "center": None,
            }
        ],
    }
    with pytest.raises(ValueError, match="hit_radius"):
        simulate.spring_settle(vertical, spring_bones=bad_sb)


def test_spring_settle_root_to_tip_profiles_and_center_reference_frame() -> None:
    # Horizontal 4-joint chain under rotated root.
    skel = rig.append_chains(
        chains=[
            [
                ("root", [0.0, 1.0, 0.0]),
                ("c0", [0.0, 1.0, 0.0]),
                ("c1", [0.1, 1.0, 0.0]),
                ("c2", [0.2, 1.0, 0.0]),
                ("c_leaf", [0.3, 1.0, 0.0]),
            ]
        ]
    )
    skel = rig.pose_skeleton(skel, turns={"root": {"axis": [0.0, 1.0, 0.0], "degrees": 35.0}})

    # Stiff root (3.0) -> soft tip (0.1) with same gravity bends more at the tip than uniform stiff (3.0)
    # and less at the root than uniform soft (0.1).
    stiff_uniform, _ = settle(
        skel,
        chains=[["c0", "c1", "c2", "c_leaf"]],
        stiffness_force=3.0,
        gravity_power=1.0,
        center="root",
        max_steps=400,
        tolerance_m=1e-6,
    )
    soft_uniform, _ = settle(
        skel,
        chains=[["c0", "c1", "c2", "c_leaf"]],
        stiffness_force=0.1,
        gravity_power=1.0,
        center="root",
        max_steps=400,
        tolerance_m=1e-6,
    )
    tapered, rep_taper = settle(
        skel,
        chains=[["c0", "c1", "c2", "c_leaf"]],
        stiffness_force=(3.0, 0.1),
        drag_force=(0.6, 0.3),
        gravity_power=1.0,
        hit_radius=(0.03, 0.01),
        center="root",
        max_steps=400,
        tolerance_m=1e-6,
    )
    per_joint, rep_pj = settle(
        skel,
        chains=[["c0", "c1", "c2", "c_leaf"]],
        stiffness_force=[3.0, 1.55, 0.1, 0.1],
        drag_force=[0.6, 0.45, 0.3, 0.3],
        gravity_power=[1.0, 1.0, 1.0, 1.0],
        hit_radius=[0.03, 0.02, 0.01, 0.01],
        center="root",
        max_steps=400,
        tolerance_m=1e-6,
    )
    assert rep_taper["converged"] is True
    assert rep_pj["converged"] is True
    np.testing.assert_allclose(tapered.joint["rotation"], per_joint.joint["rotation"], atol=1e-6)

    y_stiff_tip = float(rig.world_matrices(stiff_uniform)[stiff_uniform.names.index("c_leaf"), 1, 3])
    y_taper_tip = float(rig.world_matrices(tapered)[tapered.names.index("c_leaf"), 1, 3])
    y_soft_c1 = float(rig.world_matrices(soft_uniform)[soft_uniform.names.index("c1"), 1, 3])
    y_taper_c1 = float(rig.world_matrices(tapered)[tapered.names.index("c1"), 1, 3])
    assert y_taper_tip < y_stiff_tip - 0.01
    assert y_taper_c1 > y_soft_c1 + 0.02

    # Invalid profile length, bool entries, or invalid center rejected cleanly.
    with pytest.raises(ValueError, match="profile"):
        settle(skel, chains=[["c0", "c1", "c2", "c_leaf"]], stiffness_force=[1.0, 0.5, 0.2])
    with pytest.raises(TypeError, match=r"stiffness_force\[0\].*real number.*True"):
        settle(skel, chains=[["c0", "c1", "c2", "c_leaf"]], stiffness_force=[True, False])
    with pytest.raises(ValueError, match="center"):
        settle(skel, chains=[["c0", "c1", "c2", "c_leaf"]], center="c1")


def test_spring_settle_merges_explicit_colliders_with_spring_bones() -> None:
    skel = rig.append_chains(
        chains=[
            [
                ("root", [0.0, 1.0, 0.0]),
                ("c0", [0.0, 1.0, 0.0]),
                ("c1", [0.1, 1.0, 0.0]),
                ("c2", [0.2, 1.0, 0.0]),
                ("c_leaf", [0.3, 1.0, 0.0]),
            ]
        ]
    )
    sb_no_cols, _ = rig.spring_bones(
        skel,
        chains={"strand": ["c0", "c1", "c2", "c_leaf"]},
        stiffness_force=0.2,
        drag_force=0.5,
        gravity_power=1.0,
        hit_radius=0.02,
    )
    assert sb_no_cols.value["springs"][0]["collider_groups"] == ()

    blocker = _sphere_mesh((0.05, 0.85, 0.0), 0.11)
    cols_data, _ = rig.fit_colliders(blocker, skel, joints=["root"], kind="sphere", margin_m=0.005)
    settled, rep = simulate.spring_settle(
        skel,
        spring_bones=rig.spring_bones(base=sb_no_cols, colliders=cols_data)[0],
        max_steps=400,
        tolerance_m=1e-6,
    )
    assert rep["converged"] is True
    assert rep["collider_contacts"] > 0
    assert rep["total_contact_resolutions"] > 0
    # Caller's original spring_bones Data was not mutated.
    assert sb_no_cols.value["springs"][0]["collider_groups"] == ()

    worlds = rig.world_matrices(settled)[:, :3, 3].astype(np.float64)
    col_shape = cols_data.value["colliders"]["root_col"]["shape"]
    col_center = worlds[settled.names.index("root")] + np.array(col_shape["offset"], dtype=np.float64)
    min_allowed = float(col_shape["radius"]) + 0.02
    for jname in ("c1", "c2", "c_leaf"):
        p = worlds[settled.names.index(jname)]
        assert float(np.linalg.norm(p - col_center)) >= min_allowed - 5e-4


def test_spring_settle_breaks_unstable_180_vertical_equilibrium() -> None:
    skel = rig.append_chains(
        chains=[
            [
                ("root", [0.0, 1.0, 0.0]),
                ("c0", [0.0, 1.0, 0.0]),
                ("c1", [0.0, 1.1, 0.0]),
                ("c_leaf", [0.0, 1.2, 0.0]),
            ]
        ]
    )
    settled_a, rep_a = settle(
        skel,
        chains={"ahoge": ["c0", "c1", "c_leaf"]},
        stiffness_force=0.0,
        drag_force=0.5,
        gravity_power=1.0,
        max_steps=400,
        tolerance_m=1e-6,
    )
    settled_b, _ = settle(
        skel,
        chains={"ahoge": ["c0", "c1", "c_leaf"]},
        stiffness_force=0.0,
        drag_force=0.5,
        gravity_power=1.0,
        max_steps=400,
        tolerance_m=1e-6,
    )
    assert rep_a["converged"] is True
    assert rep_a["max_displacement_m"] > 0.35
    assert np.isfinite(settled_a.joint["rotation"]).all()
    np.testing.assert_array_equal(settled_a.joint["rotation"], settled_b.joint["rotation"])
    tip = rig.world_matrices(settled_a)[settled_a.names.index("c_leaf"), :3, 3]
    np.testing.assert_allclose(tip, [0.0, 0.8, 0.0], atol=2e-3)


def test_fit_colliders_non_uniform_scale_matches_spring_settle_radius() -> None:
    skel = rig.append_chains(
        chains=[
            [
                ("root", [0.0, 1.0, 0.0]),
                ("c0", [0.0, 1.0, 0.0]),
                ("c1", [0.1, 1.0, 0.0]),
                ("c2", [0.2, 1.0, 0.0]),
                ("c_leaf", [0.3, 1.0, 0.0]),
            ]
        ]
    )
    scales = skel.joint["scale"].copy()
    scales[0] = np.array([2.0, 1.0, 1.0], dtype=np.float32)
    non_uniform_skel = Skeleton(skel.names, dict(skel.joint) | {"scale": scales})

    r_sph = 0.08
    margin = 0.005
    blocker = _sphere_mesh((0.05, 0.85, 0.0), r_sph)
    cols_data, rep = rig.fit_colliders(blocker, non_uniform_skel, joints=["root"], kind="auto", margin_m=margin)
    col_shape = cols_data.value["colliders"]["root_col"]["shape"]
    assert col_shape["kind"] == "sphere"
    # VRM 1.0 & spring_settle scale local radius by max(sx, sy, sz) == 2.0.
    expected_world_r = r_sph + margin
    assert float(col_shape["radius"]) * 2.0 == pytest.approx(expected_world_r, abs=0.002)
    assert rep["per_collider"]["root_col"]["radius_m"] == pytest.approx(expected_world_r, abs=0.002)

    # Settle against the fitted collider on a separate unscaled chain parented to world root.
    skel_with_chain = rig.append_chains(
        Skeleton(
            ("scaled_body", "world"),
            {
                "parent": np.array([-1, -1], dtype=np.int32),
                "translation": np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
                "rotation": np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)).astype(np.float32),
                "scale": np.array([[2.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float32),
                "inverse_bind": np.tile(np.eye(4, dtype=np.float32), (2, 1, 1)),
                "inherit_scale": np.ones(2, dtype=bool),
                "follow": np.full(2, -1, dtype=np.int32),
            },
        ),
        parent="world",
        chains=[[("c0", [0.0, 1.0, 0.0]), ("c1", [0.1, 1.0, 0.0]), ("c_leaf", [0.2, 1.0, 0.0])]],
    )
    cols2, _ = rig.fit_colliders(blocker, skel_with_chain, joints=["scaled_body"], kind="sphere", margin_m=margin)
    settled, settle_rep = settle(
        skel_with_chain,
        chains=[["c0", "c1", "c_leaf"]],
        colliders=cols2,
        stiffness_force=0.0,
        gravity_power=1.0,
        hit_radius=0.02,
        max_steps=400,
        tolerance_m=1e-6,
    )
    assert settle_rep["converged"] is True
    assert settle_rep["total_contact_resolutions"] > 0
    worlds = rig.world_matrices(settled)[:, :3, 3].astype(np.float64)
    center = np.array([0.05, 0.85, 0.0], dtype=np.float64)
    d_c1 = float(np.linalg.norm(worlds[settled.names.index("c1")] - center))
    # Must rest tightly on the true 0.085 + 0.02 = 0.105 m surface, NOT a 2x-inflated 0.19 m barrier!
    assert d_c1 >= expected_world_r + 0.02 - 2e-3
    assert d_c1 < expected_world_r + 0.02 + 0.025


def test_spring_settle_nested_chains_turning_point_anisotropic_scale_and_override_conflict() -> None:
    # 1. Nested chains AB -> CD must settle vertically without double-applying parent rotation.
    nested_skel = rig.append_chains(
        chains=[
            [
                ("root", [0.0, 1.0, 0.0]),
                ("A", [0.0, 1.0, 0.0]),
                ("B", [0.1, 1.0, 0.0]),
                ("C", [0.1, 1.0, 0.0]),
                ("D", [0.2, 1.0, 0.0]),
            ]
        ]
    )
    settled_nested, rep_nested = settle(
        nested_skel,
        chains=[["C", "D"], ["A", "B"]],
        stiffness_force=0.0,
        drag_force=0.5,
        gravity_power=1.0,
        max_steps=400,
        tolerance_m=1e-6,
    )
    assert rep_nested["converged"] is True
    w_nested = rig.world_matrices(settled_nested)[:, :3, 3].astype(np.float64)
    cd = w_nested[settled_nested.names.index("D")] - w_nested[settled_nested.names.index("C")]
    np.testing.assert_allclose(cd, [0.0, -0.1, 0.0], atol=2e-3)

    # 2. Undamped pendulum turning point must not falsely report converged=True.
    _, rep_osc = settle(
        nested_skel,
        chains=[["A", "B"]],
        stiffness_force=0.0,
        drag_force=0.0,
        gravity_power=1.0,
        max_steps=60,
        tolerance_m=1e-4,
    )
    assert rep_osc["converged"] is False

    # 3. Anisotropic parent scale on chain ancestor must raise ValueError instead of silently halving bone length.
    scales = nested_skel.joint["scale"].copy()
    scales[0] = np.array([1.0, 0.5, 1.0], dtype=np.float32)
    aniso_skel = Skeleton(nested_skel.names, dict(nested_skel.joint) | {"scale": scales})
    with pytest.raises(ValueError, match="non-uniform"):
        settle(aniso_skel, chains=[["A", "B"]], stiffness_force=0.0, gravity_power=1.0)


def test_plane_collider_and_cone_hinge_limits_settle_and_validate() -> None:
    skel = rig.append_chains(
        chains=[
            [("root", [0.0, 1.0, 0.0]), ("c0", [0.0, 1.0, 0.0]), ("c1", [0.1, 1.0, 0.0]), ("c_leaf", [0.2, 1.0, 0.0])]
        ]
    )
    plane_cols = {
        "colliders": {
            "floor": {
                "joint": "root",
                "shape": {"kind": "plane", "offset": [0.0, -0.08, 0.0], "normal": [0.0, 1.0, 0.0]},
            }
        },
        "collider_groups": {"body": ["floor"]},
    }
    sb_plane, _ = rig.spring_bones(
        skel,
        chains={"s": ["c0", "c1", "c_leaf"]},
        colliders=plane_cols,
        stiffness_force=0.1,
        gravity_power=1.0,
        hit_radius=0.02,
    )
    settled_plane, rep_plane = simulate.spring_settle(skel, spring_bones=sb_plane, max_steps=400, tolerance_m=1e-6)
    assert rep_plane["converged"] is True
    assert rep_plane["total_contact_resolutions"] > 0
    w_plane = rig.world_matrices(settled_plane)[:, :3, 3]
    assert float(w_plane[settled_plane.names.index("c1"), 1]) >= 0.94 - 1e-4
    assert float(w_plane[settled_plane.names.index("c_leaf"), 1]) >= 0.94 - 1e-4

    # Cone limit clamps settled angle to 25 degrees from rest +X.
    cone_rad = math.radians(25.0)
    sb_cone, _ = rig.spring_bones(
        skel,
        chains={"s": ["c0", "c1", "c_leaf"]},
        stiffness_force=0.0,
        gravity_power=1.0,
        limits={"kind": "cone", "angle": 25.0},
    )
    wider = {"kind": "cone", "angle": [20, 40]}
    ramp = rig.spring_bones(skel, chains={"s": ["c0", "c1", "c_leaf"]}, limits=wider)[0].value["springs"][0]["joints"]
    assert [round(math.degrees(row["limit"]["angle"])) for row in ramp[:-1]] == [20, 40]
    # Leaf joint must not carry a limit entry per VRMC_springBone_limit 1.0.
    assert "limit" in sb_cone.value["springs"][0]["joints"][0]
    assert "limit" not in sb_cone.value["springs"][0]["joints"][-1]
    settled_cone, rep_cone = simulate.spring_settle(skel, spring_bones=sb_cone, max_steps=400, tolerance_m=1e-6)
    assert rep_cone["converged"] is True
    wc = rig.world_matrices(settled_cone)[:, :3, 3]
    dir0 = wc[settled_cone.names.index("c1")] - wc[settled_cone.names.index("c0")]
    dir0 /= np.linalg.norm(dir0)
    bend = math.acos(float(np.clip(dir0[0], -1.0, 1.0)))
    assert bend == pytest.approx(cone_rad, abs=2e-3)

    # Hinge limit constrains motion to the hinge plane and clamps angle.
    hinge_rad = math.radians(20.0)
    sb_hinge, _ = rig.spring_bones(
        skel,
        chains={"s": ["c0", "c1", "c_leaf"]},
        stiffness_force=0.0,
        gravity_power=1.0,
        gravity_dir=(0.0, -0.5, 0.8660254),
        limits={"s": {"kind": "hinge", "angle": 20.0}},
    )
    settled_hinge, rep_hinge = simulate.spring_settle(skel, spring_bones=sb_hinge, max_steps=400, tolerance_m=1e-6)
    assert rep_hinge["converged"] is True
    wh = rig.world_matrices(settled_hinge)[:, :3, 3]
    hdir = wh[settled_hinge.names.index("c1")] - wh[settled_hinge.names.index("c0")]
    hdir /= np.linalg.norm(hdir)
    assert abs(float(hdir[1])) < 1e-3
    assert math.acos(float(np.clip(hdir[0], -1.0, 1.0))) <= hinge_rad + 2e-3

    # Negative validation: zero plane normal, NaN / out-of-range / bool limit angle, zero quaternion.
    bad_plane = {
        "colliders": {"p": {"joint": "root", "shape": {"kind": "plane", "offset": [0, 0, 0], "normal": [0, 0, 0]}}},
        "collider_groups": {"body": ["p"]},
    }
    with pytest.raises(ValueError, match="normal"):
        rig.spring_bones(skel, chains={"s": ["c0", "c1"]}, colliders=bad_plane)
    for bad_limit in (
        {"kind": "cone", "angle": True},
        {"kind": "cone", "angle": float("nan")},
        {"kind": "cone", "angle": -0.1},
        {"kind": "hinge", "angle": 181.0},
        {"kind": "cone", "angle": 0.5, "rotation": [0, 0, 0, 0]},
        {"kind": "spherical", "angle": 0.5},
    ):
        with pytest.raises((ValueError, TypeError)):
            rig.spring_bones(skel, chains={"s": ["c0", "c1"]}, limits=bad_limit)


def test_a_collider_left_out_as_too_small_is_not_counted() -> None:
    skeleton = rig.append_chains(
        chains=[[("finger", [0, 1, 0]), ("c0", [0, 1.03, 0]), ("c1", [0, 0.92, 0])], [("chest", [0, 1.1, 0.3])]]
    )
    turn = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    parts = []
    for joint, y, z, radius in (("finger", 1.0, 0.0, 0.004), ("chest", 1.1, 0.3, 0.15)):
        rings = [[[radius * np.cos(a), y + h, z + radius * np.sin(a)] for a in turn] for h in (-radius, 0, radius)]
        parts.append(skin.bind_rigid(surface.subd_cage(rings, closed=True), skeleton, joint=joint))
    body, _ = mesh.combine(a=parts[0], b=parts[1])
    colliders, report = rig.fit_colliders(body, skeleton, clear={"s": ["c0", "c1"]})
    assert report["small"] == ["finger"]
    assert report["collider_count"] == len(colliders.value["colliders"])
    assert "finger" not in report["joints_fitted"]


def test_parts_add_their_springs_and_keep_to_their_own_colliders() -> None:
    skeleton = rig.append_chains(chains=[[("root", [0, 1, 0]), ("a0", [0.3, 1, 0]), ("a1", [0.3, 0.7, 0])]])
    skeleton = rig.append_chains(skeleton, parent="root", chains=[[("b0", [-0.3, 1, 0]), ("b1", [-0.3, 0.7, 0])]])

    def ball(radius: float) -> dict[str, Any]:
        shape = {"kind": "sphere", "offset": [0, 0, 0], "radius": radius}
        return {
            "colliders": {"root_col": {"joint": "root", "shape": shape}},
            "collider_groups": {"default": ["root_col"]},
        }

    empty, _ = rig.spring_bones(skeleton)
    assert list(empty.value["springs"]) == []
    first, _ = rig.spring_bones(skeleton, chains={"a": ["a0", "a1"]}, colliders=ball(0.1), base=empty)
    both, report = rig.spring_bones(skeleton, chains={"b": ["b0", "b1"]}, colliders=ball(0.2), base=first)
    table = both.to_plain()
    assert report["springs"] == 2
    sizes = [
        [
            table["colliders"][name]["shape"]["radius"]
            for group in spring["collider_groups"]
            for name in table["collider_groups"][group]
        ]
        for spring in table["springs"]
    ]
    assert sizes == [[0.1], [0.2]]
    same, _ = rig.spring_bones(skeleton, chains={"b": ["b0", "b1"]}, colliders=ball(0.1), base=first)
    assert list(same.value["colliders"]) == ["root_col"]
