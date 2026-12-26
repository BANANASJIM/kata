"""Tests for volumetric tetrahedral meshing, explicit volumes, interior updates and quality queries."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import deform, simulate, source, volume
from kata.core import packing
from kata.core.value import Data, Geometry

if TYPE_CHECKING:
    from pathlib import Path

SOLID = {"kind": "solid", "mu_pa": 1200.0, "kappa_pa": 3600.0}


def _quad_cube(
    lo: float = 0.0,
    hi: float = 0.1,
    *,
    inward: bool = False,
    id_base: int = 0,
) -> Geometry:
    verts = np.array(
        [
            [lo, lo, lo],
            [hi, lo, lo],
            [hi, hi, lo],
            [lo, hi, lo],
            [lo, lo, hi],
            [hi, lo, hi],
            [hi, hi, hi],
            [lo, hi, hi],
        ],
        dtype=np.float32,
    )
    quads = np.array(
        [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [3, 7, 6, 2],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
        ],
        dtype=np.uint32,
    )
    if inward:
        quads = quads[:, [0, 3, 2, 1]]
    return Geometry.polygons(
        verts,
        quads,
        4,
        point_ids=np.arange(id_base, id_base + 8, dtype=np.uint64),
    )


def _hollow_cube() -> Geometry:
    outer = _quad_cube(0.0, 0.2, inward=False, id_base=100)
    inner = _quad_cube(0.06, 0.14, inward=True, id_base=200)
    positions = np.vstack([outer.point["position"], inner.point["position"]])
    corners = np.concatenate([outer.corner["point"], inner.corner["point"] + 8])
    sizes = np.concatenate([outer.face["size"], inner.face["size"]])
    point_ids = np.concatenate([outer.point["id"], inner.point["id"]])
    return Geometry.polygons(positions, corners, sizes, point_ids=point_ids)


def _star_cube() -> tuple[Geometry, list[list[int]], list[list[float]]]:
    """Unit cube [0, 0.1]^3 with 6 face centers (14 surface verts) and 1 interior center (24 tets)."""
    scale = 0.1
    surf = (
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
                [0.5, 0.5, 0.0],
                [0.5, 0.5, 1.0],
                [0.5, 0.0, 0.5],
                [0.5, 1.0, 0.5],
                [0.0, 0.5, 0.5],
                [1.0, 0.5, 0.5],
            ],
            dtype=np.float32,
        )
        * scale
    )
    faces = [
        [8, 0, 3],
        [8, 3, 2],
        [8, 2, 1],
        [8, 1, 0],
        [9, 4, 5],
        [9, 5, 6],
        [9, 6, 7],
        [9, 7, 4],
        [10, 0, 1],
        [10, 1, 5],
        [10, 5, 4],
        [10, 4, 0],
        [11, 3, 7],
        [11, 7, 6],
        [11, 6, 2],
        [11, 2, 3],
        [12, 0, 4],
        [12, 4, 7],
        [12, 7, 3],
        [12, 3, 0],
        [13, 1, 2],
        [13, 2, 6],
        [13, 6, 5],
        [13, 5, 1],
    ]
    geom = Geometry.polygons(surf, faces, 3, point_ids=np.arange(10, 24, dtype=np.uint64))
    cells = [[14, a, b, c] for a, b, c in faces]
    interior = [[0.055, 0.045, 0.05]]
    return geom, cells, interior


def test_volume_algorithms_and_query_registered() -> None:
    catalog = kata.spec()
    assert {"enclosing_cage", "moduli_from_pins", "tet_mesh", "tet_volume", "tet_update", "soft_volumes"} <= set(
        catalog["steps"]
    )
    assert "tet_quality" in catalog["queries"]
    assert kata.spec("tet_quality")["kind"] == "query"
    update_inputs = kata.spec("tet_update")["inputs"]
    assert update_inputs["volume"]["read"] == "at"
    assert update_inputs["geometry"]["read"] == "at"
    moduli_inputs = kata.spec("moduli_from_pins")["inputs"]
    assert moduli_inputs["volume"]["read"] == "at"
    assert moduli_inputs["geometry"]["read"] == "at"


def test_tet_mesh_quad_cage_and_posed_interior_update() -> None:
    cube = _quad_cube(0.0, 0.1, id_base=100)
    vol, report = volume.tet_mesh(cube, max_edge_m=0.045)
    assert vol.value["kind"] == "volume"
    assert vol.value["surface_count"] == 8
    assert vol.value["interior_count"] > 0
    assert vol.value["cell_count"] >= 5
    assert report["rest_quality"]["inverted"] == []
    assert report["rest_quality"]["signed_volume_m3"] == pytest.approx(0.001, rel=1e-6)
    assert report["rest_quality"]["min_radius_ratio"] > 0.0
    assert report["mesher"]["name"] == "gmsh"

    quality = volume.tet_quality(vol, cube)
    assert quality["rest"]["inverted"] == []
    assert quality["position"]["inverted"] == []
    assert quality["rest_surface_matches"] is True

    # Posed geometry (position != rest) initializes interior_position to match the pose.
    posed = cube.replace(
        point={
            "rest": cube.point["position"].copy(),
            "position": cube.point["position"] + np.array([0.2, -0.1, 0.05], np.float32),
        }
    )
    posed_vol, posed_rep = volume.tet_mesh(posed, max_edge_m=0.045)
    assert posed_rep["pose_update"] is not None
    assert posed_rep["pose_update"]["inverted"] == 0
    np.testing.assert_allclose(
        posed_vol.arrays["interior_position"] - posed_vol.arrays["interior_rest"],
        np.tile([0.2, -0.1, 0.05], (len(posed_vol.arrays["interior_rest"]), 1)),
        atol=1e-6,
    )


def test_tet_mesh_hollow_shell_with_cavity() -> None:
    hollow = _hollow_cube()
    vol, report = volume.tet_mesh(hollow, max_edge_m=0.05)
    expected_vol = 0.2**3 - 0.08**3
    assert report["rest_quality"]["inverted"] == []
    assert report["rest_quality"]["signed_volume_m3"] == pytest.approx(expected_vol, rel=1e-5)
    assert vol.value["surface_count"] == 16
    assert volume.tet_quality(vol, hollow)["rest"]["inverted"] == []


def test_tet_mesh_validation_rejects_invalid_surfaces_and_params() -> None:
    cube = _quad_cube()
    with pytest.raises(ValueError, match="min_edge_m"):
        volume.tet_mesh(cube, min_edge_m=0.05, max_edge_m=0.02)
    with pytest.raises(ValueError, match="stretch"):
        volume.tet_mesh(cube, stretch=0.0)
    with pytest.raises(ValueError, match="fiber"):
        volume.tet_mesh(cube, fiber=[0.0, 0.0, 0.0])

    open_mesh = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 2, 1], [0, 1, 3]])
    with pytest.raises(ValueError, match="at least 4"):
        volume.tet_mesh(open_mesh)

    # Isolated vertex.
    with_isolated = Geometry.polygons(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [0.5, 0.5, 0.5]],
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    with pytest.raises(ValueError, match="isolated"):
        volume.tet_mesh(with_isolated)

    # Self-intersecting pair of overlapping tetrahedra.
    t1 = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], dtype=np.float32)
    t2 = t1 + np.array([0.02, 0.02, 0.02], dtype=np.float32)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)
    crossing = Geometry.polygons(np.vstack([t1, t2]), np.vstack([f, f + 4]), 3)
    with pytest.raises(ValueError, match="self-intersecting"):
        volume.tet_mesh(crossing)


def test_tet_volume_alignment_and_validation() -> None:
    geom, cells, interior = _star_cube()
    per_cell_fiber = np.tile([0.0, 1.0, 0.0], (len(cells), 1))
    per_cell_moduli = np.tile([1000.0, 3000.0], (len(cells), 1))
    vol, report = volume.tet_volume(
        geom,
        cells=cells,
        interior_rest=interior,
        fiber=per_cell_fiber,
        cell_moduli_pa=per_cell_moduli,
    )
    assert report["cell_count"] == 24
    assert report["rest_quality"]["signed_volume_m3"] == pytest.approx(0.001, rel=1e-6)

    # Reordering geometry point rows with stable IDs preserves alignment via packing.from_volume.
    rev = np.arange(len(geom.point["id"]) - 1, -1, -1)
    inv = np.empty_like(rev)
    inv[rev] = np.arange(len(rev))
    reordered = Geometry.polygons(
        geom.point["position"][rev],
        inv[geom.corner["point"]],
        3,
        point_ids=geom.point["id"][rev],
    )
    packed = packing.from_volume(vol, reordered)
    assert packed["rest_surface_matches"] is True
    assert packed["cells"].shape == (24, 4)

    # Rejects flipped boundary and inverted rest cells.
    flipped_cells = [[a, b, d, c] for a, b, c, d in cells]
    with pytest.raises(ValueError, match="non-positive rest"):
        volume.tet_volume(geom, cells=flipped_cells, interior_rest=interior)

    wrong_boundary = Geometry.polygons(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
        [[0, 1, 2], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    with pytest.raises(ValueError, match="boundary must match"):
        volume.tet_volume(wrong_boundary, cells=[[0, 1, 2, 3]])


def test_tet_update_rest_pose_untangle_and_stage3_remesh() -> None:
    geom, cells, interior = _star_cube()
    per_cell_fiber = np.tile([0.0, 0.0, 1.0], (len(cells), 1))
    per_cell_moduli = np.tile([1500.0, 4500.0], (len(cells), 1))
    vol, _ = volume.tet_volume(
        geom,
        cells=cells,
        interior_rest=interior,
        fiber=per_cell_fiber,
        cell_moduli_pa=per_cell_moduli,
    )

    # 1. Identity update is a no-op.
    same, rep_same = volume.tet_update(vol, geom)
    assert rep_same["rest"]["stage"] == "none"
    assert rep_same["pose"]["stage"] == "none"
    np.testing.assert_array_equal(same.arrays["interior_rest"], vol.arrays["interior_rest"])

    # 2. Affine rest update reproduces transformed interior exactly.
    scale_vec = np.array([1.4, 0.8, 1.2], dtype=np.float32)
    shift = np.array([0.05, -0.02, 0.01], dtype=np.float32)
    affine_geom = geom.replace(point={"position": geom.point["position"] * scale_vec + shift})
    aff_vol, aff_rep = volume.tet_update(vol, affine_geom)
    assert aff_rep["rest"]["stage"] == "harmonic"
    assert aff_rep["remeshed"] is False
    expected_int = np.asarray(interior[0], dtype=np.float64) * scale_vec + shift
    np.testing.assert_allclose(aff_vol.arrays["interior_rest"][0], expected_int, atol=1e-6)

    # 3. Pose update solves directly from (rest, interior_rest) -> position with zero path drift.
    pose_a = geom.replace(
        point={
            "rest": geom.point["position"].copy(),
            "position": geom.point["position"] * np.array([1.2, 0.9, 1.0], np.float32),
        }
    )
    pose_b = geom.replace(
        point={
            "rest": geom.point["position"].copy(),
            "position": geom.point["position"] + np.array([0.0, 0.03, 0.0], np.float32),
        }
    )
    vol_a, _ = volume.tet_update(vol, pose_a)
    vol_ab, _ = volume.tet_update(vol_a, pose_b)
    vol_b, _ = volume.tet_update(vol, pose_b)
    np.testing.assert_allclose(vol_ab.arrays["interior_position"], vol_b.arrays["interior_position"], atol=1e-12)
    assert volume.tet_quality(vol, affine_geom)["rest_surface_matches"] is False

    # 4. Extreme boundary poke triggers Stage 2 Garanzha-Kaporin untangling to 0 inversions.
    poked_pos = geom.point["position"].copy()
    poked_pos[9] = np.array([0.05, 0.05, 0.015], dtype=np.float32)
    poked_geom = geom.replace(point={"position": poked_pos})

    untangled_vol, untangle_rep = volume.tet_update(vol, poked_geom, untangle_iters=32, on_inversion="error")
    assert untangle_rep["rest"]["stage"] == "untangle"
    assert untangle_rep["rest"]["inverted"] == 0
    assert untangle_rep["remeshed"] is False
    assert volume.tet_quality(untangled_vol, poked_geom)["rest"]["inverted"] == []

    # 5. With untangle_iters=0: error raises, warn warns, remesh triggers Stage 3 + field transfer.
    with pytest.raises(ValueError, match="inverted rest cell"):
        volume.tet_update(vol, poked_geom, untangle_iters=0, on_inversion="error")

    _, warn_rep = volume.tet_update(vol, poked_geom, untangle_iters=0, on_inversion="warn")
    assert warn_rep["rest"]["inverted"] > 0
    assert warn_rep["warnings"]

    remeshed_vol, remesh_rep = volume.tet_update(vol, poked_geom, untangle_iters=0, on_inversion="remesh")
    assert remesh_rep["remeshed"] is True
    assert remesh_rep["rest"]["stage"] == "remesh"
    assert remesh_rep["rest"]["inverted"] == 0
    new_t = remeshed_vol.value["cell_count"]
    assert remeshed_vol.arrays["fiber"].shape == (new_t, 3)
    assert remeshed_vol.arrays["cell_moduli_pa"].shape == (new_t, 2)
    np.testing.assert_allclose(remeshed_vol.arrays["fiber"], np.tile([0.0, 0.0, 1.0], (new_t, 1)), atol=1e-6)
    np.testing.assert_allclose(remeshed_vol.arrays["cell_moduli_pa"], np.tile([1500.0, 4500.0], (new_t, 1)))

    # 6. Simultaneous rest inversion + pose shift under on_inversion='warn' skips pose solve cleanly.
    poked_and_posed = geom.replace(
        point={
            "rest": poked_pos,
            "position": poked_pos + np.array([0.0, 0.02, 0.0], np.float32),
        }
    )
    _, both_rep = volume.tet_update(vol, poked_and_posed, untangle_iters=0, on_inversion="warn")
    assert both_rep["rest"]["inverted"] > 0
    assert both_rep["pose"]["stage"] == "skipped"
    assert any("skipped pose" in w for w in both_rep["warnings"])


def test_review_regressions_nonfinite_volume_stale_cage_and_signed_zero_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # P2: -0.0 and +0.0 produce identical surface_positions_digest.
    ids = np.array([0, 1, 2], dtype=np.uint64)
    pos_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    pos_neg = np.array([[-0.0, 0.0, -0.0], [1.0, -0.0, 0.0], [0.0, 1.0, -0.0]], dtype=np.float32)
    assert packing.surface_positions_digest(ids, pos_pos) == packing.surface_positions_digest(ids, pos_neg)

    # P1 #1: Binary BodyVolume with non-finite interior_position is rejected in Rust before solver launch.
    monkeypatch.setenv("KATA_STARK", str(tmp_path / "missing-helper"))
    geom, cells, interior = _star_cube()
    soft = simulate.soften(geom, material=SOLID)
    valid_vol, _ = volume.tet_volume(soft, cells=cells, interior_rest=interior)
    nan_vol = Data(
        value=dict(valid_vol.value),
        arrays=dict(valid_vol.arrays) | {"interior_position": np.array([[np.nan, 0.05, 0.05]], dtype=np.float64)},
    )
    with pytest.raises(ValueError, match=r"interior_position.*finite"):
        simulate.soft_solve(
            bodies={"part": {"fixed": [10, 11, 12]}},
            volumes=nan_vol,
            iterations=10,
            tolerance_n=1e-6,
            part=soft,
        )

    # P1 #4: cage_bind warns when Volume interior_position is stale relative to a moved cage surface.
    moved_cage = geom.replace(point={"position": geom.point["position"] + np.array([0.0, 0.0, 0.02], np.float32)})
    probe = Geometry.polygons([[0.05, 0.05, 0.05], [0.06, 0.05, 0.05], [0.05, 0.06, 0.05]], [0, 1, 2])
    _, bind_rep = deform.cage_bind(probe, moved_cage, volume=valid_vol)
    assert any("stale" in w and "tet_update" in w for w in bind_rep["warnings"])


@pytest.mark.solver
def test_full_character_recipe_tet_mesh_deform_update_soft_solve_cage_deform(tmp_path: Path) -> None:
    cage = simulate.soften(_quad_cube(0.0, 0.1, id_base=10), material=SOLID)
    render_pts = np.array(
        [[0.02, 0.02, 0.06], [0.08, 0.02, 0.06], [0.08, 0.08, 0.06], [0.02, 0.08, 0.06]],
        dtype=np.float32,
    )
    render_quad = Geometry.polygons(render_pts, [[0, 1, 2, 3]], 4, point_ids=[500, 501, 502, 503]).replace(
        point={"rest": render_pts.copy()},
        corner={"uv": [[0, 0], [1, 0], [1, 1], [0, 1]]},
    )
    lib = kata.Library(tmp_path / "lib")
    cage_a = lib.add("cage", cage, kind="geometry", source="test", author="test", license="MIT")
    quad_a = lib.add("quad", render_quad, kind="geometry", source="test", author="test", license="MIT")

    # Full pipeline: tet_mesh -> cage_bind -> deform -> tet_update -> soft_solve -> cage_deform.
    ch = (
        kata.Character(lib)
        .apply(source.load, "cage", value=cage_a)
        .apply(source.load, "quad", value=quad_a)
        .apply(volume.tet_mesh, "vol", id="mesh", geometry="cage", max_edge_m=0.05)
        .apply(deform.cage_bind, "bind", id="bind", geometry="quad", cage="cage", volume="vol")
        .apply(
            deform.deform_field,
            "field",
            id="field",
            terms=[
                {
                    "at": {"point": [0.05, 0.05, 0.05]},
                    "extent": 1.0,
                    "falloff": [0.5, 1.0],
                    "scale": [0.1, 0.0, 0.0],
                }
            ],
        )
        .apply(deform.deform, "cage", id="edit_cage", field="field")
        .apply(volume.tet_update, "vol", id="update_vol", volume="vol", geometry="cage")
        .apply(
            simulate.soft_solve,
            {"cage": "sim/cage"},
            id="sim",
            bodies={"cage": {"fixed": [10, 11, 12, 13], "density_kg_m3": 500.0}},
            volumes="vol",
            gravity=[0.0, 0.0, -9.81],
            iterations=120,
            tolerance_n=1e-6,
            cage="cage",
        )
        .apply(deform.cage_deform, "quad", id="follow_sim", binding="bind", cage="sim/cage")
    )

    out = ch["quad"]
    assert isinstance(out, Geometry)
    np.testing.assert_array_equal(out.face["size"], render_quad.face["size"])
    np.testing.assert_array_equal(out.corner["uv"], render_quad.corner["uv"])
    # Stretched in X by deform, sagged in -Z by gravity in soft_solve.
    assert float(out.point["position"][:, 2].mean()) < float(render_quad.point["position"][:, 2].mean()) - 1e-4

    # Also verify cage_deform accepts updated Volume Data directly (without soft_solve).
    vol_updated = ch["vol"]
    bind_data = ch["bind"]
    assert isinstance(vol_updated, Data)
    assert isinstance(bind_data, Data)
    direct_out, direct_rep = deform.cage_deform(render_quad, bind_data, vol_updated)
    assert direct_rep["moved"] == 4
    assert float(np.ptp(direct_out.point["position"][:, 0])) > float(np.ptp(render_quad.point["position"][:, 0])) + 1e-3

    # Save, wipe cache, reopen -> bit-for-bit identical rebuild.
    saved = tmp_path / "saved"
    kata.save(ch, saved)
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)
    rebuilt_quad = rebuilt["quad"]
    assert isinstance(rebuilt_quad, Geometry)
    np.testing.assert_array_equal(rebuilt_quad.point["position"], out.point["position"])


def _curved_torso_cylinder(
    *,
    radius: float = 0.14,
    rings: int = 9,
    sides: int = 16,
    id_base: int = (1 << 63) + 100,
) -> Geometry:
    """Open curved torso cylinder along Y with a tagged front-chest region and high uint64 IDs."""
    ys = np.linspace(-0.2, 0.2, rings, dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False, dtype=np.float32)
    positions = np.array(
        [[radius * np.cos(a), y, radius * np.sin(a)] for y in ys for a in angles],
        dtype=np.float32,
    )
    quads: list[list[int]] = []
    chest_mask: list[bool] = []
    for r in range(rings - 1):
        for s in range(sides):
            sn = (s + 1) % sides
            a, b = r * sides + s, r * sides + sn
            c, d = (r + 1) * sides + s, (r + 1) * sides + sn
            quads.append([a, c, d, b])
            in_y = 2 <= r <= rings - 4
            in_front = s < sides // 4 or s >= sides - sides // 4
            chest_mask.append(in_y and in_front)
    point_ids = np.arange(id_base, id_base + len(positions), dtype=np.uint64)
    face_ids = np.arange(id_base + 10_000, id_base + 10_000 + len(quads), dtype=np.uint64)
    return Geometry.polygons(positions, quads, 4, point_ids=point_ids, face_ids=face_ids).replace(
        face={"region/chest": np.array(chest_mask, dtype=bool), "region/empty": np.zeros(len(quads), dtype=bool)}
    )


def test_enclosing_cage_closed_surface_tet_mesh_and_cage_bind_full_coverage() -> None:
    cube = _quad_cube(-0.05, 0.05, id_base=(1 << 63) + 50)
    cage, report = volume.enclosing_cage(cube, outer_margin_m=0.01, smooth_iters=2)
    assert report["watertight"] is True
    assert report["open_edges"] == 0
    assert report["enclosed_points"] == 8
    assert report["total_selected_points"] == 8
    assert report["coverage"] == pytest.approx(1.0)
    assert report["min_clearance_m"] > 0.002
    assert report["points"] == len(cage.point["position"])
    assert report["faces"] == len(cage.face["size"])

    vol, tet_rep = volume.tet_mesh(cage, max_edge_m=0.05)
    assert tet_rep["rest_quality"]["inverted"] == []
    _, bind_rep = deform.cage_bind(cube, cage, volume=vol)
    assert bind_rep["bound"] == 8
    assert bind_rep["inside"] == 8
    assert bind_rep["exterior"] == 0

    refined, ref_rep = volume.enclosing_cage(cube, outer_margin_m=0.01, smooth_iters=1, target_edge_m=0.04)
    assert ref_rep["watertight"] is True
    assert ref_rep["open_edges"] == 0
    assert ref_rep["coverage"] == pytest.approx(1.0)
    assert ref_rep["faces"] > report["faces"]
    ref_tris = packing.triangles(refined)
    ref_pos = refined.point["position"].astype(np.float64)
    edges = np.concatenate([ref_tris[:, [0, 1]], ref_tris[:, [1, 2]], ref_tris[:, [2, 0]]], axis=0)
    max_edge = float(np.linalg.norm(ref_pos[edges[:, 1]] - ref_pos[edges[:, 0]], axis=1).max())
    assert max_edge <= 0.042


def test_enclosing_cage_open_curved_patch_selectors_and_full_pipeline() -> None:
    torso = _curved_torso_cylinder()
    chest_face_mask = torso.face["region/chest"]
    chest_face_ids = torso.face["id"][chest_face_mask]
    chest_tris = packing.triangles(torso)[chest_face_mask[packing.triangle_faces(torso)]]
    chest_point_ids = torso.point["id"][np.unique(chest_tris.ravel())]

    selectors: tuple[dict[str, Any], ...] = (
        {"region": "chest"},
        {"faces": chest_face_ids},
        {"ids": chest_point_ids},
    )
    for selector in selectors:
        _cage, rep = volume.enclosing_cage(
            torso,
            outer_margin_m=0.008,
            inner_margin_m=0.008,
            smooth_iters=2,
            **selector,
        )
        assert rep["watertight"] is True
        assert rep["open_edges"] == 0
        assert rep["coverage"] == pytest.approx(1.0)
        assert rep["enclosed_points"] == rep["total_selected_points"]
        assert rep["min_clearance_m"] > 0.001

    # Full pipeline: enclosing_cage -> tet_mesh -> cage_bind(region="chest") -> cage_deform.
    chest_cage, chest_rep = volume.enclosing_cage(torso, region="chest", outer_margin_m=0.01, inner_margin_m=0.01)
    assert chest_rep["watertight"] is True
    assert chest_rep["coverage"] == pytest.approx(1.0)

    vol, tet_rep = volume.tet_mesh(chest_cage, max_edge_m=0.04)
    assert tet_rep["rest_quality"]["inverted"] == []
    binding, bind_rep = deform.cage_bind(torso, chest_cage, volume=vol, region="chest")
    assert bind_rep["bound"] == len(chest_point_ids)
    assert bind_rep["inside"] == bind_rep["bound"]
    assert bind_rep["exterior"] == 0

    shifted_cage = chest_cage.replace(
        point={"position": chest_cage.point["position"] + np.array([0.02, 0.0, 0.0], dtype=np.float32)}
    )
    shifted_vol, _ = volume.tet_update(vol, shifted_cage)
    deformed, def_rep = deform.cage_deform(torso, binding, shifted_vol)
    assert def_rep["moved"] == len(chest_point_ids)
    assert def_rep["warnings"] == []
    chest_rows = np.unique(chest_tris.ravel())
    unselected = np.setdiff1d(np.arange(len(torso.point["position"])), chest_rows)
    np.testing.assert_allclose(
        deformed.point["position"][chest_rows] - torso.point["position"][chest_rows],
        np.tile([0.02, 0.0, 0.0], (len(chest_rows), 1)),
        atol=1e-4,
    )
    np.testing.assert_array_equal(deformed.point["position"][unselected], torso.point["position"][unselected])


def test_enclosing_cage_validation() -> None:
    torso = _curved_torso_cylinder()
    chest_fids = torso.face["id"][torso.face["region/chest"]]
    first_pid = int(torso.point["id"][0])

    with pytest.raises(ValueError, match="at most one"):
        volume.enclosing_cage(torso, region="chest", faces=chest_fids)
    with pytest.raises(ValueError, match="at most one"):
        volume.enclosing_cage(torso, region="chest", ids=[first_pid])
    with pytest.raises(ValueError, match="outer_margin_m"):
        volume.enclosing_cage(torso, outer_margin_m=0.0)
    with pytest.raises(ValueError, match="inner_margin_m"):
        volume.enclosing_cage(torso, inner_margin_m=-0.01)
    with pytest.raises(ValueError, match="target_edge_m"):
        volume.enclosing_cage(torso, target_edge_m=np.nan)
    with pytest.raises(ValueError, match="smooth_iters"):
        volume.enclosing_cage(torso, smooth_iters=-1)
    with pytest.raises(ValueError, match="smooth_iters"):
        volume.enclosing_cage(torso, smooth_iters=True)
    with pytest.raises(TypeError, match="bool"):
        volume.enclosing_cage(torso, outer_margin_m=True)
    with pytest.raises(ValueError, match="no region"):
        volume.enclosing_cage(torso, region="missing")
    with pytest.raises(ValueError, match="selects no faces"):
        volume.enclosing_cage(torso, region="empty")
    with pytest.raises(ValueError, match="unknown point ID"):
        volume.enclosing_cage(torso, ids=[first_pid - 1])
    with pytest.raises(ValueError, match="unknown face ID"):
        volume.enclosing_cage(torso, faces=[int(torso.face["id"][0]) - 1])
    with pytest.raises(ValueError, match="unknown face ID"):
        volume.enclosing_cage(torso, faces=[int(torso.face["id"][-1]) + 1])
    with pytest.raises(ValueError, match="must not be empty"):
        volume.enclosing_cage(torso, ids=[])
    with pytest.raises(TypeError, match="integer IDs"):
        volume.enclosing_cage(torso, ids=[True])


def test_enclosing_cage_cold_replay(tmp_path: Path) -> None:
    torso = _curved_torso_cylinder()
    lib = kata.Library(tmp_path / "lib")
    torso_a = lib.add("torso", torso, kind="geometry", source="test", author="test", license="MIT")
    ch = (
        kata.Character(lib)
        .apply(source.load, "torso", value=torso_a)
        .apply(
            volume.enclosing_cage,
            "cage",
            id="make_cage",
            geometry="torso",
            region="chest",
            outer_margin_m=0.01,
            inner_margin_m=0.01,
            smooth_iters=2,
        )
        .apply(volume.tet_mesh, "vol", id="mesh_cage", geometry="cage", max_edge_m=0.04)
        .apply(deform.cage_bind, "bind", id="bind_chest", geometry="torso", cage="cage", volume="vol", region="chest")
    )
    saved = tmp_path / "saved_enclosing"
    kata.save(ch, saved)
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)
    cage_a = ch["cage"]
    cage_b = rebuilt["cage"]
    assert isinstance(cage_a, Geometry)
    assert isinstance(cage_b, Geometry)
    np.testing.assert_array_equal(cage_a.point["position"], cage_b.point["position"])
    bind_a = ch["bind"]
    bind_b = rebuilt["bind"]
    assert isinstance(bind_a, Data)
    assert isinstance(bind_b, Data)
    np.testing.assert_array_equal(bind_a.arrays["weights"], bind_b.arrays["weights"])


def test_enclosing_cage_rejects_bowtie_pinch_and_inconsistent_winding() -> None:
    # Bowtie open surface: two triangles sharing a single pinch boundary vertex 0.
    bowtie = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.05, 0.1, 0.0], [-0.1, 0.0, 0.0], [-0.05, -0.1, 0.0]],
        [[0, 1, 2], [0, 3, 4]],
        3,
    )
    with pytest.raises(ValueError, match="non-manifold pinch"):
        volume.enclosing_cage(bowtie)

    # Interior pinch vertex: two closed tetrahedra sharing only vertex 0.
    pinched_tets = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 0.1],
            [-0.1, 0.0, 0.0],
            [0.0, -0.1, 0.0],
            [0.0, 0.0, -0.1],
        ],
        [
            [0, 2, 1],
            [0, 1, 3],
            [0, 3, 2],
            [1, 2, 3],
            [0, 4, 5],
            [0, 5, 6],
            [0, 6, 4],
            [4, 6, 5],
        ],
        3,
    )
    with pytest.raises(ValueError, match="non-manifold pinch"):
        volume.enclosing_cage(pinched_tets)

    # Inconsistent winding: adjacent triangles traversing shared edge (0, 1) in the same direction.
    bad_winding = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.05, 0.1, 0.0], [0.05, -0.1, 0.0]],
        [[0, 1, 2], [0, 1, 3]],
        3,
    )
    with pytest.raises(ValueError, match="inconsistent winding"):
        volume.enclosing_cage(bad_winding)


def test_gmsh_tetrahedralize_validates_sizing_params() -> None:
    from kata.kernels import tet  # noqa: PLC0415

    pts = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], dtype=np.float64)
    tris = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)

    for bad_max in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_edge_m"):
            tet.tetrahedralize(pts, tris, max_edge_m=bad_max)
    for bad_min in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_edge_m"):
            tet.tetrahedralize(pts, tris, min_edge_m=bad_min)
    with pytest.raises(ValueError, match="min_edge_m"):
        tet.tetrahedralize(pts, tris, min_edge_m=0.05, max_edge_m=0.02)
    for bad_factor in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="size_factor"):
            tet.tetrahedralize(pts, tris, size_factor=bad_factor)
    with pytest.raises(TypeError, match="max_edge_m"):
        tet.tetrahedralize(pts, tris, max_edge_m=True)


def _closed_cylinder(n_ring: int = 12, radius: float = 0.05, height: float = 0.2) -> Geometry:
    angles = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    bottom = np.column_stack([radius * np.cos(angles), np.zeros(n_ring), radius * np.sin(angles)])
    top = np.column_stack([radius * np.cos(angles), np.full(n_ring, height), radius * np.sin(angles)])
    centers = np.array([[0.0, 0.0, 0.0], [0.0, height, 0.0]])
    pts = np.vstack([bottom, top, centers]).astype(np.float32)
    bot_c = 2 * n_ring
    top_c = 2 * n_ring + 1
    tris: list[list[int]] = []
    for i in range(n_ring):
        j = (i + 1) % n_ring
        tris.append([i, n_ring + j, j])
        tris.append([i, n_ring + i, n_ring + j])
        tris.append([bot_c, i, j])
        tris.append([top_c, n_ring + j, n_ring + i])
    return Geometry.polygons(pts, tris, 3)


def test_tet_mesh_is_deterministic_silent_and_cold_replays_bit_identical(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cyl = _closed_cylinder()
    first_vol, first_rep = volume.tet_mesh(cyl, max_edge_m=0.05)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert first_rep["interior_count"] > 0
    assert first_rep["cell_count"] > 0

    for _ in range(4):
        vol_i, rep_i = volume.tet_mesh(cyl, max_edge_m=0.05)
        assert rep_i["interior_count"] == first_rep["interior_count"]
        assert rep_i["cell_count"] == first_rep["cell_count"]
        np.testing.assert_array_equal(vol_i.arrays["cells"], first_vol.arrays["cells"])
        np.testing.assert_array_equal(vol_i.arrays["interior_rest"], first_vol.arrays["interior_rest"])
    assert capsys.readouterr().out == ""

    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("cyl", cyl, kind="geometry", source="test", author="test", license="MIT")
    ch = (
        kata.Character(lib)
        .apply(source.load, "cyl", id="load", value=asset)
        .apply(volume.tet_mesh, "vol", id="tet", geometry="cyl", max_edge_m=0.05)
    )
    saved = tmp_path / "saved"
    kata.save(ch, saved, cache="none")
    rebuilt = kata.open(saved, lib)
    orig_v = ch["vol"]
    rebuilt_v = rebuilt["vol"]
    assert isinstance(orig_v, Data)
    assert isinstance(rebuilt_v, Data)
    np.testing.assert_array_equal(rebuilt_v.arrays["cells"], orig_v.arrays["cells"])
    np.testing.assert_array_equal(rebuilt_v.arrays["interior_rest"], orig_v.arrays["interior_rest"])


def test_hand_edited_volume_data_without_digests_is_accepted_and_bounds_checked() -> None:
    geom, cells, interior = _star_cube()
    surf_pos = geom.point["position"].astype(np.float64)
    hand_vol = Data(
        value={"kind": "volume"},
        arrays={
            "surface_point_id": geom.point["id"],
            "surface_rest": surf_pos,
            "surface_position": surf_pos,
            "cells": np.asarray(cells, dtype=np.uint32),
            "interior_rest": np.asarray(interior, dtype=np.float64),
            "interior_position": np.asarray(interior, dtype=np.float64),
            "fiber": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        },
    )

    packed = packing.from_volume(hand_vol, geom)
    assert packed["cells"].shape == (24, 4)
    assert packed["rest_surface_matches"] is True
    qual = volume.tet_quality(hand_vol, geom)
    assert qual["surface_count"] == len(geom.point["id"])
    assert qual["interior_count"] == 1
    assert qual["cell_count"] == 24
    assert qual["rest"]["inverted"] == []

    # Out-of-bounds cell index on a hand-edited volume is rejected clearly.
    bad_cells = np.asarray(cells, dtype=np.uint32).copy()
    bad_cells[0, 0] = 999
    bad_vol = Data(value={"kind": "volume"}, arrays=dict(hand_vol.arrays) | {"cells": bad_cells})
    with pytest.raises(ValueError, match="out of range"):
        packing.from_volume(bad_vol, geom)

    # Explicit mismatched surface_topology_digest is still rejected.
    stale_vol = Data(value={"kind": "volume", "surface_topology_digest": "0" * 16}, arrays=dict(hand_vol.arrays))
    with pytest.raises(ValueError, match="surface topology does not match"):
        packing.from_volume(stale_vol, geom)


def test_from_volume_validates_hand_edited_array_shapes() -> None:
    geom, cells, interior = _star_cube()
    surf_pos = geom.point["position"].astype(np.float64)
    base_arrays: dict[str, Any] = {
        "surface_point_id": geom.point["id"],
        "surface_rest": surf_pos,
        "surface_position": surf_pos,
        "cells": np.asarray(cells, dtype=np.uint32),
        "interior_rest": np.asarray(interior, dtype=np.float64),
        "interior_position": np.asarray(interior, dtype=np.float64),
        "fiber": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    }

    bad_cases: list[tuple[dict[str, Any], str]] = [
        # Mismatched interior_position vs interior_rest row count.
        ({"interior_position": np.zeros((2, 3), dtype=np.float64)}, "interior_position shape"),
        # Wrong ndim or column width before reshaping.
        ({"cells": np.asarray(cells, dtype=np.uint32).ravel()}, r"volume cells must have shape \(N, 4\)"),
        ({"cells": np.zeros((4, 3), dtype=np.uint32)}, r"volume cells must have shape \(N, 4\)"),
        ({"interior_rest": np.zeros((3,), dtype=np.float64)}, r"volume interior_rest must have shape \(N, 3\)"),
        ({"interior_rest": np.zeros((1, 2), dtype=np.float64)}, r"volume interior_rest must have shape \(N, 3\)"),
        ({"interior_position": np.zeros((3,), dtype=np.float64)}, r"volume interior_position must have shape \(N, 3\)"),
        ({"surface_rest": surf_pos.ravel()}, r"volume surface_rest must have shape \(N, 3\)"),
        ({"surface_position": surf_pos[:, :2]}, r"volume surface_position must have shape \(N, 3\)"),
        # Row-count mismatch on surface_rest / surface_position even when vol_ids == geom_ids.
        ({"surface_rest": surf_pos[:-1]}, "volume surface_rest has"),
        ({"surface_position": surf_pos[:-1]}, "volume surface_position has"),
        # Wrong cell_moduli_pa shape or row count.
        ({"cell_moduli_pa": np.ones((len(cells), 3), dtype=np.float64)}, r"volume cell_moduli_pa must have shape"),
        ({"cell_moduli_pa": np.ones((len(cells) - 1, 2), dtype=np.float64)}, "volume cell_moduli_pa has"),
    ]
    for override, pattern in bad_cases:
        bad = Data(value={"kind": "volume"}, arrays=base_arrays | override)
        with pytest.raises(ValueError, match=pattern):
            packing.from_volume(bad, geom)


def _ringed_cylinder(n_ring: int = 10, n_levels: int = 7, radius: float = 0.04, height: float = 0.24) -> Geometry:
    angles = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    ys = np.linspace(0.0, height, n_levels)
    rings = [np.column_stack([radius * np.cos(angles), np.full(n_ring, y), radius * np.sin(angles)]) for y in ys]
    centers = np.array([[0.0, 0.0, 0.0], [0.0, height, 0.0]])
    pts = np.vstack([*rings, centers]).astype(np.float32)
    bot_c = n_levels * n_ring
    top_c = bot_c + 1
    tris: list[list[int]] = []
    for lv in range(n_levels - 1):
        base = lv * n_ring
        nxt = (lv + 1) * n_ring
        for i in range(n_ring):
            j = (i + 1) % n_ring
            tris.append([base + i, nxt + j, base + j])
            tris.append([base + i, nxt + i, nxt + j])
    top_base = (n_levels - 1) * n_ring
    for i in range(n_ring):
        j = (i + 1) % n_ring
        tris.append([bot_c, i, j])
        tris.append([top_c, top_base + j, top_base + i])
    return Geometry.polygons(pts, tris, 3)


def test_moduli_from_pins_gradient_groups_and_reordering() -> None:
    cyl = _ringed_cylinder(n_ring=10, n_levels=7, radius=0.04, height=0.24)
    high_ids = np.arange((1 << 63) + 100, (1 << 63) + 100 + len(cyl.point["position"]), dtype=np.uint64)
    cyl = cyl.replace(point={"id": high_ids})
    vol, _ = volume.tet_mesh(cyl, max_edge_m=0.04)

    ys = cyl.point["position"][:, 1]
    bottom_pins = cyl.point["id"][ys < 1e-4]
    top_pins = cyl.point["id"][ys > 0.24 - 1e-4]
    pin_m = [40_000.0, 120_000.0]
    core_m = [4_000.0, 12_000.0]

    graded_flat, rep_flat = volume.moduli_from_pins(
        vol,
        cyl,
        pins=np.concatenate([bottom_pins, top_pins]),
        pin_moduli_pa=pin_m,
        core_moduli_pa=core_m,
        transition_m=0.07,
    )
    graded_groups, rep_groups = volume.moduli_from_pins(
        vol,
        cyl,
        pins=[bottom_pins.tolist(), top_pins.tolist()],
        pin_moduli_pa=pin_m,
        core_moduli_pa=core_m,
        transition_m=0.07,
    )
    np.testing.assert_array_equal(graded_flat.arrays["cell_moduli_pa"], graded_groups.arrays["cell_moduli_pa"])
    assert rep_flat == rep_groups
    assert rep_flat["pin_count"] == len(bottom_pins) + len(top_pins)
    assert rep_flat["cell_count"] == vol.value["cell_count"]
    assert 0 < rep_flat["pinned_tets"] < rep_flat["cell_count"]
    assert rep_flat["min_mu_pa"] == pytest.approx(core_m[0])
    assert rep_flat["max_mu_pa"] <= pin_m[0] + 1e-9
    assert rep_flat["max_mu_pa"] > core_m[0] * 5.0
    assert rep_flat["min_kappa_pa"] == pytest.approx(core_m[1])
    assert rep_flat["max_kappa_pa"] <= pin_m[1] + 1e-9

    # Monotonic stiffness decrease from pinned ends (y ~ 0 / 0.24) toward mid-core (y ~ 0.12).
    all_pts = np.vstack([cyl.point["position"].astype(np.float64), graded_flat.arrays["interior_rest"]])
    centroids_y = all_pts[graded_flat.arrays["cells"]].mean(axis=1)[:, 1]
    dist_from_ends = np.minimum(centroids_y, 0.24 - centroids_y)
    mu = graded_flat.arrays["cell_moduli_pa"][:, 0]
    near_end = mu[dist_from_ends < 0.025]
    mid_band = mu[(dist_from_ends >= 0.03) & (dist_from_ends <= 0.06)]
    far_core = mu[dist_from_ends > 0.095]
    assert len(near_end) > 0
    assert len(mid_band) > 0
    assert len(far_core) > 0
    assert float(near_end.mean()) > float(mid_band.mean()) > float(far_core.mean())
    np.testing.assert_allclose(far_core, core_m[0], rtol=1e-9)

    # Reordered geometry point rows with stable IDs preserve identical cell moduli.
    rev = np.arange(len(cyl.point["id"]) - 1, -1, -1)
    inv = np.empty_like(rev)
    inv[rev] = np.arange(len(rev))
    reordered = Geometry.polygons(
        cyl.point["position"][rev],
        inv[cyl.corner["point"]],
        3,
        point_ids=cyl.point["id"][rev],
    )
    graded_rev, _ = volume.moduli_from_pins(
        vol,
        reordered,
        pins=[bottom_pins.tolist(), top_pins.tolist()],
        pin_moduli_pa=pin_m,
        core_moduli_pa=core_m,
        transition_m=0.07,
    )
    np.testing.assert_allclose(graded_rev.arrays["cell_moduli_pa"], graded_flat.arrays["cell_moduli_pa"], atol=1e-12)

    # Softer pins than core also transition cleanly in reverse.
    soft_pins, rep_soft = volume.moduli_from_pins(
        vol,
        cyl,
        pins=bottom_pins,
        pin_moduli_pa=core_m,
        core_moduli_pa=pin_m,
        transition_m=0.07,
    )
    assert rep_soft["min_mu_pa"] >= core_m[0] - 1e-9
    assert rep_soft["max_mu_pa"] == pytest.approx(pin_m[0])
    assert soft_pins.arrays["cell_moduli_pa"].shape == (vol.value["cell_count"], 2)


def test_moduli_from_pins_validation() -> None:
    geom, cells, interior = _star_cube()
    vol, _ = volume.tet_volume(geom, cells=cells, interior_rest=interior)
    valid = {"pin_moduli_pa": [5000.0, 15000.0], "core_moduli_pa": [1000.0, 3000.0], "transition_m": 0.05}

    with pytest.raises(ValueError, match="must not be empty"):
        volume.moduli_from_pins(vol, geom, pins=[], **valid)
    with pytest.raises(ValueError, match="unknown point ID"):
        volume.moduli_from_pins(vol, geom, pins=[999], **valid)
    with pytest.raises(TypeError, match="integer IDs"):
        volume.moduli_from_pins(vol, geom, pins=[True], **valid)
    with pytest.raises(ValueError, match="pins"):
        volume.moduli_from_pins(vol, geom, pins="10", **valid)
    with pytest.raises(ValueError, match="transition_m"):
        volume.moduli_from_pins(vol, geom, pins=[10], **(valid | {"transition_m": 0.0}))
    with pytest.raises(ValueError, match="transition_m"):
        volume.moduli_from_pins(vol, geom, pins=[10], **(valid | {"transition_m": float("nan")}))
    with pytest.raises(TypeError, match="bool"):
        volume.moduli_from_pins(vol, geom, pins=[10], **(valid | {"transition_m": True}))
    with pytest.raises(ValueError, match="pin_moduli_pa"):
        volume.moduli_from_pins(vol, geom, pins=[10], **(valid | {"pin_moduli_pa": [0.0, 15000.0]}))
    with pytest.raises(ValueError, match="core_moduli_pa"):
        volume.moduli_from_pins(vol, geom, pins=[10], **(valid | {"core_moduli_pa": [1000.0]}))
    with pytest.raises(ValueError, match="core_moduli_pa"):
        volume.moduli_from_pins(vol, geom, pins=[10], **(valid | {"core_moduli_pa": [1000.0, float("inf")]}))


def _uipc_cuda_available() -> bool:
    import ctypes  # noqa: PLC0415
    import importlib  # noqa: PLC0415
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    explicit = os.environ.get("KATA_UIPC_PYTHON")
    if explicit:
        probe = (
            "import ctypes, sys, uipc;"
            "lib = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1');"
            "assert lib.cuInit(0) == 0;"
            "c = ctypes.c_int(0);"
            "assert lib.cuDeviceGetCount(ctypes.byref(c)) == 0 and c.value > 0"
        )
        ok = subprocess.run([explicit, "-c", probe], check=False, capture_output=True).returncode == 0  # noqa: S603
    else:
        try:
            importlib.import_module("uipc")
            lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
            count = ctypes.c_int(0)
            ok = bool(lib.cuInit(0) == 0 and lib.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0)
        except Exception:  # noqa: BLE001
            ok = False
    if os.environ.get("KATA_REQUIRE_UIPC") and not ok:
        msg = "KATA_REQUIRE_UIPC is set but pyuipc/CUDA is unavailable"
        raise AssertionError(msg)
    return ok


@pytest.mark.solver
def test_moduli_from_pins_stiffens_soft_solve_deflection() -> None:
    geom, cells, interior = _star_cube()
    soft = simulate.soften(geom, material={"kind": "solid", "mu_pa": 1200.0, "kappa_pa": 3600.0})
    base_vol, _ = volume.tet_volume(soft, cells=cells, interior_rest=interior)
    bottom_ids = [10, 11, 12, 13, 18]
    stiff_vol, _ = volume.moduli_from_pins(
        base_vol,
        soft,
        pins=bottom_ids,
        pin_moduli_pa=[12_000.0, 36_000.0],
        core_moduli_pa=[1200.0, 3600.0],
        transition_m=0.08,
    )

    # Stark solves exact quasi-static equilibrium on the heavy 1200 Pa cube to 1e-6 N.
    bodies = {"part": {"fixed": bottom_ids, "density_kg_m3": 1000.0}}
    soft_res, soft_rep = simulate.soft_solve(
        bodies=bodies,
        volumes=base_vol,
        gravity=[9.81, 0.0, 0.0],
        iterations=120,
        tolerance_n=1e-6,
        backend="stark",
        part=soft,
    )
    stiff_res, stiff_rep = simulate.soft_solve(
        bodies=bodies,
        volumes=stiff_vol,
        gravity=[9.81, 0.0, 0.0],
        iterations=120,
        tolerance_n=1e-6,
        backend="stark",
        part=soft,
    )
    assert soft_rep["solver"]["name"] == "stark"
    assert soft_rep["progress"]["converged"]
    assert stiff_rep["progress"]["converged"]
    # Top face center (row 9) deflects less in +X when pinned zone is stiffened.
    assert float(stiff_res["part"].arrays["position"][9, 0]) < float(soft_res["part"].arrays["position"][9, 0]) - 1e-4

    if _uipc_cuda_available():
        # uipc advances dynamic BDF1 steps; lower density keeps settling within 120 frames at 1e-6 N.
        uipc_bodies = {"part": {"fixed": bottom_ids, "density_kg_m3": 300.0}}
        u_soft_res, u_soft_rep = simulate.soft_solve(
            bodies=uipc_bodies,
            volumes=base_vol,
            gravity=[9.81, 0.0, 0.0],
            iterations=120,
            tolerance_n=1e-6,
            backend="uipc",
            part=soft,
        )
        u_stiff_res, u_stiff_rep = simulate.soft_solve(
            bodies=uipc_bodies,
            volumes=stiff_vol,
            gravity=[9.81, 0.0, 0.0],
            iterations=120,
            tolerance_n=1e-6,
            backend="uipc",
            part=soft,
        )
        assert u_soft_rep["solver"]["name"] == "uipc"
        assert u_stiff_rep["solver"]["name"] == "uipc"
        assert u_soft_rep["progress"]["converged"]
        assert u_stiff_rep["progress"]["converged"]
        assert (
            float(u_stiff_res["part"].arrays["position"][9, 0])
            < float(u_soft_res["part"].arrays["position"][9, 0]) - 1e-4
        )


def test_moduli_from_pins_named_selection_parity() -> None:
    geom, cells, interior = _star_cube()
    # Bottom square vertices are rows 0..3 (IDs 10..13) plus face center row 8 (ID 18); bottom triangles are faces 0..3.
    bottom_face_mask = np.zeros(len(geom.face["size"]), dtype=bool)
    bottom_face_mask[:4] = True
    tagged = geom.replace(
        face={"region/bottom_cap": bottom_face_mask},
        edge={"point": np.array([[4, 5]], dtype=np.uint32), "region/top_edge": np.array([True])},
    )
    vol, _ = volume.tet_volume(tagged, cells=cells, interior_rest=interior)
    valid: dict[str, Any] = {
        "pin_moduli_pa": [5000.0, 15000.0],
        "core_moduli_pa": [1000.0, 3000.0],
        "transition_m": 0.05,
    }

    ref, rep_ref = volume.moduli_from_pins(vol, tagged, pins=[10, 11, 12, 13, 18], **valid)
    for named_pins in ("bottom_cap", "region/bottom_cap", ["bottom_cap"]):
        out, rep = volume.moduli_from_pins(vol, tagged, pins=named_pins, **valid)
        np.testing.assert_array_equal(out.arrays["cell_moduli_pa"], ref.arrays["cell_moduli_pa"])
        assert rep == rep_ref

    ref_both, rep_both = volume.moduli_from_pins(vol, tagged, pins=[[10, 11, 12, 13, 18], [14, 15]], **valid)
    for nested_pins in (["bottom_cap", "top_edge"], [["bottom_cap"], ["top_edge"]], [["bottom_cap"], [14, 15]]):
        out_both, rep_out = volume.moduli_from_pins(vol, tagged, pins=nested_pins, **valid)
        np.testing.assert_array_equal(out_both.arrays["cell_moduli_pa"], ref_both.arrays["cell_moduli_pa"])
        assert rep_out == rep_both

    with pytest.raises(ValueError, match=r"did you mean 'bottom_cap'\?"):
        volume.moduli_from_pins(vol, tagged, pins="bottom_cp", **valid)
    for bad_type in (b"bottom_cap", {"pins": [10]}, True, np.array([b"bottom_cap"])):
        with pytest.raises(TypeError, match="pins"):
            volume.moduli_from_pins(vol, tagged, pins=bad_type, **valid)

    # Object and Unicode 1D ndarrays resolve cleanly; 0D ndarrays are rejected cleanly.
    out_obj, _ = volume.moduli_from_pins(vol, tagged, pins=np.array(["bottom_cap", 14, 15], dtype=object), **valid)
    np.testing.assert_array_equal(out_obj.arrays["cell_moduli_pa"], ref_both.arrays["cell_moduli_pa"])
    out_u, _ = volume.moduli_from_pins(vol, tagged, pins=np.array(["bottom_cap"]), **valid)
    np.testing.assert_array_equal(out_u.arrays["cell_moduli_pa"], ref.arrays["cell_moduli_pa"])
    with pytest.raises(ValueError, match="1D"):
        volume.moduli_from_pins(vol, tagged, pins=np.array("bottom_cap"), **valid)
    with pytest.raises(ValueError, match="1D"):
        volume.moduli_from_pins(vol, tagged, pins=[np.array("bottom_cap")], **valid)
