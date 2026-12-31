"""Tests for parting-isolated vector heat, blue-noise scatter, guide interpolation, clumping, and alignment."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata import Geometry
from kata.algorithms import curve, surface

if TYPE_CHECKING:
    from pathlib import Path


def _grid_sheet(nx: int = 6, ny: int = 4, *, with_uv: bool = True) -> Geometry:
    pts = [[float(i), float(j), 0.0] for j in range(ny + 1) for i in range(nx + 1)]
    tris: list[list[int]] = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b = a + 1
            c = (j + 1) * (nx + 1) + i + 1
            d = c - 1
            tris.extend(([a, b, c], [a, c, d]))
    geom = Geometry.polygons(pts, tris)
    if with_uv:
        corners = geom.corner["point"]
        uvs = np.stack(
            [
                geom.point["position"][corners, 0] / float(nx),
                geom.point["position"][corners, 1] / float(ny),
            ],
            axis=1,
        ).astype(np.float32)
        geom = geom.replace(corner={"uv": uvs})
    return geom


def _dome_mesh(rings: int = 8, sectors: int = 16, radius: float = 0.12) -> Geometry:
    pts = [[0.0, radius, 0.0]]
    for r in range(1, rings + 1):
        theta = 0.45 * np.pi * (r / rings)
        st, ct = float(np.sin(theta)), float(np.cos(theta))
        for s in range(sectors):
            phi = 2.0 * np.pi * (s / sectors)
            pts.append([radius * st * float(np.cos(phi)), radius * ct, radius * st * float(np.sin(phi))])
    tris: list[list[int]] = []
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([0, 1 + nxt, 1 + s])
    for r in range(1, rings):
        row0 = 1 + (r - 1) * sectors
        row1 = 1 + r * sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            a, b, c, d = row0 + s, row0 + nxt, row1 + nxt, row1 + s
            tris.extend(([a, b, c], [a, c, d]))
    return Geometry.polygons(pts, tris)


def test_vector_heat_field_parting_edges_and_region_attr_isolate_opposite_flows() -> None:
    nx, ny = 6, 4
    sheet = _grid_sheet(nx, ny, with_uv=False)
    constraints = [
        ([1.5, 2.0, 0.0], [-1.0, 0.0, 0.0]),
        ([4.5, 2.0, 0.0], [1.0, 0.0, 0.0]),
    ]

    # 1. Topological slit along vertical parting seam x = 3.
    parting_edges = [(j * (nx + 1) + 3, (j + 1) * (nx + 1) + 3) for j in range(ny)]
    slit_field = surface.vector_heat_field(sheet, constraints, parting_edges=parting_edges)
    assert slit_field.shape == (len(sheet.point["position"]), 3)
    xs = sheet.point["position"][:, 0]
    assert bool((slit_field[xs < 2.5, 0] < -0.95).all())
    assert bool((slit_field[xs > 3.5, 0] > 0.95).all())

    # 2. Point-level region_attr partition.
    pt_region = np.where(xs <= 2.5, 0, 1).astype(np.int32)
    pt_sheet = sheet.replace(point={"region": pt_region})
    pt_field = surface.vector_heat_field(pt_sheet, constraints, region_attr="region")
    ys = sheet.point["position"][:, 1]
    interior = (ys > 0.5) & (ys < ny - 0.5) & (xs > 0.5) & (xs < nx - 0.5)
    assert bool((pt_field[(pt_region == 0) & interior, 0] < -0.98).all())
    assert bool((pt_field[(pt_region == 1) & interior, 0] > 0.98).all())
    assert bool((pt_field[pt_region == 0, 0] < -0.80).all())
    assert bool((pt_field[pt_region == 1, 0] > 0.80).all())

    # 3. Face-level region_attr partition.
    tris = sheet.corner["point"].reshape(-1, 3)
    tri_cx = sheet.point["position"][tris, 0].mean(axis=1)
    face_region = np.where(tri_cx < 3.0, 0, 1).astype(np.int32)
    face_sheet = sheet.replace(face={"curve_group": face_region})
    face_field = surface.vector_heat_field(face_sheet, constraints, region_attr="curve_group")
    assert bool((face_field[xs < 2.5, 0] < -0.95).all())
    assert bool((face_field[xs > 3.5, 0] > 0.95).all())

    # Regression: plain call without barriers still works and returns unit vectors.
    plain = surface.vector_heat_field(sheet, [([3.0, 2.0, 0.0], [0.0, 1.0, 0.0])])
    norms = np.linalg.norm(plain, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_scatter_points_deterministic_blue_noise_uv_density_and_trace_interop() -> None:
    sheet = _grid_sheet(4, 4, with_uv=True)
    xs = sheet.point["position"][:, 0]
    sheet = sheet.replace(
        point={
            "region": np.where(xs >= 2.0, 1, 0).astype(np.int32),
            "density": np.where(xs >= 2.0, 1.0, 0.0).astype(np.float32),
        }
    )

    pts_a, rep_a = surface.scatter_points(sheet, count=32, region_attr="region", seed=17)
    pts_b, _ = surface.scatter_points(sheet, count=32, region_attr="region", seed=17)
    assert rep_a["points"] == 32
    assert rep_a["has_root_uv"] is True
    assert rep_a["regions"] == 2
    assert pts_a.whole["deliver"] is False
    assert np.array_equal(pts_a.point["position"], pts_b.point["position"])
    for col in ("position", "normal", "curve_root_uv", "face_id", "barycentric", "region"):
        assert col in pts_a.point
    assert np.allclose(pts_a.point["curve_root_uv"][:, 0], pts_a.point["position"][:, 0] / 4.0, atol=1e-4)
    assert np.allclose(pts_a.point["curve_root_uv"][:, 1], pts_a.point["position"][:, 1] / 4.0, atol=1e-4)
    assert np.allclose(pts_a.point["barycentric"].sum(axis=1), 1.0, atol=1e-5)

    # Strict min_spacing_m + density_attr filtering.
    dense_pts, dense_rep = surface.scatter_points(
        sheet, min_spacing_m=0.45, density_attr="density", region_attr="region", seed=3
    )
    assert dense_rep["points"] >= 10
    assert dense_rep["min_spacing_achieved_m"] >= 0.45 - 1e-5
    assert bool((dense_pts.point["position"][:, 0] >= 1.0).all())

    # Direct consumption as `roots` by `surface_trace_guides`.
    traced, trace_rep = surface.surface_trace_guides(
        sheet,
        roots=pts_a,
        field_constraints=[([2.0, 2.0, 0.0], [0.0, -1.0, 0.0])],
        length_m=0.5,
        step_m=0.1,
    )
    assert trace_rep["curves"] == 32
    assert traced.whole["deliver"] is False


def test_interpolate_guides_clump_and_align_normal_pipeline() -> None:
    # Build a dome surface and an outer concentric shell for corridor clamping.
    inner = _dome_mesh(rings=8, sectors=16, radius=0.12)
    outer = _dome_mesh(rings=8, sectors=16, radius=0.15)

    # Tag left/right parting regions along x = 0.
    inner_xs = inner.point["position"][:, 0]
    inner = inner.replace(point={"region": np.where(inner_xs >= 0.0, 1, 0).astype(np.int32)})

    # Create 2 guides per side on the dome, pointing strictly outward to left (-X) or right (+X).
    g_pts: list[list[float]] = []
    g_edges: list[list[int]] = []
    g_groups: list[int] = []
    guide_specs = [
        ((-0.02, 0.118, 0.02), -1.0, 0),
        ((-0.02, 0.118, -0.02), -1.0, 0),
        ((0.02, 0.118, 0.02), 1.0, 1),
        ((0.02, 0.118, -0.02), 1.0, 1),
    ]
    for origin, sign_x, grp in guide_specs:
        base = len(g_pts)
        for k in range(6):
            t = k / 5.0
            g_pts.append([origin[0] + sign_x * 0.06 * t, origin[1] - 0.05 * t, origin[2]])
            g_groups.append(grp)
        g_edges.extend([base + k, base + k + 1] for k in range(5))
    guides = Geometry(
        point={
            "id": list(range(len(g_pts))),
            "position": g_pts,
            "curve_group": np.asarray(g_groups, dtype=np.int32),
        },
        edge={"point": g_edges},
        whole={"deliver": False},
    )

    roots, _ = surface.scatter_points(inner, count=24, region_attr="region", seed=9)
    interp, interp_rep = curve.interpolate_guides(
        guides, roots, inner, group_attr="curve_group", k=3, length_jitter=0.1, seed=9
    )
    assert interp_rep["output_curves"] == 24
    assert interp_rep["groups"] == 2
    assert "guide_index" in interp.point
    assert "guide_weight" in interp.point
    assert interp.point["guide_index"].dtype == np.int32
    assert interp.point["guide_weight"].dtype == np.float32

    # Every strand in group 0 must reference guides 0 or 1, never 2 or 3.
    grp_col = interp.point["curve_group"]
    gi_col = interp.point["guide_index"]
    assert set(gi_col[grp_col == 0].tolist()) <= {0, 1}
    assert set(gi_col[grp_col == 1].tolist()) <= {2, 3}

    # Stage 1: clump toward explicit guides with root pinned (default profile w(0)=0) and crossover isolated.
    clumped, clump_rep = curve.clump(
        interp,
        clump_guides=guides,
        twist_deg=25.0,
        crossover_rate=0.5,
        group_attr="curve_group",
        preserve_length=True,
        seed=4,
    )
    assert clump_rep["used_guide_index"] is True
    assert clump_rep["groups"] == 2
    # Root positions remain bit-for-bit pinned.
    root_rows = np.arange(0, len(interp.point["position"]), 6)
    assert np.allclose(clumped.point["position"][root_rows], interp.point["position"][root_rows], atol=1e-6)
    # Crossovers never cross group boundary.
    assert set(clumped.point["guide_index"][grp_col == 0].tolist()) <= {0, 1}
    assert set(clumped.point["guide_index"][grp_col == 1].tolist()) <= {2, 3}

    # Stage 2: hierarchical sub-clumping with clump_guides=None + clump_count=6.
    sub_clumped, sub_rep = curve.clump(
        clumped,
        clump_count=6,
        group_attr="curve_group",
        seed=5,
    )
    assert sub_rep["clump_guides"] == 6
    assert sub_rep["groups"] == 2

    # Align normals to inner dome and clamp inside nested-shell corridor [0.002, outer - 0.002].
    aligned, align_rep = curve.align_normal(
        sub_clumped,
        inner,
        outer_shell=outer,
        min_inner_clearance_m=0.002,
        max_outer_clearance_m=0.002,
    )
    assert align_rep["mean_root_alignment_dot"] > 0.99
    assert np.allclose(np.linalg.norm(aligned.point["curve_normal"], axis=1), 1.0, atol=1e-5)


def test_procedural_kernels_compose_in_character_dag(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    sheet = _grid_sheet(4, 4, with_uv=True)
    asset = lib.add("scalp", sheet, kind="geometry", source="test", author="test", license="MIT")

    char = kata.Character(lib)
    char = char.apply(kata.algorithms.source.load, "scalp", value=asset)
    char = char.apply(surface.scatter_points, "roots", surface="scalp", count=8, seed=1)
    # Verify hybrid `roots: Geometry | ArrayLike` works with BOTH a slot path and raw coordinates.
    char = char.apply(
        surface.surface_trace_guides,
        "guides_from_slot",
        surface="scalp",
        roots="roots",
        field_constraints=[([2.0, 2.0, 0.0], [1.0, 0.0, 0.0])],
        length_m=0.4,
        step_m=0.1,
    )
    char = char.apply(
        surface.surface_trace_guides,
        "guides_from_list",
        surface="scalp",
        roots=[[1.0, 1.0, 0.0], [1.0, 3.0, 0.0]],
        field_constraints=[([2.0, 2.0, 0.0], [1.0, 0.0, 0.0])],
        length_m=0.4,
        step_m=0.1,
    )
    char = char.apply(
        curve.interpolate_guides,
        "strands",
        guides="guides_from_list",
        roots="roots",
        surface="scalp",
        k=2,
    )
    char = char.apply(curve.clump, "clumped", curves="strands", clump_guides="guides_from_list")
    char = char.apply(curve.align_normal, "aligned", curves="clumped", surface="scalp")

    roots_val = char["roots"]
    guides_val = char["guides_from_slot"]
    strands_val = char["strands"]
    aligned_val = char["aligned"]
    assert isinstance(roots_val, Geometry)
    assert isinstance(guides_val, Geometry)
    assert isinstance(strands_val, Geometry)
    assert isinstance(aligned_val, Geometry)
    assert len(roots_val.point["position"]) == 8
    assert len(guides_val.edge["point"]) > 0
    assert "guide_index" in strands_val.point
    assert "curve_normal" in aligned_val.point

    with pytest.raises(ValueError, match=r"count.*scatter_points.*integer >= 1.*got 0"):
        surface.scatter_points(sheet, count=0)

    # Inline Geometry passed to hybrid `Geometry | ArrayLike` input must raise canonical Refused, not TypeError.
    with pytest.raises(kata.Refused, match=r"takes a slot path, At, Live or Asset, not Geometry"):
        char.apply(
            surface.surface_trace_guides,
            "bad_inline_roots",
            surface="scalp",
            roots=sheet,
            field_constraints=[([2.0, 2.0, 0.0], [1.0, 0.0, 0.0])],
        )


def test_vector_heat_field_seam_vertex_constraints_and_region_attr_validation() -> None:
    nx, ny = 6, 4
    sheet = _grid_sheet(nx, ny, with_uv=False)
    xs = sheet.point["position"][:, 0]
    # Place opposite tangent constraints directly on seam vertex (3.0, 2.0, 0.0).
    seam_constraints = [
        ([3.0, 2.0, 0.0], [-1.0, 0.0, 0.0]),
        ([3.0, 2.0, 0.0], [1.0, 0.0, 0.0]),
    ]

    # 1. parting_edges topological slit must split the seam vertex into left/right banks without cancelling.
    ys = sheet.point["position"][:, 1]
    interior = (ys > 0.5) & (ys < ny - 0.5) & (xs > 0.5) & (xs < nx - 0.5)
    parting_edges = [(j * (nx + 1) + 3, (j + 1) * (nx + 1) + 3) for j in range(ny)]
    slit_field = surface.vector_heat_field(sheet, seam_constraints, parting_edges=parting_edges)
    assert bool((slit_field[(xs < 2.5) & interior, 0] < -0.98).all())
    assert bool((slit_field[(xs > 3.5) & interior, 0] > 0.98).all())
    assert bool((slit_field[xs < 2.5, 0] < -0.85).all())
    assert bool((slit_field[xs > 3.5, 0] > 0.85).all())

    # 2. Triangle-level region_attr must also disambiguate opposite constraints on a seam vertex.
    tris = sheet.corner["point"].reshape(-1, 3)
    tri_cx = sheet.point["position"][tris, 0].mean(axis=1)
    face_sheet = sheet.replace(face={"curve_group": np.where(tri_cx < 3.0, 0, 1).astype(np.int32)})
    face_field = surface.vector_heat_field(face_sheet, seam_constraints, region_attr="curve_group")
    assert bool((face_field[(xs < 2.5) & interior, 0] < -0.98).all())
    assert bool((face_field[(xs > 3.5) & interior, 0] > 0.98).all())
    assert bool((face_field[xs < 2.5, 0] < -0.85).all())
    assert bool((face_field[xs > 3.5, 0] > 0.85).all())

    # 3. Point-level `region/<name>` shorthand works symmetrically with face-level shorthand.
    pt_flag_sheet = sheet.replace(point={"region/right": (xs >= 3.0)})
    pt_flag_field = surface.vector_heat_field(
        pt_flag_sheet,
        [([1.0, 2.0, 0.0], [-1.0, 0.0, 0.0]), ([5.0, 2.0, 0.0], [1.0, 0.0, 0.0])],
        region_attr="right",
    )
    assert bool((pt_flag_field[xs <= 2.5, 0] < -0.80).all())
    assert bool((pt_flag_field[xs >= 3.0, 0] > 0.80).all())

    # 4. Float region_attr columns must be rejected instead of silently truncated.
    float_sheet = sheet.replace(point={"ao": np.linspace(0.0, 1.0, len(xs), dtype=np.float32)})
    with pytest.raises(ValueError, match="integer or bool dtype"):
        surface.vector_heat_field(float_sheet, [([2.0, 2.0, 0.0], [1.0, 0.0, 0.0])], region_attr="ao")


def test_clump_max_displacement_matches_post_preserve_length_geometry() -> None:
    # Short 0.10 m curve clumped toward a long 0.50 m guide with preserve_length=True.
    short_pts = [[0.01, 1.0 - 0.02 * k, 0.0] for k in range(6)]
    long_pts = [[0.0, 1.0 - 0.10 * k, 0.0] for k in range(6)]
    short_curve = Geometry(
        point={"id": list(range(6)), "position": short_pts},
        edge={"point": [[k, k + 1] for k in range(5)]},
        whole={"deliver": False},
    )
    long_guide = Geometry(
        point={"id": list(range(6)), "position": long_pts},
        edge={"point": [[k, k + 1] for k in range(5)]},
        whole={"deliver": False},
    )
    out, rep = curve.clump(short_curve, clump_guides=long_guide, preserve_length=True)
    actual_max = float(
        np.linalg.norm(
            out.point["position"].astype(np.float64) - short_curve.point["position"].astype(np.float64),
            axis=1,
        ).max()
    )
    assert abs(rep["max_displacement_m"] - actual_max) < 1e-5
    assert actual_max < 0.02


def test_scatter_trace_interpolate_and_sweep_carry_region_and_curve_root_uv(tmp_path: Path) -> None:
    # P1-3 + P2-1: scatter_points -> surface_trace_guides(roots=At(...)) -> interpolate_guides(group_attr="region")
    # -> hair_cards / hair_sheet must carry region, region/*, and unified curve_root_uv end-to-end.
    sheet = _grid_sheet(4, 4, with_uv=True)
    xs = sheet.point["position"][:, 0]
    sheet = sheet.replace(point={"parting_side": np.where(xs >= 2.0, 1, 0).astype(np.int32)})

    lib = kata.Library(tmp_path / "lib")
    scalp_asset = lib.add("scalp", sheet, kind="geometry", source="test", author="test", license="MIT")
    char = kata.Character(lib).apply(kata.algorithms.source.load, "scalp", value=scalp_asset)
    char = char.apply(
        surface.scatter_points,
        "guide_roots",
        surface="scalp",
        count=12,
        region_attr="parting_side",
        seed=5,
    )
    char = char.apply(
        surface.surface_trace_guides,
        "traced_guides",
        surface="scalp",
        roots=kata.At("guide_roots"),
        field_constraints=[([2.0, 2.0, 0.0], [0.0, -1.0, 0.0])],
        length_m=0.4,
        step_m=0.1,
    )
    char = char.apply(
        surface.scatter_points,
        "dense_roots",
        surface="scalp",
        count=20,
        region_attr="parting_side",
        seed=11,
    )
    char = char.apply(
        curve.interpolate_guides,
        "dense_curves",
        guides=kata.At("traced_guides"),
        roots=kata.At("dense_roots"),
        surface="scalp",
        group_attr="region",
        k=2,
        seed=11,
    )
    char = char.apply(kata.algorithms.hair.hair_cards, "cards", guides=kata.At("dense_curves"))

    traced = char["traced_guides"]
    dense = char["dense_curves"]
    cards = char["cards"]
    assert isinstance(traced, Geometry)
    assert isinstance(dense, Geometry)
    assert isinstance(cards, Geometry)
    assert "region" in traced.point
    assert "curve_root_uv" in traced.point
    assert "root_uv" not in traced.point
    assert set(traced.point["region"].tolist()) == {0, 1}
    assert "curve_root_uv" in dense.point
    assert "root_uv" not in dense.point
    assert "curve_root_uv" in cards.point
    assert cards.point["curve_root_uv"].shape == (len(cards.point["position"]), 2)
    assert bool(np.all(np.isfinite(cards.point["curve_root_uv"])))
    assert float(cards.point["curve_root_uv"].min()) >= -1e-5
    assert float(cards.point["curve_root_uv"].max()) <= 1.0 + 1e-5

    # Also verify region/* columns on roots propagate through surface_trace_guides and curve_root_uv through hair_sheet.
    roots_with_mask = char["guide_roots"]
    assert isinstance(roots_with_mask, Geometry)
    tagged_roots = roots_with_mask.replace(point={"region/right": roots_with_mask.point["region"] == 1})
    traced_mask, _ = surface.surface_trace_guides(
        sheet,
        roots=tagged_roots,
        field_constraints=[([2.0, 2.0, 0.0], [0.0, -1.0, 0.0])],
        length_m=0.3,
        step_m=0.1,
    )
    assert "region/right" in traced_mask.point
    assert traced_mask.point["region/right"].dtype == np.bool_
    assert bool(traced_mask.point["region/right"].any())
    assert bool((~traced_mask.point["region/right"]).any())

    rails = kata.algorithms.hair.hair_guides(
        guides={
            "left": {"points": [[-0.03, 1.0, 0.0], [-0.02, 0.5, 0.0], [-0.01, 0.0, 0.0]]},
            "right": {"points": [[0.03, 1.0, 0.0], [0.02, 0.5, 0.0], [0.01, 0.0, 0.0]]},
        }
    ).replace(
        point={
            "curve_root_uv": np.array(
                [[0.2, 0.8], [0.2, 0.8], [0.2, 0.8], [0.6, 0.4], [0.6, 0.4], [0.6, 0.4]],
                dtype=np.float32,
            )
        }
    )
    lofted, _ = kata.algorithms.hair.hair_sheet(rails, section="crescent", tip="welded_point")
    assert "curve_root_uv" in lofted.point
    assert lofted.point["curve_root_uv"].shape == (len(lofted.point["position"]), 2)
    assert float(lofted.point["curve_root_uv"][:, 0].min()) >= 0.2 - 1e-5
    assert float(lofted.point["curve_root_uv"][:, 0].max()) <= 0.6 + 1e-5
