"""Tests for surface-seated interlocked braids, multi-ribbon drill helices, and parametric curve knots."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kata.algorithms import curve, hair
from kata.algorithms import mesh as mesh_alg
from kata.core.value import Geometry


def _sphere_mesh(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 0.095,
    rings: int = 24,
    sectors: int = 48,
) -> Geometry:
    cx, cy, cz = center
    pts: list[list[float]] = [[cx, cy + radius, cz]]
    tris: list[list[int]] = []
    for r in range(1, rings):
        phi = math.pi * r / rings
        for s in range(sectors):
            theta = 2.0 * math.pi * s / sectors
            pts.append(
                [
                    cx + radius * math.sin(phi) * math.cos(theta),
                    cy + radius * math.cos(phi),
                    cz + radius * math.sin(phi) * math.sin(theta),
                ]
            )
    south = len(pts)
    pts.append([cx, cy - radius, cz])
    for s in range(sectors):
        sn = (s + 1) % sectors
        tris.append([0, 1 + sn, 1 + s])
    for r in range(rings - 2):
        for s in range(sectors):
            sn = (s + 1) % sectors
            a = 1 + r * sectors + s
            b = 1 + r * sectors + sn
            c = 1 + (r + 1) * sectors + s
            d = 1 + (r + 1) * sectors + sn
            # Mirror diagonal across X=0 so faceted sphere normals are bilaterally symmetric.
            mid_x = 0.25 * (pts[a][0] + pts[b][0] + pts[c][0] + pts[d][0]) - cx
            if mid_x >= 0.0:
                tris.append([a, b, c])
                tris.append([b, d, c])
            else:
                tris.append([a, b, d])
                tris.append([a, d, c])
    last_ring = 1 + (rings - 2) * sectors
    for s in range(sectors):
        sn = (s + 1) % sectors
        tris.append([last_ring + s, last_ring + sn, south])
    return Geometry.polygons(pts, tris)


def _line_curve(n: int = 11, length: float = 0.5, width: float = 0.025, thickness: float = 0.005) -> Geometry:
    pts = [[0.0, length * (1.0 - float(i) / (n - 1)), 0.0] for i in range(n)]
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)
    return Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(n, width, dtype=np.float32),
            "curve_thickness": np.full(n, thickness, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
        },
        edge={"point": edges},
        whole={"deliver": False},
    )


def _coronet_guide(radius: float = 0.095, hover_m: float = 0.012, n: int = 21) -> Geometry:
    angles = np.linspace(-1.2, 1.2, n)
    r = radius + hover_m
    pts = np.stack([r * np.sin(angles), np.zeros_like(angles), r * np.cos(angles)], axis=1).astype(np.float32)
    nrms = np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], axis=1).astype(np.float32)
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32)
    return Geometry.polygons(pts, []).replace(
        point={
            "curve_width": np.full(n, 0.025, dtype=np.float32),
            "curve_thickness": np.full(n, 0.005, dtype=np.float32),
            "curve_twist": np.zeros(n, dtype=np.float32),
            "curve_normal": nrms,
            "curve_group": np.full(n, 3, dtype=np.int32),
            "curve_structure": np.full(n, 5, dtype=np.int32),
        },
        edge={"point": edges, "region/crown": np.ones(n - 1, dtype=bool)},
        whole={"deliver": False},
    )


def _assert_valid_directed_curve(g: Geometry) -> None:
    pos = np.asarray(g.point["position"], dtype=np.float64)
    nrm = np.asarray(g.point["curve_normal"], dtype=np.float64)
    edges = np.asarray(g.edge["point"], dtype=np.intp)
    assert np.isfinite(pos).all()
    assert np.isfinite(nrm).all()
    assert np.isfinite(g.point["curve_width"]).all()
    assert np.isfinite(g.point["curve_thickness"]).all()
    assert np.isfinite(g.point["curve_twist"]).all()
    norms = np.linalg.norm(nrm, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-3)
    in_deg = np.bincount(edges[:, 1], minlength=len(pos))
    assert int(in_deg.max()) <= 1


def _assert_clean_sweep(swept: Geometry, hrep: dict[str, object]) -> None:
    assert np.isfinite(swept.point["position"]).all()
    diag = hrep["diagnostics"]
    assert isinstance(diag, dict)
    assert diag["open_boundary_loops"] == 0
    assert diag["nonmanifold_edges"] == 0
    zones = diag["zones"]
    assert sum(int(z["inverted_faces"]) for z in zones) == 0
    assert sum(int(z["degenerate_triangles"]) for z in zones) == 0
    assert mesh_alg.boundary_loops(swept) == []


@pytest.mark.parametrize("pattern", ["three_strand", "fishtail", "rope_twist", "four_strand_flat", "four_strand_round"])
def test_braid_surface_seating_flush_within_one_mm_on_curved_head(pattern: str) -> None:
    radius = 0.095
    head = _sphere_mesh(radius=radius)
    guide = _coronet_guide(radius=radius, hover_m=0.012)

    seated, rep = curve.curve_braid(
        guide,
        pattern=pattern,
        crossings=6.0,
        tightness=1.0,
        strand_bank_deg=25.0,
        surface=head,
    )
    _assert_valid_directed_curve(seated)
    assert rep["seated"] is True
    assert rep["max_surface_gap_m"] <= 0.001, f"{pattern} gap={rep['max_surface_gap_m']}"
    assert rep["min_strand_clearance_m"] > 0.0, f"{pattern} clr={rep['min_strand_clearance_m']}"
    assert "region/crown" in seated.edge
    assert bool(seated.edge["region/crown"].all())
    assert np.all(seated.point["curve_group"] == 3)
    assert np.all(seated.point["curve_structure"] == 5)

    # Zero penetration and flush underside on the spherical surface (including banked ribbon edges).
    pos = np.asarray(seated.point["position"], dtype=np.float64)
    w = np.asarray(seated.point["curve_width"], dtype=np.float64)
    th = np.asarray(seated.point["curve_thickness"], dtype=np.float64)
    tw_rad = np.radians(np.asarray(seated.point["curve_twist"], dtype=np.float64))
    support = 0.5 * w * np.abs(np.sin(tw_rad)) + 0.5 * th * np.abs(np.cos(tw_rad))
    radial_underside = np.linalg.norm(pos, axis=1) - radius - support
    assert float(radial_underside.min()) >= -6e-4

    # Sweeps cleanly through hair_cards with zero inverted faces and zero skull penetration.
    swept, hrep = hair.hair_cards(seated, section="crescent")
    _assert_clean_sweep(swept, hrep)
    swept_r = np.linalg.norm(np.asarray(swept.point["position"], dtype=np.float64), axis=1)
    assert float(swept_r.min() - radius) >= -6e-4


def test_braid_tightness_banking_flatten_and_seat_clearance() -> None:
    spine = _line_curve(n=21, length=0.6, width=0.03, thickness=0.008)

    loose, rep_loose = curve.curve_braid(spine, pattern="three_strand", crossings=6.0, tightness=0.0)
    tight, rep_tight = curve.curve_braid(spine, pattern="three_strand", crossings=6.0, tightness=1.0)
    assert rep_tight["min_strand_clearance_m"] > 0.0
    assert rep_tight["min_strand_clearance_m"] < rep_loose["min_strand_clearance_m"]
    assert float(np.ptp(tight.point["position"][:, 2])) < float(np.ptp(loose.point["position"][:, 2]))

    flat_half, _ = curve.curve_braid(spine, pattern="three_strand", crossings=6.0, flatten_ratio=0.5)
    flat_full, _ = curve.curve_braid(spine, pattern="three_strand", crossings=6.0, flatten_ratio=1.0)
    assert float(np.ptp(flat_half.point["position"][:, 2])) < 0.6 * float(np.ptp(flat_full.point["position"][:, 2]))

    no_bank, _ = curve.curve_braid(spine, pattern="three_strand", crossings=6.0, strand_bank_deg=0.0)
    pos_bank, _ = curve.curve_braid(spine, pattern="three_strand", crossings=6.0, strand_bank_deg=30.0)
    neg_bank, _ = curve.curve_braid(spine, pattern="three_strand", crossings=6.0, strand_bank_deg=-30.0)
    np.testing.assert_allclose(no_bank.point["curve_twist"], 0.0, atol=1e-6)
    assert float(np.abs(pos_bank.point["curve_twist"]).max()) > 20.0
    np.testing.assert_allclose(pos_bank.point["curve_twist"], -neg_bank.point["curve_twist"], atol=1e-6)

    head = _sphere_mesh(radius=0.095)
    guide = _coronet_guide(radius=0.095, hover_m=0.012)
    b0, _ = curve.curve_braid(guide, pattern="three_strand", crossings=6.0, surface=head, seat_clearance_m=0.0)
    b3, _ = curve.curve_braid(guide, pattern="three_strand", crossings=6.0, surface=head, seat_clearance_m=0.003)
    r0 = float(np.linalg.norm(b0.point["position"], axis=1).mean())
    r3 = float(np.linalg.norm(b3.point["position"], axis=1).mean())
    assert r3 - r0 == pytest.approx(0.003, abs=4e-4)

    # French and Dutch feeders must also respect seat_clearance_m.
    for pat in ("french", "dutch"):
        fed, _ = curve.curve_braid(
            guide,
            pattern=pat,
            crossings=6.0,
            feed_pairs=2,
            surface=head,
            seat_clearance_m=0.005,
        )
        pos_f = np.asarray(fed.point["position"], dtype=np.float64)
        th_f = np.asarray(fed.point["curve_thickness"], dtype=np.float64)
        underside_f = np.linalg.norm(pos_f, axis=1) - 0.095 - 0.5 * th_f
        assert float(underside_f.min()) >= 0.0044, f"{pat} feeder ignored seat_clearance_m: {underside_f.min()}"


def _face_tri_indices(mesh: Geometry) -> np.ndarray:
    """Extracts triangle vertex indices `(N, 3)` from a polygon Geometry (triangulating quads if present)."""
    sizes = np.asarray(mesh.face["size"], dtype=np.intp)
    corners = np.asarray(mesh.corner["point"], dtype=np.intp)
    tris: list[list[int]] = []
    offset = 0
    for sz in sizes:
        poly = corners[offset : offset + sz]
        tris.extend([int(poly[0]), int(poly[k]), int(poly[k + 1])] for k in range(1, sz - 1))
        offset += sz
    return np.asarray(tris, dtype=np.intp)


def _mean_face_normal_angle_deg(mesh_a: Geometry, mesh_b: Geometry) -> float:
    """Returns 95th-percentile angular difference in degrees between corresponding face normals of two swept meshes."""
    pa = np.asarray(mesh_a.point["position"], dtype=np.float64)
    pb = np.asarray(mesh_b.point["position"], dtype=np.float64)
    fa = _face_tri_indices(mesh_a)
    fb = _face_tri_indices(mesh_b)
    assert fa.shape == fb.shape
    na = np.cross(pa[fa[:, 1]] - pa[fa[:, 0]], pa[fa[:, 2]] - pa[fa[:, 0]])
    nb = np.cross(pb[fb[:, 1]] - pb[fb[:, 0]], pb[fb[:, 2]] - pb[fb[:, 0]])
    la = np.linalg.norm(na, axis=1)
    lb = np.linalg.norm(nb, axis=1)
    mask = (la > 1e-12) & (lb > 1e-12)
    dots = np.sum((na[mask] / la[mask, None]) * (nb[mask] / lb[mask, None]), axis=1)
    angles = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    return float(np.percentile(angles, 95))


def test_curve_twist_degrees_rotates_swept_sections_and_banked_braids_stay_clear() -> None:
    # 1. Verify swept cross-section normals actually rotate by ~25-30 deg across all 3 kernels.
    spine = _line_curve(n=21, length=0.5, width=0.025, thickness=0.005)
    b0, _ = curve.curve_braid(spine, pattern="three_strand", crossings=6.0, strand_bank_deg=0.0)
    b25, _ = curve.curve_braid(spine, pattern="three_strand", crossings=6.0, strand_bank_deg=25.0)
    assert float(np.abs(b25.point["curve_twist"]).max()) > 18.0
    sb0, _ = hair.hair_cards(b0, section="flat")
    sb25, _ = hair.hair_cards(b25, section="flat")
    braid_rot = _mean_face_normal_angle_deg(sb0, sb25)
    assert 15.0 <= braid_rot <= 30.0, f"expected ~25 deg swept rotation, got {braid_rot:.2f} deg"

    h0, _ = curve.curve_helix(spine, radius_m=0.025, turns=2.5, strands=2, ribbon_bank_deg=0.0)
    h30, _ = curve.curve_helix(spine, radius_m=0.025, turns=2.5, strands=2, ribbon_bank_deg=30.0)
    assert float(np.abs(h30.point["curve_twist"]).max()) == pytest.approx(30.0, abs=0.5)
    sh0, _ = hair.hair_cards(h0, section="flat")
    sh30, _ = hair.hair_cards(h30, section="flat")
    helix_rot = _mean_face_normal_angle_deg(sh0, sh30)
    assert 25.0 <= helix_rot <= 35.0, f"expected ~30 deg swept rotation, got {helix_rot:.2f} deg"

    k0, _ = curve.curve_knot(pattern="rosette", ribbon_roll_deg=0.0)
    k30, _ = curve.curve_knot(pattern="rosette", ribbon_roll_deg=30.0)
    assert float(np.abs(k30.point["curve_twist"]).max()) == pytest.approx(30.0, abs=0.5)
    sk0, _ = hair.hair_cards(k0, section="flat")
    sk30, _ = hair.hair_cards(k30, section="flat")
    knot_rot = _mean_face_normal_angle_deg(sk0, sk30)
    assert 22.0 <= knot_rot <= 35.0, f"expected ~30 deg swept rotation, got {knot_rot:.2f} deg"

    # 2. Banked seated braids (25, 45, 85 deg) must never dip into the curved head surface when swept.
    radius = 0.095
    head = _sphere_mesh(radius=radius, rings=28, sectors=56)
    guide = _coronet_guide(radius=radius, hover_m=0.012)
    for bank in (25.0, 45.0, 85.0):
        seated, rep = curve.curve_braid(
            guide,
            pattern="three_strand",
            crossings=6.0,
            tightness=1.0,
            strand_bank_deg=bank,
            surface=head,
        )
        assert rep["seated"] is True
        assert rep["max_surface_gap_m"] <= 0.001, f"bank={bank} gap={rep['max_surface_gap_m']}"
        assert rep["min_strand_clearance_m"] > 0.0
        swept, hrep = hair.hair_cards(seated, section="crescent")
        _assert_clean_sweep(swept, hrep)
        swept_min_clr = float(
            np.linalg.norm(np.asarray(swept.point["position"], dtype=np.float64), axis=1).min() - radius
        )
        assert swept_min_clr >= -4e-4, f"bank={bank} swept mesh penetrated head: {swept_min_clr:.6f}m"


@pytest.mark.parametrize("n_pts", [2, 4])
@pytest.mark.parametrize("strands", [1, 2, 3])
def test_helix_auto_resample_multi_ribbon_and_cone_tangent(n_pts: int, strands: int) -> None:
    coarse = _line_curve(n=n_pts, length=0.45, width=0.022, thickness=0.005)
    out, rep = curve.curve_helix(
        coarse,
        radius_m=[0.006, 0.032, 0.024],
        turns=3.0,
        taper=1.0,
        taper_power=1.5,
        strands=strands,
        auto_resample=True,
        normal_mode="cone_tangent",
        ribbon_bank_deg=15.0,
    )
    _assert_valid_directed_curve(out)
    assert rep["auto_resampled"] is True
    assert rep["strands"] == strands
    assert rep["normal_mode"] == "cone_tangent"

    edges = np.asarray(out.edge["point"], dtype=np.intp)
    in_deg = np.bincount(edges[:, 1], minlength=len(out.point["position"]))
    roots = np.where(in_deg == 0)[0]
    assert len(roots) == strands

    # Tip radius tapers cleanly to zero on the spine axis.
    out_deg = np.bincount(edges[:, 0], minlength=len(out.point["position"]))
    tips = np.where(out_deg == 0)[0]
    assert len(tips) == strands
    tip_pos = out.point["position"][tips]
    np.testing.assert_allclose(tip_pos[:, [0, 2]], 0.0, atol=1e-4)

    # Cone-tangent normals remain outward and smooth along every strand without sudden sign flips.
    nrms = np.asarray(out.point["curve_normal"], dtype=np.float64)
    pos = np.asarray(out.point["position"], dtype=np.float64)
    for u, v in edges:
        assert float(np.dot(nrms[u], nrms[v])) > 0.75, "normal flipped along tapered helix"
        tangent = pos[v] - pos[u]
        tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
        assert abs(float(np.dot(nrms[u], tangent))) < 0.35

    if strands > 1:
        assert set(np.unique(out.point["curve_member"]).tolist()) == set(range(strands))
        assert len(np.unique(out.point["curve_structure"])) == 1

    # Sweeps cleanly through hair_cards with zero inverted faces.
    swept, hrep = hair.hair_cards(out, section="crescent")
    _assert_clean_sweep(swept, hrep)


def test_helix_concentric_radius_scale_and_mirror_banking() -> None:
    pts = [[0.08, 0.5 - 0.1 * i, 0.02] for i in range(6)]
    guides = hair.hair_guides(guides={"curl.L": {"points": pts, "normal": [0, 0, 1]}}, mirror=True)
    out, rep = curve.curve_helix(
        guides,
        radius_m=0.028,
        turns=2.5,
        taper=0.7,
        strands=2,
        strand_phase_offset_deg=180.0,
        strand_radius_scale=[1.0, 0.65],
        ribbon_bank_deg=22.0,
        mirror=True,
    )
    _assert_valid_directed_curve(out)
    assert rep["strands"] == 2
    left_edges = out.edge["point"][out.edge["region/curl.L"]]
    right_edges = out.edge["point"][out.edge["region/curl.R"]]
    left_pts = np.unique(left_edges)
    right_pts = np.unique(right_edges)
    np.testing.assert_allclose(
        out.point["position"][right_pts], out.point["position"][left_pts] * [-1.0, 1.0, 1.0], atol=1e-5
    )
    np.testing.assert_allclose(
        out.point["curve_normal"][right_pts], out.point["curve_normal"][left_pts] * [-1.0, 1.0, 1.0], atol=1e-5
    )
    np.testing.assert_allclose(out.point["curve_twist"][right_pts], -out.point["curve_twist"][left_pts], atol=1e-5)

    # Inner companion strand (member 1) stays strictly tighter than outer ribbon (member 0).
    members = out.point["curve_member"]
    pos_l = out.point["position"][left_pts]
    mem_l = members[left_pts]
    r0 = float(np.hypot(pos_l[mem_l == 0, 0] - 0.08, pos_l[mem_l == 0, 2] - 0.02).max())
    r1 = float(np.hypot(pos_l[mem_l == 1, 0] - 0.08, pos_l[mem_l == 1, 2] - 0.02).max())
    assert r1 == pytest.approx(0.65 * r0, rel=0.05)


@pytest.mark.parametrize("pattern", ["rosette", "figure_eight", "torus_coil", "folded_bun"])
def test_curve_knot_all_patterns_free_and_seated_sweep_cleanly(pattern: str) -> None:
    # 1. Free-space multi-layer knot.
    free, rep_free = curve.curve_knot(
        pattern=pattern,
        center=(0.0, 0.2, 0.0),
        axis=(0.0, 0.0, 1.0),
        radius_m=0.04,
        lobes=4,
        layers=2,
        turns=1.0,
        samples=28,
        width_m=0.018,
        thickness_m=0.005,
        tilt_deg=10.0,
        ribbon_roll_deg=18.0,
    )
    _assert_valid_directed_curve(free)
    assert rep_free["pattern"] == pattern
    assert rep_free["seated"] is False
    assert rep_free["strands"] == 8
    assert rep_free["layers"] == 2
    assert set(np.unique(free.point["curve_group"]).tolist()) == {0, 1}
    assert set(np.unique(free.point["curve_member"]).tolist()) == set(range(8))

    swept_free, hrep_free = hair.hair_cards(free, section="crescent")
    _assert_clean_sweep(swept_free, hrep_free)

    # 2. Surface-seated + mirrored twin knots on a curved head sphere.
    radius = 0.095
    head = _sphere_mesh(radius=radius)
    seated, rep_seated = curve.curve_knot(
        pattern=pattern,
        center=(0.055, 0.02, 0.075),
        radius_m=0.032,
        lobes=3,
        layers=2,
        samples=24,
        width_m=0.016,
        thickness_m=0.005,
        surface=head,
        seat_offset_m=0.001,
        mirror=True,
    )
    _assert_valid_directed_curve(seated)
    assert rep_seated["seated"] is True
    assert rep_seated["mirrored"] is True
    assert rep_seated["strands"] == 12
    assert rep_seated["min_surface_clearance_m"] >= 0.0009
    assert "region/knot.L" in seated.edge
    assert "region/knot.R" in seated.edge
    assert set(np.unique(seated.point["curve_structure"]).tolist()) == {0, 1}

    # Strictly outside the outward-wound closed sphere.
    pos_seated = np.asarray(seated.point["position"], dtype=np.float64)
    assert float(np.linalg.norm(pos_seated, axis=1).min()) >= radius + 0.0005

    # Exact X-mirror symmetry between left and right knots.
    l_pts = np.unique(seated.edge["point"][seated.edge["region/knot.L"]])
    r_pts = np.unique(seated.edge["point"][seated.edge["region/knot.R"]])
    np.testing.assert_allclose(
        seated.point["position"][r_pts], seated.point["position"][l_pts] * [-1.0, 1.0, 1.0], atol=1e-4
    )
    np.testing.assert_allclose(seated.point["curve_twist"][r_pts], -seated.point["curve_twist"][l_pts], atol=1e-5)

    swept_seated, hrep_seated = hair.hair_cards(seated, section="crescent")
    _assert_clean_sweep(swept_seated, hrep_seated)


def test_curve_knot_seated_smoothness_no_facet_pinching_and_outward_sphere() -> None:
    radius = 0.095
    head = _sphere_mesh(radius=radius, rings=28, sectors=56)

    # Confirm test sphere is strictly outward-wound (every face normal dots positively with centroid).
    p = np.asarray(head.point["position"], dtype=np.float64)
    f = _face_tri_indices(head)
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    centroids = p[f].mean(axis=1)
    assert float(np.sum(fn * centroids, axis=1).min()) > 0.0

    # Seated rosette widths must stay smooth and close to free-space (no 4x facet-normal pinching).
    k_free, _ = curve.curve_knot(
        pattern="rosette",
        center=(0.0, 0.01, radius),
        radius_m=0.038,
        lobes=4,
        layers=2,
        samples=32,
        width_m=0.018,
        surface=None,
    )
    k_seat, rep = curve.curve_knot(
        pattern="rosette",
        center=(0.0, 0.01, radius),
        radius_m=0.038,
        lobes=4,
        layers=2,
        samples=32,
        width_m=0.018,
        seat_offset_m=0.001,
        surface=head,
    )
    assert rep["seated"] is True
    assert rep["min_surface_clearance_m"] >= 0.0009
    assert float(np.linalg.norm(np.asarray(k_seat.point["position"], dtype=np.float64), axis=1).min()) >= radius + 0.001

    w_free = np.asarray(k_free.point["curve_width"][:32], dtype=np.float64)
    w_seat = np.asarray(k_seat.point["curve_width"][:32], dtype=np.float64)
    # Interior crest widths must stay within 15% of free-space (no 4x pinch notches).
    assert float((w_seat / w_free).min()) >= 0.85, f"seated rosette pinched: min ratio={(w_seat / w_free).min():.3f}"

    swept, hrep = hair.hair_cards(k_seat, section="crescent")
    _assert_clean_sweep(swept, hrep)


@pytest.mark.parametrize(
    ("pattern", "turns"),
    [
        ("torus_coil", 2.0),
        ("torus_coil", 3.0),
        ("figure_eight", 2.0),
        ("figure_eight", 3.0),
        ("rosette", 2.0),
        ("folded_bun", 3.0),
    ],
)
def test_curve_knot_multi_turn_scales_samples_and_sweeps_cleanly(pattern: str, turns: float) -> None:
    radius = 0.095
    head = _sphere_mesh(radius=radius, rings=28, sectors=56)
    knot, rep = curve.curve_knot(
        pattern=pattern,
        center=(0.0, 0.01, radius),
        radius_m=0.038,
        lobes=4,
        layers=2,
        turns=turns,
        samples=32,
        width_m=0.016,
        thickness_m=0.005,
        seat_offset_m=0.001,
        surface=head,
    )
    _assert_valid_directed_curve(knot)
    assert rep["seated"] is True
    assert rep["min_surface_clearance_m"] >= 0.0009
    swept, hrep = hair.hair_cards(knot, section="crescent")
    _assert_clean_sweep(swept, hrep)


def test_strict_validation_rejects_bool_nan_inf_and_invalid_values() -> None:
    spine = _line_curve(n=12)

    # bool rejected for numeric fields -> TypeError
    with pytest.raises(TypeError, match="bool"):
        curve.curve_braid(spine, tightness=True)
    with pytest.raises(TypeError, match="bool"):
        curve.curve_braid(spine, strand_bank_deg=False)
    with pytest.raises(TypeError, match="bool"):
        curve.curve_helix(spine, strands=True)
    with pytest.raises(TypeError, match="bool"):
        curve.curve_helix(spine, radius_m=True)
    with pytest.raises(TypeError, match="bool"):
        curve.curve_helix(spine, ribbon_bank_deg=True)
    with pytest.raises(TypeError, match="bool"):
        curve.curve_knot(lobes=True)
    with pytest.raises(TypeError, match="bool"):
        curve.curve_knot(radius_m=False)

    # NaN / Inf / out-of-range / invalid enums -> ValueError
    with pytest.raises(ValueError, match="finite"):
        curve.curve_braid(spine, tightness=float("nan"))
    with pytest.raises(ValueError, match="tightness"):
        curve.curve_braid(spine, tightness=1.5)
    with pytest.raises(ValueError, match="flatten_ratio"):
        curve.curve_braid(spine, flatten_ratio=0.0)
    with pytest.raises(ValueError, match="strand_bank_deg"):
        curve.curve_braid(spine, strand_bank_deg=95.0)
    with pytest.raises(ValueError, match="seat_clearance_m"):
        curve.curve_braid(spine, seat_clearance_m=-0.01)

    with pytest.raises(ValueError, match="strands"):
        curve.curve_helix(spine, strands=0)
    with pytest.raises(ValueError, match="normal_mode"):
        curve.curve_helix(spine, normal_mode="invalid")
    with pytest.raises(ValueError, match="strand_radius_scale"):
        curve.curve_helix(spine, strands=3, strand_radius_scale=[1.0, 0.5])
    with pytest.raises(ValueError, match="finite"):
        curve.curve_helix(spine, ribbon_bank_deg=float("inf"))

    with pytest.raises(ValueError, match=r"pattern.*curve_knot.*one of.*pretzel"):
        curve.curve_knot(pattern="pretzel")
    with pytest.raises(ValueError, match="lobes"):
        curve.curve_knot(lobes=0)
    with pytest.raises(ValueError, match="layers"):
        curve.curve_knot(layers=0)
    with pytest.raises(ValueError, match="samples"):
        curve.curve_knot(samples=4)
    with pytest.raises(ValueError, match="radius_m"):
        curve.curve_knot(radius_m=-0.02)
    with pytest.raises(ValueError, match="axis"):
        curve.curve_knot(axis=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        curve.curve_knot(tilt_deg=float("nan"))
