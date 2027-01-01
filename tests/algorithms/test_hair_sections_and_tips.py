"""Verification tests for W3-HAIR-01: sculpted cross-sections, custom creases, grooves, taper, and feathered tips."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from kata.algorithms import hair, mesh, surface, texture
from kata.core.value import Geometry
from kata.kernels import native


def _straight_guides(
    *,
    width: float = 0.04,
    thickness: float = 0.012,
    samples: int = 11,
    cut: list[list[float]] | None = None,
) -> Geometry:
    pts = [[0.0, 0.2 * (1.0 - k / (samples - 1)), 0.0] for k in range(samples)]
    spec: dict[str, Any] = {
        "points": pts,
        "width": width,
        "thickness": thickness,
        "normal": [0.0, 0.0, 1.0],
    }
    if cut is not None:
        spec["cut"] = cut
    result: Geometry = hair.hair_guides(guides={"lock": spec})
    return result


def _signed_volume(geom: Geometry) -> float:
    pos = geom.point["position"].astype(np.float64)
    cpts = geom.corner["point"]
    sizes = geom.face["size"]
    vol = 0.0
    offset = 0
    for size in sizes.tolist():
        p0 = pos[cpts[offset]]
        for k in range(1, size - 1):
            p1 = pos[cpts[offset + k]]
            p2 = pos[cpts[offset + k + 1]]
            vol += float(np.dot(p0, np.cross(p1, p2)))
        offset += size
    return vol / 6.0


def _assert_clean_uvs(geom: Geometry, label: str, *, max_stretch_l2: float = 25.0) -> None:
    for uv_set in ("uv", "uv1"):
        stats = texture.uv_inspect(geom, uv_set=uv_set, resolution=1024)
        assert stats["flipped_triangles"] == 0, f"{label} {uv_set} flipped: {stats}"
        assert math.isfinite(stats["stretch_l2"])
        assert stats["stretch_l2"] < max_stretch_l2, f"{label} {uv_set} stretch={stats['stretch_l2']}"
        if uv_set == "uv1":
            assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3), f"{label} uv1 overlap: {stats}"


def _assert_no_self_intersections(geom: Geometry, label: str) -> None:
    cpts = geom.corner["point"]
    sizes = geom.face["size"]
    tris: list[tuple[int, int, int]] = []
    off = 0
    for size in sizes.tolist():
        tris.extend((int(cpts[off]), int(cpts[off + k]), int(cpts[off + k + 1])) for k in range(1, size - 1))
        off += size
    res = native.intersecting_faces(geom.point["position"], np.asarray(tris, dtype=np.uint32))
    assert len(res["crossing"]) == 0, f"{label} had {len(res['crossing'])} self-intersecting triangle pairs"


def _outer_ridge_split_angles(geom: Geometry) -> list[float]:
    cpts = geom.corner["point"]
    nrms = geom.corner["normal"].astype(np.float64)
    outer = np.repeat(geom.face["region/outer"].astype(bool), geom.face["size"])
    by_pid: dict[int, list[np.ndarray]] = {}
    for ci in np.flatnonzero(outer):
        by_pid.setdefault(int(cpts[ci]), []).append(nrms[ci])
    angles: list[float] = []
    for vecs in by_pid.values():
        if len(vecs) < 2:
            continue
        arr = np.asarray(vecs)
        dots = np.clip(arr @ arr[0], -1.0, 1.0)
        max_ang = float(np.degrees(np.arccos(dots.min())))
        if max_ang > 1.0:
            angles.append(max_ang)
    return angles


@pytest.mark.parametrize("section", ["blade", "m_ridge", "wedge", "diamond"])
def test_sculpted_sections_concave_underside_ridge_creases_and_uvs(section: Any) -> None:  # noqa: ANN401
    guides = _straight_guides(width=0.04, thickness=0.014, samples=9)
    for tip in ("welded_point", "quad_chisel", "blunt_cap"):
        cards, rep = hair.hair_cards(guides, section=section, tip=tip, max_turn_deg=None)
        assert rep["section"] == section
        assert rep["diagnostics"]["open_boundary_edges"] == 0
        assert rep["diagnostics"]["open_boundary_loops"] == 0
        assert rep["diagnostics"]["nonmanifold_edges"] == 0
        assert all(z["inverted_faces"] == 0 for z in rep["diagnostics"]["zones"])
        assert all(z["degenerate_triangles"] == 0 for z in rep["diagnostics"]["zones"])
        assert bool(np.isfinite(cards.point["position"]).all())
        assert bool(np.isfinite(cards.corner["normal"]).all())
        assert _signed_volume(cards) > 0.0
        _assert_clean_uvs(cards, f"{section}/{tip}")

    # Verify crisp dorsal ridge normal crease on outer wall (> 30 deg on diamond, > 35 deg on blade/m_ridge/wedge).
    blunt, _ = hair.hair_cards(guides, section=section, tip="blunt_cap", max_turn_deg=None)
    angles = _outer_ridge_split_angles(blunt)
    assert angles, f"{section} must split outer corner normals along its dorsal ridge"
    min_deg = 30.0 if section == "diamond" else 35.0
    assert max(angles) > min_deg, f"{section} dorsal ridge crease angle too soft: {max(angles):.1f} deg"

    # Verify concave underside on blade, m_ridge, and wedge at mid-strand (u = 0.5).
    if section in ("blade", "m_ridge", "wedge"):
        inner_mask = np.repeat(blunt.face["region/inner"].astype(bool), blunt.face["size"])
        inner_pts = np.unique(blunt.corner["point"][inner_mask])
        mid_pts = inner_pts[np.abs(blunt.point["curve_u"][inner_pts] - 0.5) < 1e-4]
        pos = blunt.point["position"][mid_pts]
        rim_z = float(pos[np.abs(pos[:, 0]) > 0.019, 2].mean())
        center_z = float(pos[np.abs(pos[:, 0]) < 0.006, 2].max())
        assert center_z > rim_z + 0.001, f"{section} underside must arch concavely above rims"

    # Verify bilateral symmetry on blade and m_ridge, and intentional asymmetry on wedge.
    mid_all = np.flatnonzero(np.abs(blunt.point["curve_u"] - 0.5) < 1e-4)
    pos_mid = blunt.point["position"][mid_all]
    if section in ("blade", "m_ridge"):
        assert abs(float(pos_mid[:, 0].mean())) < 1e-5
        apex_x = float(pos_mid[pos_mid[:, 2] >= pos_mid[:, 2].max() - 1e-5, 0].mean())
        assert abs(apex_x) < 1e-5
    elif section == "wedge":
        apex_x = float(pos_mid[int(np.argmax(pos_mid[:, 2])), 0])
        assert apex_x < -0.004, f"wedge ridge should be asymmetrically biased, got x={apex_x}"


@pytest.mark.parametrize("section", ["blade", "m_ridge", "wedge"])
def test_new_sections_work_across_y_splits_canopy_and_sheet(section: Any) -> None:  # noqa: ANN401
    # Y-split
    forked = hair.hair_guides(
        guides={
            "trunk": {"points": [[0, 0.3, 0], [0, 0.2, 0.01], [0, 0.15, 0.01]], "width": 0.05, "thickness": 0.014},
            "left": {
                "parent": "trunk",
                "branch_at": 2,
                "points": [[-0.025, 0.07, 0.015], [-0.04, 0.0, 0.02]],
                "width": 0.024,
                "thickness": 0.009,
            },
            "right": {
                "parent": "trunk",
                "branch_at": 2,
                "points": [[0.025, 0.07, 0.015], [0.04, 0.0, 0.02]],
                "width": 0.024,
                "thickness": 0.009,
            },
        }
    )
    fork_cards, fork_rep = hair.hair_cards(forked, section=section, tip="welded_point")
    assert fork_rep["splits"] == 1
    assert fork_rep["diagnostics"]["open_boundary_edges"] == 0
    assert fork_rep["diagnostics"]["nonmanifold_edges"] == 0
    assert all(z["inverted_faces"] == 0 for z in fork_rep["diagnostics"]["zones"])
    _assert_clean_uvs(fork_cards, f"y_split/{section}")

    # Canopy
    canopy_guides = hair.hair_guides(
        guides={
            f"g{i}": {
                "points": [[(i - 1) * 0.035, 0.2, 0], [(i - 1) * 0.035, 0.1, 0.01], [(i - 1) * 0.035, 0, 0.015]],
                "width": 0.03,
                "thickness": 0.01,
                "normal": [0, 0, 1],
            }
            for i in range(3)
        }
    )
    canopy_mesh, canopy_rep = hair.hair_canopy(canopy_guides, split_u=0.35, section=section, tip="welded_point")
    assert canopy_rep["diagnostics"]["open_boundary_edges"] == 0
    assert canopy_rep["diagnostics"]["nonmanifold_edges"] == 0
    assert all(z["inverted_faces"] == 0 for z in canopy_rep["diagnostics"]["zones"])
    _assert_clean_uvs(canopy_mesh, f"canopy/{section}")

    # Sheet
    rails = hair.hair_guides(
        guides={
            "l": {"points": [[-0.03, 0.2, 0], [-0.02, 0.1, 0.01], [-0.01, 0, 0]], "normal": [0, 0, 1]},
            "r": {"points": [[0.03, 0.2, 0], [0.02, 0.1, 0.01], [0.01, 0, 0]], "normal": [0, 0, 1]},
        }
    )
    sheet_mesh, sheet_rep = hair.hair_sheet(rails, section=section, tip="quad_chisel", samples=6)
    assert sheet_rep["pairs"] == 1
    assert _signed_volume(sheet_mesh) > 0.0
    _assert_clean_uvs(sheet_mesh, f"sheet/{section}")


def test_custom_creases_on_closed_rotated_and_open_sections() -> None:
    guides = _straight_guides(width=0.04, thickness=0.014, samples=5)
    # CCW rotated polygon where the dorsal apex [0, 1] is at index 0.
    ccw_poly = [[0.0, 1.0], [-0.5, 0.6], [-1.0, 0.0], [0.0, 0.2], [1.0, 0.0], [0.5, 0.6]]
    smooth, _ = hair.hair_cards(guides, custom_section=ccw_poly, custom_closed=True, custom_creases=[], tip="blunt_cap")
    creased, rep = hair.hair_cards(
        guides, custom_section=ccw_poly, custom_closed=True, custom_creases=[0], tip="blunt_cap"
    )
    assert rep["diagnostics"]["open_boundary_edges"] == 0
    assert rep["diagnostics"]["nonmanifold_edges"] == 0
    assert all(z["inverted_faces"] == 0 for z in rep["diagnostics"]["zones"])
    assert not _outer_ridge_split_angles(smooth)
    angles = _outer_ridge_split_angles(creased)
    assert angles
    assert max(angles) > 35.0
    _assert_clean_uvs(creased, "custom_creases closed")

    # Open V-profile with interior crease at index 1.
    open_v = [[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    open_creased, open_rep = hair.hair_cards(
        guides, custom_section=open_v, custom_closed=False, custom_creases=[1], tip="blunt_cap"
    )
    assert open_rep["diagnostics"]["nonmanifold_edges"] == 0
    assert max(_outer_ridge_split_angles(open_creased)) > 35.0

    # hair_sheet also honors custom_creases.
    rails = hair.hair_guides(
        guides={
            "l": {"points": [[-0.03, 0.2, 0], [-0.03, 0, 0]], "normal": [0, 0, 1]},
            "r": {"points": [[0.03, 0.2, 0], [0.03, 0, 0]], "normal": [0, 0, 1]},
        }
    )
    sheet_smooth, _ = hair.hair_sheet(
        rails,
        custom_section=ccw_poly,
        custom_closed=True,
        custom_creases=[],
        thickness_m=0.02,
        tip="blunt_cap",
        samples=4,
    )
    sheet_creased, _ = hair.hair_sheet(
        rails,
        custom_section=ccw_poly,
        custom_closed=True,
        custom_creases=[0],
        thickness_m=0.02,
        tip="blunt_cap",
        samples=4,
    )
    assert not _outer_ridge_split_angles(sheet_smooth)
    assert max(_outer_ridge_split_angles(sheet_creased)) > 35.0


@pytest.mark.parametrize("section", ["crescent", "blade", "m_ridge"])
def test_parameterized_grooves_depth_and_open_u(section: Any) -> None:  # noqa: ANN401
    guides = _straight_guides(width=0.04, thickness=0.014, samples=11)

    def groove_dip(card: Geometry, target_u: float) -> float:
        outer = np.unique(card.corner["point"][np.repeat(card.face["region/outer"], card.face["size"])])
        at = card.point["position"][outer][np.abs(card.point["curve_u"][outer] - target_u) < 1e-4]
        order = np.argsort(at[:, 0])
        xs = at[order, 0]
        z = at[order, 2]
        # Measure the dip specifically at the two groove centers (x = +/- width / 6 = +/- 0.00667 m).
        dips = []
        for target_x in (-0.04 / 6.0, 0.04 / 6.0):
            idx = int(np.argmin(np.abs(xs - target_x)))
            if 0 < idx < len(z) - 1:
                dips.append(float(min(z[idx - 1], z[idx + 1]) - z[idx]))
        return max(dips) if dips else 0.0

    shallow, rep_s = hair.hair_cards(
        guides, section=section, grooves=2, groove_depth=0.25, groove_open_u=0.5, tip="blunt_cap", max_turn_deg=None
    )
    deep, rep_d = hair.hair_cards(
        guides, section=section, grooves=2, groove_depth=0.90, groove_open_u=0.5, tip="blunt_cap", max_turn_deg=None
    )
    early, _ = hair.hair_cards(
        guides, section=section, grooves=2, groove_depth=0.70, groove_open_u=0.0, tip="blunt_cap", max_turn_deg=None
    )
    late, _ = hair.hair_cards(
        guides, section=section, grooves=2, groove_depth=0.70, groove_open_u=0.8, tip="blunt_cap", max_turn_deg=None
    )
    for label, card, rep in (("shallow", shallow, rep_s), ("deep", deep, rep_d)):
        assert rep["diagnostics"]["open_boundary_edges"] == 0
        assert rep["diagnostics"]["nonmanifold_edges"] == 0
        assert all(z["inverted_faces"] == 0 for z in rep["diagnostics"]["zones"])
        assert _signed_volume(card) > 0.0
        _assert_clean_uvs(card, f"{section} {label}")

    assert groove_dip(deep, 0.8) > groove_dip(shallow, 0.8) * 1.5
    assert groove_dip(early, 0.0) > groove_dip(late, 0.0) * 1.5


def test_independent_tip_thickness_and_root_flatness() -> None:
    guides = _straight_guides(width=0.04, thickness=0.014, samples=11)
    base, _ = hair.hair_cards(guides, section="blade", tip="blunt_cap", tip_width=0.6, max_turn_deg=None)
    blade, rep = hair.hair_cards(
        guides,
        section="blade",
        tip="blunt_cap",
        tip_width=0.6,
        tip_thickness=0.05,
        root_flatness=0.85,
        max_turn_deg=None,
    )
    assert rep["diagnostics"]["open_boundary_edges"] == 0
    assert rep["diagnostics"]["nonmanifold_edges"] == 0
    assert all(z["inverted_faces"] == 0 for z in rep["diagnostics"]["zones"])
    _assert_clean_uvs(blade, "blade tip_thickness + root_flatness")

    def dims_at(card: Geometry, target_u: float) -> tuple[float, float]:
        pts = card.point["position"][np.abs(card.point["curve_u"] - target_u) < 1e-4]
        return float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 2]))

    b_rw, b_rt = dims_at(base, 0.0)
    t_rw, t_rt = dims_at(blade, 0.0)
    assert t_rw == pytest.approx(b_rw, abs=1e-5)
    assert t_rt < 0.25 * b_rt

    b_mw, b_mt = dims_at(base, 0.5)
    t_mw, t_mt = dims_at(blade, 0.5)
    assert t_mw == pytest.approx(b_mw, abs=1e-5)
    assert t_mt == pytest.approx(b_mt, abs=1e-5)

    b_tw, b_tt = dims_at(base, 1.0)
    t_tw, t_tt = dims_at(blade, 1.0)
    assert t_tw == pytest.approx(b_tw, abs=1e-5)
    assert t_tt < 0.25 * b_tt

    # Wide blunt_cap with taper_from + tip_thickness only (width stays full, thickness thins).
    wide_thin, wt_rep = hair.hair_cards(
        guides, section="blade", tip="blunt_cap", tip_thickness=0.05, taper_from=0.6, max_turn_deg=None
    )
    assert wt_rep["diagnostics"]["open_boundary_edges"] == 0
    w_tip, th_tip = dims_at(wide_thin, 1.0)
    assert w_tip == pytest.approx(0.04, abs=1e-4)
    assert th_tip < 0.002

    # root_flatness also flattens hair_sheet roots cleanly.
    rails = hair.hair_guides(
        guides={
            "l": {"points": [[-0.02, 0.2, 0], [-0.02, 0.1, 0], [-0.02, 0, 0]], "normal": [0, 0, 1]},
            "r": {"points": [[0.02, 0.2, 0], [0.02, 0.1, 0], [0.02, 0, 0]], "normal": [0, 0, 1]},
        }
    )
    s_base, _ = hair.hair_sheet(rails, section="blade", thickness_m=0.012, tip="blunt_cap", samples=9)
    s_flat, _ = hair.hair_sheet(
        rails, section="blade", thickness_m=0.012, root_flatness=0.85, tip="blunt_cap", samples=9
    )
    assert dims_at(s_flat, 0.0)[1] < 0.25 * dims_at(s_base, 0.0)[1]


@pytest.mark.parametrize("section", ["crescent", "diamond", "blade", "m_ridge", "wedge"])
@pytest.mark.parametrize(
    "cut",
    [
        [[0.0, 1.0], [1.0, 0.88]],
        [[0.0, 1.0], [0.5, 0.82], [1.0, 0.96]],
        [[0.0, 0.96], [0.25, 0.82], [0.5, 1.0], [0.75, 0.84], [1.0, 0.93]],
    ],
    ids=["slant", "two_tooth", "three_tooth"],
)
def test_feathered_multi_tooth_cuts_sharp_manifold_open_hollows_and_clean_uvs(
    section: Any,  # noqa: ANN401
    cut: list[list[float]],
) -> None:
    guides = _straight_guides(width=0.04, thickness=0.012, samples=9, cut=cut)
    feathered, rep = hair.hair_cards(guides, section=section, cut_tip="feathered", max_turn_deg=None)
    assert rep["diagnostics"]["open_boundary_edges"] == 0
    assert rep["diagnostics"]["open_boundary_loops"] == 0
    assert rep["diagnostics"]["nonmanifold_edges"] == 0
    assert all(z["inverted_faces"] == 0 for z in rep["diagnostics"]["zones"])
    assert all(z["degenerate_triangles"] == 0 for z in rep["diagnostics"]["zones"])
    assert _signed_volume(feathered) > 0.0
    _assert_clean_uvs(feathered, f"feathered/{section}")

    # Feathered tip has ~0 Z thickness at every terminal column, unlike blunt cut_tip="blunt".
    blunt, _ = hair.hair_cards(guides, section=section, cut_tip="blunt", max_turn_deg=None)
    tip_f = feathered.point["position"][np.abs(feathered.point["curve_u"] - 1.0) < 1e-4]
    tip_b = blunt.point["position"][np.abs(blunt.point["curve_u"] - 1.0) < 1e-4]
    assert float(np.ptp(tip_b[:, 2])) > 0.008
    for x_val in np.unique(np.round(tip_f[:, 0], 4)):
        zs = tip_f[np.abs(tip_f[:, 0] - x_val) < 1e-4, 2]
        assert float(np.ptp(zs)) < 1e-5

    # Every hollow notch stays open right through with zero ray hits below the notch.
    for across, along in cut[1:-1]:
        if along < 0.9:
            eye = [(across - 0.5) * 0.04, 0.2 * (1.0 - along - 0.04), 0.5]
            hits = mesh.ray_hits(feathered, [eye], [[0.0, 0.0, -1.0]])
            assert len(hits["point"]) == 0


def test_feathered_cut_works_on_surface_strips_and_canopy() -> None:
    # Surface strip with curve_outside + feathered 3-tooth bang + root_flatness.
    xs = np.linspace(-0.04, 0.04, 5)
    ys = np.linspace(0.2, 0.0, 5)
    grid = np.array([[x, y, 0.02 * (1.0 - (x / 0.04) ** 2)] for y in ys for x in xs], dtype=np.float32)
    faces = [[r * 5 + c, r * 5 + c + 1, (r + 1) * 5 + c + 1, (r + 1) * 5 + c] for r in range(4) for c in range(4)]
    shell = Geometry.polygons(grid, faces, sizes=4)
    curves, _ = surface.surface_grid_curves(
        shell,
        strips={
            "bang": {"across": [0.2, 0.8], "cut": [[0.0, 0.96], [0.25, 0.82], [0.5, 1.0], [0.75, 0.84], [1.0, 0.93]]}
        },
    )
    cards, rep = hair.hair_cards(curves, section="blade", root_flatness=0.7, cut_tip="feathered")
    assert rep["diagnostics"]["open_boundary_edges"] == 0
    assert rep["diagnostics"]["nonmanifold_edges"] == 0
    assert all(z["inverted_faces"] == 0 for z in rep["diagnostics"]["zones"])
    _assert_clean_uvs(cards, "surface strip blade feathered")

    # Canopy with feathered multi-tooth lock end.
    canopy_guides = hair.hair_guides(
        guides={
            f"g{k}": {
                "points": [[0.03 * k, 0.2, 0], [0.03 * k, 0.1, 0.01], [0.03 * k, 0, 0.015]],
                "width": 0.03,
                "thickness": 0.01,
                "normal": [0, 0, 1],
                **({"cut": [[0.0, 1.0], [0.5, 0.82], [1.0, 0.95]]} if k == 1 else {}),
            }
            for k in range(3)
        }
    )
    canopy_mesh, c_rep = hair.hair_canopy(canopy_guides, section="blade", cut_tip="feathered")
    assert c_rep["diagnostics"]["open_boundary_edges"] == 0
    assert c_rep["diagnostics"]["nonmanifold_edges"] == 0
    assert all(z["inverted_faces"] == 0 for z in c_rep["diagnostics"]["zones"])
    _assert_clean_uvs(canopy_mesh, "canopy blade feathered")


def test_determinism_and_strict_negative_input_validation() -> None:
    guides = _straight_guides(width=0.04, thickness=0.012, samples=7, cut=[[0.0, 1.0], [0.5, 0.85], [1.0, 0.95]])
    a, _ = hair.hair_cards(guides, section="m_ridge", grooves=2, groove_depth=0.6, root_flatness=0.5)
    b, _ = hair.hair_cards(guides, section="m_ridge", grooves=2, groove_depth=0.6, root_flatness=0.5)
    np.testing.assert_array_equal(a.point["position"], b.point["position"])
    np.testing.assert_array_equal(a.corner["normal"], b.corner["normal"])
    np.testing.assert_array_equal(a.corner["uv"], b.corner["uv"])
    np.testing.assert_array_equal(a.corner["uv1"], b.corner["uv1"])

    plain = _straight_guides()
    # Reject bools for numeric arguments with TypeError.
    bool_cases: tuple[dict[str, Any], ...] = (
        {"grooves": True},
        {"groove_depth": True},
        {"groove_open_u": False},
        {"tip_width": True},
        {"tip_thickness": True},
        {"taper_from": False},
        {"root_flatness": True},
        {"custom_section": [[-1, 0], [0, 1], [1, 0], [0, -0.5]], "custom_creases": [True]},
    )
    for bad_bool in bool_cases:
        with pytest.raises(TypeError):
            hair.hair_cards(plain, **bad_bool)

    # Reject NaN/Inf, negative, out-of-range, and unknown names cleanly with ValueError.
    value_cases: tuple[tuple[dict[str, Any], str], ...] = (
        ({"groove_depth": float("nan")}, r"finite real number"),
        ({"groove_depth": float("inf")}, r"finite real number"),
        ({"groove_depth": -0.1}, r"groove_depth"),
        ({"groove_depth": 1.2}, r"groove_depth"),
        ({"groove_open_u": -0.1}, r"groove_open_u"),
        ({"groove_open_u": 1.1}, r"groove_open_u"),
        ({"tip_thickness": -0.1}, r"tip_thickness"),
        ({"tip_thickness": 1.5}, r"tip_thickness"),
        ({"tip_thickness": float("nan")}, r"finite real number"),
        ({"root_flatness": -0.1}, r"root_flatness"),
        ({"root_flatness": 1.1}, r"root_flatness"),
        ({"root_flatness": float("inf")}, r"finite real number"),
        ({"section": "not_a_section"}, r"section.*one of"),
        ({"cut_tip": "jagged"}, r"cut_tip.*one of"),
        ({"section": "diamond", "grooves": 1}, r"at most 4"),
        ({"section": "wedge", "grooves": 1}, r"at most 4"),
        ({"section": "flat", "grooves": 1}, r"at most 4"),
        ({"custom_creases": [1]}, r"custom_creases requires custom_section"),
        ({"custom_section": [[-1, 0], [0, 1], [1, 0], [0, -0.5]], "custom_creases": [4]}, r"out of range"),
        ({"custom_section": [[-1, 0], [0, 1], [1, 0], [0, -0.5]], "custom_creases": [-1]}, r"custom_creases.*>= 0"),
    )
    for bad_val, pattern in value_cases:
        with pytest.raises(ValueError, match=pattern):
            hair.hair_cards(plain, **bad_val)


def test_grooved_m_ridge_root_cap_outward_and_clean_uvs() -> None:
    g_straight = _straight_guides(width=0.04, thickness=0.014, samples=11)
    for grooves, depth in ((2, 0.7), (4, 0.5), (4, 0.9)):
        card, rep = hair.hair_cards(
            g_straight,
            section="m_ridge",
            grooves=grooves,
            groove_depth=depth,
            groove_open_u=0.5,
            tip="blunt_cap",
            max_turn_deg=None,
        )
        assert rep["diagnostics"]["open_boundary_edges"] == 0
        assert rep["diagnostics"]["nonmanifold_edges"] == 0
        _assert_clean_uvs(card, f"m_ridge g={grooves} d={depth}")
        _assert_no_self_intersections(card, f"m_ridge g={grooves} d={depth}")
        pos = card.point["position"].astype(np.float64)
        u = card.point["curve_u"]
        cpts, sizes = card.corner["point"], card.face["size"]
        off = 0
        for s in sizes.tolist():
            fpts = [int(cpts[off + k]) for k in range(s)]
            off += s
            if all(abs(float(u[p])) < 1e-5 for p in fpts):
                for k in range(1, s - 1):
                    n3d = np.cross(pos[fpts[k]] - pos[fpts[0]], pos[fpts[k + 1]] - pos[fpts[0]])
                    assert n3d[1] >= 0.0, f"m_ridge g={grooves} d={depth} inverted root cap normal {n3d}"


@pytest.mark.parametrize("section", ["blade", "m_ridge", "wedge"])
def test_concave_rim_diagonals_no_self_intersection_under_steep_taper(section: Any) -> None:  # noqa: ANN401
    g_straight = _straight_guides(width=0.04, thickness=0.014, samples=11)
    rails = hair.hair_guides(
        guides={
            "l": {"points": [[-0.02, 0.2, 0], [-0.02, 0.1, 0], [-0.02, 0, 0]], "normal": [0, 0, 1]},
            "r": {"points": [[0.02, 0.2, 0], [0.02, 0.1, 0], [0.02, 0, 0]], "normal": [0, 0, 1]},
        }
    )
    for tt, rf in ((0.05, 0.85), (0.01, 0.95)):
        card, rep = hair.hair_cards(
            g_straight,
            section=section,
            tip="blunt_cap",
            tip_width=0.6,
            tip_thickness=tt,
            root_flatness=rf,
            max_turn_deg=None,
        )
        assert rep["diagnostics"]["open_boundary_edges"] == 0
        assert rep["diagnostics"]["nonmanifold_edges"] == 0
        _assert_clean_uvs(card, f"cards/{section}/tt={tt}/rf={rf}")
        _assert_no_self_intersections(card, f"cards/{section}/tt={tt}/rf={rf}")
    for rf in (0.85, 0.95):
        sheet_mesh, _ = hair.hair_sheet(
            rails, section=section, thickness_m=0.012, root_flatness=rf, tip="blunt_cap", samples=9
        )
        _assert_clean_uvs(sheet_mesh, f"sheet/{section}/rf={rf}")
        _assert_no_self_intersections(sheet_mesh, f"sheet/{section}/rf={rf}")


@pytest.mark.parametrize("section", ["crescent", "blade", "m_ridge"])
def test_feathered_cuts_with_grooves_no_self_intersection(section: Any) -> None:  # noqa: ANN401
    cuts: tuple[tuple[str, list[list[float]]], ...] = (
        ("slant", [[0.0, 1.0], [1.0, 0.85]]),
        ("two_tooth", [[0.0, 1.0], [0.5, 0.80], [1.0, 0.96]]),
        ("three_tooth", [[0.0, 0.96], [0.25, 0.82], [0.5, 1.0], [0.75, 0.84], [1.0, 0.93]]),
    )
    for cname, cut in cuts:
        g_cut = _straight_guides(width=0.04, thickness=0.012, samples=9, cut=cut)
        for grooves in (2, 4):
            for depth in (0.5, 0.8):
                card, rep = hair.hair_cards(
                    g_cut,
                    section=section,
                    grooves=grooves,
                    groove_depth=depth,
                    cut_tip="feathered",
                    max_turn_deg=None,
                )
                assert rep["diagnostics"]["open_boundary_edges"] == 0
                assert rep["diagnostics"]["nonmanifold_edges"] == 0
                _assert_clean_uvs(card, f"grooved_feathered/{section}/g={grooves}/d={depth}/{cname}")
                _assert_no_self_intersections(card, f"grooved_feathered/{section}/g={grooves}/d={depth}/{cname}")


@pytest.mark.parametrize("section", ["crescent", "diamond", "blade", "m_ridge", "wedge"])
def test_feathered_cuts_arched_wide_and_canopy_no_self_intersection(section: Any) -> None:  # noqa: ANN401
    cuts: tuple[tuple[str, list[list[float]]], ...] = (
        ("slant", [[0.0, 1.0], [1.0, 0.85]]),
        ("two_tooth", [[0.0, 1.0], [0.5, 0.80], [1.0, 0.96]]),
        ("three_tooth", [[0.0, 0.96], [0.25, 0.82], [0.5, 1.0], [0.75, 0.84], [1.0, 0.93]]),
    )
    arch_pts = [[0.0, 0.25 * (1.0 - k / 10.0), 0.03 * math.sin(math.pi * k / 10.0)] for k in range(11)]
    for cname, cut in cuts:
        g_arch = hair.hair_guides(
            guides={"lock": {"points": arch_pts, "width": 0.04, "thickness": 0.012, "normal": [0, 0, 1], "cut": cut}}
        )
        g_wide = _straight_guides(width=0.08, thickness=0.012, samples=11, cut=cut)
        for glabel, guides in (("arch", g_arch), ("wide", g_wide)):
            card, rep = hair.hair_cards(guides, section=section, cut_tip="feathered")
            assert rep["diagnostics"]["open_boundary_edges"] == 0
            assert rep["diagnostics"]["nonmanifold_edges"] == 0
            _assert_clean_uvs(card, f"feathered/{glabel}/{section}/{cname}")
            _assert_no_self_intersections(card, f"feathered/{glabel}/{section}/{cname}")

    canopy_guides = hair.hair_guides(
        guides={
            f"g{i}": {
                "points": [[0.035 * i, 0.25 * (1.0 - k / 6.0), 0.025 * math.sin(math.pi * k / 6.0)] for k in range(7)],
                "width": 0.035,
                "thickness": 0.012,
                "normal": [0, 0, 1],
                "cut": [[0.0, 1.0], [0.5, 0.80], [1.0, 0.96]],
            }
            for i in range(3)
        }
    )
    canopy_mesh, c_rep = hair.hair_canopy(canopy_guides, section=section, cut_tip="feathered", root_flatness=0.7)
    assert c_rep["diagnostics"]["open_boundary_edges"] == 0
    assert c_rep["diagnostics"]["nonmanifold_edges"] == 0
    _assert_clean_uvs(canopy_mesh, f"canopy_arch_feathered/{section}")
    _assert_no_self_intersections(canopy_mesh, f"canopy_arch_feathered/{section}")


def test_sheet_crest_moves_across_the_lock_and_preserves_corresponding_edges() -> None:
    left: list[list[float]] = [[0, 0.1, 0], [-0.01, 0.08, 0], [-0.02, 0.03, 0], [0, 0, 0]]
    right = [[-x, y, z] for x, y, z in left]
    crest = [[0, 0.1, 0], [-0.004, 0.08, 0.003], [0.007, 0.03, 0.008], [0, 0, 0]]
    rails = hair.hair_guides(guides={"a": {"points": left}, "b": {"points": right}, "t": {"points": crest}})
    for pair in ((0, 1, 2), (1, 0, 2)):
        result, report = hair.hair_sheet(rails, pairs=[pair], samples=7)
        assert report["pairs"] == 1
        assert result.face["region/t"].all()
        assert _signed_volume(result) > 0
        for pt in [*left[1:], *right[1:], *crest[1:]]:
            assert np.linalg.norm(result.point["position"] - pt, axis=1).min() < 1e-8


def test_sheet_crest_rejects_a_local_flip() -> None:
    rails = hair.hair_guides(
        guides={
            "a": {"points": [[-0.01, 0.1, 0], [-0.01, 0.05, 0], [0, 0, 0]]},
            "b": {"points": [[0.01, 0.1, 0], [0.01, 0.05, 0], [0, 0, 0]]},
            "t": {"points": [[0, 0.1, 0.01], [0, 0.05, -0.005], [0, 0, 0]]},
        },
    )
    with pytest.raises(ValueError, match="pair 0, station 1"):
        hair.hair_sheet(rails, pairs=[(0, 1, 2)])


def test_sheet_mixes_a_pair_and_a_crest_and_checks_correspondence() -> None:
    rails = hair.hair_guides(
        guides={
            "a": {"points": [[-0.01, 0.1, 0], [-0.01, 0.05, 0], [0, 0, 0]]},
            "b": {"points": [[0.01, 0.1, 0], [0.01, 0.05, 0], [0, 0, 0]]},
            "c": {"points": [[0, 0.1, 0.002], [0.003, 0.05, 0.005], [0, 0, 0]]},
            "d": {"points": [[0.02, 0.1, 0], [0.03, 0, 0]]},
            "e": {"points": [[0.04, 0.1, 0], [0.03, 0, 0]]},
        },
    )
    for section in ("diamond", "blade"):
        result, report = hair.hair_sheet(rails, pairs=[(3, 4), (0, 1, 2)], section=section)
        assert report["pairs"] == 2
        np.testing.assert_array_equal(result.face["region/a"], result.face["region/c"])
        assert not np.any(result.face["region/d"] & result.face["region/c"])
    with pytest.raises(ValueError, match="same point count"):
        hair.hair_sheet(rails, pairs=[(0, 1, 3)])
    with pytest.raises(ValueError, match="omit thickness_m"):
        hair.hair_sheet(rails, pairs=[(0, 1, 2)], thickness_m=0.003)


def _three_rails(left: object, right: object, crest: object) -> Geometry:
    rails: Geometry = hair.hair_guides(
        guides={"left": {"points": left}, "right": {"points": right}, "crest": {"points": crest}}
    )
    return rails


def test_sheet_names_and_ambiguous_groups() -> None:
    a = [[-0.01, 0.1, 0], [-0.01, 0.05, 0], [0, 0, 0]]
    b = [[0.01, 0.1, 0], [0.01, 0.05, 0], [0, 0, 0]]
    t = [[0, 0.1, 0.002], [0.004, 0.05, 0.006], [0, 0, 0]]
    rails = _three_rails(a, b, t)
    named, _ = hair.hair_sheet(rails, pairs=[("left", "right", "crest")])
    numbered, _ = hair.hair_sheet(rails, pairs=[(1, 2, 0)])
    np.testing.assert_array_equal(named.point["position"], numbered.point["position"])
    with pytest.raises(ValueError, match=r"order.*sorts names"):
        hair.hair_sheet(rails, pairs=[(0, 1, 2)])
    with pytest.raises(ValueError, match=r"no rail named.*missing.*crest.*left.*right"):
        hair.hair_sheet(rails, pairs=[("left", "right", "missing")])
    with pytest.raises(ValueError, match="rail 1 occurs twice"):
        hair.hair_sheet(rails, pairs=[("left", "right", 1)])
    with pytest.raises(ValueError, match="rail 9 out of range"):
        hair.hair_sheet(rails, pairs=[(1, 2, 9)])
    two = hair.hair_guides(
        guides={f"{key}{i}": {"points": points} for i in range(2) for key, points in (("a", a), ("b", b), ("t", t))}
    )
    with pytest.raises(ValueError, match=r"6 chains.*pairs"):
        hair.hair_sheet(two)


@pytest.mark.parametrize(
    ("x", "z", "reason"), [(0.011, 0.002, "outside the rims"), (0, 0, "flat crest"), (0, -0.001, "behind the section")]
)
def test_sheet_explains_bad_crest(x: float, z: float, reason: str) -> None:
    rails = _three_rails(
        [[-0.01, 0.1, 0], [-0.01, 0.05, 0], [0, 0, 0]],
        [[0.01, 0.1, 0], [0.01, 0.05, 0], [0, 0, 0]],
        [[0, 0.1, 0.005], [x, 0.05, z], [0, 0, 0]],
    )
    with pytest.raises(ValueError, match=rf"pair 0, station 1: .*{reason}.* m"):
        hair.hair_sheet(rails, pairs=[("left", "right", "crest")])


def test_sheet_distinguishes_twist_and_pinched_rims() -> None:
    a = [[-0.01, 0.1, 0], [-0.01, 0.05, 0], [0.01, 0, 0]]
    b = [[0.01, 0.1, 0], [0.01, 0.05, 0], [-0.01, 0, 0]]
    t = [[0, 0.1, 0.005], [0, 0.05, 0.005], [0, 0, -0.005]]
    with pytest.raises(ValueError, match="station 2: section twists 180"):
        hair.hair_sheet(_three_rails(a, b, t), pairs=[(1, 2, 0)])
    a[1] = b[1] = [0, 0.05, 0]
    with pytest.raises(ValueError, match="station 1: edges meet"):
        hair.hair_sheet(_three_rails(a, b, t), pairs=[(1, 2, 0)])


@pytest.mark.parametrize("per_turn", [3, 4])
def test_sheet_transport_allows_sparse_curls(per_turn: int) -> None:
    angle = np.linspace(0, 4 * np.pi, 2 * per_turn + 1)
    radial = np.c_[np.cos(angle), 0 * angle, np.sin(angle)]
    c = 0.02 * radial + np.c_[0 * angle, -0.024 * angle / np.pi, 0 * angle]
    rails = _three_rails(c + np.array([0, 0.004, 0]), c - np.array([0, 0.004, 0]), c + radial * 0.003)
    result, _ = hair.hair_sheet(rails, pairs=[(1, 2, 0)])
    assert not len(mesh.intersecting_faces(result)["crossing"])


def test_sheet_uses_the_crest_side_and_the_neighbouring_span_at_a_pinched_root() -> None:
    # Default guide normals point along +Z. This crest points along +X instead.
    rails = _three_rails(
        [[0, 0.1, 0], [0, 0.05, 0.01], [0, 0, 0]],
        [[0, 0.1, 0], [0, 0.05, -0.01], [0, 0, 0]],
        [[0.002, 0.1, 0], [0.005, 0.05, 0], [0, 0, 0]],
    )
    result, _ = hair.hair_sheet(rails, pairs=[(1, 2, 0)])
    for pt in [[0.002, 0.1, 0], [0.005, 0.05, 0]]:
        assert np.linalg.norm(result.point["position"] - pt, axis=1).min() < 1e-8
    flipped = _three_rails(
        [[-0.01, 0.1, 0], [-0.01, 0.05, 0], [0, 0, 0]],
        [[0.01, 0.1, 0], [0.01, 0.05, 0], [0, 0, 0]],
        [[0, 0.1, -0.002], [0, 0.05, -0.005], [0, 0, 0]],
    )
    result, _ = hair.hair_sheet(flipped, pairs=[(1, 2, 0)])
    assert result.point["position"][:, 2].min() == pytest.approx(-0.005)


def test_sheet_rounded_endpoints_and_real_endpoint_errors() -> None:
    y = np.float32(1.5)
    high = np.nextafter(y, np.float32(2))
    low = np.nextafter(y, np.float32(1))
    a = [[-0.01, y, 0.1], [-0.01, y, 0.05], [0, high, 0]]
    b = [[0.01, y, 0.1], [0.01, y, 0.05], [0, low, 0]]
    t = [[0, high, 0.1], [0, y - 0.005, 0.05], [0, y, 0]]
    hair.hair_sheet(_three_rails(a, b, t), pairs=[(1, 2, 0)])
    t[0] = [0.01 + 1e-7, y, 0.1]
    hair.hair_sheet(_three_rails(a, b, t), pairs=[(1, 2, 0)])
    t[0] = [0.01 + 1e-5, y, 0.1]
    with pytest.raises(ValueError, match="outside the rims"):
        hair.hair_sheet(_three_rails(a, b, t), pairs=[(1, 2, 0)])
    t[0] = [0, y + 0.0001, 0.1]
    with pytest.raises(ValueError, match="behind the section"):
        hair.hair_sheet(_three_rails(a, b, t), pairs=[(1, 2, 0)])


def test_sheet_measures_crest_displacement_including_the_end() -> None:
    a = [[-0.01, 0.1, 0], [-0.01, 0.05, 0], [-0.01, 0, 0]]
    b = [[0.01, 0.1, 0], [0.01, 0.05, 0], [0.01, 0, 0]]
    t = [[0, 0.1, 0.005], [0, 0.057, 0.005], [0, 0, 0.005]]
    _, report = hair.hair_sheet(_three_rails(a, b, t), pairs=[(1, 2, 0)])
    assert report["max_crest_deviation_m"] == pytest.approx(0.007, abs=1e-8)
    t[1][1] = 0.05
    for tip in ("blunt_cap", "welded_point", "quad_chisel"):
        result, report = hair.hair_sheet(_three_rails(a, b, t), pairs=[(1, 2, 0)], tip=tip)
        end = result.point["position"][result.point["position"][:, 1] == 0]
        assert report["max_crest_deviation_m"] == pytest.approx(0.005 - end[:, 2].max(), abs=1e-8)


@pytest.mark.parametrize("samples", [None, 11])
def test_sheet_merges_only_shared_repeated_stations(samples: int | None) -> None:
    a = np.array([[-0.01, 0.1, 0], [-0.01, 0.05, 0], [0, 0, 0]])
    b = a * [-1, 1, 1]
    t = np.array([[0, 0.1, 0.002], [0.004, 0.05, 0.006], [0, 0, 0]])
    pairs = [(1, 2, 0)]
    clean, _ = hair.hair_sheet(_three_rails(a, b, t), pairs=pairs, samples=samples)
    repeated = _three_rails(*(line[[0, 0, 1, 1, 1, 2, 2]] for line in (a, b, t)))
    result, _ = hair.hair_sheet(repeated, pairs=pairs, samples=samples)
    for domain, key in (("point", "position"), ("corner", "point"), ("corner", "uv1")):
        np.testing.assert_array_equal(getattr(result, domain)[key], getattr(clean, domain)[key])
    with pytest.raises(ValueError, match="distinct stations"):
        hair.hair_sheet(_three_rails(*(line[[0, 0]] for line in (a, b, t))), pairs=pairs)


@pytest.mark.parametrize("indices", [(1, 2), (1, 2, 0)])
def test_sheet_accepts_numpy_pairs(indices: tuple[int, ...]) -> None:
    rails = _three_rails([[-0.01, 0.1, 0], [0, 0, 0]], [[0.01, 0.1, 0], [0, 0, 0]], [[0, 0.1, 0.004], [0, 0, 0]])
    expected, _ = hair.hair_sheet(rails, pairs=[indices])
    rows = np.array([indices], dtype=np.int32)
    for pairs in (rows, list(rows)):
        result, _ = hair.hair_sheet(rails, pairs=pairs)
        np.testing.assert_array_equal(result.point["position"], expected.point["position"])


def test_crest_alone_pausing_does_not_remove_an_edge_station() -> None:
    a = np.array([[-0.01, 0.1, 0], [-0.02, 0.06, 0], [-0.01, 0.04, 0], [0, 0, 0]])
    b = a * [-1, 1, 1]
    t = [[0, 0.1, 0.002], [0, 0.06, 0.006], [0, 0.06, 0.006], [0, 0, 0]]
    result, _ = hair.hair_sheet(_three_rails(a, b, t), pairs=[("left", "right", "crest")])
    for pt in a[1:3]:
        assert np.linalg.norm(result.point["position"] - pt, axis=1).min() < 1e-8


def test_sheet_names_only_the_closest_of_many_rails() -> None:
    guides = {
        f"lock{i:02}/{side}": {"points": [[x, 0.1, i], [x, 0, i]]}
        for i in range(40)
        for side, x in (("A", 0), ("B", 1))
    }
    with pytest.raises(ValueError, match=r"Closest of 80 rails: \[\"lock31/A\", \"lock31/B\"") as error:
        hair.hair_sheet(hair.hair_guides(guides=guides), pairs=[("lock31/A", "lock31/b")])
    assert len(str(error.value)) < 300
