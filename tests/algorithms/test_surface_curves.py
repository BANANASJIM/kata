"""Tests for geodesic surface fields, surface-guided curves, volume-shell curve extraction, and live curve IR."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import connect, deform, mesh, shape, surface, volume
from kata.core.value import Geometry
from kata.kernels import native
from tests.algorithms.test_strips import fullness

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray


def _dome_geometry(rings: int = 12, sectors: int = 24, radius: float = 0.12) -> Geometry:
    pts: list[list[float]] = [[0.0, radius, 0.0]]
    for r in range(1, rings + 1):
        theta = (0.5 * math.pi) * r / rings
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(sectors):
            phi = 2.0 * math.pi * s / sectors
            pts.append([radius * st * math.cos(phi), radius * ct, radius * st * math.sin(phi)])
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
            tris.append([a, b, c])
            tris.append([a, c, d])
    return Geometry.polygons(pts, tris)


def _sphere_geometry(center: tuple[float, float, float], radius: float, rings: int = 8, sectors: int = 16) -> Geometry:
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
            tris.append([a, b, c])
            tris.append([a, c, d])
    last_row = 1 + (rings - 2) * sectors
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([last_row + s, last_row + nxt, south])
    return Geometry.polygons(pts, tris)


def _non_manifold_fin() -> Geometry:
    pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
    tris = [[0, 1, 2], [0, 1, 3], [0, 1, 4]]
    return Geometry.polygons(pts, tris)


def _assert_standard_curve_ir(curves: Geometry) -> None:
    assert curves.whole.get("deliver") is False
    assert len(curves.corner["point"]) == 0
    assert len(curves.face["size"]) == 0
    assert "point" in curves.edge
    edges = curves.edge["point"]
    assert edges.ndim == 2
    assert edges.shape[1] == 2
    assert len(edges) > 0
    n_pts = len(curves.point["position"])
    for col in ("curve_width", "curve_thickness", "curve_twist"):
        assert col in curves.point, f"missing point column {col}"
        arr = curves.point[col]
        assert arr.shape == (n_pts,)
        assert np.isfinite(arr).all()
    assert "curve_normal" in curves.point
    normals = curves.point["curve_normal"]
    assert normals.shape == (n_pts, 3)
    assert np.isfinite(normals).all()
    norms = np.linalg.norm(normals, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)


def _enclosing_tet_cage(target: Geometry, pad: float = 0.08) -> tuple[Geometry, kata.Data]:
    lo = target.point["position"].min(axis=0) - pad
    hi = target.point["position"].max(axis=0) + pad
    verts = np.array(
        [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [lo[0], hi[1], hi[2]],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 3, 1],
            [1, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 4],
            [1, 5, 4],
            [2, 3, 6],
            [3, 7, 6],
            [0, 4, 3],
            [3, 4, 7],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.uint32,
    )
    tets = [[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]]
    cage = Geometry.polygons(verts, tris, 3, point_ids=np.arange(1000, 1008, dtype=np.uint64))
    vol, _ = volume.tet_volume(cage, cells=tets)
    return cage, vol


def test_geodesic_field_queries_on_dome_and_non_manifold() -> None:
    dome = _dome_geometry(rings=12, sectors=24, radius=0.2)
    field = surface.vector_heat_field(dome, [([0.05, 0.19, 0.0], [1.0, -0.25, 0.0])])
    assert field.shape == dome.point["position"].shape
    np.testing.assert_allclose(np.linalg.norm(field, axis=1), 1.0, atol=1e-5)

    dists = surface.heat_distance(dome, [[0.0, 0.2, 0.0]])
    assert dists.shape == (len(dome.point["position"]),)
    assert dists[0] < 1e-2
    expected_eq = 0.5 * math.pi * 0.2
    np.testing.assert_allclose(dists[-24:], expected_eq, rtol=0.08)

    # Non-manifold fin rejected by manifold queries, accepted by tufted_fiedler.
    fin = _non_manifold_fin()
    with pytest.raises(ValueError, match=r"manifold|non-manifold|edge"):
        surface.vector_heat_field(fin, [([0.2, 0.2, 0.0], [1.0, 0.0, 0.0])])
    with pytest.raises(ValueError, match=r"manifold|non-manifold|edge"):
        surface.heat_distance(fin, [[0.0, 0.0, 0.0]])

    # Strip with an attached non-manifold fin: tufted_fiedler still produces clean [0, 1] ordering.
    pts = [[x * 0.2, y * 0.1, 0.0] for y in range(2) for x in range(8)]
    tris = []
    for x in range(7):
        v00, v10, v01, v11 = x, x + 1, 8 + x, 8 + x + 1
        tris.extend([[v00, v10, v11], [v00, v11, v01]])
    fin_tip = len(pts)
    pts.append([0.7, 0.05, 0.15])
    tris.append([3, 4, fin_tip])
    nm_strip = Geometry.polygons(pts, tris)
    fiedler = surface.tufted_fiedler(nm_strip)
    assert fiedler.shape == (len(pts),)
    assert np.isfinite(fiedler).all()
    assert fiedler.min() == pytest.approx(0.0, abs=1e-6)
    assert fiedler.max() == pytest.approx(1.0, abs=1e-6)
    assert abs(float(fiedler[7]) - float(fiedler[0])) > 0.8

    # Direct native isoline & stripe checks.
    packed_dome = kata.core.packing.surface(dome)
    isolines = native.marching_isolines(packed_dome, dists.tolist(), [0.1, 0.2])
    assert len(isolines) == 2
    assert all(len(line) >= 12 for line in isolines)

    stripes = native.stripe_polylines(packed_dome, field, 12.0)
    assert len(stripes) >= 2
    assert all(len(line) >= 4 for line in stripes)


def test_surface_trace_guides_lift_boundary_obstacle_clearance_and_arc_length() -> None:
    radius = 0.12
    dome = _dome_geometry(rings=12, sectors=24, radius=radius)
    obstacle_mid = _sphere_geometry((radius * 0.85, radius * 0.55, 0.0), 0.035, rings=24, sectors=48)
    # Also place a small obstacle close to the root to verify p_0 pinning and smooth clearance ramp.
    root = [0.02, math.sqrt(radius * radius - 0.02 * 0.02), 0.0]
    obstacle_near_root = _sphere_geometry((0.02, radius + 0.015, 0.015), 0.02)

    curves, report = surface.surface_trace_guides(
        dome,
        roots=[root],
        field_constraints=[([0.04, 0.11, 0.0], [1.0, -0.4, 0.0])],
        length_m=0.25,
        step_m=0.01,
        lift_profile=[0.0, 0.004, 0.008],
        width_m=0.015,
        thickness_m=0.004,
        clearance_m=0.003,
        obstacles=[obstacle_mid, obstacle_near_root],
    )
    _assert_standard_curve_ir(curves)
    assert report["curves"] == 1
    assert report["hit_boundary_count"] == 1
    assert report["max_clearance_push_m"] > 0.001

    pos = curves.point["position"].astype(np.float64)
    # Root point p_0 stays strictly pinned on dome (lift_profile[0] == 0.0).
    assert abs(float(np.linalg.norm(pos[0])) - radius) < 1e-3

    # Arc length preserved within 1% even after obstacle clearance.
    seg_lens = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    total_len = float(seg_lens.sum())
    assert abs(total_len - 0.25) / 0.25 < 0.01

    # Final obstacle clearance strictly satisfied for all points past the root ramp (u >= 0.15)
    # and curve remains smooth without sharp kinks.
    # Account for sphere mesh facet sagitta (~0.0002m for rings=24, sectors=48, r=0.035).
    obs_center = np.array([radius * 0.85, radius * 0.55, 0.0], dtype=np.float64)
    obs_radius = 0.035
    u_vals = np.linspace(0.0, 1.0, len(pos))
    post_ramp_dists = np.linalg.norm(pos[u_vals >= 0.15] - obs_center, axis=1) - obs_radius
    assert float(post_ramp_dists.min()) >= 0.003 - 3e-4, f"clearance violated: min={post_ramp_dists.min()}"
    unit_segs = np.diff(pos, axis=0) / np.maximum(seg_lens[:, None], 1e-12)
    min_turn_cos = float(np.sum(unit_segs[:-1] * unit_segs[1:], axis=1).min())
    # The tightest bend is an arc of half the free turn, which is 35 mm.
    assert min_turn_cos > math.cos(0.01 / (0.5 * 0.035)), f"curve kinked after clearance: min_turn_cos={min_turn_cos}"

    # Free-space descent after equator boundary exit drops below y = 0.
    assert float(pos[-1, 1]) < 0.0

    # Extreme length_m / step_m ratios are rejected before allocating giant polylines.
    with pytest.raises(ValueError, match="maximum supported"):
        surface.surface_trace_guides(
            dome,
            roots=[root],
            field_constraints=[([0.04, 0.11, 0.0], [1.0, -0.4, 0.0])],
            length_m=10.0,
            step_m=1e-4,
        )

    # Non-manifold surface must be explicitly rejected.
    with pytest.raises(ValueError, match="manifold"):
        surface.surface_trace_guides(
            _non_manifold_fin(),
            roots=[[0.2, 0.2, 0.0]],
            field_constraints=[([0.2, 0.2, 0.0], [1.0, 0.0, 0.0])],
            length_m=0.1,
            step_m=0.05,
        )


def _table() -> Geometry:
    points = [[x * 0.02, 0.4, y * 0.02] for y in range(21) for x in range(21)]
    faces = [[y * 21 + x, (y + 1) * 21 + x, (y + 1) * 21 + x + 1, y * 21 + x + 1] for y in range(20) for x in range(20)]
    return Geometry.polygons(points, faces, 4)


def _over_an_edge(step_m: float, length_m: float = 0.24, **more: Any) -> NDArray[np.float64]:  # noqa: ANN401
    """The points of a guide that leaves a table 10 cm from its root and hangs down from the edge."""
    guide, _ = surface.surface_trace_guides(
        _table(),
        roots=[[0.3, 0.4, 0.2]],
        field_constraints=[([0.2, 0.4, 0.2], [1, 0, 0])],
        length_m=length_m,
        step_m=step_m,
        **more,
    )
    return np.asarray(guide.point["position"], np.float64)


def test_step_sets_the_resolution_of_a_guide_and_not_its_shape() -> None:
    fine = _over_an_edge(0.0025)
    for step, near in ((0.04, 0.004), (0.02, 0.001), (0.01, 0.001), (0.005, 0.001)):
        points = _over_an_edge(step)
        assert np.linalg.norm(points - fine[:: round(step / 0.0025)], axis=1).max() < near
    # A tilt that is held to the closed form of the turn, in a direction that is not an axis of the table.
    down = np.array([0.0, -0.8, 0.6])
    tilted = _over_an_edge(0.005, free_dir=down.tolist(), free_turn_m=0.05)
    last = tilted[-1] - tilted[-2]
    turned = np.degrees(np.arccos(last @ down / np.linalg.norm(last)))
    assert turned == pytest.approx(np.degrees(2 * np.arctan(np.exp(-(0.14 - 0.0025) / 0.05))), abs=0.1)


@pytest.mark.parametrize("detach_u", [0.1, 0.27, 0.35])
def test_a_guide_lets_go_at_its_own_length_and_not_at_the_next_step(detach_u: float) -> None:
    up = [0.0, 1.0, 0.0]
    fine = _over_an_edge(0.0005, detach_u=detach_u, free_dir=up)
    for step, near in ((0.04, 0.003), (0.02, 0.001), (0.01, 0.001)):
        points = _over_an_edge(step, detach_u=detach_u, free_dir=up)
        assert np.linalg.norm(points - fine[:: round(step / 0.0005)], axis=1).max() < near


def test_free_turn_sets_how_wide_a_guide_arcs() -> None:
    reach = [_over_an_edge(0.01, free_turn_m=turn)[-1, 0] - 0.4 for turn in (0.01, 0.035, 0.1)]
    assert reach[0] < 0.02 < reach[1] < 0.06 < reach[2]
    with pytest.raises(ValueError, match="free_turn_m must be finite and positive"):
        _over_an_edge(0.01, free_turn_m=0.0)


def _combed(step_m: float, **more: Any) -> NDArray[np.float64]:  # noqa: ANN401
    """The points of guides from around the top of a dome, each combed straight down its side."""
    around = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    out = np.stack([np.cos(around), np.zeros(7), np.sin(around)], axis=1)
    guides, _ = surface.surface_trace_guides(
        _dome_geometry(rings=20, sectors=48, radius=0.1),
        roots=0.03 * out + [0, 0.0954, 0],
        field_constraints=list(zip(0.05 * out + [0, 0.0866, 0], out - [0, 0.4, 0], strict=True)),
        length_m=0.24,
        step_m=step_m,
        **more,
    )
    return np.asarray(guides.point["position"], np.float64).reshape(7, -1, 3)


SHOULDER = (0.47, 0.27, 0.19)


def test_sampling_between_walks_leaves_the_landing_unchanged() -> None:
    shoulder = _sphere_geometry(SHOULDER, 0.06, 32, 48)
    tips = [
        _over_an_edge(step, length_m=0.253, obstacles=[shoulder], lift_profile=[0.0, 0.01])[-1]
        for step in (0.02, 0.01, 0.005, 0.00025)
    ]
    for tip in tips[1:]:
        np.testing.assert_array_equal(tip, tips[0])


def test_extending_a_guide_keeps_the_earlier_landing() -> None:
    shoulder = _sphere_geometry(SHOULDER, 0.06, 32, 48)
    length = 0.253
    before = _over_an_edge(0.005, length_m=length, obstacles=[shoulder])
    for longer in (math.nextafter(length, math.inf), length + 0.0001):
        after = _over_an_edge(0.005, length_m=longer, obstacles=[shoulder])
        # Each station is at most the extra length further along the same path.
        assert np.linalg.norm(after - before, axis=1).max() <= longer - length + 1e-6


def test_adjacent_guides_landing_on_one_slope_do_not_split_at_the_crest() -> None:
    table = Geometry.polygons([[-0.09, 0, -0.08], [-0.09, 0, 0.08], [0, 0, 0.08], [0, 0, -0.08]], [[0, 1, 2, 3]], 4)
    vertices = [
        [x, -0.12 - 0.5 * (x - 0.055) + min(0.55 * z, -0.08 * z), z] for z in (-0.22, 0, 0.22) for x in (-0.1, 0.305)
    ]
    ridge = Geometry.polygons(vertices, [[0, 2, 3, 1], [2, 4, 5, 3]], 4)
    guides, report = surface.surface_trace_guides(
        table,
        roots=[[-0.06, 0, z] for z in (0.001, 0.004, 0.007)],
        field=[[1, 0, 0]] * 4,
        length_m=0.38,
        step_m=0.005,
        width_m=0.02,
        obstacles=[ridge],
        clearance_m=0.004,
    )
    assert not report["warnings"]
    points = guides.point["position"].reshape(3, -1, 3)
    assert points[..., 2].min() > 0
    np.testing.assert_allclose(np.diff(points[..., 2], axis=0), 0.003, atol=0.0001)
    slope = np.array([0.5, 1.0, 0.08])
    normals = guides.point["curve_normal"].reshape(3, -1, 3)
    assert (normals[:, -1] @ slope).min() > 0.99 * np.linalg.norm(slope)


@pytest.mark.parametrize(
    ("guides", "more"),
    [
        (_over_an_edge, {"obstacles": [_sphere_geometry(SHOULDER, 0.06, 32, 48)]}),
        (_over_an_edge, {"obstacles": [_sphere_geometry(SHOULDER, 0.06, 32, 48)], "lift_profile": [0.0, 0.01]}),
        (_over_an_edge, {"lift_profile": [0.0, 0.01, 0.02]}),
        (_over_an_edge, {"detach_u": 0.1}),
        (_over_an_edge, {"detach_u": 0.1, "free_dir": [0.2, -1.0, 0.4]}),
        (_combed, {"lift_profile": [0.0, 0.01, 0.02]}),
        (_combed, {"obstacles": [_sphere_geometry((0.11, -0.12, 0.0), 0.06, 32, 48)]}),
        (_combed, {"obstacles": [_sphere_geometry((0.08, 0.07, 0.01), 0.03)]}),
        (_combed, {"detach_u": 0.1}),
        (_combed, {"detach_u": 0.3, "free_dir": [1.0, 0.3, 0.0]}),
    ],
    ids=[
        "shoulder",
        "shoulder, lifted",
        "lifted",
        "pressed to a table",
        "pressed to a table aslant",
        "lifted off a dome",
        "over a shoulder",
        "around an ear",
        "pressed to a dome",
        "combed back over a dome",
    ],
)
def test_step_does_not_change_how_a_guide_goes_around_things(
    guides: Callable[..., NDArray[np.float64]], more: dict[str, Any]
) -> None:
    fine = guides(0.00025, **more)
    for step in (0.04, 0.02, 0.01, 0.005):
        points = guides(step, **more)
        assert np.linalg.norm(points - fine[..., :: round(step / 0.00025), :], axis=-1).max() < 0.002


def test_a_guide_bends_around_an_obstacle_without_a_kink_and_keeps_clear_of_it() -> None:
    step = 0.0025
    points = _over_an_edge(step, obstacles=[_sphere_geometry(SHOULDER, 0.06, 64, 96)], clearance_m=0.004)
    away = np.linalg.norm(points - SHOULDER, axis=1) - 0.06
    assert 0.0035 < away.min() < 0.0045
    along = np.diff(points, axis=0) / step
    np.testing.assert_allclose(np.linalg.norm(along, axis=1), 1, atol=0.01)
    # It lands in an arc of half its free turn.
    assert np.linalg.norm(np.diff(along, axis=0), axis=1).max() < 1.3 * step / (0.5 * 0.035)


def test_a_root_too_near_to_an_obstacle_leaves_it_behind_and_not_at_once() -> None:
    cap = _sphere_geometry((0.0, 0.0, 0.0), 0.103, 64, 96)
    away = np.linalg.norm(_combed(0.0025, obstacles=[cap], clearance_m=0.002), axis=2) - 0.103
    assert away[:, 0].max() < -0.002
    assert np.abs(np.diff(away[:, :15])).max() < 0.001
    assert away[:, 15:].min() > 0.0015


def _band(tube: float, off: float) -> Geometry:
    """A hair band around the head of `_combed`, with its middle `off` above the skin."""
    high = 0.05
    out = np.array([math.sqrt(0.1**2 - high**2), high]) * (1 + off / 0.1)
    turn, ring = (2 * np.pi * np.arange(n) / n for n in (96, 16))
    reach = out[0] + tube * np.cos(ring)
    points = np.stack(
        [
            np.outer(np.cos(turn), reach),
            np.tile(out[1] + tube * np.sin(ring), (96, 1)),
            np.outer(np.sin(turn), reach),
        ],
        axis=2,
    )
    faces = [
        [16 * i + j, 16 * i + (j + 1) % 16, 16 * ((i + 1) % 96) + (j + 1) % 16, 16 * ((i + 1) % 96) + j]
        for i in range(96)
        for j in range(16)
    ]
    return Geometry.polygons(points.reshape(-1, 3), faces, 4)


@pytest.mark.parametrize("tube", [0.002, 0.004, 0.008, 0.02])
@pytest.mark.parametrize("share", [0.0, 0.4, 0.8, 1.0, 1.05])
def test_guides_go_over_a_band_that_lies_on_the_head_or_just_above(tube: float, share: float) -> None:
    band = _band(tube, share * tube)
    fine = _combed(0.00025, obstacles=[band])
    assert fine[:, -1, 1].max() < -0.03
    middle = np.array([math.sqrt(0.1**2 - 0.05**2), 0.05]) * (1 + share * tube / 0.1)
    flat = np.stack([np.hypot(fine[..., 0], fine[..., 2]), fine[..., 1]], axis=2)
    past = fine[..., 1] < 0.05
    outside = np.hypot(*(flat - middle).transpose(2, 0, 1))
    # The ring of the tube has 16 sides, whose middles lie further in.
    assert outside.min() > tube * math.cos(math.pi / 16) + 0.0015
    # It passes on the outer side of the band.
    crossing = flat[np.arange(7), past.argmax(axis=1), 0]
    assert crossing.min() > middle[0]
    for step in (0.04, 0.02, 0.01, 0.005):
        near = _combed(step, obstacles=[band])
        assert np.linalg.norm(near - fine[:, :: round(step / 0.00025)], axis=2).max() < 0.002


def _slab(low: tuple[float, float, float], high: tuple[float, float, float]) -> Geometry:
    points = [[(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return Geometry.polygons(points, faces, 4)


def _egg(middle: tuple[float, float, float], reach: tuple[float, float, float], turn: float = 0.0) -> Geometry:
    ball = _sphere_geometry((0.0, 0.0, 0.0), 1.0, 24, 48)
    c, s = math.cos(turn), math.sin(turn)
    points = ball.point["position"] * reach @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) + middle
    return ball.replace(point={"position": points})


@pytest.mark.parametrize(
    "obstacle",
    [
        _egg((0.1, 0.005, 0.002), (0.022, 0.03, 0.008), 0.4),
        _egg((0.055, 0.085, 0.002), (0.018, 0.045, 0.008)),
        _egg((0.112, 0.0, 0.004), (0.018, 0.035, 0.035)),
    ],
    ids=["ear", "cat ear", "headphone"],
)
def test_guides_go_around_what_is_high_or_narrow(obstacle: Geometry) -> None:
    fine = _combed(0.00025, obstacles=[obstacle])
    # The first guide heads for it. It stays on the head, or hangs from there, and turns aside.
    on_head = fine[0, :400]
    assert np.linalg.norm(on_head, axis=1).max() < 0.101
    assert np.abs(fine[0, :, 2]).max() > 0.007
    np.testing.assert_allclose(fine[3], _combed(0.00025)[3], atol=1e-6)
    for step in (0.04, 0.02, 0.01, 0.005):
        near = _combed(step, obstacles=[obstacle])
        assert np.linalg.norm(near - fine[:, :: round(step / 0.00025)], axis=2).max() < 0.003


def test_guides_go_around_an_ear_of_a_head_that_is_an_obstacle_itself() -> None:
    ear = _egg((0.1, 0.005, 0.002), (0.022, 0.03, 0.008), 0.4)
    head, _ = mesh.combine(head=_sphere_geometry((0.0, 0.0, 0.0), 0.1, 64, 96), ear=ear)
    points = _combed(0.01, obstacles=[head])[0]
    assert np.linalg.norm(points[:15], axis=1).max() < 0.103
    assert np.abs(points[:, 2]).max() > 0.007


@pytest.mark.parametrize("lean", [-20, 0, 2, 10, 35])
def test_guides_go_around_a_post_whichever_way_it_leans(lean: float) -> None:
    slab = _slab((-0.006, -0.004, -0.008), (0.006, 0.045, 0.008))
    c, s = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    post = slab.point["position"] @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [0.36, 0.4, 0.203]
    points = _over_an_edge(0.0025, obstacles=[slab.replace(point={"position": post})])
    assert points[:, 1].max() < 0.402
    assert 0.005 < np.abs(points[:, 2] - 0.2).max() < 0.012


def test_guides_go_under_what_leaves_them_room() -> None:
    alone = _combed(0.01)
    np.testing.assert_allclose(_combed(0.01, obstacles=[_band(0.004, 0.0065)]), alone, atol=1e-6)


@pytest.mark.parametrize(("height", "slope"), [(0.006, 0.0), (0.006, 0.08), (0.015, 0.0)])
@pytest.mark.parametrize("detach_u", [None, 0.45])
def test_guides_only_lower_their_lift_as_needed_under_a_roof(
    height: float, slope: float, detach_u: float | None
) -> None:
    table = _table()
    roof = _slab((0.2, 0.4 + height, 0.12), (0.32, 0.43, 0.28))
    vertices = roof.point["position"].copy()
    vertices[:, 1] += slope * (vertices[:, 2] - 0.2)
    roots = np.array([[0.22, 0.4, z] for z in (0.19, 0.2, 0.21)])

    def trace(obstacles: list[Geometry]) -> Geometry:
        guides, report = surface.surface_trace_guides(
            table,
            roots=roots,
            field=np.tile([1, 0, 0], (len(table.point["position"]), 1)),
            length_m=0.16,
            step_m=0.005,
            lift_profile=[0.0, 0.008, 0.008],
            detach_u=detach_u,
            obstacles=obstacles,
            clearance_m=0.002,
        )
        assert not report["warnings"]
        assert isinstance(guides, Geometry)
        return guides

    guides = trace([roof.replace(point={"position": vertices})])
    x, y, z = guides.point["position"].reshape(len(roots), -1, 3).T
    assert np.diff(x, axis=0).min() > 0.004
    assert np.abs(z - roots[:, 2]).max() < 0.001
    under = x < 0.32
    assert (0.4 + height + slope * (z - 0.2) - y)[under].min() > 0.0019
    if height > 0.01:
        np.testing.assert_array_equal(guides.point["position"], trace([]).point["position"])
    assert y.min() >= 0.4
    np.testing.assert_allclose(y[-1], 0.408, atol=1e-6)


def test_the_report_tells_of_guides_that_do_not_get_past_an_obstacle() -> None:
    table = Geometry.polygons([[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]], [[0, 1, 2, 3]], 4)

    def report(*obstacles: Geometry) -> dict[str, Any]:
        told: dict[str, Any]
        _, told = surface.surface_trace_guides(
            table,
            roots=[[0.4, 0, 0.5]],
            field_constraints=[([0.5, 0, 0.5], [1, 0, 0])],
            length_m=0.3,
            step_m=0.01,
            obstacles=obstacles,
        )
        return told

    assert report() == report() | {"stuck": [], "through": [], "warnings": []}
    # A cloth across the way holds a guide on its outside, and lets it through from behind.
    cloth = [[0.5, -1, 0], [0.5, 1, 0], [0.5, 1, 1], [0.5, -1, 1]]
    behind = report(Geometry.polygons(cloth, [[0, 1, 2, 3]], 4))
    assert behind["through"] == [0]
    assert "go through an obstacle" in behind["warnings"][0]
    assert report(Geometry.polygons(cloth, [[3, 2, 1, 0]], 4))["warnings"] == []
    # A passage that ends at a wall, with a roof on it.
    sides = [_slab((0.3, -0.1, z), (0.6, 0.02, z + 0.1)) for z in (0.39, 0.51)]
    ends = [_slab((0.5, -0.1, 0.4), (0.6, 0.02, 0.6)), _slab((0.3, 0.015, 0.4), (0.6, 0.4, 0.6))]
    trapped = report(*sides, *ends)
    assert trapped["stuck"] == [0]
    assert "run on the spot" in trapped["warnings"][0]


def test_a_guide_that_slides_along_an_obstacle_does_not_go_through_it() -> None:
    for obstacle in (_sphere_geometry(SHOULDER, 0.06, 32, 48), _slab((0.33, 0.3995, 0.1), (0.37, 0.403, 0.3))):
        _, report = surface.surface_trace_guides(
            _table(),
            roots=[[0.3, 0.4, 0.2]],
            field_constraints=[([0.2, 0.4, 0.2], [1, 0, 0])],
            length_m=0.24,
            step_m=0.01,
            obstacles=[obstacle],
            clearance_m=0.0,
        )
        assert report["warnings"] == []


def test_surface_trace_guides_pole_and_part_line_flush_tangent_launch() -> None:
    radius = 0.12
    dome = _dome_geometry(rings=14, sectors=24, radius=radius)

    # 1. Launch directly from the exact dome apex vertex in 4 opposite tangent directions
    # with a flush lift profile (zero lift over the first half, smooth lift near the tip).
    flush_profile = [0.0, 0.0, 0.0, 0.004, 0.010]
    for azimuth_dir in ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]):
        # Smooth meridian-aligned tangent field pointing away from apex along azimuth_dir near the pole.
        pos_arr = dome.point["position"].astype(np.float64)
        field = np.zeros_like(pos_arr)
        az = np.array(azimuth_dir, dtype=np.float64)
        for i, p in enumerate(pos_arr):
            n = p / np.linalg.norm(p)
            t = az - n * np.dot(az, n)
            t_len = float(np.linalg.norm(t))
            field[i] = t / t_len if t_len > 1e-6 else np.array([0.0, -1.0, 0.0])

        curves, _ = surface.surface_trace_guides(
            dome,
            roots=[[0.0, radius, 0.0]],
            field=field,
            length_m=0.18,
            step_m=0.01,
            lift_profile=flush_profile,
        )
        _assert_standard_curve_ir(curves)

        pts = curves.point["position"].astype(np.float64)
        np.testing.assert_allclose(pts[0], [0.0, radius, 0.0], atol=1e-6)
        radii = np.linalg.norm(pts, axis=1)
        # First 40% of arc stays strictly flush on the dome with zero sudden radial step-out.
        flush_end = int(0.4 * len(pts))
        radial_offsets = radii[:flush_end] - radius
        assert float(np.max(np.abs(radial_offsets))) < 1.5e-3, f"unexpected step-out: {radial_offsets}"
        # Consecutive radial increments stay smooth across the entire curve.
        radial_steps = np.abs(np.diff(radii))
        assert float(np.max(radial_steps)) < 0.004, f"sudden radial jump: {radial_steps}"
        # Curve actually travels far from apex along the requested azimuth direction.
        assert float(np.dot(pts[flush_end] - pts[0], az)) > 0.05

    # 2. Launch paired curves directly from a part-line ridge on the dome to opposite sides.
    part_roots = [[0.0, math.sqrt(radius * radius - z * z), z] for z in (-0.03, 0.0, 0.03)]
    left_curves, left_rep = surface.surface_trace_guides(
        dome,
        roots=part_roots,
        field_constraints=[([0.04, 0.11, 0.0], [1.0, -0.3, 0.0])],
        length_m=0.16,
        step_m=0.01,
        lift_profile=flush_profile,
    )
    right_curves, right_rep = surface.surface_trace_guides(
        dome,
        roots=part_roots,
        field_constraints=[([-0.04, 0.11, 0.0], [-1.0, -0.3, 0.0])],
        length_m=0.16,
        step_m=0.01,
        lift_profile=flush_profile,
    )
    _assert_standard_curve_ir(left_curves)
    _assert_standard_curve_ir(right_curves)
    assert left_rep["curves"] == 3
    assert right_rep["curves"] == 3
    assert float(left_curves.point["position"][:, 0].max()) > 0.08
    assert float(right_curves.point["position"][:, 0].min()) < -0.08


def test_surface_grid_curves_strips_periodic_and_flow() -> None:
    # 1. Open quad sheet.
    sheet = surface.subd_cage([[[x * 0.1, (4 - y) * 0.1, 0.0] for x in range(5)] for y in range(5)])
    grid_curves, grid_report = surface.surface_grid_curves(
        sheet,
        strips=4,
        steps=6,
        root_point=[0.2, 0.4, 0.0],
        width_overlap=1.1,
        thickness=0.04,
    )
    _assert_standard_curve_ir(grid_curves)
    down = grid_curves.point["position"][:, 1].reshape(4, 6)
    along = (down[:, :1] - down) / (down[:, :1] - down[:, -1:])
    share = (grid_curves.point["curve_thickness"] / grid_curves.point["curve_width"]).reshape(4, 6)
    np.testing.assert_allclose(share, 0.04 * fullness(along), rtol=0.02)
    assert grid_report["curves"] == 4
    assert grid_report["points"] == 24
    assert grid_report["edges"] == 20
    # A strip starts 2 mm above the root edge.
    assert grid_report["mean_length_m"] == pytest.approx(0.402, abs=1e-4)
    assert grid_report["mean_width_m"] == pytest.approx(0.1 * 1.1, abs=1e-4)
    # Verify directed root -> tip orientation (highest Y -> lowest Y).
    edges = grid_curves.edge["point"]
    pos = grid_curves.point["position"]
    assert np.all(pos[edges[:, 1], 1] < pos[edges[:, 0], 1])

    # 2. Periodic cylindrical quad shell.
    n_u, n_v = 8, 4
    rows = []
    for v in range(n_v):
        y = 0.3 - 0.1 * v
        ring = []
        for u in range(n_u):
            phi = 2.0 * math.pi * u / n_u
            ring.append([0.1 * math.cos(phi), y, 0.1 * math.sin(phi)])
        rows.append(ring)
    cyl = surface.subd_cage(rows, closed=True)
    cyl_curves, cyl_report = surface.surface_grid_curves(cyl, strips=6, steps=5)
    _assert_standard_curve_ir(cyl_curves)
    assert cyl_report["curves"] == 6
    assert cyl_report["points"] == 30

    # 3. Arbitrary sculpted dome without strips.
    dome = _dome_geometry(rings=12, sectors=24, radius=0.15)
    stripe_curves, stripe_report = surface.surface_grid_curves(
        dome,
        spacing_m=0.045,
        steps=8,
        root_point=[0.0, 0.15, 0.0],
        width_overlap=1.05,
        thickness=0.1,
    )
    _assert_standard_curve_ir(stripe_curves)
    assert stripe_report["curves"] >= 2
    assert stripe_report["mean_width_m"] == pytest.approx(0.045 * 1.05, abs=1e-4)

    # Non-manifold rejection.
    with pytest.raises(ValueError, match=r"manifold|non-manifold|edge"):
        surface.surface_grid_curves(_non_manifold_fin(), spacing_m=0.1)


def test_live_volume_shell_connect_bind_and_follow_on_curve_ir(tmp_path: Path) -> None:
    rows = [[[x * 0.1, (3 - y) * 0.1, 0.0] for x in range(4)] for y in range(4)]

    char = (
        kata.Character(kata.Library(tmp_path))
        .apply(surface.subd_cage, "shell", rows=rows)
        .apply(surface.surface_grid_curves, "guides", surface=kata.At("shell"), strips=3, steps=4)
        .apply(connect.bind, "bind_guides", driven=kata.At("guides"), shell=kata.At("shell"))
        .apply(
            connect.follow,
            "guides",
            driven=kata.At("guides"),
            binding=kata.At("bind_guides"),
            shell=kata.Live("shell"),
        )
    )

    base_guides = char["guides"]
    assert isinstance(base_guides, Geometry)
    _assert_standard_curve_ir(base_guides)
    base_ids = base_guides.point["id"].copy()
    base_widths = base_guides.point["curve_width"].copy()

    # Translate and rotate upstream shell by 30 deg around X; live guides must follow and rotate curve_normal.
    angle = math.radians(30.0)
    ca, sa = math.cos(angle), math.sin(angle)
    rot_x = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, ca, -sa, 0.2],
        [0.0, sa, ca, 0.05],
        [0.0, 0.0, 0.0, 1.0],
    ]
    char = char.apply(shape.transform, "shell", matrix=rot_x)
    moved_guides = char["guides"]
    assert isinstance(moved_guides, Geometry)
    _assert_standard_curve_ir(moved_guides)

    np.testing.assert_array_equal(moved_guides.point["id"], base_ids)
    np.testing.assert_array_equal(moved_guides.point["curve_width"], base_widths)
    expected_pos = base_guides.point["position"].astype(np.float64) @ np.array(rot_x)[:3, :3].T + np.array(rot_x)[:3, 3]
    np.testing.assert_allclose(moved_guides.point["position"], expected_pos, atol=1e-4)
    expected_nrm = base_guides.point["curve_normal"].astype(np.float64) @ np.array(rot_x)[:3, :3].T
    np.testing.assert_allclose(moved_guides.point["curve_normal"], expected_nrm, atol=1e-3)


def test_live_volume_cage_deform_curve_normal_and_carry(tmp_path: Path) -> None:
    sheet = surface.subd_cage([[[x * 0.1, (3 - y) * 0.1, 0.0] for x in range(4)] for y in range(4)])
    curves, _ = surface.surface_grid_curves(sheet, strips=3, steps=4)
    _assert_standard_curve_ir(curves)
    cage, vol = _enclosing_tet_cage(curves)

    lib = kata.Library(tmp_path)
    cage_asset = lib.add("cage", cage, kind="geometry", source="tests", license="MIT", author="kata")
    vol_asset = lib.add("vol", vol, kind="data", source="tests", license="MIT", author="kata")
    guides_asset = lib.add("guides", curves, kind="geometry", source="tests", license="MIT", author="kata")

    # Rotate cage 90 deg around Y (pure axial twist around vertical curves!).
    rot_y_90 = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.15],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    from kata.algorithms import source  # noqa: PLC0415

    char = (
        kata.Character(lib)
        .apply(source.load, "cage", value=cage_asset)
        .apply(source.load, "vol", value=vol_asset)
        .apply(source.load, "guides", value=guides_asset)
        .apply(
            deform.cage_bind, "cage_binding", geometry=kata.At("guides"), cage=kata.At("cage"), volume=kata.At("vol")
        )
        .apply(
            deform.cage_deform,
            "guides_rot",
            geometry=kata.At("guides"),
            binding=kata.At("cage_binding"),
            cage=kata.Live("cage"),
            carry=True,
        )
        .apply(
            deform.cage_deform,
            "guides_none",
            geometry=kata.At("guides"),
            binding=kata.At("cage_binding"),
            cage=kata.Live("cage"),
            carry=False,
        )
    )

    # Deform upstream cage and verify Live recompute whether or not it carries directions.
    char = char.apply(shape.transform, "cage", matrix=rot_y_90.tolist())

    out_rot = char["guides_rot"]
    out_none = char["guides_none"]
    assert isinstance(out_rot, Geometry)
    assert isinstance(out_none, Geometry)
    _assert_standard_curve_ir(out_rot)
    _assert_standard_curve_ir(out_none)

    lin = rot_y_90[:3, :3]
    offset = rot_y_90[:3, 3]
    expected_pos = curves.point["position"].astype(np.float64) @ lin.T + offset
    expected_nrm = curves.point["curve_normal"].astype(np.float64) @ lin.T

    # Both modes deform positions identically and preserve stable IDs, edges, and curve widths.
    np.testing.assert_allclose(out_rot.point["position"], expected_pos, atol=1e-4)
    np.testing.assert_allclose(out_none.point["position"], expected_pos, atol=1e-4)
    np.testing.assert_array_equal(out_rot.point["id"], curves.point["id"])
    np.testing.assert_array_equal(out_rot.edge["point"], curves.edge["point"])
    np.testing.assert_array_equal(out_rot.point["curve_width"], curves.point["curve_width"])

    # carry=True rotates curve_normal accurately even under pure axial rotation around Y.
    np.testing.assert_allclose(out_rot.point["curve_normal"], expected_nrm, atol=1e-4)
    # carry=False keeps curve_normal bit-for-bit untouched.
    np.testing.assert_array_equal(out_none.point["curve_normal"], curves.point["curve_normal"])


def test_curve_normal_transforms_and_mirrors_cleanly() -> None:
    sheet = surface.subd_cage([[[x * 0.1 + 0.1, (2 - y) * 0.1, 0.0] for x in range(3)] for y in range(3)])
    curves, _ = surface.surface_grid_curves(sheet, strips=2, steps=3)
    # Give curve_normal an asymmetric direction and non-zero curve_twist to verify rotation and reflection.
    n_pts = len(curves.point["id"])
    asym = np.tile(np.array([[0.6, 0.0, 0.8]], dtype=np.float32), (n_pts, 1))
    twist = np.linspace(-0.4, 0.7, n_pts, dtype=np.float32)
    curves = curves.replace(point={"curve_normal": asym, "curve_twist": twist})

    rot_y = [[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    rotated = shape.transform(curves, matrix=rot_y)
    np.testing.assert_allclose(rotated.point["curve_normal"], asym @ np.array(rot_y)[:3, :3].T, atol=1e-5)
    np.testing.assert_allclose(rotated.point["curve_twist"], twist, atol=1e-6)

    reflect_x = [[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    reflected = shape.transform(curves, matrix=reflect_x)
    np.testing.assert_allclose(reflected.point["curve_normal"], asym * np.array([-1.0, 1.0, 1.0]), atol=1e-5)
    np.testing.assert_allclose(reflected.point["curve_twist"], -twist, atol=1e-6)

    mirrored = mesh.mirror(curves, axis="x")[0]
    np.testing.assert_allclose(mirrored.point["curve_normal"], asym * np.array([-1.0, 1.0, 1.0]), atol=1e-5)
    np.testing.assert_allclose(mirrored.point["curve_twist"], -twist, atol=1e-6)
    np.testing.assert_array_equal(mirrored.point["curve_width"], curves.point["curve_width"])

    # shape.place rotates curve_normal on faceless edge-curves (90 deg around Z).
    rot_z_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    placed_pos = (curves.point["position"].astype(np.float64) @ rot_z_90.T).astype(np.float32)
    result = kata.Data(arrays={"id": curves.point["id"], "position": placed_pos})
    placed, report = shape.place(curves, result, update_normals=True)
    assert report["moved"] == n_pts
    # Original curve tangents are along -Y; after 90 deg Z rotation they point along +X,
    # so rotation arc maps (0.6, 0.0, 0.8) -> (0.0, 0.6, 0.8).
    expected_placed_nrm = asym @ rot_z_90.T
    np.testing.assert_allclose(placed.point["curve_normal"], expected_placed_nrm, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(placed.point["curve_normal"], axis=1), 1.0, atol=1e-5)

    # Faceless directed edge-curve with descending point IDs + an extra undirected edge["seam"]
    # attribute must still rotate curve_normal cleanly under deform.displace.
    desc_curve = Geometry(
        point={
            "id": np.array([10, 9, 8], dtype=np.uint64),
            "position": np.array([[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.2, 0.0]], dtype=np.float32),
            "curve_width": np.array([0.01, 0.01, 0.01], dtype=np.float32),
            "curve_thickness": np.array([0.002, 0.002, 0.002], dtype=np.float32),
            "curve_twist": np.array([0.0, 0.0, 0.0], dtype=np.float32),
            "curve_normal": np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        },
        corner={"point": np.zeros(0, dtype=np.uint32)},
        face={"size": np.zeros(0, dtype=np.uint32)},
        edge={
            "point": np.array([[0, 1], [1, 2]], dtype=np.uint32),
            "seam": np.array([True, True], dtype=bool),
        },
        whole={"deliver": False},
    )
    target_pos = np.array([[0.0, 0.0, 0.0], [-0.1, 0.0, 0.0], [-0.2, 0.0, 0.0]], dtype=np.float32)
    displaced, _ = deform.displace(desc_curve, delta=target_pos - desc_curve.point["position"])
    np.testing.assert_allclose(
        displaced.point["curve_normal"],
        np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (3, 1)),
        atol=1e-5,
    )


def _with_uv_seams(dome: Geometry, *, multi_island: bool = False) -> Geometry:
    """Attach corner UVs with a hard vertical meridian seam (and optional multi-island split)."""
    pts = dome.point["position"].astype(np.float64)
    corners = dome.corner["point"]
    n_faces = len(dome.face["size"])
    uvs = np.zeros((len(corners), 2), dtype=np.float32)
    for f_idx in range(n_faces):
        tri = corners[3 * f_idx : 3 * f_idx + 3]
        tri_pts = pts[tri]
        angles = np.arctan2(tri_pts[:, 2], tri_pts[:, 0])
        mean_y = float(tri_pts[:, 1].mean())
        # Introduce a hard seam wrap at phi == 0 across adjacent faces.
        for k in range(3):
            u = float((angles[k] + math.pi) / (2.0 * math.pi))
            if tri_pts[k, 2] >= 0.0 and float(tri_pts[:, 2].mean()) < 0.0:
                u += 1.0
            v = float(tri_pts[k, 1])
            if multi_island and mean_y < 0.06:
                u += 2.0
                v -= 0.5
            uvs[3 * f_idx + k] = [u, v]
    return dome.replace(corner={"uv": uvs})


def test_surface_grid_curves_flow_uv_seamed_and_multi_island() -> None:
    dome = _dome_geometry(rings=12, sectors=24, radius=0.15)
    for multi_island in (False, True):
        seamed = _with_uv_seams(dome, multi_island=multi_island)
        # Confirm packing.from_geometry indeed splits vertices across the UV seam.
        assert len(kata.core.packing.from_geometry(seamed)["positions"]) > len(seamed.point["position"])

        # 1. Explicit vector_heat_field matches welded point count without length mismatch.
        field = surface.vector_heat_field(seamed, [([0.05, 0.14, 0.0], [1.0, -0.35, 0.0])])
        curves_f, rep_f = surface.surface_grid_curves(
            seamed,
            field=field,
            spacing_m=0.045,
            steps=8,
        )
        _assert_standard_curve_ir(curves_f)
        assert rep_f["curves"] >= 2

        # 2. Default radial mode operates on the welded manifold surface without UV-island splitting.
        curves_r, rep_r = surface.surface_grid_curves(
            seamed,
            spacing_m=0.045,
            steps=8,
            root_point=[0.0, 0.15, 0.0],
        )
        _assert_standard_curve_ir(curves_r)
        assert rep_r["curves"] >= 2


def test_adversarial_bowtie_and_cage_deform_edge_cases() -> None:
    # 1. Bow-tie / pinched non-manifold vertex rejected by surface_trace_guides.
    bow_tie = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.1, 0.0],
            [0.1, 0.0, 0.1],
            [0.0, 0.1, 0.1],
            [-0.1, -0.1, 0.0],
            [-0.1, 0.0, -0.1],
            [0.0, -0.1, -0.1],
        ],
        [
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 1],
            [0, 4, 5],
            [0, 5, 6],
            [0, 6, 4],
        ],
    )
    with pytest.raises(ValueError, match=r"manifold|non-manifold|vertex"):
        surface.surface_trace_guides(
            bow_tie,
            roots=[[0.05, 0.05, 0.05]],
            field_constraints=[([0.05, 0.05, 0.05], [1.0, 0.0, 0.0])],
            length_m=0.05,
            step_m=0.01,
        )

    # 2. cage_deform with inverted/degenerate tets and fractional weights on curve_normal.
    sheet = surface.subd_cage([[[x * 0.1, (2 - y) * 0.1, 0.0] for x in range(3)] for y in range(3)])
    curves, _ = surface.surface_grid_curves(sheet, strips=2, steps=3)
    cage, vol = _enclosing_tet_cage(curves)
    binding, _ = deform.cage_bind(curves, cage, volume=vol)

    # Fractional weight 0.5 under 90 deg axial rotation around Y -> 45 deg curve_normal rotation.
    rot_y_90 = np.array(
        [[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rot_cage = shape.transform(cage, matrix=rot_y_90.tolist())
    half_w = np.full(len(curves.point["id"]), 0.5, dtype=np.float64)
    half_out, _ = deform.cage_deform(curves, binding, rot_cage, carry=True, weights=half_w)
    _assert_standard_curve_ir(half_out)
    ang = math.radians(45.0)
    rot_y_45 = np.array(
        [[math.cos(ang), 0.0, math.sin(ang)], [0.0, 1.0, 0.0], [-math.sin(ang), 0.0, math.cos(ang)]],
        dtype=np.float64,
    )
    expected_half_nrm = curves.point["curve_normal"].astype(np.float64) @ rot_y_45.T
    np.testing.assert_allclose(half_out.point["curve_normal"], expected_half_nrm, atol=1e-4)

    # Inverted cage (negative determinant reflection) and collapsed cage (zero-volume tets):
    # curve_normal stays finite and unit-length with zero NaNs.
    inv_cage = cage.replace(point={"position": cage.point["position"] * np.array([-1.0, 1.0, 1.0], dtype=np.float32)})
    inv_out, _ = deform.cage_deform(curves, binding, inv_cage, carry=True)
    _assert_standard_curve_ir(inv_out)

    deg_cage = cage.replace(point={"position": np.zeros_like(cage.point["position"])})
    deg_out, _ = deform.cage_deform(curves, binding, deg_cage, carry=True)
    _assert_standard_curve_ir(deg_out)


def test_adversarial_isolines_and_grid_rejections() -> None:
    # 1. marching_isolines: exact vertex hits (SoS), closed loop vs open chain ordering.
    # Flat 4x4 grid where x = 0.2 hits interior vertices exactly.
    grid_pts = [[x * 0.1, y * 0.1, 0.0] for y in range(5) for x in range(5)]
    grid_tris = []
    for y in range(4):
        for x in range(4):
            a, b, c, d = y * 5 + x, y * 5 + x + 1, (y + 1) * 5 + x + 1, (y + 1) * 5 + x
            grid_tris.extend([[a, b, c], [a, c, d]])
    flat_grid = Geometry.polygons(grid_pts, grid_tris)
    packed_flat = kata.core.packing.surface(flat_grid)
    x_vals = flat_grid.point["position"][:, 0].astype(np.float64).tolist()
    open_lines = native.marching_isolines(packed_flat, x_vals, [0.2])
    assert len(open_lines) == 1
    open_pts = np.asarray(open_lines[0], dtype=np.float64)
    assert len(open_pts) >= 5
    assert not np.allclose(open_pts[0], open_pts[-1])
    np.testing.assert_allclose(open_pts[:, 0], 0.2, atol=1e-4)
    # Monotone ordering along Y (either strictly increasing or decreasing).
    dy = np.diff(open_pts[:, 1])
    assert np.all(dy > -1e-6) or np.all(dy < 1e-6)

    # Closed loop on dome (y == 0.08).
    dome = _dome_geometry(rings=12, sectors=24, radius=0.15)
    packed_dome = kata.core.packing.surface(dome)
    y_vals = dome.point["position"][:, 1].astype(np.float64).tolist()
    loop_lines = native.marching_isolines(packed_dome, y_vals, [0.08])
    assert len(loop_lines) == 1
    loop_pts = np.asarray(loop_lines[0], dtype=np.float64)
    assert len(loop_pts) >= 24
    np.testing.assert_allclose(loop_pts[0], loop_pts[-1], atol=1e-6)
    np.testing.assert_allclose(loop_pts[:, 1], 0.08, atol=1e-4)

    # 4. surface_grid_curves with strips rejects non-quad, closed-manifold, irregular-boundary,
    # and irregular-valence lateral-seam-mismatched quad meshes.
    with pytest.raises(ValueError, match="quad"):
        surface.surface_grid_curves(dome, strips=4, steps=4)

    # Closed quad cube (6 quads, 0 boundary edges).
    cube_pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
    cube_quads = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 4, 7, 3],
        [1, 2, 6, 5],
    ]
    cube = Geometry.polygons(cube_pts, cube_quads, 4)
    with pytest.raises(ValueError, match="boundary"):
        surface.surface_grid_curves(cube, strips=4, steps=4)

    # L-shaped quad sheet (3 quads in an L: 6 boundary corners instead of 4).
    l_pts = [
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.1, 0.1, 0.0],
        [0.2, 0.1, 0.0],
        [0.0, 0.2, 0.0],
        [0.1, 0.2, 0.0],
    ]
    l_quads = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6]]
    l_sheet = Geometry.polygons(l_pts, l_quads, 4)
    with pytest.raises(ValueError, match=r"stripes|rectangular|grid|row"):
        surface.surface_grid_curves(l_sheet, strips=2, steps=3)

    # Irregular-valence quad sheet: two adjacent 2-row strips sharing top edge but splitting
    # into separate lateral seam vertices at row 1/2 (matching row counts, broken lateral seam).
    split_pts = [
        [0.0, 0.2, 0.0],
        [0.1, 0.2, 0.0],
        [0.2, 0.2, 0.0],
        [0.0, 0.1, 0.0],
        [0.1, 0.1, 0.0],
        [0.105, 0.1, 0.01],  # split seam vertex on right strip
        [0.2, 0.1, 0.0],
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.105, 0.0, 0.01],  # split seam vertex on right strip
        [0.2, 0.0, 0.0],
    ]
    split_quads = [
        [0, 1, 4, 3],
        [3, 4, 8, 7],
        [1, 2, 6, 5],
        [5, 6, 10, 9],
    ]
    split_sheet = Geometry.polygons(split_pts, split_quads, 4)
    with pytest.raises(ValueError, match=r"stripes|lateral seam|boundary|grid"):
        surface.surface_grid_curves(split_sheet, strips=2, steps=3)


def test_vector_heat_field_parting_to_surface_trace_guides_never_crosses_barrier(tmp_path: Path) -> None:
    # Planar grid spanning x in [-0.15, +0.15], y in [0.0, 0.20] with parting column at x = 0.0 (col 3).
    nx, ny = 6, 4
    pts = [[-0.15 + 0.05 * i, 0.05 * j, 0.0] for j in range(ny + 1) for i in range(nx + 1)]
    tris: list[list[int]] = []
    face_side: list[int] = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b = a + 1
            c = (j + 1) * (nx + 1) + i + 1
            d = c - 1
            tris.extend(([a, b, c], [a, c, d]))
            side = 0 if i < 3 else 1
            face_side.extend([side, side])
    sheet = Geometry.polygons(pts, tris)
    face_sheet = sheet.replace(face={"curve_group": np.asarray(face_side, dtype=np.int32)})

    parting_edges = [(j * (nx + 1) + 3, (j + 1) * (nx + 1) + 3) for j in range(ny)]
    constraints = [
        ([-0.08, 0.10, 0.0], [-1.0, 0.0, 0.0]),
        ([0.08, 0.10, 0.0], [1.0, 0.0, 0.0]),
    ]
    roots = [[-0.01, 0.10, 0.0], [0.01, 0.10, 0.0]]

    # 1. Pure-data level="corner" returns a plain np.ndarray of shape (N_tris, 3, 3) with zero hidden state.
    slit_corner = surface.vector_heat_field(sheet, constraints, parting_edges=parting_edges, level="corner")
    assert type(slit_corner) is np.ndarray
    assert slit_corner.dtype == np.float32
    assert slit_corner.shape == (len(tris), 3, 3)
    traced_slit, _ = surface.surface_trace_guides(sheet, roots=roots, field=slit_corner, length_m=0.10, step_m=0.01)

    # 2. Face-level region_attr with level="corner".
    face_corner = surface.vector_heat_field(face_sheet, constraints, region_attr="curve_group", level="corner")
    assert type(face_corner) is np.ndarray
    assert face_corner.shape == (len(tris), 3, 3)
    traced_face, _ = surface.surface_trace_guides(
        face_sheet, roots=roots, field=face_corner, length_m=0.10, step_m=0.01
    )

    # 3. Direct single-step surface_trace_guides(field_constraints=..., parting_edges=...).
    traced_direct_slit, _ = surface.surface_trace_guides(
        sheet, roots=roots, field_constraints=constraints, parting_edges=parting_edges, length_m=0.10, step_m=0.01
    )

    # 4. Direct single-step surface_trace_guides(field_constraints=..., region_attr=...).
    traced_direct_face, _ = surface.surface_trace_guides(
        face_sheet, roots=roots, field_constraints=constraints, region_attr="curve_group", length_m=0.10, step_m=0.01
    )

    # 5. Store.intern -> resolve roundtrip and Character.apply preserve corner field losslessly.
    store = kata.core.store.Store()
    restored_corner = store.resolve(store.intern(slit_corner))
    assert type(restored_corner) is np.ndarray
    np.testing.assert_array_equal(restored_corner, slit_corner)
    traced_store, _ = surface.surface_trace_guides(
        sheet, roots=roots, field=restored_corner, length_m=0.10, step_m=0.01
    )

    lib = kata.Library(tmp_path / "lib")
    scalp_asset = lib.add("scalp", sheet, kind="geometry", source="test", author="test", license="MIT")
    char = (
        kata.Character(lib)
        .apply(kata.algorithms.source.load, "scalp", value=scalp_asset)
        .apply(
            surface.surface_trace_guides,
            "guides",
            surface=kata.At("scalp"),
            roots=roots,
            field=slit_corner,
            length_m=0.10,
            step_m=0.01,
        )
    )
    traced_char = char["guides"]
    assert isinstance(traced_char, Geometry)

    # Default level="vertex" still returns plain (N_verts, 3) np.ndarray.
    slit_vertex = surface.vector_heat_field(sheet, constraints, parting_edges=parting_edges)
    assert type(slit_vertex) is np.ndarray
    assert slit_vertex.shape == (len(pts), 3)

    for label, curves in (
        ("slit_corner", traced_slit),
        ("face_corner", traced_face),
        ("direct_slit", traced_direct_slit),
        ("direct_face", traced_direct_face),
        ("store_roundtrip", traced_store),
        ("character_apply", traced_char),
    ):
        _assert_standard_curve_ir(curves)
        pos = curves.point["position"].astype(np.float64)
        half = len(pos) // 2
        left_xs = pos[:half, 0]
        right_xs = pos[half:, 0]
        assert float(left_xs.max()) < 0.0, f"{label}: left curve crossed x=0: max_x={left_xs.max():.4f}"
        assert float(left_xs[-1]) < -0.09, f"{label}: left curve failed to flow -X: tip_x={left_xs[-1]:.4f}"
        assert float(right_xs.min()) > 0.0, f"{label}: right curve crossed x=0: min_x={right_xs.min():.4f}"
        assert float(right_xs[-1]) > 0.09, f"{label}: right curve failed to flow +X: tip_x={right_xs[-1]:.4f}"


def test_scatter_points_point_density_attr_is_linear_unbiased() -> None:
    # Two equal-area right triangles: tri 0 has density (1,1,1) [mean=1], tri 1 has density (0,0,1) [mean=1/3].
    # True unbiased count ratio tri1 / tri0 is 1/3 ≈ 0.333 (squaring bug produced 1/9 ≈ 0.111).
    pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
    ]
    tris = [[0, 1, 2], [3, 4, 5]]
    mesh_geom = Geometry.polygons(pts, tris).replace(
        point={"density": np.array([1.0, 1.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32)}
    )

    dart_pts, _ = surface.scatter_points(mesh_geom, count=4000, min_spacing_m=1e-4, density_attr="density", seed=7)
    fids = dart_pts.point["face_id"]
    ratio_dart = float((fids == 1).sum()) / float((fids == 0).sum())
    assert 0.28 <= ratio_dart <= 0.39, f"dart density ratio biased: {ratio_dart:.4f} (expected ~0.333)"

    elim_pts, _ = surface.scatter_points(mesh_geom, count=2000, density_attr="density", seed=7)
    elim_fids = elim_pts.point["face_id"]
    ratio_elim = float((elim_fids == 1).sum()) / float((elim_fids == 0).sum())
    assert 0.26 <= ratio_elim <= 0.41, f"sample-elimination density ratio biased: {ratio_elim:.4f} (expected ~0.333)"


def test_deterministic_stripes_flat_patch_vector_heat_multicomponent_distance_and_euclidean_seed() -> None:
    # 1. Flat 4x4 square patch in XY plane with a single +X seed must yield constant +X everywhere (0 deg).
    nx, ny = 5, 5
    sq_pts = [[x / (nx - 1), y / (ny - 1), 0.0] for y in range(ny) for x in range(nx)]
    sq_tris: list[list[int]] = []
    for y in range(ny - 1):
        for x in range(nx - 1):
            v00 = y * nx + x
            v10 = v00 + 1
            v01 = v00 + nx
            v11 = v01 + 1
            sq_tris.extend([[v00, v10, v11], [v00, v11, v01]])
    square = Geometry.polygons(sq_pts, sq_tris)
    vf = surface.vector_heat_field(square, [([0.5, 0.5, 0.0], [1.0, 0.0, 0.0])])
    np.testing.assert_allclose(vf[:, 0], 1.0, atol=1e-5)
    np.testing.assert_allclose(vf[:, 1], 0.0, atol=1e-5)
    np.testing.assert_allclose(vf[:, 2], 0.0, atol=1e-5)

    # 2. surface_grid_curves must be bit-exact deterministic across repeated calls.
    dome = _dome_geometry(rings=10, sectors=20, radius=0.15)
    s1, r1 = surface.surface_grid_curves(
        dome,
        spacing_m=0.05,
        field_constraints=[([0.05, 0.14, 0.0], [1.0, -0.3, 0.0])],
    )
    s2, r2 = surface.surface_grid_curves(
        dome,
        spacing_m=0.05,
        field_constraints=[([0.05, 0.14, 0.0], [1.0, -0.3, 0.0])],
    )
    assert r1["curves"] == r2["curves"]
    np.testing.assert_array_equal(s1.point["position"], s2.point["position"])
    np.testing.assert_array_equal(s1.edge["point"], s2.edge["point"])

    # 3. Multi-component heat_distance anchors each component independently and matches single-component solves.
    d_single = surface.heat_distance(square, [[0.0, 0.0, 0.0]])
    sq2_pts = [[p[0] + 5.0, p[1], 0.0] for p in sq_pts]
    n_sq = len(sq_pts)
    two_comps = Geometry.polygons(
        sq_pts + sq2_pts,
        sq_tris + [[a + n_sq, b + n_sq, c + n_sq] for a, b, c in sq_tris],
    )
    d_multi = surface.heat_distance(two_comps, [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    assert d_multi[0] == pytest.approx(0.0, abs=1e-6)
    assert d_multi[n_sq] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(d_multi[:n_sq], d_single, atol=1e-12)
    np.testing.assert_allclose(d_multi[n_sq:], d_single, atol=1e-12)

    # 4. Obtuse triangle seed snapping picks true Euclidean nearest vertex, not max-barycentric vertex.
    # A=(0,0,0), B=(10,0,0), C=(9,0.1,0): query P=(9.0, 0.04, 0) has dist(P,C)=0.06 << dist(P,B)=1.001,
    # while barycentric weights are (0.06, 0.54, 0.40) (max at B!).
    obtuse = Geometry.polygons([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [9.0, 0.1, 0.0]], [[0, 1, 2]])
    d_obt = surface.heat_distance(obtuse, [[9.0, 0.04, 0.0]])
    d_at_c = surface.heat_distance(obtuse, [[9.0, 0.1, 0.0]])
    d_at_b = surface.heat_distance(obtuse, [[10.0, 0.0, 0.0]])
    np.testing.assert_allclose(d_obt, d_at_c, atol=1e-12)
    assert abs(float(d_obt[0]) - float(d_at_b[0])) > 0.5, f"snapped to B instead of C: {d_obt} vs {d_at_b}"
