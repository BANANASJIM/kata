"""Cinch constraints and closure between sampled weave stations."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from kata.algorithms import curve, hair

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata import Geometry


def _line(x: float, z: float = 0.0, count: int = 101) -> list[list[float]]:
    return [[x, float(y), z] for y in np.linspace(1, 0, count)]


def _lengths(g: Geometry) -> NDArray[Any]:
    a, b = g.edge["point"].T
    p = g.point["position"].astype(float)
    return np.asarray(np.linalg.norm(p[b] - p[a], axis=1))


def _gap(points: NDArray[Any]) -> float:
    return min(float(np.linalg.norm(a - b)) for a, b in combinations(points, 2))


@pytest.mark.parametrize("mode", ["u_norm", "plane"])
@pytest.mark.parametrize(
    ("xs", "zs", "width"),
    [
        ([0.04, 0.05, 0.06, 0.07], [0.0] * 4, 0.04),
        ([0.159, 0.076, 0.115, 0.096], [-0.029, 0.023, 0.008, 0.061], 0.025),
    ],
)
def test_gather_packs_both_the_cinch_and_the_plane_crossing(
    mode: str, xs: list[float], zs: list[float], width: float
) -> None:
    guides = hair.hair_guides(guides={str(i): {"points": _line(x, zs[i])} for i, x in enumerate(xs)})
    tied, report = curve.curve_gather(
        guides,
        center=[0, 0.5, 0],
        axis=[0, -1, 0],
        radius_m=0,
        gather_u=0.5,
        cinch_mode=mode,
        width_before=width,
        width_after=width,
        min_clearance_m=0.04,
        preserve_length=True,
    )
    positions = tied.point["position"].reshape(4, 101, 3).astype(float)
    crossings = []
    for strand in positions:
        (i,) = np.flatnonzero((strand[:-1, 1] >= 0.5) & (strand[1:, 1] < 0.5))
        a, b = strand[i : i + 2]
        crossings.append(a + (b - a) * ((0.5 - a[1]) / (b[1] - a[1])))
    np.testing.assert_allclose(_lengths(tied), _lengths(guides), atol=2e-7)
    np.testing.assert_array_equal(positions[:, 0], guides.point["position"][::101])
    assert _gap(positions[:, 50]) >= 0.04 - 1e-6
    assert _gap(np.array(crossings)) >= 0.04 - 1e-6
    assert not report["warnings"]


def test_unreachable_gather_clearance_is_reported() -> None:
    guides = hair.hair_guides(guides={str(i): {"points": [[x, 0.01, 0], [x, 0, 0]]} for i, x in enumerate([0, 0.001])})
    tied, report = curve.curve_gather(
        guides, center=[0, 0, 0], axis=[0, -1, 0], radius_m=0, gather_u=1, min_clearance_m=0.1, preserve_length=True
    )
    np.testing.assert_allclose(_lengths(tied), _lengths(guides), atol=1e-7)
    assert any("min_clearance_m" in warning for warning in report.get("warnings", []))


@pytest.mark.parametrize("selection", ["ids", "region"])
@pytest.mark.parametrize("amplitude", [0.0, 0.008, 0.025])
def test_gather_respects_both_fixed_ends_of_a_partial_span(selection: str, amplitude: float) -> None:
    points = _line(0.09)
    for i in range(25, 75):
        points[i][2] = amplitude * np.sin(np.pi * 4 * (i - 24) / 51)
    guide = hair.hair_guides(guides={"line": {"points": points}})
    guide = guide.replace(edge={"region/mid": np.isin(np.arange(100), np.arange(25, 74))})
    selected = {"ids": guide.point["id"][25:75]} if selection == "ids" else {"region": "mid"}
    tied, report = curve.curve_gather(
        guide, center=[0, 0.5, 0], radius_m=0, gather_u=0.5, preserve_length=True, **selected
    )
    fixed = np.r_[0:25, 75:101]
    np.testing.assert_array_equal(tied.point["position"][fixed], guide.point["position"][fixed])
    np.testing.assert_allclose(_lengths(tied), _lengths(guide), atol=2e-7)
    if amplitude:
        assert not report["warnings"]
        assert tied.point["position"][50, 0] < 0.08
    else:
        np.testing.assert_array_equal(tied.point["position"], guide.point["position"])
        assert any("length" in warning for warning in report["warnings"])


@pytest.mark.parametrize(
    "pattern", ["three_strand", "french", "dutch", "rope_twist", "fishtail", "four_strand_round", "four_strand_flat"]
)
@pytest.mark.parametrize("samples", [None, 4])
def test_sparse_braids_have_an_interior_weave_or_reject_a_too_small_grid(pattern: str, samples: int | None) -> None:
    guide = hair.hair_guides(guides={"line": {"points": _line(0, count=3)}})
    options = {"pattern": pattern, "crossings": 1.0, "width_m": 0.03, "feed_pairs": 0}
    if samples is not None:
        with pytest.raises(ValueError, match="samples"):
            curve.curve_braid(guide, end_u=0.51, samples=samples, **options)
        return
    woven, report = curve.curve_braid(guide, end_u=0.12, **options)
    p = woven.point["position"].reshape(report["output_strands"], -1, 3)
    assert np.ptp(p, axis=0).max() > 0.035
    assert np.ptp(p[:, p[0, :, 1] <= 0.88], axis=0).max() < 1e-6


def test_a_clearance_check_cannot_succeed_by_losing_the_plane_crossing() -> None:
    guides = hair.hair_guides(
        guides={str(i): {"points": [[x, 0.01, 0], [x, 0, 0]]} for i, x in enumerate([-0.0001, 0.0001])}
    )
    tied, report = curve.curve_gather(
        guides,
        center=[0, 0, 0],
        axis=[0, -1, 0],
        radius_m=0,
        cinch_mode="plane",
        min_clearance_m=0.01,
        preserve_length=True,
    )
    np.testing.assert_allclose(_lengths(tied), _lengths(guides), atol=1e-7)
    assert tied.point["position"][:, 1].min() > 0
    assert any("min_clearance_m" in warning and "plane" in warning for warning in report["warnings"])


def test_rounded_plane_endpoint_reports_both_lost_crossing_and_unreachable_clearance() -> None:
    guides = hair.hair_guides(
        guides={str(i): {"points": [[x, 0.61, 0], [x, 0.60, 0]]} for i, x in enumerate([-0.0001, 0.0001])}
    )
    assert float(guides.point["position"][1, 1]) > 0.6
    tied, report = curve.curve_gather(
        guides,
        center=[0, 0.6, 0],
        axis=[0, -1, 0],
        radius_m=0,
        cinch_mode="plane",
        min_clearance_m=0.04,
        preserve_length=True,
    )
    np.testing.assert_allclose(_lengths(tied), _lengths(guides), atol=1e-7)
    assert _gap(tied.point["position"][1::2]) < 0.04
    assert any("Minimum gap" in warning for warning in report["warnings"])
    assert any("no longer reaches the plane" in warning for warning in report["warnings"])


@pytest.mark.parametrize("trailing", [False, True])
def test_coplanar_first_edges_clear_along_their_whole_length(*, trailing: bool) -> None:
    tail = [[0, -0.2, 0]] if trailing else []
    guides = hair.hair_guides(
        guides={str(i): {"points": [[x, 0, 0], [0, 0, 0], *tail]} for i, x in enumerate([-0.06, 0.06])}
    )
    tied, report = curve.curve_gather(
        guides,
        center=[0, 0, 0],
        axis=[0, -1, 0],
        radius_m=0,
        cinch_mode="plane",
        min_clearance_m=0.04,
        preserve_length=True,
    )
    left, right = tied.point["position"].reshape(2, -1, 3)[:, :2]
    np.testing.assert_allclose(_lengths(tied), _lengths(guides), atol=1e-7)
    np.testing.assert_array_equal([left[0], right[0]], guides.point["position"].reshape(2, -1, 3)[:, 0])
    assert right[:, 0].min() - left[:, 0].max() >= 0.04 - 1e-6
    assert not report["warnings"]


def test_crossing_coplanar_spans_report_an_interior_collision_with_clear_vertices() -> None:
    coords = [-0.12, -0.06, 0.06, 0.12]
    guides = hair.hair_guides(
        guides={
            "across": {"points": [[x, 0, 0] for x in coords]},
            "along": {"points": [[0, 0, z] for z in coords]},
        }
    )
    tied, report = curve.curve_gather(
        guides,
        center=[0, 0, 0],
        axis=[0, -1, 0],
        radius_m=0,
        cinch_mode="plane",
        min_clearance_m=0.04,
        preserve_length=True,
        ids=guides.point["id"][[1, 2, 5, 6]],
    )
    np.testing.assert_array_equal(tied.point["position"], guides.point["position"])
    assert _gap(tied.point["position"]) > 0.04
    assert any("Minimum gap 0.000000 m" in warning for warning in report["warnings"])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("y", "step", "strands"),
    [
        (0.5, 2**-24, [(-0.06, 0.08), (-0.12, 0.07)]),
        (0.0, 2**-24, [(-0.06, 0.08), (-0.12, 0.07)]),
        # Both ends are beyond the contact tolerance. Rounding the output still shifts the crossing.
        (0.5, 2**-22, [(0.12, 0.03), (0.15, 0.20)]),
    ],
)
def test_grazing_crossing_gap_uses_the_emitted_edges(
    y: float, step: float, strands: list[tuple[float, float]], *, reverse: bool
) -> None:
    lines = strands[::-1] if reverse else strands
    guides = hair.hair_guides(
        guides={str(i): {"points": [[a, y + step, 0], [b, y - 2 * step, 0]]} for i, (a, b) in enumerate(lines)}
    )
    tied, report = curve.curve_gather(
        guides,
        center=[0, y, 0],
        axis=[0, -1, 0],
        radius_m=0,
        cinch_mode="plane",
        min_clearance_m=0.04,
        preserve_length=True,
    )
    np.testing.assert_allclose(_lengths(tied), _lengths(guides), atol=1e-7)
    np.testing.assert_array_equal(tied.point["position"][::2], guides.point["position"][::2])
    points = tied.point["position"].astype(float)
    start, end = points[::2], points[1::2]
    t = (y - start[:, 1]) / (end[:, 1] - start[:, 1])
    assert np.all((t > 0) & (t < 1))
    gap = _gap(start + t[:, None] * (end - start))
    if gap < 0.04:
        expected = f"Minimum gap {gap:.6f} m at the final plane crossing"
        assert any(expected in warning for warning in report["warnings"]), gap


def test_quantized_gap_must_meet_clearance_even_when_the_difference_is_submicron() -> None:
    guides = hair.hair_guides(guides={str(i): {"points": _line(x, count=3)} for i, x in enumerate([0.08, -0.08])})
    tied, report = curve.curve_gather(
        guides,
        center=[0, 0.5, 0],
        axis=[0, -1, 0],
        radius_m=0,
        cinch_mode="plane",
        min_clearance_m=0.04,
        preserve_length=False,
    )
    assert _gap(tied.point["position"][1::3].astype(float)) >= 0.04
    assert not report["warnings"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("selection", ["ids", "region"])
def test_partial_coplanar_spans_include_the_fixed_endpoint(selection: str, *, reverse: bool) -> None:
    strands = [
        [[0.090, 0, -0.073], [0.002, 0, -0.093]],
        [[0.051, 0, -0.039], [0.010, 0, -0.004]],
    ]
    if reverse:
        strands.reverse()
    if selection == "region":
        for line in strands:
            line.append([line[1][0], -0.04, line[1][2]])
    guides = hair.hair_guides(guides={str(i): {"points": line} for i, line in enumerate(strands)})
    starts, ends = guides.edge["point"].T
    roots = np.setdiff1d(starts, ends)
    guides = guides.replace(edge={"region/tail": ~np.isin(starts, roots)})
    selected = {"ids": guides.point["id"][ends]} if selection == "ids" else {"region": "tail"}
    options = {
        "center": [0, 0, 0],
        "axis": [0, -1, 0],
        "cinch_mode": "plane",
        "radius_m": 0,
        "min_clearance_m": 0.04,
        "preserve_length": True,
        "pin_root": True,
    }
    tied, report = curve.curve_gather(guides, **selected, **options)
    full, reference = curve.curve_gather(guides, **options)
    np.testing.assert_array_equal(tied.point["position"][roots], guides.point["position"][roots])
    np.testing.assert_allclose(_lengths(tied), _lengths(guides), atol=1e-7)
    np.testing.assert_array_equal(tied.point["position"], full.point["position"])
    assert report["warnings"] == reference["warnings"]

    # The closest approach is from the second root to the interior of the first edge.
    edges = tied.point["position"].astype(float).reshape(2, -1, 3)[:, :2]
    (start, end), (root, _) = edges[::-1] if reverse else edges
    along = end - start
    t = np.clip((root - start) @ along / (along @ along), 0, 1)
    gap = np.linalg.norm(start + t * along - root)
    assert gap >= 0.04
    assert not report["warnings"]


@pytest.mark.parametrize("length", [0.0001, 0.0002, 0.00025, 0.0003])
def test_short_nearly_parallel_spans_keep_the_full_clearance(length: float) -> None:
    guides = hair.hair_guides(
        guides={name: {"points": [[-length, 0, z], [0, 0, z]]} for name, z in (("a", 0.020000001), ("b", -0.020000001))}
    )
    tied, report = curve.curve_gather(
        guides,
        center=[0, 0, 0],
        axis=[0, -1, 0],
        radius_m=0,
        cinch_mode="plane",
        min_clearance_m=0.04,
        preserve_length=True,
    )
    positions = tied.point["position"].astype(float)
    np.testing.assert_array_equal(positions[::2], guides.point["position"][::2])
    np.testing.assert_allclose(_lengths(tied), _lengths(guides), atol=1e-10)
    assert _gap(positions[1::2]) >= 0.04
    assert not report["warnings"]


@pytest.mark.parametrize("selection", ["ids", "region"])
@pytest.mark.parametrize("scale", [1e-5, 1e-3, 1.0, 1e5])
def test_isolated_fixed_root_contributes_to_the_final_plane_gap(selection: str, scale: float) -> None:
    heights = [0, -0.3, -0.6] if selection == "region" else [0, -0.3]
    guides = hair.hair_guides(
        guides={
            "a": {"points": [[0.001 * scale, y * scale, 0] for y in heights]},
            "b": {"points": [[0.15 * scale, y * scale, 0] for y in [0.3, 0, -0.3]]},
        }
    )
    roots = [0, len(heights)]
    selected = np.setdiff1d(np.arange(len(guides.point["id"])), roots)
    if selection == "region":
        guides = guides.replace(edge={"region/free": [False, True, False, True]})
        scope = {"region": "free"}
    else:
        scope = {"ids": guides.point["id"][selected]}
    clearance = 0.04 * scale
    options = {
        "center": [0, 0, 0],
        "axis": [0, -1, 0],
        "cinch_mode": "plane",
        "radius_m": 0,
        "min_clearance_m": clearance,
        "preserve_length": True,
        "pin_root": True,
    }
    tied, report = curve.curve_gather(guides, **options, **scope)
    full, reference = curve.curve_gather(guides, **options)
    points = tied.point["position"]
    np.testing.assert_array_equal(points[roots].view(np.uint32), guides.point["position"][roots].view(np.uint32))
    np.testing.assert_array_equal(tied.edge["point"], guides.edge["point"])
    np.testing.assert_allclose(_lengths(tied), _lengths(guides), atol=1e-7 * scale)
    line = points[roots[1] :].astype(float)
    (i,) = np.flatnonzero((line[:-1, 1] >= 0) & (line[1:, 1] < 0))
    start, end = line[i : i + 2]
    crossing = start + (end - start) * (start[1] / (start[1] - end[1]))
    gap = float(np.linalg.norm(points[0] - crossing))
    if gap < clearance:
        assert any(
            "min_clearance_m" in warning and "final plane crossing" in warning for warning in report["warnings"]
        ), gap
    np.testing.assert_array_equal(points, full.point["position"])
    assert report["warnings"] == reference["warnings"]


def test_simultaneous_tie_and_final_plane_deficits_name_both() -> None:
    guides = hair.hair_guides(
        guides={str(i): {"points": [[side * 0.001, 0, 0], [side * 0.05, 0, 0.02]]} for i, side in enumerate([-1, 1])}
    )
    tied, report = curve.curve_gather(
        guides,
        center=[0, 0, 0],
        axis=[0, -1, 0],
        cinch_mode="plane",
        radius_m=0,
        ids=guides.point["id"][[1, 3]],
        min_clearance_m=0.04,
        preserve_length=True,
    )
    np.testing.assert_array_equal(tied.point["position"][::2], guides.point["position"][::2])
    warnings = " ".join(report["warnings"])
    assert "Minimum gap 0.002000 m at the original tie" in warnings
    assert "Minimum gap 0.002000 m at the final plane crossing" in warnings


def test_isolated_fixed_tip_counts_when_only_the_previous_edge_is_selected() -> None:
    guides = hair.hair_guides(
        guides={str(i): {"points": [[x, y, 0] for y in [0.3, 0.15, 0]]} for i, x in enumerate([-0.001, 0.001])}
    )
    tied, report = curve.curve_gather(
        guides,
        center=[0, 0, 0],
        axis=[0, -1, 0],
        cinch_mode="plane",
        radius_m=0,
        ids=guides.point["id"][[1, 4]],
        min_clearance_m=0.04,
        preserve_length=True,
    )
    np.testing.assert_array_equal(tied.point["position"], guides.point["position"])
    assert any("final plane crossing" in warning for warning in report["warnings"])
