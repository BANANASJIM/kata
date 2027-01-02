import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import curve, surface
from kata.geometry import strip_layers
from kata.kernels import sheet, strip_contacts


def _layers(*heights: float, split: float = 0) -> Geometry:
    base = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]], 4)
    rows = {
        f"layer{i}": {
            "start": [[0, 0, z], [0.1, 0, z]],
            "end": [[0, 0.2, z], [0.1, 0.2, z]],
            "through": [[[0, 0.1, z], [0.1, 0.1, z]]],
            "count": 2,
            "width_overlap": 1.5,
            "crest_m": [0.001],
            "split_u": split,
        }
        for i, z in enumerate(heights)
    }
    return surface.surface_trace_guides(base, rows=rows, step_m=0.005)[0]


def test_contact_stays_whole_across_the_range_limit() -> None:
    flat = _layers(0.02)
    move = [[0, 0, 0, 0], [0.5, 0, 0, -0.010], [1, 0, 0, 0]]
    sunk, _ = curve.curve_edit(flat, edits={"layer0/0": {"move_m": move}})
    plan = curve.curve_strip_contacts(sunk, over=[("layer0/0/B", "layer0/1")], clearance_m=0.0005)
    assert plan["contacts"][0]["gap_m"] < -0.010
    moves = plan["edits"]["layer0/0/B"]["move_m"]
    assert moves[len(moves) // 2][3] > 0.009
    distant = curve.curve_strip_contacts(_layers(0.02, 0.12), over=[("layer1/0/B", "layer0/1")])
    assert not distant["edits"]
    assert "layer1/0/B" in distant["warnings"][0]
    assert "layer0/1" in distant["warnings"][0]


def test_survey_finds_visible_support_across_rows_and_protects_its_neighbour() -> None:
    stack = _layers(0.02, 0.026, 0.029)
    survey = curve.curve_strip_contacts(stack, clearance_m=0.0005)
    assert not survey["edits"]
    first = survey["contacts"][0]
    assert first["rim"].startswith("layer2/")
    assert first["under"].startswith("layer1/")
    plan = curve.curve_strip_contacts(stack, over=[first["rim"]], clearance_m=0.0005, free_from=0.6)
    moves = np.asarray(plan["edits"][first["rim"]]["move_m"])
    assert not moves[moves[:, 0] >= 0.6, 1:].any()
    assert moves[:, 3].min() < -0.001
    unsafe = curve.curve_strip_contacts(stack, over=[("layer1/0/B", "layer0/1")], clearance_m=0.0005)
    assert not unsafe["edits"]
    assert any("layer2" in w for w in unsafe["warnings"])


def test_square_hem_reflects_contact_and_smooths_a_step() -> None:
    u = np.linspace(0, 1, 41)
    a = np.column_stack((u * 0, u, u * 0))
    points = np.stack([a, a + np.array([0.02, 0, 0]), a + np.array([0.01, 0, 0.001])])
    gap = np.where(u < 0.5, 0.005, 0.001)
    gap[0] = np.inf
    z = strip_contacts.seat_rim(points, gap, u, 0.001, 1)[:, 2]
    assert z[0] < -0.003
    assert np.abs(np.diff(z)).max() < 0.001
    assert z[-1] == pytest.approx(0)


def test_shared_rim_eases_out_of_its_fork() -> None:
    g = _layers(0.02, 0.026, split=0.3)
    strips = sheet.strip_rows(g.edge)
    rows = strips["layer1/0"]
    shared = sheet.shared_points(strips, len(g.point["id"]))[rows]
    points = g.point["position"][rows].astype(float)
    gap = np.full(rows.shape[1], 0.004)
    shifts, plan = strip_layers._moves(points, {("layer1/0/B", "layer0/0"): gap}, shared, 0.0005, 1)  # noqa: SLF001
    marks = np.asarray(plan["B"]["move_m"])
    assert not marks[shared[1], 1:].any()
    first = int(shared[1].sum())
    assert 0 < np.linalg.norm(shifts[1, first]) < np.linalg.norm(marks[first, 1:])
    fixed, _ = curve.curve_edit(g, edits={"layer1/0/B": plan["B"]})
    np.testing.assert_allclose(fixed.point["position"][rows[1]], points[1] + shifts[1], atol=1e-7)
