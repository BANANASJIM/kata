from typing import Any

import numpy as np
import pytest

import kata
from tests.test_surface_construction import GRID, line, point, section

ROWS = [i / 12 for i in range(13)]
FAIR = {"strength": 16, "max_error_m": 0.001}


def height(i: int) -> float:
    return 0.0002 * (1 if i % 2 == 0 else -1) + 0.00004 * (i - 6) ** 2


def wavy_loft() -> dict[str, Any]:
    return GRID | {
        "rows": ROWS,
        "sections": {str(i): t for i, t in enumerate(ROWS)},
        "curves": {str(i): section(t * 0.024, height(i)) for i, t in enumerate(ROWS)},
    }


def variation(limit: dict[str, Any]) -> float:
    return float(limit["section_curvature"]["v"]["variation_per_mm2"]["p95"])


def test_loft_reduces_ripples_at_fixed_density_and_preserves_border() -> None:
    patch = wavy_loft()
    raw = kata.surface_loft(kata.Character(), "sheet", patch)
    fair = kata.surface_loft(kata.Character(), "sheet", patch | {"fairness": FAIR | {"keep": ["bottom"]}})
    audit = fair.receipt["patch"]
    assert audit["fairness"]["before"] == raw.receipt["patch"]["limit"]
    assert variation(audit["limit"]) < variation(audit["fairness"]["before"])
    assert audit["fairness"]["locked_controls"] > 0
    for u in np.linspace(0, 1, 9):
        assert point(raw, [u, 0], 2) == point(fair, [u, 0], 2)
    np.testing.assert_array_equal(raw.part("sheet").point_ids, fair.part("sheet").point_ids)
    assert kata.surface_inspect(fair, "sheet")["limit"] == audit["limit"]
    part = fair.part("sheet")
    xyz = part.positions.copy()
    xyz[32, 2] += 0.004
    edited = fair.with_part("sheet", part.replace(positions=xyz))
    assert not kata.surface_inspect(edited, "sheet")["limit"]["within_budget"]


def test_strict_limit_budget_includes_half_steps() -> None:
    patch = wavy_loft()
    fair = kata.surface_loft(kata.Character(), "sheet", patch | {"fairness": {"strength": 128, "max_error_m": 0.00045}})
    report = fair.receipt["patch"]
    assert report["limit"]["within_budget"]
    assert report["limit"]["all_mm"]["max"] <= 0.45
    assert 0 < report["fairness"]["step_fraction"] < 1
    with pytest.raises(kata.KataError, match="max_error_m"):
        kata.surface_loft(kata.Character(), "sheet", patch | {"fairness": FAIR | {"max_error_m": 1e-9}})


def rail(x: float) -> dict[str, Any]:
    controls = {str(i): [x, 0.024 * t, height(i)] for i, t in enumerate(ROWS)}
    return {"order": list(controls), "controls": controls, "linear": True}


def test_coons_and_sweep_smooth_along_rail_without_bending_the_profile() -> None:
    curves = {"bottom": section(0, height(0)), "top": section(0.024, height(12)), "left": rail(0), "right": rail(0.02)}
    patch = GRID | {"rows": ROWS, "fairness": FAIR, "curves": curves} | {k: k for k in curves}
    filled = kata.surface_coons(kata.Character(), "sheet", patch)
    sweep = GRID | {
        "rows": ROWS,
        "curves": {"cross": line([-0.002, 0, 0], [0.002, 0, 0]), "path": rail(0)},
        "rail": "path",
        "profile": "cross",
        "across": [1, 0, 0],
        "law": [[0, 1, 1, 0], [1, 1.25, 1, 15]],
    }
    base = kata.surface_sweep(kata.Character(), "sheet", sweep)
    swept = kata.surface_sweep(kata.Character(), "sheet", sweep | {"fairness": FAIR})
    delta = (swept.part("sheet").positions - base.part("sheet").positions).reshape(len(ROWS), -1, 3)
    np.testing.assert_allclose(np.diff(delta, axis=1), 0, atol=1e-8)
    for out in [swept, filled]:
        audit = out.receipt["patch"]
        assert audit["limit"]["within_budget"]
        assert variation(audit["limit"]) < variation(audit["fairness"]["before"])
        assert audit["cage_crossings"]["count"] == 0


def test_periodic_profile_keeps_seam_open_to_fairing_and_coarse_preview() -> None:
    ring = [[0.002, 0, 0], [0, 0.002, 0], [-0.002, 0, 0], [0, -0.002, 0]]
    profile = kata.curve_fit(ring, list("abcd"), closed=True)["curve"]
    patch = GRID | {
        "columns": [i / 12 for i in range(12)],
        "rows": ROWS,
        "curves": {"ring": profile, "path": line([0, 0, 0], [0, 0.03, 0])},
        "rail": "path",
        "profile": "ring",
        "across": [1, 0, 0],
        "fairness": FAIR,
    }
    out = kata.surface_sweep(kata.Character(), "sheet", patch)
    step = "surface_sweep#0"
    plain = kata.revise(out, "sheet", step, dry_run={"stride": 8})
    coarse = plain.receipt["impact"]["coarse"]["sheet:" + step]
    assert coarse["columns"] == [0, 1 / 3, 2 / 3]
    assert coarse["rows"] == [0, 8 / 12, 1]
    with pytest.raises(kata.KataError, match="periodic seam"):
        kata.revise(out, "sheet", step, {"patch": {"fairness": {"keep": ["left"]}}})
