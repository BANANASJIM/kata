from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_structure_curve import PATH, ridge
from tests.legacy.test_surface_construction import GRID, line, section

STEP = "surface_loft#0"
KEY = "sheet:" + STEP


def sheet() -> kata.Edit:
    patch = GRID | {"curves": {"a": section(0), "b": section(0.02)}, "sections": {"a": 0, "b": 1}}
    return kata.surface_loft(kata.Character(), "sheet", patch)


@pytest.mark.parametrize("shell", [False, True])
def test_plan_names_lost_edits_on_material_grid_and_lining(*, shell: bool) -> None:
    base = sheet()
    if shell:
        base = kata.surface_shell(base, "sheet", 0.0005)
    part = base.part("sheet")
    xyz = part.positions.copy()
    xyz[[-13, -12], 2] += 0.0001
    hand = base.with_part("sheet", part.replace(positions=xyz))
    changes = {"patch": {"columns": [0, 0.25, 0.75, 1]}}
    plan = kata.revise(hand, "sheet", STEP, changes, dry_run=True)
    assert not kata.diff(plan, hand).changed
    assert plan.receipt["evaluation"] == "plan"
    assert plan.receipt["orphans"] is None
    assert plan.receipt["constraints"] is None
    impact = plan.receipt["impact"]
    exact = kata.revise(hand, "sheet", STEP, changes, dry_run="exact")
    assert impact["would_rebuild"] == exact.receipt["replay"]["rebuilt"]
    edit = impact["would_rebuild"][-1]
    assert impact["edits"] == {edit: 2}
    assert impact["invalidated"] == {edit: [int(part.point_ids[-13])]}
    assert plan.receipt["scope"]["invalidated"] == exact.receipt["scope"]["invalidated"] == impact["invalidated"]
    assert exact.receipt["orphans"] == 1
    assert not impact["unknown_edits"]
    held = kata.revise(hand, "sheet", STEP, changes, freeze={"ids": [int(part.point_ids[12])]}, dry_run=True)
    assert held.receipt["next"]["op"] == "recipe"
    assert "missing frozen point" in held.receipt["impact"]["conflicts"][0]


def test_plan_follows_curve_readers_and_reports_masking_and_bad_inputs() -> None:
    patch = GRID | {
        "curves": {"mid": {"path": PATH, "step": "ridge"}, "edge": line([0.012, 0, 0], [0.012, 0.008, 0])},
        "sections": {"mid": 0, "edge": 1},
    }
    raw = kata.surface_loft(ridge(), "sheet", patch)
    solid = kata.surface_shell(raw, "sheet", 0.0001)
    shell = solid.receipt["step"]
    kept = kata.revise(solid, "sheet", shell, freeze=True)
    params = {"curve": {"controls": {"tip": [0.004, 0.004, 0.001]}}}
    plan = kata.revise(kept, PATH, "ridge", params, dry_run={"stride": 2})
    impact = plan.receipt["impact"]
    exact = kata.revise(kept, PATH, "ridge", params, dry_run="exact")
    assert impact["would_rebuild"] == exact.receipt["replay"]["rebuilt"]
    assert impact["kept"] == ["sheet:" + shell]
    assert impact["masked"] == {"sheet:" + shell: [KEY]}
    assert plan.receipt["scope"]["masked"] == exact.receipt["scope"]["masked"] == impact["masked"]
    coarse = impact["coarse"][KEY]
    assert coarse["rows"] == coarse["columns"] == [0, 0.5, 1]
    assert len(coarse["positions"]) == 9
    assert len(coarse["indices"]) == 8
    assert not kata.diff(kept, plan).changed
    revised = kata.revise(kept, PATH, "ridge", params)
    dense = kata.surface_loft(revised, "preview", patch | {"rows": coarse["rows"], "columns": coarse["columns"]})
    np.testing.assert_allclose(coarse["positions"], dense.part("preview").positions)
    change = {"patch": {"curves": {"mid": {"path": "missing"}}}}
    invalid = kata.revise(raw, "sheet", STEP, change, dry_run=True)
    assert invalid.receipt["impact"]["conflicts"]
    assert invalid.receipt["reads"]["after"] == ["missing"]


def test_coarse_budget_is_advisory_and_plan_never_runs_infeasible_fit() -> None:
    raw = sheet()
    change: dict[str, Any] = {"patch": {"fairness": {"strength": 4, "max_error_m": 1e-9}}}
    assert kata.revise(raw, "sheet", STEP, change, dry_run=True).receipt["impact"]["coarse"] == {}
    rough = kata.revise(raw, "sheet", STEP, change, dry_run={"stride": 2})
    coarse = rough.receipt["impact"]["coarse"][KEY]
    assert coarse["patch"]["fairness"]["strength"] == 4 / 2**6
    assert not coarse["budget_enforced"]
    assert not coarse["patch"]["limit"]["within_budget"]
    with pytest.raises(kata.KataError, match="max_error_m"):
        kata.revise(raw, "sheet", STEP, change, dry_run="exact")
    with pytest.raises(kata.KataError, match="stride"):
        kata.revise(raw, "sheet", STEP, dry_run={"stride": 1})


def test_plan_warns_before_removing_a_bound_station_and_defers_edits_after_binding() -> None:
    raw = sheet()
    rows = [2, 7, 12, 17, 22]
    fit = kata.curve_fit(raw.part("sheet").positions[rows].tolist(), ["base", "tip"])
    bound = kata.curve_bind(raw, "sheet", "ridge", rows, fit["curve"])
    part = bound.part("sheet")
    xyz = part.positions.copy()
    xyz[12, 2] += 0.0001
    hand = bound.with_part("sheet", part.replace(positions=xyz))
    change = {"patch": {"rows": [0, 0.25, 0.75, 1]}}
    impact = kata.revise(hand, "sheet", STEP, change, dry_run=True).receipt["impact"]
    assert impact["conflicts"] == [f"sheet:ridge: missing bound point {part.point_ids[12]}"]
    assert not impact["invalidated"]
    assert impact["unknown_edits"] == {"sheet:edit#2": [int(part.point_ids[12])]}


def test_plan_reports_conflicts_for_guide_crossing_and_freeze_region() -> None:
    raw = sheet()
    change = {"patch": {"guides": {"a": 0}}}
    conflict = kata.revise(raw, "sheet", STEP, change, dry_run=True).receipt["impact"]["conflicts"]
    assert "misses section" in conflict[0]
    plan = kata.revise(raw, "sheet", STEP, freeze={"region": "absent"}, dry_run=True)
    assert "no region absent" in plan.receipt["impact"]["conflicts"][0]
