import json

import pytest

import kata
from tests.conftest import sample
from tests.test_hair import FAN, PATH, SCALP, pair
from tests.test_modeling import SHELL
from tests.test_replay_local import LOFT, sheet
from tests.test_review_chain import PLAN
from tests.test_tissue import slab


def replay(base: kata.Character, edit: kata.Edit) -> None:
    receipt = json.loads(json.dumps(edit.receipt.to_dict()))
    repeat = receipt["repeat"]
    assert repeat["op"] == receipt["op"]
    other = getattr(kata, repeat["op"])(base, **repeat["args"])
    assert other.receipt["mode"] == receipt["mode"]
    diff = kata.diff(edit, other)
    assert not diff.created
    assert not diff.changed
    assert not diff.removed


def test_one_preview_for_new_and_existing_parts() -> None:
    empty = kata.Character()
    hair = kata.hair_layout(empty, PATH, pair())
    tip = {"edits": [{"id": "sweep", "set": {"tip": [-0.02, -0.01, 0.09]}}]}
    combed = kata.hair_edit(hair, PATH, tip)
    body = sample()
    garment = kata.garment_shell(body, "dress", SHELL)
    patch = sheet()
    shell = kata.surface_shell(patch, "sheet", 0.001)
    for base, edit in [(empty, hair), (hair, combed), (body, garment), (patch, shell)]:
        replay(base, edit)
        r = edit.receipt
        assert r["mode"] == "candidate"
        assert r["next"] == {"op": "review", "inputs": ["candidate", "original"], "args": {"plan": r["preview"]}}
        assert r["preview"]["parts"] == list(r["scope"]["parts"])
        action = r["next"]
        args = action["args"]
        args["plan"].update(PLAN)
        values = {"candidate": edit, "original": base}
        _, study = getattr(kata, action["op"])(*(values[k] for k in action["inputs"]), **args)
        gap = kata.compare(edit.value, base, plan=study["plan"])
        assert gap["plan"] == study["plan"]
        assert gap["inputs"] == study["inputs"]
        if edit in (hair, garment):
            assert gap["surface"]["all"]["candidate"]["to_reference"]["status"] == "unknown"
            assert gap["views"][0]["candidate"]["all"]["extra_pixels"] > 0
    assert combed.receipt["effects"][0]["actual"] == ["sweep"]
    assert combed.receipt["scope"]["parts"][PATH]["motion"]["max_mm"] == pytest.approx(43.589)
    assert garment.receipt["checks"][0]["status"] == "unknown"
    assert garment.receipt["checks"][1]["actual"] == garment.receipt["clearance"]["unknown"]
    assert shell.receipt["effects"][0]["actual"] == pytest.approx(1)
    assert shell.receipt["checks"][0]["status"] == "pass"


def test_guard_exposes_requested_and_applied_strength() -> None:
    skin = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    base = kata.Character().with_part("skin", skin)
    edit = kata.deform(base, displacements={"skin": [[0, 0, 0], [-2, 0, 0], [0, 0, 0]]})
    replay(base, edit)
    assert edit.receipt["effects"] == [{"name": "strength", "requested": 1, "actual": 0.25, "unit": "ratio"}]
    assert edit.receipt["checks"][0]["status"] == "fail"
    assert edit.receipt["scope"]["parts"]["skin"]["motion"]["max_mm"] == 500
    step = edit.receipt["scope"]["parts"]["skin"]["step"]
    assert step["replayable"]
    retried = kata.revise(edit, "skin", step["step"])
    assert retried.receipt["effects"][0] == edit.receipt["effects"][0] | {"step": "skin:" + step["step"]}
    assert retried.receipt["checks"][0]["status"] == "fail"
    assert any("folds" in w for w in retried.receipt.warnings)


def test_frozen_lock_in_the_request_but_outside_the_rebuild() -> None:
    draft = kata.hair_layout(kata.Character(), PATH, {"scalp": SCALP, "fan": FAN})
    pinned = kata.hair_edit(draft, PATH, {"edits": [{"id": "fan.0", "freeze": True}]})
    edit = kata.hair_edit(pinned, PATH, {"relayout": {"fan": {**FAN, "sweep": 10, "hem": [-0.7] * 8}}})
    row = edit.receipt["effects"][0]
    assert row["requested"] == ["fan.0", *row["actual"]]
    assert row["actual"] == edit.receipt["rebuilt"]


def test_revision_modes_and_stable_motion_across_resampling() -> None:
    base = sheet()
    axis = [0, 0.5, 1, 1.5, 2]
    changes = {"patch": {"rows": axis, "columns": axis}}
    modes: dict[str, bool | str | dict[str, int]] = {
        "plan": True,
        "coarse": {"stride": 2},
        "exact": "exact",
        "candidate": False,
    }
    for mode, dry in modes.items():
        edit = kata.revise(base, "sheet", LOFT, changes, dry_run=dry)
        replay(base, edit)
        r = edit.receipt
        assert r["mode"] == mode
        assert r["scope"]["rebuilt"] == [f"sheet:{LOFT}"]
        assert r["effects"][0]["requested"] == changes
        assert (r["preview"] is None) == bool(dry)
        if dry:
            assert not kata.diff(base, edit).changed
        if mode in {"plan", "coarse"}:
            assert r["effects"][0]["actual"] is None
            assert "nothing changed" not in r.summary()
            assert r["scope"]["parts"] == {}
        else:
            assert r["effects"][0]["actual"] == changes
            motion = r["scope"]["parts"]["sheet"]["motion"]
            assert motion == {
                "added": 16,
                "removed": 0,
                "matched": 9,
                "moved": 0,
                "max_mm": 0,
                "point_id": None,
                "basis": "point_id",
            }


def test_revised_solver_keeps_step_diagnostics_and_counts_seams_once() -> None:
    base, system, load = slab(seam=True)
    system["solver"]["iterations"] = 1
    solved = kata.tissue_solve(base, "body.skin", system, load)
    replay(base, solved)
    r = solved.receipt
    assert r["scope"]["parts"]["body.skin"]["motion"]["matched"] == 4
    residual = r["checks"][0]
    assert residual["status"] == "fail"
    assert residual["actual"] == r["equilibrium"]["progress"]["residual_n"]
    assert residual["requested"] == system["solver"]["tolerance_n"]
    step = r["scope"]["parts"]["body.skin"]["step"]["step"]
    repeated = kata.revise(solved, "body.skin", step)
    assert repeated.receipt["checks"][0] == residual | {"step": f"body.skin:{step}"}
    assert repeated.receipt.warnings


def test_kept_step_cannot_claim_the_requested_shape() -> None:
    frozen = kata.revise(sheet(), "sheet", LOFT, freeze=True)
    change = {"patch": {"columns": [0, 0.5, 1, 1.5, 2]}}
    for dry in (True, "exact", False):
        edit = kata.revise(frozen, "sheet", LOFT, change, dry_run=dry)
        r = edit.receipt
        assert r["effects"][0]["actual"] is None
        assert r["scope"]["kept"] == [f"sheet:{LOFT}"]
        assert "freeze=False" in r["scope"]["blocked"][f"sheet:{LOFT}"]
        assert r["next"]["op"] == "recipe"
        assert r["next"]["inputs"] == (["original"] if dry else ["candidate"])
        assert r.warnings
        assert len(edit.part("sheet").positions) == 9
