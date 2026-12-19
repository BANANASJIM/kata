from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_replay_local import LOFT, reload, sheet

DEFORM = "deform#1"
KEY = f"sheet:{DEFORM}"


def lift(height: float) -> dict[str, Any]:
    term = {"at": {"point": [0, 0, 0]}, "falloff": [0.5, 1], "extent": 1, "move": [0, 0, height]}
    return {"terms": [term], "parts": ["sheet"]}


def test_controls_and_field_replay_with_their_inputs_and_hand_layers(tmp_path: Path) -> None:
    base = sheet()
    custom = kata.data("deform_controls")
    custom["controls"] = {"lift": {"help": "raise", "unit": "m", "range": [-0.1, 0.1], "terms": lift(1)["terms"]}}
    moved = kata.deform(base, lift(0.002), controls={"lift": 0.001}, control_set=custom)
    assert "cannot be revised later" not in moved.receipt.summary()
    p = moved.part("sheet")
    xyz = p.positions.copy()
    xyz[4, 2] += 0.0005
    loaded = reload(moved.value.with_part("sheet", p.replace(positions=xyz)), tmp_path)
    step = kata.recipe(loaded, "sheet")["steps"][1]
    assert step["replayable"]
    assert not step["kept"]
    assert step["params"]["control_set"]["controls"].keys() == {"lift"}
    assert kata.revise(loaded, "sheet", DEFORM, {}).part("sheet").positions[4, 2] == pytest.approx(0.0045)
    tuned = kata.revise(loaded, "sheet", DEFORM, {"controls": {"lift": 0.003}})
    assert tuned.part("sheet").positions[4, 2] == pytest.approx(0.0065)
    dense = kata.revise(tuned, "sheet", LOFT, {"patch": {"rows": [0, 0.5, 1, 1.5, 2]}})
    assert dense.part("sheet").positions[7, 2] == pytest.approx(0.0065)
    assert dense.receipt["replay"]["rebuilt"] == [f"sheet:{LOFT}", KEY, "sheet:edit#2"]
    assert dense.receipt["scope"]["rebuilt"] == dense.receipt["replay"]["rebuilt"]
    assert dense.receipt["checks"][0] == moved.receipt["checks"][0] | {"step": KEY}


def test_displacements_replay_in_order_or_explain_changed_sampling(tmp_path: Path) -> None:
    base = sheet()
    offsets = np.zeros((9, 3), dtype="f")
    offsets[1, 2] = 0.0001
    moved = kata.deform(base, displacements={"sheet": offsets}, transport="vertex")
    loaded = reload(moved.value, tmp_path)
    step = kata.recipe(loaded, "sheet")["steps"][1]
    np.testing.assert_allclose(step["params"]["displacements"]["sheet"], offsets)
    np.testing.assert_array_equal(
        kata.revise(loaded, "sheet", DEFORM).part("sheet").positions, moved.part("sheet").positions
    )
    change = {"patch": {"columns": [0, 0.5, 2]}}
    for mode in ("exact", False):
        shifted = kata.revise(loaded, "sheet", LOFT, change, dry_run=mode)
        assert "kata.deform" in shifted.receipt["replay"]["notes"][KEY]["blocked"]
        assert shifted.receipt["scope"]["blocked"][KEY] == shifted.receipt["replay"]["notes"][KEY]["blocked"]
        assert any(KEY in warning and "topology" in warning for warning in shifted.receipt.warnings)
    shifted = kata.revise(loaded, "sheet", LOFT, change)
    np.testing.assert_array_equal(
        shifted.part("sheet").positions, kata.revise(base, "sheet", LOFT, change).part("sheet").positions
    )
    restored = kata.revise(shifted, "sheet", LOFT, {"patch": {"columns": [0, 1, 2]}})
    np.testing.assert_array_equal(restored.part("sheet").positions, moved.part("sheet").positions)


def test_coupled_displacements_keep_one_array_per_part_and_repeat_together(tmp_path: Path) -> None:
    base = sheet()
    both = base.with_part("lining", base.part("sheet"))
    rows = len(base.part("sheet").positions)
    offsets = {"sheet": [[0, 0, 1 / 128]] * rows, "lining": [[0, 0, 1 / 256]] * rows}
    moved = kata.deform(both, displacements=offsets)
    args = moved.receipt["repeat"]["args"]
    assert args == moved.receipt["next"]["args"]
    assert args["displacements"] == offsets
    loaded = reload(moved.value, tmp_path)
    repeated = kata.deform(both, **args)
    for path, expected in offsets.items():
        step = kata.recipe(loaded, path)["steps"][-1]
        assert "multiple parts" in step["blocked"]
        assert step["params"]["displacements"] == {path: expected}
        np.testing.assert_array_equal(loaded.part(path).positions, repeated.part(path).positions)


def test_coupled_deforms_name_the_step_and_recovery(tmp_path: Path) -> None:
    base = sheet()
    both = base.with_part("lining", base.part("sheet"))
    moved = kata.deform(both, lift(0.001) | {"parts": None})
    assert "multiple parts" in moved.receipt["blocked"][KEY]
    assert moved.receipt["scope"]["blocked"] == moved.receipt["blocked"]
    assert "Deform applied. Steps that cannot be revised later: 2" in moved.receipt.summary()
    assert "lining:deform#1" in moved.receipt.summary()
    assert "scope.blocked" in moved.receipt.summary()
    assert not moved.receipt["scope"]["parts"]["sheet"]["step"]["replayable"]
    assert moved.receipt["next"]["inputs"] == ["original"]
    assert moved.receipt["next"] == moved.receipt.to_dict()["next"]
    assert moved.receipt["next"]["args"] == moved.receipt["repeat"]["args"]
    loaded = reload(moved.value, tmp_path)
    plan = kata.revise(loaded, "sheet", LOFT, {}, dry_run=True)
    assert KEY in plan.receipt["impact"]["kept"]
    assert "multiple parts" in plan.receipt["scope"]["blocked"][KEY]
    assert any(KEY in reason and "kata.deform" in reason for reason in plan.receipt.warnings)
    kept = kata.revise(loaded, "sheet", LOFT, {"patch": {"columns": [0, 2]}})
    assert KEY in kept.receipt["replay"]["kept"]
    assert "kept but not replayable" in kept.receipt["replay"]["notes"][KEY]["blocked"]
    np.testing.assert_array_equal(kept.part("sheet").positions, moved.part("sheet").positions)
    with pytest.raises(kata.KataError, match="multiple parts"):
        kata.revise(loaded, "sheet", DEFORM, {"field": lift(0.002)})


@pytest.mark.gpu
def test_a_deform_of_an_earlier_version_keeps_its_result_and_says_why(tmp_path: Path) -> None:
    moved = kata.deform(sheet(), lift(0.002)).value
    file = tmp_path / "old.glb"
    moved.save(file)
    file.write_bytes(file.read_bytes().replace(b'"version":4', b'"version":3'))
    old = kata.load(file)[0]
    row = kata.recipe(old, "sheet")["steps"][1]
    assert row["op"] == "deform@3"
    assert not row["replayable"]
    assert "An earlier version of this op recorded it" in row["blocked"]
    assert "cannot be revised at or before this step" in row["blocked"]
    np.testing.assert_array_equal(old.part("sheet").positions, moved.part("sheet").positions)
    assert kata.render(old, size=[32, 32]).channels
    assert kata.export(old, "gltf")[0]
    p = old.part("sheet")
    nudged = old.with_part("sheet", p.replace(positions=p.positions + np.array([0, 0, 0.001])))
    assert [row["op"] for row in kata.recipe(nudged, "sheet")["steps"]][-1] == "edit@1"
    with pytest.raises(kata.KataError, match=r"deform#1.*call the op again"):
        kata.revise(old, "sheet", DEFORM, {})


def test_deform_reads_another_parts_landmark_after_reload(tmp_path: Path) -> None:
    base = sheet()
    patch = kata.recipe(base, "sheet")["steps"][0]["params"]["patch"]
    guided = kata.surface_loft(base, "guide", patch).value
    ref = guided.part("guide").replace(landmarks={"pivot": (0, (1.0, 0.0, 0.0))})
    ch = guided.with_part("guide", ref)
    field = lift(0.001)
    term = field["terms"][0]
    term.update(at={"landmark": ["guide", "pivot"]}, extent=0.02)
    loaded = reload(kata.deform(ch, field).value, tmp_path)
    assert kata.recipe(loaded, "sheet")["steps"][1]["reads"] == ["guide"]
    patch["poles"][0][0][2] += 0.025
    moved = kata.revise(loaded, "guide", LOFT, {"patch": patch})
    assert KEY in moved.receipt["replay"]["rebuilt"]
    assert not np.array_equal(moved.part("sheet").positions, loaded.part("sheet").positions)
    expected = kata.deform(kata.revise(ch, "guide", LOFT, {"patch": patch}), field)
    np.testing.assert_array_equal(moved.part("sheet").positions, expected.part("sheet").positions)

    missing = loaded.without_part("guide")
    pinned = kata.revise(missing, "sheet", DEFORM, {})
    np.testing.assert_array_equal(pinned.part("sheet").positions, loaded.part("sheet").positions)
    assert kata.recipe(pinned, "sheet")["steps"][1]["reads"] == []

    # Only a new reference to the removed guide needs the missing part.
    for i in range(12):
        missing = missing.with_part(f"extra_{i}", ref)
    with pytest.raises(kata.KataError, match=r"sheet:deform#1.*no part guide.*character.parts"):
        kata.revise(missing, "sheet", DEFORM, {"field": field})
