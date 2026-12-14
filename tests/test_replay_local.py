from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_eye_layers import FACE
from tests.test_garment import gathered
from tests.test_hair import pair

LOFT = "surface_loft#0"
DRAPE = "garment_drape#0"
LAYOUT = "hair_layout#0"


def sheet() -> kata.Character:
    axis = [0, 1, 2]
    poles = [[[x * 0.01, y * 0.01, 0.001 * (x == 1)] for x in axis] for y in axis]
    patch = {"u": axis, "v": axis, "poles": poles, "rows": axis, "columns": axis}
    return kata.surface_loft(kata.Character(), "sheet", patch).with_material("ink", {"doubleSided": True})


def reload(ch: kata.Character, tmp_path: Path) -> kata.Character:
    file = tmp_path / "edit.glb"
    ch.save(file)
    return kata.load(file)[0]


def test_local_fields_and_hand_offsets_survive_native_revise(tmp_path: Path) -> None:
    base = sheet()
    p = base.part("sheet")
    xyz = p.positions.copy()
    xyz[4, 2] += 0.0005
    mask = np.zeros((9, 1), dtype="f")
    mask[4] = 1
    hand = p.replace(
        positions=xyz,
        attributes={"tone": mask},
        regions={"ink": [1]},
        landmarks={"dot": (0, (0.0, 0.0, 1.0))},
        uvs=p.positions[:, :2] * 50,
        morphs={"wind": kata.Morph(xyz - p.positions)},
        material="ink",
        layer=3,
    )
    loaded = reload(base.with_part("sheet", hand), tmp_path)
    steps = kata.recipe(loaded, "sheet")["steps"]
    assert [s["step"] for s in steps] == [LOFT, "edit#1", "fields#2"]
    assert all(s["replayable"] and not s["freeze"] for s in steps)
    patch = steps[0]["params"]["patch"]
    patch["poles"][1][1][2] = 0.003
    revised = kata.revise(loaded, "sheet", LOFT, {"patch": patch})
    q = revised.part("sheet")
    assert not revised.receipt["replay"]["kept"]
    assert q.positions[4, 2] == pytest.approx(0.0035)
    np.testing.assert_array_equal(q.attributes["tone"], mask)
    np.testing.assert_array_equal(q.regions["ink"], [1])
    assert q.landmarks == hand.landmarks
    np.testing.assert_array_equal(q.uvs, hand.uvs)
    np.testing.assert_array_equal(q.morphs["wind"].positions, xyz - p.positions)
    assert (q.material, q.layer) == ("ink", 3)
    change = {"patch": {"rows": [0, 0.5, 1, 1.5, 2], "columns": [0, 0.5, 1, 1.5, 2]}}
    dense = kata.revise(revised, "sheet", LOFT, change)
    assert dense.part("sheet").positions[12, 2] == pytest.approx(0.0035)
    assert dense.part("sheet").layer == 3
    assert "tone" not in dense.part("sheet").attributes
    assert any("sheet:fields#2" in w and "attributes" in w and "Part.replace" in w for w in dense.receipt.warnings)
    again = kata.revise(dense, "sheet", LOFT, {"patch": patch})
    np.testing.assert_array_equal(again.part("sheet").attributes["tone"], mask)


def test_an_unfrozen_snapshot_still_warns_that_it_masks_the_generator(tmp_path: Path) -> None:
    base = sheet()
    p = base.part("sheet")
    snapshot = base.with_part("sheet", p.replace(normals=[[1, 0, 0]] * 9))
    loaded = reload(snapshot, tmp_path)
    unfrozen = kata.revise(loaded, "sheet", "agent#1", freeze=False)
    assert "kept but not replayable" in unfrozen.receipt.warnings[0]
    modes: list[tuple[bool | str, str]] = [(True, "impact"), ("exact", "replay"), (False, "replay")]
    for mode, key in modes:
        e = kata.revise(unfrozen, "sheet", LOFT, {"patch": {"rows": [0, 2]}}, dry_run=mode)
        assert e.receipt[key]["masked"] == {"sheet:agent#1": ["sheet:" + LOFT]}
        assert any(
            "agent#1" in w and "kept but not replayable" in w and "Part.replace" in w for w in e.receipt.warnings
        )


def test_eye_paint_reprojects_on_revised_head(tmp_path: Path) -> None:
    head = kata.eye_layers(kata.head_surface(kata.Character(), FACE))
    paint = {"paint": {"eye.iris": {"size": [16, 16], "base": [12, 56, 78, 255]}}}
    painted = reload(kata.feature_recipe(head, paint), tmp_path)
    change = {"design": {"controls": {"eye.width": 43}}}
    revised = kata.revise(painted, FACE, "head_surface#0", change)
    fresh = kata.feature_recipe(kata.revise(head, FACE, "head_surface#0", change), paint)
    assert "eye.iris:feature_recipe#1" in revised.receipt["replay"]["rebuilt"]
    assert revised.part("eye.iris").material == fresh.part("eye.iris").material
    assert revised.images == fresh.images
    actual, expected = revised.part("eye.iris").uvs, fresh.part("eye.iris").uvs
    assert actual is not None
    assert expected is not None
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def offset(ch: kata.Character, path: str, row: int) -> kata.Character:
    p = ch.part(path)
    xyz = p.positions.copy()
    xyz[row, 2] += 0.008
    return ch.with_part(path, p.replace(positions=xyz))


def compare(
    ch: kata.Character, hand: kata.Character, path: str, change: dict[str, Any], at: int | None
) -> dict[str, Any]:
    step = kata.recipe(ch, path)["steps"][0]["step"]
    plan = kata.revise(hand, path, step, change, dry_run=True)
    exact = kata.revise(hand, path, step, change, dry_run="exact")
    real = kata.revise(hand, path, step, change)
    assert not kata.diff(hand, plan).changed
    assert not kata.diff(hand, exact).changed
    assert real.receipt["replay"] == exact.receipt["replay"]
    notes = real.receipt["replay"]["notes"][path + ":edit#1"]
    impact = plan.receipt["impact"]
    assert impact["transfers"][path + ":edit#1"] == notes["transfer"]
    assert not impact["unknown_edits"]
    assert bool(impact["invalidated"]) == (at is None)
    assert real.receipt["orphans"] == int(at is None)
    plain = kata.revise(ch, path, step, change).part(path)
    delta = real.part(path).positions - plain.positions
    if at is None:
        for run in (plan, exact, real):
            assert run.receipt.warnings
        assert notes["orphans"][0]["id"] == impact["invalidated"][path + ":edit#1"][0]
        assert not np.any(delta)
    else:
        assert np.flatnonzero(np.any(delta, axis=1)).tolist() == [at % len(delta)]
        assert np.linalg.norm(delta[at]) == pytest.approx(0.008, abs=1e-7)
    station: dict[str, Any] = notes["transfer"]["points"][0]["station"]
    return station


def test_skirt_hem_stays_on_its_panel_and_wall_after_refinement(tmp_path: Path) -> None:
    pattern = gathered()
    pattern["interfaces"]["pins"] = {"edges": [{"panel": name, "edge": "top"} for name in ("band", "skirt")]}
    pattern["panels"]["skirt"]["uv"] = [0.2, 0.4, 0.6, 0.8]
    skirt = kata.garment_drape(kata.Character(), "skirt", pattern).value
    hand = reload(offset(skirt, "skirt", -11), tmp_path)
    for cols, at in [(41, -21), (40, None)]:
        change = {"pattern": {"panels": {"skirt": {"resolution": [11, cols]}}}}
        station = compare(skirt, hand, "skirt", change, at)
        assert station == {"name": "skirt", "wall": "inner", "u": 0.5, "v": 1.0}


def test_bangs_transfer_by_name_and_rail_station_or_remain_orphaned(tmp_path: Path) -> None:
    style = pair()
    style["forks"] = []
    style["locks"]["inner"]["thickness"] = 0.001
    style["locks"]["sweep"]["thickness"] = 0.001
    hair = kata.hair_layout(kata.Character(), "bangs", style).value
    row = 2 * 13 * 5 + 4 * 5 + 2
    hand = reload(offset(hair, "bangs", row), tmp_path)
    extra = {"locks": {"ear": style["locks"]["sweep"]}}
    delete = {"style": {"locks": {"inner": None}}}
    cases: list[tuple[dict[str, Any], int | None]] = [
        ({"style": extra}, row + 2 * 13 * 5),
        ({"style": {"steps": 6, "columns": 9}}, 2 * 25 * 9 + 8 * 9 + 4),
        (delete, None),
        ({"style": {"locks": {"inner": {"thickness": 0}}}}, None),
    ]
    for change, at in cases:
        station = compare(hair, hand, "bangs", change, at)
        assert station == {"name": "inner", "wall": "inner", "segment": 1, "u": 0.5, "v": pytest.approx(1 / 3)}
    removed = kata.revise(hand, "bangs", LAYOUT, delete)
    restored = kata.revise(removed, "bangs", LAYOUT, {"style": style})
    np.testing.assert_array_equal(restored.part("bangs").positions, hand.part("bangs").positions)


def test_local_fold_edit_keeps_hem_layer_through_later_revise(tmp_path: Path) -> None:
    pattern = gathered()
    pattern["thickness"] = 0
    pattern["folds"] = {"crease": {"panel": "skirt", "line": [[0.2, 0], [0.2, 1]], "width": 0.1}}
    raw = kata.garment_drape(kata.Character(), "skirt", pattern).value
    hand = reload(offset(raw, "skirt", -11), tmp_path)
    edit = {"patch": {"folds": {"crease": {"post": 0.002}}}, "local": {"fold": "crease"}}
    folded = kata.garment_edit(hand, "skirt", edit)
    assert folded.receipt["replay"]["notes"]["skirt:edit#1"]["applied"] == 1
    np.testing.assert_array_equal(folded.part("skirt").positions[-11], hand.part("skirt").positions[-11])
    again = kata.revise(folded, "skirt", DRAPE, {"pattern": {"panels": {"skirt": {"resolution": [11, 41]}}}})
    np.testing.assert_array_equal(again.part("skirt").positions[-21], hand.part("skirt").positions[-11])


def test_hair_edit_does_not_cache_the_offset_twice(tmp_path: Path) -> None:
    raw = kata.hair_layout(kata.Character(), "bangs", pair()).value
    hand = reload(offset(raw, "bangs", 22), tmp_path)
    patch = {"edits": [{"id": "sweep", "set": {"tip": [-0.02, -0.01, 0.09]}}]}
    styled = kata.hair_edit(hand, "bangs", patch)
    assert styled.receipt["replay"]["notes"]["bangs:edit#1"]["applied"] == 1
    np.testing.assert_array_equal(styled.part("bangs").positions[22], hand.part("bangs").positions[22])


def test_appearance_overrides_leave_the_recipe_and_explicit_generator_edits_live(tmp_path: Path) -> None:
    base = kata.hair_layout(kata.Character(), "bangs", pair()).with_material("ink", {"doubleSided": True})
    part = base.part("bangs")
    ch = reload(base.with_part("bangs", part.replace(material="ink", layer=3)), tmp_path)
    assert ch.part("bangs").recipe == part.recipe
    dense = kata.revise(ch, "bangs", LAYOUT, {"style": {"columns": 9}})
    assert (dense.part("bangs").material, dense.part("bangs").layer) == ("ink", 3)
    cleared = kata.revise(dense, "bangs", LAYOUT, {"style": {"material": None, "layer": 4}})
    assert cleared.part("bangs").layer == 4
    assert cleared.part("bangs").material is None


def test_same_size_resampling_blocks_stale_landmarks_and_paint_then_recovers(tmp_path: Path) -> None:
    base = sheet()
    marked = base.with_part("sheet", base.part("sheet").replace(landmarks={"dot": (0, (0.0, 0.0, 1.0))}))
    paint = {
        "size": [16, 16],
        "base": [20, 30, 40, 255],
        "strokes": [{"name": "mark", "curves": ["dot"], "points": [[0, 0, 0.002]], "color": [255, 10, 20, 255]}],
    }
    painted = kata.feature_recipe(marked, {"paint": {"sheet": paint}})
    blocked = kata.revise(painted, "sheet", LOFT, {"patch": {"columns": [0, 0.5, 2]}})
    notes = blocked.receipt["replay"]["notes"]
    assert "Part.replace" in notes["sheet:fields#1"]["blocked"]
    assert "Restore" in notes["sheet:feature_recipe#2"]["blocked"]
    assert "dot" not in blocked.part("sheet").landmarks
    restored = kata.revise(reload(blocked, tmp_path), "sheet", LOFT, {"patch": {"columns": [0, 1, 2]}})
    assert not restored.receipt.warnings
    assert restored.part("sheet").material == painted.part("sheet").material
    assert restored.images == painted.images
    np.testing.assert_array_equal(restored.part("sheet").uvs, painted.part("sheet").uvs)
