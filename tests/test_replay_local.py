from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.synthetic import eye_design, head_design
from tests.test_eye_layers import FACE
from tests.test_garment import gathered, panel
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
            "agent#1" in w and "kept but not replayable" in w and "Part.replace" in w and "normals" in w
            for w in e.receipt.warnings
        )


@pytest.mark.parametrize(
    ("height", "angle", "scale"),
    [
        (None, 0.0, (1, 1, 1)),
        (0.02, 0.0, (1, 1, 1)),
        (1.5, 0.0, (1, 1, 1)),
        (1.5, 0.1, (1, 1, 1)),
        (1.5, 0.73, (1, 1, 1)),
        (1.5, 0.0, (1.05, 1.05, 1.05)),
        (1.5, 0.3, (0.9, 0.9, 0.9)),
        (1.5, 0.0, (-1, 1, 1)),
        (1.5, 0.3, (0.9, -0.9, 0.9)),
    ],
)
def test_eye_pivots_rebuild_exactly_from_a_recipe(
    tmp_path: Path, height: float | None, angle: float, scale: tuple[float, float, float]
) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design({"ears": {}})).value
    if height is not None:
        world = np.eye(4)
        world[1, 3] = height
        world[1:3, 1:3] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        world[:3, :3] *= scale
        rotation = [np.sin(angle / 2), 0, 0, np.cos(angle / 2)]
        rig = kata.Skeleton(["head"], [-1], [[0, height, 0]], [rotation], [scale], [np.linalg.inv(world)])
        head = head.with_skeleton(rig)
    eyes = kata.eye_layers(head, groups=["socket", "optics"], design=eye_design())
    # An inconsistent rest transform can survive the round trip unchanged.
    np.testing.assert_allclose(kata.evaluate(eyes)["eye.iris"], eyes.part("eye.iris").positions, rtol=0, atol=1e-6)
    file = tmp_path / "eyes.json"
    eyes.save(file)
    file.with_suffix(".cache.glb").unlink()
    rebuilt, _ = kata.load(file)
    assert rebuilt.skeleton is not None
    assert eyes.skeleton is not None
    np.testing.assert_array_equal(rebuilt.skeleton.inverse_binds, eyes.skeleton.inverse_binds)
    np.testing.assert_array_equal(rebuilt.skeleton.scales, eyes.skeleton.scales)


@pytest.mark.parametrize("mouth", ["none", "first", "last"])
def test_full_eye_layers_keep_expression_order_in_a_cold_recipe(tmp_path: Path, mouth: str) -> None:
    start = kata.data("head_presets")["heads/start"]

    def add_mouth(ch: kata.Character) -> kata.Character:
        for path, layer in start["mouth"].items():
            ch = kata.layer_bind(ch, path, layer).value
        return ch

    ch = kata.head_surface(kata.Character(), FACE, design=start["design"]).value
    if mouth == "first":
        ch = add_mouth(ch)
    ch = kata.eye_layers(ch, design=eye_design()).value
    if mouth == "last":
        ch = add_mouth(ch)
    file = tmp_path / "layers.json"
    ch.save(file)
    file.with_suffix(".cache.glb").unlink()
    rebuilt, _ = kata.load(file)
    assert rebuilt.mapping == ch.mapping


def test_eye_layer_weight_changes_still_fail_the_rebuild_check(tmp_path: Path) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    eyes = kata.eye_layers(head, design=eye_design())
    mapping = eyes.mapping
    lid = next(b for b in mapping["expressions"]["eye.blink"] if b["part"] == "eye.lid")
    lid["weight"] = 0.37
    with pytest.raises(kata.KataError, match="character's mapping"):
        eyes.with_mapping(mapping).save(tmp_path / "changed.json")


def test_eye_paint_reprojects_on_revised_head(tmp_path: Path) -> None:
    head = kata.eye_layers(kata.head_surface(kata.Character(), FACE, design=head_design()), design=eye_design())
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


def test_refined_hem_interpolates_adjacent_edits_without_bridging_gaps_or_orphans(tmp_path: Path) -> None:
    pattern = {"panels": {"front": {**panel(), "resolution": [2, 5]}}, "solve": {"steps": 0}}
    skirt = kata.garment_drape(kata.Character(), "skirt", pattern).value
    part = skirt.part("skirt")
    xyz = part.positions.copy()
    xyz[-5:, 2] += [0.006, 0.008, 0.0065, 0, 0.004]
    hand = reload(skirt.with_part("skirt", part.replace(positions=xyz)), tmp_path)
    dense = kata.revise(hand, "skirt", DRAPE, {"pattern": {"panels": {"front": {"resolution": [2, 9]}}}})
    note = dense.receipt["replay"]["notes"]["skirt:edit#1"]
    assert note["applied"] == 4
    assert note["interpolation"] == {"method": "bilinear", "count": 2}
    np.testing.assert_allclose(dense.part("skirt").positions[-9:, 2] * 1000, [6, 7, 8, 7.25, 6.5, 0, 0, 0, 4])
    uneven = kata.revise(
        reload(dense, tmp_path), "skirt", DRAPE, {"pattern": {"panels": {"front": {"resolution": [2, 7]}}}}
    )
    note = uneven.receipt["replay"]["notes"]["skirt:edit#1"]
    assert note["transfer"]["panel_resolution"] == {"front": [2, 5]}
    assert note["interpolation"]["count"] == 0
    assert len(note["orphans"]) == 1
    np.testing.assert_allclose(uneven.part("skirt").positions[-7:, 2] * 1000, [6, 0, 0, 6.5, 0, 0, 4])


def test_refined_quad_uses_current_displacements_only_on_its_panel_and_wall(tmp_path: Path) -> None:
    panels = {name: {**panel(z), "resolution": [3, 3]} for name, z in (("back", 0.02), ("front", 0.0))}
    pattern = {"panels": panels, "thickness": 0.001, "solve": {"steps": 0}}
    skirt = kata.garment_drape(kata.Character(), "skirt", pattern).value
    part = skirt.part("skirt")
    xyz = part.positions.copy()
    xyz[9:18, 2] += [0.002, 0.005, 0, 0.003, 0.009, 0, 0, 0, 0.007]
    hand = reload(skirt.with_part("skirt", part.replace(positions=xyz)), tmp_path)
    turned = [[[0, y, -x] for x, y, _ in row] for row in panel()["rows"]]
    change = {"pattern": {"panels": {"front": {"resolution": [5, 7], "rows": turned}, "back": {"resolution": [5, 7]}}}}
    plan = kata.revise(hand, "skirt", DRAPE, change, dry_run=True)
    exact = kata.revise(hand, "skirt", DRAPE, change, dry_run="exact")
    dense = kata.revise(hand, "skirt", DRAPE, change)
    assert exact.receipt["replay"] == dense.receipt["replay"]
    note = dense.receipt["replay"]["notes"]["skirt:edit#1"]
    assert plan.receipt["impact"]["transfers"]["skirt:edit#1"] == note["transfer"]
    assert note["applied"] == 5
    assert note["interpolation"] == {"method": "bilinear", "count": 8}
    plain = kata.revise(skirt, "skirt", DRAPE, change)
    delta = (dense.part("skirt").positions - plain.part("skirt").positions).reshape(2, 2, 5, 7, 3)
    front = delta[0, 1]
    assert front[2, 3, 0] == pytest.approx(0.009)
    expected = np.zeros_like(delta)
    expected[0, 1, :3, :4] = np.linspace(
        np.linspace(front[0, 0], front[0, 3], 4), np.linspace(front[2, 0], front[2, 3], 4), 3
    )
    expected[0, 1, 4, 6] = front[4, 6]
    np.testing.assert_allclose(delta, expected, atol=1e-7)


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


@pytest.mark.parametrize("paint", [False, True])
def test_revise_preserves_appearance_after_a_sculpt_checkpoint(tmp_path: Path, *, paint: bool) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    moved = kata.sculpt(head, FACE, "place", brush={"grab": [0, 0.1, 0]}, selection={})
    if paint:
        moved = kata.feature_recipe(moved, {"paint": {FACE: {"size": [16, 16], "base": [20, 30, 40, 255]}}})
    painted = moved.with_material("skin", {"doubleSided": True})
    part = painted.part(FACE).replace(material="skin", layer=3, smooth_grazing=True)
    ch = painted.with_part(FACE, part)
    for source in (ch, reload(ch, tmp_path)):
        revised = kata.revise(source, FACE, "head_surface#0", {"design": {"controls": {"scale": 1.04}}})
        face = revised.part(FACE)
        assert (face.material, face.layer, face.smooth_grazing) == ("skin", 3, True)
        assert f"{FACE}/material" not in revised.receipt.diff.removed
        assert not np.array_equal(face.positions, part.positions)


@pytest.mark.parametrize("sculpt", [False, True])
def test_explicit_material_revision_allows_a_later_paint_step_to_win(*, sculpt: bool) -> None:
    ch = kata.hair_layout(kata.Character(), "bangs", pair()).with_material("ink", {"doubleSided": True})
    ch = ch.with_material("other", {})
    if sculpt:
        ch = kata.sculpt(ch, "bangs", "place", brush={"grab": [0, 0.01, 0]}, selection={}).value
    paint = {"size": [16, 16], "base": [20, 30, 40, 255]}
    painted = kata.feature_recipe(ch, {"paint": {"bangs": paint}})
    override = painted.with_part("bangs", painted.part("bangs").replace(material="ink", layer=3))
    edited = kata.revise(override, "bangs", LAYOUT, {"style": {"material": "other"}})
    assert edited.part("bangs").material == painted.part("bangs").material == "feature.bangs"
    assert edited.part("bangs").layer == 3
    unrelated = kata.revise(override, "bangs", LAYOUT, {"style": {"columns": 9}})
    assert (unrelated.part("bangs").material, unrelated.part("bangs").layer) == ("ink", 3)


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


def test_plan_to_exact_to_apply_preserves_arguments() -> None:
    base = sheet()
    patch = {"patch": {"columns": [0, 0.5, 1, 1.5, 2]}}
    plan = kata.revise(base, "sheet", LOFT, patch, freeze=False, dry_run=True)
    preview = plan.receipt["next"]
    assert preview["args"]["dry_run"] == "exact"
    exact = getattr(kata, preview["op"])(base, **preview["args"])
    apply = exact.receipt["next"]
    assert apply["args"]["freeze"] is False
    assert apply["args"]["dry_run"] is False
    result = getattr(kata, apply["op"])(base, **apply["args"])
    assert len(exact.part("sheet").positions) == 9
    assert len(result.part("sheet").positions) == 15
    assert result.receipt["diff"] == exact.receipt["diff"]


def test_unlocated_hair_edit_names_the_step_and_how_to_reapply(tmp_path: Path) -> None:
    ch = kata.hair_layout(kata.Character(), "hair", pair())
    p = ch.part("hair")
    old = kata.Part(p.positions, p.indices, recipe=p.recipe)
    hand = reload(offset(ch.without_part("hair").with_part("hair", old), "hair", 22), tmp_path)
    plan = kata.revise(hand, "hair", LAYOUT, dry_run=True)
    exact = kata.revise(hand, "hair", LAYOUT, dry_run="exact")
    real = kata.revise(hand, "hair", LAYOUT)
    for result in (plan, exact, real):
        assert any("hair:edit#1" in w and "reapply" in w and "Part.replace" in w for w in result.receipt.warnings)
    for result in (exact, real):
        [row] = result.receipt["replay"]["notes"]["hair:edit#1"]["orphans"]
        assert row["id"] == old.point_ids[22]
        np.testing.assert_allclose(row["at"], p.positions[22])
        np.testing.assert_allclose(row["world"], [0, 0, 0.008], atol=1e-7)
        inspect = result.receipt["next"]
        steps = getattr(kata, inspect["op"])(result, **inspect["args"])["steps"]
        assert steps[1]["step"] == "edit#1"


def test_fixed_morph_offsets_are_named_only_on_a_changed_base(tmp_path: Path) -> None:
    base = sheet()
    part = base.part("sheet")
    offsets = np.full_like(part.positions, 0.001)
    authored = part.replace(morphs={"raise": kata.Morph(offsets)})
    saved = reload(base.with_part("sheet", authored), tmp_path)
    key = "sheet:fields#1"
    unchanged = kata.revise(saved, "sheet", LOFT, {})
    assert "fixed_morph_offsets" not in unchanged.receipt["replay"]["notes"].get(key, {})
    patch = kata.recipe(saved, "sheet")["steps"][0]["params"]["patch"]
    patch["poles"][1][1][2] += 0.01
    changed = kata.revise(saved, "sheet", LOFT, {"patch": patch})
    note = changed.receipt["replay"]["notes"][key]
    assert note["fixed_morph_offsets"] == ["raise"]
    assert "blocked" not in note
    np.testing.assert_array_equal(changed.part("sheet").morphs["raise"].positions, offsets)
