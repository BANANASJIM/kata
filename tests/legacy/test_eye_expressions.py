import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from examples import eyes

from kata import legacy as kata
from kata.kernels import native
from tests.legacy.synthetic import eye_design, head_design

pytestmark = pytest.mark.gpu

FACE = "head.face"


def starting(*, painted: bool = False) -> kata.Character:
    if painted:
        return eyes.build(json.loads(Path(eyes.__file__).with_suffix(".json").read_text()))
    return kata.eye_layers(kata.head_surface(kata.Character(), FACE, design=head_design()), design=eye_design()).value


def posed(head: kata.Character, **weights: float) -> dict[str, np.ndarray]:
    return kata.evaluate(kata.pose(head, {"name": "check", "expressions": weights}))


def rows(pose: dict[str, np.ndarray]) -> np.ndarray:
    return pose["eye.lid"].reshape(2, 3, -1, 3)


@pytest.mark.parametrize("painted", [False, True])
def test_raised_seams_close_the_wall_and_move_only_the_chosen_side(*, painted: bool) -> None:
    head = starting(painted=painted)
    rest = rows(posed(head))
    n = rest.shape[2] // 2
    mid = n // 2
    shut = rows(posed(head, **{"eye.blink": 1}))
    both = rows(posed(head, **{"eye.smile": 1}))
    for i, side in enumerate("LR"):
        for name in ("eye.wink", "eye.smile"):
            face = posed(head, **{f"{name}.{side}": 1})
            lids = rows(face)
            np.testing.assert_allclose(lids[1 - i], rest[1 - i], atol=1e-7)
            np.testing.assert_allclose(lids[i, :, 1:n], lids[i, :, :n:-1], atol=1e-7)
            assert lids[i, 0, mid, 1] > lids[i, 0, [0, n], 1].max() > shut[i, 0, mid, 1]
            if name == "eye.smile":
                np.testing.assert_allclose(lids[i], both[i], atol=1e-7)
            else:
                assert lids[i, 0, mid, 1] < both[i, 0, mid, 1]
            lashes = f"eye.{side}.lashes" if painted else "eye.lashes"
            assert np.max(np.abs(face[lashes] - head.part(lashes).positions)) > 0.001
    neutral = rest[:, 0, mid, 1] - rest[:, 0, -mid, 1]
    for name, factor in [("eye.wide", 1.24), ("eye.squint", 0.52)]:
        lid = rows(posed(head, **{name: 1}))
        np.testing.assert_allclose(lid[:, 0, mid, 1] - lid[:, 0, -mid, 1], factor * neutral, atol=1e-7)


@pytest.mark.parametrize("painted", [False, True])
def test_brows_and_standard_mixes_survive_head_edit_and_reload(tmp_path: Path, *, painted: bool) -> None:
    c = starting(painted=painted)
    path = tmp_path / "eyes.glb"
    c.save(path)
    loaded, _ = kata.load(path)
    after = kata.revise(loaded, FACE, "head_surface#0", {"design": {"controls": {"eye.width": 46}}})
    assert after.receipt["orphans"] == 0
    assert not np.allclose(after.part("brow").positions, loaded.part("brow").positions)
    for head in (loaded, after.value):
        neutral = posed(head)
        for side, index in [("L", 0), ("R", 1)]:
            for key, sign in [("up", 1), ("down", -1), ("angry", -1), ("sad", 1)]:
                pose = posed(head, **{f"brow.{key}.{side}": 1})
                delta = np.split(pose["brow"] - neutral["brow"], 2)
                np.testing.assert_allclose(delta[1 - index], 0, atol=1e-7)
                assert sign * delta[index][0, 1] > 0
                np.testing.assert_allclose(pose["eye.lid"], neutral["eye.lid"], atol=1e-7)
        for key in ("happy", "surprised", "sad", "angry", "relaxed"):
            recipe = kata.data("standard")["expressions"]["compounds"][key]
            mix = {k: v for k, v in recipe.items() if k.startswith(("eye.", "brow."))}
            explicit = posed(head, **mix)
            face = posed(head, **{key: 1})
            for part in (FACE, "brow", "eye.lid", "eye.L.lashes" if painted else "eye.lashes"):
                np.testing.assert_allclose(face[part], explicit[part], atol=1e-7)
                assert np.ptp(face[part] - neutral[part]) > 0.0001
        for binds in head.mapping["expressions"].values():
            assert len(binds) == len({(b["part"], b["morph"]) for b in binds})


def test_adjusting_poses_does_not_change_the_rest_or_brows() -> None:
    base = starting()
    edited = kata.eye_rig(base, design={"lid_poses": {"smile": 0.2}})
    for part in base.parts():
        np.testing.assert_array_equal(base.part(part).positions, edited.part(part).positions)
    assert rows(posed(edited.value, happy=1))[0, 0, 18, 1] < rows(posed(base, happy=1))[0, 0, 18, 1]
    with pytest.raises(ValueError, match="eye_rig"):
        kata.eye_layers(base, groups=["ink"], design={"lid_poses": {"wide": [0, 0, 0]}})


def test_compounds_retract_the_moving_white_with_the_lids() -> None:
    head = kata.eye_rig(starting(), design={"anatomy": None}).value
    for compound, key in [("happy", "eye.smile"), ("relaxed", "eye.half")]:
        np.testing.assert_allclose(
            posed(head, **{compound: 1})["eye.sclera"], posed(head, **{key: 1})["eye.sclera"], atol=1e-7
        )


def rebuilds(c: kata.Character) -> tuple[kata.Character, ...]:
    return (
        kata.eye_rig(c, design={"iris_width": 0.5}).value,
        kata.revise(c, FACE, "head_surface#0", {"design": {"controls": {"eye.width": 44}}}).value,
        kata.eye_layers(c).value,
    )


@pytest.mark.parametrize("moving", [False, True])
def test_authored_smile_on_a_rig_without_presets_survives_replay(tmp_path: Path, *, moving: bool) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    design = {"anatomy": None} if moving else eye_design({"lid_poses": None, "brow": None})
    base = kata.eye_layers(head, design=design).value
    face = base.part(FACE)
    custom = face.replace(morphs={**face.morphs, "eye.smile": face.morphs["eye.blink"]})
    mapping = base.mapping
    for key in ("eye.smile", "happy"):
        mapping["expressions"][key] = [{"part": FACE, "morph": "eye.smile", "weight": 1.0}]
    path = tmp_path / "custom.glb"
    kata.eye_layers(base.with_part(FACE, custom).with_mapping(mapping)).value.save(path)
    loaded, _ = kata.load(path)
    for model in (loaded, *rebuilds(loaded)):
        for key in ("eye.smile", "happy"):
            binds = model.mapping["expressions"][key]
            assert {FACE, "eye.lid", "eye.lashes"} <= {b["part"] for b in binds}
            assert any(b["morph"] == "retract.L" for b in binds) == moving
            pose = posed(model, **{key: 1})
            for part in (FACE, "eye.lid"):
                mesh = model.part(part)
                np.testing.assert_allclose(pose[part] - mesh.positions, mesh.morphs["eye.smile"].positions, atol=1e-7)
            np.testing.assert_allclose(pose["eye.sclera"], posed(model, **{"eye.blink": 1})["eye.sclera"], atol=1e-7)


@pytest.mark.parametrize("painted", [False, True])
def test_rebuilds_respect_changed_empty_and_deleted_expressions(*, painted: bool) -> None:
    c = starting(painted=painted)
    mapping = c.mapping
    entries = mapping["expressions"]
    entries["happy"] = [{"part": FACE, "morph": "eye.squint", "weight": 0.7}]
    entries["eye.half"] = [{"part": FACE, "morph": "eye.blink", "weight": 0.6}]
    entries["angry"] = []
    del entries["eye.wink.L"]
    for model in rebuilds(c.with_mapping(mapping)):
        result = model.mapping["expressions"]
        assert "eye.wink.L" not in result
        assert result["angry"] == []
        for key, target, weight in (("happy", "eye.squint", 0.7), ("eye.half", "eye.blink", 0.6)):
            binds = result[key]
            assert {b["morph"] for b in binds} == {target}
            assert all(b["weight"] == pytest.approx(weight) for b in binds)
            assert {FACE, "eye.lid"} <= {b["part"] for b in binds}


def tall_design(head: kata.Character, scale: float) -> dict[str, Any]:
    design: dict[str, Any] = kata.eye_rig(head, design=eye_design()).receipt["design"]
    for arc in ("upper", "lower"):
        for point in design["contour"][arc]:
            point[1] *= scale
    design["iris_height"] *= max(1.0, 0.8 * scale)
    return design


@pytest.mark.parametrize("scale", [1.0, 1.5, 1.7, None])
def test_raised_closures_clear_the_iris_during_the_sweep(scale: float | None) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    if scale is None:
        design = kata.eye_fit(
            [(20, 50), (45, 12), (75, 4), (105, 16), (120, 45)],
            [(20, 50), (40, 72), (75, 84), (105, 70), (120, 45)],
            iris=(42, 18, 98, 84),
            profile={"width_px": 100, "rim_px": {"upper": [0, -3, 0, 9, 20], "lower": [0, -1, 3, 13, 20]}},
            prior=eye_design(),
        )["design"]
    else:
        design = tall_design(head.value, scale)
    model = kata.eye_layers(head, groups=["socket", "optics"], design=design).value
    for key in ("eye.smile", "eye.wink.L"):
        for yaw, pitch in ((0, 0), (15, 0), (15, -15), (-15, 12)):
            gaze = kata.eye_gaze(model, yaw=yaw, pitch=pitch)
            for weight in (0.25, 0.5, 0.75, 1):
                pose = {**gaze, "expressions": {**gaze.get("expressions", {}), key: weight}}
                points = kata.evaluate(kata.pose(model, pose))
                for part in ("eye.iris", "eye.cornea", "eye.sclera"):
                    hits = native.intersecting_faces(
                        points[FACE], model.part(FACE).indices, points[part], model.part(part).indices, touch=0
                    )
                    assert not len(hits["crossing"]), (key, weight, yaw, pitch, part)


def test_preset_switch_prunes_only_removed_targets_and_explicit_brows_survive() -> None:
    c = starting()
    design = kata.eye_rig(c).receipt["design"]
    off = kata.revise(c, FACE, "eye_rig#1", {"design": {"lid_poses": None, "brow": None}})
    assert "eye.smile" not in off.mapping["expressions"]
    assert "eye.blink" in off.mapping["expressions"]
    assert "brow" not in off.parts()
    brows = kata.eye_layers(off, groups=["brows"], design={"brow": eye_design()["brow"]})
    assert "brow" in kata.eye_layers(brows).parts()
    assert "brow" not in kata.eye_rig(brows, design={"brow": None}).parts()
    again = kata.eye_rig(off, design={"lid_poses": design["lid_poses"]})
    for key in ("eye.smile", "happy", "eye.wink.L"):
        assert {FACE, "eye.lid"} <= {b["part"] for b in again.mapping["expressions"][key]}


def test_iris_warnings_without_measurements_reach_the_receipt() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    design = {"anatomy": {"iris_side_wrap": [0, 0.01]}}
    for model in (kata.eye_layers(head, design=eye_design(design)), kata.eye_rig(starting(), design=design)):
        assert any("single ring" in w for w in model.receipt["warnings"])


def test_white_stays_covered_where_lid_motion_fades_into_the_temple() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    model = kata.eye_layers(head, design=eye_design({"corner_recess": 0})).value
    gaze = kata.eye_gaze(model, yaw=15, pitch=15)
    for key in ("eye.smile", "eye.wink.L"):
        pose = {**gaze, "expressions": {**gaze["expressions"], key: 1}}
        points = kata.evaluate(kata.pose(model, pose))
        hits = native.intersecting_faces(
            points[FACE], model.part(FACE).indices, points["eye.sclera"], model.part("eye.sclera").indices, touch=0
        )
        assert not len(hits["crossing"])


@pytest.mark.parametrize("radius", [2, 2.2, 3])
def test_open_eye_crossings_do_not_launch_the_lids(radius: float) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    result = kata.eye_layers(head, design=eye_design({"anatomy": {"lid_radius": radius}}))
    width = np.ptp(rows(posed(result.value))[0, 0, :, 0])
    for key in ("eye.smile.L", "eye.wink.R", "happy"):
        travel = posed(result.value, **{key: 1})[FACE] - result.part(FACE).positions
        assert np.max(np.abs(travel[:, 2])) < width / 4
    for side in "LR":
        assert any(f"eye.{side}" in w and "open" in w and "mm" in w for w in result.receipt["warnings"])


def test_brows_clear_the_smiling_face_even_when_lowered() -> None:
    c = starting()
    for key in ("eye.smile", "eye.wink.L", "eye.wink.R"):
        for brow, weight in (("down", 0), ("down", 0.5), ("down", 1), ("angry", 1)):
            points = posed(c, **{key: 1, f"brow.{brow}": weight})
            hits = native.intersecting_faces(
                points[FACE], c.part(FACE).indices, points["brow"], c.part("brow").indices, touch=0
            )
            assert not len(hits["crossing"]), (key, brow, weight)


def test_writing_back_a_complete_design_preserves_a_later_brow() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    off = kata.eye_layers(head, design=eye_design({"brow": None}))
    model = kata.eye_layers(off, groups=["brows"], design={"brow": eye_design()["brow"]}).value
    brow = model.part("brow")
    points = brow.positions.copy()
    points[3, 1] += 0.002
    edited = model.with_part("brow", brow.replace(positions=points))
    design = kata.eye_rig(edited).receipt["design"]
    for build in (kata.eye_rig, kata.eye_layers):
        result = build(edited, design=design)
        np.testing.assert_array_equal(result.part("brow").positions, points)
    removed = kata.eye_rig(edited, design={"brow": None})
    assert "brow" not in removed.parts()
    assert any("brow" in loss for loss in removed.receipt["losses"])


@pytest.mark.parametrize("fresh", [True, False])
def test_enabling_poses_respects_existing_expression_names(*, fresh: bool) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design()).value
    if not fresh:
        head = kata.eye_layers(head, design=eye_design({"lid_poses": None, "brow": None})).value
    face = head.part(FACE)
    motion = np.zeros_like(face.positions)
    motion[:10, 1] = 0.002
    morphs = {**face.morphs, "grin": kata.Morph(motion), "eye.wink.L": kata.Morph(motion)}
    head = head.with_part(FACE, face.replace(morphs=morphs))
    mapping = head.mapping
    custom = [{"part": FACE, "morph": "grin", "weight": 0.75}]
    mapping.setdefault("expressions", {}).update({"eye.smile": custom, "happy": custom, "eye.wide": []})
    mapping["expressions"]["eye.wink.L"] = [{"part": FACE, "morph": "eye.wink.L", "weight": 1.0}]
    head = head.with_mapping(mapping)
    poses = kata.eye_rig(kata.head_surface(kata.Character(), FACE, design=head_design()), design=eye_design()).receipt[
        "design"
    ]["lid_poses"]
    result = kata.eye_layers(head, design=eye_design()) if fresh else kata.eye_rig(head, design={"lid_poses": poses})
    for name in ("eye.smile", "happy"):
        assert result.mapping["expressions"][name] == custom
        assert any(name in w for w in result.receipt["warnings"])
    assert result.mapping["expressions"]["eye.wide"] == []
    assert result.mapping["expressions"]["eye.wink.R"]
    np.testing.assert_array_equal(result.part(FACE).morphs["eye.wink.L"].positions, motion)


def test_a_tall_opening_reserves_room_for_the_iris_only_with_poses() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    design = tall_design(head.value, 1.7)
    poses = design.pop("lid_poses")
    old = kata.eye_layers(head, design=design)
    updated = kata.eye_rig(old, design={"lid_poses": poses})
    assert any("flattened iris" in w and "mm" in w for w in updated.receipt["warnings"])
    assert updated.part("eye.iris").positions[0, 2] < old.part("eye.iris").positions[0, 2]
    off = kata.eye_rig(updated, design={"lid_poses": None})
    np.testing.assert_array_equal(off.part("eye.iris").positions, old.part("eye.iris").positions)


def test_brow_edges_stay_together_over_a_tall_half_smile() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    design = tall_design(head.value, 1.9)
    model = kata.eye_layers(head, design=design).value
    points = posed(model, **{"eye.smile": 0.5, "brow.angry": 1})
    hits = native.intersecting_faces(
        points[FACE], model.part(FACE).indices, points["brow"], model.part("brow").indices, touch=0
    )
    assert not len(hits["crossing"])
    depth = model.part("brow").morphs["eye.smile.L"].positions[:, 2].reshape(2, 2, -1)
    np.testing.assert_allclose(depth[:, 0], depth[:, 1], atol=1e-7)


def test_replacing_the_head_restores_face_motion_alongside_existing_layers() -> None:
    original = starting()
    bare = kata.head_surface(original.without_part(FACE), FACE, design=head_design()).value
    for head in (kata.eye_rig(bare, design=eye_design()).value, kata.eye_layers(bare, design=eye_design()).value):
        for key in ("eye.blink", "eye.look_up", "eye.smile", "happy", "eye.half"):
            expected = posed(original, **{key: 1})[FACE]
            np.testing.assert_allclose(posed(head, **{key: 1})[FACE], expected, atol=1e-7)
        blink = kata.evaluate(kata.pose(head, kata.eye_gaze(head, blink=1)))
        np.testing.assert_allclose(blink[FACE], posed(original, **{"eye.blink": 1})[FACE], atol=1e-7)


def test_brows_added_last_complete_only_standard_mixes() -> None:
    base = kata.head_surface(kata.Character(), FACE, design=head_design())
    first = kata.eye_layers(base, groups=["socket", "optics", "ink"], design=eye_design()).value
    last = kata.eye_layers(first, groups=["brows"]).value
    together = kata.eye_layers(base, design=eye_design()).value
    for key in ("happy", "angry", "sad", "surprised", "relaxed"):
        np.testing.assert_allclose(posed(last, **{key: 1})["brow"], posed(together, **{key: 1})["brow"], atol=1e-7)

    mapping = first.mapping
    mapping["expressions"]["happy"] = [{"part": FACE, "morph": "eye.smile.L", "weight": 0.7}]
    mapping["expressions"]["sad"] = []
    edited = kata.eye_layers(first.with_mapping(mapping), groups=["brows"])
    assert not any(b["morph"].startswith("brow.") for b in edited.mapping["expressions"]["happy"])
    assert edited.mapping["expressions"]["sad"] == []
    assert any("happy" in w for w in edited.receipt["warnings"])


@pytest.mark.parametrize("after_eyes", [False, True])
def test_a_mouth_motion_on_the_face_leaves_room_for_eyes_and_brows(*, after_eyes: bool) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design()).value
    if after_eyes:
        head = kata.eye_layers(head, groups=["socket", "optics", "ink"], design=eye_design()).value
    face = head.part(FACE)
    name = "mouth.open_smile"
    mouth = {"part": FACE, "morph": name, "weight": 0.75}
    head = head.with_part(FACE, face.replace(morphs={**face.morphs, name: kata.Morph(np.zeros_like(face.positions))}))
    mapping = head.mapping
    entries = mapping.setdefault("expressions", {})
    entries[name] = [mouth]
    entries.setdefault("happy", []).append(mouth)
    result = kata.eye_layers(
        head.with_mapping(mapping),
        groups=["brows"] if after_eyes else None,
        design=None if after_eyes else eye_design(),
    )
    happy = result.mapping["expressions"]["happy"]
    assert happy.count(mouth) == 1
    assert {b["morph"] for b in happy if b["part"] == FACE} == {name, "eye.smile.L", "eye.smile.R"}
    assert any(b["morph"].startswith("brow.") for b in happy)
    assert not any("happy" in w for w in result.receipt.warnings)


@pytest.mark.parametrize(("key", "mix"), [("eye.smile", "happy"), ("eye.half", "relaxed")])
def test_a_new_mix_using_an_authored_control_still_gets_brows(key: str, mix: str) -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design()).value
    face = head.part(FACE)
    head = head.with_part(
        FACE, face.replace(morphs={**face.morphs, "custom": kata.Morph(np.zeros_like(face.positions))})
    )
    mapping = head.mapping
    custom = {"part": FACE, "morph": "custom", "weight": 0.75}
    mapping.setdefault("expressions", {})[key] = [custom]
    result = kata.eye_layers(head.with_mapping(mapping), design=eye_design())
    binds = result.mapping["expressions"][mix]
    assert custom in binds
    assert any(b["morph"].startswith("brow.") for b in binds)
    assert not any(mix in w for w in result.receipt.warnings)


def test_shared_smile_target_is_not_assumed_to_move_only_the_mouth() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design()).value
    face = head.part(FACE)
    head = head.with_part(FACE, face.replace(morphs={**face.morphs, "joy": kata.Morph(np.zeros_like(face.positions))}))
    joy = {"part": FACE, "morph": "joy", "weight": 0.75}
    mapping = head.mapping
    mapping.setdefault("expressions", {}).update({"happy": [joy], "mouth.open_smile": [joy]})
    result = kata.eye_layers(head.with_mapping(mapping), design=eye_design())
    assert result.mapping["expressions"]["happy"] == [joy]
    assert any("Kept existing happy" in w for w in result.receipt.warnings)
