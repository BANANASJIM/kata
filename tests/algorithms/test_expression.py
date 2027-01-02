"""Expression controls, pose composition and recomputation."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import connect, face, rig, skin, source
from kata.algorithms.expression import expression_bind, expression_check, expression_mix
from tests.algorithms.face_fixtures import face_mask

BIND = {"slot": "face", "morph": "expression.up", "weight": 1.0}


def _face() -> kata.Geometry:
    return kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], face_ids=[42]).replace(
        point={"morph/native": np.tile([0.0, 0.0, 0.1], (3, 1))}
    )


def test_mix_expands_dependencies_and_replaces_frozen_binds() -> None:
    original, _ = expression_mix(
        binds={"up": {"morphs": [BIND], "joints": {"jaw": {"axis": [1, 0, 0], "degrees": 20}}}}
    )
    poses, _ = expression_mix(original, mixes={"small": {"half": 0.5}, "half": {"up": 0.5}})
    assert poses.value["small"]["morphs"][0]["weight"] == 0.25
    assert poses.value["small"]["joints"]["jaw"]["degrees"] == pytest.approx(5)
    _, report = expression_mix(poses, binds={"up": {"morphs": []}})
    assert report["replaced"] == [BIND]
    with pytest.raises(ValueError, match="cycle"):
        expression_mix(mixes={"a": {"b": 1}, "b": {"a": 1}})
    with pytest.raises(ValueError, match="unknown"):
        expression_mix(mixes={"a": {"b": 1}})


def test_audit_reversals_stationary_and_missing() -> None:
    face = _face().replace(point={"morph/expression.up": [[0, 0, 0], [0, 0, 0], [0, -2, 0]]})
    poses, _ = expression_mix(binds={"up": {"morphs": [BIND]}, "still": {"morphs": []}})
    audit = expression_check(
        {"face": face},
        poses,
        standard={"controls": {"eye": ["absent"]}, "compounds": {"still": {"up": 1}}},
        extra={"half": {"native": 0.5}},
    )
    assert audit["missing"] == ["absent"]
    assert audit["stationary"] == ["still"]
    assert audit["incomplete"] == {"still": ["up"]}
    assert audit["reversed"]["up"]["face"][0][0] == 42
    assert audit["moved_m"]["half"]["face"] == pytest.approx(0.05)


def test_expression_revision_reaches_connected_layer(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("face", _face(), kind="geometry", source="tests", author="kata", license="GPL-3.0-or-later")
    connections = [{"id": "rim", "support": "base", "point_ids": [0, 1, 2], "morphs": True}]
    c = (
        kata.Character(lib)
        .apply(source.load, "face", id="head", value=asset)
        .apply(source.load, "trim", id="border", value=asset)
        .apply(expression_bind, "face", id="bake", iterations=2, controls={"up": {"basis": {"native": 1}}})
        .apply(expression_mix, "expression", binds={"up": {"morphs": [BIND]}}, mixes={"half": {"up": 0.5}})
        .apply(connect.bind, "binding", id="bind", driven="trim", base="face", connections=connections)
        .apply(connect.follow, "trim", binding=kata.At("binding", "bind"), base="face")
    )
    revised = c.revise("bake", controls={"up": {"basis": {"native": 2}}})
    for character, height in [(c, 0.1), (revised, 0.2)]:
        face = character["face"]
        trim = character["trim"]
        poses = character["expression"]
        assert isinstance(face, kata.Geometry)
        assert isinstance(trim, kata.Geometry)
        assert isinstance(poses, kata.Data)
        np.testing.assert_allclose(face.point["morph/native"], _face().point["morph/native"])
        np.testing.assert_allclose(trim.point["morph/expression.up"][:, 2], height)
        audit = expression_check({"face": face}, poses, standard={})
        assert audit["moved_m"]["half"]["face"] == pytest.approx(height / 2)


def test_curve_pin_and_region_read_stable_surface_data() -> None:
    mark = {"face": 42, "triangle": 0, "barycentric": [1, 0, 0]}
    face = _face().replace(whole={"landmarks": {"tip": mark}}, face={"region/front": [True]})
    controls = kata.Data(
        {"pin": {"curves": {"tip": {"offsets": [[0, 0, 0.125]]}}}, "all": {"regions": {"front": {"move": [0, 0, 1]}}}}
    )
    result, report = expression_bind(face, iterations=2, controls=controls.value)
    assert result.point["morph/expression.pin"][0, 2] == pytest.approx(0.125)
    assert report["residual_m"]["pin"] == pytest.approx(0)
    np.testing.assert_allclose(result.point["morph/expression.all"][:, 2], 1)


def test_reversed_polygon_reports_earliest_triangle_minimum_once() -> None:
    quad = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4, face_ids=[42])
    face = quad.replace(point={"morph/fold": [[0, 0, 0], [-1, 0, 0], [-2, -2, 0], [0, -4, 0]]})
    audit = expression_check({"face": face}, kata.Data({}), standard={}, extra={"fold": {"fold": 1.0}})
    assert audit["reversed"]["fold"]["face"] == [[42, 0.375]]


def test_bind_requires_morphs() -> None:
    with pytest.raises(ValueError, match="morphs"):
        expression_mix(binds={"up": {"joints": {}}})


def test_mix_ignores_unturned_joints_and_rejects_turns_without_an_axis() -> None:
    def mix(degrees: float, axis: list[float]) -> dict[str, Any]:
        turn = {"morphs": [], "joints": {"head": {"axis": axis, "degrees": degrees}}}
        poses, _ = expression_mix(binds={"turn": turn}, mixes={"soft": {"turn": 0.5}})
        return dict(poses.value["soft"]["joints"])

    assert mix(0.0, [0.0, 0.0, 0.0]) == {}
    assert mix(20.0, [0.0, 2.0, 0.0])["head"]["degrees"] == pytest.approx(10.0)
    for axis in ([0.0, 0.0, 0.0], [float("nan"), 0.0, 1.0]):
        with pytest.raises(ValueError, match="turns joint head"):
            mix(20.0, axis)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_mix_rejects_non_finite_weights_and_degrees(bad: float) -> None:
    def turn(degrees: float) -> dict[str, Any]:
        return {"morphs": [], "joints": {"head": {"axis": [0.0, 1.0, 0.0], "degrees": degrees}}}

    with pytest.raises(ValueError, match="joint head degrees"):
        expression_mix(binds={"turn": turn(bad)})
    with pytest.raises(ValueError, match=r"\$\.turn\.joints\.head\.degrees.*finite"):
        kata.Data({"turn": turn(bad)})
    with pytest.raises(ValueError, match=r"mixes\['soft'\]\['turn'\].*finite"):
        expression_mix(binds={"turn": turn(0.0)}, mixes={"soft": {"turn": bad}})
    with pytest.raises(ValueError, match=r"morph expression\.up weight"):
        expression_mix(binds={"up": {"morphs": [{**BIND, "weight": bad}]}})


def test_a_bind_without_a_slot_moves_every_part_that_has_the_morph() -> None:
    face = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        point={"morph/wide": np.ones((3, 3))}
    )
    parts = {"head": face, "lash": face, "ear": face.replace(point={"morph/wide": None})}
    poses, _ = expression_mix(
        binds={"wide": {"morphs": [{"morph": "wide", "weight": 1.0}]}}, mixes={"half": {"wide": 0.5}}
    )
    assert poses.value["half"]["morphs"] == ({"morph": "wide", "weight": 0.5},)
    checked = expression_check(parts, poses, standard={"controls": {"eye": ["wide"]}})
    assert checked["moved_m"]["wide"].keys() == {"head", "lash"}
    root = rig.append_chains(chains=[[("root", [0, 0, 0])]])
    still = skin.pose_skin(
        face,
        root,
        pose=kata.Data({"morphs": [{"slot": "head", "morph": "wide", "weight": 1.0}]}),
        part="lash",
    )
    moved = skin.pose_skin(face, root, pose=kata.Data({"morphs": [{"morph": "wide", "weight": 1.0}]}), part="lash")
    np.testing.assert_allclose(still.point["position"], face.point["position"])
    np.testing.assert_allclose(moved.point["position"], face.point["position"] + 1)


def test_expression_mix_reports_actionable_schema_errors() -> None:
    with pytest.raises(ValueError, match=r"missing required key\(s\) \['weight'\]"):
        expression_mix(binds={"up": {"morphs": [{"morph": "smile"}]}})
    with pytest.raises(ValueError, match=r"missing required key\(s\) \['morph'\]"):
        expression_mix(binds={"up": {"morphs": [{"weight": 1.0}]}})
    with pytest.raises(ValueError, match=r"missing required key\(s\) \['axis'\]"):
        expression_mix(binds={"up": {"morphs": [], "joints": {"jaw": {"degrees": 15.0}}}})
    with pytest.raises(ValueError, match=r"missing required key\(s\) \['degrees'\]"):
        expression_mix(binds={"up": {"morphs": [], "joints": {"jaw": {"axis": [1, 0, 0]}}}})
    with pytest.raises(TypeError, match="must be a mapping"):
        expression_mix(binds={"up": {"morphs": ["not_a_mapping"]}})
    with pytest.raises(TypeError, match="must be a mapping"):
        expression_mix(binds={"up": {"morphs": [], "joints": {"jaw": [1, 0, 0]}}})
    with pytest.raises(TypeError, match="must be a mapping"):
        expression_mix(binds={"up": ["not_a_mapping"]})
    with pytest.raises(TypeError, match="must be a sequence"):
        expression_mix(binds={"up": {"morphs": "smile"}})
    with pytest.raises(TypeError, match="must be a mapping"):
        expression_mix(binds={"up": {"morphs": [], "joints": []}})


def test_mix_tables_compounds_and_options_in_recipe_order(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "tables")
    character = kata.Character(lib)
    slots = []
    for name, morph in zip(("eye.smile", "mouth.open_smile", "brow.up"), ("lids", "smile", "raise"), strict=True):
        pose = {"morphs": [{"morph": morph, "weight": 1.0}], "joints": {}}
        table = kata.Data({name: pose, "shared": pose})
        slot = name.split(".")[0]
        asset = lib.add(slot, table, kind="data", source="tests", author="kata", license="MIT")
        character = character.apply(source.load, slot, id=slot, value=asset)
        slots.append(kata.Live(slot))
    options = {
        "override_blink": "block",
        "override_look_at": "none",
        "override_mouth": "blend",
        "is_binary": True,
        "texture_transforms": [{"material": "eye", "offset": [0.5, 0.0]}],
        "material_colors": [{"material": "skin", "type": "color", "target_value": [1, 0.6, 0.6, 1]}],
    }
    character = character.apply(
        expression_mix, "expression", expressions=slots, options={"happy": options}, compounds=True
    )
    mixed = character["expression"]
    assert isinstance(mixed, kata.Data)
    poses = mixed.to_plain()
    assert poses["shared"] == poses["brow.up"]
    assert poses["neutral"] == {"morphs": [], "joints": {}}
    assert {b["morph"]: b["weight"] for b in poses["happy"]["morphs"]} == {"lids": 1, "smile": 1, "raise": 0.5}
    assert {k: poses["happy"][k] for k in options} == options
    assert "angry" not in poses
    custom, report = expression_mix(mixed, compounds={"calm": {"happy": 0.5}, "frown": {"brow.down": 1}})
    assert report["missing_compounds"] == {"frown": ["brow.down"]}
    assert custom.value["happy"] == mixed.value["happy"]
    assert "override_blink" not in custom.value["calm"]
    assert "brow.angry" in expression_mix(mixed, compounds=True)[1]["missing_compounds"]["angry"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"unknown": True},
        {"is_binary": 1},
        {"override_blink": "always"},
        {"override_look_at": False},
        {"override_mouth": []},
        {"material_colors": [{"material": "skin", "type": "color", "target_value": [1, 0, 1]}]},
        {"texture_transforms": [{"material": "iris", "scale": [0.5]}]},
    ],
)
def test_mix_rejects_invalid_vrm_options(invalid: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="options"):
        expression_mix(binds={"blush": {"morphs": []}}, options={"blush": invalid})


def test_mix_reports_missing_compounds_and_unknown_option_target() -> None:
    with pytest.raises(ValueError, match="unknown expression"):
        expression_mix(options={"absent": {"is_binary": True}})
    result, report = expression_mix(compounds={"missing": {"base": 1}, "nested": {"missing": 1}})
    assert not result.value
    assert report["missing_compounds"] == {"missing": ["base"], "nested": ["missing"]}


def test_mix_forwards_turn_deg_and_rejects_conflicts() -> None:
    head = face_mask()
    eyes, _ = face.eye_rig(head, design={"gaze_mode": "morph", "turn_deg": 12.0})
    mouth, _ = face.mouth_rig(eyes["face"], eyes["skeleton"])
    mixed, _ = expression_mix([eyes["expressions"], mouth["expressions"]], compounds=True)
    assert "turn_deg" in mixed.arrays
    np.testing.assert_allclose(mixed.arrays["turn_deg"], [12.0])

    # eye_gaze reads the forwarded turn_deg automatically without manual pitch_scale_deg.
    gaze = face.eye_gaze(mouth["skeleton"], mixed, yaw=6.0)
    assert gaze.value["expressions"]["expression.eye.slide_left.L"] == pytest.approx(0.5)
    assert gaze.value["expressions"]["expression.eye.slide_left.R"] == pytest.approx(0.5)

    # Matching turn_deg across multiple tables merges cleanly.
    dup = kata.Data({"extra": {"morphs": [], "joints": {}}}, {"turn_deg": np.array([12.0], dtype=np.float64)})
    merged_dup, _ = expression_mix([mixed, dup])
    np.testing.assert_allclose(merged_dup.arrays["turn_deg"], [12.0])

    # Distinct turn_deg values across tables are rejected, including transitive drift across >2 tables.
    conflict = kata.Data({"other": {"morphs": [], "joints": {}}}, {"turn_deg": np.array([18.0], dtype=np.float64)})
    with pytest.raises(ValueError, match="conflicting turn_deg"):
        expression_mix([mixed, conflict])
    step = 7e-10
    drift_a = kata.Data({"a": {"morphs": [], "joints": {}}}, {"turn_deg": np.array([12.0 + step], dtype=np.float64)})
    drift_b = kata.Data(
        {"b": {"morphs": [], "joints": {}}}, {"turn_deg": np.array([12.0 + 2 * step], dtype=np.float64)}
    )
    with pytest.raises(ValueError, match="conflicting turn_deg"):
        expression_mix([mixed, drift_a, drift_b])

    # Malformed turn_deg arrays (including rank >= 2 singletons) are rejected.
    for bad in (
        np.array([], dtype=np.float64),
        np.array([12.0, 15.0]),
        np.array([[12.0]]),
        np.array([0.0]),
        np.array([np.nan]),
    ):
        bad_table = kata.Data({}, {"turn_deg": bad})
        with pytest.raises(ValueError, match="turn_deg"):
            expression_mix(bad_table)

    plain, _ = expression_mix(mouth["expressions"])
    assert "turn_deg" not in plain.arrays


def test_expression_check_rejects_unknown_slot() -> None:
    face = _face().replace(point={"morph/expression.up": np.zeros((3, 3), dtype=np.float32)})
    poses, _ = expression_mix(
        binds={"up": {"morphs": [{"slot": "missing_slot", "morph": "expression.up", "weight": 1}]}}
    )
    with pytest.raises(ValueError, match="missing_slot"):
        expression_check({"face": face}, poses, standard={})

    # Missing morph on an existing slot is still reported in missing.
    absent_morph, _ = expression_mix(binds={"up": {"morphs": [{"slot": "face", "morph": "nope", "weight": 1}]}})
    audit = expression_check({"face": face}, absent_morph, standard={})
    assert audit["missing"] == ["up"]
