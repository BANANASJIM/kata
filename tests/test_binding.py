from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import BONES, META, humanoid
from tests.synthetic import face, triangle
from tests.test_face import BASES

DRIVER = "head.face"
INK = "eye.L.ink"
CURVE = "eye.L.upper"


def liner() -> dict[str, Any]:
    return {
        "driver": DRIVER,
        "rows": [{"curve": CURVE, "offsets": [[0, y, 0.0003]], "v": v} for v, y in enumerate([0.001, 0])],
        "responses": {"spark": [[0, 0.001, 0]]},
    }


def mark(ch: kata.Character, name: str) -> np.ndarray:
    skin = ch.part(DRIVER)
    index, weights = skin.landmarks[name]
    return np.asarray(np.array(weights) @ skin.positions[skin.indices[index]])


def test_liner_compiles_skin_morphs_and_responses_then_rebinds_after_shape_edits(tmp_path: Path) -> None:
    ch = kata.layer_bind(face(), INK, liner()).value
    ink = ch.part(INK)
    assert ink.joints is not None
    assert ink.morphs["eye.blink"].normals is not None
    assert ink.uvs is not None
    ch = ch.with_material("ink", {"doubleSided": True}).with_part(INK, ink.replace(material="ink"))
    file = tmp_path / "bound.glb"
    ch.save(file)
    loaded = kata.load(file)[0]
    assert not kata.diff(loaded, ch).changed
    for edit in [loaded, kata.deform(loaded, controls={"eye_size": 0.1})]:
        assert edit.part(INK).material == "ink"
        source = edit.part(INK).recipe
        assert source is not None
        assert source["op"] == "layer_bind"
        assert not kata.diff(edit, kata.layer_bind(edit, INK)).changed
        for weight in (0, 0.5, 1):
            pose = kata.pose(edit, {"name": "mix", "expressions": {"eye.blink": weight, "spark": 0.5}})
            delta = pose.part(INK).positions[4] - mark(pose, CURVE + ".04")
            np.testing.assert_allclose(delta, [0, 0.0015, 0.0003], atol=2e-7)


def test_surface_binding_follows_the_driver_and_detects_cycles() -> None:
    glint = kata.Part([[0.1, 0.1, 0.1], [0.4, 0.1, 0.1], [0.1, 0.4, 0.1]], [[0, 1, 2]])
    ch = triangle(DRIVER).with_part("glint", glint)
    bound = kata.layer_bind(ch, "glint", {"driver": DRIVER})
    source = bound.part("glint").recipe
    assert source is not None
    assert len(source["params"]["layer"]["anchors"]) == 3
    edit = kata.deform(bound, displacements={DRIVER: [[0, 0, 0.01]] * 3})
    np.testing.assert_allclose(edit.part("glint").positions, ch.part("glint").positions + np.array([0, 0, 0.01]))
    with pytest.raises(kata.KataError, match="cycle"):
        kata.layer_bind(bound, DRIVER, {"driver": "glint"})
    with pytest.raises(kata.KataError, match="no marks"):
        kata.layer_bind(ch, "glint", liner())


def test_explicit_layer_sculpt_takes_precedence_over_binding() -> None:
    ch = kata.layer_bind(face(), INK, liner()).value
    offset = np.full_like(ch.part(INK).positions, 0.0001)
    edited, receipt = kata.deform(ch, displacements={INK: offset})
    assert any("detached layer" in loss for loss in receipt.losses)
    np.testing.assert_allclose(edited.part(INK).positions, ch.part(INK).positions + offset)


def test_projected_closure_mix_and_layer_follow_after_deform_and_save(tmp_path: Path) -> None:
    ch = kata.layer_bind(face(), INK, liner()).value
    curves = {
        CURVE: {"toward": "eye.L.lower", "amount": 0.75},
        "eye.L.lower": {"toward": CURVE, "amount": 0.25},
    }
    mixes = {"first": {"soft": 0.5, "spark": 0.5}, "soft": {"seal": 0.5}}
    bound = kata.expression_bind(
        ch, DRIVER, {"iterations": 8, "controls": {"seal": {"curves": curves}}, "mixes": mixes}
    )
    assert bound.receipt["residual_m"]["seal"] < 1e-7
    file = tmp_path / "seal.glb"
    bound.save(file)
    loaded = kata.load(file)[0]
    assert not kata.diff(loaded, bound).changed
    edited = kata.deform(loaded, controls={"eye_size": 0.1}).value
    replay = kata.expression_bind(edited, DRIVER).value
    assert not kata.diff(edited, replay).changed
    for c in [edited, replay]:
        measures = kata.face_measure(c, {"seal": {"seal": 1}})["expressions"]["seal"]
        assert measures["features"]["eye.L"]["opening"] < 1e-6
        pose = kata.pose(c, {"name": "mix", "expressions": {"first": 1}})
        delta = pose.part(INK).positions[4] - mark(pose, CURVE + ".04")
        np.testing.assert_allclose(delta, [0, 0.0015, 0.0003], atol=2e-7)
        report = kata.expression_check(c, {"pair": {"seal": 0.5, "first": 0.4}})
        assert "brow.sad" in report["incomplete"]["sad"]
        assert report["moved_m"]["pair"].keys() == {DRIVER, INK}
        assert report["moved_m"]["soft"][DRIVER] == pytest.approx(report["moved_m"]["seal"][DRIVER] / 2, abs=2e-7)


def test_expression_constraints_survive_reshaping_and_report_bad_samples() -> None:
    ch = triangle(DRIVER)
    controls = {"turn": {"curves": {"a": {"toward": "b", "amount": 1.2}}}, "still": {}}
    bound = kata.expression_bind(ch, DRIVER, {"iterations": 0, "controls": controls})
    bound = kata.expression_bind(bound, DRIVER, {"iterations": 0, "controls": {"nod": {"offsets": [[0, 0, 1]] * 3}}})
    wider = kata.deform(bound, displacements={DRIVER: np.array([[0, 0, 0], [0.75, 0, 0], [0, 0, 0]])})
    assert wider.part(DRIVER).positions[1, 0] == 1.75
    report = kata.expression_check(wider, {"bad": {"nonexistent": 1}})
    assert report["moved_m"]["turn"][DRIVER] == pytest.approx(1.2 * wider.part(DRIVER).positions[1, 0])
    assert report["reversed"]["turn"][DRIVER] == [[0, 1]]
    assert "still" in report["stationary"]
    assert "bad" in report["missing"]
    with pytest.raises(kata.KataError, match="cycle"):
        kata.expression_bind(ch, DRIVER, {"iterations": 0, "mixes": {"a": {"b": 1}, "b": {"a": 1}}})
    with pytest.raises(kata.KataError, match="no landmark"):
        kata.expression_bind(ch, DRIVER, {"iterations": 0, "controls": {"invalid": {"curves": {"missing": {}}}}})


def test_region_and_layer_bake_into_vrm_targets(tmp_path: Path) -> None:
    ch = humanoid().with_mapping({"bones": BONES, "expressions": {"neutral": []}})
    profile = {"iterations": 0, "controls": {"eye.blink": {"regions": {"scalp": {"move": [0, -0.001, 0]}}}}}
    ch = kata.expression_bind(ch, DRIVER, profile).value
    ch = ch.with_part(INK, kata.Part(ch.part(DRIVER).positions[:3], [[0, 1, 2]]))
    ch = kata.layer_bind(ch, INK, {"driver": DRIVER}).value
    data, _ = kata.export(ch, "vrm1", meta=META)
    path = tmp_path / "expressive.vrm"
    path.write_bytes(data)
    back = kata.load(path)[0]
    assert back.mapping["expressions"] == ch.mapping["expressions"]
    assert kata.expression_check(back)["moved_m"]["eye.blink"][INK] == pytest.approx(0.001, abs=1e-7)


@pytest.mark.local_resource
@pytest.mark.parametrize("base", BASES, ids=lambda base: base["name"])
def test_bind_measure_and_repose_annotated_bases(base: dict[str, Any], tmp_path: Path) -> None:
    ch = kata.annotate(kata.load(base["path"])[0]).value
    region = {"brow.L": {"move": [0, 0.001, 0]}}
    ch = kata.expression_bind(ch, "brow", {"iterations": 0, "controls": {"lift": {"regions": region}}}).value
    ch = kata.layer_bind(ch, INK, liner()).value
    edited = kata.deform(ch, controls={"eye_size": 0.05})
    path = tmp_path / "roundtrip.glb"
    edited.save(path)
    loaded = kata.load(path)[0]
    report = kata.expression_check(loaded)
    assert INK in report["moved_m"]["eye.blink"]
    assert report["moved_m"]["lift"]["brow"] == pytest.approx(0.001, abs=1e-7)
    assert not kata.face_measure(loaded)["unclosed"]
    assert not kata.diff(loaded, kata.expression_bind(loaded, "brow")).changed
    measures = kata.range_guide(loaded, {"profile": "female"})["items"]
    assert measures["face.eye.L.width"]["value"] > 0
    assert measures["body.heads_tall"]["value"] > 0


def test_corrective_uses_transported_native_delta_and_replay_preserves_mixes() -> None:
    ch = kata.layer_bind(face(), INK, liner()).value
    control = {"basis": {"eye.half": 1.5}, "curves": {CURVE: {"offsets": [[0, 0, 0.0002]]}}}
    mixes = {"both": {"mouth.aa": 0.5, "blink": 1}}
    profile = {"iterations": 3, "controls": {"blink": control}, "mixes": mixes}
    c = kata.expression_bind(ch, DRIVER, profile).value
    assert not kata.diff(c, kata.layer_bind(c, INK)).changed
    edited = kata.deform(c, controls={"eye_size": 0.06})
    half = kata.pose(edited, {"name": "native", "expressions": {"eye.half": 1.5}})
    corrected = kata.pose(edited, {"name": "corrected", "expressions": {"blink": 1}})
    delta = mark(corrected.value, CURVE + ".04") - mark(half.value, CURVE + ".04")
    np.testing.assert_allclose(delta, [0, 0, 0.0002], atol=2e-7)


def test_nearest_projects_onto_a_segment_and_area_pass_corrects_an_inversion() -> None:
    mesh = kata.Part(
        np.array([[0, 0, 0], [1, 0, 0], [0.25, 1, 0]]),
        [[0, 1, 2]],
        landmarks={"edge.0": (0, (1, 0, 0)), "edge.1": (0, (0, 1, 0)), "tip": (0, (0, 0, 1))},
        morphs={"rise": kata.Morph([[0, 0, 0.3]] * 3)},
    )
    ch = kata.Character().with_part(DRIVER, mesh)
    onto = {"toward": "edge", "nearest": True, "amount": 1}
    bad = {"offsets": [[0, 0, 0], [0, 0, 0], [0, -1.2, 0]]}
    rotate = {"offsets": [[0, 0, 0], [-2, 0, 0], [-0.5, -2, 0]]}
    controls = {
        "turn": rotate,
        "contact": {"curves": {"tip": onto, "edge": {}}, "basis": {"rise": 1}},
        "bad": bad,
        "fix": {**bad, "min_area_ratio": 0.1},
    }
    ch = kata.expression_bind(ch, DRIVER, {"iterations": 6, "controls": controls}).value
    target = kata.pose(ch, {"name": "touch", "expressions": {"contact": 1}}).part(DRIVER)
    np.testing.assert_allclose(target.positions[2], [0.25, 0, 0.3])
    assert kata.expression_check(ch)["reversed"] == {
        "bad": {DRIVER: [[0, 1]]},
        "contact": {DRIVER: [[0, 1]]},
        "turn": {DRIVER: [[0, 0.5]]},
    }


def test_mix_replacing_a_strip_response_reports_the_lost_binding() -> None:
    model = kata.layer_bind(face(), INK, liner())
    profile = {"iterations": 1, "mixes": {"spark": {"eye.blink": 0.5}}}
    result = kata.expression_bind(model, DRIVER, profile)
    assert result.receipt["losses"]
    assert any(b["part"] == INK and b["morph"] == "response.spark" for b in result.receipt["replaced"])

    adjusted = kata.expression_bind(result, DRIVER, {"iterations": 1, "mixes": {"spark": {"eye.blink": 0.8}}})
    assert "mapping/expressions.spark" in adjusted.receipt.diff.changed
    assert not adjusted.receipt.losses
    assert not adjusted.receipt.get("replaced")
    assert all(b["weight"] == pytest.approx(0.8) for b in adjusted.mapping["expressions"]["spark"])


def test_missing_input_names_the_reader_and_keeps_all_choices_as_data() -> None:
    bound = kata.layer_bind(face(), INK, liner()).value
    ch = bound.without_part(DRIVER)
    mesh = triangle("a").part("a")
    for i in range(40):
        ch = ch.with_part(f"sample_{i}", mesh)
    step = kata.recipe(ch, INK)["steps"][-1]["step"]
    with pytest.raises(kata.KataError) as caught:
        kata.revise(ch, INK, step, {})
    error = caught.value
    assert (error.code, error.target, error.expected) == ("unknown_part", DRIVER, ch.parts())
    assert f"{INK}:{step}" in str(error)
    assert f"no part {DRIVER}" in str(error)
    assert "character.parts()" in str(error)
    assert "sample_39" not in str(error)

    with pytest.raises(kata.KataError, match=r"head\.face"):
        ch.with_part(DRIVER, bound.part(DRIVER)).part("head.facx")
