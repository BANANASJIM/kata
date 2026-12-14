import json
import os
import runpy
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata


def template(tmp_path: Path, kind: str = "body") -> Path:
    driver = "head.face" if kind == "head" else "body.skin"
    control = {"region": "skin", "kind": "section", "unit": "m", "range": [-1, 1], "default": 0.25, "penalty_m": 1e-5}
    params = {
        "kind": kind,
        "controls": {"width": control, "depth": {**control, "default": 0}},
        "measures": {"span_m": {"span": [{"landmark": [driver, key]} for key in ("a", "b")]}},
        "radius_m": 1,
        "steps": 3,
        "eye_layers": {"eye.iris": "iris"} if kind == "head" else {},
    }
    part = kata.Part(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        [[0, 1, 2]],
        landmarks={"a": (0, (1, 0, 0)), "b": (0, (0, 1, 0))},
        morphs={
            "param.width": kata.Morph([[0, 0, 0], [1, 0, 0], [0, 0, 0]]),
            "param.depth": kata.Morph([[0, 0, 1]] * 3),
            "param.D": kata.Morph(np.array([[0, 0, 0], [0, 0, 0], [0, 0.125, 0]])),
            "blink": kata.Morph([[0, -0.01, 0]] * 3),
        },
        recipe={"op": "param_template", "params": params},
    )
    tree = kata.Character().with_part(driver, part)
    if kind == "head":
        iris = kata.Part(
            [[0.1, 0.1, 0.1], [0.4, 0.1, 0.1], [0.1, 0.4, 0.1]],
            [[0, 1, 2]],
            morphs={"param.depth": kata.Morph([[0, 0, 0], [0, 0, 1], [0, 0, 1]])},
        )
        tree = tree.with_part("eye.iris", iris)
    file = tmp_path / f"{kind}.glb"
    tree.save(file)
    return file


def test_absolute_relative_and_detail_survive_native_round_trip(tmp_path: Path) -> None:
    file = template(tmp_path)
    spec = kata.param_spec(file)
    assert spec["params"] == {"width": 0.25, "depth": 0}
    assert spec["controls"]["width"]["unit"] == "m"
    assert spec["controls"]["width"]["changes"] == ["body.skin"]
    assert spec["controls"]["width"]["type"] == "number"
    assert spec["controls"]["width"]["range"] == [-1, 1]
    edit = kata.param_generate(file, {"width": 0.75})
    assert edit.receipt.op == "param_generate"
    assert edit.receipt.defaults == ["depth: 0"]
    assert edit.receipt.measures["span_m"] == [1, 1.5]
    assert "body.skin/positions" in edit.receipt.diff.created
    part = edit.part("body.skin")
    assert list(part.morphs) == ["blink"]
    np.testing.assert_array_equal(part.positions, [[0, 0, 0], [1.5, 0, 0], [0, 1.125, 0]])
    clean = kata.param_generate(file, detail=False)
    assert clean.receipt.losses
    assert clean.part("body.skin").positions[2, 1] == 1
    path = tmp_path / "saved.glb"
    edit.save(path)
    again, _ = kata.load(path)
    tuned = kata.param_tune(again, file, {"depth": 0.5}, delta={"depth": 0.25, "width": 0.5})
    assert kata.param_spec(file, tuned)["params"] == {"width": 1.25, "depth": 0.75}
    assert tuned.receipt.warnings[0].startswith("width")
    assert tuned.receipt.measures["span_m"] == [1.5, 2]
    np.testing.assert_array_equal(tuned.part("body.skin").positions, [[0, 0, 0.75], [2, 0, 0.75], [0, 1.125, 0.75]])
    np.testing.assert_array_equal(tuned.part("body.skin").morphs["blink"].positions, part.morphs["blink"].positions)
    assert kata.param_spec(file, edit)["params"]["width"] == 0.75


def test_external_template_recovery_survives_reload_and_retains_detail(tmp_path: Path) -> None:
    file = template(tmp_path)
    key = kata.param_spec(file)["template"]
    base = kata.param_generate(file)
    shaped = [base, kata.param_tune(base, file, {"width": 0.5}), kata.param_fit(base, file)]
    for shape in shaped:
        saved = tmp_path / "shape.glb"
        shape.save(saved)
        loaded = kata.load(saved)[0]
        [row] = kata.recipe(loaded, "body.skin")["steps"]
        assert not row["replayable"]
        assert shape.receipt["template"] == key
        assert key in row["blocked"]
        assert shape.receipt["recovery"] in row["blocked"]
        assert f"kata.{shape.receipt.op}(" in row["blocked"]
        assert "residual D" in row["blocked"]
        assert str(file) not in json.dumps(row)
        patch = {"params": {"width": 0.75}}
        plan = kata.revise(loaded, "body.skin", row["step"], patch, dry_run=True)
        assert any(key in message and "param_tune" in message for message in plan.receipt["impact"]["conflicts"])
        assert plan.receipt["next"] == {"op": "recipe", "inputs": ["original"], "args": {"path": "body.skin"}}
        assert key in plan.receipt["scope"]["blocked"]["body.skin:" + row["step"]]
        for change in (patch, {}):
            with pytest.raises(kata.KataError, match="param_tune"):
                kata.revise(loaded, "body.skin", row["step"], change, dry_run="exact")
        next_step = shape.receipt["next"]
        assert next_step["op"] == "param_tune"
        assert next_step["inputs"] == ["candidate"]
        assert next_step == shape.receipt.to_dict()["next"]
        tuned = kata.param_tune(loaded, **(next_step["args"] | patch))
        np.testing.assert_array_equal(tuned.part("body.skin").positions, [[0, 0, 0], [1.5, 0, 0], [0, 1.125, 0]])


@pytest.mark.parametrize("operation", ["param_tune", "param_fit"])
def test_kept_param_shape_excludes_later_sculpt_on_replay(tmp_path: Path, operation: str) -> None:
    file = template(tmp_path)
    base = kata.param_generate(file)
    skin = base.part("body.skin")
    hand = base.with_part("body.skin", skin.replace(positions=skin.positions + np.array([0, 0, 0.125])))
    sculpted = kata.sculpt(hand, "body.skin", "lift", {"grab": [0, 0, 0.25]}, {})
    shape = (
        kata.param_tune(sculpted, file, {"width": 0.75})
        if operation == "param_tune"
        else kata.param_fit(sculpted, file)
    )
    saved = tmp_path / "shaped.glb"
    shape.save(saved)
    loaded = kata.load(saved)[0]
    steps = kata.recipe(loaded, "body.skin")["steps"]
    assert steps[2]["kept"]
    assert not steps[2]["replayable"]
    revised = kata.revise(loaded, "body.skin", steps[1]["step"], {})
    report = revised.receipt["replay"]
    key = f"body.skin:{operation}#2"
    assert report["masked"] == {key: ["body.skin:edit#1"]}
    reason = report["notes"][key]["blocked"]
    assert "kept but not replayable" in reason
    assert "kata.param_tune" in reason
    np.testing.assert_array_equal(revised.part("body.skin").positions, shape.part("body.skin").positions)


def test_fit_recovers_parameters_and_transports_independent_sculpt(tmp_path: Path) -> None:
    file = template(tmp_path)
    part = kata.Part([[0, 0, 0.5], [1.25, 0, 0.5], [0, 1.5, 0.5]], [[0, 1, 2]])
    target = kata.Character().with_part("body.skin", part).with_part("hair", part)
    fit = kata.param_fit(target, file)
    assert fit.receipt.diff.changed == ["body.skin/recipe"]
    assert fit.receipt.diff.created == ["body.skin/landmarks.a", "body.skin/landmarks.b"]
    assert fit.receipt.measures["span_m"] == [1.25, 1.25]
    assert fit.receipt["params"] == pytest.approx({"width": 0.5, "depth": 0.5})
    assert fit.receipt.measures["fit_rms_m"] == pytest.approx([0.5 / np.sqrt(3), 0])
    clean = kata.param_fit(target, file, detail=False)
    assert clean.receipt.losses
    assert clean.part("body.skin").positions[2, 1] == 1
    tuned = kata.param_tune(fit, file, delta={"depth": 0.25})
    np.testing.assert_array_equal(tuned.part("body.skin").positions, part.positions + np.array([0, 0, 0.25]))
    np.testing.assert_array_equal(tuned.part("hair").positions, part.positions)
    skin = fit.part("body.skin")
    shaded = fit.with_material("m", {"doubleSided": True})
    shaded = shaded.with_part("body.skin", skin.replace(material="m"))
    assert shaded.part("body.skin").recipe == skin.recipe
    assert kata.param_tune(shaded, file, delta={"depth": 0.25}).part("body.skin").material == "m"
    sculpted = fit.with_part("body.skin", skin.replace(positions=skin.positions + 1))
    assert [step["op"] for step in sculpted.part("body.skin").recipe] == ["agent", "param_fit", "edit"]
    retuned = kata.param_tune(sculpted, file, delta={"depth": 0.25})
    np.testing.assert_array_equal(retuned.part("body.skin").positions, tuned.part("body.skin").positions + 1)


def test_remeshed_target_keeps_its_barycentric_coordinates(tmp_path: Path) -> None:
    file = template(tmp_path)
    part = kata.Part([[0, 0, 0.25], [1, 0, 0.25], [0, 1, 0.25], [0.5, 0.5, 0.25]], [[0, 1, 3], [0, 3, 2]])
    fit = kata.param_fit(kata.Character().with_part("body.skin", part), file)
    assert fit.receipt.extras["fit"]["correspondence"] == "surface"
    assert fit.receipt.extras["params"]["depth"] == pytest.approx(0.25)
    fit.save(tmp_path / "out.glb")
    tuned = kata.param_tune(kata.load(tmp_path / "out.glb")[0], file, delta={"width": 0.5})
    np.testing.assert_array_equal(tuned.part("body.skin").positions, part.positions * [1.5, 1, 1])
    np.testing.assert_array_equal(tuned.part("body.skin").indices, part.indices)


def test_eye_check_reports_face_pairs_missing_coverage_and_backtracking(tmp_path: Path) -> None:
    file = template(tmp_path, "head")
    head = kata.param_generate(file)
    assert head.receipt.extras["eyes"]["status"] == "pass"
    missing = kata.param_check(head.without_part("eye.iris"), file)
    assert (missing["status"], missing["missing"]) == ("unknown", ["eye.iris"])
    iris = head.part("eye.iris")
    offsets = np.zeros_like(iris.positions)
    offsets[0, 2] = -0.2
    bad = head.with_part("eye.iris", iris.replace(positions=iris.positions + offsets))
    report = kata.param_check(bad, file)
    assert report["status"] == "fail"
    assert report["crossings"] == [{"a": "eye.iris", "b": "head.face", "faces": [[0, 0]]}]
    assert kata.param_fit(bad, file).receipt.extras["eyes"] == report
    target = head.with_part(
        "head.face", head.part("head.face").replace(positions=head.part("head.face").positions + np.array([0, 0, 0.18]))
    )
    clean = kata.param_fit(target, file, detail=False)
    assert clean.receipt.extras["detail"]
    assert clean.receipt.extras["fit"]["rejected_eyes"]["status"] == "fail"
    assert clean.receipt.losses
    fit = kata.param_fit(head, file)
    tuned = kata.param_tune(fit, file, {"depth": 0.18})
    assert tuned.receipt.losses
    assert 0 < tuned.receipt.extras["params"]["depth"] < 0.1
    assert kata.param_check(tuned, file)["status"] == "pass"


def test_bad_control_and_stale_source_give_kata_errors(tmp_path: Path, sample_glb: Path) -> None:
    file = template(tmp_path)
    with pytest.raises(kata.KataError) as missing:
        kata.param_spec(tmp_path / "missing.glb")
    assert missing.value.code == "io"
    with pytest.raises(kata.KataError, match="param_template"):
        kata.param_spec(sample_glb)
    with pytest.raises(kata.KataError) as caught:
        kata.param_generate(file, {"widt": 2})
    assert caught.value.code == "unknown_name"
    assert caught.value.target == "widt"
    assert "width" in caught.value.expected
    with pytest.raises(kata.KataError):
        kata.param_generate(file, {"width": np.nan})
    with pytest.raises(kata.KataError, match="param_fit"):
        kata.param_tune(kata.load(file)[0], file, {"depth": 1})
    with pytest.raises(kata.KataError) as absent:
        kata.param_fit(kata.Character(), file)
    assert absent.value.code == "unknown_part"
    shape = kata.param_generate(file)
    original = kata.load(file)[0]
    part = original.part("body.skin")
    changed = part.replace(positions=part.positions * 2, recipe=part.recipe)
    modified = kata.Character().with_part("body.skin", changed)
    modified.save(file)
    with pytest.raises(kata.KataError, match="needs template"):
        kata.param_tune(shape, file, {"depth": 1})


def test_cli_and_python_use_the_same_shape_state(binary: Path, tmp_path: Path) -> None:
    file = template(tmp_path)
    out = tmp_path / "generated.glb"
    result = subprocess.run(  # noqa: S603
        [binary, "param", "generate", file, out, '--params={"width":0.5}', "--detail=false"],
        capture_output=True,
        text=True,
        check=True,
    )
    spec = kata.param_spec(file, kata.load(out)[0])
    assert json.loads(result.stdout)["params"] == spec["params"]
    assert not spec["detail"]


@pytest.mark.local_resource
def test_head_v2_basis_and_fitted_eye_layers() -> None:
    root = Path(os.environ["KATA_PARAM"])
    archive = root.parent / "paramhead-v2"
    path = root / "head.glb"
    defaults = json.loads((archive / "defaults.json").read_text())
    skin = "head.face"
    with np.load(archive / "basis.npz") as data:
        keys = data["keys"].tolist()
        params = defaults["default"]["params"]
        edits = {k: defaults["params"][k][-1] for k in ("jaw.width", "nose.height", "eye.opening")}
        generated = kata.param_generate(path, edits)
        assert not generated.receipt.losses
        assert generated.receipt.extras["eyes"]["status"] == "pass"
        theta = np.array([(params | edits)[k] for k in keys])
        expected = data["V"] + data["J"] @ theta
        neutral = kata.load(archive / "models/neutral.glb")[0].part("neutral.skin_0")
        rest = data["V"] + data["J"] @ np.array([params[k] for k in keys])
        scale = np.ptp(neutral.positions[:, 1]) / np.ptp(rest[:, 1])
        np.testing.assert_array_equal(generated.part(skin).indices, data["F"])
        np.testing.assert_allclose(generated.part(skin).positions, expected * scale, atol=3e-8, rtol=0)
        fitted = kata.param_fit(generated, path)
        assert fitted.receipt.extras["fit"]["rms_m"] < 1e-6
    path = root / "head-60.glb"
    detailed = kata.param_generate(path)
    reference = kata.load(archive / "models/Diluc/D.glb")[0].part("D.skin_0")
    np.testing.assert_allclose(detailed.part(skin).positions, reference.positions, atol=3e-8, rtol=0)
    for detail in (False, True):
        fit = kata.param_fit(detailed, path, detail=detail)
        tuned = kata.param_tune(fit, path, delta={"eye.opening": 0.01})
        assert not tuned.receipt.losses
        assert fit.receipt.extras["eyes"]["status"] == tuned.receipt.extras["eyes"]["status"] == "pass"


@pytest.mark.local_resource
def test_standard_head_sweep_keeps_eye_layers_separate() -> None:
    path = Path(os.environ["KATA_PARAM"]) / "head-standard.glb"
    spec = kata.param_spec(path)
    head = kata.param_generate(path)
    for key, control in spec["controls"].items():
        for endpoint in control["range"]:
            edit = kata.param_tune(head, path, {key: endpoint})
            assert edit.receipt.extras["eyes"]["status"] == "pass"
            if edit.receipt.losses:
                assert edit.receipt.extras["requested"][key] == endpoint
            else:
                assert edit.receipt.extras["params"][key] == endpoint


@pytest.mark.local_resource
def test_body_numpy_runtime_parity() -> None:
    root = Path(os.environ["KATA_PARAM"])
    archive = root.parent / "parambody"
    runtime = runpy.run_path(str(archive / "method/runtime.py"))["Body"]
    with np.load(archive / "template/frames.npz") as frames:
        for name in ["template", *frames["keys"].tolist()]:
            model = runtime(name)
            path = root / ("body.glb" if name == "template" else f"body-{name}.glb")
            for detail in (False, True) if model.delta is not None else (False,):
                body = kata.param_generate(path, detail=detail)
                changes = {"clavicle": 0.04, "biceps": 0.01}
                edits = {key: model.theta[model.keys.index(key)] + value for key, value in changes.items()}
                tuned = kata.param_tune(body, path, delta=changes)
                part = tuned.part("body.skin")
                np.testing.assert_array_equal(part.indices, model.faces)
                np.testing.assert_allclose(part.positions, model.positions(edits, detail), atol=3e-7, rtol=0)


@pytest.mark.local_resource
@pytest.mark.parametrize("base", ["Belle", "Cerydra"])
def test_fit_and_tune_rigged_v2_base(base: str) -> None:
    root = Path(os.environ["KATA_PARAM"])
    target = kata.load(next((root.parent / "bases/v2").glob(f"*-{base}/base.glb")))[0]
    path = root / f"body-{base.lower()}.glb"
    fit = kata.param_fit(target, path)
    assert fit.receipt.diff.changed == ["body.skin/recipe"]
    assert fit.receipt.extras["fit"]["correspondence"] == ("vertex" if base == "Belle" else "surface")
    assert fit.receipt.measures["fit_rms_m"][1] == 0
    assert "biceps_m" in fit.receipt.measures
    assert "clavicle.L" in fit.part("body.skin").landmarks
    edit = kata.param_tune(fit, path, delta={"biceps": 0.2})
    assert set(edit.receipt.diff.changed) == {"body.skin/positions", "body.skin/normals", "body.skin/recipe"}
    part = edit.part("body.skin")
    assert len(kata.intersecting_faces(part.positions, part.indices)["crossing"]) == 0


def test_param_and_deform_compose_in_either_order(tmp_path: Path) -> None:
    file = template(tmp_path)
    shaped = kata.param_generate(file, {"width": 0.75})

    def lift(at: list[float]) -> dict[str, Any]:
        return {"terms": [{"at": {"point": at}, "extent": 0.5, "falloff": [0.2, 1], "move": [0, 0, 0.1]}]}

    refined, receipt = kata.deform(shaped, lift([1.5, 0, 0]))
    assert receipt["moved"]["body.skin"]["max"] == pytest.approx(0.1)
    tuned = kata.param_tune(refined, file, delta={"width": 0.5})
    assert kata.param_spec(file, tuned)["params"]["width"] == 1.25
    assert tuned.receipt.measures["span_m"] == pytest.approx([np.hypot(1.5, 0.1), np.hypot(2, 0.1)])
    skin = tuned.part("body.skin")
    widened = refined.part("body.skin").positions.copy()
    widened[1, 0] += 0.5
    np.testing.assert_allclose(skin.positions, widened)
    steps = kata.recipe(tuned, "body.skin")["steps"]
    assert [row["op"].split("@")[0] for row in steps] == ["param_generate", "deform", "param_tune"]
    again = kata.param_tune(kata.deform(tuned, lift([0, 0, 0])).value, file, delta={"width": -0.5})
    assert kata.recipe(again, "body.skin")["steps"][:-2] == steps


def test_pose_guard_checks_intermediates_and_backtracks_on_expressions(tmp_path: Path) -> None:
    file = template(tmp_path, "head")
    tree = kata.load(file)[0]
    iris = tree.part("eye.iris")
    tree.with_part(
        "eye.iris",
        iris.replace(morphs={**iris.morphs, "gaze": kata.Morph(np.array([[0, 0, -0.08], [0, 0, 0], [0, 0, 0]]))}),
    ).save(file)
    poses = [{"name": str(w), "morphs": [{"part": "eye.iris", "morph": "gaze", "weight": w}]} for w in (0.5, 1)]
    head = kata.param_generate(file)
    unsafe = kata.param_tune(head, file, {"depth": 0.04})
    assert kata.param_check(unsafe, file)["status"] == "pass"
    report = kata.param_check(unsafe, file, poses=poses)
    assert report["sampled"] == ["0.5", "1"]
    assert [c["pose"] for c in report["crossings"]] == ["1"]
    tuned = kata.param_tune(head, file, {"depth": 0.04}, poses=poses)
    assert tuned.receipt.losses
    assert tuned.receipt["next"]["args"]["poses"] == poses
    assert tuned.receipt["next"]["args"]["params"] == tuned.receipt["params"]
    assert 0 < tuned.receipt["params"]["depth"] < 0.04
    layers = {"head.face": "face", "eye.iris": "iris"}
    assert kata.layer_check(tuned, layers, poses=poses)["status"] == "pass"
    unknown = kata.layer_check(tuned, layers, poses=[{"name": "gaze", "expressions": {"absent": 1}}])
    assert unknown["skipped"]
    assert unknown["status"] == "unknown"
