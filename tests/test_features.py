import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import PNG_MAGIC, unchanged
from tests.synthetic import face, triangle
from tests.test_face import BASES

INK = Path(__file__).parents[1] / "examples/features/ink.json"
SKIN = "head.face"
IRIS = "eye.iris"


def test_recipe_measures_the_applied_edit_and_keeps_the_pieces_live(tmp_path: Path) -> None:
    base = face()
    key = "face.eye.L.opening"
    guide = {"bands": {key: {"best": [0, 0.001], "unit": "m", "source": "synthetic"}}}
    recipe = json.loads(INK.read_text())
    styled, receipt = kata.feature_recipe(base, recipe, guide=guide)
    assert receipt.op == "feature_recipe"
    assert receipt["ranges"] == kata.range_guide(styled, guide)
    assert key in receipt["ranges"]["outside"]
    before, after = receipt.measures[key]
    assert before == kata.range_guide(base)["items"][key]["value"]
    assert after > before
    assert receipt["steps"][0]["folds"]["factor"] == 1
    assert receipt["steps"][0]["solver_residual_m"][SKIN] < 1e-7
    assert not base.images
    assert unchanged(kata.diff(styled, kata.feature_recipe(base, recipe)))
    out = tmp_path / "face.glb"
    styled.save(out)
    loaded = kata.load(out)[0]
    assert unchanged(kata.diff(loaded, styled))
    tuned = kata.deform(loaded, controls={"eye_size": 0.04})
    assert unchanged(kata.diff(tuned, kata.expression_bind(tuned, "brow")))
    assert unchanged(kata.diff(tuned, kata.layer_bind(tuned, "ink.L")))
    assert not kata.face_measure(tuned)["unclosed"]
    motion = kata.expression_check(tuned)["moved_m"]["curious"]
    assert motion["brow"] == pytest.approx(0.001, abs=1e-7)
    assert motion["ink.L"] > 0
    np.testing.assert_array_equal(tuned.part(SKIN).uvs, loaded.part(SKIN).uvs)


def test_repainting_a_saved_pupil_leaves_everything_else_alone(tmp_path: Path) -> None:
    styled = kata.feature_recipe(face(), json.loads(INK.read_text()))
    path = tmp_path / "iris.glb"
    styled.save(path)
    loaded = kata.load(path)[0]
    source = kata.recipe(loaded, IRIS)["steps"][-1]
    assert source["op"] == "feature_recipe@1"
    paint = source["params"]["paint"]
    assert unchanged(kata.diff(loaded, kata.feature_recipe(loaded, {"paint": {IRIS: paint}})))
    paint["irises"][0]["power"] = 1
    changed = kata.feature_recipe(loaded, {"paint": {IRIS: paint}})
    assert changed.materials == loaded.materials
    assert changed.images["feature.eye.iris"][1].startswith(PNG_MAGIC)
    assert [k for k, image in changed.images.items() if loaded.images[k] != image] == ["feature.eye.iris"]
    assert not changed.receipt.measures
    np.testing.assert_array_equal(loaded.part(IRIS).positions, changed.part(IRIS).positions)
    shared = loaded.with_part("copy", loaded.part(IRIS))
    isolated = kata.feature_recipe(shared, {"paint": {IRIS: paint}})
    assert isolated.part("copy").material == loaded.part(IRIS).material
    assert isolated.part(IRIS).material != isolated.part("copy").material
    assert isolated.images["feature.eye.iris"] == loaded.images["feature.eye.iris"]


def test_bad_recipe_identifies_the_missing_anchor_or_dependency() -> None:
    paint = json.loads(INK.read_text())["paint"][IRIS]
    paint["irises"][0]["regions"] = ["missing"]
    with pytest.raises(kata.KataError, match=r"eye\.iris: no iris region missing"):
        kata.feature_recipe(face(), {"paint": {IRIS: paint}})
    with pytest.raises(kata.KataError, match="cycle"):
        kata.feature_recipe(face(), {"layers": {"a": {"driver": "b"}, "b": {"driver": "a"}}})


def test_paint_and_layer_sources_survive_reshaping() -> None:
    base = triangle(SKIN)
    paint = {
        "size": [16, 16],
        "base": [0, 0, 0, 0],
        "strokes": [{"name": "dot", "curves": ["a"], "points": [[0, 0, 0.1]], "color": [255, 255, 255, 255]}],
    }
    source = {"driver": SKIN}
    base = base.with_part("mark", base.part(SKIN))
    edit = kata.feature_recipe(base, {"paint": {SKIN: paint, "mark": paint}, "layers": {"mark": source}})
    tuned = kata.deform(edit, displacements={SKIN: [[0, 0, 0.01]] * 3})
    np.testing.assert_allclose(
        tuned.part(SKIN).positions, base.part(SKIN).positions + np.array([0, 0, 0.01]), atol=1e-7
    )
    assert unchanged(kata.diff(tuned, kata.layer_bind(tuned, "mark")))
    assert tuned.images == edit.images
    layer = tuned.part("mark").recipe
    assert layer is not None
    assert layer["params"]["paint"]["strokes"][0]["name"] == "dot"
    np.testing.assert_allclose(tuned.part("mark").positions, tuned.part(SKIN).positions, atol=1e-7)


def test_cli_uses_the_same_recipe_and_guide(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    base = face()
    base.save(tmp_path / "base.glb")
    result = cli_json(
        "feature", "recipe", "base.glb", "styled.glb", f"--recipe={INK}", '--guide={"name":"sample"}', cwd=tmp_path
    )
    edit = kata.feature_recipe(base, json.loads(INK.read_text()), guide={"name": "sample"})
    assert result == edit.receipt.to_dict()
    assert unchanged(kata.diff(kata.load(tmp_path / "styled.glb")[0], edit))


@pytest.mark.local_resource
@pytest.mark.parametrize("base", BASES, ids=lambda base: base["name"])
def test_recipe_on_annotated_bases(base: dict[str, Any], tmp_path: Path) -> None:
    ch = kata.annotate(kata.load(base["path"])[0])
    styled = kata.feature_recipe(ch, json.loads(INK.read_text()))
    file = tmp_path / "styled.glb"
    styled.save(file)
    loaded = kata.load(file)[0]
    assert unchanged(kata.diff(loaded, styled))
    assert not kata.face_measure(loaded)["unclosed"]
    assert "ink.L" in kata.expression_check(loaded)["moved_m"]["eye.blink"]
