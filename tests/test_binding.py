from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.synthetic import face
from tests.test_param import template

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
        source = edit.part(INK).source
        assert source is not None
        assert source["op"] == "layer_bind"
        assert not kata.diff(edit, kata.layer_bind(edit, INK)).changed
        for weight in (0, 0.5, 1):
            pose = kata.pose(edit, {"name": "mix", "expressions": {"eye.blink": weight, "spark": 0.5}})
            delta = pose.part(INK).positions[4] - mark(pose, CURVE + ".04")
            np.testing.assert_allclose(delta, [0, 0.0015, 0.0003], atol=2e-7)


def test_surface_binding_survives_param_tune_and_detects_cycles(tmp_path: Path) -> None:
    file = template(tmp_path, "head")
    ch = kata.param_generate(file).value
    ch = ch.with_part("glint", ch.part("eye.iris"))
    bound = kata.layer_bind(ch, "glint", {"driver": DRIVER})
    source = bound.part("glint").source
    assert source is not None
    assert len(source["params"]["layer"]["anchors"]) == 3
    edit = kata.param_tune(bound, file, {"depth": 0.01})
    np.testing.assert_allclose(edit.part("glint").positions, ch.part("glint").positions + np.array([0, 0, 0.01]))
    with pytest.raises(kata.KataError, match="cycle"):
        kata.layer_bind(bound, DRIVER, {"driver": "glint"})
    with pytest.raises(kata.KataError, match="no marks"):
        kata.layer_bind(ch, "glint", liner())
