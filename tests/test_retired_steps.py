"""Files saved with steps from functions Kata no longer has."""

from pathlib import Path

import numpy as np
import pytest

import kata
from tests.synthetic import triangle

SKIN = "body.skin"
RETIRED = ("param_generate", "param_fit", "param_tune", "eyes.build", "attach", "follow", "body", "body_surface")


def saved(op: str, file: Path) -> None:
    """Retired step under a deform, with a second part bound to the skin."""
    character = triangle(SKIN)
    skin = character.part(SKIN).replace(recipe={"op": op, "params": {"width": 0.5}})
    character = character.with_part(SKIN, skin).with_part("mark", skin.replace(recipe=None))
    character = kata.layer_bind(character, "mark", {"driver": SKIN}).value
    kata.deform(character, displacements={SKIN: [[0, 0, 0.25]] * 3}).value.save(file)


@pytest.mark.parametrize("op", RETIRED)
def test_a_retired_step_is_reported_and_the_rest_keeps_working(op: str, tmp_path: Path) -> None:
    file = tmp_path / "saved.glb"
    saved(op, file)
    character, _ = kata.load(file)
    skin = character.part(SKIN)
    first, second = kata.recipe(character, SKIN)["steps"]
    assert first["step"] == f"{op}#0"
    assert not first["replayable"]
    assert "Kata has no function of that name" in first["blocked"]
    assert second["replayable"]

    plan = kata.revise(character, SKIN, first["step"], {"width": 1}, dry_run=True)
    assert any(first["blocked"] in conflict for conflict in plan.receipt["impact"]["conflicts"])
    with pytest.raises(kata.KataError, match="cannot run again"):
        kata.revise(character, SKIN, first["step"], {"width": 1})

    lower = kata.revise(character, SKIN, second["step"], {"displacements": {SKIN: [[0, 0, 0.125]] * 3}})
    np.testing.assert_allclose(lower.part(SKIN).positions, skin.positions - np.array([0, 0, 0.125]))
    np.testing.assert_allclose(lower.part("mark").positions, lower.part(SKIN).positions, atol=1e-7)

    moved = character.with_part(SKIN, skin.replace(positions=skin.positions + np.array([0, 0, 0.5])))
    raised = kata.sculpt(moved, SKIN, "lift", {"grab": [0, 0, 0.5]}, {})
    np.testing.assert_allclose(raised.part(SKIN).positions, skin.positions + np.array([0, 0, 1]))
    raised.save(file)
    again, _ = kata.load(file)
    np.testing.assert_array_equal(again.part(SKIN).positions, raised.part(SKIN).positions)
    assert kata.recipe(again, SKIN)["steps"][0]["op"] == f"{op}@1"

    picture = kata.render(again, [0, 0], size=(32, 32))
    assert set(picture.parts) == {SKIN, "mark"}
    assert kata.explain(picture, behind=0)["groups"]
    (tmp_path / "out.glb").write_bytes(kata.export(again, "gltf")[0])
    np.testing.assert_array_equal(kata.load(tmp_path / "out.glb")[0].part(SKIN).positions, again.part(SKIN).positions)
