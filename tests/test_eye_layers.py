from dataclasses import asdict

import numpy as np
import pytest

import kata
from kata import eyes
from tests.synthetic import face

ROLES = ("iris", "pupil", "highlight", "sclera", "lid", "lid_shadow", "lashes", "line")
DESIGN = eyes.Design(glints=(eyes.Glint(), eyes.Glint(0.55, -0.4, 0.04, 0.05)), lower_wing=0.03)
FOLLOWERS = ("sclera", "lid", "lid_shadow", "lashes", "line")


def op_design(design: eyes.Design) -> dict[str, object]:
    fitted = {"contour", "socket_depth", "outer_depth", "blink_arc", "lower_lift", "brow_reveal"}
    return {key: value for key, value in asdict(design).items() if key not in fitted}


@pytest.mark.parametrize("role", ROLES)
def test_the_op_matches_the_python_constructor(role: str) -> None:
    base = face()
    old = eyes.build(base, DESIGN).part(f"eye.{role}")
    new = kata.eye_layers(base, design=op_design(DESIGN)).part(f"eye.{role}")
    assert new.uvs is not None
    assert old.uvs is not None
    assert new.weights is not None
    assert old.weights is not None
    assert new.positions.shape == old.positions.shape
    np.testing.assert_array_equal(new.indices, old.indices)
    np.testing.assert_allclose(new.positions, old.positions, atol=1e-6)
    np.testing.assert_allclose(new.uvs, old.uvs, atol=1e-6)
    np.testing.assert_array_equal(new.joints, old.joints)
    np.testing.assert_allclose(new.weights, old.weights, atol=1e-6)
    assert new.regions.keys() == old.regions.keys()
    assert new.material == old.material
    for name in new.morphs:
        np.testing.assert_allclose(new.morphs[name].positions, old.morphs[name].positions, atol=1e-6)
    if role in FOLLOWERS:
        assert set(new.morphs) == set(old.morphs)


def test_a_revised_design_keeps_a_hand_edit_on_the_layer() -> None:
    edit = kata.eye_layers(face(), groups=["ink"])
    ink = edit.part("eye.lashes")
    nudged = edit.with_part("eye.lashes", ink.replace(positions=ink.positions + 0.0001))
    names = [row["step"] for row in kata.recipe(nudged, "eye.lashes")["steps"]]
    assert len(names) == 2
    assert kata.recipe(nudged, "eye.lashes")["steps"][0]["reads"] == ["head.face"]
    revised = kata.revise(nudged, "eye.lashes", names[0], {"design": {"liner": 0.05}})
    plain = kata.eye_layers(face(), groups=["ink"], design={"liner": 0.05}).part("eye.lashes")
    # An edit moves in each point's local frame, so the length of its offset is what survives a changed shape.
    offset = np.linalg.norm(revised.part("eye.lashes").positions - plain.positions, axis=1)
    np.testing.assert_allclose(offset, 0.0001 * np.sqrt(3), rtol=0.02)


def test_a_group_leaves_the_other_layers_alone() -> None:
    base = kata.eye_layers(face())
    optics = kata.eye_layers(base, groups=["optics"], design={"glints": []})
    assert "eye.highlight" not in optics.parts()
    np.testing.assert_array_equal(optics.part("eye.lid").positions, base.part("eye.lid").positions)


def test_bad_input_is_named() -> None:
    with pytest.raises(ValueError, match="iris_width"):
        kata.eye_layers(face(), design={"iris_width": -1})
    base = face()
    head = base.part("head.face")
    marks = {k: v for k, v in head.landmarks.items() if k != "eye.L.outer"}
    with pytest.raises(ValueError, match=r"eye\.L\.outer"):
        kata.eye_layers(base.with_part("head.face", head.replace(landmarks=marks)))
