import numpy as np

import kata
from tests.synthetic import face

FIELD = "_KATA_SHADING_NORMAL"


def shaded(c: kata.Character, **settings: float) -> kata.Part:
    return kata.shading_normals(c, "head.face", settings=settings or None).value.part("head.face")


def test_field_is_unit_and_leaves_geometry_and_picking_normals() -> None:
    c = face()
    before = c.part("head.face")
    after = shaded(c)
    np.testing.assert_array_equal(after.positions, before.positions)
    np.testing.assert_array_equal(after.normals, before.normals)
    np.testing.assert_allclose(np.linalg.norm(after.attributes[FIELD], axis=1), 1, atol=1e-6)


def test_settings_reshape_the_field_and_replay_with_the_step() -> None:
    c = face()
    flat = shaded(c, roundness=0.0, nose=0.0, orbit=0.0, detail=0.0)
    full = shaded(c)
    assert not np.allclose(flat.attributes[FIELD], full.attributes[FIELD])
    step = full.recipe[-1]
    assert step["op"] == "shading_normals"
    assert step["params"] == {"path": "head.face", "face": "head.face", "settings": None}
    again = kata.revise(
        kata.shading_normals(c, "head.face").value,
        "head.face",
        "shading_normals#1",
        {"settings": {"roundness": 0.0, "nose": 0.0, "orbit": 0.0, "detail": 0.0}},
    )
    np.testing.assert_allclose(again.part("head.face").attributes[FIELD], flat.attributes[FIELD], atol=1e-6)
