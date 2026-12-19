import json
from pathlib import Path

import numpy as np
import pytest
from examples import eyes

from kata import legacy as kata
from kata.kernels import native
from tests.legacy.synthetic import eye_design, head_design

pytestmark = pytest.mark.gpu


def test_eye_shade_is_explicit_for_new_optics_only() -> None:
    head = kata.head_surface(kata.Character(), "head.face", design=head_design())
    built = kata.eye_layers(head, design=eye_design())
    example = eyes.build(json.loads(Path(eyes.__file__).with_suffix(".json").read_text()))
    neutral = json.loads(Path("assets/eyes.json").read_text())["optic_shade"]
    for c in (built, example):
        for slot in ("eyes.lid", "eyes.iris", "eyes.pupil", "eyes.sclera", "eyes.cornea"):
            assert c.materials[slot]["toon"]["channels"]["shade"]["baseTint"] == neutral

    old = built.materials["eyes.iris"]
    del old["toon"]["channels"]["shade"]
    original = built.with_material("eyes.iris", old)
    assert kata.eye_layers(original).materials["eyes.iris"] == old
    authored = built.materials["eyes.iris"]
    authored["toon"]["channels"]["shade"]["baseTint"] = [0.5, 0.75, 1.0]
    painted = kata.eye_layers(head.with_material("paint", authored), materials={"iris": "paint"}, design=eye_design())
    assert painted.materials["eyes.iris"] == authored


@pytest.mark.parametrize("moving", [False, True])
def test_face_measure_reads_iris_travel_from_the_posed_landmarks(*, moving: bool) -> None:
    head = kata.head_surface(kata.Character(), "head.face", design=head_design())
    built = kata.eye_layers(head, design={"anatomy": None} if moving else eye_design())
    assert "iris_travel" not in kata.face_measure(head)["eyes"]["L"]
    report = kata.face_measure(built)["eyes"]
    iris = built.part("eye.iris")
    neutral = kata.evaluate(built)["eye.iris"]
    angle = report["L"]["iris_travel"]["degrees"]
    assert angle > 0
    for name, yaw, pitch in (("left", angle, 0), ("right", -angle, 0), ("up", 0, angle), ("down", 0, -angle)):
        pos = kata.evaluate(kata.pose(built, kata.eye_gaze(built, yaw=yaw, pitch=pitch)))["eye.iris"]
        for side in "LR":
            tri, bary = iris.landmarks[f"eye.{side}.iris.center"]
            delta = np.asarray(bary) @ (pos - neutral)[iris.indices[tri]]
            travel = report[side]["iris_travel"][name]
            np.testing.assert_allclose(travel, delta / report[side]["width_m"], atol=1e-6)


@pytest.mark.parametrize(
    "patch",
    [
        pytest.param({"anatomy": {"pivot": [0.0, 0.0, -0.45]}}, id="rim"),
        pytest.param(
            {"anatomy": {"pivot": [-0.03, 0.05, -0.59]}, "iris_depth": 0.08, "sclera_depth": 0.125},
            id="interior",
        ),
    ],
)
def test_clear_iris_can_enter_the_white_when_the_pivot_moves_forward(patch: dict[str, object]) -> None:
    head = kata.head_surface(kata.Character(), "head.face", design=head_design())
    base = kata.eye_layers(head, design=eye_design())
    short = kata.eye_rig(base, design=patch)
    for model in (short, kata.eye_layers(head, design=eye_design(patch))):
        warnings = [w for w in model.receipt["warnings"] if "iris" in w and "anatomy.pivot" in w]
        assert len(warnings) == 2
    assert not any("anatomy.pivot" in w for w in base.receipt["warnings"])
    iris, white = "eye.iris", "eye.sclera"

    def crosses(yaw: float) -> bool:
        pos = kata.evaluate(kata.pose(short, kata.eye_gaze(short, yaw=yaw)))
        hits = native.intersecting_faces(
            pos[iris], short.part(iris).indices, pos[white], short.part(white).indices, touch=0
        )
        return bool(len(hits["crossing"]))

    assert not crosses(0)
    assert crosses(kata.face_measure(short)["eyes"]["L"]["iris_travel"]["degrees"])
