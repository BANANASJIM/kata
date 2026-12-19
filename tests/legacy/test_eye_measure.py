import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.synthetic import face, head_design

pytestmark = pytest.mark.gpu

FACE = "head.face"


def test_measure_skips_absent_features_only_for_the_bundled_rig() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    skin = head.part(FACE)
    marks = skin.landmarks
    del marks["nose.tip"]
    head_only = head.value.with_part(FACE, skin.replace(landmarks=marks))
    report = kata.face_measure(head_only)
    assert set(report["missing_features"]) == {"brow.L", "brow.R", "nose"}
    assert report["eyes"]["L"]["width_m"] > 0
    assert "iris_width" not in report["eyes"]["L"]
    assert report["expressions"]["neutral"]["spans"]["eye_gap"] > 0
    with pytest.raises(kata.KataError, match=r"nose|brow"):
        kata.face_measure(head_only, rig=kata.data("face_rig"))


def test_read_imported_iris_without_center_marks_and_measure_upper_cover() -> None:
    character = face()
    report = kata.face_measure(character)
    assert not report["missing_features"]
    assert report["far_near_45"] == pytest.approx(1)
    peak = np.sin(4 * np.pi / 9)
    for eye in report["eyes"].values():
        assert eye["width_m"] == pytest.approx(0.036)
        assert eye["spacing_m"] == pytest.approx(0.068)
        assert eye["height"] == pytest.approx(5 * peak / 36, abs=5e-6)
        assert eye["corner_recess"] == 0
        assert eye["ball_depth"] == pytest.approx(30 / 68)
        assert eye["iris_width"] == pytest.approx(10 / 36)
        assert eye["iris_height"] == pytest.approx(10 / 36, abs=5e-6)
        assert eye["upper_cover"] == pytest.approx((5 - 3 * peak) / 10, abs=1e-5)
        assert eye["radius"] + eye["iris_depth"] == pytest.approx(30 / 36, abs=5e-6)

    iris = character.part("eye.iris")
    xyz = iris.positions.copy()
    xyz[:, 0] -= np.sign(xyz[:, 0]) * 0.006
    shifted = character.with_part("eye.iris", iris.replace(positions=xyz))
    moved = kata.face_measure(shifted, {"neutral": {}})
    half = (np.sin(2 * np.pi / 9) + np.sin(3 * np.pi / 9)) / 2
    for eye in moved["eyes"].values():
        assert eye["upper_cover"] == pytest.approx((5 - 3 * half) / 10, abs=1e-5)


def test_generated_eyes_measure_projected_apertures_and_actual_edited_geometry() -> None:
    head = kata.head_surface(kata.Character(), FACE, design=head_design())
    design = {"anatomy": None, "corner_recess": 0.11, "ball_depth": 0.49}
    built = kata.eye_layers(head, design=design)
    report = kata.face_measure(built)
    spans = {}
    for side, eye in report["eyes"].items():
        assert eye["corner_recess"] == pytest.approx(design["corner_recess"], abs=2e-6)
        assert eye["ball_depth"] == pytest.approx(design["ball_depth"], abs=2e-6)
        ring = head.receipt["rings"][f"eye.{side}"][-1]
        xyz = built.part(FACE).positions[ring]
        spans[side] = np.ptp(xyz[:, 0] - xyz[:, 2])
    assert report["far_near_45"] == pytest.approx(spans["R"] / spans["L"])

    iris = built.part("eye.iris")
    deeper = iris.replace(positions=iris.positions - [0, 0, 0.001])
    edited = built.value.with_part("eye.iris", deeper)
    after = kata.face_measure(edited, {"neutral": {}})
    for side, eye in report["eyes"].items():
        depth = eye["iris_depth"] + 0.001 / eye["width_m"]
        assert after["eyes"][side]["iris_depth"] == pytest.approx(depth, abs=1e-6)
