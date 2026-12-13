from pathlib import Path
from typing import Any

import pytest

import kata
from tests.synthetic import face
from tests.test_conform import proportions


def test_guide_places_values_and_keeps_visual_choice_separate_from_sample() -> None:
    ch = face()
    band = {"unit": "m", "best": [0.009, 0.011], "source": "synthetic", "sample": [0.006, 0.007, 0.008], "n": 10}
    width = {"extent": {"part": "eye.iris", "region": "eye.L.iris", "axis": [1, 0, 0]}}
    guide = {"measures": {"iris": width}, "bands": {"extra.iris": band}}
    r = kata.range_guide(ch, guide)
    item = r["items"]["extra.iris"]
    assert item["status"] == "within"
    assert item["band"] == band
    assert item["position"] == pytest.approx(0.5)
    assert item["drift"] == 0
    assert "deform.eye_gap" in r["unrated"]
    assert "deform.thigh.L" in r["unknown"]
    assert r["items"]["face.eye_gap"]["value"] == kata.face_measure(ch)["expressions"]["neutral"]["spans"]["eye_gap"]
    assert kata.face_measure(ch)["expressions"]["neutral"]["features"]["nose"]["start"][0] == 0
    for factor, status in [(2, "above"), (0.5, "below")]:
        iris = ch.part("eye.iris")
        edited = ch.with_part("eye.iris", iris.replace(positions=iris.positions * [factor, 1, 1]))
        r = kata.range_guide(edited, guide)
        assert "extra.iris" in r["outside"]
        assert r["items"]["extra.iris"]["status"] == status
        _, data = kata.review(edited, guide=guide, views=["front"], size=(96, 96), backend="cpu")
        assert data["ranges"] == r


def test_guide_profiles_and_bad_or_absent_evidence(tmp_path: Path, cli_json: Any) -> None:  # noqa: ANN401
    ch = proportions()
    file = tmp_path / "body.glb"
    ch.save(file)
    r = cli_json("review", "ranges", file, '--guide={"profile":"female"}')
    assert r == kata.range_guide(ch, {"profile": "female"})
    assert r["items"]["body.heads_tall"]["value"] is not None
    assert r["items"]["head.eye_width"]["band"]["sample"]
    assert r["items"]["face.brow.L.width"]["status"] == "unknown"
    bad = {"unit": "m", "best": [0, 1], "source": "test"}
    with pytest.raises(kata.KataError, match="unit deg"):
        kata.range_guide(ch, {"bands": {"face.eye.L.tilt": bad}})
    with pytest.raises(kata.KataError, match="no measure"):
        kata.range_guide(ch, {"bands": {"typo": bad}})
    with pytest.raises(kata.KataError, match="ordered"):
        kata.range_guide(ch, {"bands": {"deform.eye_gap": {**bad, "best": [1, 0]}}})


def test_proportions_resolve_annotated_eye_regions() -> None:
    ch = proportions().without_part("eye.L.sclera").without_part("eye.R.sclera")
    ch = ch.with_part("eye.sclera", face().part("eye.sclera"))
    white = next(item for item in kata.conform(ch, "female")["items"] if item["id"] == "eye_white_width")
    assert "eye.sclera:eye.L.sclera+eye.R.sclera" in white["evidence"]["parts"]
