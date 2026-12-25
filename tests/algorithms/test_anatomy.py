import json
from pathlib import Path

import pytest

from kata.algorithms import anatomy
from kata.core import algorithm, packing
from kata.core.value import Data, Geometry
from tests.algorithms.face_fixtures import face_mask

STANDARD = json.loads((Path(__file__).parents[2] / "assets/reference_heuristics.json").read_text())["anatomy"]


def test_extract_uses_stable_polygon_ids() -> None:
    assert {"anatomy", "annotate"} <= algorithm.QUERIES.keys()
    head = face_mask()
    result = anatomy.anatomy({"head.face": head}, standard=Data(STANDARD).value)
    assert result["target"] == "head"
    known = [v for v in result["landmarks"].values() if "face" in v]
    assert len(known) == len(STANDARD["targets"]["head"]["landmarks"])
    assert packing.anchor_rows(head, known)
    with pytest.raises(ValueError, match="no target"):
        anatomy.anatomy({"head.face": head}, standard=STANDARD, target="missing")


def test_annotate_import_outputs_keep_whole_attributes() -> None:
    g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]).replace(
        whole={"materials": ["blue"]}, face={"material": [0]}
    )
    values, report = anatomy.annotate({"part/mesh": g}, mapping=Data({}), rest=False)
    row = report["parts"][0]
    assert row["from"] == "mesh"
    part = values["part/" + row["path"]]
    assert isinstance(part, Geometry)
    assert part.whole["materials"] == ("blue",)
    assert {"mapping", "expression"} <= values.keys()
    assert "skeleton" not in values
    with pytest.raises(ValueError, match="source map"):
        anatomy.annotate({"mesh": g}, source="missing")
