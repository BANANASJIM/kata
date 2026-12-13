import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.helpers import unchanged


def test_slice_open_mesh_multiple_hits_and_region(
    sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]
) -> None:
    plane = {"origin": [0.025, 1.55, -1], "normal": [0, 2, 0], "rays": [[0, 0, 1], [0, 0, -1]]}
    c = sample()
    cut = kata.surface_section(c, "body", plane)
    assert cut["radii"] == [[1], []]
    assert [s["face"] for s in cut["segments"]] == [0, 1]
    (tmp_path / "plane").write_text(json.dumps(plane))
    assert cli_json("surface", "section", sample_glb, "--path=body", f"--plane={tmp_path}/plane") == cut
    part = c.part("body")
    c = c.with_part("body", part.replace(regions={"lower": [0]}))
    assert len(kata.surface_section(c, "body", {**plane, "region": "lower"})["segments"]) == 1
    with pytest.raises(ValueError, match="ray 0"):
        kata.surface_section(c, "body", {**plane, "rays": [[0, 1, 0]]})


def test_swept_sheet_curvature_taper_and_flow() -> None:
    guide = {
        "points": [[0, 1, 0], [0, 0.5, 0], [0, 0, 0]],
        "width": [0.4, 0.2, 0],
        "thickness": [0.1, 0.08, 0],
        "section": [[-1, 0], [-0.2, 1], [1, -0.2]],
    }
    result = kata.hair_cards(sample(), "hair.sheet", {"head": "head", "guides": {"front": guide}})
    sheet = result.part("hair.sheet")
    assert len(sheet.indices) == 6
    np.testing.assert_allclose(sheet.positions[:3], [[-0.2, 1, 0], [-0.04, 1, 0.05], [0.2, 1, -0.01]])
    np.testing.assert_array_equal(sheet.attributes["_HAIR_FLOW"], [[0, 1]] * 9)


def joined() -> dict[str, Any]:
    front = [[[x, y, 0.01] for x in [0, 0.04]] for y in [1.6, 1.55, 1.5]]
    side = [[[x, y, 0.01] for x in [0.06, 0.1]] for y in [1.6, 1.55, 1.5]]
    return {
        "body": "body",
        "panels": {"a": {"rows": front}, "b": {"rows": side}},
        "seams": [[{"panel": "a", "edge": "right"}, {"panel": "b", "edge": "left"}]],
        "thickness": 0.003,
        "layer": 1,
    }


def test_seam_survives_transfer_and_follow(sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    c = sample()
    pattern = joined()
    edit = kata.surface_panels(c, "vest", pattern)
    vest = edit.part("vest")
    assert vest.source is not None
    assert vest.uvs is not None
    assert vest.layer == 1
    assert edit.receipt["charts"]["b"] == {"start": 6, "rows": 3, "columns": 2}
    assert len(vest.regions["rim"]) == 16
    assert len(vest.regions["lining"]) == 8
    assert len(vest.positions) == 24
    assert vest.uvs[1, 0] == 1
    assert vest.uvs[6, 0] == 0
    np.testing.assert_allclose(vest.positions[[1, 6]], [[0.05, 1.6, 0.01]] * 2)
    assert unchanged(kata.diff(edit, kata.surface_panels(c, "vest", vest.source["params"]["pattern"])))
    (tmp_path / "pattern").write_text(json.dumps(pattern))
    dest = tmp_path / "vest.glb"
    cli_json("surface", "panels", sample_glb, dest, "--path=vest", f"--pattern={tmp_path}/pattern")
    assert unchanged(kata.diff(edit, kata.load(dest)[0]))
    next_body = edit.part("body").replace(positions=edit.part("body").positions + np.array([0, 0, 0.03]))
    followed = kata.follow(edit.with_part("body", next_body), "vest", was=edit)
    np.testing.assert_allclose(followed.part("vest").positions, vest.positions + np.array([0, 0, 0.03]), atol=1e-6)
    pattern["seams"][0][0]["range"] = [0, 1]
    with pytest.raises(ValueError, match="seam 0"):
        kata.surface_panels(c, "vest", pattern)


def test_partial_seam_split_tip_skin_and_custom_uv() -> None:
    pattern = joined()
    pattern["seams"][0] = [
        {"edge": "right", "panel": "a", "range": [0, 1]},
        {"edge": "left", "panel": "b", "range": [0, 1]},
    ]
    pattern.update(thickness=0, hair=True, blend={"target": "spine", "amount": [0] * 6 + [1] * 6})
    pattern["panels"]["a"]["uvs"] = [[v, u] for v in [0, 0.2, 1] for u in [0, 1]]
    edit = kata.surface_panels(sample(), "hair", pattern)
    hair = edit.part("hair")
    np.testing.assert_array_equal(hair.attributes["_HAIR_FLOW"][:6], [[1, 0]] * 6)
    turn = {"name": "turn", "joints": {"head": {"axis": [0, 1, 0], "degrees": 45}}}
    pos = kata.evaluate(kata.pose(edit, turn))["hair"]
    np.testing.assert_array_equal(pos[[1, 3]], pos[[6, 8]])
    assert not np.array_equal(pos[5], pos[10])


def test_band_surface_offset_and_arc_resampling() -> None:
    band = {"points": [[0.05, 1.58, 0.03], [0.05, 1.52, 0.02]], "width": [0.08, 0.04], "offset": 0.004}
    rows = [[[0, 1, 0], [0.01, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]]
    panels = {"trim": {"band": band, "columns": 3}, "lapel": {"rows": rows, "columns": 3}}
    edit = kata.surface_panels(sample(), "coat", {"panels": panels, "body": "body"})
    coat = edit.part("coat")
    np.testing.assert_allclose(coat.positions[:6, 0], [0, 0.5, 1] * 2)
    np.testing.assert_allclose(coat.positions[6:, 0], [0.01, 0.05, 0.09, 0.03, 0.05, 0.07], atol=1e-6)
    np.testing.assert_allclose(coat.positions[6:, 2], 0.004)
