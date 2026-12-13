import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from examples.head_review import write_player

import kata
from tests.helpers import PNG_MAGIC
from tests.test_anatomy import SCALE, face
from tests.test_video import probe


def test_orbit_registers_per_character_and_reports_each_angle(tmp_path: Path) -> None:
    ch = face()
    part = ch.part("head.face")
    other = ch.with_part("head.face", part.replace(positions=part.positions + np.array([1, 2, 3])))
    out = tmp_path / "orbit.mp4"
    result = kata.review_head(
        [("a", ch), ("b", other)],
        out,
        orbit={"steps": 4, "pitches": [0, 90, -90]},
        size=(128, 128),
        fps=8,
        backend="cpu",
    )
    player = tmp_path / "review.html"
    write_player(player, {"A </script> B": result})
    document = player.read_text(encoding="utf-8")
    assert document.count("</script>") == 1
    assert '"src":"orbit.mp4"' in document
    assert '"labels":["a","b"]' in document
    assert int(probe(out)["nb_read_frames"]) == result["frame_count"] == 12
    a, b = [c["recipe"]["target"]["point"] for c in result["cells"]]
    np.testing.assert_allclose(np.subtract(b["at"], a["at"]), [1, 2, 3], atol=1e-5)
    assert a["radius"] == pytest.approx(2.1 * SCALE, abs=1e-5)
    frames = result["frames"]
    assert [f["index"] for f in frames] == [0, 1, 2, 3, 4, 8]
    for f, axis in zip(frames, [[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], strict=True):
        v = f["values"]
        np.testing.assert_allclose(v["direction"], axis, atol=1e-6)
        assert abs(np.dot(v["direction"], v["up"])) < 1e-6
    assert all(c["head.face"] > 0 for c in frames[0]["values"]["visible_pixels"])


def test_head_cli_matches_python_at_one_view(sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    ch, _ = kata.load(sample_glb)
    r = kata.default_recipes()["recipes"]["front"]
    r["target"] = {"point": {"at": [0, 0, 0], "radius": 1}}
    orbit = {"views": [[-35, 20]], "padding": 1}
    out = tmp_path / "still.png"
    kata.review_head(ch, out, recipe=r, orbit=orbit, label=False, backend="cpu")
    png = out.read_bytes()
    result = cli_json(
        "review",
        "head",
        sample_glb,
        out,
        "--recipe=" + json.dumps(r),
        "--orbit=" + json.dumps(orbit),
        "--label=false",
        "--backend=cpu",
    )
    assert result["frames"][0]["values"]["yaw"] == -35
    assert png.startswith(PNG_MAGIC)
    assert out.read_bytes() == png
    with pytest.raises(ValueError, match=r"target\.point"):
        kata.review_head(ch, out, orbit=orbit)
    with pytest.raises(ValueError, match="pitch"):
        kata.review_head(ch, out, recipe=r, orbit={"views": [[0, -91]]})
