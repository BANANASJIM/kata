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
    )
    close = {"base": "front", "at": [0, 0, 0], "zoom": 8}
    framed = kata.review_head(ch, tmp_path / "close.png", recipe=close, orbit={"views": [[0, 0]]}, label=False)
    assert "zoom" not in framed["cells"][0]["recipe"]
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


def test_a_camera_from_matrices_orbits_the_head(tmp_path: Path) -> None:
    ch = face()
    camera = kata.camera(view=kata.frame(ch, [20, 0], part="head.face", fov=30).view, fov=30)
    out = tmp_path / "side.png"
    review = kata.review_head(ch, out, recipe=camera, orbit={"views": [[120, 10]]}, size=(64, 64), label=False)
    assert review["frames"][0]["values"]["visible_pixels"][0]["head.face"] > 100


def test_head_cli_matches_python_at_one_view(sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    ch, _ = kata.load(sample_glb)
    r = kata.default_recipes()["recipes"]["front"]
    r["target"] = {"point": {"at": [0, 0, 0], "radius": 1}}
    orbit = {"views": [[-35, 20]]}
    out = tmp_path / "still.png"
    kata.review_head(ch, out, recipe=r, orbit=orbit, label=False)
    png = out.read_bytes()
    result = cli_json(
        "review",
        "head",
        sample_glb,
        out,
        "--recipe=" + json.dumps(r),
        "--orbit=" + json.dumps(orbit),
        "--label=false",
    )
    assert result["frames"][0]["values"]["yaw"] == -35
    assert png.startswith(PNG_MAGIC)
    assert out.read_bytes() == png
    with pytest.raises(ValueError, match=r"target\.point"):
        kata.review_head(ch, out, orbit=orbit)
    with pytest.raises(ValueError, match="pitch"):
        kata.review_head(ch, out, recipe=r, orbit={"views": [[0, -91]]})


@pytest.mark.parametrize("path", ["head.face", "head.scalp.ear"])
@pytest.mark.parametrize("authored", [False, True])
def test_smooth_skin_keeps_its_shading_side_across_grazing(path: str, *, authored: bool) -> None:
    # The whole plane faces +X and +Z. The vertex normals stay on that
    # side while crossing the view tangent between left and right.
    part = kata.Part(
        positions=[[-1, -1, 1], [1, -1, -1], [-1, 1, 1], [1, 1, -1]],
        indices=[[0, 1, 2], [2, 1, 3]],
        normals=[[0.8, 0, 0.6], [0.8, 0, -0.6]] * 2,
    )
    if authored:
        # Rotate just the shading field around Z. Picking must keep the original normals.
        art = [[0.64, 0.48, 0.6], [0.64, 0.48, -0.6]] * 2
        part = part.replace(attributes={"_KATA_SHADING_NORMAL": art})
    ch = kata.Character().with_part(path, part)
    shader = kata.load_shading(
        {
            "abi": "kata.shading/1",
            "name": "probe",
            "source": "probe.wgsl",
            "passes": [{"id": "skin", "entry": "shade"}],
        },
        """fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
            return ShadeResult(s.normal * 0.5 + vec3<f32>(0.5), 1.0);
        }""",
    )
    for sign in (1, -1):
        recipe = {"base": "front", "direction": [0, 0, sign]}
        render = kata.render(ch, recipe, size=(32, 32), shading=shader)
        mask = render.channels["id"][..., 0] >= 0
        normals = render.channels["normal"][mask]
        assert normals[:, 2].min() < 0 < normals[:, 2].max()
        surface = render.channels["linear"][mask, :3] * 2 - 1
        np.testing.assert_allclose(normals[:, 1], 0, atol=1e-6)
        tangent = np.array([0.8, 0.6] if authored else [1, 0])
        np.testing.assert_allclose(sign * surface[:, :2], normals[:, :1] * tangent, atol=0.002)
        np.testing.assert_allclose(sign * surface[:, 2], np.abs(normals[:, 2]), atol=0.002)
