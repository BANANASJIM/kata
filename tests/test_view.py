import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import PNG_MAGIC, crossed, data

CHANNELS = {
    "color": (4, np.uint8),
    "linear": (4, np.float32),
    "depth": (None, np.float32),
    "normal": (3, np.float32),
    "id": (2, np.int32),
}


def draw(character: kata.Character, recipe: str | Mapping[str, Any], **kwargs: Any) -> kata.Render:  # noqa: ANN401
    return kata.render(character, recipe, **({"backend": "cpu", "size": (64, 64)} | kwargs))


def test_every_channel_has_its_shape_and_the_ids_map_to_parts(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    render = draw(
        character,
        "front",
    )
    assert set(render.channels) == set(CHANNELS)
    for name, (width, dtype) in CHANNELS.items():
        array = render.channels[name]
        assert array.dtype == dtype
        assert array.shape == (64, 64) + (() if width is None else (width,))
    ids = render.channels["id"]
    hit = ids[..., 0] >= 0
    assert hit.any()
    assert set(np.unique(ids[hit][:, 0])) <= set(range(len(render.parts)))
    assert sum(part["pixels"] for part in render.summary["parts"]) == hit.sum()
    assert render.summary["adapter"]["kind"] == "Cpu"
    assert render.summary["defaults"]
    assert np.isfinite(render.channels["depth"][hit]).all()
    assert render.png("color").startswith(PNG_MAGIC)
    linear = render.channels["linear"]
    assert np.isfinite(linear).all()
    assert linear[..., 3].min() == 1.0
    with pytest.raises(ValueError, match="channel linear holds unbounded floats"):
        render.png("linear")


def test_rendering_twice_gives_identical_bytes(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    first, second = (
        draw(
            character,
            "three_quarter",
        )
        for _ in range(2)
    )
    for name in CHANNELS:
        if name != "linear":
            assert first.png(name) == second.png(name)
        assert np.array_equal(first.channels[name], second.channels[name], equal_nan=True)


def test_a_pose_moves_the_pixels(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    nod = {"name": "nod", "joints": {"head": {"axis": [0, 0, 1], "degrees": 90}}}
    rest = draw(
        character,
        "front",
        channels=["id"],
    )
    nodded = draw(
        character,
        "front",
        pose=nod,
        channels=["id"],
    )
    assert not np.array_equal(rest.channels["id"], nodded.channels["id"])


def test_a_part_or_a_finding_frames_the_view_and_a_crop_is_a_window(sample_glb: Path) -> None:
    character = crossed(sample_glb)
    finding = next(f for f in kata.check(character, detail=True)["findings"] if f["kind"] == "intersection")
    framed = draw(
        character,
        "detail",
        at=finding["at"],
        radius=2 * finding["size"],
    )
    assert any(part["pixels"] for part in framed.summary["parts"])
    only = draw(
        character,
        "front",
        part="hair.tail",
        isolate=True,
    )
    assert only.parts == ["hair.tail"]
    window = draw(
        character,
        "front",
        crop=(8, 16, 32, 16),
    )
    assert window.channels["color"].shape == (16, 32, 4)
    assert draw(
        character,
        "front",
    ).channels["id"][16:32, 8:40].tolist() == (window.channels["id"].tolist())


def test_bad_inputs_say_what_to_do(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    with pytest.raises(ValueError, match="matches no part; parts: body"):
        draw(
            character,
            "front",
            part="cape",
        )
    with pytest.raises(ValueError, match="at needs radius"):
        draw(
            character,
            "front",
            at=(0, 0, 0),
        )
    with pytest.raises(ValueError, match="no recipe nope; bundled: back, closeup, detail"):
        draw(
            character,
            "nope",
        )
    with pytest.raises(ValueError, match="unknown channel"):
        draw(
            character,
            "front",
            channels=["albedo"],
        )


def test_a_bone_target_frames_the_vertices_skinned_to_it(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    recipe = {**kata.default_recipes()["recipes"]["front"], "target": {"bone": "neck"}}
    mapping = {"bones": {"neck": "head"}}
    render = draw(
        character,
        recipe,
        mapping=mapping,
    )
    assert render.summary["recipe"]["target"]["bounds"]["max"][1] > 1.5
    with pytest.raises(ValueError, match="no joint tail for bone tail"):
        draw(
            character,
            {**recipe, "target": {"bone": "tail"}},
        )


def test_a_direction_parallel_to_up_is_refused(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    recipe = {**kata.default_recipes()["recipes"]["front"], "up": [0, 0, 1]}
    with pytest.raises(ValueError, match="change up"):
        draw(
            character,
            recipe,
        )


def test_project_maps_world_points_to_the_pixels_that_show_them(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    render = draw(
        character,
        "front",
    )
    center = kata.evaluate(character)["body"].mean(axis=0)
    x, y, depth = render.project([center])[0]
    assert render.channels["id"][int(y), int(x), 0] >= 0
    assert abs(render.channels["depth"][int(y), int(x)] - depth) < 1e-2


def test_cli_writes_a_png_and_reports_pixels_per_part(
    sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]
) -> None:
    out = tmp_path / "id.png"
    summary = cli_json(
        "view",
        "render",
        sample_glb,
        out,
        "--recipe=left",
        "--channel=id",
        "--size=[32,32]",
        "--part=hair",
        "--backend=cpu",
        "--lighting=character",
    )
    assert out.read_bytes().startswith(PNG_MAGIC)
    assert summary["size"] == [32, 32]
    assert (summary["lighting"]["name"], summary["lighting"]["lights"][0]["frame"]) == ("character", "head")
    assert {part["path"] for part in summary["parts"]} == {"body", "hair.bangs", "hair.tail"}
    assert summary["adapter"]["kind"] == "Cpu"
    header = out.read_bytes()
    assert (header[24], header[25]) == (16, 6)


@pytest.mark.local_resource
def test_perlica_front_closeup_and_a_framed_finding(tmp_path: Path) -> None:
    character, _ = kata.load(os.environ["KATA_PERLICA_GLB"])
    mapping = data("perlica-mapping")
    findings = [
        f for f in kata.check(character, mapping=mapping, detail=True)["findings"] if f["kind"] == "intersection"
    ]
    finding = max(findings, key=lambda f: f["count"])
    shots = {
        "front": {"recipe": "front"},
        "face": {"recipe": "face_closeup", "mapping": mapping},
        "finding": {"recipe": "detail", "at": finding["at"], "radius": max(2 * finding["size"], 0.03)},
    }
    kata.render(character, "front", size=(16, 16))
    for backend in ("auto", "cpu"):
        for name, shot in shots.items():
            start = time.perf_counter()
            render = kata.render(character, backend=backend, **shot)
            seconds = time.perf_counter() - start
            (tmp_path / f"{backend}-{name}.png").write_bytes(render.png("color"))
            hit = int((render.channels["id"][..., 0] >= 0).sum())
            top = sorted(render.summary["parts"], key=lambda part: -part["pixels"])[:2]
            print(backend, name, f"{seconds * 1000:.0f}ms", hit, "px", render.summary["adapter"]["name"], top)  # noqa: T201
            assert hit > 0
    print(render.summary["losses"])  # noqa: T201


def test_review_angles_are_bundled_recipes_that_turn_the_view(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    recipes = kata.default_recipes()["recipes"]
    angles = [name for name in recipes if name.startswith(("yaw_", "pitch_", "head_"))]
    turns = [f"{side}{degrees}" for side in "pn" for degrees in (30, 45, 60, 90, 135)]
    expected = [f"yaw_{turn}" for turn in turns] + ["yaw_180", "pitch_p20", "pitch_n20"]
    expected += ["head_front", "head_yaw_180", "head_pitch_p20", "head_pitch_n20"]
    expected += [f"head_yaw_{turn}" for turn in turns]
    assert sorted(angles) == sorted(expected)
    body = [tuple(recipes[name]["direction"]) for name in ["front", *angles] if not name.startswith("head_")]
    assert len(set(body)) == len(body)
    assert {tuple(recipes[name]["direction"]) for name in angles if name.startswith("head_")} <= set(body)
    assert all(draw(character, name, channels=["depth"]) for name in angles)


def test_head_views_keep_one_magnification_across_angles(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    halves = {
        name: draw(character, name).summary["camera"]["lens"]["orthographic"]["half_height"]
        for name in ("head_front", "head_yaw_p45", "head_yaw_n90", "head_pitch_p20")
    }
    assert max(halves.values()) - min(halves.values()) < 1e-6, halves


def test_a_recipe_can_name_its_base_and_change_fields(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    framed = draw(character, {"base": "yaw_p30", "margin": 0.5})
    assert framed.summary["recipe"]["margin"] == 0.5
    assert framed.summary["recipe"]["direction"] == kata.default_recipes()["recipes"]["yaw_p30"]["direction"]
    with pytest.raises(ValueError, match="no recipe nope"):
        draw(character, {"base": "nope"})


def test_clay_hide_and_highlight_show_in_the_summary_and_the_pixels(sample_glb: Path) -> None:
    character = crossed(sample_glb)
    toon = draw(character, "front", channels=["color"])
    clay = draw(character, {"base": "front", "shading": "clay"}, channels=["color"])
    assert (clay.summary["recipe"]["shading"], clay.summary["program"]["name"]) == ("clay", "clay")
    assert toon.channels["color"][..., :3].tobytes() != clay.channels["color"][..., :3].tobytes()
    assert clay.channels["color"][0, 0, :3].tolist() == [102, 102, 102]
    hidden = draw(character, {"base": "front", "hide": ["hair.*"]})
    assert hidden.parts == ["body"]
    assert hidden.summary["hidden"] == ["hair.bangs", "hair.tail"]
    findings = [f for f in kata.check(character, detail=True)["findings"] if f["kind"] == "intersection"]
    marked = draw(character, {"base": "front", "highlight": findings})
    assert marked.summary["highlights"][0]["kind"] == "intersection"
    assert marked.summary["highlights"][0]["pixels"] > 0
    assert "highlight" not in marked.summary["recipe"]
    with pytest.raises(ValueError, match="colour"):
        draw(character, {"base": "front", "highlight": [{**findings[0], "kind": "gap"}]})
