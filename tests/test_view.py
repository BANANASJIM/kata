import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import PNG_MAGIC, crossed, crossings, data

CHANNELS = {
    "color": (4, np.uint8),
    "linear": (4, np.float32),
    "depth": (None, np.float32),
    "normal": (3, np.float32),
    "id": (2, np.int32),
}


def draw(
    character: kata.Character,
    camera: Sequence[float] | kata.Camera = (0, 0),
    **kwargs: Any,  # noqa: ANN401
) -> kata.Render:
    return kata.render(character, camera, **({"size": (64, 64)} | kwargs))


def test_every_channel_has_its_shape_and_the_ids_map_to_parts(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    render = draw(
        character,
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
    assert render.summary["adapter"]["kind"] != "Cpu"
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
            [30, 10],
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
        channels=["id"],
    )
    nodded = draw(
        character,
        pose=nod,
        channels=["id"],
    )
    assert not np.array_equal(rest.channels["id"], nodded.channels["id"])


def test_project_maps_world_points_to_the_pixels_that_show_them(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    render = draw(
        character,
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
        "--camera=[90, 0]",
        "--channel=id",
        "--size=[32,32]",
        "--lighting=character",
    )
    assert out.read_bytes().startswith(PNG_MAGIC)
    assert summary["size"] == [32, 32]
    assert (summary["lighting"]["name"], summary["lighting"]["lights"][0]["frame"]) == ("character", "head")
    assert {part["path"] for part in summary["parts"]} == {"body", "hair.bangs", "hair.tail"}
    assert summary["adapter"]["kind"] != "Cpu"
    header = out.read_bytes()
    assert (header[24], header[25]) == (16, 6)


@pytest.mark.local_resource
def test_perlica_front_closeup_and_a_framed_finding(tmp_path: Path) -> None:
    character, _ = kata.load(os.environ["KATA_PERLICA_GLB"])
    mapping = data("perlica-mapping")
    (_, path, _), hits = max(crossings(character).items(), key=lambda item: len(item[1]))
    at = kata.evaluate(character)[path][character.part(path).indices[hits[:, 0]]].reshape(-1, 3)
    reach = max(2 * float(np.ptp(at, axis=0).max()), 0.03)
    shots = {
        "front": {},
        "face": {"camera": kata.frame(character, bone="head", fov=30, mapping=mapping), "mapping": mapping},
        "crossing": {"camera": kata.frame(character, [30, 15], at=at.mean(0), radius=reach)},
    }
    kata.render(character, size=(16, 16))
    for name, shot in shots.items():
        start = time.perf_counter()
        render = kata.render(character, **shot)
        seconds = time.perf_counter() - start
        (tmp_path / f"{name}.png").write_bytes(render.png("color"))
        hit = int((render.channels["id"][..., 0] >= 0).sum())
        top = sorted(render.summary["parts"], key=lambda part: -part["pixels"])[:2]
        print(name, f"{seconds * 1000:.0f}ms", hit, "px", render.summary["adapter"]["name"], top)  # noqa: T201
        assert hit > 0
    print(render.summary["losses"])  # noqa: T201


def test_clay_hide_and_highlight_show_in_the_summary_and_the_pixels(sample_glb: Path) -> None:
    character = crossed(sample_glb)
    toon = draw(character, channels=["color"])
    clay = draw(character, recipe={"shading": "clay"}, channels=["color"])
    assert (clay.summary["recipe"]["shading"], clay.summary["program"]["name"]) == ("clay", "clay")
    assert toon.channels["color"][..., :3].tobytes() != clay.channels["color"][..., :3].tobytes()
    assert clay.channels["color"][0, 0, :3].tolist() == [102, 102, 102]
    hidden = draw(character, recipe={"hide": ["hair.*"]})
    assert hidden.parts == ["body"]
    assert hidden.summary["hidden"] == ["hair.bangs", "hair.tail"]
    assert draw(character, recipe={"only": ["hair.tail"]}).parts == ["hair.tail"]
    assert hidden.camera == toon.camera
    findings: list[dict[str, Any]] = [
        {
            "kind": "intersection",
            "a": {"path": a, "faces": [[int(face), int(face)] for face in hits[:, 0]]},
            "b": {"path": b, "faces": [[int(face), int(face)] for face in hits[:, 1]]},
        }
        for (_, a, b), hits in crossings(character).items()
    ]
    marked = draw(character, recipe={"highlight": findings})
    assert marked.summary["highlights"][0]["kind"] == "intersection"
    assert marked.summary["highlights"][0]["pixels"] > 0
    assert "highlight" not in marked.summary["recipe"]
    with pytest.raises(ValueError, match=r"cape.*matches no part; .*parts: body"):
        draw(character, recipe={"only": ["cape"]})
    for wrong in ("front", 3):
        with pytest.raises(ValueError, match=r"kata\.frame\(character"):
            kata.render(character, wrong)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown channel"):
        draw(character, channels=["albedo"])
    with pytest.raises(ValueError, match="colour"):
        draw(character, recipe={"highlight": [{**findings[0], "kind": "gap"}]})


def boxes(**centers: tuple[float, float, float]) -> kata.Character:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    faces = np.array([[q[0], q[i], q[i + 1]] for q in quads for i in (1, 2)], np.uint32)
    character = kata.Character()
    for name, center in centers.items():
        character = character.with_part(name, kata.Part(corners * 0.1 + np.array(center, np.float32), faces))
    return character


def shown(render: kata.Render) -> set[str]:
    return {part["path"] for part in render.summary["parts"] if part["pixels"]}


def test_comparisons_draw_what_only_one_side_has_in_front_through_one_camera() -> None:
    bare, covered = boxes(seen=(0, 0, 0)), boxes(seen=(0, 0, 0), before=(0, 0, 1))
    view = kata.frame(bare, at=[0, 0, 0], radius=0.15)
    image = draw(bare, view)
    after, _ = kata.preview(image, covered)
    assert shown(after) == shown(draw(covered, view)) == {"before"}
    assert after.camera == image.camera
    for character, reference in ((covered, bare), (bare, covered)):
        _, data = kata.review(character, reference, views=[view], size=(64, 64))
        assert data["views"][0]["depth"]["paired_pixels"] == 0
    features = {"before": ["before"], "seen": ["seen"]}
    _, metrics = kata.review(covered, bare, views=[view], size=(64, 64), features=features)
    assert metrics["views"][0]["features"]["seen"]["fit_pixels"] == 0


def test_a_plan_draws_what_is_in_front_and_warns_about_what_is_outside_its_frame() -> None:
    bare = boxes(seen=(0, 0, 0))
    covered, beside = boxes(seen=(0, 0, 0), before=(0, 0, 1)), boxes(seen=(0, 0, 0), beside=(1, 0, 0))
    plan = {"views": [[0, 0], [90, 0]], "size": [64, 64], "samples": 64}
    stored = kata.compare(bare, bare, plan=plan)["plan"]
    for given in (plan, stored):
        gap = kata.compare(covered, bare, plan=given)
        assert gap["views"][0]["camera"] == kata.compare(bare, bare, plan=given)["views"][0]["camera"]
        assert gap["views"][0]["candidate"]["all"]["overlap_mean_mm"] == pytest.approx(1000, abs=0.1)
        assert shown(kata.review_frame(covered, 0, plan=gap["plan"])) == {"before"}
        assert "candidate reaches up to" in gap["warnings"][0]
        assert "view 1" in gap["warnings"][0]
        assert "view 0" in kata.review(beside, bare, plan=given)[1]["warnings"][0]
    assert kata.compare(bare, bare, plan=plan)["warnings"] == []
    assert kata.compare(beside, bare, plan=plan | {"framing": "union"})["warnings"] == []
    assert (
        kata.compare(beside, bare, plan=plan | {"views": [kata.frame(bare, at=[0, 0, 0], radius=0.05)]})["warnings"]
        == []
    )
