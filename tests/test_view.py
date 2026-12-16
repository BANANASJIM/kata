import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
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


type View = str | Sequence[float] | kata.Render | Mapping[str, Any]


def draw(character: kata.Character, recipe: View, **kwargs: Any) -> kata.Render:  # noqa: ANN401
    return kata.render(character, recipe, **({"size": (64, 64)} | kwargs))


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
    with pytest.raises(ValueError, match="radius needs at"):
        draw(
            character,
            "front",
            radius=0.1,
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


def ids(render: kata.Render) -> bytes:
    return bytes(render.channels["id"].tobytes())


def boxes(**centers: tuple[float, float, float]) -> kata.Character:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    faces = np.array([[q[0], q[i], q[i + 1]] for q in quads for i in (1, 2)], np.uint32)
    character = kata.Character()
    for name, center in centers.items():
        character = character.with_part(name, kata.Part(corners * 0.1 + np.array(center, np.float32), faces))
    return character


@pytest.mark.parametrize(("angles", "name"), [([0, 0], "front"), ([90, 0], "left"), ([180, 0], "back")])
def test_angles_are_a_view_anywhere_a_named_one_is(sample_glb: Path, angles: list[float], name: str) -> None:
    character, _ = kata.load(sample_glb)
    assert ids(draw(character, angles)) == ids(draw(character, name))
    assert ids(draw(character, {"direction": angles})) == ids(draw(character, name))


def test_left_out_fields_take_the_readable_default(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    default = kata.default_recipes()["default"]
    below = draw(character, {"direction": [0.3, -1, 0.5]}).summary["recipe"]
    assert {key: below[key] for key in default if key != "direction"} == {
        key: value for key, value in default.items() if key != "direction"
    } | {"near": pytest.approx(default["near"]), "margin": pytest.approx(default["margin"])}
    for pole in ([0, 1, 0], [0, -1, 0]):
        straight = draw(character, {"direction": pole})
        assert ids(straight) == ids(draw(character, [0, 90 * pole[1]]))


def test_a_render_is_a_view_to_look_on_from(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    first = draw(character, [20, -15], part="hair.tail")
    assert ids(draw(character, first)) == ids(first)
    assert ids(draw(character, first.summary["recipe"])) == ids(first)
    turned = draw(character, {"base": first, "turn": [25, 40]})
    assert ids(turned) == ids(draw(character, [45, 25], part="hair.tail"))
    back = draw(character, {"base": turned, "direction": [20, -15]})
    assert ids(back) == ids(first)


@pytest.mark.parametrize("name", ["front", "three_quarter"])
def test_zoom_enlarges_the_middle_of_the_same_picture_and_compounds(sample_glb: Path, name: str) -> None:
    character, _ = kata.load(sample_glb)
    middle = draw(character, name, size=(256, 256), crop=(96, 96, 64, 64))
    close = draw(character, {"base": name, "zoom": 4})
    np.testing.assert_array_equal(close.channels["id"], middle.channels["id"])
    again = draw(character, {"base": draw(character, {"base": name, "zoom": 2}), "zoom": 2})
    assert ids(again) == ids(close)


def test_looking_at_a_point_centres_it_and_keeps_the_scale_until_a_radius_sets_it(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    whole = draw(character, [30, 10])
    point = whole.summary["camera"]["eye"]
    target = kata.evaluate(character)["hair.tail"].mean(axis=0).tolist()
    moved = draw(character, {"base": whole, "at": target})
    assert moved.summary["camera"]["lens"] == whole.summary["camera"]["lens"]
    assert moved.summary["camera"]["eye"] != point
    assert moved.project([target])[0][:2] == pytest.approx([32, 32], abs=1e-3)
    near = draw(character, {"base": moved, "radius": 0.05})
    assert near.project([target])[0][:2] == pytest.approx([32, 32], abs=1e-3)
    assert ids(near) == ids(draw(character, [30, 10], at=target, radius=0.05))
    assert near.summary["recipe"]["target"]["point"]["radius"] == pytest.approx(0.05)


def test_what_stands_in_front_is_drawn_whole_unless_the_view_places_a_near_plane() -> None:
    character = boxes(seen=(0, 0, 0), before=(0, 0, 1))
    around = {"at": (0, 0, 0), "radius": 0.15}
    for angles, shown in ([0, 0], "before"), ([180, 0], "seen"):
        image = draw(character, angles, **around)
        assert {p["path"] for p in image.summary["parts"] if p["pixels"]} == {shown}
        assert np.nanmin(image.channels["depth"]) >= image.summary["camera"]["near"]
    cut = draw(character, "front", **around)
    assert {p["path"] for p in cut.summary["parts"] if p["pixels"]} == {"seen"}
    saved = {**kata.default_recipes()["recipes"]["front"], "target": {"point": around}}
    assert ids(draw(character, saved)) == ids(cut)


def shown(render: kata.Render) -> set[str]:
    return {part["path"] for part in render.summary["parts"] if part["pixels"]}


def test_comparisons_draw_what_only_one_side_has_in_front_through_one_camera() -> None:
    bare, covered = boxes(seen=(0, 0, 0)), boxes(seen=(0, 0, 0), before=(0, 0, 1))
    view = {"direction": [0, 0], "at": [0, 0, 0], "radius": 0.15}
    image = draw(bare, view)
    after, _ = kata.preview(image, covered)
    assert shown(after) == shown(draw(covered, view)) == {"before"}
    assert after.summary["camera"]["eye"] == image.summary["camera"]["eye"]
    for character, reference in ((covered, bare), (bare, covered)):
        _, data = kata.review_depth(character, reference, view=view, size=(64, 64))
        assert data["paired_pixels"] == 0
    features = {"before": ["before"], "seen": ["seen"]}
    metrics = kata.review_metrics(covered, bare, views=[view], size=(64, 64), features=features)
    assert metrics["views"][0]["features"]["seen"]["fit_pixels"] == 0
    named = {"base": "front", "at": [0, 0, 0], "radius": 0.15}
    assert shown(kata.preview(draw(bare, named), covered)[0]) == {"seen"}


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
    assert kata.compare(beside, bare, plan=plan | {"at": [0, 0, 0], "radius": 0.05})["warnings"] == []


def test_framing_something_new_from_a_zoomed_view_drops_its_zoom(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    point = kata.evaluate(character)["hair.tail"].mean(axis=0).tolist()
    close = draw(character, {"base": [30, 10], "at": point, "zoom": 8})
    fresh = draw(character, [30, 10], at=point, radius=0.05)
    assert ids(draw(character, {"base": close, "at": point, "radius": 0.05})) == ids(fresh)
    assert ids(draw(character, {"base": close, "radius": 0.05})) == ids(fresh)
    assert ids(draw(character, close, radius=0.05)) == ids(fresh)
    part = draw(character, [30, 10], part="hair.tail")
    for view in ({"base": close, "part": "hair.tail"}, {"base": close, "target": {"part": "hair.tail"}}):
        assert ids(draw(character, view)) == ids(part)
    for whole in (close, close.summary["recipe"]):
        assert ids(draw(character, whole, part="hair.tail")) == ids(part)
        assert ids(draw(character, whole, radius=0.05)) == ids(fresh)
    twice = draw(character, {"direction": [30, 10], "part": "hair.tail", "zoom": 2})
    assert ids(draw(character, {"direction": [30, 10], "zoom": 2}, part="hair.tail")) == ids(twice)
    assert ids(draw(character, {"base": close, "part": "hair.tail", "zoom": 2})) == ids(twice)


def test_a_perspective_camera_behind_the_front_says_so() -> None:
    character = boxes(seen=(0, 0, 0), before=(0, 0, 1))
    view = {"projection": {"perspective": {"fov": 60}}, "at": [0, 0, 0], "radius": 0.15}
    assert any(loss.startswith("clear: ") for loss in draw(character, view).summary["losses"])
    assert not any(loss.startswith("clear: ") for loss in draw(character, {**view, "radius": 2}).summary["losses"])


@pytest.mark.parametrize(
    ("view", "said"),
    [
        ({"base": "nope", "zom": 3, "margin": "x"}, ["no recipe nope", "zom", "margin: invalid type"]),
        ({"base": {"base": "front", "zom": 3}, "near": -1}, ["zom", "near: give meters"]),
        ({"zoom": float("nan")}, ["recipe: ", "nan"]),
        ({"part": "hair", "radius": 0.1}, ["radius frames a point, not a part"]),
        ({"projection": "perspective"}, ['{"perspective": {"fov": 30}}']),
        ({"projection": {"perspective": {"fov": 0}}}, ['{"perspective": {"fov": 30}}']),
    ],
)
def test_view_errors_name_the_mistake_and_the_right_form(sample_glb: Path, view: View, said: list[str]) -> None:
    character, _ = kata.load(sample_glb)
    with pytest.raises(kata.KataError) as raised:
        draw(character, view)
    for part in said:
        assert part in str(raised.value)


def test_one_error_lists_every_wrong_field_and_a_call_that_works(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    with pytest.raises(kata.KataError) as raised:
        draw(character, {"yaw": 30, "margin": "wide", "direction": [0, 120], "up": [0, 1], "zoom": -1, "radius": 1})
    message = str(raised.value)
    for part in (
        "yaw",
        "margin: invalid type",
        "[yaw, pitch] in degrees",
        "up: invalid length",
        "zoom",
        "radius needs",
    ):
        assert part in message
    call = raised.value.suggestion
    assert call
    assert call in message
    assert eval(call, {"kata": kata, "character": character})  # noqa: S307


def test_reviews_and_videos_take_the_same_views(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    seen = draw(character, [30, -20], part="hair.tail")
    png, data = kata.review(
        character, character, views=[[30, -20], seen, {"base": seen, "turn": [9, 0]}], size=(48, 48)
    )
    assert png.startswith(PNG_MAGIC)
    assert len(data["views"]) == 3
    for view in ([30, -20], seen):
        assert kata.review_depth(character, character, view=view, size=(48, 48))[0].startswith(PNG_MAGIC)
    aimed = tmp_path / "aimed.png"
    frames = {"frames": [{"direction": [30, -20]}]}
    turned = tmp_path / "turned.png"
    kata.render_video(character, {"still": {}}, turned, size=(48, 48), recipe=seen, label=False)
    kata.render_video(character, frames, aimed, size=(48, 48), recipe={"base": seen, "turn": [70, 0]}, label=False)
    assert aimed.read_bytes() == turned.read_bytes()


def test_the_cli_takes_angles_and_goes_on_from_a_printed_view(
    sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]
) -> None:
    out, size = tmp_path / "view.png", "--size=[32,32]"
    first = cli_json("view", "render", sample_glb, out, "--recipe=[30,-20]", size)
    view = json.dumps({"base": first["recipe"], "turn": [10, 5], "zoom": 2})
    second = cli_json("view", "render", sample_glb, out, f"--recipe={view}", size)
    assert second["recipe"]["zoom"] == 2
    assert second["recipe"]["direction"] == pytest.approx(
        cli_json("view", "render", sample_glb, out, "--recipe=[40,-15]", size)["recipe"]["direction"]
    )
