import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

PNG = b"\x89PNG\r\n\x1a\n"
SIZE = (96, 96)


def probe(video: Path) -> dict[str, Any]:
    output = subprocess.run(  # noqa: S603
        [  # noqa: S607
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,nb_read_frames,r_frame_rate,duration",
            "-of",
            "json",
            str(video),
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    stream: dict[str, Any] = json.loads(output)["streams"][0]
    return stream


def video(character: Any, sequence: dict[str, Any], out: Path, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
    return kata.render_video(character, sequence, out, **({"backend": "cpu", "size": SIZE} | kwargs))


def default_mapping() -> dict[str, Any]:
    poses = kata.default_poses()["poses"]
    bones = {bone: "head" for pose in poses for bone in pose.get("bones", {})}
    expressions = {
        name: [{"part": "body", "morph": "blink", "weight": 1.0}]
        for pose in poses
        for name in pose.get("expressions", {})
    }
    return {"bones": bones, "expressions": expressions}


def test_turntable_has_its_frame_count_and_duration(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    summary = video(character, {"turntable": {"frames": 12}}, tmp_path / "t.mp4", fps=6)
    stream = probe(tmp_path / "t.mp4")
    assert (stream["codec_name"], stream["pix_fmt"]) == ("h264", "yuv420p")
    assert (stream["width"], stream["height"]) == SIZE
    assert stream["nb_read_frames"] == "12"
    assert float(stream["duration"]) == pytest.approx(2.0)
    assert summary["frame_count"] == 12
    assert summary["duration_seconds"] == pytest.approx(2.0)
    assert [frame["values"]["angle"] for frame in summary["frames"]] == [30.0 * i for i in range(12)]
    assert "turntable.degrees: 360.0 (bundled)" in summary["defaults"]
    assert summary["adapter"]["kind"] == "Cpu"
    assert summary["cells"][0]["recipe"]["target"].keys() == {"point"}
    encoder = summary["encoder"]
    assert encoder["ffmpeg"].startswith("ffmpeg version")
    assert encoder["x264"].startswith("core ")
    assert 'channel: "color" (bundled)' in summary["defaults"]


def test_default_poses_make_a_video_and_between_adds_interpolated_frames(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    poses = kata.default_poses()
    summary = video(character, {"poses": {"set": poses, "hold": 0}}, tmp_path / "p.mp4", mapping=default_mapping())
    assert probe(tmp_path / "p.mp4")["nb_read_frames"] == str(len(poses["poses"]))
    assert [frame["label"] for frame in summary["frames"]] == [pose["name"] for pose in poses["poses"]]
    pair = {"schema": 2, "poses": poses["poses"][:2]}
    mixed = video(
        character, {"poses": {"set": pair, "between": 3, "hold": 0}}, tmp_path / "q.mp4", mapping=default_mapping()
    )
    assert [frame["values"].get("t") for frame in mixed["frames"]] == [None, 0.25, 0.5, 0.75, None]
    assert mixed["frame_count"] == 5


def test_a_sweep_and_explicit_frames_resolve_to_labels_and_values(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    sweep = {"sweep": {"morph": {"part": "body", "morph": "blink"}, "frames": 3}}
    summary = video(character, sweep, tmp_path / "s.mp4")
    assert [frame["values"]["weight"] for frame in summary["frames"]] == [0.0, 0.5, 1.0]
    frames = [{"label": "a"}, {"label": "b", "direction": [1, 0, 0]}]
    assert [frame["label"] for frame in video(character, {"frames": frames}, tmp_path / "f.mp4")["frames"]] == [
        "a",
        "b",
    ]


def test_the_same_input_gives_the_same_bytes_on_cpu(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    first, second = (tmp_path / "1.mp4", tmp_path / "2.mp4")
    for out in (first, second):
        video(character, {"turntable": {"frames": 5}}, out)
    assert first.read_bytes() == second.read_bytes()


def test_variants_share_one_grid_and_one_camera(sample_glb: Path, tmp_path: Path) -> None:
    base, _ = kata.load(sample_glb)
    cells = [
        ("base", base),
        ("raised", kata.pose(base, {"name": "x", "joints": {"head": {"axis": [1, 0, 0], "degrees": 30}}})),
        base,
        base,
    ]
    out = tmp_path / "g.mp4"
    summary = video(cells, {"turntable": {"frames": 4}}, out)
    assert summary["size"] == [192, 192]
    assert summary["cell_size"] == list(SIZE)
    assert [(c["label"], c["row"], c["column"]) for c in summary["cells"]] == [
        ("base", 0, 0),
        ("raised", 0, 1),
        ("2", 1, 0),
        ("3", 1, 1),
    ]
    stream = probe(out)
    assert (stream["width"], stream["height"], stream["nb_read_frames"]) == (192, 192, "4")
    again = tmp_path / "g2.mp4"
    video(cells, {"turntable": {"frames": 4}}, again)
    assert out.read_bytes() == again.read_bytes()


def test_a_still_grid_is_a_comparison_sheet(sample_glb: Path, tmp_path: Path) -> None:
    base, _ = kata.load(sample_glb)
    summary = video([base, base, base], {"still": {}}, tmp_path / "sheet.png", columns=3)
    data = (tmp_path / "sheet.png").read_bytes()
    assert data.startswith(PNG)
    assert (summary["size"], summary["rows"], summary["columns"], summary["frame_count"]) == ([288, 96], 1, 3, 1)


@pytest.mark.parametrize(
    ("sequence", "kwargs", "message"),
    [
        ({"turntable": {"frames": 0}}, {}, "no frames"),
        ({"frames": []}, {}, "no frames"),
        ({"poses": {"set": {"schema": 2, "poses": []}}}, {}, "no frames"),
        ({"turntable": {}}, {"fps": 0}, "fps must be positive"),
        ({"frames": [{"direction": [0, 1, 0], "up": [0, 1, 0]}]}, {}, "frame 0"),
        ({"turntable": {}}, {"size": (8, 8)}, "too small"),
        ({"turntable": {}}, {"size": (99, 99)}, "even"),
        ({"turntable": {}}, {"channel": "chroma"}, "unknown channel"),
        ({"spin": {}}, {}, "unknown variant"),
        ({"sweep": {}}, {}, "exactly one of"),
        ({"poses": {"set": {"schema": 1, "poses": [{"name": "a"}]}}}, {}, "schema"),
    ],
)
def test_bad_inputs_say_what_to_do(
    sample_glb: Path, tmp_path: Path, sequence: dict[str, Any], kwargs: dict[str, Any], message: str
) -> None:
    character, _ = kata.load(sample_glb)
    with pytest.raises(ValueError, match=message):
        video(character, sequence, tmp_path / "e.mp4", **kwargs)


def test_a_png_out_needs_one_frame_and_a_grid_needs_a_character(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    with pytest.raises(ValueError, match="one-frame"):
        video(character, {"turntable": {}}, tmp_path / "e.png")
    with pytest.raises(ValueError, match="at least one character"):
        video([], {"still": {}}, tmp_path / "e.png")


def test_cli_writes_a_video_from_a_sequence_file_and_variants(
    sample_glb: Path, tmp_path: Path, cargo_metadata: dict[str, Any]
) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"
    sequence = tmp_path / "sequence.json"
    sequence.write_text(json.dumps({"turntable": {"frames": 3}}))
    out = tmp_path / "c.mp4"
    done = subprocess.run(  # noqa: S603
        [
            binary,
            "view",
            "video",
            str(sample_glb),
            str(out),
            f"--sequence={sequence}",
            f"--variants={json.dumps([{'label': 'other', 'file': str(sample_glb)}])}",
            "--size=[96,96]",
            "--backend=cpu",
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    summary = json.loads(done.stdout)
    assert [cell["label"] for cell in summary["cells"]] == ["in", "other"]
    assert probe(out)["nb_read_frames"] == "3"


def frame_hashes(video: Path) -> list[str]:
    output = subprocess.run(  # noqa: S603
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "framemd5", "-"],  # noqa: S607
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    return [line.split(", ")[-1] for line in output.splitlines() if not line.startswith("#")]


def pixels(image: Path, size: tuple[int, int]) -> np.ndarray:
    raw = subprocess.run(  # noqa: S603
        ["ffmpeg", "-v", "error", "-i", str(image), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],  # noqa: S607
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(size[1], size[0], 3)


def test_every_turntable_frame_differs(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    video(character, {"turntable": {"frames": 8}}, tmp_path / "t.mp4", recipe="front")
    hashes = frame_hashes(tmp_path / "t.mp4")
    assert len(hashes) == 8
    assert len(set(hashes)) == 8


def test_identical_cells_draw_identical_blocks(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    video([character] * 4, {"still": {}}, tmp_path / "s.png", label=False)
    image = pixels(tmp_path / "s.png", (192, 192))
    blocks = [image[y : y + 96, x : x + 96] for y in (0, 96) for x in (0, 96)]
    assert all(np.array_equal(blocks[0], block) for block in blocks[1:])
    assert blocks[0].std() > 0


def test_key_frames_hold_and_the_summary_maps_frames_to_holds(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    frames = [{"label": "a", "hold": 1.0}, {"label": "b"}, {"label": "c", "hold": 0.5}]
    summary = video(character, {"frames": frames}, tmp_path / "h.mp4", fps=10)
    assert [(f["index"], f["hold"]) for f in summary["frames"]] == [(0, 10), (10, 10), (20, 5)]
    assert summary["frame_count"] == 25
    assert probe(tmp_path / "h.mp4")["nb_read_frames"] == "25"
    assert "frames[1].hold: 1.0 (bundled)" in summary["defaults"]


def test_cells_can_carry_their_own_recipe(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    views = [
        {"label": name, "character": character, "recipe": name} for name in ("front", "left", "back", "three_quarter")
    ]
    summary = video(views, {"still": {}}, tmp_path / "v.png")
    assert [cell["recipe"]["direction"] for cell in summary["cells"]][:2] == [[0, 0, 1], [1, 0, 0]]
    assert [cell["label"] for cell in summary["cells"]] == ["front", "left", "back", "three_quarter"]


def test_the_figure_clears_the_label_bands(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    summary = video(character, {"still": {}}, tmp_path / "s.png", recipe="front")
    overlay = kata.default_video()["overlay"]
    band = overlay["margin"] + 8 * overlay["scale"] + 2 * overlay["padding"]
    assert summary["cells"][0]["recipe"]["margin"] >= 1 / (1 - 2 * band / SIZE[1]) - 1
    labeled = pixels(tmp_path / "s.png", SIZE)
    figure = np.any(labeled != labeled[0, 0], axis=2)
    assert figure[band:-band].any()
    assert not figure[: band - 1].any()


def test_a_failed_render_leaves_no_file_behind(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    out = tmp_path / "x.mp4"
    with pytest.raises(ValueError, match="frame 0"):
        video(character, {"frames": [{"direction": [0, 1, 0], "up": [0, 1, 0]}]}, out)
    lacking = {"name": "p", "morphs": [{"part": "nope", "morph": "m", "weight": 1}]}
    with pytest.raises(ValueError, match="lacks"):
        video(character, {"turntable": {"pose": lacking}}, out)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["in.glb"]


def test_the_bundled_video_values_are_queryable() -> None:
    bundled = kata.default_video()
    assert {"fps", "size", "hold", "encoder", "overlay"} <= bundled.keys()


def test_cli_refuses_stdout_for_the_video_and_prints_the_bundled_values(
    sample_glb: Path, cargo_metadata: dict[str, Any]
) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"
    refused = subprocess.run(  # noqa: S603
        [binary, "view", "video", str(sample_glb), "-", '--sequence={"still": {}}'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 2
    assert "not -" in refused.stderr
    bundled = subprocess.run([binary, "view", "video-defaults"], capture_output=True, check=True, text=True)  # noqa: S603
    assert json.loads(bundled.stdout) == kata.default_video()


def test_clay_beside_toon_is_two_cells_of_one_character(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    out = tmp_path / "side.png"
    summary = kata.render_video(
        [("toon", character, "front"), ("clay", character, {"base": "front", "clay": True})],
        {"still": {}},
        out,
        backend="cpu",
        size=SIZE,
    )
    assert [cell["recipe"]["clay"] for cell in summary["cells"]] == [False, True]
    assert out.read_bytes().startswith(PNG)
