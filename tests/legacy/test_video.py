import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_anatomy import face

pytestmark = pytest.mark.gpu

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


def frame_hashes(video: Path) -> list[str]:
    output = subprocess.run(  # noqa: S603
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "framemd5", "-"],  # noqa: S607
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    return [line.split(", ")[-1] for line in output.splitlines() if not line.startswith("#")]


def turn(character: kata.Character, steps: int) -> list[kata.Render]:
    camera = kata.frame(character, [0, 0])
    return [kata.render(character, camera.replace(orbit=[150 * i / steps, 20]), size=SIZE) for i in range(steps)]


@pytest.mark.external
def test_frames_play_in_order_at_their_rate(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    frames = turn(character, 8)
    summary = kata.video(frames, tmp_path / "t.mp4", fps=4)
    stream = probe(tmp_path / "t.mp4")
    assert (stream["codec_name"], stream["pix_fmt"]) == ("h264", "yuv420p")
    assert (stream["width"], stream["height"], stream["nb_read_frames"]) == (*SIZE, "8")
    assert (summary["frame_count"], summary["duration_seconds"], summary["size"]) == (8, 2.0, list(SIZE))
    assert len(set(frame_hashes(tmp_path / "t.mp4"))) == len({frame.color.tobytes() for frame in frames}) > 1
    assert summary["encoder"]["codec"] == "libx264"
    assert summary["encoder"]["ffmpeg"]


@pytest.mark.external
def test_a_repeated_picture_holds_and_the_bundled_rate_is_named(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    first, second = turn(character, 2)
    summary = kata.video([first] * 3 + [second], tmp_path / "h.mp4")
    hashes = frame_hashes(tmp_path / "h.mp4")
    assert len(hashes) == 4
    assert len(set(hashes[:3])) == 1
    assert hashes[3] != hashes[0]
    assert [line for line in summary["defaults"] if line.startswith("fps:")]


@pytest.mark.external
def test_the_same_frames_give_the_same_bytes(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    frames = turn(character, 3)
    for name in ("1.mp4", "2.mp4"):
        kata.video(frames, tmp_path / name)
    assert (tmp_path / "1.mp4").read_bytes() == (tmp_path / "2.mp4").read_bytes()


@pytest.mark.external
def test_sheets_and_arrays_are_frames_too(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    frames = turn(character, 2)
    sheets = [kata.sheet([frame, frame], channel="id")[0] for frame in frames]
    summary = kata.video([*sheets, np.zeros((96, 192, 3), np.float32)], tmp_path / "s.mp4")
    assert summary["size"] == [192, 96]
    assert probe(tmp_path / "s.mp4")["nb_read_frames"] == "3"


BLACK = np.zeros((96, 96, 3), np.uint8)


@pytest.mark.parametrize(
    ("frames", "out", "kwargs", "message"),
    [
        ([], "e.mp4", {}, "at least one picture"),
        ([np.zeros((96, 96), np.uint8)], "e.mp4", {}, "height, width, 3"),
        ([np.zeros((95, 96, 3), np.uint8)], "e.mp4", {}, "even"),
        ([BLACK, np.zeros((96, 98, 3), np.uint8)], "e.mp4", {}, "one size"),
        ([BLACK], "e.mp4", {"fps": 0}, "fps must be positive"),
        ([BLACK], "e.png", {}, "sheet"),
        ([BLACK], "e.mp4", {"channel": "chroma"}, "chroma"),
    ],
)
def test_bad_frames_say_what_to_do(
    tmp_path: Path, frames: list[Any], out: str, kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        kata.video(frames, tmp_path / out, **kwargs)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.external
def test_heads_turn_together_each_framed_on_its_own(tmp_path: Path) -> None:
    ch = face()
    part = ch.part("head.face")
    other = ch.with_part("head.face", part.replace(positions=part.positions + np.array([1, 2, 3])))
    heads = (ch, other)
    cameras = [kata.frame(c, part="head.face") for c in heads]
    first, second = (camera.look_at for camera in cameras)
    assert first is not None
    assert second is not None
    np.testing.assert_allclose(np.subtract(second, first), [1, 2, 3], atol=1e-5)
    assert cameras[0].height == pytest.approx(cameras[1].height, rel=1e-5)
    sides = [[0, 0], [90, 0], [180, 0], [0, 89]]
    frames = []
    for side in sides:
        cells = [kata.render(c, cam.replace(direction=side), size=SIZE) for c, cam in zip(heads, cameras, strict=True)]
        assert all(np.count_nonzero(cell.id[..., 0] >= 0) > 0 for cell in cells)
        image, layout = kata.sheet(cells, labels=["a", "b"])
        frames.append(image)
    summary = kata.video(frames, tmp_path / "orbit.mp4", fps=2)
    assert int(probe(tmp_path / "orbit.mp4")["nb_read_frames"]) == summary["frame_count"] == len(sides)
    assert [cell["rect"] for cell in layout["cells"]] == [[0, 0, *SIZE], [SIZE[0], 0, *SIZE]]
