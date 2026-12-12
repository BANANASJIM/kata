import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_check import crossed

PNG = b"\x89PNG\r\n\x1a\n"
CHANNELS = {"color": (4, np.uint8), "depth": (None, np.float32), "normal": (3, np.float32), "id": (2, np.int32)}


def test_every_channel_has_its_shape_and_the_ids_map_to_parts(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    render = kata.render(character, "front", size=(64, 64))
    assert set(render.channels) == set(CHANNELS)
    for name, (width, dtype) in CHANNELS.items():
        array = render.channels[name]
        assert array.dtype == dtype
        assert array.shape == (64, 64) + (() if width is None else (width,))
    ids = render.channels["id"]
    hit = ids[..., 0] >= 0
    assert hit.any()
    assert set(np.unique(ids[hit][:, 0])) <= set(range(len(render.parts)))
    assert sum(render.pixels.values()) == hit.sum()
    assert np.isfinite(render.channels["depth"][hit]).all()
    assert render.png("color").startswith(PNG)


def test_rendering_twice_gives_identical_bytes(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    first, second = (kata.render(character, "three_quarter", size=(64, 64)) for _ in range(2))
    for name in CHANNELS:
        assert first.png(name) == second.png(name)
        assert np.array_equal(first.channels[name], second.channels[name], equal_nan=True)


def test_a_pose_moves_the_pixels(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    nod = {"name": "nod", "joints": {"head": {"axis": [0, 0, 1], "degrees": 90}}}
    rest = kata.render(character, "front", size=(64, 64), channels=["id"])
    nodded = kata.render(character, "front", pose=nod, size=(64, 64), channels=["id"])
    assert not np.array_equal(rest.channels["id"], nodded.channels["id"])


def test_a_part_or_a_finding_frames_the_view_and_a_crop_is_a_window(sample_glb: Path) -> None:
    character = crossed(sample_glb)
    finding = next(f for f in kata.check(character)["findings"] if f["kind"] == "intersection")
    framed = kata.render(character, "detail", at=finding["at"], radius=2 * finding["size"], size=(64, 64))
    assert framed.pixels
    only = kata.render(character, "front", part="hair.tail", isolate=True, size=(64, 64))
    assert only.parts == ["hair.tail"]
    window = kata.render(character, "front", size=(64, 64), crop=(8, 16, 32, 16))
    assert window.channels["color"].shape == (16, 32, 4)
    assert kata.render(character, "front", size=(64, 64)).channels["id"][16:32, 8:40].tolist() == (
        window.channels["id"].tolist()
    )


def test_bad_inputs_say_what_to_do(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    with pytest.raises(ValueError, match="matches no part; parts: body"):
        kata.render(character, "front", part="cape")
    with pytest.raises(ValueError, match="at needs radius"):
        kata.render(character, "front", at=(0, 0, 0))
    with pytest.raises(ValueError, match="no recipe nope; bundled: back, detail"):
        kata.render(character, "nope")
    with pytest.raises(ValueError, match="unknown channel"):
        kata.render(character, "front", channels=["albedo"])


def test_cli_writes_a_png_and_reports_pixels_per_part(
    sample_glb: Path, tmp_path: Path, cargo_metadata: dict[str, Any]
) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"
    out = tmp_path / "id.png"
    done = subprocess.run(  # noqa: S603
        [
            binary,
            "view",
            "render",
            str(sample_glb),
            str(out),
            "--recipe=left",
            "--channel=id",
            "--size=32x32",
            "--part=hair",
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    assert out.read_bytes().startswith(PNG)
    summary = json.loads(done.stdout)
    assert summary["size"] == [32, 32]
    assert {part["path"] for part in summary["parts"]} == {"body", "hair.bangs", "hair.tail"}


@pytest.mark.local_resource
def test_perlica_front_closeup_and_a_framed_finding(tmp_path: Path) -> None:
    character, _ = kata.load(os.environ["KATA_PERLICA_GLB"])
    mapping = json.loads((Path(__file__).parent / "data" / "perlica-mapping.json").read_text())
    findings = [f for f in kata.check(character, mapping=mapping)["findings"] if f["kind"] == "intersection"]
    finding = max(findings, key=lambda f: f["count"])
    shots = {
        "front": {"recipe": "front"},
        "face": {"recipe": "face_closeup"},
        "finding": {"recipe": "detail", "at": finding["at"], "radius": max(2 * finding["size"], 0.03)},
    }
    for name, shot in shots.items():
        start = time.perf_counter()
        render = kata.render(character, **shot)
        seconds = time.perf_counter() - start
        (tmp_path / f"{name}.png").write_bytes(render.png("color"))
        hit = int((render.channels["id"][..., 0] >= 0).sum())
        top = sorted(render.pixels.items(), key=lambda item: -item[1])[:3]
        print(name, f"{seconds * 1000:.0f}ms", hit, "px", top)  # noqa: T201
        assert hit > 0
