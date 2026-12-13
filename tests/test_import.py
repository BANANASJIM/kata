import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

import kata

MMD_UNIT = 0.08
HEIGHT_UNITS = 10.0


def text(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<i", len(raw)) + raw


def pmx() -> bytes:
    out = b"PMX " + struct.pack("<f", 2.0) + bytes([8, 1, 0, 1, 1, 1, 1, 1, 1])
    out += b"".join(text(name) for name in ["m", "", "", ""])
    vertices = [(0, 0, 0), (1, 0, 0), (0, HEIGHT_UNITS, 0)]
    out += struct.pack("<i", len(vertices))
    for vertex in vertices:
        out += struct.pack("<3f3f2f", *vertex, 0, 0, -1, 0, 0) + bytes([0, 0]) + struct.pack("<f", 1)
    out += struct.pack("<i", 3) + bytes([0, 1, 2]) + struct.pack("<i", 0)
    out += (
        struct.pack("<i", 1) + text("skin") + text("") + struct.pack("<4f", 1, 1, 1, 1) + struct.pack("<7f", *[0] * 7)
    )
    out += bytes([0]) + struct.pack("<5f", *[0] * 5) + struct.pack("<bb", -1, -1) + bytes([0, 1, 0]) + text("")
    out += struct.pack("<i", 3)
    out += struct.pack("<i", 1) + text("root") + text("") + struct.pack("<3f", 0, 0, 0) + struct.pack("<b", -1)
    out += struct.pack("<i", 0) + struct.pack("<H", 0) + struct.pack("<3f", 0, 1, 0)
    return out + struct.pack("<iiii", 0, 0, 0, 0)


def height(character: kata.Character) -> float:
    return float(max(character.part(path).positions[:, 1].max() for path in character.parts()))


@pytest.fixture
def model(tmp_path: Path) -> Path:
    file = tmp_path / "model.pmx"
    file.write_bytes(pmx())
    return file


def test_load_takes_the_pmx_unit_and_reports_it(model: Path) -> None:
    character, report = kata.load(model)
    assert height(character) == pytest.approx(HEIGHT_UNITS * MMD_UNIT)
    assert any("1 MMD unit = 0.08 m" in note for note in report.defaults)
    larger, report = kata.load(model, mmd_unit_meters=0.1)
    assert height(larger) == pytest.approx(HEIGHT_UNITS * 0.1)
    assert any("1 MMD unit = 0.1 m" in note for note in report.defaults)


def test_every_file_reading_cli_verb_takes_the_unit(model: Path, tmp_path: Path, binary: Path) -> None:
    out = tmp_path / "out.glb"
    done = subprocess.run(  # noqa: S603
        [binary, "model", "convert", model, out, "--mmd_unit_meters=0.1"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert height(kata.load(out)[0]) == pytest.approx(HEIGHT_UNITS * 0.1)
    listed = subprocess.run(  # noqa: S603
        [binary, "part", "get", model, "--path=skin", "--field=positions", "--mmd_unit_meters=0.2"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert listed.returncode == 0, listed.stderr
    assert np.isclose(json.loads(listed.stdout)[2][1], HEIGHT_UNITS * 0.2)
    fields = subprocess.run(  # noqa: S603
        [binary, "part", "get", model, "--path=skin"], capture_output=True, text=True, check=False
    )
    assert fields.returncode == 0, fields.stderr
    assert "material" in json.loads(fields.stdout)
    refused = subprocess.run(  # noqa: S603
        [binary, "surface", "profile", "--mmd_unit_meters=0.1"], capture_output=True, text=True, check=False
    )
    assert refused.returncode == 2
