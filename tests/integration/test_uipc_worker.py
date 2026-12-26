"""Worker transport and continuation without CUDA."""

import importlib.util
import io
import json
import struct
import sys
import zlib
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest


@pytest.fixture(scope="module")
def worker() -> Iterator[ModuleType]:
    path = Path(__file__).resolve().parents[2] / "crates/kata-uipc/worker/uipc_worker.py"
    spec = importlib.util.spec_from_file_location("uipc_worker_test", path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        del sys.modules[spec.name]


def request(*, encoding: str = "utf-8", version: int = 1, trailing: bytes = b"", **override: Any) -> bytes:  # noqa: ANN401
    data = struct.pack("<IId", 3, 7, 0.25) + trailing
    indices = {"offset": 0, "count": 0, "dtype": "<u4"}
    floats = {"offset": 0, "count": 0, "dtype": "<f8"}
    problem = {
        "bodies": [],
        "attachments": [],
        "links": indices,
        "link_params": floats,
        "pairs": {**indices, "count": 2, **override},
        "pair_friction": {**floats, "offset": 8, "count": 1},
    }
    header = json.dumps({"version": version, "problem": problem}).encode(encoding)
    payload = header + data
    return struct.pack("<III", 8 + len(payload), len(header), zlib.adler32(payload)) + payload


def test_stream_boundaries_and_numpy_views(worker: ModuleType) -> None:
    frame = request()
    stream = io.BytesIO(frame * 2)
    for _ in range(2):
        p = worker._read_frame(stream)["problem"]  # noqa: SLF001
        assert p["pairs"].dtype == np.dtype("<u4")
        assert not p["pairs"].flags.owndata
        np.testing.assert_array_equal(p["pairs"], [[3, 7]])
        np.testing.assert_array_equal(p["pair_friction"], [0.25])
    assert worker._read_frame(stream) is None  # noqa: SLF001
    for end in range(1, len(frame)):
        with pytest.raises(EOFError):
            worker._read_frame(io.BytesIO(frame[:end]))  # noqa: SLF001


def test_reject_bad_descriptors_corruption_and_oversize(worker: ModuleType) -> None:
    corrupt = bytearray(request())
    corrupt[-1] ^= 1
    for frame in (
        request(count=1),
        request(count=-2),
        request(count=100),
        request(offset=1),
        request(version=0),
        request(dtype="<i4"),
        request(trailing=b"!"),
        bytes(corrupt),
        struct.pack("<I", worker.FRAME_LIMIT + 1),
        struct.pack("<III", 10, 20, 0),
    ):
        with pytest.raises(ValueError, match=r"descriptor|version|checksum|length|trailing|buffer"):
            worker._read_frame(io.BytesIO(frame))  # noqa: SLF001


@pytest.mark.parametrize("encoding", ["utf-16", "utf-32", "utf-16-le", "utf-32-be"])
def test_header_requires_utf8_even_with_valid_checksum(worker: ModuleType, encoding: str) -> None:
    with pytest.raises((UnicodeDecodeError, json.JSONDecodeError)):
        worker._read_frame(io.BytesIO(request(encoding=encoding)))  # noqa: SLF001


def test_replies_are_packed_little_endian(worker: ModuleType) -> None:
    points = np.array([[-0.0, np.nextafter(0, 1), np.pi]], dtype=">f8")
    stream = io.BytesIO()
    worker._write_frame(stream, {"positions": [points, points[:0]]})  # noqa: SLF001
    raw = stream.getvalue()
    size, length, checksum = struct.unpack_from("<III", raw)
    assert size == len(raw) - 4
    assert checksum == zlib.adler32(raw[12:])
    header = json.loads(raw[12 : 12 + length])
    assert header["reply"]["positions"] == [
        {"offset": 0, "count": 3, "dtype": "<f8"},
        {"offset": 24, "count": 0, "dtype": "<f8"},
    ]
    assert raw[12 + length :] == struct.pack("<ddd", *points[0])


def test_horn_pair_preserves_length_through_half_turn(worker: ModuleType) -> None:
    start = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
    mid = worker._interpolate(start, start[::-1], 0.5)  # noqa: SLF001
    assert np.linalg.norm(mid[1] - mid[0]) == pytest.approx(2.0)
    assert mid[0, 0] == pytest.approx(0.0)
    np.testing.assert_allclose(worker._interpolate(start, start * 2, 0.5), start * 1.5)  # noqa: SLF001


@pytest.mark.parametrize("limit", [0, 1])
def test_rejected_motion_never_becomes_warm_start(
    worker: ModuleType, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    body = {"kind": "Soft", "start": np.zeros((1, 3)), "target": np.ones((1, 3)), "pin_groups": []}
    history = []

    def trial(problem: dict[str, Any], _config: dict[str, Any]) -> dict[str, Any]:
        b = problem["bodies"][0]
        history.append((b["start"][0, 0], b["target"][0, 0]))
        ok = len(history) != 2
        return {
            "converged": ok,
            "positions": [b["target"] if ok else b["target"] * 100],
            "newton_steps": 3,
            "retries": 1,
        }

    monkeypatch.setattr(worker, "_equilibrium", trial)
    result = worker.solve_problem({"bodies": [body]}, {"continuation_steps": 3, "max_bisections": limit})
    assert result["bisections"] == limit
    assert result["retries"] == len(history)
    assert result["newton_steps"] == 3 * len(history)
    assert result["converged"] is bool(limit)
    assert result["target_fraction"] == (1.0 if limit else 2 / 3)
    expected = [(0.0, 1 / 3), (1 / 3, 2 / 3)]
    if limit:
        expected.extend([(1 / 3, 0.5), (0.5, 2 / 3), (2 / 3, 1.0)])
    np.testing.assert_allclose(history, expected)


def test_barycentric_residual_includes_reactions_at_shared_nodes(worker: ModuleType) -> None:
    class Body:
        def __init__(self, x: np.ndarray) -> None:
            self.x = x
            self.fixed_mask = np.zeros(len(x), dtype=bool)
            self.external = np.zeros_like(x)

        def positions(self) -> np.ndarray:
            return self.x

        def add_force(self, nodes: np.ndarray, force: np.ndarray) -> None:
            np.add.at(self.external, nodes, force)

    x = np.array([[0.1, 0.1, 0.02]])
    y = np.array([[0.0, 0, 0], [0.2, 0, 0], [0, 0.2, 0]])
    bodies = [Body(x), Body(y)]
    targets = np.array([[0, 1], [0, 2]])
    weights = np.array([[0.3, 0.7], [0.6, 0.4]])
    stiffness, implicit = 1000.0, 40.0
    stitch = worker._BarycentricStitch(0, 1, np.array([0, 0]), targets, weights, stiffness, implicit)  # noqa: SLF001
    stitch.initialize(bodies)
    for step in range(3):
        y[0, 1] += 0.01
        x[0, 2] /= 2
        # Compare the actual pair springs and applied loads to the requested point-edge energy gradient.
        missing = [-b.external.copy() for b in bodies]
        for nodes, w in zip(targets, weights, strict=True):
            desired = stiffness * (x[0] - w @ y[nodes])
            pairs = implicit * (x[0] - y[nodes])
            missing[0][0] -= desired - w @ pairs
            missing[1][nodes] += w[:, None] * (desired - pairs)
        peak = max(np.linalg.norm(force, axis=1).max() for force in missing)
        residual = worker._update_stitches(bodies, [x, y], [stitch])  # noqa: SLF001
        assert residual == pytest.approx(peak), step
