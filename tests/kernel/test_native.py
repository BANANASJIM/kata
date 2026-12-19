import json

import numpy as np
import pytest

from kata import _kata as native


def triangle(z: float = 0.0) -> native.Part:
    return native.Part([[0, 0, z], [1, 0, z], [0, 1, z]], [[0, 1, 2]], point_ids=[17, 42, 91])


def test_normals() -> None:
    normals = native.kernel_normals(triangle())
    assert normals.dtype == np.float32
    np.testing.assert_array_equal(normals, [[0, 0, 1]] * 3)


def test_follow() -> None:
    mesh = triangle()
    links = native.kernel_bind(mesh, [mesh], [{"support": "label", "point_ids": [42]}])
    positions, notes = native.kernel_follow(mesh, [triangle(1)], json.loads(json.dumps(links)))
    assert notes["bound"] == 1
    assert positions.dtype == np.float32
    np.testing.assert_allclose(positions[1], [1, 0, 1])


def test_invalid_inputs() -> None:
    with pytest.raises(native.KataError):
        native.kernel_soft_solve({}, {})
    with pytest.raises(native.KataError):
        native.kernel_bind(triangle(), [], [])


def test_render_preserves_pick_paths() -> None:
    image = native.kernel_render({"front": triangle()}, [0, 0], size=(64, 64), channels=["color"])
    assert native.pick(image, rect=(0, 0, 64, 64))["faces"] == {"front": [0]}


def test_soft_solve_from_attributes() -> None:
    mesh = triangle()
    film = mesh.replace(
        attributes={
            "soft_rest_m": mesh.positions,
            "soft_moduli_n_m": {"values": [[2.0, 5.0]], "level": "part"},
        }
    )
    settings = {"bodies": {"film": {"fixed": [17, 42]}}, "iterations": 100, "tolerance_n": 1e-7, "threads": 1}
    result = native.kernel_soft_solve(settings, {"film": film})
    assert "film" in result["bodies"]
