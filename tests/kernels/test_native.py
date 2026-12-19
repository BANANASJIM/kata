from pathlib import Path

import numpy as np
import pytest

from kata import _kata as native


def triangle(z: float = 0.0) -> native.Part:
    return native.Part([[0, 0, z], [1, 0, z], [0, 1, z]], [[0, 1, 2]], point_ids=[17, 42, 91])


def triangle_dict(z: float = 0.0) -> dict[str, object]:
    return {"positions": [[0, 0, z], [1, 0, z], [0, 1, z]], "indices": [[0, 1, 2]], "point_ids": [17, 42, 91]}


def test_vertex_normals() -> None:
    mesh = triangle()
    normals = native.kernel_vertex_normals(mesh.positions, mesh.indices)
    assert normals.dtype == np.float32
    np.testing.assert_array_equal(normals, [[0, 0, 1]] * 3)


def test_vertex_normals_smooth_across_equal_position_seams() -> None:
    positions = [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]]
    faces = [[0, 1, 2], [3, 4, 5]]
    normals = native.kernel_vertex_normals(positions, faces)
    np.testing.assert_allclose(normals[0], normals[3])
    np.testing.assert_allclose(normals[2], normals[4])
    assert normals[0, 0] > 0
    assert normals[0, 2] > 0
    np.testing.assert_allclose(normals[[1, 5]], [[0, 0, 1], [1, 0, 0]], atol=1e-6)


@pytest.mark.gpu
def test_kernels_ignore_pending_recipe() -> None:
    mesh = triangle().replace(recipe=[{"op": "freeform", "params": {"name": "pending"}, "stash": {"pending": True}}])
    binding = native.kernel_connect_bind(mesh, {}, {})
    out, _ = native.kernel_connect_follow(mesh, {}, binding)
    assert not out.recipe
    drawn = native.kernel_render({"front": triangle_dict()}, [0, 0], size=(64, 64))
    assert not any("pending freeform" in warning for warning in drawn["report"]["warnings"])
    assert mesh.recipe


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="settings"):
        native.kernel_soft_solve({}, {})


@pytest.mark.gpu
def test_render_preserves_pick_paths() -> None:
    drawn = native.kernel_render({"body/front": triangle_dict()}, [0, 0], size=(64, 64))
    assert drawn["parts"] == ["body/front"]
    hits = drawn["id"][drawn["id"][..., 0] >= 0]
    assert len(hits) > 0
    assert set(hits[:, 0].tolist()) == {0}
    assert set(hits[:, 1].tolist()) == {0}


@pytest.mark.solver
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


def test_kernel_import_not_in_legacy_exports_and_rejects_bad_bytes(tmp_path: Path) -> None:
    assert "kernel_import" not in native.__all__
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"not a 3d file")
    with pytest.raises(ValueError, match="unrecognized file"):
        native.kernel_import(bad)
