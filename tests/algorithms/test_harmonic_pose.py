"""Surface-only handle influence, rigid blending and recipe replay."""

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import kata
from kata.algorithms import deform, source


def _ribbon(path: list[tuple[float, float]]) -> kata.Geometry:
    points = [[x, y, z] for x, y in path for z in (0, 0.01)]
    faces = [[i, i + 1, i + 3, i + 2] for i in range(0, len(points) - 2, 2)]
    return kata.Geometry.polygons(points, faces, 4)


def _partition(weights: NDArray[np.float32]) -> None:
    assert weights.dtype == np.float32
    assert np.all((weights >= 0) & (weights <= 1))
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-7)


def test_empty_face_table_is_not_a_surface() -> None:
    points = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [])
    with pytest.raises(ValueError, match="geodesic weights need a polygon surface"):
        deform.geodesic_weights(points, {"tip": [0]})
    with pytest.raises(ValueError, match="geodesic weights need a polygon surface"):
        deform.harmonic_pose(points, {"tip": {"ids": [0]}})


def test_two_millimetre_gap_does_not_connect_a_folded_ribbon() -> None:
    # The return branch extends behind the anchor line. Its far end is 2 mm from the moving tip.
    strip = _ribbon([(0, 0.1), (0, 0.05), (0, 0), (0.002, 0), (0.002, 0.05), (0.002, 0.1)])
    seeds = {"tip": [0, 1], "base": [4, 5]}
    for band in (None, 0.01):
        result = deform.geodesic_weights(strip, seeds, geodesic_band_m=band)
        assert not result["warnings"]
        w = result["weights"]
        _partition(w)
        np.testing.assert_array_equal(w[:2], [[1, 0]] * 2)
        np.testing.assert_array_equal(w[4:], [[0, 1]] * 8)
        assert np.all((w[2:4] > 0.4) & (w[2:4] < 0.6))
    moved, report = deform.harmonic_pose(
        strip, {"tip": {"ids": [0, 1], "turn": {"axis": "z", "degrees": 90}}, "base": {"ids": [4, 5]}}
    )
    np.testing.assert_array_equal(moved.point["position"][4:], strip.point["position"][4:])
    np.testing.assert_allclose(moved.point["position"][0], [-0.1, 0, 0], atol=1e-7)
    assert -0.05 < moved.point["position"][2, 0] < -0.02
    assert report["handles"] == list(seeds)
    assert report["max_move_m"] == pytest.approx(np.sqrt(0.02))
    assert (report["min_weight"], report["max_weight"], report["warnings"]) == (0, 1, [])


def test_named_seeds_stable_ids_and_three_way_partition() -> None:
    strip = _ribbon([(x, 0) for x in range(7)]).replace(
        point={"id": np.arange(100, 114)},
        face={"region/start": [True, False, False, False, False, False]},
        edge={"point": [[6, 7]], "region/middle": [True]},
        whole={"landmarks": {"end": {"face": 5, "triangle": 1, "barycentric": [0, 0, 1]}}},
    )
    result = deform.geodesic_weights(strip, {"a": "region/start", "b": "middle", "c": "end"})
    expected = deform.geodesic_weights(strip, {"a": "start", "b": "region/middle", "c": [112]})
    assert result["handles"] == ["a", "b", "c"]
    np.testing.assert_array_equal(result["ids"], strip.point["id"])
    weights = result["weights"]
    _partition(weights)
    np.testing.assert_array_equal(weights, expected["weights"])
    np.testing.assert_array_equal(weights[[0, 3, 6, 7, 12]], np.eye(3)[[0, 0, 1, 1, 2]])
    assert 0 < weights[10, 1] < 1


def test_geodesic_band_grows_seeds_without_pinning_the_whole_strip() -> None:
    strip = _ribbon([(x, 0) for x in range(6)])
    seeds = {"a": [0, 1], "b": [10, 11]}
    soft = deform.geodesic_weights(strip, seeds)["weights"]
    band = deform.geodesic_weights(strip, seeds, geodesic_band_m=1.1)["weights"]
    cells = deform.geodesic_weights(strip, seeds, mode="voronoi")["weights"]
    assert 0 < soft[2, 1] < 1
    np.testing.assert_array_equal(band[:4, 0], 1)
    np.testing.assert_array_equal(band[-4:, 0], 0)
    assert np.all((band[4:8] > 0) & (band[4:8] < 1))
    np.testing.assert_array_equal(cells, np.eye(2)[[0] * 6 + [1] * 6])


def _seam() -> kata.Geometry:
    return kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 1, 2], [3, 5, 4]],
        point_ids=[10, 20, 30, 40, 50, 60],
    ).replace(corner={"uv": [[0, 0], [1, 0], [0, 1], [0, 0], [1, 0], [1, 1]]})


def test_split_id_seam_is_continuous_and_welding_is_optional() -> None:
    mesh = _seam()
    seeds = {"base": [10], "tip": [60]}
    w = deform.geodesic_weights(mesh, seeds)["weights"]
    np.testing.assert_array_equal(w[1:3], w[3:5])
    np.testing.assert_allclose(w[1:3], 0.5)
    split = deform.geodesic_weights(mesh, seeds, weld=False)["weights"]
    np.testing.assert_array_equal(split, np.eye(2)[[0] * 3 + [1] * 3])
    out, _ = deform.harmonic_pose(mesh, {"base": {"ids": [10]}, "tip": {"ids": [60], "translation": [0, 0, 1]}})
    np.testing.assert_array_equal(out.point["position"][1:3], out.point["position"][3:5])
    np.testing.assert_allclose(out.point["position"][1:5, 2], 0.5)
    np.testing.assert_array_equal(out.point["id"], mesh.point["id"])
    np.testing.assert_array_equal(out.face["id"], mesh.face["id"])
    for key in ("point", "uv"):
        np.testing.assert_array_equal(out.corner[key], mesh.corner[key])


def test_single_handle_leaves_unseeded_and_isolated_points_in_place() -> None:
    mesh = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0.002], [1, 0, 0.002], [0, 1, 0.002], [3, 0, 0]],
        [[0, 1, 2], [3, 4, 5]],
    )
    w = deform.geodesic_weights(mesh, {"a": [0]})
    np.testing.assert_array_equal(w["weights"][:, 0], [1, 1, 1, 0, 0, 0, 0])
    out, report = deform.harmonic_pose(mesh, {"a": {"ids": [0], "translation": [0, 0, 0.1]}})
    assert "unseeded" in report["warnings"][0]
    np.testing.assert_array_equal(out.point["position"][3:], mesh.point["position"][3:])
    np.testing.assert_allclose(out.point["position"][:3, 2], 0.1)


def test_degenerate_triangles_and_nonmanifold_fin_are_stable() -> None:
    mesh = kata.Geometry.polygons(
        [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, -1, 0], [1, 0, 0]],
        [[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 0, 4]],
    )
    result = deform.geodesic_weights(mesh, {"a": [0], "b": [1]})
    _partition(result["weights"])
    np.testing.assert_allclose(result["weights"][4], [0.5, 0.5], atol=1e-6)
    band = deform.geodesic_weights(mesh, {"a": [0], "b": [1]}, geodesic_band_m=0.5)
    _partition(band["weights"])
    assert "edge distances" in band["warnings"][0]


@pytest.mark.parametrize("degrees", [90, 150])
def test_twist_keeps_circular_sections_and_rotates_split_normals(degrees: int) -> None:
    sides = 16
    rings = np.arange(5 * sides).reshape(-1, sides)
    a = np.arange(sides) * (2 * np.pi / sides)
    points = [[np.cos(t), np.sin(t), z] for z in range(5) for t in a]
    right = np.roll(rings, -1, axis=1)
    faces = np.stack([rings[:-1], right[:-1], right[1:], rings[1:]], axis=-1)
    mesh = kata.Geometry.polygons(points, faces.reshape(-1, 4), 4)
    normals = mesh.point["position"].copy()
    normals[:, 2] = 0
    corners = mesh.corner["point"]
    authored = normals[corners]
    mesh = mesh.replace(
        point={"outline_normal": normals, "rest": points},
        corner={"normal": authored, "shading_normal": -authored},
    )
    handles = {"base": {"ids": rings[0]}, "tip": {"ids": rings[-1], "turn": {"z": degrees}}}
    moved, _ = deform.harmonic_pose(mesh, handles)
    xyz = moved.point["position"]
    np.testing.assert_allclose(np.linalg.norm(xyz[:, :2], axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(xyz[:, 2], mesh.point["position"][:, 2], atol=1e-6)
    half = np.radians(degrees / 2)
    np.testing.assert_allclose(xyz[rings[2, 0]], [np.cos(half), np.sin(half), 2], atol=1e-6)
    expected = xyz.copy()
    expected[:, 2] = 0
    np.testing.assert_allclose(moved.point["outline_normal"], expected, atol=1e-6)
    np.testing.assert_allclose(moved.corner["normal"], expected[corners], atol=1e-6)
    np.testing.assert_allclose(moved.corner["shading_normal"], -expected[corners], atol=1e-6)
    np.testing.assert_array_equal(moved.point["rest"], mesh.point["rest"])
    unturned, _ = deform.harmonic_pose(mesh, handles, update_normals=False)
    np.testing.assert_array_equal(unturned.corner["normal"], authored)
    np.testing.assert_array_equal(unturned.point["outline_normal"], normals)


def test_rigid_transforms_share_the_model_frame_and_xyz_order() -> None:
    mesh = _seam()
    turn = [[0, -1, 0, 4], [0, 0, -1, 2], [1, 0, 0, -2], [0, 0, 0, 1]]
    expected = mesh.point["position"] @ np.array(turn)[:3, :3].T + [4, 2, -2]
    for transform in (
        {"matrix": turn},
        {"turn": turn},
        {"translation": [4, 2, -2], "turn": {"y": -90, "x": 90}},
        {"translation": [4, 2, -2], "rotation": [90, -90, 0]},
    ):
        moved, report = deform.harmonic_pose(mesh, {"all": {"ids": [10], **transform}})
        np.testing.assert_allclose(moved.point["position"], expected, atol=1e-6)
        assert report["min_weight"] == report["max_weight"] == 1.0


@pytest.mark.parametrize("key", ["matrix", "turn"])
def test_rigid_matrix_rejects_a_separate_pivot(key: str) -> None:
    matrix = [[0, -1, 0, 4], [1, 0, 0, 2], [0, 0, 1, -2], [0, 0, 0, 1]]
    with pytest.raises(ValueError, match="pivot"):
        deform.harmonic_pose(_seam(), {"tip": {"ids": [10], key: matrix, "pivot": [1, 2, 3]}})


def test_mirror_requires_a_side_in_a_handle_name() -> None:
    mesh = _ribbon([(-1, 0), (0, 0), (1, 0)]).replace(face={"region/end.L": [False, True]})
    with pytest.raises(ValueError, match="mirror: no name says a side"):
        deform.harmonic_pose(mesh, {"tip": {"region": "end.L", "turn": {"z": 30}}}, mirror=True)


@pytest.mark.parametrize("named", [True, False])
def test_reflected_handle_pivot_translation_and_rotation(*, named: bool) -> None:
    mesh = _ribbon([(x, 0) for x in range(-3, 4)]).replace(
        face={"region/end.L": [False] * 5 + [True], "region/end.R": [True] + [False] * 5},
    )
    seed = {"region": "end.L"} if named else {"ids": [10, 11, 12, 13]}
    handle = {**seed, "pivot": [1, 0, 0], "turn": {"axis": [0, 0, 1], "degrees": 90}, "translation": [1, 2, 0]}
    moved, report = deform.harmonic_pose(mesh, {"bend.L": handle, "center": {"ids": [6, 7]}}, mirror=True)
    pos = moved.point["position"].reshape(-1, 2, 3)
    assert set(report["handles"]) == {"bend.L", "bend.R", "center"}
    np.testing.assert_allclose(pos[-1, 0], [2, 4, 0], atol=1e-6)
    np.testing.assert_allclose(pos, pos[::-1] * [-1, 1, 1], atol=1e-6)
    np.testing.assert_array_equal(pos[3], mesh.point["position"][6:8])


@pytest.mark.parametrize("ids", [[True], [10.0], [10, False], np.array([10.0]), np.True_, 10.5])
def test_seed_ids_are_strict_integers(ids: Any) -> None:  # noqa: ANN401
    with pytest.raises(TypeError, match="integer"):
        deform.geodesic_weights(_seam(), {"bad": ids})


def test_conflicts_name_both_handles_and_source_ids() -> None:
    for other in (20, 40):
        with pytest.raises(ValueError, match=rf"overlapping.*red.*20.*blue.*{other}"):
            deform.harmonic_pose(_seam(), {"red": {"ids": [20]}, "blue": {"ids": [other]}})
    with pytest.raises(ValueError, match=r"unknown.*999"):
        deform.geodesic_weights(_seam(), {"bad": [999]})
    with pytest.raises(ValueError, match="empty"):
        deform.geodesic_weights(_seam(), {"bad": []})
    with pytest.raises(ValueError, match="non-empty"):
        deform.geodesic_weights(_seam(), {})
    with pytest.raises(ValueError, match="mode"):
        deform.geodesic_weights(_seam(), {"bad": 10}, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        deform.geodesic_weights(_seam(), {"bad": 10}, geodesic_band_m=np.inf)


@pytest.mark.parametrize(
    "invalid",
    [
        {"turn": {"z": np.nan}},
        {"turn": {"axis": [0, 0, 0], "degrees": 5}},
        {"turn": {"axis": "z", "degrees": True}},
        {"rotation": [0, 0, 0, 0]},
        {"pivot": [0, np.inf, 0]},
        {"translation": [0, 0, np.nan]},
        {"matrix": np.diag([1, 1, np.inf, 1])},
        {"matrix": np.diag([1, 2, 1, 1])},
        {"matrix": np.diag([-1, 1, 1, 1])},
        {"matrix": np.eye(3)},
        {"turn": {"x": 45}, "matrix": np.eye(4)},
        {"typo": [0, 0, 1]},
        {"region": "ambiguous"},
    ],
)
def test_invalid_handles_are_refused(invalid: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"handles|quaternion"):
        deform.harmonic_pose(_seam(), {"bad": {"ids": [10], **invalid}})


def test_recipe_reopens_without_cache_and_can_be_revised(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("split", _seam(), kind="geometry", source="test", author="test", license="MIT")
    c = kata.Character(lib).apply(source.load, "sheet", value=asset)
    handles = {"tip": {"ids": [60], "turn": {"x": 35, "z": -80}}, "base": {"ids": [10]}}
    posed = c.apply(deform.harmonic_pose, "sheet", id="pose", handles=handles)
    saved = tmp_path / "posed.kata"
    kata.save(posed, saved)
    shutil.rmtree(saved / "cache")
    reopened = kata.open(saved, lib)
    before, after = posed["sheet"], reopened["sheet"]
    assert isinstance(before, kata.Geometry)
    assert isinstance(after, kata.Geometry)
    np.testing.assert_array_equal(after.point["position"], before.point["position"])
    np.testing.assert_array_equal(after.corner["uv"], before.corner["uv"])
    revised = reopened.revise("pose", handles={"tip": {"ids": [60], "translation": [1, 0, 0]}})["sheet"]
    assert isinstance(revised, kata.Geometry)
    np.testing.assert_allclose(revised.point["position"], _seam().point["position"] + [1, 0, 0])


def test_interior_landmark_is_carried_exactly() -> None:
    bary = [0.3, 0.6, 0.1]
    anchor = {"face": 0, "triangle": 0, "barycentric": bary}
    mesh = _seam().replace(whole={"landmarks": {"mark": anchor}})
    out, _ = deform.harmonic_pose(mesh, {"pin": {"ids": [60]}, "lift": {"region": "mark", "translation": [0, 0, 1]}})
    np.testing.assert_allclose(bary @ out.point["position"][:3], [0.6, 0.1, 1])
    np.testing.assert_array_equal(out.point["position"][-1], [1, 1, 0])


def test_collapsed_quad_still_connects_its_remaining_edge() -> None:
    sheet = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], [[0, 1, 1, 0], [1, 2, 2, 1], [2, 3, 3, 2]], 4
    )
    w = deform.geodesic_weights(sheet, {"a": [0], "b": [3]})["weights"]
    _partition(w)
    np.testing.assert_allclose(w[:, 1], [0, 1 / 3, 2 / 3, 1])


def test_invalid_numeric_values_and_mirror_without_correspondence() -> None:
    with pytest.raises(TypeError, match="boolean"):
        deform.harmonic_pose(_seam(), {"bad": {"ids": [10], "translation": [True, 0, 0]}})
    with pytest.raises(ValueError, match="mirror"):
        deform.harmonic_pose(_seam(), {"side.L": {"ids": [60]}}, mirror=True)
    mesh = _seam().replace(point={"position": np.full((6, 3), np.nan)})
    with pytest.raises(ValueError, match="finite"):
        deform.geodesic_weights(mesh, {"bad": 10})
