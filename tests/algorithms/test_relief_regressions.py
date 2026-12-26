"""Geometric invariants for relief replay and transport."""

from __future__ import annotations

import numpy as np
import pytest

from kata import Data, Geometry
from kata.algorithms import shape
from tests.algorithms.shape_fixtures import icosphere, quad_grid, rigid_matrix, tri_grid


def _bump(mesh: Geometry, row: int, height: float = 0.01) -> Data:
    positions = mesh.point["position"].copy()
    positions[row, 2] += height
    relief, _ = shape.capture_relief(mesh.replace(point={"position": positions}), base=mesh)
    assert isinstance(relief, Data)
    return relief


@pytest.mark.parametrize("frame", ["tangent", "normal", "world"])
@pytest.mark.parametrize("smooth", [False, True])
def test_shift_on_closed_surface_leaves_opposite_hemisphere_untouched(frame: str, *, smooth: bool) -> None:
    mesh = icosphere(3, radius=0.5)
    pos = mesh.point["position"].astype(np.float64)
    distance = np.linalg.norm(pos - pos[0], axis=1)
    height = 0.01 * (np.exp(-((distance / 0.09) ** 2)) if smooth else (distance == 0))
    detail = mesh.replace(point={"position": pos + pos * (height / 0.5)[:, None]})
    relief, _ = shape.capture_relief(detail, base=mesh, frame=frame)
    out, _ = shape.apply_relief(mesh, relief, anchor_from=1, anchor_to=2)
    delta = np.linalg.norm(out.point["position"] - pos, axis=1)
    assert delta[1] == pytest.approx(0.01, abs=1e-6)
    assert delta[pos @ pos[1] < 0].max() < 1e-7


def _concave(start: int) -> Geometry:
    points = [[0, 0, 0], [0.8, 0, 0], [0.8, 0.2, 0], [0.2, 0.2, 0], [0.2, 0.8, 0], [0, 0.8, 0]]
    return Geometry.polygons(points, np.roll(np.arange(6), -start), 6)


@pytest.mark.parametrize("start", range(6))
def test_concave_polygon_winding_and_original_corners_survive_transport(start: int) -> None:
    mesh = _concave(start)
    mesh = mesh.replace(
        corner={
            "uv": mesh.point["position"][mesh.corner["point"], :2],
            "normal": np.tile(np.array([0, 0, 1], dtype=np.float32), (6, 1)),
        }
    )
    relief = _bump(mesh, 0, 0.02)
    out, report = shape.apply_relief(mesh, relief, anchor_from=0, anchor_to=3)
    assert out.point["position"][3, 2] == pytest.approx(0.02, abs=1e-6)
    assert report["shift_m"] == pytest.approx(np.sqrt(0.08), abs=1e-6)
    np.testing.assert_array_equal(out.corner["point"], mesh.corner["point"])
    np.testing.assert_array_equal(out.corner["uv"], mesh.corner["uv"])
    assert report["folds"]["inverted"] == 0


def test_concave_notch_is_outside_the_surface() -> None:
    mesh = _concave(1)
    _, report = shape.apply_relief(mesh, _bump(mesh, 0), anchor_from=0, anchor_to=[0.5, 0.45, 0.0])
    np.testing.assert_allclose(report["anchor_to_m"], [0.5, 0.2, 0.0], atol=1e-6)
    assert any("anchor_to" in w and "project" in w for w in report["warnings"])


def test_polygon_without_valid_fan_requires_triangulation() -> None:
    points = [[0, 0, 0], [3, 0, 0], [3, 3, 0], [2, 3, 0], [2, 1, 0], [1, 1, 0], [1, 3, 0], [0, 3, 0]]
    mesh = Geometry.polygons(points, np.arange(8), 8)
    with pytest.raises(ValueError, match="triangulate"):
        shape.capture_relief(mesh)


@pytest.mark.parametrize("attribute", ["normal", "rest", "morph/lift"])
def test_displacement_preserves_attributed_split_rows(attribute: str) -> None:
    mesh = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        [[0, 1, 2], [3, 4, 5]],
        point_ids=[10, 11, 12, 11, 13, 12],
    )
    uv = np.arange(12, dtype=np.float32).reshape(6, 2) / 12
    mesh = mesh.replace(corner={"uv": uv})
    if attribute == "normal":
        mesh = mesh.replace(corner={"normal": np.tile(np.array([0, 0, 1], dtype=np.float32), (6, 1))})
    elif attribute == "rest":
        mesh = mesh.replace(point={"rest": mesh.point["position"]})
    else:
        mesh = mesh.replace(point={attribute: np.zeros((6, 3), dtype=np.float32)})
    pos = mesh.point["position"].copy()
    pos[[1, 3], 2] += 0.01
    relief, _ = shape.capture_relief(mesh.replace(point={"position": pos}), base=mesh)
    out, report = shape.apply_relief(mesh, relief)
    assert report["folds"]["inverted"] == 0
    np.testing.assert_array_equal(out.point["id"], mesh.point["id"])
    np.testing.assert_array_equal(out.corner["point"], mesh.corner["point"])
    np.testing.assert_array_equal(out.corner["uv"], uv)
    np.testing.assert_allclose(out.point["position"], pos, atol=1e-7)
    if attribute == "normal":
        np.testing.assert_allclose(np.linalg.norm(out.corner["normal"], axis=1), 1, atol=1e-6)
    elif attribute == "rest":
        np.testing.assert_allclose(out.point["rest"], pos, atol=1e-7)
    else:
        np.testing.assert_allclose(out.point[attribute], 0, atol=1e-7)


def _sheets(gap: float) -> Geometry:
    grid = tri_grid(5, 0.125)
    pos = grid.point["position"]
    faces = grid.corner["point"].reshape(-1, 3)
    return Geometry.polygons(np.vstack([pos, pos + np.array([0, 0, gap])]), np.vstack([faces, faces[:, ::-1] + 25]))


@pytest.mark.parametrize("gap", [1.0, 0.0001, 0.0])
def test_shift_preserves_other_sheet_and_rejects_crossing_between_sheets(gap: float) -> None:
    mesh = _sheets(gap)
    pos = mesh.point["position"].copy()
    pos[12, 2] += 0.01
    pos[37, 2] -= 0.02
    relief, _ = shape.capture_relief(mesh.replace(point={"position": pos}), base=mesh)
    out, _ = shape.apply_relief(mesh, relief, anchor_from=12, anchor_to=13)
    assert out.point["position"][13, 2] == pytest.approx(0.01, abs=1e-7)
    np.testing.assert_array_equal(out.point["position"][25:], pos[25:])
    with pytest.raises(ValueError, match="disconnected"):
        shape.apply_relief(mesh, relief, anchor_from=12, anchor_to=38)


@pytest.mark.parametrize("gap", [0.0, 1.0])
def test_empty_component_shift_leaves_active_sheet_alone(gap: float) -> None:
    mesh = _sheets(gap)
    relief = _bump(mesh, 12)
    expected, _ = shape.apply_relief(mesh, relief)
    out, _ = shape.apply_relief(mesh, relief, anchor_from=37, anchor_to=38)
    np.testing.assert_array_equal(out.point["position"], expected.point["position"])


@pytest.mark.parametrize("anchor", [26, 28, "flat"])
def test_stable_anchors_need_incident_usable_surface(anchor: int | str) -> None:
    base = tri_grid(5, 0.125)
    mesh = Geometry.polygons(
        np.vstack([base.point["position"], [1, 1, 0], [2, 2, 0], [3, 3, 0], [0.25, 0.25, 15]]),
        np.vstack([base.corner["point"].reshape(-1, 3), [25, 26, 27]]),
    )
    mark = {"face": int(mesh.face["id"][-1]), "triangle": 0, "barycentric": [0, 1, 0]}
    mesh = mesh.replace(whole={"landmarks": {"flat": mark}})
    relief = _bump(mesh, 12)
    with pytest.raises(ValueError, match="anchor_to"):
        shape.apply_relief(mesh, relief, anchor_from=12, anchor_to=anchor)
    with pytest.raises(ValueError, match="anchor_from"):
        shape.apply_relief(mesh, relief, anchor_from=anchor, anchor_to=12)


def test_far_explicit_projection_warns() -> None:
    mesh = tri_grid(5, 0.1, id_start=0)
    _, report = shape.apply_relief(mesh, _bump(mesh, 12), anchor_from=12, anchor_to=[50, 30, 2])
    assert any("anchor_to" in w and "project" in w for w in report["warnings"])


@pytest.mark.parametrize("axis", range(3))
def test_mirror_commutes_with_relief_replay(axis: int) -> None:
    mesh = quad_grid(2, 1.0)
    pos = mesh.point["position"].copy()
    pos[0] += [0.003, 0.010, 0.020]
    detail = mesh.replace(point={"position": pos})
    relief, _ = shape.capture_relief(detail, base=mesh)
    matrix = rigid_matrix()
    matrix[:, axis] *= -1
    mirrored = shape.transform(mesh, matrix=matrix)
    expected = shape.transform(detail, matrix=matrix)
    out, report = shape.apply_relief(mirrored, relief)
    np.testing.assert_allclose(out.point["position"], expected.point["position"], atol=1e-7)
    assert report["max_twist_deg"] < 1e-4
    assert report["warnings"] == []


@pytest.mark.parametrize("z", [0.0, 0.03])
def test_undefined_normal_reports_world_z_only(z: float) -> None:
    mesh = Geometry.polygons([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])
    pos = mesh.point["position"].copy()
    pos[1] += [0.01, 0.02, z]
    relief, report = shape.capture_relief(mesh.replace(point={"position": pos}), base=mesh, frame="normal")
    assert any("world Z" in w for w in report["warnings"])
    out, replay = shape.apply_relief(mesh, relief)
    np.testing.assert_allclose(out.point["position"][1], [1, 0, z], atol=1e-7)
    if z:
        assert any("world Z" in w for w in replay["warnings"])


def test_report_counts_stored_movement_without_interpolation_noise() -> None:
    mesh = tri_grid(5, 0.1, id_start=0)
    relief = _bump(mesh, 12)
    moved, report = shape.apply_relief(mesh, relief, anchor_from=12, anchor_to=13)
    assert report["applied"] == 1
    assert report["rms_mm"] == pytest.approx(10)
    assert np.count_nonzero(moved.point["position"][:, 2]) == 1


def test_report_omits_displacements_lost_to_float32_storage() -> None:
    mesh = tri_grid(5, 0.1, id_start=0)
    far = mesh.replace(point={"position": mesh.point["position"] + [0, 0, 1e6]})
    out, report = shape.apply_relief(far, _bump(mesh, 12))
    np.testing.assert_array_equal(out.point["position"], far.point["position"])
    assert report["applied"] == 0
    assert report["rms_mm"] == report["max_mm"] == 0.0
    assert any("precision" in w for w in report["warnings"])


def test_landmark_stays_on_its_own_coincident_sheet() -> None:
    mesh = _sheets(0.0)
    last_face = len(mesh.face["id"]) - 1
    mark = {"face": int(mesh.face["id"][last_face]), "triangle": 0, "barycentric": [0, 0, 1]}
    mesh = mesh.replace(whole={"landmarks": {"second": mark}})
    relief = _bump(mesh, 12)
    with pytest.raises(ValueError, match="disconnected"):
        shape.apply_relief(mesh, relief, anchor_from=12, anchor_to="second")
    out, _ = shape.apply_relief(mesh, relief, anchor_from="second", anchor_to=38)
    assert out.point["position"][12, 2] == pytest.approx(0.01)
    np.testing.assert_array_equal(out.point["position"][25:], mesh.point["position"][25:])


def test_automatic_displacement_preserves_detail_off_the_selected_component() -> None:
    mesh = _sheets(1.0)
    pos = mesh.point["position"].copy()
    pos[12, 2] += 0.01
    pos[37, 2] -= 0.02
    relief, _ = shape.capture_relief(mesh.replace(point={"position": pos}), base=mesh)
    out, report = shape.apply_relief(mesh, relief, displacement=[0.125, 0, 0])
    assert any("anchor_from" in warning for warning in report["warnings"])
    np.testing.assert_array_equal(out.point["position"][:25], pos[:25])
    assert out.point["position"][38, 2] == pytest.approx(0.98)
    assert out.point["position"][37, 2] == pytest.approx(1.0)


@pytest.mark.parametrize("gap", [0.0, 0.015625, 0.02])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("frame", ["tangent", "normal", "world"])
def test_automatic_anchor_projects_onto_active_sheet(gap: float, frame: str, *, reverse: bool) -> None:
    grid = tri_grid(5, 0.125, id_start=0)
    positions = grid.point["position"].copy()
    if gap:
        positions[:, 2] = (positions[:, 0] - 0.25) ** 2
    faces = grid.corner["point"].reshape(-1, 3)
    sheets = [faces, faces[:, ::-1] + len(positions)]
    mesh = Geometry.polygons(
        np.vstack([positions, positions + np.array([0, 0, gap])]),
        np.vstack(sheets[::-1] if reverse else sheets),
    )
    pos = mesh.point["position"].copy()
    pos[[11, 13], 2] += 0.005
    relief, _ = shape.capture_relief(mesh.replace(point={"position": pos}), base=mesh, frame=frame)
    out, report = shape.apply_relief(mesh, relief, displacement=[0, 0.125, 0])
    delta = np.linalg.norm(out.point["position"] - mesh.point["position"], axis=1)
    np.testing.assert_array_equal(np.flatnonzero(delta > 0.004), [16, 18])
    np.testing.assert_array_equal(delta[25:], 0)
    assert report["shift_m"] == pytest.approx(0.125, abs=1e-4)
    assert report["warnings"] == []


@pytest.mark.parametrize("travel", [1e-6, 1e-4])
@pytest.mark.parametrize("frame", ["world", "normal", "tangent"])
def test_closed_surface_transport_preserves_uniform_detail(frame: str, travel: float) -> None:
    mesh = icosphere(3, 0.5)
    pos = mesh.point["position"].astype(np.float64)
    offsets = np.array([0.0, 0.0, 0.01]) if frame == "world" else 0.02 * pos
    relief, _ = shape.capture_relief(mesh.replace(point={"position": pos + offsets}), base=mesh, frame=frame)
    out, report = shape.apply_relief(mesh, relief, anchor_from=1, displacement=[0, 0, travel])
    assert report["applied"] == len(pos)
    np.testing.assert_allclose(np.linalg.norm(out.point["position"] - pos, axis=1), 0.01, atol=1e-6)
    if frame == "world":
        np.testing.assert_allclose(out.point["position"], pos + offsets, atol=1e-7)


def test_local_transport_keeps_existing_opposite_peak_but_clears_vacated_source() -> None:
    mesh = icosphere(3, 0.5)
    pos = mesh.point["position"].copy()
    pos[0] *= 1.02
    pos[3] *= 1.04
    relief, _ = shape.capture_relief(mesh.replace(point={"position": pos}), base=mesh)
    neighbor = mesh.corner["point"].reshape(-1, 3)
    adjacent = int(neighbor[neighbor[:, 0] == 0][0, 1])
    out, _ = shape.apply_relief(mesh, relief, anchor_from=1, anchor_to=int(mesh.point["id"][adjacent]))
    np.testing.assert_allclose(out.point["position"][3], pos[3], atol=1e-7)
    np.testing.assert_allclose(out.point["position"][0], mesh.point["position"][0], atol=1e-6)
    assert np.linalg.norm(out.point["position"][adjacent] - mesh.point["position"][adjacent]) == pytest.approx(
        0.01, abs=1e-6
    )


@pytest.mark.parametrize("level", [2, 3, 4])
def test_opposite_anchors_report_surface_distance_without_copying_peak(level: int) -> None:
    mesh = icosphere(level, 0.5)
    pos = mesh.point["position"].copy()
    pos[0] *= 1.02
    relief, _ = shape.capture_relief(mesh.replace(point={"position": pos}), base=mesh)
    out, report = shape.apply_relief(mesh, relief, anchor_from=1, anchor_to=4)
    chord = np.linalg.norm(np.subtract(report["anchor_to_m"], report["anchor_from_m"]))
    assert report["shift_m"] >= chord
    assert report["shift_m"] == pytest.approx(np.pi * 0.5, rel=0.04)
    assert any("shift_m" in warning for warning in report["warnings"])
    delta = np.linalg.norm(out.point["position"] - mesh.point["position"], axis=1)
    assert delta[3] == pytest.approx(0.01, abs=1e-6)
    assert delta[mesh.point["position"] @ pos[3] < 0].max() < 1e-7


def test_auto_anchor_uses_total_amplitude_and_allows_explicit_override() -> None:
    mesh = _sheets(1.0)
    pos = mesh.point["position"].copy()
    pos[[11, 13], 2] += 0.01
    pos[37, 2] -= 0.015
    relief, _ = shape.capture_relief(mesh.replace(point={"position": pos}), base=mesh)
    auto, report = shape.apply_relief(mesh, relief, displacement=[0, 0.125, 0])
    assert any("anchor_from" in w for w in report["warnings"])
    np.testing.assert_allclose(auto.point["position"][[16, 18], 2], 0.01, atol=1e-7)
    np.testing.assert_array_equal(auto.point["position"][25:], pos[25:])

    other, report = shape.apply_relief(mesh, relief, anchor_from=37, displacement=[0, 0.125, 0])
    assert report["warnings"] == []
    np.testing.assert_array_equal(other.point["position"][:25], pos[:25])
    assert other.point["position"][42, 2] == pytest.approx(0.985)


def test_displacement_cannot_auto_anchor_on_a_sheet_without_active_relief() -> None:
    grid = tri_grid(3, 0.1)
    mesh = Geometry.polygons(np.vstack([grid.point["position"], [0.1, 0.1, 1.0]]), grid.corner["point"])
    with pytest.raises(ValueError, match="anchor_from"):
        shape.apply_relief(mesh, _bump(mesh, 9), displacement=[0.1, 0, 0])
