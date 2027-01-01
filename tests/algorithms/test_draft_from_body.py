"""Body-relative panel drafting, material coordinates and membrane contact."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata import Data, Geometry
from kata.algorithms import garment, mesh, shape, simulate, skin, source, texture
from kata.core import packing

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray

_PANELS = {"front": "region/chest", "back": "upper_back"}
_FABRIC = Data(
    {"stretch_n_m": [100, 140], "shear_n_m": 30, "bend_nm": 0.0001, "density_kg_m2": 0.2, "thickness_m": 0.00025}
)


def _torso() -> Geometry:
    """An hourglass with two shoulder openings continued into attached, downward-sloping arms."""
    count = 24
    a = np.arange(count) * (2 * np.pi / count)
    width = [0.16, 0.145, 0.125, 0.11, 0.105, 0.11, 0.12, 0.13, 0.14, 0.15, 0.155, 0.085, 0.055]
    depth = [0.11, 0.105, 0.095, 0.085, 0.08, 0.085, 0.09, 0.10, 0.105, 0.10, 0.085, 0.067, 0.055]
    points: list[list[float]] = []
    faces: list[list[int]] = []
    regions = []
    for row, (rx, rz) in enumerate(zip(width, depth, strict=True)):
        chest = np.exp(-((row - 8) ** 2) / 2) * np.maximum(0, np.sin(a)) ** 2
        z = rz * np.sin(a) + chest * (0.035 - 0.018 * np.exp(-40 * np.cos(a) ** 2))
        points.extend(np.column_stack((rx * np.cos(a), np.full_like(a, row * 0.04), z)).tolist())
    for row in range(len(width) - 1):
        for i in range(count):
            j = i % (count // 2)
            if 8 <= row < 10 and (j < 2 or j >= count // 2 - 2):
                continue
            left, right = row * count + i, row * count + (i + 1) % count
            faces.append([left, left + count, right + count, right])
            region = "chest" if i < count // 2 else "upper_back"
            regions.append(region if 1 <= row < 10 else "torso")
    faces.extend([list(range(count)), list(reversed(range(len(points) - count, len(points))))])
    regions.extend(["torso", "torso"])
    for side in (1, -1):
        mid = 0 if side == 1 else count // 2
        rim = [(-2, -1), (-2, 0), (-2, 1), (-1, 1), (0, 1), (1, 1), (2, 1), (2, 0), (2, -1), (1, -1), (0, -1), (-1, -1)]
        ring = [(9 + dy) * count + (mid + di) % count for di, dy in rim]
        angle = np.arctan2([di for di, _ in rim], [2 * dy for _, dy in rim])
        for x, y, radius in [(0.192, 0.342, 0.047), (0.29, 0.20, 0.038), (0.42, 0.018, 0.025)]:
            nxt = list(range(len(points), len(points) + len(ring)))
            h = radius * np.cos(angle)
            points.extend(np.column_stack((side * (x + 0.8 * h), y + 0.6 * h, side * radius * np.sin(angle))).tolist())
            faces.extend([ring[k - 1], ring[k], nxt[k], nxt[k - 1]] for k in range(len(ring)))
            ring = nxt
        faces.append(ring)
    regions.extend(["arms"] * (len(faces) - len(regions)))
    used, corners = np.unique(np.concatenate(faces), return_inverse=True)
    body = Geometry.polygons(np.asarray(points)[used], corners, list(map(len, faces)))
    return body.replace(face={f"region/{name}": np.array(regions) == name for name in set(regions)})


def _area(points: NDArray[Any], triangles: NDArray[Any]) -> float:
    a, b, c = points[triangles].astype(float).transpose(1, 0, 2)
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


def _check_fit(sheet: Geometry, body: Geometry) -> None:
    arms, _ = mesh.extract_faces(body, region="arms")
    assert not mesh.intersecting_faces(sheet, arms)["crossing"].size
    assert not mesh.intersecting_faces(sheet, body)["crossing"].size
    assert not mesh.intersecting_faces(sheet)["crossing"].size
    assert skin.closest_points(body, sheet.point["position"])["signed_distance"].min() > 0
    assert np.abs(sheet.point["position"][:, 0]).max() < 0.17


def test_bodice_panels() -> None:
    body = _torso()
    sheet, report = garment.draft_from_body(body, panels=_PANELS)
    _check_fit(sheet, body)
    assert report["method"] == "slim"
    assert report["islands"] == 2
    assert report["min_gap_m"] > 0
    assert report["self_crossings"] == report["body_crossings"] == 0
    assert report["stretch_l2"] >= 1
    assert report["max_distortion"] > 1
    assert np.all((sheet.corner["uv"] >= 0) & (sheet.corner["uv"] <= 1))
    stats = texture.uv_inspect(sheet)
    assert stats["overlap_fraction"] == stats["flipped_triangles"] == 0
    for name in _PANELS:
        panel, _ = mesh.extract_faces(sheet, region=name)
        triangles = packing.triangles(panel)
        area = _area(panel.point["position"], triangles)
        assert _area(panel.point["rest"], triangles) == pytest.approx(area, rel=0.02)
    assert np.all(sheet.point["rest"][:, 2] == 0)
    assert len(report["seams"]) == 16
    assert sheet.edge["seam"].sum() == 28
    assert len(np.unique(sheet.point["id"])) == len(sheet.point["id"])


def _solve(
    body: Geometry,
    sheet: Geometry,
    pairs: list[list[int]],
    *,
    fixed: Sequence[int] = (),
    gravity: Sequence[float] = (0, 0, 0),
) -> Geometry:
    parts, _ = garment.garment_prepare_soft(sheet, _FABRIC, guide_n_m=10, fixed=fixed, gravity=gravity)
    cloth, config = parts["geometry"], parts["body"]
    assert isinstance(cloth, Geometry)
    assert isinstance(config, Data)
    solved, report = simulate.soft_solve(
        cloth=cloth,
        carrier=body,
        bodies={"cloth": config.value, "carrier": {"thickness_m": 0.001}},
        seams=[{"bodies": ["cloth", "cloth"], "pairs": pairs, "stiffness": 100, "tolerance": 0.0005}] if pairs else [],
        contacts=[("cloth", "carrier"), ("cloth", "cloth")] if pairs else [("cloth", "carrier")],
        iterations=300,
        tolerance_n=0.002,
        threads=2,
    )
    assert report["progress"]["converged"]
    assert report["geometry"]["crossing_free"]
    assert all(pair["minimum_m"] > 0 for pair in report["geometry"]["distances"])
    placed, _ = shape.place(sheet, solved["cloth"])
    assert isinstance(placed, Geometry)
    return placed


@pytest.mark.solver
def test_bodice_drapes_in_contact() -> None:
    body = _torso()
    sheet, report = garment.draft_from_body(body, panels=_PANELS)
    top = sheet.point["position"][:, 1] > 0.395
    placed = _solve(body, sheet, report["seams"], fixed=sheet.point["id"][top].tolist(), gravity=(0, -9.81, 0))
    assert not np.array_equal(placed.point["position"], sheet.point["position"])
    _check_fit(placed, body)


@pytest.mark.parametrize("ease", [0.92, 1.08, (1.15, 0.83)])
def test_ease_only_changes_rest(ease: float | tuple[float, float]) -> None:
    body = _torso()
    base, _ = garment.draft_from_body(body, panels="region/chest")
    sheet, report = garment.draft_from_body(body, panels="chest", ease=ease)
    assert sheet.face["region/chest"].all()
    assert not report["seams"]
    np.testing.assert_array_equal(sheet.point["position"], base.point["position"])
    np.testing.assert_array_equal(sheet.corner["uv"], base.corner["uv"])
    np.testing.assert_allclose(sheet.point["rest"][:, :2], base.point["rest"][:, :2] * ease, rtol=1e-6)
    _, prep = garment.garment_prepare_soft(sheet, _FABRIC)
    factor = np.broadcast_to(ease, 2).prod()
    assert prep["area_m2"] == pytest.approx(_area(sheet.point["position"], packing.triangles(sheet)) * factor)


def test_face_ids_and_seams() -> None:
    high = 2**63 + 42
    body = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]], face_ids=[high, high + 1]
    )
    panels = {"a": [high], "b": [high + 1]}
    sheet, report = garment.draft_from_body(body, panels=panels, offset_m={"a": 0.005, "b": 0.008})
    assert len(report["seams"]) == 2
    rows = packing.id_rows(sheet.point["id"], np.asarray(report["seams"], dtype=np.uint64).ravel())
    seam_xyz = sheet.point["position"][rows].reshape(-1, 2, 3)
    np.testing.assert_allclose(seam_xyz[:, :, 2], [[0.005, 0.008]] * 2)
    np.testing.assert_allclose(seam_xyz[:, 0, :2], seam_xyz[:, 1, :2], atol=0.0001)
    plain, info = garment.draft_from_body(body, panels=panels, seams=False)
    assert not info["seams"]
    assert "seam" not in plain.edge
    np.testing.assert_array_equal(plain.point["id"], sheet.point["id"])
    np.testing.assert_array_equal(plain.face["id"], body.face["id"])
    with pytest.raises(ValueError, match="overlap"):
        garment.draft_from_body(body, panels={"a": [high], "b": [high]})
    with pytest.raises(ValueError, match="unknown face"):
        garment.draft_from_body(body, panels=[0])


def test_tube_needs_a_cut() -> None:
    angle = np.arange(8) * np.pi / 4
    ring = np.column_stack((np.cos(angle), np.zeros_like(angle), np.sin(angle)))
    faces = [[i, i + 8, (i + 1) % 8 + 8, (i + 1) % 8] for i in range(8)]
    tube = Geometry.polygons(np.vstack((ring, ring + np.array([0, 1, 0]))), faces, 4)
    with pytest.raises(ValueError, match=r"2 boundary loops.*seam.*disk"):
        garment.draft_from_body(tube, panels=list(range(8)))
    opened, report = garment.draft_from_body(tube, panels=list(range(7)))
    assert report["islands"] == 1
    assert opened.face["region/panel"].all()


def test_crossing_through_triangle_interior_is_refused() -> None:
    body = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.1, 0.002], [0.2, 0.1, 0.006], [0.2, 0.2, 0.004]],
        [[0, 1, 2], [3, 4, 5]],
    )
    with pytest.raises(ValueError, match="body crossings 1"):
        garment.draft_from_body(body, panels=[0])


def test_recipe_revises_and_reopens(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("torso", _torso(), kind="geometry", source="test", author="test", license="MIT")
    c = kata.Character(lib).apply(source.load, "body", value=asset)
    c = c.apply(garment.draft_from_body, "cloth", body="body", panels=_PANELS)
    revised = c.revise("draft_from_body", ease=(0.92, 1.08))
    kata.save(revised, tmp_path / "draft.kata")
    replay = kata.open(tmp_path / "draft.kata", lib)
    cloth, changed = c.values["cloth"], replay.values["cloth"]
    assert isinstance(cloth, Geometry)
    assert isinstance(changed, Geometry)
    np.testing.assert_allclose(changed.point["rest"][:, :2], cloth.point["rest"][:, :2] * [0.92, 1.08], rtol=1e-6)
    assert c.reports["draft_from_body"]["seams"] == replay.reports["draft_from_body"]["seams"]


def test_smoothing_lifts_grooves_and_keeps_the_open_rim() -> None:
    points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, -0.05]]
    body = Geometry.polygons(points, [[i, (i + 1) % 4, 4] for i in range(4)])
    direct, _ = garment.draft_from_body(body, panels=list(range(4)), smooth_iters=0)
    smooth, _ = garment.draft_from_body(body, panels=list(range(4)))
    assert direct.point["position"][4, 2] == pytest.approx(-0.046)
    assert direct.point["position"][4, 2] < smooth.point["position"][4, 2] < 0
    np.testing.assert_allclose(smooth.point["position"][:4, :2], np.asarray(points)[:4, :2], atol=0.004)


@pytest.mark.parametrize(
    "invalid",
    [
        {"ease": 0},
        {"ease": (1.0, -0.1)},
        {"ease": np.nan},
        {"smooth_iters": -1},
        {"offset_m": 0},
        {"offset_m": {"other": 0.001}},
    ],
)
def test_invalid_parameters(invalid: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(invalid))):
        garment.draft_from_body(_torso(), panels="chest", **invalid)


@pytest.mark.solver
@pytest.mark.parametrize("tip_mm", [5, 10, 15, 20])
def test_seam_endpoints_stay_inside_their_own_half_plane(tip_mm: int) -> None:
    body = Geometry.polygons(
        np.array([[0, 0, 0], [10, 0, 0], [tip_mm, 10, 0], [tip_mm, -10, 0]]) / 1000,
        [[0, 1, 2], [1, 0, 3]],
    )
    sheet, report = garment.draft_from_body(body, panels={"above": [0], "below": [1]})
    above, below = sheet.point["position"][packing.triangles(sheet), 1]
    assert above.min() > 0 > below.max()
    _solve(body, sheet, report["seams"])


def _blocker(z: float) -> Geometry:
    points = [
        [0, 0, 0],
        [0.1, 0, 0],
        [0, 0.1, 0],
        [0.02, 0.01, z],
        [0.02, 0.02, z],
        [0.02, 0.015, z - 0.002],
        [0.02, 0.015, z + 0.002],
    ]
    return Geometry.polygons(points, [[0, 1, 2], [3, 4, 5], [4, 3, 6]], face_ids=[100, 201, 202])


@pytest.mark.parametrize("z", [0.004, 0.00401, 0.00399])
def test_embedded_carrier_edge_is_refused(z: float) -> None:
    with pytest.raises(ValueError, match=r"100.*20[12]"):
        garment.draft_from_body(_blocker(z), panels=[100])


@pytest.mark.solver
def test_clear_carrier_edge_contributes_to_minimum_gap() -> None:
    body = _blocker(0.008)
    sheet, report = garment.draft_from_body(body, panels=[100])
    assert report["min_gap_m"] == pytest.approx(0.002)
    _solve(body, sheet, report["seams"])


def test_coplanar_face_inside_draft_is_refused() -> None:
    body = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.1, 0.004], [0.3, 0.1, 0.004], [0.2, 0.2, 0.004]],
        [[0, 1, 2], [3, 4, 5]],
        face_ids=[21, 47],
    )
    with pytest.raises(ValueError, match=r"21.*47"):
        garment.draft_from_body(body, panels=[21])


def test_nonmanifold_seam_identifies_source_points() -> None:
    body = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]],
        [[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        point_ids=list(range(1000, 1005)),
    )
    with pytest.raises(ValueError, match=r"non-manifold.*1000.*1001"):
        garment.draft_from_body(body, panels={"a": [0], "b": [1], "c": [2]})


@pytest.mark.parametrize("ease", [1e-47, (1.0, 1e-47), 1e40])
def test_unrepresentable_ease_is_refused(ease: float | tuple[float, float]) -> None:
    body = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    with pytest.raises(ValueError, match="ease"):
        garment.draft_from_body(body, panels=[0], ease=ease)


def test_opposing_cuts_that_meet_after_offset_are_refused() -> None:
    body = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.1, 0.008], [0.3, 0.1, 0.008], [0.2, 0.2, 0.008]],
        [[0, 1, 2], [3, 5, 4]],
        face_ids=[21, 47],
    )
    with pytest.raises(ValueError, match=r"self-contact.*21.*47"):
        garment.draft_from_body(body, panels={"a": [21], "b": [47]})


def test_pinched_panel_names_the_original_point_and_incident_faces() -> None:
    body = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
        [[0, 1, 2], [0, 2, 3], [0, 3, 4]],
        point_ids=[99, 10, 20, 30, 40],
        face_ids=[6, 7, 12],
    )
    with pytest.raises(ValueError, match=r"panel 'back'.*non-manifold boundary vertex.*point ID 99.*faces \[6, 12\]"):
        garment.draft_from_body(body, panels={"back": [12, 6]})
