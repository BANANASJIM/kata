"""Uneven cages, nearby walls and local cuts through a surface."""

import numpy as np
import pytest

from kata.algorithms import mesh, surface

SQUARE = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])


@pytest.mark.parametrize(("ratio", "slope"), [(2.3, 1), (2.3, 1.000001), (2.3, 0.7), (10, 0.7), (1000, 0.7)])
def test_bend_reproduces_an_affine_pull_between_uneven_rows(ratio: float, slope: float) -> None:
    x = np.cumsum([0, 1, 1, 1, ratio, ratio, ratio]) * 0.099 / (3 + 3 * ratio)
    rows = np.array([[[u, v, slope * u] for u in x] for v in np.arange(7) * 0.012])
    cage = surface.subd_cage(rows)
    ids = cage.point["id"].reshape(rows.shape[:2])
    scaled = rows * [1.3, 0.85, 1.1]
    # Leave the rounded limit corners out of the two straight guides.
    curves = {
        name: {"start": ids[1:-1, j], "points": scaled[[1, -2], j].tolist()} for name, j in (("left", 0), ("right", -1))
    }
    settings = {"curves": curves, "reach_m": 1.0, "stages": [{"bend": 1.0, "stretch": 0.0, "level": 1}]}
    pulled, _ = surface.subd_fit(cage, settings=settings)
    np.testing.assert_allclose(pulled.point["position"].reshape(rows.shape), scaled, atol=1e-6)


def test_local_section_keeps_whole_outlines_and_only_their_segments_and_ray_hits() -> None:
    ring = SQUARE * 0.005
    tube = surface.subd_cage([[[x, y, z] for x, y in ring] for z in (-0.01, 0.01)], closed=True)
    other = tube.replace(point={"position": tube.point["position"] + [0.014, 0, 0]})
    pair, _ = mesh.combine(a=tube, b=other)
    plane = {"origin": [0, 0, 0], "normal": [0, 0, 1], "rays": [[1, 0, 0]]}
    whole = surface.surface_section(pair, plane)
    first, second = whole["outlines"]
    assert first["closed"]
    assert second["closed"]
    assert whole["radii"][0] == pytest.approx([0.005, 0.009, 0.019])
    near = [0.014, 0, 0]
    local = surface.surface_section(pair, plane, near=near, connected=True)
    assert local["outlines"] == [second]
    assert local["segments"] == [s for s in whole["segments"] if s["face"] >= 8]
    assert local["radii"][0] == pytest.approx([0.009, 0.019])
    assert surface.surface_section(pair, plane, radius_m=0.006)["outlines"] == [first]
    assert surface.surface_section(pair, plane, near=near, radius_m=0.006) == local
    # Only the middle of a segment reaches this ball.
    assert surface.surface_section(pair, plane, near=[0.0165, 0.004, 0], radius_m=0.0015) == local
    assert surface.surface_section(pair, plane, connected=True, radius_m=0.004) == {
        "segments": [],
        "outlines": [],
        "radii": [[]],
    }
    with pytest.raises(ValueError, match="radius_m"):
        surface.surface_section(pair, plane, radius_m=-1)


@pytest.mark.parametrize("start", range(4))
@pytest.mark.parametrize("levels", [(-1, 1), (-1, 0, 1)])
def test_touching_tubes_have_separate_sections(start: int, levels: tuple[int, ...]) -> None:
    a = surface.subd_cage([[[x, y, z] for x, y in np.roll(SQUARE, start, axis=0)] for z in levels], closed=True)
    b = surface.subd_cage([[[x, y, z] for x, y in SQUARE + 2] for z in levels], closed=True)
    pair, _ = mesh.combine(a=a, b=b)
    plane = {"origin": [0, 0, 0], "normal": [0, 0, 1], "rays": [[1, 1, 0]]}
    cut = surface.surface_section(pair, plane, near=[-1, 0, 0], radius_m=0.1, connected=True)
    (line,) = cut["outlines"]
    assert line["closed"]
    assert line["length_m"] == pytest.approx(8)
    assert all(s["face"] < 8 for s in cut["segments"])
    assert len(cut["segments"]) == (8 if len(levels) == 2 else 4)
    assert cut["radii"][0] == pytest.approx([np.sqrt(2)])


def test_section_joins_hits_that_round_to_a_shared_vertex() -> None:
    tube = surface.subd_cage([[[x, y, z] for x, y in SQUARE] for z in (0, 1, 2)], closed=True)
    cut = surface.surface_section(tube, {"origin": [0, 0, 1], "normal": [1e-10, 0, 1]})
    (line,) = cut["outlines"]
    assert line["closed"]
    assert line["length_m"] == pytest.approx(8)
    assert len(line["points"]) == len(cut["segments"])
    assert all(s["points"][0] != s["points"][1] for s in cut["segments"])


@pytest.mark.parametrize("backend", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(("count", "angle"), [(5, 0), (17, 0), (5, 60), (5, -60)])
def test_a_second_wall_across_a_four_mm_gap_does_not_capture_the_cage(count: int, angle: int, backend: str) -> None:
    axis = np.linspace(-0.001, 0.001, count) if angle else np.linspace(-0.004, 0.004, count)
    height = np.linspace(-0.02, 0.02, count) if angle else axis
    rows = np.array([[[x, y, 0.0] for x in axis] for y in height])
    cage = surface.subd_cage(rows)
    lower, upper = rows.copy(), rows.copy()
    slope = np.tan(np.deg2rad(angle))
    lower[:, :, 2] = -0.0025 + min(slope, 0) * (axis - axis[0])
    upper[:, :, 2] = 0.0015 + max(slope, 0) * (axis - axis[0])
    target, _ = mesh.combine(lower=surface.subd_cage(lower), upper=surface.subd_cage(upper))
    ids = np.arange(len(target.face["id"]), dtype=np.uint64) + 2**63
    target = target.replace(face={"id": ids})
    settings = {"backend": backend, "details": True}
    pulled, report = surface.subd_fit(cage, target, settings=settings)
    np.testing.assert_array_equal(pulled.point["position"], cage.point["position"])
    conflict = report["wall_conflicts"]
    assert set(conflict["face_ids"]) <= set(cage.face["id"])
    assert any("walls" in warning for warning in report["warnings"])
    measured = surface.subd_measure(cage, target, settings=settings, at=cage.point["id"][0])
    assert measured["at"][0]["query"] == {"point": int(cage.point["id"][0])}
    assert "drawing" in measured
    assert measured["wall_conflicts"] == report["before"]["wall_conflicts"] == conflict
    assert conflict["target_face_ids"] == [int(ids[t // 2]) for t in conflict["target_triangles"]]
    assert len(mesh.locate(target, conflict["target_face_ids"])) == 2
    paired = {"unmarked": {"target": "upper" if angle < 0 else "lower"}}
    free, clean = surface.subd_fit(cage, target, settings={**settings, "regions": paired})
    np.testing.assert_allclose(free.point["position"][:, 2], 0.0015 if angle < 0 else -0.0025, atol=1e-5)
    assert "wall_conflicts" not in clean
