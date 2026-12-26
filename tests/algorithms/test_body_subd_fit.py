"""Uneven cages, nearby walls and local cuts through a surface."""

import numpy as np
import pytest

from kata.algorithms import mesh, surface


def test_bend_reproduces_an_affine_pull_between_uneven_rows() -> None:
    x = np.cumsum([0, 10, 10, 10, 23, 23, 23]) * 0.001
    rows = np.array([[[u, v, u] for u in x] for v in np.arange(7) * 0.012])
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
    ring = [(-0.005, -0.005), (0.005, -0.005), (0.005, 0.005), (-0.005, 0.005)]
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


@pytest.mark.parametrize("slope", [0.0, np.sqrt(3)])
def test_a_second_wall_across_a_four_mm_gap_does_not_capture_the_cage(slope: float) -> None:
    # The cage is between two forward-facing sheets. The closer one is the wrong one.
    axis = np.linspace(-0.001, 0.001, 5)
    rows = np.array([[[x, y, 0.0] for x in axis] for y in np.linspace(-0.02, 0.02, 5)])
    cage = surface.subd_cage(rows)
    own = surface.subd_cage(rows + np.array([0, 0, -0.0025]))
    other = rows.copy()
    other[:, :, 2] = 0.0015 + slope * (axis + 0.001)
    target, _ = mesh.combine(own=own, other=surface.subd_cage(other))
    settings = {"backend": "cpu"}
    pulled, report = surface.subd_fit(cage, target, settings=settings)
    assert np.max(pulled.point["position"][:, 2]) <= 1e-6
    conflict = report["wall_conflicts"]
    assert set(conflict["face_ids"]) <= set(cage.face["id"])
    assert len(set(conflict["target_triangles"])) == 2
    assert any("walls" in warning for warning in report["warnings"])
    measured = surface.subd_measure(cage, target, settings=settings)
    assert measured["wall_conflicts"] == report["wall_conflicts"]
    paired = {"unmarked": {"target": "own"}}
    free, clean = surface.subd_fit(cage, target, settings={**settings, "regions": paired})
    np.testing.assert_allclose(free.point["position"][:, 2], -0.0025, atol=1e-5)
    assert "wall_conflicts" not in clean
