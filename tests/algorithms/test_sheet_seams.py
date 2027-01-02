from typing import Any

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import hair
from kata.kernels import sheet


def _fork(x: float = 0) -> Geometry:
    guides: dict[str, Any] = {
        f"fan/{i}/{side}": {"points": [[u, y, h] for y in (1, 0.75, 0.5, 0.2, 0)]}
        for i, side, u, h in [(0, "A", -0.04, 0), (1, "B", 0.04, 0), (0, "T", -0.02, 0.003), (1, "T", 0.02, 0.003)]
    }
    guides["fan/edge/1"] = {"points": [[0, 1, 0], [x, 0.75, 0], [0, 0.5, 0]]}
    for side, tip in [("0/B", -0.01), ("1/A", 0.01)]:
        guides["fan/" + side] = {"parent": "fan/edge/1", "points": [[tip / 4, 0.2, 0], [tip, 0, 0]]}
    rails: Geometry = hair.hair_guides(guides=guides)
    return rails


def test_named_rims_and_normals_share_just_the_run_to_the_fork() -> None:
    mesh, report = hair.hair_sheet(_fork(0.002), pairs="named", groove_m={"fan/edge/1": [0, 0.001, 0]})
    assert report["seams"] == {"fan/edge/1": {"paths": ["fan/0/B", "fan/1/A"], "split_u": 0.5}}
    assert report["exposed_roots"] == ["fan/0", "fan/1"]
    p = mesh.point["position"]
    corners = mesh.corner["point"]
    outer = np.repeat(mesh.face["region/outer"], mesh.face["size"])
    for xyz in [[0, 1, 0], [0.002, 0.75, -0.001], [0, 0.5, 0]]:
        selected = outer & np.isclose(p[corners], np.array(xyz)).all(axis=1)
        assert set(np.repeat(mesh.face["curve_index"], mesh.face["size"])[selected]) == {0, 1}
        assert len(np.unique(mesh.corner["normal"][selected], axis=0)) == 1
    assert np.isclose(p, [-0.011875, 0.2, 0]).all(axis=1).any()
    assert np.isclose(p, [0.011875, 0.2, 0]).all(axis=1).any()


def test_cover_only_changes_root_report() -> None:
    cover = Geometry.polygons(
        [[x, y, 0.01] for x, y in [(-0.1, 0.8), (0, 0.8), (0, 1.2), (-0.1, 1.2)]], [[0, 1, 2, 3]], 4
    )
    base, _ = hair.hair_sheet(_fork(), pairs="named")
    mesh, report = hair.hair_sheet(_fork(), pairs="named", cover=cover)
    assert report["exposed_roots"] == ["fan/1"]
    np.testing.assert_array_equal(base.point["position"], mesh.point["position"])
    with pytest.raises(ValueError, match="fan/edge/1"):
        hair.hair_sheet(_fork(), pairs="named", groove_m={"fan/edge/7": 0.001})


def test_faint_crests_on_curved_surface_still_lower_the_rim() -> None:
    g = _fork()
    xyz = g.point["position"].copy()
    xyz[:, 2] = -0.01 * (xyz[:, 0] / 0.04) ** 2 + xyz[:, 2] * 0.1
    names, paths = sheet.paths(g.edge)
    p, seams = sheet.seams(names, paths, g.edge["point"], xyz, {"fan/edge/1": 0.001})
    rows = seams["fan/edge/1"][2]
    np.testing.assert_allclose(p[rows, 2], xyz[rows, 2] - 0.001, atol=1e-6)
    with pytest.raises(ValueError, match="pairs='named'"):
        hair.hair_sheet(g)


@pytest.mark.parametrize("ridge_m", [0, 0.0002, 0.004])
def test_every_groove_on_a_ball_goes_inward(ridge_m: float) -> None:
    """Six strips round a ball, with crests from flat to high. Outward would make a ridge of the groove."""
    heights = np.linspace(1.1, -0.3, 8)

    def line(turn: float, lift: float = 0) -> list[list[float]]:
        across = np.cos(heights)
        places = np.stack([across * np.sin(turn), np.sin(heights), across * np.cos(turn)], 1)
        return [[float(x) for x in place] for place in (0.1 + lift) * places]

    guides: dict[str, Any] = {}
    for i in range(6):
        left, right = i * np.pi / 3, (i + 1) * np.pi / 3
        guides[f"ball/edge/{i}"] = {"points": line(left)[:5]}
        guides[f"ball/{i}/A"] = {"parent": f"ball/edge/{i}", "points": line(left + 0.05)[5:]}
        guides[f"ball/{i}/B"] = {"parent": f"ball/edge/{(i + 1) % 6}", "points": line(right - 0.05)[5:]}
        guides[f"ball/{i}/T"] = {"points": line((left + right) / 2, ridge_m)}
    rails = hair.hair_guides(guides=guides)
    grooves = {f"ball/edge/{i}": 0.001 for i in range(6)}
    mesh, report = hair.hair_sheet(rails, pairs="named", groove_m=grooves)
    assert report["seams"].keys() == grooves.keys()
    for i in range(6):
        for place in line(i * np.pi / 3)[:5]:
            away = np.linalg.norm(mesh.point["position"] - np.array(place) * 0.99, axis=1).min()
            assert away < 1e-4


def test_named_rows_sort_by_number() -> None:
    g = hair.hair_guides(
        guides={
            f"row/{i}/{key}": {"points": [[i + x, y, z] for y in (1, 0.5, 0)]}
            for i in range(12)
            for key, x, z in [("A", 0, 0), ("B", 0.8, 0), ("T", 0.4, 0.2)]
        }
    )
    _, info = hair.hair_sheet(g, pairs="named")
    assert info["names"] == [f"row/{i}" for i in range(12)]
