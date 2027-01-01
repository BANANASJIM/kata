"""From flat panels to a subdivided garment."""

from pathlib import Path

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, surface
from kata.core import packing


def test_open_slit_and_shared_uv_seam() -> None:
    left = [[[x, y, 0] for x in (-1.0, 0.0)] for y in (0.0, 1.0, 2.0)]
    right = [[[x, y, 0] for x in (1.0, 0.0)] for y in (2.0, 1.0, 0.0)]
    g, report = surface.surface_panels(
        {"a": {"rows": left}, "b": {"rows": right}},
        seams=[[{"panel": "a", "edge": "right", "range": (0, 1)}, {"panel": "b", "edge": "right", "range": (2, 1)}]],
        quads=True,
    )
    a, b = [report["charts"][name]["point_ids"] for name in ("a", "b")]
    assert a.dtype == b.dtype == np.uint64
    assert len(g.point["id"]) == 10
    assert a[2, 1] != b[0, 1]
    np.testing.assert_array_equal(a[:2, 1], b[:0:-1, 1])
    np.testing.assert_array_equal(g.face["size"], [4] * 4)
    np.testing.assert_array_equal(g.face["region/a"], [True, True, False, False])
    rows = packing.id_rows(g.point["id"], a[:1, 1])
    uv = g.corner["uv"][g.corner["point"] == rows[0]]
    assert len(np.unique(uv, axis=0)) == 2
    assert len(surface.subd_evaluate(g, level=1)[0].face["id"]) == 16


def test_quad_panel_rejects_lining_and_collapsed_tips() -> None:
    rows = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]]
    with pytest.raises(ValueError, match="nondegenerate"):
        surface.surface_panels({"a": {"rows": rows}}, quads=True)
    with pytest.raises(ValueError, match="surface_shell"):
        surface.surface_panels({"a": {"rows": rows}}, quads=True, thickness=0.02)


def test_roll_follows_selected_rim_and_raised_line() -> None:
    g = surface.subd_cage([[[x * 0.002, y * 0.002, 0.0] for x in range(15)] for y in range(10)])
    ids = g.point["id"].reshape(10, 15)
    g, _ = mesh.tag_region(g, "hem", line=ids[0].tolist())
    g, _ = mesh.tag_region(g, "stitch", line=ids[:, 7].tolist())
    shell, _ = surface.surface_shell(g, thickness_m=0.001, roll_m=0.001, rim="hem", seams_m={"stitch": 0.001})
    z = shell.point["position"][:150, 2].reshape(10, 15)
    assert z[0, 0] > 0
    assert z[1, 0] > z[0, 0] > z[-1, 0]
    assert z[6, 7] > z[6, 2] + 0.0008
    assert "_hem_scale" not in shell.point
    assert shell.face["region/rim"].sum() == 14
    g, _ = mesh.tag_region(g, "upper", line=ids[:6, 7].tolist())
    g, _ = mesh.tag_region(g, "lower", line=ids[5:, 7].tolist())
    split, _ = surface.surface_shell(
        g, thickness_m=0.001, roll_m=0.001, rim="hem", seams_m={"upper": 0.001, "lower": 0.001}
    )
    np.testing.assert_array_equal(split.point["position"], shell.point["position"])


def test_hem_eases_off_at_a_tight_turn() -> None:
    ring = surface.subd_cage(
        [[[0.001, 0, z], [0, 0.001, z], [-0.001, 0, z], [0, -0.001, z]] for z in (0, 0.003)], closed=True
    )
    rolled, _ = surface.surface_shell(ring, thickness_m=0.0001, roll_m=0.001)
    np.testing.assert_allclose(rolled.point["position"][:8], ring.point["position"], atol=1e-8)


@pytest.mark.parametrize("name", ["front", "lining", "rim"])
def test_shell_keeps_a_panel_name(name: str) -> None:
    rows = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]]
    g, _ = surface.surface_panels({name: {"rows": rows}}, quads=True)
    shell, report = surface.surface_shell(g, thickness_m=0.001)
    assert report["regions"][name] == "shell." + name
    assert shell.face["region/" + name].all()
    assert shell.face["region/shell." + name].sum() == (4 if name == "rim" else 1)
    assert report["limit"]["front"]["min_mm"] > 0


def test_panel_point_ids_survive_receipts(tmp_path: Path) -> None:
    panels = {"front": {"rows": [[[x, y, 0.0] for x in (0.0, 1.0)] for y in (0.0, 1.0, 2.0)]}}
    g, report = surface.surface_panels(panels, quads=True)
    ids = np.array(report["charts"]["front"]["point_ids"])
    assert ids.dtype == np.uint64
    np.testing.assert_array_equal(g.point["id"], ids.ravel())
    mesh.tag_region(g, "edge", line=ids[:, 0].tolist())
    lib = kata.Library(tmp_path / "library")
    c = kata.Character(lib).apply(surface.surface_panels, "panel", id="sew", panels=panels, quads=True)
    kata.save(c, tmp_path / "test.kata")
    reopened = kata.open(tmp_path / "test.kata", lib)
    assert reopened.reports["sew"]["charts"]["front"]["point_ids"] == ids.tolist()


def test_quad_seam_explains_reversed_faces_and_overlapping_runs() -> None:
    a = [[[-1.0, y, 0.0], [0.0, y, 0.0]] for y in (0.0, 1.0, 2.0)]
    b = [[[0.0, y, 0.0], [1.0, y, 0.0]] for y in (0.0, 1.0, 2.0)]
    c = [[[0.0, y, 0.0], [0.0, y, 1.0]] for y in (0.0, 1.0, 2.0)]
    panels: dict[str, surface.PanelSpec] = {"back": {"rows": a}, "front": {"rows": [row[::-1] for row in b]}}
    side: surface.PanelBoundary = {"panel": "back", "edge": "right"}
    with pytest.raises(ValueError, match=r"seam 0 .*back.*front.*reverse front's columns"):
        surface.surface_panels(panels, seams=[[side, {"panel": "front", "edge": "right"}]], quads=True)
    panels["front"] = {"rows": b}
    panels["flap"] = {"rows": c}
    with pytest.raises(ValueError, match=r"seam 1 .*back.*flap.*seam 0 .*back.*front.*split"):
        surface.surface_panels(
            panels,
            seams=[[side, {"panel": "front", "edge": "left"}], [side, {"panel": "flap", "edge": "left"}]],
            quads=True,
        )
    with pytest.raises(ValueError, match=r"seam 0 .*two consecutive"):
        surface.surface_panels(
            panels,
            seams=[
                [
                    {"panel": "back", "edge": "right", "range": (1, 1)},
                    {"panel": "front", "edge": "left", "range": (1, 1)},
                ]
            ],
            quads=True,
        )


@pytest.mark.parametrize("lower", [0.0009, np.nextafter(0.001, 0.0)])
def test_joined_seams_use_the_higher_crest(lower: float) -> None:
    g = surface.subd_cage([[[x * 0.001, y * 0.001, 0.0] for x in range(15)] for y in range(31)])
    ids = g.point["id"].reshape(31, 15)
    g, _ = mesh.tag_region(g, "upper", line=ids[:16, 7].tolist())
    g, _ = mesh.tag_region(g, "lower", line=ids[15:, 7].tolist())
    shell, _ = surface.surface_shell(g, thickness_m=0.001, seams_m={"upper": 0.001, "lower": lower})
    z = shell.point["position"][: ids.size, 2].reshape(ids.shape)
    assert z[15, 7] == pytest.approx(z[6, 7])
    assert z[24, 7] == pytest.approx(z[6, 7] * lower / 0.001)
    assert z.max() <= 0.001


def test_roll_and_crease_have_the_same_reach_on_fine_and_coarse_grids() -> None:
    def profile(n: int) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
        step = 0.001 / n
        g = surface.subd_cage([[[i * step, j * step, 0.0] for i in range(10 * n + 1)] for j in range(8 * n + 1)])
        ids = g.point["id"].reshape(8 * n + 1, 10 * n + 1)
        g, _ = mesh.tag_region(g, "hem", line=ids[0].tolist())
        g, _ = mesh.tag_region(g, "stitch", line=ids[:, 0].tolist())
        shell, _ = surface.surface_shell(g, thickness_m=0.0001, roll_m=0.0001, rim="hem", seams_m={"stitch": 0.0001})
        z: np.ndarray[tuple[int, int], np.dtype[np.float32]] = shell.point["position"][: ids.size, 2].reshape(
            ids.shape
        )[::n, ::n]
        return z

    coarse = profile(1)
    fine = profile(10)
    np.testing.assert_allclose(coarse, fine, atol=1e-9)
    assert fine[0, 0] == pytest.approx(fine[0, 10])
    assert fine[8, 6] < 0


def test_rolled_hem_thickens_with_local_scale() -> None:
    g = surface.subd_cage([[[x * 0.002, y * 0.002, 0.0] for x in range(8)] for y in range(8)])
    g = g.replace(point={"fabric": np.full(64, 0.5)})
    shell, _ = surface.surface_shell(g, thickness_m=0.001, roll_m=0.001, scale="fabric")
    outer, lining = np.split(shell.point["position"], 2)
    np.testing.assert_allclose(np.linalg.norm(outer - lining, axis=1), 0.5 * (0.001 + 0.48 * outer[:, 2]), atol=1e-8)


def test_oversized_roll_warns_about_self_intersections() -> None:
    g = surface.subd_cage([[[x * 0.001, y * 0.001, 0.0] for x in range(16)] for y in range(12)])
    _, plain = surface.surface_shell(g, thickness_m=0.001, roll_m=0.001)
    assert not plain["warnings"]
    _, rolled = surface.surface_shell(g, thickness_m=0.001, roll_m=0.003)
    assert rolled["crossings"]["count"] > 0
    assert any("Reduce roll_m" in w for w in rolled["warnings"])


def test_narrow_folds_that_cross_only_when_subdivided_do_not_blame_the_roll() -> None:
    rows = [[[x * 0.0004, y * 0.002, 0.004 * (x % 2)] for x in range(12)] for y in range(8)]
    _, report = surface.surface_shell(surface.subd_cage(rows), thickness_m=0.0006, roll_m=0.0001)
    assert report["crossings"]["count"] == 0
    assert report["limit"]["crossings"]["count"] > 0
    assert not report["warnings"]


def test_rolled_hem_rejects_points_that_are_not_finite() -> None:
    g = surface.subd_cage([[[x * 0.001, y * 0.001, 0.0] for x in range(10)] for y in range(10)])
    position = g.point["position"].copy()
    position[5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        surface.surface_shell(g.replace(point={"position": position}), thickness_m=0.001, roll_m=0.001)


def test_near_unsewn_edges_exclude_a_sewn_run_and_honor_reversal() -> None:
    a = [[[x, y, 0] for x in (-1, 0)] for y in range(4)]
    b = [[[x, y, 0] for x in (1, 0.000002 if y > 1 else 0)] for y in reversed(range(4))]
    panels = {"a": {"rows": a}, "b": {"rows": b}}
    seam = [{"panel": "a", "edge": "right", "range": [0, 1]}, {"panel": "b", "edge": "right", "range": [3, 2]}]
    g, report = surface.surface_panels(panels, seams=[seam], quads=True, check_seams_m=3e-6)
    assert len(g.point["id"]) == 14
    (gap,) = report["unsewn"]
    assert gap["seam"] == [seam[0] | {"range": [1, 3]}, seam[1] | {"range": [2, 0]}]
    assert gap["max_m"] == pytest.approx(2e-6)
    assert surface.surface_panels(panels, seams=[seam], quads=True, check_seams_m=1e-6)[1]["unsewn"] == []


def test_dense_open_borders_report_only_mutual_nearest_edges() -> None:
    def strip(x: float) -> dict[str, list[list[list[float]]]]:
        return {"rows": [[[u, y * 0.0002, 0.0] for u in (x, x + 0.01)] for y in range(6)]}

    panels = {"a": strip(0.0), "b": strip(0.0101)}
    _, report = surface.surface_panels(panels, quads=True, check_seams_m=0.0005)
    (match,) = report["unsewn"]
    assert match["max_m"] == pytest.approx(0.0001, abs=1e-9)
    assert match["seam"] == [
        {"panel": "a", "edge": "right", "range": [0, 5]},
        {"panel": "b", "edge": "left", "range": [0, 5]},
    ]
