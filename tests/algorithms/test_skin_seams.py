"""Binding and smoothing on the two banks of a cut and on cloth that only touches."""

from typing import Any

import numpy as np
import pytest

from kata.algorithms import hair, rig, skin
from kata.core.value import Geometry, Skeleton


def panels(*, folded: bool = False, gap: float = 0) -> tuple[Geometry, Skeleton]:
    a, b = ([0.1, 0, 0.006] if folded else [-0.1, 0, 0]), [0.1, 0, 0]
    up = np.array([0, 0.1, 0])
    s: Skeleton = rig.append_chains(
        chains=[[("root", [0, 0, 0])], [("A", a), ("A1", a + up)], [("B", b), ("B1", b + up)]]
    )
    p = [[x, y, z] for x, _, z in ([-gap / 2, 0, 0], a, [gap / 2, 0, 0], b) for y in (0, 0.1)]
    g = Geometry.polygons(p, [[2, 0, 1, 3], [4, 6, 7, 5]], 4, point_ids=np.arange(10, 18))
    return g, s


def bind(g: Geometry, s: Skeleton, **options: Any) -> tuple[Geometry, dict[str, Any]]:  # noqa: ANN401
    out, report = skin.bind_chains(
        g, s, root_joint="root", chains=[["A", "A1"], ["B", "B1"]], root_blend_m=0, falloff_m=0.125, **options
    )
    return out, report


@pytest.mark.gpu
def test_facing_layers_can_move_apart_after_binding() -> None:
    g, s = panels(folded=True)
    out, report = bind(g, s, metric="geodesic", smooth_iters=0)
    posed = rig.pose_skeleton(s, transforms={"A": {"move": [0, 0, 0.03]}})
    p = skin.pose_skin(out, posed, rest=s).point["position"]
    np.testing.assert_allclose(p[:2, 2] - p[4:6, 2], 0.03, atol=1e-6)
    assert report["seam_vertices_welded"] == 0


def test_facing_layers_with_equal_border_weights_smooth_separately() -> None:
    g, s = panels(folded=True)
    g = g.replace(point={"skin_joint": [[0], [0], [1], [1], [0], [0], [3], [3]], "skin_weight": [[1.0]] * 8})
    out, report = skin.smooth_weights(g, s, iterations=3)
    assert 3 not in out.point["skin_joint"][:4]
    assert 1 not in out.point["skin_joint"][4:]
    assert report["seam_vertices_welded"] == 0
    _, report = skin.smooth_weights(g, s, weld_seams=True)
    assert report["seam_vertices_welded"] == 4


@pytest.mark.parametrize("metric", ["euclidean", "geodesic"])
@pytest.mark.parametrize("smooth_iters", [0, 2])
def test_partial_binding_holds_the_whole_cut_and_counts_only_bound_rows(metric: str, smooth_iters: int) -> None:
    g, s = panels()
    g = g.replace(point={"skin_joint": [[1, 0, 3]] * 8, "skin_weight": [[0.8, 0, 0.2]] * 8}, whole={"joints": s.names})
    out, r = bind(
        g, s, metric=metric, ids=[10, 11, 12, 13], weld_seams=True, smooth_iters=smooth_iters, max_influences=1
    )
    for name in ("skin_joint", "skin_weight"):
        np.testing.assert_array_equal(out.point[name][[0, 1, 4, 5, 6, 7]], g.point[name][[0, 1, 4, 5, 6, 7]])
    assert r["seam_vertices_welded"] == r["seam_groups_welded"] == 0
    assert r["bound_points"] == 2


@pytest.mark.gpu
@pytest.mark.parametrize("smooth_iters", [0, 2])
def test_near_copies_choose_one_joint_together(smooth_iters: int) -> None:
    g, s = panels(gap=8e-6)
    out, r = bind(g, s, smooth_iters=smooth_iters, max_influences=1, weld_seams=True)
    np.testing.assert_array_equal(out.point["skin_joint"][:2], out.point["skin_joint"][4:6])
    assert (r["seam_groups_welded"], r["seam_vertices_welded"]) == (2, 4)
    posed = rig.pose_skeleton(s, transforms={"A": {"move": [0, 0, 0.03]}})
    p = skin.pose_skin(out, posed, rest=s).point["position"]
    np.testing.assert_allclose(p[:2, 2], p[4:6, 2], atol=1e-6)


@pytest.mark.parametrize("smooth_iters", [0, 2])
def test_fractional_binding_uses_the_weakest_selection_for_each_cut_point(smooth_iters: int) -> None:
    g, s = panels()
    out, report = bind(g, s, metric="geodesic", weights=[0.25, 0.25, 1, 1, 1, 1, 1, 1], smooth_iters=smooth_iters)
    for name in ("skin_joint", "skin_weight"):
        np.testing.assert_array_equal(out.point[name][:2], out.point[name][4:6])
    root = (out.point["skin_weight"] * (out.point["skin_joint"] == 0)).sum(1)
    if not smooth_iters:
        np.testing.assert_allclose(root[:2], 0.75)
    assert report["mean_root_weight"] == pytest.approx(root.mean())


@pytest.mark.parametrize("metric", ["euclidean", "geodesic"])
def test_rebind_single_influence_columns(metric: str) -> None:
    g, s = panels()
    flat = g.replace(point={"skin_joint": [0] * 8, "skin_weight": [1.0] * 8})
    out, _ = bind(flat, s, metric=metric, smooth_iters=0)
    reference, _ = bind(g, s, metric=metric, smooth_iters=0)
    for name in ("skin_joint", "skin_weight"):
        np.testing.assert_array_equal(out.point[name], reference.point[name])


def test_only_warn_about_borders_in_use() -> None:
    g, s = panels()
    g = g.replace(point={"skin_joint": [[0]] * 4 + [[1]] * 4, "skin_weight": [[1.0]] * 8})
    for _, report in (
        skin.smooth_weights(g, s, iterations=0),
        skin.smooth_weights(g, s, relax=0),
        bind(g, s, ids=[12, 13], metric="geodesic"),
    ):
        assert not report["seams_undecided"]
        assert not report.get("warnings")
    _, report = bind(g, s, metric="geodesic")
    assert report["seams_undecided"] == [10, 11, 14, 15]
    assert "separately" in report["warnings"][0]


@pytest.mark.gpu
def test_compression_respects_facing_layers_unless_both_borders_are_named() -> None:
    g, _ = panels(folded=True)
    g = g.replace(point={"skin_joint": [[0]] * 8, "skin_weight": [[1.0]] * 8})
    _, separate = skin.skin_compress(g)
    _, joined = skin.skin_compress(g, weld_seams=[10, 11, 14, 15])
    assert separate["seam_vertices_welded"] == 0
    assert joined["seam_vertices_welded"] == 4


def test_rebinding_averages_existing_weights_before_limiting_influences() -> None:
    g, s = panels()
    g = g.replace(point={"skin_joint": [[1, 3]] * 8, "skin_weight": [[0.502, 0.498]] * 4 + [[0.498, 0.502]] * 4})
    out, report = bind(g, s, weights=[0.5] * 8, smooth_iters=0, max_influences=1)
    assert (report["seam_groups_welded"], report["seam_vertices_welded"]) == (2, 4)
    np.testing.assert_array_equal(out.point["skin_joint"][:2], out.point["skin_joint"][4:6])
    assert report["max_dropped_weight"] == pytest.approx(0.5)


def test_a_cut_continues_through_a_tight_fold() -> None:
    # A strip doubles back near one end of the seam. Only the far end opens out flat.
    line = [[0, y, 0] for y in range(4)]
    left = [[-1, y, 0] for y in range(4)]
    right = [[-1, 0, 0.06], [-1, 1, 0.06], [1, 2, 0], [1, 3, 0]]
    faces = [[i, i + 1, i + 5, i + 4] for i in range(3)] + [[i + 1, i, i + 4, i + 5] for i in range(8, 11)]
    g = Geometry.polygons(line + left + line + right, faces, 4).replace(
        point={"skin_joint": [[0]] * 12 + [[1]] * 4, "skin_weight": [[1.0]] * 16}
    )
    s = rig.append_chains(chains=[[("a", [0, 0, 0]), ("b", [1, 0, 0])]])
    out, report = skin.smooth_weights(g, s, iterations=1)
    assert report["seam_groups_welded"] == 4
    for name in ("skin_joint", "skin_weight"):
        np.testing.assert_array_equal(out.point[name][:4], out.point[name][8:12])


@pytest.mark.parametrize("metric", ["euclidean", "geodesic"])
@pytest.mark.parametrize("weld", [None, False])
def test_crossing_cards_keep_their_own_rings(metric: str, *, weld: bool | None) -> None:

    guides = hair.hair_guides(
        guides={
            "left": {"points": [[-0.05, 0, 0], [0, 0.05, 0], [0.05, 0.1, 0]], "width": 0.018},
            "right": {"points": [[0.05, 0, 5e-6], [0, 0.05, 5e-6], [-0.05, 0.1, 5e-6]], "width": 0.018},
        }
    )
    cards, _ = hair.hair_cards(guides, section="diamond", max_turn_deg=None)
    _, s = panels()
    out, report = skin.bind_chains(
        cards,
        s,
        chains=[["A", "A1"]],
        root_joint="root",
        region="left",
        metric=metric,
        weld_seams=weld,
        smooth_iters=0,
        root_blend_m=0,
    )
    left = np.unique(cards.corner["point"][np.repeat(cards.face["region/left"], cards.face["size"])])
    active = (out.point["skin_weight"] * (out.point["skin_joint"] == 1)).sum(1)
    np.testing.assert_array_equal(np.flatnonzero(active), left)
    assert report["bound_points"] == len(left)
    assert report["seam_vertices_welded"] == 0


def test_each_layer_of_a_lined_panel_keeps_its_own_cut_closed() -> None:
    # Two matching borders in each layer, with less than the seam tolerance between the layers.
    points: list[list[float]] = []
    faces = []
    for side in (1, -1):
        for x in (-0.1, 0.1):
            i = len(points)
            points.extend([[0, y, side * 4e-6] for y in (0, 0.1)])
            points.extend([[x, y, side * 0.003004] for y in (0, 0.1)])
            face = [i, i + 1, i + 3, i + 2]
            faces.append(face if side * x < 0 else face[::-1])
    g = Geometry.polygons(points, faces, 4).replace(
        point={"skin_joint": [[1]] * 6 + [[0]] * 2 + [[3]] * 6 + [[0]] * 2, "skin_weight": [[1.0]] * 16}
    )
    _, s = panels()
    out, report = skin.smooth_weights(g, s, iterations=3)
    assert report["seam_groups_welded"] == 4
    for name in ("skin_joint", "skin_weight"):
        np.testing.assert_array_equal(out.point[name][[0, 1, 8, 9]], out.point[name][[4, 5, 12, 13]])
    assert 3 not in out.point["skin_joint"][:8]
    assert 1 not in out.point["skin_joint"][8:]
    _, report = skin.smooth_weights(g, s, weld_seams=[0, 1, 4, 5])
    assert report["seam_groups_welded"] == 2
    assert not report["seams_undecided"]
