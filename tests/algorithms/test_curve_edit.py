from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import curve, hair, surface
from kata.core.value import digest


def _row(folder: Path, **options: object) -> kata.Character:
    c = kata.Character(kata.Library(folder))
    base = [[[x, y, 0] for x in (0, 0.06, 0.12)] for y in (0, 0.06, 0.12)]
    c = c.apply(surface.subd_cage, "base", id="base", rows=base)
    row = {"start": base[0], "end": base[-1], "count": 3, **options}
    return c.apply(surface.surface_trace_guides, "lines", id="trace", surface=kata.Live("base"), rows={"hem": row})


def _lines(c: kata.Character) -> kata.Geometry:
    g = c["lines"]
    assert isinstance(g, kata.Geometry)
    return g


def _path(g: kata.Geometry, name: str) -> np.ndarray[Any, Any]:
    edges = g.edge["point"][g.edge[f"region/{name}"]]
    return np.asarray(g.point["position"][np.r_[edges[0, 0], edges[:, 1]]])


def test_retrace_keeps_the_bend_at_the_tip(tmp_path: Path) -> None:
    c = _row(tmp_path, over="next", width_overlap=1.2)
    edit = {"move_m": [[0.5, 0, 0, 0], [1, 0.02, 0, 0]], "width": [1, 1.15, 1]}
    swept = c.apply(curve.curve_edit, "lines", id="swing", curves=kata.At("lines"), edits={"hem/1": edit})
    step = 0.003
    fine = swept.revise("trace", step_m=step)
    original = _lines(c.revise("trace", step_m=step))
    assert len(_lines(fine).point["id"]) > len(_lines(swept).point["id"])
    for side in "ABT":
        name = f"hem/1/{side}"
        coarse = _path(_lines(swept), name)
        dense = _path(_lines(fine), name)
        np.testing.assert_allclose(dense[-1] - _path(original, name)[-1], [0.02, 0, 0], atol=1e-7)
        sampled = [np.interp(np.linspace(0, 1, len(dense)), np.linspace(0, 1, len(coarse)), col) for col in coarse.T]
        np.testing.assert_allclose(dense, np.transpose(sampled), atol=step)
    assert digest(_lines(fine.remove("swing"))) == digest(original)


def test_strip_skips_shared_sections_and_an_edge_moves_both_neighbours(tmp_path: Path) -> None:
    g = _lines(_row(tmp_path))
    edit: curve.CurveEdit = {"move_m": [[0, 0, 0, 0.001]], "width": 0.8}
    moved, report = curve.curve_edit(g, edits={"hem/1": edit})
    shared = len(_path(g, "hem/edge/1"))
    assert report["shared"] == {"hem/1": shared}
    for side in "ABT":
        for i in (0, 2):
            np.testing.assert_array_equal(_path(g, f"hem/{i}/{side}"), _path(moved, f"hem/{i}/{side}"))
        name = f"hem/1/{side}"
        np.testing.assert_array_equal(_path(g, name)[:shared], _path(moved, name)[:shared])
        assert _path(moved, name)[-1, 2] - _path(g, name)[-1, 2] == pytest.approx(0.001)
    both, _ = curve.curve_edit(g, edits={"hem/1": edit, "hem/edge/1": {"move_m": [[0, 0, 0, 0.002]]}})
    for name in ("hem/0/B", "hem/1/A"):
        np.testing.assert_allclose((_path(both, name) - _path(moved, name))[:shared, 2], 0.002, atol=1e-9)
    with pytest.raises(ValueError, match="curve_width"):
        curve.curve_edit(g, edits={"hem/edge/1": {"width": 0.5}})


def test_ribbon_uses_distance_and_scales_width_and_thickness() -> None:
    guide = {"points": [[0, 0, 0], [0, 0.01, 0], [0, 0.1, 0]], "width": 0.02, "thickness": 0.004}
    g = hair.hair_guides(guides={"bow": guide})
    edit: curve.CurveEdit = {"move_m": [[0, 0, 0, 0], [1, 0.02, 0, 0]], "width": [1, 0.5], "height": 2}
    moved, _ = curve.curve_edit(g, edits={"bow": edit})
    np.testing.assert_allclose(moved.point["position"][:, 0], [0, 0.002, 0.02])
    np.testing.assert_allclose(moved.point["curve_width"], [0.02, 0.019, 0.01])
    np.testing.assert_allclose(moved.point["curve_thickness"], 0.008)
    hair.hair_cards(moved)


def test_plain_line_runs_from_root_to_tip_even_with_reversed_ids() -> None:
    g = kata.Geometry(
        point={"position": [[0, 0, 0], [0, 1, 0]], "id": [10, 2]},
        edge={"point": [[0, 1]], "region/fold": [True]},
    )
    out, _ = curve.curve_edit(g, edits={"fold": {"move_m": [[0, 0, 0, 0], [1, 0, 0, 0.01]]}})
    np.testing.assert_allclose(out.point["position"][:, 2], [0, 0.01])
    with pytest.raises(ValueError, match="increasing"):
        curve.curve_edit(g, edits={"fold": {"move_m": [[1, 0, 0, 0], [0, 0, 0, 0]]}})
    with pytest.raises(ValueError, match="move_m"):
        curve.curve_edit(g, edits={"fold": {"move": [[0, 0, 0, 1]]}})


def test_fully_shared_strip_explains_why_it_stayed_put(tmp_path: Path) -> None:
    g = _lines(_row(tmp_path, split_u=1))
    same, report = curve.curve_edit(g, edits={"hem/1": {"width": 0.5}})
    assert digest(same) == digest(g)
    assert "hem/1" in report["warnings"][0]


def test_a_blunt_hem_narrows_even_where_the_pointed_edges_meet(tmp_path: Path) -> None:
    g = _lines(_row(tmp_path, over="next"))
    narrow, _ = curve.curve_edit(g, edits={"hem/1": {"width": 0.5}})

    def tip_width(lines: kata.Geometry) -> float:
        blunt = lines.replace(point={"position": lines.point["position"] + lines.point["curve_uncut_offset"]})
        return float(np.linalg.norm(_path(blunt, "hem/1/A")[-1] - _path(blunt, "hem/1/B")[-1]))

    assert tip_width(g) > 0
    assert tip_width(narrow) == pytest.approx(tip_width(g) / 2)
