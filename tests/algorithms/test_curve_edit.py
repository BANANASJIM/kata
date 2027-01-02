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
    edit = {"move_m": [[0.5, 0, 0, 0], [1, 0.02, 0, 0]], "width_scale": [1, 1.15, 1]}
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
    edit: curve.CurveEdit = {"move_m": [[0, 0, 0, 0.001]], "width_scale": 0.8}
    moved, report = curve.curve_edit(g, edits={"hem/1": edit})
    shared = len(_path(g, "hem/edge/1"))
    assert report["shared"] == {"hem/1": shared}
    assert report["changed"] == ["hem/1"]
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
        curve.curve_edit(g, edits={"hem/edge/1": {"width_scale": 0.5}})


def test_ribbon_uses_distance_and_scales_width_and_thickness() -> None:
    guide = {"points": [[0, 0, 0], [0, 0.01, 0], [0, 0.1, 0]], "width": 0.02, "thickness": 0.004}
    g = hair.hair_guides(guides={"bow": guide})
    edit: curve.CurveEdit = {"move_m": [[0, 0, 0, 0], [1, 0.02, 0, 0]], "width_scale": [1, 0.5], "height_scale": 2}
    moved, _ = curve.curve_edit(g, edits={"bow": edit})
    np.testing.assert_allclose(moved.point["position"][:, 0], [0, 0.002, 0.02])
    np.testing.assert_allclose(moved.point["curve_width"], [0.02, 0.019, 0.01])
    np.testing.assert_allclose(moved.point["curve_thickness"], 0.008)
    hair.hair_cards(moved)
    _, report = curve.curve_edit(g, edits={"region/bow": {"width_scale": 0.5}})
    assert report["changed_lines"] == ["bow"]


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
    same, report = curve.curve_edit(g, edits={"hem/1": {"width_scale": 0.5}})
    assert digest(same) == digest(g)
    assert "hem/1" in report["warnings"][0]


def test_a_blunt_hem_narrows_even_where_the_pointed_edges_meet(tmp_path: Path) -> None:
    g = _lines(_row(tmp_path, over="next"))
    narrow, _ = curve.curve_edit(g, edits={"hem/1": {"width_scale": 0.5}})

    def tip_width(lines: kata.Geometry) -> float:
        blunt = lines.replace(point={"position": lines.point["position"] + lines.point["curve_uncut_offset"]})
        return float(np.linalg.norm(_path(blunt, "hem/1/A")[-1] - _path(blunt, "hem/1/B")[-1]))

    assert tip_width(g) > 0
    assert tip_width(narrow) == pytest.approx(tip_width(g) / 2)


def _turns(line: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    steps = np.diff(line.astype(float), axis=0)
    steps /= np.linalg.norm(steps, axis=1)[:, None]
    return np.asarray(np.degrees(np.arccos(np.clip((steps[:-1] * steps[1:]).sum(1), -1, 1))))


def test_release_is_smooth_on_both_rims(tmp_path: Path) -> None:
    g = _lines(_row(tmp_path, split_u=0.6))
    fork = len(_path(g, "hem/edge/1")) - 1
    for edit in ({"width_scale": 0.6}, {"move_m": [[0, 0.008, 0, 0]]}):
        moved, _ = curve.curve_edit(g, edits={"hem/1": edit})
        for name in ("hem/1/A", "hem/1/B"):
            turn = _turns(_path(moved, name))[fork - 1]
            assert turn < _turns(_path(g, name))[fork - 1] + 10


def test_shared_edge_carries_both_crests_and_fades_into_both_tips(tmp_path: Path) -> None:
    g = _lines(_row(tmp_path))
    moved, report = curve.curve_edit(g, edits={"hem/edge/1": {"move_m": [[0, 0, 0, 0.006]]}})
    hair.hair_sheet(moved, pairs="named")
    assert report["changed"] == ["hem/0", "hem/1"]
    fork = len(_path(g, "hem/edge/1")) - 1
    for name in ("hem/0/B", "hem/1/A"):
        crest = name[:-1] + "T"
        assert _path(moved, crest)[fork, 2] > _path(g, crest)[fork, 2]
        assert _turns(_path(moved, name))[fork - 1] < _turns(_path(g, name))[fork - 1] + 5
        np.testing.assert_array_equal(_path(moved, name)[-1], _path(g, name)[-1])


def test_editing_a_rim_keeps_its_neighbour_fixed(tmp_path: Path) -> None:
    g = _lines(_row(tmp_path))
    moved, report = curve.curve_edit(g, edits={"hem/1/A": {"move_m": [[0, 0, 0, 0.005]]}})
    np.testing.assert_array_equal(_path(g, "hem/0/B"), _path(moved, "hem/0/B"))
    assert report["shared"] == {"hem/1/A": len(_path(g, "hem/edge/1"))}
    assert report["changed"] == ["hem/1"]
    assert set(report["changed_lines"]) == {"hem/1/A", "hem/1/T"}


def test_a_hold_runs_smoothly_into_a_tip_move() -> None:
    line = [[0, y, 0] for y in np.linspace(0, 0.12, 201)]
    g = hair.hair_guides(
        guides={
            f"bow/{key}": {"points": np.add(line, [x, 0, z]).tolist()}
            for key, x, z in (("A", -0.008, 0), ("B", 0.008, 0), ("T", 0, 0.004))
        }
    )
    edit = {"move_m": [[0.5, 0, 0, 0], [1, 0.02, 0.006, 0]]}
    moved, _ = curve.curve_edit(g, edits={"bow": edit})
    for name in ("bow/A", "bow/B", "bow/T"):
        assert _turns(_path(moved, name)).max() < 1
        np.testing.assert_array_equal(_path(moved, name)[:101], _path(g, name)[:101])


def test_warn_about_metres_and_name_the_bad_key() -> None:
    g = hair.hair_guides(guides={"bow": {"points": [[0, 0, 0], [0, 0.12, 0]]}})
    _, report = curve.curve_edit(g, edits={"bow": {"move_m": [[1, 8, 0, 0]]}})
    assert "metres" in report["warnings"][0]
    with pytest.raises(ValueError, match=r"width.*width_scale"):
        curve.curve_edit(g, edits={"bow": {"width": 0.02}})


def test_a_short_shared_root_only_softens_the_start_of_the_edit(tmp_path: Path) -> None:
    g = _lines(_row(tmp_path, split_u=0.1))
    name = "hem/1"
    edit = {"move_m": [[0.25, 0, 0, 0.004], [0.65, 0, 0, 0.004]], "width_scale": [1, 0.6, 0.6]}
    moved, report = curve.curve_edit(g, edits={name: edit})
    a, b = (_path(g, f"{name}/{side}") for side in "AB")
    left, right = (_path(moved, f"{name}/{side}") for side in "AB")
    shift = (left + right - a - b) / 2
    widths = np.linalg.norm(left - right, axis=1)
    original = np.linalg.norm(a - b, axis=1)
    np.testing.assert_allclose(shift[len(a) // 4 :, 2], 0.004, atol=1e-7)
    i = len(a) // 2
    assert widths[i] / original[i] == pytest.approx(0.6)
    start = report["shared"][name]
    ramp = report["transition"][name]
    assert 0 < shift[start, 2] < 0.004
    for j, sample in enumerate(ramp, start):
        np.testing.assert_allclose(sample["move_m"], shift[j], atol=1e-7)
        assert sample["width_scale"] == pytest.approx(widths[j] / original[j])
    assert ramp
    assert ramp[-1]["u"] < 0.25


def _columns(g: kata.Geometry, name: str) -> dict[str, np.ndarray[Any, Any]]:
    rows = np.unique(g.edge["point"][g.edge[f"region/{name}"]])
    return {key: column[rows] for key, column in g.point.items()}


def _lock(x: float, *, name: str = "hem/1", points: int = 9) -> kata.Geometry:
    line = [[x, y, 0.01] for y in np.linspace(0, 0.1, points)]
    sides = {"A": [-0.01, 0, 0], "B": [0.01, 0, 0], "T": [0, 0, 0.005]}
    g = hair.hair_guides(guides={f"{name}/{k}": {"points": np.add(line, v).tolist()} for k, v in sides.items()})
    assert isinstance(g, kata.Geometry)
    return g


def _report(c: kata.Character, step: str) -> dict[str, Any]:
    report = c.report(step)
    assert report is not None
    return report


def _same_but_for(before: kata.Geometry, after: kata.Geometry, *names: str) -> None:
    for strip in {"hem/0", "hem/1", "hem/2"}.difference(names):
        for side in "ABT":
            old, new = (_columns(g, f"{strip}/{side}") for g in (before, after))
            for key, column in old.items():
                np.testing.assert_array_equal(column, new[key])


def test_taking_out_a_strip_leaves_its_neighbours_and_their_loft(tmp_path: Path) -> None:
    c = _row(tmp_path)
    c = c.apply(hair.hair_sheet, "hair", id="loft", rails=kata.Live("lines"), pairs="named")
    out = c.apply(curve.curve_edit, "lines", id="drop", curves=kata.At("lines"), edits={"hem/1": None})
    before, after = _lines(c), _lines(out)
    _same_but_for(before, after, "hem/1")
    assert not [key for key in after.edge if key.startswith(("region/hem/1", "region/hem/edge/"))]
    assert len(after.point["id"]) == len(np.unique(after.edge["point"]))
    assert _report(out, "drop")["removed"] == ["hem/1"]
    assert _report(out, "loft")["names"] == ["hem/0", "hem/2"]
    hair.hair_sheet(curve.curve_edit(after, edits={"hem/0": {"width_scale": 0.5}})[0], pairs="named")
    assert digest(_lines(out.remove("drop"))) == digest(before)
    with pytest.raises(ValueError, match=r"no strip or line 'hem/1'.*earlier step.*did you mean 'hem/[02]'"):
        curve.curve_edit(after, edits={"hem/1": {"width_scale": 0.5}})


def test_a_shared_edge_keeps_its_name_while_two_strips_use_it(tmp_path: Path) -> None:
    g = _lines(_row(tmp_path))
    out, _ = curve.curve_edit(g, edits={"hem/0": None})
    assert [key for key in out.edge if "edge" in key] == ["region/hem/edge/2"]
    _same_but_for(g, out, "hem/0")
    none, _ = curve.curve_edit(g, edits={"hem/0": None, "hem/1": None})
    assert set(none.edge) == {"point", "region/hem/2/A", "region/hem/2/B", "region/hem/2/T"}


def test_take_out_a_strip_that_does_not_loft(tmp_path: Path) -> None:
    good = _lines(_row(tmp_path))
    g, report = curve.curve_edit(good, new=_lock(0.2, name="bad"))
    assert report["added"] == ["bad"]
    broken = g.replace(edge={"region/bad/B": None})
    with pytest.raises(ValueError, match="bad/B"):
        hair.hair_sheet(broken, pairs="named")
    fixed, _ = curve.curve_edit(broken, edits={"bad": None})
    for a, b in zip(hair.hair_sheet(fixed, pairs="named")[:1], hair.hair_sheet(good, pairs="named")[:1], strict=True):
        np.testing.assert_array_equal(a.point["position"], b.point["position"])


def test_a_redrawn_strip_takes_the_old_name_and_later_edits(tmp_path: Path) -> None:
    c = _row(tmp_path)
    before = _lines(c)
    c = c.apply(hair.hair_guides, "drawn", id="draw", guides=_guides(_lock(0.06)))
    c = c.apply(curve.curve_edit, "lines", id="redraw", curves=kata.At("lines"), new=kata.Live("drawn"))
    edit = {"hem/1": {"move_m": [[0, 0, 0, 0.01]]}}
    c = c.apply(curve.curve_edit, "lines", id="lift", curves=kata.At("lines"), edits=edit)
    after = _lines(c)
    _same_but_for(before, after, "hem/1")
    assert _report(c, "redraw")["replaced"] == ["hem/1"]
    for side in "ABT":
        drawn = _path(_lock(0.06), f"hem/1/{side}")
        np.testing.assert_allclose(_path(after, f"hem/1/{side}"), np.add(drawn, [0, 0, 0.01]), atol=1e-7)
    hair.hair_sheet(after, pairs="named")
    assert digest(_lines(c.remove("lift").remove("redraw"))) == digest(before)


def _guides(g: kata.Geometry) -> dict[str, Any]:
    return {key[7:]: {"points": _path(g, key[7:]).tolist()} for key in g.edge if key.startswith("region/")}


def test_ribbons_and_their_branches_are_taken_out_by_line() -> None:
    bow = {"points": [[0, 0, 0], [0, 0.1, 0], [0, 0.2, 0]], "width": 0.02}
    g = hair.hair_guides(guides={"bow": bow, "tail": {"parent": "bow", "branch_at": 1, "points": [[0.1, 0.1, 0]]}})
    alone, _ = curve.curve_edit(g, edits={"bow": None})
    np.testing.assert_allclose(_path(alone, "tail"), [[0, 0.1, 0], [0.1, 0.1, 0]], atol=1e-8)
    assert len(alone.point["id"]) == len(_path(alone, "tail"))
    wide = hair.hair_guides(guides={"bow": {**bow, "width": 0.05}})
    swapped, report = curve.curve_edit(g, edits={"tail": None}, new=wide)
    np.testing.assert_allclose(swapped.point["curve_width"], 0.05)
    assert (report["removed"], report["replaced"], report["added"]) == (["tail"], ["bow"], [])
    with pytest.raises(ValueError, match="every line"):
        curve.curve_edit(g, edits={"bow": None, "tail": None})


def test_names_that_cannot_be_taken_out_say_why(tmp_path: Path) -> None:
    g = _lines(_row(tmp_path))
    for name, strips in (("hem/1/T", "hem/1"), ("hem/edge/1", "hem/0, hem/1")):
        with pytest.raises(ValueError, match=f"{name}' is part of {strips}"):
            curve.curve_edit(g, edits={name: None})
    with pytest.raises(ValueError, match="in new as well"):
        curve.curve_edit(g, edits={"hem/1": {"width_scale": 2}}, new=_lock(0))
    rim = hair.hair_guides(guides={"hem/1/A": {"points": [[0, 0, 0], [0, 0.1, 0]]}})
    with pytest.raises(ValueError, match="part of hem/1"):
        curve.curve_edit(g, new=rim)
    sheet = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    sheet = sheet.replace(edge={"point": [[0, 1]], "region/fold": [True]})
    with pytest.raises(ValueError, match="extract_faces"):
        curve.curve_edit(sheet, edits={"fold": None})


def test_trace_points_of_a_redrawn_strip_to_the_drawing(tmp_path: Path) -> None:
    c = _row(tmp_path).apply(hair.hair_guides, "drawn", id="draw", guides=_guides(_lock(0.06)))
    c = c.apply(curve.curve_edit, "lines", id="redraw", curves=kata.At("lines"), new=kata.Live("drawn"))
    for name, step in (("hem/0/T", "trace"), ("hem/1/T", "draw")):
        point = int(_columns(_lines(c), name)["id"][0])
        assert step in c.trace("lines", [point])
