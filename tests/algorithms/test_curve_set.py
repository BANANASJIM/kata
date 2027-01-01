"""Guide slots, shared positions and consumers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import sculpt, surface
from kata.core.algorithm import registered
from kata.core.store import Store
from kata.io.native import DiskCache

if TYPE_CHECKING:
    from pathlib import Path


def _sheet() -> list[list[list[int]]]:
    return [[[x, y, 0] for x in range(5)] for y in range(5)]


def _geometry(c: kata.Character, slot: str) -> kata.Geometry:
    value = c[slot]
    assert isinstance(value, kata.Geometry)
    return value


def _guides(c: kata.Character) -> kata.Data:
    value = c["guides"]
    assert isinstance(value, kata.Data)
    return value


def _measure(c: kata.Character) -> dict[str, Any]:
    return dict(surface.subd_measure(_geometry(c, "base"), curves=_guides(c))["curves"])


@pytest.mark.parametrize("mode", ["none", "reachable", "all"])
def test_revise_junction_propagates_to_both_lines_and_consumers(
    tmp_path: Path, mode: Literal["none", "reachable", "all"]
) -> None:
    disk = tmp_path / "cache"
    lib = kata.Library(tmp_path / "lib")
    store = Store(cache=DiskCache(disk, min_write_seconds=0))
    c = kata.Character(lib, store=store).apply(surface.subd_cage, "base", rows=_sheet())
    ids = _geometry(c, "base").point["id"].reshape(5, 5)
    lines = {
        "across": {"points": [[0, 2, 0], "join", [4, 2, 0]], "start": ids[2].tolist()},
        "along": {"points": [[2, 0, 0], "join", [2, 4, 0]], "start": ids[:, 2].tolist()},
    }
    c = c.apply(surface.curve_set, "guides", id="draw", curves=lines, anchors={"join": [2, 2, 0.25]})
    c = c.apply(surface.subd_fit, "fit", cage="base", curves=kata.Live("guides"))
    c = c.apply(
        sculpt.stroke,
        "mark",
        geometry="base",
        curve=kata.Live("guides"),
        curve_name="across",
        radius_m=0.9,
        depth_m=0.1,
    )
    anchors = {"join": [2, 2.4, 0.4]}
    changed = c.revise("draw", anchors=anchors)
    assert changed.receipt.recomputed == ("draw", "subd_fit", "stroke")
    before, after = _measure(c), _measure(changed)
    for line in lines:
        assert after[line]["max_m"] != before[line]["max_m"]
    for slot in ("fit", "mark"):
        assert not np.array_equal(_geometry(c, slot).point["position"], _geometry(changed, slot).point["position"])

    kata.save(changed, tmp_path / mode, cache=mode)
    warm = kata.Character(lib, cache=disk).changed(changed.recipe)
    assert warm.receipt.recomputed == ()
    for seen in (changed, warm, kata.open(tmp_path / mode, lib, cache=False)):
        resolved = _guides(seen).value["curves"]
        assert resolved["across"]["points"][1] == resolved["along"]["points"][1] == tuple(anchors["join"])
        assert _measure(seen) == after
        for slot in ("fit", "mark"):
            np.testing.assert_array_equal(
                _geometry(seen, slot).point["position"], _geometry(changed, slot).point["position"]
            )
        restored = seen.revise("draw", anchors={"join": [2, 2, 0.25]})
        assert _measure(restored) == before
    assert _guides(c).value["curves"]["along"]["points"][1] == (2, 2, 0.25)


def test_fitted_controls_share_anchors_and_data_is_immutable() -> None:
    anchor = [2, 2, 0]
    path = {"order": ["a", "b"], "controls": {"a": [0, 2, 0], "b": "end"}, "linear": True}
    guides = surface.curve_set(
        {"first": {"curve": path}, "next": {"points": ["end", [4, 2, 0]]}}, anchors={"end": anchor}
    )
    anchor[1] = 10
    curves = guides.value["curves"]
    assert curves["first"]["curve"]["controls"]["b"] == curves["next"]["points"][0] == (2, 2, 0)
    with pytest.raises(TypeError):
        curves["next"]["points"][0][0] = 1
    sheet = surface.subd_cage(_sheet())
    _, report = sculpt.stroke(sheet, curve=guides, curve_name="first", radius_m=1.0, depth_m=0.1)
    assert report["curve_length_m"] == pytest.approx(2.0)
    for name in (None, "unknown"):
        with pytest.raises(ValueError, match="curve_name"):
            sculpt.stroke(sheet, curve=guides, curve_name=name, radius_m=1.0)
    with pytest.raises(ValueError, match="inline"):
        surface.subd_fit(sheet, curves=guides, settings={"curves": {}})
    with pytest.raises(ValueError, match="curve_set"):
        surface.subd_measure(sheet, curves=kata.Data({"other": {}}))


def test_named_edge_geometry_is_a_linear_curve_source() -> None:
    points = [[0, 2, 0], [2, 2, 0.3], [4, 2, 0]]
    graph = kata.Geometry(
        point={"id": [2, 3, 4], "position": points},
        edge={"point": [[2, 1], [0, 1]], "region/line": [True, True]},
    )
    sheet = surface.subd_cage(_sheet())
    fit, report = surface.subd_fit(sheet, curves=graph)
    assert "line" in report["curves"]
    assert "line" in surface.subd_measure(fit, start=sheet, curves=graph)["curves"]
    marked, _ = sculpt.stroke(sheet, curve=graph, radius_m=1.0, depth_m=0.1)
    expected, _ = sculpt.stroke(sheet, curve=points, radius_m=1.0, depth_m=0.1)
    np.testing.assert_allclose(marked.point["position"], expected.point["position"])


@pytest.mark.parametrize(
    "spec",
    [
        None,
        {},
        {"points": []},
        {"points": "line"},
        {"points": [[0, 0, 0]]},
        {"points": [[0, 0, 0], [1, 2]]},
        {"points": [[0, 0, 0], [0, 0, 0]]},
        {"points": [[0, 0, 0], [1, False, 2]]},
        {"points": [[0, 0, 0], [1, "2", 2]]},
        {"points": [[0, 0, 0], [1, np.inf, 2]]},
        {"points": [[0, 0, 0], "missing"]},
        {"points": [[0, 0, 0], "end"], "surprise": 1},
        {"points": [[0, 0, 0], "end"], "tolerance_m": True},
        {"points": [[0, 0, 0], "end"], "start": [True, 0]},
        {"points": [[0, 0, 0], "end"], "at": {"0": -1}},
        {"points": [[0, 0, 0], "end"], "curve": {}},
        {"curve": {"order": ["a", "a"], "controls": {"a": "end"}}},
        {"curve": {"order": ["a", "b"], "controls": {"a": "end", "b": "other"}}},
    ],
)
def test_curve_set_rejects_invalid_specs(spec: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        surface.curve_set({"line": spec}, anchors={"end": [1, 0, 0]})


@pytest.mark.parametrize("point", [None, "end", [0, False, 0], [0, np.bool_(1), 0], [0, 0, np.nan]])
def test_curve_set_validates_every_anchor(point: object) -> None:
    with pytest.raises((TypeError, ValueError), match="anchors"):
        surface.curve_set({"line": {"points": [[0, 0, 0], [1, 0, 0]]}}, anchors={"unused": point})


def test_curve_set_rejects_cycles_and_empty_names(tmp_path: Path) -> None:
    cyclic: list[object] = []
    cyclic.append(cyclic)
    lines = {"line": {"points": [[0, 0, 0], cyclic]}}
    with pytest.raises((TypeError, ValueError)):
        surface.curve_set(lines)
    with pytest.raises(kata.Refused, match="cyclic"):
        kata.Character(kata.Library(tmp_path)).apply(surface.curve_set, "guides", curves=lines)
    for invalid in ({}, {" ": {"points": [[0, 0, 0], [1, 0, 0]]}}):
        with pytest.raises(ValueError, match="curves"):
            surface.curve_set(invalid)


@pytest.mark.parametrize(
    "curves",
    [
        {" ": {"points": [[0, 2, 0], [4, 2, 0]]}},
        {"line": {"points": [[0, 2, 0], ["4", "2", "0"]]}},
        {"line": {"points": [[0, 2, 0], [4, 2, 0]], "at": [1]}},
        {"line": {"points": [[0, 2, 0], [4, 2, 0]], "fold": "yes"}},
        {"line": {"points": [[0, 2, 0], [4, 2, 0]], "tolerance_m": 0}},
        {"line": {"points": [[0, 2, 0], [4, 2, 0]], "extra": True}},
        {"line": {"curve": None}},
        {"line": {"points": [[0, 2, 0], "missing"]}},
        {"line": {"points": [[0, 2, 0], [4, 2, 0]]}, "unused": None},
    ],
)
def test_consumers_validate_hand_built_guide_data(curves: dict[str, object]) -> None:
    cage = surface.subd_cage(_sheet())
    data = kata.Data({"curves": curves})
    for consumer in (surface.subd_fit, surface.subd_measure):
        with pytest.raises((TypeError, ValueError)):
            consumer(cage, curves=data)
    with pytest.raises((TypeError, ValueError)):
        sculpt.stroke(cage, curve=data, curve_name=next(iter(curves)), radius_m=0.8, depth_m=0.03)


def test_curve_set_supports_selector_and_multi_line_start_and_named_at() -> None:
    from kata.algorithms import mesh  # noqa: PLC0415

    cage = surface.subd_cage(_sheet())
    ids = cage.point["id"].reshape(5, 5)
    cage, _ = mesh.tag_region(cage, "left_half", line=ids[2, :3].tolist())
    cage, _ = mesh.tag_region(cage, "right_half", line=ids[2, 2:].tolist())
    cage, _ = mesh.tag_region(cage, "mid_col", line=ids[:, 2].tolist())
    cage, _ = mesh.set_landmarks(cage, points={"center": int(ids[2, 2])})

    guides_sel = surface.curve_set(
        {
            "across": {
                "points": [[0, 2, 0], [2, 2, 0.3], [4, 2, 0]],
                "start": {"union": ["left_half", "right_half"]},
                "at": {"1": {"intersect": ["left_half", "mid_col"]}},
            }
        }
    )
    guides_seq = surface.curve_set(
        {
            "across": {
                "points": [[0, 2, 0], [2, 2, 0.3], [4, 2, 0]],
                "start": ["region/left_half", "right_half"],
                "at": {"1": "center"},
            }
        }
    )
    guides_ids = surface.curve_set(
        {
            "across": {
                "points": [[0, 2, 0], [2, 2, 0.3], [4, 2, 0]],
                "start": ids[2].tolist(),
                "at": {"1": int(ids[2, 2])},
            }
        }
    )
    fit_sel, _ = surface.subd_fit(cage, curves=guides_sel)
    fit_seq, _ = surface.subd_fit(cage, curves=guides_seq)
    fit_ids, _ = surface.subd_fit(cage, curves=guides_ids)
    np.testing.assert_allclose(fit_sel.point["position"], fit_ids.point["position"], atol=1e-6)
    np.testing.assert_allclose(fit_seq.point["position"], fit_ids.point["position"], atol=1e-6)
    meas = surface.subd_measure(fit_sel, start=cage, curves=guides_sel)
    assert meas["curves"]["across"]["max_m"] < 0.05

    for bad_spec in (
        {"points": [[0, 0, 0], [1, 0, 0]], "start": {"union": []}},
        {"points": [[0, 0, 0], [1, 0, 0]], "start": {"union": ["a"], "intersect": ["b"]}},
        {"points": [[0, 0, 0], [1, 0, 0]], "start": {"union": [10, 20]}},
        {"points": [[0, 0, 0], [1, 0, 0]], "start": {"union": [[1, 2, 3]]}},
        {"points": [[0, 0, 0], [1, 0, 0]], "start": ["left_half", 12]},
        {"points": [[0, 0, 0], [1, 0, 0]], "start": ["region/"]},
        {"points": [[0, 0, 0], [1, 0, 0]], "at": {"0": ""}},
        {"points": [[0, 0, 0], [1, 0, 0]], "at": {"0": "region/"}},
        {"points": [[0, 0, 0], [1, 0, 0]], "at": {"0": True}},
        {"points": [[0, 0, 0], [1, 0, 0]], "at": {"0": [0, 1]}},
        {"points": [[0, 0, 0], [1, 0, 0]], "at": {"0": {"union": []}}},
    ):
        with pytest.raises((TypeError, ValueError)):
            surface.curve_set({"bad": bad_spec})

    assert "Selector" in registered("curve_set").spec["schemas"]
