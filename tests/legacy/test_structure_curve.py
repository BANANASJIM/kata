from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_review_chain import PLAN
from tests.legacy.test_subd import grid
from tests.legacy.test_topology import tube

PATH = "head.face"
ROW = [2, 7, 12, 17, 22]
PLANE = {"normal": [1, 0, 0], "origin": [0.004, 0, 0]}


def test_material_and_distance_queries_preserve_corners_and_endpoint_tangents() -> None:
    points: list[list[float]] = [[0, 0, 0], [0.003, 0, 0], [0.003, 0.004, 0]]
    names = ["a", "corner", "b"]
    poly = {"order": names, "controls": dict(zip(names, points, strict=True)), "linear": True}
    sampled = kata.curve_sample(poly)
    assert sampled["length_m"] == pytest.approx(0.007)
    assert [p["point"] for p in sampled["samples"]] == points
    assert sampled["samples"][1]["tangent"] == pytest.approx([0, 1, 0])
    middle = kata.curve_sample(poly, s_m=[0.0035])["samples"][0]
    assert middle["point"] == pytest.approx([0.003, 0.0005, 0])
    assert middle["t"] == pytest.approx(0.5625)
    fit = kata.curve_fit(points, names)
    curve = fit["curve"]
    a, p, b = kata.curve_sample(curve, t=[0, 0.25, 1])["samples"]
    assert a["d1"] == pytest.approx([0.007, 0, 0])
    assert b["d1"] == pytest.approx([0, 0.007, 0])
    expected = np.array(p["offset"]) + sum(w * np.array(curve["controls"][k]) for k, w in p["weights"])
    np.testing.assert_allclose(p["point"], expected)
    assert p["curvature_per_m"] > 0
    assert len(kata.curve_sample(curve, tolerance_m=1e-7)["samples"]) > len(sampled["samples"])
    equal = kata.curve_sample(curve, count=9)
    np.testing.assert_allclose([v["s_m"] for v in equal["samples"]], np.linspace(0, equal["length_m"], 9))


def ridge() -> kata.Edit:
    part = grid()
    fit = kata.curve_fit(part.positions[ROW].tolist(), ["base", "tip", "root"])
    settings = {"plane": PLANE, "marks": {"apex": 2}, "divisions": 2}
    return kata.curve_bind(kata.Character().with_part(PATH, part), PATH, "ridge", ROW, fit["curve"], settings=settings)


def move(ch: kata.Character, vertex: int, axis: int) -> kata.Character:
    part = ch.part(PATH)
    xyz = part.positions.copy()
    xyz[vertex, axis] += 0.00015
    return ch.with_part(PATH, part.replace(positions=xyz))


def notes(edit: kata.Edit, name: str) -> dict[str, Any]:
    return dict(edit.receipt["replay"]["notes"][f"{PATH}:{name}"])


def test_refit_keeps_an_edited_half_edge_across_thirds_and_reload(tmp_path: Path) -> None:
    original = ridge()
    station = notes(original, "ridge")["stations"][3]
    hand = move(original, station["vertex"], 2)
    file = tmp_path / "hand.glb"
    hand.save(file)
    loaded = kata.load(file)[0]
    pts = grid().positions[ROW].copy()
    pts[2, 2] += 0.0001
    fit = kata.curve_fit(pts.tolist(), ["base", "tip", "root"])
    patch = {"divisions": 3, "curve": fit["curve"]}
    trial = kata.revise(loaded, PATH, "ridge", patch, dry_run="exact")
    assert len(trial.part(PATH).positions) == len(hand.part(PATH).positions)
    result = kata.revise(loaded, PATH, "ridge", patch)
    assert trial.receipt["constraints"] == result.receipt["constraints"]
    assert result.receipt["orphans"] == 0
    note = notes(result, "ridge")
    assert note["retained"] == [{"edge": 1, "fraction": [1, 2]}]
    kept = next(s for s in note["stations"] if s["point_id"] == station["point_id"])
    assert kept["vertex"] != station["vertex"]
    assert kept["t"] == station["t"]
    edit = result.receipt["replay"]["rebuilt"][-1]
    layer = result.receipt["replay"]["notes"][edit]
    assert layer["applied"] == 1
    assert layer["transported"] == []
    assert layer["largest_move"]["length_mm"] == pytest.approx(0.15, abs=1e-6)
    check = result.receipt["constraints"][PATH + ":ridge"]["groups"]
    assert check["plane"]["points"] == 14
    assert check["plane"]["violated"] == 0
    assert check["limit"]["points"] == 27
    assert note["fit"]["after"]["p95_mm"] < note["fit"]["before"]["p95_mm"]
    result.save(file)
    sparse = kata.revise(kata.load(file)[0], PATH, "ridge", {"divisions": 1})
    assert len(notes(sparse, "ridge")["stations"]) == 6
    assert sparse.receipt["orphans"] == 0
    conflict = kata.revise(move(original, station["vertex"], 0), PATH, "ridge", patch)
    assert conflict.receipt["constraints"][PATH + ":ridge"]["groups"]["plane"]["violated"] == 1
    assert any("plane" in w for w in conflict.receipt["warnings"])


@pytest.mark.gpu
def test_material_address_and_control_probe_across_levels() -> None:
    bound = ridge()
    hit = kata.address(bound, PATH, {"curve": "ridge", "mark": "apex"}, level=1)
    dense = kata.revise(bound, PATH, "ridge", {"divisions": 3})
    addr = kata.address(dense, PATH, hit["station"], level=2)
    assert addr["level"] == 2
    plan = PLAN | {"subdivision": {"candidate": {PATH: 2}}}
    frame = kata.review_frame(dense, 0, plan=kata.compare(dense, dense, plan=plan)["plan"])
    sample = kata.explain(frame, sample=addr)["sample"]
    probe = next(p for p in sample["parameters"] if p["pointer"] == "/curve/controls/tip/2")
    assert probe["step"] == "ridge"
    assert probe["d_bind_m"][2] > 0
    point = dense.receipt["now"]["curve"]["controls"]["tip"].copy()
    point[2] = probe["probes"][1]["value"]
    changed = kata.revise(dense, PATH, "ridge", {"curve": {"controls": {"tip": point}}})
    new = kata.explain(kata.preview(frame, changed)[0], sample=addr)["sample"]
    delta = np.subtract(new["bind_point"], sample["bind_point"])
    np.testing.assert_allclose(delta, probe["probes"][1]["bind_delta_m"], atol=1e-8)
    between = kata.address(dense, PATH, {"curve": "ridge", "t": 0.215}, level=1)
    assert sum(w > 0 for w in between["anchor"]["barycentric"]) == 2


def test_periodic_seam_and_named_pins_survive_density_changes() -> None:
    mesh = tube()
    rim = list(range(8))
    points = kata.subd_evaluate(mesh, 1)[0].positions[rim].tolist()
    fit = kata.curve_fit(points, [str(i) for i in rim], closed=True)
    curve = fit["curve"]
    a, b = kata.curve_sample(curve, t=[0, 1])["samples"]
    for field in ("point", "d1", "d2"):
        assert a[field] == pytest.approx(b[field])
    loop = kata.curve_sample(curve, count=12)["samples"]
    assert len(loop) == 12
    assert loop[-1]["t"] < 1
    settings = {"marks": {"inner": 0, "outer": 4}, "pins": ["inner", "outer"], "t": fit["t"], "divisions": 2}
    bound = kata.curve_bind(kata.Character().with_part(PATH, mesh), PATH, "rim", rim, curve, settings=settings)
    closing = notes(bound, "rim")["stations"][-1]
    assert closing["edge"] == 7
    result = kata.revise(move(bound, closing["vertex"], 2), PATH, "rim", {"divisions": 3})
    assert result.receipt["orphans"] == 0
    stations = notes(result, "rim")["stations"]
    assert len(stations) == len({s["point_id"] for s in stations}) == 25
    check = result.receipt["constraints"][PATH + ":rim"]["groups"]
    assert check["limit"]["points"] == 50
    assert check["pins"]["points"] == 2
    assert check["pins"]["violated"] == 0
    np.testing.assert_array_equal(result.part(PATH).positions[[0, 4]], mesh.positions[[0, 4]])
    seam = kata.address(result, PATH, {"curve": "rim", "t": 1}, level=2)
    assert stations[0]["point_id"] in seam["point_ids"]


def test_invalid_curves_reject_ambiguous_bindings() -> None:
    points = grid().positions[ROW].tolist()
    with pytest.raises(ValueError, match="closing duplicate"):
        kata.curve_fit([*points, points[0]], ["a", "b", "c"], closed=True)
    with pytest.raises(ValueError, match="distinct"):
        kata.curve_fit(points, ["a", "a"])
    bound = ridge()
    curve = kata.recipe(bound, PATH)["steps"][-1]["params"]["curve"]
    with pytest.raises(ValueError, match="unique"):
        kata.curve_bind(bound, PATH, "ridge", ROW, curve)
    with pytest.raises(ValueError, match="increasing"):
        kata.curve_bind(kata.Character().with_part(PATH, grid()), PATH, "line", ROW, curve, settings={"t": [0, 1]})
    with pytest.raises(ValueError, match="positive"):
        kata.revise(bound, PATH, "ridge", {"divisions": 0})
    with pytest.raises(ValueError, match="no mark"):
        kata.revise(bound, PATH, "ridge", {"pins": ["bad"]})
    with pytest.raises(ValueError, match="subdivision level"):
        kata.address(bound, PATH, {"curve": "ridge", "t": 0.3})


def test_loft_replay_rebinds_by_id_and_keeps_frozen_insertions() -> None:
    axis = list(range(5))
    patch = {"u": axis, "v": axis, "columns": axis, "rows": axis, "poles": grid().positions.reshape(5, 5, 3).tolist()}
    base = kata.surface_loft(kata.Character(), PATH, patch)
    fit = kata.curve_fit(base.part(PATH).positions[ROW].tolist(), ["a", "b", "c"])
    bound = kata.curve_bind(base, PATH, "guide", ROW, fit["curve"], settings={"divisions": 2})
    station = notes(bound, "guide")["stations"][1]
    pid = station["point_id"]
    frozen = kata.revise(bound, PATH, "guide", {"divisions": 3}, freeze={"ids": [pid]})
    result = kata.revise(frozen, PATH, "surface_loft#0", {"patch": {"columns": [0, 0.5, 1, 2, 3, 4]}})
    kept = next(s for s in notes(result, "guide")["stations"] if s["point_id"] == pid)
    assert kept["vertex"] != station["vertex"]
    np.testing.assert_array_equal(
        result.part(PATH).positions[kept["vertex"]], bound.part(PATH).positions[station["vertex"]]
    )
    with pytest.raises(ValueError, match="missing curve point"):
        kata.revise(bound, PATH, "surface_loft#0", {"patch": {"columns": [0, 1, 3, 4]}})
