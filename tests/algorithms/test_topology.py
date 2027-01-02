from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, shading, source, surface
from kata.algorithms import topology as topo


def _grid(n: int = 7) -> kata.Geometry:
    points = [[i % n, i // n, 0] for i in range(n * n)]
    faces = [[i, i + 1, i + n + 1, i + n] for i in range(n * (n - 1)) if i % n != n - 1]
    return kata.Geometry.polygons(
        points, faces, 4, point_ids=np.arange(len(points)) + 100, face_ids=np.arange(len(faces)) + 700
    )


def _tube(n: int = 8) -> kata.Geometry:
    angles = np.arange(n) * (2 * np.pi / n)
    points = [[np.cos(a), np.sin(a), z] for z in range(5) for a in angles]
    faces = [[i, j, j + n, i + n] for i in range(4 * n) for j in [i + 1 if i % n < n - 1 else i - (n - 1)]]
    return kata.Geometry.polygons(points, faces, 4, point_ids=np.arange(5 * n) + 100, face_ids=np.arange(4 * n) + 700)


def test_query_reports_stable_ids_and_kernel_rejects_repeated_points() -> None:
    g = _tube()
    assert kata.spec("cage_topology")["kind"] == "query"
    report = topo.cage_topology(g)
    assert set(report["loops"][0]["point_ids"]) == set(range(100, 108))
    assert report["quad_ratio"] == 1
    with pytest.raises(ValueError, match="unknown point ID"):
        topo.ring_insert(g, edge=(0, 1))
    with pytest.raises(ValueError, match="unknown face ID"):
        topo.surface_layer(g, faces=[0], region="coat", offset=[0, 0, 1])
    bad = _grid(2).replace(corner={"point": [0, 1, 1, 2]})
    with pytest.raises(ValueError, match="repeats a control point"):
        topo.cage_topology(bad)


def test_insert_then_dissolve_using_returned_ids() -> None:
    g = _tube()
    q, r = topo.ring_insert(g, edge=(108, 116), fraction=0.4)
    varied, _ = topo.ring_insert(g, edge=(108, 116), fraction=0.7)
    np.testing.assert_array_equal(q.point["id"], varied.point["id"])
    np.testing.assert_array_equal(q.face["id"], varied.face["id"])
    row = [chain[1] for chain in r["splits"]]
    assert len(row) == 8
    assert set(row) == set(r["new_vertices"])
    assert r["before"] == topo.cage_topology(g)
    assert r["after"] == topo.cage_topology(q)
    removed, d = topo.ring_remove(q, vertices=row, closed=True)
    assert set(d["removed_vertices"]) == set(row)
    np.testing.assert_array_equal(removed.point["position"], g.point["position"])
    np.testing.assert_array_equal(removed.point["id"], g.point["id"])


def test_resample_open_row_and_closed_transitions() -> None:
    q, r = topo.resample(_grid(5), vertices=range(105, 110), count=7)
    assert len(q.point["id"]) == 27
    assert r["row"][::6] == [105, 109]
    for count in (6, 10):
        dense, d = topo.resample(_tube(), vertices=range(108, 116), count=count, closed=True, transition=1)
        assert len(d["row"]) == count
        assert set(d["row"]) <= set(dense.point["id"])
        assert np.all(dense.face["size"] == 4)
        assert d["after"]["valence_set"] == [3, 4, 5]


def test_strip_stops_and_pole_transport() -> None:
    g = _grid()
    dense, d = topo.densify(g, edges=[(102, 103)], stops=[726])
    assert d["after"]["valence_set"] == [3, 4, 5]
    assert np.all(dense.face["size"] == 4)
    rotated, r = topo.reroute(g, edge=(123, 124), to=116)
    assert 116 in r["new_edge"]
    moved, m = topo.pole_move(rotated, pole=116, toward=109)
    poles = {p["point_id"]: p["valence"] for p in m["after"]["pole_sites"]}
    assert 116 not in poles
    assert poles[109] == 5
    np.testing.assert_array_equal(moved.point["id"], g.point["id"])


def test_patch_bridges_selected_faces_and_carries_morph() -> None:
    g = _grid()
    patch = kata.Geometry.polygons([[2.4, 2.4, 0], [3.6, 2.4, 0], [3.6, 3.6, 0], [2.4, 3.6, 0]], range(4), 4)
    q, r = topo.patch_replace(
        g.replace(point={"morph/test": g.point["position"]}), faces=[714, 715, 720, 721], patch=patch
    )
    assert r["removed_vertices"] == [124]
    assert r["after"]["loops"][0]["point_ids"] == r["before"]["loops"][0]["point_ids"]
    np.testing.assert_allclose(q.point["morph/test"], q.point["position"], rtol=1e-6)


def test_roll_and_layer_assign_only_new_faces() -> None:
    g = _tube().replace(face={"region/body": np.ones(32)})
    wall, r = topo.roll_in(g, vertices=range(100, 108), offsets=[[[0, 0, -1]], [[0, 0, -2]]], region="wall")
    assert wall.face["region/wall"].sum() == 16
    assert wall.face["region/body"].sum() == 32
    assert r["rows"][0] == list(range(100, 108))
    layer, d = topo.surface_layer(g, faces=[700, 701], region="coat", offset=[0, 0, 1])
    assert layer.face["region/coat"].sum() == 2
    assert layer.face["region/body"].sum() == 32
    assert len(d["copies"]) == 6
    assert {b for _, b in d["copies"]} == set(d["new_vertices"])
    with pytest.raises(ValueError, match="new region"):
        topo.surface_layer(g, faces=[700], region="body", offset=[0, 0, 1])


def test_uv_seam_is_split_and_preserved_across_cage_edits() -> None:
    # Two UV islands separated by a wide (0.2, 0.8) gutter along the middle column [101, 104, 107].
    left_uv = np.array([[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]], dtype=np.float32)
    right_uv = np.array([[0.8, 0.8], [1.0, 0.8], [1.0, 1.0], [0.8, 1.0]], dtype=np.float32)
    g = _grid(3).replace(corner={"uv": np.vstack([left_uv, right_uv, left_uv, right_uv])})

    q, _ = topo.ring_insert(g, edge=(101, 104), fraction=0.25)
    mid = np.flatnonzero(np.all(q.point["position"] == [1, 0.25, 0], axis=1))
    assert len(mid) == 1
    uv = q.corner["uv"][q.corner["point"] == mid[0]]
    np.testing.assert_allclose(np.unique(uv, axis=0), [[0.2, 0.05], [0.8, 0.85]], atol=1e-5)

    for edited, rep in (
        topo.resample(g, vertices=[101, 104], count=3),
        topo.ring_remove(g, vertices=[101, 104, 107]),
        topo.reroute(g, edge=(101, 104), to=100),
    ):
        assert rep["after"]["valid"]
        u = edited.corner["uv"][:, 0]
        assert not np.any((u > 0.2 + 1e-5) & (u < 0.8 - 1e-5))
        assert any("UV seam" in w for w in rep.get("warnings", ()))


def test_patch_bridge_preserves_uv_islands_across_internal_seam() -> None:
    left_uv = np.array([[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]], dtype=np.float32)
    right_uv = np.array([[0.8, 0.8], [1.0, 0.8], [1.0, 1.0], [0.8, 1.0]], dtype=np.float32)
    g = _grid(3).replace(corner={"uv": np.vstack([left_uv, right_uv, left_uv, right_uv])})
    patch = kata.Geometry.polygons([[0.5, 0.25, 0], [1.5, 0.25, 0], [1.5, 0.75, 0], [0.5, 0.75, 0]], range(4), 4)
    out, rep = topo.patch_replace(g, faces=[700, 701], patch=patch, mode="bridge")
    assert rep["after"]["valid"]
    u = out.corner["uv"][:, 0]
    assert not np.any((u > 0.2 + 1e-5) & (u < 0.8 - 1e-5))
    assert any("UV seam" in w for w in rep.get("warnings", ()))


def test_resample_across_vertical_uv_seam_avoids_gutter_bleed() -> None:
    left_uv = np.array([[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]], dtype=np.float32)
    right_uv = np.array([[0.8, 0.8], [1.0, 0.8], [1.0, 1.0], [0.8, 1.0]], dtype=np.float32)
    g = _grid(3).replace(corner={"uv": np.vstack([left_uv, right_uv, left_uv, right_uv])})
    out, rep = topo.resample(g, vertices=[103, 104, 105], count=5)
    assert rep["after"]["valid"]
    u = out.corner["uv"][:, 0]
    assert not np.any((u > 0.2 + 1e-5) & (u < 0.8 - 1e-5))


def test_resample_on_fan_spoke_seam_avoids_gutter_bleed() -> None:
    g = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 0]], [[0, 1, 3], [1, 4, 3], [1, 2, 4]]
    )
    uv = np.array(
        [[0.0, 0.0], [0.2, 0.0], [0.0, 0.2], [0.8, 0.8], [1.0, 1.0], [0.8, 1.0], [0.8, 0.8], [1.0, 0.8], [1.0, 1.0]],
        dtype=np.float32,
    )
    out, rep = topo.resample(g.replace(corner={"uv": uv}), vertices=[0, 1, 2], count=4)
    assert rep["after"]["valid"]
    u = out.corner["uv"][:, 0]
    assert not np.any((u > 0.2 + 1e-5) & (u < 0.8 - 1e-5))


def test_resample_on_tube_loop_closure_seam_preserves_islands() -> None:
    g = _tube()
    uv = np.array([[[i * 0.1, 0.0], [(i + 1) * 0.1, 0.0], [(i + 1) * 0.1, 0.2], [i * 0.1, 0.2]] for i in range(8)])
    _out, rep = topo.resample(
        g.replace(corner={"uv": np.tile(uv.reshape(-1, 2), (4, 1)).astype(np.float32)}),
        vertices=range(100, 108),
        count=10,
        closed=True,
    )
    assert rep["after"]["valid"]
    assert len(rep["row"]) == 10


def test_errors_identify_stable_points_and_faces() -> None:
    g = _grid(3)
    with pytest.raises(ValueError, match=r"missing cage edge \[100, 104\]"):
        topo.ring_insert(g, edge=(100, 104))
    with pytest.raises(ValueError, match="polygon 700"):
        topo.densify(g, edges=[(100, 101), (100, 103)])
    with pytest.raises(ValueError, match="701"):
        topo.densify(g, edges=[(100, 101)], stops=[701])


def test_crease_carries_splits_and_only_original_sharp_corners() -> None:
    g = _grid(2)
    marked, _ = topo.crease(g, edges=[(101, 100)], vertices=[100], sharpness=1.5)
    cleared, _ = topo.crease(marked, edges=[(100, 101)], vertices=[100], sharpness=0.0)
    assert not cleared.edge["crease"].any()
    assert not cleared.point["corner_sharpness"].any()
    with pytest.raises(ValueError, match="sharpness"):
        topo.crease(g, vertices=[100], sharpness=4.0)
    q, _ = topo.ring_insert(marked, edge=(100, 101))
    assert sorted(q.edge["crease"]) == [0] * 5 + [1.5, 1.5]
    assert q.point["corner_sharpness"].tolist() == [1.5, 0, 0, 0, 0, 0]
    assert "corner_sharpness" not in g.point
    with pytest.raises(ValueError, match="sharpness"):
        topo.crease(g, vertices=[101], sharpness=-1)
    with pytest.raises(ValueError, match="missing cage edge"):
        topo.crease(g, edges=[(100, 103)], sharpness=1)


def test_recipe_revision_preserves_downstream_point_selection(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path)
    g = _grid(2).replace(point={"custom": [1] * 4})
    asset = lib.add("patch", g, kind="geometry", source="test", author="test", license="MIT")
    original = kata.Character(lib).apply(source.load, "panel", value=asset)
    divided = original.apply(topo.ring_insert, "panel", id="cut", edge=(100, 101), fraction=0.25)
    report = divided.receipt.reports["cut"]
    assert report["dropped_attributes"] == ["point.custom"]
    selected = report["new_vertices"][0]
    sharp = divided.apply(topo.crease, "panel", id="sharp", vertices=[selected], sharpness=2)
    revised = sharp.revise("cut", fraction=0.75)
    assert revised.receipt.recomputed == ("cut", "sharp")
    panel = revised["panel"]
    assert isinstance(panel, kata.Geometry)
    assert panel.point["id"][np.argmax(panel.point["corner_sharpness"])] == selected


def test_coarsening_preserves_landmarks_of_all_replaced_faces() -> None:
    marks = {str(i): {"face": i, "triangle": 0, "barycentric": [0.2, 0.3, 0.5]} for i in range(700, 732)}
    cage = _tube().replace(whole={"landmarks": marks})
    reduced, _ = topo.resample(cage, vertices=range(108, 116), count=6, closed=True)
    anchors = reduced.whole["landmarks"]
    assert anchors.keys() == marks.keys()
    for key, anchor in anchors.items():
        assert anchor["face"] in reduced.face["id"]
        assert sum(anchor["barycentric"]) == pytest.approx(1)
        if int(key) >= 716:
            assert anchor == cage.whole["landmarks"][key]


def test_curve_bind_open_chain_from_curve_fit_and_frozen_inputs() -> None:
    g = _grid(5)
    row = tuple(range(110, 115))
    samples = [[float(x), 2.0, 0.1 * float(np.sin(np.pi * x / 4.0))] for x in np.linspace(0.0, 4.0, 9)]
    fit = surface.curve_fit(samples, ["p0", "p1", "p2", "p3", "p4"])
    assert kata.spec("curve_bind")["kind"] == "step"
    bound, report = topo.curve_bind(
        g,
        vertices=row,
        curve=MappingProxyType(fit["curve"]),
        marks=MappingProxyType({"start": 110, "mid": 112, "end": 114}),
        pins=(110, 114),
        plane=MappingProxyType({"origin": (0.0, 2.0, 0.0), "normal": (0.0, 1.0, 0.0)}),
        level=1,
    )
    assert report["dropped_attributes"] == []
    assert report["marks"] == {"start": 0.0, "mid": 0.5, "end": 1.0}
    assert [s["point_id"] for s in report["stations"]] == list(row)
    assert [s["fraction"] for s in report["stations"]] == [[0, 1]] * 5
    assert report["fit"]["after"]["max_mm"] < report["fit"]["before"]["max_mm"]
    assert report["constraints"]["groups"]["pins"]["violated"] == 0
    assert report["constraints"]["groups"]["plane"]["violated"] == 0
    assert report["before"] == topo.cage_topology(g)
    assert report["after"] == topo.cage_topology(bound)
    np.testing.assert_array_equal(bound.point["position"][[10, 14]], g.point["position"][[10, 14]])
    assert bound.point["position"][12, 2] > 0.05
    np.testing.assert_allclose(bound.point["position"][10:15, 1], 2.0, atol=1e-6)
    other = [i for i in range(25) if i not in range(10, 15)]
    np.testing.assert_array_equal(bound.point["position"][other], g.point["position"][other])
    assert bound.corner["normal"].shape == (len(bound.corner["point"]), 3)


def test_curve_bind_closed_chain_divisions_and_attribute_transfer() -> None:
    base = _tube().replace(
        face={"region/body": np.ones(32, dtype=bool)},
        whole={"landmarks": {"mid": {"face": 716, "triangle": 0, "barycentric": [0.2, 0.3, 0.5]}}},
    )
    cage, _ = topo.crease(base, edges=[(116, 117)], vertices=[116], sharpness=2.0)
    cage = cage.replace(point={"custom": np.arange(40)})
    angles = np.arange(8) * np.pi / 4.0
    fit = surface.curve_fit(
        [[1.2 * float(np.cos(a)), 1.2 * float(np.sin(a)), 2.0] for a in angles],
        [f"c{i}" for i in range(8)],
        closed=True,
    )
    ring = list(range(116, 124))
    b1, r1 = topo.curve_bind(cage, vertices=ring, curve=fit["curve"], divisions=1)
    assert len(r1["stations"]) == 8
    assert r1["dropped_attributes"] == []
    assert "custom" in b1.point
    assert r1["fit"]["after"]["max_mm"] < r1["fit"]["before"]["max_mm"]
    assert r1["before"] == topo.cage_topology(cage)
    assert r1["after"] == topo.cage_topology(b1)
    np.testing.assert_array_equal(b1.edge["crease"], cage.edge["crease"])
    np.testing.assert_array_equal(b1.point["corner_sharpness"], cage.point["corner_sharpness"])

    b2, r2 = topo.curve_bind(cage, vertices=ring, curve=fit["curve"], divisions=2)
    b4, r4 = topo.curve_bind(cage, vertices=ring, curve=fit["curve"], divisions=4)
    assert len(r2["stations"]) == 16
    assert r2["dropped_attributes"] == ["point.custom"]
    assert "custom" not in b2.point
    assert r2["fit"]["after"]["max_mm"] < r2["fit"]["before"]["max_mm"]
    assert [s["point_id"] for s in r2["stations"]] == [s["point_id"] for s in r4["stations"][::2]]
    assert b2.face["region/body"].all()
    assert b2.whole["landmarks"]["mid"]["face"] in b2.face["id"]
    sharp_edges = b2.point["id"][b2.edge["point"][b2.edge["crease"] == 2.0]]
    split_id = r2["stations"][1]["point_id"]
    expected_edges = {frozenset({116, split_id}), frozenset({split_id, 117})}
    assert {frozenset(map(int, pair)) for pair in sharp_edges} == expected_edges
    sharp_points = b2.point["id"][b2.point["corner_sharpness"] == 2.0].tolist()
    assert sharp_points == [116]
    smooth_b2, _ = topo.curve_bind(base, vertices=ring, curve=fit["curve"], divisions=2)
    assert not np.allclose(b2.point["position"], smooth_b2.point["position"])
    assert len(b4.point["id"]) == len(cage.point["id"]) + 24


def test_curve_bind_pin_precedence_over_plane_and_custom_t() -> None:
    g = _grid(5)
    row = list(range(110, 115))
    line = {"order": ["a", "b"], "controls": {"a": [0.0, 2.0, 0.2], "b": [4.0, 2.0, 0.2]}, "linear": True}
    bound, report = topo.curve_bind(
        g,
        vertices=row,
        curve=line,
        t=[0.0, 0.1, 0.5, 0.9, 1.0],
        marks={"quarter": 111},
        pins=[110],
        plane={"origin": [0.0, 2.0, 0.2], "normal": [0.0, 0.0, 1.0]},
    )
    assert report["marks"] == {"quarter": 0.1}
    np.testing.assert_array_equal(bound.point["position"][10], g.point["position"][10])
    assert bound.point["position"][12, 2] == pytest.approx(0.2, abs=1e-5)
    assert report["constraints"]["groups"]["pins"]["violated"] == 0
    assert report["constraints"]["groups"]["plane"]["violated"] == 1
    assert report["constraints"]["satisfied"] is False


def test_curve_bind_validation_and_uv_seam_preservation() -> None:
    g = _grid(3)
    line = {"order": ["a", "b"], "controls": {"a": [1.0, 0.0, 0.0], "b": [1.0, 1.0, 0.0]}, "linear": True}
    left_uv = np.array([[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]], dtype=np.float32)
    right_uv = np.array([[0.8, 0.8], [1.0, 0.8], [1.0, 1.0], [0.8, 1.0]], dtype=np.float32)
    seamed = g.replace(corner={"uv": np.vstack([left_uv, right_uv, left_uv, right_uv])})
    for divisions in (1, 2):
        bound, rep = topo.curve_bind(seamed, vertices=[101, 104], curve=line, divisions=divisions)
        assert rep["after"]["valid"]
        u = bound.corner["uv"][:, 0]
        assert not np.any((u > 0.2 + 1e-5) & (u < 0.8 - 1e-5))
    horizontal = {"order": ["a", "b"], "controls": {"a": [0.0, 1.0, 0.0], "b": [2.0, 1.0, 0.0]}, "linear": True}
    bound_h, rep_h = topo.curve_bind(seamed, vertices=[103, 104, 105], curve=horizontal, divisions=2)
    assert rep_h["after"]["valid"]
    u_h = bound_h.corner["uv"][:, 0]
    assert not np.any((u_h > 0.2 + 1e-5) & (u_h < 0.8 - 1e-5))
    with pytest.raises(ValueError, match="unknown point ID"):
        topo.curve_bind(g, vertices=[999, 104], curve=line)
    with pytest.raises(ValueError, match="not in vertices"):
        topo.curve_bind(g, vertices=[101, 104], curve=line, marks={"bad": 100})
    with pytest.raises(ValueError, match="not in vertices"):
        topo.curve_bind(g, vertices=[101, 104], curve=line, pins=[100])
    with pytest.raises(ValueError, match="divisions"):
        topo.curve_bind(g, vertices=[101, 104], curve=line, divisions=0)
    with pytest.raises(ValueError, match="tolerance_m"):
        topo.curve_bind(g, vertices=[101, 104], curve=line, tolerance_m=0.0)
    with pytest.raises(ValueError, match="increasing t"):
        topo.curve_bind(g, vertices=[103, 104, 105], curve=horizontal, t=[0.0, 0.8, 0.5])


def test_curve_bind_recipe_revision(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path)
    asset = lib.add("grid", _grid(3), kind="geometry", source="test", author="test", license="MIT")
    line = {"order": ["a", "b"], "controls": {"a": [0.0, 1.0, 0.1], "b": [2.0, 1.0, 0.1]}, "linear": True}
    c = kata.Character(lib).apply(source.load, "panel", value=asset)
    bound = c.apply(topo.curve_bind, "panel", id="bind", vertices=[103, 104, 105], curve=line, divisions=1)
    revised = bound.revise("bind", divisions=2)
    assert revised.receipt.recomputed == ("bind",)
    assert len(revised.receipt.reports["bind"]["stations"]) == 5
    panel = revised["panel"]
    assert isinstance(panel, kata.Geometry)
    assert len(panel.point["id"]) == 11


def test_crease_preserves_uv1_color_and_4d_tangent_handedness() -> None:
    g = _grid(3)
    n_pts = len(g.point["id"])
    n_corners = len(g.corner["point"])
    uv0 = g.point["position"][g.corner["point"], :2].astype(np.float32) * 0.5
    uv1 = uv0 + np.array([0.25, 0.5], dtype=np.float32)
    c_color = np.tile([[0.8, 0.4, 0.2, 1.0]], (n_corners, 1)).astype(np.float32)
    p_color = np.tile([[0.1, 0.2, 0.3, 1.0]], (n_pts, 1)).astype(np.float32)
    tangent = np.tile([[1.0, 0.0, 0.0, -1.0]], (n_corners, 1)).astype(np.float32)
    rich = g.replace(
        point={"color": p_color},
        corner={"uv": uv0, "uv1": uv1, "color": c_color, "tangent": tangent},
    )
    out, report = topo.crease(rich, sharpness=2.0, edges=[(101, 104), (104, 107)], vertices=[104])
    assert report["dropped_attributes"] == []
    assert {"uv", "uv1", "color", "tangent"} <= set(out.corner)
    assert "color" in out.point
    np.testing.assert_allclose(
        out.corner["color"], np.tile([[0.8, 0.4, 0.2, 1.0]], (len(out.corner["point"]), 1)), atol=1e-5
    )
    np.testing.assert_allclose(
        out.point["color"], np.tile([[0.1, 0.2, 0.3, 1.0]], (len(out.point["id"]), 1)), atol=1e-5
    )
    t_out = out.corner["tangent"]
    assert t_out.shape == (len(out.corner["point"]), 4)
    np.testing.assert_allclose(np.linalg.norm(t_out[:, :3], axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(t_out[:, 3], -1.0, atol=1e-6)
    assert np.all(out.corner["uv1"][:, 0] >= 0.24)
    assert np.all(out.corner["uv1"][:, 1] >= 0.49)


def _polygon_sides(lengths: Sequence[int], z_bump: float = 0.0) -> list[list[list[float]]]:
    n = len(lengths)
    corners = [[float(np.cos(2 * np.pi * i / n)), float(np.sin(2 * np.pi * i / n)), 0.0] for i in range(n)]
    sides: list[list[list[float]]] = []
    for i, count in enumerate(lengths):
        a = corners[i]
        b = corners[(i + 1) % n]
        chain = []
        for k in range(count + 1):
            t = k / count
            if n == 2:
                arc = np.pi * (i + t)
                x, y = float(np.cos(arc)), float(np.sin(arc))
            else:
                x = a[0] + (b[0] - a[0]) * t
                y = a[1] + (b[1] - a[1]) * t
            z = z_bump * float(np.sin(np.pi * t)) if z_bump else 0.0
            chain.append([x, y, z])
        sides.append(chain)
    return sides


def _rect_patch(bounds: tuple[float, float, float, float], nx: int, ny: int) -> kata.Geometry:
    x0, y0, x1, y1 = bounds
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    points = [[float(x), float(y), 0.0] for y in ys for x in xs]
    stride = nx + 1
    faces = [
        [j * stride + i, j * stride + i + 1, (j + 1) * stride + i + 1, (j + 1) * stride + i]
        for j in range(ny)
        for i in range(nx)
    ]
    return kata.Geometry.polygons(points, faces, 4)


def _assert_positive_quad_areas_xy(mesh: kata.Geometry) -> None:
    assert np.all(mesh.face["size"] == 4)
    quads = mesh.point["position"][mesh.corner["point"].reshape(-1, 4)]
    a, b, c, d = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
    cross1 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    cross2 = (c[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (c[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
    areas = 0.5 * (cross1 + cross2)
    assert np.all(areas > 1e-6), f"collapsed or inverted quad (min signed area {float(areas.min()):.3e})"


@pytest.mark.parametrize(
    "lengths",
    [
        (2, 2),
        (3, 1),
        (4, 2),
        (5, 3),
        (6, 4),
        (2, 2, 2),
        (3, 3, 2),
        (2, 1, 1),
        (3, 2, 1),
        (4, 1, 1),
        (6, 2, 2),
        (3, 3, 3, 3),
        (5, 2, 3, 2),
        (4, 3, 3, 2),
        (6, 3, 2, 1),
        (5, 4, 2, 1),
        (2, 2, 2, 2, 2),
        (3, 3, 3, 3, 2),
        (3, 3, 2, 2, 2),
        (2, 1, 1, 1, 1),
        (5, 2, 2, 2, 1),
        (1, 1, 1, 1, 1, 1),
        (2, 2, 2, 2, 2, 2),
        (3, 3, 3, 3, 3, 3),
        (4, 2, 2, 2, 2, 2),
        (5, 3, 2, 2, 2, 2),
        (2, 2, 1, 2, 1, 2),
    ],
)
def test_quad_patch_2_to_6_sides_all_quad_and_low_valence(lengths: tuple[int, ...]) -> None:
    sides = _polygon_sides(lengths)
    mesh, report = topo.quad_patch(sides)
    assert kata.spec("quad_patch")["kind"] == "step"
    assert report["quad_ratio"] == 1.0
    assert report["sides"] == list(lengths)
    assert report["perimeter"] == sum(lengths)
    _assert_positive_quad_areas_xy(mesh)

    metrics = topo.cage_topology(mesh)
    assert metrics["quad_ratio"] == pytest.approx(1.0)
    assert len(metrics["loops"]) == 1
    assert metrics["loops"][0]["open_loop_verts"] == sum(lengths)
    assert all(3 <= v <= 5 for v in metrics["valence_set"])

    again, _ = topo.quad_patch(sides)
    np.testing.assert_array_equal(mesh.point["id"], again.point["id"])
    np.testing.assert_array_equal(mesh.face["id"], again.face["id"])
    np.testing.assert_array_equal(mesh.point["position"], again.point["position"])


def test_quad_patch_harmonic_3d_interior_and_validation() -> None:
    curved = _polygon_sides((3, 3, 3, 3, 2), z_bump=0.25)
    mesh, report = topo.quad_patch(curved)
    assert report["interior_points"] > 0
    interior_z = mesh.point["position"][report["perimeter"] :, 2]
    assert np.all(interior_z > 0.0)
    assert np.all(interior_z < 0.25)

    with pytest.raises(ValueError, match="between 2 and 6"):
        topo.quad_patch([])
    with pytest.raises(ValueError, match="between 2 and 6"):
        topo.quad_patch(_polygon_sides((2, 2, 2, 2, 2, 2, 2)))
    with pytest.raises(ValueError, match="even perimeter"):
        topo.quad_patch(_polygon_sides((3, 2, 2)))
    with pytest.raises(ValueError, match="even perimeter"):
        topo.quad_patch(_polygon_sides((3, 2, 2, 2)))
    with pytest.raises(ValueError, match="at least 4"):
        topo.quad_patch(_polygon_sides((1, 1)))
    bad = _polygon_sides((2, 2, 2, 2))
    bad[0] = bad[0][:1]
    with pytest.raises(ValueError, match="at least 2 points"):
        topo.quad_patch(bad)
    gap = _polygon_sides((2, 2, 2, 2))
    gap[1][0][0] += 0.2
    with pytest.raises(ValueError, match="does not meet"):
        topo.quad_patch(gap)


@pytest.mark.parametrize(
    ("grid_n", "hole_w", "hole_h", "patch_nx", "patch_ny"),
    [
        (7, 3, 3, 2, 2),  # 12 -> 8
        (7, 3, 3, 3, 2),  # 12 -> 10
        (8, 4, 3, 3, 2),  # 14 -> 10
        (7, 3, 3, 2, 1),  # 12 -> 6
        (7, 3, 3, 1, 1),  # 12 -> 4 (multi-layer step-down)
        (7, 2, 2, 3, 3),  # 8 -> 12 (denser patch)
        (7, 3, 3, 4, 4),  # 12 -> 16 (symmetric denser patch)
        (8, 3, 4, 1, 1),  # 14 -> 4 (asymmetric multi-layer step-down)
    ],
)
def test_patch_replace_unequal_even_counts_all_quad(
    grid_n: int, hole_w: int, hole_h: int, patch_nx: int, patch_ny: int
) -> None:
    g = _grid(grid_n)
    cols = grid_n - 1
    selected = [700 + j * cols + i for j in range(1, 1 + hole_h) for i in range(1, 1 + hole_w)]
    patch = _rect_patch((1.3, 1.3, 1.0 + hole_w - 0.3, 1.0 + hole_h - 0.3), patch_nx, patch_ny)
    out, report = topo.patch_replace(g, faces=selected, patch=patch)
    _assert_positive_quad_areas_xy(out)
    assert report["after"]["quad_ratio"] == pytest.approx(1.0)
    assert len(report["after"]["loops"]) == 1
    assert report["after"]["loops"][0]["point_ids"] == report["before"]["loops"][0]["point_ids"]
    assert all(3 <= v <= 5 for v in report["after"]["valence_set"])


def test_patch_replace_with_quad_patch_and_odd_parity_guard() -> None:
    g = _grid(7)
    # 3x3 hole = 12 edges; replace with a 5-sided quad_patch of perimeter 10 (12 -> 10).
    selected = [700 + j * 6 + i for j in range(1, 4) for i in range(1, 4)]
    sides = [[[2.5 + 0.8 * x, 2.5 + 0.8 * y, 0.0] for x, y, _ in side] for side in _polygon_sides((2, 2, 2, 2, 2))]
    patch, _ = topo.quad_patch(sides)
    out, report = topo.patch_replace(g, faces=selected, patch=patch)
    _assert_positive_quad_areas_xy(out)
    assert report["after"]["quad_ratio"] == pytest.approx(1.0)
    assert all(3 <= v <= 5 for v in report["after"]["valence_set"])

    # Odd parity (12-edge hole vs 3-edge triangle patch) fails when all_quad=True, succeeds when all_quad=False.
    tri_patch = kata.Geometry.polygons([[2.0, 2.0, 0.0], [3.0, 2.0, 0.0], [2.5, 3.0, 0.0]], [[0, 1, 2]])
    with pytest.raises(ValueError, match="parity"):
        topo.patch_replace(g, faces=selected, patch=tri_patch, all_quad=True)
    mixed, mixed_report = topo.patch_replace(g, faces=selected, patch=tri_patch, all_quad=False)
    assert len(mixed_report["after"]["loops"]) == 1
    assert np.any(mixed.face["size"] == 3)


@pytest.mark.parametrize(
    ("tube_n", "ring_start", "target", "transition"),
    [
        (12, 112, 10, None),  # 12 -> 10 interior
        (12, 112, 8, None),  # 12 -> 8 interior
        (12, 112, 6, None),  # 12 -> 6 interior
        (12, 112, 14, None),  # 12 -> 14 interior
        (12, 112, 16, None),  # 12 -> 16 interior
        (8, 108, 4, None),  # 8 -> 4 interior (uses buffer ring)
        (12, 100, 8, None),  # 12 -> 8 boundary
        (12, 100, 6, None),  # 12 -> 6 boundary
        (19, 119, 13, None),  # 19 -> 13 vertex-disjoint side-2 shift
        (25, 125, 17, None),  # 25 -> 17 vertex-disjoint side-2 shift
        (12, 112, 8, 0),  # 12 -> 8 with transition=0
        (14, 114, 10, 0),  # 14 -> 10 with transition=0
        (16, 116, 12, 0),  # 16 -> 12 with transition=0
    ],
)
def test_resample_all_quad_closed_loops(tube_n: int, ring_start: int, target: int, transition: int | None) -> None:
    g = _tube(tube_n)
    out, report = topo.resample(
        g,
        vertices=range(ring_start, ring_start + tube_n),
        count=target,
        closed=True,
        transition=transition,
        all_quad=True,
    )
    assert len(report["row"]) == target
    assert np.all(out.face["size"] == 4)
    assert report["after"]["quad_ratio"] == pytest.approx(1.0)
    assert len(report["after"]["loops"]) == 2
    assert all(3 <= v <= 5 for v in report["after"]["valence_set"])


@pytest.mark.parametrize(
    ("grid_n", "vertices", "target"),
    [
        (7, list(range(107, 114)), 9),  # full interior row: 6 -> 8 edges (+2)
        (7, list(range(107, 114)), 11),  # full interior row: 6 -> 10 edges (+4)
        (7, list(range(107, 114)), 5),  # full interior row: 6 -> 4 edges (-2)
        (7, list(range(107, 114)), 3),  # full interior row: 6 -> 2 edges (-4, arch)
        (7, list(range(100, 107)), 9),  # boundary row: 6 -> 8 edges (+2)
        (7, list(range(108, 113)), 7),  # partial interior chain: 4 -> 6 edges (+2, zero T-junctions)
        (7, list(range(108, 113)), 9),  # partial interior chain: 4 -> 8 edges (+4, zero T-junctions)
        (9, list(range(137, 144)), 3),  # 9x9 partial interior shrink: 7 -> 3 vertices (6 -> 2 edges)
        (9, list(range(137, 144)), 5),  # 9x9 partial interior shrink: 7 -> 5 vertices (6 -> 4 edges)
        (9, list(range(138, 143)), 3),  # 9x9 partial interior shrink: 5 -> 3 vertices (4 -> 2 edges)
    ],
)
def test_resample_all_quad_open_chains(grid_n: int, vertices: list[int], target: int) -> None:
    g = _grid(grid_n)
    out, report = topo.resample(g, vertices=vertices, count=target, closed=False, all_quad=True)
    assert len(report["row"]) == target
    _assert_positive_quad_areas_xy(out)
    assert report["after"]["quad_ratio"] == pytest.approx(1.0)
    assert len(report["after"]["loops"]) == 1
    assert all(3 <= v <= 5 for v in report["after"]["valence_set"])


def test_resample_all_quad_rejects_odd_parity() -> None:
    with pytest.raises(ValueError, match="parity"):
        topo.resample(_grid(5), vertices=range(105, 110), count=6, closed=False, all_quad=True)
    with pytest.raises(ValueError, match="parity"):
        topo.resample(_tube(12), vertices=range(112, 124), count=9, closed=True, all_quad=True)


def test_cage_topology_quality_and_counts() -> None:
    # Clean square grid.
    grid = _grid(5)
    report = topo.cage_topology(grid)
    assert report["valid"] is True
    assert report["non_manifold_edges"] == []
    assert report["flipped_faces"] == []
    assert (report["tri_count"], report["quad_count"], report["ngon_count"]) == (0, 16, 0)
    assert report["non_quad_face_ids"] == []
    assert report["nonconvex_face_ids"] == report["nonconvex_sites"] == []
    assert report["max_valence"] == 4
    assert report["quad_aspect_p95"] == pytest.approx(1.0)
    assert report["quad_aspect_max"] == pytest.approx(1.0)
    assert report["quad_skew_max_deg"] == pytest.approx(0.0, abs=1e-6)

    # Rectangular quad (aspect 2.0, skew 0.0) and 60-deg rhombus (aspect 1.0, skew 30.0).
    rect = kata.Geometry.polygons([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]], 4)
    rect_rep = topo.cage_topology(rect)
    assert rect_rep["quad_aspect_p95"] == pytest.approx(2.0)
    assert rect_rep["quad_aspect_max"] == pytest.approx(2.0)
    assert rect_rep["quad_skew_max_deg"] == pytest.approx(0.0, abs=1e-6)

    rhombus = kata.Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.5, float(np.sqrt(3.0) / 2.0), 0.0],
            [0.5, float(np.sqrt(3.0) / 2.0), 0.0],
        ],
        [[0, 1, 2, 3]],
        4,
    )
    rhombus_rep = topo.cage_topology(rhombus)
    assert rhombus_rep["quad_aspect_max"] == pytest.approx(1.0, abs=1e-5)
    assert rhombus_rep["quad_skew_max_deg"] == pytest.approx(30.0, abs=1e-4)

    # Pure triangle mesh reports null quad quality stats and explicit tri count.
    tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], face_ids=[42])
    tri_rep = topo.cage_topology(tri)
    assert tri_rep["valid"] is True
    assert (tri_rep["tri_count"], tri_rep["quad_count"], tri_rep["ngon_count"]) == (1, 0, 0)
    assert tri_rep["non_quad_face_ids"] == [42]
    assert tri_rep["quad_aspect_p95"] is None
    assert tri_rep["quad_aspect_max"] is None
    assert tri_rep["quad_skew_max_deg"] is None

    # Sliver triangle next to a large quad + pentagon: area-weighted quad_ratio is ~1, but counts catch both.
    mixed_pts = [
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [10.0, 10.0, 0.0],
        [0.0, 10.0, 0.0],
        [10.0, 5.0, 0.0],
        [10.001, 2.0, 0.0],
        [0.0, 12.0, 0.0],
        [5.0, 13.0, 0.0],
        [10.0, 12.0, 0.0],
    ]
    mixed = kata.Geometry(
        point={"id": np.arange(10, 19, dtype=np.uint64), "position": np.array(mixed_pts, dtype=np.float32)},
        corner={"point": np.array([0, 1, 2, 3, 1, 5, 4, 3, 2, 8, 7, 6], dtype=np.uint32)},
        face={"id": np.array([501, 502, 503], dtype=np.uint64), "size": np.array([4, 3, 5], dtype=np.uint32)},
    )
    mixed_rep = topo.cage_topology(mixed)
    assert (mixed_rep["tri_count"], mixed_rep["quad_count"], mixed_rep["ngon_count"]) == (1, 1, 1)
    assert mixed_rep["non_quad_face_ids"] == [502, 503]
    assert mixed_rep["nonconvex_face_ids"] == []


@pytest.mark.parametrize("corners", [[0, 1, 2, 3], [1, 2, 3, 0], [3, 2, 1, 0]])
def test_cage_topology_locates_a_concave_corner_in_either_winding(corners: list[int]) -> None:
    face_id = 2**63 + 7
    cage = kata.Geometry.polygons(
        [[2, 0, 0], [2, 2, 0], [2, 0.5, 0.5], [2, 0, 2]], corners, 4, point_ids=[15, 29, 83, 67], face_ids=[face_id]
    )
    report = topo.cage_topology(cage)
    assert report["valid"]
    assert not report["flipped_faces"]
    assert report["nonconvex_face_ids"] == [face_id]
    assert report["nonconvex_sites"] == [{"face_id": face_id, "at_m": [2, 0.625, 0.625], "point_ids": [83]}]


def test_cage_topology_flags_flat_and_crossed_quads_once_in_face_order() -> None:
    flat = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 2, 0]]
    warped = [[3, 0, 0], [4, 0, 0], [4, 1, 1], [3, 1, 0]]
    crossed = [[5, 0, 0], [6, 1, 0], [5, 1, 0], [6, 0, 0]]
    cage = kata.Geometry.polygons(flat + warped + crossed, np.arange(12), 4, face_ids=[91, 52, 13])
    report = topo.cage_topology(cage)
    assert report["nonconvex_face_ids"] == [91, 13]
    assert [site["point_ids"] for site in report["nonconvex_sites"]] == [[1], [8, 9, 10, 11]]


def test_cage_topology_non_throwing_defects_and_pole_regions() -> None:
    # Three quads share edge 10-11. The third also has a concave corner.
    nm = kata.Geometry.polygons(
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0], [-1, 1, 0], [-1, 0, 0], [0, 0.25, 0.25], [0, 0, 1]],
        [[0, 3, 2, 1], [0, 1, 4, 5], [0, 1, 6, 7]],
        4,
        point_ids=np.arange(10, 18, dtype=np.uint64),
        face_ids=np.array([100, 101, 102], dtype=np.uint64),
    )
    nm_rep = topo.cage_topology(nm)
    assert nm_rep["valid"] is False
    assert nm_rep["non_manifold_edges"] == [[10, 11]]
    assert nm_rep["quad_count"] == 3
    assert nm_rep["nonconvex_face_ids"] == [102]

    # Flipped face in a 2x2 quad grid does not throw and pinpoints the minority reversed face ID.
    flipped_corners = _grid(3).corner["point"].copy().reshape(4, 4)
    flipped_corners[3] = flipped_corners[3][::-1]
    flipped_grid = _grid(3).replace(corner={"point": flipped_corners.reshape(-1)})
    flip_rep = topo.cage_topology(flipped_grid)
    assert flip_rep["valid"] is False
    assert flip_rep["non_manifold_edges"] == []
    assert flip_rep["flipped_faces"] == [703]
    assert flip_rep["nonconvex_face_ids"] == []

    # Pinch vertex (bow-tie of two triangles) is reported invalid without throwing.
    pinch = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
        [[0, 1, 2], [0, 3, 4]],
        3,
    )
    pinch_rep = topo.cage_topology(pinch)
    assert pinch_rep["valid"] is False
    assert pinch_rep["non_manifold_edges"] == []
    assert pinch_rep["flipped_faces"] == []

    # Pole region attribution when face["region/*"] columns exist, omitted when absent.
    g7 = _grid(7)
    rotated, _ = topo.reroute(g7, edge=(123, 124), to=116)
    no_reg = topo.cage_topology(rotated)
    assert no_reg["pole_sites"]
    assert all("regions" not in pole for pole in no_reg["pole_sites"])

    n_faces = len(rotated.face["id"])
    face_centers_y = np.array(
        [rotated.point["position"][rotated.corner["point"][4 * f : 4 * (f + 1)], 1].mean() for f in range(n_faces)]
    )
    tagged = rotated.replace(
        face={
            "region/lower": face_centers_y < 3.5,
            "region/upper": face_centers_y >= 3.5,
        }
    )
    reg_rep = topo.cage_topology(tagged)
    poles_by_id = {p["point_id"]: p for p in reg_rep["pole_sites"]}
    assert poles_by_id[116]["valence"] == 5
    assert poles_by_id[116]["regions"] == ["lower"]
    assert poles_by_id[131]["valence"] == 5
    assert poles_by_id[131]["regions"] == ["lower", "upper"]
    assert reg_rep["max_valence"] == 5


def test_trace_loop_edge_loop_and_face_ring() -> None:
    assert kata.spec("trace_loop")["kind"] == "query"

    # Open 5x5 quad grid: interior row, reversed interior row, boundary row.
    g = _grid(5)
    row = topo.trace_loop(g, (106, 107))
    assert row == {"mode": "loop", "point_ids": [105, 106, 107, 108, 109], "closed": False}
    rev = topo.trace_loop(g, [107, 106], mode="loop")
    assert rev == {"mode": "loop", "point_ids": [109, 108, 107, 106, 105], "closed": False}
    border = topo.trace_loop(g, (101, 102))
    assert border == {"mode": "loop", "point_ids": [100, 101, 102, 103, 104], "closed": False}

    # Closed tube: interior ring, boundary rim, open meridian.
    tube = _tube(8)
    closed_ring = topo.trace_loop(tube, (108, 109), mode="loop")
    assert closed_ring == {"mode": "loop", "point_ids": list(range(108, 116)), "closed": True}
    closed_rim = topo.trace_loop(tube, (100, 101), mode="loop")
    assert closed_rim == {"mode": "loop", "point_ids": list(range(100, 108)), "closed": True}
    meridian = topo.trace_loop(tube, (108, 116), mode="loop")
    assert meridian == {"mode": "loop", "point_ids": [100, 108, 116, 124, 132], "closed": False}

    # Edge loop stops cleanly at an irregular pole (valence != 4).
    rotated, _ = topo.reroute(_grid(7), edge=(123, 124), to=116)
    stopped = topo.trace_loop(rotated, (109, 116), mode="loop")
    assert stopped["closed"] is False
    assert stopped["point_ids"][0] == 102
    assert stopped["point_ids"][-1] == 116

    # Face ring on closed tube meridian wraps around all 8 quads.
    ring_closed = topo.trace_loop(tube, (100, 108), mode="ring")
    assert ring_closed["mode"] == "ring"
    assert ring_closed["closed"] is True
    assert len(ring_closed["edges"]) == 8
    assert len(ring_closed["face_ids"]) == 8
    assert ring_closed["edges"][0] == [100, 108]
    assert set(ring_closed["face_ids"]) == set(range(700, 708))

    # Face ring on open grid traces across all 4 quads in one strip with parallel-aligned edges.
    ring_open = topo.trace_loop(g, (101, 106), mode="ring")
    assert ring_open["mode"] == "ring"
    assert ring_open["closed"] is False
    assert len(ring_open["face_ids"]) == 4
    assert len(ring_open["edges"]) == 5
    assert [101, 106] in ring_open["edges"]
    assert set(ring_open["face_ids"]) == {700, 701, 702, 703}

    # Face ring stops cleanly at a non-quad face.
    strip_with_tri = kata.Geometry(
        point={
            "id": np.arange(10, 17, dtype=np.uint64),
            "position": np.array(
                [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [3, 0.5, 0]],
                dtype=np.float32,
            ),
        },
        corner={"point": np.array([0, 1, 4, 3, 1, 2, 5, 4, 2, 6, 5], dtype=np.uint32)},
        face={"id": np.array([800, 801, 802], dtype=np.uint64), "size": np.array([4, 4, 3], dtype=np.uint32)},
    )
    tri_stop = topo.trace_loop(strip_with_tri, (10, 13), mode="ring")
    assert tri_stop == {
        "mode": "ring",
        "edges": [[10, 13], [11, 14], [12, 15]],
        "face_ids": [800, 801],
        "closed": False,
    }

    # Validation errors on bad seed edge or mode.
    with pytest.raises(ValueError, match="unknown point ID"):
        topo.trace_loop(g, (999, 100))
    with pytest.raises(ValueError, match="missing cage edge"):
        topo.trace_loop(g, (100, 106))
    with pytest.raises(ValueError, match="distinct"):
        topo.trace_loop(g, (100, 100))
    with pytest.raises(ValueError, match="exactly 2"):
        topo.trace_loop(g, (100,))
    with pytest.raises(ValueError, match=r"'mode'.*one of .*got 'diagonal'"):
        topo.trace_loop(g, (100, 101), mode="diagonal")  # type: ignore[arg-type]


def _ring(z: float, radius: float, *, start: float = 0.0, reverse: bool = False) -> dict[str, Any]:
    turns = start + np.arange(6) * np.pi / 3
    points = [[radius * np.cos(a), radius * np.sin(a), z] for a in (turns[::-1] if reverse else turns)]
    return {"order": list("abcdef"), "controls": dict(zip("abcdef", points, strict=True)), "closed": True}


def _named_tube(n: int = 12) -> kata.Geometry:
    tube: kata.Geometry = mesh.tag_region(_tube(n), "rim", line=range(100, 100 + n), closed=True)[0]
    return tube


@pytest.mark.parametrize(("start", "reverse"), [(0.0, False), (1.9, False), (0.7, True)])
def test_roll_in_meets_rings_wherever_they_start(start: float, reverse: bool) -> None:  # noqa: FBT001
    tube = _named_tube().replace(point={"morph/lift": np.tile([0.0, 0.0, 1.0], (60, 1))})
    rings = [
        (name, _ring(z, r, start=start, reverse=reverse)) for name, z, r in (("lip", -0.1, 0.9), ("deep", 2.0, 0.6))
    ]
    done, report = topo.roll_in(tube, vertices="rim", rings=rings, close=True, region="pocket")
    after = report["after"]
    assert (after["valid"], after["quad_ratio"], len(after["loops"])) == (True, 1.0, 1)
    at = dict(zip(done.point["id"].tolist(), done.point["position"], strict=True))
    rows = np.array([[at[i] for i in row] for row in report["rows"]])
    angle = np.arctan2(rows[..., 1], rows[..., 0])
    assert np.abs(np.angle(np.exp(1j * (angle - angle[0])))).max() < 0.01
    np.testing.assert_allclose(rows[2][:, 2], 2.0, atol=1e-6)
    # What was there stays, and what is new has names.
    np.testing.assert_array_equal(done.point["id"][:60], tube.point["id"])
    np.testing.assert_array_equal(done.point["position"][:60], tube.point["position"])
    assert [int(done.edge[f"region/{name}"].sum()) for name in ("rim", "lip", "deep")] == [12, 12, 12]
    assert int(done.face["region/pocket"].sum()) == 24 + 9
    np.testing.assert_allclose(done.point["morph/lift"][60:], [[0, 0, 1]] * (24 + 4), atol=1e-5)


def test_roll_in_tells_shut_lips_apart() -> None:
    # An almond hole in a sheet, shut: the upper and the lower points of its rim lie on one another.
    n = 12
    turns = np.arange(n) * 2 * np.pi / n
    points = [[np.cos(a), 0, 0] for a in turns] + [[2 * np.cos(a), 2 * np.sin(a), 0] for a in turns]
    faces = [[i, n + i, n + (i + 1) % n, (i + 1) % n] for i in range(n)]
    sheet = kata.Geometry.polygons(points, faces, 4, point_ids=np.arange(2 * n) + 100)
    for reverse in (False, True):
        rings = [("inner", _ring(-1, 0.8, start=0.4, reverse=reverse))]
        done, _ = topo.roll_in(sheet, vertices=range(100, 100 + n), rings=rings)
        ring = done.point["position"][-n:]
        assert (ring[1:6, 1] > 0.3).all()
        assert (ring[7:, 1] < -0.3).all()


def test_closing_an_opening_turns_with_the_faces_around_it() -> None:
    n = 10
    tube = _named_tube(n)
    done, report = topo.roll_in(tube, vertices="rim", close=True)
    assert report["after"]["flipped_faces"] == []
    floor = done.face["id"][np.isin(done.face["id"], tube.face["id"], invert=True)]
    sheet, _ = mesh.extract_faces(done, faces=floor)
    # The tube looks outward, and its floor, at the lower end, down.
    assert (mesh.vertex_normals(sheet)[:, 2] < -0.99).all()
    flat = sheet.point["position"]
    assert np.abs(flat[:, 2]).max() < 1e-6
    # The rim is alike on both sides of x = 0, and so is the floor.
    apart = np.linalg.norm(flat[:, None] - flat[None] * [-1, 1, 1], axis=2)
    assert apart.min(axis=1).max() < 1e-5


def test_roll_in_explains_what_it_cannot_do() -> None:
    tube = _named_tube(9)
    with pytest.raises(ValueError, match="even number of points, 4 or more, around the opening, not 9"):
        topo.roll_in(tube, vertices="rim", close=True)
    with pytest.raises(ValueError, match="'lip' is an open curve"):
        topo.roll_in(tube, vertices="rim", rings=[("lip", _ring(0, 1) | {"closed": False})])
    with pytest.raises(ValueError, match="not both"):
        topo.roll_in(tube, vertices="rim", rings=[("lip", _ring(0, 1))], offsets=[[[0, 0, 1]]])
    with pytest.raises(ValueError, match="new name for the ring 'rim'"):
        topo.roll_in(tube, vertices="rim", rings=[("rim", _ring(0, 1))])
    with pytest.raises(ValueError, match="or close the opening"):
        topo.roll_in(tube, vertices="rim")
    side, _ = mesh.tag_region(tube, "side", line=[100, 109, 118])
    with pytest.raises(ValueError, match="'side' is open"):
        topo.roll_in(side, vertices="side", close=True)
    with pytest.raises(ValueError, match="at least 3 points, got 0"):
        topo.roll_in(tube, vertices=[], offsets=[[[0, 0, 1]]])
    with pytest.raises(ValueError, match="at least 3 points, got 2"):
        topo.roll_in(tube, vertices=[100, 101], close=True)
    # Selector mapping works cleanly with a uniform row offset and rejects per-point offsets without KeyError.
    rolled, _ = topo.roll_in(tube, vertices={"union": ["rim"]}, offsets=[[[0, 0, -0.5]]])
    assert len(rolled.point["id"]) == len(tube.point["id"]) + 9
    with pytest.raises(ValueError, match="order of the points"):
        topo.roll_in(tube, vertices={"union": ["rim"]}, offsets=[[[0, 0, -0.5], [0, 0, -0.6]]])


def test_a_quad_patch_joins_a_mesh_without_a_warning() -> None:
    sheet = shading.recompute_normals(_grid(3))
    side = [[2, y, 0] for y in range(3)]
    patch, _ = topo.quad_patch(
        [side[::-1], [[2, 0, 0], [3, 0, 0]], [[3, y, 0] for y in range(3)], [[3, 2, 0], [2, 2, 0]]], region="wing"
    )
    np.testing.assert_allclose(patch.corner["normal"], [[0, 0, 1]] * 8)
    joined, report = mesh.combine(weld_tolerance_m=1e-5, tag_parts=False, sheet=sheet, patch=patch)
    assert report["warnings"] == []
    assert int(joined.face["region/wing"].sum()) == 2


def _bent_ring(bend: float, sign: int = 1, long: float = 1.0) -> dict[str, Any]:
    """The end of a pipe that starts at the lower opening of a tube and bends by so many degrees to the side."""
    turn = np.radians(bend)
    out, side = np.array([np.sin(turn), 0, -np.cos(turn)]), np.array([np.cos(turn), 0, np.sin(turn)])
    middle = 2.4 * np.array([1 - np.cos(turn), 0, -np.sin(turn)]) + 0.5 * out
    around = np.arange(8) * np.pi / 4
    points = [middle + 0.8 * (long * np.cos(a) * side + sign * np.sin(a) * np.array([0, 1, 0])) for a in around]
    controls = dict(zip("abcdefgh", np.array(points).tolist(), strict=True))
    return {"order": list("abcdefgh"), "controls": controls, "closed": True}


@pytest.mark.parametrize("bend", [60, 90, 120])
def test_rings_around_a_bend_do_not_twist_the_tube(bend: int) -> None:
    ways = []
    for sign in (1, -1):
        done, report = topo.roll_in(_named_tube(), vertices="rim", rings=[("end", _bent_ring(bend, sign))])
        assert report["warnings"] == []
        assert not len(mesh.intersecting_faces(done)["crossing"])
        ways.append(done.point["position"])
    np.testing.assert_allclose(ways[0], ways[1], atol=1e-5)


def test_a_flat_pipe_keeps_its_edges_around_a_bend() -> None:
    tube = _named_tube()
    flat = tube.replace(point={"position": tube.point["position"] * [2, 1, 1]})
    done, report = topo.roll_in(flat, vertices="rim", rings=[("end", _bent_ring(110, long=2.0))])
    assert not len(mesh.intersecting_faces(done)["crossing"])
    at = dict(zip(done.point["id"].tolist(), done.point["position"], strict=True))
    start, end = (np.array([at[i] for i in row]) for row in report["rows"])
    # The two edges stay on their sides of the pipe, inside and outside of the bend, and so do its faces.
    outer = np.argmin(start[:, 0])
    assert np.linalg.norm(end[outer] - start[outer]) == np.linalg.norm(end - start, axis=1).max()
    np.testing.assert_allclose(end[:, 1], 0.8 * start[:, 1], atol=0.1)


def test_points_even_out_from_ring_to_ring() -> None:
    turns = np.array([0, 0.2, 0.4, 0.6, 2, 3, 4, 5])
    points = [[np.cos(a), np.sin(a), z] for z in (0, 1) for a in turns]
    faces = [[i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i] for i in range(8)]
    tube = kata.Geometry.polygons(points, faces, 4)
    _, report = done = topo.roll_in(tube, vertices=range(8), rings=[("a", _ring(-1, 1)), ("b", _ring(-2, 1))])
    at = dict(zip(done[0].point["id"].tolist(), done[0].point["position"], strict=True))
    spread = []
    for row in report["rows"]:
        ring = np.array([at[i] for i in row])
        spread.append(float(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).std()))
    assert spread[0] > 1.5 * spread[1] > 10 * spread[2]


def test_a_hem_that_turns_back_into_its_sleeve_keeps_its_side() -> None:
    rings = [("under", _ring(-0.05, 0.95)), ("inside", _ring(0.05, 0.9)), ("lining", _ring(0.8, 0.85, reverse=True))]
    done, report = topo.roll_in(_named_tube(), vertices="rim", rings=rings)
    assert report["warnings"] == []
    assert not len(mesh.intersecting_faces(done)["crossing"])


def test_a_ring_that_turns_too_far_and_a_floor_that_folds_are_told() -> None:
    tube = _named_tube()
    _, report = topo.roll_in(tube, vertices="rim", rings=[("down", _ring(-2.0, 0.8))], close=True)
    assert report["warnings"] == []
    assert report["folded_face_ids"] == []
    _, report = topo.roll_in(tube, vertices="rim", rings=[("back", _bent_ring(135))])
    assert "is a guess" in report["warnings"][0]
    crossed = {"a": [1, 1, -0.5], "b": [-1, -1, -0.5], "c": [-1, 1, -0.5], "d": [1, -1, -0.5]}
    eight = {"order": list("abcd"), "controls": crossed, "closed": True}
    _, report = topo.roll_in(tube, vertices="rim", rings=[("eight", eight)], close=True)
    assert "folds over" in report["warnings"][0]
    assert report["folded_face_ids"]


def test_a_bent_opening_is_closed_without_a_fold() -> None:
    n = 24
    turns = np.arange(n) * 2 * np.pi / n
    x = np.cos(turns)
    hole = np.column_stack([x, 0.12 * np.sin(turns) + 0.6 * x * x, np.zeros(n)])
    points = np.vstack([hole, np.add(hole, [0, 0, 1])])
    faces = [[i, n + i, n + (i + 1) % n, (i + 1) % n] for i in range(n)]
    wall = kata.Geometry.polygons(points, faces, 4, point_ids=np.arange(2 * n) + 100)
    done, report = topo.roll_in(wall, vertices=range(100, 100 + n), close=True, region="floor")
    assert report["warnings"] == []
    corners = done.point["position"][done.corner["point"].reshape(-1, 4)[done.face["region/floor"]]][..., :2]
    ab, cd = corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]
    area = ab[:, 0] * cd[:, 1] - ab[:, 1] * cd[:, 0]
    assert (area < 0).all() or (area > 0).all()


def test_a_ring_gives_its_name_to_its_own_row() -> None:
    rings = [("first", _ring(-0.5, 0.9)), ("second", _ring(-1.0, 0.8))]
    done, _ = topo.roll_in(_named_tube(), vertices="rim", rings=rings)
    for name, z in (("rim", 0.0), ("first", -0.5), ("second", -1.0)):
        at = done.point["position"][done.edge["point"][done.edge[f"region/{name}"]]]
        np.testing.assert_allclose(at[..., 2], z, atol=1e-6)


def test_ring_names_and_shapes_are_checked() -> None:
    tube = _named_tube()
    for name, why in (("", "non-empty"), ("a\nb", "line breaks"), ("region/a", "prefix")):
        with pytest.raises(ValueError, match=why):
            topo.roll_in(tube, vertices="rim", rings=[(name, _ring(-1, 0.8))])
    with pytest.raises(ValueError, match="'lip'; another ring has it"):
        topo.roll_in(tube, vertices="rim", rings=[("lip", _ring(-1, 0.8)), ("lip", _ring(-2, 0.8))])
    for wrong in ({"lip": _ring(-1, 0.8)}, ("lip", _ring(-1, 0.8)), [("lip", [[0, 0, 1]])]):
        with pytest.raises(ValueError, match="rings is a list of pairs"):
            topo.roll_in(tube, vertices="rim", rings=wrong)


def _centered_grid(n: int) -> kata.Geometry:
    half = (n - 1) * 0.5
    pts = [[x - half, float(y), 0.0] for y in range(n) for x in range(n)]
    faces = [
        [y * n + x, y * n + x + 1, (y + 1) * n + x + 1, (y + 1) * n + x] for y in range(n - 1) for x in range(n - 1)
    ]
    return kata.Geometry.polygons(
        pts,
        faces,
        4,
        point_ids=np.arange(n * n, dtype=np.uint64) + 100,
        face_ids=np.arange((n - 1) ** 2, dtype=np.uint64) + 700,
    )


def _assert_x_symmetric(geom: kata.Geometry) -> None:
    pos = np.asarray(geom.point["position"], dtype=np.float32)
    for p in pos:
        target = np.array([-p[0], p[1], p[2]], dtype=np.float32)
        err = float(np.min(np.max(np.abs(pos - target), axis=1)))
        assert err == 0.0, f"point {p.tolist()} broke exact X=0 symmetry (err={err})"


def test_mirror_symmetry_across_cage_topology_operations() -> None:
    grid = _centered_grid(5)  # x in {-2, -1, 0, 1, 2}, y in {0..4}, 16 faces (700..715)
    # ring_insert off-midline vertical strip: edge (103, 104) at x in [1, 2] mirrors to [-2, -1].
    ins, rep = topo.ring_insert(grid, edge=(103, 104), fraction=0.25, mirror=True)
    assert rep["after"]["valid"]
    assert rep["after"]["polygons"] == 24
    _assert_x_symmetric(ins)

    # ring_remove off-midline column x=1 mirrors to x=-1.
    rem, rep = topo.ring_remove(grid, vertices=[103, 108, 113, 118, 123], mirror=True)
    assert rep["after"]["valid"]
    assert rep["after"]["polygons"] == 8
    _assert_x_symmetric(rem)

    # densify off-midline strip mirrors cleanly.
    den, rep = topo.densify(grid, edges=[(103, 104)], mirror=True)
    assert rep["after"]["valid"]
    _assert_x_symmetric(den)

    # resample off-midline column mirrors cleanly.
    res, rep = topo.resample(grid, vertices=[103, 108, 113, 118, 123], count=7, all_quad=True, mirror=True)
    assert rep["after"]["valid"]
    assert rep["after"]["tri_count"] == 0
    _assert_x_symmetric(res)

    # inset off-midline face mirrors to both sides.
    inset_out, rep = topo.inset(grid, faces=[707], thickness_m=0.2, depth_m=0.1, mirror=True)
    assert rep["after"]["valid"]
    assert len(rep["inner_faces"]) == 2
    _assert_x_symmetric(inset_out)

    # bevel off-midline chain mirrors cleanly.
    bev, rep = topo.bevel(grid, vertices=[103, 108, 113, 118, 123], width_m=0.2, segments=2, mirror=True)
    assert rep["after"]["valid"]
    assert rep["after"]["tri_count"] == 0
    _assert_x_symmetric(bev)

    # subdivide_region with mirror=True expands one-sided selection symmetrically.
    sub, rep = topo.subdivide_region(grid, ids=[707], levels=1, mode="3x", mirror=True)
    assert rep["after"]["valid"]
    assert len(rep["selected_faces"]) == 2
    _assert_x_symmetric(sub)

    # surface_layer with mirror=True copies both sides with mirrored X offset.
    lyr, rep = topo.surface_layer(grid, faces=[707], offset=[0.1, 0.0, 0.2], region="ears", mirror=True)
    assert rep["after"]["valid"]
    assert int(lyr.face["region/ears"].sum()) == 2
    _assert_x_symmetric(lyr)

    # patch_replace(mode="bridge", mirror=True) replaces both off-midline faces symmetrically.
    p_bridge = kata.Geometry.polygons([[1.25, 1.25, 0], [1.75, 1.25, 0], [1.75, 1.75, 0], [1.25, 1.75, 0]], range(4), 4)
    pr_b, rep = topo.patch_replace(grid, faces=[707], patch=p_bridge, mode="bridge", mirror=True)
    assert rep["after"]["valid"]
    _assert_x_symmetric(pr_b)


def test_mirror_symmetry_for_patch_stitch_roll_reroute_pole_and_crease() -> None:
    # patch_replace(mode="stitch", mirror=True) stitches both off-midline interior faces symmetrically.
    grid = _centered_grid(5)
    grid7 = _centered_grid(7)  # x in {-3..3}, y in {0..6}, 6x6 faces (700..735)
    # Interior face (row y=2, col x=4 -> x in [1, 2], y in [2, 3]): index 2*6+4 = 16 -> ID 716.
    p_stitch = kata.Geometry.polygons(
        [[1, 2, 0], [2, 2, 0], [2, 3, 0], [1, 3, 0], [1.5, 2.5, 0]],
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        3,
    )
    pr_s, rep = topo.patch_replace(grid7, faces=[716], patch=p_stitch, mode="stitch", mirror=True)
    assert rep["after"]["valid"]
    assert rep["after"]["polygons"] == 36 - 2 + 8
    _assert_x_symmetric(pr_s)

    # roll_in with mirror=True on two symmetric disjoint openings rolls both symmetrically.
    two_quads = kata.Geometry.polygons(
        [
            [-2, 0, 0],
            [-1, 0, 0],
            [-1, 1, 0],
            [-2, 1, 0],
            [1, 0, 0],
            [2, 0, 0],
            [2, 1, 0],
            [1, 1, 0],
        ],
        [[0, 1, 2, 3], [4, 5, 6, 7]],
        4,
        point_ids=np.arange(8, dtype=np.uint64) + 100,
        face_ids=[700, 701],
    )
    rolled, rep = topo.roll_in(
        two_quads,
        vertices=[104, 105, 106, 107],
        offsets=[[[0.1, 0.0, 0.5]]],
        close=True,
        region="sockets",
        mirror=True,
    )
    assert rep["after"]["valid"]
    assert rep["after"]["loops"] == []
    assert int(rolled.face["region/sockets"].sum()) == 10
    _assert_x_symmetric(rolled)

    # reroute & pole_move on larger centered grid (7x7) mirror symmetrically.
    # Edge between (x=1, y=2) and (x=2, y=2): row 2*7+4=18 -> id 118, row 2*7+5=19 -> id 119.
    rot, rep = topo.reroute(grid7, edge=(118, 119), to=111, mirror=True)
    assert rep["after"]["valid"]
    _assert_x_symmetric(rot)
    # Pole at 111 (x=1, y=1) moves toward 112 (x=2, y=1).
    moved, rep = topo.pole_move(rot, pole=111, toward=112, mirror=True)
    assert rep["after"]["valid"]
    _assert_x_symmetric(moved)

    # crease with mirror=True creases both sides.
    cr, rep = topo.crease(grid, sharpness=2.0, edges=[(103, 104)], vertices=[104], mirror=True)
    assert rep["edges"] == 2
    assert rep["vertices"] == 2
    assert float(cr.point["corner_sharpness"][0]) == 2.0
    assert float(cr.point["corner_sharpness"][4]) == 2.0


def test_mirror_refuses_asymmetric_cages_and_asymmetric_edits() -> None:
    asym = _grid(3)  # x in {0, 1, 2} — NOT symmetric across X=0!
    with pytest.raises(ValueError, match="symmetric"):
        topo.ring_insert(asym, edge=(100, 101), mirror=True)
    with pytest.raises(ValueError, match="symmetric"):
        topo.inset(asym, faces=[700], thickness_m=0.1, mirror=True)
    with pytest.raises(ValueError, match="symmetric"):
        topo.edge_slide(asym, vertices=[101, 104, 107], factor=0.2, mirror=True)
    with pytest.raises(ValueError, match="symmetric"):
        topo.subdivide_region(asym, ids=[700], mirror=True)

    # Symmetric 4x4 grid has a midline-crossing edge (x=-0.5 to +0.5); asymmetric fraction != 0.5 must be refused.
    sym4 = _centered_grid(4)
    with pytest.raises(ValueError, match="asymmetric"):
        topo.ring_insert(sym4, edge=(101, 102), fraction=0.25, mirror=True)

    # Symmetric 5x5 grid: sliding midline column off X=0 or rotating midline quad edge must be refused.
    sym5 = _centered_grid(5)
    with pytest.raises(ValueError, match="midline"):
        topo.edge_slide(sym5, vertices=[102, 107, 112, 117, 122], factor=0.2, mirror=True)
    with pytest.raises(ValueError, match="X=0 symmetry"):
        topo.reroute(sym5, edge=(107, 112), to=106, mirror=True)


def test_edge_slide_repairs_aspect_ratio_preserves_ids_uvs_creases_and_mirrors() -> None:
    # Build a 5x3 centered grid with an extreme 50x pinched strip at x = +/- 0.02 vs x = +/- 1.02.
    xs = [-1.02, -0.02, 0.0, 0.02, 1.02]
    ys = [0.0, 1.0, 2.0]
    pts = [[x, y, 0.0] for y in ys for x in xs]
    faces = [[y * 5 + x, y * 5 + x + 1, (y + 1) * 5 + x + 1, (y + 1) * 5 + x] for y in range(2) for x in range(4)]
    left_uv = np.array([[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]], dtype=np.float32)
    right_uv = np.array([[0.8, 0.8], [1.0, 0.8], [1.0, 1.0], [0.8, 1.0]], dtype=np.float32)
    # UV seam along x=0 (between columns 0..1 and columns 2..3).
    uv = np.vstack([left_uv if (f % 4) < 2 else right_uv for f in range(8)])
    cage = kata.Geometry.polygons(
        pts,
        faces,
        4,
        point_ids=np.arange(15, dtype=np.uint64) + 100,
        face_ids=np.arange(8, dtype=np.uint64) + 700,
    ).replace(corner={"uv": uv})
    cage, _ = topo.crease(cage, sharpness=2.0, edges=[(103, 108), (108, 113)], mirror=True)

    before_aspect = topo.cage_topology(cage)["quad_aspect_max"]
    assert before_aspect > 45.0

    # Slide column x=0.02 ([103, 108, 113]) outward toward x=1.02 by 50% with mirror=True!
    slid, rep = topo.edge_slide(cage, vertices=[103, 108, 113], factor=0.5, side="right", mirror=True)
    assert rep["after"]["valid"]
    assert rep["after"]["points"] == rep["before"]["points"] == 15
    assert rep["after"]["polygons"] == rep["before"]["polygons"] == 8
    np.testing.assert_array_equal(slid.point["id"], cage.point["id"])
    np.testing.assert_array_equal(slid.face["id"], cage.face["id"])
    assert rep["after"]["quad_aspect_max"] < 3.0
    _assert_x_symmetric(slid)
    # UV seam integrity: zero bleed into (0.2, 0.8) gutter!
    u = slid.corner["uv"][:, 0]
    assert not np.any((u > 0.2 + 1e-5) & (u < 0.8 - 1e-5))
    # Crease on the slid edges stayed completely intact!
    assert float(slid.edge["crease"].max()) == 2.0
    assert int((slid.edge["crease"] > 0).sum()) == 4

    # Test even=True with non-uniform spoke lengths and clamp=True preventing fold on oversized factor.
    skewed_pts = [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.8, 1.0, 0.0], [2.0, 1.0, 0.0]]
    skewed = kata.Geometry.polygons(skewed_pts, [[0, 1, 4, 3], [1, 2, 5, 4]], 4)
    ev, rep_ev = topo.edge_slide(skewed, vertices=[1, 4], factor=0.25, side="right", even=True)
    disp_1 = float(ev.point["position"][1, 0] - skewed.point["position"][1, 0])
    disp_4 = float(ev.point["position"][4, 0] - skewed.point["position"][4, 0])
    assert disp_1 == pytest.approx(disp_4, abs=1e-5)
    assert rep_ev["after"]["valid"]

    clamped, rep_cl = topo.edge_slide(skewed, vertices=[1, 4], factor=5.0, side="right", clamp=True)
    assert rep_cl["after"]["valid"]
    assert rep_cl["clamped_vertices"] > 0
    assert float(clamped.point["position"][1, 0]) < 1.0

    # distance_m mode moves by exact requested meters.
    by_dist, rep_d = topo.edge_slide(skewed, vertices=[1, 4], distance_m=0.1, side="right")
    assert rep_d["after"]["valid"]
    assert float(by_dist.point["position"][1, 0] - 0.2) == pytest.approx(0.1, abs=1e-5)


def test_angled_cage_edits_recompute_fresh_normals() -> None:
    grid = _centered_grid(4)
    flat_normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(grid.corner["point"]), 1))
    with_n = grid.replace(corner={"normal": flat_normals})

    # Extruded inset creates 90-degree vertical side walls whose normals must tilt away from +Z!
    ins, _ = topo.inset(with_n, faces=[704], thickness_m=0.1, depth_m=0.5)
    ins_n = ins.corner["normal"]
    np.testing.assert_allclose(np.linalg.norm(ins_n, axis=1), 1.0, atol=1e-5)
    assert float(ins_n[:, 2].min()) < 0.85

    # Bevel on a 90-degree folded ridge updates bevel strip normals to ~45 deg instead of stale [0, 0, 1].
    fold_pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, -1.0],
    ]
    fold = kata.Geometry.polygons(fold_pts, [[0, 1, 4, 3], [1, 2, 5, 4]], 4).replace(
        corner={"normal": np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (8, 1))}
    )
    bev, _ = topo.bevel(fold, vertices=[1, 4], width_m=0.2, segments=1)
    bev_n = bev.corner["normal"]
    np.testing.assert_allclose(np.linalg.norm(bev_n, axis=1), 1.0, atol=1e-5)
    assert float(bev_n[:, 0].max()) > 0.5

    # Curved subdivide_region(smooth=True) updates normals smoothly on curved saddle/bump.
    curved_pos = grid.point["position"].copy()
    curved_pos[5, 2] = 0.6
    curved_pos[6, 2] = 0.6
    curved = with_n.replace(point={"position": curved_pos})
    sub, _ = topo.subdivide_region(curved, ids=[704], levels=1, smooth=True)
    sub_n = sub.corner["normal"]
    np.testing.assert_allclose(np.linalg.norm(sub_n, axis=1), 1.0, atol=1e-5)
    assert float(np.abs(sub_n[:, 0]).max()) > 0.15


def _assert_exact_x_symmetry_with_faces(geom: kata.Geometry) -> None:
    pos = np.asarray(geom.point["position"], dtype=np.float32)
    vmap: dict[int, int] = {}
    for i, p in enumerate(pos):
        target = np.array([-p[0], p[1], p[2]], dtype=np.float32)
        dists = np.max(np.abs(pos - target), axis=1)
        j = int(np.argmin(dists))
        assert float(dists[j]) == 0.0, f"point {p.tolist()} broke exact X=0 symmetry (err={float(dists[j])})"
        vmap[i] = j
    sizes = np.asarray(geom.face["size"], dtype=np.intp)
    faces = np.split(np.asarray(geom.corner["point"], dtype=np.intp), np.cumsum(sizes)[:-1]) if len(sizes) else []
    face_keys = {tuple(sorted(int(v) for v in f.tolist())) for f in faces}
    for f in faces:
        mirrored = tuple(sorted(vmap[int(v)] for v in f.tolist()))
        assert mirrored in face_keys, f"face {f.tolist()} has no X=0 mirror counterpart"


def _count_inverted_uv_faces(geom: kata.Geometry) -> int:
    uv = np.asarray(geom.corner["uv"], dtype=np.float64)
    sizes = np.asarray(geom.face["size"], dtype=np.intp)
    offset = 0
    inverted = 0
    for sz in sizes:
        poly = uv[offset : offset + sz]
        offset += sz
        area2 = sum(poly[k, 0] * poly[(k + 1) % sz, 1] - poly[(k + 1) % sz, 0] * poly[k, 1] for k in range(sz))
        if area2 <= 0.0:
            inverted += 1
    return inverted


def test_single_island_cylindrical_uv_seam_edge_slide_and_resample() -> None:
    rings = 5
    for n in (3, 8):
        pts, pids, faces, fids, uvs = [], [], [], [], []
        for r in range(rings):
            for i in range(n):
                ang = 2.0 * np.pi * i / n
                pts.append([float(np.cos(ang)), float(r), float(np.sin(ang))])
                pids.append(100 + r * n + i)
        for r in range(rings - 1):
            for i in range(n):
                j = (i + 1) % n
                faces.append([r * n + i, r * n + j, (r + 1) * n + j, (r + 1) * n + i])
                fids.append(700 + r * n + i)
                uvs.extend(
                    [
                        [i / n, r / (rings - 1)],
                        [(i + 1) / n, r / (rings - 1)],
                        [(i + 1) / n, (r + 1) / (rings - 1)],
                        [i / n, (r + 1) / (rings - 1)],
                    ]
                )
        cyl = kata.Geometry.polygons(
            pts,
            faces,
            4,
            point_ids=np.array(pids, dtype=np.uint64),
            face_ids=np.array(fids, dtype=np.uint64),
        ).replace(corner={"uv": np.array(uvs, dtype=np.float32)})
        seam_chain = [100 + r * n for r in range(rings)]
        adj_chain = [100 + r * n + (n - 1) for r in range(rings)]

        # (a) edge_slide ON the cylindrical seam: 0 inverted UVs, u=0 side stays pinned at 0.0.
        slid_pos, _ = topo.edge_slide(cyl, vertices=seam_chain, factor=0.4)
        assert _count_inverted_uv_faces(slid_pos) == 0
        np.testing.assert_allclose(np.asarray(slid_pos.corner["uv"])[:4, 0], [0.0, 1.0 / n, 1.0 / n, 0.0], atol=1e-5)

        slid_neg, _ = topo.edge_slide(cyl, vertices=seam_chain, factor=-0.4)
        assert _count_inverted_uv_faces(slid_neg) == 0

        # (b) edge_slide ONE RING AWAY toward the seam: uses u=1.0 from adjacent face, 0 inverted UVs, no seam tear.
        slid_adj, _ = topo.edge_slide(cyl, vertices=adj_chain, factor=-0.4)
        assert _count_inverted_uv_faces(slid_adj) == 0
        expected_u = 0.6 * ((n - 1) / n) + 0.4 * 1.0
        f_prev = (n - 2) * 4
        np.testing.assert_allclose(
            np.asarray(slid_adj.corner["uv"])[f_prev : f_prev + 4, 0],
            [(n - 2) / n, expected_u, expected_u, (n - 2) / n],
            atol=1e-5,
        )

        # (c) resample ON the seam: 0 cross-seam blending and 0 inverted UV faces.
        res, rep = topo.resample(cyl, vertices=seam_chain, count=7, all_quad=True)
        assert rep["after"]["valid"]
        assert _count_inverted_uv_faces(res) == 0
        uv_res = np.asarray(res.corner["uv"])
        max_du = max(float(np.ptp(uv_res[k * 4 : (k + 1) * 4, 0])) for k in range(len(res.face["size"])))
        assert max_du <= 1.0 / n + 1e-4


def test_edge_slide_mirror_open_boundary_and_bool_rejection() -> None:
    nx, ny = 7, 5
    pts = [[x - 3.0, y - 2.0, 0.0] for y in range(ny) for x in range(nx)]
    faces = [
        [y * nx + x, y * nx + x + 1, (y + 1) * nx + x + 1, (y + 1) * nx + x]
        for y in range(ny - 1)
        for x in range(nx - 1)
    ]
    grid = kata.Geometry.polygons(pts, faces, 4, point_ids=np.arange(100, 100 + nx * ny, dtype=np.uint64))
    pos_x_boundary = [106, 113, 120, 127, 134]

    for side in ("auto", "left"):
        for clamp in (True, False):
            for factor in (0.3, -0.3):
                slid, rep = topo.edge_slide(
                    grid, vertices=pos_x_boundary, factor=factor, side=side, clamp=clamp, mirror=True
                )
                assert rep["after"]["valid"]
                assert rep["clamped_vertices"] <= len(pos_x_boundary) * 2
                _assert_exact_x_symmetry_with_faces(slid)

    with pytest.raises(ValueError, match="no adjacent faces on the right side"):
        topo.edge_slide(grid, vertices=pos_x_boundary, factor=0.3, side="right", mirror=True)

    np_false = np.bool_(0)
    np_true = np.bool_(1)
    for bad_kwargs in (
        {"factor": True},
        {"factor": np_false},
        {"distance_m": True},
        {"distance_m": np_true},
    ):
        with pytest.raises(TypeError, match="bool"):
            topo.edge_slide(grid, vertices=pos_x_boundary, **bad_kwargs)


def _assert_clean_mirrored_quad_resample(geom: kata.Geometry, rep: dict[str, object], *, max_valence: int = 5) -> None:
    after = rep["after"]
    assert isinstance(after, dict)
    assert after["valid"]
    assert after["tri_count"] == 0
    assert after["ngon_count"] == 0
    assert after["max_valence"] <= max_valence
    _assert_exact_x_symmetry_with_faces(geom)


def test_resample_all_quad_mirror_disjoint_and_self_symmetric() -> None:
    # Disjoint shrinking 4 -> 2 edges.
    g5 = _centered_grid(5)
    out_4_2, rep = topo.resample(g5, vertices=[103, 108, 113, 118, 123], count=3, all_quad=True, mirror=True)
    _assert_clean_mirrored_quad_resample(out_4_2, rep)

    # SelfSymmetric open crossing chains: 6 -> 8, 6 -> 4, and 5 -> 3.
    nx7, ny = 7, 5
    pts7 = [[x - 3.0, y - 2.0, 0.0] for y in range(ny) for x in range(nx7)]
    faces7 = [
        [y * nx7 + x, y * nx7 + x + 1, (y + 1) * nx7 + x + 1, (y + 1) * nx7 + x]
        for y in range(ny - 1)
        for x in range(nx7 - 1)
    ]
    g7 = kata.Geometry.polygons(pts7, faces7, 4, point_ids=np.arange(100, 100 + nx7 * ny, dtype=np.uint64))
    row6 = [100 + 2 * nx7 + x for x in range(nx7)]
    for target_edges in (8, 4):
        out, rep = topo.resample(g7, vertices=row6, count=target_edges + 1, all_quad=True, mirror=True)
        _assert_clean_mirrored_quad_resample(out, rep)

    nx6 = 6
    pts6 = [[x - 2.5, y - 2.0, 0.0] for y in range(ny) for x in range(nx6)]
    faces6 = [
        [y * nx6 + x, y * nx6 + x + 1, (y + 1) * nx6 + x + 1, (y + 1) * nx6 + x]
        for y in range(ny - 1)
        for x in range(nx6 - 1)
    ]
    g6 = kata.Geometry.polygons(pts6, faces6, 4, point_ids=np.arange(100, 100 + nx6 * ny, dtype=np.uint64))
    row5 = [100 + 2 * nx6 + x for x in range(nx6)]
    out_5_3, rep = topo.resample(g6, vertices=row5, count=4, all_quad=True, mirror=True)
    _assert_clean_mirrored_quad_resample(out_5_3, rep)

    # SelfSymmetric closed tubes: Type 0 (midline vertices) and Type 2 (midline-straddling edges).
    def _make_tube(n: int, rings: int, phase: float) -> kata.Geometry:
        t_pts = [
            [float(np.cos(2.0 * np.pi * (i + phase) / n)), float(r), float(np.sin(2.0 * np.pi * (i + phase) / n))]
            for r in range(rings)
            for i in range(n)
        ]
        t_faces = [
            [r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i]
            for r in range(rings - 1)
            for i in range(n)
        ]
        return kata.Geometry.polygons(t_pts, t_faces, 4, point_ids=np.arange(100, 100 + n * rings, dtype=np.uint64))

    ring8 = list(range(108, 116))
    tube_t0 = _make_tube(8, 4, 0.0)
    out_8_12, rep = topo.resample(tube_t0, vertices=ring8, count=12, closed=True, all_quad=True, mirror=True)
    _assert_clean_mirrored_quad_resample(out_8_12, rep)
    for refused_count in (10, 6):
        with pytest.raises(ValueError, match="divisible by 4"):
            topo.resample(tube_t0, vertices=ring8, count=refused_count, closed=True, all_quad=True, mirror=True)

    tube_t2 = _make_tube(8, 4, 0.5)
    for target_count in (8, 10, 6, 12):
        out_t2, rep = topo.resample(
            tube_t2, vertices=ring8, count=target_count, closed=True, all_quad=True, mirror=True
        )
        _assert_clean_mirrored_quad_resample(out_t2, rep)

    # Type 2 closed-loop uniform redistribution (count == len(ring)) on 8->8 and 6->6,
    # including non-uniform initial spacing and rotated ring start indices.
    def _make_type2_tube(angles: list[float], rings: int = 5) -> kata.Geometry:
        n = len(angles)
        t_pts = [[float(np.sin(th)), float(r), float(np.cos(th))] for r in range(rings) for th in angles]
        t_faces = [
            [r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i]
            for r in range(rings - 1)
            for i in range(n)
        ]
        return kata.Geometry.polygons(t_pts, t_faces, 4, point_ids=np.arange(100, 100 + n * rings, dtype=np.uint64))

    for n, non_uniform_half in (
        (8, [0.22, 0.65, 1.85, 2.75]),
        (6, [0.30, 1.35, 2.65]),
    ):
        uniform_angles = [np.pi / n + 2.0 * np.pi * i / n for i in range(n)]
        non_uniform_angles = non_uniform_half + [2.0 * np.pi - a for a in reversed(non_uniform_half)]
        ring = [100 + 2 * n + i for i in range(n)]
        for angles in (uniform_angles, non_uniform_angles):
            tube = _make_type2_tube(angles)
            for rot in (0, 2):
                rotated_ring = ring[rot:] + ring[:rot]
                out_same, rep = topo.resample(
                    tube, vertices=rotated_ring, count=n, closed=True, all_quad=True, mirror=True
                )
                _assert_clean_mirrored_quad_resample(out_same, rep)


def test_patch_replace_bridge_all_quad_mirror_differing_counts() -> None:
    nx, ny = 7, 5
    pts = [[x - 3.0, y - 2.0, 0.0] for y in range(ny) for x in range(nx)]
    faces = [
        [y * nx + x, y * nx + x + 1, (y + 1) * nx + x + 1, (y + 1) * nx + x]
        for y in range(ny - 1)
        for x in range(nx - 1)
    ]
    grid = kata.Geometry.polygons(
        pts,
        faces,
        4,
        point_ids=np.arange(100, 100 + nx * ny, dtype=np.uint64),
        face_ids=np.arange(700, 700 + len(faces), dtype=np.uint64),
    )

    # SelfSymmetric Type 0 10->6 (4x1 centered hole across X=0 + 2x1 centered quad patch).
    mid_4x1 = [700 + 1 * (nx - 1) + c for c in (1, 2, 3, 4)]
    patch_2x1_mid = kata.Geometry.polygons(
        [
            [-1.0, -0.75, 0.0],
            [0.0, -0.75, 0.0],
            [1.0, -0.75, 0.0],
            [1.0, -0.25, 0.0],
            [0.0, -0.25, 0.0],
            [-1.0, -0.25, 0.0],
        ],
        [[0, 1, 4, 5], [1, 2, 3, 4]],
        4,
    )
    out_ss_10_6, rep = topo.patch_replace(
        grid, faces=mid_4x1, patch=patch_2x1_mid, mode="bridge", all_quad=True, mirror=True
    )
    _assert_clean_mirrored_quad_resample(out_ss_10_6, rep)

    # SelfSymmetric Type 2 8->4 and 6->4 (midline-straddling edges + 1x1 centered quad patch).
    nx6 = 6
    pts6 = [[x - 2.5, y - 2.0, 0.0] for y in range(ny) for x in range(nx6)]
    faces6 = [
        [y * nx6 + x, y * nx6 + x + 1, (y + 1) * nx6 + x + 1, (y + 1) * nx6 + x]
        for y in range(ny - 1)
        for x in range(nx6 - 1)
    ]
    grid6 = kata.Geometry.polygons(
        pts6,
        faces6,
        4,
        point_ids=np.arange(100, 100 + nx6 * ny, dtype=np.uint64),
        face_ids=np.arange(700, 700 + len(faces6), dtype=np.uint64),
    )
    mid_3x1 = [700 + 1 * (nx6 - 1) + c for c in (1, 2, 3)]
    rect_3x1 = kata.Geometry.polygons(
        [[-0.4, -0.75, 0.0], [0.4, -0.75, 0.0], [0.4, -0.25, 0.0], [-0.4, -0.25, 0.0]],
        [[0, 1, 2, 3]],
        4,
    )
    out_ss_8_4, rep = topo.patch_replace(
        grid6, faces=mid_3x1, patch=rect_3x1, mode="bridge", all_quad=True, mirror=True
    )
    _assert_clean_mirrored_quad_resample(out_ss_8_4, rep)

    mid_1x2 = [700 + 1 * (nx6 - 1) + 2, 700 + 2 * (nx6 - 1) + 2]
    rect_patch = kata.Geometry.polygons(
        [[-0.25, -0.4, 0.0], [0.25, -0.4, 0.0], [0.25, 0.4, 0.0], [-0.25, 0.4, 0.0]],
        [[0, 1, 2, 3]],
        4,
    )
    out_ss_6_4, rep = topo.patch_replace(
        grid6, faces=mid_1x2, patch=rect_patch, mode="bridge", all_quad=True, mirror=True
    )
    _assert_clean_mirrored_quad_resample(out_ss_6_4, rep)

    # Disjoint 4->6 (1x1 hole on +X replaced with 6-edge 2x1 quad patch).
    pos_1x1 = [700 + 1 * (nx - 1) + 4]
    patch_6 = kata.Geometry.polygons(
        [
            [1.2, -0.8, 0.0],
            [1.5, -0.8, 0.0],
            [1.8, -0.8, 0.0],
            [1.8, -0.2, 0.0],
            [1.5, -0.2, 0.0],
            [1.2, -0.2, 0.0],
        ],
        [[0, 1, 4, 5], [1, 2, 3, 4]],
        4,
    )
    out_dj_4_6, rep = topo.patch_replace(grid, faces=pos_1x1, patch=patch_6, mode="bridge", all_quad=True, mirror=True)
    _assert_clean_mirrored_quad_resample(out_dj_4_6, rep)

    # Disjoint 6->4 (2x1 hole on +X replaced with 4-edge 1x1 quad patch).
    pos_2x1 = [700 + 1 * (nx - 1) + 4, 700 + 2 * (nx - 1) + 4]
    patch_4 = kata.Geometry.polygons(
        [[1.25, -0.4, 0.0], [1.75, -0.4, 0.0], [1.75, 0.4, 0.0], [1.25, 0.4, 0.0]],
        [[0, 1, 2, 3]],
        4,
    )
    out_dj_6_4, rep = topo.patch_replace(grid, faces=pos_2x1, patch=patch_4, mode="bridge", all_quad=True, mirror=True)
    _assert_clean_mirrored_quad_resample(out_dj_6_4, rep)

    # Disjoint 8->4 (2x2 hole on +X replaced with 4-edge 1x1 quad patch, multi-layer transition).
    pos_2x2 = [
        700 + 1 * (nx - 1) + 3,
        700 + 1 * (nx - 1) + 4,
        700 + 2 * (nx - 1) + 3,
        700 + 2 * (nx - 1) + 4,
    ]
    patch_4_in_2x2 = kata.Geometry.polygons(
        [[0.75, -0.25, 0.0], [1.25, -0.25, 0.0], [1.25, 0.25, 0.0], [0.75, 0.25, 0.0]],
        [[0, 1, 2, 3]],
        4,
    )
    out_dj_8_4, rep = topo.patch_replace(
        grid, faces=pos_2x2, patch=patch_4_in_2x2, mode="bridge", all_quad=True, mirror=True
    )
    # The +X and -X 2x2 holes share corners on X=0, which naturally gain 2 bridge faces each (valence 6).
    _assert_clean_mirrored_quad_resample(out_dj_8_4, rep, max_valence=6)


def test_mirror_tolerance_snapping_and_overlap_consistency() -> None:
    nx, ny = 7, 5
    faces = [
        [y * nx + x, y * nx + x + 1, (y + 1) * nx + x + 1, (y + 1) * nx + x]
        for y in range(ny - 1)
        for x in range(nx - 1)
    ]

    # Small mesh (0.12m span) with 5e-5m asymmetry (> min(1e-4, 0.12 * 1e-5) = 1.2e-6) must be refused by stitch too.
    pts_small = [[(x - 3.0) * 0.02, (y - 2.0) * 0.02, 0.0] for y in range(ny) for x in range(nx)]
    pts_small[6][0] += 5e-5
    g_small = kata.Geometry.polygons(
        pts_small,
        faces,
        4,
        point_ids=np.arange(100, 100 + nx * ny, dtype=np.uint64),
        face_ids=np.arange(700, 700 + len(faces), dtype=np.uint64),
    )
    p_small = kata.Geometry.polygons(
        [[0.02, 0.0, 0.0], [0.04, 0.0, 0.0], [0.04, 0.02, 0.0], [0.02, 0.02, 0.0], [0.03, 0.01, 0.0]],
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        3,
    )
    with pytest.raises(ValueError, match="symmetric"):
        topo.patch_replace(g_small, faces=[716], patch=p_small, mode="stitch", mirror=True)

    # Within-tolerance jitter (2e-5m on 6.0m span) snaps to bit-exact 0.0 symmetry in subdivide_region(mirror=True).
    pts_jit = [[x - 3.0, y - 2.0, 0.0] for y in range(ny) for x in range(nx)]
    pts_jit[6][0] += 2e-5
    g_jit = kata.Geometry.polygons(
        pts_jit,
        faces,
        4,
        point_ids=np.arange(100, 100 + nx * ny, dtype=np.uint64),
        face_ids=np.arange(700, 700 + len(faces), dtype=np.uint64),
    )
    for mode in ("3x", "2x"):
        sub, rep = topo.subdivide_region(g_jit, ids=[716], levels=1, mode=mode, mirror=True)
        assert rep["after"]["valid"]
        _assert_exact_x_symmetry_with_faces(sub)

    # 3-column symmetric grid overlap reports clear mirror conflict wording.
    g4 = _centered_grid(4)
    col_p05 = [102, 106, 110, 114]
    with pytest.raises(ValueError, match="mirror=true: mirrored ring_remove conflict"):
        topo.ring_remove(g4, vertices=col_p05, mirror=True)
    with pytest.raises(ValueError, match="mirror=true: mirrored resample conflict"):
        topo.resample(g4, vertices=col_p05, count=6, all_quad=True, mirror=True)


def _sealed_lip_cage(*, jitter_m: float = 0.0, midline_drift_m: float = 0.0) -> kata.Geometry:
    """Two symmetric quad strips sharing mouth corners with coincident upper/lower rims on and off X=0."""
    # Upper outer row: 0..4; shared corners: 5, 6; coincident rim with scrambled -X ID order: 7..12; lower outer: 13..17
    pts = np.array(
        [
            [-0.02, 0.01, 0.0],  # 0: id 100
            [-0.01, 0.01, 0.0],  # 1: id 101
            [0.0, 0.01, 0.0],  # 2: id 102
            [0.01, 0.01, 0.0],  # 3: id 103
            [0.02, 0.01, 0.0],  # 4: id 104
            [-0.02, 0.0, 0.0],  # 5: id 105 (corner R)
            [0.02, 0.0, 0.0],  # 6: id 106 (corner L)
            [0.01, 0.0, 0.0],  # 7: id 107 (upper rim L, coincident with 10)
            [midline_drift_m, 0.0, 0.0],  # 8: id 108 (upper rim M, coincident with 11)
            [-0.01, 0.0, 0.0],  # 9: id 109 (lower rim R, coincident with 12; lower ID before upper!)
            [0.01, 0.0, jitter_m],  # 10: id 110 (lower rim L)
            [-midline_drift_m, 0.0, 0.0],  # 11: id 111 (lower rim M)
            [-0.01, 0.0, 0.0],  # 12: id 112 (upper rim R)
            [-0.02, -0.01, 0.0],  # 13: id 113
            [-0.01, -0.01, 0.0],  # 14: id 114
            [0.0, -0.01, 0.0],  # 15: id 115
            [0.01, -0.01, 0.0],  # 16: id 116
            [0.02, -0.01, 0.0],  # 17: id 117
            [-0.03, 0.01, 0.0],  # 18: id 118 (cheek R top)
            [-0.03, 0.0, 0.0],  # 19: id 119 (cheek R mid)
            [-0.03, -0.01, 0.0],  # 20: id 120 (cheek R bot)
            [0.03, 0.01, 0.0],  # 21: id 121 (cheek L top)
            [0.03, 0.0, 0.0],  # 22: id 122 (cheek L mid)
            [0.03, -0.01, 0.0],  # 23: id 123 (cheek L bot)
        ],
        dtype=np.float32,
    )
    faces = [
        [5, 12, 1, 0],
        [12, 8, 2, 1],
        [8, 7, 3, 2],
        [7, 6, 4, 3],
        [13, 14, 9, 5],
        [14, 15, 11, 9],
        [15, 16, 10, 11],
        [16, 17, 6, 10],
        [18, 19, 5, 0],
        [19, 20, 13, 5],
        [6, 22, 21, 4],
        [17, 23, 22, 6],
    ]
    return kata.Geometry.polygons(
        pts,
        faces,
        4,
        point_ids=np.arange(100, 100 + len(pts), dtype=np.uint64),
        face_ids=np.arange(700, 700 + len(faces), dtype=np.uint64),
    )


def test_crease_mirror_handles_coincident_sealed_lip_vertices_and_rejects_asymmetric() -> None:
    for jitter_m, midline_drift_m in ((0.0, 0.0), (1e-7, 0.0), (0.0, 1e-7)):
        cage = _sealed_lip_cage(jitter_m=jitter_m, midline_drift_m=midline_drift_m)

        # 1. Creasing a non-lip outer edge/corner on +X mirrors cleanly despite coincident lips.
        cr_outer, rep_outer = topo.crease(cage, sharpness=2.0, edges=[(103, 104)], vertices=[104], mirror=True)
        assert rep_outer["edges"] == 2
        assert rep_outer["vertices"] == 2
        creased_edges = {
            frozenset(map(int, cr_outer.point["id"][pair]))
            for pair, val in zip(cr_outer.edge["point"], cr_outer.edge["crease"], strict=True)
            if val > 0.0
        }
        assert creased_edges == {frozenset({103, 104}), frozenset({100, 101})}
        assert float(cr_outer.point["corner_sharpness"][4]) == 2.0
        assert float(cr_outer.point["corner_sharpness"][0]) == 2.0

        # 2. Creasing a coincident upper-lip edge/vertex on +X mirrors to upper-lip -X (112), not lower (109).
        cr_lip, rep_lip = topo.crease(cage, sharpness=1.5, edges=[(108, 107)], vertices=[107], mirror=True)
        assert rep_lip["edges"] == 2
        assert rep_lip["vertices"] == 2
        lip_creased = {
            frozenset(map(int, cr_lip.point["id"][pair]))
            for pair, val in zip(cr_lip.edge["point"], cr_lip.edge["crease"], strict=True)
            if val > 0.0
        }
        assert lip_creased == {frozenset({108, 107}), frozenset({108, 112})}
        assert float(cr_lip.point["corner_sharpness"][7]) == 1.5
        assert float(cr_lip.point["corner_sharpness"][12]) == 1.5
        assert float(cr_lip.point["corner_sharpness"][9]) == 0.0
        assert float(cr_lip.point["corner_sharpness"][10]) == 0.0

    # Truly asymmetric cage must still be refused under mirror=True.
    asym = _sealed_lip_cage()
    pos = asym.point["position"].copy()
    pos[4, 0] += 0.002
    asym = asym.replace(point={"position": pos})
    with pytest.raises(ValueError, match="symmetric"):
        topo.crease(asym, sharpness=1.0, edges=[(103, 104)], mirror=True)


def _two_plates(x: float, bottom: float, top: float, lift: float = 0) -> kata.Geometry:
    base = [[-1, -1, 0], [1, -1, lift], [1, 1, 0], [-1, 1, 0]]
    fin = [[x, -0.08, bottom], [x, 0.11, bottom], [x, 0.11, top], [x, -0.08, top]]
    return kata.Geometry.polygons(base + fin, np.arange(8), 4, face_ids=[101, 2**63 + 1])


def test_cage_topology_separates_cage_and_limit_crossings() -> None:
    for cage, on_cage in ((_two_plates(0.97, -0.4, 0.4), True), (_two_plates(0.037, 0.15, 0.35, 1), False)):
        old = topo.cage_topology(cage)
        assert "surface" not in old
        report = topo.cage_topology(cage, level=2)
        view, _ = surface.subd_evaluate(cage, level=2)
        fine = report["surface"]
        assert report == topo.cage_topology(cage, view)
        assert bool(report["crossing"]) is on_cage
        assert bool(fine["crossing"]) is not on_cage
        for geometry, found in ((cage, report), (view, fine)):
            assert found["valid"]
            assert found["nonconvex_face_ids"] == topo.cage_topology(geometry)["nonconvex_face_ids"]
            for kind, pairs in mesh.intersecting_faces(geometry).items():
                assert found[kind] == pairs.tolist()
        for a, b in fine["crossing"]:
            assert {fine["cage_face_ids"][a], fine["cage_face_ids"][b]} == {101, 2**63 + 1}


def test_cage_topology_distinguishes_contact_and_inherited_defects() -> None:
    before = _two_plates(0.037, -1e-9, 0.2)
    pair = [[101, 2**63 + 1]]
    same = topo.cage_topology(before, start=before, level=1)
    assert same["crossing"] == []
    assert same["touching"] == same["changes"]["touching"]["inherited"] == pair
    after = _two_plates(0.037, -0.2, 0.2)
    result = topo.cage_topology(after, start=before, level=1)
    assert result["changes"]["touching"]["resolved"] == pair
    assert result["changes"]["crossing"]["introduced"] == pair
    assert result["surface"]["changes"]["touching"]["introduced"] == result["surface"]["touching"]
    np.testing.assert_array_equal(before.point["position"], _two_plates(0.037, -1e-9, 0.2).point["position"])
    concave = kata.Geometry.polygons([[0, 0, 0], [2, 0, 0], [0.5, 0.5, 0], [0, 2, 0]], range(4), 4, face_ids=[88])
    held = topo.cage_topology(concave, start=concave, level=2)
    assert held["changes"]["nonconvex_face_ids"]["inherited"] == [88]
    fine = held["surface"]
    assert fine["changes"]["nonconvex_face_ids"]["inherited"] == sorted(fine["nonconvex_face_ids"])
    assert set(fine["cage_face_ids"].values()) == {88}
    with pytest.raises(ValueError, match="level"):
        topo.cage_topology(before, level=0)


def test_cage_topology_maps_mixed_face_sizes_and_rejects_an_unrelated_view() -> None:
    plates = _two_plates(0.037, 0.15, 0.35, 1)
    triangle = [[0, 0, -2], [1, 0, -2], [0, 1, -2]]
    cage = kata.Geometry.polygons(
        np.vstack([triangle, plates.point["position"]]), np.arange(11), [3, 4, 4], face_ids=[10, 20, 30]
    )
    view, _ = surface.subd_evaluate(cage, level=2)
    fine = topo.cage_topology(cage, view)["surface"]
    assert fine["level"] == 2
    assert fine["crossing"]
    ids = view.face["id"].tolist()
    for a, b in fine["crossing"]:
        assert {fine["cage_face_ids"][a], fine["cage_face_ids"][b]} == {20, 30}
        for child in (a, b):
            assert fine["cage_face_ids"][child] == (20 if ids.index(child) < 28 else 30)
    with pytest.raises(ValueError, match="surface"):
        topo.cage_topology(cage, _grid(4))
    moved = cage.replace(point={"position": cage.point["position"] + [0, 0, 1]})
    with pytest.raises(ValueError, match="surface"):
        topo.cage_topology(moved, view)
    with pytest.raises(ValueError, match="surface"):
        topo.cage_topology(cage, view.replace(face={"id": view.face["id"][::-1]}))
    with pytest.raises(ValueError, match="level"):
        topo.cage_topology(cage, view, level=2)


def test_crease_named_strengths_share_an_edit() -> None:
    g, _ = mesh.tag_region(_grid(3), "hem", line=[100, 101, 102])
    g, _ = mesh.tag_region(g, "corner", line=[101, 102, 105])
    one, _ = topo.crease(g, edges="hem", sharpness=0.75)
    expected, _ = topo.crease(one, edges="corner", sharpness=3)
    folded, r = topo.crease(g, sharpness={"corner": 3, "hem": 0.75})
    np.testing.assert_array_equal(folded.edge["crease"], expected.edge["crease"])
    assert r["edges"] == 3
    with pytest.raises(ValueError, match="sharpness"):
        topo.crease(g, sharpness={"hem": 4})
    with pytest.raises(ValueError, match="mapping"):
        topo.crease(g, sharpness={"hem": 0}, vertices=[104])
