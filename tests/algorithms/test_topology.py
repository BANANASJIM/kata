from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

import kata
from kata.algorithms import source, surface
from kata.algorithms import topology as topo


def _grid(n: int = 7) -> kata.Geometry:
    points = [[i % n, i // n, 0] for i in range(n * n)]
    faces = [[i, i + 1, i + n + 1, i + n] for i in range(n * (n - 1)) if i % n != n - 1]
    return kata.Geometry.polygons(
        points, faces, 4, point_ids=np.arange(len(points)) + 100, face_ids=np.arange(len(faces)) + 700
    )


def _tube() -> kata.Geometry:
    angles = np.arange(8) * np.pi / 4
    points = [[np.cos(a), np.sin(a), z] for z in range(5) for a in angles]
    faces = [[i, j, j + 8, i + 8] for i in range(32) for j in [i + 1 if i % 8 < 7 else i - 7]]
    return kata.Geometry.polygons(points, faces, 4, point_ids=np.arange(40) + 100, face_ids=np.arange(32) + 700)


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


def test_uv_seam_is_split_but_cannot_be_dissolved_or_resampled() -> None:
    g = _grid(3).replace(corner={"uv": np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (4, 1))})
    q, _ = topo.ring_insert(g, edge=(101, 104), fraction=0.25)
    mid = np.flatnonzero(np.all(q.point["position"] == [1, 0.25, 0], axis=1))
    assert len(mid) == 1
    uv = q.corner["uv"][q.corner["point"] == mid[0]]
    np.testing.assert_allclose(np.unique(uv, axis=0), [[0, 0.25], [1, 0.25]])
    with pytest.raises(ValueError, match="UV seam"):
        topo.resample(g, vertices=[101, 104], count=3)
    with pytest.raises(ValueError, match="UV seam"):
        topo.ring_remove(g, vertices=[101, 104])
    with pytest.raises(ValueError, match="UV seam"):
        topo.reroute(g, edge=(101, 104), to=100)


def test_patch_rejects_an_internal_uv_seam() -> None:
    g = _grid(3).replace(corner={"uv": np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (4, 1))})
    patch = kata.Geometry.polygons([[0.5, 0.25, 0], [1.5, 0.25, 0], [1.5, 0.75, 0], [0.5, 0.75, 0]], range(4), 4)
    with pytest.raises(ValueError, match="UV seam"):
        topo.patch_replace(g, faces=[700, 701], patch=patch)


def test_resample_rejects_a_vertical_uv_seam_across_a_horizontal_row() -> None:
    g = _grid(3)
    uv = g.point["position"][g.corner["point"], :2].copy()
    uv.reshape(4, 4, 2)[1::2, :, 0] -= 1
    with pytest.raises(ValueError, match="UV seam"):
        topo.resample(g.replace(corner={"uv": uv}), vertices=[103, 104, 105], count=5)


def test_resample_rejects_a_seam_on_a_fan_spoke() -> None:
    g = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 0]], [[0, 1, 3], [1, 4, 3], [1, 2, 4]]
    )
    uv = g.point["position"][g.corner["point"], :2].copy()
    uv[:3, 0] += 1
    with pytest.raises(ValueError, match="UV seam"):
        topo.resample(g.replace(corner={"uv": uv}), vertices=[0, 1, 2], count=4)


def test_resample_rejects_a_seam_at_loop_closure() -> None:
    g = _tube()
    uv = np.array([[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(8)])
    with pytest.raises(ValueError, match="UV seam"):
        topo.resample(
            g.replace(corner={"uv": np.tile(uv.reshape(-1, 2), (4, 1))}),
            vertices=range(100, 108),
            count=10,
            closed=True,
        )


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


def test_curve_bind_validation_and_uv_seam_refusals() -> None:
    g = _grid(3)
    line = {"order": ["a", "b"], "controls": {"a": [1.0, 0.0, 0.0], "b": [1.0, 1.0, 0.0]}, "linear": True}
    seamed = g.replace(corner={"uv": np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (4, 1))})
    for divisions in (1, 2):
        with pytest.raises(ValueError, match="UV seam"):
            topo.curve_bind(seamed, vertices=[101, 104], curve=line, divisions=divisions)
    uv = g.point["position"][g.corner["point"], :2].copy()
    uv.reshape(4, 4, 2)[1::2, :, 0] -= 1
    horizontal = {"order": ["a", "b"], "controls": {"a": [0.0, 1.0, 0.0], "b": [2.0, 1.0, 0.0]}, "linear": True}
    with pytest.raises(ValueError, match="UV seam"):
        topo.curve_bind(g.replace(corner={"uv": uv}), vertices=[103, 104, 105], curve=horizontal, divisions=2)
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
