from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import humanoid
from tests.legacy.test_polygons import fan
from tests.legacy.test_subd import grid


def tube(n: int = 8) -> kata.Part:
    t = np.arange(n) * (2 * np.pi / n)
    rows = [[[np.cos(a), np.sin(a), z] for a in t] for z in range(5)]
    return kata.subd_cage(rows, closed=True)


def assert_replays(part: kata.Part) -> None:
    ch = kata.Character().with_part("patch", part)
    rows = kata.recipe(ch, "patch")["steps"]
    edit = kata.revise(ch, "patch", rows[-1]["step"])
    rebuilt = edit.receipt["replay"]["rebuilt"]
    assert rebuilt
    assert rebuilt == ["patch:" + row["step"] for row in rows[-len(rebuilt) :]]
    assert not kata.diff(edit, ch).changed


def test_strip_carries_seam_skin_morph_region_and_crease(tmp_path: Path) -> None:
    points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0]]
    faces = [[0, 1, 2, 3], [4, 5, 6, 7]]
    joints = [[v[1], 0, 0, 0] for v in points]
    base = kata.Part(
        points,
        fan(faces),
        polygon_sizes=[4, 4],
        point_ids=[10, 11, 12, 13, 11, 14, 15, 12],
        uvs=[[v[0] - int(i >= 4), v[1]] for i, v in enumerate(points)],
        joints=joints,
        weights=[[1, 0, 0, 0]] * 8,
        morphs={"lift": kata.Morph(np.array(points) * 2)},
        regions={"left": [0, 1]},
        landmarks={"origin": (0, (1, 0, 0))},
        attributes={"material": {"values": np.array([[4], [5]], np.int32), "level": "face"}},
    )
    p, _ = kata.crease(base, {"edges": [[1, 2]], "sharpness": 1.5})
    edit = {"edge": [1, 2], "fraction": 0.25}
    q, r = kata.ring_insert(p, edit)
    assert r["after"]["points"] == 9
    assert len(q.positions) == 12
    assert len(q.regions["left"]) == 4
    assert q.attributes["material"].ravel().tolist() == [4, 4, 5, 5]
    assert len(q.attribute_specs["crease"]["edges"]) == 2
    assert np.array_equal(q.point_ids[:8], p.point_ids)
    mid = np.flatnonzero((q.positions[:, 0] == 1) & (q.positions[:, 1] == 0.25))
    assert len(mid) == 2
    assert len(set(q.point_ids[mid])) == 1
    assert q.uvs is not None
    assert q.weights is not None
    np.testing.assert_allclose(sorted(q.uvs[mid, 0]), [0, 1])
    np.testing.assert_allclose(q.weights[mid, :2], [[0.75, 0.25]] * 2)
    np.testing.assert_allclose(q.morphs["lift"].positions, q.positions * 2)
    assert "origin" in q.landmarks
    steps = kata.recipe(humanoid().with_part("patch", q), "patch")["steps"]
    assert [step["op"] for step in steps][-2:] == ["crease@1", "ring_insert@1"]
    assert steps[-1]["params"] == {"edit": edit}
    changed, _ = kata.ring_insert(p, edit | {"fraction": 0.6})
    assert np.array_equal(q.point_ids, changed.point_ids)
    assert np.array_equal(q.face_ids, changed.face_ids)
    path = tmp_path / "edit.glb"
    humanoid().with_part("patch", q).save(path)
    loaded = kata.load(path)[0]
    reread = loaded.part("patch")
    revised = kata.revise(loaded, "patch", steps[-2]["step"], {"edit": {"sharpness": 0.75}})
    assert revised.receipt["replay"]["rebuilt"] == ["patch:" + s["step"] for s in steps[-2:]]
    np.testing.assert_array_equal(revised.part("patch").attributes["crease"], [[0.75], [0.75]])
    np.testing.assert_array_equal(revised.part("patch").uvs, q.uvs)
    assert np.array_equal(reread.point_ids, q.point_ids)
    assert np.array_equal(reread.face_ids, q.face_ids)
    with pytest.raises(ValueError, match="UV seam"):
        kata.resample(p, {"vertices": [1, 2], "closed": False, "count": 3})


def test_landmark_can_cross_a_new_fan_diagonal() -> None:
    p = grid(2).replace(landmarks={"inside": (0, (0.45, 0.2, 0.35))})
    q, _ = kata.ring_insert(p, {"edge": [0, 1], "fraction": 0.5})
    face, bary = q.landmarks["inside"]
    np.testing.assert_allclose(np.asarray(bary) @ q.positions[q.indices[face]], [0.0011, 0.0007, 0], atol=1e-9)


def test_insert_remove_resample_and_roll() -> None:
    p = tube()
    q, r = kata.ring_insert(p, {"edge": [8, 16], "fraction": 0.4})
    row = [e[1] for e in r["splits"]]
    assert len(row) == 8
    assert r["after"]["loops"][0]["clean_rings"] == 4
    removed, d = kata.ring_remove(q, {"vertices": row, "closed": True})
    assert np.array_equal(removed.positions, p.positions)
    assert np.array_equal(removed.point_ids, p.point_ids)
    assert all(d["remap"][v] is None for v in row)
    denser, d = kata.ring_resample(p, {"vertices": list(range(8)), "count": 10})
    assert sorted(x["open_loop_verts"] for x in d["after"]["loops"]) == [8, 10]
    assert len(denser.positions) == 42
    smaller, _ = kata.ring_resample(p, {"vertices": list(range(8, 16)), "count": 6})
    assert len(smaller.positions) == 38
    open_row, _ = kata.resample(grid(), {"vertices": list(range(5, 10)), "closed": False, "count": 7})
    assert len(open_row.positions) == 27
    rolled, d = kata.roll_in(
        p, {"vertices": list(range(8)), "offsets": [[[0, 0, -0.5]], [[0, 0, -1]]], "region": "wall"}
    )
    assert d["after"]["points"] == 56
    assert len(rolled.regions["wall"]) == 32
    assert np.array_equal(rolled.point_ids[:40], p.point_ids)
    assert len(set(rolled.point_ids)) == 56
    assert d["after"]["fan_verts"] == 0
    for part in [removed, denser, smaller, open_row, rolled]:
        assert_replays(part)
    kata.subd_evaluate(rolled, 1)


def test_terminating_cuts_rotation_and_pole_transport() -> None:
    p = grid(7)
    dense, r = kata.densify(p, {"edges": [[2, 3]], "stops": [26]})
    assert r["after"]["valence_set"] == [3, 4, 5]
    assert len(r["after"]["pole_sites"]) == 4
    assert np.all(dense.polygon_sizes == 4)
    rotated, d = kata.reroute(p, {"edge": [23, 24], "to": 16})
    assert 16 in d["new_edge"]
    assert len(d["after"]["pole_sites"]) == 4
    other, _ = kata.reroute(p, {"edge": [23, 24], "to": 17})
    for part in [rotated, other]:
        a, b, c = part.positions[part.indices].transpose(1, 0, 2)
        assert np.all(np.cross(b - a, c - a)[:, 2] > 0)
    moved, r = kata.pole_move(rotated, {"pole": 16, "toward": 9})
    poles = {s["vertex"]: s["valence"] for s in r["after"]["pole_sites"]}
    assert 16 not in poles
    assert poles[9] == 5
    assert np.array_equal(moved.point_ids, p.point_ids)
    tri = kata.Part([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    _, d = kata.reroute(tri, {"edge": [0, 2], "to": 1})
    assert d["new_edge"] == [1, 3]
    for part in [dense, rotated, moved]:
        assert_replays(part)


def test_inset_patch_preserves_cut_and_interpolates_fields() -> None:
    p = grid(7)
    p = p.replace(morphs={"shape": kata.Morph(p.positions)})
    pts = np.array([[2.4, 2.4, 0], [3.6, 2.4, 0], [3.6, 3.6, 0], [2.4, 3.6, 0]]) * 0.002
    q, r = kata.patch_replace(p, {"polygons": [14, 15, 20, 21], "positions": pts.tolist(), "faces": [[0, 1, 2, 3]]})
    assert r["remap"][24] is None
    assert len(q.positions) == 52
    assert len(r["after"]["loops"]) == 1
    assert r["after"]["loops"][0]["point_ids"] == r["before"]["loops"][0]["point_ids"]
    assert np.array_equal(p.point_ids[:24], q.point_ids[:24])
    np.testing.assert_allclose(q.morphs["shape"].positions, q.positions, atol=1e-8)
    assert len(set(q.face_ids)) == len(q.face_ids)
    assert_replays(q)
    kata.subd_evaluate(q, 1)


def test_fractional_crease_changes_limit_and_jacobian_consistently() -> None:
    p = grid()
    xyz = p.positions.copy()
    xyz[10:15, 2] = 0.005
    p = p.replace(positions=xyz, morphs={"test": kata.Morph(xyz)})
    edges = [[i, i + 1] for i in range(10, 14)]

    def sharp(value: float) -> kata.Part:
        return kata.crease(p, {"edges": edges, "vertices": [10], "sharpness": value})[0]

    full = sharp(2.5)
    one, j = kata.subd_evaluate(full, 1, derivatives=True)
    three, _ = kata.subd_evaluate(full, 3)
    np.testing.assert_allclose(one.positions, three.positions[: len(one.positions)], atol=1e-9)
    np.testing.assert_allclose(one.positions, one.morphs["test"].positions, atol=1e-8)
    assert one.recipe == []
    assert "crease" not in one.attributes
    assert "jacobian" in j

    def peak(value: float) -> float:
        return float(kata.subd_evaluate(sharp(value), 1)[0].positions[12, 2])

    assert peak(0) < peak(0.5) < peak(1) < peak(2.5)
    clear, _ = kata.crease(full, {"edges": edges, "vertices": [10], "sharpness": 0})
    assert not clear.attributes


def test_smoothing_protects_limit_chain_and_unselected_points() -> None:
    p = grid(9)
    x = p.positions.copy()
    x[36:45, 2] = 0.002
    x[20, 2] = 0.0008
    p = p.replace(positions=x)
    q, d = kata.subd_fair(
        p,
        {
            "vertices": list(range(9, 36)),
            "keep": [list(range(36, 45))],
            "fair": 0.2,
            "hinge": 0.04,
            "max_move_m": 0.0004,
        },
    )
    assert_replays(q)
    assert d["structure_drift_m"] == 0
    assert d["max_move_m"] <= 0.000401
    assert d["strip_energy_m2"][1] < d["strip_energy_m2"][0]
    assert q.positions[20, 2] < x[20, 2]
    assert np.array_equal(x[36:], q.positions[36:])
    assert np.array_equal(q.face_ids, p.face_ids)
    assert d["crossings"]["surface"]["count"] == 0


def test_adaptive_fit_tests_layer_coverage_and_release() -> None:
    p = grid(3).replace(regions={"base": list(range(8))})
    layer = {"polygons": list(range(4)), "offset": [0, 0, 0.001], "region": "extra"}
    pair, d = kata.surface_layer(p, layer)
    assert len(set(pair.point_ids)) == 18
    assert np.array_equal(pair.face_ids[:4], p.face_ids)
    assert d["copies"][0] == [0, 9]
    assert set(pair.regions["base"]).isdisjoint(pair.regions["extra"])
    triple, _ = kata.surface_layer(pair, layer | {"region": "third", "offset": [0, 0, 0.002]})
    assert len(set(triple.point_ids)) == 27
    target, _ = kata.subd_evaluate(pair, 2)
    settings = {"fixed": list(range(9)), "coverage": {"samples": 256}, "stages": [{"level": 2, "iterations": 3}]}
    trials = {
        "layer": {
            "edits": [{"surface_layer": layer}],
            "settings": {"separate": {"region": "extra", "clearance_m": 0.0001, "passes": 2}},
        },
        "release": {"release": [4]},
        "ring": {"edits": [{"ring_insert": {"edge": [0, 1], "fraction": 0.5}}]},
    }
    best, r = kata.subd_adapt(p, target, settings, trials)
    assert r["selected"] == "layer"
    assert len(best.positions) == 18
    assert r["trials"]["layer"]["gain"] > 0
    assert r["trials"]["layer"]["after"]["coverage"]["p99_m"] < 1e-7
    assert best.recipe
    assert "target" not in str(best.recipe)
    lifted = p.replace(positions=p.positions + np.array([0, 0, 0.001]))
    best, r = kata.subd_adapt(p, lifted, settings, {"release": {"release": list(range(9))}})
    assert r["selected"] == "release"
    assert best.positions[4, 2] > 0.0009
    assert_replays(best)


def test_invalid_edits_report_errors() -> None:
    p = grid()
    with pytest.raises(ValueError, match="missing cage edge"):
        kata.ring_insert(p, {"edge": [0, 6], "fraction": 0.5})
    with pytest.raises(ValueError, match="boundary"):
        kata.roll_in(p, {"vertices": [6, 7, 12, 11], "offsets": [[[0, 0, -0.1]]]})
    with pytest.raises(ValueError, match="sharpness"):
        kata.crease(p, {"edges": [[0, 1]], "sharpness": -1})
    with pytest.raises(ValueError, match="missing edge"):
        kata.subd_fair(p, {"vertices": [1], "keep": [[0, 6]], "fair": 0.2, "hinge": 0, "max_move_m": 0.001})


def test_row_through_triangles_and_located_quad_transitions() -> None:
    plane = grid()
    tris = kata.Part(plane.positions, plane.indices)
    p, d = kata.resample(tris, {"vertices": list(range(5, 10)), "closed": False, "count": 7})
    np.testing.assert_allclose(p.positions[d["row"], 0], np.linspace(0, 0.008, 7), atol=1e-9)
    assert d["after"]["points"] == 27
    for count in [6, 10]:
        for edge in range(min(8, count)):
            p, d = kata.ring_resample(tube(), {"vertices": list(range(8, 16)), "count": count, "transition": edge})
            assert len(d["row"]) == count
            assert np.all(p.polygon_sizes == 4)
            assert d["after"]["valence_set"] == [3, 4, 5]
            a, b, c = p.positions[p.indices].transpose(1, 0, 2)
            assert np.all((np.cross(b - a, c - a)[:, :2] * a[:, :2]).sum(axis=1) > 0)


def test_revise_replays_fairing_and_preserves_hand_edits(tmp_path: Path) -> None:
    base = tube()
    cage, report = kata.ring_insert(base, {"edge": [8, 16], "fraction": 0.4})
    row = [e[1] for e in report["splits"]]
    settings = {"vertices": list(range(40)), "keep": [row + row[:1]], "fair": 0.1, "hinge": 0.02, "max_move_m": 0.01}
    fair, _ = kata.subd_fair(cage, settings, level=1)
    xyz = fair.positions.copy()
    xyz[row[0], 2] += 0.1
    ch = kata.Character().with_part("patch", fair.replace(positions=xyz))
    path = tmp_path / "fair.glb"
    ch.save(path)
    loaded, _ = kata.load(path)
    steps = kata.recipe(loaded, "patch")["steps"]
    assert [s["op"] for s in steps] == ["subd_cage@1", "ring_insert@1", "subd_fair@1", "edit@1"]
    change = {"edit": {"fraction": 0.6}}
    preview = kata.revise(loaded, "patch", "ring_insert#1", change, dry_run="exact")
    assert not kata.diff(loaded, preview).changed
    edit = kata.revise(loaded, "patch", "ring_insert#1", change)
    assert preview.receipt["diff"] == edit.receipt["diff"]
    assert edit.receipt["replay"]["notes"]["patch:edit#3"]["applied"] == 1
    assert edit.receipt["replay"]["notes"]["patch:subd_fair#2"]["structure_drift_m"] == 0
    assert edit.part("patch").positions[row[0], 2] == pytest.approx(1.7)
    frozen = kata.revise(loaded, "patch", "subd_fair#2", freeze=True)
    held = kata.revise(frozen, "patch", "ring_insert#1", change)
    assert held.receipt["replay"]["masked"] == {"patch:subd_fair#2": ["patch:ring_insert#1"]}
    np.testing.assert_array_equal(held.part("patch").positions, xyz)


def test_adaptive_replay_carries_winning_offsets_without_a_target(tmp_path: Path) -> None:
    cage = grid(3)
    pair = {"polygons": list(range(4)), "offset": [0, 0, 0.001], "region": "extra"}
    target, _ = kata.surface_layer(cage, pair)
    target, _ = kata.subd_evaluate(target, 1)
    trial = {"surface_layer": pair | {"offset": [0, 0, 0.0008]}}
    settings = {"fixed": list(range(9)), "coverage": {"samples": 256}, "stages": [{"level": 1}]}
    best, result = kata.subd_adapt(cage, target, settings, {"two": {"edits": [trial]}})
    assert result["selected"] == "two"
    path = tmp_path / "two.glb"
    kata.Character().with_part("patch", best).save(path)
    ch, _ = kata.load(path)
    steps = kata.recipe(ch, "patch")["steps"]
    assert [s["op"] for s in steps][-2:] == ["surface_layer@1", "subd_adapt@1"]
    assert steps[-1]["stash"]["points"] == 9
    assert not steps[-1]["reads"]
    replay = kata.revise(ch, "patch", steps[-2]["step"])
    assert not kata.diff(ch, replay).changed
    assert kata.subd_evaluate(replay.part("patch"))[1]["level"] == 1
    revised = kata.revise(ch, "patch", steps[-2]["step"], {"edit": {"offset": [0, 0, 0.0012]}})
    np.testing.assert_allclose(revised.part("patch").positions[9:, 2], best.positions[9:, 2] + 0.0004, atol=1e-9)
