from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from kata.kernels import native
from tests.legacy.test_polygons import cage, fan


def grid(n: int = 5) -> kata.Part:
    positions = [[i * 0.002, j * 0.002, 0.0] for j in range(n) for i in range(n)]
    faces = [[i, i + 1, i + n + 1, i + n] for i in range(n * (n - 1)) if i % n != n - 1]
    return kata.Part(positions, fan(faces), polygon_sizes=[4] * len(faces))


def test_limit_jacobian_handles_uv_seams_mixed_polygons_and_morphs() -> None:
    part = cage()
    view, info = kata.subd_evaluate(part, 2, derivatives=True)
    assert len(view.face_ids) == (4 * 4 + 6) * 4
    assert len(view.regions["strip"]) == 6 * 4 * 2
    assert info["columns"][-3:] == [2, 6, 10]
    seam = np.flatnonzero(view.point_ids == part.point_ids[2])
    assert view.uvs is not None
    assert part.uvs is not None
    np.testing.assert_allclose(np.sort(view.uvs[seam, 0]), np.sort(part.uvs[[2, 12], 0]))
    assert np.all(np.array(info["samples"])[seam] == 2)
    assert "corner" in view.landmarks
    assert np.array_equal(view.point_ids[:12], part.point_ids[:12])
    assert len(np.unique(view.face_ids)) == len(view.face_ids)
    jac = info["jacobian"]
    matrix = np.zeros((len(view.positions), 12))
    matrix[np.arange(len(matrix)).repeat(np.diff(jac["offsets"])), jac["indices"]] = jac["weights"]
    np.testing.assert_allclose(matrix.sum(1), 1, atol=1e-12)
    np.testing.assert_allclose(matrix @ part.positions[:12], view.positions, atol=1e-7)
    np.testing.assert_allclose(matrix @ part.morphs["lift"].positions[:12], view.morphs["lift"].positions, atol=1e-7)
    direction = np.random.default_rng(82).standard_normal((12, 3))

    def evaluate(step: float) -> kata.Part:
        return kata.subd_evaluate(part.replace(positions=part.positions + step * direction[info["columns"]]), 2)[0]

    plus, minus = evaluate(0.01), evaluate(-0.01)
    assert np.array_equal(plus.point_ids, view.point_ids)
    assert np.array_equal(plus.face_ids, view.face_ids)
    np.testing.assert_allclose((plus.positions - minus.positions) / 0.02, matrix @ direction, atol=7e-6)


def test_dyadic_samples_are_limit_points() -> None:
    base = grid()
    p = base.positions.copy()
    p[12, 2] = 0.009
    part = base.replace(positions=p)
    one, _ = kata.subd_evaluate(part, 1)
    two, _ = kata.subd_evaluate(part, 2)
    assert one.positions[12, 2] == pytest.approx(0.004)
    np.testing.assert_allclose(one.positions[0], [0.002 / 6, 0.002 / 6, 0], atol=1e-9)
    np.testing.assert_allclose(two.positions[: len(one.positions)], one.positions, atol=1e-9)
    assert np.array_equal(two.point_ids[: len(one.positions)], one.point_ids)


def test_fit_keeps_cage_constraints_without_the_external_target_or_guides(tmp_path: Path) -> None:
    part = grid().replace(regions={"eye.L.lid": [10, 11]})
    p = part.positions.copy()
    p[:, 2] = p[:, 0] / 4
    target = part.replace(positions=p, recipe=[{"op": "private", "params": {}}])
    settings = {
        "fixed": [0, 5],
        "slides": [{"vertices": [24], "direction": [0, 0, 1]}, {"vertices": [12], "normal": [1, 0, 0]}],
        "curves": {"ridge": {"vertices": [10, 11, 12, 13, 14], "points": [[0, 0.004, 0], [0.008, 0.004, 0.002]]}},
        "stages": [{"level": 1, "bend": 0.1}, {"level": 3, "stretch": 0.0001}],
    }
    new, fit = kata.subd_fit(part, target, settings)
    assert len(fit["history"]) == 2
    assert fit["crossings"]["surface"]["count"] == fit["crossings"]["cage"]["count"] == 0
    assert fit["after"]["curves"]["ridge"]["max_m"] < 0.00001
    assert fit["after"]["regions"]["eye.L.lid"]["p95_m"] < 0.00001
    assert np.array_equal(new.positions[[0, 5]], part.positions[[0, 5]])
    assert np.array_equal(new.positions[24, :2], part.positions[24, :2])
    assert new.positions[12, 0] == part.positions[12, 0]
    assert new.positions[24, 2] > 0.001
    assert np.array_equal(new.face_ids, part.face_ids)
    assert np.array_equal(new.point_ids, part.point_ids)
    assert new.recipe[:-1] == part.recipe
    step = new.recipe[-1]
    assert step["op"] == "subd_fit"
    assert step["params"] == {"level": 3}
    rules = step["stash"]["constraints"]
    assert rules["curves"] == {"ridge": sorted(map(int, part.point_ids[10:15]))}
    assert set(rules["groups"]) == {"fixed", "slides.0", "slides.1"}
    assert "private" not in str(new.recipe)
    assert fit["constraints"]["satisfied"]
    path = tmp_path / "cage.glb"
    kata.Character().with_part("skin", new).save(path)
    loaded = kata.load(path)[0].part("skin")
    assert len(loaded.positions) == len(part.positions)
    assert loaded.recipe[-1]["stash"]["constraints"] == rules
    assert kata.subd_evaluate(loaded)[1]["level"] == 3
    edited = loaded.replace(positions=loaded.positions + 0.01)
    assert kata.subd_evaluate(edited)[1]["level"] == 3
    assert edited.attribute_specs["subd_level"]["level"] == "part"
    repeat = kata.subd_measure(loaded, target, settings)
    assert repeat["regions"] == fit["after"]["regions"]


def test_named_target_selects_the_right_sheet_and_reports_blocked_controls() -> None:
    part = grid(2).replace(regions={"brow": [0]})
    target = kata.Part(
        np.concatenate([part.positions, part.positions + np.array([0, 0, 0.001])]),
        np.concatenate([part.indices, part.indices + 4]),
        regions={"outer": [2, 3]},
    )
    opts = {"regions": {"brow": {"target": "outer"}}, "maps": True}
    fitted, result = kata.subd_fit(part, target, opts)
    np.testing.assert_allclose(fitted.positions[:, 2], 0.001, atol=1e-7)
    assert result["before"]["regions"]["brow"]["over"] == 25
    assert len(result["after"]["map"]) == 25
    audit = kata.subd_measure(part, target, {**opts, "fixed": list(range(4))})
    worst = audit["regions"]["brow"]["worst"]
    assert worst["movable_fraction"] == 0
    assert worst["location"]["face_id"] == int(part.face_ids[0])
    assert set(worst["point_ids"]) <= set(part.point_ids.tolist())


@pytest.mark.parametrize("name", ["eye.L", "lids", "nose", "mouth", "top_lip", "brows", "ear.R", "upperLip", "noseTip"])
def test_features_get_tighter_tolerances(name: str) -> None:
    part = grid().replace(regions={name: [0]})
    plain = kata.subd_measure(part, part)["regions"]
    assert plain[name]["tolerance_m"] == plain["unmarked"]["tolerance_m"]
    regions = kata.subd_measure(part, part, {"feature_regions": [name]})["regions"]
    assert regions[name]["tolerance_m"] < regions["unmarked"]["tolerance_m"]


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"fixed": [99]}, "vertex 99"),
        ({"curves": {"crease": {"vertices": [0, 6], "points": [[0, 0, 0], [1, 1, 0]]}}}, "missing edge"),
        ({"stages": [{"level": 0}]}, "level"),
        ({"regions": {"nose": {}}}, "no cage region"),
        ({"slides": [{"vertices": [0], "direction": [0, 0, 0]}]}, "nonzero"),
    ],
)
def test_invalid_constraints(settings: dict[str, Any], error: str) -> None:
    with pytest.raises(kata.KataError, match=error):
        kata.subd_fit(grid(), grid(), settings)


def test_wrapped_rows_build_a_continuous_wall_and_detect_missing_coverage() -> None:
    phase = np.arange(20) * np.pi / 10
    rows = [
        np.stack((r * np.cos(phase), r * np.sin(phase), np.full_like(phase, z)), axis=1)
        for r, z in [(3, 0), (2.1, 0), (2, 0), (2, -0.2), (2, -1)]
    ]
    wall = kata.subd_cage(np.array(rows) / 1000, closed=True)
    assert len(wall.face_ids) == 80
    assert wall.polygon_corners.reshape(-1, 4)[19].tolist() == [19, 0, 20, 39]
    view, _ = kata.subd_evaluate(wall)
    assert len(native.boundary_loops(view.positions, view.indices)) == 2
    small = grid(2)
    large = grid(6).replace(regions={"far": [48, 49]})
    report = kata.subd_measure(small, large, {"coverage": {"samples": 512, "region": "far"}})
    assert report["regions"]["unmarked"]["max_m"] < 1e-8
    assert report["coverage"]["p95_m"] > 0.009
    assert report["coverage"]["worst"]["face_id"] == int(small.face_ids[0])
    assert sum(row[-1] for row in report["coverage"]["worst"]["controls"]) == pytest.approx(1)


@pytest.mark.gpu
def test_projections_agree_across_backends_and_multiple_regions() -> None:
    base = grid()
    p = base.positions.copy()
    p[:, 2] = 0.001 * np.sin(300 * p[:, 0])
    goal = base.replace(positions=p, regions={"west": [0, 1, 2, 3], "east": [28, 29, 30, 31]})
    opts = {
        "stages": [{"level": 2, "iterations": 5, "fair": 0.02}],
        "regions": {"west": {"target": "west"}, "east": {"target": "east"}},
        "curves": {"line": {"vertices": [5, 6, 7], "points": p[5:8].tolist(), "paired": True}},
    }
    start = base.replace(regions=goal.regions)
    cpu, _ = kata.subd_fit(start, goal, {**opts, "backend": "cpu"})
    gpu, report = kata.subd_fit(start, goal, {**opts, "backend": "gpu"})
    assert report["history"][0]["projector"] != "cpu"
    np.testing.assert_allclose(gpu.positions, cpu.positions, atol=3e-6)


def test_reject_split_positions_and_ambiguous_fans() -> None:
    part = cage()
    p = part.positions.copy()
    p[-1, 2] = 1
    with pytest.raises(kata.KataError, match="seam"):
        kata.subd_evaluate(part.replace(positions=p))
    with pytest.raises(kata.KataError, match="fan"):
        kata.subd_evaluate(kata.Part(grid().positions, [[0, 1, 2], [0, 3, 4]]))


def test_view_inherits_face_and_limit_point_attributes() -> None:
    base = grid()
    material = np.arange(len(base.indices) // 2, dtype=np.int32)[:, None]
    part = base.replace(
        attributes={
            "coordinates": base.positions,
            "panel": {"level": "face", "values": material},
            "paint": {"level": "corner", "values": base.positions},
            "new": {"level": "point", "carry": "recompute", "values": base.positions},
        }
    )
    surface, info = kata.subd_evaluate(part, 1)
    np.testing.assert_allclose(surface.attributes["coordinates"], surface.positions, atol=1e-9)
    np.testing.assert_array_equal(surface.attributes["panel"], material[info["parents"]])
    np.testing.assert_allclose(surface.attributes["paint"][:25], base.positions)
    assert info["omitted_attributes"] == ["attributes.new (Recompute)"]
    bad = base.replace(attributes={"subd_level": base.positions})
    with pytest.raises(ValueError, match="subd_level"):
        kata.subd_fit(bad, base)


def test_limit_at_a_valence_three_corner_and_named_fallback() -> None:
    positions = [[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
    faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    cube = kata.Part(positions, fan(faces), polygon_sizes=[4] * 6, regions={"unmarked": [0]})
    surface, _ = kata.subd_evaluate(cube, 1)
    np.testing.assert_allclose(surface.positions[:8], np.array(positions) / 2)
    regions = kata.subd_measure(cube, cube, level=1)["regions"]
    assert set(regions) == {"unmarked", "unmarked_"}
    assert regions["unmarked"]["count"] == 9


def test_view_splits_edge_tags_and_normalizes_skin() -> None:
    base = grid(2)
    tagged = base.replace(
        joints=[[i, 0, 0, 0] for i in range(4)],
        weights=[[1, 0, 0, 0]] * 4,
        attributes={
            "rim": {
                "level": "edge",
                "carry": "edge_split",
                "edges": np.sort(base.point_ids[:2])[None, :],
                "values": [[7.0]],
            }
        },
    )
    view, _ = kata.subd_evaluate(tagged, 2)
    assert view.weights is not None
    assert view.joints is not None
    np.testing.assert_allclose(view.weights.sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(view.weights[4], [0.25] * 4)
    assert set(view.joints[4].tolist()) == {0, 1, 2, 3}
    np.testing.assert_array_equal(view.attributes["rim"], [[7.0]] * 4)
