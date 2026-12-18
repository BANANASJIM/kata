from pathlib import Path

import numpy as np
import pytest

import kata
from tests.synthetic import head_design

PATH = "accessory.head"
DRIVER = "head.face"
SOURCE = {"name": "fold", "version": 1, "params": {"n": 2}, "reads": [DRIVER]}


def fold(n: int, rise: float = 0.0) -> kata.Part:
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), [0, 1])
    rows = np.stack((u, -v + rise, u * 0), -1)
    return kata.sheets({"front": {"rows": rows, "states": {"lift": rows + np.array([0, 0, 0.2])}}})


def test_sheets_use_absolute_states_and_keep_uv_copies() -> None:
    rows = np.array([[[1, 1, 0], [1, 1, 0]], [[1, 0, 0], [2, 0, 0]]])
    uv = np.array([[[0, 0], [1, 0]], [[0, 1], [1, 1]]])
    part = kata.sheets(
        {
            "a": {"rows": rows, "states": {"lift": rows + np.array([1, 0, 0])}, "uvs": uv, "mirror": True},
            "b": {"rows": rows, "flip": True},
        }
    )
    assert part.indices.shape == (2, 3)
    assert part.uvs is not None
    assert part.normals is not None
    np.testing.assert_array_equal(part.uvs[:4], uv.reshape(4, 2))
    np.testing.assert_array_equal(part.normals[:, 2], [1] * 4 + [-1] * 4)
    np.testing.assert_array_equal(part.morphs["lift"].positions[:, 0], [-1] * 4 + [0] * 4)
    assert part.point_ids[0] == part.point_ids[1] != part.point_ids[4]
    with pytest.raises(ValueError, match="lift"):
        kata.sheets({"a": {"rows": rows, "states": {"lift": rows[:, :1]}}})
    with pytest.raises(ValueError, match="uvs"):
        kata.sheets({"a": {"rows": rows, "uvs": uv[:1]}})


def test_replay_after_reload_and_resampling(tmp_path: Path) -> None:
    base = kata.freeform(kata.Character(), DRIVER, fold(1))
    made = kata.freeform(base, PATH, fold(2), source=SOURCE)
    part = made.part(PATH)
    points = part.positions.copy()
    points[1, 2] += 0.1
    edited = made.with_part(PATH, part.replace(positions=points))
    patch = {"params": {"n": 4}}
    plan = kata.revise(edited, PATH, "freeform#0", patch, dry_run=True)
    assert plan.receipt["requests"][0]["params"] == {"n": 4}
    np.testing.assert_array_equal(plan.part(PATH).positions, points)
    waiting = kata.revise(edited, PATH, "freeform#0", patch)
    changed = {"algorithm": True, "reads": []}
    (job,) = waiting.receipt["requests"]
    assert {key: job[key] for key in ("name", "version", "reads", "path", "step", "params", "changed")} == {
        **SOURCE,
        "path": PATH,
        "step": "freeform#0",
        "params": {"n": 4},
        "changed": changed,
    }
    assert "registered" in job["why"]
    waiting.value.save(tmp_path / "part.glb")
    loaded, _ = kata.load(tmp_path / "part.glb")
    assert kata.recipe(loaded, PATH)["steps"][0]["pending"]
    refined = kata.freeform(loaded, PATH, fold(4))
    assert refined.receipt["orphans"] == 0
    assert refined.receipt["requests"] == []
    np.testing.assert_allclose(refined.part(PATH).positions[2], [0.5, 0, 0.1])
    coarser = kata.freeform(refined, PATH, fold(1))
    assert coarser.receipt["orphans"] == 1
    back = kata.freeform(coarser, PATH, fold(2))
    np.testing.assert_array_equal(back.part(PATH).positions, points)
    raised = kata.freeform(back, DRIVER, fold(1, 0.3))
    assert raised.receipt["requests"][0]["path"] == PATH
    moved = kata.freeform(raised, PATH, fold(4, float(raised.part(DRIVER).positions[0, 1])))
    np.testing.assert_allclose(moved.part(PATH).positions[2], [0.5, 0.3, 0.1])


def test_arbitrary_topology_skin_and_expression_bindings(tmp_path: Path) -> None:
    arm = kata.append_chains(kata.Character(), None, [[("head", [0, 0, 0])]])
    assert arm.mapping["bones"]["head"] == "head"
    raw = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], point_ids=[10, 30, 50])
    first = kata.freeform(arm, DRIVER, raw, joint="head")
    made = kata.freeform(first, PATH, fold(3), joint="head")
    assert made.part(PATH).weights is not None
    lifted = kata.pose(made, {"name": "up", "expressions": {"lift": 1}})
    np.testing.assert_allclose(lifted.part(PATH).positions[:, 2], 0.2)
    posed = kata.pose(made, {"name": "turn", "bones": {"head": {"axis": [0, 0, 1], "degrees": 90}}})
    np.testing.assert_allclose(kata.evaluate(posed)[DRIVER][1], [0, 1, 0], atol=1e-6)
    flat = kata.freeform(made, PATH, raw)
    assert "lift" not in flat.mapping.get("expressions", {})
    flat.value.save(tmp_path / "part.glb")
    saved, _ = kata.load(tmp_path / "part.glb")
    np.testing.assert_array_equal(saved.part(PATH).point_ids, [10, 30, 50])
    with pytest.raises(ValueError, match="cycle"):
        kata.freeform(flat, DRIVER, raw, source={**SOURCE, "reads": [PATH, DRIVER]})
    with pytest.raises(ValueError, match="missing"):
        kata.freeform(first, PATH, raw, joint="missing")


def test_ring_seams_keep_an_edit_aligned_across_densities() -> None:
    def ring(n: int) -> kata.Part:
        u, v = np.meshgrid(np.arange(n) * 2 * np.pi / n, [1, 0])
        rows = np.stack([np.sin(u), v, np.cos(u)], -1)
        return kata.sheets({"band": {"rows": rows, "closed": True}})

    original = kata.freeform(kata.Character(), PATH, ring(8))
    base = original.part(PATH)
    assert base.point_ids[0] == base.point_ids[8]
    assert base.uvs is not None
    np.testing.assert_array_equal(base.uvs[[0, 8], 0], [0, 1])
    points = base.positions.copy()
    points[2, 1] += 0.015
    moved = original.with_part(PATH, base.replace(positions=points))
    for n in [12, 16, 24]:
        changed = kata.freeform(moved, PATH, ring(n))
        np.testing.assert_allclose(changed.part(PATH).positions[n // 4], points[2], atol=1e-6)


def test_external_steps_replay_in_order_after_a_builtin() -> None:
    ch = kata.head_surface(kata.Character(), DRIVER, design=head_design())
    made = kata.freeform(ch, PATH, fold(2), source=SOURCE)
    other = "hair.cap"
    child = kata.freeform(made, other, fold(3), source={**SOURCE, "reads": [PATH]})
    patch = {"design": {"controls": {"nose.tip": 2}}}
    candidate = kata.revise(child, DRIVER, "head_surface#0", patch)
    assert [j["path"] for j in candidate.receipt["requests"]] == [PATH, other]
    assert kata.recipe(candidate, PATH)["steps"][0]["pending"]
    with pytest.raises(ValueError, match="cycle"):
        kata.freeform(child, PATH, fold(2), source={**SOURCE, "reads": [other]})
    frozen = kata.revise(child, PATH, "freeform#0", freeze=True)
    kept = kata.revise(frozen, DRIVER, "head_surface#0", patch)
    assert PATH not in [j["path"] for j in kept.receipt["requests"]]
    resumed = kata.revise(kept, PATH, "freeform#0", freeze=False)
    assert resumed.receipt["requests"][0]["path"] == PATH


def test_contact_does_not_weld_independent_surfaces() -> None:
    points = np.array([[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]])
    a = {"rows": points, "states": {"lift": points + np.array([0, 0, 1])}}
    b = {"rows": points, "flip": True}
    m = kata.sheets({"front": a, "back": b})
    assert m.normals is not None
    np.testing.assert_array_equal(m.normals[:, 2], [-1] * 4 + [1] * 4)
    assert len(set(m.point_ids)) == 8


def test_explicit_skin_overrides_a_rigid_binding_and_reports_bad_samples() -> None:
    rig = kata.append_chains(kata.Character(), None, [[("neck", [0, 0, 0]), ("head", [0, 1, 0])]])
    made = kata.freeform(rig, PATH, fold(1), joint="head")
    sample = fold(1).replace(joints=[[0, 1]] * 4, weights=[[0.25, 0.75]] * 4)
    mixed = kata.freeform(made, PATH, sample)
    np.testing.assert_array_equal(mixed.part(PATH).weights, sample.weights)
    invalid = kata.freeform(mixed, PATH, sample.replace(weights=[[0.25, 0.25]] * 4))
    assert any("sum to one" in w for w in invalid.receipt["warnings"])
    points = sample.positions.copy()
    points[2, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        kata.freeform(mixed, PATH, sample.replace(positions=points))


def test_a_refresh_keeps_smooth_grazing_unless_the_new_part_says_otherwise() -> None:
    base = kata.freeform(kata.Character(), DRIVER, fold(1).replace(smooth_grazing=True))
    kept = kata.freeform(base, DRIVER, fold(2))
    assert kept.part(DRIVER).smooth_grazing
    assert kata.freeform(kept, DRIVER, fold(2).replace(smooth_grazing=False)).part(DRIVER).smooth_grazing is False
