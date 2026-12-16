"""Regressions at the boundary between external samples and the rest of a recipe."""

from pathlib import Path

import numpy as np
import pytest

import kata

BASE = "head.face"
PART = "accessory.head"
CHILD = "accessory.ear"
OTHER = "hair.front"
STEP = "freeform#0"
SOURCE = {"name": "tile", "reads": [BASE], "params": {"n": 2}}


def tile(n: int = 2, z: float = 0.0) -> kata.Part:
    x, y = np.meshgrid(np.linspace(0, 0.1, n + 1), [0.05, 0.0])
    p = np.stack([x, y, z + x * 0], axis=-1)
    return kata.sheets({"a": {"rows": p, "states": {"happy": p + np.array([0, 0, 0.03])}}})


def raw(n: int) -> kata.Part:
    p = tile(n)
    return kata.Part(p.positions, p.indices)


def pair() -> kata.Edit:
    return kata.freeform(kata.Character().with_part(BASE, tile()), PART, tile(z=0.01), source=SOURCE)


@pytest.mark.parametrize("which", [0, -1])
def test_answers_include_all_outstanding_work(which: int) -> None:
    a = kata.freeform(pair(), CHILD, tile(), source={**SOURCE, "reads": [PART]})
    b = kata.freeform(a, OTHER, tile(), source=SOURCE)
    c = kata.deform(b, displacements={BASE: [[0, 0, 0.02]] * 6})
    for _ in range(6):
        jobs = c.receipt["requests"]
        if not jobs:
            break
        paths = [j["path"] for j in jobs]
        assert set(paths) == {p for p in (PART, CHILD, OTHER) if kata.recipe(c, p)["steps"][0]["pending"]}
        if PART in paths and CHILD in paths:
            assert paths.index(PART) < paths.index(CHILD)
        j = jobs[which]
        z = float(c.part(j["reads"][0]).positions[0, 2]) + 0.01
        c = kata.freeform(c, j["path"], tile(z=z))
    assert not any(kata.recipe(c, p)["steps"][0]["pending"] for p in (PART, CHILD, OTHER))
    np.testing.assert_allclose(c.part(CHILD).positions[:, 2], 0.04)
    assert not c.receipt["requests"]


def test_pending_is_visible_while_inspecting_and_exporting(tmp_path: Path) -> None:
    c = kata.revise(pair(), PART, STEP, {"params": {"n": 4}})
    file = tmp_path / "pending.glb"
    c.value.save(file)
    saved, report = kata.load(file)
    frame = kata.render(saved, [0, 0], size=[64, 64])
    png, comparison = kata.review(saved, views=[[0, 0]])
    data, receipt = kata.export(saved, "gltf")
    assert png
    assert data
    for result in [kata.recipe(saved), kata.check(saved), kata.conform(saved, "female"), frame.summary, comparison]:
        assert PART in result["pending"]
    for messages in (report.warnings, frame.warnings, receipt.warnings):
        assert any("pending" in msg and PART in msg for msg in messages)
    assert kata.recipe(saved)["requests"] == c.receipt["requests"]
    answered = kata.freeform(saved, PART, tile(4))
    assert not kata.recipe(answered).get("pending")
    assert not kata.render(answered, [0, 0], size=[64, 64]).warnings


def test_refresh_keeps_unbinding_and_custom_expression() -> None:
    a = pair()
    mapping = a.mapping
    mapping["expressions"].pop("happy")
    mapping["expressions"]["sad"] = [{"part": PART, "morph": "happy", "weight": 0.5}]
    b = a.with_mapping(mapping)
    c = kata.freeform(b, PART, tile(4))
    assert c.mapping == b.mapping
    pose = kata.pose(c, {"name": "sad", "expressions": {"sad": 1}})
    np.testing.assert_allclose(pose.part(PART).positions[:, 2], 0.015)
    more = tile().replace(morphs={"happy": tile().morphs["happy"], "new": tile().morphs["happy"]})
    d = kata.freeform(c, PART, more)
    assert set(d.mapping["expressions"]) == {"sad", "new"}
    gone = kata.freeform(d, PART, tile().replace(morphs={}))
    assert not gone.mapping.get("expressions")


def test_row_numbers_are_not_point_or_polygon_ids_on_resample(tmp_path: Path) -> None:

    a = kata.freeform(kata.Character(), PART, raw(10))
    mesh = a.part(PART)
    xyz = mesh.positions.copy()
    xyz[5, 2] += 0.01
    b = a.with_part(PART, mesh.replace(positions=xyz))
    c = kata.freeform(b, PART, raw(20))
    assert c.receipt["orphans"] == 1
    assert c.receipt.warnings
    np.testing.assert_array_equal(c.part(PART).positions, raw(20).positions)
    c.value.save(tmp_path / "coarse.glb")
    again, _ = kata.load(tmp_path / "coarse.glb")
    still = kata.freeform(again, PART, raw(20))
    assert still.receipt["orphans"] == 1
    back = kata.freeform(still, PART, raw(10))
    assert back.receipt["orphans"] == 0
    np.testing.assert_array_equal(back.part(PART).positions, xyz)


def test_shared_support_drives_once_and_reports_the_route(tmp_path: Path) -> None:
    a = pair()
    change = {"id": "strap", "support": BASE, "point_ids": a.part(PART).point_ids.tolist()}
    b = kata.edit_connection(a, PART, change)
    c = kata.deform(b, displacements={BASE: [[0, 0, 0.025]] * 6})
    d = kata.freeform(c, PART, tile(z=0.035))
    np.testing.assert_allclose(d.part(PART).positions[:, 2], 0.035, atol=1e-7)
    paused = kata.edit_connection(d, PART, {"id": "strap", "paused": True})
    np.testing.assert_allclose(paused.part(PART).positions, d.part(PART).positions, atol=1e-7)
    resumed = kata.edit_connection(paused, PART, {"id": "strap", "paused": False})
    np.testing.assert_allclose(resumed.part(PART).positions, d.part(PART).positions, atol=1e-7)
    assert any("freeform" in s and BASE in s for s in d.receipt.warnings)
    d.value.save(tmp_path / "linked.glb")
    e, _ = kata.load(tmp_path / "linked.glb")
    assert kata.connections(e, BASE)["connections"][0]["motion"] == "freeform"
    f = kata.deform(e, displacements={BASE: [[0, 0, 0.01]] * 6})
    g = kata.freeform(f, PART, tile(z=0.045))
    np.testing.assert_allclose(g.part(PART).positions[:, 2], 0.045, atol=1e-7)


@pytest.mark.parametrize("patch", [{"n": 2}, {"tag": "second"}])
def test_unchanged_answer_finishes_current_job(tmp_path: Path, patch: dict[str, int | str]) -> None:
    attached = kata.freeform(pair(), CHILD, tile(), source={**SOURCE, "reads": [PART]})
    a = kata.revise(attached, PART, STEP, {"params": {"n": 4}})
    b = kata.revise(a, PART, STEP, {"params": {"n": 2, **patch}})
    b.value.save(tmp_path / "pending.glb")
    saved, _ = kata.load(tmp_path / "pending.glb")
    c = kata.freeform(saved, PART, tile(z=0.01))
    assert [job["path"] for job in c.receipt["requests"]] == [CHILD]
    assert kata.recipe(c, PART)["steps"][0]["params"]["params"] == {"n": 2, **patch}
    answered = kata.freeform(c, CHILD, tile())
    assert not answered.receipt["requests"]
    assert not kata.recipe(answered)["pending"]


def test_unchanged_answer_and_undeclared_change_warn() -> None:
    a = pair()
    patch = {"params": {"n": 4}}
    b = kata.revise(a, PART, STEP, patch)
    c = kata.freeform(b, PART, tile(z=0.01))
    assert not c.receipt["requests"]
    assert not kata.recipe(c, PART)["steps"][0]["pending"]
    assert any("unchanged" in s for s in c.receipt.warnings)
    confirmed = kata.freeform(b, PART, tile(z=0.01), source={**SOURCE, **patch})
    assert not confirmed.receipt["requests"]
    different = kata.freeform(a, PART, tile(4))
    assert any("params" in s for s in different.receipt.warnings)
    assert kata.recipe(different, PART)["steps"][0]["params_unverified"]


def test_local_skin_does_not_freeze_a_sample() -> None:
    rig = kata.append_chains(kata.Character(), None, [[("neck", [0, 0, 0]), ("head", [0, 1, 0])]])
    a = kata.freeform(rig.with_part(BASE, tile()), PART, tile(), joint="head", source=SOURCE)
    skin = a.part(PART).replace(joints=[[0, 1]] * 6, weights=[[0.5, 0.5]] * 6)
    b = a.with_part(PART, skin)
    c = kata.deform(b, displacements={BASE: [[0, 0, 0.02]] * 6})
    d = kata.freeform(c, PART, tile(z=0.02))
    np.testing.assert_allclose(d.part(PART).positions[:, 2], 0.02)
    np.testing.assert_array_equal(d.part(PART).weights, skin.weights)
    np.testing.assert_array_equal(d.part(PART).joints, skin.joints)
    assert not d.receipt["requests"]


def test_low_level_edits_mark_readers() -> None:
    a = kata.freeform(pair(), CHILD, tile(), source={**SOURCE, "reads": [PART]})
    x = a.with_part(BASE, tile(z=0.005))
    assert kata.recipe(x, PART)["steps"][0]["pending"]
    assert kata.recipe(x, CHILD)["steps"][0]["pending"]
    b = a.with_part("wall", tile(z=-0.01))
    c = kata.clearance(b, BASE, "wall", 0.02)
    assert kata.recipe(c, PART)["steps"][0]["pending"]
    assert [j["path"] for j in c.receipt["requests"]] == [PART, CHILD]


def test_unweighted_warning_and_material_on_refresh() -> None:
    rig = kata.append_chains(kata.Character(), None, [[("head", [0, 0, 0])]])
    c = rig.with_material("cloth", {})
    a = kata.freeform(c, PART, tile().replace(material="cloth"))
    assert any("joint" in w for w in a.receipt.warnings)
    b = kata.freeform(a, PART, tile(4), joint="head")
    assert b.part(PART).material == "cloth"
    assert not b.receipt.warnings


def test_new_stroke_does_not_overwrite_a_missing_offset() -> None:

    def stroke(c: kata.Character, index: int) -> kata.Character:
        p = c.part(PART)
        points = p.positions.copy()
        points[index, 2] = 0.024
        return c.with_part(PART, p.replace(positions=points))

    first = stroke(kata.freeform(kata.Character(), PART, raw(10)), 5)
    second = stroke(kata.freeform(first, PART, raw(20)), 1)
    back = kata.freeform(second, PART, raw(10))
    assert back.receipt["orphans"] == 1
    np.testing.assert_array_equal(back.part(PART).positions, first.part(PART).positions)


def test_preview_keeps_existing_requests_in_dependency_order() -> None:
    together = kata.freeform(pair(), OTHER, tile(), source=SOURCE)
    waiting = kata.revise(together, OTHER, STEP, {"params": {"n": 4}})
    planned = kata.revise(waiting, PART, STEP, dry_run=True)
    exact = kata.revise(waiting, PART, STEP, dry_run="exact")
    assert planned.receipt["requests"] == exact.receipt["requests"]
    assert [r["path"] for r in planned.receipt["requests"]] == [PART, OTHER]


def test_skin_is_retained_across_save_and_skipped_on_new_topology(tmp_path: Path) -> None:
    rig = kata.append_chains(kata.Character(), None, [[("neck", [0, 0, 0]), ("head", [0, 1, 0])]])
    a = kata.freeform(rig, PART, tile(), joint="head")
    skin = a.part(PART).replace(joints=[[0, 1]] * 6, weights=[[0.25, 0.75]] * 6)
    b = a.with_part(PART, skin)
    b.save(tmp_path / "skin.glb")
    saved, _ = kata.load(tmp_path / "skin.glb")
    more = kata.freeform(saved, PART, tile(4))
    assert any("topology" in w for w in more.receipt.warnings)
    back = kata.freeform(more, PART, tile(z=0.01))
    np.testing.assert_array_equal(back.part(PART).weights, skin.weights)
    np.testing.assert_allclose(back.part(PART).positions[:, 2], 0.01)


def test_supplied_skin_is_not_silently_rebound_on_copy() -> None:
    rig = kata.append_chains(kata.Character(), None, [[("neck", [0, 0, 0]), ("head", [0, 1, 0])]])
    a = kata.freeform(rig, PART, tile(), joint="head")
    copy = kata.freeform(a, OTHER, a.part(PART), joint="neck")
    np.testing.assert_array_equal(copy.part(OTHER).joints, a.part(PART).joints)
    assert any("weights" in w for w in copy.receipt.warnings)


def link(c: kata.Character, path: str, support: str) -> kata.Edit:
    return kata.edit_connection(
        c, path, {"id": "link", "support": support, "point_ids": c.part(path).point_ids.tolist()}
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_common_input_motion_arrives_once_and_support_keeps_its_own_edits(tmp_path: Path, *, reverse: bool) -> None:
    both = kata.freeform(pair(), CHILD, tile(z=0.03), source=SOURCE)
    attached = link(both, CHILD, PART)
    moved = kata.deform(attached, displacements={BASE: [[0, 0, 0.02]] * 6})
    moved.value.save(tmp_path / "pending.glb")
    saved, _ = kata.load(tmp_path / "pending.glb")
    order = [(PART, 0.03), (CHILD, 0.05)]
    if reverse:
        order.reverse()
    first = kata.freeform(saved, order[0][0], tile(z=order[0][1]))
    done = kata.freeform(first, order[1][0], tile(z=order[1][1]))
    assert not done.receipt["requests"]
    np.testing.assert_allclose(done.part(CHILD).positions[:, 2], 0.05, atol=1e-7)
    row = kata.connections(done, CHILD)["connections"][0]
    assert row["motion"] == "freeform"
    assert row["shared_inputs"] == [BASE]
    assert any(BASE in w and PART in w for w in done.receipt.warnings)

    # The support also moves independently of the common input.
    shifted = kata.freeform(done, PART, tile(z=0.037), source=SOURCE)
    np.testing.assert_allclose(shifted.part(CHILD).positions[:, 2], 0.057, atol=1e-7)
    edited = shifted.with_part(BASE, tile(z=0.04))
    supplied = kata.freeform(edited, PART, tile(z=0.057))
    again = kata.freeform(supplied, CHILD, tile(z=0.07))
    np.testing.assert_allclose(again.part(CHILD).positions[:, 2], 0.077, atol=1e-7)


def test_two_indirect_paths_through_generators_and_an_ordinary_connection() -> None:
    a = kata.freeform(pair(), OTHER, tile(z=0.02))
    b = link(a, OTHER, PART)
    c = kata.freeform(b, "support", tile(z=0.03), source=SOURCE)
    d = kata.freeform(c, CHILD, tile(z=0.04), source={**SOURCE, "reads": ["support"]})
    e = link(d, CHILD, OTHER)
    moved = kata.deform(e, displacements={BASE: [[0, 0, 0.025]] * 6})
    first = kata.freeform(moved, PART, tile(z=0.035))
    second = kata.freeform(first, "support", tile(z=0.055))
    done = kata.freeform(second, CHILD, tile(z=0.065))
    np.testing.assert_allclose(done.part(OTHER).positions[:, 2], 0.045, atol=1e-7)
    np.testing.assert_allclose(done.part(CHILD).positions[:, 2], 0.065, atol=1e-7)
    assert kata.connections(done, CHILD)["connections"][0]["shared_inputs"] == [BASE]


@pytest.mark.parametrize("split", [False, True])
def test_resuming_shared_support_does_not_reapply_its_motion(*, split: bool) -> None:
    both = kata.freeform(pair(), CHILD, tile(z=0.03), source=SOURCE)
    a = link(both, CHILD, PART)
    if split:
        ids = a.part(CHILD).point_ids[:3].tolist()
        a = kata.edit_connection(a, CHILD, {"id": "link", "split": "side", "point_ids": ids})
    paused = kata.edit_connection(a, CHILD, {"id": "link", "paused": True})
    moved = kata.deform(paused, displacements={BASE: [[0, 0, 0.02]] * 6})
    b = kata.freeform(moved, PART, tile(z=0.03))
    c = kata.freeform(b, CHILD, tile(z=0.05))
    resumed = kata.edit_connection(c, CHILD, {"id": "link", "paused": False})
    np.testing.assert_allclose(c.part(CHILD).positions[:, 2], 0.05, atol=1e-7)
    np.testing.assert_allclose(resumed.part(CHILD).positions, c.part(CHILD).positions, atol=1e-7)
