"""Regressions at the boundary between external samples and the rest of a recipe."""

import json
import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import kata
from tests.helpers import gltf_json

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
    for result in [kata.recipe(saved), frame.summary, comparison]:
        assert PART in result["pending"]
    for messages in (report.warnings, frame.warnings, receipt.warnings):
        assert any("pending" in msg and PART in msg for msg in messages)
    away = kata.camera(position=[0, 0, 9], look_at=[0, 0, 18])
    pending, nothing = kata.review(saved, views=[away])[1]["warnings"]
    assert ("pending" in pending, "shows nothing" in nothing) == (True, True)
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


def ring(n: int) -> kata.Part:
    """A closed cone: its first row is one point, its last column repeats the first."""
    angle, v = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.linspace(0, 1, n // 2 + 1))
    return kata.sheets({"cone": {"rows": np.stack([v * np.sin(angle), -v, v * np.cos(angle)], -1), "closed": True}})


@pytest.mark.parametrize("sample", [tile, ring])
def test_a_stroke_stays_smooth_on_a_denser_sheet(tmp_path: Path, sample: Callable[[int], kata.Part]) -> None:
    base = kata.freeform(kata.Character(), PART, sample(8))
    part, lift = base.part(PART), np.array([0, 0.005, 0])
    first = base.with_part(PART, part.replace(positions=part.positions + lift * 0.4))
    moved = first.with_part(PART, part.replace(positions=part.positions + lift))
    assert [step["step"] for step in kata.recipe(moved, PART)["steps"]] == [STEP, "edit#1"]
    moved.save(tmp_path / "stroke.glb")
    loaded, _ = kata.load(tmp_path / "stroke.glb")
    for n in (16, 32, 8):
        refined = kata.freeform(loaded, PART, sample(n))
        assert refined.receipt["orphans"] == 0
        offsets = refined.part(PART).positions - sample(n).positions
        np.testing.assert_allclose(np.linalg.norm(offsets, axis=1), 0.005, rtol=0.1)


def reverse(part: kata.Part) -> kata.Part:
    assert part.normals is not None
    assert part.uvs is not None
    return part.replace(
        positions=part.positions[::-1],
        normals=part.normals[::-1],
        uvs=part.uvs[::-1],
        point_ids=part.point_ids[::-1],
        morphs={},
        indices=len(part.positions) - 1 - part.indices,
    )


def without_first_row(part: kata.Part) -> kata.Part:
    assert part.uvs is not None
    n = len(part.positions) // 3
    kept = part.indices[(part.indices >= n).all(axis=1)] - n
    return kata.Part(part.positions[n:], kept, uvs=part.uvs[n:], point_ids=part.point_ids[n:], recipe=part.recipe)


@pytest.mark.parametrize("change", [lambda part: part, reverse, without_first_row])
def test_a_pick_names_the_sheet_row_and_column(change: Callable[[kata.Part], kata.Part]) -> None:
    x, y = np.meshgrid(np.linspace(0, 0.1, 5), np.linspace(0.1, 0, 3))
    part = change(kata.sheets({"a": {"rows": np.stack([x, y, x * 0], axis=-1)}}))
    base = kata.freeform(kata.Character(), PART, part)
    frame = kata.render(base, kata.frame(base), size=(64, 64))
    hits = kata.explain(frame, [(20, 32), (40, 30)], behind=0)["hits"]
    for hit in (found["visible"] for found in hits):
        u, v = hit["uv"]
        assert hit["handles"]["sheet"] == "a"
        np.testing.assert_allclose(hit["handles"]["grid_rc"], [v * 2, u * 4], atol=1e-5)


def stroke(sample: kata.Part) -> kata.Character:
    base = kata.freeform(kata.Character(), PART, sample)
    part = base.part(PART)
    return base.with_part(PART, part.replace(positions=part.positions + np.array([0, 0.005, 0])))


def test_a_stroke_saved_without_stations_learns_them(tmp_path: Path) -> None:
    file = tmp_path / "old.glb"
    stroke(tile(4)).save(file)
    document, raw = gltf_json(file), file.read_bytes()
    rest = raw[20 + struct.unpack_from("<I", raw, 12)[0] :]
    (node,) = (node for node in document["nodes"] if "recipe" in node.get("extras", {}).get("kata", {}))
    del node["extras"]["kata"]["recipe"][1]["stash"]["transfer"]
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    file.write_bytes(struct.pack("<4s4I", b"glTF", 2, 20 + len(text) + len(rest), len(text), 0x4E4F534A) + text + rest)
    old, _ = kata.load(file)
    refined = kata.freeform(old, PART, tile(8))
    np.testing.assert_allclose(refined.part(PART).positions, stroke(tile(8)).part(PART).positions, atol=1e-6)


def test_a_stroke_that_cannot_be_filled_says_so() -> None:
    def own(n: int) -> kata.Part:
        part = tile(n)
        return part.replace(point_ids=np.arange(1, len(part.positions) + 1, dtype=np.uint64))

    moved = stroke(own(4))
    assert not any("stayed in place" in text for text in kata.freeform(moved, PART, own(4)).receipt.warnings)
    assert any("stayed in place" in text for text in kata.freeform(moved, PART, own(8)).receipt.warnings)
