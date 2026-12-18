"""A recipe file keeps the recipe from versioned assets; rebuilding it from nothing equals continuous editing."""

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import humanoid
from tests.test_body_layers import patch
from tests.test_muscle_profile import PROFILE
from tests.test_muscle_shape import scene

TRIANGLE = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]])
ABOVE = TRIANGLE + np.array([0, 0, 0.01])


def entry(file: Path, asset: str = "test/parts", version: int = 1) -> dict[str, Any]:
    return {
        "name": asset,
        "kind": "asset",
        "path": file.name,
        "id": asset,
        "version": version,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "license": "test",
    }


def index(folder: Path, monkeypatch: pytest.MonkeyPatch, *entries: dict[str, Any]) -> None:
    (folder / "index.json").write_text(json.dumps({"resources": list(entries)}))
    monkeypatch.setenv("KATA_LOCAL_INDEX", str(folder / "index.json"))


def register(folder: Path, monkeypatch: pytest.MonkeyPatch, raw: kata.Character, asset: str = "test/parts") -> str:
    """Save the raw parts as one asset file and point the local index at it."""
    file = folder / "parts.glb"
    raw.save(file)
    index(folder, monkeypatch, entry(file, asset))
    return asset


def installed(raw: kata.Character, asset: str) -> kata.Character:
    ch = kata.Character()
    for path in raw.parts():
        ch = kata.asset(ch, path, asset, 1, source_path=path).value
    return ch


def triangles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> kata.Character:
    skin = kata.Part(ABOVE, [[0, 1, 2]], point_ids=[10, 11, 12])
    muscle = kata.Part(TRIANGLE, [[0, 1, 2]], point_ids=[20, 21, 22])
    raw = kata.Character().with_part("skin", skin).with_part("muscle", muscle)
    return installed(raw, register(tmp_path, monkeypatch, raw))


def cover(ch: kata.Character, fat: float) -> kata.Character:
    return kata.body_cover(ch, "skin", {"supports": ["muscle"], "reach_m": 0.03, "fat_m": fat}).value


def last(ch: kata.Character, path: str) -> dict[str, Any]:
    step: dict[str, Any] = kata.recipe(ch, path)["steps"][-1]
    return step


def reopened(ch: kata.Character, file: Path, *, cache: bool = False) -> kata.Character:
    ch.save(file)
    if not cache:
        file.with_suffix(".cache.glb").unlink()
    opened, report = kata.load(file)
    assert report.warnings == []
    read_back = kata.diff(ch, opened)
    assert not read_back.created
    assert not read_back.removed
    assert [path for path in read_back.changed if not path.endswith("/recipe")] == []
    return opened


def same(a: kata.Character, b: kata.Character) -> None:
    assert a.parts() == b.parts()
    for path in a.parts():
        np.testing.assert_array_equal(a.part(path).positions, b.part(path).positions, err_msg=path)
        np.testing.assert_array_equal(a.part(path).point_ids, b.part(path).point_ids, err_msg=path)


def test_rebuilding_a_revised_binding_equals_editing_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    start = triangles(tmp_path, monkeypatch)
    bound = cover(start, 0.004)
    edited = kata.revise(bound, "skin", last(bound, "skin")["step"], {"settings": {"fat_m": 0.005}}).value
    fresh = cover(start, 0.005)
    assert edited.part("skin").positions[:, 2] * 1000 == pytest.approx([11] * 3)
    assert fresh.part("skin").positions[:, 2] * 1000 == pytest.approx([10] * 3)
    opened = reopened(edited, tmp_path / "body.json")
    same(opened, edited)
    steps = json.loads((tmp_path / "body.json").read_text())["parts"]["skin"]["recipe"]
    asset = steps[0]["params"]
    assert (steps[0]["op"], asset["asset_id"], asset["version"], asset["source_path"]) == (
        "asset",
        "test/parts",
        1,
        "skin",
    )
    assert asset["sha256"] == hashlib.sha256((tmp_path / "parts.glb").read_bytes()).hexdigest()
    assert "stash" not in steps[-1]
    assert steps[-1]["bound"]["params"]["settings"]["fat_m"] == pytest.approx(0.004)


def test_a_binding_keeps_the_support_it_was_made_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    start = triangles(tmp_path, monkeypatch)
    moved = kata.deform(start, displacements={"muscle": [[0, 0, 0.002]] * 3}).value
    bound = cover(moved, 0.0)
    step = kata.recipe(bound, "muscle")["steps"][-1]["step"]
    revised = kata.revise(bound, "muscle", step, {"displacements": {"muscle": [[0, 0, 0.004]] * 3}}).value
    assert revised.part("skin").positions[:, 2] * 1000 == pytest.approx([12] * 3)
    same(reopened(revised, tmp_path / "body.json"), revised)
    binding = json.loads((tmp_path / "body.json").read_text())["parts"]["skin"]["recipe"][-1]
    assert "stash" not in binding
    assert binding["bound"]["earlier"]["muscle:deform#1"]["displacements"]["muscle"][0][2] == pytest.approx(0.002)


def test_a_muscle_chain_rebuilds_from_its_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = scene()
    raw = raw.with_part("tendon", raw.part("upper"))
    raw = raw.with_part("skin", kata.Part(patch(raw), [[0, 1, 2]]))
    ch = installed(raw, register(tmp_path, monkeypatch, raw))
    first = int(ch.part("tendon").point_ids[0])
    tendon = kata.muscle_attach(ch, "tendon", {"patches": [{"support": "upper", "point_ids": [first]}]})
    profile = kata.muscle_profile(tendon, "muscle", PROFILE)
    ends = [{"support": "lower", "point_ids": [41, 42, 43, 44]}, {"support": "tendon", "point_ids": [49, 50, 51, 52]}]
    muscle = kata.muscle_attach(profile, "muscle", {"patches": ends})
    body = kata.body_cover(muscle, "skin", {"supports": ["muscle"], "reach_m": 0.05}).value
    moved = kata.deform(body, displacements={"upper": [[0, 0.25, 0]] * 3}).value
    wider = kata.revise(moved, "muscle", "muscle_profile#1", {"profile": {"width_scale": 1.1}}).value
    same(reopened(wider, tmp_path / "body.json"), wider)
    taller = kata.revise(wider, "upper", "deform#1", {"displacements": {"upper": [[0, 0.3, 0]] * 3}}).value
    opened = reopened(wider, tmp_path / "again.json")
    same(kata.revise(opened, "upper", "deform#1", {"displacements": {"upper": [[0, 0.3, 0]] * 3}}).value, taller)


def test_the_cache_opens_until_the_recipe_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    edited = cover(triangles(tmp_path, monkeypatch), 0.004)
    file = tmp_path / "body.json"
    same(reopened(edited, file, cache=True), edited)
    body = json.loads(file.read_text())
    body["parts"]["skin"]["recipe"][-1]["params"]["settings"]["fat_m"] = 0.006
    bound = {"supports": ["muscle"], "reach_m": 0.03, "fat_m": 0.004}
    body["parts"]["skin"]["recipe"][-1]["bound"] = {"params": {"settings": bound}}
    file.write_text(json.dumps(body))
    opened, report = kata.load(file)
    assert "skin" in report.warnings[0]
    assert opened.part("skin").positions[:, 2] * 1000 == pytest.approx([12] * 3)


def test_an_asset_is_checked_and_keeps_its_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ch = triangles(tmp_path, monkeypatch)
    twice = kata.asset(ch, "other.skin", "test/parts", 1, source_path="skin").value
    np.testing.assert_array_equal(twice.part("other.skin").point_ids, [10, 11, 12])
    with pytest.raises(kata.KataError, match="replace=True"):
        kata.asset(ch, "skin", "test/parts", 1, source_path="skin")
    with pytest.raises(kata.KataError, match="no asset test/parts@2"):
        kata.asset(ch, "more", "test/parts", 2, source_path="skin")
    cover(ch, 0.0).save(tmp_path / "body.json")
    (tmp_path / "parts.glb").write_bytes((tmp_path / "parts.glb").read_bytes() + b" ")
    (tmp_path / "body.cache.glb").unlink()
    with pytest.raises(kata.KataError, match="SHA-256"):
        kata.load(tmp_path / "body.json")


def test_a_start_no_step_makes_must_become_an_asset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skin = kata.Part(ABOVE, [[0, 1, 2]], point_ids=[10, 11, 12])
    muscle = kata.Part(TRIANGLE, [[0, 1, 2]], point_ids=[20, 21, 22])
    raw = kata.Character().with_part("skin", skin).with_part("muscle", muscle)
    bound = cover(raw, 0.004)
    with pytest.raises(kata.KataError, match=r"kata\.asset"):
        bound.save(tmp_path / "body.json")
    asset = register(tmp_path, monkeypatch, raw)
    for path in ("skin", "muscle"):
        bound = kata.asset(bound, path, asset, 1, source_path=path, replace=True).value
    same(reopened(bound, tmp_path / "body.json"), bound)


def test_reading_one_step_lets_a_fit_and_its_binding_follow_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = kata.Character().with_part("skin", kata.Part(ABOVE, [[0, 1, 2]], point_ids=[10, 11, 12]))
    fitting = kata.deform(
        installed(raw, register(tmp_path, monkeypatch, raw)), displacements={"skin": [[0, 0, 0.001]] * 3}
    )
    muscle = kata.Part(TRIANGLE, [[0, 1, 2]], point_ids=[20, 21, 22])
    whole = {"name": "fit", "reads": ["skin"]}
    with pytest.raises(kata.KataError, match="cycle"):
        cover(kata.freeform(fitting.value, "muscle", muscle, source=whole).value, 0.0)
    fit = {"name": "fit", "reads": [{"part": "skin", "step": "deform#1"}]}
    made = kata.freeform(fitting.value, "muscle", muscle, source=fit).value
    bound = kata.body_cover(made, "skin", {"supports": ["muscle"], "reach_m": 0.03})
    assert bound.receipt["requests"] == []
    assert "muscle:freeform#0" not in bound.receipt["replay"]["rebuilt"]
    assert bound.part("skin").positions[:, 2] * 1000 == pytest.approx([11] * 3)
    mixed = {"name": "fit", "reads": ["skin", {"part": "skin", "step": "deform#1"}]}
    with pytest.raises(kata.KataError, match="cycle"):
        cover(kata.freeform(fitting.value, "muscle", muscle, source=mixed).value, 0.0)
    bound.save(tmp_path / "body.json")
    (tmp_path / "body.cache.glb").unlink()
    same(kata.load(tmp_path / "body.json")[0], bound)


def test_the_cache_stands_for_every_input_and_gives_the_same_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = humanoid()
    asset = register(tmp_path, monkeypatch, raw)
    installed = kata.asset(raw, "head.face", asset, 1, source_path="head.face", replace=True)
    assert any("material skin" in loss for loss in installed.receipt["losses"])
    ch = installed.value
    face = ch.part("head.face")
    assert face.uvs is not None
    halved = face.uvs * 0.5
    ch = ch.with_part("head.face", face.replace(uvs=halved))
    skeleton = ch.skeleton
    assert skeleton is not None
    file = tmp_path / "head.json"
    ch.save(file)
    cached, report = kata.load(file)
    assert report.warnings == []
    file.with_suffix(".cache.glb").rename(tmp_path / "aside.glb")
    rebuilt, report = kata.load(file)
    assert report.warnings == []
    (tmp_path / "aside.glb").rename(file.with_suffix(".cache.glb"))
    for opened in (cached, rebuilt):
        assert [s["step"] for s in kata.recipe(opened, "head.face")["steps"]] == ["asset#0", "fields#1"]
        again = kata.revise(opened, "head.face", "asset#0", {}).value
        np.testing.assert_array_equal(again.part("head.face").uvs, halved)
        assert again.skeleton is not None
        np.testing.assert_array_equal(again.skeleton.translations, skeleton.translations)
    body = json.loads(file.read_text())
    body["parts"]["head.face"]["layer"] = 7
    body["skeleton"]["translations"][0][1] = 2.5
    file.write_text(json.dumps(body))
    edited, report = kata.load(file)
    assert "parts/head.face" in report.warnings[0]
    assert "skeleton" in report.warnings[0]
    assert edited.part("head.face").layer == 7
    assert edited.skeleton is not None
    assert edited.skeleton.translations[0][1] == 2.5
    body["skeleton"]["parents"] = body["skeleton"]["parents"][:-1]
    file.write_text("\n" + json.dumps(body))
    with pytest.raises(kata.KataError, match="skeleton"):
        kata.load(file)


def test_an_asset_version_names_one_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ch = cover(triangles(tmp_path, monkeypatch), 0.004)
    ch.save(tmp_path / "body.json")
    (tmp_path / "body.cache.glb").unlink()
    other = tmp_path / "other.glb"
    kata.Character().with_part("skin", kata.Part(ABOVE * 1.5, [[0, 1, 2]], point_ids=[10, 11, 12])).save(other)
    index(tmp_path, monkeypatch, entry(other))
    with pytest.raises(kata.KataError, match="index now gives"):
        kata.load(tmp_path / "body.json")
    index(tmp_path, monkeypatch, entry(tmp_path / "parts.glb"), entry(other))
    with pytest.raises(kata.KataError, match="lists asset test/parts@1 2 times"):
        kata.asset(ch, "more", "test/parts", 1, source_path="skin")
    index(tmp_path, monkeypatch, entry(tmp_path / "parts.glb"), entry(other, version=2))
    assert kata.asset(ch, "more", "test/parts", 2, source_path="skin").value.part("more").positions[0, 2] == 0.015
    parts = tmp_path / "parts.glb"
    stamp = parts.stat()
    data = bytearray(parts.read_bytes())
    data[-1] ^= 1
    parts.write_bytes(bytes(data))
    os.utime(parts, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(kata.KataError, match="SHA-256"):
        kata.asset(ch, "more", "test/parts", 1, source_path="skin")


def test_replace_names_the_columns_it_would_lose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plain = kata.Character().with_part("skin", kata.Part(ABOVE, [[0, 1, 2]], point_ids=[10, 11, 12]))
    asset = register(tmp_path, monkeypatch, plain)
    tilted = kata.Part(ABOVE, [[0, 1, 2]], point_ids=[10, 11, 12], normals=[[1, 0, 0]] * 3)
    with pytest.raises(kata.KataError, match="normals"):
        kata.asset(kata.Character().with_part("skin", tilted), "skin", asset, 1, source_path="skin", replace=True)


def test_replace_installs_a_first_step_on_a_part_without_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    points = np.asarray(ABOVE, dtype=np.float32).tobytes()
    faces = np.array([0, 1, 2], dtype=np.uint16).tobytes() + bytes(2)
    data = base64.b64encode(points + faces).decode()
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "skin", "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": 44, "uri": f"data:application/octet-stream;base64,{data}"}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0.01],
                "max": [0.01, 0.01, 0.01],
            },
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
    }
    (tmp_path / "plain.gltf").write_text(json.dumps(gltf))
    imported, _ = kata.load(tmp_path / "plain.gltf")
    assert kata.recipe(imported, "skin")["steps"] == []
    asset = register(tmp_path, monkeypatch, imported)
    made = kata.asset(imported, "skin", asset, 1, source_path="skin", replace=True).value
    assert [s["step"] for s in kata.recipe(made, "skin")["steps"]] == ["asset#0"]
    same(reopened(made, tmp_path / "plain.json"), made)


def lift(ch: kata.Character, path: str, mm: float, reads: list[Any]) -> kata.Character:
    part = kata.Part(TRIANGLE + np.array([0, 0, mm / 1000]), [[0, 1, 2]], point_ids=[1, 2, 3])
    return kata.freeform(ch, path, part, source={"name": "lift", "params": {"mm": mm}, "reads": reads}).value


def test_a_read_of_one_step_runs_after_that_step_whatever_the_names() -> None:
    root = lift(kata.Character(), "base", 0, [])
    cap = lift(root, "hair.cap", 10, ["base"])
    band = lift(cap, "accessory.band", 13, [{"part": "hair.cap", "step": "freeform#0"}])
    moved = kata.deform(band, displacements={"base": [[0, 0, 0.001]] * 3})
    assert [r["path"] for r in moved.receipt["requests"]] == ["hair.cap", "accessory.band"]


def test_a_downstream_deform_keeps_a_pending_request() -> None:
    cap = lift(kata.Character(), "hair.cap", 10, [])
    band = lift(cap, "accessory.band", 13, ["hair.cap"])
    local = kata.deform(band, displacements={"accessory.band": [[0, 0, 0.005]] * 3}).value
    moved = kata.deform(local, displacements={"hair.cap": [[0, 0, 0.006]] * 3}).value
    assert [r["path"] for r in kata.recipe(moved)["requests"]] == ["accessory.band"]


def test_revising_the_version_takes_the_new_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ch = triangles(tmp_path, monkeypatch)
    other = tmp_path / "other.glb"
    kata.Character().with_part("skin", kata.Part(ABOVE * 1.5, [[0, 1, 2]], point_ids=[10, 11, 12])).save(other)
    index(tmp_path, monkeypatch, entry(tmp_path / "parts.glb"), entry(other, version=2))
    upgraded = kata.revise(ch, "skin", "asset#0", {"version": 2})
    assert upgraded.part("skin").positions[0, 2] == pytest.approx(0.015)
    was, now = upgraded.receipt["was"], upgraded.receipt["now"]
    assert (was["version"], now["version"]) == (1, 2)
    assert now["sha256"] == entry(other)["sha256"] != was["sha256"]
    file = tmp_path / "up.json"
    same(reopened(upgraded.value, file), upgraded.value)
    body = json.loads(file.read_text())
    body["parts"]["skin"]["recipe"][0]["params"]["version"] = 1
    file.write_text(json.dumps(body))
    file.with_suffix(".cache.glb").unlink(missing_ok=True)
    with pytest.raises(kata.KataError, match="names version 1 but its pinned hash is for version 2"):
        kata.load(file)


def test_an_asset_must_hold_all_its_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "points.bin").write_bytes(
        np.asarray(ABOVE, dtype=np.float32).tobytes() + bytes([0, 0, 1, 0, 2, 0, 0, 0])
    )
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "skin", "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": 44, "uri": "points.bin"}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0.01],
                "max": [0.01, 0.01, 0.01],
            },
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
    }
    file = tmp_path / "split.gltf"
    file.write_text(json.dumps(gltf))
    index(tmp_path, monkeypatch, entry(file, "test/split"))
    with pytest.raises(kata.KataError, match=r"needs files beside it \(points.bin\)"):
        kata.asset(kata.Character(), "skin", "test/split", 1)


def test_replace_keeps_reads_of_the_first_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a = lift(kata.Character(), "a", 10, [])
    b = lift(a, "b", 13, [{"part": "a", "step": "freeform#0"}])
    raw = kata.Character().with_part("a", a.part("a"))
    asset = register(tmp_path, monkeypatch, raw)
    after = kata.asset(b, "a", asset, 1, source_path="a", replace=True).value
    assert kata.recipe(after, "b")["steps"][0]["params"]["reads"] == [{"part": "a", "step": "asset#0"}]
    after.save(tmp_path / "after.json")
    broken = json.loads((tmp_path / "after.json").read_text())
    broken["parts"]["b"]["recipe"][0]["params"]["reads"][0]["step"] = "freeform#0"
    (tmp_path / "broken.json").write_text(json.dumps(broken))
    opened, _ = kata.load(tmp_path / "broken.json")
    with pytest.raises(kata.KataError, match="reads step freeform#0 of a, which a does not have"):
        opened.save(tmp_path / "again.json")


def test_the_format_version_is_checked_before_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ch = triangles(tmp_path, monkeypatch)
    face = ch.part("skin")
    ch = ch.with_part("skin", face.replace(uvs=[[0, 0], [1, 0], [0, 1]]))
    file = tmp_path / "body.json"
    ch.save(file)
    body = json.loads(file.read_text())
    assert any(row["step"] == "fields#1" and row["bytes"] > 0 for row in body["kept"])
    body["version"] = 999
    file.write_text(json.dumps(body))
    with pytest.raises(kata.KataError, match="version 999"):
        kata.load(file)


def test_an_embedded_glb_with_extra_mesh_data_installs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "parts.glb"
    kata.Character().with_part("skin", kata.Part(ABOVE, [[0, 1, 2]], point_ids=[10, 11, 12])).save(file)
    data = file.read_bytes()
    size = int.from_bytes(data[12:16], "little")
    doc = json.loads(data[20 : 20 + size])
    doc["meshes"][0]["extras"] = {"note": "kept on the node"}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    body = len(text).to_bytes(4, "little") + b"JSON" + text + data[20 + size :]
    file.write_bytes(b"glTF" + (2).to_bytes(4, "little") + (12 + len(body)).to_bytes(4, "little") + body)
    index(tmp_path, monkeypatch, entry(file))
    installed = kata.asset(kata.Character(), "skin", "test/parts", 1)
    np.testing.assert_array_equal(installed.part("skin").positions, ABOVE.astype(np.float32))


def test_replace_leaves_binding_parameters_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = kata.Character().with_part("skin", kata.Part(ABOVE, [[0, 1, 2]], point_ids=[10, 11, 12]))
    asset = register(
        tmp_path, monkeypatch, raw.with_part("muscle", kata.Part(TRIANGLE, [[0, 1, 2]], point_ids=[1, 2, 3]))
    )
    muscle = kata.Part(TRIANGLE, [[0, 1, 2]], point_ids=[1, 2, 3])
    ch = kata.freeform(installed(raw, asset), "muscle", muscle, source={"name": "fit", "params": {"p": 1}}).value
    bound = cover(ch, 0.004)
    revised = kata.revise(bound, "muscle", "freeform#0", {"params": {"p": 2}}).value
    revised = kata.freeform(revised, "muscle", muscle).value
    after = kata.asset(revised, "muscle", asset, 1, source_path="muscle", replace=True).value
    assert last(after, "skin")["params"] == last(revised, "skin")["params"]
    thicker = kata.revise(after, "skin", last(after, "skin")["step"], {"settings": {"fat_m": 0.005}}).value
    assert thicker.part("skin").positions[:, 2] * 1000 == pytest.approx([11] * 3)
    same(reopened(thicker, tmp_path / "after.json"), thicker)


def test_a_misnamed_read_in_a_back_read_chain_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = kata.Character().with_part("skin", kata.Part(ABOVE, [[0, 1, 2]], point_ids=[10, 11, 12]))
    fitting = kata.deform(
        installed(raw, register(tmp_path, monkeypatch, raw)), displacements={"skin": [[0, 0, 0.001]] * 3}
    )
    muscle = kata.Part(TRIANGLE, [[0, 1, 2]], point_ids=[20, 21, 22])
    fit = {"name": "fit", "reads": [{"part": "skin", "step": "deform#1"}]}
    bound = cover(kata.freeform(fitting.value, "muscle", muscle, source=fit).value, 0.0)
    file = tmp_path / "chain.json"
    bound.save(file)
    body = json.loads(file.read_text())
    body["parts"]["muscle"]["recipe"][0]["params"]["reads"][0]["step"] = "typo#5"
    file.write_text(json.dumps(body))
    with pytest.raises(kata.KataError, match="typo#5"):
        kata.load(file)
