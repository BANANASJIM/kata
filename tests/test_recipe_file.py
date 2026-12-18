"""A recipe file keeps the recipe from versioned assets; rebuilding it from nothing equals continuous editing."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_body_layers import patch
from tests.test_muscle_profile import PROFILE
from tests.test_muscle_shape import scene

TRIANGLE = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]])
ABOVE = TRIANGLE + np.array([0, 0, 0.01])


def register(folder: Path, monkeypatch: pytest.MonkeyPatch, raw: kata.Character, asset: str = "test/parts") -> str:
    """Save the raw parts as one asset file and point the local index at it."""
    file = folder / "parts.glb"
    raw.save(file)
    entry = {
        "name": asset,
        "kind": "asset",
        "path": file.name,
        "id": asset,
        "version": 1,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "license": "test",
    }
    index = folder / "index.json"
    index.write_text(json.dumps({"resources": [entry]}))
    monkeypatch.setenv("KATA_LOCAL_INDEX", str(index))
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
    assert steps[0] == {"op": "asset", "params": {"asset_id": "test/parts", "version": 1, "source_path": "skin"}}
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
    bound = cover(kata.freeform(fitting.value, "muscle", muscle, source=fit).value, 0.0)
    assert bound.part("skin").positions[:, 2] * 1000 == pytest.approx([11] * 3)
    same(reopened(bound, tmp_path / "body.json"), bound)
