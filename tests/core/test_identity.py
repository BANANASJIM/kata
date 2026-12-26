"""A step keeps its meaning across cache hits, Library changes and shared-recipe expansion."""

from __future__ import annotations

import json
import runpy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import shading, texture
from kata.algorithms.source import load
from kata.core import evaluate, value
from kata.core.recipe import Recipe
from kata.core.store import Entry, Store
from kata.io import native
from tests.core import toy
from tests.core.test_share_frozen import _build_frozen_preset

if TYPE_CHECKING:
    from pathlib import Path


def _data(c: kata.Character, slot: str) -> Any:  # noqa: ANN401
    item = c[slot]
    assert isinstance(item, kata.Data)
    return item.to_plain()


@pytest.fixture
def functions(tmp_path: Path) -> dict[str, Any]:
    file = tmp_path / "published.py"
    file.write_text("""
import numpy as np
from kata import Data

def pair():
    return {
        "a": Data("A", {"q": np.array([1]), "b|q": np.array([3])}),
        "a|b": Data("B", {"q": np.array([2])}),
    }

def first(*, label="custom", item: Data | None = None):
    return Data(label)

def second(*, label="other", item: Data | None = None):
    return Data(label)

def labels(*, paths, tree, refs, arrays):
    return Data([paths, tree])

def named():
    return {"only": Data(1)}
""")
    return runpy.run_path(str(file))


@pytest.mark.parametrize("workers", [1, 2])
def test_output_labels_warm_cold_and_wave(tmp_path: Path, workers: int) -> None:
    lib = toy.library(tmp_path)
    red = lib.add("red", texture.image_solid(width=1, height=1, color=[1, 0, 0]), kind="image", **toy.ABOUT)
    c = kata.Character(lib)
    x = c.step(load, "x", id="x", value=red)
    y = c.step(load, {"other": "y"}, id="y", value=red)
    z = c.step(load, {"value": "z"}, id="z", value=red)
    cold = kata.Character(lib).apply_steps([y])
    first = c.apply_steps([x])
    assert first.plan(first.recipe.extend([y, z])) == ["y"]
    warm = first.apply_steps([y, z])
    assert warm.receipt.recomputed == ("y",)
    assert value.digest(cold["y"]) == value.digest(warm["y"]) == value.digest(warm["z"])

    wave = evaluate.Evaluation((x, y, z), lib, Store())
    assert {value.digest(item) for item in wave.values(workers=workers).values()} == {red.sha256}
    assert list(wave.executed) == ["x", "y"]

    disk = tmp_path / "cache"
    native.DiskCache(disk, min_write_seconds=0).update(warm.store.cache)
    reopened = kata.Character(lib, warm.recipe, cache=disk)
    assert reopened.plan(reopened.recipe) == []
    assert value.digest(reopened["y"]) == value.digest(reopened["z"]) == red.sha256
    assert not reopened.store.computed


def test_wrong_dict_output_rejected_cold_and_warm(tmp_path: Path, functions: dict[str, Any]) -> None:
    lib = toy.library(tmp_path)
    named = kata.algorithm.publish(lib, functions["named"], id="named", **toy.ABOUT)
    c = kata.Character(lib)
    correct = c.apply(named, {"only": "a"})
    wrong = c.step(named, {"different": "b"}, id="wrong")
    for store in (Store(), correct.store):
        with pytest.raises(kata.Refused, match=r"wrong.*different.*only"):
            evaluate.Evaluation((wrong,), lib, store).entry("wrong")
    part = lib.add("part", toy.points(1), kind="geometry", **toy.ABOUT)
    split = c.apply(toy.split, {"low": "a", "high": "b"}, geometry=part, gap=1)
    with pytest.raises(kata.Refused, match=r"wrong.*other.*high"):
        split.apply(toy.split, {"low": "a", "other": "b"}, id="wrong", geometry=part, gap=1)


@pytest.mark.parametrize("source", ["memory", "saved", "disk", "put", "evicted"])
def test_mismatched_cache_never_supplies_results_or_warnings(tmp_path: Path, source: str) -> None:
    lib = toy.library(tmp_path)
    made = kata.Character(lib).apply(texture.image_solid, "x", id="red", width=1, height=1, color=[1, 0, 0])
    fp = next(iter(made.store.cache))
    wrong = Entry({"other": kata.Data("wrong")}, {"warnings": ["wrong"]})
    saved = tmp_path / "saved"
    native.write(saved, made.recipe, Store(cache={fp: wrong}))
    if source == "saved":
        c = kata.open(saved, lib, cache=False)
    elif source == "disk":
        disk = tmp_path / "disk"
        native.DiskCache(disk)[fp] = wrong
        c = kata.Character(lib, made.recipe, cache=disk)
    else:
        store = Store()
        if source == "memory":
            store.cache[fp] = wrong
        else:
            store.put(fp, wrong)
            if source == "evicted":
                del store.cache[fp]
        c = kata.Character(lib, made.recipe, store)
    assert c.plan(c.recipe) == ["red"]
    assert not kata._preload_previous_finals(c._evaluation)  # noqa: SLF001
    receipt = kata.save(c, tmp_path / "copy")
    assert receipt.cached == 0
    assert receipt.warnings == ()
    assert receipt.recomputed == ()
    assert c.warnings == ()
    assert value.digest(c["x"]) == value.digest(made["x"])
    assert c.store.computed == {fp: {"value"}}
    assert c.warnings == ()
    assert "not cached" in kata.save(made, saved).note


def test_frozen_output_mismatch_is_refused_before_cache_lookup(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "x", id="src", value=part).freeze("src")
    c = c.apply(toy.shift, "x", delta=1)
    wrong = c.recipe.revise("src", writes={"other": "x"})
    with pytest.raises(kata.Refused, match=r"src.*other.*kept.*value"):
        c.plan(wrong)
    shared = c.share("frozen", include_frozen=True, **toy.ABOUT)
    shared.content["entries"][0]["writes"] = {"other": "x"}
    broken = lib.add("broken", shared.content, kind="recipe", **toy.ABOUT)
    with pytest.raises(kata.Refused, match=r"use/src.*other.*kept.*value"):
        c.use(broken, id="use", prefix="copy")


def test_agent_builtin_collision(tmp_path: Path, functions: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    lib = toy.library(tmp_path)
    builtin = texture.image_solid
    custom = kata.algorithm.publish(lib, functions["first"], id=builtin.id, **toy.ABOUT)
    asset = lib.get(builtin.id)
    c = kata.Character(lib).apply(custom, "a", id="mine")
    assert _data(c, "a") == "custom"
    assert _data(c.revise("mine", label="ok"), "a") == "ok"
    both = c.apply(builtin, "b", id="builtin", width=1, height=1, color=[1, 0, 0])
    encoded = both.recipe.to_json()
    assert encoded["entries"][0]["origin"] == "library"
    assert "origin" not in encoded["entries"][1]
    assert Recipe.from_json(encoded) == both.recipe
    encoded["entries"][0]["origin"] = "unknown"
    with pytest.raises(kata.Refused, match=r"mine.*origin"):
        Recipe.from_json(encoded)
    with pytest.raises(kata.Refused, match=r"Algorithm.*library.get"):
        kata.spec(builtin.id, library=lib)
    assert kata.spec(asset) == kata.spec(custom) != kata.spec(builtin)
    assert _data(kata.Character(lib).apply(asset, "a"), "a") == "custom"

    other = kata.Library(tmp_path / "other")
    kata.algorithm.publish(other, functions["second"], id=builtin.id, **toy.ABOUT)
    for absent in (kata.Library(tmp_path / "empty"), other):
        cold = kata.Character(absent, both.recipe)
        warm = kata.Character(absent, both.recipe, both.store)
        assert cold.pending == warm.pending == ["mine"]
        assert cold.warnings == warm.warnings
        assert cold.values.keys() == warm.values.keys() == {"b"}

    key = (builtin.id, builtin.version)
    monkeypatch.setitem(kata.algorithm.TABLE, key, replace(builtin, sha256="f" * 64))
    assert both.plan(both.recipe) == ["builtin"]
    assert both.changed(both.recipe).receipt.recomputed == ("builtin",)
    monkeypatch.delitem(kata.algorithm.TABLE, key)
    removed = kata.Character(lib, both.recipe, both.store)
    assert removed.pending == ["builtin"]
    assert evaluate.reachable_fingerprints_for_gc(both.recipe, None) is None
    assert removed.values.keys() == {"a"}
    assert _data(removed, "a") == "custom"


def test_code_entry_is_identity(tmp_path: Path, functions: dict[str, Any]) -> None:
    store = Store()
    libraries = [kata.Library(tmp_path / str(i)) for i in range(4)]
    first, second, live, declared = libraries
    a = kata.algorithm.publish(first, functions["first"], id="op", **toy.ABOUT)
    b = kata.algorithm.publish(second, functions["second"], id="op", **toy.ABOUT)
    c = kata.algorithm.publish(live, functions["first"], id="op", live=("item",), **toy.ABOUT)
    assert len({a.sha256, b.sha256, c.sha256}) == 3
    d = kata.algorithm.publish(declared, functions["first"], id="op", slot_parameters={"label": None}, **toy.ABOUT)
    assert d.sha256 != a.sha256
    assert a.function is c.function is d.function
    results = [kata.Character(lib, store=store).apply(lib.get("op"), "x") for lib in libraries]
    assert [_data(r, "x") for r in results] == ["custom", "other", "custom", "custom"]
    assert len(store.cache) == 4
    for lib in libraries[1:]:
        assert lib.lacking(first.get("op").ref)
        assert kata.Character(lib, results[0].recipe, store).pending == ["op"]

    path = first.roots[0] / "op/1/asset.json"
    meta = json.loads(path.read_text())
    meta["extra"]["entry"] = "second"
    path.write_text(json.dumps(meta))
    with pytest.raises(kata.Refused, match="sha256"):
        first.get("op")


def test_prefix_spares_assets_and_labels(tmp_path: Path, functions: dict[str, Any]) -> None:
    lib = toy.library(tmp_path)
    red = lib.add("image/red", texture.image_solid(width=1, height=1, color=[1, 0, 0]), kind="image", **toy.ABOUT)
    tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    part = lib.add("part", tri, kind="geometry", **toy.ABOUT)
    label = kata.algorithm.publish(lib, functions["first"], id="label", **toy.ABOUT)
    piece = (
        kata.Character(lib)
        .apply(load, red.id, id="red", value=red)
        .apply(load, "part", value=part)
        .apply(shading.material_set, "material/paint", open_pbr={"base_color": {"image": red.id}})
        .apply(shading.assign_material, "part", material="material/outer")
        .apply(label, "label", label=red.id)
    )
    shared = piece.share("piece", outer={"material/outer": {"default": "material/paint"}}, **toy.ABOUT)
    pair = kata.Character(lib)
    for side in ("Left", "Right"):
        pair = pair.use(shared, id=side, prefix=side, outer={"material/outer": f"material/{side}/paint"})
    assert not pair.pending
    nested = kata.Character(lib).use(pair.share("pair", **toy.ABOUT), id="nested", prefix="both")
    for side in ("Left", "Right"):
        prefix = f"both/{side}"
        path = f"image/{prefix}/red"
        assert value.digest(nested[path]) == red.sha256
        assert _data(nested, f"{prefix}/label") == red.id
        assert _data(nested, f"material/{prefix}/paint")["open_pbr"]["base_color"]["image"] == path
        mesh = nested[f"{prefix}/part"]
        assert isinstance(mesh, kata.Geometry)
        assert mesh.whole["materials"] == (f"material/{prefix}/paint",)
    assert not nested.pending


def test_declared_paths_skip_nested_asset_and_store_references(tmp_path: Path, functions: dict[str, Any]) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1), kind="geometry", **toy.ABOUT)
    op = kata.algorithm.publish(
        lib,
        functions["labels"],
        id="labels",
        slot_parameters={"paths": None, "tree": "slot", "refs": "asset", "arrays": "store"},
        **toy.ABOUT,
    )
    c = kata.Character(lib).apply(load, "part", value=part)
    c = c.apply(
        op, "result", paths=["part", "other"], tree=[{"slot": "part", "text": "part"}], refs=[part], arrays=np.arange(3)
    )
    ref = c.steps[-1].parameters["arrays"]
    shared = c.share("with_array", outer={ref["store"]: {"default": "elsewhere"}}, **toy.ABOUT)
    used = kata.Character(lib).use(shared, prefix="copy")
    assert used.steps[-1].parameters["arrays"] == ref
    assert used.steps[-1].parameters["refs"] == (part.ref,)
    assert _data(used, "copy/result") == [["copy/part", "other"], [{"slot": "copy/part", "text": "part"}]]


@kata.algorithm.register(id="toy.positions")
def _positions(items: list[kata.Geometry]) -> kata.Data:
    toy.CALLS.append("positions")
    return kata.Data([toy.xs(item) for item in items])


def test_gc_reachability_matches_evaluator(tmp_path: Path) -> None:
    base = toy.bone_and_muscle(tmp_path).freeze("bind")
    lib = base.library
    stale = base.recipe.revise("thin", sha256="0" * 64)
    shared = base.share("piece", stale, include_frozen=True, **toy.ABOUT)
    used = kata.Character(lib).use(shared, id="u", prefix="p")
    used = used.apply(toy.scale, "p/B", id="stretch", factor=2)
    missing = kata.Library(tmp_path / "absent").add("missing", toy.points(100), kind="geometry", **toy.ABOUT)
    with pytest.warns(kata.StepWarning, match="missing"):
        used = used.apply(load, "p/B", id="missing", value=missing)
    used = used.apply(_positions, "xs", items=[kata.At("p/M", "u/thin"), kata.Live("p/M"), lib.get("bone")])
    assert _data(used, "xs") == [[0.8, 10.8], [0.8, 20.8], [0.0, 10.0]]
    assert used.pending == ["missing"]
    ev = used._evaluation  # noqa: SLF001
    assert sum(name == "u/thin" for name, _ in ev.reachable) == 2
    expected = ev.reachable_fingerprints()
    toy.CALLS.clear()
    folder = tmp_path / "saved"
    kata.save(used, folder, cache="all")
    kata.gc(folder, library=lib, min_age_seconds=0)
    assert set(native.read(folder)[1].cache) == expected - set(base.store.kept)
    assert not toy.CALLS
    assert evaluate.reachable_fingerprints_for_gc(used.recipe, lib) == expected
    assert evaluate.reachable_fingerprints_for_gc(used.recipe, None) is None
    assert evaluate.reachable_fingerprints_for_gc(used.recipe, kata.Library(tmp_path / "empty")) is None
    assert evaluate.reachable_fingerprints_for_gc(stale, lib) == base._evaluation.reachable_fingerprints()  # noqa: SLF001
    assert evaluate.reachable_fingerprints_for_gc(stale, None) is None


def test_gc_uses_current_builtin_without_library_when_inputs_are_known(tmp_path: Path) -> None:
    c = kata.Character(toy.library(tmp_path)).apply(texture.image_solid, "x", width=1, height=1, color=[1, 0, 0])
    stale = c.recipe.revise("image_solid", sha256="0" * 64)
    assert evaluate.reachable_fingerprints_for_gc(stale, None) == set(c.store.cache)


@pytest.mark.parametrize("mode", ["none", "reachable", "all", "disk"])
@pytest.mark.parametrize("pair", [False, True])
def test_array_owners_survive_output_delimiters(
    tmp_path: Path, functions: dict[str, Any], mode: Literal["none", "reachable", "all", "disk"], *, pair: bool
) -> None:
    lib = toy.library(tmp_path)
    c = kata.Character(lib, cache=False)
    if pair:
        op = kata.algorithm.publish(lib, functions["pair"], id="pair", **toy.ABOUT)
        made = c.apply(op, {"a": "left", "a|b": "right"}, id="make")
    else:
        made = c.apply(texture.image_solid, {"output|one": "left"}, id="make", width=1, height=1, color=[1, 0, 0])
    expected = {name: value.digest(item) for name, item in made.values.items()}
    warm = kata.Character(lib, made.recipe, Store(cache=dict(made.store.cache)))
    assert {name: value.digest(item) for name, item in warm.values.items()} == expected
    assert not warm.store.computed

    folder = tmp_path / mode
    if mode == "disk":
        native.DiskCache(folder, min_write_seconds=0).update(made.store.cache)
        opened = kata.Character(toy.library(tmp_path), made.recipe, cache=folder)
    else:
        kata.save(made, folder, cache=mode)
        opened = kata.open(folder, toy.library(tmp_path), cache=False)
    assert opened.plan(opened.recipe) == (["make"] if mode == "none" else [])
    assert kata._preload_previous_finals(opened._evaluation) is (mode != "none")  # noqa: SLF001
    assert {name: value.digest(item) for name, item in opened.values.items()} == expected
    assert bool(opened.store.computed) is (mode == "none")
    assert opened.pending == []
    assert opened.warnings == ()


def test_shared_frozen_array_owners_survive_output_delimiters(tmp_path: Path, functions: dict[str, Any]) -> None:
    lib = toy.library(tmp_path)
    op = kata.algorithm.publish(lib, functions["pair"], id="pair", **toy.ABOUT)
    made = kata.Character(lib).apply(op, {"a": "left", "a|b": "right"}).freeze("pair")
    shared = made.share("frozen", include_frozen=True, **toy.ABOUT)
    used = kata.Character(toy.library(tmp_path)).use(shared)
    assert {k: value.digest(v) for k, v in used.values.items()} == {k: value.digest(v) for k, v in made.values.items()}


@pytest.mark.parametrize("namespace", ["image", "material"])
def test_required_outer_read_only_by_declared_parameter(tmp_path: Path, namespace: str) -> None:
    lib = toy.library(tmp_path)
    red, blue = f"{namespace}/red", f"{namespace}/blue"
    c = kata.Character(lib)
    if namespace == "image":
        piece = c.apply(shading.material_set, "material/paint", open_pbr={"base_color": {"image": red}})
    else:
        tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
        part = lib.add("part", tri, kind="geometry", **toy.ABOUT)
        piece = c.apply(load, "G", value=part).apply(shading.assign_material, "G", material=red)
    shared = piece.share("required", outer={red: {}}, **toy.ABOUT)
    with pytest.raises(kata.Refused, match=rf"part.*outer slot '{red}'"):
        c.use(shared, id="part", prefix="Left")
    used = c.use(shared, prefix="Left", outer={red: blue})
    if namespace == "image":
        assert _data(used, "material/Left/paint")["open_pbr"]["base_color"]["image"] == blue
    else:
        mesh = used["Left/G"]
        assert isinstance(mesh, kata.Geometry)
        assert mesh.whole["materials"] == (blue,)


@pytest.mark.parametrize("sequence", [False, True])
def test_gc_without_library_keeps_fallback_behind_missing_asset(tmp_path: Path, *, sequence: bool) -> None:
    lib = toy.library(tmp_path)
    absent = toy.library(tmp_path / "other").add("missing", toy.points(50), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib)
    if sequence:
        base = c.apply(texture.image_solid, "B", id="fallback", width=1, height=1, color=[1, 0, 0])
        writer = base.step(_positions, "B", id="pending", items=[absent])
    else:
        part = lib.add("part", toy.points(5), kind="geometry", **toy.ABOUT)
        base = c.apply(load, "B", id="fallback", value=part)
        writer = base.step(load, "B", id="pending", value=absent)
    with pytest.warns(kata.StepWarning, match="pending"):
        active = base.apply_steps([writer])
    if not sequence:
        active = active.apply(toy.shift, "B", id="final", delta=2)
        assert toy.xs(active["B"]) == [7]
    expected = set(active.store.cache)
    active.store.cache["f" * 64] = Entry({"value": kata.Data(0)})
    folder = tmp_path / "saved"
    kata.save(active, folder, cache="all")
    assert kata.gc(folder, min_age_seconds=0)["removed_cache_refs"] == 0
    assert set(native.read(folder)[1].cache) == set(active.store.cache)
    assert kata.gc(folder, library=lib, min_age_seconds=0)["removed_cache_refs"] == 1
    with pytest.warns(kata.StepWarning, match="pending"):
        reopened = kata.open(folder, lib, cache=False)
    assert set(reopened.store.cache) == expected
    assert reopened.plan(reopened.recipe) == []
    assert reopened.pending == ["pending"]
    assert value.digest(reopened["B"]) == value.digest(active["B"])


@pytest.mark.parametrize("values", [{"": None}, []])
def test_malformed_kept_header_names_companion(tmp_path: Path, values: object) -> None:
    f, shared, sha = _build_frozen_preset(tmp_path)
    used = kata.Character(f.library).use(shared)
    archive = f.library.roots[0] / "kept" / sha / "1/content.npz"
    original = archive.read_bytes()
    with np.load(archive, allow_pickle=False) as saved:
        header = json.loads(str(saved["|"]))
    header["values"] = values
    np.savez_compressed(archive, allow_pickle=False, **{"|": np.array(json.dumps(header))})
    for store in (Store(), used.store):
        with pytest.raises(kata.Refused, match=rf"kept/{sha} version 1"):
            _ = kata.Character(f.library, used.recipe, store).values
    archive.write_bytes(original)
    assert toy.xs(kata.Character(f.library, used.recipe, used.store)["M"]) == [14, 24]


@pytest.mark.parametrize(("key", "bad"), [("live", None), ("live", "item"), ("slot_parameters", []), ("entry", [])])
def test_malformed_code_metadata_names_asset(tmp_path: Path, functions: dict[str, Any], key: str, bad: object) -> None:
    lib = toy.library(tmp_path)
    kata.algorithm.publish(lib, functions["first"], id="op", **toy.ABOUT)
    path = lib.roots[0] / "op/1/asset.json"
    meta = json.loads(path.read_text())
    meta["extra"][key] = bad
    path.write_text(json.dumps(meta))
    with pytest.raises(kata.Refused, match=rf"op version 1.*{key}"):
        lib.get("op")


def test_corrupt_compressed_header_is_refused_behind_cached_writer(tmp_path: Path) -> None:
    f, shared, sha = _build_frozen_preset(tmp_path, warn="real", array_offset=True)
    with pytest.warns(kata.StepWarning, match="real"):
        used = kata.Character(f.library).use(shared)
    archive = f.library.roots[0] / "kept" / sha / "1/content.npz"
    damaged = bytearray(archive.read_bytes())
    damaged[len(damaged) // 2] ^= 1
    archive.write_bytes(damaged)
    with pytest.raises(kata.Refused, match=rf"kept/{sha} version 1"):
        _ = kata.Character(f.library, used.recipe, used.store).values


def _write_unversioned_archive(file: Path, name: str, item: value.Value) -> None:
    meta, arrays = value.pack(item)
    header = {"values": {name: meta}, "extra": None}
    columns = {f"{name}|{key}": column for key, column in arrays.items()}
    columns["|"] = np.array(json.dumps(header))
    np.savez_compressed(file, allow_pickle=False, **columns)


@pytest.mark.parametrize("mode", ["none", "store", "disk", "reachable", "all"])
def test_value_asset_format_checked_before_cache(
    tmp_path: Path, mode: Literal["none", "store", "disk", "reachable", "all"]
) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(5, 10), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "B", id="source", value=part).apply(toy.shift, "B", id="move", delta=2)
    folder, disk = tmp_path / "saved", tmp_path / "disk"
    if mode == "disk":
        kata.save(c, folder, cache="none")
        native.DiskCache(disk, min_write_seconds=0).update(c.store.cache)
    elif mode != "store":
        kata.save(c, folder, cache=mode)

    def reopen() -> kata.Character:
        if mode == "store":
            return kata.Character(lib, c.recipe, Store(cache=dict(c.store.cache)))
        return kata.open(folder, toy.library(tmp_path), cache=disk if mode == "disk" else False)

    current = reopen()
    assert toy.xs(current["B"]) == [7, 12]
    assert bool(current.store.computed) is (mode == "none")
    archive = lib.roots[0] / "part/1/content.npz"
    original = archive.read_bytes()
    _write_unversioned_archive(archive, "", part.content)
    assert json.loads(archive.with_name("asset.json").read_text())["sha256"] == value.digest(part.content)
    with pytest.raises(kata.Refused, match=r"part version 1.*[Rr]ebuild"):
        _ = reopen().values
    archive.write_bytes(original)
    assert toy.xs(reopen()["B"]) == [7, 12]


def test_local_freeze_format_error_names_kept_value_and_blob(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(5, 10), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "B", id="source", value=part).freeze("source")
    folder = tmp_path / "saved"
    kata.save(c, folder)
    sha = next(iter(c.store.kept))
    archive = tmp_path / "old.npz"
    _write_unversioned_archive(archive, "value", part.content)
    digest = value.file_digest(archive)
    blob = folder / "blobs" / f"{digest}.npz"
    archive.rename(blob)
    (folder / "kept" / f"{sha}.ref").write_text(digest)
    with pytest.raises(kata.Refused) as refused:
        kata.open(folder, lib, cache=False)
    assert sha in str(refused.value)
    assert str(blob) in str(refused.value)


@pytest.mark.parametrize("mode", ["cold", "store", "disk"])
def test_raw_numpy_companion_is_refused_by_name(tmp_path: Path, mode: str) -> None:
    f, shared, sha = _build_frozen_preset(tmp_path)
    used = kata.Character(f.library).use(shared)
    folder, disk = tmp_path / "saved", tmp_path / "disk"
    kata.save(used, folder, cache="none")
    native.DiskCache(disk, min_write_seconds=0).update(used.store.cache)
    archive = f.library.roots[0] / "kept" / sha / "1/content.npz"
    with archive.open("wb") as stream:
        np.save(stream, np.arange(5), allow_pickle=False)

    def reopen() -> kata.Character:
        if mode == "store":
            return kata.Character(f.library, used.recipe, used.store)
        return kata.open(folder, toy.library(tmp_path), cache=disk if mode == "disk" else False)

    with pytest.raises(kata.Refused, match=rf"kept/{sha} version 1"):
        _ = reopen().values


def test_cached_result_cannot_hide_missing_array_payload(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(5, 10), kind="geometry", **toy.ABOUT)
    made = kata.Character(lib).apply(load, "B", value=part).apply(toy.shift, "B", delta=2)
    archive = lib.roots[0] / "part/1/content.npz"
    with np.load(archive, allow_pickle=False) as saved:
        header = saved["|"]
    np.savez_compressed(archive, allow_pickle=False, **{"|": header})
    for store in (made.store, Store()):
        with pytest.raises(kata.Refused, match=r"part version 1.*[Rr]ebuild"):
            _ = kata.Character(lib, made.recipe, store).values
