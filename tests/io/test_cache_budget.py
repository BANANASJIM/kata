"""RAM limits cannot change an evaluation, including after disk reload."""

from __future__ import annotations

import json
import zipfile
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import source
from kata.core import value
from kata.core.store import Entry, LruCache, Store, entry_bytes
from kata.io import native
from tests.core import toy
from tests.io.test_rerun_cache import slow_shift

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.0, 1.5, "16", np.bool_(1), np.nan, np.inf, -np.inf])
def test_invalid_cache_budgets(tmp_path: Path, bad: Any) -> None:  # noqa: ANN401
    with pytest.raises(ValueError, match="max_bytes"):
        LruCache(max_bytes=bad)
    with pytest.raises(ValueError, match="max_bytes"):
        native.DiskCache(tmp_path, max_ram_bytes=bad)
    with pytest.raises(ValueError, match="max_disk_bytes"):
        native.DiskCache(tmp_path, max_disk_bytes=bad)
    with pytest.raises(ValueError, match="max_entries"):
        native._LazyCache({}, max_entries=bad)  # noqa: SLF001


@pytest.mark.parametrize("budget", [4, 32])
def test_replacing_a_disk_result_cannot_resurrect_its_warnings_or_value(tmp_path: Path, budget: int) -> None:
    key = "a" * 64
    store = Store(cache=native.DiskCache(tmp_path, max_ram_bytes=budget))
    old = Entry({"x": kata.Data("old", {"a": np.zeros(4, "u1")})}, {"warnings": ["old"]})
    new = Entry({"x": kata.Data("new", {"a": np.zeros(32, "u1")})}, {"warnings": ["new"]})
    store.put(key, old, elapsed_s=1)
    assert native.DiskCache(tmp_path)[key].warnings == ("old",)
    store.put(key, new, elapsed_s=0)
    assert store.warnings[key, frozenset({"x"})] == ("new",)
    assert store.cached(key, {"x"}) is (new if budget == 32 else None)
    store.put("b" * 64, old, elapsed_s=0)
    assert store.cached(key, {"x"}) is None
    assert not store.has_cached(key, {"x"})
    assert native.DiskCache(tmp_path).get(key) is None


def test_entry_owns_its_output_mapping_and_nested_report(tmp_path: Path) -> None:
    key = "a" * 64
    original = kata.Data(1)
    outputs: dict[str, value.Value] = {"v": original}
    report: dict[str, Any] = {"warnings": ["saved"], "nested": {"count": 1}}
    entry = Entry(outputs, report)
    disk = native.DiskCache(tmp_path, max_ram_bytes=1)
    lazy = native._LazyCache({}, max_bytes=1)  # noqa: SLF001
    caches: list[LruCache | native._LazyCache | native.DiskCache] = [LruCache(max_bytes=1), lazy, disk]
    for cache in caches:
        Store(cache=cache).put(key, entry)
    outputs["v"] = kata.Image(np.zeros(1_000_000, "u1"))
    report["warnings"].append("late")
    report["nested"]["count"] = 2
    with pytest.raises(TypeError):
        entry.outputs["v"] = outputs["v"]  # type: ignore[index]
    with pytest.raises(TypeError):
        entry.report["nested"]["count"] = 3
    for cache in caches:
        assert cache.total_bytes == entry_bytes(cache[key]) == 1
        assert cache[key].outputs["v"] is original
        assert cache[key].warnings == ("saved",)
        assert cache[key].report["nested"]["count"] == 1
    reopened = native.DiskCache(tmp_path)[key]
    assert value.digest(reopened.outputs["v"]) == value.digest(original)
    assert reopened.report == entry.report


def test_ram_admission_replacement_and_lru_order() -> None:
    data = kata.Data(arrays={"x": np.zeros(7, dtype=np.uint16)})
    image = kata.Image(np.ones((2, 3, 4), dtype=np.uint8))
    entry = Entry({"x": data, "y": image})
    size = data.arrays["x"].nbytes + image.pixels.nbytes
    assert entry_bytes(entry) == size
    cache = LruCache({"a": entry, "b": entry}, max_bytes=2 * size)
    assert cache["a"] is entry
    cache["c"] = entry
    assert list(cache) == ["a", "c"]
    cache["c"] = Entry({"x": data})
    assert cache.total_bytes == size + data.arrays["x"].nbytes
    cache["a"] = Entry({"large": kata.Image(np.zeros((64, 64), dtype=np.uint8))})
    assert list(cache) == ["c"]
    assert cache.total_bytes == data.arrays["x"].nbytes
    del cache["c"]
    assert cache.total_bytes == 0


def _state(c: kata.Character) -> tuple[Any, ...]:
    return (
        {slot: value.digest(item) for slot, item in c.values.items()},
        (c.warnings, c.earlier_warnings),
        c.pending,
        {step.id: c._evaluation.fingerprint(step.id) for step in c.recipe.entries},  # noqa: SLF001
        {key: value.digests(entry.outputs, entry.report) for key, entry in c.store.kept.items()},
    )


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("budget", [1, 40, 4096, None])
def test_eviction_preserves_values_warnings_pending_and_fingerprints(
    tmp_path: Path, budget: int | None, *, disk: bool
) -> None:
    lib = toy.library(tmp_path)
    asset = lib.add("base", toy.points(2, 4), kind="geometry", **toy.ABOUT)
    cache = (
        native.DiskCache(tmp_path / "disk", min_write_seconds=0, max_ram_bytes=budget)
        if disk
        else LruCache(max_bytes=budget)
    )
    c = kata.Character(lib, store=Store(cache=cache)).apply(source.load, "base", id="load", value=asset)
    with pytest.warns(kata.StepWarning, match="inspect"):
        c = c.apply(slow_shift, "out", geometry="base", id="warn", delta=1, delay_s=0, warn="inspect")
    c = c.apply(toy.scale, "held", geometry="out", id="fixed", factor=3).freeze("fixed")
    c = c.apply(toy.shift, "out", id="edit", delta=np.array([3, 5]))
    expected = _state(c)
    assert toy.xs(c["out"]) == [6, 10]
    assert toy.xs(c["held"]) == [9, 15]
    assert (c.warnings, c.earlier_warnings) == ((), {"warn: inspect": {"out": ["edit"]}})
    assert c.store.kept
    assert c.store.arrays
    cold = Store(arrays=c.store.arrays, kept=c.store.kept, cache=LruCache(max_bytes=None))
    assert _state(kata.Character(lib, c.recipe, cold)) == expected
    toy.CALLS.clear()
    assert _state(kata.Character(lib, c.recipe, c.store)) == expected
    if disk or budget is None:
        assert toy.CALLS == []
    if budget is not None:
        assert cache.total_bytes <= budget
    if budget == 1:
        assert cache.total_bytes == 0
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")
    disk_root = cache.root if isinstance(cache, native.DiskCache) else False
    assert _state(kata.open(folder, lib, cache=disk_root)) == expected

    missing = kata.Library(tmp_path / "empty")
    pending = kata.Character(missing, c.recipe, c.store)
    assert pending.pending == ["load", "warn", "edit"]
    assert toy.xs(pending["held"]) == [9, 15]
    with pytest.warns(kata.StepWarning):
        again = kata.open(folder, missing, cache=disk_root)
    cold.cache.clear()
    assert _state(again) == _state(pending) == _state(kata.Character(missing, c.recipe, cold))


def test_disk_cache_compresses_meshes_and_reads_stored_npz(tmp_path: Path) -> None:
    side = 160
    y, x = np.indices((side, side))
    points = np.stack([x, y, np.zeros_like(x)], axis=-1).reshape(-1, 3)
    start = (side * y + x)[:-1, :-1].reshape(-1, 1)
    mesh = kata.Geometry.polygons(points, start + np.array([0, 1, side + 1, side]), 4)
    key = value.digest(mesh)
    cache = native.DiskCache(tmp_path, max_ram_bytes=1)
    cache[key] = Entry({"grid": mesh}, {"warnings": ["saved"]})
    source_blob = cache.source_blob(key)
    assert source_blob is not None
    sha, blob = source_blob
    assert cache.total_bytes == 0
    assert value.file_digest(blob) == sha
    with zipfile.ZipFile(blob) as archive:
        assert all(member.compress_type == zipfile.ZIP_DEFLATED for member in archive.infolist())
    legacy = tmp_path / "stored.npz"
    with np.load(blob, allow_pickle=False) as saved:
        columns = dict(saved)
    header = json.loads(str(columns["|"]))
    assert header.pop("digest") == value.digests({"grid": mesh}, {"warnings": ["saved"]})
    assert header.pop("columns") == sorted(columns.keys() - {"|"})
    columns["|"] = np.array(json.dumps(header))
    np.savez(legacy, allow_pickle=False, **columns)
    assert legacy.stat().st_size >= 3 * blob.stat().st_size
    legacy_sha = value.file_digest(legacy)
    legacy.rename(blob.with_name(f"{legacy_sha}.npz"))
    ref = next((tmp_path / "cache").glob(f"*/{key}.ref"))
    for digest in (sha, legacy_sha):
        ref.write_text(digest, encoding="utf-8")
        recovered = cache[key]
        assert recovered.warnings == ("saved",)
        assert value.digest(recovered.outputs["grid"]) == key
        assert cache.total_bytes == 0
        lazy = native._LazyCache.from_folder(ref.parent, blob.parent, max_bytes=1)  # noqa: SLF001
        assert value.digest(lazy[key].outputs["grid"]) == key
        assert key in lazy
        assert lazy.total_bytes == 0
        lazy["new"] = recovered
        assert lazy.total_bytes == 0


@pytest.mark.parametrize("damage", ["kind", "warnings", "extra", "missing", "changed"])
def test_invalid_archive_under_a_matching_file_hash_is_an_optional_cache_miss(tmp_path: Path, damage: str) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("base", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    root = tmp_path / "disk"
    cache = native.DiskCache(root, min_write_seconds=0)
    c = kata.Character(lib, store=Store(cache=cache)).apply(source.load, "m", value=part, id="src")
    key = c._evaluation.fingerprint("src")  # noqa: SLF001
    ref = next((root / "cache").glob(f"*/{key}.ref"))
    blob = root / "blobs" / f"{ref.read_text()}.npz"
    with np.load(blob, allow_pickle=False) as saved:
        columns = dict(saved)
    header = json.loads(str(columns["|"]))
    match damage:
        case "kind":
            header["values"]["value"]["kind"] = []
        case "warnings":
            header["extra"] = {"warnings": [{}]}
        case "extra":
            header["extra"] = ["wrong"]
        case "missing":
            del columns[json.dumps(("value", "point/position"))]
        case "changed":
            columns[json.dumps(("value", "point/position"))][0, 0] += 1
    columns["|"] = np.array(json.dumps(header))
    repacked = tmp_path / "repacked.npz"
    np.savez_compressed(repacked, allow_pickle=False, **columns)
    sha = value.file_digest(repacked)
    bad = blob.with_name(f"{sha}.npz")
    repacked.rename(bad)
    ref.write_text(sha)
    with pytest.raises(ValueError, match="archive"):
        value.load(bad)
    cold = native.DiskCache(root)
    assert cold.subset([key]).get(key) is None
    assert cold.get(key) is None
    assert not Store(cache=cold).has_cached(key, {"value"})
    rebuilt = kata.Character(lib, c.recipe, Store(cache=cold))
    assert value.digest(rebuilt["m"]) == value.digest(c["m"])
    assert rebuilt.warnings == ()
    assert key in rebuilt.store.computed


def test_evaluation_entries_frees_intermediates_and_preserves_cache_purity(tmp_path: Path) -> None:
    import gc  # noqa: PLC0415
    import weakref  # noqa: PLC0415

    created_refs: list[weakref.ref[kata.Data]] = []

    @kata.algorithm.register(id="toy.chain_blob")
    def chain_blob(data: kata.Data, *, step: int) -> tuple[kata.Data, dict[str, int]]:
        arr = data.arrays["buf"] + np.uint8(step)
        out = kata.Data({"step": step}, {"buf": arr})
        created_refs.append(weakref.ref(out))
        return out, {"step": step}

    try:
        lib = toy.library(tmp_path)
        seed = kata.Data({"step": 0}, {"buf": np.zeros(4096, dtype=np.uint8)})
        seed_asset = lib.add("seed", seed, kind="data", **toy.ABOUT)

        # Build a 6-step single-slot chain in one recipe and evaluate under tiny RAM budget (max_bytes=1).
        builder = kata.Character(lib, store=Store(cache=LruCache(max_bytes=1)))
        steps: list[kata.core.character.StepSpec] = [
            (source.load, "blob", {"id": "s0", "value": seed_asset}),
            *((chain_blob, "blob", {"id": f"s{i}", "data": "blob", "step": i}) for i in range(1, 6)),
        ]
        c_small = builder.apply_steps(steps)
        # Only the final node (s5) is retained in Evaluation._entries; all intermediates were freed.
        ev_small = c_small._evaluation  # noqa: SLF001
        assert len(ev_small._entries) == 1  # noqa: SLF001
        assert next(iter(ev_small._entries))[0] == 5  # noqa: SLF001
        assert c_small.store.cache.total_bytes == 0  # type: ignore[attr-defined]
        gc.collect()
        # Intermediates s1..s4 are garbage-collected (not pinned by Character or Evaluation); only final s5 stays alive.
        assert all(ref() is None for ref in created_refs[:4])
        assert created_refs[4]() is c_small["blob"]

        # On-demand intermediate query still works transparently without leaking into Evaluation._entries.
        assert c_small.report("s2") == {"warnings": [], "step": 2}
        assert len(ev_small._entries) == 1  # noqa: SLF001

        # Decision 0033 purity: unbounded cache and DiskCache(max_ram_bytes=1) give bit-identical results & reports.
        c_unbounded = kata.Character(lib, c_small.recipe, Store(cache=LruCache(max_bytes=None)))
        disk_store = Store(cache=native.DiskCache(tmp_path / "disk", min_write_seconds=0, max_ram_bytes=1))
        c_disk = kata.Character(lib, c_small.recipe, disk_store)
        expected_digest = value.digest(c_unbounded["blob"])
        assert value.digest(c_small["blob"]) == expected_digest
        assert value.digest(c_disk["blob"]) == expected_digest
        assert len(c_disk._evaluation._entries) == 1  # noqa: SLF001
        assert c_disk.report("s2") == {"warnings": [], "step": 2}
        assert len(c_disk._evaluation._entries) == 1  # noqa: SLF001
        assert c_small.reports == c_unbounded.reports == c_disk.reports
    finally:
        kata.algorithm.TABLE.pop(("toy.chain_blob", 1), None)
