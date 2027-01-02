"""Persistent DiskCache, 0033 equivalence, concurrent reads, and kata.save() -> Receipt."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import shutil
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata import system
from kata.algorithms import shape, source
from kata.core import value
from kata.core.store import Entry, LruCache, Store
from kata.io import native
from tests.core import toy

if TYPE_CHECKING:
    from multiprocessing.queues import Queue
    from multiprocessing.synchronize import Barrier
    from pathlib import Path


@kata.algorithm.register(id="toy.slow_shift")
def slow_shift(
    geometry: kata.Geometry,
    *,
    delta: float,
    delay_s: float = 0.04,
    warn: str = "",
    fail_if_delta: float | None = None,
) -> tuple[kata.Geometry, dict[str, Any]]:
    toy.CALLS.append(f"slow_shift:{delta}")
    if fail_if_delta is not None and delta == fail_if_delta:
        msg = f"old algorithm must never run for delta={delta}"
        raise RuntimeError(msg)
    if delay_s > 0:
        time.sleep(delay_s)
    moved = geometry.replace(point={"position": geometry.point["position"] + [delta, 0.0, 0.0]})
    return moved, {"delta": delta, "warnings": [warn] if warn else []}


def _stamp_dir(root: Path) -> Path:
    return root / "cache" / native._stamp_hash()  # noqa: SLF001


def _mp_disk_cache_worker(
    config: tuple[str, str, int],
    barrier: Barrier,
    queue: Queue[dict[str, Any]],
) -> None:
    lib_root_s, cache_root_s, worker_id = config
    lib = kata.Library(lib_root_s)
    mesh = lib.get("base")
    cache = native.DiskCache(cache_root_s, min_write_seconds=0.0)
    store = Store(cache=cache)

    c = kata.Character(lib, store=store).apply(source.load, "m", id="load", value=mesh)
    c = c.apply(
        shape.transform,
        "m",
        id="shared_step",
        matrix=[[1, 0, 0, 1.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    )
    barrier.wait()
    dx = float(worker_id + 1)
    c = c.apply(
        shape.transform,
        "m",
        id=f"branch_{worker_id}",
        matrix=[[1, 0, 0, dx], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    )
    barrier.wait()
    # Read another worker's entry via O(1) direct disk lookup on an already-open DiskCache.
    peer_dx = float(((worker_id + 1) % 4) + 1)
    peer = c.at("shared_step").apply(
        shape.transform,
        "m",
        id="peer_read",
        matrix=[[1, 0, 0, peer_dx], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    )
    geom = peer["m"]
    assert isinstance(geom, kata.Geometry)
    queue.put({"worker": worker_id, "x0": float(geom.point["position"][0, 0]), "peer_ran": peer.receipt.recomputed})


def test_disk_cache_layout_o1_lookup_and_30ms_write_through_threshold(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    cache_root = tmp_path / "disk_cache"

    # Run 1: fast step (< 30 ms) stays RAM-only; slow step (>= 30 ms) writes atomically to disk.
    c1 = kata.Character(lib, cache=cache_root)
    c1 = c1.apply(source.load, "M", id="load_m", value=part)
    c1 = c1.apply(slow_shift, "M", id="fast", delta=1.0, delay_s=0.0)
    c1 = c1.apply(slow_shift, "M", id="slow", delta=2.0, delay_s=0.045)

    fast_fp = c1._evaluation.fingerprint("fast")  # noqa: SLF001
    slow_fp = c1._evaluation.fingerprint("slow")  # noqa: SLF001
    stamp_dir = _stamp_dir(cache_root)

    assert fast_fp in c1.store.cache  # RAM hit
    assert not (stamp_dir / f"{fast_fp}.ref").exists()  # below 30 ms -> not persisted
    assert (stamp_dir / f"{slow_fp}.ref").is_file()  # >= 30 ms -> persisted
    assert list((cache_root / "blobs").glob("*.npz"))
    # Strictly 0033-pure: never creates arrays/ or kept/ inside DiskCache root.
    assert not (cache_root / "arrays").exists()
    assert not (cache_root / "kept").exists()

    # Sibling DiskCache sees newly written refs immediately via O(1) lookup without startup scanning.
    reader = native.DiskCache(cache_root)
    assert slow_fp in reader
    assert fast_fp not in reader
    sibling_writer = native.DiskCache(cache_root, min_write_seconds=0.0)
    sibling_fp = "a" * 64
    sibling_writer.record(sibling_fp, Entry({"value": toy.points(9, 10)}), elapsed_s=0.05)
    assert sibling_fp in reader
    assert toy.xs(reader[sibling_fp].outputs["value"]) == [9.0, 10.0]

    # Run 2 (fresh Character against same cache_root): slow step hits DiskCache; fast step recomputes.
    toy.CALLS.clear()
    c2 = kata.Character(lib, cache=cache_root)
    c2 = c2.apply(source.load, "M", id="load_m", value=part)
    c2 = c2.apply(slow_shift, "M", id="fast", delta=1.0, delay_s=0.0)
    c2 = c2.apply(slow_shift, "M", id="slow", delta=2.0, delay_s=0.045)
    assert toy.xs(c2["M"]) == [4.0, 5.0]
    assert toy.CALLS == ["slow_shift:1.0"]  # slow_shift:2.0 came from DiskCache!
    assert slow_fp not in c2.store.computed
    assert fast_fp in c2.store.computed


def test_disk_cache_cold_vs_warm_0033_equivalence_and_corrupt_degradation(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    cache_root = tmp_path / "disk_cache"

    def _build(*, cache: Path | bool) -> kata.Character:
        c = kata.Character(lib, cache=cache)
        c = c.apply(source.load, "M", id="load_m", value=part)
        c = c.apply(slow_shift, "M", id="s1", delta=1.0, delay_s=0.045, warn="check seam")
        return c.apply(slow_shift, "M", id="s2", delta=3.0, delay_s=0.045)

    # Populate DiskCache.
    with pytest.warns(kata.StepWarning, match="check seam"):
        first = _build(cache=cache_root)

    # Warm vs cold builds produce identical values, warnings, and pending status.
    toy.CALLS.clear()
    with pytest.warns(kata.StepWarning, match="check seam"):
        warm = _build(cache=cache_root)
    assert toy.CALLS == []
    with pytest.warns(kata.StepWarning, match="check seam"):
        cold = _build(cache=False)

    assert warm.pending == cold.pending == []
    assert warm.earlier_warnings == cold.earlier_warnings == {"s1: check seam": {"M": ["s2"]}}
    assert value.digest(warm["M"]) == value.digest(cold["M"]) == value.digest(first["M"])

    # Corrupt ref & bit-flipped blob degrade cleanly to cache misses and recompute the exact same result.
    s1_fp = first._evaluation.fingerprint("s1")  # noqa: SLF001
    s2_fp = first._evaluation.fingerprint("s2")  # noqa: SLF001
    stamp_dir = _stamp_dir(cache_root)
    (stamp_dir / f"{s1_fp}.ref").write_text("not-a-sha256", encoding="utf-8")
    s2_sha = (stamp_dir / f"{s2_fp}.ref").read_text(encoding="utf-8").strip()
    s2_blob = cache_root / "blobs" / f"{s2_sha}.npz"
    raw = bytearray(s2_blob.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    s2_blob.write_bytes(bytes(raw))

    toy.CALLS.clear()
    with pytest.warns(kata.StepWarning, match="check seam"):
        recovered = _build(cache=cache_root)
    assert toy.CALLS == ["slow_shift:1.0", "slow_shift:3.0"]
    assert value.digest(recovered["M"]) == value.digest(cold["M"])

    # 0033 invariant: deleting the source asset makes steps pending even though DiskCache still holds blobs!
    shutil.rmtree(lib.roots[0] / "part")
    warm_pending = kata.Character(kata.Library(lib.roots[0]), first.recipe, cache=cache_root)
    cold_pending = kata.Character(kata.Library(lib.roots[0]), first.recipe, cache=False)
    assert warm_pending.pending == cold_pending.pending == ["load_m", "s1", "s2"]
    assert warm_pending.warnings == cold_pending.warnings
    assert dict(warm_pending.values) == dict(cold_pending.values) == {}


def test_disk_cache_concurrent_multiprocess_reads_and_writes(tmp_path: Path) -> None:
    lib_root = tmp_path / "lib"
    cache_root = tmp_path / "disk_cache"
    lib = kata.Library(lib_root)
    tri = kata.Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    lib.add("base", tri, kind="geometry", source="test", author="test", license="MIT")

    workers = 4
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(workers)
    queue: Queue[dict[str, Any]] = ctx.Queue()
    procs = [
        ctx.Process(target=_mp_disk_cache_worker, args=((str(lib_root), str(cache_root), i), barrier, queue))
        for i in range(workers)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=120)
        assert proc.exitcode == 0

    results = [queue.get(timeout=5) for _ in range(workers)]
    for item in results:
        expected_x0 = 1.0 + float(((item["worker"] + 1) % workers) + 1)
        assert item["x0"] == pytest.approx(expected_x0)
        assert item["peer_ran"] == ()
    assert not list(cache_root.rglob("*.tmp"))


def test_disk_cache_lazy_soft_cap_pruning_and_expired_stamps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Under soft cap: recent sibling stamp dirs (< 7 days) stay intact, while > 7-day-old stamps are pruned.
    under_root = tmp_path / "under_cap"
    recent_sibling = under_root / "cache" / "1111111111111111"
    recent_sibling.mkdir(parents=True)
    recent_ref = recent_sibling / f"{'1' * 64}.ref"
    recent_ref.write_text("2" * 64, encoding="utf-8")
    recent_ts = time.time() - 300.0  # 5 minutes old (< 7 days)
    os.utime(recent_ref, (recent_ts, recent_ts))
    os.utime(recent_sibling, (recent_ts, recent_ts))

    ancient_sibling = under_root / "cache" / "2222222222222222"
    ancient_sibling.mkdir(parents=True)
    ancient_ref = ancient_sibling / f"{'3' * 64}.ref"
    ancient_ref.write_text("4" * 64, encoding="utf-8")
    ancient_ts = time.time() - 10 * 24 * 3600.0  # 10 days old (> 7 days)
    os.utime(ancient_ref, (ancient_ts, ancient_ts))
    os.utime(ancient_sibling, (ancient_ts, ancient_ts))

    under_cache = native.DiskCache(
        under_root,
        max_disk_bytes=10 * 1024 * 1024,
        min_write_seconds=0.0,
        prune_grace_seconds=0.0,
    )
    under_cache.record("5" * 64, Entry({"value": toy.points(1, 2)}), elapsed_s=0.1)
    under_cache._prune_disk()  # noqa: SLF001
    assert recent_sibling.is_dir()
    assert recent_ref.is_file()
    assert not ancient_sibling.exists()

    # Read-only touch PermissionError on DiskCache hit never crashes reads.
    def _deny_touch(_path: Path) -> bool:
        msg = "read-only cache mount"
        raise PermissionError(msg)

    monkeypatch.setattr(native, "_touch", _deny_touch)
    ro_reader = native.DiskCache(under_root)
    assert toy.xs(ro_reader["5" * 64].outputs["value"]) == [1.0, 2.0]
    monkeypatch.undo()

    # 2. Over soft cap (48 KiB): stale stamp dir AND oldest current-stamp refs are pruned down to target.
    cache_root = tmp_path / "prune_cache"
    stale_dir = cache_root / "cache" / "0000000000000000"
    stale_dir.mkdir(parents=True)
    (stale_dir / f"{'1' * 64}.ref").write_text("2" * 64, encoding="utf-8")

    cache = native.DiskCache(
        cache_root,
        max_disk_bytes=48 * 1024,
        min_write_seconds=0.0,
        prune_grace_seconds=0.0,
    )
    rng = np.random.default_rng(0)
    keys = [f"{i:064x}" for i in range(6)]
    for idx, key in enumerate(keys):
        payload = kata.Data(None, {"arr": rng.random(4096, dtype=np.float64)})
        cache.record(key, Entry({"value": payload}), elapsed_s=0.1)
        ref_file = _stamp_dir(cache_root) / f"{key}.ref"
        if ref_file.exists():
            ts = time.time() - (len(keys) - idx) * 10.0
            os.utime(ref_file, (ts, ts))

    assert not stale_dir.exists()
    remaining_refs = list(_stamp_dir(cache_root).glob("*.ref"))
    assert 0 < len(remaining_refs) < len(keys)
    assert (_stamp_dir(cache_root) / f"{keys[-1]}.ref").is_file()


def test_cache_configuration_auto_env_user_false_none_and_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)

    # KATA_CACHE=0 and KATA_CACHE=none disable auto disk caching.
    for disabled in ("0", "none", "NONE", "false", ""):
        monkeypatch.setenv("KATA_CACHE", disabled)
        assert native.resolve_cache_dir(cache="auto") is None
        assert isinstance(kata.Character(lib).store.cache, LruCache)

    # Explicit path overrides KATA_CACHE=0; False/None force LruCache even when enabled.
    custom = tmp_path / "explicit_cache"
    monkeypatch.setenv("KATA_CACHE", "0")
    assert isinstance(kata.Character(lib, cache=custom).store.cache, native.DiskCache)

    monkeypatch.delenv("KATA_CACHE", raising=False)
    monkeypatch.setattr(system, "cache_dir", lambda: tmp_path / "of-the-user")
    assert native.resolve_cache_dir(cache="auto") == tmp_path / "of-the-user"
    c_auto = kata.Character(lib)
    assert isinstance(c_auto.store.cache, native.DiskCache)
    assert c_auto.store.cache.root == tmp_path / "of-the-user"
    assert isinstance(kata.Character(lib, cache=False).store.cache, LruCache)
    assert isinstance(kata.Character(lib, cache=None).store.cache, LruCache)

    # Passing both store and explicit cache is refused.
    with pytest.raises(kata.Refused, match="either store or cache"):
        kata.Character(lib, store=Store(), cache=custom)

    # Invalid cache type is refused.
    with pytest.raises(kata.Refused, match="cache must be"):
        kata.Character(lib, cache=True)

    # kata.open(..., cache=disk_dir) reuses DiskCache hits even when folder was saved with cache="none".
    monkeypatch.setenv("KATA_CACHE", "0")
    built = kata.Character(lib, cache=custom).apply(source.load, "M", id="load_m", value=part)
    built = built.apply(slow_shift, "M", id="slow", delta=5.0, delay_s=0.045)
    folder = tmp_path / "saved_no_cache"
    kata.save(built, folder, cache="none")

    toy.CALLS.clear()
    opened = kata.open(folder, lib, cache=custom)
    assert toy.xs(opened["M"]) == [6.0, 7.0]
    assert toy.CALLS == []  # slow step came straight from DiskCache!

    # New slow step executed on opened writes through to the layered DiskCache too.
    extended = opened.apply(slow_shift, "M", id="more", delta=2.0, delay_s=0.045)
    more_fp = extended._evaluation.fingerprint("more")  # noqa: SLF001
    assert (_stamp_dir(custom) / f"{more_fp}.ref").is_file()


def test_save_returns_receipt_diff_on_rerun_without_running_old_algos(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    cache_root = tmp_path / "disk_cache"
    folder = tmp_path / "char_out"

    # Run 1 (first save): returns Receipt summarizing created slots & computed steps.
    c1 = kata.Character(lib, cache=cache_root)
    c1 = c1.apply(source.load, "M", id="load_m", value=part)
    c1 = c1.apply(slow_shift, "M", id="step1", delta=1.0, delay_s=0.045)
    c1 = c1.apply(slow_shift, "M", id="step2", delta=2.0, delay_s=0.045)
    r1 = kata.save(c1, folder)
    assert isinstance(r1, kata.Receipt)
    assert r1.created == ("M",)
    assert r1.recomputed == ("load_m", "step1", "step2")
    assert r1.note == ""

    # Run 2 (fresh script rerun editing only step2): step1 hits DiskCache, old step2 (delta=2.0) NEVER runs!
    toy.CALLS.clear()
    c2 = kata.Character(lib, cache=cache_root)
    c2 = c2.apply(source.load, "M", id="load_m", value=part)
    c2 = c2.apply(slow_shift, "M", id="step1", delta=1.0, delay_s=0.045)
    c2 = c2.apply(slow_shift, "M", id="step2", delta=5.0, delay_s=0.045)
    assert "slow_shift:1.0" not in toy.CALLS
    assert toy.CALLS == ["slow_shift:5.0"]

    toy.CALLS.clear()
    r2 = kata.save(c2, folder)
    assert toy.CALLS == []  # ZERO old algorithms ran during save diff!
    assert r2.changed["M"]["point/position"]["largest"] == pytest.approx(3.0)
    assert r2.recomputed == ("step2",)
    assert r2.cached == 1  # step1 came from DiskCache (load_m ran in <30ms so was computed)
    assert r2.note == ""
    text2 = repr(r2)
    assert "(1 from cache)" in text2
    assert "test_rerun_cache.py:" in text2


def test_save_skips_slot_diff_when_prior_uncached_or_corrupt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)

    # Prior save from an older Kata build stamp: slot diff skipped with concise note, ZERO old algorithms run!
    bomb_folder = tmp_path / "bomb_out"
    old_char = kata.Character(lib, cache=False).apply(source.load, "M", id="load_m", value=part)
    old_char = old_char.apply(slow_shift, "M", id="old_step", delta=7.0, delay_s=0.0)
    kata.save(old_char, bomb_folder, cache="none")

    monkeypatch.setattr(native, "_native_stamp", lambda: "9.9.9+different")
    new_char = kata.Character(lib, cache=False).apply(source.load, "M", id="load_m", value=part)
    new_char = new_char.apply(slow_shift, "M", id="new_step", delta=8.0, delay_s=0.0)
    toy.CALLS.clear()
    r3 = kata.save(new_char, bomb_folder)
    assert toy.CALLS == []
    assert r3.changed == {}
    assert r3.recomputed == ("load_m", "new_step")
    assert "slot diff skipped" in r3.note
    assert "note: slot diff skipped" in repr(r3)

    # Corrupt prior recipe.json (invalid JSON, non-object JSON, non-dict entries) and non-zip .npz all degrade cleanly.
    for idx, bad_text in enumerate(
        (
            "{not-valid-json",
            "[]",
            "null",
            '{"attributes": 1, "protocol": 1, "entries": [123]}',
        )
    ):
        corrupt_folder = tmp_path / f"corrupt_out_{idx}"
        corrupt_folder.mkdir()
        (corrupt_folder / "recipe.json").write_text(bad_text, encoding="utf-8")
        r_corrupt = kata.save(new_char, corrupt_folder)
        assert "slot diff skipped" in r_corrupt.note
        assert kata.open(corrupt_folder, lib).recipe == new_char.recipe

    # Prior folder whose blob matches its ref SHA-256 yet is truncated non-zip bytes degrades cleanly on save.
    bad_zip_folder = tmp_path / "bad_zip_out"
    kata.save(new_char, bad_zip_folder, cache="reachable")
    bad_bytes = b"not-a-valid-zip-file"
    bad_sha = hashlib.sha256(bad_bytes).hexdigest()
    (bad_zip_folder / "blobs" / f"{bad_sha}.npz").write_bytes(bad_bytes)
    for ref_file in _stamp_dir(bad_zip_folder).glob("*.ref"):
        ref_file.write_text(bad_sha, encoding="utf-8")
    r_bad_zip = kata.save(new_char, bad_zip_folder)
    assert "slot diff skipped" in r_bad_zip.note
    assert toy.xs(kata.open(bad_zip_folder, lib)["M"]) == toy.xs(new_char["M"])


def test_save_degrades_corrupt_disk_cache_blob_and_layered_fallback(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    cache_root = tmp_path / "disk_cache"

    # 1. Corrupt DiskCache blob while entry is still valid in RAM -> save() falls back to RAM and succeeds.
    c = kata.Character(lib, cache=cache_root).apply(source.load, "M", id="load_m", value=part)
    c = c.apply(slow_shift, "M", id="slow", delta=3.0, delay_s=0.045)
    slow_fp = c._evaluation.fingerprint("slow")  # noqa: SLF001
    slow_sha = (_stamp_dir(cache_root) / f"{slow_fp}.ref").read_text(encoding="utf-8").strip()
    slow_blob = cache_root / "blobs" / f"{slow_sha}.npz"
    slow_blob.write_bytes(b"corrupted-disk-cache-blob")

    out_ram = tmp_path / "saved_from_ram"
    kata.save(c, out_ram, cache="reachable")
    assert toy.xs(kata.open(out_ram, lib)["M"]) == [4.0, 5.0]

    # 2. Corrupt DiskCache blob NOT in RAM -> save() degrades cleanly (skips corrupt disk ref) without crashing.
    cold_disk = native.DiskCache(cache_root)
    c_evicted = kata.Character(lib, c.recipe, Store(cache=cold_disk))
    out_evicted = tmp_path / "saved_evicted"
    kata.save(c_evicted, out_evicted, cache="reachable")
    assert toy.xs(kata.open(out_evicted, lib)["M"]) == [4.0, 5.0]

    # 3. _LayeredCache.__getitem__ and subset() fall back to secondary when primary DiskCache blob is corrupt.
    fallback = LruCache({slow_fp: Entry({"value": toy.points(4, 5)})})
    layered = native.layer_cache(cold_disk, fallback)
    assert toy.xs(layered[slow_fp].outputs["value"]) == [4.0, 5.0]
    sub = native.filter_cache(layered, [slow_fp])
    assert toy.xs(sub[slow_fp].outputs["value"]) == [4.0, 5.0]


def test_save_skips_slot_diff_when_prior_used_different_library(tmp_path: Path) -> None:
    lib_a = toy.library(tmp_path / "lib_a")
    lib_b = toy.library(tmp_path / "lib_b")
    part_a = lib_a.add("part_a", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    part_b = lib_b.add("part_b", toy.points(5, 6), kind="geometry", **toy.ABOUT)

    folder = tmp_path / "shared_folder"
    c_a = kata.Character(lib_a, cache=False).apply(source.load, "M", id="load_a", value=part_a)
    c_a = c_a.apply(toy.shift, "M", id="shift_a", delta=1.0)
    kata.save(c_a, folder, cache="reachable")

    c_b = kata.Character(lib_b, cache=False).apply(source.load, "M", id="load_b", value=part_b)
    receipt = kata.save(c_b, folder, cache="reachable")
    assert "pending steps under the current Library" in receipt.note
    assert receipt.changed == {}
    assert receipt.created == ()
    assert receipt.removed == ()
    assert receipt.warnings_removed == ()


def test_cached_count_and_identical_unopened_save_receipt(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    built = kata.Character(lib, cache=False).apply(source.load, "M", id="load_m", value=part)
    with pytest.warns(kata.StepWarning, match="check seam"):
        built = built.apply(slow_shift, "M", id="warned", delta=1.0, delay_s=0.0, warn="check seam")

    # Unevaluated Character with an empty cache must report cached == 0 (never count uncached steps as cached).
    unevaluated = kata.Character(lib, built.recipe, cache=False)
    r_empty = kata.save(unevaluated, tmp_path / "empty_save", cache="none")
    assert r_empty.cached == 0
    assert r_empty.recomputed == ()

    # Re-saving an identical unopened Character with a frozen warned step must emit NO spurious warnings_unsure.
    frozen = built.freeze("warned")
    folder = tmp_path / "frozen_save"
    kata.save(frozen, folder, cache="reachable")
    opened = kata.open(folder, lib)
    assert "values" not in opened.__dict__
    r_same = kata.save(opened, folder, cache="reachable")
    assert r_same.created == ()
    assert r_same.removed == ()
    assert r_same.changed == {}
    assert r_same.warnings == ()
    assert r_same.warnings_added == ()
    assert r_same.warnings_removed == ()
    assert r_same.warnings_unsure == ()
    assert r_same.note == ""
    assert r_same.cached == 0  # `warned` is frozen and masks `load_m` from reachable non-frozen steps


def test_compare_recomputed_and_cached_tracking(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)

    # Same-session compare: only steps whose (id, fp) changed AND ran in after.store are recomputed.
    a = kata.Character(lib).apply(source.load, "M", id="load_m", value=part)
    b = a.apply(toy.shift, "M", id="nudge", delta=2.0)
    diff = kata.compare(a, b)
    assert diff.recomputed == ("nudge",)
    assert diff.cached == 0

    # Comparing an opened cached character against a revised one reports cached count for untouched cached steps.
    folder = tmp_path / "saved_cmp"
    kata.save(a, folder, cache="reachable")
    opened = kata.open(folder, lib)
    edited = opened.apply(toy.shift, "M", id="nudge", delta=2.0)
    diff_cached = kata.compare(opened, edited)
    assert diff_cached.recomputed == ("nudge",)
    assert diff_cached.cached == 1
    assert "(1 from cache)" in repr(diff_cached)
