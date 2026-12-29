"""The native format: atomic two-level CAS store, shared stores, GC, and concurrency."""

from __future__ import annotations

import multiprocessing
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import shape, source
from kata.io import native
from tests.core import toy

if TYPE_CHECKING:
    from multiprocessing.queues import Queue
    from multiprocessing.synchronize import Barrier


def _stamp_cache_dir(store_root: Path) -> Path:
    return store_root / "cache" / native._stamp_hash()  # noqa: SLF001


def _mp_branch_and_library_worker(
    config: tuple[str, str, str, str, int, int],
    barrier: Barrier,
    results: Queue[dict[str, Any]],
) -> None:
    """Top-level spawn worker: barrier-synchronized shared-store open/edit/save + concurrent Library.add."""
    lib_root_s, store_root_s, base_folder_s, out_prefix_s, worker_id, rounds = config
    lib = kata.Library(lib_root_s)
    store_root = Path(store_root_s)
    base_folder = Path(base_folder_s)

    # 1. Open shared ancestor from shared CAS store; ancestor steps must hit cache (0 recompute).
    opened = kata.open(base_folder, lib, store=store_root)
    assert opened.plan(opened.recipe) == []

    versions: list[int] = []
    shas: list[str] = []
    final_xs: list[float] = []
    for round_idx in range(rounds):
        dx = float(worker_id + 1 + round_idx * 10)
        # Pass an ndarray matrix so Store.intern offloads it into shared_store/arrays/ concurrently.
        matrix = np.asarray(
            [[1.0, 0.0, 0.0, dx], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        branched = opened.apply(shape.transform, "mesh", id=f"shift_{worker_id}_{round_idx}", matrix=matrix)
        assert branched.receipt.recomputed == (f"shift_{worker_id}_{round_idx}",)

        out_folder = Path(f"{out_prefix_s}_r{round_idx}")
        barrier.wait()
        kata.save(branched, out_folder, cache="reachable", store=store_root)

        reopened = kata.open(out_folder, lib, store=store_root)
        assert reopened.plan(reopened.recipe) == []
        geom = reopened["mesh"]
        assert isinstance(geom, kata.Geometry)
        final_xs = geom.point["position"][:, 0].tolist()

        # Synchronize all workers right before Library.add under the same asset ID to maximize version contention.
        tri = kata.Geometry.polygons([[dx, 0.0, 0.0], [dx + 1.0, 0.0, 0.0], [dx, 1.0, 0.0]], [[0, 1, 2]])
        barrier.wait()
        added = lib.add("concurrent-mesh", tri, kind="geometry", source="test", author="test", license="MIT")
        loaded = lib.get("concurrent-mesh", added.version)
        assert loaded.sha256 == added.sha256
        versions.append(added.version)
        shas.append(added.sha256)

    results.put({"worker_id": worker_id, "xs": final_xs, "versions": versions, "shas": shas})


def test_a_saved_character_opens_from_its_cache_without_running(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path).apply(toy.scale, "B", id="longer", factor=2)
    folder = tmp_path / "saved"
    kata.save(c, folder)
    toy.CALLS.clear()
    opened = kata.open(folder, c.library)
    assert opened.recipe == c.recipe
    assert toy.xs(opened["M"]) == [0.8, 20.8]
    assert toy.CALLS == []
    assert (folder / "recipe.json").read_text().startswith("{")
    # Two-level CAS layout has no legacy digests.json or cache/written-by files.
    assert not (folder / "cache" / "digests.json").exists()
    assert not (folder / "cache" / "written-by").exists()
    assert not (folder / "kept" / "digests.json").exists()
    assert list((folder / "blobs").glob("*.npz"))
    assert list(_stamp_cache_dir(folder).glob("*.ref"))


def test_without_its_cache_a_character_rebuilds_and_keeps_frozen_values_and_large_parameters(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0]))
    c = c.freeze("follow").apply(toy.scale, "B", id="longer", factor=2)
    kata.save(c, tmp_path / "saved")
    shutil.rmtree(tmp_path / "saved" / "cache")
    opened = kata.open(tmp_path / "saved", c.library)
    assert toy.xs(opened["M"]) == toy.xs(c["M"]) == [1.8, 12.8]
    assert toy.xs(opened.unfreeze("follow")["M"]) == [1.8, 22.8]


def test_a_cache_written_by_another_kata_is_not_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib import metadata  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path)
    folder = tmp_path / "saved"
    kata.save(c, folder)
    recorded = native._native_stamp()  # noqa: SLF001
    version = metadata.version("kata")
    assert recorded.startswith(f"{version}+")
    assert len(recorded.removeprefix(f"{version}+")) == 64

    current_dir = _stamp_cache_dir(folder)
    assert current_dir.is_dir()
    assert len(list(current_dir.glob("*.ref"))) == 5

    # Both an older package version and a rebuilt native binary hash to a different cache/<stamp_hash>/ subdir.
    for other_stamp in ("0.0.0", version, f"{version}+{'0' * 64}"):
        monkeypatch.setattr(native, "_native_stamp", lambda s=other_stamp: s)
        toy.CALLS.clear()
        opened = kata.open(folder, c.library)
        assert toy.xs(opened["M"]) == [0.8, 10.8]
        assert toy.CALLS == ["bind", "follow", "shift"]
        # Saving under another build stamp writes into its own subdir without clobbering the original stamp dir.
        kata.save(opened, folder, cache="reachable")
        assert current_dir.is_dir()
        assert _stamp_cache_dir(folder).is_dir()
        assert _stamp_cache_dir(folder) != current_dir


def test_save_skips_rewriting_existing_store_arrays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0]))
    folder = tmp_path / "saved"
    kata.save(c, folder)

    saves = 0
    real_save = np.save

    def counting_save(*args: object, **kwargs: object) -> None:
        nonlocal saves
        saves += 1
        real_save(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(np, "save", counting_save)
    kata.save(c, folder)
    assert saves == 0


def test_open_loads_disk_cache_entries_lazily(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kata.core import value as core_value  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path).apply(toy.scale, "B", id="longer", factor=2)
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")
    total_cached = len(list(_stamp_cache_dir(folder).glob("*.ref")))
    assert total_cached == 6

    loaded_files: list[Path] = []
    real_load = core_value.load

    def spy_load(file: Path) -> tuple[dict[str, core_value.Value], object]:
        loaded_files.append(file)
        return real_load(file)

    monkeypatch.setattr(core_value, "load", spy_load)

    opened = kata.open(folder, c.library)
    assert loaded_files == []
    assert opened.pending == []
    assert opened.plan(opened.recipe) == []
    assert opened.to_dot().startswith('digraph "recipe"')
    assert loaded_files == []

    # Re-saving an unopened lazy cache to another folder copies blobs atomically without decoding `.npz`.
    copied = tmp_path / "copied"
    kata.save(opened, copied, cache="reachable")
    assert loaded_files == []
    assert len(list(_stamp_cache_dir(copied).glob("*.ref"))) == total_cached
    assert len(list((copied / "blobs").glob("*.npz"))) > 0

    # Reading final values loads only the 3 final-slot entries (B, M, bind/c1), not the 3 intermediate ones.
    toy.CALLS.clear()
    assert toy.xs(opened["M"]) == [0.8, 20.8]
    assert toy.CALLS == []
    assert len(loaded_files) == 3


def test_save_cache_modes_reachable_all_and_none(tmp_path: Path) -> None:
    # Build a character whose shared store holds both reachable and superseded cache entries.
    c0 = toy.bone_and_muscle(tmp_path)
    c1 = c0.apply(toy.scale, "B", id="longer", factor=2)
    c2 = c1.revise("longer", factor=3)
    assert len(c2.store.cache) > 6

    dir_none = tmp_path / "none"
    dir_reach = tmp_path / "reach"
    dir_all = tmp_path / "all"
    kata.save(c2, dir_none, cache="none")
    kata.save(c2, dir_reach, cache="reachable")
    kata.save(c2, dir_all, cache="all")

    assert not _stamp_cache_dir(dir_none).exists()
    assert len(list(_stamp_cache_dir(dir_reach).glob("*.ref"))) == 6
    assert len(list(_stamp_cache_dir(dir_all).glob("*.ref"))) == len(c2.store.cache)

    # Opening cache="none" rebuilds cold and matches values.
    toy.CALLS.clear()
    opened_none = kata.open(dir_none, c2.library)
    assert toy.xs(opened_none["M"]) == [0.8, 30.8]
    assert toy.CALLS == ["scale", "bind", "follow", "shift"]

    # Opening cache="reachable" executes zero steps, and revising the leaf reuses upstream cache.
    toy.CALLS.clear()
    opened_reach = kata.open(dir_reach, c2.library)
    assert toy.xs(opened_reach["M"]) == [0.8, 30.8]
    assert toy.CALLS == []
    revised = opened_reach.revise("thin", delta=-0.5)
    assert toy.xs(revised["M"]) == [0.5, 30.5]
    assert toy.CALLS == ["shift"]

    # save() is purely additive: re-saving with cache="none" does not delete existing cache refs.
    before_count = len(list(_stamp_cache_dir(dir_all).glob("*.ref")))
    kata.save(c2, dir_all, cache="none")
    assert len(list(_stamp_cache_dir(dir_all).glob("*.ref"))) == before_count

    with pytest.raises(ValueError, match="unknown cache mode"):
        kata.save(c2, tmp_path / "bad", cache="invalid")  # type: ignore[arg-type]


def test_lazy_cache_iteration_equality_and_post_gc_consistency(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path)
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")

    # Iterating, materializing items(), and equality checks must not crash while promoting lazy entries.
    opened = kata.open(folder, c.library)
    items = list(opened.store.cache.items())
    assert len(items) == 5
    assert opened.store.cache == dict(items)

    # After GC removes cache refs and blobs from disk, stale keys vanish cleanly from an earlier lazy cache.
    opened2 = kata.open(folder, c.library)
    first_key = next(iter(opened2.store.cache))
    receipt = kata.gc(folder, roots=[], min_age_seconds=0.0)
    assert receipt["removed_cache_refs"] == 5
    assert receipt["removed_blobs"] > 0
    assert len(opened2.store.cache) == 0
    assert list(opened2.store.cache) == []
    with pytest.raises(KeyError):
        del opened2.store.cache[first_key]
    kata.save(opened2, tmp_path / "copy", cache="all")
    assert not _stamp_cache_dir(tmp_path / "copy").exists()


def test_native_stamp_falls_back_when_module_has_no_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys  # noqa: PLC0415
    import types  # noqa: PLC0415
    from importlib import metadata  # noqa: PLC0415

    with_ext = native._native_stamp()  # noqa: SLF001
    fake = types.ModuleType("kata._kata")
    fake.__spec__ = None
    monkeypatch.setitem(sys.modules, "kata._kata", fake)
    native._native_stamp.cache_clear()  # noqa: SLF001
    try:
        without_ext = native._native_stamp()  # noqa: SLF001
        version = metadata.version("kata")
        assert without_ext.startswith(f"{version}+")
        assert len(without_ext.removeprefix(f"{version}+")) == 64
        assert without_ext != with_ext
    finally:
        native._native_stamp.cache_clear()  # noqa: SLF001


def test_save_rejects_non_finite_recipe_arguments(tmp_path: Path) -> None:
    from kata.core import recipe as core_recipe  # noqa: PLC0415
    from kata.core.store import Store  # noqa: PLC0415

    bad_step = core_recipe.Step(
        id="s1",
        algorithm="shift",
        version=1,
        sha256="0" * 64,
        writes={"out": "M"},
        parameters={"by": float("nan")},
    )
    bad_recipe = core_recipe.Recipe(attributes=1, protocol=1, entries=(bad_step,))
    with pytest.raises(ValueError, match="JSON compliant"):
        native.write(tmp_path / "bad_nan", bad_recipe, Store())


def test_tampered_cas_blobs_and_refs_fail_sha256_verification(tmp_path: Path) -> None:
    from kata.core import store as core_store  # noqa: PLC0415
    from kata.core import value as core_value  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0]))
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")

    push_fp = c._evaluation.fingerprint("push")  # noqa: SLF001
    ref_file = _stamp_cache_dir(folder) / f"{push_fp}.ref"
    blob_sha = ref_file.read_text(encoding="utf-8")
    assert len(blob_sha) == 64
    cache_blob = folder / "blobs" / f"{blob_sha}.npz"
    core_store.verify_file(cache_blob, blob_sha)
    with pytest.raises(ValueError, match="corrupt store blob"):
        core_store.verify_file(cache_blob, "0" * 64)

    # 1. Forged valid `.npz` in blobs/ is caught on read AND on lazy re-save copy.
    original_blob_bytes = cache_blob.read_bytes()
    core_value.save(cache_blob, {"value": toy.points(999.0, 999.0)})
    opened_forged = kata.open(folder, c.library)
    with pytest.raises(ValueError, match="corrupt store blob"):
        _ = opened_forged["M"]
    with pytest.raises(ValueError, match="corrupt store blob"):
        kata.save(opened_forged, tmp_path / "copied_forged", cache="reachable")

    # 2. Single flipped raw byte in blobs/<sha>.npz is caught before NumPy reads it.
    flipped = bytearray(original_blob_bytes)
    flipped[len(flipped) // 2] ^= 0xFF
    cache_blob.write_bytes(bytes(flipped))
    opened_bitflip = kata.open(folder, c.library)
    with pytest.raises(ValueError, match="corrupt store blob"):
        _ = opened_bitflip["M"]

    # 3. Corrupt ref file raises clear ValueError.
    cache_blob.write_bytes(original_blob_bytes)
    ref_file.write_text("not-a-valid-sha256", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt store ref"):
        kata.open(folder, c.library)
    ref_file.write_text(blob_sha, encoding="utf-8")


def test_nondeterministic_writes_to_same_fingerprint_never_corrupt_cas_digests(tmp_path: Path) -> None:
    from kata.core.store import Entry  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path)
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")
    thin_fp = c._evaluation.fingerprint("thin")  # noqa: SLF001

    # Two distinct serialized outputs (H1 != H2) published under the same fingerprint produce two distinct blobs.
    blobs_dir = folder / "blobs"
    refs_dir = _stamp_cache_dir(folder)
    sha1 = native._write_blob_atomic(blobs_dir, Entry({"value": toy.points(1.0, 2.0)}))  # noqa: SLF001
    sha2 = native._write_blob_atomic(blobs_dir, Entry({"value": toy.points(1.0, 2.0001)}))  # noqa: SLF001
    assert sha1 != sha2
    assert (blobs_dir / f"{sha1}.npz").is_file()
    assert (blobs_dir / f"{sha2}.npz").is_file()

    native._publish_ref(refs_dir, thin_fp, sha1)  # noqa: SLF001
    assert toy.xs(kata.open(folder, c.library)["M"]) == [1.0, 2.0]

    native._publish_ref(refs_dir, thin_fp, sha2)  # noqa: SLF001
    assert toy.xs(kata.open(folder, c.library)["M"]) == [1.0, 2.0001]
    # First blob remains intact and uncorrupted on disk even after ref moved to sha2.
    assert (blobs_dir / f"{sha1}.npz").is_file()


def test_tampered_kept_and_array_blobs_fail_sha256_verification(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0])).freeze("follow")
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")

    # Tampered kept blob (referenced by kept/<fp>.ref) is caught immediately on kata.open.
    kept_ref = next((folder / "kept").glob("*.ref"))
    kept_sha = kept_ref.read_text(encoding="utf-8")
    kept_blob = folder / "blobs" / f"{kept_sha}.npz"
    kept_orig = kept_blob.read_bytes()
    kept_blob.write_bytes(kept_orig[:-1] + bytes([kept_orig[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="corrupt store blob"):
        kata.open(folder, c.library)
    kept_blob.write_bytes(kept_orig)

    # Tampered arrays/<sha>.npy is caught immediately on kata.open.
    arr_file = next((folder / "arrays").glob("*.npy"))
    arr_orig = arr_file.read_bytes()
    np.save(arr_file, np.array([9.0, 9.0]))
    with pytest.raises(ValueError, match="corrupt store array"):
        kata.open(folder, c.library)
    arr_file.write_bytes(arr_orig)

    # Restored folder opens cleanly from cache with zero recomputation.
    toy.CALLS.clear()
    assert toy.xs(kata.open(folder, c.library)["M"]) == toy.xs(c["M"])
    assert toy.CALLS == []


def test_shared_external_store_reuses_common_ancestor_cache_and_compares_branches(tmp_path: Path) -> None:
    base = toy.bone_and_muscle(tmp_path)
    branch_a = base.apply(toy.scale, "B", id="longer", factor=2)
    branch_b = base.apply(toy.scale, "B", id="longer", factor=3).apply(toy.shift, "M", id="extra", delta=0.5)

    shared_store = tmp_path / "shared_store"
    dir_base = tmp_path / "base"
    dir_a = tmp_path / "branch_a"
    dir_b = tmp_path / "branch_b"

    kata.save(base, dir_base, cache="reachable", store=shared_store)
    kata.save(branch_a, dir_a, cache="reachable", store=shared_store)
    kata.save(branch_b, dir_b, cache="reachable", store=shared_store)

    # Character folders hold only recipe.json; all store subdirectories live in shared_store.
    for char_dir in (dir_base, dir_a, dir_b):
        assert sorted(p.name for p in char_dir.iterdir()) == ["recipe.json"]
    assert (shared_store / "blobs").is_dir()
    assert _stamp_cache_dir(shared_store).is_dir()

    # Opening both branches from shared_store executes zero steps.
    toy.CALLS.clear()
    opened_a = kata.open(dir_a, base.library, store=shared_store)
    opened_b = kata.open(dir_b, base.library, store=shared_store)
    assert toy.xs(opened_a["M"]) == [0.8, 20.8]
    assert toy.xs(opened_b["M"]) == [1.3, 31.3]
    assert toy.CALLS == []

    # kata.compare compares two Character branches cleanly and returns a Receipt.
    diff = kata.compare(opened_a, opened_b)
    assert isinstance(diff, kata.Receipt)
    assert diff.created == ()
    assert diff.removed == ()
    assert set(diff.changed) == {"B", "M"}
    assert diff.changed["M"]["point/position"]["rows"] == 2
    assert diff.changed["M"]["point/position"]["largest"] == pytest.approx(10.5)

    # Identical characters produce an empty Receipt.
    same = kata.compare(opened_a, opened_a)
    assert same.created == ()
    assert same.removed == ()
    assert same.changed == {}


def test_gc_default_grace_window_and_stale_stamps(tmp_path: Path) -> None:
    shared_store = tmp_path / "shared_store"
    dir_a = tmp_path / "branch_a"
    dir_b = tmp_path / "branch_b"

    base = toy.bone_and_muscle(tmp_path)
    a = base.apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0])).freeze("follow")
    b = base.apply(toy.shift, "M", id="push", delta=np.array([5.0, 6.0])).apply(toy.scale, "B", id="longer", factor=2)
    b_superseded = b.revise("longer", factor=3)

    kata.save(a, dir_a, cache="reachable", store=shared_store)
    kata.save(b_superseded, dir_b, cache="all", store=shared_store)

    stale_stamp_dir = shared_store / "cache" / "0000000000000000"
    stale_stamp_dir.mkdir(parents=True)
    (stale_stamp_dir / f"{'a' * 64}.ref").write_text("b" * 64, encoding="utf-8")

    # Shared store without recipe.json refuses include_arrays/include_kept when roots=None.
    with pytest.raises(ValueError, match="require explicit roots"):
        kata.gc(shared_store, include_arrays=True, min_age_seconds=0.0)
    with pytest.raises(ValueError, match="require explicit roots"):
        kata.gc(shared_store, include_kept=True, min_age_seconds=0.0)
    with pytest.raises(ValueError, match=r"does not contain recipe\.json"):
        kata.gc(shared_store, roots=[tmp_path / "missing"], min_age_seconds=0.0)
    with pytest.raises(ValueError, match="min_age_seconds"):
        kata.gc(shared_store, min_age_seconds=-1.0)
    with pytest.raises((TypeError, ValueError), match="min_age_seconds"):
        kata.gc(shared_store, min_age_seconds=False)
    with pytest.raises((TypeError, ValueError), match="min_age_seconds"):
        kata.gc(shared_store, min_age_seconds=True)
    with pytest.raises(ValueError, match="min_age_seconds"):
        kata.gc(shared_store, min_age_seconds=float("nan"))
    with pytest.raises(ValueError, match="min_age_seconds"):
        kata.gc(shared_store, min_age_seconds=float("inf"))

    # Default min_age_seconds=3600.0 skips all recently created files (TOCTOU grace window).
    recent_report = kata.gc(shared_store, roots=[dir_b])
    assert recent_report["skipped_recent"] > 0
    assert recent_report["removed_cache_refs"] == 0
    assert recent_report["removed_blobs"] == 0
    assert recent_report["removed_stamps"] == 0
    assert stale_stamp_dir.is_dir()

    # Default include_arrays=False, include_kept=False with min_age_seconds=0.0 prunes ONLY cache & unref blobs.
    cache_only = kata.gc(shared_store, roots=[dir_b], library=base.library, min_age_seconds=0.0)
    assert cache_only["removed_stamps"] == 1
    assert not stale_stamp_dir.exists()
    assert cache_only["removed_cache_refs"] > 0
    assert cache_only["removed_blobs"] > 0
    assert cache_only["removed_kept_refs"] == 0
    assert cache_only["removed_arrays"] == 0
    assert cache_only["freed_bytes"] > 0
    assert len(list((shared_store / "kept").glob("*.ref"))) == 1
    assert len(list((shared_store / "arrays").glob("*.npy"))) == 2


def test_gc_mtime_refresh_protection_and_explicit_arrays_kept_cleanup(tmp_path: Path) -> None:
    shared_store = tmp_path / "shared_store"
    dir_a = tmp_path / "branch_a"
    dir_b = tmp_path / "branch_b"

    base = toy.bone_and_muscle(tmp_path)
    a = base.apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0])).freeze("follow")
    b = base.apply(toy.shift, "M", id="push", delta=np.array([5.0, 6.0])).apply(toy.scale, "B", id="longer", factor=3)

    kata.save(a, dir_a, cache="reachable", store=shared_store)
    kata.save(b, dir_b, cache="reachable", store=shared_store)

    # Backdate branch A's kept ref & array, then refresh mtime by re-saving A -> grace window protects refreshed files.
    old_time = time.time() - 7200.0
    for file in (*(shared_store / "kept").glob("*.ref"), *(shared_store / "arrays").glob("*.npy")):
        os.utime(file, (old_time, old_time))
    kata.save(a, dir_a, cache="reachable", store=shared_store)
    protected = kata.gc(
        shared_store,
        roots=[dir_b],
        min_age_seconds=60.0,
        include_arrays=True,
        include_kept=True,
    )
    assert protected["skipped_recent"] > 0
    assert protected["removed_kept_refs"] == 0
    assert protected["removed_arrays"] == 0

    # With min_age_seconds=0.0 and roots=[dir_b] (dropping dir_a), explicit include_arrays & include_kept prune A.
    full_gc = kata.gc(
        shared_store,
        roots=[dir_b],
        library=base.library,
        min_age_seconds=0.0,
        include_arrays=True,
        include_kept=True,
    )
    assert full_gc["removed_kept_refs"] == 1
    assert full_gc["removed_arrays"] == 1
    assert full_gc["removed_blobs"] > 0
    assert list((shared_store / "kept").glob("*.ref")) == []
    assert len(list((shared_store / "arrays").glob("*.npy"))) == 1

    # Branch B still opens cleanly from cache with zero recompute.
    toy.CALLS.clear()
    reopened_b = kata.open(dir_b, base.library, store=shared_store)
    assert toy.xs(reopened_b["M"]) == toy.xs(b["M"])
    assert toy.CALLS == []


def test_multiprocess_shared_store_and_library_add_concurrency(tmp_path: Path) -> None:
    lib_root = tmp_path / "library"
    store_root = tmp_path / "shared_store"
    base_folder = tmp_path / "base"

    lib = kata.Library(lib_root)
    tri = kata.Geometry.polygons([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    mesh = lib.add("base-mesh", tri, kind="geometry", source="test", author="test", license="MIT")
    base = kata.Character(lib).apply(source.load, "mesh", id="load_mesh", value=mesh)
    kata.save(base, base_folder, cache="reachable", store=store_root)

    workers = 8
    rounds = 2
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(workers)
    queue: Queue[dict[str, Any]] = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_branch_and_library_worker,
            args=(
                (str(lib_root), str(store_root), str(base_folder), str(tmp_path / f"branch_{i}"), i, rounds),
                barrier,
                queue,
            ),
        )
        for i in range(workers)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=120)
        assert proc.exitcode == 0

    results = [queue.get(timeout=5) for _ in range(workers)]

    # Shared arrays/ directory was actually created and populated by concurrent offloaded ndarray saves.
    assert len(list((store_root / "arrays").glob("*.npy"))) == workers * rounds

    # Every worker succeeded with exact branch output and unique sequential Library versions 1..(workers * rounds).
    versions = sorted(ver for item in results for ver in item["versions"])
    assert versions == list(range(1, workers * rounds + 1))
    assert lib.versions("concurrent-mesh") == list(range(1, workers * rounds + 1))

    # Zero leftover staging directories or temp files in Library or shared store.
    assert not list((lib_root / "concurrent-mesh").glob(".tmp.*"))
    assert not list(store_root.rglob("*.tmp"))

    # Every published version in Library verifies cleanly and every branch opens from shared_store with 0 recompute.
    for item in results:
        for ver, sha in zip(item["versions"], item["shas"], strict=True):
            loaded = lib.get("concurrent-mesh", ver)
            assert loaded.sha256 == sha
        dx = float(item["worker_id"] + 1 + (rounds - 1) * 10)
        assert item["xs"] == pytest.approx([dx, dx + 1.0, dx])
        for round_idx in range(rounds):
            branch_char = kata.open(tmp_path / f"branch_{item['worker_id']}_r{round_idx}", lib, store=store_root)
            assert branch_char.plan(branch_char.recipe) == []


def test_shared_store_kept_isolation_gc_and_frozen_integrity(tmp_path: Path) -> None:
    shared_store = tmp_path / "shared_store"
    dir_a = tmp_path / "branch_a"
    dir_b = tmp_path / "branch_b"

    base = toy.bone_and_muscle(tmp_path)
    branch_a = base.apply(toy.shift, "M", id="push_a", delta=1.0).freeze("push_a")
    branch_b = base.apply(toy.scale, "B", id="longer", factor=2)
    kata.save(branch_a, dir_a, cache="none", store=shared_store)
    kata.save(branch_b, dir_b, cache="reachable", store=shared_store)

    kept_refs = list((shared_store / "kept").glob("*.ref"))
    assert len(kept_refs) == 1
    kept_ref_a = kept_refs[0]
    kept_blob_a = shared_store / "blobs" / f"{kept_ref_a.read_text(encoding='utf-8')}.npz"
    old_time = time.time() - 7200.0
    os.utime(kept_ref_a, (old_time, old_time))
    os.utime(kept_blob_a, (old_time, old_time))

    # Opening and re-saving Branch B must not pull in or touch Branch A's kept ref/blob.
    opened_b = kata.open(dir_b, base.library, store=shared_store)
    assert isinstance(opened_b.store.kept, dict)
    assert opened_b.store.kept == {}
    kata.save(opened_b, dir_b, cache="reachable", store=shared_store)
    assert kept_ref_a.stat().st_mtime <= old_time + 1.0
    assert kept_blob_a.stat().st_mtime <= old_time + 1.0

    # Corrupt unrelated kept ref does not break opening Branch B.
    rogue_ref = shared_store / "kept" / f"{'f' * 64}.ref"
    rogue_ref.write_text("not-hex", encoding="utf-8")
    os.utime(rogue_ref, (old_time, old_time))
    assert toy.xs(kata.open(dir_b, base.library, store=shared_store)["M"]) == [0.8, 20.8]

    # GC with roots=[dir_b] and min_age_seconds=3600.0 cleanly prunes expired Branch A kept ref, rogue ref & blob.
    gc_report = kata.gc(shared_store, roots=[dir_b], min_age_seconds=3600.0, include_kept=True)
    assert gc_report["removed_kept_refs"] == 2
    assert gc_report["removed_blobs"] == 1
    assert not kept_blob_a.exists()
    assert list((shared_store / "kept").glob("*.ref")) == []
    assert toy.xs(kata.open(dir_b, base.library, store=shared_store)["M"]) == [0.8, 20.8]

    # Opening Branch A after its frozen kept ref was deleted is refused immediately.
    with pytest.raises(kata.Refused, match="step 'push_a': the value it is frozen to"):
        kata.open(dir_a, base.library, store=shared_store)

    # Unfreezing a frozen step after changing upstream and re-saving drops the stale kept entry.
    unfrozen = branch_a.revise("push_a", delta=2.0).unfreeze("push_a")
    dir_unfrozen = tmp_path / "unfrozen"
    kata.save(unfrozen, dir_unfrozen, cache="reachable", store=shared_store)
    assert list((shared_store / "kept").glob("*.ref")) == []


def test_gc_preserves_fresh_empty_stale_stamp_and_removes_expired_stamp(tmp_path: Path) -> None:
    store = tmp_path / "store"
    dir_a = tmp_path / "char_a"
    c = toy.bone_and_muscle(tmp_path)
    kata.save(c, dir_a, cache="reachable", store=store)

    # Fresh empty stale stamp dir must be preserved under min_age_seconds=3600.0.
    fresh_empty = store / "cache" / "1111111111111111"
    fresh_empty.mkdir(parents=True)
    rep1 = kata.gc(store, roots=[dir_a], min_age_seconds=3600.0)
    assert fresh_empty.is_dir()
    assert rep1["removed_stamps"] == 0
    assert rep1["skipped_recent"] >= 1

    # Old stale stamp dir containing an old .ref is removed completely in a single GC pass.
    old_time = time.time() - 7200.0
    expired_stamp = store / "cache" / "2222222222222222"
    expired_stamp.mkdir(parents=True)
    old_ref = expired_stamp / f"{'c' * 64}.ref"
    old_ref.write_text("d" * 64, encoding="utf-8")
    os.utime(old_ref, (old_time, old_time))
    os.utime(expired_stamp, (old_time, old_time))
    os.utime(fresh_empty, (old_time, old_time))

    rep2 = kata.gc(store, roots=[dir_a], min_age_seconds=3600.0)
    assert rep2["removed_cache_refs"] == 1
    assert rep2["removed_stamps"] == 2
    assert not expired_stamp.exists()
    assert not fresh_empty.exists()


def test_gc_preserves_non_reachable_step_freeze_and_sweeps_expired_tmp_files(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path).freeze("follow")
    replacement = c.library.add("fresh_muscle", toy.points(50, 60), kind="geometry", **toy.ABOUT)
    shadowed = c.apply(source.load, "M", id="overwrite_m", value=replacement)

    frozen_fp = next(step.freeze for step in shadowed.steps if step.id == "follow")
    assert frozen_fp is not None
    assert frozen_fp not in shadowed._evaluation.reachable_fingerprints()  # noqa: SLF001

    folder = tmp_path / "saved"
    kata.save(shadowed, folder, cache="reachable")
    assert (folder / "kept" / f"{frozen_fp}.ref").is_file()

    # Non-reachable step.freeze is preserved by gc(..., include_kept=True, min_age_seconds=0.0).
    report = kata.gc(folder, min_age_seconds=0.0, include_kept=True)
    assert report["removed_kept_refs"] == 0
    assert (folder / "kept" / f"{frozen_fp}.ref").is_file()
    reopened = kata.open(folder, c.library)
    assert toy.xs(reopened["M"]) == [50.0, 60.0]
    assert toy.xs(reopened.at("follow")["M"]) == [1.0, 11.0]

    # Expired crashed-writer *.tmp files in blobs/, arrays/, kept/, and cache/<current>/ are swept.
    old_time = time.time() - 7200.0
    (folder / "arrays").mkdir(exist_ok=True)
    tmp_dirs = (folder / "blobs", folder / "arrays", folder / "kept", _stamp_cache_dir(folder))
    expired_tmps: list[Path] = []
    fresh_tmps: list[Path] = []
    for idx, directory in enumerate(tmp_dirs):
        old_tmp = directory / f".orphan.{idx}.tmp"
        old_tmp.write_bytes(b"crashed")
        os.utime(old_tmp, (old_time, old_time))
        expired_tmps.append(old_tmp)

        new_tmp = directory / f".active.{idx}.tmp"
        new_tmp.write_bytes(b"active")
        fresh_tmps.append(new_tmp)

    sweep = kata.gc(folder, min_age_seconds=3600.0)
    assert sweep["freed_bytes"] >= sum(len(b"crashed") for _ in expired_tmps)
    assert sweep["skipped_recent"] >= len(fresh_tmps)
    for old_tmp in expired_tmps:
        assert not old_tmp.exists()
    for new_tmp in fresh_tmps:
        assert new_tmp.is_file()


def test_write_entries_skips_concurrently_vanished_lazy_cache_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = toy.bone_and_muscle(tmp_path)
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    kata.save(c, src, cache="reachable")

    opened = kata.open(src, c.library)
    cache = opened.store.cache
    assert isinstance(cache, native._LazyCache)  # noqa: SLF001
    vanished_fp = next(iter(cache))
    vanished_blob = cache._refs[vanished_fp][1]  # noqa: SLF001
    # Different steps can store identical values in the same blob.
    survivors = {fp for fp, (_, blob) in cache._refs.items() if blob != vanished_blob}  # noqa: SLF001

    real_source_blob = native._LazyCache.source_blob  # noqa: SLF001

    def unlink_on_first(self: native._LazyCache, key: str) -> tuple[str, Path] | None:
        if key == vanished_fp and vanished_blob.exists():
            vanished_blob.unlink()
        return real_source_blob(self, key)

    monkeypatch.setattr(native._LazyCache, "source_blob", unlink_on_first)  # noqa: SLF001
    kata.save(opened, dst, cache="reachable")
    assert not (_stamp_cache_dir(dst) / f"{vanished_fp}.ref").exists()
    assert {ref.stem for ref in _stamp_cache_dir(dst).glob("*.ref")} == survivors


def test_recipe_json_and_shared_content_json_use_compact_one_line_per_entry_format(tmp_path: Path) -> None:
    import json  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path).apply(toy.scale, "B", id="longer", factor=2)
    folder = tmp_path / "saved"
    kata.save(c, folder)

    recipe_text = (folder / "recipe.json").read_text()
    assert recipe_text.endswith("\n")
    lines = recipe_text.splitlines()
    assert len(lines) == len(c.recipe.entries) + 2
    assert lines[0].startswith('{"attributes":1,"protocol":1,"algorithms":{')
    assert lines[0].endswith('"entries":[')
    for line in lines[1:-1]:
        assert line.startswith('{"id":')
        parsed_entry = json.loads(line.rstrip(","))
        assert "sha256" not in parsed_entry or "recipe" in parsed_entry
        assert "version" not in parsed_entry
    assert lines[-1] == "]}"
    assert kata.open(folder, c.library).recipe == c.recipe

    shared = c.share("compact-shared", **toy.ABOUT)
    content_path = tmp_path / "library" / "compact-shared" / "1" / "content.json"
    shared_text = content_path.read_text()
    assert shared_text.endswith("\n")
    shared_lines = shared_text.splitlines()
    assert len(shared_lines) == len(c.recipe.entries) + 2
    assert shared_lines[0].endswith('"entries":[')
    assert shared_lines[-1] == "]}"
    assert json.loads(shared_text) == shared.content


def test_large_numeric_list_parameters_offload_round_trip_share_and_verify_sha256(tmp_path: Path) -> None:
    import importlib.util  # noqa: PLC0415

    from kata.core.store import is_ref  # noqa: PLC0415

    lib = toy.library(tmp_path)
    mod_file = tmp_path / "list_echo.py"
    mod_file.write_text(
        "from kata.core.value import Data\n"
        "def echo_lists(*, ids_i64, ids_u64, coords_2d, matrix_4x4) -> Data:\n"
        "    for item in (ids_i64, ids_u64, coords_2d, matrix_4x4):\n"
        "        assert type(item) is list, type(item)\n"
        "    return Data(value={'ids_i64': ids_i64, 'ids_u64': ids_u64, 'coords_2d': coords_2d, "
        "'matrix_4x4': matrix_4x4})\n"
    )
    spec = importlib.util.spec_from_file_location("list_echo", mod_file)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    echo_lists = kata.algorithm.publish(lib, module.echo_lists, id="agent/echo_lists", **toy.ABOUT)

    ids_i64 = [-(1 << 63), *range(63)]
    ids_u64 = [0, *range(1 << 63, (1 << 63) + 62), (1 << 64) - 1]
    coords_2d = [[float(i), float(i) + 0.5, -float(i)] for i in range(22)]
    matrix_4x4 = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]

    c = kata.Character(lib).apply(
        echo_lists,
        "out",
        id="echo",
        ids_i64=ids_i64,
        ids_u64=ids_u64,
        coords_2d=coords_2d,
        matrix_4x4=matrix_4x4,
    )
    step_params = c.recipe.entries[0].parameters
    for key, expected_dtype in [("ids_i64", np.int64), ("ids_u64", np.uint64), ("coords_2d", np.float64)]:
        ref = step_params[key]
        assert is_ref(ref)
        assert ref["as"] == "list"
        assert c.store.arrays[ref["store"]].dtype == expected_dtype
    assert step_params["matrix_4x4"] == tuple(map(tuple, matrix_4x4))

    out = c["out"]
    assert isinstance(out, kata.Data)
    assert out.value["ids_i64"] == tuple(ids_i64)
    assert out.value["ids_u64"] == tuple(ids_u64)
    assert out.value["coords_2d"] == tuple(tuple(row) for row in coords_2d)

    # Save, drop cache, reopen: rebuilds cleanly from offloaded .npy files.
    folder = tmp_path / "saved_lists"
    kata.save(c, folder)
    shutil.rmtree(folder / "cache")
    reopened = kata.open(folder, lib)
    rebuilt = reopened["out"]
    assert isinstance(rebuilt, kata.Data)
    assert rebuilt.value == out.value

    # Tampering with an offloaded list .npy is caught immediately by SHA-256 verification.
    offloaded_sha = step_params["ids_u64"]["store"]
    npy_file = folder / "arrays" / f"{offloaded_sha}.npy"
    orig_bytes = npy_file.read_bytes()
    np.save(npy_file, np.zeros(64, dtype=np.uint64))
    with pytest.raises(ValueError, match="corrupt store array"):
        kata.open(folder, lib)
    npy_file.write_bytes(orig_bytes)

    # Character.share() bundles offloaded list arrays and round-trips into a fresh Library/Character.
    shared = c.share("shared-lists", **toy.ABOUT)
    assert ("shared-lists/arrays", 1) in shared.uses
    assert "arrays" in shared.content
    fresh_lib = toy.library(tmp_path)
    used = kata.Character(fresh_lib).use(fresh_lib.get(shared.id, shared.version), id="u")
    used_out = used["out"]
    assert isinstance(used_out, kata.Data)
    assert used_out.value == out.value


def test_store_lru_cache_and_lazy_cache_bounded_eviction_with_disk_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kata.core import value as core_value  # noqa: PLC0415
    from kata.core.store import Entry, LruCache, Store  # noqa: PLC0415

    # 1. Store defaults to LruCache and evicts least-recently-used entries under byte and entry caps.
    assert isinstance(Store().cache, LruCache)
    e1 = Entry({"v": kata.Data(None, {"x": np.zeros(1024, dtype=np.float32)})})
    e2 = Entry({"v": kata.Data(None, {"x": np.ones(1024, dtype=np.float32)})})
    e3 = Entry({"v": kata.Data(None, {"x": np.full(1024, 2.0, dtype=np.float32)})})
    lru = LruCache(max_bytes=9000)
    lru["a"] = e1
    lru["b"] = e2
    assert lru["a"] is e1  # Touch 'a' so 'b' becomes LRU.
    lru["c"] = e3
    assert "b" not in lru
    assert set(lru) == {"a", "c"}
    assert lru.total_bytes <= 9000

    tiny = LruCache(max_bytes=16)
    tiny["only"] = e1
    assert not tiny
    assert tiny.total_bytes == 0

    # 2. _LazyCache enforces bounded in-memory residency and transparently reloads evicted blobs from disk.
    c = toy.bone_and_muscle(tmp_path).apply(toy.scale, "B", id="longer", factor=2)
    folder = tmp_path / "saved_lru"
    kata.save(c, folder, cache="reachable")
    lazy = native._LazyCache.from_folder(_stamp_cache_dir(folder), folder / "blobs", max_entries=1)  # noqa: SLF001
    keys = sorted(lazy)
    assert len(keys) >= 3

    loads: list[Path] = []
    real_load = core_value.load

    def spy_load(file: Path) -> tuple[dict[str, core_value.Value], object]:
        loads.append(file)
        return real_load(file)

    monkeypatch.setattr(core_value, "load", spy_load)
    first_val = lazy[keys[0]]
    second_val = lazy[keys[1]]
    assert len(lazy._loaded) == 1  # noqa: SLF001
    assert keys[0] not in lazy._loaded  # noqa: SLF001
    assert keys[0] in lazy  # Still backed on disk!
    assert len(lazy) == len(keys)
    # Re-reading evicted key transparently reloads and SHA-256 verifies from disk.
    reloaded = lazy[keys[0]]
    assert len(loads) == 3
    assert core_value.digest(next(iter(reloaded.outputs.values()))) == core_value.digest(
        next(iter(first_val.outputs.values()))
    )
    assert second_val is not None

    # The entry-count target only evicts reloadable results.
    lazy2 = native._LazyCache.from_folder(_stamp_cache_dir(folder), folder / "blobs", max_entries=2)  # noqa: SLF001
    _ = lazy2[keys[0]]  # Load one disk-backed entry into _loaded.
    for idx, entry_val in enumerate((e1, e2, e3)):
        lazy2[f"dirty_{idx}"] = entry_val
    assert keys[0] not in lazy2._loaded  # noqa: SLF001
    assert keys[0] in lazy2  # Still backed on disk and reloadable.
    for idx, entry_val in enumerate((e1, e2, e3)):
        assert f"dirty_{idx}" in lazy2
        assert lazy2[f"dirty_{idx}"] is entry_val


def test_save_scopes_store_arrays_to_live_recipe_refs(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0]))
    folder = tmp_path / "saved_live_only"
    kata.save(c, folder, cache="none")
    arrays = folder / "arrays"
    (original,) = arrays.glob("*.npy")
    for idx in range(1, 5):
        c = c.revise("push", delta=np.array([float(idx + 1), float(idx + 2)]))
    # In-memory store retains all 5 arrays so earlier Character branches stay intact.
    assert len(c.store.arrays) == 5

    kata.save(c, folder, cache="none")
    assert not original.exists()
    (current,) = arrays.glob("*.npy")
    np.testing.assert_array_equal(np.load(current), [5.0, 6.0])
    reopened = kata.open(folder, c.library, cache=False)
    assert toy.xs(reopened["M"]) == toy.xs(c["M"])


def test_save_removes_empty_arrays_directory_after_last_array_is_replaced(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path).revise("thin", delta=np.array([1.0, 2.0]))
    folder = tmp_path / "saved"
    kata.save(c, folder)
    assert (folder / "arrays").is_dir()
    kata.save(c.revise("thin", delta=1.0), folder)
    assert not (folder / "arrays").exists()


def test_save_overwrite_preserves_sibling_arrays_in_shared_store(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path).revise("thin", delta=np.array([1.0, 2.0]))
    folder, sibling, store = tmp_path / "a", tmp_path / "b", tmp_path / "store"
    for branch in (folder, sibling):
        kata.save(c, branch, store=store, cache="none")
    (original,) = (store / "arrays").glob("*.npy")
    kata.save(c.revise("thin", delta=np.array([3.0, 4.0])), folder, store=store, cache="none")
    assert original.is_file()
    reopened = kata.open(sibling, c.library, store=store, cache=False)
    assert toy.xs(reopened["M"]) == toy.xs(c["M"])


def test_gc_prunes_dead_entries_when_recipe_contains_use(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 11), kind="geometry", **toy.ABOUT)
    inner = kata.Character(lib).apply(source.load, "S", id="src", value=part).apply(toy.shift, "S", id="nudge", delta=1)
    shared = inner.share(
        "sub",
        parameters={"amount": {"default": 1, "targets": [["nudge", "delta"]]}},
        **toy.ABOUT,
    )

    c1 = kata.Character(lib).use(shared, id="u", prefix="p", amount=2)
    c2 = c1.revise("u", amount=5)
    folder = tmp_path / "saved_use"
    kata.save(c2, folder, cache="all")
    before_refs = len(list(_stamp_cache_dir(folder).glob("*.ref")))
    assert before_refs == 3  # shared load + old shift(2) + live shift(5)

    # Without library, gc refuses to silently skip a recipe containing Use entries.
    with pytest.raises(ValueError, match="pass library="):
        kata.gc(folder, min_age_seconds=0.0)

    # With library, gc expands Use entries and prunes the dead shift(2) ref & blob while keeping live refs intact.
    report = kata.gc(folder, library=lib, min_age_seconds=0.0)
    assert report["removed_cache_refs"] == 1
    assert report["removed_blobs"] == 1
    assert len(list(_stamp_cache_dir(folder).glob("*.ref"))) == 2

    toy.CALLS.clear()
    reopened = kata.open(folder, lib)
    assert reopened.plan(reopened.recipe) == []
    assert toy.xs(reopened["p/S"]) == [6.0, 16.0]
    assert toy.CALLS == []


def test_native_stamp_changes_when_python_kernel_or_attribute_table_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "kata_pkg"
    (pkg / "kernels").mkdir(parents=True)
    (pkg / "core").mkdir(parents=True)
    kernel_file = pkg / "kernels" / "helper.py"
    attributes_file = pkg / "core" / "attributes.json"
    kernel_file.write_text("VALUE = 1\n", encoding="utf-8")
    attributes_file.write_text('{"version": 1}\n', encoding="utf-8")

    monkeypatch.setattr(native, "_PACKAGE_ROOT", pkg)
    native._native_stamp.cache_clear()  # noqa: SLF001
    try:
        stamp_v1 = native._native_stamp()  # noqa: SLF001
        hash_v1 = native._stamp_hash()  # noqa: SLF001

        c = toy.bone_and_muscle(tmp_path)
        folder = tmp_path / "saved_py_stamp"
        kata.save(c, folder, cache="reachable")
        assert _stamp_cache_dir(folder).is_dir()

        # Editing a Python kernel helper changes the cache stamp and invalidates the old disk cache.
        kernel_file.write_text("VALUE = 2\n", encoding="utf-8")
        native._native_stamp.cache_clear()  # noqa: SLF001
        stamp_v2 = native._native_stamp()  # noqa: SLF001
        hash_v2 = native._stamp_hash()  # noqa: SLF001
        assert stamp_v2 != stamp_v1
        assert hash_v2 != hash_v1

        toy.CALLS.clear()
        reopened = kata.open(folder, c.library)
        assert toy.xs(reopened["M"]) == [0.8, 10.8]
        assert toy.CALLS == ["bind", "follow", "shift"]

        # Editing attributes.json also invalidates the cache stamp.
        attributes_file.write_text('{"version": 2}\n', encoding="utf-8")
        native._native_stamp.cache_clear()  # noqa: SLF001
        stamp_v3 = native._native_stamp()  # noqa: SLF001
        assert stamp_v3 not in (stamp_v1, stamp_v2)
    finally:
        native._native_stamp.cache_clear()  # noqa: SLF001
