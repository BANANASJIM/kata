"""The native format: recipe and store written to a folder and read back."""

import shutil
from pathlib import Path

import pytest

import kata
from tests.core import toy


def test_a_saved_character_opens_from_its_cache_without_running(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path).apply(toy.scale, "B", id="longer", factor=2)
    kata.save(c, tmp_path / "saved")
    toy.CALLS.clear()
    opened = kata.open(tmp_path / "saved", c.library)
    assert opened.recipe == c.recipe
    assert toy.xs(opened["M"]) == [0.8, 20.8]
    assert toy.CALLS == []
    assert (tmp_path / "saved" / "recipe.json").read_text().startswith("{")


def test_without_its_cache_a_character_rebuilds_and_keeps_frozen_values_and_large_parameters(tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0]))
    c = c.freeze("follow").apply(toy.scale, "B", id="longer", factor=2)
    kata.save(c, tmp_path / "saved")
    shutil.rmtree(tmp_path / "saved" / "cache")
    opened = kata.open(tmp_path / "saved", c.library)
    assert toy.xs(opened["M"]) == toy.xs(c["M"]) == [1.8, 12.8]
    assert toy.xs(opened.unfreeze("follow")["M"]) == [1.8, 22.8]


def test_a_cache_written_by_another_kata_is_not_used(tmp_path: Path) -> None:
    from importlib import metadata  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path)
    kata.save(c, tmp_path / "saved")
    stamp_file = tmp_path / "saved" / "cache" / "written-by"
    recorded = stamp_file.read_text()
    version = metadata.version("kata")
    assert recorded.startswith(f"{version}+")
    assert len(recorded.removeprefix(f"{version}+")) == 64

    # Both an older package version and a rebuilt native binary (same version, different digest) invalidate cache.
    for stale_stamp in ("0.0.0", version, f"{version}+{'0' * 64}"):
        stamp_file.write_text(stale_stamp)
        toy.CALLS.clear()
        assert toy.xs(kata.open(tmp_path / "saved", c.library)["M"]) == [0.8, 10.8]
        assert toy.CALLS == ["bind", "follow", "shift"]


def test_save_skips_rewriting_existing_store_arrays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np  # noqa: PLC0415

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
    total_cached = len(list((folder / "cache").glob("*.npz")))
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

    # Re-saving an unopened lazy cache to another folder copies without decoding `.npz`.
    copied = tmp_path / "copied"
    kata.save(opened, copied, cache="reachable")
    assert loaded_files == []
    assert len(list((copied / "cache").glob("*.npz"))) == total_cached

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

    none_files = list((dir_none / "cache").glob("*.npz"))
    reach_files = list((dir_reach / "cache").glob("*.npz"))
    all_files = list((dir_all / "cache").glob("*.npz"))
    assert len(none_files) == 0
    assert len(reach_files) == 6
    assert len(all_files) == len(c2.store.cache)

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

    # Overwriting an existing folder with cache="none" prunes stale cache files.
    kata.save(c2, dir_all, cache="none")
    assert list((dir_all / "cache").glob("*.npz")) == []

    with pytest.raises(ValueError, match="unknown cache mode"):
        kata.save(c2, tmp_path / "bad", cache="invalid")  # type: ignore[arg-type]


def test_inplace_save_overwrites_stale_cache_entries(tmp_path: Path) -> None:
    from kata.core import value as core_value  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path)
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")

    # Poison the leaf cache `.npz` on disk and mark `written-by` stale to simulate an older build.
    thin_fp = c._evaluation.fingerprint("thin")  # noqa: SLF001
    core_value.save(folder / "cache" / f"{thin_fp}.npz", {"value": toy.points(999.0, 999.0)})
    (folder / "cache" / "written-by").write_text("0.0.0")

    # Opening ignores the stale cache, recomputes fresh values, and in-place save must overwrite the stale `.npz`.
    toy.CALLS.clear()
    opened = kata.open(folder, c.library)
    assert toy.xs(opened["M"]) == [0.8, 10.8]
    assert toy.CALLS == ["bind", "follow", "shift"]
    kata.save(opened, folder, cache="reachable")

    # Re-opening hits the freshly written cache and returns fresh values, never the poisoned v1 entry.
    toy.CALLS.clear()
    reopened = kata.open(folder, c.library)
    assert toy.xs(reopened["M"]) == [0.8, 10.8]
    assert toy.CALLS == []


def test_lazy_cache_iteration_equality_and_post_prune_consistency(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path)
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")

    # Iterating, materializing items(), and equality checks must not crash while promoting lazy entries.
    opened = kata.open(folder, c.library)
    items = list(opened.store.cache.items())
    assert len(items) == 5
    assert opened.store.cache == dict(items)

    # After an in-place prune removes `.npz` files from disk, stale keys vanish cleanly from an earlier lazy cache.
    opened2 = kata.open(folder, c.library)
    first_key = next(iter(opened2.store.cache))
    kata.save(opened2, folder, cache="none")
    assert len(opened2.store.cache) == 0
    assert list(opened2.store.cache) == []
    with pytest.raises(KeyError):
        del opened2.store.cache[first_key]
    kata.save(opened2, tmp_path / "copy", cache="all")
    assert list((tmp_path / "copy" / "cache").glob("*.npz")) == []


def test_native_stamp_falls_back_when_module_has_no_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys  # noqa: PLC0415
    import types  # noqa: PLC0415
    from importlib import metadata  # noqa: PLC0415

    from kata.io import native  # noqa: PLC0415

    fake = types.ModuleType("kata._kata")
    fake.__spec__ = None
    monkeypatch.setitem(sys.modules, "kata._kata", fake)
    native._native_stamp.cache_clear()  # noqa: SLF001
    try:
        assert native._native_stamp() == metadata.version("kata")  # noqa: SLF001
    finally:
        native._native_stamp.cache_clear()  # noqa: SLF001


def test_save_rejects_non_finite_recipe_arguments(tmp_path: Path) -> None:
    from kata.core import recipe as core_recipe  # noqa: PLC0415
    from kata.core.store import Store  # noqa: PLC0415
    from kata.io import native  # noqa: PLC0415

    bad_step = core_recipe.Step(
        id="s1",
        algorithm="shift",
        version=1,
        sha256="0" * 64,
        writes={"out": "M"},
        parameters={"by": float("nan")},
    )
    bad_recipe = core_recipe.Recipe(standard=1, entries=(bad_step,))
    with pytest.raises(ValueError, match="JSON compliant"):
        native.write(tmp_path / "bad_nan", bad_recipe, Store())


def test_tampered_cache_blobs_fail_sha256_verification(tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415

    from kata.core import store as core_store  # noqa: PLC0415
    from kata.core import value as core_value  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0]))
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")
    assert (folder / "cache" / "digests.json").is_file()

    # Direct store digest/verification primitives work and catch mismatches.
    push_fp = c._evaluation.fingerprint("push")  # noqa: SLF001
    cache_blob = folder / "cache" / f"{push_fp}.npz"
    recorded_sha = core_store.file_digest(cache_blob)
    core_store.verify_file(cache_blob, recorded_sha)
    with pytest.raises(ValueError, match="corrupt store blob"):
        core_store.verify_file(cache_blob, "0" * 64)

    # 1. Forged valid `.npz` in cache/ is caught on read AND on lazy re-save copy.
    original_cache_bytes = cache_blob.read_bytes()
    core_value.save(cache_blob, {"value": toy.points(999.0, 999.0)})
    opened_forged = kata.open(folder, c.library)
    with pytest.raises(ValueError, match="corrupt store blob"):
        _ = opened_forged["M"]
    with pytest.raises(ValueError, match="corrupt store blob"):
        kata.save(opened_forged, tmp_path / "copied_forged", cache="reachable")

    # 2. Single flipped raw byte in cache `.npz` is caught before NumPy reads it.
    flipped = bytearray(original_cache_bytes)
    flipped[len(flipped) // 2] ^= 0xFF
    cache_blob.write_bytes(bytes(flipped))
    opened_bitflip = kata.open(folder, c.library)
    with pytest.raises(ValueError, match="corrupt store blob"):
        _ = opened_bitflip["M"]

    # 3. Missing cache digests.json degrades cleanly to cold rebuild.
    cache_blob.write_bytes(original_cache_bytes)
    (folder / "cache" / "digests.json").unlink()
    toy.CALLS.clear()
    rebuilt = kata.open(folder, c.library)
    assert toy.xs(rebuilt["M"]) == toy.xs(c["M"])
    assert "shift" in toy.CALLS


def test_inplace_save_overwrites_tampered_cache_when_digests_missing(tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415

    from kata.core import value as core_value  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0]))
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")

    push_fp = c._evaluation.fingerprint("push")  # noqa: SLF001
    cache_blob = folder / "cache" / f"{push_fp}.npz"
    core_value.save(cache_blob, {"value": toy.points(999.0, 999.0)})
    (folder / "cache" / "digests.json").unlink()

    # Cold rebuild ignores the unverified cache, and in-place save must overwrite the tampered blob
    # rather than hashing it into a fresh digests.json.
    toy.CALLS.clear()
    rebuilt = kata.open(folder, c.library)
    assert toy.xs(rebuilt["M"]) == toy.xs(c["M"])
    assert "shift" in toy.CALLS

    kata.save(rebuilt, folder, cache="reachable")
    assert (folder / "cache" / "digests.json").is_file()
    assert list((folder / "cache").glob("*.tmp")) == []

    toy.CALLS.clear()
    reopened = kata.open(folder, c.library)
    assert toy.xs(reopened["M"]) == toy.xs(c["M"])
    assert toy.CALLS == []


def test_tampered_kept_and_array_blobs_fail_sha256_verification(tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0])).freeze("follow")
    folder = tmp_path / "saved"
    kata.save(c, folder, cache="reachable")
    assert (folder / "kept" / "digests.json").is_file()

    # Tampered kept/ (frozen) `.npz` is caught immediately on kata.open.
    kept_blob = next((folder / "kept").glob("*.npz"))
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
