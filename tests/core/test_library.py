"""The Library: assets by id and version, in one folder or several searched in order."""

from pathlib import Path

import numpy as np
import pytest

import kata
from tests.core import toy


def test_several_folders_are_searched_in_order_and_adding_goes_to_the_first(tmp_path: Path) -> None:
    shipped = kata.Library(tmp_path / "shipped")
    base = shipped.add("base", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    both = kata.Library(tmp_path / "local", tmp_path / "shipped")
    assert toy.xs(both.get("base").content) == [0, 1]

    newer = both.add("base", toy.points(0, 2), kind="geometry", **toy.ABOUT)
    assert (newer.version, both.versions("base"), shipped.versions("base")) == (2, [1, 2], [1])
    assert (tmp_path / "local" / "base" / "2" / "asset.json").exists()
    assert both.get("base", 1) == base


def test_one_id_and_version_with_different_content_in_two_folders_is_refused(tmp_path: Path) -> None:
    kata.Library(tmp_path / "a").add("base", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    kata.Library(tmp_path / "b").add("base", toy.points(0, 3), kind="geometry", **toy.ABOUT)
    with pytest.raises(kata.Refused, match="base version 1 has different content"):
        kata.Library(tmp_path / "a", tmp_path / "b").get("base")


def test_one_id_and_version_with_matching_content_in_two_folders_is_returned(tmp_path: Path) -> None:
    first = kata.Library(tmp_path / "a").add("base", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    kata.Library(tmp_path / "b").add("base", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    both = kata.Library(tmp_path / "a", tmp_path / "b")
    assert both.get("base", 1) == first
    missing_ref = {"asset": "gone", "version": 1, "sha256": "0" * 64}
    told = both.lacking({"first": missing_ref, "second": missing_ref, "third": first.ref})
    assert told == "the Library lacks asset gone version 1; add a folder that holds it to the Library"

    # Plain dicts that happen to contain an "asset" key are not mistaken for asset references.
    plain = {
        "label": {"asset": "not-a-ref"},
        "extra": {"asset": "gone", "version": 1, "sha256": "0" * 64, "note": "extra"},
        "bad_ver": {"asset": "gone", "version": True, "sha256": "0" * 64},
    }
    assert both.lacking(plain) == ""
    assert both.resolve(plain) == plain

    # An asset reference whose recorded sha256 disagrees with the Library is refused.
    tampered = {**first.ref, "sha256": "f" * 64}
    with pytest.raises(kata.Refused, match="sha256"):
        both.resolve(tampered)


def test_library_caches_assets_and_invalidates_on_disk_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os  # noqa: PLC0415

    from kata.core import value as core_value  # noqa: PLC0415

    loads = 0
    real_load = core_value.load

    def counting_load(file: Path) -> tuple[dict[str, core_value.Value], object]:
        nonlocal loads
        loads += 1
        return real_load(file)

    monkeypatch.setattr(core_value, "load", counting_load)

    # add() warms the cache so immediate get()/resolve() do not re-read disk.
    lib = kata.Library(tmp_path / "a")
    added = lib.add("mesh", toy.points(1, 2), kind="geometry", extra={"tag": ["v1"]}, **toy.ABOUT)
    got = lib.get("mesh", 1)
    assert got == added
    assert lib.resolve(added.ref) is added.content
    assert loads == 0
    # Mutating returned extra metadata does not poison the cached asset.
    got.extra["tag"].append("mutated")
    assert lib.get("mesh", 1).extra == {"tag": ["v1"]}

    # A fresh Library reads disk once per (id, version) and serves repeats from memory.
    fresh = kata.Library(tmp_path / "a")
    first = fresh.get("mesh", 1)
    second = fresh.get("mesh", 1)
    assert first == second
    assert first.content is second.content
    assert fresh.resolve(first.ref) is first.content
    assert loads == 1

    # Adding version 2 updates latest get() while keeping version 1 cached.
    v2 = fresh.add("mesh", toy.points(3, 4), kind="geometry", **toy.ABOUT)
    assert fresh.get("mesh") == v2
    assert fresh.get("mesh", 1).content is first.content
    assert loads == 1

    # Recipe dict content matches JSON disk representation (tuples -> lists) and is isolated from caller mutations.
    recipe_data: dict[str, object] = {"attributes": 1, "protocol": 1, "entries": ()}
    fresh.add("rec", recipe_data, kind="recipe", **toy.ABOUT)
    recipe_data["entries"] = ["mutated"]
    loaded_rec = fresh.get("rec", 1)
    assert loaded_rec.content == {"attributes": 1, "protocol": 1, "entries": []}
    loaded_rec.content["entries"].append("tampered")
    assert fresh.get("rec", 1).content == {"attributes": 1, "protocol": 1, "entries": []}

    # On-disk content tampering invalidates the cache and raises Refused.
    content_file = tmp_path / "a" / "mesh" / "1" / "content.npz"
    core_value.save(content_file, {"": toy.points(9, 9, 9)})
    st = content_file.stat()
    os.utime(content_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    with pytest.raises(kata.Refused, match="sha256"):
        fresh.get("mesh", 1)

    # Introducing a conflicting copy in a second root invalidates the cache.
    root_a, root_b = tmp_path / "multi_a", tmp_path / "multi_b"
    kata.Library(root_a).add("shared", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    multi = kata.Library(root_a, root_b)
    assert multi.get("shared", 1).version == 1
    kata.Library(root_b).add("shared", toy.points(0, 9), kind="geometry", **toy.ABOUT)
    with pytest.raises(kata.Refused, match="different content"):
        multi.get("shared", 1)


def test_library_add_stages_atomically_and_cleans_up_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import errno  # noqa: PLC0415

    lib = kata.Library(tmp_path / "lib")
    with pytest.raises(ValueError, match="JSON compliant"):
        lib.add("bad", toy.points(0, 1), kind="geometry", extra={"x": float("nan")}, **toy.ABOUT)
    assert lib.versions("bad") == []
    assert not list((tmp_path / "lib" / "bad").glob(".tmp.*"))

    # A stale hidden .tmp.* directory is invisible to versions() and get().
    stale = tmp_path / "lib" / "mesh" / ".tmp.1234.deadbeef"
    stale.mkdir(parents=True)
    assert lib.versions("mesh") == []
    added = lib.add("mesh", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    assert added.version == 1
    assert lib.versions("mesh") == [1]
    assert lib.get("mesh", 1).sha256 == added.sha256

    # Genuine EACCES when destination does not exist raises immediately instead of spinning forever.
    def deny_rename(self: Path, target: Path) -> Path:
        raise PermissionError(errno.EACCES, "permission denied", str(self), None, str(target))

    monkeypatch.setattr(Path, "rename", deny_rename)
    with pytest.raises(PermissionError, match="permission denied"):
        lib.add("denied", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    assert not list((tmp_path / "lib" / "denied").glob(".tmp.*"))


def test_library_add_deduplicates_identical_content_and_metadata(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    tri = toy.points(0, 1, 2)

    first = lib.add("tri", tri, kind="geometry", **toy.ABOUT)
    second = lib.add("tri", tri, kind="geometry", **toy.ABOUT)
    third = lib.add("tri", tri, kind="geometry", **toy.ABOUT)
    assert first.version == 1
    assert second == first
    assert third == first
    assert lib.versions("tri") == [1]

    # Different content creates version 2.
    other = lib.add("tri", toy.points(0, 1, 3), kind="geometry", **toy.ABOUT)
    assert other.version == 2
    assert lib.versions("tri") == [1, 2]

    # Different metadata creates version 3 even with identical content.
    tagged = lib.add("tri", tri, kind="geometry", extra={"tag": "alt"}, **toy.ABOUT)
    assert tagged.version == 3
    assert lib.versions("tri") == [1, 2, 3]

    # Re-adding identical content + metadata matches the existing version instead of creating version 4.
    again = lib.add("tri", tri, kind="geometry", **toy.ABOUT)
    assert again == first
    assert lib.versions("tri") == [1, 2, 3]


def test_text_assets_remain_strings_when_resolved_and_reopened(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path)
    text = "first line\r\nsecond line\n"
    asset = lib.add("notes", text, kind="document", **toy.ABOUT)
    assert asset.content == text
    assert lib.resolve(asset.ref) == text
    assert kata.Library(tmp_path).resolve(asset.ref) == text


def test_library_dedup_checks_metadata_without_loading_unrelated_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kata.core import value as core_value  # noqa: PLC0415

    root = tmp_path / "lib"
    writer = kata.Library(root)
    v1 = writer.add("mesh", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    writer.add("mesh", toy.points(3, 4), kind="geometry", **toy.ABOUT)

    # Corrupt unrelated v2 content.npz on disk; adding v3 must still succeed without loading v1 or v2.
    (root / "mesh" / "2" / "content.npz").unlink()

    loads = 0
    real_load = core_value.load

    def counting_load(file: Path) -> tuple[dict[str, core_value.Value], object]:
        nonlocal loads
        loads += 1
        return real_load(file)

    monkeypatch.setattr(core_value, "load", counting_load)

    cold = kata.Library(root)
    v3 = cold.add("mesh", toy.points(5, 6), kind="geometry", **toy.ABOUT)
    assert v3.version == 3
    assert loads == 0
    assert ("mesh", 1) not in cold._cache  # noqa: SLF001
    assert ("mesh", 2) not in cold._cache  # noqa: SLF001

    # Re-adding content matching v1 verifies and returns v1 (1 load for the matched version only).
    reused = cold.add("mesh", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    assert reused == v1
    assert loads == 1


def test_library_cache_lru_byte_budget_and_purity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kata.core import value as core_value  # noqa: PLC0415

    with pytest.raises(ValueError, match="max_cache_bytes"):
        kata.Library(tmp_path, max_cache_bytes=0)
    with pytest.raises(ValueError, match="max_cache_bytes"):
        kata.Library(tmp_path, max_cache_bytes=True)

    root = tmp_path / "lib"
    d1 = kata.Data(1, {"buf": np.zeros(100, dtype=np.uint8)})
    d2 = kata.Data(2, {"buf": np.ones(100, dtype=np.uint8)})
    d3 = kata.Data(3, {"buf": np.full(100, 2, dtype=np.uint8)})
    big = kata.Data(4, {"buf": np.full(500, 3, dtype=np.uint8)})

    # Budget fits two 100-byte entries (200 bytes), rejects oversized 500-byte entry without displacing smaller ones.
    lib = kata.Library(root, max_cache_bytes=200)
    a1 = lib.add("d1", d1, kind="data", **toy.ABOUT)
    a2 = lib.add("d2", d2, kind="data", **toy.ABOUT)
    assert lib.cache_bytes == 200
    assert lib.max_cache_bytes == 200

    # Touch d1 so d2 becomes LRU, then add d3 -> d2 is evicted, d1 + d3 remain.
    assert lib.get("d1", 1) == a1
    a3 = lib.add("d3", d3, kind="data", **toy.ABOUT)
    assert lib.cache_bytes == 200
    assert ("d1", 1) in lib._cache  # noqa: SLF001
    assert ("d2", 1) not in lib._cache  # noqa: SLF001
    assert ("d3", 1) in lib._cache  # noqa: SLF001

    # Adding oversized entry does not displace d1 or d3.
    a_big = lib.add("big", big, kind="data", **toy.ABOUT)
    assert ("d1", 1) in lib._cache  # noqa: SLF001
    assert ("d3", 1) in lib._cache  # noqa: SLF001
    assert ("big", 1) not in lib._cache  # noqa: SLF001
    assert lib.cache_bytes == 200

    # Decision 0033 purity: evicted d2 and uncached big reload identically from disk.
    loads = 0
    real_load = core_value.load

    def counting_load(file: Path) -> tuple[dict[str, core_value.Value], object]:
        nonlocal loads
        loads += 1
        return real_load(file)

    monkeypatch.setattr(core_value, "load", counting_load)
    assert lib.get("d2", 1) == a2
    assert lib.get("big", 1) == a_big
    assert lib.get("d3", 1) == a3
    assert loads == 2
    assert lib.cache_bytes <= 200


def test_library_ids_discovery_and_id_validation(tmp_path: Path) -> None:
    r1, r2 = tmp_path / "r1", tmp_path / "r2"
    l1 = kata.Library(r1)
    l2 = kata.Library(r2)
    l1.add("parts/body", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    l1.add("notes/info", "hello", kind="document", **toy.ABOUT)
    l2.add("recipes/sub", {"attributes": 1, "protocol": 1, "entries": []}, kind="recipe", **toy.ABOUT)
    l2.add("parts/body", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    l2.add("agent/op", "def f(): pass\n", kind="algorithm", extra={"entry": "f"}, **toy.ABOUT)
    # Hidden staging dir is ignored by ids().
    (r1 / "parts" / "body" / ".tmp.999.abc").mkdir(parents=True)

    both = kata.Library(r1, r2)
    assert both.ids() == ["agent/op", "notes/info", "parts/body", "recipes/sub"]
    assert both.ids(kind="geometry") == ["parts/body"]
    assert both.ids(kind="recipe") == ["recipes/sub"]
    assert both.ids(form="code") == ["agent/op"]
    assert both.ids(form="text") == ["notes/info"]
    assert both.ids(kind="geometry", form="value") == ["parts/body"]
    assert both.ids(kind="geometry", form="text") == []
    with pytest.raises(kata.Refused, match="unknown asset form"):
        both.ids(form="binary")

    # Reject invalid asset IDs (path traversal, absolute, empty/numeric/tmp segments, control chars, whitespace).
    for bad_id in (
        "",
        " ",
        "   ",
        " body",
        "body ",
        "a/ /b",
        "a b",
        "a\tb",
        "/abs",
        "mesh/",
        "a//b",
        ".",
        "..",
        "../escape",
        "a/../b",
        "a\\b",
        "a\x00b",
        "1",
        "body/1",
        "body/2/sub",
        "a/.tmp.x",
    ):
        with pytest.raises(kata.Refused, match="asset id"):
            l1.add(bad_id, toy.points(0, 1), kind="geometry", **toy.ABOUT)
        assert l1.versions(bad_id) == []

    # Valid hex kept IDs and nested POSIX IDs are accepted.
    kept_asset = l1.add("kept/" + "a" * 64, kata.Data(1), kind="kept", **toy.ABOUT)
    assert kept_asset.version == 1
    assert ("kept/" + "a" * 64) in l1.ids(kind="kept")


def test_library_lacking_rejects_traversal_and_invalid_versions(tmp_path: Path) -> None:
    outside = kata.Library(tmp_path / "outside")
    secret_txt = outside.add("secret", "hello", kind="document", **toy.ABOUT)
    (tmp_path / "lib").mkdir()
    inside = kata.Library(tmp_path / "lib")

    # Traversal ref must be rejected before joining against self.roots (never report present).
    traversal_ref = {"asset": "../outside/secret", "version": 1, "sha256": secret_txt.sha256}
    with pytest.raises(kata.Refused, match="asset id"):
        inside.lacking(traversal_ref)

    # Non-positive versions must be rejected in lacking().
    for bad_version in (0, -1):
        with pytest.raises(kata.Refused, match="asset version"):
            inside.lacking({"asset": "secret", "version": bad_version, "sha256": secret_txt.sha256})


def test_library_ignores_non_ascii_digit_version_dirs(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    lib = kata.Library(root)
    lib.add("foo", kata.Data(1), kind="data", **toy.ABOUT)
    # Non-ASCII superscript digit directory on disk must not crash ids() or versions().
    bad_dir = root / "foo" / "\u00b2"
    bad_dir.mkdir(parents=True)
    (bad_dir / "asset.json").write_text("{}", encoding="utf-8")

    assert lib.versions("foo") == [1]
    assert lib.ids() == ["foo"]
