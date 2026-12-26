"""The Library: assets by id and version, in one folder or several searched in order."""

from pathlib import Path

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
