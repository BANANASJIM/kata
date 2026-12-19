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
    assert both.missing({"first": missing_ref, "second": missing_ref}) == [("gone", 1)]

    # Plain dicts that happen to contain an "asset" key are not mistaken for asset references.
    plain = {
        "label": {"asset": "not-a-ref"},
        "extra": {"asset": "gone", "version": 1, "sha256": "0" * 64, "note": "extra"},
        "bad_ver": {"asset": "gone", "version": True, "sha256": "0" * 64},
    }
    assert both.missing(plain) == []
    assert both.resolve(plain) == plain

    # An asset reference whose recorded sha256 disagrees with the Library is refused.
    tampered = {**first.ref, "sha256": "f" * 64}
    with pytest.raises(kata.Refused, match="sha256"):
        both.resolve(tampered)
