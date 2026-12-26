"""Finding tools by what one wants to do."""

from pathlib import Path

import pytest

import kata
from kata import search

TOOLS = {
    "ring_insert": ("ring_insert", "Insert an edge loop.", "Cut the strip of quads that a seed edge crosses."),
    "clearance": ("clearance", "Push points out of a surface.", "Near points move."),
    "eye_layers": ("eye_layers", "Build the layers of an eye.", "White, iris, upper and lower eyelashes."),
    "export_usd": ("export_usd", "Export to OpenUSD.", ""),
}


def _best(question: str) -> list[str]:
    return search.rank(question, TOOLS)[0]


def test_words_may_be_missing_inflected_or_part_of_a_longer_one() -> None:
    assert _best("inserting edge loops here") == ["ring_insert"]
    assert _best("lash") == _best("lashes") == _best("eyelash") == ["eye_layers"]
    assert _best("usd")[0] == "export_usd"


def test_letters_inside_a_word_are_no_match() -> None:
    assert _best("ear") == []


def test_a_name_counts_more_than_a_text() -> None:
    assert _best("edge")[0] == "ring_insert"
    both = {"a": ("smooth", "", ""), "b": ("other", "", "smooth")}
    assert search.rank("smooth", both)[0] == ["a", "b"]


def test_a_word_that_only_matched_a_part_is_told_too() -> None:
    best, unknown = search.rank("eyelahses lashing", {"e": ("e", "", "lash"), "f": ("f", "eyelashes", "")})
    assert best
    assert unknown == {"eyelahses": ["eyelashes"]}
    best, unknown = search.rank("edgeloop", TOOLS)
    assert best == ["ring_insert"]
    assert unknown == {"edgeloop": ["edge", "loop"]}


def test_a_question_without_an_english_word_says_so() -> None:
    for question in ("睫毛", "", "how to do it"):
        with pytest.raises(kata.Refused, match="reads English words"):
            kata.spec(search=question)
    assert kata.spec(search="weld 接缝")["unknown"] == {"接缝": []}


def test_rare_words_whole_words_and_full_matches_count_more() -> None:
    common = {f"n{k}": (f"n{k}", "", "row") for k in range(8)}
    rare = common | {"wall": ("wall", "", "ridge")}
    assert search.rank("ridge row", rare)[0][0] == "wall"
    assert search.rank("zip", {"a": ("a", "", "zipper"), "b": ("b", "", "zip")})[0] == ["b", "a"]
    split = {"a": ("a", "", "ridge"), "b": ("b", "", "ridge row"), "c": ("c", "", "row")}
    assert search.rank("ridge row", split)[0][0] == "b"
    whole = {"a": ("ridge", "", ""), "b": ("b", "a ridge and a row", ""), "c": ("c", "", "row")}
    assert search.rank("ridge row", whole)[0][0] == "b"
    assert "far" not in search.rank("ridge", {"ridge": ("ridge", "", ""), "far": ("far", "", "ridgeline")})[0]


def test_unknown_words_come_with_near_ones() -> None:
    best, unknown = search.rank("insret quux loop", TOOLS)
    assert best == ["ring_insert"]
    assert unknown == {"insret": ["insert"], "quux": []}
    assert "unknown" not in kata.spec(search="weld")
    assert kata.spec(search="qwertz") == {"steps": [], "queries": [], "api": [], "unknown": {"qwertz": []}}


@pytest.mark.parametrize(
    ("question", "tool"),
    [
        ("eyelash", "layer_strip"),
        ("brow", "layer_strip"),
        ("makeup", "layer_strip"),
        ("makeup", "paint"),
        ("blush", "paint"),
        ("lip colour", "paint"),
        ("parallax", "material_set"),
        ("smile", "eye_gaze"),
        ("teeth", "surface_loft"),
        ("viseme", "morph"),
        ("morph from two shapes", "morph"),
        ("mouth cavity", "roll_in"),
        ("fill hole", "roll_in"),
        ("edge loop insert", "ring_insert"),
        ("move pole", "pole_move"),
        ("replace a patch of faces", "patch_replace"),
        ("attach head to body", "combine"),
        ("clothes clip through skin", "resolve_clearance"),
        ("flip normals", "flip_faces"),
        ("reverse winding", "flip_faces"),
    ],
)
def test_common_ways_to_say_it_find_the_tool(question: str, tool: str) -> None:
    assert tool in [entry["id"] for entry in kata.spec(search=question)["steps"][:3]]


def test_unknown_id_suggests_a_callable_spelling() -> None:
    with pytest.raises(kata.Refused, match=r"Did you mean .*symmetrize"):
        kata.spec("symetrize")
    with pytest.raises(kata.Refused, match=r"kata\.spec") as error:
        kata.spec("qqzzxx")
    assert "Did you mean" not in str(error.value)


def test_camera_concepts_find_the_camera_builders() -> None:
    for phrase in ("orthographic camera", "ortho camera"):
        results = kata.spec(search=phrase)
        assert "unknown" not in results
        names = [entry["name"] for entry in results["api"]]
        assert "kata.orbit_camera" in names[:2]
        assert "kata.image_camera" in names


def test_catalog_synonyms_name_real_entries() -> None:
    names = search._synonyms(Path(__file__).resolve().parents[2] / "assets/search_synonyms.json")  # noqa: SLF001
    for name in names:
        assert kata.spec(name)


@pytest.mark.parametrize("bad", ["[]", '{"op": "text"}', '{"op": []}', '{"op": [1]}', '{"op": [" "]}'])
def test_malformed_synonyms_are_refused(tmp_path: Path, bad: str) -> None:
    asset = tmp_path / "search_synonyms.json"
    asset.write_text(bad)
    with pytest.raises(ValueError, match="search_synonyms"):
        search._synonyms(asset)  # noqa: SLF001


@pytest.mark.parametrize(
    ("typo", "name"),
    [
        ("kata.orbit_camra", "kata.orbit_camera"),
        ("orbit_camra", "kata.orbit_camera"),
        ("export_vrmm", "kata.export_vrm"),
        ("Character.apply".replace("pp", "p"), "Character.apply"),
        ("Library.ad", "Library.add"),
    ],
)
def test_spec_suggests_canonical_api_names(typo: str, name: str) -> None:
    with pytest.raises(kata.Refused) as error:
        kata.spec(typo)
    assert f"Did you mean {name!r}" in str(error.value)
