"""Finding tools by what one wants to do."""

import inspect
import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest

import kata
from kata import search

TOOLS = {
    name: search.Entry(name, summary, f"{summary}\n\n{text}")
    for name, summary, text in (
        ("ring_insert", "Insert an edge loop.", "Cut the strip of quads that a seed edge crosses."),
        ("clearance", "Push points out of a surface.", "Near points move."),
        ("eye_layers", "Build the layers of an eye.", "White, iris, upper and lower eyelashes."),
        ("export_usd", "Export to OpenUSD.", ""),
    )
}
# What agents and artists ask for, with the tools that are right answers, the one meant first. No tool does what has an
# empty list. Write one as you would say it without having read the docstring.
ASKS: dict[str, list[str]] = json.loads(Path(__file__).with_name("tool_asks.json").read_text(encoding="utf-8"))
ANSWERED = {ask: right for ask, right in ASKS.items() if right}
UNANSWERED = ASKS.keys() - ANSWERED.keys()
TOP = 3


@cache
def _ask(question: str) -> dict[str, Any]:
    result: dict[str, Any] = kata.spec(search=question)
    return result


def _names(question: str) -> list[str]:
    result = _ask(question)
    return [entry["name"] for entry in result["found"] or result["nearest"]]


def _entries(**texts: tuple[str, str]) -> dict[str, search.Entry]:
    return {name: search.Entry(name, summary, f"{summary}\n\n{text}") for name, (summary, text) in texts.items()}


def _best(question: str, entries: dict[str, search.Entry] = TOOLS) -> list[str]:
    return list(search.rank(question, entries).best)


def _public() -> set[str]:
    overview = kata.spec()
    tools = {f"{name}.{tool}" for name in kata.algorithms.__all__ for tool in overview["modules"][name]["tools"]}
    return tools | set(overview["api"])


@pytest.fixture(scope="module")
def places() -> dict[str, int]:
    """The place of the first right answer to each ask, or the number of answers if none is right."""
    found = {ask: _names(ask) for ask in ANSWERED}
    return {
        ask: next((place for place, name in enumerate(found[ask]) if name in right), TOP)
        for ask, right in ANSWERED.items()
    }


def test_every_public_tool_is_found_by_an_ask(places: dict[str, int]) -> None:
    """A new tool needs an ask in `tool_asks.json` that finds it among the first three."""
    meant = {right[0] for right in ANSWERED.values()}
    assert meant == _public()
    lost = meant - {right[0] for ask, right in ANSWERED.items() if places[ask] < TOP}
    assert not lost, "say in the first line of the docstring what one would want it for"


def test_most_asks_find_the_right_tool_first(places: dict[str, int]) -> None:
    assert sum(place == 0 for place in places.values()) / len(places) > 0.7
    assert sum(place < TOP for place in places.values()) / len(places) > 0.88
    assert sum("absent" in _ask(ask) for ask in UNANSWERED) / len(UNANSWERED) > 0.55
    assert sum(not _ask(ask)["found"] for ask in UNANSWERED) / len(UNANSWERED) > 0.7
    assert sum(not _ask(ask)["found"] for ask in ANSWERED) / len(ANSWERED) < 0.07


def test_public_members_are_listed() -> None:
    """What `kata` and the values an agent works with offer is in `kata.spec("api")`, and so can be found."""
    unlisted = {"kata.Algorithm", "kata.Asset", "kata.Failed", "kata.Refused", "kata.StepWarning"}
    callables = {f"kata.{name}" for name in kata.__all__ if callable(getattr(kata, name))}
    assert callables - _public() == unlisted
    for kind in (kata.Character, kata.Picture, kata.Sheet):
        members = {name for name, member in vars(kind).items() if name[0] != "_" and inspect.getdoc(member)}
        fields = set(getattr(kind, "__dataclass_fields__", ()))
        assert {f"{kind.__name__}.{name}" for name in members - fields} <= _public()


def test_a_result_is_short_and_says_why_and_what_next() -> None:
    result = kata.spec(search="bald spot on the scalp")
    assert result["found"][0]["name"] == "surface.coverage_raycast"
    assert "kata.spec('surface.coverage_raycast')" in result["next"]
    assert "zebra" in kata.spec(search="zebra stripes")["found"][0]["match"]
    for question in ("hair", "mesh", "point", "fit the curves of a cage to a reference"):
        result = kata.spec(search=question)
        assert 0 < len(result["found"]) <= 6
        assert len(repr(result)) < 2500


def test_plain_words_in_place_of_a_name_are_searched_for() -> None:
    assert kata.spec("hair") == kata.spec(search="hair")
    assert "mesh.combine" in [entry["name"] for entry in kata.spec("attach hand")["found"]]
    with pytest.raises(kata.Refused, match=r"search=(.|\n)*mesh\.combine"):
        kata.spec("attach_hand_to_body")


def test_a_spec_is_short_and_says_where_the_rest_is() -> None:
    brief = kata.spec("subd_fit")
    assert len(repr(brief)) < 6000
    assert "search=" in brief["more"]
    assert "boundary_locks" in brief["more"]
    assert set(brief["schemas"]) == {"SubdFitSettings"}
    assert "SubdStageSpec" in brief["types"]
    assert kata.spec("SubdStageSpec")["fields"]["tangent"]["range"] == "[0, 1]"


def test_a_name_that_is_not_there_says_what_to_do(tmp_path: Path) -> None:
    library = kata.Library(tmp_path)
    for given in ({"library": library}, {"version": 1}):
        with pytest.raises(kata.Refused, match=r"Did you mean .*'weld'"):
            kata.spec("wled", **given)
    library.add("agent/trim", "text", kind="note", source="test", author="test", license="MIT")
    with pytest.raises(kata.Refused, match=r"pass library="):
        kata.spec("agent/trim")
    with pytest.raises(kata.Refused, match=r"Did you mean 'agent/trim'"):
        kata.spec("agent/trin", library=library)


def test_a_question_about_one_tool_gives_the_parts_of_its_text() -> None:
    part = kata.spec("subd_fit", search="mirror midline")
    assert "`mirror`" in part["found"][0]
    assert len(repr(part)) < 2000
    assert kata.spec("subd_fit", search="qwertz")["found"] == []
    with pytest.raises(kata.Refused, match="no docstring"):
        kata.spec("standard", search="iris")


def test_words_may_be_missing_inflected_or_part_of_a_longer_one() -> None:
    assert _best("inserting edge loops here")[0] == "ring_insert"
    assert _best("lash") == _best("lashes") == _best("eyelash") == ["eye_layers"]
    assert _best("usd")[0] == "export_usd"


def test_letters_inside_a_word_are_no_match() -> None:
    assert _best("ear") == []


def test_other_words_for_the_same_thing_count_less_than_the_word_itself() -> None:
    assert _best("garment", _entries(a=("Cloth.", ""), b=("Garment.", ""), c=("Stone.", ""))) == ["b", "a"]


def test_a_summary_counts_more_than_a_text_and_only_one_passage_counts() -> None:
    assert _best("smooth", _entries(a=("Other.", "So smooth."), b=("Smooth.", ""))) == ["b", "a"]
    entries = _entries(a=("Long.", "A ridge.\n\nA valley.\n\nA plain."), b=("Short.", "A ridge, valley and plain."))
    found = search.rank("ridge valley plain", entries)
    assert list(found.best) == ["b", "a"]
    assert found.best["b"] == "A ridge, valley and plain."


def test_rare_words_and_full_answers_count_more() -> None:
    common = {f"n{k}": ("", "One row.") for k in range(8)}
    assert _best("ridge row", _entries(**common, wall=("", "One ridge.")))[0] == "wall"
    assert _best("ridge row", _entries(a=("", "One ridge."), b=("", "Ridge, row."), c=("", "One row.")))[0] == "b"


def test_what_nothing_answers_is_said() -> None:
    found = search.rank("insret quux zorp loop", TOOLS)
    assert not found.answered
    assert list(found.best) == ["ring_insert"]
    assert found.unknown == {"insret": ["insert"], "quux": [], "zorp": []}
    assert not search.rank("edgeloop", TOOLS).answered
    assert list(search.rank("edgeloop", TOOLS).best) == ["ring_insert"]
    assert "unknown" not in kata.spec(search="weld")
    nothing = kata.spec(search="qwertz")
    assert nothing["found"] == nothing["nearest"] == []
    assert nothing["unknown"] == {"qwertz": []}
    assert "does not mean that there is none" in nothing["next"]


def test_what_kata_does_is_never_said_to_be_left_out() -> None:
    assert [ask for ask in ANSWERED if "absent" in _ask(ask)] == []


def test_common_words_in_a_text_do_not_answer_for_an_unknown_one() -> None:
    entries = _entries(a=("Set the fabric.", "Write the body to a slot and read it back."), b=("Draw print.", ""))
    assert search.rank("write back", entries).answered
    assert not search.rank("write graffiti back", entries).answered
    assert search.rank("fabric graffiti", entries).answered


def test_what_kata_leaves_out_is_said() -> None:
    result = kata.spec(search="walk cycle animation")
    assert result["found"] == []
    assert "Animation" in result["absent"]


def test_a_question_without_an_english_word_says_so() -> None:
    for question in ("睫毛", "", "how to do it"):
        with pytest.raises(kata.Refused, match="reads English words"):
            kata.spec(search=question)
    assert kata.spec(search="weld 接缝")["unknown"] == {"接缝": []}


def test_passages_are_paragraphs_items_and_rows_without_examples() -> None:
    doc = """First line.

A paragraph
on two lines.

- `a`: one item
  that goes on
- `b`: another item

| key | row |

    code = 1

>>> example()
output of it"""
    assert search.passages(doc) == (
        "A paragraph on two lines.",
        "- `a`: one item that goes on",
        "- `b`: another item",
        "| key | row |",
    )


@pytest.mark.parametrize(
    ("typo", "name"),
    [
        ("symetrize", "symmetrize"),
        ("kata.orbit_camra", "kata.orbit_camera"),
        ("orbit_camra", "kata.orbit_camera"),
        ("export_vrmm", "kata.export_vrm"),
        ("Character.apply_step", "Character.apply_steps"),
        ("Library.ad", "Library.add"),
    ],
)
def test_a_misspelled_name_is_refused_with_the_right_one(typo: str, name: str) -> None:
    with pytest.raises(kata.Refused, match=r"kata\.spec\(search=") as error:
        kata.spec(typo)
    assert repr(name) in str(error.value)


def test_one_unknown_word_does_not_empty_a_strong_search_match() -> None:
    for question, expected in (
        ("configure cel shader color and ink line", "shading.material_set"),
        ("calculate vertex normals with crease angle", "shading.recompute_normals"),
        ("garbage collect unused cached files in store", "kata.gc"),
    ):
        result = kata.spec(search=question)
        assert result["found"], (question, result)
        assert result["found"][0]["name"] == expected
        assert result["unknown"]
        assert "No tool knows" in result["next"]

    for out_of_scope, missing_word in (
        ("frobnicate quantum flux", "frobnicate"),
        ("load a csv file from disk", "csv"),
        ("mp4 video of the turntable", "mp4"),
        ("retopologize a sculpt automatically", "retopologize"),
        ("push the project to github", "github"),
        ("unfold mesh for papercraft", "papercraft"),
    ):
        result = kata.spec(search=out_of_scope)
        assert result["found"] == [], (out_of_scope, result)
        assert f"'{missing_word}'" in result["next"]
        assert "No tool knows" in result["next"]


def test_camel_case_and_stemmer_preserve_joined_and_plural_forms() -> None:
    assert {"materialx", "material"} <= set(search.words("MaterialX"))
    assert {"github", "git", "hub"} <= set(search.words("GitHub"))
    assert search.stem("iris") == search.stem("irises")
    assert search.stem("eyeball") == search.stem("eyeballs")
    assert search.stem("body") == search.stem("bodies")
    assert search.stem("cell") == search.stem("cells")
    assert search.stem("cell") != search.stem("cel")
    assert "shading.material_from_mtlx" in [
        entry["name"] for entry in kata.spec(search="import materialx shader file")["found"][:3]
    ]
    assert "unknown" not in kata.spec(search="camera to view FaceIDs")
    assert "unknown" not in kata.spec(search="insert EdgeLoop on mesh")


def test_real_review_queries_find_the_right_tool_first() -> None:
    for question, expected in (
        ("pull a mesh to lines that I draw", "surface.subd_fit"),
        ("mirror a mesh across X", "mesh.mirror"),
        ("reflect a mesh across a symmetry plane", "mesh.mirror"),
        ("camera to view face IDs", "mesh.locate"),
        ("turntable", "kata.sheet"),
        ("floating straps", "skin.closest_points"),
        ("find gaps between locks", "surface.coverage_raycast"),
        ("make a strap from a line", "surface.surface_sweep"),
        ("align boundary vertices between two meshes", "mesh.seam_sync"),
        ("synchronize boundary normals and skin weights", "mesh.seam_sync"),
        ("distance between two meshes", "skin.closest_points"),
        ("measure the gap between a hat and a head", "skin.closest_points"),
        ("check whether a posed body cuts into itself", "skin.limb_crossings"),
        ("give a mesh weights by distance to its bones", "skin.bind_chains"),
        ("keep cloth out of the body", "deform.resolve_clearance"),
    ):
        result = kata.spec(search=question)
        assert result["found"], (question, result)
        assert result["found"][0]["name"] == expected, (question, result["found"][:3])
