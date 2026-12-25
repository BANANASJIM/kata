"""A character comes from its recipe, its kept values and the Library: a given value stays, a cache never tells."""

from __future__ import annotations

import importlib.util
import shutil
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms.source import load
from kata.core import value
from kata.core.store import Store
from tests.core import toy

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from kata.core.algorithm import Algorithm

ONE, TWO = toy.points(1, 2), toy.points(7, 8)


def _part(folder: Path) -> kata.Character:
    lib = toy.library(folder)
    part = lib.add("part", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    return kata.Character(lib).apply(load, "M", id="part", value=part)


def _agent_same(library: kata.Library, folder: Path, more: str = "") -> Algorithm:
    file = folder / "agent_same.py"
    file.write_text(f"import kata\ndef same(geometry: kata.Geometry, {more}) -> kata.Geometry:\n    return geometry\n")
    spec = importlib.util.spec_from_file_location("agent_same", file)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return kata.algorithm.publish(library, module.same, id="agent/same", **toy.ABOUT)


def _bare(character: kata.Character) -> kata.Character:
    """The same recipe where the agent's code is gone and nothing is cached."""
    shutil.rmtree(character.library.roots[0] / "agent")
    return kata.Character(kata.Library(character.library.roots[0]), character.recipe)


def _waiting(folder: Path) -> kata.Character:
    """`made` has no code, and `after` reads it."""
    c = _part(folder)
    c = c.apply(_agent_same(c.library, folder), "M", id="made").apply(toy.shift, "M", id="after", delta=10)
    c = _bare(c)
    assert c.pending == ["made"]
    return c


def _two_waiting(folder: Path) -> kata.Character:
    """Neither `first` nor `second`, which reads it, has code; `beside` reads `first` too."""
    c = _part(folder)
    same = _agent_same(c.library, folder)
    c = c.apply(same, "M", id="first").apply(same, "M", id="second").apply(toy.shift, "M", id="after", delta=10)
    return _bare(c.apply(toy.shift, "K", id="beside", geometry=kata.At("M", "first"), delta=100))


def _xs(character: kata.Character, slot: str = "M") -> list[float]:
    return toy.xs(character[slot])


def _again(character: kata.Character, *, cached: bool = True) -> kata.Character:
    """The same character, evaluated anew."""
    store = character.store if cached else Store(character.store.arrays, character.store.kept)
    return kata.Character(character.library, character.recipe, store)


def _reopened(character: kata.Character, folder: Path, store: Path | None = None) -> kata.Character:
    kata.save(character, folder, cache="none", store=store)
    return kata.open(folder, character.library, store=store)


def test_a_given_value_is_recorded_by_its_content(tmp_path: Path) -> None:
    c = _waiting(tmp_path)
    one, same, two = c.freeze("made", ONE), c.freeze("made", toy.points(1, 2)), c.freeze("made", TWO)
    names = [made.recipe.to_json()["entries"][1]["freeze"] for made in (one, same, two)]
    assert names == [value.digests({"value": ONE})] * 2 + [value.digests({"value": TWO})]
    assert one.recipe == same.recipe
    assert same.receipt.recomputed == ()
    step = one.recipe.get("made")
    assert (step.algorithm, step.version) == ("agent/same", 1)  # type: ignore[union-attr]
    assert any("made: pending" in line for line in one.receipt.warnings_removed)


def test_two_values_for_one_step_stay_with_their_characters(tmp_path: Path) -> None:
    c = _waiting(tmp_path)
    one, two = c.freeze("made", ONE), c.freeze("made", TWO)
    later = one.freeze("made", TWO)
    assert later.receipt.recomputed == ()
    for cached in (True, False):
        assert [_xs(_again(made, cached=cached)) for made in (one, two, later)] == [[11, 12], [17, 18], [17, 18]]
        assert _again(c, cached=cached).pending == ["made"]

    made = {"none": c, "one": one, "two": two}
    for name, character in made.items():
        kata.save(character, tmp_path / name, store=tmp_path / "store")
    for name, character in made.items():
        opened = kata.open(tmp_path / name, c.library, store=tmp_path / "store")
        assert (_xs(opened), opened.pending) == (_xs(character), character.pending)


def test_a_character_keeps_its_value_when_the_store_is_used_and_cleared_by_others(tmp_path: Path) -> None:
    one = _waiting(tmp_path).freeze("made", ONE)
    two = one.freeze("made", TWO)
    two.store.cache.clear()
    later = two.apply(toy.shift, "K", id="other", geometry=kata.At("M", "part"), delta=0)
    assert later.receipt.changed == {}
    assert [_xs(_again(made)) for made in (later, one)] == [[17, 18], [11, 12]]


def test_values_can_be_given_in_any_order(tmp_path: Path) -> None:
    c = _two_waiting(tmp_path)
    assert c.pending == ["first", "second"]
    late = c.freeze("second", TWO)
    assert late.pending == ["first"]
    both = late.freeze("first", ONE)
    assert both.pending == []
    # `second` keeps what it was given; only the step that reads `first` itself follows it.
    assert both.receipt.recomputed == ("beside",)
    assert (_xs(both), _xs(both, "K")) == ([17, 18], [101, 102])
    assert c.freeze("first", ONE).freeze("second", TWO).recipe == both.recipe


def test_a_pending_step_behind_a_given_value_no_longer_counts(tmp_path: Path) -> None:
    c = _two_waiting(tmp_path).remove("beside").freeze("second", TWO)
    assert (c.pending, _xs(c)) == ([], [17, 18])
    assert c.at("first").pending == ["first"]
    # Asking about a step that no slot rests on does not change the answer.
    c.trace("M", [0])
    with pytest.raises(kata.Refused, match="'first' is pending"):
        c.report("first")
    assert c.pending == []


def test_a_change_before_the_step_leaves_the_value(tmp_path: Path) -> None:
    c = _waiting(tmp_path).freeze("made", TWO)
    moved = c.revise("part", value=c.library.add("part", toy.points(5, 6), kind="geometry", **toy.ABOUT))
    assert (_xs(moved), moved.pending) == ([17, 18], [])
    free = moved.unfreeze("made")
    assert (_xs(free), free.pending) == ([15, 16], ["made"])


def test_a_value_stays_when_the_code_turns_up_and_unfreezing_goes_by_the_code(tmp_path: Path) -> None:
    c = _waiting(tmp_path).freeze("made", TWO)
    (tmp_path / "with_code").mkdir()
    coded = kata.Library(c.library.roots[0], tmp_path / "with_code")
    _agent_same(kata.Library(tmp_path / "with_code"), tmp_path)
    c = kata.Character(coded, c.recipe, c.store)
    assert _xs(c) == [17, 18]
    free = c.unfreeze("made")
    assert (_xs(free), free.pending) == ([10, 11], [])


def test_going_back_is_going_on_from_the_earlier_character(tmp_path: Path) -> None:
    c = _waiting(tmp_path)
    given = c.freeze("made", TWO)
    for back in (c, given.changed(c.recipe), given.unfreeze("made")):
        assert back.recipe == c.recipe
        assert (_xs(back), back.pending) == ([10, 11], ["made"])


def test_a_value_outlasts_the_cache_and_the_step_does_not_run(tmp_path: Path) -> None:
    c = _part(tmp_path).apply(toy.shift, "M", id="made", delta=1).apply(toy.shift, "M", id="after", delta=10)
    for held, wanted in ((c.freeze("made"), [11, 12]), (c.freeze("made", TWO), [17, 18])):
        opened = _reopened(held, tmp_path / "saved")
        toy.CALLS.clear()
        assert (opened.recipe, _xs(opened)) == (held.recipe, wanted)
        assert toy.CALLS == ["shift"]
        assert _xs(opened.unfreeze("made")) == [11, 12]


@pytest.mark.parametrize("gone", ["agent", "extra"])
def test_a_cache_does_not_say_what_is_pending(tmp_path: Path, gone: str) -> None:
    c = _part(tmp_path)
    extra = c.library.add("extra", toy.points(3, 4), kind="geometry", **toy.ABOUT)
    c = c.apply(_agent_same(c.library, tmp_path), "N", id="made", geometry=kata.At("M", "part"))
    c = c.apply(load, "N", id="extra", value=extra).apply(toy.shift, "N", id="after", delta=10)
    c = c.apply(toy.shift, "K", id="beside", geometry=kata.At("N", "made"), delta=1)
    kata.save(c, tmp_path / "saved")
    shutil.rmtree(c.library.roots[0] / gone)
    lib = kata.Library(c.library.roots[0])
    warm = [kata.Character(lib, c.recipe, c.store), kata.open(tmp_path / "saved", lib)]
    told = {(tuple(seen.pending), seen.warnings, *(tuple(_xs(seen, slot)) for slot in seen.values)) for seen in warm}
    cold = kata.Character(lib, c.recipe)
    assert told == {(tuple(cold.pending), cold.warnings, *(tuple(_xs(cold, slot)) for slot in cold.values))}
    assert cold.pending == {"agent": ["made", "beside"], "extra": ["extra"]}[gone]


def test_the_cache_of_another_in_a_shared_folder_does_not_fill_a_pending_step(tmp_path: Path) -> None:
    c = _part(tmp_path)
    same = _agent_same(c.library, tmp_path)
    coded = c.apply(same, "M", id="first").apply(toy.shift, "M", id="after", delta=10)
    kata.save(coded, tmp_path / "coded", store=tmp_path / "store")
    kata.save(coded.freeze("first"), tmp_path / "frozen", store=tmp_path / "store")
    bare = _bare(coded)
    kata.save(bare, tmp_path / "bare", store=tmp_path / "store")
    assert kata.open(tmp_path / "bare", bare.library, store=tmp_path / "store").pending == ["first"]
    assert kata.open(tmp_path / "frozen", bare.library, store=tmp_path / "store").pending == []


def test_a_pending_step_has_no_value_to_keep_and_says_how_to_give_one(tmp_path: Path) -> None:
    c = _waiting(tmp_path)
    cached = c.freeze("made", TWO).unfreeze("made")
    for seen in (c, cached):
        with pytest.raises(
            kata.Refused, match=r"'made' is pending.*add a folder .* to the Library, or .* freeze\('made', value\)"
        ):
            seen.freeze("made")


def test_a_value_for_a_step_with_code_takes_its_place(tmp_path: Path) -> None:
    c = _part(tmp_path).apply(toy.split, {"low": "L", "high": "H"}, id="cut", geometry="M", gap=1)
    given: dict[str, value.Value] = {"low": ONE, "high": TWO}
    held = c.freeze("cut", given)
    given["low"] = TWO
    for seen in (held, _reopened(held, tmp_path / "saved")):
        assert (_xs(seen, "L"), _xs(seen, "H")) == ([1, 2], [7, 8])
    with pytest.raises(kata.Refused, match="freeze received"):
        c.freeze("cut", {"low": ONE})
    with pytest.raises(kata.Refused, match="takes a Geometry"):
        c.apply(toy.shift, "L", id="after", delta=1).freeze("cut", {"low": kata.Data(1), "high": TWO})


@pytest.mark.parametrize("plain", [{"a": float("nan")}, {1: 2, "b": 3}, {1: 2}])
def test_a_value_that_cannot_be_saved_names_its_step(tmp_path: Path, plain: dict[object, object]) -> None:
    with pytest.raises(kata.Refused, match=r"step 'made' cannot be saved.*finite numbers, and text for every key"):
        _waiting(tmp_path).freeze("made", kata.Data(plain))


def test_a_value_fills_a_step_an_earlier_pending_step_left_empty(tmp_path: Path) -> None:
    c = _part(tmp_path).apply(toy.shift, "M", id="after", delta=10)
    shutil.rmtree(c.library.roots[0] / "part")
    c = kata.Character(c.library, c.recipe)
    assert (c.pending, dict(c.values)) == (["part", "after"], {})
    given = c.freeze("after", TWO)
    assert (given.pending, _xs(given)) == ([], [7, 8])


def test_a_step_read_at_two_times_gives_its_kept_value_at_both(tmp_path: Path) -> None:
    c = _part(tmp_path).apply(load, "S", id="s", value=toy.library(tmp_path).get("part"))
    c = c.apply(_agent_same(c.library, tmp_path, "other: kata.Geometry"), "M", id="made", other=kata.Live("S"))
    c = c.apply(toy.shift, "K", id="copy", geometry=kata.At("M", "made"), delta=100)
    given = _bare(c.apply(toy.shift, "S", id="later", delta=1)).freeze("made", TWO)
    assert (given.pending, _xs(given), _xs(given, "K")) == ([], [7, 8], [107, 108])


def _nested(folder: Path) -> tuple[kata.Character, kata.Asset, kata.Asset]:
    """Two uses of a recipe that uses another one, whose `made` has no code; and that inner recipe with and without."""
    c = _part(folder)
    c = c.apply(_agent_same(c.library, folder), "M", id="made").apply(toy.shift, "M", id="after", delta=10)
    inner, without = c.share("inner", **toy.ABOUT), c.share("inner", c.recipe.remove("made"), **toy.ABOUT)
    nested = kata.Character(c.library).use(inner, id="in/n", prefix="n").share("outer", **toy.ABOUT)
    twice = kata.Character(c.library).use(nested, id="u", prefix="u").use(nested, id="v", prefix="v")
    return _bare(twice), inner, without


def test_a_step_inside_a_use_takes_a_value_in_that_use_alone(tmp_path: Path) -> None:
    c, *_ = _nested(tmp_path)
    assert c.pending == ["u/in/n/made", "v/in/n/made"]
    given = c.freeze("u/in/n/made", TWO)
    for seen in (given, _again(given, cached=False), _reopened(given, tmp_path / "saved")):
        assert seen.pending == ["v/in/n/made"]
        assert [_xs(seen, "u/n/M"), _xs(seen, "v/n/M")] == [[17, 18], [10, 11]]
        assert seen.unfreeze("u/in/n/made").recipe == c.recipe
        other = seen.freeze("u/in/n/made", ONE)
        assert [_xs(other, "u/n/M"), _xs(other, "v/n/M")] == [[11, 12], [10, 11]]
        assert other.recipe == c.freeze("u/in/n/made", ONE).recipe
    both = given.freeze("v/in/n/made", ONE).freeze("v/in/n/after")
    assert [_xs(both, "u/n/M"), _xs(both, "v/n/M")] == [[17, 18], [11, 12]]
    assert _xs(both.freeze("v/in/n/made", TWO), "v/n/M") == [11, 12]
    with pytest.raises(kata.Refused, match=r"'u/in' is a use; name a step inside it.*u/in/n/made"):
        c.freeze("u/in", ONE)
    with pytest.raises(kata.Refused, match="no step 'u/made'"):
        c.unfreeze("u/made")


def test_two_uses_whose_ids_start_alike_are_told_apart(tmp_path: Path) -> None:
    _, inner, _ = _nested(tmp_path)
    c = kata.Character(kata.Library(tmp_path / "library")).use(inner, id="u", prefix="a")
    c = c.use(inner, id="u/u", prefix="b").freeze("u/u/made", TWO)
    assert [_xs(c, "a/M"), _xs(c, "b/M")] == [[10, 11], [17, 18]]


def test_a_value_inside_a_use_goes_along_to_a_version_that_has_the_step(tmp_path: Path) -> None:
    c, inner, without = _nested(tmp_path)
    more = c.library.add("inner", {**inner.content, "outer": {"X": {}}}, kind="recipe", **toy.ABOUT)
    c = kata.Character(c.library).use(inner, id="u").freeze("u/made", TWO)
    newer = c.changed(c.recipe.revise("u", version=more.version, sha256=more.sha256))
    assert _xs(_reopened(newer, tmp_path / "saved")) == [17, 18]
    # Moving to one that lacks the step would lose the value, so it has to be let go first.
    gone = {"version": without.version, "sha256": without.sha256}
    with pytest.raises(kata.Refused, match=r"freezes step\(s\) \['made'\], which inner version .* unfreeze"):
        c.changed(c.recipe.revise("u", **gone))
    assert _xs(c.changed(c.unfreeze("u/made").recipe.revise("u", **gone))) == [10, 11]


def test_a_step_frozen_by_other_changes_of_a_use_can_be_unfrozen(tmp_path: Path) -> None:
    c = _part(tmp_path).apply(toy.shift, "M", id="made", delta=1)
    held = c.freeze("made", TWO)
    frozen = held.recipe.to_json()["entries"][1]
    used = kata.Character(c.library, store=held.store).use(c.share("s", **toy.ABOUT), id="u")
    used = used.changed(used.recipe.revise("u", changes=({"replace": "made", "step": frozen},)))
    assert _xs(used) == [7, 8]
    assert _xs(used.unfreeze("u/made")) == [1, 2]
    assert _xs(used.unfreeze("u/made").freeze("u/made", ONE).unfreeze("u/made")) == [1, 2]


@pytest.mark.parametrize("freeze", [lambda c, id: c.freeze(id, TWO), lambda c, id: c.freeze(id)])
def test_a_recipe_with_a_kept_value_is_not_shared(
    tmp_path: Path, freeze: Callable[[kata.Character, str], kata.Character]
) -> None:
    c = _part(tmp_path).apply(toy.shift, "M", id="made", delta=1)
    used = kata.Character(c.library).use(c.share("inner", **toy.ABOUT), id="u")
    for held, id in ((freeze(c, "made"), "made"), (freeze(used, "u/made"), "u/made")):
        with pytest.raises(kata.Refused, match=rf"frozen step\(s\) \['{id}'\]; unfreeze"):
            held.share("s", **toy.ABOUT)
        held.unfreeze(id).share(f"free/{len(id)}", **toy.ABOUT)


def test_gc_keeps_the_kept_values_of_its_roots_and_no_others(tmp_path: Path) -> None:
    c, *_ = _nested(tmp_path)
    one, two = c.freeze("u/in/n/made", ONE), c.freeze("u/in/n/made", TWO)
    # Something else stands in the slot, so no slot rests on the value until that is taken away again.
    covered = one.freeze("v/in/n/made", TWO).apply(load, "v/n/M", id="over", value=c.library.get("part"))
    for name, character in (("one", one), ("two", two), ("covered", covered)):
        kata.save(character, tmp_path / name, cache="none", store=tmp_path / "store")
    roots = [tmp_path / "one", tmp_path / "covered"]
    kata.gc(tmp_path / "store", roots=roots, include_kept=True, min_age_seconds=0, library=c.library)
    assert len(list((tmp_path / "store" / "kept").glob("*.ref"))) == 2
    kata.gc(tmp_path / "store", roots=roots[:1], include_kept=True, min_age_seconds=0, library=c.library)
    opened = kata.open(tmp_path / "one", c.library, store=tmp_path / "store")
    assert _xs(opened, "u/n/M") == [11, 12]
    with pytest.raises(kata.Refused, match="step 'u/in/n/made': the value it is frozen to"):
        kata.open(tmp_path / "two", c.library, store=tmp_path / "store")


def test_gc_keeps_a_value_given_behind_a_pending_step(tmp_path: Path) -> None:
    c = _part(tmp_path)
    same = _agent_same(c.library, tmp_path)
    c = c.apply(same, "M", id="first").apply(toy.shift, "M", id="between", delta=1).apply(same, "M", id="second")
    kata.save(_bare(c).freeze("second", TWO), tmp_path / "saved", cache="none")
    kata.gc(tmp_path / "saved", include_kept=True, min_age_seconds=0, library=c.library)
    assert _xs(kata.open(tmp_path / "saved", c.library)) == [7, 8]


def test_a_recipe_taken_without_its_kept_value_is_refused_at_once(tmp_path: Path) -> None:
    c = _part(tmp_path).apply(load, "N", id="twin", value=toy.library(tmp_path).get("part"))
    held = c.freeze("twin")
    for store in (held.store, Store()):
        store = Store(cache=store.cache)  # noqa: PLW2901
        with pytest.raises(kata.Refused, match="step 'twin': the value it is frozen to"):
            kata.Character(c.library, store=store).changed(held.recipe)
        with pytest.raises(kata.Refused, match="twin"):
            kata.save(kata.Character(c.library, held.recipe, store), tmp_path / "saved")


def test_a_recipe_taken_without_its_large_parameters_is_refused_at_once(tmp_path: Path) -> None:
    c = _part(tmp_path).apply(toy.shift, "M", id="made", delta=np.arange(2.0))
    with pytest.raises(kata.Refused, match="step 'made': its large parameter 'delta'"):
        _ = kata.Character(c.library, c.recipe, Store(cache=c.store.cache)).values


DRIFT = {"by": 1.0}


@kata.algorithm.register(id="toy.drift")
def drift(geometry: kata.Geometry) -> tuple[kata.Geometry, dict[str, Any]]:
    """A kernel that changes under it, which no fingerprint sees."""
    return toy.moved(geometry, geometry.point["position"] + [DRIFT["by"], 0, 0]), {"warnings": [f"by {DRIFT['by']}"]}


def test_two_values_under_one_fingerprint_are_kept_apart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = _part(tmp_path)
    held = []
    for by in (1.0, 5.0):
        monkeypatch.setitem(DRIFT, "by", by)
        made = c.apply(drift, "M", id="made").freeze("made").apply(toy.shift, "M", id="after", delta=10)
        c.store.cache.clear()
        held.append(made)
        assert made.recipe.get("made") == made.freeze("made").recipe.get("made")
    for name, character in zip("ab", held, strict=True):
        kata.save(character, tmp_path / name, store=tmp_path / "store")
    opened = [kata.open(tmp_path / name, c.library, store=tmp_path / "store") for name in "ab"]
    for seen in (held, [_again(made, cached=False) for made in held], [_again(made) for made in held], opened):
        assert [_xs(made) for made in seen] == [[11, 12], [15, 16]]
        assert [made.warnings for made in seen] == [("made: by 1.0",), ("made: by 5.0",)]


def test_an_asset_with_other_content_is_as_good_as_missing(tmp_path: Path) -> None:
    c = _part(tmp_path).apply(toy.shift, "M", id="after", delta=10)
    kata.save(c, tmp_path / "saved")
    other = kata.Library(tmp_path / "other")
    other.add("part", TWO, kind="geometry", **toy.ABOUT)
    both = kata.Library(tmp_path / "other", c.library.roots[0])
    for lib in (other, both):
        warm, cold = kata.open(tmp_path / "saved", lib), kata.Character(lib, c.recipe)
        assert warm.pending == cold.pending == ["part", "after"]
        assert warm.warnings == cold.warnings
        assert "holds other content as asset part version 1 than the recipe records" in warm.warnings[0]
        assert "freeze('part', value)" in warm.warnings[0]
        assert _xs(warm.freeze("part", ONE)) == _xs(cold.freeze("part", ONE)) == [11, 12]
    assert kata.open(tmp_path / "saved", c.library).pending == []


def test_code_with_other_content_is_as_good_as_missing(tmp_path: Path) -> None:
    c = _part(tmp_path)
    c = c.apply(_agent_same(c.library, tmp_path), "M", id="made").apply(toy.shift, "M", id="after", delta=10)
    for name, character in (("saved", c), ("frozen", c.freeze("made"))):
        kata.save(character, tmp_path / name)
    other = kata.Library(tmp_path / "other")
    other.add("part", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    _agent_same(other, tmp_path, "*, more: float = 100.0")
    for roots in ([tmp_path / "other"], [tmp_path / "other", *c.library.roots], [*c.library.roots, tmp_path / "other"]):
        lib = kata.Library(*roots)
        with pytest.warns(kata.StepWarning, match=r"other content here(?s:.*)freeze\('made', value\)"):
            opened = kata.open(tmp_path / "saved", lib)
        for seen in (opened, kata.Character(lib, c.recipe)):
            assert (seen.pending, _xs(seen)) == (["made"], [10, 11])
            assert "agent/same version 1 has other content here than the recipe records" in seen.warnings[0]
            assert _xs(seen.freeze("made", TWO)) == [17, 18]
        frozen = kata.open(tmp_path / "frozen", lib)
        assert (frozen.pending, _xs(frozen)) == ([], [10, 11])


def test_an_agent_goes_on_with_its_own_changed_code(tmp_path: Path) -> None:
    c = _part(tmp_path)
    first = _agent_same(c.library, tmp_path)
    c = c.apply(first, "M", id="made")
    second = _agent_same(c.library, tmp_path, "*, more: float = 100.0")
    assert (first.version, second.version) == (1, 2)
    moved = c.changed(c.recipe.revise("made", version=second.version, sha256=second.sha256))
    redone = c.remove("made").apply(second, "M", id="made")
    assert _again(c, cached=False).pending == moved.pending == redone.pending == []


@pytest.mark.parametrize("gone", ["arrays", "kept", "blobs"])
def test_opening_without_what_the_recipe_rests_on_is_refused_and_says_what(tmp_path: Path, gone: str) -> None:
    c = _part(tmp_path).apply(toy.shift, "M", id="big", delta=np.arange(2.0))
    c = c.apply(toy.shift, "M", id="held", delta=1).freeze("held")
    c = c.apply(load, "M", id="over", value=c.library.get("part"))
    kata.save(c, tmp_path / "saved")
    shutil.rmtree(tmp_path / "saved" / gone)
    lost = "'big': its large parameter 'delta'" if gone == "arrays" else "'held': the value it is frozen to"
    with pytest.raises(
        kata.Refused, match=rf"step {lost}, [0-9a-f]{{64}}\nOpen the character from the whole folder"
    ) as told:
        kata.open(tmp_path / "saved", c.library)
    assert "recipe.json is text and can be read as it is" in str(told.value)


def test_a_note_says_where_a_value_comes_from(tmp_path: Path) -> None:
    c, *_ = _nested(tmp_path)
    c = c.apply(toy.shift, "u/n/M", id="top", delta=1, note="by eye")
    given = c.freeze("u/in/n/made", TWO, note={"from": "a colleague"}).freeze("top", ONE, note="by hand")
    # Another value does not carry on where the one before it came from.
    assert next(step for step in given.freeze("u/in/n/made", ONE).steps if step.id == "u/in/n/made").note is None
    for seen in (given, _reopened(given, tmp_path / "saved")):
        notes = {step.id: step.note for step in seen.steps if step.note is not None}
        assert notes == {"u/in/n/made": {"from": "a colleague"}, "top": "by hand"}
        assert seen.unfreeze("u/in/n/made").recipe.entries[:2] == c.recipe.entries[:2]
        assert seen.freeze("u/in/n/made").recipe == seen.recipe
    assert c.freeze("top", ONE).steps[-1].note == "by eye"
    with pytest.raises(kata.Refused, match="note must be JSON"):
        c.freeze("top", ONE, note=float("nan"))


def test_opening_a_character_tells_what_is_pending(tmp_path: Path) -> None:
    c = _waiting(tmp_path)
    kata.save(c, tmp_path / "saved")
    with pytest.warns(kata.StepWarning, match=r"pending steps(?s:.*)made: pending.*freeze\('made', value\)") as told:
        kata.open(tmp_path / "saved", c.library)
    assert [item.filename for item in told] == [__file__]
    kata.save(c.freeze("made", TWO), tmp_path / "saved")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kata.open(tmp_path / "saved", c.library)


def test_what_a_pending_step_reads_can_be_read(tmp_path: Path) -> None:
    c = _part(tmp_path).apply(load, "S", id="s", value=toy.library(tmp_path).get("part"))
    c = c.apply(toy.shift, "M", id="before", delta=3)
    c = c.apply(_agent_same(c.library, tmp_path, "other: kata.Geometry"), "M", id="made", other=kata.Live("S"))
    c = _bare(c.apply(toy.shift, "M", id="after", delta=10).apply(toy.shift, "S", id="later", delta=1))
    assert (_xs(c.at("made")), _xs(c, "S")) == ([3, 4], [1, 2])
    assert "c.at(id)[slot]" in kata.spec("Character.freeze")["doc"]


@pytest.mark.parametrize("other", [False, True])
def test_opening_without_a_shared_recipe_says_how_to_supply_it(tmp_path: Path, *, other: bool) -> None:
    c = _part(tmp_path)
    used = kata.Character(c.library).use(c.share("body", **toy.ABOUT), id="u")
    kata.save(used, tmp_path / "saved")
    lib = kata.Library(tmp_path / "bare")
    if other:
        part = lib.add("mine", TWO, kind="geometry", **toy.ABOUT)
        kata.Character(lib).apply(load, "M", value=part).share("body", **toy.ABOUT)
    how = "use the folder the recipe was made with instead" if other else "add a folder that holds it to the Library"
    with pytest.raises(kata.Refused, match=rf"use 'u' needs a shared recipe.* asset body version 1.*{how}"):
        kata.open(tmp_path / "saved", lib)


def test_an_agent_finds_how_to_fill_a_pending_step() -> None:
    entry = kata.spec("Character.freeze")
    assert "value" in entry["signature"]
    assert "pending" in entry["summary"]
    for words in ("pending", "give a value"):
        found: list[dict[str, Any]] = kata.spec(search=words)["api"]
        assert "Character.freeze" in [item["name"] for item in found[:3]]
