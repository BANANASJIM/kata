"""Step warnings: always readable from the character, told once when a change brings them, never in the way."""

from __future__ import annotations

import shutil
import warnings
from typing import TYPE_CHECKING, Any

import pytest

import kata
from kata.algorithms.source import load
from kata.core import value
from kata.core.store import LruCache, Store
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path


@kata.algorithm.register(id="toy.doubtful")
def doubtful(geometry: kata.Geometry, *, doubts: list[str], bulk: int = 0) -> tuple[kata.Geometry, dict[str, Any]]:
    toy.CALLS.append("doubtful")
    return geometry, {"warnings": list(doubts), "rows": list(range(bulk))}


def _part(folder: Path) -> kata.Character:
    lib = toy.library(folder)
    part = lib.add("part", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    return kata.Character(lib).apply(load, "M", id="part", value=part)


def _quiet(character: kata.Character, *args: Any, **kwargs: Any) -> kata.Character:  # noqa: ANN401
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kata.StepWarning)
        return character.apply(*args, **kwargs)


def test_warnings_outlast_later_steps_cache_hits_and_reopening(tmp_path: Path) -> None:
    c = _quiet(_part(tmp_path), doubtful, "M", id="weld", doubts=["seam a", "seam b"])
    c = _quiet(c, doubtful, "M", id="fit", doubts=["stretch"])
    c = c.apply(toy.shift, "M", id="nudge", delta=1)
    seams = ("weld: seam a", "weld: seam b")
    wanted = {line: {"M": ["fit", "nudge"]} for line in seams} | {"fit: stretch": {"M": ["nudge"]}}
    for held in (c, kata.Character(c.library, c.recipe, c.store)):
        assert (held.warnings, held.earlier_warnings) == ((), wanted)

    for cache in ("reachable", "none"):
        kata.save(c, tmp_path / cache, cache=cache)
        opened = kata.open(tmp_path / cache, c.library)
        assert (opened.warnings, opened.earlier_warnings) == ((), wanted)
    assert (c.at("weld").warnings, c.at("weld").earlier_warnings) == (seams, {})


@kata.algorithm.register(id="toy.doubtful_pair")
def doubtful_pair(geometry: kata.Geometry) -> tuple[dict[str, kata.Geometry], dict[str, Any]]:
    return {"low": geometry, "high": geometry}, {"warnings": ["uneven"]}


def test_a_warning_is_about_an_earlier_result_once_all_its_slots_are_written_again(tmp_path: Path) -> None:
    c = _quiet(_part(tmp_path), doubtful_pair, {"low": "L", "high": "H"}, id="split", geometry="M")
    c = c.apply(toy.shift, "M", id="aside", delta=1).apply(toy.shift, "copy", id="copy", geometry="L", delta=1)
    assert (c.warnings, c.earlier_warnings) == (("split: uneven",), {})
    # Which of its results the step means is not known, so the warning stays while one of them does.
    c = c.apply(toy.shift, "L", id="low", delta=1)
    assert (c.warnings, c.earlier_warnings) == (("split: uneven",), {})
    c = c.apply(toy.shift, "H", id="high", delta=1).apply(toy.shift, "H", id="higher", delta=1)
    assert c.warnings == ()
    assert c.earlier_warnings == {"split: uneven": {"L": ["low"], "H": ["high", "higher"]}}


def test_a_pending_step_does_not_make_a_warning_an_earlier_one(tmp_path: Path) -> None:
    c = _quiet(_part(tmp_path), doubtful, "M", id="weld", doubts=["seam a"])
    other = c.library.add("other", toy.points(5, 6), kind="geometry", **toy.ABOUT)
    c = c.apply(load, "M", id="fresh", value=other)
    c = c.apply(doubtful, "K", id="look", geometry=kata.At("M", "weld"), doubts=[])
    assert (c.warnings, c.earlier_warnings) == ((), {"weld: seam a": {"M": ["fresh"]}})
    shutil.rmtree(c.library.roots[0] / "other")
    bare = kata.Character(c.library, c.recipe, c.store)
    assert bare.pending == ["fresh"]
    assert (bare.warnings[0], bare.earlier_warnings) == ("weld: seam a", {})
    assert bare.warnings[1].startswith("fresh: pending")


@kata.algorithm.register(id="toy.place")
def place(geometry: kata.Geometry) -> tuple[kata.Geometry, dict[str, Any]]:
    return geometry, {"warnings": [f"starts at {toy.xs(geometry)[0]:g}"]}


def test_a_step_that_ran_again_for_a_live_read_writes_over_its_own_earlier_result(tmp_path: Path) -> None:
    c = _quiet(_part(tmp_path), place, "N", id="watch", geometry=kata.Live("M"))
    c = c.apply(toy.shift, "K", id="copy", geometry=kata.At("N", "watch"), delta=1)
    c = _quiet(c, toy.shift, "M", id="later", delta=1)
    assert c.warnings == ("watch: starts at 1",)
    assert c.earlier_warnings == {"watch: starts at 0": {"N": ["watch"]}}


def test_warnings_leave_with_the_result_that_gave_them(tmp_path: Path) -> None:
    c = _quiet(_part(tmp_path), doubtful, "M", id="weld", doubts=["seam a"])
    assert c.revise("weld", doubts=[]).warnings == ()
    assert c.remove("weld").warnings == ()
    replaced = c.apply(toy.scale, "M", id="fresh", geometry=kata.At("M", "part"), factor=2)
    assert replaced.warnings == ()


def test_warnings_cover_a_result_read_as_of_an_earlier_step(tmp_path: Path) -> None:
    c = _quiet(_part(tmp_path), doubtful, "N", id="watch", geometry=kata.Live("M"), doubts=["seam a"])
    c = c.apply(toy.shift, "K", id="copy", geometry=kata.At("N", "watch"), delta=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = c.apply(toy.shift, "M", id="later", delta=1)
    c = c.apply(toy.shift, "N", id="over", geometry=kata.At("K", "copy"), delta=1)
    assert (c.warnings, c.earlier_warnings) == ((), {"watch: seam a": {"N": ["over"]}})
    assert c.reports["watch"]["warnings"] == ["seam a"]


def test_a_warning_outlasts_its_evicted_result_without_running_the_step_again(tmp_path: Path) -> None:
    c = _part(tmp_path)
    c = kata.Character(c.library, c.recipe, Store(cache=LruCache(max_entries=1)))
    c = _quiet(c, doubtful, "M", id="weld", doubts=["seam a"])
    c = c.apply(toy.shift, "M", id="nudge", delta=1)
    toy.CALLS.clear()
    assert c.earlier_warnings == {"weld: seam a": {"M": ["nudge"]}}
    assert toy.CALLS == []


def test_a_change_tells_its_new_warnings_once_and_points_at_the_caller(tmp_path: Path) -> None:
    c = _part(tmp_path)
    with pytest.warns(kata.StepWarning, match="weld: seam a") as told:
        c = c.apply(doubtful, "M", id="weld", doubts=["seam a"])
    assert [item.filename for item in told] == [__file__]
    assert "Character.warnings" in str(told[0].message)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moved = c.apply(toy.shift, "M", id="nudge", delta=1)
        # The step runs again on another input and says the same.
        rerun = moved.revise("part", value=c.library.add("part", toy.points(5, 6), kind="geometry", **toy.ABOUT))
        assert "weld" in rerun.receipt.recomputed
        rerun.revise("weld", doubts=[])

    # A result that comes from the cache is as new to the character as one that ran.
    bare = kata.Character(c.library, c.recipe.truncate("part"), c.store)
    with pytest.warns(kata.StepWarning, match="weld: seam a"):
        again = bare.changed(c.recipe)
    assert again.receipt.recomputed == ()
    assert again.receipt.warnings_added == ("weld: seam a",)


def test_every_change_tells_its_warnings_under_the_default_filters(tmp_path: Path) -> None:
    c = _part(tmp_path)
    with warnings.catch_warnings(record=True) as told:
        warnings.resetwarnings()
        warnings.simplefilter("default")
        for _ in range(3):
            c.apply(doubtful, "M", id="weld", doubts=["seam a"])
    assert [item.lineno for item in told] == [told[0].lineno] * 3
    assert {item.filename for item in told} == {__file__}
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", module=__name__.replace(".", r"\."))
        c.apply(doubtful, "M", id="weld", doubts=["seam a"])
    assert told == []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(kata.StepWarning):
            c.apply(doubtful, "M", id="weld", doubts=["seam a"])


def _reopened_without_the_old_result(folder: Path) -> kata.Character:
    c = _part(folder)
    c = kata.Character(c.library, c.recipe, Store(cache=LruCache(max_entries=1)))
    c = _quiet(c, doubtful, "M", id="weld", doubts=["seam a"])
    c = c.apply(toy.shift, "M", id="nudge", delta=1)
    kata.save(c, folder / "saved")
    return kata.open(folder / "saved", c.library)


def test_revision_reports_unknown_warnings_without_running_the_old_step(tmp_path: Path) -> None:
    c = _quiet(_part(tmp_path), doubtful, "M", id="check", doubts=["old"])
    old = kata.Character(c.library, c.recipe, cache=False)
    toy.CALLS.clear()
    with pytest.warns(kata.StepWarning, match="new or not: check: current"):
        new = old.revise("check", doubts=["current"])
    assert new.receipt.reports["check"]["warnings"] == ["current"]
    assert new.receipt.warnings_unknown == ("check",)
    assert new.receipt.warnings_unsure == new.warnings == ("check: current",)
    assert toy.CALLS == ["doubtful"]

    diff = kata.compare(old, new)
    assert diff.warnings_added == ("check: current",)
    assert diff.warnings_removed == ("check: old",)
    assert new.receipt.changed == {}
    assert toy.CALLS == ["doubtful", "doubtful"]


def test_a_warning_is_not_called_new_when_the_old_ones_are_not_known(tmp_path: Path) -> None:
    c = _reopened_without_the_old_result(tmp_path)
    with pytest.warns(kata.StepWarning, match="new or not: weld: seam a"):
        redone = c.revise("weld", bulk=1)
    assert redone.receipt.warnings == redone.receipt.warnings_unsure == ("weld: seam a",)
    assert redone.receipt.warnings_added == redone.receipt.warnings_removed == ()
    assert "new or not: weld: seam a" in repr(redone.receipt)


def test_a_receipt_does_not_call_unknown_earlier_warnings_none(tmp_path: Path) -> None:
    c = _reopened_without_the_old_result(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = c.revise("weld", doubts=[]).receipt
    assert quiet.warnings_removed == ()
    assert "weld" in quiet.warnings_unknown
    assert "0 new, at least 0 gone" in repr(quiet)
    assert any(line.startswith("  gone or not:") and "weld" in line for line in repr(quiet).splitlines())


def test_undoing_to_a_cached_result_runs_nothing(tmp_path: Path) -> None:
    c = _reopened_without_the_old_result(tmp_path)
    with pytest.warns(kata.StepWarning):
        redone = c.revise("weld", bulk=1)
    toy.CALLS.clear()
    with pytest.warns(kata.StepWarning, match="without their warnings"):
        undone = redone.changed(c.recipe)
    assert toy.CALLS == []
    assert undone.receipt.recomputed == ()
    assert undone.receipt.warnings_removed == ()
    assert undone.earlier_warnings == {"weld: seam a": {"M": ["nudge"]}}


def test_a_change_after_reopening_reads_only_the_results_it_touches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = _part(tmp_path)
    for step in range(5):
        c = c.apply(toy.shift, "M", id=f"nudge{step}", delta=1)
    kata.save(c, tmp_path / "saved", cache="reachable")
    opened = kata.open(tmp_path / "saved", c.library)
    read: set[Path] = set()
    load = value.load

    def seen(file: Path) -> tuple[dict[str, value.Value], object]:
        read.add(file)
        return load(file)

    monkeypatch.setattr(value, "load", seen)
    opened.apply(toy.shift, "M", id="last", delta=1)
    assert 0 < len(read) <= 2


def test_a_given_value_takes_the_warnings_of_the_one_it_replaces(tmp_path: Path) -> None:
    c = _quiet(_part(tmp_path), doubtful, "M", id="weld", doubts=["seam a"])
    given = c.freeze("weld", toy.points(3, 4))
    assert given.warnings == ()
    assert given.receipt.warnings_removed == ("weld: seam a",)
    assert c.warnings == ("weld: seam a",)
    kata.save(given, tmp_path / "saved")
    assert kata.open(tmp_path / "saved", c.library).warnings == ()


def test_a_step_frozen_to_the_value_it_has_keeps_its_warnings(tmp_path: Path) -> None:
    c = _quiet(_part(tmp_path), doubtful, "M", id="weld", doubts=["seam a"]).freeze("weld")
    c.store.warnings.clear()
    kata.save(c, tmp_path / "saved", cache="none")
    for held in (c, kata.open(tmp_path / "saved", c.library)):
        assert held.warnings == ("weld: seam a",)
        assert held.reports["weld"]["warnings"] == ["seam a"]


def test_the_notice_is_short_and_can_be_turned_off(tmp_path: Path) -> None:
    c = _part(tmp_path)
    many = [f"fold {i} " + "x" * 5000 for i in range(1000)]
    with pytest.warns(kata.StepWarning, match="new: weld: fold 0") as told:
        loud = c.apply(doubtful, "M", id="weld", doubts=many)
    assert len(told) == 1
    assert len(str(told[0].message)) < 3000
    assert "992 more" in str(told[0].message)
    assert len(loud.warnings) == 1000
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=kata.StepWarning)
        assert len(c.apply(doubtful, "M", id="weld", doubts=many).warnings) == 1000
    assert seen == []


def test_receipt_and_compare_tell_added_from_removed_warnings(tmp_path: Path) -> None:
    c = _part(tmp_path)
    before = _quiet(c, doubtful, "M", id="weld", doubts=["seam a", "seam b"])
    with pytest.warns(kata.StepWarning, match="seam c") as told:
        after = before.revise("weld", doubts=["seam b", "seam c"])
    assert "seam b" not in str(told[0].message)
    for seen in (after.receipt, kata.compare(before, after)):
        assert seen.warnings == ("weld: seam b", "weld: seam c")
        assert seen.warnings_added == ("weld: seam c",)
        assert seen.warnings_removed == ("weld: seam a",)
    assert kata.compare(after, before).warnings_added == ("weld: seam a",)
    unchanged = kata.compare(after, after)
    assert unchanged.warnings == unchanged.warnings_added == unchanged.warnings_removed == ()

    kata.save(after, tmp_path / "saved", cache="none")
    cold = kata.open(tmp_path / "saved", c.library)
    assert kata.compare(before, cold).warnings_added == ("weld: seam c",)


def test_printing_a_receipt_puts_warnings_first_and_stays_short(tmp_path: Path) -> None:
    c = _part(tmp_path)
    c = _quiet(c, doubtful, "M", id="weld", doubts=["seam a"])
    c = _quiet(c.remove("weld"), doubtful, "M", id="fit", doubts=[f"stretch {row}" for row in range(40)], bulk=100_000)
    for step in range(60):
        c = c.apply(toy.shift, f"copy/{step}", id=f"a_rather_long_step_name_{step}", geometry="M", delta=1)
    moved = c.revise("part", value=c.library.add("part", toy.points(5, 6), kind="geometry", **toy.ABOUT))
    text = repr(moved.receipt)
    assert text.splitlines()[0] == "Receipt: 40 warnings on the steps that changed, 0 new, 0 gone"
    assert "61 slots" in text
    assert len(text) < 4000
    assert len(moved.receipt.reports["fit"]["rows"]) == 100_000
    assert str(moved.receipt) == text

    swapped = _quiet(c.remove("fit"), doubtful, "M", id="weld", doubts=["seam a"])
    lines = repr(kata.compare(c, swapped)).splitlines()
    assert lines[1].startswith("  new: weld: seam a (tests/core/test_warnings.py:")
    assert lines[2].startswith("  gone: fit: stretch 0 (tests/core/test_warnings.py:")
    plain = c.remove("fit").remove("a_rather_long_step_name_0").receipt
    assert repr(plain).splitlines()[1:] == ["  removed: 1 slot: copy/0"]
    shifted = _part(tmp_path / "moved").apply(toy.shift, "M", id="nudge", delta=0.25)
    assert "  changed: 1 slot: M (point/position by up to 0.25)" in repr(shifted.receipt).splitlines()


@kata.algorithm.register(id="toy.conditional_warning")
def _conditional_warning(geometry: kata.Geometry, *, issue: str = "") -> tuple[kata.Geometry, dict[str, Any]]:
    return geometry, {"warnings": [issue]} if issue else {}


def test_empty_warnings_are_available_on_every_public_report(tmp_path: Path) -> None:
    c = _part(tmp_path).apply(_conditional_warning, "M", id="check")
    assert c.report("part") is None
    _, direct = _conditional_warning(c["M"])
    assert direct["warnings"] == []
    assert c.receipt.reports["check"]["warnings"] == []
    assert _conditional_warning(c["M"], issue="gap")[1]["warnings"] == ["gap"]
    for cache in ("reachable", "none"):
        kata.save(c, tmp_path / cache, cache=cache)
        opened = kata.open(tmp_path / cache, c.library)
        report = opened.report("check")
        assert report == {"warnings": []}
        report["warnings"].append("local")
        assert opened.reports["check"]["warnings"] == []
        assert opened.warnings == ()
