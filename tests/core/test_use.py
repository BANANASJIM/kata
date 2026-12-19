"""Shared recipes: a use expands into steps, with local slots prefixed and outer slots pointed outside."""

from pathlib import Path

import pytest

import kata
from kata.algorithms.source import load
from tests.core import toy


def _shared(lib: kata.Library) -> kata.Asset:
    """A pair: a base loaded into a local slot, a rider bound to and following an outer slot."""
    base = lib.add("base", toy.points(1, 11), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "host", id="host", value=toy_host(lib))
    c = c.apply(load, "rider", id="rider", value=base).apply(toy.shift, "rider", id="lift", delta=0)
    c = c.apply(toy.bind, "bind", id="bind", driven="rider", support="host")
    c = c.apply(toy.follow, "rider", id="follow", binding=kata.At("bind", "bind"), support="host")
    entries = [entry for entry in c.recipe.to_json()["entries"] if entry["id"] != "host"]
    content = {
        "standard": c.recipe.standard,
        "entries": entries,
        "outer": {"host": {"doc": "the geometry the rider sits on"}},
        "parameters": {"lift": {"default": 0, "targets": [["lift", "delta"]]}},
    }
    return lib.add("pair", content, kind="recipe", **toy.ABOUT)


def toy_host(lib: kata.Library) -> kata.Asset:
    return lib.add("host", toy.points(0, 10), kind="geometry", **toy.ABOUT)


@pytest.fixture
def lib(tmp_path: Path) -> kata.Library:
    return toy.library(tmp_path)


def test_two_uses_of_one_recipe_keep_their_own_slots_and_share_an_outer_one(lib: kata.Library) -> None:
    shared = _shared(lib)
    c = kata.Character(lib).apply(load, "body", id="body", value=lib.get("host"))
    c = c.use(shared, id="left", prefix="L", outer={"host": "body"}).use(
        shared, id="right", prefix="R", outer={"host": "body"}, lift=2
    )
    assert [step.id for step in c.steps][1:5] == ["left/rider", "left/lift", "left/bind", "left/follow"]
    assert (toy.xs(c["L/rider"]), toy.xs(c["R/rider"])) == ([1, 11], [3, 13])

    longer = c.apply(toy.scale, "body", id="longer", factor=2)
    assert (toy.xs(longer["L/rider"]), toy.xs(longer["R/rider"])) == ([1, 21], [3, 23])
    assert longer.receipt.recomputed == ("longer", "left/follow", "right/follow")

    edited = longer.apply(toy.shift, "L/rider", id="edit", delta=0.5)
    assert toy.xs(edited["L/rider"]) == [1.5, 21.5]
    held = longer.apply(toy.shift, "L/rider", id="edit", delta=0.5, geometry=kata.At("L/rider", "left/follow"))
    assert toy.xs(held["L/rider"]) == [1.5, 11.5]


def test_revising_a_use_changes_its_parameters(lib: kata.Library) -> None:
    c = kata.Character(lib).apply(load, "body", id="body", value=toy_host(lib))
    c = c.use(_shared(lib), id="left", outer={"host": "body"})
    assert toy.xs(c.revise("left", lift=5)["rider"]) == [6, 16]


def test_an_outer_slot_left_unpointed_is_refused(lib: kata.Library) -> None:
    with pytest.raises(kata.Refused, match="outer slot 'host'"):
        kata.Character(lib).use(_shared(lib), id="left")


def test_a_change_to_a_step_the_shared_recipe_lacks_is_refused(lib: kata.Library) -> None:
    c = kata.Character(lib).apply(load, "body", id="body", value=toy_host(lib))
    used = c.use(_shared(lib), id="left", outer={"host": "body"})
    wider = lib.add("base", toy.points(2, 12), kind="geometry", **toy.ABOUT)
    changed = used.recipe.revise("left", changes=({"revise": "rider", "parameters": {"value": wider.ref}},))
    assert toy.xs(used.changed(changed)["rider"]) == [2, 12]
    with pytest.raises(kata.Refused, match="changes step 'gone'"):
        used.changed(used.recipe.revise("left", changes=({"remove": "gone"},)))
