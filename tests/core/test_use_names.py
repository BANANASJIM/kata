"""Shared recipes whose loaded values name materials and images: the names follow the slots of the use."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms.source import load
from kata.core import asset
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path

SKIN = {"open_pbr": {"base_color": {"image": "image/skin", "factor": [1.0, 0.5, 0.5]}}, "kata_toon": {"tags": ["skin"]}}


def _painted(*materials: str) -> kata.Geometry:
    return toy.points(0, 1).replace(whole={"materials": materials, "note": "material"})


def _kit(folder: Path, part: kata.Geometry | None = None) -> kata.Character:
    """A part that arrives with its material and its image, all three loaded."""
    lib = toy.library(folder)
    c = kata.Character(lib)
    for slot, kind, held in (
        ("part", "geometry", part or _painted("material/skin", "material/body", "")),
        ("material/skin", "data", kata.Data(SKIN)),
        ("image/skin", "image", kata.Image(np.zeros((2, 2, 3), np.uint8))),
    ):
        name = slot.replace("/", "_")
        c = c.apply(load, slot, id=name, value=lib.add(name, held, kind=kind, **toy.ABOUT))
    return c


def _used(shared: kata.Asset, lib: kata.Library, prefix: str, **more: Any) -> kata.Character:  # noqa: ANN401
    return kata.Character(lib).use(shared, id="kit", prefix=prefix, **more)


def _materials(c: kata.Character, slot: str) -> tuple[str, ...]:
    held = c[slot]
    assert isinstance(held, kata.Geometry)
    found: tuple[str, ...] = held.whole["materials"]
    return found


def _image(c: kata.Character, slot: str) -> str:
    held = c[slot]
    assert isinstance(held, kata.Data)
    found: str = held.value["open_pbr"]["base_color"]["image"]
    return found


def test_names_inside_loaded_values_follow_the_prefix(tmp_path: Path) -> None:
    kit = _kit(tmp_path)
    shared = kit.share("kit", **toy.ABOUT)
    c = _used(shared, kit.library, "left").use(shared, id="other", prefix="right")
    for side in ("left", "right"):
        # Nothing here writes `material/body`, so it is a slot of the character that uses the recipe.
        assert _materials(c, f"{side}/part") == (f"material/{side}/skin", "material/body", "")
        assert _image(c, f"material/{side}/skin") == f"image/{side}/skin"
    left, plain = c["left/part"], kit["part"]
    assert isinstance(left, kata.Geometry)
    assert isinstance(plain, kata.Geometry)
    assert left.whole["note"] == "material"
    assert toy.xs(left) == toy.xs(plain)

    nested = _used(c.share("pair", **toy.ABOUT), kit.library, "face")
    assert _materials(nested, "face/left/part")[0] == "material/face/left/skin"
    assert _image(nested, "material/face/right/skin") == "image/face/right/skin"

    for cache in ("reachable", "none"):
        kata.save(nested, tmp_path / cache, cache=cache)
        back = kata.open(tmp_path / cache, toy.library(tmp_path), cache=False)
        assert back.plan(back.recipe) == ([] if cache == "reachable" else [step.id for step in nested.steps])
        assert _materials(back, "face/left/part") == _materials(nested, "face/left/part")


def test_a_loaded_name_goes_where_the_use_puts_an_outer_slot(tmp_path: Path) -> None:
    kit = _kit(tmp_path)
    shared = kit.share(
        "kit", kit.recipe.remove("material_skin"), outer={"material/skin": {"default": "material/ours"}}, **toy.ABOUT
    )
    assert _materials(_used(shared, kit.library, "left"), "left/part")[0] == "material/ours"
    placed = _used(shared, kit.library, "", outer={"material/skin": "material/red"})
    assert _materials(placed, "part")[0] == "material/red"


def test_without_a_prefix_the_value_and_the_fingerprint_are_those_of_the_asset(tmp_path: Path) -> None:
    kit = _kit(tmp_path)
    shared = kit.share("kit", **toy.ABOUT)
    plain = _used(shared, kit.library, "")
    assert plain["part"] is kit["part"]
    named, bare = _kit(tmp_path / "named"), _kit(tmp_path / "bare", toy.points(0, 1))
    for c, slot, same in ((named, "part", False), (bare, "part", True)):
        there = _used(c.share("kit", **toy.ABOUT), c.library, "left")
        marks = (c._evaluation.fingerprint(slot), there._evaluation.fingerprint(f"kit/{slot}"))  # noqa: SLF001
        assert (marks[0] == marks[1]) is same
    # The steps of a use, taken as a recipe of their own, hold the names as well.
    left = _used(shared, kit.library, "left")
    alone = kata.Character(kit.library).changed(type(kit.recipe)(1, 1, left.steps))
    assert _materials(alone, "left/part")[0] == "material/left/skin"
    text = json.loads(json.dumps(alone.recipe.to_json()))
    assert _materials(kata.Character(kit.library, type(kit.recipe).from_json(text)), "left/part") == _materials(
        left, "left/part"
    )
    assert [ref[asset.MARK] for ref in left.parts["left/part"]] == ["part"]


@pytest.mark.parametrize("prefix", ["", "left"])
def test_names_inside_a_shared_kept_value_follow_the_prefix(tmp_path: Path, prefix: str) -> None:
    kit = _kit(tmp_path)
    lib = kit.library
    held = kit.freeze("part", _painted("material/skin"))
    shared = held.share("kit", include_frozen=True, **toy.ABOUT)
    slot, skin = (f"{prefix}/part", f"material/{prefix}/skin") if prefix else ("part", "material/skin")
    used = _used(shared, lib, prefix)
    assert _materials(used, slot) == (skin,)
    # Reading it changes neither what is kept nor what a later freeze keeps.
    again = used.freeze("kit/part")
    assert _materials(again, slot) == (skin,)
    kata.save(used, tmp_path / "saved", cache="none")
    assert _materials(kata.open(tmp_path / "saved", toy.library(tmp_path)), slot) == (skin,)
    assert _materials(used.unfreeze("kit/part"), slot) == (skin, "material/body", "")

    outer = again.share("outer", include_frozen=True, **toy.ABOUT)
    nested = kata.Character(lib).use(outer, id="top", prefix="top")
    assert _materials(nested, f"top/{slot}") == (skin.replace("material/", "material/top/"),)
    deeper = kata.Character(lib).use(used.share("deeper", include_frozen=True, **toy.ABOUT), id="top", prefix="top")
    assert _materials(deeper, f"top/{slot}") == (skin.replace("material/", "material/top/"),)


def test_a_value_given_by_freeze_names_the_slots_of_the_character_it_is_given_to(tmp_path: Path) -> None:
    kit = _kit(tmp_path)
    used = _used(kit.share("kit", **toy.ABOUT), kit.library, "left")
    given = used.freeze("kit/part", _painted("material/skin", "material/left/skin"))
    assert _materials(given, "left/part") == ("material/skin", "material/left/skin")


@pytest.mark.parametrize("before", ["", "left"])
def test_a_value_kept_in_a_use_follows_a_later_prefix(tmp_path: Path, before: str) -> None:
    kit = _kit(tmp_path)
    lib = kit.library
    used = _used(kit.share("kit", **toy.ABOUT), lib, before)
    mine = f"material/{before}/skin" if before else "material/skin"
    for frozen in (used.freeze("kit/part"), used.freeze("kit/part", _painted(mine, "material/body", ""))):
        assert frozen._evaluation.fingerprint("kit/part") == frozen._step("kit/part").freeze  # noqa: SLF001
        moved = frozen.changed(frozen.recipe.revise("kit", prefix="right"))
        assert _materials(moved, "right/part") == ("material/right/skin", "material/body", "")
        kata.save(moved, tmp_path / "saved", cache="none")
        assert (
            _materials(kata.open(tmp_path / "saved", toy.library(tmp_path)), "right/part")[0] == "material/right/skin"
        )
        # Frozen again under the new prefix, and shared on, it still knows which of its slots each name is.
        again = moved.freeze("kit/part")
        assert _materials(again.changed(again.recipe.revise("kit", prefix="")), "part")[0] == "material/skin"
        for held, name in ((moved, "moved"), (again, "again")):
            nested = kata.Character(lib).use(held.share(name, include_frozen=True, **toy.ABOUT), id="top", prefix="top")
            assert _materials(nested, "top/right/part") == ("material/top/right/skin", "material/body", "")
            assert _materials(nested.freeze("top/kit/part"), "top/right/part")[0] == "material/top/right/skin"
