"""Kata: a library an agent calls to build anime character models.

A character is a recipe: ordered steps, each a call of an algorithm that writes a slot. `Character(library)`
starts one, `apply` appends a step, and every change returns a new character with a receipt. `spec()` lists the
algorithms; each is also a plain function. The op API from before the new core is `kata.legacy`.
"""

from pathlib import Path
from typing import Any

from kata import algorithm, algorithms
from kata.algorithm import TABLE, Algorithm
from kata.asset import Asset, Library
from kata.character import At, Character, Live
from kata.error import Failed, Refused
from kata.io import native
from kata.receipt import Receipt
from kata.value import Data, Geometry, Image, Skeleton
from kata.view import Picture, render

__all__ = [
    "Algorithm",
    "Asset",
    "At",
    "Character",
    "Data",
    "Failed",
    "Geometry",
    "Image",
    "Library",
    "Live",
    "Picture",
    "Receipt",
    "Refused",
    "Skeleton",
    "algorithm",
    "algorithms",
    "open",
    "render",
    "save",
    "spec",
]


def spec(id: str | None = None, version: int | None = None) -> Any:
    """The spec of one registered algorithm (its latest version unless one is named), or the ids of all of them."""
    if id is None:
        return sorted({name for name, _ in TABLE})
    latest = max(number for name, number in TABLE if name == id)
    return TABLE[id, version or latest].spec


def save(character: Character, folder: str | Path) -> None:
    """Write a character in the native format: its recipe and its store."""
    native.write(Path(folder), character.recipe, character.store)


def open(folder: str | Path, library: Library) -> Character:
    """Read a character saved by `save`. Steps whose fingerprint the saved cache holds do not run again."""
    recipe, store = native.read(Path(folder))
    return Character(library, recipe, store)
