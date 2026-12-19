"""The native format: a folder holding the recipe as text and the store beside it."""

from __future__ import annotations

import json
from importlib import metadata
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import value
from kata.core.recipe import Recipe
from kata.core.store import Entry, Store

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

RECIPE = "recipe.json"
STAMP = "written-by"


def _write(folder: Path, entries: dict[str, Entry]) -> None:
    folder.mkdir(exist_ok=True)
    for fingerprint, entry in entries.items():
        file = folder / f"{fingerprint}.npz"
        if not file.exists():
            value.save(file, entry.outputs, entry.report)


def _read(folder: Path) -> dict[str, Entry]:
    return {file.stem: Entry(*value.load(file)) for file in folder.glob("*.npz")}


def write(folder: Path, recipe: Recipe, store: Store) -> None:
    """Save a character. The cache is written too, marked with the Kata version that made it."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RECIPE).write_text(json.dumps(recipe.to_json(), indent=1))
    (folder / "arrays").mkdir(exist_ok=True)
    for sha, array in store.arrays.items():
        np.save(folder / "arrays" / f"{sha}.npy", array)
    _write(folder / "kept", store.kept)
    _write(folder / "cache", store.cache)
    (folder / "cache" / STAMP).write_text(metadata.version("kata"))


def _load_array(file: Path) -> NDArray[Any]:
    array: NDArray[Any] = np.load(file, allow_pickle=False)
    if array.flags.writeable:
        array.flags.writeable = False
    return array


def read(folder: Path) -> tuple[Recipe, Store]:
    """Open a saved character. A cache written by another Kata version is left unread, so its steps run again."""
    recipe = Recipe.from_json(json.loads((folder / RECIPE).read_text()))
    arrays = {file.stem: _load_array(file) for file in (folder / "arrays").glob("*.npy")}
    stamp = folder / "cache" / STAMP
    current = stamp.exists() and stamp.read_text() == metadata.version("kata")
    return recipe, Store(arrays, _read(folder / "kept"), _read(folder / "cache") if current else {})
