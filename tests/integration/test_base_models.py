"""The models in `library/` open on their own."""

from pathlib import Path

import numpy as np
import pytest

import kata

LIBRARY = Path(__file__).parents[2] / "library"
CAGES = {"head": "start/cage", "hand": "start/cage", "foot": "foot/cage.L", "body": "body/cage", "hair": "hair/inner"}
RECIPES = kata.Library(LIBRARY).ids(form="recipe")


def positions(character: kata.Character, slot: str) -> np.ndarray:
    cage = character.values[slot]
    assert isinstance(cage, kata.Geometry)
    return np.asarray(cage.point["position"], float)


@pytest.mark.parametrize("name", [name for name in RECIPES if not name.startswith("rig.")])  # those go on a body
def test_a_base_model_is_rebuilt_from_this_library_alone(name: str) -> None:
    library = kata.Library(LIBRARY)
    character = kata.Character(library, cache=False).use(library.get(name), id="start")
    assert not character.pending
    kind = name.split(".", maxsplit=1)[0]
    places = positions(character, CAGES[kind])
    if kind in {"head", "body"}:
        left = np.sort(places[places[:, 0] > 1e-4], axis=0)
        right = np.sort(places[places[:, 0] < -1e-4] * [-1, 1, 1], axis=0)
        np.testing.assert_allclose(left, right, atol=1e-5)


def test_the_library_holds_what_its_recipes_need_once() -> None:
    library = kata.Library(LIBRARY)
    needed, todo = {"head.skin"}, list(RECIPES)
    while todo:
        name = todo.pop()
        needed.add(name)
        todo += [used for used, _ in library.get(name).uses]
    assert needed == set(library.ids())
    assert all(len(library.versions(name)) == 1 for name in needed)
