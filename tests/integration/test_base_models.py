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


def test_head_static_clearance_is_invariant_to_translation_scale_and_point_ids(tmp_path: Path) -> None:
    library = kata.Library(LIBRARY)
    nelly = kata.Character(library).use(library.get("head.start_nelly"), id="start")
    sc_idx = next(i for i, st in enumerate(nelly.steps) if st.id.endswith("/static_clearance"))
    cage = nelly.at(nelly.steps[sc_idx - 1].id)["start/cage"]
    assert isinstance(cage, kata.Geometry)

    def run(geom: kata.Geometry, name: str) -> tuple[np.ndarray, dict[str, float]]:
        work = kata.Library(tmp_path / name, LIBRARY)
        asset = work.add("cage", geom, kind="geometry", source="test", author="test", license="MIT")
        ch = (
            kata.Character(work, cache=False)
            .apply(kata.algorithms.source.load, "cage", value=asset)
            .apply(work.get("head.static_clearance"), "cage")
        )
        out = ch["cage"]
        rep = ch.report("head.static_clearance")
        assert isinstance(out, kata.Geometry)
        assert rep is not None
        return np.asarray(out.point["position"], float), rep

    out_origin, rep_origin = run(cage, "origin")
    assert rep_origin["mouth_max_m"] > 0.005

    shift = np.array([0.5, 1.4, 0.05], dtype=np.float32)
    shifted = cage.replace(point={"position": cage.point["position"] + shift})
    out_shifted, rep_shifted = run(shifted, "shifted")
    np.testing.assert_allclose(out_shifted - shift, out_origin, atol=1e-5)
    assert rep_shifted["mouth_max_m"] == pytest.approx(rep_origin["mouth_max_m"], abs=1e-5)

    for factor in (0.5, 1.25):
        scaled = cage.replace(point={"position": cage.point["position"] * factor})
        out_scaled, rep_scaled = run(scaled, f"scaled_{factor}")
        np.testing.assert_allclose(out_scaled / factor, out_origin, atol=1e-5)
        assert rep_scaled["mouth_max_m"] == pytest.approx(rep_origin["mouth_max_m"] * factor, rel=1e-4)
        assert rep_scaled["ear_max_m"] == pytest.approx(rep_origin["ear_max_m"] * factor, rel=1e-4)

    renumbered = cage.replace(point={"id": cage.point["id"] + np.uint64(900_000)})
    out_renumbered, _ = run(renumbered, "renumbered")
    np.testing.assert_allclose(out_renumbered, out_origin, atol=1e-6)

    cube = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        [[0, 1, 2, 3]],
        sizes=4,
    )
    with pytest.raises(Exception, match=r"head\.static_clearance expects.*head\.start"):
        run(cube, "cube")
