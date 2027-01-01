"""Shared recipes: a use expands into steps, with local slots prefixed and outer slots pointed outside."""

import shutil
from pathlib import Path

import numpy as np
import pytest

import kata
from kata.algorithms import shape
from kata.algorithms.source import load
from kata.core import value as core_value
from tests.core import toy

OUTER = {"host": {"doc": "the geometry the rider sits on"}}
PARAMETERS = {"lift": {"default": 0, "targets": [["lift", "delta"]], "doc": "how far the rider starts along X"}}


def _shared(lib: kata.Library) -> kata.Asset:
    """A pair: a base loaded into a local slot, a rider bound to and following an outer slot."""
    base = lib.add("base", toy.points(1, 11), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "host", id="host", value=toy_host(lib))
    c = c.apply(load, "rider", id="rider", value=base).apply(toy.shift, "rider", id="lift", delta=0)
    c = c.apply(toy.bind, "bind", id="bind", driven="rider", support="host")
    c = c.apply(toy.follow, "rider", id="follow", binding=kata.At("bind", "bind"), support="host")
    return c.share("pair", c.recipe.remove("host"), outer=OUTER, parameters=PARAMETERS, **toy.ABOUT)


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


def test_a_step_inside_a_use_is_revised_by_its_id(lib: kata.Library) -> None:
    c = kata.Character(lib).apply(load, "body", id="body", value=toy_host(lib))
    c = c.use(_shared(lib), id="left", outer={"host": "body"}).use(
        lib.get("pair"), id="right", prefix="R", outer={"host": "body"}
    )
    assert c.parameters("left/lift") == {"delta": 0}
    moved = c.revise("left/lift", delta=c.parameters("left/lift")["delta"] + 3)
    assert (toy.xs(moved["rider"]), toy.xs(moved["R/rider"])) == ([4, 14], [1, 11])
    assert moved.receipt.recomputed == ("left/lift", "left/bind", "left/follow")
    again = moved.revise({"left/lift": {"delta": 1}, "right/lift": {"delta": 2}})
    assert (toy.xs(again["rider"]), toy.xs(again["R/rider"])) == ([2, 12], [3, 13])
    assert len(again.recipe.get("left").changes) == 1  # type: ignore[union-attr]
    with pytest.raises(kata.Refused, match="has no step 'drop'; it has"):
        c.revise("left/drop", delta=1)
    with pytest.raises(kata.Refused, match="data input"):
        c.revise("left/follow", support="body")


def test_a_step_in_a_recipe_inside_a_recipe_is_revised_by_its_whole_id(lib: kata.Library, tmp_path: Path) -> None:
    c = kata.Character(lib).apply(load, "body", id="body", value=toy_host(lib))
    c = c.use(_shared(lib), id="pair", outer={"host": "body"})
    c = c.apply(toy.shift, "rider", id="more", delta=10)
    outer = c.share("nest", **toy.ABOUT)
    nested = kata.Character(lib).use(outer, id="n")
    moved = nested.revise("n/pair/lift", delta=3).revise("n/more", delta=20)
    assert toy.xs(moved["rider"]) == [24, 34]
    again = moved.revise("n/pair/lift", delta=5)
    assert toy.xs(again["rider"]) == [26, 36]
    assert again.parameters("n/pair/lift") == {"delta": 5}
    kata.save(again, tmp_path / "again")
    assert toy.xs(kata.open(tmp_path / "again", lib)["rider"]) == [26, 36]
    with pytest.raises(kata.Refused, match=r"pair, used as 'pair', has no step 'drop'; it has \['rider', 'lift'"):
        nested.revise("n/pair/drop", delta=1)


def test_a_step_of_the_character_may_have_the_id_of_a_use_in_front(lib: kata.Library) -> None:
    c = kata.Character(lib).apply(load, "body", id="body", value=toy_host(lib))
    c = c.use(_shared(lib), id="left", outer={"host": "body"}).apply(toy.shift, "rider", id="left/extra", delta=1)
    assert toy.xs(c.revise("left/extra", delta=4)["rider"]) == [5, 15]


@pytest.fixture
def used(lib: kata.Library) -> kata.Character:
    c = kata.Character(lib, cache=False).apply(load, "part", id="base", value=toy_host(lib))
    c = c.apply(toy.shift, "part", id="move", delta=1)
    shared = c.share("moving", parameters={"lift": {"default": 2, "targets": [["move", "delta"]]}}, **toy.ABOUT)
    return kata.Character(lib, cache=False).use(shared, id="u")


def test_step_revision_overrides_the_shared_default(used: kata.Character) -> None:
    edit = {"revise": "move", "parameters": {"delta": 4}}
    revised = used.recipe.revise("u", changes=(edit,))
    assert used.plan(revised) == ["u/move"]
    changed = used.changed(revised)
    assert toy.xs(used["part"]) == [2, 12]
    assert toy.xs(changed["part"]) == [4, 14]
    assert changed.warnings == ()


def test_removing_a_default_target_leaves_the_previous_value(used: kata.Character) -> None:
    changed = used.changed(used.recipe.revise("u", changes=({"remove": "move"},)))
    assert [step.id for step in changed.steps] == ["u/base"]
    assert toy.xs(changed["part"]) == [0, 10]
    assert changed.warnings == ()


@pytest.mark.parametrize("new_id", ["move", "other"])
def test_replacement_keeps_its_own_parameters(used: kata.Character, new_id: str) -> None:
    step = used.library.get("moving").content["entries"][1]
    edit = {"replace": "move", "step": {**step, "id": new_id, "parameters": {"delta": 6}}}
    changed = used.changed(used.recipe.revise("u", changes=(edit,)))
    assert changed.steps[-1].id == f"u/{new_id}"
    assert toy.xs(changed["part"]) == [6, 16]
    assert changed.warnings == ()


@pytest.mark.parametrize("action", ["remove", "replace"])
def test_change_cannot_discard_an_explicit_parameter_target(used: kata.Character, action: str) -> None:
    edit = {action: "move"}
    if action == "replace":
        edit["step"] = used.library.get("moving").content["entries"][1]
    revised = used.recipe.revise(
        "u", parameters={"lift": 2}, changes=({"revise": "move", "parameters": {"delta": 4}}, edit)
    )
    with pytest.raises(kata.Refused, match=rf"use 'u'.*parameter 'lift'.*{action}.*'move'"):
        used.changed(revised)


def test_revision_shadows_an_explicit_parameter_and_round_trips(used: kata.Character, tmp_path: Path) -> None:
    edit = {"revise": "move", "parameters": {"delta": 4}}
    revised = used.recipe.revise("u", parameters={"lift": 3}, changes=(edit,))
    with pytest.warns(kata.StepWarning, match="u: parameter 'lift'.*revis.*'delta'.*'u/move'"):
        changed = used.changed(revised)
    assert toy.xs(changed["part"]) == [4, 14]
    assert len(changed.warnings) == 1
    assert changed.plan(revised.revise("u", parameters={"lift": 9})) == []
    assert changed.plan(revised.revise("u", changes=())) == ["u/move"]
    restored = changed.changed(revised.revise("u", changes=()))
    assert toy.xs(restored["part"]) == [3, 13]
    assert restored.warnings == ()
    expected = changed._evaluation.fingerprint("u/move")  # noqa: SLF001
    for mode in ("reachable", "none"):
        folder = tmp_path / mode
        kata.save(changed, folder, cache=mode)
        reopened = kata.open(folder, toy.library(tmp_path), cache=False)
        assert reopened.recipe == changed.recipe
        assert reopened._evaluation.fingerprint("u/move") == expected  # noqa: SLF001
        assert reopened.plan(reopened.recipe) == ([] if mode == "reachable" else ["u/base", "u/move"])
        assert toy.xs(reopened["part"]) == [4, 14]
        assert reopened.warnings == changed.warnings


def test_revision_only_overrides_one_of_several_targets(used: kata.Character) -> None:
    pair = used.apply(toy.shift, "part", id="second", delta=0)
    shared = pair.share(
        "pair", parameters={"amount": {"default": 1, "targets": [["u", "lift"], ["second", "delta"]]}}, **toy.ABOUT
    )
    edit = {"revise": "u", "parameters": {"lift": 4}}
    with pytest.warns(kata.StepWarning, match="parameter 'amount'.*revising 'lift'.*'top/u'"):
        changed = kata.Character(used.library).use(shared, id="top").replace("top", shared, amount=3, changes=[edit])
    assert len(changed.warnings) == 1
    assert toy.xs(changed["part"]) == [7, 17]
    assert changed.plan(changed.recipe.revise("top", parameters={"amount": 5})) == ["top/second"]


def test_changes_cannot_repair_an_invalid_declaration(used: kata.Character) -> None:
    lib = used.library
    content = lib.get("moving").content
    parameters = {"lift": {"default": 2, "targets": [["missing", "delta"]]}}
    raw = lib.add("raw", {**content, "parameters": parameters}, kind="recipe", **toy.ABOUT)
    added = {**content["entries"][1], "id": "missing"}
    revised = used.recipe.revise("u", recipe=raw.id, sha256=raw.sha256, changes=({"add": added},))
    with pytest.raises(kata.Refused, match="parameter 'lift' sets 'delta' of step 'missing'"):
        used.changed(revised)
    with pytest.raises(kata.Refused, match="unknown parameter"):
        used.changed(revised.revise("u", parameters={"typo": 3}, changes=({"remove": "missing"},)))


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


def test_a_shared_recipe_tells_its_parameters_and_outer_slots(lib: kata.Library) -> None:
    told = kata.spec(_shared(lib))
    assert told["outer"] == OUTER
    assert told["parameters"]["lift"]["doc"] == "how far the rider starts along X"
    assert [step["id"] for step in told["steps"]] == ["rider", "lift", "bind", "follow"]
    assert told["steps"][1] == {"id": "lift", "does": "toy.shift", "parameters": {"delta": 0}}
    with pytest.raises(kata.Refused, match="not a recipe or algorithm asset"):
        kata.spec(lib.get("base"))


def test_sharing_a_recipe_that_reads_an_undeclared_outside_slot_is_refused_naming_every_read(
    lib: kata.Library,
) -> None:
    c = kata.Character(lib).apply(load, "host", id="host", value=toy_host(lib))
    c = c.apply(load, "rider", id="rider", value=lib.get("host"))
    c = c.apply(toy.bind, "bind", id="bind", driven="rider", support="host")
    c = c.apply(toy.follow, "rider", id="follow", binding="bind", support="host")
    with pytest.raises(kata.Refused) as refused:
        c.share("loose", c.recipe.remove("host"), **toy.ABOUT)
    assert "'bind' reads slot 'host' as 'support'" in str(refused.value)
    assert "'follow' reads slot 'host' as 'support'" in str(refused.value)
    with pytest.raises(kata.Refused, match="sets 'delta' of step 'gone'"):
        c.share("loose", parameters={"lift": {"default": 0, "targets": [["gone", "delta"]]}}, **toy.ABOUT)
    assert lib.versions("loose") == []


def test_a_shared_recipe_checks_nested_uses_and_honors_default_outer_paths(lib: kata.Library) -> None:
    inner = _shared(lib)
    host = lib.get("host")
    outer_char = kata.Character(lib).apply(load, "body", id="body", value=host)
    outer_char = outer_char.use(inner, id="inner", prefix="part", outer={"host": "body"})
    wrapped = outer_char.share(
        "wrapped",
        outer_char.recipe.remove("body"),
        outer={"body": {"default": "body", "doc": "default host slot"}},
        **toy.ABOUT,
    )
    used = kata.Character(lib).apply(load, "body", id="body", value=host).use(wrapped, id="top")
    assert toy.xs(used["part/rider"]) == [1, 11]

    whole = kata.Character(lib).apply(load, "only", id="only", value=host)
    assert whole.share("self-contained", **toy.ABOUT).version == 1


def test_a_shared_recipe_added_without_its_check_is_refused_when_used(lib: kata.Library) -> None:
    content = {**_shared(lib).content, "outer": {}}
    raw = lib.add("raw", content, kind="recipe", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "host", id="host", value=toy_host(lib))
    with pytest.raises(kata.Refused, match="shared recipe does not hold together"):
        c.use(raw, id="left")


def test_use_refuses_unknown_outer_unknown_parameter_non_recipe_and_sha_mismatch(lib: kata.Library) -> None:
    shared = _shared(lib)
    host = lib.get("host")
    c = kata.Character(lib).apply(load, "body", id="body", value=host)

    with pytest.raises(kata.Refused, match="unknown outer"):
        c.use(shared, id="bad_outer", outer={"host": "body", "typo": "body"})
    with pytest.raises(kata.Refused, match="unknown parameter"):
        c.use(shared, id="bad_param", outer={"host": "body"}, liftt=1)
    with pytest.raises(kata.Refused, match="not 'recipe'"):
        c.use(host, id="not_recipe")

    used = c.use(shared, id="ok", outer={"host": "body"})
    tampered = used.recipe.revise("ok", sha256="0" * 64)
    with pytest.raises(kata.Refused, match=r"use 'ok' needs a shared recipe .* holds other content as asset"):
        _ = kata.Character(lib, tampered).values


def test_use_supports_asset_parameters_recursively(lib: kata.Library) -> None:
    base = lib.add("base", toy.points(1, 11), kind="geometry", **toy.ABOUT)
    replacement = lib.add("alt", toy.points(4, 14), kind="geometry", **toy.ABOUT)
    inner = kata.Character(lib).apply(load, "part", id="load", value=base)
    shared = inner.share(
        "loader",
        parameters={"mesh": {"default": base.ref, "targets": [["load", "value"]], "doc": "mesh asset"}},
        **toy.ABOUT,
    )
    used = kata.Character(lib).use(shared, id="u", mesh=replacement)
    assert toy.xs(used["part"]) == [4, 14]
    revised = used.revise("u", mesh=base)
    assert toy.xs(revised["part"]) == [1, 11]


def test_shared_recipe_with_captured_offset_round_trips_and_reopens(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    base = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    plane = lib.add("plane", base, kind="geometry", **toy.ABOUT)
    trial, _ = shape.offset(base, ids=[1], delta=[0, 0, 0.001], frame="world")
    edit = shape.capture_offset(base, trial)

    c = kata.Character(lib).apply(load, "part", id="load", value=plane)
    c = c.apply(shape.offset, "part", id="refine", geometry="part", **edit)
    expected = c["part"]
    assert isinstance(expected, kata.Geometry)
    np.testing.assert_allclose(expected.point["position"], trial.point["position"], atol=1e-8)

    shared = c.share("surface-test", **toy.ABOUT)
    assert ("surface-test/arrays", 1) in shared.uses
    assert "arrays" in shared.content
    arrays_asset = lib.get("surface-test/arrays", 1)
    assert isinstance(arrays_asset.content, kata.Data)
    for sha, array in c.store.arrays.items():
        saved = arrays_asset.content.arrays[sha]
        assert saved.dtype == array.dtype
        assert saved.shape == array.shape
        np.testing.assert_array_equal(saved, array)

    independent = toy.library(tmp_path)
    fresh = kata.Character(independent).use(independent.get(shared.id, shared.version), id="u")
    rebuilt = fresh["part"]
    assert isinstance(rebuilt, kata.Geometry)
    assert rebuilt.point["position"].dtype == expected.point["position"].dtype
    assert rebuilt.point["position"].shape == expected.point["position"].shape
    np.testing.assert_array_equal(rebuilt.point["position"], expected.point["position"])

    native_dir = tmp_path / "native"
    kata.save(fresh, native_dir)
    shutil.rmtree(native_dir / "cache")
    reopened = kata.open(native_dir, toy.library(tmp_path))["part"]
    assert isinstance(reopened, kata.Geometry)
    np.testing.assert_array_equal(reopened.point["position"], expected.point["position"])


def test_nested_shared_recipes_both_carrying_arrays(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    base = lib.add("base", toy.points(1, 11), kind="geometry", **toy.ABOUT)
    inner_char = kata.Character(lib).apply(load, "part", id="load", value=base)
    inner_char = inner_char.apply(toy.shift, "part", id="step_in", delta=np.array([2.0, 3.0], dtype=np.float64))
    inner = inner_char.share("inner-arr", **toy.ABOUT)

    outer_char = kata.Character(lib).use(inner, id="in")
    outer_char = outer_char.apply(toy.shift, "part", id="step_out", delta=np.array([0.5, 1.5], dtype=np.float64))
    outer = outer_char.share("outer-arr", **toy.ABOUT)

    fresh_lib = toy.library(tmp_path)
    fresh = kata.Character(fresh_lib).use(fresh_lib.get(outer.id, outer.version), id="top")
    assert toy.xs(fresh["part"]) == [3.5, 15.5]


def test_shared_recipe_with_numpy_array_in_declared_parameter_default(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    base = lib.add("base", toy.points(1, 11), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "part", id="load", value=base).apply(toy.shift, "part", id="move", delta=0)
    default_delta = np.array([2.5, 4.5], dtype=np.float64)
    shared = c.share(
        "param-arr",
        parameters={"delta": {"default": default_delta, "targets": [["move", "delta"]], "doc": "per-point delta"}},
        **toy.ABOUT,
    )

    fresh_lib = toy.library(tmp_path)
    loaded = fresh_lib.get(shared.id, shared.version)
    used_default = kata.Character(fresh_lib).use(loaded, id="d")
    assert toy.xs(used_default["part"]) == [3.5, 15.5]

    override = np.array([10.0, 20.0], dtype=np.float64)
    used_override = kata.Character(fresh_lib).use(loaded, id="o", delta=override)
    assert toy.xs(used_override["part"]) == [11.0, 31.0]


def test_missing_or_tampered_shared_arrays_raise_refused(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    base = lib.add("base", toy.points(1, 11), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "part", id="load", value=base)
    c = c.apply(toy.shift, "part", id="move", delta=np.array([2.0, 4.0], dtype=np.float64))
    sha = next(iter(c.store.arrays))
    shared = c.share("with-arr", **toy.ABOUT)

    # Mismatched array content under a recorded digest key is refused.
    bad_data = kata.Data(None, {sha: np.array([9.0, 9.0], dtype=np.float64)})
    bad_arrays = lib.add("corrupt/arrays", bad_data, kind="data", **toy.ABOUT)
    corrupt = lib.add("corrupt", {**shared.content, "arrays": bad_arrays.ref}, kind="recipe", **toy.ABOUT)
    with pytest.raises(kata.Refused, match=f"corrupt/arrays.*{sha}"):
        kata.Character(toy.library(tmp_path)).use(toy.library(tmp_path).get(corrupt.id, corrupt.version), id="u")

    # Shared recipe referencing store arrays without an arrays bundle is refused.
    stripped_content = {key: val for key, val in shared.content.items() if key != "arrays"}
    stripped = lib.add("stripped", stripped_content, kind="recipe", **toy.ABOUT)
    with pytest.raises(kata.Refused, match=f"stripped.*{sha}"):
        kata.Character(toy.library(tmp_path)).use(toy.library(tmp_path).get(stripped.id, stripped.version), id="u")

    # Failed share validation leaves no orphan arrays asset in the Library.
    with pytest.raises(kata.Refused, match="does not hold together"):
        c.share("orphan-check", c.recipe.remove("load"), **toy.ABOUT)
    assert lib.versions("orphan-check") == []
    assert lib.versions("orphan-check/arrays") == []

    # Opening a native character without one of its store arrays raises Refused naming step, parameter, and digest.
    native_dir = tmp_path / "broken-native"
    kata.save(c, native_dir)
    shutil.rmtree(native_dir / "cache")
    (native_dir / "arrays" / f"{sha}.npy").unlink()
    with pytest.raises(kata.Refused, match=f"move.*delta.*{sha}"):
        kata.open(native_dir, lib)

    # Tampering with the arrays asset on disk is refused by sha256 check.
    arrays_file = tmp_path / "library" / "with-arr" / "arrays" / "1" / "content.npz"
    core_value.save(arrays_file, {"": kata.Data(None, {sha: np.array([99.0, 99.0], dtype=np.float64)})})
    with pytest.raises(kata.Refused, match=r"with-arr/arrays.*sha256"):
        kata.Character(toy.library(tmp_path)).use(toy.library(tmp_path).get(shared.id, shared.version), id="u")

    # Removing the arrays asset from the Library is refused naming the asset.
    shutil.rmtree(tmp_path / "library" / "with-arr" / "arrays")
    with pytest.raises(kata.Refused, match="with-arr/arrays"):
        kata.Character(toy.library(tmp_path)).use(toy.library(tmp_path).get(shared.id, shared.version), id="u")


def test_step_and_apply_refuse_non_algorithm(lib: kata.Library) -> None:
    c = kata.Character(lib)
    with pytest.raises(kata.Refused, match="expects an Algorithm"):
        c.step("load", "part")  # type: ignore[arg-type]
    with pytest.raises(kata.Refused, match="expects an Algorithm"):
        c.apply("load", "part")  # type: ignore[arg-type]


def test_duplicate_expanded_step_ids_across_use_boundaries_refused(lib: kata.Library) -> None:
    from kata.core import evaluate  # noqa: PLC0415

    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    leaf = kata.Character(lib).apply(load, "S", id="c", value=part).share("leaf", **toy.ABOUT)
    mid = kata.Character(lib).use(leaf, id="b").share("mid", **toy.ABOUT)

    # Top-level step "u/c" collides with Use "u" expanding inner step "c".
    top = kata.Character(lib).apply(load, "A", id="u/c", value=part)
    with pytest.raises(kata.Refused, match=r"duplicate expanded step id.*u/c"):
        top.use(leaf, id="u", prefix="p")

    # Nested Use "a" -> "b" -> "c" collides with sibling Use "a/b" -> "c".
    outer = kata.Character(lib).use(mid, id="a", prefix="p1")
    with pytest.raises(kata.Refused, match=r"duplicate expanded step id.*a/b/c"):
        outer.use(leaf, id="a/b", prefix="p2")

    # Direct Evaluation construction also refuses duplicate step IDs.
    step = top.steps[0]
    with pytest.raises(kata.Refused, match=r"duplicate expanded step id.*u/c"):
        evaluate.Evaluation((step, step), lib, top.store)
