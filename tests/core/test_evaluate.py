"""The one recompute rule: previous, at and live reads, fingerprints and the cache."""

import shutil
from pathlib import Path

import pytest

import kata
from kata.algorithms.source import load
from tests.core import toy

AGENT = '''
import numpy as np

from kata.value import Geometry


def trim(geometry: Geometry, other: Geometry, *, amount: float) -> Geometry:
    """Pull each point toward the other geometry's point of the same row."""
    position = geometry.point["position"]
    away = np.sign(position - other.point["position"])
    return geometry.replace(point={"position": position - amount * away})
'''


@pytest.fixture
def character(tmp_path: Path) -> kata.Character:
    return toy.bone_and_muscle(tmp_path)


def test_a_driven_part_follows_its_support_and_keeps_its_hand_edit(character: kata.Character) -> None:
    later = character.apply(toy.scale, "B", id="longer", factor=2)
    assert toy.xs(later["M"]) == [0.8, 20.8]
    assert later.receipt.recomputed == ("longer", "follow", "thin")
    assert later.receipt.changed.keys() == {"B", "M"}


def test_a_field_on_both_parts_moves_the_driven_one_once(character: kata.Character) -> None:
    pushed = character.apply(toy.shift, "B", id="push.B", delta=3).apply(
        toy.residual, "M", id="push.M", delta=3, before=kata.At("M", "thin"), now=kata.At("M", "push.B")
    )
    assert toy.xs(pushed["M"]) == [3.8, 13.8]
    assert toy.xs(pushed.apply(toy.shift, "B", delta=1)["M"]) == [4.8, 14.8]


def test_revising_a_step_runs_only_what_reads_it(character: kata.Character) -> None:
    later = character.apply(toy.scale, "B", id="longer", factor=2)
    revised = later.recipe.revise("thin", parameters={"delta": -0.3})
    assert later.plan(revised) == ["thin"]
    toy.CALLS.clear()
    assert later.changed(revised).receipt.recomputed == ("thin",)
    assert toy.CALLS == ["shift"]


def test_rebuilding_from_the_recipe_alone_gives_the_same_character(character: kata.Character) -> None:
    edited = character.apply(toy.scale, "B", id="longer", factor=2).revise("thin", delta=-0.3)
    rebuilt = kata.Character(edited.library, edited.recipe)
    assert toy.xs(rebuilt["M"]) == toy.xs(edited["M"]) == [0.7, 20.7]


def test_any_step_is_a_character_to_go_back_to(character: kata.Character) -> None:
    later = character.apply(toy.scale, "B", id="longer", factor=2)
    assert toy.xs(later.at("thin")["M"]) == [0.8, 10.8]
    assert toy.xs(later.at("muscle")["M"]) == [1, 11]
    assert toy.xs(character["M"]) == [0.8, 10.8]


def test_revising_before_a_bind_captures_again(character: kata.Character) -> None:
    moved = character.revise(
        "bone", value=character.library.add("bone", toy.points(5, 15), kind="geometry", **toy.ABOUT)
    )
    assert moved.receipt.recomputed == ("bone", "bind", "follow", "thin")
    assert toy.xs(moved["M"]) == [0.8, 10.8]


def test_a_fit_against_a_part_that_then_follows_the_fitted_one_is_no_cycle(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    skin = lib.add("skin", toy.points(2, 12), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "S", id="skin", value=skin).apply(load, "M", id="muscle", value=skin)
    c = c.apply(toy.shift, "M", id="fit", delta=-1)
    c = c.apply(toy.bind, "bind/s", id="bind", driven="S", support="M")
    c = c.apply(toy.follow, "S", id="cover", binding="bind/s", support="M")
    assert toy.xs(c.apply(toy.shift, "M", id="bulk", delta=0.5)["S"]) == [2.5, 12.5]


def test_two_parts_following_each_other_live_are_refused_with_the_steps_named(character: kata.Character) -> None:
    with pytest.raises(kata.Refused, match="back -> thin -> follow -> back"):
        character.apply(toy.follow, "B", id="back", binding="bind/c1", support="M")


def test_a_read_of_a_slot_nothing_writes_is_refused(character: kata.Character) -> None:
    with pytest.raises(kata.Refused, match="reads slot 'nowhere'"):
        character.apply(toy.bind, "bind/x", driven="M", support="nowhere")


def test_removing_a_step_others_read_by_id_is_refused_naming_every_reader(character: kata.Character) -> None:
    again = character.apply(toy.follow, "M", id="again", binding=kata.At("bind/c1", "bind"), support="B")
    with pytest.raises(kata.Refused) as refused:
        again.remove("bind")
    assert "'follow' reads 'bind/c1' at step 'bind'" in str(refused.value)
    assert "'again' reads 'bind/c1' at step 'bind'" in str(refused.value)
    assert toy.xs(character.remove("thin")["M"]) == [1, 11]


def test_a_read_at_a_later_step_is_refused_and_any_step_still_reads_as_a_whole_recipe(
    character: kata.Character,
) -> None:
    early = character.recipe.move("follow", before="bind")
    with pytest.raises(
        kata.Refused, match="'follow' reads 'bind/c1' at step 'bind', which is not in the recipe before"
    ):
        character.changed(early)
    assert [toy.xs(character.at(step)["M"]) for step in ("muscle", "bind", "follow")] == [[1, 11]] * 3


def test_a_value_of_the_wrong_kind_is_refused(character: kata.Character) -> None:
    with pytest.raises(kata.Refused, match="takes a Geometry as 'support' and was given a Data"):
        character.apply(toy.bind, "bind/x", driven="M", support="bind/c1")


def test_a_failing_algorithm_fails_the_change_and_names_the_step(character: kata.Character) -> None:
    with pytest.raises(kata.Failed, match="step 'bad'"):
        character.apply(toy.scale, "M", id="bad", factor="two")
    assert toy.xs(character["M"]) == [0.8, 10.8]


def test_one_step_writes_several_slots_from_one_run(character: kata.Character) -> None:
    toy.CALLS.clear()
    halves = character.apply(toy.split, {"low": "M/low", "high": "M/high"}, geometry="M", gap=1)
    assert toy.CALLS == ["split"]
    assert (toy.xs(halves["M/low"]), toy.xs(halves["M/high"])) == ([-0.2, 9.8], [1.8, 11.8])
    assert halves.receipt.created == ("M/high", "M/low")


def test_a_frozen_step_keeps_its_value_until_it_is_unfrozen(character: kata.Character) -> None:
    frozen = character.freeze("follow").apply(toy.scale, "B", id="longer", factor=2)
    assert toy.xs(frozen["M"]) == [0.8, 10.8]
    assert frozen.receipt.recomputed == ("longer",)
    assert toy.xs(frozen.unfreeze("follow")["M"]) == [0.8, 20.8]


def test_a_large_parameter_is_stored_beside_the_recipe(character: kata.Character) -> None:
    import numpy as np  # noqa: PLC0415

    pushed = character.apply(toy.shift, "M", id="push", delta=np.array([1.5, 2.5]))
    assert pushed.recipe.get("push").parameters["delta"].keys() == {"store"}
    assert toy.xs(pushed["M"]) == [2.3, 13.3]


def _with_agent_step(character: kata.Character, tmp_path: Path) -> tuple[kata.Character, kata.Algorithm]:
    import importlib.util  # noqa: PLC0415

    file = tmp_path / "trim.py"
    file.write_text(AGENT)
    spec = importlib.util.spec_from_file_location("trim", file)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trim = kata.algorithm.publish(character.library, module.trim, id="agent/trim", live=("other",), **toy.ABOUT)
    middle = character.recipe.append(character.step(trim, "M", id="trim", other="B", amount=0.1))
    return character.changed(middle.append(character.step(toy.scale, "B", id="longer", factor=2))), trim


def test_an_agent_algorithm_is_a_middle_step_like_any_other(character: kata.Character, tmp_path: Path) -> None:
    made, trim = _with_agent_step(character, tmp_path)
    assert toy.xs(made["M"]) == [0.7, 20.7]
    assert made.steps[5].live == {"other": "B"}
    assert kata.spec("agent/trim")["inputs"]["other"]["read"] == "live"
    assert made.revise("longer", factor=3).receipt.recomputed == ("longer", "follow", "thin", "trim")
    assert trim(toy.points(1, 11), toy.points(0, 10), amount=0.5).point["position"][0, 0] == 0.5


def test_a_step_whose_code_is_missing_uses_the_cache_or_is_pending(character: kata.Character, tmp_path: Path) -> None:
    made, _ = _with_agent_step(character, tmp_path)
    shutil.rmtree(made.library.roots[0] / "agent")
    del kata.algorithm.TABLE["agent/trim", 1]

    cached = kata.Character(made.library, made.recipe, made.store)
    assert toy.xs(cached["M"]) == [0.7, 20.7]
    assert cached.pending == []

    longer = cached.revise("longer", factor=3)
    assert longer.pending == ["trim"]
    assert toy.xs(longer["M"]) == [0.8, 30.8]
    assert any("trim: pending" in warning for warning in longer.receipt.warnings)

    after = longer.apply(toy.shift, "M", id="after", delta=1)
    assert toy.xs(after["M"]) == [1.8, 31.8]

    back = after.submit("trim", toy.points(0.7, 30.7))
    assert back.pending == []
    assert toy.xs(back["M"]) == [1.7, 31.7]
    assert back.receipt.recomputed == ("after",)


def test_a_missing_asset_uses_the_store_or_passes_its_step_over(character: kata.Character) -> None:
    character.library.add("muscle", toy.points(5, 15), kind="geometry", **toy.ABOUT)
    shutil.rmtree(character.library.roots[0] / "muscle" / "1")

    cached = kata.Character(character.library, character.recipe, character.store)
    assert toy.xs(cached["M"]) == [0.8, 10.8]
    assert cached.pending == []

    bare = kata.Character(character.library).changed(character.recipe)
    assert bare.pending == ["muscle", "bind", "follow", "thin"]
    assert "M" not in bare.values
    assert any("muscle: pending" in w and "asset muscle version 1" in w for w in bare.receipt.warnings)
    assert any("bind: pending" in w and "left empty" in w for w in bare.receipt.warnings)


def test_trace_lists_only_the_steps_that_changed_the_named_points(character: kata.Character, tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415

    later = character.apply(toy.scale, "B", id="longer", factor=2)
    later = later.apply(toy.shift, "M", id="tip", delta=np.array([0.0, 0.5]))
    later = later.apply(toy.shift, "M", id="noop", delta=0.0)
    assert later.trace("M", [0]) == ["muscle", "thin"]
    assert later.trace("M", [1]) == ["muscle", "follow", "thin", "tip"]
    assert later.trace("M", [0, 1]) == ["muscle", "follow", "thin", "tip"]
    assert later.trace("M", []) == []
    assert later.at("thin").trace("M", [1]) == ["muscle", "thin"]

    made, _ = _with_agent_step(character, tmp_path)
    shutil.rmtree(made.library.roots[0] / "agent")
    del kata.algorithm.TABLE["agent/trim", 1]
    skipped = kata.Character(made.library, made.recipe, made.store).revise("longer", factor=3)
    assert skipped.pending == ["trim"]
    assert "trim" not in skipped.trace("M", [0, 1])

    with pytest.raises(kata.Refused, match="holds Data, not a Geometry"):
        later.trace("bind/c1", [0])
    with pytest.raises(kata.Refused, match="holds nothing, not a Geometry"):
        later.trace("missing", [0])
