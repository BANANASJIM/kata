"""Character branching, read-only time slices, and Graphviz DOT export."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import pytest

import kata
from kata.algorithms.source import load
from tests.core import toy

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any


def test_to_dot_empty_recipe(tmp_path: Path) -> None:
    empty = kata.Character(toy.library(tmp_path))
    dot = empty.to_dot()
    assert dot.startswith('digraph "recipe" {\n')
    assert "rankdir=LR;" in dot
    assert "->" not in dot
    assert dot.endswith("}\n")
    assert empty.to_dot(name='custom "graph"\\1').startswith('digraph "custom \\"graph\\"\\\\1" {\n')


def test_to_dot_typed_edges_previous_at_and_live(tmp_path: Path) -> None:
    character = toy.bone_and_muscle(tmp_path).apply(toy.scale, "B", id="longer", factor=2)
    pushed = character.apply(
        toy.residual,
        "M",
        id="push.M",
        delta=3,
        before=kata.At("M", "muscle"),
        now=kata.At("M", "longer"),
    )
    dot = pushed.to_dot()
    # previous edge: solid, labeled with slot
    assert '"follow" -> "thin" [label="M"];' in dot
    assert '"thin" -> "push.M" [label="M"];' in dot
    # live edge: bold and colored, labeled input (live)
    assert '"longer" -> "follow" [label="support (live)", style=bold,color="#1d4ed8"];' in dot
    # at edge: dashed, labeled input (at)
    assert '"muscle" -> "push.M" [label="before (at)", style=dashed];' in dot
    assert '"thin" -> "push.M" [label="now (at)", style=dashed];' in dot
    # node labels carry id, algorithm@version and writes
    assert '"longer" [label="longer\\ntoy.scale@1\\nB"];' in dot


def test_to_dot_use_expansion_prefixes(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    asset = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    inner = kata.Character(lib).apply(load, "S", id="src", value=asset).apply(toy.shift, "S", id="nudge", delta=0.5)
    shared = inner.share("sub", **toy.ABOUT)
    outer = kata.Character(lib).use(shared, id="u", prefix="p")
    dot = outer.to_dot()
    assert '"u/src" [label="u/src\\nload@1\\np/S"];' in dot
    assert '"u/nudge" [label="u/nudge\\ntoy.shift@1\\np/S"];' in dot
    assert '"u/src" -> "u/nudge" [label="p/S"];' in dot


def test_to_dot_freeze_and_pending_styling(tmp_path: Path) -> None:
    character = toy.bone_and_muscle(tmp_path)
    frozen = character.freeze("follow")
    frozen_dot = frozen.to_dot()
    assert "[frozen]" in frozen_dot
    assert '"follow" [label="follow\\ntoy.follow@1\\nM\\n[frozen]", style="filled,dashed"' in frozen_dot
    # Frozen steps cut incoming evaluation edges.
    assert '-> "follow"' not in frozen_dot

    character.library.add("muscle", toy.points(5, 15), kind="geometry", **toy.ABOUT)
    shutil.rmtree(character.library.roots[0] / "muscle" / "1")
    bare = kata.Character(character.library, character.recipe)
    pending_dot = bare.to_dot()
    pending_style = 'style="filled,dashed",fillcolor="#fee2e2",color="#b91c1c"'
    assert f'"muscle" [label="muscle\\nload@1\\nM\\n[pending]", {pending_style}];' in pending_dot
    assert f'"bind" [label="bind\\ntoy.bind@1\\nbind/c1\\n[pending]", {pending_style}];' in pending_dot
    assert f'"follow" [label="follow\\ntoy.follow@1\\nM\\n[pending]", {pending_style}];' in pending_dot


def test_to_dot_escapes_special_characters_and_is_read_only(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    asset = lib.add("item", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    step_a = 'a"b\\c'
    step_b = "d\ne"
    slot = 'slot"\\x'
    character = kata.Character(lib).apply(load, slot, id=step_a, value=asset).apply(toy.shift, slot, id=step_b, delta=1)
    # Build a fresh character with an empty store to verify to_dot does not execute steps.
    cold = kata.Character(lib, character.recipe)
    toy.CALLS.clear()
    dot = cold.to_dot(name='g"\\')
    assert toy.CALLS == []
    assert cold.store.cache == {}
    assert dot.startswith('digraph "g\\"\\\\" {\n')
    assert '"a\\"b\\\\c"' in dot
    assert '"d\\ne"' in dot
    assert '"slot\\"\\\\x"' in dot
    assert '"a\\"b\\\\c" -> "d\\ne" [label="slot\\"\\\\x"];' in dot


def test_recipe_truncate_keeps_entries_through_id_and_refuses_unknown(tmp_path: Path) -> None:
    character = toy.bone_and_muscle(tmp_path)
    original_ids = [item.id for item in character.recipe.entries]
    truncated = character.recipe.truncate("bind")
    assert [item.id for item in truncated.entries] == ["bone", "muscle", "bind"]
    assert [item.id for item in character.recipe.entries] == original_ids
    with pytest.raises(kata.Refused, match="no entry 'missing'"):
        character.recipe.truncate("missing")


def test_character_at_top_level_step_branches_without_stacking_later_steps(tmp_path: Path) -> None:
    character = toy.bone_and_muscle(tmp_path)
    assert toy.xs(character["M"]) == [0.8, 10.8]
    later = character.apply(toy.scale, "B", id="longer", factor=2)
    assert toy.xs(later["M"]) == [0.8, 20.8]

    toy.CALLS.clear()
    at_thin = later.at("thin")
    assert at_thin.upto is None
    assert [step.id for step in at_thin.steps] == ["bone", "muscle", "bind", "follow", "thin"]
    assert toy.xs(at_thin["M"]) == [0.8, 10.8]
    assert toy.CALLS == []

    branched = at_thin.apply(toy.shift, "M", id="alt", delta=5)
    assert [step.id for step in branched.steps] == ["bone", "muscle", "bind", "follow", "thin", "alt"]
    assert len(branched.steps) == 6
    assert "longer" not in [step.id for step in branched.steps]
    assert branched.receipt.recomputed == ("alt",)
    assert toy.CALLS == ["shift"]
    assert toy.xs(branched["M"]) == [5.8, 15.8]
    assert toy.xs(later["M"]) == [0.8, 20.8]
    assert later.steps[-1].id == "longer"


def test_character_at_chained_top_level_steps(tmp_path: Path) -> None:
    later = toy.bone_and_muscle(tmp_path).apply(toy.scale, "B", id="longer", factor=2)
    early = later.at("thin").at("muscle")
    assert early.upto is None
    assert [step.id for step in early.steps] == ["bone", "muscle"]
    assert toy.xs(early["M"]) == [1.0, 11.0]
    with pytest.raises(kata.Refused, match="no step 'thin'"):
        early.at("thin")


def test_save_and_open_after_at_persists_truncated_recipe(tmp_path: Path) -> None:
    later = toy.bone_and_muscle(tmp_path).apply(toy.scale, "B", id="longer", factor=2)
    saved = tmp_path / "branch"
    kata.save(later.at("thin"), saved)
    opened = kata.open(saved, later.library)
    assert opened.upto is None
    assert [item.id for item in opened.recipe.entries] == ["bone", "muscle", "bind", "follow", "thin"]
    assert [step.id for step in opened.steps] == ["bone", "muscle", "bind", "follow", "thin"]
    assert toy.xs(opened["M"]) == [0.8, 10.8]
    assert toy.xs(opened.apply(toy.shift, "M", id="after", delta=2)["M"]) == [2.8, 12.8]


def test_character_at_inside_use_is_read_only_and_refuses_edits_and_save(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    inner = kata.Character(lib).apply(load, "S", id="src", value=part).apply(toy.shift, "S", id="nudge", delta=0.5)
    shared = inner.share("sub", **toy.ABOUT)
    outer = kata.Character(lib).apply(load, "B", id="base", value=part).use(shared, id="u", prefix="p")

    u_slice = outer.at("u/src")
    assert u_slice.upto == "u/src"
    assert toy.xs(u_slice["p/S"]) == [1.0, 2.0]
    dot = u_slice.to_dot()
    assert '"u/src"' in dot
    assert '"u/nudge"' not in dot
    assert u_slice.trace("p/S", [0]) == ["u/src"]

    # Branching back to a top-level step from an inside-Use slice returns an editable branch.
    top_branch = u_slice.at("base")
    assert top_branch.upto is None
    assert [step.id for step in top_branch.steps] == ["base"]

    forbidden_dir = tmp_path / "forbidden_save"
    refused_calls: list[Callable[[], Any]] = [
        lambda: u_slice.changed(u_slice.recipe),
        lambda: u_slice.apply(toy.shift, "p/S", id="extra", delta=1),
        lambda: u_slice.use(shared, id="u2", prefix="q"),
        lambda: u_slice.revise("u", prefix="q"),
        lambda: u_slice.remove("u"),
        lambda: u_slice.move("u"),
        lambda: u_slice.freeze("u"),
        lambda: u_slice.unfreeze("u"),
        lambda: u_slice.submit("u/src", toy.points(1, 2)),
        lambda: u_slice.share("copy", **toy.ABOUT),
        lambda: kata.save(u_slice, forbidden_dir),
    ]
    for call in refused_calls:
        with pytest.raises(kata.Refused, match="read-only time slice"):
            call()
    assert not forbidden_dir.exists()
