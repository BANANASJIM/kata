"""Read-only Graphviz DOT export for evaluated character recipes."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import kata
from kata.algorithms.source import load
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path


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
