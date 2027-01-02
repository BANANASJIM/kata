"""Character branching, read-only time slices, and Graphviz DOT export."""

from __future__ import annotations

import shutil
import typing
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import surface
from kata.algorithms.source import load
from kata.core import algorithm
from kata.core.asset import Library
from kata.core.character import At, Character, Live
from kata.core.error import Refused
from kata.core.value import Data, Geometry, Image, Skeleton, Value
from tests.core import toy
from tests.core.collect_values import collect_values

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

type _AliasMaybeGeo = Geometry | None
type _AliasGeoOrData = Geometry | Data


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
    # node labels carry id, algorithm@version, writes, and source line
    assert '"longer" [label="longer\\ntoy.scale@1\\nB\\ntests/core/test_character.py:' in dot


def test_to_dot_use_expansion_prefixes(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    asset = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    inner = kata.Character(lib).apply(load, "S", id="src", value=asset).apply(toy.shift, "S", id="nudge", delta=0.5)
    shared = inner.share("sub", **toy.ABOUT)
    outer = kata.Character(lib).use(shared, id="u", prefix="p")
    dot = outer.to_dot()
    assert '"u/src" [label="u/src\\nload@1\\np/S\\ntests/core/test_character.py:' in dot
    assert '"u/nudge" [label="u/nudge\\ntoy.shift@1\\np/S\\ntests/core/test_character.py:' in dot
    assert '"u/src" -> "u/nudge" [label="p/S"];' in dot


def test_to_dot_freeze_and_pending_styling(tmp_path: Path) -> None:
    character = toy.bone_and_muscle(tmp_path)
    frozen = character.freeze("follow")
    frozen_dot = frozen.to_dot()
    assert "[frozen]" in frozen_dot
    assert '"follow" [label="follow\\ntoy.follow@1\\nM\\ntests/core/toy.py:' in frozen_dot
    assert '\\n[frozen]", style="filled,dashed"' in frozen_dot
    # Frozen steps cut incoming evaluation edges.
    assert '-> "follow"' not in frozen_dot

    character.library.add("muscle", toy.points(5, 15), kind="geometry", **toy.ABOUT)
    shutil.rmtree(character.library.roots[0] / "muscle" / "1")
    bare = kata.Character(character.library, character.recipe)
    pending_dot = bare.to_dot()
    pending_style = 'style="filled,dashed",fillcolor="#fee2e2",color="#b91c1c"'
    assert '"muscle" [label="muscle\\nload@1\\nM\\ntests/core/toy.py:' in pending_dot
    assert f'\\n[pending]", {pending_style}];' in pending_dot
    assert '"bind" [label="bind\\ntoy.bind@1\\nbind/c1\\ntests/core/toy.py:' in pending_dot
    assert '"follow" [label="follow\\ntoy.follow@1\\nM\\ntests/core/toy.py:' in pending_dot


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

    # A step inside a use is read by its full ID, and a short one is answered with that, however many there are.
    long = outer.apply_steps([(toy.shift, "p/S", {"id": f"nudge{k}", "delta": 1}) for k in range(9)])
    with pytest.raises(kata.Refused, match=r"of the 11 steps before it that write 'p/S', .*: \['u/nudge'\]"):
        long.apply(toy.shift, "p/S", id="late", geometry=kata.At("p/S", "nudge"), delta=1)
    with pytest.raises(kata.Refused, match=r"most like it: \['nudge8', 'nudge\d', 'nudge\d'\]"):
        long.apply(toy.shift, "p/S", id="late", geometry=kata.At("p/S", "nudge88"), delta=1)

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
        lambda: u_slice.freeze("u/src", toy.points(1, 2)),
        lambda: u_slice.share("copy", **toy.ABOUT),
        lambda: kata.save(u_slice, forbidden_dir),
    ]
    for call in refused_calls:
        with pytest.raises(kata.Refused, match="read-only time slice"):
            call()
    assert not forbidden_dir.exists()


def test_algorithm_caches_signature_and_type_hints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect  # noqa: PLC0415

    from kata.core.algorithm import Algorithm  # noqa: PLC0415

    sig_calls = 0
    hint_calls = 0
    real_signature = inspect.signature
    real_hints = typing.get_type_hints

    def counting_sig(obj: Callable[..., object], **kwargs: object) -> inspect.Signature:
        nonlocal sig_calls
        if obj is toy.shift.function:
            sig_calls += 1
        return real_signature(obj, **kwargs)  # type: ignore[arg-type]

    def counting_hints(obj: Callable[..., object], **kwargs: object) -> dict[str, object]:
        nonlocal hint_calls
        if obj is toy.shift.function:
            hint_calls += 1
        return real_hints(obj, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(inspect, "signature", counting_sig)
    monkeypatch.setattr(typing, "get_type_hints", counting_hints)

    alg = Algorithm("toy.shift.cached", 1, toy.shift.function, toy.shift.sha256)
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "M", id="load", value=part)
    for idx in range(5):
        _ = alg.signature
        _ = alg.inputs
        _ = alg.takes("geometry")
        _ = alg.allows_none("geometry")
        _ = alg.spec
        c.step(alg, "M", id=f"s{idx}", delta=idx)
    assert sig_calls == 1
    assert hint_calls == 2  # with and without the ranges


def test_apply_steps_takes_shared_recipes_beside_steps(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    base = lib.add("base", toy.points(1, 11), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply_steps([(load, slot, {"id": slot, "value": base}) for slot in ("M", "N")])
    push = c.apply(toy.shift, "M", id="push", delta=1).recipe
    push = replace(push, entries=push.entries[-1:])
    shared = c.share("push", push, outer={"M": {}}, **toy.ABOUT)
    one_by_one = c.use(shared, id="a", outer={"M": "M"}).use(shared, id="b", outer={"M": "N"})
    together = c.apply_steps([(shared, {"id": "a", "outer": {"M": "M"}}), (shared, {"id": "b", "outer": {"M": "N"}})])
    assert together.recipe == one_by_one.recipe
    after = c.apply_steps([(shared, {"id": "a", "outer": {"M": "M"}}), (toy.scale, "M", {"factor": 2.0})])
    moved, doubled = one_by_one["M"], after["M"]
    assert isinstance(moved, Geometry)
    assert isinstance(doubled, Geometry)
    np.testing.assert_array_equal(doubled.point["position"], moved.point["position"] * 2)


def test_recipe_extend_and_character_apply_steps(tmp_path: Path) -> None:
    from kata.core import events  # noqa: PLC0415

    lib = toy.library(tmp_path)
    base = lib.add("base", toy.points(1, 11), kind="geometry", **toy.ABOUT)

    # Recipe.extend appends in order, returns self on empty, and rejects duplicate ids.
    c0 = kata.Character(lib).apply(load, "M", id="load", value=base)
    s1 = c0.step(toy.shift, "M", id="a", delta=1)
    s2 = c0.step(toy.shift, "M", id="b", delta=2)
    assert c0.recipe.extend([]) is c0.recipe
    extended = c0.recipe.extend([s1, s2])
    assert [entry.id for entry in extended.entries] == ["load", "a", "b"]
    with pytest.raises(kata.Refused, match="already has an entry 'load'"):
        c0.recipe.extend([c0.recipe.entries[0]])
    with pytest.raises(kata.Refused, match="already has an entry 'a'"):
        c0.recipe.extend([s1, s1])

    # Character.apply_steps tracks in-flight written slots and step IDs in a single commit.
    seen_events: list[str] = []
    unsubscribe = events.subscribe(lambda kind, _payload: seen_events.append(kind))
    try:
        batched = kata.Character(lib).apply_steps(
            [
                (load, "M", {"id": "load", "value": base}),
                (toy.shift, "M", {"delta": 1.0}),
                (toy.shift, "M", {"delta": 2.0}),
                (toy.scale, "M", {"id": "double", "factor": 2.0}),
            ]
        )
    finally:
        unsubscribe()

    assert [step.id for step in batched.steps] == ["load", "toy.shift", "toy.shift.2", "double"]
    assert batched.steps[1].previous == {"geometry": "M"}
    assert batched.steps[2].previous == {"geometry": "M"}
    assert batched.steps[3].previous == {"geometry": "M"}
    assert toy.xs(batched["M"]) == [8.0, 28.0]
    assert batched.receipt.recomputed == ("load", "toy.shift", "toy.shift.2", "double")
    assert seen_events == ["change.started", "values.computed", "change.ended"]

    # Batched upstream edits trigger a downstream live follower only once.
    bm = toy.bone_and_muscle(tmp_path)
    toy.CALLS.clear()
    pushed = bm.apply_steps(
        [
            bm.step(toy.shift, "B", id="b1", delta=1.0),
            (toy.shift, "B", {"id": "b2", "delta": 2.0}),
            (toy.shift, "B", {"id": "b3", "delta": 3.0}),
        ]
    )
    assert toy.CALLS.count("follow") == 1
    assert toy.xs(pushed["B"]) == [6.0, 16.0]
    assert toy.xs(pushed["M"]) == [6.8, 16.8]

    # Validation rejects malformed specs and read-only time slices without mutating the character.
    with pytest.raises(kata.Refused, match="apply_steps expects"):
        c0.apply_steps(["bad"])  # type: ignore[list-item]
    with pytest.raises(kata.Refused, match="must be a mapping"):
        c0.apply_steps([(toy.shift, "M", ["not-a-mapping"])])  # type: ignore[list-item]
    with pytest.raises(kata.Refused, match="step id must be a str"):
        c0.apply_steps([(toy.shift, "M", {"id": 123, "delta": 1})])

    shared = c0.share("s", **toy.ABOUT)
    used = kata.Character(lib).use(shared, id="u", prefix="p")
    with pytest.raises(kata.Refused, match="read-only time slice"):
        used.at("u/load").apply_steps([(toy.shift, "p/M", {"delta": 1})])


def test_freezing_values_found_and_given_preserves_character_immutability_and_receipts(tmp_path: Path) -> None:
    import importlib.util  # noqa: PLC0415

    # Freeze does not mutate the original Character's store.kept.
    base = toy.bone_and_muscle(tmp_path)
    assert base.store.kept == {}
    frozen = base.freeze("follow")
    assert base.store.kept == {}
    assert len(frozen.store.kept) == 1
    assert base.store is not frozen.store

    # A value given to a cold pending Character keeps the original pending and computes an accurate receipt.
    file = tmp_path / "trim_imm.py"
    file.write_text(
        "from kata.core.value import Geometry\n"
        "def trim(geometry: Geometry, *, amount: float) -> Geometry:\n"
        "    return geometry.replace(point={'position': geometry.point['position'] - [amount, 0, 0]})\n"
    )
    spec = importlib.util.spec_from_file_location("trim_imm", file)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trim = kata.algorithm.publish(base.library, module.trim, id="agent/trim_imm", **toy.ABOUT)

    with_trim = base.apply(trim, "M", id="trim", amount=0.2).apply(toy.shift, "M", id="after", delta=1.0)
    shutil.rmtree(base.library.roots[0] / "agent")
    cold_pending = kata.Character(base.library, with_trim.recipe)

    given = cold_pending.freeze("trim", toy.points(0.6, 10.6))
    assert cold_pending.store.kept == {}
    assert cold_pending.pending == ["trim"]
    assert toy.xs(cold_pending["M"]) == [1.8, 11.8]
    assert given.pending == []
    assert toy.xs(given["M"]) == [1.6, 11.6]
    assert "M" in given.receipt.changed
    assert "after" in given.receipt.recomputed

    # On a warm pending Character whose upstream cache is already populated, only downstream steps recompute.
    warm_pending = kata.Character(base.library, with_trim.recipe)
    _ = warm_pending.values
    warm_given = warm_pending.freeze("trim", toy.points(0.6, 10.6))
    assert warm_pending.store.kept == {}
    assert warm_given.receipt.recomputed == ("after",)


def test_evaluate_preserves_cached_properties_on_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kata.core import evaluate as core_evaluate  # noqa: PLC0415

    base = toy.bone_and_muscle(tmp_path)
    _ = base.values
    calls = 0
    real_expand = core_evaluate.expand_with_store

    def counting_expand(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return real_expand(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(core_evaluate, "expand_with_store", counting_expand)
    updated = base.apply(toy.shift, "M", id="extra", delta=2.0)
    assert calls == 1
    _ = updated.steps
    _ = updated.values
    _ = updated["M"]
    _ = updated.pending
    assert calls == 1


def test_revise_refuses_data_inputs_and_non_str_parameter_keys(tmp_path: Path) -> None:
    from kata.core.store import Store  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path)
    new_bone = c.library.add("bone", toy.points(3, 13), kind="geometry", **toy.ABOUT)

    # Revising an asset-fed load input still works.
    reloaded = c.revise("bone", value=new_bone)
    assert toy.xs(reloaded["B"]) == [3.0, 13.0]

    # Revising a slot read or passing a non-asset to a data input is refused.
    with pytest.raises(kata.Refused, match="data input"):
        c.revise("follow", support="B")
    with pytest.raises(kata.Refused, match="data input"):
        c.revise("follow", support=kata.Live("B"))
    with pytest.raises(kata.Refused, match="data input"):
        c.revise("follow", support=new_bone)
    with pytest.raises(kata.Refused, match="data input"):
        c.revise("thin", geometry="M")
    with pytest.raises(kata.Refused, match="data input"):
        c.revise("bone", value="M")

    # Non-string mapping keys are refused in step parameters and Store.intern.
    with pytest.raises(kata.Refused, match="mapping keys must be str"):
        c.apply(toy.shift, "M", id="bad_keys", delta={1: 2})
    with pytest.raises(kata.Refused, match="mapping keys must be str"):
        c.revise("thin", delta={1: 2})
    with pytest.raises(TypeError, match="mapping keys must be str"):
        Store().intern({1: 2})


def test_share_refuses_frozen_steps(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "S", id="src", value=part).apply(toy.shift, "S", id="nudge", delta=1.0)
    frozen = c.freeze("nudge")
    with pytest.raises(kata.Refused, match=r"frozen.*unfreeze"):
        frozen.share("frozen_recipe", **toy.ABOUT)
    assert lib.versions("frozen_recipe") == []

    # Frozen step injected inside a Use via Use.changes is also refused on share().
    shared_ok = c.share("ok_sub", **toy.ABOUT)
    outer = kata.Character(lib).use(shared_ok, id="u")
    frozen_step = frozen.recipe.to_json()["entries"][1]
    with_frozen_use = outer.recipe.revise("u", changes=({"replace": "nudge", "step": frozen_step},))
    with pytest.raises(kata.Refused, match=r"frozen.*u/nudge.*unfreeze"):
        outer.share("frozen_via_use", with_frozen_use, **toy.ABOUT)
    assert lib.versions("frozen_via_use") == []


def test_algorithm_inputs_unwrap_pep695_type_alias() -> None:
    from kata.core.algorithm import Algorithm  # noqa: PLC0415

    assert isinstance(Value, typing.TypeAliasType)
    assert isinstance(_AliasMaybeGeo, typing.TypeAliasType)
    assert isinstance(_AliasGeoOrData, typing.TypeAliasType)

    def sample(first: Value, second: _AliasGeoOrData, opt: _AliasMaybeGeo = None, *, gain: float = 1.0) -> Value:
        _ = (second, opt, gain)
        return first

    alg = Algorithm("test.alias", 1, sample, "0" * 64)
    assert alg.inputs == {
        "first": (Geometry, Skeleton, Image, Data),
        "second": (Geometry, Data),
        "opt": (Geometry,),
    }
    assert alg.allows_none("opt") is True
    assert alg.allows_none("first") is False
    assert "gain" not in alg.inputs


def test_character_sequence_geometry_inputs_dag_and_roundtrip(tmp_path: Path) -> None:
    from kata.algorithms import curve, shading, source, surface  # noqa: PLC0415

    lib = Library(tmp_path / "lib")
    plane = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.2, 0.0], [0.0, 0.2, 0.0]],
        [[0, 1, 2, 3]],
        4,
    )
    blocker = Geometry.polygons(
        [[0.0, 0.0, 0.05], [0.2, 0.0, 0.05], [0.2, 0.2, 0.05], [0.0, 0.2, 0.05]],
        [[0, 1, 2, 3]],
        4,
    )
    plane_asset = lib.add("plane", plane, kind="geometry", source="test", author="test", license="MIT")
    blocker_asset = lib.add("blocker", blocker, kind="geometry", source="test", author="test", license="MIT")

    # Sequence[Geometry] parameters are recognized as sequence data inputs across core algorithms.
    assert "obstacles" in surface.surface_trace_guides.inputs
    assert surface.surface_trace_guides.takes_sequence("obstacles") == (Geometry,)
    assert shading.bake_ao.takes_sequence("occluders") == (Geometry,)
    assert curve.curve_indent_by_collider.takes_sequence("pressers") == (Geometry,)

    c = Character(lib).apply(source.load, "mesh", value=plane_asset)
    c = c.apply(source.load, "occ", value=blocker_asset)
    c = c.apply(shading.bake_ao, "mesh", occluders=[At("occ")], rays=8, seed=1)
    mesh_out = c["mesh"]
    assert isinstance(mesh_out, Geometry)
    assert "ao" in mesh_out.point
    ao_report = c.report("bake_ao")
    assert ao_report is not None
    assert ao_report["rays"] == 8

    # Live sequence reads appear in Character.connections and Character.to_dot(), and save/open round-trips cleanly.
    c_live = c.apply(shading.bake_ao, "mesh_live", id="ao_live", geometry="mesh", occluders=[Live("occ")], rays=8)
    assert any(conn["step"] == "ao_live" and "occluders[0]" in conn["live"] for conn in c_live.connections)
    assert "occluders[0] (live)" in c_live.to_dot()

    saved_dir = tmp_path / "saved"
    kata.save(c_live, saved_dir)
    reopened = kata.open(saved_dir, lib)
    assert reopened.plan(reopened.recipe) == []
    assert reopened.report("ao_live") == c_live.report("ao_live")
    assert set(reopened.reports) >= {"bake_ao", "ao_live"}

    # Passing an Asset inside a Sequence[Geometry] works too.
    c_asset = c.apply(shading.bake_ao, "mesh_asset", geometry="mesh", occluders=[blocker_asset], rays=8, seed=1)
    asset_out = c_asset["mesh_asset"]
    assert isinstance(asset_out, Geometry)
    np.testing.assert_allclose(asset_out.point["ao"], mesh_out.point["ao"])

    # Wrong element type in a sequence input raises Refused before execution.
    bad_data = lib.add("d", kata.Data({"x": 1}), kind="data", source="test", author="test", license="MIT")
    c_bad = c.apply(source.load, "not_geo", value=bad_data)
    with pytest.raises(Refused, match=r"Geometry.*occluders"):
        c_bad.apply(shading.bake_ao, "mesh", occluders=[At("not_geo")], rays=8)


def test_character_build_time_kwarg_and_literal_validation(tmp_path: Path) -> None:
    from kata.algorithms import deform, rig, simulate, source  # noqa: PLC0415

    lib = Library(tmp_path / "lib")
    plane = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.2, 0.0], [0.0, 0.2, 0.0]],
        [[0, 1, 2, 3]],
        4,
    )
    plane_asset = lib.add("plane", plane, kind="geometry", source="test", author="test", license="MIT")
    c = Character(lib).apply(source.load, "mesh", value=plane_asset)
    c = c.apply(source.load, "occ", value=plane_asset)

    called = False

    def _custom_step(
        geometry: Geometry, *, mode: Literal["fast", "accurate"] = "fast"
    ) -> tuple[Geometry, dict[str, str]]:
        nonlocal called
        called = True
        return geometry, {"mode": mode}

    custom_alg = algorithm.Algorithm("custom_lit", 1, _custom_step, "0" * 64)
    with pytest.raises(Refused, match=r"no parameter 'mdeo'.*valid parameters"):
        c.step(custom_alg, "mesh", mdeo="fast")
    with pytest.raises(Refused, match=r"must be one of \['fast', 'accurate'\].*'turbo'"):
        c.step(custom_alg, "mesh", mode="turbo")
    assert not called

    with pytest.raises(Refused, match=r"no parameter 'modx'.*valid parameters"):
        c.step(deform.surface_relax, "mesh", target="occ", modx="laplacian")
    with pytest.raises(Refused, match=r"must be one of \['laplacian', 'equalize', 'isotropic'\]"):
        c.step(deform.surface_relax, "mesh", target="occ", mode="bogus")
    with pytest.raises(Refused, match=r"must be one of \['auto', 'uipc', 'stark'\]"):
        c.step(simulate.soft_solve, {"a": "mesh"}, bodies={}, iterations=1, tolerance_n=1e-3, backend="invalid")
    with pytest.raises(Refused, match=r"must be one of \['auto', 'sphere', 'capsule'\]"):
        c.step(rig.fit_colliders, "cols", geometry="mesh", skeleton="occ", kind="box")
    with pytest.raises(Refused, match=r"no step 'missing'"):
        c.report("missing")

    # Character.revise also catches kwarg typos and bad Literal values before executing.
    c_relax = c.apply(deform.displace, "mesh", delta=[[0.0, 0.0, 0.0]] * 4, transport="surface")
    with pytest.raises(Refused, match=r"no parameter 'bad_kwarg'"):
        c_relax.revise("displace", bad_kwarg="vertex")
    with pytest.raises(Refused, match=r"must be one of \['surface', 'vertex'\]"):
        c_relax.revise("displace", transport="invalid")


def test_character_reports_skips_pending_steps(tmp_path: Path) -> None:
    from kata.algorithms import deform, source  # noqa: PLC0415
    from kata.core.recipe import Step  # noqa: PLC0415

    lib = Library(tmp_path / "lib")
    plane = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.2, 0.0], [0.0, 0.2, 0.0]],
        [[0, 1, 2, 3]],
        4,
    )
    plane_asset = lib.add("plane", plane, kind="geometry", source="test", author="test", license="MIT")
    c = Character(lib).apply(source.load, "mesh", value=plane_asset)
    c = c.apply(deform.displace, "mesh", id="disp", delta=[[0.0, 0.0, 0.0]] * 4)

    pending_step = Step(
        id="ghost",
        algorithm="nonexistent.missing_alg",
        version=1,
        sha256="0" * 64,
        parameters={},
        previous={},
        live={},
        at={},
        writes={"value": "missing_slot"},
    )
    c_pending = c.changed(c.recipe.append(pending_step))
    assert "ghost" in c_pending.pending
    reports = c_pending.reports
    assert "disp" in reports
    assert "ghost" not in reports


def test_rewiring_a_mapping_preserves_order_with_and_without_cache(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    c = Character(lib, cache=False)
    for name, number in [("one", 1), ("two", 2)]:
        c = c.apply(load, name, id=name, value=lib.add(name, Data(number), kind="number", **toy.ABOUT))
    collect = algorithm.publish(lib, collect_values, id="test/collect", **toy.ABOUT)
    original = c.apply(collect, "result", items={"a": Live("one"), "b": Live("two")})
    mixed = c.step(collect, "result", items={"a": Live("one"), "b": At("two", "two")})
    revised = original.changed(c.recipe.append(mixed))
    assert not revised.receipt.recomputed
    for mode in ("reachable", "none"):
        folder = tmp_path / mode
        kata.save(revised, folder, cache=mode)
        reopened = kata.open(folder, lib, cache=False)
        assert not reopened.pending
        result = reopened["result"]
        assert isinstance(result, Data)
        assert result.value == (1, 2)
    assert (tmp_path / "none/recipe.json").read_bytes() == (tmp_path / "reachable/recipe.json").read_bytes()


def test_named_value_reads_mix_live_at_and_literal_entries(tmp_path: Path) -> None:
    @algorithm.register(id="toy.total")
    def total(*, amounts: dict[str, Data | int]) -> Data:
        return Data(sum(item.value if isinstance(item, Data) else item for item in amounts.values()))

    try:
        lib = toy.library(tmp_path)
        one = lib.add("one", Data(1), kind="number", **toy.ABOUT)
        two = lib.add("two", Data(2), kind="number", **toy.ABOUT)
        c = Character(lib).apply(load, "n", id="first", value=one)
        c = c.apply(total, "sum", amounts={"was": At("n", "first"), "now": Live("n"), "more": 3}, id="add")
        changed = c.apply(load, "n", id="second", value=two)
        result = changed["sum"]
        assert isinstance(result, Data)
        assert result.value == 6
        assert changed.connections[-1]["live"] == {"amounts[now]": "n"}
        assert changed.connections[-1]["at"] == {"amounts[was]": ("n", "first")}
        shared = changed.share("addition", **toy.ABOUT)
        replay = Character(lib).use(shared, prefix="copy")["copy/sum"]
        assert isinstance(replay, Data)
        assert replay.value == result.value
        with pytest.raises(Refused, match="both as a parameter and as a slot read"):
            c.revise("add", amounts={"now": 4})
        bad = lib.add("bad", toy.points(1), kind="geometry", **toy.ABOUT)
        with pytest.raises(Refused, match=r"Data as 'amounts\[now\]'.*Geometry.*'n'"):
            c.apply(load, "n", value=bad)
    finally:
        del algorithm.TABLE[total.id, total.version]


def test_revise_accepts_hybrid_plain_parameters(tmp_path: Path) -> None:
    from kata.algorithms import rig  # noqa: PLC0415

    lib = Library(tmp_path / "lib")
    c = Character(lib).apply(
        rig.append_chains,
        "skel",
        id="rig",
        chains=[[("root", [0.0, 1.0, 0.0]), ("c0", [0.0, 0.9, 0.0]), ("c1", [0.0, 0.7, 0.0])]],
    )
    col_a = {
        "colliders": {"head": {"joint": "root", "shape": {"kind": "sphere", "offset": [0, 0, 0], "radius": 0.05}}},
        "collider_groups": {"body": ["head"]},
    }
    col_b = {
        "colliders": {"head": {"joint": "root", "shape": {"kind": "sphere", "offset": [0, 0, 0], "radius": 0.09}}},
        "collider_groups": {"body": ["head"]},
    }
    c = c.apply(rig.spring_bones, "sb", id="sb_step", skeleton="skel", chains={"strand": ["c0", "c1"]}, colliders=col_a)
    sb_a = c["sb"]
    assert isinstance(sb_a, Data)
    assert sb_a.value["colliders"]["head"]["shape"]["radius"] == pytest.approx(0.05)

    revised = c.revise("sb_step", colliders=col_b)
    sb_b = revised["sb"]
    assert isinstance(sb_b, Data)
    assert sb_b.value["colliders"]["head"]["shape"]["radius"] == pytest.approx(0.09)

    cleared = revised.revise("sb_step", colliders=None)
    sb_none = cleared["sb"]
    assert isinstance(sb_none, Data)
    assert sb_none.value["colliders"] == {}

    with pytest.raises(Refused, match="data input"):
        c.revise("sb_step", colliders="skel")
    with pytest.raises(Refused, match="data input"):
        c.revise("sb_step", colliders=Data(col_b))


def test_apply_and_step_reject_non_finite_note(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    c = Character(lib)

    for bad_note in (float("nan"), float("inf"), float("-inf"), {"nested": [float("nan")]}):
        with pytest.raises(Refused, match="finite"):
            c.step(load, "M", value=part, note=bad_note)
        with pytest.raises(Refused, match="finite"):
            c.apply(load, "M", value=part, note=bad_note)

    good = c.apply(load, "M", value=part, note={"tag": "v1", "score": 0.5})
    kata.save(good, tmp_path / "saved_note")
    assert kata.open(tmp_path / "saved_note", lib).recipe == good.recipe


def test_reports_skips_dead_overwritten_steps_on_cold_open(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part_a = lib.add("a", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    part_b = lib.add("b", toy.points(5, 6), kind="geometry", **toy.ABOUT)

    # `dead_step` writes slot "M", then `overwrite` replaces "M" independently without reading `dead_step`.
    c = (
        Character(lib)
        .apply(load, "M", id="load_a", value=part_a)
        .apply(toy.bind, "M", id="dead_step", driven="M", support="M")
        .apply(load, "M", id="overwrite", value=part_b)
    )
    folder = tmp_path / "saved_dead"
    kata.save(c, folder, cache="reachable")

    toy.CALLS.clear()
    reopened = kata.open(folder, lib)
    reports = reopened.reports
    assert toy.CALLS == []
    assert "dead_step" not in reports


def test_a_recipe_put_together_by_hand_takes_arrays_as_revise_does(tmp_path: Path) -> None:
    def curves(*heights: float) -> dict[str, Any]:
        return {str(y): np.array([[0, y, 0], [1, y, 0], [2, y, 0.5]]) for y in heights}

    c = kata.Character(kata.Library(tmp_path)).apply(
        surface.surface_loft, "shell", id="shell", curves=curves(0, 1), sections=["0", "1"], columns=2, rows=2
    )
    more = {"curves": curves(0, 2), "sections": ["0", "2"]}
    by_hand = c.changed(c.recipe.revise("shell", parameters={**c.recipe.get("shell").parameters, **more}))
    assert by_hand.recipe == c.revise("shell", **more).recipe
    # What the recipe already held stays as it was.
    again = by_hand.changed(by_hand.recipe.revise("shell", parameters=dict(by_hand.recipe.get("shell").parameters)))
    assert again.recipe == by_hand.recipe


def test_an_algorithm_from_the_library_is_applied_as_it_is(tmp_path: Path) -> None:
    base = toy.bone_and_muscle(tmp_path)
    code = (
        "from kata.core.value import Geometry\n"
        "def lift(geometry: Geometry, *, by: float) -> Geometry:\n"
        "    return geometry.replace(point={'position': geometry.point['position'] + [by, 0, 0]})\n"
    )
    base.library.add("agent/lift", code, kind="algorithm", extra={"entry": "lift", "live": []}, **toy.ABOUT)
    found = base.library.get("agent/lift")
    lifted = base.apply(found, "M", id="lift", by=2.0)
    assert lifted.pending == []
    assert toy.xs(lifted["M"]) == [x + 2.0 for x in toy.xs(base["M"])]
    assert toy.xs(base.apply_steps([(found, "M", {"by": 2.0})])["M"]) == toy.xs(lifted["M"])

    base.library.add("agent/tri", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    with pytest.raises(Refused, match=r"'agent/tri' is a geometry, not an algorithm; .*source.load"):
        base.apply(base.library.get("agent/tri"), "M")
    shared = base.share("agent/all", **toy.ABOUT)
    with pytest.raises(Refused, match=r"append it with Character.use"):
        base.apply(shared, "M")


def test_a_result_with_its_report_is_not_taken_for_the_result() -> None:
    line = toy.points(0, 1)
    with pytest.raises(TypeError, match=r"toy.scale: 'geometry' is a pair, .*give its first item"):
        toy.scale((line, {"moved": 2}), factor=2)
    with pytest.raises(TypeError, match="'support' is a pair"):
        toy.bind(line, support=(line, {}))
    assert toy.xs(toy.scale(line, factor=2)) == [0, 2]


def test_steps_that_go_together_are_revised_in_one_call(tmp_path: Path) -> None:
    def lines(*names: str) -> dict[str, Any]:
        return {name: [[x, 1, 0], [x, 0, 0]] for x, name in enumerate(names)}

    c = kata.Character(kata.Library(tmp_path)).apply(
        surface.surface_loft, "shell", id="shell", curves=lines("a", "b"), sections=["a", "b"], columns=2, rows=2
    )
    c = c.apply(
        surface.surface_grid_curves, "locks", id="locks", surface=Live("shell"), strips={"l": {"across": ["a", "b"]}}
    )
    renamed: dict[str, Any] = {"curves": lines("a", "ear"), "sections": ["a", "ear"]}
    with pytest.raises(kata.Failed, match=r"no line is named \"b\"(.|\n)*c\.revise\({'shell': {\.\.\.}, other"):
        c.revise("shell", **renamed)
    both = c.revise({"shell": renamed, "locks": {"strips": {"l": {"across": ["a", "ear"]}}}})
    shell = both["shell"]
    assert isinstance(shell, Geometry)
    assert "region/ear" in shell.edge
    # An error of the step itself has no other one to change.
    with pytest.raises(kata.Failed) as own:
        c.revise("locks", strips={"l": {"across": ["a", "ear"]}})
    assert "same call" not in str(own.value)
    with pytest.raises(Refused, match="give the parameters"):
        c.revise({"shell": renamed}, columns=3)
    for wrong in (["shell"], {"shell": [1]}):
        with pytest.raises(Refused, match=r"\{step: \{parameter: value\}\} for several steps"):
            c.revise(wrong)  # type: ignore[arg-type]

    c = c.apply(surface.surface_grid_curves, "wisps", id="wisps", surface=Live("shell"), strips=1)
    with pytest.raises(kata.Failed, match=r"no line is named \"b\"(.|\n)*Only 'shell', 'wisps' changed(.|\n)*other: "):
        c.revise({"shell": renamed, "wisps": {"strips": 2}})


def test_character_replace_steps_and_assets(tmp_path: Path) -> None:
    import runpy  # noqa: PLC0415

    base = toy.bone_and_muscle(tmp_path)
    base = base.apply(toy.shift, "M", id="after_thin", geometry=At("M", "thin"), delta=1.0, note="keep-me")
    assert toy.xs(base["M"]) == [1.8, 11.8]

    # Replace `thin` in place even though `after_thin` reads `At("M", "thin")`.
    replaced = base.replace("thin", toy.scale, factor=2.0)
    assert [e.id for e in replaced.recipe.entries] == [e.id for e in base.recipe.entries]
    thin_entry = replaced.recipe.get("thin")
    assert isinstance(thin_entry, kata.core.recipe.Step)
    assert thin_entry.writes == {"value": "M"}
    assert toy.xs(replaced["M"]) == [3.0, 23.0]

    # Preserves `note` unless overridden, and validates available slots strictly against steps BEFORE `id`.
    noted = base.replace("after_thin", toy.shift, geometry=At("M", "thin"), delta=2.0)
    noted_entry = noted.recipe.get("after_thin")
    assert isinstance(noted_entry, kata.core.recipe.Step)
    assert noted_entry.note == "keep-me"
    re_noted = base.replace("after_thin", toy.shift, geometry=At("M", "thin"), delta=2.0, note="updated")
    re_noted_entry = re_noted.recipe.get("after_thin")
    assert isinstance(re_noted_entry, kata.core.recipe.Step)
    assert re_noted_entry.note == "updated"

    with_late = base.apply(load, "LATE", id="make_late", value=base.library.get("bone"))
    with pytest.raises(Refused, match="requires input 'geometry'"):
        with_late.replace("thin", toy.shift, "LATE", delta=1.0)

    # Upgrade a published Library algorithm from v1 to v2 where v2 adds a new slot input.
    v1_file = tmp_path / "op_v1.py"
    v1_file.write_text(
        "from kata.core.value import Geometry\n"
        "def custom_op(geometry: Geometry, *, delta: float) -> Geometry:\n"
        "    return geometry.replace(point={'position': geometry.point['position'] + [delta, 0, 0]})\n"
    )
    v2_file = tmp_path / "op_v2.py"
    v2_file.write_text(
        "from kata.core.value import Geometry\n"
        "def custom_op(geometry: Geometry, ref: Geometry, *, delta: float) -> Geometry:\n"
        "    shift = float(ref.point['position'][0, 0]) + delta\n"
        "    return geometry.replace(point={'position': geometry.point['position'] + [shift, 0, 0]})\n"
    )
    op_v1 = algorithm.publish(base.library, runpy.run_path(str(v1_file))["custom_op"], id="agent/op", **toy.ABOUT)
    op_v2 = algorithm.publish(base.library, runpy.run_path(str(v2_file))["custom_op"], id="agent/op", **toy.ABOUT)
    assert (op_v1.version, op_v2.version) == (1, 2)
    c_v1 = base.apply(op_v1, "M", id="custom", delta=1.0)
    assert toy.xs(c_v1["M"]) == [2.8, 12.8]
    c_v2 = c_v1.replace("custom", base.library.get("agent/op", 2), geometry="M", ref="B", delta=2.0)
    assert c_v2.recipe.get("custom").version == 2
    assert toy.xs(c_v2["M"]) == [3.8, 13.8]


def test_character_insert_and_use_replace(tmp_path: Path) -> None:
    base = toy.bone_and_muscle(tmp_path)
    base = base.apply(toy.shift, "M", id="after_thin", geometry=At("M", "thin"), delta=1.0)
    lib = base.library

    # Upgrade a shared recipe Use from v1 to v2 via Character.replace.
    sub_v1 = Character(lib).apply(load, "S", id="s", value=lib.get("bone")).apply(toy.shift, "S", id="n", delta=1.0)
    sub_v2 = Character(lib).apply(load, "S", id="s", value=lib.get("bone")).apply(toy.shift, "S", id="n", delta=5.0)
    asset_v1 = sub_v1.share("sub/part", **toy.ABOUT)
    asset_v2 = sub_v2.share("sub/part", **toy.ABOUT)
    used_v1 = Character(lib).use(asset_v1, id="u", prefix="p")
    assert toy.xs(used_v1["p/S"]) == [1.0, 11.0]
    used_v2 = used_v1.replace("u", asset_v2)
    assert used_v2.recipe.get("u").version == 2
    assert toy.xs(used_v2["p/S"]) == [5.0, 15.0]

    # Character.insert before= and after= in a single evaluation, validating prior slots strictly.
    inserted_before = base.insert(toy.shift, "M", before="thin", id="pre_thin", delta=10.0)
    assert [e.id for e in inserted_before.recipe.entries] == [
        "bone",
        "muscle",
        "bind",
        "follow",
        "pre_thin",
        "thin",
        "after_thin",
    ]
    assert toy.xs(inserted_before["M"]) == [11.8, 21.8]
    inserted_after = base.insert(toy.shift, "M", after="follow", id="post_follow", delta=10.0)
    assert toy.xs(inserted_after["M"]) == [11.8, 21.8]

    with pytest.raises(Refused, match="requires input 'geometry'"):
        base.insert(toy.shift, "M", before="muscle", delta=1.0)
    with pytest.raises(Refused, match="either 'before' or 'after'"):
        base.insert(toy.shift, "M", delta=1.0)
    with pytest.raises(Refused, match="not both"):
        base.insert(toy.shift, "M", before="thin", after="follow", delta=1.0)
    with pytest.raises(Refused, match="already has an entry 'thin'"):
        base.insert(toy.shift, "M", before="thin", id="thin", delta=1.0)
    with pytest.raises(Refused, match="read-only time slice"):
        used_v1.at("u/s").insert(toy.shift, "p/S", after="u", delta=1.0)
    with pytest.raises(Refused, match="read-only time slice"):
        used_v1.at("u/s").replace("u", asset_v2)


def test_revise_refuses_slot_reads_inside_mapping_inputs(tmp_path: Path) -> None:
    @algorithm.register(id="toy.map_sum")
    def map_sum(*, amounts: dict[str, Data | int]) -> Data:
        return Data(sum(item.value if isinstance(item, Data) else item for item in amounts.values()))

    try:
        lib = toy.library(tmp_path)
        one = lib.add("one", Data(1), kind="number", **toy.ABOUT)
        c = Character(lib).apply(load, "n", id="first", value=one)
        c = c.apply(map_sum, "sum", id="add", amounts={"was": At("n", "first"), "more": 3})
        # Revising literal mapping entries still works.
        assert isinstance(c.revise("add", amounts={"more": 7})["sum"], Data)
        # Passing At or Live inside mapping_inputs raises Refused (never TypeError).
        with pytest.raises(Refused, match=r"Character\.replace"):
            c.revise("add", amounts={"more": Live("n")})
        with pytest.raises(Refused, match=r"Character\.replace"):
            c.revise("add", amounts={"was": At("n", "first")})
        # Cyclic containers raise Refused (never RecursionError).
        cyc_dict: dict[str, Any] = {}
        cyc_dict["self"] = cyc_dict
        with pytest.raises(Refused, match="cyclic or too deeply nested"):
            c.revise("add", amounts=cyc_dict)
        cyc_list: list[Any] = []
        cyc_list.append(cyc_list)
        with pytest.raises(Refused, match="cyclic or too deeply nested"):
            c.revise("add", amounts={"loop": cyc_list})
    finally:
        del algorithm.TABLE[map_sum.id, map_sum.version]


def test_use_replace_and_insert_validate_and_intern_changes(tmp_path: Path) -> None:
    @algorithm.register(id="toy.matrix_op")
    def matrix_op(value: Data, *, matrix: np.ndarray[tuple[int, ...], np.dtype[np.float64]] | None = None) -> Data:
        total = float(np.sum(matrix)) if matrix is not None else 0.0
        return Data(float(value.value) + total)

    try:
        lib = toy.library(tmp_path)
        one = lib.add("one", Data(1.0), kind="data", **toy.ABOUT)
        sub = (
            Character(lib)
            .apply(load, "S", id="s", value=one)
            .apply(matrix_op, "S", id="t", value="S", matrix=np.zeros((2, 2)))
        )
        shared = sub.share("sub/mat", **toy.ABOUT)

        def data_val(item: Value) -> float:
            assert isinstance(item, Data)
            return float(item.value)

        cu = Character(lib).use(shared, id="u", prefix="p")
        assert data_val(cu["p/S"]) == 1.0

        # Invalid changes entries raise Refused, never TypeError.
        with pytest.raises(Refused, match="changes"):
            cu.replace("u", shared, changes=["not_a_mapping"])
        with pytest.raises(Refused, match="At/Live"):
            cu.replace("u", shared, changes=[{"revise": "t", "parameters": {"matrix": Live("p/S")}}])
        with pytest.raises(Refused, match="At/Live"):
            cu.replace("u", shared, changes=[{"revise": "t", "parameters": {"matrix": At("p/S")}}])
        with pytest.raises(Refused, match="changes"):
            cu.insert(shared, after="u", id="u2", prefix="q", changes=["not_a_mapping"])
        with pytest.raises(Refused, match="At/Live"):
            cu.insert(
                shared,
                after="u",
                id="u2",
                prefix="q",
                changes=[{"revise": "t", "parameters": {"matrix": Live("p/S")}}],
            )

        # NumPy arrays in changes are interned so evaluation and kata.save/open succeed.
        replaced = cu.replace("u", shared, changes=[{"revise": "t", "parameters": {"matrix": np.eye(4)}}])
        assert data_val(replaced["p/S"]) == 5.0
        saved = tmp_path / "use_changes.kata"
        kata.save(replaced, saved)
        reopened = kata.open(saved, lib, cache=False)
        assert data_val(reopened["p/S"]) == 5.0

        inserted = cu.insert(
            shared,
            after="u",
            id="u2",
            prefix="q",
            changes=[{"revise": "t", "parameters": {"matrix": np.ones((2, 2))}}],
        )
        assert data_val(inserted["q/S"]) == 5.0
        saved_ins = tmp_path / "use_insert_changes.kata"
        kata.save(inserted, saved_ins)
        assert data_val(kata.open(saved_ins, lib, cache=False)["q/S"]) == 5.0
    finally:
        del algorithm.TABLE[matrix_op.id, matrix_op.version]
