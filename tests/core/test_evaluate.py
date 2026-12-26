"""The one recompute rule: previous, at and live reads, fingerprints and the cache."""

import shutil
from pathlib import Path

import pytest

import kata
from kata.algorithms.source import load
from tests.core import toy

AGENT = '''
import numpy as np

from kata.core.value import Geometry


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
    assert ("agent/trim", 1) not in kata.algorithm.TABLE
    assert kata.spec("agent/trim", library=made.library)["inputs"]["other"]["read"] == "live"
    assert kata.spec(trim)["inputs"]["other"]["read"] == "live"
    assert kata.spec(made.library.get("agent/trim", 1))["inputs"]["other"]["read"] == "live"
    assert made.revise("longer", factor=3).receipt.recomputed == ("longer", "follow", "thin", "trim")
    assert trim(toy.points(1, 11), toy.points(0, 10), amount=0.5).point["position"][0, 0] == 0.5


def test_a_step_without_code_is_pending_whatever_the_cache_holds(character: kata.Character, tmp_path: Path) -> None:
    made, _ = _with_agent_step(character, tmp_path)
    shutil.rmtree(made.library.roots[0] / "agent")

    cached = kata.Character(made.library, made.recipe, made.store)
    assert toy.xs(cached["M"]) == [0.8, 20.8]
    assert cached.pending == ["trim"]

    longer = cached.revise("longer", factor=3)
    assert longer.pending == ["trim"]
    assert toy.xs(longer["M"]) == [0.8, 30.8]
    (told,) = (warning for warning in longer.receipt.warnings if "trim: pending" in warning)
    assert "add a folder that holds it to the Library, or give this step's value with freeze('trim', value)" in told

    after = longer.apply(toy.shift, "M", id="after", delta=1)
    assert toy.xs(after["M"]) == [1.8, 31.8]

    back = after.freeze("trim", toy.points(0.7, 30.7))
    assert back.pending == []
    assert toy.xs(back["M"]) == [1.7, 31.7]
    assert back.receipt.recomputed == ("after",)


def test_a_step_whose_asset_is_missing_is_passed_over_whatever_the_cache_holds(character: kata.Character) -> None:
    character.library.add("muscle", toy.points(5, 15), kind="geometry", **toy.ABOUT)
    shutil.rmtree(character.library.roots[0] / "muscle" / "1")

    cached = kata.Character(character.library, store=character.store).changed(character.recipe)
    for bare in (cached, kata.Character(character.library).changed(character.recipe)):
        assert bare.pending == ["muscle", "bind", "follow", "thin"]
        assert "M" not in bare.values
        assert any("muscle: pending" in w and "asset muscle version 1" in w for w in bare.receipt.warnings)
        assert any("bind: pending" in w and "left empty" in w for w in bare.receipt.warnings)


def test_trace_lists_only_the_steps_that_changed_the_named_points(character: kata.Character, tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415

    later = character.apply(toy.scale, "B", id="longer", factor=2)
    later = later.apply(toy.shift, "M", id="tip", delta=np.array([0.0, 0.5]))
    later = later.apply(toy.shift, "M", id="noop", delta=0.0)
    assert later.trace("M", [0], follow_inputs=False) == ["muscle", "thin"]
    assert later.trace("M", [0]) == ["bone", "muscle", "thin"]
    assert later.trace("M", [1], follow_inputs=False) == ["muscle", "follow", "thin", "tip"]
    assert later.trace("M", [1]) == ["bone", "muscle", "follow", "thin", "longer", "tip"]
    assert later.trace("M", [0, 1]) == later.trace("M", [1])
    assert later.trace("M", []) == []
    assert later.at("thin").trace("M", [1]) == ["bone", "muscle", "thin"]

    made, _ = _with_agent_step(character, tmp_path)
    shutil.rmtree(made.library.roots[0] / "agent")
    skipped = kata.Character(made.library, made.recipe, made.store).revise("longer", factor=3)
    assert skipped.pending == ["trim"]
    assert "trim" not in skipped.trace("M", [0, 1])

    with pytest.raises(kata.Refused, match="holds Data, not a Geometry"):
        later.trace("bind/c1", [0])
    with pytest.raises(kata.Refused, match="holds nothing, not a Geometry"):
        later.trace("missing", [0])


def test_optional_value_inputs_and_reads_validation(character: kata.Character, tmp_path: Path) -> None:
    import importlib.util  # noqa: PLC0415

    code = """
from kata.core.value import Geometry


def blend(geometry: Geometry, guide: Geometry | None = None, *, weight: float = 0.5) -> Geometry:
    if guide is None:
        return geometry
    pos = geometry.point["position"] * (1.0 - weight) + guide.point["position"] * weight
    return geometry.replace(point={"position": pos})
"""
    file = tmp_path / "blend.py"
    file.write_text(code)
    spec = importlib.util.spec_from_file_location("blend", file)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    blend = kata.algorithm.publish(character.library, module.blend, id="agent/blend", **toy.ABOUT)

    info = blend.spec
    assert info["inputs"]["guide"]["optional"] is True
    assert info["inputs"]["guide"]["default"] is None
    assert "optional" not in info["inputs"]["geometry"]

    # Omitting optional input and passing None explicitly produce identical steps and share cache.
    c_omit = character.apply(blend, "M", id="b1", weight=0.5)
    assert c_omit.steps[-1].previous == {"geometry": "M"}
    assert c_omit.steps[-1].at == {}
    assert "guide" not in c_omit.steps[-1].parameters
    c_none = character.apply(blend, "M", id="b1", guide=None, weight=0.5)
    assert c_none.steps[-1] == c_omit.steps[-1]
    assert c_none.receipt.recomputed == ()
    assert toy.xs(c_omit["M"]) == [0.8, 10.8]

    # Passing a slot to the optional input reads it.
    c_guided = character.apply(blend, "M", id="b2", guide="B", weight=0.5)
    assert toy.xs(c_guided["M"]) == [0.4, 10.4]

    # Invalid input argument types, None for required input, and missing/ambiguous required inputs are refused.
    with pytest.raises(kata.Refused, match="takes a slot path"):
        character.apply(blend, "M", guide=123)
    with pytest.raises(kata.Refused, match="required and cannot be None"):
        character.apply(blend, "M", geometry=None)
    with pytest.raises(kata.Refused, match="several required inputs"):
        character.apply(toy.bind, "bind/err")
    with pytest.raises(kata.Refused, match="requires input 'geometry'"):
        kata.Character(character.library).apply(toy.shift, "unwritten", delta=1.0)


def test_two_libraries_isolate_algorithms_with_same_id_and_version(tmp_path: Path) -> None:
    import importlib.util  # noqa: PLC0415

    def _publish(root: Path, mod_name: str, delta: float) -> tuple[kata.Library, kata.Algorithm]:
        lib = kata.Library(root)
        file = root / f"{mod_name}.py"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(
            f"from kata.core.value import Geometry\n"
            f"def bump(geometry: Geometry) -> Geometry:\n"
            f"    return geometry.replace(point={{'position': geometry.point['position'] + [{delta}, 0, 0]}})\n"
        )
        spec = importlib.util.spec_from_file_location(mod_name, file)
        assert spec
        assert spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return lib, kata.algorithm.publish(lib, module.bump, id="agent/bump", **toy.ABOUT)

    lib_a, bump_a = _publish(tmp_path / "lib_a", "bump_a", 1.0)
    lib_b, bump_b = _publish(tmp_path / "lib_b", "bump_b", 5.0)
    assert ("agent/bump", 1) not in kata.algorithm.TABLE

    a_mesh = lib_a.add("m", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    b_mesh = lib_b.add("m", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    c_a = kata.Character(lib_a).apply(load, "M", id="load", value=a_mesh).apply(bump_a, "M", id="bump")
    c_b = kata.Character(lib_b).apply(load, "M", id="load", value=b_mesh).apply(bump_b, "M", id="bump")
    assert toy.xs(c_a["M"]) == [1.0, 2.0]
    assert toy.xs(c_b["M"]) == [5.0, 6.0]
    # Each Library gives its own code, not a polluted global TABLE entry, and lib_b's is not what c_a was made with.
    assert toy.xs(kata.Character(lib_a, c_a.recipe)["M"]) == [1.0, 2.0]
    assert toy.xs(kata.Character(lib_b, c_b.recipe)["M"]) == [5.0, 6.0]
    crossed = kata.Character(lib_b, c_a.recipe)
    assert (crossed.pending, toy.xs(crossed["M"])) == (["bump"], [0.0, 1.0])


def test_immutability_of_store_arrays_and_frozen_plain_values(character: kata.Character, tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415

    # Mutating caller array after apply does not alter interned store arrays or saved/opened arrays.
    delta = np.array([1.0, 2.0])
    pushed = character.apply(toy.shift, "M", id="push", delta=delta)
    delta[:] = 999.0
    assert toy.xs(pushed["M"]) == [1.8, 12.8]
    for arr in pushed.store.arrays.values():
        assert not arr.flags.writeable

    kata.save(pushed, tmp_path / "saved")
    opened = kata.open(tmp_path / "saved", pushed.library)
    for arr in opened.store.arrays.values():
        assert not arr.flags.writeable

    # Data.value and Geometry.whole are recursively frozen and still pack/digest/save cleanly.
    nested = {"a": {"b": [1, 2, {"c": 3}]}}
    data = kata.Data(nested)
    geom = toy.points(0, 1).replace(whole={"meta": {"tags": ["x", "y"]}})
    with pytest.raises(TypeError):
        data.value["a"]["b"] = []
    assert isinstance(data.value["a"]["b"], tuple)
    with pytest.raises(TypeError):
        geom.whole["meta"]["tags"] = []
    assert isinstance(geom.whole["meta"]["tags"], tuple)
    packed_meta, _ = kata.core.value.pack(data)
    assert packed_meta["value"] == nested
    assert kata.core.value.digest(data) == kata.core.value.digest(kata.Data(nested))
    assert kata.core.value.digest(geom) == kata.core.value.digest(
        toy.points(0, 1).replace(whole={"meta": {"tags": ["x", "y"]}})
    )


def test_nested_asset_parameters_in_apply_and_revise(tmp_path: Path) -> None:
    import importlib.util  # noqa: PLC0415

    lib = toy.library(tmp_path)
    g1 = lib.add("g1", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    g2 = lib.add("g2", toy.points(3, 4), kind="geometry", **toy.ABOUT)
    file = tmp_path / "pick_first.py"
    file.write_text(
        "from typing import Any\n"
        "from kata.core.value import Geometry\n"
        "def pick_first(*, bundle: Any) -> Geometry:\n"
        "    return bundle['items'][0]\n"
    )
    spec = importlib.util.spec_from_file_location("pick_first", file)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pick_first = kata.algorithm.publish(lib, module.pick_first, id="agent/pick_first", **toy.ABOUT)

    c = kata.Character(lib).apply(pick_first, "M", id="pick", bundle={"items": [g1, g2]})
    assert toy.xs(c["M"]) == [1.0, 2.0]
    assert c.parts["M"] == [g1.ref, g2.ref]
    revised = c.revise("pick", bundle={"items": [g2]})
    assert toy.xs(revised["M"]) == [3.0, 4.0]


def test_freeze_at_and_spec_refusals(character: kata.Character, tmp_path: Path) -> None:
    import importlib.util  # noqa: PLC0415

    # A pending step inside a Use takes a value; top-level Use and bad outputs are refused.
    lib = character.library
    file = tmp_path / "trim_use.py"
    file.write_text(AGENT)
    spec = importlib.util.spec_from_file_location("trim_use", file)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trim = kata.algorithm.publish(lib, module.trim, id="agent/trim_use", live=("other",), **toy.ABOUT)

    inner = kata.Character(lib).apply(load, "B", id="b", value=lib.get("bone"))
    inner = inner.apply(load, "M", id="m", value=lib.get("muscle"))
    inner = inner.apply(trim, "M", id="trim", other="B", amount=0.1)
    shared = inner.share(
        "trimmed",
        inner.recipe.remove("b"),
        outer={"B": {"default": "B", "doc": "bone"}},
        **toy.ABOUT,
    )
    used = kata.Character(lib).apply(load, "B", id="bone", value=lib.get("bone")).use(shared, id="u", prefix="p")
    shutil.rmtree(lib.roots[0] / "agent")
    pending = kata.Character(lib, used.recipe)
    assert pending.pending == ["u/trim"]

    with pytest.raises(kata.Refused, match="is a use"):
        pending.freeze("u", toy.points(0.9, 10.9))
    with pytest.raises(kata.Refused, match="freeze received"):
        pending.freeze("u/trim", "not-a-value")  # type: ignore[arg-type]
    assert pending.store.kept == {}
    with pytest.raises(kata.Refused, match="freeze received"):
        pending.freeze("u/trim", {"wrong_key": toy.points(0.9, 10.9)})
    assert pending.store.kept == {}

    given = pending.freeze("u/trim", toy.points(0.9, 10.9))
    assert given.pending == []
    assert toy.xs(given["p/M"]) == [0.9, 10.9]

    # A step that writes several slots needs a value for each.
    split_char = character.apply(toy.split, {"low": "M/low", "high": "M/high"}, id="sp", geometry="M", gap=1)
    with pytest.raises(kata.Refused, match="needs a dict"):
        split_char.freeze("sp", toy.points(0, 1))

    # freeze/unfreeze refuse Use ids; at() immediately refuses unknown step ids.
    with pytest.raises(kata.Refused, match="is a use"):
        used.freeze("u")
    with pytest.raises(kata.Refused, match="is a use"):
        used.unfreeze("u")
    with pytest.raises(kata.Refused, match="no step 'nope'"):
        character.at("nope")

    # kata.spec error contracts.
    with pytest.raises(kata.Refused, match="unknown algorithm, query, or API"):
        kata.spec("typo")
    with pytest.raises(kata.Refused, match="positive integer"):
        kata.spec("weld", version=0)
    with pytest.raises(kata.Refused, match="no version 99"):
        kata.spec("weld", version=99)
    with pytest.raises(kata.Refused, match="not versioned"):
        kata.spec("ray_hits", version=1)


def test_receipt_difference_handles_zero_d_arrays_and_nans() -> None:
    import numpy as np  # noqa: PLC0415

    from kata.core import receipt  # noqa: PLC0415

    # 0-D arrays equal, changed, and shape mismatch.
    a0 = kata.Data(arrays={"s": np.array(1.0, dtype=np.float32)})
    b0 = kata.Data(arrays={"s": np.array(1.0, dtype=np.float32)})
    c0 = kata.Data(arrays={"s": np.array(2.5, dtype=np.float32)})
    v1 = kata.Data(arrays={"s": np.array([1.0, 2.0], dtype=np.float32)})
    assert receipt.compare({"x": a0}, {"x": b0}).changed == {}
    diff_0d = receipt.compare({"x": a0}, {"x": c0}).changed["x"]["s"]
    assert diff_0d["rows"] == 1
    assert diff_0d["largest"] == pytest.approx(1.5)
    assert receipt.compare({"x": a0}, {"x": v1}).changed["x"]["s"] == {"rows": [1, 2]}

    # Matching NaNs do not report changed, and a finite edit beside NaNs reports finite largest delta.
    img_a = kata.Image(np.array([[np.nan, 1.0], [2.0, np.nan]], dtype=np.float32), "linear")
    img_b = kata.Image(np.array([[np.nan, 1.0], [2.0, np.nan]], dtype=np.float32), "linear")
    img_c = kata.Image(np.array([[np.nan, 1.5], [2.0, np.nan]], dtype=np.float32), "linear")
    assert receipt.compare({"d": img_a}, {"d": img_b}).changed == {}
    diff_nan = receipt.compare({"d": img_a}, {"d": img_c}).changed["d"]["pixels"]
    assert diff_nan["rows"] == 1
    assert diff_nan["largest"] == pytest.approx(0.5)


def test_horizon_canonicalization_bounds_marks_and_preserves_live_semantics(tmp_path: Path) -> None:
    from kata.algorithms import shape  # noqa: PLC0415

    lib = toy.library(tmp_path)
    base_asset = lib.add("base", toy.points(1.0, 2.0), kind="geometry", **toy.ABOUT)
    steps: list[kata.core.character.StepSpec] = [
        (load, "base", {"id": "base", "value": base_asset}),
        *(
            (
                shape.transform,
                f"out/{idx}",
                {
                    "id": f"xform.{idx}",
                    "geometry": "base",
                    "matrix": [[1, 0, 0, idx * 0.01], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                },
            )
            for idx in range(200)
        ),
    ]
    ch = kata.Character(lib).apply_steps(steps)
    ev = kata.core.evaluate.Evaluation(ch.steps, lib, kata.core.store.Store())
    planned = ev.plan()
    assert len(planned) == 201
    step_marks = [key for key in ev._marks if key[0] == "step"]  # noqa: SLF001
    assert len(step_marks) == 201
    base_marks = [key for key in step_marks if key[1] == 0]
    assert base_marks == [("step", 0, 0)]

    # Live-dependent steps (including At, Live, Use, and revise) preserve exact horizon-dependent semantics.
    live_ch = toy.bone_and_muscle(tmp_path)
    shared = live_ch.share("bm", **toy.ABOUT)
    used = kata.Character(live_ch.library).use(shared, id="u", prefix="p")
    used = used.apply(toy.scale, "p/B", id="stretch", factor=3.0)
    used = used.apply(
        toy.residual,
        "p/M",
        id="res",
        delta=2.0,
        before=kata.At("p/M", "u/thin"),
        now=kata.At("p/M", "stretch"),
    )
    assert toy.xs(used["p/M"]) == [2.8, 12.8]
    # Revising stretch updates both geometry and now at horizon 'stretch' while before stays at 'u/thin'.
    revised = used.revise("stretch", factor=4.0)
    assert toy.xs(revised["p/M"]) == [2.8, 12.8]
    # A later edit on p/B moves live-following p/M on top of the residual.
    after_shift = revised.apply(toy.shift, "p/B", id="later", delta=5.0)
    assert toy.xs(after_shift["p/M"]) == [7.8, 17.8]


def test_builtin_parallel_opt_in_flags() -> None:
    from kata.algorithms import deform, rig, shape, simulate, skin, volume  # noqa: PLC0415

    for alg in (deform.deform, deform.resolve_clearance, skin.pose_skin, rig.pose_rigid, shape.transform, load):
        assert alg.parallel is True, alg.id
    for alg in (volume.tet_mesh, simulate.soft_solve):
        assert alg.parallel is False, alg.id


def test_wave_parallel_execution_matches_serial_and_deduplicates_wave(tmp_path: Path) -> None:
    import threading  # noqa: PLC0415
    import time  # noqa: PLC0415

    barrier = threading.Barrier(2, timeout=2.0)
    calls: list[str] = []
    calls_lock = threading.Lock()

    @kata.algorithm.register(id="toy.parallel_bump", parallel=True)
    def parallel_bump(
        geometry: kata.Geometry, *, delta: float, label: str = "", fail: bool = False
    ) -> tuple[kata.Geometry, dict[str, object]]:
        if fail:
            msg = f"boom:{label}"
            raise RuntimeError(msg)
        with calls_lock:
            calls.append(label)
        if label.startswith("sync"):
            barrier.wait()
        else:
            time.sleep(0.005)
        moved = geometry.replace(point={"position": geometry.point["position"] + [delta, 0.0, 0.0]})
        return moved, {"label": label, "warnings": [f"note:{label}"] if label else []}

    try:
        lib = toy.library(tmp_path)
        g_asset = lib.add("g", toy.points(1.0, 5.0), kind="geometry", **toy.ABOUT)
        base = kata.Character(lib).apply(load, "base", id="load_base", value=g_asset)
        recipe = base.recipe.extend(
            [
                base.step(parallel_bump, "p0", id="p0", geometry="base", delta=1.0, label="sync0"),
                base.step(parallel_bump, "p1", id="p1", geometry="base", delta=2.0, label="sync1"),
                base.step(parallel_bump, "p0_dup", id="p0_dup", geometry="base", delta=1.0, label="sync0"),
                base.step(toy.shift, "s0", id="s0", geometry="base", delta=3.0),
                base.step(parallel_bump, "p2", id="p2", geometry="p0", delta=0.5, label="wave2a"),
                base.step(parallel_bump, "p3", id="p3", geometry="p1", delta=0.5, label="wave2b"),
            ]
        )
        steps = kata.core.evaluate.expand(recipe, lib)

        # Parallel wave hits the 2-thread barrier and deduplicates identical fingerprints in the same wave.
        ev_par = kata.core.evaluate.Evaluation(steps, lib, kata.core.store.Store())
        vals_par = ev_par.values(workers=4)
        assert calls.count("sync0") == 1
        assert "p0_dup" not in ev_par.executed
        assert toy.xs(vals_par["p2"]) == [2.5, 6.5]
        assert toy.xs(vals_par["p3"]) == [3.5, 7.5]

        # Serial vs parallel produce identical slot digests, execution order, reports, and warnings.
        recipe_nb = recipe.revise("p0", parameters={"delta": 1.0, "label": "a0"})
        recipe_nb = recipe_nb.revise("p1", parameters={"delta": 2.0, "label": "a1"})
        recipe_nb = recipe_nb.revise("p0_dup", parameters={"delta": 1.0, "label": "a0"})
        steps_nb = kata.core.evaluate.expand(recipe_nb, lib)
        ev_serial = kata.core.evaluate.Evaluation(steps_nb, lib, kata.core.store.Store())
        ev_parallel = kata.core.evaluate.Evaluation(steps_nb, lib, kata.core.store.Store())
        vals_serial, vals_parallel = ev_serial.values(workers=1), ev_parallel.values(workers=4)
        assert vals_parallel.keys() == vals_serial.keys()
        for slot in vals_serial:
            assert kata.core.value.digest(vals_parallel[slot]) == kata.core.value.digest(vals_serial[slot])
        assert list(ev_parallel.executed.items()) == list(ev_serial.executed.items())

        # Deterministic error reporting: earliest order_rank failure wins in a parallel wave.
        fail_recipe = base.recipe.extend(
            [
                base.step(parallel_bump, "f0", id="f0", geometry="base", delta=1.0, label="first", fail=True),
                base.step(parallel_bump, "f1", id="f1", geometry="base", delta=1.0, label="second", fail=True),
            ]
        )
        ev_fail = kata.core.evaluate.Evaluation(
            kata.core.evaluate.expand(fail_recipe, lib), lib, kata.core.store.Store()
        )
        with pytest.raises(kata.Failed, match=r"step 'f0'.*boom:first"):
            ev_fail.values(workers=4)
    finally:
        kata.algorithm.TABLE.pop(("toy.parallel_bump", 1), None)
