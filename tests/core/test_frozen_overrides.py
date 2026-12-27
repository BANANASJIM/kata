"""Local overrides and edits of nested frozen presets."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import pytest

import kata
from kata.algorithms.source import load
from kata.core.recipe import Recipe
from kata.core.store import Entry, Store
from kata.io import native
from tests.core import toy
from tests.core.test_share_frozen import _build_frozen_preset

if TYPE_CHECKING:
    from pathlib import Path


def _local_override(tmp_path: Path) -> tuple[kata.Character, str, str]:
    frozen, preset, sha = _build_frozen_preset(tmp_path, note="preset")
    lib = frozen.library
    used = kata.Character(lib, cache=False).use(preset, id="a")
    used = used.use(preset, id="b", prefix="copy", post=11.0).freeze("b/sim", note="local")
    used = used.apply(load, "L", id="other", value=lib.get("part")).freeze("other", toy.points(100, 200))
    freezes = {step.id: step.freeze for step in used.steps}
    assert freezes["a/sim"] == freezes["b/sim"] == sha
    other = freezes["other"]
    assert other
    return used, sha, other


@pytest.mark.parametrize("mode", ["cold", "warm", "off", "disk"])
def test_valid_blob_under_wrong_local_digest_is_refused(tmp_path: Path, mode: str) -> None:
    used, sha, other = _local_override(tmp_path)
    folder = tmp_path / "save"
    kata.save(used, folder, cache="none")
    disk = tmp_path / "disk"
    if mode == "disk":
        native.DiskCache(disk, min_write_seconds=0).update(used.store.cache)

    def reopen() -> kata.Character:
        lib = toy.library(tmp_path)
        if mode in {"off", "disk"}:
            return kata.open(folder, lib, cache=disk if mode == "disk" else False)
        recipe, loaded = native.read(folder)
        cache = dict(used.store.cache) if mode == "warm" else {}
        return kata.Character(lib, recipe, Store(kept=loaded.kept, cache=cache))

    ref = folder / "kept" / f"{sha}.ref"
    original = ref.read_bytes()
    assert toy.xs(reopen()["copy/M"]) == [15, 25]
    ref.write_bytes(ref.with_name(f"{other}.ref").read_bytes())
    with pytest.raises(kata.Refused, match=rf"b/sim.*{sha}.*{other}"):
        _ = reopen()["copy/M"]
    ref.write_bytes(original)
    assert toy.xs(reopen().remove("a")["copy/M"]) == [15, 25]


@pytest.mark.parametrize("damage", ["outputs", "report", "missing"])
def test_resharing_checks_local_owner_before_reusing_inherited_digest(tmp_path: Path, damage: str) -> None:
    used, sha, other = _local_override(tmp_path)
    kept = dict(used.store.kept)
    if damage == "outputs":
        kept[sha] = kept[other]
    elif damage == "report":
        kept[sha] = Entry(kept[sha].outputs, {"baked": False})
    else:
        del kept[sha]
    supplied = kata.Character(used.library, used.recipe, Store(kept=kept, cache=dict(used.store.cache)))
    with pytest.raises(kata.Refused, match=rf"b/sim.*{sha}"):
        supplied.share("reissued", include_frozen=True, **toy.ABOUT)
    assert used.library.versions("reissued") == []


def test_identical_local_override_reuses_the_original_companion(tmp_path: Path) -> None:
    used, sha, _ = _local_override(tmp_path)
    valid = used.share("reissued", include_frozen=True, **toy.ABOUT)
    assert used.library.versions(f"kept/{sha}") == [1]
    assert toy.xs(kata.Character(used.library, cache=False).use(valid)["copy/M"]) == [15, 25]


def _wrapper(lib: kata.Library, preset: kata.Asset) -> kata.Asset:
    return (
        kata.Character(lib)
        .use(preset, id="in")
        .share(
            "wrapper",
            parameters={"height": {"default": 0.0, "targets": [["in", "lift"]]}},
            include_frozen=True,
            **toy.ABOUT,
        )
    )


def _presets(tmp_path: Path) -> tuple[kata.Library, kata.Asset, kata.Asset]:
    frozen, before, _ = _build_frozen_preset(tmp_path)
    lib = frozen.library
    after = frozen.share(
        "downstream",
        parameters={"lift": {"default": 10.0, "targets": [["after", "delta"]]}},
        include_frozen=True,
        **toy.ABOUT,
    )
    return lib, before, after


def test_nested_revision_only_targets_the_use_in_place_when_applied(tmp_path: Path) -> None:
    lib, before, after = _presets(tmp_path)
    wrapper = kata.Character(lib).use(after, id="in").share("wrapper", include_frozen=True, **toy.ABOUT)
    top = kata.Character(lib).use(wrapper, id="top")
    item = kata.Character(lib).use(before, id="in").recipe.to_json(include_source=False)["entries"][0]
    replace = {"replace": "in", "step": item}
    revise = {"revise": "in", "parameters": {"lift": 7.0}}
    with pytest.warns(kata.StepWarning, match="change revising 'lift'.*top/in/shape.*top/in/sim"):
        changed = top.changed(top.recipe.revise("top", changes=(replace, revise)))
    assert len(changed.warnings) == 1
    assert toy.xs(changed.unfreeze("top/in/sim")["M"]) == [21, 31]
    discarded = top.changed(top.recipe.revise("top", changes=(revise, replace)))
    assert discarded.warnings == ()
    assert toy.xs(discarded.unfreeze("top/in/sim")["M"]) == [14, 24]


@pytest.mark.parametrize("blocked", [True, False])
def test_nested_replacement_keeps_its_parameters_and_refuses_forwarding(tmp_path: Path, *, blocked: bool) -> None:
    lib, before, after = _presets(tmp_path)
    original, replacement = (after, before) if blocked else (before, after)
    top = kata.Character(lib).use(_wrapper(lib, original), id="top")
    item = kata.Character(lib).use(replacement, id="in").recipe.to_json(include_source=False)["entries"][0]
    edit = {"replace": "in", "step": {**item, "parameters": {"lift": 7.0}}}
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always", kata.StepWarning)
        changed = top.changed(top.recipe.revise("top", changes=(edit,)))
    with pytest.raises(kata.Refused, match=r"use 'top'.*parameter 'height'.*replace.*'in'"):
        changed.revise("top", height=8.0)
    if blocked:
        assert len(emitted) == 1
        assert len(changed.warnings) == 1
        assert "top/in: parameter 'lift' targets step 'top/in/shape'" in changed.warnings[0]
        assert "c.unfreeze('top/in/sim')" in changed.warnings[0]
        assert toy.xs(changed["M"]) == [14, 24]
        assert toy.xs(changed.unfreeze("top/in/sim")["M"]) == [21, 31]
    else:
        assert not emitted
        assert changed.warnings == ()
        assert toy.xs(changed["M"]) == [11, 21]


@pytest.mark.parametrize("height", [0.0, 7.0])
def test_revision_overrides_explicit_forwarding_even_at_default_and_after_resharing(
    tmp_path: Path, height: float
) -> None:
    frozen, preset, _ = _build_frozen_preset(tmp_path)
    lib = frozen.library
    wrapper = _wrapper(lib, preset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kata.StepWarning)
        top = kata.Character(lib).use(wrapper, id="top", height=height)
    edit = {"revise": "in", "parameters": {"lift": 8.0}}
    with pytest.warns(kata.StepWarning, match="top: parameter 'height'.*revising 'lift'"):
        changed = top.changed(top.recipe.revise("top", changes=(edit,)))
    published = changed.share("wrapped", include_frozen=True, **toy.ABOUT)
    with pytest.warns(kata.StepWarning, match="out/top: parameter 'height'.*revising 'lift'"):
        nested = kata.Character(lib).use(published, id="out")
    for character, prefix in ((changed, "top"), (nested, "out/top")):
        assert len(character.warnings) == 2
        conflict, blocked = character.warnings
        assert f"{prefix}: parameter 'height'" in conflict
        assert f"{prefix}: change revising 'lift' targets step '{prefix}/in/shape'" in blocked
        unfrozen = character.unfreeze(f"{prefix}/in/sim")
        assert unfrozen.warnings == (conflict,)
        assert toy.xs(unfrozen["M"]) == [22, 32]


def test_revisions_to_forwarded_and_local_fields_both_reach_frozen_steps(tmp_path: Path) -> None:
    frozen, _, _ = _build_frozen_preset(tmp_path)
    lib = frozen.library
    preset = frozen.share(
        "two_fields",
        parameters={
            "lift": {"default": 0.0, "targets": [["shape", "delta"]]},
            "bake": {"default": 3.0, "targets": [["sim", "offset"]]},
        },
        include_frozen=True,
        **toy.ABOUT,
    )
    top = kata.Character(lib).use(_wrapper(lib, preset), id="top")
    edit = {"revise": "in", "parameters": {"lift": 8.0, "bake": 5.0}}
    with pytest.warns(kata.StepWarning, match="change revising 'bake'.*top/in/sim"):
        changed = top.changed(top.recipe.revise("top", changes=(edit,)))
    assert len(changed.warnings) == 2
    assert "change revising 'lift' targets step 'top/in/shape'" in changed.warnings[0]
    assert toy.xs(changed.unfreeze("top/in/sim")["M"]) == [24, 34]


def test_unsummarized_wrapper_needs_library_but_clean_share_does_not(tmp_path: Path) -> None:
    frozen, preset, _ = _build_frozen_preset(tmp_path, note="preset")
    lib = frozen.library
    used = kata.Character(lib).use(preset, id="in")
    manual = lib.add("manual", used.recipe.to_json(include_source=False), kind="recipe", **toy.ABOUT)
    with pytest.raises(kata.Refused, match="library="):
        kata.spec(manual)
    assert kata.spec(manual, library=lib)["frozen_notes"] == {"in/sim": "preset"}
    clean = used.unfreeze("in/sim").share("clean", **toy.ABOUT)
    assert clean.content["frozen"] == {}
    assert kata.spec(lib.get("clean"))["frozen"] == []


def test_sharing_expanded_shared_steps_keeps_their_original_companion(tmp_path: Path) -> None:
    frozen, preset, sha = _build_frozen_preset(tmp_path)
    lib = frozen.library
    used = kata.Character(lib).use(preset, id="in")
    expanded = Recipe(used.recipe.attributes, used.recipe.protocol, used.steps)
    flat = used.share("flat", recipe=expanded, include_frozen=True, **toy.ABOUT)
    assert flat.content["kept"][sha] == preset.content["kept"][sha]
    assert toy.xs(kata.Character(lib).use(flat)["M"]) == [14, 24]
