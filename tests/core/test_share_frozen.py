"""Sharing recipes with frozen steps: content-addressed kept/<sha> assets, lazy loading, 0033 purity, and UX."""

from __future__ import annotations

import json
import shutil
import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms.source import load
from kata.core import value as core_value
from kata.core.recipe import Recipe
from kata.core.store import KEPT_FORMAT, Entry, Store, pack_kept
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path


@kata.algorithm.register(id="toy.sim_bake")
def sim_bake(
    geometry: kata.Geometry,
    *,
    offset: float | np.ndarray[Any, Any] = 0.0,
    warn: str = "",
) -> tuple[kata.Geometry, dict[str, Any]]:
    """Deterministic toy simulation/bake step recording invocations and optional warnings."""
    toy.CALLS.append("sim_bake")
    pos = geometry.point["position"].copy()
    arr = np.asarray(offset, dtype=np.float64)
    if arr.ndim == 0:
        pos[:, 0] += float(arr)
    else:
        pos[:, 0] += arr
    report: dict[str, Any] = {"baked": True}
    if warn:
        report["warnings"] = [warn]
    return geometry.replace(point={"position": pos}), report


@kata.algorithm.register(id="toy.multi_bake")
def multi_bake(geometry: kata.Geometry) -> tuple[dict[str, core_value.Value], dict[str, Any]]:
    """Multi-output step returning Geometry, Skeleton, Image, and Data alongside a report."""
    toy.CALLS.append("multi_bake")
    skel = kata.Skeleton(("root",), {"parent": [-1], "translation": [[0.0, 1.0, 0.0]]})
    img = kata.Image(np.full((2, 2, 3), 128, dtype=np.uint8), "srgb")
    meta = kata.Data({"tag": "baked", "counts": [1, 2]}, {"weights": np.array([0.25, 0.75], dtype=np.float32)})
    return {"mesh": geometry, "rig": skel, "tex": img, "meta": meta}, {"warnings": ["multi note"], "frames": 60}


def _build_frozen_preset(
    tmp_path: Path,
    *,
    array_offset: bool = False,
    warn: str = "",
    note: str | None = None,
    with_after: bool = True,
) -> tuple[kata.Character, kata.Asset, str]:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 11), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "M", id="base", value=part)
    c = c.apply(toy.shift, "M", id="shape", delta=0.0)
    offset: float | np.ndarray[Any, Any] = np.array([2.0, 4.0], dtype=np.float64) if array_offset else 3.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kata.StepWarning)
        c = c.apply(sim_bake, "M", id="sim", offset=offset, warn=warn)
    frozen = c.freeze("sim", note=note)
    if with_after:
        frozen = frozen.apply(toy.shift, "M", id="after", delta=10.0)
    kept_sha = frozen._step("sim").freeze  # noqa: SLF001
    assert isinstance(kept_sha, str)
    shared = frozen.share(
        "preset",
        parameters={
            "lift": {"default": 0.0, "targets": [["shape", "delta"]], "doc": "pre-sim X offset"},
            "post": {"default": 10.0, "targets": [["after", "delta"]], "doc": "post-sim X offset"},
        }
        if with_after
        else {
            "lift": {"default": 0.0, "targets": [["shape", "delta"]], "doc": "pre-sim X offset"},
        },
        include_frozen=True,
        **toy.ABOUT,
    )
    return frozen, shared, kept_sha


def test_share_default_refuses_frozen_steps_with_actionable_hint_and_no_orphans(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "M", id="base", value=part)
    c = c.apply(sim_bake, "M", id="sim", offset=np.array([1.0, 2.0], dtype=np.float64))
    frozen = c.freeze("sim")
    kept_sha = frozen._step("sim").freeze  # noqa: SLF001
    assert isinstance(kept_sha, str)

    with pytest.raises(kata.Refused, match=r"frozen step\(s\) \['sim'\]; unfreeze.*include_frozen=True"):
        frozen.share("blocked", **toy.ABOUT)
    assert lib.versions("blocked") == []
    assert lib.versions("blocked/arrays") == []
    assert lib.versions(f"kept/{kept_sha}") == []

    with pytest.raises(kata.Refused, match="include_frozen must be a bool"):
        frozen.share("blocked", include_frozen="yes", **toy.ABOUT)  # type: ignore[arg-type]


def test_share_include_frozen_publishes_kept_asset_and_deduplicates_across_versions(tmp_path: Path) -> None:
    frozen, shared_v1, kept_sha = _build_frozen_preset(
        tmp_path, array_offset=True, warn="high stretch", note="baked 60 frames"
    )
    lib = frozen.library

    assert shared_v1.version == 1
    assert "kept" in shared_v1.content
    assert "arrays" in shared_v1.content
    assert list(shared_v1.content["kept"]) == [kept_sha]

    kept_ref = shared_v1.content["kept"][kept_sha]
    assert kept_ref["asset"] == f"kept/{kept_sha}"
    assert kept_ref["version"] == 1
    assert (f"kept/{kept_sha}", 1) in shared_v1.uses
    assert ("preset/arrays", 1) in shared_v1.uses

    kept_asset = lib.get(f"kept/{kept_sha}", 1)
    assert kept_asset.kind == "kept"
    assert kept_asset.form == "value"
    assert kept_asset.extra == {"warnings": ["high stretch"]}
    assert isinstance(kept_asset.content, kata.Data)
    plain = kept_asset.content.to_plain()
    assert plain["format"] == KEPT_FORMAT
    assert set(plain["outputs"]) == {"value"}
    assert plain["report"] == {"baked": True, "warnings": ["high stretch"]}

    revised = frozen.revise("after", delta=20.0)
    shared_v2 = revised.share(
        "preset",
        parameters={
            "lift": {"default": 0.0, "targets": [["shape", "delta"]]},
            "post": {"default": 20.0, "targets": [["after", "delta"]]},
        },
        include_frozen=True,
        extra={"release": "v2"},
        **toy.ABOUT,
    )
    assert shared_v2.version == 2
    assert shared_v2.extra == {"release": "v2"}
    assert shared_v2.content["kept"][kept_sha] == kept_ref
    assert lib.versions(f"kept/{kept_sha}") == [1]

    same_val = toy.points(3.0, 4.0)
    dup_char = (
        kata.Character(lib)
        .apply(load, "A", id="a", value=lib.get("part"))
        .apply(load, "B", id="b", value=lib.get("part"))
        .freeze("a", same_val)
        .freeze("b", same_val)
    )
    dup_sha = dup_char._step("a").freeze  # noqa: SLF001
    assert isinstance(dup_sha, str)
    dup_shared = dup_char.share("dup_frozen", include_frozen=True, **toy.ABOUT)
    assert list(dup_shared.content["kept"]) == [dup_sha]
    assert dup_shared.uses == ((f"kept/{dup_sha}", 1),)

    bad_store = Store(frozen.store.arrays, {kept_sha: Entry({"value": toy.points(99, 100)})})
    bad_char = kata.Character(lib, frozen.recipe, bad_store)
    with pytest.raises(kata.Refused, match=r"records kept digest.*hashes to"):
        bad_char.share("tampered_mem", include_frozen=True, **toy.ABOUT)
    assert lib.versions("tampered_mem") == []


def test_share_include_frozen_multi_output_all_value_kinds(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kata.StepWarning)
        c = kata.Character(lib).apply(load, "M", id="base", value=part)
        c = c.apply(multi_bake, {"mesh": "M", "rig": "S", "tex": "I", "meta": "D"}, id="bake", geometry="M")
    frozen = c.freeze("bake")
    shared = frozen.share("multi", include_frozen=True, **toy.ABOUT)

    toy.CALLS.clear()
    fresh_lib = toy.library(tmp_path)
    with pytest.warns(kata.StepWarning, match="u/bake: multi note"):
        used = kata.Character(fresh_lib).use(fresh_lib.get(shared.id, shared.version), id="u")
    assert toy.CALLS == []
    assert toy.xs(used["M"]) == [1.0, 2.0]
    assert isinstance(used["S"], kata.Skeleton)
    assert used["S"].names == ("root",)
    assert isinstance(used["I"], kata.Image)
    assert int(used["I"].pixels[0, 0, 0]) == 128
    assert isinstance(used["D"], kata.Data)
    assert used["D"].to_plain() == {"tag": "baked", "counts": [1, 2]}
    np.testing.assert_allclose(used["D"].arrays["weights"], [0.25, 0.75])
    assert used.report("u/bake") == {"warnings": ["multi note"], "frames": 60}


def test_cold_use_lazy_warnings_and_save_open_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, shared, kept_sha = _build_frozen_preset(tmp_path, warn="cloth tension", with_after=False)

    toy.CALLS.clear()
    fresh_lib = toy.library(tmp_path)
    with pytest.warns(kata.StepWarning, match="body/sim: cloth tension"):
        used = kata.Character(fresh_lib).use(fresh_lib.get(shared.id, shared.version), id="body")
    assert toy.CALLS == []
    assert used.store.kept == {}
    assert toy.xs(used["M"]) == [4.0, 14.0]
    assert used.report("body/sim") == {"baked": True, "warnings": ["cloth tension"]}
    assert used.warnings == ("body/sim: cloth tension",)

    saved_dir = tmp_path / "saved_char"
    save_rc = kata.save(used, saved_dir, cache="none")
    assert save_rc.created == ("M",)
    assert not (saved_dir / "kept").exists()
    assert not (saved_dir / "blobs").exists()

    # Checking the archive must not materialize any values.
    cold_lib = toy.library(tmp_path)
    loads: list[Path] = []
    real_load = core_value.load

    def tracking_load(file: Path) -> tuple[dict[str, core_value.Value], object]:
        loads.append(file)
        return real_load(file)

    monkeypatch.setattr(core_value, "load", tracking_load)
    reopened = kata.open(saved_dir, cold_lib)
    assert reopened.store.kept == {}
    assert reopened._evaluation.plan() == []  # noqa: SLF001
    assert reopened.warnings == ("body/sim: cloth tension",)
    assert loads == []

    assert toy.xs(reopened["M"]) == [4.0, 14.0]
    assert len(loads) == 1
    assert f"kept/{kept_sha}" in loads[0].as_posix()
    assert toy.xs(reopened["M"]) == [4.0, 14.0]
    assert len(loads) == 1

    moved = reopened.apply(toy.shift, "M", id="tweak", delta=1.5)
    diff_rc = kata.save(moved, saved_dir, cache="reachable")
    assert "M" in diff_rc.changed
    assert diff_rc.recomputed == ("tweak",)


def test_downstream_unfreeze_and_local_override_save_open_round_trip(tmp_path: Path) -> None:
    _, shared, kept_sha = _build_frozen_preset(tmp_path, array_offset=True, with_after=True)
    fresh_lib = toy.library(tmp_path)
    used = kata.Character(fresh_lib).use(fresh_lib.get(shared.id, shared.version), id="body")
    assert toy.xs(used["M"]) == [13.0, 25.0]

    toy.CALLS.clear()
    unfrozen = used.unfreeze("body/sim")
    assert "sim_bake" in toy.CALLS
    assert toy.xs(unfrozen["M"]) == [13.0, 25.0]

    lifted = unfrozen.revise("body", lift=5.0)
    assert toy.xs(lifted["M"]) == [18.0, 30.0]

    unfrozen_dir = tmp_path / "unfrozen_save"
    kata.save(lifted, unfrozen_dir, cache="none")
    assert not (unfrozen_dir / "kept").exists()
    reopened_unfrozen = kata.open(unfrozen_dir, toy.library(tmp_path))
    assert toy.xs(reopened_unfrozen["M"]) == [18.0, 30.0]

    override_val = toy.points(50.0, 60.0)
    overridden = used.freeze("body/sim", override_val)
    override_sha = overridden._step("body/sim").freeze  # noqa: SLF001
    assert isinstance(override_sha, str)
    assert override_sha != kept_sha
    assert toy.xs(overridden["M"]) == [60.0, 70.0]

    override_dir = tmp_path / "override_save"
    kata.save(overridden, override_dir, cache="none")
    kept_refs_on_disk = [p.stem for p in (override_dir / "kept").glob("*.ref")]
    assert kept_refs_on_disk == [override_sha]

    reopened_override = kata.open(override_dir, toy.library(tmp_path))
    assert toy.xs(reopened_override["M"]) == [60.0, 70.0]

    kata.gc(override_dir, include_kept=True, min_age_seconds=0.0, library=fresh_lib)
    assert toy.xs(kata.open(override_dir, toy.library(tmp_path))["M"]) == [60.0, 70.0]

    recomputed = reopened_override.unfreeze("body/sim")
    assert toy.xs(recomputed["M"]) == [13.0, 25.0]


def test_nested_share_with_frozen_shared_recipe_inherits_and_overrides_cleanly(tmp_path: Path) -> None:
    _, inner, sha1 = _build_frozen_preset(tmp_path, warn="inner warn", note="inner bake", with_after=False)
    lib = toy.library(tmp_path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kata.StepWarning)
        outer_char = kata.Character(lib).use(inner, id="in")
    outer_char = outer_char.apply(toy.shift, "M", id="finish", delta=5.0)

    with pytest.raises(kata.Refused, match=r"frozen step\(s\) \['in/sim'\]; unfreeze.*include_frozen=True"):
        outer_char.share("outer", **toy.ABOUT)

    outer_clean = outer_char.unfreeze("in/sim").share("outer_clean", **toy.ABOUT)
    assert "kept" not in outer_clean.content
    assert kata.spec(outer_clean)["frozen"] == []

    outer_both = outer_char.freeze("finish", note="outer bake")
    sha2 = outer_both._step("finish").freeze  # noqa: SLF001
    assert isinstance(sha2, str)
    outer_shared = outer_both.share(
        "outer_frozen",
        parameters={"lift": {"default": 0.0, "targets": [["in", "lift"]]}},
        include_frozen=True,
        **toy.ABOUT,
    )
    assert lib.versions(f"kept/{sha1}") == [1]
    assert lib.versions(f"kept/{sha2}") == [1]
    assert set(outer_shared.content["kept"]) == {sha1, sha2}
    assert kata.spec(outer_shared)["frozen"] == ["in/sim", "finish"]
    assert kata.spec(outer_shared)["frozen_notes"] == {"in/sim": "inner bake", "finish": "outer bake"}
    assert (f"kept/{sha1}", 1) in outer_shared.uses
    assert (f"kept/{sha2}", 1) in outer_shared.uses

    toy.CALLS.clear()
    fresh_lib = toy.library(tmp_path)
    used = kata.Character(fresh_lib).use(fresh_lib.get("outer_frozen"), id="top")
    assert toy.CALLS == []
    assert toy.xs(used["M"]) == [9.0, 19.0]

    nested_dir = tmp_path / "nested_save"
    kata.save(used, nested_dir, cache="none")
    assert not (nested_dir / "kept").exists()
    assert toy.xs(kata.open(nested_dir, toy.library(tmp_path))["M"]) == [9.0, 19.0]

    overridden_outer = outer_char.freeze("in/sim", toy.points(20.0, 30.0))
    sha3 = overridden_outer._step("in/sim").freeze  # noqa: SLF001
    assert isinstance(sha3, str)
    outer_override = overridden_outer.share("outer_override", include_frozen=True, **toy.ABOUT)
    assert list(outer_override.content["kept"]) == [sha3]
    used_override = kata.Character(toy.library(tmp_path)).use(
        toy.library(tmp_path).get("outer_override"),
        id="top",
    )
    assert toy.xs(used_override["M"]) == [25.0, 35.0]


def test_missing_or_corrupt_kept_asset_refused_even_with_warm_cache_0033(tmp_path: Path) -> None:
    _, shared, kept_sha = _build_frozen_preset(tmp_path, with_after=True)
    lib_root = tmp_path / "library"
    kept_dir = lib_root / "kept" / kept_sha / "1"

    # Build a character and warm store.cache for BOTH the downstream step and a spoofed frozen fingerprint key.
    warm_lib = toy.library(tmp_path)
    warm_char = kata.Character(warm_lib).use(warm_lib.get(shared.id, shared.version), id="body")
    _ = warm_char.values
    warm_cache = Store(cache=dict(warm_char.store.cache))
    warm_cache.cache[kept_sha] = Entry({"value": toy.points(999.0, 999.0)})

    stripped_content = {key: val for key, val in shared.content.items() if key != "kept"}
    stripped = warm_lib.add("stripped_kept", stripped_content, kind="recipe", **toy.ABOUT)
    with pytest.raises(kata.Refused, match=rf"freezes to {kept_sha!r}.*missing from its 'kept'"):
        kata.Character(toy.library(tmp_path), store=warm_cache).use(stripped, id="body")

    # The replacement is a valid Library asset with a different content digest.
    forged_data = pack_kept(Entry({"value": toy.points(77.0, 88.0)}))
    forged_asset = warm_lib.add("kept/forged", forged_data, kind="kept", **toy.ABOUT)
    forged_recipe = warm_lib.add(
        "forged_recipe",
        {**shared.content, "kept": {kept_sha: forged_asset.ref}},
        kind="recipe",
        **toy.ABOUT,
    )
    with pytest.raises(kata.Refused, match=rf"content digest.*expected {kept_sha!r}"):
        _ = kata.Character(toy.library(tmp_path), store=warm_cache).use(forged_recipe, id="body").values

    backup_dir = tmp_path / "kept_backup"
    shutil.copytree(kept_dir, backup_dir)

    _, direct_shared, direct_sha = _build_frozen_preset(tmp_path / "direct", with_after=False)
    direct_kept_npz = tmp_path / "direct" / "library" / "kept" / direct_sha / "1" / "content.npz"
    direct_char = kata.Character(toy.library(tmp_path / "direct")).use(direct_shared, id="body")
    direct_warm = Store(cache={direct_sha: Entry({"value": toy.points(1.0, 2.0)})})
    direct_kept_npz.write_bytes(b"not a valid npz archive")
    with pytest.raises(kata.Refused, match="corrupt or unreadable"):
        _ = kata.Character(toy.library(tmp_path / "direct"), direct_char.recipe, direct_warm).values

    (kept_dir / "content.npz").unlink()
    with pytest.raises(kata.Refused, match="missing its content file"):
        _ = kata.Character(toy.library(tmp_path), warm_char.recipe, warm_cache).values
    shutil.copyfile(backup_dir / "content.npz", kept_dir / "content.npz")

    meta_file = kept_dir / "asset.json"
    meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
    meta_data["sha256"] = "0" * 64
    meta_file.write_text(json.dumps(meta_data), encoding="utf-8")
    with pytest.raises(kata.Refused, match=rf"needs kept value {kept_sha}.*other content"):
        _ = kata.Character(toy.library(tmp_path), warm_char.recipe, warm_cache).values
    shutil.copyfile(backup_dir / "asset.json", meta_file)

    shutil.rmtree(lib_root / "kept" / kept_sha)
    with pytest.raises(kata.Refused, match=rf"needs kept value {kept_sha}.*lacks"):
        _ = kata.Character(toy.library(tmp_path), warm_char.recipe, warm_cache).values


def test_spec_reports_frozen_steps_and_notes(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    plain_shared = kata.Character(lib).apply(load, "M", id="base", value=part).share("plain", **toy.ABOUT)
    assert kata.spec(plain_shared)["frozen"] == []
    assert "frozen_notes" not in kata.spec(plain_shared)

    _, noted_shared, _ = _build_frozen_preset(tmp_path / "noted", note="baked 60 frames")
    noted_spec = kata.spec(noted_shared)
    assert noted_spec["frozen"] == ["sim"]
    assert noted_spec["frozen_notes"] == {"sim": "baked 60 frames"}

    _, unnoted_shared, _ = _build_frozen_preset(tmp_path / "unnoted", note=None)
    unnoted_spec = kata.spec(unnoted_shared)
    assert unnoted_spec["frozen"] == ["sim"]
    assert "frozen_notes" not in unnoted_spec

    noted_lib = toy.library(tmp_path / "noted")
    outer = kata.Character(noted_lib).use(noted_shared, id="in").share("outer", include_frozen=True, **toy.ABOUT)
    outer_spec = kata.spec("outer", library=noted_lib)
    assert outer_spec["frozen"] == ["in/sim"]
    assert outer_spec["frozen_notes"] == {"in/sim": "baked 60 frames"}
    assert kata.spec(outer, library=noted_lib) == outer_spec
    assert kata.spec(noted_lib.get("outer")) == outer_spec
    assert kata.spec(outer) == outer_spec


def test_shadowed_parameter_warnings_lifecycle(tmp_path: Path) -> None:
    _, shared, _ = _build_frozen_preset(tmp_path, with_after=True)
    lib = toy.library(tmp_path)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clean = kata.Character(lib).use(shared, id="body")
        clean_default = kata.Character(lib).use(shared, id="body", lift=0.0, post=15.0)
    assert clean.warnings == ()
    assert clean_default.warnings == ()
    assert toy.xs(clean_default["M"]) == [19.0, 29.0]

    with pytest.warns(
        kata.StepWarning,
        match=r"body: parameter 'lift' targets step 'body/shape'.*'body/sim'.*c\.unfreeze\('body/sim'\)",
    ):
        shadowed = kata.Character(lib).use(shared, id="body", lift=5.0)
    assert any(
        "body: parameter 'lift'" in line and "'body/shape'" in line and "c.unfreeze('body/sim')" in line
        for line in shadowed.warnings
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        after_unrelated = shadowed.apply(toy.shift, "M", id="extra", delta=1.0)
        after_post = shadowed.revise("body", post=20.0)
    assert any("parameter 'lift'" in line for line in after_unrelated.warnings)
    assert any("parameter 'lift'" in line for line in after_post.warnings)

    with pytest.warns(kata.StepWarning, match=r"body: parameter 'lift'.*c\.unfreeze\('body/sim'\)"):
        shadowed.revise("body", lift=9.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        unfrozen = shadowed.unfreeze("body/sim")
    assert unfrozen.warnings == ()
    assert toy.xs(unfrozen["M"]) == [19.0, 29.0]

    with pytest.warns(kata.StepWarning, match=r"body: parameter 'lift'.*'body/shape'.*'body/sim'"):
        refrozen = unfrozen.freeze("body/sim")
    assert any("parameter 'lift'" in line for line in refrozen.warnings)


def test_shadowed_use_changes(tmp_path: Path) -> None:
    _, shared, _ = _build_frozen_preset(tmp_path, with_after=True)
    lib = toy.library(tmp_path)
    clean = kata.Character(lib).use(shared, id="body")

    with pytest.warns(kata.StepWarning, match="body: change revising 'delta'.*body/shape.*body/sim"):
        changed_revise = clean.changed(
            clean.recipe.revise("body", changes=({"revise": "shape", "parameters": {"delta": 4.0}},))
        )
    assert len(changed_revise.warnings) == 1
    assert toy.xs(changed_revise.unfreeze("body/sim")["M"]) == [18, 28]

    extra_step = (
        kata.Character(lib)
        .apply(load, "M", id="tmp", value=lib.get("part"))
        .step(toy.shift, "M", id="added", delta=2.0)
    )
    added_json = Recipe(1, 1, (extra_step,)).to_json(include_source=False)["entries"][0]
    with pytest.warns(kata.StepWarning, match=r"body: change \(add\) targets step 'body/added'.*'body/sim'"):
        changed_add = clean.changed(clean.recipe.revise("body", changes=({"add": added_json, "after": "shape"},)))
    assert any("change (add)" in line for line in changed_add.warnings)

    replaced_json = {**added_json, "id": "shape"}
    with pytest.warns(kata.StepWarning, match=r"body: change \(replace\) targets step 'body/shape'.*'body/sim'"):
        changed_replace = clean.changed(
            clean.recipe.revise("body", changes=({"replace": "shape", "step": replaced_json},))
        )
    assert any("change (replace)" in line for line in changed_replace.warnings)


def test_only_a_frozen_dependency_warns_about_shadowing(tmp_path: Path) -> None:
    unfrozen_lib = toy.library(tmp_path / "downstream_freeze")
    uf_part = unfrozen_lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    uf_shared = (
        kata.Character(unfrozen_lib)
        .apply(load, "M", id="base", value=uf_part)
        .apply(toy.shift, "M", id="shape", delta=0.0)
        .share("uf", parameters={"lift": {"default": 0.0, "targets": [["shape", "delta"]]}}, **toy.ABOUT)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        overwritten = (
            kata.Character(unfrozen_lib).use(uf_shared, id="u", lift=3.0).apply(load, "M", id="clobber", value=uf_part)
        )
    assert overwritten.warnings == ()

    with pytest.warns(kata.StepWarning, match=r"u: parameter 'lift' targets step 'u/shape'.*'top_bake'"):
        top_frozen = (
            kata.Character(unfrozen_lib)
            .use(uf_shared, id="u", lift=3.0)
            .apply(sim_bake, "M", id="top_bake", offset=1.0)
            .freeze("top_bake")
        )
    assert any("c.unfreeze('top_bake')" in line for line in top_frozen.warnings)


def test_direct_frozen_parameter_warns(tmp_path: Path) -> None:
    direct_lib = toy.library(tmp_path / "direct_target")
    part = direct_lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    direct_c = kata.Character(direct_lib).apply(load, "M", id="base", value=part)
    direct_c = direct_c.apply(sim_bake, "M", id="sim", offset=1.0).freeze("sim")
    direct_shared = direct_c.share(
        "direct_frozen",
        parameters={"offset": {"default": 1.0, "targets": [["sim", "offset"]]}},
        include_frozen=True,
        **toy.ABOUT,
    )
    with pytest.warns(
        kata.StepWarning,
        match=r"u: parameter 'offset' targets frozen step 'u/sim'.*c\.unfreeze\('u/sim'\)",
    ):
        direct_used = kata.Character(direct_lib).use(direct_shared, id="u", offset=5.0)
    assert any("targets frozen step 'u/sim'" in line for line in direct_used.warnings)


def test_unfrozen_branch_keeps_a_parameter_effective(tmp_path: Path) -> None:
    branch_lib = toy.library(tmp_path / "branched")
    bpart = branch_lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    bc = kata.Character(branch_lib).apply(load, "M", id="base", value=bpart)
    bc = bc.apply(toy.shift, "M", id="shape", delta=0.0)
    bc = bc.apply(toy.shift, "SIDE", id="side", geometry=kata.At("M", "shape"), delta=1.0)
    bc = bc.apply(sim_bake, "M", id="sim", offset=2.0).freeze("sim")
    branched_shared = bc.share(
        "branched",
        parameters={"lift": {"default": 0.0, "targets": [["shape", "delta"]]}},
        include_frozen=True,
        **toy.ABOUT,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        branched_used = kata.Character(branch_lib).use(branched_shared, id="b", lift=5.0)
    assert branched_used.warnings == ()
    assert toy.xs(branched_used["SIDE"]) == [7.0, 8.0]


def test_forwarded_parameter_warns_with_full_path(tmp_path: Path) -> None:
    frozen, shared, _ = _build_frozen_preset(tmp_path)
    lib = frozen.library
    outer_shared = (
        kata.Character(lib)
        .use(shared, id="in")
        .share(
            "outer_param",
            parameters={"outer_lift": {"default": 0.0, "targets": [["in", "lift"]]}},
            include_frozen=True,
            **toy.ABOUT,
        )
    )
    with pytest.warns(
        kata.StepWarning,
        match=r"top: parameter 'outer_lift' targets step 'top/in/shape'.*'top/in/sim'.*c\.unfreeze\('top/in/sim'\)",
    ):
        nested_shadowed = kata.Character(lib).use(outer_shared, id="top", outer_lift=3.0)
    assert any("top/in/sim" in line for line in nested_shadowed.warnings)


@pytest.mark.parametrize("cache", ["reachable", "none"])
@pytest.mark.parametrize("valid_archive", [False, True])
def test_corrupt_shared_freeze_behind_cached_writer(
    tmp_path: Path, cache: Literal["reachable", "none"], *, valid_archive: bool
) -> None:
    frozen, preset, sha = _build_frozen_preset(tmp_path)
    used = kata.Character(frozen.library, cache=False).use(preset, id="in")
    assert toy.xs(used["M"]) == [14.0, 24.0]
    saved = tmp_path / "saved"
    kata.save(used, saved, cache=cache)
    archive = tmp_path / "library" / "kept" / sha / "1" / "content.npz"
    if valid_archive:
        core_value.save(archive, {"": pack_kept(Entry({"value": toy.points(-1, -2)}))})
    else:
        archive.write_bytes(b"bad")
    with pytest.raises(kata.Refused, match="corrupt"):
        _ = kata.open(saved, toy.library(tmp_path), cache=False)["M"]
    with pytest.raises(kata.Refused, match="corrupt"):
        _ = kata.Character(frozen.library, used.recipe, used.store).values


@pytest.mark.parametrize("field", ["warnings", "kind", "uses"])
def test_cold_open_refuses_tampered_companion_metadata(tmp_path: Path, field: str) -> None:
    frozen, preset, sha = _build_frozen_preset(tmp_path, with_after=False, warn="real")
    with pytest.warns(kata.StepWarning, match="real"):
        used = kata.Character(frozen.library).use(preset, id="u")
    saved = tmp_path / "saved"
    kata.save(used, saved, cache="none")
    path = tmp_path / "library" / "kept" / sha / "1" / "asset.json"
    meta = json.loads(path.read_text())
    if field == "warnings":
        meta["extra"]["warnings"] = ["invented"]
    elif field == "kind":
        meta["kind"] = "mesh"
    else:
        del meta["uses"]
    path.write_text(json.dumps(meta))
    with pytest.raises(kata.Refused, match="kept"):
        _ = kata.open(saved, toy.library(tmp_path), cache=False).warnings


@pytest.mark.parametrize("override", [False, True])
def test_local_freeze_with_shared_digest_survives_removal(tmp_path: Path, *, override: bool) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    base = kata.Character(lib, cache=False).apply(load, "M", id="src", value=part)
    preset = base.freeze("src").share("preset", include_frozen=True, **toy.ABOUT)
    used = kata.Character(lib, cache=False).use(preset, id="in")
    if override:
        plain = base.share("plain", **toy.ABOUT)
        both = used.use(plain, id="second", prefix="local").freeze("second/src")
        slot = "local/M"
    else:
        both = used.apply(load, "L", id="local", value=part).freeze("local")
        slot = "L"
    sha = both.steps[0].freeze
    assert sha
    assert sha == both.steps[1].freeze
    with pytest.raises(kata.Refused, match="second/src" if override else "local"):
        _ = kata.Character(lib, both.recipe, cache=False).values
    saved = tmp_path / "saved"
    kata.save(both, saved, cache="none")
    again = kata.open(saved, toy.library(tmp_path), cache=False)
    local = again.remove("in")
    assert toy.xs(local[slot]) == [1, 2]
    assert kata.save(local, saved, cache="none").removed == ("M",)
    assert toy.xs(kata.open(saved, toy.library(tmp_path), cache=False)[slot]) == [1, 2]


def test_reshared_use_warns_for_stored_edits_and_only_once_for_forwarding(tmp_path: Path) -> None:
    frozen, preset, _ = _build_frozen_preset(tmp_path)
    lib = frozen.library
    with pytest.warns(kata.StepWarning, match="in/sim"):
        inner = kata.Character(lib).use(preset, id="in", lift=5.0)
    wrapped = inner.share("wrapped", include_frozen=True, **toy.ABOUT)
    with pytest.warns(kata.StepWarning, match=r"top/in: parameter 'lift'.*'top/in/shape'.*'top/in/sim'"):
        top = kata.Character(lib).use(wrapped, id="top")
    assert len(top.warnings) == 1
    assert toy.xs(top["M"]) == [14, 24]
    unfrozen = top.unfreeze("top/in/sim")
    assert unfrozen.warnings == ()
    assert toy.xs(unfrozen["M"]) == [19, 29]

    forwarded = inner.share(
        "forwarded",
        parameters={"height": {"default": 0.0, "targets": [["in", "lift"]]}},
        include_frozen=True,
        **toy.ABOUT,
    )
    assert kata.Character(lib).use(forwarded, id="top").warnings == ()
    with pytest.warns(kata.StepWarning, match="top: parameter 'height'"):
        changed = kata.Character(lib).use(forwarded, id="top", height=7.0)
    assert len(changed.warnings) == 1
    assert toy.xs(changed.unfreeze("top/in/sim")["M"]) == [21, 31]


def test_reshared_use_warns_for_nested_changes(tmp_path: Path) -> None:
    frozen, preset, _ = _build_frozen_preset(tmp_path)
    lib = frozen.library
    inner = kata.Character(lib).use(preset, id="in")
    with pytest.warns(kata.StepWarning, match="change revising 'offset'"):
        changed = inner.changed(inner.recipe.revise("in", changes=({"revise": "sim", "parameters": {"offset": 8.0}},)))
    wrapped = changed.share("wrapped", include_frozen=True, **toy.ABOUT)
    with pytest.warns(kata.StepWarning, match=r"top/in: change revising 'offset'.*'top/in/sim'"):
        top = kata.Character(lib).use(wrapped, id="top")
    assert len(top.warnings) == 1
    assert toy.xs(top.unfreeze("top/in/sim")["M"]) == [19, 29]


def test_frozen_share_and_save_work_under_deep_paths(tmp_path: Path) -> None:
    deep = tmp_path / ("a" * 70) / ("b" * 70) / ("c" * 70)
    try:
        lib = toy.library(deep / "library")
        part = lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
        char = kata.Character(lib, cache=deep / "cache").apply(load, "M", id="base", value=part)
        char = char.apply(sim_bake, "M", id="sim", offset=1.0).freeze("sim")
        shared = char.share("deep_frozen", include_frozen=True, **toy.ABOUT)
        saved = deep / "saved_character"
        kata.save(kata.Character(lib, cache=deep / "cache").use(shared, id="u"), saved)
        reopened = kata.open(saved, toy.library(deep / "library"), cache=False)
        assert toy.xs(reopened["M"]) == [2.0, 3.0]
        assert kata.gc(saved, library=lib)["removed_blobs"] == 0
    finally:
        shutil.rmtree(core_value.fs_path(deep), ignore_errors=True)
