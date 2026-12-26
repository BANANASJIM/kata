"""Step & Use source-line provenance and published algorithm helper-import guard."""

from __future__ import annotations

import importlib.util
import json
import runpy
import sys
import warnings
from typing import TYPE_CHECKING, Any

import pytest

import kata
from kata.algorithms.source import load
from kata.core.recipe import Recipe, Step, Use
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType


@kata.algorithm.register(id="toy.prov_warn")
def prov_warn(geometry: kata.Geometry, *, msg: str = "check") -> tuple[kata.Geometry, dict[str, Any]]:
    toy.CALLS.append("prov_warn")
    return geometry, {"warnings": [msg] if msg else []}


def _exec_script(script_path: Path, lib: kata.Library, *, store: kata.core.store.Store | None = None) -> kata.Character:
    ns: dict[str, Any] = {"__name__": "__main__", "lib": lib, "store": store}
    code = compile(script_path.read_text(encoding="utf-8"), str(script_path), "exec")
    exec(code, ns)  # noqa: S102
    result = ns["character"]
    assert isinstance(result, kata.Character)
    return result


def test_step_and_use_source_serialization_and_share_stripping(tmp_path: Path) -> None:
    s_empty = Step(id="a", algorithm="load", sha256="1" * 64, writes={"value": "A"})
    s_src = Step(
        id="b",
        algorithm="toy.shift",
        sha256="2" * 64,
        writes={"value": "A"},
        note=0,
        source=("scripts/build.py:12", "scripts/main.py:4"),
    )
    u_empty = Use(id="u0", recipe="shared/x", sha256="3" * 64)
    u_src = Use(
        id="u1",
        recipe="shared/y",
        sha256="4" * 64,
        changes=(
            {
                "add": {
                    "id": "extra",
                    "recipe": "shared/z",
                    "source": ["local.py:9"],
                    "parameters": {"source": "keep-param"},
                    "changes": [
                        {
                            "replace": "leaf",
                            "step": {
                                "id": "leaf",
                                "algorithm": "op",
                                "writes": {"v": "X"},
                                "parameters": {"source": "keep-inner"},
                                "source": ["deep.py:3"],
                            },
                        }
                    ],
                }
            },
        ),
        source=("scripts/build.py:20",),
    )
    recipe = Recipe(attributes=1, protocol=1, entries=(s_empty, s_src, u_empty, u_src))

    full = recipe.to_json()
    assert "source" not in full["entries"][0]
    assert full["entries"][1]["source"] == ["scripts/build.py:12", "scripts/main.py:4"]
    assert full["entries"][1]["note"] == 0
    assert "source" not in full["entries"][2]
    assert full["entries"][3]["source"] == ["scripts/build.py:20"]

    reloaded = Recipe.from_json(full)
    assert reloaded == recipe
    assert reloaded.entries[0].source == ()
    assert reloaded.entries[1].source == ("scripts/build.py:12", "scripts/main.py:4")
    assert reloaded.entries[1].note == 0  # type: ignore[union-attr]
    assert reloaded.entries[3].source == ("scripts/build.py:20",)

    stripped = recipe.to_json(include_source=False)
    for item in stripped["entries"]:
        assert "source" not in item
    nested_add = stripped["entries"][3]["changes"][0]["add"]
    assert "source" not in nested_add
    assert nested_add["parameters"] == {"source": "keep-param"}
    nested_leaf = nested_add["changes"][0]["step"]
    assert "source" not in nested_leaf
    assert nested_leaf["parameters"] == {"source": "keep-inner"}
    # Stripping must not mutate the original Use.changes entry.
    assert u_src.changes[0]["add"]["source"] == ("local.py:9",)
    assert u_src.changes[0]["add"]["changes"][0]["step"]["source"] == ("deep.py:3",)

    # Scalar string in JSON `"source"` wraps as 1-tuple (never character-iterated); non-list/non-str is refused.
    scalar_loaded = Recipe.from_json(
        {
            "attributes": 1,
            "protocol": 1,
            "entries": [{"id": "s", "algorithm": "op", "writes": {"v": "A"}, "source": "build.py:10"}],
        }
    )
    assert scalar_loaded.entries[0].source == ("build.py:10",)
    with pytest.raises(kata.Refused, match="'source' must be a list of strings"):
        Recipe.from_json(
            {
                "attributes": 1,
                "protocol": 1,
                "entries": [{"id": "s", "algorithm": "op", "writes": {"v": "A"}, "source": 123}],
            }
        )

    # Character.share() strips local source paths so shared recipes keep identical sha256 across call sites.
    lib_a = toy.library(tmp_path / "a")
    lib_b = toy.library(tmp_path / "b")
    pts = toy.points(1, 2)
    a_asset = lib_a.add("p", pts, kind="geometry", **toy.ABOUT)
    b_asset = lib_b.add("p", pts, kind="geometry", **toy.ABOUT)

    script_a = tmp_path / "script_a.py"
    script_a.write_text(
        "import kata\n"
        "from kata.algorithms.source import load\n"
        "from tests.core import toy\n"
        f"character = kata.Character(lib).apply(load, 'M', id='m', value=lib.get('p', {a_asset.version}))\n"
        "character = character.apply(toy.shift, 'M', id='s', delta=1.0, note='keep-me')\n",
        encoding="utf-8",
    )
    script_b = tmp_path / "script_b.py"
    script_b.write_text(
        "\n\n\n\n\n"
        "import kata\n"
        "from kata.algorithms.source import load\n"
        "from tests.core import toy\n"
        f"character = kata.Character(lib).apply(load, 'M', id='m', value=lib.get('p', {b_asset.version}))\n"
        "character = character.apply(toy.shift, 'M', id='s', delta=1.0, note='keep-me')\n",
        encoding="utf-8",
    )
    char_a = _exec_script(script_a, lib_a)
    char_b = _exec_script(script_b, lib_b)
    assert char_a.sources["s"] != char_b.sources["s"]

    shared_a = char_a.share("shared/piece", **toy.ABOUT)
    shared_b = char_b.share("shared/piece", **toy.ABOUT)
    assert shared_a.sha256 == shared_b.sha256
    for entry in shared_a.content["entries"]:
        assert "source" not in entry
    assert shared_a.content["entries"][1]["note"] == "keep-me"


def test_caller_capture_step_apply_apply_steps_use_revise_and_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(0, 1), kind="geometry", **toy.ABOUT)

    workdir = tmp_path / "workdir"
    (workdir / "scripts").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(workdir)

    # Nested 4-level user helper script outside cwd -> capped at 3 frames using basename:lineno.
    script = outside / "nested_build.py"
    script.write_text(
        "import kata\n"
        "from kata.algorithms.source import load\n"
        "from tests.core import toy\n"
        "def lvl4(c, a): return c.apply(toy.shift, 'M', id='deep', delta=1.0)\n"
        "def lvl3(c, a): return lvl4(c, a)\n"
        "def lvl2(c, a): return lvl3(c, a)\n"
        "def lvl1(c, a): return lvl2(c, a)\n"
        "p = lib.get('part')\n"
        "c = kata.Character(lib)\n"
        "prebuilt = c.step(load, 'M', id='pre', value=p)\n"
        "c = c.apply_steps([prebuilt, (toy.shift, 'M', {'id': 'tup', 'delta': 2.0})])\n"
        "character = lvl1(c, p)\n",
        encoding="utf-8",
    )
    c = _exec_script(script, lib)

    # Pre-built Step keeps its own `step()` line (line 10); tuple spec gets `apply_steps()` line (line 11).
    assert c.sources["pre"][0] == "nested_build.py:10"
    assert c.sources["tup"][0] == "nested_build.py:11"

    # Deep helper captures at most 3 innermost user frames, skipping kata/stdlib/pytest internals.
    assert c.sources["deep"] == ("nested_build.py:4", "nested_build.py:5", "nested_build.py:6")

    # Script under cwd uses relative POSIX path; module names starting with "pytest_" are NOT falsely skipped.
    rel_script = workdir / "scripts" / "pytest_build.py"
    rel_script.write_text(
        "from tests.core import toy\ncharacter = base.apply(toy.shift, 'M', id='here', delta=0.5)\n",
        encoding="utf-8",
    )
    rel_ns: dict[str, Any] = {"__name__": "pytest_build", "base": c}
    exec(compile(rel_script.read_text(encoding="utf-8"), str(rel_script), "exec"), rel_ns)  # noqa: S102
    local = rel_ns["character"]
    assert isinstance(local, kata.Character)
    assert local.sources["here"][0] == "scripts/pytest_build.py:2"

    # revise / freeze / unfreeze / move preserve the original source.
    revised = local.revise("here", delta=1.5)
    assert revised.sources["here"] == local.sources["here"]
    frozen = revised.freeze("here", note="manual")
    assert frozen.sources["here"] == local.sources["here"]
    assert frozen.recipe.get("here").note == "manual"  # type: ignore[union-attr]
    assert frozen.unfreeze("here").sources["here"] == local.sources["here"]

    # Expanded steps inside a Use (and nested Use) inherit the Use's source when they have none.
    inner = kata.Character(lib).apply(load, "S", id="src", value=part).apply(toy.shift, "S", id="nudge", delta=1.0)
    shared_leaf = inner.share("leaf", **toy.ABOUT)
    kata.Character(lib).use(shared_leaf, id="mid").share("wrap", **toy.ABOUT)

    use_script = outside / "use_caller.py"
    use_script.write_text(
        "import kata\ncharacter = kata.Character(lib).use(lib.get('wrap'), id='top', prefix='p')\n",
        encoding="utf-8",
    )
    used = _exec_script(use_script, lib)
    assert used.sources["top/mid/src"][0] == "use_caller.py:2"
    assert used.sources["top/mid/nudge"][0] == "use_caller.py:2"

    # Save/open round-trips recipe.json with `"source"` intact.
    save_dir = tmp_path / "saved"
    kata.save(used, save_dir)
    raw_recipe = json.loads((save_dir / "recipe.json").read_text(encoding="utf-8"))
    assert raw_recipe["entries"][0]["source"][0] == "use_caller.py:2"
    reopened = kata.open(save_dir, lib)
    assert reopened.sources["top/mid/src"][0] == "use_caller.py:2"


def test_moving_lines_zero_fingerprint_invalidation_and_warning_stability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = toy.library(tmp_path)
    lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    shared_store = kata.core.store.Store()
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    body = (
        "import warnings\n"
        "import kata\n"
        "from kata.algorithms.source import load\n"
        "from tests.core import toy\n"
        "from tests.core.test_provenance import prov_warn\n"
        "with warnings.catch_warnings():\n"
        "    warnings.simplefilter('ignore', kata.StepWarning)\n"
        "    c = kata.Character(lib, store=store).apply(load, 'M', id='load_m', value=lib.get('part'))\n"
        "    c = c.apply(prov_warn, 'M', id='check', msg='seam gap')\n"
        "    character = c.apply(toy.shift, 'M', id='move', delta=1.0)\n"
    )
    script = tmp_path / "build_shift.py"
    script.write_text(body, encoding="utf-8")

    toy.CALLS.clear()
    run1 = _exec_script(script, lib, store=shared_store)
    assert toy.CALLS == ["prov_warn", "shift"]
    assert run1.sources["check"][0] == "build_shift.py:9"

    # Shift all lines down by 10 blank lines and re-execute using the same store.
    script.write_text("\n" * 10 + body, encoding="utf-8")
    toy.CALLS.clear()
    run2 = _exec_script(script, lib, store=shared_store)
    assert toy.CALLS == []  # 0 recomputations!
    assert run2.sources["check"][0] == "build_shift.py:19"

    for step_id in ("load_m", "check", "move"):
        assert run1._evaluation.fingerprint(step_id) == run2._evaluation.fingerprint(step_id)  # noqa: SLF001

    # Canonical warning strings contain no line numbers, so shifting lines creates zero warning diffs.
    assert run1.warnings == ("check: seam gap",)
    assert run2.warnings == ("check: seam gap",)
    diff = kata.compare(run1, run2)
    assert diff.warnings == ()
    assert diff.warnings_added == ()
    assert diff.warnings_removed == ()
    assert diff.changed == {}


def test_provenance_in_failed_refused_receipt_step_warning_and_to_dot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = toy.library(tmp_path)
    lib.add("part", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    # 1. Failed message format: `step 'foo' (file:line, alg version 1) raised ...`
    fail_script = tmp_path / "fail_script.py"
    fail_script.write_text(
        "import kata\n"
        "from kata.algorithms.source import load\n"
        "from tests.core import toy\n"
        "c = kata.Character(lib).apply(load, 'M', id='load_m', value=lib.get('part'))\n"
        "character = c.apply(toy.scale, 'M', id='bad_scale', factor='two')\n",
        encoding="utf-8",
    )
    with pytest.raises(kata.Failed, match=r"step 'bad_scale' \(fail_script\.py:5, toy\.scale version 1\) raised"):
        _exec_script(fail_script, lib)

    # 2. Step-referencing Refused messages carry (file:line).
    bad_slot_script = tmp_path / "refused_script.py"
    bad_slot_script.write_text(
        "import kata\n"
        "from tests.core import toy\n"
        "character = kata.Character(lib).apply(\n"
        "    toy.bind, 'bind/x', id='bad_bind', driven='missing', support='missing'\n"
        ")\n",
        encoding="utf-8",
    )
    with pytest.raises(kata.Refused, match=r"step 'bad_bind'.*refused_script\.py:3"):
        _exec_script(bad_slot_script, lib)

    # 3. Receipt.__repr__ and StepWarning display (file:line) while keeping canonical Receipt fields clean.
    warn_script = tmp_path / "warn_script.py"
    warn_script.write_text(
        "import kata\n"
        "from kata.algorithms.source import load\n"
        "from tests.core.test_provenance import prov_warn\n"
        "c = kata.Character(lib).apply(load, 'M', id='load_m', value=lib.get('part'))\n"
        "character = c.apply(prov_warn, 'M', id='check', msg='folded edge')\n",
        encoding="utf-8",
    )
    with pytest.warns(kata.StepWarning, match=r"new: check: folded edge \(warn_script\.py:5\)"):
        warned = _exec_script(warn_script, lib)

    assert warned.receipt.warnings == ("check: folded edge",)
    assert warned.receipt.warnings_added == ("check: folded edge",)
    text = repr(warned.receipt)
    assert "new: check: folded edge (warn_script.py:5)" in text
    assert "recomputed: 1 step: check (warn_script.py:5)" in text

    # 4. Character.to_dot() includes line info in node labels.
    dot = warned.to_dot()
    assert "warn_script.py:4" in dot
    assert "warn_script.py:5" in dot


def test_publish_warns_on_local_helper_imports_and_stays_silent_for_self_contained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = toy.library(tmp_path)

    def _load_mod(path: Path, mod_name: str) -> ModuleType:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # Self-contained algorithm using stdlib, numpy (site-packages), kata, and TYPE_CHECKING-only import -> NO warning.
    clean_file = tmp_path / "clean_op.py"
    clean_file.write_text(
        "from __future__ import annotations\n"
        "import math\n"
        "from typing import TYPE_CHECKING\n"
        "import numpy as np\n"
        "from kata.core.value import Geometry\n"
        "if TYPE_CHECKING:\n"
        "    import nonexistent_type_only_helper\n"
        "def clean_op(geometry: Geometry) -> Geometry:\n"
        "    _ = (math.pi, np.zeros(1))\n"
        "    return geometry\n",
        encoding="utf-8",
    )
    clean_mod = _load_mod(clean_file, "clean_op")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kata.algorithm.publish(lib, clean_mod.clean_op, id="agent/clean", **toy.ABOUT)

    # Sibling local helper import -> emits UserWarning mentioning helper and sha256.
    (tmp_path / "local_helper.py").write_text("FACTOR = 2.0\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    helper_caller = tmp_path / "uses_helper.py"
    helper_caller.write_text(
        "import local_helper\n"
        "from kata.core.value import Geometry\n"
        "def helper_op(geometry: Geometry) -> Geometry:\n"
        "    return geometry.replace(point={'position': geometry.point['position'] * local_helper.FACTOR})\n",
        encoding="utf-8",
    )
    helper_mod = _load_mod(helper_caller, "uses_helper")
    with pytest.warns(UserWarning, match=r"local_helper.*sha256"):
        kata.algorithm.publish(lib, helper_mod.helper_op, id="agent/helper_op", **toy.ABOUT)

    # Relative import inside a local package -> emits UserWarning.
    pkg = tmp_path / "my_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "util.py").write_text("BIAS = 1.0\n", encoding="utf-8")
    rel_file = pkg / "rel_op.py"
    rel_file.write_text(
        "from kata.core.value import Geometry\n"
        "def rel_op(geometry: Geometry) -> Geometry:\n"
        "    from . import util\n"
        "    return geometry.replace(point={'position': geometry.point['position'] + [util.BIAS, 0, 0]})\n",
        encoding="utf-8",
    )
    rel_mod = importlib.import_module("my_pkg.rel_op")
    try:
        with pytest.warns(UserWarning, match=r"imports local module\(s\) \..*sha256"):
            kata.algorithm.publish(lib, rel_mod.rel_op, id="agent/rel_op", **toy.ABOUT)
    finally:
        sys.modules.pop("my_pkg.rel_op", None)
        sys.modules.pop("my_pkg.util", None)
        sys.modules.pop("my_pkg", None)


def test_published_algorithm_can_report_derived_point_origins(tmp_path: Path) -> None:
    path = tmp_path / "renumber.py"
    path.write_text(
        "from kata.core.value import Geometry\n"
        "def renumber(geometry: Geometry) -> Geometry:\n"
        "    return geometry.replace(point={'id': geometry.point['id'] + 100})\n"
        "def origins(arguments, report, rows):\n"
        "    return {'geometry': {pid - 100 for pid in rows.values()}}\n",
        encoding="utf-8",
    )
    lib = toy.library(tmp_path)
    module = runpy.run_path(str(path))
    renumber = kata.algorithm.publish(
        lib, module["renumber"], id="agent/renumber", point_sources=module["origins"], **toy.ABOUT
    )
    part = lib.add("src", toy.points(1, 2), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "in", value=part)
    c = c.apply(toy.shift, "in", id="edit", delta=[0, 1]).apply(renumber, "out", geometry="in", id="renumber")
    kata.save(c, tmp_path / "saved")
    for seen in (c, kata.open(tmp_path / "saved", lib)):
        assert seen.trace("out", [100]) == ["load", "renumber"]
        assert seen.trace("out", [101]) == ["load", "edit", "renumber"]


def test_published_source_mapper_is_part_of_asset_identity(tmp_path: Path) -> None:
    path = tmp_path / "join.py"
    path.write_text(
        "from kata.core.value import Geometry\n"
        "def join(left: Geometry, right: Geometry) -> Geometry:\n"
        "    return left.replace(point={'id': left.point['id'] + 100})\n"
        "def from_left(args, report, rows): return {'left': {i-100 for i in rows.values()}}\n"
        "def from_right(args, report, rows): return {'right': {i-100 for i in rows.values()}}\n"
        "not_callable = 42\n",
        encoding="utf-8",
    )
    module = runpy.run_path(str(path))
    a, b = toy.library(tmp_path / "a"), toy.library(tmp_path / "b")
    for lib, name in ((a, "from_left"), (b, "from_right")):
        kata.algorithm.publish(lib, module["join"], id="join", point_sources=module[name], **toy.ABOUT)
    assert a.get("join").sha256 != b.get("join").sha256
    assert b.lacking(a.get("join").ref)
    file = a.roots[0] / "join/1/asset.json"
    meta = json.loads(file.read_text())
    meta["extra"]["point_sources"] = "from_right"
    file.write_text(json.dumps(meta))
    with pytest.raises(kata.Refused, match="sha256"):
        a.get("join")
    for bad in ("missing", "not_callable"):
        asset = b.add(
            "bad", path.read_text(), kind="algorithm", extra={"entry": "join", "point_sources": bad}, **toy.ABOUT
        )
        with pytest.raises(ValueError, match="point_sources"):
            kata.algorithm.from_asset(asset)
    with pytest.raises(ValueError, match="point_sources"):
        kata.algorithm.publish(b, module["join"], id="invalid", point_sources=lambda *_: {}, **toy.ABOUT)
    assert not b.versions("invalid")
    invalid: list[object] = [[], False, None, ""]
    for wrong in invalid:
        with pytest.raises(kata.Refused, match="point_sources"):
            b.add(
                "invalid",
                path.read_text(),
                kind="algorithm",
                extra={"entry": "join", "point_sources": wrong},
                **toy.ABOUT,
            )
