"""Published code must replay without the author's directory or import state."""

from __future__ import annotations

import runpy
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import kata
from tests.core import toy


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        pytest.skip("Creating file symlinks needs Windows Developer Mode or the symlink privilege (WinError 1314)")


@pytest.fixture
def entry(tmp_path: Path) -> dict[str, Any]:
    source = tmp_path / "src"
    source.mkdir()
    script = source / "step.py"
    script.write_text(
        "from kata import Data\n"
        "def read():\n"
        "    import helper\n"
        "    from . import offset\n"
        "    return Data(helper.read() + offset.VALUE)\n"
    )
    (source / "helper.py").write_text("from .offset import VALUE\ndef read(): return VALUE\n")
    (source / "offset.py").write_text("VALUE = 2\n")
    return runpy.run_path(str(script))


def test_publish_reopens_isolated_versions(
    tmp_path: Path, entry: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "lib"
    lib = kata.Library(root)
    source = tmp_path / "src"
    offset = source / "offset.py"
    other = kata.Library(tmp_path / "other")
    shadow = ModuleType("helper")
    monkeypatch.setitem(sys.modules, "helper", shadow)
    modules: list[str | Path] = ["helper.py", offset]
    first = kata.algorithm.publish(lib, entry["read"], id="read", modules=modules, **toy.ABOUT)
    same = kata.algorithm.publish(lib, entry["read"], id="read", modules=modules[::-1], **toy.ABOUT)
    assert first.version == same.version == 1
    offset.write_text("VALUE = 5\n")
    second = kata.algorithm.publish(lib, entry["read"], id="read", modules=modules, **toy.ABOUT)
    separate = kata.algorithm.publish(other, entry["read"], id="read", modules=modules[::-1], **toy.ABOUT)
    assert second.version == 2
    assert separate.version == 1
    assert lib.get("read", 1).sha256 != lib.get("read", 2).sha256 == other.get("read").sha256
    shutil.rmtree(source)
    assert [op().value for op in (second, first, separate, first)] == [10, 4, 10, 4]
    char = kata.Character(lib).apply(first, "a", id="one").apply(second, "b", id="two")
    kata.save(char, tmp_path / "saved", cache="none")
    reopened = kata.open(tmp_path / "saved", kata.Library(root), cache=None)
    a, b = reopened["a"], reopened["b"]
    assert isinstance(a, kata.Data)
    assert isinstance(b, kata.Data)
    assert (a.value, b.value) == (4, 10)
    assert sys.modules["helper"] is shadow
    assert "offset" not in sys.modules
    script = (
        "import kata, sys; c = kata.open('saved', kata.Library('lib'), cache=False); "
        "print(c['a'].value, c['b'].value, 'helper' in sys.modules, 'offset' in sys.modules)"
    )
    cold = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, check=True)  # noqa: S603
    assert cold.stdout.strip() == "4 10 False False"


@pytest.mark.parametrize("change", ["edit", "delete", "rename", "add", "link"])
def test_published_helper_tampering_is_refused_even_with_cache(
    tmp_path: Path, entry: dict[str, Any], change: str
) -> None:
    lib = kata.Library(tmp_path / "lib")
    op = kata.algorithm.publish(lib, entry["read"], id="read", modules=["helper.py", "offset.py"], **toy.ABOUT)
    char = kata.Character(lib).apply(op, "out")
    kata.save(char, tmp_path / "saved")
    file = lib.roots[0] / "read/1/offset.py"
    if change == "edit":
        file.write_text("VALUE = 3\n")
    elif change == "delete":
        file.unlink()
    elif change == "rename":
        file.rename(file.with_name("other.py"))
    elif change == "add":
        file.with_name("other.py").write_text("")
    else:
        file.unlink()
        _symlink(file, tmp_path / "src/offset.py")
    with pytest.raises(kata.Refused, match=r"sha256|symlink"):
        lib.get("read")
    with pytest.raises(kata.Refused, match=r"sha256|symlink"):
        kata.open(tmp_path / "saved", lib)


@pytest.mark.parametrize(
    "modules",
    [
        ["../outside.py"],
        ["../src/offset.py"],
        ["missing.py"],
        ["step.py"],
        ["helper.py", "helper.py"],
        ["bad-name.py"],
        ["__init__.py"],
        ["class.py"],
        ["notes.txt"],
        ["link.py"],
        ["nested/file.py"],
    ],
)
def test_publish_rejects_invalid_modules(tmp_path: Path, entry: dict[str, Any], modules: list[str]) -> None:
    lib = kata.Library(tmp_path / "lib")
    source = tmp_path / "src"
    outside = tmp_path / "outside.py"
    outside.touch()
    if "link.py" in modules:
        _symlink(source / "link.py", outside)
    (source / "nested").mkdir()
    for file in ("bad-name.py", "__init__.py", "class.py", "notes.txt", "nested/file.py"):
        (source / file).touch()
    for invalid in (modules, [outside]):
        with pytest.raises(ValueError, match="module"):
            kata.algorithm.publish(lib, entry["read"], id="read", modules=invalid, **toy.ABOUT)
    assert not lib.versions("read")


def test_cached_algorithm_cannot_hide_changed_metadata(tmp_path: Path, entry: dict[str, Any]) -> None:
    lib = kata.Library(tmp_path / "lib")
    kata.algorithm.publish(lib, entry["read"], id="read", modules=["helper.py", "offset.py"], **toy.ABOUT)
    asset = lib.get("read")
    altered = replace(asset, extra={**asset.extra, "point_sources": "read"})
    with pytest.raises(kata.Refused, match="sha256"):
        kata.algorithm.from_asset(altered)


@pytest.mark.parametrize("modules", [[], ["helper.py"]])
def test_entry_filename_need_not_be_an_identifier(tmp_path: Path, modules: list[str]) -> None:
    script = tmp_path / "01-step.py"
    (tmp_path / "helper.py").write_text("VALUE = 7\n")
    body = "    import helper\n    return Data(helper.VALUE)" if modules else "    return Data(7)"
    script.write_text(f"from kata import Data\ndef read():\n{body}\n")
    op = kata.algorithm.publish(
        kata.Library(tmp_path / "lib"), runpy.run_path(str(script))["read"], id="read", modules=modules, **toy.ABOUT
    )
    assert op().value == 7


@pytest.mark.parametrize("statement", ["from . import step", "import step", "from .step import read"])
def test_helper_cannot_import_entry(tmp_path: Path, entry: dict[str, Any], statement: str) -> None:
    lib = kata.Library(tmp_path / "lib")
    (tmp_path / "src/helper.py").write_text(statement)
    with pytest.raises(ValueError, match=r"helper\.py.*entry.*step\.py"):
        kata.algorithm.publish(lib, entry["read"], id="read", modules=["helper.py", "offset.py"], **toy.ABOUT)
    assert not lib.versions("read")


@pytest.mark.parametrize("name", ["math", "sys", "kata", "__future__"])
def test_reserved_sibling_name_is_refused(tmp_path: Path, entry: dict[str, Any], name: str) -> None:
    lib = kata.Library(tmp_path / "lib")
    file = tmp_path / "src" / f"{name}.py"
    file.touch()
    with pytest.raises(ValueError, match="reserved"):
        kata.algorithm.publish(lib, entry["read"], id="read", modules=[file], **toy.ABOUT)
    assert not lib.versions("read")


@pytest.mark.parametrize("bare", ["helper.py", b"helper.py", Path("helper.py")])
def test_modules_requires_a_collection(tmp_path: Path, entry: dict[str, Any], bare: Any) -> None:  # noqa: ANN401
    with pytest.raises(TypeError, match="modules"):
        kata.algorithm.publish(kata.Library(tmp_path), entry["read"], id="read", modules=bare, **toy.ABOUT)


def test_entry_and_helper_support_postponed_dataclasses(tmp_path: Path) -> None:
    script = tmp_path / "entry.py"
    box = """from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Box:
    value: int
"""
    script.write_text(
        box
        + """
from kata import Data

def read():
    from . import helper
    return Data(Box(helper.Box(9).value).value)
"""
    )
    (tmp_path / "helper.py").write_text(box)
    before = {name for name in sys.modules if name.startswith("kata_asset_")}
    op = kata.algorithm.publish(
        kata.Library(tmp_path / "lib"),
        runpy.run_path(str(script))["read"],
        id="read",
        modules=["helper.py"],
        **toy.ABOUT,
    )
    assert op().value == 9
    assert {name for name in sys.modules if name.startswith("kata_asset_")} == before


def test_circular_relative_imports_see_the_same_sibling(tmp_path: Path, entry: dict[str, Any]) -> None:
    (tmp_path / "src/helper.py").write_text("from . import offset\ndef read(): return offset.VALUE\n")
    (tmp_path / "src/offset.py").write_text("from . import helper\nVALUE = 3\n")
    op = kata.algorithm.publish(
        kata.Library(tmp_path / "lib"), entry["read"], id="cycle", modules=["helper.py", "offset.py"], **toy.ABOUT
    )
    assert op().value == 6


def test_failed_sibling_exec_restores_private_module(
    tmp_path: Path, entry: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "src/helper.py").write_text(
        "import sys\nassert sys.modules[__name__].__dict__ is globals()\nraise RuntimeError('failed helper')\n"
    )
    op = kata.algorithm.publish(
        kata.Library(tmp_path / "lib"), entry["read"], id="fail", modules=["helper.py", "offset.py"], **toy.ABOUT
    )
    name = op.function.__module__.rsplit(".", 1)[0] + ".helper"
    for prior in (ModuleType(name), None):
        monkeypatch.setitem(sys.modules, name, prior)
        with pytest.raises(RuntimeError, match="failed helper"):
            op()
        assert sys.modules[name] is prior


def test_published_algorithm_typeddict_schemas_resolve_without_polluting_sys_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "helper.py").write_text(
        "from __future__ import annotations\n"
        "from collections.abc import Sequence\n"
        "from typing import Literal, TypedDict\n"
        "\n"
        "class HelperSpec(TypedDict, total=False):\n"
        "    weights: Sequence[float]\n"
        "    mode: Literal['soft', 'hard']\n"
    )
    script = source / "typed_step.py"
    script.write_text(
        "from __future__ import annotations\n"
        "from collections.abc import Sequence\n"
        "from typing import Literal, TypedDict\n"
        "from kata import Data\n"
        "from helper import HelperSpec\n"
        "\n"
        "class LocalOpts(TypedDict):\n"
        "    offsets: Sequence[float]\n"
        "    kind: Literal['fast', 'accurate']\n"
        "    nested: HelperSpec\n"
        "\n"
        "def run_typed(*, opts: LocalOpts) -> Data:\n"
        "    return Data(dict(opts))\n"
    )
    before_modules = {name for name in sys.modules if name.startswith("kata_asset_")}
    lib = kata.Library(tmp_path / "lib")
    monkeypatch.syspath_prepend(str(source))
    try:
        ns = runpy.run_path(str(script))
    finally:
        sys.modules.pop("helper", None)
    op = kata.algorithm.publish(
        lib,
        ns["run_typed"],
        id="agent/typed_step",
        modules=["helper.py"],
        **toy.ABOUT,
    )
    spec_direct = kata.spec(op)
    spec_lib = kata.spec("agent/typed_step", library=lib)
    assert spec_direct == spec_lib
    assert set(spec_direct["schemas"]) == {"HelperSpec", "LocalOpts"}
    assert spec_direct["schemas"]["LocalOpts"]["kind"]["options"] == ["fast", "accurate"]
    assert spec_direct["schemas"]["LocalOpts"]["offsets"]["required"] is True
    assert spec_direct["schemas"]["HelperSpec"]["mode"]["options"] == ["soft", "hard"]
    assert spec_direct["schemas"]["HelperSpec"]["weights"]["required"] is False
    assert {name for name in sys.modules if name.startswith("kata_asset_")} == before_modules
    assert "helper" not in sys.modules


def test_published_algorithm_inherited_sibling_typeddict_schemas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "leaf.py").write_text(
        "from __future__ import annotations\n"
        "from typing import Literal, TypedDict\n"
        "\n"
        "LeafTag = Literal['a', 'b']\n"
        "\n"
        "class LeafSpec(TypedDict, total=False):\n"
        "    tag: LeafTag\n"
    )
    (source / "mid.py").write_text(
        "from __future__ import annotations\n"
        "from typing import Literal, TypedDict\n"
        "from leaf import LeafSpec\n"
        "\n"
        "MidKind = Literal['x', 'y']\n"
        "\n"
        "class MidBase(TypedDict):\n"
        "    kind: MidKind\n"
        "    leaf: LeafSpec\n"
    )
    script = source / "entry.py"
    script.write_text(
        "from __future__ import annotations\n"
        "from kata import Data\n"
        "from mid import MidBase\n"
        "\n"
        "class DerivedOpts(MidBase):\n"
        "    scale: float\n"
        "\n"
        "def run_inherited(*, opts: DerivedOpts) -> Data:\n"
        "    return Data(dict(opts))\n"
    )
    before_modules = {name for name in sys.modules if name.startswith("kata_asset_")}
    lib = kata.Library(tmp_path / "lib")
    monkeypatch.syspath_prepend(str(source))
    try:
        ns = runpy.run_path(str(script))
    finally:
        sys.modules.pop("mid", None)
        sys.modules.pop("leaf", None)
    op = kata.algorithm.publish(
        lib,
        ns["run_inherited"],
        id="agent/inherited_typed",
        modules=["leaf.py", "mid.py"],
        **toy.ABOUT,
    )
    spec_direct = kata.spec(op)
    spec_lib = kata.spec("agent/inherited_typed", library=lib)
    assert spec_direct == spec_lib
    assert set(spec_direct["schemas"]) == {"DerivedOpts", "LeafSpec"}
    assert spec_direct["schemas"]["DerivedOpts"]["kind"]["options"] == ["x", "y"]
    assert spec_direct["schemas"]["DerivedOpts"]["scale"]["required"] is True
    assert spec_direct["schemas"]["LeafSpec"]["tag"]["options"] == ["a", "b"]
    assert spec_direct["schemas"]["LeafSpec"]["tag"]["required"] is False
    assert {name for name in sys.modules if name.startswith("kata_asset_")} == before_modules
    assert "mid" not in sys.modules
    assert "leaf" not in sys.modules
