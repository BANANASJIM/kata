"""Only `kata/system.py` and `crates/kata-system` know the operating system. Held by reading the source."""

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.architecture.test_architecture import _strip_rust_cfg_test, _strip_rust_comments

REPO = Path(__file__).resolve().parents[2]
PYTHON_HOME = REPO / "python" / "kata" / "system.py"
RUST_HOME = REPO / "crates" / "kata-system"
MOVE = (
    f"put it in {PYTHON_HOME.relative_to(REPO)} (Python) or {RUST_HOME.relative_to(REPO)} (Rust) and call it from here"
)

# What starts a program, finds a folder or tells one system from another.
MODULES = {
    "ctypes", "fcntl", "grp", "msvcrt", "multiprocessing", "platform", "platformdirs", "pwd", "resource", "signal",
    "subprocess", "tempfile", "winreg",
}  # fmt: skip
MEMBERS = re.compile(
    r"sys\.(platform|getwindowsversion)"
    r"|os\.(name|uname|system|popen|startfile|fork|kill|killpg|exec\w+|spawn\w+|posix_spawn\w*|get[ug]id)"
    r"|(Path|pathlib\.Path)\.home"
    r"|shutil\.which"
)
# Names of folders and files that one system has and another does not.
NAMES = r"XDG_\w+|LOCALAPPDATA|APPDATA|/tmp\b|~/\.\w+|\.(?:so|dll|dylib|exe)\b"
RUST = re.compile(
    r"cfg!?\s*\([^\]]*?\b(?:unix|windows|target_os|target_family|target_vendor|target_env)\b"
    r"|CARGO_CFG_\w+"
    r"|\bos::(?:unix|linux|macos|windows|fd)\b"
    r"|\benv::(?:home_dir|temp_dir|consts)\b"
    r"|\bsys\.platform\b"
    rf"|{NAMES}"
)
# A build script may run a tool of the one who builds.
RUST_STARTS = re.compile(r"\bCommand::new\b|\bprocess::Command\b|\btempfile::")


def _python_findings(source: str) -> Iterator[tuple[int, str]]:
    tree = ast.parse(source)
    docs = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found = [alias.name for alias in node.names if alias.name.split(".")[0] in MODULES]
        elif isinstance(node, ast.ImportFrom):
            names = [f"{node.module}.{alias.name}" for alias in node.names]
            found = [name for name in names if name.split(".")[0] in MODULES or MEMBERS.fullmatch(name)]
        elif isinstance(node, ast.Attribute):
            found = [name] if MEMBERS.fullmatch(name := ast.unparse(node)) else []
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            found = re.findall(NAMES, node.value)
        else:
            continue
        for name in found:
            yield node.lineno, name


def _rust_findings(source: str, *, build: bool = False) -> set[str]:
    code = _strip_rust_cfg_test(_strip_rust_comments(source))
    found = {match.group() for match in RUST.finditer(code)}
    return found if build else found | {match.group() for match in RUST_STARTS.finditer(code)}


def test_python_outside_its_home_knows_no_operating_system() -> None:
    hits = [
        f"{file.relative_to(REPO)}:{line}: {name}"
        for file in sorted((REPO / "python" / "kata").rglob("*.py"))
        if file != PYTHON_HOME
        for line, name in _python_findings(file.read_text(encoding="utf-8"))
    ]
    assert not hits, "\n".join([*hits, MOVE])


def test_rust_outside_its_home_knows_no_operating_system() -> None:
    sources = [*REPO.glob("crates/*/src/**/*.rs"), *REPO.glob("crates/*/build.rs")]
    assert sources
    hits = [
        f"{file.relative_to(REPO)}: {name}"
        for file in sorted(sources)
        if RUST_HOME not in file.parents and "tests" not in {part.removesuffix(".rs") for part in file.parts}
        for name in sorted(_rust_findings(file.read_text(encoding="utf-8"), build=file.name == "build.rs"))
    ]
    assert not hits, "\n".join([*hits, MOVE])


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("import subprocess", ["subprocess"]),
        ("from tempfile import mkdtemp", ["tempfile.mkdtemp"]),
        ("import sys\nif sys.platform == 'win32': ...", ["sys.platform"]),
        ("from os import name", ["os.name"]),
        ("from pathlib import Path\nPath.home()", ["Path.home"]),
        ("import os\nos.environ.get('XDG_CACHE_HOME')", ["XDG_CACHE_HOME"]),
        ("open('/tmp/x')", ["/tmp"]),  # noqa: S108
        ("def f():\n    '''Saves to /tmp/x.'''", []),
        ("'body.source and a.something'", []),
    ],
)
def test_what_counts_in_python(source: str, found: list[str]) -> None:
    assert [name for _, name in _python_findings(source)] == found


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ('#[cfg(target_os = "linux")]\nfn f() {}', True),
        ("if cfg!(windows) { }", True),
        ("use std::os::unix::process::CommandExt;", True),
        ('env::var_os("XDG_CACHE_HOME")', True),
        ('Command::new("git")', True),
        ('name.ends_with(".so")', True),
        ("// on Windows, cfg(windows)\nfn f() {}", False),
        ('#[cfg(test)]\nmod tests { fn f() { Path::new("/tmp/x"); } }', False),
        ('#[cfg(feature = "helper")]\nfn f() {}', False),
    ],
)
def test_what_counts_in_rust(source: str, *, found: bool) -> None:
    assert bool(_rust_findings(source)) is found
