"""Only `crates/kata-system` knows the operating system. Held by reading the source."""

import re
from pathlib import Path

import pytest

from tests.architecture.test_architecture import _strip_rust_cfg_test, _strip_rust_comments

REPO = Path(__file__).resolve().parents[2]
RUST_HOME = REPO / "crates" / "kata-system"
MOVE = f"put it in {RUST_HOME.relative_to(REPO)} and call it from here"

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


def _rust_findings(source: str, *, build: bool = False) -> set[str]:
    code = _strip_rust_cfg_test(_strip_rust_comments(source))
    found = {match.group() for match in RUST.finditer(code)}
    return found if build else found | {match.group() for match in RUST_STARTS.finditer(code)}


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
