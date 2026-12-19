"""Non-blocking code-style report: prints warnings, always exits 0. Thresholds live in tools/dev/style/*.toml and below."""

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STYLE = ROOT / "tools" / "dev" / "style"
MAX_FILE_LINES = 700
MAX_COMMENT_SHARE = 0.15
MIN_LINES_FOR_SHARE = 100
MAX_FLAT_MODULES = 8
LIST_LIMIT = 8
CJK = re.compile("[\u3000-\u303f\u3040-\u30ff\u4e00-\u9fff\uff00-\uffef]")
ATTRIBUTION = re.compile(r"co-authored-by|generated with|claude|anthropic", re.IGNORECASE)
SOURCE_SUFFIXES = {".rs": "//", ".py": "#", ".wgsl": "//"}
CJK_SUFFIXES = {
    *SOURCE_SUFFIXES,
    ".js",
    ".html",
    ".json",
    ".cpp",
    ".h",
    ".md",
    ".toml",
    ".css",
    ".mjs",
    ".pyi",
    ".yml",
    ".yaml",
}
CJK_ALLOWLIST = {"assets/sources/mmd.json"}
SKIP_DIRS = {"target", ".pixi", ".git", ".cache", "node_modules", "dist", ".venv", "third_party"}


def sources() -> list[Path]:
    found = []
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        found += [Path(base) / f for f in files if Path(f).suffix in CJK_SUFFIXES]
    return sorted(found)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def run(cmd: list[str], env: dict[str, str] | None = None) -> str:
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False, env={**os.environ, **(env or {})})
    return done.stdout


def section(title: str, items: list[str]) -> None:
    if not items:
        return
    print(f"\n[{title}] {len(items)}")
    for item in items[:LIST_LIMIT]:
        print(f"  {item}")
    if len(items) > LIST_LIMIT:
        print(f"  ... {len(items) - LIST_LIMIT} more")


def ruff_findings() -> None:
    out = run(["ruff", "check", "--config", str(STYLE / "ruff.toml"), "--ignore-noqa", "--output-format", "json", "."])
    hits = json.loads(out or "[]")
    names = {
        "ERA001": "commented-out code",
        "C901": "complex python function",
        "PLR0911": "python function with many returns",
        "PLR0912": "python function with many branches",
        "PLR0913": "python function with many arguments",
        "PLR0915": "long python function",
        "PLR2004": "magic number in comparison",
    }
    for code, title in names.items():
        section(
            title,
            [f"{rel(Path(h['filename']))}:{h['location']['row']} {h['message']}" for h in hits if h["code"] == code],
        )


def clippy_findings() -> None:
    lints = ["too_many_lines", "cognitive_complexity", "too_many_arguments"]
    cmd = [
        "cargo",
        "clippy",
        "--workspace",
        "--lib",
        "--bins",
        "--locked",
        "--message-format",
        "json",
        "--",
        "-A",
        "clippy::all",
        "-A",
        "clippy::pedantic",
        "-A",
        "clippy::nursery",
        "-A",
        "clippy::cargo",
    ]
    cmd += [flag for lint in lints for flag in ("-W", f"clippy::{lint}")]
    env = {"CLIPPY_CONF_DIR": str(STYLE), "CARGO_TARGET_DIR": str(ROOT / "target" / "style")}
    titles = {
        "too_many_lines": "long rust function",
        "cognitive_complexity": "complex rust function",
        "too_many_arguments": "rust function with many arguments",
    }
    found: dict[str, list[str]] = {lint: [] for lint in lints}
    for line in run(cmd, env).splitlines():
        try:
            msg = json.loads(line)["message"]
        except (json.JSONDecodeError, KeyError):
            continue
        code = (msg.get("code") or {}).get("code", "").removeprefix("clippy::")
        if code in found and msg["spans"]:
            span = msg["spans"][0]
            found[code].append(f"{span['file_name']}:{span['line_start']} {msg['message']}")
    for lint, title in titles.items():
        section(title, sorted(found[lint]))


def file_findings(files: list[Path]) -> None:
    long, chatty, cjk = [], [], []
    for path in files:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        in_tests = "tests" in path.parts
        if path.suffix in SOURCE_SUFFIXES:
            if len(lines) > MAX_FILE_LINES and not in_tests:
                long.append((len(lines), f"{rel(path)}: {len(lines)} lines"))
            marker = SOURCE_SUFFIXES[path.suffix]
            comments = sum(1 for ln in lines if ln.lstrip().startswith(marker))
            if len(lines) >= MIN_LINES_FOR_SHARE and comments / len(lines) > MAX_COMMENT_SHARE:
                chatty.append(f"{rel(path)}: {comments}/{len(lines)} comment lines")
        if not in_tests and rel(path) not in CJK_ALLOWLIST:
            cjk += [f"{rel(path)}:{n}" for n, ln in enumerate(lines, 1) if CJK.search(ln)]
    section(f"file over {MAX_FILE_LINES} lines", [text for _, text in sorted(long, reverse=True)])
    section(f"comment share over {MAX_COMMENT_SHARE:.0%}", chatty)
    section("CJK characters in code or comments (tests exempt)", cjk)


def domain_findings() -> None:
    root = ROOT / "crates" / "kata-ops" / "src" / "domain"
    domains = sorted(d.name for d in root.iterdir() if d.is_dir())
    pattern = re.compile(rf"\b(?:crate|super)::(?:domain::)?({'|'.join(domains)})\b")
    edges: Counter[tuple[str, str]] = Counter()
    for path in root.rglob("*.rs"):
        own = path.relative_to(root).parts[0]
        for match in pattern.finditer(path.read_text(encoding="utf-8")):
            if match.group(1) != own:
                edges[own, match.group(1)] += 1
    section("domain refers to another domain", [f"{a} -> {b}: {n} references" for (a, b), n in sorted(edges.items())])


def python_layout() -> None:
    pkg = ROOT / "python" / "kata"
    flat = sorted(p.name for p in pkg.glob("[a-z]*.py"))
    if len(flat) > MAX_FLAT_MODULES:
        section(f"flat python/kata feature modules over {MAX_FLAT_MODULES}", [", ".join(flat)])


def attribution() -> None:
    out = run(["git", "log", "origin/main..HEAD", "--format=%h %B%x00"])
    bad = [c.strip().splitlines()[0] for c in out.split("\x00") if ATTRIBUTION.search(c)]
    section("AI attribution in commits since origin/main", bad)


def main() -> None:
    print("style report (warnings only, never blocks)")
    files = sources()
    for step in (
        ruff_findings,
        clippy_findings,
        lambda: file_findings(files),
        domain_findings,
        python_layout,
        attribution,
    ):
        try:
            step()
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            print(f"\n[skipped] {err}")
    print("\nend of style report")


if __name__ == "__main__":
    main()
    sys.exit(0)
