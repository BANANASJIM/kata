"""Print the test files a change can affect, or run a command with them.

It follows imports from the changed files to the tests. Nothing imports a tool or a page, so for these it takes the
tests that name the file. `tests` means all of them, and is the answer for every other file: Rust, build files, data.
"""

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTATION = re.compile(r"\.md$|^docs/|^tools/site/|^\.github/(?!workflows/ci\.yml)")
# It is made from the code, and a test compares the two.
GENERATED = ".agents/skills/kata/SKILL.md"
# The extension is not built from these. Whatever else there is counts, such as the JSON files and the stub in `python`.
NOT_NATIVE = re.compile(r"^python/.*\.py$|^(tests|examples|board|library|tools|\.agents)/")
# `import kata` registers every algorithm, so that import does not say which of them a test uses. The names in it do.
REGISTRY = "kata.algorithms"
# They read all of the source, try every registered algorithm or run the Python in the README.
WHOLE = {
    "tests/architecture",
    "tests/core",
    "tests/integration/test_readme.py",
    "tests/test_affected_tests.py",
    "tests/test_skill_generated.py",
}


def is_code(path: str) -> bool:
    return path == GENERATED or not DOCUMENTATION.search(path)


def is_native(path: str) -> bool:
    """Whether Rust and C++ may be built from it."""
    return not DOCUMENTATION.search(path) and not NOT_NATIVE.search(path)


@cache
def _modules() -> dict[str, Path]:
    """Every Python file that a test can import, by the name it is imported as."""
    found = {}
    for top in [ROOT / "python", ROOT / "board", ROOT, *ROOT.glob(".agents/skills/*/scripts")]:
        for file in (ROOT / "tests" if top == ROOT else top).rglob("*.py"):
            found[".".join(file.relative_to(top).with_suffix("").parts).removesuffix(".__init__")] = file
    return found


def _imports(tree: ast.Module, parent: str, modules: dict[str, Path]) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            source = resolve_name("." * node.level + (node.module or ""), parent)
            children = {f"{source}.{alias.name}" for alias in node.names}
            found |= children & modules.keys() or {source}
            found |= {source} if children - modules.keys() else set()
    packages = {name.rsplit(".", up)[0] for name in found for up in range(1, name.count(".") + 1)}
    return (found | packages - {"kata", REGISTRY}) & modules.keys()


def _naming(path: str) -> set[str]:
    """The tests that read a page or run a tool: they name the file, or the folder that the tool is in."""
    parts = Path(path).parts
    name = re.compile(
        "|".join(rf'["/]{re.escape(part)}["/]' for part in (parts[1:] if parts[0] == "tools" else parts[-1:]))
    )
    files = (ROOT / "tests").rglob("test_*.py")
    return {f.relative_to(ROOT).as_posix() for f in files if name.search(f.read_text(encoding="utf-8"))}


@cache
def _users() -> dict[str, set[str]]:
    """For each module, the modules that import it or, for an algorithm, name one of its functions."""
    modules = _modules()
    texts = {name: file.read_text(encoding="utf-8") for name, file in modules.items()}
    trees = {name: ast.parse(text) for name, text in texts.items()}
    functions = {
        name: {node.name for node in tree.body if isinstance(node, ast.FunctionDef) and node.name[0] != "_"}
        for name, tree in trees.items()
        if name.startswith(f"{REGISTRY}.")
    }
    users: dict[str, set[str]] = {name: set() for name in modules}
    for name, tree in trees.items():
        package = name if modules[name].name == "__init__.py" else name.rpartition(".")[0]
        used = set() if name == REGISTRY else _imports(tree, package, modules)
        if name.split(".")[0] != "kata":
            words = set(re.findall(r"\w+", texts[name]))
            used |= {module for module, names in functions.items() if names & words}
        for module in used:
            users[module].add(name)
    return users


def affected(changed: list[str]) -> set[str]:
    """Test files and folders for pytest."""
    unimported = {path for path in changed if DOCUMENTATION.search(path) or path.startswith("tools/")}
    named = {test for path in unimported for test in _naming(path)}
    changed = [path for path in changed if path not in unimported]
    if not changed:
        return named
    modules = _modules()
    names = {file.relative_to(ROOT).as_posix(): name for name, file in modules.items()}
    if any(path not in names or path.endswith("conftest.py") for path in changed):
        return {"tests"}
    users, reached, waiting = _users(), set[str](), [names[path] for path in changed]
    while waiting:
        name = waiting.pop()
        if name not in reached:
            reached.add(name)
            waiting.extend(users[name])
    if "kata" in reached:
        return {"tests"}
    files = {modules[name] for name in reached if name.startswith("tests.") and ".test_" in name}
    return WHOLE | named | {file.relative_to(ROOT).as_posix() for file in files}


def _git(*args: str) -> list[str]:
    command = ["git", "-C", str(ROOT), *args]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines()  # noqa: S603


def _for_github(changed: list[str]) -> str:
    """The outputs of the first job in ci.yml. Documentation alone runs no test there, not even one that reads it."""
    sources = [line for line in _git("ls-files", "-s") if is_native(line.split("\t")[1])]
    key = hashlib.sha256("\n".join(sources).encode()).hexdigest()[:20]
    tests = sorted(affected(changed)) if any(map(is_code, changed)) else []
    return f"native={json.dumps(any(map(is_native, changed)))}\nkey={key}\ntests={' '.join(tests)}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commit", help="what to compare with")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="run this with the tests, if there are any")
    parser.add_argument("--native", action="store_true", help="run the command as it is, if the extension changed")
    parser.add_argument("--github", action="store_true", help="print what ci.yml needs to know")
    args = parser.parse_args()
    changed = _git("diff", "--name-only", "--no-renames", args.commit)
    if args.github:
        sys.stdout.write(_for_github(changed))
        return 0
    tests = [] if args.native else sorted(affected(changed))
    if not args.command:
        sys.stdout.write(" ".join(tests) + "\n")
    elif tests or (args.native and any(map(is_native, changed))):
        return subprocess.run([*args.command, *tests], check=False).returncode  # noqa: S603
    return 0


if __name__ == "__main__":
    sys.exit(main())
