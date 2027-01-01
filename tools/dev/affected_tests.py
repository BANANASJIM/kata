"""Print the test files a change can affect: python tools/dev/affected_tests.py <commit to compare with> [command ...].

With a command, run that with them instead. It does not run if there are none.

It follows imports from the changed files to the tests. Nothing imports a tool or a page, so for these it takes the
tests that name the file. `tests` means all of them, and is the answer for every other file: Rust, build files, data.
"""

import ast
import re
import subprocess
import sys
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTATION = re.compile(r"\.md$|^docs/|^tools/site/|^\.github/(?!workflows/ci\.yml)")
# `import kata` registers every algorithm, so that import does not say which of them a test uses. The names in it do.
REGISTRY = "kata.algorithms"
# They read all of the source, try every registered algorithm or run the Python in the README.
WHOLE = {"tests/architecture", "tests/core", "tests/integration/test_readme.py", "tests/test_skill_generated.py"}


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


if __name__ == "__main__":
    commit, *command = sys.argv[1:]
    git = ["git", "-C", str(ROOT), "diff", "--name-only", "--no-renames", commit]
    diff = subprocess.run(git, capture_output=True, text=True, check=True).stdout  # noqa: S603
    tests = sorted(affected(diff.splitlines()))
    if not command:
        sys.stdout.write(" ".join(tests) + "\n")
    elif tests:
        sys.exit(subprocess.run([*command, *tests], check=False).returncode)  # noqa: S603
