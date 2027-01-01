"""Gather the pages of the documentation site from the README, `docs/`, the skills and the docstrings.

Nothing is written here that has a home elsewhere. Kata itself is read, not imported, so no build is needed.
"""

from __future__ import annotations

import json
import posixpath
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from reference import COLUMN, GITHUB, ROOT, Tool, entry, find, rows

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

HERE = Path(__file__).resolve().parent
OUT = ROOT / ".cache/site"
PRESETS = "https://github.com/BANANASJIM/kata-presets"
SKILLS = ".agents/skills"
PICTURES = {".png", ".svg", ".webp"}
MERMAID = "node_modules/mermaid/dist/mermaid.min.js"

FENCE = re.compile(r"(^ *```.*?^ *```$)", re.MULTILINE | re.DOTALL)
ANY_CODE = re.compile(r"(^ *```.*?^ *```$|`[^`\n]+`)", re.MULTILINE | re.DOTALL)
LINK = re.compile(r"(?<=\]\()(?!https?:|#)([^)#\s]+)")
FILE_LINK = re.compile(r"\[[\w./-]+\.md\]\(([^)#\s]+)\)")
CODE = re.compile(r"(?<![\[`])`([\w.]+)(\([^`]*\))?`(?!`)")

type Nav = list[str | dict[str, str | Nav]]


@dataclass
class Site:
    """The pages by their place on the site, and where each file of the repository went."""

    pages: dict[str, tuple[str, str]] = field(default_factory=dict)
    homes: dict[str, str] = field(default_factory=dict)
    tools: dict[str, str] = field(default_factory=dict)

    def add(self, page: str, text: str, source: str) -> str:
        self.pages[page] = (text, source)
        self.homes[source] = page
        return page

    def write(self) -> None:
        for page, (text, source) in self.pages.items():
            file = OUT / "docs" / page
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(self._finish(text, page, source), encoding="utf-8")

    def _finish(self, text: str, page: str, source: str) -> str:
        up = posixpath.dirname(page)

        def link(found: re.Match[str]) -> str:
            if found[1].startswith("site:"):
                return posixpath.relpath(found[1].removeprefix("site:"), up or ".")
            target = posixpath.normpath(posixpath.join(posixpath.dirname(source), found[1]))
            if target in self.homes:
                return posixpath.relpath(self.homes[target], up or ".")
            if not (ROOT / target).exists():
                message = f"{source} links to {found[1]}, which does not exist"
                raise FileNotFoundError(message)
            if Path(target).suffix in PICTURES:
                copy = OUT / "docs/images" / Path(target).name
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / target, copy)
                return posixpath.relpath(f"images/{copy.name}", up or ".")
            return f"{GITHUB}/{'tree' if (ROOT / target).is_dir() else 'blob'}/main/{target}"

        def titled(found: re.Match[str]) -> str:
            """Name a page by its title where the source names its file."""
            page = self.homes.get(posixpath.normpath(posixpath.join(posixpath.dirname(source), found[1])))
            title = re.search(r"(?m)^# (.+)", self.pages[page][0]) if page else None
            return f"[{title[1]}]({found[1]})" if title else found[0]

        def tool(found: re.Match[str]) -> str:
            place = self.tools.get(found[1])
            return f"[{found[0]}]({posixpath.relpath(place, up or '.')})" if place else found[0]

        def prose(part: str) -> str:
            lines = [line if line.startswith("#") else CODE.sub(tool, line) for line in part.split("\n")]
            return _open_lists("\n".join(lines))

        text = _between(ANY_CODE, text, lambda part: LINK.sub(link, FILE_LINK.sub(titled, part)))
        text = _between(FENCE, text, prose)
        if "```mermaid" in text:
            text += f'\n<script src="{posixpath.relpath("mermaid.min.js", up or ".")}"></script>\n'
        return text


def _between(code: re.Pattern[str], text: str, change: Callable[[str], str]) -> str:
    """Change the text outside of code: `split` puts what the one group of `code` matched at the odd places."""
    return "".join(part if i % 2 else change(part) for i, part in enumerate(code.split(text)))


def _open_lists(text: str) -> str:
    """Python-Markdown wants an empty line before a list, which GitHub does not."""
    return re.sub(r"(?m)^(?![-*|#\s]|\d+\. )(.+)\n(?=(?:[-*]|1\.) )", r"\1\n\n", text)


def _read(path: str) -> str:
    return re.sub(r"\A---\n.*?\n---\n+", "", (ROOT / path).read_text(encoding="utf-8"), flags=re.DOTALL)


def _sections(text: str) -> dict[str, str]:
    head, *rest = re.split(r"(?m)^## ", text)
    return {"": head} | {title: body.strip() for title, _, body in (part.partition("\n") for part in rest)}


def _readme(site: Site) -> Nav:
    """The home page has every section of the README that has no page of its own, so a new one shows up by itself."""
    parts = _sections(_read("README.md"))
    title, tagline = parts[""].split("\n\n")[:2]
    intro = parts.pop("")[len(title) :]
    first, later = parts.pop("Try it"), parts.pop("Change your mind later")
    credit = parts.pop("Credits")
    del parts["Read more, or join in"]  # The navigation does this.
    install = first[: first.index("```\n\n") + len("```")]
    home = [
        f"{title}\n\n{tagline}\n\n[Get started](site:getting-started.md){{ .md-button .md-button--primary }}",
        "[Find a tool](site:api/index.md){ .md-button }",
        f"[Presets]({PRESETS}){{ .md-button }}",
        f"\n{intro[intro.index('\n![') :].strip()}",
        f"\n## Try it\n\n{install}\n\n[Make your first braid](site:getting-started.md)",
        *(f"\n## {name}\n\n{text}" for name, text in parts.items()),
        "\n[Credits](site:credits.md): whose heads, characters and code these are",
    ]
    start = f"# Getting started\n\n{first}\n\n## Change your mind later\n\n{later}"
    site.add("credits.md", f"# Credits\n\n{credit}", "README.md")
    site.add("index.md", "---\nhide: [navigation, toc]\n---\n\n" + "\n".join(home), "README.md")
    site.add("getting-started.md", start, "README.md")
    return [{"Home": "index.md"}, {"Getting started": "getting-started.md"}]


def _guides(site: Site) -> Nav:
    nav: Nav = []
    for file in sorted((ROOT / SKILLS).glob("kata-*/SKILL.md")):
        name = file.parent.name
        folder = f"guides/{name.removeprefix('kata-')}"
        source = f"{SKILLS}/{name}/SKILL.md"
        title, _, body = _read(source).partition("\n")
        note = (
            f'!!! tip "For your agent"\n\n    This page is the skill `{name}`. Your clone has it as `{source}`. '
            "Tell your agent to read that file, and what you want.\n"
        )
        pages: Nav = [site.add(f"{folder}/index.md", f"{title}\n\n{note}\n{body}", source)]
        for page in sorted((file.parent / "references").glob("*.md")):
            path = page.relative_to(ROOT).as_posix()
            pages.append(site.add(f"{folder}/{page.name}", _read(path), path))
        nav.append({title.removeprefix("# "): pages})
    for page in sorted((ROOT / SKILLS / "kata/references").glob("*.md")):
        path = page.relative_to(ROOT).as_posix()
        nav.append(site.add(f"guides/{page.name}", _read(path), path))
    return nav


def _docs(site: Site) -> tuple[Nav, Nav]:
    """What is under `docs/`. A page that is not about working on Kata is a concept."""
    project = ["docs/architecture.md", "docs/CONTRIBUTING.md"]
    found = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "docs").rglob("*.md"))
    concepts = ["docs/overview.md", *(path for path in found if path not in {"docs/overview.md", *project})]

    def add(path: str) -> str:
        return site.add(path.removeprefix("docs/").lower(), _read(path), path)

    return [add(path) for path in concepts], [*(add(path) for path in project), "credits.md"]


def _core(site: Site, table: str, source: str) -> Nav:
    groups = {
        "functions": ("Functions", "What you call on `kata` itself: save, render, compare, export."),
        "types": ("Types", "The values a character is made of, and what the functions give back."),
        "character": ("Character", "A recipe you can change, and what you can ask of it."),
    }
    entries: dict[str, list[str]] = {group: [] for group in groups}
    for cell, _, summary in rows(table):
        name = cell.strip("`")
        owner, _, last = name.rpartition(".")
        member = owner[:1].isupper()
        group = "functions"
        if member or last[0].isupper():
            group = "character" if "Character" in name else "types"
        site.tools[name] = f"api/{group}.md#{name}"
        entries[group].append(entry(Tool(name, "", summary, ""), name, find(name), 3 if member else 2))
    return [
        site.add(f"api/{group}.md", "\n\n".join([f"# {title}", about, *entries[group]]), source)
        for group, (title, about) in groups.items()
    ]


def _module(site: Site, section: str, source: str) -> str:
    module = section[: section.index("\n")].strip("`").rpartition(".")[2]
    tools = [Tool(row[0].strip("`"), *row[1:]) for row in rows(section)]
    for tool in tools:
        place = f"api/{module}.md#{tool.name}"
        site.tools[f"{module}.{tool.name}"] = place
        if "_" in tool.name:  # A single word in code is more often a parameter.
            site.tools[tool.name] = place
    table = [f"| [`{tool.name}`](#{tool.name}) | {tool.summary.replace('|', r'\|')} |" for tool in tools]
    text = [
        f"# {module}",
        find(f"algorithms.{module}").docstring.value,
        f"```python\nfrom kata.algorithms import {module}\n```",
        "| Tool | What it is for |\n| --- | --- |\n" + "\n".join(table),
        *(entry(tool, f"{module}.{tool.name}", find(f"algorithms.{module}.{tool.name}")) for tool in tools),
    ]
    return site.add(f"api/{module}.md", "\n\n".join(text), source)


def _api(site: Site) -> Nav:
    """The names come from the tables that `pixi run generate-skill` writes, the text from the docstrings."""
    source = f"{SKILLS}/kata/SKILL.md"
    parts = _sections(_read(source))
    chains = [f"## {name}\n\n{chain.replace('->', '→')}" for name, chain in _chains(parts["Common Chains"])]
    note = 'Which tools to call one after the other for a job. `kata.spec(search="...")` finds more.'
    site.add("guides/workflows.md", "\n\n".join(["# Common workflows", note, *chains]), source)

    core = _core(site, parts["Core & IO API"], source)
    sections = parts["Algorithms & Queries by Module"].split("\n### ")[1:]
    modules = [_module(site, section, source) for section in sections]
    index = "| Page | What is in it |\n| --- | --- |"
    for page in [*core, *modules]:
        title, about = site.pages[page][0].removeprefix("# ").split("\n\n")[:2]
        index += f"\n| [{title}](site:{page}) | {about} |"
    start = "# API reference\n\nEvery public function, from the docstrings in the code."
    site.add("api/index.md", f"{start}\n\n{index}\n\n## Mental model\n\n{parts['Mental Model']}", source)
    return ["api/index.md", *core, {"Tools by theme": modules}]


def _chains(table: str) -> Iterator[tuple[str, str]]:
    for line in table.splitlines()[2:]:
        if line.startswith("|"):
            _, name, chain, _ = (cell.strip().replace(r"\|", "|") for cell in COLUMN.split(line))
            yield name, chain


def main() -> None:
    """Write the pages and the configuration to `.cache/site`."""
    shutil.rmtree(OUT, ignore_errors=True)
    site = Site()
    nav = _readme(site)
    guides = _guides(site)
    concepts, project = _docs(site)
    api = _api(site)
    nav += [
        {"Guides": [*guides, "guides/workflows.md"]},
        {"Concepts": concepts},
        {"API": api},
        {"Project": project},
        {"Presets": PRESETS},
        {"GitHub": GITHUB},
    ]
    site.write()
    for file in (HERE / "site.css", HERE / "logo.svg", HERE / MERMAID):
        shutil.copy(file, OUT / "docs")
    config = (HERE / "zensical.toml").read_text(encoding="utf-8")
    (OUT / "zensical.toml").write_text(
        config.replace("[project]\n", f"[project]\nnav = {_toml(nav)}\n", 1), encoding="utf-8"
    )


def _toml(nav: str | Nav) -> str:
    if isinstance(nav, str):
        return json.dumps(nav)
    items = (_toml(item) if isinstance(item, str) else _table(item) for item in nav)
    return f"[{', '.join(items)}]"


def _table(item: dict[str, str | Nav]) -> str:
    return "{ " + ", ".join(f"{json.dumps(name)} = {_toml(value)}" for name, value in item.items()) + " }"


if __name__ == "__main__":
    main()
