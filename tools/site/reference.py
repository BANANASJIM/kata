"""Write the entry of one tool for the API reference, from the source of Kata without running it."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import griffe

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]
GITHUB = "https://github.com/BANANASJIM/kata"
SIGNATURE_WIDTH = 88
COLUMN = re.compile(r"(?<!\\)\|")
PACKAGE = griffe.load("kata", search_paths=[ROOT / "python"], allow_inspection=False)


def find(name: str) -> griffe.Object:
    """Look up what a name such as `kata.render` or `Library.add` stands for."""
    item = PACKAGE[name.removeprefix("kata.")]
    return item.final_target if isinstance(item, griffe.Alias) else item


@dataclass(frozen=True)
class Tool:
    """A row of the tables that `pixi run generate-skill` writes."""

    name: str
    kind: str
    summary: str
    ranges: str


def rows(table: str) -> Iterator[list[str]]:
    """Read the cells of a table in which each row begins with a name in code."""
    for line in table.splitlines():
        if line.startswith("| `"):
            yield [cell.strip().replace(r"\|", "|") for cell in COLUMN.split(line)[1:-1]]


class _Plain(ast.NodeTransformer):
    """Spells out the names of ranges and private types, and leaves out the ranges, which have a list of their own."""

    def __init__(self, scope: griffe.Object) -> None:
        self.scope = scope

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if isinstance(node.value, ast.Name) and node.value.id == "Annotated" and isinstance(node.slice, ast.Tuple):
            return self.visit(node.slice.elts[0])
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        found = self.scope.module.members.get(node.id)
        if isinstance(found, griffe.Alias) and found.target_path.startswith("kata."):
            found = found.final_target
        if isinstance(found, griffe.Attribute) and (node.id[0] == "_" or "Annotated" in str(found.value)):
            return _Plain(found).visit(ast.parse(str(found.value), mode="eval").body)
        return node


def _signature(name: str, item: griffe.Object) -> str:
    def typed(annotation: object) -> str:
        return ast.unparse(_Plain(item).visit(ast.parse(str(annotation), mode="eval").body))

    if not isinstance(item, griffe.Function | griffe.Class):
        return f"{name}: {typed(item.annotation)}" if isinstance(item, griffe.Attribute) else name
    shown: list[str] = []
    for given in item.parameters:
        if given.name in {"self", "cls"}:
            continue
        kind = given.kind
        if kind is griffe.ParameterKind.keyword_only and not {"*"} & {text[:1] for text in shown}:
            shown.append("*")
        star = {griffe.ParameterKind.var_positional: "*", griffe.ParameterKind.var_keyword: "**"}.get(kind, "")
        text = f"{star}{given.name}"
        text += f": {typed(given.annotation)}" if given.annotation is not None else ""
        shown.append(text if given.default is None or star else f"{text} = {given.default}")
    returns = f" -> {item.returns}" if isinstance(item, griffe.Function) and item.returns is not None else ""
    line = f"{name}({', '.join(shown)}){returns}"
    return line if len(line) <= SIGNATURE_WIDTH else f"{name}(\n    " + ",\n    ".join(shown) + f",\n){returns}"


def _examples(doc: str) -> str:
    return re.sub(r"(?ms)^>>> .*?(?=\n\n(?!>>> )|\Z)", lambda found: f"```pycon\n{found[0]}\n```", doc)


def entry(tool: Tool, call: str, item: griffe.Object, level: int = 2) -> str:
    """Write about one tool: how to call it, its docstring, its ranges and where its code is."""
    assert item.docstring, f"{tool.name} has no docstring"  # noqa: S101
    path = item.filepath.relative_to(ROOT)
    source = f"[Source]({GITHUB}/blob/main/{path}#L{item.lineno})"
    kind = f"{tool.kind.capitalize()} · " if tool.kind else ""
    parts = [
        f"{'#' * level} {tool.name} {{ #{tool.name} }}",
        f"```python\n{_signature(call, item)}\n```",
        _examples(item.docstring.value),
    ]
    if tool.ranges not in {"", "—"}:
        ranges = "\n".join(f"    - `{one}`" for one in tool.ranges.strip("`").split("`, `"))
        parts.append(f'??? note "Ranges and choices"\n\n{ranges}')
    return "\n\n".join([*parts, f"<small>{kind}{source}</small>"])
