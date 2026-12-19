"""Write the op functions of python/kata/_kata.pyi from the contract: `pixi run stubs`."""

import shutil
import subprocess
from pathlib import Path

from kata import legacy as kata
from kata.legacy._contract import Schema, annotation, ops

STUB = Path(__file__).parents[2] / "python" / "kata" / "_kata.pyi"
MARK = "# Generated from kata.spec() by `pixi run stubs`; edit the contract, not below.\n"


def signature(op: Schema) -> str:
    parts: list[str] = []
    starred = False
    for name, schema in op["input_schema"]["properties"].items():
        if schema.get("keyword_only") and not starred:
            parts.append("*")
            starred = True
        text = f"{name}: {annotation(schema, out=False)}"
        if "default" in schema:
            text += f" = {schema['default']!r}"
        parts.append(text)
    return f"({', '.join(parts)}) -> {annotation(op['output_schema'], out=True)}"


def generated() -> str:
    lines = [MARK]
    lines += [f"def {op['name']}{signature(op)}: ..." for op in ops() if not op.get("method")]
    ruff = shutil.which("ruff")
    if ruff is None:
        message = "ruff is not on PATH; run this inside the pixi environment"
        raise RuntimeError(message)
    done = subprocess.run(  # noqa: S603
        [ruff, "format", "--stdin-filename", str(STUB), "-"],
        input="\n".join(lines),
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def current() -> str:
    text = STUB.read_text()
    return text[text.index(MARK) :]


def main() -> None:
    text = STUB.read_text()
    start = text.index("__all__ = [")
    end = text.index("]", start) + 1
    exports = "__all__ = [\n" + "".join(f'    "{name}",\n' for name in sorted(kata.__all__)) + "]"
    STUB.write_text(text[:start] + exports + text[end : text.index(MARK)] + generated())


if __name__ == "__main__":
    main()
