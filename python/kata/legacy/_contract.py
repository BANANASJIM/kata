"""Functions, docstrings and type stubs derived from the op contract, `kata.spec(name)`."""

import functools
from collections.abc import Callable, Iterable, MutableMapping
from typing import Any

from kata import _kata

type Schema = dict[str, Any]


def ops() -> list[Schema]:
    return [_kata.spec(name) for name in _kata.spec()["ops"]]


def annotation(schema: Schema, *, out: bool) -> str:  # noqa: C901, PLR0911, PLR0912
    if "anyOf" in schema:
        options = dict.fromkeys(annotation(option, out=out) for option in schema["anyOf"])
        return " | ".join(options)
    if "kata" in schema:
        return str(schema["kata"])
    if "enum" in schema:
        return "str"
    kind = schema.get("type")
    if kind == "null":
        return "None"
    if kind == "boolean":
        return "bool"
    if kind == "integer":
        return "int"
    if kind == "number":
        return "float"
    if kind == "string":
        return {"bytes": "bytes", "path": "str | PathLike[str]"}.get(schema.get("format", ""), "str")
    if kind == "array":
        if "dtype" in schema:
            if not out:
                return "ArrayLike"
            dtype = schema["dtype"]
            return "NDArray[Any]" if dtype == "any" else f"NDArray[np.{dtype}]"
        if "prefixItems" in schema:
            items = [annotation(item, out=out) for item in schema["prefixItems"]]
            if not out and len(set(items)) == 1:
                return f"Sequence[{items[0]}]"
            return f"tuple[{', '.join(items)}]"
        item = annotation(schema["items"], out=out)
        return f"list[{item}]" if out else f"Sequence[{item}]"
    if kind == "object":
        value = annotation(schema["additionalProperties"], out=out) if "additionalProperties" in schema else "Any"
        return f"dict[str, {value}]" if out else f"Mapping[str, {value}]"
    return "Any"


def docstring(op: Schema) -> str:
    lines = [op["signature"], "", op["summary"], ""]
    for name, schema in op["input_schema"]["properties"].items():
        kind = annotation(schema, out=False)
        unit = f"; {schema['unit']}" if "unit" in schema else ""
        default = f" = {schema['default']!r}" if "default" in schema else ""
        lines.append(f"{name} ({kind}{unit}){default}: {schema['description']}")
    lines.append(f"Returns {annotation(op['output_schema'], out=True)}.")
    if op["errors"]:
        lines.append(f"Errors (KataError.code): {', '.join(op['errors'])}.")
    for example in op.get("examples", []):
        lines += ["", "Example:", *(f"    {line}" for line in example.splitlines())]
    lines += ["", f'kata.spec("{op["name"]}") has the full contract.']
    return "\n".join(lines)


def document(namespace: MutableMapping[str, Any], specs: Iterable[Schema]) -> None:
    """Give each op function in namespace its docstring from the contract."""
    for op in specs:
        function = namespace.get(op["name"])
        if op.get("method") or not callable(function) or isinstance(function, type):
            continue
        namespace[op["name"]] = documented(function, docstring(op))


def documented(function: Callable[..., Any], doc: str) -> Callable[..., Any]:
    @functools.wraps(function)
    def call(*args: object, **kwargs: object) -> Any:  # noqa: ANN401
        return function(*args, **kwargs)

    call.__doc__ = doc
    return call


def generate(namespace: MutableMapping[str, Any], specs: Iterable[Schema]) -> None:
    """Add a function to _kata and namespace for each op the native module serves only by name."""
    for op in specs:
        if op.get("method") or hasattr(_kata, op["name"]):
            continue
        function = generated(op)
        setattr(_kata, op["name"], function)
        _kata.__all__.append(op["name"])
        namespace[op["name"]] = function


def generated(op: Schema) -> Callable[..., Any]:
    """A plain function with the op's signature, so calls bind and fail like any Python function."""
    defaults: dict[str, Any] = {"_call": _kata._call}  # noqa: SLF001
    parameters: list[str] = []
    starred = False
    names = list(op["input_schema"]["properties"])
    for index, (name, schema) in enumerate(op["input_schema"]["properties"].items()):
        if schema.get("keyword_only") and not starred:
            parameters.append("*")
            starred = True
        if "default" in schema:
            defaults[f"_{index}"] = schema["default"]
            parameters.append(f"{name}=_{index}")
        else:
            parameters.append(name)
    arguments = ", ".join(f"{name!r}: {name}" for name in names)
    source = f"def {op['name']}({', '.join(parameters)}):\n    return _call({op['name']!r}, {{{arguments}}})\n"
    exec(source, defaults)  # noqa: S102
    function: Callable[..., Any] = defaults[op["name"]]
    function.__module__ = _kata.__name__
    return function
