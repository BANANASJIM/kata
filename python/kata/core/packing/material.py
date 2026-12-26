"""Image bindings in structured materials."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator


def image_bindings(node: Any) -> Iterator[Mapping[str, Any]]:
    """Yield texture bindings, including those nested inside toon settings."""
    if isinstance(node, Mapping):
        if isinstance(node.get("image"), str) and node["image"]:
            yield node
            return
        for key in sorted(node):
            yield from image_bindings(node[key])
    elif isinstance(node, list | tuple):
        for item in node:
            yield from image_bindings(item)
