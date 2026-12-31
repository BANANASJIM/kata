"""Translate core events into the append-only session record."""

from __future__ import annotations

from contextlib import suppress
from threading import Lock
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from kata.core import events, packing
from kata.core.value import Geometry
from kata.kernels import native

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

_parts: WeakKeyDictionary[Geometry, native.Part] = WeakKeyDictionary()
_calls: dict[object, int] = {}
_lock = Lock()
_installed = False


def _part(geometry: Geometry) -> native.Part:
    with _lock:
        cached = _parts.get(geometry)
    if cached is not None:
        return cached
    mesh = packing.from_geometry(geometry)
    part = native.Part(**{k: mesh[k] for k in ("positions", "indices", "normals", "uvs") if k in mesh})
    with _lock:
        return _parts.setdefault(geometry, part)


def _model(values: Mapping[str, Any]) -> dict[str, native.Part]:
    parts = {}
    for slot, value in values.items():
        if isinstance(value, Geometry) and len(value.face.get("size", ())):
            with suppress(Exception):
                parts[slot] = _part(value)
    return parts


def _known(character: Any) -> tuple[dict[str, native.Part] | None, dict[str, list[str]]]:
    """The model, when no step has to run for it, and otherwise the slots that lack a value, to add to the arguments."""
    evaluation = character._evaluation  # noqa: SLF001
    values = evaluation.known_values()
    if missing := sorted(evaluation.finals.keys() - values.keys()):
        return None, {"uncomputed": missing}
    return _model(values), {}


def _finish(handle: int, kind: str, payload: Mapping[str, Any], output: dict[str, native.Part] | None = None) -> None:
    changed: list[str] = []
    warnings: list[str] = []
    error = None
    png = None
    try:
        if kind in ("view.rendered", "view.sheet"):
            png = payload["png"]
        elif "error" in payload:
            error = str(payload["error"])
        elif kind == "change.ended":
            after = payload["after"]
            changed = list(after.receipt.touched)
            warnings = list(after.receipt.warnings)
            output = _model(after.values)
    finally:
        native.record_ended(
            handle,
            output,
            saved=kind == "native.saved",
            dry=False,
            changed=changed,
            warnings=warnings,
            png=png,
            error=error,
        )


def _listen(kind: str, payload: Mapping[str, Any]) -> None:
    if not native.record_active():
        return
    if kind == "change.started":
        before, uncomputed = _known(payload["before"])
        inputs = [] if before is None else [before]
        handle = native.record_began(payload["op"], inputs, {**payload["args"], **uncomputed})
        if handle is not None:
            with _lock:
                _calls[payload["token"]] = handle
        return
    output = None
    if kind == "change.ended":
        with _lock:
            handle = _calls.pop(payload["token"], None)
    elif kind == "view.rendered":
        args = {key: payload[key] for key in ("camera", "size")}
        handle = native.record_began("render", [_model(payload["values"])], args)
    elif kind == "view.sheet":
        handle = native.record_began("sheet", [_model(values) for values in payload["models"]], payload["args"])
    elif kind in ("native.saved", "native.opened"):
        op = "save" if kind == "native.saved" else "open"
        output, uncomputed = _known(payload["character"])
        handle = native.record_began(op, [], {"folder": payload["folder"], **uncomputed})
    else:
        return
    if handle is not None:
        _finish(handle, kind, payload, output)


def install() -> None:
    global _installed  # noqa: PLW0603
    with _lock:
        if not _installed and native.record_active():
            events.subscribe(_listen)
            _installed = True


def note(
    text: str,
    *,
    detail: str | None = None,
    images: Sequence[str | Path] | None = None,
    ask: bool = False,
    done: bool = False,
) -> None:
    """Mark the current model on the timeline, optionally attaching images or asking for review."""
    if native.record_active():
        native.record_note(text, detail=detail, images=images or (), ask=ask, done=done)
