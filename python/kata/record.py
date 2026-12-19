"""Translate core events into the append-only session record."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from kata import events, packing
from kata.kernels import native
from kata.value import Geometry

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

_parts: WeakKeyDictionary[Geometry, native.Part] = WeakKeyDictionary()
_calls: dict[object, int] = {}


def _part(geometry: Geometry) -> native.Part:
    if geometry not in _parts:
        mesh = packing.from_geometry(geometry)
        _parts[geometry] = native.Part(**{k: mesh[k] for k in ("positions", "indices", "normals", "uvs") if k in mesh})
    return _parts[geometry]


def _model(values: Mapping[str, Any]) -> dict[str, native.Part]:
    return {slot: _part(value) for slot, value in values.items() if isinstance(value, Geometry)}


def _finish(payload: Mapping[str, Any]) -> None:
    handle = _calls.pop(payload["token"], None)
    if handle is None:
        return
    output = None
    changed: list[str] = []
    warnings: list[str] = []
    error = payload.get("error")
    if error is None:
        after = payload["after"]
        receipt = after.receipt
        changed = [*receipt.created, *receipt.changed, *receipt.removed]
        warnings = list(receipt.warnings)
        output = _model(after.values)
    native.record_ended(
        handle,
        output,
        saved=False,
        dry=False,
        changed=changed,
        warnings=warnings,
        png=None,
        error=str(error) if error is not None else None,
    )


def _listen(kind: str, payload: Mapping[str, Any]) -> None:
    if not native.record_active():
        return
    if kind == "change.started":
        handle = native.record_began(payload["op"], [_model(payload["before"].values)], payload["args"])
        if handle is not None:
            _calls[payload["token"]] = handle
    elif kind == "change.ended":
        _finish(payload)
    elif kind in ("native.saved", "native.opened", "view.rendered"):
        model = _model(payload["values"])
        render = kind == "view.rendered"
        saved = kind == "native.saved"
        op = "render" if render else "save" if saved else "open"
        args = {k: payload[k] for k in ("camera", "size")} if render else {"folder": payload["folder"]}
        handle = native.record_began(op, [model] if render else [], args)
        if handle is not None:
            native.record_ended(
                handle,
                None if render else model,
                saved=saved,
                dry=False,
                changed=[],
                warnings=[],
                png=payload.get("png"),
                error=None,
            )


def install() -> None:
    if native.record_active():
        events.subscribe(_listen)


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
        native.record_note(text, detail=detail, images=[str(path) for path in images or ()], ask=ask, done=done)
