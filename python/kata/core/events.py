"""Synchronous observation of core operations."""

from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import Any

type Listener = Callable[[str, Mapping[str, Any]], None]
_listeners: list[Listener] = []


def subscribe(listener: Listener) -> Callable[[], None]:
    _listeners.append(listener)

    def unsubscribe() -> None:
        with suppress(ValueError):
            _listeners.remove(listener)

    return unsubscribe


def has_listeners() -> bool:
    return bool(_listeners)


def emit(kind: str, payload: Mapping[str, Any]) -> None:
    for listener in tuple(_listeners):
        with suppress(Exception):
            listener(kind, payload)
