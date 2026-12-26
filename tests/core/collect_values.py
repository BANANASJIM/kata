"""A published algorithm whose result exposes the iteration order of a keyed input."""

from kata.core.value import Data


def collect_values(*, items: dict[str, Data]) -> Data:
    return Data([item.value for item in items.values()])
