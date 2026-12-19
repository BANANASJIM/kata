"""Bringing an asset into a character."""

from kata.core.algorithm import register
from kata.core.value import Data, Geometry, Image, Skeleton


@register(id="load")
def load(value: Geometry | Skeleton | Image | Data) -> Geometry | Skeleton | Image | Data:
    """Give back the value as it is. A step that loads an asset names the asset as `value`."""
    return value
