"""Bringing an asset into a character."""

from kata.core.algorithm import register
from kata.core.value import Data, Geometry, Image, Skeleton


@register(id="load", parallel=True)
def load(value: Geometry | Skeleton | Image | Data) -> Geometry | Skeleton | Image | Data:
    """Ingest an initial Library or external value into a slot at branch start; returns `value` unchanged.

    Pass an `Asset` as `value` in a recipe; prefer live downstream steps over re-importing snapshots mid-recipe.
    """
    return value
