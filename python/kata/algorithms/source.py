"""Bring an asset or a value into a character."""

from kata.core.algorithm import register
from kata.core.value import Data, Geometry, Image, Skeleton


@register(id="load", parallel=True)
def load(value: Geometry | Skeleton | Image | Data) -> Geometry | Skeleton | Image | Data:
    """Start a character or a branch of its recipe from a Library asset or a value, put into a slot unchanged.

    Pass an `Asset` as `value` in a recipe; prefer live downstream steps over re-importing snapshots mid-recipe.
    """
    return value
