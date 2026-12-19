"""Making one geometry follow another."""

from typing import Any

from kata.algorithm import register
from kata.kernels import native
from kata.value import Data, Geometry


@register(id="bind")
def bind(driven: Geometry, support: Geometry, *, point_ids: Any = None) -> Data:
    """Capture where points of `driven` sit on `support`: for each, the nearest triangle and the offset from it.

    `point_ids` are stable IDs of the driven points to capture; None captures every point. The binding is read
    by `follow`.
    """
    chosen = driven.point["id"] if point_ids is None else point_ids
    patch = {"support": "support", "point_ids": [int(point) for point in chosen]}
    return Data(native.bind(driven.mesh(), [support.mesh()], [patch]))


@register(id="follow", live=("support",))
def follow(driven: Geometry, binding: Data, support: Geometry) -> tuple[Geometry, dict[str, Any]]:
    """Carry `driven` with `support` from where the binding captured them.

    Captured points keep their place on their triangles; the rest of each connected shell moves with them.
    `driven` is the geometry as it was captured, so this step comes right after the bind on the driven slot,
    and reads the support live.
    """
    position, report = native.follow(driven.mesh(), [support.mesh()], binding.value)
    return driven.replace(point={"position": position}), report
