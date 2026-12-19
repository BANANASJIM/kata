"""Solving for where soft bodies rest."""

from typing import Any

import numpy as np

from kata.algorithm import register
from kata.kernels import native
from kata.value import Data, Geometry


@register(id="soft_solve")
def soft_solve(body: Geometry, obstacle: Geometry, *, settings: Any) -> tuple[Data, dict[str, Any]]:
    """Balance a soft `body` against a pinned `obstacle` and give where its points come to rest.

    `settings` are the solver's, with the two bodies named `body` and `obstacle`. The result holds
    `position`, one row per point of `body`, and is written back to a geometry by a later step.
    """
    solved = native.soft_solve(settings, {"body": body.mesh(), "obstacle": obstacle.mesh()})
    rest = np.asarray(solved["bodies"]["body"]["positions_m"], dtype=np.float32)
    report = {key: item for key, item in solved.items() if key != "bodies"}
    return Data({"ids": "point"}, {"id": body.point["id"], "position": rest}), report
