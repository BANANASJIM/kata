"""Sequential connection changes should carry the same contour as a single retarget."""

from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_muscle_connections import linked
from tests.legacy.test_muscle_shape import scene
from tests.legacy.test_replay_local import reload


@pytest.mark.parametrize("first", ["rim", "patch0", "origin"])
@pytest.mark.parametrize("detach", [False, True])
def test_sequential_retarget_rotates_the_current_shape(first: str, tmp_path: Path, *, detach: bool) -> None:
    if first == "rim":
        body = scene()
        body = body.with_part("spare", body.part("lower"))
        link = {"id": first, "support": "lower", "point_ids": [41, 42, 43, 44]}
        bound = kata.edit_connection(body, "muscle", link)
    else:
        other = "patch1" if first == "patch0" else "insertion"
        bound = kata.edit_connection(linked(first), "muscle", {"id": other, "detach": True})
    turn = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    lower = bound.part("lower").positions
    moved = kata.deform(bound, displacements={"lower": lower @ turn.T - lower})
    expected = moved.part("muscle").positions
    split = kata.edit_connection(moved, "muscle", {"id": first, "split": "tip", "point_ids": [41, 42]})
    changed = kata.edit_connection(split, "muscle", {"id": first, "support": "spare"})
    change = {"id": "tip", "detach": True} if detach else {"id": "tip", "support": "spare"}
    rebound = reload(kata.edit_connection(changed, "muscle", change), tmp_path)
    np.testing.assert_allclose(rebound.part("muscle").positions, expected, atol=1e-6)
    spare = rebound.part("spare").positions
    rotated = kata.deform(rebound, displacements={"spare": spare @ turn.T - spare})
    np.testing.assert_allclose(rotated.part("muscle").positions, expected @ turn.T, atol=1e-6)
