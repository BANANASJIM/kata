import numpy as np
import pytest
from examples.contacts import contacts

from kata import legacy as kata

CORNERS = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
BOX_FACES = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
             [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]  # fmt: skip


def box(low: list[float], high: list[float]) -> kata.Part:
    return kata.Part(np.array(low) + CORNERS * (np.array(high) - low), BOX_FACES)


def test_untouched_shell_hit_by_a_moving_neighbor_and_restore() -> None:
    fixed = kata.Part(
        [[0, 0, 0], [2, 0, 0], [0, 2, 0], [4, 0, 0], [6, 0, 0], [4, 2, 0]],
        [[0, 1, 2], [3, 4, 5]],
    )
    crossing = kata.Part([[4.2, 0.1, -1], [4.5, 0.5, 1], [4.1, 0.4, 1]], [[0, 1, 2]])
    after = kata.Character().with_part("pair", fixed).with_part("moving", crossing)
    before = after.with_part("moving", crossing.replace(positions=crossing.positions + 8))
    [added] = [row for row in contacts(before, after, "pair") if row["added"]]
    assert added["a"] == ("pair", int(fixed.point_ids[3:].min()))
    assert added["b"][0] == "moving"
    assert added["added"] == [(1, 0)]
    assert added["after"]["a_to_b"]["inside"] is None
    assert added["after"]["b_to_a"]["inside"] is None
    [cleared] = [row for row in contacts(after, before, "pair") if row["removed"]]
    assert cleared["removed"] == added["added"]
    [existing] = [row for row in contacts(after, after, "pair") if row["kept"]]
    assert existing["kept"] == added["added"]


def test_containment_needs_the_reverse_probe_and_has_no_crossings() -> None:
    c = kata.Character().with_part("outer", box([-1] * 3, [1] * 3)).with_part("inner", box([0] * 3, [0.1] * 3))
    _, row = contacts(c, c, "outer")
    after = row["after"]
    assert not after["crossing"]
    assert after["a_to_b"]["inside"] == 0
    reverse = after["b_to_a"]
    assert reverse["all_inside"]
    assert reverse["inside"] == 8
    assert reverse["depth_m"] == pytest.approx(1)
    assert reverse["point_id"] == c.part("inner").point_ids[0]
    assert np.linalg.norm(reverse["closest_m"]) == pytest.approx(1)


def test_no_matching_sites_after_a_topology_change() -> None:
    part = box([0] * 3, [1] * 3)
    c = kata.Character().with_part("p", part)
    changed = c.with_part("p", part.replace(indices=part.indices[::-1]))
    with pytest.raises(ValueError, match="different triangles"):
        list(contacts(c, changed, "p"))


def test_inward_target_is_not_treated_as_an_outward_solid() -> None:
    outer = box([-1] * 3, [1] * 3)
    c = kata.Character().with_part("outer", outer.replace(indices=outer.indices[:, ::-1]))
    c = c.with_part("inner", box([0] * 3, [0.1] * 3))
    _, row = contacts(c, c, "outer")
    assert row["after"]["b_to_a"]["inside"] is None
