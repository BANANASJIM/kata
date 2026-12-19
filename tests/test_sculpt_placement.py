"""A script works on a sculpted object where its supports have carried it."""

from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.test_connections import reopen
from tests.test_object_follow import assembly, field, link, plate
from tests.test_placement_steps import same


def supported(*, cover: bool) -> kata.Character:
    source = assembly().with_part("other", plate(0.3))
    for reader, support in [("end", "base"), ("tip", "end")]:
        if cover:
            source = kata.body_cover(source, reader, {"supports": [support], "reach_m": 0.03}).value
        else:
            source = link(source, reader, support)
    # Give even a first refill an earlier step to revise.
    return kata.deform(source, field(["base"], move=[0.001, 0, 0])).value


def refilled(c: kata.Character) -> kata.Character:
    for name in c.parts():
        for step in kata.recipe(c, name)["steps"]:
            if step["op"].startswith(("deform@", "sculpt@")) and step["replayable"] and step["params"]:
                updated = kata.revise(c, name, step["step"], {}).value
                same(c, updated)
                c = updated
    return c


@pytest.mark.parametrize(
    ("detail", "targets"),
    [
        ("end", ["end"]),
        ("end", ["end", "other"]),
        ("end", ["end", "tip"]),
        ("tip", ["end", "tip"]),
        ("base", ["base", "end"]),
        ("base", ["base", "tip"]),
        ("end", ["base", "tip"]),
    ],
)
@pytest.mark.parametrize("cover", [True, False])
def test_sculpt_script_motion_and_refill_in_every_order(
    tmp_path: Path, detail: str, targets: list[str], *, cover: bool
) -> None:
    source = supported(cover=cover)
    chain = ["base", "end", "tip"]
    first = min(chain.index(p) for p in targets if p in chain)
    affected = set(targets).union(chain[first:])
    for order in permutations(["sculpt", "script", "motion", "refill"]):
        c = source
        expected = {p: c.part(p).positions.astype(float) for p in c.parts()}
        for op in order:
            if op == "sculpt":
                grab = [0, 0.002, 0]
                c = kata.sculpt(c, detail, "lift", {"grab": grab}, {}).value
                for p in chain[chain.index(detail) :]:
                    expected[p] += grab
            elif op == "script":
                delta = [0.003, 0, 0]
                c = kata.deform(c, displacements={p: [delta] * 4 for p in targets}).value
                # Each descendant follows its nearest selected ancestor once.
                for p in affected:
                    expected[p] += delta
            elif op == "motion":
                turn = {"axis": [0, 0, 1], "degrees": 90}
                c = kata.deform(c, field(["base"], turn=turn, move=[0, 0.01, 0])).value
                for p in chain:
                    x, y, z = expected[p].T
                    expected[p] = np.column_stack((-y, x + 0.01, z))
            else:
                c = refilled(reopen(c, tmp_path))
            for name, positions in expected.items():
                np.testing.assert_allclose(
                    c.part(name).positions, positions, atol=5e-7, err_msg=f"{order}, {op}, {name}"
                )
        refilled(c)
        refilled(reopen(c, tmp_path))


@pytest.mark.parametrize("multiple", [False, True])
def test_script_on_one_point_keeps_the_rest_of_the_cover(tmp_path: Path, *, multiple: bool) -> None:
    c = kata.body_cover(assembly(), "end", {"supports": ["base"], "reach_m": 0.03}).value
    c = kata.sculpt(c, "end", "corner", {"grab": [0, 0, 0.002]}, {"faces": [0]}).value
    shoulders = kata.deform(c, field(["base", "tip"], move=[0, 0.01, 0]))
    shift = np.zeros((4, 3))
    shift[0, 2] = 0.001
    edits = {"end": shift}
    if multiple:
        edits["tip"] = np.full_like(shift, 0.001)
    for start in (shoulders.value, reopen(shoulders.value, tmp_path)):
        result = kata.deform(start, displacements=edits).value
        np.testing.assert_allclose(result.part("end").positions, start.part("end").positions + shift, atol=1e-7)
        refilled(reopen(result, tmp_path))


@pytest.mark.parametrize("hand_first", [False, True])
def test_a_local_edit_cannot_hide_motion_after_a_sculpt(tmp_path: Path, *, hand_first: bool) -> None:
    c = kata.body_cover(assembly(), "end", {"supports": ["base"], "reach_m": 0.03}).value
    c = kata.sculpt(c, "end", "lift", {"grab": [0, 0, 0.002]}, {}).value
    for by_hand in (hand_first, not hand_first):
        if by_hand:
            part = c.part("end")
            c = c.with_part("end", part.replace(positions=part.positions + np.array([0, 0, 0.003])))
        else:
            c = kata.deform(c, field(["base"], move=[0, 0.01, 0])).value
    after = kata.deform(reopen(c, tmp_path), displacements={"end": [[0.001, 0, 0]] * 4}).value
    np.testing.assert_allclose(
        after.part("end").positions, c.part("end").positions + np.array([0.001, 0, 0]), atol=1e-7
    )
    refilled(reopen(after, tmp_path))
