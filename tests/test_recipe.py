from typing import Any

import numpy as np

import kata
from tests.synthetic import face

DRIVER = "head.face"
INK = "eye.L.ink"


def liner(rows: int) -> dict[str, Any]:
    return {
        "driver": DRIVER,
        "rows": [{"curve": "eye.L.upper", "offsets": [[0, 0.0005 * v, 0.0003]], "v": v} for v in range(rows)],
    }


def bound() -> kata.Character:
    lid = {"at": {"landmark": [DRIVER, "eye.L.upper"]}, "extent": 0.02}
    ch = kata.sculpt(face(), DRIVER, "lid", {"grab": [0, 0.001, 0]}, lid).value
    return kata.layer_bind(ch, INK, liner(3)).value


def sculpt_row(ch: kata.Character) -> dict[str, Any]:
    return dict(next(row for row in kata.recipe(ch, DRIVER)["steps"] if row["op"] == "sculpt@1"))


def test_recipe_lists_steps_and_who_reads_whom() -> None:
    ch = bound()
    rows = kata.recipe(ch, INK)["steps"]
    assert [(row["step"], row["op"], row["reads"]) for row in rows] == [("layer_bind#0", "layer_bind@1", [DRIVER])]
    assert kata.recipe(ch, DRIVER)["read_by"] == [INK]
    every = kata.recipe(ch)
    assert every["parts"][INK] == ["layer_bind#0 layer_bind@1"]
    assert [INK, DRIVER] in every["reads"]


def test_revising_the_driver_replays_its_readers() -> None:
    ch = bound()
    row = sculpt_row(ch)
    layers = row["params"]["layers"]
    layers[0]["brush"]["grab"] = [0, 0.003, 0]
    preview = kata.revise(ch, DRIVER, row["step"], {"layers": layers}, dry_run=True)
    assert not kata.diff(preview, ch).changed
    assert f"{INK}:layer_bind#0" in preview.receipt["replay"]["rebuilt"]
    revised = kata.revise(ch, DRIVER, row["step"], {"layers": layers})
    assert revised.receipt["diff"] == preview.receipt["diff"]
    rebound = kata.layer_bind(revised, INK)
    assert not kata.diff(rebound, revised).changed
    assert not np.array_equal(revised.part(INK).positions, ch.part(INK).positions)


def test_a_revised_generator_changes_its_part_and_back() -> None:
    ch = bound()
    fewer = kata.revise(ch, INK, "layer_bind#0", {"layer": {"rows": liner(2)["rows"]}})
    assert len(fewer.part(INK).positions) * 3 == len(ch.part(INK).positions) * 2
    again = kata.revise(fewer, INK, "layer_bind#0", {"layer": {"rows": liner(3)["rows"]}})
    assert not kata.diff(again, ch).changed
