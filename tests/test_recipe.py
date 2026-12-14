from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.synthetic import face

DRIVER = "head.face"
INK = "eye.L.ink"


def liner(rows: int) -> dict[str, Any]:
    return {
        "driver": DRIVER,
        "rows": [{"curve": "eye.L.upper", "offsets": [[0, 0.0005 * v, 0.0003]], "v": v} for v in range(rows)],
    }


def lid(by: list[float]) -> tuple[dict[str, Any], dict[str, Any]]:
    return {"grab": by}, {"at": {"landmark": [DRIVER, "eye.L.upper"]}, "extent": 0.02}


def edited() -> tuple[kata.Character, list[int]]:
    ch = kata.sculpt(face(), DRIVER, "lid", *lid([0, 0.001, 0])).value
    ch = kata.layer_bind(ch, INK, liner(3)).value
    ink = ch.part(INK)
    rows = [1, len(ink.positions) - 1]
    moved = ink.positions.copy()
    moved[rows] += np.float32(0.0004)
    return ch.with_part(INK, ink.replace(positions=moved)), rows


def sculpt_step(ch: kata.Character) -> str:
    return str(next(row["step"] for row in kata.recipe(ch, DRIVER)["steps"] if row["op"] == "sculpt@1"))


def test_recipe_lists_steps_and_who_reads_whom() -> None:
    ch, _ = edited()
    rows = kata.recipe(ch, INK)["steps"]
    assert [(row["step"], row["op"], row["reads"]) for row in rows] == [
        ("layer_bind#0", "layer_bind@1", [DRIVER]),
        ("edit#1", "edit@1", []),
    ]
    assert rows[1]["stash"] == {"points": 2}
    assert kata.recipe(ch, DRIVER)["read_by"] == [INK]
    every = kata.recipe(ch)
    assert every["parts"][INK] == ["layer_bind#0 layer_bind@1", "edit#1 edit@1"]
    assert [INK, DRIVER] in every["reads"]


def test_revising_the_driver_replays_its_readers_with_their_edits() -> None:
    ch, rows = edited()
    layers = next(row for row in kata.recipe(ch, DRIVER)["steps"] if row["op"] == "sculpt@1")["params"]["layers"]
    layers[0]["brush"]["grab"] = [0, 0.003, 0]
    preview = kata.revise(ch, DRIVER, sculpt_step(ch), {"layers": layers}, dry_run="exact")
    assert not kata.diff(preview, ch).changed
    assert f"{INK}:edit#1" in preview.receipt["replay"]["rebuilt"]
    revised = kata.revise(ch, DRIVER, sculpt_step(ch), {"layers": layers})
    assert revised.receipt["diff"] == preview.receipt["diff"]
    assert revised.receipt["replay"]["notes"][f"{INK}:edit#1"]["applied"] == 2
    plain = kata.layer_bind(revised, INK, liner(3)).part(INK).positions
    offsets = revised.part(INK).positions - plain
    np.testing.assert_allclose(np.linalg.norm(offsets[rows], axis=1), 0.0004 * np.sqrt(3), rtol=1e-4)
    assert np.abs(np.delete(offsets, rows, axis=0)).max() == 0


def test_a_removed_row_orphans_its_edit_and_restoring_it_brings_the_edit_back(tmp_path: Path) -> None:
    ch, _ = edited()
    fewer = kata.revise(ch, INK, "layer_bind#0", {"layer": {"rows": liner(2)["rows"]}})
    notes = fewer.receipt["replay"]["notes"][f"{INK}:edit#1"]
    assert (notes["applied"], len(notes["orphans"]), fewer.receipt["orphans"]) == (1, 1, 1)
    assert "orphan" in fewer.receipt.summary()
    fewer.save(tmp_path / "fewer.glb")
    loaded, _ = kata.load(tmp_path / "fewer.glb")
    again = kata.revise(loaded, INK, "layer_bind#0", {"layer": {"rows": liner(3)["rows"]}})
    np.testing.assert_array_equal(again.part(INK).positions, ch.part(INK).positions)


def test_a_frozen_layer_ignores_its_driver_and_reports_what_it_hides() -> None:
    ch, _ = edited()
    frozen = kata.revise(ch, INK, "edit#1", freeze=True)
    layers = next(row for row in kata.recipe(ch, DRIVER)["steps"] if row["op"] == "sculpt@1")["params"]["layers"]
    layers[0]["brush"]["grab"] = [0, 0.003, 0]
    revised = kata.revise(frozen, DRIVER, sculpt_step(ch), {"layers": layers})
    np.testing.assert_array_equal(revised.part(INK).positions, ch.part(INK).positions)
    assert revised.receipt["replay"]["masked"] == {f"{INK}:edit#1": [f"{INK}:layer_bind#0"]}
    with pytest.raises(kata.KataError, match="no step"):
        kata.revise(ch, INK, "edit#9")


def test_a_revised_generator_changes_its_part_and_back() -> None:
    ch = kata.layer_bind(face(), INK, liner(3)).value
    fewer = kata.revise(ch, INK, "layer_bind#0", {"layer": {"rows": liner(2)["rows"]}})
    assert len(fewer.part(INK).positions) * 3 == len(ch.part(INK).positions) * 2
    again = kata.revise(fewer, INK, "layer_bind#0", {"layer": {"rows": liner(3)["rows"]}})
    assert not kata.diff(again, ch).changed
