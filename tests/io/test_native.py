"""The native format: recipe and store written to a folder and read back."""

import shutil
from pathlib import Path

import kata
from tests.core import toy


def test_a_saved_character_opens_from_its_cache_without_running(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path).apply(toy.scale, "B", id="longer", factor=2)
    kata.save(c, tmp_path / "saved")
    toy.CALLS.clear()
    opened = kata.open(tmp_path / "saved", c.library)
    assert opened.recipe == c.recipe
    assert toy.xs(opened["M"]) == [0.8, 20.8]
    assert toy.CALLS == []
    assert (tmp_path / "saved" / "recipe.json").read_text().startswith("{")


def test_without_its_cache_a_character_rebuilds_and_keeps_frozen_values_and_large_parameters(tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415

    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=np.array([1.0, 2.0]))
    c = c.freeze("follow").apply(toy.scale, "B", id="longer", factor=2)
    kata.save(c, tmp_path / "saved")
    shutil.rmtree(tmp_path / "saved" / "cache")
    opened = kata.open(tmp_path / "saved", c.library)
    assert toy.xs(opened["M"]) == toy.xs(c["M"]) == [1.8, 12.8]
    assert toy.xs(opened.unfreeze("follow")["M"]) == [1.8, 22.8]


def test_a_cache_written_by_another_kata_is_not_used(tmp_path: Path) -> None:
    c = toy.bone_and_muscle(tmp_path)
    kata.save(c, tmp_path / "saved")
    (tmp_path / "saved" / "cache" / "written-by").write_text("0.0.0")
    toy.CALLS.clear()
    assert toy.xs(kata.open(tmp_path / "saved", c.library)["M"]) == [0.8, 10.8]
    assert toy.CALLS == ["bind", "follow", "shift"]
