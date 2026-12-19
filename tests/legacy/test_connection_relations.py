from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_connections import reopen
from tests.legacy.test_object_follow import assembly, field, plate
from tests.legacy.test_recipe_file import installed, register

COUNT = 5


def ladder(close: float | None = None) -> kata.Part:
    """Three rows of points along x at z = 0, 0.01 and 0.02, joined by triangles."""
    xs = np.linspace(-0.02, 0.02, COUNT)
    positions = np.array([[x, 0, 0.01 * z] for z in range(3) for x in xs])
    faces = []
    for z in range(2):
        for x in range(COUNT - 1):
            p, q = z * COUNT + x, (z + 1) * COUNT + x
            faces += [[p, p + 1, q + 1], [p, q + 1, q]]
    morphs = None
    if close is not None:
        delta = np.zeros_like(positions)
        delta[COUNT : 2 * COUNT, 2] = close
        morphs = {"close": kata.Morph(delta)}
    return kata.Part(positions, faces, morphs=morphs)


def held(
    close: float | None = None, assets: tuple[Path, pytest.MonkeyPatch] | None = None
) -> tuple[kata.Character, list[int], list[int]]:
    """A ladder whose first row rests on base and whose second row rides on lid, from assets when given."""
    c = kata.Character().with_part("base", plate(y=-0.005)).with_part("lid", plate(y=-0.005))
    c = c.with_part("zip", ladder(close))
    if assets:
        c = installed(c, register(*assets, c))
    ids = c.part("zip").point_ids.tolist()
    a, b = ids[:COUNT], ids[COUNT : 2 * COUNT]
    c = kata.edit_connection(c, "zip", {"id": "low", "support": "base", "point_ids": a}).value
    c = kata.edit_connection(c, "zip", {"id": "high", "support": "lid", "point_ids": b}).value
    return c, a, b


def rows(c: kata.Character, name: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    part = c.part("zip")
    z = part.positions[:, 2] + (part.morphs[name].positions[:, 2] if name else 0)
    return z[:COUNT], z[COUNT : 2 * COUNT]


def lift(c: kata.Character, by: float) -> kata.Character:
    return kata.deform(c, field(["lid"], move=[0, 0, by])).value


def test_weight_follows_a_share_and_can_change_later() -> None:
    c = assembly()
    ids = c.part("end").point_ids.tolist()
    c = kata.edit_connection(c, "end", {"id": "base", "support": "base", "point_ids": ids, "weight": 0.25}).value
    [row] = kata.connections(c, "end")["connections"]
    assert row["weight"] == 0.25
    moved = kata.deform(c, field(["base"], move=[0, 0.02, 0]))
    np.testing.assert_allclose(moved.part("end").positions[:, 1], c.part("end").positions[:, 1] + 0.005, atol=1e-7)
    full = kata.edit_connection(moved, "end", {"id": "base", "weight": 1})
    np.testing.assert_allclose(full.part("end").positions[:, 1], c.part("end").positions[:, 1] + 0.02, atol=1e-7)
    assert "weight" not in kata.connections(full, "end")["connections"][0]
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        kata.edit_connection(c, "end", {"id": "base", "weight": 2})


def test_inherited_morph_rebuilds_from_the_support_and_plays_with_its_expression(tmp_path: Path) -> None:
    base = plate()
    blink = np.zeros_like(base.positions)
    blink[:, 1] = 0.01
    c = assembly().with_part("base", base.replace(morphs={"blink": kata.Morph(blink)}))
    c = c.with_mapping({"expressions": {"blink": [{"part": "base", "morph": "blink", "weight": 1.0}]}})
    ids = c.part("end").point_ids.tolist()
    edit = kata.edit_connection(c, "end", {"id": "base", "support": "base", "point_ids": ids, "morphs": True})
    assert edit.receipt["expressions"] == ["blink"]
    linked = edit.value
    np.testing.assert_allclose(linked.part("end").morphs["blink"].positions[:, 1], 0.01, atol=1e-7)
    assert {"part": "end", "morph": "blink", "weight": 1.0} in linked.mapping["expressions"]["blink"]
    moved = reopen(kata.deform(linked, field(["base"], move=[0.01, 0, 0])).value, tmp_path)
    np.testing.assert_allclose(moved.part("end").morphs["blink"].positions[:, 1], 0.01, atol=1e-6)
    np.testing.assert_allclose(moved.part("end").positions[:, 0], c.part("end").positions[:, 0] + 0.01, atol=1e-7)
    with pytest.raises(ValueError, match="no morph wink"):
        kata.edit_connection(c, "end", {"id": "base", "support": "base", "point_ids": ids, "morphs": ["wink"]})


def test_meet_recomputes_from_the_lines_after_upstream_moves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c, a, b = held(assets=(tmp_path, monkeypatch))
    met = kata.edit_connection(c, "zip", {"id": "zip", "meet": {"a": a, "b": b, "gap_m": 0.002}}).value
    low, high = rows(met)
    np.testing.assert_allclose(low, 0.004, atol=1e-6)
    np.testing.assert_allclose(high, 0.006, atol=1e-6)
    [relation] = kata.connections(met, "zip")["relations"]
    assert relation["kind"] == "meet"
    assert relation["id"] == "zip"
    moved = lift(met, 0.005)
    low, high = rows(moved)
    np.testing.assert_allclose(low, 0.0065, atol=1e-6)
    np.testing.assert_allclose(high, 0.0085, atol=1e-6)
    stored = tmp_path / "zip.json"
    moved.save(stored)
    rebuilt = kata.load(stored)[0]
    np.testing.assert_allclose(rebuilt.part("zip").positions, moved.part("zip").positions, atol=1e-7)
    np.testing.assert_allclose(reopen(moved, tmp_path).part("zip").positions, moved.part("zip").positions)


def test_meet_in_a_morph_closes_that_morph_on_the_new_rest_shape() -> None:
    c, a, b = held(close=-0.008)
    met = kata.edit_connection(c, "zip", {"id": "shut", "meet": {"a": a, "b": b, "morph": "close"}}).value
    np.testing.assert_allclose(rows(met)[1], 0.01, atol=1e-7)
    low, high = rows(met, "close")
    np.testing.assert_allclose(low, high, atol=1e-6)
    np.testing.assert_allclose(low, 0.001, atol=1e-6)
    moved = lift(met, 0.005)
    low, high = rows(moved, "close")
    np.testing.assert_allclose(low, high, atol=1e-6)
    np.testing.assert_allclose(low, 0.0035, atol=1e-6)


def test_meet_changes_and_detaches_by_id() -> None:
    c, a, b = held()
    met = kata.edit_connection(c, "zip", {"id": "zip", "meet": {"a": a, "b": b}}).value
    toward_a = kata.edit_connection(met, "zip", {"id": "zip", "meet": {"a": a, "b": b, "at": 0}}).value
    np.testing.assert_allclose(rows(toward_a)[1], 0, atol=1e-7)
    assert [r["id"] for r in kata.connections(toward_a, "zip")["relations"]] == ["zip"]
    gone = kata.edit_connection(toward_a, "zip", {"id": "zip", "detach": True}).value
    np.testing.assert_allclose(gone.part("zip").positions, c.part("zip").positions)
    assert "relations" not in kata.connections(gone, "zip")
    with pytest.raises(ValueError, match="no longer on the part"):
        kata.edit_connection(c, "zip", {"id": "bad", "meet": {"a": a, "b": [*b[:-1], 10**12]}})
