"""One chain through every component, on meshes: assets, a connection, a proportion change, a hand edit, an agent's
algorithm in the middle, a solve recorded as a step, a revision of an early step, saving, opening and a picture.
"""

from pathlib import Path

import numpy as np
import pytest

import kata
from kata.algorithms import connect, shape, simulate, source
from tests.core import keep_clear, toy

pytestmark = pytest.mark.solver

BONE, SHEET = "body/bone", "body/sheet"


def _bar() -> kata.Geometry:
    """A square bar along Y, 0.1 m long."""
    ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.01
    positions = [[x, y, z] for y in (0.0, 0.1) for x, z in ring]
    sides = [[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i] for i in range(4)]
    return kata.Geometry.polygons(positions, [*sides, [3, 2, 1, 0], [4, 5, 6, 7]], 4)


def _sheet(rows: int = 9, columns: int = 5) -> kata.Geometry:
    """A flat sheet beside the bar, facing it, 0.08 m tall."""
    positions = [[0.02, 0.01 + 0.01 * r, -0.01 + 0.005 * c] for r in range(rows) for c in range(columns)]
    quads = [
        [r * columns + c, r * columns + c + 1, (r + 1) * columns + c + 1, (r + 1) * columns + c]
        for r in range(rows - 1)
        for c in range(columns - 1)
    ]
    return kata.Geometry.polygons(positions, quads, 4, point_ids=np.arange(len(positions)) + 100)


def _longer(factor: float) -> list[list[float]]:
    return [[1, 0, 0, 0], [0, factor, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def _y(c: kata.Character) -> np.ndarray:
    sheet = c[SHEET]
    assert isinstance(sheet, kata.Geometry)
    return np.asarray(sheet.point["position"][:, 1])


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> kata.Character:
    lib = kata.Library(tmp_path_factory.mktemp("slice") / "library")
    bar = lib.add("bar", _bar(), kind="geometry", **toy.ABOUT)
    sheet = lib.add("sheet", _sheet(), kind="geometry", **toy.ABOUT)
    c = (
        kata.Character(lib)
        .apply(source.load, BONE, id="bone", value=bar)
        .apply(source.load, SHEET, id="sheet", value=sheet)
    )
    c = c.apply(simulate.soften, SHEET, id="soft", material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0})
    c = c.apply(connect.bind, "bind/sheet", id="bind", driven=SHEET, bar=BONE)
    c = c.apply(connect.follow, SHEET, id="follow", binding=kata.At("bind/sheet", "bind"), bar=BONE)
    c = c.apply(shape.transform, BONE, id="longer", matrix=_longer(1.5))
    c = c.apply(shape.offset, SHEET, id="edit", ids=[122], delta=[0, 0, 0.004])
    clear = kata.algorithm.publish(lib, keep_clear.keep_clear, id="agent/keep-clear", live=("other",), **toy.ABOUT)
    c = c.changed(
        c.recipe.append(c.step(clear, SHEET, id="clear", other=BONE, gap_m=0.012)).move("clear", before="edit")
    )
    ends = [*range(100, 105), *range(140, 145)]
    c = c.apply(
        simulate.soft_solve,
        {"sheet": "result/sheet"},
        id="solve",
        sheet=SHEET,
        bodies={"sheet": {"fixed": ends}},
        iterations=100,
        tolerance_n=1e-6,
    )
    return c.apply(shape.place, SHEET, id="rested", result="result/sheet")


def test_the_sheet_follows_the_bar_and_keeps_the_edit_and_the_agent_step(built: kata.Character) -> None:
    assert _y(built.at("follow")) == pytest.approx(_y(built.at("sheet")))
    edited = built.at("edit")
    assert _y(edited)[[0, 44]] == pytest.approx([0.015, 0.135], abs=1e-3)
    sheet, before = edited[SHEET], built.at("clear")[SHEET]
    assert isinstance(sheet, kata.Geometry)
    assert isinstance(before, kata.Geometry)
    assert (sheet.point["position"] - before.point["position"])[22] == pytest.approx([-0.004, 0, 0], abs=1e-6)
    assert [step.id for step in built.steps].index("clear") < [step.id for step in built.steps].index("edit")
    assert built.connections[0]["live"] == {"bar": BONE}


def test_the_solve_is_one_step_whose_result_a_later_step_writes_back(built: kata.Character) -> None:
    result = built["result/sheet"]
    assert isinstance(result, kata.Data)
    assert result.arrays["position"].shape == (45, 3)
    relaxed, stretched = _y(built), _y(built.at("edit"))
    assert relaxed[[0, 44]] == pytest.approx(stretched[[0, 44]], abs=1e-5)
    assert built.writers(SHEET) == ["sheet", "soft", "follow", "clear", "edit", "rested"]
    assert "edit" in built.trace(SHEET, [122])
    assert "edit" not in built.trace(SHEET, [100])


def test_revising_the_first_change_runs_everything_after_it_and_leaves_the_old_character(built: kata.Character) -> None:
    revised = built.recipe.revise("longer", parameters={"matrix": _longer(1.2)})
    assert built.plan(revised) == ["follow", "longer", "clear", "edit", "solve", "rested"]
    shorter = built.changed(revised)
    assert shorter.receipt.recomputed == ("longer", "follow", "clear", "edit", "solve", "rested")
    assert _y(shorter)[44] == pytest.approx(0.108, abs=1e-3)
    assert _y(built)[44] == pytest.approx(0.135, abs=1e-3)


def test_saved_and_opened_it_is_the_same_and_rebuilds_without_its_cache(built: kata.Character, tmp_path: Path) -> None:
    import shutil  # noqa: PLC0415

    kata.save(built, tmp_path / "saved")
    opened = kata.open(tmp_path / "saved", built.library)
    assert opened.recipe == built.recipe
    assert np.array_equal(_y(opened), _y(built))
    shutil.rmtree(tmp_path / "saved" / "cache")
    assert _y(kata.open(tmp_path / "saved", built.library)) == pytest.approx(_y(built), abs=1e-6)


@pytest.mark.gpu
def test_a_pixel_leads_back_to_the_slot_and_its_steps(built: kata.Character) -> None:
    picture = kata.render(built.values, [90, 0], size=(64, 96))
    hit = picture.pick(32, 48)
    assert hit
    assert hit["slot"] == SHEET
    assert hit["points"][0] in range(100, 145)
    assert built.writers(hit["slot"])[-1] == "rested"
    again = kata.render(built.at("sheet").values, picture.camera.value, size=(64, 96))
    assert again.images["color"].pixels.shape == (96, 64, 4)
