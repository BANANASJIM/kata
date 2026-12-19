import math
import stat
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata

pytestmark = pytest.mark.solver

BULK = {"kind": "solid", "mu_pa": 800.0, "kappa_pa": 2400.0}
SHEET = {"kind": "membrane", "tension_n_m": 2.0, "area_n_m": 5.0}
CORNERS = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], dtype=np.float32)
FILM_Z = 0.106
LIFT = 0.005


def specimen() -> kata.Character:
    mesh = kata.Part(CORNERS, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], point_ids=[21, 22, 23, 24])
    top = kata.Part([[-0.3, -0.3, FILM_Z], [0.6, -0.3, FILM_Z], [-0.3, 0.6, FILM_Z]], [[0, 1, 2]], point_ids=[5, 7, 9])
    return kata.Character().with_part("pad", mesh).with_part("film", top)


def solve_settings() -> dict[str, Any]:
    return {
        "bodies": {
            "pad": {
                "fixed": [21, 22, 23],
                "thickness_m": 0.001,
                "volume": {"cells": [[0, 1, 2, 3]], "fiber": [0, 0, 1], "stretch": 1.0},
            },
            "film": {"thickness_m": 0.001},
        },
        "contacts": [["pad", "film"]],
        "iterations": 100,
        "tolerance_n": 1.0e-6,
    }


def apex(result: dict[str, Any]) -> list[float]:
    point: list[float] = result["bodies"]["pad"]["positions_m"][3]
    return point


def test_change_stiffness_across_native_save(tmp_path: Path) -> None:
    initial = specimen()
    capture = kata.soft_body(initial, "pad", BULK)
    assert capture.receipt["rest"] == "captured"
    body = capture.value
    p = body.part("pad")
    assert "soft_rest_m" not in initial.part("pad").attributes
    moved = body.with_part("pad", p.replace(positions=p.positions + np.array([0.1, 0, 0])))
    hard = kata.soft_body(moved, "pad", BULK | {"mu_pa": 1800.0})
    assert hard.receipt["rest"] == "kept"
    path = tmp_path / "body.kata"
    hard.value.save(path)
    loaded, _ = kata.load(path)
    part = loaded.part("pad")
    np.testing.assert_allclose(part.attributes["soft_rest_m"], CORNERS)
    np.testing.assert_allclose(part.attributes["soft_moduli_pa"], [[1800.0, 2400.0]])
    assert part.attribute_specs["soft_moduli_pa"]["level"] == "part"
    changed = kata.soft_body(loaded, "pad", SHEET, reset=True)
    assert changed.receipt["rest"] == "reset"
    np.testing.assert_array_equal(changed.part("pad").attributes["soft_rest_m"], part.positions)
    assert "soft_moduli_pa" not in changed.part("pad").attributes
    cleared = kata.soft_body(changed, "pad", {"kind": "rigid"})
    assert cleared.receipt["rest"] == "removed"
    assert not cleared.part("pad").attributes


def test_revise_material() -> None:
    body = kata.soft_body(specimen(), "film", SHEET).value
    step = kata.recipe(body, "film")["steps"][-1]["step"]
    revised = kata.revise(body, "film", step, {"material": {"area_n_m": 7.0}})
    np.testing.assert_allclose(revised.value.part("film").attributes["soft_moduli_n_m"], [[2.0, 7.0]])


def test_pressure_is_shared_and_skin_slides() -> None:
    body = kata.soft_body(specimen(), "pad", BULK).value
    settings = solve_settings()
    settings["bodies"]["pad"]["loads_n"] = {"24": [0.0, 0.0, 1.0]}
    free = kata.soft_solve(body, settings | {"contacts": []})
    assert free["progress"]["converged"]
    assert apex(free)[2] > FILM_Z
    rigid = kata.soft_solve(body, settings)
    assert rigid["progress"]["converged"]
    assert rigid["geometry"]["crossing_free"]
    assert rigid["bodies"]["pad"]["fixed_ids"] == [21, 22, 23]
    assert rigid["bodies"]["pad"]["attachment_ids"] == []
    assert rigid["solver"]["name"] == "stark"
    pressed = apex(rigid)[2]
    assert 0.1 < pressed < FILM_Z - 0.001
    assert rigid["geometry"]["distances"][0]["minimum_m"] > 0.001
    held = np.asarray(rigid["bodies"]["film"]["positions_m"]) - body.part("film").positions
    assert np.abs(held).max() <= rigid["progress"]["reached"]["film"]["max_m"] <= 1.0e-6
    flexible = kata.soft_body(body, "film", SHEET).value
    settings["bodies"]["film"] |= {"guide_n_m": 30.0}
    shared = kata.soft_solve(flexible, settings)
    assert shared["progress"]["converged"]
    assert pressed < apex(shared)[2] < apex(free)[2]
    assert min(p[2] for p in shared["bodies"]["film"]["positions_m"]) > FILM_Z
    settings["bodies"]["film"]["loads_n"] = {str(i): [0.3, 0.0, 0.0] for i in (5, 7, 9)}
    sliding = kata.soft_solve(flexible, settings)
    assert sliding["geometry"]["crossing_free"]
    assert sliding["bodies"]["film"]["positions_m"][0][0] > -0.295
    assert abs(apex(sliding)[0]) < 0.002
    np.testing.assert_allclose(flexible.part("pad").positions, CORNERS)


def test_fibre_contracts_along_its_direction_and_loads_bend() -> None:
    c = kata.soft_body(specimen(), "pad", BULK).value
    request = solve_settings() | {"contacts": []}
    volume = request["bodies"]["pad"]["volume"]
    volume["stretch"] = 0.8
    along = kata.soft_solve(c, request)
    assert along["progress"]["converged"]
    assert 0.08 < apex(along)[2] < 0.1
    assert along["bodies"]["pad"]["volume_ratio"] < 1
    volume["fiber"] = [1, 0, 0]
    across = kata.soft_solve(c, request)
    assert apex(across)[2] > 0.1
    volume["stretch"] = 1.0
    request["bodies"]["pad"]["loads_n"] = {"24": [0.0, 0.0, -0.1]}
    soft = kata.soft_solve(c, request)
    hard = kata.soft_solve(kata.soft_body(c, "pad", BULK | {"mu_pa": 8000.0}).value, request)
    assert apex(soft)[2] < apex(hard)[2] < 0.1
    assert soft["geometry"]["inverted_cells"] == {"pad": []}


def test_bad_inputs_and_starts() -> None:
    with pytest.raises(kata.KataError, match="positive"):
        kata.soft_body(specimen(), "film", SHEET | {"tension_n_m": 0.0})
    body = kata.soft_body(specimen(), "pad", BULK).value
    request = solve_settings()
    request["bodies"]["pad"]["fixed"] = [99]
    with pytest.raises(kata.KataError, match="99"):
        kata.soft_solve(body, request)
    request = solve_settings()
    del request["bodies"]["film"]["thickness_m"]
    with pytest.raises(kata.KataError, match="thickness_m"):
        kata.soft_solve(body, request)
    for contacts, message in [([["pad", "film"], ["film", "pad"]], "twice"), ([["pad", "cap"]], "cap")]:
        with pytest.raises(kata.KataError, match=message):
            kata.soft_solve(body, solve_settings() | {"contacts": contacts})
    film = body.part("film")
    low = body.with_part("film", film.replace(positions=film.positions - np.array([0, 0, 0.03])))
    with pytest.raises(kata.KataError, match="crosses at the start"):
        kata.soft_solve(low, solve_settings())
    pad = body.part("pad")
    flipped = body.with_part("pad", pad.replace(positions=pad.positions * np.array([1, 1, -1])))
    with pytest.raises(kata.KataError, match="smaller steps"):
        kata.soft_solve(flipped, solve_settings() | {"contacts": []})
    request = solve_settings() | {"contacts": []}
    request["bodies"]["pad"]["fixed"] = [21, 22, 23, 24]
    request["bodies"]["film"] = {}
    with pytest.raises(kata.KataError, match="release a corner"):
        kata.soft_solve(kata.soft_body(flipped, "film", SHEET).value, request)
    request = solve_settings()
    request["bodies"]["pad"]["volume"]["cells"] = [[1, 0, 2, 3]]
    with pytest.raises(kata.KataError, match="positive reference"):
        kata.soft_solve(body, request)


def fake_solver(tmp_path: Path, script: str) -> str:
    path = tmp_path / "kata-stark"
    path.write_text("#!/bin/sh\n" + script)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_missing_or_failing_solver_is_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    body = kata.soft_body(specimen(), "pad", BULK).value
    monkeypatch.setenv("KATA_STARK", str(tmp_path / "absent"))
    with pytest.raises(kata.KataError, match="helper") as missing:
        kata.soft_solve(body, solve_settings())
    assert missing.value.code == "solver_unavailable"
    monkeypatch.setenv("KATA_STARK", fake_solver(tmp_path, "cat > /dev/null\necho 'stark error: boom' >&2\nexit 255\n"))
    with pytest.raises(kata.KataError, match="boom") as failed:
        kata.soft_solve(body, solve_settings())
    assert failed.value.code == "solver_failed"
    monkeypatch.setenv("KATA_STARK", fake_solver(tmp_path, "kill -9 $$\n"))
    with pytest.raises(kata.KataError) as killed:
        kata.soft_solve(body, solve_settings())
    assert killed.value.code == "solver_failed"
    monkeypatch.delenv("KATA_STARK")
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(kata.KataError, match="compiler") as compiler:
        kata.soft_solve(body, solve_settings())
    assert compiler.value.code == "solver_unavailable"
    monkeypatch.undo()
    assert kata.soft_solve(body, solve_settings())["progress"]["converged"]


def supported() -> kata.Character:
    c = specimen().with_skeleton(
        kata.Skeleton(
            names=["base", "carriage"],
            parents=[-1, 0],
            translations=[[0, 0, 0]] * 2,
            rotations=[[0, 0, 0, 1]] * 2,
            scales=[[1, 1, 1]] * 2,
            inverse_binds=np.tile(np.eye(4), (2, 1, 1)),
        )
    )
    bottom = kata.Part(CORNERS[:3], [[0, 1, 2]])
    film = c.part("film").replace(joints=[[0, 1, 0, 0]] * 3, weights=[[1.0, 0, 0, 0]] * 3)
    c = c.with_part("support", bottom).with_part("film", film)
    c = kata.soft_body(c, "pad", BULK).value
    c = kata.soft_body(c, "film", SHEET).value
    link = {"id": "mount", "support": "support", "point_ids": [21, 22, 23]}
    return kata.edit_connection(c, "pad", link).value


def move_support(c: kata.Character, *, tip: bool = False) -> tuple[kata.Edit, dict[str, Any]]:
    m = np.eye(4)
    if tip:
        angle = math.radians(3)
        m[1:3, 1:3] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    else:
        m[2, 3] = LIFT
    points = c.part("support").positions
    delta = points @ m[:3, :3].T + m[:3, 3] - points
    return kata.deform(c, displacements={"support": delta}), {"base": np.eye(4).tolist(), "carriage": m.tolist()}


@pytest.mark.gpu
def test_support_lifts_connected_volume_then_film_and_bakes(tmp_path: Path) -> None:
    c = supported()
    settings = solve_settings()
    settings["bodies"]["film"] |= {"guide_n_m": 30}
    volume = settings["bodies"]["pad"]
    del volume["fixed"]
    volume["attachments"] = True
    before = kata.soft_solve(c, settings)
    moved, matrices = move_support(c)
    np.testing.assert_allclose(moved.part("pad").attributes["soft_rest_m"], CORNERS)
    np.testing.assert_array_equal(moved.part("film").positions, c.part("film").positions)
    path = tmp_path / "moved.kata"
    moved.save(path)
    solved = kata.soft_solve(kata.load(path)[0], settings)
    assert solved["geometry"]["crossing_free"]
    assert solved["bodies"]["pad"]["attachment_ids"] == solved["bodies"]["pad"]["fixed_ids"] == [21, 22, 23]
    pad = np.array(solved["bodies"]["pad"]["positions_m"])
    np.testing.assert_allclose(pad[:3, 2], LIFT, atol=1e-6)
    assert pad[3, 2] > before["bodies"]["pad"]["positions_m"][3][2]
    target = np.array(solved["bodies"]["film"]["positions_m"])
    assert np.min(target[:, 2]) > min(v[2] for v in before["bodies"]["film"]["positions_m"])
    sample = {"pose": {"name": "lift"}, "positions": target.tolist(), "matrices": matrices}
    fit = kata.skin_fit(c, "film", [sample], ["base", "carriage"], 0)
    baked = kata.skin_correctives(fit, "film", [sample])
    p = baked.part("film")
    assert p.joints is not None
    assert p.weights is not None
    drive = np.sum(p.weights * (p.joints == 1), axis=1)
    replay = p.positions + p.morphs["lift"].positions + drive[:, None] * np.array([0, 0, LIFT])
    np.testing.assert_allclose(replay, target, atol=1e-6)
    with pytest.raises(kata.KataError, match="missing matrix"):
        kata.skin_correctives(c, "film", [sample | {"matrices": {}}])
    paused = kata.edit_connection(c, "pad", {"id": "mount", "paused": True})
    with pytest.raises(kata.KataError, match="no active"):
        kata.soft_solve(paused, settings)


@pytest.mark.parametrize(
    ("key", "bad"),
    [("iterations", 0), ("tolerance_n", 0), ("history", 6), ("bodies", {})],
)
def test_solver_names_bad_setting(key: str, bad: object) -> None:
    with pytest.raises(kata.KataError, match=key):
        kata.soft_solve(specimen(), solve_settings() | {key: bad})


def lift_sample(bind: kata.Character) -> tuple[kata.Character, dict[str, Any], dict[str, Any]]:
    moved, matrices = move_support(bind)
    settings = solve_settings()
    settings["bodies"]["film"] |= {"guide_n_m": 30}
    pad = settings["bodies"]["pad"]
    del pad["fixed"]
    pad["attachments"] = True
    target = kata.soft_solve(moved, settings)["bodies"]["film"]["positions_m"]
    sample = {"pose": {"name": "lift"}, "positions": target, "matrices": matrices}
    fit = kata.skin_fit(moved, "film", [sample], ["base", "carriage"], 0)
    baked = kata.skin_correctives(fit, "film", [sample])
    for edit in (fit, baked):
        assert edit.receipt["frozen_samples"] == {"positions": ["lift"], "matrices": ["lift"]}
        assert "stale_samples" not in edit.receipt
    return baked.value, settings, sample


@pytest.mark.gpu
def test_material_revision_invalidates_both_bakes_until_resampled(tmp_path: Path) -> None:
    baked, settings, sample = lift_sample(supported())
    file = tmp_path / "sampled.kata"
    baked.save(file)
    saved = kata.load(file)[0]
    assert "stale_samples" not in kata.recipe(saved)
    pad = next(row["step"] for row in kata.recipe(saved, "pad")["steps"] if row["op"].startswith("soft_body@"))
    change = {"material": {"mu_pa": 80000.0}}
    preview = kata.revise(saved, "pad", pad, change, dry_run="exact")
    rev = kata.revise(saved, "pad", pad, change)
    fresh = kata.soft_solve(rev, settings)["bodies"]["film"]["positions_m"]
    assert np.max(np.abs(np.asarray(fresh) - sample["positions"])) > 1.0e-6
    stale = rev.receipt["stale_samples"]
    assert preview.receipt["stale_samples"] == stale
    assert {r["op"] for r in stale.values()} == {"skin_fit", "skin_correctives"}
    for name, row in stale.items():
        assert name.startswith("film:")
        assert "pad/attributes.soft_moduli_pa" in row["changed"]
        assert row["positions"] == row["matrices"] == ["lift"]
        assert rev.receipt["replay"]["notes"][name]["stale_samples"] == row
        assert any(name in w and "stale" in w for w in rev.receipt["warnings"])
    rev.value.save(file)
    loaded = kata.load(file)[0]
    assert kata.recipe(loaded, "film")["stale_samples"] == stale
    fit, correct = [row["step"] for row in kata.recipe(loaded, "film")["steps"][-2:]]
    again = kata.revise(loaded, "film", fit, {"limit": 1})
    assert again.receipt["stale_samples"] == stale
    update = {"samples": [sample | {"positions": fresh}]}
    refit = kata.revise(loaded, "film", fit, update)
    assert list(refit.receipt["stale_samples"]) == ["film:" + correct]
    refreshed = kata.revise(refit, "film", correct, update)
    assert "stale_samples" not in refreshed.receipt
    assert "stale_samples" not in kata.recipe(refreshed)
    new, old = refreshed.part("film"), saved.part("film")
    assert new.weights is not None
    assert old.weights is not None
    assert not (
        np.array_equal(new.morphs["lift"].positions, old.morphs["lift"].positions)
        and np.array_equal(new.weights, old.weights)
    )


@pytest.mark.gpu
def test_resubmitting_identical_samples_acknowledges_only_that_step() -> None:
    far = kata.Part([[5, 5, 5], [6, 5, 5], [5, 6, 5]], [[0, 1, 2]])
    baked, settings, sample = lift_sample(supported().with_part("far", far))
    edited = baked.with_part("far", far.replace(positions=far.positions + 0.1))
    target = kata.soft_solve(edited, settings)["bodies"]["film"]["positions_m"]
    np.testing.assert_allclose(target, sample["positions"], rtol=0, atol=1.0e-12)
    fit, correct = kata.recipe(edited, "film")["steps"][-2:]
    assert len(kata.recipe(edited)["stale_samples"]) == 2

    refit = kata.revise(edited, "film", fit["step"], {"samples": fit["params"]["samples"]})
    assert list(refit.receipt["stale_samples"]) == ["film:" + correct["step"]]
    refreshed = kata.revise(refit, "film", correct["step"], {"samples": correct["params"]["samples"]})
    assert "stale_samples" not in refreshed.receipt
    assert "stale_samples" not in kata.recipe(refreshed)
    assert "stale_samples" not in kata.revise(refreshed, "film", fit["step"], {"limit": 1}).receipt
    assert len(kata.recipe(refreshed.value.with_part("far", far))["stale_samples"]) == 2


@pytest.mark.gpu
def test_bind_edit_leaves_frozen_matrices_stale() -> None:
    baked, _, _ = lift_sample(supported())
    rig = baked.skeleton
    assert rig is not None
    translation = rig.translations.copy()
    translation[1, 0] += 0.03
    changed = baked.with_skeleton(rig.replace(translations=translation))
    stale = kata.recipe(changed)["stale_samples"]
    assert len(stale) == 2
    for entry in stale.values():
        assert "skeleton" in entry["changed"]
        assert entry["matrices"] == ["lift"]
    step = kata.recipe(changed, "film")["steps"][-1]["step"]
    assert kata.revise(changed, "film", step, {}).receipt["stale_samples"] == stale


@pytest.mark.gpu
def test_baked_rotation_replays_in_kata(tmp_path: Path) -> None:
    bind = supported()
    moved, matrices = move_support(bind, tip=True)
    settings = solve_settings()
    settings["bodies"]["film"] |= {"guide_n_m": 30}
    target = kata.soft_solve(moved, settings)["bodies"]["film"]["positions_m"]
    sample = {"pose": {"name": "tip"}, "positions": target, "matrices": matrices}
    fit = kata.skin_fit(bind, "film", [sample], ["base", "carriage"], 0)
    result = kata.skin_correctives(fit, "film", [sample])
    file = tmp_path / "baked.kata"
    result.value.save(file)
    loaded = kata.load(file)[0]
    pose = {
        "name": "tip",
        "joints": {"carriage": {"axis": [1, 0, 0], "degrees": 3}},
        "morphs": [{"part": "film", "morph": "tip", "weight": 1.0}],
    }
    np.testing.assert_allclose(kata.evaluate(kata.pose(loaded, pose))["film"], target, atol=1e-6)


PLANE = [[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.0, 0.1, 0.0]]
TET = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]]


def film_over(
    lower: list[list[float]],
    *,
    z: float = 0.003,
    load: tuple[float, float, float] = (0.0, 0.0, 0.0),
    upper: list[list[float]] | None = None,
    contact: bool = True,
) -> tuple[kata.Character, dict[str, Any]]:
    upper = upper or [[-0.01, -0.01, z], [0.012, -0.01, z], [0.0, 0.01, z]]
    c = kata.Character().with_part("a", kata.Part(upper, [[0, 1, 2]], point_ids=[0, 1, 2]))
    c = c.with_part("b", kata.Part(lower, [[0, 1, 2]] if len(lower) == 3 else TET))
    c = kata.soft_body(c, "a", SHEET).value
    settings = {
        "bodies": {
            "a": {"thickness_m": 0.001, "guide_n_m": 10.0, "loads_n": {str(i): list(load) for i in range(3)}},
            "b": {"thickness_m": 0.001},
        },
        "contacts": [["a", "b"]] if contact else [],
        "iterations": 100,
        "tolerance_n": 1.0e-7,
    }
    return c, settings


def test_a_strong_push_cannot_carry_a_film_through_a_closed_body() -> None:
    closed = [*PLANE, [0.0, 0.0, -0.1]]
    for force in (-0.04, -0.06, -0.2):
        result = kata.soft_solve(*film_over(closed, load=(0.0, 0.0, force)))
        assert result["progress"]["converged"]
        assert min(p[2] for p in result["bodies"]["a"]["positions_m"]) > 0
        assert result["geometry"]["crossing_free"]


def test_a_touching_start_is_refused_and_a_near_one_slides_freely() -> None:
    with pytest.raises(kata.KataError, match="touch at the start") as touching:
        kata.soft_solve(*film_over(PLANE, z=0.0, load=(0.03, 0.0, 0.0)))
    assert touching.value.code == "invalid_input"
    c, settings = film_over(PLANE, z=1.0e-6, load=(0.03, 0.0, 0.0))
    result = kata.soft_solve(c, settings)
    moved = np.asarray(result["bodies"]["a"]["positions_m"]) - c.part("a").positions
    assert result["progress"]["converged"]
    assert moved.mean(axis=0)[0] == pytest.approx(0.003, abs=1.0e-7)


def test_distances_count_edge_to_edge_closest_points() -> None:
    upper = [[-0.1, 0.0, 0.003], [0.1, 0.0, 0.003], [0.1, 0.01, 0.003]]
    lower = [[0.0, -0.1, 0.0], [0.0, 0.1, 0.0], [-0.01, 0.1, 0.0]]
    result = kata.soft_solve(*film_over(lower, upper=upper))
    assert result["geometry"]["distances"][0]["minimum_m"] == pytest.approx(0.003, abs=1.0e-9)


def test_residual_and_convergence_describe_the_returned_positions() -> None:
    c, settings = film_over(PLANE, load=(0.0, 0.0, 0.01), contact=False)
    for iterations in (1, 2):
        result = kata.soft_solve(c, settings | {"iterations": iterations})
        moved = np.asarray(result["bodies"]["a"]["positions_m"]) - c.part("a").positions
        force = 0.01 - 10.0 * moved[:, 2]
        assert result["progress"]["residual_n"] == pytest.approx(float(np.abs(force).max()), abs=1.0e-9)
    c, settings = film_over(PLANE, load=(0.0, 0.0, 5.0e-11), contact=False)
    tight = kata.soft_solve(c, settings | {"tolerance_n": 1.0e-12})
    assert not tight["progress"]["converged"] or tight["progress"]["residual_n"] <= 1.0e-12


def test_a_crushed_cell_springs_back_for_any_positive_moduli() -> None:
    c = kata.soft_body(specimen(), "pad", {"kind": "solid", "mu_pa": 800.0, "kappa_pa": 100.0}).value
    pad = c.part("pad")
    crushed = pad.positions.copy()
    crushed[3, 2] = 0.01
    result = kata.soft_solve(c.with_part("pad", pad.replace(positions=crushed)), solve_settings() | {"contacts": []})
    assert result["progress"]["converged"]
    assert apex(result)[2] == pytest.approx(0.1, abs=1.0e-6)


def test_a_helper_that_leaves_a_process_holding_its_output_returns_promptly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = kata.soft_body(specimen(), "pad", BULK).value
    monkeypatch.setenv("KATA_STARK", fake_solver(tmp_path, "cat > /dev/null\nsleep 30 &\nexit 3\n"))
    begin = time.monotonic()
    with pytest.raises(kata.KataError) as failed:
        kata.soft_solve(body, solve_settings())
    assert failed.value.code == "solver_failed"
    assert time.monotonic() - begin < 3


def walled_body(layers: int, depth: float, *, reverse: bool) -> tuple[list[list[float]], list[list[int]]]:
    """A closed body whose top face sits on a wall of thin rows, each row one band of triangles."""
    heights = np.linspace(-depth, 0.0, layers + 1)
    points = [[x, y, float(z)] for z in heights for x, y, _ in PLANE] + [[0.0, 0.0, -0.1]]
    tip = len(points) - 1
    faces = [[3 * layers, 3 * layers + 1, 3 * layers + 2], [0, tip, 1], [1, tip, 2], [0, 2, tip]]
    for row in range(0, 3 * layers, 3):
        for i in range(3):
            j, k = row + i, row + (i + 1) % 3
            faces += [[j, k, k + 3], [j, k + 3, j + 3]]
    if reverse:
        points.reverse()
        faces = [[tip - i for i in face] for face in faces]
    return points, faces


@pytest.mark.parametrize("reverse", [False, True])
def test_a_pinned_wall_of_hair_thin_rows_never_lets_the_film_in(reverse: bool) -> None:  # noqa: FBT001
    c, settings = film_over(PLANE, load=(0.0, 0.0, -0.06))
    points, faces = walled_body(300, 0.0024, reverse=reverse)
    # Only coincident points are merged, so the rows stay put; Stark's collision octree gives up on 300 rows
    # packed 8 micrometres apart, which is reported with its cause rather than solved wrongly.
    with pytest.raises(kata.KataError) as stopped:
        kata.soft_solve(c.with_part("b", kata.Part(points, faces)), settings)
    assert stopped.value.code == "solver_failed"
    assert str(stopped.value).startswith("Stark's collision octree overflowed")
    points, faces = walled_body(1, 0.0024, reverse=reverse)
    held = kata.soft_solve(c.with_part("b", kata.Part(points, faces)), settings)
    assert min(p[2] for p in held["bodies"]["a"]["positions_m"]) > 0


@pytest.mark.parametrize("closed", [False, True])
def test_forces_balance_at_the_returned_positions_in_contact(closed: bool) -> None:  # noqa: FBT001
    load = -0.06
    c, settings = film_over([*PLANE, [0.0, 0.0, -0.1]] if closed else PLANE, load=(0.0, 0.0, load))
    result = kata.soft_solve(c, settings)
    a, b = (np.asarray(result["bodies"][k]["positions_m"]) for k in ("a", "b"))
    normal = np.cross(b[1] - b[0], b[2] - b[0])
    normal /= np.linalg.norm(normal)
    # Stark's contact force inside the 2 mm cushion; the film's internal forces cancel in the mean.
    contact = 1.0e6 * np.maximum(0.002 - (a - b[0]) @ normal, 0.0) ** 2 * normal[2]
    mean = np.mean(contact + load - 10.0 * (a - c.part("a").positions)[:, 2])
    assert result["progress"]["converged"]
    assert abs(mean) <= settings["tolerance_n"]


def test_distances_hold_micrometres_far_from_the_origin() -> None:
    lower = [[-0.125, -0.125, 1.0], [0.125, -0.125, 1.0], [0.0, 0.125, 1.0]]
    c, settings = film_over(lower, z=1.0 + 1.0e-6, load=(0.0, 0.0, 5.0e-7))
    for body in settings["bodies"].values():
        body["thickness_m"] = 2.0e-8
    result = kata.soft_solve(c, settings | {"tolerance_n": 1.0e-11})
    expected = min(p[2] - 1.0 for p in result["bodies"]["a"]["positions_m"])
    assert result["progress"]["converged"]
    assert result["geometry"]["distances"][0]["minimum_m"] == pytest.approx(expected, abs=1.0e-10)


def test_faces_touching_under_self_contact_are_refused() -> None:
    sheet = kata.Part(
        np.array(
            [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0.02, 0, 0], [0.03, 0, 0], [0.02, 0.01, 0]], dtype=np.float32
        ),
        [[0, 1, 2], [3, 4, 5]],
        point_ids=list(range(6)),
    )
    c = kata.soft_body(kata.Character().with_part("s", sheet), "s", SHEET).value
    overlap = [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0.002, 0.002, 0], [0.02, 0.002, 0], [0.002, 0.02, 0]]
    touching = c.part("s").replace(positions=np.array(overlap, dtype=np.float32))
    settings = {
        "bodies": {"s": {"thickness_m": 0.001, "fixed": [0]}},
        "contacts": [["s", "s"]],
        "iterations": 50,
        "tolerance_n": 1.0e-7,
    }
    with pytest.raises(kata.KataError, match="touch at the start") as refused:
        kata.soft_solve(c.with_part("s", touching), settings)
    assert refused.value.code == "invalid_input"


@pytest.mark.parametrize("reverse", [False, True])
def test_a_thin_pinned_row_keeps_its_place_and_balances_forces(reverse: bool) -> None:  # noqa: FBT001
    c, settings = film_over(PLANE, load=(0.0, 0.0, -0.06))
    points, faces = walled_body(1, 8.0e-6, reverse=reverse)
    result = kata.soft_solve(c.with_part("b", kata.Part(points, faces)), settings)
    a, b = (np.asarray(result["bodies"][k]["positions_m"]) for k in ("a", "b"))
    top = b[faces[0]]
    normal = np.cross(top[1] - top[0], top[2] - top[0])
    normal /= np.linalg.norm(normal)
    gap = (a - top[0]) @ normal
    contact = 1.0e6 * np.maximum(0.002 - gap, 0.0) ** 2 * normal[2]
    mean = np.mean(contact - 0.06 - 10.0 * (a - c.part("a").positions)[:, 2])
    assert result["progress"]["converged"]
    assert gap.min() > 0
    assert abs(mean) <= settings["tolerance_n"]


@pytest.mark.parametrize(
    "corners",
    [
        [[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.0]],
        [[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, -0.0]],
        [[-0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
    ],
    ids=["same-corner", "negative-zero", "collinear"],
)
def test_a_contact_part_with_no_face_left_is_refused(corners: list[list[float]]) -> None:
    c, settings = film_over(corners, load=(0.0, 0.0, -0.06))
    with pytest.raises(kata.KataError, match="b: this part has no face with area") as refused:
        kata.soft_solve(c, settings)
    assert refused.value.code == "invalid_input"


def test_seam_copies_written_with_negative_zero_merge_like_shared_corners() -> None:
    square = [[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.1, 0.1, 0.0], [-0.1, 0.1, 0.0]]
    copies = [*square[:3], [-0.1, -0.1, -0.0], [0.1, 0.1, -0.0], square[3]]
    c, settings = film_over(PLANE, load=(0.0, 0.0, -0.06))
    shared = kata.soft_solve(c.with_part("b", kata.Part(square, [[0, 1, 2], [0, 2, 3]])), settings)
    split = kata.soft_solve(c.with_part("b", kata.Part(copies, [[0, 1, 2], [3, 4, 5]])), settings)
    np.testing.assert_allclose(
        split["bodies"]["a"]["positions_m"], shared["bodies"]["a"]["positions_m"], rtol=0, atol=1.0e-12
    )


@pytest.mark.parametrize("middle", [[0.0, 0.0, 0.0], [0.1, -0.05, 0.0]], ids=["under-the-film", "beside-it"])
def test_points_of_dropped_faces_take_no_part_in_contact(middle: list[float]) -> None:
    far = [[0.2, -0.1, 0.0], [0.4, -0.1, 0.0], [0.3, 0.1, 0.0]]
    c, settings = film_over(PLANE, load=(0.0, 0.0, -0.06))
    clean = kata.soft_solve(c.with_part("b", kata.Part(far, [[0, 1, 2]])), settings)
    mixed_part = kata.Part([*far, middle, [-0.2, 0.1, 0.0]], [[0, 1, 2], [0, 3, 4]])
    mixed = kata.soft_solve(c.with_part("b", mixed_part), settings)
    np.testing.assert_allclose(
        mixed["bodies"]["a"]["positions_m"], clean["bodies"]["a"]["positions_m"], rtol=0, atol=1.0e-9
    )
    gaps = [r["geometry"]["distances"][0]["minimum_m"] for r in (clean, mixed)]
    assert gaps[1] == pytest.approx(gaps[0], abs=1.0e-9)
    assert mixed["solver"]["adapter"] == 3
