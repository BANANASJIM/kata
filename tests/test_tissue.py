from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

PATH = "body.skin"


def slab(*, seam: bool = False) -> tuple[kata.Character, dict[str, Any], dict[str, Any]]:
    nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]]
    ids = [0, 1, 2, 3]
    if seam:
        ids.extend([1, 2])
    faces = [[0, 1, 2], [4, 3, 5] if seam else [1, 3, 2]]
    part = kata.Part(np.array(nodes)[ids], faces, point_ids=ids, uvs=np.arange(2 * len(ids)).reshape(-1, 2))
    system = {
        "nodes": nodes,
        "blocks": {
            "core": {
                "cells": [[0, 1, 2, 4], [1, 3, 2, 4]],
                "density": 1,
                "mu": 2,
                "kappa": 24,
                "fiber": [1, 0, 0],
                "stretch": 0.94,
            }
        },
        "patches": {},
        "skin": {
            "level": 1,
            "tension": 1,
            "area_modulus": 2,
            "bending": 0.001,
            "bond": {"compression": 20, "separation": 10, "tangent": 3},
        },
        "solver": {"iterations": 500, "history": 8, "tolerance_n": 1e-8, "armijo": 0.0001, "barrier": 0.5},
    }
    load = {"gravity": [0, -0.1, 0], "pins": {"base": [[i, nodes[i]] for i in [0, 1, 4]]}}
    return kata.Character().with_part(PATH, part), system, load


def test_uv_copies_have_one_force_and_one_mass() -> None:
    plain = kata.tissue_solve(*arguments(seam=False))
    split = kata.tissue_solve(*arguments(seam=True))
    a, b = (e.receipt["equilibrium"] for e in (plain, split))
    assert a["progress"]["converged"]
    assert a["mass_kg"] == pytest.approx(1 / 3)
    assert a["cuda"]["device"]
    assert a["skin_m"] == b["skin_m"]
    assert a["blocks"] == b["blocks"]
    p = split.part(PATH)
    np.testing.assert_array_equal(p.positions[[1, 2]], p.positions[[4, 5]])
    assert len(a["skin_m"]) < len(kata.subd_evaluate(p, 1)[0].positions)


def arguments(*, seam: bool) -> tuple[kata.Character, str, dict[str, Any], dict[str, Any]]:
    ch, system, load = slab(seam=seam)
    return ch, PATH, system, load


def test_saved_solution_replays_from_reference(tmp_path: Path) -> None:
    ch, system, load = slab()
    edit = kata.tissue_solve(ch, PATH, system, load)
    file = tmp_path / "solved.glb"
    edit.save(file)
    saved = kata.load(file)[0]
    step = kata.recipe(saved, PATH)["steps"][-1]
    assert step["op"] == "tissue_solve@1"
    again = kata.revise(saved, PATH, step["step"], step["params"])
    np.testing.assert_array_equal(again.part(PATH).positions, edit.part(PATH).positions)
    updated = {**load, "gravity": [0, 0, 0]}
    changed = kata.revise(saved, PATH, step["step"], {**step["params"], "load": updated})
    rebuilt = kata.tissue_solve(ch, PATH, system, updated)
    np.testing.assert_array_equal(changed.part(PATH).positions, rebuilt.part(PATH).positions)
    np.testing.assert_array_equal(changed.part(PATH).point_ids, ch.part(PATH).point_ids)
    assert not np.array_equal(changed.part(PATH).positions, edit.part(PATH).positions)


def test_inversion_and_iteration_limit_are_visible() -> None:
    ch, system, load = slab()
    system["solver"]["iterations"] = 1
    edit = kata.tissue_solve(ch, PATH, system, load)
    assert edit.receipt.warnings
    assert not edit.receipt["equilibrium"]["progress"]["converged"]
    with pytest.raises(kata.KataError, match="inverted initial"):
        kata.tissue_solve(ch, PATH, system, {"gravity": [0, 0, 0], "pins": {"joint": [[4, [0, 0, -1]]]}})
    system["blocks"]["core"]["cells"][0] = [1, 0, 2, 4]
    with pytest.raises(kata.KataError, match="positive reference volume"):
        kata.tissue_solve(ch, PATH, system, load)


def test_loaded_slider_balances_weight_and_tangential_force() -> None:
    _, system, _ = slab()
    face = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    nodes = [*face, [0, 0, -1], *face, [0, 0, 1]]
    part = kata.Part(face, [[0, 1, 2]])
    ch = kata.Character().with_part(PATH, part)
    system["nodes"] = nodes
    system["blocks"]["core"].update(cells=[[0, 2, 1, 3], [4, 5, 6, 7]], stretch=1)
    system["patches"]["slider"] = {"faces": [[[0, 1, 2], [4, 5, 6]]], "bond": system["skin"]["bond"]}
    load = {"gravity": [0.09, 0, -0.3], "pins": {"base": list(enumerate(nodes[:4]))}}
    eq = kata.tissue_solve(ch, PATH, system, load).receipt["equilibrium"]
    assert eq["progress"]["converged"]
    assert eq["cuda"]["interfaces"] == 1
    gap, slip = np.array(eq["patch_offsets_m"]["slider"])[0].T
    mass = eq["mass_kg"] / 2
    area = 0.5
    bond = system["patches"]["slider"]["bond"]
    assert gap.mean() * bond["compression"] * area == pytest.approx(-0.3 * mass, abs=1e-7)
    offset = np.array(eq["state"])[4:7] - face
    np.testing.assert_allclose(slip, np.linalg.norm(offset[:, :2], axis=1))
    assert offset[:, 0].mean() * bond["tangent"] * area == pytest.approx(0.09 * mass, abs=1e-7)


def test_fiber_field_follows_cell_order() -> None:
    ch, system, load = slab()
    core = system["blocks"]["core"]
    uniform = kata.tissue_solve(ch, PATH, system, load)
    core["fiber"] = [[1, 0, 0], [1, 0, 0]]
    field = kata.tissue_solve(ch, PATH, system, load)
    assert field.receipt["equilibrium"]["state"] == uniform.receipt["equilibrium"]["state"]
    core["fiber"][1] = [0, 1, 0]
    changed = kata.tissue_solve(ch, PATH, system, load)
    assert not np.array_equal(changed.part(PATH).positions, field.part(PATH).positions)
    core["fiber"].pop()
    with pytest.raises(kata.KataError, match="one fiber direction per cell"):
        kata.tissue_solve(ch, PATH, system, load)


def test_contact_and_residual_are_independent() -> None:
    ch, system, _ = slab()
    top = [*system["nodes"][:3], [0, 0, -1]]
    system["nodes"].extend(top)
    core = system["blocks"]["core"]
    core.update(stretch=1, cells=[*core["cells"], [5, 7, 6, 8]])
    system["patches"]["test"] = {
        "faces": [[[0, 2, 1], [5, 7, 6]]],
        "clearance_m": 0.01,
        "bond": system["skin"]["bond"],
    }
    load: dict[str, Any] = {"gravity": [0, 0, 0], "pins": {"wall": list(enumerate(system["nodes"][:5]))}}
    free = kata.tissue_solve(ch, PATH, system, load).receipt["equilibrium"]
    assert free["progress"]["converged"]
    assert free["geometry"]["valid"]
    assert free["cuda"]["wedges"] == 3
    assert min(free["geometry"]["heights_m"]) > 0
    load["pins"]["tip"] = [[5, [0.2, 0.2, 0.1]], [6, [1, 0, -0.1]], [7, [0, 1, -0.1]], [8, top[3]]]
    edit = kata.tissue_solve(ch, PATH, system, load)
    eq = edit.receipt["equilibrium"]
    assert eq["progress"]["converged"]
    assert not eq["geometry"]["valid"]
    assert eq["geometry"]["tissue_crossings"]
    assert min(eq["geometry"]["heights_m"]) < 0
    assert edit.receipt.warnings


def test_overlapping_cell_ownership_fails_before_solving() -> None:
    ch, system, load = slab()
    cells = system["blocks"]["core"]["cells"]
    cells.append(cells[0])
    with pytest.raises(kata.KataError, match="same side of face"):
        kata.tissue_solve(ch, PATH, system, load)


def test_skin_can_cross_a_rigid_wall_without_self_intersection() -> None:
    ch, system, load = slab()
    system["rigid_faces"] = {"roof": [[1, 3, 4]]}
    with pytest.raises(kata.KataError, match="pinned node indices"):
        kata.tissue_solve(ch, PATH, system, load)
    load["pins"] = {"base": list(enumerate(system["nodes"]))}
    part = ch.part(PATH)
    initial = part.positions + np.array([0, 0, 0.25])
    ch = ch.with_part(PATH, part.replace(positions=initial))
    system["solver"]["tolerance_n"] = 100
    eq = kata.tissue_solve(ch, PATH, system, load).receipt["equilibrium"]
    geometry = eq["geometry"]
    assert not geometry["tissue_crossings"]
    assert not geometry["skin_crossings"]
    assert geometry["rigid_crossings"]["roof"][0][1] == [1, 3, 4]
    assert not geometry["valid"]


def test_fixed_skin_controls_transmit_load_and_override_start() -> None:
    ch, system, load = slab(seam=True)
    system["skin"]["rest_scale"] = 0.97
    load["fixed_controls"] = [1, 2]
    free = kata.tissue_solve(ch, PATH, system, {**load, "fixed_controls": []})
    load["start"] = free.receipt["equilibrium"]["state"]
    result = kata.tissue_solve(ch, PATH, system, load)
    report = result.receipt["equilibrium"]
    assert report["progress"]["converged"]
    assert np.linalg.norm(report["skin_reaction_n"]) > 0
    reaction = np.array(report["skin_reaction_n"]) + report["reactions_n"]["base"]
    np.testing.assert_allclose(reaction, -np.array(load["gravity"]) * report["mass_kg"], atol=1e-7)
    copies = [1, 2, 4, 5]
    np.testing.assert_array_equal(result.part(PATH).positions[copies], ch.part(PATH).positions[copies])
    for indices in [[1, 1], [4]]:
        with pytest.raises(kata.KataError, match="fixed control"):
            kata.tissue_solve(ch, PATH, system, {**load, "fixed_controls": indices})


def test_natural_skin_length_is_independent_of_gravity() -> None:
    ch, system, load = slab()
    load.update(gravity=[0, 0, 0], pins={"base": list(enumerate(system["nodes"]))})
    system["skin"].update(level=0, rest_scale=1)
    neutral = kata.tissue_solve(ch, PATH, system, load)
    np.testing.assert_array_equal(neutral.part(PATH).positions, ch.part(PATH).positions)
    system["skin"]["rest_scale"] = 0.9
    shorter = kata.tissue_solve(ch, PATH, system, load)
    points = shorter.part(PATH).positions
    assert shorter.receipt["equilibrium"]["progress"]["converged"]
    assert np.linalg.norm(points[1] - points[0]) < 1
    system["skin"]["rest_scale"] = 0
    with pytest.raises(kata.KataError, match="rest_scale"):
        kata.tissue_solve(ch, PATH, system, load)


def test_cuda_skin_contact_and_shape_window() -> None:
    ch, system, load = slab()
    system["skin"].update(level=0, contacts=[[[0, 1], 1.2, 16], [[2, 3], 0.5, 20]])
    load["pins"]["base"] = list(enumerate(system["nodes"]))
    eq = kata.tissue_solve(ch, PATH, system, load).receipt["equilibrium"]
    assert eq["cuda"]["contacts"] == 2
    assert eq["contact_gaps_m"][0] > -0.2
    assert eq["contact_gaps_m"][1] > 0
    system["solver"]["shape_stop"] = {"steps": 3, "tolerance_m": 0.5}
    early = kata.tissue_solve(ch, PATH, system, load).receipt["equilibrium"]["progress"]
    assert early["shape_stable"]
    assert early["iterations"] == 3
    assert 0 < early["window_m"] <= 0.5
    system["solver"]["shape_stop"]["steps"] = 0
    with pytest.raises(kata.KataError, match="shape_stop"):
        kata.tissue_solve(ch, PATH, system, load)


def test_mixed_pin_groups_expose_locked_cells_and_shared_edges() -> None:
    ch, system, load = slab()
    load["pins"]["tip"] = [[2, system["nodes"][2]]]
    eq = kata.tissue_solve(ch, PATH, system, load).receipt["equilibrium"]
    assert eq["geometry"]["valid"]
    assert eq["pin_spans"] == {"edges": [[0, 2], [1, 2], [2, 4]], "locked_cells": {"core": [0]}}
    load["pins"]["base"].extend(load["pins"].pop("tip"))
    same = kata.tissue_solve(ch, PATH, system, load).receipt["equilibrium"]
    assert same["pin_spans"] == {"edges": [], "locked_cells": {}}
