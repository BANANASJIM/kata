"""Simulate algorithm tests backed by the Stark C++ solver."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import shape, simulate, source
from kata.core import packing
from kata.core.value import Data, Geometry

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.solver
def test_soft_solve_returns_unique_points_for_seam_split_geometry() -> None:
    sheet = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.05, 0.0], [0.05, 0.05, 0.0], [0.1, 0.05, 0.0]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[100, 101, 102, 103, 104, 105],
    ).replace(
        corner={"uv": [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0], [0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]]},
    )
    assert len(packing.from_geometry(sheet)["positions"]) == 8
    soft = simulate.soften(sheet, material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0})
    results, _ = simulate.soft_solve(
        bodies={"sheet": {"fixed": [100, 102, 103, 105]}},
        iterations=50,
        tolerance_n=1e-6,
        sheet=soft,
    )
    result = results["sheet"]
    assert np.array_equal(result.arrays["id"], sheet.point["id"])
    assert result.arrays["position"].shape == (6, 3)
    assert result.arrays["position"].dtype == np.float32
    placed, report = shape.place(soft, result)
    assert report == {"moved": 6, "missing": []}
    assert np.array_equal(placed.corner["uv"], sheet.corner["uv"])


SOLID = {"kind": "solid", "mu_pa": 800.0, "kappa_pa": 2400.0}
SURFACE = {"tension_n_m": 40.0, "area_n_m": 80.0}
VOLUME = {"cells": [[0, 1, 2, 3]], "fiber": [0, 0, 1], "stretch": 1.0}
CENTRE = [0.025] * 3
SUBDIVIDED = VOLUME | {
    "cells": [[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]],
    "interior": [[CENTRE, CENTRE]],
}


def _pad() -> Geometry:
    return Geometry.polygons([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])


def test_measure_stored_rest_and_clear_on_rigid() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    scaled = pad.replace(point={"position": 2 * pad.point["position"]})
    assert simulate.measure_rest(scaled)["volume_m3"] == pytest.approx(0.001 / 6)
    rigid = simulate.soften(scaled, material={"kind": "rigid"})
    assert "rest" not in rigid.point
    assert simulate.measure_rest(rigid)["extent_m"] == pytest.approx([0.2] * 3)
    sheet = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    assert simulate.measure_rest(sheet)["unmeasured"]


@pytest.mark.parametrize("mu", [0, -1, np.inf, np.nan])
def test_invalid_modulus(mu: float) -> None:
    with pytest.raises(ValueError, match=r"mu_pa|Out of range float"):
        simulate.soften(_pad(), material=SOLID | {"mu_pa": mu})


@pytest.mark.solver
def test_solid_continuation() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    bodies = {"pad": {"fixed": [0, 1, 2], "volume": SUBDIVIDED | {"stretch": 0.9}}}
    first, _ = simulate.soft_solve(bodies=bodies, iterations=100, tolerance_n=1e-6, pad=pad)
    state = first["pad"]
    assert state.arrays["interior"].shape == (1, 3)
    assert state.value["rest_digest"]
    assert state.value["volume_ratio"] < 1
    assert state.value["peak_m"] > 0
    second, report = simulate.soft_solve(bodies=bodies, iterations=100, tolerance_n=1e-6, pad=pad, start=state)
    np.testing.assert_allclose(second["pad"].arrays["position"], state.arrays["position"], atol=1e-6)
    assert report["progress"]["start"] == "given"
    reshaped = pad.replace(point={"rest": pad.point["rest"] * 2})
    _, changed = simulate.soft_solve(bodies=bodies, iterations=100, tolerance_n=1e-6, pad=reshaped, start=state)
    assert any("rest shape changed" in warning for warning in changed["warnings"])


def test_material_rejects_unknown_kind_and_fields() -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        simulate.soften(_pad(), material={"kind": "foam"})
    with pytest.raises(ValueError, match="unknown field"):
        simulate.soften(_pad(), material=SOLID | {"extra": 1})


@pytest.mark.solver
def test_continue_pad_with_moving_rigid_collider() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    cap = Geometry.polygons([[-0.3, -0.3, 0.12], [0.6, -0.3, 0.12], [-0.3, 0.6, 0.12]], [0, 1, 2])
    bodies = {
        "pad": {
            "fixed": [0, 1, 2],
            "thickness_m": 0.001,
            "volume": VOLUME | {"stretch": 0.9},
        },
        "cap": {"thickness_m": 0.001},
    }
    contacts = [["pad", "cap"]]
    first, _ = simulate.soft_solve(bodies=bodies, contacts=contacts, iterations=100, tolerance_n=1e-6, pad=pad, cap=cap)
    assert first["pad"].value["body"] == "pad"
    moved = cap.replace(point={"position": cap.point["position"] + [0, 0, 0.01]})
    second, report = simulate.soft_solve(
        bodies=bodies, contacts=contacts, iterations=100, tolerance_n=1e-6, pad=pad, cap=moved, start=first["pad"]
    )
    assert report["progress"]["start"] == "given"
    np.testing.assert_allclose(second["cap"].arrays["position"], moved.point["position"])
    assert second["cap"].value["peak_m"] == 0
    np.testing.assert_allclose(second["pad"].arrays["position"], first["pad"].arrays["position"], atol=1e-6)


@pytest.mark.solver
@pytest.mark.parametrize(
    ("field", "element"),
    [
        ("tri_rest", [{"dm_inv": [1, 0, 0, 1], "area": 0.5}]),
        ("segments", [{"a": 0, "b": 1, "rest_m": 1, "stiffness_n_m": 1, "tension_only": False}]),
        ("hinges", [{"verts": [0, 1, 2, 3], "rest_angle": 0, "edge_over_height": 1, "stiffness": 1}]),
        ("surface_moduli_n_m", SURFACE),
    ],
)
def test_composite_fields_rejected_on_rigid(field: str, element: object) -> None:
    pad = simulate.soften(_pad(), material={"kind": "rigid"})
    with pytest.raises(ValueError, match="require a soft body"):
        simulate.soft_solve(bodies={"pad": {field: element}}, iterations=50, tolerance_n=1e-6, pad=pad)


@pytest.mark.solver
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"tri_rest": [{"dm_inv": [1, 0, 0, 1], "area": 0.5}]}, "surface_moduli_n_m"),
        ({"surface_moduli_n_m": SURFACE | {"area_n_m": 0}}, r"surface_moduli_n_m\.area_n_m"),
        ({"surface_moduli_n_m": [40, 80]}, "surface_moduli_n_m"),
        ({"surface_moduli_n_m": {"tension_n_m": 40}}, "area_n_m"),
        ({"volume": VOLUME | {"cell_moduli_pa": [[1, 2], [3, 4]]}}, "cell_moduli_pa"),
        ({"volume": VOLUME | {"cell_moduli_pa": [[1, -1]]}}, "cell_moduli_pa"),
    ],
)
def test_invalid_solid_layers(settings: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _loaded_pad(**settings)


def _loaded_pad(**settings: object) -> Data:
    body = {"fixed": [0, 1, 2], "loads_n": {3: [0.0, 0.0, -1.0]}, "volume": SUBDIVIDED} | settings
    result, report = simulate.soft_solve(
        bodies={"pad": body}, iterations=120, tolerance_n=1e-6, pad=simulate.soften(_pad(), material=SOLID)
    )
    assert report["progress"]["converged"]
    assert report["geometry"]["inverted_cells"]["pad"] == []
    state = result["pad"]
    assert isinstance(state, Data)
    return state


@pytest.mark.solver
def test_stiffening_mirrored_cells_mirrors_the_displacement() -> None:
    soft = [SOLID["mu_pa"], SOLID["kappa_pa"]]
    stiff = [8000.0, 24000.0]
    x = _loaded_pad(volume=SUBDIVIDED | {"cell_moduli_pa": [soft, stiff, soft, soft]})
    y = _loaded_pad(volume=SUBDIVIDED | {"cell_moduli_pa": [soft, soft, stiff, soft]})
    tip = x.arrays["position"][3]
    assert tip[2] > _loaded_pad().arrays["position"][3, 2]
    assert tip[0] > tip[1]
    np.testing.assert_allclose(tip[[1, 0, 2]], y.arrays["position"][3], atol=1e-6)


@pytest.mark.solver
def test_surface_membrane_shell_and_explicit_metric_on_one_solid() -> None:
    plain = _loaded_pad()
    membrane = _loaded_pad(surface_moduli_n_m=SURFACE)
    shell = _loaded_pad(surface_moduli_n_m=SURFACE, bending_nm=1e-3)
    assert plain.arrays["position"][3, 2] < membrane.arrays["position"][3, 2] < shell.arrays["position"][3, 2]

    pad = _pad()
    larger = 1.15 * pad.point["position"].astype(np.float64)
    tri_rest = []
    for a, b, c in larger[pad.corner["point"].reshape(-1, 3)]:
        edges = np.array([b - a, c - a])
        flat = np.linalg.cholesky(edges @ edges.T).T
        tri_rest.append({"dm_inv": np.linalg.inv(flat).ravel().tolist(), "area": np.linalg.det(flat) / 2})
    expanded = _loaded_pad(surface_moduli_n_m=SURFACE, tri_rest=tri_rest)
    assert expanded.arrays["position"][3, 2] > pad.point["position"][3, 2]


@pytest.mark.solver
def test_interior_cable_only_pulls_when_taut() -> None:
    cable = {"a": 3, "b": 4, "stiffness_n_m": 200.0, "tension_only": True}
    layers = {"surface_moduli_n_m": SURFACE, "bending_nm": 1e-3}
    plain = _loaded_pad(**layers)
    slack = _loaded_pad(**layers, segments=[cable | {"rest_m": 0.09}])
    taut = _loaded_pad(**layers, segments=[cable | {"rest_m": 0.05}])
    for key in ("position", "interior"):
        np.testing.assert_allclose(slack.arrays[key], plain.arrays[key], atol=1e-6)
    assert taut.arrays["position"][3, 2] < plain.arrays["position"][3, 2]
    assert taut.arrays["interior"][0, 0] > plain.arrays["interior"][0, 0]


@pytest.mark.solver
def test_contact_counts_and_passive_crossing_use_original_faces() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    cap = Geometry.polygons([[-0.3, -0.3, 0.102], [0.6, -0.3, 0.102], [-0.3, 0.6, 0.102]], [0, 1, 2])
    # The first face collapses when pinned seam copies are welded.
    plate = Geometry.polygons(
        [[-0.3, -0.3, 0.05], [0.6, -0.3, 0.05], [-0.3, 0.6, 0.05], [-0.3, 0.6, 0.05]], [[0, 2, 3], [0, 1, 2]]
    )
    bodies = {
        "pad": {"fixed": [0, 1, 2], "volume": VOLUME, "thickness_m": 0.002},
        "cap": {"thickness_m": 0.002},
        "plate": {},
    }

    def solve(audit: list[list[str]]) -> tuple[Data, dict[str, Any]]:
        results, report = simulate.soft_solve(
            bodies=bodies,
            contacts=[["pad", "cap"], ["pad", "pad"]],
            audit_contacts=audit,
            iterations=100,
            tolerance_n=1e-6,
            pad=pad,
            cap=cap,
            plate=plate,
        )
        assert report["progress"]["converged"]
        return results["pad"], report["geometry"]

    baseline, before = solve([])
    result, geometry = solve([["plate", "pad"], ["cap", "pad"]])
    np.testing.assert_array_equal(result.arrays["position"], baseline.arrays["position"])
    assert before["crossing_free"]
    assert not geometry["crossing_free"]
    assert "checked_pairs" not in geometry
    assert [d["parts"] for d in geometry["distances"]] == [["cap", "pad"], ["pad", "pad"], ["pad", "plate"]]
    active, adjacent, passive = geometry["distances"]
    assert active["source"] == "contact"
    assert 0 < active["minimum_m"] < 0.004
    assert active["active_pairs"] == 3
    assert active["witness"][0] == 0
    assert active["witness"][1] in (1, 2, 3)
    assert adjacent == {
        "parts": ["pad", "pad"],
        "minimum_m": None,
        "witness": None,
        "active_pairs": 0,
        "source": "contact",
    }
    assert passive["source"] == "audit"
    assert passive["active_pairs"] == 0
    assert passive["minimum_m"] == 0
    assert passive["witness"] in geometry["issues"][0]["crossing"]
    assert passive["witness"][1] == 1


@pytest.mark.solver
def test_self_contact_counts_each_disjoint_pair_once() -> None:
    sheet = Geometry.polygons(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.003], [0.1, 0, 0.003], [0, 0.1, 0.003]],
        [[0, 1, 2], [3, 4, 5]],
    )
    _, report = simulate.soft_solve(
        bodies={"m": {"fixed": [0, 1, 2, 3, 4], "thickness_m": 0.002, "guide_n_m": 10.0}},
        contacts=[["m", "m"]],
        iterations=100,
        tolerance_n=1e-6,
        m=simulate.soften(sheet, material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0}),
    )
    assert report["progress"]["converged"]
    (entry,) = report["geometry"]["distances"]
    assert entry["witness"] == [0, 1]
    assert 0 < entry["minimum_m"] < 0.004
    assert entry["active_pairs"] == 1


@pytest.mark.solver
def test_continue_multiple_bodies_from_their_own_results() -> None:
    pad = _pad()
    other = pad.replace(point={"position": pad.point["position"] + [0, 0, 0.2]})
    parts = {"a": simulate.soften(pad, material=SOLID), "b": simulate.soften(other, material=SOLID)}
    bodies = {}
    for name, part in parts.items():
        centre = part.point["position"].mean(axis=0).tolist()
        volume = SUBDIVIDED | {"stretch": 0.9, "interior": [[centre, centre]]}
        bodies[name] = {"fixed": [0, 1, 2], "volume": volume}
    first, _ = simulate.soft_solve(bodies=bodies, iterations=100, tolerance_n=1e-6, **parts)
    state = simulate.soft_state(**first)
    for name, result in first.items():
        assert state.value["bodies"][name]["rest_digest"] == result.value["rest_digest"]
        for key in ("position", "interior"):
            np.testing.assert_array_equal(state.arrays[f"{name}/{key}"], result.arrays[key])
    second, report = simulate.soft_solve(
        bodies=bodies, iterations=100, tolerance_n=1e-6, start=state, audit_contacts=[["a", "b"]], **parts
    )
    assert report["progress"]["start"] == "given"
    (entry,) = report["geometry"]["distances"]
    assert entry["source"] == "audit"
    assert entry["minimum_m"] == pytest.approx(
        second["b"].arrays["position"][0, 2] - second["a"].arrays["position"][3, 2], abs=1e-6
    )
    for name in parts:
        assert second[name].value["peak_m"] < 1e-6 < first[name].value["peak_m"]
        np.testing.assert_allclose(second[name].arrays["interior"], first[name].arrays["interior"], atol=1e-6)
    with pytest.raises(ValueError, match="belongs to body"):
        simulate.soft_state(a=first["b"])
    with pytest.raises(TypeError, match="soft_state"):
        simulate.soft_solve(bodies=bodies, iterations=100, tolerance_n=1e-6, start=first, **parts)


@pytest.mark.solver
def test_welded_seam_is_adjacent_in_self_audit() -> None:
    plate = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [3, 4, 5]]
    )
    _, report = simulate.soft_solve(
        bodies={"pad": {"volume": VOLUME, "fixed": [0, 1, 2]}, "plate": {}},
        pad=simulate.soften(_pad(), material=SOLID),
        plate=plate,
        audit_contacts=[["plate", "plate"]],
        iterations=50,
        tolerance_n=1e-6,
    )
    (entry,) = report["geometry"]["distances"]
    assert entry["minimum_m"] is None
    assert entry["witness"] is None


def test_audit_requires_faces_before_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KATA_STARK", str(tmp_path / "missing-helper"))
    flat = Geometry.polygons([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [0, 1, 2])
    with pytest.raises(ValueError, match=r"flat: .*no face with area"):
        simulate.soft_solve(
            bodies={"pad": {"volume": VOLUME, "fixed": [0, 1, 2]}, "flat": {}},
            pad=simulate.soften(_pad(), material=SOLID),
            flat=flat,
            audit_contacts=[["flat", "pad"]],
            iterations=50,
            tolerance_n=1e-6,
        )


@pytest.mark.solver
def test_soft_state_continues_recipe_slots(tmp_path: Path) -> None:
    assert kata.spec("soft_solve")["inputs"]["start"]["type"] == ["Data"]
    assert "Mapping" not in kata.spec("soft_solve")["signature"]
    assert kata.spec("soft_state")["inputs"]["states"]["type"] == ["Data"]
    lib = kata.Library(tmp_path / "library")
    pad = lib.add("pad", _pad(), kind="geometry", source="test", author="test", license="MIT")
    character = kata.Character(lib).apply(source.load, "pad", value=pad).apply(simulate.soften, "pad", material=SOLID)
    bodies = {
        name: {"fixed": [0, 1, 2], "volume": SUBDIVIDED | {"stretch": stretch}}
        for name, stretch in [("a", 0.9), ("b", 1.1)]
    }
    settings = {"bodies": bodies, "iterations": 100, "tolerance_n": 1e-6, "a": "pad", "b": "pad"}
    slots = {"a": "first/a", "b": "first/b"}
    first = character.apply(simulate.soft_solve, slots, id="first", **settings)
    bundled = first.apply(simulate.soft_state, "state", **slots)
    kata.save(bundled, tmp_path / "saved")
    reopened = kata.open(tmp_path / "saved", lib)
    second = reopened.apply(simulate.soft_solve, {"a": "next/a", "b": "next/b"}, id="next", start="state", **settings)
    for name, slot in slots.items():
        previous, current = first[slot], second[f"next/{name}"]
        assert isinstance(previous, Data)
        assert isinstance(current, Data)
        assert current.value["peak_m"] < 1e-6 < previous.value["peak_m"]
        np.testing.assert_allclose(current.arrays["interior"], previous.arrays["interior"], atol=1e-6)
