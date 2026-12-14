from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

PATH = "body.skin"


def solid(radius: float, x: float) -> kata.Part:
    side = 16
    angles = np.arange(side) * (2 * np.pi / side)
    ring = np.column_stack((x + radius * np.cos(angles), radius * np.sin(angles), np.zeros(side)))
    vertices = np.vstack((ring, ring + np.array([0, 0, 0.2])))
    faces = []
    for a in range(side):
        b = (a + 1) % side
        faces.extend([[a, b, b + side], [a, b + side, a + side]])
    for i in range(1, side - 1):
        faces.extend([[0, i + 1, i], [side, i + side, i + 1 + side]])
    return kata.Part(vertices, faces)


def specimen() -> tuple[kata.Character, dict[str, Any], dict[str, Any]]:
    ch = kata.Character().with_part("sample", solid(0.05, 0))
    ch = ch.with_part("solid", solid(0.02, 1)).with_part("belly", solid(0.04, 1))
    lateral = [1, 0, 0]
    axis = {"start": [1, 0, 0], "end": [1, 0, 0.2], "lateral": lateral}
    fit = {
        "axis": {"start": [0, 0, 0], "end": [0, 0, 0.2], "lateral": lateral},
        "stations": [0.1, 0.5, 0.9],
        "sides": 8,
        "harmonics": 2,
        "fat_m": [0.01] * 3,
        "sources": [{"axis": axis, "parts": {"solid": "bone", "belly": "muscle"}}],
    }
    settings = {
        "layers": 4,
        "rigid": "bone",
        "support": "support",
        "fat": "pad",
        "materials": {
            key: {"mu": 2, "kappa": 24, "density": 0 if key == "bone" else 1, "stretch": 1}
            for key in ("bone", "muscle", "pad", "support")
        },
        "skin": {
            "level": 1,
            "tension": 1,
            "area_modulus": 2,
            "bending": 0.001,
            "bond": {"compression": 20, "separation": 10, "tangent": 3},
        },
        "solver": {"iterations": 500, "history": 8, "tolerance_n": 1e-7, "armijo": 0.0001, "barrier": 0.5},
    }
    return ch, fit, settings


def test_profiles_rebuild_without_source_meshes(tmp_path: Path) -> None:
    ch, fit, settings = specimen()
    report = kata.tissue_fit(ch, "sample", fit)
    assert not report["empty_sectors"]
    profile = report["profile"]
    np.testing.assert_allclose(profile["rings"][0]["core_m"], 0.04)
    cage = kata.tissue_mesh(kata.Character(), PATH, profile, settings)
    assert not cage.receipt["missing"]
    assert list(cage.receipt["pins"]) == ["solid"]
    system = cage.receipt["system"]
    assert set(system["blocks"]) == {"solid", "belly", "pad"}
    assert len(system["blocks"]["solid"]["cells"]) == 16 * 9
    solved = kata.tissue_solve(cage, PATH, {"from_mesh": True}, {"gravity": [0, 0, 0]})
    assert solved.receipt["equilibrium"]["progress"]["converged"]
    assert solved.receipt["equilibrium"]["geometry"]["valid"]
    file = tmp_path / "piece.glb"
    solved.save(file)
    saved = kata.load(file)[0]
    start, solve = kata.recipe(saved, PATH)["steps"]
    assert solve["params"]["system"] == {"from_mesh": True}
    params = start["params"]
    params["profile"]["rings"][1]["fat_m"] = 0.012
    edited = kata.revise(saved, PATH, start["step"], params)
    np.testing.assert_array_equal(edited.part(PATH).point_ids, cage.part(PATH).point_ids)
    np.testing.assert_array_equal(edited.part(PATH).face_ids, cage.part(PATH).face_ids)
    assert edited.part(PATH).positions[8, 0] == pytest.approx(0.052)
    assert saved.part(PATH).positions[8, 0] == pytest.approx(0.05)


def test_invalid_profiles_and_detached_solve() -> None:
    ch, fit, settings = specimen()
    with pytest.raises(kata.KataError, match="positive fat"):
        kata.tissue_fit(ch, "sample", {**fit, "fat_m": [0.06] * 3})
    with pytest.raises(kata.KataError, match="tissue_mesh"):
        kata.tissue_solve(ch, "sample", {"from_mesh": True}, {"gravity": [0, 0, 0]})
    profile = kata.tissue_fit(ch, "sample", fit)["profile"]
    profile["sectors"][0][0][0]["range"] = [-1, 1]
    with pytest.raises(kata.KataError, match="invalid span"):
        kata.tissue_mesh(kata.Character(), PATH, profile, settings)


def test_radial_fairing_respects_selection_and_reports_drift() -> None:
    ch, fit, _ = specimen()
    raw = kata.tissue_fit(ch, "sample", fit)
    settings = {"vertices": list(range(8, 16)), "fair": 1, "hinge": 0, "max_move_m": 0.001}
    smooth = kata.tissue_fit(ch, "sample", {**fit, "fair": {"settings": settings, "level": 1}})
    for i, (a, b) in enumerate(zip(raw["profile"]["rings"], smooth["profile"]["rings"], strict=True)):
        drift = np.array(b["core_m"]) - a["core_m"]
        assert (np.max(np.abs(drift)) > 0) == (i == 1)
        assert a["fat_m"] == b["fat_m"]
        origin = [*b["offset_m"], b["t"] * fit["axis"]["end"][2]]
        sample = kata.surface_section(ch, "sample", {"origin": origin, "normal": [0, 0, 1], "rays": [[1, 0, 0]]})
        assert smooth["radial_error_m"][i][0] == pytest.approx(b["core_m"][0] + b["fat_m"] - sample["radii"][0][0])


def test_shared_rigid_nodes_are_disclosed_and_pinned_once() -> None:
    ch, fit, settings = specimen()
    profile = kata.tissue_fit(ch, "sample", fit)["profile"]
    profile["materials"]["belly"] = "bone"
    for row in profile["sectors"]:
        for sector in row:
            sector.reverse()
    cage = kata.tissue_mesh(kata.Character(), PATH, profile, settings)
    shared = cage.receipt["shared_rigid"]
    assert shared
    assert all(names == ["belly", "solid"] for names in shared.values())
    indices = [i for pins in cage.receipt["pins"].values() for i, _ in pins]
    assert set(map(int, shared)) <= set(indices)
    assert len(set(indices)) == len(indices)
