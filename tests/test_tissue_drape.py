from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

SITES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 0]]) * 0.01
BAND = {
    "path_m": [[-0.001, 0, -0.001], [0.001, 0, -0.001]],
    "fade_m": [0.002, 0.006],
    "radius_m": 0.004,
    "lift_m": 0.0005,
}
CONFIG: dict[str, Any] = {
    "bands": {"pad": BAND, "edge": BAND},
    "length_m": 0.01,
    "iterations": 10,
    "relative_tolerance": 1e-5,
}


def panel() -> kata.Character:
    part = kata.Part(SITES, [[0, 1, 2], [0, 2, 3], [5, 3, 4], [5, 4, 1]], point_ids=[10, 11, 12, 13, 14, 10])
    return kata.Character().with_part("skin", part)


def test_shared_center_balances_tension_and_support() -> None:
    edit = kata.tissue_drape(panel(), "skin", CONFIG)
    p = edit.part("skin")
    report = edit.receipt["drape"]
    assert report["device"]
    assert report["converged"]
    assert not report["reversed_face_ids"]
    assert report["moved_points"] == 1
    # Center area is 2/3 of the squared spoke length. All four radial cotangent weights are one.
    np.testing.assert_allclose(p.positions[[0, 5], 2], 0.004 / 7, atol=1e-8)
    np.testing.assert_array_equal(p.positions[1:5], SITES[1:5].astype("f"))


def test_equilibrated_input_keeps_curvature_and_spreads_new_lift() -> None:
    raised = kata.tissue_drape(panel(), "skin", {**CONFIG, "length_m": 0})
    pad = {**BAND, "path_m": [[0, 0, 0.004]], "radius_m": 0, "lift_m": 0}
    settings = {**CONFIG, "bands": {"pad": pad}, "fiber_m": [0.01, 0, 0]}
    relaxed, info = kata.tissue_drape_basis(raised, "skin", settings, ["pad"])
    assert not info["preserve_rest"]
    assert relaxed[0, 2, 0] < raised.part("skin").positions[0, 2]

    settings["preserve_rest"] = True
    basis, report = kata.tissue_drape_basis(raised, "skin", settings, ["pad"])
    assert report["preserve_rest"]
    np.testing.assert_array_equal(basis[:, :, 0], raised.part("skin").positions)
    np.testing.assert_allclose(basis[:, :, 1], relaxed[:, :, 1])
    step = kata.recipe(raised, "skin")["steps"][-1]["step"]
    supported = kata.tissue_drape(raised, "skin", settings)
    assert supported.receipt["drape"]["moved_points"] == 0
    assert 0 < basis[0, 2, 1] < 1
    result = kata.revise(supported, "skin", step, {"settings": {"length_m": CONFIG["length_m"]}})
    expected = kata.tissue_drape(panel(), "skin", CONFIG)
    np.testing.assert_allclose(result.part("skin").positions, expected.part("skin").positions)


@pytest.mark.parametrize(("axis", "factor"), [([0, 0, 1], 7), ([1, 0, 0], 10), ([0, -1, 0], 10), ([1, 1, 0], 13)])
def test_only_tangential_fiber_tension_contributes(axis: list[int], factor: int) -> None:
    config = {**CONFIG, "fiber_m": (np.array(axis) * 0.01).tolist()}
    edit = kata.tissue_drape(panel(), "skin", config)
    np.testing.assert_allclose(edit.part("skin").positions[[0, 5], 2], 0.004 / factor, atol=1e-8)


def test_fiber_transmits_lift_only_along_its_axis() -> None:
    grid = np.array([[x, y, 0] for x in range(5) for y in range(5)]) * 0.01
    cells = [i for i in range(20) if i % 5 != 4]
    faces = [tri for i in cells for tri in ([i, i + 5, i + 1], [i + 1, i + 5, i + 6])]
    skin = kata.Character().with_part("skin", kata.Part(grid, faces))
    pad = {**BAND, "path_m": [grid[12].tolist()], "radius_m": 0}
    bed = {**pad, "lift_m": 0, "fade_m": [0.015, 0.019]}
    config = {**CONFIG, "length_m": 0, "fiber_m": [0.01, 0, 0], "bands": {"bed": bed, "pad": pad}}
    result = kata.tissue_drape(skin, "skin", config)
    z = result.part("skin").positions[:, 2].reshape(5, 5)
    # Three free nodes with a unit foundation and unit edge stiffness, pinned on either end.
    np.testing.assert_allclose(z[1:4, 2], np.array([1, 3, 1]) * (0.0005 / 7), atol=1e-8)
    np.testing.assert_allclose(z[:, [0, 1, 3, 4]], 0, atol=1e-8)


def test_drape_replays_a_single_band_and_preserves_seams(tmp_path: Path) -> None:
    original = panel()
    edit = kata.tissue_drape(original, "skin", {**CONFIG, "length_m": 0})
    step = kata.recipe(edit, "skin")["steps"][-1]["step"]
    path = tmp_path / "supported.glb"
    edit.save(path)
    saved = kata.load(path)[0]
    assert saved.part("skin").positions[0, 2] == pytest.approx(0.004)
    changed = kata.revise(saved, "skin", step, {"settings": {"bands": {"pad": {"lift_m": -0.001}}}})
    for field in ["point_ids", "face_ids", "indices"]:
        np.testing.assert_array_equal(getattr(changed.part("skin"), field), getattr(original.part("skin"), field))
    np.testing.assert_allclose(changed.part("skin").positions[[0, 5], 2], 0.0025)
    tense = kata.revise(changed, "skin", step, {"settings": {"fiber_m": [0.01, 0, 0]}})
    np.testing.assert_allclose(tense.part("skin").positions[[0, 5], 2], 0.0025 / 4)


def test_empty_support_has_no_effect() -> None:
    spec = {**CONFIG, "bands": {"far": {**BAND, "path_m": [[1, 1, 1]]}}}
    edit = kata.tissue_drape(panel(), "skin", spec)
    assert edit.receipt["drape"]["iterations"] == 0
    np.testing.assert_array_equal(edit.part("skin").positions, SITES.astype("f"))


def test_material_support_tracks_the_input_on_replay(tmp_path: Path) -> None:
    center = [0, 0, 0]
    fit = {
        "pairs": [{"source": center, "target": center}],
        "controls": {"height": [[0, [0, 0, 0.003]]]},
        "support_m": 0.005,
        "probe_m": 0.0001,
    }
    skin = kata.anatomy_warp(panel(), "skin", fit)
    step = kata.recipe(skin, "skin")["steps"][-1]["step"]
    band = {**BAND, "path_m": [{"point_weights": [[10, 2], [11, 1], [13, 1]]}]}
    settings = {**CONFIG, "length_m": 0, "bands": {"web": band}}
    edit = kata.tissue_drape(skin, "skin", settings)
    name = tmp_path / "support.glb"
    edit.save(name)
    saved = kata.load(name)[0]
    changed = kata.revise(saved, "skin", step, {"values": {"height": 1}})
    np.testing.assert_allclose(changed.part("skin").positions[[0, 5], 2], 0.006, atol=1e-8)
    raised = kata.anatomy_warp(panel(), "skin", fit, values={"height": 1})
    basis, info = kata.tissue_drape_basis(raised.value, "skin", settings, ["web"])
    np.testing.assert_allclose(info["paths_m"]["web"], [[0, 0, 0.0015]], atol=1e-8)
    np.testing.assert_allclose(basis[:, :, 0], changed.part("skin").positions, atol=1e-8)
    np.testing.assert_allclose(basis[[0, 5], 2, 1], 1)


@pytest.mark.parametrize(("weights", "error"), [([[7, 1]], "7"), ([[10, 1], [12, -1]], "nonzero"), ([], "nonzero")])
def test_unresolved_material_site_names_its_band(weights: list[list[int]], error: str) -> None:
    band = {**BAND, "path_m": [[0, 0, 0], {"point_weights": weights}]}
    with pytest.raises(kata.KataError, match=f"pad.*{error}"):
        kata.tissue_drape(panel(), "skin", {**CONFIG, "bands": {"pad": band}})


@pytest.mark.parametrize(("depth", "expected"), [(0.001, 0.0), (0.004, 0.002 / 4), (0.007, 0.004 / 7)])
def test_strongest_anchor_attenuates_lift_and_mobility(depth: float, expected: float) -> None:
    anchor = {**BAND, "anchor": True, "path_m": [[0, 0, depth]], "radius_m": 0, "lift_m": 0}
    bands = {**CONFIG["bands"], "attachment": anchor, "overlap": anchor}
    edit = kata.tissue_drape(panel(), "skin", {**CONFIG, "bands": bands})
    np.testing.assert_allclose(edit.part("skin").positions[[0, 5], 2], expected, atol=1e-8)


@pytest.mark.parametrize(
    "change",
    [
        {"fade_m": [0, 0]},
        {"path_m": []},
        {"radius_m": -0.1},
        {"anchor": True},
        {"lift_weights": [1]},
        {"anchor": True, "radius_m": 0, "lift_m": 0, "lift_weights": [0, 1]},
    ],
)
def test_invalid_support_names_the_band(change: dict[str, Any]) -> None:
    with pytest.raises(kata.KataError, match="thenar"):
        kata.tissue_drape(panel(), "skin", {**CONFIG, "bands": {"thenar": {**BAND, **change}}})


def test_existing_zero_area_is_not_a_drape_inversion() -> None:
    p = kata.Part([[0.0, 0.0, 0.0], [0.0, 0.001, 0.0], [0.0, 0.002, 0.0]], [[0, 1, 2]], face_ids=[151])
    edit = kata.tissue_drape(kata.Character().with_part("skin", p), "skin", CONFIG)
    assert edit.receipt["drape"]["degenerate_input_face_ids"] == [151]
    assert edit.receipt["drape"]["reversed_face_ids"] == []


def test_lift_tracks_a_muscle_through_driver_replay(tmp_path: Path) -> None:
    site = [0, 0, -0.001]
    fit = {
        "pairs": [{"source": site, "target": site}],
        "controls": {"depth": [[0, [0, 0, -0.001]]]},
        "paths": {"head": [site]},
        "support_m": 0.02,
        "probe_m": 1e-5,
    }
    skin = panel()
    rig = skin.with_part("atlas", skin.part("skin"))
    bones = kata.anatomy_register(rig, "atlas", fit)
    step = kata.recipe(bones, "atlas")["steps"][-1]["step"]
    settings = {
        **CONFIG,
        "driver": {"path": "atlas", "step": step},
        "bands": {"pad": {**BAND, "path_m": "head"}},
        "length_m": 0,
    }
    edit = kata.tissue_drape(bones, "skin", settings)
    np.testing.assert_allclose(edit.receipt["drape"]["driver"]["paths_m"]["head"], [site])
    assert edit.part("skin").positions[0, 2] == pytest.approx(0.0035)
    dest = tmp_path / "linked.glb"
    edit.save(dest)
    saved = kata.load(dest)[0]
    deep = kata.revise(saved, "atlas", step, {"values": {"depth": 1}})
    assert deep.part("skin").positions[0, 2] == pytest.approx(0.0025)
    back = kata.revise(deep, "atlas", step, {"values": {"depth": 0}})
    np.testing.assert_array_equal(back.part("skin").positions, edit.part("skin").positions)
    with pytest.raises(kata.KataError, match="absent"):
        kata.tissue_drape(bones, "skin", {**settings, "bands": {"pad": {**BAND, "path_m": "absent"}}})


def test_lift_basis_matches_edits_with_fibers_and_anchors() -> None:
    skin = panel()
    before = kata.recipe(skin, "skin")
    anchor = {**BAND, "anchor": True, "path_m": [[0, 0, 0.004]], "radius_m": 0, "lift_m": 0}
    weak = {**BAND, "path_m": [[0, 0, 0.004]]}
    config = {**CONFIG, "bands": {"weak": weak, "pad": BAND, "hold": anchor}, "fiber_m": [0.01, 0, 0]}
    basis, info = kata.tissue_drape_basis(skin, "skin", config, ["weak", "pad"])
    assert basis.shape == (6, 3, 3)
    assert [r["band"] for r in info["responses"]] == ["weak", "pad"]
    assert all(r["converged"] for r in info["responses"])
    assert kata.recipe(skin, "skin") == before
    base = kata.tissue_drape(skin, "skin", config)
    np.testing.assert_array_equal(basis[:, :, 0], base.part("skin").positions)
    np.testing.assert_allclose(basis[[0, 5], 2, 1:], np.array([[0.25, 0.5]] * 2) / 5.5, atol=1e-7)
    settings = {
        **config,
        "bands": {"weak": {**weak, "lift_m": -0.0005}, "pad": {**BAND, "lift_m": 0.0025}, "hold": anchor},
    }
    target = kata.tissue_drape(skin, "skin", settings)
    np.testing.assert_allclose(basis @ [1, -0.001, 0.002], target.part("skin").positions, atol=1e-8)
    with pytest.raises(kata.KataError, match="hold"):
        kata.tissue_drape_basis(skin, "skin", config, ["hold"])


def test_basis_with_no_controls_returns_base_only() -> None:
    basis, info = kata.tissue_drape_basis(panel(), "skin", CONFIG, [])
    assert basis.shape == (6, 3, 1)
    assert info["converged"]
    np.testing.assert_allclose(basis[[0, 5], 2, 0], 0.004 / 7, atol=1e-8)


def test_signed_lift_profile_and_basis_replay(tmp_path: Path) -> None:
    route = [[-0.01, 0, 0], [-0.005, 0, 0], [0.01, 0, 0]]
    band = {**BAND, "radius_m": 0, "path_m": route, "lift_weights": [1, -1, 0.5]}
    settings = {**CONFIG, "bands": {"ridge": band}, "length_m": 0}
    body = panel()
    basis, report = kata.tissue_drape_basis(body, "skin", settings, ["ridge"])
    assert report["converged"]
    profile = np.array([-0.5, 0.5, 0, 1, 0, -0.5])
    np.testing.assert_allclose(basis[:, 2, 1], profile, atol=1e-7)
    np.testing.assert_allclose(basis[:, 2, 0], profile * 0.0005, atol=1e-9)
    edit = kata.tissue_drape(body, "skin", settings)
    step = kata.recipe(edit, "skin")["steps"][-1]["step"]
    file = tmp_path / "profile.glb"
    edit.save(file)
    saved = kata.load(file)[0]
    np.testing.assert_array_equal(saved.part("skin").positions, basis[:, :, 0])
    full = {"lift_weights": [1, 1, 1]}
    revised = kata.revise(saved, "skin", step, {"settings": {"bands": {"ridge": full}}})
    np.testing.assert_allclose(revised.part("skin").positions[:, 2], [0.0005, 0.0005, 0, 0.0005, 0, 0.0005])


def test_zero_lift_weight_preserves_radius_and_mobility() -> None:
    settings = {**CONFIG, "bands": {"pad": {**BAND, "lift_weights": [0, 0]}}}
    basis, _ = kata.tissue_drape_basis(panel(), "skin", settings, ["pad"])
    np.testing.assert_allclose(basis[[0, 5], 2, 0], 0.003 / 7, atol=1e-8)
    np.testing.assert_array_equal(basis[:, :, 1], 0)


def test_coupled_profiles_drive_multiple_material_paths(tmp_path: Path) -> None:
    path = [{"point_weights": [[13, 1]]}, {"point_weights": [[11, 1]]}]
    ridge = {
        **BAND,
        "path_m": path,
        "radius_m": 0,
        "lift_weights": [2, -1],
        "profiles": {"tilt": [1, -1], "fullness": [0, 2]},
    }
    pad = {**BAND, "radius_m": 0, "path_m": [[0, 0, 0]], "profiles": {"fullness": [-0.5]}}
    spec = {**CONFIG, "bands": {"ridge": ridge, "pad": pad}, "length_m": 0, "values_m": {"tilt": 0.002}}
    original = panel()
    controls = ["fullness", "ridge", "tilt", "pad"]
    basis, report = kata.tissue_drape_basis(original, "skin", spec, controls)
    assert report["values_m"] == {"fullness": 0, "tilt": 0.002}
    assert [r.get("profile", r.get("band")) for r in report["responses"]] == controls
    np.testing.assert_allclose(
        basis[[0, 1, 3], 2],
        [[0.00075, 0.5, 0.5, 0, 1], [-0.0025, 2, -1, -1, 0], [0.003, 0, 2, 1, 0]],
        atol=1e-8,
    )
    edit = kata.tissue_drape(original, "skin", spec)
    step = kata.recipe(edit, "skin")["steps"][-1]["step"]
    dest = tmp_path / "shared.glb"
    edit.save(dest)
    saved = kata.load(dest)[0]
    changes = {"values_m": {"fullness": 0.001, "tilt": -0.001}}
    revised = kata.revise(saved, "skin", step, {"settings": changes})
    target = basis @ [1, 0.001, 0, -0.003, 0]
    np.testing.assert_allclose(revised.part("skin").positions, target, atol=1e-8)
    np.testing.assert_array_equal(revised.part("skin").point_ids, original.part("skin").point_ids)


@pytest.mark.parametrize(
    ("band", "values", "error"),
    [
        ({"profiles": {"wave": [1]}}, {}, "wave"),
        ({"profiles": {"pad": [1, 1]}}, {}, "conflicts"),
        ({"profiles": {"wave": [1, 1]}, "anchor": True, "radius_m": 0, "lift_m": 0}, {}, "non-anchor"),
        ({}, {"unknown": 0}, "unknown"),
    ],
)
def test_invalid_lift_profile(band: dict[str, Any], values: dict[str, float], error: str) -> None:
    config = {**CONFIG, "bands": {"pad": {**BAND, **band}}, "values_m": values}
    with pytest.raises(kata.KataError, match=error):
        kata.tissue_drape(panel(), "skin", config)
