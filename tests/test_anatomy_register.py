from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)
ROTATION = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
SHIFT = np.array([2, 3, 1])


def atlas() -> kata.Character:
    part = kata.Part(POINTS, [[0, 1, 2], [2, 3, 4]], point_ids=[41, 31, 21, 11, 1], regions={"blade": [1]})
    bind = np.stack([np.eye(4)] * 2)
    bind[1, 0, 3] = -1
    skeleton = kata.Skeleton(["root", "child"], [-1, 0], POINTS[:2], [[0, 0, 0, 1]] * 2, np.ones((2, 3)), bind)
    return kata.Character().with_part("bones", part).with_skeleton(skeleton)


def fit(points: np.ndarray[Any, np.dtype[np.float64]]) -> dict[str, Any]:
    return {
        "pairs": [{"source": p.tolist(), "target": q.tolist()} for p, q in zip(POINTS, points, strict=True)],
        "probe_m": 0.001,
        "paths": {"flexor": POINTS[:2].tolist()},
        "anchors": {"tip": {"point_id": 1}, "joint": POINTS[1].tolist()},
    }


def test_register_rest_atlas(tmp_path: Path) -> None:
    target = (POINTS * [2, 1, 1]) @ ROTATION.T + SHIFT
    edit = kata.anatomy_register(atlas(), "bones", fit(target))
    result = edit.receipt["registration"]
    assert result["cuda"]["device"]
    assert result["cuda"]["samples"] == len(POINTS)
    assert result["folded_point_ids"] == []
    assert result["min_determinant"] == pytest.approx(2)
    np.testing.assert_allclose(result["paths_m"]["flexor"], target[:2])
    np.testing.assert_allclose(result["anchors_m"]["tip"], target[-1])
    np.testing.assert_allclose(result["anchors_m"]["joint"], target[1])
    mesh = edit.part("bones")
    np.testing.assert_array_equal(mesh.regions["blade"], [1])
    np.testing.assert_array_equal(mesh.point_ids, [41, 31, 21, 11, 1])
    np.testing.assert_allclose(mesh.positions, target)
    world = kata.world_matrices(edit.value)
    np.testing.assert_allclose(world[:, :3, 3], target[:2], atol=1e-6)
    np.testing.assert_allclose(world[1, :3, :3], ROTATION, atol=1e-6)
    assert edit.value.skeleton is not None
    np.testing.assert_allclose(world @ edit.value.skeleton.inverse_binds, [np.eye(4)] * 2, atol=1e-6)
    file = tmp_path / "atlas.glb"
    edit.save(file)
    loaded = kata.load(file)[0]
    step = kata.recipe(loaded, "bones")["steps"][-1]["step"]
    revised = kata.revise(loaded, "bones", step, {"fit": fit(POINTS)})
    np.testing.assert_allclose(revised.part("bones").positions, POINTS, atol=1e-6)
    np.testing.assert_allclose(kata.world_matrices(revised.value), kata.world_matrices(atlas()), atol=1e-6)


def test_register_radial_interpolation_and_world_field() -> None:
    target = POINTS.copy()
    target[-1, 0] += 0.25
    trial = fit(target)
    trial["field"] = {"terms": [{"at": {"point": [0, 0, 0]}, "extent": 0.5, "falloff": [0, 1], "move": [0, 0, 0.1]}]}
    edit = kata.anatomy_register(atlas(), "bones", trial)
    target[0, 2] += 0.1
    np.testing.assert_allclose(edit.part("bones").positions, target, atol=1e-6)
    assert edit.receipt["registration"]["residual_m"][0] == pytest.approx(0.1)
    np.testing.assert_allclose(kata.world_matrices(edit.value)[0, :3, 3], target[0], atol=1e-6)


def test_register_diagnostics() -> None:
    edit = kata.anatomy_register(atlas(), "bones", fit(-POINTS))
    assert edit.receipt["warnings"]
    assert edit.receipt["registration"]["folded_point_ids"] == [41, 31, 21, 11, 1]
    trial = fit(POINTS)
    trial["pairs"][-1] = trial["pairs"][0]
    with pytest.raises(kata.KataError, match="non-coplanar"):
        kata.anatomy_register(atlas(), "bones", trial)
    with pytest.raises(kata.KataError, match="anchor point ID"):
        kata.anatomy_register(atlas(), "bones", {**fit(POINTS), "anchors": {"tip": {"point_id": 2}}})


def test_shared_registration_controls(tmp_path: Path) -> None:
    trial = fit(POINTS)
    trial["controls"] = {
        "length": [[i, [1, 0, 0]] for i in (1, 4)],
        "depth": [[i, [0, 0, 1]] for i in (3, 4)],
    }
    edit = kata.anatomy_register(atlas(), "bones", trial, values={"length": 0.2})
    notes = edit.receipt["registration"]
    assert notes["values"] == {"length": 0.2, "depth": 0}
    np.testing.assert_allclose(notes["targets_m"], POINTS * [1.2, 1, 1])
    np.testing.assert_allclose(notes["paths_m"]["flexor"], POINTS[:2] * [1.2, 1, 1], atol=1e-6)
    file = tmp_path / "controlled.glb"
    edit.save(file)
    loaded = kata.load(file)[0]
    step = kata.recipe(loaded, "bones")["steps"][-1]["step"]
    changed = kata.revise(loaded, "bones", step, {"values": {"depth": -0.15}})
    np.testing.assert_allclose(changed.part("bones").positions, POINTS * [1.2, 1, 0.85], atol=1e-6)
    np.testing.assert_allclose(kata.world_matrices(changed.value), kata.world_matrices(loaded), atol=1e-6)
    with pytest.raises(kata.KataError, match="unknown registration control"):
        kata.anatomy_register(atlas(), "bones", trial, values={"typo": 1})
    trial["controls"]["depth"][0][0] = len(POINTS)
    with pytest.raises(kata.KataError, match="missing pair"):
        kata.anatomy_register(atlas(), "bones", trial)


def test_follow_registration_through_skin_to_nails(tmp_path: Path) -> None:
    model = fit(POINTS)
    model["controls"] = {
        "length": [[i, [1, 0, 0]] for i in (1, 4)],
        "depth": [[i, [0, 0, 1]] for i in (3, 4)],
    }
    shell = kata.Part(POINTS[:3] + 0.5, [[0, 1, 2]], point_ids=[70, 90, 80])
    nails = shell.replace(positions=shell.positions + np.array([0, 0, 0.1]))
    c = atlas().with_part("skin", shell).with_part("nails", nails)
    bones = kata.anatomy_register(c, "bones", model, values={"length": 0.2})
    base = kata.recipe(bones, "bones")["steps"][-1]["step"]
    skin = kata.anatomy_follow(bones, "skin", "bones", base, values={"depth": 0.1})
    layer = kata.recipe(skin, "skin")["steps"][-1]["step"]
    result = kata.anatomy_follow(skin, "nails", "skin", layer)
    assert result.receipt["registration"]["values"] == {"length": 0.2, "depth": 0.1}
    assert result.receipt["registration"]["anchors_m"] == {}
    np.testing.assert_allclose(kata.world_matrices(result.value), kata.world_matrices(bones.value))
    assert kata.recipe(result, "nails")["steps"][-1]["params"] == {"driver": "skin", "step": layer, "values": {}}
    result.save(tmp_path / "layers.glb")
    loaded = kata.load(tmp_path / "layers.glb")[0]
    changed = kata.revise(loaded, "bones", base, {"values": {"length": 0.4, "depth": -0.2}})
    np.testing.assert_allclose(changed.part("bones").positions, POINTS * [1.4, 1, 0.8], atol=1e-6)
    for path, rest in (("skin", shell), ("nails", nails)):
        np.testing.assert_allclose(changed.part(path).positions, rest.positions * [1.4, 1, 1.1], atol=1e-6)
        np.testing.assert_array_equal(changed.part(path).point_ids, rest.point_ids)
    released = kata.revise(changed, "skin", layer, {"values": {"depth": None}})
    np.testing.assert_allclose(released.part("nails").positions, nails.positions * [1.4, 1, 0.8], atol=1e-6)
    np.testing.assert_allclose(kata.world_matrices(released.value), kata.world_matrices(changed.value))


def test_follow_requires_an_independent_registration() -> None:
    c = atlas().with_part("skin", atlas().part("bones"))
    edit = kata.anatomy_register(c, "bones", fit(POINTS))
    first, last = kata.recipe(edit, "bones")["steps"]
    with pytest.raises(kata.KataError, match="not a registration"):
        kata.anatomy_follow(edit, "skin", "bones", first["step"])
    with pytest.raises(kata.KataError, match="no step"):
        kata.anatomy_follow(edit, "skin", "bones", "missing")
    skin = kata.anatomy_follow(edit, "skin", "bones", last["step"])
    child = kata.recipe(skin, "skin")["steps"][-1]
    with pytest.raises(kata.KataError, match="cycle"):
        kata.anatomy_follow(skin, "bones", "skin", child["step"])
    with pytest.raises(kata.KataError, match="unknown registration control"):
        kata.revise(skin, "skin", child["step"], {"values": {"missing": 1}})


def test_revised_chain_refreshes_later_skeleton_inputs(tmp_path: Path) -> None:
    first = kata.anatomy_register(atlas(), "bones", fit(POINTS))
    both = kata.anatomy_register(first, "bones", fit(POINTS @ ROTATION.T))
    a, b = [row["step"] for row in kata.recipe(both, "bones")["steps"][-2:]]
    changed = kata.revise(both, "bones", a, {"fit": fit(POINTS + SHIFT)})
    target = (POINTS + SHIFT) @ ROTATION.T
    np.testing.assert_allclose(changed.part("bones").positions, target, atol=1e-6)
    np.testing.assert_allclose(kata.world_matrices(changed.value)[:, :3, 3], target[:2], atol=1e-6)
    changed.save(tmp_path / "chain.glb")
    loaded = kata.load(tmp_path / "chain.glb")[0]
    last = kata.revise(loaded, "bones", b, {"fit": fit(POINTS)})
    world = kata.world_matrices(last.value)
    np.testing.assert_allclose(world[:, :3, 3], POINTS[:2] + SHIFT, atol=1e-6)
    assert last.value.skeleton is not None
    np.testing.assert_allclose(world @ last.value.skeleton.inverse_binds, [np.eye(4)] * 2, atol=1e-6)


def test_control_basis_predicts_a_non_affine_revision() -> None:
    trial = fit(POINTS + SHIFT)
    trial["controls"] = {
        "outer": [[4, [0.5, 0.2, 0]], [4, [0.5, 0, 0]]],
        "inner": [[0, [0, 1, 0]], [2, [0, 0, 0.2]]],
    }
    points = POINTS * 0.75
    order = ["outer", "inner"]
    basis, report = kata.anatomy_basis(trial, points, order)
    assert report["cuda"]["device"]
    assert report["controls"] == order
    assert basis.shape == (len(points), 3, 3)
    np.testing.assert_allclose(basis[:, :, 0], points + SHIFT, atol=1e-6)
    c = atlas().with_part("samples", atlas().part("bones").replace(positions=points))
    controls = {"inner": -0.25, "outer": 0.4}
    actual = kata.anatomy_register(c, "samples", trial, values=controls)
    np.testing.assert_allclose(basis @ [1, 0.4, -0.25], actual.part("samples").positions, atol=1e-6)
    with pytest.raises(kata.KataError, match="unknown registration control"):
        kata.anatomy_basis(trial, points, ["missing"])
    trial["field"] = {"terms": [{"at": {"point": [0, 0, 0]}, "extent": 0.5, "falloff": [0, 1], "move": [0, 0, 0.1]}]}
    with pytest.raises(kata.KataError, match="ambient field"):
        kata.anatomy_basis(trial, points, order)


def test_symmetric_sections_keep_distant_landmarks_stationary() -> None:
    angle, height = np.meshgrid(np.linspace(0, 2 * np.pi, 48, endpoint=False), np.linspace(1.0, 1.3, 24))
    rings = np.column_stack([0.1 * np.sin(angle.ravel()), height.ravel(), 0.08 * np.cos(angle.ravel())])
    points = np.vstack([rings, POINTS])
    trial: dict[str, Any] = {
        "pairs": [{"source": p, "target": p} for p in points.tolist()],
        "controls": {"width": [[i, [x, 0, 0]] for i, x in enumerate(rings[:, 0].tolist())]},
        "probe_m": 0.001,
    }
    basis, _ = kata.anatomy_basis(trial, points, ["width"])
    np.testing.assert_allclose(basis[:, :, 0], points, atol=1e-6)
    np.testing.assert_allclose(basis[: len(rings), :, 1], rings * [1, 0, 0], atol=1e-6)
    targets = points.copy()
    targets[: len(rings), 0] *= 1.2
    solution = kata.anatomy_estimate(trial, points, targets, {"width": 0.001})
    assert solution["values"]["width"] == pytest.approx(0.2, abs=1e-6)
    edit = kata.anatomy_register(atlas(), "bones", trial, values=solution["values"])
    np.testing.assert_allclose(edit.part("bones").positions, POINTS, atol=1e-6)
    np.testing.assert_allclose(edit.receipt["registration"]["residual_m"], 0, atol=1e-6)


def test_coplanar_sites_cannot_determine_an_affine_tail() -> None:
    trial = fit(POINTS)
    trial["pairs"] = [{"source": [x, y, x + y], "target": [x, y, 0]} for x in range(3) for y in range(3)]
    with pytest.raises(kata.KataError, match="non-coplanar"):
        kata.anatomy_basis(trial, POINTS, [])


def test_estimate_recovers_controls_and_respects_unobserved_axes() -> None:
    model = fit(POINTS)
    model["controls"] = {
        "length": [[i, [1, 0, 0]] for i in (1, 4)],
        "depth": [[i, [0, 0, 1]] for i in (3, 4)],
        "fixed": [[i, [0, 1, 0]] for i in range(len(POINTS))],
    }
    penalty = {"length": 0.001, "depth": 0.001}
    prior = {"depth": 0.1, "fixed": 0.04}
    target = POINTS * [1.2, 1, 0.85] + [0, 0.04, 0]
    fit_all = kata.anatomy_estimate(model, POINTS, target, penalty, values=prior)
    assert fit_all["cuda"]["device"]
    np.testing.assert_allclose(fit_all["residual_m"], 0, atol=1e-6)
    assert fit_all["delta"] == pytest.approx({"depth": -0.25, "length": 0.2}, abs=1e-6)
    edit = kata.anatomy_register(atlas(), "bones", model, values=fit_all["values"])
    np.testing.assert_allclose(edit.part("bones").positions, target, atol=1e-6)
    axes = np.tile([1, 0, 0], (len(POINTS), 1))
    plane = kata.anatomy_estimate(model, POINTS, target, penalty, values=prior, directions=axes)
    np.testing.assert_allclose(plane["residual_m"], 0, atol=1e-6)
    assert plane["values"] == pytest.approx({**prior, "length": 0.2}, abs=1e-6)
    with pytest.raises(kata.KataError, match="one target"):
        kata.anatomy_estimate(model, POINTS, target[:-1], penalty)
    with pytest.raises(kata.KataError, match="positive penalties"):
        kata.anatomy_estimate(model, POINTS, target, {"depth": 0})


def test_local_displacements_agree_at_sites_between_and_outside(tmp_path: Path) -> None:
    trial = fit(POINTS)
    trial["support_m"] = 2.0
    trial["pairs"] = [{"source": [0, 0, 0], "target": [0.1, 0, 0]}]
    trial["controls"] = {"expand": [[0, [1, 0, 0]]]}
    x = np.vstack([POINTS, [2, 0, 0], [3, 0, 0]])
    basis, _ = kata.anatomy_basis(trial, x, ["expand"])
    r = np.linalg.norm(x, axis=1) / trial["support_m"]
    direction = (np.maximum(0, 1 - r) ** 4 * (1 + 4 * r))[:, None] * [1, 0, 0]
    np.testing.assert_allclose(basis[:, :, 0], x + 0.1 * direction, atol=1e-6)
    np.testing.assert_allclose(basis[:, :, 1], direction, atol=1e-6)
    np.testing.assert_array_equal(basis[-2:, :, 0], x[-2:])
    target = x + 0.2 * direction
    result = kata.anatomy_estimate(trial, x, target, {"expand": 0.0001})
    assert result["values"]["expand"] == pytest.approx(0.1, abs=1e-6)
    edit = kata.anatomy_register(atlas(), "bones", trial, values=result["values"])
    np.testing.assert_allclose(edit.part("bones").positions, target[: len(POINTS)], atol=1e-6)
    info = edit.receipt["registration"]
    assert info["min_determinant"] == pytest.approx(0.875)
    np.testing.assert_allclose(info["paths_m"]["flexor"], target[:2], atol=1e-6)
    np.testing.assert_allclose(kata.world_matrices(edit.value)[:, :3, 3], target[:2], atol=1e-6)
    path = tmp_path / "local.glb"
    edit.save(path)
    loaded = kata.load(path)[0]
    step = kata.recipe(loaded, "bones")["steps"][-1]["step"]
    narrow = kata.revise(loaded, "bones", step, {"fit": {**trial, "support_m": 0.5}})
    np.testing.assert_array_equal(narrow.part("bones").positions[1:], POINTS[1:])
    np.testing.assert_allclose(narrow.part("bones").positions[0], target[0], atol=1e-6)


def test_compact_registration_interpolates_overlapping_sites() -> None:
    target = POINTS.copy()
    target[:2, 2] += [0.2, -0.1]
    trial = fit(target)
    trial["pairs"] = trial["pairs"][:2]
    trial["support_m"] = 1.5
    edit = kata.anatomy_register(atlas(), "bones", trial)
    np.testing.assert_allclose(edit.part("bones").positions[:2], target[:2], atol=1e-6)
    np.testing.assert_allclose(edit.receipt["registration"]["residual_m"], 0, atol=1e-6)
    with pytest.raises(kata.KataError, match="support_m"):
        kata.anatomy_basis({**trial, "support_m": 0}, POINTS, [])
    with pytest.raises(kata.KataError, match="distinct"):
        kata.anatomy_register(atlas(), "bones", {**trial, "pairs": trial["pairs"] * 2})


def test_trace_uses_the_selected_sites_through_later_maps(tmp_path: Path) -> None:
    model = fit(POINTS)
    model["paths"]["empty"] = []
    model["controls"] = {"move": [[i, SHIFT.tolist()] for i in range(len(POINTS))]}
    first = kata.anatomy_register(atlas(), "bones", model, values={"move": 1.0})
    both = kata.anatomy_register(first, "bones", fit(POINTS @ ROTATION.T))
    a, b = [row["step"] for row in kata.recipe(both, "bones")["steps"][-2:]]
    both.save(tmp_path / "sites.glb")
    loaded = kata.load(tmp_path / "sites.glb")[0]
    traced = kata.anatomy_trace(loaded, "bones", a)
    expected = (POINTS + SHIFT) @ ROTATION.T
    assert traced["steps"] == [a, b]
    assert not traced["unmapped"]
    assert not traced["frozen"]
    assert traced["paths_m"]["empty"] == []
    np.testing.assert_allclose(traced["paths_m"]["flexor"], expected[:2], atol=1e-6)
    np.testing.assert_allclose(traced["anchors_m"]["joint"], expected[1], atol=1e-6)
    np.testing.assert_allclose(traced["anchors_m"]["tip"], expected[-1], atol=1e-6)
    late = kata.anatomy_trace(loaded, "bones", b)
    np.testing.assert_allclose(late["paths_m"]["flexor"], POINTS[:2] @ ROTATION.T, atol=1e-6)
    changed = kata.revise(loaded, "bones", a, {"values": {"move": 0.5}})
    now = kata.anatomy_trace(changed, "bones", a)
    np.testing.assert_allclose(now["paths_m"]["flexor"], changed.part("bones").positions[:2], atol=1e-6)
    assert kata.anatomy_trace(kata.revise(changed, "bones", b, freeze=True), "bones", a)["frozen"] == [b]


def test_trace_applies_follower_overrides_and_marks_edits() -> None:
    shell = atlas().part("bones")
    c = atlas().with_part("shell", shell)
    model = fit(POINTS)
    model["support_m"] = 0.5
    model["pairs"] = [model["pairs"][0]]
    model["controls"] = {"shift": [[0, [1, 0, 0]]]}
    model["field"] = {"terms": [{"at": {"point": [1, 0, 0]}, "extent": 0.5, "falloff": [0, 1], "move": [0, 0.1, 0]}]}
    driver = kata.anatomy_register(c, "bones", model)
    first = kata.anatomy_register(driver, "shell", fit(POINTS))
    a = kata.recipe(first, "shell")["steps"][-1]["step"]
    source = kata.recipe(first, "bones")["steps"][-1]["step"]
    mapped = kata.anatomy_follow(first, "shell", "bones", source, values={"shift": 0.2})
    skin = mapped.part("shell")
    moved = mapped.value.with_part("shell", skin.replace(positions=skin.positions + SHIFT))
    trace = kata.anatomy_trace(moved, "shell", a)
    np.testing.assert_allclose(trace["paths_m"]["flexor"], [[0.2, 0, 0], [1, 0.1, 0]], atol=1e-6)
    np.testing.assert_allclose(trace["anchors_m"]["tip"], POINTS[-1] + SHIFT, atol=1e-6)
    assert trace["unmapped"] == [kata.recipe(moved, "shell")["steps"][-1]["step"]]
    with pytest.raises(kata.KataError, match="select an anatomy_register"):
        kata.anatomy_trace(mapped, "shell", trace["steps"][-1])


@pytest.mark.parametrize("support", [None, 1.7])
def test_jacobian_blends_position_and_control_gradients(support: float | None) -> None:
    trial = fit(POINTS @ ROTATION.T + SHIFT)
    if support is not None:
        trial["support_m"] = support
    trial["controls"] = {"width": [[4, [0.2, 0, 0]]], "slope": [[2, [0, -0.1, 0.4]]]}
    trial["falloff_m"] = [[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 1, 1]]]
    points = np.array([[0.4, 0.2, 0.3], [0.1, 0.7, 0.6], [-1, 0, 0], [3, 4, 3]])
    names = ["slope", "width"]
    values = {"width": 0.3}
    jac, report = kata.anatomy_jacobian(trial, points, names, values=values)
    assert report["cuda"]["device"]
    assert report["controls"] == names
    assert jac.shape == (len(points), 3, 3, 3)
    np.testing.assert_array_equal(jac[2, :, :, 0], np.eye(3))
    at_zero = jac[3, :, :, 0] - values["width"] * jac[3, :, :, 2]
    np.testing.assert_allclose(at_zero, np.eye(3) if support is not None else ROTATION, atol=1e-6)
    delta = 0.001
    offsets = np.vstack([np.eye(3), -np.eye(3)]) * delta
    probes = (points[:, None] + offsets).reshape(-1, 3)
    basis, _ = kata.anatomy_basis(trial, probes, names, values=values)
    samples = basis.reshape(len(points), 6, 3, 3)
    slope = (samples[:, :3] - samples[:, 3:]) / (2 * delta)
    np.testing.assert_allclose(jac, slope.swapaxes(1, 2), atol=0.0003)


def test_jacobian_predicts_registration_folds() -> None:
    trial = fit(POINTS)
    trial["controls"] = {"shift": [[4, [-1, -1, -1]]]}
    jac, _ = kata.anatomy_jacobian(trial, POINTS, ["shift"])
    warped = kata.anatomy_warp(atlas(), "bones", trial, values={"shift": 2.0})
    determinant = np.linalg.det(jac @ [1, 2])
    receipt = warped.receipt["registration"]
    assert min(determinant) < 0
    assert receipt["min_determinant"] == pytest.approx(min(determinant), abs=1e-5)
    np.testing.assert_array_equal(receipt["folded_point_ids"], atlas().part("bones").point_ids[determinant <= 0])
