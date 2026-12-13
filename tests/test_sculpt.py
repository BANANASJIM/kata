from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.synthetic import face
from tests.test_binding import CURVE, DRIVER, INK, liner
from tests.test_param import template
from tests.test_review import OPTIONS, head

SKIN = "body.skin"
LIFT = {"grab": [0, 0, 0.125]}


def patch() -> kata.Character:
    # One unused twin, a split seam, and a nearby disconnected triangle.
    points: list[list[float]] = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    points.extend([[0, 0, 0.01], [1, 0, 0.01], [0, 1, 0.01]])
    part = kata.Part(
        points,
        [[1, 2, 3], [6, 4, 5], [7, 8, 9]],
        normals=[[0, 0, 1]] * len(points),
        regions={"near": [0]},
        landmarks={"tip": (0, (1, 0, 0))},
        morphs={"slide": kata.Morph([[0.1, 0, 0]] * len(points), normals=[[0, 0, 0]] * len(points))},
    )
    return kata.Character().with_part(SKIN, part)


def same(a: kata.Character, b: kata.Character) -> None:
    diff = kata.diff(a, b)
    assert (diff.changed, diff.created, diff.removed) == ([], [], [])


def test_surface_feather_handles_seams_and_pin_can_be_released_after_grab() -> None:
    ch = patch()
    feather = {"region": "near", "extent": 2}
    weights = kata.soft_select(ch, SKIN, feather)
    np.testing.assert_allclose(weights, [0, 1, 1, 1, 1, 0.5, 1, 0, 0, 0])
    pinned = kata.sculpt(ch, SKIN, "lock", "pin", {"faces": [0]})
    assert pinned.receipt.op == "sculpt"
    assert pinned.receipt["moved"] == {}
    free = kata.soft_select(pinned, SKIN, feather)
    edited = kata.sculpt(pinned, SKIN, "lift", LIFT, feather)
    assert edited.receipt["moved"][SKIN] == {"vertices": 1, "max": 0.0625}
    np.testing.assert_array_equal(edited.part(SKIN).positions[:, 2] - ch.part(SKIN).positions[:, 2], free / 8)
    released = kata.sculpt(edited, SKIN, "lock", scale=0.5)
    assert released.part(SKIN).positions[1, 2] == 0.0625
    no_pin = kata.sculpt(released, SKIN, "lock", remove=True)
    same(no_pin, kata.sculpt(ch, SKIN, "lift", LIFT, feather))
    assert no_pin.part(SKIN).positions[4, 2] == 0.125
    same(kata.sculpt(no_pin, SKIN, "lift", remove=True), ch)


def test_render_selection_resolves_the_right_island_and_feeds_all_brushes() -> None:
    ch = patch()
    image = kata.render(ch, "front", size=(120, 120), backend="cpu")
    picked = kata.pick(image, [(15, 105)], rect=(15, 104, 3, 3))
    [hit] = picked["hits"]
    assert hit["anchor"]["face"] == 2
    spot = {"anchor": hit["anchor"], "extent": 2}
    w = kata.soft_select(ch, SKIN, spot)
    assert not w[:7].any()
    assert w[7] > w[8] > 0
    through = kata.soft_select(ch, SKIN, {**spot, "geodesic": False})
    assert through[1] > 0
    region = {"faces": picked["faces"][SKIN]}
    raised = kata.sculpt(ch, SKIN, "puff", {"inflate": 0.025}, region)
    np.testing.assert_allclose(raised.part(SKIN).positions[7:, 2], 0.035)
    lowered = kata.sculpt(raised, SKIN, "puff", {"inflate": -0.01})
    np.testing.assert_allclose(lowered.part(SKIN).positions[7:, 2], 0)
    same(kata.sculpt(lowered, SKIN, "puff", remove=True), ch)


def test_smooth_and_flatten_reduce_a_bump_and_leave_distant_vertices_alone() -> None:
    ch = head(0.001, None)
    part = ch.part(DRIVER)
    tip = part.positions[:, 2].argmax()
    selection = {"at": {"point": part.positions[tip]}, "extent": 0.01}
    weights = kata.soft_select(ch, DRIVER, selection)
    smooth = kata.sculpt(ch, DRIVER, "soft", {"smooth": {"strength": 0.5, "iterations": 5}}, selection)
    flat = kata.sculpt(ch, DRIVER, "plane", {"flatten": {}}, selection)
    assert 0 < flat.part(DRIVER).positions[tip, 2] < smooth.part(DRIVER).positions[tip, 2] < part.positions[tip, 2]
    for edit in [smooth, flat]:
        assert edit.receipt["folds"]["inverted"] == 0
        np.testing.assert_array_equal(edit.part(DRIVER).positions[weights == 0], part.positions[weights == 0])
    report = kata.review_metrics(flat, ch, **{**OPTIONS, "size": (128, 128)})
    assert report["views"][0]["features"]["face"]["worst"]["dz_mm"] < 0


def test_mirror_grab_blends_overlaps_and_names_can_be_reselected() -> None:
    part = kata.Part([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], landmarks={"right": (0, (0, 1, 0))})
    ch = kata.Character().with_part(SKIN, part)
    at = {"at": {"landmark": [SKIN, "right"]}, "extent": 1.5, "falloff": [1, 1.1]}
    brush = {"grab": [0.125, 0, 0.125]}
    both = kata.sculpt(ch, SKIN, "move", brush, {**at, "mirror": True})
    np.testing.assert_allclose(
        both.part(SKIN).positions - part.positions, [[-0.125, 0, 0.125], [0.125, 0, 0.125], [0, 0, 0.125]]
    )
    # Reselect on the visible mesh, apply in the original layer slot.
    reselected = kata.sculpt(both, SKIN, "move", selection=at)
    weights = kata.soft_select(both, SKIN, at)
    np.testing.assert_allclose(reselected.part(SKIN).positions, part.positions + weights[:, None] * brush["grab"])


def test_mirrored_geodesic_hit_stays_on_the_surface_over_a_nearer_hidden_vertex() -> None:
    front = np.array([[1, 0, 0], [2, 0, 0], [1, 1, 0]])
    hidden = [[-1.25, 0.25, -0.01], [-1.4, 0.25, -0.01], [-1.25, 0.4, -0.01]]
    part = kata.Part(np.vstack([front, front * [-1, 1, 1], hidden]), [[0, 1, 2], [3, 5, 4], [6, 8, 7]])
    ch = kata.Character().with_part(SKIN, part)
    anchor = {"face": 0, "barycentric": [0.5, 0.25, 0.25]}
    w = kata.soft_select(ch, SKIN, {"anchor": anchor, "extent": 1, "mirror": True})
    assert (w[:3] > 0).all()
    np.testing.assert_array_equal(w[:3], w[3:6])
    assert not w[6:].any()


def test_fit_uses_the_underlying_shape_and_keeps_an_independent_layer(tmp_path: Path) -> None:
    file = template(tmp_path)
    ch = kata.param_generate(file)
    lifted = kata.sculpt(ch, SKIN, "lift", LIFT, {})
    fitted = kata.param_fit(lifted, file, detail=False)
    clean = kata.param_fit(ch, file, detail=False)
    assert kata.param_spec(file, fitted)["params"] == kata.param_spec(file, clean)["params"]
    same(kata.sculpt(fitted, SKIN, "lift", remove=True), clean)


def test_overlapping_layers_survive_tune_deform_and_native_roundtrip(tmp_path: Path) -> None:
    file = template(tmp_path)
    ch = kata.param_generate(file)
    selection = {"at": {"landmark": [SKIN, "b"]}, "extent": 0.2}
    raised = kata.sculpt(ch, SKIN, "up", LIFT, selection, scale=0.5)
    stacked = kata.sculpt(raised, SKIN, "out", {"grab": [0.04, 0, 0]}, {})
    field = {"terms": [{"at": {"point": [0, 0, 0]}, "extent": 2, "falloff": [0.5, 1], "scale": [0, 0, 0.2]}]}

    def reshape(c: kata.Character) -> kata.Character:
        tuned = kata.param_tune(c, file, {"width": 0.75})
        preview = kata.deform_displace(tuned, tuned.part(SKIN).positions, field, path=SKIN)
        reshaped = kata.deform(tuned, field)
        np.testing.assert_array_equal(preview, reshaped.part(SKIN).positions)
        return kata.param_tune(reshaped, file, delta={"depth": 0.25})

    clean, composed = reshape(ch), reshape(stacked)
    saved = tmp_path / "editable.glb"
    composed.save(saved)
    loaded = kata.load(saved)[0]
    same(loaded, composed)
    assert [layer["name"] for layer in kata.sculpt_layers(loaded, SKIN)] == ["up", "out"]
    assert kata.param_spec(file, loaded)["params"] == {"width": 0.75, "depth": 0.25}
    muted = kata.sculpt(loaded, SKIN, "up", enabled=False)
    np.testing.assert_allclose(
        loaded.part(SKIN).positions - muted.part(SKIN).positions, np.array([[0, 0, 0], [0, 0, 0.0625], [0, 0, 0]])
    )
    same(kata.sculpt(muted, SKIN, "up", enabled=True), loaded)
    no_lift = kata.sculpt(loaded, SKIN, "up", remove=True)
    same(no_lift, kata.sculpt(clean, SKIN, "out", {"grab": [0.04, 0, 0]}, {}))
    same(kata.sculpt(no_lift, SKIN, "out", remove=True), clean)


def test_driver_refreshes_bound_ink_and_expression_and_removes_cleanly() -> None:
    ch = kata.layer_bind(face(), INK, liner())
    control = {"curves": {CURVE: {"toward": "eye.L.lower", "amount": 0.5}}}
    bound = kata.expression_bind(ch, DRIVER, {"iterations": 3, "controls": {"half": control}})
    edit = kata.sculpt(
        bound, DRIVER, "lid", {"grab": [0, 0.0003, 0]}, {"at": {"landmark": [DRIVER, CURVE]}, "extent": 0.02}
    )
    assert INK in edit.receipt["moved"]
    same(kata.expression_bind(edit, DRIVER), edit)
    same(kata.sculpt(edit, DRIVER, "lid", remove=True), bound)


def test_sculpt_cli_and_structural_errors(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    ch = patch()
    ch.save(tmp_path / "ch.glb")
    flags = ["--path=body.skin", '--selection={"region":"near"}']
    weights = cli_json("sculpt", "select", "ch.glb", *flags, cwd=tmp_path)
    np.testing.assert_array_equal(weights, kata.soft_select(ch, SKIN, {"region": "near"}))
    cli_json("sculpt", "edit", "ch.glb", "out.glb", *flags, "--name=stay", "--brush=pin", cwd=tmp_path)
    [layer] = cli_json("sculpt", "layers", "out.glb", flags[0], cwd=tmp_path)
    assert (layer["brush"], layer["vertices"]) == ("pin", 5)
    with pytest.raises(kata.KataError, match="no layer"):
        kata.sculpt(ch, SKIN, "unknown", enabled=False)
    with pytest.raises(kata.KataError, match="face indices"):
        kata.soft_select(ch, SKIN, {"faces": [99]})
    with pytest.raises(kata.KataError, match="barycentric"):
        kata.soft_select(ch, SKIN, {"anchor": {"face": 12, "barycentric": [1, 0, 0]}, "extent": 0.1})
    with pytest.raises(kata.KataError, match="ordered"):
        kata.soft_select(ch, SKIN, {"at": {"point": [0, 0, 0]}, "extent": 1, "falloff": [1, 0]})


def test_bound_part_and_driver_can_both_carry_details() -> None:
    bound = kata.layer_bind(face(), INK, liner())
    ink = kata.sculpt(bound, INK, "lift", {"grab": [0, 0.001, 0]}, {})
    both = kata.sculpt(ink, DRIVER, "up", {"grab": [0, 0.002, 0]}, {})
    field = {"parts": [DRIVER]}
    changed = kata.deform(both, field, controls={"eye_size": 0.04})
    clean = kata.deform(bound, field, controls={"eye_size": 0.04})
    np.testing.assert_allclose(
        changed.part(INK).positions, clean.part(INK).positions + np.array([0, 0.003, 0]), atol=1e-6
    )
    same(kata.sculpt(changed, INK, "lift", scale=1), changed)
    same(kata.sculpt(kata.sculpt(changed, INK, "lift", remove=True), DRIVER, "up", remove=True), clean)


def test_small_selection_and_large_edits_report_the_actual_effect() -> None:
    ch = patch()
    blank = kata.sculpt(ch, SKIN, "far", LIFT, {"at": {"point": [0, 0, 2]}, "extent": 0.1})
    assert blank.receipt.warnings
    assert blank.receipt["moved"] == {}
    folded = kata.sculpt(ch, SKIN, "fold", {"grab": [2, 0, 0]}, {"at": {"landmark": [SKIN, "tip"]}, "extent": 0.1})
    assert folded.receipt["folds"]["inverted"] > 0
    assert folded.receipt.warnings
    same(kata.sculpt(folded, SKIN, "fold", remove=True), ch)
