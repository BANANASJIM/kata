"""One persistent material field across local edits and moving frames."""

from typing import Any

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import body, connect, deform, mesh, sculpt, shape, surface


def _sheet() -> Geometry:
    return Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [1, 3, 2]], point_ids=[10, 30, 20, 40]
    ).replace(face={"region/left": [True, False]})


def test_set_stiffness_modes_and_summary() -> None:
    sheet = _sheet()
    held, report = shape.set_stiffness(sheet, region="region/left")
    assert report == {"min": 0.0, "max": 1.0, "mean": 0.75, "rigid_points": 3, "modified_points": 3, "warnings": []}
    assert "stiffness" not in sheet.point
    assert held.point["stiffness"].dtype == np.float32
    held, _ = shape.set_stiffness(held, 0.25, region="left", mode="min")
    held, _ = shape.set_stiffness(held, 0.5, ids=[30], mode="replace")
    held, note = shape.set_stiffness(held, 0.125)
    assert note["modified_points"] == 1
    held, _ = shape.set_stiffness(held, 0.75, ids=[30, 40], mode="add")
    np.testing.assert_array_equal(held.point["stiffness"], [0.25, 1, 0.25, 0.875])
    np.testing.assert_array_equal(held.point["position"], sheet.point["position"])


def test_stiffness_proximity_matches_native_smoothstep_and_preserves_distant_points() -> None:
    sheet = _sheet()
    vertices = sheet.point["position"].copy()
    vertices[:, 2] = [0, 0.015, 0.02, 0.1]
    source = sheet.replace(point={"position": vertices})
    held, _ = shape.set_stiffness(source, near=sheet)
    np.testing.assert_allclose(held.point["stiffness"], [1, 0.5, 0.15625, 0], atol=1e-6)
    added, _ = shape.set_stiffness(held, near=sheet, mode="add")
    np.testing.assert_allclose(added.point["stiffness"], [1, 1, 0.3125, 0], atol=1e-6)
    weights = sculpt.proximity_weights(source, against=sheet, near_m=0.005, far_m=0.025)
    np.testing.assert_array_equal(held.point["stiffness"][:3], weights["weights"])
    unchanged, note = shape.set_stiffness(held, near=[])
    np.testing.assert_array_equal(unchanged.point["stiffness"], held.point["stiffness"])
    assert note["modified_points"] == 0
    full, _ = shape.set_stiffness(source)
    released, _ = shape.set_stiffness(full, 0, near=[sheet, sheet], mode="replace")
    np.testing.assert_allclose(released.point["stiffness"], 1 - held.point["stiffness"], atol=1e-7)


@pytest.mark.parametrize(
    "args",
    [
        {"value": True},
        {"value": np.bool_(0)},
        {"value": np.nan},
        {"value": np.inf},
        {"value": -0.1},
        {"value": 1.1},
        {"mode": "paint"},
        {"near_m": False},
        {"far_m": np.nan},
        {"near_m": -1},
        {"far_m": 0},
        {"near_m": 1, "far_m": 0.5},
        {"near": [1]},
        {"ids": [False]},
        {"ids": [999]},
        {"region": "missing"},
        {"region": "left", "ids": [10]},
        {"near": _sheet(), "region": "left"},
    ],
)
def test_bad_stiffness_edit(args: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        shape.set_stiffness(_sheet(), **args)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("stiffness", -0.1),
        ("stiffness", 1.1),
        ("stiffness", 1.0 + 1e-10),
        ("stiffness", np.nan),
        ("stiffness", np.inf),
        ("bending_scale", -0.1),
        ("bending_scale", np.nan),
        ("bending_scale", np.inf),
    ],
)
def test_material_fields_validate_at_geometry_boundary(name: str, bad: float) -> None:
    with pytest.raises(ValueError, match=name):
        _sheet().replace(point={name: [0, bad, 0, 0]})
    with pytest.raises(ValueError, match=name):
        _sheet().replace(point={name: [[0]] * 4})
    with pytest.raises(TypeError, match=name):
        _sheet().replace(point={name: [True] * 4})


def test_combine_supplies_compliant_and_unit_defaults() -> None:
    sheet = _sheet()
    painted = sheet.replace(point={"stiffness": [1] * 4, "bending_scale": [0.5] * 4})
    joined, _ = mesh.combine(a=painted, b=sheet)
    np.testing.assert_array_equal(joined.point["stiffness"], [1] * 4 + [0] * 4)
    np.testing.assert_array_equal(joined.point["bending_scale"], [0.5] * 4 + [1] * 4)


@pytest.mark.parametrize("respect", [True, False])
def test_local_edits_obey_the_same_field(*, respect: bool) -> None:
    sheet = _sheet()
    pos = sheet.point["position"]
    stiffness = np.array([0, 0.5, 1, 1], dtype=np.float32)
    painted = sheet.replace(point={"stiffness": stiffness, "rest": pos})
    expected = 1 - stiffness if respect else np.ones_like(stiffness)
    for selected in (
        sculpt.soft_select(painted, respect_stiffness=respect),
        sculpt.proximity_weights(painted, against=sheet, near_m=0.0, far_m=1.0, respect_stiffness=respect),
    ):
        np.testing.assert_array_equal(selected["ids"], painted.point["id"][expected > 0])
        np.testing.assert_array_equal(selected["weights"], expected[expected > 0])
    grabbed, _ = sculpt.sculpt(painted, brush={"grab": [0, 0, 0.1]}, respect_stiffness=respect)
    raised = sheet.replace(point={"position": pos + np.array([0, 0, 0.1])})
    conformed, report = deform.surface_conform(painted, raised, respect_stiffness=respect)
    assert report["moved"] == np.count_nonzero(expected)
    source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    warped, _ = deform.rbf_warp(painted, source, source + np.array([0, 0, 0.1]), respect_stiffness=respect)
    for out in (grabbed, conformed, warped):
        np.testing.assert_allclose(out.point["position"][:, 2], 0.1 * expected, atol=1e-6)
        np.testing.assert_array_equal(out.point["stiffness"], stiffness)
        np.testing.assert_allclose(out.point["rest"], out.point["position"], atol=1e-6)
    stroke, _ = sculpt.stroke(
        painted, curve=[[0, 0, 0], [1, 0, 0]], brush="inflate", radius_m=2, depth_m=0.1, respect_stiffness=respect
    )
    np.testing.assert_allclose(stroke.point["position"][:2, 2], 0.1 * expected[:2], atol=1e-6)
    if respect:
        np.testing.assert_array_equal(stroke.point["position"][2:], pos[2:])


@pytest.mark.parametrize("edit", ["relax", "fit", "fair"])
@pytest.mark.parametrize("amount", [0.0, 0.5, 1.0])
def test_cage_and_relax_steps_damp_and_pin(edit: str, amount: float) -> None:
    cage = surface.subd_cage([[[x, y, 0] for x in range(5)] for y in range(5)])
    center = 12
    pos = cage.point["position"].copy()
    pos[center, 0 if edit == "relax" else 2] += 0.25
    altered = cage.replace(point={"position": pos})
    pid = int(cage.point["id"][center])
    painted, _ = shape.set_stiffness(altered, amount, ids=[pid])

    def run(*, respect: bool) -> float:
        if edit == "relax":
            out, _ = deform.surface_relax(painted, cage, iterations=1, ids=[pid], respect_stiffness=respect)
        elif edit == "fit":
            out, _ = surface.subd_fit(painted, settings={"points": {pid: [2, 2, 0.5]}}, respect_stiffness=respect)
        else:
            out, report = surface.subd_fair(
                painted,
                settings={"vertices": [pid], "max_move_m": 0.2, "fair": 0.2, "hinge": 0},
                respect_stiffness=respect,
            )
            assert report["max_moved_m"] == pytest.approx(np.linalg.norm(out.point["position"][center] - pos[center]))
        np.testing.assert_array_equal(out.point["stiffness"], painted.point["stiffness"])
        return float(np.linalg.norm(out.point["position"][center] - pos[center]))

    full = run(respect=False)
    assert full > 0
    assert run(respect=True) == pytest.approx((1 - amount) * full, abs=1e-6)


@pytest.mark.parametrize("amount", [0.0, 0.5, 1.0])
def test_proportion_and_soft_follow_keep_rigid_motion_and_resist_stretch(amount: float) -> None:
    sheet = _sheet()
    painted, _ = shape.set_stiffness(sheet, amount)
    segment = {"name": "bar", "axis": ["a", "b"], "side": [1, 0, 0], "kind": "long", "parts": ["part"]}
    layout = {"landmarks": {"a": [0, 0, 0], "b": [0, 1, 0]}, "segments": [segment], "ends": 0.2}
    controls = {"length_scale": {"bar": 2}, "shift_m": {"a": [0, 0, 1]}}
    binding = connect.bind(sheet, policy={"mode": "soft"}, support=sheet)
    target = sheet.replace(point={"position": sheet.point["position"] * [1, 2, 1] + [0, 0, 1]})
    for respect in (True, False):
        moved, _ = body.body_proportion(layout=layout, controls=controls, part=painted, respect_stiffness=respect)
        followed, _ = connect.follow(painted, binding, support=target, respect_stiffness=respect)
        for out in (moved["part"], followed):
            np.testing.assert_array_equal(out.point["stiffness"], painted.point["stiffness"])
            pos = out.point["position"]
            np.testing.assert_allclose(pos[:, 2], 1, atol=1e-6)
            assert pos[2, 1] - pos[0, 1] == pytest.approx(2 - amount if respect else 2)


def test_soft_follow_with_fixed_edge_and_different_point_stiffness() -> None:
    sheet = _sheet()
    binding = connect.bind(
        sheet,
        connections=[{"id": "top", "support": "plate", "point_ids": [20, 40]}],
        policy={"mode": "soft", "fixed": [10, 30]},
        plate=sheet,
    )
    target = sheet.replace(point={"position": sheet.point["position"] + [0, 0, 0.25]})
    painted = sheet.replace(point={"stiffness": [0, 0, 0.5, 1]})
    resisted, report = connect.follow(painted, binding, plate=target)
    free, _ = connect.follow(painted, binding, plate=target, respect_stiffness=False)
    assert report["attachment"]["moved"] == 1
    np.testing.assert_array_equal(resisted.point["position"][:, 2], [0, 0, 0.125, 0])
    np.testing.assert_array_equal(free.point["position"][:, 2], [0, 0, 0.25, 0.25])
