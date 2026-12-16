from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_body_cover import sample
from tests.test_body_layers import layers

LEFT: dict[str, Any] = {
    "point_ids": [10],
    "offset_m": [[0, 0, 0.003]],
    "basis_m": {"width": [[0.002, 0, 0.001]], "lift": [[0, 0.002, 0]]},
}


def test_split_seam_and_named_controls_preserve_volume() -> None:
    ch = sample()
    base = kata.chest_profile(ch, "skin", {"left": LEFT})
    np.testing.assert_array_equal(base.part("skin").positions, ch.part("skin").positions)
    report = base.receipt["chest"]["left"]
    assert report["base_ml"] == pytest.approx(0.2)
    assert report["weights"] == dict.fromkeys(LEFT["basis_m"], 0)
    assert report["met"]
    assert report["moved"] == 0
    step = kata.recipe(base, "skin")["steps"][-1]["step"]
    weights = {"width": 1, "lift": -0.5}
    edit = kata.revise(base, "skin", step, {"profile": {"left": {"weights": weights}}})
    info = edit.receipt["replay"]["notes"][f"skin:{step}"]["left"]
    assert info["multiplier"] == pytest.approx(0.75)
    assert info["actual_ml"] == pytest.approx(0.2)
    xyz = ch.part("skin").positions.copy()
    xyz[[0, 5]] += [0.0015, -0.00075, 0]
    np.testing.assert_allclose(edit.part("skin").positions, xyz)
    assert info["moved"] == 1
    np.testing.assert_array_equal(edit.part("skin").point_ids, ch.part("skin").point_ids)
    reset = kata.revise(edit, "skin", step, {"profile": {"left": {"weights": None}}})
    np.testing.assert_array_equal(reset.part("skin").positions, ch.part("skin").positions)


def test_cubic_sweep_matches_closed_tetrahedron_volume_per_side() -> None:
    # Homothetic tetrahedra with half-size walls. The two sets of IDs need not be in row order.
    points = np.vstack([np.zeros(3), np.eye(3)]) / 64
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    pair = np.vstack([points, points + 1])
    mesh = kata.Part(pair, np.vstack([faces, faces + 4]), point_ids=range(11, 19))
    ch = kata.Character().with_part("skin", mesh)
    left = {"point_ids": [14, 13, 12], "offset_m": (points[:0:-1] / 2).tolist()}
    right = {"point_ids": [16, 17, 18], "offset_m": (points[1:] / 2).tolist()}
    profile = {"left": left, "right": right}
    edit = kata.chest_profile(ch, "skin", profile)
    step = kata.recipe(edit, "skin")["steps"][-1]["step"]
    up = {"left": {"volume_scale": (1.5**3 - 0.5**3) / (1 - 0.5**3)}}
    larger = kata.revise(edit, "skin", step, {"profile": up})
    np.testing.assert_array_equal(larger.part("skin").positions, np.vstack([points * 1.5, points + 1]))
    flat = kata.revise(larger, "skin", step, {"profile": {"right": {"volume_scale": 0}}})
    np.testing.assert_array_equal(flat.part("skin").positions, np.vstack([points * 1.5, points * 0.5 + 1]))
    notes = flat.receipt["replay"]["notes"][f"skin:{step}"]
    unit_ml = np.linalg.det(points[1:]) * 1e6 / 6
    assert notes["left"]["base_ml"] == pytest.approx(unit_ml * (1 - 0.5**3))
    assert notes["left"]["actual_ml"] == pytest.approx(unit_ml * (1.5**3 - 0.5**3))
    assert notes["right"]["actual_ml"] == 0
    assert notes["right"]["met"]
    assert notes["left"]["met"]


def test_native_reload_replays_muscle_then_cover_without_drift(tmp_path: Path) -> None:
    ch = layers()
    profile = {"left": {"point_ids": [11, 12, 13], "offset_m": [[0, 0, 0.005]] * 3, "volume_scale": 2}}
    edit = kata.chest_profile(ch, "skin", profile)
    edit.save(tmp_path / "profile.kata")
    saved, _ = kata.load(tmp_path / "profile.kata")
    muscle = kata.recipe(saved, "muscle")["steps"][-1]["step"]
    cover, chest = kata.recipe(saved, "skin")["steps"][-2:]
    assert chest["params"]["profile"] == profile
    controls = {"shape": {"depth_scale": 1.08}}
    trial = kata.revise(saved, "muscle", muscle, controls, dry_run="exact")
    assert not kata.diff(trial, saved).changed
    full = kata.revise(saved, "muscle", muscle, controls)
    assert trial.receipt["replay"] == full.receipt["replay"]
    assert full.receipt["replay"]["rebuilt"] == [f"muscle:{muscle}", f"skin:{cover['step']}", f"skin:{chest['step']}"]
    pad = {"settings": {"fat_m": 0.012}}
    both = kata.revise(full, "skin", cover["step"], pad)
    direct = kata.revise(kata.revise(ch, "muscle", muscle, controls), "skin", cover["step"], pad)
    expected = kata.chest_profile(direct, "skin", profile)
    np.testing.assert_array_equal(both.part("skin").positions, expected.part("skin").positions)
    np.testing.assert_allclose(
        both.part("skin").positions, direct.part("skin").positions + np.array([0, 0, 0.005]), atol=1e-7
    )
    repeated = kata.revise(both, "skin", cover["step"], pad)
    np.testing.assert_array_equal(repeated.part("skin").positions, both.part("skin").positions)
    reset = kata.revise(repeated, "skin", chest["step"], {"profile": {"left": {"volume_scale": None}}})
    np.testing.assert_array_equal(reset.part("skin").positions, direct.part("skin").positions)


def test_unreachable_volume_preserves_inspectable_conflict_and_warns_on_preview() -> None:
    part = kata.Part([[0, 0, 1], [1, 0, 1], [0, 1, 1]], [[0, 1, 2]], point_ids=[11, 12, 13])
    ch = kata.Character().with_part("skin", part)
    left = {
        "point_ids": [11, 12, 13],
        "offset_m": [[0, 0, 1]] * 3,
        "basis_m": {"narrow": [[0, 0, 0], [-1, 0, 0], [0, 0, 0]]},
    }
    edit = kata.chest_profile(ch, "skin", {"left": left})
    step = kata.recipe(edit, "skin")["steps"][-1]["step"]
    change = {"profile": {"left": {"weights": {"narrow": 1}}}}
    trial = kata.revise(edit, "skin", step, change, dry_run="exact")
    info = trial.receipt["replay"]["notes"][f"skin:{step}"]["left"]
    assert not info["met"]
    assert info["actual_ml"] == pytest.approx(info["target_ml"] / 2)
    assert info["conflicts"] == [11, 12, 13]
    assert any("volume target missed" in w for w in trial.receipt["warnings"])
    assert any("turning triangles" in w for w in trial.receipt["warnings"])
    np.testing.assert_array_equal(trial.part("skin").positions, part.positions)
    applied = kata.revise(edit, "skin", step, change)
    assert applied.receipt["replay"] == trial.receipt["replay"]
    np.testing.assert_array_equal(applied.part("skin").positions[1], part.positions[0])


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"volume_scale": -1}, "non-negative"),
        ({"weights": {"widht": 2}}, "widht"),
        ({"weights": {"lift": 1e80}}, "non-finite"),
        ({"point_ids": [8]}, "missing skin point ID 8"),
        ({"offset_m": []}, "offset_m"),
        ({"offset_m": [[0, 0, -1]]}, "positive finite base"),
        ({"basis_m": {"length": []}}, "basis_m.length"),
        ({"point_ids": [10, 10], "offset_m": [[0, 0, 1]] * 2, "basis_m": {}}, "repeated"),
        ({"offset_mm": [0]}, "offset_mm"),
    ],
)
def test_reject_invalid_data(override: dict[str, Any], message: str) -> None:
    with pytest.raises(kata.KataError, match=message):
        kata.chest_profile(sample(), "skin", {"left": LEFT | override})


def test_selection_and_revision_boundaries() -> None:
    ch = sample()
    with pytest.raises(kata.KataError, match="left or right"):
        kata.chest_profile(ch, "skin", {})
    with pytest.raises(kata.KataError, match="share a triangle"):
        kata.chest_profile(ch, "skin", {"left": LEFT, "right": LEFT | {"point_ids": [11]}})
    edit = kata.chest_profile(ch, "skin", {"right": LEFT})
    step = kata.recipe(edit, "skin")["steps"][-1]["step"]
    with pytest.raises(kata.KataError, match=r"revise.*chest_profile"):
        kata.chest_profile(edit, "skin", {"left": LEFT})
    with pytest.raises(kata.KataError, match="under profile"):
        kata.revise(edit, "skin", step, {"volume_scale": 2})
    defaults = kata.spec("chest_profile")["input_schema"]["properties"]["profile"]["defaults"]
    assert defaults["left"] == defaults["right"] == {"basis_m": {}, "volume_scale": 1, "weights": {}}


def test_frozen_ids_report_actual_volume() -> None:
    base = kata.chest_profile(sample(), "skin", {"left": LEFT})
    step = kata.recipe(base, "skin")["steps"][-1]["step"]
    held = kata.revise(base, "skin", step, freeze={"ids": [10]})
    changed = kata.revise(held, "skin", step, {"profile": {"left": {"volume_scale": 2}}})
    np.testing.assert_array_equal(changed.part("skin").positions, base.part("skin").positions)
    info = changed.receipt["replay"]["notes"][f"skin:{step}"]["left"]
    assert info["actual_ml"] == pytest.approx(info["base_ml"])
    assert not info["met"]
    assert info["conflicts"] == [10]
    assert info["moved"] == 0


def test_recompute_generated_normals_only_after_moving() -> None:
    ch = sample()
    p = ch.part("skin")
    ch = ch.with_part("skin", p.replace(normals=kata.vertex_normals(p.positions, p.indices)))
    edit = kata.chest_profile(ch, "skin", {"left": LEFT | {"volume_scale": 3, "weights": {"width": 1}}})
    skin = edit.part("skin")
    np.testing.assert_array_equal(skin.normals, kata.vertex_normals(skin.positions, skin.indices))


@pytest.mark.parametrize(("dx", "expected_ml", "conflicts"), [(0.625, 250_000, [2]), (1.25, 1e6 * 7 / 48, [1, 2])])
def test_frozen_neighbor_changes_volume_and_can_reverse_face(
    dx: float, expected_ml: float, conflicts: list[int]
) -> None:
    points = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=np.float32)
    faces = [[0, 1, 2]]
    mesh = kata.Part(points, faces, point_ids=[1, 2, 3], normals=kata.vertex_normals(points, faces))
    ch = kata.Character().with_part("skin", mesh)
    moved = kata.deform(ch, displacements={"skin": [[0.125, 0, 0]] * 3})
    deform = kata.recipe(moved, "skin")["steps"][-1]["step"]
    profile = {"left": {"point_ids": [1], "offset_m": [[0, 0, 1]], "volume_scale": 2}}
    edit = kata.chest_profile(moved, "skin", profile)
    step = kata.recipe(edit, "skin")["steps"][-1]["step"]
    held = kata.revise(edit, "skin", step, freeze={"ids": [2]})
    change = {"displacements": {"skin": [[dx, 0, 0]] * 3}}
    result = kata.revise(held, "skin", deform, change)
    notes = result.receipt["replay"]["notes"][f"skin:{step}"]
    info = notes["left"]
    assert info["actual_ml"] == pytest.approx(expected_ml)
    assert not info["met"]
    assert info["conflicts"] == conflicts
    assert notes["frozen"] == {"held": 1, "requested": 1, "seam_m": dx - 0.125}
    skin = result.part("skin")
    np.testing.assert_array_equal(skin.positions[1], moved.part("skin").positions[1])
    np.testing.assert_array_equal(skin.normals, kata.vertex_normals(skin.positions, faces))
    thaw = kata.revise(result, "skin", step, freeze=False)
    direct = kata.revise(edit, "skin", deform, change)
    np.testing.assert_array_equal(thaw.part("skin").positions, direct.part("skin").positions)
    np.testing.assert_array_equal(thaw.part("skin").normals, direct.part("skin").normals)


@pytest.mark.parametrize(
    ("motion", "multiplier"),
    [
        ([[0, 1, 0], [-1, 0, 0], [0, 0, 0]], np.sqrt(1.75)),
        ([[0, 1, 0], [0, 0, 1], [1, 0, 0]], np.cbrt(1.75)),
    ],
)
def test_stationary_wall_with_increasing_volume(motion: list[list[int]], multiplier: float) -> None:
    # A shear of a unit tetrahedron with determinant 1 + t**2 or 1 + t**3.
    points = np.vstack([np.zeros(3), np.eye(3)])
    faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]
    base = kata.Character().with_part("skin", kata.Part(2 * points, faces, point_ids=[1, 2, 3, 4]))
    left = {
        "point_ids": [2, 3, 4],
        "offset_m": points[1:].tolist(),
        "basis_m": {"twist": (motion - points[1:]).tolist()},
        "weights": {"twist": 1},
        "volume_scale": 0.25,
    }
    result = kata.chest_profile(base, "skin", {"left": left})
    info = result.receipt["chest"]["left"]
    assert info["multiplier"] == pytest.approx(multiplier)
    assert info["met"]
    det = np.linalg.det(result.part("skin").positions[1:])
    assert (det - 1) / 6 * 1e6 == pytest.approx(info["target_ml"])


def test_smooth_seam_with_zero_and_shaped_morphs() -> None:
    part = sample().part("skin")
    xyz = part.positions
    normals = kata.vertex_normals(xyz, part.indices)
    zero = np.zeros_like(xyz)
    delta = zero.copy()
    delta[2, 2] = 0.002
    target = kata.vertex_normals(xyz + delta, part.indices) - normals
    morphs = {"idle": kata.Morph(zero, zero), "tilt": kata.Morph(delta, target)}
    ch = kata.Character().with_part("skin", part.replace(normals=normals, morphs=morphs))
    edit = kata.chest_profile(ch, "skin", {"left": LEFT | {"volume_scale": 2}})
    skin = edit.part("skin")
    np.testing.assert_array_equal(skin.normals, kata.vertex_normals(skin.positions, skin.indices))
    assert skin.normals is not None
    np.testing.assert_array_equal(skin.normals[0], skin.normals[-1])
    np.testing.assert_array_equal(skin.morphs["idle"].normals, zero)
    np.testing.assert_array_equal(skin.morphs["tilt"].positions, delta)
    np.testing.assert_array_equal(
        skin.morphs["tilt"].normals, kata.vertex_normals(skin.positions + delta, skin.indices) - skin.normals
    )


@pytest.mark.parametrize("smooth_base", [True, False])
@pytest.mark.parametrize("smooth_target", [True, False])
@pytest.mark.parametrize("mixed", [True, False])
def test_partial_freeze_transports_normals_by_final_motion(
    *, smooth_base: bool, smooth_target: bool, mixed: bool
) -> None:
    points = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=np.float32) / 64
    faces = [[0, 1, 2]]
    delta = np.zeros_like(points)
    delta[1, 2] = 1 / 128
    normals = kata.vertex_normals(points, faces) if smooth_base else np.tile([0.6, 0, 0.8], (3, 1)).astype(np.float32)
    target = (
        kata.vertex_normals(points + delta, faces)
        if smooth_target
        else np.tile([-0.6, 0, 0.8], (3, 1)).astype(np.float32)
    )
    part = kata.Part(
        points, faces, point_ids=[1, 2, 3], normals=normals, morphs={"tilt": kata.Morph(delta, target - normals)}
    )
    ch = kata.Character().with_part("skin", part)

    def profile(ids: list[int], scale: float) -> dict[str, Any]:
        return {"left": {"point_ids": ids, "offset_m": [[0, 0, 1 / 64]] * len(ids), "volume_scale": scale}}

    base = kata.chest_profile(ch, "skin", profile([1, 2] if mixed else [1], 1))
    step = kata.recipe(base, "skin")["steps"][-1]["step"]
    held = kata.revise(base, "skin", step, freeze={"ids": [1]})
    revised = kata.revise(held, "skin", step, {"profile": {"left": {"volume_scale": 2}}})
    actual = revised.part("skin")
    expected = kata.chest_profile(ch, "skin", profile([2], 2)).part("skin") if mixed else part
    np.testing.assert_array_equal(actual.positions, expected.positions)
    np.testing.assert_array_equal(actual.normals, expected.normals)
    np.testing.assert_array_equal(actual.morphs["tilt"].normals, expected.morphs["tilt"].normals)
    if smooth_target:
        assert actual.normals is not None
        np.testing.assert_array_equal(
            actual.morphs["tilt"].normals, kata.vertex_normals(actual.positions + delta, faces) - actual.normals
        )


def test_authored_target_deltas_outside_patch_remain_exact() -> None:
    points = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, -1], [1, 0, -1], [0, 1, -1]], np.float32) / 64
    faces = [[0, 1, 2], [3, 4, 5]]
    normals = kata.vertex_normals(points, faces)
    authored = np.zeros_like(points)
    authored[3:] = [0.01414178, 0, -0.0001]
    morphs = {"detail": kata.Morph(np.zeros_like(points), authored)}
    part = kata.Part(points, faces, point_ids=range(1, 7), normals=normals, morphs=morphs)
    ch = kata.Character().with_part("skin", part)
    edit = kata.chest_profile(ch, "skin", {"left": {"point_ids": [1], "offset_m": [[0, 0, 1 / 64]], "volume_scale": 2}})
    result = edit.part("skin").morphs["detail"].normals
    assert result is not None
    np.testing.assert_array_equal(result[3:], authored[3:])
