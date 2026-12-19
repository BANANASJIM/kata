"""Attach one or more supported patches and verify replay through the tissue layers."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_body_layers import patch
from tests.legacy.test_muscle_profile import PROFILE
from tests.legacy.test_muscle_shape import scene, shape


def pins(support: str, *ids: int) -> dict[str, Any]:
    return {"patches": [{"support": support, "point_ids": list(ids)}]}


def test_one_pin_carries_its_offset_and_the_whole_shell() -> None:
    ch = scene()
    linked = kata.muscle_attach(ch, "muscle", pins("lower", 45))
    assert linked.receipt["attachment"]["patches"][0]["offset_m"] == [1, 1, 1]
    turn = np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]]) * 1.125
    delta = [0.5, 0.1, 0.2]
    support = ch.part("lower").positions
    moved = kata.deform(linked, displacements={"lower": support @ turn.T + delta - support})
    np.testing.assert_allclose(moved.part("muscle").positions, ch.part("muscle").positions @ turn.T + delta, atol=1e-6)
    assert moved.receipt["replay"]["notes"]["muscle:muscle_attach#1"]["moved"] == 12


def test_bone_tendon_profile_and_skin_after_reload(tmp_path: Path) -> None:
    ch = scene()
    ch = ch.with_part("tendon", ch.part("upper"))
    ch = ch.with_part("skin", kata.Part(patch(ch), [[0, 1, 2]]))
    tendon = kata.muscle_attach(ch, "tendon", pins("upper", int(ch.part("tendon").point_ids[0])))
    profile = kata.muscle_profile(tendon, "muscle", PROFILE)
    ends = pins("lower", 41, 42, 43, 44)["patches"] + pins("tendon", 49, 50, 51, 52)["patches"]
    muscle = kata.muscle_attach(profile, "muscle", {"patches": ends})
    assert set(kata.recipe(muscle, "muscle")["steps"][-1]["reads"]) == {"lower", "tendon"}
    cover = kata.body_cover(muscle, "skin", {"supports": ["muscle"], "reach_m": 0.05})
    part = cover.part("muscle")
    points = part.positions.copy()
    points[5, 0] += 0.03
    cover.value.with_part("muscle", part.replace(positions=points)).save(tmp_path / "body.kata")
    opened, _ = kata.load(tmp_path / "body.kata")
    moved = kata.deform(opened, displacements={"upper": [[0, 0.25, 0]] * 3})
    rest = ch.part("muscle").positions
    xyz = moved.part("muscle").positions
    np.testing.assert_array_equal(xyz[:4], rest[:4])
    np.testing.assert_allclose(xyz[8:], rest[8:] + np.array([0, 0.25, 0]), atol=1e-6)
    assert xyz[4, 1] == pytest.approx(1.125)
    assert np.linalg.norm(xyz[5] - [0.25, 1.125, -0.25]) == pytest.approx(0.03, abs=1e-6)
    np.testing.assert_allclose(moved.part("skin").positions, patch(moved.value), atol=1e-6)
    wider = kata.revise(moved, "muscle", "muscle_profile#1", {"profile": {"width_scale": 1.1}})
    assert wider.part("muscle").positions[6, 0] == pytest.approx(0.275)
    np.testing.assert_allclose(wider.part("skin").positions, patch(wider.value), atol=1e-6)
    reset = kata.revise(wider, "muscle", "muscle_profile#1", {"profile": {"width_scale": None}})
    restored = kata.revise(reset, "upper", "deform#1", {"displacements": {"upper": [[0, 0, 0]] * 3}})
    for path in ("upper", "tendon", "muscle", "skin"):
        np.testing.assert_allclose(restored.part(path).positions, opened.part(path).positions, atol=1e-6)


def test_explicit_triangle_winding_and_barycentric_position() -> None:
    ch = scene()
    points = np.vstack([ch.part("lower").positions, ch.part("upper").positions])
    ch = ch.with_part("support", kata.Part(points, [[0, 1, 2], [3, 4, 5]], point_ids=list(range(11, 17))))
    # Deliberately pick the far triangle and rotate its corner order.
    settings = pins("support", 41)
    face = settings["patches"][0]
    face.update(support_ids=[[15, 16, 14]], bary=[[0.125, 0.25, 0.625]])
    bound = kata.muscle_attach(ch, "muscle", settings)
    info = bound.receipt["attachment"]["patches"][0]
    assert info["explicit"]
    assert info["offset_m"][0] == pytest.approx(np.linalg.norm([-0.25, 2, -0.25]))
    delta = np.zeros_like(points)
    delta[3:, 0] = 0.05
    moved = kata.deform(bound, displacements={"support": delta})
    np.testing.assert_allclose(
        moved.part("muscle").positions, ch.part("muscle").positions + np.array([0.05, 0, 0]), atol=1e-6
    )


def test_split_seam_uses_the_exact_barycentric_motion() -> None:
    ch = scene()
    part = ch.part("muscle")
    faces = part.indices.copy()
    faces[0, 0] = len(part.positions)
    points = np.vstack([part.positions, part.positions[0]])
    ids = np.append(part.point_ids, part.point_ids[0])
    ch = ch.with_part("muscle", kata.Part(points, faces, point_ids=ids))
    plate = ch.part("lower")
    tri = plate.point_ids[[1, 2, 0]].tolist()
    cfg = pins("lower", 41)
    pin = cfg["patches"][0]
    pin.update(support_ids=[tri], bary=[[0.1875, 0.375, 0.4375]])
    bound = kata.muscle_attach(ch, "muscle", cfg)
    assert bound.receipt["attachment"]["patches"][0]["offset_m"] == [0, 0, 0]
    # Stretch one corner only, so the exact anchor differs from a similarity fit.
    delta = np.zeros_like(plate.positions)
    delta[1, 1] = 0.125
    moved = kata.deform(bound, displacements={"lower": delta})
    xyz = moved.part("muscle").positions
    assert xyz[0, 1] == pytest.approx(0.1875 * 0.125)
    np.testing.assert_array_equal(xyz[0], xyz[-1])
    pin["bary"] = [[0, 1, 1]]
    with pytest.raises(kata.KataError, match="sum to one"):
        kata.muscle_attach(ch, "muscle", cfg)
    pin.update(support_ids=[tri[::-1]], bary=[[0, 1, 0]])
    with pytest.raises(kata.KataError, match="oriented support triangle"):
        kata.muscle_attach(ch, "muscle", cfg)


def test_shells_share_a_patch_without_cross_talk() -> None:
    ch = scene()
    tri = ch.part("lower").positions
    support = np.vstack([tri, tri + np.array([0, 2, 0])])
    ch = ch.with_part("support", kata.Part(support, [[0, 1, 2], [3, 4, 5]]))
    points = np.vstack([support, tri])
    ch = ch.with_part("pieces", kata.Part(points, [[0, 1, 2], [3, 4, 5], [6, 7, 8]], point_ids=list(range(11, 20))))
    bound = kata.muscle_attach(ch, "pieces", pins("support", 11, 14) | {"fixed": [15]})
    info = bound.receipt["attachment"]
    assert info["components"] == 3
    assert info["unbound_component_ids"] == [17]
    assert info["warnings"]
    assert any("unbound muscle" in warning for warning in bound.receipt["warnings"])
    delta = np.array([[0.1, 0, 0]] * 3 + [[0, 0, 0.2]] * 3)
    moved = kata.deform(bound, displacements={"support": delta})
    assert any("unbound muscle" in warning for warning in moved.receipt["warnings"])
    xyz = moved.part("pieces").positions
    np.testing.assert_allclose(xyz[:4], points[:4] + delta[:4], atol=1e-6)
    np.testing.assert_array_equal(xyz[4], points[4])
    np.testing.assert_array_equal(xyz[6:], points[6:])
    released = kata.revise(moved, "pieces", "muscle_attach#1", {"settings": {"fixed": []}})
    np.testing.assert_allclose(released.part("pieces").positions[:6], support + delta, atol=1e-6)


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"patches": []}, "one or more"),
        (pins("lower", 40), "point ID"),
        (pins("lower", 41, 41), "repeated"),
        (pins("lower", 41) | {"fixed": [41]}, "overlapping"),
        (pins("muscle", 41), "itself"),
        ({"patches": [{"support": "lower", "point_ids": [41], "bary": [[1, 0, 0]]}]}, "supply one"),
    ],
)
def test_invalid_patches(settings: dict[str, Any], error: str) -> None:
    with pytest.raises(kata.KataError, match=error):
        kata.muscle_attach(scene(), "muscle", settings)


def test_reject_cycles_rebinding_and_stale_pins() -> None:
    ch = scene()
    attached = kata.muscle_attach(ch, "muscle", pins("lower", 41))
    with pytest.raises(kata.KataError, match="cycle"):
        kata.muscle_attach(attached, "lower", pins("muscle", int(ch.part("lower").point_ids[0])))
    with pytest.raises(kata.KataError, match="new muscle binding"):
        kata.revise(attached, "muscle", "muscle_attach#1", {"settings": pins("lower", 42)})
    with pytest.raises(kata.KataError, match="already has"):
        kata.muscle_attach(attached, "muscle", pins("upper", 49))
    with pytest.raises(kata.KataError, match="already has"):
        kata.muscle_shape(attached, "muscle", shape())
    with pytest.raises(kata.KataError, match="already has"):
        kata.muscle_attach(kata.muscle_shape(ch, "muscle", shape()), "muscle", pins("upper", 49))
    changed = attached.value.with_part("lower", kata.Part(ch.part("lower").positions, [[0, 2, 1]]))
    with pytest.raises(kata.KataError, match="changed topology"):
        kata.deform(changed, displacements={"lower": [[0, 0.1, 0]] * 3})


@pytest.mark.parametrize("op", ["muscle_shape", "muscle_attach"])
def test_broad_patches_transfer_affine_strain_including_local_edits(op: str) -> None:
    body = scene()
    controls = {"width_scale": 1.2, "guide_m": [0.02, 0, 0.03]}
    if op == "muscle_shape":
        bound = kata.muscle_shape(body, "muscle", shape() | controls)
    else:
        patches = pins("lower", 41, 42, 43, 44)["patches"] + pins("upper", 49, 50, 51, 52)["patches"]
        local = kata.muscle_profile(body, "muscle", PROFILE | controls)
        bound = kata.muscle_attach(local, "muscle", {"patches": patches})
    affine = np.array([[1.2, 0.1, 0], [0, 0.9, 0], [0, 0, 0.8]])
    delta = {}
    for path in ("lower", "upper"):
        points = body.part(path).positions
        delta[path] = points @ affine.T - points
    edited = kata.deform(bound, displacements=delta)
    np.testing.assert_allclose(edited.part("muscle").positions, bound.part("muscle").positions @ affine.T, atol=1e-6)


@pytest.mark.parametrize("shared", [False, True])
def test_overlapping_sheets_only_exchange_pins_on_a_shared_support_face(*, shared: bool) -> None:
    body = scene()
    part = body.part("muscle")
    vertices = np.vstack([part.positions + np.array([x, 0, 0]) for x in (0, 0.01, 0.02)])
    faces = np.vstack([part.indices + i for i in (0, 12, 24)])
    body = body.with_part("sheets", kata.Part(vertices, faces, point_ids=list(range(41, 77))))
    patches = pins("lower", 41, 42, 43, 44)["patches"] + pins("upper", 49, 50, 51, 52)["patches"]
    if shared:
        patches[0]["point_ids"].extend(range(53, 57))
    else:
        body = body.with_part("other", body.part("lower"))
        patches += pins("other", 53, 54, 55, 56)["patches"]
    linked = kata.muscle_attach(body, "sheets", {"patches": patches})
    edited = kata.deform(linked, displacements={"upper": [[0, 0.2, 0]] * 3})
    target = vertices.copy()
    target[: 24 if shared else 12, 1] *= 1.1
    np.testing.assert_allclose(edited.part("sheets").positions, target, atol=1e-6)


def test_unsupported_extension_does_not_amplify_end_motion() -> None:
    body = scene()
    upper = body.part("upper")
    body = body.with_part("upper", upper.replace(positions=upper.positions - np.array([0, 1, 0])))
    patches = pins("lower", 41, 42, 43, 44)["patches"] + pins("upper", 45, 46, 47, 48)["patches"]
    bound = kata.muscle_attach(body, "muscle", {"patches": patches})
    moved = kata.deform(bound, displacements={"upper": [[0, 0.2, 0]] * 3})
    y = moved.part("muscle").positions[:, 1]
    np.testing.assert_allclose(y[4:8], 1.2)
    assert np.all((y[8:] > 2.15) & (y[8:] <= 2.2))
