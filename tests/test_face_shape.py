from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

import kata
from kata import eyes, face_shape, nose, surface
from kata._eye_design import openings
from tests.synthetic import face


def test_local_split_propagates_barycentrics_regions_and_weights() -> None:
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
    part = kata.Part(
        points,
        [[0, 1, 2], [2, 1, 3]],
        normals=[[0, 0, 1]] * 4,
        uvs=points[:, :2],
        attributes={"_A": points[:, :1]},
        joints=[[0, 3, 0, 0], [1, 3, 0, 0], [3, 1, 0, 0], [3, 0, 0, 0]],
        weights=[[1, 0, 0, 0]] * 4,
        morphs={"smile": kata.Morph(-points)},
        regions={"right": [1]},
        landmarks={"inside": (1, (0.2, 0.3, 0.5)), "origin": (0, (1, 0, 0))},
    )
    new = surface.subdivide(part, [True, True, True, False], smooth=0)
    assert new.positions.shape == (7, 3)
    assert new.indices.shape == (6, 3)
    assert len(new.regions["right"]) == 2
    for key in part.landmarks:
        np.testing.assert_allclose(face_shape.anchor(new, key), face_shape.anchor(part, key))
    np.testing.assert_array_equal(new.uvs, new.positions[:, :2])
    np.testing.assert_array_equal(new.attributes["_A"], new.positions[:, :1])
    np.testing.assert_array_equal(new.morphs["smile"].positions, -new.positions)
    assert new.joints is not None
    assert new.weights is not None
    middle = np.flatnonzero((new.positions == [0.5, 0.5, 0]).all(1))[0]
    assert set(new.joints[middle, :2]) == {1, 3}
    np.testing.assert_allclose(new.weights[middle, :2], 0.5)
    assert (new.indices == middle).sum() == 5
    assert all(kata.vertex_normals(new.positions, new.indices)[:, 2] > 0)
    assert surface.subdivide(part, [False] * 4) is part


def test_loop_boundary_rule_and_validation() -> None:
    p = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    result = surface.subdivide(p)
    np.testing.assert_allclose(result.positions[0], [0.125, 0.125, 0])
    assert len(kata.boundary_loops(result.positions, result.indices)[0]) == 6
    with pytest.raises(ValueError, match="boolean"):
        surface.subdivide(p, [0, 1, 2])
    overlapping = p.replace(indices=[[0, 1, 2]] * 3)
    with pytest.raises(ValueError, match="incident"):
        surface.subdivide(overlapping)


def test_nose_hits_design_without_moving_boundaries() -> None:
    skin = face().part("head.face")
    frame = face_shape.Frame.from_face(skin)
    d = nose.Design(tip_y=0.67, projection=0.164, base_depth=0.083)
    result = nose.build(skin, d, frame=frame)
    assert len(result.positions) > len(skin.positions)
    for ring in kata.boundary_loops(skin.positions, skin.indices):
        np.testing.assert_array_equal(result.positions[ring], skin.positions[ring])
    measured = nose.measure(result, frame=frame)
    assert measured["tip_y"] == pytest.approx(d.tip_y, abs=0.002)
    assert measured["projection"] == pytest.approx(d.projection, abs=0.002)
    tip = face_shape.anchor(result, "nose.tip")
    assert tip[1] == pytest.approx(frame.y + d.tip_y * frame.e)
    assert tip[2] == pytest.approx(frame.z + d.projection * frame.e)
    assert result.source
    assert result.source["params"]["design"] == asdict(d)
    assert not len(kata.intersecting_faces(result.positions, result.indices)["crossing"])
    assert nose.measure(skin)["projection"] < 0.1


def test_independent_bridge_cap_base_and_sidewall() -> None:
    d = nose.Design()
    heights = np.array([d.base_y, d.tip_y, d.tip_y + 0.04, 0.92])
    z = d.profile(heights)
    assert z[0] == d.base_depth
    assert z[1] == d.projection
    assert replace(d, bridge=0.01).profile(heights)[3] > z[3]
    assert replace(d, tip_radius=0.08).profile(heights)[2] > z[2]
    assert replace(d, base_depth=0.075).profile(heights)[0] < z[0]
    x = np.full_like(z, 0.07)
    cheek = np.zeros_like(z)
    sections = d.section(x, heights, cheek)
    assert replace(d, definition=0.8).section(x, heights, cheek)[1] < sections[1]
    assert replace(d, wing=0.02).section(x, heights, cheek)[0] > sections[0]
    np.testing.assert_allclose(d.section(-x, heights, cheek), sections)


def test_shape_refinement_and_rim_are_composable(tmp_path: Path) -> None:
    c = face()
    original = c.part("head.face")
    frame = face_shape.Frame.from_face(original)
    form = face_shape.Form(cheek_depth=-0.025, jaw_width=0.02)
    c = face_shape.shape(c, form)
    skin = c.part("head.face")
    assert not np.array_equal(skin.positions, original.positions)
    skin = face_shape.refine(skin)
    skin = nose.build(skin, frame=frame, levels=0)
    skin = face_shape.fair(skin, frame=frame)
    pre = openings(skin)
    margin = eyes.Orbit(out=0.02, inner_drop=0.026, lower_depth=0.015, bands=3)
    skin = eyes.orbit(skin, margin)
    for before, after in zip(pre, openings(skin), strict=True):
        assert len(after.ring) == len(before.ring)
        assert len(skin.regions[f"eye.{after.side}.margin"]) == len(before.ring) * 6
        assert not set(after.ring).intersection(before.ring)
    for key in original.landmarks:
        if key.startswith("mouth."):
            np.testing.assert_array_equal(face_shape.anchor(skin, key), face_shape.anchor(original, key))
    assert skin.weights is not None
    np.testing.assert_allclose(skin.weights.sum(1), 1)
    assert skin.morphs.keys() == original.morphs.keys()
    assert not len(kata.intersecting_faces(skin.positions, skin.indices)["crossing"])
    shaded = face_shape.shade(skin)
    np.testing.assert_array_equal(shaded.positions, skin.positions)
    np.testing.assert_array_equal(shaded.normals, skin.normals)
    np.testing.assert_allclose(np.linalg.norm(shaded.attributes["_KATA_SHADING_NORMAL"], axis=1), 1, atol=1e-6)
    c = eyes.build(c.with_part("head.face", shaded), eyes.Design(lower_wing=0.03, sclera_flare=1.3))
    c.save(tmp_path / "head.glb")
    saved = kata.load(tmp_path / "head.glb")[0]
    result = saved.part("head.face")
    assert result.landmarks == skin.landmarks
    assert result.source == shaded.source
    np.testing.assert_array_equal(result.positions, skin.positions)
    assert len(saved.part("eye.lid").positions) == 2 * sum(len(o.ring) for o in pre)
    assert len(openings(result)) == 2


def test_margin_turns_inward_and_faces_forward_on_both_sides() -> None:
    skin = face().part("head.face")
    roll = eyes.Orbit(inset=0.03, bands=4)
    new = eyes.orbit(skin, roll)
    for before, after in zip(openings(skin), openings(new), strict=True):
        assert after.width == pytest.approx(before.width * (1 - 2 * roll.inset))
        triangles = new.indices[new.regions[f"eye.{after.side}.margin"]]
        a, b, c = new.positions[triangles].transpose(1, 0, 2)
        assert np.all(np.cross(b - a, c - a)[:, 2] > 0)
        rim, wall = skin.positions[before.ring], new.positions[after.ring]
        center = (rim[:, :2].min(0) + rim[:, :2].max(0)) / 2
        expected = center + (rim[:, :2] - center) * (1 - 2 * roll.inset)
        np.testing.assert_allclose(wall[:, :2], expected, atol=1e-7)


def test_fair_reduces_a_cheek_bump_without_flattening_a_sloping_plane() -> None:
    skin = face().part("head.face")
    frame = face_shape.Frame.from_face(skin)
    x, y, _ = frame.local(skin).T
    p = skin.positions.copy()
    p[:, 2] = frame.z + frame.e * (0.08 * x + 0.04 * y)
    plane = skin.replace(positions=p)
    np.testing.assert_allclose(face_shape.fair(plane, frame=frame).positions, p, atol=1e-7)
    peak = np.argmin(np.hypot(x - 0.35, y - 0.7))
    p[peak, 2] += 0.003
    result = face_shape.fair(skin.replace(positions=p), frame=frame)
    assert plane.positions[peak, 2] < result.positions[peak, 2] < p[peak, 2]
    np.testing.assert_array_equal(result.positions[:, :2], p[:, :2])


def test_invalid_designs_explain_the_correction() -> None:
    with pytest.raises(ValueError, match="base_y"):
        nose.Design(tip_y=0.5, base_y=0.53)
    with pytest.raises(ValueError, match="positive"):
        nose.Design(bridge_width=0)
    with pytest.raises(ValueError, match="inset"):
        eyes.Orbit(inset=0)
    skin = face().part("head.face")
    with pytest.raises(ValueError, match=r"nose\.tip"):
        nose.build(skin.replace(landmarks={}), frame=face_shape.Frame.from_face(skin))
    with pytest.raises(ValueError, match="radius"):
        face_shape.fair(skin, radius=-1)
