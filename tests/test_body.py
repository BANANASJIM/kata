from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

import kata
from kata import body


@pytest.mark.parametrize("level", [0, 1])
def test_body_is_an_oriented_quad_disk_with_one_open_neck(level: int) -> None:
    character = body.generate(level=level)
    assert character.parts() == ["body.skin"]
    skin = character.part("body.skin")
    assert skin.polygon_sizes is not None
    assert np.all(skin.polygon_sizes == 4)
    np.testing.assert_array_equal(skin.point_ids, np.arange(len(skin.positions)))
    faces = skin.polygon_corners.reshape(-1, 4)
    edges = np.column_stack([faces.ravel(), np.roll(faces, -1, axis=1).ravel()])
    assert len(np.unique(edges, axis=0)) == len(edges)
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert counts.max() == 2
    assert len(skin.positions) - len(unique) + len(faces) == 1
    rim, frame = body.neck(character)
    assert len(rim) == np.count_nonzero(counts == 1) == 32 * 2**level
    assert rim[0, 2] == rim[:, 2].max()
    assert rim[1, 0] > rim[0, 0]
    np.testing.assert_allclose(rim.mean(0), frame[:3, 3])
    assert rim[:, 1].min() > 1.3
    assert not any(len(pairs) for pairs in kata.intersecting_faces(skin.positions, skin.indices).values())


def test_standard_rig_rests_in_skin_and_aims_down_both_chains() -> None:
    c = body.generate({"form": {"thigh": 420, "upper_arm": 245, "shoulder_span": 240}})
    spec = kata.default_standard()
    assert c.standard == spec["version"]
    rig = c.skeleton
    assert rig is not None
    names = [j["name"] for j in spec["skeleton"]["joints"] if j["class"] == "body" or j["name"] == "head"]
    assert rig.names == names
    assert c.mapping["bones"] == {n: n for n in names}
    skin = c.part("body.skin")
    assert set(spec["parts"]["body.skin"]["landmarks"]["joints"]) <= skin.landmarks.keys()
    assert set(spec["regions"]) - {"head"} <= skin.regions.keys()
    assert skin.weights is not None
    np.testing.assert_allclose(skin.weights.sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(kata.evaluate(c)["body.skin"], skin.positions, atol=1e-6)
    joints = dict(zip(names, kata.world_matrices(c)[:, :3, 3], strict=True))
    for aim in spec["rest"]["aims"]:
        x, y, z = joints[aim["toward"]] - joints[aim["joint"]]
        assert z == pytest.approx(0, abs=1e-6)
        assert np.sign(x) == spec["skeleton"]["sides"][aim["joint"][-1]]
        angle = np.degrees(np.arctan2(-y, abs(x)))
        expected = aim["down"] if "down" in aim else 90 - aim["out"]
        assert angle == pytest.approx(expected, abs=1e-4)
    pivot = spec["skeleton"]["clavicle_pivot"]
    assert joints["clavicle.L"][0] == pytest.approx(pivot["lateral_fraction"] * joints["upper_arm.L"][0])


def test_named_local_handle_survives_rebuild_and_native_round_trip(tmp_path: Path) -> None:
    edits = {"handles": {"arm.4.2": [2.0, 0.0, 0.0]}}
    first = body.generate(edits, level=0)
    file = tmp_path / "body.glb"
    first.save(file)
    recovered = body.recipe(kata.load(file)[0])
    assert recovered == body.recipe(first)
    assert kata.diff(first, body.generate(recovered)).changed == []
    length = {"form": {"upper_arm": 268.0}}
    rebuilt = body.generate(recovered, length)
    neutral = body.generate(length, level=0)
    delta = rebuilt.part("body.skin").positions - neutral.part("body.skin").positions
    assert np.count_nonzero(np.linalg.norm(delta, axis=1)) == 2
    index = body.build(body.Form()).names.index("arm.4.2")
    np.testing.assert_allclose(delta[index], 0.002 * body.frame("arm.4.2")[0], atol=1e-7)
    assert body.recipe(first)["form"] == asdict(body.Form())
    assert body.recipe(rebuilt)["form"]["upper_arm"] == 268


def test_every_form_control_influences_the_cage() -> None:
    form = body.Form()
    baseline = body.build(form)
    for key, value in asdict(form).items():
        changed = body.build(body.Form(**{key: value + 1}))
        assert changed.names == baseline.names
        assert np.max(np.abs(np.array(changed.xyz) - baseline.xyz)) > 1e-5, key


def test_report_incompatible_edits() -> None:
    with pytest.raises(ValueError, match="refit"):
        body.generate({"template": "unknown"})
    with pytest.raises(ValueError, match="Unknown handle"):
        body.generate({"handles": {"nose": [1, 2, 3]}})
    with pytest.raises(ValueError, match="Midline"):
        body.generate({"handles": {"torso.0.0": [1, 0, 0]}})


def test_biceps_field_is_local_and_tracks_bone_length() -> None:
    base = body.generate()
    field = body.field(base, "biceps", delta=4)
    part = base.part("body.skin")
    for side in ("L", "R"):
        arm = part.indices[part.regions[f"arm.{side}"]]
        assert np.max(field[arm, 2]) > 0.003
    for region in ("leg.L", "leg.R", "foot.L", "foot.R", "neck"):
        np.testing.assert_allclose(field[part.indices[part.regions[region]]], 0, atol=1e-6)
    (rim,) = kata.boundary_loops(part.positions, part.indices)
    assert not field[rim].any()
    longer = body.generate(body.recipe(base), {"form": {"upper_arm": 270}})
    np.testing.assert_allclose(body.field(longer, "biceps", delta=4), field, atol=1e-7)
    with pytest.raises(ValueError, match="Unknown control"):
        body.field(longer, "unknown")
