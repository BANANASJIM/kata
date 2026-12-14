import json
from pathlib import Path

import numpy as np
import pytest

import kata
from kata.head import Cage, FaceFrame, Registration, Relief


def patch() -> kata.Part:
    # A centerline and two columns per side. Adjacent triangles have
    # different diagonal directions across the symmetry plane.
    x, y = np.meshgrid(np.arange(-2, 3), np.arange(3))
    v = np.column_stack((x.ravel(), y.ravel(), -0.1 * x.ravel() ** 2)) * 0.01
    a = np.arange(15).reshape(3, 5)[:-1, :-1].ravel()
    return kata.Part(v, np.vstack((np.c_[a, a + 1, a + 6], np.c_[a, a + 6, a + 5])))


def test_cage_handles_interpolate_and_mirror_without_target_geometry(tmp_path: Path) -> None:
    source = patch()
    cage = Cage.build(source, [0, 4, 7], 5)
    assert len(cage.names) < source.positions.size
    assert "cage.7.x" not in cage.names
    path = tmp_path / "basis.glb"
    cage.template().save(path)
    head = kata.param_generate(path, {"cage.4.x": 0.001, "cage.7.z": 0.0004}, detail=False)
    part = head.part("head.face")
    assert not part.morphs
    assert not kata.param_spec(path, head)["detail"]
    delta = part.positions - source.positions
    np.testing.assert_allclose(delta[[0, 4, 7]], [[-0.001, 0, 0], [0.001, 0, 0], [0, 0, 0.0004]], atol=2e-9)
    grid = delta.reshape(3, 5, 3)
    np.testing.assert_allclose(grid, grid[:, ::-1] * [-1, 1, 1], atol=2e-9)
    assert np.any(abs(grid[1, 1]) > 0)
    head.save(tmp_path / "saved.glb")
    tuned = kata.param_tune(kata.load(tmp_path / "saved.glb")[0], path, delta={"cage.7.z": 0.0001})
    assert tuned.part("head.face").positions[7, 2] == pytest.approx(0.0005)


def test_registration_on_independently_tessellated_target(tmp_path: Path) -> None:
    p = patch()
    cage = Cage.build(p, [7], 6)
    path = tmp_path / "basis.glb"
    cage.template().save(path)
    goal = kata.param_generate(path, {"cage.7.z": 0.0015}).part("head.face")
    v = goal.positions
    a, b, c = goal.indices.T
    centers = np.arange(len(a)) + len(v)
    f = np.vstack([np.c_[a, b, centers], np.c_[b, c, centers], np.c_[c, a, centers]])
    other = kata.Part(np.vstack((v, v[goal.indices].mean(axis=1))), f)
    values = cage.fit(other, [0, 4, 10, 14], v[[0, 4, 10, 14]], settings=Registration(smoothness=0.001))
    clean = cage.repair(values)
    assert not len(clean.crossings)
    assert not len(clean.low_area)
    reconstructed = kata.param_generate(path, json.loads(json.dumps(clean.params)), detail=False).part("head.face")
    np.testing.assert_array_equal(reconstructed.indices, p.indices)
    np.testing.assert_allclose(reconstructed.positions[:, 2], v[:, 2], atol=2e-5)
    assert np.max(kata.closest_points(other.positions, f, reconstructed.positions)["distance"]) < 2e-5


def test_contact_repair_stays_in_basis_and_reports_unresolved_pairs() -> None:
    a = np.array([[-1, 0, 0], [1, 0, 0], [0, 2, 0], [-1, 1, 1], [1, 1, 1], [0, -1, 1]]) * 0.01
    mesh = kata.Part(a, [[0, 1, 2], [3, 4, 5]])
    cage = Cage.build(mesh, [5], 4)
    params = {"cage.5.z": -0.024}
    # A shallow intersection can be classified as touching by the default
    # mesh check. Skin repair uses the strict crossing predicate.
    shallow = {"cage.5.z": -0.02001}
    assert len(cage.repair(shallow, iterations=0).crossings) == 1
    assert not len(cage.repair(shallow).crossings)
    original = cage.repair(params, iterations=0)
    assert len(original.crossings) == 1
    result = cage.repair(params)
    assert result.iterations > 0
    assert not len(result.crossings)
    assert not len(result.low_area)
    assert result.params.keys() == set(cage.names)
    assert params == {"cage.5.z": -0.024}


def test_invalid_inputs_explain_the_expected_mesh_or_observations() -> None:
    p = patch()
    with pytest.raises(ValueError, match="bilaterally"):
        Cage.build(p.replace(positions=p.positions + np.array([0.001, 0, 0])), [0], 2)
    with pytest.raises(ValueError, match="handles"):
        Cage.build(p, [0, 1, 2], 2)
    with pytest.raises(ValueError, match="indices"):
        Cage.build(p, [-1], 2)
    cage = Cage.build(p, [0, 1], 3)
    with pytest.raises(ValueError, match="XYZ goal"):
        cage.fit(p, [1], [[np.nan, 0, 0]])
    with pytest.raises(ValueError, match="unknown"):
        cage.repair({"cage.47.z": 0.1})


def test_relief_fits_a_symmetric_depth_sheet_from_sparse_observations() -> None:
    x, y = np.meshgrid(np.linspace(0.1, 0.7, 16), np.linspace(-0.1, 0.1, 16))
    z = 0.08 - 0.12 * x + 0.05 * y
    sheet = Relief.fit(np.c_[x.ravel(), y.ravel(), z.ravel()], shape=(6, 5))
    assert sheet.coefficients.size == 30
    probes = np.array([[0.3, -0.1], [-0.3, -0.1], [0.3, 0.1]])
    np.testing.assert_allclose(sheet.depth(probes), [0.039, 0.039, 0.049], atol=1e-6)
    with pytest.raises(ValueError, match="XY span"):
        Relief.fit([[0.4, 0.2, 0.3], [0.4, 0.3, 0.2]])
    with pytest.raises(ValueError, match="coordinates"):
        sheet.depth([[0.3, np.nan]])


def test_face_fields_follow_the_fitted_rims_and_move_only_the_requested_layer() -> None:
    lid = np.array([[0.2, 1.0, 0], [0.7, 1.0, 0], [0.5, 0.9, 0], [0.5, 1.1, 0]])
    lips = np.array([[-0.16, 0.36, 0.15], [0.16, 0.36, 0.15]])
    nose = np.array([0, 0.7, 0.2])
    scale = 0.08
    frame = FaceFrame(scale, lid * scale, lips * scale, nose * scale)
    points = np.vstack((lid, -lid * [1, -1, -1], lips, nose)) * scale
    skin = frame.fields(points)
    lash = frame.fields(points, layer="lash")
    assert len(skin) == 30
    for name, delta in skin.items():
        np.testing.assert_allclose(delta[:4], delta[4:8] * [-1, 1, 1])
        if name != "lash.relief":
            np.testing.assert_allclose(lash[name], delta)
    assert not skin["lash.relief"].any()
    np.testing.assert_allclose(lash["lash.relief"][:, 2], 1)
    np.testing.assert_allclose(skin["eye.opening"][2:4, 1], [-1, 1])
    np.testing.assert_allclose(skin["mouth.width"][8:10, 0], [-1, 1])
    np.testing.assert_allclose(skin["nose.projection"][-1], [0, 0, 1])
    with pytest.raises(ValueError, match="lid"):
        FaceFrame(scale, lid[:2], lips, nose).fields(points)


def test_optional_cut_replays_after_tuning_without_moving_the_surviving_surface() -> None:
    source = patch()
    cage = Cage.build(source, [], 9)
    target = kata.Part(source.positions, source.indices[source.indices.max(axis=1) < 10])
    coverage = cage.fit_coverage(source, target, margin=0.003)
    assert len(coverage) == 9
    cut = cage.trim(source, json.loads(json.dumps(coverage)))
    assert 0.01 < cut.positions[:, 1].max() < 0.02
    assert cut.positions[:, 1].min() == 0
    assert len(np.unique(cut.positions, axis=0)) == len(cut.positions)
    assert np.max(kata.closest_points(source.positions, source.indices, cut.positions)["distance"]) < 1e-8
    shifted = cage.trim(source.replace(positions=source.positions + np.array([0, 0, 0.002])), coverage)
    np.testing.assert_allclose(shifted.positions, cut.positions + np.array([0, 0, 0.002]), atol=1e-8)
    with pytest.raises(ValueError, match="topology"):
        cage.trim(cut, coverage)
    with pytest.raises(ValueError, match="entire"):
        cage.trim(source, -np.ones(len(coverage)))
