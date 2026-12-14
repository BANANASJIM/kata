from pathlib import Path

import numpy as np
import pytest

import kata
from kata import body


@pytest.mark.parametrize("level", [1, 2])
def test_body_seams_and_inset_preserve_the_shared_skin(level: int) -> None:
    base = body.generate(level=level)
    mesh = base.part("body.skin")
    edit = kata.body_surface(base)
    skin = edit.part("body.skin")
    spec = kata.default_standard()["body_surface"]
    assert edit.standard == base.standard
    np.testing.assert_array_equal(kata.world_matrices(base), kata.world_matrices(edit))
    np.testing.assert_array_equal(body.neck(base)[0], body.neck(edit)[0])
    assert skin.landmarks.keys() == mesh.landmarks.keys()
    assert skin.regions.keys() == mesh.regions.keys()
    assert skin.weights is not None
    np.testing.assert_allclose(skin.weights.sum(axis=1), 1, atol=1e-6)
    assert skin.point_ids is not None
    np.testing.assert_array_equal(skin.point_ids[: len(mesh.positions)], mesh.point_ids)
    assert len(np.unique(skin.point_ids)) == len(skin.positions)
    assert skin.polygon_sizes is not None
    assert np.all(skin.polygon_sizes == 4)
    assert len(skin.positions) == len(mesh.positions) + 8 * len(kata.body_surface_spec()["navel_rings"])
    assert skin.attribute_specs["body.module"]["level"] == "face"
    assert set(skin.attributes["body.module"].ravel()) == {m["id"] for m in spec["modules"].values()}
    seams = edit.receipt["seams"]
    assert seams.keys() == spec["seams"].keys()
    ids = set(skin.point_ids)
    for loops in seams.values():
        points = [i for loop in loops for i in loop]
        assert points
        assert set(points) <= ids
        assert len(set(points)) == len(points)
    assert len(seams["neck.head"][0]) == len(body.neck(edit)[0])
    assert len(seams["arm.hand"]) == 2
    assert not any(len(pairs) for pairs in kata.intersecting_faces(skin.positions, skin.indices).values())


def test_surface_rebuild_replays_layers_and_keeps_handles(tmp_path: Path) -> None:
    base = body.generate({"handles": {"torso.6.1": [0.0, 0.0, 3.0]}})
    layers = [{"rib.angle": 18.0, "breast.yaw": 19.0}, {"breast.yaw": 10.0, "waist.oblique": 5.0}]
    edit = kata.body_surface(base, layers=layers)
    assert edit.receipt["overlap"] == {"breast.yaw": [0, 1]}
    path = tmp_path / "built.glb"
    edit.value.save(path)
    loaded = kata.load(path)[0]
    source = loaded.part("body.skin").source
    assert source is not None
    assert source["op"] == "body_surface"
    params = source["params"]
    assert params["version"] == kata.body_surface_spec()["version"]
    assert params["controls"]["breast.yaw"] == 10
    assert params["on"]["params"] == body.recipe(base)
    assert params["layers"] == layers
    rebuilt = kata.body_surface(body.generate(params["on"]["params"]), layers=params["layers"])
    assert not kata.diff(loaded, rebuilt).changed
    neutral = body.generate()
    count = len(neutral.part("body.skin").positions)
    delta = edit.part("body.skin").positions - kata.body_surface(neutral, layers=layers).part("body.skin").positions
    expected = base.part("body.skin").positions - neutral.part("body.skin").positions
    np.testing.assert_allclose(delta[:count], expected, atol=1e-7)


def test_surface_controls_stay_local_and_keep_ids() -> None:
    base = body.generate()
    skin = kata.body_surface(base).part("body.skin")
    _, front, _, _ = skin.attributes["body.chart"].T
    digit = skin.attributes["body.digit"][:, -1]
    for name, region in [
        ("breast.volume", front > 0),
        ("back.scapula", front < 0),
        ("foot.fan", digit > 0),
        ("hand.crease", digit < 0),
    ]:
        changed = kata.body_surface(base, layers=[{name: 0.0}]).part("body.skin")
        np.testing.assert_array_equal(skin.point_ids, changed.point_ids)
        np.testing.assert_array_equal(skin.positions[~region], changed.positions[~region])
        assert np.any(skin.positions[region] != changed.positions[region])
    flat = kata.body_surface(base, layers=[{"abdomen.navel_depth": 0.0}]).part("body.skin")
    delta = flat.positions - skin.positions
    assert np.count_nonzero(delta[: len(base.part("body.skin").positions)]) == 1
    assert delta[:, 2].max() * 1000 == pytest.approx(kata.body_surface_spec()["controls"]["abdomen.navel_depth"][0])


def test_surface_requires_a_subdivided_body_and_valid_fields() -> None:
    with pytest.raises(kata.KataError, match="subdivided"):
        kata.body_surface(body.generate(level=0))
    base = body.generate()
    with pytest.raises(kata.KataError, match="before body_surface"):
        kata.body_surface(kata.body_surface(base))
    with pytest.raises(kata.KataError, match="positive"):
        kata.body_surface(base, layers=[{"waist.span": 0.0}])
    with pytest.raises(kata.KataError, match="Unknown"):
        kata.body_surface(base, layers=[{"bogus": 1.0}])
