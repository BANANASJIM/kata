from pathlib import Path

import numpy as np
import pytest

import kata

FACE = "head.face"


def test_head_limit_stations_and_radial_basis() -> None:
    spec = kata.head_surface_spec()
    design = {"version": spec["version"], "controls": {"scale": 0.9}, "layers": [{"nose.tip": 1}, {"nose.tip": 2}]}
    edit = kata.head_surface(kata.Character(), FACE, design=design, derivatives=True)
    rec = edit.receipt
    assert rec["overlap"] == {"nose.tip": [1, 2]}
    controls = rec["design"]["controls"]
    assert controls == spec["controls"] | {"scale": 0.9, "nose.tip": 2}
    assert rec["interpolation_max_m"] < 1e-7
    cage = edit.part(FACE)
    assert np.all(cage.polygon_sizes == 4)
    assert sum(map(len, cage.regions.values())) == len(cage.indices)
    assert kata.intersecting_faces(cage.positions, cage.indices, touch=0)["crossing"].size == 0
    skin, _ = kata.subd_evaluate(cage, 1)
    for name, (face, weights) in cage.landmarks.items():
        p = weights @ skin.positions[cage.indices[face]]
        np.testing.assert_allclose(p * 1000, rec["landmarks_mm"][name], atol=3e-5)
    rings = rec["rings"]
    left, right = (skin.positions[rings[side][-1]] for side in ("eye.L", "eye.R"))
    mirror = (len(left) // 2 - np.arange(len(left))) % len(left)
    np.testing.assert_allclose(right[mirror] * [-1, 1, 1], left, atol=1e-7)

    basis = rec["basis"]
    for name in ("loft.8.1", "eye.r.1.0", "mouth.r.1.0"):
        col = basis["names"].index(name)
        w = np.array([sum(x for i, x in row if i == col) for row in basis["rows"]])
        assert np.any(w)
        updated = kata.head_surface(kata.Character(), FACE, design={"controls": controls | {name: 1}})
        view, _ = kata.subd_evaluate(updated.part(FACE), 1)
        expected = w[:, None] * np.asarray(basis["rays"]) * controls["scale"] / 1000
        np.testing.assert_allclose((view.positions - skin.positions)[: len(w)], expected, atol=4e-8)


def test_head_recipe_preserves_fine_controls_and_last_edit(tmp_path: Path) -> None:
    base = kata.head_surface(kata.Character(), FACE, design={"controls": {"eye.width": 41, "eye.v.1": 0.4}})
    part = base.part(FACE)
    xyz = part.positions.copy()
    i = base.receipt["rings"]["eye.L"][-1][0]
    xyz[i, 2] += 0.0003
    edited = base.value.with_part(FACE, part.replace(positions=xyz))
    file = tmp_path / "edited.glb"
    edited.save(file)
    loaded, _ = kata.load(file)
    revised = kata.revise(loaded, FACE, "head_surface#0", {"design": {"controls": {"eye.width": 43}}})
    assert revised.receipt["orphans"] == 0
    clean = kata.head_surface(kata.Character(), FACE, design={"controls": {"eye.width": 43, "eye.v.1": 0.4}})
    delta = revised.part(FACE).positions - clean.part(FACE).positions
    assert np.linalg.norm(delta[i]) == pytest.approx(0.0003, abs=1e-8)
    assert not np.delete(delta, i, axis=0).any()


@pytest.mark.parametrize("bad", [{"version": "old"}, {"controls": {"unknown": 1}}, {"controls": {"scale": 0}}])
def test_invalid_design(bad: dict[str, object]) -> None:
    with pytest.raises(kata.KataError):
        kata.head_surface(kata.Character(), FACE, design=bad)


def test_head_chains_feed_the_face_rig() -> None:
    head = kata.head_surface(kata.Character(), FACE, design={"controls": {"eye.tilt": 2}})
    rig = kata.face_rig()
    rig["features"] = {k: v for k, v in rig["features"].items() if not k.startswith("brow")}
    rig["measured"] = list(rig["features"])
    data = kata.face_measure(head, {"neutral": {}}, rig)
    features = data["expressions"]["neutral"]["features"]
    for side in ("eye.L", "eye.R"):
        assert features[side]["tilt"] > 0
        assert features[side]["opening"] > 0
    assert features["mouth"]["width"] > features["mouth"]["opening"] > 0
