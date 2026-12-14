from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata


def chain(x: float) -> dict[str, Any]:
    return {
        "names": ["first", "second"],
        "points_m": [[x, y, 0.0] for y in (0.4, 0.2, 0.0)],
        "radii_m": [0.04, 0.03],
        "forward": [0, 0, 1],
        "mirror": x < 0,
    }


def local_fit(*chains: dict[str, Any]) -> dict[str, Any]:
    return kata.anatomy_chain(list(chains), intervals=4, sides=4, support_m=0.15, probe_m=0.0002)


def test_chain_ties_mirrored_parameters_and_separates_center_from_radius() -> None:
    fit = local_fit(chain(0.2), chain(-0.2))
    assert len(fit["pairs"]) == 2 * 9 * 5
    names = ["first.bulge.side", "first.bulge.radius_side", "first.bias.depth", "second.pivot.depth"]
    points = [[0.2, 0.3, 0], [-0.2, 0.3, 0], [0.16, 0.3, 0], [0.24, 0.3, 0], [0.2, 0.35, 0], [0.2, 0.25, 0]]
    sites = [*points, *chain(0.2)["points_m"], [0, 1, 0]]
    response, info = kata.anatomy_basis(fit, sites, names)
    assert info["cuda"]["device"]
    np.testing.assert_allclose(response[:, :, 0], sites, atol=1e-6)
    mm = response[:, :, 1:] * 1000
    np.testing.assert_allclose(mm[:4, 0, 0], [-1, 1, -1, -1], atol=1e-5)
    np.testing.assert_allclose(mm[:4, 0, 1], [0, 0, -1, 1], atol=1e-5)
    np.testing.assert_allclose(mm[4:6, 2, 2], [-0.28125, 0.28125], atol=1e-5)
    np.testing.assert_allclose(mm[6:, :, :3], 0, atol=1e-5)
    np.testing.assert_allclose(mm[6:, 2, 3], [0, 1, 0, 0], atol=1e-5)


def test_chain_controls_survive_layer_replay(tmp_path: Path) -> None:
    fit = local_fit(chain(0.2))
    fit["anchors"] = {"pivot": [0.2, 0.2, 0]}
    part = kata.Part([[0.2, 0.3, 0], [0.2, 0.2, 0], [0.16, 0.3, 0]], [[0, 1, 2]], point_ids=[7, 4, 5])
    c = kata.Character().with_part("bone", part).with_part("skin", part)
    registered = kata.anatomy_register(c, "bone", fit)
    step = kata.recipe(registered, "bone")["steps"][-1]["step"]
    both = kata.anatomy_follow(registered, "skin", "bone", step, values={"first.bulge.radius_side": 3})
    file = tmp_path / "chain.glb"
    both.save(file)
    revised = kata.revise(kata.load(file)[0], "bone", step, {"values": {"second.pivot.depth": 5}})
    tip = kata.anatomy_trace(revised, "bone", step)["anchors_m"]["pivot"]
    np.testing.assert_allclose(tip, [0.2, 0.2, 0.005], atol=1e-6)
    for name in ["skin", "bone"]:
        np.testing.assert_allclose(revised.part(name).positions[1], tip, atol=1e-6)
        np.testing.assert_array_equal(revised.part(name).point_ids, [7, 4, 5])
    delta = revised.part("skin").positions - revised.part("bone").positions
    np.testing.assert_allclose(delta[:, 0], [0, 0, -0.003], atol=1e-6)


def test_chain_rejects_undefined_frames_and_sampling() -> None:
    with pytest.raises(kata.KataError, match="forward"):
        local_fit({**chain(0.2), "forward": [0, 1, 0]})
    with pytest.raises(kata.KataError, match="radii_m"):
        local_fit({**chain(0.2), "radii_m": [-1, 2]})
    with pytest.raises(kata.KataError, match="intervals"):
        kata.anatomy_chain([chain(0.2)], intervals=2, sides=8, support_m=0.12, probe_m=0.001)
