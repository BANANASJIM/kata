from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import gltf_json, validate

pytestmark = pytest.mark.gpu

PATH = "cloth.fin"


def source() -> kata.Character:
    count = 9
    skeleton = kata.Skeleton(
        ["root", *(f"fin{i}" for i in range(1, count))],
        [-1, *([0] * (count - 1))],
        np.zeros((count, 3)),
        np.tile([0, 0, 0, 1], (count, 1)),
        np.ones((count, 3)),
        np.tile(np.eye(4), (count, 1, 1)),
    )
    part = kata.Part(
        [[0.1, 0, 0], [0.12, 0, 0], [0.1, 0.03, 0]],
        [[0, 1, 2]],
        point_ids=[18, 32, 41],
    )
    return (
        kata.Character()
        .with_skeleton(skeleton)
        .with_part(PATH, part.replace(joints=np.tile(np.arange(5), (3, 1)), weights=[[0.3, 0.25, 0.2, 0.15, 0.1]] * 3))
    )


def turn(i: int) -> dict[str, Any]:
    return {"name": f"pose{i}", "joints": {f"fin{i}": {"axis": [0, 0, 1], "degrees": 90}}}


@pytest.mark.external
def test_source_rows_compress_on_demand_with_pose_errors(tmp_path: Path) -> None:
    c = source()
    file = tmp_path / "source.glb"
    c.save(file)
    validate(file)
    attrs = gltf_json(file)["meshes"][0]["primitives"][0]["attributes"]
    assert {"JOINTS_1", "WEIGHTS_1"} <= attrs.keys()
    loaded, report = kata.load(file)
    assert not report.losses
    p = loaded.part(PATH)
    assert p.weights is not None
    assert p.weights.shape == (3, 5)
    np.testing.assert_allclose(kata.evaluate(kata.pose(loaded, turn(4)))[PATH][0], [0.09, 0.01, 0], atol=1e-5)
    packed = kata.skin_compress(loaded, PATH, [turn(i) for i in range(1, 5)])
    q = packed.part(PATH)
    assert q.weights is not None
    assert q.weights.shape == (3, 4)
    assert packed.receipt["gpu"]
    assert packed.receipt["losses"]
    assert packed.receipt["point_ids"] == [18, 32, 41]
    np.testing.assert_allclose(packed.receipt["dropped"], [0.1] * 3, atol=1e-5)
    errors = packed.receipt["pose_errors"]
    assert len(errors) == 4
    assert errors[-1]["worst_point_id"] == 32
    assert errors[-1]["max_m"] == pytest.approx(0.01697, abs=1e-5)
    assert errors[-1]["errors_m"][0] == pytest.approx(0.01414, abs=1e-5)
    assert errors[0]["p95_m"] < errors[-1]["p95_m"]
    packed.value.save(file)
    validate(file)
    saved, _ = kata.load(file)
    step = kata.recipe(saved, PATH)["steps"][-1]
    again = kata.revise(saved, PATH, step["step"], {"limit": 2})
    assert again.part(PATH).weights is not None
    np.testing.assert_allclose(np.asarray(again.part(PATH).weights)[0], [0.3 / 0.55, 0.25 / 0.55, 0, 0], atol=1e-5)


def test_wide_paint_replay_uses_every_set(tmp_path: Path) -> None:
    c = source()
    weights = {"root": 1, **{f"fin{i}": i for i in range(1, 9)}}
    edit = kata.skin_paint(c, PATH, [{"point": 32, "weights": weights}])
    file = tmp_path / "wide.glb"
    edit.value.save(file)
    loaded, _ = kata.load(file)
    assert "WEIGHTS_2" in gltf_json(file)["meshes"][0]["primitives"][0]["attributes"]
    p = loaded.part(PATH)
    assert p.weights is not None
    assert p.weights.shape == (3, 9)
    np.testing.assert_allclose(p.weights[1].sum(), 1, atol=1e-5)
    assert kata.evaluate(kata.pose(loaded, turn(8)))[PATH][1, 1] == pytest.approx(0.12 * 8 / 37, abs=1e-5)
    out = kata.skin_compress(loaded, PATH, [turn(1)])
    assert out.receipt["dropped"][1] == pytest.approx(11 / 37, abs=1e-5)
    assert np.asarray(out.part(PATH).joints)[1].tolist() == [8, 7, 6, 5]
    step = kata.recipe(out, PATH)["steps"][-2]
    rows = [{"point": 32, "weights": {"root": 1, "fin8": 1}}]
    revised = kata.revise(out, PATH, step["step"], {"rows": rows})
    assert np.asarray(revised.part(PATH).joints)[1].tolist() == [0, 8, 0, 0]


def test_duplicate_in_later_set_is_merged_before_ranking() -> None:
    c = source()
    part = c.part(PATH)
    p = part.replace(joints=[[0, 1, 2, 3, 4, 5, 6, 7, 4]] * 3, weights=[[0.2, 0.2, 0.2, 0.12, 0.09, 0, 0, 0, 0.19]] * 3)
    wide = c.with_part(PATH, p)
    out = kata.skin_compress(wide, PATH, [turn(4)])
    assert np.asarray(out.part(PATH).joints)[0].tolist() == [4, 0, 1, 2]
    assert out.receipt["dropped"][0] == pytest.approx(0.12)
    with pytest.raises(ValueError, match="width"):
        p.replace(joints=[[0, 1, 2, 3]] * 3)
    with pytest.raises(ValueError, match="slot 8"):
        c.with_part(PATH, p.replace(joints=[[0, 1, 2, 3, 4, 5, 6, 7, 9]] * 3))
    with pytest.raises(ValueError, match="at least one pose"):
        kata.skin_compress(wide, PATH, [])


def test_subdivision_and_garment_keep_full_source_influences() -> None:
    c = source()
    subd, _ = kata.subd_evaluate(c.part(PATH), 1)
    rows = [[[x, y, 0.008] for x in [0.101, 0.108]] for y in [0.002, 0.01]]
    shell = kata.surface_panels(c, "sheet", {"body": PATH, "layer": 1, "panels": {"sheet": {"rows": rows}}})
    for part in (subd, shell.part("sheet")):
        assert part.weights is not None
        assert part.weights.shape[1] == 5
        np.testing.assert_allclose(part.weights[:, 4], 0.1, atol=1e-5)
    assert shell.receipt["skin"]["dropped"] == 0


def test_missing_mass_and_error_are_distinct() -> None:
    c = source()
    w = np.asarray(c.part(PATH).weights).copy()
    w[0] = 0
    w[1] *= 2
    raw = c.with_part(PATH, c.part(PATH).replace(weights=w))
    edit = kata.skin_compress(raw, PATH, [{"name": "rest"}])
    assert edit.receipt["warnings"]
    np.testing.assert_allclose(edit.receipt["mass"], [0, 2, 1])
    np.testing.assert_allclose(edit.receipt["dropped"], [0, 0.2, 0.1])
    np.testing.assert_allclose(edit.receipt["pose_errors"][0]["errors_m"], [0, 0.12, 0], atol=1e-5)
    assert np.asarray(edit.part(PATH).weights)[0].sum() == 0
    with pytest.raises(ValueError, match="skin_compress"):
        kata.skin_fit(c, PATH, [{"pose": turn(1), "positions": c.part(PATH).positions.tolist()}], ["fin1"], 0)


def test_compression_can_refit_on_separate_poses_and_replay(tmp_path: Path) -> None:
    c = source()
    training = {"poses": [turn(4), turn(2)], "joints": ["root", "fin2", "fin4"], "prior_m": 0.0}
    test = {"name": "combine", "joints": {**turn(2)["joints"], **turn(4)["joints"]}}
    edit = kata.skin_compress(c, PATH, [test], refit=training)
    assert edit.receipt["ranked_pose_errors"][0]["max_m"] > 0.01
    assert edit.receipt["pose_errors"][0]["max_m"] < 1e-5
    np.testing.assert_allclose(edit.receipt["dropped"], 0.4, atol=1e-5)
    file = tmp_path / "refit.glb"
    edit.value.save(file)
    saved, _ = kata.load(file)
    step = kata.recipe(saved, PATH)["steps"][-1]
    revised = kata.revise(saved, PATH, step["step"], {"refit": None})
    assert np.asarray(revised.part(PATH).joints)[0].tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="at least one pose"):
        kata.skin_compress(c, PATH, [test], refit={**training, "poses": []})
