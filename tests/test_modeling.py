import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.test_api import unchanged
from tests.test_export import run

LOCK = {"points": [[0, 1.6, 0], [0, 1.5, 0], [0, 1.2, 0]], "width": [0.1, 0.08, 0.01]}
GROUP = {
    "head": "head",
    "guides": {
        "bang": {**LOCK, "twist": [0, 0, 90]},
        "inner": {**LOCK, "thickness": [0.01, 0.02, 0.003], "sides": 6},
        "outer": LOCK,
    },
    "chains": {"tail": {"guides": ["outer", "inner"], "joints": ["base", "tip"]}},
}
SHELL = {
    "body": "body",
    "layer": 2,
    "open": True,
    "rows": [
        {"points": [[0, 1.6, 0], [0.1, 1.6, 0]], "clearance": 0.01},
        {"points": [[0, 1.5, 0.001], [0.1, 1.5, 0.001]], "clearance": [0.02, 0.03]},
    ],
}


def check_strip(part: kata.Part, vertices: int, faces: int) -> None:
    assert part.positions.shape == (vertices, 3)
    assert part.indices.shape == (faces, 3)
    assert part.uvs is not None
    assert part.uvs.shape == (vertices, 2)
    assert part.uvs.min() == 0
    assert part.uvs.max() == 1
    assert part.normals is not None
    assert np.isfinite(part.normals).all()
    assert part.weights is not None
    assert part.joints is not None
    assert np.all(part.weights >= 0)
    np.testing.assert_allclose(part.weights.sum(axis=1), 1, atol=1e-6)


def test_cards_arc_length_twist_shared_drivers_and_locality() -> None:
    original = sample()
    skeleton = original.skeleton
    assert skeleton is not None
    original = original.with_skeleton(skeleton.replace(inverse_binds=np.linalg.inv(kata.world_matrices(original))))
    ch = kata.hair_cards(original, "hair.new", GROUP)
    assert unchanged(kata.diff(ch, kata.hair_cards(original, "hair.new", GROUP)))
    assert ch.skeleton is not None
    assert ch.skeleton.names == [*skeleton.names, "hair.new.tail.base", "hair.new.tail.tip"]
    assert ch.skeleton.parents.tolist()[-2:] == [2, 3]
    np.testing.assert_allclose(kata.world_matrices(ch)[-2:, 1, 3], [1.6, 1.4])
    part = ch.part("hair.new")
    check_strip(part, 2 * 6 + 3 * 7, 2 * 4 + 4 * 6)
    assert list(part.regions) == ["bang", "inner", "outer"]
    assert part.uvs is not None
    assert part.joints is not None
    assert part.weights is not None
    np.testing.assert_allclose(part.uvs[2], [0, 0.25], atol=1e-6)
    np.testing.assert_allclose(part.positions[5] - part.positions[4], [0, 0, 0.01], atol=1e-6)
    assert (part.joints[:6, 0] == 2).all()
    np.testing.assert_allclose(part.weights[-3, :2], [0.5, 0.5], atol=1e-6)
    assert part.joints[-1, 0] == part.joints[-7, 0] == 4
    np.testing.assert_allclose(kata.evaluate(ch)["hair.new"], part.positions, atol=1e-6)
    pose = {"name": "swing", "joints": {"hair.new.tail.base": {"axis": [1, 0, 0], "degrees": 90}}}
    swung = kata.evaluate(kata.pose(ch, pose))
    np.testing.assert_allclose(swung["hair.new"][:6], part.positions[:6], atol=1e-6)
    assert swung["hair.new"][-1, 2] < -0.39
    assert all(k.startswith("skeleton/") for k in kata.diff(original, ch).changed)
    assert not original.parts("hair.new")


def test_shell_clearance_skin_and_writable_provenance(tmp_path: Path) -> None:
    ch = sample()
    body = ch.part("body").replace(joints=[[i, 0, 0, 0] for i in (0, 1, 2, 1)], regions={"panel": [0, 1]})
    ch = ch.with_part("body", body)
    params = {**SHELL, "region": "panel"}
    first = kata.garment_shell(ch, "dress", params)
    second = kata.garment_shell(ch, "dress", params)
    assert unchanged(kata.diff(first, second))
    part = first.part("dress")
    check_strip(part, 4, 2)
    assert part.layer == 2
    assert part.source is not None
    assert part.source["params"]["shell"]["region"] == "panel"
    points = kata.closest_points(ch, "body", part.positions, "panel")
    assert all(p["signed_distance"] is None for p in points)
    np.testing.assert_allclose([p["distance"] for p in points], [0.01, 0.01, 0.02, 0.03])
    assert part.joints is not None
    assert part.joints[:, 0].tolist() == [2, 1, 0, 1]
    assert part.attributes["_DROPPED_WEIGHT"].sum() == 0
    edited = first.with_part("dress", part.replace(layer=-2, source=None))
    assert kata.diff(first, edited).changed == ["dress/layer"]
    assert kata.diff(first, edited).removed == ["dress/source"]
    for name, character in [("first", first), ("second", second)]:
        kata.hair_cards(character, "hair.new", GROUP).save(tmp_path / f"{name}.glb")
    assert (tmp_path / "first.glb").read_bytes() == (tmp_path / "second.glb").read_bytes()
    assert unchanged(kata.diff(kata.hair_cards(first, "hair.new", GROUP), kata.load(tmp_path / "first.glb")[0]))


def test_region_is_local_and_retains_source_face_number() -> None:
    ch = sample()
    body = kata.Part(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        regions={"side": [1]},
        joints=[[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [2, 2, 0, 0]],
        weights=[[1, 0, 0, 0]] * 3 + [[0.7, 0.3, 0, 0]],
    )
    ch = ch.with_part("body", body)
    points = [[0.25, 0.125, 0.25], [0.25, -0.25, 0.25]]
    inside, outside = kata.closest_points(ch, "body", points)
    assert inside["signed_distance"] < 0 < outside["signed_distance"]
    hit = kata.closest_points(ch, "body", points, "side")[0]
    assert hit["signed_distance"] is None
    assert hit["face"] == 1
    np.testing.assert_allclose(hit["point"], [0.25, 0, 0.25])
    np.testing.assert_allclose(hit["barycentric"], [0.5, 0.25, 0.25])
    skin = kata.transfer_weights(ch, "body", points, "side")[0]
    assert skin["joints"] == [0, 1, 2, 0]
    np.testing.assert_allclose(skin["weights"], [0.5, 0.25, 0.25, 0])


def test_closed_loft_duplicates_only_the_seam_and_keeps_ends_open() -> None:
    rows = [{"points": [[0, y, 1], [1, y, 0], [0, y, -1], [-1, y, 0]], "clearance": 0.01} for y in (1.6, 1.5)]
    shell = kata.garment_shell(sample(), "collar", {"body": "body", "layer": 0, "rows": rows}).part("collar")
    check_strip(shell, 10, 8)
    np.testing.assert_array_equal(shell.positions[0], shell.positions[4])
    assert shell.uvs is not None
    np.testing.assert_array_equal(shell.uvs[[0, 4]], [[0, 0], [1, 0]])
    assert np.all(shell.indices.min(axis=1) < 5)
    assert np.all(shell.indices.max(axis=1) >= 5)


def test_bad_profiles_and_unknown_references_point_back_to_inputs() -> None:
    with pytest.raises(ValueError, match=r"hair\.new: front: width has 2 samples"):
        kata.hair_cards(sample(), "hair.new", {"guides": {"front": {**LOCK, "width": [1, 2]}}})
    with pytest.raises(ValueError, match="chain loose: no guide missing"):
        kata.hair_cards(
            sample(), "hair.new", {**GROUP, "chains": {"loose": {"guides": ["missing"], "joints": ["end"]}}}
        )
    with pytest.raises(ValueError, match="dress: body: no region waist"):
        kata.garment_shell(sample(), "dress", {**SHELL, "region": "waist"})


def test_cli_and_python_agree(sample_glb: Path, tmp_path: Path, cargo_metadata: dict[str, Any]) -> None:
    binary = str(Path(cargo_metadata["target_directory"]) / "debug" / "kata")
    args = [binary, "hair", "cards", str(sample_glb), str(tmp_path / "hair.glb"), "--path=hair.new"]
    missing = run(args)
    assert missing.returncode == 2
    assert not missing.stdout
    assert json.loads(missing.stderr)["code"] == "usage"
    for flag, value in [("group", GROUP), ("shell", SHELL), ("points", [[0, 1.6, 0.2]])]:
        (tmp_path / f"{flag}.json").write_text(json.dumps(value))
    hair = run([*args, f"--group={tmp_path}/group.json"])
    assert hair.returncode == 0
    assert "hair.new/source" in json.loads(hair.stdout)["created"]
    dress = run(
        [
            binary,
            "garment",
            "shell",
            args[4],
            str(tmp_path / "both.glb"),
            "--path=dress",
            f"--shell={tmp_path}/shell.json",
        ]
    )
    assert dress.returncode == 0
    assert "dress/layer" in json.loads(dress.stdout)["created"]
    expected = kata.garment_shell(kata.hair_cards(kata.load(sample_glb)[0], "hair.new", GROUP), "dress", SHELL)
    assert unchanged(kata.diff(expected, kata.load(tmp_path / "both.glb")[0]))
    for words, query in [(["surface", "closest"], kata.closest_points), (["skin", "transfer"], kata.transfer_weights)]:
        result = run([binary, *words, str(sample_glb), "--path=body", f"--points={tmp_path}/points.json"])
        assert result.returncode == 0
        assert json.loads(result.stdout) == query(expected, "body", [[0, 1.6, 0.2]])


def test_numpy_guides_can_use_independent_chains() -> None:
    points = np.array(LOCK["points"], dtype=np.float32)
    guides = {
        name: {"points": points + np.array([x, 0, 0]), "width": np.float32(0.01)}
        for name, x in [("left", 0.05), ("right", -0.05)]
    }
    chains = {name: {"guides": [name], "joints": ["root"]} for name in guides}
    ch = kata.hair_cards(sample(), "tails", {"head": "head", "guides": guides, "chains": chains})
    assert ch.skeleton is not None
    assert ch.skeleton.names[-2:] == ["tails.left.root", "tails.right.root"]
    assert ch.skeleton.parents.tolist()[-2:] == [2, 2]
    part = ch.part("tails")
    assert part.joints is not None
    assert part.joints[[5, 11], 0].tolist() == [3, 4]


def test_interior_loft_moves_out_of_a_closed_body() -> None:
    body = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    ch = kata.Character().with_part("body", body)
    rows = [{"points": [[x, y, 0.01] for x in [0.125, 0.25]], "clearance": 0.03} for y in [0.125, 0.25]]
    panel = kata.garment_shell(ch, "panel", {"body": "body", "open": True, "layer": 1, "rows": rows}).part("panel")
    assert panel.weights is None
    np.testing.assert_allclose(panel.positions[:, 2], -0.03)
    probes = np.vstack((panel.positions, panel.positions[panel.indices].mean(axis=1)))
    hits = kata.closest_points(ch, "body", probes)
    np.testing.assert_allclose([hit["signed_distance"] for hit in hits], 0.03)
