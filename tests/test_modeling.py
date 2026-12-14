import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.helpers import unchanged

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
    assert part.recipe is not None
    assert part.recipe["params"]["shell"]["region"] == "panel"
    points = kata.closest_points(ch, "body", part.positions, "panel")
    assert np.isnan(points["signed_distance"]).all()
    np.testing.assert_allclose(points["distance"], [0.01, 0.01, 0.02, 0.03])
    assert part.joints is not None
    assert part.joints[:, 0].tolist() == [2, 1, 0, 1]
    assert part.attributes["_DROPPED_WEIGHT"].sum() == 0
    assert part.replace(recipe=None).recipe is None
    (unknown,) = first.receipt.warnings
    assert "clearance unverified for 4 of 4 vertices" in unknown
    assert "0 of them lie behind" in unknown

    assert unchanged(kata.diff(first, first.with_part("dress", part)))
    edited = first.with_part("dress", part.replace(layer=-2))
    assert kata.diff(first, edited).changed == ["dress/layer"]
    assert edited.part("dress").recipe == part.recipe
    custom = {"op": "tailor", "params": {"fold": 2}}
    assert first.with_part("dress", part.replace(recipe=custom)).part("dress").recipe == custom
    for name, character in [("first", first), ("second", second)]:
        kata.hair_cards(character, "hair.new", GROUP).save(tmp_path / f"{name}.glb")
    assert (tmp_path / "first.glb").read_bytes() == (tmp_path / "second.glb").read_bytes()
    assert unchanged(kata.diff(kata.hair_cards(first, "hair.new", GROUP), kata.load(tmp_path / "first.glb")[0]))


def test_shell_behind_an_open_body_is_reported_short() -> None:
    ch = sample()
    body = ch.part("body").replace(regions={"panel": [0, 1]})
    rows = [
        {"points": [[0, 1.6, -0.02], [0.1, 1.6, -0.02]], "clearance": 0.01},
        {"points": [[0, 1.5, -0.02], [0.1, 1.5, -0.02]], "clearance": [0.02, 0.03]},
    ]
    edit = kata.garment_shell(ch.with_part("body", body), "dress", {**SHELL, "region": "panel", "rows": rows})
    shortage, unverified = edit.receipt["checks"]
    assert shortage["status"] == "fail"
    assert shortage["actual"] == pytest.approx(edit.receipt["clearance"]["margin"] * 1000)
    assert unverified["status"] == "unknown"
    unknown, short = edit.receipt.warnings
    assert "4 of them lie behind" in unknown
    assert "4 of 4 vertices are closer to body than their clearance or behind it" in short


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
    inside, outside = kata.closest_points(ch, "body", points)["signed_distance"]
    assert inside < 0 < outside
    hit = kata.closest_points(ch, "body", points, "side")
    assert np.isnan(hit["signed_distance"]).all()
    assert hit["face"].tolist() == [1, 1]
    np.testing.assert_allclose(hit["point"][0], [0.25, 0, 0.25])
    np.testing.assert_allclose(hit["barycentric"][0], [0.5, 0.25, 0.25])
    skin = kata.transfer_weights(ch, "body", points, "side")
    assert skin["joints"][0].tolist() == [0, 1, 2, 0]
    np.testing.assert_allclose(skin["weights"][0], [0.5, 0.25, 0.25, 0])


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


def test_cli_and_python_agree(
    sample_glb: Path, tmp_path: Path, cli: Callable[..., subprocess.CompletedProcess[str]], cli_json: Callable[..., Any]
) -> None:
    args = ["hair", "cards", sample_glb, tmp_path / "hair.glb", "--path=hair.new"]
    missing = cli(*args)
    assert missing.returncode == 2
    assert not missing.stdout
    assert json.loads(missing.stderr)["code"] == "usage"
    for flag, value in [("group", GROUP), ("shell", SHELL), ("points", [[0, 1.6, 0.2]])]:
        (tmp_path / f"{flag}.json").write_text(json.dumps(value))
    receipt = cli_json(*args, f"--group={tmp_path}/group.json")
    assert receipt == kata.hair_cards(kata.load(sample_glb)[0], "hair.new", GROUP).receipt.to_dict()
    assert "hair.new/recipe" in receipt["diff"]["created"]
    assert [line for line in receipt["defaults"] if line.startswith("group.guides.outer.")] == [
        "group.guides.outer.thickness: 0.0",
        "group.guides.outer.twist: 0.0",
        "group.guides.outer.across: [1.0,0.0,0.0]",
        "group.guides.outer.sides: 8",
        "group.guides.outer.section: null",
    ]
    assert not [line for line in receipt["defaults"] if line.startswith("group.guides.inner.sides")]
    receipt = cli_json(
        "garment", "shell", args[3], tmp_path / "both.glb", "--path=dress", f"--shell={tmp_path}/shell.json"
    )
    assert "dress/layer" in receipt["diff"]["created"]
    assert receipt["defaults"] == ["shell.region: null", "shell.blend: null"]
    assert (receipt["losses"], receipt["skin"]) == ([], {"unweighted": 0, "dropped": 0.0})
    expected = kata.garment_shell(kata.hair_cards(kata.load(sample_glb)[0], "hair.new", GROUP), "dress", SHELL)
    assert unchanged(kata.diff(expected, kata.load(tmp_path / "both.glb")[0]))
    for words, query in [(["surface", "closest"], kata.closest_points), (["skin", "transfer"], kata.transfer_weights)]:
        (record,) = cli_json(*words, sample_glb, "--path=body", f"--points={tmp_path}/points.json")
        columns = query(expected, "body", [[0, 1.6, 0.2]])
        assert record.keys() == columns.keys()
        for name, value in record.items():
            np.testing.assert_allclose(columns[name][0], np.nan if value is None else value)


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
    np.testing.assert_allclose(hits["signed_distance"], 0.03)


def test_welded_topology_keeps_original_corner_bindings() -> None:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    positions = vertices[[0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]]
    faces = np.arange(12).reshape(-1, 3)
    points = [[0.25, 0.125, 0.25], [0.25, -0.25, 0.25]]
    hits = kata.closest_points(positions, faces, points)
    np.testing.assert_allclose(hits["signed_distance"], [-0.125, 0.25])
    np.testing.assert_array_equal(hits["face"], [1, 1])
    np.testing.assert_allclose(hits["barycentric"], [[0.5, 0.25, 0.25]] * 2)
    joints = np.zeros((12, 4), dtype=np.uint16)
    joints[3:6, 0] = [2, 1, 0]
    body = kata.Part(positions, faces, joints=joints, weights=[[1, 0, 0, 0]] * 12)
    skin = kata.transfer_weights(sample().with_part("body", body), "body", points)
    np.testing.assert_array_equal(skin["joints"], [[2, 0, 1, 0]] * 2)
    np.testing.assert_allclose(skin["weights"], [[0.5, 0.25, 0.25, 0]] * 2)


def test_unweighted_source_is_a_reported_loss(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    ch = sample()
    ch = ch.with_part("body", ch.part("body").replace(weights=np.zeros((4, 4))))
    part = kata.garment_shell(ch, "panel", SHELL).part("panel")
    assert part.weights is not None
    np.testing.assert_array_equal(part.weights, np.zeros((4, 4)))
    np.testing.assert_array_equal(part.attributes["_DROPPED_WEIGHT"], np.ones((4, 1)))
    ch.save(tmp_path / "input.glb")
    (tmp_path / "shell.json").write_text(json.dumps(SHELL))
    receipt = cli_json(
        "garment",
        "shell",
        tmp_path / "input.glb",
        tmp_path / "out.glb",
        "--path=panel",
        f"--shell={tmp_path}/shell.json",
    )
    assert receipt["skin"] == {"unweighted": 4, "dropped": 4.0}
    assert receipt["losses"] == [
        "panel: 4 vertices found no weight on the body",
    ]


def test_joint_blend_across_a_span_and_writable_samples() -> None:
    across = {"ramps": [{"axis": "x", "start": 0, "end": 0.1}]}
    down = {"ramps": [{"axis": "y", "start": 1.6, "end": 1.5}, {"axis": "z", "start": 0, "end": 0.04}]}
    legs = {"from": "hips", "to": "spine", "amount": across}
    blend = {"target": legs, "amount": down}
    ch = sample()
    params = {**SHELL, "blend": blend}
    result = kata.garment_shell(ch, "panel", params)
    part = result.part("panel")
    assert part.recipe is not None
    assert part.weights is not None
    assert part.joints is not None
    np.testing.assert_array_equal(part.joints[:, 0], [2, 2, 0, 1])
    np.testing.assert_allclose(part.weights[:, 0], [1, 1, 0.5, 0.75])
    resolved = part.recipe["params"]["shell"]
    assert unchanged(kata.diff(result, kata.garment_shell(ch, "panel", resolved)))
    resolved["blend"]["amount"] = [1, 0, 1, 0]
    sample_part = kata.garment_shell(ch, "panel", resolved).part("panel")
    assert sample_part.joints is not None
    np.testing.assert_array_equal(sample_part.joints[:, 0], [0, 2, 0, 2])
    with pytest.raises(ValueError, match="no blend joint"):
        kata.garment_shell(ch, "panel", {**params, "blend": {"target": "missing", "amount": 1}})


def test_building_blocks_and_provenance() -> None:
    rows = np.array([[[0, y, 1], [1, y, 0], [0, y, -1], [-1, y, 0], [0, y, 1]] for y in [1, 0]])
    part = kata.strip(rows, kata.profile([0, 1], 2))
    assert part.normals is not None
    np.testing.assert_array_equal(part.normals[[0, 5]], part.normals[[4, 9]])
    np.testing.assert_allclose(kata.profile(0.25, 3), [0.25] * 3)
    with pytest.raises(ValueError, match="row 1"):
        kata.strip([rows[0], rows[1, :2]], [0, 1])
    joints, weights = kata.merge_weights([[2, 1, 2, 0]], [[0.25, 0.5, 0.25, 0]])
    np.testing.assert_array_equal(joints, [[2, 1, 0, 0]])
    np.testing.assert_array_equal(weights, [[0.5, 0.5, 0, 0]])
    skin = kata.blend_weights(np.array([[4, 5, 3, 4, 2, 1]]), np.array([[0.125, 0.125, 0.25, 0.125, 0.125, 0.25]]))
    np.testing.assert_array_equal(skin["joints"], [[1, 3, 4, 2]])
    np.testing.assert_allclose(skin["dropped"], [0.125])
    ch = kata.append_chains(sample(), "head", [[("hair root / 1", [0, 1, 0])]])
    new = kata.hair_cards(
        ch,
        "locks",
        {"head": "hair root / 1", "guides": {"s": LOCK}, "chains": {"c": {"guides": ["s"], "joints": ["x / y"]}}},
    )
    assert new.skeleton is not None
    assert new.skeleton.parents.tolist()[-2:] == [2, 3]
    original = new.part("locks")
    assert original.recipe is not None
    guide = original.recipe["params"]["group"]["guides"]["s"]
    defaults = kata.spec("hair_cards")["input_schema"]["properties"]["group"]["defaults"]["guides"]["*"]
    assert defaults.items() <= guide.items()
    agent = {"op": "agent", "params": {}}
    moved = original.replace(positions=original.positions + 1).recipe
    assert [(step["op"], step.get("id")) for step in moved] == [("hair_cards", None), ("edit", "edit#1")]
    assert new.with_part("copy", original).part("copy").recipe == agent
    assert original.recipe["op"] == "hair_cards"


def test_primitive_commands(sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]) -> None:

    def inputs(**data: object) -> list[str]:
        for name, value in data.items():
            (tmp_path / name).write_text(json.dumps(value))
        return [f"--{name}={tmp_path / name}" for name in data]

    assert cli_json("surface", "profile", *inputs(value=0.5), "--count=2") == [0.5, 0.5]
    rows = [[[0, y, 0], [1, y, 0]] for y in [1, 0]]
    strip = cli_json("surface", "strip", *inputs(rows=rows, v=[0, 1]))
    assert strip["indices"] == [[0, 2, 1], [1, 2, 3]]
    assert strip["recipe"]["op"] == "strip"
    flags = inputs(joints=[[2, 1, 2, 0]], weights=[[0.25, 0.25, 0.5, 0]])
    assert cli_json("skin", "merge", *flags)["weights"] == [[0.75, 0.25, 0, 0]]
    assert cli_json("skin", "blend", *flags, "--limit=1")[0]["dropped"] == 0.25
    dest = tmp_path / "joints.glb"
    chains = [[["new joint", [0, 1, 0]]]]
    cli_json("skeleton", "append", str(sample_glb), str(dest), "--parent=head", *inputs(chains=chains))
    skeleton = kata.load(dest)[0].skeleton
    assert skeleton is not None
    assert skeleton.names[-1] == "new joint"


def swap(character: kata.Character, path: str, **changes: Any) -> kata.Character:  # noqa: ANN401
    return character.with_part(path, character.part(path).replace(**changes))


def test_sources_survive_appearance_edits_and_geometry_edits_record_why() -> None:
    character = sample().with_material("m", {"doubleSided": True})
    character = kata.garment_shell(kata.hair_cards(character, "hair.new", GROUP), "dress", SHELL)
    for path, op in [("hair.new", "hair_cards"), ("dress", "garment_shell")]:
        part = character.part(path)
        for edit in ({"material": "m"}, {"material": "m", "recipe": part.recipe}, {"layer": 3}):
            assert (swap(character, path, **edit).part(path).recipe or {}).get("op") == op
        moved = swap(character, path, positions=part.positions + 1).part(path).recipe
        assert [step["op"] for step in moved] == [op, "edit"]
