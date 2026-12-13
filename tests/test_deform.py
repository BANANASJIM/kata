import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata_base.anime.build import mapping
from kata_base.build import build
from kata_base.manifest import load, resolve
from tests.test_base import ANIME
from tests.test_local import gltf_json, vrm_humanoid

BODY: dict[str, Any] = kata.deform_controls()
DATA = Path(__file__).parent / "data"
VRM: dict[str, str] = json.loads((DATA / "deform-vrm.json").read_text())
GATE = json.loads((DATA / "deform-gate.json").read_text())
JAW_WIDTH = "jaw_width"
LIP_WIDTH = "width_at_lower_lip"
type Base = tuple[kata.Character, Mapping[str, Any]]


@pytest.fixture(scope="module")
def base() -> Base:
    manifest = load(ANIME)
    character = build(manifest, resolve(manifest, {}))
    return character, mapping(manifest.with_params(resolve(manifest, {})), character)


def kata_mapping(mapped: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    bones = mapped["bones"]
    return {"bones": {name: bones[key] for name, key in VRM.items() if key in bones}}


def gate(
    report: dict[str, Any], moved: set[str], poses: list[dict[str, Any]], skin: dict[str, int]
) -> list[dict[str, Any]]:
    bent = {
        pose["name"]
        for pose in poses
        if any(
            abs(pose.get("bones", {}).get(bone, {}).get("degrees", 0)) > GATE["flexion_degrees"]
            for bone in GATE["flexors"]
        )
    }
    creases = []
    failures = []
    for change in report["delta"]["changes"]:
        a, b = change["a"], change["b"]
        before, after = change["before"], change["after"]
        if not moved.intersection((a, b)) or after <= before:
            continue
        if change["pose"] in bent and a in skin and skin[a] == skin.get(b):
            creases.append(change)
        elif after > before + max(GATE["k"], GATE["epsilon"] * before):
            failures.append(change)
    assert not failures, failures
    return creases


def vertices(part: kata.Part, region: str) -> np.ndarray:
    return np.unique(part.indices[part.regions[region]])


def joint(character: kata.Character, name: str) -> np.ndarray:
    skeleton = character.skeleton
    assert skeleton is not None
    return np.asarray(kata.world_matrices(character)[skeleton.names.index(name), :3, 3])


def legging(character: kata.Character, side: str) -> dict[str, Any]:
    body = character.part("body")
    hip, knee, ankle = (joint(character, f"{side}{bone}") for bone in ("UpperLeg", "LowerLeg", "Foot"))
    leg = body.positions[vertices(body, f"leg.{side[0].upper()}")]
    leg = leg[leg[:, 0] * np.sign(hip[0]) > 0]
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rows = []
    for y in np.linspace(ankle[1] + 0.04, knee[1] + 0.15, 12):
        a, b = (ankle, knee) if y < knee[1] else (knee, hip)
        center = a + (b - a) * (y - a[1]) / (b[1] - a[1])
        ring = leg[np.argsort(np.abs(leg[:, 1] - y))[:48]]
        radius = np.linalg.norm((ring - center)[:, [0, 2]], axis=1).max() + 0.004
        circle = np.stack([np.cos(angles), np.zeros_like(angles), -np.sin(angles)], 1)
        rows.append({"points": (center + radius * circle).tolist(), "clearance": 0.003})
    return {"body": "body", "layer": 1, "rows": rows}


def dressed(character: kata.Character) -> kata.Character:
    for side in ("left", "right"):
        character = kata.garment_shell(character, f"legging.{side[0].upper()}", legging(character, side))
    return character


def test_jaw_reshape_keeps_closures_and_reports_the_jaw_width(base: Base) -> None:
    character, mapped = base
    face = kata.face_measure(character)["expressions"]
    for value in kata.face_controls()["controls"][JAW_WIDTH]["range"]:
        edited, receipt = kata.face_edit(character, {JAW_WIDTH: value})
        assert (receipt["surprises"], receipt["unclosed"]) == ([], [])
        [was], [now] = receipt["measures"][JAW_WIDTH]
        assert np.isclose(now / was, 1 + value, rtol=1e-3)
        after = kata.face_measure(edited)["expressions"]
        for name, measures in face.items():
            for feature in ("mouth", "eye.L", "eye.R"):
                assert after[name]["features"][feature]["opening"] == measures["features"][feature]["opening"]
        assert kata.check(edited, mapping=mapped)["problems"] == 0
    field = {
        "terms": [
            {
                "at": {"landmark": ["body", "mouth.lower"]},
                "extent": 0.04,
                "shape": [2, 1, 1.5],
                "falloff": [0.4, 1.0],
                "scale": [0.12, 0, 0],
                "parts": ["body"],
            }
        ],
        "changes": [LIP_WIDTH],
    }
    edited, receipt = kata.deform(character, field)
    assert receipt["measures"][LIP_WIDTH][1] > receipt["measures"][LIP_WIDTH][0]
    assert (receipt["undeclared_measures"], receipt["unclosed"], receipt["joints"]) == ([], [], {})
    assert kata.face_measure(edited)["unclosed"] == []
    assert kata.check(edited, mapping=mapped)["problems"] == 0


def test_lowering_the_knee_moves_contour_and_joint_and_the_refit_legging_adds_no_problems(base: Base) -> None:
    character, mapped = base
    character = dressed(character)
    baseline = kata.check(character, mapping=mapped)
    assert "squat_120" in baseline["coverage"]["poses"]
    lower = {"knee_height": -0.02}
    carried, receipt = kata.deform(character, controls=lower, mapping=kata_mapping(mapped))
    assert (receipt["undeclared_measures"], receipt["unclosed"], receipt["hints"]) == ([], [], [])
    assert set(receipt["moved"]) == {"body", "legging.L", "legging.R"}
    body, before = carried.part("body"), character.part("body")
    knee = joint(character, "leftLowerLeg")
    thigh = knee - joint(character, "leftUpperLeg")
    down = 0.02 * thigh / np.linalg.norm(thigh)
    shift = joint(carried, "leftLowerLeg") - knee
    assert np.allclose(shift, down, atol=2e-4)
    near = np.linalg.norm(before.positions - knee, axis=1) < 0.06
    assert np.allclose(body.positions[near] - before.positions[near], shift, atol=2e-4)
    assert np.isclose(receipt["measures"]["thigh.L"][1] - receipt["measures"]["thigh.L"][0], 0.02, atol=5e-4)
    assert receipt["joint_skin_mismatch"] == {}
    carried_report = kata.check(carried, mapping=mapped, baseline=baseline)
    gate(carried_report, set(receipt["moved"]), kata.default_poses()["poses"], {})
    refit, body_only = kata.deform(character, {"parts": ["body"]}, controls=lower, mapping=kata_mapping(mapped))
    assert set(body_only["moved"]) == {"body"}
    for path in ("legging.L", "legging.R"):
        refit, followed = kata.follow(refit, path, was=character)
        assert followed["moved"][path]["max"] == pytest.approx(0.02, abs=5e-4)
        refit, _ = kata.clearance(refit, path, "body", 0.003)
        part = refit.part(path)
        skin = kata.transfer_weights(refit, "body", part.positions)
        refit = refit.with_part(path, part.replace(joints=skin["joints"], weights=skin["weights"]))
    report = kata.check(refit, mapping=mapped, baseline=baseline)
    assert report["delta"]["increased"] == 0, [c for c in report["delta"]["changes"] if c["after"] > c["before"]]


def test_surface_distance_keeps_an_edit_off_the_next_finger(base: Base) -> None:
    character, _ = base
    body = character.part("body")
    term = {
        "at": {"joint": "leftIndexDistal"},
        "extent": [{"joint": "leftIndexIntermediate"}, {"joint": "leftIndexDistal"}],
        "falloff": [0.5, 2.0],
        "move": [0, 0.004, 0],
    }
    moved = {}
    for geodesic in ([], ["body"]):
        edited, _ = kata.deform(character, {"terms": [{**term, "geodesic": geodesic}]})
        step = np.linalg.norm(edited.part("body").positions - body.positions, axis=1)
        moved[bool(geodesic)] = {finger: step[vertices(body, finger)].max() for finger in ("Index.L", "Middle.L")}
        predicted = kata.deform_displace(
            character, body.positions, {"terms": [{**term, "geodesic": geodesic}]}, path="body"
        )
        assert np.array_equal(predicted, edited.part("body").positions)
    assert moved[False]["Index.L"] == moved[True]["Index.L"] == pytest.approx(0.004, abs=1e-6)
    assert moved[False]["Middle.L"] > 0.002
    assert moved[True]["Middle.L"] == 0


def test_deform_is_deterministic_and_local(base: Base, tmp_path: Path) -> None:
    character, mapped = base
    controls = {"shoulder_width": 0.01, "knee_height": 0.01}
    edited, receipt = kata.deform(character, controls=controls, mapping=kata_mapping(mapped))
    again, _ = kata.deform(character, controls=controls, mapping=kata_mapping(mapped))
    edited.save(tmp_path / "a.glb")
    again.save(tmp_path / "b.glb")
    reloaded, _ = kata.load(tmp_path / "a.glb")
    assert kata.diff(edited, reloaded).changed == []
    assert kata.diff(edited, reloaded).removed == []
    assert (tmp_path / "a.glb").read_bytes() == (tmp_path / "b.glb").read_bytes()
    assert kata.diff(character, kata.deform(character, controls={"knee_height": 0.0})[0]).changed == []
    changed = {field.split("/")[0] for field in kata.diff(character, edited).changed}
    assert changed == set(receipt["moved"]) | {"skeleton"}
    body, was = edited.part("body"), character.part("body")
    assert body.source == {
        "op": "deform",
        "params": {"field": None, "controls": controls, "displacements": None, "transport": None, "on": was.source},
    }
    assert receipt["bound"] == pytest.approx(0.01, abs=1e-6)
    for region in ("face", "scalp", "foot.L"):
        far = vertices(was, region)
        assert np.array_equal(body.positions[far], was.positions[far]), region
    rest = kata.evaluate(edited)
    for path in edited.parts():
        assert np.allclose(rest[path], edited.part(path).positions, atol=1e-6), path


def test_body_controls_move_what_they_declare(base: Base) -> None:
    character, mapped = base
    for name, control in BODY["controls"].items():
        for value in control["range"]:
            _, receipt = kata.deform(character, controls={name: value}, mapping=kata_mapping(mapped))
            assert (receipt["undeclared_measures"], receipt["unclosed"], receipt["unmeasured"]) == ([], [], {}), name
            assert set(receipt["measures"]) <= set(control["changes"]), name
            assert control["changes"][0] in receipt["measures"], name
    _, receipt = kata.deform(character, controls={"waist_width": 0.5}, mapping=kata_mapping(mapped))
    assert receipt["hints"] == ["waist_width=0.5 is outside the typical range -0.1..0.1 ratio"]
    with pytest.raises(ValueError, match="no control neck; controls: hip_width"):
        kata.deform(character, controls={"neck": 0.1})


def test_displacement_arrays_report_what_their_transport_cannot_carry(base: Base) -> None:
    character, _ = base
    body = character.part("body")
    grown = kata.face_displace(character, {"eye_size": 0.1}, body.positions) - body.positions
    edited, surface = kata.deform(character, displacements={"body": grown})
    assert np.allclose(edited.part("body").positions, body.positions + grown)
    assert surface["unclosed"] == []
    assert surface["defaults"] == ["body: bundled", "transport: surface"]
    assert "head" in surface["transport"]["joints"]
    assert surface["transport"]["morphs"] == {}
    _, vertex = kata.deform(character, displacements={"body": grown}, transport="vertex")
    assert {entry["morph"] for entry in vertex["unclosed"]} >= {"eye.blink"}
    assert "eye.blink" in vertex["transport"]["morphs"]["body"]
    with pytest.raises(ValueError, match="displacements for body has 1 rows; the part has"):
        kata.deform(character, displacements={"body": [[0, 0, 0]]})


def test_hair_and_garments_record_attachments_and_follow_the_surface(base: Base) -> None:
    character, _ = base
    crown = kata.closest_points(character, "body", [joint(character, "head") + np.array([0, 0.2, 0])], "scalp")
    root = crown["point"][0]
    group = {
        "head": "head",
        "guides": {"lock": {"points": [root.tolist(), (root + np.array([0, 0.05, 0.02])).tolist()], "width": 0.02}},
        "surface": {"part": "body", "region": "scalp"},
    }
    character = kata.garment_shell(
        kata.hair_cards(character, "hair.lock", group), "legging.L", legging(character, "left")
    )
    hair = character.part("hair.lock")
    assert hair.attributes["_ANCHOR"].shape == (len(hair.positions), 4)
    assert len({tuple(row) for row in hair.attributes["_ANCHOR"]}) == 1
    assert character.relations["attachments"] == [
        {"part": "hair.lock", "surface": "body"},
        {"part": "legging.L", "surface": "body"},
    ]
    raise_crown = {
        "terms": [{"at": {"point": root.tolist()}, "extent": 0.03, "falloff": [0.5, 1.5], "move": [0, 0.005, 0]}],
        "parts": ["body"],
    }
    edited, receipt = kata.deform(character, raise_crown)
    assert "hair.lock" not in receipt["moved"]
    followed, report = kata.follow(edited, "hair.lock", was=character)
    step = followed.part("hair.lock").positions - hair.positions
    assert np.allclose(step, [0, 0.005, 0], atol=2e-4)
    assert report["diff"]["changed"] == ["hair.lock/positions", "hair.lock/source"]
    attached, _ = kata.attach(character, "hair.lock", "body")
    assert len({tuple(row) for row in attached.part("hair.lock").attributes["_ANCHOR"]}) > 1
    with pytest.raises(ValueError, match="body is attached to no surface; attach it first"):
        kata.follow(character, "body", was=character)


def test_cli_deforms_previews_and_refits(base: Base, tmp_path: Path, cargo_metadata: dict[str, Any]) -> None:
    character, mapped = base
    (tmp_path / "mapping.json").write_text(json.dumps(kata_mapping(mapped)))
    dressed(character).save(tmp_path / "base.glb")
    (tmp_path / "controls.json").write_text(json.dumps({"knee_height": -0.01}))
    (tmp_path / "field.json").write_text(json.dumps({"parts": ["body"]}))
    knee = joint(character, "leftLowerLeg").tolist()
    (tmp_path / "points.json").write_text(json.dumps([knee]))
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"

    def run(*args: str) -> Any:  # noqa: ANN401
        done = subprocess.run([binary, *args], capture_output=True, text=True, check=False, cwd=tmp_path)  # noqa: S603
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    receipt = run(
        "deform",
        "run",
        "base.glb",
        "out.glb",
        "--mapping=mapping.json",
        "--controls=controls.json",
        "--field=field.json",
    )
    assert set(receipt["moved"]) == {"body"}
    [moved] = run(
        "deform", "displace", "base.glb", "--points=points.json", "--mapping=mapping.json", "--controls=controls.json"
    )
    assert np.allclose(np.subtract(moved, knee), [0, -0.01, 0], atol=5e-4)
    assert run("deform", "controls")["controls"].keys() == BODY["controls"].keys()
    followed = run("surface", "follow", "out.glb", "followed.glb", "--path=legging.L", "--was=base.glb")
    assert "legging.L/positions" in followed["diff"]["changed"]
    cleared = run(
        "surface", "clearance", "followed.glb", "cleared.glb", "--path=legging.L", "--surface=body", "--clearance=0.003"
    )
    assert "diff" in cleared
    source = b""
    for args, expected in [
        (
            [
                "deform",
                "run",
                "base.glb",
                "-",
                "--mapping=mapping.json",
                "--controls=controls.json",
                "--field=field.json",
            ],
            "out.glb",
        ),
        (["surface", "follow", "-", "-", "--path=legging.L", "--was=base.glb"], "followed.glb"),
        (["surface", "clearance", "-", "-", "--path=legging.L", "--surface=body", "--clearance=0.003"], "cleared.glb"),
    ]:
        result = subprocess.run([binary, *args], input=source, capture_output=True, cwd=tmp_path, check=True)  # noqa: S603
        assert result.stdout == (tmp_path / expected).read_bytes()
        assert "report" in json.loads(result.stderr.splitlines()[-1])
        source = result.stdout


VRM_FILES = sorted(Path(os.environ["KATA_LOCAL_VRM_DIR"]).glob("*.vrm")) if "KATA_LOCAL_VRM_DIR" in os.environ else []


@pytest.mark.local_resource
@pytest.mark.parametrize("file", VRM_FILES, ids=[file.stem for file in VRM_FILES])
def test_joint_anchored_deform_works_on_a_ready_made_vrm(file: Path) -> None:
    character, _ = kata.load(file)
    root = gltf_json(file)
    bones = {"bones": vrm_humanoid(root)}
    skin = {
        path: node["mesh"]
        for node in root["nodes"]
        if "mesh" in node
        for path in character.parts()
        if path.startswith(node["name"] + ".") and "_SKIN" in path
    }
    morphs: dict[str, list[dict[str, Any]]] = {}
    for path in character.parts():
        for name in character.part(path).morphs:
            morphs.setdefault(name, []).append({"part": path, "morph": name, "weight": 1.0})
    poses = [pose for pose in kata.default_poses()["poses"] if "expressions" not in pose]
    poses += [{"name": name, "morphs": binds} for name, binds in sorted(morphs.items())]
    baseline = kata.check(character, poses={"schema": 2, "poses": poses}, mapping=bones)
    knee, receipt = kata.deform(character, controls={"knee_height": -0.02}, mapping=kata_mapping(bones))
    moved = set(receipt["moved"])
    assert receipt["folds"]["factor"] == 1
    assert receipt["measures"]["knee_height.L"][1] == pytest.approx(
        receipt["measures"]["knee_height.L"][0] - 0.02, abs=1e-3
    )
    jaw = {
        "terms": [
            {
                "at": {"joint": "head"},
                "extent": [{"joint": "neck"}, {"joint": "head"}],
                "shape": [1.5, 1, 1.5],
                "falloff": [0.3, 1.0],
                "scale": [0.05, 0, 0],
            }
        ]
    }
    edited, receipt = kata.deform(knee, jaw, mapping=kata_mapping(bones))
    assert receipt["unclosed"] == []
    carried = [
        path
        for path in character.parts()
        if any(
            not np.array_equal(morph.positions, character.part(path).morphs[name].positions)
            for name, morph in edited.part(path).morphs.items()
        )
    ]
    assert carried
    report = kata.check(knee, poses={"schema": 2, "poses": poses}, mapping=bones, baseline=baseline)
    creases = gate(report, moved, poses, skin)
    print(file.stem, baseline["problems"], report["problems"], "flexion contacts", creases)  # noqa: T201


def test_combined_eye_controls_backtrack_and_preview_the_applied_edit(base: Base) -> None:
    character, _ = base
    edits = {"eye_size": 0.1, "eye_spacing": 0.0035, "eye_height": 0.003, "eye_outer_reach": 0.003}
    edited, receipt = kata.face_edit(character, edits)
    folds = receipt["folds"]
    assert folds["requested"]["min_determinant"] < 0 < folds["applied"]["min_determinant"]
    assert folds["requested"]["inverted"] > 0
    assert 0 < folds["factor"] < 1
    assert folds["applied"]["inverted"] == folds["applied"]["collapsed"] == 0
    assert np.array_equal(
        kata.face_displace(character, edits, character.part("body").positions), edited.part("body").positions
    )


def test_waist_respects_arm_skin_and_reports_a_locked_joint(base: Base) -> None:
    character, mapped = base
    bones = kata_mapping(mapped)
    edited, receipt = kata.deform(character, controls={"waist_width": 0.1}, mapping=bones)
    elbow = joint(character, "leftLowerArm")
    near = np.linalg.norm(character.part("body").positions - elbow, axis=1) < 0.03
    delta = edited.part("body").positions - character.part("body").positions
    assert np.all(delta[near] == 0)
    assert np.array_equal(joint(edited, "leftLowerArm"), elbow)
    assert receipt["joint_skin_mismatch"] == {}
    assert np.allclose(delta[734], delta[758] * [-1, 1, 1], atol=1e-6)
    _, locked = kata.deform(character, {"joints": []}, controls={"knee_height": -0.02}, mapping=bones)
    assert locked["joints"] == {}
    assert locked["joint_skin_mismatch"]["leftLowerLeg"] == pytest.approx(0.02, abs=1e-4)


def test_shared_target_geodesic_and_contacts_on_the_other_surface() -> None:
    # Row zero is the closest point to the origin, but belongs to another primitive.
    part = kata.Part(
        np.array([[0, 0, 0], [0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 2], [0.5, 0, 2], [0, 0.5, 2]]),
        [[1, 2, 3], [4, 5, 6]],
        normals=[[0, 1, 0]] * 7,
        morphs={"land": kata.Morph([[0, 0, 0]] * 4 + [[0, 0, -2]] * 3, normals=[[0, -1, 1]] * 7)},
    )
    character = kata.Character().with_part("skin", part)
    term = {"at": {"point": [0, 0, 0]}, "extent": 1, "falloff": [0, 1], "move": [0, 0, 0.1], "geodesic": ["skin"]}
    edited, receipt = kata.deform(character, {"terms": [term]})
    skin = edited.part("skin")
    target = skin.positions + skin.morphs["land"].positions
    assert np.isfinite(target).all()
    assert np.allclose(target[1:4], target[4:], atol=1e-7)
    assert skin.positions[2, 2] == pytest.approx(0.05)
    assert np.all(skin.positions[4:] == part.positions[4:])
    assert np.all(skin.positions[0] == part.positions[0])
    for old, new in [(part.normals, skin.normals), (part.morphs["land"].normals, skin.morphs["land"].normals)]:
        assert old is not None
        assert new is not None
        assert np.array_equal(new[0], old[0])
    assert receipt["unreachable"] == {"skin": [0.5]}
    assert receipt["unclosed"] == []
    _, vertex = kata.deform(character, displacements={"skin": [[0, 0, 0.05]] * 4 + [[0, 0, 0]] * 3}, transport="vertex")
    assert vertex["unclosed"][0]["opening"] == pytest.approx(0.05)


def test_invalid_field_and_attachment_inputs_are_rejected() -> None:
    part = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    character = kata.Character().with_part("skin", part).with_part("badge", part)
    term = {"at": {"point": [0, 0, 0]}, "extent": 1, "falloff": [0, 1]}
    invalid: list[tuple[dict[str, Any], str]] = [
        ({"extent": 0}, "positive"),
        ({"shape": [0, 1, 2]}, "positive"),
        ({"falloff": [1, 1]}, "ordered"),
        ({"falloff": [2, 1]}, "ordered"),
        ({"frame": {"axes": [[1, 0, 0], [0, 2, 0], [0, 0, 1]]}}, "orthonormal"),
        ({"frame": {"axes": [[1, 0, 0], [0, 1, 0], [0, 0, -1]]}}, "right-handed"),
    ]
    for change, reason in invalid:
        with pytest.raises(ValueError, match=reason):
            kata.deform(character, {"terms": [{**term, **change}]})
    with pytest.raises(ValueError, match="non-finite"):
        kata.deform(character, displacements={"skin": [[np.nan, 0, 0]] * 3})
    attached, _ = kata.attach(character, "badge", "skin")
    broken = attached.with_part("skin", part.replace(positions=[[0, 0, 0]] * 3))
    with pytest.raises(ValueError, match="degenerate attachment face"):
        kata.follow(broken, "badge", was=attached)


def test_follow_preserves_later_edits_and_clearance_uses_open_face_orientation() -> None:
    skin = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], regions={"front": [0]})
    badge = kata.Part(
        [[0.2, 0.2, -0.001], [0.3, 0.2, -0.001], [0.2, 0.3, -0.001]], [[0, 1, 2]], normals=[[0, 1, 0]] * 3
    )
    original = kata.Character().with_part("skin", skin).with_part("badge", badge)
    attached, _ = kata.attach(original, "badge", "skin")
    cleared, _ = kata.clearance(attached, "badge", "skin", 0.003, region="front")
    assert np.allclose(cleared.part("badge").positions[:, 2], 0.003)
    same, receipt = kata.follow(cleared, "badge", was=attached)
    assert receipt["moved"] == {}
    assert receipt["diff"]["changed"] == []
    normals = same.part("badge").normals
    assert normals is not None
    assert badge.normals is not None
    assert np.array_equal(normals, badge.normals)
    raised = cleared.with_part("skin", skin.replace(positions=skin.positions + np.array([0, 0, 0.01])))
    moved, _ = kata.follow(raised, "badge", was=attached)
    assert np.allclose(moved.part("badge").positions[:, 2], 0.013)


def test_crease_exemption_is_limited_to_skin_of_one_mesh_and_deep_flexion() -> None:
    poses = kata.default_poses()["poses"]
    change = {"pose": "squat_120", "a": "body", "b": "patch", "before": 0, "after": GATE["k"] + 1, "kind": "touch"}
    report = {"delta": {"changes": [change]}}
    same = {"body": 1, "patch": 1}
    assert gate(report, {"patch"}, poses, same) == [change]
    with pytest.raises(AssertionError):
        gate(report, {"body"}, poses, {"body": 1, "patch": 2})
    change["pose"] = "squat_30"
    with pytest.raises(AssertionError):
        gate(report, {"body"}, poses, same)
    change.update(before=200, after=221)
    with pytest.raises(AssertionError):
        gate(report, {"patch"}, poses, same)


def test_default_rigid_attachment_uses_only_the_declared_region() -> None:
    badge = kata.Part(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]],
        [[0, 1, 2], [3, 4, 5]],
        regions={"plate": [0]},
    )
    character = (
        kata.Character()
        .with_part("badge", badge)
        .with_relations(
            {"rigid_attachments": [{"part": "badge", "region": "plate", "joint": "root", "tolerance": 1e-5}]}
        )
    )
    term = {"at": {"point": [0, 0, 0]}, "extent": 5, "falloff": [1, 2], "scale": [1, 0, 0]}
    edited, _ = kata.deform(character, {"terms": [term]})
    plate = edited.part("badge").positions
    assert np.isfinite(plate).all()
    assert np.linalg.norm(plate[1] - plate[0]) == pytest.approx(np.linalg.norm(plate[2] - plate[0]))
    assert np.array_equal(plate[3:], [[4, 0, 0], [6, 0, 0], [4, 1, 0]])
    free, _ = kata.deform(character, {"terms": [term], "rigid": []})
    assert np.array_equal(free.part("badge").positions[1], [2, 0, 0])


def test_array_fold_retries_the_original_displacement() -> None:
    skin = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    original = kata.Character().with_part("skin", skin)
    edited, receipt = kata.deform(original, displacements={"skin": [[0, 0, 0], [-2, 0, 0], [0, 0, 0]]})
    folds = receipt["folds"]
    assert folds["requested"]["min_determinant"] == pytest.approx(-1)
    assert folds["requested"]["inverted"] == 1
    assert folds["factor"] == 0.25
    assert folds["applied"]["min_determinant"] == pytest.approx(0.5)
    assert edited.part("skin").positions[1, 0] == 0.5
