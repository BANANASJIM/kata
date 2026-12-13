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
JAW_WIDTH = "jaw_width"
type Base = tuple[kata.Character, Mapping[str, Any]]


@pytest.fixture(scope="module")
def base() -> Base:
    manifest = load(ANIME)
    character = build(manifest, resolve(manifest, {}))
    return character, mapping(manifest.with_params(resolve(manifest, {})), character)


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
        "changes": [JAW_WIDTH],
    }
    edited, receipt = kata.deform(character, field)
    assert receipt["measures"][JAW_WIDTH][1] > receipt["measures"][JAW_WIDTH][0]
    assert (receipt["surprises"], receipt["unclosed"], receipt["joints"]) == ([], [], {})
    assert kata.face_measure(edited)["unclosed"] == []
    assert kata.check(edited, mapping=mapped)["problems"] == 0


def test_lowering_the_knee_moves_contour_and_joint_and_the_refit_legging_adds_no_problems(base: Base) -> None:
    character, mapped = base
    character = dressed(character)
    baseline = kata.check(character, mapping=mapped)
    assert "squat_120" in baseline["coverage"]["poses"]
    lower = {"knee_height": -0.02}
    carried, receipt = kata.deform(character, controls=lower)
    assert (receipt["surprises"], receipt["unclosed"], receipt["hints"]) == ([], [], [])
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
    refit, _ = kata.deform(character, {"parts": ["body"]}, controls=lower)
    assert set(kata.deform(character, {"parts": ["body"]}, controls=lower)[1]["moved"]) == {"body"}
    for path in ("legging.L", "legging.R"):
        refit, followed = kata.follow(refit, path)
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
    character, _ = base
    controls = {"shoulder_width": 0.01, "knee_height": 0.01}
    edited, receipt = kata.deform(character, controls=controls)
    again, _ = kata.deform(character, controls=controls)
    edited.save(tmp_path / "a.glb")
    again.save(tmp_path / "b.glb")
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
    character, _ = base
    for name, control in BODY["controls"].items():
        for value in control["range"]:
            _, receipt = kata.deform(character, controls={name: value})
            assert (receipt["surprises"], receipt["unclosed"], receipt["unmeasured"]) == ([], [], {}), name
            assert set(receipt["measures"]) <= set(control["changes"]), name
            assert control["changes"][0] in receipt["measures"], name
    _, receipt = kata.deform(character, controls={"waist_width": 0.5})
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
    assert surface["defaults"] == ["transport: surface"]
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
    followed, report = kata.follow(edited, "hair.lock")
    step = followed.part("hair.lock").positions - hair.positions
    assert np.allclose(step, [0, 0.005, 0], atol=2e-4)
    assert report["diff"]["changed"] == ["hair.lock/normals", "hair.lock/positions", "hair.lock/source"]
    attached, _ = kata.attach(character, "hair.lock", "body")
    assert len({tuple(row) for row in attached.part("hair.lock").attributes["_ANCHOR"]}) > 1
    with pytest.raises(ValueError, match="body is attached to no surface; attach it first"):
        kata.follow(character, "body")


def test_cli_deforms_previews_and_refits(base: Base, tmp_path: Path, cargo_metadata: dict[str, Any]) -> None:
    character, _ = base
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

    receipt = run("deform", "run", "base.glb", "out.glb", "--controls=controls.json", "--field=field.json")
    assert set(receipt["moved"]) == {"body"}
    [moved] = run("deform", "displace", "base.glb", "--points=points.json", "--controls=controls.json")
    assert np.allclose(np.subtract(moved, knee), [0, -0.01, 0], atol=5e-4)
    assert run("deform", "controls")["controls"].keys() == BODY["controls"].keys()
    followed = run("surface", "follow", "out.glb", "followed.glb", "--path=legging.L")
    assert "legging.L/positions" in followed["diff"]["changed"]
    cleared = run(
        "surface", "clearance", "followed.glb", "cleared.glb", "--path=legging.L", "--surface=body", "--clearance=0.003"
    )
    assert "diff" in cleared


VRM_FILES = sorted(Path(os.environ["KATA_LOCAL_VRM_DIR"]).glob("*.vrm")) if "KATA_LOCAL_VRM_DIR" in os.environ else []


@pytest.mark.local_resource
@pytest.mark.parametrize("file", VRM_FILES, ids=[file.stem for file in VRM_FILES])
def test_joint_anchored_deform_works_on_a_ready_made_vrm(file: Path) -> None:
    character, _ = kata.load(file)
    bones = {"bones": vrm_humanoid(gltf_json(file))}
    morphs: dict[str, list[dict[str, Any]]] = {}
    for path in character.parts():
        for name in character.part(path).morphs:
            morphs.setdefault(name, []).append({"part": path, "morph": name, "weight": 1.0})
    poses = [pose for pose in kata.default_poses()["poses"] if "expressions" not in pose]
    poses += [{"name": name, "morphs": binds} for name, binds in sorted(morphs.items())]
    baseline = kata.check(character, poses={"schema": 2, "poses": poses}, mapping=bones)
    knee, receipt = kata.deform(character, controls={"knee_height": -0.02}, mapping=bones)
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
    edited, receipt = kata.deform(knee, jaw, mapping=bones)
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
    print(file.stem, baseline["problems"], report["problems"], len(carried))  # noqa: T201
    fresh = [c for c in report["delta"]["changes"] if c["kind"] != "touch" and c["before"] == 0 < c["after"]]
    assert fresh == []
